use super::*;

fn bf16() -> QmfOperator {
    let matrix = qml_core::DenseMatrix::from_flat(1, 2, vec![1.0, 2.0]).unwrap();
    QmfOperator::DenseBf16(qml_quant::Bf16Matrix::quantize(&matrix))
}

#[test]
fn host_floor_parser_is_explicit_and_does_not_mutate_environment() {
    assert_eq!(RuntimeHostFloor::parse(None).unwrap().0, 0);
    assert_eq!(RuntimeHostFloor::parse(Some("0")).unwrap().0, 0);
    assert_eq!(
        RuntimeHostFloor::parse(Some("6442450944")).unwrap().0,
        6 * 1024 * 1024 * 1024
    );
    for bad in ["", "-1", "+1", " 1", "1 ", "abc", "18446744073709551616"] {
        assert!(RuntimeHostFloor::parse(Some(bad)).is_err(), "{bad}");
    }
}

#[test]
fn host_floor_reserves_checked_temporary_allocation_and_headroom() {
    let policy = RuntimeHostFloor(100);
    assert!(policy.check_available(20, 3, 160).is_ok());
    assert!(policy.check_available(20, 3, 159).is_err());
    assert!(policy.check_available(20, 6, 220).is_ok());
    assert!(policy.check_available(20, 6, 219).is_err());
    assert!(policy.required(u64::MAX, 3).is_err());
    assert!(RuntimeHostFloor(u64::MAX).required(1, 1).is_err());
    assert!(RuntimeHostFloor(0).check_available(u64::MAX, 6, 0).is_ok());
}

#[test]
fn cpu_and_embedding_bf16_backing_is_preserved() {
    let op = RuntimeOperator::cpu_only(bf16());
    assert!(op.cpu.is_some());
    assert_eq!(op.parameter_count(), 2);
    assert_eq!(op.bf16_payload_bytes, 4);
    assert_eq!(op.decode_row(0).unwrap(), vec![1.0, 2.0]);
    assert_eq!(op.matvec(&[3.0, 4.0]).unwrap(), vec![11.0]);
    let matrix = bf16();
    assert!(keep_cpu_backing(&matrix, false, false));
    assert!(keep_cpu_backing(&matrix, true, true));
    assert!(!keep_cpu_backing(&matrix, true, false));
    let dense = QmfOperator::DenseF32(qml_core::DenseMatrix::from_flat(1, 1, vec![1.0]).unwrap());
    assert!(keep_cpu_backing(&dense, true, false));
    let quant = QmfOperator::Int8Sym(
        qml_quant::Int8SymMatrix::quantize(
            &qml_core::DenseMatrix::from_flat(1, 2, vec![1.0, 2.0]).unwrap(),
            2,
        )
        .unwrap(),
    );
    assert!(keep_cpu_backing(&quant, true, false));
    assert_eq!(bf16_payload_bytes(&quant), 0);
}

#[test]
fn missing_cpu_and_gpu_backing_is_an_explicit_error() {
    let op = RuntimeOperator {
        cpu: None,
        gpu: None,
        rows: 1,
        cols: 2,
        bf16_payload_bytes: 4,
    };
    assert!(op.matvec(&[1.0, 2.0]).is_err());
    assert!(op.decode_row(0).is_err());
    assert_eq!(op.parameter_count(), 2);
}

#[test]
fn gpu_weight_budget_never_overshoots_or_wraps() {
    assert_eq!(checked_gpu_weight_total(90, 10, 100), Some(100));
    assert_eq!(checked_gpu_weight_total(90, 11, 100), None);
    assert_eq!(checked_gpu_weight_total(u64::MAX, 1, u64::MAX), None);
    assert_eq!(gpu_upload_upper_bound(&bf16()), Some(20));
}

#[test]
#[ignore = "opt-in live GPU admission and backing-release check; never run alongside inference"]
fn gpu_uploaded_bf16_releases_only_non_embedding_backing() {
    let engine = Arc::new(WgpuMatvecEngine::try_new().unwrap());
    let gpu = GpuOperator::Single(Arc::new(
        engine
            .upload_bf16(match &bf16() {
                QmfOperator::DenseBf16(m) => m,
                _ => unreachable!(),
            })
            .unwrap(),
    ));
    let op = RuntimeOperator::with_gpu(bf16(), Some(gpu.clone()), false);
    assert!(op.cpu.is_none());
    assert_eq!(op.matvec(&[3.0, 4.0]).unwrap(), vec![11.0]);
    assert!(
        RuntimeOperator::with_gpu(bf16(), Some(gpu), true)
            .cpu
            .is_some()
    );
}
