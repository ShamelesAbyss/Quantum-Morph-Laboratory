//! Frozen, hand-encoded public-layout fixture. Does not use the QML writer.
use qml_format::v1::{QmfArchiveV1, QmfBudget, QmfFileReader};
use qml_quant::LinearOperator;
use std::io::Cursor;

fn reference_bytes() -> Vec<u8> {
    let hex: String = include_str!("fixtures/qmf-v1-dense-2x2.hex")
        .split_whitespace()
        .collect();
    (0..hex.len())
        .step_by(2)
        .map(|offset| u8::from_str_radix(&hex[offset..offset + 2], 16).unwrap())
        .collect()
}

#[test]
fn external_bytes_decode_to_known_tensor_output() {
    let bytes = reference_bytes();
    let archive = QmfArchiveV1::from_bytes(&bytes).unwrap();
    let reader = QmfFileReader::open(Cursor::new(&bytes), &QmfBudget::default()).unwrap();
    assert_eq!(reader.manifest(), archive.manifest());
    let op = archive.load_operator("matrix").unwrap();
    assert_eq!(op.matvec(&[2.0, -1.0]).unwrap(), vec![0.0, 2.0]);
}

#[test]
fn external_reference_fails_closed_on_bad_budget_truncation_and_crc() {
    let mut bytes = reference_bytes();
    let budget = QmfBudget {
        max_file_bytes: (bytes.len() - 1) as u64,
        ..QmfBudget::default()
    };
    assert!(QmfFileReader::open(Cursor::new(&bytes), &budget).is_err());
    assert!(QmfArchiveV1::from_bytes(&bytes[..bytes.len() - 1]).is_err());
    let payload_end = bytes.len() - 5;
    bytes[payload_end] ^= 1;
    assert!(QmfArchiveV1::from_bytes(&bytes).is_err());
}
