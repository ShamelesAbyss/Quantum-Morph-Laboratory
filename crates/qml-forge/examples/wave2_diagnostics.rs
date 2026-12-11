//! Bounded sampled diagnostics, never a whole-matrix rank or activation-sensitivity claim.
//! Usage: wave2_diagnostics SOURCE_OR_INDEX MODEL.qmf OUTPUT.jsonl QML_SOURCE_GIT_COMMIT
use qml_core::{DenseMatrix, sha256_reader, truncated_svd};
use qml_forge::ForgeResourcePolicy;
use qml_format::{QmfBudget, QmfFileReader, QmfLatentCache, QmfRepresentation};
use qml_model::{PayloadBudget, SafetensorsSource};
use serde_json::{Value, json};
use std::error::Error;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;
use sysinfo::System;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const GIB: u64 = 1024 * 1024 * 1024;
const SEED: u64 = 42;
const MAX_SAMPLE_BYTES: u64 = 64 * 1024 * 1024;

fn sample_indices(length: usize, maximum: usize) -> Result<Vec<usize>> {
    if length == 0 || maximum == 0 {
        return Err("zero sample dimension".into());
    }
    let count = length.min(maximum);
    if count == 1 {
        return Ok(vec![0]);
    }
    (0..count)
        .map(|i| {
            i.checked_mul(length - 1)
                .map(|value| value / (count - 1))
                .ok_or_else(|| "sample index arithmetic overflow".into())
        })
        .collect()
}

fn finite(value: f64) -> Result<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err("non-finite source, reconstruction or accumulated diagnostic".into())
    }
}

#[derive(Default)]
struct Errors {
    count: u64,
    source_sq: f64,
    reconstructed_sq: f64,
    error_sq: f64,
    absolute_error: f64,
    maximum_error: f64,
    dot: f64,
    source_sum: f64,
    source_maximum: f64,
}
impl Errors {
    fn add(&mut self, source: &[f64], reconstructed: &[f64]) -> Result<()> {
        if source.len() != reconstructed.len() {
            return Err("decoded/source row length mismatch".into());
        }
        for (&original, &decoded) in source.iter().zip(reconstructed) {
            let error = finite(finite(original)? - finite(decoded)?)?;
            self.count = self.count.checked_add(1).ok_or("sample count overflow")?;
            self.source_sq = finite(self.source_sq + original * original)?;
            self.reconstructed_sq = finite(self.reconstructed_sq + decoded * decoded)?;
            self.error_sq = finite(self.error_sq + error * error)?;
            self.absolute_error = finite(self.absolute_error + error.abs())?;
            self.maximum_error = self.maximum_error.max(error.abs());
            self.dot = finite(self.dot + original * decoded)?;
            self.source_sum = finite(self.source_sum + original)?;
            self.source_maximum = self.source_maximum.max(original.abs());
        }
        Ok(())
    }
    fn metrics(&self) -> Result<Value> {
        if self.count == 0 {
            return Err("empty reconstruction sample".into());
        }
        let relative = if self.source_sq > 0.0 {
            Some(finite((self.error_sq / self.source_sq).sqrt())?)
        } else if self.error_sq == 0.0 {
            Some(0.0)
        } else {
            None
        };
        let cosine = if self.source_sq > 0.0 && self.reconstructed_sq > 0.0 {
            Some(finite(
                self.dot / self.source_sq.sqrt() / self.reconstructed_sq.sqrt(),
            )?)
        } else {
            None
        };
        Ok(
            json!({"sampled_elements": self.count, "sampled_source_frobenius": self.source_sq.sqrt(),
            "sampled_error_frobenius":self.error_sq.sqrt(),"sampled_relative_frobenius_error":relative,
            "rmse": finite((self.error_sq / self.count as f64).sqrt())?,
            "mean_absolute_error":finite(self.absolute_error / self.count as f64)?,
            "maximum_absolute_error":self.maximum_error,"cosine":cosine,
            "source_mean":finite(self.source_sum / self.count as f64)?,
            "source_rms":finite((self.source_sq / self.count as f64).sqrt())?,
            "source_maximum_absolute_value":self.source_maximum}),
        )
    }
}

fn efficient_rows(rep: &QmfRepresentation, depth: usize) -> bool {
    depth <= 8
        && match rep {
            QmfRepresentation::LowRankSvd { .. }
            | QmfRepresentation::RmqSharedBasis { .. }
            | QmfRepresentation::RmqSharedCore { .. } => false,
            QmfRepresentation::EchoCorrected { base, .. } => efficient_rows(base, depth + 1),
            _ => true,
        }
}
fn blob_bytes(value: &Value) -> Result<u64> {
    match value {
        Value::Object(object) if object.contains_key("offset") && object.contains_key("crc32") => {
            object["len"]
                .as_u64()
                .ok_or_else(|| "invalid blob length".into())
        }
        Value::Object(object) => object.values().try_fold(0_u64, |sum, item| {
            sum.checked_add(blob_bytes(item)?)
                .ok_or_else(|| "blob byte sum overflow".into())
        }),
        Value::Array(items) => items.iter().try_fold(0_u64, |sum, item| {
            sum.checked_add(blob_bytes(item)?)
                .ok_or_else(|| "blob byte sum overflow".into())
        }),
        _ => Ok(0),
    }
}
fn allocation_budget(payload: u64, dense_f32: bool, rows: usize, cols: usize) -> Result<u64> {
    let resident = payload
        .checked_mul(if dense_f32 { 2 } else { 1 })
        .ok_or("resident size overflow")?;
    let sampled = u64::try_from(rows)?
        .checked_mul(u64::try_from(cols)?)
        .and_then(|n| n.checked_mul(8))
        .ok_or("sample size overflow")?;
    if resident > 2 * GIB || sampled > MAX_SAMPLE_BYTES {
        return Err("operator resident estimate exceeds 2GiB or sampled rows exceed 64MiB".into());
    }
    resident
        .checked_mul(4)
        .and_then(|n| sampled.checked_mul(4).and_then(|s| n.checked_add(s)))
        .and_then(|n| n.checked_add(64 * 1024 * 1024))
        .ok_or_else(|| "temporary allocation estimate overflow".into())
}
fn check_memory(system: &mut System, policy: &ForgeResourcePolicy, allocation: u64) -> Result<()> {
    system.refresh_memory();
    let required = policy
        .min_free_ram_bytes
        .checked_add(allocation)
        .ok_or("free-memory budget overflow")?;
    if system.available_memory() < required {
        return Err(format!(
            "insufficient free RAM: {} bytes available, {required} required",
            system.available_memory()
        )
        .into());
    }
    Ok(())
}
fn emit(writer: &mut impl Write, value: &Value) -> Result<()> {
    serde_json::to_writer(&mut *writer, value)?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    Ok(())
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 4
        || args[3].len() != 40
        || !args[3]
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    {
        return Err(
            "usage: wave2_diagnostics SOURCE_OR_INDEX MODEL.qmf OUTPUT.jsonl QML_SOURCE_GIT_COMMIT"
                .into(),
        );
    }
    let policy = ForgeResourcePolicy {
        max_threads: 10,
        min_free_ram_bytes: 6 * GIB,
        checkpoint_dir: None,
    };
    let mut system = System::new();
    check_memory(&mut system, &policy, 0)?;
    let budget = PayloadBudget::default();
    let mut source = SafetensorsSource::open(Path::new(&args[0]), &budget)?;
    let mut qmf = QmfFileReader::open(File::open(&args[1])?, &QmfBudget::default())?;
    let qmf_sha256 = qmf.verify_integrity_streaming()?;
    let source_files=source.source_paths().into_iter().map(|path| -> Result<Value> {
        Ok(json!({"filename":path.file_name().and_then(|n|n.to_str()).ok_or("non-UTF8 source filename")?,"bytes":path.metadata()?.len(),"sha256":sha256_reader(File::open(&path)?)?}))
    }).collect::<Result<Vec<_>>>()?;
    let output = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args[2])?;
    let mut writer = BufWriter::new(output);
    emit(
        &mut writer,
        &json!({"record":"header","format":"genesis-wave2-sampled-diagnostics-v1","declared_qml_source_git_commit":args[3],
        "qml_package_version":env!("CARGO_PKG_VERSION"),"diagnostic_executable_sha256":sha256_reader(File::open(std::env::current_exe()?)?)?,"qmf_model_id":qmf.manifest().model_id,
        "source_files":source_files,"qmf_sha256":qmf_sha256,"whole_file_crc32":"verified_streaming","qmf_bytes":std::fs::metadata(&args[1])?.len(),
        "sample_only":true,"maximum_sample_rows":64,"source_spectral_maximum_columns":128,"spectral_target_rank":16,"svd_seed":SEED,
        "operator_resident_cap_bytes":2*GIB,"minimum_free_ram_bytes":policy.min_free_ram_bytes,
        "reproduction":"wave2_diagnostics SOURCE_OR_INDEX MODEL.qmf NEW_OUTPUT.jsonl QML_SOURCE_GIT_COMMIT",
        "limitations":"Evenly spaced deterministic samples; not random confidence estimates, full-matrix Frobenius error, full-matrix rank, activation sensitivity or causal behavioral predictions. Spectral metrics concern only the sampled submatrix and top16 spectrum. Non-2D tensors excluded; rejected operators remain explicitly unmeasured. No whole-model error aggregate."}),
    )?;
    let tensors = source.metadata().tensors.clone();
    let mut measured = 0;
    let mut rejected = 0;
    let mut non_matrix = 0;
    for tensor in tensors {
        if tensor.shape.len() != 2 {
            non_matrix += 1;
            continue;
        }
        let rows = usize::try_from(tensor.shape[0])?;
        let cols = usize::try_from(tensor.shape[1])?;
        let row_indices = sample_indices(rows, 64)?;
        let col_indices = sample_indices(cols, 128)?;
        let entry = qmf
            .manifest()
            .tensors
            .iter()
            .find(|entry| entry.name == tensor.name)
            .cloned()
            .ok_or("source tensor missing from QMF")?;
        if entry.shape != [rows, cols] {
            return Err("source/QMF tensor shape mismatch".into());
        }
        let payload = blob_bytes(&serde_json::to_value(&entry.representation)?)?;
        let allocation = allocation_budget(
            payload,
            matches!(entry.representation, QmfRepresentation::DenseF32 { .. }),
            row_indices.len(),
            cols,
        );
        if !efficient_rows(&entry.representation, 0) || allocation.is_err() {
            rejected += 1;
            emit(
                &mut writer,
                &json!({"record":"tensor","name":tensor.name,"shape":[rows,cols],"status":"unmeasured_rejected_resource_or_expensive_row_decode","reason":allocation.err().map(|e|e.to_string()).unwrap_or_else(||"LowRank/RMQ decode_row performs repeated basis matvec; not permitted by this bounded diagnostic".into())}),
            )?;
            continue;
        }
        check_memory(&mut system, &policy, allocation?)?;
        let original = source.read_tensor_rows_f64(&tensor.name, &row_indices, &budget)?;
        let operator = qmf.load_operator_cached(&tensor.name, &mut QmfLatentCache::new())?;
        let mut errors = Errors::default();
        let mut spectral = Vec::with_capacity(row_indices.len() * col_indices.len());
        for &row in &row_indices {
            let values = original.get(&row).ok_or("missing sampled source row")?;
            errors.add(values, &operator.decode_row(row)?)?;
            for &col in &col_indices {
                spectral.push(*values.get(col).ok_or("source row dimension mismatch")?)
            }
        }
        drop(operator);
        let rms = finite((errors.source_sq / errors.count as f64).sqrt())?;
        let mut bins = [0_u64; 5];
        for value in original.values().flatten() {
            let scaled = if rms > 0.0 { value.abs() / rms } else { 0.0 };
            let bin = if scaled < 1.0 {
                0
            } else if scaled < 2.0 {
                1
            } else if scaled < 4.0 {
                2
            } else if scaled < 8.0 {
                3
            } else {
                4
            };
            bins[bin] = bins[bin].checked_add(1).ok_or("histogram count overflow")?;
        }
        let matrix = DenseMatrix::from_flat(row_indices.len(), col_indices.len(), spectral)?;
        let svd = truncated_svd(&matrix, 16.min(matrix.rows()).min(matrix.cols()), SEED)?;
        let spectrum = svd.spectrum_metrics();
        for &value in spectrum.singular_values.iter().chain([
            &spectrum.stable_rank,
            &spectrum.effective_rank,
            &spectrum.captured_energy_ratio,
        ]) {
            finite(value)?;
        }
        let (layer_index, tensor_role) = qml_scope::classify_tensor_name(&tensor.name);
        emit(
            &mut writer,
            &json!({"record":"tensor","name":tensor.name,"shape":[rows,cols],"layer_index":layer_index,"tensor_role":format!("{tensor_role:?}"),
            "status":"measured_sample_only","representation":entry.representation,"sample_row_indices":row_indices,"row_fraction":row_indices.len() as f64/rows as f64,
            "reconstruction":errors.metrics()?,"source_abs_over_sample_rms_bins":{"edges":[1,2,4,8],"counts":bins},
            "source_spectral_sample":{"column_indices":col_indices,"rows":matrix.rows(),"cols":matrix.cols(),"singular_values":spectrum.singular_values,
            "sample_stable_rank":spectrum.stable_rank,"truncated_spectrum_entropy_effective_rank":spectrum.effective_rank,"sample_captured_energy_ratio":spectrum.captured_energy_ratio,
                "full_sample_spectrum":spectrum.is_full_spectrum,"full_model_matrix_spectrum":false,
                "sample_rank90":if spectrum.captured_energy_ratio>=0.90{Some(spectrum.rank_90_energy)}else{None},
                "sample_rank95":if spectrum.captured_energy_ratio>=0.95{Some(spectrum.rank_95_energy)}else{None},
                "sample_rank99":if spectrum.captured_energy_ratio>=0.99{Some(spectrum.rank_99_energy)}else{None},
                "rank_threshold_note":"null means the computed top spectrum does not capture the requested energy; full sample rank is unresolved"},
            "estimated_temporary_allocation_bytes":allocation_budget(payload,matches!(entry.representation,QmfRepresentation::DenseF32{..}),matrix.rows(),cols)?}),
        )?;
        measured += 1;
    }
    emit(
        &mut writer,
        &json!({"record":"complete","measured_matrices":measured,"rejected_unmeasured_matrices":rejected,"non_matrix_tensors_excluded":non_matrix,"no_whole_model_aggregate":true}),
    )?;
    Ok(())
}
fn main() {
    if let Err(error) = run() {
        eprintln!("sample diagnostics failed; any partial JSONL is preserved: {error}");
        std::process::exit(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn deterministic_sample_covers_endpoints_without_duplicates() {
        assert_eq!(sample_indices(5, 3).unwrap(), vec![0, 2, 4]);
        assert_eq!(sample_indices(3, 64).unwrap(), vec![0, 1, 2]);
        assert!(sample_indices(0, 64).is_err());
        assert!(sample_indices(usize::MAX, 64).is_err());
    }
    #[test]
    fn exact_bf16_values_have_zero_error_and_perturbation_is_detected() {
        let mut errors = Errors::default();
        let source = [1.0, -2.0, 0.5];
        let matrix = DenseMatrix::from_flat(1, 3, source.to_vec()).unwrap();
        let operator = qml_format::QmfOperator::DenseBf16(qml_quant::Bf16Matrix::quantize(&matrix));
        errors
            .add(&source, &operator.decode_row(0).unwrap())
            .unwrap();
        assert_eq!(errors.metrics().unwrap()["rmse"], 0.0);
        errors.add(&[1.0], &[2.0]).unwrap();
        assert_eq!(errors.error_sq, 1.0);
        assert_eq!(errors.maximum_error, 1.0);
        assert!(errors.add(&[f64::INFINITY], &[0.0]).is_err());
    }
    #[test]
    fn resource_estimates_reject_caps_and_arithmetic_overflow() {
        assert!(allocation_budget(u64::MAX, true, 64, 128).is_err());
        assert!(allocation_budget(2 * GIB + 1, false, 64, 128).is_err());
        assert!(allocation_budget(1, false, 64, usize::MAX).is_err());
        assert!(allocation_budget(1024, false, 64, 128).is_ok());
    }
}
