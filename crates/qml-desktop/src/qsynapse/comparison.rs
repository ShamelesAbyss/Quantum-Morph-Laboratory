//! Sequential local Q-Synapse comparison runner and reproducible run records.
//!
//! The runner never contacts a remote service. Each model is loaded, prompted
//! with the same immutable request, and dropped before the next model is loaded.

use qml_core::sha256_reader;
use qml_format::{QmfBudget, QmfFileReader, QmfManifest, QmfRepresentation};
use qml_hardware::{SystemMemorySnapshot, sample_system_memory};
use qml_runtime::{QCoreBackend, QCoreBackendStats};
use qml_serve::{ChatCompletionRequest, CoreInferenceService};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const MAX_VARIANTS: usize = 8;
const MAX_SIDECAR_BYTES: u64 = 64 * 1024 * 1024;
const QMF_MAX_BYTES: u64 = qml_format::DEFAULT_QMF_V1_MAX_FILE_BYTES;
const RAM_MULTIPLIER: u64 = 2;
const RAM_RESERVE_BYTES: u64 = 4 * 1024 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct ComparisonBundleInput {
    pub label: String,
    pub qmf_path: PathBuf,
    pub config_path: PathBuf,
    pub tokenizer_path: PathBuf,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileIdentity {
    pub filename: String,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepresentationCount {
    pub tensors: usize,
    pub parameters: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArtifactEvidence {
    pub label: String,
    pub model_id: String,
    pub source_format: String,
    pub source_license: String,
    pub architecture: String,
    pub transformation: String,
    pub random_seed: u64,
    pub manifest_sha256: String,
    pub qmf: FileIdentity,
    pub runtime_config: FileIdentity,
    pub tokenizer: FileIdentity,
    pub parameter_count: u64,
    /// Whole QMF file bits divided by manifest parameter count; includes QMF metadata and padding.
    pub effective_file_bits_per_parameter: f64,
    /// Counted by each tensor's declared primary QMF representation; ECHO wrappers are not unwrapped.
    pub representations: BTreeMap<String, RepresentationCount>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComparisonVariantResult {
    pub label: String,
    /// Absent only when cancellation prevents metadata inspection from completing.
    pub artifact: Option<ArtifactEvidence>,
    pub outcome: String,
    pub load_micros: Option<u64>,
    pub generation_wall_micros: Option<u64>,
    pub prompt_tokens: Option<usize>,
    pub context_limit: Option<usize>,
    pub raw_response: String,
    pub metrics: Option<serde_json::Value>,
    pub backend: Option<QCoreBackendStats>,
    pub memory_samples: Vec<NamedMemorySample>,
    pub note: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NamedMemorySample {
    pub stage: String,
    pub memory: SystemMemorySnapshot,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComparisonRunReport {
    pub schema_version: u32,
    pub created_unix: u64,
    pub run_outcome: String,
    pub requested_backend: String,
    pub request: ChatCompletionRequest,
    pub variants: Vec<ComparisonVariantResult>,
    pub limitations: Vec<String>,
}

/// Inspect a QMF and its sidecars without decoding model tensors or loading a model.
pub(super) fn inspect_bundle(
    input: &ComparisonBundleInput,
    cancel: &AtomicBool,
) -> Result<ArtifactEvidence, String> {
    let qmf_metadata = regular_file_metadata(&input.qmf_path, "QMF")?;
    let qmf_file = File::open(&input.qmf_path)
        .map_err(|error| format!("cannot open QMF {}: {error}", input.qmf_path.display()))?;
    let budget = QmfBudget {
        max_manifest_bytes: qml_format::QMF_V1_MAX_MANIFEST_BYTES,
        max_file_bytes: QMF_MAX_BYTES,
    };
    let mut reader = QmfFileReader::open(qmf_file, &budget)
        .map_err(|error| format!("QMF metadata is invalid or exceeds limits: {error}"))?;
    let manifest = reader.manifest().clone();
    let manifest_bytes = serde_json::to_vec(&manifest)
        .map_err(|error| format!("could not serialize QMF manifest: {error}"))?;
    let manifest_sha256 = qml_core::sha256_hex(&manifest_bytes);
    let qmf_sha256 = reader
        .verify_integrity_with_cancel(|| {
            if cancel.load(Ordering::SeqCst) {
                Err(qml_format::QmfError::Cancelled)
            } else {
                Ok(())
            }
        })
        .map_err(|error| format!("QMF integrity check failed: {error}"))?;
    let (parameter_count, representations) = summarize_manifest(&manifest)?;
    if parameter_count == 0 {
        return Err("QMF manifest contains no parameters; refusing comparison".into());
    }
    let config = inspect_small_file(&input.config_path, "runtime config")?;
    let tokenizer = inspect_small_file(&input.tokenizer_path, "tokenizer")?;
    let qmf_bytes = qmf_metadata.len();
    Ok(ArtifactEvidence {
        label: clean_label(&input.label),
        model_id: manifest.model_id,
        source_format: manifest.source_format,
        source_license: manifest.source_license,
        architecture: manifest.architecture,
        transformation: manifest.transformation,
        random_seed: manifest.random_seed,
        manifest_sha256,
        qmf: FileIdentity {
            filename: filename(&input.qmf_path),
            bytes: qmf_bytes,
            sha256: qmf_sha256,
        },
        runtime_config: config,
        tokenizer,
        parameter_count,
        effective_file_bits_per_parameter: (qmf_bytes as f64 * 8.0) / parameter_count as f64,
        representations,
    })
}

fn regular_file_metadata(path: &Path, label: &str) -> Result<fs::Metadata, String> {
    let metadata = fs::metadata(path)
        .map_err(|error| format!("cannot inspect {label} {}: {error}", path.display()))?;
    if !metadata.is_file() {
        return Err(format!("{label} is not a regular file: {}", path.display()));
    }
    Ok(metadata)
}

fn inspect_small_file(path: &Path, label: &str) -> Result<FileIdentity, String> {
    let metadata = regular_file_metadata(path, label)?;
    if metadata.len() > MAX_SIDECAR_BYTES {
        return Err(format!(
            "{label} exceeds the {} MiB metadata hashing limit",
            MAX_SIDECAR_BYTES / (1024 * 1024)
        ));
    }
    let file = File::open(path)
        .map_err(|error| format!("cannot open {label} {}: {error}", path.display()))?;
    let sha256 = sha256_reader(file)
        .map_err(|error| format!("cannot hash {label} {}: {error}", path.display()))?;
    Ok(FileIdentity {
        filename: filename(path),
        bytes: metadata.len(),
        sha256,
    })
}

fn filename(path: &Path) -> String {
    path.file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("unavailable")
        .to_owned()
}

fn clean_label(label: &str) -> String {
    let cleaned: String = label
        .chars()
        .filter(|character| !character.is_control())
        .take(96)
        .collect();
    if cleaned.trim().is_empty() {
        "unnamed variant".into()
    } else {
        cleaned
    }
}

fn summarize_manifest(
    manifest: &QmfManifest,
) -> Result<(u64, BTreeMap<String, RepresentationCount>), String> {
    let mut total = 0_u64;
    let mut representations = BTreeMap::<String, RepresentationCount>::new();
    for tensor in &manifest.tensors {
        let elements = tensor.shape.iter().try_fold(1_u64, |product, dimension| {
            let dimension = u64::try_from(*dimension).ok()?;
            product.checked_mul(dimension)
        });
        let elements = elements.ok_or_else(|| {
            format!(
                "parameter count overflow in manifest tensor {:?}",
                tensor.name
            )
        })?;
        total = total
            .checked_add(elements)
            .ok_or_else(|| "total QMF parameter count overflow".to_owned())?;
        let name = representation_name(&tensor.representation);
        let count = representations
            .entry(name.to_owned())
            .or_insert(RepresentationCount {
                tensors: 0,
                parameters: 0,
            });
        count.tensors = count
            .tensors
            .checked_add(1)
            .ok_or_else(|| "QMF tensor count overflow".to_owned())?;
        count.parameters = count
            .parameters
            .checked_add(elements)
            .ok_or_else(|| "QMF representation parameter count overflow".to_owned())?;
    }
    Ok((total, representations))
}

fn representation_name(representation: &QmfRepresentation) -> &'static str {
    match representation {
        QmfRepresentation::DenseF32 { .. } => "dense_f32",
        QmfRepresentation::DenseF16 { .. } => "dense_f16",
        QmfRepresentation::DenseBf16 { .. } => "dense_bf16",
        QmfRepresentation::Int8SymGroup { .. } => "int8_symmetric",
        QmfRepresentation::Int4SymGroup { .. } => "int4_symmetric",
        QmfRepresentation::Int4AsymGroup { .. } => "int4_asymmetric",
        QmfRepresentation::LowRankSvd { .. } => "low_rank_svd",
        QmfRepresentation::RmqSharedBasis { .. } => "rmq_shared_basis",
        QmfRepresentation::RmqSharedCore { .. } => "rmq_shared_core",
        QmfRepresentation::Int3AsymGroup { .. } => "int3_asymmetric",
        QmfRepresentation::Int2AsymGroup { .. } => "int2_asymmetric",
        QmfRepresentation::TernaryPacked { .. } => "ternary_packed",
        QmfRepresentation::VectorQuant { .. } => "vector_quant",
        QmfRepresentation::EchoCorrected { .. } => "echo_corrected",
    }
}

/// Ensure every variant is the same checkpoint/template/config before any inference starts.
pub(super) fn validate_comparison_set(evidence: &[ArtifactEvidence]) -> Result<(), String> {
    if !(2..=MAX_VARIANTS).contains(&evidence.len()) {
        return Err(format!(
            "comparison requires 2–{MAX_VARIANTS} local QMF variants"
        ));
    }
    let first = &evidence[0];
    let mut hashes = std::collections::BTreeSet::new();
    for variant in evidence {
        if variant.model_id != first.model_id {
            return Err(
                "all QMFs must declare the same model_id/checkpoint before comparison".into(),
            );
        }
        if variant.runtime_config.sha256 != first.runtime_config.sha256 {
            return Err("all variants must use byte-identical runtime config sidecars".into());
        }
        if variant.tokenizer.sha256 != first.tokenizer.sha256 {
            return Err("all variants must use byte-identical tokenizer sidecars".into());
        }
        if !hashes.insert(variant.qmf.sha256.as_str()) {
            return Err("duplicate QMF artifact hash; comparison variants must be distinct".into());
        }
    }
    Ok(())
}

/// Sequentially load, generate, capture exact responses/metrics, then drop each model before the next.
pub(super) fn run_comparison(
    inputs: &[ComparisonBundleInput],
    request: ChatCompletionRequest,
    backend: QCoreBackend,
    cancel: &AtomicBool,
    mut on_status: impl FnMut(String),
) -> Result<ComparisonRunReport, String> {
    if inputs.len() < 2 || inputs.len() > MAX_VARIANTS {
        return Err(format!(
            "comparison requires 2–{MAX_VARIANTS} local QMF variants"
        ));
    }
    if request.messages.is_empty()
        || request
            .messages
            .last()
            .is_none_or(|message| message.role != "user")
        || request
            .max_tokens
            .is_none_or(|tokens| tokens == 0 || tokens > 4096)
    {
        return Err(
            "comparison request must have a final user message and a bounded output-token limit"
                .into(),
        );
    }
    let requested_backend = format!("{backend:?}");
    let mut evidence = Vec::with_capacity(inputs.len());
    for (index, input) in inputs.iter().enumerate() {
        if cancel.load(Ordering::SeqCst) {
            let variants = cancelled_inspection_results(inputs, &evidence, index);
            return Ok(build_report(
                request,
                requested_backend,
                variants,
                "cancelled_during_inspection",
            ));
        }
        on_status(format!(
            "Inspecting and hashing variant {}/{}: {}",
            index + 1,
            inputs.len(),
            clean_label(&input.label)
        ));
        match inspect_bundle(input, cancel) {
            Ok(artifact) => evidence.push(artifact),
            Err(_error) if cancel.load(Ordering::SeqCst) => {
                let variants = cancelled_inspection_results(inputs, &evidence, index);
                return Ok(build_report(
                    request,
                    requested_backend,
                    variants,
                    "cancelled_during_inspection",
                ));
            }
            Err(error) => return Err(error),
        }
    }
    validate_comparison_set(&evidence)?;

    let mut variants = Vec::with_capacity(inputs.len());
    for (index, (input, artifact)) in inputs.iter().zip(evidence).enumerate() {
        if cancel.load(Ordering::SeqCst) {
            variants.push(ComparisonVariantResult {
                label: artifact.label.clone(),
                artifact: Some(artifact),
                outcome: "cancelled_before_start".into(),
                load_micros: None,
                generation_wall_micros: None,
                prompt_tokens: None,
                context_limit: None,
                raw_response: String::new(),
                metrics: None,
                backend: None,
                memory_samples: Vec::new(),
                note: Some("Cancelled before this variant was loaded or prompted.".into()),
            });
            continue;
        }
        on_status(format!(
            "Loading variant {}/{} sequentially: {}",
            index + 1,
            inputs.len(),
            artifact.label
        ));
        let mut memory_samples = vec![NamedMemorySample {
            stage: "before_load".into(),
            memory: sample_system_memory(),
        }];
        let required = artifact
            .qmf
            .bytes
            .checked_mul(RAM_MULTIPLIER)
            .and_then(|bytes| bytes.checked_add(RAM_RESERVE_BYTES))
            .ok_or_else(|| "RAM preflight arithmetic overflow".to_owned())?;
        if memory_samples[0].memory.available_ram_bytes < required {
            let available = memory_samples[0].memory.available_ram_bytes;
            variants.push(ComparisonVariantResult {
                label: artifact.label.clone(),
                artifact: Some(artifact),
                outcome: "skipped_resource_preflight".into(),
                load_micros: None,
                generation_wall_micros: None,
                prompt_tokens: None,
                context_limit: None,
                raw_response: String::new(),
                metrics: None,
                backend: None,
                memory_samples,
                note: Some(format!(
                    "Skipped before model load: conservative preflight requires at least {required} available RAM bytes (2 × QMF file bytes + 4 GiB reserve), observed {available}. This heuristic is not a runtime memory guarantee."
                )),
            });
            continue;
        }
        let model_id = artifact.model_id.clone();
        let load_started = Instant::now();
        let loaded = CoreInferenceService::load(
            model_id,
            &input.qmf_path,
            &input.config_path,
            &input.tokenizer_path,
            backend,
        );
        let load_micros = load_started.elapsed().as_micros().min(u64::MAX as u128) as u64;
        let service = match loaded {
            Ok(service) => service,
            Err(error) => {
                memory_samples.push(NamedMemorySample {
                    stage: "after_load_error".into(),
                    memory: sample_system_memory(),
                });
                variants.push(ComparisonVariantResult {
                    label: artifact.label.clone(),
                    artifact: Some(artifact),
                    outcome: "load_error".into(),
                    load_micros: Some(load_micros),
                    generation_wall_micros: None,
                    prompt_tokens: None,
                    context_limit: None,
                    raw_response: String::new(),
                    metrics: None,
                    backend: None,
                    memory_samples,
                    note: Some(error),
                });
                continue;
            }
        };
        memory_samples.push(NamedMemorySample {
            stage: "after_load".into(),
            memory: sample_system_memory(),
        });
        if cancel.load(Ordering::SeqCst) {
            drop(service);
            memory_samples.push(NamedMemorySample {
                stage: "after_unload".into(),
                memory: sample_system_memory(),
            });
            variants.push(ComparisonVariantResult {
                label: artifact.label.clone(),
                artifact: Some(artifact),
                outcome: "cancelled_before_generation".into(),
                load_micros: Some(load_micros),
                generation_wall_micros: None,
                prompt_tokens: None,
                context_limit: None,
                raw_response: String::new(),
                metrics: None,
                backend: None,
                memory_samples,
                note: Some("Model loading is not interruptible; cancellation was observed before generation.".into()),
            });
            continue;
        }
        let prompt_tokens = match service.prompt_token_count(&request) {
            Ok(tokens) => tokens,
            Err(error) => {
                let context_limit = service.context_limit();
                drop(service);
                memory_samples.push(NamedMemorySample {
                    stage: "after_unload".into(),
                    memory: sample_system_memory(),
                });
                variants.push(ComparisonVariantResult {
                    label: artifact.label.clone(),
                    artifact: Some(artifact),
                    outcome: "request_error".into(),
                    load_micros: Some(load_micros),
                    generation_wall_micros: None,
                    prompt_tokens: None,
                    context_limit: Some(context_limit),
                    raw_response: String::new(),
                    metrics: None,
                    backend: None,
                    memory_samples,
                    note: Some(error),
                });
                continue;
            }
        };
        let context_limit = service.context_limit();
        let backend_stats = service.backend().clone();
        on_status(format!(
            "Generating with {} ({prompt_tokens} prompt tokens, context {context_limit})",
            artifact.label
        ));
        let generation_started = Instant::now();
        let mut streamed = String::new();
        let response = service.generate_chat(&request, |chunk| {
            streamed.push_str(chunk);
            !cancel.load(Ordering::SeqCst)
        });
        let generation_wall_micros = generation_started
            .elapsed()
            .as_micros()
            .min(u64::MAX as u128) as u64;
        let (outcome, raw_response, metrics, note) = match response {
            Ok(response) => {
                let raw = response
                    .choices
                    .first()
                    .map(|choice| choice.message.content.clone())
                    .unwrap_or(streamed);
                let metrics = serde_json::to_value(&response.qml_metrics)
                    .map_err(|error| format!("could not serialize Q-Core metrics: {error}"))?;
                let outcome = if cancel.load(Ordering::SeqCst) {
                    "cancelled"
                } else {
                    "completed"
                };
                (outcome.to_owned(), raw, Some(metrics), None)
            }
            Err(error) => (
                if cancel.load(Ordering::SeqCst) {
                    "cancelled_with_error"
                } else {
                    "generation_error"
                }
                .to_owned(),
                streamed,
                None,
                Some(error),
            ),
        };
        memory_samples.push(NamedMemorySample {
            stage: "after_generation".into(),
            memory: sample_system_memory(),
        });
        drop(service);
        memory_samples.push(NamedMemorySample {
            stage: "after_unload".into(),
            memory: sample_system_memory(),
        });
        variants.push(ComparisonVariantResult {
            label: artifact.label.clone(),
            artifact: Some(artifact),
            outcome,
            load_micros: Some(load_micros),
            generation_wall_micros: Some(generation_wall_micros),
            prompt_tokens: Some(prompt_tokens),
            context_limit: Some(context_limit),
            raw_response,
            metrics,
            backend: Some(backend_stats),
            memory_samples,
            note,
        });
    }
    let run_outcome = if variants
        .iter()
        .any(|variant| variant.outcome.starts_with("cancelled"))
    {
        "cancelled"
    } else if variants
        .iter()
        .all(|variant| variant.outcome == "completed")
    {
        "completed"
    } else {
        "completed_with_non_success_outcomes"
    };
    Ok(build_report(
        request,
        requested_backend,
        variants,
        run_outcome,
    ))
}

fn cancelled_inspection_results(
    inputs: &[ComparisonBundleInput],
    inspected: &[ArtifactEvidence],
    next_index: usize,
) -> Vec<ComparisonVariantResult> {
    inputs
        .iter()
        .enumerate()
        .map(|(index, input)| {
            let artifact = inspected.get(index).cloned();
            let (outcome, note) = if artifact.is_some() {
                (
                    "not_run_cancelled_during_inspection",
                    "Artifact metadata was inspected, but comparison did not start because inspection was cancelled.",
                )
            } else if index == next_index {
                (
                    "cancelled_during_inspection",
                    "Cancellation interrupted this variant's metadata inspection; no complete artifact identity is reported.",
                )
            } else {
                (
                    "not_inspected_cancelled",
                    "Metadata inspection was not attempted because cancellation was requested.",
                )
            };
            ComparisonVariantResult {
                label: clean_label(&input.label),
                artifact,
                outcome: outcome.into(),
                load_micros: None,
                generation_wall_micros: None,
                prompt_tokens: None,
                context_limit: None,
                raw_response: String::new(),
                metrics: None,
                backend: None,
                memory_samples: Vec::new(),
                note: Some(note.into()),
            }
        })
        .collect()
}

fn build_report(
    request: ChatCompletionRequest,
    requested_backend: String,
    variants: Vec<ComparisonVariantResult>,
    run_outcome: &str,
) -> ComparisonRunReport {
    ComparisonRunReport {
        schema_version: 1,
        created_unix: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_secs()),
        run_outcome: run_outcome.into(),
        requested_backend,
        request,
        variants,
        limitations: vec![
            "Variants are loaded sequentially; system available-RAM samples are not process peak RSS or VRAM measurements.".into(),
            "The preflight rule (2 × QMF bytes + 4 GiB) is a conservative heuristic, not a guarantee against allocation failure.".into(),
            "Q-Core backend VRAM weight counters, when present, are scoped to resident model operators and are not total device allocation.".into(),
            "QMF manifest provenance is recorded as declared metadata and is not independently authenticated by this local comparison runner.".into(),
            "No model is labeled original BF16 solely from a QMF transformation string; exact source-bit equivalence requires separate verification.".into(),
        ],
    }
}

/// Persist a complete run record, including every unedited response, with create-new semantics.
pub(super) fn export_report(path: &Path, report: &ComparisonRunReport) -> Result<(), String> {
    let bytes = serde_json::to_vec_pretty(report)
        .map_err(|error| format!("could not serialize comparison report: {error}"))?;
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|error| {
            format!(
                "could not create comparison export {}: {error}",
                path.display()
            )
        })?;
    file.write_all(&bytes)
        .map_err(|error| format!("could not write comparison export: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use qml_format::{BlobRef, QmfRepresentation, QmfTensorEntry};
    use std::collections::BTreeMap;

    fn evidence(
        label: &str,
        model_id: &str,
        config_hash: &str,
        tokenizer_hash: &str,
        qmf_hash: &str,
    ) -> ArtifactEvidence {
        ArtifactEvidence {
            label: label.into(),
            model_id: model_id.into(),
            source_format: "safetensors".into(),
            source_license: "fixture".into(),
            architecture: "qwen2".into(),
            transformation: label.into(),
            random_seed: 0,
            manifest_sha256: "manifest".into(),
            qmf: FileIdentity {
                filename: format!("{label}.qmf"),
                bytes: 16,
                sha256: qmf_hash.into(),
            },
            runtime_config: FileIdentity {
                filename: "config.json".into(),
                bytes: 1,
                sha256: config_hash.into(),
            },
            tokenizer: FileIdentity {
                filename: "tokenizer.json".into(),
                bytes: 1,
                sha256: tokenizer_hash.into(),
            },
            parameter_count: 4,
            effective_file_bits_per_parameter: 32.0,
            representations: BTreeMap::new(),
        }
    }

    #[test]
    fn comparison_admission_requires_same_checkpoint_config_tokenizer_and_distinct_artifacts() {
        let a = evidence("int4", "qwen-test", "cfg", "tok", "a");
        let b = evidence("int3", "qwen-test", "cfg", "tok", "b");
        assert!(validate_comparison_set(&[a.clone(), b.clone()]).is_ok());
        assert!(
            validate_comparison_set(std::slice::from_ref(&a))
                .unwrap_err()
                .contains("requires 2")
        );
        assert!(
            validate_comparison_set(&[a.clone(), evidence("other", "other", "cfg", "tok", "b")])
                .unwrap_err()
                .contains("same model_id")
        );
        assert!(
            validate_comparison_set(&[
                a.clone(),
                evidence("other", "qwen-test", "different", "tok", "b")
            ])
            .unwrap_err()
            .contains("byte-identical runtime config")
        );
        assert!(
            validate_comparison_set(&[
                a.clone(),
                evidence("other", "qwen-test", "cfg", "different", "b")
            ])
            .unwrap_err()
            .contains("byte-identical tokenizer")
        );
        assert!(
            validate_comparison_set(&[a.clone(), evidence("copy", "qwen-test", "cfg", "tok", "a")])
                .unwrap_err()
                .contains("duplicate QMF")
        );
    }

    #[test]
    fn manifest_summary_counts_parameters_and_declared_primary_representation() {
        let manifest = QmfManifest {
            format_status: "experimental-qmf-v1".into(),
            model_id: "fixture".into(),
            source_format: "safetensors".into(),
            source_license: "fixture".into(),
            architecture: "test".into(),
            transformation: "mixed".into(),
            random_seed: 0,
            extra_metadata: BTreeMap::new(),
            shared_latents: Vec::new(),
            tensors: vec![
                QmfTensorEntry {
                    name: "matrix".into(),
                    shape: vec![2, 3],
                    representation: QmfRepresentation::DenseBf16 {
                        data: BlobRef {
                            offset: 0,
                            len: 12,
                            crc32: 0,
                        },
                    },
                },
                QmfTensorEntry {
                    name: "vector".into(),
                    shape: vec![3],
                    representation: QmfRepresentation::DenseF32 {
                        data: BlobRef {
                            offset: 12,
                            len: 12,
                            crc32: 0,
                        },
                    },
                },
            ],
        };
        let (parameters, representations) = summarize_manifest(&manifest).unwrap();
        assert_eq!(parameters, 9);
        assert_eq!(representations["dense_bf16"].parameters, 6);
        assert_eq!(representations["dense_bf16"].tensors, 1);
        assert_eq!(representations["dense_f32"].parameters, 3);
        assert_eq!(representations["dense_f32"].tensors, 1);
    }

    #[test]
    fn cancelled_inspection_report_retains_every_selected_variant_without_fake_identity() {
        let inputs = ["first", "second", "third"].map(|label| ComparisonBundleInput {
            label: label.into(),
            qmf_path: PathBuf::from(format!("{label}.qmf")),
            config_path: PathBuf::from("config.json"),
            tokenizer_path: PathBuf::from("tokenizer.json"),
        });
        let inspected = evidence("first", "fixture", "config", "tokenizer", "qmf-1");
        let results = cancelled_inspection_results(&inputs, &[inspected], 1);
        assert_eq!(results.len(), inputs.len());
        assert_eq!(results[0].outcome, "not_run_cancelled_during_inspection");
        assert!(results[0].artifact.is_some());
        assert_eq!(results[1].outcome, "cancelled_during_inspection");
        assert!(results[1].artifact.is_none());
        assert_eq!(results[2].outcome, "not_inspected_cancelled");
        assert!(results[2].artifact.is_none());
    }

    #[test]
    fn tiny_qmf_inspection_hashes_manifest_payload_and_sidecars_and_export_is_create_new() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());
        let directory =
            std::env::temp_dir().join(format!("qml-comparison-{}-{nonce}", std::process::id()));
        fs::create_dir_all(&directory).unwrap();
        let qmf_path = directory.join("fixture.qmf");
        let config_path = directory.join("config.json");
        let tokenizer_path = directory.join("tokenizer.json");
        fs::write(&config_path, b"{}\n").unwrap();
        fs::write(&tokenizer_path, b"tokenizer-fixture\n").unwrap();

        let mut builder = qml_format::QmfV1Builder::new(
            "fixture-checkpoint",
            "safetensors",
            "fixture-license",
            "fixture-architecture",
            "fixture-transform",
            7,
        );
        builder
            .add_dense_f32("weight", vec![2, 2], &[1.0, 2.0, 3.0, 4.0])
            .unwrap();
        let archive = builder.build().unwrap();
        let mut qmf_file = File::create(&qmf_path).unwrap();
        archive.write_to(&mut qmf_file).unwrap();
        drop(qmf_file);

        let input = ComparisonBundleInput {
            label: "fixture INT4".into(),
            qmf_path: qmf_path.clone(),
            config_path,
            tokenizer_path,
        };
        let artifact = inspect_bundle(&input, &AtomicBool::new(false)).unwrap();
        let qmf_bytes = fs::read(&qmf_path).unwrap();
        assert_eq!(artifact.label, "fixture INT4");
        assert_eq!(artifact.model_id, "fixture-checkpoint");
        assert_eq!(artifact.parameter_count, 4);
        assert_eq!(artifact.representations["dense_f32"].tensors, 1);
        assert_eq!(artifact.representations["dense_f32"].parameters, 4);
        assert_eq!(artifact.qmf.bytes, qmf_bytes.len() as u64);
        assert_eq!(artifact.qmf.sha256, qml_core::sha256_hex(&qmf_bytes));
        assert_eq!(
            artifact.runtime_config.sha256,
            qml_core::sha256_hex(b"{}\n")
        );
        assert_eq!(
            artifact.tokenizer.sha256,
            qml_core::sha256_hex(b"tokenizer-fixture\n")
        );
        assert_eq!(
            artifact.manifest_sha256,
            qml_core::sha256_hex(&serde_json::to_vec(archive.manifest()).unwrap())
        );

        let report = ComparisonRunReport {
            schema_version: 1,
            created_unix: 0,
            run_outcome: "synthetic_fixture".into(),
            requested_backend: "Cpu".into(),
            request: ChatCompletionRequest {
                model: None,
                messages: vec![qml_serve::ChatMessage {
                    role: "user".into(),
                    content: "fixture prompt".into(),
                }],
                prompt: None,
                system_prompt: Some("fixture system".into()),
                max_tokens: Some(4),
                temperature: Some(0.0),
                seed: Some(0),
                stream: Some(true),
            },
            variants: vec![ComparisonVariantResult {
                label: artifact.label.clone(),
                artifact: Some(artifact),
                outcome: "completed".into(),
                load_micros: Some(10),
                generation_wall_micros: Some(20),
                prompt_tokens: Some(2),
                context_limit: Some(32),
                raw_response: "unmodified fixture response".into(),
                metrics: None,
                backend: None,
                memory_samples: Vec::new(),
                note: None,
            }],
            limitations: Vec::new(),
        };
        let export_path = directory.join("report.json");
        export_report(&export_path, &report).unwrap();
        assert!(export_report(&export_path, &report).is_err());
        let exported: ComparisonRunReport =
            serde_json::from_slice(&fs::read(&export_path).unwrap()).unwrap();
        assert_eq!(
            exported.variants[0].raw_response,
            "unmodified fixture response"
        );
        assert_eq!(
            exported.variants[0].artifact.as_ref().unwrap().qmf.sha256,
            report.variants[0].artifact.as_ref().unwrap().qmf.sha256
        );
        fs::remove_dir_all(directory).unwrap();
    }
}
