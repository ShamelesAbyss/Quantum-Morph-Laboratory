//! Q-Forge — Memory-Bounded Model Transformation Engine for Quantum Morph Laboratory.
//!
//! Transforms immutable Safetensors models into experimental QMF v1 artifacts
//! with tensor-by-tensor and cluster-by-cluster bounded memory execution,
//! real SHA-256 provenance hashing, complete on-disk byte accounting, and
//! direct-execution verification against the original weights.

use qml_core::{DenseMatrix, sha256_hex, truncated_svd};
use qml_format::{
    DiskArtifact, DiskBuildOptions, QmfArchiveV1, QmfError, QmfLatentCache, QmfManifest,
    QmfV1Builder,
};
use qml_model::{
    PayloadBudget, PayloadError, SafetensorsFile, SafetensorsMetadata, SafetensorsSource,
};
use qml_quant::{
    BehaviorImportanceMap, Bf16Matrix, EchoBaseOperator, EchoCorrectedMatrix, FactorPrecision,
    Fp16Matrix, HadamardSpec, Int2AsymGroupMatrix, Int3AsymGroupMatrix, Int4AsymGroupMatrix,
    Int4SymGroupMatrix, Int8SymMatrix, LinearOperator, LowRankSvdMatrix, MapConfig,
    ModelCalibrationProfile, ResonanceCandidateKind, ResonanceProfile, ResonanceTensorProfile,
    RmqResidualKind, RmqSharedBasisCluster, RmqSharedBasisConfig, RmqSharedCoreCluster,
    TernaryPackedMatrix, VectorQuantMatrix, allocate_from_profiles, allocate_resonance_map_b,
    deterministic_probe_vectors, evaluate_operator, fit_echo_calibrated, fit_vq_calibrated,
    profile_layer_for_map, profile_tensor_for_resonance_calibrated, quantize_int2_gptq,
    quantize_int3_gptq, quantize_int4_sym_gptq, quantize_ternary_gptq,
};
use qml_scope::{LayerRole, classify_tensor_name};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::io::{Read, Seek};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use sysinfo::{MemoryRefreshKind, RefreshKind, System};

/// Abstraction over single-file `SafetensorsFile<R>` and multi-shard `SafetensorsSource`.
trait TensorStreamSource {
    fn metadata(&self) -> &SafetensorsMetadata;
    fn read_tensor_f64(
        &mut self,
        name: &str,
        budget: &PayloadBudget,
    ) -> Result<Vec<f64>, PayloadError>;
    fn read_tensor_matrix(
        &mut self,
        name: &str,
        budget: &PayloadBudget,
    ) -> Result<DenseMatrix, PayloadError>;
}

impl<R: Read + Seek> TensorStreamSource for SafetensorsFile<R> {
    fn metadata(&self) -> &SafetensorsMetadata {
        SafetensorsFile::metadata(self)
    }
    fn read_tensor_f64(
        &mut self,
        name: &str,
        budget: &PayloadBudget,
    ) -> Result<Vec<f64>, PayloadError> {
        SafetensorsFile::read_tensor_f64(self, name, budget)
    }
    fn read_tensor_matrix(
        &mut self,
        name: &str,
        budget: &PayloadBudget,
    ) -> Result<DenseMatrix, PayloadError> {
        SafetensorsFile::read_tensor_matrix(self, name, budget)
    }
}

impl TensorStreamSource for SafetensorsSource {
    fn metadata(&self) -> &SafetensorsMetadata {
        SafetensorsSource::metadata(self)
    }
    fn read_tensor_f64(
        &mut self,
        name: &str,
        budget: &PayloadBudget,
    ) -> Result<Vec<f64>, PayloadError> {
        SafetensorsSource::read_tensor_f64(self, name, budget)
    }
    fn read_tensor_matrix(
        &mut self,
        name: &str,
        budget: &PayloadBudget,
    ) -> Result<DenseMatrix, PayloadError> {
        SafetensorsSource::read_tensor_matrix(self, name, budget)
    }
}

/// Supported model-level transformation strategies in Q-Forge.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "strategy", rename_all = "snake_case")]
pub enum TransformStrategy {
    Fp16,
    Bf16,
    Int8Sym {
        group_size: usize,
    },
    Int4Sym {
        group_size: usize,
    },
    Int4Asym {
        group_size: usize,
    },
    LowRankSvd {
        rank: usize,
        precision: FactorPrecision,
    },
    /// Clusters same-role, same-shape 2D tensors across layers into shared-basis RMQ
    /// representations (`U_shared * C_l * V_sharedᵀ + SparseResidual`); processed one
    /// cluster at a time to bound working RAM.
    RmqSharedBasis {
        rank: usize,
        sparse_fraction: f64,
        basis_precision: FactorPrecision,
        core_precision: FactorPrecision,
    },
    /// Clusters same-role, same-shape 2D tensors across layers into shared-core RMQ
    /// representations (`A_l * S * B_l + SparseResidual`); processed one cluster at a time.
    RmqSharedCore {
        rank: usize,
        sparse_fraction: f64,
        factor_precision: FactorPrecision,
    },
    /// Runs Morphological Adaptive Precision (MAP) across 2D tensors under a global
    /// target average bits-per-parameter budget.
    MapAdaptive {
        target_avg_bpp: f64,
        propagation_weight: f64,
        include_svd_rank: Option<usize>,
    },
    /// Selective Affinity-Gated Hybrid RMQ + Quantization: computes pairwise Grassmannian
    /// subspace affinity across each same-role cluster, applies RMQ Shared-Basis + sparse
    /// outlier residual ONLY when mean affinity `>= affinity_threshold`, and routes
    /// low-affinity clusters (and embeddings/heads) to blockwise `INT4_SYM (Q4_0)`.
    RmqAffinityGated {
        rank: usize,
        affinity_threshold: f64,
        sparse_fraction: f64,
        fallback_group_size: usize,
    },
    /// PROJECT RESONANCE: 3-bit asymmetric groupwise quantization + Hadamard incoherence (~3.25-3.50 bpp).
    Int3Hadamard {
        group_size: usize,
        hadamard_block: usize,
    },
    /// PROJECT RESONANCE: 2-bit asymmetric groupwise quantization + Hadamard incoherence (~2.25-2.50 bpp).
    Int2Hadamard {
        group_size: usize,
        hadamard_block: usize,
    },
    /// PROJECT RESONANCE: Packed base-3 ternary (5 trits/byte, ~1.725-1.85 bpp) + Hadamard incoherence.
    TernaryHadamard {
        group_size: usize,
        hadamard_block: usize,
    },
    /// PROJECT RESONANCE: Learned 1- or 2-stage Residual Vector Quantization + Hadamard (~1.25-2.25 bpp).
    VectorQuant {
        subvec_dim: usize,
        codebook_size: usize,
        num_stages: usize,
        group_size: usize,
        hadamard_block: usize,
    },
    /// PROJECT ECHO: 2-bit Hadamard base + compact INT8 low-rank SVD recovery adapter (+ optional sparse).
    Int2Echo {
        group_size: usize,
        hadamard_block: usize,
        echo_rank: usize,
        sparse_fraction: f64,
    },
    /// PROJECT RESONANCE Flagship (`QMR-300` → `QMR-150`): Two-pass streaming behavior-aware
    /// `MAP-B` sub-3-bit allocation strictly enforcing the complete serialized artifact BPP budget.
    ResonanceMapB {
        profile: ResonanceProfile,
        include_vq: bool,
        include_echo: bool,
        behavior_weights: BehaviorImportanceMap,
    },
    /// PROJECT EVENT HORIZON: Behavior-guided selective layer protection — quantizes base layers
    /// in `INT4_SYM (Q4_0)` while protecting high-drift layers (e.g., Layer 31) in `INT8_SYM`.
    BehaviorProtected {
        base_group_size: usize,
        protected_layers: Vec<usize>,
    },
}

impl TransformStrategy {
    pub fn descriptor(&self) -> TransformDescriptor {
        match self {
            Self::Fp16 => TransformDescriptor {
                name: "fp16",
                assumptions: "IEEE-754 binary16 range [-65504, 65504]; tensor-by-tensor streaming",
                deterministic: true,
                maturity: "conventional-baseline",
            },
            Self::Bf16 => TransformDescriptor {
                name: "bf16",
                assumptions: "BFloat16 dynamic range with 7-bit mantissa; tensor-by-tensor streaming",
                deterministic: true,
                maturity: "conventional-baseline",
            },
            Self::Int8Sym { .. } => TransformDescriptor {
                name: "int8_sym",
                assumptions: "Symmetric groupwise uniform quantization with f16 scales; tensor-by-tensor",
                deterministic: true,
                maturity: "conventional-baseline",
            },
            Self::Int4Sym { .. } => TransformDescriptor {
                name: "int4_sym",
                assumptions: "GGML Q4_0-style symmetric packed 4-bit blocks with f16 scales; tensor-by-tensor",
                deterministic: true,
                maturity: "conventional-baseline",
            },
            Self::Int4Asym { .. } => TransformDescriptor {
                name: "int4_asym",
                assumptions: "GGML Q4_1-style affine packed 4-bit blocks with f16 scale+min; tensor-by-tensor",
                deterministic: true,
                maturity: "conventional-baseline",
            },
            Self::LowRankSvd { .. } => TransformDescriptor {
                name: "low_rank_svd",
                assumptions: "Per-layer truncated SVD with symmetrically scaled quantized factors; tensor-by-tensor",
                deterministic: true,
                maturity: "conventional-baseline",
            },
            Self::RmqSharedBasis { .. } => TransformDescriptor {
                name: "rmq_shared_basis",
                assumptions: "Cluster-by-cluster 2D-HOOI shared orthonormal bases + outlier peeling + sparse residual",
                deterministic: true,
                maturity: "experimental-proposal",
            },
            Self::RmqSharedCore { .. } => TransformDescriptor {
                name: "rmq_shared_core",
                assumptions: "Cluster-by-cluster shared spectral core S with layer-specific A_l, B_l + sparse residual",
                deterministic: true,
                maturity: "experimental-proposal",
            },
            Self::MapAdaptive { .. } => TransformDescriptor {
                name: "map_adaptive",
                assumptions: "Sensitivity + downstream spectral error-propagation greedy byte-budget allocator",
                deterministic: true,
                maturity: "experimental-proposal",
            },
            Self::RmqAffinityGated { .. } => TransformDescriptor {
                name: "rmq_affinity_gated",
                assumptions: "Grassmannian subspace affinity gating: RMQ on correlated clusters, Q4_0/INT8 fallback on uncorrelated layers",
                deterministic: true,
                maturity: "experimental-proposal",
            },
            Self::Int3Hadamard { .. } => TransformDescriptor {
                name: "int3_hadamard",
                assumptions: "3-bit asymmetric groupwise quantization with deterministic blockwise Walsh-Hadamard incoherence",
                deterministic: true,
                maturity: "sub-3bit-baseline",
            },
            Self::Int2Hadamard { .. } => TransformDescriptor {
                name: "int2_hadamard",
                assumptions: "2-bit clipped asymmetric groupwise quantization with deterministic Walsh-Hadamard incoherence",
                deterministic: true,
                maturity: "sub-3bit-baseline",
            },
            Self::TernaryHadamard { .. } => TransformDescriptor {
                name: "ternary_hadamard",
                assumptions: "5-trit/byte base-3 Lloyd-Max ternary quantization (~1.725 bpp) with Walsh-Hadamard incoherence",
                deterministic: true,
                maturity: "experimental-sub-3bit",
            },
            Self::VectorQuant { .. } => TransformDescriptor {
                name: "vector_quant",
                assumptions: "Deterministic k-means++ 1/2-stage Residual Vector Quantization with FP16 codebooks & Hadamard",
                deterministic: true,
                maturity: "experimental-sub-3bit",
            },
            Self::Int2Echo { .. } => TransformDescriptor {
                name: "int2_echo",
                assumptions: "PROJECT ECHO: 2-bit Hadamard base + compact INT8 low-rank SVD recovery adapter",
                deterministic: true,
                maturity: "experimental-sub-3bit",
            },
            Self::ResonanceMapB { profile, .. } => TransformDescriptor {
                name: profile.code(),
                assumptions: "PROJECT RESONANCE MAP-B: behavior-aware heterogeneous sub-3-bit allocation enforcing complete artifact BPP",
                deterministic: true,
                maturity: "experimental-resonance",
            },
            Self::BehaviorProtected { .. } => TransformDescriptor {
                name: "behavior_protected",
                assumptions: "Q-Behavior selective layer protection: INT8_SYM on high-drift layers, Q4_0 on remaining layers",
                deterministic: true,
                maturity: "experimental-event-horizon",
            },
        }
    }
}

/// Self-declared transformation metadata required by the QML directive.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TransformDescriptor {
    pub name: &'static str,
    pub assumptions: &'static str,
    pub deterministic: bool,
    pub maturity: &'static str,
}

/// Per-tensor summary recorded inside a [`ForgeReport`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TransformedTensorSummary {
    pub name: String,
    pub shape: Vec<usize>,
    pub representation: String,
    pub relative_frobenius_error: Option<f64>,
    pub mean_matvec_rel_error: Option<f64>,
}

/// Reproducible experimental report produced by Q-Forge.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ForgeReport {
    pub descriptor: TransformDescriptor,
    pub model_id: String,
    pub random_seed: u64,
    pub source_file_bytes: u64,
    pub qmf_serialized_bytes: usize,
    pub qmf_sha256: String,
    pub total_parameters: u64,
    pub effective_qmf_bpp: f64,
    pub compression_ratio_vs_source: f64,
    pub shared_latent_count: usize,
    pub transformed_tensor_count: usize,
    pub mean_rel_frobenius_error: f64,
    pub mean_matvec_rel_error: f64,
    pub elapsed_millis: u64,
    pub tensors: Vec<TransformedTensorSummary>,
    /// Complete scratch-to-stage copy attempts during publication (`0` for in-memory forges).
    pub integrity_copy_attempts: u32,
    /// Reads that mismatched once and matched on re-read; non-zero indicates unstable host I/O.
    pub integrity_recovered_reads: u32,
    /// Payload blobs re-verified inside the staged artifact before publication.
    pub integrity_verified_blobs: u64,
}

/// Verification report produced by comparing a QMF v1 artifact directly against its source model.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CompareReport {
    pub qmf_model_id: String,
    pub transformation: String,
    pub qmf_sha256: String,
    pub tensors_compared: usize,
    pub source_file_bytes: u64,
    pub qmf_file_bytes: usize,
    pub total_parameters: u64,
    pub effective_qmf_bpp: f64,
    pub mean_rel_frobenius_error: f64,
    pub max_rel_frobenius_error: f64,
    pub mean_matvec_rel_error: f64,
    pub max_matvec_rel_error: f64,
}

#[derive(Debug)]
pub enum ForgeError {
    Payload(PayloadError),
    Qmf(QmfError),
    Matrix(qml_core::MatrixError),
    Cancelled,
    ResourcePressure {
        available_bytes: u64,
        min_required_bytes: u64,
        checkpoint_path: Option<PathBuf>,
    },
    Message(String),
}

impl fmt::Display for ForgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Payload(e) => write!(f, "model payload error: {e}"),
            Self::Qmf(e) => write!(f, "QMF error: {e}"),
            Self::Matrix(e) => write!(f, "matrix error: {e}"),
            Self::Cancelled => write!(f, "transformation cancelled by user"),
            Self::ResourcePressure {
                available_bytes,
                min_required_bytes,
                checkpoint_path,
            } => {
                let avail_gib = *available_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                let min_gib = *min_required_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                match checkpoint_path {
                    Some(p) => write!(
                        f,
                        "paused/stopped due to host memory pressure ({avail_gib:.2} GiB free < {min_gib:.2} GiB floor); checkpoint preserved at {}",
                        p.display()
                    ),
                    None => write!(
                        f,
                        "paused/stopped due to host memory pressure ({avail_gib:.2} GiB free < {min_gib:.2} GiB floor)"
                    ),
                }
            }
            Self::Message(m) => write!(f, "{m}"),
        }
    }
}

/// Hardware-aware thread, memory, and checkpoint policy for Q-Forge execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForgeResourcePolicy {
    /// Maximum worker threads inside Q-Forge Rayon pools (prevents OS DPC/thermal saturation).
    pub max_threads: usize,
    /// Minimum host free RAM required to continue streaming heavy tensors (`0` disables guard).
    pub min_free_ram_bytes: u64,
    /// Optional directory where Pass-1 sensitivity profiles and job checkpoints are saved/resumed.
    pub checkpoint_dir: Option<PathBuf>,
}

impl ForgeResourcePolicy {
    /// Returns the default laptop-safe thread ceiling: half of logical cores, clamped to `4..=12`.
    pub fn safe_default_threads() -> usize {
        let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
        (cores / 2).clamp(4, 12)
    }

    /// Adaptive policy scaled to source size: large checkpoints (`>= 2 GiB`) require at least
    /// `4 GiB` free host RAM by default; smaller fixtures require `256 MiB`.
    pub fn adaptive_for_source(source_bytes: u64) -> Self {
        let floor = if source_bytes >= 2 * 1024 * 1024 * 1024 {
            4 * 1024 * 1024 * 1024
        } else {
            256 * 1024 * 1024
        };
        Self {
            max_threads: Self::safe_default_threads(),
            min_free_ram_bytes: floor,
            checkpoint_dir: None,
        }
    }
}

impl Default for ForgeResourcePolicy {
    fn default() -> Self {
        Self {
            max_threads: Self::safe_default_threads(),
            min_free_ram_bytes: 256 * 1024 * 1024,
            checkpoint_dir: None,
        }
    }
}

/// Live telemetry snapshot emitted between tensors during Q-Forge compression.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ForgeJobTelemetry {
    pub operation: String,
    pub stage: String,
    pub tensor_name: String,
    pub completed_tensors: usize,
    pub total_tensors: usize,
    pub percent: f64,
    pub host_free_ram_bytes: u64,
    pub host_total_ram_bytes: u64,
    pub min_free_ram_bytes: u64,
    pub max_threads: usize,
    pub pressure_warning: bool,
    pub paused: bool,
    pub checkpoint_status: String,
}

/// Progress callback invoked by Q-Forge as `(completed_tensors, total_tensors, stage_label)`.
pub type ForgeProgressCallback = Arc<dyn Fn(usize, usize, &str) + Send + Sync>;

/// Rich live telemetry callback invoked by Q-Forge for CLI / GUI job managers.
pub type ForgeTelemetryCallback = Arc<dyn Fn(&ForgeJobTelemetry) + Send + Sync>;

/// Cooperative pause/cancellation, resource policy, and progress handle for Q-Forge.
pub struct ForgeControl {
    pub cancel: Arc<AtomicBool>,
    pub pause: Arc<AtomicBool>,
    pub resources: ForgeResourcePolicy,
    pub on_progress: Option<ForgeProgressCallback>,
    pub on_telemetry: Option<ForgeTelemetryCallback>,
}

impl Default for ForgeControl {
    fn default() -> Self {
        Self {
            cancel: Arc::new(AtomicBool::new(false)),
            pause: Arc::new(AtomicBool::new(false)),
            resources: ForgeResourcePolicy::default(),
            on_progress: None,
            on_telemetry: None,
        }
    }
}

impl ForgeControl {
    fn check_cancelled(&self) -> Result<(), ForgeError> {
        if self.cancel.load(Ordering::Relaxed) {
            Err(ForgeError::Cancelled)
        } else {
            Ok(())
        }
    }

    fn effective_min_free_ram(&self, source_bytes: u64) -> u64 {
        if source_bytes >= 2 * 1024 * 1024 * 1024
            && self.resources.min_free_ram_bytes
                == ForgeResourcePolicy::default().min_free_ram_bytes
        {
            4 * 1024 * 1024 * 1024
        } else {
            self.resources.min_free_ram_bytes
        }
    }

    fn report(&self, done: usize, total: usize, stage: &str) {
        if let Some(cb) = &self.on_progress {
            cb(done, total, stage);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_telemetry(
        &self,
        operation: &str,
        stage: &str,
        tensor_name: &str,
        done: usize,
        total: usize,
        source_bytes: u64,
        checkpoint_status: &str,
    ) -> Result<(u64, bool), ForgeError> {
        let mut sys = System::new_with_specifics(
            RefreshKind::nothing().with_memory(MemoryRefreshKind::everything()),
        );
        sys.refresh_memory();
        let avail = sys.available_memory();
        let host_total = sys.total_memory();
        let min_free = self.effective_min_free_ram(source_bytes);
        let warn = min_free > 0 && avail < min_free.saturating_add(512 * 1024 * 1024);
        let paused = self.pause.load(Ordering::Relaxed);
        let pct = if total > 0 {
            ((done as f64 / total as f64) * 100.0).clamp(0.0, 100.0)
        } else {
            0.0
        };
        if let Some(cb) = &self.on_telemetry {
            cb(&ForgeJobTelemetry {
                operation: operation.to_owned(),
                stage: stage.to_owned(),
                tensor_name: tensor_name.to_owned(),
                completed_tensors: done,
                total_tensors: total,
                percent: pct,
                host_free_ram_bytes: avail,
                host_total_ram_bytes: host_total,
                min_free_ram_bytes: min_free,
                max_threads: self.resources.max_threads.max(1),
                pressure_warning: warn,
                paused,
                checkpoint_status: checkpoint_status.to_owned(),
            });
        }
        Ok((avail, warn))
    }

    #[allow(clippy::too_many_arguments)]
    fn enforce_budget_and_pause(
        &self,
        operation: &str,
        stage: &str,
        tensor_name: &str,
        done: usize,
        total: usize,
        source_bytes: u64,
        checkpoint_status: &str,
        checkpoint_file: Option<&Path>,
    ) -> Result<(), ForgeError> {
        self.check_cancelled()?;
        let (avail, warn) = self.emit_telemetry(
            operation,
            stage,
            tensor_name,
            done,
            total,
            source_bytes,
            checkpoint_status,
        )?;
        let min_free = self.effective_min_free_ram(source_bytes);
        if min_free > 0 && avail < min_free {
            let saved_status_path = self.resources.checkpoint_dir.as_deref().and_then(|dir| {
                let mut sys = System::new_with_specifics(
                    RefreshKind::nothing().with_memory(MemoryRefreshKind::everything()),
                );
                sys.refresh_memory();
                let pct = if total > 0 {
                    ((done as f64 / total as f64) * 100.0).clamp(0.0, 100.0)
                } else {
                    0.0
                };
                save_job_status_snapshot(
                    Some(dir),
                    &ForgeJobTelemetry {
                        operation: operation.to_owned(),
                        stage: stage.to_owned(),
                        tensor_name: tensor_name.to_owned(),
                        completed_tensors: done,
                        total_tensors: total,
                        percent: pct,
                        host_free_ram_bytes: avail,
                        host_total_ram_bytes: sys.total_memory(),
                        min_free_ram_bytes: min_free,
                        max_threads: self.resources.max_threads.max(1),
                        pressure_warning: warn || true,
                        paused: true,
                        checkpoint_status: format!(
                            "{checkpoint_status} (suspended on RAM pressure)"
                        ),
                    },
                )
            });
            let resolved_ckpt = checkpoint_file
                .filter(|p| p.is_file())
                .map(Path::to_path_buf)
                .or(saved_status_path);
            return Err(ForgeError::ResourcePressure {
                available_bytes: avail,
                min_required_bytes: min_free,
                checkpoint_path: resolved_ckpt,
            });
        }
        while self.pause.load(Ordering::Relaxed) {
            self.check_cancelled()?;
            let _ = self.emit_telemetry(
                operation,
                stage,
                tensor_name,
                done,
                total,
                source_bytes,
                checkpoint_status,
            );
            std::thread::sleep(Duration::from_millis(150));
        }
        Ok(())
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct ResonancePass1Checkpoint {
    version: u32,
    model_id: String,
    strategy_name: String,
    seed: u64,
    source_file_bytes: u64,
    total_matrices: usize,
    completed_pass1: bool,
    profiles: Vec<ResonanceTensorProfile>,
}

fn pass1_checkpoint_path(dir: &Path) -> PathBuf {
    dir.join("resonance-pass1.ckpt.json")
}

pub fn forge_job_status_path(dir: &Path) -> PathBuf {
    dir.join("forge-job-status.json")
}

fn save_job_status_snapshot(dir: Option<&Path>, telemetry: &ForgeJobTelemetry) -> Option<PathBuf> {
    let dir = dir?;
    std::fs::create_dir_all(dir).ok()?;
    let path = forge_job_status_path(dir);
    let tmp = dir.join("forge-job-status.json.tmp");
    let bytes = serde_json::to_vec_pretty(telemetry).ok()?;
    std::fs::write(&tmp, bytes).ok()?;
    let _ = std::fs::rename(&tmp, &path);
    Some(path)
}

fn load_pass1_checkpoint(
    dir: Option<&Path>,
    model_id: &str,
    strategy_name: &str,
    seed: u64,
    source_file_bytes: u64,
    total_matrices: usize,
) -> Option<ResonancePass1Checkpoint> {
    let dir = dir?;
    let path = pass1_checkpoint_path(dir);
    let raw = std::fs::read(&path).ok()?;
    let parsed: ResonancePass1Checkpoint = serde_json::from_slice(&raw).ok()?;
    if parsed.version == 1
        && parsed.model_id == model_id
        && parsed.strategy_name == strategy_name
        && parsed.seed == seed
        && parsed.source_file_bytes == source_file_bytes
        && parsed.total_matrices == total_matrices
        && parsed.profiles.len() <= total_matrices
    {
        Some(parsed)
    } else {
        None
    }
}

fn save_pass1_checkpoint(dir: Option<&Path>, ckpt: &ResonancePass1Checkpoint) -> Option<PathBuf> {
    let dir = dir?;
    std::fs::create_dir_all(dir).ok()?;
    let path = pass1_checkpoint_path(dir);
    let tmp = dir.join("resonance-pass1.ckpt.json.tmp");
    let bytes = serde_json::to_vec_pretty(ckpt).ok()?;
    std::fs::write(&tmp, bytes).ok()?;
    let _ = std::fs::rename(&tmp, &path);
    Some(path)
}

impl std::error::Error for ForgeError {}
impl From<PayloadError> for ForgeError {
    fn from(v: PayloadError) -> Self {
        Self::Payload(v)
    }
}
impl From<QmfError> for ForgeError {
    fn from(v: QmfError) -> Self {
        Self::Qmf(v)
    }
}
impl From<qml_core::MatrixError> for ForgeError {
    fn from(v: qml_core::MatrixError) -> Self {
        Self::Matrix(v)
    }
}

/// Transform a read-only Safetensors stream into a validated QMF v1 archive and report.
///
/// Single-tensor strategies (`Fp16`, `Bf16`, `Int8Sym`, `Int4Sym`, `Int4Asym`, `LowRankSvd`)
/// and two-pass streaming `MapAdaptive` execute strictly **tensor-by-tensor** (holding only one
/// decoded matrix in memory at a time). RMQ strategies execute **cluster-by-cluster**.
pub fn forge_safetensors_to_qmf<R: Read + Seek>(
    reader: R,
    model_id: &str,
    source_license: &str,
    architecture: &str,
    strategy: &TransformStrategy,
    budget: &PayloadBudget,
    seed: u64,
) -> Result<(QmfArchiveV1, ForgeReport), ForgeError> {
    forge_safetensors_to_qmf_with_control(
        reader,
        model_id,
        source_license,
        architecture,
        strategy,
        budget,
        seed,
        &ForgeControl::default(),
    )
}

/// Transform a read-only Safetensors stream into a validated QMF v1 archive with
/// cooperative cancellation and per-tensor progress reporting.
#[allow(clippy::too_many_arguments)]
pub fn forge_safetensors_to_qmf_with_control<R: Read + Seek>(
    reader: R,
    model_id: &str,
    source_license: &str,
    architecture: &str,
    strategy: &TransformStrategy,
    budget: &PayloadBudget,
    seed: u64,
    control: &ForgeControl,
) -> Result<(QmfArchiveV1, ForgeReport), ForgeError> {
    let mut file = SafetensorsFile::open(reader, budget)?;
    let (archive, report) = forge_source_internal(
        &mut file,
        model_id,
        source_license,
        architecture,
        strategy,
        budget,
        seed,
        None,
        control,
        true,
        None,
    )?;
    Ok((archive.into_memory()?, report))
}

/// Transform a single `.safetensors` file, sharded `model.safetensors.index.json`, or model
/// directory directly to an atomic QMF v1 file on disk (zero duplicate full-file serialization
/// in RAM), optionally applying Activation-Aware Blockwise Cholesky GPTQ + Hadamard calibration!
#[allow(clippy::too_many_arguments)]
pub fn forge_path_to_file_atomic(
    source_path: &Path,
    output_path: &Path,
    model_id: &str,
    source_license: &str,
    architecture: &str,
    strategy: &TransformStrategy,
    budget: &PayloadBudget,
    seed: u64,
    calibration: Option<&ModelCalibrationProfile>,
    control: &ForgeControl,
) -> Result<ForgeReport, ForgeError> {
    forge_path_to_file_atomic_with_options(
        source_path,
        output_path,
        model_id,
        source_license,
        architecture,
        strategy,
        budget,
        seed,
        calibration,
        control,
        &DiskBuildOptions::for_output(output_path),
        false,
    )
}

/// Explicit artifact/scratch limits and overwrite authorization; quantizer mathematics are unchanged.
#[allow(clippy::too_many_arguments)]
pub fn forge_path_to_file_atomic_with_options(
    source_path: &Path,
    output_path: &Path,
    model_id: &str,
    source_license: &str,
    architecture: &str,
    strategy: &TransformStrategy,
    budget: &PayloadBudget,
    seed: u64,
    calibration: Option<&ModelCalibrationProfile>,
    control: &ForgeControl,
    options: &DiskBuildOptions,
    overwrite: bool,
) -> Result<ForgeReport, ForgeError> {
    let mut options = options.clone();
    options.cancel = Arc::clone(&control.cancel);
    let mut bounded_budget = *budget;
    bounded_budget.max_tensor_bytes = bounded_budget
        .max_tensor_bytes
        .min(options.limits.max_tensor_bytes);
    let budget = &bounded_budget;
    let mut source = SafetensorsSource::open(source_path, budget)?;
    let mut sources = source.source_paths();
    if source_path.is_dir() {
        let index = source_path.join("model.safetensors.index.json");
        if index.exists() {
            sources.push(index);
        }
    } else {
        sources.push(source_path.to_owned());
    }
    for path in &sources {
        qml_core::publication::validate_destination(output_path, Some(path))
            .map_err(|e| ForgeError::Message(e.to_string()))?;
    }
    let (archive, mut report) = forge_source_internal(
        &mut source,
        model_id,
        source_license,
        architecture,
        strategy,
        budget,
        seed,
        calibration,
        control,
        false,
        Some(options),
    )?;
    control.report(
        report.transformed_tensor_count,
        report.transformed_tensor_count,
        "before-publication",
    );
    control.check_cancelled()?;
    for path in &sources {
        qml_core::publication::validate_destination(output_path, Some(path))
            .map_err(|e| ForgeError::Message(e.to_string()))?;
    }
    let disk = match archive {
        ConstructionResult::Disk(d) => d,
        _ => return Err(ForgeError::Message("expected disk artifact".into())),
    };
    let (written, sha_hex, integrity) =
        disk.publish_with_report(output_path, &sources, overwrite)?;
    report.integrity_copy_attempts = integrity.copy_attempts;
    report.integrity_recovered_reads =
        integrity.recovered_scratch_reads + integrity.recovered_stage_reads;
    report.integrity_verified_blobs = integrity.verified_blobs;
    report.qmf_serialized_bytes = written;
    report.qmf_sha256 = sha_hex;
    report.effective_qmf_bpp = if report.total_parameters > 0 {
        (written as f64 * 8.0) / report.total_parameters as f64
    } else {
        0.0
    };
    report.compression_ratio_vs_source = report.source_file_bytes as f64 / written.max(1) as f64;
    Ok(report)
}

enum ConstructionResult {
    Memory(QmfArchiveV1),
    Disk(DiskArtifact),
}
impl ConstructionResult {
    fn manifest(&self) -> &QmfManifest {
        match self {
            Self::Memory(a) => a.manifest(),
            Self::Disk(d) => d.manifest(),
        }
    }
    fn into_memory(self) -> Result<QmfArchiveV1, ForgeError> {
        match self {
            Self::Memory(a) => Ok(a),
            _ => Err(ForgeError::Message("expected memory archive".into())),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn forge_source_internal<S: TensorStreamSource>(
    file: &mut S,
    model_id: &str,
    source_license: &str,
    architecture: &str,
    strategy: &TransformStrategy,
    budget: &PayloadBudget,
    seed: u64,
    calibration: Option<&ModelCalibrationProfile>,
    control: &ForgeControl,
    in_memory_roundtrip: bool,
    disk_options: Option<DiskBuildOptions>,
) -> Result<(ConstructionResult, ForgeReport), ForgeError> {
    control.check_cancelled()?;
    let start = Instant::now();
    let meta = file.metadata().clone();
    let descriptor = strategy.descriptor();
    let total_tensors = meta.tensors.len().max(1);
    let mut processed_tensors = 0usize;
    let operation_label = descriptor.name.to_owned();
    let ckpt_dir = control.resources.checkpoint_dir.as_deref();
    let ckpt_file_hint = ckpt_dir.map(pass1_checkpoint_path);
    let rayon_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(control.resources.max_threads.max(1))
        .build()
        .map_err(|e| ForgeError::Message(format!("failed to build bounded worker pool: {e}")))?;

    let mut builder = match disk_options {
        Some(options) => QmfV1Builder::new_disk(
            model_id,
            "safetensors",
            source_license,
            architecture,
            descriptor.name,
            seed,
            options,
        )?,
        None => QmfV1Builder::new(
            model_id,
            "safetensors",
            source_license,
            architecture,
            descriptor.name,
            seed,
        ),
    };
    builder.insert_metadata("assumptions", descriptor.assumptions);
    builder.insert_metadata("maturity", descriptor.maturity);
    if let Some(cal) = calibration {
        builder.insert_metadata("activation_calibrated", "true");
        builder.insert_metadata("calibration_tokens", cal.calibration_tokens.to_string());
    }

    let mut total_params = 0_u64;
    let mut tensor_summaries: Vec<TransformedTensorSummary> =
        Vec::with_capacity(meta.tensors.len());
    let mut sum_frob = 0.0_f64;
    let mut sum_mv = 0.0_f64;
    let mut mat_count = 0_usize;

    // Separate tensor names by dimensionality using metadata only (zero payload loaded yet).
    // Protected 2D control weights (MoE routers, LFM3 attention head gates) are routed
    // through `protected_2d_infos` so they stay high-precision FP16/BF16 in all compression strategies.
    let mut matrix_infos = Vec::new();
    let mut protected_2d_infos = Vec::new();
    let mut vector_infos = Vec::new();
    for info in &meta.tensors {
        let count = qml_model::tensor_element_count(info)?;
        total_params = total_params
            .checked_add(count)
            .ok_or(QmfError::PayloadTooLarge)?;
        if info.shape.len() == 2 && info.shape[0] > 0 && info.shape[1] > 0 {
            if classify_tensor_name(&info.name)
                .1
                .is_protected_control_weight()
            {
                protected_2d_infos.push(info.clone());
            } else {
                matrix_infos.push(info.clone());
            }
        } else {
            vector_infos.push(info.clone());
        }
    }

    // 1. Stream 1D/non-2D vectors and protected 2D control weights cleanly, then drop immediately.
    for info in &vector_infos {
        control.enforce_budget_and_pause(
            &operation_label,
            "vectors",
            &info.name,
            processed_tensors,
            total_tensors,
            meta.file_bytes,
            "streaming 1D tensors",
            ckpt_file_hint.as_deref(),
        )?;
        let vals = file.read_tensor_f64(&info.name, budget)?;
        let shape_usize: Vec<usize> = info.shape.iter().map(|&d| d as usize).collect();
        let f32_vals: Vec<f32> = vals.into_iter().map(|v| v as f32).collect();
        builder.add_dense_f32(info.name.clone(), shape_usize.clone(), &f32_vals)?;
        tensor_summaries.push(TransformedTensorSummary {
            name: info.name.clone(),
            shape: shape_usize,
            representation: "QMF_DENSE_F32".to_owned(),
            relative_frobenius_error: Some(0.0),
            mean_matvec_rel_error: None,
        });
        processed_tensors += 1;
        control.report(processed_tensors, total_tensors, &info.name);
    }

    for info in &protected_2d_infos {
        control.enforce_budget_and_pause(
            &operation_label,
            "control-2d",
            &info.name,
            processed_tensors,
            total_tensors,
            meta.file_bytes,
            "streaming protected control matrices",
            ckpt_file_hint.as_deref(),
        )?;
        let mat = file.read_tensor_matrix(&info.name, budget)?;
        let probes = deterministic_probe_vectors(mat.cols(), 4, seed);
        let (rep_name, mv) = if matches!(strategy, TransformStrategy::Fp16) {
            let op = rayon_pool.install(|| Fp16Matrix::quantize(&mat));
            let mv = if in_memory_roundtrip {
                evaluate_operator(&mat, &op, &probes, 0)?.mean_matvec_rel_error
            } else {
                0.0
            };
            builder.add_fp16(info.name.clone(), &op)?;
            ("QMF_FP16_PROTECTED".to_owned(), mv)
        } else {
            let op = rayon_pool.install(|| Bf16Matrix::quantize(&mat));
            let mv = if in_memory_roundtrip {
                evaluate_operator(&mat, &op, &probes, 0)?.mean_matvec_rel_error
            } else {
                0.0
            };
            builder.add_bf16(info.name.clone(), &op)?;
            ("QMF_BF16_PROTECTED".to_owned(), mv)
        };
        sum_frob += mv;
        sum_mv += mv;
        mat_count += 1;
        tensor_summaries.push(TransformedTensorSummary {
            name: info.name.clone(),
            shape: vec![mat.rows(), mat.cols()],
            representation: rep_name,
            relative_frobenius_error: Some(mv),
            mean_matvec_rel_error: Some(mv),
        });
        processed_tensors += 1;
        control.report(processed_tensors, total_tensors, &info.name);
    }

    // 2. Transform 2D matrices with memory-bounded streaming per strategy.
    match strategy {
        TransformStrategy::Fp16
        | TransformStrategy::Bf16
        | TransformStrategy::Int8Sym { .. }
        | TransformStrategy::Int4Sym { .. }
        | TransformStrategy::Int4Asym { .. }
        | TransformStrategy::LowRankSvd { .. }
        | TransformStrategy::Int3Hadamard { .. }
        | TransformStrategy::Int2Hadamard { .. }
        | TransformStrategy::TernaryHadamard { .. }
        | TransformStrategy::VectorQuant { .. }
        | TransformStrategy::Int2Echo { .. }
        | TransformStrategy::BehaviorProtected { .. } => {
            for (idx, info) in matrix_infos.iter().enumerate() {
                control.enforce_budget_and_pause(
                    &operation_label,
                    "quantizing",
                    &info.name,
                    processed_tensors,
                    total_tensors,
                    meta.file_bytes,
                    "single-pass streaming",
                    ckpt_file_hint.as_deref(),
                )?;
                let mat = file.read_tensor_matrix(&info.name, budget)?;
                let probes = deterministic_probe_vectors(mat.cols(), 4, seed);
                let (rep_name, rel_frob, mv_err) = match strategy {
                    TransformStrategy::Fp16 => {
                        let op = rayon_pool.install(|| Fp16Matrix::quantize(&mat));
                        let mv = if in_memory_roundtrip {
                            evaluate_operator(&mat, &op, &probes, 0)?.mean_matvec_rel_error
                        } else {
                            0.0
                        };
                        builder.add_fp16(info.name.clone(), &op)?;
                        ("QMF_FP16".to_owned(), mv, mv)
                    }
                    TransformStrategy::Bf16 => {
                        let op = rayon_pool.install(|| Bf16Matrix::quantize(&mat));
                        let mv = if in_memory_roundtrip {
                            evaluate_operator(&mat, &op, &probes, 0)?.mean_matvec_rel_error
                        } else {
                            0.0
                        };
                        builder.add_bf16(info.name.clone(), &op)?;
                        ("QMF_BF16".to_owned(), mv, mv)
                    }
                    TransformStrategy::Int8Sym { group_size } => {
                        let op =
                            rayon_pool.install(|| Int8SymMatrix::quantize(&mat, *group_size))?;
                        let ev = evaluate_operator(&mat, &op, &probes, 0)?;
                        builder.add_int8_sym(info.name.clone(), &op)?;
                        (
                            "QMF_INT8_SYM".to_owned(),
                            ev.relative_frobenius_error,
                            ev.mean_matvec_rel_error,
                        )
                    }
                    TransformStrategy::Int4Sym { group_size } => {
                        let cal_stats = calibration
                            .and_then(|c| c.get(&info.name))
                            .filter(|s| s.cols == mat.cols());
                        let op = rayon_pool.install(|| {
                            if let Some(stats) = cal_stats {
                                quantize_int4_sym_gptq(&mat, *group_size, stats, 0.01)
                            } else {
                                Int4SymGroupMatrix::quantize(&mat, *group_size)
                            }
                        })?;
                        let mv = fast_matvec_rel_error(&mat, &op, &probes)?;
                        builder.add_int4_sym(info.name.clone(), &op)?;
                        ("QMF_INT4_SYM".to_owned(), mv, mv)
                    }
                    TransformStrategy::Int4Asym { group_size } => {
                        let op = Int4AsymGroupMatrix::quantize(&mat, *group_size)?;
                        let ev = evaluate_operator(&mat, &op, &probes, 0)?;
                        builder.add_int4_asym(info.name.clone(), &op)?;
                        (
                            "QMF_INT4_ASYM".to_owned(),
                            ev.relative_frobenius_error,
                            ev.mean_matvec_rel_error,
                        )
                    }
                    TransformStrategy::LowRankSvd { rank, precision } => {
                        let r = (*rank).max(1).min(mat.rows().min(mat.cols()));
                        let op = LowRankSvdMatrix::from_matrix(
                            &mat,
                            r,
                            *precision,
                            seed.wrapping_add(idx as u64),
                        )?;
                        let ev = evaluate_operator(&mat, &op, &probes, 0)?;
                        builder.add_low_rank_svd(info.name.clone(), &op)?;
                        (
                            "QMF_SVD".to_owned(),
                            ev.relative_frobenius_error,
                            ev.mean_matvec_rel_error,
                        )
                    }
                    TransformStrategy::Int3Hadamard {
                        group_size,
                        hadamard_block,
                    } => {
                        let had = HadamardSpec::new(
                            *hadamard_block,
                            seed ^ (idx as u64).wrapping_mul(0x9e37_79b9),
                        );
                        let cal_stats = calibration
                            .and_then(|c| c.get(&info.name))
                            .filter(|s| s.cols == mat.cols());
                        let op = rayon_pool.install(|| {
                            if let Some(stats) = cal_stats {
                                quantize_int3_gptq(&mat, *group_size, had, stats, 0.01)
                            } else {
                                Int3AsymGroupMatrix::quantize(&mat, *group_size, had)
                            }
                        })?;
                        let mv = fast_matvec_rel_error(&mat, &op, &probes)?;
                        builder.add_int3_asym(info.name.clone(), &op)?;
                        (op.method_name().to_owned(), mv, mv)
                    }
                    TransformStrategy::Int2Hadamard {
                        group_size,
                        hadamard_block,
                    } => {
                        let had = HadamardSpec::new(
                            *hadamard_block,
                            seed ^ (idx as u64).wrapping_mul(0x9e37_79b9),
                        );
                        let cal_stats = calibration
                            .and_then(|c| c.get(&info.name))
                            .filter(|s| s.cols == mat.cols());
                        let op = rayon_pool.install(|| {
                            if let Some(stats) = cal_stats {
                                quantize_int2_gptq(&mat, *group_size, had, stats, 0.01)
                            } else {
                                Int2AsymGroupMatrix::quantize(&mat, *group_size, had)
                            }
                        })?;
                        let mv = fast_matvec_rel_error(&mat, &op, &probes)?;
                        builder.add_int2_asym(info.name.clone(), &op)?;
                        (op.method_name().to_owned(), mv, mv)
                    }
                    TransformStrategy::TernaryHadamard {
                        group_size,
                        hadamard_block,
                    } => {
                        let had = HadamardSpec::new(
                            *hadamard_block,
                            seed ^ (idx as u64).wrapping_mul(0x9e37_79b9),
                        );
                        let cal_stats = calibration
                            .and_then(|c| c.get(&info.name))
                            .filter(|s| s.cols == mat.cols());
                        let op = rayon_pool.install(|| {
                            if let Some(stats) = cal_stats {
                                quantize_ternary_gptq(&mat, *group_size, had, stats, 0.01)
                            } else {
                                TernaryPackedMatrix::quantize(&mat, *group_size, had)
                            }
                        })?;
                        let mv = fast_matvec_rel_error(&mat, &op, &probes)?;
                        builder.add_ternary_packed(info.name.clone(), &op)?;
                        (op.method_name().to_owned(), mv, mv)
                    }
                    TransformStrategy::VectorQuant {
                        subvec_dim,
                        codebook_size,
                        num_stages,
                        group_size,
                        hadamard_block,
                    } => {
                        let had = HadamardSpec::new(
                            *hadamard_block,
                            seed ^ (idx as u64).wrapping_mul(0x9e37_79b9),
                        );
                        let cal_stats = calibration
                            .and_then(|c| c.get(&info.name))
                            .filter(|s| s.cols == mat.cols());
                        let op = if let Some(stats) = cal_stats {
                            fit_vq_calibrated(
                                &mat,
                                *subvec_dim,
                                *codebook_size,
                                *num_stages,
                                *group_size,
                                had,
                                stats,
                                seed.wrapping_add(idx as u64),
                            )?
                        } else {
                            VectorQuantMatrix::fit(
                                &mat,
                                *subvec_dim,
                                *codebook_size,
                                *num_stages,
                                *group_size,
                                had,
                                seed.wrapping_add(idx as u64),
                            )?
                        };
                        let mv = fast_matvec_rel_error(&mat, &op, &probes)?;
                        builder.add_vector_quant(info.name.clone(), &op)?;
                        (op.method_name().to_owned(), mv, mv)
                    }
                    TransformStrategy::Int2Echo {
                        group_size,
                        hadamard_block,
                        echo_rank,
                        sparse_fraction,
                    } => {
                        let had = HadamardSpec::new(
                            *hadamard_block,
                            seed ^ (idx as u64).wrapping_mul(0x9e37_79b9),
                        );
                        let cal_stats = calibration
                            .and_then(|c| c.get(&info.name))
                            .filter(|s| s.cols == mat.cols());
                        let op = if let Some(stats) = cal_stats {
                            let base = quantize_int2_gptq(&mat, *group_size, had, stats, 0.01)?;
                            fit_echo_calibrated(
                                &mat,
                                EchoBaseOperator::Int2Asym(base),
                                stats,
                                *echo_rank,
                                *sparse_fraction,
                                seed.wrapping_add(idx as u64),
                            )?
                        } else {
                            let base = Int2AsymGroupMatrix::quantize(&mat, *group_size, had)?;
                            EchoCorrectedMatrix::fit(
                                &mat,
                                EchoBaseOperator::Int2Asym(base),
                                *echo_rank,
                                *sparse_fraction,
                                seed.wrapping_add(idx as u64),
                            )?
                        };
                        let mv = fast_matvec_rel_error(&mat, &op, &probes)?;
                        builder.add_echo_corrected(info.name.clone(), &op)?;
                        (op.method_name().to_owned(), mv, mv)
                    }
                    TransformStrategy::BehaviorProtected {
                        base_group_size,
                        protected_layers,
                    } => {
                        let (layer_opt, _) = classify_tensor_name(&info.name);
                        if layer_opt.is_some_and(|l| protected_layers.contains(&l)) {
                            let op = Int8SymMatrix::quantize(&mat, 64)?;
                            let mv = fast_matvec_rel_error(&mat, &op, &probes)?;
                            builder.add_int8_sym(info.name.clone(), &op)?;
                            ("QMF_INT8_SYM_PROTECTED".to_owned(), mv, mv)
                        } else {
                            let op = Int4SymGroupMatrix::quantize(&mat, *base_group_size)?;
                            let mv = fast_matvec_rel_error(&mat, &op, &probes)?;
                            builder.add_int4_sym(info.name.clone(), &op)?;
                            ("QMF_INT4_SYM".to_owned(), mv, mv)
                        }
                    }
                    _ => unreachable!(),
                };
                sum_frob += rel_frob;
                sum_mv += mv_err;
                mat_count += 1;
                tensor_summaries.push(TransformedTensorSummary {
                    name: info.name.clone(),
                    shape: vec![mat.rows(), mat.cols()],
                    representation: rep_name,
                    relative_frobenius_error: Some(rel_frob),
                    mean_matvec_rel_error: Some(mv_err),
                });
                // `mat` drops here before loading the next tensor!
                processed_tensors += 1;
                control.report(processed_tensors, total_tensors, &info.name);
                let _ = control.emit_telemetry(
                    &operation_label,
                    "quantizing",
                    &info.name,
                    processed_tensors,
                    total_tensors,
                    meta.file_bytes,
                    "single-pass streaming",
                );
            }
        }
        TransformStrategy::RmqSharedBasis {
            rank,
            sparse_fraction,
            basis_precision,
            core_precision,
        } => {
            // Group metadata by (LayerRole, rows, cols) and process ONE cluster at a time!
            type ClusterKey = (LayerRole, usize, usize);
            let mut groups: BTreeMap<ClusterKey, Vec<String>> = BTreeMap::new();
            for info in &matrix_infos {
                let (_, role) = classify_tensor_name(&info.name);
                groups
                    .entry((role, info.shape[0] as usize, info.shape[1] as usize))
                    .or_default()
                    .push(info.name.clone());
            }
            for ((role, rows, cols), names) in groups {
                control.check_cancelled()?;
                control.report(
                    processed_tensors,
                    total_tensors,
                    &format!("RMQ gated cluster: {} ({}x{})", role.as_str(), rows, cols),
                );
                let cluster_mats: Vec<DenseMatrix> = names
                    .iter()
                    .map(|n| file.read_tensor_matrix(n, budget))
                    .collect::<Result<_, _>>()?;
                let probes = deterministic_probe_vectors(cols, 4, seed);
                if cluster_mats.len() >= 2 {
                    let refs: Vec<&DenseMatrix> = cluster_mats.iter().collect();
                    let r = (*rank).max(1).min(rows.min(cols));
                    let residual_kind = if *sparse_fraction > 0.0 {
                        RmqResidualKind::SparseTopFraction {
                            fraction: *sparse_fraction,
                        }
                    } else {
                        RmqResidualKind::None
                    };
                    let cluster = RmqSharedBasisCluster::fit(
                        &refs,
                        RmqSharedBasisConfig {
                            left_rank: r,
                            right_rank: r,
                            hooi_iters: 2,
                            basis_precision: *basis_precision,
                            core_precision: *core_precision,
                            residual_kind,
                            seed,
                        },
                    )?;
                    for (local_i, (name, mat)) in names.iter().zip(&cluster_mats).enumerate() {
                        let op = cluster.layer(local_i).unwrap();
                        let ev = evaluate_operator(mat, &op, &probes, 0)?;
                        sum_frob += ev.relative_frobenius_error;
                        sum_mv += ev.mean_matvec_rel_error;
                        mat_count += 1;
                        tensor_summaries.push(TransformedTensorSummary {
                            name: name.clone(),
                            shape: vec![rows, cols],
                            representation: op.method_name().to_owned(),
                            relative_frobenius_error: Some(ev.relative_frobenius_error),
                            mean_matvec_rel_error: Some(ev.mean_matvec_rel_error),
                        });
                    }
                    let cluster_id = format!("{}_{rows}x{cols}", role.as_str());
                    builder.add_rmq_shared_basis_cluster(&cluster_id, &names, &cluster)?;
                } else {
                    let mat = &cluster_mats[0];
                    let op = Int8SymMatrix::quantize(mat, 64)?;
                    let ev = evaluate_operator(mat, &op, &probes, 0)?;
                    builder.add_int8_sym(names[0].clone(), &op)?;
                    sum_frob += ev.relative_frobenius_error;
                    sum_mv += ev.mean_matvec_rel_error;
                    mat_count += 1;
                    tensor_summaries.push(TransformedTensorSummary {
                        name: names[0].clone(),
                        shape: vec![rows, cols],
                        representation: "QMF_INT8_SYM".to_owned(),
                        relative_frobenius_error: Some(ev.relative_frobenius_error),
                        mean_matvec_rel_error: Some(ev.mean_matvec_rel_error),
                    });
                }
                // Entire cluster drops here before loading the next role cluster!
            }
        }
        TransformStrategy::RmqSharedCore {
            rank,
            sparse_fraction,
            factor_precision,
        } => {
            type ClusterKey = (LayerRole, usize, usize);
            let mut groups: BTreeMap<ClusterKey, Vec<String>> = BTreeMap::new();
            for info in &matrix_infos {
                let (_, role) = classify_tensor_name(&info.name);
                groups
                    .entry((role, info.shape[0] as usize, info.shape[1] as usize))
                    .or_default()
                    .push(info.name.clone());
            }
            for ((role, rows, cols), names) in groups {
                control.check_cancelled()?;
                control.report(
                    processed_tensors,
                    total_tensors,
                    &format!("RMQ gated cluster: {} ({}x{})", role.as_str(), rows, cols),
                );
                let cluster_mats: Vec<DenseMatrix> = names
                    .iter()
                    .map(|n| file.read_tensor_matrix(n, budget))
                    .collect::<Result<_, _>>()?;
                let probes = deterministic_probe_vectors(cols, 4, seed);
                if cluster_mats.len() >= 2 {
                    let refs: Vec<&DenseMatrix> = cluster_mats.iter().collect();
                    let r = (*rank).max(1).min(rows.min(cols));
                    let residual_kind = if *sparse_fraction > 0.0 {
                        RmqResidualKind::SparseTopFraction {
                            fraction: *sparse_fraction,
                        }
                    } else {
                        RmqResidualKind::None
                    };
                    let cluster = RmqSharedCoreCluster::fit(
                        &refs,
                        r,
                        *factor_precision,
                        residual_kind,
                        seed,
                    )?;
                    for (local_i, (name, mat)) in names.iter().zip(&cluster_mats).enumerate() {
                        let op = cluster.layer(local_i).unwrap();
                        let ev = evaluate_operator(mat, &op, &probes, 0)?;
                        sum_frob += ev.relative_frobenius_error;
                        sum_mv += ev.mean_matvec_rel_error;
                        mat_count += 1;
                        tensor_summaries.push(TransformedTensorSummary {
                            name: name.clone(),
                            shape: vec![rows, cols],
                            representation: op.method_name().to_owned(),
                            relative_frobenius_error: Some(ev.relative_frobenius_error),
                            mean_matvec_rel_error: Some(ev.mean_matvec_rel_error),
                        });
                    }
                    let cluster_id = format!("{}_{rows}x{cols}", role.as_str());
                    builder.add_rmq_shared_core_cluster(&cluster_id, &names, &cluster)?;
                } else {
                    let mat = &cluster_mats[0];
                    let op = Int8SymMatrix::quantize(mat, 64)?;
                    let ev = evaluate_operator(mat, &op, &probes, 0)?;
                    builder.add_int8_sym(names[0].clone(), &op)?;
                    sum_frob += ev.relative_frobenius_error;
                    sum_mv += ev.mean_matvec_rel_error;
                    mat_count += 1;
                    tensor_summaries.push(TransformedTensorSummary {
                        name: names[0].clone(),
                        shape: vec![rows, cols],
                        representation: "QMF_INT8_SYM".to_owned(),
                        relative_frobenius_error: Some(ev.relative_frobenius_error),
                        mean_matvec_rel_error: Some(ev.mean_matvec_rel_error),
                    });
                }
            }
        }
        TransformStrategy::MapAdaptive {
            target_avg_bpp,
            propagation_weight,
            include_svd_rank,
        } => {
            if !matrix_infos.is_empty() {
                let map_cfg = MapConfig {
                    target_avg_bpp: *target_avg_bpp,
                    propagation_weight: *propagation_weight,
                    include_svd_rank: *include_svd_rank,
                    seed,
                };
                // Pass 1 (streaming): profile one matrix at a time and drop dense weights immediately.
                let mut profiles = Vec::with_capacity(matrix_infos.len());
                for (idx, info) in matrix_infos.iter().enumerate() {
                    control.check_cancelled()?;
                    control.report(
                        processed_tensors,
                        total_tensors,
                        &format!("MAP pass 1/2: {}", info.name),
                    );
                    let mat = file.read_tensor_matrix(&info.name, budget)?;
                    profiles.push(profile_layer_for_map(&info.name, idx, &mat, &map_cfg)?);
                }
                let plan = allocate_from_profiles(&profiles, &map_cfg)?;

                // Pass 2 (streaming): re-read one matrix at a time and encode ONLY its chosen tier.
                for (idx, alloc) in plan.allocations.iter().enumerate() {
                    control.check_cancelled()?;
                    let name = &matrix_infos[idx].name;
                    let mat = file.read_tensor_matrix(name, budget)?;
                    let probes = deterministic_probe_vectors(mat.cols(), 4, seed);
                    let (rep_name, rel_frob, mv_err) = match alloc.selected.method.as_str() {
                        "FP16" => {
                            let op = Fp16Matrix::quantize(&mat);
                            let ev = evaluate_operator(&mat, &op, &probes, 0)?;
                            builder.add_fp16(name.clone(), &op)?;
                            (
                                "QMF_FP16",
                                ev.relative_frobenius_error,
                                ev.mean_matvec_rel_error,
                            )
                        }
                        "BF16" => {
                            let op = Bf16Matrix::quantize(&mat);
                            let ev = evaluate_operator(&mat, &op, &probes, 0)?;
                            builder.add_bf16(name.clone(), &op)?;
                            (
                                "QMF_BF16",
                                ev.relative_frobenius_error,
                                ev.mean_matvec_rel_error,
                            )
                        }
                        "INT8_SYM" => {
                            let op = Int8SymMatrix::quantize(&mat, 64)?;
                            let ev = evaluate_operator(&mat, &op, &probes, 0)?;
                            builder.add_int8_sym(name.clone(), &op)?;
                            (
                                "QMF_INT8_SYM",
                                ev.relative_frobenius_error,
                                ev.mean_matvec_rel_error,
                            )
                        }
                        "INT4_ASYM_G32(Q4_1)" => {
                            let op = Int4AsymGroupMatrix::quantize(&mat, 32)?;
                            let ev = evaluate_operator(&mat, &op, &probes, 0)?;
                            builder.add_int4_asym(name.clone(), &op)?;
                            (
                                "QMF_INT4_ASYM",
                                ev.relative_frobenius_error,
                                ev.mean_matvec_rel_error,
                            )
                        }
                        "INT4_SYM_G128" => {
                            let op = Int4SymGroupMatrix::quantize(&mat, 128)?;
                            let ev = evaluate_operator(&mat, &op, &probes, 0)?;
                            builder.add_int4_sym(name.clone(), &op)?;
                            (
                                "QMF_INT4_SYM",
                                ev.relative_frobenius_error,
                                ev.mean_matvec_rel_error,
                            )
                        }
                        "SVD_INT8" => {
                            let r = include_svd_rank
                                .unwrap_or(8)
                                .max(1)
                                .min(mat.rows().min(mat.cols()));
                            let op = LowRankSvdMatrix::from_matrix(
                                &mat,
                                r,
                                FactorPrecision::Int8Sym,
                                seed + idx as u64,
                            )?;
                            let ev = evaluate_operator(&mat, &op, &probes, 0)?;
                            builder.add_low_rank_svd(name.clone(), &op)?;
                            (
                                "QMF_SVD",
                                ev.relative_frobenius_error,
                                ev.mean_matvec_rel_error,
                            )
                        }
                        _ => {
                            let op = Int4SymGroupMatrix::quantize(&mat, 32)?;
                            let ev = evaluate_operator(&mat, &op, &probes, 0)?;
                            builder.add_int4_sym(name.clone(), &op)?;
                            (
                                "QMF_INT4_SYM",
                                ev.relative_frobenius_error,
                                ev.mean_matvec_rel_error,
                            )
                        }
                    };
                    sum_frob += rel_frob;
                    sum_mv += mv_err;
                    mat_count += 1;
                    processed_tensors += 1;
                    control.report(processed_tensors, total_tensors, name);
                    tensor_summaries.push(TransformedTensorSummary {
                        name: name.clone(),
                        shape: vec![mat.rows(), mat.cols()],
                        representation: rep_name.to_owned(),
                        relative_frobenius_error: Some(rel_frob),
                        mean_matvec_rel_error: Some(mv_err),
                    });
                }
            }
        }
        TransformStrategy::RmqAffinityGated {
            rank,
            affinity_threshold,
            sparse_fraction,
            fallback_group_size,
        } => {
            type ClusterKey = (LayerRole, usize, usize);
            let mut groups: BTreeMap<ClusterKey, Vec<String>> = BTreeMap::new();
            for info in &matrix_infos {
                let (_, role) = classify_tensor_name(&info.name);
                groups
                    .entry((role, info.shape[0] as usize, info.shape[1] as usize))
                    .or_default()
                    .push(info.name.clone());
            }

            let mut rmq_clusters_selected = 0usize;
            let mut fallback_clusters = 0usize;
            for ((role, rows, cols), names) in groups {
                control.check_cancelled()?;
                control.report(
                    processed_tensors,
                    total_tensors,
                    &format!("RMQ gated cluster: {} ({}x{})", role.as_str(), rows, cols),
                );
                let cluster_mats: Vec<DenseMatrix> = names
                    .iter()
                    .map(|n| file.read_tensor_matrix(n, budget))
                    .collect::<Result<_, _>>()?;
                let probes = deterministic_probe_vectors(cols, 4, seed);

                // Never apply RMQ to embeddings or lm_head; gate other clusters by measured affinity.
                let eligible = cluster_mats.len() >= 2
                    && !matches!(role, LayerRole::Embedding | LayerRole::LmHead);
                let mean_affinity = if eligible {
                    let probe_r = (*rank).clamp(2, 16).min(rows.min(cols));
                    let svds: Vec<_> = cluster_mats
                        .iter()
                        .take(8)
                        .enumerate()
                        .map(|(i, m)| truncated_svd(m, probe_r, seed.wrapping_add(i as u64)))
                        .collect::<Result<_, _>>()?;
                    let mut sum_aff = 0.0_f64;
                    let mut pairs = 0usize;
                    for a in 0..svds.len() {
                        let va = svds[a].vt.transpose();
                        let uat = svds[a].u.transpose();
                        let vat = va.transpose();
                        for b in (a + 1)..svds.len() {
                            let vb = svds[b].vt.transpose();
                            let k = svds[a].u.cols().min(svds[b].u.cols()).max(1) as f64;
                            let left = (uat.matmul(&svds[b].u)?.frobenius_norm().powi(2) / k)
                                .clamp(0.0, 1.0);
                            let right =
                                (vat.matmul(&vb)?.frobenius_norm().powi(2) / k).clamp(0.0, 1.0);
                            sum_aff += 0.5 * (left + right);
                            pairs += 1;
                        }
                    }
                    if pairs > 0 {
                        sum_aff / pairs as f64
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };

                if eligible && mean_affinity >= *affinity_threshold {
                    rmq_clusters_selected += 1;
                    let refs: Vec<&DenseMatrix> = cluster_mats.iter().collect();
                    let r = (*rank).max(1).min(rows.min(cols));
                    let residual_kind = if *sparse_fraction > 0.0 {
                        RmqResidualKind::SparseTopFraction {
                            fraction: *sparse_fraction,
                        }
                    } else {
                        RmqResidualKind::None
                    };
                    let cluster = RmqSharedBasisCluster::fit(
                        &refs,
                        RmqSharedBasisConfig {
                            left_rank: r,
                            right_rank: r,
                            hooi_iters: 4,
                            basis_precision: FactorPrecision::Int8Sym,
                            core_precision: FactorPrecision::Fp16,
                            residual_kind,
                            seed,
                        },
                    )?;
                    for (local_i, (name, mat)) in names.iter().zip(&cluster_mats).enumerate() {
                        let op = cluster.layer(local_i).unwrap();
                        let ev = evaluate_operator(mat, &op, &probes, 0)?;
                        sum_frob += ev.relative_frobenius_error;
                        sum_mv += ev.mean_matvec_rel_error;
                        mat_count += 1;
                        tensor_summaries.push(TransformedTensorSummary {
                            name: name.clone(),
                            shape: vec![rows, cols],
                            representation: op.method_name().to_owned(),
                            relative_frobenius_error: Some(ev.relative_frobenius_error),
                            mean_matvec_rel_error: Some(ev.mean_matvec_rel_error),
                        });
                    }
                    let cluster_id = format!("{}_{rows}x{cols}", role.as_str());
                    builder.add_rmq_shared_basis_cluster(&cluster_id, &names, &cluster)?;
                } else {
                    fallback_clusters += 1;
                    let g = (*fallback_group_size).max(8);
                    for (name, mat) in names.iter().zip(&cluster_mats) {
                        let (rep_name, rel_frob, mv_err) =
                            if matches!(role, LayerRole::Embedding | LayerRole::LmHead) {
                                let op = Int8SymMatrix::quantize(mat, 64)?;
                                let ev = evaluate_operator(mat, &op, &probes, 0)?;
                                builder.add_int8_sym(name.clone(), &op)?;
                                (
                                    "QMF_INT8_SYM",
                                    ev.relative_frobenius_error,
                                    ev.mean_matvec_rel_error,
                                )
                            } else {
                                let op = Int4SymGroupMatrix::quantize(mat, g)?;
                                let ev = evaluate_operator(mat, &op, &probes, 0)?;
                                builder.add_int4_sym(name.clone(), &op)?;
                                (
                                    "QMF_INT4_SYM",
                                    ev.relative_frobenius_error,
                                    ev.mean_matvec_rel_error,
                                )
                            };
                        sum_frob += rel_frob;
                        sum_mv += mv_err;
                        mat_count += 1;
                        tensor_summaries.push(TransformedTensorSummary {
                            name: name.clone(),
                            shape: vec![rows, cols],
                            representation: rep_name.to_owned(),
                            relative_frobenius_error: Some(rel_frob),
                            mean_matvec_rel_error: Some(mv_err),
                        });
                    }
                }
            }
            builder.insert_metadata("rmq_clusters_selected", rmq_clusters_selected.to_string());
            builder.insert_metadata("fallback_clusters", fallback_clusters.to_string());
            builder.insert_metadata("affinity_threshold", format!("{affinity_threshold:.4}"));
        }
        TransformStrategy::ResonanceMapB {
            profile,
            include_vq,
            include_echo,
            behavior_weights,
        } => {
            if !matrix_infos.is_empty() {
                let max_layer = matrix_infos
                    .iter()
                    .filter_map(|i| classify_tensor_name(&i.name).0)
                    .max()
                    .map_or(1, |m| m + 1);

                // Estimate fixed overhead: 1D vector payloads + protected 2D control weights + manifest reserve
                let vec_bytes: usize = vector_infos
                    .iter()
                    .map(|v| (v.shape.iter().copied().product::<u64>() as usize).saturating_mul(4))
                    .sum();
                let protected_2d_bytes: usize = protected_2d_infos
                    .iter()
                    .map(|v| (v.shape.iter().copied().product::<u64>() as usize).saturating_mul(2))
                    .sum();
                let manifest_reserve = (matrix_infos.len() + protected_2d_infos.len()) * 320
                    + vector_infos.len() * 140
                    + 4096;
                let fixed_overhead = vec_bytes
                    .saturating_add(protected_2d_bytes)
                    .saturating_add(manifest_reserve);

                // Pass 1 (constant-memory streaming): profile each 2D matrix across sub-3-bit menu
                // with atomic checkpoint save/auto-resume when `checkpoint_dir` is set.
                let two_pass_total = total_tensors + matrix_infos.len();
                let mut profiles = if let Some(ckpt) = load_pass1_checkpoint(
                    ckpt_dir,
                    model_id,
                    descriptor.name,
                    seed,
                    meta.file_bytes,
                    matrix_infos.len(),
                ) {
                    let count = ckpt.profiles.len();
                    let label = if ckpt.completed_pass1 {
                        format!("resumed Pass 1 cached ({count}/{})", matrix_infos.len())
                    } else {
                        format!("resumed at matrix {count}/{}", matrix_infos.len())
                    };
                    let _ = control.emit_telemetry(
                        &operation_label,
                        "MAP-B pass 1/2",
                        "checkpoint",
                        processed_tensors + count,
                        two_pass_total,
                        meta.file_bytes,
                        &label,
                    );
                    ckpt.profiles
                } else {
                    Vec::with_capacity(matrix_infos.len())
                };

                let resume_start = profiles.len();
                for (idx, info) in matrix_infos.iter().enumerate().skip(resume_start) {
                    let ckpt_status = if ckpt_dir.is_some() {
                        format!("checkpoint {idx}/{}", matrix_infos.len())
                    } else {
                        "no checkpoint dir".to_owned()
                    };
                    if let Err(err) = control.enforce_budget_and_pause(
                        &operation_label,
                        &format!("{} MAP-B pass 1/2", profile.code()),
                        &info.name,
                        processed_tensors + idx,
                        two_pass_total,
                        meta.file_bytes,
                        &ckpt_status,
                        ckpt_file_hint.as_deref(),
                    ) {
                        let _ = save_pass1_checkpoint(
                            ckpt_dir,
                            &ResonancePass1Checkpoint {
                                version: 1,
                                model_id: model_id.to_owned(),
                                strategy_name: descriptor.name.to_owned(),
                                seed,
                                source_file_bytes: meta.file_bytes,
                                total_matrices: matrix_infos.len(),
                                completed_pass1: false,
                                profiles,
                            },
                        );
                        return Err(err);
                    }
                    control.report(
                        processed_tensors,
                        total_tensors,
                        &format!("{} MAP-B pass 1/2: {}", profile.code(), info.name),
                    );
                    let mat = file.read_tensor_matrix(&info.name, budget)?;
                    let (layer_idx, _) = classify_tensor_name(&info.name);
                    let bw = behavior_weights.weight_for_tensor(&info.name, layer_idx, max_layer);
                    let cal_stats = calibration
                        .and_then(|c| c.get(&info.name))
                        .filter(|s| s.cols == mat.cols());
                    let profiled = rayon_pool.install(|| {
                        profile_tensor_for_resonance_calibrated(
                            &info.name,
                            idx,
                            &mat,
                            bw,
                            *include_vq,
                            *include_echo,
                            cal_stats,
                            seed,
                        )
                    })?;
                    profiles.push(profiled);
                    if ckpt_dir.is_some()
                        && (profiles.len().is_multiple_of(8)
                            || profiles.len() == matrix_infos.len())
                    {
                        let _ = save_pass1_checkpoint(
                            ckpt_dir,
                            &ResonancePass1Checkpoint {
                                version: 1,
                                model_id: model_id.to_owned(),
                                strategy_name: descriptor.name.to_owned(),
                                seed,
                                source_file_bytes: meta.file_bytes,
                                total_matrices: matrix_infos.len(),
                                completed_pass1: profiles.len() == matrix_infos.len(),
                                profiles: profiles.clone(),
                            },
                        );
                    }
                }

                let plan = allocate_resonance_map_b(
                    &profiles,
                    *profile,
                    fixed_overhead,
                    total_params as usize,
                )?;
                builder.insert_metadata("resonance_profile", profile.code());
                builder.insert_metadata(
                    "resonance_target_bpp",
                    format!("{:.3}", plan.target_complete_bpp),
                );
                builder.insert_metadata(
                    "resonance_projected_bpp",
                    format!("{:.3}", plan.projected_complete_bpp),
                );
                builder.insert_metadata(
                    "resonance_budget_satisfied",
                    plan.budget_satisfied.to_string(),
                );

                // Pass 2 (constant-memory streaming): encode each tensor ONLY with its MAP-B winner
                for (idx, alloc) in plan.allocations.iter().enumerate() {
                    let name = &matrix_infos[idx].name;
                    let ckpt_status = if ckpt_dir.is_some() {
                        "Pass 1 checkpoint saved".to_owned()
                    } else {
                        "no checkpoint dir".to_owned()
                    };
                    control.enforce_budget_and_pause(
                        &operation_label,
                        &format!("{} MAP-B pass 2/2", profile.code()),
                        name,
                        processed_tensors + matrix_infos.len(),
                        two_pass_total,
                        meta.file_bytes,
                        &ckpt_status,
                        ckpt_file_hint.as_deref(),
                    )?;
                    let mat = file.read_tensor_matrix(name, budget)?;
                    let had = HadamardSpec::new(64, seed ^ (idx as u64).wrapping_mul(0x9e37_79b9));
                    let cal_stats = calibration
                        .and_then(|c| c.get(name))
                        .filter(|s| s.cols == mat.cols());
                    let rep_name = rayon_pool.install(|| -> Result<String, ForgeError> {
                        Ok(match alloc.selected.kind {
                            ResonanceCandidateKind::VqD8Hadamard => {
                                let cb_k = if mat.rows() > 8192 || mat.cols() > 8192 {
                                    64
                                } else {
                                    256
                                };
                                let op = if let Some(s) = cal_stats {
                                    fit_vq_calibrated(
                                        &mat,
                                        8,
                                        cb_k,
                                        1,
                                        64,
                                        had,
                                        s,
                                        seed + idx as u64,
                                    )?
                                } else {
                                    VectorQuantMatrix::fit(
                                        &mat,
                                        8,
                                        cb_k,
                                        1,
                                        64,
                                        had,
                                        seed + idx as u64,
                                    )?
                                };
                                builder.add_vector_quant(name.clone(), &op)?;
                                op.method_name().to_owned()
                            }
                            ResonanceCandidateKind::TernaryHadamardG128 => {
                                let op = if let Some(s) = cal_stats {
                                    quantize_ternary_gptq(&mat, 128, had, s, 0.01)?
                                } else {
                                    TernaryPackedMatrix::quantize(&mat, 128, had)?
                                };
                                builder.add_ternary_packed(name.clone(), &op)?;
                                op.method_name().to_owned()
                            }
                            ResonanceCandidateKind::TernaryHadamardG64 => {
                                let op = if let Some(s) = cal_stats {
                                    quantize_ternary_gptq(&mat, 64, had, s, 0.01)?
                                } else {
                                    TernaryPackedMatrix::quantize(&mat, 64, had)?
                                };
                                builder.add_ternary_packed(name.clone(), &op)?;
                                op.method_name().to_owned()
                            }
                            ResonanceCandidateKind::TernaryEchoR8 => {
                                let op = if let Some(s) = cal_stats {
                                    let base = quantize_ternary_gptq(&mat, 128, had, s, 0.01)?;
                                    fit_echo_calibrated(
                                        &mat,
                                        EchoBaseOperator::Ternary(base),
                                        s,
                                        8,
                                        0.0,
                                        seed + idx as u64,
                                    )?
                                } else {
                                    let base = TernaryPackedMatrix::quantize(&mat, 128, had)?;
                                    EchoCorrectedMatrix::fit(
                                        &mat,
                                        EchoBaseOperator::Ternary(base),
                                        8,
                                        0.0,
                                        seed + idx as u64,
                                    )?
                                };
                                builder.add_echo_corrected(name.clone(), &op)?;
                                op.method_name().to_owned()
                            }
                            ResonanceCandidateKind::Int2HadamardG256 => {
                                let op = if let Some(s) = cal_stats {
                                    quantize_int2_gptq(&mat, 256, had, s, 0.01)?
                                } else {
                                    Int2AsymGroupMatrix::quantize(&mat, 256, had)?
                                };
                                builder.add_int2_asym(name.clone(), &op)?;
                                op.method_name().to_owned()
                            }
                            ResonanceCandidateKind::Int2HadamardG128 => {
                                let op = if let Some(s) = cal_stats {
                                    quantize_int2_gptq(&mat, 128, had, s, 0.01)?
                                } else {
                                    Int2AsymGroupMatrix::quantize(&mat, 128, had)?
                                };
                                builder.add_int2_asym(name.clone(), &op)?;
                                op.method_name().to_owned()
                            }
                            ResonanceCandidateKind::Int2HadamardG64 => {
                                let op = if let Some(s) = cal_stats {
                                    quantize_int2_gptq(&mat, 64, had, s, 0.01)?
                                } else {
                                    Int2AsymGroupMatrix::quantize(&mat, 64, had)?
                                };
                                builder.add_int2_asym(name.clone(), &op)?;
                                op.method_name().to_owned()
                            }
                            ResonanceCandidateKind::Int2EchoR8 => {
                                let op = if let Some(s) = cal_stats {
                                    let base = quantize_int2_gptq(&mat, 128, had, s, 0.01)?;
                                    fit_echo_calibrated(
                                        &mat,
                                        EchoBaseOperator::Int2Asym(base),
                                        s,
                                        8,
                                        0.0,
                                        seed + idx as u64,
                                    )?
                                } else {
                                    let base = Int2AsymGroupMatrix::quantize(&mat, 128, had)?;
                                    EchoCorrectedMatrix::fit(
                                        &mat,
                                        EchoBaseOperator::Int2Asym(base),
                                        8,
                                        0.0,
                                        seed + idx as u64,
                                    )?
                                };
                                builder.add_echo_corrected(name.clone(), &op)?;
                                op.method_name().to_owned()
                            }
                            ResonanceCandidateKind::Int3HadamardG128 => {
                                let op = if let Some(s) = cal_stats {
                                    quantize_int3_gptq(&mat, 128, had, s, 0.01)?
                                } else {
                                    Int3AsymGroupMatrix::quantize(&mat, 128, had)?
                                };
                                builder.add_int3_asym(name.clone(), &op)?;
                                op.method_name().to_owned()
                            }
                            ResonanceCandidateKind::Int3HadamardG64 => {
                                let op = if let Some(s) = cal_stats {
                                    quantize_int3_gptq(&mat, 64, had, s, 0.01)?
                                } else {
                                    Int3AsymGroupMatrix::quantize(&mat, 64, had)?
                                };
                                builder.add_int3_asym(name.clone(), &op)?;
                                op.method_name().to_owned()
                            }
                            ResonanceCandidateKind::Int4SymG32 => {
                                let op = if let Some(s) = cal_stats {
                                    quantize_int4_sym_gptq(&mat, 32, s, 0.01)?
                                } else {
                                    Int4SymGroupMatrix::quantize(&mat, 32)?
                                };
                                builder.add_int4_sym(name.clone(), &op)?;
                                "QMF_INT4_SYM".to_owned()
                            }
                            ResonanceCandidateKind::Int8SymG64 => {
                                let op = Int8SymMatrix::quantize(&mat, 64)?;
                                builder.add_int8_sym(name.clone(), &op)?;
                                "QMF_INT8_SYM".to_owned()
                            }
                        })
                    })?;
                    let rel_frob = alloc.selected.rel_frob_error;
                    let mv_err = alloc.selected.matvec_rel_error;
                    sum_frob += rel_frob;
                    sum_mv += mv_err;
                    mat_count += 1;
                    processed_tensors += 1;
                    control.report(processed_tensors, total_tensors, name);
                    let _ = control.emit_telemetry(
                        &operation_label,
                        &format!("{} MAP-B pass 2/2", profile.code()),
                        name,
                        processed_tensors + matrix_infos.len(),
                        two_pass_total,
                        meta.file_bytes,
                        if ckpt_dir.is_some() {
                            "Pass 1 checkpoint saved"
                        } else {
                            "no checkpoint dir"
                        },
                    );
                    tensor_summaries.push(TransformedTensorSummary {
                        name: name.clone(),
                        shape: vec![mat.rows(), mat.cols()],
                        representation: rep_name,
                        relative_frobenius_error: Some(rel_frob),
                        mean_matvec_rel_error: Some(mv_err),
                    });
                }
            }
        }
    }

    control.check_cancelled()?;
    let (verified, qmf_bytes, qmf_sha256) = if in_memory_roundtrip {
        let archive = builder.build()?;
        let mut serialized = Vec::new();
        let qmf_bytes = archive.write_to(&mut serialized)?;
        let qmf_sha256 = sha256_hex(&serialized);
        let verified = QmfArchiveV1::from_bytes(&serialized)?;
        (ConstructionResult::Memory(verified), qmf_bytes, qmf_sha256)
    } else {
        let disk = builder.finish_disk()?;
        let bytes =
            usize::try_from(disk.serialized_bytes()?).map_err(|_| QmfError::PayloadTooLarge)?;
        (ConstructionResult::Disk(disk), bytes, String::new())
    };
    tensor_summaries.sort_by(|a, b| a.name.cmp(&b.name));

    let effective_qmf_bpp = if total_params > 0 {
        (qmf_bytes as f64 * 8.0) / total_params as f64
    } else {
        0.0
    };
    let report = ForgeReport {
        descriptor,
        model_id: model_id.to_owned(),
        random_seed: seed,
        source_file_bytes: meta.file_bytes,
        qmf_serialized_bytes: qmf_bytes,
        qmf_sha256,
        total_parameters: total_params,
        effective_qmf_bpp,
        compression_ratio_vs_source: meta.file_bytes as f64 / qmf_bytes.max(1) as f64,
        shared_latent_count: verified.manifest().shared_latents.len(),
        transformed_tensor_count: verified.manifest().tensors.len(),
        mean_rel_frobenius_error: if mat_count > 0 {
            sum_frob / mat_count as f64
        } else {
            0.0
        },
        mean_matvec_rel_error: if mat_count > 0 {
            sum_mv / mat_count as f64
        } else {
            0.0
        },
        elapsed_millis: start.elapsed().as_millis() as u64,
        tensors: tensor_summaries,
        integrity_copy_attempts: 0,
        integrity_recovered_reads: 0,
        integrity_verified_blobs: 0,
    };
    Ok((verified, report))
}

fn fast_matvec_rel_error<O: LinearOperator>(
    original: &DenseMatrix,
    op: &O,
    probes: &[Vec<f64>],
) -> Result<f64, qml_core::MatrixError> {
    let mut sum = 0.0_f64;
    for p in probes {
        let expected = original.matvec(p)?;
        let actual = op.matvec(p)?;
        let err_norm = expected
            .iter()
            .zip(&actual)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        let ref_norm = expected.iter().map(|a| a * a).sum::<f64>().sqrt();
        sum += if ref_norm > 1e-15 {
            err_norm / ref_norm
        } else {
            err_norm
        };
    }
    Ok(sum / probes.len().max(1) as f64)
}

/// Independently compare an original Safetensors file against a QMF v1 artifact.
pub fn compare_safetensors_and_qmf<R: Read + Seek>(
    source_reader: R,
    qmf_bytes: &[u8],
    budget: &PayloadBudget,
    seed: u64,
) -> Result<CompareReport, ForgeError> {
    let mut source = SafetensorsFile::open(source_reader, budget)?;
    let meta = source.metadata().clone();
    let archive = QmfArchiveV1::from_bytes(qmf_bytes)?;
    let qmf_sha256 = sha256_hex(qmf_bytes);
    let mut latent_cache = QmfLatentCache::new();

    let mut total_params = 0_u64;
    let mut compared = 0_usize;
    let mut sum_frob = 0.0_f64;
    let mut max_frob = 0.0_f64;
    let mut sum_mv = 0.0_f64;
    let mut max_mv = 0.0_f64;

    for info in &meta.tensors {
        total_params = total_params.saturating_add(qml_model::tensor_element_count(info)?);
        if info.shape.len() == 2 && info.shape[0] > 0 && info.shape[1] > 0 {
            let orig = source.read_tensor_matrix(&info.name, budget)?;
            let op = archive.load_operator_cached(&info.name, &mut latent_cache)?;
            let probes = deterministic_probe_vectors(orig.cols(), 4, seed);
            let ev = evaluate_operator(&orig, &op, &probes, 0)?;
            sum_frob += ev.relative_frobenius_error;
            if ev.relative_frobenius_error > max_frob {
                max_frob = ev.relative_frobenius_error;
            }
            sum_mv += ev.mean_matvec_rel_error;
            if ev.mean_matvec_rel_error > max_mv {
                max_mv = ev.mean_matvec_rel_error;
            }
            compared += 1;
        }
    }

    Ok(CompareReport {
        qmf_model_id: archive.manifest().model_id.clone(),
        transformation: archive.manifest().transformation.clone(),
        qmf_sha256,
        tensors_compared: compared,
        source_file_bytes: meta.file_bytes,
        qmf_file_bytes: qmf_bytes.len(),
        total_parameters: total_params,
        effective_qmf_bpp: if total_params > 0 {
            (qmf_bytes.len() as f64 * 8.0) / total_params as f64
        } else {
            0.0
        },
        mean_rel_frobenius_error: if compared > 0 {
            sum_frob / compared as f64
        } else {
            0.0
        },
        max_rel_frobenius_error: max_frob,
        mean_matvec_rel_error: if compared > 0 {
            sum_mv / compared as f64
        } else {
            0.0
        },
        max_matvec_rel_error: max_mv,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use qml_scope::generate_synthetic_transformer_safetensors;
    use std::io::Cursor;

    #[test]
    fn forge_transforms_synthetic_transformer_with_rmq_basis_core_and_map() {
        let model_bytes = generate_synthetic_transformer_safetensors(4, 32, 64, 4, 77).unwrap();
        let budget = PayloadBudget::default();

        // 1. RMQ Shared-Basis transformation -> QMF v1
        let rmq_strategy = TransformStrategy::RmqSharedBasis {
            rank: 4,
            sparse_fraction: 0.01,
            basis_precision: FactorPrecision::Int8Sym,
            core_precision: FactorPrecision::Fp16,
        };
        let (archive, report) = forge_safetensors_to_qmf(
            Cursor::new(&model_bytes),
            "synthetic-4L",
            "generated-test",
            "mini_llama",
            &rmq_strategy,
            &budget,
            42,
        )
        .unwrap();

        assert_eq!(report.qmf_sha256.len(), 64);
        assert!(report.shared_latent_count >= 8);
        assert!(report.compression_ratio_vs_source > 2.0);

        let mut qmf_buf = Vec::new();
        archive.write_to(&mut qmf_buf).unwrap();
        let cmp =
            compare_safetensors_and_qmf(Cursor::new(&model_bytes), &qmf_buf, &budget, 42).unwrap();
        assert_eq!(cmp.qmf_sha256, report.qmf_sha256);
        assert_eq!(cmp.tensors_compared, 20);
        assert!((cmp.mean_matvec_rel_error - report.mean_matvec_rel_error).abs() < 1e-12);

        // 2. RMQ Shared-Core transformation -> QMF v1
        let core_strategy = TransformStrategy::RmqSharedCore {
            rank: 4,
            sparse_fraction: 0.01,
            factor_precision: FactorPrecision::Int8Sym,
        };
        let (core_archive, core_report) = forge_safetensors_to_qmf(
            Cursor::new(&model_bytes),
            "synthetic-4L-core",
            "generated-test",
            "mini_llama",
            &core_strategy,
            &budget,
            42,
        )
        .unwrap();
        assert!(core_report.shared_latent_count >= 4);
        let mut core_buf = Vec::new();
        core_archive.write_to(&mut core_buf).unwrap();
        let core_cmp =
            compare_safetensors_and_qmf(Cursor::new(&model_bytes), &core_buf, &budget, 42).unwrap();
        assert_eq!(core_cmp.tensors_compared, 20);
        assert!((core_cmp.mean_matvec_rel_error - core_report.mean_matvec_rel_error).abs() < 1e-12);

        // 3. MAP Adaptive transformation -> QMF v1
        let map_strategy = TransformStrategy::MapAdaptive {
            target_avg_bpp: 6.0,
            propagation_weight: 0.35,
            include_svd_rank: Some(4),
        };
        let (map_archive, map_report) = forge_safetensors_to_qmf(
            Cursor::new(&model_bytes),
            "synthetic-4L",
            "generated-test",
            "mini_llama",
            &map_strategy,
            &budget,
            42,
        )
        .unwrap();
        let payload_bpp =
            (map_archive.payload_bytes() as f64 * 8.0) / map_report.total_parameters as f64;
        assert!(payload_bpp <= 6.5);
        assert!(map_report.qmf_serialized_bytes < map_report.source_file_bytes as usize);
        assert!(map_report.mean_matvec_rel_error < 0.15);

        // 4. Affinity-Gated Hybrid RMQ: gates strongly correlated clusters to RMQ and falls back cleanly
        let gated_strategy = TransformStrategy::RmqAffinityGated {
            rank: 4,
            affinity_threshold: 0.50,
            sparse_fraction: 0.01,
            fallback_group_size: 32,
        };
        let (gated_archive, gated_report) = forge_safetensors_to_qmf(
            Cursor::new(&model_bytes),
            "synthetic-4L-gated",
            "generated-test",
            "mini_llama",
            &gated_strategy,
            &budget,
            42,
        )
        .unwrap();
        assert!(gated_report.shared_latent_count > 0);
        assert!(
            gated_report.mean_matvec_rel_error <= report.mean_matvec_rel_error + 1e-6,
            "affinity-gated RMQ ({}) should not be worse than blind RMQ ({})",
            gated_report.mean_matvec_rel_error,
            report.mean_matvec_rel_error
        );
        let mut gated_buf = Vec::new();
        gated_archive.write_to(&mut gated_buf).unwrap();
        let gated_cmp =
            compare_safetensors_and_qmf(Cursor::new(&model_bytes), &gated_buf, &budget, 42)
                .unwrap();
        assert_eq!(gated_cmp.tensors_compared, 20);
        assert!(
            (gated_cmp.mean_matvec_rel_error - gated_report.mean_matvec_rel_error).abs() < 1e-12
        );

        // High threshold (0.999) forces all clusters to Q4_0/INT8 fallback (zero shared latents).
        let strict_gate = TransformStrategy::RmqAffinityGated {
            rank: 4,
            affinity_threshold: 0.999,
            sparse_fraction: 0.01,
            fallback_group_size: 32,
        };
        let (_, fallback_report) = forge_safetensors_to_qmf(
            Cursor::new(&model_bytes),
            "synthetic-4L-fallback",
            "generated-test",
            "mini_llama",
            &strict_gate,
            &budget,
            42,
        )
        .unwrap();
        assert_eq!(fallback_report.shared_latent_count, 0);
        assert!(fallback_report.mean_matvec_rel_error < 0.15);
    }

    #[test]
    fn forge_honors_cooperative_cancellation() {
        let model_bytes = generate_synthetic_transformer_safetensors(2, 16, 32, 2, 11).unwrap();
        let budget = PayloadBudget::default();
        let cancel = Arc::new(AtomicBool::new(true));
        let control = ForgeControl {
            cancel,
            ..ForgeControl::default()
        };
        let err = forge_safetensors_to_qmf_with_control(
            Cursor::new(&model_bytes),
            "cancelled-model",
            "generated-test",
            "mini_llama",
            &TransformStrategy::Int4Sym { group_size: 32 },
            &budget,
            42,
            &control,
        );
        assert!(matches!(err, Err(ForgeError::Cancelled)));
    }
}

#[cfg(test)]
mod atlas_tests {
    use super::*;
    use qml_format::QmfFileReader;
    use std::io::Cursor;
    fn options(dir: &Path) -> DiskBuildOptions {
        DiskBuildOptions {
            scratch_directory: dir.join("scratch"),
            ..Default::default()
        }
    }
    fn forge(
        src: &Path,
        out: &Path,
        strategy: &TransformStrategy,
        opts: &DiskBuildOptions,
        control: &ForgeControl,
        overwrite: bool,
    ) -> Result<ForgeReport, ForgeError> {
        forge_path_to_file_atomic_with_options(
            src,
            out,
            "synthetic",
            "MIT",
            "test",
            strategy,
            &PayloadBudget::default(),
            42,
            None,
            control,
            opts,
            overwrite,
        )
    }
    #[test]
    fn disk_forge_matches_memory_for_strategies_and_exact_accounting() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("source.safetensors");
        let bytes = qml_scope::generate_synthetic_transformer_safetensors(2, 16, 32, 4, 7).unwrap();
        std::fs::write(&source, &bytes).unwrap();
        let strategies = [
            TransformStrategy::Fp16,
            TransformStrategy::Bf16,
            TransformStrategy::Int8Sym { group_size: 16 },
            TransformStrategy::Int4Sym { group_size: 16 },
            TransformStrategy::Int4Asym { group_size: 16 },
            TransformStrategy::LowRankSvd {
                rank: 4,
                precision: FactorPrecision::Fp16,
            },
            TransformStrategy::RmqSharedBasis {
                rank: 4,
                sparse_fraction: 0.01,
                basis_precision: FactorPrecision::Int8Sym,
                core_precision: FactorPrecision::Fp16,
            },
            TransformStrategy::RmqSharedCore {
                rank: 4,
                sparse_fraction: 0.01,
                factor_precision: FactorPrecision::Int8Sym,
            },
            TransformStrategy::Int3Hadamard {
                group_size: 16,
                hadamard_block: 16,
            },
            TransformStrategy::Int2Hadamard {
                group_size: 16,
                hadamard_block: 16,
            },
            TransformStrategy::TernaryHadamard {
                group_size: 16,
                hadamard_block: 16,
            },
            TransformStrategy::VectorQuant {
                subvec_dim: 4,
                codebook_size: 8,
                num_stages: 1,
                group_size: 16,
                hadamard_block: 16,
            },
            TransformStrategy::Int2Echo {
                group_size: 16,
                hadamard_block: 16,
                echo_rank: 4,
                sparse_fraction: 0.01,
            },
            TransformStrategy::MapAdaptive {
                target_avg_bpp: 5.5,
                propagation_weight: 0.35,
                include_svd_rank: None,
            },
            TransformStrategy::BehaviorProtected {
                base_group_size: 16,
                protected_layers: vec![0],
            },
            TransformStrategy::ResonanceMapB {
                profile: ResonanceProfile::Qmr300,
                include_vq: true,
                include_echo: true,
                behavior_weights: BehaviorImportanceMap::default_priors(),
            },
            TransformStrategy::RmqAffinityGated {
                rank: 4,
                affinity_threshold: 0.25,
                sparse_fraction: 0.01,
                fallback_group_size: 16,
            },
        ];
        for (i, strategy) in strategies.iter().enumerate() {
            let (memory, _) = forge_safetensors_to_qmf(
                Cursor::new(&bytes),
                "synthetic",
                "MIT",
                "test",
                strategy,
                &PayloadBudget::default(),
                42,
            )
            .unwrap();
            let mut expected = Vec::new();
            memory.write_to(&mut expected).unwrap();
            let out = dir.path().join(format!("{i}.qmf"));
            let report = forge(
                &source,
                &out,
                strategy,
                &options(dir.path()),
                &ForgeControl::default(),
                false,
            )
            .unwrap();
            assert_eq!(
                std::fs::read(&out).unwrap(),
                expected,
                "{}",
                strategy.descriptor().name
            );
            assert_eq!(report.qmf_serialized_bytes, expected.len());
            assert_eq!(report.qmf_sha256, qml_core::sha256_hex(&expected));
            assert_eq!(
                report.effective_qmf_bpp,
                expected.len() as f64 * 8.0 / report.total_parameters as f64
            );
            let mut reader = QmfFileReader::open(
                std::fs::File::open(out).unwrap(),
                &qml_format::QmfBudget::default(),
            )
            .unwrap();
            assert_eq!(
                reader.verify_integrity_streaming().unwrap(),
                report.qmf_sha256
            );
        }
        assert_eq!(std::fs::read(source).unwrap(), bytes);
        assert_eq!(
            std::fs::read_dir(options(dir.path()).scratch_directory)
                .unwrap()
                .count(),
            0
        );
    }
    #[test]
    fn cancellation_during_transform_and_before_publication_cleans_owned_files() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("source.safetensors");
        std::fs::write(
            &src,
            qml_scope::generate_synthetic_transformer_safetensors(2, 16, 32, 4, 7).unwrap(),
        )
        .unwrap();
        for before_publication in [false, true] {
            let flag = Arc::new(AtomicBool::new(false));
            let callback_flag = Arc::clone(&flag);
            let control = ForgeControl {
                cancel: flag,
                on_progress: Some(Arc::new(move |_, _, stage| {
                    if !before_publication || stage == "before-publication" {
                        callback_flag.store(true, Ordering::Relaxed);
                    }
                })),
                ..ForgeControl::default()
            };
            let out = dir.path().join("out.qmf");
            std::fs::write(&out, b"existing").unwrap();
            assert!(
                forge(
                    &src,
                    &out,
                    &TransformStrategy::Bf16,
                    &options(dir.path()),
                    &control,
                    true
                )
                .is_err()
            );
            assert_eq!(std::fs::read(out).unwrap(), b"existing");
            assert_eq!(
                std::fs::read_dir(options(dir.path()).scratch_directory)
                    .unwrap()
                    .count(),
                0
            );
        }
    }
    fn shard(path: &Path, name: &str) {
        let header = serde_json::to_vec(
            &serde_json::json!({name:{"dtype":"F32","shape":[8,8],"data_offsets":[0,256]}}),
        )
        .unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        for i in 0..64 {
            bytes.extend((i as f32 * 0.01).to_le_bytes());
        }
        std::fs::write(path, bytes).unwrap();
    }
    #[test]
    fn sharded_source_is_protected_again_after_transformation() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.safetensors");
        let b = dir.path().join("b.safetensors");
        shard(&a, "a.weight");
        shard(&b, "b.weight");
        let index = dir.path().join("model.safetensors.index.json");
        std::fs::write(
            &index,
            br#"{"weight_map":{"a.weight":"a.safetensors","b.weight":"b.safetensors"}}"#,
        )
        .unwrap();
        let original = std::fs::read(&b).unwrap();
        let out = dir.path().join("out.qmf");
        let callback_out = out.clone();
        let callback_b = b.clone();
        let control = ForgeControl {
            cancel: Arc::new(AtomicBool::new(false)),
            on_progress: Some(Arc::new(move |_, _, stage| {
                if stage == "before-publication" {
                    std::fs::hard_link(&callback_b, &callback_out).unwrap();
                }
            })),
            ..ForgeControl::default()
        };
        assert!(
            forge(
                &index,
                &out,
                &TransformStrategy::Bf16,
                &options(dir.path()),
                &control,
                true
            )
            .is_err()
        );
        assert_eq!(std::fs::read(&b).unwrap(), original);
        std::fs::remove_file(&out).unwrap();
        let report = forge(
            &index,
            &out,
            &TransformStrategy::Bf16,
            &options(dir.path()),
            &ForgeControl::default(),
            false,
        )
        .unwrap();
        assert_eq!(report.transformed_tensor_count, 2);
        assert!(
            forge(
                &index,
                &index,
                &TransformStrategy::Bf16,
                &options(dir.path()),
                &ForgeControl::default(),
                true
            )
            .is_err()
        );
    }
    #[test]
    fn tensor_allocation_limit_is_checked_before_decoding() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("source.safetensors");
        shard(&src, "weight");
        let mut opts = options(dir.path());
        opts.limits.max_tensor_bytes = 8;
        assert!(
            forge(
                &src,
                &dir.path().join("out.qmf"),
                &TransformStrategy::Bf16,
                &opts,
                &ForgeControl::default(),
                false
            )
            .is_err()
        );
        assert_eq!(
            std::fs::read_dir(&opts.scratch_directory).unwrap().count(),
            0
        );
    }

    #[test]
    fn calibrated_disk_and_memory_encodings_match() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("source.safetensors");
        shard(&source, "weight");
        let stats = qml_quant::gptq::LayerCalibrationStats::from_samples(
            "weight",
            &[vec![0.25; 8], vec![0.5; 8]],
            4,
        )
        .unwrap();
        let calibration = ModelCalibrationProfile {
            model_id: "synthetic".into(),
            calibration_tokens: 2,
            block_size: 4,
            layers: BTreeMap::from([("weight".into(), stats)]),
        };
        let strategy = TransformStrategy::Int4Sym { group_size: 8 };
        let mut input = SafetensorsFile::open(
            std::fs::File::open(&source).unwrap(),
            &PayloadBudget::default(),
        )
        .unwrap();
        let (memory, _) = forge_source_internal(
            &mut input,
            "synthetic",
            "MIT",
            "test",
            &strategy,
            &PayloadBudget::default(),
            42,
            Some(&calibration),
            &ForgeControl::default(),
            true,
            None,
        )
        .unwrap();
        let mut expected = Vec::new();
        memory
            .into_memory()
            .unwrap()
            .write_to(&mut expected)
            .unwrap();
        let out = dir.path().join("calibrated.qmf");
        forge_path_to_file_atomic_with_options(
            &source,
            &out,
            "synthetic",
            "MIT",
            "test",
            &strategy,
            &PayloadBudget::default(),
            42,
            Some(&calibration),
            &ForgeControl::default(),
            &options(dir.path()),
            false,
        )
        .unwrap();
        assert_eq!(std::fs::read(out).unwrap(), expected);
    }

    #[test]
    fn forge_guards_against_resource_pressure_and_preserves_checkpoint() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("source.safetensors");
        std::fs::write(
            &src,
            qml_scope::generate_synthetic_transformer_safetensors(2, 16, 32, 4, 7).unwrap(),
        )
        .unwrap();
        let ckpt_dir = dir.path().join("ckpt");
        let control = ForgeControl {
            resources: ForgeResourcePolicy {
                max_threads: 4,
                min_free_ram_bytes: u64::MAX,
                checkpoint_dir: Some(ckpt_dir.clone()),
            },
            ..ForgeControl::default()
        };
        let out = dir.path().join("out.qmf");
        let err = forge_path_to_file_atomic_with_options(
            &src,
            &out,
            "synthetic",
            "MIT",
            "llama",
            &TransformStrategy::ResonanceMapB {
                profile: ResonanceProfile::Qmr200,
                include_vq: false,
                include_echo: false,
                behavior_weights: BehaviorImportanceMap::default_priors(),
            },
            &PayloadBudget::default(),
            42,
            None,
            &control,
            &options(dir.path()),
            false,
        )
        .unwrap_err();
        assert!(matches!(err, ForgeError::ResourcePressure { .. }));
        assert!(forge_job_status_path(&ckpt_dir).is_file());
        assert!(!out.exists());
    }

    #[test]
    fn resonance_map_b_resumes_from_saved_pass1_checkpoint_identically() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("source.safetensors");
        std::fs::write(
            &src,
            qml_scope::generate_synthetic_transformer_safetensors(2, 16, 32, 4, 7).unwrap(),
        )
        .unwrap();
        let ckpt_dir = dir.path().join("ckpt");
        let strategy = TransformStrategy::ResonanceMapB {
            profile: ResonanceProfile::Qmr200,
            include_vq: false,
            include_echo: false,
            behavior_weights: BehaviorImportanceMap::default_priors(),
        };

        // First run: cancel partway through Pass 1 so partial checkpoint is persisted.
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_cb = Arc::clone(&cancel);
        let control_partial = ForgeControl {
            cancel,
            resources: ForgeResourcePolicy {
                max_threads: 4,
                min_free_ram_bytes: 0,
                checkpoint_dir: Some(ckpt_dir.clone()),
            },
            on_progress: Some(Arc::new(move |done, _, stage| {
                if stage.contains("MAP-B pass 1/2") && done >= 2 {
                    cancel_cb.store(true, Ordering::Relaxed);
                }
            })),
            ..ForgeControl::default()
        };
        let out_resumed = dir.path().join("resumed.qmf");
        let err = forge_path_to_file_atomic_with_options(
            &src,
            &out_resumed,
            "synthetic",
            "MIT",
            "llama",
            &strategy,
            &PayloadBudget::default(),
            42,
            None,
            &control_partial,
            &options(dir.path()),
            false,
        )
        .unwrap_err();
        assert!(matches!(err, ForgeError::Cancelled));
        let ckpt_path = pass1_checkpoint_path(&ckpt_dir);
        assert!(ckpt_path.is_file());

        // Second run: resume from saved Pass 1 checkpoint and compare bit-for-bit with fresh run.
        let control_resume = ForgeControl {
            resources: ForgeResourcePolicy {
                max_threads: 4,
                min_free_ram_bytes: 0,
                checkpoint_dir: Some(ckpt_dir),
            },
            ..ForgeControl::default()
        };
        let rep_resumed = forge_path_to_file_atomic_with_options(
            &src,
            &out_resumed,
            "synthetic",
            "MIT",
            "llama",
            &strategy,
            &PayloadBudget::default(),
            42,
            None,
            &control_resume,
            &options(dir.path()),
            false,
        )
        .unwrap();

        let out_fresh = dir.path().join("fresh.qmf");
        let rep_fresh = forge_path_to_file_atomic_with_options(
            &src,
            &out_fresh,
            "synthetic",
            "MIT",
            "llama",
            &strategy,
            &PayloadBudget::default(),
            42,
            None,
            &ForgeControl {
                resources: ForgeResourcePolicy {
                    max_threads: 4,
                    min_free_ram_bytes: 0,
                    checkpoint_dir: None,
                },
                ..ForgeControl::default()
            },
            &options(dir.path()),
            false,
        )
        .unwrap();
        assert_eq!(rep_resumed.qmf_sha256, rep_fresh.qmf_sha256);
    }

    #[test]
    fn forge_honors_pause_and_resumes_cleanly() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("source.safetensors");
        std::fs::write(
            &src,
            qml_scope::generate_synthetic_transformer_safetensors(2, 16, 32, 4, 7).unwrap(),
        )
        .unwrap();
        let pause = Arc::new(AtomicBool::new(true));
        let pause_unblock = Arc::clone(&pause);
        let saw_paused = Arc::new(AtomicBool::new(false));
        let saw_paused_cb = Arc::clone(&saw_paused);
        let handle = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(220));
            pause_unblock.store(false, Ordering::Relaxed);
        });
        let control = ForgeControl {
            pause,
            resources: ForgeResourcePolicy {
                max_threads: 4,
                min_free_ram_bytes: 0,
                checkpoint_dir: None,
            },
            on_telemetry: Some(Arc::new(move |t| {
                if t.paused {
                    saw_paused_cb.store(true, Ordering::Relaxed);
                }
            })),
            ..ForgeControl::default()
        };
        let out = dir.path().join("paused.qmf");
        let rep = forge_path_to_file_atomic_with_options(
            &src,
            &out,
            "synthetic",
            "MIT",
            "llama",
            &TransformStrategy::Bf16,
            &PayloadBudget::default(),
            42,
            None,
            &control,
            &options(dir.path()),
            false,
        )
        .unwrap();
        handle.join().unwrap();
        assert!(saw_paused.load(Ordering::Relaxed));
        assert!(rep.transformed_tensor_count > 0);
    }
}
