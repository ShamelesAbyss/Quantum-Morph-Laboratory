//! Q-Core — Native CPU Reference Transformer Inference Runtime.
//!
//! Executes decoder-only Llama-style transformer architectures **directly over
//! QMF v1 compressed linear operators** (`DenseF32`, `FP16`, `BF16`, `INT8`,
//! `INT4`, `LowRankSvd`, and `RmqSharedBasis + SparseResidual`) without ever
//! reconstructing full dense weight matrices in memory.
//!
//! Includes RMSNorm, Rotary Position Embeddings (RoPE), Grouped-Query Attention
//! with incremental KV-cache, SwiGLU MLP, autoregressive token generation, and
//! rigorous reference-vs-transformed logit KL divergence & perplexity evaluation.

mod admission;
#[cfg(test)]
mod bf16_memory_tests;
mod bias;
pub mod gemma4;
pub mod moe;
#[cfg(test)]
mod sentinel_tests;
pub mod streaming;
pub mod vision;
pub use gemma4::Gemma4Config;
pub use moe::{
    GpuExpertSlotCache, SparseMoeTelemetry, SparseMoeTelemetrySnapshot, compute_lfm2_moe_routing,
};
pub use streaming::{StreamingCalibAndRefResult, stream_calibrate_and_reference};
pub use vision::{
    PreprocessedImage, VisionConfig, VisionLayerKind, VisionTower, patchify_rgb_buffer,
    preprocess_image_file, preprocess_rgb_image, smart_resize, splice_image_embeddings,
};

use qml_core::{DeterministicRng, MatrixError};
use qml_format::{
    QmfArchiveV1, QmfError, QmfFileReader, QmfLatentCache, QmfManifest, QmfOperator,
    QmfRepresentation,
};
use qml_hardware::{
    GPU_PREFILL_CHUNK_SIZE, GpuFullConfig, GpuFullLayerSpec, GpuFullModel, GpuFullOperator,
    GpuKvCache, GpuKvMode, PersistentGpuMatrix, WgpuMatvecEngine,
};
use qml_model::{DType, encode_safetensors, f16_to_f32, f32_to_f16};
use qml_quant::{
    DEFAULT_HESSIAN_BLOCK_SIZE, EchoBaseOperator, LayerCalibrationAccumulator, LinearOperator,
    ModelCalibrationProfile, QuantizedFactor, SparseResidual,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct QCoreLoadOptions {
    /// Explicit context window override (`None` = `auto` VRAM-safe budgeting).
    pub context_limit_override: Option<usize>,
    /// Optional explicit VRAM budget in bytes (`None` = automatic budget heuristic).
    pub vram_budget_bytes: Option<u64>,
    /// Skip initializing multimodal vision towers even if `config.json` declares one.
    #[serde(default)]
    pub text_only: bool,
}

/// Opt-in headroom for native BF16 operator reads. It does not constrain memory
/// already allocated by the caller, other formats, WGPU drivers or KV caches.
#[derive(Clone, Copy)]
struct RuntimeHostFloor(u64);

impl RuntimeHostFloor {
    fn parse(value: Option<&str>) -> Result<Self, RuntimeError> {
        let Some(value) = value else {
            return Ok(Self(0));
        };
        if value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()) {
            return Err(RuntimeError::InvalidConfig(
                "QML_RUNTIME_MIN_FREE_RAM_BYTES must be an unsigned decimal byte count".into(),
            ));
        }
        value.parse().map(Self).map_err(|_| {
            RuntimeError::InvalidConfig("QML_RUNTIME_MIN_FREE_RAM_BYTES exceeds u64".into())
        })
    }
    fn from_environment() -> Result<Self, RuntimeError> {
        let value = std::env::var_os("QML_RUNTIME_MIN_FREE_RAM_BYTES")
            .map(|value| {
                value.into_string().map_err(|_| {
                    RuntimeError::InvalidConfig(
                        "QML_RUNTIME_MIN_FREE_RAM_BYTES is not UTF-8".into(),
                    )
                })
            })
            .transpose()?;
        Self::parse(value.as_deref())
    }
    fn required(self, blob_bytes: u64, factor: u64) -> Result<u64, QmfError> {
        blob_bytes
            .checked_mul(factor)
            .and_then(|bytes| bytes.checked_add(self.0))
            .ok_or(QmfError::PayloadTooLarge)
    }
    fn check_available(self, blob_bytes: u64, factor: u64, available: u64) -> Result<(), QmfError> {
        if self.0 == 0 {
            return Ok(());
        }
        let required = self.required(blob_bytes, factor)?;
        if required > available {
            return Err(QmfError::ResourceLimit {
                resource: "runtime BF16 free RAM preflight (temporary bytes plus reserved floor)",
                required,
                limit: available,
            });
        }
        Ok(())
    }
    fn preflight(self, manifest: &QmfManifest, name: &str) -> Result<(), QmfError> {
        if self.0 == 0 {
            return Ok(());
        }
        if let Some(entry) = manifest.tensors.iter().find(|entry| entry.name == name)
            && let QmfRepresentation::DenseBf16 { data } = &entry.representation
        {
            // Matrix read/decode/upload packing: conservative three blob sizes.
            // Vector conversion additionally expands BF16 scalars into f64.
            let factor = if entry.shape.len() == 1 { 6 } else { 3 };
            self.check_available(
                data.len,
                factor,
                qml_hardware::sample_system_memory().available_ram_bytes,
            )?;
        }
        Ok(())
    }
}

/// Logical CPU backing of BF16 matrices only, not process RAM or VRAM usage.
/// Excludes norms/bias vectors, other representations, allocator overhead and
/// driver staging. Tied embedding/output storage is counted once.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct QCoreHostWeightMemory {
    pub bf16_cpu_payload_bytes_retained: u64,
    pub bf16_cpu_payload_bytes_released_after_gpu_upload: u64,
}

fn default_unit_scale() -> f64 {
    1.0
}

/// Supported high-level model architecture families in Q-Core.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArchitectureFamily {
    #[default]
    StandardTransformer,
    Gemma4,
    Lfm2,
    Lfm2Moe,
    Lfm3,
}

/// Per-layer operator kind for hybrid and recurrent-attention architectures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerKind {
    Conv,
    FullAttention,
    SlidingAttention,
}

/// Hybrid short-convolution, sandwich-norm, and sparse MoE parameters for Liquid architectures.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HybridConfig {
    pub family: ArchitectureFamily,
    pub layer_types: Vec<LayerKind>,
    pub conv_l_cache: usize,
    #[serde(default)]
    pub conv_bias: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sliding_window: Option<usize>,
    #[serde(default)]
    pub use_sandwich_norm: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full_attn_partial_rotary_factor: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sliding_attn_rope_theta: Option<f64>,
    #[serde(default)]
    pub has_attn_output_gate: bool,
    #[serde(default)]
    pub num_dense_layers: usize,
    #[serde(default)]
    pub num_experts: usize,
    #[serde(default)]
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub moe_intermediate_size: usize,
    #[serde(default)]
    pub norm_topk_prob: bool,
    #[serde(default = "default_unit_scale")]
    pub routed_scaling_factor: f64,
    #[serde(default)]
    pub use_expert_bias: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision: Option<VisionConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gemma4: Option<Gemma4Config>,
}

impl Default for HybridConfig {
    fn default() -> Self {
        Self {
            family: ArchitectureFamily::StandardTransformer,
            layer_types: Vec::new(),
            conv_l_cache: 0,
            conv_bias: false,
            sliding_window: None,
            use_sandwich_norm: false,
            full_attn_partial_rotary_factor: None,
            sliding_attn_rope_theta: None,
            has_attn_output_gate: false,
            num_dense_layers: 0,
            num_experts: 0,
            num_experts_per_tok: 0,
            moe_intermediate_size: 0,
            norm_topk_prob: false,
            routed_scaling_factor: 1.0,
            use_expert_bias: false,
            vision: None,
            gemma4: None,
        }
    }
}

/// Active RoPE frequency scaling and attention magnitude scaling configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "rope_type", rename_all = "snake_case")]
pub enum RopeScalingConfig {
    /// Llama 3 / 3.1 smooth wavelength-band frequency scaling (`_compute_llama3_parameters`).
    Llama3 {
        factor: f64,
        low_freq_factor: f64,
        high_freq_factor: f64,
        original_max_position_embeddings: usize,
    },
    /// YaRN NTK-by-parts frequency interpolation and attention scaling (`_compute_yarn_parameters`).
    Yarn {
        factor: f64,
        original_max_position_embeddings: usize,
        beta_fast: f64,
        beta_slow: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        attention_factor: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mscale: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mscale_all_dim: Option<f64>,
        #[serde(default = "default_yarn_truncate")]
        truncate: bool,
        /// Non-standard `attn_factor` field preserved for upstream provenance (e.g.
        /// `DeepSeek-R1-0528-Qwen3-8B`) without aliasing it to Hugging Face `attention_factor`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        legacy_attn_factor: Option<f64>,
    },
}

fn default_yarn_truncate() -> bool {
    true
}

impl RopeScalingConfig {
    pub fn validate(&self) -> Result<(), RuntimeError> {
        match *self {
            Self::Llama3 {
                factor,
                low_freq_factor,
                high_freq_factor,
                original_max_position_embeddings,
            } => {
                if !factor.is_finite() || factor < 1.0 {
                    return Err(RuntimeError::InvalidConfig(
                        "llama3 rope_scaling factor must be finite and >= 1.0".into(),
                    ));
                }
                if !low_freq_factor.is_finite() || low_freq_factor <= 0.0 {
                    return Err(RuntimeError::InvalidConfig(
                        "llama3 rope_scaling low_freq_factor must be finite and > 0.0".into(),
                    ));
                }
                if !high_freq_factor.is_finite() || high_freq_factor <= low_freq_factor {
                    return Err(RuntimeError::InvalidConfig(
                        "llama3 rope_scaling high_freq_factor must be > low_freq_factor".into(),
                    ));
                }
                if original_max_position_embeddings == 0 {
                    return Err(RuntimeError::InvalidConfig(
                        "llama3 rope_scaling original_max_position_embeddings must be positive"
                            .into(),
                    ));
                }
            }
            Self::Yarn {
                factor,
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
                attention_factor,
                mscale,
                mscale_all_dim,
                truncate: _,
                legacy_attn_factor,
            } => {
                if !factor.is_finite() || factor < 1.0 {
                    return Err(RuntimeError::InvalidConfig(
                        "yarn rope_scaling factor must be finite and >= 1.0".into(),
                    ));
                }
                if original_max_position_embeddings == 0 {
                    return Err(RuntimeError::InvalidConfig(
                        "yarn rope_scaling original_max_position_embeddings must be positive"
                            .into(),
                    ));
                }
                if !beta_slow.is_finite() || beta_slow <= 0.0 {
                    return Err(RuntimeError::InvalidConfig(
                        "yarn rope_scaling beta_slow must be finite and > 0.0".into(),
                    ));
                }
                if !beta_fast.is_finite() || beta_fast <= beta_slow {
                    return Err(RuntimeError::InvalidConfig(
                        "yarn rope_scaling beta_fast must be finite and > beta_slow".into(),
                    ));
                }
                if let Some(af) = attention_factor
                    && (!af.is_finite() || af <= 0.0)
                {
                    return Err(RuntimeError::InvalidConfig(
                        "yarn rope_scaling attention_factor must be finite and > 0.0".into(),
                    ));
                }
                if let Some(ms) = mscale
                    && (!ms.is_finite() || ms <= 0.0)
                {
                    return Err(RuntimeError::InvalidConfig(
                        "yarn rope_scaling mscale must be finite and > 0.0".into(),
                    ));
                }
                if let Some(ms) = mscale_all_dim
                    && (!ms.is_finite() || ms <= 0.0)
                {
                    return Err(RuntimeError::InvalidConfig(
                        "yarn rope_scaling mscale_all_dim must be finite and > 0.0".into(),
                    ));
                }
                if let Some(laf) = legacy_attn_factor
                    && (!laf.is_finite() || laf <= 0.0)
                {
                    return Err(RuntimeError::InvalidConfig(
                        "yarn rope_scaling attn_factor must be finite and > 0.0".into(),
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Precomputed rotary inverse frequencies (`len == rope_angles`) and cos/sin magnitude factor.
#[derive(Debug, Clone, PartialEq)]
pub struct RopeSchedule {
    pub inv_freq: Vec<f64>,
    pub attention_factor: f64,
}

fn yarn_get_mscale(scale: f64, mscale: f64) -> f64 {
    if scale <= 1.0 {
        1.0
    } else {
        0.1 * mscale * scale.ln() + 1.0
    }
}

/// Compute per-pair inverse frequencies and attention scaling factor matching Hugging Face
/// `transformers` `modeling_rope_utils.py` (`default`, `llama3`, and `yarn`).
pub fn compute_rope_schedule(
    head_dim: usize,
    theta: f64,
    partial_rotary_factor: Option<f64>,
    scaling: Option<&RopeScalingConfig>,
) -> RopeSchedule {
    let half = head_dim / 2;
    let rope_angles = partial_rotary_factor
        .map(|f| ((f * head_dim as f64) as usize) / 2)
        .unwrap_or(half)
        .min(half);
    if rope_angles == 0 {
        return RopeSchedule {
            inv_freq: Vec::new(),
            attention_factor: 1.0,
        };
    }
    let rotary_dim = rope_angles * 2;
    let dim_denom = if partial_rotary_factor.is_some() {
        rotary_dim as f64
    } else {
        head_dim as f64
    };

    match scaling {
        None => {
            let inv_freq = (0..rope_angles)
                .map(|i| 1.0 / theta.powf((2 * i) as f64 / dim_denom))
                .collect();
            RopeSchedule {
                inv_freq,
                attention_factor: 1.0,
            }
        }
        Some(&RopeScalingConfig::Llama3 {
            factor,
            low_freq_factor,
            high_freq_factor,
            original_max_position_embeddings,
        }) => {
            let old_ctx = original_max_position_embeddings as f64;
            let low_freq_wavelen = old_ctx / low_freq_factor;
            let high_freq_wavelen = old_ctx / high_freq_factor;
            let two_pi = 2.0 * std::f64::consts::PI;
            let inv_freq = (0..rope_angles)
                .map(|i| {
                    let base_inv = 1.0 / theta.powf((2 * i) as f64 / dim_denom);
                    let wavelen = two_pi / base_inv;
                    if wavelen < high_freq_wavelen {
                        base_inv
                    } else if wavelen > low_freq_wavelen {
                        base_inv / factor
                    } else {
                        let smooth = (old_ctx / wavelen - low_freq_factor)
                            / (high_freq_factor - low_freq_factor);
                        (1.0 - smooth) * (base_inv / factor) + smooth * base_inv
                    }
                })
                .collect();
            RopeSchedule {
                inv_freq,
                attention_factor: 1.0,
            }
        }
        Some(&RopeScalingConfig::Yarn {
            factor,
            original_max_position_embeddings,
            beta_fast,
            beta_slow,
            attention_factor,
            mscale,
            mscale_all_dim,
            truncate,
            legacy_attn_factor: _,
        }) => {
            let resolved_attn_factor = match attention_factor {
                Some(af) => af,
                None => match (mscale, mscale_all_dim) {
                    (Some(ms), Some(ms_all)) if ms != 0.0 && ms_all != 0.0 => {
                        yarn_get_mscale(factor, ms) / yarn_get_mscale(factor, ms_all)
                    }
                    _ => yarn_get_mscale(factor, 1.0),
                },
            };

            let old_ctx = original_max_position_embeddings as f64;
            let two_pi = 2.0 * std::f64::consts::PI;
            let two_ln_base = 2.0 * theta.ln();
            let find_correction_dim = |num_rotations: f64| -> f64 {
                (rotary_dim as f64 * (old_ctx / (num_rotations * two_pi)).ln()) / two_ln_base
            };
            let mut low = find_correction_dim(beta_fast);
            let mut high = find_correction_dim(beta_slow);
            if truncate {
                low = low.floor();
                high = high.ceil();
            }
            low = low.max(0.0);
            high = high.min((rotary_dim - 1) as f64);
            if (low - high).abs() == 0.0 {
                high += 0.001;
            }

            let inv_freq = (0..rope_angles)
                .map(|i| {
                    let pos_freq = theta.powf((2 * i) as f64 / dim_denom);
                    let inv_extrapolation = 1.0 / pos_freq;
                    let inv_interpolation = 1.0 / (factor * pos_freq);
                    let ramp = ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
                    let extrap_factor = 1.0 - ramp;
                    inv_interpolation * (1.0 - extrap_factor) + inv_extrapolation * extrap_factor
                })
                .collect();
            RopeSchedule {
                inv_freq,
                attention_factor: resolved_attn_factor,
            }
        }
    }
}

/// Architecture hyperparameters for a standard or Liquid hybrid decoder model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransformerConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_dim: Option<usize>,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_scaling: Option<RopeScalingConfig>,
    pub max_seq_len: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub eos_token_ids: Vec<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hybrid: Option<HybridConfig>,
}

impl TransformerConfig {
    pub fn validate(&self) -> Result<(), RuntimeError> {
        if self.vocab_size == 0
            || self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_layers == 0
            || self.num_heads == 0
            || self.num_kv_heads == 0
            || self.max_seq_len == 0
        {
            return Err(RuntimeError::InvalidConfig(
                "all transformer dimensions must be non-zero".to_owned(),
            ));
        }
        let head_dim = if let Some(hd) = self.head_dim {
            if hd == 0 || !hd.is_multiple_of(2) {
                return Err(RuntimeError::InvalidConfig(format!(
                    "explicit head_dim {hd} must be non-zero and even for RoPE"
                )));
            }
            hd
        } else {
            if !self.hidden_size.is_multiple_of(self.num_heads) {
                return Err(RuntimeError::InvalidConfig(format!(
                    "hidden_size {} not divisible by num_heads {}",
                    self.hidden_size, self.num_heads
                )));
            }
            let hd = self.hidden_size / self.num_heads;
            if !hd.is_multiple_of(2) {
                return Err(RuntimeError::InvalidConfig(format!(
                    "head_dim {hd} must be even for RoPE"
                )));
            }
            hd
        };
        let _ = head_dim;
        if !self.num_heads.is_multiple_of(self.num_kv_heads) {
            return Err(RuntimeError::InvalidConfig(format!(
                "num_heads {} not divisible by num_kv_heads {}",
                self.num_heads, self.num_kv_heads
            )));
        }
        for (name, value) in [
            ("rms_norm_eps", self.rms_norm_eps),
            ("rope_theta", self.rope_theta),
        ] {
            if !value.is_finite()
                || value <= 0.0
                || !(value as f32).is_finite()
                || value as f32 <= 0.0
            {
                return Err(RuntimeError::InvalidConfig(format!(
                    "{name} must be positive and finite in both CPU and GPU precision"
                )));
            }
        }
        // Shader arguments use u32. Check before any narrowing or dimension arithmetic.
        for dimension in [
            self.vocab_size,
            self.hidden_size,
            self.intermediate_size,
            self.num_layers,
            self.num_heads,
            self.num_kv_heads,
            self.max_seq_len,
        ] {
            u32::try_from(dimension).map_err(|_| {
                RuntimeError::InvalidConfig(
                    "transformer dimension exceeds the supported u32 range".into(),
                )
            })?;
        }
        let span = |name: &str, factors: &[usize]| -> Result<(), RuntimeError> {
            factors
                .iter()
                .try_fold(1_usize, |total, &factor| total.checked_mul(factor))
                .filter(|&bytes| bytes <= isize::MAX as usize)
                .ok_or_else(|| {
                    RuntimeError::InvalidConfig(format!(
                        "{name} dimension/byte arithmetic exceeds addressable storage"
                    ))
                })?;
            Ok(())
        };
        let kv_dim = self
            .num_kv_heads
            .checked_mul(head_dim)
            .ok_or_else(|| RuntimeError::InvalidConfig("KV dimension overflow".into()))?;
        span(
            "embedding/output projection",
            &[self.vocab_size, self.hidden_size, 8],
        )?;
        span(
            "attention projection",
            &[self.hidden_size, self.hidden_size, 8],
        )?;
        span(
            "MLP projection",
            &[self.hidden_size, self.intermediate_size, 8],
        )?;
        span("KV projection", &[kv_dim, self.hidden_size, 8])?;
        span(
            "sequence activations",
            &[self.max_seq_len, self.hidden_size, 8],
        )?;
        span("layer traces", &[self.num_layers, self.hidden_size, 8])?;
        span(
            "KV cache",
            &[self.num_layers, self.max_seq_len, kv_dim, 2, 8],
        )?;
        span(
            "layer directory",
            &[self.num_layers, std::mem::size_of::<TransformerBlock>()],
        )?;
        self.num_layers
            .checked_mul(7)
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| RuntimeError::InvalidConfig("operator count overflow".into()))?;
        if let Some(rs) = &self.rope_scaling {
            rs.validate()?;
            if self.gemma4().is_some() {
                return Err(RuntimeError::InvalidConfig(
                    "gemma4 uses dedicated proportional/default per-layer RoPE schedules".into(),
                ));
            }
        }
        let schedule =
            compute_rope_schedule(head_dim, self.rope_theta, None, self.rope_scaling.as_ref());
        if !schedule.attention_factor.is_finite()
            || schedule.attention_factor <= 0.0
            || !(schedule.attention_factor as f32).is_finite()
            || schedule.attention_factor as f32 <= 0.0
        {
            return Err(RuntimeError::InvalidConfig(
                "RoPE attention_factor must be positive and finite in both CPU and GPU precision"
                    .into(),
            ));
        }
        for &freq in &schedule.inv_freq {
            let max_angle = (self.max_seq_len - 1).max(1) as f64 * freq;
            if !freq.is_finite()
                || freq <= 0.0
                || !(freq as f32).is_finite()
                || !(max_angle as f32).is_finite()
            {
                return Err(RuntimeError::InvalidConfig(
                    "RoPE angle exceeds finite GPU precision".into(),
                ));
            }
        }
        if let Some(hyb) = &self.hybrid {
            if hyb.layer_types.len() != self.num_layers {
                return Err(RuntimeError::InvalidConfig(format!(
                    "hybrid layer_types length {} does not match num_layers {}",
                    hyb.layer_types.len(),
                    self.num_layers
                )));
            }
            if hyb.layer_types.contains(&LayerKind::Conv) && hyb.conv_l_cache == 0 {
                return Err(RuntimeError::InvalidConfig(
                    "hybrid conv layers require conv_l_cache > 0".into(),
                ));
            }
            if hyb.layer_types.contains(&LayerKind::SlidingAttention)
                && hyb.sliding_window.is_none_or(|w| w == 0)
            {
                return Err(RuntimeError::InvalidConfig(
                    "hybrid sliding_attention layers require non-zero sliding_window".into(),
                ));
            }
            if let Some(p) = hyb.full_attn_partial_rotary_factor
                && (!p.is_finite() || p <= 0.0 || p > 1.0)
            {
                return Err(RuntimeError::InvalidConfig(
                    "partial_rotary_factor must be in (0, 1]".into(),
                ));
            }
            if let Some(st) = hyb.sliding_attn_rope_theta
                && (!st.is_finite() || st <= 0.0 || !(st as f32).is_finite() || st as f32 <= 0.0)
            {
                return Err(RuntimeError::InvalidConfig(
                    "sliding_attn_rope_theta must be positive and finite".into(),
                ));
            }
            if hyb.family == ArchitectureFamily::Lfm2Moe {
                if hyb.num_experts == 0
                    || hyb.num_experts_per_tok == 0
                    || hyb.num_experts_per_tok > hyb.num_experts
                    || hyb.moe_intermediate_size == 0
                {
                    return Err(RuntimeError::InvalidConfig(
                        "invalid MoE expert/top-k/intermediate dimensions".into(),
                    ));
                }
                if !hyb.routed_scaling_factor.is_finite() {
                    return Err(RuntimeError::InvalidConfig(
                        "routed_scaling_factor must be finite".into(),
                    ));
                }
            }
            if let Some(g4) = &hyb.gemma4 {
                if g4.global_head_dim == 0 || !g4.global_head_dim.is_multiple_of(2) {
                    return Err(RuntimeError::InvalidConfig(format!(
                        "gemma4 global_head_dim {} must be non-zero and even",
                        g4.global_head_dim
                    )));
                }
                if g4.attention_k_eq_v
                    && let Some(gkv) = g4.num_global_kv_heads
                    && (gkv == 0 || !self.num_heads.is_multiple_of(gkv))
                {
                    return Err(RuntimeError::InvalidConfig(format!(
                        "num_heads {} not divisible by num_global_key_value_heads {gkv}",
                        self.num_heads
                    )));
                }
                gemma4::resolve_kv_sharing_sources(&hyb.layer_types, g4.num_kv_shared_layers)?;
                if let Some(cap) = g4.final_logit_softcapping
                    && (!cap.is_finite() || cap <= 0.0)
                {
                    return Err(RuntimeError::InvalidConfig(
                        "final_logit_softcapping must be positive and finite".into(),
                    ));
                }
                if g4.hidden_size_per_layer_input > 0 && g4.vocab_size_per_layer_input == 0 {
                    return Err(RuntimeError::InvalidConfig(
                        "vocab_size_per_layer_input must be non-zero when PLE is active".into(),
                    ));
                }
                if g4.enable_moe_block
                    && (hyb.num_experts == 0
                        || hyb.num_experts_per_tok == 0
                        || hyb.num_experts_per_tok > hyb.num_experts
                        || hyb.moe_intermediate_size == 0)
                {
                    return Err(RuntimeError::InvalidConfig(
                        "invalid Gemma 4 MoE expert/top-k/intermediate dimensions".into(),
                    ));
                }
            }
            if let Some(vc) = &hyb.vision {
                vc.validate()?;
            }
        }
        Ok(())
    }

    pub fn vision(&self) -> Option<&VisionConfig> {
        self.hybrid.as_ref().and_then(|h| h.vision.as_ref())
    }

    pub fn gemma4(&self) -> Option<&Gemma4Config> {
        self.hybrid.as_ref().and_then(|h| h.gemma4.as_ref())
    }

    pub fn effective_head_dim(&self, layer_idx: usize) -> usize {
        if let Some(g4) = self.gemma4()
            && self.effective_layer_kind(layer_idx) == LayerKind::FullAttention
        {
            return g4.global_head_dim;
        }
        self.head_dim()
    }

    pub fn effective_num_kv_heads(&self, layer_idx: usize) -> usize {
        if let Some(g4) = self.gemma4()
            && self.effective_layer_kind(layer_idx) == LayerKind::FullAttention
            && g4.attention_k_eq_v
            && let Some(gkv) = g4.num_global_kv_heads
        {
            return gkv;
        }
        self.num_kv_heads
    }

    pub fn is_kv_shared_layer(&self, layer_idx: usize) -> bool {
        if let Some(g4) = self.gemma4()
            && g4.num_kv_shared_layers > 0
        {
            let first_shared = self.num_layers.saturating_sub(g4.num_kv_shared_layers);
            return layer_idx >= first_shared;
        }
        false
    }

    pub fn text_model_prefix(&self) -> &'static str {
        if self.vision().is_some() || self.gemma4().is_some_and(|g| g.use_multimodal_prefix) {
            "model.language_model"
        } else {
            "model"
        }
    }

    pub fn is_hybrid(&self) -> bool {
        self.hybrid.is_some()
    }

    pub fn is_liquid(&self) -> bool {
        matches!(
            self.family(),
            ArchitectureFamily::Lfm2 | ArchitectureFamily::Lfm2Moe | ArchitectureFamily::Lfm3
        )
    }

    pub fn is_moe(&self) -> bool {
        self.hybrid.as_ref().is_some_and(|hm| hm.num_experts > 0)
    }

    pub fn has_conv_layers(&self) -> bool {
        self.hybrid
            .as_ref()
            .is_some_and(|h| h.layer_types.contains(&LayerKind::Conv))
    }

    pub fn family(&self) -> ArchitectureFamily {
        self.hybrid
            .as_ref()
            .map_or(ArchitectureFamily::StandardTransformer, |h| h.family)
    }

    pub fn effective_layer_kind(&self, layer_idx: usize) -> LayerKind {
        self.hybrid
            .as_ref()
            .and_then(|h| h.layer_types.get(layer_idx).copied())
            .unwrap_or(LayerKind::FullAttention)
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim.unwrap_or(self.hidden_size / self.num_heads)
    }

    /// Total query projection output width (`num_heads * head_dim`, which may exceed `hidden_size` on Qwen3).
    pub fn q_dim(&self) -> usize {
        self.num_heads * self.head_dim()
    }

    /// Estimate exact INT8 GPU KV-cache bytes required per context position across all attention layers.
    pub fn int8_kv_bytes_per_token(&self) -> u64 {
        if self.family() == ArchitectureFamily::Gemma4 {
            let mut per_tok = 0u64;
            for l in 0..self.num_layers {
                if self.is_kv_shared_layer(l) {
                    continue;
                }
                let kvh = self.effective_num_kv_heads(l) as u64;
                let hd = self.effective_head_dim(l) as u64;
                per_tok = per_tok.saturating_add(kvh.saturating_mul(hd * 2 + 8));
            }
            return per_tok;
        }
        let kv_dim = self.num_kv_heads * self.head_dim();
        let data_bytes = (kv_dim as u64).saturating_mul(2);
        let scale_bytes = (self.num_kv_heads as u64).saturating_mul(8);
        let attn_layers = self.hybrid.as_ref().map_or(self.num_layers, |h| {
            h.layer_types
                .iter()
                .filter(|&&k| k != LayerKind::Conv)
                .count()
        });
        (attn_layers as u64).saturating_mul(data_bytes + scale_bytes)
    }

    /// Select effective context window length honoring an explicit override or VRAM-safe auto rung.
    pub fn resolve_context_limit(
        &self,
        vram_weight_bytes: u64,
        options: QCoreLoadOptions,
    ) -> usize {
        if let Some(explicit) = options.context_limit_override {
            return explicit.max(1);
        }
        if self.max_seq_len <= 4096 {
            return self.max_seq_len;
        }
        let budget_bytes = options.vram_budget_bytes.unwrap_or(7_247_757_312);
        let overhead_bytes: u64 = 550 * 1024 * 1024;
        let kv_avail =
            budget_bytes.saturating_sub(vram_weight_bytes.saturating_add(overhead_bytes));
        let bpt = self.int8_kv_bytes_per_token().max(1);
        let max_affordable = (kv_avail / bpt) as usize;
        for &rung in &[8192usize, 4096, 2048, 1024, 512] {
            if rung <= self.max_seq_len && rung <= max_affordable {
                return rung;
            }
        }
        self.max_seq_len.min(1024)
    }

    /// Admit the supported unscaled Llama/Qwen2 subset of Hugging Face configurations.
    pub fn from_hf_config_bytes(bytes: &[u8]) -> Result<Self, RuntimeError> {
        admission::parse(bytes)
    }

    /// Extract deduplicated `eos_token_id` values from an upstream `generation_config.json`.
    pub fn parse_generation_config_eos_bytes(bytes: &[u8]) -> Result<Vec<usize>, RuntimeError> {
        admission::parse_generation_config_eos_ids(bytes)
    }

    /// Bind cached calibration/reference data to effective settings and runtime semantics.
    /// Advance this domain whenever execution/admission changes invalidate earlier evidence.
    pub fn execution_identity(&self) -> Result<String, RuntimeError> {
        self.validate()?;
        // Decoding stop tokens do not alter calibration or forward-pass logits.
        let mut canonical = self.clone();
        canonical.eos_token_ids.clear();
        let settings = serde_json::to_vec(&canonical)
            .map_err(|e| RuntimeError::InvalidConfig(format!("execution identity: {e}")))?;
        let mut sha = qml_core::Sha256::new();
        sha.update(b"Q-Core/SENTINEL-execution-v1\0");
        sha.update(&settings);
        Ok(sha.finalize_hex())
    }
}

#[derive(Debug)]
pub enum RuntimeError {
    InvalidConfig(String),
    Qmf(QmfError),
    Matrix(MatrixError),
    TokenOutOfRange { token: usize, vocab_size: usize },
    ContextLengthExceeded { position: usize, max_seq_len: usize },
    EmptyPrompt,
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(m) => write!(f, "invalid transformer config: {m}"),
            Self::Qmf(e) => write!(f, "QMF load error: {e}"),
            Self::Matrix(e) => write!(f, "operator execution error: {e}"),
            Self::TokenOutOfRange { token, vocab_size } => {
                write!(f, "token id {token} out of vocab range 0..{vocab_size}")
            }
            Self::ContextLengthExceeded {
                position,
                max_seq_len,
            } => write!(
                f,
                "sequence position {position} exceeds max_seq_len {max_seq_len}"
            ),
            Self::EmptyPrompt => write!(f, "prompt token sequence must not be empty"),
        }
    }
}

impl std::error::Error for RuntimeError {}
impl From<QmfError> for RuntimeError {
    fn from(v: QmfError) -> Self {
        Self::Qmf(v)
    }
}
impl From<MatrixError> for RuntimeError {
    fn from(v: MatrixError) -> Self {
        Self::Matrix(v)
    }
}

/// Storage precision mode for CPU incremental KV-cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum KvCacheMode {
    /// Full-precision f64 KV-cache reference.
    #[default]
    Fp64,
    /// Per-token symmetric INT8 KV-cache with f16 scales (~7.5x smaller than f64).
    Int8,
}

#[derive(Debug, Clone)]
struct Int8KvEntry {
    scale_f16: u16,
    codes: Vec<i8>,
}

impl Int8KvEntry {
    fn encode(vec: &[f64]) -> Self {
        let absmax = vec.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let scale = if absmax > 0.0 { absmax / 127.0 } else { 0.0 };
        let scale_f16 = f32_to_f16(scale as f32);
        let eff = f64::from(f16_to_f32(scale_f16));
        let codes = if eff > 0.0 {
            vec.iter()
                .map(|&v| (v / eff).round().clamp(-127.0, 127.0) as i8)
                .collect()
        } else {
            vec![0i8; vec.len()]
        };
        Self { scale_f16, codes }
    }

    #[inline]
    fn scale(&self) -> f64 {
        f64::from(f16_to_f32(self.scale_f16))
    }
}

/// Incremental key-value and convolutional state cache for autoregressive decoding
/// (supports FP64, INT8, recurrent short-conv states, and GPU-resident KV).
pub struct KvCache {
    mode: KvCacheMode,
    keys: Vec<Vec<Vec<f64>>>,   // [layer][pos][kv_dim] (Fp64 mode)
    values: Vec<Vec<Vec<f64>>>, // [layer][pos][kv_dim] (Fp64 mode)
    keys_i8: Vec<Vec<Int8KvEntry>>,
    values_i8: Vec<Vec<Int8KvEntry>>,
    conv_states: Vec<Vec<f64>>, // [layer][hidden_size * (conv_l_cache - 1)]
    gpu_kv: Option<GpuKvCache>,
}

impl KvCache {
    pub fn new(num_layers: usize) -> Self {
        Self::with_mode(num_layers, KvCacheMode::Fp64)
    }

    pub fn new_int8(num_layers: usize) -> Self {
        Self::with_mode(num_layers, KvCacheMode::Int8)
    }

    pub fn with_mode(num_layers: usize, mode: KvCacheMode) -> Self {
        Self {
            mode,
            keys: (0..num_layers).map(|_| Vec::new()).collect(),
            values: (0..num_layers).map(|_| Vec::new()).collect(),
            keys_i8: (0..num_layers).map(|_| Vec::new()).collect(),
            values_i8: (0..num_layers).map(|_| Vec::new()).collect(),
            conv_states: (0..num_layers).map(|_| Vec::new()).collect(),
            gpu_kv: None,
        }
    }

    pub fn mode(&self) -> KvCacheMode {
        self.mode
    }

    pub fn seq_len(&self) -> usize {
        if let Some(g) = &self.gpu_kv {
            return g.seq_len();
        }
        match self.mode {
            KvCacheMode::Fp64 => self.keys.iter().map(Vec::len).max().unwrap_or(0),
            KvCacheMode::Int8 => self.keys_i8.iter().map(Vec::len).max().unwrap_or(0),
        }
    }

    /// Rewind the KV cache to `new_seq_len` entries for safe prefix reuse.
    /// Zeroes recurrent conv states whenever `new_seq_len == 0`.
    pub fn truncate(&mut self, new_seq_len: usize) {
        if let Some(g) = &mut self.gpu_kv {
            g.truncate(new_seq_len);
        }
        for layer in &mut self.keys {
            layer.truncate(new_seq_len);
        }
        for layer in &mut self.values {
            layer.truncate(new_seq_len);
        }
        for layer in &mut self.keys_i8 {
            layer.truncate(new_seq_len);
        }
        for layer in &mut self.values_i8 {
            layer.truncate(new_seq_len);
        }
        if new_seq_len == 0 {
            for state in &mut self.conv_states {
                state.fill(0.0);
            }
        }
    }

    /// Reset all cached KV entries while preserving allocated VRAM buffers for instant reuse.
    pub fn reset(&mut self) {
        self.truncate(0);
    }

    /// Reported VRAM bytes occupied by this cache when GPU-resident.
    pub fn vram_bytes(&self) -> u64 {
        self.gpu_kv.as_ref().map_or(0, GpuKvCache::vram_bytes)
    }
}

/// Reusable multi-turn session KV-cache pairing cached token IDs with their live KV state.
pub struct SessionKvCache {
    tokens: Vec<usize>,
    cache: KvCache,
}

impl SessionKvCache {
    pub fn new(num_layers: usize, mode: KvCacheMode) -> Self {
        Self {
            tokens: Vec::new(),
            cache: KvCache::with_mode(num_layers, mode),
        }
    }

    pub fn mode(&self) -> KvCacheMode {
        self.cache.mode()
    }

    pub fn cached_tokens(&self) -> &[usize] {
        &self.tokens
    }

    pub fn vram_bytes(&self) -> u64 {
        self.cache.vram_bytes()
    }

    pub fn clear(&mut self) {
        self.tokens.clear();
        self.cache.reset();
    }

    /// Compute the longest matching token prefix with `prompt_tokens` that leaves at least one
    /// token to evaluate (so logits for the final prompt position are always freshly produced).
    pub fn reusable_prefix_len(&self, prompt_tokens: &[usize]) -> usize {
        if prompt_tokens.len() <= 1 || self.tokens.is_empty() {
            return 0;
        }
        let max_match = self.tokens.len().min(prompt_tokens.len() - 1);
        let mut matched = 0;
        while matched < max_match && self.tokens[matched] == prompt_tokens[matched] {
            matched += 1;
        }
        matched
    }
}

/// Sampling parameters supported natively by Q-Core decoding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SamplingParams {
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: usize,
    pub repeat_penalty: f64,
    pub seed: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stop_token_ids: Vec<usize>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            repeat_penalty: 1.0,
            seed: 0,
            stop_token_ids: Vec::new(),
        }
    }
}

/// Execution backend selection for Q-Core inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum QCoreBackend {
    /// Automatically prefer hardware GPU Full-Resident execution, falling back cleanly
    /// with explicit diagnostic reporting if no hardware GPU adapter is available.
    #[default]
    Auto,
    /// Multi-threaded Rayon CPU execution over compressed QMF operators.
    Cpu,
    /// Persistent GPU-resident compressed linear operators via WGPU compute shaders,
    /// with RMSNorm/RoPE/Attention on CPU.
    GpuHybrid,
    /// Full GPU-resident single-submission transformer execution (RMSNorm, RoPE,
    /// Qwen2 biases, VRAM KV-cache, GQA attention, SwiGLU, residuals, GPU Hadamard,
    /// and direct compressed matvecs in ONE submission per token), falling back to
    /// `GpuHybrid` or `Cpu` with explicit diagnostics if hardware is unavailable.
    GpuFull,
}

/// Runtime backend telemetry for an initialized [`QCoreModel`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QCoreBackendStats {
    pub backend: String,
    pub gpu_adapter: Option<String>,
    pub gpu_resident_operators: usize,
    pub cpu_fallback_operators: usize,
    pub vram_weight_bytes: u64,
    pub shared_latents_deduped_gpu: usize,
    #[serde(default)]
    pub fallback_reason: Option<String>,
}

#[derive(Clone)]
enum GpuOperator {
    Single(Arc<PersistentGpuMatrix>),
    LowRankSvd {
        left: Arc<PersistentGpuMatrix>,
        right: Arc<PersistentGpuMatrix>,
    },
    RmqSharedBasis {
        u_shared: Arc<PersistentGpuMatrix>,
        core: Arc<PersistentGpuMatrix>,
        vt_shared: Arc<PersistentGpuMatrix>,
        sparse_residual: Option<SparseResidual>,
    },
    RmqSharedCore {
        left: Arc<PersistentGpuMatrix>,
        shared_core: Arc<PersistentGpuMatrix>,
        right: Arc<PersistentGpuMatrix>,
        sparse_residual: Option<SparseResidual>,
    },
    EchoCorrected {
        base: Arc<PersistentGpuMatrix>,
        low_rank: Option<(Arc<PersistentGpuMatrix>, Arc<PersistentGpuMatrix>)>,
        sparse_residual: Option<SparseResidual>,
    },
}

impl GpuOperator {
    fn to_full_op(&self) -> Option<GpuFullOperator> {
        match self {
            Self::Single(m) => Some(GpuFullOperator::Single(Arc::clone(m))),
            Self::EchoCorrected {
                base,
                low_rank,
                sparse_residual,
            } if sparse_residual.is_none() => match low_rank {
                None => Some(GpuFullOperator::Single(Arc::clone(base))),
                Some((left, right)) => Some(GpuFullOperator::EchoLowRank {
                    base: Arc::clone(base),
                    left: Arc::clone(left),
                    right: Arc::clone(right),
                }),
            },
            _ => None,
        }
    }
    fn matvec(&self, x: &[f64]) -> Result<Vec<f64>, MatrixError> {
        let map_err = |_| MatrixError::Empty;
        match self {
            Self::Single(m) => m.matvec(x).map_err(map_err),
            Self::LowRankSvd { left, right } => {
                let t = right.matvec(x).map_err(map_err)?;
                left.matvec(&t).map_err(map_err)
            }
            Self::RmqSharedBasis {
                u_shared,
                core,
                vt_shared,
                sparse_residual,
            } => {
                let t1 = vt_shared.matvec(x).map_err(map_err)?;
                let t2 = core.matvec(&t1).map_err(map_err)?;
                let mut y = u_shared.matvec(&t2).map_err(map_err)?;
                if let Some(sp) = sparse_residual {
                    sp.add_matvec_into(x, &mut y)?;
                }
                Ok(y)
            }
            Self::RmqSharedCore {
                left,
                shared_core,
                right,
                sparse_residual,
            } => {
                let t1 = right.matvec(x).map_err(map_err)?;
                let t2 = shared_core.matvec(&t1).map_err(map_err)?;
                let mut y = left.matvec(&t2).map_err(map_err)?;
                if let Some(sp) = sparse_residual {
                    sp.add_matvec_into(x, &mut y)?;
                }
                Ok(y)
            }
            Self::EchoCorrected {
                base,
                low_rank,
                sparse_residual,
            } => {
                let mut y = base.matvec(x).map_err(map_err)?;
                if let Some((left, right)) = low_rank {
                    let t = right.matvec(x).map_err(map_err)?;
                    let dy = left.matvec(&t).map_err(map_err)?;
                    for (a, &b) in y.iter_mut().zip(&dy) {
                        *a += b;
                    }
                }
                if let Some(sp) = sparse_residual {
                    sp.add_matvec_into(x, &mut y)?;
                }
                Ok(y)
            }
        }
    }
}

struct RuntimeOperator {
    cpu: Option<QmfOperator>,
    gpu: Option<GpuOperator>,
    rows: usize,
    cols: usize,
    bf16_payload_bytes: u64,
}

impl RuntimeOperator {
    fn cpu_only(cpu: QmfOperator) -> Self {
        Self::with_gpu(cpu, None, true)
    }
    fn with_gpu(cpu: QmfOperator, gpu: Option<GpuOperator>, keep_cpu_rows: bool) -> Self {
        let rows = cpu.rows();
        let cols = cpu.cols();
        let bf16_payload_bytes = bf16_payload_bytes(&cpu);
        let keep = keep_cpu_backing(&cpu, gpu.is_some(), keep_cpu_rows);
        Self {
            cpu: if keep { Some(cpu) } else { None },
            gpu,
            rows,
            cols,
            bf16_payload_bytes,
        }
    }
    fn parameter_count(&self) -> u64 {
        (self.rows * self.cols) as u64
    }
    fn matvec(&self, x: &[f64]) -> Result<Vec<f64>, RuntimeError> {
        if let Some(gpu) = &self.gpu {
            Ok(gpu.matvec(x)?)
        } else {
            let cpu = self.cpu.as_ref().ok_or_else(|| {
                RuntimeError::InvalidConfig(
                    "operator has neither retained CPU backing nor a GPU operator".into(),
                )
            })?;
            Ok(cpu.matvec(x)?)
        }
    }

    fn decode_row(&self, row: usize) -> Result<Vec<f64>, RuntimeError> {
        let cpu = self.cpu.as_ref().ok_or_else(|| {
            RuntimeError::InvalidConfig(
                "CPU row decoding is unavailable for a GPU-only BF16 operator".into(),
            )
        })?;
        Ok(cpu.decode_row(row)?)
    }
}

fn bf16_payload_bytes(cpu: &QmfOperator) -> u64 {
    match cpu {
        QmfOperator::DenseBf16(matrix) => (matrix.raw_bits().len() as u64) * 2,
        _ => 0,
    }
}
fn keep_cpu_backing(cpu: &QmfOperator, gpu_admitted: bool, keep_cpu_rows: bool) -> bool {
    keep_cpu_rows || !gpu_admitted || !matches!(cpu, QmfOperator::DenseBf16(_))
}
fn checked_gpu_weight_total(current: u64, added: u64, budget: u64) -> Option<u64> {
    current.checked_add(added).filter(|&total| total <= budget)
}
fn gpu_upload_upper_bound(cpu: &QmfOperator) -> Option<u64> {
    match cpu {
        QmfOperator::DenseBf16(matrix) => (matrix.raw_bits().len() as u64)
            .checked_add(1)?
            .checked_div(2)?
            .checked_mul(4)?
            .checked_add(16),
        QmfOperator::DenseF16(matrix) => (matrix.raw_bits().len() as u64)
            .checked_add(1)?
            .checked_div(2)?
            .checked_mul(4)?
            .checked_add(16),
        QmfOperator::DenseF32(matrix) => (matrix.rows() as u64)
            .checked_mul(matrix.cols() as u64)?
            .checked_mul(4)?
            .checked_add(16),
        // Existing encoded-storage estimates overbound GPU factor precision;
        // allow uniform/padding overhead and do not assume latent cache hits.
        _ => u64::try_from(cpu.storage_breakdown().total_bytes())
            .ok()?
            .checked_add(256),
    }
}

struct GpuUploadContext {
    engine: Arc<WgpuMatvecEngine>,
    latent_gpu_cache: HashMap<usize, Arc<PersistentGpuMatrix>>,
    vram_weight_bytes: u64,
    vram_weight_budget_bytes: u64,
    gpu_resident_operators: usize,
    cpu_fallback_operators: usize,
}

impl GpuUploadContext {
    fn new_with_budget(engine: Arc<WgpuMatvecEngine>, vram_weight_budget_bytes: u64) -> Self {
        Self {
            engine,
            latent_gpu_cache: HashMap::new(),
            vram_weight_bytes: 0,
            vram_weight_budget_bytes,
            gpu_resident_operators: 0,
            cpu_fallback_operators: 0,
        }
    }

    fn recommended_weight_budget(config: &TransformerConfig, options: QCoreLoadOptions) -> u64 {
        let total = options.vram_budget_bytes.unwrap_or(6_750_000_000);
        let ctx_est = options
            .context_limit_override
            .unwrap_or_else(|| config.max_seq_len.min(2048)) as u64;
        let kv_est = config
            .int8_kv_bytes_per_token()
            .saturating_mul(ctx_est)
            .min(total / 3);
        let runtime_pad = if options.vram_budget_bytes.is_some() {
            (total / 20).min(128 * 1024 * 1024)
        } else {
            180 * 1024 * 1024
        };
        total.saturating_sub(kv_est.saturating_add(runtime_pad))
    }

    fn wrap(&mut self, cpu: QmfOperator, keep_cpu_rows: bool) -> RuntimeOperator {
        if gpu_upload_upper_bound(&cpu)
            .and_then(|added| {
                checked_gpu_weight_total(
                    self.vram_weight_bytes,
                    added,
                    self.vram_weight_budget_bytes,
                )
            })
            .is_none()
        {
            self.cpu_fallback_operators += 1;
            return RuntimeOperator::cpu_only(cpu);
        }
        let prior_latents = self
            .latent_gpu_cache
            .keys()
            .copied()
            .collect::<std::collections::BTreeSet<_>>();
        let mut cache_opt = Some(&mut self.latent_gpu_cache);
        let uploaded = upload_operator_stateless(&self.engine, &cpu, &mut cache_opt);
        let gpu_op = match uploaded {
            Some((op, added_bytes)) => {
                if let Some(total) = checked_gpu_weight_total(
                    self.vram_weight_bytes,
                    added_bytes,
                    self.vram_weight_budget_bytes,
                ) {
                    self.vram_weight_bytes = total;
                    self.gpu_resident_operators += 1;
                    Some(op)
                } else {
                    self.cpu_fallback_operators += 1;
                    None
                }
            }
            None => {
                self.cpu_fallback_operators += 1;
                None
            }
        };
        if gpu_op.is_none() {
            self.latent_gpu_cache
                .retain(|key, _| prior_latents.contains(key));
        }
        RuntimeOperator::with_gpu(cpu, gpu_op, keep_cpu_rows)
    }
}

fn upload_operator_stateless(
    engine: &Arc<WgpuMatvecEngine>,
    cpu: &QmfOperator,
    latent_cache: &mut Option<&mut std::collections::HashMap<usize, Arc<PersistentGpuMatrix>>>,
) -> Option<(GpuOperator, u64)> {
    match cpu {
        QmfOperator::DenseF32(m) => engine
            .upload_f32(m)
            .ok()
            .map(|p| (GpuOperator::Single(Arc::new(p)), 0))
            .map(|(op, _)| {
                let b = match &op {
                    GpuOperator::Single(p) => p.vram_bytes(),
                    _ => 0,
                };
                (op, b)
            }),
        QmfOperator::DenseF16(m) => engine.upload_fp16(m).ok().map(|p| {
            let b = p.vram_bytes();
            (GpuOperator::Single(Arc::new(p)), b)
        }),
        QmfOperator::DenseBf16(m) => engine.upload_bf16(m).ok().map(|p| {
            let b = p.vram_bytes();
            (GpuOperator::Single(Arc::new(p)), b)
        }),
        QmfOperator::Int8Sym(m) => engine.upload_int8_sym(m).ok().map(|p| {
            let b = p.vram_bytes();
            (GpuOperator::Single(Arc::new(p)), b)
        }),
        QmfOperator::Int4Sym(m) => engine.upload_int4_sym(m).ok().map(|p| {
            let b = p.vram_bytes();
            (GpuOperator::Single(Arc::new(p)), b)
        }),
        QmfOperator::Int4Asym(m) => engine.upload_int4_asym(m).ok().map(|p| {
            let b = p.vram_bytes();
            (GpuOperator::Single(Arc::new(p)), b)
        }),
        QmfOperator::LowRankSvd(svd) => {
            let left = engine.upload_quantized_factor(svd.left()).ok()?;
            let right = engine.upload_quantized_factor(svd.right()).ok()?;
            let b = left.vram_bytes() + right.vram_bytes();
            Some((
                GpuOperator::LowRankSvd {
                    left: Arc::new(left),
                    right: Arc::new(right),
                },
                b,
            ))
        }
        QmfOperator::RmqSharedBasis {
            u_shared,
            core,
            vt_shared,
            sparse_residual,
            ..
        } => {
            let mut added = 0u64;
            let upload_latent = |f: &Arc<QuantizedFactor>,
                                 lc: &mut Option<
                &mut std::collections::HashMap<usize, Arc<PersistentGpuMatrix>>,
            >,
                                 acc: &mut u64|
             -> Option<Arc<PersistentGpuMatrix>> {
                if let Some(map) = lc.as_mut() {
                    let key = Arc::as_ptr(f) as usize;
                    if let Some(existing) = map.get(&key) {
                        return Some(Arc::clone(existing));
                    }
                    let up = Arc::new(engine.upload_quantized_factor(f).ok()?);
                    *acc += up.vram_bytes();
                    map.insert(key, Arc::clone(&up));
                    Some(up)
                } else {
                    let up = Arc::new(engine.upload_quantized_factor(f).ok()?);
                    *acc += up.vram_bytes();
                    Some(up)
                }
            };
            let u_gpu = upload_latent(u_shared, latent_cache, &mut added)?;
            let vt_gpu = upload_latent(vt_shared, latent_cache, &mut added)?;
            let c_gpu = engine.upload_quantized_factor(core).ok()?;
            added += c_gpu.vram_bytes();
            Some((
                GpuOperator::RmqSharedBasis {
                    u_shared: u_gpu,
                    core: Arc::new(c_gpu),
                    vt_shared: vt_gpu,
                    sparse_residual: sparse_residual.clone(),
                },
                added,
            ))
        }
        QmfOperator::RmqSharedCore {
            left,
            shared_core,
            right,
            sparse_residual,
            ..
        } => {
            let mut added = 0u64;
            let s_gpu = if let Some(map) = latent_cache.as_mut() {
                let key = Arc::as_ptr(shared_core) as usize;
                if let Some(existing) = map.get(&key) {
                    Arc::clone(existing)
                } else {
                    let up = Arc::new(engine.upload_quantized_factor(shared_core).ok()?);
                    added += up.vram_bytes();
                    map.insert(key, Arc::clone(&up));
                    up
                }
            } else {
                let up = Arc::new(engine.upload_quantized_factor(shared_core).ok()?);
                added += up.vram_bytes();
                up
            };
            let l_gpu = engine.upload_quantized_factor(left).ok()?;
            let r_gpu = engine.upload_quantized_factor(right).ok()?;
            added += l_gpu.vram_bytes() + r_gpu.vram_bytes();
            Some((
                GpuOperator::RmqSharedCore {
                    left: Arc::new(l_gpu),
                    shared_core: s_gpu,
                    right: Arc::new(r_gpu),
                    sparse_residual: sparse_residual.clone(),
                },
                added,
            ))
        }
        QmfOperator::Int3Asym(m) => engine.upload_int3_asym(m).ok().map(|p| {
            let b = p.vram_bytes();
            (GpuOperator::Single(Arc::new(p)), b)
        }),
        QmfOperator::Int2Asym(m) => engine.upload_int2_asym(m).ok().map(|p| {
            let b = p.vram_bytes();
            (GpuOperator::Single(Arc::new(p)), b)
        }),
        QmfOperator::TernaryPacked(m) => engine.upload_ternary_packed(m).ok().map(|p| {
            let b = p.vram_bytes();
            (GpuOperator::Single(Arc::new(p)), b)
        }),
        QmfOperator::VectorQuant(m) => engine.upload_vector_quant(m).ok().map(|p| {
            let b = p.vram_bytes();
            (GpuOperator::Single(Arc::new(p)), b)
        }),
        QmfOperator::EchoCorrected(echo) => {
            let base = match echo.base() {
                EchoBaseOperator::Int3Asym(m) => engine.upload_int3_asym(m).ok(),
                EchoBaseOperator::Int2Asym(m) => engine.upload_int2_asym(m).ok(),
                EchoBaseOperator::Ternary(m) => engine.upload_ternary_packed(m).ok(),
                EchoBaseOperator::VectorQuant(m) => engine.upload_vector_quant(m).ok(),
            }?;
            let mut added = base.vram_bytes();
            let low_rank = if let Some(lr) = echo.low_rank_adapter() {
                match (
                    engine.upload_quantized_factor(lr.left()).ok(),
                    engine.upload_quantized_factor(lr.right()).ok(),
                ) {
                    (Some(l), Some(r)) => {
                        added += l.vram_bytes() + r.vram_bytes();
                        Some((Arc::new(l), Arc::new(r)))
                    }
                    _ => None,
                }
            } else {
                None
            };
            Some((
                GpuOperator::EchoCorrected {
                    base: Arc::new(base),
                    low_rank,
                    sparse_residual: echo.sparse_residual().cloned(),
                },
                added,
            ))
        }
    }
}

enum LayerOperator {
    Attention {
        head_dim: usize,
        num_kv_heads: usize,
        q_proj: RuntimeOperator,
        q_bias: Option<Vec<f64>>,
        q_norm: Option<Vec<f64>>,
        k_proj: Option<Box<RuntimeOperator>>,
        k_bias: Option<Vec<f64>>,
        k_norm: Option<Vec<f64>>,
        v_proj: Option<Box<RuntimeOperator>>,
        v_bias: Option<Vec<f64>>,
        v_norm_no_scale: bool,
        k_eq_v: bool,
        o_proj: Box<RuntimeOperator>,
        gate_proj: Option<RuntimeOperator>,
        sliding_window: Option<usize>,
        rope_theta: f64,
        partial_rotary_factor: Option<f64>,
        attn_scale: Option<f64>,
        kv_shared_from: Option<usize>,
    },
    ShortConv {
        in_proj: RuntimeOperator,
        in_proj_bias: Option<Vec<f64>>,
        conv_kernel: Vec<f64>,
        conv_l_cache: usize,
        conv_bias: Option<Vec<f64>>,
        out_proj: RuntimeOperator,
        out_proj_bias: Option<Vec<f64>>,
    },
}

struct MoeExpertOps {
    w1: QmfOperator,
    w2: QmfOperator,
    w3: QmfOperator,
}

#[derive(Clone)]
struct CachedGpuExpert {
    w1: GpuOperator,
    w2: GpuOperator,
    w3: GpuOperator,
}

enum LayerFfn {
    Dense {
        gate_proj: RuntimeOperator,
        up_proj: Box<RuntimeOperator>,
        down_proj: Box<RuntimeOperator>,
        use_gelu_tanh: bool,
    },
    Moe {
        gate: RuntimeOperator,
        expert_bias: Option<Vec<f64>>,
        experts: Vec<MoeExpertOps>,
        num_experts_per_tok: usize,
        norm_topk_prob: bool,
        routed_scaling_factor: f64,
    },
    Gemma4DensePlusMoe {
        dense_gate: Box<RuntimeOperator>,
        dense_up: Box<RuntimeOperator>,
        dense_down: Box<RuntimeOperator>,
        post_ffn_norm_1: Vec<f64>,
        pre_ffn_norm_2: Vec<f64>,
        router_proj: Box<RuntimeOperator>,
        router_scale: Vec<f64>,
        per_expert_scale: Vec<f64>,
        experts: Vec<MoeExpertOps>,
        post_ffn_norm_2: Vec<f64>,
        top_k: usize,
    },
}

struct TransformerBlock {
    input_norm: Vec<f64>,
    post_operator_norm: Option<Vec<f64>>,
    operator: LayerOperator,
    post_attn_norm: Vec<f64>,
    post_ffn_norm: Option<Vec<f64>>,
    ffn: LayerFfn,
    ple_gate: Option<RuntimeOperator>,
    ple_proj: Option<RuntimeOperator>,
    post_ple_norm: Option<Vec<f64>>,
    layer_scalar: Option<f64>,
}

/// Executable decoder-only, Gemma 4, Liquid hybrid, or Liquid sparse-MoE model loaded directly from QMF v1.
pub struct QCoreModel {
    config: TransformerConfig,
    embed_tokens: Arc<RuntimeOperator>,
    embed_tokens_per_layer: Option<Arc<RuntimeOperator>>,
    per_layer_model_projection: Option<Arc<RuntimeOperator>>,
    per_layer_projection_norm: Option<Vec<f64>>,
    layers: Vec<TransformerBlock>,
    final_norm: Vec<f64>,
    lm_head: Arc<RuntimeOperator>,
    gpu_full: Option<Arc<GpuFullModel>>,
    gpu_layers: usize,
    shared_latents_deduped: usize,
    backend_stats: QCoreBackendStats,
    gpu_engine: Option<Arc<WgpuMatvecEngine>>,
    expert_cache: Option<Arc<GpuExpertSlotCache<CachedGpuExpert>>>,
    sparse_telemetry: Arc<SparseMoeTelemetry>,
    vision_tower: Option<VisionTower>,
}

fn try_build_gpu_full_or_split(
    engine: Arc<WgpuMatvecEngine>,
    config: &TransformerConfig,
    layers: &[TransformerBlock],
    final_norm: &[f64],
    lm_head: &RuntimeOperator,
) -> Result<(Arc<GpuFullModel>, usize), String> {
    if config.has_conv_layers() {
        return Err(
            "Hybrid ShortConv architecture not eligible for GpuFull; running WGPU Hybrid"
                .to_owned(),
        );
    }
    if config.is_moe() {
        return Err(
            "Sparse MoE architecture uses dynamic GPU expert cache; running WGPU Hybrid".to_owned(),
        );
    }
    let is_gemma4 = config.family() == ArchitectureFamily::Gemma4;
    let to_spec = |idx: usize, blk: &TransformerBlock| -> Result<GpuFullLayerSpec, String> {
        let req = |op: &RuntimeOperator, name: &str| {
            op.gpu
                .as_ref()
                .and_then(GpuOperator::to_full_op)
                .ok_or_else(|| {
                    format!(
                        "layer {idx} {name} operator is not eligible for single-submission GpuFull"
                    )
                })
        };
        let (
            head_dim,
            num_kv_heads,
            q_proj,
            q_bias,
            q_norm,
            k_proj,
            k_bias,
            k_norm,
            v_proj,
            v_bias,
            o_proj,
            v_norm_no_scale,
            k_eq_v,
            attn_scale,
            kv_shared_from,
            sliding_window,
            rope_theta,
            partial_rotary_factor,
        ) = match &blk.operator {
            LayerOperator::Attention {
                gate_proj: Some(_), ..
            } => {
                return Err(format!(
                    "layer {idx} gated attention is not eligible for GpuFull; running WGPU Hybrid"
                ));
            }
            LayerOperator::Attention {
                head_dim,
                num_kv_heads,
                q_proj,
                q_bias,
                q_norm,
                k_proj,
                k_bias,
                k_norm,
                v_proj,
                v_bias,
                o_proj,
                gate_proj: None,
                v_norm_no_scale,
                k_eq_v,
                attn_scale,
                kv_shared_from,
                sliding_window,
                rope_theta,
                partial_rotary_factor,
            } => {
                if *head_dim == 0 || *head_dim > 512 || !head_dim.is_multiple_of(2) {
                    return Err(format!(
                        "layer {idx} head_dim={head_dim} exceeds GpuFull limit (512)"
                    ));
                }
                if kv_shared_from.is_none() && (k_proj.is_none() || (v_proj.is_none() && !*k_eq_v))
                {
                    return Err(format!(
                        "layer {idx} missing k_proj/v_proj on unshared attention layer"
                    ));
                }
                (
                    *head_dim,
                    *num_kv_heads,
                    q_proj,
                    q_bias,
                    q_norm,
                    k_proj,
                    k_bias,
                    k_norm,
                    v_proj,
                    v_bias,
                    o_proj,
                    *v_norm_no_scale,
                    *k_eq_v,
                    *attn_scale,
                    *kv_shared_from,
                    *sliding_window,
                    *rope_theta,
                    *partial_rotary_factor,
                )
            }
            LayerOperator::ShortConv { .. } => {
                return Err(
                    "ShortConv layer not eligible for GpuFull; running WGPU Hybrid".to_owned(),
                );
            }
        };
        let (gate_proj, up_proj, down_proj, use_gelu_tanh, inter_size) = match &blk.ffn {
            LayerFfn::Dense {
                gate_proj,
                up_proj,
                down_proj,
                use_gelu_tanh,
            } => (
                gate_proj,
                up_proj,
                down_proj,
                *use_gelu_tanh,
                gate_proj.rows,
            ),
            LayerFfn::Moe { .. } | LayerFfn::Gemma4DensePlusMoe { .. } => {
                return Err("MoE layer not eligible for standard GpuFull".to_owned());
            }
        };
        let rope_scaling = if is_gemma4 || sliding_window.is_some() {
            None
        } else {
            config.rope_scaling.as_ref()
        };
        let rope_sched =
            compute_rope_schedule(head_dim, rope_theta, partial_rotary_factor, rope_scaling);
        let (ple_gate, ple_proj, post_ple_norm) =
            match (&blk.ple_gate, &blk.ple_proj, &blk.post_ple_norm) {
                (Some(pg), Some(pp), Some(pn)) => (
                    Some(req(pg, "per_layer_input_gate")?),
                    Some(req(pp, "per_layer_projection")?),
                    Some(pn.clone()),
                ),
                _ => (None, None, None),
            };
        Ok(GpuFullLayerSpec {
            head_dim,
            num_kv_heads,
            intermediate_size: inter_size,
            sliding_window,
            attn_scale: attn_scale.map(|s| s as f32),
            rope_inv_freq: rope_sched.inv_freq.iter().map(|&f| f as f32).collect(),
            rotary_pairs: Some(rope_sched.inv_freq.len()),
            rope_attention_factor: Some(rope_sched.attention_factor as f32),
            kv_shared_from,
            k_eq_v,
            v_norm_no_scale,
            input_norm: blk.input_norm.clone(),
            post_operator_norm: blk.post_operator_norm.clone(),
            q_proj: req(q_proj, "q_proj")?,
            q_bias: q_bias.clone(),
            q_norm: q_norm.clone(),
            k_proj: match k_proj {
                Some(kp) => Some(req(kp, "k_proj")?),
                None => None,
            },
            k_bias: k_bias.clone(),
            k_norm: k_norm.clone(),
            v_proj: match v_proj {
                Some(vp) => Some(req(vp, "v_proj")?),
                None => None,
            },
            v_bias: v_bias.clone(),
            o_proj: req(o_proj, "o_proj")?,
            post_attn_norm: blk.post_attn_norm.clone(),
            post_ffn_norm: blk.post_ffn_norm.clone(),
            gate_proj: req(gate_proj, "gate_proj")?,
            up_proj: req(up_proj, "up_proj")?,
            down_proj: req(down_proj, "down_proj")?,
            use_gelu_tanh,
            ple_gate,
            ple_proj,
            post_ple_norm,
            layer_scalar: blk.layer_scalar.map(|s| s as f32),
        })
    };

    let mut specs = Vec::with_capacity(layers.len());
    let mut first_ineligible: Option<String> = None;
    for (idx, blk) in layers.iter().enumerate() {
        match to_spec(idx, blk) {
            Ok(spec) => specs.push(spec),
            Err(reason) => {
                first_ineligible = Some(reason);
                break;
            }
        }
    }
    let gpu_layers = specs.len();
    if gpu_layers == 0 {
        return Err(first_ineligible
            .unwrap_or_else(|| "no layers eligible for single-submission GpuFull".to_owned()));
    }
    if gpu_layers < layers.len()
        && layers[gpu_layers..].iter().any(|blk| {
            matches!(
                blk.operator,
                LayerOperator::Attention { kv_shared_from: Some(src), .. } if src < gpu_layers
            )
        })
    {
        return Err(
            "KV-shared Gemma 4 split across producer/consumer boundary requires full GPU or WGPU Hybrid"
                .to_owned(),
        );
    }

    let rope_schedule = compute_rope_schedule(
        config.head_dim(),
        config.rope_theta,
        None,
        if is_gemma4 {
            None
        } else {
            config.rope_scaling.as_ref()
        },
    );
    let g4 = config.gemma4();
    let full_cfg = GpuFullConfig {
        vocab_size: config.vocab_size,
        hidden_size: config.hidden_size,
        intermediate_size: config.intermediate_size,
        num_layers: config.num_layers,
        num_heads: config.num_heads,
        num_kv_heads: config.num_kv_heads,
        head_dim: config.head_dim(),
        ple_dim: g4.map_or(0, |g| g.hidden_size_per_layer_input),
        final_logit_softcapping: g4.and_then(|g| g.final_logit_softcapping),
        rms_norm_eps: config.rms_norm_eps,
        rope_theta: config.rope_theta,
        rope_inv_freq: rope_schedule.inv_freq.iter().map(|&f| f as f32).collect(),
        rope_attention_factor: rope_schedule.attention_factor as f32,
        max_kv_len: config.max_seq_len,
    };

    if gpu_layers == layers.len()
        && let Some(lm_full) = lm_head.gpu.as_ref().and_then(GpuOperator::to_full_op)
    {
        let model = GpuFullModel::new_with_split(
            engine,
            full_cfg,
            specs,
            Some(final_norm.to_vec()),
            Some(lm_full),
        )
        .map(Arc::new)
        .map_err(|e| format!("GpuFull initialization failed: {e}"))?;
        return Ok((model, gpu_layers));
    }

    let model = GpuFullModel::new_with_split(engine, full_cfg, specs, None, None)
        .map(Arc::new)
        .map_err(|e| format!("GpuSplit initialization failed: {e}"))?;
    Ok((model, gpu_layers))
}

/// Why autoregressive generation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GenerationFinishReason {
    /// The configured model EOS token was sampled.
    EosToken,
    /// The requested output-token limit was reached (including a zero-token request).
    MaxTokens,
    /// The caller requested cancellation from the token callback.
    CallbackCancelled,
    /// Another output token could exceed the admitted model context length.
    ContextLimit,
}

/// Output and measured timing of autoregressive generation.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GenerationResult {
    pub prompt_tokens: Vec<usize>,
    pub generated_tokens: Vec<usize>,
    /// End-to-end wall time including prompt prefill and generation callbacks.
    pub elapsed_micros: u64,
    /// Emitted tokens per second over the entire generation call, including prefill.
    /// This is not a decode-only rate; prompt tokens are excluded from the numerator.
    pub tokens_per_second: f64,
    /// Time spent forwarding prompt tokens through the model, excluding tokenization.
    pub prefill_micros: u64,
    /// Wall time from generation start until the first token was sampled, when any token was emitted.
    pub time_to_first_token_micros: Option<u64>,
    /// Generation-stage wall time, including callbacks but excluding prompt prefill.
    pub decode_micros: u64,
    /// Generated tokens divided by generation-stage wall time; not a hardware-only kernel rate.
    pub decode_tokens_per_second: f64,
    pub finish_reason: GenerationFinishReason,
}

fn generation_rate(generated_tokens: usize, elapsed_micros: u64) -> f64 {
    if elapsed_micros == 0 {
        0.0
    } else {
        generated_tokens as f64 * 1_000_000.0 / elapsed_micros as f64
    }
}

/// Strictly runtime-only, reversible causal intervention applied during a traced forward pass.
/// Never mutates stored QMF weights.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LayerIntervention {
    /// Scale the residual stream output of `layer` by `scale`.
    ScaleResidual { layer: usize, scale: f64 },
    /// Zero out the self-attention residual contribution of `layer`.
    AblateAttention { layer: usize },
    /// Zero out the SwiGLU MLP residual contribution of `layer`.
    AblateMlp { layer: usize },
}

/// Output logits and per-layer post-block hidden states captured during one forward step.
#[derive(Debug, Clone)]
pub struct ForwardTrace {
    pub logits: Vec<f64>,
    pub layer_hidden: Vec<Vec<f64>>,
}

/// Quantitative comparison of a transformed model against a dense reference model on identical tokens.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InferenceComparison {
    pub sequence_len: usize,
    pub reference_perplexity: f64,
    pub transformed_perplexity: f64,
    pub perplexity_delta: f64,
    pub mean_kl_divergence: f64,
    pub max_kl_divergence: f64,
    pub mean_logit_rmse: f64,
    pub top1_token_agreement: f64,
}

type PreparedTokenInputs = (Vec<f64>, Option<Vec<Vec<f64>>>);

impl QCoreModel {
    /// Load an executable model directly from a validated QMF v1 archive (CPU backend).
    pub fn from_qmf(
        archive: &QmfArchiveV1,
        config: TransformerConfig,
    ) -> Result<Self, RuntimeError> {
        Self::from_qmf_with_backend(archive, config, QCoreBackend::Cpu)
    }

    /// Load an executable model from a validated QMF v1 archive with an explicit backend.
    pub fn from_qmf_with_backend(
        archive: &QmfArchiveV1,
        config: TransformerConfig,
        backend: QCoreBackend,
    ) -> Result<Self, RuntimeError> {
        Self::from_qmf_with_options(archive, config, backend, QCoreLoadOptions::default())
    }

    /// Load an executable model from a validated QMF v1 archive with explicit backend and load options.
    pub fn from_qmf_with_options(
        archive: &QmfArchiveV1,
        config: TransformerConfig,
        backend: QCoreBackend,
        options: QCoreLoadOptions,
    ) -> Result<Self, RuntimeError> {
        let host_floor = RuntimeHostFloor::from_environment()?;
        let artifact_text_only = archive
            .manifest()
            .extra_metadata
            .get("model_scope")
            .is_some_and(|s| s == "text_only");
        Self::build_model(
            config,
            backend,
            options,
            artifact_text_only,
            |name, cache| {
                host_floor.preflight(archive.manifest(), name)?;
                archive.load_operator_cached(name, cache)
            },
            |name| {
                host_floor.preflight(archive.manifest(), name)?;
                archive.load_vector_f64(name)
            },
            |name, expected| {
                host_floor.preflight(archive.manifest(), name)?;
                let entry = archive
                    .manifest()
                    .tensors
                    .iter()
                    .find(|tensor| tensor.name == name);
                bias::validate_qmf(entry, name, expected)?;
                let shape = entry.map(|tensor| tensor.shape.as_slice());
                bias::load(name, shape, expected, || Ok(archive.load_vector_f64(name)?))
            },
        )
    }

    /// Load an executable model lazily from a file-backed [`QmfFileReader`] (CPU backend).
    pub fn from_qmf_reader<R: std::io::Read + std::io::Seek>(
        reader: &mut QmfFileReader<R>,
        config: TransformerConfig,
    ) -> Result<Self, RuntimeError> {
        Self::from_qmf_reader_with_backend(reader, config, QCoreBackend::Cpu)
    }

    /// Load an executable model lazily from a file-backed [`QmfFileReader`] with an explicit
    /// execution backend (`Cpu` or `GpuHybrid` with persistent VRAM-resident compressed weights).
    pub fn from_qmf_reader_with_backend<R: std::io::Read + std::io::Seek>(
        reader: &mut QmfFileReader<R>,
        config: TransformerConfig,
        backend: QCoreBackend,
    ) -> Result<Self, RuntimeError> {
        Self::from_qmf_reader_with_options(reader, config, backend, QCoreLoadOptions::default())
    }

    /// Load an executable model lazily from a file-backed [`QmfFileReader`] with explicit load options.
    pub fn from_qmf_reader_with_options<R: std::io::Read + std::io::Seek>(
        reader: &mut QmfFileReader<R>,
        config: TransformerConfig,
        backend: QCoreBackend,
        options: QCoreLoadOptions,
    ) -> Result<Self, RuntimeError> {
        let host_floor = RuntimeHostFloor::from_environment()?;
        let artifact_text_only = reader
            .manifest()
            .extra_metadata
            .get("model_scope")
            .is_some_and(|s| s == "text_only");
        let cell = std::cell::RefCell::new(reader);
        Self::build_model(
            config,
            backend,
            options,
            artifact_text_only,
            |name, cache| {
                let mut reader = cell.borrow_mut();
                host_floor.preflight(reader.manifest(), name)?;
                reader.load_operator_cached(name, cache)
            },
            |name| {
                let mut reader = cell.borrow_mut();
                host_floor.preflight(reader.manifest(), name)?;
                reader.load_vector_f64(name)
            },
            |name, expected| {
                let mut r = cell.borrow_mut();
                host_floor.preflight(r.manifest(), name)?;
                bias::from_reader(&mut r, name, expected)
            },
        )
    }

    fn build_model<FOp, FVec, FBias>(
        mut config: TransformerConfig,
        backend: QCoreBackend,
        options: QCoreLoadOptions,
        artifact_text_only: bool,
        mut load_op: FOp,
        mut load_vec: FVec,
        mut load_bias: FBias,
    ) -> Result<Self, RuntimeError>
    where
        FOp: FnMut(&str, &mut QmfLatentCache) -> Result<QmfOperator, QmfError>,
        FVec: FnMut(&str) -> Result<Vec<f64>, QmfError>,
        FBias: FnMut(&str, usize) -> Result<Option<Vec<f64>>, RuntimeError>,
    {
        if let Some(ctx_override) = options.context_limit_override {
            config.max_seq_len = ctx_override.max(1);
        }
        config.validate()?;
        let mut latent_cache = QmfLatentCache::new();
        let weight_budget = GpuUploadContext::recommended_weight_budget(&config, options);
        let (mut gpu_ctx, gpu_init_err) = match backend {
            QCoreBackend::Cpu => (None, None),
            QCoreBackend::Auto | QCoreBackend::GpuHybrid | QCoreBackend::GpuFull => {
                match WgpuMatvecEngine::try_new() {
                    Ok(engine) => (
                        Some(GpuUploadContext::new_with_budget(
                            Arc::new(engine),
                            weight_budget,
                        )),
                        None,
                    ),
                    Err(err) => (
                        None,
                        Some(format!(
                            "hardware GPU unavailable ({err}); fell back to Rayon CPU"
                        )),
                    ),
                }
            }
        };
        let mut wrap_op = |op: QmfOperator, keep_cpu_rows: bool| -> RuntimeOperator {
            if let Some(ctx) = gpu_ctx.as_mut() {
                ctx.wrap(op, keep_cpu_rows)
            } else {
                RuntimeOperator::cpu_only(op)
            }
        };

        let lang_prefix = config.text_model_prefix();
        let embed_raw = load_op(
            &format!("{lang_prefix}.embed_tokens.weight"),
            &mut latent_cache,
        )?;
        if embed_raw.rows() != config.vocab_size || embed_raw.cols() != config.hidden_size {
            return Err(RuntimeError::InvalidConfig(format!(
                "embed_tokens shape {}x{} does not match vocab_size={} hidden_size={}",
                embed_raw.rows(),
                embed_raw.cols(),
                config.vocab_size,
                config.hidden_size
            )));
        }
        let embed_op = if config.tie_word_embeddings {
            Arc::new(wrap_op(embed_raw, true))
        } else {
            Arc::new(RuntimeOperator::cpu_only(embed_raw))
        };

        let hyb_cfg = config.hybrid.as_ref();
        let g4_cfg = config.gemma4();
        let is_gemma4 = config.family() == ArchitectureFamily::Gemma4;
        let is_liquid = matches!(
            config.family(),
            ArchitectureFamily::Lfm2 | ArchitectureFamily::Lfm2Moe | ArchitectureFamily::Lfm3
        );
        let is_lfm3 = config.family() == ArchitectureFamily::Lfm3;
        let kv_shared_sources = if let (Some(hyb), Some(g4)) = (hyb_cfg, g4_cfg) {
            gemma4::resolve_kv_sharing_sources(&hyb.layer_types, g4.num_kv_shared_layers)?
        } else {
            vec![None; config.num_layers]
        };
        let (embed_tokens_per_layer, per_layer_model_projection, per_layer_projection_norm) =
            if let Some(g4) = g4_cfg
                && g4.hidden_size_per_layer_input > 0
            {
                // PLE table is purely row-indexed on CPU (`decode_row`); keep it CPU-resident
                // rather than uploading >1 GiB of lookup weights into GPU VRAM.
                let epl = RuntimeOperator::cpu_only(load_op(
                    &format!("{lang_prefix}.embed_tokens_per_layer.weight"),
                    &mut latent_cache,
                )?);
                let mp = wrap_op(
                    load_op(
                        &format!("{lang_prefix}.per_layer_model_projection.weight"),
                        &mut latent_cache,
                    )?,
                    false,
                );
                let pn = load_vec(&format!("{lang_prefix}.per_layer_projection_norm.weight"))?;
                (Some(Arc::new(epl)), Some(Arc::new(mp)), Some(pn))
            } else {
                (None, None, None)
            };

        let mut layers = Vec::new();
        for l in 0..config.num_layers {
            let p = format!("{lang_prefix}.layers.{l}");
            let input_norm = if is_liquid {
                load_vec(&format!("{p}.operator_norm.weight"))?
            } else {
                load_vec(&format!("{p}.input_layernorm.weight"))?
            };
            let post_operator_norm = if is_gemma4 {
                Some(load_vec(&format!("{p}.post_attention_layernorm.weight"))?)
            } else if hyb_cfg.is_some_and(|h| h.use_sandwich_norm) {
                Some(load_vec(&format!("{p}.post_operator_norm.weight"))?)
            } else {
                None
            };

            let layer_kind = config.effective_layer_kind(l);
            let layer_head_dim = config.effective_head_dim(l);
            let layer_kv_heads = config.effective_num_kv_heads(l);
            let kv_shared_from = kv_shared_sources.get(l).copied().flatten();
            let operator = match layer_kind {
                LayerKind::Conv => {
                    let k = hyb_cfg.map_or(3, |h| h.conv_l_cache);
                    let has_conv_bias = hyb_cfg.is_some_and(|h| h.conv_bias);
                    let in_proj = wrap_op(
                        load_op(&format!("{p}.conv.in_proj.weight"), &mut latent_cache)?,
                        false,
                    );
                    let in_proj_bias = if has_conv_bias {
                        load_bias(&format!("{p}.conv.in_proj.bias"), 3 * config.hidden_size)?
                    } else {
                        None
                    };
                    let conv_kernel = load_vec(&format!("{p}.conv.conv.weight"))?;
                    if conv_kernel.len() != config.hidden_size * k {
                        return Err(RuntimeError::InvalidConfig(format!(
                            "{p}.conv.conv.weight len {} != hidden_size {} * conv_L_cache {k}",
                            conv_kernel.len(),
                            config.hidden_size
                        )));
                    }
                    let conv_bias = if has_conv_bias {
                        load_bias(&format!("{p}.conv.conv.bias"), config.hidden_size)?
                    } else {
                        None
                    };
                    let out_proj = wrap_op(
                        load_op(&format!("{p}.conv.out_proj.weight"), &mut latent_cache)?,
                        false,
                    );
                    let out_proj_bias = if has_conv_bias {
                        load_bias(&format!("{p}.conv.out_proj.bias"), config.hidden_size)?
                    } else {
                        None
                    };
                    LayerOperator::ShortConv {
                        in_proj,
                        in_proj_bias,
                        conv_kernel,
                        conv_l_cache: k,
                        conv_bias,
                        out_proj,
                        out_proj_bias,
                    }
                }
                LayerKind::FullAttention | LayerKind::SlidingAttention => {
                    let q_proj = wrap_op(
                        load_op(&format!("{p}.self_attn.q_proj.weight"), &mut latent_cache)?,
                        false,
                    );
                    let q_bias = load_bias(
                        &format!("{p}.self_attn.q_proj.bias"),
                        config.num_heads * layer_head_dim,
                    )?;
                    let q_norm = if matches!(
                        config.family(),
                        ArchitectureFamily::Lfm2 | ArchitectureFamily::Lfm2Moe
                    ) {
                        load_bias(&format!("{p}.self_attn.q_layernorm.weight"), layer_head_dim)?
                    } else {
                        load_bias(&format!("{p}.self_attn.q_norm.weight"), layer_head_dim)?
                    };
                    let k_eq_v = is_gemma4
                        && layer_kind == LayerKind::FullAttention
                        && g4_cfg.is_some_and(|g| g.attention_k_eq_v);
                    let (k_proj, k_bias, k_norm, v_proj, v_bias) = if kv_shared_from.is_some() {
                        (None, None, None, None, None)
                    } else {
                        let kp = wrap_op(
                            load_op(&format!("{p}.self_attn.k_proj.weight"), &mut latent_cache)?,
                            false,
                        );
                        let kb = load_bias(
                            &format!("{p}.self_attn.k_proj.bias"),
                            layer_kv_heads * layer_head_dim,
                        )?;
                        let kn = if matches!(
                            config.family(),
                            ArchitectureFamily::Lfm2 | ArchitectureFamily::Lfm2Moe
                        ) {
                            load_bias(&format!("{p}.self_attn.k_layernorm.weight"), layer_head_dim)?
                        } else {
                            load_bias(&format!("{p}.self_attn.k_norm.weight"), layer_head_dim)?
                        };
                        let (vp, vb) = if k_eq_v {
                            (None, None)
                        } else {
                            let v_op = wrap_op(
                                load_op(
                                    &format!("{p}.self_attn.v_proj.weight"),
                                    &mut latent_cache,
                                )?,
                                false,
                            );
                            let v_b = load_bias(
                                &format!("{p}.self_attn.v_proj.bias"),
                                layer_kv_heads * layer_head_dim,
                            )?;
                            (Some(Box::new(v_op)), v_b)
                        };
                        (Some(Box::new(kp)), kb, kn, vp, vb)
                    };
                    let o_name = if matches!(
                        config.family(),
                        ArchitectureFamily::Lfm2 | ArchitectureFamily::Lfm2Moe
                    ) {
                        format!("{p}.self_attn.out_proj.weight")
                    } else {
                        format!("{p}.self_attn.o_proj.weight")
                    };
                    let o_proj = wrap_op(load_op(&o_name, &mut latent_cache)?, false);
                    let gate_proj = if is_lfm3 {
                        Some(wrap_op(
                            load_op(
                                &format!("{p}.self_attn.gate_proj.weight"),
                                &mut latent_cache,
                            )?,
                            false,
                        ))
                    } else {
                        None
                    };
                    let (sliding_window, rope_theta, partial_rotary_factor) = match layer_kind {
                        LayerKind::SlidingAttention => (
                            hyb_cfg.and_then(|h| h.sliding_window),
                            hyb_cfg
                                .and_then(|h| h.sliding_attn_rope_theta)
                                .unwrap_or(config.rope_theta),
                            None,
                        ),
                        _ => (
                            None,
                            config.rope_theta,
                            hyb_cfg.and_then(|h| h.full_attn_partial_rotary_factor),
                        ),
                    };
                    LayerOperator::Attention {
                        head_dim: layer_head_dim,
                        num_kv_heads: layer_kv_heads,
                        q_proj,
                        q_bias,
                        q_norm,
                        k_proj,
                        k_bias,
                        k_norm,
                        v_proj,
                        v_bias,
                        v_norm_no_scale: is_gemma4,
                        k_eq_v,
                        o_proj: Box::new(o_proj),
                        gate_proj,
                        sliding_window,
                        rope_theta,
                        partial_rotary_factor,
                        attn_scale: is_gemma4.then_some(1.0),
                        kv_shared_from,
                    }
                }
            };

            let post_attn_norm = if is_liquid {
                load_vec(&format!("{p}.ffn_norm.weight"))?
            } else if is_gemma4 {
                load_vec(&format!("{p}.pre_feedforward_layernorm.weight"))?
            } else {
                load_vec(&format!("{p}.post_attention_layernorm.weight"))?
            };
            let post_ffn_norm = if is_gemma4 {
                Some(load_vec(&format!("{p}.post_feedforward_layernorm.weight"))?)
            } else if hyb_cfg.is_some_and(|h| h.use_sandwich_norm) {
                Some(load_vec(&format!("{p}.post_ffn_norm.weight"))?)
            } else {
                None
            };
            let ffn = if let (Some(hm), Some(g4)) = (hyb_cfg, g4_cfg)
                && g4.enable_moe_block
            {
                let dense_gate = Box::new(wrap_op(
                    load_op(&format!("{p}.mlp.gate_proj.weight"), &mut latent_cache)?,
                    false,
                ));
                let dense_up = Box::new(wrap_op(
                    load_op(&format!("{p}.mlp.up_proj.weight"), &mut latent_cache)?,
                    false,
                ));
                let dense_down = Box::new(wrap_op(
                    load_op(&format!("{p}.mlp.down_proj.weight"), &mut latent_cache)?,
                    false,
                ));
                let post_ffn_norm_1 =
                    load_vec(&format!("{p}.post_feedforward_layernorm_1.weight"))?;
                let pre_ffn_norm_2 = load_vec(&format!("{p}.pre_feedforward_layernorm_2.weight"))?;
                let post_ffn_norm_2 =
                    load_vec(&format!("{p}.post_feedforward_layernorm_2.weight"))?;
                let router_proj = Box::new(wrap_op(
                    load_op(&format!("{p}.router.proj.weight"), &mut latent_cache)?,
                    false,
                ));
                let router_scale = load_vec(&format!("{p}.router.scale"))?;
                let per_expert_scale = load_vec(&format!("{p}.router.per_expert_scale"))?;
                let gate_up_flat = load_vec(&format!("{p}.experts.gate_up_proj"))?;
                let down_flat = load_vec(&format!("{p}.experts.down_proj"))?;
                let experts = gemma4::build_experts_from_fused_3d(
                    &gate_up_flat,
                    &down_flat,
                    hm.num_experts,
                    config.hidden_size,
                    hm.moe_intermediate_size,
                )?;
                LayerFfn::Gemma4DensePlusMoe {
                    dense_gate,
                    dense_up,
                    dense_down,
                    post_ffn_norm_1,
                    pre_ffn_norm_2,
                    router_proj,
                    router_scale,
                    per_expert_scale,
                    experts,
                    post_ffn_norm_2,
                    top_k: hm.num_experts_per_tok,
                }
            } else if let Some(hm) = hyb_cfg
                && hm.family == ArchitectureFamily::Lfm2Moe
                && l >= hm.num_dense_layers
            {
                let gate = wrap_op(
                    load_op(&format!("{p}.feed_forward.gate.weight"), &mut latent_cache)?,
                    false,
                );
                let expert_bias = if hm.use_expert_bias {
                    load_bias(&format!("{p}.feed_forward.expert_bias"), hm.num_experts)?
                } else {
                    None
                };
                let mut experts = Vec::with_capacity(hm.num_experts);
                for e in 0..hm.num_experts {
                    experts.push(MoeExpertOps {
                        w1: load_op(
                            &format!("{p}.feed_forward.experts.{e}.w1.weight"),
                            &mut latent_cache,
                        )?,
                        w2: load_op(
                            &format!("{p}.feed_forward.experts.{e}.w2.weight"),
                            &mut latent_cache,
                        )?,
                        w3: load_op(
                            &format!("{p}.feed_forward.experts.{e}.w3.weight"),
                            &mut latent_cache,
                        )?,
                    });
                }
                LayerFfn::Moe {
                    gate,
                    expert_bias,
                    experts,
                    num_experts_per_tok: hm.num_experts_per_tok,
                    norm_topk_prob: hm.norm_topk_prob,
                    routed_scaling_factor: hm.routed_scaling_factor,
                }
            } else if is_liquid {
                LayerFfn::Dense {
                    gate_proj: wrap_op(
                        load_op(&format!("{p}.feed_forward.w1.weight"), &mut latent_cache)?,
                        false,
                    ),
                    up_proj: Box::new(wrap_op(
                        load_op(&format!("{p}.feed_forward.w3.weight"), &mut latent_cache)?,
                        false,
                    )),
                    down_proj: Box::new(wrap_op(
                        load_op(&format!("{p}.feed_forward.w2.weight"), &mut latent_cache)?,
                        false,
                    )),
                    use_gelu_tanh: false,
                }
            } else {
                LayerFfn::Dense {
                    gate_proj: wrap_op(
                        load_op(&format!("{p}.mlp.gate_proj.weight"), &mut latent_cache)?,
                        false,
                    ),
                    up_proj: Box::new(wrap_op(
                        load_op(&format!("{p}.mlp.up_proj.weight"), &mut latent_cache)?,
                        false,
                    )),
                    down_proj: Box::new(wrap_op(
                        load_op(&format!("{p}.mlp.down_proj.weight"), &mut latent_cache)?,
                        false,
                    )),
                    use_gelu_tanh: is_gemma4,
                }
            };
            let (ple_gate, ple_proj, post_ple_norm) =
                if g4_cfg.is_some_and(|g| g.hidden_size_per_layer_input > 0) {
                    let pg = wrap_op(
                        load_op(
                            &format!("{p}.per_layer_input_gate.weight"),
                            &mut latent_cache,
                        )?,
                        false,
                    );
                    let pp = wrap_op(
                        load_op(
                            &format!("{p}.per_layer_projection.weight"),
                            &mut latent_cache,
                        )?,
                        false,
                    );
                    let pn = load_vec(&format!("{p}.post_per_layer_input_norm.weight"))?;
                    (Some(pg), Some(pp), Some(pn))
                } else {
                    (None, None, None)
                };
            let layer_scalar = if is_gemma4 {
                load_bias(&format!("{p}.layer_scalar"), 1)?.and_then(|s| s.into_iter().next())
            } else {
                None
            };
            layers.push(TransformerBlock {
                input_norm,
                post_operator_norm,
                operator,
                post_attn_norm,
                post_ffn_norm,
                ffn,
                ple_gate,
                ple_proj,
                post_ple_norm,
                layer_scalar,
            });
        }

        let final_norm = if is_liquid {
            load_vec(&format!("{lang_prefix}.embedding_norm.weight"))?
        } else {
            load_vec(&format!("{lang_prefix}.norm.weight"))?
        };
        let lm_head = if config.tie_word_embeddings {
            Arc::clone(&embed_op)
        } else {
            Arc::new(wrap_op(
                load_op("lm_head.weight", &mut latent_cache)?,
                false,
            ))
        };
        let skip_vision = options.text_only || artifact_text_only;
        let vision_tower = if skip_vision {
            None
        } else if let Some(vcfg) = config.vision() {
            Some(VisionTower::load_from(
                vcfg,
                |name| Ok(load_op(name, &mut latent_cache)?),
                |name| Ok(load_vec(name)?),
                |name, expected| load_bias(name, expected),
            )?)
        } else {
            None
        };

        config.max_seq_len = config
            .resolve_context_limit(gpu_ctx.as_ref().map_or(0, |c| c.vram_weight_bytes), options);

        let wants_full = matches!(backend, QCoreBackend::Auto | QCoreBackend::GpuFull);
        let (gpu_full, gpu_layers, full_fallback_reason) = if wants_full {
            if let Some(ctx) = gpu_ctx.as_ref() {
                match try_build_gpu_full_or_split(
                    Arc::clone(&ctx.engine),
                    &config,
                    &layers,
                    &final_norm,
                    &lm_head,
                ) {
                    Ok((full, k)) => {
                        let reason = if k == config.num_layers && !full.has_lm_head() {
                            Some(
                                "WGPU Full-Resident unavailable for lm_head (CPU fallback); running WGPU Split-Resident"
                                    .to_owned(),
                            )
                        } else {
                            None
                        };
                        (Some(full), k, reason)
                    }
                    Err(reason) => (
                        None,
                        0,
                        Some(format!(
                            "WGPU Full-Resident unavailable ({reason}); running WGPU Hybrid"
                        )),
                    ),
                }
            } else {
                (None, 0, None)
            }
        } else {
            (None, 0, None)
        };

        let (gpu_engine, expert_budget_bytes) = if let Some(ctx) = gpu_ctx.as_ref() {
            (
                Some(Arc::clone(&ctx.engine)),
                ctx.vram_weight_budget_bytes
                    .saturating_sub(ctx.vram_weight_bytes) as usize,
            )
        } else {
            (None, 0usize)
        };
        let has_moe = layers.iter().any(|blk| {
            matches!(
                blk.ffn,
                LayerFfn::Moe { .. } | LayerFfn::Gemma4DensePlusMoe { .. }
            )
        });
        let expert_cache = if has_moe && gpu_engine.is_some() && expert_budget_bytes > 0 {
            Some(Arc::new(GpuExpertSlotCache::new(expert_budget_bytes)))
        } else {
            None
        };
        let sparse_telemetry = Arc::new(SparseMoeTelemetry::default());
        {
            let op_params = |op: &QmfOperator| (op.rows() * op.cols()) as u64;
            let mut total_p = embed_op.parameter_count() + final_norm.len() as u64;
            if let Some(epl) = &embed_tokens_per_layer {
                total_p += epl.parameter_count();
            }
            if let Some(mp) = &per_layer_model_projection {
                total_p += mp.parameter_count();
            }
            if !config.tie_word_embeddings {
                total_p += lm_head.parameter_count();
            }
            let mut active_p = total_p;
            for blk in &layers {
                let norm_p = (blk.input_norm.len()
                    + blk.post_attn_norm.len()
                    + blk.post_operator_norm.as_ref().map_or(0, Vec::len)
                    + blk.post_ffn_norm.as_ref().map_or(0, Vec::len)
                    + blk.post_ple_norm.as_ref().map_or(0, Vec::len))
                    as u64;
                let ple_p = blk.ple_gate.as_ref().map_or(0, |o| o.parameter_count())
                    + blk.ple_proj.as_ref().map_or(0, |o| o.parameter_count());
                let op_p = match &blk.operator {
                    LayerOperator::Attention {
                        q_proj,
                        k_proj,
                        v_proj,
                        o_proj,
                        gate_proj,
                        ..
                    } => {
                        q_proj.parameter_count()
                            + k_proj.as_ref().map_or(0, |k| k.parameter_count())
                            + v_proj.as_ref().map_or(0, |v| v.parameter_count())
                            + o_proj.parameter_count()
                            + gate_proj.as_ref().map_or(0, |g| g.parameter_count())
                    }
                    LayerOperator::ShortConv {
                        in_proj,
                        conv_kernel,
                        out_proj,
                        ..
                    } => {
                        in_proj.parameter_count()
                            + conv_kernel.len() as u64
                            + out_proj.parameter_count()
                    }
                };
                total_p += norm_p + ple_p + op_p;
                active_p += norm_p + ple_p + op_p;
                match &blk.ffn {
                    LayerFfn::Dense {
                        gate_proj,
                        up_proj,
                        down_proj,
                        ..
                    } => {
                        let ffn_p = gate_proj.parameter_count()
                            + up_proj.parameter_count()
                            + down_proj.parameter_count();
                        total_p += ffn_p;
                        active_p += ffn_p;
                    }
                    LayerFfn::Moe {
                        gate,
                        expert_bias,
                        experts,
                        num_experts_per_tok,
                        ..
                    } => {
                        let router_p = gate.parameter_count()
                            + expert_bias.as_ref().map_or(0, Vec::len) as u64;
                        let one_expert_p = experts.first().map_or(0, |ex| {
                            op_params(&ex.w1) + op_params(&ex.w2) + op_params(&ex.w3)
                        });
                        total_p += router_p + one_expert_p * experts.len() as u64;
                        active_p += router_p + one_expert_p * (*num_experts_per_tok as u64);
                    }
                    LayerFfn::Gemma4DensePlusMoe {
                        dense_gate,
                        dense_up,
                        dense_down,
                        router_proj,
                        experts,
                        top_k,
                        ..
                    } => {
                        let dense_p = dense_gate.parameter_count()
                            + dense_up.parameter_count()
                            + dense_down.parameter_count()
                            + router_proj.parameter_count();
                        let one_expert_p = experts.first().map_or(0, |ex| {
                            op_params(&ex.w1) + op_params(&ex.w2) + op_params(&ex.w3)
                        });
                        total_p += dense_p + one_expert_p * experts.len() as u64;
                        active_p += dense_p + one_expert_p * (*top_k as u64);
                    }
                }
            }
            sparse_telemetry.configure_model_params(
                total_p,
                active_p,
                expert_cache.as_ref().map_or(0, |c| c.budget_bytes() as u64),
            );
        }

        let backend_stats = match gpu_ctx {
            Some(ctx) => {
                let mode_tag = match (&gpu_full, gpu_layers) {
                    (Some(full), k) if k == config.num_layers && full.has_lm_head() => {
                        "WGPU Full-Resident".to_owned()
                    }
                    (Some(_), k) if k == config.num_layers => {
                        format!(
                            "WGPU Split-Resident ({k}/{} + CPU lm_head)",
                            config.num_layers
                        )
                    }
                    (Some(_), k) => format!("WGPU Split-Resident ({k}/{})", config.num_layers),
                    (None, _) => "WGPU Hybrid".to_owned(),
                };
                QCoreBackendStats {
                    backend: format!(
                        "{mode_tag} ({} / {})",
                        ctx.engine.adapter_name(),
                        ctx.engine.backend_name()
                    ),
                    gpu_adapter: Some(ctx.engine.adapter_name().to_owned()),
                    gpu_resident_operators: ctx.gpu_resident_operators,
                    cpu_fallback_operators: ctx.cpu_fallback_operators,
                    vram_weight_bytes: ctx.vram_weight_bytes
                        + gpu_full.as_ref().map_or(0, |f| f.vram_runtime_bytes()),
                    shared_latents_deduped_gpu: ctx.latent_gpu_cache.len(),
                    fallback_reason: full_fallback_reason,
                }
            }
            None => QCoreBackendStats {
                backend: "Rayon Multi-Threaded CPU".to_owned(),
                gpu_adapter: None,
                gpu_resident_operators: 0,
                cpu_fallback_operators: config.num_layers * 7 + 1,
                vram_weight_bytes: 0,
                shared_latents_deduped_gpu: 0,
                fallback_reason: gpu_init_err,
            },
        };

        Ok(Self {
            config,
            embed_tokens: embed_op,
            embed_tokens_per_layer,
            per_layer_model_projection,
            per_layer_projection_norm,
            layers,
            final_norm,
            lm_head,
            gpu_full,
            gpu_layers,
            shared_latents_deduped: latent_cache.len(),
            backend_stats,
            gpu_engine,
            expert_cache,
            sparse_telemetry,
            vision_tower,
        })
    }

    /// BF16 logical CPU matrix backing retained and released after successful uploads.
    pub fn host_weight_memory(&self) -> QCoreHostWeightMemory {
        let mut stats = QCoreHostWeightMemory::default();
        let mut add = |op: &RuntimeOperator| {
            let counter = if op.cpu.is_some() {
                &mut stats.bf16_cpu_payload_bytes_retained
            } else {
                &mut stats.bf16_cpu_payload_bytes_released_after_gpu_upload
            };
            *counter = counter.saturating_add(op.bf16_payload_bytes);
        };
        add(&self.embed_tokens);
        if let Some(op) = &self.embed_tokens_per_layer {
            add(op);
        }
        if let Some(op) = &self.per_layer_model_projection {
            add(op);
        }
        if !Arc::ptr_eq(&self.embed_tokens, &self.lm_head) {
            add(&self.lm_head);
        }
        for block in &self.layers {
            match &block.operator {
                LayerOperator::Attention {
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    gate_proj,
                    ..
                } => {
                    add(q_proj);
                    if let Some(op) = k_proj {
                        add(op);
                    }
                    if let Some(op) = v_proj {
                        add(op);
                    }
                    add(o_proj);
                    if let Some(op) = gate_proj {
                        add(op);
                    }
                }
                LayerOperator::ShortConv {
                    in_proj, out_proj, ..
                } => {
                    add(in_proj);
                    add(out_proj);
                }
            }
            if let Some(op) = &block.ple_gate {
                add(op);
            }
            if let Some(op) = &block.ple_proj {
                add(op);
            }
            match &block.ffn {
                LayerFfn::Dense {
                    gate_proj,
                    up_proj,
                    down_proj,
                    ..
                } => {
                    add(gate_proj);
                    add(up_proj);
                    add(down_proj);
                }
                LayerFfn::Moe { gate, .. } => add(gate),
                LayerFfn::Gemma4DensePlusMoe {
                    dense_gate,
                    dense_up,
                    dense_down,
                    router_proj,
                    ..
                } => {
                    add(dense_gate);
                    add(dense_up);
                    add(dense_down);
                    add(router_proj);
                }
            }
        }
        for block in &self.layers {
            let experts_opt = match &block.ffn {
                LayerFfn::Moe { experts, .. } | LayerFfn::Gemma4DensePlusMoe { experts, .. } => {
                    Some(experts)
                }
                LayerFfn::Dense { .. } => None,
            };
            if let Some(experts) = experts_opt {
                for expert in experts {
                    for op in [&expert.w1, &expert.w2, &expert.w3] {
                        stats.bf16_cpu_payload_bytes_retained = stats
                            .bf16_cpu_payload_bytes_retained
                            .saturating_add(bf16_payload_bytes(op));
                    }
                }
            }
        }
        stats
    }

    pub fn backend_stats(&self) -> &QCoreBackendStats {
        &self.backend_stats
    }

    pub fn sparse_telemetry(&self) -> SparseMoeTelemetrySnapshot {
        self.sparse_telemetry.snapshot()
    }

    pub fn reset_sparse_telemetry(&self) {
        self.sparse_telemetry.reset_counters();
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn eval_moe_layer(
        &self,
        layer_idx: usize,
        gate: &RuntimeOperator,
        expert_bias: Option<&[f64]>,
        experts: &[MoeExpertOps],
        num_experts_per_tok: usize,
        norm_topk_prob: bool,
        routed_scaling_factor: f64,
        mlp_in: &[f64],
        capture_activated: bool,
    ) -> Result<(Vec<f64>, Vec<(usize, Vec<f64>)>), RuntimeError> {
        let gate_logits = gate.matvec(mlp_in)?;
        let selected = compute_lfm2_moe_routing(
            &gate_logits,
            expert_bias,
            num_experts_per_tok,
            norm_topk_prob,
            routed_scaling_factor,
        )
        .map_err(RuntimeError::InvalidConfig)?;
        self.eval_moe_selected(
            layer_idx,
            &selected,
            experts,
            mlp_in,
            false,
            capture_activated,
        )
    }

    #[allow(clippy::type_complexity)]
    fn eval_moe_selected(
        &self,
        layer_idx: usize,
        selected: &[(usize, f64)],
        experts: &[MoeExpertOps],
        mlp_in: &[f64],
        use_gelu_tanh: bool,
        capture_activated: bool,
    ) -> Result<(Vec<f64>, Vec<(usize, Vec<f64>)>), RuntimeError> {
        self.sparse_telemetry
            .record_routing_step(selected.len(), experts.len());

        let mut acc = vec![0.0_f64; mlp_in.len()];
        let mut captured = if capture_activated {
            Vec::with_capacity(selected.len())
        } else {
            Vec::new()
        };

        for &(expert_idx, weight) in selected {
            let ex = experts.get(expert_idx).ok_or_else(|| {
                RuntimeError::InvalidConfig(format!(
                    "routed expert index {expert_idx} >= experts.len() {}",
                    experts.len()
                ))
            })?;

            let cached_gpu = if let Some(cache) = &self.expert_cache {
                if let Some(hit) = cache.get((layer_idx, expert_idx), &self.sparse_telemetry) {
                    Some(hit)
                } else if let Some(engine) = &self.gpu_engine {
                    let mut no_lc = None;
                    if let (Some((gw1, b1)), Some((gw2, b2)), Some((gw3, b3))) = (
                        upload_operator_stateless(engine, &ex.w1, &mut no_lc),
                        upload_operator_stateless(engine, &ex.w2, &mut no_lc),
                        upload_operator_stateless(engine, &ex.w3, &mut no_lc),
                    ) {
                        let entry = CachedGpuExpert {
                            w1: gw1,
                            w2: gw2,
                            w3: gw3,
                        };
                        let total_bytes = (b1 + b2 + b3) as usize;
                        cache.insert_uploaded(
                            (layer_idx, expert_idx),
                            entry.clone(),
                            total_bytes,
                            &self.sparse_telemetry,
                        );
                        Some(entry)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

            let (gate_v, up_v) = if let Some(gpu) = &cached_gpu {
                (gpu.w1.matvec(mlp_in)?, gpu.w3.matvec(mlp_in)?)
            } else {
                (ex.w1.matvec(mlp_in)?, ex.w3.matvec(mlp_in)?)
            };
            let activated: Vec<f64> = gate_v
                .iter()
                .zip(up_v)
                .map(|(&g, u)| {
                    if use_gelu_tanh {
                        gemma4::gelu_pytorch_tanh(g) * u
                    } else {
                        silu(g) * u
                    }
                })
                .collect();
            let expert_out = if let Some(gpu) = &cached_gpu {
                gpu.w2.matvec(&activated)?
            } else {
                ex.w2.matvec(&activated)?
            };
            if capture_activated {
                captured.push((expert_idx, activated));
            }
            for (dst, y) in acc.iter_mut().zip(expert_out) {
                *dst += weight * y;
            }
        }

        Ok((acc, captured))
    }

    pub fn shared_latents_deduped(&self) -> usize {
        self.shared_latents_deduped
    }

    pub fn config(&self) -> &TransformerConfig {
        &self.config
    }

    pub fn vision_tower(&self) -> Option<&VisionTower> {
        self.vision_tower.as_ref()
    }

    pub fn embed_token_row(&self, token_id: usize) -> Result<Vec<f64>, RuntimeError> {
        if token_id >= self.config.vocab_size {
            return Err(RuntimeError::TokenOutOfRange {
                token: token_id,
                vocab_size: self.config.vocab_size,
            });
        }
        self.embed_tokens.decode_row(token_id)
    }

    pub fn forward_embedding(
        &self,
        embedding: &[f64],
        position: usize,
        cache: &mut KvCache,
        compute_logits: bool,
    ) -> Result<Vec<f64>, RuntimeError> {
        if position >= self.config.max_seq_len {
            return Err(RuntimeError::ContextLengthExceeded {
                position,
                max_seq_len: self.config.max_seq_len,
            });
        }
        if matches!(
            self.config.family(),
            ArchitectureFamily::Lfm2Moe | ArchitectureFamily::Gemma4
        ) && self.config.is_moe()
        {
            self.sparse_telemetry.record_token_forward();
        }
        self.forward_tail_from_hidden(
            embedding.to_vec(),
            0,
            position,
            cache,
            None,
            None,
            None,
            compute_logits,
        )
    }

    fn is_stop_token(
        &self,
        token: usize,
        eos_token: Option<usize>,
        sampling: &SamplingParams,
    ) -> bool {
        eos_token == Some(token)
            || sampling.stop_token_ids.contains(&token)
            || self.config.eos_token_ids.contains(&token)
    }

    /// Generate up to `max_new_tokens` for a multimodal sequence where each `image_token_id`
    /// placeholder in `prompt_tokens` is replaced with its projected `VisionTower` embedding.
    pub fn generate_multimodal<F>(
        &self,
        prompt: (&[usize], &[&std::path::Path]),
        sampling: SamplingParams,
        max_new_tokens: usize,
        eos_token: Option<usize>,
        kv_mode: KvCacheMode,
        mut on_token: F,
    ) -> Result<GenerationResult, RuntimeError>
    where
        F: FnMut(usize) -> bool,
    {
        let (prompt_tokens, image_paths) = prompt;
        if prompt_tokens.is_empty() {
            return Err(RuntimeError::EmptyPrompt);
        }
        let vt = self.vision_tower.as_ref().ok_or_else(|| {
            RuntimeError::InvalidConfig(
                "model does not have an active vision tower (unimodal or loaded in text-only scope)"
                    .into(),
            )
        })?;
        let mut all_features = Vec::new();
        for path in image_paths {
            let pre = preprocess_image_file(path, &vt.config)?;
            all_features.extend(vt.encode_image(&pre)?);
        }
        let embeds = splice_image_embeddings(
            prompt_tokens,
            vt.config.image_token_id,
            &|tok| self.embed_token_row(tok),
            &all_features,
        )?;
        let start = Instant::now();
        let mut cache = KvCache::with_mode(self.config.num_layers, kv_mode);
        let mut logits = Vec::new();
        for (pos, emb) in embeds.iter().enumerate() {
            let need_logits = pos + 1 == embeds.len();
            logits = self.forward_embedding(emb, pos, &mut cache, need_logits)?;
        }
        let prefill_micros = start.elapsed().as_micros() as u64;
        let decode_start = Instant::now();
        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut recent_tokens = prompt_tokens.to_vec();
        let mut rng = DeterministicRng::new(sampling.seed);
        let mut time_to_first_token_micros = None;
        let mut finish_reason = GenerationFinishReason::MaxTokens;

        for step in 0..max_new_tokens {
            let next_token = sample_token_params(&logits, &sampling, &recent_tokens, &mut rng);
            generated.push(next_token);
            recent_tokens.push(next_token);
            time_to_first_token_micros.get_or_insert_with(|| start.elapsed().as_micros() as u64);
            if !on_token(next_token) {
                finish_reason = GenerationFinishReason::CallbackCancelled;
                break;
            }
            if self.is_stop_token(next_token, eos_token, &sampling) {
                finish_reason = GenerationFinishReason::EosToken;
                break;
            }
            let pos = embeds.len() + step;
            if step + 1 < max_new_tokens {
                if pos >= self.config.max_seq_len {
                    finish_reason = GenerationFinishReason::ContextLimit;
                    break;
                }
                logits = self.forward_token(next_token, pos, &mut cache)?;
            }
        }
        let elapsed_micros = start.elapsed().as_micros() as u64;
        let decode_micros = decode_start.elapsed().as_micros() as u64;
        let tps = generation_rate(generated.len(), elapsed_micros);
        let decode_tps = generation_rate(generated.len(), decode_micros);
        Ok(GenerationResult {
            prompt_tokens: prompt_tokens.to_vec(),
            generated_tokens: generated,
            elapsed_micros,
            tokens_per_second: tps,
            prefill_micros,
            time_to_first_token_micros,
            decode_micros,
            decode_tokens_per_second: decode_tps,
            finish_reason,
        })
    }

    pub fn gpu_layers(&self) -> usize {
        self.gpu_layers
    }

    fn prepare_token_embed_and_ple(
        &self,
        token_id: usize,
    ) -> Result<PreparedTokenInputs, RuntimeError> {
        let mut embed = self.embed_tokens.decode_row(token_id)?;
        if self.config.family() == ArchitectureFamily::Gemma4 {
            let emb_scale = (self.config.hidden_size as f64).sqrt();
            for v in &mut embed {
                *v *= emb_scale;
            }
        }
        let ple_inputs = if let (Some(epl), Some(mp), Some(pn), Some(g4)) = (
            &self.embed_tokens_per_layer,
            &self.per_layer_model_projection,
            &self.per_layer_projection_norm,
            self.config.gemma4(),
        ) {
            Some(gemma4::compute_token_ple_inputs(
                epl,
                mp,
                pn,
                token_id,
                &embed,
                &self.config,
                g4,
            )?)
        } else {
            None
        };
        Ok((embed, ple_inputs))
    }

    /// Execute one autoregressive forward step for `token_id` at `position`, updating `cache`.
    /// Uses single-submission Full GPU or Adaptive Split GPU+CPU execution whenever active.
    pub fn forward_token(
        &self,
        token_id: usize,
        position: usize,
        cache: &mut KvCache,
    ) -> Result<Vec<f64>, RuntimeError> {
        if matches!(
            self.config.family(),
            ArchitectureFamily::Lfm2Moe | ArchitectureFamily::Gemma4
        ) && self.config.is_moe()
        {
            self.sparse_telemetry.record_token_forward();
        }
        if let Some(full) = &self.gpu_full {
            if token_id >= self.config.vocab_size {
                return Err(RuntimeError::TokenOutOfRange {
                    token: token_id,
                    vocab_size: self.config.vocab_size,
                });
            }
            if position >= self.config.max_seq_len {
                return Err(RuntimeError::ContextLengthExceeded {
                    position,
                    max_seq_len: self.config.max_seq_len,
                });
            }
            let (embed, ple) = self.prepare_token_embed_and_ple(token_id)?;
            let gpu_kv_mode = match cache.mode {
                KvCacheMode::Fp64 => GpuKvMode::Fp32,
                KvCacheMode::Int8 => GpuKvMode::Int8,
            };
            if self.gpu_layers == self.config.num_layers && full.has_lm_head() {
                let gkv = cache.gpu_kv.get_or_insert_with(|| {
                    full.create_kv_cache_with_mode(self.config.max_seq_len, gpu_kv_mode)
                });
                return full
                    .forward_embedding_with_ple(&embed, ple.as_deref(), position, gkv)
                    .map_err(|e| RuntimeError::InvalidConfig(format!("GPU Full error: {e}")));
            }
            if self.gpu_layers > 0 {
                let hidden_f32 = {
                    let gkv = cache.gpu_kv.get_or_insert_with(|| {
                        full.create_kv_cache_with_mode(self.config.max_seq_len, gpu_kv_mode)
                    });
                    full.forward_prefix_hidden_with_ple_f32(&embed, ple.as_deref(), position, gkv)
                        .map_err(|e| RuntimeError::InvalidConfig(format!("GPU Split error: {e}")))?
                };
                let hidden: Vec<f64> = hidden_f32.into_iter().map(f64::from).collect();
                return self.forward_tail_from_hidden(
                    hidden,
                    self.gpu_layers,
                    position,
                    cache,
                    ple.as_deref(),
                    None,
                    None,
                    true,
                );
            }
        }
        Ok(self
            .forward_token_with_trace(token_id, position, cache, None)?
            .logits)
    }

    /// Collect per-linear-layer input activation RMS and `64×64` block-diagonal Hessian covariances
    /// (`H_b = (2/N) X_bᵀ X_b`) across calibration token sequences for activation-aware GPTQ/AWQ/ECHO.
    pub fn collect_calibration_profile(
        &self,
        model_id: &str,
        sequences: &[Vec<usize>],
    ) -> Result<ModelCalibrationProfile, RuntimeError> {
        let bs = DEFAULT_HESSIAN_BLOCK_SIZE;
        let h = self.config.hidden_size;
        let inter = self.config.intermediate_size;
        let is_liquid = self.config.is_liquid();
        let is_gemma4 = self.config.family() == ArchitectureFamily::Gemma4;
        let lang_prefix = self.config.text_model_prefix();
        let mut op_in_accs: Vec<LayerCalibrationAccumulator> = (0..self.layers.len())
            .map(|l| LayerCalibrationAccumulator::new(format!("layer.{l}.op_in"), h, bs))
            .collect();
        let mut o_in_accs: Vec<Option<LayerCalibrationAccumulator>> = self
            .layers
            .iter()
            .enumerate()
            .map(|(l, blk)| match &blk.operator {
                LayerOperator::Attention { o_proj, .. } => {
                    let name = if matches!(
                        self.config.family(),
                        ArchitectureFamily::Lfm2 | ArchitectureFamily::Lfm2Moe
                    ) {
                        format!("{lang_prefix}.layers.{l}.self_attn.out_proj.weight")
                    } else {
                        format!("{lang_prefix}.layers.{l}.self_attn.o_proj.weight")
                    };
                    Some(LayerCalibrationAccumulator::new(name, o_proj.cols, bs))
                }
                LayerOperator::ShortConv { .. } => Some(LayerCalibrationAccumulator::new(
                    format!("{lang_prefix}.layers.{l}.conv.out_proj.weight"),
                    h,
                    bs,
                )),
            })
            .collect();
        let mut mlp_in_accs: Vec<LayerCalibrationAccumulator> = (0..self.layers.len())
            .map(|l| LayerCalibrationAccumulator::new(format!("layer.{l}.mlp_in"), h, bs))
            .collect();
        let mut down_in_accs: Vec<LayerCalibrationAccumulator> = self
            .layers
            .iter()
            .enumerate()
            .map(|(l, blk)| {
                let (name, down_in_dim) = match &blk.ffn {
                    LayerFfn::Dense { down_proj, .. } => (
                        if is_liquid {
                            format!("{lang_prefix}.layers.{l}.feed_forward.w2.weight")
                        } else {
                            format!("{lang_prefix}.layers.{l}.mlp.down_proj.weight")
                        },
                        down_proj.cols,
                    ),
                    LayerFfn::Gemma4DensePlusMoe { dense_down, .. } => (
                        format!("{lang_prefix}.layers.{l}.mlp.down_proj.weight"),
                        dense_down.cols,
                    ),
                    LayerFfn::Moe { .. } => (
                        format!("{lang_prefix}.layers.{l}.mlp.down_proj.weight"),
                        inter,
                    ),
                };
                LayerCalibrationAccumulator::new(name, down_in_dim, bs)
            })
            .collect();
        let mut moe_down_accs: Vec<Vec<(LayerCalibrationAccumulator, usize)>> = self
            .layers
            .iter()
            .enumerate()
            .map(|(l, blk)| match &blk.ffn {
                LayerFfn::Moe { experts, .. } => {
                    let moe_inter = self
                        .config
                        .hybrid
                        .as_ref()
                        .map_or(inter, |hm| hm.moe_intermediate_size);
                    (0..experts.len())
                        .map(|e| {
                            (
                                LayerCalibrationAccumulator::new(
                                    format!(
                                        "{lang_prefix}.layers.{l}.feed_forward.experts.{e}.w2.weight"
                                    ),
                                    moe_inter,
                                    bs,
                                ),
                                0usize,
                            )
                        })
                        .collect()
                }
                LayerFfn::Dense { .. } | LayerFfn::Gemma4DensePlusMoe { .. } => Vec::new(),
            })
            .collect();
        let mut lm_head_acc = LayerCalibrationAccumulator::new("lm_head.weight", h, bs);

        let mut total_tokens = 0usize;

        for seq in sequences {
            let mut cache = KvCache::new(self.config.num_layers);
            for (pos, &tok) in seq.iter().enumerate() {
                if tok >= self.config.vocab_size || pos >= self.config.max_seq_len {
                    break;
                }
                total_tokens += 1;
                let mut hidden = self.embed_tokens.decode_row(tok)?;
                if is_gemma4 {
                    let emb_scale = (self.config.hidden_size as f64).sqrt();
                    for v in &mut hidden {
                        *v *= emb_scale;
                    }
                }
                let ple_inputs = if let (Some(epl), Some(mp), Some(pn), Some(g4)) = (
                    &self.embed_tokens_per_layer,
                    &self.per_layer_model_projection,
                    &self.per_layer_projection_norm,
                    self.config.gemma4(),
                ) {
                    Some(gemma4::compute_token_ple_inputs(
                        epl,
                        mp,
                        pn,
                        tok,
                        &hidden,
                        &self.config,
                        g4,
                    )?)
                } else {
                    None
                };
                for (layer_idx, block) in self.layers.iter().enumerate() {
                    let normed = rms_norm(&hidden, &block.input_norm, self.config.rms_norm_eps);
                    op_in_accs[layer_idx].observe(&normed);

                    let mut op_out = match &block.operator {
                        LayerOperator::ShortConv {
                            in_proj,
                            in_proj_bias,
                            conv_kernel,
                            conv_l_cache,
                            conv_bias,
                            out_proj,
                            out_proj_bias,
                        } => {
                            let y = short_conv_step(
                                in_proj,
                                in_proj_bias.as_deref(),
                                conv_kernel,
                                *conv_l_cache,
                                conv_bias.as_deref(),
                                &normed,
                                &mut cache.conv_states[layer_idx],
                            )?;
                            if let Some(acc) = o_in_accs[layer_idx].as_mut() {
                                acc.observe(&y);
                            }
                            let mut out = out_proj.matvec(&y)?;
                            if let Some(b) = out_proj_bias {
                                add_bias(&mut out, b);
                            }
                            out
                        }
                        LayerOperator::Attention {
                            q_proj,
                            q_bias,
                            q_norm,
                            k_proj,
                            k_bias,
                            k_norm,
                            v_proj,
                            v_bias,
                            o_proj,
                            gate_proj,
                            head_dim,
                            num_kv_heads,
                            v_norm_no_scale,
                            k_eq_v,
                            attn_scale,
                            kv_shared_from,
                            sliding_window,
                            rope_theta,
                            partial_rotary_factor,
                        } => {
                            let hd_dim = *head_dim;
                            let n_kv = *num_kv_heads;
                            let kv_groups = self.config.num_heads / n_kv;
                            let scale = attn_scale.unwrap_or_else(|| 1.0 / (hd_dim as f64).sqrt());
                            let q_out_dim = self.config.num_heads * hd_dim;

                            let mut q = q_proj.matvec(&normed)?;
                            if let Some(b) = q_bias {
                                add_bias(&mut q, b);
                            }
                            if let Some(qn) = q_norm {
                                apply_head_rmsnorm(
                                    &mut q,
                                    self.config.num_heads,
                                    hd_dim,
                                    qn,
                                    self.config.rms_norm_eps,
                                );
                            }
                            let rope_scaling =
                                if self.config.gemma4().is_some() || sliding_window.is_some() {
                                    None
                                } else {
                                    self.config.rope_scaling.as_ref()
                                };
                            let rope_schedule = compute_rope_schedule(
                                hd_dim,
                                *rope_theta,
                                *partial_rotary_factor,
                                rope_scaling,
                            );
                            for hd in 0..self.config.num_heads {
                                apply_rope_with_schedule(
                                    &mut q[hd * hd_dim..(hd + 1) * hd_dim],
                                    pos,
                                    &rope_schedule,
                                );
                            }

                            let kv_layer = kv_shared_from.unwrap_or(layer_idx);
                            if kv_shared_from.is_none() {
                                let kp = k_proj.as_ref().ok_or_else(|| {
                                    RuntimeError::InvalidConfig(format!(
                                        "missing k_proj on unshared attention layer {layer_idx}"
                                    ))
                                })?;
                                let mut k = kp.matvec(&normed)?;
                                if let Some(b) = k_bias {
                                    add_bias(&mut k, b);
                                }
                                let mut v = match v_proj {
                                    Some(vp) => vp.matvec(&normed)?,
                                    None if *k_eq_v => k.clone(),
                                    None => {
                                        return Err(RuntimeError::InvalidConfig(format!(
                                            "missing v_proj on attention layer {layer_idx}"
                                        )));
                                    }
                                };
                                if let Some(b) = v_bias {
                                    add_bias(&mut v, b);
                                }
                                if let Some(kn) = k_norm {
                                    apply_head_rmsnorm(
                                        &mut k,
                                        n_kv,
                                        hd_dim,
                                        kn,
                                        self.config.rms_norm_eps,
                                    );
                                }
                                if *v_norm_no_scale {
                                    gemma4::apply_head_rmsnorm_no_scale(
                                        &mut v,
                                        n_kv,
                                        hd_dim,
                                        self.config.rms_norm_eps,
                                    );
                                }
                                for kh in 0..n_kv {
                                    apply_rope_with_schedule(
                                        &mut k[kh * hd_dim..(kh + 1) * hd_dim],
                                        pos,
                                        &rope_schedule,
                                    );
                                }
                                cache.keys[layer_idx].push(k);
                                cache.values[layer_idx].push(v);
                            }

                            let seq_len = cache.keys[kv_layer].len();
                            let start = sliding_window.map_or(0, |w| seq_len.saturating_sub(w));
                            let mut attn_out = vec![0.0_f64; q_out_dim];
                            for hd in 0..self.config.num_heads {
                                let kv_h = hd / kv_groups;
                                let q_head = &q[hd * hd_dim..(hd + 1) * hd_dim];
                                let mut scores = Vec::with_capacity(seq_len - start);
                                for k_vec in &cache.keys[kv_layer][start..seq_len] {
                                    let k_head = &k_vec[kv_h * hd_dim..(kv_h + 1) * hd_dim];
                                    let dot: f64 =
                                        q_head.iter().zip(k_head).map(|(a, b)| a * b).sum();
                                    scores.push(dot * scale);
                                }
                                let probs = softmax(&scores);
                                let out_head = &mut attn_out[hd * hd_dim..(hd + 1) * hd_dim];
                                for (rel_t, &p) in probs.iter().enumerate() {
                                    let v_head = &cache.values[kv_layer][start + rel_t]
                                        [kv_h * hd_dim..(kv_h + 1) * hd_dim];
                                    for (o, &vv) in out_head.iter_mut().zip(v_head) {
                                        *o += p * vv;
                                    }
                                }
                            }
                            if let Some(gp) = gate_proj {
                                let gates = gp.matvec(&normed)?;
                                for (hd, &gl) in gates.iter().enumerate() {
                                    let g = sigmoid(gl);
                                    for v in &mut attn_out[hd * hd_dim..(hd + 1) * hd_dim] {
                                        *v *= g;
                                    }
                                }
                            }
                            if let Some(acc) = o_in_accs[layer_idx].as_mut() {
                                acc.observe(&attn_out);
                            }
                            o_proj.matvec(&attn_out)?
                        }
                    };
                    if let Some(post_op) = &block.post_operator_norm {
                        op_out = rms_norm(&op_out, post_op, self.config.rms_norm_eps);
                    }
                    for (hv, pv) in hidden.iter_mut().zip(op_out) {
                        *hv += pv;
                    }

                    let mlp_in = rms_norm(&hidden, &block.post_attn_norm, self.config.rms_norm_eps);
                    mlp_in_accs[layer_idx].observe(&mlp_in);
                    let mut mlp_out = match &block.ffn {
                        LayerFfn::Dense {
                            gate_proj,
                            up_proj,
                            down_proj,
                            use_gelu_tanh,
                        } => {
                            let gate = gate_proj.matvec(&mlp_in)?;
                            let up = up_proj.matvec(&mlp_in)?;
                            let activated: Vec<f64> = gate
                                .iter()
                                .zip(up)
                                .map(|(&g, u)| {
                                    let act = if *use_gelu_tanh {
                                        gemma4::gelu_pytorch_tanh(g)
                                    } else {
                                        silu(g)
                                    };
                                    act * u
                                })
                                .collect();
                            down_in_accs[layer_idx].observe(&activated);
                            down_proj.matvec(&activated)?
                        }
                        LayerFfn::Moe {
                            gate,
                            expert_bias,
                            experts,
                            num_experts_per_tok,
                            norm_topk_prob,
                            routed_scaling_factor,
                        } => {
                            let (out, captured) = self.eval_moe_layer(
                                layer_idx,
                                gate,
                                expert_bias.as_deref(),
                                experts,
                                *num_experts_per_tok,
                                *norm_topk_prob,
                                *routed_scaling_factor,
                                &mlp_in,
                                true,
                            )?;
                            for (e, act) in captured {
                                if let Some((acc, hits)) = moe_down_accs[layer_idx].get_mut(e) {
                                    acc.observe(&act);
                                    *hits += 1;
                                }
                            }
                            out
                        }
                        LayerFfn::Gemma4DensePlusMoe {
                            dense_gate,
                            dense_up,
                            dense_down,
                            post_ffn_norm_1,
                            pre_ffn_norm_2,
                            router_proj,
                            router_scale,
                            per_expert_scale,
                            experts,
                            post_ffn_norm_2,
                            top_k,
                        } => {
                            let d_gate = dense_gate.matvec(&mlp_in)?;
                            let d_up = dense_up.matvec(&mlp_in)?;
                            let d_act: Vec<f64> = d_gate
                                .iter()
                                .zip(d_up)
                                .map(|(&g, u)| gemma4::gelu_pytorch_tanh(g) * u)
                                .collect();
                            down_in_accs[layer_idx].observe(&d_act);
                            gemma4::eval_gemma4_dense_plus_moe(
                                layer_idx,
                                &hidden,
                                &block.post_attn_norm,
                                dense_gate,
                                dense_up,
                                dense_down,
                                post_ffn_norm_1,
                                pre_ffn_norm_2,
                                router_proj,
                                router_scale,
                                per_expert_scale,
                                experts,
                                post_ffn_norm_2,
                                *top_k,
                                self.config.rms_norm_eps,
                                &|routing, moe_in| {
                                    Ok(self
                                        .eval_moe_selected(
                                            layer_idx, routing, experts, moe_in, true, false,
                                        )?
                                        .0)
                                },
                            )?
                        }
                    };
                    if let Some(post_ffn) = &block.post_ffn_norm {
                        mlp_out = rms_norm(&mlp_out, post_ffn, self.config.rms_norm_eps);
                    }
                    for (hv, mv) in hidden.iter_mut().zip(mlp_out) {
                        *hv += mv;
                    }
                    if let (Some(ple_list), Some(pg), Some(pp), Some(pn)) = (
                        ple_inputs.as_deref(),
                        &block.ple_gate,
                        &block.ple_proj,
                        &block.post_ple_norm,
                    ) {
                        gemma4::apply_ple_gate_injection(
                            &mut hidden,
                            &ple_list[layer_idx],
                            pg,
                            pp,
                            pn,
                            self.config.rms_norm_eps,
                        )?;
                    }
                    if let Some(ls) = block.layer_scalar {
                        for h_val in &mut hidden {
                            *h_val *= ls;
                        }
                    }
                }
                let final_hidden = rms_norm(&hidden, &self.final_norm, self.config.rms_norm_eps);
                lm_head_acc.observe(&final_hidden);
            }
        }

        let mut layers_map = BTreeMap::new();
        for (l, ((a_acc, o_acc_opt), (m_acc, d_acc))) in op_in_accs
            .into_iter()
            .zip(o_in_accs)
            .zip(mlp_in_accs.into_iter().zip(down_in_accs))
            .enumerate()
        {
            let a_stats = a_acc.finalize();
            match &self.layers[l].operator {
                LayerOperator::Attention { k_proj, v_proj, .. } => {
                    let q_name = format!("{lang_prefix}.layers.{l}.self_attn.q_proj.weight");
                    let mut qs = a_stats.clone();
                    qs.tensor_name = q_name.clone();
                    layers_map.insert(q_name, qs);
                    if k_proj.is_some() {
                        let k_name = format!("{lang_prefix}.layers.{l}.self_attn.k_proj.weight");
                        let mut ks = a_stats.clone();
                        ks.tensor_name = k_name.clone();
                        layers_map.insert(k_name, ks);
                    }
                    if v_proj.is_some() {
                        let v_name = format!("{lang_prefix}.layers.{l}.self_attn.v_proj.weight");
                        let mut vs = a_stats.clone();
                        vs.tensor_name = v_name.clone();
                        layers_map.insert(v_name, vs);
                    }
                    if is_liquid && matches!(self.config.family(), ArchitectureFamily::Lfm3) {
                        let name = format!("{lang_prefix}.layers.{l}.self_attn.gate_proj.weight");
                        let mut s = a_stats.clone();
                        s.tensor_name = name.clone();
                        layers_map.insert(name, s);
                    }
                }
                LayerOperator::ShortConv { .. } => {
                    let name = format!("{lang_prefix}.layers.{l}.conv.in_proj.weight");
                    let mut s = a_stats;
                    s.tensor_name = name.clone();
                    layers_map.insert(name, s);
                }
            }
            if let Some(o_acc) = o_acc_opt {
                let o_stats = o_acc.finalize();
                layers_map.insert(o_stats.tensor_name.clone(), o_stats);
            }

            let m_stats = m_acc.finalize();
            match &self.layers[l].ffn {
                LayerFfn::Dense { .. } => {
                    let ffn_projs = if is_liquid {
                        ["feed_forward.w1", "feed_forward.w3"]
                    } else {
                        ["mlp.gate_proj", "mlp.up_proj"]
                    };
                    for proj in ffn_projs {
                        let name = format!("{lang_prefix}.layers.{l}.{proj}.weight");
                        let mut s = m_stats.clone();
                        s.tensor_name = name.clone();
                        layers_map.insert(name, s);
                    }
                    let d_stats = d_acc.finalize();
                    layers_map.insert(d_stats.tensor_name.clone(), d_stats);
                }
                LayerFfn::Gemma4DensePlusMoe { .. } => {
                    for proj in ["mlp.gate_proj", "mlp.up_proj"] {
                        let name = format!("{lang_prefix}.layers.{l}.{proj}.weight");
                        let mut s = m_stats.clone();
                        s.tensor_name = name.clone();
                        layers_map.insert(name, s);
                    }
                    let d_stats = d_acc.finalize();
                    layers_map.insert(d_stats.tensor_name.clone(), d_stats);
                }
                LayerFfn::Moe { experts, .. } => {
                    let g_name = format!("{lang_prefix}.layers.{l}.feed_forward.gate.weight");
                    let mut gs = m_stats.clone();
                    gs.tensor_name = g_name.clone();
                    layers_map.insert(g_name, gs);
                    for e in 0..experts.len() {
                        for proj in ["w1", "w3"] {
                            let name = format!(
                                "{lang_prefix}.layers.{l}.feed_forward.experts.{e}.{proj}.weight"
                            );
                            let mut s = m_stats.clone();
                            s.tensor_name = name.clone();
                            layers_map.insert(name, s);
                        }
                    }
                    for (acc, hits) in moe_down_accs
                        .get_mut(l)
                        .into_iter()
                        .flat_map(|v| v.drain(..))
                    {
                        if hits > 0 {
                            let ds = acc.finalize();
                            layers_map.insert(ds.tensor_name.clone(), ds);
                        }
                    }
                }
            }
        }
        let lm_stats = lm_head_acc.finalize();
        if self.config.tie_word_embeddings {
            let tied_emb = format!("{lang_prefix}.embed_tokens.weight");
            let mut emb_s = lm_stats.clone();
            emb_s.tensor_name = tied_emb.clone();
            layers_map.insert(tied_emb, emb_s);
        }
        layers_map.insert("lm_head.weight".to_owned(), lm_stats);

        Ok(ModelCalibrationProfile {
            model_id: model_id.to_owned(),
            calibration_tokens: total_tokens,
            block_size: bs,
            layers: layers_map,
        })
    }

    /// Execute one autoregressive forward step while capturing post-block hidden states
    /// for every transformer layer and optionally applying a reversible [`LayerIntervention`].
    pub fn forward_token_with_trace(
        &self,
        token_id: usize,
        position: usize,
        cache: &mut KvCache,
        intervention: Option<LayerIntervention>,
    ) -> Result<ForwardTrace, RuntimeError> {
        if token_id >= self.config.vocab_size {
            return Err(RuntimeError::TokenOutOfRange {
                token: token_id,
                vocab_size: self.config.vocab_size,
            });
        }
        if position >= self.config.max_seq_len {
            return Err(RuntimeError::ContextLengthExceeded {
                position,
                max_seq_len: self.config.max_seq_len,
            });
        }

        let mut hidden = self.embed_tokens.decode_row(token_id)?;
        if self.config.family() == ArchitectureFamily::Gemma4 {
            let emb_scale = (self.config.hidden_size as f64).sqrt();
            for v in &mut hidden {
                *v *= emb_scale;
            }
        }
        let ple_inputs = if let (Some(epl), Some(mp), Some(pn), Some(g4)) = (
            &self.embed_tokens_per_layer,
            &self.per_layer_model_projection,
            &self.per_layer_projection_norm,
            self.config.gemma4(),
        ) {
            Some(gemma4::compute_token_ple_inputs(
                epl,
                mp,
                pn,
                token_id,
                &hidden,
                &self.config,
                g4,
            )?)
        } else {
            None
        };
        let mut layer_hidden = Vec::with_capacity(self.layers.len());
        let logits = self.forward_tail_from_hidden(
            hidden,
            0,
            position,
            cache,
            ple_inputs.as_deref(),
            Some(&mut layer_hidden),
            intervention,
            true,
        )?;
        Ok(ForwardTrace {
            logits,
            layer_hidden,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_tail_from_hidden(
        &self,
        mut hidden: Vec<f64>,
        start_layer: usize,
        position: usize,
        cache: &mut KvCache,
        ple_inputs: Option<&[Vec<f64>]>,
        mut layer_hidden: Option<&mut Vec<Vec<f64>>>,
        intervention: Option<LayerIntervention>,
        compute_logits: bool,
    ) -> Result<Vec<f64>, RuntimeError> {
        for (layer_idx, block) in self.layers.iter().enumerate().skip(start_layer) {
            let normed = rms_norm(&hidden, &block.input_norm, self.config.rms_norm_eps);

            let ablate_attn = matches!(
                intervention,
                Some(LayerIntervention::AblateAttention { layer }) if layer == layer_idx
            );
            if !ablate_attn {
                let mut op_out = match &block.operator {
                    LayerOperator::ShortConv {
                        in_proj,
                        in_proj_bias,
                        conv_kernel,
                        conv_l_cache,
                        conv_bias,
                        out_proj,
                        out_proj_bias,
                    } => {
                        let y = short_conv_step(
                            in_proj,
                            in_proj_bias.as_deref(),
                            conv_kernel,
                            *conv_l_cache,
                            conv_bias.as_deref(),
                            &normed,
                            &mut cache.conv_states[layer_idx],
                        )?;
                        let mut out = out_proj.matvec(&y)?;
                        if let Some(b) = out_proj_bias {
                            add_bias(&mut out, b);
                        }
                        out
                    }
                    LayerOperator::Attention {
                        q_proj,
                        q_bias,
                        q_norm,
                        k_proj,
                        k_bias,
                        k_norm,
                        v_proj,
                        v_bias,
                        o_proj,
                        gate_proj,
                        head_dim,
                        num_kv_heads,
                        v_norm_no_scale,
                        k_eq_v,
                        attn_scale,
                        kv_shared_from,
                        sliding_window,
                        rope_theta,
                        partial_rotary_factor,
                    } => {
                        let hd_dim = *head_dim;
                        let n_kv = *num_kv_heads;
                        let kv_groups = self.config.num_heads / n_kv;
                        let scale = attn_scale.unwrap_or_else(|| 1.0 / (hd_dim as f64).sqrt());
                        let q_out_dim = self.config.num_heads * hd_dim;

                        let mut q = q_proj.matvec(&normed)?;
                        if let Some(b) = q_bias {
                            add_bias(&mut q, b);
                        }
                        if let Some(qn) = q_norm {
                            apply_head_rmsnorm(
                                &mut q,
                                self.config.num_heads,
                                hd_dim,
                                qn,
                                self.config.rms_norm_eps,
                            );
                        }
                        let rope_scaling =
                            if self.config.gemma4().is_some() || sliding_window.is_some() {
                                None
                            } else {
                                self.config.rope_scaling.as_ref()
                            };
                        let rope_schedule = compute_rope_schedule(
                            hd_dim,
                            *rope_theta,
                            *partial_rotary_factor,
                            rope_scaling,
                        );
                        for h in 0..self.config.num_heads {
                            apply_rope_with_schedule(
                                &mut q[h * hd_dim..(h + 1) * hd_dim],
                                position,
                                &rope_schedule,
                            );
                        }

                        let kv_layer = kv_shared_from.unwrap_or(layer_idx);
                        let mut k_v_new = if kv_shared_from.is_none() {
                            let kp = k_proj.as_ref().ok_or_else(|| {
                                RuntimeError::InvalidConfig(format!(
                                    "missing k_proj on unshared attention layer {layer_idx}"
                                ))
                            })?;
                            let mut k = kp.matvec(&normed)?;
                            if let Some(b) = k_bias {
                                add_bias(&mut k, b);
                            }
                            let mut v = match v_proj {
                                Some(vp) => vp.matvec(&normed)?,
                                None if *k_eq_v => k.clone(),
                                None => {
                                    return Err(RuntimeError::InvalidConfig(format!(
                                        "missing v_proj on attention layer {layer_idx}"
                                    )));
                                }
                            };
                            if let Some(b) = v_bias {
                                add_bias(&mut v, b);
                            }
                            if let Some(kn) = k_norm {
                                apply_head_rmsnorm(
                                    &mut k,
                                    n_kv,
                                    hd_dim,
                                    kn,
                                    self.config.rms_norm_eps,
                                );
                            }
                            if *v_norm_no_scale {
                                gemma4::apply_head_rmsnorm_no_scale(
                                    &mut v,
                                    n_kv,
                                    hd_dim,
                                    self.config.rms_norm_eps,
                                );
                            }
                            for kh in 0..n_kv {
                                apply_rope_with_schedule(
                                    &mut k[kh * hd_dim..(kh + 1) * hd_dim],
                                    position,
                                    &rope_schedule,
                                );
                            }
                            Some((k, v))
                        } else {
                            None
                        };

                        let mut attn_out = vec![0.0_f64; q_out_dim];
                        match cache.mode {
                            KvCacheMode::Fp64 => {
                                if let Some((k, v)) = k_v_new.take() {
                                    cache.keys[layer_idx].push(k);
                                    cache.values[layer_idx].push(v);
                                }
                                let seq_len = cache.keys[kv_layer].len();
                                let start = sliding_window.map_or(0, |w| seq_len.saturating_sub(w));
                                for h in 0..self.config.num_heads {
                                    let kv_h = h / kv_groups;
                                    let q_head = &q[h * hd_dim..(h + 1) * hd_dim];
                                    let mut scores = Vec::with_capacity(seq_len - start);
                                    for k_vec in &cache.keys[kv_layer][start..seq_len] {
                                        let k_head = &k_vec[kv_h * hd_dim..(kv_h + 1) * hd_dim];
                                        let dot: f64 =
                                            q_head.iter().zip(k_head).map(|(a, b)| a * b).sum();
                                        scores.push(dot * scale);
                                    }
                                    let probs = softmax(&scores);
                                    let out_head = &mut attn_out[h * hd_dim..(h + 1) * hd_dim];
                                    for (rel_t, &p) in probs.iter().enumerate() {
                                        let v_head = &cache.values[kv_layer][start + rel_t]
                                            [kv_h * hd_dim..(kv_h + 1) * hd_dim];
                                        for (o, &vv) in out_head.iter_mut().zip(v_head) {
                                            *o += p * vv;
                                        }
                                    }
                                }
                            }
                            KvCacheMode::Int8 => {
                                if let Some((k, v)) = k_v_new.take() {
                                    cache.keys_i8[layer_idx].push(Int8KvEntry::encode(&k));
                                    cache.values_i8[layer_idx].push(Int8KvEntry::encode(&v));
                                }
                                let seq_len = cache.keys_i8[kv_layer].len();
                                let start = sliding_window.map_or(0, |w| seq_len.saturating_sub(w));
                                for h in 0..self.config.num_heads {
                                    let kv_h = h / kv_groups;
                                    let q_head = &q[h * hd_dim..(h + 1) * hd_dim];
                                    let mut scores = Vec::with_capacity(seq_len - start);
                                    for k_entry in &cache.keys_i8[kv_layer][start..seq_len] {
                                        let ks = k_entry.scale();
                                        let k_codes =
                                            &k_entry.codes[kv_h * hd_dim..(kv_h + 1) * hd_dim];
                                        let dot: f64 = q_head
                                            .iter()
                                            .zip(k_codes)
                                            .map(|(&qv, &kc)| qv * f64::from(kc) * ks)
                                            .sum();
                                        scores.push(dot * scale);
                                    }
                                    let probs = softmax(&scores);
                                    let out_head = &mut attn_out[h * hd_dim..(h + 1) * hd_dim];
                                    for (rel_t, &p) in probs.iter().enumerate() {
                                        let v_entry = &cache.values_i8[kv_layer][start + rel_t];
                                        let vs = v_entry.scale();
                                        let v_codes =
                                            &v_entry.codes[kv_h * hd_dim..(kv_h + 1) * hd_dim];
                                        for (o, &vc) in out_head.iter_mut().zip(v_codes) {
                                            *o += p * (f64::from(vc) * vs);
                                        }
                                    }
                                }
                            }
                        }

                        if let Some(gp) = gate_proj {
                            let gates = gp.matvec(&normed)?;
                            for (h, &gl) in gates.iter().enumerate() {
                                let g = sigmoid(gl);
                                for v in &mut attn_out[h * hd_dim..(h + 1) * hd_dim] {
                                    *v *= g;
                                }
                            }
                        }
                        o_proj.matvec(&attn_out)?
                    }
                };
                if let Some(post_op) = &block.post_operator_norm {
                    op_out = rms_norm(&op_out, post_op, self.config.rms_norm_eps);
                }
                for (h_val, p_val) in hidden.iter_mut().zip(op_out) {
                    *h_val += p_val;
                }
            }

            let ablate_mlp = matches!(
                intervention,
                Some(LayerIntervention::AblateMlp { layer }) if layer == layer_idx
            );
            if !ablate_mlp {
                let mlp_in = rms_norm(&hidden, &block.post_attn_norm, self.config.rms_norm_eps);
                let mut mlp_out = match &block.ffn {
                    LayerFfn::Dense {
                        gate_proj,
                        up_proj,
                        down_proj,
                        use_gelu_tanh,
                    } => {
                        let gate = gate_proj.matvec(&mlp_in)?;
                        let up = up_proj.matvec(&mlp_in)?;
                        let activated: Vec<f64> = gate
                            .iter()
                            .zip(up)
                            .map(|(&g, u)| {
                                let act = if *use_gelu_tanh {
                                    gemma4::gelu_pytorch_tanh(g)
                                } else {
                                    silu(g)
                                };
                                act * u
                            })
                            .collect();
                        down_proj.matvec(&activated)?
                    }
                    LayerFfn::Moe {
                        gate,
                        expert_bias,
                        experts,
                        num_experts_per_tok,
                        norm_topk_prob,
                        routed_scaling_factor,
                    } => {
                        self.eval_moe_layer(
                            layer_idx,
                            gate,
                            expert_bias.as_deref(),
                            experts,
                            *num_experts_per_tok,
                            *norm_topk_prob,
                            *routed_scaling_factor,
                            &mlp_in,
                            false,
                        )?
                        .0
                    }
                    LayerFfn::Gemma4DensePlusMoe {
                        dense_gate,
                        dense_up,
                        dense_down,
                        post_ffn_norm_1,
                        pre_ffn_norm_2,
                        router_proj,
                        router_scale,
                        per_expert_scale,
                        experts,
                        post_ffn_norm_2,
                        top_k,
                    } => gemma4::eval_gemma4_dense_plus_moe(
                        layer_idx,
                        &hidden,
                        &block.post_attn_norm,
                        dense_gate,
                        dense_up,
                        dense_down,
                        post_ffn_norm_1,
                        pre_ffn_norm_2,
                        router_proj,
                        router_scale,
                        per_expert_scale,
                        experts,
                        post_ffn_norm_2,
                        *top_k,
                        self.config.rms_norm_eps,
                        &|routing, moe_in| {
                            Ok(self
                                .eval_moe_selected(
                                    layer_idx, routing, experts, moe_in, true, false,
                                )?
                                .0)
                        },
                    )?,
                };
                if let Some(post_ffn) = &block.post_ffn_norm {
                    mlp_out = rms_norm(&mlp_out, post_ffn, self.config.rms_norm_eps);
                }
                for (h_val, m_val) in hidden.iter_mut().zip(mlp_out) {
                    *h_val += m_val;
                }
            }

            if let (Some(ple_list), Some(pg), Some(pp), Some(pn)) = (
                ple_inputs,
                &block.ple_gate,
                &block.ple_proj,
                &block.post_ple_norm,
            ) {
                gemma4::apply_ple_gate_injection(
                    &mut hidden,
                    &ple_list[layer_idx],
                    pg,
                    pp,
                    pn,
                    self.config.rms_norm_eps,
                )?;
            }
            if let Some(ls) = block.layer_scalar {
                for h_val in &mut hidden {
                    *h_val *= ls;
                }
            }

            if let Some(LayerIntervention::ScaleResidual { layer, scale: s }) = intervention
                && layer == layer_idx
            {
                for h_val in &mut hidden {
                    *h_val *= s;
                }
            }

            if let Some(hist) = layer_hidden.as_deref_mut() {
                hist.push(hidden.clone());
            }
        }

        if compute_logits {
            let final_hidden = rms_norm(&hidden, &self.final_norm, self.config.rms_norm_eps);
            let mut logits = self.lm_head.matvec(&final_hidden)?;
            if let Some(g4) = self.config.gemma4()
                && let Some(cap) = g4.final_logit_softcapping
            {
                gemma4::apply_logit_softcapping(&mut logits, cap);
            }
            Ok(logits)
        } else {
            Ok(Vec::new())
        }
    }

    /// Generate `max_new_tokens` autoregressively using greedy (`temperature <= 0.0`) or sampled decoding.
    pub fn generate(
        &self,
        prompt_tokens: &[usize],
        max_new_tokens: usize,
        temperature: f64,
        seed: u64,
    ) -> Result<GenerationResult, RuntimeError> {
        self.generate_with_callback(
            prompt_tokens,
            max_new_tokens,
            temperature,
            None,
            seed,
            |_| true,
        )
    }

    /// Generate up to `max_new_tokens` with an explicit [`KvCacheMode`] (`Fp64`/`Fp32` or `Int8` GPU/CPU KV).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_kv_mode<F>(
        &self,
        prompt_tokens: &[usize],
        max_new_tokens: usize,
        temperature: f64,
        eos_token: Option<usize>,
        kv_mode: KvCacheMode,
        seed: u64,
        on_token: F,
    ) -> Result<GenerationResult, RuntimeError>
    where
        F: FnMut(usize) -> bool,
    {
        let mut session = SessionKvCache::new(self.config.num_layers, kv_mode);
        let sampling = SamplingParams {
            temperature,
            seed,
            ..SamplingParams::default()
        };
        self.generate_with_session(
            prompt_tokens,
            max_new_tokens,
            sampling,
            eos_token,
            &mut session,
            || false,
            on_token,
        )
    }

    /// Generate up to `max_new_tokens` with persistent [`SessionKvCache`] prefix reuse,
    /// full [`SamplingParams`] (`temperature`, `top_p`, `top_k`, `repeat_penalty`),
    /// chunked zero-`lm_head` GPU prefill, and cooperative cancellation during both prefill and decode.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_session<C, F>(
        &self,
        prompt_tokens: &[usize],
        max_new_tokens: usize,
        sampling: SamplingParams,
        eos_token: Option<usize>,
        session: &mut SessionKvCache,
        mut is_cancelled: C,
        mut on_token: F,
    ) -> Result<GenerationResult, RuntimeError>
    where
        C: FnMut() -> bool,
        F: FnMut(usize) -> bool,
    {
        if prompt_tokens.is_empty() {
            return Err(RuntimeError::EmptyPrompt);
        }
        for (pos, &tok) in prompt_tokens.iter().enumerate() {
            if tok >= self.config.vocab_size {
                return Err(RuntimeError::TokenOutOfRange {
                    token: tok,
                    vocab_size: self.config.vocab_size,
                });
            }
            if pos >= self.config.max_seq_len {
                return Err(RuntimeError::ContextLengthExceeded {
                    position: pos,
                    max_seq_len: self.config.max_seq_len,
                });
            }
        }
        let start = Instant::now();
        let mut reuse_len = session.reusable_prefix_len(prompt_tokens);
        // Recurrent conv states reflect only the end of `session.tokens`; partial rewind is unsafe.
        if self.config.has_conv_layers() && reuse_len < session.tokens.len() {
            reuse_len = 0;
        }
        session.cache.truncate(reuse_len);
        session.tokens.truncate(reuse_len);

        let mut rng = DeterministicRng::new(sampling.seed);
        let mut recent_tokens: Vec<usize> = prompt_tokens.to_vec();

        // Fast GPU paths: Full-Resident (all layers + lm_head) or Split-Resident (prefix layers on GPU, tail layers + lm_head on CPU).
        if let Some(full) = &self.gpu_full {
            let gpu_kv_mode = match session.cache.mode {
                KvCacheMode::Fp64 => GpuKvMode::Fp32,
                KvCacheMode::Int8 => GpuKvMode::Int8,
            };

            if self.gpu_layers == self.config.num_layers && full.has_lm_head() {
                let gkv = session.cache.gpu_kv.get_or_insert_with(|| {
                    full.create_kv_cache_with_mode(self.config.max_seq_len, gpu_kv_mode)
                });
                gkv.truncate(reuse_len);

                let mut logits_f32: Option<Vec<f32>> = None;
                let mut cursor = reuse_len;
                while cursor < prompt_tokens.len() {
                    if is_cancelled() {
                        let elapsed_micros = start.elapsed().as_micros() as u64;
                        return Ok(GenerationResult {
                            prompt_tokens: prompt_tokens.to_vec(),
                            generated_tokens: Vec::new(),
                            elapsed_micros,
                            tokens_per_second: 0.0,
                            prefill_micros: elapsed_micros,
                            time_to_first_token_micros: None,
                            decode_micros: 0,
                            decode_tokens_per_second: 0.0,
                            finish_reason: GenerationFinishReason::CallbackCancelled,
                        });
                    }
                    let end = (cursor + GPU_PREFILL_CHUNK_SIZE).min(prompt_tokens.len());
                    let is_last_chunk = end == prompt_tokens.len();
                    let mut chunk_embeds = Vec::with_capacity(end - cursor);
                    let mut chunk_ple = Vec::with_capacity(end - cursor);
                    let mut has_ple = false;
                    for &tok in &prompt_tokens[cursor..end] {
                        let (emb, ple_opt) = self.prepare_token_embed_and_ple(tok)?;
                        chunk_embeds.push(emb);
                        if let Some(p) = ple_opt {
                            has_ple = true;
                            chunk_ple.push(p);
                        }
                    }
                    let ple_arg = has_ple.then_some(chunk_ple.as_slice());
                    let out = full
                        .prefill_embeddings_chunk_with_ple(
                            &chunk_embeds,
                            ple_arg,
                            cursor,
                            gkv,
                            is_last_chunk,
                        )
                        .map_err(|e| {
                            RuntimeError::InvalidConfig(format!("GPU Full prefill error: {e}"))
                        })?;
                    session
                        .tokens
                        .extend_from_slice(&prompt_tokens[cursor..end]);
                    if is_last_chunk {
                        logits_f32 = out;
                    }
                    cursor = end;
                }

                let prefill_micros = start.elapsed().as_micros() as u64;
                let decode_start = Instant::now();
                let mut generated = Vec::with_capacity(max_new_tokens);
                let mut time_to_first_token_micros = None;
                let mut finish_reason = GenerationFinishReason::MaxTokens;
                let mut cur_logits = logits_f32.unwrap_or_default();

                for step in 0..max_new_tokens {
                    if is_cancelled() {
                        finish_reason = GenerationFinishReason::CallbackCancelled;
                        break;
                    }
                    let next_tok =
                        sample_token_f32(&cur_logits, &sampling, &recent_tokens, &mut rng);
                    generated.push(next_tok);
                    recent_tokens.push(next_tok);
                    time_to_first_token_micros
                        .get_or_insert_with(|| start.elapsed().as_micros() as u64);
                    let keep_going = on_token(next_tok);
                    if !keep_going || is_cancelled() {
                        finish_reason = GenerationFinishReason::CallbackCancelled;
                        break;
                    }
                    if self.is_stop_token(next_tok, eos_token, &sampling) {
                        finish_reason = GenerationFinishReason::EosToken;
                        break;
                    }
                    let pos = prompt_tokens.len() + step;
                    if step + 1 < max_new_tokens {
                        if pos + 1 < self.config.max_seq_len && pos < gkv.max_kv_len() {
                            let (embed, ple) = self.prepare_token_embed_and_ple(next_tok)?;
                            cur_logits = full
                                .forward_embedding_with_ple_f32(&embed, ple.as_deref(), pos, gkv)
                                .map_err(|e| {
                                    RuntimeError::InvalidConfig(format!(
                                        "GPU Full decode error: {e}"
                                    ))
                                })?;
                            session.tokens.push(next_tok);
                        } else {
                            finish_reason = GenerationFinishReason::ContextLimit;
                            break;
                        }
                    }
                }

                let elapsed_micros = start.elapsed().as_micros() as u64;
                let decode_micros = decode_start.elapsed().as_micros() as u64;
                let tps = generation_rate(generated.len(), elapsed_micros);
                let decode_tps = generation_rate(generated.len(), decode_micros);

                return Ok(GenerationResult {
                    prompt_tokens: prompt_tokens.to_vec(),
                    generated_tokens: generated,
                    elapsed_micros,
                    tokens_per_second: tps,
                    prefill_micros,
                    time_to_first_token_micros,
                    decode_micros,
                    decode_tokens_per_second: decode_tps,
                    finish_reason,
                });
            } else if self.gpu_layers > 0 {
                let max_kv_len = {
                    let gkv = session.cache.gpu_kv.get_or_insert_with(|| {
                        full.create_kv_cache_with_mode(self.config.max_seq_len, gpu_kv_mode)
                    });
                    gkv.truncate(reuse_len);
                    gkv.max_kv_len()
                };

                let mut logits_f64: Option<Vec<f64>> = None;
                let mut cursor = reuse_len;
                while cursor < prompt_tokens.len() {
                    if is_cancelled() {
                        let elapsed_micros = start.elapsed().as_micros() as u64;
                        return Ok(GenerationResult {
                            prompt_tokens: prompt_tokens.to_vec(),
                            generated_tokens: Vec::new(),
                            elapsed_micros,
                            tokens_per_second: 0.0,
                            prefill_micros: elapsed_micros,
                            time_to_first_token_micros: None,
                            decode_micros: 0,
                            decode_tokens_per_second: 0.0,
                            finish_reason: GenerationFinishReason::CallbackCancelled,
                        });
                    }
                    let end = (cursor + GPU_PREFILL_CHUNK_SIZE).min(prompt_tokens.len());
                    let is_last_chunk = end == prompt_tokens.len();
                    let mut chunk_embeds = Vec::with_capacity(end - cursor);
                    let mut chunk_ple = Vec::with_capacity(end - cursor);
                    let mut has_ple = false;
                    for &tok in &prompt_tokens[cursor..end] {
                        let (emb, ple_opt) = self.prepare_token_embed_and_ple(tok)?;
                        chunk_embeds.push(emb);
                        chunk_ple.push(ple_opt);
                        if chunk_ple.last().is_some_and(Option::is_some) {
                            has_ple = true;
                        }
                    }
                    let ple_flat_opt = if has_ple {
                        Some(
                            chunk_ple
                                .iter()
                                .map(|p| p.clone().unwrap_or_default())
                                .collect::<Vec<_>>(),
                        )
                    } else {
                        None
                    };
                    let hidden_vecs = {
                        let gkv = session.cache.gpu_kv.get_or_insert_with(|| {
                            full.create_kv_cache_with_mode(self.config.max_seq_len, gpu_kv_mode)
                        });
                        full.prefill_prefix_embeddings_chunk_with_ple(
                            &chunk_embeds,
                            ple_flat_opt.as_deref(),
                            cursor,
                            gkv,
                        )
                        .map_err(|e| {
                            RuntimeError::InvalidConfig(format!("GPU Split prefill error: {e}"))
                        })?
                    };
                    for (idx, h_f32) in hidden_vecs.into_iter().enumerate() {
                        let pos = cursor + idx;
                        let is_final = is_last_chunk && idx + 1 == end - cursor;
                        let hidden: Vec<f64> = h_f32.into_iter().map(f64::from).collect();
                        let out = self.forward_tail_from_hidden(
                            hidden,
                            self.gpu_layers,
                            pos,
                            &mut session.cache,
                            chunk_ple[idx].as_deref(),
                            None,
                            None,
                            is_final,
                        )?;
                        session.tokens.push(prompt_tokens[pos]);
                        if is_final {
                            logits_f64 = Some(out);
                        }
                    }
                    cursor = end;
                }

                let prefill_micros = start.elapsed().as_micros() as u64;
                let decode_start = Instant::now();
                let mut generated = Vec::with_capacity(max_new_tokens);
                let mut time_to_first_token_micros = None;
                let mut finish_reason = GenerationFinishReason::MaxTokens;
                let mut cur_logits = logits_f64.unwrap_or_default();

                for step in 0..max_new_tokens {
                    if is_cancelled() {
                        finish_reason = GenerationFinishReason::CallbackCancelled;
                        break;
                    }
                    let next_tok =
                        sample_token_params(&cur_logits, &sampling, &recent_tokens, &mut rng);
                    generated.push(next_tok);
                    recent_tokens.push(next_tok);
                    time_to_first_token_micros
                        .get_or_insert_with(|| start.elapsed().as_micros() as u64);
                    let keep_going = on_token(next_tok);
                    if !keep_going || is_cancelled() {
                        finish_reason = GenerationFinishReason::CallbackCancelled;
                        break;
                    }
                    if self.is_stop_token(next_tok, eos_token, &sampling) {
                        finish_reason = GenerationFinishReason::EosToken;
                        break;
                    }
                    let pos = prompt_tokens.len() + step;
                    if step + 1 < max_new_tokens {
                        if pos + 1 < self.config.max_seq_len && pos < max_kv_len {
                            let (embed, ple) = self.prepare_token_embed_and_ple(next_tok)?;
                            let hidden_f32 = {
                                let gkv = session.cache.gpu_kv.get_or_insert_with(|| {
                                    full.create_kv_cache_with_mode(
                                        self.config.max_seq_len,
                                        gpu_kv_mode,
                                    )
                                });
                                full.forward_prefix_hidden_with_ple_f32(
                                    &embed,
                                    ple.as_deref(),
                                    pos,
                                    gkv,
                                )
                                .map_err(|e| {
                                    RuntimeError::InvalidConfig(format!(
                                        "GPU Split decode error: {e}"
                                    ))
                                })?
                            };
                            let hidden: Vec<f64> = hidden_f32.into_iter().map(f64::from).collect();
                            cur_logits = self.forward_tail_from_hidden(
                                hidden,
                                self.gpu_layers,
                                pos,
                                &mut session.cache,
                                ple.as_deref(),
                                None,
                                None,
                                true,
                            )?;
                            session.tokens.push(next_tok);
                        } else {
                            finish_reason = GenerationFinishReason::ContextLimit;
                            break;
                        }
                    }
                }

                let elapsed_micros = start.elapsed().as_micros() as u64;
                let decode_micros = decode_start.elapsed().as_micros() as u64;
                let tps = generation_rate(generated.len(), elapsed_micros);
                let decode_tps = generation_rate(generated.len(), decode_micros);

                return Ok(GenerationResult {
                    prompt_tokens: prompt_tokens.to_vec(),
                    generated_tokens: generated,
                    elapsed_micros,
                    tokens_per_second: tps,
                    prefill_micros,
                    time_to_first_token_micros,
                    decode_micros,
                    decode_tokens_per_second: decode_tps,
                    finish_reason,
                });
            }
        }

        // CPU / Hybrid path with prefix KV reuse & cancellation during prefill.
        let mut logits = Vec::new();
        for (offset, &tok) in prompt_tokens[reuse_len..].iter().enumerate() {
            if is_cancelled() {
                let elapsed_micros = start.elapsed().as_micros() as u64;
                return Ok(GenerationResult {
                    prompt_tokens: prompt_tokens.to_vec(),
                    generated_tokens: Vec::new(),
                    elapsed_micros,
                    tokens_per_second: 0.0,
                    prefill_micros: elapsed_micros,
                    time_to_first_token_micros: None,
                    decode_micros: 0,
                    decode_tokens_per_second: 0.0,
                    finish_reason: GenerationFinishReason::CallbackCancelled,
                });
            }
            let pos = reuse_len + offset;
            logits = self.forward_token(tok, pos, &mut session.cache)?;
            session.tokens.push(tok);
        }

        let prefill_micros = start.elapsed().as_micros() as u64;
        let decode_start = Instant::now();
        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut time_to_first_token_micros = None;
        let mut finish_reason = GenerationFinishReason::MaxTokens;
        for step in 0..max_new_tokens {
            if is_cancelled() {
                finish_reason = GenerationFinishReason::CallbackCancelled;
                break;
            }
            let next_tok = sample_token_params(&logits, &sampling, &recent_tokens, &mut rng);
            generated.push(next_tok);
            recent_tokens.push(next_tok);
            time_to_first_token_micros.get_or_insert_with(|| start.elapsed().as_micros() as u64);
            let keep_going = on_token(next_tok);
            if !keep_going || is_cancelled() {
                finish_reason = GenerationFinishReason::CallbackCancelled;
                break;
            }
            if self.is_stop_token(next_tok, eos_token, &sampling) {
                finish_reason = GenerationFinishReason::EosToken;
                break;
            }
            let pos = prompt_tokens.len() + step;
            if step + 1 < max_new_tokens {
                if pos + 1 < self.config.max_seq_len {
                    logits = self.forward_token(next_tok, pos, &mut session.cache)?;
                    session.tokens.push(next_tok);
                } else {
                    finish_reason = GenerationFinishReason::ContextLimit;
                    break;
                }
            }
        }

        let elapsed_micros = start.elapsed().as_micros() as u64;
        let decode_micros = decode_start.elapsed().as_micros() as u64;
        let tps = generation_rate(generated.len(), elapsed_micros);
        let decode_tps = generation_rate(generated.len(), decode_micros);

        Ok(GenerationResult {
            prompt_tokens: prompt_tokens.to_vec(),
            generated_tokens: generated,
            elapsed_micros,
            tokens_per_second: tps,
            prefill_micros,
            time_to_first_token_micros,
            decode_micros,
            decode_tokens_per_second: decode_tps,
            finish_reason,
        })
    }

    /// Generate up to `max_new_tokens`, stopping early on `eos_token` or when
    /// `on_token(token_id)` returns `false` (enabling live streaming & cancellation).
    pub fn generate_with_callback<F>(
        &self,
        prompt_tokens: &[usize],
        max_new_tokens: usize,
        temperature: f64,
        eos_token: Option<usize>,
        seed: u64,
        on_token: F,
    ) -> Result<GenerationResult, RuntimeError>
    where
        F: FnMut(usize) -> bool,
    {
        self.generate_with_kv_mode(
            prompt_tokens,
            max_new_tokens,
            temperature,
            eos_token,
            KvCacheMode::Fp64,
            seed,
            on_token,
        )
    }
}

/// Compare logits, KL divergence, top-1 token agreement, and perplexity between two models.
pub fn evaluate_inference_fidelity(
    reference: &QCoreModel,
    transformed: &QCoreModel,
    token_sequence: &[usize],
) -> Result<InferenceComparison, RuntimeError> {
    if token_sequence.len() < 2 {
        return Err(RuntimeError::EmptyPrompt);
    }
    let mut ref_cache = KvCache::new(reference.config.num_layers);
    let mut tr_cache = KvCache::new(transformed.config.num_layers);

    let mut ref_nll = 0.0_f64;
    let mut tr_nll = 0.0_f64;
    let mut sum_kl = 0.0_f64;
    let mut max_kl = 0.0_f64;
    let mut sum_rmse = 0.0_f64;
    let mut top1_matches = 0_usize;
    let steps = token_sequence.len() - 1;

    for pos in 0..steps {
        let tok = token_sequence[pos];
        let target = token_sequence[pos + 1];
        let ref_logits = reference.forward_token(tok, pos, &mut ref_cache)?;
        let tr_logits = transformed.forward_token(tok, pos, &mut tr_cache)?;

        let ref_probs = softmax(&ref_logits);
        let tr_probs = softmax(&tr_logits);

        ref_nll -= ref_probs[target].max(1e-30).ln();
        tr_nll -= tr_probs[target].max(1e-30).ln();

        let kl: f64 = ref_probs
            .iter()
            .zip(&tr_probs)
            .map(|(&p, &q)| {
                if p > 1e-30 {
                    p * (p / q.max(1e-30)).ln()
                } else {
                    0.0
                }
            })
            .sum();
        sum_kl += kl;
        if kl > max_kl {
            max_kl = kl;
        }

        let mse = ref_logits
            .iter()
            .zip(&tr_logits)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            / ref_logits.len() as f64;
        sum_rmse += mse.sqrt();

        if argmax(&ref_logits) == argmax(&tr_logits) {
            top1_matches += 1;
        }
    }

    let ref_ppl = (ref_nll / steps as f64).exp();
    let tr_ppl = (tr_nll / steps as f64).exp();

    Ok(InferenceComparison {
        sequence_len: token_sequence.len(),
        reference_perplexity: ref_ppl,
        transformed_perplexity: tr_ppl,
        perplexity_delta: tr_ppl - ref_ppl,
        mean_kl_divergence: sum_kl / steps as f64,
        max_kl_divergence: max_kl,
        mean_logit_rmse: sum_rmse / steps as f64,
        top1_token_agreement: top1_matches as f64 / steps as f64,
    })
}

fn rms_norm(x: &[f64], weight: &[f64], eps: f64) -> Vec<f64> {
    let mean_sq = x.iter().map(|v| v * v).sum::<f64>() / x.len().max(1) as f64;
    let inv_rms = 1.0 / (mean_sq + eps).sqrt();
    x.iter()
        .zip(weight)
        .map(|(&xi, &wi)| xi * inv_rms * wi)
        .collect()
}

pub(crate) fn apply_rope_with_schedule(head: &mut [f64], pos: usize, schedule: &RopeSchedule) {
    let half = head.len() / 2;
    for (i, &freq) in schedule.inv_freq.iter().enumerate() {
        let angle = (pos as f64) * freq;
        let (sin_a, cos_a) = angle.sin_cos();
        let c = cos_a * schedule.attention_factor;
        let s = sin_a * schedule.attention_factor;
        let x0 = head[i];
        let x1 = head[i + half];
        head[i] = x0 * c - x1 * s;
        head[i + half] = x0 * s + x1 * c;
    }
}

#[cfg(test)]
pub(crate) fn apply_rope_partial(
    head: &mut [f64],
    pos: usize,
    theta: f64,
    partial_rotary_factor: Option<f64>,
) {
    let schedule = compute_rope_schedule(head.len(), theta, partial_rotary_factor, None);
    apply_rope_with_schedule(head, pos, &schedule);
}

pub(crate) fn add_bias(dst: &mut [f64], bias: &[f64]) {
    for (d, &b) in dst.iter_mut().zip(bias) {
        *d += b;
    }
}

pub(crate) fn apply_head_rmsnorm(
    data: &mut [f64],
    num_heads: usize,
    head_dim: usize,
    weight: &[f64],
    eps: f64,
) {
    for h in 0..num_heads {
        let slot = &mut data[h * head_dim..(h + 1) * head_dim];
        let norm_h = rms_norm(slot, weight, eps);
        slot.copy_from_slice(&norm_h);
    }
}

pub(crate) fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

pub(crate) fn short_conv_causal_step(
    bcx: &[f64],
    conv_kernel: &[f64],
    conv_l_cache: usize,
    conv_bias: Option<&[f64]>,
    hidden_size: usize,
    state: &mut Vec<f64>,
) -> Result<Vec<f64>, RuntimeError> {
    if bcx.len() != 3 * hidden_size {
        return Err(RuntimeError::InvalidConfig(format!(
            "conv.in_proj output len {} != 3 * hidden_size {}",
            bcx.len(),
            3 * hidden_size
        )));
    }
    let (b_slice, rest) = bcx.split_at(hidden_size);
    let (c_slice, x_slice) = rest.split_at(hidden_size);
    let hist = conv_l_cache.saturating_sub(1);
    if state.len() != hidden_size * hist {
        *state = vec![0.0_f64; hidden_size * hist];
    }
    let mut gated_out = vec![0.0_f64; hidden_size];
    for d in 0..hidden_size {
        let u = b_slice[d] * x_slice[d];
        let w = &conv_kernel[d * conv_l_cache..(d + 1) * conv_l_cache];
        let mut acc = u * w[hist];
        let s = &mut state[d * hist..(d + 1) * hist];
        for k in 0..hist {
            acc += s[k] * w[k];
        }
        if let Some(cb) = conv_bias {
            acc += cb[d];
        }
        if hist > 0 {
            s.copy_within(1..hist, 0);
            s[hist - 1] = u;
        }
        gated_out[d] = c_slice[d] * acc;
    }
    Ok(gated_out)
}

fn short_conv_step(
    in_proj: &RuntimeOperator,
    in_proj_bias: Option<&[f64]>,
    conv_kernel: &[f64],
    conv_l_cache: usize,
    conv_bias: Option<&[f64]>,
    normed: &[f64],
    state: &mut Vec<f64>,
) -> Result<Vec<f64>, RuntimeError> {
    let mut bcx = in_proj.matvec(normed)?;
    if let Some(b) = in_proj_bias {
        add_bias(&mut bcx, b);
    }
    short_conv_causal_step(
        &bcx,
        conv_kernel,
        conv_l_cache,
        conv_bias,
        normed.len(),
        state,
    )
}

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn softmax(logits: &[f64]) -> Vec<f64> {
    let max_val = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = logits.iter().map(|&v| (v - max_val).exp()).collect();
    let sum: f64 = exps.iter().sum::<f64>().max(1e-30);
    exps.into_iter().map(|e| e / sum).collect()
}

fn argmax(values: &[f64]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(idx, _)| idx)
}

fn apply_repeat_penalty_f64(logits: &mut [f64], recent: &[usize], penalty: f64) {
    if (penalty - 1.0).abs() < 1e-6 || !penalty.is_finite() || penalty <= 0.0 {
        return;
    }
    let window = recent.len().saturating_sub(64);
    for &tok in &recent[window..] {
        if let Some(slot) = logits.get_mut(tok) {
            if *slot > 0.0 {
                *slot /= penalty;
            } else {
                *slot *= penalty;
            }
        }
    }
}

fn sample_token_params(
    logits: &[f64],
    sampling: &SamplingParams,
    recent: &[usize],
    rng: &mut DeterministicRng,
) -> usize {
    if logits.is_empty() {
        return 0;
    }
    let has_penalty = (sampling.repeat_penalty - 1.0).abs() >= 1e-6
        && sampling.repeat_penalty.is_finite()
        && sampling.repeat_penalty > 0.0;
    if sampling.temperature <= 1e-6 && !has_penalty {
        return argmax(logits);
    }
    let mut adjusted = logits.to_vec();
    if has_penalty {
        apply_repeat_penalty_f64(&mut adjusted, recent, sampling.repeat_penalty);
    }
    if sampling.temperature <= 1e-6 {
        return argmax(&adjusted);
    }
    sample_filtered_probs(&adjusted, sampling, rng)
}

fn sample_token_f32(
    logits: &[f32],
    sampling: &SamplingParams,
    recent: &[usize],
    rng: &mut DeterministicRng,
) -> usize {
    if logits.is_empty() {
        return 0;
    }
    let has_penalty = (sampling.repeat_penalty - 1.0).abs() >= 1e-6
        && sampling.repeat_penalty.is_finite()
        && sampling.repeat_penalty > 0.0;
    if sampling.temperature <= 1e-6 && !has_penalty {
        return logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map_or(0, |(idx, _)| idx);
    }
    let mut adjusted: Vec<f64> = logits.iter().map(|&v| f64::from(v)).collect();
    if has_penalty {
        apply_repeat_penalty_f64(&mut adjusted, recent, sampling.repeat_penalty);
    }
    if sampling.temperature <= 1e-6 {
        return argmax(&adjusted);
    }
    sample_filtered_probs(&adjusted, sampling, rng)
}

fn sample_filtered_probs(
    logits: &[f64],
    sampling: &SamplingParams,
    rng: &mut DeterministicRng,
) -> usize {
    let inv_t = 1.0 / sampling.temperature;
    let max_val = logits
        .iter()
        .copied()
        .map(|v| v * inv_t)
        .fold(f64::NEG_INFINITY, f64::max);
    let mut candidates: Vec<(usize, f64)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, (v * inv_t - max_val).exp()))
        .collect();
    let use_top_k = sampling.top_k > 0 && sampling.top_k < candidates.len();
    let use_top_p = sampling.top_p > 0.0 && sampling.top_p < 1.0;
    if use_top_k || use_top_p {
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
        if use_top_k {
            candidates.truncate(sampling.top_k);
        }
        if use_top_p {
            let total: f64 = candidates.iter().map(|(_, p)| *p).sum::<f64>().max(1e-30);
            let mut cum = 0.0;
            let mut keep = 0;
            for &(_, p) in &candidates {
                cum += p / total;
                keep += 1;
                if cum >= sampling.top_p {
                    break;
                }
            }
            candidates.truncate(keep.max(1));
        }
    }
    let total: f64 = candidates.iter().map(|(_, p)| *p).sum::<f64>().max(1e-30);
    let draw = rng.next_f64() * total;
    let mut cdf = 0.0_f64;
    for &(idx, p) in &candidates {
        cdf += p;
        if draw <= cdf {
            return idx;
        }
    }
    candidates.last().map_or(0, |&(idx, _)| idx)
}

/// Generate a complete, deterministic synthetic Llama-style Safetensors model for end-to-end
/// Q-Forge → QMF v1 → Q-Core inference & KL divergence validation.
pub fn generate_synthetic_llama_safetensors(
    config: &TransformerConfig,
    shared_rank: usize,
    seed: u64,
) -> Result<Vec<u8>, String> {
    config.validate().map_err(|e| e.to_string())?;
    let mut rng = DeterministicRng::new(seed);
    let h = config.hidden_size;
    let kv_dim = config.num_kv_heads * config.head_dim();
    let inter = config.intermediate_size;
    let vocab = config.vocab_size;

    let encode_f32 = |vals: &[f64]| -> Vec<u8> {
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            raw.extend_from_slice(&(v as f32).to_le_bytes());
        }
        raw
    };

    let make_correlated_bank = |rng: &mut DeterministicRng,
                                rows: usize,
                                cols: usize,
                                count: usize,
                                r_in: usize|
     -> Vec<Vec<f64>> {
        let r = r_in.max(1).min(rows.min(cols));
        let u: Vec<f64> = (0..rows * r)
            .map(|_| rng.next_normal() / (rows as f64).sqrt())
            .collect();
        let vt: Vec<f64> = (0..r * cols)
            .map(|_| rng.next_normal() / (cols as f64).sqrt())
            .collect();
        let mut bank = Vec::with_capacity(count);
        for l in 0..count {
            let core: Vec<f64> = (0..r * r)
                .map(|_| rng.next_normal() * (0.4 + 0.05 * l as f64))
                .collect();
            let mut mat = vec![0.0_f64; rows * cols];
            for row in 0..rows {
                for col in 0..cols {
                    let mut sum = 0.0_f64;
                    for a in 0..r {
                        for b in 0..r {
                            sum += u[row * r + a] * core[a * r + b] * vt[b * cols + col];
                        }
                    }
                    mat[row * cols + col] = sum + rng.next_normal() * 0.015;
                }
            }
            bank.push(mat);
        }
        bank
    };

    let mut owned: Vec<(String, DType, Vec<u64>, Vec<u8>)> = Vec::new();

    // Embeddings and LM head
    let emb: Vec<f64> = (0..vocab * h).map(|_| rng.next_normal() * 0.15).collect();
    owned.push((
        "model.embed_tokens.weight".to_owned(),
        DType::F32,
        vec![vocab as u64, h as u64],
        encode_f32(&emb),
    ));

    let q_bank = make_correlated_bank(&mut rng, h, h, config.num_layers, shared_rank);
    let k_bank = make_correlated_bank(&mut rng, kv_dim, h, config.num_layers, shared_rank);
    let v_bank = make_correlated_bank(&mut rng, kv_dim, h, config.num_layers, shared_rank);
    let o_bank = make_correlated_bank(&mut rng, h, h, config.num_layers, shared_rank);
    let gate_bank = make_correlated_bank(&mut rng, inter, h, config.num_layers, shared_rank);
    let up_bank = make_correlated_bank(&mut rng, inter, h, config.num_layers, shared_rank);
    let down_bank = make_correlated_bank(&mut rng, h, inter, config.num_layers, shared_rank);

    for l in 0..config.num_layers {
        let norm1: Vec<f64> = (0..h).map(|_| 1.0 + rng.next_normal() * 0.02).collect();
        let norm2: Vec<f64> = (0..h).map(|_| 1.0 + rng.next_normal() * 0.02).collect();
        owned.push((
            format!("model.layers.{l}.input_layernorm.weight"),
            DType::F32,
            vec![h as u64],
            encode_f32(&norm1),
        ));
        owned.push((
            format!("model.layers.{l}.post_attention_layernorm.weight"),
            DType::F32,
            vec![h as u64],
            encode_f32(&norm2),
        ));
        owned.push((
            format!("model.layers.{l}.self_attn.q_proj.weight"),
            DType::F32,
            vec![h as u64, h as u64],
            encode_f32(&q_bank[l]),
        ));
        owned.push((
            format!("model.layers.{l}.self_attn.k_proj.weight"),
            DType::F32,
            vec![kv_dim as u64, h as u64],
            encode_f32(&k_bank[l]),
        ));
        owned.push((
            format!("model.layers.{l}.self_attn.v_proj.weight"),
            DType::F32,
            vec![kv_dim as u64, h as u64],
            encode_f32(&v_bank[l]),
        ));
        owned.push((
            format!("model.layers.{l}.self_attn.o_proj.weight"),
            DType::F32,
            vec![h as u64, h as u64],
            encode_f32(&o_bank[l]),
        ));
        owned.push((
            format!("model.layers.{l}.mlp.gate_proj.weight"),
            DType::F32,
            vec![inter as u64, h as u64],
            encode_f32(&gate_bank[l]),
        ));
        owned.push((
            format!("model.layers.{l}.mlp.up_proj.weight"),
            DType::F32,
            vec![inter as u64, h as u64],
            encode_f32(&up_bank[l]),
        ));
        owned.push((
            format!("model.layers.{l}.mlp.down_proj.weight"),
            DType::F32,
            vec![h as u64, inter as u64],
            encode_f32(&down_bank[l]),
        ));
    }

    let final_norm: Vec<f64> = (0..h).map(|_| 1.0 + rng.next_normal() * 0.02).collect();
    owned.push((
        "model.norm.weight".to_owned(),
        DType::F32,
        vec![h as u64],
        encode_f32(&final_norm),
    ));
    let lm_head: Vec<f64> = (0..vocab * h).map(|_| rng.next_normal() * 0.15).collect();
    owned.push((
        "lm_head.weight".to_owned(),
        DType::F32,
        vec![vocab as u64, h as u64],
        encode_f32(&lm_head),
    ));

    let refs: Vec<(&str, DType, &[u64], &[u8])> = owned
        .iter()
        .map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.as_slice(), b.as_slice()))
        .collect();
    let mut meta = BTreeMap::new();
    meta.insert("architecture".to_owned(), "synthetic_llama".to_owned());
    meta.insert("seed".to_owned(), seed.to_string());
    encode_safetensors(&refs, &meta)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn generation_rate_counts_only_emitted_tokens_over_total_time() {
        assert_eq!(generation_rate(20, 2_000_000), 10.0);
        assert_eq!(generation_rate(0, 2_000_000), 0.0);
        assert_eq!(generation_rate(20, 0), 0.0);
    }
    use qml_forge::{TransformStrategy, forge_safetensors_to_qmf};
    use qml_model::PayloadBudget;
    use qml_quant::FactorPrecision;
    use std::io::Cursor;

    #[test]
    fn qcore_executes_direct_compressed_inference_and_measures_kl_divergence() {
        let cfg = TransformerConfig {
            vocab_size: 32,
            hidden_size: 24,
            intermediate_size: 48,
            num_layers: 3,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: None,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            rope_scaling: None,
            max_seq_len: 32,
            tie_word_embeddings: false,
            eos_token_ids: vec![],
            hybrid: None,
        };
        let model_bytes = generate_synthetic_llama_safetensors(&cfg, 4, 2026).unwrap();
        let budget = PayloadBudget::default();

        // Reference FP16 QMF model
        let (ref_archive, _) = forge_safetensors_to_qmf(
            Cursor::new(&model_bytes),
            "mini-llama",
            "synthetic",
            "llama",
            &TransformStrategy::Fp16,
            &budget,
            42,
        )
        .unwrap();

        // Transformed RMQ Shared-Basis QMF model
        let (rmq_archive, rmq_report) = forge_safetensors_to_qmf(
            Cursor::new(&model_bytes),
            "mini-llama-rmq",
            "synthetic",
            "llama",
            &TransformStrategy::RmqSharedBasis {
                rank: 4,
                sparse_fraction: 0.01,
                basis_precision: FactorPrecision::Int8Sym,
                core_precision: FactorPrecision::Fp16,
            },
            &budget,
            42,
        )
        .unwrap();

        let ref_model = QCoreModel::from_qmf(&ref_archive, cfg.clone()).unwrap();
        let rmq_model = QCoreModel::from_qmf(&rmq_archive, cfg).unwrap();

        // Autoregressive generation is deterministic across identical runs.
        let gen1 = rmq_model.generate(&[1, 5, 12], 6, 0.0, 99).unwrap();
        let gen2 = rmq_model.generate(&[1, 5, 12], 6, 0.0, 99).unwrap();
        assert_eq!(gen1.generated_tokens, gen2.generated_tokens);
        assert_eq!(gen1.generated_tokens.len(), 6);
        assert_eq!(
            gen1.tokens_per_second,
            generation_rate(6, gen1.elapsed_micros)
        );
        assert_eq!(gen1.finish_reason, GenerationFinishReason::MaxTokens);
        assert!(gen1.prefill_micros <= gen1.elapsed_micros);
        assert!(gen1.time_to_first_token_micros.is_some());
        assert_eq!(
            gen1.decode_tokens_per_second,
            generation_rate(gen1.generated_tokens.len(), gen1.decode_micros)
        );

        let cancelled = rmq_model
            .generate_with_callback(&[1, 5, 12], 10, 0.0, None, 99, |_| false)
            .unwrap();
        assert_eq!(cancelled.generated_tokens.len(), 1);
        assert_eq!(
            cancelled.finish_reason,
            GenerationFinishReason::CallbackCancelled
        );

        let context_limited = rmq_model.generate(&[1, 5, 12], 64, 0.0, 99).unwrap();
        assert_eq!(context_limited.generated_tokens.len(), 29);
        assert_eq!(
            context_limited.finish_reason,
            GenerationFinishReason::ContextLimit
        );

        // Evaluate logit KL divergence and perplexity fidelity directly on compressed RMQ execution!
        let eval =
            evaluate_inference_fidelity(&ref_model, &rmq_model, &[1, 5, 12, 3, 19, 8, 22, 4])
                .unwrap();
        assert!(eval.mean_kl_divergence.is_finite());
        assert!(
            eval.mean_kl_divergence < 0.15,
            "expected small KL divergence on correlated mini-llama, got {:.5}",
            eval.mean_kl_divergence
        );
        assert!(rmq_report.shared_latent_count >= 14);
        assert!(rmq_report.compression_ratio_vs_source > 1.5);

        // Verify GPU Hybrid backend matches CPU inference logits & generated tokens on RMQ!
        let rmq_gpu = QCoreModel::from_qmf_with_backend(
            &rmq_archive,
            rmq_model.config().clone(),
            QCoreBackend::GpuHybrid,
        )
        .unwrap();
        let gpu_gen = rmq_gpu.generate(&[1, 5, 12], 6, 0.0, 99).unwrap();
        assert_eq!(gen1.generated_tokens, gpu_gen.generated_tokens);
        let gpu_vs_cpu =
            evaluate_inference_fidelity(&rmq_model, &rmq_gpu, &[1, 5, 12, 3, 19, 8]).unwrap();
        assert!(
            gpu_vs_cpu.mean_logit_rmse < 1e-3,
            "GPU Hybrid Q-Core diverged from CPU: logit_rmse={:.6}",
            gpu_vs_cpu.mean_logit_rmse
        );
        if rmq_gpu.backend_stats().gpu_adapter.is_some() {
            assert!(rmq_gpu.backend_stats().gpu_resident_operators > 0);
            assert!(rmq_gpu.backend_stats().shared_latents_deduped_gpu > 0);
            assert!(rmq_gpu.backend_stats().vram_weight_bytes > 0);
        }
    }

    #[test]
    fn gpu_full_single_submission_and_int8_kv_and_calibration_match_cpu_reference() {
        let cfg = TransformerConfig {
            vocab_size: 48,
            hidden_size: 64,
            intermediate_size: 128,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: None,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            rope_scaling: None,
            max_seq_len: 32,
            tie_word_embeddings: false,
            eos_token_ids: vec![],
            hybrid: None,
        };
        let model_bytes = generate_synthetic_llama_safetensors(&cfg, 8, 9001).unwrap();
        let budget = PayloadBudget::default();

        // Forge Hadamard INT3 model (tests GPU Hadamard FWHT + GPU INT3 + GPU RMSNorm + GPU RoPE + GPU GQA + GPU SwiGLU!)
        let (int3_archive, _) = forge_safetensors_to_qmf(
            Cursor::new(&model_bytes),
            "mini-llama-int3-had",
            "synthetic",
            "llama",
            &TransformStrategy::Int3Hadamard {
                group_size: 64,
                hadamard_block: 64,
            },
            &budget,
            77,
        )
        .unwrap();

        let cpu_model = QCoreModel::from_qmf(&int3_archive, cfg.clone()).unwrap();
        let full_gpu_model =
            QCoreModel::from_qmf_with_backend(&int3_archive, cfg.clone(), QCoreBackend::GpuFull)
                .unwrap();

        // 1. Verify Full GPU-Resident single-submission matches CPU logits and greedy generation!
        let seq = [1, 7, 13, 21, 5, 33, 9];
        let cmp = evaluate_inference_fidelity(&cpu_model, &full_gpu_model, &seq).unwrap();
        assert!(
            cmp.mean_logit_rmse < 1e-3,
            "GpuFull diverged from CPU on Hadamard INT3 transformer: logit_rmse={:.6}",
            cmp.mean_logit_rmse
        );
        assert_eq!(
            cpu_model
                .generate(&[1, 7, 13], 5, 0.0, 42)
                .unwrap()
                .generated_tokens,
            full_gpu_model
                .generate(&[1, 7, 13], 5, 0.0, 42)
                .unwrap()
                .generated_tokens
        );
        if full_gpu_model.backend_stats().gpu_adapter.is_some() {
            assert!(
                full_gpu_model
                    .backend_stats()
                    .backend
                    .contains("Full-Resident"),
                "expected WGPU Full-Resident backend, got {}",
                full_gpu_model.backend_stats().backend
            );
        }

        // 2. Verify GPU-resident INT8 KV-cache (and CPU INT8 KV-cache) match FP32/FP64 KV tightly!
        let mut fp64_kv = KvCache::new(cfg.num_layers);
        let mut int8_kv = KvCache::new_int8(cfg.num_layers);
        let mut max_kv_diff = 0.0_f64;
        for (pos, &tok) in seq.iter().enumerate() {
            let l_fp = cpu_model.forward_token(tok, pos, &mut fp64_kv).unwrap();
            let l_i8 = cpu_model.forward_token(tok, pos, &mut int8_kv).unwrap();
            for (&a, &b) in l_fp.iter().zip(&l_i8) {
                max_kv_diff = max_kv_diff.max((a - b).abs());
            }
        }
        assert!(
            max_kv_diff < 5e-2,
            "CPU INT8 KV-cache drifted too far from FP64: max_diff={max_kv_diff:.6}"
        );

        let mut gpu_fp_kv = KvCache::new(cfg.num_layers);
        let mut gpu_i8_kv = KvCache::new_int8(cfg.num_layers);
        let mut max_gpu_kv_diff = 0.0_f64;
        for (pos, &tok) in seq.iter().enumerate() {
            let l_fp = full_gpu_model
                .forward_token(tok, pos, &mut gpu_fp_kv)
                .unwrap();
            let l_i8 = full_gpu_model
                .forward_token(tok, pos, &mut gpu_i8_kv)
                .unwrap();
            for (&a, &b) in l_fp.iter().zip(&l_i8) {
                max_gpu_kv_diff = max_gpu_kv_diff.max((a - b).abs());
            }
        }
        assert!(
            max_gpu_kv_diff < 5e-2,
            "GpuFull INT8 KV-cache drifted too far from FP32 KV: max_diff={max_gpu_kv_diff:.6}"
        );
        if let (Some(gfp), Some(gi8)) = (&gpu_fp_kv.gpu_kv, &gpu_i8_kv.gpu_kv) {
            assert_eq!(gi8.mode(), GpuKvMode::Int8);
            assert!(
                gi8.vram_bytes() < gfp.vram_bytes() / 2,
                "expected GPU INT8 KV VRAM ({}) < half FP32 KV VRAM ({})",
                gi8.vram_bytes(),
                gfp.vram_bytes()
            );
        }

        // 3. Verify calibration profile collection covers all layers and lm_head
        let cal = cpu_model
            .collect_calibration_profile("mini-llama", &[seq.to_vec()])
            .unwrap();
        assert_eq!(cal.calibration_tokens, seq.len());
        assert!(cal.get("model.layers.0.self_attn.q_proj.weight").is_some());
        assert!(cal.get("model.layers.1.mlp.down_proj.weight").is_some());
        assert!(cal.get("lm_head.weight").is_some());

        // 4. Verify Layer-by-Layer Streaming BF16 Calibration & Reference Evaluator matches full model!
        let tmp_st = std::env::temp_dir().join("qml_test_streaming_calib.safetensors");
        std::fs::write(&tmp_st, &model_bytes).unwrap();
        let (bf16_archive, _) = forge_safetensors_to_qmf(
            Cursor::new(&model_bytes),
            "mini-llama-bf16",
            "synthetic",
            "llama",
            &TransformStrategy::Bf16,
            &budget,
            77,
        )
        .unwrap();
        let bf16_model = QCoreModel::from_qmf(&bf16_archive, cfg.clone()).unwrap();
        let mut ref_kv = KvCache::new(cfg.num_layers);
        let mut expected_logits = Vec::new();
        for (pos, &tok) in seq.iter().take(seq.len() - 1).enumerate() {
            expected_logits.push(bf16_model.forward_token(tok, pos, &mut ref_kv).unwrap());
        }
        let streamed = stream_calibrate_and_reference(
            &tmp_st,
            "mini-llama-stream",
            &cfg,
            &[seq.to_vec()],
            &[seq.to_vec()],
            DEFAULT_HESSIAN_BLOCK_SIZE,
            true,
            &budget,
            |_, _, _| {},
        )
        .unwrap();
        let _ = std::fs::remove_file(&tmp_st);
        assert_eq!(streamed.calibration.calibration_tokens, seq.len());
        assert!(
            streamed
                .calibration
                .get("model.layers.0.self_attn.q_proj.weight")
                .is_some()
        );
        assert_eq!(streamed.eval_logits[0].len(), expected_logits.len());
        let mut max_stream_diff = 0.0_f64;
        for (a_vec, b_vec) in expected_logits.iter().zip(&streamed.eval_logits[0]) {
            for (&a, &b) in a_vec.iter().zip(b_vec) {
                max_stream_diff = max_stream_diff.max((a - b).abs());
            }
        }
        assert!(
            max_stream_diff < 5e-2,
            "Streaming BF16 evaluator diverged from full BF16 QCoreModel: max_diff={max_stream_diff:.6}"
        );
    }
}

#[cfg(test)]
mod aegis_projection_tests {
    use super::*;
    use std::io::Cursor;
    #[test]
    fn untied_missing_projection_errors_in_memory_reader_and_streaming() {
        let cfg = TransformerConfig {
            vocab_size: 8,
            hidden_size: 8,
            intermediate_size: 16,
            num_layers: 1,
            num_heads: 2,
            num_kv_heads: 2,
            head_dim: None,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            rope_scaling: None,
            max_seq_len: 8,
            tie_word_embeddings: false,
            eos_token_ids: vec![],
            hybrid: None,
        };
        let mut bytes = generate_synthetic_llama_safetensors(&cfg, 2, 7).unwrap();
        let pos = bytes
            .windows(b"lm_head.weight".len())
            .position(|b| b == b"lm_head.weight")
            .unwrap();
        bytes[pos..pos + 14].copy_from_slice(b"no_head.weight");
        let (archive, _) = qml_forge::forge_safetensors_to_qmf(
            Cursor::new(&bytes),
            "test",
            "synthetic",
            "llama",
            &qml_forge::TransformStrategy::Bf16,
            &qml_model::PayloadBudget::default(),
            42,
        )
        .unwrap();
        assert!(QCoreModel::from_qmf(&archive, cfg.clone()).is_err());
        let mut encoded = Vec::new();
        archive.write_to(&mut encoded).unwrap();
        let mut reader =
            QmfFileReader::open(Cursor::new(encoded), &qml_format::v1::QmfBudget::default())
                .unwrap();
        assert!(QCoreModel::from_qmf_reader(&mut reader, cfg.clone()).is_err());
        // Corrupt just the head blob; lazy loading must propagate its CRC error.
        let valid_bytes = generate_synthetic_llama_safetensors(&cfg, 2, 7).unwrap();
        let (valid, _) = qml_forge::forge_safetensors_to_qmf(
            Cursor::new(&valid_bytes),
            "test",
            "synthetic",
            "llama",
            &qml_forge::TransformStrategy::Bf16,
            &qml_model::PayloadBudget::default(),
            42,
        )
        .unwrap();
        let mut encoded = Vec::new();
        valid.write_to(&mut encoded).unwrap();
        let manifest_len = u64::from_le_bytes(encoded[8..16].try_into().unwrap()) as usize;
        let head = valid
            .manifest()
            .tensors
            .iter()
            .find(|t| t.name == "lm_head.weight")
            .unwrap();
        if let qml_format::v1::QmfRepresentation::DenseBf16 { data } = &head.representation {
            encoded[32 + manifest_len + data.offset as usize] ^= 1;
        } else {
            panic!("expected BF16 head");
        }
        let mut bad_reader =
            QmfFileReader::open(Cursor::new(encoded), &qml_format::v1::QmfBudget::default())
                .unwrap();
        assert!(QCoreModel::from_qmf_reader(&mut bad_reader, cfg.clone()).is_err());
        let mut tied = cfg.clone();
        tied.tie_word_embeddings = true;
        assert!(QCoreModel::from_qmf(&archive, tied).is_ok());
        let temp = qml_core::publication::stage(std::path::Path::new("test-model")).unwrap();
        std::fs::write(temp.path(), bytes).unwrap();
        let err = stream_calibrate_and_reference(
            temp.path(),
            "test",
            &cfg,
            &[],
            &[vec![0, 1]],
            2,
            false,
            &qml_model::PayloadBudget::default(),
            |_, _, _| {},
        )
        .err()
        .unwrap();
        assert!(err.to_string().contains("lm_head.weight"));
    }

    #[test]
    fn streaming_rejects_nonfinite_output_projection() {
        let cfg = TransformerConfig {
            vocab_size: 8,
            hidden_size: 8,
            intermediate_size: 16,
            num_layers: 1,
            num_heads: 2,
            num_kv_heads: 2,
            head_dim: None,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            rope_scaling: None,
            max_seq_len: 8,
            tie_word_embeddings: false,
            eos_token_ids: vec![],
            hybrid: None,
        };
        let mut bytes = generate_synthetic_llama_safetensors(&cfg, 2, 7).unwrap();
        let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let header: serde_json::Value = serde_json::from_slice(&bytes[8..8 + header_len]).unwrap();
        assert_eq!(header["lm_head.weight"]["dtype"], "F32");
        let offset = header["lm_head.weight"]["data_offsets"][0]
            .as_u64()
            .unwrap() as usize;
        let start = 8 + header_len + offset;
        bytes[start..start + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        let temp =
            qml_core::publication::stage(std::path::Path::new("test-nonfinite-model")).unwrap();
        std::fs::write(temp.path(), bytes).unwrap();
        let error = stream_calibrate_and_reference(
            temp.path(),
            "test",
            &cfg,
            &[],
            &[vec![0, 1]],
            2,
            false,
            &qml_model::PayloadBudget::default(),
            |_, _, _| {},
        )
        .err()
        .unwrap();
        assert!(error.to_string().contains("non-finite"));
    }

    #[test]
    fn session_prefix_reuse_matches_fresh_cpu_and_gpu_full_for_fp32_and_int8_kv() {
        use qml_forge::{TransformStrategy, forge_safetensors_to_qmf};
        use qml_model::PayloadBudget;
        use std::io::Cursor;

        let cfg = TransformerConfig {
            vocab_size: 48,
            hidden_size: 64,
            intermediate_size: 128,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: None,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            rope_scaling: None,
            max_seq_len: 32,
            tie_word_embeddings: false,
            eos_token_ids: vec![],
            hybrid: None,
        };
        let model_bytes = generate_synthetic_llama_safetensors(&cfg, 8, 2026).unwrap();
        let (int2_archive, _) = forge_safetensors_to_qmf(
            Cursor::new(&model_bytes),
            "mini-prefix-parity",
            "synthetic",
            "llama",
            &TransformStrategy::Int2Hadamard {
                group_size: 64,
                hadamard_block: 64,
            },
            &PayloadBudget::default(),
            17,
        )
        .unwrap();

        let cpu = QCoreModel::from_qmf(&int2_archive, cfg.clone()).unwrap();
        let gpu =
            QCoreModel::from_qmf_with_backend(&int2_archive, cfg.clone(), QCoreBackend::GpuFull)
                .unwrap();

        let turn1 = [1, 4, 9, 12];
        let turn2_extended = [1, 4, 9, 12, 7, 19];
        let turn3_diverged = [1, 4, 15, 22];

        for mode in [KvCacheMode::Fp64, KvCacheMode::Int8] {
            let mut cpu_session = SessionKvCache::new(cfg.num_layers, mode);
            let mut gpu_session = SessionKvCache::new(cfg.num_layers, mode);

            for (step, prompt) in [
                turn1.as_slice(),
                turn2_extended.as_slice(),
                turn3_diverged.as_slice(),
            ]
            .into_iter()
            .enumerate()
            {
                let sampling = SamplingParams {
                    temperature: 0.0,
                    seed: 42 + step as u64,
                    ..SamplingParams::default()
                };
                let cpu_reused = cpu
                    .generate_with_session(
                        prompt,
                        4,
                        sampling.clone(),
                        None,
                        &mut cpu_session,
                        || false,
                        |_| true,
                    )
                    .unwrap();
                let gpu_reused = gpu
                    .generate_with_session(
                        prompt,
                        4,
                        sampling.clone(),
                        None,
                        &mut gpu_session,
                        || false,
                        |_| true,
                    )
                    .unwrap();
                let mut fresh_gpu = SessionKvCache::new(cfg.num_layers, mode);
                let gpu_fresh = gpu
                    .generate_with_session(
                        prompt,
                        4,
                        sampling,
                        None,
                        &mut fresh_gpu,
                        || false,
                        |_| true,
                    )
                    .unwrap();

                assert_eq!(
                    cpu_reused.generated_tokens, gpu_reused.generated_tokens,
                    "CPU vs GpuFull prefix-reuse tokens differed at turn {step} ({mode:?})"
                );
                assert_eq!(
                    gpu_reused.generated_tokens, gpu_fresh.generated_tokens,
                    "GpuFull prefix-reuse vs fresh tokens differed at turn {step} ({mode:?})"
                );
            }
        }
    }

    #[test]
    fn context_limit_override_and_vram_auto_budgeting_work_for_8gb_gpu() {
        let cfg = TransformerConfig {
            vocab_size: 152_064,
            hidden_size: 5120,
            intermediate_size: 13_824,
            num_layers: 48,
            num_heads: 40,
            num_kv_heads: 8,
            head_dim: None,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            rope_scaling: None,
            max_seq_len: 32_768,
            tie_word_embeddings: false,
            eos_token_ids: vec![],
            hybrid: None,
        };
        // 3.14 GiB weights -> plenty of headroom for 8192 INT8 KV (~790 MiB) in 6.75 GiB budget.
        let ctx_3g = cfg.resolve_context_limit(3_376_000_000, QCoreLoadOptions::default());
        assert_eq!(ctx_3g, 8192);
        // 5.85 GiB weights -> only fits 2048 INT8 KV safely within 6.75 GiB budget.
        let ctx_6g = cfg.resolve_context_limit(6_280_000_000, QCoreLoadOptions::default());
        assert_eq!(ctx_6g, 2048);
        // Explicit override always honored verbatim.
        let ctx_explicit = cfg.resolve_context_limit(
            3_376_000_000,
            QCoreLoadOptions {
                context_limit_override: Some(4096),
                vram_budget_bytes: None,
                ..QCoreLoadOptions::default()
            },
        );
        assert_eq!(ctx_explicit, 4096);
    }

    fn build_synthetic_causal_safetensors(cfg: &TransformerConfig, with_qk_norm: bool) -> Vec<u8> {
        let h = cfg.hidden_size;
        let hd = cfg.head_dim();
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.num_kv_heads * hd;
        let inter = cfg.intermediate_size;
        let v = cfg.vocab_size;

        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut fill_vec = |n: usize, scale: f32, bias: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed ^= seed >> 12;
                    seed ^= seed << 25;
                    seed ^= seed >> 27;
                    let u =
                        ((seed.wrapping_mul(0x2545_F491_4F6C_DD1D)) >> 40) as f32 / 16_777_216.0;
                    bias + (u * 2.0 - 1.0) * scale
                })
                .collect()
        };

        tensors.push((
            "model.embed_tokens.weight".to_owned(),
            vec![v, h],
            fill_vec(v * h, 0.25, 0.0),
        ));
        for l in 0..cfg.num_layers {
            tensors.push((
                format!("model.layers.{l}.input_layernorm.weight"),
                vec![h],
                fill_vec(h, 0.15, 1.0),
            ));
            tensors.push((
                format!("model.layers.{l}.self_attn.q_proj.weight"),
                vec![q_dim, h],
                fill_vec(q_dim * h, 0.18, 0.0),
            ));
            if with_qk_norm {
                tensors.push((
                    format!("model.layers.{l}.self_attn.q_norm.weight"),
                    vec![hd],
                    fill_vec(hd, 0.3, 1.1),
                ));
            }
            tensors.push((
                format!("model.layers.{l}.self_attn.k_proj.weight"),
                vec![kv_dim, h],
                fill_vec(kv_dim * h, 0.18, 0.0),
            ));
            if with_qk_norm {
                tensors.push((
                    format!("model.layers.{l}.self_attn.k_norm.weight"),
                    vec![hd],
                    fill_vec(hd, 0.3, 0.9),
                ));
            }
            tensors.push((
                format!("model.layers.{l}.self_attn.v_proj.weight"),
                vec![kv_dim, h],
                fill_vec(kv_dim * h, 0.18, 0.0),
            ));
            tensors.push((
                format!("model.layers.{l}.self_attn.o_proj.weight"),
                vec![h, q_dim],
                fill_vec(h * q_dim, 0.18, 0.0),
            ));
            tensors.push((
                format!("model.layers.{l}.post_attention_layernorm.weight"),
                vec![h],
                fill_vec(h, 0.15, 1.0),
            ));
            tensors.push((
                format!("model.layers.{l}.mlp.gate_proj.weight"),
                vec![inter, h],
                fill_vec(inter * h, 0.18, 0.0),
            ));
            tensors.push((
                format!("model.layers.{l}.mlp.up_proj.weight"),
                vec![inter, h],
                fill_vec(inter * h, 0.18, 0.0),
            ));
            tensors.push((
                format!("model.layers.{l}.mlp.down_proj.weight"),
                vec![h, inter],
                fill_vec(h * inter, 0.18, 0.0),
            ));
        }
        tensors.push((
            "model.norm.weight".to_owned(),
            vec![h],
            fill_vec(h, 0.1, 1.0),
        ));
        tensors.push((
            "lm_head.weight".to_owned(),
            vec![v, h],
            fill_vec(v * h, 0.2, 0.0),
        ));

        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        for (name, shape, data) in &tensors {
            let byte_len = data.len() * 4;
            header.insert(
                name.clone(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [offset, offset + byte_len]
                }),
            );
            offset += byte_len;
        }
        let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        while !header_bytes.len().is_multiple_of(8) {
            header_bytes.push(b' ');
        }
        let mut out = Vec::with_capacity(8 + header_bytes.len() + offset);
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        for (_, _, data) in &tensors {
            for &val in data {
                out.extend_from_slice(&val.to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn qwen3_explicit_head_dim_and_qk_norm_gpu_full_matches_cpu() {
        use qml_forge::{TransformStrategy, forge_safetensors_to_qmf};
        use qml_model::PayloadBudget;
        use std::io::Cursor;

        let hf_cfg = serde_json::json!({
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "vocab_size": 32,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "hidden_act": "silu",
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1_000_000.0,
            "tie_word_embeddings": false
        });
        let cfg =
            TransformerConfig::from_hf_config_bytes(&serde_json::to_vec(&hf_cfg).unwrap()).unwrap();
        assert_eq!(cfg.head_dim(), 16);
        assert_eq!(cfg.q_dim(), 64);

        let st_bytes = build_synthetic_causal_safetensors(&cfg, true);
        let (archive, _) = forge_safetensors_to_qmf(
            Cursor::new(&st_bytes),
            "mini-qwen3",
            "MIT",
            "qwen3",
            &TransformStrategy::Fp16,
            &PayloadBudget::default(),
            42,
        )
        .unwrap();

        let cpu = QCoreModel::from_qmf(&archive, cfg.clone()).unwrap();
        let gpu = QCoreModel::from_qmf_with_backend(&archive, cfg.clone(), QCoreBackend::GpuFull)
            .unwrap();
        if gpu.backend_stats().gpu_adapter.is_some() {
            assert_eq!(gpu.gpu_layers(), 2);
        }

        for kv_mode in [KvCacheMode::Fp64, KvCacheMode::Int8] {
            let mut cpu_kv = KvCache::with_mode(cfg.num_layers, kv_mode);
            let mut gpu_kv = KvCache::with_mode(cfg.num_layers, kv_mode);
            let limit = match kv_mode {
                KvCacheMode::Fp64 => 1e-3,
                KvCacheMode::Int8 => 1.5e-2,
            };
            for (pos, &tok) in [1usize, 7, 15, 22].iter().enumerate() {
                let c_logits = cpu.forward_token(tok, pos, &mut cpu_kv).unwrap();
                let g_logits = gpu.forward_token(tok, pos, &mut gpu_kv).unwrap();
                let mse: f64 = c_logits
                    .iter()
                    .zip(&g_logits)
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>()
                    / c_logits.len() as f64;
                let rmse = mse.sqrt();
                assert!(
                    rmse < limit,
                    "Qwen3 CPU vs GPU RMSE too high ({kv_mode:?}): {rmse} (limit {limit})"
                );
            }
        }
    }

    #[test]
    fn mistral_explicit_head_dim_without_qk_norm_gpu_full_matches_cpu() {
        use qml_forge::{TransformStrategy, forge_safetensors_to_qmf};
        use qml_model::PayloadBudget;
        use std::io::Cursor;

        // Mirrors Mistral-Small-24B where q_dim (num_heads * head_dim) < hidden_size and qk_norm is absent.
        let hf_cfg = serde_json::json!({
            "model_type": "mistral",
            "architectures": ["MistralForCausalLM"],
            "vocab_size": 32,
            "hidden_size": 48,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "hidden_act": "silu",
            "max_position_embeddings": 128,
            "rms_norm_eps": 1e-5,
            "rope_theta": 100_000_000.0,
            "sliding_window": null,
            "tie_word_embeddings": false
        });
        let cfg =
            TransformerConfig::from_hf_config_bytes(&serde_json::to_vec(&hf_cfg).unwrap()).unwrap();
        assert_eq!(cfg.head_dim(), 8);
        assert_eq!(cfg.q_dim(), 32);

        let st_bytes = build_synthetic_causal_safetensors(&cfg, false);
        let (archive, _) = forge_safetensors_to_qmf(
            Cursor::new(&st_bytes),
            "mini-mistral",
            "MIT",
            "mistral",
            &TransformStrategy::Fp16,
            &PayloadBudget::default(),
            42,
        )
        .unwrap();

        let cpu = QCoreModel::from_qmf(&archive, cfg.clone()).unwrap();
        let gpu = QCoreModel::from_qmf_with_backend(&archive, cfg.clone(), QCoreBackend::GpuFull)
            .unwrap();
        let mut cpu_kv = KvCache::with_mode(cfg.num_layers, KvCacheMode::Fp64);
        let mut gpu_kv = KvCache::with_mode(cfg.num_layers, KvCacheMode::Fp64);
        for (pos, &tok) in [1usize, 5, 11].iter().enumerate() {
            let c_logits = cpu.forward_token(tok, pos, &mut cpu_kv).unwrap();
            let g_logits = gpu.forward_token(tok, pos, &mut gpu_kv).unwrap();
            let mse: f64 = c_logits
                .iter()
                .zip(&g_logits)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                / c_logits.len() as f64;
            assert!(mse.sqrt() < 1e-3, "Mistral RMSE: {}", mse.sqrt());
        }
    }

    #[test]
    fn llama3_and_yarn_rope_cpu_gpu_full_fp32_int8_and_prefix_decode_parity() {
        use qml_forge::{TransformStrategy, forge_safetensors_to_qmf};
        use qml_model::PayloadBudget;
        use std::io::Cursor;

        let cases = [
            (
                "llama3-scaled",
                "llama",
                false,
                serde_json::json!({
                    "model_type": "llama",
                    "architectures": ["LlamaForCausalLM"],
                    "vocab_size": 32,
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "max_position_embeddings": 128,
                    "rms_norm_eps": 1e-5,
                    "rope_theta": 500_000.0,
                    "rope_scaling": {
                        "rope_type": "llama3",
                        "factor": 8.0,
                        "low_freq_factor": 1.0,
                        "high_freq_factor": 4.0,
                        "original_max_position_embeddings": 64
                    },
                    "tie_word_embeddings": false
                }),
            ),
            (
                "qwen3-yarn-scaled",
                "qwen3",
                true,
                serde_json::json!({
                    "model_type": "qwen3",
                    "architectures": ["Qwen3ForCausalLM"],
                    "vocab_size": 32,
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 16,
                    "max_position_embeddings": 128,
                    "rms_norm_eps": 1e-6,
                    "rope_theta": 1_000_000.0,
                    "rope_scaling": {
                        "rope_type": "yarn",
                        "factor": 4.0,
                        "original_max_position_embeddings": 32,
                        "attn_factor": 0.8782488562869419
                    },
                    "tie_word_embeddings": false
                }),
            ),
        ];

        for (label, arch, with_qk_norm, hf_cfg) in cases {
            let cfg =
                TransformerConfig::from_hf_config_bytes(&serde_json::to_vec(&hf_cfg).unwrap())
                    .expect(label);
            let st_bytes = build_synthetic_causal_safetensors(&cfg, with_qk_norm);
            let (archive, _) = forge_safetensors_to_qmf(
                Cursor::new(&st_bytes),
                label,
                "MIT",
                arch,
                &TransformStrategy::Fp16,
                &PayloadBudget::default(),
                42,
            )
            .unwrap();

            let cpu = QCoreModel::from_qmf(&archive, cfg.clone()).unwrap();
            let hybrid =
                QCoreModel::from_qmf_with_backend(&archive, cfg.clone(), QCoreBackend::GpuHybrid)
                    .unwrap();
            let gpu =
                QCoreModel::from_qmf_with_backend(&archive, cfg.clone(), QCoreBackend::GpuFull)
                    .unwrap();

            // Verify streaming BF16 reference logits match CPU resident FP16 reference within FP16 precision.
            let st_path = qml_core::publication::stage(std::path::Path::new(&format!(
                "test-streaming-rope-{label}"
            )))
            .unwrap();
            std::fs::write(st_path.path(), &st_bytes).unwrap();
            let stream_res = stream_calibrate_and_reference(
                st_path.path(),
                arch,
                &cfg,
                &[],
                &[vec![1, 7, 15, 22]],
                32,
                false,
                &PayloadBudget::default(),
                |_, _, _| {},
            )
            .unwrap();
            // Verify streaming F32 reference logits match CPU resident FP16 QMF reference within FP16 weight precision.
            let mut stream_kv = KvCache::with_mode(cfg.num_layers, KvCacheMode::Fp64);
            let stream_tokens = [1usize, 7, 15, 22];
            for (pos, s_logits) in stream_res.eval_logits[0].iter().enumerate() {
                let c_logits = cpu
                    .forward_token(stream_tokens[pos], pos, &mut stream_kv)
                    .unwrap();
                let mse: f64 = c_logits
                    .iter()
                    .zip(s_logits)
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>()
                    / c_logits.len() as f64;
                assert!(
                    mse.sqrt() < 1e-2,
                    "{label} streaming vs resident RMSE at pos={pos}: {}",
                    mse.sqrt()
                );
            }

            // Verify scaled RoPE actually diverges from unscaled at non-zero positions.
            let mut unscaled_cfg = cfg.clone();
            unscaled_cfg.rope_scaling = None;
            let cpu_unscaled = QCoreModel::from_qmf(&archive, unscaled_cfg).unwrap();
            let mut kv_s = KvCache::with_mode(cfg.num_layers, KvCacheMode::Fp64);
            let mut kv_u = KvCache::with_mode(cfg.num_layers, KvCacheMode::Fp64);
            let _ = cpu.forward_token(1, 0, &mut kv_s).unwrap();
            let _ = cpu_unscaled.forward_token(1, 0, &mut kv_u).unwrap();
            let l_s = cpu.forward_token(7, 1, &mut kv_s).unwrap();
            let l_u = cpu_unscaled.forward_token(7, 1, &mut kv_u).unwrap();
            let diff_unscaled: f64 = l_s
                .iter()
                .zip(&l_u)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            assert!(
                diff_unscaled > 1e-4,
                "{label}: scaled RoPE did not change non-zero position logits (max_diff={diff_unscaled})"
            );

            // Verify CPU vs GpuHybrid vs GpuFull across short & extended context steps and FP32/INT8 KV caches.
            for kv_mode in [KvCacheMode::Fp64, KvCacheMode::Int8] {
                let mut cpu_kv = KvCache::with_mode(cfg.num_layers, kv_mode);
                let mut hyb_kv = KvCache::with_mode(cfg.num_layers, kv_mode);
                let mut gpu_kv = KvCache::with_mode(cfg.num_layers, kv_mode);
                let limit = match kv_mode {
                    KvCacheMode::Fp64 => 1e-3,
                    KvCacheMode::Int8 => 2e-2,
                };
                let mut last_gpu = Vec::new();
                for (pos, &tok) in [1usize, 7, 15, 22, 3, 19].iter().enumerate() {
                    let c_logits = cpu.forward_token(tok, pos, &mut cpu_kv).unwrap();
                    let h_logits = hybrid.forward_token(tok, pos, &mut hyb_kv).unwrap();
                    let g_logits = gpu.forward_token(tok, pos, &mut gpu_kv).unwrap();
                    for (bname, b_logits) in [("GpuHybrid", &h_logits), ("GpuFull", &g_logits)] {
                        let mse: f64 = c_logits
                            .iter()
                            .zip(b_logits)
                            .map(|(a, b)| (a - b).powi(2))
                            .sum::<f64>()
                            / c_logits.len() as f64;
                        assert!(
                            mse.sqrt() < limit,
                            "{label} CPU vs {bname} RMSE ({kv_mode:?}) at pos={pos}: {}",
                            mse.sqrt()
                        );
                    }
                    last_gpu = g_logits;
                }

                // Prefix reuse parity: truncate to 4 tokens and re-evaluate pos=4,5.
                gpu_kv.truncate(4);
                let _ = gpu.forward_token(3, 4, &mut gpu_kv).unwrap();
                let resumed = gpu.forward_token(19, 5, &mut gpu_kv).unwrap();
                let prefix_mse: f64 = last_gpu
                    .iter()
                    .zip(&resumed)
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>()
                    / last_gpu.len() as f64;
                assert!(
                    prefix_mse.sqrt() < 1e-5,
                    "{label} GPU prefix-reuse divergence ({kv_mode:?}): {}",
                    prefix_mse.sqrt()
                );
            }
        }
    }

    #[test]
    fn gpu_split_residency_prefix_plus_cpu_tail_matches_pure_cpu() {
        use qml_forge::{TransformStrategy, forge_safetensors_to_qmf};
        use qml_model::PayloadBudget;
        use std::io::Cursor;

        let cfg = TransformerConfig {
            vocab_size: 48,
            hidden_size: 64,
            intermediate_size: 128,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: None,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            rope_scaling: None,
            max_seq_len: 32,
            tie_word_embeddings: false,
            eos_token_ids: vec![],
            hybrid: None,
        };
        let model_bytes = generate_synthetic_llama_safetensors(&cfg, 8, 777).unwrap();
        let (int2_archive, _) = forge_safetensors_to_qmf(
            Cursor::new(&model_bytes),
            "mini-split",
            "MIT",
            "llama",
            &TransformStrategy::Int2Hadamard {
                group_size: 64,
                hadamard_block: 64,
            },
            &PayloadBudget::default(),
            42,
        )
        .unwrap();

        let cpu = QCoreModel::from_qmf(&int2_archive, cfg.clone()).unwrap();
        let full =
            QCoreModel::from_qmf_with_backend(&int2_archive, cfg.clone(), QCoreBackend::GpuFull)
                .unwrap();
        if full.backend_stats().gpu_adapter.is_none() {
            return;
        }
        assert_eq!(full.gpu_layers(), 2);

        // Find a weight budget that lands Layer 0 on GPU and Layer 1 + lm_head on CPU.
        let total_vram = full.backend_stats().vram_weight_bytes;
        let mut split_opt: Option<QCoreModel> = None;
        for num in 1..=15u64 {
            let trial_budget = (total_vram * num) / 16 + 4096;
            let candidate = QCoreModel::from_qmf_with_options(
                &int2_archive,
                cfg.clone(),
                QCoreBackend::Auto,
                QCoreLoadOptions {
                    context_limit_override: None,
                    vram_budget_bytes: Some(trial_budget),
                    ..QCoreLoadOptions::default()
                },
            )
            .unwrap();
            if candidate.gpu_layers() == 1 {
                split_opt = Some(candidate);
                break;
            }
        }
        let split = split_opt.expect("expected budget point yielding 1/2 Split-Resident layers");
        assert!(
            split
                .backend_stats()
                .backend
                .contains("WGPU Split-Resident (1/2)"),
            "unexpected backend tag: {}",
            split.backend_stats().backend
        );

        for kv_mode in [KvCacheMode::Fp64, KvCacheMode::Int8] {
            let mut cpu_kv = KvCache::with_mode(cfg.num_layers, kv_mode);
            let mut split_kv = KvCache::with_mode(cfg.num_layers, kv_mode);
            let limit = match kv_mode {
                KvCacheMode::Fp64 => 1e-3,
                KvCacheMode::Int8 => 1.5e-2,
            };
            for (pos, &tok) in [2usize, 9, 14, 31].iter().enumerate() {
                let c_logits = cpu.forward_token(tok, pos, &mut cpu_kv).unwrap();
                let s_logits = split.forward_token(tok, pos, &mut split_kv).unwrap();
                let mse: f64 = c_logits
                    .iter()
                    .zip(&s_logits)
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>()
                    / c_logits.len() as f64;
                assert!(
                    mse.sqrt() < limit,
                    "Split vs CPU RMSE too high ({kv_mode:?}): {} (limit {limit})",
                    mse.sqrt()
                );
            }
        }

        let mut cpu_sess = SessionKvCache::new(cfg.num_layers, KvCacheMode::Int8);
        let mut split_sess = SessionKvCache::new(cfg.num_layers, KvCacheMode::Int8);
        let sampling = SamplingParams {
            temperature: 0.0,
            seed: 42,
            ..SamplingParams::default()
        };
        for prompt in [&[2usize, 9, 14][..], &[2, 9, 14, 31], &[2, 9, 5, 19]] {
            let c_res = cpu
                .generate_with_session(
                    prompt,
                    4,
                    sampling.clone(),
                    None,
                    &mut cpu_sess,
                    || false,
                    |_| true,
                )
                .unwrap();
            let s_res = split
                .generate_with_session(
                    prompt,
                    4,
                    sampling.clone(),
                    None,
                    &mut split_sess,
                    || false,
                    |_| true,
                )
                .unwrap();
            assert_eq!(c_res.generated_tokens, s_res.generated_tokens);
        }
    }
}

#[cfg(test)]
mod chimera_tests {
    use super::*;

    #[test]
    fn admits_liquid_lfm2_lfm3_and_lfm2_moe_configs() {
        let lfm2_cfg = br#"{
          "architectures": ["Lfm2ForCausalLM"],
          "block_auto_adjust_ff_dim": true,
          "block_dim": 1024,
          "block_ff_dim": 6656,
          "block_ffn_dim_multiplier": 1.0,
          "block_mlp_init_scale": 1.0,
          "block_multiple_of": 256,
          "block_norm_eps": 1e-05,
          "block_out_init_scale": 1.0,
          "block_use_swiglu": true,
          "block_use_xavier_init": true,
          "conv_L_cache": 3,
          "conv_bias": false,
          "conv_dim": 1024,
          "conv_use_xavier_init": true,
          "hidden_size": 1024,
          "intermediate_size": 6656,
          "layer_types": ["conv", "conv", "full_attention"],
          "max_position_embeddings": 128000,
          "model_type": "lfm2",
          "norm_eps": 1e-05,
          "num_attention_heads": 16,
          "num_heads": 16,
          "num_hidden_layers": 3,
          "num_key_value_heads": 8,
          "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "default"},
          "tie_embedding": true,
          "use_pos_enc": true,
          "vocab_size": 65536
        }"#;
        let parsed = TransformerConfig::from_hf_config_bytes(lfm2_cfg).unwrap();
        assert_eq!(parsed.family(), ArchitectureFamily::Lfm2);
        assert_eq!(parsed.intermediate_size, 4608);
        assert!(parsed.tie_word_embeddings);
        assert!(parsed.has_conv_layers());

        let lfm3_cfg = br#"{
          "architectures": ["Lfm3ForCausalLM"],
          "auto_map": {"AutoModelForCausalLM": "modeling_lfm3.Lfm3ForCausalLM"},
          "conv_L_cache": 7,
          "conv_bias": false,
          "head_dim": 128,
          "hidden_size": 2048,
          "intermediate_size": 7680,
          "layer_types": ["conv", "full_attention", "sliding_attention"],
          "max_position_embeddings": 262144,
          "model_type": "lfm3",
          "norm_eps": 1e-05,
          "num_attention_heads": 16,
          "num_hidden_layers": 3,
          "num_key_value_heads": 4,
          "rope_parameters": {
            "full_attention": {"partial_rotary_factor": 0.5, "rope_theta": 1000000.0, "rope_type": "default"},
            "sliding_attention": {"rope_theta": 10000, "rope_type": "default"}
          },
          "sliding_window": 256,
          "tie_word_embeddings": true,
          "use_sandwich_norm": true,
          "vocab_size": 128000
        }"#;
        let p3 = TransformerConfig::from_hf_config_bytes(lfm3_cfg).unwrap();
        assert_eq!(p3.family(), ArchitectureFamily::Lfm3);
        let hyb3 = p3.hybrid.as_ref().unwrap();
        assert_eq!(hyb3.conv_l_cache, 7);
        assert_eq!(hyb3.sliding_window, Some(256));
        assert!(hyb3.use_sandwich_norm);
        assert!(hyb3.has_attn_output_gate);
        assert_eq!(hyb3.full_attn_partial_rotary_factor, Some(0.5));
        assert_eq!(hyb3.sliding_attn_rope_theta, Some(10000.0));

        let moe_cfg = br#"{
          "architectures": ["Lfm2MoeForCausalLM"],
          "conv_L_cache": 3,
          "conv_bias": false,
          "hidden_size": 2048,
          "intermediate_size": 11776,
          "layer_types": ["conv", "conv", "full_attention"],
          "max_position_embeddings": 131072,
          "model_type": "lfm2_moe",
          "moe_intermediate_size": 1536,
          "norm_eps": 1e-05,
          "norm_topk_prob": true,
          "num_attention_heads": 32,
          "num_dense_layers": 2,
          "num_experts": 64,
          "num_experts_per_tok": 4,
          "num_hidden_layers": 3,
          "num_key_value_heads": 8,
          "rope_parameters": {"rope_theta": 10000000.0, "rope_type": "default"},
          "routed_scaling_factor": 1.0,
          "tie_word_embeddings": true,
          "use_expert_bias": true,
          "vocab_size": 128000
        }"#;
        let pm = TransformerConfig::from_hf_config_bytes(moe_cfg).unwrap();
        assert_eq!(pm.family(), ArchitectureFamily::Lfm2Moe);
        let hm = pm.hybrid.as_ref().unwrap();
        assert_eq!(hm.num_experts, 64);
        assert_eq!(hm.num_experts_per_tok, 4);
        assert_eq!(hm.moe_intermediate_size, 1536);
        assert!(hm.use_expert_bias && hm.norm_topk_prob);
    }

    #[test]
    fn partial_rope_leaves_trailing_pairs_unrotated() {
        let mut head = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        // dim=8, partial=0.5 => rope_angles = 2: rotates pairs (0,4) and (1,5), leaves (2,6) and (3,7) untouched
        apply_rope_partial(&mut head, 5, 10_000.0, Some(0.5));
        assert!((head[2] - 3.0).abs() < 1e-12);
        assert!((head[3] - 4.0).abs() < 1e-12);
        assert!((head[6] - 7.0).abs() < 1e-12);
        assert!((head[7] - 8.0).abs() < 1e-12);
        assert!((head[0] - 1.0).abs() > 1e-6);
    }

    #[test]
    fn short_conv_causal_step_matches_sliding_depthwise_conv1d() {
        // hidden_size=2, K=3; channel 0 weights=[10, 20, 30], channel 1 weights=[1, 2, 3]
        let kernel = [10.0, 20.0, 30.0, 1.0, 2.0, 3.0];
        let mut state = Vec::new();
        // Token 0: B=[1,2], C=[1,1], x=[2,3] => u=[2, 6]; conv_out=[2*30, 6*3]=[60, 18]
        let y0 = short_conv_causal_step(
            &[1.0, 2.0, 1.0, 1.0, 2.0, 3.0],
            &kernel,
            3,
            None,
            2,
            &mut state,
        )
        .unwrap();
        assert!((y0[0] - 60.0).abs() < 1e-12 && (y0[1] - 18.0).abs() < 1e-12);
        // Token 1: B=[1,1], C=[2,0.5], x=[1,1] => u=[1, 1]; win0=[0,2,1], win1=[0,6,1] => conv=[70, 15], y=[140, 7.5]
        let y1 = short_conv_causal_step(
            &[1.0, 1.0, 2.0, 0.5, 1.0, 1.0],
            &kernel,
            3,
            None,
            2,
            &mut state,
        )
        .unwrap();
        assert!((y1[0] - 140.0).abs() < 1e-12 && (y1[1] - 7.5).abs() < 1e-12);
    }

    #[test]
    fn moe_layer_routes_topk_and_skips_inactive_experts_in_qcore() {
        let cfg_json = r#"{
          "architectures": ["Lfm2MoeForCausalLM"],
          "model_type": "lfm2_moe",
          "vocab_size": 8,
          "hidden_size": 2,
          "intermediate_size": 4,
          "moe_intermediate_size": 4,
          "num_hidden_layers": 2,
          "num_dense_layers": 1,
          "num_experts": 4,
          "num_experts_per_tok": 2,
          "num_attention_heads": 1,
          "num_key_value_heads": 1,
          "norm_eps": 1e-5,
          "conv_L_cache": 2,
          "conv_bias": false,
          "norm_topk_prob": true,
          "use_expert_bias": true,
          "routed_scaling_factor": 1.0,
          "tie_word_embeddings": true,
          "layer_types": ["conv", "full_attention"]
        }"#;
        let cfg = TransformerConfig::from_hf_config_bytes(cfg_json.as_bytes()).unwrap();

        let mut b = qml_format::QmfV1Builder::new(
            "tiny-moe",
            "safetensors",
            "Apache-2.0",
            "lfm2_moe",
            "bf16",
            7,
        );
        let add_bf16_2d =
            |b: &mut qml_format::QmfV1Builder, name: &str, r: usize, c: usize, val: f64| {
                let m = qml_core::DenseMatrix::from_flat(r, c, vec![val; r * c]).unwrap();
                b.add_bf16(name, &qml_quant::Bf16Matrix::quantize(&m))
                    .unwrap();
            };
        let add_1d = |b: &mut qml_format::QmfV1Builder, name: &str, data: Vec<f32>| {
            b.add_dense_f32(name, vec![data.len()], &data).unwrap();
        };
        add_bf16_2d(&mut b, "model.embed_tokens.weight", 8, 2, 0.25);
        add_1d(&mut b, "model.embedding_norm.weight", vec![1.0; 2]);
        // Layer 0 (conv + dense)
        add_1d(&mut b, "model.layers.0.operator_norm.weight", vec![1.0; 2]);
        add_bf16_2d(&mut b, "model.layers.0.conv.in_proj.weight", 6, 2, 0.1);
        add_1d(&mut b, "model.layers.0.conv.conv.weight", vec![0.5; 4]);
        add_bf16_2d(&mut b, "model.layers.0.conv.out_proj.weight", 2, 2, 0.1);
        add_1d(&mut b, "model.layers.0.ffn_norm.weight", vec![1.0; 2]);
        add_bf16_2d(&mut b, "model.layers.0.feed_forward.w1.weight", 4, 2, 0.1);
        add_bf16_2d(&mut b, "model.layers.0.feed_forward.w2.weight", 2, 4, 0.1);
        add_bf16_2d(&mut b, "model.layers.0.feed_forward.w3.weight", 4, 2, 0.1);
        // Layer 1 (full_attention + MoE 4 experts top-2)
        add_1d(&mut b, "model.layers.1.operator_norm.weight", vec![1.0; 2]);
        add_bf16_2d(&mut b, "model.layers.1.self_attn.q_proj.weight", 2, 2, 0.1);
        add_bf16_2d(&mut b, "model.layers.1.self_attn.k_proj.weight", 2, 2, 0.1);
        add_bf16_2d(&mut b, "model.layers.1.self_attn.v_proj.weight", 2, 2, 0.1);
        add_bf16_2d(
            &mut b,
            "model.layers.1.self_attn.out_proj.weight",
            2,
            2,
            0.1,
        );
        add_1d(
            &mut b,
            "model.layers.1.self_attn.q_layernorm.weight",
            vec![1.0; 2],
        );
        add_1d(
            &mut b,
            "model.layers.1.self_attn.k_layernorm.weight",
            vec![1.0; 2],
        );
        add_1d(&mut b, "model.layers.1.ffn_norm.weight", vec![1.0; 2]);
        add_bf16_2d(&mut b, "model.layers.1.feed_forward.gate.weight", 4, 2, 0.2);
        add_1d(
            &mut b,
            "model.layers.1.feed_forward.expert_bias",
            vec![0.0, 0.5, 1.0, -0.5],
        );
        for e in 0..4 {
            add_bf16_2d(
                &mut b,
                &format!("model.layers.1.feed_forward.experts.{e}.w1.weight"),
                4,
                2,
                0.1,
            );
            add_bf16_2d(
                &mut b,
                &format!("model.layers.1.feed_forward.experts.{e}.w2.weight"),
                2,
                4,
                0.1,
            );
            add_bf16_2d(
                &mut b,
                &format!("model.layers.1.feed_forward.experts.{e}.w3.weight"),
                4,
                2,
                0.1,
            );
        }

        let ar = b.build().unwrap();
        let model = QCoreModel::from_qmf_with_backend(&ar, cfg, QCoreBackend::Cpu).unwrap();
        let mut kv = KvCache::new(2);
        let logits = model.forward_token(1, 0, &mut kv).unwrap();
        assert_eq!(logits.len(), 8);
        let tel = model.sparse_telemetry();
        assert_eq!(tel.token_forwards, 1);
        assert_eq!(tel.routing_steps, 1);
        assert_eq!(tel.experts_evaluated, 2);
        assert_eq!(tel.experts_skipped, 2);
        assert!(tel.active_parameters_per_token < tel.total_parameters);
    }

    #[test]
    fn text_only_qmf_scope_skips_vision_tower_and_runs_forward_pass() {
        let raw = r#"{
          "architectures": ["Lfm3VlForConditionalGeneration"],
          "model_type": "lfm3_vl",
          "downsample_factor": 2,
          "image_token_id": 15,
          "vision_start_token_id": 13,
          "vision_end_token_id": 14,
          "projector_bias": true,
          "projector_hidden_act": "gelu",
          "projector_hidden_size": 16,
          "projector_layer_norm_eps": 1e-6,
          "tie_word_embeddings": true,
          "text_config": {
            "model_type": "lfm3",
            "vocab_size": 16,
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 4,
            "conv_L_cache": 3,
            "conv_bias": false,
            "layer_types": ["full_attention"],
            "norm_eps": 1e-5,
            "max_position_embeddings": 32,
            "use_sandwich_norm": true,
            "rope_parameters": {
              "full_attention": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5}
            }
          },
          "vision_config": {
            "model_type": "lfm3_vl_vision",
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "layer_types": ["full_attention"],
            "patch_size": 4,
            "temporal_patch_size": 2,
            "in_channels": 3,
            "spatial_merge_size": 2,
            "conv_kernel_size": 3,
            "norm_eps": 1e-5,
            "rope_parameters": {"rope_type": "axial", "rope_theta": 10000.0}
          }
        }"#;
        let cfg = TransformerConfig::from_hf_config_bytes(raw.as_bytes()).unwrap();
        let make_archive = |text_only_meta: bool| {
            let mut b = qml_format::QmfV1Builder::new(
                "mini-vl-text-only",
                "safetensors",
                "apache-2.0",
                "lfm3_vl",
                "bf16",
                42,
            );
            if text_only_meta {
                b.insert_metadata("model_scope", "text_only");
            }
            let add_bf16 = |b: &mut qml_format::QmfV1Builder,
                            name: &str,
                            rows: usize,
                            cols: usize,
                            val: f64| {
                let m =
                    qml_core::DenseMatrix::from_flat(rows, cols, vec![val; rows * cols]).unwrap();
                b.add_bf16(name, &qml_quant::Bf16Matrix::quantize(&m))
                    .unwrap();
            };
            let add_1d = |b: &mut qml_format::QmfV1Builder, name: &str, len: usize| {
                b.add_dense_f32(name, vec![len], &vec![1.0f32; len])
                    .unwrap();
            };
            add_bf16(
                &mut b,
                "model.language_model.embed_tokens.weight",
                16,
                8,
                0.05,
            );
            add_1d(
                &mut b,
                "model.language_model.layers.0.operator_norm.weight",
                8,
            );
            add_1d(
                &mut b,
                "model.language_model.layers.0.post_operator_norm.weight",
                8,
            );
            add_1d(&mut b, "model.language_model.layers.0.ffn_norm.weight", 8);
            add_1d(
                &mut b,
                "model.language_model.layers.0.post_ffn_norm.weight",
                8,
            );
            add_bf16(
                &mut b,
                "model.language_model.layers.0.self_attn.q_proj.weight",
                8,
                8,
                0.05,
            );
            add_bf16(
                &mut b,
                "model.language_model.layers.0.self_attn.k_proj.weight",
                8,
                8,
                0.05,
            );
            add_bf16(
                &mut b,
                "model.language_model.layers.0.self_attn.v_proj.weight",
                8,
                8,
                0.05,
            );
            add_bf16(
                &mut b,
                "model.language_model.layers.0.self_attn.o_proj.weight",
                8,
                8,
                0.05,
            );
            add_bf16(
                &mut b,
                "model.language_model.layers.0.self_attn.gate_proj.weight",
                2,
                8,
                0.05,
            );
            add_1d(
                &mut b,
                "model.language_model.layers.0.self_attn.q_norm.weight",
                4,
            );
            add_1d(
                &mut b,
                "model.language_model.layers.0.self_attn.k_norm.weight",
                4,
            );
            add_bf16(
                &mut b,
                "model.language_model.layers.0.feed_forward.w1.weight",
                16,
                8,
                0.05,
            );
            add_bf16(
                &mut b,
                "model.language_model.layers.0.feed_forward.w2.weight",
                8,
                16,
                0.05,
            );
            add_bf16(
                &mut b,
                "model.language_model.layers.0.feed_forward.w3.weight",
                16,
                8,
                0.05,
            );
            add_1d(&mut b, "model.language_model.embedding_norm.weight", 8);
            b.build().unwrap()
        };

        // Without text-only metadata or option, loading missing vision tower must fail closed.
        let complete_missing_vision = make_archive(false);
        assert!(QCoreModel::from_qmf(&complete_missing_vision, cfg.clone()).is_err());

        // With text_only load option, missing vision tower is skipped cleanly.
        let via_option = QCoreModel::from_qmf_with_options(
            &complete_missing_vision,
            cfg.clone(),
            QCoreBackend::Cpu,
            QCoreLoadOptions {
                text_only: true,
                ..QCoreLoadOptions::default()
            },
        )
        .unwrap();
        assert!(via_option.vision_tower().is_none());

        // With `model_scope = "text_only"` metadata, default load skips vision tower automatically.
        let text_only_ar = make_archive(true);
        let via_meta = QCoreModel::from_qmf(&text_only_ar, cfg).unwrap();
        assert!(via_meta.vision_tower().is_none());
        let mut kv = KvCache::new(1);
        let logits = via_meta.forward_token(1, 0, &mut kv).unwrap();
        assert_eq!(logits.len(), 16);

        // Requesting multimodal generation on a text-only model must fail closed clearly.
        let err = via_meta
            .generate_multimodal(
                (&[1usize], &[]),
                SamplingParams::default(),
                4,
                None,
                KvCacheMode::Fp64,
                |_| true,
            )
            .unwrap_err();
        assert!(err.to_string().contains("vision tower"));
    }

    #[test]
    fn generation_stops_on_secondary_eos_token_ids_from_config_or_sampling() {
        use qml_forge::{TransformStrategy, forge_safetensors_to_qmf};
        use qml_model::PayloadBudget;
        use std::io::Cursor;

        let base_cfg = TransformerConfig {
            vocab_size: 16,
            hidden_size: 16,
            intermediate_size: 32,
            num_layers: 1,
            num_heads: 2,
            num_kv_heads: 2,
            head_dim: None,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            rope_scaling: None,
            max_seq_len: 16,
            tie_word_embeddings: false,
            eos_token_ids: vec![],
            hybrid: None,
        };
        let st_bytes = generate_synthetic_llama_safetensors(&base_cfg, 2, 77).unwrap();
        let (archive, _) = forge_safetensors_to_qmf(
            Cursor::new(&st_bytes),
            "multi-eos-synth",
            "MIT",
            "llama",
            &TransformStrategy::Fp16,
            &PayloadBudget::default(),
            42,
        )
        .unwrap();
        let cpu = QCoreModel::from_qmf(&archive, base_cfg.clone()).unwrap();
        let mut s_probe = SessionKvCache::new(1, KvCacheMode::Fp64);
        let probe = cpu
            .generate_with_session(
                &[1, 2],
                2,
                SamplingParams::default(),
                None,
                &mut s_probe,
                || false,
                |_| true,
            )
            .unwrap();
        let first_tok = probe.generated_tokens[0];
        let mut cfg_multi = base_cfg;
        cfg_multi.eos_token_ids = vec![999, first_tok];
        for backend in [QCoreBackend::Cpu, QCoreBackend::GpuFull] {
            let model =
                QCoreModel::from_qmf_with_backend(&archive, cfg_multi.clone(), backend).unwrap();
            let mut s1 = SessionKvCache::new(1, KvCacheMode::Fp64);
            let res_cfg = model
                .generate_with_session(
                    &[1, 2],
                    4,
                    SamplingParams::default(),
                    Some(998),
                    &mut s1,
                    || false,
                    |_| true,
                )
                .unwrap();
            assert_eq!(res_cfg.generated_tokens, vec![first_tok]);
            assert_eq!(res_cfg.finish_reason, GenerationFinishReason::EosToken);
        }

        let mut s2 = SessionKvCache::new(1, KvCacheMode::Fp64);
        let res_sampling = cpu
            .generate_with_session(
                &[1, 2],
                4,
                SamplingParams {
                    stop_token_ids: vec![first_tok],
                    ..SamplingParams::default()
                },
                None,
                &mut s2,
                || false,
                |_| true,
            )
            .unwrap();
        assert_eq!(res_sampling.generated_tokens, vec![first_tok]);
        assert_eq!(res_sampling.finish_reason, GenerationFinishReason::EosToken);
    }
}
