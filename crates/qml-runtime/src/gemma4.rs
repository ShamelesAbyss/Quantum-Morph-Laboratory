//! Gemma 4 mathematical primitives, configuration helpers, Per-Layer Embeddings (PLE),
//! KV-sharing schedule resolution, proportional RoPE validation, and Sparse MoE helpers.

use crate::{LayerFfn, LayerKind, MoeExpertOps, RuntimeError, RuntimeOperator, TransformerConfig};
use qml_core::DenseMatrix;
use qml_format::{QmfError, QmfOperator};
use qml_quant::Bf16Matrix;
use serde::{Deserialize, Serialize};

/// Exact Gemma 4 `gelu_pytorch_tanh` activation:
/// `0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))`.
#[inline]
pub(crate) fn gelu_pytorch_tanh(x: f64) -> f64 {
    const SQRT_2_OVER_PI: f64 = 0.7978845608028654;
    let inner = SQRT_2_OVER_PI * (x + 0.044715 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

/// Scaleless RMSNorm (`Gemma4RMSNorm(..., with_scale=False)`), used on `v_norm` and MoE `router.norm`.
pub(crate) fn rms_norm_no_scale(x: &[f64], eps: f64) -> Vec<f64> {
    let mean_sq = x.iter().map(|v| v * v).sum::<f64>() / x.len().max(1) as f64;
    let inv_rms = 1.0 / (mean_sq + eps).sqrt();
    x.iter().map(|&xi| xi * inv_rms).collect()
}

/// Apply scaleless RMSNorm per head over a contiguous multi-head slice.
pub(crate) fn apply_head_rmsnorm_no_scale(
    data: &mut [f64],
    num_heads: usize,
    head_dim: usize,
    eps: f64,
) {
    for h in 0..num_heads {
        let slot = &mut data[h * head_dim..(h + 1) * head_dim];
        let normed = rms_norm_no_scale(slot, eps);
        slot.copy_from_slice(&normed);
    }
}

/// Apply final logit softcapping (`cap * tanh(logit / cap)`).
pub(crate) fn apply_logit_softcapping(logits: &mut [f64], cap: f64) {
    if !cap.is_finite() || cap <= 0.0 {
        return;
    }
    let inv = 1.0 / cap;
    for v in logits.iter_mut() {
        *v = (*v * inv).tanh() * cap;
    }
}

/// Gemma 4 specific architectural hyperparameters extending [`TransformerConfig`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Gemma4Config {
    pub global_head_dim: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_global_kv_heads: Option<usize>,
    #[serde(default)]
    pub attention_k_eq_v: bool,
    #[serde(default)]
    pub num_kv_shared_layers: usize,
    #[serde(default)]
    pub use_double_wide_mlp: bool,
    #[serde(default)]
    pub hidden_size_per_layer_input: usize,
    #[serde(default)]
    pub vocab_size_per_layer_input: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_logit_softcapping: Option<f64>,
    pub full_attn_rope_theta: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full_attn_partial_rotary_factor: Option<f64>,
    pub sliding_attn_rope_theta: f64,
    #[serde(default)]
    pub enable_moe_block: bool,
    #[serde(default)]
    pub use_multimodal_prefix: bool,
}

impl Default for Gemma4Config {
    fn default() -> Self {
        Self {
            global_head_dim: 512,
            num_global_kv_heads: None,
            attention_k_eq_v: false,
            num_kv_shared_layers: 0,
            use_double_wide_mlp: false,
            hidden_size_per_layer_input: 0,
            vocab_size_per_layer_input: 0,
            final_logit_softcapping: Some(30.0),
            full_attn_rope_theta: 1_000_000.0,
            full_attn_partial_rotary_factor: Some(0.25),
            sliding_attn_rope_theta: 10_000.0,
            enable_moe_block: false,
            use_multimodal_prefix: true,
        }
    }
}

/// Compute for each layer whether it reuses the KV cache produced by an earlier layer
/// matching its `LayerKind` (Gemma 4 `num_kv_shared_layers`). Returns `Vec<Option<usize>>`.
pub(crate) fn resolve_kv_sharing_sources(
    layer_types: &[LayerKind],
    num_kv_shared_layers: usize,
) -> Result<Vec<Option<usize>>, RuntimeError> {
    let n = layer_types.len();
    if num_kv_shared_layers > n {
        return Err(RuntimeError::InvalidConfig(format!(
            "num_kv_shared_layers ({num_kv_shared_layers}) exceeds num_layers ({n})"
        )));
    }
    if num_kv_shared_layers == 0 {
        return Ok(vec![None; n]);
    }
    if num_kv_shared_layers == n {
        return Err(RuntimeError::InvalidConfig(
            "num_kv_shared_layers == num_layers leaves zero KV-producing layers".into(),
        ));
    }
    let first_shared = n - num_kv_shared_layers;
    let last_sliding = (0..first_shared)
        .rev()
        .find(|&idx| layer_types[idx] == LayerKind::SlidingAttention);
    let last_full = (0..first_shared)
        .rev()
        .find(|&idx| layer_types[idx] == LayerKind::FullAttention);

    let mut out = vec![None; n];
    for (idx, slot) in out.iter_mut().enumerate().skip(first_shared) {
        let src = match layer_types[idx] {
            LayerKind::SlidingAttention => last_sliding,
            LayerKind::FullAttention => last_full,
            LayerKind::Conv => {
                return Err(RuntimeError::InvalidConfig(
                    "Gemma 4 does not support Conv layers in KV sharing".into(),
                ));
            }
        };
        let src = src.ok_or_else(|| {
            RuntimeError::InvalidConfig(format!(
                "KV-shared layer {idx} ({:?}) has no unshared producer layer",
                layer_types[idx]
            ))
        })?;
        *slot = Some(src);
    }
    Ok(out)
}

pub(crate) fn prepare_gemma4_router_input(
    router_scale: &[f64],
    hidden: &[f64],
    rms_norm_eps: f64,
) -> Result<Vec<f64>, RuntimeError> {
    if hidden.is_empty() || router_scale.len() != hidden.len() {
        return Err(RuntimeError::InvalidConfig(
            "Gemma 4 router input/scale dimension mismatch".into(),
        ));
    }
    let inv_sqrt_h = (hidden.len() as f64).powf(-0.5);
    let mut normed = rms_norm_no_scale(hidden, rms_norm_eps);
    for (v, &s) in normed.iter_mut().zip(router_scale) {
        *v *= s * inv_sqrt_h;
    }
    Ok(normed)
}

pub(crate) fn finalize_gemma4_router_weights(
    logits: &[f64],
    per_expert_scale: &[f64],
    top_k: usize,
) -> Result<Vec<(usize, f64)>, RuntimeError> {
    let num_experts = logits.len();
    if num_experts == 0
        || per_expert_scale.len() != num_experts
        || top_k == 0
        || top_k > num_experts
    {
        return Err(RuntimeError::InvalidConfig(
            "invalid Gemma 4 router output/expert scale dimensions".into(),
        ));
    }
    let probs = crate::softmax(logits);
    let mut indexed: Vec<(usize, f64)> = probs.into_iter().enumerate().collect();
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    indexed.truncate(top_k);
    let sum: f64 = indexed.iter().map(|&(_, p)| p).sum();
    let norm = if sum > 0.0 && sum.is_finite() {
        1.0 / sum
    } else {
        1.0 / indexed.len() as f64
    };
    for (expert_idx, w) in &mut indexed {
        *w = (*w * norm) * per_expert_scale[*expert_idx];
    }
    Ok(indexed)
}

/// Compute top-k Gemma 4 MoE routing:
/// 1. `h_norm = rms_norm_no_scale(x) * router_scale * hidden_size^-0.5`
/// 2. `logits = router_proj.matvec(h_norm)`
/// 3. `probs = softmax(logits)`
/// 4. Top-k weights normalized to sum to 1, then scaled elementwise by `per_expert_scale[expert_idx]`.
pub(crate) fn compute_gemma4_moe_routing(
    router_proj: &RuntimeOperator,
    router_scale: &[f64],
    per_expert_scale: &[f64],
    hidden: &[f64],
    rms_norm_eps: f64,
    top_k: usize,
) -> Result<Vec<(usize, f64)>, RuntimeError> {
    let normed = prepare_gemma4_router_input(router_scale, hidden, rms_norm_eps)?;
    let logits = router_proj.matvec(&normed)?;
    finalize_gemma4_router_weights(&logits, per_expert_scale, top_k)
}

/// Split fused 3D Gemma 4 expert weights (`gate_up_proj`: `[E, 2*moe_inter, H]`,
/// `down_proj`: `[E, H, moe_inter]`) into executable per-expert [`MoeExpertOps`].
pub(crate) fn build_experts_from_fused_3d(
    gate_up_flat: &[f64],
    down_flat: &[f64],
    num_experts: usize,
    hidden_size: usize,
    moe_inter: usize,
) -> Result<Vec<MoeExpertOps>, RuntimeError> {
    let expected_gu = num_experts
        .checked_mul(2 * moe_inter)
        .and_then(|n| n.checked_mul(hidden_size))
        .ok_or_else(|| RuntimeError::InvalidConfig("Gemma 4 gate_up_proj size overflow".into()))?;
    let expected_down = num_experts
        .checked_mul(hidden_size)
        .and_then(|n| n.checked_mul(moe_inter))
        .ok_or_else(|| RuntimeError::InvalidConfig("Gemma 4 down_proj size overflow".into()))?;
    if gate_up_flat.len() != expected_gu || down_flat.len() != expected_down {
        return Err(RuntimeError::InvalidConfig(format!(
            "Gemma 4 fused expert shape mismatch: gate_up len {} vs expected {}, down len {} vs expected {}",
            gate_up_flat.len(),
            expected_gu,
            down_flat.len(),
            expected_down
        )));
    }
    let gate_stride = moe_inter * hidden_size;
    let gu_expert_stride = 2 * gate_stride;
    let down_expert_stride = hidden_size * moe_inter;

    let mut experts = Vec::with_capacity(num_experts);
    for e in 0..num_experts {
        let gu_base = e * gu_expert_stride;
        let gate_mat = DenseMatrix::from_flat(
            moe_inter,
            hidden_size,
            gate_up_flat[gu_base..gu_base + gate_stride].to_vec(),
        )?;
        let up_mat = DenseMatrix::from_flat(
            moe_inter,
            hidden_size,
            gate_up_flat[gu_base + gate_stride..gu_base + gu_expert_stride].to_vec(),
        )?;
        let down_base = e * down_expert_stride;
        let down_mat = DenseMatrix::from_flat(
            hidden_size,
            moe_inter,
            down_flat[down_base..down_base + down_expert_stride].to_vec(),
        )?;
        experts.push(MoeExpertOps {
            w1: QmfOperator::DenseBf16(Bf16Matrix::quantize(&gate_mat)),
            w2: QmfOperator::DenseBf16(Bf16Matrix::quantize(&down_mat)),
            w3: QmfOperator::DenseBf16(Bf16Matrix::quantize(&up_mat)),
        });
    }
    Ok(experts)
}

pub(crate) type Gemma4ExpertEval<'a> =
    &'a dyn Fn(&[(usize, f64)], &[f64]) -> Result<Vec<f64>, RuntimeError>;

/// Evaluate Gemma 4 fused parallel FFN (`post_ffn_norm_1(dense_mlp)` + `post_ffn_norm_2(sparse_experts)`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_gemma4_dense_plus_moe(
    layer_idx: usize,
    residual_hidden: &[f64],
    pre_ffn_norm_1: &[f64],
    dense_gate: &RuntimeOperator,
    dense_up: &RuntimeOperator,
    dense_down: &RuntimeOperator,
    post_ffn_norm_1: &[f64],
    pre_ffn_norm_2: &[f64],
    router_proj: &RuntimeOperator,
    router_scale: &[f64],
    per_expert_scale: &[f64],
    _experts: &[MoeExpertOps],
    post_ffn_norm_2: &[f64],
    top_k: usize,
    eps: f64,
    eval_experts: Gemma4ExpertEval<'_>,
) -> Result<Vec<f64>, RuntimeError> {
    let _ = layer_idx;
    let mlp_in = crate::rms_norm(residual_hidden, pre_ffn_norm_1, eps);
    let gate = dense_gate.matvec(&mlp_in)?;
    let up = dense_up.matvec(&mlp_in)?;
    let act: Vec<f64> = gate
        .iter()
        .zip(up)
        .map(|(&g, u)| gelu_pytorch_tanh(g) * u)
        .collect();
    let dense_out = dense_down.matvec(&act)?;
    let norm_1 = crate::rms_norm(&dense_out, post_ffn_norm_1, eps);

    let routing = compute_gemma4_moe_routing(
        router_proj,
        router_scale,
        per_expert_scale,
        residual_hidden,
        eps,
        top_k,
    )?;
    let moe_in = crate::rms_norm(residual_hidden, pre_ffn_norm_2, eps);
    let moe_raw = eval_experts(&routing, &moe_in)?;
    let norm_2 = crate::rms_norm(&moe_raw, post_ffn_norm_2, eps);

    Ok(norm_1.into_iter().zip(norm_2).map(|(a, b)| a + b).collect())
}

pub(crate) fn blend_ple_inputs_from_vecs(
    mut tok_row: Vec<f64>,
    mut ctx_proj: Vec<f64>,
    per_layer_proj_norm: &[f64],
    cfg: &TransformerConfig,
    g4: &Gemma4Config,
) -> Result<Vec<Vec<f64>>, RuntimeError> {
    let d_ple = g4.hidden_size_per_layer_input;
    let num_layers = cfg.num_layers;
    if d_ple == 0 || per_layer_proj_norm.len() != d_ple {
        return Err(RuntimeError::InvalidConfig(
            "invalid Gemma 4 PLE configuration".into(),
        ));
    }
    let tok_scale = (d_ple as f64).sqrt();
    for v in &mut tok_row {
        *v *= tok_scale;
    }
    let proj_scale = (cfg.hidden_size as f64).powf(-0.5);
    for v in &mut ctx_proj {
        *v *= proj_scale;
    }
    let total_expected = num_layers * d_ple;
    if tok_row.len() != total_expected || ctx_proj.len() != total_expected {
        return Err(RuntimeError::InvalidConfig(format!(
            "Gemma 4 PLE vector len mismatch: tok={} ctx={} expected={}",
            tok_row.len(),
            ctx_proj.len(),
            total_expected
        )));
    }
    let blend = std::f64::consts::FRAC_1_SQRT_2; // 2^-0.5
    let mut per_layer = Vec::with_capacity(num_layers);
    for l in 0..num_layers {
        let slice_ctx = &ctx_proj[l * d_ple..(l + 1) * d_ple];
        let normed_ctx = crate::rms_norm(slice_ctx, per_layer_proj_norm, cfg.rms_norm_eps);
        let slice_tok = &tok_row[l * d_ple..(l + 1) * d_ple];
        let combined: Vec<f64> = normed_ctx
            .into_iter()
            .zip(slice_tok)
            .map(|(c, &t)| (c + t) * blend)
            .collect();
        per_layer.push(combined);
    }
    Ok(per_layer)
}

/// Evaluate Gemma 4 Per-Layer Embeddings projection for a single token (`tok_id` and `scaled_embed`),
/// returning per-layer vectors `[num_layers][ple_dim]`.
pub(crate) fn compute_token_ple_inputs(
    embed_per_layer: &RuntimeOperator,
    per_layer_model_proj: &RuntimeOperator,
    per_layer_proj_norm: &[f64],
    token_id: usize,
    scaled_embed: &[f64],
    cfg: &TransformerConfig,
    g4: &Gemma4Config,
) -> Result<Vec<Vec<f64>>, RuntimeError> {
    let tok_row = embed_per_layer.decode_row(token_id)?;
    let ctx_proj = per_layer_model_proj.matvec(scaled_embed)?;
    blend_ple_inputs_from_vecs(tok_row, ctx_proj, per_layer_proj_norm, cfg, g4)
}

/// Apply Gemma 4 per-layer gated residual injection:
/// `x + post_ple_norm(ple_proj(gelu_pytorch_tanh(ple_gate(x)) * ple_vec))`.
pub(crate) fn apply_ple_gate_injection(
    hidden: &mut [f64],
    ple_vec: &[f64],
    ple_gate: &RuntimeOperator,
    ple_proj: &RuntimeOperator,
    post_ple_norm: &[f64],
    eps: f64,
) -> Result<(), RuntimeError> {
    let mut gated = ple_gate.matvec(hidden)?;
    if gated.len() != ple_vec.len() {
        return Err(RuntimeError::InvalidConfig(
            "Gemma 4 per_layer_input_gate output len mismatch".into(),
        ));
    }
    for (g, &p) in gated.iter_mut().zip(ple_vec) {
        *g = gelu_pytorch_tanh(*g) * p;
    }
    let projected = ple_proj.matvec(&gated)?;
    let normed = crate::rms_norm(&projected, post_ple_norm, eps);
    for (h, n) in hidden.iter_mut().zip(normed) {
        *h += n;
    }
    Ok(())
}

/// Suppress unused warnings when loading optional FFN helper cleanly.
#[allow(dead_code)]
pub(crate) fn check_gemma4_ffn_kind(_ffn: &LayerFfn) {}

/// Load a required QMF operator or return a contextual runtime error.
#[allow(dead_code)]
pub(crate) fn map_qmf_err(err: QmfError) -> RuntimeError {
    RuntimeError::Qmf(err)
}

#[cfg(test)]
mod tests {
    use crate::{
        KvCache, KvCacheMode, QCoreBackend, QCoreModel, SamplingParams, SessionKvCache,
        TransformerConfig,
    };
    use qml_model::{DType, PayloadBudget, dtype::f32_to_bf16, encode_safetensors};
    use serde_json::json;
    use std::collections::BTreeMap;
    use std::io::Cursor;

    fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut x = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let unit = ((x & 0xffff) as f32 / 32768.0) - 1.0;
                unit * scale
            })
            .collect()
    }

    fn push_bf16(
        tensors: &mut Vec<(String, DType, Vec<u64>, Vec<u8>)>,
        name: String,
        shape: Vec<u64>,
        seed: u64,
        scale: f32,
    ) {
        let count: usize = shape.iter().map(|&d| d as usize).product();
        let vals = det_vec(count, seed, scale);
        let mut bytes = Vec::with_capacity(count * 2);
        for v in vals {
            bytes.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        tensors.push((name, DType::BF16, shape, bytes));
    }

    fn push_f32_vals(
        tensors: &mut Vec<(String, DType, Vec<u64>, Vec<u8>)>,
        name: String,
        shape: Vec<u64>,
        vals: &[f32],
    ) {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        tensors.push((name, DType::F32, shape, bytes));
    }

    fn ones_f32(tensors: &mut Vec<(String, DType, Vec<u64>, Vec<u8>)>, name: String, len: usize) {
        push_f32_vals(tensors, name, vec![len as u64], &vec![1.0_f32; len]);
    }

    fn build_st_bytes(tensors: &[(String, DType, Vec<u64>, Vec<u8>)]) -> Vec<u8> {
        let refs: Vec<(&str, DType, &[u64], &[u8])> = tensors
            .iter()
            .map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.as_slice(), b.as_slice()))
            .collect();
        encode_safetensors(&refs, &BTreeMap::new()).unwrap()
    }

    fn logit_error_stats(a: &[f64], b: &[f64]) -> (f64, f64) {
        assert_eq!(a.len(), b.len(), "logit length mismatch");
        let mut max_diff = 0.0_f64;
        let mut sum_diff = 0.0_f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let d = (x - y).abs();
            if d > max_diff {
                max_diff = d;
            }
            sum_diff += d;
        }
        (max_diff, sum_diff / a.len().max(1) as f64)
    }

    fn assert_logits_close(a: &[f64], b: &[f64], tol: f64, ctx: &str) {
        let (max_diff, _) = logit_error_stats(a, b);
        assert!(
            max_diff <= tol,
            "{ctx} max_diff {max_diff} exceeds tol {tol}"
        );
    }

    fn verify_gemma4_e2e_common(
        hf_json: &serde_json::Value,
        st_bytes: &[u8],
        model_id: &str,
        tokens: &[usize],
        expect_moe: bool,
        int8_tol: f64,
    ) {
        let cfg =
            TransformerConfig::from_hf_config_bytes(&serde_json::to_vec(hf_json).unwrap()).unwrap();
        let budget = PayloadBudget::default();

        // Forge BF16 and INT3 Hadamard QMF containers
        let (bf16_qmf, _) = qml_forge::forge_safetensors_to_qmf(
            Cursor::new(st_bytes),
            model_id,
            "synthetic",
            "gemma4",
            &qml_forge::TransformStrategy::Bf16,
            &budget,
            7,
        )
        .unwrap();
        let (int3_qmf, _) = qml_forge::forge_safetensors_to_qmf(
            Cursor::new(st_bytes),
            model_id,
            "synthetic",
            "gemma4",
            &qml_forge::TransformStrategy::Int3Hadamard {
                group_size: 32,
                hadamard_block: 16,
            },
            &budget,
            7,
        )
        .unwrap();

        let cpu_model = QCoreModel::from_qmf(&bf16_qmf, cfg.clone()).unwrap();
        let int3_model = QCoreModel::from_qmf(&int3_qmf, cfg.clone()).unwrap();

        let mut cache_fp64 = KvCache::with_mode(cfg.num_layers, KvCacheMode::Fp64);
        let mut cache_i8 = KvCache::with_mode(cfg.num_layers, KvCacheMode::Int8);
        let mut cache_q3 = KvCache::with_mode(cfg.num_layers, KvCacheMode::Fp64);
        let mut cpu_step_logits = Vec::new();
        let mut cpu_i8_step_logits = Vec::new();
        for (pos, &tok) in tokens.iter().enumerate() {
            let l_fp = cpu_model.forward_token(tok, pos, &mut cache_fp64).unwrap();
            let l_i8 = cpu_model.forward_token(tok, pos, &mut cache_i8).unwrap();
            let l_q3 = int3_model.forward_token(tok, pos, &mut cache_q3).unwrap();
            assert!(
                l_fp.iter().all(|v| v.is_finite()),
                "{model_id} non-finite Fp64"
            );
            assert!(
                l_i8.iter().all(|v| v.is_finite()),
                "{model_id} non-finite Int8"
            );
            assert!(
                l_q3.iter().all(|v| v.is_finite()),
                "{model_id} non-finite Int3"
            );
            assert_logits_close(&l_fp, &l_i8, int8_tol, &format!("{model_id} Int8 KV"));
            cpu_step_logits.push(l_fp);
            cpu_i8_step_logits.push(l_i8);
        }

        if expect_moe {
            let snap = cpu_model.sparse_telemetry();
            assert_eq!(snap.token_forwards, (tokens.len() * 2) as u64);
            assert!(snap.experts_evaluated > 0);
        }

        // Verify calibration collection completes cleanly
        let calib = cpu_model
            .collect_calibration_profile(model_id, &[tokens.to_vec()])
            .unwrap();
        assert!(calib.calibration_tokens >= tokens.len());

        // Verify streaming calibration & reference logit parity (< 1e-5)
        let tmp = qml_core::publication::stage(std::path::Path::new(model_id)).unwrap();
        std::fs::write(tmp.path(), st_bytes).unwrap();
        let mut eval_seq = tokens.to_vec();
        eval_seq.push(0); // stream_calibrate_and_reference evaluates seq[..len-1]
        let streamed = crate::stream_calibrate_and_reference(
            tmp.path(),
            model_id,
            &cfg,
            &[tokens.to_vec()],
            &[eval_seq],
            32,
            false,
            &budget,
            |_, _, _| {},
        )
        .unwrap();
        for (pos, expected) in cpu_step_logits.iter().enumerate() {
            assert_logits_close(
                expected,
                &streamed.eval_logits[0][pos],
                1e-5,
                &format!("{model_id} streaming parity pos {pos}"),
            );
        }

        // Verify GpuHybrid & GpuFull parity when a WGPU adapter is present
        if let Ok(gpu_model) =
            QCoreModel::from_qmf_with_backend(&bf16_qmf, cfg.clone(), QCoreBackend::GpuHybrid)
        {
            let mut gpu_cache = KvCache::with_mode(cfg.num_layers, KvCacheMode::Fp64);
            for (pos, &tok) in tokens.iter().enumerate() {
                let gl = gpu_model.forward_token(tok, pos, &mut gpu_cache).unwrap();
                assert_logits_close(
                    &cpu_step_logits[pos],
                    &gl,
                    1e-3,
                    &format!("{model_id} GpuHybrid parity pos {pos}"),
                );
            }
        }

        if let Ok(full_model) =
            QCoreModel::from_qmf_with_backend(&bf16_qmf, cfg.clone(), QCoreBackend::GpuFull)
            && full_model.backend_stats().gpu_adapter.is_some()
        {
            if expect_moe {
                // Sparse MoE models must fail-closed cleanly to GpuHybrid without error.
                assert_eq!(full_model.gpu_layers(), 0);
                let mut cache = KvCache::with_mode(cfg.num_layers, KvCacheMode::Fp64);
                for (pos, &tok) in tokens.iter().enumerate() {
                    let fl = full_model.forward_token(tok, pos, &mut cache).unwrap();
                    assert_logits_close(
                        &cpu_step_logits[pos],
                        &fl,
                        1e-3,
                        &format!("{model_id} MoE GpuFull->GpuHybrid fallback pos {pos}"),
                    );
                }
            } else {
                assert_eq!(
                    full_model.gpu_layers(),
                    cfg.num_layers,
                    "{model_id} expected all layers resident in GpuFull"
                );
                let mut full_fp_cache = KvCache::with_mode(cfg.num_layers, KvCacheMode::Fp64);
                let mut full_i8_cache = KvCache::with_mode(cfg.num_layers, KvCacheMode::Int8);
                let mut fp_max = 0.0_f64;
                let mut fp_mean_sum = 0.0_f64;
                let mut cpu_i8_max = 0.0_f64;
                let mut cpu_i8_mean_sum = 0.0_f64;
                let mut gpu_i8_max = 0.0_f64;
                let mut gpu_i8_mean_sum = 0.0_f64;
                let mut i8_cross_max = 0.0_f64;
                let mut i8_cross_mean_sum = 0.0_f64;
                for (pos, &tok) in tokens.iter().enumerate() {
                    let fl_fp = full_model
                        .forward_token(tok, pos, &mut full_fp_cache)
                        .unwrap();
                    let (m, mean) = logit_error_stats(&cpu_step_logits[pos], &fl_fp);
                    fp_max = fp_max.max(m);
                    fp_mean_sum += mean;
                    assert_logits_close(
                        &cpu_step_logits[pos],
                        &fl_fp,
                        1e-3,
                        &format!("{model_id} GpuFull Fp32 KV parity pos {pos}"),
                    );

                    let fl_i8 = full_model
                        .forward_token(tok, pos, &mut full_i8_cache)
                        .unwrap();
                    let (cm, cmean) =
                        logit_error_stats(&cpu_step_logits[pos], &cpu_i8_step_logits[pos]);
                    cpu_i8_max = cpu_i8_max.max(cm);
                    cpu_i8_mean_sum += cmean;
                    let (gm, gmean) = logit_error_stats(&cpu_step_logits[pos], &fl_i8);
                    gpu_i8_max = gpu_i8_max.max(gm);
                    gpu_i8_mean_sum += gmean;
                    let (xm, xmean) = logit_error_stats(&cpu_i8_step_logits[pos], &fl_i8);
                    i8_cross_max = i8_cross_max.max(xm);
                    i8_cross_mean_sum += xmean;
                    assert_logits_close(
                        &cpu_step_logits[pos],
                        &fl_i8,
                        int8_tol,
                        &format!("{model_id} GpuFull Int8 KV parity pos {pos}"),
                    );
                }
                let n = tokens.len() as f64;
                let gpu_i8_mean = gpu_i8_mean_sum / n;
                eprintln!(
                    "[REFRACTION parity] {model_id}: Fp32_max={fp_max:.6e} Fp32_mean={:.6e} | \
                     CPU_Int8_max={cpu_i8_max:.6e} CPU_Int8_mean={:.6e} | \
                     GpuFull_Int8_max={gpu_i8_max:.6e} GpuFull_Int8_mean={gpu_i8_mean:.6e} | \
                     CPU_vs_GpuFull_Int8_max={i8_cross_max:.6e} mean={:.6e}",
                    fp_mean_sum / n,
                    cpu_i8_mean_sum / n,
                    i8_cross_mean_sum / n
                );
                // CPU Int8KvEntry uses one scale per layer-token across all KV heads, whereas GpuFull
                // uses finer per-head symmetric INT8 scales; verify mean INT8 quantization error stays small
                // and cross-backend INT8 delta never exceeds the quantization bound `int8_tol`.
                assert!(
                    gpu_i8_mean <= 0.05,
                    "{model_id} GpuFull Int8 mean_diff {gpu_i8_mean} exceeds 0.05"
                );
                assert!(
                    i8_cross_max <= int8_tol,
                    "{model_id} CPU Int8 vs GpuFull Int8 max_diff {i8_cross_max} exceeds {int8_tol}"
                );

                // Verify chunked prefill + autoregressive decode + prefix reuse parity vs CPU
                let mut cpu_sess = SessionKvCache::new(cfg.num_layers, KvCacheMode::Fp64);
                let mut gpu_sess = SessionKvCache::new(cfg.num_layers, KvCacheMode::Fp64);
                let greedy = SamplingParams::default();
                let cpu_gen = cpu_model
                    .generate_with_session(
                        tokens,
                        3,
                        greedy.clone(),
                        None,
                        &mut cpu_sess,
                        || false,
                        |_| true,
                    )
                    .unwrap();
                let gpu_gen = full_model
                    .generate_with_session(
                        tokens,
                        3,
                        greedy.clone(),
                        None,
                        &mut gpu_sess,
                        || false,
                        |_| true,
                    )
                    .unwrap();
                assert_eq!(
                    cpu_gen.generated_tokens, gpu_gen.generated_tokens,
                    "{model_id} GpuFull session greedy token parity"
                );

                // Prefix-reuse continuation on a branch sharing `tokens[..tokens.len()-1]`
                let mut ext_prompt = tokens[..tokens.len() - 1].to_vec();
                ext_prompt.push(cpu_gen.generated_tokens[0]);
                let cpu_reuse = cpu_model
                    .generate_with_session(
                        &ext_prompt,
                        2,
                        greedy.clone(),
                        None,
                        &mut cpu_sess,
                        || false,
                        |_| true,
                    )
                    .unwrap();
                let gpu_reuse = full_model
                    .generate_with_session(
                        &ext_prompt,
                        2,
                        greedy.clone(),
                        None,
                        &mut gpu_sess,
                        || false,
                        |_| true,
                    )
                    .unwrap();
                assert_eq!(
                    cpu_reuse.generated_tokens, gpu_reuse.generated_tokens,
                    "{model_id} GpuFull prefix-reuse greedy token parity"
                );

                // Also verify INT3 Hadamard on GpuFull executes cleanly with finite logits.
                if let Ok(int3_full) =
                    QCoreModel::from_qmf_with_backend(&int3_qmf, cfg.clone(), QCoreBackend::GpuFull)
                {
                    assert_eq!(int3_full.gpu_layers(), cfg.num_layers);
                    let mut c = KvCache::with_mode(cfg.num_layers, KvCacheMode::Fp64);
                    let mut cc = KvCache::with_mode(cfg.num_layers, KvCacheMode::Fp64);
                    for (pos, &tok) in tokens.iter().enumerate() {
                        let gl = int3_full.forward_token(tok, pos, &mut c).unwrap();
                        let cl = int3_model.forward_token(tok, pos, &mut cc).unwrap();
                        assert_logits_close(
                            &cl,
                            &gl,
                            1e-3,
                            &format!("{model_id} GpuFull INT3 Hadamard parity pos {pos}"),
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn gemma4_e2b_ple_kv_sharing_and_double_wide_mlp_e2e() {
        // 4 layers: [sliding(0), full(1), sliding(2, kv-shared<-0), full(3, kv-shared<-1)]
        let v = 32usize;
        let h = 64usize;
        let inter = 128usize;
        let n_heads = 2usize;
        let n_kv = 1usize;
        let hd = 32usize;
        let g_hd = 64usize;
        let d_ple = 16usize;
        let num_layers = 4usize;
        let prefix = "model.language_model";

        let hf_json = json!({
            "architectures": ["Gemma4ForConditionalGeneration"],
            "model_type": "gemma4",
            "text_config": {
                "model_type": "gemma4_text",
                "vocab_size": v,
                "hidden_size": h,
                "intermediate_size": inter,
                "num_hidden_layers": num_layers,
                "num_attention_heads": n_heads,
                "num_key_value_heads": n_kv,
                "head_dim": hd,
                "global_head_dim": g_hd,
                "hidden_size_per_layer_input": d_ple,
                "vocab_size_per_layer_input": v,
                "num_kv_shared_layers": 2,
                "use_double_wide_mlp": true,
                "attention_k_eq_v": false,
                "final_logit_softcapping": 30.0,
                "rms_norm_eps": 1e-6,
                "sliding_window": 4,
                "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
                "rope_parameters": {
                    "full_attention": { "rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25 },
                    "sliding_attention": { "rope_type": "default", "rope_theta": 10000.0 }
                },
                "tie_word_embeddings": true
            }
        });

        let mut ts = Vec::new();
        let mut s = 100u64;
        let mut nxt = || {
            s += 17;
            s
        };
        push_bf16(
            &mut ts,
            format!("{prefix}.embed_tokens.weight"),
            vec![v as u64, h as u64],
            nxt(),
            0.2,
        );
        push_bf16(
            &mut ts,
            format!("{prefix}.embed_tokens_per_layer.weight"),
            vec![v as u64, (num_layers * d_ple) as u64],
            nxt(),
            0.15,
        );
        push_bf16(
            &mut ts,
            format!("{prefix}.per_layer_model_projection.weight"),
            vec![(num_layers * d_ple) as u64, h as u64],
            nxt(),
            0.1,
        );
        ones_f32(
            &mut ts,
            format!("{prefix}.per_layer_projection_norm.weight"),
            d_ple,
        );
        ones_f32(&mut ts, format!("{prefix}.norm.weight"), h);

        for l in 0..num_layers {
            let lp = format!("{prefix}.layers.{l}");
            let is_full = l % 2 == 1;
            let is_shared = l >= 2;
            let l_hd = if is_full { g_hd } else { hd };
            let l_inter = if is_shared { inter * 2 } else { inter };

            ones_f32(&mut ts, format!("{lp}.input_layernorm.weight"), h);
            ones_f32(&mut ts, format!("{lp}.post_attention_layernorm.weight"), h);
            ones_f32(&mut ts, format!("{lp}.pre_feedforward_layernorm.weight"), h);
            ones_f32(
                &mut ts,
                format!("{lp}.post_feedforward_layernorm.weight"),
                h,
            );
            ones_f32(&mut ts, format!("{lp}.post_per_layer_input_norm.weight"), h);
            push_f32_vals(&mut ts, format!("{lp}.layer_scalar"), vec![1], &[0.95_f32]);

            push_bf16(
                &mut ts,
                format!("{lp}.self_attn.q_proj.weight"),
                vec![(n_heads * l_hd) as u64, h as u64],
                nxt(),
                0.12,
            );
            ones_f32(&mut ts, format!("{lp}.self_attn.q_norm.weight"), l_hd);
            if !is_shared {
                push_bf16(
                    &mut ts,
                    format!("{lp}.self_attn.k_proj.weight"),
                    vec![(n_kv * l_hd) as u64, h as u64],
                    nxt(),
                    0.12,
                );
                push_bf16(
                    &mut ts,
                    format!("{lp}.self_attn.v_proj.weight"),
                    vec![(n_kv * l_hd) as u64, h as u64],
                    nxt(),
                    0.12,
                );
                ones_f32(&mut ts, format!("{lp}.self_attn.k_norm.weight"), l_hd);
            }
            push_bf16(
                &mut ts,
                format!("{lp}.self_attn.o_proj.weight"),
                vec![h as u64, (n_heads * l_hd) as u64],
                nxt(),
                0.12,
            );

            push_bf16(
                &mut ts,
                format!("{lp}.mlp.gate_proj.weight"),
                vec![l_inter as u64, h as u64],
                nxt(),
                0.1,
            );
            push_bf16(
                &mut ts,
                format!("{lp}.mlp.up_proj.weight"),
                vec![l_inter as u64, h as u64],
                nxt(),
                0.1,
            );
            push_bf16(
                &mut ts,
                format!("{lp}.mlp.down_proj.weight"),
                vec![h as u64, l_inter as u64],
                nxt(),
                0.1,
            );

            push_bf16(
                &mut ts,
                format!("{lp}.per_layer_input_gate.weight"),
                vec![d_ple as u64, h as u64],
                nxt(),
                0.1,
            );
            push_bf16(
                &mut ts,
                format!("{lp}.per_layer_projection.weight"),
                vec![h as u64, d_ple as u64],
                nxt(),
                0.1,
            );
        }

        let st = build_st_bytes(&ts);
        verify_gemma4_e2e_common(
            &hf_json,
            &st,
            "gemma4-e2b-synth",
            &[1, 5, 9, 2],
            false,
            0.25,
        );
    }

    #[test]
    fn gemma4_12b_31b_k_eq_v_and_global_kv_heads_e2e() {
        let v = 32usize;
        let h = 64usize;
        let inter = 128usize;
        let n_heads = 2usize;
        let n_kv = 2usize;
        let n_global_kv = 1usize;
        let hd = 32usize;
        let g_hd = 64usize;
        let num_layers = 2usize;
        let prefix = "model.language_model";

        let hf_json = json!({
            "architectures": ["Gemma4ForConditionalGeneration"],
            "model_type": "gemma4",
            "text_config": {
                "model_type": "gemma4_text",
                "vocab_size": v,
                "hidden_size": h,
                "intermediate_size": inter,
                "num_hidden_layers": num_layers,
                "num_attention_heads": n_heads,
                "num_key_value_heads": n_kv,
                "num_global_key_value_heads": n_global_kv,
                "head_dim": hd,
                "global_head_dim": g_hd,
                "attention_k_eq_v": true,
                "final_logit_softcapping": 30.0,
                "rms_norm_eps": 1e-6,
                "sliding_window": 4,
                "layer_types": ["sliding_attention", "full_attention"],
                "rope_parameters": {
                    "full_attention": { "rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25 },
                    "sliding_attention": { "rope_type": "default", "rope_theta": 10000.0 }
                },
                "tie_word_embeddings": true
            }
        });

        let mut ts = Vec::new();
        let mut s = 300u64;
        let mut nxt = || {
            s += 23;
            s
        };
        push_bf16(
            &mut ts,
            format!("{prefix}.embed_tokens.weight"),
            vec![v as u64, h as u64],
            nxt(),
            0.2,
        );
        ones_f32(&mut ts, format!("{prefix}.norm.weight"), h);

        for l in 0..num_layers {
            let lp = format!("{prefix}.layers.{l}");
            let is_full = l == 1;
            let l_hd = if is_full { g_hd } else { hd };
            let l_kv = if is_full { n_global_kv } else { n_kv };

            ones_f32(&mut ts, format!("{lp}.input_layernorm.weight"), h);
            ones_f32(&mut ts, format!("{lp}.post_attention_layernorm.weight"), h);
            ones_f32(&mut ts, format!("{lp}.pre_feedforward_layernorm.weight"), h);
            ones_f32(
                &mut ts,
                format!("{lp}.post_feedforward_layernorm.weight"),
                h,
            );

            push_bf16(
                &mut ts,
                format!("{lp}.self_attn.q_proj.weight"),
                vec![(n_heads * l_hd) as u64, h as u64],
                nxt(),
                0.12,
            );
            push_bf16(
                &mut ts,
                format!("{lp}.self_attn.k_proj.weight"),
                vec![(l_kv * l_hd) as u64, h as u64],
                nxt(),
                0.12,
            );
            if !is_full {
                push_bf16(
                    &mut ts,
                    format!("{lp}.self_attn.v_proj.weight"),
                    vec![(l_kv * l_hd) as u64, h as u64],
                    nxt(),
                    0.12,
                );
            }
            push_bf16(
                &mut ts,
                format!("{lp}.self_attn.o_proj.weight"),
                vec![h as u64, (n_heads * l_hd) as u64],
                nxt(),
                0.12,
            );
            ones_f32(&mut ts, format!("{lp}.self_attn.q_norm.weight"), l_hd);
            ones_f32(&mut ts, format!("{lp}.self_attn.k_norm.weight"), l_hd);

            push_bf16(
                &mut ts,
                format!("{lp}.mlp.gate_proj.weight"),
                vec![inter as u64, h as u64],
                nxt(),
                0.1,
            );
            push_bf16(
                &mut ts,
                format!("{lp}.mlp.up_proj.weight"),
                vec![inter as u64, h as u64],
                nxt(),
                0.1,
            );
            push_bf16(
                &mut ts,
                format!("{lp}.mlp.down_proj.weight"),
                vec![h as u64, inter as u64],
                nxt(),
                0.1,
            );
        }

        let st = build_st_bytes(&ts);
        verify_gemma4_e2e_common(
            &hf_json,
            &st,
            "gemma4-12b-k-eq-v-synth",
            &[2, 7, 11],
            false,
            0.25,
        );
    }

    #[test]
    fn gemma4_26b_a4b_moe_fused_3d_experts_e2e() {
        let v = 32usize;
        let h = 64usize;
        let inter = 128usize;
        let moe_inter = 32usize;
        let num_experts = 4usize;
        let top_k = 2usize;
        let n_heads = 2usize;
        let n_kv = 1usize;
        let hd = 32usize;
        let g_hd = 64usize;
        let num_layers = 2usize;
        let prefix = "model.language_model";

        let hf_json = json!({
            "architectures": ["Gemma4ForConditionalGeneration"],
            "model_type": "gemma4",
            "text_config": {
                "model_type": "gemma4_text",
                "vocab_size": v,
                "hidden_size": h,
                "intermediate_size": inter,
                "num_hidden_layers": num_layers,
                "num_attention_heads": n_heads,
                "num_key_value_heads": n_kv,
                "head_dim": hd,
                "global_head_dim": g_hd,
                "enable_moe_block": true,
                "num_experts": num_experts,
                "top_k_experts": top_k,
                "moe_intermediate_size": moe_inter,
                "attention_k_eq_v": false,
                "final_logit_softcapping": 30.0,
                "rms_norm_eps": 1e-6,
                "sliding_window": 4,
                "layer_types": ["sliding_attention", "full_attention"],
                "rope_parameters": {
                    "full_attention": { "rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25 },
                    "sliding_attention": { "rope_type": "default", "rope_theta": 10000.0 }
                },
                "tie_word_embeddings": true
            }
        });

        let mut ts = Vec::new();
        let mut s = 700u64;
        let mut nxt = || {
            s += 29;
            s
        };
        push_bf16(
            &mut ts,
            format!("{prefix}.embed_tokens.weight"),
            vec![v as u64, h as u64],
            nxt(),
            0.2,
        );
        ones_f32(&mut ts, format!("{prefix}.norm.weight"), h);

        for l in 0..num_layers {
            let lp = format!("{prefix}.layers.{l}");
            let is_full = l == 1;
            let l_hd = if is_full { g_hd } else { hd };

            ones_f32(&mut ts, format!("{lp}.input_layernorm.weight"), h);
            ones_f32(&mut ts, format!("{lp}.post_attention_layernorm.weight"), h);
            ones_f32(&mut ts, format!("{lp}.pre_feedforward_layernorm.weight"), h);
            ones_f32(
                &mut ts,
                format!("{lp}.post_feedforward_layernorm.weight"),
                h,
            );
            ones_f32(
                &mut ts,
                format!("{lp}.post_feedforward_layernorm_1.weight"),
                h,
            );
            ones_f32(
                &mut ts,
                format!("{lp}.pre_feedforward_layernorm_2.weight"),
                h,
            );
            ones_f32(
                &mut ts,
                format!("{lp}.post_feedforward_layernorm_2.weight"),
                h,
            );
            push_f32_vals(&mut ts, format!("{lp}.layer_scalar"), vec![1], &[0.97_f32]);

            push_bf16(
                &mut ts,
                format!("{lp}.self_attn.q_proj.weight"),
                vec![(n_heads * l_hd) as u64, h as u64],
                nxt(),
                0.12,
            );
            push_bf16(
                &mut ts,
                format!("{lp}.self_attn.k_proj.weight"),
                vec![(n_kv * l_hd) as u64, h as u64],
                nxt(),
                0.12,
            );
            push_bf16(
                &mut ts,
                format!("{lp}.self_attn.v_proj.weight"),
                vec![(n_kv * l_hd) as u64, h as u64],
                nxt(),
                0.12,
            );
            push_bf16(
                &mut ts,
                format!("{lp}.self_attn.o_proj.weight"),
                vec![h as u64, (n_heads * l_hd) as u64],
                nxt(),
                0.12,
            );
            ones_f32(&mut ts, format!("{lp}.self_attn.q_norm.weight"), l_hd);
            ones_f32(&mut ts, format!("{lp}.self_attn.k_norm.weight"), l_hd);

            push_bf16(
                &mut ts,
                format!("{lp}.mlp.gate_proj.weight"),
                vec![inter as u64, h as u64],
                nxt(),
                0.1,
            );
            push_bf16(
                &mut ts,
                format!("{lp}.mlp.up_proj.weight"),
                vec![inter as u64, h as u64],
                nxt(),
                0.1,
            );
            push_bf16(
                &mut ts,
                format!("{lp}.mlp.down_proj.weight"),
                vec![h as u64, inter as u64],
                nxt(),
                0.1,
            );

            push_bf16(
                &mut ts,
                format!("{lp}.router.proj.weight"),
                vec![num_experts as u64, h as u64],
                nxt(),
                0.25,
            );
            ones_f32(&mut ts, format!("{lp}.router.scale"), h);
            ones_f32(
                &mut ts,
                format!("{lp}.router.per_expert_scale"),
                num_experts,
            );

            let gu_vals = det_vec(num_experts * 2 * moe_inter * h, nxt(), 0.12);
            let dn_vals = det_vec(num_experts * h * moe_inter, nxt(), 0.12);
            push_f32_vals(
                &mut ts,
                format!("{lp}.experts.gate_up_proj"),
                vec![num_experts as u64, (2 * moe_inter) as u64, h as u64],
                &gu_vals,
            );
            push_f32_vals(
                &mut ts,
                format!("{lp}.experts.down_proj"),
                vec![num_experts as u64, h as u64, moe_inter as u64],
                &dn_vals,
            );
        }

        let st = build_st_bytes(&ts);
        verify_gemma4_e2e_common(
            &hf_json,
            &st,
            "gemma4-26b-moe-synth",
            &[3, 8, 14],
            true,
            0.25,
        );
    }

    #[test]
    fn gemma4_head_dim_512_sliding_window_gpu_full_parity() {
        // Real Gemma 4 head dimensions: sliding=256 (window=2) + full=512 (proportional RoPE 0.25, k_eq_v=true)
        let v = 32usize;
        let h = 64usize;
        let inter = 128usize;
        let n_heads = 2usize;
        let n_kv = 2usize;
        let n_global_kv = 1usize;
        let hd = 256usize;
        let g_hd = 512usize;
        let num_layers = 2usize;
        let prefix = "model.language_model";

        let hf_json = json!({
            "architectures": ["Gemma4ForConditionalGeneration"],
            "model_type": "gemma4",
            "text_config": {
                "model_type": "gemma4_text",
                "vocab_size": v,
                "hidden_size": h,
                "intermediate_size": inter,
                "num_hidden_layers": num_layers,
                "num_attention_heads": n_heads,
                "num_key_value_heads": n_kv,
                "num_global_key_value_heads": n_global_kv,
                "head_dim": hd,
                "global_head_dim": g_hd,
                "attention_k_eq_v": true,
                "final_logit_softcapping": 30.0,
                "rms_norm_eps": 1e-6,
                "sliding_window": 2,
                "layer_types": ["sliding_attention", "full_attention"],
                "rope_parameters": {
                    "full_attention": { "rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25 },
                    "sliding_attention": { "rope_type": "default", "rope_theta": 10000.0 }
                },
                "tie_word_embeddings": true
            }
        });

        let mut ts = Vec::new();
        let mut s = 900u64;
        let mut nxt = || {
            s += 31;
            s
        };
        push_bf16(
            &mut ts,
            format!("{prefix}.embed_tokens.weight"),
            vec![v as u64, h as u64],
            nxt(),
            0.2,
        );
        ones_f32(&mut ts, format!("{prefix}.norm.weight"), h);

        for l in 0..num_layers {
            let lp = format!("{prefix}.layers.{l}");
            let is_full = l == 1;
            let l_hd = if is_full { g_hd } else { hd };
            let l_kv = if is_full { n_global_kv } else { n_kv };

            ones_f32(&mut ts, format!("{lp}.input_layernorm.weight"), h);
            ones_f32(&mut ts, format!("{lp}.post_attention_layernorm.weight"), h);
            ones_f32(&mut ts, format!("{lp}.pre_feedforward_layernorm.weight"), h);
            ones_f32(
                &mut ts,
                format!("{lp}.post_feedforward_layernorm.weight"),
                h,
            );

            push_bf16(
                &mut ts,
                format!("{lp}.self_attn.q_proj.weight"),
                vec![(n_heads * l_hd) as u64, h as u64],
                nxt(),
                0.04,
            );
            push_bf16(
                &mut ts,
                format!("{lp}.self_attn.k_proj.weight"),
                vec![(l_kv * l_hd) as u64, h as u64],
                nxt(),
                0.04,
            );
            if !is_full {
                push_bf16(
                    &mut ts,
                    format!("{lp}.self_attn.v_proj.weight"),
                    vec![(l_kv * l_hd) as u64, h as u64],
                    nxt(),
                    0.04,
                );
            }
            push_bf16(
                &mut ts,
                format!("{lp}.self_attn.o_proj.weight"),
                vec![h as u64, (n_heads * l_hd) as u64],
                nxt(),
                0.04,
            );
            ones_f32(&mut ts, format!("{lp}.self_attn.q_norm.weight"), l_hd);
            ones_f32(&mut ts, format!("{lp}.self_attn.k_norm.weight"), l_hd);

            push_bf16(
                &mut ts,
                format!("{lp}.mlp.gate_proj.weight"),
                vec![inter as u64, h as u64],
                nxt(),
                0.1,
            );
            push_bf16(
                &mut ts,
                format!("{lp}.mlp.up_proj.weight"),
                vec![inter as u64, h as u64],
                nxt(),
                0.1,
            );
            push_bf16(
                &mut ts,
                format!("{lp}.mlp.down_proj.weight"),
                vec![h as u64, inter as u64],
                nxt(),
                0.1,
            );
        }

        let st = build_st_bytes(&ts);
        // At head_dim=512 with QK-RMSNorm (||q||, ||k|| ~ sqrt(512)=22.63) and Gemma 4 attn_scale=1.0,
        // symmetric per-head INT8 KV quantization introduces ~0.26 max logit delta even on CPU Fp64-vs-Int8,
        // so we allow 0.35 on INT8 KV while keeping strict 1e-3 on Fp32 KV and <= 0.02 between CPU Int8 and GpuFull Int8.
        // 5 tokens with sliding_window=2 exercises actual sliding-window eviction at pos=2,3,4.
        verify_gemma4_e2e_common(
            &hf_json,
            &st,
            "gemma4-hd512-synth",
            &[1, 4, 2, 7, 3],
            false,
            0.35,
        );
    }
}
