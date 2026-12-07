//! Layer-by-Layer Streaming BF16 Calibration & Reference Evaluation (`qml-runtime::streaming`).
//!
//! Enables calibrating (`ModelCalibrationProfile`) and computing exact BF16 reference logits
//! (`ReferenceSuiteCache`) for **7B, 14B, and 27B–32B parameter models (`15–64 GB` BF16)** on
//! consumer 8 GB VRAM GPUs and 32 GB RAM laptops by holding **AT MOST ONE transformer layer**
//! (`~450–900 MiB` BF16) in VRAM/RAM at any instant!
//!
//! Pipeline:
//! 1. Read ONLY the distinct token rows needed from `model.embed_tokens.weight` (`< 10 MiB` RAM).
//! 2. Stream layers `0..num_layers` one by one:
//!    - Load that single layer's BF16 projections directly (no `f64` dense allocation!) and upload
//!      to temporary GPU BF16 buffers (or Rayon CPU fallback).
//!    - Advance all calibration sequences through the layer while observing `attn_in`, `o_in`,
//!      `mlp_in`, and `down_in` covariance blocks (`H_b = (2/N) X_bᵀ X_b`).
//!    - Advance all held-out evaluation sequences through the exact same layer.
//!    - Drop all 7 layer matrices before touching layer `l + 1`!
//! 3. Load `model.norm.weight` + `lm_head.weight` (chunked into `<= 32,768`-row horizontal blocks
//!    so even 152K–256K vocabularies stay under `<= 256 MiB` per GPU buffer!), calibrate `lm_head`,
//!    and compute exact BF16 reference logits for every evaluation token.

use crate::{
    ArchitectureFamily, LayerKind, RuntimeError, TransformerConfig, add_bias, apply_head_rmsnorm,
    apply_rope_partial, compute_lfm2_moe_routing, rms_norm, short_conv_causal_step, sigmoid, silu,
    softmax,
};
use qml_hardware::{PersistentGpuMatrix, WgpuMatvecEngine};
use qml_model::{PayloadBudget, SafetensorsSource};
use qml_quant::{Bf16Matrix, LayerCalibrationAccumulator, LinearOperator, ModelCalibrationProfile};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

/// Result of a single layer-by-layer streaming BF16 calibration + reference pass.
#[derive(Debug, Clone)]
pub struct StreamingCalibAndRefResult {
    pub calibration: ModelCalibrationProfile,
    /// `[eval_seq_idx][step_pos]` -> exact BF16 reference logits (`vocab_size`) for `pos in 0..seq.len()-1`.
    pub eval_logits: Vec<Vec<Vec<f64>>>,
    pub peak_layer_vram_bytes: u64,
    pub used_gpu: bool,
    pub elapsed_secs: f64,
}

enum StreamingLinear {
    Gpu(PersistentGpuMatrix),
    Cpu(Bf16Matrix),
}

impl StreamingLinear {
    fn from_bf16(mat: Bf16Matrix, gpu: Option<&Arc<WgpuMatvecEngine>>) -> (Self, u64) {
        if let Some(engine) = gpu
            && let Ok(p) = engine.upload_bf16(&mat)
        {
            let bytes = p.vram_bytes();
            return (Self::Gpu(p), bytes);
        }
        (Self::Cpu(mat), 0)
    }

    fn matvec(&self, x: &[f64]) -> Result<Vec<f64>, RuntimeError> {
        match self {
            Self::Gpu(g) => g
                .matvec(x)
                .map_err(|e| RuntimeError::InvalidConfig(format!("streaming GPU matvec: {e}"))),
            Self::Cpu(c) => Ok(c.matvec(x)?),
        }
    }
}

/// Stream a single-file or multi-shard Safetensors checkpoint ONE layer at a time to collect
/// an exact [`ModelCalibrationProfile`] AND exact BF16 reference logits for held-out evaluation
/// sequences in `< 1 GiB` peak VRAM (scaling cleanly to 7B, 14B, and 32B models on 8 GB GPUs).
#[allow(clippy::too_many_arguments)]
pub fn stream_calibrate_and_reference<F>(
    model_path: &Path,
    model_id: &str,
    config: &TransformerConfig,
    calib_seqs: &[Vec<usize>],
    eval_seqs: &[Vec<usize>],
    hessian_block_size: usize,
    use_gpu: bool,
    budget: &PayloadBudget,
    mut on_progress: F,
) -> Result<StreamingCalibAndRefResult, RuntimeError>
where
    F: FnMut(usize, usize, &str),
{
    let t0 = Instant::now();
    config.validate()?;
    let mut source = SafetensorsSource::open(model_path, budget)
        .map_err(|e| RuntimeError::InvalidConfig(format!("safetensors open error: {e}")))?;

    let gpu_engine = if use_gpu {
        WgpuMatvecEngine::try_new().ok().map(Arc::new)
    } else {
        None
    };
    let used_gpu = gpu_engine.is_some();

    // 1. Collect all distinct token IDs across calibration + eval sequences and load ONLY those rows
    let mut distinct_tokens = BTreeSet::new();
    for seq in calib_seqs.iter().chain(eval_seqs.iter()) {
        for &tok in seq {
            if tok < config.vocab_size {
                distinct_tokens.insert(tok);
            }
        }
    }
    let lang_prefix = config.text_model_prefix();
    let token_list: Vec<usize> = distinct_tokens.into_iter().collect();
    let embed_rows = source
        .read_tensor_rows_f64(
            &format!("{lang_prefix}.embed_tokens.weight"),
            &token_list,
            budget,
        )
        .map_err(|e| RuntimeError::InvalidConfig(format!("embed row read error: {e}")))?;

    let mut calib_hidden: Vec<Vec<Vec<f64>>> = calib_seqs
        .iter()
        .map(|seq| {
            seq.iter()
                .take(config.max_seq_len)
                .filter_map(|t| embed_rows.get(t).cloned())
                .collect()
        })
        .collect();
    let mut eval_hidden: Vec<Vec<Vec<f64>>> = eval_seqs
        .iter()
        .map(|seq| {
            let steps = seq.len().saturating_sub(1).min(config.max_seq_len);
            seq.iter()
                .take(steps)
                .filter_map(|t| embed_rows.get(t).cloned())
                .collect()
        })
        .collect();
    drop(embed_rows);

    let bs = hessian_block_size.max(1);
    let h = config.hidden_size;
    let q_dim = config.q_dim();
    let inter = config.intermediate_size;
    let head_dim = config.head_dim();
    let kv_groups = config.num_heads / config.num_kv_heads;
    let scale = 1.0 / (head_dim as f64).sqrt();

    let mut layers_map: BTreeMap<String, qml_quant::LayerCalibrationStats> = BTreeMap::new();
    let mut peak_layer_vram_bytes: u64 = 0;

    let load_bf16_linear = |src: &mut SafetensorsSource,
                            name: &str,
                            eng: Option<&Arc<WgpuMatvecEngine>>|
     -> Result<(StreamingLinear, u64), RuntimeError> {
        let (rows, cols, bits) = src
            .read_tensor_bf16_bits(name, budget)
            .map_err(|e| RuntimeError::InvalidConfig(format!("failed reading {name}: {e}")))?;
        let mat = Bf16Matrix::from_raw(rows, cols, bits)?;
        Ok(StreamingLinear::from_bf16(mat, eng))
    };

    let load_opt_vec = |src: &mut SafetensorsSource,
                        name: &str,
                        expected: usize|
     -> Result<Option<Vec<f64>>, RuntimeError> {
        let shape = src
            .metadata()
            .tensors
            .iter()
            .find(|tensor| tensor.name == name)
            .map(|tensor| {
                tensor
                    .shape
                    .iter()
                    .map(|&dim| {
                        usize::try_from(dim).map_err(|_| {
                            RuntimeError::InvalidConfig(format!(
                                "optional attention bias {name} dimension exceeds usize"
                            ))
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?;
        crate::bias::load(name, shape.as_deref(), expected, || {
            src.read_tensor_f64(name, budget)
                .map_err(|e| RuntimeError::InvalidConfig(e.to_string()))
        })
    };

    let is_liquid = config.is_hybrid();
    let is_lfm2_like = matches!(
        config.family(),
        ArchitectureFamily::Lfm2 | ArchitectureFamily::Lfm2Moe
    );
    let is_lfm3 = config.family() == ArchitectureFamily::Lfm3;
    let hyb_cfg = config.hybrid.as_ref();

    // 2. Stream ONE transformer/hybrid layer at a time through VRAM / RAM
    for l in 0..config.num_layers {
        on_progress(l + 1, config.num_layers + 1, "streaming layer");
        let p = format!("{lang_prefix}.layers.{l}");

        let input_norm_name = if is_liquid {
            format!("{p}.operator_norm.weight")
        } else {
            format!("{p}.input_layernorm.weight")
        };
        let input_norm = source
            .read_tensor_f64(&input_norm_name, budget)
            .map_err(|e| {
                RuntimeError::InvalidConfig(format!("layer {l} {input_norm_name}: {e}"))
            })?;

        let post_operator_norm = if hyb_cfg.is_some_and(|hc| hc.use_sandwich_norm) {
            Some(
                source
                    .read_tensor_f64(&format!("{p}.post_operator_norm.weight"), budget)
                    .map_err(|e| {
                        RuntimeError::InvalidConfig(format!("layer {l} post_operator_norm: {e}"))
                    })?,
            )
        } else {
            None
        };

        let post_norm_name = if is_liquid {
            format!("{p}.ffn_norm.weight")
        } else {
            format!("{p}.post_attention_layernorm.weight")
        };
        let post_norm = source
            .read_tensor_f64(&post_norm_name, budget)
            .map_err(|e| RuntimeError::InvalidConfig(format!("layer {l} {post_norm_name}: {e}")))?;

        let post_ffn_norm = if hyb_cfg.is_some_and(|hc| hc.use_sandwich_norm) {
            Some(
                source
                    .read_tensor_f64(&format!("{p}.post_ffn_norm.weight"), budget)
                    .map_err(|e| {
                        RuntimeError::InvalidConfig(format!("layer {l} post_ffn_norm: {e}"))
                    })?,
            )
        } else {
            None
        };

        enum StreamOp {
            Conv {
                in_proj: StreamingLinear,
                in_proj_bias: Option<Vec<f64>>,
                conv_kernel: Vec<f64>,
                conv_l_cache: usize,
                conv_bias: Option<Vec<f64>>,
                out_proj: StreamingLinear,
                out_proj_bias: Option<Vec<f64>>,
            },
            Attn {
                q_proj: StreamingLinear,
                q_bias: Option<Vec<f64>>,
                q_norm: Option<Vec<f64>>,
                k_proj: Box<StreamingLinear>,
                k_bias: Option<Vec<f64>>,
                k_norm: Option<Vec<f64>>,
                v_proj: Box<StreamingLinear>,
                v_bias: Option<Vec<f64>>,
                o_proj: Box<StreamingLinear>,
                gate_proj: Option<StreamingLinear>,
                sliding_window: Option<usize>,
                rope_theta: f64,
                partial_rotary_factor: Option<f64>,
            },
        }

        let layer_kind = config.effective_layer_kind(l);
        let mut layer_vram = 0u64;
        let stream_op = match layer_kind {
            LayerKind::Conv => {
                let k = hyb_cfg.map_or(3, |hc| hc.conv_l_cache);
                let has_conv_bias = hyb_cfg.is_some_and(|hc| hc.conv_bias);
                let (in_proj, b0) = load_bf16_linear(
                    &mut source,
                    &format!("{p}.conv.in_proj.weight"),
                    gpu_engine.as_ref(),
                )?;
                let in_proj_bias = if has_conv_bias {
                    load_opt_vec(&mut source, &format!("{p}.conv.in_proj.bias"), 3 * h)?
                } else {
                    None
                };
                let conv_kernel = source
                    .read_tensor_f64(&format!("{p}.conv.conv.weight"), budget)
                    .map_err(|e| {
                        RuntimeError::InvalidConfig(format!("layer {l} conv.conv.weight: {e}"))
                    })?;
                if conv_kernel.len() != h * k {
                    return Err(RuntimeError::InvalidConfig(format!(
                        "{p}.conv.conv.weight len {} != hidden_size {h} * conv_L_cache {k}",
                        conv_kernel.len()
                    )));
                }
                let conv_bias = if has_conv_bias {
                    load_opt_vec(&mut source, &format!("{p}.conv.conv.bias"), h)?
                } else {
                    None
                };
                let (out_proj, b1) = load_bf16_linear(
                    &mut source,
                    &format!("{p}.conv.out_proj.weight"),
                    gpu_engine.as_ref(),
                )?;
                let out_proj_bias = if has_conv_bias {
                    load_opt_vec(&mut source, &format!("{p}.conv.out_proj.bias"), h)?
                } else {
                    None
                };
                layer_vram += b0 + b1;
                StreamOp::Conv {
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
                let q_bias =
                    load_opt_vec(&mut source, &format!("{p}.self_attn.q_proj.bias"), q_dim)?;
                let q_norm = if is_lfm2_like {
                    load_opt_vec(
                        &mut source,
                        &format!("{p}.self_attn.q_layernorm.weight"),
                        head_dim,
                    )?
                } else {
                    load_opt_vec(
                        &mut source,
                        &format!("{p}.self_attn.q_norm.weight"),
                        head_dim,
                    )?
                };
                let k_bias = load_opt_vec(
                    &mut source,
                    &format!("{p}.self_attn.k_proj.bias"),
                    config.num_kv_heads * head_dim,
                )?;
                let k_norm = if is_lfm2_like {
                    load_opt_vec(
                        &mut source,
                        &format!("{p}.self_attn.k_layernorm.weight"),
                        head_dim,
                    )?
                } else {
                    load_opt_vec(
                        &mut source,
                        &format!("{p}.self_attn.k_norm.weight"),
                        head_dim,
                    )?
                };
                let v_bias = load_opt_vec(
                    &mut source,
                    &format!("{p}.self_attn.v_proj.bias"),
                    config.num_kv_heads * head_dim,
                )?;
                let (q_proj, b0) = load_bf16_linear(
                    &mut source,
                    &format!("{p}.self_attn.q_proj.weight"),
                    gpu_engine.as_ref(),
                )?;
                let (k_proj, b1) = load_bf16_linear(
                    &mut source,
                    &format!("{p}.self_attn.k_proj.weight"),
                    gpu_engine.as_ref(),
                )?;
                let (v_proj, b2) = load_bf16_linear(
                    &mut source,
                    &format!("{p}.self_attn.v_proj.weight"),
                    gpu_engine.as_ref(),
                )?;
                let o_name = if is_lfm2_like {
                    format!("{p}.self_attn.out_proj.weight")
                } else {
                    format!("{p}.self_attn.o_proj.weight")
                };
                let (o_proj, b3) = load_bf16_linear(&mut source, &o_name, gpu_engine.as_ref())?;
                let gate_proj = if is_lfm3 {
                    let (gp, bg) = load_bf16_linear(
                        &mut source,
                        &format!("{p}.self_attn.gate_proj.weight"),
                        gpu_engine.as_ref(),
                    )?;
                    layer_vram += bg;
                    Some(gp)
                } else {
                    None
                };
                layer_vram += b0 + b1 + b2 + b3;
                let (sliding_window, rope_theta, partial_rotary_factor) = match layer_kind {
                    LayerKind::SlidingAttention => (
                        hyb_cfg.and_then(|hc| hc.sliding_window),
                        hyb_cfg
                            .and_then(|hc| hc.sliding_attn_rope_theta)
                            .unwrap_or(config.rope_theta),
                        None,
                    ),
                    _ => (
                        None,
                        config.rope_theta,
                        hyb_cfg.and_then(|hc| hc.full_attn_partial_rotary_factor),
                    ),
                };
                StreamOp::Attn {
                    q_proj,
                    q_bias,
                    q_norm,
                    k_proj: Box::new(k_proj),
                    k_bias,
                    k_norm,
                    v_proj: Box::new(v_proj),
                    v_bias,
                    o_proj: Box::new(o_proj),
                    gate_proj,
                    sliding_window,
                    rope_theta,
                    partial_rotary_factor,
                }
            }
        };

        struct StreamExpert {
            w1: StreamingLinear,
            w3: StreamingLinear,
            w2: StreamingLinear,
        }
        enum StreamFfn {
            Dense {
                gate_name: String,
                up_name: String,
                gate_proj: StreamingLinear,
                up_proj: StreamingLinear,
                down_proj: StreamingLinear,
            },
            Moe {
                gate: StreamingLinear,
                expert_bias: Option<Vec<f64>>,
                experts: Vec<StreamExpert>,
                num_experts_per_tok: usize,
                norm_topk_prob: bool,
                routed_scaling_factor: f64,
            },
        }

        let is_moe_layer = hyb_cfg
            .is_some_and(|hc| hc.family == ArchitectureFamily::Lfm2Moe && l >= hc.num_dense_layers);
        let (stream_ffn, down_name, mut moe_down_accs) = if is_moe_layer {
            let hc = hyb_cfg.expect("checked is_some_and");
            let gate_name = format!("{p}.feed_forward.gate.weight");
            let (gate, bg) = load_bf16_linear(&mut source, &gate_name, gpu_engine.as_ref())?;
            layer_vram += bg;
            let expert_bias = if hc.use_expert_bias {
                load_opt_vec(
                    &mut source,
                    &format!("{p}.feed_forward.expert_bias"),
                    hc.num_experts,
                )?
            } else {
                None
            };
            let mut experts = Vec::with_capacity(hc.num_experts);
            let mut m_downs = Vec::with_capacity(hc.num_experts);
            for e in 0..hc.num_experts {
                let g_arg = if layer_vram < 4 * 1024 * 1024 * 1024 {
                    gpu_engine.as_ref()
                } else {
                    None
                };
                let (w1, b1) = load_bf16_linear(
                    &mut source,
                    &format!("{p}.feed_forward.experts.{e}.w1.weight"),
                    g_arg,
                )?;
                let (w3, b3) = load_bf16_linear(
                    &mut source,
                    &format!("{p}.feed_forward.experts.{e}.w3.weight"),
                    g_arg,
                )?;
                let (w2, b2) = load_bf16_linear(
                    &mut source,
                    &format!("{p}.feed_forward.experts.{e}.w2.weight"),
                    g_arg,
                )?;
                layer_vram += b1 + b3 + b2;
                experts.push(StreamExpert { w1, w3, w2 });
                m_downs.push((
                    LayerCalibrationAccumulator::new(
                        format!("{p}.feed_forward.experts.{e}.w2.weight"),
                        hc.moe_intermediate_size,
                        bs,
                    ),
                    0usize,
                ));
            }
            (
                StreamFfn::Moe {
                    gate,
                    expert_bias,
                    experts,
                    num_experts_per_tok: hc.num_experts_per_tok,
                    norm_topk_prob: hc.norm_topk_prob,
                    routed_scaling_factor: hc.routed_scaling_factor,
                },
                format!("{p}.feed_forward.experts.0.w2.weight"),
                m_downs,
            )
        } else {
            let (gate_name, up_name, down_name) = if is_liquid {
                (
                    format!("{p}.feed_forward.w1.weight"),
                    format!("{p}.feed_forward.w3.weight"),
                    format!("{p}.feed_forward.w2.weight"),
                )
            } else {
                (
                    format!("{p}.mlp.gate_proj.weight"),
                    format!("{p}.mlp.up_proj.weight"),
                    format!("{p}.mlp.down_proj.weight"),
                )
            };
            let (gate_proj, b4) = load_bf16_linear(&mut source, &gate_name, gpu_engine.as_ref())?;
            let (up_proj, b5) = load_bf16_linear(&mut source, &up_name, gpu_engine.as_ref())?;
            let (down_proj, b6) = load_bf16_linear(&mut source, &down_name, gpu_engine.as_ref())?;
            layer_vram += b4 + b5 + b6;
            (
                StreamFfn::Dense {
                    gate_name,
                    up_name,
                    gate_proj,
                    up_proj,
                    down_proj,
                },
                down_name,
                Vec::new(),
            )
        };
        peak_layer_vram_bytes = peak_layer_vram_bytes.max(layer_vram);

        let (op_in_key, o_in_key, o_in_dim) = match &stream_op {
            StreamOp::Conv { .. } => (
                format!("{p}.conv.in_proj.weight"),
                format!("{p}.conv.out_proj.weight"),
                h,
            ),
            StreamOp::Attn { .. } => (
                format!("{p}.self_attn.q_proj.weight"),
                if is_lfm2_like {
                    format!("{p}.self_attn.out_proj.weight")
                } else {
                    format!("{p}.self_attn.o_proj.weight")
                },
                q_dim,
            ),
        };
        let mut attn_acc = LayerCalibrationAccumulator::new(op_in_key, h, bs);
        let mut o_acc = LayerCalibrationAccumulator::new(o_in_key, o_in_dim, bs);
        let mut mlp_acc = LayerCalibrationAccumulator::new(format!("{p}.mlp_in"), h, bs);
        let mut down_acc = LayerCalibrationAccumulator::new(down_name, inter, bs);

        let run_seq_through_layer =
            |seq_h: &mut [Vec<f64>],
             observe: bool,
             attn_acc: &mut LayerCalibrationAccumulator,
             o_acc: &mut LayerCalibrationAccumulator,
             mlp_acc: &mut LayerCalibrationAccumulator,
             down_acc: &mut LayerCalibrationAccumulator,
             moe_down_accs: &mut [(LayerCalibrationAccumulator, usize)]|
             -> Result<(), RuntimeError> {
                let mut k_cache: Vec<Vec<f64>> = Vec::with_capacity(seq_h.len());
                let mut v_cache: Vec<Vec<f64>> = Vec::with_capacity(seq_h.len());
                let mut conv_state: Vec<f64> = Vec::new();
                for (pos, hidden) in seq_h.iter_mut().enumerate() {
                    let normed = rms_norm(hidden, &input_norm, config.rms_norm_eps);
                    if observe {
                        attn_acc.observe(&normed);
                    }
                    let mut proj_out = match &stream_op {
                        StreamOp::Conv {
                            in_proj,
                            in_proj_bias,
                            conv_kernel,
                            conv_l_cache,
                            conv_bias,
                            out_proj,
                            out_proj_bias,
                        } => {
                            let mut bcx = in_proj.matvec(&normed)?;
                            if let Some(b) = in_proj_bias {
                                add_bias(&mut bcx, b);
                            }
                            let y = short_conv_causal_step(
                                &bcx,
                                conv_kernel,
                                *conv_l_cache,
                                conv_bias.as_deref(),
                                h,
                                &mut conv_state,
                            )?;
                            if observe {
                                o_acc.observe(&y);
                            }
                            let mut out = out_proj.matvec(&y)?;
                            if let Some(b) = out_proj_bias {
                                add_bias(&mut out, b);
                            }
                            out
                        }
                        StreamOp::Attn {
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
                            sliding_window,
                            rope_theta,
                            partial_rotary_factor,
                        } => {
                            let mut q = q_proj.matvec(&normed)?;
                            if let Some(b) = q_bias {
                                add_bias(&mut q, b);
                            }
                            if let Some(qn) = q_norm {
                                apply_head_rmsnorm(
                                    &mut q,
                                    config.num_heads,
                                    head_dim,
                                    qn,
                                    config.rms_norm_eps,
                                );
                            }
                            let mut k = k_proj.matvec(&normed)?;
                            if let Some(b) = k_bias {
                                add_bias(&mut k, b);
                            }
                            if let Some(kn) = k_norm {
                                apply_head_rmsnorm(
                                    &mut k,
                                    config.num_kv_heads,
                                    head_dim,
                                    kn,
                                    config.rms_norm_eps,
                                );
                            }
                            let mut v = v_proj.matvec(&normed)?;
                            if let Some(b) = v_bias {
                                add_bias(&mut v, b);
                            }
                            for hd in 0..config.num_heads {
                                apply_rope_partial(
                                    &mut q[hd * head_dim..(hd + 1) * head_dim],
                                    pos,
                                    *rope_theta,
                                    *partial_rotary_factor,
                                );
                            }
                            for kh in 0..config.num_kv_heads {
                                apply_rope_partial(
                                    &mut k[kh * head_dim..(kh + 1) * head_dim],
                                    pos,
                                    *rope_theta,
                                    *partial_rotary_factor,
                                );
                            }
                            k_cache.push(k);
                            v_cache.push(v);
                            let seq_len = k_cache.len();
                            let start = sliding_window.map_or(0, |w| seq_len.saturating_sub(w));
                            let mut attn_out = vec![0.0_f64; q_dim];
                            for hd in 0..config.num_heads {
                                let kv_h = hd / kv_groups;
                                let q_head = &q[hd * head_dim..(hd + 1) * head_dim];
                                let mut scores = Vec::with_capacity(seq_len - start);
                                for k_vec in &k_cache[start..seq_len] {
                                    let k_head = &k_vec[kv_h * head_dim..(kv_h + 1) * head_dim];
                                    let dot: f64 =
                                        q_head.iter().zip(k_head).map(|(a, b)| a * b).sum();
                                    scores.push(dot * scale);
                                }
                                let probs = softmax(&scores);
                                let out_head = &mut attn_out[hd * head_dim..(hd + 1) * head_dim];
                                for (rel_t, &p) in probs.iter().enumerate() {
                                    let v_head = &v_cache[start + rel_t]
                                        [kv_h * head_dim..(kv_h + 1) * head_dim];
                                    for (o, &vv) in out_head.iter_mut().zip(v_head) {
                                        *o += p * vv;
                                    }
                                }
                            }
                            if let Some(gp) = gate_proj {
                                let gates = gp.matvec(&normed)?;
                                for (hd, &gl) in gates.iter().enumerate() {
                                    let g = sigmoid(gl);
                                    for v in &mut attn_out[hd * head_dim..(hd + 1) * head_dim] {
                                        *v *= g;
                                    }
                                }
                            }
                            if observe {
                                o_acc.observe(&attn_out);
                            }
                            o_proj.matvec(&attn_out)?
                        }
                    };
                    if let Some(post_op) = &post_operator_norm {
                        proj_out = rms_norm(&proj_out, post_op, config.rms_norm_eps);
                    }
                    for (hv, pv) in hidden.iter_mut().zip(proj_out) {
                        *hv += pv;
                    }

                    let mlp_in = rms_norm(hidden, &post_norm, config.rms_norm_eps);
                    if observe {
                        mlp_acc.observe(&mlp_in);
                    }
                    let mut mlp_out = match &stream_ffn {
                        StreamFfn::Dense {
                            gate_proj,
                            up_proj,
                            down_proj,
                            ..
                        } => {
                            let gate = gate_proj.matvec(&mlp_in)?;
                            let up = up_proj.matvec(&mlp_in)?;
                            let activated: Vec<f64> =
                                gate.iter().zip(up).map(|(&g, u)| silu(g) * u).collect();
                            if observe {
                                down_acc.observe(&activated);
                            }
                            down_proj.matvec(&activated)?
                        }
                        StreamFfn::Moe {
                            gate,
                            expert_bias,
                            experts,
                            num_experts_per_tok,
                            norm_topk_prob,
                            routed_scaling_factor,
                        } => {
                            let gate_logits = gate.matvec(&mlp_in)?;
                            let selected = compute_lfm2_moe_routing(
                                &gate_logits,
                                expert_bias.as_deref(),
                                *num_experts_per_tok,
                                *norm_topk_prob,
                                *routed_scaling_factor,
                            )
                            .map_err(RuntimeError::InvalidConfig)?;
                            let mut acc = vec![0.0_f64; mlp_in.len()];
                            for (expert_idx, weight) in selected {
                                let ex = &experts[expert_idx];
                                let g = ex.w1.matvec(&mlp_in)?;
                                let u = ex.w3.matvec(&mlp_in)?;
                                let activated: Vec<f64> =
                                    g.iter().zip(u).map(|(&gv, uv)| silu(gv) * uv).collect();
                                if observe {
                                    moe_down_accs[expert_idx].0.observe(&activated);
                                    moe_down_accs[expert_idx].1 += 1;
                                }
                                let y = ex.w2.matvec(&activated)?;
                                for (dst, yv) in acc.iter_mut().zip(y) {
                                    *dst += weight * yv;
                                }
                            }
                            acc
                        }
                    };
                    if let Some(post_ffn) = &post_ffn_norm {
                        mlp_out = rms_norm(&mlp_out, post_ffn, config.rms_norm_eps);
                    }
                    for (hv, mv) in hidden.iter_mut().zip(mlp_out) {
                        *hv += mv;
                    }
                }
                Ok(())
            };

        for seq_h in &mut calib_hidden {
            run_seq_through_layer(
                seq_h,
                true,
                &mut attn_acc,
                &mut o_acc,
                &mut mlp_acc,
                &mut down_acc,
                &mut moe_down_accs,
            )?;
        }
        for seq_h in &mut eval_hidden {
            run_seq_through_layer(
                seq_h,
                false,
                &mut attn_acc,
                &mut o_acc,
                &mut mlp_acc,
                &mut down_acc,
                &mut moe_down_accs,
            )?;
        }

        // Finalize layer stats and drop all layer weight buffers immediately!
        let a_stats = attn_acc.finalize();
        match &stream_op {
            StreamOp::Conv { .. } => {
                layers_map.insert(a_stats.tensor_name.clone(), a_stats);
            }
            StreamOp::Attn { .. } => {
                for proj in ["q_proj", "k_proj", "v_proj"] {
                    let name = format!("{p}.self_attn.{proj}.weight");
                    let mut s = a_stats.clone();
                    s.tensor_name = name.clone();
                    layers_map.insert(name, s);
                }
                if is_lfm3 {
                    let name = format!("{p}.self_attn.gate_proj.weight");
                    let mut s = a_stats.clone();
                    s.tensor_name = name.clone();
                    layers_map.insert(name, s);
                }
            }
        }
        let o_stats = o_acc.finalize();
        layers_map.insert(o_stats.tensor_name.clone(), o_stats);
        let m_stats = mlp_acc.finalize();
        match &stream_ffn {
            StreamFfn::Dense {
                gate_name, up_name, ..
            } => {
                for name in [gate_name.as_str(), up_name.as_str()] {
                    let mut s = m_stats.clone();
                    s.tensor_name = name.to_owned();
                    layers_map.insert(name.to_owned(), s);
                }
                let d_stats = down_acc.finalize();
                layers_map.insert(d_stats.tensor_name.clone(), d_stats);
            }
            StreamFfn::Moe { experts, .. } => {
                let g_name = format!("{p}.feed_forward.gate.weight");
                let mut gs = m_stats.clone();
                gs.tensor_name = g_name.clone();
                layers_map.insert(g_name, gs);
                for e in 0..experts.len() {
                    for proj in ["w1", "w3"] {
                        let name = format!("{p}.feed_forward.experts.{e}.{proj}.weight");
                        let mut s = m_stats.clone();
                        s.tensor_name = name.clone();
                        layers_map.insert(name, s);
                    }
                }
                for (acc, hits) in moe_down_accs {
                    if hits > 0 {
                        let ds = acc.finalize();
                        layers_map.insert(ds.tensor_name.clone(), ds);
                    }
                }
            }
        }
    }

    // 3. Final RMSNorm + chunked BF16 LM Head (stays <= 256 MiB per GPU buffer for 152K-256K vocabs!)
    on_progress(config.num_layers + 1, config.num_layers + 1, "lm_head");
    let final_norm_name = if is_liquid {
        format!("{lang_prefix}.embedding_norm.weight")
    } else {
        format!("{lang_prefix}.norm.weight")
    };
    let final_norm = source
        .read_tensor_f64(&final_norm_name, budget)
        .map_err(|e| RuntimeError::InvalidConfig(format!("{final_norm_name}: {e}")))?;

    let mut lm_head_acc = LayerCalibrationAccumulator::new("lm_head.weight", h, bs);
    let mut total_calib_tokens = 0usize;
    for seq_h in &calib_hidden {
        for hidden in seq_h {
            total_calib_tokens += 1;
            let fh = rms_norm(hidden, &final_norm, config.rms_norm_eps);
            lm_head_acc.observe(&fh);
        }
    }
    let lm_stats = lm_head_acc.finalize();
    if config.tie_word_embeddings {
        let mut emb_s = lm_stats.clone();
        let tied_name = format!("{lang_prefix}.embed_tokens.weight");
        emb_s.tensor_name = tied_name.clone();
        layers_map.insert(tied_name, emb_s);
    }
    layers_map.insert("lm_head.weight".to_owned(), lm_stats);

    let eval_normed: Vec<Vec<Vec<f64>>> = eval_hidden
        .iter()
        .map(|seq_h| {
            seq_h
                .iter()
                .map(|hidden| rms_norm(hidden, &final_norm, config.rms_norm_eps))
                .collect()
        })
        .collect();

    let tied_lm_name = format!("{lang_prefix}.embed_tokens.weight");
    let lm_name = if config.tie_word_embeddings {
        tied_lm_name.as_str()
    } else {
        "lm_head.weight"
    };

    let (lm_rows, lm_cols, lm_bits) = source
        .read_tensor_bf16_bits(lm_name, budget)
        .map_err(|e| RuntimeError::InvalidConfig(format!("failed reading {lm_name}: {e}")))?;
    if lm_rows != config.vocab_size
        || lm_cols != config.hidden_size
        || lm_bits.iter().any(|bits| bits & 0x7f80 == 0x7f80)
    {
        return Err(RuntimeError::InvalidConfig(format!(
            "invalid dimensions or non-finite values in {lm_name}"
        )));
    }

    let mut eval_logits: Vec<Vec<Vec<f64>>> = eval_normed
        .iter()
        .map(|seq| seq.iter().map(|_| Vec::with_capacity(lm_rows)).collect())
        .collect();

    // Chunk lm_head into horizontal slices of <= 32,768 rows (~235 MiB for 7B, fits any GPU binding limit!)
    const LM_CHUNK_ROWS: usize = 32_768;
    let mut row_start = 0usize;
    while row_start < lm_rows {
        let chunk_rows = (lm_rows - row_start).min(LM_CHUNK_ROWS);
        let slice_bits = lm_bits[row_start * lm_cols..(row_start + chunk_rows) * lm_cols].to_vec();
        let chunk_mat = Bf16Matrix::from_raw(chunk_rows, lm_cols, slice_bits)?;
        let (chunk_op, chunk_vram) = StreamingLinear::from_bf16(chunk_mat, gpu_engine.as_ref());
        peak_layer_vram_bytes = peak_layer_vram_bytes.max(chunk_vram);

        for (s_idx, seq) in eval_normed.iter().enumerate() {
            for (p_idx, fh) in seq.iter().enumerate() {
                let part = chunk_op.matvec(fh)?;
                eval_logits[s_idx][p_idx].extend_from_slice(&part);
            }
        }
        row_start += chunk_rows;
    }

    Ok(StreamingCalibAndRefResult {
        calibration: ModelCalibrationProfile {
            model_id: model_id.to_owned(),
            calibration_tokens: total_calib_tokens,
            block_size: bs,
            layers: layers_map,
        },
        eval_logits,
        peak_layer_vram_bytes,
        used_gpu,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}
