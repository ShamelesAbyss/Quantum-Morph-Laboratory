//! Full GPU-Resident Transformer Compute Engine (`qml-hardware::gpu_full`).
//!
//! Executes an entire decoder-only or Gemma 4 dense/PLE/KV-shared transformer
//! forward step — RMSNorm, optional biases, standard/proportional/YaRN RoPE,
//! persistent VRAM KV-cache (FP32 or INT8-compressed, with KV sharing &
//! sliding-window attention), Grouped-Query Attention, SwiGLU / GeGLU-tanh MLP,
//! 4-norm sandwich paths, Per-Layer Embeddings (PLE), layer scalars, residual
//! connections, GPU blockwise Fast Walsh–Hadamard pre-rotation, and direct
//! compressed matvecs — inside a **SINGLE `wgpu::CommandEncoder` submission per
//! token** with zero intermediate CPU↔GPU readbacks.

use crate::{GpuComputeError, PersistentGpuMatrix, WgpuMatvecEngine};
use qml_quant::hadamard_signs;
use std::sync::Arc;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RmsNormParams {
    len: u32,
    eps: f32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct HadamardParams {
    len: u32,
    block_size: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TokenStepParams {
    pos: u32,
    seq_len: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct LayerAttnParams {
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    kv_dim: u32,
    rotary_pairs: u32,
    sliding_window: u32,
    attn_scale: f32,
    rope_attention_factor: f32,
    kv_shared: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct VecLenParams {
    len: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SliceOpParams {
    len: u32,
    offset: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ScaleOpParams {
    len: u32,
    scale: f32,
    _pad0: u32,
    _pad1: u32,
}

/// WGSL RMSNorm: single workgroup computes exact mean-square in shared memory, then scales by weight.
const RMSNORM_WGSL: &str = r#"
struct Params {
    len: u32,
    eps: f32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> y_out: array<f32>;

var<workgroup> sh_sum: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    var local_sq: f32 = 0.0;
    var i = tid;
    while (i < params.len) {
        let v = x_in[i];
        local_sq = local_sq + v * v;
        i = i + 256u;
    }
    sh_sum[tid] = local_sq;
    workgroupBarrier();

    var stride: u32 = 128u;
    while (stride > 0u) {
        if (tid < stride) {
            sh_sum[tid] = sh_sum[tid] + sh_sum[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    let inv_rms = inverseSqrt(sh_sum[0] / f32(max(params.len, 1u)) + params.eps);
    var j = tid;
    while (j < params.len) {
        y_out[j] = x_in[j] * inv_rms * weight[j];
        j = j + 256u;
    }
}
"#;

/// Fast WGSL blockwise Randomized Fast Walsh-Hadamard Transform specialized for `block_size <= 64`
/// (100% active lanes, zero wasted warps, 4x higher SM occupancy than the 256-lane fallback).
const HADAMARD_FWD_64_WGSL: &str = r#"
struct Params {
    len: u32,
    block_size: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read> signs_bits: array<u32>;
@group(0) @binding(3) var<storage, read_write> y_out: array<f32>;

var<workgroup> sh: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let bs = params.block_size;
    let base = wid.x * bs;
    let tid = lid.x;
    let idx = base + tid;
    let in_block = tid < bs;
    let full_block = base + bs <= params.len;
    let is_active = in_block && full_block;

    if (is_active) {
        let sign_word = signs_bits[idx >> 5u];
        let is_neg = ((sign_word >> (idx & 31u)) & 1u) != 0u;
        sh[tid] = x_in[idx] * select(1.0, -1.0, is_neg);
    } else {
        sh[tid] = 0.0;
    }
    workgroupBarrier();

    var h: u32 = 1u;
    while (h < bs) {
        let partner = tid ^ h;
        var a: f32 = 0.0;
        var b: f32 = 0.0;
        if (is_active) {
            a = sh[tid];
            b = sh[partner];
        }
        workgroupBarrier();
        if (is_active) {
            sh[tid] = select(b - a, a + b, (tid & h) == 0u);
        }
        workgroupBarrier();
        h = h << 1u;
    }

    if (is_active) {
        y_out[idx] = sh[tid] * inverseSqrt(f32(bs));
    } else if (in_block && idx < params.len) {
        y_out[idx] = x_in[idx];
    }
}
"#;

/// WGSL blockwise Randomized Fast Walsh-Hadamard Transform (`block_size <= 256` power of 2).
/// Uses pre-uploaded bit-packed signs (`1 bit/elem`, 100% bit-identical to CPU `hadamard_signs`).
const HADAMARD_FWD_WGSL: &str = r#"
struct Params {
    len: u32,
    block_size: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read> signs_bits: array<u32>;
@group(0) @binding(3) var<storage, read_write> y_out: array<f32>;

var<workgroup> sh: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let bs = params.block_size;
    let base = wid.x * bs;
    let tid = lid.x;
    let idx = base + tid;
    let in_block = tid < bs;
    let full_block = base + bs <= params.len;
    let is_active = in_block && full_block;

    if (is_active) {
        let sign_word = signs_bits[idx >> 5u];
        let is_neg = ((sign_word >> (idx & 31u)) & 1u) != 0u;
        let s = select(1.0, -1.0, is_neg);
        sh[tid] = x_in[idx] * s;
    } else {
        sh[tid] = 0.0;
    }
    workgroupBarrier();

    var h: u32 = 1u;
    while (h < bs) {
        let partner = tid ^ h;
        var a: f32 = 0.0;
        var b: f32 = 0.0;
        if (is_active) {
            a = sh[tid];
            b = sh[partner];
        }
        workgroupBarrier();
        if (is_active) {
            if ((tid & h) == 0u) {
                sh[tid] = a + b;
            } else {
                sh[tid] = b - a;
            }
        }
        workgroupBarrier();
        h = h << 1u;
    }

    if (is_active) {
        let inv_sqrt = inverseSqrt(f32(bs));
        y_out[idx] = sh[tid] * inv_sqrt;
    } else if (in_block && idx < params.len) {
        // Tail block smaller than block_size: pass through unchanged (matches CPU apply_hadamard_forward).
        y_out[idx] = x_in[idx];
    }
}
"#;

/// WGSL in-place per-head RMSNorm (Qwen3 `q_norm`/`k_norm`): one 64-thread workgroup per head.
const HEAD_RMSNORM_WGSL: &str = r#"
struct HeadNormParams {
    head_dim: u32,
    eps: f32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: HeadNormParams;
@group(0) @binding(1) var<storage, read_write> data: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;

var<workgroup> sh_sum: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let hd = params.head_dim;
    let base = wid.x * hd;
    var acc: f32 = 0.0;
    var d: u32 = tid;
    while (d < hd) {
        let v = data[base + d];
        acc += v * v;
        d += 64u;
    }
    sh_sum[tid] = acc;
    workgroupBarrier();

    var stride: u32 = 32u;
    while (stride > 0u) {
        if (tid < stride) {
            sh_sum[tid] += sh_sum[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    let inv_rms = inverseSqrt(sh_sum[0] / f32(hd) + params.eps);
    d = tid;
    while (d < hd) {
        data[base + d] = data[base + d] * inv_rms * weight[d];
        d += 64u;
    }
}
"#;

/// WGSL in-place RoPE on Q and K heads + write K and V into persistent VRAM KV-cache at `pos`.
/// Supports proportional RoPE (`rotary_pairs <= head_dim / 2`) and KV-shared consumer layers (`kv_shared != 0`).
const ROPE_AND_KV_APPEND_WGSL: &str = r#"
struct TokenStepParams {
    pos: u32,
    seq_len: u32,
    _pad0: u32,
    _pad1: u32,
};

struct LayerAttnParams {
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    kv_dim: u32,
    rotary_pairs: u32,
    sliding_window: u32,
    attn_scale: f32,
    rope_attention_factor: f32,
    kv_shared: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> sp: TokenStepParams;
@group(0) @binding(1) var<uniform> lp: LayerAttnParams;
@group(0) @binding(2) var<storage, read_write> q_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> k_buf: array<f32>;
@group(0) @binding(4) var<storage, read> v_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> kv_k: array<f32>;
@group(0) @binding(6) var<storage, read_write> kv_v: array<f32>;
@group(0) @binding(7) var<storage, read> rope_inv_freq: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half = lp.head_dim >> 1u;
    let total_q_pairs = lp.num_heads * half;
    let total_k_pairs = lp.num_kv_heads * half;
    let idx = gid.x;

    // 1. Apply RoPE to Q
    if (idx < total_q_pairs) {
        let h = idx / half;
        let i = idx % half;
        if (i < lp.rotary_pairs) {
            let angle = f32(sp.pos) * rope_inv_freq[i];
            let c = cos(angle) * lp.rope_attention_factor;
            let s = sin(angle) * lp.rope_attention_factor;
            let off = h * lp.head_dim;
            let x0 = q_buf[off + i];
            let x1 = q_buf[off + i + half];
            q_buf[off + i] = x0 * c - x1 * s;
            q_buf[off + i + half] = x0 * s + x1 * c;
        }
    }

    // 2. Apply RoPE to K and write both K and V into persistent KV-cache slot `sp.pos`
    if (lp.kv_shared == 0u && idx < total_k_pairs) {
        let kh = idx / half;
        let i = idx % half;
        let off = kh * lp.head_dim;
        let x0 = k_buf[off + i];
        let x1 = k_buf[off + i + half];
        var r0 = x0;
        var r1 = x1;
        if (i < lp.rotary_pairs) {
            let angle = f32(sp.pos) * rope_inv_freq[i];
            let c = cos(angle) * lp.rope_attention_factor;
            let s = sin(angle) * lp.rope_attention_factor;
            r0 = x0 * c - x1 * s;
            r1 = x0 * s + x1 * c;
            k_buf[off + i] = r0;
            k_buf[off + i + half] = r1;
        }

        let cache_base = sp.pos * lp.kv_dim + off;
        kv_k[cache_base + i] = r0;
        kv_k[cache_base + i + half] = r1;
        kv_v[cache_base + i] = v_buf[off + i];
        kv_v[cache_base + i + half] = v_buf[off + i + half];
    }
}
"#;

/// WGSL Grouped-Query Attention (causal or sliding-window, online softmax across arbitrary seq_len, `head_dim <= 512`).
/// 1 workgroup per query head `h` (`@workgroup_size(64)`).
const GQA_ATTN_WGSL: &str = r#"
struct TokenStepParams {
    pos: u32,
    seq_len: u32,
    _pad0: u32,
    _pad1: u32,
};

struct LayerAttnParams {
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    kv_dim: u32,
    rotary_pairs: u32,
    sliding_window: u32,
    attn_scale: f32,
    rope_attention_factor: f32,
    kv_shared: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> sp: TokenStepParams;
@group(0) @binding(1) var<uniform> lp: LayerAttnParams;
@group(0) @binding(2) var<storage, read> q_buf: array<f32>;
@group(0) @binding(3) var<storage, read> kv_k: array<f32>;
@group(0) @binding(4) var<storage, read> kv_v: array<f32>;
@group(0) @binding(5) var<storage, read_write> attn_out: array<f32>;

var<workgroup> sh_dot: array<f32, 64>;
var<workgroup> sh_prob: f32;
var<workgroup> sh_alpha: f32;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h = wid.x;
    if (h >= lp.num_heads) {
        return;
    }
    let tid = lid.x;
    let kv_groups = lp.num_heads / lp.num_kv_heads;
    let kv_h = h / kv_groups;
    let q_off = h * lp.head_dim;
    let kv_off = kv_h * lp.head_dim;

    // Each thread accumulates output elements `d = tid, tid + 64, ...` (up to head_dim <= 512 -> 8 regs).
    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;
    var acc4: f32 = 0.0;
    var acc5: f32 = 0.0;
    var acc6: f32 = 0.0;
    var acc7: f32 = 0.0;

    var running_max: f32 = -1e30;
    var running_sum: f32 = 0.0;

    var t_start: u32 = 0u;
    if (lp.sliding_window > 0u && sp.seq_len > lp.sliding_window) {
        t_start = sp.seq_len - lp.sliding_window;
    }

    for (var t: u32 = t_start; t < sp.seq_len; t = t + 1u) {
        let k_base = t * lp.kv_dim + kv_off;
        var part: f32 = 0.0;
        var d = tid;
        while (d < lp.head_dim) {
            part = part + q_buf[q_off + d] * kv_k[k_base + d];
            d = d + 64u;
        }
        sh_dot[tid] = part;
        workgroupBarrier();

        var s: u32 = 32u;
        while (s > 0u) {
            if (tid < s) {
                sh_dot[tid] = sh_dot[tid] + sh_dot[tid + s];
            }
            workgroupBarrier();
            s = s >> 1u;
        }

        if (tid == 0u) {
            let score = sh_dot[0] * lp.attn_scale;
            let new_max = max(running_max, score);
            let alpha = exp(running_max - new_max);
            let p = exp(score - new_max);
            running_sum = running_sum * alpha + p;
            running_max = new_max;
            sh_alpha = alpha;
            sh_prob = p;
        }
        workgroupBarrier();

        let alpha = sh_alpha;
        let p = sh_prob;
        let v_base = t * lp.kv_dim + kv_off;
        if (tid < lp.head_dim) {
            acc0 = acc0 * alpha + p * kv_v[v_base + tid];
        }
        if (tid + 64u < lp.head_dim) {
            acc1 = acc1 * alpha + p * kv_v[v_base + tid + 64u];
        }
        if (tid + 128u < lp.head_dim) {
            acc2 = acc2 * alpha + p * kv_v[v_base + tid + 128u];
        }
        if (tid + 192u < lp.head_dim) {
            acc3 = acc3 * alpha + p * kv_v[v_base + tid + 192u];
        }
        if (tid + 256u < lp.head_dim) {
            acc4 = acc4 * alpha + p * kv_v[v_base + tid + 256u];
        }
        if (tid + 320u < lp.head_dim) {
            acc5 = acc5 * alpha + p * kv_v[v_base + tid + 320u];
        }
        if (tid + 384u < lp.head_dim) {
            acc6 = acc6 * alpha + p * kv_v[v_base + tid + 384u];
        }
        if (tid + 448u < lp.head_dim) {
            acc7 = acc7 * alpha + p * kv_v[v_base + tid + 448u];
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        sh_alpha = 1.0 / max(running_sum, 1e-30);
    }
    workgroupBarrier();
    let inv_sum = sh_alpha;

    if (tid < lp.head_dim) {
        attn_out[q_off + tid] = acc0 * inv_sum;
    }
    if (tid + 64u < lp.head_dim) {
        attn_out[q_off + tid + 64u] = acc1 * inv_sum;
    }
    if (tid + 128u < lp.head_dim) {
        attn_out[q_off + tid + 128u] = acc2 * inv_sum;
    }
    if (tid + 192u < lp.head_dim) {
        attn_out[q_off + tid + 192u] = acc3 * inv_sum;
    }
    if (tid + 256u < lp.head_dim) {
        attn_out[q_off + tid + 256u] = acc4 * inv_sum;
    }
    if (tid + 320u < lp.head_dim) {
        attn_out[q_off + tid + 320u] = acc5 * inv_sum;
    }
    if (tid + 384u < lp.head_dim) {
        attn_out[q_off + tid + 384u] = acc6 * inv_sum;
    }
    if (tid + 448u < lp.head_dim) {
        attn_out[q_off + tid + 448u] = acc7 * inv_sum;
    }
}
"#;

/// WGSL in-place RoPE on Q and K heads + per-head symmetric INT8 quantization into packed VRAM KV-cache (`~3.88x` smaller KV VRAM).
/// Supports `head_dim <= 512`, proportional RoPE (`rotary_pairs`), and KV sharing (`kv_shared != 0`).
/// Dispatched with `max(num_heads, num_kv_heads)` workgroups (`@workgroup_size(64)`).
const ROPE_AND_KV_APPEND_INT8_WGSL: &str = r#"
struct TokenStepParams {
    pos: u32,
    seq_len: u32,
    _pad0: u32,
    _pad1: u32,
};

struct LayerAttnParams {
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    kv_dim: u32,
    rotary_pairs: u32,
    sliding_window: u32,
    attn_scale: f32,
    rope_attention_factor: f32,
    kv_shared: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> sp: TokenStepParams;
@group(0) @binding(1) var<uniform> lp: LayerAttnParams;
@group(0) @binding(2) var<storage, read_write> q_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> k_buf: array<f32>;
@group(0) @binding(4) var<storage, read> v_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> kv_k_i8: array<u32>;
@group(0) @binding(6) var<storage, read_write> kv_v_i8: array<u32>;
@group(0) @binding(7) var<storage, read_write> kv_scales: array<f32>;
@group(0) @binding(8) var<storage, read> rope_inv_freq: array<f32>;

var<workgroup> sh_k: array<f32, 512>;
var<workgroup> sh_v: array<f32, 512>;
var<workgroup> sh_mk: array<f32, 64>;
var<workgroup> sh_mv: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let head = wid.x;
    let tid = lid.x;
    let half = lp.head_dim >> 1u;

    // 1. Apply RoPE to Q head `head`
    if (head < lp.num_heads) {
        let q_off = head * lp.head_dim;
        var i = tid;
        while (i < lp.rotary_pairs) {
            let angle = f32(sp.pos) * rope_inv_freq[i];
            let c = cos(angle) * lp.rope_attention_factor;
            let s = sin(angle) * lp.rope_attention_factor;
            let x0 = q_buf[q_off + i];
            let x1 = q_buf[q_off + i + half];
            q_buf[q_off + i] = x0 * c - x1 * s;
            q_buf[q_off + i + half] = x0 * s + x1 * c;
            i = i + 64u;
        }
    }

    // 2. Apply RoPE to K head `head`, quantize K & V to per-head symmetric INT8, pack 4x i8/u32
    if (lp.kv_shared == 0u && head < lp.num_kv_heads) {
        let kv_off = head * lp.head_dim;
        var i = tid;
        while (i < half) {
            let x0 = k_buf[kv_off + i];
            let x1 = k_buf[kv_off + i + half];
            var r0 = x0;
            var r1 = x1;
            if (i < lp.rotary_pairs) {
                let angle = f32(sp.pos) * rope_inv_freq[i];
                let c = cos(angle) * lp.rope_attention_factor;
                let s = sin(angle) * lp.rope_attention_factor;
                r0 = x0 * c - x1 * s;
                r1 = x0 * s + x1 * c;
                k_buf[kv_off + i] = r0;
                k_buf[kv_off + i + half] = r1;
            }
            sh_k[i] = r0;
            sh_k[i + half] = r1;
            sh_v[i] = v_buf[kv_off + i];
            sh_v[i + half] = v_buf[kv_off + i + half];
            i = i + 64u;
        }
        workgroupBarrier();

        var loc_mk: f32 = 0.0;
        var loc_mv: f32 = 0.0;
        var d = tid;
        while (d < lp.head_dim) {
            loc_mk = max(loc_mk, abs(sh_k[d]));
            loc_mv = max(loc_mv, abs(sh_v[d]));
            d = d + 64u;
        }
        sh_mk[tid] = loc_mk;
        sh_mv[tid] = loc_mv;
        workgroupBarrier();

        var st: u32 = 32u;
        while (st > 0u) {
            if (tid < st) {
                sh_mk[tid] = max(sh_mk[tid], sh_mk[tid + st]);
                sh_mv[tid] = max(sh_mv[tid], sh_mv[tid + st]);
            }
            workgroupBarrier();
            st = st >> 1u;
        }

        let k_scale = select(sh_mk[0] / 127.0, 0.0, sh_mk[0] <= 0.0);
        let v_scale = select(sh_mv[0] / 127.0, 0.0, sh_mv[0] <= 0.0);
        let inv_ks = select(1.0 / k_scale, 0.0, k_scale <= 0.0);
        let inv_vs = select(1.0 / v_scale, 0.0, v_scale <= 0.0);

        if (tid == 0u) {
            let s_base = (sp.pos * lp.num_kv_heads + head) * 2u;
            kv_scales[s_base] = k_scale;
            kv_scales[s_base + 1u] = v_scale;
        }

        let words_per_head = lp.head_dim >> 2u;
        let words_per_tok = lp.kv_dim >> 2u;
        let cache_word_base = sp.pos * words_per_tok + head * words_per_head;
        var w_idx = tid;
        while (w_idx < words_per_head) {
            let b = w_idx << 2u;
            var pk: u32 = 0u;
            var pv: u32 = 0u;
            for (var j: u32 = 0u; j < 4u; j = j + 1u) {
                let qk = u32(i32(clamp(round(sh_k[b + j] * inv_ks), -127.0, 127.0))) & 0xFFu;
                let qv = u32(i32(clamp(round(sh_v[b + j] * inv_vs), -127.0, 127.0))) & 0xFFu;
                pk = pk | (qk << (j * 8u));
                pv = pv | (qv << (j * 8u));
            }
            kv_k_i8[cache_word_base + w_idx] = pk;
            kv_v_i8[cache_word_base + w_idx] = pv;
            w_idx = w_idx + 64u;
        }
    }
}
"#;

/// WGSL Grouped-Query Attention reading packed per-head symmetric INT8 KV-cache directly in VRAM (`head_dim <= 512`).
const GQA_ATTN_INT8_WGSL: &str = r#"
struct TokenStepParams {
    pos: u32,
    seq_len: u32,
    _pad0: u32,
    _pad1: u32,
};

struct LayerAttnParams {
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    kv_dim: u32,
    rotary_pairs: u32,
    sliding_window: u32,
    attn_scale: f32,
    rope_attention_factor: f32,
    kv_shared: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> sp: TokenStepParams;
@group(0) @binding(1) var<uniform> lp: LayerAttnParams;
@group(0) @binding(2) var<storage, read> q_buf: array<f32>;
@group(0) @binding(3) var<storage, read> kv_k_i8: array<u32>;
@group(0) @binding(4) var<storage, read> kv_v_i8: array<u32>;
@group(0) @binding(5) var<storage, read> kv_scales: array<f32>;
@group(0) @binding(6) var<storage, read_write> attn_out: array<f32>;

var<workgroup> sh_dot: array<f32, 64>;
var<workgroup> sh_prob: f32;
var<workgroup> sh_alpha: f32;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h = wid.x;
    if (h >= lp.num_heads) {
        return;
    }
    let tid = lid.x;
    let kv_groups = lp.num_heads / lp.num_kv_heads;
    let kv_h = h / kv_groups;
    let q_off = h * lp.head_dim;
    let words_per_head = lp.head_dim >> 2u;
    let words_per_tok = lp.kv_dim >> 2u;

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;
    var acc4: f32 = 0.0;
    var acc5: f32 = 0.0;
    var acc6: f32 = 0.0;
    var acc7: f32 = 0.0;

    var running_max: f32 = -1e30;
    var running_sum: f32 = 0.0;

    var t_start: u32 = 0u;
    if (lp.sliding_window > 0u && sp.seq_len > lp.sliding_window) {
        t_start = sp.seq_len - lp.sliding_window;
    }

    for (var t: u32 = t_start; t < sp.seq_len; t = t + 1u) {
        let word_base = t * words_per_tok + kv_h * words_per_head;
        let s_base = (t * lp.num_kv_heads + kv_h) * 2u;
        let k_scale = kv_scales[s_base];
        let v_scale = kv_scales[s_base + 1u];

        var part: f32 = 0.0;
        var d = tid;
        while (d < lp.head_dim) {
            let w = kv_k_i8[word_base + (d >> 2u)];
            let kv = f32(extractBits(i32(w), (d & 3u) * 8u, 8u)) * k_scale;
            part = part + q_buf[q_off + d] * kv;
            d = d + 64u;
        }
        sh_dot[tid] = part;
        workgroupBarrier();

        var s: u32 = 32u;
        while (s > 0u) {
            if (tid < s) {
                sh_dot[tid] = sh_dot[tid] + sh_dot[tid + s];
            }
            workgroupBarrier();
            s = s >> 1u;
        }

        if (tid == 0u) {
            let score = sh_dot[0] * lp.attn_scale;
            let new_max = max(running_max, score);
            let alpha = exp(running_max - new_max);
            let p = exp(score - new_max);
            running_sum = running_sum * alpha + p;
            running_max = new_max;
            sh_alpha = alpha;
            sh_prob = p;
        }
        workgroupBarrier();

        let alpha = sh_alpha;
        let p_scaled = sh_prob * v_scale;
        if (tid < lp.head_dim) {
            let w = kv_v_i8[word_base + (tid >> 2u)];
            acc0 = acc0 * alpha + p_scaled * f32(extractBits(i32(w), (tid & 3u) * 8u, 8u));
        }
        if (tid + 64u < lp.head_dim) {
            let d1 = tid + 64u;
            let w = kv_v_i8[word_base + (d1 >> 2u)];
            acc1 = acc1 * alpha + p_scaled * f32(extractBits(i32(w), (d1 & 3u) * 8u, 8u));
        }
        if (tid + 128u < lp.head_dim) {
            let d2 = tid + 128u;
            let w = kv_v_i8[word_base + (d2 >> 2u)];
            acc2 = acc2 * alpha + p_scaled * f32(extractBits(i32(w), (d2 & 3u) * 8u, 8u));
        }
        if (tid + 192u < lp.head_dim) {
            let d3 = tid + 192u;
            let w = kv_v_i8[word_base + (d3 >> 2u)];
            acc3 = acc3 * alpha + p_scaled * f32(extractBits(i32(w), (d3 & 3u) * 8u, 8u));
        }
        if (tid + 256u < lp.head_dim) {
            let d4 = tid + 256u;
            let w = kv_v_i8[word_base + (d4 >> 2u)];
            acc4 = acc4 * alpha + p_scaled * f32(extractBits(i32(w), (d4 & 3u) * 8u, 8u));
        }
        if (tid + 320u < lp.head_dim) {
            let d5 = tid + 320u;
            let w = kv_v_i8[word_base + (d5 >> 2u)];
            acc5 = acc5 * alpha + p_scaled * f32(extractBits(i32(w), (d5 & 3u) * 8u, 8u));
        }
        if (tid + 384u < lp.head_dim) {
            let d6 = tid + 384u;
            let w = kv_v_i8[word_base + (d6 >> 2u)];
            acc6 = acc6 * alpha + p_scaled * f32(extractBits(i32(w), (d6 & 3u) * 8u, 8u));
        }
        if (tid + 448u < lp.head_dim) {
            let d7 = tid + 448u;
            let w = kv_v_i8[word_base + (d7 >> 2u)];
            acc7 = acc7 * alpha + p_scaled * f32(extractBits(i32(w), (d7 & 3u) * 8u, 8u));
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        sh_alpha = 1.0 / max(running_sum, 1e-30);
    }
    workgroupBarrier();
    let inv_sum = sh_alpha;

    if (tid < lp.head_dim) {
        attn_out[q_off + tid] = acc0 * inv_sum;
    }
    if (tid + 64u < lp.head_dim) {
        attn_out[q_off + tid + 64u] = acc1 * inv_sum;
    }
    if (tid + 128u < lp.head_dim) {
        attn_out[q_off + tid + 128u] = acc2 * inv_sum;
    }
    if (tid + 192u < lp.head_dim) {
        attn_out[q_off + tid + 192u] = acc3 * inv_sum;
    }
    if (tid + 256u < lp.head_dim) {
        attn_out[q_off + tid + 256u] = acc4 * inv_sum;
    }
    if (tid + 320u < lp.head_dim) {
        attn_out[q_off + tid + 320u] = acc5 * inv_sum;
    }
    if (tid + 384u < lp.head_dim) {
        attn_out[q_off + tid + 384u] = acc6 * inv_sum;
    }
    if (tid + 448u < lp.head_dim) {
        attn_out[q_off + tid + 448u] = acc7 * inv_sum;
    }
}
"#;

/// WGSL SwiGLU activation: `gate[i] = silu(gate[i]) * up[i]`.
const SWIGLU_WGSL: &str = r#"
struct Params {
    len: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> gate: array<f32>;
@group(0) @binding(2) var<storage, read> up: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.len) {
        return;
    }
    let g = gate[i];
    gate[i] = (g / (1.0 + exp(-g))) * up[i];
}
"#;

/// WGSL GeGLU (`gelu_pytorch_tanh`) activation: `gate[i] = gelu_tanh(gate[i]) * up[i]`.
const GEGLU_TANH_WGSL: &str = r#"
struct Params {
    len: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> gate: array<f32>;
@group(0) @binding(2) var<storage, read> up: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.len) {
        return;
    }
    let g = gate[i];
    let inner = clamp(0.7978845608 * (g + 0.044715 * g * g * g), -15.0, 15.0);
    gate[i] = (0.5 * g * (1.0 + tanh(inner))) * up[i];
}
"#;

/// WGSL offset GeGLU activation for Per-Layer Embeddings: `gate[i] = gelu_tanh(gate[i]) * ple[offset + i]`.
const GEGLU_TANH_OFFSET_WGSL: &str = r#"
struct SliceParams {
    len: u32,
    offset: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: SliceParams;
@group(0) @binding(1) var<storage, read_write> gate: array<f32>;
@group(0) @binding(2) var<storage, read> ple: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.len) {
        return;
    }
    let g = gate[i];
    let inner = clamp(0.7978845608 * (g + 0.044715 * g * g * g), -15.0, 15.0);
    gate[i] = (0.5 * g * (1.0 + tanh(inner))) * ple[params.offset + i];
}
"#;

/// WGSL in-place vector addition: `dst[i] = dst[i] + src[i]` (residuals, biases, ECHO adapters).
const VEC_ADD_WGSL: &str = r#"
struct Params {
    len: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<storage, read> src: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.len) {
        return;
    }
    dst[i] = dst[i] + src[i];
}
"#;

/// WGSL vector copy: `dst[i] = src[i]` (used for Gemma 4 `attention_k_eq_v` raw K -> V copy).
const VEC_COPY_WGSL: &str = r#"
struct Params {
    len: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<storage, read> src: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.len) {
        return;
    }
    dst[i] = src[i];
}
"#;

/// WGSL in-place scalar multiplication: `dst[i] = dst[i] * scale` (Gemma 4 `layer_scalar`).
const VEC_SCALE_WGSL: &str = r#"
struct ScaleParams {
    len: u32,
    scale: f32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: ScaleParams;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.len) {
        return;
    }
    dst[i] = dst[i] * params.scale;
}
"#;

/// Configuration for a Full GPU-Resident Transformer model.
#[derive(Debug, Clone)]
pub struct GpuFullConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub ple_dim: usize,
    pub final_logit_softcapping: Option<f64>,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub rope_inv_freq: Vec<f32>,
    pub rope_attention_factor: f32,
    pub max_kv_len: usize,
}

/// GPU-resident linear projection supported inside a single-submission Full GPU forward pass.
pub enum GpuFullOperator {
    Single(Arc<PersistentGpuMatrix>),
    EchoLowRank {
        base: Arc<PersistentGpuMatrix>,
        left: Arc<PersistentGpuMatrix>,
        right: Arc<PersistentGpuMatrix>,
    },
}

/// Layer weights, heterogeneous dimensions, & optional biases/norms handed to [`GpuFullModel::new`].
pub struct GpuFullLayerSpec {
    pub head_dim: usize,
    pub num_kv_heads: usize,
    pub intermediate_size: usize,
    pub sliding_window: Option<usize>,
    pub attn_scale: Option<f32>,
    pub rope_inv_freq: Vec<f32>,
    pub rotary_pairs: Option<usize>,
    pub rope_attention_factor: Option<f32>,
    pub kv_shared_from: Option<usize>,
    pub k_eq_v: bool,
    pub v_norm_no_scale: bool,
    pub input_norm: Vec<f64>,
    pub post_operator_norm: Option<Vec<f64>>,
    pub q_proj: GpuFullOperator,
    pub q_bias: Option<Vec<f64>>,
    pub q_norm: Option<Vec<f64>>,
    pub k_proj: Option<GpuFullOperator>,
    pub k_bias: Option<Vec<f64>>,
    pub k_norm: Option<Vec<f64>>,
    pub v_proj: Option<GpuFullOperator>,
    pub v_bias: Option<Vec<f64>>,
    pub o_proj: GpuFullOperator,
    pub post_attn_norm: Vec<f64>,
    pub post_ffn_norm: Option<Vec<f64>>,
    pub gate_proj: GpuFullOperator,
    pub up_proj: GpuFullOperator,
    pub down_proj: GpuFullOperator,
    pub use_gelu_tanh: bool,
    pub ple_gate: Option<GpuFullOperator>,
    pub ple_proj: Option<GpuFullOperator>,
    pub post_ple_norm: Option<Vec<f64>>,
    pub layer_scalar: Option<f32>,
}

/// Precision mode for GPU-resident persistent VRAM KV-cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GpuKvMode {
    /// Full-precision FP32 KV-cache in VRAM.
    #[default]
    Fp32,
    /// Per-head symmetric INT8 KV-cache in VRAM (`~3.88x` smaller KV VRAM for long context on 8 GB GPUs).
    Int8,
}

/// Persistent GPU-resident KV-cache (`FP32` or packed `INT8` in VRAM).
pub struct GpuKvCache {
    mode: GpuKvMode,
    max_kv_len: usize,
    seq_len: usize,
    kv_bytes: u64,
    _k_bufs: Vec<Option<wgpu::Buffer>>,
    _v_bufs: Vec<Option<wgpu::Buffer>>,
    _scale_bufs: Vec<Option<wgpu::Buffer>>,
    rope_kv_bgs: Vec<wgpu::BindGroup>,
    attn_bgs: Vec<wgpu::BindGroup>,
}

impl GpuKvCache {
    pub fn mode(&self) -> GpuKvMode {
        self.mode
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn max_kv_len(&self) -> usize {
        self.max_kv_len
    }

    pub fn vram_bytes(&self) -> u64 {
        self.kv_bytes
    }

    pub fn reset(&mut self) {
        self.seq_len = 0;
    }

    /// Rewind the logical sequence length to `new_seq_len` (O(1) VRAM prefix reuse).
    pub fn truncate(&mut self, new_seq_len: usize) {
        self.seq_len = self.seq_len.min(new_seq_len);
    }
}

/// Number of prompt tokens batched per GPU `CommandEncoder` submission during zero-`lm_head` prefill.
pub const GPU_PREFILL_CHUNK_SIZE: usize = 16;

struct BoundMatvec {
    matrix: Arc<PersistentGpuMatrix>,
    hadamard_bg: Option<(wgpu::BindGroup, u32, bool)>,
    matvec_bgs: Vec<(wgpu::BindGroup, u32)>,
    _extra_bufs: Vec<wgpu::Buffer>,
}

struct BoundOperator {
    primary: BoundMatvec,
    echo_right: Option<BoundMatvec>,
    echo_left: Option<BoundMatvec>,
    echo_add_bg: Option<(wgpu::BindGroup, u32)>,
}

#[derive(Clone, Copy)]
struct LayerAttnMeta {
    head_dim: usize,
    num_kv_heads: usize,
    kv_dim: usize,
    kv_shared_from: Option<usize>,
}

struct BoundLayer {
    num_kv_heads: usize,
    rope_wg: u32,
    inter_wg: u32,
    kv_shared: bool,
    attn_params_buf: wgpu::Buffer,
    rope_inv_freq_buf: wgpu::Buffer,
    input_norm_bg: wgpu::BindGroup,
    q_proj: BoundOperator,
    q_bias_add: Option<(wgpu::BindGroup, u32)>,
    q_norm_bg: Option<wgpu::BindGroup>,
    k_proj: Option<BoundOperator>,
    k_bias_add: Option<(wgpu::BindGroup, u32)>,
    k_to_v_copy: Option<(wgpu::BindGroup, u32)>,
    k_norm_bg: Option<wgpu::BindGroup>,
    v_proj: Option<BoundOperator>,
    v_bias_add: Option<(wgpu::BindGroup, u32)>,
    v_norm_bg: Option<wgpu::BindGroup>,
    o_proj: BoundOperator,
    post_operator_norm_bg: Option<wgpu::BindGroup>,
    post_attn_norm_bg: wgpu::BindGroup,
    gate_proj: BoundOperator,
    up_proj: BoundOperator,
    mlp_act_bg: wgpu::BindGroup,
    use_gelu_tanh: bool,
    down_proj: BoundOperator,
    post_ffn_norm_bg: Option<wgpu::BindGroup>,
    ple_gate_op: Option<BoundOperator>,
    ple_act_bg: Option<(wgpu::BindGroup, u32)>,
    ple_proj_op: Option<BoundOperator>,
    post_ple_norm_bg: Option<wgpu::BindGroup>,
    layer_scalar_bg: Option<(wgpu::BindGroup, u32)>,
    _owned_bufs: Vec<wgpu::Buffer>,
}

/// Complete Full or Split-Prefix GPU-Resident Transformer runtime executing GPU-resident layers
/// in a single `CommandEncoder` submission per token with zero intermediate layer readbacks.
pub struct GpuFullModel {
    engine: Arc<WgpuMatvecEngine>,
    config: GpuFullConfig,
    layer_meta: Vec<LayerAttnMeta>,
    pipeline_rmsnorm: wgpu::ComputePipeline,
    pipeline_head_rmsnorm: wgpu::ComputePipeline,
    pipeline_hadamard: wgpu::ComputePipeline,
    pipeline_hadamard_64: wgpu::ComputePipeline,
    pipeline_rope_kv: wgpu::ComputePipeline,
    pipeline_gqa_attn: wgpu::ComputePipeline,
    pipeline_rope_kv_int8: wgpu::ComputePipeline,
    pipeline_gqa_attn_int8: wgpu::ComputePipeline,
    pipeline_swiglu: wgpu::ComputePipeline,
    pipeline_geglu_tanh: wgpu::ComputePipeline,
    pipeline_geglu_tanh_offset: wgpu::ComputePipeline,
    pipeline_vec_add: wgpu::ComputePipeline,
    pipeline_vec_copy: wgpu::ComputePipeline,
    pipeline_vec_scale: wgpu::ComputePipeline,
    bgl_rope_kv: wgpu::BindGroupLayout,
    bgl_gqa_attn: wgpu::BindGroupLayout,
    bgl_rope_kv_int8: wgpu::BindGroupLayout,
    bgl_gqa_attn_int8: wgpu::BindGroupLayout,
    step_params_buf: wgpu::Buffer,
    ple_step_buf: wgpu::Buffer,
    prefill_embed_stage_buf: wgpu::Buffer,
    prefill_step_stage_buf: wgpu::Buffer,
    prefill_ple_stage_buf: wgpu::Buffer,
    hidden_buf: wgpu::Buffer,
    hidden_readback_buf: wgpu::Buffer,
    q_buf: wgpu::Buffer,
    k_buf: wgpu::Buffer,
    v_buf: wgpu::Buffer,
    attn_out_buf: wgpu::Buffer,
    logits_buf: Option<wgpu::Buffer>,
    logits_readback_buf: Option<wgpu::Buffer>,
    attn_res_add_bg: wgpu::BindGroup,
    mlp_res_add_bg: wgpu::BindGroup,
    norm_res_add_bg: wgpu::BindGroup,
    final_norm_bg: Option<wgpu::BindGroup>,
    lm_head: Option<BoundOperator>,
    layers: Vec<BoundLayer>,
    _shared_bufs: Vec<wgpu::Buffer>,
    vram_runtime_bytes: u64,
}

fn pack_hadamard_signs_bits(cols: usize, seed: u64) -> Vec<u32> {
    let signs = hadamard_signs(cols, seed);
    let words = cols.div_ceil(32).max(1);
    let mut out = vec![0u32; words];
    for (i, &s) in signs.iter().enumerate() {
        if s < 0.0 {
            out[i >> 5] |= 1u32 << (i & 31);
        }
    }
    out
}

impl GpuFullModel {
    pub fn new(
        engine: Arc<WgpuMatvecEngine>,
        config: GpuFullConfig,
        layer_specs: Vec<GpuFullLayerSpec>,
        final_norm: Vec<f64>,
        lm_head: GpuFullOperator,
    ) -> Result<Self, GpuComputeError> {
        Self::new_with_split(engine, config, layer_specs, Some(final_norm), Some(lm_head))
    }

    /// Construct a GPU-resident Full or Split-Prefix runtime (`final_norm` / `lm_head` omitted
    /// when tail layers run on CPU in Adaptive Split Residency).
    pub fn new_with_split(
        engine: Arc<WgpuMatvecEngine>,
        config: GpuFullConfig,
        layer_specs: Vec<GpuFullLayerSpec>,
        final_norm: Option<Vec<f64>>,
        lm_head: Option<GpuFullOperator>,
    ) -> Result<Self, GpuComputeError> {
        let device = &engine.device;
        let max_layer_hd = layer_specs
            .iter()
            .map(|s| {
                if s.head_dim > 0 {
                    s.head_dim
                } else {
                    config.head_dim
                }
            })
            .fold(config.head_dim, usize::max);
        for spec in &layer_specs {
            let hd = if spec.head_dim > 0 {
                spec.head_dim
            } else {
                config.head_dim
            };
            if hd == 0 || hd > 512 || !hd.is_multiple_of(2) {
                return Err(GpuComputeError::DimensionExceedsScratch {
                    dim: hd,
                    max_dim: 512,
                });
            }
        }
        if max_layer_hd == 0 || max_layer_hd > 512 || !max_layer_hd.is_multiple_of(2) {
            return Err(GpuComputeError::DimensionExceedsScratch {
                dim: max_layer_hd,
                max_dim: 512,
            });
        }
        let max_q_dim = config.num_heads * max_layer_hd;
        let max_kv_dim = layer_specs
            .iter()
            .map(|s| {
                let hd = if s.head_dim > 0 {
                    s.head_dim
                } else {
                    config.head_dim
                };
                let kv = if s.num_kv_heads > 0 {
                    s.num_kv_heads
                } else {
                    config.num_kv_heads
                };
                kv * hd
            })
            .fold(config.num_kv_heads * config.head_dim, usize::max);
        let max_inter = layer_specs
            .iter()
            .map(|s| {
                if s.intermediate_size > 0 {
                    s.intermediate_size
                } else {
                    config.intermediate_size
                }
            })
            .fold(config.intermediate_size, usize::max);
        let max_inner = config
            .hidden_size
            .max(max_inter)
            .max(max_q_dim)
            .max(config.ple_dim);

        let mk_shader = |label, src: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            })
        };
        let sh_norm = mk_shader("qml-full-rmsnorm", RMSNORM_WGSL);
        let sh_head_norm = mk_shader("qml-full-head-rmsnorm", HEAD_RMSNORM_WGSL);
        let sh_had = mk_shader("qml-full-hadamard", HADAMARD_FWD_WGSL);
        let sh_had_64 = mk_shader("qml-full-hadamard-64", HADAMARD_FWD_64_WGSL);
        let sh_rope = mk_shader("qml-full-rope-kv", ROPE_AND_KV_APPEND_WGSL);
        let sh_attn = mk_shader("qml-full-gqa-attn", GQA_ATTN_WGSL);
        let sh_rope_i8 = mk_shader("qml-full-rope-kv-int8", ROPE_AND_KV_APPEND_INT8_WGSL);
        let sh_attn_i8 = mk_shader("qml-full-gqa-attn-int8", GQA_ATTN_INT8_WGSL);
        let sh_swiglu = mk_shader("qml-full-swiglu", SWIGLU_WGSL);
        let sh_geglu = mk_shader("qml-full-geglu-tanh", GEGLU_TANH_WGSL);
        let sh_geglu_off = mk_shader("qml-full-geglu-tanh-off", GEGLU_TANH_OFFSET_WGSL);
        let sh_add = mk_shader("qml-full-vec-add", VEC_ADD_WGSL);
        let sh_copy = mk_shader("qml-full-vec-copy", VEC_COPY_WGSL);
        let sh_scale = mk_shader("qml-full-vec-scale", VEC_SCALE_WGSL);

        let u_entry = |b| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let ro = |b| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let rw = |b| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let bgl_norm = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("full-norm-bgl"),
            entries: &[u_entry(0), ro(1), ro(2), rw(3)],
        });
        let bgl_head_norm = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("full-head-norm-bgl"),
            entries: &[u_entry(0), rw(1), ro(2)],
        });
        let bgl_had = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("full-had-bgl"),
            entries: &[u_entry(0), ro(1), ro(2), rw(3)],
        });
        let bgl_rope_kv = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("full-rope-kv-bgl"),
            entries: &[
                u_entry(0),
                u_entry(1),
                rw(2),
                rw(3),
                ro(4),
                rw(5),
                rw(6),
                ro(7),
            ],
        });
        let bgl_gqa_attn = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("full-gqa-attn-bgl"),
            entries: &[u_entry(0), u_entry(1), ro(2), ro(3), ro(4), rw(5)],
        });
        let bgl_rope_kv_int8 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("full-rope-kv-int8-bgl"),
            entries: &[
                u_entry(0),
                u_entry(1),
                rw(2),
                rw(3),
                ro(4),
                rw(5),
                rw(6),
                rw(7),
                ro(8),
            ],
        });
        let bgl_gqa_attn_int8 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("full-gqa-attn-int8-bgl"),
            entries: &[u_entry(0), u_entry(1), ro(2), ro(3), ro(4), ro(5), rw(6)],
        });
        let bgl_2vec = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("full-2vec-bgl"),
            entries: &[u_entry(0), rw(1), ro(2)],
        });
        let bgl_1vec = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("full-1vec-bgl"),
            entries: &[u_entry(0), rw(1)],
        });

        let mk_pipe = |label, bgl: &wgpu::BindGroupLayout, sh: &wgpu::ShaderModule| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[bgl],
                push_constant_ranges: &[],
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                module: sh,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let pipeline_rmsnorm = mk_pipe("full-rmsnorm-pipe", &bgl_norm, &sh_norm);
        let pipeline_head_rmsnorm =
            mk_pipe("full-head-rmsnorm-pipe", &bgl_head_norm, &sh_head_norm);
        let pipeline_hadamard = mk_pipe("full-had-pipe", &bgl_had, &sh_had);
        let pipeline_hadamard_64 = mk_pipe("full-had-64-pipe", &bgl_had, &sh_had_64);
        let pipeline_rope_kv = mk_pipe("full-rope-kv-pipe", &bgl_rope_kv, &sh_rope);
        let pipeline_gqa_attn = mk_pipe("full-gqa-attn-pipe", &bgl_gqa_attn, &sh_attn);
        let pipeline_rope_kv_int8 =
            mk_pipe("full-rope-kv-int8-pipe", &bgl_rope_kv_int8, &sh_rope_i8);
        let pipeline_gqa_attn_int8 =
            mk_pipe("full-gqa-attn-int8-pipe", &bgl_gqa_attn_int8, &sh_attn_i8);
        let pipeline_swiglu = mk_pipe("full-swiglu-pipe", &bgl_2vec, &sh_swiglu);
        let pipeline_geglu_tanh = mk_pipe("full-geglu-pipe", &bgl_2vec, &sh_geglu);
        let pipeline_geglu_tanh_offset = mk_pipe("full-geglu-off-pipe", &bgl_2vec, &sh_geglu_off);
        let pipeline_vec_add = mk_pipe("full-vec-add-pipe", &bgl_2vec, &sh_add);
        let pipeline_vec_copy = mk_pipe("full-vec-copy-pipe", &bgl_2vec, &sh_copy);
        let pipeline_vec_scale = mk_pipe("full-vec-scale-pipe", &bgl_1vec, &sh_scale);

        let f32_sz = std::mem::size_of::<f32>() as u64;
        let mk_buf = |label, elems: usize, extra: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (elems.max(1) as u64) * f32_sz,
                usage: wgpu::BufferUsages::STORAGE | extra,
                mapped_at_creation: false,
            })
        };

        let hidden_buf = mk_buf(
            "full-hidden",
            config.hidden_size,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        );
        let hidden_readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("full-hidden-readback"),
            size: (GPU_PREFILL_CHUNK_SIZE * config.hidden_size.max(1)) as u64 * f32_sz,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let norm_buf = mk_buf("full-norm", config.hidden_size, wgpu::BufferUsages::empty());
        let rot_buf = mk_buf("full-rot", max_inner, wgpu::BufferUsages::empty());
        let q_buf = mk_buf("full-q", max_q_dim, wgpu::BufferUsages::empty());
        let k_buf = mk_buf("full-k", max_kv_dim, wgpu::BufferUsages::empty());
        let v_buf = mk_buf("full-v", max_kv_dim, wgpu::BufferUsages::empty());
        let attn_out_buf = mk_buf("full-attn-out", max_q_dim, wgpu::BufferUsages::empty());
        let proj_tmp_buf = mk_buf(
            "full-proj-tmp",
            config.hidden_size,
            wgpu::BufferUsages::empty(),
        );
        let gate_buf = mk_buf("full-gate", max_inter, wgpu::BufferUsages::empty());
        let up_buf = mk_buf("full-up", max_inter, wgpu::BufferUsages::empty());
        let ple_act_buf = mk_buf(
            "full-ple-act",
            config.ple_dim.max(1),
            wgpu::BufferUsages::empty(),
        );
        let ple_step_elems = (layer_specs.len().max(1) * config.ple_dim).max(1);
        let ple_step_buf = mk_buf(
            "full-ple-step",
            ple_step_elems,
            wgpu::BufferUsages::COPY_DST,
        );
        let echo_mid_buf = mk_buf("full-echo-mid", 256, wgpu::BufferUsages::empty());
        let echo_delta_elems = if lm_head.is_some() {
            max_inner.max(config.vocab_size)
        } else {
            max_inner
        };
        let echo_delta_buf = mk_buf(
            "full-echo-delta",
            echo_delta_elems,
            wgpu::BufferUsages::empty(),
        );
        let logits_buf = lm_head.as_ref().map(|_| {
            mk_buf(
                "full-logits",
                config.vocab_size,
                wgpu::BufferUsages::COPY_SRC,
            )
        });
        let logits_readback_buf = lm_head.as_ref().map(|_| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("full-logits-readback"),
                size: (config.vocab_size.max(1) as u64) * f32_sz,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });

        let ones_head_f32 = vec![1.0_f32; max_layer_hd];
        let ones_head_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("full-ones-head"),
            contents: bytemuck::cast_slice(&ones_head_f32),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let default_attn_factor =
            if config.rope_attention_factor.is_finite() && config.rope_attention_factor > 0.0 {
                config.rope_attention_factor
            } else {
                1.0
            };

        let step_params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("full-step-params"),
            size: std::mem::size_of::<TokenStepParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let prefill_embed_stage_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("full-prefill-embed-stage"),
            size: (GPU_PREFILL_CHUNK_SIZE * config.hidden_size.max(1)) as u64 * f32_sz,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let prefill_step_stage_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("full-prefill-step-stage"),
            size: (GPU_PREFILL_CHUNK_SIZE * std::mem::size_of::<TokenStepParams>()) as u64,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let prefill_ple_stage_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("full-prefill-ple-stage"),
            size: (GPU_PREFILL_CHUNK_SIZE * ple_step_elems) as u64 * f32_sz,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let norm_params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("full-norm-params"),
            contents: bytemuck::bytes_of(&RmsNormParams {
                len: config.hidden_size as u32,
                eps: config.rms_norm_eps as f32,
                _pad0: 0,
                _pad1: 0,
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let hidden_len_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("full-hidden-len"),
            contents: bytemuck::bytes_of(&VecLenParams {
                len: config.hidden_size as u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let ple_len_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("full-ple-len"),
            contents: bytemuck::bytes_of(&VecLenParams {
                len: config.ple_dim.max(1) as u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let mut vram_runtime_bytes: u64 = ((config.hidden_size * (3 + GPU_PREFILL_CHUNK_SIZE * 2)
            + max_q_dim * 2
            + max_kv_dim * 2
            + max_inner
            + echo_delta_elems
            + max_inter * 2
            + ple_step_elems * (1 + GPU_PREFILL_CHUNK_SIZE)
            + max_layer_hd
            + if lm_head.is_some() {
                config.vocab_size * 2
            } else {
                0
            }
            + 256) as u64)
            * f32_sz;

        let bind_matvec = |mat: Arc<PersistentGpuMatrix>,
                           in_buf: &wgpu::Buffer,
                           out_buf: &wgpu::Buffer|
         -> BoundMatvec {
            let had = mat.hadamard();
            let mut extra = Vec::new();
            let (hadamard_bg, effective_in) = if had.is_enabled() && had.block_size <= 256 {
                let hp = HadamardParams {
                    len: mat.cols() as u32,
                    block_size: had.block_size as u32,
                    _pad0: 0,
                    _pad1: 0,
                };
                let hp_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("full-had-params"),
                    contents: bytemuck::bytes_of(&hp),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let sign_bits = pack_hadamard_signs_bits(mat.cols(), had.seed);
                let sb_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("full-had-signs"),
                    contents: bytemuck::cast_slice(&sign_bits),
                    usage: wgpu::BufferUsages::STORAGE,
                });
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("full-had-bg"),
                    layout: &bgl_had,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: hp_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: in_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: sb_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: rot_buf.as_entire_binding(),
                        },
                    ],
                });
                let wg = (mat.cols() as u32).div_ceil(had.block_size as u32);
                extra.push(hp_buf);
                extra.push(sb_buf);
                (Some((bg, wg, had.block_size <= 64)), &rot_buf)
            } else {
                (None, in_buf)
            };
            let matvec_bgs = mat.create_io_bind_groups(effective_in, out_buf);
            BoundMatvec {
                matrix: mat,
                hadamard_bg,
                matvec_bgs,
                _extra_bufs: extra,
            }
        };

        let bind_op = |op: GpuFullOperator,
                       in_buf: &wgpu::Buffer,
                       out_buf: &wgpu::Buffer,
                       out_len_buf: &wgpu::Buffer|
         -> BoundOperator {
            match op {
                GpuFullOperator::Single(m) => BoundOperator {
                    primary: bind_matvec(m, in_buf, out_buf),
                    echo_right: None,
                    echo_left: None,
                    echo_add_bg: None,
                },
                GpuFullOperator::EchoLowRank { base, left, right } => {
                    let rows = base.rows() as u32;
                    let primary = bind_matvec(base, in_buf, out_buf);
                    let echo_right = bind_matvec(right, in_buf, &echo_mid_buf);
                    let echo_left = bind_matvec(left, &echo_mid_buf, &echo_delta_buf);
                    let add_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("full-echo-add-bg"),
                        layout: &bgl_2vec,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: out_len_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: out_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: echo_delta_buf.as_entire_binding(),
                            },
                        ],
                    });
                    BoundOperator {
                        primary,
                        echo_right: Some(echo_right),
                        echo_left: Some(echo_left),
                        echo_add_bg: Some((add_bg, rows.div_ceil(64))),
                    }
                }
            }
        };

        let norm_res_add_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("norm-res-add-bg"),
            layout: &bgl_2vec,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: hidden_len_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: hidden_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: norm_buf.as_entire_binding(),
                },
            ],
        });

        let mut layer_meta = Vec::with_capacity(layer_specs.len());
        let mut layers = Vec::with_capacity(layer_specs.len());
        for (l_idx, spec) in layer_specs.into_iter().enumerate() {
            let l_hd = if spec.head_dim > 0 {
                spec.head_dim
            } else {
                config.head_dim
            };
            let l_kv_heads = if spec.num_kv_heads > 0 {
                spec.num_kv_heads
            } else {
                config.num_kv_heads
            };
            let l_kv_dim = l_kv_heads * l_hd;
            let l_q_dim = config.num_heads * l_hd;
            let l_inter = if spec.intermediate_size > 0 {
                spec.intermediate_size
            } else {
                config.intermediate_size
            };
            let l_half = l_hd / 2;

            if let Some(src) = spec.kv_shared_from
                && (src >= l_idx
                    || layer_meta
                        .get(src)
                        .is_none_or(|m: &LayerAttnMeta| m.kv_shared_from.is_some()))
            {
                return Err(GpuComputeError::DimensionExceedsScratch {
                    dim: src,
                    max_dim: l_idx,
                });
            }

            let l_inv_freq: Vec<f32> = if spec.rope_inv_freq.is_empty() {
                if l_hd == config.head_dim && config.rope_inv_freq.len() == l_half {
                    config.rope_inv_freq.clone()
                } else {
                    (0..l_half)
                        .map(|i| {
                            (1.0_f64 / config.rope_theta.powf((2 * i) as f64 / l_hd as f64)) as f32
                        })
                        .collect()
                }
            } else {
                let mut v = spec.rope_inv_freq.clone();
                if v.len() > l_half {
                    return Err(GpuComputeError::DimensionExceedsScratch {
                        dim: v.len(),
                        max_dim: l_half,
                    });
                }
                v.resize(l_half, 0.0);
                v
            };
            let rotary_pairs = spec.rotary_pairs.unwrap_or(l_half).min(l_half);
            let l_attn_factor = spec
                .rope_attention_factor
                .filter(|f| f.is_finite() && *f > 0.0)
                .unwrap_or(default_attn_factor);
            let l_attn_scale = spec
                .attn_scale
                .unwrap_or_else(|| 1.0 / (l_hd as f32).sqrt());
            let kv_shared = spec.kv_shared_from.is_some();

            layer_meta.push(LayerAttnMeta {
                head_dim: l_hd,
                num_kv_heads: l_kv_heads,
                kv_dim: l_kv_dim,
                kv_shared_from: spec.kv_shared_from,
            });

            let mut owned = Vec::new();
            let attn_params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("layer-attn-params"),
                contents: bytemuck::bytes_of(&LayerAttnParams {
                    num_heads: config.num_heads as u32,
                    num_kv_heads: l_kv_heads as u32,
                    head_dim: l_hd as u32,
                    kv_dim: l_kv_dim as u32,
                    rotary_pairs: rotary_pairs as u32,
                    sliding_window: spec.sliding_window.unwrap_or(0) as u32,
                    attn_scale: l_attn_scale,
                    rope_attention_factor: l_attn_factor,
                    kv_shared: u32::from(kv_shared),
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let rope_inv_freq_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("layer-rope-inv-freq"),
                contents: bytemuck::cast_slice(&l_inv_freq),
                usage: wgpu::BufferUsages::STORAGE,
            });
            vram_runtime_bytes += (l_inv_freq.len() as u64) * f32_sz;

            let head_norm_params_buf =
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("layer-head-norm-params"),
                    contents: bytemuck::bytes_of(&RmsNormParams {
                        len: l_hd as u32,
                        eps: config.rms_norm_eps as f32,
                        _pad0: 0,
                        _pad1: 0,
                    }),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let q_len_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("layer-q-len"),
                contents: bytemuck::bytes_of(&VecLenParams {
                    len: l_q_dim as u32,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let kv_len_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("layer-kv-len"),
                contents: bytemuck::bytes_of(&VecLenParams {
                    len: l_kv_dim as u32,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let inter_len_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("layer-inter-len"),
                contents: bytemuck::bytes_of(&VecLenParams {
                    len: l_inter as u32,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });

            let make_hidden_norm = |w_vec: Vec<f64>,
                                    src_buf: &wgpu::Buffer,
                                    dst_buf: &wgpu::Buffer|
             -> (wgpu::BindGroup, wgpu::Buffer, u64) {
                let wf32: Vec<f32> = w_vec.iter().map(|&v| v as f32).collect();
                let bytes = (wf32.len() as u64) * f32_sz;
                let w_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("layer-hidden-norm"),
                    contents: bytemuck::cast_slice(&wf32),
                    usage: wgpu::BufferUsages::STORAGE,
                });
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("layer-hidden-norm-bg"),
                    layout: &bgl_norm,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: norm_params_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: src_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: w_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: dst_buf.as_entire_binding(),
                        },
                    ],
                });
                (bg, w_buf, bytes)
            };

            let (input_norm_bg, in_norm_wbuf, in_norm_bytes) =
                make_hidden_norm(spec.input_norm, &hidden_buf, &norm_buf);
            owned.push(in_norm_wbuf);
            vram_runtime_bytes += in_norm_bytes;
            let post_operator_norm_bg = spec.post_operator_norm.map(|w| {
                let (bg, wbuf, bytes) = make_hidden_norm(w, &proj_tmp_buf, &norm_buf);
                owned.push(wbuf);
                vram_runtime_bytes += bytes;
                bg
            });
            let (post_attn_norm_bg, post_attn_wbuf, post_attn_bytes) =
                make_hidden_norm(spec.post_attn_norm, &hidden_buf, &norm_buf);
            owned.push(post_attn_wbuf);
            vram_runtime_bytes += post_attn_bytes;
            let post_ffn_norm_bg = spec.post_ffn_norm.map(|w| {
                let (bg, wbuf, bytes) = make_hidden_norm(w, &proj_tmp_buf, &norm_buf);
                owned.push(wbuf);
                vram_runtime_bytes += bytes;
                bg
            });

            let make_bias = |bias: Option<Vec<f64>>,
                             dst_buf: &wgpu::Buffer,
                             len_buf: &wgpu::Buffer|
             -> Option<(wgpu::BindGroup, u32, wgpu::Buffer)> {
                let b = bias?;
                let bf32: Vec<f32> = b.iter().map(|&v| v as f32).collect();
                let wg = (bf32.len() as u32).div_ceil(64);
                let b_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("layer-bias"),
                    contents: bytemuck::cast_slice(&bf32),
                    usage: wgpu::BufferUsages::STORAGE,
                });
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("layer-bias-bg"),
                    layout: &bgl_2vec,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: len_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: dst_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: b_buf.as_entire_binding(),
                        },
                    ],
                });
                Some((bg, wg, b_buf))
            };

            let q_bias_add = make_bias(spec.q_bias, &q_buf, &q_len_buf).map(|(bg, wg, buf)| {
                owned.push(buf);
                (bg, wg)
            });
            let k_bias_add = make_bias(spec.k_bias, &k_buf, &kv_len_buf).map(|(bg, wg, buf)| {
                owned.push(buf);
                (bg, wg)
            });
            let v_bias_add = make_bias(spec.v_bias, &v_buf, &kv_len_buf).map(|(bg, wg, buf)| {
                owned.push(buf);
                (bg, wg)
            });

            let make_head_norm = |norm: Option<Vec<f64>>,
                                  target_buf: &wgpu::Buffer|
             -> Option<(wgpu::BindGroup, wgpu::Buffer, u64)> {
                let w = norm?;
                let wf32: Vec<f32> = w.iter().map(|&v| v as f32).collect();
                let bytes = (wf32.len() as u64) * f32_sz;
                let w_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("layer-head-norm"),
                    contents: bytemuck::cast_slice(&wf32),
                    usage: wgpu::BufferUsages::STORAGE,
                });
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("layer-head-norm-bg"),
                    layout: &bgl_head_norm,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: head_norm_params_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: target_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: w_buf.as_entire_binding(),
                        },
                    ],
                });
                Some((bg, w_buf, bytes))
            };
            let q_norm_bg = make_head_norm(spec.q_norm, &q_buf).map(|(bg, buf, bytes)| {
                owned.push(buf);
                vram_runtime_bytes += bytes;
                bg
            });
            let k_norm_bg = make_head_norm(spec.k_norm, &k_buf).map(|(bg, buf, bytes)| {
                owned.push(buf);
                vram_runtime_bytes += bytes;
                bg
            });
            let v_norm_bg = if !kv_shared && spec.v_norm_no_scale {
                Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("layer-v-norm-noscale-bg"),
                    layout: &bgl_head_norm,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: head_norm_params_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: v_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: ones_head_buf.as_entire_binding(),
                        },
                    ],
                }))
            } else {
                None
            };

            let q_proj = bind_op(spec.q_proj, &norm_buf, &q_buf, &q_len_buf);
            let mut k_proj = spec
                .k_proj
                .map(|kp| bind_op(kp, &norm_buf, &k_buf, &kv_len_buf));
            let mut v_proj = spec
                .v_proj
                .map(|vp| bind_op(vp, &norm_buf, &v_buf, &kv_len_buf));
            let k_to_v_copy = if !kv_shared && v_proj.is_none() && spec.k_eq_v {
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("layer-k-to-v-bg"),
                    layout: &bgl_2vec,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: kv_len_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: v_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: k_buf.as_entire_binding(),
                        },
                    ],
                });
                Some((bg, (l_kv_dim as u32).div_ceil(64)))
            } else {
                None
            };

            let op_preserves_rot = |op: &BoundOperator| {
                op.echo_right
                    .as_ref()
                    .is_none_or(|m| m.hadamard_bg.is_none())
                    && op
                        .echo_left
                        .as_ref()
                        .is_none_or(|m| m.hadamard_bg.is_none())
            };
            if q_proj.primary.hadamard_bg.is_some() && op_preserves_rot(&q_proj) {
                let q_had = q_proj.primary.matrix.hadamard();
                let mut rot_valid = true;
                if let Some(kp) = k_proj.as_mut() {
                    if kp.primary.hadamard_bg.is_some() {
                        if kp.primary.matrix.hadamard() == q_had {
                            kp.primary.hadamard_bg = None;
                        } else {
                            rot_valid = false;
                        }
                    }
                    if !op_preserves_rot(kp) {
                        rot_valid = false;
                    }
                }
                if rot_valid
                    && let Some(vp) = v_proj.as_mut()
                    && vp.primary.hadamard_bg.is_some()
                    && vp.primary.matrix.hadamard() == q_had
                {
                    vp.primary.hadamard_bg = None;
                }
            }

            let gate_proj = bind_op(spec.gate_proj, &norm_buf, &gate_buf, &inter_len_buf);
            let mut up_proj = bind_op(spec.up_proj, &norm_buf, &up_buf, &inter_len_buf);
            if gate_proj.primary.hadamard_bg.is_some()
                && op_preserves_rot(&gate_proj)
                && up_proj.primary.hadamard_bg.is_some()
                && up_proj.primary.matrix.hadamard() == gate_proj.primary.matrix.hadamard()
            {
                up_proj.primary.hadamard_bg = None;
            }
            let mlp_act_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("layer-mlp-act-bg"),
                layout: &bgl_2vec,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: inter_len_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: gate_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: up_buf.as_entire_binding(),
                    },
                ],
            });

            let (ple_gate_op, ple_act_bg, ple_proj_op, post_ple_norm_bg) = if config.ple_dim > 0
                && let (Some(pg), Some(pp), Some(pn)) =
                    (spec.ple_gate, spec.ple_proj, spec.post_ple_norm)
            {
                let pg_op = bind_op(pg, &hidden_buf, &ple_act_buf, &ple_len_buf);
                let slice_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("layer-ple-slice"),
                    contents: bytemuck::bytes_of(&SliceOpParams {
                        len: config.ple_dim as u32,
                        offset: (l_idx * config.ple_dim) as u32,
                        _pad0: 0,
                        _pad1: 0,
                    }),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let act_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("layer-ple-act-bg"),
                    layout: &bgl_2vec,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: slice_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: ple_act_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: ple_step_buf.as_entire_binding(),
                        },
                    ],
                });
                owned.push(slice_buf);
                let pp_op = bind_op(pp, &ple_act_buf, &proj_tmp_buf, &hidden_len_buf);
                let (pn_bg, pn_wbuf, pn_bytes) = make_hidden_norm(pn, &proj_tmp_buf, &norm_buf);
                owned.push(pn_wbuf);
                vram_runtime_bytes += pn_bytes;
                (
                    Some(pg_op),
                    Some((act_bg, (config.ple_dim as u32).div_ceil(64))),
                    Some(pp_op),
                    Some(pn_bg),
                )
            } else {
                (None, None, None, None)
            };

            let layer_scalar_bg = spec.layer_scalar.map(|scale| {
                let s_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("layer-scalar-params"),
                    contents: bytemuck::bytes_of(&ScaleOpParams {
                        len: config.hidden_size as u32,
                        scale,
                        _pad0: 0,
                        _pad1: 0,
                    }),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("layer-scalar-bg"),
                    layout: &bgl_1vec,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: s_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: hidden_buf.as_entire_binding(),
                        },
                    ],
                });
                owned.push(s_buf);
                (bg, (config.hidden_size as u32).div_ceil(64))
            });

            owned.push(head_norm_params_buf);
            owned.push(q_len_buf);
            owned.push(kv_len_buf);
            owned.push(inter_len_buf);

            layers.push(BoundLayer {
                num_kv_heads: l_kv_heads,
                rope_wg: ((config.num_heads * l_half) as u32).div_ceil(64),
                inter_wg: (l_inter as u32).div_ceil(64),
                kv_shared,
                attn_params_buf,
                rope_inv_freq_buf,
                input_norm_bg,
                q_proj,
                q_bias_add,
                q_norm_bg,
                k_proj,
                k_bias_add,
                k_to_v_copy,
                k_norm_bg,
                v_proj,
                v_bias_add,
                v_norm_bg,
                o_proj: bind_op(spec.o_proj, &attn_out_buf, &proj_tmp_buf, &hidden_len_buf),
                post_operator_norm_bg,
                post_attn_norm_bg,
                gate_proj,
                up_proj,
                mlp_act_bg,
                use_gelu_tanh: spec.use_gelu_tanh,
                down_proj: bind_op(spec.down_proj, &gate_buf, &proj_tmp_buf, &hidden_len_buf),
                post_ffn_norm_bg,
                ple_gate_op,
                ple_act_bg,
                ple_proj_op,
                post_ple_norm_bg,
                layer_scalar_bg,
                _owned_bufs: owned,
            });
        }

        let mut extra_shared_bufs: Vec<wgpu::Buffer> = Vec::new();
        let (final_norm_bg, lm_head_bound) = match (final_norm, lm_head, logits_buf.as_ref()) {
            (Some(fnorm), Some(head), Some(lbuf)) => {
                let final_norm_f32: Vec<f32> = fnorm.iter().map(|&v| v as f32).collect();
                let final_norm_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("final-norm-w"),
                    contents: bytemuck::cast_slice(&final_norm_f32),
                    usage: wgpu::BufferUsages::STORAGE,
                });
                let fn_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("final-norm-bg"),
                    layout: &bgl_norm,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: norm_params_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: hidden_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: final_norm_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: norm_buf.as_entire_binding(),
                        },
                    ],
                });
                let vocab_len_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("full-vocab-len"),
                    contents: bytemuck::bytes_of(&VecLenParams {
                        len: config.vocab_size as u32,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    }),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let head_bound = bind_op(head, &norm_buf, lbuf, &vocab_len_buf);
                extra_shared_bufs.push(vocab_len_buf);
                extra_shared_bufs.push(final_norm_buf);
                (Some(fn_bg), Some(head_bound))
            }
            _ => (None, None),
        };

        let attn_res_add_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("attn-res-add-bg"),
            layout: &bgl_2vec,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: hidden_len_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: hidden_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: proj_tmp_buf.as_entire_binding(),
                },
            ],
        });
        let mlp_res_add_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mlp-res-add-bg"),
            layout: &bgl_2vec,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: hidden_len_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: hidden_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: proj_tmp_buf.as_entire_binding(),
                },
            ],
        });

        let mut shared_bufs = vec![
            norm_buf,
            rot_buf,
            proj_tmp_buf,
            gate_buf,
            up_buf,
            ple_act_buf,
            ones_head_buf,
            echo_mid_buf,
            echo_delta_buf,
            norm_params_buf,
            hidden_len_buf,
            ple_len_buf,
        ];
        shared_bufs.extend(extra_shared_bufs);

        Ok(Self {
            engine,
            config,
            layer_meta,
            pipeline_rmsnorm,
            pipeline_head_rmsnorm,
            pipeline_hadamard,
            pipeline_hadamard_64,
            pipeline_rope_kv,
            pipeline_gqa_attn,
            pipeline_rope_kv_int8,
            pipeline_gqa_attn_int8,
            pipeline_swiglu,
            pipeline_geglu_tanh,
            pipeline_geglu_tanh_offset,
            pipeline_vec_add,
            pipeline_vec_copy,
            pipeline_vec_scale,
            bgl_rope_kv,
            bgl_gqa_attn,
            bgl_rope_kv_int8,
            bgl_gqa_attn_int8,
            step_params_buf,
            ple_step_buf,
            prefill_embed_stage_buf,
            prefill_step_stage_buf,
            prefill_ple_stage_buf,
            hidden_buf,
            hidden_readback_buf,
            q_buf,
            k_buf,
            v_buf,
            attn_out_buf,
            logits_buf,
            logits_readback_buf,
            attn_res_add_bg,
            mlp_res_add_bg,
            norm_res_add_bg,
            final_norm_bg,
            lm_head: lm_head_bound,
            layers,
            _shared_bufs: shared_bufs,
            vram_runtime_bytes,
        })
    }

    pub fn vram_runtime_bytes(&self) -> u64 {
        self.vram_runtime_bytes
    }

    pub fn has_lm_head(&self) -> bool {
        self.lm_head.is_some()
    }

    pub fn gpu_layers(&self) -> usize {
        self.layers.len()
    }

    /// Allocate a persistent GPU-resident FP32 KV-cache for up to `max_kv_len` tokens.
    pub fn create_kv_cache(&self, max_kv_len: usize) -> GpuKvCache {
        self.create_kv_cache_with_mode(max_kv_len, GpuKvMode::Fp32)
    }

    /// Allocate a persistent GPU-resident KV-cache (`Fp32` or `~3.88x` smaller `Int8`) in VRAM,
    /// automatically skipping KV buffer allocation for KV-shared consumer layers.
    pub fn create_kv_cache_with_mode(&self, max_kv_len: usize, mode: GpuKvMode) -> GpuKvCache {
        let len = max_kv_len.min(self.config.max_kv_len).max(1);
        let effective_mode = if mode == GpuKvMode::Int8
            && self.layer_meta.iter().all(|m| m.head_dim.is_multiple_of(4))
        {
            GpuKvMode::Int8
        } else {
            GpuKvMode::Fp32
        };
        let gpu_layers = self.layers.len();
        let mut k_bufs: Vec<Option<wgpu::Buffer>> = Vec::with_capacity(gpu_layers);
        let mut v_bufs: Vec<Option<wgpu::Buffer>> = Vec::with_capacity(gpu_layers);
        let mut scale_bufs: Vec<Option<wgpu::Buffer>> = Vec::with_capacity(gpu_layers);
        let mut rope_kv_bgs = Vec::with_capacity(gpu_layers);
        let mut attn_bgs = Vec::with_capacity(gpu_layers);
        let mut total_kv_bytes: u64 = 0;

        for (l_idx, layer) in self.layers.iter().enumerate() {
            let meta = self.layer_meta[l_idx];
            match effective_mode {
                GpuKvMode::Fp32 => {
                    let (kb_opt, vb_opt) = if meta.kv_shared_from.is_none() {
                        let per_buf_bytes = (len * meta.kv_dim * std::mem::size_of::<f32>()) as u64;
                        let kb = self.engine.device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("gpu-kv-k"),
                            size: per_buf_bytes,
                            usage: wgpu::BufferUsages::STORAGE,
                            mapped_at_creation: false,
                        });
                        let vb = self.engine.device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("gpu-kv-v"),
                            size: per_buf_bytes,
                            usage: wgpu::BufferUsages::STORAGE,
                            mapped_at_creation: false,
                        });
                        total_kv_bytes += per_buf_bytes * 2;
                        (Some(kb), Some(vb))
                    } else {
                        (None, None)
                    };
                    let src_idx = meta.kv_shared_from.unwrap_or(l_idx);
                    let kb_ref = kb_opt
                        .as_ref()
                        .unwrap_or_else(|| k_bufs[src_idx].as_ref().expect("kv producer K"));
                    let vb_ref = vb_opt
                        .as_ref()
                        .unwrap_or_else(|| v_bufs[src_idx].as_ref().expect("kv producer V"));
                    let r_bg = self
                        .engine
                        .device
                        .create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("gpu-rope-kv-bg"),
                            layout: &self.bgl_rope_kv,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: self.step_params_buf.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: layer.attn_params_buf.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: self.q_buf.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 3,
                                    resource: self.k_buf.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 4,
                                    resource: self.v_buf.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 5,
                                    resource: kb_ref.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 6,
                                    resource: vb_ref.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 7,
                                    resource: layer.rope_inv_freq_buf.as_entire_binding(),
                                },
                            ],
                        });
                    let a_bg = self
                        .engine
                        .device
                        .create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("gpu-gqa-attn-bg"),
                            layout: &self.bgl_gqa_attn,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: self.step_params_buf.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: layer.attn_params_buf.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: self.q_buf.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 3,
                                    resource: kb_ref.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 4,
                                    resource: vb_ref.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 5,
                                    resource: self.attn_out_buf.as_entire_binding(),
                                },
                            ],
                        });
                    k_bufs.push(kb_opt);
                    v_bufs.push(vb_opt);
                    scale_bufs.push(None);
                    rope_kv_bgs.push(r_bg);
                    attn_bgs.push(a_bg);
                }
                GpuKvMode::Int8 => {
                    let (kb_opt, vb_opt, sb_opt) = if meta.kv_shared_from.is_none() {
                        let per_buf_bytes = (len * meta.kv_dim).max(4) as u64;
                        let scale_bytes =
                            (len * meta.num_kv_heads * 2 * std::mem::size_of::<f32>()) as u64;
                        let kb = self.engine.device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("gpu-kv-k-i8"),
                            size: per_buf_bytes,
                            usage: wgpu::BufferUsages::STORAGE,
                            mapped_at_creation: false,
                        });
                        let vb = self.engine.device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("gpu-kv-v-i8"),
                            size: per_buf_bytes,
                            usage: wgpu::BufferUsages::STORAGE,
                            mapped_at_creation: false,
                        });
                        let sb = self.engine.device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("gpu-kv-scales"),
                            size: scale_bytes,
                            usage: wgpu::BufferUsages::STORAGE,
                            mapped_at_creation: false,
                        });
                        total_kv_bytes += per_buf_bytes * 2 + scale_bytes;
                        (Some(kb), Some(vb), Some(sb))
                    } else {
                        (None, None, None)
                    };
                    let src_idx = meta.kv_shared_from.unwrap_or(l_idx);
                    let kb_ref = kb_opt
                        .as_ref()
                        .unwrap_or_else(|| k_bufs[src_idx].as_ref().expect("kv producer K"));
                    let vb_ref = vb_opt
                        .as_ref()
                        .unwrap_or_else(|| v_bufs[src_idx].as_ref().expect("kv producer V"));
                    let sb_ref = sb_opt.as_ref().unwrap_or_else(|| {
                        scale_bufs[src_idx].as_ref().expect("kv producer scales")
                    });
                    let r_bg = self
                        .engine
                        .device
                        .create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("gpu-rope-kv-i8-bg"),
                            layout: &self.bgl_rope_kv_int8,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: self.step_params_buf.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: layer.attn_params_buf.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: self.q_buf.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 3,
                                    resource: self.k_buf.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 4,
                                    resource: self.v_buf.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 5,
                                    resource: kb_ref.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 6,
                                    resource: vb_ref.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 7,
                                    resource: sb_ref.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 8,
                                    resource: layer.rope_inv_freq_buf.as_entire_binding(),
                                },
                            ],
                        });
                    let a_bg = self
                        .engine
                        .device
                        .create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("gpu-gqa-attn-i8-bg"),
                            layout: &self.bgl_gqa_attn_int8,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: self.step_params_buf.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: layer.attn_params_buf.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: self.q_buf.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 3,
                                    resource: kb_ref.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 4,
                                    resource: vb_ref.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 5,
                                    resource: sb_ref.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 6,
                                    resource: self.attn_out_buf.as_entire_binding(),
                                },
                            ],
                        });
                    k_bufs.push(kb_opt);
                    v_bufs.push(vb_opt);
                    scale_bufs.push(sb_opt);
                    rope_kv_bgs.push(r_bg);
                    attn_bgs.push(a_bg);
                }
            }
        }

        GpuKvCache {
            mode: effective_mode,
            max_kv_len: len,
            seq_len: 0,
            kv_bytes: total_kv_bytes,
            _k_bufs: k_bufs,
            _v_bufs: v_bufs,
            _scale_bufs: scale_bufs,
            rope_kv_bgs,
            attn_bgs,
        }
    }

    fn dispatch_matvec<'a>(&'a self, pass: &mut wgpu::ComputePass<'a>, bm: &'a BoundMatvec) {
        if let Some((hbg, wg, use_64)) = &bm.hadamard_bg {
            if *use_64 {
                pass.set_pipeline(&self.pipeline_hadamard_64);
            } else {
                pass.set_pipeline(&self.pipeline_hadamard);
            }
            pass.set_bind_group(0, hbg, &[]);
            pass.dispatch_workgroups(*wg, 1, 1);
        }
        pass.set_pipeline(bm.matrix.pipeline());
        for (bg, wg_x) in &bm.matvec_bgs {
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(*wg_x, 1, 1);
        }
    }

    fn record_transformer_layers<'a>(
        &'a self,
        pass: &mut wgpu::ComputePass<'a>,
        cache: &'a GpuKvCache,
        hidden_wg: u32,
    ) {
        for (l_idx, layer) in self.layers.iter().enumerate() {
            // 1. Pre-attention RMSNorm
            pass.set_pipeline(&self.pipeline_rmsnorm);
            pass.set_bind_group(0, &layer.input_norm_bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);

            // 2. Q, K, V projections (+ optional biases, Q/K/V norms, k_eq_v copy)
            self.dispatch_op(pass, &layer.q_proj);
            if let Some((bg, wg)) = &layer.q_bias_add {
                pass.set_pipeline(&self.pipeline_vec_add);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(*wg, 1, 1);
            }
            if let Some(bg) = &layer.q_norm_bg {
                pass.set_pipeline(&self.pipeline_head_rmsnorm);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(self.config.num_heads as u32, 1, 1);
            }
            if let Some(kp) = &layer.k_proj {
                self.dispatch_op(pass, kp);
                if let Some((bg, wg)) = &layer.k_bias_add {
                    pass.set_pipeline(&self.pipeline_vec_add);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(*wg, 1, 1);
                }
            }
            if let Some(vp) = &layer.v_proj {
                self.dispatch_op(pass, vp);
            } else if let Some((bg, wg)) = &layer.k_to_v_copy {
                // k_eq_v must copy raw k_proj output before k_norm mutates k_buf.
                pass.set_pipeline(&self.pipeline_vec_copy);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(*wg, 1, 1);
            }
            if let Some((bg, wg)) = &layer.v_bias_add {
                pass.set_pipeline(&self.pipeline_vec_add);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(*wg, 1, 1);
            }
            if let Some(bg) = &layer.k_norm_bg {
                pass.set_pipeline(&self.pipeline_head_rmsnorm);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(layer.num_kv_heads as u32, 1, 1);
            }
            if let Some(bg) = &layer.v_norm_bg {
                pass.set_pipeline(&self.pipeline_head_rmsnorm);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(layer.num_kv_heads as u32, 1, 1);
            }

            // 3. In-place RoPE + append K/V to VRAM KV-cache (FP32 or packed INT8)
            match cache.mode {
                GpuKvMode::Fp32 => {
                    pass.set_pipeline(&self.pipeline_rope_kv);
                    pass.set_bind_group(0, &cache.rope_kv_bgs[l_idx], &[]);
                    pass.dispatch_workgroups(layer.rope_wg, 1, 1);

                    // 4. Causal / Sliding-Window GQA Attention in VRAM (FP32 KV)
                    pass.set_pipeline(&self.pipeline_gqa_attn);
                    pass.set_bind_group(0, &cache.attn_bgs[l_idx], &[]);
                    pass.dispatch_workgroups(self.config.num_heads as u32, 1, 1);
                }
                GpuKvMode::Int8 => {
                    let head_wg = if layer.kv_shared {
                        self.config.num_heads as u32
                    } else {
                        self.config.num_heads.max(layer.num_kv_heads) as u32
                    };
                    pass.set_pipeline(&self.pipeline_rope_kv_int8);
                    pass.set_bind_group(0, &cache.rope_kv_bgs[l_idx], &[]);
                    pass.dispatch_workgroups(head_wg, 1, 1);

                    // 4. Causal / Sliding-Window GQA Attention in VRAM (packed INT8 KV)
                    pass.set_pipeline(&self.pipeline_gqa_attn_int8);
                    pass.set_bind_group(0, &cache.attn_bgs[l_idx], &[]);
                    pass.dispatch_workgroups(self.config.num_heads as u32, 1, 1);
                }
            }

            // 5. O projection (+ optional post-operator norm) + residual add
            self.dispatch_op(pass, &layer.o_proj);
            if let Some(post_op_bg) = &layer.post_operator_norm_bg {
                pass.set_pipeline(&self.pipeline_rmsnorm);
                pass.set_bind_group(0, post_op_bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);
                pass.set_pipeline(&self.pipeline_vec_add);
                pass.set_bind_group(0, &self.norm_res_add_bg, &[]);
                pass.dispatch_workgroups(hidden_wg, 1, 1);
            } else {
                pass.set_pipeline(&self.pipeline_vec_add);
                pass.set_bind_group(0, &self.attn_res_add_bg, &[]);
                pass.dispatch_workgroups(hidden_wg, 1, 1);
            }

            // 6. Pre-feedforward RMSNorm + SwiGLU / GeGLU-tanh MLP (+ optional post-FFN norm) + residual add
            pass.set_pipeline(&self.pipeline_rmsnorm);
            pass.set_bind_group(0, &layer.post_attn_norm_bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);

            self.dispatch_op(pass, &layer.gate_proj);
            self.dispatch_op(pass, &layer.up_proj);

            if layer.use_gelu_tanh {
                pass.set_pipeline(&self.pipeline_geglu_tanh);
            } else {
                pass.set_pipeline(&self.pipeline_swiglu);
            }
            pass.set_bind_group(0, &layer.mlp_act_bg, &[]);
            pass.dispatch_workgroups(layer.inter_wg, 1, 1);

            self.dispatch_op(pass, &layer.down_proj);
            if let Some(post_ffn_bg) = &layer.post_ffn_norm_bg {
                pass.set_pipeline(&self.pipeline_rmsnorm);
                pass.set_bind_group(0, post_ffn_bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);
                pass.set_pipeline(&self.pipeline_vec_add);
                pass.set_bind_group(0, &self.norm_res_add_bg, &[]);
                pass.dispatch_workgroups(hidden_wg, 1, 1);
            } else {
                pass.set_pipeline(&self.pipeline_vec_add);
                pass.set_bind_group(0, &self.mlp_res_add_bg, &[]);
                pass.dispatch_workgroups(hidden_wg, 1, 1);
            }

            // 7. Optional Gemma 4 Per-Layer Embedding (PLE) gated residual injection
            if let (Some(pg_op), Some((act_bg, act_wg)), Some(pp_op), Some(pn_bg)) = (
                &layer.ple_gate_op,
                &layer.ple_act_bg,
                &layer.ple_proj_op,
                &layer.post_ple_norm_bg,
            ) {
                self.dispatch_op(pass, pg_op);
                pass.set_pipeline(&self.pipeline_geglu_tanh_offset);
                pass.set_bind_group(0, act_bg, &[]);
                pass.dispatch_workgroups(*act_wg, 1, 1);
                self.dispatch_op(pass, pp_op);
                pass.set_pipeline(&self.pipeline_rmsnorm);
                pass.set_bind_group(0, pn_bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);
                pass.set_pipeline(&self.pipeline_vec_add);
                pass.set_bind_group(0, &self.norm_res_add_bg, &[]);
                pass.dispatch_workgroups(hidden_wg, 1, 1);
            }

            // 8. Optional Gemma 4 per-layer scalar
            if let Some((bg, wg)) = &layer.layer_scalar_bg {
                pass.set_pipeline(&self.pipeline_vec_scale);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(*wg, 1, 1);
            }
        }
    }

    fn dispatch_op<'a>(&'a self, pass: &mut wgpu::ComputePass<'a>, op: &'a BoundOperator) {
        self.dispatch_matvec(pass, &op.primary);
        if let (Some(right), Some(left), Some((add_bg, wg))) =
            (&op.echo_right, &op.echo_left, &op.echo_add_bg)
        {
            self.dispatch_matvec(pass, right);
            self.dispatch_matvec(pass, left);
            pass.set_pipeline(&self.pipeline_vec_add);
            pass.set_bind_group(0, add_bg, &[]);
            pass.dispatch_workgroups(*wg, 1, 1);
        }
    }

    fn map_read_f32(&self, buf: &wgpu::Buffer, count: usize) -> Result<Vec<f32>, GpuComputeError> {
        let out_bytes = (count * std::mem::size_of::<f32>()) as u64;
        let slice = buf.slice(0..out_bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.engine.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| GpuComputeError::BufferMapFailed(e.to_string()))?
            .map_err(|e| GpuComputeError::BufferMapFailed(format!("{e:?}")))?;

        let data = slice.get_mapped_range();
        let floats: &[f32] = bytemuck::cast_slice(&data);
        let result = floats.to_vec();
        drop(data);
        buf.unmap();
        Ok(result)
    }

    fn step_params(&self, position: usize) -> TokenStepParams {
        TokenStepParams {
            pos: position as u32,
            seq_len: (position + 1) as u32,
            _pad0: 0,
            _pad1: 0,
        }
    }

    fn flatten_ple_token(&self, ple_layers: &[Vec<f64>]) -> Result<Vec<f32>, GpuComputeError> {
        let d = self.config.ple_dim;
        if ple_layers.len() < self.layers.len() {
            return Err(GpuComputeError::DimensionExceedsScratch {
                dim: ple_layers.len(),
                max_dim: self.layers.len(),
            });
        }
        let mut flat = Vec::with_capacity(self.layers.len() * d);
        for v in &ple_layers[..self.layers.len()] {
            if v.len() != d {
                return Err(GpuComputeError::DimensionExceedsScratch {
                    dim: v.len(),
                    max_dim: d,
                });
            }
            flat.extend(v.iter().map(|&x| x as f32));
        }
        Ok(flat)
    }

    fn apply_softcapping(&self, logits: &mut [f32]) {
        if let Some(cap) = self.config.final_logit_softcapping
            && cap.is_finite()
            && cap > 0.0
        {
            let cap32 = cap as f32;
            let inv = 1.0_f32 / cap32;
            for v in logits.iter_mut() {
                *v = (*v * inv).tanh() * cap32;
            }
        }
    }

    /// Execute GPU-resident prefix layers (`0..gpu_layers`) for one token (`embed_vec` at
    /// `position`) without PLE inputs.
    pub fn forward_prefix_hidden_f32(
        &self,
        embed_vec: &[f64],
        position: usize,
        cache: &mut GpuKvCache,
    ) -> Result<Vec<f32>, GpuComputeError> {
        self.forward_prefix_hidden_with_ple_f32(embed_vec, None, position, cache)
    }

    /// Execute GPU-resident prefix layers (`0..gpu_layers`) for one token (`embed_vec` + optional
    /// per-layer `ple_inputs` at `position`) in a single GPU submission.
    pub fn forward_prefix_hidden_with_ple_f32(
        &self,
        embed_vec: &[f64],
        ple_inputs: Option<&[Vec<f64>]>,
        position: usize,
        cache: &mut GpuKvCache,
    ) -> Result<Vec<f32>, GpuComputeError> {
        if position >= cache.max_kv_len {
            return Err(GpuComputeError::DimensionExceedsScratch {
                dim: position,
                max_dim: cache.max_kv_len,
            });
        }
        let ple_flat = if self.config.ple_dim > 0 {
            let ple = ple_inputs.ok_or(GpuComputeError::DimensionExceedsScratch {
                dim: 0,
                max_dim: self.config.ple_dim,
            })?;
            Some(self.flatten_ple_token(ple)?)
        } else {
            None
        };
        cache.seq_len = cache.seq_len.max(position + 1);

        let _guard = self
            .engine
            .exec_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        let embed_f32: Vec<f32> = embed_vec.iter().map(|&v| v as f32).collect();
        self.engine
            .queue
            .write_buffer(&self.hidden_buf, 0, bytemuck::cast_slice(&embed_f32));
        let step = self.step_params(position);
        self.engine
            .queue
            .write_buffer(&self.step_params_buf, 0, bytemuck::bytes_of(&step));
        if let Some(flat) = ple_flat.as_deref() {
            self.engine
                .queue
                .write_buffer(&self.ple_step_buf, 0, bytemuck::cast_slice(flat));
        }

        let mut encoder =
            self.engine
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("qml-gpu-prefix-step"),
                });
        let hidden_wg = (self.config.hidden_size as u32).div_ceil(64);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("qml-gpu-prefix-pass"),
                timestamp_writes: None,
            });
            self.record_transformer_layers(&mut pass, cache, hidden_wg);
        }
        let out_bytes = (self.config.hidden_size * std::mem::size_of::<f32>()) as u64;
        encoder.copy_buffer_to_buffer(&self.hidden_buf, 0, &self.hidden_readback_buf, 0, out_bytes);
        self.engine.queue.submit(Some(encoder.finish()));
        self.map_read_f32(&self.hidden_readback_buf, self.config.hidden_size)
    }

    /// Batch-prefill up to [`GPU_PREFILL_CHUNK_SIZE`] prompt tokens through GPU prefix layers.
    pub fn prefill_prefix_embeddings_chunk(
        &self,
        embeds: &[Vec<f64>],
        start_position: usize,
        cache: &mut GpuKvCache,
    ) -> Result<Vec<Vec<f32>>, GpuComputeError> {
        self.prefill_prefix_embeddings_chunk_with_ple(embeds, None, start_position, cache)
    }

    /// Batch-prefill up to [`GPU_PREFILL_CHUNK_SIZE`] prompt tokens (with optional per-token PLE
    /// slices) through GPU prefix layers in ONE GPU submission.
    pub fn prefill_prefix_embeddings_chunk_with_ple(
        &self,
        embeds: &[Vec<f64>],
        ple_per_token: Option<&[Vec<Vec<f64>>]>,
        start_position: usize,
        cache: &mut GpuKvCache,
    ) -> Result<Vec<Vec<f32>>, GpuComputeError> {
        if embeds.is_empty() {
            return Ok(Vec::new());
        }
        if embeds.len() > GPU_PREFILL_CHUNK_SIZE {
            return Err(GpuComputeError::DimensionExceedsScratch {
                dim: embeds.len(),
                max_dim: GPU_PREFILL_CHUNK_SIZE,
            });
        }
        let end_pos = start_position + embeds.len() - 1;
        if end_pos >= cache.max_kv_len {
            return Err(GpuComputeError::DimensionExceedsScratch {
                dim: end_pos,
                max_dim: cache.max_kv_len,
            });
        }
        let has_ple = self.config.ple_dim > 0;
        let ple_tok_elems = self.layers.len() * self.config.ple_dim;
        let mut flat_ple = if has_ple {
            let ples = ple_per_token.ok_or(GpuComputeError::DimensionExceedsScratch {
                dim: 0,
                max_dim: self.config.ple_dim,
            })?;
            if ples.len() != embeds.len() {
                return Err(GpuComputeError::DimensionExceedsScratch {
                    dim: ples.len(),
                    max_dim: embeds.len(),
                });
            }
            let mut out = Vec::with_capacity(embeds.len() * ple_tok_elems);
            for p in ples {
                out.extend(self.flatten_ple_token(p)?);
            }
            Some(out)
        } else {
            None
        };
        cache.seq_len = cache.seq_len.max(start_position + embeds.len());

        let _guard = self
            .engine
            .exec_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        let h = self.config.hidden_size;
        let mut flat_embeds = Vec::with_capacity(embeds.len() * h);
        let mut steps = Vec::with_capacity(embeds.len());
        for (i, emb) in embeds.iter().enumerate() {
            flat_embeds.extend(emb.iter().map(|&v| v as f32));
            steps.push(self.step_params(start_position + i));
        }
        self.engine.queue.write_buffer(
            &self.prefill_embed_stage_buf,
            0,
            bytemuck::cast_slice(&flat_embeds),
        );
        self.engine.queue.write_buffer(
            &self.prefill_step_stage_buf,
            0,
            bytemuck::cast_slice(&steps),
        );
        if let Some(fp) = flat_ple.take() {
            self.engine.queue.write_buffer(
                &self.prefill_ple_stage_buf,
                0,
                bytemuck::cast_slice(&fp),
            );
        }

        let mut encoder =
            self.engine
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("qml-gpu-prefix-prefill-chunk"),
                });
        let hidden_bytes = (h * std::mem::size_of::<f32>()) as u64;
        let step_bytes = std::mem::size_of::<TokenStepParams>() as u64;
        let ple_bytes = (ple_tok_elems * std::mem::size_of::<f32>()) as u64;
        let hidden_wg = (h as u32).div_ceil(64);

        for i in 0..embeds.len() {
            encoder.copy_buffer_to_buffer(
                &self.prefill_embed_stage_buf,
                (i as u64) * hidden_bytes,
                &self.hidden_buf,
                0,
                hidden_bytes,
            );
            encoder.copy_buffer_to_buffer(
                &self.prefill_step_stage_buf,
                (i as u64) * step_bytes,
                &self.step_params_buf,
                0,
                step_bytes,
            );
            if has_ple {
                encoder.copy_buffer_to_buffer(
                    &self.prefill_ple_stage_buf,
                    (i as u64) * ple_bytes,
                    &self.ple_step_buf,
                    0,
                    ple_bytes,
                );
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("qml-gpu-prefix-prefill-pass"),
                    timestamp_writes: None,
                });
                self.record_transformer_layers(&mut pass, cache, hidden_wg);
            }
            encoder.copy_buffer_to_buffer(
                &self.hidden_buf,
                0,
                &self.hidden_readback_buf,
                (i as u64) * hidden_bytes,
                hidden_bytes,
            );
        }

        self.engine.queue.submit(Some(encoder.finish()));
        let flat = self.map_read_f32(&self.hidden_readback_buf, embeds.len() * h)?;
        Ok(flat.chunks_exact(h).map(|c| c.to_vec()).collect())
    }

    /// Execute a COMPLETE transformer forward pass for one token (`embed_vec` at `position`)
    /// inside a **SINGLE GPU `CommandEncoder` submission**, returning `vocab_size` `f32` logits.
    pub fn forward_embedding_f32(
        &self,
        embed_vec: &[f64],
        position: usize,
        cache: &mut GpuKvCache,
    ) -> Result<Vec<f32>, GpuComputeError> {
        self.forward_embedding_with_ple_f32(embed_vec, None, position, cache)
    }

    /// Execute a COMPLETE transformer forward pass for one token (`embed_vec` + optional
    /// per-layer `ple_inputs` at `position`) in a **SINGLE GPU submission**.
    pub fn forward_embedding_with_ple_f32(
        &self,
        embed_vec: &[f64],
        ple_inputs: Option<&[Vec<f64>]>,
        position: usize,
        cache: &mut GpuKvCache,
    ) -> Result<Vec<f32>, GpuComputeError> {
        let (Some(final_norm_bg), Some(lm_head), Some(logits_buf), Some(logits_readback_buf)) = (
            self.final_norm_bg.as_ref(),
            self.lm_head.as_ref(),
            self.logits_buf.as_ref(),
            self.logits_readback_buf.as_ref(),
        ) else {
            return Err(GpuComputeError::DimensionExceedsScratch {
                dim: self.layers.len(),
                max_dim: self.config.num_layers,
            });
        };
        if position >= cache.max_kv_len {
            return Err(GpuComputeError::DimensionExceedsScratch {
                dim: position,
                max_dim: cache.max_kv_len,
            });
        }
        let ple_flat = if self.config.ple_dim > 0 {
            let ple = ple_inputs.ok_or(GpuComputeError::DimensionExceedsScratch {
                dim: 0,
                max_dim: self.config.ple_dim,
            })?;
            Some(self.flatten_ple_token(ple)?)
        } else {
            None
        };
        cache.seq_len = cache.seq_len.max(position + 1);

        let _guard = self
            .engine
            .exec_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        let embed_f32: Vec<f32> = embed_vec.iter().map(|&v| v as f32).collect();
        self.engine
            .queue
            .write_buffer(&self.hidden_buf, 0, bytemuck::cast_slice(&embed_f32));
        let step = self.step_params(position);
        self.engine
            .queue
            .write_buffer(&self.step_params_buf, 0, bytemuck::bytes_of(&step));
        if let Some(flat) = ple_flat.as_deref() {
            self.engine
                .queue
                .write_buffer(&self.ple_step_buf, 0, bytemuck::cast_slice(flat));
        }

        let mut encoder =
            self.engine
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("qml-gpu-full-step"),
                });
        let hidden_wg = (self.config.hidden_size as u32).div_ceil(64);

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("qml-gpu-full-pass"),
                timestamp_writes: None,
            });

            self.record_transformer_layers(&mut pass, cache, hidden_wg);

            // Final RMSNorm + LM Head
            pass.set_pipeline(&self.pipeline_rmsnorm);
            pass.set_bind_group(0, final_norm_bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);

            self.dispatch_op(&mut pass, lm_head);
        }

        let out_bytes = (self.config.vocab_size * std::mem::size_of::<f32>()) as u64;
        encoder.copy_buffer_to_buffer(logits_buf, 0, logits_readback_buf, 0, out_bytes);
        self.engine.queue.submit(Some(encoder.finish()));

        let mut logits = self.map_read_f32(logits_readback_buf, self.config.vocab_size)?;
        self.apply_softcapping(&mut logits);
        Ok(logits)
    }

    /// Execute a COMPLETE transformer forward pass for one token (`embed_vec` at `position`)
    /// inside a **SINGLE GPU `CommandEncoder` submission**, returning `vocab_size` `f64` logits.
    pub fn forward_embedding(
        &self,
        embed_vec: &[f64],
        position: usize,
        cache: &mut GpuKvCache,
    ) -> Result<Vec<f64>, GpuComputeError> {
        let f32s = self.forward_embedding_f32(embed_vec, position, cache)?;
        Ok(f32s.into_iter().map(f64::from).collect())
    }

    /// Execute a COMPLETE transformer forward pass for one token (`embed_vec` + optional PLE inputs),
    /// returning `vocab_size` `f64` logits.
    pub fn forward_embedding_with_ple(
        &self,
        embed_vec: &[f64],
        ple_inputs: Option<&[Vec<f64>]>,
        position: usize,
        cache: &mut GpuKvCache,
    ) -> Result<Vec<f64>, GpuComputeError> {
        let f32s = self.forward_embedding_with_ple_f32(embed_vec, ple_inputs, position, cache)?;
        Ok(f32s.into_iter().map(f64::from).collect())
    }

    /// Batch-prefill up to [`GPU_PREFILL_CHUNK_SIZE`] prompt tokens in ONE GPU `CommandEncoder`
    /// submission, **completely skipping `lm_head` and host readback on all non-final tokens**.
    pub fn prefill_embeddings_chunk(
        &self,
        embeds: &[Vec<f64>],
        start_position: usize,
        cache: &mut GpuKvCache,
        compute_last_logits: bool,
    ) -> Result<Option<Vec<f32>>, GpuComputeError> {
        self.prefill_embeddings_chunk_with_ple(
            embeds,
            None,
            start_position,
            cache,
            compute_last_logits,
        )
    }

    /// Batch-prefill up to [`GPU_PREFILL_CHUNK_SIZE`] prompt tokens (with optional per-token PLE
    /// slices) in ONE GPU `CommandEncoder` submission.
    pub fn prefill_embeddings_chunk_with_ple(
        &self,
        embeds: &[Vec<f64>],
        ple_per_token: Option<&[Vec<Vec<f64>>]>,
        start_position: usize,
        cache: &mut GpuKvCache,
        compute_last_logits: bool,
    ) -> Result<Option<Vec<f32>>, GpuComputeError> {
        let (Some(final_norm_bg), Some(lm_head), Some(logits_buf), Some(logits_readback_buf)) = (
            self.final_norm_bg.as_ref(),
            self.lm_head.as_ref(),
            self.logits_buf.as_ref(),
            self.logits_readback_buf.as_ref(),
        ) else {
            return Err(GpuComputeError::DimensionExceedsScratch {
                dim: self.layers.len(),
                max_dim: self.config.num_layers,
            });
        };
        if embeds.is_empty() {
            return Ok(None);
        }
        if embeds.len() > GPU_PREFILL_CHUNK_SIZE {
            return Err(GpuComputeError::DimensionExceedsScratch {
                dim: embeds.len(),
                max_dim: GPU_PREFILL_CHUNK_SIZE,
            });
        }
        let end_pos = start_position + embeds.len() - 1;
        if end_pos >= cache.max_kv_len {
            return Err(GpuComputeError::DimensionExceedsScratch {
                dim: end_pos,
                max_dim: cache.max_kv_len,
            });
        }
        let has_ple = self.config.ple_dim > 0;
        let ple_tok_elems = self.layers.len() * self.config.ple_dim;
        let mut flat_ple = if has_ple {
            let ples = ple_per_token.ok_or(GpuComputeError::DimensionExceedsScratch {
                dim: 0,
                max_dim: self.config.ple_dim,
            })?;
            if ples.len() != embeds.len() {
                return Err(GpuComputeError::DimensionExceedsScratch {
                    dim: ples.len(),
                    max_dim: embeds.len(),
                });
            }
            let mut out = Vec::with_capacity(embeds.len() * ple_tok_elems);
            for p in ples {
                out.extend(self.flatten_ple_token(p)?);
            }
            Some(out)
        } else {
            None
        };

        let final_seq_len = start_position + embeds.len();
        cache.seq_len = cache.seq_len.max(final_seq_len);

        let _guard = self
            .engine
            .exec_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        let mut flat_embeds = Vec::with_capacity(embeds.len() * self.config.hidden_size);
        let mut steps = Vec::with_capacity(embeds.len());
        for (i, emb) in embeds.iter().enumerate() {
            flat_embeds.extend(emb.iter().map(|&v| v as f32));
            steps.push(self.step_params(start_position + i));
        }
        self.engine.queue.write_buffer(
            &self.prefill_embed_stage_buf,
            0,
            bytemuck::cast_slice(&flat_embeds),
        );
        self.engine.queue.write_buffer(
            &self.prefill_step_stage_buf,
            0,
            bytemuck::cast_slice(&steps),
        );
        if let Some(fp) = flat_ple.take() {
            self.engine.queue.write_buffer(
                &self.prefill_ple_stage_buf,
                0,
                bytemuck::cast_slice(&fp),
            );
        }

        let mut encoder =
            self.engine
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("qml-gpu-prefill-chunk"),
                });
        let hidden_bytes = (self.config.hidden_size * std::mem::size_of::<f32>()) as u64;
        let step_bytes = std::mem::size_of::<TokenStepParams>() as u64;
        let ple_bytes = (ple_tok_elems * std::mem::size_of::<f32>()) as u64;
        let hidden_wg = (self.config.hidden_size as u32).div_ceil(64);

        for i in 0..embeds.len() {
            encoder.copy_buffer_to_buffer(
                &self.prefill_embed_stage_buf,
                (i as u64) * hidden_bytes,
                &self.hidden_buf,
                0,
                hidden_bytes,
            );
            encoder.copy_buffer_to_buffer(
                &self.prefill_step_stage_buf,
                (i as u64) * step_bytes,
                &self.step_params_buf,
                0,
                step_bytes,
            );
            if has_ple {
                encoder.copy_buffer_to_buffer(
                    &self.prefill_ple_stage_buf,
                    (i as u64) * ple_bytes,
                    &self.ple_step_buf,
                    0,
                    ple_bytes,
                );
            }
            let is_final = compute_last_logits && i + 1 == embeds.len();
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("qml-gpu-prefill-token-pass"),
                timestamp_writes: None,
            });
            self.record_transformer_layers(&mut pass, cache, hidden_wg);
            if is_final {
                pass.set_pipeline(&self.pipeline_rmsnorm);
                pass.set_bind_group(0, final_norm_bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);
                self.dispatch_op(&mut pass, lm_head);
            }
        }

        if compute_last_logits {
            let out_bytes = (self.config.vocab_size * std::mem::size_of::<f32>()) as u64;
            encoder.copy_buffer_to_buffer(logits_buf, 0, logits_readback_buf, 0, out_bytes);
            self.engine.queue.submit(Some(encoder.finish()));
            let mut logits = self.map_read_f32(logits_readback_buf, self.config.vocab_size)?;
            self.apply_softcapping(&mut logits);
            Ok(Some(logits))
        } else {
            self.engine.queue.submit(Some(encoder.finish()));
            // Wait for chunk completion so the staging buffers can be safely reused on the next chunk
            // and cancellation between chunks stays responsive.
            self.engine.device.poll(wgpu::Maintain::Wait);
            Ok(None)
        }
    }
}
