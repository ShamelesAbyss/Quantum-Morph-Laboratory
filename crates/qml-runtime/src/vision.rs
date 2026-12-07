//! Pure-safe-Rust vision preprocessing, encoder, and multimodal projector
//! for Liquid `Lfm3VlForConditionalGeneration` (`lfm3_vl`) models.

use crate::RuntimeError;
use qml_format::QmfOperator;
use qml_quant::LinearOperator;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisionLayerKind {
    Conv,
    FullAttention,
}

/// Vision tower and multimodal projector configuration for `Lfm3Vl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisionConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub layer_types: Vec<VisionLayerKind>,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub in_channels: usize,
    pub spatial_merge_size: usize,
    pub conv_kernel_size: usize,
    pub norm_eps: f64,
    pub rope_theta: f64,
    pub downsample_factor: usize,
    pub projector_hidden_size: usize,
    pub projector_bias: bool,
    pub projector_layer_norm_eps: f64,
    pub image_token_id: usize,
    pub vision_start_token_id: usize,
    pub vision_end_token_id: usize,
}

impl VisionConfig {
    pub fn validate(&self) -> Result<(), RuntimeError> {
        if self.conv_kernel_size == 0 || self.conv_kernel_size.is_multiple_of(2) {
            return Err(RuntimeError::InvalidConfig(
                "vision conv_kernel_size must be positive and odd".into(),
            ));
        }
        if self.hidden_size == 0
            || self.intermediate_size == 0
            || self.layer_types.is_empty()
            || self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || !self.hidden_size.is_multiple_of(self.num_attention_heads)
            || !self
                .num_attention_heads
                .is_multiple_of(self.num_key_value_heads)
            || self.patch_size == 0
            || self.temporal_patch_size == 0
            || self.in_channels == 0
            || self.spatial_merge_size == 0
            || self.downsample_factor == 0
        {
            return Err(RuntimeError::InvalidConfig(
                "invalid vision encoder dimensions".into(),
            ));
        }
        let head_dim = self.hidden_size / self.num_attention_heads;
        if !head_dim.is_multiple_of(4) {
            return Err(RuntimeError::InvalidConfig(format!(
                "axial 2D vision RoPE requires head_dim ({head_dim}) divisible by 4"
            )));
        }
        if !self.norm_eps.is_finite()
            || self.norm_eps <= 0.0
            || !self.rope_theta.is_finite()
            || self.rope_theta <= 0.0
            || !self.projector_layer_norm_eps.is_finite()
            || self.projector_layer_norm_eps <= 0.0
        {
            return Err(RuntimeError::InvalidConfig(
                "vision eps and rope_theta must be positive and finite".into(),
            ));
        }
        Ok(())
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    pub fn patch_dim(&self) -> usize {
        self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
    }
}

/// Output of `Lfm3VlImageProcessor`: flattened merge-ordered patches + `(grid_h, grid_w)`.
#[derive(Debug, Clone)]
pub struct PreprocessedImage {
    pub patches: Vec<Vec<f64>>, // [grid_h * grid_w][patch_dim]
    pub grid_h: usize,
    pub grid_w: usize,
    pub resized_height: usize,
    pub resized_width: usize,
}

impl PreprocessedImage {
    pub fn num_projected_tokens(&self, downsample_factor: usize) -> usize {
        (self.grid_h * self.grid_w) / (downsample_factor * downsample_factor)
    }
}

/// Rescales `(height, width)` to multiples of `factor` within `[min_pixels, max_pixels]`
/// matching `image_processing_lfm3_vl.py::smart_resize`.
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize), RuntimeError> {
    if height == 0 || width == 0 || factor == 0 {
        return Err(RuntimeError::InvalidConfig(
            "image dimensions and factor must be positive".into(),
        ));
    }
    let aspect = (height.max(width) as f64) / (height.min(width) as f64);
    if aspect > 200.0 {
        return Err(RuntimeError::InvalidConfig(format!(
            "image aspect ratio {aspect:.2} exceeds 200.0"
        )));
    }
    let hf = height as f64;
    let wf = width as f64;
    let ff = factor as f64;
    let mut h_bar = ((hf / ff).round_ties_even() as usize) * factor;
    let mut w_bar = ((wf / ff).round_ties_even() as usize) * factor;
    if h_bar.saturating_mul(w_bar) > max_pixels {
        let beta = ((hf * wf) / (max_pixels as f64)).sqrt();
        h_bar = (((hf / beta / ff).floor() as usize) * factor).max(factor);
        w_bar = (((wf / beta / ff).floor() as usize) * factor).max(factor);
    } else if h_bar.saturating_mul(w_bar) < min_pixels {
        let beta = ((min_pixels as f64) / (hf * wf)).sqrt();
        h_bar = ((hf * beta / ff).ceil() as usize) * factor;
        w_bar = ((wf * beta / ff).ceil() as usize) * factor;
    }
    if h_bar == 0 || w_bar == 0 {
        h_bar = h_bar.max(factor);
        w_bar = w_bar.max(factor);
    }
    Ok((h_bar, w_bar))
}

/// Loads an image file (PNG/JPEG), resizes bicubically, normalizes with mean=0.5 std=0.5,
/// and patchifies into merge-block order for `Lfm3VlVisionModel`.
pub fn preprocess_image_file(
    path: &Path,
    cfg: &VisionConfig,
) -> Result<PreprocessedImage, RuntimeError> {
    let img = image::open(path).map_err(|e| {
        RuntimeError::InvalidConfig(format!("failed to decode image {}: {e}", path.display()))
    })?;
    let rgb = img.to_rgb8();
    preprocess_rgb_image(&rgb, cfg)
}

pub fn preprocess_rgb_image(
    rgb: &image::RgbImage,
    cfg: &VisionConfig,
) -> Result<PreprocessedImage, RuntimeError> {
    cfg.validate()?;
    let (w, h) = rgb.dimensions();
    let factor = cfg.patch_size * cfg.spatial_merge_size;
    let (h_bar, w_bar) = smart_resize(h as usize, w as usize, factor, 65_536, 16_777_216)?;
    let resized = if (w as usize, h as usize) == (w_bar, h_bar) {
        rgb.clone()
    } else {
        image::imageops::resize(
            rgb,
            w_bar as u32,
            h_bar as u32,
            image::imageops::FilterType::CatmullRom,
        )
    };
    patchify_rgb_buffer(resized.as_raw(), w_bar, h_bar, cfg)
}

/// Converts row-major `u8` RGB `[h_bar, w_bar, 3]` into `Lfm3VlVisionModel` merge-ordered patches.
pub fn patchify_rgb_buffer(
    rgb_bytes: &[u8],
    width: usize,
    height: usize,
    cfg: &VisionConfig,
) -> Result<PreprocessedImage, RuntimeError> {
    let factor = cfg.patch_size * cfg.spatial_merge_size;
    if !height.is_multiple_of(factor) || !width.is_multiple_of(factor) {
        return Err(RuntimeError::InvalidConfig(format!(
            "resized image {height}x{width} is not divisible by {factor}"
        )));
    }
    if rgb_bytes.len() != height * width * 3 {
        return Err(RuntimeError::InvalidConfig(
            "RGB buffer byte length mismatch".into(),
        ));
    }

    // Rescale 1/255 and normalize with mean=0.5, std=0.5 => (px / 255.0 - 0.5) / 0.5
    let mut norm = vec![0.0_f64; 3 * height * width];
    let hw = height * width;
    for y in 0..height {
        for x in 0..width {
            let src = (y * width + x) * 3;
            let dst = y * width + x;
            norm[dst] = (f64::from(rgb_bytes[src]) / 255.0 - 0.5) / 0.5;
            norm[hw + dst] = (f64::from(rgb_bytes[src + 1]) / 255.0 - 0.5) / 0.5;
            norm[2 * hw + dst] = (f64::from(rgb_bytes[src + 2]) / 255.0 - 0.5) / 0.5;
        }
    }

    let p = cfg.patch_size;
    let m = cfg.spatial_merge_size;
    let t = cfg.temporal_patch_size;
    let gh = height / p;
    let gw = width / p;
    let bh_count = gh / m;
    let bw_count = gw / m;
    let patch_dim = cfg.patch_dim();
    let mut patches = Vec::with_capacity(gh * gw);

    // Order: [bh, bw, mh, mw] x [c, t, py, px]
    for bh in 0..bh_count {
        for bw in 0..bw_count {
            for mh in 0..m {
                for mw in 0..m {
                    let y0 = (bh * m + mh) * p;
                    let x0 = (bw * m + mw) * p;
                    let mut patch = Vec::with_capacity(patch_dim);
                    for c in 0..cfg.in_channels {
                        let c_off = c * hw;
                        for _temp in 0..t {
                            for py in 0..p {
                                let row_off = c_off + (y0 + py) * width + x0;
                                patch.extend_from_slice(&norm[row_off..row_off + p]);
                            }
                        }
                    }
                    patches.push(patch);
                }
            }
        }
    }

    Ok(PreprocessedImage {
        patches,
        grid_h: gh,
        grid_w: gw,
        resized_height: height,
        resized_width: width,
    })
}

#[inline]
fn rms_norm(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    let mean_sq = x.iter().map(|v| v * v).sum::<f64>() / (x.len() as f64);
    let inv = 1.0 / (mean_sq + eps).sqrt();
    x.iter().zip(w).map(|(&xv, &wv)| xv * inv * wv).collect()
}

#[inline]
fn layer_norm(x: &[f64], w: &[f64], b: Option<&[f64]>, eps: f64) -> Vec<f64> {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / n;
    let inv = 1.0 / (var + eps).sqrt();
    x.iter()
        .enumerate()
        .map(|(i, &v)| {
            let normed = (v - mean) * inv * w[i];
            normed + b.map_or(0.0, |bv| bv[i])
        })
        .collect()
}

#[inline]
fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn erf_approx(x: f64) -> f64 {
    // Abramowitz & Stegun 7.1.26 (max error <= 1.5e-7), odd in x.
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t;
    sign * (1.0 - poly * (-ax * ax).exp())
}

#[inline]
fn gelu_exact(x: f64) -> f64 {
    0.5 * x * (1.0 + erf_approx(x * std::f64::consts::FRAC_1_SQRT_2))
}

#[inline]
fn add_bias(v: &mut [f64], bias: Option<&[f64]>) {
    if let Some(b) = bias {
        for (dst, &bv) in v.iter_mut().zip(b) {
            *dst += bv;
        }
    }
}

fn softmax(scores: &[f64]) -> Vec<f64> {
    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut out = Vec::with_capacity(scores.len());
    let mut sum = 0.0;
    for &s in scores {
        let e = (s - max).exp();
        sum += e;
        out.push(e);
    }
    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    for v in &mut out {
        *v *= inv;
    }
    out
}

/// Computes `(cos, sin)` vectors of length `head_dim` per patch in merge-block order
/// matching `Lfm3VlVisionRotaryEmbedding`.
pub fn compute_axial_rope(
    grid_h: usize,
    grid_w: usize,
    merge: usize,
    head_dim: usize,
    theta: f64,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let spatial_dim = head_dim / 2;
    let half_spatial = spatial_dim / 2;
    let inv_freq: Vec<f64> = (0..half_spatial)
        .map(|i| 1.0 / theta.powf((2 * i) as f64 / spatial_dim as f64))
        .collect();

    let bh_count = grid_h / merge;
    let bw_count = grid_w / merge;
    let seq_len = grid_h * grid_w;
    let mut cos_all = Vec::with_capacity(seq_len);
    let mut sin_all = Vec::with_capacity(seq_len);

    for bh in 0..bh_count {
        for bw in 0..bw_count {
            for mh in 0..merge {
                for mw in 0..merge {
                    let h = (bh * merge + mh) as f64;
                    let w = (bw * merge + mw) as f64;
                    let mut cos_v = Vec::with_capacity(head_dim);
                    let mut sin_v = Vec::with_capacity(head_dim);
                    let mut freq_hw_cos = Vec::with_capacity(spatial_dim);
                    let mut freq_hw_sin = Vec::with_capacity(spatial_dim);
                    for &f in &inv_freq {
                        let a = h * f;
                        freq_hw_cos.push(a.cos());
                        freq_hw_sin.push(a.sin());
                    }
                    for &f in &inv_freq {
                        let a = w * f;
                        freq_hw_cos.push(a.cos());
                        freq_hw_sin.push(a.sin());
                    }
                    cos_v.extend_from_slice(&freq_hw_cos);
                    cos_v.extend_from_slice(&freq_hw_cos);
                    sin_v.extend_from_slice(&freq_hw_sin);
                    sin_v.extend_from_slice(&freq_hw_sin);
                    cos_all.push(cos_v);
                    sin_all.push(sin_v);
                }
            }
        }
    }
    (cos_all, sin_all)
}

#[inline]
fn apply_vision_rope(vec: &mut [f64], cos: &[f64], sin: &[f64]) {
    let half = vec.len() / 2;
    for i in 0..half {
        let x1 = vec[i];
        let x2 = vec[i + half];
        vec[i] = x1 * cos[i] - x2 * sin[i];
        vec[i + half] = x2 * cos[i + half] + x1 * sin[i + half];
    }
}

pub enum VisionLayerOperator {
    Conv2d {
        in_proj: QmfOperator,
        spatial_conv: Vec<f64>, // [H * k * k]
        conv_kernel_size: usize,
        out_proj: QmfOperator,
    },
    Attention {
        q_proj: QmfOperator,
        k_proj: QmfOperator,
        v_proj: Box<QmfOperator>,
        out_proj: Box<QmfOperator>,
        q_layernorm: Vec<f64>,
        k_layernorm: Vec<f64>,
    },
}

pub struct VisionLayer {
    pub operator_norm: Vec<f64>,
    pub ffn_norm: Vec<f64>,
    pub operator: VisionLayerOperator,
    pub w1: QmfOperator,
    pub w2: QmfOperator,
    pub w3: QmfOperator,
}

pub struct VisionProjector {
    pub layer_norm_weight: Vec<f64>,
    pub layer_norm_bias: Option<Vec<f64>>,
    pub linear_1: QmfOperator,
    pub linear_1_bias: Option<Vec<f64>>,
    pub linear_2: QmfOperator,
    pub linear_2_bias: Option<Vec<f64>>,
}

/// Complete `Lfm3VlVisionModel` + `Lfm3VlMultiModalProjector`.
pub struct VisionTower {
    pub config: VisionConfig,
    pub patchifier: QmfOperator,
    pub embedding_norm: Vec<f64>,
    pub layers: Vec<VisionLayer>,
    pub projector: VisionProjector,
}

impl VisionTower {
    pub(crate) fn load_from<FOp, FVec, FBias>(
        cfg: &VisionConfig,
        mut load_op: FOp,
        mut load_vec: FVec,
        mut load_bias: FBias,
    ) -> Result<Self, RuntimeError>
    where
        FOp: FnMut(&str) -> Result<QmfOperator, RuntimeError>,
        FVec: FnMut(&str) -> Result<Vec<f64>, RuntimeError>,
        FBias: FnMut(&str, usize) -> Result<Option<Vec<f64>>, RuntimeError>,
    {
        cfg.validate()?;
        let patchifier = load_op("model.vision_tower.patchifier.weight")?;
        let embedding_norm = load_vec("model.vision_tower.embedding_norm.weight")?;
        let head_dim = cfg.head_dim();
        let mut layers = Vec::with_capacity(cfg.layer_types.len());
        for (idx, kind) in cfg.layer_types.iter().enumerate() {
            let p = format!("model.vision_tower.layers.{idx}");
            let operator_norm = load_vec(&format!("{p}.operator_norm.weight"))?;
            let ffn_norm = load_vec(&format!("{p}.ffn_norm.weight"))?;
            let operator = match kind {
                VisionLayerKind::Conv => {
                    let in_proj = load_op(&format!("{p}.conv.in_proj.weight"))?;
                    let spatial_conv = load_vec(&format!("{p}.conv.spatial_conv.weight"))?;
                    let expected = cfg.hidden_size * cfg.conv_kernel_size * cfg.conv_kernel_size;
                    if spatial_conv.len() != expected {
                        return Err(RuntimeError::InvalidConfig(format!(
                            "{p}.conv.spatial_conv.weight len {} != expected {expected}",
                            spatial_conv.len()
                        )));
                    }
                    let out_proj = load_op(&format!("{p}.conv.out_proj.weight"))?;
                    VisionLayerOperator::Conv2d {
                        in_proj,
                        spatial_conv,
                        conv_kernel_size: cfg.conv_kernel_size,
                        out_proj,
                    }
                }
                VisionLayerKind::FullAttention => {
                    let q_proj = load_op(&format!("{p}.self_attn.q_proj.weight"))?;
                    let k_proj = load_op(&format!("{p}.self_attn.k_proj.weight"))?;
                    let v_proj = load_op(&format!("{p}.self_attn.v_proj.weight"))?;
                    let out_proj = load_op(&format!("{p}.self_attn.out_proj.weight"))?;
                    let q_layernorm = load_vec(&format!("{p}.self_attn.q_layernorm.weight"))?;
                    let k_layernorm = load_vec(&format!("{p}.self_attn.k_layernorm.weight"))?;
                    if q_layernorm.len() != head_dim || k_layernorm.len() != head_dim {
                        return Err(RuntimeError::InvalidConfig(format!(
                            "{p} q/k_layernorm length mismatch against head_dim={head_dim}"
                        )));
                    }
                    VisionLayerOperator::Attention {
                        q_proj,
                        k_proj,
                        v_proj: Box::new(v_proj),
                        out_proj: Box::new(out_proj),
                        q_layernorm,
                        k_layernorm,
                    }
                }
            };
            let w1 = load_op(&format!("{p}.feed_forward.w1.weight"))?;
            let w2 = load_op(&format!("{p}.feed_forward.w2.weight"))?;
            let w3 = load_op(&format!("{p}.feed_forward.w3.weight"))?;
            layers.push(VisionLayer {
                operator_norm,
                ffn_norm,
                operator,
                w1,
                w2,
                w3,
            });
        }

        let pp = "model.multi_modal_projector";
        let layer_norm_weight = load_vec(&format!("{pp}.layer_norm.weight"))?;
        let layer_norm_bias = load_bias(&format!("{pp}.layer_norm.bias"), cfg.hidden_size)?;
        let linear_1 = load_op(&format!("{pp}.linear_1.weight"))?;
        let linear_1_bias = load_bias(&format!("{pp}.linear_1.bias"), cfg.projector_hidden_size)?;
        let linear_2 = load_op(&format!("{pp}.linear_2.weight"))?;
        let linear_2_bias = load_bias(&format!("{pp}.linear_2.bias"), linear_2.rows())?;

        Ok(Self {
            config: cfg.clone(),
            patchifier,
            embedding_norm,
            layers,
            projector: VisionProjector {
                layer_norm_weight,
                layer_norm_bias,
                linear_1,
                linear_1_bias,
                linear_2,
                linear_2_bias,
            },
        })
    }

    /// Runs the full vision tower + multimodal projector, returning `[num_image_tokens][text_hidden]`.
    pub fn encode_image(&self, pre: &PreprocessedImage) -> Result<Vec<Vec<f64>>, RuntimeError> {
        let cfg = &self.config;
        let n_patches = pre.patches.len();
        let h_dim = cfg.hidden_size;
        let head_dim = cfg.head_dim();
        let merge = cfg.spatial_merge_size;
        if n_patches == 0 || !pre.grid_h.is_multiple_of(merge) || !pre.grid_w.is_multiple_of(merge)
        {
            return Err(RuntimeError::InvalidConfig(
                "preprocessed image grid must be non-empty and divisible by spatial_merge_size"
                    .into(),
            ));
        }

        let mut hidden: Vec<Vec<f64>> = Vec::with_capacity(n_patches);
        for patch in &pre.patches {
            let emb = self.patchifier.matvec(patch)?;
            hidden.push(rms_norm(&emb, &self.embedding_norm, cfg.norm_eps));
        }

        let (rope_cos, rope_sin) =
            compute_axial_rope(pre.grid_h, pre.grid_w, merge, head_dim, cfg.rope_theta);
        let bw_count = pre.grid_w / merge;
        let kv_groups = cfg.num_attention_heads / cfg.num_key_value_heads;
        let attn_scale = 1.0 / (head_dim as f64).sqrt();

        for layer in &self.layers {
            let normed_tokens: Vec<Vec<f64>> = hidden
                .iter()
                .map(|x| rms_norm(x, &layer.operator_norm, cfg.norm_eps))
                .collect();

            let op_out: Vec<Vec<f64>> = match &layer.operator {
                VisionLayerOperator::Conv2d {
                    in_proj,
                    spatial_conv,
                    conv_kernel_size,
                    out_proj,
                } => {
                    let mut c_gates = Vec::with_capacity(n_patches);
                    let mut raster_gated = vec![vec![0.0_f64; h_dim]; pre.grid_h * pre.grid_w];
                    for (idx, x_in) in normed_tokens.iter().enumerate() {
                        let bcx = in_proj.matvec(x_in)?;
                        let b = &bcx[0..h_dim];
                        let c = &bcx[h_dim..2 * h_dim];
                        let x = &bcx[2 * h_dim..3 * h_dim];
                        c_gates.push(c.to_vec());

                        let bh = idx / (bw_count * merge * merge);
                        let rem1 = idx % (bw_count * merge * merge);
                        let bw = rem1 / (merge * merge);
                        let rem2 = rem1 % (merge * merge);
                        let mh = rem2 / merge;
                        let mw = rem2 % merge;
                        let gy = bh * merge + mh;
                        let gx = bw * merge + mw;
                        let dst = &mut raster_gated[gy * pre.grid_w + gx];
                        for ch in 0..h_dim {
                            dst[ch] = b[ch] * x[ch];
                        }
                    }

                    let pad = conv_kernel_size / 2;
                    let kk = conv_kernel_size * conv_kernel_size;
                    let mut outs = Vec::with_capacity(n_patches);
                    for (idx, c) in c_gates.iter().enumerate().take(n_patches) {
                        let bh = idx / (bw_count * merge * merge);
                        let rem1 = idx % (bw_count * merge * merge);
                        let bw = rem1 / (merge * merge);
                        let rem2 = rem1 % (merge * merge);
                        let mh = rem2 / merge;
                        let mw = rem2 % merge;
                        let gy = bh * merge + mh;
                        let gx = bw * merge + mw;
                        let mut conv_val = vec![0.0_f64; h_dim];
                        for ky in 0..*conv_kernel_size {
                            let sy = gy as isize + ky as isize - pad as isize;
                            if sy < 0 || sy >= pre.grid_h as isize {
                                continue;
                            }
                            for kx in 0..*conv_kernel_size {
                                let sx = gx as isize + kx as isize - pad as isize;
                                if sx < 0 || sx >= pre.grid_w as isize {
                                    continue;
                                }
                                let src = &raster_gated[(sy as usize) * pre.grid_w + (sx as usize)];
                                let k_off = ky * conv_kernel_size + kx;
                                for ch in 0..h_dim {
                                    conv_val[ch] += src[ch] * spatial_conv[ch * kk + k_off];
                                }
                            }
                        }
                        for ch in 0..h_dim {
                            conv_val[ch] *= c[ch];
                        }
                        outs.push(out_proj.matvec(&conv_val)?);
                    }
                    outs
                }
                VisionLayerOperator::Attention {
                    q_proj,
                    k_proj,
                    v_proj,
                    out_proj,
                    q_layernorm,
                    k_layernorm,
                } => {
                    let mut qs = Vec::with_capacity(n_patches);
                    let mut ks = Vec::with_capacity(n_patches);
                    let mut vs = Vec::with_capacity(n_patches);
                    for (t, x_in) in normed_tokens.iter().enumerate() {
                        let mut q = q_proj.matvec(x_in)?;
                        let mut k = k_proj.matvec(x_in)?;
                        let v = v_proj.matvec(x_in)?;
                        for hd in 0..cfg.num_attention_heads {
                            let s = hd * head_dim;
                            let normed = rms_norm(&q[s..s + head_dim], q_layernorm, cfg.norm_eps);
                            q[s..s + head_dim].copy_from_slice(&normed);
                            apply_vision_rope(&mut q[s..s + head_dim], &rope_cos[t], &rope_sin[t]);
                        }
                        for kh in 0..cfg.num_key_value_heads {
                            let s = kh * head_dim;
                            let normed = rms_norm(&k[s..s + head_dim], k_layernorm, cfg.norm_eps);
                            k[s..s + head_dim].copy_from_slice(&normed);
                            apply_vision_rope(&mut k[s..s + head_dim], &rope_cos[t], &rope_sin[t]);
                        }
                        qs.push(q);
                        ks.push(k);
                        vs.push(v);
                    }

                    let mut outs = Vec::with_capacity(n_patches);
                    for q_tok in &qs {
                        let mut ctx = vec![0.0_f64; h_dim];
                        for hd in 0..cfg.num_attention_heads {
                            let kh = hd / kv_groups;
                            let q_h = &q_tok[hd * head_dim..(hd + 1) * head_dim];
                            let mut scores = Vec::with_capacity(n_patches);
                            for k_tok in &ks {
                                let k_h = &k_tok[kh * head_dim..(kh + 1) * head_dim];
                                let dot: f64 = q_h.iter().zip(k_h).map(|(a, b)| a * b).sum();
                                scores.push(dot * attn_scale);
                            }
                            let probs = softmax(&scores);
                            let dst = &mut ctx[hd * head_dim..(hd + 1) * head_dim];
                            for (t, &p) in probs.iter().enumerate() {
                                let v_h = &vs[t][kh * head_dim..(kh + 1) * head_dim];
                                for (o, &vv) in dst.iter_mut().zip(v_h) {
                                    *o += p * vv;
                                }
                            }
                        }
                        outs.push(out_proj.matvec(&ctx)?);
                    }
                    outs
                }
            };

            for (tok, opv) in hidden.iter_mut().zip(op_out) {
                for (h, o) in tok.iter_mut().zip(opv) {
                    *h += o;
                }
                let ffn_in = rms_norm(tok, &layer.ffn_norm, cfg.norm_eps);
                let g = layer.w1.matvec(&ffn_in)?;
                let u = layer.w3.matvec(&ffn_in)?;
                let act: Vec<f64> = g.iter().zip(u).map(|(&gv, uv)| silu(gv) * uv).collect();
                let ffn_out = layer.w2.matvec(&act)?;
                for (h, f) in tok.iter_mut().zip(ffn_out) {
                    *h += f;
                }
            }
        }

        // Multimodal projector: layer_norm -> reshape(-1, H * downsample^2) -> linear_1 -> GELU -> linear_2
        let group = cfg.downsample_factor * cfg.downsample_factor;
        if !n_patches.is_multiple_of(group) {
            return Err(RuntimeError::InvalidConfig(format!(
                "patch count {n_patches} is not divisible by downsample group {group}"
            )));
        }
        let mut projected = Vec::with_capacity(n_patches / group);
        let mut normed_all = Vec::with_capacity(n_patches);
        for tok in &hidden {
            normed_all.push(layer_norm(
                tok,
                &self.projector.layer_norm_weight,
                self.projector.layer_norm_bias.as_deref(),
                cfg.projector_layer_norm_eps,
            ));
        }
        for chunk in normed_all.chunks_exact(group) {
            let mut merged = Vec::with_capacity(h_dim * group);
            for c in chunk {
                merged.extend_from_slice(c);
            }
            let mut h1 = self.projector.linear_1.matvec(&merged)?;
            add_bias(&mut h1, self.projector.linear_1_bias.as_deref());
            for v in &mut h1 {
                *v = gelu_exact(*v);
            }
            let mut h2 = self.projector.linear_2.matvec(&h1)?;
            add_bias(&mut h2, self.projector.linear_2_bias.as_deref());
            projected.push(h2);
        }
        Ok(projected)
    }
}

/// Inserts `image_token_id` placeholders for one image into ChatML prompt token IDs if desired,
/// or splices computed vision embeddings wherever `cfg.image_token_id` appears in `prompt_tokens`.
pub fn splice_image_embeddings(
    prompt_tokens: &[usize],
    image_token_id: usize,
    text_embed: &dyn Fn(usize) -> Result<Vec<f64>, RuntimeError>,
    image_features: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>, RuntimeError> {
    let expected_slots = prompt_tokens
        .iter()
        .filter(|&&t| t == image_token_id)
        .count();
    if expected_slots != image_features.len() {
        return Err(RuntimeError::InvalidConfig(format!(
            "image placeholder count ({expected_slots}) != projected image features ({})",
            image_features.len()
        )));
    }
    let mut embeds = Vec::with_capacity(prompt_tokens.len());
    let mut img_cursor = 0usize;
    for &tok in prompt_tokens {
        if tok == image_token_id {
            embeds.push(image_features[img_cursor].clone());
            img_cursor += 1;
        } else {
            embeds.push(text_embed(tok)?);
        }
    }
    Ok(embeds)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_vision_cfg() -> VisionConfig {
        VisionConfig {
            hidden_size: 16,
            intermediate_size: 32,
            layer_types: vec![VisionLayerKind::Conv, VisionLayerKind::FullAttention],
            num_attention_heads: 4,
            num_key_value_heads: 2,
            patch_size: 16,
            temporal_patch_size: 2,
            in_channels: 3,
            spatial_merge_size: 2,
            conv_kernel_size: 3,
            norm_eps: 1e-5,
            rope_theta: 1_000_000.0,
            downsample_factor: 2,
            projector_hidden_size: 24,
            projector_bias: true,
            projector_layer_norm_eps: 1e-6,
            image_token_id: 125030,
            vision_start_token_id: 125009,
            vision_end_token_id: 125010,
        }
    }

    #[test]
    fn smart_resize_respects_factor_and_pixel_bounds() {
        let (h, w) = smart_resize(640, 480, 32, 65_536, 16_777_216).unwrap();
        assert_eq!((h % 32, w % 32), (0, 0));
        assert!(h * w >= 65_536 && h * w <= 16_777_216);

        let (h2, w2) = smart_resize(32, 32, 32, 65_536, 16_777_216).unwrap();
        assert_eq!((h2 % 32, w2 % 32), (0, 0));
        assert!(h2 * w2 >= 65_536);
    }

    #[test]
    fn patchify_and_axial_rope_match_merge_block_layout() {
        let cfg = test_vision_cfg();
        let rgb = vec![128_u8; 64 * 64 * 3];
        let pre = patchify_rgb_buffer(&rgb, 64, 64, &cfg).unwrap();
        assert_eq!((pre.grid_h, pre.grid_w), (4, 4));
        assert_eq!(pre.patches.len(), 16);
        assert_eq!(pre.patches[0].len(), 3 * 2 * 16 * 16);
        assert_eq!(pre.num_projected_tokens(cfg.downsample_factor), 4);

        let (cos, sin) = compute_axial_rope(4, 4, 2, 16, 1_000_000.0);
        assert_eq!(cos.len(), 16);
        assert_eq!(sin.len(), 16);
        assert_eq!(cos[0].len(), 16);
        // First patch has (h=0, w=0) -> cos == 1.0, sin == 0.0
        for (&c, &s) in cos[0].iter().zip(&sin[0]) {
            assert!((c - 1.0).abs() < 1e-12);
            assert!(s.abs() < 1e-12);
        }
    }

    #[test]
    fn gelu_and_layer_norm_sanity() {
        assert!(gelu_exact(0.0).abs() < 1e-12);
        assert!((gelu_exact(1.0) - 0.8413447).abs() < 1e-5);
        let y = layer_norm(
            &[1.0, 2.0, 3.0],
            &[1.0, 1.0, 1.0],
            Some(&[0.5, 0.5, 0.5]),
            1e-6,
        );
        assert!((y[1] - 0.5).abs() < 1e-12);
        assert!((y[0] + y[2] - 1.0).abs() < 1e-12);
    }
}
