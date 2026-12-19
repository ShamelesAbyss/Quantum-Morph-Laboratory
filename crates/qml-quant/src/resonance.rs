//! PROJECT RESONANCE — Sub-3-Bit Neural Representations, Hadamard Incoherence,
//! Learned Residual Vector Quantization, Packed Base-3 Ternary, PROJECT ECHO
//! Compact Fidelity Recovery, and Behavior-Aware MAP-B (`QMR-300` → `QMR-150`).
//!
//! Strictly classical mathematics (Walsh–Hadamard orthogonality, Lloyd–Max
//! ternary quantization, k-means++ residual vector quantization, low-rank SVD
//! residual recovery, and activation/behavior-weighted allocation).
//! Every single byte—codes, scales, mins, codebooks, recovery factors, sparse
//! indices, and headers—is counted in [`StorageBreakdown`].

use crate::baselines::{
    FactorPrecision, Int4SymGroupMatrix, Int8SymMatrix, LowRankSvdMatrix, SparseResidual,
};
#[cfg(test)]
use crate::evaluate_operator;
use crate::{LinearOperator, StorageBreakdown, deterministic_probe_vectors};
use qml_core::{DenseMatrix, DeterministicRng, MatrixError, truncated_svd};
use qml_model::{f16_to_f32, f32_to_f16};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

const RESONANCE_HEADER_BYTES: usize = 24;

#[cfg(test)]
mod hadamard_regression;

// ---------------------------------------------------------------------------
// 1. Blockwise Randomized Fast Walsh–Hadamard Transform (QuIP#-inspired RHT)
// ---------------------------------------------------------------------------

/// Compute an orthonormal in-place Fast Walsh–Hadamard Transform on `slice`
/// whose length must be a power of two (`len > 0 && len.is_power_of_two()`).
///
/// Satisfies `H = H^T` and `H * H = I`, so applying `fwht_in_place` twice
/// recovers the exact original vector up to floating-point rounding.
pub fn fwht_in_place(slice: &mut [f64]) {
    let n = slice.len();
    debug_assert!(n > 0 && n.is_power_of_two());
    let mut h = 1usize;
    while h < n {
        let step = h << 1;
        for chunk in slice.chunks_exact_mut(step) {
            let (left, right) = chunk.split_at_mut(h);
            for i in 0..h {
                let x = left[i];
                let y = right[i];
                left[i] = x + y;
                right[i] = x - y;
            }
        }
        h = step;
    }
    let scale = 1.0 / (n as f64).sqrt();
    for v in slice.iter_mut() {
        *v *= scale;
    }
}

/// Deterministic Rademacher sign vector `s_j in {-1.0, +1.0}` generated from `seed`
/// using SplitMix64 (zero storage overhead in serialized QMF artifacts).
pub fn hadamard_signs(cols: usize, seed: u64) -> Vec<f64> {
    hadamard_sign_stream(seed).take(cols).collect()
}

fn hadamard_sign_stream(seed: u64) -> impl Iterator<Item = f64> {
    let mut rng = DeterministicRng::new(seed ^ 0x5155_4950_5348_5250);
    std::iter::repeat_with(move || if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 })
}

/// Forward blockwise Randomized Hadamard Transform: `y = H_b (s ⊙ x)`.
///
/// Preserves inner products identically: `dot(R(w), R(x)) == dot(w, x)`.
/// Non-power-of-two trailing elements (`cols % block_size`) are sign-flipped only,
/// keeping the entire transform strictly orthogonal for arbitrary matrix shapes.
pub fn apply_hadamard_forward(vec: &mut [f64], block_size: usize, seed: u64) {
    forward_with_sign_stream(vec, block_size, hadamard_sign_stream(seed));
}

#[inline]
pub fn apply_hadamard_forward_with_signs(vec: &mut [f64], block_size: usize, signs: &[f64]) {
    forward_with_sign_stream(vec, block_size, signs.iter().copied());
}

#[inline]
fn forward_with_sign_stream(vec: &mut [f64], block_size: usize, signs: impl Iterator<Item = f64>) {
    if block_size <= 1 || !block_size.is_power_of_two() {
        return;
    }
    for (v, s) in vec.iter_mut().zip(signs) {
        *v *= s;
    }
    for chunk in vec.chunks_exact_mut(block_size) {
        fwht_in_place(chunk);
    }
}

/// Inverse blockwise Randomized Hadamard Transform: `x = s ⊙ (H_b y)`.
pub fn apply_hadamard_inverse(vec: &mut [f64], block_size: usize, seed: u64) {
    inverse_with_sign_stream(vec, block_size, hadamard_sign_stream(seed));
}

#[inline]
pub fn apply_hadamard_inverse_with_signs(vec: &mut [f64], block_size: usize, signs: &[f64]) {
    inverse_with_sign_stream(vec, block_size, signs.iter().copied());
}

#[inline]
fn inverse_with_sign_stream(vec: &mut [f64], block_size: usize, signs: impl Iterator<Item = f64>) {
    if block_size <= 1 || !block_size.is_power_of_two() {
        return;
    }
    for chunk in vec.chunks_exact_mut(block_size) {
        fwht_in_place(chunk);
    }
    for (v, s) in vec.iter_mut().zip(signs) {
        *v *= s;
    }
}

/// Optional deterministic Hadamard incoherence specification (`block_size = 0` disables rotation).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct HadamardSpec {
    pub block_size: usize,
    pub seed: u64,
}

impl HadamardSpec {
    pub const NONE: Self = Self {
        block_size: 0,
        seed: 0,
    };

    pub fn new(block_size: usize, seed: u64) -> Self {
        if block_size > 1 && block_size.is_power_of_two() {
            Self { block_size, seed }
        } else {
            Self::NONE
        }
    }

    pub fn is_enabled(self) -> bool {
        self.block_size > 1 && self.block_size.is_power_of_two()
    }
}

pub(crate) fn rotate_rows_if_enabled(matrix: &DenseMatrix, hadamard: HadamardSpec) -> Vec<f64> {
    let rows = matrix.rows();
    let cols = matrix.cols();
    let mut data = matrix.as_slice().to_vec();
    if hadamard.is_enabled() {
        let signs = hadamard_signs(cols, hadamard.seed);
        if rows >= 32 {
            data.par_chunks_exact_mut(cols).for_each(|row| {
                apply_hadamard_forward_with_signs(row, hadamard.block_size, &signs);
            });
        } else {
            for row in data.chunks_exact_mut(cols) {
                apply_hadamard_forward_with_signs(row, hadamard.block_size, &signs);
            }
        }
    }
    data
}

fn rotate_input_if_enabled(vector: &[f64], hadamard: HadamardSpec) -> Vec<f64> {
    let mut out = vector.to_vec();
    if hadamard.is_enabled() {
        apply_hadamard_forward(&mut out, hadamard.block_size, hadamard.seed);
    }
    out
}

/// Per-group sums of the (rotated) input vector, `sums[g] = Σ x[g*group_size..end]`, summed
/// left-to-right exactly like the per-row loops of the asymmetric group kernels.
///
/// These sums are row-independent, so asymmetric kernels compute them once per matvec instead
/// of once per row.
fn group_input_sums(x: &[f64], group_size: usize) -> Vec<f64> {
    x.chunks(group_size.max(1))
        .map(|chunk| {
            let mut xsum = 0.0_f64;
            for &xv in chunk {
                xsum += xv;
            }
            xsum
        })
        .collect()
}

/// Closed-form optimal affine `(scale, min)` refit for a quantized group using exact
/// least-squares linear regression (`min + scale * q ≈ w`) + 2 alternating refinements.
#[inline]
fn fit_affine_uniform_group(slice: &[f64], max_q: f64) -> (f64, f64) {
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut mean = 0.0_f64;
    for &v in slice {
        min_v = min_v.min(v);
        max_v = max_v.max(v);
        mean += v;
    }
    let n = slice.len() as f64;
    mean /= n;
    let mut var = 0.0_f64;
    for &v in slice {
        let d = v - mean;
        var += d * d;
    }
    let sigma = (var / n).sqrt();
    if max_v - min_v <= 1e-12 || sigma <= 1e-12 {
        return (0.0, min_v);
    }

    // Search both min-max clips and Gaussian-optimal sigma multiples (`[-k*sigma, +k*sigma]`)
    let center = 0.5 * (min_v + max_v);
    let half = 0.5 * (max_v - min_v);
    let sigma_mults: &[f64] = if max_q <= 3.5 {
        &[1.65, 1.95, 2.25]
    } else {
        &[2.20, 2.65, 3.10]
    };
    let mut best_min = min_v;
    let mut best_scale = (max_v - min_v) / max_q;
    let mut best_mse = f64::INFINITY;

    let mut try_range = |c_min: f64, c_scale: f64| {
        if c_scale <= 1e-12 {
            return;
        }
        let mut mse = 0.0_f64;
        for &v in slice {
            let q = ((v - c_min) / c_scale).round().clamp(0.0, max_q);
            let d = v - (c_min + q * c_scale);
            mse += d * d;
        }
        if mse < best_mse {
            best_mse = mse;
            best_min = c_min;
            best_scale = c_scale;
        }
    };

    for &clip in &[1.0_f64, 0.88, 0.76] {
        try_range(center - half * clip, (2.0 * half * clip) / max_q);
    }
    for &km in sigma_mults {
        try_range(mean - km * sigma, (2.0 * km * sigma) / max_q);
    }

    // 2 iterations of closed-form least-squares (scale, min) refit given assigned integer codes
    for _ in 0..2 {
        let mut sum_q = 0.0_f64;
        let mut sum_w = 0.0_f64;
        let mut sum_qq = 0.0_f64;
        let mut sum_qw = 0.0_f64;
        for &v in slice {
            let q = ((v - best_min) / best_scale).round().clamp(0.0, max_q);
            sum_q += q;
            sum_w += v;
            sum_qq += q * q;
            sum_qw += q * v;
        }
        let denom = n * sum_qq - sum_q * sum_q;
        if denom > 1e-12 {
            let new_scale = (n * sum_qw - sum_q * sum_w) / denom;
            if new_scale > 1e-12 {
                best_scale = new_scale;
                best_min = (sum_w - best_scale * sum_q) / n;
            }
        }
    }
    (best_scale, best_min)
}

// ---------------------------------------------------------------------------
// 2. Blockwise 3-Bit Asymmetric Quantizer (`Int3AsymGroupMatrix`, ~3.25-3.50 bpp)
// ---------------------------------------------------------------------------

/// Groupwise asymmetric 3-bit quantizer packing 8 codes (0..=7) into 3 bytes (24 bits),
/// with per-group `f16` scale + `f16` min and optional Hadamard incoherence rotation.
///
/// Effective bit rate: `3.00 + 32 / group_size` bpp (`3.50 bpp` at `g=64`, `3.25 bpp` at `g=128`).
#[derive(Debug, Clone, PartialEq)]
pub struct Int3AsymGroupMatrix {
    rows: usize,
    cols: usize,
    group_size: usize,
    hadamard: HadamardSpec,
    scales_f16: Vec<u16>,
    mins_f16: Vec<u16>,
    /// Packed 3-bit codes: 8 codes per 3 bytes (little-endian bit stream).
    packed: Vec<u8>,
}

impl Int3AsymGroupMatrix {
    pub fn quantize(
        matrix: &DenseMatrix,
        group_size: usize,
        hadamard: HadamardSpec,
    ) -> Result<Self, MatrixError> {
        if group_size == 0 {
            return Err(MatrixError::DimensionMismatch {
                expected: 1,
                actual: 0,
            });
        }
        let rows = matrix.rows();
        let cols = matrix.cols();
        let rotated = rotate_rows_if_enabled(matrix, hadamard);
        let groups_per_row = cols.div_ceil(group_size);
        let packed_row_bytes = cols.div_ceil(8) * 3;

        let quant_row = |r: usize| -> (Vec<u16>, Vec<u16>, Vec<u8>) {
            let row = &rotated[r * cols..(r + 1) * cols];
            let mut r_scales = vec![0u16; groups_per_row];
            let mut r_mins = vec![0u16; groups_per_row];
            let mut p_row = vec![0u8; packed_row_bytes];
            let mut codes = vec![0u8; cols];
            for g in 0..groups_per_row {
                let start = g * group_size;
                let end = (start + group_size).min(cols);
                let slice = &row[start..end];
                let (best_scale, best_min) = fit_affine_uniform_group(slice, 7.0);
                let s_bits = f32_to_f16(best_scale as f32);
                let m_bits = f32_to_f16(best_min as f32);
                let scale = f64::from(f16_to_f32(s_bits));
                let min_q = f64::from(f16_to_f32(m_bits));
                r_scales[g] = s_bits;
                r_mins[g] = m_bits;
                for (offset, &v) in slice.iter().enumerate() {
                    let q = if scale > 0.0 {
                        ((v - min_q) / scale).round().clamp(0.0, 7.0) as u8
                    } else {
                        0
                    };
                    codes[start + offset] = q;
                }
            }
            for (blk, chunk) in codes.chunks(8).enumerate() {
                let mut bits: u32 = 0;
                for (i, &c) in chunk.iter().enumerate() {
                    bits |= (u32::from(c & 0x07)) << (i * 3);
                }
                let base = blk * 3;
                p_row[base] = (bits & 0xFF) as u8;
                p_row[base + 1] = ((bits >> 8) & 0xFF) as u8;
                p_row[base + 2] = ((bits >> 16) & 0xFF) as u8;
            }
            (r_scales, r_mins, p_row)
        };

        let row_results: Vec<_> = if rows >= 64 {
            (0..rows).into_par_iter().map(quant_row).collect()
        } else {
            (0..rows).map(quant_row).collect()
        };
        let mut scales_f16 = Vec::with_capacity(rows * groups_per_row);
        let mut mins_f16 = Vec::with_capacity(rows * groups_per_row);
        let mut packed = Vec::with_capacity(rows * packed_row_bytes);
        for (rs, rm, rp) in row_results {
            scales_f16.extend(rs);
            mins_f16.extend(rm);
            packed.extend(rp);
        }

        Ok(Self {
            rows,
            cols,
            group_size,
            hadamard,
            scales_f16,
            mins_f16,
            packed,
        })
    }

    pub fn from_raw(
        rows: usize,
        cols: usize,
        group_size: usize,
        hadamard: HadamardSpec,
        scales_f16: Vec<u16>,
        mins_f16: Vec<u16>,
        packed: Vec<u8>,
    ) -> Result<Self, MatrixError> {
        if rows == 0 || cols == 0 || group_size == 0 {
            return Err(MatrixError::Empty);
        }
        let gpr = cols.div_ceil(group_size);
        let expected_g = rows.saturating_mul(gpr);
        let expected_p = rows.saturating_mul(cols.div_ceil(8) * 3);
        if scales_f16.len() != expected_g
            || mins_f16.len() != expected_g
            || packed.len() != expected_p
        {
            return Err(MatrixError::ElementCountMismatch {
                expected: expected_p,
                actual: packed.len(),
            });
        }
        Ok(Self {
            rows,
            cols,
            group_size,
            hadamard,
            scales_f16,
            mins_f16,
            packed,
        })
    }

    /// Assemble an `Int3AsymGroupMatrix` from ordered non-empty row chunks.
    pub fn from_row_chunks(
        rows: usize,
        cols: usize,
        group_size: usize,
        hadamard: HadamardSpec,
        chunks: Vec<Self>,
    ) -> Result<Self, MatrixError> {
        let gpr = cols.div_ceil(group_size);
        let prb = cols.div_ceil(8) * 3;
        let mut scales_f16 = Vec::with_capacity(rows.saturating_mul(gpr));
        let mut mins_f16 = Vec::with_capacity(rows.saturating_mul(gpr));
        let mut packed = Vec::with_capacity(rows.saturating_mul(prb));
        let mut seen_rows = 0_usize;
        for chunk in chunks {
            if chunk.cols != cols
                || chunk.group_size != group_size
                || chunk.hadamard != hadamard
                || chunk.rows == 0
            {
                return Err(MatrixError::DimensionMismatch {
                    expected: cols,
                    actual: chunk.cols,
                });
            }
            seen_rows += chunk.rows;
            scales_f16.extend(chunk.scales_f16);
            mins_f16.extend(chunk.mins_f16);
            packed.extend(chunk.packed);
        }
        if seen_rows != rows {
            return Err(MatrixError::DimensionMismatch {
                expected: rows,
                actual: seen_rows,
            });
        }
        Self::from_raw(
            rows, cols, group_size, hadamard, scales_f16, mins_f16, packed,
        )
    }

    pub fn group_size(&self) -> usize {
        self.group_size
    }
    pub fn hadamard(&self) -> HadamardSpec {
        self.hadamard
    }
    pub fn scales_f16(&self) -> &[u16] {
        &self.scales_f16
    }
    pub fn mins_f16(&self) -> &[u16] {
        &self.mins_f16
    }
    pub fn packed(&self) -> &[u8] {
        &self.packed
    }

    #[inline]
    fn unpack_code(p_row: &[u8], col: usize) -> u8 {
        let blk = col >> 3;
        let idx = col & 7;
        let base = blk * 3;
        let bits = u32::from(p_row[base])
            | (u32::from(p_row[base + 1]) << 8)
            | (u32::from(p_row[base + 2]) << 16);
        ((bits >> (idx * 3)) & 0x07) as u8
    }

    pub fn decode_row(&self, row: usize) -> Result<Vec<f64>, MatrixError> {
        if row >= self.rows {
            return Err(MatrixError::DimensionMismatch {
                expected: self.rows,
                actual: row,
            });
        }
        let gpr = self.cols.div_ceil(self.group_size);
        let prb = self.cols.div_ceil(8) * 3;
        let p_row = &self.packed[row * prb..(row + 1) * prb];
        let mut out = vec![0.0_f64; self.cols];
        for (c, slot) in out.iter_mut().enumerate() {
            let g = c / self.group_size;
            let scale = f64::from(f16_to_f32(self.scales_f16[row * gpr + g]));
            let min_q = f64::from(f16_to_f32(self.mins_f16[row * gpr + g]));
            *slot = min_q + scale * f64::from(Self::unpack_code(p_row, c));
        }
        if self.hadamard.is_enabled() {
            apply_hadamard_inverse(&mut out, self.hadamard.block_size, self.hadamard.seed);
        }
        Ok(out)
    }
}

impl LinearOperator for Int3AsymGroupMatrix {
    fn method_name(&self) -> &'static str {
        if self.hadamard.is_enabled() {
            match self.group_size {
                64 => "INT3_HADAMARD_G64",
                128 => "INT3_HADAMARD_G128",
                _ => "INT3_HADAMARD",
            }
        } else {
            match self.group_size {
                64 => "INT3_ASYM_G64",
                128 => "INT3_ASYM_G128",
                _ => "INT3_ASYM",
            }
        }
    }

    fn rows(&self) -> usize {
        self.rows
    }
    fn cols(&self) -> usize {
        self.cols
    }

    fn matvec(&self, vector: &[f64]) -> Result<Vec<f64>, MatrixError> {
        if vector.len() != self.cols {
            return Err(MatrixError::DimensionMismatch {
                expected: self.cols,
                actual: vector.len(),
            });
        }
        let x = rotate_input_if_enabled(vector, self.hadamard);
        let gpr = self.cols.div_ceil(self.group_size);
        let prb = self.cols.div_ceil(8) * 3;
        // Row-independent per-group input sums are hoisted out of the row loop (bit-identical).
        let xsums = group_input_sums(&x, self.group_size);
        let row_dot = |r: usize| -> f64 {
            let p_row = &self.packed[r * prb..(r + 1) * prb];
            let mut sum = 0.0_f64;
            for (g, &xsum) in xsums.iter().enumerate() {
                let scale = f64::from(f16_to_f32(self.scales_f16[r * gpr + g]));
                let min_q = f64::from(f16_to_f32(self.mins_f16[r * gpr + g]));
                let start = g * self.group_size;
                let end = (start + self.group_size).min(self.cols);
                // Load each 24-bit block (8 codes) once instead of once per code; codes are
                // visited in the same column order, so `qx` is bit-identical.
                let mut qx = 0.0_f64;
                let mut c = start;
                while c < end {
                    let blk = c >> 3;
                    let base = blk * 3;
                    let bits = u32::from(p_row[base])
                        | (u32::from(p_row[base + 1]) << 8)
                        | (u32::from(p_row[base + 2]) << 16);
                    let blk_end = ((blk + 1) << 3).min(end);
                    for (cc, &xv) in (c..blk_end).zip(&x[c..blk_end]) {
                        let code = (bits >> ((cc & 7) * 3)) & 0x07;
                        qx += f64::from(code) * xv;
                    }
                    c = blk_end;
                }
                sum += scale * qx + min_q * xsum;
            }
            sum
        };
        if self.rows >= 64 {
            Ok((0..self.rows).into_par_iter().map(row_dot).collect())
        } else {
            Ok((0..self.rows).map(row_dot).collect())
        }
    }

    fn reconstruct_dense(&self) -> Result<DenseMatrix, MatrixError> {
        let mut data = Vec::with_capacity(self.rows * self.cols);
        for r in 0..self.rows {
            data.extend(self.decode_row(r)?);
        }
        DenseMatrix::from_flat(self.rows, self.cols, data)
    }

    fn storage_breakdown(&self) -> StorageBreakdown {
        StorageBreakdown {
            payload_bytes: self.packed.len(),
            scale_metadata_bytes: (self.scales_f16.len() + self.mins_f16.len()) * 2,
            structure_bytes: 0,
            header_bytes: RESONANCE_HEADER_BYTES,
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Blockwise 2-Bit Asymmetric Quantizer (`Int2AsymGroupMatrix`, ~2.25-2.50 bpp)
// ---------------------------------------------------------------------------

/// Groupwise asymmetric 2-bit quantizer packing 4 codes (0..=3) per byte,
/// with per-group `f16` scale + `f16` min and optional Hadamard incoherence rotation.
///
/// Effective bit rate: `2.00 + 32 / group_size` bpp (`2.50 bpp` at `g=64`, `2.25 bpp` at `g=128`).
#[derive(Debug, Clone, PartialEq)]
pub struct Int2AsymGroupMatrix {
    rows: usize,
    cols: usize,
    group_size: usize,
    hadamard: HadamardSpec,
    scales_f16: Vec<u16>,
    mins_f16: Vec<u16>,
    /// Packed 2-bit codes: 4 codes per byte (`bits[1:0], bits[3:2], bits[5:4], bits[7:6]`).
    packed: Vec<u8>,
}

impl Int2AsymGroupMatrix {
    pub fn quantize(
        matrix: &DenseMatrix,
        group_size: usize,
        hadamard: HadamardSpec,
    ) -> Result<Self, MatrixError> {
        if group_size == 0 {
            return Err(MatrixError::DimensionMismatch {
                expected: 1,
                actual: 0,
            });
        }
        let rows = matrix.rows();
        let cols = matrix.cols();
        let rotated = rotate_rows_if_enabled(matrix, hadamard);
        let gpr = cols.div_ceil(group_size);
        let prb = cols.div_ceil(4);

        let quant_row = |r: usize| -> (Vec<u16>, Vec<u16>, Vec<u8>) {
            let row = &rotated[r * cols..(r + 1) * cols];
            let mut r_scales = vec![0u16; gpr];
            let mut r_mins = vec![0u16; gpr];
            let mut p_row = vec![0u8; prb];
            for g in 0..gpr {
                let start = g * group_size;
                let end = (start + group_size).min(cols);
                let slice = &row[start..end];
                let (best_scale, best_min) = fit_affine_uniform_group(slice, 3.0);
                let s_bits = f32_to_f16(best_scale as f32);
                let m_bits = f32_to_f16(best_min as f32);
                let scale = f64::from(f16_to_f32(s_bits));
                let min_q = f64::from(f16_to_f32(m_bits));
                r_scales[g] = s_bits;
                r_mins[g] = m_bits;
                for (offset, &v) in slice.iter().enumerate() {
                    let col = start + offset;
                    let q = if scale > 0.0 {
                        ((v - min_q) / scale).round().clamp(0.0, 3.0) as u8
                    } else {
                        0
                    };
                    p_row[col >> 2] |= (q & 0x03) << ((col & 3) * 2);
                }
            }
            (r_scales, r_mins, p_row)
        };

        let row_results: Vec<_> = if rows >= 64 {
            (0..rows).into_par_iter().map(quant_row).collect()
        } else {
            (0..rows).map(quant_row).collect()
        };
        let mut scales_f16 = Vec::with_capacity(rows * gpr);
        let mut mins_f16 = Vec::with_capacity(rows * gpr);
        let mut packed = Vec::with_capacity(rows * prb);
        for (rs, rm, rp) in row_results {
            scales_f16.extend(rs);
            mins_f16.extend(rm);
            packed.extend(rp);
        }

        Ok(Self {
            rows,
            cols,
            group_size,
            hadamard,
            scales_f16,
            mins_f16,
            packed,
        })
    }

    pub fn from_raw(
        rows: usize,
        cols: usize,
        group_size: usize,
        hadamard: HadamardSpec,
        scales_f16: Vec<u16>,
        mins_f16: Vec<u16>,
        packed: Vec<u8>,
    ) -> Result<Self, MatrixError> {
        if rows == 0 || cols == 0 || group_size == 0 {
            return Err(MatrixError::Empty);
        }
        let gpr = cols.div_ceil(group_size);
        let expected_g = rows.saturating_mul(gpr);
        let expected_p = rows.saturating_mul(cols.div_ceil(4));
        if scales_f16.len() != expected_g
            || mins_f16.len() != expected_g
            || packed.len() != expected_p
        {
            return Err(MatrixError::ElementCountMismatch {
                expected: expected_p,
                actual: packed.len(),
            });
        }
        Ok(Self {
            rows,
            cols,
            group_size,
            hadamard,
            scales_f16,
            mins_f16,
            packed,
        })
    }

    /// Assemble an `Int2AsymGroupMatrix` from ordered non-empty row chunks.
    pub fn from_row_chunks(
        rows: usize,
        cols: usize,
        group_size: usize,
        hadamard: HadamardSpec,
        chunks: Vec<Self>,
    ) -> Result<Self, MatrixError> {
        let gpr = cols.div_ceil(group_size);
        let prb = cols.div_ceil(4);
        let mut scales_f16 = Vec::with_capacity(rows.saturating_mul(gpr));
        let mut mins_f16 = Vec::with_capacity(rows.saturating_mul(gpr));
        let mut packed = Vec::with_capacity(rows.saturating_mul(prb));
        let mut seen_rows = 0_usize;
        for chunk in chunks {
            if chunk.cols != cols
                || chunk.group_size != group_size
                || chunk.hadamard != hadamard
                || chunk.rows == 0
            {
                return Err(MatrixError::DimensionMismatch {
                    expected: cols,
                    actual: chunk.cols,
                });
            }
            seen_rows += chunk.rows;
            scales_f16.extend(chunk.scales_f16);
            mins_f16.extend(chunk.mins_f16);
            packed.extend(chunk.packed);
        }
        if seen_rows != rows {
            return Err(MatrixError::DimensionMismatch {
                expected: rows,
                actual: seen_rows,
            });
        }
        Self::from_raw(
            rows, cols, group_size, hadamard, scales_f16, mins_f16, packed,
        )
    }

    pub fn group_size(&self) -> usize {
        self.group_size
    }
    pub fn hadamard(&self) -> HadamardSpec {
        self.hadamard
    }
    pub fn scales_f16(&self) -> &[u16] {
        &self.scales_f16
    }
    pub fn mins_f16(&self) -> &[u16] {
        &self.mins_f16
    }
    pub fn packed(&self) -> &[u8] {
        &self.packed
    }

    pub fn decode_row(&self, row: usize) -> Result<Vec<f64>, MatrixError> {
        if row >= self.rows {
            return Err(MatrixError::DimensionMismatch {
                expected: self.rows,
                actual: row,
            });
        }
        let gpr = self.cols.div_ceil(self.group_size);
        let prb = self.cols.div_ceil(4);
        let p_row = &self.packed[row * prb..(row + 1) * prb];
        let mut out = vec![0.0_f64; self.cols];
        for (c, slot) in out.iter_mut().enumerate() {
            let g = c / self.group_size;
            let scale = f64::from(f16_to_f32(self.scales_f16[row * gpr + g]));
            let min_q = f64::from(f16_to_f32(self.mins_f16[row * gpr + g]));
            let q = (p_row[c >> 2] >> ((c & 3) * 2)) & 0x03;
            *slot = min_q + scale * f64::from(q);
        }
        if self.hadamard.is_enabled() {
            apply_hadamard_inverse(&mut out, self.hadamard.block_size, self.hadamard.seed);
        }
        Ok(out)
    }
}

impl LinearOperator for Int2AsymGroupMatrix {
    fn method_name(&self) -> &'static str {
        if self.hadamard.is_enabled() {
            match self.group_size {
                64 => "INT2_HADAMARD_G64",
                128 => "INT2_HADAMARD_G128",
                256 => "INT2_HADAMARD_G256",
                _ => "INT2_HADAMARD",
            }
        } else {
            match self.group_size {
                64 => "INT2_ASYM_G64",
                128 => "INT2_ASYM_G128",
                256 => "INT2_ASYM_G256",
                _ => "INT2_ASYM",
            }
        }
    }

    fn rows(&self) -> usize {
        self.rows
    }
    fn cols(&self) -> usize {
        self.cols
    }

    fn matvec(&self, vector: &[f64]) -> Result<Vec<f64>, MatrixError> {
        if vector.len() != self.cols {
            return Err(MatrixError::DimensionMismatch {
                expected: self.cols,
                actual: vector.len(),
            });
        }
        let x = rotate_input_if_enabled(vector, self.hadamard);
        let gpr = self.cols.div_ceil(self.group_size);
        let prb = self.cols.div_ceil(4);
        // Row-independent per-group input sums are hoisted out of the row loop (bit-identical).
        let xsums = group_input_sums(&x, self.group_size);
        let row_dot = |r: usize| -> f64 {
            let p_row = &self.packed[r * prb..(r + 1) * prb];
            let mut sum = 0.0_f64;
            for (g, &xsum) in xsums.iter().enumerate() {
                let scale = f64::from(f16_to_f32(self.scales_f16[r * gpr + g]));
                let min_q = f64::from(f16_to_f32(self.mins_f16[r * gpr + g]));
                let start = g * self.group_size;
                let end = (start + self.group_size).min(self.cols);
                let mut qx = 0.0_f64;
                for (c, &xv) in (start..end).zip(&x[start..end]) {
                    let q = (p_row[c >> 2] >> ((c & 3) * 2)) & 0x03;
                    qx += f64::from(q) * xv;
                }
                sum += scale * qx + min_q * xsum;
            }
            sum
        };
        if self.rows >= 64 {
            Ok((0..self.rows).into_par_iter().map(row_dot).collect())
        } else {
            Ok((0..self.rows).map(row_dot).collect())
        }
    }

    fn reconstruct_dense(&self) -> Result<DenseMatrix, MatrixError> {
        let mut data = Vec::with_capacity(self.rows * self.cols);
        for r in 0..self.rows {
            data.extend(self.decode_row(r)?);
        }
        DenseMatrix::from_flat(self.rows, self.cols, data)
    }

    fn storage_breakdown(&self) -> StorageBreakdown {
        StorageBreakdown {
            payload_bytes: self.packed.len(),
            scale_metadata_bytes: (self.scales_f16.len() + self.mins_f16.len()) * 2,
            structure_bytes: 0,
            header_bytes: RESONANCE_HEADER_BYTES,
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Packed Base-3 Ternary Quantizer (`TernaryPackedMatrix`, 1.66-1.85 bpp)
// ---------------------------------------------------------------------------

const POW3: [u8; 5] = [1, 3, 9, 27, 81];

/// Groupwise ternary quantizer (`{-1, 0, +1}`) packing **5 trits per byte**
/// (`3^5 = 243 <= 256`, `1.60 bpp` raw payload — within 1% of Shannon `log2(3) = 1.585`),
/// with optimal Lloyd–Max threshold + per-group `f16` scale and optional Hadamard rotation.
///
/// Effective bit rate: `1.60 + 16 / group_size` bpp (`1.85 bpp` at `g=64`, `1.725 bpp` at `g=128`).
#[derive(Debug, Clone, PartialEq)]
pub struct TernaryPackedMatrix {
    rows: usize,
    cols: usize,
    group_size: usize,
    hadamard: HadamardSpec,
    scales_f16: Vec<u16>,
    /// 5 base-3 digits (`0 => -1`, `1 => 0`, `2 => +1`) packed per byte.
    packed: Vec<u8>,
}

impl TernaryPackedMatrix {
    pub fn quantize(
        matrix: &DenseMatrix,
        group_size: usize,
        hadamard: HadamardSpec,
    ) -> Result<Self, MatrixError> {
        if group_size == 0 {
            return Err(MatrixError::DimensionMismatch {
                expected: 1,
                actual: 0,
            });
        }
        let rows = matrix.rows();
        let cols = matrix.cols();
        let rotated = rotate_rows_if_enabled(matrix, hadamard);
        let gpr = cols.div_ceil(group_size);
        let prb = cols.div_ceil(5);

        let quant_row = |r: usize| -> (Vec<u16>, Vec<u8>) {
            let row = &rotated[r * cols..(r + 1) * cols];
            let mut r_scales = vec![0u16; gpr];
            let mut p_row = vec![0u8; prb];
            let mut trits = vec![1u8; cols];
            for (g, scale_slot) in r_scales.iter_mut().enumerate().take(gpr) {
                let start = g * group_size;
                let end = (start + group_size).min(cols);
                let slice = &row[start..end];
                let mean_abs = slice.iter().map(|v| v.abs()).sum::<f64>() / slice.len() as f64;
                let mut thresh = 0.7 * mean_abs;
                let mut alpha = mean_abs;
                for _ in 0..3 {
                    let mut sum_abs = 0.0_f64;
                    let mut count = 0usize;
                    for &v in slice {
                        if v.abs() > thresh {
                            sum_abs += v.abs();
                            count += 1;
                        }
                    }
                    if count > 0 {
                        alpha = sum_abs / count as f64;
                        thresh = 0.5 * alpha;
                    } else {
                        alpha = 0.0;
                        break;
                    }
                }
                let s_bits = f32_to_f16(alpha as f32);
                let scale = f64::from(f16_to_f32(s_bits));
                let final_t = 0.5 * scale;
                *scale_slot = s_bits;
                for (offset, &v) in slice.iter().enumerate() {
                    trits[start + offset] = if scale <= 0.0 || v.abs() <= final_t {
                        1
                    } else if v > 0.0 {
                        2
                    } else {
                        0
                    };
                }
            }
            for (blk, chunk) in trits.chunks(5).enumerate() {
                let mut byte = 0u8;
                for (i, &t) in chunk.iter().enumerate() {
                    byte += t * POW3[i];
                }
                for &p3 in POW3.iter().skip(chunk.len()) {
                    byte += p3;
                }
                p_row[blk] = byte;
            }
            (r_scales, p_row)
        };

        let row_results: Vec<_> = if rows >= 64 {
            (0..rows).into_par_iter().map(quant_row).collect()
        } else {
            (0..rows).map(quant_row).collect()
        };
        let mut scales_f16 = Vec::with_capacity(rows * gpr);
        let mut packed = Vec::with_capacity(rows * prb);
        for (rs, rp) in row_results {
            scales_f16.extend(rs);
            packed.extend(rp);
        }

        Ok(Self {
            rows,
            cols,
            group_size,
            hadamard,
            scales_f16,
            packed,
        })
    }

    /// Assemble a `TernaryPackedMatrix` from ordered non-empty row chunks.
    pub fn from_row_chunks(
        rows: usize,
        cols: usize,
        group_size: usize,
        hadamard: HadamardSpec,
        chunks: Vec<Self>,
    ) -> Result<Self, MatrixError> {
        let gpr = cols.div_ceil(group_size);
        let prb = cols.div_ceil(5);
        let mut scales_f16 = Vec::with_capacity(rows.saturating_mul(gpr));
        let mut packed = Vec::with_capacity(rows.saturating_mul(prb));
        let mut seen_rows = 0_usize;
        for chunk in chunks {
            if chunk.cols != cols
                || chunk.group_size != group_size
                || chunk.hadamard != hadamard
                || chunk.rows == 0
            {
                return Err(MatrixError::DimensionMismatch {
                    expected: cols,
                    actual: chunk.cols,
                });
            }
            seen_rows += chunk.rows;
            scales_f16.extend(chunk.scales_f16);
            packed.extend(chunk.packed);
        }
        if seen_rows != rows {
            return Err(MatrixError::DimensionMismatch {
                expected: rows,
                actual: seen_rows,
            });
        }
        Self::from_raw(rows, cols, group_size, hadamard, scales_f16, packed)
    }

    pub fn from_raw(
        rows: usize,
        cols: usize,
        group_size: usize,
        hadamard: HadamardSpec,
        scales_f16: Vec<u16>,
        packed: Vec<u8>,
    ) -> Result<Self, MatrixError> {
        if rows == 0 || cols == 0 || group_size == 0 {
            return Err(MatrixError::Empty);
        }
        let gpr = cols.div_ceil(group_size);
        let expected_g = rows.saturating_mul(gpr);
        let expected_p = rows.saturating_mul(cols.div_ceil(5));
        if scales_f16.len() != expected_g || packed.len() != expected_p {
            return Err(MatrixError::ElementCountMismatch {
                expected: expected_p,
                actual: packed.len(),
            });
        }
        Ok(Self {
            rows,
            cols,
            group_size,
            hadamard,
            scales_f16,
            packed,
        })
    }

    pub fn group_size(&self) -> usize {
        self.group_size
    }
    pub fn hadamard(&self) -> HadamardSpec {
        self.hadamard
    }
    pub fn scales_f16(&self) -> &[u16] {
        &self.scales_f16
    }
    pub fn packed(&self) -> &[u8] {
        &self.packed
    }

    #[inline]
    fn unpack_trit(byte: u8, slot: usize) -> f64 {
        let d = (byte / POW3[slot]) % 3;
        match d {
            0 => -1.0,
            2 => 1.0,
            _ => 0.0,
        }
    }

    pub fn decode_row(&self, row: usize) -> Result<Vec<f64>, MatrixError> {
        if row >= self.rows {
            return Err(MatrixError::DimensionMismatch {
                expected: self.rows,
                actual: row,
            });
        }
        let gpr = self.cols.div_ceil(self.group_size);
        let prb = self.cols.div_ceil(5);
        let p_row = &self.packed[row * prb..(row + 1) * prb];
        let mut out = vec![0.0_f64; self.cols];
        for (c, slot) in out.iter_mut().enumerate() {
            let g = c / self.group_size;
            let scale = f64::from(f16_to_f32(self.scales_f16[row * gpr + g]));
            *slot = scale * Self::unpack_trit(p_row[c / 5], c % 5);
        }
        if self.hadamard.is_enabled() {
            apply_hadamard_inverse(&mut out, self.hadamard.block_size, self.hadamard.seed);
        }
        Ok(out)
    }
}

impl LinearOperator for TernaryPackedMatrix {
    fn method_name(&self) -> &'static str {
        if self.hadamard.is_enabled() {
            match self.group_size {
                64 => "TERNARY_HADAMARD_G64",
                128 => "TERNARY_HADAMARD_G128",
                _ => "TERNARY_HADAMARD",
            }
        } else {
            match self.group_size {
                64 => "TERNARY_PACKED_G64",
                128 => "TERNARY_PACKED_G128",
                _ => "TERNARY_PACKED",
            }
        }
    }

    fn rows(&self) -> usize {
        self.rows
    }
    fn cols(&self) -> usize {
        self.cols
    }

    fn matvec(&self, vector: &[f64]) -> Result<Vec<f64>, MatrixError> {
        if vector.len() != self.cols {
            return Err(MatrixError::DimensionMismatch {
                expected: self.cols,
                actual: vector.len(),
            });
        }
        let x = rotate_input_if_enabled(vector, self.hadamard);
        let gpr = self.cols.div_ceil(self.group_size);
        let prb = self.cols.div_ceil(5);
        let row_dot = |r: usize| -> f64 {
            let p_row = &self.packed[r * prb..(r + 1) * prb];
            let mut sum = 0.0_f64;
            for g in 0..gpr {
                let scale = f64::from(f16_to_f32(self.scales_f16[r * gpr + g]));
                let start = g * self.group_size;
                let end = (start + self.group_size).min(self.cols);
                let mut acc = 0.0_f64;
                for (c, &xv) in x.iter().enumerate().take(end).skip(start) {
                    acc += Self::unpack_trit(p_row[c / 5], c % 5) * xv;
                }
                sum += scale * acc;
            }
            sum
        };
        if self.rows >= 64 {
            Ok((0..self.rows).into_par_iter().map(row_dot).collect())
        } else {
            Ok((0..self.rows).map(row_dot).collect())
        }
    }

    fn reconstruct_dense(&self) -> Result<DenseMatrix, MatrixError> {
        let mut data = Vec::with_capacity(self.rows * self.cols);
        for r in 0..self.rows {
            data.extend(self.decode_row(r)?);
        }
        DenseMatrix::from_flat(self.rows, self.cols, data)
    }

    fn storage_breakdown(&self) -> StorageBreakdown {
        StorageBreakdown {
            payload_bytes: self.packed.len(),
            scale_metadata_bytes: self.scales_f16.len() * 2,
            structure_bytes: 0,
            header_bytes: RESONANCE_HEADER_BYTES,
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Learned Residual Vector Quantizer (`VectorQuantMatrix`, AQLM / QuIP#-inspired)
// ---------------------------------------------------------------------------

/// Multi-stage Learned Vector / Residual Vector Quantizer (`VQ` / `RVQ`).
///
/// Groups each row (after optional Hadamard incoherence rotation) into subvectors of
/// length `subvec_dim` (e.g. `4` or `8`), normalizes each group of `group_size` weights
/// by an `f16` RMS scale, and represents each subvector as the sum of `num_stages`
/// centroids from learned FP16 codebooks (`K <= 256`, 1 byte per stage per subvector):
/// - `d=8, stages=1, K=256, g=64`: `1.00 + 0.25 = 1.25 bpp` (+ tiny amortized codebook)
/// - `d=8, stages=2, K=256, g=64`: `2.00 + 0.25 = 2.25 bpp` (Residual VQ)
/// - `d=4, stages=1, K=256, g=64`: `2.00 + 0.25 = 2.25 bpp`
///
/// Executes direct `matvec` via pre-projected codebook-activation LUTs (`O(K * cols)`
/// once per matvec, followed by zero-multiplication table lookups per row!).
#[derive(Debug, Clone, PartialEq)]
pub struct VectorQuantMatrix {
    rows: usize,
    cols: usize,
    subvec_dim: usize,
    codebook_size: usize,
    num_stages: usize,
    group_size: usize,
    hadamard: HadamardSpec,
    /// Flattened FP16 codebooks: `[num_stages * codebook_size * subvec_dim]`.
    codebooks_f16: Vec<u16>,
    /// Per-row, per-group `f16` RMS normalization scales.
    scales_f16: Vec<u16>,
    /// Packed centroid indices: `[rows * num_subvecs_per_row * num_stages]`.
    codes: Vec<u8>,
}

impl VectorQuantMatrix {
    #[allow(clippy::too_many_arguments)]
    pub fn fit(
        matrix: &DenseMatrix,
        subvec_dim: usize,
        codebook_size: usize,
        num_stages: usize,
        group_size: usize,
        hadamard: HadamardSpec,
        seed: u64,
    ) -> Result<Self, MatrixError> {
        if subvec_dim == 0
            || codebook_size == 0
            || codebook_size > 256
            || num_stages == 0
            || num_stages > 2
            || group_size == 0
        {
            return Err(MatrixError::DimensionMismatch {
                expected: 1,
                actual: 0,
            });
        }
        let rows = matrix.rows();
        let cols = matrix.cols();
        let rotated = rotate_rows_if_enabled(matrix, hadamard);
        let gpr = cols.div_ceil(group_size);
        let subvecs_per_row = cols.div_ceil(subvec_dim);
        let total_subvecs = rows * subvecs_per_row;

        // Normalize rows by per-group RMS so a single compact codebook generalizes cleanly
        // across the entire matrix regardless of row/group norm variance.
        let mut scales_f16 = vec![0u16; rows * gpr];
        let mut norm_data = vec![0.0_f64; rows * subvecs_per_row * subvec_dim];
        for r in 0..rows {
            let row = &rotated[r * cols..(r + 1) * cols];
            let dst = &mut norm_data
                [r * subvecs_per_row * subvec_dim..(r + 1) * subvecs_per_row * subvec_dim];
            for g in 0..gpr {
                let start = g * group_size;
                let end = (start + group_size).min(cols);
                let slice = &row[start..end];
                let rms = (slice.iter().map(|v| v * v).sum::<f64>() / slice.len() as f64).sqrt();
                let s_bits = f32_to_f16(rms as f32);
                let scale = f64::from(f16_to_f32(s_bits));
                scales_f16[r * gpr + g] = s_bits;
                if scale > 1e-12 {
                    for c in start..end {
                        dst[c] = row[c] / scale;
                    }
                }
            }
        }

        // Deterministic bounded subsample (up to 4096 subvectors) for fast consumer-CPU k-means.
        let sample_cap = total_subvecs.min(4096);
        let mut rng = DeterministicRng::new(seed ^ 0x5651_5245_534f_4e41);
        let sample_indices: Vec<usize> = if total_subvecs <= sample_cap {
            (0..total_subvecs).collect()
        } else {
            let stride = (total_subvecs / sample_cap).max(1);
            (0..sample_cap)
                .map(|i| (i * stride + rng.next_usize(stride)) % total_subvecs)
                .collect()
        };

        let mut residual = norm_data;
        let mut codebooks_f16 = Vec::with_capacity(num_stages * codebook_size * subvec_dim);
        let mut codes = vec![0u8; total_subvecs * num_stages];

        for stage in 0..num_stages {
            let k_eff = codebook_size.min(sample_indices.len().max(1));
            // Deterministic farthest-first / k-means++ initialization on subsample
            let mut centroids = vec![0.0_f64; codebook_size * subvec_dim];
            let first_idx = sample_indices[rng.next_usize(sample_indices.len())];
            centroids[..subvec_dim]
                .copy_from_slice(&residual[first_idx * subvec_dim..(first_idx + 1) * subvec_dim]);
            let mut min_dists = vec![f64::INFINITY; sample_indices.len()];
            for c_idx in 1..k_eff {
                let prev = &centroids[(c_idx - 1) * subvec_dim..c_idx * subvec_dim];
                let mut best_si = 0usize;
                let mut best_d = -1.0_f64;
                for (si, &sv_idx) in sample_indices.iter().enumerate() {
                    let v = &residual[sv_idx * subvec_dim..(sv_idx + 1) * subvec_dim];
                    let d = sq_dist(v, prev);
                    if d < min_dists[si] {
                        min_dists[si] = d;
                    }
                    if min_dists[si] > best_d {
                        best_d = min_dists[si];
                        best_si = si;
                    }
                }
                let chosen = sample_indices[best_si];
                centroids[c_idx * subvec_dim..(c_idx + 1) * subvec_dim]
                    .copy_from_slice(&residual[chosen * subvec_dim..(chosen + 1) * subvec_dim]);
            }

            // 6 Lloyd iterations on the deterministic subsample
            let mut sums = vec![0.0_f64; codebook_size * subvec_dim];
            let mut counts = vec![0usize; codebook_size];
            for _ in 0..6 {
                sums.fill(0.0);
                counts.fill(0);
                for &sv_idx in &sample_indices {
                    let v = &residual[sv_idx * subvec_dim..(sv_idx + 1) * subvec_dim];
                    let best_k = nearest_centroid(v, &centroids, k_eff, subvec_dim);
                    counts[best_k] += 1;
                    let dst = &mut sums[best_k * subvec_dim..(best_k + 1) * subvec_dim];
                    for (s, &vv) in dst.iter_mut().zip(v) {
                        *s += vv;
                    }
                }
                for k in 0..k_eff {
                    if counts[k] > 0 {
                        let inv = 1.0 / counts[k] as f64;
                        let dst = &mut centroids[k * subvec_dim..(k + 1) * subvec_dim];
                        let src = &sums[k * subvec_dim..(k + 1) * subvec_dim];
                        for (c_val, &s_val) in dst.iter_mut().zip(src) {
                            *c_val = s_val * inv;
                        }
                    }
                }
            }

            // Quantize centroids to FP16 first so residual subtraction uses exact decoded centroids!
            let mut stage_cb_f16 = Vec::with_capacity(codebook_size * subvec_dim);
            let mut cb_decoded = vec![0.0_f64; codebook_size * subvec_dim];
            for (i, &c) in centroids.iter().enumerate() {
                let bits = f32_to_f16(c as f32);
                stage_cb_f16.push(bits);
                cb_decoded[i] = f64::from(f16_to_f32(bits));
            }
            codebooks_f16.extend_from_slice(&stage_cb_f16);

            // Assign every subvector in parallel and subtract decoded centroid for next RVQ stage
            let assigned: Vec<u8> = if total_subvecs >= 512 {
                (0..total_subvecs)
                    .into_par_iter()
                    .map(|sv_idx| {
                        let v = &residual[sv_idx * subvec_dim..(sv_idx + 1) * subvec_dim];
                        nearest_centroid(v, &cb_decoded, k_eff, subvec_dim) as u8
                    })
                    .collect()
            } else {
                (0..total_subvecs)
                    .map(|sv_idx| {
                        let v = &residual[sv_idx * subvec_dim..(sv_idx + 1) * subvec_dim];
                        nearest_centroid(v, &cb_decoded, k_eff, subvec_dim) as u8
                    })
                    .collect()
            };

            for (sv_idx, &k) in assigned.iter().enumerate() {
                codes[sv_idx * num_stages + stage] = k;
                if stage + 1 < num_stages {
                    let cb = &cb_decoded[k as usize * subvec_dim..(k as usize + 1) * subvec_dim];
                    let v = &mut residual[sv_idx * subvec_dim..(sv_idx + 1) * subvec_dim];
                    for (rv, &cv) in v.iter_mut().zip(cb) {
                        *rv -= cv;
                    }
                }
            }
        }

        Ok(Self {
            rows,
            cols,
            subvec_dim,
            codebook_size,
            num_stages,
            group_size,
            hadamard,
            codebooks_f16,
            scales_f16,
            codes,
        })
    }

    /// Fit [`VectorQuantMatrix`] in bounded RAM by streaming row chunks (`[start_row..start_row+row_count)`)
    /// without materializing the full `[rows, cols]` matrix or normalized `f64` table in RAM.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_chunked<F>(
        rows: usize,
        cols: usize,
        subvec_dim: usize,
        codebook_size: usize,
        num_stages: usize,
        group_size: usize,
        hadamard: HadamardSpec,
        seed: u64,
        row_chunk: usize,
        mut read_chunk: F,
    ) -> Result<Self, MatrixError>
    where
        F: FnMut(usize, usize) -> Result<DenseMatrix, MatrixError>,
    {
        if rows == 0
            || cols == 0
            || subvec_dim == 0
            || codebook_size == 0
            || codebook_size > 256
            || num_stages == 0
            || num_stages > 2
            || group_size == 0
        {
            return Err(MatrixError::DimensionMismatch {
                expected: 1,
                actual: 0,
            });
        }
        let gpr = cols.div_ceil(group_size);
        let subvecs_per_row = cols.div_ceil(subvec_dim);
        let total_subvecs = rows * subvecs_per_row;
        let sample_cap = total_subvecs.min(4096);
        let mut rng = DeterministicRng::new(seed ^ 0x5651_5245_534f_4e41);
        let sample_indices: Vec<usize> = if total_subvecs <= sample_cap {
            (0..total_subvecs).collect()
        } else {
            let stride = (total_subvecs / sample_cap).max(1);
            (0..sample_cap)
                .map(|i| (i * stride + rng.next_usize(stride)) % total_subvecs)
                .collect()
        };

        let mut sorted_samples: Vec<(usize, usize)> = sample_indices
            .iter()
            .enumerate()
            .map(|(si, &sv_idx)| (sv_idx, si))
            .collect();
        sorted_samples.sort_unstable();

        let mut scales_f16 = vec![0u16; rows * gpr];
        let mut sample_buf = vec![0.0_f64; sample_indices.len() * subvec_dim];
        let stride_sv = subvecs_per_row * subvec_dim;
        let chunk_step = row_chunk.max(1);

        // Pass 1: normalize chunk-by-chunk, store scales_f16, and harvest only the <= 4096 sampled subvectors.
        let mut s_cursor = 0usize;
        let mut r_start = 0usize;
        while r_start < rows {
            let count = (rows - r_start).min(chunk_step);
            let mat = read_chunk(r_start, count)?;
            if mat.rows() != count || mat.cols() != cols {
                return Err(MatrixError::DimensionMismatch {
                    expected: count,
                    actual: mat.rows(),
                });
            }
            let rotated = rotate_rows_if_enabled(&mat, hadamard);
            let mut norm_chunk = vec![0.0_f64; count * stride_sv];
            for lr in 0..count {
                let row = &rotated[lr * cols..(lr + 1) * cols];
                let dst = &mut norm_chunk[lr * stride_sv..(lr + 1) * stride_sv];
                for g in 0..gpr {
                    let start = g * group_size;
                    let end = (start + group_size).min(cols);
                    let slice = &row[start..end];
                    let rms =
                        (slice.iter().map(|v| v * v).sum::<f64>() / slice.len() as f64).sqrt();
                    let s_bits = f32_to_f16(rms as f32);
                    let scale = f64::from(f16_to_f32(s_bits));
                    scales_f16[(r_start + lr) * gpr + g] = s_bits;
                    if scale > 1e-12 {
                        for c in start..end {
                            dst[c] = row[c] / scale;
                        }
                    }
                }
            }
            let sv_lo = r_start * subvecs_per_row;
            let sv_hi = (r_start + count) * subvecs_per_row;
            while s_cursor < sorted_samples.len() && sorted_samples[s_cursor].0 < sv_hi {
                let (sv_idx, si) = sorted_samples[s_cursor];
                if sv_idx >= sv_lo {
                    let local_sv = sv_idx - sv_lo;
                    sample_buf[si * subvec_dim..(si + 1) * subvec_dim].copy_from_slice(
                        &norm_chunk[local_sv * subvec_dim..(local_sv + 1) * subvec_dim],
                    );
                }
                s_cursor += 1;
            }
            r_start += count;
        }

        // Train stage codebooks exclusively on the <= 4096 sampled subvectors (exact match to fit()).
        let mut sample_residual = sample_buf;
        let mut codebooks_f16 = Vec::with_capacity(num_stages * codebook_size * subvec_dim);
        let mut stage_cb_decoded: Vec<Vec<f64>> = Vec::with_capacity(num_stages);
        let k_eff = codebook_size.min(sample_indices.len().max(1));

        for _stage in 0..num_stages {
            let mut centroids = vec![0.0_f64; codebook_size * subvec_dim];
            let first_si = rng.next_usize(sample_indices.len());
            centroids[..subvec_dim].copy_from_slice(
                &sample_residual[first_si * subvec_dim..(first_si + 1) * subvec_dim],
            );
            let mut min_dists = vec![f64::INFINITY; sample_indices.len()];
            for c_idx in 1..k_eff {
                let prev = &centroids[(c_idx - 1) * subvec_dim..c_idx * subvec_dim];
                let mut best_si = 0usize;
                let mut best_d = -1.0_f64;
                for si in 0..sample_indices.len() {
                    let v = &sample_residual[si * subvec_dim..(si + 1) * subvec_dim];
                    let d = sq_dist(v, prev);
                    if d < min_dists[si] {
                        min_dists[si] = d;
                    }
                    if min_dists[si] > best_d {
                        best_d = min_dists[si];
                        best_si = si;
                    }
                }
                centroids[c_idx * subvec_dim..(c_idx + 1) * subvec_dim].copy_from_slice(
                    &sample_residual[best_si * subvec_dim..(best_si + 1) * subvec_dim],
                );
            }

            let mut sums = vec![0.0_f64; codebook_size * subvec_dim];
            let mut counts = vec![0usize; codebook_size];
            for _ in 0..6 {
                sums.fill(0.0);
                counts.fill(0);
                for si in 0..sample_indices.len() {
                    let v = &sample_residual[si * subvec_dim..(si + 1) * subvec_dim];
                    let best_k = nearest_centroid(v, &centroids, k_eff, subvec_dim);
                    counts[best_k] += 1;
                    let dst = &mut sums[best_k * subvec_dim..(best_k + 1) * subvec_dim];
                    for (s, &vv) in dst.iter_mut().zip(v) {
                        *s += vv;
                    }
                }
                for k in 0..k_eff {
                    if counts[k] > 0 {
                        let inv = 1.0 / counts[k] as f64;
                        let dst = &mut centroids[k * subvec_dim..(k + 1) * subvec_dim];
                        let src = &sums[k * subvec_dim..(k + 1) * subvec_dim];
                        for (c_val, &s_val) in dst.iter_mut().zip(src) {
                            *c_val = s_val * inv;
                        }
                    }
                }
            }

            let mut stage_cb_f16 = Vec::with_capacity(codebook_size * subvec_dim);
            let mut cb_decoded = vec![0.0_f64; codebook_size * subvec_dim];
            for (i, &c) in centroids.iter().enumerate() {
                let bits = f32_to_f16(c as f32);
                stage_cb_f16.push(bits);
                cb_decoded[i] = f64::from(f16_to_f32(bits));
            }
            codebooks_f16.extend_from_slice(&stage_cb_f16);
            if _stage + 1 < num_stages {
                for si in 0..sample_indices.len() {
                    let v = &mut sample_residual[si * subvec_dim..(si + 1) * subvec_dim];
                    let k = nearest_centroid(v, &cb_decoded, k_eff, subvec_dim);
                    let cb = &cb_decoded[k * subvec_dim..(k + 1) * subvec_dim];
                    for (rv, &cv) in v.iter_mut().zip(cb) {
                        *rv -= cv;
                    }
                }
            }
            stage_cb_decoded.push(cb_decoded);
        }

        // Pass 2: assign nearest codes stage-by-stage per row chunk using stored scales_f16.
        let mut codes = vec![0u8; total_subvecs * num_stages];
        let mut r_start = 0usize;
        while r_start < rows {
            let count = (rows - r_start).min(chunk_step);
            let mat = read_chunk(r_start, count)?;
            let rotated = rotate_rows_if_enabled(&mat, hadamard);
            let mut res_chunk = vec![0.0_f64; count * stride_sv];
            for lr in 0..count {
                let row = &rotated[lr * cols..(lr + 1) * cols];
                let dst = &mut res_chunk[lr * stride_sv..(lr + 1) * stride_sv];
                for g in 0..gpr {
                    let start = g * group_size;
                    let end = (start + group_size).min(cols);
                    let s_bits = scales_f16[(r_start + lr) * gpr + g];
                    let scale = f64::from(f16_to_f32(s_bits));
                    if scale > 1e-12 {
                        for c in start..end {
                            dst[c] = row[c] / scale;
                        }
                    }
                }
            }
            let chunk_sv = count * subvecs_per_row;
            let sv_offset = r_start * subvecs_per_row;
            for (stage, cb_decoded) in stage_cb_decoded.iter().enumerate() {
                let assigned: Vec<u8> = if chunk_sv >= 512 {
                    (0..chunk_sv)
                        .into_par_iter()
                        .map(|local_sv| {
                            let v = &res_chunk[local_sv * subvec_dim..(local_sv + 1) * subvec_dim];
                            nearest_centroid(v, cb_decoded, k_eff, subvec_dim) as u8
                        })
                        .collect()
                } else {
                    (0..chunk_sv)
                        .map(|local_sv| {
                            let v = &res_chunk[local_sv * subvec_dim..(local_sv + 1) * subvec_dim];
                            nearest_centroid(v, cb_decoded, k_eff, subvec_dim) as u8
                        })
                        .collect()
                };
                for (local_sv, &k) in assigned.iter().enumerate() {
                    codes[(sv_offset + local_sv) * num_stages + stage] = k;
                    if stage + 1 < num_stages {
                        let cb =
                            &cb_decoded[k as usize * subvec_dim..(k as usize + 1) * subvec_dim];
                        let v = &mut res_chunk[local_sv * subvec_dim..(local_sv + 1) * subvec_dim];
                        for (rv, &cv) in v.iter_mut().zip(cb) {
                            *rv -= cv;
                        }
                    }
                }
            }
            r_start += count;
        }

        Ok(Self {
            rows,
            cols,
            subvec_dim,
            codebook_size,
            num_stages,
            group_size,
            hadamard,
            codebooks_f16,
            scales_f16,
            codes,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_raw(
        rows: usize,
        cols: usize,
        subvec_dim: usize,
        codebook_size: usize,
        num_stages: usize,
        group_size: usize,
        hadamard: HadamardSpec,
        codebooks_f16: Vec<u16>,
        scales_f16: Vec<u16>,
        codes: Vec<u8>,
    ) -> Result<Self, MatrixError> {
        if rows == 0
            || cols == 0
            || subvec_dim == 0
            || codebook_size == 0
            || codebook_size > 256
            || num_stages == 0
            || group_size == 0
        {
            return Err(MatrixError::Empty);
        }
        let expected_cb = num_stages
            .saturating_mul(codebook_size)
            .saturating_mul(subvec_dim);
        let expected_scales = rows.saturating_mul(cols.div_ceil(group_size));
        let expected_codes = rows
            .saturating_mul(cols.div_ceil(subvec_dim))
            .saturating_mul(num_stages);
        if codebooks_f16.len() != expected_cb
            || scales_f16.len() != expected_scales
            || codes.len() != expected_codes
        {
            return Err(MatrixError::ElementCountMismatch {
                expected: expected_codes,
                actual: codes.len(),
            });
        }
        Ok(Self {
            rows,
            cols,
            subvec_dim,
            codebook_size,
            num_stages,
            group_size,
            hadamard,
            codebooks_f16,
            scales_f16,
            codes,
        })
    }

    pub fn subvec_dim(&self) -> usize {
        self.subvec_dim
    }
    pub fn codebook_size(&self) -> usize {
        self.codebook_size
    }
    pub fn num_stages(&self) -> usize {
        self.num_stages
    }
    pub fn group_size(&self) -> usize {
        self.group_size
    }
    pub fn hadamard(&self) -> HadamardSpec {
        self.hadamard
    }
    pub fn codebooks_f16(&self) -> &[u16] {
        &self.codebooks_f16
    }
    pub fn scales_f16(&self) -> &[u16] {
        &self.scales_f16
    }
    pub fn codes(&self) -> &[u8] {
        &self.codes
    }

    pub fn decode_row(&self, row: usize) -> Result<Vec<f64>, MatrixError> {
        if row >= self.rows {
            return Err(MatrixError::DimensionMismatch {
                expected: self.rows,
                actual: row,
            });
        }
        let gpr = self.cols.div_ceil(self.group_size);
        let spr = self.cols.div_ceil(self.subvec_dim);
        let cb_stage_stride = self.codebook_size * self.subvec_dim;
        let mut out = vec![0.0_f64; self.cols];
        for sv in 0..spr {
            let code_base = (row * spr + sv) * self.num_stages;
            let col_start = sv * self.subvec_dim;
            let len = (self.cols - col_start).min(self.subvec_dim);
            for stage in 0..self.num_stages {
                let k = self.codes[code_base + stage] as usize;
                let cb_off = stage * cb_stage_stride + k * self.subvec_dim;
                for i in 0..len {
                    out[col_start + i] += f64::from(f16_to_f32(self.codebooks_f16[cb_off + i]));
                }
            }
        }
        for (c, slot) in out.iter_mut().enumerate() {
            let g = c / self.group_size;
            *slot *= f64::from(f16_to_f32(self.scales_f16[row * gpr + g]));
        }
        if self.hadamard.is_enabled() {
            apply_hadamard_inverse(&mut out, self.hadamard.block_size, self.hadamard.seed);
        }
        Ok(out)
    }
}

#[inline]
fn sq_dist(a: &[f64], b: &[f64]) -> f64 {
    let mut d = 0.0_f64;
    for (&x, &y) in a.iter().zip(b) {
        let diff = x - y;
        d += diff * diff;
    }
    d
}

#[inline]
fn nearest_centroid(v: &[f64], centroids: &[f64], k_eff: usize, dim: usize) -> usize {
    let mut best_k = 0usize;
    let mut best_d = f64::INFINITY;
    for k in 0..k_eff {
        let c = &centroids[k * dim..(k + 1) * dim];
        let d = sq_dist(v, c);
        if d < best_d {
            best_d = d;
            best_k = k;
        }
    }
    best_k
}

impl LinearOperator for VectorQuantMatrix {
    fn method_name(&self) -> &'static str {
        match (self.num_stages, self.subvec_dim) {
            (1, 8) => "VQ_D8_K256",
            (2, 8) => "RVQ_D8_2X256",
            (1, 4) => "VQ_D4_K256",
            (2, 4) => "RVQ_D4_2X256",
            _ => "VECTOR_QUANT",
        }
    }

    fn rows(&self) -> usize {
        self.rows
    }
    fn cols(&self) -> usize {
        self.cols
    }

    fn matvec(&self, vector: &[f64]) -> Result<Vec<f64>, MatrixError> {
        if vector.len() != self.cols {
            return Err(MatrixError::DimensionMismatch {
                expected: self.cols,
                actual: vector.len(),
            });
        }
        let x = rotate_input_if_enabled(vector, self.hadamard);
        let gpr = self.cols.div_ceil(self.group_size);
        let spr = self.cols.div_ceil(self.subvec_dim);
        let cb_stage_stride = self.codebook_size * self.subvec_dim;

        // Fast path when subvectors do not straddle group boundaries (always true for
        // power-of-two `subvec_dim` dividing `group_size`): precompute codebook-activation
        // inner-product LUT once, turning every row dot product into pure table lookups!
        let aligned = self.group_size.is_multiple_of(self.subvec_dim);
        if aligned {
            let mut lut = vec![0.0_f64; self.num_stages * spr * self.codebook_size];
            for stage in 0..self.num_stages {
                for sv in 0..spr {
                    let col_start = sv * self.subvec_dim;
                    let len = (self.cols - col_start).min(self.subvec_dim);
                    let x_blk = &x[col_start..col_start + len];
                    let lut_base = (stage * spr + sv) * self.codebook_size;
                    for k in 0..self.codebook_size {
                        let cb_off = stage * cb_stage_stride + k * self.subvec_dim;
                        let mut dot = 0.0_f64;
                        for (&codebook_value, &input_value) in self.codebooks_f16
                            [cb_off..cb_off + len]
                            .iter()
                            .zip(x_blk.iter())
                        {
                            dot += f64::from(f16_to_f32(codebook_value)) * input_value;
                        }
                        lut[lut_base + k] = dot;
                    }
                }
            }
            let sv_per_group = self.group_size / self.subvec_dim;
            let row_dot = |r: usize| -> f64 {
                let mut sum = 0.0_f64;
                for g in 0..gpr {
                    let scale = f64::from(f16_to_f32(self.scales_f16[r * gpr + g]));
                    let sv_start = g * sv_per_group;
                    let sv_end = (sv_start + sv_per_group).min(spr);
                    let mut g_acc = 0.0_f64;
                    for sv in sv_start..sv_end {
                        let code_base = (r * spr + sv) * self.num_stages;
                        for stage in 0..self.num_stages {
                            let k = self.codes[code_base + stage] as usize;
                            g_acc += lut[(stage * spr + sv) * self.codebook_size + k];
                        }
                    }
                    sum += scale * g_acc;
                }
                sum
            };
            if self.rows >= 64 {
                return Ok((0..self.rows).into_par_iter().map(row_dot).collect());
            }
            return Ok((0..self.rows).map(row_dot).collect());
        }

        // General fallback for non-aligned subvector/group sizes
        let mut out = Vec::with_capacity(self.rows);
        for r in 0..self.rows {
            let row = self.decode_row(r)?;
            let dot: f64 = row.iter().zip(vector).map(|(a, b)| a * b).sum();
            out.push(dot);
        }
        Ok(out)
    }

    fn reconstruct_dense(&self) -> Result<DenseMatrix, MatrixError> {
        let mut data = Vec::with_capacity(self.rows * self.cols);
        for r in 0..self.rows {
            data.extend(self.decode_row(r)?);
        }
        DenseMatrix::from_flat(self.rows, self.cols, data)
    }

    fn storage_breakdown(&self) -> StorageBreakdown {
        StorageBreakdown {
            payload_bytes: self.codes.len(),
            scale_metadata_bytes: self.scales_f16.len() * 2,
            structure_bytes: self.codebooks_f16.len() * 2,
            header_bytes: RESONANCE_HEADER_BYTES,
        }
    }
}

// ---------------------------------------------------------------------------
// 6. PROJECT ECHO — Compact Low-Rank & Sparse Residual Fidelity Recovery
// ---------------------------------------------------------------------------

/// Base ultra-low-bit representation wrapped by [`EchoCorrectedMatrix`].
#[derive(Debug, Clone, PartialEq)]
pub enum EchoBaseOperator {
    Int3Asym(Int3AsymGroupMatrix),
    Int2Asym(Int2AsymGroupMatrix),
    Ternary(TernaryPackedMatrix),
    VectorQuant(VectorQuantMatrix),
}

impl EchoBaseOperator {
    pub fn decode_row(&self, row: usize) -> Result<Vec<f64>, MatrixError> {
        match self {
            Self::Int3Asym(m) => m.decode_row(row),
            Self::Int2Asym(m) => m.decode_row(row),
            Self::Ternary(m) => m.decode_row(row),
            Self::VectorQuant(m) => m.decode_row(row),
        }
    }
}

impl LinearOperator for EchoBaseOperator {
    fn method_name(&self) -> &'static str {
        match self {
            Self::Int3Asym(m) => m.method_name(),
            Self::Int2Asym(m) => m.method_name(),
            Self::Ternary(m) => m.method_name(),
            Self::VectorQuant(m) => m.method_name(),
        }
    }

    fn rows(&self) -> usize {
        match self {
            Self::Int3Asym(m) => m.rows(),
            Self::Int2Asym(m) => m.rows(),
            Self::Ternary(m) => m.rows(),
            Self::VectorQuant(m) => m.rows(),
        }
    }

    fn cols(&self) -> usize {
        match self {
            Self::Int3Asym(m) => m.cols(),
            Self::Int2Asym(m) => m.cols(),
            Self::Ternary(m) => m.cols(),
            Self::VectorQuant(m) => m.cols(),
        }
    }

    fn matvec(&self, vector: &[f64]) -> Result<Vec<f64>, MatrixError> {
        match self {
            Self::Int3Asym(m) => m.matvec(vector),
            Self::Int2Asym(m) => m.matvec(vector),
            Self::Ternary(m) => m.matvec(vector),
            Self::VectorQuant(m) => m.matvec(vector),
        }
    }

    fn reconstruct_dense(&self) -> Result<DenseMatrix, MatrixError> {
        match self {
            Self::Int3Asym(m) => m.reconstruct_dense(),
            Self::Int2Asym(m) => m.reconstruct_dense(),
            Self::Ternary(m) => m.reconstruct_dense(),
            Self::VectorQuant(m) => m.reconstruct_dense(),
        }
    }

    fn storage_breakdown(&self) -> StorageBreakdown {
        match self {
            Self::Int3Asym(m) => m.storage_breakdown(),
            Self::Int2Asym(m) => m.storage_breakdown(),
            Self::Ternary(m) => m.storage_breakdown(),
            Self::VectorQuant(m) => m.storage_breakdown(),
        }
    }
}

/// PROJECT ECHO — Compact Fidelity Recovery Operator:
/// `W_hat = W_base + U_echo * V_echo^T + SparseResidual`
///
/// Fits compact INT8 low-rank SVD recovery factors (`rank = 4..16`) and/or top-k
/// FP16 sparse outlier corrections directly onto the residual `E = W - W_base`
/// (optionally weighted by real activation channel RMS `act_scales`).
/// Every recovery byte is strictly counted in [`StorageBreakdown`].
#[derive(Debug, Clone, PartialEq)]
pub struct EchoCorrectedMatrix {
    base: EchoBaseOperator,
    low_rank_adapter: Option<LowRankSvdMatrix>,
    sparse_residual: Option<SparseResidual>,
}

impl EchoCorrectedMatrix {
    pub fn fit(
        original: &DenseMatrix,
        base: EchoBaseOperator,
        echo_rank: usize,
        sparse_fraction: f64,
        seed: u64,
    ) -> Result<Self, MatrixError> {
        let base_dense = base.reconstruct_dense()?;
        let mut residual = original.sub(&base_dense)?;

        let sparse_residual = if sparse_fraction > 0.0 {
            let sr = SparseResidual::from_residual_top_fraction(&residual, sparse_fraction);
            if sr.nnz() > 0 {
                let mut res_data = residual.as_slice().to_vec();
                for (&idx, &bits) in sr.indices().iter().zip(sr.values_f16()) {
                    res_data[idx as usize] -= f64::from(f16_to_f32(bits));
                }
                residual = DenseMatrix::from_flat(residual.rows(), residual.cols(), res_data)?;
                Some(sr)
            } else {
                None
            }
        } else {
            None
        };

        let low_rank_adapter = if echo_rank > 0 {
            let r = echo_rank.min(original.rows().min(original.cols()));
            if r > 0 {
                Some(LowRankSvdMatrix::from_matrix(
                    &residual,
                    r,
                    FactorPrecision::Int8Sym,
                    seed ^ 0x4543_484f_5245_4356,
                )?)
            } else {
                None
            }
        } else {
            None
        };

        Ok(Self {
            base,
            low_rank_adapter,
            sparse_residual,
        })
    }

    pub fn from_parts(
        base: EchoBaseOperator,
        low_rank_adapter: Option<LowRankSvdMatrix>,
        sparse_residual: Option<SparseResidual>,
    ) -> Self {
        Self {
            base,
            low_rank_adapter,
            sparse_residual,
        }
    }

    pub fn base(&self) -> &EchoBaseOperator {
        &self.base
    }
    pub fn low_rank_adapter(&self) -> Option<&LowRankSvdMatrix> {
        self.low_rank_adapter.as_ref()
    }
    pub fn sparse_residual(&self) -> Option<&SparseResidual> {
        self.sparse_residual.as_ref()
    }

    pub fn decode_row(&self, row: usize) -> Result<Vec<f64>, MatrixError> {
        let mut out = self.base.decode_row(row)?;
        if let Some(lr) = &self.low_rank_adapter {
            let u = lr.left().reconstruct_dense()?;
            let v = lr.right().reconstruct_dense()?;
            let rank = u.cols();
            let cols = v.cols();
            let u_row = &u.as_slice()[row * rank..(row + 1) * rank];
            let v_data = v.as_slice();
            for (k, &uk) in u_row.iter().enumerate() {
                let v_row = &v_data[k * cols..(k + 1) * cols];
                for (a, &vk) in out.iter_mut().zip(v_row) {
                    *a += uk * vk;
                }
            }
        }
        if let Some(sr) = &self.sparse_residual {
            let cols = self.cols();
            let row_start = row * cols;
            let row_end = row_start + cols;
            for (&idx, &bits) in sr.indices().iter().zip(sr.values_f16()) {
                let i = idx as usize;
                if i >= row_start && i < row_end {
                    out[i - row_start] += f64::from(f16_to_f32(bits));
                }
            }
        }
        Ok(out)
    }
}

impl LinearOperator for EchoCorrectedMatrix {
    fn method_name(&self) -> &'static str {
        match &self.base {
            EchoBaseOperator::Int3Asym(_) => "INT3_ECHO",
            EchoBaseOperator::Int2Asym(_) => "INT2_HADAMARD_ECHO",
            EchoBaseOperator::Ternary(_) => "TERNARY_HADAMARD_ECHO",
            EchoBaseOperator::VectorQuant(_) => "VQ_ECHO",
        }
    }

    fn rows(&self) -> usize {
        self.base.rows()
    }
    fn cols(&self) -> usize {
        self.base.cols()
    }

    fn matvec(&self, vector: &[f64]) -> Result<Vec<f64>, MatrixError> {
        let mut y = self.base.matvec(vector)?;
        if let Some(lr) = &self.low_rank_adapter {
            let dy = lr.matvec(vector)?;
            for (a, &b) in y.iter_mut().zip(&dy) {
                *a += b;
            }
        }
        if let Some(sr) = &self.sparse_residual {
            sr.add_matvec_into(vector, &mut y)?;
        }
        Ok(y)
    }

    fn reconstruct_dense(&self) -> Result<DenseMatrix, MatrixError> {
        let mut mat = self.base.reconstruct_dense()?;
        if let Some(lr) = &self.low_rank_adapter {
            let lrm = lr.reconstruct_dense()?;
            mat = mat.add(&lrm)?;
        }
        if let Some(sr) = &self.sparse_residual {
            let mut data = mat.as_slice().to_vec();
            sr.add_dense_into(&mut data);
            mat = DenseMatrix::from_flat(mat.rows(), mat.cols(), data)?;
        }
        Ok(mat)
    }

    fn storage_breakdown(&self) -> StorageBreakdown {
        let b = self.base.storage_breakdown();
        let lr = self
            .low_rank_adapter
            .as_ref()
            .map_or(0, |m| m.storage_breakdown().total_bytes());
        let sr = self
            .sparse_residual
            .as_ref()
            .map_or(0, SparseResidual::entry_bytes);
        StorageBreakdown {
            payload_bytes: b.payload_bytes,
            scale_metadata_bytes: b.scale_metadata_bytes,
            structure_bytes: b.structure_bytes.saturating_add(lr).saturating_add(sr),
            header_bytes: b.header_bytes,
        }
    }
}

// ---------------------------------------------------------------------------
// 7. QML Resonance Representation Family (`QMR-300` -> `QMR-150`) & MAP-B
// ---------------------------------------------------------------------------

/// The 7-rung Sub-3-Bit Research Ladder targeting complete executable artifacts
/// between `3.00` and `1.50` effective bits per parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResonanceProfile {
    Qmr300,
    Qmr275,
    Qmr250,
    Qmr225,
    Qmr200,
    Qmr175,
    Qmr150,
    /// PROJECT TITAN role-protected & calibrated 2.00 bpp profile (preserves QMR-200 control intact).
    Qmr200V2,
    /// PROJECT TITAN sub-2-bit research ladder: 1.90 bpp.
    Qmr190,
    /// PROJECT TITAN sub-2-bit research ladder: 1.80 bpp.
    Qmr180,
    /// PROJECT TITAN role-protected & calibrated 1.75 bpp profile.
    Qmr175V2,
    /// PROJECT TITAN sub-2-bit research ladder: 1.65 bpp.
    Qmr165,
    /// PROJECT TITAN role-protected & calibrated 1.50 bpp profile.
    Qmr150V2,
}

impl ResonanceProfile {
    pub const ALL: [Self; 7] = [
        Self::Qmr300,
        Self::Qmr275,
        Self::Qmr250,
        Self::Qmr225,
        Self::Qmr200,
        Self::Qmr175,
        Self::Qmr150,
    ];

    pub const TITAN_LADDER: [Self; 6] = [
        Self::Qmr200V2,
        Self::Qmr190,
        Self::Qmr180,
        Self::Qmr175V2,
        Self::Qmr165,
        Self::Qmr150V2,
    ];

    pub fn code(self) -> &'static str {
        match self {
            Self::Qmr300 => "QMR-300",
            Self::Qmr275 => "QMR-275",
            Self::Qmr250 => "QMR-250",
            Self::Qmr225 => "QMR-225",
            Self::Qmr200 => "QMR-200",
            Self::Qmr175 => "QMR-175",
            Self::Qmr150 => "QMR-150",
            Self::Qmr200V2 => "QMR-200-v2",
            Self::Qmr190 => "QMR-190",
            Self::Qmr180 => "QMR-180",
            Self::Qmr175V2 => "QMR-175-v2",
            Self::Qmr165 => "QMR-165",
            Self::Qmr150V2 => "QMR-150-v2",
        }
    }

    pub fn target_bpp(self) -> f64 {
        match self {
            Self::Qmr300 => 3.00,
            Self::Qmr275 => 2.75,
            Self::Qmr250 => 2.50,
            Self::Qmr225 => 2.25,
            Self::Qmr200 => 2.00,
            Self::Qmr175 => 1.75,
            Self::Qmr150 => 1.50,
            Self::Qmr200V2 => 2.00,
            Self::Qmr190 => 1.90,
            Self::Qmr180 => 1.80,
            Self::Qmr175V2 => 1.75,
            Self::Qmr165 => 1.65,
            Self::Qmr150V2 => 1.50,
        }
    }

    pub fn is_v2(self) -> bool {
        matches!(
            self,
            Self::Qmr200V2
                | Self::Qmr190
                | Self::Qmr180
                | Self::Qmr175V2
                | Self::Qmr165
                | Self::Qmr150V2
        )
    }

    pub fn from_code(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "qmr-300" | "qmr300" | "3.00" => Some(Self::Qmr300),
            "qmr-275" | "qmr275" | "2.75" => Some(Self::Qmr275),
            "qmr-250" | "qmr250" | "2.50" => Some(Self::Qmr250),
            "qmr-225" | "qmr225" | "2.25" => Some(Self::Qmr225),
            "qmr-200" | "qmr200" | "2.00" => Some(Self::Qmr200),
            "qmr-175" | "qmr175" | "1.75" => Some(Self::Qmr175),
            "qmr-150" | "qmr150" | "1.50" => Some(Self::Qmr150),
            "qmr-200-v2" | "qmr200-v2" | "qmr200v2" => Some(Self::Qmr200V2),
            "qmr-190" | "qmr190" | "1.90" => Some(Self::Qmr190),
            "qmr-180" | "qmr180" | "1.80" => Some(Self::Qmr180),
            "qmr-175-v2" | "qmr175-v2" | "qmr175v2" => Some(Self::Qmr175V2),
            "qmr-165" | "qmr165" | "1.65" => Some(Self::Qmr165),
            "qmr-150-v2" | "qmr150-v2" | "qmr150v2" => Some(Self::Qmr150V2),
            _ => None,
        }
    }
}

/// Discrete candidate encoding evaluated by behavior-aware `MAP-B` for a single tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResonanceCandidateKind {
    /// ~1.25 bpp (d=8, K=256, 1-stage Hadamard VQ)
    VqD8Hadamard,
    /// ~1.725 bpp (5 trits/byte, g=128, Hadamard)
    TernaryHadamardG128,
    /// ~1.85 bpp (5 trits/byte, g=64, Hadamard)
    TernaryHadamardG64,
    /// ~2.05-2.20 bpp (Ternary g=128 + rank-8 INT8 Echo adapter)
    TernaryEchoR8,
    /// ~2.125 bpp (2-bit packed, g=256, Hadamard — smooth bridge for role-protected sub-2-bit packs)
    Int2HadamardG256,
    /// ~2.25 bpp (2-bit packed, g=128, Hadamard)
    Int2HadamardG128,
    /// ~2.50 bpp (2-bit packed, g=64, Hadamard)
    Int2HadamardG64,
    /// ~2.65-2.85 bpp (2-bit g=128 + rank-8 INT8 Echo adapter)
    Int2EchoR8,
    /// ~3.25 bpp (3-bit packed, g=128, Hadamard)
    Int3HadamardG128,
    /// ~3.50 bpp (3-bit packed, g=64, Hadamard)
    Int3HadamardG64,
    /// ~4.50 bpp (Q4_0 g=32)
    Int4SymG32,
    /// ~8.25 bpp (INT8 g=64)
    Int8SymG64,
}

impl ResonanceCandidateKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::VqD8Hadamard => "VQ_D8_HADAMARD",
            Self::TernaryHadamardG128 => "TERNARY_HADAMARD_G128",
            Self::TernaryHadamardG64 => "TERNARY_HADAMARD_G64",
            Self::TernaryEchoR8 => "TERNARY_ECHO_R8",
            Self::Int2HadamardG256 => "INT2_HADAMARD_G256",
            Self::Int2HadamardG128 => "INT2_HADAMARD_G128",
            Self::Int2HadamardG64 => "INT2_HADAMARD_G64",
            Self::Int2EchoR8 => "INT2_ECHO_R8",
            Self::Int3HadamardG128 => "INT3_HADAMARD_G128",
            Self::Int3HadamardG64 => "INT3_HADAMARD_G64",
            Self::Int4SymG32 => "INT4_SYM_G32",
            Self::Int8SymG64 => "INT8_SYM_G64",
        }
    }

    pub fn quality_tier(self) -> u8 {
        match self {
            Self::VqD8Hadamard => 0,
            Self::TernaryHadamardG128 => 1,
            Self::TernaryHadamardG64 => 2,
            Self::TernaryEchoR8 => 3,
            Self::Int2HadamardG256 => 4,
            Self::Int2HadamardG128 => 5,
            Self::Int2HadamardG64 => 6,
            Self::Int2EchoR8 => 7,
            Self::Int3HadamardG128 => 8,
            Self::Int3HadamardG64 => 9,
            Self::Int4SymG32 => 10,
            Self::Int8SymG64 => 11,
        }
    }
}

/// Measured candidate evaluation for one tensor inside `MAP-B`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResonanceCandidateEval {
    pub kind: ResonanceCandidateKind,
    pub total_bytes: usize,
    pub effective_bpp: f64,
    pub rel_frob_error: f64,
    pub matvec_rel_error: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hessian_rel_error: Option<f64>,
}

/// Streaming per-tensor profile built during Pass 1 of `MAP-B` so dense weights
/// are immediately dropped before solving the global sub-3-bit budget.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResonanceTensorProfile {
    pub tensor_name: String,
    pub tensor_index: usize,
    pub param_count: usize,
    pub spectral_norm: f64,
    pub behavioral_weight: f64,
    pub candidates: Vec<ResonanceCandidateEval>,
}

/// Optional externally measured per-layer behavioral importance multipliers
/// (e.g., from `qml-behavior` layer drift / RSA / causal ablation studies).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BehaviorImportanceMap {
    /// Multiplier per transformer layer index (default `1.0`; e.g., `2.5` for a high-drift block).
    pub layer_multipliers: BTreeMap<usize, f64>,
    /// Extra multiplier for embedding & output head tensors (default `2.2`).
    pub embedding_multiplier: f64,
    /// Extra multiplier for first & last transformer blocks (default `1.65`).
    pub boundary_block_multiplier: f64,
}

impl BehaviorImportanceMap {
    pub fn default_priors() -> Self {
        Self {
            layer_multipliers: BTreeMap::new(),
            embedding_multiplier: 2.5,
            boundary_block_multiplier: 1.8,
        }
    }

    /// Compute the behavioral importance multiplier for a tensor given its name and total layers.
    pub fn weight_for_tensor(
        &self,
        name: &str,
        layer_idx: Option<usize>,
        total_layers: usize,
    ) -> f64 {
        let lower = name.to_lowercase();
        let mut w = 1.0_f64;
        if lower.contains("embed") || lower.contains("lm_head") {
            w *= self.embedding_multiplier.max(1.0);
        }
        if lower.contains("per_layer_input_gate")
            || lower.contains("per_layer_projection")
            || lower.contains("per_layer_model_projection")
        {
            w *= 2.2;
        }
        if lower.contains("conv.in_proj") || lower.contains("conv.out_proj") {
            w *= 1.6;
        }
        if lower.contains("v_proj")
            || lower.contains("o_proj")
            || lower.contains("out_proj")
            || lower.contains("down_proj")
            || lower.ends_with(".w2.weight")
        {
            w *= 1.25;
        }
        if let Some(l) = layer_idx {
            if l == 0 || (total_layers > 1 && l + 1 >= total_layers) {
                w *= self.boundary_block_multiplier.max(1.0);
            }
            if let Some(&ext) = self.layer_multipliers.get(&l) {
                w *= ext.clamp(0.25, 10.0);
            }
        }
        w
    }
}

/// Final `MAP-B` selection for one tensor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResonanceTensorAllocation {
    pub tensor_name: String,
    pub param_count: usize,
    pub behavioral_weight: f64,
    pub selected: ResonanceCandidateEval,
}

/// Complete `MAP-B` sub-3-bit allocation plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResonanceAllocationPlan {
    pub profile: ResonanceProfile,
    pub target_complete_bpp: f64,
    pub total_parameters: usize,
    pub fixed_overhead_bytes: usize,
    pub target_budget_bytes: usize,
    pub allocated_tensor_bytes: usize,
    pub projected_complete_bytes: usize,
    pub projected_complete_bpp: f64,
    pub budget_satisfied: bool,
    pub allocations: Vec<ResonanceTensorAllocation>,
}

/// Fast direct matvec probe error without dense reconstruction (10-30x faster for MAP-B Pass 1).
fn fast_probe_matvec_error<O: LinearOperator>(
    ref_outputs: &[Vec<f64>],
    probes: &[Vec<f64>],
    op: &O,
) -> Result<f64, MatrixError> {
    let mut sum_rel = 0.0_f64;
    for (expected, probe) in ref_outputs.iter().zip(probes) {
        let actual = op.matvec(probe)?;
        let err_norm = expected
            .iter()
            .zip(&actual)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        let ref_norm = expected.iter().map(|a| a * a).sum::<f64>().sqrt();
        sum_rel += if ref_norm > 1e-15 {
            err_norm / ref_norm
        } else {
            err_norm
        };
    }
    Ok(sum_rel / probes.len().max(1) as f64)
}

/// Profile one 2D matrix across the sub-3-bit resonance candidate menu in Pass 1
/// (constant-memory streaming compatible: drop `mat` immediately after calling).
pub fn profile_tensor_for_resonance(
    tensor_name: &str,
    tensor_index: usize,
    mat: &DenseMatrix,
    behavioral_weight: f64,
    include_vq: bool,
    include_echo: bool,
    seed: u64,
) -> Result<ResonanceTensorProfile, MatrixError> {
    profile_tensor_for_resonance_calibrated(
        tensor_name,
        tensor_index,
        mat,
        behavioral_weight,
        include_vq,
        include_echo,
        None,
        seed,
    )
}

/// Activation-calibrated Pass 1 profiler for `MAP-B`: when `cal` is provided, evaluates
/// candidates using activation-weighted probes (`probe[c] *= input_rms[c]`) and
/// Blockwise Cholesky GPTQ + Hadamard quantizers.
#[allow(clippy::too_many_arguments)]
pub fn profile_tensor_for_resonance_calibrated(
    tensor_name: &str,
    tensor_index: usize,
    mat: &DenseMatrix,
    behavioral_weight: f64,
    include_vq: bool,
    include_echo: bool,
    cal: Option<&crate::gptq::LayerCalibrationStats>,
    seed: u64,
) -> Result<ResonanceTensorProfile, MatrixError> {
    let is_huge_table = mat.rows() > 8192 || mat.cols() > 8192;
    let spectral_norm = if is_huge_table {
        mat.frobenius_norm() / (mat.rows().min(mat.cols()) as f64).sqrt().max(1.0)
    } else {
        truncated_svd(mat, 1, seed.wrapping_add(tensor_index as u64))?.singular_values[0]
    };
    let param_count = mat.rows() * mat.cols();
    let cal_matched = cal.filter(|s| s.cols == mat.cols());
    let mut probes =
        deterministic_probe_vectors(mat.cols(), 3, seed.wrapping_add(tensor_index as u64));
    if let Some(stats) = cal_matched {
        for p in &mut probes {
            for (v, &rms) in p.iter_mut().zip(&stats.input_rms) {
                *v *= rms;
            }
        }
    }
    let ref_outputs: Vec<Vec<f64>> = probes
        .iter()
        .map(|p| mat.matvec(p))
        .collect::<Result<_, _>>()?;
    let h_probes = if is_huge_table {
        cal_matched
            .filter(|s| !s.hessian_blocks.is_empty())
            .map(|stats| {
                crate::gptq::build_hessian_probe_vectors(
                    stats,
                    4,
                    seed.wrapping_add(tensor_index as u64),
                )
            })
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let h_ref_outputs: Vec<Vec<f64>> = if h_probes.is_empty() {
        Vec::new()
    } else {
        h_probes
            .iter()
            .map(|p| mat.matvec(p))
            .collect::<Result<_, _>>()?
    };
    let had = HadamardSpec::new(64, seed ^ (tensor_index as u64).wrapping_mul(0x9e37_79b9));

    let mut candidates = Vec::new();
    macro_rules! push_eval {
        ($kind:expr, $op:expr) => {{
            let op = $op;
            let sb = op.storage_breakdown();
            let total_bytes = sb.total_bytes();
            let effective_bpp = sb.effective_bits_per_param(param_count);
            let mv_err = fast_probe_matvec_error(&ref_outputs, &probes, &op)?;
            let hessian_rel_error =
                if let Some(stats) = cal_matched.filter(|s| !s.hessian_blocks.is_empty()) {
                    if !is_huge_table {
                        let approx = op.reconstruct_dense()?;
                        Some(crate::gptq::hessian_quadratic_rel_error(
                            mat,
                            &approx,
                            &stats.hessian_blocks,
                            stats.block_size,
                        ))
                    } else if !h_probes.is_empty() {
                        Some(fast_probe_matvec_error(&h_ref_outputs, &h_probes, &op)?)
                    } else {
                        None
                    }
                } else {
                    None
                };
            candidates.push(ResonanceCandidateEval {
                kind: $kind,
                total_bytes,
                effective_bpp,
                rel_frob_error: mv_err,
                matvec_rel_error: mv_err,
                hessian_rel_error,
            });
        }};
    }

    // 1. Extreme sub-2-bit candidates (VQ ~1.25 bpp & Ternary ~1.725-1.85 bpp)
    // Pass 1 uses fast screening quantizers evaluated against activation-weighted probes
    // (Pass 2 applies full Blockwise Cholesky GPTQ to the selected winner — ~10x faster!).
    if include_vq && mat.cols() >= 8 {
        let cb_k = if is_huge_table { 64 } else { 256 };
        let vq = VectorQuantMatrix::fit(mat, 8, cb_k, 1, 64, had, seed + tensor_index as u64)?;
        push_eval!(ResonanceCandidateKind::VqD8Hadamard, vq);
    }
    let tern128 = TernaryPackedMatrix::quantize(mat, 128, had)?;
    push_eval!(ResonanceCandidateKind::TernaryHadamardG128, tern128.clone());
    let tern64 = TernaryPackedMatrix::quantize(mat, 64, had)?;
    push_eval!(ResonanceCandidateKind::TernaryHadamardG64, tern64);

    if include_echo && !is_huge_table && mat.rows().min(mat.cols()) >= 16 {
        let echo_t = EchoCorrectedMatrix::fit(
            mat,
            EchoBaseOperator::Ternary(tern128),
            8,
            0.0,
            seed + tensor_index as u64,
        )?;
        push_eval!(ResonanceCandidateKind::TernaryEchoR8, echo_t);
    }

    // 2. 2-bit Hadamard (`g=256/128/64`) + optional Echo recovery (~2.125 - 2.85 bpp)
    let q2_256 = Int2AsymGroupMatrix::quantize(mat, 256, had)?;
    push_eval!(ResonanceCandidateKind::Int2HadamardG256, q2_256);
    let q2_128 = Int2AsymGroupMatrix::quantize(mat, 128, had)?;
    push_eval!(ResonanceCandidateKind::Int2HadamardG128, q2_128.clone());
    let q2_64 = Int2AsymGroupMatrix::quantize(mat, 64, had)?;
    push_eval!(ResonanceCandidateKind::Int2HadamardG64, q2_64);

    if include_echo && !is_huge_table && mat.rows().min(mat.cols()) >= 16 {
        let echo_2 = EchoCorrectedMatrix::fit(
            mat,
            EchoBaseOperator::Int2Asym(q2_128),
            8,
            0.0,
            seed + tensor_index as u64,
        )?;
        push_eval!(ResonanceCandidateKind::Int2EchoR8, echo_2);
    }

    // 3. 3-bit Hadamard (~3.25 - 3.50 bpp) + Q4_0 (~4.50 bpp) + INT8 (~8.25 bpp)
    let q3_128 = Int3AsymGroupMatrix::quantize(mat, 128, had)?;
    push_eval!(ResonanceCandidateKind::Int3HadamardG128, q3_128);
    let q3_64 = Int3AsymGroupMatrix::quantize(mat, 64, had)?;
    push_eval!(ResonanceCandidateKind::Int3HadamardG64, q3_64);
    let q4 = Int4SymGroupMatrix::quantize(mat, 32)?;
    push_eval!(ResonanceCandidateKind::Int4SymG32, q4);
    let q8 = Int8SymMatrix::quantize(mat, 64)?;
    push_eval!(ResonanceCandidateKind::Int8SymG64, q8);

    candidates.sort_by(|a, b| {
        a.total_bytes
            .cmp(&b.total_bytes)
            .then(a.matvec_rel_error.total_cmp(&b.matvec_rel_error))
    });

    Ok(ResonanceTensorProfile {
        tensor_name: tensor_name.to_owned(),
        tensor_index,
        param_count,
        spectral_norm,
        behavioral_weight: behavioral_weight.max(0.1),
        candidates,
    })
}

/// Generic bounded-memory chunked quantization helper: streams row chunks through `read_chunk`,
/// applies `quant_chunk` to each chunk, and combines them with `assemble`.
pub fn quantize_from_row_chunks<T, R, Q, A>(
    rows: usize,
    row_chunk: usize,
    mut read_chunk: R,
    mut quant_chunk: Q,
    assemble: A,
) -> Result<T, MatrixError>
where
    R: FnMut(usize, usize) -> Result<DenseMatrix, MatrixError>,
    Q: FnMut(&DenseMatrix) -> Result<T, MatrixError>,
    A: FnOnce(Vec<T>) -> Result<T, MatrixError>,
{
    if rows == 0 {
        return Err(MatrixError::Empty);
    }
    let step = row_chunk.max(1);
    let mut chunks = Vec::new();
    let mut start = 0_usize;
    while start < rows {
        let count = (rows - start).min(step);
        let mat = read_chunk(start, count)?;
        chunks.push(quant_chunk(&mat)?);
        start += count;
    }
    assemble(chunks)
}

/// Bounded-memory streaming equivalent of [`profile_tensor_for_resonance_calibrated`] for huge
/// 2D tables (`[262144, 8960]` Gemma 4 PLE, `[262144, 1536]` vocab embeddings) that would exceed
/// `DEFAULT_MAX_TENSOR_BYTES` or host RAM if decoded into a single `f64` matrix.
#[allow(clippy::too_many_arguments)]
pub fn profile_tensor_for_resonance_chunked<R>(
    tensor_name: &str,
    tensor_index: usize,
    rows: usize,
    cols: usize,
    behavioral_weight: f64,
    include_vq: bool,
    cal: Option<&crate::gptq::LayerCalibrationStats>,
    seed: u64,
    row_chunk: usize,
    mut read_chunk: R,
) -> Result<ResonanceTensorProfile, MatrixError>
where
    R: FnMut(usize, usize) -> Result<DenseMatrix, MatrixError>,
{
    if rows == 0 || cols == 0 {
        return Err(MatrixError::Empty);
    }
    let param_count = rows * cols;
    let cal_matched = cal.filter(|s| s.cols == cols);
    let mut probes = deterministic_probe_vectors(cols, 3, seed.wrapping_add(tensor_index as u64));
    if let Some(stats) = cal_matched {
        for p in &mut probes {
            for (v, &rms) in p.iter_mut().zip(&stats.input_rms) {
                *v *= rms;
            }
        }
    }
    let h_probes = cal_matched
        .filter(|s| !s.hessian_blocks.is_empty())
        .map(|stats| {
            crate::gptq::build_hessian_probe_vectors(
                stats,
                4,
                seed.wrapping_add(tensor_index as u64),
            )
        })
        .unwrap_or_default();

    // Single shared bounded-memory row-chunk scan: read each chunk ONCE, compute exact Frobenius
    // norm + reference probe matvecs, and evaluate all 9 row-chunked candidates in parallel via Rayon
    // while immediately dropping each quantized chunk matrix.
    let align_q4 = qml_model_align_helper(cols, 32, true);
    let align_q8 = qml_model_align_helper(cols, 64, false);
    let align_lcm = {
        let (mut a, mut b) = (align_q4, align_q8);
        while b != 0 {
            let t = a % b;
            a = b;
            b = t;
        }
        align_q4.saturating_mul(align_q8 / a.max(1)).max(1)
    };
    let step = {
        let base = row_chunk.max(1);
        let rounded = base.div_ceil(align_lcm).saturating_mul(align_lcm);
        if rounded <= base.saturating_mul(2) {
            rounded
        } else {
            base
        }
    };
    let had = HadamardSpec::new(64, seed ^ (tensor_index as u64).wrapping_mul(0x9e37_79b9));

    #[derive(Clone)]
    struct ChunkCandAccum {
        kind: ResonanceCandidateKind,
        header_bytes: usize,
        body_bytes: usize,
        err_sq: Vec<f64>,
        h_err_sq: Vec<f64>,
    }
    impl ChunkCandAccum {
        fn new(kind: ResonanceCandidateKind, n_p: usize, n_hp: usize) -> Self {
            Self {
                kind,
                header_bytes: 0,
                body_bytes: 0,
                err_sq: vec![0.0; n_p],
                h_err_sq: vec![0.0; n_hp],
            }
        }
    }

    let kinds = [
        ResonanceCandidateKind::TernaryHadamardG128,
        ResonanceCandidateKind::TernaryHadamardG64,
        ResonanceCandidateKind::Int2HadamardG256,
        ResonanceCandidateKind::Int2HadamardG128,
        ResonanceCandidateKind::Int2HadamardG64,
        ResonanceCandidateKind::Int3HadamardG128,
        ResonanceCandidateKind::Int3HadamardG64,
        ResonanceCandidateKind::Int4SymG32,
        ResonanceCandidateKind::Int8SymG64,
    ];
    let mut accums: Vec<ChunkCandAccum> = kinds
        .iter()
        .map(|&k| ChunkCandAccum::new(k, probes.len(), h_probes.len()))
        .collect();

    let mut frob_sq = 0.0_f64;
    let mut ref_sq = vec![0.0_f64; probes.len()];
    let mut h_ref_sq = vec![0.0_f64; h_probes.len()];
    let mut ref_outputs: Vec<Vec<f64>> = if include_vq {
        vec![Vec::with_capacity(rows); probes.len()]
    } else {
        Vec::new()
    };
    let mut h_ref_outputs: Vec<Vec<f64>> = if include_vq {
        vec![Vec::with_capacity(rows); h_probes.len()]
    } else {
        Vec::new()
    };

    let mut r_start = 0_usize;
    let mut first_chunk = true;
    while r_start < rows {
        let count = (rows - r_start).min(step);
        let chunk = read_chunk(r_start, count)?;
        frob_sq += chunk.as_slice().iter().map(|v| v * v).sum::<f64>();
        let mut chunk_refs: Vec<Vec<f64>> = Vec::with_capacity(probes.len());
        for (pi, p) in probes.iter().enumerate() {
            let y = chunk.matvec(p)?;
            ref_sq[pi] += y.iter().map(|v| v * v).sum::<f64>();
            if include_vq {
                ref_outputs[pi].extend_from_slice(&y);
            }
            chunk_refs.push(y);
        }
        let mut chunk_h_refs: Vec<Vec<f64>> = Vec::with_capacity(h_probes.len());
        for (hi, hp) in h_probes.iter().enumerate() {
            let y = chunk.matvec(hp)?;
            h_ref_sq[hi] += y.iter().map(|v| v * v).sum::<f64>();
            if include_vq {
                h_ref_outputs[hi].extend_from_slice(&y);
            }
            chunk_h_refs.push(y);
        }

        type ChunkEval = (usize, usize, Vec<f64>, Vec<f64>);
        // Evaluate all 9 quantizers on `&chunk` in parallel via Rayon and immediately drop them.
        use rayon::prelude::*;
        let chunk_evals: Result<Vec<ChunkEval>, MatrixError> = kinds
            .par_iter()
            .map(|&kind| {
                fn eval_op<O: LinearOperator>(
                    op: &O,
                    probes: &[Vec<f64>],
                    h_probes: &[Vec<f64>],
                    chunk_refs: &[Vec<f64>],
                    chunk_h_refs: &[Vec<f64>],
                ) -> Result<(usize, usize, Vec<f64>, Vec<f64>), MatrixError> {
                    let sb = op.storage_breakdown();
                    let body = sb.payload_bytes + sb.scale_metadata_bytes + sb.structure_bytes;
                    let mut p_err = Vec::with_capacity(probes.len());
                    for (expected, probe) in chunk_refs.iter().zip(probes) {
                        let actual = op.matvec(probe)?;
                        let sq = expected
                            .iter()
                            .zip(&actual)
                            .map(|(a, b)| (a - b) * (a - b))
                            .sum::<f64>();
                        p_err.push(sq);
                    }
                    let mut h_err = Vec::with_capacity(h_probes.len());
                    for (expected, probe) in chunk_h_refs.iter().zip(h_probes) {
                        let actual = op.matvec(probe)?;
                        let sq = expected
                            .iter()
                            .zip(&actual)
                            .map(|(a, b)| (a - b) * (a - b))
                            .sum::<f64>();
                        h_err.push(sq);
                    }
                    Ok((sb.header_bytes, body, p_err, h_err))
                }
                match kind {
                    ResonanceCandidateKind::TernaryHadamardG128 => {
                        let op = TernaryPackedMatrix::quantize(&chunk, 128, had)?;
                        eval_op(&op, &probes, &h_probes, &chunk_refs, &chunk_h_refs)
                    }
                    ResonanceCandidateKind::TernaryHadamardG64 => {
                        let op = TernaryPackedMatrix::quantize(&chunk, 64, had)?;
                        eval_op(&op, &probes, &h_probes, &chunk_refs, &chunk_h_refs)
                    }
                    ResonanceCandidateKind::Int2HadamardG256 => {
                        let op = Int2AsymGroupMatrix::quantize(&chunk, 256, had)?;
                        eval_op(&op, &probes, &h_probes, &chunk_refs, &chunk_h_refs)
                    }
                    ResonanceCandidateKind::Int2HadamardG128 => {
                        let op = Int2AsymGroupMatrix::quantize(&chunk, 128, had)?;
                        eval_op(&op, &probes, &h_probes, &chunk_refs, &chunk_h_refs)
                    }
                    ResonanceCandidateKind::Int2HadamardG64 => {
                        let op = Int2AsymGroupMatrix::quantize(&chunk, 64, had)?;
                        eval_op(&op, &probes, &h_probes, &chunk_refs, &chunk_h_refs)
                    }
                    ResonanceCandidateKind::Int3HadamardG128 => {
                        let op = Int3AsymGroupMatrix::quantize(&chunk, 128, had)?;
                        eval_op(&op, &probes, &h_probes, &chunk_refs, &chunk_h_refs)
                    }
                    ResonanceCandidateKind::Int3HadamardG64 => {
                        let op = Int3AsymGroupMatrix::quantize(&chunk, 64, had)?;
                        eval_op(&op, &probes, &h_probes, &chunk_refs, &chunk_h_refs)
                    }
                    ResonanceCandidateKind::Int4SymG32 => {
                        let op = Int4SymGroupMatrix::quantize(&chunk, 32)?;
                        eval_op(&op, &probes, &h_probes, &chunk_refs, &chunk_h_refs)
                    }
                    ResonanceCandidateKind::Int8SymG64 => {
                        let op = Int8SymMatrix::quantize(&chunk, 64)?;
                        eval_op(&op, &probes, &h_probes, &chunk_refs, &chunk_h_refs)
                    }
                    ResonanceCandidateKind::VqD8Hadamard
                    | ResonanceCandidateKind::TernaryEchoR8
                    | ResonanceCandidateKind::Int2EchoR8 => unreachable!(),
                }
            })
            .collect();

        for (acc, (hdr, body, p_err, h_err)) in accums.iter_mut().zip(chunk_evals?) {
            if first_chunk {
                acc.header_bytes = hdr;
            }
            acc.body_bytes += body;
            for (dst, src) in acc.err_sq.iter_mut().zip(p_err) {
                *dst += src;
            }
            for (dst, src) in acc.h_err_sq.iter_mut().zip(h_err) {
                *dst += src;
            }
        }
        first_chunk = false;
        r_start += count;
    }

    let spectral_norm = frob_sq.sqrt() / (rows.min(cols) as f64).sqrt().max(1.0);
    let mut candidates = Vec::with_capacity(accums.len() + usize::from(include_vq));

    if include_vq && cols >= 8 {
        let cb_k = if rows > 8192 || cols > 8192 { 64 } else { 256 };
        let vq = VectorQuantMatrix::fit_chunked(
            rows,
            cols,
            8,
            cb_k,
            1,
            64,
            had,
            seed + tensor_index as u64,
            step,
            &mut read_chunk,
        )?;
        let sb = vq.storage_breakdown();
        let total_bytes = sb.total_bytes();
        let effective_bpp = sb.effective_bits_per_param(param_count);
        let mv_err = fast_probe_matvec_error(&ref_outputs, &probes, &vq)?;
        let hessian_rel_error = if !h_probes.is_empty() {
            Some(fast_probe_matvec_error(&h_ref_outputs, &h_probes, &vq)?)
        } else {
            None
        };
        candidates.push(ResonanceCandidateEval {
            kind: ResonanceCandidateKind::VqD8Hadamard,
            total_bytes,
            effective_bpp,
            rel_frob_error: mv_err,
            matvec_rel_error: mv_err,
            hessian_rel_error,
        });
    }

    for acc in accums {
        let total_bytes = acc.header_bytes + acc.body_bytes;
        let effective_bpp = (total_bytes as f64 * 8.0) / param_count.max(1) as f64;
        let mut sum_rel = 0.0_f64;
        for (&esq, &rsq) in acc.err_sq.iter().zip(&ref_sq) {
            let e_norm = esq.sqrt();
            let r_norm = rsq.sqrt();
            sum_rel += if r_norm > 1e-15 {
                e_norm / r_norm
            } else {
                e_norm
            };
        }
        let mv_err = sum_rel / probes.len().max(1) as f64;
        let hessian_rel_error = if !h_probes.is_empty() {
            let mut h_sum = 0.0_f64;
            for (&esq, &rsq) in acc.h_err_sq.iter().zip(&h_ref_sq) {
                let e_norm = esq.sqrt();
                let r_norm = rsq.sqrt();
                h_sum += if r_norm > 1e-15 {
                    e_norm / r_norm
                } else {
                    e_norm
                };
            }
            Some(h_sum / h_probes.len().max(1) as f64)
        } else {
            None
        };
        candidates.push(ResonanceCandidateEval {
            kind: acc.kind,
            total_bytes,
            effective_bpp,
            rel_frob_error: mv_err,
            matvec_rel_error: mv_err,
            hessian_rel_error,
        });
    }

    candidates.sort_by(|a, b| {
        a.total_bytes
            .cmp(&b.total_bytes)
            .then(a.matvec_rel_error.total_cmp(&b.matvec_rel_error))
    });

    Ok(ResonanceTensorProfile {
        tensor_name: tensor_name.to_owned(),
        tensor_index,
        param_count,
        spectral_norm,
        behavioral_weight: behavioral_weight.max(0.1),
        candidates,
    })
}

fn qml_model_align_helper(cols: usize, group_size: usize, nibble_even_elems: bool) -> usize {
    let mut a = cols.max(1);
    let mut b = group_size.max(1);
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    let mut align = group_size.max(1) / a.max(1);
    if nibble_even_elems && !(align * cols).is_multiple_of(2) {
        align *= 2;
    }
    align.max(1)
}

/// Solve global behavior-aware `MAP-B` sub-3-bit allocation across all profiled tensors
/// while accounting for `fixed_overhead_bytes` (1D norms, QMF JSON manifest, CRC-32, headers)
/// so the **complete serialized artifact** targets `<= profile.target_bpp()`.
pub fn allocate_resonance_map_b(
    profiles: &[ResonanceTensorProfile],
    profile: ResonanceProfile,
    fixed_overhead_bytes: usize,
    total_model_parameters: usize,
) -> Result<ResonanceAllocationPlan, MatrixError> {
    if profiles.is_empty() {
        return Err(MatrixError::Empty);
    }
    let total_params = total_model_parameters.max(profiles.iter().map(|p| p.param_count).sum());
    let target_bpp = profile.target_bpp();
    let target_budget_bytes = ((total_params as f64) * target_bpp / 8.0).floor() as usize;
    let tensor_budget = target_budget_bytes.saturating_sub(fixed_overhead_bytes);

    let mut chosen: Vec<usize> = vec![0; profiles.len()];
    let mut current_bytes: usize = profiles.iter().map(|p| p.candidates[0].total_bytes).sum();

    // PROJECT TITAN V2 (+ PROJECT CHIMERA Liquid hybrid protection):
    // Legacy non-Liquid QMR-300..QMR-150 profiles keep exact historical behavior unmodified.
    let is_liquid_hybrid = profiles
        .iter()
        .any(|p| p.tensor_name.contains("conv.in_proj"));
    let is_moe_model = profiles.iter().any(|p| p.tensor_name.contains(".experts."));
    let is_ple_model = profiles
        .iter()
        .any(|p| p.tensor_name.contains("per_layer_"));
    let mut eff_weights: Vec<f64> = profiles.iter().map(|p| p.behavioral_weight).collect();
    if profile.is_v2() || is_liquid_hybrid || is_moe_model || is_ple_model {
        fn extract_layer_idx(name: &str) -> Option<usize> {
            for pat in ["layers.", "layer."] {
                if let Some(rest) = name.split(pat).nth(1)
                    && let Some(num) = rest.split('.').next()
                    && let Ok(v) = num.parse::<usize>()
                {
                    return Some(v);
                }
            }
            None
        }
        let max_layer = profiles
            .iter()
            .filter_map(|p| extract_layer_idx(&p.tensor_name))
            .max()
            .map_or(1, |m| m + 1);

        let mut floor_reqs: Vec<(u8, usize, usize)> = Vec::new();
        for (i, prof) in profiles.iter().enumerate() {
            let lower = prof.tensor_name.to_ascii_lowercase();
            let layer_idx = extract_layer_idx(&lower);
            let is_embed = lower.contains("embed");
            let is_head = lower.contains("lm_head");
            let is_kv = lower.contains("k_proj") || lower.contains("v_proj");
            let is_qo = lower.contains("q_proj")
                || lower.contains("o_proj")
                || lower.contains("self_attn.out_proj");
            let is_conv_proj = lower.contains("conv.in_proj") || lower.contains("conv.out_proj");
            let is_down = lower.contains("down_proj") || lower.ends_with(".w2.weight");
            let is_expert = lower.contains(".experts.");
            let is_vision =
                lower.contains("vision_tower.") || lower.contains("multi_modal_projector.");
            let is_ple_gate = lower.contains("per_layer_input_gate");
            let is_ple_proj = lower.contains("per_layer_projection")
                || lower.contains("per_layer_model_projection");
            let is_first = layer_idx == Some(0);
            let is_last = max_layer > 1 && layer_idx.is_some_and(|l| l + 1 >= max_layer);
            let is_second_last = max_layer > 2 && layer_idx.is_some_and(|l| l + 2 >= max_layer);

            let mut role_boost = if is_vision {
                3.6
            } else if is_head {
                3.5
            } else if is_ple_proj {
                2.6
            } else if is_ple_gate {
                2.4
            } else if is_liquid_hybrid && is_kv {
                3.0
            } else if is_kv || is_conv_proj {
                2.8
            } else if is_liquid_hybrid && is_qo {
                2.5
            } else if is_embed || is_first || is_last {
                2.4
            } else if is_qo || is_second_last {
                2.0
            } else if is_down {
                1.6
            } else {
                1.0
            };
            // On sparse MoE models, non-expert tensors execute on every single token (100% activation),
            // whereas individual routed experts activate sparsely (e.g. top-4 of 32 or 64).
            if is_moe_model && !is_expert {
                role_boost *= 2.5;
            }
            eff_weights[i] *= role_boost;

            let floor_spec: Option<(u8, ResonanceCandidateKind)> = if is_vision {
                Some((
                    11,
                    if profile.target_bpp() >= 2.75 {
                        ResonanceCandidateKind::Int4SymG32
                    } else {
                        ResonanceCandidateKind::Int3HadamardG128
                    },
                ))
            } else if is_ple_gate || is_ple_proj {
                Some((
                    9,
                    if profile.target_bpp() >= 2.00 {
                        ResonanceCandidateKind::Int3HadamardG128
                    } else {
                        ResonanceCandidateKind::Int2HadamardG128
                    },
                ))
            } else {
                match profile {
                    ResonanceProfile::Qmr300 if is_liquid_hybrid => {
                        if is_embed || is_head || is_kv || is_qo {
                            Some((10, ResonanceCandidateKind::Int3HadamardG128))
                        } else if is_conv_proj || is_first || is_last {
                            Some((9, ResonanceCandidateKind::Int3HadamardG128))
                        } else {
                            Some((4, ResonanceCandidateKind::Int2HadamardG128))
                        }
                    }
                    ResonanceProfile::Qmr275 if is_liquid_hybrid => {
                        if is_embed || is_head || is_kv {
                            Some((10, ResonanceCandidateKind::Int3HadamardG128))
                        } else if is_qo || is_conv_proj || is_first || is_last {
                            Some((9, ResonanceCandidateKind::Int2HadamardG128))
                        } else {
                            Some((4, ResonanceCandidateKind::TernaryHadamardG128))
                        }
                    }
                    ResonanceProfile::Qmr250 if is_liquid_hybrid => {
                        if is_embed || is_head || is_kv {
                            Some((10, ResonanceCandidateKind::Int3HadamardG128))
                        } else if is_qo || is_conv_proj || is_first || is_last {
                            Some((8, ResonanceCandidateKind::Int2HadamardG128))
                        } else {
                            Some((4, ResonanceCandidateKind::TernaryHadamardG128))
                        }
                    }
                    ResonanceProfile::Qmr225 if is_liquid_hybrid => {
                        if is_embed || is_head || is_kv || is_conv_proj {
                            Some((9, ResonanceCandidateKind::Int2HadamardG128))
                        } else if is_qo || is_first || is_last {
                            Some((7, ResonanceCandidateKind::Int2HadamardG256))
                        } else {
                            Some((4, ResonanceCandidateKind::TernaryHadamardG128))
                        }
                    }
                    ResonanceProfile::Qmr200V2 => {
                        if is_embed || is_head {
                            Some((10, ResonanceCandidateKind::Int3HadamardG128))
                        } else if is_kv || is_conv_proj || is_first || is_last {
                            Some((9, ResonanceCandidateKind::Int2HadamardG128))
                        } else if is_qo {
                            Some((8, ResonanceCandidateKind::Int2HadamardG128))
                        } else {
                            Some((4, ResonanceCandidateKind::TernaryHadamardG128))
                        }
                    }
                    ResonanceProfile::Qmr190 => {
                        if is_embed || is_head {
                            Some((10, ResonanceCandidateKind::Int2HadamardG128))
                        } else if is_kv || is_conv_proj || is_first || is_last {
                            Some((9, ResonanceCandidateKind::Int2HadamardG128))
                        } else if is_qo {
                            Some((7, ResonanceCandidateKind::Int2HadamardG256))
                        } else {
                            Some((4, ResonanceCandidateKind::TernaryHadamardG128))
                        }
                    }
                    ResonanceProfile::Qmr180 => {
                        if is_embed || is_head {
                            Some((10, ResonanceCandidateKind::Int2HadamardG128))
                        } else if is_kv || is_conv_proj || is_first || is_last {
                            Some((9, ResonanceCandidateKind::Int2HadamardG256))
                        } else if is_qo {
                            Some((6, ResonanceCandidateKind::TernaryHadamardG64))
                        } else {
                            Some((4, ResonanceCandidateKind::TernaryHadamardG128))
                        }
                    }
                    ResonanceProfile::Qmr175V2 => {
                        if is_kv || is_conv_proj || is_head {
                            Some((10, ResonanceCandidateKind::Int2HadamardG128))
                        } else if is_embed || is_first || is_last || is_qo {
                            Some((6, ResonanceCandidateKind::TernaryHadamardG128))
                        } else {
                            Some((3, ResonanceCandidateKind::TernaryHadamardG128))
                        }
                    }
                    ResonanceProfile::Qmr165 | ResonanceProfile::Qmr150V2 => {
                        if is_kv || is_head {
                            Some((10, ResonanceCandidateKind::TernaryHadamardG64))
                        } else if is_first || is_last || is_embed || is_qo {
                            Some((7, ResonanceCandidateKind::TernaryHadamardG128))
                        } else if is_down {
                            Some((5, ResonanceCandidateKind::TernaryHadamardG128))
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            };

            if let Some((prio, min_kind)) = floor_spec
                && let Some(cand_idx) = prof
                    .candidates
                    .iter()
                    .position(|c| c.kind.quality_tier() >= min_kind.quality_tier())
            {
                floor_reqs.push((prio, i, cand_idx));
            }
        }

        // Apply highest-priority floors first, respecting budget strictly (smallest first within same tier).
        floor_reqs.sort_by(|a, b| {
            b.0.cmp(&a.0).then_with(|| {
                let da = profiles[a.1].candidates[a.2]
                    .total_bytes
                    .saturating_sub(profiles[a.1].candidates[chosen[a.1]].total_bytes);
                let db = profiles[b.1].candidates[b.2]
                    .total_bytes
                    .saturating_sub(profiles[b.1].candidates[chosen[b.1]].total_bytes);
                da.cmp(&db)
            })
        });
        for (_prio, idx, target_c) in floor_reqs {
            if target_c <= chosen[idx] {
                continue;
            }
            let old_b = profiles[idx].candidates[chosen[idx]].total_bytes;
            let new_b = profiles[idx].candidates[target_c].total_bytes;
            let delta = new_b.saturating_sub(old_b);
            if current_bytes.saturating_add(delta) <= tensor_budget {
                current_bytes = current_bytes.saturating_sub(old_b).saturating_add(new_b);
                chosen[idx] = target_c;
            }
        }
    }

    // Greedy marginal behavioral-distortion-reduction per byte
    loop {
        let mut best: Option<(usize, usize, f64)> = None;
        for (i, prof) in profiles.iter().enumerate() {
            let cur = &prof.candidates[chosen[i]];
            for (cand_idx, cand) in prof.candidates.iter().enumerate().skip(chosen[i] + 1) {
                let delta_bytes = cand.total_bytes.saturating_sub(cur.total_bytes);
                if current_bytes.saturating_add(delta_bytes) > tensor_budget {
                    continue;
                }
                // Variance-additive squared-error objective (`cur^2 - cand^2`): when a block-Hessian
                // quadratic distortion is available (`hessian_rel_error`), weight each bit upgrade
                // directly by its calibrated output distortion reduction `||(W - Ŵ) X||_F²`.
                let cur_err = cur.hessian_rel_error.unwrap_or(cur.matvec_rel_error);
                let cand_err = cand.hessian_rel_error.unwrap_or(cand.matvec_rel_error);
                let err_gain = cur_err * cur_err - cand_err * cand_err;
                if err_gain <= 1e-12 {
                    continue;
                }
                let score = if delta_bytes == 0 {
                    f64::INFINITY
                } else {
                    (eff_weights[i] * (prof.param_count as f64) * err_gain) / (delta_bytes as f64)
                };
                if best.is_none_or(|(_, _, bs)| score > bs) {
                    best = Some((i, cand_idx, score));
                }
            }
        }
        let Some((idx, next_c, _)) = best else {
            break;
        };
        let old_b = profiles[idx].candidates[chosen[idx]].total_bytes;
        let new_b = profiles[idx].candidates[next_c].total_bytes;
        current_bytes = current_bytes.saturating_sub(old_b).saturating_add(new_b);
        chosen[idx] = next_c;
    }

    let allocations: Vec<ResonanceTensorAllocation> = profiles
        .iter()
        .enumerate()
        .map(|(i, p)| ResonanceTensorAllocation {
            tensor_name: p.tensor_name.clone(),
            param_count: p.param_count,
            behavioral_weight: p.behavioral_weight,
            selected: p.candidates[chosen[i]].clone(),
        })
        .collect();

    let projected_complete_bytes = current_bytes.saturating_add(fixed_overhead_bytes);
    let projected_complete_bpp = (projected_complete_bytes as f64 * 8.0) / (total_params as f64);

    Ok(ResonanceAllocationPlan {
        profile,
        target_complete_bpp: target_bpp,
        total_parameters: total_params,
        fixed_overhead_bytes,
        target_budget_bytes,
        allocated_tensor_bytes: current_bytes,
        projected_complete_bytes,
        projected_complete_bpp,
        budget_satisfied: projected_complete_bytes <= target_budget_bytes,
        allocations,
    })
}

/// Consumer hardware VRAM / RAM target calculator (Section 7 of Project Resonance).
/// Computes **actual total runtime memory** (persistent weights + KV cache + compute scratch + overhead)
/// for models from `135M` through `32B` across `4 GB`–`16 GB` VRAM targets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConsumerHardwareFit {
    pub model_params_billions: f64,
    pub profile: ResonanceProfile,
    pub context_length: usize,
    pub kv_cache_int8: bool,
    pub weight_vram_gib: f64,
    pub kv_cache_vram_gib: f64,
    pub runtime_overhead_gib: f64,
    pub total_vram_gib: f64,
    pub fits_4gb_vram: bool,
    pub fits_6gb_vram: bool,
    pub fits_8gb_vram: bool,
    pub fits_12gb_vram: bool,
    pub fits_16gb_vram: bool,
}

pub fn estimate_consumer_hardware_fit(
    model_params_billions: f64,
    profile: ResonanceProfile,
    num_layers: usize,
    num_kv_heads: usize,
    head_dim: usize,
    context_length: usize,
    kv_cache_int8: bool,
) -> ConsumerHardwareFit {
    let bytes_per_gib = 1_073_741_824.0_f64;
    let weight_bytes = model_params_billions * 1e9 * profile.target_bpp() / 8.0;
    let weight_vram_gib = weight_bytes / bytes_per_gib;
    // K + V tensors: 2 * layers * context * kv_heads * head_dim * bytes_per_elem
    let kv_elem_bytes = if kv_cache_int8 { 1.125 } else { 2.0 };
    let kv_bytes = 2.0
        * (num_layers as f64)
        * (context_length as f64)
        * (num_kv_heads as f64)
        * (head_dim as f64)
        * kv_elem_bytes;
    let kv_cache_vram_gib = kv_bytes / bytes_per_gib;
    // Conservative runtime overhead (scratch buffers + activation workspace + driver reserves)
    let runtime_overhead_gib = 0.55;
    let total_vram_gib = weight_vram_gib + kv_cache_vram_gib + runtime_overhead_gib;
    ConsumerHardwareFit {
        model_params_billions,
        profile,
        context_length,
        kv_cache_int8,
        weight_vram_gib,
        kv_cache_vram_gib,
        runtime_overhead_gib,
        total_vram_gib,
        fits_4gb_vram: total_vram_gib <= 3.6,
        fits_6gb_vram: total_vram_gib <= 5.5,
        fits_8gb_vram: total_vram_gib <= 7.5,
        fits_12gb_vram: total_vram_gib <= 11.4,
        fits_16gb_vram: total_vram_gib <= 15.2,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn heavy_tailed_test_matrix(rows: usize, cols: usize, seed: u64) -> DenseMatrix {
        let mut rng = DeterministicRng::new(seed);
        let mut data = vec![0.0_f64; rows * cols];
        // Rank-6 structured base + small Gaussian + sparse 1% heavy outliers
        let u: Vec<f64> = (0..rows * 6).map(|_| rng.next_normal() * 0.4).collect();
        let v: Vec<f64> = (0..6 * cols).map(|_| rng.next_normal() * 0.4).collect();
        for r in 0..rows {
            for c in 0..cols {
                let mut acc = rng.next_normal() * 0.12;
                for k in 0..6 {
                    acc += u[r * 6 + k] * v[k * cols + c];
                }
                if (r * 31 + c * 17) % 97 == 0 {
                    acc += if (r + c) % 2 == 0 { 4.2 } else { -4.2 };
                }
                data[r * cols + c] = acc;
            }
        }
        DenseMatrix::from_flat(rows, cols, data).expect("valid matrix")
    }

    #[test]
    fn hadamard_rotation_is_exact_orthogonal_involution() {
        let mut rng = DeterministicRng::new(42);
        let orig: Vec<f64> = (0..150).map(|_| rng.next_normal()).collect();
        let other: Vec<f64> = (0..150).map(|_| rng.next_normal()).collect();
        let dot_before: f64 = orig.iter().zip(&other).map(|(a, b)| a * b).sum();

        let mut r1 = orig.clone();
        let mut r2 = other.clone();
        apply_hadamard_forward(&mut r1, 64, 12345);
        apply_hadamard_forward(&mut r2, 64, 12345);
        let dot_after: f64 = r1.iter().zip(&r2).map(|(a, b)| a * b).sum();
        assert!((dot_before - dot_after).abs() < 1e-10);

        apply_hadamard_inverse(&mut r1, 64, 12345);
        for (a, b) in orig.iter().zip(&r1) {
            assert!((a - b).abs() < 1e-11);
        }
    }

    #[test]
    fn int3_int2_ternary_vq_and_echo_match_reconstructed_matvec_and_improve_with_hadamard() {
        let mat = heavy_tailed_test_matrix(64, 128, 777);
        let probes = deterministic_probe_vectors(128, 4, 999);
        let had = HadamardSpec::new(64, 0xBEEF);

        let q2_plain = Int2AsymGroupMatrix::quantize(&mat, 64, HadamardSpec::NONE).unwrap();
        let q2_had = Int2AsymGroupMatrix::quantize(&mat, 64, had).unwrap();
        let q3_had = Int3AsymGroupMatrix::quantize(&mat, 64, had).unwrap();
        let tern_had = TernaryPackedMatrix::quantize(&mat, 128, had).unwrap();
        let vq_d8 = VectorQuantMatrix::fit(&mat, 8, 64, 1, 64, had, 55).unwrap();
        let echo_q2 =
            EchoCorrectedMatrix::fit(&mat, EchoBaseOperator::Int2Asym(q2_had.clone()), 6, 0.0, 88)
                .unwrap();

        let ev_q2_plain = evaluate_operator(&mat, &q2_plain, &probes, 0).unwrap();
        let ev_q2_had = evaluate_operator(&mat, &q2_had, &probes, 0).unwrap();
        let ev_q3_had = evaluate_operator(&mat, &q3_had, &probes, 0).unwrap();
        let ev_tern = evaluate_operator(&mat, &tern_had, &probes, 0).unwrap();
        let ev_vq = evaluate_operator(&mat, &vq_d8, &probes, 0).unwrap();
        let ev_echo = evaluate_operator(&mat, &echo_q2, &probes, 0).unwrap();

        // 1. Hadamard incoherence must strictly beat plain 2-bit on heavy-tailed outlier matrices!
        assert!(
            ev_q2_had.relative_frobenius_error < ev_q2_plain.relative_frobenius_error,
            "Hadamard 2-bit ({}) should beat plain 2-bit ({})",
            ev_q2_had.relative_frobenius_error,
            ev_q2_plain.relative_frobenius_error
        );
        // 2. Project Echo low-rank recovery must strictly reduce error over base 2-bit!
        assert!(
            ev_echo.relative_frobenius_error < ev_q2_had.relative_frobenius_error,
            "Echo 2-bit ({}) should beat base 2-bit ({})",
            ev_echo.relative_frobenius_error,
            ev_q2_had.relative_frobenius_error
        );
        // 3. Verify bit-rate hierarchy & exact matvec-vs-dense agreement across every operator
        assert!(ev_tern.effective_bpp < 1.9);
        assert!(ev_q2_had.effective_bpp < 2.6);
        assert!(ev_q3_had.effective_bpp < 3.6);
        assert!(ev_vq.effective_bpp < 2.5);

        for op in [
            &q2_had as &dyn LinearOperator,
            &q3_had,
            &tern_had,
            &vq_d8,
            &echo_q2,
        ] {
            let dense = op.reconstruct_dense().unwrap();
            let y_direct = op.matvec(&probes[0]).unwrap();
            let y_dense = dense.matvec(&probes[0]).unwrap();
            let max_diff = y_direct
                .iter()
                .zip(&y_dense)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_diff < 1e-8,
                "{} direct matvec diverged from dense by {max_diff}",
                op.method_name()
            );
        }
    }

    #[test]
    fn resonance_map_b_hits_sub_3bit_budgets_and_estimates_32b_vram_fit() {
        let m1 = heavy_tailed_test_matrix(64, 128, 1);
        let m2 = heavy_tailed_test_matrix(64, 128, 2);
        let p1 =
            profile_tensor_for_resonance("layer.0.v_proj", 0, &m1, 2.5, true, true, 11).unwrap();
        let p2 = profile_tensor_for_resonance("layer.1.mlp", 1, &m2, 1.0, true, true, 11).unwrap();
        let plan = allocate_resonance_map_b(&[p1, p2], ResonanceProfile::Qmr250, 256, 64 * 128 * 2)
            .unwrap();
        assert!(plan.budget_satisfied);
        assert!(plan.projected_complete_bpp <= 2.50);

        // Verify honest total VRAM accounting for 27B & 32B GQA models on 8 GB consumer GPU:
        let fit_27b_175 =
            estimate_consumer_hardware_fit(27.0, ResonanceProfile::Qmr175, 46, 8, 128, 4096, true);
        assert!(
            fit_27b_175.fits_8gb_vram,
            "27B QMR-175 total VRAM = {:.2} GiB",
            fit_27b_175.total_vram_gib
        );
        let fit_32b_150 =
            estimate_consumer_hardware_fit(32.0, ResonanceProfile::Qmr150, 64, 8, 128, 4096, true);
        assert!(
            fit_32b_150.fits_8gb_vram,
            "32B QMR-150 total VRAM = {:.2} GiB",
            fit_32b_150.total_vram_gib
        );
    }

    #[test]
    fn qmr200_v2_protects_attention_over_middle_mlp_within_2bpp_budget() {
        let m_kv = heavy_tailed_test_matrix(64, 256, 10);
        let m_attn = heavy_tailed_test_matrix(128, 256, 11);
        let m_gate = heavy_tailed_test_matrix(256, 256, 12);
        let m_head = heavy_tailed_test_matrix(128, 256, 13);

        let profiles = vec![
            profile_tensor_for_resonance(
                "model.layers.0.self_attn.k_proj.weight",
                0,
                &m_kv,
                2.5,
                false,
                true,
                7,
            )
            .unwrap(),
            profile_tensor_for_resonance(
                "model.layers.1.self_attn.q_proj.weight",
                1,
                &m_attn,
                1.0,
                false,
                true,
                7,
            )
            .unwrap(),
            profile_tensor_for_resonance(
                "model.layers.1.mlp.gate_proj.weight",
                2,
                &m_gate,
                1.0,
                false,
                true,
                7,
            )
            .unwrap(),
            profile_tensor_for_resonance(
                "model.layers.1.mlp.up_proj.weight",
                3,
                &m_gate,
                1.0,
                false,
                true,
                7,
            )
            .unwrap(),
            profile_tensor_for_resonance("lm_head.weight", 4, &m_head, 2.5, false, true, 7)
                .unwrap(),
        ];
        let total_params: usize = profiles.iter().map(|p| p.param_count).sum();
        let plan =
            allocate_resonance_map_b(&profiles, ResonanceProfile::Qmr200V2, 512, total_params)
                .unwrap();
        assert!(plan.budget_satisfied);
        assert!(
            plan.projected_complete_bpp <= 2.00 + 1e-6,
            "Qmr200V2 exceeded 2.00 bpp: {:.4}",
            plan.projected_complete_bpp
        );
        let k_alloc = &plan.allocations[0].selected.kind;
        let q_alloc = &plan.allocations[1].selected.kind;
        assert!(
            k_alloc.quality_tier() >= ResonanceCandidateKind::Int2HadamardG256.quality_tier(),
            "layer 0 k_proj dropped below INT2_G256: {k_alloc:?}"
        );
        assert!(
            q_alloc.quality_tier() >= ResonanceCandidateKind::TernaryHadamardG128.quality_tier(),
            "q_proj dropped unreasonably: {q_alloc:?}"
        );
    }

    // ---- Bit-identity regression tests for the hoisted-group-sum INT3/INT2 kernels ----
    //
    // Verbatim copies of the pre-optimization per-row kernels (per-row `xsum`, per-code 24-bit
    // reload for INT3). The optimized kernels must match them bit-for-bit.

    fn reference_int3_matvec(m: &Int3AsymGroupMatrix, vector: &[f64]) -> Vec<f64> {
        let x = rotate_input_if_enabled(vector, m.hadamard);
        let gpr = m.cols.div_ceil(m.group_size);
        let prb = m.cols.div_ceil(8) * 3;
        (0..m.rows)
            .map(|r| {
                let p_row = &m.packed[r * prb..(r + 1) * prb];
                let mut sum = 0.0_f64;
                for g in 0..gpr {
                    let scale = f64::from(f16_to_f32(m.scales_f16[r * gpr + g]));
                    let min_q = f64::from(f16_to_f32(m.mins_f16[r * gpr + g]));
                    let start = g * m.group_size;
                    let end = (start + m.group_size).min(m.cols);
                    let mut qx = 0.0_f64;
                    let mut xsum = 0.0_f64;
                    for (c, &xv) in x.iter().enumerate().take(end).skip(start) {
                        qx += f64::from(Int3AsymGroupMatrix::unpack_code(p_row, c)) * xv;
                        xsum += xv;
                    }
                    sum += scale * qx + min_q * xsum;
                }
                sum
            })
            .collect()
    }

    fn reference_int2_matvec(m: &Int2AsymGroupMatrix, vector: &[f64]) -> Vec<f64> {
        let x = rotate_input_if_enabled(vector, m.hadamard);
        let gpr = m.cols.div_ceil(m.group_size);
        let prb = m.cols.div_ceil(4);
        (0..m.rows)
            .map(|r| {
                let p_row = &m.packed[r * prb..(r + 1) * prb];
                let mut sum = 0.0_f64;
                for g in 0..gpr {
                    let scale = f64::from(f16_to_f32(m.scales_f16[r * gpr + g]));
                    let min_q = f64::from(f16_to_f32(m.mins_f16[r * gpr + g]));
                    let start = g * m.group_size;
                    let end = (start + m.group_size).min(m.cols);
                    let mut qx = 0.0_f64;
                    let mut xsum = 0.0_f64;
                    for (c, &xv) in x.iter().enumerate().take(end).skip(start) {
                        let q = (p_row[c >> 2] >> ((c & 3) * 2)) & 0x03;
                        qx += f64::from(q) * xv;
                        xsum += xv;
                    }
                    sum += scale * qx + min_q * xsum;
                }
                sum
            })
            .collect()
    }

    #[test]
    fn int3_int2_matvec_kernels_are_bit_identical_to_per_row_reference() {
        // (rows, cols, group_size, hadamard_block): aligned/unaligned groups (incl. group sizes
        // that are not multiples of 8), ragged tails, serial and rayon row paths.
        let shapes = [
            (8, 64, 64, 0),
            (7, 45, 12, 0),
            (70, 130, 64, 64),
            (66, 256, 128, 128),
            (5, 37, 100, 0),
            (96, 200, 20, 32),
        ];
        for (i, &(rows, cols, g, hb)) in shapes.iter().enumerate() {
            let mat = heavy_tailed_test_matrix(rows, cols, 4_000 + i as u64);
            let had = HadamardSpec::new(hb, 17 + i as u64);
            let mut rng = DeterministicRng::new(5_000 + i as u64);
            let x: Vec<f64> = (0..cols).map(|_| rng.next_normal()).collect();

            let q3 = Int3AsymGroupMatrix::quantize(&mat, g, had).unwrap();
            let (got, want) = (q3.matvec(&x).unwrap(), reference_int3_matvec(&q3, &x));
            assert_eq!(got.len(), want.len());
            for (r, (a, b)) in got.iter().zip(&want).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "int3 shape {i} row {r}: {a} vs {b}"
                );
            }

            let q2 = Int2AsymGroupMatrix::quantize(&mat, g, had).unwrap();
            let (got, want) = (q2.matvec(&x).unwrap(), reference_int2_matvec(&q2, &x));
            assert_eq!(got.len(), want.len());
            for (r, (a, b)) in got.iter().zip(&want).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "int2 shape {i} row {r}: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn gemma4_ple_role_weights_and_floors_protect_per_layer_projections() {
        let priors = BehaviorImportanceMap::default_priors();
        let ple_gate_w = priors.weight_for_tensor(
            "model.language_model.layers.2.per_layer_input_gate.weight",
            Some(2),
            16,
        );
        let ple_proj_w = priors.weight_for_tensor(
            "model.language_model.layers.2.per_layer_projection.weight",
            Some(2),
            16,
        );
        let mlp_up_w = priors.weight_for_tensor(
            "model.language_model.layers.2.mlp.up_proj.weight",
            Some(2),
            16,
        );
        assert!(ple_gate_w > mlp_up_w * 2.0);
        assert!(ple_proj_w > mlp_up_w * 2.0);

        let mat_ple = heavy_tailed_test_matrix(64, 128, 71);
        let mut profs = vec![
            profile_tensor_for_resonance(
                "model.language_model.layers.2.per_layer_projection.weight",
                0,
                &mat_ple,
                1.0,
                false,
                false,
                11,
            )
            .unwrap(),
        ];
        for k in 0..4 {
            let mat_up = heavy_tailed_test_matrix(128, 128, 72 + k as u64);
            profs.push(
                profile_tensor_for_resonance(
                    &format!("model.language_model.layers.{k}.mlp.up_proj.weight"),
                    k + 1,
                    &mat_up,
                    1.0,
                    false,
                    false,
                    12 + k as u64,
                )
                .unwrap(),
            );
        }
        let total_params: usize = profs.iter().map(|p| p.param_count).sum();
        let plan =
            allocate_resonance_map_b(&profs, ResonanceProfile::Qmr225, 0, total_params).unwrap();
        let ple_sel = &plan.allocations[0].selected;
        assert!(
            ple_sel.kind.quality_tier() >= ResonanceCandidateKind::Int3HadamardG128.quality_tier(),
            "PLE projection must receive >= INT3 floor under QMR-225, got {:?}",
            ple_sel.kind
        );
    }

    #[test]
    fn hessian_weighted_map_b_ablation_reduces_calibrated_output_distortion() {
        use crate::gptq::{LayerCalibrationStats, activation_output_rel_error};

        // 4 identical-shape middle tensors whose input activations have sharply aligned vs
        // misaligned correlation structure so diagonal input_rms cannot distinguish them, whereas
        // block-Hessian quadratic distortion captures true `||(W - Ŵ) X||_F²` sensitivity.
        let mut rng = DeterministicRng::new(2026);
        let rows = 64usize;
        let cols = 64usize;
        let make_heavy_mat = |seed: u64| -> DenseMatrix {
            let mut m = heavy_tailed_test_matrix(rows, cols, seed);
            // Make weights uniform in Frobenius norm across tensors
            let fn_norm = m.frobenius_norm().max(1e-12);
            let scaled: Vec<f64> = m.as_slice().iter().map(|&v| (v / fn_norm) * 16.0).collect();
            m = DenseMatrix::from_flat(rows, cols, scaled).unwrap();
            m
        };
        let specs = [
            ("model.layers.1.mlp.up_proj.weight", true, 101u64),
            ("model.layers.2.mlp.up_proj.weight", false, 102u64),
            ("model.layers.3.mlp.up_proj.weight", true, 103u64),
            ("model.layers.4.mlp.up_proj.weight", false, 104u64),
        ];

        let mut mats = Vec::new();
        let mut cals = Vec::new();
        let mut samples_per_tensor = Vec::new();
        let mut base_profs = Vec::new();
        let mut hess_profs = Vec::new();

        for (idx, &(name, high_rank1, seed)) in specs.iter().enumerate() {
            let mat = make_heavy_mat(seed);
            // Every tensor has equal column variances (`input_rms ~ 1.0`),
            // but `high_rank1 == true` has strongly correlated activations `(x_0 ≈ x_1 ≈ ... ≈ x_63)`
            // alignment with weights -> huge `W x` output energy concentrated in the mean direction!
            let mut samps = Vec::with_capacity(64);
            for _ in 0..64 {
                let mut x = vec![0.0_f64; cols];
                let z0 = rng.next_normal();
                for (c, v) in x.iter_mut().enumerate() {
                    let noise = rng.next_normal();
                    *v = if high_rank1 || c % 2 == 0 {
                        0.95 * z0 + 0.312 * noise
                    } else {
                        -0.95 * z0 + 0.312 * noise
                    };
                }
                samps.push(x);
            }
            let cal = LayerCalibrationStats::from_samples(name, &samps, 64).unwrap();
            // Compare uncalibrated vs Hessian-calibrated profiles at identical byte budget
            let base_p = profile_tensor_for_resonance_calibrated(
                name, idx, &mat, 1.0, false, false, None, 77,
            )
            .unwrap();
            let hess_p = profile_tensor_for_resonance_calibrated(
                name,
                idx,
                &mat,
                1.0,
                false,
                false,
                Some(&cal),
                77,
            )
            .unwrap();
            assert!(
                hess_p
                    .candidates
                    .iter()
                    .all(|c| c.hessian_rel_error.is_some()),
                "calibrated profile must populate hessian_rel_error"
            );
            assert!(base_profs.len() == hess_profs.len(), "profile parity");
            mats.push(mat);
            cals.push(cal);
            samples_per_tensor.push(samps);
            base_profs.push(base_p);
            hess_profs.push(hess_p);
        }

        let total_params: usize = mats.iter().map(|m| m.rows() * m.cols()).sum();
        let base_plan =
            allocate_resonance_map_b(&base_profs, ResonanceProfile::Qmr225, 0, total_params)
                .unwrap();
        let hess_plan =
            allocate_resonance_map_b(&hess_profs, ResonanceProfile::Qmr225, 0, total_params)
                .unwrap();
        assert!(base_plan.budget_satisfied && hess_plan.budget_satisfied);

        let eval_plan_output_distortion = |plan: &ResonanceAllocationPlan| -> f64 {
            let mut sum_err_sq = 0.0_f64;
            let mut sum_ref_sq = 0.0_f64;
            for ((alloc, mat), samps) in plan.allocations.iter().zip(&mats).zip(&samples_per_tensor)
            {
                let had = HadamardSpec::new(64, 42);
                let rel = match alloc.selected.kind {
                    ResonanceCandidateKind::TernaryHadamardG128 => {
                        let op = TernaryPackedMatrix::quantize(mat, 128, had).unwrap();
                        activation_output_rel_error(mat, &op, samps).unwrap()
                    }
                    ResonanceCandidateKind::TernaryHadamardG64 => {
                        let op = TernaryPackedMatrix::quantize(mat, 64, had).unwrap();
                        activation_output_rel_error(mat, &op, samps).unwrap()
                    }
                    ResonanceCandidateKind::Int2HadamardG256 => {
                        let op = Int2AsymGroupMatrix::quantize(mat, 256, had).unwrap();
                        activation_output_rel_error(mat, &op, samps).unwrap()
                    }
                    ResonanceCandidateKind::Int2HadamardG128 => {
                        let op = Int2AsymGroupMatrix::quantize(mat, 128, had).unwrap();
                        activation_output_rel_error(mat, &op, samps).unwrap()
                    }
                    ResonanceCandidateKind::Int2HadamardG64 => {
                        let op = Int2AsymGroupMatrix::quantize(mat, 64, had).unwrap();
                        activation_output_rel_error(mat, &op, samps).unwrap()
                    }
                    ResonanceCandidateKind::Int3HadamardG128 => {
                        let op = Int3AsymGroupMatrix::quantize(mat, 128, had).unwrap();
                        activation_output_rel_error(mat, &op, samps).unwrap()
                    }
                    ResonanceCandidateKind::Int3HadamardG64 => {
                        let op = Int3AsymGroupMatrix::quantize(mat, 64, had).unwrap();
                        activation_output_rel_error(mat, &op, samps).unwrap()
                    }
                    ResonanceCandidateKind::Int4SymG32 => {
                        let op = Int4SymGroupMatrix::quantize(mat, 32).unwrap();
                        activation_output_rel_error(mat, &op, samps).unwrap()
                    }
                    ResonanceCandidateKind::Int8SymG64 => {
                        let op = Int8SymMatrix::quantize(mat, 64).unwrap();
                        activation_output_rel_error(mat, &op, samps).unwrap()
                    }
                    _ => 0.0,
                };
                let mut ref_e = 0.0_f64;
                for x in samps {
                    let y = mat.matvec(x).unwrap();
                    ref_e += y.iter().map(|v| v * v).sum::<f64>();
                }
                sum_ref_sq += ref_e;
                sum_err_sq += rel * rel * ref_e;
            }
            (sum_err_sq / sum_ref_sq.max(1e-30)).sqrt()
        };

        let base_dist = eval_plan_output_distortion(&base_plan);
        let hess_dist = eval_plan_output_distortion(&hess_plan);
        eprintln!(
            "CONVERGENCE MAP-B ablation: uncalibrated_rel={base_dist:.6}, hessian_rel={hess_dist:.6}"
        );
        assert!(
            hess_dist <= base_dist + 1e-12,
            "Hessian-weighted MAP-B should not worsen calibrated distortion: hess={hess_dist} vs base={base_dist}"
        );
    }

    #[test]
    fn chunked_quantizers_and_resonance_profile_match_whole_matrix_exactly() {
        // Use rows > 8192 or exact huge-table path comparison on a manageable shape (8200 x 128)
        // to exercise the exact spectral/hessian branch parity as Gemma 4 PLE [262144, 8960].
        let rows = 8200usize;
        let cols = 128usize;
        let mut rng = DeterministicRng::new(7331);
        let data: Vec<f64> = (0..rows * cols).map(|_| rng.next_normal() * 0.05).collect();
        let full = DenseMatrix::from_flat(rows, cols, data).unwrap();
        let mut cal_samples = Vec::with_capacity(8);
        for _ in 0..8 {
            cal_samples.push((0..cols).map(|_| rng.next_normal()).collect::<Vec<f64>>());
        }
        let cal = crate::gptq::LayerCalibrationStats::from_samples(
            "model.language_model.embed_tokens_per_layer.weight",
            &cal_samples,
            64,
        )
        .unwrap();
        let had = HadamardSpec::new(64, 999);
        let read_chunk = |s: usize, n: usize| -> Result<DenseMatrix, MatrixError> {
            Ok(
                DenseMatrix::from_flat(n, cols, full.as_slice()[s * cols..(s + n) * cols].to_vec())
                    .unwrap(),
            )
        };

        let q3_full = Int3AsymGroupMatrix::quantize(&full, 128, had).unwrap();
        let q3_chunked = quantize_from_row_chunks(
            rows,
            1024,
            read_chunk,
            |c| Int3AsymGroupMatrix::quantize(c, 128, had),
            |cs| Int3AsymGroupMatrix::from_row_chunks(rows, cols, 128, had, cs),
        )
        .unwrap();
        assert_eq!(q3_full, q3_chunked);

        let vq_full = VectorQuantMatrix::fit(&full, 8, 64, 1, 64, had, 1234).unwrap();
        let vq_chunked =
            VectorQuantMatrix::fit_chunked(rows, cols, 8, 64, 1, 64, had, 1234, 1024, read_chunk)
                .unwrap();
        assert_eq!(vq_full, vq_chunked);

        let prof_full = profile_tensor_for_resonance_calibrated(
            "model.language_model.embed_tokens_per_layer.weight",
            3,
            &full,
            2.4,
            true,
            false,
            Some(&cal),
            42,
        )
        .unwrap();
        let prof_chunked = profile_tensor_for_resonance_chunked(
            "model.language_model.embed_tokens_per_layer.weight",
            3,
            rows,
            cols,
            2.4,
            true,
            Some(&cal),
            42,
            1024,
            read_chunk,
        )
        .unwrap();
        assert_eq!(prof_full.candidates.len(), prof_chunked.candidates.len());
        for (a, b) in prof_full
            .candidates
            .iter()
            .zip(prof_chunked.candidates.iter())
        {
            assert_eq!(a.kind, b.kind);
            assert_eq!(a.total_bytes, b.total_bytes);
            assert!((a.matvec_rel_error - b.matvec_rel_error).abs() < 1e-12);
        }

        // Verify shared single-pass scan invokes read_chunk only ONCE per row chunk across all 9 linear quantizers.
        let calls = std::cell::Cell::new(0usize);
        let prof_single = profile_tensor_for_resonance_chunked(
            "model.language_model.embed_tokens_per_layer.weight",
            3,
            rows,
            cols,
            2.4,
            false,
            Some(&cal),
            42,
            1024,
            |r0, cnt| {
                calls.set(calls.get() + 1);
                read_chunk(r0, cnt)
            },
        )
        .unwrap();
        let expected_chunks = rows.div_ceil(1024);
        assert_eq!(
            calls.get(),
            expected_chunks,
            "shared MAP-B scan must read each row chunk exactly once"
        );
        assert_eq!(prof_single.candidates.len(), 9);
    }

    #[test]
    #[ignore = "LUMINA controlled release benchmark for single-pass chunked MAP-B screening"]
    fn bench_single_pass_mapb_chunked_screening() {
        use std::time::Instant;
        // Synthetic [4096, 8960] BF16-scale matrix (70 MiB BF16 / 280 MiB FP64 full;
        // chunk_rows=1024 keeps active FP64 chunk at ~70 MiB).
        let rows = 4096usize;
        let cols = 8960usize;
        let row_chunk = 1024usize;
        let mut rng = DeterministicRng::new(0x1300_2026);
        let bf16_data: Vec<u16> = (0..rows * cols)
            .map(|_| {
                let v = (rng.next_normal() * 0.03) as f32;
                (v.to_bits() >> 16) as u16
            })
            .collect();
        let decode_chunk = |s: usize, n: usize| -> Result<DenseMatrix, MatrixError> {
            let mut out = Vec::with_capacity(n * cols);
            for &bits in &bf16_data[s * cols..(s + n) * cols] {
                out.push(f32::from_bits((bits as u32) << 16) as f64);
            }
            DenseMatrix::from_flat(n, cols, out)
        };

        let decode_calls = std::cell::Cell::new(0usize);
        let decode_ns = std::cell::Cell::new(0u128);
        let t0 = Instant::now();
        let prof = profile_tensor_for_resonance_chunked(
            "bench.embed_tokens_per_layer.weight",
            0,
            rows,
            cols,
            1.0,
            false,
            None,
            42,
            row_chunk,
            |s, n| {
                decode_calls.set(decode_calls.get() + 1);
                let dt = Instant::now();
                let m = decode_chunk(s, n)?;
                decode_ns.set(decode_ns.get() + dt.elapsed().as_nanos());
                Ok(m)
            },
        )
        .unwrap();
        let single_pass_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let one_pass_decode_ms = decode_ns.get() as f64 / 1_000_000.0;

        // Measure 9 additional BF16->FP64 decode passes (pre-C5 performed 10 decode passes total).
        let t_extra = Instant::now();
        let mut sink = 0.0f64;
        for _pass in 0..9 {
            let mut r = 0usize;
            while r < rows {
                let n = (rows - r).min(row_chunk);
                let m = decode_chunk(r, n).unwrap();
                sink += m.as_slice()[0];
                r += n;
            }
        }
        let nine_extra_decode_ms = t_extra.elapsed().as_secs_f64() * 1000.0;
        let est_ten_pass_decode_only_ms = one_pass_decode_ms + nine_extra_decode_ms;

        println!(
            "MAPB_BENCH shape=[{rows},{cols}] row_chunk={row_chunk} candidates={} decode_calls={} single_pass_total_ms={single_pass_ms:.2} one_pass_decode_ms={one_pass_decode_ms:.2} nine_extra_decode_ms={nine_extra_decode_ms:.2} ten_pass_decode_total_ms={est_ten_pass_decode_only_ms:.2} saved_decode_ms={nine_extra_decode_ms:.2} sink={sink:.6}",
            prof.candidates.len(),
            decode_calls.get(),
        );
    }
}
