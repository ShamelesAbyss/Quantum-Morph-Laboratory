//! Activation-Aware Quantization & Blockwise Cholesky GPTQ Engine (`qml-quant::gptq`).
//!
//! Minimizes true layer **output activation error** `||(W - Ŵ) X||_F²` rather than
//! unweighted weight Frobenius error by combining:
//! 1. Per-layer streaming calibration statistics (`input_rms` + `block_size × block_size`
//!    input covariance blocks `H_b = (2 / N) X_bᵀ X_b`).
//! 2. Exact orthogonal Hadamard covariance rotation `H_b' = Q_b H_b Q_bᵀ` when Hadamard
//!    incoherence is enabled (`Q_b` matches `HadamardSpec`).
//! 3. Activation-weighted least-squares affine grid fitting (AWQ-style channel protection
//!    with zero extra storage bytes).
//! 4. Exact blockwise Cholesky GPTQ column-by-column error compensation with descending
//!    activation-salience ordering (`actorder`), parallelized across rows via Rayon.
//! 5. Activation-weighted low-rank ECHO recovery (`min ||(E - L R) diag(input_rms)||_F`).
//!
//! All output operators use the exact same packed formats (`Int4SymGroupMatrix`,
//! `Int3AsymGroupMatrix`, `Int2AsymGroupMatrix`, `TernaryPackedMatrix`, `EchoCorrectedMatrix`)
//! with **zero extra storage bytes** and **100% GPU WGSL kernel compatibility**.

use crate::baselines::{FactorPrecision, Int4SymGroupMatrix, LowRankSvdMatrix, QuantizedFactor};
use crate::resonance::{
    EchoBaseOperator, EchoCorrectedMatrix, HadamardSpec, Int2AsymGroupMatrix, Int3AsymGroupMatrix,
    TernaryPackedMatrix, VectorQuantMatrix, rotate_rows_if_enabled,
};
use crate::{LinearOperator, SparseResidual};
use qml_core::{DenseMatrix, DeterministicRng, MatrixError, truncated_svd};
use qml_model::{f16_to_f32, f32_to_f16};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Target bytes per calibration shard (well under the per-envelope cache budget).
pub const DEFAULT_CALIBRATION_SHARD_BYTES: u64 = 256 * 1024 * 1024;
/// File name of the provenance-bound manifest completing a sharded calibration set.
pub const CALIBRATION_SET_MANIFEST: &str = "manifest.qcalset";
const CALIBRATION_SET_MAGIC: &[u8] = b"QCALSET1\0";

/// Default block size for block-diagonal Hessian covariance (`64 × 64`), aligned with
/// `HadamardSpec` (`block_size = 64`) and groupwise quantization (`g = 64` / `g = 128`).
pub const DEFAULT_HESSIAN_BLOCK_SIZE: usize = 64;

/// Largest Hessian block size accepted anywhere (the calibration-cache validator bound).
pub const MAX_HESSIAN_BLOCK_SIZE: usize = 4096;

/// Exact in-memory Hessian storage of one layer's block-diagonal statistics, in bytes:
/// `8 · Σ_b len_b²` (f64 entries) for `cols.div_ceil(block_size)` blocks, excluding the
/// `8 · cols` bytes of `input_rms`. On-disk calibration caches store f32, i.e. half of this.
///
/// Returns `None` when `block_size == 0` or the byte count overflows `u64`.
pub fn hessian_storage_bytes(cols: usize, block_size: usize) -> Option<u64> {
    if block_size == 0 {
        return None;
    }
    let bs = block_size as u64;
    let cols = cols as u64;
    let full = cols / bs;
    let tail = cols % bs;
    let full_entries = full.checked_mul(bs.checked_mul(bs)?)?;
    let entries = full_entries.checked_add(tail.checked_mul(tail)?)?;
    entries.checked_mul(8)
}

/// Validate an explicit **research** Hessian block size before calibration.
///
/// The production collectors always use [`DEFAULT_HESSIAN_BLOCK_SIZE`]; larger blocks extend
/// GPTQ error compensation across more columns at `≈ block_size / 64` times the Hessian memory
/// (see `research/VELOCITY_GPTQ_BLOCK_EXPERIMENT.md`). The block size must be in
/// `1..=MAX_HESSIAN_BLOCK_SIZE`, and when Hadamard incoherence is enabled it must be a multiple
/// of the Hadamard block so every calibration block admits an exact local rotation
/// ([`rotate_hessian_segment_hadamard`]).
pub fn validate_research_hessian_block_size(
    block_size: usize,
    hadamard: HadamardSpec,
) -> Result<(), MatrixError> {
    if block_size == 0 || block_size > MAX_HESSIAN_BLOCK_SIZE {
        return Err(MatrixError::DimensionMismatch {
            expected: MAX_HESSIAN_BLOCK_SIZE,
            actual: block_size,
        });
    }
    if hadamard.is_enabled() && !block_size.is_multiple_of(hadamard.block_size) {
        return Err(MatrixError::DimensionMismatch {
            expected: hadamard.block_size,
            actual: block_size,
        });
    }
    Ok(())
}

/// Streaming accumulator for per-linear-layer input activation covariance (`Xᵀ X`).
#[derive(Debug, Clone)]
pub struct LayerCalibrationAccumulator {
    tensor_name: String,
    cols: usize,
    block_size: usize,
    samples: usize,
    sum_sq: Vec<f64>,
    /// Flat row-major `len × len` sum of outer products `Σ x_b x_bᵀ` per block.
    block_xtx: Vec<Vec<f64>>,
}

impl LayerCalibrationAccumulator {
    pub fn new(tensor_name: impl Into<String>, cols: usize, block_size: usize) -> Self {
        let bs = block_size.max(1);
        let num_blocks = cols.div_ceil(bs);
        let mut block_xtx = Vec::with_capacity(num_blocks);
        for b in 0..num_blocks {
            let len = (cols - b * bs).min(bs);
            block_xtx.push(vec![0.0_f64; len * len]);
        }
        Self {
            tensor_name: tensor_name.into(),
            cols,
            block_size: bs,
            samples: 0,
            sum_sq: vec![0.0_f64; cols],
            block_xtx,
        }
    }

    /// Research-only constructor with an explicit, validated Hessian block size.
    ///
    /// Unlike [`Self::new`] (which the production collectors call with
    /// [`DEFAULT_HESSIAN_BLOCK_SIZE`]), this refuses block sizes that are zero, exceed
    /// [`MAX_HESSIAN_BLOCK_SIZE`], or are incompatible with `hadamard`
    /// ([`validate_research_hessian_block_size`]), so a larger calibration memory footprint is
    /// always an explicit caller decision.
    pub fn with_research_block_size(
        tensor_name: impl Into<String>,
        cols: usize,
        block_size: usize,
        hadamard: HadamardSpec,
    ) -> Result<Self, MatrixError> {
        if cols == 0 {
            return Err(MatrixError::Empty);
        }
        validate_research_hessian_block_size(block_size, hadamard)?;
        Ok(Self::new(tensor_name, cols, block_size))
    }

    /// Hessian block size used by this accumulator.
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Observe one activation vector `x` entering this linear projection (`x.len() == cols`).
    pub fn observe(&mut self, x: &[f64]) {
        if x.len() != self.cols {
            return;
        }
        self.samples += 1;
        for (s, &v) in self.sum_sq.iter_mut().zip(x) {
            *s += v * v;
        }
        for (b, h_mat) in self.block_xtx.iter_mut().enumerate() {
            let start = b * self.block_size;
            let end = (start + self.block_size).min(self.cols);
            let len = end - start;
            let xb = &x[start..end];
            for i in 0..len {
                let xi = xb[i];
                if xi == 0.0 {
                    continue;
                }
                let row_off = i * len;
                for j in i..len {
                    h_mat[row_off + j] += xi * xb[j];
                }
            }
        }
    }

    /// Finalize accumulated sums into normalized [`LayerCalibrationStats`].
    pub fn finalize(mut self) -> LayerCalibrationStats {
        let n = self.samples.max(1) as f64;
        let input_rms: Vec<f64> = self
            .sum_sq
            .iter()
            .map(|&s| (s / n).sqrt().max(1e-8))
            .collect();
        let scale = 2.0 / n;
        for (b, h_mat) in self.block_xtx.iter_mut().enumerate() {
            let start = b * self.block_size;
            let len = (self.cols - start).min(self.block_size);
            for i in 0..len {
                for j in i..len {
                    let v = h_mat[i * len + j] * scale;
                    h_mat[i * len + j] = v;
                    h_mat[j * len + i] = v;
                }
            }
        }
        LayerCalibrationStats {
            tensor_name: self.tensor_name,
            cols: self.cols,
            block_size: self.block_size,
            samples: self.samples,
            input_rms,
            hessian_blocks: self.block_xtx,
        }
    }
}

/// Finalized per-layer activation calibration statistics (`input_rms` and block-diagonal Hessians).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerCalibrationStats {
    pub tensor_name: String,
    pub cols: usize,
    pub block_size: usize,
    pub samples: usize,
    pub input_rms: Vec<f64>,
    pub hessian_blocks: Vec<Vec<f64>>,
}

impl LayerCalibrationStats {
    /// Construct calibration statistics directly from a slice of sample input activation vectors.
    pub fn from_samples(
        tensor_name: impl Into<String>,
        samples: &[Vec<f64>],
        block_size: usize,
    ) -> Result<Self, MatrixError> {
        let cols = samples.first().map_or(0, Vec::len);
        if cols == 0 {
            return Err(MatrixError::Empty);
        }
        let mut acc = LayerCalibrationAccumulator::new(tensor_name, cols, block_size);
        for s in samples {
            if s.len() != cols {
                return Err(MatrixError::DimensionMismatch {
                    expected: cols,
                    actual: s.len(),
                });
            }
            acc.observe(s);
        }
        Ok(acc.finalize())
    }
}

/// Complete model-level calibration profile collected from a reference model over disjoint tokens.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelCalibrationProfile {
    pub model_id: String,
    pub calibration_tokens: usize,
    pub block_size: usize,
    pub layers: BTreeMap<String, LayerCalibrationStats>,
}

impl ModelCalibrationProfile {
    pub fn get(&self, tensor_name: &str) -> Option<&LayerCalibrationStats> {
        self.layers.get(tensor_name)
    }

    /// Estimate approximate RAM footprint of stored Hessian blocks in bytes.
    pub fn memory_bytes(&self) -> usize {
        self.layers
            .values()
            .map(|l| {
                l.input_rms.len() * 8 + l.hessian_blocks.iter().map(|b| b.len() * 8).sum::<usize>()
            })
            .sum()
    }

    /// Legacy caches lack provenance and must be regenerated without overwriting them.
    pub fn save_to_file(&self, _path: &std::path::Path) -> std::io::Result<()> {
        Err(qml_core::cache::invalid(
            "cache provenance required; use save_verified",
        ))
    }
    pub fn load_from_file(_path: &std::path::Path) -> std::io::Result<Self> {
        Err(qml_core::cache::invalid(
            "unverified QCAL1 cache; regenerate in a new directory",
        ))
    }
    pub fn save_verified(&self, path: &std::path::Path, identity: &str) -> std::io::Result<()> {
        use qml_core::cache::{invalid, length, string, values};
        use std::io::Write;
        self.validate_cache()?;
        qml_core::cache::write(path, identity, |w| {
            w.write_all(b"QCAL2\0")?;
            string(w, &self.model_id)?;
            w.write_all(&(self.calibration_tokens as u64).to_le_bytes())?;
            length(w, self.block_size)?;
            length(w, self.layers.len())?;
            for (name, s) in &self.layers {
                if name != &s.tensor_name {
                    return Err(invalid("tensor name mismatch"));
                }
                string(w, name)?;
                length(w, s.cols)?;
                length(w, s.block_size)?;
                w.write_all(&(s.samples as u64).to_le_bytes())?;
                values(w, &s.input_rms)?;
                length(w, s.hessian_blocks.len())?;
                for b in &s.hessian_blocks {
                    values(w, b)?;
                }
            }
            Ok(())
        })
    }
    pub fn load_verified(path: &std::path::Path, identity: &str) -> std::io::Result<Self> {
        let r = qml_core::cache::read(path, identity)?;
        Self::parse_reader(r)
    }
    /// Load one SHA-256 self-verified `.qcal` cache file regardless of precomputed pipeline identity.
    pub fn load_self_verified(path: &std::path::Path) -> std::io::Result<Self> {
        let (_identity, r) = qml_core::cache::read_self_verified(path)?;
        Self::parse_reader(r)
    }
    /// Merge a directory of SHA-256 self-verified per-tensor `.qcal` shards (e.g. Colossus 14B shards).
    pub fn load_sharded_dir(dir: &std::path::Path) -> std::io::Result<Self> {
        use qml_core::cache::invalid;
        let mut shard_paths: Vec<std::path::PathBuf> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok().map(|v| v.path()))
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("qcal"))
            })
            .collect();
        shard_paths.sort();
        if shard_paths.is_empty() {
            return Err(invalid("calibration directory contains no .qcal files"));
        }
        let mut merged: Option<Self> = None;
        for shard_path in shard_paths {
            let shard = Self::load_self_verified(&shard_path)?;
            match &mut merged {
                None => merged = Some(shard),
                Some(acc) => {
                    if acc.block_size != shard.block_size {
                        return Err(invalid("inconsistent calibration shard block_size"));
                    }
                    acc.calibration_tokens = acc.calibration_tokens.max(shard.calibration_tokens);
                    for (name, stats) in shard.layers {
                        // A tensor present in two shards is ambiguous: refuse rather than let
                        // file order silently pick one Hessian.
                        if acc.layers.insert(name, stats).is_some() {
                            return Err(invalid("duplicate tensor across calibration shards"));
                        }
                    }
                }
            }
        }
        let out = merged.ok_or_else(|| invalid("empty calibration shard set"))?;
        out.validate_cache()?;
        Ok(out)
    }
    /// Upper bound of the serialized single-envelope size (excluding the 138-byte envelope).
    pub fn estimated_cache_bytes(&self) -> u64 {
        let mut n = 6 + 4 + self.model_id.len() as u64 + 8 + 4 + 4;
        for (name, s) in &self.layers {
            n += 4 + name.len() as u64 + 4 + 4 + 8;
            n += 4 + 4 * s.input_rms.len() as u64 + 4;
            n += s
                .hessian_blocks
                .iter()
                .map(|b| 4 + 4 * b.len() as u64)
                .sum::<u64>();
        }
        n
    }

    /// Persist as one envelope when it fits the per-file cache budget, otherwise as a sharded
    /// set (see [`Self::save_sharded_verified`]). Returns `true` when sharded.
    pub fn save_auto_verified(
        &self,
        single_path: &std::path::Path,
        sharded_dir: &std::path::Path,
        identity: &str,
    ) -> std::io::Result<bool> {
        if self.estimated_cache_bytes() + 1024 * 1024 <= qml_core::cache::MAX_CACHE_BYTES {
            self.save_verified(single_path, identity)?;
            Ok(false)
        } else {
            self.save_sharded_verified(sharded_dir, identity, DEFAULT_CALIBRATION_SHARD_BYTES)?;
            Ok(true)
        }
    }

    /// Bounded sharded persistence for profiles exceeding the single-envelope cache budget.
    ///
    /// Each shard is a complete provenance-bound QCAL2 envelope (same identity), and a
    /// provenance-bound set manifest recording every shard's SHA-256 and layer count is written
    /// last. The set is staged in a private sibling directory and published by one rename, so an
    /// interrupted save never leaves a reusable partial set; existing sets are never overwritten.
    pub fn save_sharded_verified(
        &self,
        dir: &std::path::Path,
        identity: &str,
        max_shard_bytes: u64,
    ) -> std::io::Result<()> {
        use qml_core::cache::{invalid, length, string};
        use std::io::Write;
        self.validate_cache()?;
        if dir.exists() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                "calibration shard set already exists; refusing to overwrite",
            ));
        }
        let budget = max_shard_bytes.clamp(4096, qml_core::cache::MAX_CACHE_BYTES / 2);
        let mut shards: Vec<Vec<&LayerCalibrationStats>> = vec![Vec::new()];
        let mut current = 0u64;
        for s in self.layers.values() {
            let one = Self {
                model_id: String::new(),
                calibration_tokens: 0,
                block_size: self.block_size,
                layers: BTreeMap::new(),
            }
            .estimated_cache_bytes()
                + 4
                + s.tensor_name.len() as u64
                + 20
                + 4 * s.input_rms.len() as u64
                + 4
                + s.hessian_blocks
                    .iter()
                    .map(|b| 4 + 4 * b.len() as u64)
                    .sum::<u64>();
            if one + 1024 * 1024 > qml_core::cache::MAX_CACHE_BYTES {
                return Err(invalid(
                    "single calibration tensor exceeds the cache budget",
                ));
            }
            if current + one > budget && !shards.last().is_some_and(Vec::is_empty) {
                shards.push(Vec::new());
                current = 0;
            }
            current += one;
            shards.last_mut().expect("shard").push(s);
        }
        let parent = dir
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(std::path::Path::new("."));
        std::fs::create_dir_all(parent)?;
        let staging = tempfile::Builder::new()
            .prefix(".qml-qcalset-")
            .tempdir_in(parent)?;
        let mut records = Vec::new();
        for (i, layers) in shards.iter().enumerate() {
            let shard = Self {
                model_id: self.model_id.clone(),
                calibration_tokens: self.calibration_tokens,
                block_size: self.block_size,
                layers: layers
                    .iter()
                    .map(|s| (s.tensor_name.clone(), (*s).clone()))
                    .collect(),
            };
            let name = format!("shard-{i:05}.qcal");
            let path = staging.path().join(&name);
            shard.save_verified(&path, identity)?;
            let sha = qml_core::sha256_reader(std::fs::File::open(&path)?)?;
            records.push((name, sha, layers.len()));
        }
        qml_core::cache::write(
            &staging.path().join(CALIBRATION_SET_MANIFEST),
            identity,
            |w| {
                w.write_all(CALIBRATION_SET_MAGIC)?;
                string(w, &self.model_id)?;
                w.write_all(&(self.calibration_tokens as u64).to_le_bytes())?;
                length(w, self.block_size)?;
                length(w, self.layers.len())?;
                length(w, records.len())?;
                for (name, sha, count) in &records {
                    string(w, name)?;
                    string(w, sha)?;
                    length(w, *count)?;
                }
                Ok(())
            },
        )?;
        let staged = staging.keep();
        if let Err(e) = std::fs::rename(&staged, dir) {
            let _ = std::fs::remove_dir_all(&staged);
            return Err(e);
        }
        Ok(())
    }

    /// Load a sharded set, verifying set provenance, every shard digest and provenance, header
    /// consistency, duplicate-free coverage, and the exact recorded layer count.
    pub fn load_sharded_verified(dir: &std::path::Path, identity: &str) -> std::io::Result<Self> {
        use qml_core::cache::invalid;
        let manifest = dir.join(CALIBRATION_SET_MANIFEST);
        if !manifest.is_file() {
            return Err(invalid(
                "incomplete calibration shard set (no manifest); regenerate in a new directory",
            ));
        }
        let mut r = qml_core::cache::read(&manifest, identity)?;
        if r.bytes(CALIBRATION_SET_MAGIC.len())? != CALIBRATION_SET_MAGIC {
            return Err(invalid("invalid calibration shard manifest"));
        }
        let model_id = r.string()?;
        let calibration_tokens = r.count()?;
        let block_size = r.len(4096)?;
        let layer_count = r.len(10_000_000)?;
        let shard_count = r.len(100_000)?;
        let mut records = Vec::with_capacity(shard_count.min(4096));
        for _ in 0..shard_count {
            let name = r.string()?;
            let sha = r.string()?;
            let count = r.len(10_000_000)?;
            if name.contains(['/', '\\']) || name.contains("..") || !name.ends_with(".qcal") {
                return Err(invalid("invalid calibration shard name"));
            }
            records.push((name, sha, count));
        }
        r.finish()?;
        let mut out = Self {
            model_id,
            calibration_tokens,
            block_size,
            layers: BTreeMap::new(),
        };
        for (name, sha, count) in records {
            let path = dir.join(&name);
            if qml_core::sha256_reader(std::fs::File::open(&path)?)? != sha {
                return Err(invalid("calibration shard digest mismatch"));
            }
            let shard = Self::load_verified(&path, identity)?;
            if shard.model_id != out.model_id
                || shard.calibration_tokens != out.calibration_tokens
                || shard.block_size != out.block_size
                || shard.layers.len() != count
            {
                return Err(invalid("calibration shard header mismatch"));
            }
            for (k, v) in shard.layers {
                if out.layers.insert(k, v).is_some() {
                    return Err(invalid("duplicate calibration tensor across shards"));
                }
            }
        }
        if out.layers.len() != layer_count {
            return Err(invalid("calibration shard set layer count mismatch"));
        }
        out.validate_cache()?;
        Ok(out)
    }

    fn parse_reader(mut r: qml_core::cache::Reader) -> std::io::Result<Self> {
        use qml_core::cache::invalid;
        if r.bytes(6)? != b"QCAL2\0" {
            return Err(invalid("invalid calibration cache"));
        }
        let model_id = r.string()?;
        let calibration_tokens = r.count()?;
        let block_size = r.len(4096)?;
        let count = r.len(100_000)?;
        let mut layers = BTreeMap::new();
        for _ in 0..count {
            let name = r.string()?;
            let cols = r.len(1_048_576)?;
            let bs = r.len(4096)?;
            let samples = r.count()?;
            let input_rms = r.values()?;
            let count = r.len(1_048_576)?;
            let mut hessian_blocks = Vec::new();
            for _ in 0..count {
                hessian_blocks.push(r.values()?);
            }
            let s = LayerCalibrationStats {
                tensor_name: name.clone(),
                cols,
                block_size: bs,
                samples,
                input_rms,
                hessian_blocks,
            };
            if layers.insert(name, s).is_some() {
                return Err(invalid("duplicate calibration tensor"));
            }
        }
        r.finish()?;
        let result = Self {
            model_id,
            calibration_tokens,
            block_size,
            layers,
        };
        result.validate_cache()?;
        Ok(result)
    }
    fn validate_cache(&self) -> std::io::Result<()> {
        use qml_core::cache::invalid;
        if self.block_size == 0 || self.block_size > 4096 {
            return Err(invalid("invalid block size"));
        }
        for s in self.layers.values() {
            if s.cols == 0
                || s.block_size != self.block_size
                || s.samples == 0
                || s.input_rms.len() != s.cols
                || s.hessian_blocks.len() != s.cols.div_ceil(s.block_size)
                || s.input_rms.iter().any(|x| !x.is_finite() || *x < 0.0)
            {
                return Err(invalid("invalid calibration dimensions or values"));
            }
            for (i, b) in s.hessian_blocks.iter().enumerate() {
                let n = (s.cols - i * s.block_size).min(s.block_size);
                if n.checked_mul(n) != Some(b.len()) || b.iter().any(|x| !x.is_finite()) {
                    return Err(invalid("invalid Hessian block"));
                }
            }
        }
        Ok(())
    }
}

/// Rotate the symmetric covariance block `H` of columns `[block_col_offset, block_col_offset + n)`
/// into the coordinates of the forward transform [`crate::apply_hadamard_forward`] applied to rows of
/// length `total_cols`: `H' = Q_B H Q_Bᵀ`, where `Q_B` is the restriction of the block-diagonal
/// transform to this column range.
///
/// Columns inside complete Hadamard blocks receive `H_b · S`; trailing columns
/// (`total_cols % hadamard.block_size`) are sign-flipped only, so they receive `S H S`
/// (`h'_ij = s_i s_j h_ij`). Returns `None` when the range straddles a Hadamard block boundary,
/// in which case no exact block-local rotation exists and callers must refuse the layout.
pub fn rotate_hessian_segment_hadamard(
    h_block: &[f64],
    n: usize,
    hadamard: HadamardSpec,
    block_col_offset: usize,
    total_cols: usize,
) -> Option<Vec<f64>> {
    if !hadamard.is_enabled() {
        return Some(h_block.to_vec());
    }
    let hb = hadamard.block_size;
    let end = block_col_offset + n;
    let full_end = (total_cols / hb) * hb;
    if h_block.len() != n * n || end > total_cols || !block_col_offset.is_multiple_of(hb) {
        return None;
    }
    // The range must cover whole Hadamard blocks, except that it may end in the sign-only tail.
    let rotated_end = end.min(full_end);
    if rotated_end > block_col_offset && !(rotated_end - block_col_offset).is_multiple_of(hb) {
        return None;
    }
    let all = crate::resonance::hadamard_signs(end, hadamard.seed);
    let signs = &all[block_col_offset..end];
    let rotated = rotated_end.saturating_sub(block_col_offset);
    let apply = |row: &mut [f64]| {
        for (v, &s) in row.iter_mut().zip(signs) {
            *v *= s;
        }
        for chunk in row[..rotated].chunks_exact_mut(hb) {
            crate::resonance::fwht_in_place(chunk);
        }
    };
    // M = H Qᵀ (rows), then Q M (rows of the transpose).
    let mut m = h_block.to_vec();
    for r in 0..n {
        apply(&mut m[r * n..(r + 1) * n]);
    }
    let mut t = vec![0.0_f64; n * n];
    for r in 0..n {
        for c in 0..n {
            t[c * n + r] = m[r * n + c];
        }
    }
    for r in 0..n {
        apply(&mut t[r * n..(r + 1) * n]);
    }
    for r in 0..n {
        for c in (r + 1)..n {
            let avg = 0.5 * (t[r * n + c] + t[c * n + r]);
            t[r * n + c] = avg;
            t[c * n + r] = avg;
        }
    }
    Some(t)
}

/// Rotate a symmetric `n × n` covariance block `H` into Hadamard coordinates `Q H Qᵀ`,
/// where `Q` is the exact orthogonal forward transform [`crate::apply_hadamard_forward`] on `block_offset`.
pub fn rotate_hessian_block_hadamard(
    h_block: &[f64],
    n: usize,
    hadamard: HadamardSpec,
    block_col_offset: usize,
) -> Vec<f64> {
    if !hadamard.is_enabled() || n != hadamard.block_size {
        return h_block.to_vec();
    }
    // Extract the exact signs for this block (`block_col_offset / block_size`)
    let block_idx = block_col_offset / hadamard.block_size;
    let signs = block_hadamard_signs(n, hadamard.seed, block_idx);

    // Step 1: Apply Q to each row of H -> M = H Qᵀ
    let mut m = h_block.to_vec();
    for r in 0..n {
        apply_single_block_hadamard(&mut m[r * n..(r + 1) * n], &signs);
    }
    // Step 2: Transpose M -> Q H, then apply Q to each row -> Q H Qᵀ
    let mut t = vec![0.0_f64; n * n];
    for r in 0..n {
        for c in 0..n {
            t[c * n + r] = m[r * n + c];
        }
    }
    for r in 0..n {
        apply_single_block_hadamard(&mut t[r * n..(r + 1) * n], &signs);
    }
    // Symmetrize numerical rounding
    for r in 0..n {
        for c in (r + 1)..n {
            let avg = 0.5 * (t[r * n + c] + t[c * n + r]);
            t[r * n + c] = avg;
            t[c * n + r] = avg;
        }
    }
    t
}

fn block_hadamard_signs(n: usize, seed: u64, block_idx: usize) -> Vec<f64> {
    // Must match `crate::resonance::hadamard_signs(total_len, seed)` at slice `[block_idx*n .. (block_idx+1)*n]`.
    let total = (block_idx + 1) * n;
    let all = crate::resonance::hadamard_signs(total, seed);
    all[block_idx * n..(block_idx + 1) * n].to_vec()
}

fn apply_single_block_hadamard(slice: &mut [f64], signs: &[f64]) {
    for (v, &s) in slice.iter_mut().zip(signs) {
        *v *= s;
    }
    crate::resonance::fwht_in_place(slice);
}

/// Precomputed GPTQ block solver: column salience permutation (`actorder`) + upper-triangular
/// Cholesky factor `U` of `(H_perm + λ I)^{-1}` (`Uᵀ U = H_perm^{-1}`).
struct GptqBlockPlan {
    len: usize,
    /// `perm[i]` is the original column offset inside the block quantized at step `i`.
    perm: Vec<usize>,
    /// Diagonal weights `diag(H_rot)` in original column order (for AWQ-weighted affine fit).
    diag_weights: Vec<f64>,
    /// Upper-triangular Cholesky factor `U` (flat `len × len`, row-major) in permuted order.
    u_chol: Vec<f64>,
}

fn build_gptq_block_plans(
    cols: usize,
    stats: &LayerCalibrationStats,
    hadamard: HadamardSpec,
    damp_percent: f64,
) -> Result<Vec<GptqBlockPlan>, MatrixError> {
    let bs = stats.block_size;
    let num_blocks = cols.div_ceil(bs);
    let mut plans = Vec::with_capacity(num_blocks);

    for b in 0..num_blocks {
        let start = b * bs;
        let len = (cols - start).min(bs);
        let raw_h = stats.hessian_blocks.get(b).filter(|v| v.len() == len * len);

        let h_rot = match raw_h {
            Some(hb) if hadamard.is_enabled() => {
                rotate_hessian_segment_hadamard(hb, len, hadamard, start, cols).ok_or(
                    // Calibration blocks must align with Hadamard blocks; otherwise the GPTQ
                    // solver would optimise in the wrong coordinates.
                    MatrixError::DimensionMismatch {
                        expected: hadamard.block_size,
                        actual: bs,
                    },
                )?
            }
            Some(hb) => hb.clone(),
            None => {
                let mut id = vec![0.0_f64; len * len];
                for i in 0..len {
                    let s = stats.input_rms.get(start + i).copied().unwrap_or(1.0);
                    id[i * len + i] = 2.0 * s * s;
                }
                id
            }
        };

        let diag_weights: Vec<f64> = (0..len).map(|i| h_rot[i * len + i].max(1e-12)).collect();
        // Descending activation salience ordering (`actorder`)
        let mut perm: Vec<usize> = (0..len).collect();
        perm.sort_by(|&a, &b| diag_weights[b].total_cmp(&diag_weights[a]));

        // Permute H_rot into salience order
        let mut h_perm = vec![0.0_f64; len * len];
        for i in 0..len {
            for j in 0..len {
                h_perm[i * len + j] = h_rot[perm[i] * len + perm[j]];
            }
        }

        // Adaptive shrinkage damping for small sample count + ill-conditioned Hessian blocks.
        let diag_max = diag_weights.iter().copied().fold(0.0_f64, f64::max);
        let diag_min = diag_weights
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
            .max(1e-12);
        let kappa_diag = if diag_max > 0.0 {
            diag_max / diag_min
        } else {
            1.0
        };
        if kappa_diag > 1e4 && len > 0 {
            let alpha = ((kappa_diag.log10() - 4.0) / 8.0).clamp(0.0, 0.25);
            let mean_diag = (diag_weights.iter().sum::<f64>() / len as f64).max(1e-12);
            for i in 0..len {
                for j in 0..len {
                    let target = if i == j { mean_diag } else { 0.0 };
                    h_perm[i * len + j] = (1.0 - alpha) * h_perm[i * len + j] + alpha * target;
                }
            }
        }
        let sample_shrink = (len as f64 / stats.samples.max(1) as f64) * 0.08;
        let eff_damp = damp_percent.max(sample_shrink).min(0.25);
        let u_chol = damped_inverse_upper_cholesky(&h_perm, len, eff_damp);
        plans.push(GptqBlockPlan {
            len,
            perm,
            diag_weights,
            u_chol,
        });
    }
    Ok(plans)
}

/// Compute upper-triangular Cholesky `U` of `(H + λ I)^{-1}` such that `Uᵀ U = (H + λ I)^{-1}`
/// (matching the GPTQ paper's `Hinv = cholesky(inv(H), upper=True)`).
///
/// Falls back cleanly with increased damping if `H` is rank-deficient.
fn damped_inverse_upper_cholesky(h: &[f64], n: usize, damp_percent: f64) -> Vec<f64> {
    let mean_diag = ((0..n).map(|i| h[i * n + i]).sum::<f64>() / n.max(1) as f64).max(1e-8);
    let damp_schedule = [damp_percent.max(1e-4), 0.05, 0.15, 0.50];
    for &dp in &damp_schedule {
        let mut hd = h.to_vec();
        let lambda = dp * mean_diag;
        for i in 0..n {
            hd[i * n + i] += lambda;
        }
        if let Some(l) = lower_cholesky(&hd, n) {
            // Invert lower triangular L -> L_inv (lower triangular)
            if let Some(l_inv) = invert_lower_triangular(&l, n) {
                // H_inv = L_invᵀ * L_inv
                let mut h_inv = vec![0.0_f64; n * n];
                for i in 0..n {
                    for j in i..n {
                        let mut sum = 0.0_f64;
                        for k in j.max(i)..n {
                            sum += l_inv[k * n + i] * l_inv[k * n + j];
                        }
                        h_inv[i * n + j] = sum;
                        h_inv[j * n + i] = sum;
                    }
                }
                // Upper Cholesky U of H_inv satisfies Uᵀ U = H_inv; compute lower L2 of H_inv
                // and note L2ᵀ = U satisfies Uᵀ U = L2 L2ᵀ = H_inv! Wait:
                // Let's check: for GPTQ error update on remaining columns j > i, we need
                // `U` upper-triangular such that `Uᵀ U = H_inv`... wait:
                // Wait! Let's verify the EXACT GPTQ Schur complement algebra!
                // If `U` is upper-triangular with `U Uᵀ = H_inv` vs `Uᵀ U = H_inv`:
                // Standard GPTQ update at column `i` uses row `i` of `H_inv_chol`:
                //   `delta = (w_i - q_i) / H_inv_chol[i, i]`
                //   `w[i+1..] -= delta * H_inv_chol[i, i+1..]`
                // Check for 2x2 matrix! Let H_inv = [[a, b], [b, c]].
                // Exact OBQ update for column 0 -> column 1 is:
                //   `w_1 -= (w_0 - q_0) * (H_inv[0, 1] / H_inv[0, 0]) = (w_0 - q_0) * (b / a)`.
                // Now check `Uᵀ U = H_inv` (standard upper Cholesky):
                //   `U = [[sqrt(a), b / sqrt(a)], [0, sqrt(c - b²/a)]]`.
                //   Then `U[0, 1] / U[0, 0] = (b / sqrt(a)) / sqrt(a) = b / a`!! EXACT MATCH!!
                // And notice `L2 = lower_cholesky(H_inv)` has `L2 L2ᵀ = H_inv`, so
                // `L2[0, 0] = sqrt(a)`, `L2[1, 0] = b / sqrt(a)`.
                // Therefore `U = L2ᵀ` satisfies `Uᵀ U = L2 L2ᵀ = H_inv`, with
                // `U[0, 0] = sqrt(a)` and `U[0, 1] = b / sqrt(a)` -> `U[0, 1] / U[0, 0] = b / a`!!
                // Let's also check 3x3 step 1 -> step 2:
                // After eliminating col 0, remaining inverse Hessian is `H_inv[1:, 1:] - v vᵀ` where `v = U[0, 1:]`,
                // whose upper Cholesky is literally `U[1:, 1:]`! That's the EXACT beauty of GPTQ!
                if let Some(l2) = lower_cholesky(&h_inv, n) {
                    let mut u = vec![0.0_f64; n * n];
                    for i in 0..n {
                        for j in i..n {
                            u[i * n + j] = l2[j * n + i];
                        }
                    }
                    return u;
                }
            }
        }
    }
    // Identity fallback (degenerates gracefully to RTN without error propagation)
    let mut id = vec![0.0_f64; n * n];
    for i in 0..n {
        id[i * n + i] = 1.0;
    }
    id
}

fn lower_cholesky(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-18 {
                    return None;
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Some(l)
}

fn invert_lower_triangular(l: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut inv = vec![0.0_f64; n * n];
    for i in 0..n {
        let diag = l[i * n + i];
        if !diag.is_finite() || diag.abs() < 1e-18 {
            return None;
        }
        inv[i * n + i] = 1.0 / diag;
        for j in (i + 1)..n {
            let mut sum = 0.0_f64;
            for k in i..j {
                sum -= l[j * n + k] * inv[k * n + i];
            }
            let d = l[j * n + j];
            if !d.is_finite() || d.abs() < 1e-18 {
                return None;
            }
            inv[j * n + i] = sum / d;
        }
    }
    Some(inv)
}

/// Activation-weighted alternating least-squares affine grid fitter minimizing
/// `Σ_i w_i * (x_i - (scale * q_i + min_v))²` for `q_i ∈ {0..=qmax}`.
pub fn fit_weighted_affine_group(slice: &[f64], weights: &[f64], qmax: f64) -> (f64, f64) {
    if slice.is_empty() {
        return (0.0, 0.0);
    }
    let mut w_sum = 0.0_f64;
    let mut mean = 0.0_f64;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for (&v, &w) in slice.iter().zip(weights) {
        let ww = w.max(1e-12);
        w_sum += ww;
        mean += ww * v;
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
    }
    mean /= w_sum.max(1e-15);
    if (max_v - min_v).abs() < 1e-15 {
        return (0.0, min_v);
    }
    let var = slice
        .iter()
        .zip(weights)
        .map(|(&v, &w)| w.max(1e-12) * (v - mean).powi(2))
        .sum::<f64>()
        / w_sum.max(1e-15);
    let std = var.sqrt();
    let clip_sigmas: &[f64] = if qmax <= 3.5 {
        &[1.75, 2.05, 2.40, 3.00, 100.0]
    } else {
        &[2.35, 2.80, 3.30, 4.00, 100.0]
    };

    let mut best_err = f64::INFINITY;
    let mut best_scale = (max_v - min_v) / qmax;
    let mut best_min = min_v;

    for &sig in clip_sigmas {
        let mut lo = if sig > 50.0 {
            min_v
        } else {
            (mean - sig * std).max(min_v)
        };
        let mut hi = if sig > 50.0 {
            max_v
        } else {
            (mean + sig * std).min(max_v)
        };
        if hi <= lo + 1e-15 {
            lo = min_v;
            hi = max_v;
        }
        let mut scale = (hi - lo) / qmax;
        let mut min_cur = lo;

        // 3 weighted alternating least-squares refinements
        for _ in 0..3 {
            let mut sum_w = 0.0_f64;
            let mut sum_q = 0.0_f64;
            let mut sum_q2 = 0.0_f64;
            let mut sum_v = 0.0_f64;
            let mut sum_qv = 0.0_f64;
            for (&v, &w) in slice.iter().zip(weights) {
                let ww = w.max(1e-12);
                let q = if scale > 1e-15 {
                    ((v - min_cur) / scale).round().clamp(0.0, qmax)
                } else {
                    0.0
                };
                sum_w += ww;
                sum_q += ww * q;
                sum_q2 += ww * q * q;
                sum_v += ww * v;
                sum_qv += ww * q * v;
            }
            let denom = sum_w * sum_q2 - sum_q * sum_q;
            if denom > 1e-15 {
                let new_scale = (sum_w * sum_qv - sum_q * sum_v) / denom;
                let new_min = (sum_v - new_scale * sum_q) / sum_w;
                if new_scale.is_finite() && new_min.is_finite() && new_scale > 0.0 {
                    scale = new_scale;
                    min_cur = new_min;
                }
            }
        }

        let s_bits = f32_to_f16(scale as f32);
        let m_bits = f32_to_f16(min_cur as f32);
        let sq = f64::from(f16_to_f32(s_bits));
        let mq = f64::from(f16_to_f32(m_bits));
        let err: f64 = slice
            .iter()
            .zip(weights)
            .map(|(&v, &w)| {
                let q = if sq > 0.0 {
                    ((v - mq) / sq).round().clamp(0.0, qmax)
                } else {
                    0.0
                };
                let d = v - (q * sq + mq);
                w.max(1e-12) * d * d
            })
            .sum();
        if err < best_err {
            best_err = err;
            best_scale = scale;
            best_min = min_cur;
        }
    }
    (best_scale, best_min)
}

/// Quantize a matrix into [`Int3AsymGroupMatrix`] using **Blockwise Cholesky GPTQ +
/// Activation-Weighted LS Affine Refit + Optional Hadamard Incoherence** (`~3.25–3.50 bpp`).
pub fn quantize_int3_gptq(
    matrix: &DenseMatrix,
    group_size: usize,
    hadamard: HadamardSpec,
    stats: &LayerCalibrationStats,
    damp_percent: f64,
) -> Result<Int3AsymGroupMatrix, MatrixError> {
    if group_size == 0 || stats.cols != matrix.cols() {
        return Err(MatrixError::DimensionMismatch {
            expected: matrix.cols(),
            actual: stats.cols,
        });
    }
    let rows = matrix.rows();
    let cols = matrix.cols();
    let rotated = rotate_rows_if_enabled(matrix, hadamard);
    let plans = build_gptq_block_plans(cols, stats, hadamard, damp_percent)?;
    let bs = stats.block_size;
    let gpr = cols.div_ceil(group_size);
    let prb = cols.div_ceil(8) * 3;

    // Collect flat per-column weights for group affine fitting
    let mut col_weights = vec![1.0_f64; cols];
    for (b, plan) in plans.iter().enumerate() {
        let start = b * bs;
        col_weights[start..start + plan.len].copy_from_slice(&plan.diag_weights);
    }

    let quant_row = |r: usize| -> (Vec<u16>, Vec<u16>, Vec<u8>) {
        let mut work = rotated[r * cols..(r + 1) * cols].to_vec();
        let mut r_scales = vec![0u16; gpr];
        let mut r_mins = vec![0u16; gpr];
        let mut codes = vec![0u8; cols];

        // Precompute activation-weighted affine grid per quantization group
        let mut group_sq = vec![(0.0_f64, 0.0_f64); gpr];
        for g in 0..gpr {
            let start = g * group_size;
            let end = (start + group_size).min(cols);
            let (s, m) =
                fit_weighted_affine_group(&work[start..end], &col_weights[start..end], 7.0);
            let s_bits = f32_to_f16(s as f32);
            let m_bits = f32_to_f16(m as f32);
            r_scales[g] = s_bits;
            r_mins[g] = m_bits;
            group_sq[g] = (f64::from(f16_to_f32(s_bits)), f64::from(f16_to_f32(m_bits)));
        }

        // Run exact Cholesky GPTQ error compensation inside each Hessian block
        for (b, plan) in plans.iter().enumerate() {
            let start = b * bs;
            let n = plan.len;
            let mut w_perm: Vec<f64> = plan.perm.iter().map(|&p| work[start + p]).collect();
            for i in 0..n {
                let col_idx = start + plan.perm[i];
                let (scale, min_q) = group_sq[col_idx / group_size];
                let w_val = w_perm[i];
                let q = if scale > 0.0 {
                    ((w_val - min_q) / scale).round().clamp(0.0, 7.0) as u8
                } else {
                    0
                };
                codes[col_idx] = q;
                let deq = f64::from(q) * scale + min_q;
                let u_ii = plan.u_chol[i * n + i];
                if u_ii.abs() > 1e-15 {
                    let err = (w_val - deq) / u_ii;
                    let u_row = &plan.u_chol[i * n..i * n + n];
                    for j in (i + 1)..n {
                        w_perm[j] -= err * u_row[j];
                    }
                }
            }
            for (i, &p) in plan.perm.iter().enumerate() {
                work[start + p] = w_perm[i];
            }
        }

        let mut p_row = vec![0u8; prb];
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

    let row_results: Vec<_> = if rows >= 32 {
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
    Int3AsymGroupMatrix::from_raw(
        rows, cols, group_size, hadamard, scales_f16, mins_f16, packed,
    )
}

/// Quantize a matrix into [`Int2AsymGroupMatrix`] using **Blockwise Cholesky GPTQ +
/// Activation-Weighted LS Affine Refit + Optional Hadamard Incoherence** (`~2.25–2.50 bpp`).
pub fn quantize_int2_gptq(
    matrix: &DenseMatrix,
    group_size: usize,
    hadamard: HadamardSpec,
    stats: &LayerCalibrationStats,
    damp_percent: f64,
) -> Result<Int2AsymGroupMatrix, MatrixError> {
    if group_size == 0 || stats.cols != matrix.cols() {
        return Err(MatrixError::DimensionMismatch {
            expected: matrix.cols(),
            actual: stats.cols,
        });
    }
    let rows = matrix.rows();
    let cols = matrix.cols();
    let rotated = rotate_rows_if_enabled(matrix, hadamard);
    let plans = build_gptq_block_plans(cols, stats, hadamard, damp_percent)?;
    let bs = stats.block_size;
    let gpr = cols.div_ceil(group_size);
    let prb = cols.div_ceil(4);

    let mut col_weights = vec![1.0_f64; cols];
    for (b, plan) in plans.iter().enumerate() {
        let start = b * bs;
        col_weights[start..start + plan.len].copy_from_slice(&plan.diag_weights);
    }

    let quant_row = |r: usize| -> (Vec<u16>, Vec<u16>, Vec<u8>) {
        let work = &rotated[r * cols..(r + 1) * cols];
        let mut r_scales = vec![0u16; gpr];
        let mut r_mins = vec![0u16; gpr];
        let mut codes = vec![0u8; cols];

        let mut group_sq = vec![(0.0_f64, 0.0_f64); gpr];
        for g in 0..gpr {
            let start = g * group_size;
            let end = (start + group_size).min(cols);
            let (s, m) =
                fit_weighted_affine_group(&work[start..end], &col_weights[start..end], 3.0);
            let s_bits = f32_to_f16(s as f32);
            let m_bits = f32_to_f16(m as f32);
            r_scales[g] = s_bits;
            r_mins[g] = m_bits;
            group_sq[g] = (f64::from(f16_to_f32(s_bits)), f64::from(f16_to_f32(m_bits)));
        }

        for (b, plan) in plans.iter().enumerate() {
            let start = b * bs;
            let n = plan.len;
            let mut w_perm: Vec<f64> = plan.perm.iter().map(|&p| work[start + p]).collect();
            for i in 0..n {
                let col_idx = start + plan.perm[i];
                let (scale, min_q) = group_sq[col_idx / group_size];
                let w_val = w_perm[i];
                let q = if scale > 0.0 {
                    ((w_val - min_q) / scale).round().clamp(0.0, 3.0) as u8
                } else {
                    0
                };
                codes[col_idx] = q;
                let deq = f64::from(q) * scale + min_q;
                let u_ii = plan.u_chol[i * n + i];
                if u_ii.abs() > 1e-15 {
                    let err = (w_val - deq) / u_ii;
                    let u_row = &plan.u_chol[i * n..i * n + n];
                    for j in (i + 1)..n {
                        w_perm[j] -= err * u_row[j];
                    }
                }
            }
        }

        let mut p_row = vec![0u8; prb];
        for (c, &q) in codes.iter().enumerate() {
            p_row[c >> 2] |= (q & 0x03) << ((c & 3) * 2);
        }
        (r_scales, r_mins, p_row)
    };

    let row_results: Vec<_> = if rows >= 32 {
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
    Int2AsymGroupMatrix::from_raw(
        rows, cols, group_size, hadamard, scales_f16, mins_f16, packed,
    )
}

/// Quantize a matrix into [`TernaryPackedMatrix`] (5 trits/byte base-3) using
/// **Blockwise Cholesky GPTQ + Activation-Weighted Lloyd–Max Thresholding + Hadamard** (`~1.74 bpp`).
pub fn quantize_ternary_gptq(
    matrix: &DenseMatrix,
    group_size: usize,
    hadamard: HadamardSpec,
    stats: &LayerCalibrationStats,
    damp_percent: f64,
) -> Result<TernaryPackedMatrix, MatrixError> {
    if group_size == 0 || stats.cols != matrix.cols() {
        return Err(MatrixError::DimensionMismatch {
            expected: matrix.cols(),
            actual: stats.cols,
        });
    }
    const POW3: [u8; 5] = [1, 3, 9, 27, 81];
    let rows = matrix.rows();
    let cols = matrix.cols();
    let rotated = rotate_rows_if_enabled(matrix, hadamard);
    let plans = build_gptq_block_plans(cols, stats, hadamard, damp_percent)?;
    let bs = stats.block_size;
    let gpr = cols.div_ceil(group_size);
    let prb = cols.div_ceil(5);

    let mut col_weights = vec![1.0_f64; cols];
    for (b, plan) in plans.iter().enumerate() {
        let start = b * bs;
        col_weights[start..start + plan.len].copy_from_slice(&plan.diag_weights);
    }

    let quant_row = |r: usize| -> (Vec<u16>, Vec<u8>) {
        let work = &rotated[r * cols..(r + 1) * cols];
        let mut r_scales = vec![0u16; gpr];
        let mut group_scale = vec![0.0_f64; gpr];
        let mut trits = vec![1u8; cols];

        // Activation-weighted Lloyd-Max ternary scale per group
        for g in 0..gpr {
            let start = g * group_size;
            let end = (start + group_size).min(cols);
            let slice = &work[start..end];
            let wts = &col_weights[start..end];
            let w_tot: f64 = wts.iter().map(|&w| w.max(1e-12)).sum();
            let mean_abs = slice
                .iter()
                .zip(wts)
                .map(|(&v, &w)| w.max(1e-12) * v.abs())
                .sum::<f64>()
                / w_tot.max(1e-15);
            let mut thresh = 0.7 * mean_abs;
            let mut alpha = mean_abs;
            for _ in 0..3 {
                let mut sum_wa = 0.0_f64;
                let mut sum_w = 0.0_f64;
                for (&v, &w) in slice.iter().zip(wts) {
                    if v.abs() > thresh {
                        let ww = w.max(1e-12);
                        sum_wa += ww * v.abs();
                        sum_w += ww;
                    }
                }
                if sum_w > 1e-15 {
                    alpha = sum_wa / sum_w;
                    thresh = 0.5 * alpha;
                } else {
                    alpha = 0.0;
                    break;
                }
            }
            let s_bits = f32_to_f16(alpha as f32);
            r_scales[g] = s_bits;
            group_scale[g] = f64::from(f16_to_f32(s_bits));
        }

        // Exact Cholesky GPTQ error compensation inside each block
        for (b, plan) in plans.iter().enumerate() {
            let start = b * bs;
            let n = plan.len;
            let mut w_perm: Vec<f64> = plan.perm.iter().map(|&p| work[start + p]).collect();
            for i in 0..n {
                let col_idx = start + plan.perm[i];
                let scale = group_scale[col_idx / group_size];
                let t_val = 0.5 * scale;
                let w_val = w_perm[i];
                let (trit, deq) = if scale <= 0.0 || w_val.abs() <= t_val {
                    (1u8, 0.0)
                } else if w_val > 0.0 {
                    (2u8, scale)
                } else {
                    (0u8, -scale)
                };
                trits[col_idx] = trit;
                let u_ii = plan.u_chol[i * n + i];
                if u_ii.abs() > 1e-15 {
                    let err = (w_val - deq) / u_ii;
                    let u_row = &plan.u_chol[i * n..i * n + n];
                    for j in (i + 1)..n {
                        w_perm[j] -= err * u_row[j];
                    }
                }
            }
        }

        let mut p_row = vec![0u8; prb];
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

    let row_results: Vec<_> = if rows >= 32 {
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
    TernaryPackedMatrix::from_raw(rows, cols, group_size, hadamard, scales_f16, packed)
}

/// Activation-weighted symmetric scale fitter minimizing `Σ_i w_i * (x_i - s * round(x_i/s))²`
/// for signed symmetric quantization `q ∈ [-qmax-1, qmax]` (e.g., `Q4_0` with `qmax = 7.0`).
fn fit_weighted_sym_scale(slice: &[f64], weights: &[f64], qmax: f64) -> f64 {
    let max_abs = slice.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if max_abs <= 1e-15 {
        return 0.0;
    }
    let mut best_scale = max_abs / qmax;
    let mut best_err = f64::INFINITY;
    for &frac in &[0.75, 0.85, 0.92, 1.0] {
        let mut s = (max_abs * frac) / qmax;
        for _ in 0..2 {
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            for (&v, &w) in slice.iter().zip(weights) {
                let ww = w.max(1e-12);
                let q = (v / s).round().clamp(-(qmax + 1.0), qmax);
                num += ww * q * v;
                den += ww * q * q;
            }
            if den > 1e-15 && num > 0.0 {
                s = num / den;
            }
        }
        let s_q = f64::from(f16_to_f32(f32_to_f16(s as f32)));
        if s_q <= 0.0 {
            continue;
        }
        let err: f64 = slice
            .iter()
            .zip(weights)
            .map(|(&v, &w)| {
                let q = (v / s_q).round().clamp(-(qmax + 1.0), qmax);
                let d = v - q * s_q;
                w.max(1e-12) * d * d
            })
            .sum();
        if err < best_err {
            best_err = err;
            best_scale = s;
        }
    }
    best_scale
}

/// Quantize a matrix into [`Int4SymGroupMatrix`] (`Q4_0`-style) using **Blockwise Cholesky GPTQ**
/// (zero extra bytes, 100% compatible with existing `Q4_0` WGSL GPU kernel).
pub fn quantize_int4_sym_gptq(
    matrix: &DenseMatrix,
    group_size: usize,
    stats: &LayerCalibrationStats,
    damp_percent: f64,
) -> Result<Int4SymGroupMatrix, MatrixError> {
    if group_size == 0 || stats.cols != matrix.cols() {
        return Err(MatrixError::DimensionMismatch {
            expected: matrix.cols(),
            actual: stats.cols,
        });
    }
    let rows = matrix.rows();
    let cols = matrix.cols();
    let plans = build_gptq_block_plans(cols, stats, HadamardSpec::NONE, damp_percent)?;
    let bs = stats.block_size;

    // Collect per-column activation weights for weighted symmetric scale fitting
    let mut col_weights = vec![1.0_f64; cols];
    for (b, plan) in plans.iter().enumerate() {
        let start = b * bs;
        col_weights[start..start + plan.len].copy_from_slice(&plan.diag_weights);
    }

    // Run GPTQ row-by-row producing exact quantized nibbles + scales directly (zero re-quantization!)
    let gpr = cols.div_ceil(group_size);
    let total_elems = rows * cols;
    let total_groups = total_elems.div_ceil(group_size);
    let quant_row = |r: usize| -> (Vec<u16>, Vec<i8>) {
        let src = &matrix.as_slice()[r * cols..(r + 1) * cols];
        let mut r_scales = vec![0u16; gpr];
        let mut g_scales = vec![0.0_f64; gpr];
        let mut q_row = vec![0i8; cols];
        for g in 0..gpr {
            let start = g * group_size;
            let end = (start + group_size).min(cols);
            let s = fit_weighted_sym_scale(&src[start..end], &col_weights[start..end], 7.0);
            let s_bits = f32_to_f16(s as f32);
            r_scales[g] = s_bits;
            g_scales[g] = f64::from(f16_to_f32(s_bits));
        }
        for (b, plan) in plans.iter().enumerate() {
            let start = b * bs;
            let n = plan.len;
            let mut w_perm: Vec<f64> = plan.perm.iter().map(|&p| src[start + p]).collect();
            for i in 0..n {
                let col_idx = start + plan.perm[i];
                let scale = g_scales[col_idx / group_size];
                let w_val = w_perm[i];
                let (q_signed, deq) = if scale > 0.0 {
                    let q = (w_val / scale).round().clamp(-8.0, 7.0) as i8;
                    (q, f64::from(q) * scale)
                } else {
                    (0i8, 0.0)
                };
                q_row[col_idx] = q_signed;
                let u_ii = plan.u_chol[i * n + i];
                if u_ii.abs() > 1e-15 {
                    let err = (w_val - deq) / u_ii;
                    let u_row = &plan.u_chol[i * n..i * n + n];
                    for j in (i + 1)..n {
                        w_perm[j] -= err * u_row[j];
                    }
                }
            }
        }
        (r_scales, q_row)
    };

    if cols.is_multiple_of(group_size) {
        let row_results: Vec<(Vec<u16>, Vec<i8>)> = if rows >= 32 {
            (0..rows).into_par_iter().map(quant_row).collect()
        } else {
            (0..rows).map(quant_row).collect()
        };
        let mut scales_f16 = Vec::with_capacity(total_groups);
        let mut packed_nibbles = vec![0u8; total_elems.div_ceil(2)];
        for (r, (rs, rq)) in row_results.into_iter().enumerate() {
            scales_f16.extend(rs);
            let row_base = r * cols;
            for (c, q_signed) in rq.into_iter().enumerate() {
                let nibble = ((q_signed + 8) as u8) & 0x0f;
                let flat_idx = row_base + c;
                if flat_idx.is_multiple_of(2) {
                    packed_nibbles[flat_idx / 2] |= nibble;
                } else {
                    packed_nibbles[flat_idx / 2] |= nibble << 4;
                }
            }
        }
        Int4SymGroupMatrix::from_parts(rows, cols, group_size, scales_f16, packed_nibbles)
    } else {
        // Fallback when cols is not divisible by group_size
        Int4SymGroupMatrix::quantize(matrix, group_size)
    }
}

/// Fit an **Activation-Weighted 1/2-Stage Residual Vector Quantizer (`VectorQuantMatrix`)**
/// with Hadamard rotation and 2-pass joint stage refinement, minimizing output activation error
/// `Σ_j w_j (w_{rj} - s_{rg} * Σ_s c_{s,k}[j])²` (100% compatible with GPU `MATVEC_VQ_WGSL`).
#[allow(clippy::too_many_arguments)]
pub fn fit_vq_calibrated(
    matrix: &DenseMatrix,
    subvec_dim: usize,
    codebook_size: usize,
    num_stages: usize,
    group_size: usize,
    hadamard: HadamardSpec,
    stats: &LayerCalibrationStats,
    seed: u64,
) -> Result<VectorQuantMatrix, MatrixError> {
    if subvec_dim == 0
        || codebook_size == 0
        || codebook_size > 256
        || num_stages == 0
        || num_stages > 2
        || group_size == 0
        || stats.cols != matrix.cols()
    {
        return Err(MatrixError::DimensionMismatch {
            expected: matrix.cols(),
            actual: stats.cols,
        });
    }
    let rows = matrix.rows();
    let cols = matrix.cols();
    let rotated = rotate_rows_if_enabled(matrix, hadamard);
    let plans = build_gptq_block_plans(cols, stats, hadamard, 0.01)?;
    let bs = stats.block_size;
    let mut col_weights = vec![1.0_f64; cols];
    for (b, plan) in plans.iter().enumerate() {
        let start = b * bs;
        col_weights[start..start + plan.len].copy_from_slice(&plan.diag_weights);
    }

    let gpr = cols.div_ceil(group_size);
    let spr = cols.div_ceil(subvec_dim);
    let total_subvecs = rows * spr;

    // Normalize each group by activation-weighted RMS so important channels keep dynamic range
    let mut scales_f16 = vec![0u16; rows * gpr];
    let mut norm_data = vec![0.0_f64; rows * spr * subvec_dim];
    for r in 0..rows {
        let row = &rotated[r * cols..(r + 1) * cols];
        let dst = &mut norm_data[r * spr * subvec_dim..(r + 1) * spr * subvec_dim];
        for g in 0..gpr {
            let start = g * group_size;
            let end = (start + group_size).min(cols);
            let mut w_sq = 0.0_f64;
            let mut w_sum = 0.0_f64;
            for c in start..end {
                let w = col_weights[c].max(1e-12);
                w_sq += w * row[c] * row[c];
                w_sum += w;
            }
            let rms = (w_sq / w_sum.max(1e-15)).sqrt();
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

    // Pad per-subvector coordinate weights (`spr * subvec_dim`)
    let mut sv_weights = vec![0.0_f64; spr * subvec_dim];
    for c in 0..cols {
        sv_weights[c] = col_weights[c].max(1e-12);
    }

    let sample_cap = total_subvecs.min(8192);
    let mut rng = DeterministicRng::new(seed ^ 0x5651_4750_5451_5733);
    let sample_indices: Vec<usize> = if total_subvecs <= sample_cap {
        (0..total_subvecs).collect()
    } else {
        let stride = (total_subvecs / sample_cap).max(1);
        (0..sample_cap)
            .map(|i| (i * stride + rng.next_usize(stride)) % total_subvecs)
            .collect()
    };

    let weighted_sq_dist = |a: &[f64], b: &[f64], w: &[f64]| -> f64 {
        let mut s = 0.0_f64;
        for i in 0..a.len() {
            let d = a[i] - b[i];
            s += w[i] * d * d;
        }
        s
    };
    let nearest_w = |v: &[f64], w: &[f64], centroids: &[f64], k_eff: usize, d: usize| -> usize {
        let mut best_k = 0usize;
        let mut best_d = f64::INFINITY;
        for k in 0..k_eff {
            let dist = weighted_sq_dist(v, &centroids[k * d..(k + 1) * d], w);
            if dist < best_d {
                best_d = dist;
                best_k = k;
            }
        }
        best_k
    };

    let mut residual = norm_data.clone();
    let mut stage_cbs_f16: Vec<Vec<u16>> = Vec::with_capacity(num_stages);
    let mut stage_cbs_f64: Vec<Vec<f64>> = Vec::with_capacity(num_stages);
    let mut codes = vec![0u8; total_subvecs * num_stages];

    for stage in 0..num_stages {
        let k_eff = codebook_size.min(sample_indices.len().max(1));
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
                let sv_col = (sv_idx % spr) * subvec_dim;
                let w = &sv_weights[sv_col..sv_col + subvec_dim];
                let v = &residual[sv_idx * subvec_dim..(sv_idx + 1) * subvec_dim];
                let d = weighted_sq_dist(v, prev, w);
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

        // 8 activation-weighted Lloyd iterations on the deterministic subsample
        let mut sums = vec![0.0_f64; codebook_size * subvec_dim];
        let mut wsums = vec![0.0_f64; codebook_size * subvec_dim];
        for _ in 0..8 {
            sums.fill(0.0);
            wsums.fill(0.0);
            for &sv_idx in &sample_indices {
                let sv_col = (sv_idx % spr) * subvec_dim;
                let w = &sv_weights[sv_col..sv_col + subvec_dim];
                let v = &residual[sv_idx * subvec_dim..(sv_idx + 1) * subvec_dim];
                let best_k = nearest_w(v, w, &centroids, k_eff, subvec_dim);
                let dst = &mut sums[best_k * subvec_dim..(best_k + 1) * subvec_dim];
                let wdst = &mut wsums[best_k * subvec_dim..(best_k + 1) * subvec_dim];
                for j in 0..subvec_dim {
                    dst[j] += w[j] * v[j];
                    wdst[j] += w[j];
                }
            }
            for k in 0..k_eff {
                let dst = &mut centroids[k * subvec_dim..(k + 1) * subvec_dim];
                let src = &sums[k * subvec_dim..(k + 1) * subvec_dim];
                let ws = &wsums[k * subvec_dim..(k + 1) * subvec_dim];
                for j in 0..subvec_dim {
                    if ws[j] > 1e-15 {
                        dst[j] = src[j] / ws[j];
                    }
                }
            }
        }

        let mut cb_f16 = Vec::with_capacity(codebook_size * subvec_dim);
        let mut cb_f64 = vec![0.0_f64; codebook_size * subvec_dim];
        for (i, &c) in centroids.iter().enumerate() {
            let bits = f32_to_f16(c as f32);
            cb_f16.push(bits);
            cb_f64[i] = f64::from(f16_to_f32(bits));
        }

        let assigned: Vec<u8> = (0..total_subvecs)
            .into_par_iter()
            .map(|sv_idx| {
                let sv_col = (sv_idx % spr) * subvec_dim;
                let w = &sv_weights[sv_col..sv_col + subvec_dim];
                let v = &residual[sv_idx * subvec_dim..(sv_idx + 1) * subvec_dim];
                nearest_w(v, w, &cb_f64, k_eff, subvec_dim) as u8
            })
            .collect();

        for (sv_idx, &k) in assigned.iter().enumerate() {
            codes[sv_idx * num_stages + stage] = k;
            if stage + 1 < num_stages {
                let cb = &cb_f64[k as usize * subvec_dim..(k as usize + 1) * subvec_dim];
                let v = &mut residual[sv_idx * subvec_dim..(sv_idx + 1) * subvec_dim];
                for (rv, &cv) in v.iter_mut().zip(cb) {
                    *rv -= cv;
                }
            }
        }
        stage_cbs_f16.push(cb_f16);
        stage_cbs_f64.push(cb_f64);
    }

    // Joint 2-stage alternating code refinement (improves additive RVQ accuracy with zero extra bytes!)
    if num_stages == 2 {
        let k0_eff = codebook_size.min(sample_indices.len().max(1));
        let cb0 = &stage_cbs_f64[0];
        let cb1 = &stage_cbs_f64[1];
        let refined_s0: Vec<u8> = (0..total_subvecs)
            .into_par_iter()
            .map(|sv_idx| {
                let sv_col = (sv_idx % spr) * subvec_dim;
                let w = &sv_weights[sv_col..sv_col + subvec_dim];
                let orig = &norm_data[sv_idx * subvec_dim..(sv_idx + 1) * subvec_dim];
                let k1 = codes[sv_idx * 2 + 1] as usize;
                let c1 = &cb1[k1 * subvec_dim..(k1 + 1) * subvec_dim];
                let mut target = [0.0_f64; 32];
                let tslice = &mut target[..subvec_dim.min(32)];
                for j in 0..tslice.len() {
                    tslice[j] = orig[j] - c1[j];
                }
                if subvec_dim <= 32 {
                    nearest_w(tslice, w, cb0, k0_eff, subvec_dim) as u8
                } else {
                    let tv: Vec<f64> = orig.iter().zip(c1).map(|(a, b)| a - b).collect();
                    nearest_w(&tv, w, cb0, k0_eff, subvec_dim) as u8
                }
            })
            .collect();
        for (sv_idx, &k0) in refined_s0.iter().enumerate() {
            codes[sv_idx * 2] = k0;
        }
        let refined_s1: Vec<u8> = (0..total_subvecs)
            .into_par_iter()
            .map(|sv_idx| {
                let sv_col = (sv_idx % spr) * subvec_dim;
                let w = &sv_weights[sv_col..sv_col + subvec_dim];
                let orig = &norm_data[sv_idx * subvec_dim..(sv_idx + 1) * subvec_dim];
                let k0 = codes[sv_idx * 2] as usize;
                let c0 = &cb0[k0 * subvec_dim..(k0 + 1) * subvec_dim];
                let mut target = [0.0_f64; 32];
                let tslice = &mut target[..subvec_dim.min(32)];
                for j in 0..tslice.len() {
                    tslice[j] = orig[j] - c0[j];
                }
                if subvec_dim <= 32 {
                    nearest_w(tslice, w, cb1, k0_eff, subvec_dim) as u8
                } else {
                    let tv: Vec<f64> = orig.iter().zip(c0).map(|(a, b)| a - b).collect();
                    nearest_w(&tv, w, cb1, k0_eff, subvec_dim) as u8
                }
            })
            .collect();
        for (sv_idx, &k1) in refined_s1.iter().enumerate() {
            codes[sv_idx * 2 + 1] = k1;
        }
    }

    let mut codebooks_f16 = Vec::with_capacity(num_stages * codebook_size * subvec_dim);
    for cb in stage_cbs_f16 {
        codebooks_f16.extend_from_slice(&cb);
    }
    VectorQuantMatrix::from_raw(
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
    )
}

/// Bounded-memory chunked equivalent of [`fit_vq_calibrated`] for huge 2D tables (`[vocab, dim]`)
/// so normalization and codebooks stream row-by-row without holding full `f64` matrices in RAM.
#[allow(clippy::too_many_arguments)]
pub fn fit_vq_calibrated_chunked<F>(
    rows: usize,
    cols: usize,
    subvec_dim: usize,
    codebook_size: usize,
    num_stages: usize,
    group_size: usize,
    hadamard: HadamardSpec,
    stats: &LayerCalibrationStats,
    seed: u64,
    row_chunk: usize,
    mut read_chunk: F,
) -> Result<VectorQuantMatrix, MatrixError>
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
        || stats.cols != cols
    {
        return Err(MatrixError::DimensionMismatch {
            expected: cols,
            actual: stats.cols,
        });
    }
    let plans = build_gptq_block_plans(cols, stats, hadamard, 0.01)?;
    let bs = stats.block_size;
    let mut col_weights = vec![1.0_f64; cols];
    for (b, plan) in plans.iter().enumerate() {
        let start = b * bs;
        col_weights[start..start + plan.len].copy_from_slice(&plan.diag_weights);
    }
    let gpr = cols.div_ceil(group_size);
    let spr = cols.div_ceil(subvec_dim);
    let total_subvecs = rows * spr;
    let mut sv_weights = vec![0.0_f64; spr * subvec_dim];
    for c in 0..cols {
        sv_weights[c] = col_weights[c].max(1e-12);
    }

    let sample_cap = total_subvecs.min(8192);
    let mut rng = DeterministicRng::new(seed ^ 0x5651_4750_5451_5733);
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

    let weighted_sq_dist = |a: &[f64], b: &[f64], w: &[f64]| -> f64 {
        let mut s = 0.0_f64;
        for i in 0..a.len() {
            let d = a[i] - b[i];
            s += w[i] * d * d;
        }
        s
    };
    let nearest_w = |v: &[f64], w: &[f64], centroids: &[f64], k_eff: usize, d: usize| -> usize {
        let mut best_k = 0usize;
        let mut best_d = f64::INFINITY;
        for k in 0..k_eff {
            let dist = weighted_sq_dist(v, &centroids[k * d..(k + 1) * d], w);
            if dist < best_d {
                best_d = dist;
                best_k = k;
            }
        }
        best_k
    };

    let mut scales_f16 = vec![0u16; rows * gpr];
    let mut sample_buf = vec![0.0_f64; sample_indices.len() * subvec_dim];
    let stride_sv = spr * subvec_dim;
    let step = row_chunk.max(1);
    let mut s_cursor = 0usize;
    let mut r_start = 0usize;
    while r_start < rows {
        let count = (rows - r_start).min(step);
        let mat = read_chunk(r_start, count)?;
        let rotated = rotate_rows_if_enabled(&mat, hadamard);
        let mut norm_chunk = vec![0.0_f64; count * stride_sv];
        for lr in 0..count {
            let row = &rotated[lr * cols..(lr + 1) * cols];
            let dst = &mut norm_chunk[lr * stride_sv..(lr + 1) * stride_sv];
            for g in 0..gpr {
                let start = g * group_size;
                let end = (start + group_size).min(cols);
                let mut w_sq = 0.0_f64;
                let mut w_sum = 0.0_f64;
                for c in start..end {
                    let w = col_weights[c].max(1e-12);
                    w_sq += w * row[c] * row[c];
                    w_sum += w;
                }
                let rms = (w_sq / w_sum.max(1e-15)).sqrt();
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
        let sv_lo = r_start * spr;
        let sv_hi = (r_start + count) * spr;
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

    let mut sample_residual = sample_buf;
    let mut stage_cbs_f16: Vec<Vec<u16>> = Vec::with_capacity(num_stages);
    let mut stage_cbs_f64: Vec<Vec<f64>> = Vec::with_capacity(num_stages);
    let k_eff = codebook_size.min(sample_indices.len().max(1));

    for stage in 0..num_stages {
        let mut centroids = vec![0.0_f64; codebook_size * subvec_dim];
        let first_si = rng.next_usize(sample_indices.len());
        centroids[..subvec_dim]
            .copy_from_slice(&sample_residual[first_si * subvec_dim..(first_si + 1) * subvec_dim]);
        let mut min_dists = vec![f64::INFINITY; sample_indices.len()];
        for c_idx in 1..k_eff {
            let prev = &centroids[(c_idx - 1) * subvec_dim..c_idx * subvec_dim];
            let mut best_si = 0usize;
            let mut best_d = -1.0_f64;
            for (si, &sv_idx) in sample_indices.iter().enumerate() {
                let sv_col = (sv_idx % spr) * subvec_dim;
                let w = &sv_weights[sv_col..sv_col + subvec_dim];
                let v = &sample_residual[si * subvec_dim..(si + 1) * subvec_dim];
                let d = weighted_sq_dist(v, prev, w);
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
        let mut wsums = vec![0.0_f64; codebook_size * subvec_dim];
        for _ in 0..8 {
            sums.fill(0.0);
            wsums.fill(0.0);
            for (si, &sv_idx) in sample_indices.iter().enumerate() {
                let sv_col = (sv_idx % spr) * subvec_dim;
                let w = &sv_weights[sv_col..sv_col + subvec_dim];
                let v = &sample_residual[si * subvec_dim..(si + 1) * subvec_dim];
                let best_k = nearest_w(v, w, &centroids, k_eff, subvec_dim);
                let dst = &mut sums[best_k * subvec_dim..(best_k + 1) * subvec_dim];
                let wdst = &mut wsums[best_k * subvec_dim..(best_k + 1) * subvec_dim];
                for j in 0..subvec_dim {
                    dst[j] += w[j] * v[j];
                    wdst[j] += w[j];
                }
            }
            for k in 0..k_eff {
                let dst = &mut centroids[k * subvec_dim..(k + 1) * subvec_dim];
                let src = &sums[k * subvec_dim..(k + 1) * subvec_dim];
                let ws = &wsums[k * subvec_dim..(k + 1) * subvec_dim];
                for j in 0..subvec_dim {
                    if ws[j] > 1e-15 {
                        dst[j] = src[j] / ws[j];
                    }
                }
            }
        }

        let mut cb_f16 = Vec::with_capacity(codebook_size * subvec_dim);
        let mut cb_f64 = vec![0.0_f64; codebook_size * subvec_dim];
        for (i, &c) in centroids.iter().enumerate() {
            let bits = f32_to_f16(c as f32);
            cb_f16.push(bits);
            cb_f64[i] = f64::from(f16_to_f32(bits));
        }
        if stage + 1 < num_stages {
            for (si, &sv_idx) in sample_indices.iter().enumerate() {
                let sv_col = (sv_idx % spr) * subvec_dim;
                let w = &sv_weights[sv_col..sv_col + subvec_dim];
                let v = &mut sample_residual[si * subvec_dim..(si + 1) * subvec_dim];
                let k = nearest_w(v, w, &cb_f64, k_eff, subvec_dim);
                let cb = &cb_f64[k * subvec_dim..(k + 1) * subvec_dim];
                for (rv, &cv) in v.iter_mut().zip(cb) {
                    *rv -= cv;
                }
            }
        }
        stage_cbs_f16.push(cb_f16);
        stage_cbs_f64.push(cb_f64);
    }

    let mut codes = vec![0u8; total_subvecs * num_stages];
    let mut r_start = 0usize;
    while r_start < rows {
        let count = (rows - r_start).min(step);
        let mat = read_chunk(r_start, count)?;
        let rotated = rotate_rows_if_enabled(&mat, hadamard);
        let mut orig_chunk = vec![0.0_f64; count * stride_sv];
        for lr in 0..count {
            let row = &rotated[lr * cols..(lr + 1) * cols];
            let dst = &mut orig_chunk[lr * stride_sv..(lr + 1) * stride_sv];
            for g in 0..gpr {
                let start = g * group_size;
                let end = (start + group_size).min(cols);
                let scale = f64::from(f16_to_f32(scales_f16[(r_start + lr) * gpr + g]));
                if scale > 1e-12 {
                    for c in start..end {
                        dst[c] = row[c] / scale;
                    }
                }
            }
        }
        let mut res_chunk = if num_stages == 2 {
            orig_chunk.clone()
        } else {
            Vec::new()
        };
        let chunk_sv = count * spr;
        let sv_offset = r_start * spr;
        for (stage, cb_f64) in stage_cbs_f64.iter().enumerate() {
            let src_buf = if num_stages == 2 {
                &res_chunk
            } else {
                &orig_chunk
            };
            let assigned: Vec<u8> = (0..chunk_sv)
                .into_par_iter()
                .map(|local_sv| {
                    let sv_col = (local_sv % spr) * subvec_dim;
                    let w = &sv_weights[sv_col..sv_col + subvec_dim];
                    let v = &src_buf[local_sv * subvec_dim..(local_sv + 1) * subvec_dim];
                    nearest_w(v, w, cb_f64, k_eff, subvec_dim) as u8
                })
                .collect();
            for (local_sv, &k) in assigned.iter().enumerate() {
                codes[(sv_offset + local_sv) * num_stages + stage] = k;
                if stage + 1 < num_stages {
                    let cb = &cb_f64[k as usize * subvec_dim..(k as usize + 1) * subvec_dim];
                    let v = &mut res_chunk[local_sv * subvec_dim..(local_sv + 1) * subvec_dim];
                    for (rv, &cv) in v.iter_mut().zip(cb) {
                        *rv -= cv;
                    }
                }
            }
        }
        if num_stages == 2 {
            let cb0 = &stage_cbs_f64[0];
            let cb1 = &stage_cbs_f64[1];
            let refined_s0: Vec<u8> = (0..chunk_sv)
                .into_par_iter()
                .map(|local_sv| {
                    let sv_col = (local_sv % spr) * subvec_dim;
                    let w = &sv_weights[sv_col..sv_col + subvec_dim];
                    let orig = &orig_chunk[local_sv * subvec_dim..(local_sv + 1) * subvec_dim];
                    let k1 = codes[(sv_offset + local_sv) * 2 + 1] as usize;
                    let c1 = &cb1[k1 * subvec_dim..(k1 + 1) * subvec_dim];
                    let tv: Vec<f64> = orig.iter().zip(c1).map(|(a, b)| a - b).collect();
                    nearest_w(&tv, w, cb0, k_eff, subvec_dim) as u8
                })
                .collect();
            for (local_sv, &k0) in refined_s0.iter().enumerate() {
                codes[(sv_offset + local_sv) * 2] = k0;
            }
            let refined_s1: Vec<u8> = (0..chunk_sv)
                .into_par_iter()
                .map(|local_sv| {
                    let sv_col = (local_sv % spr) * subvec_dim;
                    let w = &sv_weights[sv_col..sv_col + subvec_dim];
                    let orig = &orig_chunk[local_sv * subvec_dim..(local_sv + 1) * subvec_dim];
                    let k0 = codes[(sv_offset + local_sv) * 2] as usize;
                    let c0 = &cb0[k0 * subvec_dim..(k0 + 1) * subvec_dim];
                    let tv: Vec<f64> = orig.iter().zip(c0).map(|(a, b)| a - b).collect();
                    nearest_w(&tv, w, cb1, k_eff, subvec_dim) as u8
                })
                .collect();
            for (local_sv, &k1) in refined_s1.iter().enumerate() {
                codes[(sv_offset + local_sv) * 2 + 1] = k1;
            }
        }
        r_start += count;
    }

    let mut codebooks_f16 = Vec::with_capacity(num_stages * codebook_size * subvec_dim);
    for cb in stage_cbs_f16 {
        codebooks_f16.extend_from_slice(&cb);
    }
    VectorQuantMatrix::from_raw(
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
    )
}

/// Fit an **Activation-Weighted PROJECT ECHO** recovery adapter (`min ||(E - L R) diag(input_rms)||_F`)
/// on top of any quantized base operator.
pub fn fit_echo_calibrated(
    original: &DenseMatrix,
    base: EchoBaseOperator,
    stats: &LayerCalibrationStats,
    low_rank: usize,
    sparse_fraction: f64,
    seed: u64,
) -> Result<EchoCorrectedMatrix, MatrixError> {
    let rows = original.rows();
    let cols = original.cols();
    if stats.cols != cols {
        return Err(MatrixError::DimensionMismatch {
            expected: cols,
            actual: stats.cols,
        });
    }
    let base_dense = base.reconstruct_dense()?;
    let mut err_data: Vec<f64> = original
        .as_slice()
        .iter()
        .zip(base_dense.as_slice().iter())
        .map(|(&orig, &base_v)| orig - base_v)
        .collect();

    // Weight columns of residual error by activation RMS (AWQ metric)
    let low_rank_adapter = if low_rank > 0 {
        let r = low_rank.min(rows.min(cols));
        let mut weighted = vec![0.0_f64; rows * cols];
        for row in 0..rows {
            let off = row * cols;
            for c in 0..cols {
                weighted[off + c] = err_data[off + c] * stats.input_rms[c];
            }
        }
        let ew_mat = DenseMatrix::from_flat(rows, cols, weighted)?;
        let svd = truncated_svd(&ew_mat, r, seed)?;
        let actual_r = svd.singular_values.len();
        // Left = U * sqrt(S), Right = sqrt(S) * Vᵀ * diag(1 / input_rms)
        let mut left_data = vec![0.0_f64; rows * actual_r];
        let mut right_data = vec![0.0_f64; actual_r * cols];
        for k in 0..actual_r {
            let root_s = svd.singular_values[k].max(0.0).sqrt();
            for row in 0..rows {
                left_data[row * actual_r + k] = svd.u.as_slice()[row * actual_r + k] * root_s;
            }
            for col in 0..cols {
                let inv_s = 1.0 / stats.input_rms[col].max(1e-8);
                right_data[k * cols + col] = svd.vt.as_slice()[k * cols + col] * root_s * inv_s;
            }
        }
        let left_mat = DenseMatrix::from_flat(rows, actual_r, left_data)?;
        let right_mat = DenseMatrix::from_flat(actual_r, cols, right_data)?;
        let left_q = QuantizedFactor::encode(&left_mat, FactorPrecision::Int8Sym)?;
        let right_q = QuantizedFactor::encode(&right_mat, FactorPrecision::Int8Sym)?;
        let lr = LowRankSvdMatrix::from_factors(left_q, right_q)?;
        let lr_dense = lr.reconstruct_dense()?;
        for (e, &lrv) in err_data.iter_mut().zip(lr_dense.as_slice()) {
            *e -= lrv;
        }
        Some(lr)
    } else {
        None
    };

    let sparse_residual = if sparse_fraction > 0.0 {
        let rem_mat = DenseMatrix::from_flat(rows, cols, err_data)?;
        Some(SparseResidual::from_residual_top_fraction(
            &rem_mat,
            sparse_fraction,
        ))
    } else {
        None
    };

    Ok(EchoCorrectedMatrix::from_parts(
        base,
        low_rank_adapter,
        sparse_residual,
    ))
}

/// Compute exact activation-weighted output distortion `||(W - Ŵ) X||_F / ||W X||_F`
/// over a list of calibration activation vectors `samples`.
pub fn activation_output_rel_error<O: LinearOperator + ?Sized>(
    original: &DenseMatrix,
    op: &O,
    samples: &[Vec<f64>],
) -> Result<f64, MatrixError> {
    let mut err_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for x in samples {
        let y_ref = original.matvec(x)?;
        let y_hat = op.matvec(x)?;
        for (&a, &b) in y_ref.iter().zip(&y_hat) {
            let d = a - b;
            err_sq += d * d;
            ref_sq += a * a;
        }
    }
    Ok(if ref_sq > 1e-18 {
        (err_sq / ref_sq).sqrt()
    } else {
        err_sq.sqrt()
    })
}

fn unweighted_frobenius_rel_error(orig: &DenseMatrix, approx: &DenseMatrix) -> f64 {
    let mut err_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for (&o, &a) in orig.as_slice().iter().zip(approx.as_slice()) {
        let d = o - a;
        err_sq += d * d;
        ref_sq += o * o;
    }
    if ref_sq <= 1e-30 {
        0.0
    } else {
        (err_sq / ref_sq).sqrt()
    }
}

/// Compute block-Hessian quadratic relative error:
/// `sqrt(sum_r (Delta_w_r H Delta_w_r^T) / sum_r (w_r H w_r^T))`
/// using the block-diagonal Hessian blocks `H_b`. Falls back to unweighted
/// Frobenius relative error when `hessian_blocks` is empty, mismatched, or the
/// weighted denominator is `<= 1e-30`.
pub fn hessian_quadratic_rel_error(
    orig: &DenseMatrix,
    approx: &DenseMatrix,
    hessian_blocks: &[Vec<f64>],
    block_size: usize,
) -> f64 {
    if orig.rows() != approx.rows() || orig.cols() != approx.cols() || orig.cols() == 0 {
        return 1.0;
    }
    if hessian_blocks.is_empty() || block_size == 0 {
        return unweighted_frobenius_rel_error(orig, approx);
    }
    let cols = orig.cols();
    let num_blocks = cols.div_ceil(block_size);
    let any_valid = (0..num_blocks).any(|b| {
        let len = (cols - b * block_size).min(block_size);
        hessian_blocks.get(b).is_some_and(|v| v.len() == len * len)
    });
    if !any_valid {
        return unweighted_frobenius_rel_error(orig, approx);
    }

    let (err_quad, ref_quad) = orig
        .as_slice()
        .par_chunks(cols)
        .zip(approx.as_slice().par_chunks(cols))
        .map(|(o_row, a_row)| {
            let mut r_err = 0.0_f64;
            let mut r_ref = 0.0_f64;
            for b in 0..num_blocks {
                let start = b * block_size;
                let len = (cols - start).min(block_size);
                if let Some(hb) = hessian_blocks.get(b).filter(|v| v.len() == len * len) {
                    for i in 0..len {
                        let dwi = o_row[start + i] - a_row[start + i];
                        let wi = o_row[start + i];
                        let h_row = &hb[i * len..(i + 1) * len];
                        let mut acc_dw = 0.0_f64;
                        let mut acc_w = 0.0_f64;
                        for j in 0..len {
                            let hij = h_row[j];
                            acc_dw += hij * (o_row[start + j] - a_row[start + j]);
                            acc_w += hij * o_row[start + j];
                        }
                        r_err += dwi * acc_dw;
                        r_ref += wi * acc_w;
                    }
                } else {
                    for j in start..start + len {
                        let d = o_row[j] - a_row[j];
                        let w = o_row[j];
                        r_err += d * d;
                        r_ref += w * w;
                    }
                }
            }
            (r_err, r_ref)
        })
        .reduce(
            || (0.0_f64, 0.0_f64),
            |(e0, r0), (e1, r1)| (e0 + e1, r0 + r1),
        );

    if !err_quad.is_finite() || !ref_quad.is_finite() || ref_quad <= 1e-30 {
        return unweighted_frobenius_rel_error(orig, approx);
    }
    (err_quad.max(0.0) / ref_quad).sqrt()
}

/// Build deterministic Cholesky-factored Hutchinson probe vectors `z_k = L p_k` whose second
/// moment equals the block-diagonal Hessian `H` (`E[z z^T] = H`). Useful for giant tables where
/// full dense reconstruction is avoided.
pub(crate) fn build_hessian_probe_vectors(
    stats: &LayerCalibrationStats,
    num_probes: usize,
    seed: u64,
) -> Vec<Vec<f64>> {
    let cols = stats.cols;
    let bs = stats.block_size.max(1);
    let num_blocks = cols.div_ceil(bs);
    let mut chols: Vec<Option<Vec<f64>>> = Vec::with_capacity(num_blocks);
    for b in 0..num_blocks {
        let len = (cols - b * bs).min(bs);
        let l_opt = stats
            .hessian_blocks
            .get(b)
            .filter(|hb| hb.len() == len * len)
            .and_then(|hb| {
                let mut h_reg = hb.clone();
                let mean_diag = ((0..len).map(|i| h_reg[i * len + i]).sum::<f64>()
                    / len.max(1) as f64)
                    .max(1e-12);
                for i in 0..len {
                    h_reg[i * len + i] += 1e-6 * mean_diag;
                }
                lower_cholesky(&h_reg, len)
            });
        chols.push(l_opt);
    }

    let mut rng = DeterministicRng::new(seed ^ 0x517c_c1b7_2722_0a95);
    let mut probes = Vec::with_capacity(num_probes);
    let inv_k = 1.0 / (num_probes.max(1) as f64).sqrt();
    for _ in 0..num_probes {
        let u: Vec<f64> = (0..cols)
            .map(|_| if rng.next_normal() >= 0.0 { 1.0 } else { -1.0 })
            .collect();
        let mut z = vec![0.0_f64; cols];
        for (b, chol_opt) in chols.iter().enumerate() {
            let start = b * bs;
            let len = (cols - start).min(bs);
            if let Some(l) = chol_opt {
                for i in 0..len {
                    let mut sum = 0.0_f64;
                    for j in 0..=i {
                        sum += l[i * len + j] * u[start + j];
                    }
                    z[start + i] = sum * inv_k;
                }
            } else {
                for j in 0..len {
                    let s = stats.input_rms.get(start + j).copied().unwrap_or(1.0);
                    z[start + j] = u[start + j] * s * inv_k;
                }
            }
        }
        probes.push(z);
    }
    probes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::apply_hadamard_forward;
    use qml_core::DeterministicRng;

    fn correlated_activation_samples(cols: usize, count: usize, seed: u64) -> Vec<Vec<f64>> {
        let mut rng = DeterministicRng::new(seed);
        // Generate strongly correlated, anisotropic LLM-like activations (salient outlier channels!)
        let latent_dim = 8;
        let basis: Vec<f64> = (0..latent_dim * cols)
            .map(|_| rng.next_normal() * 0.4)
            .collect();
        let mut samples = Vec::with_capacity(count);
        for _ in 0..count {
            let z: Vec<f64> = (0..latent_dim).map(|_| rng.next_normal()).collect();
            let mut x = vec![0.0_f64; cols];
            for c in 0..cols {
                let mut v = rng.next_normal() * 0.15;
                for k in 0..latent_dim {
                    v += z[k] * basis[k * cols + c];
                }
                // Salient LLM outlier channels (10x magnitude on select channels)
                if c % 19 == 0 {
                    v *= 10.0;
                }
                x[c] = v;
            }
            samples.push(x);
        }
        samples
    }

    #[test]
    fn hadamard_hessian_rotation_preserves_quadratic_form_exactly() {
        let cols = 64;
        let samples = correlated_activation_samples(cols, 48, 101);
        let stats = LayerCalibrationStats::from_samples("test.proj", &samples, 64).unwrap();
        let had = HadamardSpec::new(64, 0xCAFE_BABE);
        let h_rot = rotate_hessian_block_hadamard(&stats.hessian_blocks[0], 64, had, 0);

        let x = &samples[0];
        let mut x_rot = x.clone();
        apply_hadamard_forward(&mut x_rot, 64, had.seed);

        let mut q_orig = 0.0_f64;
        let mut q_rot = 0.0_f64;
        for i in 0..64 {
            for j in 0..64 {
                q_orig += x[i] * stats.hessian_blocks[0][i * 64 + j] * x[j];
                q_rot += x_rot[i] * h_rot[i * 64 + j] * x_rot[j];
            }
        }
        assert!(
            (q_orig - q_rot).abs() / q_orig.abs().max(1.0) < 1e-10,
            "Hadamard Hessian rotation broke quadratic form: orig={q_orig} rot={q_rot}"
        );
    }

    #[test]
    fn hadamard_segment_rotation_is_exact_for_tail_and_aligned_blocks() {
        // Audit B1: tail columns (cols % 64) are sign-flipped by the forward transform, so the
        // matching Hessian rotation is S H S; stats blocks that are multiples of the Hadamard
        // block rotate per sub-block; misaligned layouts are refused.
        let had = HadamardSpec::new(64, 0x51DE_CAFE);
        for (cols, stats_bs) in [(96usize, 64usize), (160, 64), (160, 128), (192, 128)] {
            let samples = correlated_activation_samples(cols, 40, cols as u64);
            let stats = LayerCalibrationStats::from_samples("t", &samples, stats_bs).unwrap();
            for x in samples.iter().take(4) {
                let mut x_rot = x.clone();
                apply_hadamard_forward(&mut x_rot, 64, had.seed);
                for (b, hb) in stats.hessian_blocks.iter().enumerate() {
                    let start = b * stats_bs;
                    let n = (cols - start).min(stats_bs);
                    let h_rot = rotate_hessian_segment_hadamard(hb, n, had, start, cols)
                        .expect("aligned layout must rotate");
                    let (mut q0, mut q1) = (0.0_f64, 0.0_f64);
                    for i in 0..n {
                        for j in 0..n {
                            q0 += x[start + i] * hb[i * n + j] * x[start + j];
                            q1 += x_rot[start + i] * h_rot[i * n + j] * x_rot[start + j];
                        }
                    }
                    assert!(
                        (q0 - q1).abs() / q0.abs().max(1.0) < 1e-10,
                        "cols={cols} bs={stats_bs} block={b}: {q0} vs {q1}"
                    );
                }
            }
        }
        let samples = correlated_activation_samples(96, 8, 3);
        let stats = LayerCalibrationStats::from_samples("t", &samples, 32).unwrap();
        assert!(
            rotate_hessian_segment_hadamard(&stats.hessian_blocks[0], 32, had, 0, 96).is_none(),
            "a calibration block smaller than the Hadamard block has no exact local rotation"
        );
    }

    #[test]
    fn gptq_hadamard_strictly_beats_weight_only_on_output_activation_error() {
        let rows = 64;
        let cols = 128;
        let mut rng = DeterministicRng::new(777);
        let w_data: Vec<f64> = (0..rows * cols).map(|_| rng.next_normal() * 0.25).collect();
        let w = DenseMatrix::from_flat(rows, cols, w_data).unwrap();
        let cal_samples = correlated_activation_samples(cols, 96, 2026);
        let test_samples = correlated_activation_samples(cols, 32, 9090);
        let stats =
            LayerCalibrationStats::from_samples("layer.0.q_proj", &cal_samples, 64).unwrap();
        let had = HadamardSpec::new(64, 4242);

        // 1. INT3 Hadamard: weight-only vs GPTQ
        let q3_wo = Int3AsymGroupMatrix::quantize(&w, 64, had).unwrap();
        let q3_gptq = quantize_int3_gptq(&w, 64, had, &stats, 0.01).unwrap();
        let err_q3_wo = activation_output_rel_error(&w, &q3_wo, &test_samples).unwrap();
        let err_q3_gptq = activation_output_rel_error(&w, &q3_gptq, &test_samples).unwrap();
        assert!(
            err_q3_gptq < err_q3_wo,
            "INT3 GPTQ ({err_q3_gptq:.5}) should beat weight-only ({err_q3_wo:.5})"
        );
        // Zero extra bytes!
        assert_eq!(
            q3_gptq.storage_breakdown().total_bytes(),
            q3_wo.storage_breakdown().total_bytes()
        );

        // 2. INT2 Hadamard: weight-only vs GPTQ
        let q2_wo = Int2AsymGroupMatrix::quantize(&w, 64, had).unwrap();
        let q2_gptq = quantize_int2_gptq(&w, 64, had, &stats, 0.01).unwrap();
        let err_q2_wo = activation_output_rel_error(&w, &q2_wo, &test_samples).unwrap();
        let err_q2_gptq = activation_output_rel_error(&w, &q2_gptq, &test_samples).unwrap();
        assert!(
            err_q2_gptq < err_q2_wo,
            "INT2 GPTQ ({err_q2_gptq:.5}) should beat weight-only ({err_q2_wo:.5})"
        );

        // 3. Ternary Hadamard: weight-only vs GPTQ
        let t_wo = TernaryPackedMatrix::quantize(&w, 64, had).unwrap();
        let t_gptq = quantize_ternary_gptq(&w, 64, had, &stats, 0.01).unwrap();
        let err_t_wo = activation_output_rel_error(&w, &t_wo, &test_samples).unwrap();
        let err_t_gptq = activation_output_rel_error(&w, &t_gptq, &test_samples).unwrap();
        assert!(
            err_t_gptq < err_t_wo,
            "Ternary GPTQ ({err_t_gptq:.5}) should beat weight-only ({err_t_wo:.5})"
        );

        // 4. INT4 Q4_0: weight-only vs GPTQ
        let q4_wo = Int4SymGroupMatrix::quantize(&w, 32).unwrap();
        let q4_gptq = quantize_int4_sym_gptq(&w, 32, &stats, 0.01).unwrap();
        let err_q4_wo = activation_output_rel_error(&w, &q4_wo, &test_samples).unwrap();
        let err_q4_gptq = activation_output_rel_error(&w, &q4_gptq, &test_samples).unwrap();
        assert!(
            err_q4_gptq < err_q4_wo,
            "Q4_0 GPTQ ({err_q4_gptq:.5}) should beat weight-only ({err_q4_wo:.5})"
        );

        // 5. Calibrated ECHO beats unweighted ECHO on output activation error!
        let echo_wo =
            EchoCorrectedMatrix::fit(&w, EchoBaseOperator::Int2Asym(q2_gptq.clone()), 6, 0.0, 55)
                .unwrap();
        let echo_cal =
            fit_echo_calibrated(&w, EchoBaseOperator::Int2Asym(q2_gptq), &stats, 6, 0.0, 55)
                .unwrap();
        let err_e_wo = activation_output_rel_error(&w, &echo_wo, &test_samples).unwrap();
        let err_e_cal = activation_output_rel_error(&w, &echo_cal, &test_samples).unwrap();
        assert!(
            err_e_cal < err_e_wo,
            "Calibrated ECHO ({err_e_cal:.5}) should beat unweighted ECHO ({err_e_wo:.5})"
        );
    }

    // ---- Research: Hessian block size / cross-block compensation (VELOCITY experiment) ----

    /// Calibration and held-out activations drawn from ONE generator call (same latent basis and
    /// outlier layout), split into disjoint sample sets. `correlated_activation_samples` draws its
    /// latent basis from `seed`, so two different seeds are two different distributions.
    fn split_activation_draws(
        cols: usize,
        n_cal: usize,
        n_test: usize,
        seed: u64,
    ) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let mut all = correlated_activation_samples(cols, n_cal + n_test, seed);
        let test = all.split_off(n_cal);
        (all, test)
    }

    fn gaussian_weights(rows: usize, cols: usize, seed: u64) -> DenseMatrix {
        let mut rng = DeterministicRng::new(seed);
        let data: Vec<f64> = (0..rows * cols).map(|_| rng.next_normal() * 0.25).collect();
        DenseMatrix::from_flat(rows, cols, data).unwrap()
    }

    /// Mean squared output error `E_x ||(W - Ŵ) x||²` over `samples`, plus `E_x ||W x||²`.
    fn mean_sq_output_error<O: LinearOperator + ?Sized>(
        w: &DenseMatrix,
        op: &O,
        samples: &[Vec<f64>],
    ) -> (f64, f64) {
        let w_hat = op.reconstruct_dense().unwrap();
        let (rows, cols) = (w.rows(), w.cols());
        let diff: Vec<f64> = w
            .as_slice()
            .iter()
            .zip(w_hat.as_slice())
            .map(|(a, b)| a - b)
            .collect();
        let (mut err, mut refe) = (0.0_f64, 0.0_f64);
        for x in samples {
            for r in 0..rows {
                let (mut e, mut y) = (0.0_f64, 0.0_f64);
                for c in 0..cols {
                    e += diff[r * cols + c] * x[c];
                    y += w.as_slice()[r * cols + c] * x[c];
                }
                err += e * e;
                refe += y * y;
            }
        }
        let n = samples.len().max(1) as f64;
        (err / n, refe / n)
    }

    #[derive(Clone, Copy, Debug)]
    enum BlockExpFormat {
        /// INT3 asymmetric, g = 64, no rotation.
        Int3,
        /// INT3 asymmetric, g = 64, randomized Hadamard (block 64).
        Int3Hadamard,
        /// INT4 symmetric Q4_0, g = 32 (the GPTQ entry point has no Hadamard option).
        Int4,
    }

    const BLOCK_EXP_HADAMARD: HadamardSpec = HadamardSpec {
        block_size: 64,
        seed: 0x5EED_0064,
    };

    fn block_exp_hadamard(fmt: BlockExpFormat) -> HadamardSpec {
        match fmt {
            BlockExpFormat::Int3Hadamard => BLOCK_EXP_HADAMARD,
            _ => HadamardSpec::NONE,
        }
    }

    /// GPTQ (stats given) or RTN (stats `None`) held-out mean squared output error.
    fn block_exp_error(
        fmt: BlockExpFormat,
        w: &DenseMatrix,
        stats: Option<&LayerCalibrationStats>,
        test: &[Vec<f64>],
    ) -> (f64, f64) {
        let had = block_exp_hadamard(fmt);
        match (fmt, stats) {
            (BlockExpFormat::Int3 | BlockExpFormat::Int3Hadamard, Some(s)) => {
                mean_sq_output_error(w, &quantize_int3_gptq(w, 64, had, s, 0.01).unwrap(), test)
            }
            (BlockExpFormat::Int3 | BlockExpFormat::Int3Hadamard, None) => {
                mean_sq_output_error(w, &Int3AsymGroupMatrix::quantize(w, 64, had).unwrap(), test)
            }
            (BlockExpFormat::Int4, Some(s)) => {
                mean_sq_output_error(w, &quantize_int4_sym_gptq(w, 32, s, 0.01).unwrap(), test)
            }
            (BlockExpFormat::Int4, None) => {
                mean_sq_output_error(w, &Int4SymGroupMatrix::quantize(w, 32).unwrap(), test)
            }
        }
    }

    fn research_stats(
        samples: &[Vec<f64>],
        block_size: usize,
        hadamard: HadamardSpec,
    ) -> LayerCalibrationStats {
        let cols = samples[0].len();
        let mut acc = LayerCalibrationAccumulator::with_research_block_size(
            "exp", cols, block_size, hadamard,
        )
        .unwrap();
        for x in samples {
            acc.observe(x);
        }
        acc.finalize()
    }

    #[test]
    fn default_hessian_block_size_is_unchanged() {
        // Production calibration memory must never grow silently.
        assert_eq!(DEFAULT_HESSIAN_BLOCK_SIZE, 64);
        let acc = LayerCalibrationAccumulator::new("t", 128, DEFAULT_HESSIAN_BLOCK_SIZE);
        assert_eq!(acc.block_size(), 64);
    }

    #[test]
    fn research_block_size_validation_and_memory_accounting() {
        let had = HadamardSpec::new(64, 1);
        for bs in [64usize, 128, 256, 512, MAX_HESSIAN_BLOCK_SIZE] {
            assert!(
                validate_research_hessian_block_size(bs, had).is_ok(),
                "bs={bs}"
            );
        }
        for bs in [0usize, 32, 96, 192 + 1, MAX_HESSIAN_BLOCK_SIZE + 64] {
            assert!(
                validate_research_hessian_block_size(bs, had).is_err(),
                "bs={bs}"
            );
        }
        // Without rotation any size in range is acceptable.
        assert!(validate_research_hessian_block_size(96, HadamardSpec::NONE).is_ok());
        assert!(validate_research_hessian_block_size(0, HadamardSpec::NONE).is_err());
        assert!(
            LayerCalibrationAccumulator::with_research_block_size("t", 0, 64, had).is_err(),
            "zero columns must be refused"
        );
        assert!(LayerCalibrationAccumulator::with_research_block_size("t", 160, 96, had).is_err());

        // Exact byte formula: 8 · (full · bs² + tail²).
        assert_eq!(
            hessian_storage_bytes(160, 64),
            Some(8 * (2 * 64 * 64 + 32 * 32))
        );
        assert_eq!(hessian_storage_bytes(512, 256), Some(8 * 2 * 256 * 256));
        assert_eq!(hessian_storage_bytes(100, 256), Some(8 * 100 * 100));
        assert_eq!(hessian_storage_bytes(10, 0), None);
        assert_eq!(
            hessian_storage_bytes(usize::MAX, MAX_HESSIAN_BLOCK_SIZE),
            None
        );
        // For cols a multiple of bs the footprint is exactly 8 · cols · bs (linear in bs).
        for bs in [64usize, 128, 256] {
            assert_eq!(
                hessian_storage_bytes(4096, bs),
                Some(8 * 4096 * bs as u64),
                "bs={bs}"
            );
        }
        // The formula matches the allocation actually made by the accumulator.
        for (cols, bs) in [(160usize, 64usize), (320, 256), (512, 128), (100, 256)] {
            let samples = correlated_activation_samples(cols, 4, 5);
            let stats = LayerCalibrationStats::from_samples("t", &samples, bs).unwrap();
            let actual: u64 = stats
                .hessian_blocks
                .iter()
                .map(|b| 8 * b.len() as u64)
                .sum();
            assert_eq!(Some(actual), hessian_storage_bytes(cols, bs), "{cols}/{bs}");
        }
    }

    #[test]
    fn wide_hessian_blocks_contain_default_blocks_exactly() {
        // Block-diagonal statistics at bs = 256 must contain the bs = 64 blocks as their
        // diagonal sub-blocks (same samples, same normalization); only off-diagonal coupling is
        // added. Tolerance: summation order is identical, so equality is exact up to 1e-12.
        let cols = 320;
        let samples = correlated_activation_samples(cols, 64, 77);
        let small = LayerCalibrationStats::from_samples("t", &samples, 64).unwrap();
        let wide = research_stats(&samples, 256, BLOCK_EXP_HADAMARD);
        assert_eq!(wide.hessian_blocks.len(), 2);
        assert_eq!(small.input_rms, wide.input_rms);
        for (b, hs) in small.hessian_blocks.iter().enumerate() {
            let start = b * 64;
            let wb = start / 256;
            let off = start - wb * 256;
            let n_wide = (cols - wb * 256).min(256);
            let hw = &wide.hessian_blocks[wb];
            for i in 0..64 {
                for j in 0..64 {
                    let a = hs[i * 64 + j];
                    let c = hw[(off + i) * n_wide + off + j];
                    assert!((a - c).abs() <= 1e-12 * a.abs().max(1.0), "b={b} {i},{j}");
                }
            }
        }
    }

    #[test]
    fn research_block_size_gptq_is_deterministic() {
        let w = gaussian_weights(16, 256, 3);
        let (cal, test) = split_activation_draws(256, 256, 32, 41);
        let stats = research_stats(&cal, 128, BLOCK_EXP_HADAMARD);
        let a = quantize_int3_gptq(&w, 64, BLOCK_EXP_HADAMARD, &stats, 0.01).unwrap();
        let b = quantize_int3_gptq(&w, 64, BLOCK_EXP_HADAMARD, &stats, 0.01).unwrap();
        assert_eq!(
            a.reconstruct_dense().unwrap().as_slice(),
            b.reconstruct_dense().unwrap().as_slice()
        );
        assert_eq!(a.matvec(&test[0]).unwrap(), b.matvec(&test[0]).unwrap());
        // Same packed size as the default block size: the block size is calibration-only.
        let s64 = LayerCalibrationStats::from_samples("t", &cal, 64).unwrap();
        let c = quantize_int3_gptq(&w, 64, BLOCK_EXP_HADAMARD, &s64, 0.01).unwrap();
        assert_eq!(
            a.storage_breakdown().total_bytes(),
            c.storage_breakdown().total_bytes()
        );
    }

    #[test]
    fn larger_hessian_blocks_reduce_held_out_output_error() {
        // Fixed fixture: 32 × 256 Gaussian weights (seed 11), 2048 calibration + 256 held-out
        // activations from one `correlated_activation_samples` draw (seed 1011).
        // Measured (see research/VELOCITY_GPTQ_BLOCK_EXPERIMENT.md) the 64 → 256 gain on this
        // fixture is far above the asserted margin; the margin only guards the direction and a
        // minimum effect size so that harmless float-order changes cannot flip the test.
        let w = gaussian_weights(32, 256, 11);
        let (cal, test) = split_activation_draws(256, 2048, 256, 1011);
        for fmt in [
            BlockExpFormat::Int3,
            BlockExpFormat::Int3Hadamard,
            BlockExpFormat::Int4,
        ] {
            let had = block_exp_hadamard(fmt);
            let e64 = block_exp_error(fmt, &w, Some(&research_stats(&cal, 64, had)), &test).0;
            let e256 = block_exp_error(fmt, &w, Some(&research_stats(&cal, 256, had)), &test).0;
            let rtn = block_exp_error(fmt, &w, None, &test).0;
            assert!(e64 < rtn, "{fmt:?}: GPTQ-64 {e64} must beat RTN {rtn}");
            assert!(
                e256 < 0.95 * e64,
                "{fmt:?}: block 256 ({e256:.6}) should beat block 64 ({e64:.6}) by ≥ 5 %"
            );
        }
    }

    /// Controlled comparison table for research/VELOCITY_GPTQ_BLOCK_EXPERIMENT.md.
    /// Run: `cargo test -p qml-quant --release -- --ignored --nocapture gptq_block_size_experiment`
    #[test]
    #[ignore = "research experiment; prints the block-size comparison table"]
    fn gptq_block_size_experiment() {
        use std::time::Instant;
        let rows = 64;
        let cols = 512;
        let n_test = 512;
        let seeds = [11u64, 12, 13];
        let blocks = [64usize, 128, 256, 512];
        let formats = [
            BlockExpFormat::Int3,
            BlockExpFormat::Int3Hadamard,
            BlockExpFormat::Int4,
        ];
        println!("rows={rows} cols={cols} n_test={n_test} seeds={seeds:?} damp=0.01");
        println!(
            "weights: N(0, 0.25²) seed s; activations: correlated_activation_samples seed 1000+s"
        );
        for n_cal in [512usize, 4096] {
            println!("\n## n_cal = {n_cal} (in-distribution held-out)");
            println!(
                "| format | RTN | {} |",
                blocks.map(|b| format!("bs {b}")).join(" | ")
            );
            for fmt in formats {
                let had = block_exp_hadamard(fmt);
                let mut rtn_rel = Vec::new();
                let mut rel = vec![Vec::new(); blocks.len()];
                let mut wins = vec![0usize; blocks.len()];
                for &s in &seeds {
                    let w = gaussian_weights(rows, cols, s);
                    let (cal, test) = split_activation_draws(cols, n_cal, n_test, 1000 + s);
                    let (e_rtn, y) = block_exp_error(fmt, &w, None, &test);
                    rtn_rel.push(e_rtn / y);
                    let mut e_base = 0.0;
                    for (k, &bs) in blocks.iter().enumerate() {
                        let st = research_stats(&cal, bs, had);
                        let (e, y) = block_exp_error(fmt, &w, Some(&st), &test);
                        if k == 0 {
                            e_base = e;
                        }
                        if e < e_base {
                            wins[k] += 1;
                        }
                        rel[k].push(e / y);
                    }
                }
                let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
                let base = mean(&rel[0]);
                let cells: Vec<String> = rel
                    .iter()
                    .zip(&wins)
                    .enumerate()
                    .map(|(k, (v, &wn))| {
                        let m = mean(v);
                        if k == 0 {
                            format!("{m:.5}")
                        } else {
                            format!(
                                "{m:.5} ({:+.1} %, {wn}/{})",
                                100.0 * (m / base - 1.0),
                                seeds.len()
                            )
                        }
                    })
                    .collect();
                println!(
                    "| {fmt:?} | {:.5} | {} |",
                    mean(&rtn_rel),
                    cells.join(" | ")
                );
            }
        }

        // Distribution shift: calibrate on one latent basis, evaluate on another.
        println!("\n## distribution shift: cal seed 1000+s, test seed 5000+s (n_cal = 4096)");
        for fmt in formats {
            let had = block_exp_hadamard(fmt);
            let mut cells = Vec::new();
            let mut rtn = 0.0;
            for &bs in &blocks {
                let mut acc = 0.0;
                for &s in &seeds {
                    let w = gaussian_weights(rows, cols, s);
                    let cal = correlated_activation_samples(cols, 4096, 1000 + s);
                    let test = correlated_activation_samples(cols, n_test, 5000 + s);
                    if bs == blocks[0] {
                        let (e, y) = block_exp_error(fmt, &w, None, &test);
                        rtn += e / y / seeds.len() as f64;
                    }
                    let (e, y) =
                        block_exp_error(fmt, &w, Some(&research_stats(&cal, bs, had)), &test);
                    acc += e / y / seeds.len() as f64;
                }
                cells.push(format!("{acc:.5}"));
            }
            println!("| {fmt:?} | {rtn:.5} | {} |", cells.join(" | "));
        }

        // Negative control: i.i.d. N(0, 1) activations (H ≈ 2I, no cross-column correlation).
        // Larger blocks should give no systematic gain here.
        println!("\n## negative control: i.i.d. N(0,1) activations (n_cal = 4096)");
        for fmt in formats {
            let had = block_exp_hadamard(fmt);
            let mut cells = Vec::new();
            let mut rtn = 0.0;
            for &bs in &blocks {
                let mut acc = 0.0;
                for &s in &seeds {
                    let w = gaussian_weights(rows, cols, s);
                    let mut rng = DeterministicRng::new(9000 + s);
                    let mut draw = |n: usize| -> Vec<Vec<f64>> {
                        (0..n)
                            .map(|_| (0..cols).map(|_| rng.next_normal()).collect())
                            .collect()
                    };
                    let cal = draw(4096);
                    let test = draw(n_test);
                    if bs == blocks[0] {
                        let (e, y) = block_exp_error(fmt, &w, None, &test);
                        rtn += e / y / seeds.len() as f64;
                    }
                    let (e, y) =
                        block_exp_error(fmt, &w, Some(&research_stats(&cal, bs, had)), &test);
                    acc += e / y / seeds.len() as f64;
                }
                cells.push(format!("{acc:.5}"));
            }
            println!("| {fmt:?} | {rtn:.5} | {} |", cells.join(" | "));
        }

        // Cost: Hessian memory and wall-clock (single seed, n_cal = 4096, median of 3).
        println!("\n## cost (cols = {cols}, rows = {rows}, n_cal = 4096, median of 3 runs)");
        println!("| bs | H bytes (f64) | accumulate ms | INT3-Had GPTQ ms | INT4 GPTQ ms |");
        let w = gaussian_weights(rows, cols, 11);
        let (cal, _) = split_activation_draws(cols, 4096, 0, 1011);
        let median = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        for &bs in &blocks {
            let mut t_acc = Vec::new();
            let mut t_q3 = Vec::new();
            let mut t_q4 = Vec::new();
            let mut st = None;
            for _ in 0..3 {
                let t0 = Instant::now();
                let s = research_stats(&cal, bs, BLOCK_EXP_HADAMARD);
                t_acc.push(t0.elapsed().as_secs_f64() * 1e3);
                let t0 = Instant::now();
                let _ = quantize_int3_gptq(&w, 64, BLOCK_EXP_HADAMARD, &s, 0.01).unwrap();
                t_q3.push(t0.elapsed().as_secs_f64() * 1e3);
                let t0 = Instant::now();
                let _ = quantize_int4_sym_gptq(&w, 32, &s, 0.01).unwrap();
                t_q4.push(t0.elapsed().as_secs_f64() * 1e3);
                st = Some(s);
            }
            let bytes: usize = st.unwrap().hessian_blocks.iter().map(|b| b.len() * 8).sum();
            println!(
                "| {bs} | {bytes} | {:.1} | {:.1} | {:.1} |",
                median(t_acc),
                median(t_q3),
                median(t_q4)
            );
        }

        // Projected Hessian RAM for one dense decoder layer (four input streams:
        // attention-in h, o_proj-in h, mlp-in h, down-in i), f64, illustrative dimensions.
        println!("\n## projected Hessian RAM per decoder layer (f64; streams h, h, h, i)");
        for (label, h, i) in [
            ("h=2048,i=8192", 2048usize, 8192usize),
            ("h=4096,i=14336", 4096, 14336),
        ] {
            let cells: Vec<String> = [64usize, 128, 256, 1024]
                .iter()
                .map(|&bs| {
                    let b = 3 * hessian_storage_bytes(h, bs).unwrap()
                        + hessian_storage_bytes(i, bs).unwrap();
                    format!("bs {bs}: {:.1} MiB", b as f64 / (1024.0 * 1024.0))
                })
                .collect();
            println!("| {label} | {} |", cells.join(" | "));
        }
    }
}

#[cfg(test)]
mod aegis_calibration_tests {
    use super::*;
    #[test]
    fn verified_calibration_roundtrip_and_invalid_dimensions() {
        let temp = qml_core::publication::stage(std::path::Path::new("test-cache")).unwrap();
        let path = temp.path().to_owned();
        drop(temp);
        let stats = LayerCalibrationStats::from_samples("w", &[vec![1.0, 2.0, 3.0]], 2).unwrap();
        let mut p = ModelCalibrationProfile {
            model_id: "synthetic".into(),
            calibration_tokens: 1,
            block_size: 2,
            layers: BTreeMap::from([("w".into(), stats)]),
        };
        let id = qml_core::sha256_hex(b"identity");
        p.save_verified(&path, &id).unwrap();
        assert_eq!(
            p,
            ModelCalibrationProfile::load_verified(&path, &id).unwrap()
        );
        assert!(ModelCalibrationProfile::load_from_file(&path).is_err());
        assert!(
            ModelCalibrationProfile::load_verified(&path, &qml_core::sha256_hex(b"changed data"))
                .is_err()
        );
        p.layers.get_mut("w").unwrap().hessian_blocks[0].pop();
        assert!(p.validate_cache().is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn sharded_calibration_directory_merges_and_validates() {
        let dir = std::env::temp_dir().join("qml_test_cal_shards");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let s1 =
            LayerCalibrationStats::from_samples("layer0.q", &[vec![1.0, 2.0, 3.0]], 2).unwrap();
        let s2 =
            LayerCalibrationStats::from_samples("layer1.k", &[vec![4.0, 5.0, 6.0]], 2).unwrap();
        let p1 = ModelCalibrationProfile {
            model_id: "synth".into(),
            calibration_tokens: 1,
            block_size: 2,
            layers: BTreeMap::from([("layer0.q".into(), s1)]),
        };
        let p2 = ModelCalibrationProfile {
            model_id: "synth".into(),
            calibration_tokens: 2,
            block_size: 2,
            layers: BTreeMap::from([("layer1.k".into(), s2)]),
        };
        let id = qml_core::sha256_hex(b"shard-test");
        p1.save_verified(&dir.join("a.qcal"), &id).unwrap();
        p2.save_verified(&dir.join("b.qcal"), &id).unwrap();
        let merged = ModelCalibrationProfile::load_sharded_dir(&dir).unwrap();
        assert_eq!(merged.calibration_tokens, 2);
        assert_eq!(merged.layers.len(), 2);
        assert!(merged.get("layer0.q").is_some());
        assert!(merged.get("layer1.k").is_some());
        // A tensor duplicated across shards is ambiguous and must be refused.
        p1.save_verified(&dir.join("c.qcal"), &id).unwrap();
        let err = ModelCalibrationProfile::load_sharded_dir(&dir).unwrap_err();
        assert!(err.to_string().contains("duplicate"), "{err}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
    fn sharding_fixture() -> ModelCalibrationProfile {
        let mut layers = BTreeMap::new();
        for i in 0..6 {
            let name = format!("model.layers.{i}.mlp.down_proj.weight");
            let row: Vec<f64> = (0..128)
                .map(|j| ((i * 131 + j) % 17) as f64 - 8.0)
                .collect();
            let stats =
                LayerCalibrationStats::from_samples(&name, &[row.clone(), row], 16).unwrap();
            layers.insert(name, stats);
        }
        ModelCalibrationProfile {
            model_id: "synthetic-moe".into(),
            calibration_tokens: 2,
            block_size: 16,
            layers,
        }
    }

    #[test]
    fn verified_shard_set_round_trips_across_multiple_shards() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("_cal_profile.qcal.d");
        let p = sharding_fixture();
        let id = qml_core::sha256_hex(b"sharded identity");
        p.save_sharded_verified(&dir, &id, 20_000).unwrap();
        let shards = std::fs::read_dir(&dir)
            .unwrap()
            .filter(|e| {
                e.as_ref()
                    .unwrap()
                    .file_name()
                    .to_string_lossy()
                    .ends_with(".qcal")
            })
            .count();
        assert!(
            shards >= 2,
            "expected an actual split, got {shards} shard(s)"
        );
        // Values are persisted as f32, so compare against a single-envelope round trip.
        let single = tmp.path().join("reference.qcal");
        p.save_verified(&single, &id).unwrap();
        let reference = ModelCalibrationProfile::load_verified(&single, &id).unwrap();
        let sharded = ModelCalibrationProfile::load_sharded_verified(&dir, &id).unwrap();
        assert!(
            reference == sharded,
            "sharded set differs from single-envelope round trip"
        );
        // Never overwrite an existing set.
        assert!(p.save_sharded_verified(&dir, &id, 20_000).is_err());
        // No staging directories are left behind.
        let leftovers = std::fs::read_dir(tmp.path())
            .unwrap()
            .filter(|e| {
                e.as_ref()
                    .unwrap()
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".qml-qcalset-")
            })
            .count();
        assert_eq!(leftovers, 0);
    }

    #[test]
    fn shard_set_rejects_stale_identity_missing_manifest_tamper_and_missing_shard() {
        let tmp = tempfile::tempdir().unwrap();
        let p = sharding_fixture();
        let id = qml_core::sha256_hex(b"sharded identity");
        let dir = tmp.path().join("set");
        p.save_sharded_verified(&dir, &id, 20_000).unwrap();
        assert!(
            ModelCalibrationProfile::load_sharded_verified(&dir, &qml_core::sha256_hex(b"other"))
                .is_err(),
            "stale identity must not be reused"
        );

        let tampered = tmp.path().join("tampered");
        p.save_sharded_verified(&tampered, &id, 20_000).unwrap();
        let shard = tampered.join("shard-00001.qcal");
        let mut bytes = std::fs::read(&shard).unwrap();
        let mid = bytes.len() / 2;
        bytes[mid] ^= 0x40;
        std::fs::write(&shard, bytes).unwrap();
        assert!(ModelCalibrationProfile::load_sharded_verified(&tampered, &id).is_err());

        let missing = tmp.path().join("missing");
        p.save_sharded_verified(&missing, &id, 20_000).unwrap();
        std::fs::remove_file(missing.join("shard-00000.qcal")).unwrap();
        assert!(ModelCalibrationProfile::load_sharded_verified(&missing, &id).is_err());

        let incomplete = tmp.path().join("incomplete");
        p.save_sharded_verified(&incomplete, &id, 20_000).unwrap();
        std::fs::remove_file(incomplete.join(CALIBRATION_SET_MANIFEST)).unwrap();
        let err = ModelCalibrationProfile::load_sharded_verified(&incomplete, &id).unwrap_err();
        assert!(err.to_string().contains("incomplete"));
    }

    #[test]
    fn auto_persistence_selects_single_file_under_budget() {
        let tmp = tempfile::tempdir().unwrap();
        let p = sharding_fixture();
        let id = qml_core::sha256_hex(b"auto identity");
        let single = tmp.path().join("_cal_profile.qcal");
        let dir = tmp.path().join("_cal_profile.qcal.d");
        assert!(p.estimated_cache_bytes() < qml_core::cache::MAX_CACHE_BYTES);
        assert!(!p.save_auto_verified(&single, &dir, &id).unwrap());
        assert!(single.is_file() && !dir.exists());
        // The estimate is an upper bound of the real payload.
        let on_disk = std::fs::metadata(&single).unwrap().len();
        assert!(
            on_disk <= p.estimated_cache_bytes() + 256,
            "{on_disk} > estimate"
        );
        let loaded = ModelCalibrationProfile::load_verified(&single, &id).unwrap();
        assert_eq!(loaded.layers.len(), p.layers.len());
        assert_eq!(loaded.block_size, p.block_size);
    }

    #[test]
    fn hessian_quadratic_rel_error_identity_and_anisotropic_checks() {
        let orig = DenseMatrix::from_flat(
            4,
            8,
            (0..32)
                .map(|i| ((i % 7) as f64 - 3.0) * 0.25 + 0.1)
                .collect(),
        )
        .unwrap();
        let mut approx_data = orig.as_slice().to_vec();
        let mut perturb_b0 = orig.as_slice().to_vec();
        let mut perturb_b1 = orig.as_slice().to_vec();
        for r in 0..4 {
            approx_data[r * 8] += 0.2;
            perturb_b0[r * 8] += 0.2;
            perturb_b1[r * 8 + 4] += 0.2;
        }
        let approx = DenseMatrix::from_flat(4, 8, approx_data).unwrap();
        let a_b0 = DenseMatrix::from_flat(4, 8, perturb_b0).unwrap();
        let a_b1 = DenseMatrix::from_flat(4, 8, perturb_b1).unwrap();

        let mut id4 = vec![0.0_f64; 16];
        for i in 0..4 {
            id4[i * 4 + i] = 1.0;
        }
        let frob = super::unweighted_frobenius_rel_error(&orig, &approx);
        let h_id = hessian_quadratic_rel_error(&orig, &approx, &[id4.clone(), id4.clone()], 4);
        assert!(
            (frob - h_id).abs() < 1e-12,
            "identity H must match Frobenius error: frob={frob} h_id={h_id}"
        );
        let h_empty = hessian_quadratic_rel_error(&orig, &approx, &[], 4);
        assert!((frob - h_empty).abs() < 1e-12);

        let h_high: Vec<f64> = id4.iter().map(|&v| v * 100.0).collect();
        let h_low: Vec<f64> = id4.iter().map(|&v| v * 0.01).collect();
        let err_b0 = hessian_quadratic_rel_error(&orig, &a_b0, &[h_high.clone(), h_low.clone()], 4);
        let err_b1 = hessian_quadratic_rel_error(&orig, &a_b1, &[h_high, h_low], 4);
        assert!(
            err_b0 > err_b1 * 50.0,
            "anisotropic H must weight high-variance block quadratically: b0={err_b0} b1={err_b1}"
        );

        let samples = vec![
            vec![1.5, -0.8, 0.4, 2.0],
            vec![-0.5, 1.2, 1.1, -0.7],
            vec![0.9, 0.3, -1.4, 0.6],
        ];
        let orig4 = DenseMatrix::from_flat(4, 4, orig.as_slice()[..16].to_vec()).unwrap();
        let mut app4_d = orig4.as_slice().to_vec();
        app4_d[0] += 0.15;
        app4_d[7] -= 0.12;
        let app4 = DenseMatrix::from_flat(4, 4, app4_d).unwrap();
        let cal = LayerCalibrationStats::from_samples("test", &samples, 4).unwrap();
        let exact_h = hessian_quadratic_rel_error(&orig4, &app4, &cal.hessian_blocks, 4);
        let mut err_sq = 0.0_f64;
        let mut ref_sq = 0.0_f64;
        for s in &samples {
            let y0 = orig4.matvec(s).unwrap();
            let y1 = app4.matvec(s).unwrap();
            for (a, b) in y0.iter().zip(&y1) {
                err_sq += (a - b) * (a - b);
                ref_sq += a * a;
            }
        }
        let exact_out = (err_sq / ref_sq).sqrt();
        assert!(
            (exact_h - exact_out).abs() < 1e-12,
            "single-block H must equal exact output rel error: exact_h={exact_h} exact_out={exact_out}"
        );
    }

    #[test]
    fn condition_aware_shrinkage_stabilizes_ill_conditioned_gptq() {
        let cols = 64usize;
        let rows = 32usize;
        let mut samples = Vec::with_capacity(64);
        let mut rng = DeterministicRng::new(909);
        for s in 0..64 {
            let mut x = vec![0.0_f64; cols];
            for (c, v) in x.iter_mut().enumerate() {
                let scale = if c < 4 { 1e4 } else { 1.0 };
                let corr = if c < 8 && s % 2 == 0 {
                    0.5 * scale
                } else {
                    0.0
                };
                *v = rng.next_normal() * scale + corr;
            }
            samples.push(x);
        }
        let cal = LayerCalibrationStats::from_samples("adv.proj.weight", &samples, 64).unwrap();
        let h_diag_max = (0..cols)
            .map(|i| cal.hessian_blocks[0][i * cols + i])
            .fold(0.0_f64, f64::max);
        let h_diag_min = (0..cols)
            .map(|i| cal.hessian_blocks[0][i * cols + i])
            .fold(f64::INFINITY, f64::min)
            .max(1e-12);
        let kappa = h_diag_max / h_diag_min;
        assert!(
            kappa > 1e7,
            "expected >=1e7 condition number, got {kappa:.2e}"
        );

        let mut w_data = vec![0.0_f64; rows * cols];
        for v in &mut w_data {
            *v = rng.next_normal() * 0.1;
        }
        let orig = DenseMatrix::from_flat(rows, cols, w_data).unwrap();
        let had = HadamardSpec::new(0, 0);
        let q3 = quantize_int3_gptq(&orig, 32, had, &cal, 0.01).unwrap();
        let q2 = quantize_int2_gptq(&orig, 32, had, &cal, 0.01).unwrap();
        let err3 = activation_output_rel_error(&orig, &q3, &samples).unwrap();
        let err2 = activation_output_rel_error(&orig, &q2, &samples).unwrap();
        assert!(
            err3.is_finite() && err3 < 0.35,
            "ill-conditioned INT3 err3={err3}"
        );
        assert!(
            err2.is_finite() && err2 < 0.65,
            "ill-conditioned INT2 err2={err2}"
        );
    }

    #[test]
    fn gptq_and_vq_calibrated_chunked_equal_whole_matrix() {
        let rows = 16usize;
        let cols = 128usize;
        let mut rng = DeterministicRng::new(31415);
        let data: Vec<f64> = (0..rows * cols).map(|_| rng.next_normal() * 0.1).collect();
        let full = DenseMatrix::from_flat(rows, cols, data).unwrap();
        let samples: Vec<Vec<f64>> = (0..8)
            .map(|_| (0..cols).map(|_| rng.next_normal()).collect())
            .collect();
        let cal = LayerCalibrationStats::from_samples("chunked.weight", &samples, 64).unwrap();
        let had = HadamardSpec::new(64, 777);
        let read_chunk = |s: usize, n: usize| -> Result<DenseMatrix, MatrixError> {
            DenseMatrix::from_flat(n, cols, full.as_slice()[s * cols..(s + n) * cols].to_vec())
        };

        let q3_full = quantize_int3_gptq(&full, 128, had, &cal, 0.01).unwrap();
        let q3_chunk = crate::quantize_from_row_chunks(
            rows,
            5,
            read_chunk,
            |c| quantize_int3_gptq(c, 128, had, &cal, 0.01),
            |cs| crate::Int3AsymGroupMatrix::from_row_chunks(rows, cols, 128, had, cs),
        )
        .unwrap();
        assert_eq!(q3_full, q3_chunk);

        let vq_full = fit_vq_calibrated(&full, 8, 64, 1, 64, had, &cal, 555).unwrap();
        let vq_chunk =
            fit_vq_calibrated_chunked(rows, cols, 8, 64, 1, 64, had, &cal, 555, 5, read_chunk)
                .unwrap();
        assert_eq!(vq_full, vq_chunk);
    }
}
