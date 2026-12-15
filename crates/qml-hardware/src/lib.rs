//! Host Hardware Observatory & Experimental WGPU Compute Backend (`qml-hardware`).
//!
//! Provides cross-platform CPU/SIMD/RAM telemetry, WGPU GPU adapter discovery,
//! resource preset calculation, and a validated WGSL compute shader matrix-vector
//! multiplication prototype (`y = A * x`) with graceful CPU fallback when no
//! GPU adapter is available (such as on headless CI runners).

pub mod gpu_full;

pub use gpu_full::{
    GPU_PREFILL_CHUNK_SIZE, GpuFullConfig, GpuFullLayerSpec, GpuFullModel, GpuFullOperator,
    GpuKvCache, GpuKvMode,
};

use qml_core::{DenseMatrix, MatrixError};
use qml_quant::{
    Bf16Matrix, Fp16Matrix, HadamardSpec, Int2AsymGroupMatrix, Int3AsymGroupMatrix,
    Int4AsymGroupMatrix, Int4SymGroupMatrix, Int8SymMatrix, LinearOperator, QuantizedFactor,
    TernaryPackedMatrix, VectorQuantMatrix, apply_hadamard_forward,
};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::sync::{Arc, Mutex};
use sysinfo::System;

/// Summary of host CPU, SIMD, memory, and discovered GPU adapters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareReport {
    pub os: String,
    pub arch: String,
    pub cpu_brand: String,
    pub logical_cores: usize,
    pub simd_features: Vec<String>,
    pub total_ram_bytes: u64,
    pub available_ram_bytes: u64,
    pub gpus: Vec<GpuAdapterInfo>,
    pub recommended_backend: String,
}

/// Lightweight host RAM sample suitable for repeated experiment snapshots.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemMemorySnapshot {
    pub total_ram_bytes: u64,
    pub available_ram_bytes: u64,
}

/// Metadata for a discovered WGPU graphics/compute adapter.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuAdapterInfo {
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: String,
    pub backend: String,
    pub driver: String,
    pub driver_info: String,
    pub max_buffer_size: u64,
    pub max_storage_buffer_binding_size: u32,
    pub max_compute_workgroup_size_x: u32,
}

/// Resource budget preset derived from host hardware.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ResourcePreset {
    Conservative,
    Balanced,
    Performance,
}

/// Concrete RAM and thread limits computed from a [`ResourcePreset`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResourceBudgetPlan {
    pub preset: ResourcePreset,
    pub ram_budget_bytes: u64,
    pub max_threads: usize,
    pub prefer_gpu_compute: bool,
}

impl ResourcePreset {
    pub fn label(self) -> &'static str {
        match self {
            Self::Conservative => "Conservative (25% RAM, 50% CPU)",
            Self::Balanced => "Balanced (50% RAM, 75% CPU)",
            Self::Performance => "Performance (75% RAM, 100% CPU)",
        }
    }

    pub fn plan(self, hw: &HardwareReport) -> ResourceBudgetPlan {
        let (ram_frac, cpu_frac) = match self {
            Self::Conservative => (0.25, 0.50),
            Self::Balanced => (0.50, 0.75),
            Self::Performance => (0.75, 1.00),
        };
        let ram_budget_bytes = ((hw.total_ram_bytes as f64) * ram_frac) as u64;
        let max_threads = ((hw.logical_cores as f64) * cpu_frac).round().max(1.0) as usize;
        let prefer_gpu_compute = !hw.gpus.is_empty();
        ResourceBudgetPlan {
            preset: self,
            ram_budget_bytes: ram_budget_bytes.max(512 * 1024 * 1024),
            max_threads,
            prefer_gpu_compute,
        }
    }
}

/// Detect x86/x86_64 CPU SIMD instruction sets safely at runtime.
pub fn detect_cpu_simd_features() -> Vec<String> {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let mut features = Vec::new();
        if std::arch::is_x86_feature_detected!("sse4.2") {
            features.push("SSE4.2".to_owned());
        }
        if std::arch::is_x86_feature_detected!("avx") {
            features.push("AVX".to_owned());
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            features.push("AVX2".to_owned());
        }
        if std::arch::is_x86_feature_detected!("fma") {
            features.push("FMA".to_owned());
        }
        if std::arch::is_x86_feature_detected!("f16c") {
            features.push("F16C".to_owned());
        }
        if std::arch::is_x86_feature_detected!("avx512f") {
            features.push("AVX-512F".to_owned());
        }
        features
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        Vec::new()
    }
}

/// Enumerate all available WGPU adapters without panicking on headless hosts.
pub fn discover_gpu_adapters() -> Vec<GpuAdapterInfo> {
    let instance = wgpu::Instance::default();
    let mut out = Vec::new();
    for adapter in instance.enumerate_adapters(wgpu::Backends::all()) {
        let info = adapter.get_info();
        let limits = adapter.limits();
        out.push(GpuAdapterInfo {
            name: info.name,
            vendor_id: info.vendor,
            device_id: info.device,
            device_type: format!("{:?}", info.device_type),
            backend: format!("{:?}", info.backend),
            driver: info.driver,
            driver_info: info.driver_info,
            max_buffer_size: limits.max_buffer_size,
            max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
            max_compute_workgroup_size_x: limits.max_compute_workgroup_size_x,
        });
    }
    // Deduplicate adapters by (name, backend) and prefer DiscreteGpu first.
    out.sort_by(|a, b| {
        let rank = |t: &str| match t {
            "DiscreteGpu" => 0,
            "IntegratedGpu" => 1,
            "VirtualGpu" => 2,
            _ => 3,
        };
        rank(&a.device_type)
            .cmp(&rank(&b.device_type))
            .then_with(|| a.name.cmp(&b.name))
            .then_with(|| a.backend.cmp(&b.backend))
    });
    out
}

/// Sample host RAM without enumerating GPU adapters or collecting unrelated hardware metadata.
pub fn sample_system_memory() -> SystemMemorySnapshot {
    let mut sys = System::new();
    sys.refresh_memory();
    SystemMemorySnapshot {
        total_ram_bytes: sys.total_memory(),
        available_ram_bytes: sys.available_memory(),
    }
}

/// Collect a complete host hardware and GPU telemetry snapshot.
pub fn probe_hardware() -> HardwareReport {
    let mut sys = System::new();
    sys.refresh_memory();
    sys.refresh_cpu_list(sysinfo::CpuRefreshKind::nothing());

    let cpu_brand = sys
        .cpus()
        .first()
        .map(|c| c.brand().trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| format!("{} processor", std::env::consts::ARCH));
    let logical_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or_else(|_| sys.cpus().len().max(1));

    let gpus = discover_gpu_adapters();
    let recommended_backend =
        if let Some(discrete) = gpus.iter().find(|g| g.device_type == "DiscreteGpu") {
            format!(
                "WGPU Compute ({} / {}) + Rayon CPU",
                discrete.name, discrete.backend
            )
        } else if let Some(hw) = gpus
            .iter()
            .find(|g| matches!(g.device_type.as_str(), "IntegratedGpu" | "VirtualGpu"))
        {
            format!("WGPU Compute ({} / {}) + Rayon CPU", hw.name, hw.backend)
        } else {
            "Rayon Multi-Threaded CPU (100% safe Rust)".to_owned()
        };

    HardwareReport {
        os: std::env::consts::OS.to_owned(),
        arch: std::env::consts::ARCH.to_owned(),
        cpu_brand,
        logical_cores,
        simd_features: detect_cpu_simd_features(),
        total_ram_bytes: sys.total_memory(),
        available_ram_bytes: sys.available_memory(),
        gpus,
        recommended_backend,
    }
}

/// Errors returned by the experimental WGPU compute engine.
#[derive(Debug)]
pub enum GpuComputeError {
    NoAdapterAvailable,
    InvalidStorageBufferSize { bytes: u64, limit: u64 },
    DeviceRequestFailed(String),
    Matrix(MatrixError),
    BufferMapFailed(String),
    DimensionExceedsScratch { dim: usize, max_dim: usize },
}

impl fmt::Display for GpuComputeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidStorageBufferSize { bytes, limit } => write!(
                f,
                "GPU storage buffer size {bytes} exceeds usable device limit {limit}, or is zero/overflowed"
            ),
            Self::NoAdapterAvailable => write!(f, "no WGPU compute adapter available on this host"),
            Self::DeviceRequestFailed(msg) => write!(f, "WGPU device request failed: {msg}"),
            Self::Matrix(err) => write!(f, "matrix error: {err}"),
            Self::BufferMapFailed(msg) => write!(f, "WGPU buffer readback failed: {msg}"),
            Self::DimensionExceedsScratch { dim, max_dim } => write!(
                f,
                "dimension {dim} exceeds preallocated GPU scratch capacity {max_dim}"
            ),
        }
    }
}

fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

fn lcm_usize(a: usize, b: usize) -> usize {
    (a / gcd_usize(a, b)).saturating_mul(b)
}

fn validate_storage_buffer_bytes(
    bytes: Option<u64>,
    binding_limit: u64,
    buffer_limit: u64,
) -> Result<(), GpuComputeError> {
    let limit = binding_limit.min(buffer_limit);
    match bytes {
        Some(bytes) if bytes > 0 && bytes <= limit => Ok(()),
        bytes => Err(GpuComputeError::InvalidStorageBufferSize {
            bytes: bytes.unwrap_or(u64::MAX),
            limit,
        }),
    }
}

impl std::error::Error for GpuComputeError {}

impl From<MatrixError> for GpuComputeError {
    fn from(value: MatrixError) -> Self {
        Self::Matrix(value)
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MatvecUniforms {
    rows: u32,
    cols: u32,
    group_size: u32,
    group_shift: u32,
}

#[inline]
fn group_shift_for(group_size: u32) -> u32 {
    if group_size > 0 && group_size.is_power_of_two() {
        group_size.trailing_zeros()
    } else {
        0
    }
}

/// Warp-cooperative coalesced Dense FP32 matvec (`@workgroup_size(32, 8)` -> 8 rows/WG, 32 lanes/row).
const MATVEC_WGSL: &str = r#"
struct Dims {
    rows: u32,
    cols: u32,
    group_size: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> matrix: array<f32>;
@group(0) @binding(2) var<storage, read> vector: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

var<workgroup> sh: array<f32, 256>;

@compute @workgroup_size(32, 8)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lane = lid.x;
    let row = wid.x * 8u + lid.y;
    var acc: f32 = 0.0;
    if (row < dims.rows) {
        let base = row * dims.cols;
        var c = lane;
        while (c < dims.cols) {
            acc = acc + matrix[base + c] * vector[c];
            c = c + 32u;
        }
    }
    let sb = lid.y * 32u;
    sh[sb + lane] = acc;
    workgroupBarrier();
    if (lane < 16u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 16u]; }
    workgroupBarrier();
    if (lane < 8u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 8u]; }
    workgroupBarrier();
    if (lane < 4u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 2u]; }
    workgroupBarrier();
    if (lane == 0u && row < dims.rows) {
        output[row] = sh[sb] + sh[sb + 1u];
    }
}
"#;

/// Warp-cooperative coalesced `INT8_SYM` matvec (`@workgroup_size(32, 8)`).
const MATVEC_INT8_WGSL: &str = r#"
struct Dims {
    rows: u32,
    cols: u32,
    group_size: u32,
    group_shift: u32,
};

@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> codes_packed: array<u32>;
@group(0) @binding(2) var<storage, read> scales_packed: array<u32>;
@group(0) @binding(3) var<storage, read> vector: array<f32>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;

var<workgroup> sh: array<f32, 256>;

fn decode_f16_scale(g: u32) -> f32 {
    let pair = unpack2x16float(scales_packed[g >> 1u]);
    return select(pair.x, pair.y, (g & 1u) != 0u);
}

@compute @workgroup_size(32, 8)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lane = lid.x;
    let row = wid.x * 8u + lid.y;
    var acc: f32 = 0.0;
    if (row < dims.rows) {
        let cols = dims.cols;
        let gsize = dims.group_size;
        let gshift = dims.group_shift;
        if (gshift >= 2u && (cols & (gsize - 1u)) == 0u) {
            let wpr = cols >> 2u;
            let gpr = cols >> gshift;
            let row_w = row * wpr;
            let row_g = row * gpr;
            let w_shift = gshift - 2u;
            var w = lane;
            while (w < wpr) {
                let word = i32(codes_packed[row_w + w]);
                let c0 = w << 2u;
                let scale = decode_f16_scale(row_g + (w >> w_shift));
                let dot4 = f32(extractBits(word, 0u, 8u)) * vector[c0]
                    + f32(extractBits(word, 8u, 8u)) * vector[c0 + 1u]
                    + f32(extractBits(word, 16u, 8u)) * vector[c0 + 2u]
                    + f32(extractBits(word, 24u, 8u)) * vector[c0 + 3u];
                acc = acc + dot4 * scale;
                w = w + 32u;
            }
        } else {
            let base = row * cols;
            var c = lane;
            while (c < cols) {
                let idx = base + c;
                let word = codes_packed[idx >> 2u];
                let q = extractBits(i32(word), (idx & 3u) * 8u, 8u);
                let scale = decode_f16_scale(idx / gsize);
                acc = acc + (f32(q) * scale) * vector[c];
                c = c + 32u;
            }
        }
    }
    let sb = lid.y * 32u;
    sh[sb + lane] = acc;
    workgroupBarrier();
    if (lane < 16u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 16u]; }
    workgroupBarrier();
    if (lane < 8u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 8u]; }
    workgroupBarrier();
    if (lane < 4u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 2u]; }
    workgroupBarrier();
    if (lane == 0u && row < dims.rows) {
        output[row] = sh[sb] + sh[sb + 1u];
    }
}
"#;

/// Warp-cooperative coalesced `Q4_0 (INT4_SYM)` matvec (`@workgroup_size(32, 8)`).
const MATVEC_Q4_0_WGSL: &str = r#"
struct Dims {
    rows: u32,
    cols: u32,
    group_size: u32,
    group_shift: u32,
};

@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> nibbles_packed: array<u32>;
@group(0) @binding(2) var<storage, read> scales_packed: array<u32>;
@group(0) @binding(3) var<storage, read> vector: array<f32>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;

var<workgroup> sh: array<f32, 256>;
var<workgroup> x_tile: array<f32, 256>;

fn decode_f16_scale(g: u32) -> f32 {
    let pair = unpack2x16float(scales_packed[g >> 1u]);
    return select(pair.x, pair.y, (g & 1u) != 0u);
}

@compute @workgroup_size(32, 8)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lane = lid.x;
    let tid = lid.y * 32u + lane;
    let row = wid.x * 8u + lid.y;
    let cols = dims.cols;
    let gsize = dims.group_size;
    let gshift = dims.group_shift;
    var acc: f32 = 0.0;
    if (gshift >= 3u && (cols & (gsize - 1u)) == 0u) {
        let wpr = cols >> 3u;
        let gpr = cols >> gshift;
        let row_w = row * wpr;
        let row_g = row * gpr;
        let w_shift = gshift - 3u;
        var tile_w: u32 = 0u;
        while (tile_w < wpr) {
            let ci = (tile_w << 3u) + tid;
            if (ci < cols) {
                x_tile[tid] = vector[ci];
            } else {
                x_tile[tid] = 0.0;
            }
            workgroupBarrier();
            let w = tile_w + lane;
            if (row < dims.rows && w < wpr) {
                let word = nibbles_packed[row_w + w];
                let scale = decode_f16_scale(row_g + (w >> w_shift));
                let xb = lane << 3u;
                var dot8: f32 = 0.0;
                var b = word;
                for (var k: u32 = 0u; k < 8u; k = k + 1u) {
                    dot8 = dot8 + f32(i32(b & 0xFu) - 8) * x_tile[xb + k];
                    b = b >> 4u;
                }
                acc = acc + dot8 * scale;
            }
            workgroupBarrier();
            tile_w = tile_w + 32u;
        }
    } else if (row < dims.rows) {
        let base = row * cols;
        var c = lane;
        while (c < cols) {
            let idx = base + c;
            let word = nibbles_packed[idx >> 3u];
            let nibble = (word >> ((idx & 7u) * 4u)) & 0xFu;
            let q = i32(nibble) - 8;
            let scale = decode_f16_scale(idx / gsize);
            acc = acc + (f32(q) * scale) * vector[c];
            c = c + 32u;
        }
    }
    let sb = lid.y * 32u;
    sh[sb + lane] = acc;
    workgroupBarrier();
    if (lane < 16u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 16u]; }
    workgroupBarrier();
    if (lane < 8u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 8u]; }
    workgroupBarrier();
    if (lane < 4u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 2u]; }
    workgroupBarrier();
    if (lane == 0u && row < dims.rows) {
        output[row] = sh[sb] + sh[sb + 1u];
    }
}
"#;

/// Warp-cooperative coalesced `Q4_1 (INT4_ASYM)` matvec (`@workgroup_size(32, 8)`).
const MATVEC_Q4_1_WGSL: &str = r#"
struct Dims {
    rows: u32,
    cols: u32,
    group_size: u32,
    group_shift: u32,
};

@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> nibbles_packed: array<u32>;
@group(0) @binding(2) var<storage, read> scale_min_packed: array<u32>;
@group(0) @binding(3) var<storage, read> vector: array<f32>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;

var<workgroup> sh: array<f32, 256>;

@compute @workgroup_size(32, 8)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lane = lid.x;
    let row = wid.x * 8u + lid.y;
    var acc: f32 = 0.0;
    if (row < dims.rows) {
        let cols = dims.cols;
        let gsize = dims.group_size;
        let gshift = dims.group_shift;
        if (gshift >= 3u && (cols & (gsize - 1u)) == 0u) {
            let wpr = cols >> 3u;
            let gpr = cols >> gshift;
            let row_w = row * wpr;
            let row_g = row * gpr;
            let w_shift = gshift - 3u;
            var w = lane;
            while (w < wpr) {
                let word = nibbles_packed[row_w + w];
                let c0 = w << 3u;
                let sm = unpack2x16float(scale_min_packed[row_g + (w >> w_shift)]);
                let x0 = vector[c0];
                let x1 = vector[c0 + 1u];
                let x2 = vector[c0 + 2u];
                let x3 = vector[c0 + 3u];
                let x4 = vector[c0 + 4u];
                let x5 = vector[c0 + 5u];
                let x6 = vector[c0 + 6u];
                let x7 = vector[c0 + 7u];
                let qx = f32(word & 0xFu) * x0
                    + f32((word >> 4u) & 0xFu) * x1
                    + f32((word >> 8u) & 0xFu) * x2
                    + f32((word >> 12u) & 0xFu) * x3
                    + f32((word >> 16u) & 0xFu) * x4
                    + f32((word >> 20u) & 0xFu) * x5
                    + f32((word >> 24u) & 0xFu) * x6
                    + f32((word >> 28u) & 0xFu) * x7;
                let xsum = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
                acc = acc + sm.x * qx + sm.y * xsum;
                w = w + 32u;
            }
        } else {
            let base = row * cols;
            var c = lane;
            while (c < cols) {
                let idx = base + c;
                let word = nibbles_packed[idx >> 3u];
                let nibble = (word >> ((idx & 7u) * 4u)) & 0xFu;
                let sm = unpack2x16float(scale_min_packed[idx / gsize]);
                acc = acc + (f32(nibble) * sm.x + sm.y) * vector[c];
                c = c + 32u;
            }
        }
    }
    let sb = lid.y * 32u;
    sh[sb + lane] = acc;
    workgroupBarrier();
    if (lane < 16u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 16u]; }
    workgroupBarrier();
    if (lane < 8u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 8u]; }
    workgroupBarrier();
    if (lane < 4u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 2u]; }
    workgroupBarrier();
    if (lane == 0u && row < dims.rows) {
        output[row] = sh[sb] + sh[sb + 1u];
    }
}
"#;

/// Warp-cooperative coalesced `FP16` matvec (`@workgroup_size(32, 8)`).
const MATVEC_FP16_WGSL: &str = r#"
struct Dims {
    rows: u32,
    cols: u32,
    group_size: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> weights_packed: array<u32>;
@group(0) @binding(2) var<storage, read> vector: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

var<workgroup> sh: array<f32, 256>;

@compute @workgroup_size(32, 8)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lane = lid.x;
    let row = wid.x * 8u + lid.y;
    var acc: f32 = 0.0;
    if (row < dims.rows) {
        let cols = dims.cols;
        if ((cols & 1u) == 0u) {
            let wpr = cols >> 1u;
            let row_w = row * wpr;
            var w = lane;
            while (w < wpr) {
                let pair = unpack2x16float(weights_packed[row_w + w]);
                let c0 = w << 1u;
                acc = acc + pair.x * vector[c0] + pair.y * vector[c0 + 1u];
                w = w + 32u;
            }
        } else {
            let base = row * cols;
            var c = lane;
            while (c < cols) {
                let idx = base + c;
                let pair = unpack2x16float(weights_packed[idx >> 1u]);
                let wv = select(pair.x, pair.y, (idx & 1u) != 0u);
                acc = acc + wv * vector[c];
                c = c + 32u;
            }
        }
    }
    let sb = lid.y * 32u;
    sh[sb + lane] = acc;
    workgroupBarrier();
    if (lane < 16u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 16u]; }
    workgroupBarrier();
    if (lane < 8u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 8u]; }
    workgroupBarrier();
    if (lane < 4u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 2u]; }
    workgroupBarrier();
    if (lane == 0u && row < dims.rows) {
        output[row] = sh[sb] + sh[sb + 1u];
    }
}
"#;

/// Warp-cooperative coalesced `BF16` matvec (`@workgroup_size(32, 8)`).
const MATVEC_BF16_WGSL: &str = r#"
struct Dims {
    rows: u32,
    cols: u32,
    group_size: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> weights_packed: array<u32>;
@group(0) @binding(2) var<storage, read> vector: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

var<workgroup> sh: array<f32, 256>;

@compute @workgroup_size(32, 8)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lane = lid.x;
    let row = wid.x * 8u + lid.y;
    var acc: f32 = 0.0;
    if (row < dims.rows) {
        let cols = dims.cols;
        if ((cols & 1u) == 0u) {
            let wpr = cols >> 1u;
            let row_w = row * wpr;
            var w = lane;
            while (w < wpr) {
                let word = weights_packed[row_w + w];
                let w0 = bitcast<f32>((word & 0xFFFFu) << 16u);
                let w1 = bitcast<f32>(word & 0xFFFF0000u);
                let c0 = w << 1u;
                acc = acc + w0 * vector[c0] + w1 * vector[c0 + 1u];
                w = w + 32u;
            }
        } else {
            let base = row * cols;
            var c = lane;
            while (c < cols) {
                let idx = base + c;
                let word = weights_packed[idx >> 1u];
                let bits = select((word & 0xFFFFu) << 16u, word & 0xFFFF0000u, (idx & 1u) != 0u);
                acc = acc + bitcast<f32>(bits) * vector[c];
                c = c + 32u;
            }
        }
    }
    let sb = lid.y * 32u;
    sh[sb + lane] = acc;
    workgroupBarrier();
    if (lane < 16u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 16u]; }
    workgroupBarrier();
    if (lane < 8u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 8u]; }
    workgroupBarrier();
    if (lane < 4u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 2u]; }
    workgroupBarrier();
    if (lane == 0u && row < dims.rows) {
        output[row] = sh[sb] + sh[sb + 1u];
    }
}
"#;

/// Preallocated reusable GPU scratch vector capacity (262,144 f32s = 1 MiB per buffer).
/// Covers vocabularies up to 262K tokens (SmolLM2 49K, Llama-3 128K, Qwen2.5 152K, Gemma 256K)
/// with zero per-token allocations.
pub const GPU_SCRATCH_MAX_ELEMS: usize = 262_144;

fn pack_bytes_u32(bytes: &[u8]) -> Vec<u32> {
    let mut out = Vec::with_capacity(bytes.len().div_ceil(4).max(1));
    for chunk in bytes.chunks(4) {
        let mut word = [0u8; 4];
        word[..chunk.len()].copy_from_slice(chunk);
        out.push(u32::from_le_bytes(word));
    }
    if out.is_empty() {
        out.push(0);
    }
    out
}

fn pack_u16_u32(vals: &[u16]) -> Vec<u32> {
    let mut out = Vec::with_capacity(vals.len().div_ceil(2).max(1));
    for chunk in vals.chunks(2) {
        let lo = u32::from(chunk[0]);
        let hi = if chunk.len() > 1 {
            u32::from(chunk[1])
        } else {
            0
        };
        out.push(lo | (hi << 16));
    }
    if out.is_empty() {
        out.push(0);
    }
    out
}

/// Warp-cooperative barrier-free 2-bit asymmetric (`INT2_ASYM`) WGSL shader.
/// Reads input vector elements directly through GPU L1/constant cache with zero inner-loop barriers.
const MATVEC_INT2_ASYM_WGSL: &str = r#"
struct Dims {
    rows: u32,
    cols: u32,
    group_size: u32,
    group_shift: u32,
};

@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> packed_codes: array<u32>;
@group(0) @binding(2) var<storage, read> scale_mins: array<u32>;
@group(0) @binding(3) var<storage, read> vector: array<f32>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;

var<workgroup> sh: array<f32, 256>;

@compute @workgroup_size(32, 8)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lane = lid.x;
    let row = wid.x * 8u + lid.y;
    var acc: f32 = 0.0;
    if (row < dims.rows) {
        let cols = dims.cols;
        let gsize = dims.group_size;
        let gshift = dims.group_shift;
        if (gshift >= 4u && (cols & 15u) == 0u) {
            let gpr = (cols + gsize - 1u) >> gshift;
            let row_g = row * gpr;
            let wpr = cols >> 4u;
            let row_w = row * wpr;
            let w_shift = gshift - 4u;
            var w = lane;
            while (w < wpr) {
                let word = packed_codes[row_w + w];
                let sm = unpack2x16float(scale_mins[row_g + (w >> w_shift)]);
                let c0 = w << 4u;
                var qx: f32 = 0.0;
                var xsum: f32 = 0.0;

                let x0 = vector[c0];       let x1 = vector[c0 + 1u];
                let x2 = vector[c0 + 2u];  let x3 = vector[c0 + 3u];
                qx = qx + f32(word & 3u) * x0 + f32((word >> 2u) & 3u) * x1
                    + f32((word >> 4u) & 3u) * x2 + f32((word >> 6u) & 3u) * x3;
                xsum = xsum + x0 + x1 + x2 + x3;

                let x4 = vector[c0 + 4u];  let x5 = vector[c0 + 5u];
                let x6 = vector[c0 + 6u];  let x7 = vector[c0 + 7u];
                qx = qx + f32((word >> 8u) & 3u) * x4 + f32((word >> 10u) & 3u) * x5
                    + f32((word >> 12u) & 3u) * x6 + f32((word >> 14u) & 3u) * x7;
                xsum = xsum + x4 + x5 + x6 + x7;

                let x8 = vector[c0 + 8u];  let x9 = vector[c0 + 9u];
                let x10 = vector[c0 + 10u]; let x11 = vector[c0 + 11u];
                qx = qx + f32((word >> 16u) & 3u) * x8 + f32((word >> 18u) & 3u) * x9
                    + f32((word >> 20u) & 3u) * x10 + f32((word >> 22u) & 3u) * x11;
                xsum = xsum + x8 + x9 + x10 + x11;

                let x12 = vector[c0 + 12u]; let x13 = vector[c0 + 13u];
                let x14 = vector[c0 + 14u]; let x15 = vector[c0 + 15u];
                qx = qx + f32((word >> 24u) & 3u) * x12 + f32((word >> 26u) & 3u) * x13
                    + f32((word >> 28u) & 3u) * x14 + f32((word >> 30u) & 3u) * x15;
                xsum = xsum + x12 + x13 + x14 + x15;

                acc = acc + sm.x * qx + sm.y * xsum;
                w = w + 32u;
            }
        } else {
            let gpr = (cols + gsize - 1u) / gsize;
            let row_g = row * gpr;
            let prb = (cols + 3u) / 4u;
            let row_byte_base = row * prb;
            var b = lane;
            while (b < prb) {
                let b_idx = row_byte_base + b;
                let word = packed_codes[b_idx >> 2u];
                let bval = (word >> ((b_idx & 3u) * 8u)) & 0xFFu;
                let c0 = b << 2u;
                for (var k: u32 = 0u; k < 4u; k = k + 1u) {
                    let c = c0 + k;
                    if (c < cols) {
                        let sm = unpack2x16float(scale_mins[row_g + (c / gsize)]);
                        let q = f32((bval >> (k * 2u)) & 3u);
                        acc = acc + (sm.x * q + sm.y) * vector[c];
                    }
                }
                b = b + 32u;
            }
        }
    }
    let sb = lid.y * 32u;
    sh[sb + lane] = acc;
    workgroupBarrier();
    if (lane < 16u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 16u]; }
    workgroupBarrier();
    if (lane < 8u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 8u]; }
    workgroupBarrier();
    if (lane < 4u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 2u]; }
    workgroupBarrier();
    if (lane == 0u && row < dims.rows) {
        output[row] = sh[sb] + sh[sb + 1u];
    }
}
"#;

/// Warp-cooperative barrier-free 3-bit asymmetric (`INT3_ASYM`) WGSL shader.
/// Reads input vector elements directly through GPU L1/constant cache with zero inner-loop barriers.
const MATVEC_INT3_ASYM_WGSL: &str = r#"
struct Dims {
    rows: u32,
    cols: u32,
    group_size: u32,
    group_shift: u32,
};

@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> packed_codes: array<u32>;
@group(0) @binding(2) var<storage, read> scale_mins: array<u32>;
@group(0) @binding(3) var<storage, read> vector: array<f32>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;

var<workgroup> sh: array<f32, 256>;

@compute @workgroup_size(32, 8)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lane = lid.x;
    let row = wid.x * 8u + lid.y;
    var acc: f32 = 0.0;
    if (row < dims.rows) {
        let cols = dims.cols;
        let gsize = dims.group_size;
        let gshift = dims.group_shift;
        let num_blks = (cols + 7u) / 8u;
        let prb = num_blks * 3u;
        let row_byte_base = row * prb;
        if (gshift >= 3u && (cols & 7u) == 0u) {
            let gpr = (cols + gsize - 1u) >> gshift;
            let row_g = row * gpr;
            let b_shift = gshift - 3u;
            var blk = lane;
            while (blk < num_blks) {
                let b0 = row_byte_base + blk * 3u;
                let wi = b0 >> 2u;
                let rem = b0 & 3u;
                var bits: u32 = 0u;
                if (rem == 0u) {
                    bits = packed_codes[wi];
                } else if (rem == 1u) {
                    bits = packed_codes[wi] >> 8u;
                } else if (rem == 2u) {
                    bits = (packed_codes[wi] >> 16u) | (packed_codes[wi + 1u] << 16u);
                } else {
                    bits = (packed_codes[wi] >> 24u) | (packed_codes[wi + 1u] << 8u);
                }
                let sm = unpack2x16float(scale_mins[row_g + (blk >> b_shift)]);
                let c0 = blk << 3u;

                let x0 = vector[c0];      let x1 = vector[c0 + 1u];
                let x2 = vector[c0 + 2u]; let x3 = vector[c0 + 3u];
                let x4 = vector[c0 + 4u]; let x5 = vector[c0 + 5u];
                let x6 = vector[c0 + 6u]; let x7 = vector[c0 + 7u];

                let qx = f32(bits & 7u) * x0
                    + f32((bits >> 3u) & 7u) * x1
                    + f32((bits >> 6u) & 7u) * x2
                    + f32((bits >> 9u) & 7u) * x3
                    + f32((bits >> 12u) & 7u) * x4
                    + f32((bits >> 15u) & 7u) * x5
                    + f32((bits >> 18u) & 7u) * x6
                    + f32((bits >> 21u) & 7u) * x7;
                let xsum = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
                acc = acc + sm.x * qx + sm.y * xsum;
                blk = blk + 32u;
            }
        } else {
            let gpr = (cols + gsize - 1u) / gsize;
            let row_g = row * gpr;
            var blk = lane;
            while (blk < num_blks) {
                let b0 = row_byte_base + blk * 3u;
                let wi = b0 >> 2u;
                let rem = b0 & 3u;
                var bits: u32 = 0u;
                if (rem == 0u) {
                    bits = packed_codes[wi];
                } else if (rem == 1u) {
                    bits = packed_codes[wi] >> 8u;
                } else if (rem == 2u) {
                    bits = (packed_codes[wi] >> 16u) | (packed_codes[wi + 1u] << 16u);
                } else {
                    bits = (packed_codes[wi] >> 24u) | (packed_codes[wi + 1u] << 8u);
                }
                let c0 = blk << 3u;
                for (var k: u32 = 0u; k < 8u; k = k + 1u) {
                    let c = c0 + k;
                    if (c < cols) {
                        let sm = unpack2x16float(scale_mins[row_g + (c / gsize)]);
                        acc = acc + (sm.x * f32(bits & 7u) + sm.y) * vector[c];
                    }
                    bits = bits >> 3u;
                }
                blk = blk + 32u;
            }
        }
    }
    let sb = lid.y * 32u;
    sh[sb + lane] = acc;
    workgroupBarrier();
    if (lane < 16u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 16u]; }
    workgroupBarrier();
    if (lane < 8u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 8u]; }
    workgroupBarrier();
    if (lane < 4u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 2u]; }
    workgroupBarrier();
    if (lane == 0u && row < dims.rows) {
        output[row] = sh[sb] + sh[sb + 1u];
    }
}
"#;

/// Warp-cooperative division-free packed base-3 ternary (`TERNARY_PACKED`, 5 trits/byte) WGSL shader.
/// Uses exact reciprocal multiplication `(v * 171u) >> 9u` for `v / 3` (exact for all `0..=511`)
/// and shift-based group indexing (`c >> group_shift`) with single-scale fast path.
const MATVEC_TERNARY_WGSL: &str = r#"
struct Dims {
    rows: u32,
    cols: u32,
    group_size: u32,
    group_shift: u32,
};

@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> packed_trits: array<u32>;
@group(0) @binding(2) var<storage, read> scales: array<u32>;
@group(0) @binding(3) var<storage, read> vector: array<f32>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;

var<workgroup> sh: array<f32, 256>;

fn load_scale(s_idx: u32) -> f32 {
    let s_pair = unpack2x16float(scales[s_idx >> 1u]);
    return select(s_pair.x, s_pair.y, (s_idx & 1u) == 1u);
}

@compute @workgroup_size(32, 8)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lane = lid.x;
    let row = wid.x * 8u + lid.y;
    var acc: f32 = 0.0;
    if (row < dims.rows) {
        let cols = dims.cols;
        let gsize = dims.group_size;
        let gshift = dims.group_shift;
        let gpr = select((cols + gsize - 1u) / gsize, (cols + gsize - 1u) >> gshift, gshift > 0u);
        let prb = (cols + 4u) / 5u;
        let row_byte_base = row * prb;
        let row_g = row * gpr;
        var b = lane;
        while (b < prb) {
            let b_idx = row_byte_base + b;
            let word = packed_trits[b_idx >> 2u];
            let v0 = (word >> ((b_idx & 3u) * 8u)) & 0xFFu;
            let q0 = (v0 * 171u) >> 9u; let d0 = f32(i32(v0 - q0 * 3u) - 1);
            let q1 = (q0 * 171u) >> 9u; let d1 = f32(i32(q0 - q1 * 3u) - 1);
            let q2 = (q1 * 171u) >> 9u; let d2 = f32(i32(q1 - q2 * 3u) - 1);
            let q3 = (q2 * 171u) >> 9u; let d3 = f32(i32(q2 - q3 * 3u) - 1);
            let q4 = (q3 * 171u) >> 9u; let d4 = f32(i32(q3 - q4 * 3u) - 1);
            let c0 = b * 5u;
            if (gshift > 0u && c0 + 4u < cols) {
                let g0 = c0 >> gshift;
                let g4 = (c0 + 4u) >> gshift;
                if (g0 == g4) {
                    let s = load_scale(row_g + g0);
                    let dot5 = d0 * vector[c0]
                        + d1 * vector[c0 + 1u]
                        + d2 * vector[c0 + 2u]
                        + d3 * vector[c0 + 3u]
                        + d4 * vector[c0 + 4u];
                    acc = acc + s * dot5;
                } else {
                    let s0 = load_scale(row_g + g0);
                    let s1 = load_scale(row_g + g4);
                    acc = acc + select(s1, s0, (c0 >> gshift) == g0) * d0 * vector[c0];
                    acc = acc + select(s1, s0, ((c0 + 1u) >> gshift) == g0) * d1 * vector[c0 + 1u];
                    acc = acc + select(s1, s0, ((c0 + 2u) >> gshift) == g0) * d2 * vector[c0 + 2u];
                    acc = acc + select(s1, s0, ((c0 + 3u) >> gshift) == g0) * d3 * vector[c0 + 3u];
                    acc = acc + s1 * d4 * vector[c0 + 4u];
                }
            } else {
                var ds = array<f32, 5>(d0, d1, d2, d3, d4);
                for (var k: u32 = 0u; k < 5u; k = k + 1u) {
                    let c = c0 + k;
                    if (c < cols) {
                        let g = select(c / gsize, c >> gshift, gshift > 0u);
                        acc = acc + (load_scale(row_g + g) * ds[k]) * vector[c];
                    }
                }
            }
            b = b + 32u;
        }
    }
    let sb = lid.y * 32u;
    sh[sb + lane] = acc;
    workgroupBarrier();
    if (lane < 16u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 16u]; }
    workgroupBarrier();
    if (lane < 8u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 8u]; }
    workgroupBarrier();
    if (lane < 4u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 2u]; }
    workgroupBarrier();
    if (lane == 0u && row < dims.rows) {
        output[row] = sh[sb] + sh[sb + 1u];
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct VqMatvecUniforms {
    rows: u32,
    cols: u32,
    subvec_dim: u32,
    codebook_size: u32,
    num_stages: u32,
    group_size: u32,
    spr: u32,
    gpr: u32,
}

/// Warp-cooperative GPU-resident 1/2-stage Residual Vector Quantization (`VECTOR_QUANT` / RVQ / AQLM) WGSL kernel.
const MATVEC_VQ_WGSL: &str = r#"
struct VqDims {
    rows: u32,
    cols: u32,
    subvec_dim: u32,
    codebook_size: u32,
    num_stages: u32,
    group_size: u32,
    spr: u32,
    gpr: u32,
};

@group(0) @binding(0) var<uniform> dims: VqDims;
@group(0) @binding(1) var<storage, read> codebooks_f16: array<u32>;
@group(0) @binding(2) var<storage, read> scales_f16: array<u32>;
@group(0) @binding(3) var<storage, read> codes: array<u32>;
@group(0) @binding(4) var<storage, read> vector: array<f32>;
@group(0) @binding(5) var<storage, read_write> output: array<f32>;

var<workgroup> sh: array<f32, 256>;

@compute @workgroup_size(32, 8)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lane = lid.x;
    let row = wid.x * 8u + lid.y;
    var acc: f32 = 0.0;
    if (row < dims.rows) {
        let cb_stage_stride = dims.codebook_size * dims.subvec_dim;
        var sv = lane;
        while (sv < dims.spr) {
            let col_start = sv * dims.subvec_dim;
            let len = min(dims.subvec_dim, dims.cols - col_start);
            let code_base = (row * dims.spr + sv) * dims.num_stages;
            for (var i: u32 = 0u; i < len; i = i + 1u) {
                let c = col_start + i;
                var w: f32 = 0.0;
                for (var st: u32 = 0u; st < dims.num_stages; st = st + 1u) {
                    let b_idx = code_base + st;
                    let k = (codes[b_idx >> 2u] >> ((b_idx & 3u) * 8u)) & 0xFFu;
                    let cb_idx = st * cb_stage_stride + k * dims.subvec_dim + i;
                    let pair = unpack2x16float(codebooks_f16[cb_idx >> 1u]);
                    w = w + select(pair.x, pair.y, (cb_idx & 1u) == 1u);
                }
                let g = c / dims.group_size;
                let s_idx = row * dims.gpr + g;
                let s_pair = unpack2x16float(scales_f16[s_idx >> 1u]);
                let scale = select(s_pair.x, s_pair.y, (s_idx & 1u) == 1u);
                acc = acc + (w * scale) * vector[c];
            }
            sv = sv + 32u;
        }
    }
    let sb = lid.y * 32u;
    sh[sb + lane] = acc;
    workgroupBarrier();
    if (lane < 16u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 16u]; }
    workgroupBarrier();
    if (lane < 8u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 8u]; }
    workgroupBarrier();
    if (lane < 4u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { sh[sb + lane] = sh[sb + lane] + sh[sb + lane + 2u]; }
    workgroupBarrier();
    if (lane == 0u && row < dims.rows) {
        output[row] = sh[sb] + sh[sb + 1u];
    }
}
"#;

/// Experimental WGPU compute shader engine for dense `f32` and direct compressed
/// `FP16` / `BF16` / `INT8_SYM` / `Q4_0` / `Q4_1` / `INT3_ASYM` / `INT2_ASYM` / `TERNARY_PACKED` / `VECTOR_QUANT`
/// matrix-vector multiplication (zero dense weight reconstruction in VRAM) with preallocated
/// reusable scratch buffers for zero-allocation per-token inference.
pub struct WgpuMatvecEngine {
    adapter_name: String,
    backend_name: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline_f32: wgpu::ComputePipeline,
    pipeline_fp16: wgpu::ComputePipeline,
    pipeline_bf16: wgpu::ComputePipeline,
    bgl_f32: wgpu::BindGroupLayout,
    pipeline_int8: wgpu::ComputePipeline,
    pipeline_q4_0: wgpu::ComputePipeline,
    pipeline_q4_1: wgpu::ComputePipeline,
    pipeline_int3: wgpu::ComputePipeline,
    pipeline_int2: wgpu::ComputePipeline,
    pipeline_ternary: wgpu::ComputePipeline,
    bgl_quant: wgpu::BindGroupLayout,
    pipeline_vq: wgpu::ComputePipeline,
    bgl_vq: wgpu::BindGroupLayout,
    scratch_vec_buf: wgpu::Buffer,
    scratch_out_buf: wgpu::Buffer,
    scratch_readback_buf: wgpu::Buffer,
    exec_lock: Mutex<()>,
}

/// Format of a persistent GPU-resident matrix uploaded once to VRAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuMatrixKind {
    Fp32,
    Fp16,
    Bf16,
    Int8Sym,
    Int4Sym,
    Int4Asym,
    Int3Asym,
    Int2Asym,
    TernaryPacked,
    VectorQuant,
}

struct GpuMatrixSegment {
    row_offset: usize,
    rows: usize,
    bind_group: wgpu::BindGroup,
    weight_buffers: Vec<wgpu::Buffer>,
}

/// Persistent compressed weight matrix stored once in GPU VRAM with pre-bound
/// compute `BindGroup`(s) targeting the engine's reusable scratch buffers.
///
/// Matrices larger than the device's `max_storage_buffer_binding_size` are
/// partitioned along aligned row boundaries into disjoint storage segments so
/// execution stays hardware-compliant without CPU fallback.
///
/// Executing [`Self::matvec`] applies any Hadamard input pre-rotation in `O(cols log b)`,
/// uploads only the small input vector (`cols * 4` bytes), and performs zero weight
/// transfers, zero GPU buffer allocations, and zero bind-group allocations per token.
pub struct PersistentGpuMatrix {
    engine: Arc<WgpuMatvecEngine>,
    kind: GpuMatrixKind,
    rows: usize,
    cols: usize,
    hadamard: HadamardSpec,
    vram_bytes: u64,
    segments: Vec<GpuMatrixSegment>,
}

impl PersistentGpuMatrix {
    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn kind(&self) -> GpuMatrixKind {
        self.kind
    }

    pub fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }

    pub fn segment_count(&self) -> usize {
        self.segments.len()
    }

    pub fn hadamard(&self) -> HadamardSpec {
        self.hadamard
    }

    pub fn engine(&self) -> &Arc<WgpuMatvecEngine> {
        &self.engine
    }

    pub(crate) fn pipeline(&self) -> &wgpu::ComputePipeline {
        match self.kind {
            GpuMatrixKind::Fp32 => &self.engine.pipeline_f32,
            GpuMatrixKind::Fp16 => &self.engine.pipeline_fp16,
            GpuMatrixKind::Bf16 => &self.engine.pipeline_bf16,
            GpuMatrixKind::Int8Sym => &self.engine.pipeline_int8,
            GpuMatrixKind::Int4Sym => &self.engine.pipeline_q4_0,
            GpuMatrixKind::Int4Asym => &self.engine.pipeline_q4_1,
            GpuMatrixKind::Int3Asym => &self.engine.pipeline_int3,
            GpuMatrixKind::Int2Asym => &self.engine.pipeline_int2,
            GpuMatrixKind::TernaryPacked => &self.engine.pipeline_ternary,
            GpuMatrixKind::VectorQuant => &self.engine.pipeline_vq,
        }
    }

    /// Create compute bind groups `(bind_group, dispatch_workgroups_x)` binding this matrix's
    /// persistent VRAM segment weights to arbitrary GPU-resident `input_buf` and `output_buf`
    /// storage buffers (used by Full GPU-Resident inference).
    pub(crate) fn create_io_bind_groups(
        &self,
        input_buf: &wgpu::Buffer,
        output_buf: &wgpu::Buffer,
    ) -> Vec<(wgpu::BindGroup, u32)> {
        let multi = self.segments.len() > 1;
        self.segments
            .iter()
            .map(|seg| {
                let out_binding = if !multi {
                    output_buf.as_entire_binding()
                } else {
                    wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: output_buf,
                        offset: (seg.row_offset * std::mem::size_of::<f32>()) as u64,
                        size: std::num::NonZeroU64::new(
                            (seg.rows * std::mem::size_of::<f32>()) as u64,
                        ),
                    })
                };
                let bg = match self.kind {
                    GpuMatrixKind::Fp32 | GpuMatrixKind::Fp16 | GpuMatrixKind::Bf16 => self
                        .engine
                        .device
                        .create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("full-gpu-matvec-1buf-bg"),
                            layout: &self.engine.bgl_f32,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: seg.weight_buffers[0].as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: seg.weight_buffers[1].as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: input_buf.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 3,
                                    resource: out_binding,
                                },
                            ],
                        }),
                    GpuMatrixKind::VectorQuant => {
                        self.engine
                            .device
                            .create_bind_group(&wgpu::BindGroupDescriptor {
                                label: Some("full-gpu-matvec-vq-bg"),
                                layout: &self.engine.bgl_vq,
                                entries: &[
                                    wgpu::BindGroupEntry {
                                        binding: 0,
                                        resource: seg.weight_buffers[0].as_entire_binding(),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 1,
                                        resource: seg.weight_buffers[1].as_entire_binding(),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 2,
                                        resource: seg.weight_buffers[2].as_entire_binding(),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 3,
                                        resource: seg.weight_buffers[3].as_entire_binding(),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 4,
                                        resource: input_buf.as_entire_binding(),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 5,
                                        resource: out_binding,
                                    },
                                ],
                            })
                    }
                    _ => self
                        .engine
                        .device
                        .create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("full-gpu-matvec-2buf-bg"),
                            layout: &self.engine.bgl_quant,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: seg.weight_buffers[0].as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: seg.weight_buffers[1].as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: seg.weight_buffers[2].as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 3,
                                    resource: input_buf.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 4,
                                    resource: out_binding,
                                },
                            ],
                        }),
                };
                (bg, (seg.rows as u32).div_ceil(8))
            })
            .collect()
    }

    /// Execute `y = W * x` directly on the GPU-resident compressed matrix using
    /// preallocated reusable scratch buffers (zero weight transfer per call).
    pub fn matvec(&self, vector: &[f64]) -> Result<Vec<f64>, GpuComputeError> {
        if vector.len() != self.cols {
            return Err(GpuComputeError::Matrix(MatrixError::DimensionMismatch {
                expected: self.cols,
                actual: vector.len(),
            }));
        }
        let pipeline = self.pipeline();
        let rotated_vec;
        let active_vec = if self.hadamard.is_enabled() {
            rotated_vec = {
                let mut v = vector.to_vec();
                apply_hadamard_forward(&mut v, self.hadamard.block_size, self.hadamard.seed);
                v
            };
            &rotated_vec[..]
        } else {
            vector
        };
        let _guard = self
            .engine
            .exec_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let vec_f32: Vec<f32> = active_vec.iter().map(|&v| v as f32).collect();
        self.engine.queue.write_buffer(
            &self.engine.scratch_vec_buf,
            0,
            bytemuck::cast_slice(&vec_f32),
        );
        let out_bytes = (self.rows * std::mem::size_of::<f32>()) as u64;
        self.engine.dispatch_segments_and_readback(
            pipeline,
            &self.segments,
            &self.engine.scratch_out_buf,
            &self.engine.scratch_readback_buf,
            out_bytes,
        )
    }
}

impl WgpuMatvecEngine {
    /// Initializes a WGPU high-performance compute device and compiles the WGSL matvec kernel.
    pub fn try_new() -> Result<Self, GpuComputeError> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok_or(GpuComputeError::NoAdapterAvailable)?;

        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            // Software CPU rasterizers (e.g. Microsoft WARP / llvmpipe) have no VRAM,
            // run far slower than native Rayon CPU, and can fault on multi-dispatch
            // compute graphs; decline them so Q-Core uses native Rayon CPU cleanly.
            return Err(GpuComputeError::NoAdapterAvailable);
        }
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("qml-wgpu-compute"),
                required_features: wgpu::Features::empty(),
                required_limits: adapter.limits(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| GpuComputeError::DeviceRequestFailed(e.to_string()))?;

        let shader_f32 = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("qml-matvec-wgsl"),
            source: wgpu::ShaderSource::Wgsl(MATVEC_WGSL.into()),
        });
        let shader_fp16 = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("qml-matvec-fp16-wgsl"),
            source: wgpu::ShaderSource::Wgsl(MATVEC_FP16_WGSL.into()),
        });
        let shader_bf16 = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("qml-matvec-bf16-wgsl"),
            source: wgpu::ShaderSource::Wgsl(MATVEC_BF16_WGSL.into()),
        });
        let shader_int8 = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("qml-matvec-int8-wgsl"),
            source: wgpu::ShaderSource::Wgsl(MATVEC_INT8_WGSL.into()),
        });
        let shader_q4_0 = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("qml-matvec-q4-0-wgsl"),
            source: wgpu::ShaderSource::Wgsl(MATVEC_Q4_0_WGSL.into()),
        });
        let shader_q4_1 = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("qml-matvec-q4-1-wgsl"),
            source: wgpu::ShaderSource::Wgsl(MATVEC_Q4_1_WGSL.into()),
        });
        let shader_int3 = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("qml-matvec-int3-wgsl"),
            source: wgpu::ShaderSource::Wgsl(MATVEC_INT3_ASYM_WGSL.into()),
        });
        let shader_int2 = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("qml-matvec-int2-wgsl"),
            source: wgpu::ShaderSource::Wgsl(MATVEC_INT2_ASYM_WGSL.into()),
        });
        let shader_ternary = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("qml-matvec-ternary-wgsl"),
            source: wgpu::ShaderSource::Wgsl(MATVEC_TERNARY_WGSL.into()),
        });
        let shader_vq = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("qml-matvec-vq-wgsl"),
            source: wgpu::ShaderSource::Wgsl(MATVEC_VQ_WGSL.into()),
        });

        let ro_storage = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let rw_storage = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let uniform_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let bgl_f32 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("qml-matvec-f32-bgl"),
            entries: &[uniform_entry, ro_storage(1), ro_storage(2), rw_storage(3)],
        });
        let bgl_quant = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("qml-matvec-quant-bgl"),
            entries: &[
                uniform_entry,
                ro_storage(1),
                ro_storage(2),
                ro_storage(3),
                rw_storage(4),
            ],
        });
        let bgl_vq = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("qml-matvec-vq-bgl"),
            entries: &[
                uniform_entry,
                ro_storage(1),
                ro_storage(2),
                ro_storage(3),
                ro_storage(4),
                rw_storage(5),
            ],
        });

        let pl_f32 = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("qml-matvec-f32-pl"),
            bind_group_layouts: &[&bgl_f32],
            push_constant_ranges: &[],
        });
        let pl_quant = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("qml-matvec-quant-pl"),
            bind_group_layouts: &[&bgl_quant],
            push_constant_ranges: &[],
        });
        let pl_vq = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("qml-matvec-vq-pl"),
            bind_group_layouts: &[&bgl_vq],
            push_constant_ranges: &[],
        });

        let pipeline_f32 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("qml-matvec-f32-pipeline"),
            layout: Some(&pl_f32),
            module: &shader_f32,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let pipeline_fp16 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("qml-matvec-fp16-pipeline"),
            layout: Some(&pl_f32),
            module: &shader_fp16,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let pipeline_bf16 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("qml-matvec-bf16-pipeline"),
            layout: Some(&pl_f32),
            module: &shader_bf16,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let pipeline_int8 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("qml-matvec-int8-pipeline"),
            layout: Some(&pl_quant),
            module: &shader_int8,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let pipeline_q4_0 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("qml-matvec-q4-0-pipeline"),
            layout: Some(&pl_quant),
            module: &shader_q4_0,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let pipeline_q4_1 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("qml-matvec-q4-1-pipeline"),
            layout: Some(&pl_quant),
            module: &shader_q4_1,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let pipeline_int3 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("qml-matvec-int3-pipeline"),
            layout: Some(&pl_quant),
            module: &shader_int3,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let pipeline_int2 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("qml-matvec-int2-pipeline"),
            layout: Some(&pl_quant),
            module: &shader_int2,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let pipeline_ternary = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("qml-matvec-ternary-pipeline"),
            layout: Some(&pl_quant),
            module: &shader_ternary,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let pipeline_vq = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("qml-matvec-vq-pipeline"),
            layout: Some(&pl_vq),
            module: &shader_vq,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let scratch_bytes = (GPU_SCRATCH_MAX_ELEMS * std::mem::size_of::<f32>()) as u64;
        let scratch_vec_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("qml-scratch-vec"),
            size: scratch_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let scratch_out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("qml-scratch-out"),
            size: scratch_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let scratch_readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("qml-scratch-readback"),
            size: scratch_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Ok(Self {
            adapter_name: info.name,
            backend_name: format!("{:?}", info.backend),
            device,
            queue,
            pipeline_f32,
            pipeline_fp16,
            pipeline_bf16,
            bgl_f32,
            pipeline_int8,
            pipeline_q4_0,
            pipeline_q4_1,
            pipeline_int3,
            pipeline_int2,
            pipeline_ternary,
            bgl_quant,
            pipeline_vq,
            bgl_vq,
            scratch_vec_buf,
            scratch_out_buf,
            scratch_readback_buf,
            exec_lock: Mutex::new(()),
        })
    }

    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    pub fn backend_name(&self) -> &str {
        &self.backend_name
    }

    /// Executes `y = matrix * vector` on the GPU in `f32` and returns `Vec<f64>`.
    pub fn matvec(
        &self,
        matrix: &DenseMatrix,
        vector: &[f64],
    ) -> Result<Vec<f64>, GpuComputeError> {
        if vector.len() != matrix.cols() {
            return Err(GpuComputeError::Matrix(MatrixError::DimensionMismatch {
                expected: matrix.cols(),
                actual: vector.len(),
            }));
        }
        use wgpu::util::DeviceExt;

        let rows = matrix.rows() as u32;
        let cols = matrix.cols() as u32;
        let uniforms = MatvecUniforms {
            rows,
            cols,
            group_size: 1,
            group_shift: 0,
        };
        let mat_f32: Vec<f32> = matrix.as_slice().iter().map(|&v| v as f32).collect();
        let vec_f32: Vec<f32> = vector.iter().map(|&v| v as f32).collect();
        let out_bytes = (matrix.rows() * std::mem::size_of::<f32>()) as u64;

        let uniform_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("dims"),
                contents: bytemuck::bytes_of(&uniforms),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let mat_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("matrix"),
                contents: bytemuck::cast_slice(&mat_f32),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let vec_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("vector"),
                contents: bytemuck::cast_slice(&vec_f32),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("output"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("qml-matvec-f32-bg"),
            layout: &self.bgl_f32,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: mat_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: vec_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });

        self.dispatch_and_readback(
            &self.pipeline_f32,
            &bind_group,
            rows,
            &out_buf,
            &readback_buf,
            out_bytes,
        )
    }

    /// Executes direct compressed `INT8_SYM` matrix-vector multiplication on the GPU
    /// without ever reconstructing dense floating-point weights in VRAM.
    pub fn matvec_int8_sym(
        &self,
        matrix: &Int8SymMatrix,
        vector: &[f64],
    ) -> Result<Vec<f64>, GpuComputeError> {
        if vector.len() != matrix.cols() {
            return Err(GpuComputeError::Matrix(MatrixError::DimensionMismatch {
                expected: matrix.cols(),
                actual: vector.len(),
            }));
        }
        let code_bytes: Vec<u8> = matrix.codes().iter().map(|&q| q as u8).collect();
        let packed_codes = pack_bytes_u32(&code_bytes);
        let packed_scales = pack_u16_u32(matrix.scales_f16());
        self.run_quantized_matvec(
            &self.pipeline_int8,
            matrix.rows() as u32,
            matrix.cols() as u32,
            matrix.group_size() as u32,
            &packed_codes,
            &packed_scales,
            vector,
        )
    }

    /// Executes direct compressed `Q4_0 (INT4_SYM)` matrix-vector multiplication on the GPU
    /// without ever reconstructing dense floating-point weights in VRAM.
    pub fn matvec_int4_sym(
        &self,
        matrix: &Int4SymGroupMatrix,
        vector: &[f64],
    ) -> Result<Vec<f64>, GpuComputeError> {
        if vector.len() != matrix.cols() {
            return Err(GpuComputeError::Matrix(MatrixError::DimensionMismatch {
                expected: matrix.cols(),
                actual: vector.len(),
            }));
        }
        let packed_nibbles = pack_bytes_u32(matrix.packed_nibbles());
        let packed_scales = pack_u16_u32(matrix.scales_f16());
        self.run_quantized_matvec(
            &self.pipeline_q4_0,
            matrix.rows() as u32,
            matrix.cols() as u32,
            matrix.group_size() as u32,
            &packed_nibbles,
            &packed_scales,
            vector,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_quantized_matvec(
        &self,
        pipeline: &wgpu::ComputePipeline,
        rows: u32,
        cols: u32,
        group_size: u32,
        packed_weights: &[u32],
        packed_scales: &[u32],
        vector: &[f64],
    ) -> Result<Vec<f64>, GpuComputeError> {
        use wgpu::util::DeviceExt;

        let uniforms = MatvecUniforms {
            rows,
            cols,
            group_size,
            group_shift: group_shift_for(group_size),
        };
        let vec_f32: Vec<f32> = vector.iter().map(|&v| v as f32).collect();
        let out_bytes = (rows as usize * std::mem::size_of::<f32>()) as u64;

        let uniform_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("quant-dims"),
                contents: bytemuck::bytes_of(&uniforms),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let weights_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("quant-weights"),
                contents: bytemuck::cast_slice(packed_weights),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let scales_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("quant-scales"),
                contents: bytemuck::cast_slice(packed_scales),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let vec_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("quant-vector"),
                contents: bytemuck::cast_slice(&vec_f32),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quant-output"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quant-readback"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("qml-matvec-quant-bg"),
            layout: &self.bgl_quant,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: weights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: scales_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: vec_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });

        self.dispatch_and_readback(
            pipeline,
            &bind_group,
            rows,
            &out_buf,
            &readback_buf,
            out_bytes,
        )
    }

    fn check_scratch_dims(rows: usize, cols: usize) -> Result<(), GpuComputeError> {
        if rows > GPU_SCRATCH_MAX_ELEMS {
            return Err(GpuComputeError::DimensionExceedsScratch {
                dim: rows,
                max_dim: GPU_SCRATCH_MAX_ELEMS,
            });
        }
        if cols > GPU_SCRATCH_MAX_ELEMS {
            return Err(GpuComputeError::DimensionExceedsScratch {
                dim: cols,
                max_dim: GPU_SCRATCH_MAX_ELEMS,
            });
        }
        Ok(())
    }

    pub fn effective_storage_limit(&self) -> u64 {
        let limits = self.device.limits();
        u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size)
    }

    fn storage_offset_alignment_rows(&self) -> usize {
        let align_bytes = self.device.limits().min_storage_buffer_offset_alignment as usize;
        let align_elems = (align_bytes / std::mem::size_of::<f32>()).max(1);
        align_elems.div_ceil(8) * 8
    }

    fn scratch_out_binding(
        &self,
        row_offset: usize,
        rows: usize,
        multi: bool,
    ) -> wgpu::BindingResource<'_> {
        if !multi {
            self.scratch_out_buf.as_entire_binding()
        } else {
            wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &self.scratch_out_buf,
                offset: (row_offset * std::mem::size_of::<f32>()) as u64,
                size: std::num::NonZeroU64::new((rows * std::mem::size_of::<f32>()) as u64),
            })
        }
    }

    fn check_storage_bytes_with_limit(
        &self,
        bytes: Option<u64>,
        storage_limit: u64,
    ) -> Result<(), GpuComputeError> {
        let effective = self.effective_storage_limit().min(storage_limit);
        validate_storage_buffer_bytes(bytes, effective, effective)
    }

    fn partition_rows_for_limit(
        rows: usize,
        max_seg_rows: usize,
        row_align: usize,
        storage_limit: u64,
        total_req_bytes: u64,
    ) -> Result<Vec<(usize, usize)>, GpuComputeError> {
        if rows == 0 {
            return Err(GpuComputeError::InvalidStorageBufferSize {
                bytes: 0,
                limit: storage_limit,
            });
        }
        if max_seg_rows >= rows {
            return Ok(vec![(0, rows)]);
        }
        let align = row_align.max(8);
        let step = (max_seg_rows / align) * align;
        if step == 0 {
            return Err(GpuComputeError::InvalidStorageBufferSize {
                bytes: total_req_bytes,
                limit: storage_limit,
            });
        }
        let mut out = Vec::with_capacity(rows.div_ceil(step));
        let mut offset = 0usize;
        while offset < rows {
            let len = (rows - offset).min(step);
            out.push((offset, len));
            offset += len;
        }
        Ok(out)
    }

    /// Upload a dense `f32` matrix persistently to GPU VRAM with a pre-bound compute bind group.
    pub fn upload_f32(
        self: &Arc<Self>,
        matrix: &DenseMatrix,
    ) -> Result<PersistentGpuMatrix, GpuComputeError> {
        self.upload_f32_with_storage_limit(matrix, self.effective_storage_limit())
    }

    fn upload_f32_with_storage_limit(
        self: &Arc<Self>,
        matrix: &DenseMatrix,
        storage_limit: u64,
    ) -> Result<PersistentGpuMatrix, GpuComputeError> {
        Self::check_scratch_dims(matrix.rows(), matrix.cols())?;
        use wgpu::util::DeviceExt;
        let storage_limit = self.effective_storage_limit().min(storage_limit);
        let rows = matrix.rows();
        let cols = matrix.cols();
        let bytes_per_row = (cols as u64).saturating_mul(4).max(4);
        let max_seg_rows = usize::try_from(storage_limit / bytes_per_row).unwrap_or(usize::MAX);
        let partitions = Self::partition_rows_for_limit(
            rows,
            max_seg_rows,
            self.storage_offset_alignment_rows(),
            storage_limit,
            (matrix.as_slice().len() as u64).saturating_mul(4),
        )?;
        let multi = partitions.len() > 1;
        let slice = matrix.as_slice();
        let mut segments = Vec::with_capacity(partitions.len());
        let mut total_vram = 0u64;
        for (row_offset, seg_rows) in partitions {
            let uniforms = MatvecUniforms {
                rows: seg_rows as u32,
                cols: cols as u32,
                group_size: 1,
                group_shift: 0,
            };
            let mat_f32: Vec<f32> = slice[row_offset * cols..(row_offset + seg_rows) * cols]
                .iter()
                .map(|&v| v as f32)
                .collect();
            let bytes = bytemuck::cast_slice::<f32, u8>(&mat_f32);
            self.check_storage_bytes_with_limit(Some(bytes.len() as u64), storage_limit)?;
            self.check_storage_bytes_with_limit(Some((seg_rows as u64) * 4), storage_limit)?;
            let uniform_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("persist-f32-dims"),
                    contents: bytemuck::bytes_of(&uniforms),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let mat_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("persist-f32-weights"),
                    contents: bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("persist-f32-bg"),
                layout: &self.bgl_f32,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: mat_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.scratch_vec_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.scratch_out_binding(row_offset, seg_rows, multi),
                    },
                ],
            });
            total_vram += bytes.len() as u64 + std::mem::size_of::<MatvecUniforms>() as u64;
            segments.push(GpuMatrixSegment {
                row_offset,
                rows: seg_rows,
                bind_group,
                weight_buffers: vec![uniform_buf, mat_buf],
            });
        }
        Ok(PersistentGpuMatrix {
            engine: Arc::clone(self),
            kind: GpuMatrixKind::Fp32,
            rows,
            cols,
            hadamard: HadamardSpec::NONE,
            vram_bytes: total_vram,
            segments,
        })
    }

    /// Upload a packed `FP16` matrix persistently to GPU VRAM (2 bytes/weight, zero FP32 expansion).
    pub fn upload_fp16(
        self: &Arc<Self>,
        matrix: &Fp16Matrix,
    ) -> Result<PersistentGpuMatrix, GpuComputeError> {
        self.upload_packed_16bit_with_storage_limit(
            GpuMatrixKind::Fp16,
            matrix.rows(),
            matrix.cols(),
            matrix.raw_bits(),
            self.effective_storage_limit(),
        )
    }

    /// Upload a packed `BF16` matrix persistently to GPU VRAM (2 bytes/weight, zero FP32 expansion).
    pub fn upload_bf16(
        self: &Arc<Self>,
        matrix: &Bf16Matrix,
    ) -> Result<PersistentGpuMatrix, GpuComputeError> {
        self.upload_packed_16bit_with_storage_limit(
            GpuMatrixKind::Bf16,
            matrix.rows(),
            matrix.cols(),
            matrix.raw_bits(),
            self.effective_storage_limit(),
        )
    }

    fn upload_packed_16bit_with_storage_limit(
        self: &Arc<Self>,
        kind: GpuMatrixKind,
        rows: usize,
        cols: usize,
        raw_bits: &[u16],
        storage_limit: u64,
    ) -> Result<PersistentGpuMatrix, GpuComputeError> {
        Self::check_scratch_dims(rows, cols)?;
        use wgpu::util::DeviceExt;
        let storage_limit = self.effective_storage_limit().min(storage_limit);
        let bytes_per_row = (cols as u64).saturating_mul(2).max(4);
        let usable = storage_limit.saturating_sub(4);
        let max_seg_rows = usize::try_from(usable / bytes_per_row).unwrap_or(usize::MAX);
        let partitions = Self::partition_rows_for_limit(
            rows,
            max_seg_rows,
            self.storage_offset_alignment_rows(),
            storage_limit,
            (raw_bits.len() as u64).saturating_mul(2),
        )?;
        let multi = partitions.len() > 1;
        let mut segments = Vec::with_capacity(partitions.len());
        let mut total_vram = 0u64;
        for (row_offset, seg_rows) in partitions {
            let uniforms = MatvecUniforms {
                rows: seg_rows as u32,
                cols: cols as u32,
                group_size: 1,
                group_shift: 0,
            };
            let packed = pack_u16_u32(&raw_bits[row_offset * cols..(row_offset + seg_rows) * cols]);
            let bytes = bytemuck::cast_slice::<u32, u8>(&packed);
            self.check_storage_bytes_with_limit(Some(bytes.len() as u64), storage_limit)?;
            self.check_storage_bytes_with_limit(Some((seg_rows as u64) * 4), storage_limit)?;
            let uniform_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("persist-16b-dims"),
                    contents: bytemuck::bytes_of(&uniforms),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let mat_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("persist-16b-weights"),
                    contents: bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("persist-16b-bg"),
                layout: &self.bgl_f32,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: mat_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.scratch_vec_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.scratch_out_binding(row_offset, seg_rows, multi),
                    },
                ],
            });
            total_vram += bytes.len() as u64 + std::mem::size_of::<MatvecUniforms>() as u64;
            segments.push(GpuMatrixSegment {
                row_offset,
                rows: seg_rows,
                bind_group,
                weight_buffers: vec![uniform_buf, mat_buf],
            });
        }
        Ok(PersistentGpuMatrix {
            engine: Arc::clone(self),
            kind,
            rows,
            cols,
            hadamard: HadamardSpec::NONE,
            vram_bytes: total_vram,
            segments,
        })
    }

    fn quant_flat_row_align(&self, cols: usize, group_size: usize) -> usize {
        let base = self.storage_offset_alignment_rows();
        let unit = lcm_usize(group_size.max(1), 8);
        let row_step = unit / gcd_usize(cols.max(1), unit);
        let align_with_scales =
            if (row_step.saturating_mul(cols) / group_size.max(1)).is_multiple_of(2) {
                row_step
            } else {
                row_step.saturating_mul(2)
            };
        lcm_usize(base, align_with_scales)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_quant_2buf_matrix(
        self: &Arc<Self>,
        kind: GpuMatrixKind,
        rows: usize,
        cols: usize,
        group_size: usize,
        hadamard: HadamardSpec,
        partitions: Vec<(usize, usize)>,
        storage_limit: u64,
        mut slice_segment: impl FnMut(usize, usize) -> (Vec<u32>, Vec<u32>),
    ) -> Result<PersistentGpuMatrix, GpuComputeError> {
        use wgpu::util::DeviceExt;
        let multi = partitions.len() > 1;
        let mut segments = Vec::with_capacity(partitions.len());
        let mut total_vram = 0u64;
        for (row_offset, seg_rows) in partitions {
            let (packed_weights, packed_scales) = slice_segment(row_offset, seg_rows);
            let uniforms = MatvecUniforms {
                rows: seg_rows as u32,
                cols: cols as u32,
                group_size: group_size as u32,
                group_shift: group_shift_for(group_size as u32),
            };
            let w_bytes = bytemuck::cast_slice::<u32, u8>(&packed_weights);
            let s_bytes = bytemuck::cast_slice::<u32, u8>(&packed_scales);
            self.check_storage_bytes_with_limit(Some(w_bytes.len() as u64), storage_limit)?;
            self.check_storage_bytes_with_limit(Some(s_bytes.len() as u64), storage_limit)?;
            self.check_storage_bytes_with_limit(Some((seg_rows as u64) * 4), storage_limit)?;
            let uniform_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("persist-q-dims"),
                    contents: bytemuck::bytes_of(&uniforms),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let weights_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("persist-q-weights"),
                    contents: w_bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let scales_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("persist-q-scales"),
                    contents: s_bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("persist-q-bg"),
                layout: &self.bgl_quant,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: weights_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: scales_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.scratch_vec_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.scratch_out_binding(row_offset, seg_rows, multi),
                    },
                ],
            });
            total_vram += w_bytes.len() as u64
                + s_bytes.len() as u64
                + std::mem::size_of::<MatvecUniforms>() as u64;
            segments.push(GpuMatrixSegment {
                row_offset,
                rows: seg_rows,
                bind_group,
                weight_buffers: vec![uniform_buf, weights_buf, scales_buf],
            });
        }
        Ok(PersistentGpuMatrix {
            engine: Arc::clone(self),
            kind,
            rows,
            cols,
            hadamard,
            vram_bytes: total_vram,
            segments,
        })
    }

    /// Upload a compressed `INT8_SYM` matrix persistently to GPU VRAM (~1.03 bytes/weight).
    pub fn upload_int8_sym(
        self: &Arc<Self>,
        matrix: &Int8SymMatrix,
    ) -> Result<PersistentGpuMatrix, GpuComputeError> {
        self.upload_int8_sym_with_storage_limit(matrix, self.effective_storage_limit())
    }

    fn upload_int8_sym_with_storage_limit(
        self: &Arc<Self>,
        matrix: &Int8SymMatrix,
        storage_limit: u64,
    ) -> Result<PersistentGpuMatrix, GpuComputeError> {
        let rows = matrix.rows();
        let cols = matrix.cols();
        let g = matrix.group_size();
        Self::check_scratch_dims(rows, cols)?;
        let storage_limit = self.effective_storage_limit().min(storage_limit);
        let w_row = cols as u64;
        let usable = storage_limit.saturating_sub(4);
        let max_seg_rows = usize::try_from(usable / w_row.max(4)).unwrap_or(usize::MAX);
        let partitions = Self::partition_rows_for_limit(
            rows,
            max_seg_rows,
            self.quant_flat_row_align(cols, g),
            storage_limit,
            (matrix.codes().len() as u64).max(4),
        )?;
        self.build_quant_2buf_matrix(
            GpuMatrixKind::Int8Sym,
            rows,
            cols,
            g,
            HadamardSpec::NONE,
            partitions,
            storage_limit,
            |row_offset, seg_rows| {
                let c_start = row_offset * cols;
                let c_end = (row_offset + seg_rows) * cols;
                let code_bytes: Vec<u8> = matrix.codes()[c_start..c_end]
                    .iter()
                    .map(|&q| q as u8)
                    .collect();
                let s_start = c_start / g;
                let s_end = c_end.div_ceil(g);
                (
                    pack_bytes_u32(&code_bytes),
                    pack_u16_u32(&matrix.scales_f16()[s_start..s_end]),
                )
            },
        )
    }

    /// Upload a compressed `Q4_0 (INT4_SYM)` matrix persistently to GPU VRAM (~0.56 bytes/weight).
    pub fn upload_int4_sym(
        self: &Arc<Self>,
        matrix: &Int4SymGroupMatrix,
    ) -> Result<PersistentGpuMatrix, GpuComputeError> {
        self.upload_int4_sym_with_storage_limit(matrix, self.effective_storage_limit())
    }

    fn upload_int4_sym_with_storage_limit(
        self: &Arc<Self>,
        matrix: &Int4SymGroupMatrix,
        storage_limit: u64,
    ) -> Result<PersistentGpuMatrix, GpuComputeError> {
        let rows = matrix.rows();
        let cols = matrix.cols();
        let g = matrix.group_size();
        Self::check_scratch_dims(rows, cols)?;
        let storage_limit = self.effective_storage_limit().min(storage_limit);
        let usable = storage_limit.saturating_sub(4);
        let bpr = ((cols as u64).div_ceil(2)).max(4);
        let max_seg_rows = usize::try_from(usable / bpr).unwrap_or(usize::MAX);
        let partitions = Self::partition_rows_for_limit(
            rows,
            max_seg_rows,
            self.quant_flat_row_align(cols, g),
            storage_limit,
            (matrix.packed_nibbles().len() as u64).max(4),
        )?;
        self.build_quant_2buf_matrix(
            GpuMatrixKind::Int4Sym,
            rows,
            cols,
            g,
            HadamardSpec::NONE,
            partitions,
            storage_limit,
            |row_offset, seg_rows| {
                let e_start = row_offset * cols;
                let e_end = (row_offset + seg_rows) * cols;
                let b_start = e_start / 2;
                let b_end = e_end.div_ceil(2);
                let s_start = e_start / g;
                let s_end = e_end.div_ceil(g);
                (
                    pack_bytes_u32(&matrix.packed_nibbles()[b_start..b_end]),
                    pack_u16_u32(&matrix.scales_f16()[s_start..s_end]),
                )
            },
        )
    }

    /// Upload a compressed `Q4_1 (INT4_ASYM)` matrix persistently to GPU VRAM (~0.625 bytes/weight).
    /// Interleaves `(scale_f16, min_f16)` into a single `u32` per group for 1-instruction `unpack2x16float`.
    pub fn upload_int4_asym(
        self: &Arc<Self>,
        matrix: &Int4AsymGroupMatrix,
    ) -> Result<PersistentGpuMatrix, GpuComputeError> {
        self.upload_int4_asym_with_storage_limit(matrix, self.effective_storage_limit())
    }

    fn upload_int4_asym_with_storage_limit(
        self: &Arc<Self>,
        matrix: &Int4AsymGroupMatrix,
        storage_limit: u64,
    ) -> Result<PersistentGpuMatrix, GpuComputeError> {
        let rows = matrix.rows();
        let cols = matrix.cols();
        let g = matrix.group_size();
        Self::check_scratch_dims(rows, cols)?;
        let storage_limit = self.effective_storage_limit().min(storage_limit);
        let usable = storage_limit.saturating_sub(4);
        let bpr = ((cols as u64).div_ceil(2)).max(4);
        let max_seg_rows = usize::try_from(usable / bpr).unwrap_or(usize::MAX);
        let partitions = Self::partition_rows_for_limit(
            rows,
            max_seg_rows,
            self.quant_flat_row_align(cols, g),
            storage_limit,
            (matrix.packed_nibbles().len() as u64).max(4),
        )?;
        self.build_quant_2buf_matrix(
            GpuMatrixKind::Int4Asym,
            rows,
            cols,
            g,
            HadamardSpec::NONE,
            partitions,
            storage_limit,
            |row_offset, seg_rows| {
                let e_start = row_offset * cols;
                let e_end = (row_offset + seg_rows) * cols;
                let b_start = e_start / 2;
                let b_end = e_end.div_ceil(2);
                let s_start = e_start / g;
                let s_end = e_end.div_ceil(g);
                let packed_scale_min: Vec<u32> = matrix.scales_f16()[s_start..s_end]
                    .iter()
                    .zip(&matrix.mins_f16()[s_start..s_end])
                    .map(|(&s, &m)| u32::from(s) | (u32::from(m) << 16))
                    .collect();
                (
                    pack_bytes_u32(&matrix.packed_nibbles()[b_start..b_end]),
                    packed_scale_min,
                )
            },
        )
    }

    /// Upload a compressed `INT3_ASYM` (+ optional Hadamard) matrix persistently to GPU VRAM (~0.41-0.44 bytes/weight).
    pub fn upload_int3_asym(
        self: &Arc<Self>,
        matrix: &Int3AsymGroupMatrix,
    ) -> Result<PersistentGpuMatrix, GpuComputeError> {
        self.upload_int3_asym_with_storage_limit(matrix, self.effective_storage_limit())
    }

    fn upload_int3_asym_with_storage_limit(
        self: &Arc<Self>,
        matrix: &Int3AsymGroupMatrix,
        storage_limit: u64,
    ) -> Result<PersistentGpuMatrix, GpuComputeError> {
        let rows = matrix.rows();
        let cols = matrix.cols();
        let g = matrix.group_size();
        Self::check_scratch_dims(rows, cols)?;
        let storage_limit = self.effective_storage_limit().min(storage_limit);
        let prb = cols.div_ceil(8) * 3;
        let gpr = cols.div_ceil(g);
        let bpr = (prb as u64).max((gpr as u64) * 4).max(4);
        let usable = storage_limit.saturating_sub(4);
        let max_seg_rows = usize::try_from(usable / bpr).unwrap_or(usize::MAX);
        let partitions = Self::partition_rows_for_limit(
            rows,
            max_seg_rows,
            self.storage_offset_alignment_rows(),
            storage_limit,
            (matrix.packed().len() as u64).max(4),
        )?;
        self.build_quant_2buf_matrix(
            GpuMatrixKind::Int3Asym,
            rows,
            cols,
            g,
            matrix.hadamard(),
            partitions,
            storage_limit,
            |row_offset, seg_rows| {
                let p_start = row_offset * prb;
                let p_end = (row_offset + seg_rows) * prb;
                let s_start = row_offset * gpr;
                let s_end = (row_offset + seg_rows) * gpr;
                let packed_scale_min: Vec<u32> = matrix.scales_f16()[s_start..s_end]
                    .iter()
                    .zip(&matrix.mins_f16()[s_start..s_end])
                    .map(|(&s, &m)| u32::from(s) | (u32::from(m) << 16))
                    .collect();
                (
                    pack_bytes_u32(&matrix.packed()[p_start..p_end]),
                    packed_scale_min,
                )
            },
        )
    }

    /// Upload a compressed `INT2_ASYM` (+ optional Hadamard) matrix persistently to GPU VRAM (~0.28-0.31 bytes/weight).
    pub fn upload_int2_asym(
        self: &Arc<Self>,
        matrix: &Int2AsymGroupMatrix,
    ) -> Result<PersistentGpuMatrix, GpuComputeError> {
        self.upload_int2_asym_with_storage_limit(matrix, self.effective_storage_limit())
    }

    fn upload_int2_asym_with_storage_limit(
        self: &Arc<Self>,
        matrix: &Int2AsymGroupMatrix,
        storage_limit: u64,
    ) -> Result<PersistentGpuMatrix, GpuComputeError> {
        let rows = matrix.rows();
        let cols = matrix.cols();
        let g = matrix.group_size();
        Self::check_scratch_dims(rows, cols)?;
        let storage_limit = self.effective_storage_limit().min(storage_limit);
        let prb = cols.div_ceil(4);
        let gpr = cols.div_ceil(g);
        let bpr = (prb as u64).max((gpr as u64) * 4).max(4);
        let usable = storage_limit.saturating_sub(4);
        let max_seg_rows = usize::try_from(usable / bpr).unwrap_or(usize::MAX);
        let partitions = Self::partition_rows_for_limit(
            rows,
            max_seg_rows,
            self.storage_offset_alignment_rows(),
            storage_limit,
            (matrix.packed().len() as u64).max(4),
        )?;
        self.build_quant_2buf_matrix(
            GpuMatrixKind::Int2Asym,
            rows,
            cols,
            g,
            matrix.hadamard(),
            partitions,
            storage_limit,
            |row_offset, seg_rows| {
                let p_start = row_offset * prb;
                let p_end = (row_offset + seg_rows) * prb;
                let s_start = row_offset * gpr;
                let s_end = (row_offset + seg_rows) * gpr;
                let packed_scale_min: Vec<u32> = matrix.scales_f16()[s_start..s_end]
                    .iter()
                    .zip(&matrix.mins_f16()[s_start..s_end])
                    .map(|(&s, &m)| u32::from(s) | (u32::from(m) << 16))
                    .collect();
                (
                    pack_bytes_u32(&matrix.packed()[p_start..p_end]),
                    packed_scale_min,
                )
            },
        )
    }

    /// Upload a packed base-3 `TERNARY_PACKED` (+ optional Hadamard) matrix persistently to GPU VRAM (~0.21-0.23 bytes/weight).
    pub fn upload_ternary_packed(
        self: &Arc<Self>,
        matrix: &TernaryPackedMatrix,
    ) -> Result<PersistentGpuMatrix, GpuComputeError> {
        self.upload_ternary_packed_with_storage_limit(matrix, self.effective_storage_limit())
    }

    fn upload_ternary_packed_with_storage_limit(
        self: &Arc<Self>,
        matrix: &TernaryPackedMatrix,
        storage_limit: u64,
    ) -> Result<PersistentGpuMatrix, GpuComputeError> {
        let rows = matrix.rows();
        let cols = matrix.cols();
        let g = matrix.group_size();
        Self::check_scratch_dims(rows, cols)?;
        let storage_limit = self.effective_storage_limit().min(storage_limit);
        let prb = cols.div_ceil(5);
        let gpr = cols.div_ceil(g);
        let bpr = (prb as u64).max((gpr as u64) * 2).max(4);
        let usable = storage_limit.saturating_sub(4);
        let max_seg_rows = usize::try_from(usable / bpr).unwrap_or(usize::MAX);
        let partitions = Self::partition_rows_for_limit(
            rows,
            max_seg_rows,
            self.storage_offset_alignment_rows(),
            storage_limit,
            (matrix.packed().len() as u64).max(4),
        )?;
        self.build_quant_2buf_matrix(
            GpuMatrixKind::TernaryPacked,
            rows,
            cols,
            g,
            matrix.hadamard(),
            partitions,
            storage_limit,
            |row_offset, seg_rows| {
                let p_start = row_offset * prb;
                let p_end = (row_offset + seg_rows) * prb;
                let s_start = row_offset * gpr;
                let s_end = (row_offset + seg_rows) * gpr;
                (
                    pack_bytes_u32(&matrix.packed()[p_start..p_end]),
                    pack_u16_u32(&matrix.scales_f16()[s_start..s_end]),
                )
            },
        )
    }

    /// Upload a learned 1/2-stage `VectorQuantMatrix` (RVQ / AQLM + optional Hadamard) persistently to GPU VRAM.
    pub fn upload_vector_quant(
        self: &Arc<Self>,
        matrix: &VectorQuantMatrix,
    ) -> Result<PersistentGpuMatrix, GpuComputeError> {
        self.upload_vector_quant_with_storage_limit(matrix, self.effective_storage_limit())
    }

    fn upload_vector_quant_with_storage_limit(
        self: &Arc<Self>,
        matrix: &VectorQuantMatrix,
        storage_limit: u64,
    ) -> Result<PersistentGpuMatrix, GpuComputeError> {
        let rows = matrix.rows();
        let cols = matrix.cols();
        Self::check_scratch_dims(rows, cols)?;
        use wgpu::util::DeviceExt;
        let storage_limit = self.effective_storage_limit().min(storage_limit);
        let spr = cols.div_ceil(matrix.subvec_dim());
        let gpr = cols.div_ceil(matrix.group_size());
        let cpr = spr * matrix.num_stages();
        let packed_cb = pack_u16_u32(matrix.codebooks_f16());
        let cb_bytes = bytemuck::cast_slice::<u32, u8>(&packed_cb);
        self.check_storage_bytes_with_limit(Some(cb_bytes.len() as u64), storage_limit)?;
        let bpr = (cpr as u64).max((gpr as u64) * 2).max(4);
        let usable = storage_limit.saturating_sub(4);
        let max_seg_rows = usize::try_from(usable / bpr).unwrap_or(usize::MAX);
        let partitions = Self::partition_rows_for_limit(
            rows,
            max_seg_rows,
            self.storage_offset_alignment_rows(),
            storage_limit,
            (matrix.codes().len() as u64).max(4),
        )?;
        let multi = partitions.len() > 1;
        let mut segments = Vec::with_capacity(partitions.len());
        let mut total_vram = 0u64;
        for (row_offset, seg_rows) in partitions {
            let uniforms = VqMatvecUniforms {
                rows: seg_rows as u32,
                cols: cols as u32,
                subvec_dim: matrix.subvec_dim() as u32,
                codebook_size: matrix.codebook_size() as u32,
                num_stages: matrix.num_stages() as u32,
                group_size: matrix.group_size() as u32,
                spr: spr as u32,
                gpr: gpr as u32,
            };
            let s_start = row_offset * gpr;
            let s_end = (row_offset + seg_rows) * gpr;
            let c_start = row_offset * cpr;
            let c_end = (row_offset + seg_rows) * cpr;
            let packed_scales = pack_u16_u32(&matrix.scales_f16()[s_start..s_end]);
            let packed_codes = pack_bytes_u32(&matrix.codes()[c_start..c_end]);
            let s_bytes = bytemuck::cast_slice::<u32, u8>(&packed_scales);
            let c_bytes = bytemuck::cast_slice::<u32, u8>(&packed_codes);
            self.check_storage_bytes_with_limit(Some(s_bytes.len() as u64), storage_limit)?;
            self.check_storage_bytes_with_limit(Some(c_bytes.len() as u64), storage_limit)?;
            self.check_storage_bytes_with_limit(Some((seg_rows as u64) * 4), storage_limit)?;

            let uniform_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("persist-vq-dims"),
                    contents: bytemuck::bytes_of(&uniforms),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let cb_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("persist-vq-codebooks"),
                    contents: cb_bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let scales_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("persist-vq-scales"),
                    contents: s_bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let codes_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("persist-vq-codes"),
                    contents: c_bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("persist-vq-bg"),
                layout: &self.bgl_vq,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: cb_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: scales_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: codes_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.scratch_vec_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: self.scratch_out_binding(row_offset, seg_rows, multi),
                    },
                ],
            });
            total_vram += (cb_bytes.len()
                + s_bytes.len()
                + c_bytes.len()
                + std::mem::size_of::<VqMatvecUniforms>()) as u64;
            segments.push(GpuMatrixSegment {
                row_offset,
                rows: seg_rows,
                bind_group,
                weight_buffers: vec![uniform_buf, cb_buf, scales_buf, codes_buf],
            });
        }
        Ok(PersistentGpuMatrix {
            engine: Arc::clone(self),
            kind: GpuMatrixKind::VectorQuant,
            rows,
            cols,
            hadamard: matrix.hadamard(),
            vram_bytes: total_vram,
            segments,
        })
    }

    /// Upload a [`QuantizedFactor`] (used by SVD and RMQ Shared-Basis/Core latents) persistently to VRAM.
    pub fn upload_quantized_factor(
        self: &Arc<Self>,
        factor: &QuantizedFactor,
    ) -> Result<PersistentGpuMatrix, GpuComputeError> {
        match factor {
            QuantizedFactor::Fp32(m) => self.upload_f32(m),
            QuantizedFactor::Fp16(m) => self.upload_fp16(m),
            QuantizedFactor::Int8Sym(m) => self.upload_int8_sym(m),
        }
    }

    fn dispatch_and_readback(
        &self,
        pipeline: &wgpu::ComputePipeline,
        bind_group: &wgpu::BindGroup,
        rows: u32,
        out_buf: &wgpu::Buffer,
        readback_buf: &wgpu::Buffer,
        out_bytes: u64,
    ) -> Result<Vec<f64>, GpuComputeError> {
        self.dispatch_dispatches_and_readback(
            pipeline,
            &[(bind_group, rows.div_ceil(8))],
            out_buf,
            readback_buf,
            out_bytes,
        )
    }

    fn dispatch_segments_and_readback(
        &self,
        pipeline: &wgpu::ComputePipeline,
        segments: &[GpuMatrixSegment],
        out_buf: &wgpu::Buffer,
        readback_buf: &wgpu::Buffer,
        out_bytes: u64,
    ) -> Result<Vec<f64>, GpuComputeError> {
        let dispatches: Vec<(&wgpu::BindGroup, u32)> = segments
            .iter()
            .map(|seg| (&seg.bind_group, (seg.rows as u32).div_ceil(8)))
            .collect();
        self.dispatch_dispatches_and_readback(
            pipeline,
            &dispatches,
            out_buf,
            readback_buf,
            out_bytes,
        )
    }

    fn dispatch_dispatches_and_readback(
        &self,
        pipeline: &wgpu::ComputePipeline,
        dispatches: &[(&wgpu::BindGroup, u32)],
        out_buf: &wgpu::Buffer,
        readback_buf: &wgpu::Buffer,
        out_bytes: u64,
    ) -> Result<Vec<f64>, GpuComputeError> {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("qml-matvec-encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("qml-matvec-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            for &(bind_group, wg_x) in dispatches {
                pass.set_bind_group(0, bind_group, &[]);
                pass.dispatch_workgroups(wg_x, 1, 1);
            }
        }
        encoder.copy_buffer_to_buffer(out_buf, 0, readback_buf, 0, out_bytes);
        self.queue.submit(Some(encoder.finish()));

        let slice = readback_buf.slice(0..out_bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| GpuComputeError::BufferMapFailed(e.to_string()))?
            .map_err(|e| GpuComputeError::BufferMapFailed(format!("{e:?}")))?;

        let data = slice.get_mapped_range();
        let floats: &[f32] = bytemuck::cast_slice(&data);
        let result: Vec<f64> = floats.iter().map(|&v| f64::from(v)).collect();
        drop(data);
        readback_buf.unmap();
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qml_core::DeterministicRng;

    #[test]
    fn hardware_probe_reports_nonzero_cpu_and_ram() {
        let report = probe_hardware();
        assert!(report.logical_cores >= 1);
        assert!(report.total_ram_bytes > 0);
        let plan = ResourcePreset::Balanced.plan(&report);
        assert!(plan.max_threads >= 1);
        assert!(plan.ram_budget_bytes >= 512 * 1024 * 1024);
    }

    #[test]
    fn wgpu_dense_and_compressed_kernels_match_cpu_reference_when_adapter_available() {
        // Initialize a single WGPU device in-process so concurrent DX12/Vulkan driver
        // initialization across parallel test threads never deadlocks.
        let Ok(engine) = WgpuMatvecEngine::try_new() else {
            // Headless CI runners without a GPU adapter cleanly skip GPU execution.
            return;
        };
        let mut rng = DeterministicRng::new(2026);
        let rows = 128;
        let cols = 96;
        let mat = DenseMatrix::from_flat(
            rows,
            cols,
            (0..rows * cols).map(|_| rng.next_normal() * 0.25).collect(),
        )
        .unwrap();
        let x: Vec<f64> = (0..cols).map(|_| rng.next_normal()).collect();

        // 1. Dense FP32 on GPU vs CPU
        let cpu = mat.matvec(&x).unwrap();
        let gpu = engine.matvec(&mat, &x).unwrap();
        assert_eq!(cpu.len(), gpu.len());
        let max_err = cpu
            .iter()
            .zip(&gpu)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_err < 1e-4,
            "WGPU matvec on {} ({}) diverged from CPU: max_err={max_err}",
            engine.adapter_name(),
            engine.backend_name()
        );

        // 2. Direct compressed INT8_SYM on GPU vs CPU
        let q8 = Int8SymMatrix::quantize(&mat, 64).unwrap();
        let cpu8 = q8.matvec(&x).unwrap();
        let gpu8 = engine.matvec_int8_sym(&q8, &x).unwrap();
        let err8 = cpu8
            .iter()
            .zip(&gpu8)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            err8 < 1e-4,
            "WGPU INT8_SYM matvec diverged from CPU: max_err={err8}"
        );

        // 3. Direct compressed Q4_0 (INT4_SYM) on GPU vs CPU
        let q4 = Int4SymGroupMatrix::quantize(&mat, 32).unwrap();
        let cpu4 = q4.matvec(&x).unwrap();
        let gpu4 = engine.matvec_int4_sym(&q4, &x).unwrap();
        let err4 = cpu4
            .iter()
            .zip(&gpu4)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            err4 < 1e-4,
            "WGPU Q4_0 (INT4_SYM) matvec diverged from CPU: max_err={err4}"
        );

        // 4. Persistent GPU-resident compressed operators (FP32, FP16, BF16, INT8, Q4_0, Q4_1,
        //    plus PROJECT RESONANCE INT3+Hadamard, INT2+Hadamard, and Ternary+Hadamard)
        //    reused across multiple input vectors with zero per-call weight uploads.
        let engine = Arc::new(engine);
        let fp16 = Fp16Matrix::quantize(&mat);
        let bf16 = Bf16Matrix::quantize(&mat);
        let q4_1 = Int4AsymGroupMatrix::quantize(&mat, 32).unwrap();
        let had = HadamardSpec::new(64, 0xCAFE);
        let q3_had = Int3AsymGroupMatrix::quantize(&mat, 64, had).unwrap();
        let q2_had = Int2AsymGroupMatrix::quantize(&mat, 64, had).unwrap();
        let tern_had = TernaryPackedMatrix::quantize(&mat, 64, had).unwrap();
        let vq_had = VectorQuantMatrix::fit(&mat, 8, 64, 2, 64, had, 1234).unwrap();

        let p_f32 = engine.upload_f32(&mat).unwrap();
        let p_fp16 = engine.upload_fp16(&fp16).unwrap();
        let p_bf16 = engine.upload_bf16(&bf16).unwrap();
        let p_q8 = engine.upload_int8_sym(&q8).unwrap();
        let p_q4_0 = engine.upload_int4_sym(&q4).unwrap();
        let p_q4_1 = engine.upload_int4_asym(&q4_1).unwrap();
        let p_q3 = engine.upload_int3_asym(&q3_had).unwrap();
        let p_q2 = engine.upload_int2_asym(&q2_had).unwrap();
        let p_tern = engine.upload_ternary_packed(&tern_had).unwrap();
        let p_vq = engine.upload_vector_quant(&vq_had).unwrap();

        assert!(p_q4_0.vram_bytes() < p_f32.vram_bytes() / 5);
        assert!(p_q2.vram_bytes() < p_q4_0.vram_bytes());
        assert!(p_tern.vram_bytes() < p_q2.vram_bytes());
        assert!(p_q8.vram_bytes() < p_f32.vram_bytes() / 3);
        assert!(p_bf16.vram_bytes() <= p_f32.vram_bytes() / 2 + 64);

        let x2: Vec<f64> = (0..cols).map(|_| rng.next_normal()).collect();
        for probe in [&x, &x2] {
            let checks: [(&str, Vec<f64>, Vec<f64>); 10] = [
                (
                    "FP32",
                    mat.matvec(probe).unwrap(),
                    p_f32.matvec(probe).unwrap(),
                ),
                (
                    "FP16",
                    fp16.matvec(probe).unwrap(),
                    p_fp16.matvec(probe).unwrap(),
                ),
                (
                    "BF16",
                    bf16.matvec(probe).unwrap(),
                    p_bf16.matvec(probe).unwrap(),
                ),
                (
                    "INT8",
                    q8.matvec(probe).unwrap(),
                    p_q8.matvec(probe).unwrap(),
                ),
                (
                    "Q4_0",
                    q4.matvec(probe).unwrap(),
                    p_q4_0.matvec(probe).unwrap(),
                ),
                (
                    "Q4_1",
                    q4_1.matvec(probe).unwrap(),
                    p_q4_1.matvec(probe).unwrap(),
                ),
                (
                    "INT3_HADAMARD",
                    q3_had.matvec(probe).unwrap(),
                    p_q3.matvec(probe).unwrap(),
                ),
                (
                    "INT2_HADAMARD",
                    q2_had.matvec(probe).unwrap(),
                    p_q2.matvec(probe).unwrap(),
                ),
                (
                    "TERNARY_HADAMARD",
                    tern_had.matvec(probe).unwrap(),
                    p_tern.matvec(probe).unwrap(),
                ),
                (
                    "VQ_RVQ2_HADAMARD",
                    vq_had.matvec(probe).unwrap(),
                    p_vq.matvec(probe).unwrap(),
                ),
            ];
            for (name, cpu_y, gpu_y) in checks {
                let err = cpu_y
                    .iter()
                    .zip(&gpu_y)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    err < 1e-4,
                    "Persistent GPU {name} matvec diverged from CPU: max_err={err}"
                );
            }
        }
    }
}

#[cfg(test)]
mod storage_admission_tests {
    use super::*;
    #[test]
    fn storage_limits_checked_before_allocation() {
        assert!(validate_storage_buffer_bytes(Some(128), 128, 256).is_ok());
        assert!(validate_storage_buffer_bytes(Some(129), 128, 256).is_err());
        assert!(validate_storage_buffer_bytes(Some(129), 256, 128).is_err());
        assert!(validate_storage_buffer_bytes(Some(0), 256, 256).is_err());
        assert!(validate_storage_buffer_bytes(None, 256, 256).is_err());
    }

    #[test]
    fn segmented_gpu_upload_matches_single_buffer_and_cpu_reference() {
        use qml_core::DeterministicRng;
        let Ok(engine) = WgpuMatvecEngine::try_new() else {
            return;
        };
        let engine = Arc::new(engine);
        let mut rng = DeterministicRng::new(0x5E60);
        // 192 rows x 256 cols: row_align = 64 -> 3 segments when max_storage is capped below
        // single-buffer size (bf16 = 96 KiB -> limit 36 KiB; int3 = ~24 KiB -> limit 10 KiB).
        let rows = 192;
        let cols = 256;
        let mat = DenseMatrix::from_flat(
            rows,
            cols,
            (0..rows * cols).map(|_| rng.next_normal() * 0.2).collect(),
        )
        .unwrap();
        let x: Vec<f64> = (0..cols).map(|_| rng.next_normal()).collect();

        let bf16 = Bf16Matrix::quantize(&mat);
        let bf16_full = engine.upload_bf16(&bf16).unwrap();
        let bf16_seg = engine
            .upload_packed_16bit_with_storage_limit(
                GpuMatrixKind::Bf16,
                bf16.rows(),
                bf16.cols(),
                bf16.raw_bits(),
                36 * 1024,
            )
            .unwrap();
        assert!(bf16_seg.segment_count() >= 3);
        let y_bf16_cpu = bf16.matvec(&x).unwrap();
        let y_bf16_full = bf16_full.matvec(&x).unwrap();
        let y_bf16_seg = bf16_seg.matvec(&x).unwrap();
        for (a, b) in y_bf16_full.iter().zip(&y_bf16_seg) {
            assert!(
                (a - b).abs() < 1e-6,
                "BF16 segmented vs full mismatch: {a} vs {b}"
            );
        }
        let max_bf16_cpu = y_bf16_cpu
            .iter()
            .zip(&y_bf16_seg)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_bf16_cpu < 1e-4);

        let q4 = Int4SymGroupMatrix::quantize(&mat, 64).unwrap();
        let q4_full = engine.upload_int4_sym(&q4).unwrap();
        let q4_seg = engine
            .upload_int4_sym_with_storage_limit(&q4, 12 * 1024)
            .unwrap();
        assert!(q4_seg.segment_count() >= 2);
        let y_q4_full = q4_full.matvec(&x).unwrap();
        let y_q4_seg = q4_seg.matvec(&x).unwrap();
        for (a, b) in y_q4_full.iter().zip(&y_q4_seg) {
            assert!(
                (a - b).abs() < 1e-6,
                "INT4 segmented vs full mismatch: {a} vs {b}"
            );
        }

        let had = HadamardSpec::new(64, 0xCAFE);
        let q3 = Int3AsymGroupMatrix::quantize(&mat, 128, had).unwrap();
        let q3_full = engine.upload_int3_asym(&q3).unwrap();
        let q3_seg = engine
            .upload_int3_asym_with_storage_limit(&q3, 10 * 1024)
            .unwrap();
        assert!(q3_seg.segment_count() >= 2);
        let y_q3_full = q3_full.matvec(&x).unwrap();
        let y_q3_seg = q3_seg.matvec(&x).unwrap();
        for (a, b) in y_q3_full.iter().zip(&y_q3_seg) {
            assert!(
                (a - b).abs() < 1e-6,
                "INT3 segmented vs full mismatch: {a} vs {b}"
            );
        }
    }
}
