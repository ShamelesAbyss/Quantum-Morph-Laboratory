//! Shareable System Observatory diagnostics report.
//!
//! The report contains hardware capabilities, engine version and measured frame timing
//! only. It deliberately omits host name, user name, file-system paths, adapter driver
//! strings that may embed paths, and any model or campaign content, so it can be pasted
//! into a public issue.

use crate::frame_stats::Percentiles;
use qml_hardware::HardwareReport;
use std::fmt::Write as _;

pub struct DiagnosticsInput<'a> {
    pub hardware: &'a HardwareReport,
    pub wgpu_ready: bool,
    pub frame_build: Option<Percentiles>,
    pub frame_interval: Option<Percentiles>,
    /// Free bytes on the volume holding application data, if measurable.
    pub app_volume_free_bytes: Option<u64>,
}

fn gib(b: u64) -> String {
    format!("{:.1} GiB", b as f64 / (1u64 << 30) as f64)
}

fn pct_line(p: Option<Percentiles>) -> String {
    match p {
        Some(p) => format!(
            "median {:.2} ms · p95 {:.2} ms · p99 {:.2} ms · max {:.2} ms ({} frames)",
            p.median_ms, p.p95_ms, p.p99_ms, p.max_ms, p.samples
        ),
        None => "no samples yet".into(),
    }
}

pub fn report(input: &DiagnosticsInput<'_>) -> String {
    let h = input.hardware;
    let mut s = String::new();
    let _ = writeln!(s, "Quantum Morph Laboratory diagnostics");
    let _ = writeln!(s, "engine: {}", qml_core::release::identity_label());
    let _ = writeln!(s, "os/arch: {} / {}", h.os, h.arch);
    let _ = writeln!(
        s,
        "cpu: {} ({} logical cores)",
        h.cpu_brand, h.logical_cores
    );
    let simd = if h.simd_features.is_empty() {
        "none detected".to_owned()
    } else {
        h.simd_features.join(", ")
    };
    let _ = writeln!(s, "simd: {simd}");
    let _ = writeln!(
        s,
        "ram: {} total · {} available at detection",
        gib(h.total_ram_bytes),
        gib(h.available_ram_bytes)
    );
    if h.gpus.is_empty() {
        let _ = writeln!(s, "gpu: no WGPU adapter detected");
    }
    for (i, g) in h.gpus.iter().enumerate() {
        let _ = writeln!(
            s,
            "gpu[{i}]: {} · {} · backend {} · vendor 0x{:04x} device 0x{:04x} · max buffer {}",
            g.name,
            g.device_type,
            g.backend,
            g.vendor_id,
            g.device_id,
            gib(g.max_buffer_size)
        );
    }
    let _ = writeln!(
        s,
        "vram: unavailable (WGPU does not report dedicated VRAM capacity or usage)"
    );
    let _ = writeln!(s, "recommended backend: {}", h.recommended_backend);
    let _ = writeln!(
        s,
        "renderer: {}",
        if input.wgpu_ready {
            "PRISM WGPU active"
        } else {
            "PRISM WGPU unavailable (software fallback)"
        }
    );
    let _ = writeln!(
        s,
        "app-data volume free: {}",
        input
            .app_volume_free_bytes
            .map_or_else(|| "unknown".into(), gib)
    );
    let _ = writeln!(s, "ui build time: {}", pct_line(input.frame_build));
    let _ = writeln!(
        s,
        "frame interval: {} (reactive repaint; idle time included)",
        pct_line(input.frame_interval)
    );
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hw() -> HardwareReport {
        HardwareReport {
            os: "linux".into(),
            arch: "x86_64".into(),
            cpu_brand: "Test CPU".into(),
            logical_cores: 8,
            simd_features: vec!["avx2".into()],
            total_ram_bytes: 16 << 30,
            available_ram_bytes: 8 << 30,
            gpus: Vec::new(),
            recommended_backend: "cpu".into(),
        }
    }

    #[test]
    fn report_has_core_fields_and_no_paths() {
        let h = hw();
        let r = report(&DiagnosticsInput {
            hardware: &h,
            wgpu_ready: false,
            frame_build: None,
            frame_interval: None,
            app_volume_free_bytes: Some(100 << 30),
        });
        assert!(r.contains(&qml_core::release::identity_label()));
        assert!(r.contains("avx2"));
        assert!(r.contains("16.0 GiB total"));
        assert!(r.contains("vram: unavailable"));
        assert!(r.contains("100.0 GiB"));
        assert!(!r.contains("home"));
        assert!(!r.contains('\\'));
    }
}
