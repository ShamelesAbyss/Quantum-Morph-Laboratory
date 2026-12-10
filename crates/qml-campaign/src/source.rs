//! Source inspection (stage 1) and architecture admission (stage 2).

use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SourceFile {
    pub file: String,
    pub bytes: u64,
    pub tensors: usize,
    pub parameters: u64,
    /// `None` when hashing was not requested.
    pub sha256: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SourceManifest {
    pub format: String,
    pub source: String,
    pub source_model_id: Option<String>,
    pub source_revision: Option<String>,
    pub files: Vec<SourceFile>,
    pub total_bytes: u64,
    pub total_parameters: u64,
    pub dtypes: Vec<String>,
    pub model_type: Option<String>,
    pub architectures: Vec<String>,
    pub config_sha256: String,
    pub tokenizer_sha256: String,
    #[serde(default)]
    pub index_sha256: Option<String>,
    #[serde(default)]
    pub custom_corpus_sha256: Option<String>,
    pub license_note: String,
}

/// Admission result for the configured architecture.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdmissionReport {
    pub admitted: bool,
    pub model_type: Option<String>,
    pub detail: String,
    pub num_layers: Option<usize>,
    pub hidden_size: Option<usize>,
    pub vocab_size: Option<usize>,
    pub hybrid: bool,
}

/// Planning estimates shown before a campaign starts. These are arithmetic estimates from file
/// sizes and target bpp, labelled as such, and are never recorded as measurements.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResourceEstimate {
    pub source_bytes: u64,
    pub parameters: u64,
    /// Sum over selected profiles of `parameters × target_bpp / 8`.
    pub estimated_artifact_bytes: u64,
    /// Largest single profile (the peak scratch need, since profiles run sequentially).
    pub estimated_peak_scratch_bytes: u64,
    pub output_volume_free_bytes: Option<u64>,
    pub host_total_ram_bytes: u64,
    pub warnings: Vec<String>,
}

/// Resolve the checkpoint files of a source (file, sharded directory, or index JSON).
pub fn resolve_source_files(source: &Path) -> Result<Vec<PathBuf>, String> {
    let index = if source.is_dir() {
        let idx = source.join("model.safetensors.index.json");
        idx.exists().then_some(idx)
    } else if source
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.ends_with(".index.json"))
    {
        Some(source.to_path_buf())
    } else {
        None
    };
    if let Some(idx) = index {
        let dir = idx.parent().unwrap_or(Path::new(".")).to_path_buf();
        let meta = std::fs::metadata(&idx).map_err(|e| format!("{}: {e}", idx.display()))?;
        if meta.len() > 64 * 1024 * 1024 {
            return Err("index JSON exceeds 64 MiB".into());
        }
        let v: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&idx).map_err(|e| format!("{}: {e}", idx.display()))?,
        )
        .map_err(|e| format!("invalid index JSON: {e}"))?;
        let map = v
            .get("weight_map")
            .and_then(|m| m.as_object())
            .ok_or("index JSON has no weight_map")?;
        let mut names = BTreeSet::new();
        for f in map.values().filter_map(|f| f.as_str()) {
            if f.contains(['/', '\\']) || f.contains("..") {
                return Err(format!("unsafe shard name in index: {f}"));
            }
            names.insert(f.to_owned());
        }
        if names.is_empty() {
            return Err("index JSON lists no shards".into());
        }
        return Ok(names.into_iter().map(|n| dir.join(n)).collect());
    }
    if source.is_dir() {
        let mut files: Vec<PathBuf> = std::fs::read_dir(source)
            .map_err(|e| format!("{}: {e}", source.display()))?
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| {
                p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("safetensors")
            })
            .collect();
        files.sort();
        if files.is_empty() {
            return Err(format!("no .safetensors files in {}", source.display()));
        }
        return Ok(files);
    }
    if source.is_file() {
        return Ok(vec![source.to_path_buf()]);
    }
    Err(format!("source not found: {}", source.display()))
}

/// Inspect headers (no payload reads) and optionally hash every file.
pub fn inspect_source(
    config: &crate::CampaignConfig,
    cancel: &dyn Fn() -> bool,
    mut on_progress: impl FnMut(f64, &str),
) -> Result<SourceManifest, String> {
    let files = resolve_source_files(&config.source)?;
    let mut out = Vec::new();
    let mut dtypes = BTreeSet::new();
    let n = files.len();
    for (i, f) in files.iter().enumerate() {
        if cancel() {
            return Err("cancelled".into());
        }
        let name = f
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        on_progress(i as f64 / n as f64, &name);
        let file = std::fs::File::open(f).map_err(|e| format!("{}: {e}", f.display()))?;
        let meta = qml_model::inspect_safetensors(std::io::BufReader::new(file))
            .map_err(|e| format!("{}: {e}", f.display()))?;
        let mut params = 0u64;
        for t in &meta.tensors {
            dtypes.insert(t.dtype.clone());
            params = params.saturating_add(t.shape.iter().product::<u64>());
        }
        let sha256 = if config.hash_source {
            on_progress(i as f64 / n as f64, &format!("SHA-256 {name}"));
            Some(crate::layout::sha256_file(f).map_err(|e| format!("{}: {e}", f.display()))?)
        } else {
            None
        };
        out.push(SourceFile {
            file: name,
            bytes: meta.file_bytes,
            tensors: meta.tensors.len(),
            parameters: params,
            sha256,
        });
    }
    let cfg_bytes = std::fs::read(&config.config_json)
        .map_err(|e| format!("{}: {e}", config.config_json.display()))?;
    let cfg: serde_json::Value =
        serde_json::from_slice(&cfg_bytes).map_err(|e| format!("invalid config.json: {e}"))?;
    let tok_sha = crate::layout::sha256_file(&config.tokenizer_json)
        .map_err(|e| format!("{}: {e}", config.tokenizer_json.display()))?;
    Ok(SourceManifest {
        format: "qml-source-manifest-v1".into(),
        index_sha256: {
            let p = if config.source.is_dir() {
                config.source.join("model.safetensors.index.json")
            } else {
                config.source.clone()
            };
            if p.is_file() && p.extension().is_some_and(|ext| ext == "json") {
                Some(crate::layout::sha256_file(&p).map_err(|e| e.to_string())?)
            } else {
                None
            }
        },
        custom_corpus_sha256: config
            .calibration_file
            .as_deref()
            .map(crate::layout::sha256_file)
            .transpose()
            .map_err(|e| e.to_string())?,
        source: config.source.display().to_string(),
        source_model_id: config.source_model_id.clone(),
        source_revision: config.source_revision.clone(),
        total_bytes: out.iter().map(|f| f.bytes).sum(),
        total_parameters: out.iter().map(|f| f.parameters).sum(),
        files: out,
        dtypes: dtypes.into_iter().collect(),
        model_type: cfg
            .get("model_type")
            .and_then(|v| v.as_str())
            .map(str::to_owned),
        architectures: cfg
            .get("architectures")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default(),
        config_sha256: qml_core::sha256_hex(&cfg_bytes),
        tokenizer_sha256: tok_sha,
        license_note: "See the source model's license; QMF artifacts inherit it.".into(),
    })
}

/// Header-only scan (no hashing, no payload reads): `(total_bytes, total_parameters, files)`.
pub fn quick_scan(source: &Path) -> Result<(u64, u64, usize), String> {
    let files = resolve_source_files(source)?;
    let (mut bytes, mut params) = (0u64, 0u64);
    for f in &files {
        let file = std::fs::File::open(f).map_err(|e| format!("{}: {e}", f.display()))?;
        let meta = qml_model::inspect_safetensors(std::io::BufReader::new(file))
            .map_err(|e| format!("{}: {e}", f.display()))?;
        bytes = bytes.saturating_add(meta.file_bytes);
        for t in &meta.tensors {
            params = params.saturating_add(t.shape.iter().product::<u64>());
        }
    }
    Ok((bytes, params, files.len()))
}

/// Run the native runtime admission check on `config.json`.
pub fn admit_architecture(config_json: &Path) -> AdmissionReport {
    let bytes = match std::fs::read(config_json) {
        Ok(b) => b,
        Err(e) => {
            return AdmissionReport {
                admitted: false,
                model_type: None,
                detail: format!("{}: {e}", config_json.display()),
                num_layers: None,
                hidden_size: None,
                vocab_size: None,
                hybrid: false,
            };
        }
    };
    let model_type = serde_json::from_slice::<serde_json::Value>(&bytes)
        .ok()
        .and_then(|v| v.get("model_type")?.as_str().map(str::to_owned));
    match qml_runtime::TransformerConfig::from_hf_config_bytes(&bytes) {
        Ok(c) => AdmissionReport {
            admitted: true,
            model_type,
            detail: "admitted by the native Q-Core runtime".into(),
            num_layers: Some(c.num_layers),
            hidden_size: Some(c.hidden_size),
            vocab_size: Some(c.vocab_size),
            hybrid: c.hybrid.is_some(),
        },
        Err(e) => AdmissionReport {
            admitted: false,
            model_type,
            detail: e.to_string(),
            num_layers: None,
            hidden_size: None,
            vocab_size: None,
            hybrid: false,
        },
    }
}

/// Free bytes on the volume containing `path` (longest matching mount point).
pub fn volume_free_bytes(path: &Path) -> Option<u64> {
    let mut probe = path.to_path_buf();
    while !probe.exists() {
        probe = probe.parent()?.to_path_buf();
    }
    let probe = std::fs::canonicalize(&probe).ok()?;
    let disks = sysinfo::Disks::new_with_refreshed_list();
    disks
        .list()
        .iter()
        .filter(|d| probe.starts_with(d.mount_point()))
        .max_by_key(|d| d.mount_point().as_os_str().len())
        .map(|d| d.available_space())
}

/// Planning estimate for the selected profiles (clearly labelled estimates, not measurements).
pub fn estimate_resources(
    config: &crate::CampaignConfig,
    source_bytes: u64,
    parameters: u64,
) -> ResourceEstimate {
    let specs = crate::catalog::research_profiles();
    let sizes: Vec<u64> = config
        .profiles
        .iter()
        .filter_map(|k| specs.iter().find(|s| &s.key == k))
        .map(|s| (parameters as f64 * s.target_bpp / 8.0) as u64)
        .collect();
    let total: u64 = sizes.iter().sum();
    let peak = sizes.iter().copied().max().unwrap_or(0);
    let free = volume_free_bytes(&config.output_root);
    let mem = qml_hardware::sample_system_memory();
    let mut warnings = Vec::new();
    if let Some(f) = free {
        // Artifacts plus one in-flight scratch copy plus caches.
        let need = total.saturating_add(peak);
        if need > f {
            warnings.push(format!(
                "estimated {:.1} GiB needed on the output volume but only {:.1} GiB free",
                need as f64 / 1_073_741_824.0,
                f as f64 / 1_073_741_824.0
            ));
        }
    }
    if config.scratch_dir.is_none() {
        // Scratch defaults to the output volume; nothing extra to check.
    } else if let Some(sd) = &config.scratch_dir
        && let Some(f) = volume_free_bytes(sd)
        && peak > f
    {
        warnings.push(format!(
            "scratch volume has {:.1} GiB free; the largest profile needs about {:.1} GiB",
            f as f64 / 1_073_741_824.0,
            peak as f64 / 1_073_741_824.0
        ));
    }
    if !config.streaming_reference && source_bytes > mem.total_ram_bytes / 2 {
        warnings
            .push("source exceeds half of host RAM: enable streaming reference evaluation".into());
    }
    if config.max_threads.is_none() {
        warnings.push("no worker-thread limit set: the engine's safe default is used".into());
    }
    ResourceEstimate {
        source_bytes,
        parameters,
        estimated_artifact_bytes: total,
        estimated_peak_scratch_bytes: peak,
        output_volume_free_bytes: free,
        host_total_ram_bytes: mem.total_ram_bytes,
        warnings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_resolution_deduplicates_and_rejects_traversal() {
        let tmp = tempfile::tempdir().unwrap();
        let idx = tmp.path().join("model.safetensors.index.json");
        std::fs::write(
            &idx,
            br#"{"weight_map":{"a":"m-1.safetensors","b":"m-2.safetensors","c":"m-1.safetensors"}}"#,
        )
        .unwrap();
        let files = resolve_source_files(tmp.path()).unwrap();
        assert_eq!(files.len(), 2);
        assert_eq!(resolve_source_files(&idx).unwrap(), files);
        std::fs::write(&idx, br#"{"weight_map":{"a":"../evil.safetensors"}}"#).unwrap();
        assert!(resolve_source_files(tmp.path()).is_err());
        assert!(resolve_source_files(&tmp.path().join("missing")).is_err());
    }

    #[test]
    fn admission_reports_rejection_without_panicking() {
        let tmp = tempfile::tempdir().unwrap();
        let p = tmp.path().join("config.json");
        std::fs::write(&p, br#"{"model_type":"not-a-model"}"#).unwrap();
        let r = admit_architecture(&p);
        assert!(!r.admitted);
        assert_eq!(r.model_type.as_deref(), Some("not-a-model"));
        assert!(!admit_architecture(&tmp.path().join("none.json")).admitted);
    }
}
