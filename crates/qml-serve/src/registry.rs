//! Q-Hub Shared Persistent Model Registry & Durable QMF Bundle Contract.
//!
//! Shared across `qml` CLI, `QML Serve` daemon, and the PRISM / Q-Synapse desktop application.
//! Never mutates user model weights; all registry writes are atomic and bounded.

use qml_core::Sha256;
use qml_format::{QmfBudget, QmfFileReader};
use qml_runtime::TransformerConfig;
use qml_tokenizer::BpeTokenizer;
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const BUNDLE_MANIFEST_FILENAME: &str = "qml-bundle.json";
pub const BUNDLE_SCHEMA_VERSION: u32 = 1;
const MAX_REGISTRY_BYTES: u64 = 16 * 1024 * 1024;
const MAX_CONFIG_BYTES: u64 = 4 * 1024 * 1024;

/// Durable, self-describing QMF bundle contract written alongside managed QMF bundles.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct QmfBundleManifest {
    pub schema_version: u32,
    pub model_id: String,
    pub display_name: String,
    #[serde(default)]
    pub source_repo: Option<String>,
    #[serde(default)]
    pub revision: Option<String>,
    #[serde(default)]
    pub variant: Option<String>,
    pub architecture: String,
    pub representation: String,
    #[serde(default)]
    pub license: Option<String>,
    pub qmf_file: String,
    #[serde(default)]
    pub qmf_sha256: Option<String>,
    pub qmf_bytes: u64,
    pub config_file: String,
    pub tokenizer_file: String,
    pub context_limit: usize,
    pub parameter_count: u64,
    pub bits_per_parameter: f64,
    pub created_unix: u64,
}

/// One registered model artifact in the shared Q-Hub library.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RegisteredModel {
    /// Short stable identifier used in CLI (`qml run <id>`), OpenAI (`model`), and Ollama (`name`).
    pub id: String,
    pub display_name: String,
    pub qmf_path: PathBuf,
    pub config_path: PathBuf,
    pub tokenizer_path: PathBuf,
    #[serde(default)]
    pub bundle_dir: Option<PathBuf>,
    #[serde(default)]
    pub source_repo: Option<String>,
    #[serde(default)]
    pub revision: Option<String>,
    #[serde(default)]
    pub variant: Option<String>,
    pub architecture: String,
    pub representation: String,
    #[serde(default)]
    pub license: Option<String>,
    pub qmf_bytes: u64,
    #[serde(default)]
    pub qmf_sha256: Option<String>,
    pub context_limit: usize,
    pub parameter_count: u64,
    pub bits_per_parameter: f64,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub managed: bool,
    pub registered_unix: u64,
}

/// Persistent Q-Hub configuration shared by CLI, QML Serve, and Desktop.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QHubConfig {
    pub models_dir: PathBuf,
    #[serde(default)]
    pub scan_dirs: Vec<PathBuf>,
    #[serde(default = "default_serve_port")]
    pub serve_port: u16,
    #[serde(default = "default_true")]
    pub prefer_gpu: bool,
    #[serde(default = "default_true")]
    pub prefer_int8_kv: bool,
    #[serde(default)]
    pub idle_unload_secs: Option<u64>,
    #[serde(default)]
    pub context_limit_override: Option<usize>,
}

fn default_serve_port() -> u16 {
    crate::http::DEFAULT_SERVE_PORT
}

fn default_true() -> bool {
    true
}

impl Default for QHubConfig {
    fn default() -> Self {
        Self {
            models_dir: default_app_data_dir().join("models"),
            scan_dirs: Vec::new(),
            serve_port: crate::http::DEFAULT_SERVE_PORT,
            prefer_gpu: true,
            prefer_int8_kv: true,
            idle_unload_secs: Some(900),
            context_limit_override: None,
        }
    }
}

/// Persistent shared model registry file.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelRegistry {
    pub schema_version: u32,
    pub config: QHubConfig,
    pub models: Vec<RegisteredModel>,
}

/// Resolve the canonical user application data directory shared by CLI, Serve, and Desktop.
/// Supports `QML_HOME` override for isolated test runs and custom installations.
pub fn default_app_data_dir() -> PathBuf {
    if let Ok(custom) = std::env::var("QML_HOME")
        && !custom.trim().is_empty()
    {
        return PathBuf::from(custom);
    }
    if let Ok(local) = std::env::var("LOCALAPPDATA")
        && !local.trim().is_empty()
    {
        return PathBuf::from(local).join("QuantumMorphLaboratory");
    }
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME")
        && !xdg.trim().is_empty()
    {
        return PathBuf::from(xdg).join("quantum-morph-laboratory");
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return PathBuf::from(home).join(".quantum_morph_laboratory");
    }
    PathBuf::from(".qml-data")
}

pub fn registry_path_in(app_dir: &Path) -> PathBuf {
    app_dir.join("qhub").join("registry.json")
}

impl ModelRegistry {
    /// Load the shared registry from the default app data directory (creating defaults if absent).
    pub fn load_default() -> Self {
        Self::load_from(&default_app_data_dir())
    }

    /// Load the shared registry from a specific app data directory.
    pub fn load_from(app_dir: &Path) -> Self {
        let path = registry_path_in(app_dir);
        let Ok(meta) = fs::metadata(&path) else {
            return Self::new_for(app_dir);
        };
        if meta.len() > MAX_REGISTRY_BYTES {
            return Self::new_for(app_dir);
        }
        let Ok(bytes) = fs::read(&path) else {
            return Self::new_for(app_dir);
        };
        let mut reg: Self =
            serde_json::from_slice(&bytes).unwrap_or_else(|_| Self::new_for(app_dir));
        if reg.schema_version == 0 {
            reg.schema_version = BUNDLE_SCHEMA_VERSION;
        }
        if let Ok(override_dir) = std::env::var("QML_MODELS_DIR")
            && !override_dir.trim().is_empty()
        {
            reg.config.models_dir = PathBuf::from(override_dir);
        }
        reg
    }

    pub fn new_for(app_dir: &Path) -> Self {
        let models_dir = std::env::var("QML_MODELS_DIR")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| app_dir.join("models"));
        Self {
            schema_version: BUNDLE_SCHEMA_VERSION,
            config: QHubConfig {
                models_dir,
                ..QHubConfig::default()
            },
            models: Vec::new(),
        }
    }

    /// Atomically persist the registry to the default app data directory.
    pub fn save_default(&self) -> Result<(), String> {
        self.save_to(&default_app_data_dir())
    }

    /// Atomically persist the registry to a specific app data directory.
    pub fn save_to(&self, app_dir: &Path) -> Result<(), String> {
        let path = registry_path_in(app_dir);
        let parent = path.parent().ok_or("registry path has no parent")?;
        fs::create_dir_all(parent)
            .map_err(|err| format!("cannot create Q-Hub directory {}: {err}", parent.display()))?;
        let bytes = serde_json::to_vec_pretty(self)
            .map_err(|err| format!("cannot serialize Q-Hub registry: {err}"))?;
        if bytes.len() as u64 > MAX_REGISTRY_BYTES {
            return Err("Q-Hub registry exceeds maximum allowed size".into());
        }
        let tmp = path.with_extension(format!("json.tmp.{}", std::process::id()));
        fs::write(&tmp, &bytes)
            .map_err(|err| format!("cannot write temporary registry {}: {err}", tmp.display()))?;
        if let Err(err) = fs::rename(&tmp, &path) {
            // Windows rename can fail if target exists; fall back to replace copy + remove.
            let _ = fs::remove_file(&path);
            fs::rename(&tmp, &path).map_err(|_| {
                let _ = fs::remove_file(&tmp);
                format!("cannot commit Q-Hub registry {}: {err}", path.display())
            })?;
        }
        Ok(())
    }

    /// Find a registered model by exact ID, case-insensitive ID, alias, or filename stem.
    pub fn find(&self, query: &str) -> Option<&RegisteredModel> {
        let q = query.trim();
        if q.is_empty() {
            return None;
        }
        if let Some(m) = self.models.iter().find(|m| m.id == q) {
            return Some(m);
        }
        if let Some(m) = self.models.iter().find(|m| m.id.eq_ignore_ascii_case(q)) {
            return Some(m);
        }
        self.models.iter().find(|m| {
            m.display_name.eq_ignore_ascii_case(q)
                || m.qmf_path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.eq_ignore_ascii_case(q))
        })
    }

    /// Inspect a local QMF file or bundle directory, validate its config & tokenizer admission,
    /// and register it in the shared Q-Hub library without modifying the source artifact.
    #[allow(clippy::too_many_arguments)]
    pub fn register_local_path(
        &mut self,
        path: &Path,
        custom_id: Option<&str>,
        explicit_config: Option<&Path>,
        explicit_tokenizer: Option<&Path>,
        source_repo: Option<String>,
        revision: Option<String>,
        variant: Option<String>,
        qmf_sha256: Option<String>,
        managed: bool,
    ) -> Result<RegisteredModel, String> {
        let (qmf_path, bundle_dir, bundle_manifest) = resolve_qmf_and_manifest(path)?;
        let config_path = match explicit_config {
            Some(p) => p.to_path_buf(),
            None => resolve_sidecar_file(
                &qmf_path,
                bundle_manifest.as_ref().map(|m| m.config_file.as_str()),
                &["runtime-config-1024.json", "config.json"],
            )
            .ok_or_else(|| {
                format!(
                    "no runtime-config-1024.json or config.json found alongside {}",
                    qmf_path.display()
                )
            })?,
        };
        let tokenizer_path = match explicit_tokenizer {
            Some(p) => p.to_path_buf(),
            None => resolve_sidecar_file(
                &qmf_path,
                bundle_manifest.as_ref().map(|m| m.tokenizer_file.as_str()),
                &["tokenizer.json"],
            )
            .ok_or_else(|| format!("no tokenizer.json found alongside {}", qmf_path.display()))?,
        };

        let cfg_meta = fs::metadata(&config_path)
            .map_err(|err| format!("cannot stat config {}: {err}", config_path.display()))?;
        if cfg_meta.len() > MAX_CONFIG_BYTES {
            return Err(format!("config exceeds {MAX_CONFIG_BYTES} bytes"));
        }
        let cfg_bytes = fs::read(&config_path)
            .map_err(|err| format!("cannot read config {}: {err}", config_path.display()))?;
        let config = TransformerConfig::from_hf_config_bytes(&cfg_bytes)
            .map_err(|err| format!("Q-Core rejected model config: {err}"))?;
        let _tokenizer = BpeTokenizer::from_file(&tokenizer_path)
            .map_err(|err| format!("cannot load tokenizer {}: {err}", tokenizer_path.display()))?;

        let qmf_bytes = fs::metadata(&qmf_path)
            .map_err(|err| format!("cannot stat QMF {}: {err}", qmf_path.display()))?
            .len();
        let qmf_file = File::open(&qmf_path)
            .map_err(|err| format!("cannot open QMF {}: {err}", qmf_path.display()))?;
        let reader = QmfFileReader::open(qmf_file, &QmfBudget::default())
            .map_err(|err| format!("QMF container rejected: {err}"))?;
        let manifest = reader.manifest();

        let parameter_count: u64 = manifest
            .tensors
            .iter()
            .map(|t| {
                t.shape
                    .iter()
                    .try_fold(1_u64, |acc, &d| acc.checked_mul(d as u64))
                    .unwrap_or(0)
            })
            .sum();
        let bpp = if parameter_count > 0 {
            (qmf_bytes as f64 * 8.0) / parameter_count as f64
        } else {
            0.0
        };

        let derived_variant = variant
            .or_else(|| bundle_manifest.as_ref().and_then(|m| m.variant.clone()))
            .or_else(|| {
                qmf_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .map(str::to_owned)
            });

        let id = custom_id
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| bundle_manifest.as_ref().map(|m| m.model_id.clone()))
            .unwrap_or_else(|| {
                let base = sanitize_model_id(&manifest.model_id);
                match derived_variant.as_deref() {
                    Some(v) if !v.is_empty() => format!("{base}:{}", sanitize_model_id(v)),
                    _ => base,
                }
            });

        let display_name = bundle_manifest
            .as_ref()
            .map(|m| m.display_name.clone())
            .unwrap_or_else(|| match derived_variant.as_deref() {
                Some(v) if !v.is_empty() => format!("{} ({v})", manifest.model_id),
                _ => manifest.model_id.clone(),
            });

        let entry = RegisteredModel {
            id: id.clone(),
            display_name,
            qmf_path: canonical_or_owned(&qmf_path),
            config_path: canonical_or_owned(&config_path),
            tokenizer_path: canonical_or_owned(&tokenizer_path),
            bundle_dir: bundle_dir.map(|d| canonical_or_owned(&d)),
            source_repo: source_repo
                .or_else(|| bundle_manifest.as_ref().and_then(|m| m.source_repo.clone())),
            revision: revision
                .or_else(|| bundle_manifest.as_ref().and_then(|m| m.revision.clone())),
            variant: derived_variant,
            architecture: manifest.architecture.clone(),
            representation: manifest.transformation.clone(),
            license: (!manifest.source_license.trim().is_empty())
                .then(|| manifest.source_license.clone())
                .or_else(|| bundle_manifest.as_ref().and_then(|m| m.license.clone())),
            qmf_bytes,
            qmf_sha256: qmf_sha256
                .or_else(|| bundle_manifest.as_ref().and_then(|m| m.qmf_sha256.clone())),
            context_limit: config.max_seq_len,
            parameter_count,
            bits_per_parameter: bpp,
            num_layers: config.num_layers,
            hidden_size: config.hidden_size,
            vocab_size: config.vocab_size,
            managed,
            registered_unix: now_unix(),
        };

        self.upsert(entry.clone());
        Ok(entry)
    }

    pub fn upsert(&mut self, entry: RegisteredModel) {
        if let Some(existing) = self
            .models
            .iter_mut()
            .find(|m| m.id.eq_ignore_ascii_case(&entry.id) || m.qmf_path == entry.qmf_path)
        {
            *existing = entry;
        } else {
            self.models.push(entry);
        }
        self.models.sort_by(|a, b| a.id.cmp(&b.id));
    }

    /// Remove a model from the registry. If `delete_files` is true, files are ONLY deleted
    /// when the entry is marked `managed` and its `bundle_dir` lies strictly inside `config.models_dir`.
    pub fn remove(&mut self, id: &str, delete_files: bool) -> Result<RegisteredModel, String> {
        let Some(pos) = self
            .models
            .iter()
            .position(|m| m.id == id || m.id.eq_ignore_ascii_case(id))
        else {
            return Err(format!("model '{id}' is not registered in Q-Hub"));
        };
        let removed = self.models.remove(pos);
        if delete_files {
            if !removed.managed {
                return Err(format!(
                    "model '{}' is an external user file; unregistered from Q-Hub without deleting files on disk",
                    removed.id
                ));
            }
            if let Some(dir) = &removed.bundle_dir {
                let root = canonical_or_owned(&self.config.models_dir);
                let target = canonical_or_owned(dir);
                if target.starts_with(&root) && target != root && target.is_dir() {
                    fs::remove_dir_all(&target).map_err(|err| {
                        format!(
                            "unregistered '{}', but could not delete {}: {err}",
                            removed.id,
                            target.display()
                        )
                    })?;
                }
            }
        }
        Ok(removed)
    }

    /// Scan `config.models_dir` and any configured `scan_dirs` for QMF bundles and register new ones.
    pub fn scan_managed_and_configured_dirs(&mut self) -> usize {
        let mut roots = vec![(self.config.models_dir.clone(), true)];
        for d in &self.config.scan_dirs {
            roots.push((d.clone(), false));
        }
        let mut added = 0usize;
        for (root, managed) in roots {
            if !root.is_dir() {
                continue;
            }
            let Ok(entries) = fs::read_dir(&root) else {
                continue;
            };
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    let manifest_p = p.join(BUNDLE_MANIFEST_FILENAME);
                    if manifest_p.is_file() {
                        if let Ok(m) = self.register_local_path(
                            &p, None, None, None, None, None, None, None, managed,
                        ) {
                            let _ = m;
                            added += 1;
                        }
                    } else if let Ok(sub) = fs::read_dir(&p) {
                        for child in sub.flatten() {
                            let cp = child.path();
                            if cp
                                .extension()
                                .and_then(|e| e.to_str())
                                .is_some_and(|e| e.eq_ignore_ascii_case("qmf"))
                                && !self
                                    .models
                                    .iter()
                                    .any(|m| m.qmf_path == canonical_or_owned(&cp))
                                && self
                                    .register_local_path(
                                        &cp, None, None, None, None, None, None, None, managed,
                                    )
                                    .is_ok()
                            {
                                added += 1;
                            }
                        }
                    }
                } else if p
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("qmf"))
                    && !self
                        .models
                        .iter()
                        .any(|m| m.qmf_path == canonical_or_owned(&p))
                    && self
                        .register_local_path(&p, None, None, None, None, None, None, None, managed)
                        .is_ok()
                {
                    added += 1;
                }
            }
        }
        added
    }

    /// Prune entries whose QMF file no longer exists on disk, returning the removed IDs.
    pub fn prune_missing(&mut self) -> Vec<String> {
        let mut pruned = Vec::new();
        self.models.retain(|m| {
            if m.qmf_path.is_file() {
                true
            } else {
                pruned.push(m.id.clone());
                false
            }
        });
        pruned
    }
}

/// Write a durable `qml-bundle.json` manifest inside a managed QMF bundle directory.
pub fn write_bundle_manifest(dir: &Path, manifest: &QmfBundleManifest) -> Result<PathBuf, String> {
    let path = dir.join(BUNDLE_MANIFEST_FILENAME);
    let bytes = serde_json::to_vec_pretty(manifest)
        .map_err(|err| format!("cannot serialize bundle manifest: {err}"))?;
    fs::write(&path, bytes)
        .map_err(|err| format!("cannot write bundle manifest {}: {err}", path.display()))?;
    Ok(path)
}

/// Compute streaming SHA-256 of a local file without loading it into memory.
pub fn sha256_file_streaming(path: &Path) -> Result<String, String> {
    let mut file = File::open(path)
        .map_err(|err| format!("cannot open {} for SHA-256: {err}", path.display()))?;
    let mut sha = Sha256::new();
    let mut buf = vec![0_u8; 1024 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|err| format!("read error hashing {}: {err}", path.display()))?;
        if n == 0 {
            break;
        }
        sha.update(&buf[..n]);
    }
    Ok(sha.finalize_hex())
}

fn resolve_qmf_and_manifest(
    path: &Path,
) -> Result<(PathBuf, Option<PathBuf>, Option<QmfBundleManifest>), String> {
    if path.is_dir() {
        let manifest_path = path.join(BUNDLE_MANIFEST_FILENAME);
        if manifest_path.is_file() {
            let bytes = fs::read(&manifest_path).map_err(|err| {
                format!(
                    "cannot read bundle manifest {}: {err}",
                    manifest_path.display()
                )
            })?;
            let manifest: QmfBundleManifest = serde_json::from_slice(&bytes)
                .map_err(|err| format!("invalid {}: {err}", BUNDLE_MANIFEST_FILENAME))?;
            let qmf_path = path.join(&manifest.qmf_file);
            if !qmf_path.is_file() {
                return Err(format!(
                    "bundle manifest references missing QMF artifact {}",
                    qmf_path.display()
                ));
            }
            return Ok((qmf_path, Some(path.to_path_buf()), Some(manifest)));
        }
        let mut found_qmfs = Vec::new();
        for entry in fs::read_dir(path)
            .map_err(|err| format!("cannot read directory {}: {err}", path.display()))?
            .flatten()
        {
            let p = entry.path();
            if p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("qmf"))
            {
                found_qmfs.push(p);
            }
        }
        found_qmfs.sort();
        match found_qmfs.as_slice() {
            [only] => Ok((only.clone(), Some(path.to_path_buf()), None)),
            [] => Err(format!("no .qmf artifact found in {}", path.display())),
            _ => Err(format!(
                "multiple .qmf files found in {}; specify the exact .qmf file path",
                path.display()
            )),
        }
    } else if path.is_file() {
        let dir = path.parent().map(Path::to_path_buf);
        let manifest = dir
            .as_ref()
            .map(|d| d.join(BUNDLE_MANIFEST_FILENAME))
            .filter(|p| p.is_file())
            .and_then(|p| fs::read(p).ok())
            .and_then(|b| serde_json::from_slice::<QmfBundleManifest>(&b).ok())
            .filter(|m| {
                path.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n == m.qmf_file)
            });
        Ok((path.to_path_buf(), dir, manifest))
    } else {
        Err(format!("path does not exist: {}", path.display()))
    }
}

fn resolve_sidecar_file(
    qmf_path: &Path,
    preferred: Option<&str>,
    fallbacks: &[&str],
) -> Option<PathBuf> {
    let dir = qmf_path.parent()?;
    if let Some(name) = preferred {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    for name in fallbacks {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn sanitize_model_id(raw: &str) -> String {
    let mut out = String::new();
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.' | '/') {
            out.push(ch.to_ascii_lowercase());
        } else if ch.is_whitespace() {
            out.push('-');
        }
    }
    let trimmed = out.trim_matches(['-', '/', '.']);
    if trimmed.is_empty() {
        "local-qmf".to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn canonical_or_owned(path: &Path) -> PathBuf {
    path.canonicalize().unwrap_or_else(|_| path.to_path_buf())
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_and_find_model_ids_reliably() {
        assert_eq!(
            sanitize_model_id("Qwen/Qwen2.5-Coder-14B-Instruct"),
            "qwen/qwen2.5-coder-14b-instruct"
        );
        assert_eq!(sanitize_model_id("  My Model  "), "my-model");
        assert_eq!(sanitize_model_id("!!!"), "local-qmf");
    }

    #[test]
    fn registry_round_trips_atomically_and_protects_external_files() {
        let tmp = std::env::temp_dir().join(format!(
            "qml-qhub-test-{}-{}",
            std::process::id(),
            now_unix()
        ));
        let _ = fs::create_dir_all(&tmp);
        let mut reg = ModelRegistry::new_for(&tmp);
        reg.upsert(RegisteredModel {
            id: "demo:qmr200".into(),
            display_name: "Demo QMR-200".into(),
            qmf_path: tmp.join("ext.qmf"),
            config_path: tmp.join("config.json"),
            tokenizer_path: tmp.join("tokenizer.json"),
            bundle_dir: Some(tmp.clone()),
            source_repo: None,
            revision: None,
            variant: Some("qmr200".into()),
            architecture: "qwen2".into(),
            representation: "QMR-200".into(),
            license: Some("MIT".into()),
            qmf_bytes: 1024,
            qmf_sha256: None,
            context_limit: 1024,
            parameter_count: 1000,
            bits_per_parameter: 2.0,
            num_layers: 2,
            hidden_size: 64,
            vocab_size: 128,
            managed: false,
            registered_unix: 1,
        });
        reg.save_to(&tmp).unwrap();
        let reloaded = ModelRegistry::load_from(&tmp);
        assert_eq!(reloaded.models.len(), 1);
        assert!(reloaded.find("DEMO:QMR200").is_some());
        let mut reg2 = reloaded;
        let err = reg2.remove("demo:qmr200", true).unwrap_err();
        assert!(err.contains("external user file"));
        let _ = fs::remove_dir_all(&tmp);
    }
}
