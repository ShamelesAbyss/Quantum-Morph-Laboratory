//! Public Hugging Face model metadata and safe, pinned-revision QMF downloads.

use qml_core::Sha256;
use qml_format::{QmfBudget, QmfFileReader};
use reqwest::blocking::{Client, Response};
use serde::Deserializer;
use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

const API_ROOT: &str = "https://huggingface.co/api/models";
const FILE_ROOT: &str = "https://huggingface.co";
const MAX_API_BYTES: u64 = 8 * 1024 * 1024;
const MAX_MODEL_FILES: usize = 10_000;
const MAX_SEARCH_QUERY_CHARS: usize = 128;
const MAX_SEARCH_RESULTS: usize = 50;
const MAX_BUNDLE_BYTES: u64 = 16 * 1024 * 1024 * 1024;
const MAX_CHECKPOINT_BYTES: u64 = 72 * 1024 * 1024 * 1024;
const MAX_MODEL_CARD_BYTES: u64 = 256 * 1024;
const MAX_SMALL_FILE_BYTES: u64 = 64 * 1024 * 1024;
const IO_BUFFER_BYTES: usize = 1024 * 1024;

/// Architecture compatibility & resource estimate for an original HF Safetensors checkpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointCompatibilityReport {
    pub repo_id: String,
    pub revision: String,
    pub compatible: bool,
    pub architecture: String,
    pub reason: String,
    pub shard_count: usize,
    pub total_checkpoint_bytes: u64,
    pub estimated_qmr200_bytes: u64,
    pub estimated_int3_bytes: u64,
    pub has_tokenizer: bool,
    pub has_qmf_variants: Vec<String>,
    pub license: Option<String>,
}

/// Paths and provenance for a downloaded original HF Safetensors checkpoint ready for Q-Forge.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadedCheckpoint {
    pub repo_id: String,
    pub revision: String,
    pub directory: PathBuf,
    pub entry_path: PathBuf,
    pub config_path: PathBuf,
    pub tokenizer_path: PathBuf,
    pub shard_count: usize,
    pub total_bytes: u64,
    pub files: Vec<DownloadedFile>,
}

/// A bounded, public model repository description returned by the Hub API.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct HubModelInfo {
    pub id: String,
    pub sha: String,
    #[serde(default, rename = "usedStorage")]
    pub used_storage: u64,
    #[serde(default, deserialize_with = "deserialize_gated")]
    pub gated: bool,
    #[serde(default, rename = "cardData")]
    pub card_data: Option<serde_json::Value>,
    #[serde(default)]
    pub siblings: Vec<HubFile>,
}

/// A bounded public model-search result. `sha` is the immutable revision
/// returned by the Hub's explicit `expand=sha` response field.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct HubModelSummary {
    pub id: String,
    #[serde(default)]
    pub sha: Option<String>,
    #[serde(default)]
    pub downloads: u64,
    #[serde(default)]
    pub likes: u64,
    #[serde(default, deserialize_with = "deserialize_gated")]
    pub gated: bool,
    #[serde(default, rename = "lastModified")]
    pub last_modified: Option<String>,
    #[serde(default)]
    pub pipeline_tag: Option<String>,
}

/// A file entry in the repository. `lfs_sha256` is present for Git LFS objects.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct HubFile {
    pub rfilename: String,
    #[serde(default)]
    pub size: Option<u64>,
    #[serde(default)]
    pub lfs: Option<LfsMetadata>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct LfsMetadata {
    pub sha256: String,
    pub size: u64,
}

/// Paths and provenance for a successfully downloaded QMF model bundle.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct DownloadedModelBundle {
    pub repo_id: String,
    pub revision: String,
    pub variant: String,
    pub license: Option<String>,
    pub directory: PathBuf,
    pub qmf_path: PathBuf,
    pub config_path: PathBuf,
    pub tokenizer_path: PathBuf,
    pub total_bytes: u64,
    pub files: Vec<DownloadedFile>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct DownloadedFile {
    pub name: String,
    pub bytes: u64,
    pub sha256: String,
}

/// Progress for one in-flight file, suitable for a desktop progress panel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DownloadProgress {
    pub file: String,
    pub file_bytes: u64,
    pub file_total_bytes: u64,
    pub total_bytes: u64,
    pub total_total_bytes: u64,
}

/// Blocking client for public (and optionally explicitly authenticated) Hugging Face repositories.
#[derive(Clone)]
pub struct HuggingFaceClient {
    client: Client,
    auth_token: Option<String>,
}

impl HuggingFaceClient {
    pub fn new() -> Result<Self, String> {
        Self::with_token(None)
    }

    /// Construct a client with an optional explicit Hugging Face bearer token kept strictly in memory.
    /// The token is never persisted, logged, or transmitted outside `huggingface.co`.
    pub fn with_token(token: Option<String>) -> Result<Self, String> {
        let auth_token = token.map(|t| t.trim().to_owned()).filter(|t| !t.is_empty());
        let client = Client::builder()
            .user_agent(concat!(
                "QuantumMorphLaboratory/",
                env!("CARGO_PKG_VERSION")
            ))
            .connect_timeout(Duration::from_secs(30))
            .timeout(Duration::from_secs(6 * 60 * 60))
            .redirect(reqwest::redirect::Policy::custom(|attempt| {
                if attempt.previous().len() >= 8
                    || !is_hugging_face_host(attempt.url().host_str().unwrap_or_default())
                {
                    attempt.stop()
                } else {
                    attempt.follow()
                }
            }))
            .build()
            .map_err(|err| format!("could not initialize HTTPS client: {err}"))?;
        Ok(Self { client, auth_token })
    }

    fn apply_auth(
        &self,
        req: reqwest::blocking::RequestBuilder,
        url: &str,
    ) -> reqwest::blocking::RequestBuilder {
        if let Some(tok) = &self.auth_token
            && reqwest::Url::parse(url)
                .ok()
                .and_then(|u| u.host_str().map(str::to_owned))
                .is_some_and(|h| {
                    h.eq_ignore_ascii_case("huggingface.co") || h.ends_with(".huggingface.co")
                })
        {
            req.header(reqwest::header::AUTHORIZATION, format!("Bearer {tok}"))
        } else {
            req
        }
    }

    /// Search public model repositories by identifier text, returning at most
    /// `limit` results sorted by Hub downloads. Every result requests an
    /// explicit SHA field; callers must use that full commit when inspecting.
    pub fn search_public_models(
        &self,
        query: &str,
        limit: usize,
    ) -> Result<Vec<HubModelSummary>, String> {
        let url = build_model_search_url(query, limit)?;
        let response = self
            .client
            .get(url)
            .timeout(Duration::from_secs(60))
            .send()
            .map_err(|err| format!("Hugging Face model search failed: {err}"))?
            .error_for_status()
            .map_err(|err| format!("Hugging Face model search failed: {err}"))?;
        let bytes = read_bounded(response, MAX_API_BYTES)?;
        let mut models: Vec<HubModelSummary> = serde_json::from_slice(&bytes)
            .map_err(|err| format!("invalid Hugging Face model-search response: {err}"))?;
        if models.len() > limit {
            models.truncate(limit);
        }
        for model in &models {
            validate_repo_id(&model.id)?;
            if let Some(sha) = &model.sha {
                validate_commit_sha(sha)?;
            }
        }
        Ok(models)
    }

    /// Fetch current metadata and LFS hashes for one public model repository.
    /// If a revision is supplied it must be `main` or a full 40-hex commit SHA.
    pub fn inspect_public_model(
        &self,
        repo_id: &str,
        revision: Option<&str>,
    ) -> Result<HubModelInfo, String> {
        let url = build_model_info_url(repo_id, revision)?;
        let response = self
            .apply_auth(self.client.get(&url).timeout(Duration::from_secs(60)), &url)
            .send()
            .map_err(|err| format!("Hugging Face metadata request failed: {err}"))?
            .error_for_status()
            .map_err(|err| format!("Hugging Face metadata request failed: {err}"))?;
        let bytes = read_bounded(response, MAX_API_BYTES)?;
        let info: HubModelInfo = serde_json::from_slice(&bytes)
            .map_err(|err| format!("invalid Hugging Face model metadata: {err}"))?;
        if info.siblings.len() > MAX_MODEL_FILES {
            return Err(format!(
                "Hub repository file inventory exceeds the {MAX_MODEL_FILES}-file limit"
            ));
        }
        if info.id != repo_id {
            return Err(format!(
                "Hub returned repository '{}' for requested '{}'; refusing unexpected repository",
                info.id, repo_id
            ));
        }
        validate_commit_sha(&info.sha)?;
        if let Some(revision) = revision
            && revision != "main"
            && !info.sha.eq_ignore_ascii_case(revision)
        {
            return Err(format!(
                "Hub resolved revision {} instead of requested pinned commit {revision}",
                info.sha
            ));
        }
        if info.gated && self.auth_token.is_none() {
            return Err("this model repository is gated; supply an explicit Hugging Face access token to inspect or download it".into());
        }
        for file in &info.siblings {
            if let (Some(size), Some(lfs)) = (file.size, &file.lfs)
                && size != lfs.size
            {
                return Err(format!(
                    "Hub metadata reports inconsistent sizes for {}",
                    file.rfilename
                ));
            }
            if let Some(lfs) = &file.lfs {
                validate_sha256(&lfs.sha256)?;
            }
        }
        Ok(info)
    }

    /// Download one QMF representation and its runtime config/tokenizer to a new
    /// directory. Existing destinations are never overwritten. The model card's
    /// license and attribution files are copied when present.
    pub fn download_qmf_bundle<F>(
        &self,
        repo_id: &str,
        revision: Option<&str>,
        qmf_filename: &str,
        destination_root: &Path,
        cancel: &AtomicBool,
        mut on_progress: F,
    ) -> Result<DownloadedModelBundle, String>
    where
        F: FnMut(DownloadProgress),
    {
        validate_repo_id(repo_id)?;
        validate_remote_filename(qmf_filename)?;
        if !qmf_filename.to_ascii_lowercase().ends_with(".qmf") {
            return Err("only a .qmf representation can be downloaded as a Q-Core bundle".into());
        }
        let info = self.inspect_public_model(repo_id, revision)?;
        let commit = info.sha.clone();
        let files = select_bundle_files(&info, qmf_filename)?;
        let total_total_bytes = files.iter().try_fold(0_u64, |sum, file| {
            let bytes = file
                .size
                .or_else(|| file.lfs.as_ref().map(|lfs| lfs.size))
                .ok_or_else(|| format!("Hub omitted file size for {}", file.rfilename))?;
            sum.checked_add(bytes)
                .ok_or_else(|| "model bundle total-size arithmetic overflow".to_owned())
        })?;
        if total_total_bytes > MAX_BUNDLE_BYTES {
            return Err(format!(
                "selected bundle is {} bytes; limit is {} bytes",
                total_total_bytes, MAX_BUNDLE_BYTES
            ));
        }

        let config_filename = choose_config(&files)
            .ok_or_else(|| "repository lacks a supported runtime configuration".to_owned())?;
        if !files.iter().any(|file| file.rfilename == "tokenizer.json") {
            return Err("repository lacks tokenizer.json required by Q-Core".into());
        }
        if !files.iter().any(|file| file.rfilename == qmf_filename) {
            return Err(format!("repository lacks selected artifact {qmf_filename}"));
        }

        fs::create_dir_all(destination_root).map_err(|err| {
            format!(
                "cannot create model destination {}: {err}",
                destination_root.display()
            )
        })?;
        let root = destination_root
            .canonicalize()
            .map_err(|err| format!("cannot resolve model destination: {err}"))?;
        let model_slug = repo_id.replace('/', "--");
        let variant_slug = qmf_filename.trim_end_matches(".qmf");
        let directory_name = format!("{model_slug}--{variant_slug}--{}", &commit[..12]);
        let final_dir = root.join(&directory_name);
        if final_dir.exists() {
            return Err(format!(
                "destination already exists and will not be overwritten: {}",
                final_dir.display()
            ));
        }
        let staging_dir = unique_staging_dir(&root, &directory_name)?;
        let mut cleanup = StagingGuard::new(staging_dir.clone());
        let mut total_bytes = 0_u64;
        let mut downloaded_files = Vec::with_capacity(files.len());
        for file in &files {
            if cancel.load(Ordering::SeqCst) {
                return Err("download cancelled before next file".into());
            }
            let expected_size = file
                .size
                .or_else(|| file.lfs.as_ref().map(|lfs| lfs.size))
                .ok_or_else(|| format!("Hub omitted file size for {}", file.rfilename))?;
            let expected_sha = file.lfs.as_ref().map(|lfs| lfs.sha256.as_str());
            let url = format!(
                "{FILE_ROOT}/{repo_id}/resolve/{commit}/{}?download=true",
                file.rfilename
            );
            let path = staging_dir.join(&file.rfilename);
            let sha256 = self.download_single_file_resumable(
                &url,
                &path,
                &file.rfilename,
                expected_size,
                expected_sha,
                &mut total_bytes,
                total_total_bytes,
                cancel,
                &mut on_progress,
            )?;
            downloaded_files.push(DownloadedFile {
                name: file.rfilename.clone(),
                bytes: expected_size,
                sha256,
            });
        }

        let config_path = staging_dir.join(config_filename);
        let tokenizer_path = staging_dir.join("tokenizer.json");
        let qmf_path = staging_dir.join(qmf_filename);
        validate_runtime_sidecars(&config_path, &tokenizer_path)?;
        let qmf_file = File::open(&qmf_path)
            .map_err(|err| format!("cannot open staged QMF artifact: {err}"))?;
        QmfFileReader::open(qmf_file, &QmfBudget::default())
            .map_err(|err| format!("downloaded QMF container is invalid: {err}"))?;
        let license = info
            .card_data
            .as_ref()
            .and_then(|card| card.get("license"))
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned);
        let manifest = BundleManifest {
            schema: "qml-model-bundle-v1",
            repo_id,
            revision: &commit,
            variant: qmf_filename,
            license: license.as_deref(),
            files: &downloaded_files,
        };
        let manifest_bytes = serde_json::to_vec_pretty(&manifest)
            .map_err(|err| format!("cannot encode bundle manifest: {err}"))?;
        let manifest_path = staging_dir.join("qml-model-bundle.json");
        let mut manifest_file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&manifest_path)
            .map_err(|err| format!("cannot create bundle manifest: {err}"))?;
        manifest_file
            .write_all(&manifest_bytes)
            .and_then(|()| manifest_file.sync_all())
            .map_err(|err| format!("cannot persist bundle manifest: {err}"))?;
        if cancel.load(Ordering::SeqCst) {
            return Err("download cancelled before bundle publication".into());
        }
        fs::create_dir(&final_dir).map_err(|err| {
            format!(
                "cannot reserve bundle destination without overwrite at {}: {err}",
                final_dir.display()
            )
        })?;
        let mut published = StagingGuard::new(final_dir.clone());
        for file in &downloaded_files {
            fs::rename(staging_dir.join(&file.name), final_dir.join(&file.name)).map_err(
                |err| format!("cannot publish {} into bundle directory: {err}", file.name),
            )?;
        }
        fs::rename(&manifest_path, final_dir.join("qml-model-bundle.json"))
            .map_err(|err| format!("cannot publish completed bundle manifest: {err}"))?;
        fs::remove_dir(&staging_dir)
            .map_err(|err| format!("cannot finalize bundle staging cleanup: {err}"))?;
        cleanup.disarm();
        published.disarm();
        Ok(DownloadedModelBundle {
            repo_id: repo_id.to_owned(),
            revision: commit,
            variant: qmf_filename.to_owned(),
            license,
            directory: final_dir.clone(),
            qmf_path: final_dir.join(qmf_filename),
            config_path: final_dir.join(config_filename),
            tokenizer_path: final_dir.join("tokenizer.json"),
            total_bytes,
            files: downloaded_files,
        })
    }

    /// Download a single file with HTTP `Range` resumption on `.part` files and strict SHA-256 verification.
    #[allow(clippy::too_many_arguments)]
    fn download_single_file_resumable<F>(
        &self,
        url: &str,
        dest_path: &Path,
        filename: &str,
        expected_size: u64,
        expected_sha: Option<&str>,
        total_bytes: &mut u64,
        total_total_bytes: u64,
        cancel: &AtomicBool,
        on_progress: &mut F,
    ) -> Result<String, String>
    where
        F: FnMut(DownloadProgress),
    {
        let existing_len = fs::metadata(dest_path).map(|m| m.len()).unwrap_or(0);
        if existing_len == expected_size && expected_size > 0 {
            let sha = crate::registry::sha256_file_streaming(dest_path)?;
            if expected_sha.is_none_or(|exp| sha.eq_ignore_ascii_case(exp)) {
                *total_bytes = total_bytes.saturating_add(expected_size);
                on_progress(DownloadProgress {
                    file: filename.to_owned(),
                    file_bytes: expected_size,
                    file_total_bytes: expected_size,
                    total_bytes: *total_bytes,
                    total_total_bytes,
                });
                return Ok(sha);
            }
            let _ = fs::remove_file(dest_path);
        }

        let resume_from = if existing_len > 0 && existing_len < expected_size {
            existing_len
        } else {
            if existing_len > 0 {
                let _ = fs::remove_file(dest_path);
            }
            0
        };

        let mut req = self.apply_auth(self.client.get(url), url);
        if resume_from > 0 {
            req = req.header(reqwest::header::RANGE, format!("bytes={resume_from}-"));
        }
        let response = req
            .send()
            .map_err(|err| format!("download request failed for {filename}: {err}"))?
            .error_for_status()
            .map_err(|err| format!("download request failed for {filename}: {err}"))?;
        if !response.url().scheme().eq_ignore_ascii_case("https") {
            return Err(format!("refusing non-HTTPS redirect for {filename}"));
        }

        let resumed = resume_from > 0 && response.status() == reqwest::StatusCode::PARTIAL_CONTENT;
        let expected_remaining = if resumed {
            expected_size - resume_from
        } else {
            expected_size
        };
        if let Some(content_length) = response.content_length()
            && content_length != expected_remaining
        {
            return Err(format!(
                "Hub Content-Length for {filename} is {content_length}, expected {expected_remaining}"
            ));
        }

        let mut hasher = Sha256::new();
        let mut file_bytes = 0_u64;
        let mut output = if resumed {
            // Re-hash the preserved prefix so final SHA-256 covers 100% of bytes.
            let mut prefix_reader = File::open(dest_path).map_err(|err| {
                format!("cannot open partial file {}: {err}", dest_path.display())
            })?;
            let mut buf = vec![0_u8; IO_BUFFER_BYTES];
            loop {
                let n = prefix_reader
                    .read(&mut buf)
                    .map_err(|err| format!("cannot hash partial file {filename}: {err}"))?;
                if n == 0 {
                    break;
                }
                hasher.update(&buf[..n]);
                file_bytes += n as u64;
            }
            *total_bytes = total_bytes.saturating_add(file_bytes);
            OpenOptions::new()
                .append(true)
                .open(dest_path)
                .map_err(|err| {
                    format!(
                        "cannot append to partial file {}: {err}",
                        dest_path.display()
                    )
                })?
        } else {
            OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(dest_path)
                .map_err(|err| {
                    format!("cannot create staged file {}: {err}", dest_path.display())
                })?
        };

        let mut response = response;
        let mut buffer = vec![0_u8; IO_BUFFER_BYTES];
        loop {
            if cancel.load(Ordering::SeqCst) {
                return Err(format!("download cancelled while receiving {filename}"));
            }
            let count = response
                .read(&mut buffer)
                .map_err(|err| format!("download read failed for {filename}: {err}"))?;
            if count == 0 {
                break;
            }
            file_bytes = file_bytes
                .checked_add(count as u64)
                .ok_or_else(|| "downloaded byte count overflow".to_owned())?;
            if file_bytes > expected_size {
                return Err(format!("download exceeded declared size for {filename}"));
            }
            hasher.update(&buffer[..count]);
            output
                .write_all(&buffer[..count])
                .map_err(|err| format!("cannot write {}: {err}", dest_path.display()))?;
            *total_bytes = total_bytes
                .checked_add(count as u64)
                .ok_or_else(|| "download total-byte count overflow".to_owned())?;
            on_progress(DownloadProgress {
                file: filename.to_owned(),
                file_bytes,
                file_total_bytes: expected_size,
                total_bytes: *total_bytes,
                total_total_bytes,
            });
        }
        output
            .flush()
            .and_then(|()| output.sync_all())
            .map_err(|err| format!("cannot sync {}: {err}", dest_path.display()))?;
        if file_bytes != expected_size {
            return Err(format!(
                "download size mismatch for {filename}: received {file_bytes}, expected {expected_size}"
            ));
        }
        let sha256 = hasher.finalize_hex();
        if let Some(expected_sha) = expected_sha
            && !sha256.eq_ignore_ascii_case(expected_sha)
        {
            return Err(format!(
                "SHA-256 mismatch for {filename}: received {sha256}, expected {expected_sha}"
            ));
        }
        Ok(sha256)
    }

    /// Fetch bounded UTF-8 model card (`README.md`) for safe display in Q-Hub (never executes code).
    pub fn fetch_model_card(&self, repo_id: &str, revision: &str) -> Result<String, String> {
        validate_repo_id(repo_id)?;
        validate_revision(revision)?;
        let url = format!("{FILE_ROOT}/{repo_id}/resolve/{revision}/README.md");
        let response = self
            .apply_auth(self.client.get(&url).timeout(Duration::from_secs(30)), &url)
            .send()
            .map_err(|err| format!("could not fetch model card: {err}"))?
            .error_for_status()
            .map_err(|err| format!("model card unavailable: {err}"))?;
        let bytes = read_bounded(response, MAX_MODEL_CARD_BYTES)?;
        String::from_utf8(bytes).map_err(|_| "model card is not valid UTF-8".into())
    }

    /// Inspect a Hugging Face repository for Q-Forge Safetensors compatibility, architecture
    /// admission (Llama / Qwen2 / Qwen2.5), storage requirements, and available QMF variants.
    pub fn inspect_safetensors_checkpoint(
        &self,
        repo_id: &str,
        revision: Option<&str>,
    ) -> Result<CheckpointCompatibilityReport, String> {
        let info = self.inspect_public_model(repo_id, revision)?;
        let commit = info.sha.clone();
        let has_qmf_variants: Vec<String> = info
            .siblings
            .iter()
            .filter(|f| {
                !f.rfilename.contains('/') && f.rfilename.to_ascii_lowercase().ends_with(".qmf")
            })
            .map(|f| f.rfilename.clone())
            .collect();
        let has_tokenizer = info
            .siblings
            .iter()
            .any(|f| f.rfilename == "tokenizer.json");
        let shards = select_canonical_safetensors_shards(&info.siblings);
        let total_checkpoint_bytes: u64 = shards
            .iter()
            .map(|f| {
                f.size
                    .or_else(|| f.lfs.as_ref().map(|l| l.size))
                    .unwrap_or(0)
            })
            .sum();
        let license = info
            .card_data
            .as_ref()
            .and_then(|c| c.get("license"))
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned);

        let has_config = info.siblings.iter().any(|f| f.rfilename == "config.json");
        if !has_config {
            return Ok(CheckpointCompatibilityReport {
                repo_id: info.id,
                revision: commit,
                compatible: false,
                architecture: "unknown".into(),
                reason: "repository does not contain a root config.json".into(),
                shard_count: shards.len(),
                total_checkpoint_bytes,
                estimated_qmr200_bytes: total_checkpoint_bytes / 8,
                estimated_int3_bytes: (total_checkpoint_bytes * 3) / 16,
                has_tokenizer,
                has_qmf_variants,
                license,
            });
        }
        let cfg_url = format!("{FILE_ROOT}/{repo_id}/resolve/{commit}/config.json");
        let cfg_resp = self
            .apply_auth(
                self.client.get(&cfg_url).timeout(Duration::from_secs(30)),
                &cfg_url,
            )
            .send()
            .map_err(|err| format!("failed to fetch config.json: {err}"))?
            .error_for_status()
            .map_err(|err| format!("config.json fetch failed: {err}"))?;
        let cfg_bytes = read_bounded(cfg_resp, 4 * 1024 * 1024)?;
        let raw_arch = serde_json::from_slice::<serde_json::Value>(&cfg_bytes)
            .ok()
            .and_then(|v| {
                v.get("model_type")
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_owned)
            })
            .unwrap_or_else(|| "unknown".into());
        match qml_runtime::TransformerConfig::from_hf_config_bytes(&cfg_bytes) {
            Ok(cfg) => {
                let compatible = !shards.is_empty() && has_tokenizer;
                let family_tag =
                    match (cfg.family(), cfg.vision().is_some()) {
                        (_, true) => "Multimodal Vision-Language (Lfm3Vl)",
                        (qml_runtime::ArchitectureFamily::Gemma4, false) => {
                            if cfg.hybrid.as_ref().is_some_and(|h| {
                                h.gemma4.as_ref().is_some_and(|g| g.enable_moe_block)
                            }) {
                                "Gemma 4 Sparse MoE"
                            } else {
                                "Gemma 4"
                            }
                        }
                        (qml_runtime::ArchitectureFamily::Lfm2Moe, false) => {
                            "Sparse-MoE Hybrid (Lfm2Moe)"
                        }
                        (qml_runtime::ArchitectureFamily::Lfm3, false) => "Liquid Hybrid (Lfm3)",
                        (qml_runtime::ArchitectureFamily::Lfm2, false) => "Liquid Hybrid (Lfm2)",
                        (qml_runtime::ArchitectureFamily::StandardTransformer, false) => {
                            "Decoder Transformer"
                        }
                    };
                let moe_note = cfg
                    .hybrid
                    .as_ref()
                    .filter(|h| {
                        matches!(
                            h.family,
                            qml_runtime::ArchitectureFamily::Lfm2Moe
                                | qml_runtime::ArchitectureFamily::Gemma4
                        ) && h.num_experts > 0
                    })
                    .map_or_else(String::new, |h| {
                        format!(", {}x top-{} experts", h.num_experts, h.num_experts_per_tok)
                    });
                let reason = if shards.is_empty() {
                    format!("{family_tag} admitted, but repository has no root .safetensors shards")
                } else if !has_tokenizer {
                    format!("{family_tag} admitted, but repository lacks tokenizer.json")
                } else {
                    format!(
                        "Admitted {family_tag} for Q-Forge & Q-Core ({} layers, hidden={}, vocab={}, ctx={}{moe_note})",
                        cfg.num_layers, cfg.hidden_size, cfg.vocab_size, cfg.max_seq_len
                    )
                };
                Ok(CheckpointCompatibilityReport {
                    repo_id: info.id,
                    revision: commit,
                    compatible,
                    architecture: raw_arch,
                    reason,
                    shard_count: shards.len(),
                    total_checkpoint_bytes,
                    estimated_qmr200_bytes: (total_checkpoint_bytes as f64 * 0.128) as u64,
                    estimated_int3_bytes: (total_checkpoint_bytes as f64 * 0.205) as u64,
                    has_tokenizer,
                    has_qmf_variants,
                    license,
                })
            }
            Err(err) => Ok(CheckpointCompatibilityReport {
                repo_id: info.id,
                revision: commit,
                compatible: false,
                architecture: raw_arch,
                reason: format!("Unsupported by Q-Core admission: {err}"),
                shard_count: shards.len(),
                total_checkpoint_bytes,
                estimated_qmr200_bytes: 0,
                estimated_int3_bytes: 0,
                has_tokenizer,
                has_qmf_variants,
                license,
            }),
        }
    }

    /// Download an original Hugging Face Safetensors checkpoint (single or sharded) with resumable
    /// transfers and LFS SHA-256 verification so Q-Forge can compress it directly into QMF v1.
    pub fn download_safetensors_checkpoint<F>(
        &self,
        repo_id: &str,
        revision: Option<&str>,
        destination_root: &Path,
        cancel: &AtomicBool,
        mut on_progress: F,
    ) -> Result<DownloadedCheckpoint, String>
    where
        F: FnMut(DownloadProgress),
    {
        validate_repo_id(repo_id)?;
        let info = self.inspect_public_model(repo_id, revision)?;
        let commit = info.sha.clone();
        let shards = select_canonical_safetensors_shards(&info.siblings);
        let mut selected: Vec<&HubFile> = Vec::new();
        for f in shards {
            validate_remote_filename(&f.rfilename)?;
            selected.push(f);
        }
        for f in &info.siblings {
            if f.rfilename.contains('/') {
                continue;
            }
            let keep = f.rfilename == "model.safetensors.index.json"
                || f.rfilename == "config.json"
                || f.rfilename == "tokenizer.json"
                || f.rfilename == "tokenizer_config.json"
                || f.rfilename == "LICENSE"
                || f.rfilename == "LICENSE.txt";
            if keep {
                validate_remote_filename(&f.rfilename)?;
                selected.push(f);
            }
        }
        let shard_count = selected
            .iter()
            .filter(|f| f.rfilename.to_ascii_lowercase().ends_with(".safetensors"))
            .count();
        if shard_count == 0 {
            return Err("repository contains no root .safetensors shards".into());
        }
        if !selected.iter().any(|f| f.rfilename == "config.json")
            || !selected.iter().any(|f| f.rfilename == "tokenizer.json")
        {
            return Err("checkpoint repository must contain config.json and tokenizer.json".into());
        }
        let total_total_bytes = selected.iter().try_fold(0_u64, |sum, f| {
            let sz = f
                .size
                .or_else(|| f.lfs.as_ref().map(|l| l.size))
                .ok_or_else(|| format!("Hub omitted file size for {}", f.rfilename))?;
            sum.checked_add(sz)
                .ok_or_else(|| "checkpoint size overflow".to_owned())
        })?;
        if total_total_bytes > MAX_CHECKPOINT_BYTES {
            return Err(format!(
                "checkpoint size {total_total_bytes} bytes exceeds safety cap {MAX_CHECKPOINT_BYTES}"
            ));
        }

        fs::create_dir_all(destination_root)
            .map_err(|err| format!("cannot create checkpoint destination: {err}"))?;
        let root = destination_root
            .canonicalize()
            .map_err(|err| format!("cannot resolve checkpoint destination: {err}"))?;
        let slug = format!(
            "{}--safetensors--{}",
            repo_id.replace('/', "--"),
            &commit[..12]
        );
        let final_dir = root.join(&slug);
        if final_dir.exists() {
            return Err(format!(
                "checkpoint destination already exists: {}",
                final_dir.display()
            ));
        }
        let staging_dir = root.join(format!(".qml-ckpt-stage-{slug}"));
        fs::create_dir_all(&staging_dir)
            .map_err(|err| format!("cannot create checkpoint staging dir: {err}"))?;

        let mut total_bytes = 0_u64;
        let mut downloaded_files = Vec::with_capacity(selected.len());
        for file in &selected {
            let expected_size = file
                .size
                .or_else(|| file.lfs.as_ref().map(|l| l.size))
                .unwrap_or(0);
            let expected_sha = file.lfs.as_ref().map(|l| l.sha256.as_str());
            let url = format!(
                "{FILE_ROOT}/{repo_id}/resolve/{commit}/{}?download=true",
                file.rfilename
            );
            let path = staging_dir.join(&file.rfilename);
            let sha256 = self.download_single_file_resumable(
                &url,
                &path,
                &file.rfilename,
                expected_size,
                expected_sha,
                &mut total_bytes,
                total_total_bytes,
                cancel,
                &mut on_progress,
            )?;
            downloaded_files.push(DownloadedFile {
                name: file.rfilename.clone(),
                bytes: expected_size,
                sha256,
            });
        }

        validate_runtime_sidecars(
            &staging_dir.join("config.json"),
            &staging_dir.join("tokenizer.json"),
        )?;
        fs::rename(&staging_dir, &final_dir)
            .map_err(|err| format!("cannot publish checkpoint {}: {err}", final_dir.display()))?;

        let entry_path = if final_dir.join("model.safetensors.index.json").is_file() {
            final_dir.join("model.safetensors.index.json")
        } else if final_dir.join("model.safetensors").is_file() {
            final_dir.join("model.safetensors")
        } else {
            final_dir.clone()
        };

        Ok(DownloadedCheckpoint {
            repo_id: repo_id.to_owned(),
            revision: commit,
            directory: final_dir.clone(),
            entry_path,
            config_path: final_dir.join("config.json"),
            tokenizer_path: final_dir.join("tokenizer.json"),
            shard_count,
            total_bytes,
            files: downloaded_files,
        })
    }
}

fn build_model_info_url(repo_id: &str, revision: Option<&str>) -> Result<String, String> {
    validate_repo_id(repo_id)?;
    match revision {
        Some(revision) => {
            validate_revision(revision)?;
            // The Hub resolves revisions in the path. A query parameter with
            // this name is ignored and can silently return the current head.
            Ok(format!(
                "{API_ROOT}/{repo_id}/revision/{revision}?blobs=true"
            ))
        }
        None => Ok(format!("{API_ROOT}/{repo_id}?blobs=true")),
    }
}

fn build_model_search_url(query: &str, limit: usize) -> Result<reqwest::Url, String> {
    let query = query.trim();
    if query.is_empty()
        || query.chars().count() > MAX_SEARCH_QUERY_CHARS
        || query.chars().any(char::is_control)
    {
        return Err(format!(
            "model-search text must contain 1 to {MAX_SEARCH_QUERY_CHARS} printable characters"
        ));
    }
    if !(1..=MAX_SEARCH_RESULTS).contains(&limit) {
        return Err(format!(
            "model-search result limit must be between 1 and {MAX_SEARCH_RESULTS}"
        ));
    }
    let mut url = reqwest::Url::parse(API_ROOT)
        .map_err(|err| format!("could not construct Hugging Face search URL: {err}"))?;
    let limit = limit.to_string();
    let mut query_pairs = url.query_pairs_mut();
    query_pairs
        .append_pair("search", query)
        .append_pair("limit", &limit)
        .append_pair("sort", "downloads");
    for field in [
        "sha",
        "downloads",
        "likes",
        "gated",
        "pipeline_tag",
        "lastModified",
    ] {
        query_pairs.append_pair("expand", field);
    }
    drop(query_pairs);
    Ok(url)
}

fn deserialize_gated<'de, D>(deserializer: D) -> Result<bool, D::Error>
where
    D: Deserializer<'de>,
{
    let value = serde_json::Value::deserialize(deserializer)?;
    match value {
        serde_json::Value::Null => Ok(false),
        serde_json::Value::Bool(gated) => Ok(gated),
        serde_json::Value::String(access_mode) => Ok(!access_mode.is_empty()),
        _ => Err(serde::de::Error::custom(
            "expected a boolean or access-mode string for gated metadata",
        )),
    }
}

fn read_bounded(response: Response, max_bytes: u64) -> Result<Vec<u8>, String> {
    if let Some(size) = response.content_length()
        && size > max_bytes
    {
        return Err(format!(
            "Hub response exceeds the {max_bytes}-byte metadata limit"
        ));
    }
    let mut bytes = Vec::new();
    response
        .take(max_bytes + 1)
        .read_to_end(&mut bytes)
        .map_err(|err| format!("cannot read Hub metadata: {err}"))?;
    if bytes.len() as u64 > max_bytes {
        return Err(format!(
            "Hub response exceeds the {max_bytes}-byte metadata limit"
        ));
    }
    Ok(bytes)
}

fn select_bundle_files<'a>(
    info: &'a HubModelInfo,
    qmf_filename: &str,
) -> Result<Vec<&'a HubFile>, String> {
    let mut names = vec![qmf_filename];
    if let Some(config) = preferred_config(info.siblings.iter().map(|file| file.rfilename.as_str()))
    {
        names.push(config);
    }
    names.push("tokenizer.json");
    for optional in [
        "LICENSE",
        "ATTRIBUTION.md",
        "NOTICE",
        "NOTICE.md",
        "SHA256SUMS",
        "SHA256SUMS.txt",
        "README.md",
        "tokenizer_config.json",
        "generation_config.json",
    ] {
        if info.siblings.iter().any(|file| file.rfilename == optional) {
            names.push(optional);
        }
    }
    let mut out = Vec::with_capacity(names.len());
    for name in names {
        if let Some(file) = info.siblings.iter().find(|file| file.rfilename == name) {
            validate_remote_filename(&file.rfilename)?;
            if file.size.unwrap_or(0) > MAX_SMALL_FILE_BYTES && !name.ends_with(".qmf") {
                return Err(format!("sidecar file {name} exceeds the allowed size"));
            }
            if name.ends_with(".qmf") && file.size.unwrap_or(u64::MAX) > MAX_BUNDLE_BYTES {
                return Err(format!("QMF artifact {name} exceeds the bundle-size limit"));
            }
            if name == qmf_filename && file.lfs.is_none() {
                return Err(format!(
                    "Hub omitted the LFS SHA-256 required to verify {qmf_filename}"
                ));
            }
            out.push(file);
        } else if name == qmf_filename {
            return Err(format!("repository lacks selected artifact {qmf_filename}"));
        }
    }
    Ok(out)
}

// Keep the historical 1024 override first, then prefer a published runtime
// override over the model's training configuration.
pub(super) const RUNTIME_CONFIG_NAMES: [&str; 3] = [
    "runtime-config-1024.json",
    "runtime-config.json",
    "config.json",
];

fn preferred_config<'a>(files: impl IntoIterator<Item = &'a str>) -> Option<&'static str> {
    let mut selected = None;
    for file in files {
        if let Some(index) = RUNTIME_CONFIG_NAMES.iter().position(|name| *name == file) {
            selected = Some(selected.map_or(index, |previous: usize| previous.min(index)));
        }
    }
    selected.map(|index| RUNTIME_CONFIG_NAMES[index])
}

fn choose_config(files: &[&HubFile]) -> Option<&'static str> {
    preferred_config(files.iter().map(|file| file.rfilename.as_str()))
}

#[cfg(test)]
#[test]
fn runtime_config_priority_is_independent_of_listing_order() {
    assert_eq!(
        preferred_config(["config.json", "runtime-config.json"]),
        Some("runtime-config.json")
    );
    assert_eq!(
        preferred_config([
            "runtime-config.json",
            "config.json",
            "runtime-config-1024.json"
        ]),
        Some("runtime-config-1024.json")
    );
    assert_eq!(preferred_config(["config.json"]), Some("config.json"));
    assert_eq!(preferred_config(["nested/config.json"]), None);
}

fn validate_runtime_sidecars(config_path: &Path, tokenizer_path: &Path) -> Result<(), String> {
    let config_bytes = fs::read(config_path)
        .map_err(|err| format!("cannot read downloaded runtime config: {err}"))?;
    if config_bytes.len() as u64 > MAX_SMALL_FILE_BYTES {
        return Err("downloaded runtime config exceeds the safe size limit".into());
    }
    qml_runtime::TransformerConfig::from_hf_config_bytes(&config_bytes)
        .map_err(|err| format!("downloaded runtime config is not admitted by Q-Core: {err}"))?;
    let tokenizer_bytes = fs::metadata(tokenizer_path)
        .map_err(|err| format!("cannot stat downloaded tokenizer: {err}"))?
        .len();
    if tokenizer_bytes > MAX_SMALL_FILE_BYTES {
        return Err("downloaded tokenizer.json exceeds the safe size limit".into());
    }
    qml_tokenizer::BpeTokenizer::from_file(tokenizer_path)
        .map_err(|err| format!("downloaded tokenizer is invalid: {err}"))?;
    Ok(())
}

#[derive(Serialize)]
struct BundleManifest<'a> {
    schema: &'static str,
    repo_id: &'a str,
    revision: &'a str,
    variant: &'a str,
    license: Option<&'a str>,
    files: &'a [DownloadedFile],
}

fn unique_staging_dir(root: &Path, name: &str) -> Result<PathBuf, String> {
    for attempt in 0..64_u32 {
        let staging = root.join(format!(".{name}.partial-{}-{attempt}", std::process::id()));
        match fs::create_dir(&staging) {
            Ok(()) => return Ok(staging),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(format!("cannot create staging directory: {err}")),
        }
    }
    Err("could not allocate a unique staging directory".into())
}

struct StagingGuard {
    path: PathBuf,
    armed: bool,
}

impl StagingGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for StagingGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

fn validate_repo_id(repo_id: &str) -> Result<(), String> {
    let mut parts = repo_id.split('/');
    let owner = parts.next().unwrap_or_default();
    let repo = parts.next().unwrap_or_default();
    if parts.next().is_some() || !valid_hub_segment(owner) || !valid_hub_segment(repo) {
        return Err("repository id must be a safe owner/repository pair".into());
    }
    Ok(())
}

fn valid_hub_segment(segment: &str) -> bool {
    !segment.is_empty()
        && segment.len() <= 96
        && segment
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.'))
        && segment != "."
        && segment != ".."
}

fn validate_revision(revision: &str) -> Result<(), String> {
    if revision == "main"
        || (revision.len() == 40 && revision.bytes().all(|b| b.is_ascii_hexdigit()))
    {
        Ok(())
    } else {
        Err("revision must be 'main' or a full 40-hex commit SHA".into())
    }
}

fn validate_commit_sha(sha: &str) -> Result<(), String> {
    if sha.len() == 40 && sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        Ok(())
    } else {
        Err("Hugging Face returned an invalid commit revision".into())
    }
}

fn validate_sha256(sha: &str) -> Result<(), String> {
    if sha.len() == 64 && sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        Ok(())
    } else {
        Err("Hugging Face returned an invalid LFS SHA-256".into())
    }
}

fn validate_remote_filename(filename: &str) -> Result<(), String> {
    if filename.is_empty()
        || filename == "."
        || filename == ".."
        || filename.contains(['/', '\\', ':'])
        || filename.len() > 160
        || !filename
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-'))
    {
        return Err(format!("unsafe or unsupported Hub filename: {filename}"));
    }
    Ok(())
}

fn is_hugging_face_host(host: &str) -> bool {
    let host = host.to_ascii_lowercase();
    host == "huggingface.co"
        || host.ends_with(".huggingface.co")
        || host == "hf.co"
        || host.ends_with(".hf.co")
}

fn select_canonical_safetensors_shards(siblings: &[HubFile]) -> Vec<&HubFile> {
    let has_index = siblings
        .iter()
        .any(|f| f.rfilename == "model.safetensors.index.json");
    let has_numbered = has_index
        && siblings.iter().any(|f| {
            !f.rfilename.contains('/')
                && f.rfilename.starts_with("model-")
                && f.rfilename.to_ascii_lowercase().ends_with(".safetensors")
        });
    siblings
        .iter()
        .filter(|f| {
            !f.rfilename.contains('/')
                && f.rfilename.to_ascii_lowercase().ends_with(".safetensors")
                && !(has_numbered && f.rfilename.eq_ignore_ascii_case("consolidated.safetensors"))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{
        HubModelInfo, HubModelSummary, HuggingFaceClient, build_model_info_url,
        build_model_search_url, select_bundle_files, validate_remote_filename, validate_repo_id,
        validate_revision,
    };
    use std::fs::File;
    use std::path::PathBuf;
    use std::sync::atomic::AtomicBool;

    #[test]
    fn repository_ids_and_revisions_reject_url_injection() {
        assert!(validate_repo_id("ShamelesAbyss/Qwen2.5-Coder-14B-Instruct-QMF").is_ok());
        assert!(validate_repo_id("owner/repo/extra").is_err());
        assert!(validate_repo_id("owner/../private").is_err());
        assert!(validate_repo_id("https://example.com/repo").is_err());
        assert!(validate_revision("5a21fc1da6a7ce45eee47c6c87fa20c7b94bd765").is_ok());
        assert!(validate_revision("main").is_ok());
        assert!(validate_revision("../../main").is_err());
    }

    #[test]
    fn model_metadata_uses_the_revision_path_and_preserves_lfs_metadata() {
        let repo = "owner/model";
        let pin = "5a21fc1da6a7ce45eee47c6c87fa20c7b94bd765";
        assert_eq!(
            build_model_info_url(repo, Some(pin)).unwrap(),
            format!("https://huggingface.co/api/models/{repo}/revision/{pin}?blobs=true")
        );
        assert_eq!(
            build_model_info_url(repo, Some("main")).unwrap(),
            "https://huggingface.co/api/models/owner/model/revision/main?blobs=true"
        );
        assert_eq!(
            build_model_info_url(repo, None).unwrap(),
            "https://huggingface.co/api/models/owner/model?blobs=true"
        );
        assert!(build_model_info_url(repo, Some("main?blobs=false")).is_err());
        assert!(build_model_info_url("owner/../private", Some(pin)).is_err());
    }

    #[test]
    #[ignore = "contacts public Hugging Face metadata only; downloads no weights"]
    fn live_historical_pin_resolves_the_verified_pilot_metadata() {
        let repo = "ShamelesAbyss/SmolLM2-360M-Instruct-QMF";
        let pin = "d7a316b17697d152a668d0fdf0c9e5d88e0c5d4a";
        let client = HuggingFaceClient::new().unwrap();
        let info = client.inspect_public_model(repo, Some(pin)).unwrap();
        assert_eq!(info.sha, pin);
        let file = info
            .siblings
            .iter()
            .find(|file| file.rfilename == "int3-general.qmf")
            .unwrap();
        let lfs = file.lfs.as_ref().unwrap();
        assert_eq!(lfs.size, 147_894_928);
        assert_eq!(
            lfs.sha256,
            "fe5a6c460f7bce09c8a6d519b2d7af8a3db3c33c9b153b7aa0ea1a4c2fe878e8"
        );
    }

    #[test]
    fn model_search_url_is_bounded_and_requests_an_immutable_revision() {
        let url = build_model_search_url("  Qwen model  ", 3).unwrap();
        let pairs: Vec<_> = url.query_pairs().collect();
        assert!(
            pairs
                .iter()
                .any(|(key, value)| key == "search" && value == "Qwen model")
        );
        assert!(
            pairs
                .iter()
                .any(|(key, value)| key == "limit" && value == "3")
        );
        assert!(
            pairs
                .iter()
                .any(|(key, value)| key == "sort" && value == "downloads")
        );
        assert!(
            pairs
                .iter()
                .any(|(key, value)| key == "expand" && value == "sha")
        );
        assert!(
            pairs
                .iter()
                .any(|(key, value)| key == "expand" && value == "gated")
        );
        assert_eq!(pairs.iter().filter(|(key, _)| key == "expand").count(), 6);
        assert!(build_model_search_url(" ", 1).is_err());
        assert!(build_model_search_url("bad\nquery", 1).is_err());
        assert!(build_model_search_url(&"x".repeat(129), 1).is_err());
        assert!(build_model_search_url("Qwen", 0).is_err());
        assert!(build_model_search_url("Qwen", 51).is_err());
    }

    #[test]
    fn hub_search_parses_boolean_and_string_gating_without_assuming_access() {
        let gated: HubModelSummary = serde_json::from_str(
            r#"{"id":"owner/model","sha":"5a21fc1da6a7ce45eee47c6c87fa20c7b94bd765","gated":"auto","downloads":4,"likes":2}"#,
        )
        .unwrap();
        assert!(gated.gated);
        assert_eq!(
            gated.sha.as_deref(),
            Some("5a21fc1da6a7ce45eee47c6c87fa20c7b94bd765")
        );

        let open: HubModelSummary = serde_json::from_str(
            r#"{"id":"owner/open-model","sha":"5a21fc1da6a7ce45eee47c6c87fa20c7b94bd765","gated":false}"#,
        )
        .unwrap();
        assert!(!open.gated);

        let absent: HubModelInfo = serde_json::from_str(
            r#"{"id":"owner/open-model","sha":"5a21fc1da6a7ce45eee47c6c87fa20c7b94bd765"}"#,
        )
        .unwrap();
        assert!(!absent.gated);
    }

    #[test]
    fn remote_file_names_cannot_escape_the_staging_directory() {
        for name in ["../model.qmf", "sub/model.qmf", "C:\\model.qmf", "..", ""] {
            assert!(validate_remote_filename(name).is_err(), "accepted {name:?}");
        }
        assert!(validate_remote_filename("qmr200.qmf").is_ok());
        assert!(validate_remote_filename(".gitattributes").is_ok());
    }

    #[test]
    fn model_file_selection_prefers_bounded_runtime_config_and_only_selected_qmf() {
        let info: HubModelInfo = serde_json::from_str(
            r#"{
                "id":"ShamelesAbyss/Qwen2.5-Coder-14B-Instruct-QMF",
                "sha":"5a21fc1da6a7ce45eee47c6c87fa20c7b94bd765",
                "siblings":[
                    {"rfilename":"int2.qmf","size":4157361402,"lfs":{"sha256":"8b583c51208b88d4951dc805ee603e113ca9cccf0e6e84332d3ae49a50071171","size":4157361402}},
                    {"rfilename":"int3.qmf","size":6003510569,"lfs":{"sha256":"181e5c6afa8cf1af9399b44212b9d8bc1e4be6e2c6a278d88616fed5e475a5c3","size":6003510569}},
                    {"rfilename":"qmr200.qmf","size":3692505269,"lfs":{"sha256":"5bd92f17d64d6085181ef3ace2af7e0078a0f494e73c63e4af678f963c2b2cd1","size":3692505269}},
                    {"rfilename":"runtime-config-1024.json","size":661},
                    {"rfilename":"config.json","size":663},
                    {"rfilename":"tokenizer.json","size":7031645},
                    {"rfilename":"LICENSE","size":11343}
                ]
            }"#,
        )
        .unwrap();
        let selected = select_bundle_files(&info, "qmr200.qmf").unwrap();
        let names: Vec<_> = selected
            .iter()
            .map(|file| file.rfilename.as_str())
            .collect();
        assert!(names.contains(&"qmr200.qmf"));
        assert!(names.contains(&"runtime-config-1024.json"));
        assert!(names.contains(&"tokenizer.json"));
        assert!(names.contains(&"LICENSE"));
        assert!(!names.contains(&"int2.qmf"));
        assert!(!names.contains(&"int3.qmf"));
    }

    #[test]
    #[ignore = "contacts public Hugging Face metadata only; does not download model weights"]
    fn live_public_model_search_and_pinned_file_inventory_smoke() {
        let client = HuggingFaceClient::new().unwrap();
        let results = client.search_public_models("Qwen2.5-Coder", 3).unwrap();
        assert!(!results.is_empty());
        assert!(results.iter().any(|model| {
            model.sha.as_deref().is_some_and(|sha| {
                sha.len() == 40 && sha.bytes().all(|byte| byte.is_ascii_hexdigit())
            })
        }));

        let info = client
            .inspect_public_model(
                "ShamelesAbyss/Qwen2.5-Coder-14B-Instruct-QMF",
                Some("5a21fc1da6a7ce45eee47c6c87fa20c7b94bd765"),
            )
            .unwrap();
        assert_eq!(info.sha, "5a21fc1da6a7ce45eee47c6c87fa20c7b94bd765");
        assert!(
            info.siblings
                .iter()
                .any(|file| file.rfilename == "qmr200.qmf")
        );
    }

    #[test]
    #[ignore = "downloads a 3.69 GB public artifact; set QML_HF_TEST_DIR and run this test explicitly"]
    fn real_pinned_qmr200_download_matches_existing_local_artifact() {
        let destination = PathBuf::from(
            std::env::var_os("QML_HF_TEST_DIR")
                .expect("set QML_HF_TEST_DIR to a new, empty destination root"),
        );
        let local_qmf = PathBuf::from(
            std::env::var_os("QML_HF_EXPECTED_LOCAL_QMF")
                .expect("set QML_HF_EXPECTED_LOCAL_QMF to the existing local qmr200.qmf"),
        );
        let client = HuggingFaceClient::new().unwrap();
        let info = client
            .inspect_public_model(
                "ShamelesAbyss/Qwen2.5-Coder-14B-Instruct-QMF",
                Some("5a21fc1da6a7ce45eee47c6c87fa20c7b94bd765"),
            )
            .unwrap();
        assert_eq!(info.sha, "5a21fc1da6a7ce45eee47c6c87fa20c7b94bd765");
        let downloaded = client
            .download_qmf_bundle(
                &info.id,
                Some(&info.sha),
                "qmr200.qmf",
                &destination,
                &AtomicBool::new(false),
                |_| {},
            )
            .unwrap();
        assert_eq!(
            downloaded
                .files
                .iter()
                .find(|file| file.name == "qmr200.qmf")
                .unwrap()
                .bytes,
            3_692_505_269
        );
        let downloaded_sha =
            qml_core::sha256_reader(File::open(downloaded.qmf_path).unwrap()).unwrap();
        let local_sha = qml_core::sha256_reader(File::open(local_qmf).unwrap()).unwrap();
        assert_eq!(
            downloaded_sha,
            "5bd92f17d64d6085181ef3ace2af7e0078a0f494e73c63e4af678f963c2b2cd1"
        );
        assert_eq!(downloaded_sha, local_sha);
        assert!(downloaded.directory.join("qml-model-bundle.json").is_file());
        assert!(downloaded.config_path.is_file());
        assert!(downloaded.tokenizer_path.is_file());
    }

    #[test]
    fn deduplicates_consolidated_safetensors_when_sharded_index_exists() {
        let siblings = vec![
            super::HubFile {
                rfilename: "consolidated.safetensors".into(),
                size: Some(47_000_000_000),
                lfs: None,
            },
            super::HubFile {
                rfilename: "model-00001-of-00002.safetensors".into(),
                size: Some(23_500_000_000),
                lfs: None,
            },
            super::HubFile {
                rfilename: "model-00002-of-00002.safetensors".into(),
                size: Some(23_500_000_000),
                lfs: None,
            },
            super::HubFile {
                rfilename: "model.safetensors.index.json".into(),
                size: Some(128_000),
                lfs: None,
            },
        ];
        let picked = super::select_canonical_safetensors_shards(&siblings);
        assert_eq!(picked.len(), 2);
        assert!(
            !picked
                .iter()
                .any(|f| f.rfilename == "consolidated.safetensors")
        );
    }
}
