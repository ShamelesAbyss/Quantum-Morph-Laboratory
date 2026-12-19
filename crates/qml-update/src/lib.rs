//! Q-UPDATE — Native, secure, transactional application updater for Quantum Morph Laboratory.
//!
//! Authorized strictly for official `ShamelesAbyss/Quantum-Morph-Laboratory` GitHub Releases.

pub mod release_feed;
pub mod security;
pub mod transaction;

pub use release_feed::{
    ALLOWED_DOWNLOAD_HOSTS, AvailableRelease, GitHubAsset, GitHubRelease, OFFICIAL_RELEASES_API,
    OFFICIAL_RELEASES_PAGE, OFFICIAL_REPO, UpdateCheckOutcome, build_secure_http_client,
    evaluate_release, expected_package_asset_name, fetch_latest_release, is_compatible_upgrade,
    parse_semver_tag, validate_official_url,
};
pub use security::{
    ExtractLimits, SignaturePolicy, VerificationReport, extract_tar_gz_safe, extract_zip_safe,
    hash_file_sha256, validate_relative_safe_path, verify_release_manifest,
    verify_sha256_sums_text,
};
pub use transaction::{
    HEALTH_ENV_FILE, HEALTH_ENV_TX_ID, MANAGED_FILES_FILENAME, ManagedFileEntry,
    ManagedFilesManifest, StartupHealthMarker, TransactionState, UpdateLock, UpdateTransaction,
    check_install_writable, check_no_active_workloads, emit_startup_health_marker_if_requested,
    execute_transaction, prepare_transaction, read_journal, write_journal_atomic,
};

use qml_core::Sha256;
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

const MAX_RELEASE_PACKAGE_BYTES: u64 = 512 * 1024 * 1024;
const MAX_SMALL_META_BYTES: u64 = 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpdatePreferences {
    pub auto_check_on_startup: bool,
    pub auto_download_when_available: bool,
    pub check_interval_hours: u64,
    pub signature_policy: SignaturePolicy,
    #[serde(default)]
    pub postponed_version: Option<String>,
}

impl Default for UpdatePreferences {
    fn default() -> Self {
        Self {
            auto_check_on_startup: true,
            auto_download_when_available: false, // explicit consent required
            check_interval_hours: 24,
            signature_policy: SignaturePolicy::WarnUnsigned,
            postponed_version: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DownloadProgressInfo {
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct StagedUpdate {
    pub release: AvailableRelease,
    pub staging_dir: PathBuf,
    pub archive_path: PathBuf,
    pub extracted_dir: PathBuf,
    pub verification: VerificationReport,
}

/// Download a verified official release archive + checksums + manifest into `staging_root`.
pub fn download_and_stage_release<F>(
    release: &AvailableRelease,
    staging_root: &Path,
    policy: SignaturePolicy,
    cancel: &AtomicBool,
    mut on_progress: F,
) -> Result<StagedUpdate, String>
where
    F: FnMut(DownloadProgressInfo),
{
    let staging_dir = staging_root.join(format!("qml-update-{}", release.tag));
    if staging_dir.exists() {
        let _ = fs::remove_dir_all(&staging_dir);
    }
    fs::create_dir_all(&staging_dir).map_err(|e| format!("create staging dir failed: {e}"))?;

    let client = build_secure_http_client(Duration::from_secs(120))?;
    let sums_text = fetch_small_text(&client, &release.checksums_asset.browser_download_url)?;
    let manifest_text = fetch_small_text(&client, &release.manifest_asset.browser_download_url)?;

    let archive_path = staging_dir.join(&release.package_asset.name);
    let dl_res = download_file_hashed(
        &client,
        &release.package_asset.browser_download_url,
        &archive_path,
        release.package_asset.size,
        cancel,
        &mut on_progress,
    );
    let (bytes, sha256) = match dl_res {
        Ok(v) => v,
        Err(e) => {
            let _ = fs::remove_dir_all(&staging_dir);
            return Err(e);
        }
    };

    if let Err(e) = verify_sha256_sums_text(&sums_text, &release.package_asset.name, &sha256) {
        let _ = fs::remove_dir_all(&staging_dir);
        return Err(e);
    }
    let verification = match verify_release_manifest(
        &manifest_text,
        &release.tag,
        &release.package_asset.name,
        bytes,
        &sha256,
        policy,
    ) {
        Ok(v) => v,
        Err(e) => {
            let _ = fs::remove_dir_all(&staging_dir);
            return Err(e);
        }
    };

    let extracted_dir = staging_dir.join("extracted");
    let extract_res = if release.package_asset.name.ends_with(".zip") {
        extract_zip_safe(&archive_path, &extracted_dir, ExtractLimits::default())
    } else if release.package_asset.name.ends_with(".tar.gz") {
        extract_tar_gz_safe(&archive_path, &extracted_dir, ExtractLimits::default())
    } else {
        Err(format!(
            "unsupported update archive format: {}",
            release.package_asset.name
        ))
    };
    if let Err(e) = extract_res {
        let _ = fs::remove_dir_all(&staging_dir);
        return Err(e);
    }

    Ok(StagedUpdate {
        release: release.clone(),
        staging_dir,
        archive_path,
        extracted_dir,
        verification,
    })
}

fn fetch_small_text(client: &reqwest::blocking::Client, url: &str) -> Result<String, String> {
    let _ = validate_official_url(url)?;
    let resp = client
        .get(url)
        .send()
        .map_err(|e| format!("download metadata failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("metadata download returned HTTP {}", resp.status()));
    }
    let mut buf = Vec::new();
    resp.take(MAX_SMALL_META_BYTES)
        .read_to_end(&mut buf)
        .map_err(|e| format!("read metadata failed: {e}"))?;
    String::from_utf8(buf).map_err(|_| "metadata file is not valid UTF-8".into())
}

fn download_file_hashed<F>(
    client: &reqwest::blocking::Client,
    url: &str,
    dest: &Path,
    expected_total: u64,
    cancel: &AtomicBool,
    on_progress: &mut F,
) -> Result<(u64, String), String>
where
    F: FnMut(DownloadProgressInfo),
{
    let _ = validate_official_url(url)?;
    if expected_total > MAX_RELEASE_PACKAGE_BYTES {
        return Err(format!(
            "release package exceeds maximum allowed size ({expected_total} > {MAX_RELEASE_PACKAGE_BYTES})"
        ));
    }
    let mut resp = client
        .get(url)
        .send()
        .map_err(|e| format!("download package failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("package download returned HTTP {}", resp.status()));
    }
    let mut out = File::create(dest).map_err(|e| format!("create package file failed: {e}"))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total = 0u64;
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err("download cancelled by user".into());
        }
        let n = resp
            .read(&mut buf)
            .map_err(|e| format!("download stream error: {e}"))?;
        if n == 0 {
            break;
        }
        total = total
            .checked_add(n as u64)
            .ok_or_else(|| "download size overflow".to_string())?;
        if total > MAX_RELEASE_PACKAGE_BYTES {
            return Err("download exceeded maximum allowed size".into());
        }
        hasher.update(&buf[..n]);
        out.write_all(&buf[..n])
            .map_err(|e| format!("write package chunk failed: {e}"))?;
        on_progress(DownloadProgressInfo {
            downloaded_bytes: total,
            total_bytes: expected_total.max(total),
        });
    }
    out.sync_all()
        .map_err(|e| format!("sync package file failed: {e}"))?;
    Ok((total, qml_core::sha256_hex(&hasher.finalize())))
}
