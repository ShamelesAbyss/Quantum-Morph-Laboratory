//! Official GitHub Releases API discovery, semver filtering, and strict origin allowlisting.

use semver::Version;
use serde::{Deserialize, Serialize};
use std::io::Read;
use std::time::Duration;

pub const OFFICIAL_REPO: &str = "ShamelesAbyss/Quantum-Morph-Laboratory";
pub const OFFICIAL_RELEASES_API: &str =
    "https://api.github.com/repos/ShamelesAbyss/Quantum-Morph-Laboratory/releases/latest";
pub const OFFICIAL_RELEASES_PAGE: &str =
    "https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/releases";

pub const ALLOWED_DOWNLOAD_HOSTS: &[&str] = &[
    "github.com",
    "api.github.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
];

const MAX_API_JSON_BYTES: u64 = 2 * 1024 * 1024;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct GitHubRelease {
    pub tag_name: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub body: Option<String>,
    #[serde(default)]
    pub draft: bool,
    #[serde(default)]
    pub prerelease: bool,
    #[serde(default)]
    pub html_url: Option<String>,
    #[serde(default)]
    pub published_at: Option<String>,
    #[serde(default)]
    pub assets: Vec<GitHubAsset>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct GitHubAsset {
    pub name: String,
    pub browser_download_url: String,
    #[serde(default)]
    pub size: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AvailableRelease {
    pub version: String,
    pub tag: String,
    pub codename: String,
    pub release_notes: String,
    pub html_url: String,
    pub published_at: Option<String>,
    pub package_asset: GitHubAsset,
    pub checksums_asset: GitHubAsset,
    pub manifest_asset: GitHubAsset,
}

#[derive(Debug, Clone)]
pub enum UpdateCheckOutcome {
    UpToDate { current: String, latest: String },
    Available(Box<AvailableRelease>),
    SkippedPrereleaseOrDraft { tag: String },
    Offline(String),
    RateLimited(String),
}

/// Parse `v0.13.0` or `0.13.0` into a strict `semver::Version`.
pub fn parse_semver_tag(tag: &str) -> Result<Version, String> {
    let trimmed = tag.trim();
    let stripped = trimmed
        .strip_prefix('v')
        .or_else(|| trimmed.strip_prefix('V'))
        .unwrap_or(trimmed);
    if stripped.is_empty() {
        return Err("empty version tag".into());
    }
    Version::parse(stripped).map_err(|e| format!("invalid semver tag '{tag}': {e}"))
}

/// True strictly when candidate is a stable non-draft, non-prerelease release newer than `current`.
pub fn is_compatible_upgrade(
    current: &Version,
    candidate: &Version,
    draft: bool,
    prerelease: bool,
) -> bool {
    !draft && !prerelease && candidate.pre.is_empty() && candidate > current
}

/// Extract display codename from release title (`v0.13.0 | LUMINA` -> `LUMINA`).
pub fn extract_codename(title: Option<&str>, tag: &str) -> String {
    if let Some(t) = title {
        if let Some((_, right)) = t.split_once('|') {
            let trimmed = right.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
        let cleaned = t.trim();
        if !cleaned.is_empty() && cleaned != tag {
            return cleaned.to_string();
        }
    }
    tag.to_string()
}

/// Enforce HTTPS-only, no embedded credentials, no fragments, and exact official GitHub hosts.
pub fn validate_official_url(url_str: &str) -> Result<reqwest::Url, String> {
    let url = reqwest::Url::parse(url_str).map_err(|e| format!("invalid URL '{url_str}': {e}"))?;
    if url.scheme() != "https" {
        return Err(format!("non-HTTPS URL rejected: {url_str}"));
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err("URLs with embedded credentials are rejected".into());
    }
    if url.fragment().is_some() {
        return Err("URLs with fragments are rejected".into());
    }
    let host = url
        .host_str()
        .ok_or_else(|| "URL missing hostname".to_string())?
        .to_ascii_lowercase();
    if !ALLOWED_DOWNLOAD_HOSTS.iter().any(|&h| h == host) {
        return Err(format!("unauthorized download origin rejected: {host}"));
    }
    Ok(url)
}

/// Expected package asset name for the given platform/architecture and release tag.
pub fn expected_package_asset_name(tag: &str, os: &str, arch: &str) -> Result<String, String> {
    match (os, arch) {
        ("windows", "x86_64") => Ok(format!(
            "Quantum-Morph-Laboratory-{tag}-Windows-x64-Portable.zip"
        )),
        ("linux", "x86_64") => Ok(format!("Quantum-Morph-Laboratory-{tag}-Linux-x64.tar.gz")),
        _ => Err(format!(
            "no native Q-UPDATE package is defined for {os}/{arch}"
        )),
    }
}

/// Inspect a fetched `GitHubRelease` against `current_version` and target OS/arch.
pub fn evaluate_release(
    release: &GitHubRelease,
    current_version: &Version,
    os: &str,
    arch: &str,
) -> Result<UpdateCheckOutcome, String> {
    if release.draft || release.prerelease {
        return Ok(UpdateCheckOutcome::SkippedPrereleaseOrDraft {
            tag: release.tag_name.clone(),
        });
    }
    let candidate = parse_semver_tag(&release.tag_name)?;
    if !candidate.pre.is_empty() {
        return Ok(UpdateCheckOutcome::SkippedPrereleaseOrDraft {
            tag: release.tag_name.clone(),
        });
    }
    if !is_compatible_upgrade(current_version, &candidate, false, false) {
        return Ok(UpdateCheckOutcome::UpToDate {
            current: current_version.to_string(),
            latest: candidate.to_string(),
        });
    }

    let pkg_name = expected_package_asset_name(&release.tag_name, os, arch)?;
    let find_asset = |name: &str| -> Result<GitHubAsset, String> {
        let a = release
            .assets
            .iter()
            .find(|a| a.name == name)
            .cloned()
            .ok_or_else(|| format!("release {} missing required asset {name}", release.tag_name))?;
        let _ = validate_official_url(&a.browser_download_url)?;
        Ok(a)
    };
    let package_asset = find_asset(&pkg_name)?;
    let checksums_asset = find_asset("SHA256SUMS.txt")?;
    let manifest_asset = find_asset("RELEASE_MANIFEST.json")?;

    Ok(UpdateCheckOutcome::Available(Box::new(AvailableRelease {
        version: candidate.to_string(),
        tag: release.tag_name.clone(),
        codename: extract_codename(release.name.as_deref(), &release.tag_name),
        release_notes: release.body.clone().unwrap_or_default(),
        html_url: OFFICIAL_RELEASES_PAGE.to_string(),
        published_at: release.published_at.clone(),
        package_asset,
        checksums_asset,
        manifest_asset,
    })))
}

/// Build an HTTPS-validated blocking client whose redirects strictly enforce `ALLOWED_DOWNLOAD_HOSTS`.
pub fn build_secure_http_client(timeout: Duration) -> Result<reqwest::blocking::Client, String> {
    let policy = reqwest::redirect::Policy::custom(|attempt| {
        if attempt.previous().len() >= 5 {
            return attempt.error("too many redirects");
        }
        match validate_official_url(attempt.url().as_str()) {
            Ok(_) => attempt.follow(),
            Err(e) => attempt.error(e),
        }
    });
    reqwest::blocking::Client::builder()
        .user_agent(format!(
            "Quantum-Morph-Laboratory/{}",
            qml_core::release::VERSION
        ))
        .https_only(true)
        .timeout(timeout)
        .redirect(policy)
        .build()
        .map_err(|e| format!("failed to build HTTPS client: {e}"))
}

/// Query the official GitHub Releases API asynchronously-friendly (blocking; run on worker thread).
pub fn fetch_latest_release(
    current_version: &Version,
    os: &str,
    arch: &str,
) -> Result<UpdateCheckOutcome, String> {
    let client = build_secure_http_client(Duration::from_secs(15))?;
    let resp = match client
        .get(OFFICIAL_RELEASES_API)
        .header("Accept", "application/vnd.github+json")
        .send()
    {
        Ok(r) => r,
        Err(e) => {
            return Ok(UpdateCheckOutcome::Offline(format!(
                "Unable to reach GitHub Releases API: {e}"
            )));
        }
    };
    let status = resp.status();
    if status.as_u16() == 403 || status.as_u16() == 429 {
        return Ok(UpdateCheckOutcome::RateLimited(format!(
            "GitHub API returned HTTP {status}; retry later."
        )));
    }
    if !status.is_success() {
        return Err(format!("GitHub Releases API returned HTTP {status}"));
    }
    let mut body = Vec::new();
    resp.take(MAX_API_JSON_BYTES)
        .read_to_end(&mut body)
        .map_err(|e| format!("read GitHub API response failed: {e}"))?;
    let release: GitHubRelease = serde_json::from_slice(&body)
        .map_err(|e| format!("malformed GitHub Releases JSON: {e}"))?;
    evaluate_release(&release, current_version, os, arch)
}
