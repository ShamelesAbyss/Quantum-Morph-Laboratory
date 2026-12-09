//! Standardized research-campaign directory layout.
//!
//! ```text
//! <campaign>/
//!     campaign.json            exact configuration + stage/profile state (resumable)
//!     source-manifest.json     checkpoint files, sizes, optional SHA-256, parameter count
//!     environment.json         QML version, OS, CPU, RAM, GPU adapters
//!     profiles/                QMF artifacts (one per profile) + verified engine caches
//!                              (_ref_logits.qref, _cal_profile.qcal or _cal_profile.qcal.d/)
//!     checkpoints/             Pass-1 forge checkpoints (per profile)
//!     benchmarks/              benchmark JSON/CSV per profile + raw ladder output
//!     reports/                 campaign-report.md, profiles.csv, results.json
//!     recovery/                recovery-manifest.json, config/tokenizer copies, RECOVERY.md
//!     logs/                    full engine logs per run
//!     SHA256SUMS.txt           checksums of every archived file
//!     archival-manifest.json   archive index (files, bytes, hashes, provenance)
//! ```
//! Calibration caches stay in `profiles/` where the ladder engine binds them to the artifact
//! directory; large artifacts are never duplicated.

use std::io::Write;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CampaignLayout {
    pub root: PathBuf,
}

impl CampaignLayout {
    pub fn new(root: &Path) -> Self {
        Self {
            root: root.to_path_buf(),
        }
    }
    pub fn campaign_json(&self) -> PathBuf {
        self.root.join("campaign.json")
    }
    pub fn source_manifest(&self) -> PathBuf {
        self.root.join("source-manifest.json")
    }
    pub fn environment(&self) -> PathBuf {
        self.root.join("environment.json")
    }
    pub fn profiles(&self) -> PathBuf {
        self.root.join("profiles")
    }
    pub fn checkpoints(&self) -> PathBuf {
        self.root.join("checkpoints")
    }
    pub fn benchmarks(&self) -> PathBuf {
        self.root.join("benchmarks")
    }
    pub fn reports(&self) -> PathBuf {
        self.root.join("reports")
    }
    pub fn recovery(&self) -> PathBuf {
        self.root.join("recovery")
    }
    pub fn logs(&self) -> PathBuf {
        self.root.join("logs")
    }
    pub fn sha256sums(&self) -> PathBuf {
        self.root.join("SHA256SUMS.txt")
    }
    pub fn archival_manifest(&self) -> PathBuf {
        self.root.join("archival-manifest.json")
    }
    /// Artifact path the ladder engine publishes for `label`.
    pub fn artifact(&self, label: &str) -> PathBuf {
        self.profiles()
            .join(format!("{}.qmf", label.to_lowercase()))
    }

    pub fn create(&self) -> std::io::Result<()> {
        for d in [
            self.root.clone(),
            self.profiles(),
            self.checkpoints(),
            self.benchmarks(),
            self.reports(),
            self.recovery(),
            self.logs(),
        ] {
            std::fs::create_dir_all(d)?;
        }
        Ok(())
    }
}

/// Filesystem-safe campaign identifier: `<slug>-<unix seconds>`.
pub fn campaign_id(name: &str, unix: u64) -> String {
    let mut slug: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    while slug.contains("--") {
        slug = slug.replace("--", "-");
    }
    let slug = slug.trim_matches('-');
    let slug = if slug.is_empty() { "campaign" } else { slug };
    format!("{}-{unix}", &slug[..slug.len().min(48)])
}

/// Write via a same-directory temporary file, fsync, and rename (atomic replacement).
pub fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent)?;
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("campaign");
    let tmp = parent.join(format!(".{name}.tmp-{}", std::process::id()));
    {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

/// Total bytes of regular files under `dir` (bounded walk; symlinks are not followed).
pub fn directory_bytes(dir: &Path) -> u64 {
    let mut total = 0u64;
    let mut stack = vec![dir.to_path_buf()];
    let mut visited = 0usize;
    while let Some(d) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&d) else {
            continue;
        };
        for e in entries.filter_map(Result::ok) {
            visited += 1;
            if visited > 1_000_000 {
                return total;
            }
            let Ok(ft) = e.file_type() else { continue };
            if ft.is_dir() {
                stack.push(e.path());
            } else if ft.is_file() {
                total = total.saturating_add(e.metadata().map(|m| m.len()).unwrap_or(0));
            }
        }
    }
    total
}

/// Streaming SHA-256 of a file.
pub fn sha256_file(path: &Path) -> std::io::Result<String> {
    qml_core::sha256_reader(std::io::BufReader::with_capacity(
        1 << 20,
        std::fs::File::open(path)?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_are_filesystem_safe() {
        assert_eq!(campaign_id("LFM2.5 24B / A2B!!", 7), "lfm2-5-24b-a2b-7");
        assert_eq!(campaign_id("***", 1), "campaign-1");
        assert!(campaign_id(&"x".repeat(300), 2).len() <= 48 + 2);
    }

    #[test]
    fn atomic_write_replaces_and_leaves_no_temporaries() {
        let tmp = tempfile::tempdir().unwrap();
        let p = tmp.path().join("a.json");
        write_atomic(&p, b"one").unwrap();
        write_atomic(&p, b"two").unwrap();
        assert_eq!(std::fs::read(&p).unwrap(), b"two");
        assert_eq!(std::fs::read_dir(tmp.path()).unwrap().count(), 1);
        let layout = CampaignLayout::new(&tmp.path().join("c"));
        layout.create().unwrap();
        std::fs::write(layout.profiles().join("x.qmf"), [0u8; 10]).unwrap();
        assert_eq!(directory_bytes(&layout.root), 10);
        assert_eq!(
            layout.artifact("QMR-175-v2"),
            layout.profiles().join("qmr-175-v2.qmf")
        );
    }
}
