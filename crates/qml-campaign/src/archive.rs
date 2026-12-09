//! Recovery bundle (stage 11) and research archival (stage 12).
//!
//! Archival is local only: it writes `SHA256SUMS.txt` and `archival-manifest.json` inside the
//! campaign directory. Publication to Hugging Face or any other host is a separate operator
//! action that this crate never performs.

use crate::layout::{CampaignLayout, sha256_file, write_atomic};
use crate::state::{CampaignState, ProfileStatus, unix_now};
use serde::Serialize;
use std::path::{Path, PathBuf};

/// Files whose content changes after archival, or that are the archive index itself.
const EXCLUDED: &[&str] = &["campaign.json", "SHA256SUMS.txt", "archival-manifest.json"];

#[derive(Debug, Serialize)]
struct RecoveryArtifact {
    profile: String,
    path: String,
    bytes: u64,
    sha256: String,
    /// `true` when the SHA-256 was recomputed now and matched the engine's published value.
    reverified: bool,
}

pub fn write_recovery_bundle(state: &CampaignState) -> Result<String, String> {
    let layout = CampaignLayout::new(&state.directory);
    let rec = layout.recovery();
    std::fs::create_dir_all(&rec).map_err(|e| e.to_string())?;
    let mut artifacts = Vec::new();
    for p in &state.profiles {
        if !matches!(
            p.status,
            ProfileStatus::Published | ProfileStatus::Evaluated
        ) {
            continue;
        }
        let (Some(rel), Some(sha)) = (&p.artifact, &p.artifact_sha256) else {
            continue;
        };
        let abs = layout.root.join(rel);
        let meta = std::fs::metadata(&abs).map_err(|e| format!("{}: {e}", abs.display()))?;
        if let Some(b) = p.artifact_bytes
            && b != meta.len()
        {
            return Err(format!(
                "{}: size on disk {} differs from published size {b}",
                rel,
                meta.len()
            ));
        }
        let reverified = if state.config.hash_artifacts {
            let now = sha256_file(&abs).map_err(|e| format!("{}: {e}", abs.display()))?;
            if !now.eq_ignore_ascii_case(sha) {
                return Err(format!(
                    "{rel}: SHA-256 mismatch against the published value (artifact changed or \
                     storage is corrupt): expected {sha}, found {now}"
                ));
            }
            true
        } else {
            false
        };
        artifacts.push(RecoveryArtifact {
            profile: p.label.clone(),
            path: rel.clone(),
            bytes: meta.len(),
            sha256: sha.clone(),
            reverified,
        });
    }
    for (src, name) in [
        (&state.config.config_json, "config.json"),
        (&state.config.tokenizer_json, "tokenizer.json"),
    ] {
        let bytes = std::fs::read(src).map_err(|e| format!("{}: {e}", src.display()))?;
        write_atomic(&rec.join(name), &bytes).map_err(|e| e.to_string())?;
    }
    let manifest = serde_json::json!({
        "format": "qml-recovery-manifest-v1",
        "campaign_id": state.campaign_id,
        "qml_version": state.qml_version,
        "created_unix": unix_now(),
        "source_model_id": state.config.source_model_id,
        "source_revision": state.config.source_revision,
        "artifacts": artifacts,
        "runtime_files": ["recovery/config.json", "recovery/tokenizer.json"],
    });
    write_atomic(
        &rec.join("recovery-manifest.json"),
        &serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    let readme = format!(
        "# Recovery bundle — {id}\n\n\
         Everything needed to run or re-verify the artifacts of this campaign without the\n\
         original source checkpoint:\n\n\
         - `recovery-manifest.json` — artifact paths, sizes and SHA-256 recorded at verified\n\
           publication.\n\
         - `config.json`, `tokenizer.json` — runtime files for `qml run` / `qml benchmark`.\n\n\
         Verify an artifact:\n\n\
         ```\nqml inspect ../profiles/<profile>.qmf\n```\n\n\
         and compare its SHA-256 with `../SHA256SUMS.txt`. Re-run the campaign with Resume in\n\
         Q-Forge to rebuild any missing profile; verified reference/calibration caches in\n\
         `../profiles/` are reused.\n",
        id = state.campaign_id
    );
    write_atomic(&rec.join("RECOVERY.md"), readme.as_bytes()).map_err(|e| e.to_string())?;
    let reverified = artifacts.iter().filter(|a| a.reverified).count();
    Ok(format!(
        "{} artifact(s) indexed{}",
        artifacts.len(),
        if state.config.hash_artifacts {
            format!(", {reverified} re-verified by SHA-256")
        } else {
            ", SHA-256 re-verification not requested".into()
        }
    ))
}

fn walk(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else {
            continue;
        };
        for e in rd.filter_map(Result::ok) {
            let name = e.file_name().to_string_lossy().into_owned();
            if name.starts_with('.') {
                continue; // scratch, staging and atomic-write temporaries
            }
            let Ok(ft) = e.file_type() else { continue };
            if ft.is_dir() {
                stack.push(e.path());
            } else if ft.is_file() {
                out.push(e.path());
            }
        }
    }
    out.sort();
    out
}

#[derive(Debug, Serialize)]
struct ArchivedFile {
    path: String,
    bytes: u64,
    sha256: Option<String>,
    /// How the hash was obtained: `computed`, `published` (engine value at verified
    /// publication) or `not computed`.
    hash_source: &'static str,
}

pub fn write_archive(state: &CampaignState, cancel: &dyn Fn() -> bool) -> Result<String, String> {
    let layout = CampaignLayout::new(&state.directory);
    let root = &layout.root;
    let mut files = Vec::new();
    let mut sums = String::new();
    let mut unhashed = 0usize;
    for abs in walk(root) {
        if cancel() {
            return Err("cancelled".into());
        }
        let rel = abs
            .strip_prefix(root)
            .map_err(|e| e.to_string())?
            .to_string_lossy()
            .replace('\\', "/");
        if EXCLUDED.contains(&rel.as_str()) {
            continue;
        }
        let bytes = std::fs::metadata(&abs).map_err(|e| e.to_string())?.len();
        let published = state
            .profiles
            .iter()
            .find(|p| p.artifact.as_deref() == Some(rel.as_str()))
            .and_then(|p| p.artifact_sha256.clone());
        let large_cache = rel.starts_with("profiles/") || rel.starts_with("checkpoints/");
        let (sha, how) = if state.config.hash_artifacts || !large_cache {
            (
                Some(sha256_file(&abs).map_err(|e| format!("{rel}: {e}"))?),
                "computed",
            )
        } else if let Some(p) = published {
            (Some(p), "published")
        } else {
            unhashed += 1;
            (None, "not computed")
        };
        if let Some(h) = &sha {
            sums.push_str(&format!("{h}  {rel}\n"));
        }
        files.push(ArchivedFile {
            path: rel,
            bytes,
            sha256: sha,
            hash_source: how,
        });
    }
    write_atomic(&layout.sha256sums(), sums.as_bytes()).map_err(|e| e.to_string())?;
    let total: u64 = files.iter().map(|f| f.bytes).sum();
    let manifest = serde_json::json!({
        "format": "qml-research-archive-v1",
        "campaign_id": state.campaign_id,
        "name": state.config.name,
        "qml_version": state.qml_version,
        "created_unix": unix_now(),
        "source_model_id": state.config.source_model_id,
        "source_revision": state.config.source_revision,
        "attribution": "ShamelesAbyss",
        "files": files,
        "total_bytes": total,
        "excluded": EXCLUDED,
        "publication": "local archive only — publishing to Hugging Face is a separate, \
                        explicitly authorized operator action",
    });
    write_atomic(
        &layout.archival_manifest(),
        &serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    Ok(format!(
        "{} file(s), {:.2} GiB indexed{}",
        files.len(),
        total as f64 / 1_073_741_824.0,
        if unhashed > 0 {
            format!("; {unhashed} large cache file(s) not hashed (artifact hashing off)")
        } else {
            String::new()
        }
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::test_config;

    #[test]
    fn recovery_detects_tampering_and_archive_indexes_everything() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = test_config(tmp.path());
        std::fs::write(&cfg.config_json, b"{}").unwrap();
        std::fs::write(&cfg.tokenizer_json, b"{}").unwrap();
        let dir = tmp.path().join("c");
        let layout = CampaignLayout::new(&dir);
        layout.create().unwrap();
        let mut s = CampaignState::new(cfg, "c".into(), dir.clone());
        let art = layout.artifact(&s.profiles[0].label);
        std::fs::write(&art, b"qmf-bytes").unwrap();
        std::fs::write(layout.profiles().join(".qml-scratch-x"), b"tmp").unwrap();
        let p = &mut s.profiles[0];
        p.status = ProfileStatus::Evaluated;
        p.artifact = Some(format!(
            "profiles/{}",
            art.file_name().unwrap().to_string_lossy()
        ));
        p.artifact_bytes = Some(9);
        p.artifact_sha256 = Some(qml_core::sha256_hex(b"qmf-bytes"));
        assert!(write_recovery_bundle(&s).unwrap().contains("1 re-verified"));
        std::fs::write(&art, b"qmf-bytez").unwrap();
        assert!(write_recovery_bundle(&s).unwrap_err().contains("mismatch"));
        std::fs::write(&art, b"qmf-bytes").unwrap();
        s.save().unwrap();
        write_archive(&s, &|| false).unwrap();
        let sums = std::fs::read_to_string(layout.sha256sums()).unwrap();
        assert!(sums.contains("recovery/recovery-manifest.json"));
        assert!(sums.contains(&qml_core::sha256_hex(b"qmf-bytes")));
        assert!(!sums.contains(".qml-scratch"));
        assert!(!sums.contains("campaign.json"));
        let m: serde_json::Value =
            serde_json::from_slice(&std::fs::read(layout.archival_manifest()).unwrap()).unwrap();
        assert_eq!(m["attribution"], "ShamelesAbyss");
        assert!(write_archive(&s, &|| true).is_err());
    }
}
