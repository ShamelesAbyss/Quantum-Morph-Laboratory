//! Offline integrity validation for the Hugging Face archival manifests in
//! `experiments/*archival-manifest*.json`.
//!
//! These manifests record the published QMF artifacts (repository id, pinned
//! commit, file name, exact byte size and LFS SHA-256). The checks here are
//! purely structural and run without network access: they catch truncated or
//! malformed digests, duplicate entries, missing sizes/revisions/licenses and
//! inconsistent recorded totals before they reach documentation or releases.
//! They do not (and cannot, offline) prove that a digest matches the remote
//! object; that is verified by the periodic live audit in `docs/archival/`.

use serde_json::{Map, Value, json};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

const MAX_MANIFEST_BYTES: u64 = 1024 * 1024;

fn experiments_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../experiments")
}

fn manifest_paths() -> Vec<PathBuf> {
    let dir = experiments_dir();
    let mut paths: Vec<PathBuf> = fs::read_dir(&dir)
        .unwrap_or_else(|error| panic!("read {}: {error}", dir.display()))
        .map(|entry| entry.expect("directory entry").path())
        .filter(|path| {
            path.is_file()
                && path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| {
                        name.contains("archival-manifest") && name.ends_with(".json")
                    })
        })
        .collect();
    paths.sort();
    paths
}

fn is_lower_hex(value: &str, len: usize) -> bool {
    value.len() == len
        && value
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn non_empty_str<'a>(object: &'a Map<String, Value>, key: &str) -> Option<&'a str> {
    object
        .get(key)
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
}

fn positive_size(object: &Map<String, Value>) -> Option<u64> {
    object
        .get("size_bytes")
        .and_then(Value::as_u64)
        .filter(|size| *size > 0)
}

fn valid_file_name(name: &str) -> bool {
    !name.contains('/') && !name.contains('\\') && !name.contains(':') && !name.starts_with('.')
}

/// Running totals across manifests, used for cross-file duplicate detection.
#[derive(Default)]
struct Inventory {
    entries: BTreeSet<(String, String)>,
    qmf_count: u64,
    qmf_bytes: u64,
}

/// Validates one parsed manifest, returning every problem found (empty = valid).
fn validate_manifest(label: &str, manifest: &Value, inventory: &mut Inventory) -> Vec<String> {
    let mut errors = Vec::new();
    let mut err = |message: String| errors.push(format!("{label}: {message}"));

    let Some(root) = manifest.as_object() else {
        err("top level is not a JSON object".into());
        return errors;
    };
    let hf_user = non_empty_str(root, "huggingface_user");
    if hf_user.is_none() {
        err("missing `huggingface_user`".into());
    }

    let repos = match root.get("repositories").and_then(Value::as_array) {
        Some(repos) if !repos.is_empty() => repos,
        _ => {
            err("missing or empty `repositories` array".into());
            return errors;
        }
    };

    let mut repo_ids = BTreeSet::new();
    let mut manifest_count: u64 = 0;
    let mut manifest_bytes: u64 = 0;

    for (index, repo) in repos.iter().enumerate() {
        let Some(repo) = repo.as_object() else {
            err(format!("repositories[{index}] is not an object"));
            continue;
        };
        let Some(repo_id) = non_empty_str(repo, "repo_id") else {
            err(format!("repositories[{index}] missing `repo_id`"));
            continue;
        };
        let ctx = repo_id.to_owned();
        if repo_id.split('/').count() != 2 || repo_id.split('/').any(str::is_empty) {
            err(format!("{ctx}: repo_id is not `owner/name`"));
        }
        if let Some(user) = hf_user
            && !repo_id.starts_with(&format!("{user}/"))
        {
            err(format!("{ctx}: repo_id not owned by `{user}`"));
        }
        if !repo_ids.insert(repo_id.to_owned()) {
            err(format!("{ctx}: duplicate repository entry"));
        }
        if let Some(url) = repo.get("url") {
            let expected = format!("https://huggingface.co/{repo_id}");
            if url.as_str() != Some(expected.as_str()) {
                err(format!("{ctx}: url {url} != {expected}"));
            }
        }
        match non_empty_str(repo, "pinned_commit") {
            None => err(format!("{ctx}: missing `pinned_commit` revision")),
            Some(sha) if !is_lower_hex(sha, 40) => err(format!(
                "{ctx}: pinned_commit `{sha}` is not 40 lowercase hex"
            )),
            Some(_) => {}
        }
        if let Some(base_revision) = repo.get("base_revision") {
            match base_revision.as_str() {
                Some(sha) if is_lower_hex(sha, 40) => {}
                _ => err(format!(
                    "{ctx}: base_revision {base_revision} is not 40 lowercase hex"
                )),
            }
        }
        if non_empty_str(repo, "license").is_none() {
            err(format!("{ctx}: missing `license`"));
        }

        let artifacts = match repo.get("qmf_artifacts").and_then(Value::as_array) {
            Some(artifacts) if !artifacts.is_empty() => artifacts,
            _ => {
                err(format!("{ctx}: missing or empty `qmf_artifacts`"));
                continue;
            }
        };
        let mut repo_files = BTreeSet::new();
        let mut repo_count: u64 = 0;
        let mut repo_bytes: u64 = 0;
        for (artifact_index, artifact) in artifacts.iter().enumerate() {
            let Some(artifact) = artifact.as_object() else {
                err(format!(
                    "{ctx}: qmf_artifacts[{artifact_index}] is not an object"
                ));
                continue;
            };
            let Some(file) = non_empty_str(artifact, "filename") else {
                err(format!(
                    "{ctx}: qmf_artifacts[{artifact_index}] missing `filename`"
                ));
                continue;
            };
            if !file.ends_with(".qmf") || !valid_file_name(file) {
                err(format!(
                    "{ctx}/{file}: filename must be a bare `*.qmf` name"
                ));
            }
            if !repo_files.insert(file.to_owned())
                || !inventory
                    .entries
                    .insert((repo_id.to_owned(), file.to_owned()))
            {
                err(format!("{ctx}/{file}: duplicate (repo, file) entry"));
            }
            match positive_size(artifact) {
                Some(size) => {
                    repo_count += 1;
                    repo_bytes = repo_bytes.checked_add(size).expect("byte total overflow");
                }
                None => err(format!("{ctx}/{file}: missing or zero `size_bytes`")),
            }
            match artifact.get("sha256").and_then(Value::as_str) {
                Some(digest) if is_lower_hex(digest, 64) => {}
                Some(digest) => err(format!(
                    "{ctx}/{file}: sha256 `{digest}` ({} chars) is not 64 lowercase hex",
                    digest.len()
                )),
                None => err(format!("{ctx}/{file}: missing `sha256`")),
            }
        }

        if let Some(withheld) = repo.get("withheld_below_quality_gate") {
            match withheld.as_array() {
                Some(names) => {
                    for name in names {
                        match name.as_str() {
                            Some(name) if repo_files.contains(name) => err(format!(
                                "{ctx}/{name}: listed as both published and withheld"
                            )),
                            Some(name) if valid_file_name(name) => {}
                            _ => err(format!("{ctx}: invalid withheld entry {name}")),
                        }
                    }
                }
                None => err(format!(
                    "{ctx}: `withheld_below_quality_gate` is not an array"
                )),
            }
        }

        if let Some(sidecars) = repo.get("sidecars") {
            let mut seen = BTreeSet::new();
            for sidecar in sidecars.as_array().into_iter().flatten() {
                let Some(sidecar) = sidecar.as_object() else {
                    err(format!("{ctx}: sidecar is not an object"));
                    continue;
                };
                let Some(file) = non_empty_str(sidecar, "filename") else {
                    err(format!("{ctx}: sidecar missing `filename`"));
                    continue;
                };
                if !valid_file_name(file) || file.ends_with(".qmf") {
                    err(format!("{ctx}/{file}: invalid sidecar filename"));
                }
                if !seen.insert(file.to_owned()) {
                    err(format!("{ctx}/{file}: duplicate sidecar entry"));
                }
                if positive_size(sidecar).is_none() {
                    err(format!(
                        "{ctx}/{file}: sidecar missing or zero `size_bytes`"
                    ));
                }
            }
            if !sidecars.is_array() {
                err(format!("{ctx}: `sidecars` is not an array"));
            }
        }

        if let Some(totals) = repo.get("totals") {
            check_totals(
                &format!("{ctx} totals"),
                totals,
                repo_count,
                repo_bytes,
                &mut err,
            );
        }
        manifest_count += repo_count;
        manifest_bytes = manifest_bytes
            .checked_add(repo_bytes)
            .expect("byte total overflow");
    }

    if let Some(collection) = root.get("collection").and_then(Value::as_object)
        && let Some(items) = collection.get("items")
    {
        let mut seen = BTreeSet::new();
        for item in items.as_array().into_iter().flatten() {
            match item.as_str() {
                Some(id) if !seen.insert(id) => err(format!("collection item {id} duplicated")),
                Some(id) if repo_ids.contains(id) => {}
                _ => err(format!(
                    "collection item {item} is not a manifest repository"
                )),
            }
        }
    }

    if let Some(totals) = root.get("totals") {
        check_totals(
            "manifest totals",
            totals,
            manifest_count,
            manifest_bytes,
            &mut err,
        );
    }

    inventory.qmf_count += manifest_count;
    inventory.qmf_bytes = inventory
        .qmf_bytes
        .checked_add(manifest_bytes)
        .expect("byte total overflow");
    errors
}

/// Recorded totals must use only known keys and match the computed values.
fn check_totals(ctx: &str, totals: &Value, count: u64, bytes: u64, err: &mut impl FnMut(String)) {
    let Some(totals) = totals.as_object() else {
        err(format!("{ctx}: not an object"));
        return;
    };
    for (key, value) in totals {
        let expected = match key.as_str() {
            "qmf_count" => count,
            "qmf_bytes" => bytes,
            _ => {
                err(format!("{ctx}: unknown key `{key}`"));
                continue;
            }
        };
        if value.as_u64() != Some(expected) {
            err(format!(
                "{ctx}: `{key}` records {value}, computed {expected}"
            ));
        }
    }
}

fn load(path: &Path) -> Value {
    let size = fs::metadata(path).expect("manifest metadata").len();
    assert!(
        size <= MAX_MANIFEST_BYTES,
        "{} is {size} bytes",
        path.display()
    );
    let text = fs::read_to_string(path).expect("read manifest");
    serde_json::from_str(&text).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

#[test]
fn committed_archival_manifests_are_well_formed() {
    let paths = manifest_paths();
    assert!(
        !paths.is_empty(),
        "no experiments/*archival-manifest*.json found"
    );
    let mut inventory = Inventory::default();
    let mut errors = Vec::new();
    for path in &paths {
        let label = path.file_name().unwrap().to_string_lossy().into_owned();
        errors.extend(validate_manifest(&label, &load(path), &mut inventory));
    }
    assert!(
        errors.is_empty(),
        "archival manifest validation failed:\n  {}",
        errors.join("\n  ")
    );
    assert!(inventory.qmf_count > 0 && inventory.qmf_bytes > 0);
    println!(
        "validated {} manifests: {} QMF artifacts, {} bytes",
        paths.len(),
        inventory.qmf_count,
        inventory.qmf_bytes
    );
}

fn synthetic(sha256: &str) -> Value {
    json!({
        "huggingface_user": "Example",
        "collection": { "items": ["Example/Model-QMF"] },
        "repositories": [{
            "repo_id": "Example/Model-QMF",
            "url": "https://huggingface.co/Example/Model-QMF",
            "pinned_commit": "8c484e2181fdf6672d35e6fb9eac29034db03e6d",
            "base_revision": "9921cd4d82c0e3986887aa4b376f9446729ef8a3",
            "license": "Apache-2.0",
            "qmf_artifacts": [{
                "filename": "qmr-300.qmf",
                "size_bytes": 132_914_351_u64,
                "sha256": sha256
            }],
            "totals": { "qmf_count": 1, "qmf_bytes": 132_914_351_u64 }
        }],
        "totals": { "qmf_count": 1, "qmf_bytes": 132_914_351_u64 }
    })
}

fn errors_for(manifest: &Value) -> Vec<String> {
    validate_manifest("synthetic", manifest, &mut Inventory::default())
}

const GOOD_SHA: &str = "261b3e6b35a6638da34b54a1429054a44c04994c43b5ea40c7041e9b21a65c19";

#[test]
fn synthetic_valid_manifest_passes() {
    assert_eq!(errors_for(&synthetic(GOOD_SHA)), Vec::<String>::new());
}

#[test]
fn rejects_truncated_56_hex_digest_regression() {
    // The exact malformed value previously committed for LFM2.5-350M-QMF/qmr-300.qmf.
    let errors = errors_for(&synthetic(
        "261b3e6b35a6638da34b54a44c04994c43b5ea40c7041e9b21a65c19",
    ));
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(errors[0].contains("(56 chars) is not 64 lowercase hex"));
}

#[test]
fn rejects_uppercase_and_non_hex_digests() {
    assert_eq!(errors_for(&synthetic(&GOOD_SHA.to_uppercase())).len(), 1);
    assert_eq!(errors_for(&synthetic(&GOOD_SHA.replace('a', "g"))).len(), 1);
}

#[test]
fn rejects_duplicate_entries_within_and_across_manifests() {
    let mut manifest = synthetic(GOOD_SHA);
    let artifact = manifest["repositories"][0]["qmf_artifacts"][0].clone();
    manifest["repositories"][0]["qmf_artifacts"]
        .as_array_mut()
        .unwrap()
        .push(artifact);
    assert!(
        errors_for(&manifest)
            .iter()
            .any(|e| e.contains("duplicate (repo, file)"))
    );

    let mut inventory = Inventory::default();
    assert!(validate_manifest("a", &synthetic(GOOD_SHA), &mut inventory).is_empty());
    let errors = validate_manifest("b", &synthetic(GOOD_SHA), &mut inventory);
    assert!(
        errors.iter().any(|e| e.contains("duplicate (repo, file)")),
        "{errors:?}"
    );
}

#[test]
fn rejects_missing_or_zero_sizes() {
    let mut manifest = synthetic(GOOD_SHA);
    manifest["repositories"][0]["qmf_artifacts"][0]["size_bytes"] = json!(0);
    manifest["repositories"][0]
        .as_object_mut()
        .unwrap()
        .remove("totals");
    manifest.as_object_mut().unwrap().remove("totals");
    assert!(
        errors_for(&manifest)
            .iter()
            .any(|e| e.contains("zero `size_bytes`"))
    );
    manifest["repositories"][0]["qmf_artifacts"][0]
        .as_object_mut()
        .unwrap()
        .remove("size_bytes");
    assert!(
        errors_for(&manifest)
            .iter()
            .any(|e| e.contains("zero `size_bytes`"))
    );
}

#[test]
fn rejects_missing_repo_id_revision_and_license() {
    for key in ["repo_id", "pinned_commit", "license"] {
        let mut manifest = synthetic(GOOD_SHA);
        manifest["repositories"][0]
            .as_object_mut()
            .unwrap()
            .remove(key);
        assert!(!errors_for(&manifest).is_empty(), "missing {key} accepted");
    }
}

#[test]
fn rejects_non_40_hex_revisions() {
    for (key, value) in [
        ("pinned_commit", "main"),
        ("pinned_commit", "8c484e2181fdf6672d35e6fb9eac29034db03e6"),
        ("base_revision", "9921CD4D82C0E3986887AA4B376F9446729EF8A3"),
    ] {
        let mut manifest = synthetic(GOOD_SHA);
        manifest["repositories"][0][key] = json!(value);
        assert_eq!(errors_for(&manifest).len(), 1, "{key}={value} accepted");
    }
}

#[test]
fn rejects_inconsistent_totals() {
    let mut manifest = synthetic(GOOD_SHA);
    manifest["totals"]["qmf_bytes"] = json!(132_914_350_u64);
    assert!(
        errors_for(&manifest)
            .iter()
            .any(|e| e.contains("`qmf_bytes`"))
    );
    let mut manifest = synthetic(GOOD_SHA);
    manifest["repositories"][0]["totals"]["qmf_count"] = json!(2);
    assert!(
        errors_for(&manifest)
            .iter()
            .any(|e| e.contains("`qmf_count`"))
    );
}

#[test]
fn rejects_path_like_filenames_and_withheld_overlap() {
    let mut manifest = synthetic(GOOD_SHA);
    manifest["repositories"][0]["qmf_artifacts"][0]["filename"] = json!("D:\\models\\qmr-300.qmf");
    assert!(
        errors_for(&manifest)
            .iter()
            .any(|e| e.contains("bare `*.qmf`"))
    );
    let mut manifest = synthetic(GOOD_SHA);
    manifest["repositories"][0]["withheld_below_quality_gate"] = json!(["qmr-300.qmf"]);
    assert!(
        errors_for(&manifest)
            .iter()
            .any(|e| e.contains("published and withheld"))
    );
}
