//! Offline byte-integrity checks for published GENESIS SCRIBE evidence.
use qml_core::sha256_hex;
use serde_json::{Value, json};
use std::{fs, path::Component, path::Path};

fn portable_raw_path(value: &str) -> bool {
    !value.is_empty()
        && !value.contains(['\\', ':'])
        && Path::new(value)
            .components()
            .all(|part| matches!(part, Component::Normal(_)))
}

fn validate_response(bytes: &[u8], case: &Value) -> bool {
    case["response"].as_str().map(str::as_bytes) == Some(bytes)
        && case["scribe_checks"]["response_bytes"].as_u64() == Some(bytes.len() as u64)
        && case["scribe_checks"]["response_sha256"].as_str() == Some(sha256_hex(bytes).as_str())
}

fn check_directory(dir: &Path, depth: usize, checked: &mut usize) {
    assert!(depth <= 8, "evidence directory nesting exceeds audit limit");
    for entry in fs::read_dir(dir).expect("read evidence directory") {
        let entry = entry.expect("evidence entry");
        let kind = entry.file_type().expect("evidence file type");
        assert!(!kind.is_symlink(), "evidence must not contain symlinks");
        if kind.is_dir() {
            check_directory(&entry.path(), depth + 1, checked);
        } else if entry.path().extension().is_some_and(|ext| ext == "json") {
            let path = entry.path();
            assert!(entry.metadata().unwrap().len() <= 4 * 1024 * 1024);
            let report: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
            if report["suite"] != "scribe-suite-v1" || !report["scribe_protocol"].is_object() {
                continue;
            }
            assert_eq!(
                report["scribe_protocol"]["spec_sha256"],
                sha256_hex(include_bytes!("../../../experiments/scribe-suite-v1.json"))
            );
            let cases = report["cases"].as_array().expect("native cases");
            assert_eq!(cases.len(), 16);
            let mut checks = 0;
            for case in cases {
                let raw = case["scribe_checks"]["raw_file"]
                    .as_str()
                    .expect("portable raw reference");
                assert!(portable_raw_path(raw), "unsafe raw reference in {path:?}");
                let raw = path.parent().unwrap().join(raw);
                let metadata = fs::symlink_metadata(&raw).expect("raw file exists");
                assert!(metadata.is_file() && !metadata.file_type().is_symlink());
                assert!(metadata.len() <= 4 * 1024 * 1024);
                assert!(
                    validate_response(&fs::read(&raw).unwrap(), case),
                    "raw response bytes, length or SHA-256 differ: {raw:?}"
                );
                checks += case["scribe_checks"]["checks"].as_array().unwrap().len();
            }
            assert_eq!(checks, 63);
            *checked += 1;
        }
    }
}

#[test]
fn published_scribe_outputs_match_native_response_bytes_and_hashes() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../experiments/genesis/coder15");
    let mut checked = 0;
    check_directory(&root, 0, &mut checked);
    assert!(checked > 0, "no complete native SCRIBE evidence checked");
}

#[test]
fn line_ending_conversion_or_changed_response_is_detected() {
    let bytes = b"\\[x=2\\]\n";
    let case = json!({
        "response": std::str::from_utf8(bytes).unwrap(),
        "scribe_checks": {"response_bytes":bytes.len(), "response_sha256":sha256_hex(bytes)}
    });
    assert!(validate_response(bytes, &case));
    assert!(!validate_response(b"\\[x=2\\]\r\n", &case));
    assert!(!validate_response(b"\\[x=3\\]\n", &case));
}

#[test]
fn raw_references_cannot_escape_or_depend_on_windows_paths() {
    assert!(portable_raw_path("scribe-raw-run1/SCRIBE-01.tex"));
    for path in ["", "../raw.tex", "/raw.tex", "C:/raw.tex", "dir\\raw.tex"] {
        assert!(!portable_raw_path(path), "accepted {path:?}");
    }
}

#[test]
fn exported_calibration_fixtures_match_native_corpus_provenance() {
    let root =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../experiments/genesis/coder15/calibration");
    let mut checked = 0;
    for entry in fs::read_dir(&root).unwrap() {
        let entry = entry.unwrap();
        if !entry
            .file_name()
            .to_string_lossy()
            .ends_with("-provenance.json")
        {
            continue;
        }
        assert!(entry.metadata().unwrap().len() <= 32768);
        let record: Value = serde_json::from_slice(&fs::read(entry.path()).unwrap()).unwrap();
        let corpus = record["corpus"].as_str().unwrap();
        assert!(matches!(corpus, "general" | "latex"));
        let path = root.join(format!("{corpus}.json"));
        assert!(fs::metadata(&path).unwrap().len() <= 32768);
        let bytes = fs::read(path).unwrap();
        assert_eq!(record["normalized_text_sha256"], sha256_hex(&bytes));
        let documents: Vec<String> = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(record["documents"].as_u64(), Some(documents.len() as u64));
        checked += 1;
    }
    assert!(checked > 0, "no native calibration provenance checked");
}

#[test]
fn smol135_limited_publication_preserves_five_native_scribe_comparisons() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../experiments/genesis-wave2/smol135-limited");
    let mut checked = 0;
    check_directory(&root, 0, &mut checked);
    assert_eq!(
        checked, 5,
        "all five preserved SCRIBE comparisons are required"
    );
    let manifest: Value =
        serde_json::from_slice(&fs::read(root.join("recovery-manifest.json")).unwrap()).unwrap();
    let artifacts = manifest["artifacts"].as_array().unwrap();
    assert_eq!(artifacts.len(), 1);
    assert_eq!(artifacts[0]["filename"], "qmr-300-general.qmf");
    assert_eq!(artifacts[0]["size_bytes"], 50_442_044_u64);
    assert_eq!(
        artifacts[0]["sha256"],
        "477208e5528975885ba28149087e7e1171a6b61acd3ad1f6ee28a96709f05686"
    );
    assert_eq!(artifacts[0]["whole_file_crc32"], "verified");
    let results: Value =
        serde_json::from_slice(&fs::read(root.join("FINAL_RESULTS.json")).unwrap()).unwrap();
    let rows = results["representations"].as_array().unwrap();
    assert_eq!(rows.len(), 5);
    let published: Vec<_> = rows.iter().filter(|row| row["published"] == true).collect();
    assert_eq!(published.len(), 1);
    assert_eq!(published[0]["id"], "qmr300-general");
    for (suite, count, field) in [
        ("titan-suite-v1", 12, "titan"),
        ("chimera-suite-v1", 12, "chimera"),
        ("scribe-suite-v1", 16, "scribe"),
    ] {
        let report: Value = serde_json::from_slice(
            &fs::read(root.join(format!("benchmarks/qmr300-general/{suite}.json"))).unwrap(),
        )
        .unwrap();
        assert_eq!(report["cases"].as_array().unwrap().len(), count);
        assert_eq!(report["summary"]["passed_cases"], published[0][field]);
        assert_eq!(report["artifact"]["qmf_bytes"], artifacts[0]["size_bytes"]);
    }
}
