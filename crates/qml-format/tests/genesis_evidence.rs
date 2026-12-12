//! Offline byte-integrity checks for published GENESIS SCRIBE evidence.
use qml_core::sha256_hex;
use serde_json::{Value, json};
use std::{fs, path::Component, path::Path};

#[test]
fn smollm2_family_reuses_historical_rows_and_matches_frozen_prompts() {
    let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../experiments/genesis-wave2");
    let load = |p: &Path| -> Value { serde_json::from_slice(&fs::read(p).unwrap()).unwrap() };
    let family = load(&base.join("smol1700/matched-smollm2-family.json"));
    let previous = load(&base.join("smol360/matched-135m-360m.json"));
    assert_eq!(family.as_array().unwrap().len(), 9);
    assert_eq!(
        &family.as_array().unwrap()[..6],
        previous.as_array().unwrap()
    );
    for suite in ["titan-suite-v1", "chimera-suite-v1", "scribe-suite-v1"] {
        let mut first = None;
        for scale in ["smol135-limited", "smol360", "smol1700"] {
            let report = load(
                &base
                    .join(scale)
                    .join(format!("benchmarks/original/{suite}.json")),
            );
            let inputs: Vec<_> = report["cases"]
                .as_array()
                .unwrap()
                .iter()
                .map(|c| {
                    (
                        c["id"].clone(),
                        c["prompt"].clone(),
                        c["prompt_tokens"].clone(),
                    )
                })
                .collect();
            if let Some(expected) = &first {
                assert_eq!(expected, &inputs);
            } else {
                first = Some(inputs);
            }
            assert_eq!(report["max_tokens"], 1024);
            assert_eq!(report["temperature"].as_f64(), Some(0.0));
            assert_eq!(report["runtime"]["context_limit"], 2048);
            assert_eq!(report["runtime"]["kv_cache_mode"], "int8");
        }
    }
}

#[test]
fn smol1700_adaptive_skip_binds_native_and_portable_evidence_and_preserves_failed_load() {
    let root =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../experiments/genesis-wave2/smol1700");
    let load = |p: &Path| -> Value { serde_json::from_slice(&fs::read(p).unwrap()).unwrap() };
    let checkpoint = root.join("benchmarks/adaptive-specialization");
    let qualification = load(&checkpoint.join("qualification.json"));
    let plan = load(&checkpoint.join("next-stage-plan.json"));
    assert_eq!(qualification["qualifies"], false);
    assert_eq!(qualification["initial_evaluation_complete"], true);
    assert_eq!(qualification["qualifiers"].as_array().unwrap().len(), 0);
    assert_eq!(plan["action"], "skip-specialization");
    assert_eq!(plan["maximum_identical_artifact_compressions"], 0);
    assert_eq!(
        qualification["policy_sha256"],
        sha256_hex(include_bytes!(
            "../../../experiments/genesis/policies/adaptive-specialization-v1.json"
        ))
    );
    assert_eq!(plan["policy_sha256"], qualification["policy_sha256"]);
    let exports = load(&root.join("benchmarks/export-provenance.json"));
    let manifest = load(&root.join("recovery-manifest.json"));
    assert_eq!(qualification["model_id"], manifest["base_model"]);
    assert_eq!(qualification["source_revision"], manifest["base_revision"]);
    let outcomes = qualification["all_initial_outcomes"].as_array().unwrap();
    assert_eq!(outcomes.len(), 9);
    for outcome in outcomes {
        assert_eq!(outcome["qualified"], false);
        assert!(outcome["passed"].as_u64().unwrap() < outcome["threshold"].as_u64().unwrap());
        let profile = match outcome["representation"].as_str().unwrap() {
            "original-bf16" => "original",
            "qmr-300-general" => "qmr300-general",
            "int3-general" => "int3-general",
            _ => panic!("unexpected authorized representation"),
        };
        let export = exports
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["profile"] == profile && e["suite"] == outcome["suite"])
            .unwrap();
        let artifact = manifest["representations"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["id"] == profile)
            .unwrap();
        assert_eq!(outcome["artifact_sha256"], artifact["sha256"]);
        assert_eq!(
            export["transformation"]["original_sha256"],
            outcome["native_report_sha256"]
        );
        let report_path = root
            .join("benchmarks")
            .join(profile)
            .join(format!("{}.json", outcome["suite"].as_str().unwrap()));
        assert_eq!(
            export["transformation"]["publication_sha256"],
            sha256_hex(&fs::read(report_path).unwrap())
        );
    }
    let failed = root.join("benchmarks/load-anomaly/original-bf16-M11-attempt-0001");
    assert!(fs::read(failed.join("native.json")).unwrap().is_empty());
    assert!(
        fs::read_to_string(failed.join("native-stderr.txt"))
            .unwrap()
            .contains("CRC-32 checksum mismatch")
    );
    let recovered = load(&root.join("benchmarks/micro/original-bf16/M11/completed.json"));
    assert!(
        recovered["native_json_file"]
            .as_str()
            .unwrap()
            .starts_with("attempt-0002/")
    );
    assert_eq!(recovered["native_exit_code"], 0);
}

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

#[test]
fn smol360_published_archive_binds_three_artifacts_and_nine_frozen_suites() {
    let root =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../experiments/genesis-wave2/smol360");
    let load = |p: &Path| -> Value { serde_json::from_slice(&fs::read(p).unwrap()).unwrap() };
    let manifest = load(&root.join("recovery-manifest.json"));
    let proof = load(&root.join("public-verification.json"));
    let results = load(&root.join("FINAL_RESULTS.json"));
    assert_eq!(manifest["evidence_counts"]["representations"], 3);
    assert_eq!(manifest["evidence_counts"]["native_cases"], 120);
    let artifacts = manifest["artifacts"].as_array().unwrap();
    let readbacks = proof["artifact_full_readbacks"].as_array().unwrap();
    assert_eq!(artifacts.len(), 3);
    assert_eq!(readbacks.len(), 3);
    let mut checked = 0;
    check_directory(&root, 0, &mut checked);
    assert_eq!(checked, 3);
    for artifact in artifacts {
        let remote = readbacks
            .iter()
            .find(|r| r["path"] == artifact["filename"])
            .unwrap();
        assert_eq!(remote["sha256"], artifact["sha256"]);
        assert_eq!(remote["size_bytes"], artifact["size_bytes"]);
        assert_eq!(remote["full_anonymous_readback"], true);
        assert_eq!(artifact["whole_file_crc32"], "verified");
    }
    let mut prompts = std::collections::BTreeMap::new();
    for row in results["representations"].as_array().unwrap() {
        assert_eq!(row["published"], true);
        for (suite, count, score_field) in [
            ("titan-suite-v1", 12, "titan"),
            ("chimera-suite-v1", 12, "chimera"),
            ("scribe-suite-v1", 16, "scribe"),
        ] {
            let report = load(&root.join(format!(
                "benchmarks/{}/{suite}.json",
                row["id"].as_str().unwrap()
            )));
            assert_eq!(report["cases"].as_array().unwrap().len(), count);
            assert_eq!(report["summary"]["passed_cases"], row[score_field]);
            assert_eq!(report["artifact"]["qmf_bytes"], row["bytes"]);
            assert_eq!(report["artifact"]["total_parameters"], 361_821_120_u64);
            let signature: Vec<_> = report["cases"]
                .as_array()
                .unwrap()
                .iter()
                .map(|c| {
                    (
                        c["id"].clone(),
                        c["prompt"].clone(),
                        c["prompt_tokens"].clone(),
                    )
                })
                .collect();
            if let Some(first) = prompts.get(suite) {
                assert_eq!(first, &signature);
            } else {
                prompts.insert(suite, signature);
            }
        }
    }
    let precision = load(&root.join("verification/source-precision/summary.json"));
    assert_eq!(precision["all_exact_equivalence"], true);
    assert_eq!(precision["tensors_compared"], 290);
    assert_eq!(precision["all_1d_and_2d_tensors_compared"], true);
    let bf16 = &manifest["bf16_resident_numerical_reference"];
    assert_eq!(
        bf16["numerical_report"]["overall_ref_perplexity"],
        bf16["numerical_report"]["overall_cand_perplexity"]
    );
    assert_eq!(bf16["numerical_report"]["overall_mean_kl"], 0.0);
    assert_eq!(bf16["numerical_report"]["overall_top1_agreement"], 1.0);
}

#[test]
fn smol360_micro_raw_outputs_and_all_36_case_file_hashes_are_preserved() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../experiments/genesis-wave2/smol360/benchmarks/micro");
    let mut checked = 0;
    for (id, expected_passes) in [
        ("original-bf16", 2),
        ("int3-general", 0),
        ("qmr-300-general", 0),
    ] {
        let mut scored = 0;
        let mut unscored = 0;
        let mut passed = 0;
        for i in 1..=12 {
            let dir = root.join(id).join(format!("M{i:02}"));
            let case: Value =
                serde_json::from_slice(&fs::read(dir.join("completed.json")).unwrap()).unwrap();
            for file in case["files"].as_array().unwrap() {
                let relative = file["path"].as_str().unwrap();
                assert!(portable_raw_path(relative));
                let bytes = fs::read(dir.join(relative)).unwrap();
                assert_eq!(file["bytes"].as_u64(), Some(bytes.len() as u64));
                assert_eq!(file["sha256"], sha256_hex(&bytes));
            }
            let native: Value = serde_json::from_slice(
                &fs::read(dir.join(case["native_json_file"].as_str().unwrap())).unwrap(),
            )
            .unwrap();
            let raw = fs::read(dir.join(case["raw_response_file"].as_str().unwrap())).unwrap();
            assert_eq!(native["generated_text"].as_str().unwrap().as_bytes(), raw);
            if case["score"]["scored"] == true {
                scored += 1;
            } else {
                unscored += 1;
                assert!(case["score"]["passed"].is_null());
            }
            if case["score"]["passed"] == true {
                passed += 1;
            }
            checked += 1;
        }
        assert_eq!((scored, unscored, passed), (10, 2, expected_passes));
    }
    assert_eq!(checked, 36);
}

#[test]
fn smol1700_published_archive_binds_three_artifacts_and_nine_frozen_suites() {
    let root =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../experiments/genesis-wave2/smol1700");
    let load = |p: &Path| -> Value { serde_json::from_slice(&fs::read(p).unwrap()).unwrap() };
    let manifest = load(&root.join("recovery-manifest.json"));
    let proof = load(&root.join("public-verification.json"));
    let results = load(&root.join("FINAL_RESULTS.json"));
    assert_eq!(manifest["evidence_counts"]["representations"], 3);
    assert_eq!(manifest["evidence_counts"]["native_cases"], 120);
    let artifacts = manifest["artifacts"].as_array().unwrap();
    let readbacks = proof["artifact_full_readbacks"].as_array().unwrap();
    assert_eq!(artifacts.len(), 3);
    assert_eq!(readbacks.len(), 3);
    let mut checked = 0;
    for profile in ["original", "int3-general", "qmr300-general"] {
        check_directory(&root.join("benchmarks").join(profile), 0, &mut checked);
    }
    assert_eq!(checked, 3);
    for artifact in artifacts {
        let remote = readbacks
            .iter()
            .find(|r| r["path"] == artifact["filename"])
            .unwrap();
        assert_eq!(remote["sha256"], artifact["sha256"]);
        assert_eq!(remote["size_bytes"], artifact["size_bytes"]);
        assert_eq!(remote["full_anonymous_readback"], true);
        assert_eq!(artifact["whole_file_crc32"], "verified");
    }
    let mut prompts = std::collections::BTreeMap::new();
    for row in results["representations"].as_array().unwrap() {
        assert_eq!(row["published"], true);
        for (suite, count, score_field) in [
            ("titan-suite-v1", 12, "titan"),
            ("chimera-suite-v1", 12, "chimera"),
            ("scribe-suite-v1", 16, "scribe"),
        ] {
            let report = load(&root.join(format!(
                "benchmarks/{}/{suite}.json",
                row["id"].as_str().unwrap()
            )));
            assert_eq!(report["cases"].as_array().unwrap().len(), count);
            assert_eq!(report["summary"]["passed_cases"], row[score_field]);
            assert_eq!(report["artifact"]["qmf_bytes"], row["bytes"]);
            assert_eq!(report["artifact"]["total_parameters"], 1_711_376_384_u64);
            let signature: Vec<_> = report["cases"]
                .as_array()
                .unwrap()
                .iter()
                .map(|c| {
                    (
                        c["id"].clone(),
                        c["prompt"].clone(),
                        c["prompt_tokens"].clone(),
                    )
                })
                .collect();
            if let Some(first) = prompts.get(suite) {
                assert_eq!(first, &signature);
            } else {
                prompts.insert(suite, signature);
            }
        }
    }
    let precision = load(&root.join("verification/source-precision/summary.json"));
    assert_eq!(precision["all_exact_equivalence"], true);
    assert_eq!(precision["tensors_compared"], 218);
    assert_eq!(precision["all_1d_and_2d_tensors_compared"], true);
    let bf16 = &manifest["bf16_resident_numerical_reference"];
    assert_eq!(
        bf16["numerical_report"]["overall_ref_perplexity"],
        bf16["numerical_report"]["overall_cand_perplexity"]
    );
    assert_eq!(bf16["numerical_report"]["overall_mean_kl"], 0.0);
    assert_eq!(bf16["numerical_report"]["overall_top1_agreement"], 1.0);
}

#[test]
fn smol1700_micro_raw_outputs_and_all_36_case_file_hashes_are_preserved() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../experiments/genesis-wave2/smol1700/benchmarks/micro");
    let mut checked = 0;
    for (id, expected_passes) in [
        ("original-bf16", 7),
        ("int3-general", 4),
        ("qmr-300-general", 3),
    ] {
        let mut scored = 0;
        let mut unscored = 0;
        let mut passed = 0;
        for i in 1..=12 {
            let dir = root.join(id).join(format!("M{i:02}"));
            let case: Value =
                serde_json::from_slice(&fs::read(dir.join("completed.json")).unwrap()).unwrap();
            for file in case["files"].as_array().unwrap() {
                let relative = file["path"].as_str().unwrap();
                assert!(portable_raw_path(relative));
                let bytes = fs::read(dir.join(relative)).unwrap();
                assert_eq!(file["bytes"].as_u64(), Some(bytes.len() as u64));
                assert_eq!(file["sha256"], sha256_hex(&bytes));
            }
            let native: Value = serde_json::from_slice(
                &fs::read(dir.join(case["native_json_file"].as_str().unwrap())).unwrap(),
            )
            .unwrap();
            let raw = fs::read(dir.join(case["raw_response_file"].as_str().unwrap())).unwrap();
            assert_eq!(native["generated_text"].as_str().unwrap().as_bytes(), raw);
            if case["score"]["scored"] == true {
                scored += 1;
            } else {
                unscored += 1;
                assert!(case["score"]["passed"].is_null());
            }
            if case["score"]["passed"] == true {
                passed += 1;
            }
            checked += 1;
        }
        assert_eq!((scored, unscored, passed), (10, 2, expected_passes));
    }
    assert_eq!(checked, 36);
}
