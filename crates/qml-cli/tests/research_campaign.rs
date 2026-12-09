//! End-to-end research campaign through the real `qml` binary on a tiny synthetic Llama.
//!
//! Exercises the full twelve-stage controller: source inspection, admission, the
//! `resonance-ladder --events` child process (reference, compression, verified publication,
//! evaluation), the standardized directory, reports, recovery bundle and local archival.

use qml_campaign::{
    CampaignConfig, CampaignRunner, CampaignStage, CampaignState, ProfileStatus, StageStatus,
};
use std::path::{Path, PathBuf};

/// GPT-2 byte-to-unicode table used by byte-level BPE tokenizers.
fn byte_level_char(b: u8) -> char {
    let printable = (b'!'..=b'~').contains(&b) || (0xA1..=0xAC).contains(&b) || b >= 0xAE;
    if printable {
        char::from(b)
    } else {
        let mut n = 0u32;
        for x in 0u16..256 {
            let x = x as u8;
            let p = (b'!'..=b'~').contains(&x) || (0xA1..=0xAC).contains(&x) || x >= 0xAE;
            if !p {
                if x == b {
                    break;
                }
                n += 1;
            }
        }
        char::from_u32(256 + n).unwrap()
    }
}

fn write_fixture(dir: &Path) -> (PathBuf, PathBuf, PathBuf) {
    let vocab_size = 320;
    let cfg = qml_runtime::TransformerConfig {
        vocab_size,
        hidden_size: 32,
        intermediate_size: 64,
        num_layers: 2,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: None,
        rms_norm_eps: 1e-5,
        rope_theta: 10_000.0,
        max_seq_len: 4096,
        tie_word_embeddings: false,
        hybrid: None,
    };
    let model = dir.join("model.safetensors");
    std::fs::write(
        &model,
        qml_runtime::generate_synthetic_llama_safetensors(&cfg, 4, 7).unwrap(),
    )
    .unwrap();
    let config = dir.join("config.json");
    std::fs::write(
        &config,
        serde_json::to_vec_pretty(&serde_json::json!({
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "vocab_size": vocab_size,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "max_position_embeddings": 4096,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "tie_word_embeddings": false,
            "bos_token_id": 256,
            "eos_token_id": 257
        }))
        .unwrap(),
    )
    .unwrap();
    let mut vocab = serde_json::Map::new();
    for b in 0u16..256 {
        vocab.insert(byte_level_char(b as u8).to_string(), (b as u64).into());
    }
    vocab.insert("<s>".into(), 256.into());
    vocab.insert("</s>".into(), 257.into());
    let tokenizer = dir.join("tokenizer.json");
    std::fs::write(
        &tokenizer,
        serde_json::to_vec(&serde_json::json!({
            "version": "1.0",
            "added_tokens": [
                {"id": 256, "content": "<s>", "special": true},
                {"id": 257, "content": "</s>", "special": true}
            ],
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false},
            "model": {"type": "BPE", "vocab": vocab, "merges": []}
        }))
        .unwrap(),
    )
    .unwrap();
    (model, config, tokenizer)
}

fn config(root: &Path, model: PathBuf, cfg: PathBuf, tok: PathBuf) -> CampaignConfig {
    CampaignConfig {
        name: "synthetic e2e".into(),
        source: model,
        config_json: cfg,
        tokenizer_json: tok,
        source_model_id: Some("synthetic/tiny-llama".into()),
        source_revision: None,
        profiles: vec!["int3".into(), "qmr-275".into()],
        streaming_reference: false,
        calibrate: false,
        run_benchmarks: false,
        benchmark_suite: "titan-suite-v1".into(),
        backend: "cpu".into(),
        kv_cache: "fp64".into(),
        context_limit: None,
        max_generation_tokens: 8,
        output_root: root.join("campaigns"),
        scratch_dir: None,
        use_checkpoints: true,
        max_threads: Some(2),
        min_free_ram_gib: None,
        max_temp_gib: None,
        hash_source: true,
        hash_artifacts: true,
    }
}

#[test]
fn synthetic_campaign_runs_all_stages_and_archives_reproducibly() {
    let tmp = tempfile::tempdir().unwrap();
    let (model, cfg, tok) = write_fixture(tmp.path());
    let exe = PathBuf::from(env!("CARGO_BIN_EXE_qml"));
    let runner = CampaignRunner::start(config(tmp.path(), model, cfg, tok), exe.clone()).unwrap();
    let log = runner.log_tail();
    let state = runner.wait();
    let dir = state.directory.clone();
    let ladder_log = std::fs::read_to_string(dir.join("logs/ladder-run1.log")).unwrap_or_default();
    for s in &state.stages {
        assert!(
            s.status.is_satisfied(),
            "stage {} not satisfied: {:?}\nlog: {log:?}\nladder: {ladder_log}",
            s.stage.title(),
            s.status
        );
    }
    assert!(matches!(
        state.stage(CampaignStage::Calibration).status,
        StageStatus::Skipped { .. }
    ));
    assert!(matches!(
        state.stage(CampaignStage::ModelBenchmarks).status,
        StageStatus::Skipped { .. }
    ));
    for p in &state.profiles {
        assert_eq!(p.status, ProfileStatus::Evaluated, "{p:?}");
        assert!(p.artifact_sha256.as_ref().is_some_and(|h| h.len() == 64));
        assert!(p.ladder_row.is_some());
        assert!(dir.join(p.artifact.as_ref().unwrap()).is_file());
    }
    for f in [
        "campaign.json",
        "source-manifest.json",
        "environment.json",
        "SHA256SUMS.txt",
        "archival-manifest.json",
        "reports/campaign-report.md",
        "reports/profiles.csv",
        "recovery/recovery-manifest.json",
        "profiles/_ref_logits.qref",
    ] {
        assert!(dir.join(f).is_file(), "missing {f}");
    }
    let sums = std::fs::read_to_string(dir.join("SHA256SUMS.txt")).unwrap();
    for p in &state.profiles {
        assert!(sums.contains(p.artifact_sha256.as_ref().unwrap()));
    }

    // Resume of a finished campaign reuses every evaluated profile without recompressing.
    let resumed = CampaignRunner::resume(&dir, exe).unwrap().wait();
    assert_eq!(resumed.runs, 2);
    assert!(resumed.stages.iter().all(|s| s.status.is_satisfied()));
    assert!(!dir.join("logs/ladder-run2.log").exists());
    let reloaded = CampaignState::load(&dir).unwrap();
    assert!(!reloaded.active);
}
