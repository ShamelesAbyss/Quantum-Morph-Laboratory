#![forbid(unsafe_code)]
use qml_format::{QmfBudget, QmfFileReader};
use qml_runtime::{KvCacheMode, QCoreBackend, QCoreModel, TransformerConfig};
use qml_tokenizer::BpeTokenizer;
use serde_json::json;
use std::{
    error::Error,
    fs::{self, File, OpenOptions},
    io::Write,
    path::PathBuf,
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const DEFAULT_ROOT: &str = "D:/QML-COLOSSUS";
const SYSTEM: &str = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";
const MAX_NEW_TOKENS: usize = 384;
const MODEL: &str = "Qwen/Qwen2.5-Coder-14B-Instruct";
const REVISION: &str = "aedcc2d42b622764e023cf882b6652e646b95671";
const PARAMETERS: f64 = 14_770_033_664.0;
const PROMPTS: [(&str, &str); 2] = [
    (
        "A",
        "I'm exhausted after working all day and only have eggs, rice, frozen vegetables, soy sauce, and butter at home. Suggest a simple dinner I can make in under 20 minutes. Explain how to make it in a friendly and practical way.",
    ),
    (
        "B",
        "Return only a valid JSON object containing exactly three keys in this order: title, items, and total. The title must be 'Shopping List'. The items must be an array containing exactly three strings: 'apples', 'rice', and 'milk', in that order. The total must be the integer 3. Do not include Markdown, code fences, explanations, or any additional text.",
    ),
];
fn root() -> PathBuf {
    std::env::var_os("QML_EXPERIMENT_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_ROOT))
}
fn path(s: &str) -> PathBuf {
    root().join(s)
}
fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let rep = args
        .get(1)
        .ok_or("usage: qml-prompt-runner <int3|int2|qmr200> [run-id]")?;
    if !["int3", "int2", "qmr200"].contains(&rep.as_str()) {
        return Err("unsupported representation".into());
    }
    let run_id = args.get(2).map(String::as_str).unwrap_or("run01");
    if run_id.is_empty()
        || !run_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-')
    {
        return Err("run-id must contain only ASCII letters, digits, and hyphens".into());
    }
    let qmf_path = path(&format!("compressed-qmf/{rep}.qmf"));
    let file_bytes = fs::metadata(&qmf_path)?.len();
    let config_path = path("compressed-qmf/runtime-config-1024.json");
    let config_bytes = fs::read(&config_path)?;
    let mut cfg =
        TransformerConfig::from_hf_config_bytes(&fs::read(path("original-model/config.json"))?)?;
    cfg.max_seq_len = 1024;
    cfg.validate()?;
    let tok_path = path("original-model/tokenizer.json");
    let tokenizer = BpeTokenizer::from_file(tok_path.clone())?;
    let mut reader = QmfFileReader::open(File::open(&qmf_path)?, &QmfBudget::default())?;
    let verify_start = Instant::now();
    let artifact_sha = reader.verify_integrity_streaming()?;
    let integrity_seconds = verify_start.elapsed().as_secs_f64();
    let model_start = Instant::now();
    let model = QCoreModel::from_qmf_reader_with_backend(&mut reader, cfg, QCoreBackend::GpuFull)?;
    let load_seconds = model_start.elapsed().as_secs_f64();
    let backend_stats = model.backend_stats();
    let mut results = Vec::new();
    for (id, prompt) in PROMPTS {
        let formatted = tokenizer.format_chat_prompt(Some(SYSTEM), prompt);
        let prompt_tokens: Vec<usize> = tokenizer
            .encode(&formatted)
            .into_iter()
            .map(|t| t as usize)
            .collect();
        if prompt_tokens.len() + MAX_NEW_TOKENS > 1024 {
            return Err(format!("{id} exceeds the shared 1024-token context").into());
        }
        let started = Instant::now();
        let generation = model.generate_with_kv_mode(
            &prompt_tokens,
            MAX_NEW_TOKENS,
            0.0,
            Some(151645),
            KvCacheMode::Int8,
            42,
            |_| true,
        )?;
        let elapsed_seconds = started.elapsed().as_secs_f64();
        let output_tokens: Vec<u32> = generation
            .generated_tokens
            .iter()
            .map(|&t| t as u32)
            .collect();
        let text = tokenizer.decode(&output_tokens, true);
        results.push(json!({
            "id": id,
            "user_prompt_exact": prompt,
            "system_prompt_shared": SYSTEM,
            "formatted_chat_prompt": formatted,
            "prompt_token_count": prompt_tokens.len(),
            "max_new_tokens": MAX_NEW_TOKENS,
            "temperature": 0.0,
            "seed": 42,
            "context_limit": 1024,
            "kv_cache": "INT8",
            "decoding": "greedy",
            "response_raw": text,
            "generated_token_count": generation.generated_tokens.len(),
            "eos_stopped": generation.generated_tokens.last() == Some(&151645),
            "tokens_per_second_reported": generation.tokens_per_second,
            "elapsed_seconds_wall": elapsed_seconds,
            "generation_record": generation
        }));
    }
    let output_path = path(&format!(
        "experiment-results/reddit-prompts-{rep}-{run_id}.json"
    ));
    let record = json!({
        "schema": "qml-reddit-real-world-prompt-comparison-v1",
        "run_id": format!("reddit-prompts-{rep}-{run_id}"),
        "model": MODEL,
        "checkpoint_revision": REVISION,
        "source_shard_bytes": 29_540_133_960u64,
        "source_parameters": PARAMETERS as u64,
        "representation": rep,
        "compression_method": match rep.as_str() { "int3" => "INT3 Hadamard GPTQ", "int2" => "INT2 Hadamard GPTQ", _ => "QMR-200 GPTQ with ECHO; no VQ" },
        "complete_qmf_bytes": file_bytes,
        "effective_bits_per_parameter_including_qmf_container": (file_bytes as f64 * 8.0) / PARAMETERS,
        "qmf_sha256_verified": artifact_sha,
        "artifact_integrity_seconds": integrity_seconds,
        "runtime_config_sha256": qml_core::sha256_hex(&config_bytes),
        "runtime_config_bytes": config_bytes.len(),
        "tokenizer_path": tok_path,
        "tokenizer_bytes": fs::metadata(&tok_path)?.len(),
        "backend": backend_stats,
        "model_load_seconds": load_seconds,
        "generation_settings": {"temperature": 0.0, "seed": 42, "max_new_tokens": MAX_NEW_TOKENS, "context_limit": 1024, "kv_cache": "INT8", "decoding": "greedy", "system_prompt": SYSTEM},
        "prompts": results,
        "vram_scope_note": "backend weight accounting only; not whole-device VRAM"
    });
    let mut out = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&output_path)?;
    serde_json::to_writer_pretty(&mut out, &record)?;
    out.write_all(b"\n")?;
    out.sync_all()?;
    println!("{}", serde_json::to_string_pretty(&record)?);
    Ok(())
}
