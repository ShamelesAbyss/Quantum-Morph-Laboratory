use qml_forge::{TransformStrategy, forge_safetensors_to_qmf};
use qml_model::PayloadBudget;
use qml_runtime::{
    KvCacheMode, QCoreBackend, QCoreModel, TransformerConfig, generate_synthetic_llama_safetensors,
};
use qml_serve::{CoreInferenceService, DaemonOptions, ModelRegistry, QmlServeClient, start_daemon};
use qml_tokenizer::BpeTokenizer;
use serde_json::{Value, json};
use std::io::{Cursor, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;

fn synthetic_chat_tokenizer() -> BpeTokenizer {
    let mut vocab = serde_json::Map::new();
    vocab.insert("<|im_start|>".into(), json!(0));
    vocab.insert("<|im_end|>".into(), json!(1));
    for i in 2..32usize {
        let ch = (b'a' + ((i - 2) % 26) as u8) as char;
        let key = if i < 28 {
            ch.to_string()
        } else {
            format!("t{i}")
        };
        vocab.insert(key, json!(i));
    }
    let tok_json = json!({
        "model": { "type": "BPE", "vocab": vocab, "merges": [] },
        "added_tokens": [
            {"id": 0, "content": "<|im_start|>", "special": true},
            {"id": 1, "content": "<|im_end|>", "special": true}
        ]
    });
    BpeTokenizer::from_json_bytes(tok_json.to_string().as_bytes()).unwrap()
}

fn send_http(
    addr: SocketAddr,
    method: &str,
    path: &str,
    token: Option<&str>,
    body: Option<&[u8]>,
) -> (u16, String, String) {
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(5)).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(30)))
        .unwrap();
    let payload = body.unwrap_or(&[]);
    let mut req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n",
        addr.port()
    );
    if let Some(tok) = token {
        req.push_str(&format!("X-QML-Token: {tok}\r\n"));
    }
    if method == "POST" {
        if !payload.is_empty() {
            req.push_str("Content-Type: application/json\r\n");
        }
        req.push_str(&format!("Content-Length: {}\r\n", payload.len()));
    }
    req.push_str("Connection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).unwrap();
    stream.write_all(payload).unwrap();
    let _ = stream.shutdown(std::net::Shutdown::Write);
    let mut raw = String::new();
    stream.read_to_string(&mut raw).unwrap();
    let (headers, resp_body) = raw.split_once("\r\n\r\n").unwrap_or((&raw, ""));
    let status = headers
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    (status, headers.to_owned(), resp_body.to_owned())
}

#[test]
fn nexus_daemon_supports_openai_ollama_kv_reuse_and_management_auth() {
    let cfg = TransformerConfig {
        vocab_size: 32,
        hidden_size: 32,
        intermediate_size: 64,
        num_layers: 2,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: None,
        rms_norm_eps: 1e-5,
        rope_theta: 10_000.0,
        rope_scaling: None,
        max_seq_len: 128,
        tie_word_embeddings: false,
        eos_token_ids: vec![],
        hybrid: None,
    };
    let model_bytes = generate_synthetic_llama_safetensors(&cfg, 4, 2026).unwrap();
    let (archive, _) = forge_safetensors_to_qmf(
        Cursor::new(&model_bytes),
        "mini-nexus",
        "synthetic",
        "llama",
        &TransformStrategy::Fp16,
        &PayloadBudget::default(),
        42,
    )
    .unwrap();
    let model = QCoreModel::from_qmf_with_backend(&archive, cfg, QCoreBackend::Cpu).unwrap();
    let tokenizer = synthetic_chat_tokenizer();
    let svc = CoreInferenceService::from_loaded("mini-nexus:fp16", model, tokenizer).unwrap();

    let tmp = std::env::temp_dir().join(format!("qml-nexus-compat-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let reg = ModelRegistry::new_for(&tmp);
    reg.save_to(&tmp).unwrap();

    let handle = start_daemon(
        Some(svc),
        DaemonOptions {
            bind_addr: "127.0.0.1:0".parse().unwrap(),
            app_data_dir: tmp.clone(),
            default_backend: QCoreBackend::Cpu,
            default_kv_mode: KvCacheMode::Fp64,
            idle_unload_secs: None,
            require_management_token: true,
            write_discovery_file: true,
        },
    )
    .unwrap();
    let addr = handle.local_addr();
    let token = handle.management_token().unwrap().to_owned();

    // 1. Health & Status & Ollama Version/PS/Tags/Show
    let (st, _, body) = send_http(addr, "GET", "/status", None, None);
    assert_eq!(st, 200, "{body}");
    let status_json: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(status_json["model"], "mini-nexus:fp16");

    let (st, _, body) = send_http(addr, "GET", "/api/version", None, None);
    assert_eq!(st, 200);
    assert!(body.contains("\"version\""));

    let (st, _, body) = send_http(addr, "GET", "/api/ps", None, None);
    assert_eq!(st, 200);
    assert!(body.contains("mini-nexus:fp16"));

    let (st, _, body) = send_http(addr, "GET", "/v1/models", None, None);
    assert_eq!(st, 200);
    assert!(body.contains("mini-nexus:fp16"));

    let show_req = serde_json::to_vec(&json!({"model": "mini-nexus:fp16"})).unwrap();
    let (st, _, body) = send_http(addr, "POST", "/api/show", None, Some(&show_req));
    assert_eq!(st, 200, "{body}");

    // 2. OpenAI /v1/chat/completions non-streaming + Turn 2 KV prefix reuse!
    let turn1 = serde_json::to_vec(&json!({
        "model": "mini-nexus:fp16",
        "messages": [{"role": "user", "content": "abc"}],
        "max_tokens": 4,
        "temperature": 0.0,
        "session_id": "sess-1",
        "stream": false
    }))
    .unwrap();
    let (st, _, body) = send_http(addr, "POST", "/v1/chat/completions", None, Some(&turn1));
    assert_eq!(st, 200, "{body}");
    let r1: Value = serde_json::from_str(&body).unwrap();
    let reply1 = r1["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_eq!(r1["qml_metrics"]["kv_prefix_reused_tokens"], 0);

    let turn2 = serde_json::to_vec(&json!({
        "model": "mini-nexus:fp16",
        "messages": [
            {"role": "user", "content": "abc"},
            {"role": "assistant", "content": if reply1.is_empty() { "a".to_owned() } else { reply1 }},
            {"role": "user", "content": "def"}
        ],
        "max_tokens": 4,
        "temperature": 0.0,
        "session_id": "sess-1",
        "stream": false
    }))
    .unwrap();
    let (st, _, body) = send_http(addr, "POST", "/v1/chat/completions", None, Some(&turn2));
    assert_eq!(st, 200, "{body}");
    let r2: Value = serde_json::from_str(&body).unwrap();
    assert!(
        r2["qml_metrics"]["kv_prefix_reused_tokens"]
            .as_u64()
            .unwrap_or(0)
            > 0,
        "expected Turn 2 to reuse KV prefix tokens, got {r2}"
    );

    // 3. OpenAI /v1/completions (streaming SSE)
    let comp_req = serde_json::to_vec(&json!({
        "model": "mini-nexus:fp16",
        "prompt": "abc",
        "max_tokens": 3,
        "temperature": 0.0,
        "stream": true
    }))
    .unwrap();
    let (st, hdrs, body) = send_http(addr, "POST", "/v1/completions", None, Some(&comp_req));
    assert_eq!(st, 200, "{body}");
    assert!(hdrs.to_ascii_lowercase().contains("text/event-stream"));
    assert!(body.contains("data: [DONE]"));

    // 4. Ollama /api/chat (streaming NDJSON) & /api/generate (non-streaming)
    let ol_chat = serde_json::to_vec(&json!({
        "model": "mini-nexus:fp16",
        "messages": [{"role": "user", "content": "abc"}],
        "stream": true,
        "options": {"num_predict": 3, "temperature": 0.0}
    }))
    .unwrap();
    let (st, hdrs, body) = send_http(addr, "POST", "/api/chat", None, Some(&ol_chat));
    assert_eq!(st, 200, "{body}");
    assert!(hdrs.to_ascii_lowercase().contains("application/x-ndjson"));
    let last_line = body.lines().last().unwrap();
    let last_json: Value = serde_json::from_str(last_line).unwrap();
    assert_eq!(last_json["done"], true);

    let ol_gen = serde_json::to_vec(&json!({
        "model": "mini-nexus:fp16",
        "prompt": "abc",
        "stream": false,
        "raw": true,
        "options": {"num_predict": 3, "temperature": 0.0}
    }))
    .unwrap();
    let (st, _, body) = send_http(addr, "POST", "/api/generate", None, Some(&ol_gen));
    assert_eq!(st, 200, "{body}");
    let gen_json: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(gen_json["done"], true);
    assert!(gen_json["eval_count"].as_u64().unwrap_or(0) > 0);

    // 5. Management auth protection via QmlServeClient
    let unauth_client = QmlServeClient::new(addr).unwrap();
    assert!(unauth_client.unload_model(None).is_err());
    let auth_client = QmlServeClient::with_token(addr, Some(token)).unwrap();
    assert!(auth_client.unload_model(Some("mini-nexus:fp16")).unwrap());
    assert!(auth_client.status().unwrap().loaded.is_none());
    auth_client.shutdown().unwrap();

    handle.shutdown();
    let _ = std::fs::remove_dir_all(&tmp);
}
