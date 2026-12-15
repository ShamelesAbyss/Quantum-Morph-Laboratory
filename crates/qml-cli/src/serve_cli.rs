//! Public NEXUS CLI commands for QML Serve daemon & Q-Hub model ecosystem:
//! `serve`, `status`, `ps`, `stop`, `pull`, `import`, `list`, `show`, `rm`, `run`.

use qml_runtime::{KvCacheMode, QCoreBackend, QCoreLoadOptions};
use qml_serve::{
    ChatCompletionRequest, ChatMessage, CoreInferenceService, DEFAULT_SERVE_PORT, DaemonOptions,
    HuggingFaceClient, ModelRegistry, QmlServeClient, default_app_data_dir, read_daemon_discovery,
    read_daemon_token, start_daemon,
};
use std::io::{self, BufRead, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

fn resolve_daemon_addr_and_token(port_override: Option<u16>) -> (SocketAddr, Option<String>) {
    let app_dir = default_app_data_dir();
    let token = read_daemon_token(&app_dir);
    if let Some(port) = port_override {
        return (
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port),
            token,
        );
    }
    if let Some(info) = read_daemon_discovery(&app_dir)
        && let Ok(addr) = info.addr.parse::<SocketAddr>()
    {
        return (addr, token);
    }
    let reg = ModelRegistry::load_from(&app_dir);
    (
        SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), reg.config.serve_port),
        token,
    )
}

pub fn run_serve(args: Vec<String>) -> ExitCode {
    let mut host = IpAddr::V4(Ipv4Addr::LOCALHOST);
    let mut port: Option<u16> = None;
    let mut model_id: Option<String> = None;
    let mut qmf_path: Option<PathBuf> = None;
    let mut config_path: Option<PathBuf> = None;
    let mut tokenizer_path: Option<PathBuf> = None;
    let mut backend = QCoreBackend::Auto;
    let mut kv_mode = KvCacheMode::Int8;
    let mut idle_unload_secs: Option<u64> = Some(900);
    let mut context_limit: Option<usize> = None;
    let mut require_auth = true;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--host" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--host requires an IP address");
                    return ExitCode::from(2);
                };
                match val.parse::<IpAddr>() {
                    Ok(ip) if ip.is_loopback() => host = ip,
                    Ok(_) => {
                        eprintln!(
                            "refusing non-loopback --host '{val}'; QML Serve binds loopback only"
                        );
                        return ExitCode::from(2);
                    }
                    Err(err) => {
                        eprintln!("invalid --host '{val}': {err}");
                        return ExitCode::from(2);
                    }
                }
            }
            "--port" => {
                i += 1;
                match args.get(i).and_then(|s| s.parse::<u16>().ok()) {
                    Some(p) if p > 0 => port = Some(p),
                    _ => {
                        eprintln!("--port requires a valid TCP port (1..65535)");
                        return ExitCode::from(2);
                    }
                }
            }
            "--model" => {
                i += 1;
                model_id = args.get(i).cloned();
            }
            "--qmf" => {
                i += 1;
                qmf_path = args.get(i).map(PathBuf::from);
            }
            "--config" => {
                i += 1;
                config_path = args.get(i).map(PathBuf::from);
            }
            "--tokenizer" => {
                i += 1;
                tokenizer_path = args.get(i).map(PathBuf::from);
            }
            "--backend" => {
                i += 1;
                match args.get(i).map(String::as_str) {
                    Some("auto") => backend = QCoreBackend::Auto,
                    Some("gpu") | Some("gpu-full") => backend = QCoreBackend::GpuFull,
                    Some("gpu-hybrid") => backend = QCoreBackend::GpuHybrid,
                    Some("cpu") => backend = QCoreBackend::Cpu,
                    other => {
                        eprintln!(
                            "invalid --backend {other:?} (expected auto, gpu, gpu-hybrid, cpu)"
                        );
                        return ExitCode::from(2);
                    }
                }
            }
            "--kv-cache" => {
                i += 1;
                match args.get(i).map(String::as_str) {
                    Some("int8") => kv_mode = KvCacheMode::Int8,
                    Some("fp32") | Some("fp64") | Some("full") => kv_mode = KvCacheMode::Fp64,
                    other => {
                        eprintln!("invalid --kv-cache {other:?} (expected int8 or fp32)");
                        return ExitCode::from(2);
                    }
                }
            }
            "--idle-unload" => {
                i += 1;
                match args.get(i).and_then(|s| s.parse::<u64>().ok()) {
                    Some(0) => idle_unload_secs = None,
                    Some(secs) => idle_unload_secs = Some(secs),
                    None => {
                        eprintln!("--idle-unload expects seconds (0 to disable)");
                        return ExitCode::from(2);
                    }
                }
            }
            "--context-limit" => {
                i += 1;
                match args.get(i).map(String::as_str) {
                    Some("auto") => context_limit = None,
                    Some(v) => match v.parse::<usize>() {
                        Ok(n) if (256..=131_072).contains(&n) => context_limit = Some(n),
                        _ => {
                            eprintln!("--context-limit expects 'auto' or 256..131072");
                            return ExitCode::from(2);
                        }
                    },
                    None => {
                        eprintln!("--context-limit requires a value");
                        return ExitCode::from(2);
                    }
                }
            }
            "--no-auth" => require_auth = false,
            other => {
                eprintln!("unknown option for serve: {other}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let app_dir = default_app_data_dir();
    let reg = ModelRegistry::load_from(&app_dir);
    let port = port.unwrap_or(reg.config.serve_port);
    let bind_addr = SocketAddr::new(host, port);

    // Single-instance check: refuse duplicate daemon on an already healthy endpoint.
    if let Ok(client) = QmlServeClient::new(bind_addr)
        && let Ok(st) = client.status()
    {
        eprintln!(
            "QML Serve is already running at http://{} (PID {}, model={})",
            st.addr,
            st.pid,
            st.model.as_deref().unwrap_or("<none>")
        );
        return ExitCode::FAILURE;
    }

    let initial_service = if let Some(qmf) = qmf_path {
        let Some(cfg) = config_path else {
            eprintln!("--config is required with --qmf");
            return ExitCode::from(2);
        };
        let Some(tok) = tokenizer_path else {
            eprintln!("--tokenizer is required with --qmf");
            return ExitCode::from(2);
        };
        let id = model_id.unwrap_or_else(|| {
            qmf.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("local-qmf")
                .to_owned()
        });
        println!("Loading '{id}' into Q-Core ({backend:?}, kv={kv_mode:?})...");
        let t0 = Instant::now();
        let load_opts = QCoreLoadOptions {
            context_limit_override: context_limit.or(reg.config.context_limit_override),
            vram_budget_bytes: None,
            ..QCoreLoadOptions::default()
        };
        match CoreInferenceService::load_with_options(
            id, &qmf, &cfg, &tok, backend, kv_mode, load_opts,
        ) {
            Ok(svc) => {
                println!(
                    "Loaded '{}' in {:.2}s on {} (VRAM {:.1} MiB)",
                    svc.model_id(),
                    t0.elapsed().as_secs_f64(),
                    svc.backend().backend,
                    svc.backend().vram_weight_bytes as f64 / (1024.0 * 1024.0)
                );
                if let Some(reason) = &svc.backend().fallback_reason {
                    eprintln!("Note: {reason}");
                }
                Some(svc)
            }
            Err(err) => {
                eprintln!("failed to load model: {err}");
                return ExitCode::FAILURE;
            }
        }
    } else if let Some(ref target_id) = model_id {
        let Some(entry) = reg.find(target_id) else {
            eprintln!(
                "model '{target_id}' is not registered in Q-Hub; run `qml list`, `qml import`, or `qml pull` first"
            );
            return ExitCode::FAILURE;
        };
        println!(
            "Loading registered model '{}' ({backend:?}, kv={kv_mode:?})...",
            entry.id
        );
        let t0 = Instant::now();
        let load_opts = QCoreLoadOptions {
            context_limit_override: context_limit.or(reg.config.context_limit_override),
            vram_budget_bytes: None,
            ..QCoreLoadOptions::default()
        };
        match CoreInferenceService::load_with_options(
            entry.id.clone(),
            &entry.qmf_path,
            &entry.config_path,
            &entry.tokenizer_path,
            backend,
            kv_mode,
            load_opts,
        ) {
            Ok(svc) => {
                println!(
                    "Loaded '{}' in {:.2}s on {} (VRAM {:.1} MiB)",
                    svc.model_id(),
                    t0.elapsed().as_secs_f64(),
                    svc.backend().backend,
                    svc.backend().vram_weight_bytes as f64 / (1024.0 * 1024.0)
                );
                if let Some(reason) = &svc.backend().fallback_reason {
                    eprintln!("Note: {reason}");
                }
                Some(svc)
            }
            Err(err) => {
                eprintln!("failed to load model '{}': {err}", entry.id);
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };

    let options = DaemonOptions {
        bind_addr,
        app_data_dir: app_dir.clone(),
        default_backend: backend,
        default_kv_mode: kv_mode,
        idle_unload_secs,
        require_management_token: require_auth,
        write_discovery_file: true,
    };
    let handle = match start_daemon(initial_service, options) {
        Ok(h) => h,
        Err(err) => {
            eprintln!("failed to start QML Serve: {err}");
            return ExitCode::FAILURE;
        }
    };
    let addr = handle.local_addr();
    println!(
        "QML Serve v{} online (loopback-only)",
        env!("CARGO_PKG_VERSION")
    );
    println!("  Address:     http://{addr}");
    println!("  OpenAI API:  http://{addr}/v1/chat/completions  |  /v1/completions  |  /v1/models");
    println!(
        "  Ollama API:  http://{addr}/api/chat  |  /api/generate  |  /api/tags  |  /api/ps  |  /api/show"
    );
    println!("  Control:     http://{addr}/health  |  /status  |  /cancel  |  /shutdown");
    if require_auth {
        println!(
            "  Auth token:  {}",
            app_dir.join("serve").join("token").display()
        );
    }
    println!("Press Ctrl+C or run `qml stop --daemon` to stop gracefully.");
    let _ = io::stdout().flush();
    handle.wait();
    println!("QML Serve stopped cleanly.");
    ExitCode::SUCCESS
}

pub fn run_status(args: Vec<String>) -> ExitCode {
    let mut port = None;
    let mut json_out = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => json_out = true,
            "--port" => {
                i += 1;
                port = args.get(i).and_then(|s| s.parse().ok());
            }
            other => {
                eprintln!("unknown option for status: {other}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }
    let (addr, token) = resolve_daemon_addr_and_token(port);
    let client = match QmlServeClient::with_token(addr, token) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::FAILURE;
        }
    };
    match client.status() {
        Ok(st) => {
            if json_out {
                println!("{}", serde_json::to_string_pretty(&st).unwrap());
            } else {
                println!(
                    "QML Serve Status: {} (v{}, PID {})",
                    st.status, st.version, st.pid
                );
                println!("  Endpoint:      http://{}", st.addr);
                println!("  Uptime:        {} s", st.uptime_secs);
                println!(
                    "  State:         {} | queued={} | connections={}",
                    if st.generating { "generating" } else { "idle" },
                    st.queued_requests,
                    st.active_connections
                );
                println!(
                    "  Totals:        {} request(s), {} generated token(s)",
                    st.total_requests, st.total_tokens_generated
                );
                if let Some(m) = &st.loaded {
                    println!("  Loaded model:  {}", m.model_id);
                    println!("  Backend:       {}", m.backend);
                    println!(
                        "  VRAM:          {:.1} MiB weights + {:.1} MiB KV ({})",
                        m.vram_weight_bytes as f64 / (1024.0 * 1024.0),
                        m.kv_vram_bytes as f64 / (1024.0 * 1024.0),
                        m.kv_cache_mode
                    );
                    println!("  Context limit: {} tokens", m.context_limit);
                    if let Some(reason) = &m.fallback_reason {
                        println!("  Fallback note: {reason}");
                    }
                } else {
                    println!("  Loaded model:  <none>");
                }
            }
            ExitCode::SUCCESS
        }
        Err(err) => {
            if json_out {
                println!(
                    "{}",
                    serde_json::json!({"status": "stopped", "addr": addr.to_string(), "error": err})
                );
            } else {
                println!("QML Serve is not running at http://{addr} ({err})");
            }
            ExitCode::FAILURE
        }
    }
}

pub fn run_ps(args: Vec<String>) -> ExitCode {
    let mut port = None;
    let mut json_out = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => json_out = true,
            "--port" => {
                i += 1;
                port = args.get(i).and_then(|s| s.parse().ok());
            }
            other => {
                eprintln!("unknown option for ps: {other}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }
    let (addr, token) = resolve_daemon_addr_and_token(port);
    let client = match QmlServeClient::with_token(addr, token) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::FAILURE;
        }
    };
    match client.ollama_ps() {
        Ok(val) => {
            if json_out {
                println!("{}", serde_json::to_string_pretty(&val).unwrap());
            } else {
                let models = val
                    .get("models")
                    .and_then(serde_json::Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                if models.is_empty() {
                    println!("No models are currently loaded in QML Serve (http://{addr}).");
                } else {
                    println!(
                        "{:<38} {:>12} {:<28} {:<8}",
                        "NAME", "VRAM", "BACKEND", "KV"
                    );
                    for m in models {
                        let name = m.get("name").and_then(|v| v.as_str()).unwrap_or("-");
                        let vram = m.get("size_vram").and_then(|v| v.as_u64()).unwrap_or(0);
                        let backend = m
                            .pointer("/details/backend")
                            .and_then(|v| v.as_str())
                            .unwrap_or("-");
                        let kv = m
                            .pointer("/details/kv_cache_mode")
                            .and_then(|v| v.as_str())
                            .unwrap_or("-");
                        println!(
                            "{:<38} {:>9.1} MiB {:<28} {:<8}",
                            name,
                            vram as f64 / (1024.0 * 1024.0),
                            backend,
                            kv
                        );
                    }
                }
            }
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("could not query QML Serve at http://{addr}: {err}");
            ExitCode::FAILURE
        }
    }
}

pub fn run_stop(args: Vec<String>) -> ExitCode {
    let mut port = None;
    let mut stop_daemon = false;
    let mut model: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--daemon" => stop_daemon = true,
            "--port" => {
                i += 1;
                port = args.get(i).and_then(|s| s.parse().ok());
            }
            s if !s.starts_with("--") && model.is_none() => model = Some(s.to_owned()),
            other => {
                eprintln!("unknown option for stop: {other}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }
    let (addr, token) = resolve_daemon_addr_and_token(port);
    let client = match QmlServeClient::with_token(addr, token) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::FAILURE;
        }
    };
    if stop_daemon {
        match client.shutdown() {
            Ok(()) => {
                println!("Sent graceful shutdown to QML Serve at http://{addr}.");
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("failed to stop QML Serve daemon: {err}");
                ExitCode::FAILURE
            }
        }
    } else {
        match client.unload_model(model.as_deref()) {
            Ok(true) => {
                println!(
                    "Unloaded {} from QML Serve.",
                    model.as_deref().unwrap_or("active model")
                );
                ExitCode::SUCCESS
            }
            Ok(false) => {
                println!(
                    "No matching loaded model ({}) in QML Serve.",
                    model.as_deref().unwrap_or("any")
                );
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("failed to unload model: {err}");
                ExitCode::FAILURE
            }
        }
    }
}

pub fn run_pull(args: Vec<String>) -> ExitCode {
    let mut repo_id: Option<String> = None;
    let mut variant: Option<String> = None;
    let mut revision: Option<String> = None;
    let mut dest: Option<PathBuf> = None;
    let mut hf_token: Option<String> = None;
    let mut checkpoint = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--variant" => {
                i += 1;
                variant = args.get(i).cloned();
            }
            "--revision" => {
                i += 1;
                revision = args.get(i).cloned();
            }
            "--dest" => {
                i += 1;
                dest = args.get(i).map(PathBuf::from);
            }
            "--use-env-token" => {
                hf_token = std::env::var("HF_TOKEN").ok();
            }
            "--checkpoint" => checkpoint = true,
            s if !s.starts_with("--") && repo_id.is_none() => repo_id = Some(s.to_owned()),
            other => {
                eprintln!("unknown option for pull: {other}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }
    let Some(repo) = repo_id else {
        eprintln!(
            "usage: qml pull <owner/repository> [--variant FILE.qmf] [--revision SHA] [--checkpoint] [--use-env-token]"
        );
        return ExitCode::from(2);
    };

    let client = match HuggingFaceClient::with_token(hf_token) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("could not initialize Hugging Face client: {err}");
            return ExitCode::FAILURE;
        }
    };
    let mut reg = ModelRegistry::load_default();
    let target_root = dest.unwrap_or_else(|| reg.config.models_dir.clone());
    let cancel = AtomicBool::new(false);

    if checkpoint {
        println!("Inspecting Hugging Face Safetensors checkpoint '{repo}'...");
        match client.inspect_safetensors_checkpoint(&repo, revision.as_deref()) {
            Ok(report) => {
                println!(
                    "  Architecture: {} | Compatible: {} | Shards: {} ({:.2} GiB)",
                    report.architecture,
                    report.compatible,
                    report.shard_count,
                    report.total_checkpoint_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
                );
                println!("  Assessment:   {}", report.reason);
                if !report.compatible {
                    eprintln!("Refusing to download incompatible checkpoint.");
                    return ExitCode::FAILURE;
                }
            }
            Err(err) => {
                eprintln!("checkpoint inspection failed: {err}");
                return ExitCode::FAILURE;
            }
        }
        let mut last_pct = 101u64;
        match client.download_safetensors_checkpoint(
            &repo,
            revision.as_deref(),
            &target_root,
            &cancel,
            |p| {
                let pct = (p.total_bytes.saturating_mul(100))
                    .checked_div(p.total_total_bytes)
                    .unwrap_or(0);
                if pct != last_pct {
                    last_pct = pct;
                    print!(
                        "\r  Downloading {} ({pct}% — {:.1}/{:.1} MiB)    ",
                        p.file,
                        p.total_bytes as f64 / (1024.0 * 1024.0),
                        p.total_total_bytes as f64 / (1024.0 * 1024.0)
                    );
                    let _ = io::stdout().flush();
                }
            },
        ) {
            Ok(dl) => {
                println!(
                    "\nVerified {} shard(s) at {}",
                    dl.shard_count,
                    dl.directory.display()
                );
                println!(
                    "Open {} in Q-Forge or run `qml morph {} --method qmr-200 --output <out.qmf>` to compress.",
                    dl.entry_path.display(),
                    dl.entry_path.display()
                );
                return ExitCode::SUCCESS;
            }
            Err(err) => {
                eprintln!("\ncheckpoint download failed: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    println!("Inspecting Hugging Face repository '{repo}'...");
    let info = match client.inspect_public_model(&repo, revision.as_deref()) {
        Ok(i) => i,
        Err(err) => {
            eprintln!("inspection failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let qmf_files: Vec<String> = info
        .siblings
        .iter()
        .filter(|f| {
            !f.rfilename.contains('/') && f.rfilename.to_ascii_lowercase().ends_with(".qmf")
        })
        .map(|f| f.rfilename.clone())
        .collect();
    let chosen_variant = match variant {
        Some(v) => {
            if v.to_ascii_lowercase().ends_with(".qmf") {
                v
            } else {
                format!("{v}.qmf")
            }
        }
        None => match qmf_files.as_slice() {
            [only] => only.clone(),
            [] => {
                eprintln!(
                    "repository '{repo}' has no root .qmf artifacts; pass --checkpoint to inspect/download original Safetensors"
                );
                return ExitCode::FAILURE;
            }
            many => {
                eprintln!(
                    "multiple QMF variants available in '{repo}': {}\nSpecify one with --variant <filename>",
                    many.join(", ")
                );
                return ExitCode::from(2);
            }
        },
    };
    println!(
        "Pulling {repo} @ {} ({chosen_variant}) into {}...",
        &info.sha[..12],
        target_root.display()
    );
    let mut last_pct = 101u64;
    let downloaded = match client.download_qmf_bundle(
        &repo,
        Some(&info.sha),
        &chosen_variant,
        &target_root,
        &cancel,
        |p| {
            let pct = (p.total_bytes.saturating_mul(100))
                .checked_div(p.total_total_bytes)
                .unwrap_or(0);
            if pct != last_pct {
                last_pct = pct;
                print!(
                    "\r  Downloading {} ({pct}% — {:.1}/{:.1} MiB)    ",
                    p.file,
                    p.total_bytes as f64 / (1024.0 * 1024.0),
                    p.total_total_bytes as f64 / (1024.0 * 1024.0)
                );
                let _ = io::stdout().flush();
            }
        },
    ) {
        Ok(b) => b,
        Err(err) => {
            eprintln!("\ndownload failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    println!(
        "\nVerified SHA-256 and sidecars at {}",
        downloaded.directory.display()
    );
    let qmf_sha = downloaded
        .files
        .iter()
        .find(|f| f.name == chosen_variant)
        .map(|f| f.sha256.clone());
    match reg.register_local_path(
        &downloaded.qmf_path,
        None,
        Some(&downloaded.config_path),
        Some(&downloaded.tokenizer_path),
        Some(downloaded.repo_id.clone()),
        Some(downloaded.revision.clone()),
        Some(chosen_variant.trim_end_matches(".qmf").to_owned()),
        qmf_sha,
        true,
    ) {
        Ok(entry) => {
            if let Err(err) = reg.save_default() {
                eprintln!("warning: could not save Q-Hub registry: {err}");
            }
            println!(
                "Registered in Q-Hub as '{}' — launch with `qml run {}`",
                entry.id, entry.id
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("downloaded bundle, but registration failed: {err}");
            ExitCode::FAILURE
        }
    }
}

pub fn run_import(args: Vec<String>) -> ExitCode {
    let mut path: Option<PathBuf> = None;
    let mut name: Option<String> = None;
    let mut config: Option<PathBuf> = None;
    let mut tokenizer: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--name" => {
                i += 1;
                name = args.get(i).cloned();
            }
            "--config" => {
                i += 1;
                config = args.get(i).map(PathBuf::from);
            }
            "--tokenizer" => {
                i += 1;
                tokenizer = args.get(i).map(PathBuf::from);
            }
            s if !s.starts_with("--") && path.is_none() => path = Some(PathBuf::from(s)),
            other => {
                eprintln!("unknown option for import: {other}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }
    let Some(target) = path else {
        eprintln!(
            "usage: qml import <PATH.qmf|BUNDLE_DIR> [--name ID] [--config FILE] [--tokenizer FILE]"
        );
        return ExitCode::from(2);
    };
    let mut reg = ModelRegistry::load_default();
    match reg.register_local_path(
        &target,
        name.as_deref(),
        config.as_deref(),
        tokenizer.as_deref(),
        None,
        None,
        None,
        None,
        false,
    ) {
        Ok(entry) => {
            if let Err(err) = reg.save_default() {
                eprintln!("failed to save Q-Hub registry: {err}");
                return ExitCode::FAILURE;
            }
            println!(
                "Registered '{}' ({}, {:.2} GiB, {:.2} bpp, ctx={})",
                entry.id,
                entry.representation,
                entry.qmf_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                entry.bits_per_parameter,
                entry.context_limit
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("import failed: {err}");
            ExitCode::FAILURE
        }
    }
}

pub fn run_list(args: Vec<String>) -> ExitCode {
    let mut json_out = false;
    let mut scan = false;
    for a in &args {
        match a.as_str() {
            "--json" => json_out = true,
            "--scan" => scan = true,
            other => {
                eprintln!("unknown option for list: {other}");
                return ExitCode::from(2);
            }
        }
    }
    let mut reg = ModelRegistry::load_default();
    if scan {
        let added = reg.scan_managed_and_configured_dirs();
        if added > 0 {
            let _ = reg.save_default();
        }
    }
    if json_out {
        println!("{}", serde_json::to_string_pretty(&reg.models).unwrap());
    } else if reg.models.is_empty() {
        println!(
            "Q-Hub model library is empty (storage: {}).\nUse `qml import <path.qmf>` or `qml pull <owner/repo> --variant <file.qmf>`.",
            reg.config.models_dir.display()
        );
    } else {
        println!(
            "{:<42} {:<14} {:>10} {:>7} {:>6}",
            "MODEL ID", "FORMAT", "SIZE", "BPP", "CTX"
        );
        for m in &reg.models {
            println!(
                "{:<42} {:<14} {:>7.2} GiB {:>6.2} {:>6}",
                m.id,
                m.representation,
                m.qmf_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                m.bits_per_parameter,
                m.context_limit
            );
        }
    }
    ExitCode::SUCCESS
}

pub fn run_show(args: Vec<String>) -> ExitCode {
    let mut json_out = false;
    let mut model = None;
    for a in &args {
        match a.as_str() {
            "--json" => json_out = true,
            s if !s.starts_with("--") && model.is_none() => model = Some(s.to_owned()),
            other => {
                eprintln!("unknown option for show: {other}");
                return ExitCode::from(2);
            }
        }
    }
    let Some(id) = model else {
        eprintln!("usage: qml show <MODEL_ID> [--json]");
        return ExitCode::from(2);
    };
    let reg = ModelRegistry::load_default();
    let Some(m) = reg.find(&id) else {
        eprintln!("model '{id}' is not registered in Q-Hub");
        return ExitCode::FAILURE;
    };
    if json_out {
        println!("{}", serde_json::to_string_pretty(m).unwrap());
    } else {
        println!("Model:          {}", m.id);
        println!("Display name:   {}", m.display_name);
        println!(
            "Architecture:   {} ({} layers, hidden={}, vocab={})",
            m.architecture, m.num_layers, m.hidden_size, m.vocab_size
        );
        println!(
            "Representation: {} ({:.2} bpp, {:.2} GiB)",
            m.representation,
            m.bits_per_parameter,
            m.qmf_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        );
        println!("Context limit:  {} tokens", m.context_limit);
        println!(
            "License:        {}",
            m.license.as_deref().unwrap_or("unspecified")
        );
        println!("QMF path:       {}", m.qmf_path.display());
        println!("Config path:    {}", m.config_path.display());
        println!("Tokenizer path: {}", m.tokenizer_path.display());
        if let Some(sha) = &m.qmf_sha256 {
            println!("SHA-256:        {sha}");
        }
        if let Some(repo) = &m.source_repo {
            println!(
                "Source repo:    {repo} @ {}",
                m.revision.as_deref().unwrap_or("unpinned")
            );
        }
        println!(
            "Storage:        {}",
            if m.managed {
                "managed Q-Hub bundle"
            } else {
                "external user reference"
            }
        );
    }
    ExitCode::SUCCESS
}

pub fn run_rm(args: Vec<String>) -> ExitCode {
    let mut model = None;
    let mut delete_files = false;
    for a in &args {
        match a.as_str() {
            "--delete-files" => delete_files = true,
            s if !s.starts_with("--") && model.is_none() => model = Some(s.to_owned()),
            other => {
                eprintln!("unknown option for rm: {other}");
                return ExitCode::from(2);
            }
        }
    }
    let Some(id) = model else {
        eprintln!("usage: qml rm <MODEL_ID> [--delete-files]");
        return ExitCode::from(2);
    };
    let mut reg = ModelRegistry::load_default();
    match reg.remove(&id, delete_files) {
        Ok(removed) => {
            let _ = reg.save_default();
            println!(
                "Removed '{}' from Q-Hub{}.",
                removed.id,
                if delete_files {
                    " and deleted managed files"
                } else {
                    ""
                }
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            let _ = reg.save_default();
            eprintln!("{err}");
            ExitCode::FAILURE
        }
    }
}

pub fn run_chat_session(args: Vec<String>) -> ExitCode {
    let mut model: Option<String> = None;
    let mut prompt: Option<String> = None;
    let mut system_prompt =
        Some("You are a helpful assistant. Be accurate and concise.".to_owned());
    let mut max_tokens = 256usize;
    let mut temperature = 0.0f64;
    let mut port: Option<u16> = None;
    let mut backend = QCoreBackend::Auto;
    let mut kv_mode = KvCacheMode::Int8;
    let mut context_limit: Option<usize> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--prompt" => {
                i += 1;
                prompt = args.get(i).cloned();
            }
            "--system" => {
                i += 1;
                system_prompt = args.get(i).cloned();
            }
            "--max-tokens" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|s| s.parse().ok()) {
                    max_tokens = v;
                }
            }
            "--temperature" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|s| s.parse().ok()) {
                    temperature = v;
                }
            }
            "--port" => {
                i += 1;
                port = args.get(i).and_then(|s| s.parse().ok());
            }
            "--backend" => {
                i += 1;
                match args.get(i).map(String::as_str) {
                    Some("auto") => backend = QCoreBackend::Auto,
                    Some("gpu") | Some("gpu-full") => backend = QCoreBackend::GpuFull,
                    Some("gpu-hybrid") => backend = QCoreBackend::GpuHybrid,
                    Some("cpu") => backend = QCoreBackend::Cpu,
                    other => {
                        eprintln!("invalid --backend {other:?}");
                        return ExitCode::from(2);
                    }
                }
            }
            "--kv-cache" => {
                i += 1;
                match args.get(i).map(String::as_str) {
                    Some("int8") => kv_mode = KvCacheMode::Int8,
                    Some("fp32") | Some("fp64") => kv_mode = KvCacheMode::Fp64,
                    other => {
                        eprintln!("invalid --kv-cache {other:?}");
                        return ExitCode::from(2);
                    }
                }
            }
            "--context-limit" => {
                i += 1;
                match args.get(i).map(String::as_str) {
                    Some("auto") => context_limit = None,
                    Some(v) => match v.parse::<usize>() {
                        Ok(n) if (256..=131_072).contains(&n) => context_limit = Some(n),
                        _ => {
                            eprintln!("--context-limit expects 'auto' or 256..131072");
                            return ExitCode::from(2);
                        }
                    },
                    None => {
                        eprintln!("--context-limit requires a value");
                        return ExitCode::from(2);
                    }
                }
            }
            s if !s.starts_with("--") && model.is_none() => model = Some(s.to_owned()),
            other => {
                eprintln!("unknown option for run: {other}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }
    let Some(model_id) = model else {
        eprintln!(
            "usage: qml run <MODEL_ID> [--prompt TEXT] [--max-tokens N] [--temperature T] [--backend auto|gpu|cpu] [--kv-cache int8|fp32]"
        );
        return ExitCode::from(2);
    };

    // 1. Prefer live QML Serve daemon if reachable (instant warm weights!).
    let (addr, token) = resolve_daemon_addr_and_token(port);
    if let Ok(client) = QmlServeClient::with_token(addr, token)
        && client.status().is_ok()
    {
        return run_against_daemon(
            &client,
            &model_id,
            prompt,
            system_prompt,
            max_tokens,
            temperature,
        );
    }

    // 2. Otherwise load directly from Q-Hub registry into Q-Core (default GPU + INT8 KV).
    let reg = ModelRegistry::load_default();
    let Some(entry) = reg.find(&model_id) else {
        eprintln!(
            "model '{model_id}' is not registered in Q-Hub and no QML Serve daemon is running at http://{addr}.\nRun `qml list`, `qml import <path>`, or `qml pull <repo>` first."
        );
        return ExitCode::FAILURE;
    };
    println!("Loading '{}' ({backend:?}, kv={kv_mode:?})...", entry.id);
    let t0 = Instant::now();
    let load_opts = QCoreLoadOptions {
        context_limit_override: context_limit.or(reg.config.context_limit_override),
        vram_budget_bytes: None,
        ..QCoreLoadOptions::default()
    };
    let svc = match CoreInferenceService::load_with_options(
        entry.id.clone(),
        &entry.qmf_path,
        &entry.config_path,
        &entry.tokenizer_path,
        backend,
        kv_mode,
        load_opts,
    ) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("failed to load '{}': {err}", entry.id);
            return ExitCode::FAILURE;
        }
    };
    println!(
        "Ready in {:.2}s on {} (VRAM {:.1} MiB, KV={})",
        t0.elapsed().as_secs_f64(),
        svc.backend().backend,
        svc.backend().vram_weight_bytes as f64 / (1024.0 * 1024.0),
        svc.kv_cache_mode_label()
    );
    if let Some(reason) = &svc.backend().fallback_reason {
        eprintln!("Note: {reason}");
    }
    let mut history: Vec<ChatMessage> = Vec::new();
    let session_id = format!("cli-{}", std::process::id());
    if let Some(single) = prompt {
        history.push(ChatMessage::new("user", single));
        let req = ChatCompletionRequest {
            model: Some(svc.model_id().to_owned()),
            messages: history,
            system_prompt,
            max_tokens: Some(max_tokens),
            temperature: Some(temperature),
            session_id: Some(session_id),
            ..ChatCompletionRequest::default()
        };
        match svc.generate_chat(&req, |chunk| {
            print!("{chunk}");
            let _ = io::stdout().flush();
            true
        }) {
            Ok(resp) => {
                println!(
                    "\n\n[{} tok | decode {:.2} tok/s | e2e {:.2} tok/s | prefill {:.0} ms]",
                    resp.qml_metrics.completion_tokens,
                    resp.qml_metrics.decode_tokens_per_second,
                    resp.qml_metrics.end_to_end_tokens_per_second,
                    resp.qml_metrics.prefill_micros as f64 / 1000.0
                );
                return ExitCode::SUCCESS;
            }
            Err(err) => {
                eprintln!("\ngeneration failed: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    println!("Interactive Q-Core session — type /clear to reset KV cache, /exit to quit.");
    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();
    loop {
        print!("\n>>> ");
        let _ = io::stdout().flush();
        let Some(Ok(line)) = lines.next() else {
            break;
        };
        let text = line.trim();
        if text.is_empty() {
            continue;
        }
        if matches!(text, "/exit" | "/quit") {
            break;
        }
        if text == "/clear" {
            history.clear();
            svc.reset_kv_cache();
            println!("Conversation and KV cache cleared.");
            continue;
        }
        history.push(ChatMessage::new("user", text));
        let req = ChatCompletionRequest {
            model: Some(svc.model_id().to_owned()),
            messages: history.clone(),
            system_prompt: system_prompt.clone(),
            max_tokens: Some(max_tokens),
            temperature: Some(temperature),
            session_id: Some(session_id.clone()),
            ..ChatCompletionRequest::default()
        };
        match svc.generate_chat(&req, |chunk| {
            print!("{chunk}");
            let _ = io::stdout().flush();
            true
        }) {
            Ok(resp) => {
                let reply = resp
                    .choices
                    .first()
                    .map(|c| c.message.content.clone())
                    .unwrap_or_default();
                history.push(ChatMessage::new("assistant", reply));
                println!(
                    "\n[{} tok | decode {:.2} tok/s | reused_kv={} tok]",
                    resp.qml_metrics.completion_tokens,
                    resp.qml_metrics.decode_tokens_per_second,
                    resp.qml_metrics.kv_prefix_reused_tokens
                );
            }
            Err(err) => {
                history.pop();
                eprintln!("\nerror: {err}");
            }
        }
    }
    ExitCode::SUCCESS
}

fn run_against_daemon(
    client: &QmlServeClient,
    model_id: &str,
    prompt: Option<String>,
    system_prompt: Option<String>,
    max_tokens: usize,
    temperature: f64,
) -> ExitCode {
    let cancel = AtomicBool::new(false);
    let session_id = format!("cli-daemon-{}", std::process::id());
    if let Some(single) = prompt {
        let req = ChatCompletionRequest {
            model: Some(model_id.to_owned()),
            messages: vec![ChatMessage::new("user", single)],
            system_prompt,
            max_tokens: Some(max_tokens),
            temperature: Some(temperature),
            stream: Some(true),
            session_id: Some(session_id),
            ..ChatCompletionRequest::default()
        };
        match client.stream_chat(&req, &cancel, |chunk| {
            print!("{chunk}");
            let _ = io::stdout().flush();
            true
        }) {
            Ok(res) => {
                let decode_tps = res.metrics["decode_tokens_per_second"]
                    .as_f64()
                    .unwrap_or(0.0);
                let toks = res.metrics["completion_tokens"].as_u64().unwrap_or(0);
                println!("\n\n[daemon | {toks} tok | decode {decode_tps:.2} tok/s]");
                return ExitCode::SUCCESS;
            }
            Err(err) => {
                eprintln!("\ndaemon chat failed: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    println!(
        "Connected to live QML Serve daemon (port {DEFAULT_SERVE_PORT}) — type /clear or /exit."
    );
    let mut history: Vec<ChatMessage> = Vec::new();
    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();
    loop {
        print!("\n>>> ");
        let _ = io::stdout().flush();
        let Some(Ok(line)) = lines.next() else {
            break;
        };
        let text = line.trim();
        if text.is_empty() {
            continue;
        }
        if matches!(text, "/exit" | "/quit") {
            break;
        }
        if text == "/clear" {
            history.clear();
            println!("Conversation cleared.");
            continue;
        }
        history.push(ChatMessage::new("user", text));
        let req = ChatCompletionRequest {
            model: Some(model_id.to_owned()),
            messages: history.clone(),
            system_prompt: system_prompt.clone(),
            max_tokens: Some(max_tokens),
            temperature: Some(temperature),
            stream: Some(true),
            session_id: Some(session_id.clone()),
            ..ChatCompletionRequest::default()
        };
        match client.stream_chat(&req, &cancel, |chunk| {
            print!("{chunk}");
            let _ = io::stdout().flush();
            true
        }) {
            Ok(res) => {
                history.push(ChatMessage::new("assistant", res.content));
                let decode_tps = res.metrics["decode_tokens_per_second"]
                    .as_f64()
                    .unwrap_or(0.0);
                let toks = res.metrics["completion_tokens"].as_u64().unwrap_or(0);
                println!("\n[daemon | {toks} tok | decode {decode_tps:.2} tok/s]");
            }
            Err(err) => {
                history.pop();
                eprintln!("\nerror: {err}");
            }
        }
    }
    ExitCode::SUCCESS
}
