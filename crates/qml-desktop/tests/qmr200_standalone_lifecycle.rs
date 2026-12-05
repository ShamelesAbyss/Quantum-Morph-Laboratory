use qml_serve::{ChatCompletionRequest, ChatMessage, QmlServeClient};
use std::fs::{self, File};
use std::net::{SocketAddr, TcpListener};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::AtomicBool;
use std::thread;
use std::time::{Duration, Instant};

/// Proves the detached QMR-200 service survives its native desktop launcher exiting.
/// Run only after verifying at least 12 GiB free RAM and closing other model workloads:
/// `cargo test -p qml-desktop --test qmr200_standalone_lifecycle -- --ignored --nocapture`.
#[test]
#[ignore = "loads the local multi-gigabyte QMR-200 artifact in a child process"]
fn standalone_qmr200_survives_launcher_exit_and_stops_gracefully() {
    let preflight_gib = std::env::var("QML_QMR200_LIFECYCLE_FREE_RAM_GIB")
        .expect("set QML_QMR200_LIFECYCLE_FREE_RAM_GIB after measuring free RAM");
    let preflight_gib: f64 = preflight_gib
        .parse()
        .expect("the free-RAM preflight value must be numeric GiB");
    assert!(
        preflight_gib >= 12.0,
        "QMR-200 lifecycle run requires an explicitly measured >=12 GiB free-RAM preflight"
    );
    let qmf = required_path("QML_QMR200_QMF");
    let config = required_path("QML_QMR200_CONFIG");
    let tokenizer = required_path("QML_QMR200_TOKENIZER");
    for path in [&qmf, &config, &tokenizer] {
        assert!(
            path.is_file(),
            "real-model input is missing: {}",
            path.display()
        );
    }

    let port = unused_loopback_port();
    let stderr_path = std::env::temp_dir().join(format!(
        "qml-detached-launcher-{}-{port}.stderr",
        std::process::id()
    ));
    let stderr_file = File::create(&stderr_path)
        .unwrap_or_else(|error| panic!("cannot create launcher diagnostic file: {error}"));
    let mut launcher = Command::new(env!("CARGO_BIN_EXE_qml-desktop"))
        .arg("--qml-detach-serve")
        .arg("--qmf")
        .arg(&qmf)
        .arg("--config")
        .arg(&config)
        .arg("--tokenizer")
        .arg(&tokenizer)
        .arg("--model-id")
        .arg("qmr200-standalone-lifecycle")
        .arg("--port")
        .arg(port.to_string())
        .arg("--backend")
        .arg("cpu")
        .stdout(Stdio::null())
        .stderr(Stdio::from(stderr_file))
        .spawn()
        .expect("native desktop launcher should start");
    let launcher_deadline = Instant::now() + Duration::from_secs(30);
    let launcher_status = loop {
        if let Some(status) = launcher
            .try_wait()
            .expect("could not check detached launcher status")
        {
            break status;
        }
        if Instant::now() >= launcher_deadline {
            let _ = launcher.kill();
            let _ = launcher.wait();
            let diagnostic = fs::read_to_string(&stderr_path).unwrap_or_default();
            panic!("detached launcher did not exit within 30 seconds; diagnostics: {diagnostic}");
        }
        thread::sleep(Duration::from_millis(50));
    };
    let diagnostic = fs::read_to_string(&stderr_path).unwrap_or_default();
    assert!(
        launcher_status.success(),
        "detached launcher failed with {launcher_status}: {diagnostic}"
    );
    let pid = diagnostic
        .split("child PID ")
        .nth(1)
        .and_then(|tail| tail.split('.').next())
        .and_then(|value| value.trim().parse::<u32>().ok())
        .expect("launcher must report the detached child PID");
    eprintln!(
        "Detached child PID {pid}; launcher exited with {launcher_status}; QMF={} bytes; config={} bytes; tokenizer={} bytes; port={port}.",
        fs::metadata(&qmf).unwrap().len(),
        fs::metadata(&config).unwrap().len(),
        fs::metadata(&tokenizer).unwrap().len(),
    );

    let address = SocketAddr::from(([127, 0, 0, 1], port));
    let client = QmlServeClient::new(address).expect("loopback-only client should initialize");
    let mut child_service = ChildServiceGuard::new(client, pid);
    let load_deadline = Instant::now() + Duration::from_secs(30 * 60);
    let mut health = Err("service did not become ready before the 30-minute deadline".to_owned());
    while Instant::now() < load_deadline {
        match child_service.client().health() {
            Ok(model) => {
                health = Ok(model);
                break;
            }
            Err(error) => {
                health = Err(error);
                if !process_exists(pid) {
                    break;
                }
                thread::sleep(Duration::from_secs(2));
            }
        }
    }
    let model = health.unwrap_or_else(|error| {
        panic!(
            "standalone child exited or failed before /health: {error}; child log: {}",
            child_log_path().display()
        )
    });
    assert_eq!(model, "qmr200-standalone-lifecycle");
    eprintln!("Standalone /health succeeded after launcher exit: model={model}.");

    let request = ChatCompletionRequest {
        model: Some("qmr200-standalone-lifecycle".into()),
        messages: vec![ChatMessage {
            role: "user".into(),
            content: "Reply with a short greeting.".into(),
        }],
        prompt: None,
        system_prompt: None,
        max_tokens: Some(8),
        temperature: Some(0.0),
        seed: None,
        stream: Some(true),
    };
    let chat_started = Instant::now();
    let mut streamed_text = String::new();
    let chat = child_service
        .client()
        .stream_chat(&request, &AtomicBool::new(false), |chunk| {
            streamed_text.push_str(chunk);
            true
        })
        .unwrap_or_else(|error| panic!("detached-child streamed chat failed: {error}"));
    let chat_seconds = chat_started.elapsed().as_secs_f64();
    assert!(
        !chat.content.trim().is_empty(),
        "detached-child chat returned no text"
    );
    assert_eq!(
        chat.content, streamed_text,
        "streamed and assembled text differ"
    );
    assert!(
        chat.metrics.is_object(),
        "native Q-Core metrics were not returned"
    );
    eprintln!("Detached-child chat elapsed seconds: {chat_seconds:.3}.");
    eprintln!("Unedited detached-child assistant text: {:?}", chat.content);
    eprintln!("Unedited detached-child Q-Core metrics: {}", chat.metrics);

    child_service
        .shutdown_and_wait()
        .expect("loopback graceful shutdown should stop the child within 20 seconds");
    eprintln!("Standalone child exited cleanly after loopback /shutdown.");
    let _ = fs::remove_file(stderr_path);
}

struct ChildServiceGuard {
    client: QmlServeClient,
    pid: u32,
    stopped: bool,
}

impl ChildServiceGuard {
    fn new(client: QmlServeClient, pid: u32) -> Self {
        Self {
            client,
            pid,
            stopped: false,
        }
    }

    fn client(&self) -> &QmlServeClient {
        &self.client
    }

    fn shutdown_and_wait(&mut self) -> Result<(), String> {
        self.client.shutdown()?;
        let stop_deadline = Instant::now() + Duration::from_secs(20);
        while Instant::now() < stop_deadline
            && (self.client.health().is_ok() || process_exists(self.pid))
        {
            thread::sleep(Duration::from_millis(250));
        }
        if self.client.health().is_ok() || process_exists(self.pid) {
            return Err(format!(
                "service child PID {} remained alive after graceful shutdown",
                self.pid
            ));
        }
        self.stopped = true;
        Ok(())
    }
}

impl Drop for ChildServiceGuard {
    fn drop(&mut self) {
        if self.stopped {
            return;
        }
        let _ = self.client.shutdown();
        let stop_deadline = Instant::now() + Duration::from_secs(20);
        while Instant::now() < stop_deadline
            && (self.client.health().is_ok() || process_exists(self.pid))
        {
            thread::sleep(Duration::from_millis(250));
        }
    }
}

fn required_path(name: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("set {name}")))
}

fn unused_loopback_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("ephemeral loopback bind");
    listener.local_addr().expect("ephemeral address").port()
}

fn process_exists(pid: u32) -> bool {
    #[cfg(windows)]
    {
        let output = Command::new("tasklist")
            .args(["/FI", &format!("PID eq {pid}"), "/FO", "CSV", "/NH"])
            .output();
        output.is_ok_and(|output| {
            String::from_utf8_lossy(&output.stdout).contains(&format!("\"{pid}\""))
        })
    }
    #[cfg(unix)]
    {
        Command::new("kill")
            .arg("-0")
            .arg(pid.to_string())
            .status()
            .is_ok_and(|status| status.success())
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = pid;
        false
    }
}

fn child_log_path() -> PathBuf {
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        PathBuf::from(local)
            .join("QuantumMorphLaboratory")
            .join("logs")
            .join("qml-serve-child.log")
    } else if let Some(home) = std::env::var_os("HOME") {
        PathBuf::from(home)
            .join(".quantum_morph_laboratory")
            .join("logs")
            .join("qml-serve-child.log")
    } else {
        PathBuf::from(".qml-desktop-data/logs/qml-serve-child.log")
    }
}
