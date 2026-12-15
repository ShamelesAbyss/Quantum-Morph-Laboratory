//! Concurrent, Loopback-Only QML Serve Daemon (OpenAI + Ollama Compatible).
//!
//! Decouples the non-blocking control plane (`/health`, `/status`, `/api/version`,
//! `/api/tags`, `/api/ps`, `/api/show`, `/v1/models`, `/cancel`) from the serialized,
//! bounded-queue Q-Core inference worker so health probes and cancellation stay instant
//! even during heavy multi-billion-parameter prefill or decode.

use crate::registry::{ModelRegistry, RegisteredModel, default_app_data_dir};
use crate::service::{
    ChatCompletionRequest, ChatCompletionResponse, ChatMessage, CoreInferenceService,
    TextCompletionRequest, TextCompletionResponse, next_completion_id,
};
use qml_runtime::{KvCacheMode, QCoreBackend};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const DEFAULT_SERVE_PORT: u16 = 11435;
const MAX_HEADER_BYTES: usize = 16 * 1024;
const MAX_REQUEST_BODY_BYTES: usize = 2 * 1024 * 1024;
const SSE_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(15);
const MAX_CONCURRENT_CONNECTIONS: usize = 32;
const INFERENCE_QUEUE_CAPACITY: usize = 8;

/// Persistent runtime metadata written for single-instance discovery by CLI & Desktop.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DaemonDiscoveryInfo {
    pub pid: u32,
    pub addr: String,
    pub port: u16,
    pub version: String,
    pub token_file: Option<PathBuf>,
    pub started_unix: u64,
}

/// Instant non-blocking snapshot of loaded model residency & daemon telemetry.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LoadedModelSnapshot {
    pub model_id: String,
    pub backend: String,
    pub gpu_adapter: Option<String>,
    pub fallback_reason: Option<String>,
    pub vram_weight_bytes: u64,
    pub kv_vram_bytes: u64,
    pub kv_cache_mode: String,
    pub context_limit: usize,
    pub loaded_unix: u64,
    pub last_used_unix: u64,
}

/// Complete daemon status returned by `GET /status` and `GET /health`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DaemonStatusSnapshot {
    pub status: String,
    pub version: String,
    pub pid: u32,
    pub addr: String,
    pub uptime_secs: u64,
    pub model: Option<String>,
    pub loaded: Option<LoadedModelSnapshot>,
    pub generating: bool,
    pub active_request_id: Option<String>,
    pub queued_requests: usize,
    pub active_connections: usize,
    pub total_requests: u64,
    pub total_tokens_generated: u64,
    pub auth_required_for_management: bool,
}

/// Configuration for starting a standalone or embedded QML Serve daemon.
#[derive(Debug, Clone)]
pub struct DaemonOptions {
    pub bind_addr: SocketAddr,
    pub app_data_dir: PathBuf,
    pub default_backend: QCoreBackend,
    pub default_kv_mode: KvCacheMode,
    pub idle_unload_secs: Option<u64>,
    pub require_management_token: bool,
    pub write_discovery_file: bool,
}

impl Default for DaemonOptions {
    fn default() -> Self {
        Self {
            bind_addr: SocketAddr::from(([127, 0, 0, 1], DEFAULT_SERVE_PORT)),
            app_data_dir: default_app_data_dir(),
            default_backend: QCoreBackend::Auto,
            default_kv_mode: KvCacheMode::Int8,
            idle_unload_secs: Some(900),
            require_management_token: true,
            write_discovery_file: true,
        }
    }
}

enum StreamDelta {
    Text(String),
    DoneChat(Result<ChatCompletionResponse, String>),
    DoneText(Result<TextCompletionResponse, String>),
}

enum InferenceJob {
    Chat {
        request_id: String,
        request: ChatCompletionRequest,
        cancel: Arc<AtomicBool>,
        delta_tx: mpsc::SyncSender<StreamDelta>,
    },
    Text {
        request_id: String,
        request: TextCompletionRequest,
        cancel: Arc<AtomicBool>,
        delta_tx: mpsc::SyncSender<StreamDelta>,
    },
    Load {
        model_id: String,
        qmf_path: PathBuf,
        config_path: PathBuf,
        tokenizer_path: PathBuf,
        backend: QCoreBackend,
        kv_mode: KvCacheMode,
        reply_tx: mpsc::Sender<Result<LoadedModelSnapshot, String>>,
    },
    Unload {
        model_filter: Option<String>,
        reply_tx: mpsc::Sender<Result<bool, String>>,
    },
    Shutdown,
}

struct ControlState {
    addr: SocketAddr,
    started: Instant,
    app_data_dir: PathBuf,
    default_backend: QCoreBackend,
    default_kv_mode: KvCacheMode,
    management_token: Option<String>,
    loaded: RwLock<Option<LoadedModelSnapshot>>,
    active_request_id: RwLock<Option<String>>,
    active_cancel: RwLock<Option<Arc<AtomicBool>>>,
    per_request_cancel: Mutex<HashMap<String, Arc<AtomicBool>>>,
    generating: AtomicBool,
    queued_requests: AtomicUsize,
    active_connections: AtomicUsize,
    total_requests: AtomicU64,
    total_tokens_generated: AtomicU64,
    shutdown: AtomicBool,
}

impl ControlState {
    fn snapshot(&self) -> DaemonStatusSnapshot {
        let loaded = self.loaded.read().ok().and_then(|g| g.clone());
        let active_request_id = self.active_request_id.read().ok().and_then(|g| g.clone());
        DaemonStatusSnapshot {
            status: if self.shutdown.load(Ordering::SeqCst) {
                "shutting_down".to_owned()
            } else {
                "ok".to_owned()
            },
            version: env!("CARGO_PKG_VERSION").to_owned(),
            pid: std::process::id(),
            addr: self.addr.to_string(),
            uptime_secs: self.started.elapsed().as_secs(),
            model: loaded.as_ref().map(|m| m.model_id.clone()),
            loaded,
            generating: self.generating.load(Ordering::SeqCst),
            active_request_id,
            queued_requests: self.queued_requests.load(Ordering::SeqCst),
            active_connections: self.active_connections.load(Ordering::SeqCst),
            total_requests: self.total_requests.load(Ordering::SeqCst),
            total_tokens_generated: self.total_tokens_generated.load(Ordering::SeqCst),
            auth_required_for_management: self.management_token.is_some(),
        }
    }

    fn cancel_active_or(&self, request_id: Option<&str>) -> bool {
        if let Some(id) = request_id
            && let Ok(map) = self.per_request_cancel.lock()
            && let Some(flag) = map.get(id)
        {
            flag.store(true, Ordering::SeqCst);
            return true;
        }
        if let Ok(guard) = self.active_cancel.read()
            && let Some(flag) = guard.as_ref()
        {
            flag.store(true, Ordering::SeqCst);
            return true;
        }
        false
    }

    fn cancel_all(&self) {
        if let Ok(guard) = self.active_cancel.read()
            && let Some(flag) = guard.as_ref()
        {
            flag.store(true, Ordering::SeqCst);
        }
        if let Ok(map) = self.per_request_cancel.lock() {
            for flag in map.values() {
                flag.store(true, Ordering::SeqCst);
            }
        }
    }

    fn verify_management_auth(&self, token_header: Option<&str>) -> bool {
        let Some(expected) = self.management_token.as_deref() else {
            return true;
        };
        let Some(supplied) = token_header else {
            return false;
        };
        let supplied = supplied
            .strip_prefix("Bearer ")
            .or_else(|| supplied.strip_prefix("bearer "))
            .unwrap_or(supplied)
            .trim();
        constant_time_eq(expected.as_bytes(), supplied.as_bytes())
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Handle for a running loopback QML Serve daemon.
pub struct ServeHandle {
    addr: SocketAddr,
    control: Arc<ControlState>,
    job_tx: SyncSender<InferenceJob>,
    management_token: Option<String>,
    discovery_path: Option<PathBuf>,
    token_path: Option<PathBuf>,
    listener_worker: Option<JoinHandle<()>>,
    inference_worker: Option<JoinHandle<()>>,
}

impl ServeHandle {
    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn management_token(&self) -> Option<&str> {
        self.management_token.as_deref()
    }

    pub fn is_running(&self) -> bool {
        !self.control.shutdown.load(Ordering::SeqCst)
    }

    pub fn status(&self) -> DaemonStatusSnapshot {
        self.control.snapshot()
    }

    /// Stop accepting requests, cancel any in-flight generation, and join workers cleanly.
    pub fn shutdown(mut self) {
        self.signal_stop();
        if let Some(w) = self.listener_worker.take() {
            let _ = w.join();
        }
        if let Some(w) = self.inference_worker.take() {
            let _ = w.join();
        }
        self.cleanup_runtime_files();
    }

    /// Block until a loopback `/shutdown` request or fatal listener failure stops the service.
    pub fn wait(mut self) {
        while self.is_running() {
            thread::sleep(Duration::from_millis(50));
        }
        self.signal_stop();
        if let Some(w) = self.listener_worker.take() {
            let _ = w.join();
        }
        if let Some(w) = self.inference_worker.take() {
            let _ = w.join();
        }
        self.cleanup_runtime_files();
    }

    fn signal_stop(&self) {
        self.control.shutdown.store(true, Ordering::SeqCst);
        self.control.cancel_all();
        let _ = self.job_tx.try_send(InferenceJob::Shutdown);
    }

    fn cleanup_runtime_files(&self) {
        if let Some(p) = &self.discovery_path {
            // Only remove if it still points to our PID so we never clobber a newer daemon.
            if let Ok(bytes) = fs::read(p)
                && let Ok(info) = serde_json::from_slice::<DaemonDiscoveryInfo>(&bytes)
                && info.pid == std::process::id()
            {
                let _ = fs::remove_file(p);
            }
        }
        if let Some(p) = &self.token_path {
            let _ = fs::remove_file(p);
        }
    }
}

impl Drop for ServeHandle {
    fn drop(&mut self) {
        self.signal_stop();
        self.cleanup_runtime_files();
    }
}

/// Read the active standalone daemon discovery file, if one exists.
pub fn read_daemon_discovery(app_data_dir: &Path) -> Option<DaemonDiscoveryInfo> {
    let path = app_data_dir.join("serve").join("daemon.json");
    let bytes = fs::read(path).ok()?;
    serde_json::from_slice(&bytes).ok()
}

/// Read the local daemon management token (if present on disk).
pub fn read_daemon_token(app_data_dir: &Path) -> Option<String> {
    let path = app_data_dir.join("serve").join("token");
    fs::read_to_string(path)
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

/// Backward-compatible embedded server entry point sharing an already-loaded `CoreInferenceService`.
/// Non-loopback binds are strictly rejected.
pub fn start_loopback_server(
    service: Arc<Mutex<CoreInferenceService>>,
    bind_addr: SocketAddr,
) -> Result<ServeHandle, String> {
    let options = DaemonOptions {
        bind_addr,
        app_data_dir: default_app_data_dir(),
        default_backend: QCoreBackend::Auto,
        default_kv_mode: KvCacheMode::Int8,
        idle_unload_secs: None,
        require_management_token: false,
        write_discovery_file: false,
    };
    start_daemon_inner(Some(service), options)
}

/// Start a full concurrent standalone QML Serve daemon (with optional preloaded service).
pub fn start_daemon(
    initial_service: Option<CoreInferenceService>,
    options: DaemonOptions,
) -> Result<ServeHandle, String> {
    let wrapped = initial_service.map(|s| Arc::new(Mutex::new(s)));
    start_daemon_inner(wrapped, options)
}

fn start_daemon_inner(
    initial_service: Option<Arc<Mutex<CoreInferenceService>>>,
    options: DaemonOptions,
) -> Result<ServeHandle, String> {
    validate_loopback_bind(options.bind_addr)?;
    let listener = TcpListener::bind(options.bind_addr)
        .map_err(|err| format!("cannot bind loopback QML Serve listener: {err}"))?;
    listener
        .set_nonblocking(true)
        .map_err(|err| format!("cannot configure QML Serve listener: {err}"))?;
    let addr = listener
        .local_addr()
        .map_err(|err| format!("cannot determine QML Serve address: {err}"))?;
    if !addr.ip().is_loopback() {
        return Err("operating system returned a non-loopback bind address".into());
    }

    let (management_token, token_path) = if options.require_management_token {
        let tok = generate_management_token();
        let tp = write_token_file(&options.app_data_dir, &tok)?;
        (Some(tok), Some(tp))
    } else {
        (None, None)
    };

    let initial_snapshot = initial_service
        .as_ref()
        .and_then(|arc| arc.lock().ok().map(|svc| snapshot_from_service(&svc)));

    let control = Arc::new(ControlState {
        addr,
        started: Instant::now(),
        app_data_dir: options.app_data_dir.clone(),
        default_backend: options.default_backend,
        default_kv_mode: options.default_kv_mode,
        management_token: management_token.clone(),
        loaded: RwLock::new(initial_snapshot),
        active_request_id: RwLock::new(None),
        active_cancel: RwLock::new(None),
        per_request_cancel: Mutex::new(HashMap::new()),
        generating: AtomicBool::new(false),
        queued_requests: AtomicUsize::new(0),
        active_connections: AtomicUsize::new(0),
        total_requests: AtomicU64::new(0),
        total_tokens_generated: AtomicU64::new(0),
        shutdown: AtomicBool::new(false),
    });

    let discovery_path = if options.write_discovery_file {
        let info = DaemonDiscoveryInfo {
            pid: std::process::id(),
            addr: addr.to_string(),
            port: addr.port(),
            version: env!("CARGO_PKG_VERSION").to_owned(),
            token_file: token_path.clone(),
            started_unix: now_unix(),
        };
        Some(write_discovery_file(&options.app_data_dir, &info)?)
    } else {
        None
    };

    let (job_tx, job_rx) = mpsc::sync_channel::<InferenceJob>(INFERENCE_QUEUE_CAPACITY);

    let inf_control = Arc::clone(&control);
    let idle_unload = options.idle_unload_secs.map(Duration::from_secs);
    let inference_worker = thread::Builder::new()
        .name("qml-serve-inference".into())
        .spawn(move || {
            run_inference_worker(initial_service, job_rx, inf_control, idle_unload);
        })
        .map_err(|err| format!("cannot spawn QML Serve inference worker: {err}"))?;

    let list_control = Arc::clone(&control);
    let list_tx = job_tx.clone();
    let listener_worker = thread::Builder::new()
        .name("qml-serve-listener".into())
        .spawn(move || {
            while !list_control.shutdown.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((mut stream, peer)) => {
                        if !peer.ip().is_loopback() {
                            continue;
                        }
                        let active = list_control
                            .active_connections
                            .fetch_add(1, Ordering::SeqCst)
                            + 1;
                        if active > MAX_CONCURRENT_CONNECTIONS {
                            list_control
                                .active_connections
                                .fetch_sub(1, Ordering::SeqCst);
                            let mut s = stream;
                            let _ = write_json_error(
                                &mut s,
                                503,
                                "QML Serve concurrent connection limit reached",
                            );
                            continue;
                        }
                        let conn_control = Arc::clone(&list_control);
                        let conn_tx = list_tx.clone();
                        let spawned =
                            thread::Builder::new()
                                .name("qml-serve-conn".into())
                                .spawn(move || {
                                    // On Windows, accepted sockets inherit non-blocking mode from the listener.
                                    let _ = stream.set_nonblocking(false);
                                    let _ = stream.set_read_timeout(Some(Duration::from_secs(15)));
                                    let _ =
                                        stream.set_write_timeout(Some(Duration::from_secs(120)));
                                    let _ = handle_connection(
                                        &mut stream,
                                        addr,
                                        &conn_control,
                                        &conn_tx,
                                    );
                                    let _ = stream.flush();
                                    let _ = stream.shutdown(std::net::Shutdown::Write);
                                    conn_control
                                        .active_connections
                                        .fetch_sub(1, Ordering::SeqCst);
                                });
                        if spawned.is_err() {
                            list_control
                                .active_connections
                                .fetch_sub(1, Ordering::SeqCst);
                        }
                    }
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
            list_control.shutdown.store(true, Ordering::SeqCst);
            list_control.cancel_all();
            let _ = list_tx.try_send(InferenceJob::Shutdown);
        })
        .map_err(|err| format!("cannot start QML Serve listener: {err}"))?;

    Ok(ServeHandle {
        addr,
        control,
        job_tx,
        management_token,
        discovery_path,
        token_path,
        listener_worker: Some(listener_worker),
        inference_worker: Some(inference_worker),
    })
}

fn run_inference_worker(
    mut active_service: Option<Arc<Mutex<CoreInferenceService>>>,
    job_rx: mpsc::Receiver<InferenceJob>,
    control: Arc<ControlState>,
    idle_unload: Option<Duration>,
) {
    let mut last_activity = Instant::now();
    let poll_interval = Duration::from_secs(1);

    loop {
        if control.shutdown.load(Ordering::SeqCst) {
            break;
        }
        let job = match job_rx.recv_timeout(poll_interval) {
            Ok(j) => j,
            Err(RecvTimeoutError::Timeout) => {
                if let Some(limit) = idle_unload
                    && active_service.is_some()
                    && last_activity.elapsed() >= limit
                {
                    active_service = None;
                    if let Ok(mut g) = control.loaded.write() {
                        *g = None;
                    }
                }
                continue;
            }
            Err(RecvTimeoutError::Disconnected) => break,
        };

        match job {
            InferenceJob::Shutdown => break,
            InferenceJob::Unload {
                model_filter,
                reply_tx,
            } => {
                let matches = match (model_filter.as_deref(), active_service.as_ref()) {
                    (_, None) => false,
                    (None, Some(_)) => true,
                    (Some(target), Some(svc)) => svc
                        .lock()
                        .ok()
                        .is_some_and(|s| s.model_id().eq_ignore_ascii_case(target)),
                };
                if matches {
                    active_service = None;
                    if let Ok(mut g) = control.loaded.write() {
                        *g = None;
                    }
                }
                let _ = reply_tx.send(Ok(matches));
            }
            InferenceJob::Load {
                model_id,
                qmf_path,
                config_path,
                tokenizer_path,
                backend,
                kv_mode,
                reply_tx,
            } => {
                // Release prior residency first so VRAM/RAM never spikes to 2x.
                active_service = None;
                if let Ok(mut g) = control.loaded.write() {
                    *g = None;
                }
                let reg = ModelRegistry::load_default();
                let opts = qml_runtime::QCoreLoadOptions {
                    context_limit_override: reg.config.context_limit_override,
                    vram_budget_bytes: None,
                    ..qml_runtime::QCoreLoadOptions::default()
                };
                match CoreInferenceService::load_with_options(
                    model_id,
                    qmf_path,
                    config_path,
                    tokenizer_path,
                    backend,
                    kv_mode,
                    opts,
                ) {
                    Ok(svc) => {
                        let snap = snapshot_from_service(&svc);
                        active_service = Some(Arc::new(Mutex::new(svc)));
                        if let Ok(mut g) = control.loaded.write() {
                            *g = Some(snap.clone());
                        }
                        last_activity = Instant::now();
                        let _ = reply_tx.send(Ok(snap));
                    }
                    Err(err) => {
                        let _ = reply_tx.send(Err(err));
                    }
                }
            }
            InferenceJob::Chat {
                request_id,
                request,
                cancel,
                delta_tx,
            } => {
                control.queued_requests.fetch_sub(1, Ordering::SeqCst);
                if cancel.load(Ordering::SeqCst) || control.shutdown.load(Ordering::SeqCst) {
                    let _ = delta_tx.send(StreamDelta::DoneChat(Err(
                        "request cancelled before execution".into(),
                    )));
                    continue;
                }
                // Auto-load from Q-Hub registry if a different registered model was requested.
                if let Err(err) = ensure_requested_model_loaded(
                    &mut active_service,
                    request.model.as_deref(),
                    &control,
                ) {
                    let _ = delta_tx.send(StreamDelta::DoneChat(Err(err)));
                    continue;
                }
                let Some(svc_arc) = active_service.as_ref() else {
                    let _ = delta_tx.send(StreamDelta::DoneChat(Err(
                        "no model is loaded; load a model or pass a registered Q-Hub model ID"
                            .into(),
                    )));
                    continue;
                };
                begin_generation_tracking(&control, &request_id, &cancel);
                let result = match svc_arc.lock() {
                    Ok(svc) => svc.generate_chat_cancellable(
                        &request,
                        request_id.clone(),
                        &cancel,
                        |chunk| {
                            if cancel.load(Ordering::SeqCst)
                                || control.shutdown.load(Ordering::SeqCst)
                            {
                                return false;
                            }
                            delta_tx.send(StreamDelta::Text(chunk.to_owned())).is_ok()
                        },
                    ),
                    Err(_) => Err("inference service lock is poisoned".into()),
                };
                if let Ok(ref resp) = result {
                    control
                        .total_tokens_generated
                        .fetch_add(resp.usage.completion_tokens as u64, Ordering::SeqCst);
                    if let Ok(svc) = svc_arc.lock()
                        && let Ok(mut g) = control.loaded.write()
                    {
                        *g = Some(snapshot_from_service(&svc));
                    }
                }
                end_generation_tracking(&control, &request_id);
                last_activity = Instant::now();
                let _ = delta_tx.send(StreamDelta::DoneChat(result));
            }
            InferenceJob::Text {
                request_id,
                request,
                cancel,
                delta_tx,
            } => {
                control.queued_requests.fetch_sub(1, Ordering::SeqCst);
                if cancel.load(Ordering::SeqCst) || control.shutdown.load(Ordering::SeqCst) {
                    let _ = delta_tx.send(StreamDelta::DoneText(Err(
                        "request cancelled before execution".into(),
                    )));
                    continue;
                }
                if let Err(err) = ensure_requested_model_loaded(
                    &mut active_service,
                    request.model.as_deref(),
                    &control,
                ) {
                    let _ = delta_tx.send(StreamDelta::DoneText(Err(err)));
                    continue;
                }
                let Some(svc_arc) = active_service.as_ref() else {
                    let _ = delta_tx.send(StreamDelta::DoneText(Err(
                        "no model is loaded; load a model or pass a registered Q-Hub model ID"
                            .into(),
                    )));
                    continue;
                };
                begin_generation_tracking(&control, &request_id, &cancel);
                let result = match svc_arc.lock() {
                    Ok(svc) => svc.generate_completion_cancellable(
                        &request,
                        request_id.clone(),
                        &cancel,
                        |chunk| {
                            if cancel.load(Ordering::SeqCst)
                                || control.shutdown.load(Ordering::SeqCst)
                            {
                                return false;
                            }
                            delta_tx.send(StreamDelta::Text(chunk.to_owned())).is_ok()
                        },
                    ),
                    Err(_) => Err("inference service lock is poisoned".into()),
                };
                if let Ok(ref resp) = result {
                    control
                        .total_tokens_generated
                        .fetch_add(resp.usage.completion_tokens as u64, Ordering::SeqCst);
                    if let Ok(svc) = svc_arc.lock()
                        && let Ok(mut g) = control.loaded.write()
                    {
                        *g = Some(snapshot_from_service(&svc));
                    }
                }
                end_generation_tracking(&control, &request_id);
                last_activity = Instant::now();
                let _ = delta_tx.send(StreamDelta::DoneText(result));
            }
        }
    }
    drop(active_service);
    if let Ok(mut g) = control.loaded.write() {
        *g = None;
    }
}

fn ensure_requested_model_loaded(
    active_service: &mut Option<Arc<Mutex<CoreInferenceService>>>,
    requested_model: Option<&str>,
    control: &ControlState,
) -> Result<(), String> {
    let Some(req) = requested_model.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(());
    };
    if req == "default" {
        return Ok(());
    }
    if let Some(svc_arc) = active_service.as_ref()
        && let Ok(svc) = svc_arc.lock()
        && svc.model_id() == req
    {
        return Ok(());
    }
    let reg = ModelRegistry::load_from(&control.app_data_dir);
    let Some(entry) = reg.find(req) else {
        // Let CoreInferenceService produce its clear mismatch error if a model is already loaded.
        if active_service.is_some() {
            return Ok(());
        }
        return Err(format!(
            "model '{req}' is not loaded and not registered in Q-Hub; run `qml pull` or `qml import` first"
        ));
    };
    // Release prior residency before loading replacement model.
    *active_service = None;
    if let Ok(mut g) = control.loaded.write() {
        *g = None;
    }
    let svc = CoreInferenceService::load_with_kv_mode(
        entry.id.clone(),
        &entry.qmf_path,
        &entry.config_path,
        &entry.tokenizer_path,
        control.default_backend,
        control.default_kv_mode,
    )?;
    let snap = snapshot_from_service(&svc);
    *active_service = Some(Arc::new(Mutex::new(svc)));
    if let Ok(mut g) = control.loaded.write() {
        *g = Some(snap);
    }
    Ok(())
}

fn begin_generation_tracking(control: &ControlState, request_id: &str, cancel: &Arc<AtomicBool>) {
    control.generating.store(true, Ordering::SeqCst);
    control.total_requests.fetch_add(1, Ordering::SeqCst);
    if let Ok(mut g) = control.active_request_id.write() {
        *g = Some(request_id.to_owned());
    }
    if let Ok(mut g) = control.active_cancel.write() {
        *g = Some(Arc::clone(cancel));
    }
    if let Ok(mut map) = control.per_request_cancel.lock() {
        map.insert(request_id.to_owned(), Arc::clone(cancel));
    }
}

fn end_generation_tracking(control: &ControlState, request_id: &str) {
    control.generating.store(false, Ordering::SeqCst);
    if let Ok(mut g) = control.active_request_id.write() {
        *g = None;
    }
    if let Ok(mut g) = control.active_cancel.write() {
        *g = None;
    }
    if let Ok(mut map) = control.per_request_cancel.lock() {
        map.remove(request_id);
    }
}

fn snapshot_from_service(svc: &CoreInferenceService) -> LoadedModelSnapshot {
    let b = svc.backend();
    let now = now_unix();
    LoadedModelSnapshot {
        model_id: svc.model_id().to_owned(),
        backend: b.backend.clone(),
        gpu_adapter: b.gpu_adapter.clone(),
        fallback_reason: b.fallback_reason.clone(),
        vram_weight_bytes: b.vram_weight_bytes,
        kv_vram_bytes: svc.kv_vram_bytes(),
        kv_cache_mode: svc.kv_cache_mode_label().to_owned(),
        context_limit: svc.context_limit(),
        loaded_unix: now,
        last_used_unix: now,
    }
}

pub fn validate_loopback_bind(bind_addr: SocketAddr) -> Result<(), String> {
    if bind_addr.ip().is_loopback() {
        Ok(())
    } else {
        Err("QML Serve only accepts an explicit loopback bind address".into())
    }
}

#[derive(Debug)]
struct HttpRequest {
    method: String,
    path: String,
    host: String,
    content_type: Option<String>,
    authorization: Option<String>,
    qml_token: Option<String>,
    body: Vec<u8>,
}

#[derive(Debug)]
struct HttpError {
    status: u16,
    message: String,
}

impl HttpError {
    fn new(status: u16, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }
}

fn handle_connection(
    stream: &mut TcpStream,
    local_addr: SocketAddr,
    control: &Arc<ControlState>,
    job_tx: &SyncSender<InferenceJob>,
) -> io::Result<()> {
    let request = match read_request(stream) {
        Ok(request) => request,
        Err(error) => return write_json_error(stream, error.status, &error.message),
    };
    if !request_host_is_local(&request.host, local_addr.port()) {
        return write_json_error(stream, 403, "Host header is not an admitted loopback host");
    }
    let path_only = request
        .path
        .split('?')
        .next()
        .unwrap_or(request.path.as_str());
    let auth_header = request
        .qml_token
        .as_deref()
        .or(request.authorization.as_deref());

    match (request.method.as_str(), path_only) {
        // --- Instant Non-Blocking Control & Discovery Plane ---
        ("GET", "/health") => {
            let snap = control.snapshot();
            write_json(
                stream,
                200,
                &json!({
                    "status": snap.status,
                    "version": snap.version,
                    "model": snap.model.unwrap_or_default(),
                    "loaded": snap.loaded,
                    "generating": snap.generating,
                    "queued_requests": snap.queued_requests,
                }),
            )
        }
        ("GET", "/status") => write_json(stream, 200, &control.snapshot()),
        ("GET", "/api/version") => {
            write_json(stream, 200, &json!({"version": env!("CARGO_PKG_VERSION")}))
        }
        ("GET", "/v1/models") => handle_openai_models(stream, control),
        ("GET", "/api/tags") => handle_ollama_tags(stream, control),
        ("GET", "/api/ps") => handle_ollama_ps(stream, control),
        ("POST", "/api/show") => handle_ollama_show(stream, &request, control),

        // --- Management Operations (Protected by Loopback Auth Token when Standalone) ---
        ("POST", "/cancel") => {
            if !control.verify_management_auth(auth_header) {
                return write_json_error(stream, 401, "missing or invalid QML management token");
            }
            let req_id: Option<String> = if request.body.is_empty() {
                None
            } else {
                serde_json::from_slice::<Value>(&request.body)
                    .ok()
                    .and_then(|v| {
                        v.get("request_id")
                            .and_then(Value::as_str)
                            .map(str::to_owned)
                    })
            };
            let cancelled = control.cancel_active_or(req_id.as_deref());
            write_json(stream, 200, &json!({"cancelled": cancelled}))
        }
        ("POST", "/shutdown") => {
            if !control.verify_management_auth(auth_header) {
                return write_json_error(stream, 401, "missing or invalid QML management token");
            }
            if !request.body.is_empty() {
                return write_json_error(stream, 400, "shutdown request body must be empty");
            }
            control.shutdown.store(true, Ordering::SeqCst);
            control.cancel_all();
            let _ = job_tx.try_send(InferenceJob::Shutdown);
            write_json(stream, 202, &json!({"status": "shutting_down"}))
        }
        ("POST", "/api/load") => {
            if !control.verify_management_auth(auth_header) {
                return write_json_error(stream, 401, "missing or invalid QML management token");
            }
            handle_api_load(stream, &request, control, job_tx)
        }
        ("POST", "/api/unload") => {
            if !control.verify_management_auth(auth_header) {
                return write_json_error(stream, 401, "missing or invalid QML management token");
            }
            handle_api_unload(stream, &request, job_tx)
        }

        // --- OpenAI-Compatible Generation Endpoints ---
        ("POST", "/v1/chat/completions") => handle_openai_chat(stream, &request, control, job_tx),
        ("POST", "/v1/completions") => handle_openai_completions(stream, &request, control, job_tx),

        // --- Ollama-Compatible Generation Endpoints ---
        ("POST", "/api/chat") => handle_ollama_chat(stream, &request, control, job_tx),
        ("POST", "/api/generate") => handle_ollama_generate(stream, &request, control, job_tx),

        ("GET", _) | ("POST", _) => write_json_error(stream, 404, "route not found"),
        _ => write_json_error(stream, 405, "method not allowed"),
    }
}

fn handle_openai_models(stream: &mut TcpStream, control: &ControlState) -> io::Result<()> {
    let reg = ModelRegistry::load_from(&control.app_data_dir);
    let loaded = control.loaded.read().ok().and_then(|g| g.clone());
    let mut data = Vec::new();
    let mut seen = Vec::new();
    if let Some(m) = loaded {
        seen.push(m.model_id.clone());
        data.push(json!({
            "id": m.model_id,
            "object": "model",
            "created": m.loaded_unix,
            "owned_by": "local",
            "qml_loaded": true,
            "qml_backend": m.backend,
        }));
    }
    for m in reg.models {
        if !seen.iter().any(|s| s == &m.id) {
            data.push(json!({
                "id": m.id,
                "object": "model",
                "created": m.registered_unix,
                "owned_by": "local",
                "qml_loaded": false,
                "qml_representation": m.representation,
                "qml_bytes": m.qmf_bytes,
            }));
        }
    }
    write_json(stream, 200, &json!({"object": "list", "data": data}))
}

fn ollama_model_entry(m: &RegisteredModel) -> Value {
    json!({
        "name": m.id,
        "model": m.id,
        "modified_at": format_rfc3339_utc(m.registered_unix),
        "size": m.qmf_bytes,
        "digest": m.qmf_sha256.clone().unwrap_or_default(),
        "details": {
            "parent_model": m.source_repo.clone().unwrap_or_default(),
            "format": "qmf-v1",
            "family": m.architecture,
            "families": [m.architecture],
            "parameter_size": format_param_size(m.parameter_count),
            "quantization_level": m.representation,
        }
    })
}

fn handle_ollama_tags(stream: &mut TcpStream, control: &ControlState) -> io::Result<()> {
    let reg = ModelRegistry::load_from(&control.app_data_dir);
    let mut models: Vec<Value> = reg.models.iter().map(ollama_model_entry).collect();
    if let Ok(guard) = control.loaded.read()
        && let Some(loaded) = guard.as_ref()
        && !reg.models.iter().any(|m| m.id == loaded.model_id)
    {
        models.push(json!({
            "name": loaded.model_id,
            "model": loaded.model_id,
            "modified_at": format_rfc3339_utc(loaded.loaded_unix),
            "size": loaded.vram_weight_bytes,
            "digest": "",
            "details": {
                "format": "qmf-v1",
                "family": "qmf",
                "quantization_level": "compressed",
            }
        }));
    }
    write_json(stream, 200, &json!({"models": models}))
}

fn handle_ollama_ps(stream: &mut TcpStream, control: &ControlState) -> io::Result<()> {
    let loaded = control.loaded.read().ok().and_then(|g| g.clone());
    let models = match loaded {
        Some(m) => vec![json!({
            "name": m.model_id,
            "model": m.model_id,
            "size": m.vram_weight_bytes.saturating_add(m.kv_vram_bytes),
            "size_vram": m.vram_weight_bytes.saturating_add(m.kv_vram_bytes),
            "digest": "",
            "details": {
                "format": "qmf-v1",
                "backend": m.backend,
                "kv_cache_mode": m.kv_cache_mode,
                "context_limit": m.context_limit,
            },
            "expires_at": format_rfc3339_utc(m.last_used_unix.saturating_add(900)),
        })],
        None => Vec::new(),
    };
    write_json(stream, 200, &json!({"models": models}))
}

#[derive(Deserialize)]
struct OllamaShowRequest {
    #[serde(alias = "name")]
    model: String,
}

fn handle_ollama_show(
    stream: &mut TcpStream,
    request: &HttpRequest,
    control: &ControlState,
) -> io::Result<()> {
    let parsed: OllamaShowRequest = match serde_json::from_slice(&request.body) {
        Ok(r) => r,
        Err(err) => {
            return write_json_error(stream, 400, &format!("invalid /api/show request: {err}"));
        }
    };
    let reg = ModelRegistry::load_from(&control.app_data_dir);
    if let Some(m) = reg.find(&parsed.model) {
        return write_json(
            stream,
            200,
            &json!({
                "modelfile": format!("FROM {}", m.qmf_path.display()),
                "parameters": format!("num_ctx {}", m.context_limit),
                "template": "ChatML (<|im_start|>role\\ncontent<|im_end|>)",
                "license": m.license.clone().unwrap_or_else(|| "unknown".into()),
                "details": {
                    "parent_model": m.source_repo.clone().unwrap_or_default(),
                    "format": "qmf-v1",
                    "family": m.architecture,
                    "parameter_size": format_param_size(m.parameter_count),
                    "quantization_level": m.representation,
                },
                "model_info": {
                    "general.architecture": m.architecture,
                    "general.parameter_count": m.parameter_count,
                    "qml.bits_per_parameter": m.bits_per_parameter,
                    "qml.qmf_bytes": m.qmf_bytes,
                    "qml.num_layers": m.num_layers,
                    "qml.hidden_size": m.hidden_size,
                    "qml.vocab_size": m.vocab_size,
                    "qml.context_length": m.context_limit,
                }
            }),
        );
    }
    if let Ok(guard) = control.loaded.read()
        && let Some(loaded) = guard.as_ref()
        && loaded.model_id.eq_ignore_ascii_case(&parsed.model)
    {
        return write_json(
            stream,
            200,
            &json!({
                "parameters": format!("num_ctx {}", loaded.context_limit),
                "template": "ChatML (<|im_start|>role\\ncontent<|im_end|>)",
                "details": {
                    "format": "qmf-v1",
                    "backend": loaded.backend,
                    "kv_cache_mode": loaded.kv_cache_mode,
                }
            }),
        );
    }
    write_json_error(
        stream,
        404,
        &format!("model '{}' not found in Q-Hub registry", parsed.model),
    )
}

#[derive(Deserialize)]
struct ApiLoadRequest {
    model: Option<String>,
    qmf_path: Option<PathBuf>,
    config_path: Option<PathBuf>,
    tokenizer_path: Option<PathBuf>,
    backend: Option<String>,
    kv_cache: Option<String>,
}

fn handle_api_load(
    stream: &mut TcpStream,
    request: &HttpRequest,
    control: &ControlState,
    job_tx: &SyncSender<InferenceJob>,
) -> io::Result<()> {
    let req: ApiLoadRequest = match serde_json::from_slice(&request.body) {
        Ok(r) => r,
        Err(err) => return write_json_error(stream, 400, &format!("invalid load JSON: {err}")),
    };
    let (model_id, qmf_path, config_path, tokenizer_path) = if let Some(qmf) = req.qmf_path {
        let cfg = req.config_path.ok_or("config_path required with qmf_path");
        let tok = req
            .tokenizer_path
            .ok_or("tokenizer_path required with qmf_path");
        match (cfg, tok) {
            (Ok(c), Ok(t)) => (req.model.unwrap_or_else(|| "local-qmf".into()), qmf, c, t),
            (Err(e), _) | (_, Err(e)) => return write_json_error(stream, 400, e),
        }
    } else if let Some(name) = req.model {
        let reg = ModelRegistry::load_from(&control.app_data_dir);
        let Some(entry) = reg.find(&name) else {
            return write_json_error(
                stream,
                404,
                &format!("model '{name}' is not registered in Q-Hub"),
            );
        };
        (
            entry.id.clone(),
            entry.qmf_path.clone(),
            entry.config_path.clone(),
            entry.tokenizer_path.clone(),
        )
    } else {
        return write_json_error(stream, 400, "provide either 'model' or 'qmf_path'");
    };

    let backend = match req.backend.as_deref() {
        None | Some("auto") => control.default_backend,
        Some("gpu") | Some("gpu-full") => QCoreBackend::GpuFull,
        Some("gpu-hybrid") => QCoreBackend::GpuHybrid,
        Some("cpu") => QCoreBackend::Cpu,
        Some(other) => {
            return write_json_error(stream, 400, &format!("unknown backend '{other}'"));
        }
    };
    let kv_mode = match req.kv_cache.as_deref() {
        None => control.default_kv_mode,
        Some("int8") => KvCacheMode::Int8,
        Some("fp32") | Some("fp64") | Some("full") => KvCacheMode::Fp64,
        Some(other) => {
            return write_json_error(stream, 400, &format!("unknown kv_cache '{other}'"));
        }
    };

    let (reply_tx, reply_rx) = mpsc::channel();
    match job_tx.try_send(InferenceJob::Load {
        model_id,
        qmf_path,
        config_path,
        tokenizer_path,
        backend,
        kv_mode,
        reply_tx,
    }) {
        Ok(()) => {}
        Err(TrySendError::Full(_)) => {
            return write_json_error(stream, 503, "inference queue is full");
        }
        Err(TrySendError::Disconnected(_)) => {
            return write_json_error(stream, 503, "inference worker is shutting down");
        }
    }
    match reply_rx.recv() {
        Ok(Ok(snap)) => write_json(stream, 200, &snap),
        Ok(Err(err)) => write_json_error(stream, 400, &err),
        Err(_) => write_json_error(stream, 500, "load worker exited unexpectedly"),
    }
}

fn handle_api_unload(
    stream: &mut TcpStream,
    request: &HttpRequest,
    job_tx: &SyncSender<InferenceJob>,
) -> io::Result<()> {
    let model_filter = if request.body.is_empty() {
        None
    } else {
        serde_json::from_slice::<Value>(&request.body)
            .ok()
            .and_then(|v| v.get("model").and_then(Value::as_str).map(str::to_owned))
    };
    let (reply_tx, reply_rx) = mpsc::channel();
    if job_tx
        .try_send(InferenceJob::Unload {
            model_filter,
            reply_tx,
        })
        .is_err()
    {
        return write_json_error(stream, 503, "inference queue unavailable");
    }
    match reply_rx.recv() {
        Ok(Ok(unloaded)) => write_json(stream, 200, &json!({"unloaded": unloaded})),
        Ok(Err(err)) => write_json_error(stream, 400, &err),
        Err(_) => write_json_error(stream, 500, "unload worker exited unexpectedly"),
    }
}

fn handle_openai_chat(
    stream: &mut TcpStream,
    request: &HttpRequest,
    control: &Arc<ControlState>,
    job_tx: &SyncSender<InferenceJob>,
) -> io::Result<()> {
    if !request
        .content_type
        .as_deref()
        .is_some_and(is_json_content_type)
    {
        return write_json_error(stream, 415, "Content-Type must be application/json");
    }
    let chat_request: ChatCompletionRequest = match serde_json::from_slice(&request.body) {
        Ok(r) => r,
        Err(err) => {
            return write_json_error(stream, 400, &format!("invalid chat request JSON: {err}"));
        }
    };
    let wants_stream = chat_request.stream.unwrap_or(false);
    let request_id = next_completion_id();
    let cancel = Arc::new(AtomicBool::new(false));
    let (delta_tx, delta_rx) = mpsc::sync_channel::<StreamDelta>(16);
    control.queued_requests.fetch_add(1, Ordering::SeqCst);
    if let Err(err) = job_tx.try_send(InferenceJob::Chat {
        request_id: request_id.clone(),
        request: chat_request.clone(),
        cancel: Arc::clone(&cancel),
        delta_tx,
    }) {
        control.queued_requests.fetch_sub(1, Ordering::SeqCst);
        let msg = match err {
            TrySendError::Full(_) => "inference queue is full; retry shortly",
            TrySendError::Disconnected(_) => "inference service is shutting down",
        };
        return write_json_error(stream, 503, msg);
    }

    if !wants_stream {
        loop {
            match delta_rx.recv() {
                Ok(StreamDelta::Text(_)) => {}
                Ok(StreamDelta::DoneChat(Ok(resp))) => return write_json(stream, 200, &resp),
                Ok(StreamDelta::DoneChat(Err(err))) => return write_json_error(stream, 400, &err),
                _ => return write_json_error(stream, 500, "inference worker disconnected"),
            }
        }
    }

    write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\nX-Content-Type-Options: nosniff\r\n\r\n"
    )?;
    stream.flush()?;

    let model_hint = chat_request
        .model
        .clone()
        .or_else(|| {
            control
                .loaded
                .read()
                .ok()
                .and_then(|g| g.as_ref().map(|m| m.model_id.clone()))
        })
        .unwrap_or_else(|| "local".to_owned());

    loop {
        match delta_rx.recv_timeout(SSE_HEARTBEAT_INTERVAL) {
            Ok(StreamDelta::Text(chunk)) => {
                let payload = json!({
                    "id": request_id,
                    "object": "chat.completion.chunk",
                    "created": now_unix(),
                    "model": model_hint,
                    "choices": [{"index": 0, "delta": {"content": chunk}, "finish_reason": null}]
                });
                if write_sse(stream, &payload).is_err() {
                    cancel.store(true, Ordering::SeqCst);
                    return Ok(());
                }
            }
            Ok(StreamDelta::DoneChat(Ok(response))) => {
                let choice = response.choices.first();
                let finish_reason = choice.map_or("stop", |c| c.finish_reason);
                let delta = match choice.and_then(|c| c.message.tool_calls.as_ref()) {
                    Some(calls) => json!({"tool_calls": calls}),
                    None => json!({}),
                };
                let final_chunk = json!({
                    "id": response.id,
                    "object": "chat.completion.chunk",
                    "created": response.created,
                    "model": response.model,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
                    "usage": response.usage,
                    "qml_metrics": response.qml_metrics
                });
                write_sse(stream, &final_chunk)?;
                stream.write_all(b"data: [DONE]\n\n")?;
                return stream.flush();
            }
            Ok(StreamDelta::DoneChat(Err(error))) => {
                write_sse(
                    stream,
                    &json!({"error": {"message": error, "type": "qml_error"}}),
                )?;
                stream.write_all(b"data: [DONE]\n\n")?;
                return stream.flush();
            }
            Err(RecvTimeoutError::Timeout) => {
                if stream
                    .write_all(b": qml-keep-alive\n\n")
                    .and_then(|()| stream.flush())
                    .is_err()
                {
                    cancel.store(true, Ordering::SeqCst);
                    return Ok(());
                }
            }
            _ => break,
        }
    }
    Ok(())
}

fn handle_openai_completions(
    stream: &mut TcpStream,
    request: &HttpRequest,
    control: &Arc<ControlState>,
    job_tx: &SyncSender<InferenceJob>,
) -> io::Result<()> {
    if !request
        .content_type
        .as_deref()
        .is_some_and(is_json_content_type)
    {
        return write_json_error(stream, 415, "Content-Type must be application/json");
    }
    let comp_request: TextCompletionRequest = match serde_json::from_slice(&request.body) {
        Ok(r) => r,
        Err(err) => {
            return write_json_error(
                stream,
                400,
                &format!("invalid completion request JSON: {err}"),
            );
        }
    };
    let wants_stream = comp_request.stream.unwrap_or(false);
    let request_id = next_completion_id();
    let cancel = Arc::new(AtomicBool::new(false));
    let (delta_tx, delta_rx) = mpsc::sync_channel::<StreamDelta>(16);
    control.queued_requests.fetch_add(1, Ordering::SeqCst);
    if job_tx
        .try_send(InferenceJob::Text {
            request_id: request_id.clone(),
            request: comp_request.clone(),
            cancel: Arc::clone(&cancel),
            delta_tx,
        })
        .is_err()
    {
        control.queued_requests.fetch_sub(1, Ordering::SeqCst);
        return write_json_error(stream, 503, "inference queue unavailable");
    }

    if !wants_stream {
        loop {
            match delta_rx.recv() {
                Ok(StreamDelta::Text(_)) => {}
                Ok(StreamDelta::DoneText(Ok(resp))) => return write_json(stream, 200, &resp),
                Ok(StreamDelta::DoneText(Err(err))) => return write_json_error(stream, 400, &err),
                _ => return write_json_error(stream, 500, "inference worker disconnected"),
            }
        }
    }

    write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\nX-Content-Type-Options: nosniff\r\n\r\n"
    )?;
    stream.flush()?;

    let model_hint = comp_request
        .model
        .clone()
        .or_else(|| {
            control
                .loaded
                .read()
                .ok()
                .and_then(|g| g.as_ref().map(|m| m.model_id.clone()))
        })
        .unwrap_or_else(|| "local".to_owned());

    loop {
        match delta_rx.recv_timeout(SSE_HEARTBEAT_INTERVAL) {
            Ok(StreamDelta::Text(chunk)) => {
                let payload = json!({
                    "id": request_id,
                    "object": "text_completion",
                    "created": now_unix(),
                    "model": model_hint,
                    "choices": [{"index": 0, "text": chunk, "finish_reason": null}]
                });
                if write_sse(stream, &payload).is_err() {
                    cancel.store(true, Ordering::SeqCst);
                    return Ok(());
                }
            }
            Ok(StreamDelta::DoneText(Ok(response))) => {
                let finish_reason = response.choices.first().map_or("stop", |c| c.finish_reason);
                let final_chunk = json!({
                    "id": response.id,
                    "object": "text_completion",
                    "created": response.created,
                    "model": response.model,
                    "choices": [{"index": 0, "text": "", "finish_reason": finish_reason}],
                    "usage": response.usage,
                    "qml_metrics": response.qml_metrics
                });
                write_sse(stream, &final_chunk)?;
                stream.write_all(b"data: [DONE]\n\n")?;
                return stream.flush();
            }
            Ok(StreamDelta::DoneText(Err(error))) => {
                write_sse(
                    stream,
                    &json!({"error": {"message": error, "type": "qml_error"}}),
                )?;
                stream.write_all(b"data: [DONE]\n\n")?;
                return stream.flush();
            }
            Err(RecvTimeoutError::Timeout) => {
                if stream
                    .write_all(b": qml-keep-alive\n\n")
                    .and_then(|()| stream.flush())
                    .is_err()
                {
                    cancel.store(true, Ordering::SeqCst);
                    return Ok(());
                }
            }
            _ => break,
        }
    }
    Ok(())
}

#[derive(Debug, Default, Deserialize)]
struct OllamaOptions {
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_p: Option<f64>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    repeat_penalty: Option<f64>,
    #[serde(default)]
    num_predict: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stop: Option<Vec<String>>,
}

#[derive(Debug, Deserialize)]
struct OllamaChatRequest {
    model: String,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    options: Option<OllamaOptions>,
    #[serde(default)]
    tools: Option<Vec<crate::service::ToolDefinition>>,
}

fn handle_ollama_chat(
    stream: &mut TcpStream,
    request: &HttpRequest,
    control: &Arc<ControlState>,
    job_tx: &SyncSender<InferenceJob>,
) -> io::Result<()> {
    let req: OllamaChatRequest = match serde_json::from_slice(&request.body) {
        Ok(r) => r,
        Err(err) => {
            return write_json_error(stream, 400, &format!("invalid /api/chat JSON: {err}"));
        }
    };
    // Ollama defaults to streaming NDJSON (`stream: true`) when omitted.
    let wants_stream = req.stream.unwrap_or(true);
    let opts = req.options.unwrap_or_default();
    let chat_request = ChatCompletionRequest {
        model: Some(req.model.clone()),
        messages: req.messages,
        max_tokens: opts.num_predict,
        temperature: opts.temperature,
        top_p: opts.top_p,
        top_k: opts.top_k,
        repeat_penalty: opts.repeat_penalty,
        stop: opts.stop,
        seed: opts.seed,
        stream: Some(wants_stream),
        tools: req.tools,
        ..ChatCompletionRequest::default()
    };
    let request_id = next_completion_id();
    let cancel = Arc::new(AtomicBool::new(false));
    let (delta_tx, delta_rx) = mpsc::sync_channel::<StreamDelta>(16);
    control.queued_requests.fetch_add(1, Ordering::SeqCst);
    if job_tx
        .try_send(InferenceJob::Chat {
            request_id,
            request: chat_request,
            cancel: Arc::clone(&cancel),
            delta_tx,
        })
        .is_err()
    {
        control.queued_requests.fetch_sub(1, Ordering::SeqCst);
        return write_json_error(stream, 503, "inference queue unavailable");
    }

    if !wants_stream {
        loop {
            match delta_rx.recv() {
                Ok(StreamDelta::Text(_)) => {}
                Ok(StreamDelta::DoneChat(Ok(resp))) => {
                    let msg = resp
                        .choices
                        .first()
                        .map(|c| c.message.clone())
                        .unwrap_or_else(|| ChatMessage::new("assistant", ""));
                    let done_reason = resp.choices.first().map_or("stop", |c| c.finish_reason);
                    return write_json(
                        stream,
                        200,
                        &json!({
                            "model": resp.model,
                            "created_at": format_rfc3339_utc(resp.created),
                            "message": msg,
                            "done": true,
                            "done_reason": done_reason,
                            "total_duration": resp.qml_metrics.end_to_end_micros.saturating_mul(1000),
                            "prompt_eval_count": resp.qml_metrics.prompt_tokens,
                            "prompt_eval_duration": resp.qml_metrics.prefill_micros.saturating_mul(1000),
                            "eval_count": resp.qml_metrics.completion_tokens,
                            "eval_duration": resp.qml_metrics.decode_micros.saturating_mul(1000),
                        }),
                    );
                }
                Ok(StreamDelta::DoneChat(Err(err))) => return write_json_error(stream, 400, &err),
                _ => return write_json_error(stream, 500, "inference worker disconnected"),
            }
        }
    }

    write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\nX-Content-Type-Options: nosniff\r\n\r\n"
    )?;
    stream.flush()?;

    loop {
        match delta_rx.recv_timeout(SSE_HEARTBEAT_INTERVAL) {
            Ok(StreamDelta::Text(chunk)) => {
                let line = json!({
                    "model": req.model,
                    "created_at": format_rfc3339_utc(now_unix()),
                    "message": {"role": "assistant", "content": chunk},
                    "done": false,
                });
                if write_ndjson(stream, &line).is_err() {
                    cancel.store(true, Ordering::SeqCst);
                    return Ok(());
                }
            }
            Ok(StreamDelta::DoneChat(Ok(resp))) => {
                let done_reason = resp.choices.first().map_or("stop", |c| c.finish_reason);
                let tool_calls = resp
                    .choices
                    .first()
                    .and_then(|c| c.message.tool_calls.clone());
                let mut msg = json!({"role": "assistant", "content": ""});
                if let Some(tc) = tool_calls {
                    msg["tool_calls"] = serde_json::to_value(tc).unwrap_or(Value::Null);
                }
                let final_line = json!({
                    "model": resp.model,
                    "created_at": format_rfc3339_utc(resp.created),
                    "message": msg,
                    "done": true,
                    "done_reason": done_reason,
                    "total_duration": resp.qml_metrics.end_to_end_micros.saturating_mul(1000),
                    "prompt_eval_count": resp.qml_metrics.prompt_tokens,
                    "prompt_eval_duration": resp.qml_metrics.prefill_micros.saturating_mul(1000),
                    "eval_count": resp.qml_metrics.completion_tokens,
                    "eval_duration": resp.qml_metrics.decode_micros.saturating_mul(1000),
                });
                return write_ndjson(stream, &final_line);
            }
            Ok(StreamDelta::DoneChat(Err(err))) => {
                return write_ndjson(stream, &json!({"error": err, "done": true}));
            }
            Err(RecvTimeoutError::Timeout) => continue,
            _ => break,
        }
    }
    Ok(())
}

#[derive(Debug, Deserialize)]
struct OllamaGenerateRequest {
    model: String,
    prompt: String,
    #[serde(default)]
    system: Option<String>,
    #[serde(default)]
    raw: Option<bool>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    options: Option<OllamaOptions>,
}

fn handle_ollama_generate(
    stream: &mut TcpStream,
    request: &HttpRequest,
    control: &Arc<ControlState>,
    job_tx: &SyncSender<InferenceJob>,
) -> io::Result<()> {
    let req: OllamaGenerateRequest = match serde_json::from_slice(&request.body) {
        Ok(r) => r,
        Err(err) => {
            return write_json_error(stream, 400, &format!("invalid /api/generate JSON: {err}"));
        }
    };
    let wants_stream = req.stream.unwrap_or(true);
    let opts = req.options.unwrap_or_default();
    let request_id = next_completion_id();
    let cancel = Arc::new(AtomicBool::new(false));
    let (delta_tx, delta_rx) = mpsc::sync_channel::<StreamDelta>(16);
    control.queued_requests.fetch_add(1, Ordering::SeqCst);

    let send_res = if req.raw.unwrap_or(false) {
        job_tx.try_send(InferenceJob::Text {
            request_id,
            request: TextCompletionRequest {
                model: Some(req.model.clone()),
                prompt: req.prompt,
                max_tokens: opts.num_predict,
                temperature: opts.temperature,
                top_p: opts.top_p,
                top_k: opts.top_k,
                repeat_penalty: opts.repeat_penalty,
                stop: opts.stop,
                seed: opts.seed,
                stream: Some(wants_stream),
            },
            cancel: Arc::clone(&cancel),
            delta_tx,
        })
    } else {
        job_tx.try_send(InferenceJob::Chat {
            request_id,
            request: ChatCompletionRequest {
                model: Some(req.model.clone()),
                prompt: Some(req.prompt),
                system_prompt: req.system,
                max_tokens: opts.num_predict,
                temperature: opts.temperature,
                top_p: opts.top_p,
                top_k: opts.top_k,
                repeat_penalty: opts.repeat_penalty,
                stop: opts.stop,
                seed: opts.seed,
                stream: Some(wants_stream),
                ..ChatCompletionRequest::default()
            },
            cancel: Arc::clone(&cancel),
            delta_tx,
        })
    };
    if send_res.is_err() {
        control.queued_requests.fetch_sub(1, Ordering::SeqCst);
        return write_json_error(stream, 503, "inference queue unavailable");
    }

    if !wants_stream {
        loop {
            match delta_rx.recv() {
                Ok(StreamDelta::Text(_)) => {}
                Ok(StreamDelta::DoneChat(Ok(resp))) => {
                    let text = resp
                        .choices
                        .first()
                        .map(|c| c.message.content.clone())
                        .unwrap_or_default();
                    let done_reason = resp.choices.first().map_or("stop", |c| c.finish_reason);
                    return write_json(
                        stream,
                        200,
                        &json!({
                            "model": resp.model,
                            "created_at": format_rfc3339_utc(resp.created),
                            "response": text,
                            "done": true,
                            "done_reason": done_reason,
                            "total_duration": resp.qml_metrics.end_to_end_micros.saturating_mul(1000),
                            "prompt_eval_count": resp.qml_metrics.prompt_tokens,
                            "prompt_eval_duration": resp.qml_metrics.prefill_micros.saturating_mul(1000),
                            "eval_count": resp.qml_metrics.completion_tokens,
                            "eval_duration": resp.qml_metrics.decode_micros.saturating_mul(1000),
                        }),
                    );
                }
                Ok(StreamDelta::DoneText(Ok(resp))) => {
                    let text = resp
                        .choices
                        .first()
                        .map(|c| c.text.clone())
                        .unwrap_or_default();
                    let done_reason = resp.choices.first().map_or("stop", |c| c.finish_reason);
                    return write_json(
                        stream,
                        200,
                        &json!({
                            "model": resp.model,
                            "created_at": format_rfc3339_utc(resp.created),
                            "response": text,
                            "done": true,
                            "done_reason": done_reason,
                            "total_duration": resp.qml_metrics.end_to_end_micros.saturating_mul(1000),
                            "prompt_eval_count": resp.qml_metrics.prompt_tokens,
                            "prompt_eval_duration": resp.qml_metrics.prefill_micros.saturating_mul(1000),
                            "eval_count": resp.qml_metrics.completion_tokens,
                            "eval_duration": resp.qml_metrics.decode_micros.saturating_mul(1000),
                        }),
                    );
                }
                Ok(StreamDelta::DoneChat(Err(err))) | Ok(StreamDelta::DoneText(Err(err))) => {
                    return write_json_error(stream, 400, &err);
                }
                Err(_) => return write_json_error(stream, 500, "inference worker disconnected"),
            }
        }
    }

    write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\nX-Content-Type-Options: nosniff\r\n\r\n"
    )?;
    stream.flush()?;

    loop {
        match delta_rx.recv_timeout(SSE_HEARTBEAT_INTERVAL) {
            Ok(StreamDelta::Text(chunk)) => {
                let line = json!({
                    "model": req.model,
                    "created_at": format_rfc3339_utc(now_unix()),
                    "response": chunk,
                    "done": false,
                });
                if write_ndjson(stream, &line).is_err() {
                    cancel.store(true, Ordering::SeqCst);
                    return Ok(());
                }
            }
            Ok(StreamDelta::DoneChat(Ok(resp))) => {
                let done_reason = resp.choices.first().map_or("stop", |c| c.finish_reason);
                return write_ndjson(
                    stream,
                    &json!({
                        "model": resp.model,
                        "created_at": format_rfc3339_utc(resp.created),
                        "response": "",
                        "done": true,
                        "done_reason": done_reason,
                        "total_duration": resp.qml_metrics.end_to_end_micros.saturating_mul(1000),
                        "prompt_eval_count": resp.qml_metrics.prompt_tokens,
                        "prompt_eval_duration": resp.qml_metrics.prefill_micros.saturating_mul(1000),
                        "eval_count": resp.qml_metrics.completion_tokens,
                        "eval_duration": resp.qml_metrics.decode_micros.saturating_mul(1000),
                    }),
                );
            }
            Ok(StreamDelta::DoneText(Ok(resp))) => {
                let done_reason = resp.choices.first().map_or("stop", |c| c.finish_reason);
                return write_ndjson(
                    stream,
                    &json!({
                        "model": resp.model,
                        "created_at": format_rfc3339_utc(resp.created),
                        "response": "",
                        "done": true,
                        "done_reason": done_reason,
                        "total_duration": resp.qml_metrics.end_to_end_micros.saturating_mul(1000),
                        "prompt_eval_count": resp.qml_metrics.prompt_tokens,
                        "prompt_eval_duration": resp.qml_metrics.prefill_micros.saturating_mul(1000),
                        "eval_count": resp.qml_metrics.completion_tokens,
                        "eval_duration": resp.qml_metrics.decode_micros.saturating_mul(1000),
                    }),
                );
            }
            Ok(StreamDelta::DoneChat(Err(err))) | Ok(StreamDelta::DoneText(Err(err))) => {
                return write_ndjson(stream, &json!({"error": err, "done": true}));
            }
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => break,
        }
    }
    Ok(())
}

fn is_json_content_type(value: &str) -> bool {
    value
        .split(';')
        .next()
        .is_some_and(|media_type| media_type.trim().eq_ignore_ascii_case("application/json"))
}

fn read_request(stream: &mut TcpStream) -> Result<HttpRequest, HttpError> {
    let mut reader = BufReader::new(stream);
    let request_line = read_bounded_line(&mut reader, 4096)
        .map_err(|_| HttpError::new(414, "request line is too long"))?
        .ok_or_else(|| HttpError::new(400, "request ended before request line"))?;
    let mut pieces = request_line.split_ascii_whitespace();
    let method = pieces.next().unwrap_or_default().to_owned();
    let path = pieces.next().unwrap_or_default().to_owned();
    let version = pieces.next().unwrap_or_default();
    if pieces.next().is_some()
        || method.is_empty()
        || !path.starts_with('/')
        || (version != "HTTP/1.1" && version != "HTTP/1.0")
    {
        return Err(HttpError::new(400, "malformed HTTP/1.1 request line"));
    }
    if path.len() > 2048 {
        return Err(HttpError::new(414, "request path is too long"));
    }
    let mut header_bytes = request_line.len();
    let mut host = None;
    let mut content_type = None;
    let mut content_length = None;
    let mut authorization = None;
    let mut qml_token = None;
    let mut has_transfer_encoding = false;
    let mut expects_continue = false;
    loop {
        let remaining = MAX_HEADER_BYTES.saturating_sub(header_bytes);
        let line = read_bounded_line(&mut reader, remaining)
            .map_err(|_| HttpError::new(431, "request headers exceed the size limit"))?;
        let Some(line) = line else {
            return Err(HttpError::new(
                400,
                "request ended before headers completed",
            ));
        };
        let count = line.len();
        header_bytes = header_bytes.saturating_add(count);
        if header_bytes > MAX_HEADER_BYTES {
            return Err(HttpError::new(431, "request headers exceed the size limit"));
        }
        if line == "\r\n" || line == "\n" {
            break;
        }
        let Some((name, value)) = line.split_once(':') else {
            return Err(HttpError::new(400, "malformed HTTP header"));
        };
        let value = value.trim();
        match name.trim().to_ascii_lowercase().as_str() {
            "host" if host.is_none() => host = Some(value.to_owned()),
            "content-type" if content_type.is_none() => content_type = Some(value.to_owned()),
            "authorization" if authorization.is_none() => authorization = Some(value.to_owned()),
            "x-qml-token" if qml_token.is_none() => qml_token = Some(value.to_owned()),
            "expect" if value.eq_ignore_ascii_case("100-continue") => expects_continue = true,
            "content-length" if content_length.is_none() => {
                content_length = Some(
                    value
                        .parse::<usize>()
                        .map_err(|_| HttpError::new(400, "invalid Content-Length"))?,
                );
            }
            "transfer-encoding" => has_transfer_encoding = true,
            "host" | "content-length" | "content-type" | "authorization" | "x-qml-token" => {
                return Err(HttpError::new(
                    400,
                    "duplicate security-sensitive HTTP header",
                ));
            }
            _ => {}
        }
    }
    if has_transfer_encoding {
        return Err(HttpError::new(400, "Transfer-Encoding is not supported"));
    }
    let body_len = content_length.unwrap_or(0);
    if body_len > MAX_REQUEST_BODY_BYTES {
        return Err(HttpError::new(413, "request body exceeds the 2 MiB limit"));
    }
    if method == "POST" && content_length.is_none() {
        return Err(HttpError::new(411, "POST requires Content-Length"));
    }
    if expects_continue && body_len > 0 {
        let _ = reader
            .get_mut()
            .write_all(b"HTTP/1.1 100 Continue\r\n\r\n")
            .and_then(|()| reader.get_mut().flush());
    }
    let mut body = vec![0; body_len];
    reader
        .read_exact(&mut body)
        .map_err(|err| HttpError::new(400, format!("incomplete request body: {err}")))?;
    Ok(HttpRequest {
        method,
        path,
        host: host.ok_or_else(|| HttpError::new(400, "Host header is required"))?,
        content_type,
        authorization,
        qml_token,
        body,
    })
}

fn read_bounded_line<R: BufRead>(reader: &mut R, max_bytes: usize) -> io::Result<Option<String>> {
    let mut bytes = Vec::with_capacity(max_bytes.min(256));
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            return if bytes.is_empty() {
                Ok(None)
            } else {
                String::from_utf8(bytes)
                    .map(Some)
                    .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "non-UTF-8 line"))
            };
        }
        let take = available
            .iter()
            .position(|byte| *byte == b'\n')
            .map_or(available.len(), |position| position + 1);
        if bytes.len().saturating_add(take) > max_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "line exceeds configured byte limit",
            ));
        }
        let reached_newline = available.get(take.wrapping_sub(1)) == Some(&b'\n');
        bytes.extend_from_slice(&available[..take]);
        reader.consume(take);
        if reached_newline {
            return String::from_utf8(bytes)
                .map(Some)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "non-UTF-8 line"));
        }
    }
}

fn request_host_is_local(host: &str, port: u16) -> bool {
    let host = host.trim().to_ascii_lowercase();
    let allowed = ["localhost", "127.0.0.1", "[::1]", "::1"];
    allowed
        .iter()
        .any(|candidate| host == *candidate || host == format!("{candidate}:{port}"))
}

fn write_json<T: Serialize>(stream: &mut TcpStream, status: u16, body: &T) -> io::Result<()> {
    let bytes = serde_json::to_vec(body).map_err(io::Error::other)?;
    let reason = status_reason(status);
    write!(
        stream,
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\nX-Content-Type-Options: nosniff\r\n\r\n",
        bytes.len()
    )?;
    stream.write_all(&bytes)?;
    stream.flush()
}

fn write_json_error(stream: &mut TcpStream, status: u16, message: &str) -> io::Result<()> {
    write_json(stream, status, &json!({"error": {"message": message}}))
}

fn write_sse(stream: &mut TcpStream, payload: &Value) -> io::Result<()> {
    let bytes = serde_json::to_vec(payload).map_err(io::Error::other)?;
    stream.write_all(b"data: ")?;
    stream.write_all(&bytes)?;
    stream.write_all(b"\n\n")?;
    stream.flush()
}

fn write_ndjson(stream: &mut TcpStream, payload: &Value) -> io::Result<()> {
    let bytes = serde_json::to_vec(payload).map_err(io::Error::other)?;
    stream.write_all(&bytes)?;
    stream.write_all(b"\n")?;
    stream.flush()
}

fn status_reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        202 => "Accepted",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        411 => "Length Required",
        413 => "Payload Too Large",
        414 => "URI Too Long",
        415 => "Unsupported Media Type",
        429 => "Too Many Requests",
        431 => "Request Header Fields Too Large",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    }
}

fn generate_management_token() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let pid = std::process::id();
    let seq = next_completion_id();
    let mut sha = qml_core::Sha256::new();
    sha.update(b"qml-serve-token-v1\0");
    sha.update(&nanos.to_le_bytes());
    sha.update(&pid.to_le_bytes());
    sha.update(seq.as_bytes());
    sha.finalize_hex()
}

fn write_token_file(app_data_dir: &Path, token: &str) -> Result<PathBuf, String> {
    let dir = app_data_dir.join("serve");
    fs::create_dir_all(&dir)
        .map_err(|err| format!("cannot create serve directory {}: {err}", dir.display()))?;
    let path = dir.join("token");
    fs::write(&path, token)
        .map_err(|err| format!("cannot write management token {}: {err}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&path, fs::Permissions::from_mode(0o600));
    }
    Ok(path)
}

fn write_discovery_file(
    app_data_dir: &Path,
    info: &DaemonDiscoveryInfo,
) -> Result<PathBuf, String> {
    let dir = app_data_dir.join("serve");
    fs::create_dir_all(&dir)
        .map_err(|err| format!("cannot create serve directory {}: {err}", dir.display()))?;
    let path = dir.join("daemon.json");
    let bytes = serde_json::to_vec_pretty(info)
        .map_err(|err| format!("cannot serialize daemon discovery info: {err}"))?;
    fs::write(&path, bytes)
        .map_err(|err| format!("cannot write daemon discovery {}: {err}", path.display()))?;
    Ok(path)
}

fn format_param_size(params: u64) -> String {
    if params >= 1_000_000_000 {
        format!("{:.1}B", params as f64 / 1e9)
    } else if params >= 1_000_000 {
        format!("{:.0}M", params as f64 / 1e6)
    } else {
        format!("{params}")
    }
}

fn format_rfc3339_utc(unix_secs: u64) -> String {
    // Simple deterministic ISO-8601 UTC timestamp without extra datetime crates.
    let days = (unix_secs / 86_400) as i64;
    let sod = unix_secs % 86_400;
    let h = sod / 3600;
    let m = (sod % 3600) / 60;
    let s = sod % 60;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let mo = if mp < 10 { mp + 3 } else { mp - 9 };
    let yr = if mo <= 2 { y + 1 } else { y };
    format!("{yr:04}-{mo:02}-{d:02}T{h:02}:{m:02}:{s:02}Z")
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[cfg(test)]
mod tests {
    use super::{
        DaemonOptions, MAX_REQUEST_BODY_BYTES, is_json_content_type, read_request,
        request_host_is_local, start_daemon, validate_loopback_bind,
    };
    use std::io::{Read, Write};
    use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, TcpStream};

    fn parse_wire_request(bytes: &[u8]) -> Result<super::HttpRequest, super::HttpError> {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut server, _) = listener.accept().unwrap();
        client.write_all(bytes).unwrap();
        drop(client);
        read_request(&mut server)
    }

    #[test]
    fn only_local_host_headers_are_admitted() {
        assert!(request_host_is_local("127.0.0.1", 11435));
        assert!(request_host_is_local("localhost:11435", 11435));
        assert!(request_host_is_local("[::1]:11435", 11435));
        assert!(!request_host_is_local("example.com", 11435));
        assert!(!request_host_is_local("127.0.0.1:80", 11435));
        assert!(is_json_content_type("application/json; charset=utf-8"));
        assert!(is_json_content_type("Application/JSON"));
        assert!(!is_json_content_type("application/jsonp"));
        assert_eq!(MAX_REQUEST_BODY_BYTES, 2 * 1024 * 1024);
    }

    #[test]
    fn wildcard_or_public_addresses_are_rejected_before_bind() {
        let non_loopback = SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 11435);
        assert!(validate_loopback_bind(non_loopback).is_err());
        assert!(validate_loopback_bind("127.0.0.1:11435".parse().unwrap()).is_ok());
        assert!(validate_loopback_bind("[::1]:11435".parse().unwrap()).is_ok());
    }

    #[test]
    fn bounded_http_parser_reads_a_complete_json_post() {
        let request = parse_wire_request(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}",
        )
        .unwrap();
        assert_eq!(request.method, "POST");
        assert_eq!(request.path, "/v1/chat/completions");
        assert_eq!(request.body, b"{}");
        assert_eq!(request.content_type.as_deref(), Some("application/json"));
    }

    #[test]
    fn bounded_http_parser_rejects_oversized_headers_and_bodies() {
        let mut oversized_header =
            b"GET /health HTTP/1.1\r\nHost: localhost\r\nX-Padding: ".to_vec();
        oversized_header.extend(std::iter::repeat_n(b'x', 20 * 1024));
        oversized_header.extend_from_slice(b"\r\n\r\n");
        let error = parse_wire_request(&oversized_header).unwrap_err();
        assert_eq!(error.status, 431);

        let oversized_body = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n",
            MAX_REQUEST_BODY_BYTES + 1
        );
        let error = parse_wire_request(oversized_body.as_bytes()).unwrap_err();
        assert_eq!(error.status, 413);
    }

    #[test]
    fn standalone_daemon_serves_ollama_and_openai_control_plane_and_enforces_shutdown_token() {
        let tmp = std::env::temp_dir().join(format!("qml-daemon-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);
        let handle = start_daemon(
            None,
            DaemonOptions {
                bind_addr: "127.0.0.1:0".parse().unwrap(),
                app_data_dir: tmp.clone(),
                require_management_token: true,
                write_discovery_file: true,
                ..DaemonOptions::default()
            },
        )
        .unwrap();
        let addr = handle.local_addr();
        let token = handle.management_token().unwrap().to_owned();

        let send_raw = |raw: &str| -> String {
            let mut s = TcpStream::connect(addr).unwrap();
            s.write_all(raw.as_bytes()).unwrap();
            let mut out = String::new();
            s.read_to_string(&mut out).unwrap();
            out
        };

        let ver = send_raw(&format!(
            "GET /api/version HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n\r\n",
            addr.port()
        ));
        assert!(ver.starts_with("HTTP/1.1 200 OK"), "{ver}");
        assert!(ver.contains("\"version\""));

        let ps = send_raw(&format!(
            "GET /api/ps HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n\r\n",
            addr.port()
        ));
        assert!(ps.starts_with("HTTP/1.1 200 OK"), "{ps}");
        assert!(ps.contains("\"models\":[]"));

        // Unauthenticated /shutdown must be rejected with 401!
        let unauth = send_raw(&format!(
            "POST /shutdown HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Length: 0\r\n\r\n",
            addr.port()
        ));
        assert!(unauth.starts_with("HTTP/1.1 401 Unauthorized"), "{unauth}");

        // Authenticated /shutdown succeeds with 202!
        let auth = send_raw(&format!(
            "POST /shutdown HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nX-QML-Token: {token}\r\nContent-Length: 0\r\n\r\n",
            addr.port()
        ));
        assert!(auth.starts_with("HTTP/1.1 202 Accepted"), "{auth}");
        handle.shutdown();
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
