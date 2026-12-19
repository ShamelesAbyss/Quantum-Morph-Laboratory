//! Native Q-Synapse intelligence workspace: Chat, Streaming Reasoning, Experimental Agent,
//! and Sequential Local Comparison backed by shared Q-Hub models and QML Serve.

pub mod agent;
mod comparison;
pub mod latex;
pub mod palette;
pub mod reasoning;

use crate::theme;
use agent::{AgentPermissions, AgentStepRecord, enabled_tool_definitions, execute_tool_call};
use comparison::{ComparisonBundleInput, ComparisonRunReport};

use eframe::egui::{self, Color32, RichText};
use egui_plot::{Line, Plot, PlotPoints, Points};
use qml_format::QmfFileReader;
use qml_runtime::{KvCacheMode, QCoreBackend, QCoreLoadOptions};
use qml_serve::{
    ChatCompletionRequest, ChatMessage, CheckpointCompatibilityReport, CoreInferenceService,
    DEFAULT_SERVE_PORT, DownloadProgress, DownloadedCheckpoint, DownloadedModelBundle, HubFile,
    HubModelInfo, HubModelSummary, HuggingFaceClient, ModelRegistry, QmlServeClient,
    RegisteredModel, ServeHandle, count_chat_prompt_tokens, default_app_data_dir,
    extract_validated_tool_calls, read_daemon_discovery, read_daemon_token, start_loopback_server,
};
use qml_tokenizer::BpeTokenizer;
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::Read;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const DEFAULT_REPOSITORY: &str = "ShamelesAbyss/Qwen2.5-Coder-14B-Instruct-QMF";
const DEFAULT_REVISION: &str = "5a21fc1da6a7ce45eee47c6c87fa20c7b94bd765";
const DEFAULT_QMF: &str = "qmr200.qmf";
const HUB_SEARCH_LIMIT: usize = 20;
const MAX_HISTORY_FILE_BYTES: usize = 32 * 1024 * 1024;
const MAX_CONTEXT_HISTORY_TURNS: usize = 63;
const MAX_TEXT_ATTACHMENT_BYTES: usize = 256 * 1024;
const MAX_TEXT_ATTACHMENT_TOTAL_BYTES: usize = 512 * 1024;
const MAX_TEXT_ATTACHMENTS: usize = 4;
const MAX_COMPOSED_USER_MESSAGE_BYTES: usize = 768 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
struct TextAttachment {
    name: String,
    content: String,
}

#[derive(Debug, Clone)]
struct DiscoveredQmf {
    id: String,
    qmf_path: PathBuf,
    config_path: PathBuf,
    tokenizer_path: PathBuf,
    qmf_bytes: u64,
    effective_bpp: f64,
    representation: String,
    ready: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct LastModelPrefs {
    qmf_path: String,
    config_path: String,
    tokenizer_path: String,
    model_id: String,
    use_gpu: bool,
    use_int8_kv: bool,
    #[serde(default)]
    context_limit_override: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Chat,
    Reasoning,
    Agent,
    Comparison,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Conversation {
    id: u64,
    title: String,
    updated_unix: u64,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    parent_id: Option<u64>,
}

enum Event {
    HubSearchFinished(Result<Vec<HubModelSummary>, String>),
    HubInventoryFinished(Result<HubModelInfo, String>),
    HubCardFinished(Result<String, String>),
    CheckpointCompatFinished(Result<CheckpointCompatibilityReport, String>),
    CheckpointDownloaded(Result<DownloadedCheckpoint, String>),
    DownloadProgress(DownloadProgress),
    Downloaded(Result<DownloadedModelBundle, String>),
    Loaded(Result<Arc<Mutex<CoreInferenceService>>, String>),
    ChatText {
        conversation_id: u64,
        text: String,
    },
    AgentStep(AgentStepRecord),
    ChatFinished {
        conversation_id: u64,
        result: Result<String, String>,
    },
    ComparisonProgress(String),
    ComparisonFinished(Result<ComparisonRunReport, String>),
}

/// Live architecture & sparse MoE execution snapshot for PRISM and Q-Synapse telemetry UI.
#[derive(Debug, Clone)]
pub struct LoadedModelTelemetry {
    pub family_badge: &'static str,
    pub sparse_moe: Option<qml_runtime::SparseMoeTelemetrySnapshot>,
}
/// Stateful native Q-Synapse workspace with shared Q-Hub registry, GPU INT8 KV, and Agent Mode.
pub struct QSynapseState {
    scribe: crate::scribe::Workspace,
    scribe_open: bool,
    pub(crate) scribe_run: crate::scribe_run::Run,
    mode: Mode,
    minimal_mode: bool,
    show_model_drawer: bool,
    auto_load_pending: bool,
    discovered_qmfs: Vec<DiscoveredQmf>,
    context_limit_override: Option<usize>,
    comparison_expected: String,
    hub_query: String,
    hub_token_in_memory: String,
    hub_auto_expand: bool,
    hub_results: Vec<HubModelSummary>,
    hub_inventory: Option<HubModelInfo>,
    hub_model_card: Option<String>,
    checkpoint_compat: Option<CheckpointCompatibilityReport>,
    qhub_models: Vec<RegisteredModel>,
    repo_id: String,
    revision: String,
    qmf_filename: String,
    download_root: String,
    qmf_path: String,
    config_path: String,
    tokenizer_path: String,
    model_id: String,
    use_gpu: bool,
    use_int8_kv: bool,
    max_tokens: usize,
    temperature: f64,
    top_p: f64,
    repeat_penalty: f64,
    system_prompt: String,
    composer: String,
    pending_attachments: Vec<TextAttachment>,
    context_turns: usize,
    context_limit: Option<usize>,
    context_tokenizer: Option<BpeTokenizer>,
    context_preview: Option<String>,
    context_preview_dirty: bool,
    search: String,
    rename_buffer: String,
    conversations: Vec<Conversation>,
    selected: usize,
    service: Option<Arc<Mutex<CoreInferenceService>>>,
    serve_handle: Option<ServeHandle>,
    standalone_child: Option<Child>,
    standalone_addr: Option<SocketAddr>,
    standalone_model: Option<String>,
    standalone_port: u16,
    last_server_poll: Instant,
    server_message: String,
    status: String,
    progress: Option<DownloadProgress>,
    download_cancel: Arc<AtomicBool>,
    chat_cancel: Option<Arc<AtomicBool>>,
    receiver: Option<Receiver<Event>>,
    worker_active: bool,
    latest_metrics: Option<(u64, String)>,
    imported_path: Option<PathBuf>,
    forge_handoff_path: Option<PathBuf>,
    agent_perms: AgentPermissions,
    agent_steps: Vec<AgentStepRecord>,
    comparison_prompt: String,
    comparison_variants: Vec<ComparisonBundleInput>,
    comparison_report: Option<ComparisonRunReport>,
    comparison_cancel: Option<Arc<AtomicBool>>,
    sidebar_open: bool,
    inspector_open: bool,
    confirm_delete_id: Option<u64>,
    follow_stream_bottom: bool,
}

impl Default for QSynapseState {
    fn default() -> Self {
        let data_dir = crate::state::app_data_dir();
        let history_path = data_dir.join("qsynapse").join("conversations.json");
        let conversations = load_conversations(&history_path);
        let selected = conversations.len().saturating_sub(1);
        let reg = ModelRegistry::load_default();
        let download_root = reg.config.models_dir.display().to_string();
        let qhub_models = reg.models;
        let discovered_qmfs = discover_local_qmfs(&qhub_models);
        let last_prefs = load_last_model_prefs();
        let (
            qmf_path,
            config_path,
            tokenizer_path,
            model_id,
            use_gpu,
            use_int8_kv,
            context_limit_override,
            auto_load_pending,
        ) = if let Some(prefs) = last_prefs
            && Path::new(&prefs.qmf_path).is_file()
            && Path::new(&prefs.config_path).is_file()
            && Path::new(&prefs.tokenizer_path).is_file()
        {
            (
                prefs.qmf_path,
                prefs.config_path,
                prefs.tokenizer_path,
                prefs.model_id,
                prefs.use_gpu,
                prefs.use_int8_kv,
                prefs.context_limit_override,
                true,
            )
        } else if let Some(first) = discovered_qmfs.iter().find(|d| d.ready) {
            (
                first.qmf_path.display().to_string(),
                first.config_path.display().to_string(),
                first.tokenizer_path.display().to_string(),
                first.id.clone(),
                true,
                true,
                None,
                false,
            )
        } else {
            (
                String::new(),
                String::new(),
                String::new(),
                "qmr200-local".to_owned(),
                true,
                true,
                None,
                false,
            )
        };
        Self {
            mode: Mode::Chat,
            scribe: Default::default(),
            scribe_open: false,
            scribe_run:Default::default(),
            minimal_mode: false,
            show_model_drawer: !auto_load_pending,
            auto_load_pending,
            discovered_qmfs,
            context_limit_override,
            comparison_expected: String::new(),
            hub_query: String::new(),
            hub_token_in_memory: String::new(),
            hub_auto_expand: false,
            hub_results: Vec::new(),
            hub_inventory: None,
            hub_model_card: None,
            checkpoint_compat: None,
            qhub_models,
            repo_id: DEFAULT_REPOSITORY.to_owned(),
            revision: DEFAULT_REVISION.to_owned(),
            qmf_filename: DEFAULT_QMF.to_owned(),
            download_root,
            qmf_path,
            config_path,
            tokenizer_path,
            model_id,
            use_gpu,
            use_int8_kv,
            max_tokens: 256,
            temperature: 0.0,
            top_p: 0.95,
            repeat_penalty: 1.0,
            system_prompt: "You are a helpful assistant. Be accurate and concise.".to_owned(),
            composer: String::new(),
            pending_attachments: Vec::new(),
            context_turns: 8,
            context_limit: None,
            context_tokenizer: None,
            context_preview: None,
            context_preview_dirty: true,
            search: String::new(),
            rename_buffer: String::new(),
            conversations,
            selected,
            service: None,
            serve_handle: None,
            standalone_child: None,
            standalone_addr: None,
            standalone_model: None,
            standalone_port: load_standalone_port(),
            last_server_poll: Instant::now(),
            server_message: format!("QML Serve stopped (default loopback port {DEFAULT_SERVE_PORT})."),
            status: "Select a registered Q-Hub model, discover/download from Hugging Face, or pick a local QMF bundle, then load on hardware GPU.".to_owned(),
            progress: None,
            download_cancel: Arc::new(AtomicBool::new(false)),
            chat_cancel: None,
            receiver: None,
            worker_active: false,
            latest_metrics: None,
            imported_path: None,
            forge_handoff_path: None,
            agent_perms: AgentPermissions::default(),
            agent_steps: Vec::new(),
            comparison_prompt: String::new(),
            comparison_variants: Vec::new(),
            comparison_report: None,
            comparison_cancel: None,
            sidebar_open: true,
            inspector_open: false,
            confirm_delete_id: None,
            follow_stream_bottom: true,
        }
    }
}

impl QSynapseState {
    pub fn take_imported_path(&mut self) -> Option<PathBuf> {
        self.imported_path.take()
    }

    pub fn take_forge_handoff(&mut self) -> Option<PathBuf> {
        self.forge_handoff_path.take()
    }

    pub fn is_generating(&self) -> bool {
        self.worker_active && self.chat_cancel.is_some()
    }

    pub fn is_minimal_mode(&self) -> bool {
        self.minimal_mode
    }

    pub fn active_download_fraction(&self) -> Option<f32> {
        self.progress.as_ref().map(|p| {
            if p.total_total_bytes == 0 {
                0.0
            } else {
                (p.total_bytes as f32 / p.total_total_bytes as f32).clamp(0.0, 1.0)
            }
        })
    }

    pub fn loaded_model_summary(&self) -> Option<(String, String, u64)> {
        if let Some(svc) = &self.service
            && let Ok(s) = svc.try_lock()
        {
            return Some((
                s.model_id().to_owned(),
                s.backend().backend.clone(),
                s.backend().vram_weight_bytes,
            ));
        }
        if let Some(model) = &self.standalone_model {
            return Some((model.clone(), "Standalone QML Serve".to_owned(), 0));
        }
        None
    }

    pub fn loaded_telemetry(&self) -> Option<LoadedModelTelemetry> {
        let svc = self.service.as_ref()?;
        let s = svc.try_lock().ok()?;
        let cfg = s.config();
        let family_badge = match (cfg.family(), cfg.vision().is_some()) {
            (_, true) => "LFM3-VL MULTIMODAL",
            (qml_runtime::ArchitectureFamily::Gemma4, false) => "GEMMA 4",
            (qml_runtime::ArchitectureFamily::Lfm2Moe, false) => "SPARSE MoE HYBRID",
            (qml_runtime::ArchitectureFamily::Lfm3, false) => "LFM3 HYBRID",
            (qml_runtime::ArchitectureFamily::Lfm2, false) => "LFM2 HYBRID",
            (qml_runtime::ArchitectureFamily::StandardTransformer, false) => "TRANSFORMER",
        };
        Some(LoadedModelTelemetry {
            family_badge,
            sparse_moe: s.sparse_telemetry(),
        })
    }

    pub fn qhub_model_count(&self) -> usize {
        self.qhub_models.len()
    }

    pub fn qhub_models(&self) -> &[RegisteredModel] {
        &self.qhub_models
    }

    pub fn set_mode_by_name(&mut self, mode: &str) {
        self.scribe_open = mode.eq_ignore_ascii_case("scribe");
        self.mode = match mode.to_lowercase().as_str() {
            "reasoning" | "think" => Mode::Reasoning,
            "agent" => Mode::Agent,
            "comparison" | "compare" => Mode::Comparison,
            _ => Mode::Chat,
        };
    }

    pub fn set_drawer_open(&mut self, open: bool) {
        self.show_model_drawer = open;
    }

    pub fn disable_startup_autoload(&mut self) {
        self.auto_load_pending = false;
    }

    pub fn is_busy(&self) -> bool {
        self.worker_active || self.is_generating()
    }

    pub fn is_serving(&self) -> bool {
        self.serve_handle.is_some() || self.standalone_addr.is_some()
    }

    pub fn is_model_loaded(&self) -> bool {
        self.service.is_some()
    }

    pub fn configure_auto_load(&mut self, qmf: PathBuf, config: PathBuf, tokenizer: PathBuf) {
        self.new_conversation();
        self.qmf_path = qmf.display().to_string();
        self.config_path = config.display().to_string();
        self.tokenizer_path = tokenizer.display().to_string();
        if let Some(stem) = qmf.file_stem().and_then(|s| s.to_str()) {
            self.model_id = stem.to_owned();
        }
        self.minimal_mode = false;
        self.show_model_drawer = false;
        self.auto_load_pending = true;
    }

    pub fn trigger_prompt(&mut self, prompt: String, ctx: &egui::Context) {
        self.composer = prompt;
        self.begin_chat(ctx, false);
    }

    pub fn trigger_hub_search(&mut self, query: String, ctx: &egui::Context) {
        self.new_conversation();
        self.minimal_mode = false;
        self.show_model_drawer = true;
        self.hub_auto_expand = true;
        self.hub_query = query;
        self.start_hub_search(ctx);
    }

    pub fn refresh_qhub(&mut self) {
        let reg = ModelRegistry::load_default();
        self.qhub_models = reg.models;
        self.discovered_qmfs = discover_local_qmfs(&self.qhub_models);
    }

    pub fn select_qhub_model(&mut self, entry: &RegisteredModel) {
        self.qmf_path = entry.qmf_path.display().to_string();
        self.config_path = entry.config_path.display().to_string();
        self.tokenizer_path = entry.tokenizer_path.display().to_string();
        self.model_id = entry.id.clone();
        self.status = format!(
            "Selected '{}' ({}, {:.2} GiB, {:.2} bpp). Click Load model to mount on GPU.",
            entry.id,
            entry.representation,
            entry.qmf_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            entry.bits_per_parameter
        );
    }

    fn history_path() -> PathBuf {
        crate::state::app_data_dir()
            .join("qsynapse")
            .join("conversations.json")
    }

    fn save(&mut self) {
        let path = Self::history_path();
        let result = serde_json::to_vec_pretty(&self.conversations)
            .map_err(|err| err.to_string())
            .and_then(|bytes| {
                if bytes.len() > MAX_HISTORY_FILE_BYTES {
                    return Err("conversation history exceeds the 32 MiB persistence limit".into());
                }
                let parent = path.parent().ok_or("history path has no parent")?;
                fs::create_dir_all(parent).map_err(|err| err.to_string())?;
                let staging = path.with_extension("json.tmp");
                fs::write(&staging, bytes).map_err(|err| err.to_string())?;
                fs::rename(&staging, &path).map_err(|err| err.to_string())
            });
        if let Err(err) = result {
            self.status = format!("Could not persist conversation history: {err}");
        }
    }

    fn poll(&mut self) {
        let mut events = Vec::new();
        if let Some(receiver) = &self.receiver {
            while let Ok(event) = receiver.try_recv() {
                events.push(event);
            }
        }
        for event in events {
            match event {
                Event::HubSearchFinished(Ok(results)) => {
                    self.hub_results = results;
                    self.hub_inventory = None;
                    self.worker_active = false;
                    self.receiver = None;
                    self.status = format!(
                        "Hugging Face search returned {} bounded public result(s). Inspect a result to pin its commit and list files.",
                        self.hub_results.len()
                    );
                }
                Event::HubSearchFinished(Err(error)) => {
                    self.hub_results.clear();
                    self.hub_inventory = None;
                    self.worker_active = false;
                    self.receiver = None;
                    self.status = format!("Hugging Face search failed: {error}");
                }
                Event::HubInventoryFinished(Ok(mut info)) => {
                    info.siblings
                        .sort_by(|left, right| left.rfilename.cmp(&right.rfilename));
                    self.repo_id = info.id.clone();
                    self.revision = info.sha.clone();
                    self.qmf_filename.clear();
                    self.hub_inventory = Some(info);
                    self.worker_active = false;
                    self.receiver = None;
                    self.status = "Repository files inspected at the immutable commit SHA. Select a root-level .qmf file before downloading.".to_owned();
                }
                Event::HubInventoryFinished(Err(error)) => {
                    self.hub_inventory = None;
                    self.worker_active = false;
                    self.receiver = None;
                    self.status = format!("Pinned repository inspection failed: {error}");
                }
                Event::HubCardFinished(Ok(card)) => {
                    self.hub_model_card = Some(card);
                    self.worker_active = false;
                    self.receiver = None;
                }
                Event::HubCardFinished(Err(err)) => {
                    self.hub_model_card = Some(format!("Model card unavailable: {err}"));
                    self.worker_active = false;
                    self.receiver = None;
                }
                Event::CheckpointCompatFinished(Ok(report)) => {
                    self.status = format!(
                        "Checkpoint compatibility: {} ({}) — {}",
                        if report.compatible {
                            "SUPPORTED"
                        } else {
                            "UNSUPPORTED"
                        },
                        report.architecture,
                        report.reason
                    );
                    self.checkpoint_compat = Some(report);
                    self.worker_active = false;
                    self.receiver = None;
                }
                Event::CheckpointCompatFinished(Err(err)) => {
                    self.checkpoint_compat = None;
                    self.worker_active = false;
                    self.receiver = None;
                    self.status = format!("Checkpoint inspection failed: {err}");
                }
                Event::CheckpointDownloaded(Ok(ckpt)) => {
                    self.progress = None;
                    self.worker_active = false;
                    self.receiver = None;
                    self.forge_handoff_path = Some(ckpt.entry_path.clone());
                    self.status = format!(
                        "Downloaded {} Safetensors shard(s) ({:.2} GiB) -> opening in Q-Forge.",
                        ckpt.shard_count,
                        ckpt.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
                    );
                }
                Event::CheckpointDownloaded(Err(err)) => {
                    self.progress = None;
                    self.worker_active = false;
                    self.receiver = None;
                    self.status = format!("Checkpoint download failed: {err}");
                }
                Event::DownloadProgress(progress) => self.progress = Some(progress),
                Event::Downloaded(Ok(bundle)) => {
                    self.qmf_path = bundle.qmf_path.display().to_string();
                    self.config_path = bundle.config_path.display().to_string();
                    self.tokenizer_path = bundle.tokenizer_path.display().to_string();
                    self.model_id = format!("{}:{}", bundle.repo_id, bundle.variant);
                    self.imported_path = Some(bundle.qmf_path.clone());
                    let qmf_sha = bundle
                        .files
                        .iter()
                        .find(|f| f.name == bundle.variant)
                        .map(|f| f.sha256.clone());
                    let mut reg = ModelRegistry::load_default();
                    if reg
                        .register_local_path(
                            &bundle.qmf_path,
                            Some(&self.model_id),
                            Some(&bundle.config_path),
                            Some(&bundle.tokenizer_path),
                            Some(bundle.repo_id.clone()),
                            Some(bundle.revision.clone()),
                            Some(bundle.variant.trim_end_matches(".qmf").to_owned()),
                            qmf_sha,
                            true,
                        )
                        .is_ok()
                    {
                        let _ = reg.save_default();
                        self.qhub_models = reg.models;
                    }
                    self.progress = None;
                    self.worker_active = false;
                    self.receiver = None;
                    self.status = format!(
                        "Verified {} bytes from {} at {} and registered in Q-Hub.",
                        bundle.total_bytes, bundle.repo_id, bundle.revision
                    );
                }
                Event::AgentStep(step) => {
                    self.agent_steps.push(step);
                }
                Event::Downloaded(Err(error)) => {
                    self.progress = None;
                    self.worker_active = false;
                    self.receiver = None;
                    self.status = format!("Download/import failed safely: {error}");
                }
                Event::Loaded(Ok(service)) => {
                    self.context_limit = service.lock().ok().map(|loaded| loaded.context_limit());
                    self.context_tokenizer = None;
                    self.context_preview_dirty = true;
                    self.show_model_drawer = false;
                    save_last_model_prefs(&LastModelPrefs {
                        qmf_path: self.qmf_path.clone(),
                        config_path: self.config_path.clone(),
                        tokenizer_path: self.tokenizer_path.clone(),
                        model_id: self.model_id.clone(),
                        use_gpu: self.use_gpu,
                        use_int8_kv: self.use_int8_kv,
                        context_limit_override: self.context_limit_override,
                    });
                    self.service = Some(service);
                    self.worker_active = false;
                    self.receiver = None;
                    self.status = "Q-Core model loaded; desktop chat and optional QML Serve share this single GPU/split residency.".to_owned();
                }
                Event::Loaded(Err(error)) => {
                    self.worker_active = false;
                    self.receiver = None;
                    self.status = format!("Q-Core load failed: {error}");
                }
                Event::ChatText {
                    conversation_id,
                    text,
                } => {
                    if let Some(conversation) = self
                        .conversations
                        .iter_mut()
                        .find(|c| c.id == conversation_id)
                        && let Some(last) = conversation.messages.last_mut()
                        && last.role == "assistant"
                    {
                        last.content.push_str(&text);
                    }
                }
                Event::ChatFinished {
                    conversation_id,
                    result,
                } => {
                    self.worker_active = false;
                    self.chat_cancel = None;
                    self.context_preview_dirty = true;
                    match result {
                        Ok(metrics) => {
                            self.latest_metrics = Some((conversation_id, metrics));
                            self.status = "Response complete.".to_owned();
                        }
                        Err(error) => {
                            self.status = format!("Generation stopped or failed: {error}")
                        }
                    }
                    if let Some(conversation) = self
                        .conversations
                        .iter_mut()
                        .find(|c| c.id == conversation_id)
                    {
                        conversation.updated_unix = now_unix();
                    }
                    self.save();
                }
                Event::ComparisonProgress(message) => {
                    self.status = message;
                }
                Event::ComparisonFinished(Ok(report)) => {
                    let completed = report
                        .variants
                        .iter()
                        .filter(|variant| variant.outcome == "completed")
                        .count();
                    let total = report.variants.len();
                    let run_outcome = report.run_outcome.clone();
                    self.comparison_report = Some(report);
                    self.comparison_cancel = None;
                    self.worker_active = false;
                    self.receiver = None;
                    self.status = format!(
                        "Comparison {run_outcome}: {completed}/{total} variant(s) completed; all outcomes are retained in the report."
                    );
                }
                Event::ComparisonFinished(Err(error)) => {
                    self.comparison_cancel = None;
                    self.worker_active = false;
                    self.receiver = None;
                    self.status = format!("Comparison did not produce a report: {error}");
                }
            }
        }
        self.poll_standalone_service();
    }

    fn poll_standalone_service(&mut self) {
        if let Some(child) = self.standalone_child.as_mut() {
            match child.try_wait() {
                Ok(Some(status)) => {
                    self.standalone_child = None;
                    self.standalone_addr = None;
                    self.standalone_model = None;
                    self.server_message = format!("Standalone QML Serve exited ({status}).");
                }
                Err(error) => {
                    self.server_message =
                        format!("Could not inspect standalone service process: {error}");
                }
                Ok(None) => {}
            }
        }
        if self.worker_active
            || self.service.is_some()
            || self.serve_handle.is_some()
            || self.last_server_poll.elapsed() < Duration::from_secs(2)
        {
            return;
        }
        self.last_server_poll = Instant::now();
        let address = self.standalone_addr.unwrap_or_else(|| {
            read_daemon_discovery(&default_app_data_dir())
                .and_then(|d| d.addr.parse::<SocketAddr>().ok())
                .unwrap_or_else(|| SocketAddr::from(([127, 0, 0, 1], self.standalone_port)))
        });
        let tok = read_daemon_token(&default_app_data_dir());
        match QmlServeClient::with_token(address, tok).and_then(|client| client.health()) {
            Ok(model) => {
                self.standalone_addr = Some(address);
                self.standalone_model = Some(model.clone());
                self.server_message =
                    format!("Standalone loopback QML Serve active at {address} · model {model}.");
            }
            Err(_) if self.standalone_child.is_some() => {
                let pid = self
                    .standalone_child
                    .as_ref()
                    .map(Child::id)
                    .unwrap_or_default();
                self.standalone_addr = Some(address);
                self.standalone_model = None;
                self.server_message = format!(
                    "Standalone Q-Core child PID {pid} is loading; the desktop model has been released."
                );
            }
            Err(_) => {
                if self.standalone_addr == Some(address) {
                    self.standalone_addr = None;
                    self.standalone_model = None;
                    self.server_message = "Standalone QML Serve is not responding.".into();
                }
            }
        }
    }

    fn start_hub_search(&mut self, ctx: &egui::Context) {
        if self.worker_active {
            return;
        }
        let query = self.hub_query.trim().to_owned();
        if query.is_empty() {
            self.status = "Enter a repository or model search term first.".into();
            return;
        }
        let (sender, receiver) = mpsc::channel();
        self.receiver = Some(receiver);
        self.worker_active = true;
        self.hub_inventory = None;
        self.status = format!("Searching public Hugging Face models for ‘{query}’…");
        let ctx = ctx.clone();
        let token = (!self.hub_token_in_memory.trim().is_empty())
            .then(|| self.hub_token_in_memory.trim().to_owned());
        thread::spawn(move || {
            let result = HuggingFaceClient::with_token(token)
                .and_then(|client| client.search_public_models(&query, HUB_SEARCH_LIMIT));
            let _ = sender.send(Event::HubSearchFinished(result));
            ctx.request_repaint();
        });
    }

    fn start_hub_inspection(&mut self, index: usize, ctx: &egui::Context) {
        if self.worker_active {
            return;
        }
        let Some(summary) = self.hub_results.get(index).cloned() else {
            self.status = "That search result is no longer available.".into();
            return;
        };
        if summary.gated && self.hub_token_in_memory.trim().is_empty() {
            self.status = "This Hub repository is gated; enter an optional in-memory Hugging Face token to inspect it, or choose a public ungated repository.".into();
            return;
        }
        let Some(revision) = summary.sha else {
            self.status = "Hugging Face did not return an immutable commit SHA; refusing to inspect an unpinned revision.".into();
            return;
        };
        self.repo_id = summary.id.clone();
        self.revision = revision.clone();
        self.qmf_filename.clear();
        self.hub_model_card = None;
        self.checkpoint_compat = None;
        let repo = summary.id;
        let (sender, receiver) = mpsc::channel();
        self.receiver = Some(receiver);
        self.worker_active = true;
        self.hub_inventory = None;
        self.status = format!("Inspecting {repo} at pinned commit {revision}…");
        let ctx = ctx.clone();
        let token = (!self.hub_token_in_memory.trim().is_empty())
            .then(|| self.hub_token_in_memory.trim().to_owned());
        thread::spawn(move || {
            let result = HuggingFaceClient::with_token(token)
                .and_then(|client| client.inspect_public_model(&repo, Some(&revision)));
            let _ = sender.send(Event::HubInventoryFinished(result));
            ctx.request_repaint();
        });
    }

    fn start_download(&mut self, ctx: &egui::Context) {
        if self.worker_active {
            return;
        }
        let repo = self.repo_id.trim().to_owned();
        let revision = self.revision.trim().to_owned();
        let filename = self.qmf_filename.trim().to_owned();
        let root = PathBuf::from(self.download_root.trim());
        if repo.is_empty()
            || revision.is_empty()
            || filename.is_empty()
            || root.as_os_str().is_empty()
        {
            self.status =
                "Repository, pinned revision, QMF filename, and destination are required.".into();
            return;
        }
        let (sender, receiver) = mpsc::channel();
        self.receiver = Some(receiver);
        self.worker_active = true;
        self.progress = None;
        self.download_cancel.store(false, Ordering::SeqCst);
        let cancel = Arc::clone(&self.download_cancel);
        self.status =
            "Inspecting pinned Hugging Face repository and preparing a verified bundle…".into();
        let ctx = ctx.clone();
        let token = (!self.hub_token_in_memory.trim().is_empty())
            .then(|| self.hub_token_in_memory.trim().to_owned());
        thread::spawn(move || {
            let result = HuggingFaceClient::with_token(token).and_then(|client| {
                client.download_qmf_bundle(
                    &repo,
                    Some(&revision),
                    &filename,
                    &root,
                    &cancel,
                    |progress| {
                        if progress.file_bytes == progress.file_total_bytes
                            || progress.file_bytes % (16 * 1024 * 1024) < 1024 * 1024
                        {
                            let _ = sender.send(Event::DownloadProgress(progress));
                            ctx.request_repaint();
                        }
                    },
                )
            });
            let _ = sender.send(Event::Downloaded(result));
            ctx.request_repaint();
        });
    }

    fn start_load(&mut self, ctx: &egui::Context) {
        if self.worker_active {
            return;
        }
        if let Some(reason) = model_load_block_reason(
            self.worker_active,
            self.service.is_some(),
            self.serve_handle.is_some(),
            self.standalone_child.is_some()
                || self.standalone_addr.is_some()
                || self.standalone_model.is_some(),
        ) {
            self.status = reason.to_owned();
            return;
        }
        let qmf = PathBuf::from(self.qmf_path.trim());
        let config = resolved_sidecar(
            &self.config_path,
            &qmf,
            &["runtime-config-1024.json", "config.json"],
        );
        let tokenizer = resolved_sidecar(&self.tokenizer_path, &qmf, &["tokenizer.json"]);
        if !qmf.is_file() || !config.is_file() || !tokenizer.is_file() {
            self.status = "Select a local .qmf and ensure its directory contains runtime-config-1024.json or config.json plus tokenizer.json.".into();
            return;
        }
        let backend = if self.use_gpu {
            QCoreBackend::Auto
        } else {
            QCoreBackend::Cpu
        };
        let kv_mode = if self.use_int8_kv {
            KvCacheMode::Int8
        } else {
            KvCacheMode::Fp64
        };
        let model_id = self.model_id.clone();
        let load_options = QCoreLoadOptions {
            context_limit_override: self.context_limit_override,
            vram_budget_bytes: None,
            ..QCoreLoadOptions::default()
        };
        let (sender, receiver) = mpsc::channel();
        self.receiver = Some(receiver);
        self.worker_active = true;
        self.status = format!(
            "Loading QMF into Q-Core ({backend:?}, KV={kv_mode:?}, ctx={}); uploading compressed weights to GPU…",
            self.context_limit_override
                .map_or_else(|| "auto".to_owned(), |c| c.to_string())
        );
        let ctx = ctx.clone();
        thread::spawn(move || {
            let loaded = CoreInferenceService::load_with_options(
                model_id,
                &qmf,
                &config,
                &tokenizer,
                backend,
                kv_mode,
                load_options,
            )
            .map(|service| Arc::new(Mutex::new(service)));
            let _ = sender.send(Event::Loaded(loaded));
            ctx.request_repaint();
        });
    }

    fn start_checkpoint_compat_check(&mut self, ctx: &egui::Context) {
        if self.worker_active {
            return;
        }
        let repo = self.repo_id.trim().to_owned();
        if repo.is_empty() {
            self.status = "Enter a Hugging Face repository ID first.".into();
            return;
        }
        let rev = (!self.revision.trim().is_empty()).then(|| self.revision.trim().to_owned());
        let token = (!self.hub_token_in_memory.trim().is_empty())
            .then(|| self.hub_token_in_memory.trim().to_owned());
        let (sender, receiver) = mpsc::channel();
        self.receiver = Some(receiver);
        self.worker_active = true;
        self.checkpoint_compat = None;
        self.status = format!("Inspecting {repo} config.json for Q-Forge compatibility…");
        let ctx = ctx.clone();
        thread::spawn(move || {
            let res = HuggingFaceClient::with_token(token)
                .and_then(|c| c.inspect_safetensors_checkpoint(&repo, rev.as_deref()));
            let _ = sender.send(Event::CheckpointCompatFinished(res));
            ctx.request_repaint();
        });
    }

    fn start_checkpoint_download(&mut self, ctx: &egui::Context) {
        if self.worker_active {
            return;
        }
        let repo = self.repo_id.trim().to_owned();
        let rev = (!self.revision.trim().is_empty()).then(|| self.revision.trim().to_owned());
        let root = PathBuf::from(self.download_root.trim());
        let token = (!self.hub_token_in_memory.trim().is_empty())
            .then(|| self.hub_token_in_memory.trim().to_owned());
        let (sender, receiver) = mpsc::channel();
        self.receiver = Some(receiver);
        self.worker_active = true;
        self.progress = None;
        self.download_cancel.store(false, Ordering::SeqCst);
        let cancel = Arc::clone(&self.download_cancel);
        self.status = format!("Downloading verified Safetensors checkpoint {repo} for Q-Forge…");
        let ctx = ctx.clone();
        thread::spawn(move || {
            let res = HuggingFaceClient::with_token(token).and_then(|c| {
                c.download_safetensors_checkpoint(&repo, rev.as_deref(), &root, &cancel, |p| {
                    if p.file_bytes == p.file_total_bytes
                        || p.file_bytes % (16 * 1024 * 1024) < 1024 * 1024
                    {
                        let _ = sender.send(Event::DownloadProgress(p));
                        ctx.request_repaint();
                    }
                })
            });
            let _ = sender.send(Event::CheckpointDownloaded(res));
            ctx.request_repaint();
        });
    }

    fn start_fetch_model_card(&mut self, ctx: &egui::Context) {
        if self.worker_active {
            return;
        }
        let repo = self.repo_id.trim().to_owned();
        let rev = if self.revision.trim().is_empty() {
            "main".to_owned()
        } else {
            self.revision.trim().to_owned()
        };
        let token = (!self.hub_token_in_memory.trim().is_empty())
            .then(|| self.hub_token_in_memory.trim().to_owned());
        let (sender, receiver) = mpsc::channel();
        self.receiver = Some(receiver);
        self.worker_active = true;
        let ctx = ctx.clone();
        thread::spawn(move || {
            let res =
                HuggingFaceClient::with_token(token).and_then(|c| c.fetch_model_card(&repo, &rev));
            let _ = sender.send(Event::HubCardFinished(res));
            ctx.request_repaint();
        });
    }

    fn unload_model(&mut self) {
        if self.worker_active {
            self.status = "Wait for the active operation to finish before unloading Q-Core.".into();
            return;
        }
        if self.service.is_none() {
            self.status = "No desktop-resident Q-Core model is loaded.".into();
            return;
        }
        if let Some(handle) = self.serve_handle.take() {
            handle.shutdown();
        }
        self.service = None;
        self.context_limit = None;
        self.context_tokenizer = None;
        self.context_preview = None;
        self.context_preview_dirty = true;
        self.latest_metrics = None;
        self.server_message =
            "Desktop Q-Core model unloaded; its in-process loopback listener is stopped.".into();
        self.status = "Q-Core model unloaded. Select another local bundle when ready.".into();
    }

    fn start_standalone_service(&mut self) {
        if self.worker_active || self.standalone_child.is_some() || self.standalone_addr.is_some() {
            return;
        }
        let Some(service) = self.service.as_ref() else {
            self.server_message =
                "Load a local QMF bundle before starting standalone QML Serve.".into();
            return;
        };
        let (model_id, context_limit, context_tokenizer) = match service.lock() {
            Ok(service) => (
                service.model_id().to_owned(),
                service.context_limit(),
                service.tokenizer_snapshot(),
            ),
            Err(_) => {
                self.server_message = "The loaded Q-Core service lock is poisoned.".into();
                return;
            }
        };
        self.context_limit = Some(context_limit);
        self.context_tokenizer = Some(context_tokenizer);
        self.context_preview_dirty = true;
        let qmf_path = PathBuf::from(self.qmf_path.trim());
        let config_path = resolved_sidecar(
            &self.config_path,
            &qmf_path,
            &["runtime-config-1024.json", "config.json"],
        );
        let tokenizer_path = resolved_sidecar(&self.tokenizer_path, &qmf_path, &["tokenizer.json"]);
        if !qmf_path.is_file() || !config_path.is_file() || !tokenizer_path.is_file() {
            self.server_message = "Standalone service requires the loaded QMF and its config/tokenizer sidecars to remain available.".into();
            return;
        }
        let address = SocketAddr::from(([127, 0, 0, 1], self.standalone_port));
        if self
            .serve_handle
            .as_ref()
            .is_some_and(|handle| handle.local_addr() == address)
            && let Some(handle) = self.serve_handle.take()
        {
            handle.shutdown();
        }
        if QmlServeClient::new(address)
            .and_then(|client| client.health())
            .is_ok()
        {
            self.standalone_addr = Some(address);
            self.standalone_model = Some("existing loopback service".into());
            self.server_message = format!(
                "A QML Serve endpoint already occupies {address}; no second service was started."
            );
            return;
        }
        if let Some(handle) = self.serve_handle.take() {
            handle.shutdown();
        }
        // Release the desktop's residency before the child begins loading the same weights.
        self.service = None;
        self.server_message =
            "Starting detached Q-Core child; desktop model residency has been released.".into();
        match spawn_standalone_service(
            &qmf_path,
            &config_path,
            &tokenizer_path,
            &model_id,
            self.standalone_port,
            if self.use_gpu {
                QCoreBackend::GpuFull
            } else {
                QCoreBackend::Cpu
            },
        ) {
            Ok(child) => {
                let pid = child.id();
                self.standalone_child = Some(child);
                self.standalone_addr = Some(address);
                self.standalone_model = None;
                self.server_message = format!(
                    "Detached Q-Core child PID {pid} is loading on loopback {address}; it is independent of desktop lifetime."
                );
                save_standalone_port(self.standalone_port);
            }
            Err(error) => {
                self.server_message = format!("Could not start detached QML Serve: {error}");
            }
        }
    }

    fn stop_standalone_service(&mut self) {
        if self.standalone_child.is_none() {
            if self.standalone_addr.take().is_some() {
                self.standalone_model = None;
                self.server_message =
                    "Disconnected from the existing loopback endpoint; its process was left running.".into();
            } else {
                self.server_message =
                    "No managed child or connected loopback endpoint to stop.".into();
            }
            return;
        }
        let address = self
            .standalone_addr
            .unwrap_or_else(|| SocketAddr::from(([127, 0, 0, 1], self.standalone_port)));
        let tok = read_daemon_token(&default_app_data_dir());
        match QmlServeClient::with_token(address, tok).and_then(|client| client.shutdown()) {
            Ok(()) => {
                self.server_message =
                    format!("Graceful shutdown requested from loopback {address}.");
                self.standalone_addr = None;
                self.standalone_model = None;
            }
            Err(error) => {
                if let Some(mut child) = self.standalone_child.take() {
                    let kill = child.kill();
                    let wait = child.wait();
                    self.standalone_addr = None;
                    self.standalone_model = None;
                    self.server_message = match (kill, wait) {
                        (Ok(()), Ok(status)) => format!(
                            "Service was not ready for graceful shutdown; stopped loading child ({status}): {error}"
                        ),
                        (Err(kill_error), _) => format!(
                            "Graceful shutdown failed ({error}); could not stop loading child: {kill_error}"
                        ),
                        (_, Err(wait_error)) => format!(
                            "Graceful shutdown failed ({error}); waiting for loading child failed: {wait_error}"
                        ),
                    };
                } else {
                    self.server_message = format!("Could not stop standalone QML Serve: {error}");
                }
            }
        }
    }

    fn start_comparison(&mut self, ctx: &egui::Context) {
        if self.worker_active {
            return;
        }
        if self.service.is_some()
            || self.serve_handle.is_some()
            || self.standalone_child.is_some()
            || self.standalone_addr.is_some()
            || self.standalone_model.is_some()
        {
            self.status = "Unload the desktop model and stop or disconnect any standalone endpoint before running a sequential Comparison.".into();
            return;
        }
        let prompt = self.comparison_prompt.trim().to_owned();
        if prompt.is_empty() {
            self.status = "Enter one prompt to send identically to every selected variant.".into();
            return;
        }
        if !(2..=8).contains(&self.comparison_variants.len()) {
            self.status = "Select between two and eight local QMF variants.".into();
            return;
        }
        let request = ChatCompletionRequest {
            messages: vec![ChatMessage::new("user", prompt)],
            system_prompt: Some(self.system_prompt.clone()),
            max_tokens: Some(self.max_tokens.clamp(1, 4096)),
            temperature: Some(self.temperature.clamp(0.0, 2.0)),
            top_p: Some(self.top_p.clamp(0.05, 1.0)),
            repeat_penalty: Some(self.repeat_penalty.clamp(0.8, 2.0)),
            seed: Some(0),
            stream: Some(true),
            ..ChatCompletionRequest::default()
        };
        let inputs = self.comparison_variants.clone();
        let backend = if self.use_gpu {
            QCoreBackend::GpuFull
        } else {
            QCoreBackend::Cpu
        };
        let cancel = Arc::new(AtomicBool::new(false));
        self.comparison_cancel = Some(Arc::clone(&cancel));
        self.comparison_report = None;
        self.status = "Comparison will hash each local QMF/sidecar, enforce shared checkpoint/config/tokenizer identity, then run variants sequentially.".into();
        let (sender, receiver) = mpsc::channel();
        self.receiver = Some(receiver);
        self.worker_active = true;
        let ctx = ctx.clone();
        thread::spawn(move || {
            let result =
                comparison::run_comparison(&inputs, request, backend, &cancel, |message| {
                    let _ = sender.send(Event::ComparisonProgress(message));
                    ctx.request_repaint();
                });
            let _ = sender.send(Event::ComparisonFinished(result));
            ctx.request_repaint();
        });
    }

    fn begin_chat(&mut self, ctx: &egui::Context, regenerate: bool) {
        if self.worker_active {
            return;
        }
        let target = if let Some(service) = self.service.as_ref().cloned() {
            ChatTarget::InProcess(service)
        } else if let (Some(address), Some(_model)) = (self.standalone_addr, &self.standalone_model)
        {
            ChatTarget::Loopback(address)
        } else {
            self.status = "Load a model or wait for standalone QML Serve health before starting a conversation.".into();
            return;
        };
        let prompt = self.composer.trim().to_owned();
        let user_content = if regenerate {
            None
        } else {
            if prompt.is_empty() && self.pending_attachments.is_empty() {
                return;
            }
            match build_user_message(&prompt, &self.pending_attachments) {
                Ok(content) => Some(content),
                Err(error) => {
                    self.status = format!("Could not prepare the user message: {error}");
                    return;
                }
            }
        };
        let context_turns = self.context_turns;
        if self.conversations.get(self.selected).is_none() {
            self.new_conversation();
        }
        let Some(conversation) = self.conversations.get_mut(self.selected) else {
            return;
        };
        if regenerate
            && conversation
                .messages
                .last()
                .is_some_and(|m| m.role == "assistant")
        {
            conversation.messages.pop();
        } else if let Some(content) = user_content {
            conversation
                .messages
                .push(ChatMessage::new("user", content));
            if conversation.title == "New conversation" {
                conversation.title = if prompt.is_empty() {
                    self.pending_attachments
                        .first()
                        .map(|attachment| format!("Attachment: {}", attachment.name))
                        .unwrap_or_else(|| "Attached text".into())
                } else {
                    prompt.chars().take(56).collect()
                };
            }
        }
        if conversation
            .messages
            .last()
            .is_none_or(|message| message.role != "user")
        {
            return;
        }
        conversation
            .messages
            .push(ChatMessage::new("assistant", ""));
        conversation.updated_unix = now_unix();
        let conversation_id = conversation.id;
        self.latest_metrics = None;
        let messages = select_recent_turns(
            &conversation.messages[..conversation.messages.len() - 1],
            context_turns,
        );
        self.composer.clear();
        self.pending_attachments.clear();
        self.context_preview_dirty = true;
        let is_agent = self.mode == Mode::Agent;
        let tools = if is_agent {
            let defs = enabled_tool_definitions(&self.agent_perms);
            (!defs.is_empty()).then_some(defs)
        } else {
            None
        };
        if is_agent {
            self.agent_steps.clear();
        }
        let agent_perms = self.agent_perms.clone();
        let request = ChatCompletionRequest {
            messages,
            system_prompt: Some(self.system_prompt.clone()),
            max_tokens: Some(self.max_tokens.clamp(1, 4096)),
            temperature: Some(self.temperature.clamp(0.0, 2.0)),
            top_p: Some(self.top_p.clamp(0.05, 1.0)),
            repeat_penalty: Some(self.repeat_penalty.clamp(0.8, 2.0)),
            seed: Some(0),
            stream: Some(true),
            tools,
            session_id: Some(format!("qsynapse-{conversation_id}")),
            ..ChatCompletionRequest::default()
        };
        let (sender, receiver) = mpsc::channel();
        self.receiver = Some(receiver);
        self.worker_active = true;
        let cancel = Arc::new(AtomicBool::new(false));
        self.chat_cancel = Some(Arc::clone(&cancel));
        self.status = if is_agent {
            "Agent Mode running bounded tool-enabled reasoning loop…".into()
        } else {
            "Q-Core is generating; output streams into this conversation.".into()
        };
        let ctx = ctx.clone();
        thread::spawn(move || {
            let result = if is_agent {
                run_agent_loop(
                    target,
                    request,
                    &agent_perms,
                    conversation_id,
                    &cancel,
                    &sender,
                    &ctx,
                )
            } else {
                let mut publish = |text: &str| {
                    let _ = sender.send(Event::ChatText {
                        conversation_id,
                        text: text.to_owned(),
                    });
                    ctx.request_repaint();
                    !cancel.load(Ordering::SeqCst)
                };
                match target {
                    ChatTarget::InProcess(service) => service
                        .lock()
                        .map_err(|_| "Q-Core service lock is poisoned".to_owned())
                        .and_then(|service| {
                            service
                                .generate_chat_cancellable(
                                    &request,
                                    qml_serve::service::next_completion_id(),
                                    &cancel,
                                    &mut publish,
                                )
                                .map(|response| format_chat_metrics(&response.qml_metrics))
                        }),
                    ChatTarget::Loopback(address) => {
                        let tok = read_daemon_token(&default_app_data_dir());
                        QmlServeClient::with_token(address, tok)
                            .and_then(|client| client.stream_chat(&request, &cancel, &mut publish))
                            .map(|response| format_remote_metrics(&response.metrics))
                    }
                }
            };
            let _ = sender.send(Event::ChatFinished {
                conversation_id,
                result,
            });
            ctx.request_repaint();
        });
        self.save();
    }

    fn new_conversation(&mut self) {
        let id = now_unix()
            .wrapping_mul(1_000_003)
            .wrapping_add(self.conversations.len() as u64);
        self.conversations.push(Conversation {
            id,
            title: "New conversation".into(),
            updated_unix: now_unix(),
            messages: Vec::new(),
            parent_id: None,
        });
        self.selected = self.conversations.len() - 1;
        self.rename_buffer.clear();
        self.pending_attachments.clear();
        self.context_preview_dirty = true;
        self.save();
    }

    fn choose_text_attachments(&mut self) {
        if self.worker_active {
            return;
        }
        let Some(paths) = rfd::FileDialog::new()
            .add_filter(
                "Supported UTF-8 text",
                &[
                    "txt", "md", "markdown", "rst", "csv", "tsv", "json", "yaml", "yml", "toml",
                    "xml", "html", "css", "js", "ts", "rs", "py", "log",
                ],
            )
            .pick_files()
        else {
            return;
        };
        let mut added = 0usize;
        let mut errors = Vec::new();
        for path in paths {
            if self.pending_attachments.len() >= MAX_TEXT_ATTACHMENTS {
                errors.push(format!(
                    "at most {MAX_TEXT_ATTACHMENTS} text files may be attached"
                ));
                break;
            }
            match read_text_attachment(&path) {
                Ok(attachment) => {
                    let existing = self
                        .pending_attachments
                        .iter()
                        .map(|item| item.content.len())
                        .sum::<usize>();
                    if existing.saturating_add(attachment.content.len())
                        > MAX_TEXT_ATTACHMENT_TOTAL_BYTES
                    {
                        errors.push(format!(
                            "{} would exceed the {} KiB combined attachment limit",
                            attachment.name,
                            MAX_TEXT_ATTACHMENT_TOTAL_BYTES / 1024
                        ));
                        continue;
                    }
                    self.pending_attachments.push(attachment);
                    added += 1;
                }
                Err(error) => errors.push(format!("{}: {error}", path.display())),
            }
        }
        self.context_preview_dirty = true;
        self.status = if errors.is_empty() {
            format!("Added {added} bounded UTF-8 text attachment(s).")
        } else {
            format!(
                "Added {added} text attachment(s); skipped: {}",
                errors.join("; ")
            )
        };
    }

    fn refresh_context_preview(&mut self) {
        self.context_preview_dirty = false;
        if self.worker_active {
            self.context_preview = Some(
                "Generation is in progress; measured prompt-token usage appears with the completed turn.".into(),
            );
            return;
        }
        if self.composer.trim().is_empty() && self.pending_attachments.is_empty() {
            self.context_preview =
                Some("Enter a message or attach text to preview context use.".into());
            return;
        }
        let user_content = match build_user_message(self.composer.trim(), &self.pending_attachments)
        {
            Ok(content) => content,
            Err(error) => {
                self.context_preview = Some(format!("Context preview unavailable: {error}"));
                return;
            }
        };
        let Some(conversation) = self.conversations.get(self.selected) else {
            self.context_preview = Some("Create a conversation to preview context use.".into());
            return;
        };
        let messages = prepare_context_messages(
            &conversation.messages,
            ChatMessage::new("user", user_content),
            self.context_turns,
        );
        let request = ChatCompletionRequest {
            messages,
            system_prompt: Some(self.system_prompt.clone()),
            max_tokens: Some(self.max_tokens.clamp(1, 4096)),
            temperature: Some(self.temperature.clamp(0.0, 2.0)),
            seed: Some(0),
            stream: Some(true),
            ..ChatCompletionRequest::default()
        };
        let estimate = if let Some(service) = &self.service {
            service
                .lock()
                .map_err(|_| "Q-Core service lock is poisoned".to_owned())
                .and_then(|service| {
                    service
                        .prompt_token_count(&request)
                        .map(|tokens| (tokens, service.context_limit()))
                })
        } else if let Some(tokenizer) = &self.context_tokenizer {
            count_chat_prompt_tokens(tokenizer, &request)
                .map(|tokens| (tokens, self.context_limit.unwrap_or_default()))
        } else {
            Err("load a local model or its tokenizer before requesting an exact preview".into())
        };
        self.context_preview = Some(match estimate {
            Ok((tokens, limit)) => context_usage_label(
                tokens,
                limit,
                self.max_tokens.clamp(1, 4096),
                self.context_turns,
            ),
            Err(error) => format!("Exact context preview unavailable: {error}"),
        });
    }

    fn draw_hub_discovery(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let busy = self.worker_active;
        let mut search_clicked = false;
        let mut inspect_index = None;
        let mut selected_qmf = None;
        let mut check_compat = false;
        let mut download_ckpt = false;
        let mut fetch_card = false;
        egui::CollapsingHeader::new("Discover Hugging Face models (QMF & Q-Forge Safetensors)")
            .default_open(!self.hub_results.is_empty() || self.hub_inventory.is_some())
            .open(self.hub_auto_expand.then_some(true))
            .show(ui, |ui| {
                ui.label("Search sends only your query. Inspecting fetches bounded metadata at a pinned commit SHA; weights download only when explicitly started.");
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut self.hub_query)
                            .hint_text("model or repository name (e.g. Qwen2.5-Coder)")
                            .desired_width(250.0),
                    );
                    if ui
                        .add_enabled(!busy, egui::Button::new("Search Hub"))
                        .clicked()
                    {
                        search_clicked = true;
                    }
                    ui.separator();
                    ui.label("HF Token (memory-only):");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.hub_token_in_memory)
                            .password(true)
                            .hint_text("optional, never saved to disk")
                            .desired_width(140.0),
                    );
                    if !self.hub_token_in_memory.is_empty() && ui.small_button("Clear").clicked() {
                        self.hub_token_in_memory.clear();
                    }
                });
                if busy {
                    ui.label("Hub metadata request in progress…");
                }
                if !self.hub_results.is_empty() {
                    ui.label(format!(
                        "{} result(s), sorted by Hub downloads (maximum {} per search)",
                        self.hub_results.len(),
                        HUB_SEARCH_LIMIT
                    ));
                    egui::ScrollArea::vertical()
                        .max_height(150.0)
                        .show_rows(ui, 26.0, self.hub_results.len(), |ui, rows| {
                            for index in rows {
                                let model = &self.hub_results[index];
                                ui.horizontal_wrapped(|ui| {
                                    ui.strong(&model.id);
                                    let revision = model
                                        .sha
                                        .as_deref()
                                        .filter(|sha| sha.len() == 40)
                                        .map(|sha| &sha[..12])
                                        .unwrap_or("SHA unavailable");
                                    ui.monospace(format!("commit {revision}"));
                                    ui.label(format!(
                                        "{} downloads · {} likes",
                                        model.downloads, model.likes
                                    ));
                                    if let Some(task) = &model.pipeline_tag {
                                        ui.label(task);
                                    }
                                    if model.gated {
                                        ui.label(RichText::new("GATED").color(Color32::YELLOW));
                                    }
                                    let enabled = !busy
                                        && (!model.gated || !self.hub_token_in_memory.trim().is_empty())
                                        && model.sha.is_some();
                                    if ui
                                        .add_enabled(enabled, egui::Button::new("Inspect files"))
                                        .clicked()
                                    {
                                        inspect_index = Some(index);
                                    }
                                });
                            }
                        });
                }

                if let Some(info) = &self.hub_inventory {
                    ui.separator();
                    ui.horizontal_wrapped(|ui| {
                        ui.strong(format!("Pinned file inventory · {}", info.id));
                        if ui
                            .add_enabled(!busy, egui::Button::new("Check Q-Forge Compatibility"))
                            .clicked()
                        {
                            check_compat = true;
                        }
                        if ui
                            .add_enabled(!busy, egui::Button::new("Model Card"))
                            .clicked()
                        {
                            fetch_card = true;
                        }
                    });
                    ui.monospace(format!("Commit SHA: {}", info.sha));
                    if let Some(license) = info
                        .card_data
                        .as_ref()
                        .and_then(|card| card.get("license"))
                        .and_then(serde_json::Value::as_str)
                    {
                        ui.label(format!("Hub card license metadata: {license}"));
                    }
                    if let Some(compat) = &self.checkpoint_compat {
                        ui.group(|ui| {
                            let badge_color = if compat.compatible {
                                Color32::from_rgb(98, 224, 178)
                            } else {
                                Color32::from_rgb(245, 165, 92)
                            };
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    RichText::new(if compat.compatible {
                                        "Q-FORGE SUPPORTED"
                                    } else {
                                        "UNSUPPORTED ARCHITECTURE"
                                    })
                                    .strong()
                                    .color(badge_color),
                                );
                                ui.label(format!(
                                    "{} · {} shard(s) · {:.2} GiB (est. QMR-200 {:.2} GiB / INT3 {:.2} GiB) · {}",
                                    compat.architecture,
                                    compat.shard_count,
                                    compat.total_checkpoint_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                                    compat.estimated_qmr200_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                                    compat.estimated_int3_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                                    compat.reason
                                ));
                            });
                            if compat.compatible
                                && ui
                                    .add_enabled(
                                        !busy,
                                        egui::Button::new("Download Safetensors Checkpoint -> Open in Q-Forge"),
                                    )
                                    .clicked()
                            {
                                download_ckpt = true;
                            }
                        });
                    }
                    if let Some(card) = &self.hub_model_card {
                        egui::CollapsingHeader::new("Hugging Face Model Card (README.md)")
                            .default_open(true)
                            .show(ui, |ui| {
                                egui::ScrollArea::vertical().max_height(180.0).show(ui, |ui| {
                                    show_markdown(ui, card);
                                });
                            });
                    }
                    ui.label(format!(
                        "{} file(s) at this revision. Verified root-level .qmf files can be imported directly; Safetensors checkpoints can be checked & downloaded for Q-Forge.",
                        info.siblings.len()
                    ));
                    if info.siblings.is_empty() {
                        ui.label("The Hub returned no repository files at this commit.");
                    } else {
                        egui::ScrollArea::vertical()
                            .max_height(200.0)
                            .show_rows(ui, 24.0, info.siblings.len(), |ui, rows| {
                                for index in rows {
                                    let file = &info.siblings[index];
                                    ui.horizontal_wrapped(|ui| {
                                        ui.monospace(&file.rfilename);
                                        let size = file
                                            .size
                                            .or_else(|| file.lfs.as_ref().map(|lfs| lfs.size))
                                            .map(|bytes| format!("{bytes} bytes"))
                                            .unwrap_or_else(|| "size unavailable".into());
                                        ui.label(size);
                                        if let Some(lfs) = &file.lfs {
                                            ui.monospace(format!("LFS SHA-256 {}…", &lfs.sha256[..12]))
                                                .on_hover_text(&lfs.sha256);
                                        }
                                        if is_verified_importable_hub_qmf_file(file) {
                                            let label = if self.qmf_filename == file.rfilename {
                                                "Selected"
                                            } else {
                                                "Use this QMF"
                                            };
                                            if ui
                                                .add_enabled(!busy, egui::Button::new(label))
                                                .clicked()
                                            {
                                                selected_qmf = Some(file.rfilename.clone());
                                            }
                                        } else if is_importable_hub_qmf_filename(&file.rfilename) {
                                            ui.weak("No LFS SHA-256; this QMF cannot be verified for import.");
                                        }
                                    });
                                }
                            });
                    }
                }
            });
        if search_clicked {
            self.start_hub_search(ctx);
        }
        if let Some(index) = inspect_index {
            self.start_hub_inspection(index, ctx);
        }
        if let Some(filename) = selected_qmf {
            self.qmf_filename = filename;
        }
        if check_compat {
            self.start_checkpoint_compat_check(ctx);
        }
        if fetch_card {
            self.start_fetch_model_card(ctx);
        }
        if download_ckpt {
            self.start_checkpoint_download(ctx);
        }
    }

    fn draw_model_panel(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.horizontal(|ui| {
            ui.heading(
                RichText::new("MODELS • SETTINGS & QML SERVE")
                    .size(16.0)
                    .strong()
                    .color(theme::AMETHYST),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("Close ✕").clicked() {
                    self.show_model_drawer = false;
                }
            });
        });
        ui.weak("Drag & drop any .qmf file anywhere onto Q-Synapse, or click Mount on a discovered card below.");
        ui.add_space(4.0);

        // Discovered Local QMF Cards (D:\QML-TITAN\compressed-qmf, D:\QML-HF-PUBLISH, Q-Hub)
        ui.horizontal(|ui| {
            ui.strong("Discovered Local Artifacts");
            if ui.small_button("Rescan").clicked() {
                self.refresh_qhub();
            }
            ui.weak(format!("({})", self.discovered_qmfs.len()));
        });
        let mut mount_card: Option<DiscoveredQmf> = None;
        let can_load_now = model_load_block_reason(
            self.worker_active,
            self.service.is_some(),
            self.serve_handle.is_some(),
            self.standalone_child.is_some()
                || self.standalone_addr.is_some()
                || self.standalone_model.is_some(),
        )
        .is_none();
        if self.discovered_qmfs.is_empty() {
            ui.weak(
                "No local .qmf files found in standard folders. Use Q-Hub or Choose QMF below.",
            );
        } else {
            egui::ScrollArea::vertical()
                .id_salt("discovered_qmf_cards")
                .max_height(125.0)
                .show(ui, |ui| {
                    for item in &self.discovered_qmfs {
                        let gib = item.qmf_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                        let fits_full = gib < 6.2;
                        let is_selected = self.qmf_path == item.qmf_path.display().to_string();
                        let card_frame = if is_selected {
                            theme::accent_card()
                        } else {
                            theme::glass_card()
                        };
                        card_frame.show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.vertical(|ui| {
                                    ui.label(RichText::new(&item.id).strong().size(14.0).color(
                                        if is_selected {
                                            theme::CYAN
                                        } else {
                                            theme::TEXT_PRIMARY
                                        },
                                    ));
                                    ui.horizontal_wrapped(|ui| {
                                        theme::pill_badge(
                                            ui,
                                            &item.representation,
                                            theme::AMETHYST,
                                        );
                                        ui.label(
                                            RichText::new(format!(
                                                "{gib:.2} GiB · {:.3} bpp",
                                                item.effective_bpp
                                            ))
                                            .monospace()
                                            .size(12.0)
                                            .color(theme::TEXT_MUTED),
                                        );
                                        theme::pill_badge(
                                            ui,
                                            if fits_full {
                                                "Full GPU Fit"
                                            } else {
                                                "Split GPU+CPU"
                                            },
                                            if fits_full {
                                                theme::EMERALD
                                            } else {
                                                theme::AMBER
                                            },
                                        );
                                    });
                                });
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if item.ready {
                                            if ui
                                                .add_enabled(
                                                    can_load_now
                                                        || self.service.is_none()
                                                            && !self.worker_active,
                                                    egui::Button::new("Mount").small(),
                                                )
                                                .clicked()
                                            {
                                                mount_card = Some(item.clone());
                                            }
                                        } else {
                                            theme::pill_badge(ui, "Needs config", theme::CRIMSON);
                                        }
                                    },
                                );
                            });
                        });
                        ui.add_space(4.0);
                    }
                });
        }
        if let Some(card) = mount_card {
            self.qmf_path = card.qmf_path.display().to_string();
            self.config_path = card.config_path.display().to_string();
            self.tokenizer_path = card.tokenizer_path.display().to_string();
            self.model_id = card.id;
            if self.service.is_some() && !self.worker_active {
                self.unload_model();
            }
            self.start_load(ctx);
            return;
        }
        ui.separator();

        // Shared Q-Hub Local Model Registry
        let mut selected_entry: Option<RegisteredModel> = None;
        let mut forget_id: Option<String> = None;
        let mut import_local = false;
        let mut refresh_clicked = false;
        egui::CollapsingHeader::new(format!(
            "Shared Q-Hub Local Registry ({} model{})",
            self.qhub_models.len(),
            if self.qhub_models.len() == 1 { "" } else { "s" }
        ))
        .default_open(false)
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                if ui.small_button("Refresh Q-Hub").clicked() {
                    refresh_clicked = true;
                }
                if ui
                    .add_enabled(!self.worker_active, egui::Button::new("Register local QMF…").small())
                    .clicked()
                {
                    import_local = true;
                }
                ui.weak("Shared with `qml list`, `qml run`, and `qml serve` CLI commands.");
            });
            if self.qhub_models.is_empty() {
                ui.weak("No registered models yet. Download from Hugging Face, forge in Q-Forge, or click Register local QMF.");
            } else {
                egui::ScrollArea::vertical().max_height(130.0).show(ui, |ui| {
                    for entry in &self.qhub_models {
                        ui.horizontal_wrapped(|ui| {
                            let is_sel = self.model_id == entry.id;
                            ui.label(
                                RichText::new(&entry.id)
                                    .strong()
                                    .color(if is_sel {
                                        Color32::from_rgb(112, 232, 198)
                                    } else {
                                        Color32::from_rgb(218, 224, 240)
                                    }),
                            );
                            ui.monospace(format!(
                                "{} · {:.2} GiB · {:.2} bpp",
                                entry.representation,
                                entry.qmf_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                                entry.bits_per_parameter
                            ));
                            if ui
                                .add_enabled(!self.worker_active, egui::Button::new("Select").small())
                                .clicked()
                            {
                                selected_entry = Some(entry.clone());
                            }
                            if ui
                                .add_enabled(!self.worker_active, egui::Button::new("Forget").small())
                                .on_hover_text("Remove from Q-Hub registry (never deletes external user files)")
                                .clicked()
                            {
                                forget_id = Some(entry.id.clone());
                            }
                        });
                    }
                });
            }
        });
        if refresh_clicked {
            self.refresh_qhub();
        }
        if let Some(entry) = selected_entry {
            self.select_qhub_model(&entry);
        }
        if let Some(id) = forget_id {
            let mut reg = ModelRegistry::load_default();
            match reg.remove(&id, false) {
                Ok(_) => {
                    let _ = reg.save_default();
                    self.qhub_models = reg.models;
                    self.status =
                        format!("Removed '{id}' from Q-Hub registry (files kept on disk).");
                }
                Err(err) => self.status = format!("Could not remove '{id}': {err}"),
            }
        }
        if import_local
            && let Some(qmf) = rfd::FileDialog::new()
                .add_filter("QMF model", &["qmf"])
                .pick_file()
        {
            let mut reg = ModelRegistry::load_default();
            match reg.register_local_path(&qmf, None, None, None, None, None, None, None, false) {
                Ok(entry) => {
                    let _ = reg.save_default();
                    self.qhub_models = reg.models;
                    self.select_qhub_model(&entry);
                }
                Err(err) => self.status = format!("Could not register local QMF: {err}"),
            }
        }

        self.draw_hub_discovery(ui, ctx);
        egui::CollapsingHeader::new("Direct Hugging Face QMF download")
            .default_open(false)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Repo");
                    ui.text_edit_singleline(&mut self.repo_id);
                });
                ui.horizontal(|ui| {
                    ui.label("Commit");
                    ui.text_edit_singleline(&mut self.revision);
                });
                ui.horizontal(|ui| {
                    ui.label("QMF");
                    ui.text_edit_singleline(&mut self.qmf_filename);
                });
                ui.horizontal(|ui| {
                    ui.label("Save under");
                    ui.text_edit_singleline(&mut self.download_root);
                    if ui.button("Browse…").clicked()
                        && let Some(path) = rfd::FileDialog::new().pick_folder()
                    {
                        self.download_root = path.display().to_string();
                    }
                });
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(
                            !self.worker_active,
                            egui::Button::new("Download & verify bundle"),
                        )
                        .clicked()
                    {
                        self.start_download(ctx);
                    }
                    if self.worker_active
                        && self.progress.is_some()
                        && ui.button("Cancel download").clicked()
                    {
                        self.download_cancel.store(true, Ordering::SeqCst);
                    }
                });
                if let Some(progress) = &self.progress {
                    let fraction = if progress.total_total_bytes == 0 {
                        0.0
                    } else {
                        progress.total_bytes as f32 / progress.total_total_bytes as f32
                    };
                    ui.add(
                        egui::ProgressBar::new(fraction)
                            .show_percentage()
                            .text(format!(
                                "{} • {:.1} / {:.1} GiB",
                                progress.file,
                                progress.total_bytes as f64 / 1e9,
                                progress.total_total_bytes as f64 / 1e9
                            )),
                    );
                }
            });
        egui::CollapsingHeader::new("Use an existing local QMF bundle")
            .default_open(self.qmf_path.is_empty() && self.qhub_models.is_empty())
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label("QMF path");
                    ui.text_edit_singleline(&mut self.qmf_path);
                    if ui.button("Choose QMF…").clicked()
                        && let Some(path) = rfd::FileDialog::new()
                            .add_filter("QMF model", &["qmf"])
                            .pick_file()
                    {
                        self.qmf_path = path.display().to_string();
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Runtime config");
                    ui.text_edit_singleline(&mut self.config_path);
                    if ui.button("…").clicked()
                        && let Some(path) = rfd::FileDialog::new()
                            .add_filter("JSON config", &["json"])
                            .pick_file()
                    {
                        self.config_path = path.display().to_string();
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Tokenizer");
                    ui.text_edit_singleline(&mut self.tokenizer_path);
                    if ui.button("…").clicked()
                        && let Some(path) = rfd::FileDialog::new()
                            .add_filter("Tokenizer", &["json"])
                            .pick_file()
                    {
                        self.tokenizer_path = path.display().to_string();
                    }
                });
            });
        ui.horizontal_wrapped(|ui| {
            ui.label("Model ID");
            ui.add(egui::TextEdit::singleline(&mut self.model_id).desired_width(170.0));
            ui.label("Context");
            let ctx_label = match self.context_limit_override {
                None => "Auto (VRAM-safe)".to_owned(),
                Some(n) => format!("{n} tok"),
            };
            egui::ComboBox::from_id_salt("qsynapse_ctx_override")
                .selected_text(ctx_label)
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.context_limit_override, None, "Auto (VRAM-safe)");
                    for rung in [1024usize, 2048, 4096, 8192] {
                        ui.selectable_value(
                            &mut self.context_limit_override,
                            Some(rung),
                            format!("{rung} tokens"),
                        );
                    }
                });
        });
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut self.use_gpu, "Hardware GPU (Auto)")
                .on_hover_text(
                    "Uses Full-Resident GPU or Adaptive Split-Resident GPU+RAM automatically",
                );
            ui.checkbox(&mut self.use_int8_kv, "INT8 KV Cache")
                .on_hover_text(
                    "3.9x smaller KV cache for long contexts and 32B models on 8 GB GPUs",
                );
            if ui
                .add_enabled(
                    model_load_block_reason(
                        self.worker_active,
                        self.service.is_some(),
                        self.serve_handle.is_some(),
                        self.standalone_child.is_some()
                            || self.standalone_addr.is_some()
                            || self.standalone_model.is_some(),
                    )
                    .is_none(),
                    egui::Button::new("Load model"),
                )
                .clicked()
            {
                self.start_load(ctx);
            }
        });
        let mut unload_requested = false;
        if let Some(service) = &self.service {
            let (model_line, fallback_note) = service
                .lock()
                .map(|s| {
                    let b = s.backend();
                    (
                        format!(
                            "Loaded: {} · context {} · {} · VRAM {:.1} MiB · KV {:?}",
                            s.model_id(),
                            s.context_limit(),
                            b.backend,
                            b.vram_weight_bytes as f64 / (1024.0 * 1024.0),
                            s.kv_cache_mode()
                        ),
                        b.fallback_reason.clone(),
                    )
                })
                .unwrap_or_else(|_| ("Loaded service lock poisoned".into(), None));
            ui.label(RichText::new(model_line).color(Color32::from_rgb(98, 220, 185)));
            if let Some(reason) = fallback_note {
                ui.label(
                    RichText::new(format!("Backend fallback active: {reason}"))
                        .color(Color32::from_rgb(245, 182, 92)),
                );
            }
            ui.horizontal(|ui| {
                if self.serve_handle.is_none()
                    && ui
                        .button(format!("Start loopback QML Serve (:{DEFAULT_SERVE_PORT})"))
                        .clicked()
                {
                    match start_loopback_server(
                        Arc::clone(service),
                        SocketAddr::from(([127, 0, 0, 1], DEFAULT_SERVE_PORT)),
                    ) {
                        Ok(handle) => {
                            self.server_message = format!(
                                "Serving OpenAI & Ollama APIs on loopback {}",
                                handle.local_addr()
                            );
                            self.serve_handle = Some(handle);
                        }
                        Err(error) => {
                            self.server_message =
                                format!("Could not start loopback service: {error}")
                        }
                    }
                }
                if self.serve_handle.is_some() && ui.button("Stop QML Serve").clicked() {
                    if let Some(handle) = self.serve_handle.take() {
                        handle.shutdown();
                    }
                    self.server_message = "QML Serve stopped.".into();
                }
                if ui
                    .add_enabled(!self.worker_active, egui::Button::new("Unload model"))
                    .clicked()
                {
                    unload_requested = true;
                }
            });
        }
        if unload_requested {
            self.unload_model();
            return;
        }
        ui.separator();
        egui::CollapsingHeader::new("Standalone QML Serve lifecycle")
            .default_open(self.standalone_child.is_some() || self.standalone_model.is_some())
            .show(ui, |ui| {
                ui.label("Detached daemon binds strictly to 127.0.0.1 and serves OpenAI (/v1/*) + Ollama (/api/*) endpoints.");
                ui.horizontal(|ui| {
                    ui.label("Loopback port");
                    ui.add(egui::DragValue::new(&mut self.standalone_port).range(1024..=u16::MAX));
                    if ui
                        .add_enabled(
                            !self.worker_active
                                && self.service.is_some()
                                && self.serve_handle.is_none()
                                && self.standalone_child.is_none()
                                && self.standalone_addr.is_none(),
                            egui::Button::new("Start detached service"),
                        )
                        .clicked()
                    {
                        self.start_standalone_service();
                    }
                    if self.standalone_child.is_some() {
                        if ui
                            .add_enabled(
                                !self.worker_active,
                                egui::Button::new("Stop managed child service"),
                            )
                            .clicked()
                        {
                            self.stop_standalone_service();
                        }
                    } else if self.standalone_addr.is_some()
                        && ui.button("Disconnect existing endpoint").clicked()
                    {
                        self.stop_standalone_service();
                    }
                });
                if let Some(model) = &self.standalone_model {
                    ui.label(format!("Healthy loopback endpoint · model {model}"));
                } else if self.standalone_child.is_some() {
                    ui.label("Standalone child is starting; Chat becomes available after /health succeeds.");
                }
            });
        ui.label(RichText::new(&self.server_message).color(Color32::from_rgb(96, 196, 227)));
        let active_port = self
            .serve_handle
            .as_ref()
            .map(|h| h.local_addr().port())
            .or_else(|| self.standalone_addr.map(|a| a.port()))
            .unwrap_or(self.standalone_port);
        let curl_cmd = format!(
            "curl -s http://127.0.0.1:{active_port}/v1/chat/completions -H \"Content-Type: application/json\" -d '{{\"model\":\"{}\",\"messages\":[{{\"role\":\"user\",\"content\":\"Hello!\"}}]}}'",
            self.model_id
        );
        ui.horizontal(|ui| {
            ui.weak("OpenAI / Ollama curl snippet:");
            if ui.small_button("Copy curl").clicked() {
                ui.ctx().copy_text(curl_cmd.clone());
            }
        });
        theme::glass_card().show(ui, |ui| {
            ui.add(egui::Label::new(RichText::new(curl_cmd).monospace().size(12.0)).wrap());
        });
    }

    fn add_comparison_variant(&mut self) {
        if self.comparison_variants.len() >= 8 {
            self.status = "Comparison accepts at most eight variants per run.".into();
            return;
        }
        let Some(qmf_path) = rfd::FileDialog::new()
            .add_filter("QMF model", &["qmf"])
            .pick_file()
        else {
            return;
        };
        let parent = qmf_path.parent().unwrap_or_else(|| Path::new("."));
        let config_path = ["runtime-config-1024.json", "config.json"]
            .iter()
            .map(|name| parent.join(name))
            .find(|path| path.is_file())
            .unwrap_or_default();
        let tokenizer_path = parent.join("tokenizer.json");
        let label = qmf_path
            .file_stem()
            .and_then(|name| name.to_str())
            .unwrap_or("variant")
            .to_owned();
        self.comparison_variants.push(ComparisonBundleInput {
            label,
            qmf_path,
            config_path,
            tokenizer_path,
        });
    }

    fn draw_comparison(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.heading("Comparison laboratory & compression ladder");
        ui.label("Local QMF bundles only. One immutable prompt/settings request is reused for every model; each artifact is hashed, loaded, run, and released sequentially.");
        ui.weak("Admission requires matching declared model_id, byte-identical runtime config and tokenizer, plus distinct QMF hashes. Reference RTX 4070 charts below display measured titan-suite-v1 data plus live comparison overlays.");

        // Verified RTX 4070 empirical curve + live Comparison overlays
        ui.add_space(6.0);
        ui.columns(2, |cols| {
            theme::glass_card().show(&mut cols[0], |ui| {
                ui.strong("Decode Throughput (tok/s) vs Complete BPP");
                let qwen14b_speed_pts = vec![
                    [1.727, 15.90],
                    [1.750, 14.49],
                    [1.900, 13.30],
                    [2.000, 13.85],
                    [2.252, 8.20],
                    [3.252, 4.22],
                ];
                let mistral24b_speed_pts = vec![[2.250, 6.80], [2.750, 0.73], [3.251, 0.39]];
                let live_points: Vec<[f64; 2]> = self
                    .comparison_report
                    .as_ref()
                    .map(|rep| {
                        rep.variants
                            .iter()
                            .filter_map(|v| {
                                let bpp = v.artifact.as_ref()?.effective_file_bits_per_parameter;
                                let tps = v
                                    .metrics
                                    .as_ref()?
                                    .get("decode_tokens_per_second")?
                                    .as_f64()?;
                                Some([bpp, tps])
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                Plot::new("titan_cmp_speed_plot")
                    .height(210.0)
                    .include_y(0.0)
                    .include_y(18.0)
                    .x_axis_label("Effective bits / param")
                    .y_axis_label("Decode tok/s")
                    .legend(egui_plot::Legend::default())
                    .show(ui, |plot_ui| {
                        plot_ui.line(
                            Line::new(PlotPoints::new(qwen14b_speed_pts.clone()))
                                .name("Qwen2.5-14B Ladder (RTX 4070)")
                                .color(theme::CYAN)
                                .width(2.0_f32),
                        );
                        plot_ui.points(
                            Points::new(PlotPoints::new(qwen14b_speed_pts))
                                .name("14B Measured")
                                .color(theme::AMETHYST)
                                .radius(4.5_f32),
                        );
                        plot_ui.line(
                            Line::new(PlotPoints::new(mistral24b_speed_pts.clone()))
                                .name("Mistral-24B Ladder (RTX 4070)")
                                .color(Color32::from_rgb(245, 185, 66))
                                .width(2.0_f32),
                        );
                        plot_ui.points(
                            Points::new(PlotPoints::new(mistral24b_speed_pts))
                                .name("24B Measured")
                                .color(Color32::from_rgb(245, 185, 66))
                                .radius(4.5_f32),
                        );
                        if !live_points.is_empty() {
                            plot_ui.points(
                                Points::new(PlotPoints::new(live_points))
                                    .name("Live Run")
                                    .color(theme::EMERALD)
                                    .radius(5.0_f32),
                            );
                        }
                    });
            });
            theme::glass_card().show(&mut cols[1], |ui| {
                ui.strong("titan-suite-v1 Accuracy (%) vs Complete BPP");
                let qwen14b_acc_pts = vec![
                    [1.727, 58.3],
                    [1.750, 75.0],
                    [1.900, 75.0],
                    [2.000, 83.3],
                    [2.252, 91.7],
                    [3.252, 91.7],
                ];
                let mistral24b_acc_pts = vec![[2.250, 25.0], [2.750, 75.0], [3.251, 83.3]];
                Plot::new("titan_cmp_acc_plot")
                    .height(210.0)
                    .include_y(15.0)
                    .include_y(100.0)
                    .x_axis_label("Effective bits / param")
                    .y_axis_label("Accuracy (%)")
                    .legend(egui_plot::Legend::default())
                    .show(ui, |plot_ui| {
                        plot_ui.line(
                            Line::new(PlotPoints::new(qwen14b_acc_pts.clone()))
                                .name("Qwen2.5-14B Accuracy")
                                .color(theme::AMETHYST)
                                .width(2.0_f32),
                        );
                        plot_ui.points(
                            Points::new(PlotPoints::new(qwen14b_acc_pts))
                                .name("14B Measured")
                                .color(theme::CYAN)
                                .radius(4.5_f32),
                        );
                        plot_ui.line(
                            Line::new(PlotPoints::new(mistral24b_acc_pts.clone()))
                                .name("Mistral-24B Accuracy")
                                .color(Color32::from_rgb(245, 185, 66))
                                .width(2.0_f32),
                        );
                        plot_ui.points(
                            Points::new(PlotPoints::new(mistral24b_acc_pts))
                                .name("24B Measured")
                                .color(Color32::from_rgb(245, 185, 66))
                                .radius(4.5_f32),
                        );
                    });
            });
        });
        ui.add_space(6.0);

        let mut add_variant = false;
        let mut populate_local = false;
        let mut remove_variant = None;
        ui.horizontal_wrapped(|ui| {
            if ui
                .add_enabled(
                    !self.worker_active,
                    egui::Button::new("Add local QMF variant…"),
                )
                .clicked()
            {
                add_variant = true;
            }
            if ui
                .add_enabled(
                    !self.worker_active && !self.discovered_qmfs.is_empty(),
                    egui::Button::new("Auto-Populate Local Variants"),
                )
                .clicked()
            {
                populate_local = true;
            }
            ui.checkbox(&mut self.use_gpu, "Q-Core GPU for every variant");
            ui.label(format!("{}/8 variants", self.comparison_variants.len()));
        });
        if populate_local {
            let ready: Vec<&DiscoveredQmf> =
                self.discovered_qmfs.iter().filter(|d| d.ready).collect();
            if let Some(anchor) = ready.first() {
                let anchor_cfg = fs::read(&anchor.config_path).ok();
                self.comparison_variants.clear();
                for d in ready {
                    if self.comparison_variants.len() >= 8 {
                        break;
                    }
                    let same_cfg = anchor_cfg
                        .as_ref()
                        .is_some_and(|a| fs::read(&d.config_path).ok().as_ref() == Some(a));
                    if same_cfg {
                        self.comparison_variants.push(ComparisonBundleInput {
                            label: d.id.clone(),
                            qmf_path: d.qmf_path.clone(),
                            config_path: d.config_path.clone(),
                            tokenizer_path: d.tokenizer_path.clone(),
                        });
                    }
                }
                self.status = format!(
                    "Populated {} compatible local QMF variant(s) sharing runtime config.",
                    self.comparison_variants.len()
                );
            }
        }
        for (index, variant) in self.comparison_variants.iter_mut().enumerate() {
            ui.group(|ui| {
                ui.horizontal(|ui| {
                    ui.label("Label");
                    ui.text_edit_singleline(&mut variant.label);
                    if ui
                        .add_enabled(!self.worker_active, egui::Button::new("Remove"))
                        .clicked()
                    {
                        remove_variant = Some(index);
                    }
                });
                ui.monospace(format!("QMF: {}", variant.qmf_path.display()));
                ui.horizontal(|ui| {
                    ui.label(format!("Config: {}", variant.config_path.display()));
                    if ui
                        .add_enabled(!self.worker_active, egui::Button::new("Choose config…"))
                        .clicked()
                        && let Some(path) = rfd::FileDialog::new()
                            .add_filter("JSON config", &["json"])
                            .pick_file()
                    {
                        variant.config_path = path;
                    }
                });
                ui.horizontal(|ui| {
                    ui.label(format!("Tokenizer: {}", variant.tokenizer_path.display()));
                    if ui
                        .add_enabled(!self.worker_active, egui::Button::new("Choose tokenizer…"))
                        .clicked()
                        && let Some(path) = rfd::FileDialog::new()
                            .add_filter("Tokenizer", &["json"])
                            .pick_file()
                    {
                        variant.tokenizer_path = path;
                    }
                });
            });
        }
        if let Some(index) = remove_variant {
            self.comparison_variants.remove(index);
        }
        if add_variant {
            self.add_comparison_variant();
        }

        ui.separator();
        ui.label("Shared system prompt");
        ui.add_enabled(
            !self.worker_active,
            egui::TextEdit::multiline(&mut self.system_prompt).desired_rows(2),
        );
        ui.horizontal(|ui| {
            ui.add_enabled(
                !self.worker_active,
                egui::Slider::new(&mut self.max_tokens, 1..=1024).text("Maximum new tokens"),
            );
            ui.add_enabled(
                !self.worker_active,
                egui::Slider::new(&mut self.temperature, 0.0..=2.0).text("Temperature"),
            );
        });
        ui.label("One user prompt (no conversation history or attachments) is sent unchanged to every variant. Seed is fixed to 0; Q-Core backend selection is shared.");
        ui.add_enabled(
            !self.worker_active,
            egui::TextEdit::multiline(&mut self.comparison_prompt)
                .desired_rows(3)
                .desired_width(f32::INFINITY)
                .hint_text("Prompt to compare across the selected representations…"),
        );
        ui.horizontal(|ui| {
            ui.label("Expected answer substring (optional deterministic check):");
            ui.add(
                egui::TextEdit::singleline(&mut self.comparison_expected)
                    .desired_width(240.0)
                    .hint_text("e.g. 408 or def is_prime"),
            );
        });
        ui.weak("Resource preflight requires available RAM ≥ 2 × QMF file bytes + 4 GiB. This is a conservative heuristic, not a peak-memory guarantee; samples report system available RAM, not process RSS. Model loading itself is not interruptible.");

        let endpoint_busy = self.service.is_some()
            || self.serve_handle.is_some()
            || self.standalone_child.is_some()
            || self.standalone_addr.is_some()
            || self.standalone_model.is_some();
        ui.horizontal(|ui| {
            if ui
                .add_enabled(
                    !self.worker_active
                        && !endpoint_busy
                        && (2..=8).contains(&self.comparison_variants.len())
                        && !self.comparison_prompt.trim().is_empty(),
                    egui::Button::new("Run sequential Comparison"),
                )
                .clicked()
            {
                self.start_comparison(ctx);
            }
            if let Some(cancel) = &self.comparison_cancel
                && ui.button("Stop Comparison").clicked()
            {
                cancel.store(true, Ordering::SeqCst);
                self.status = "Comparison cancellation requested; current model load may finish before cancellation is observed.".into();
            }
        });
        ui.label(RichText::new(&self.status).color(Color32::from_rgb(105, 218, 187)));

        if let Some(report) = &self.comparison_report {
            ui.separator();
            ui.horizontal(|ui| {
                ui.heading("Reproducible run record");
                if ui.button("Export complete JSON…").clicked()
                    && let Some(path) = rfd::FileDialog::new()
                        .add_filter("JSON report", &["json"])
                        .set_file_name("qsynapse-comparison.json")
                        .save_file()
                {
                    match comparison::export_report(&path, report) {
                        Ok(()) => {
                            self.status = format!(
                                "Complete comparison record exported to {}.",
                                path.display()
                            )
                        }
                        Err(error) => {
                            self.status = format!("Comparison export failed safely: {error}")
                        }
                    }
                }
            });
            ui.monospace(format!(
                "Report schema {} · {} · created {} · requested backend {}",
                report.schema_version,
                report.run_outcome,
                report.created_unix,
                report.requested_backend
            ));
            ui.label(format!("Shared request: {} message(s), system prompt {} bytes, max tokens {:?}, temperature {:?}, seed {:?}", report.request.messages.len(), report.request.system_prompt.as_deref().unwrap_or("").len(), report.request.max_tokens, report.request.temperature, report.request.seed));
            let expected_needle = self.comparison_expected.trim().to_owned();
            theme::glass_card().show(ui, |ui| {
                egui::Grid::new("comparison_summary_table")
                    .striped(true)
                    .spacing([14.0, 6.0])
                    .show(ui, |ui| {
                        for h in [
                            "Variant",
                            "Outcome",
                            "BPP",
                            "Size",
                            "TTFT",
                            "Decode tok/s",
                            "Check",
                        ] {
                            ui.strong(h);
                        }
                        ui.end_row();
                        for r in &report.variants {
                            ui.label(&r.label);
                            ui.label(&r.outcome);
                            ui.monospace(r.artifact.as_ref().map_or_else(
                                || "n/a".into(),
                                |a| format!("{:.3}", a.effective_file_bits_per_parameter),
                            ));
                            ui.monospace(r.artifact.as_ref().map_or_else(
                                || "n/a".into(),
                                |a| format!("{:.2} GiB", a.qmf.bytes as f64 / 1073741824.0),
                            ));
                            let ttft = r
                                .metrics
                                .as_ref()
                                .and_then(|m| m.get("time_to_first_token_micros"))
                                .and_then(|v| v.as_u64())
                                .map_or_else(
                                    || "n/a".into(),
                                    |us| format!("{:.0} ms", us as f64 / 1e3),
                                );
                            let tps = r
                                .metrics
                                .as_ref()
                                .and_then(|m| m.get("decode_tokens_per_second"))
                                .and_then(|v| v.as_f64())
                                .map_or_else(|| "n/a".into(), |v| format!("{v:.2}"));
                            ui.monospace(ttft);
                            ui.monospace(tps);
                            let chk = if expected_needle.is_empty() {
                                "—"
                            } else if r.raw_response.contains(&expected_needle) {
                                "PASS"
                            } else {
                                "FAIL"
                            };
                            ui.colored_label(
                                if chk == "PASS" {
                                    theme::EMERALD
                                } else if chk == "FAIL" {
                                    theme::CRIMSON
                                } else {
                                    theme::TEXT_MUTED
                                },
                                chk,
                            );
                            ui.end_row();
                        }
                    });
            });
            for result in &report.variants {
                ui.collapsing(format!("{} · {}", result.label, result.outcome), |ui| {
                    if let Some(artifact) = &result.artifact {
                        ui.label(format!("Declared model: {} · architecture: {} · transform: {}", artifact.model_id, artifact.architecture, artifact.transformation));
                        ui.label(format!("QMF {} bytes · {:.4} whole-file bits/parameter · {} parameters · load {}", artifact.qmf.bytes, artifact.effective_file_bits_per_parameter, artifact.parameter_count, result.load_micros.map(|value| format!("{:.3}s", value as f64 / 1e6)).unwrap_or_else(|| "n/a".into())));
                        ui.monospace(format!("QMF SHA-256 {}", artifact.qmf.sha256));
                        ui.monospace(format!("Config SHA-256 {} · tokenizer SHA-256 {}", artifact.runtime_config.sha256, artifact.tokenizer.sha256));
                        ui.label(format!("Declared tensor representation mix: {}", artifact.representations.iter().map(|(name, count)| format!("{name}: {} tensors / {} params", count.tensors, count.parameters)).collect::<Vec<_>>().join(" · ")));
                    } else {
                        ui.weak("Artifact metadata and identity are unavailable because inspection did not complete.");
                    }
                    if let Some(tokens) = result.prompt_tokens {
                        ui.label(format!("Prompt tokens {tokens} · context limit {} · generation wall {}", result.context_limit.map_or_else(|| "n/a".into(), |value| value.to_string()), result.generation_wall_micros.map(|value| format!("{:.3}s", value as f64 / 1e6)).unwrap_or_else(|| "n/a".into())));
                    }
                    if let Some(metrics) = &result.metrics {
                        ui.monospace(format!("Measured Q-Core metrics: {metrics}"));
                    }
                    if let Some(backend) = &result.backend {
                        ui.label(format!("Backend: {} · GPU-resident operators {} · CPU fallback operators {} · reported GPU weight bytes {}", backend.backend, backend.gpu_resident_operators, backend.cpu_fallback_operators, backend.vram_weight_bytes));
                    }
                    for sample in &result.memory_samples {
                        ui.label(format!("RAM sample {}: {:.2}/{:.2} GiB available/total", sample.stage, sample.memory.available_ram_bytes as f64 / 1_073_741_824.0, sample.memory.total_ram_bytes as f64 / 1_073_741_824.0));
                    }
                    if let Some(note) = &result.note {
                        ui.weak(note);
                    }
                    ui.strong("Unedited response");
                    ui.horizontal(|ui| {
                        if ui.small_button("Copy raw response").clicked() {
                            ui.ctx().copy_text(result.raw_response.clone());
                        }
                    });
                    show_markdown(ui, &result.raw_response);
                });
            }
            for limitation in &report.limitations {
                ui.weak(limitation);
            }
        }
    }

    pub fn show(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        self.poll();
        if ui
            .selectable_label(self.scribe_open, "SCRIBE | LaTeX workspace")
            .clicked()
        {
            self.scribe_open = !self.scribe_open;
        }
        if self.scribe_open || self.scribe.busy() {
            ui.collapsing("Evaluate a local QMF with SCRIBE", |ui| {
                self.scribe_run.show(ui)
            });
            self.scribe.show(
                ui,
                if self.worker_active {
                    None
                } else {
                    self.service.clone()
                },
                ctx,
            );
            return;
        }
        if self.auto_load_pending && !self.worker_active && self.service.is_none() {
            self.auto_load_pending = false;
            self.start_load(ctx);
        }

        // Drag-and-drop local .qmf support directly into Q-Synapse
        let hovering_file = ctx.input(|i| !i.raw.hovered_files.is_empty());
        let dropped_files = ctx.input(|i| i.raw.dropped_files.clone());
        if let Some(dropped_qmf) = dropped_files.into_iter().find_map(|f| {
            f.path.filter(|p| {
                p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("qmf"))
            })
        }) {
            let (cfg, tok) = resolve_discovered_sidecars(&dropped_qmf);
            self.qmf_path = dropped_qmf.display().to_string();
            if cfg.is_file() {
                self.config_path = cfg.display().to_string();
            }
            if tok.is_file() {
                self.tokenizer_path = tok.display().to_string();
            }
            if let Some(stem) = dropped_qmf.file_stem().and_then(|s| s.to_str()) {
                self.model_id = stem.to_owned();
            }
            self.show_model_drawer = true;
            self.refresh_qhub();
            if !self.worker_active {
                if self.service.is_some() {
                    self.unload_model();
                }
                self.start_load(ctx);
            }
        }
        if hovering_file {
            theme::accent_card().show(ui, |ui| {
                ui.centered_and_justified(|ui| {
                    ui.label(
                        RichText::new("Drop a .qmf file to mount it in Q-Core")
                            .strong()
                            .size(16.0)
                            .color(theme::CYAN),
                    );
                });
            });
            ui.add_space(4.0);
        }

        ui.horizontal_wrapped(|ui| {
            ui.heading(
                RichText::new("Q-SYNAPSE")
                    .size(26.0)
                    .strong()
                    .color(Color32::from_rgb(223, 210, 255)),
            );
            ui.add_space(10.0);
            if let Some((model, backend, vram)) = self.loaded_model_summary() {
                let ctx_str = self
                    .context_limit
                    .map_or_else(String::new, |c| format!(" · ctx {c}"));
                let badge = if vram > 0 {
                    format!(
                        "● {model} · {backend}{ctx_str} · {:.1} MiB VRAM",
                        vram as f64 / (1024.0 * 1024.0)
                    )
                } else {
                    format!("● {model} · {backend}{ctx_str}")
                };
                ui.label(
                    RichText::new(badge)
                        .strong()
                        .size(14.0)
                        .color(theme::EMERALD),
                );
                if let Some(telem) = self.loaded_telemetry() {
                    theme::pill_badge(ui, telem.family_badge, theme::CYAN);
                    if let Some(moe) = telem.sparse_moe {
                        let active_b = moe.active_parameters_per_token as f64 / 1e9;
                        let total_b = moe.total_parameters as f64 / 1e9;
                        let pct = if moe.total_parameters > 0 {
                            100.0 * moe.active_parameters_per_token as f64
                                / moe.total_parameters as f64
                        } else {
                            0.0
                        };
                        theme::pill_badge(
                            ui,
                            &format!("ACTIVE {active_b:.2}B / {total_b:.2}B ({pct:.1}%)"),
                            theme::ULTRAVIOLET,
                        );
                        if moe.routing_steps > 0 {
                            theme::pill_badge(
                                ui,
                                &format!(
                                    "LRU HIT {:.1}% · SKIP {}",
                                    moe.expert_cache_hit_rate * 100.0,
                                    moe.experts_skipped
                                ),
                                theme::EMERALD,
                            );
                        }
                    }
                }
            } else {
                ui.label(
                    RichText::new("○ No model mounted (open Models & Settings or drop .qmf)")
                        .size(14.0)
                        .color(theme::TEXT_MUTED),
                );
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let focus_label = if self.minimal_mode {
                    "Minimal Focus: ON"
                } else {
                    "Immersive Mode"
                };
                if ui
                    .selectable_label(self.minimal_mode, focus_label)
                    .clicked()
                {
                    self.minimal_mode = !self.minimal_mode;
                }
                if self.mode != Mode::Comparison {
                    let drawer_label = if self.show_model_drawer {
                        "Models & Serve Drawer ▾"
                    } else {
                        "Models & Serve Drawer ▸"
                    };
                    if ui
                        .selectable_label(self.show_model_drawer, drawer_label)
                        .clicked()
                    {
                        self.show_model_drawer = !self.show_model_drawer;
                    }
                }
            });
        });
        if !self.minimal_mode {
            ui.label(
                RichText::new(
                    "Native independent local intelligence workspace • Q-Hub & local discovery • GPU/Split Q-Core & QML Serve",
                )
                .color(theme::TEXT_MUTED),
            );
        }
        ui.separator();
        ui.horizontal(|ui| {
            for (mode, label) in [
                (Mode::Chat, "Chat"),
                (Mode::Reasoning, "Reasoning"),
                (Mode::Agent, "Agent (Experimental)"),
                (Mode::Comparison, "Comparison"),
            ] {
                if ui.selectable_label(self.mode == mode, label).clicked() {
                    self.mode = mode;
                }
            }
        });
        ui.add_space(4.0);
        if self.mode == Mode::Comparison {
            egui::ScrollArea::vertical().show(ui, |ui| {
                self.draw_comparison(ui, ctx);
            });
            return;
        }
        if self.show_model_drawer {
            egui::SidePanel::right("qsynapse_models_drawer")
                .resizable(true)
                .default_width(430.0)
                .min_width(340.0)
                .max_width(540.0)
                .frame(
                    egui::Frame::new()
                        .fill(theme::PANEL_BG)
                        .stroke(egui::Stroke::new(1.0_f32, theme::BORDER_SUBTLE))
                        .inner_margin(egui::Margin::same(12)),
                )
                .show_inside(ui, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        self.draw_model_panel(ui, ctx);
                    });
                });
        }
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show_inside(ui, |ui| {
                if self.mode == Mode::Agent {
                    self.draw_agent_controls(ui);
                    ui.separator();
                }
                self.draw_chat(ui, ctx);
            });
    }

    fn draw_agent_controls(&mut self, ui: &mut egui::Ui) {
        ui.group(|ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("EXPERIMENTAL AGENT MODE • BOUNDED LOCAL TOOLS")
                        .strong()
                        .color(Color32::from_rgb(185, 160, 255)),
                );
                ui.label(
                    RichText::new("Shell / OS command execution is disabled by design.")
                        .small()
                        .color(Color32::from_rgb(245, 186, 102)),
                );
            });
            ui.horizontal_wrapped(|ui| {
                ui.checkbox(&mut self.agent_perms.allow_calculator, "Calculator");
                ui.checkbox(&mut self.agent_perms.allow_qhub_inventory, "Q-Hub Inventory");
                ui.checkbox(&mut self.agent_perms.allow_workspace_list, "Workspace List");
                ui.checkbox(&mut self.agent_perms.allow_workspace_read, "Workspace Read");
                ui.checkbox(&mut self.agent_perms.allow_workspace_search, "Workspace Search");
                ui.add(
                    egui::DragValue::new(&mut self.agent_perms.max_steps)
                        .range(1..=6)
                        .prefix("Max tool rounds: "),
                );
            });
            ui.horizontal_wrapped(|ui| {
                if ui.small_button("Authorize read-only workspace folder…").clicked()
                    && let Some(dir) = rfd::FileDialog::new().pick_folder()
                {
                    self.agent_perms.authorized_workspace = Some(dir);
                }
                if let Some(dir) = &self.agent_perms.authorized_workspace {
                    ui.monospace(format!("Authorized: {}", dir.display()));
                    if ui.small_button("Revoke").clicked() {
                        self.agent_perms.authorized_workspace = None;
                    }
                } else {
                    ui.weak("No workspace folder authorized (calculator & Q-Hub inventory remain available).");
                }
            });
            if !self.agent_steps.is_empty() {
                ui.separator();
                ui.strong(format!("Tool Activity ({} step{})", self.agent_steps.len(), if self.agent_steps.len() == 1 { "" } else { "s" }));
                egui::ScrollArea::vertical().max_height(150.0).show(ui, |ui| {
                    for step in &self.agent_steps {
                        ui.group(|ui| {
                            let badge = if !step.permitted {
                                RichText::new("DENIED").strong().color(Color32::from_rgb(244, 118, 124))
                            } else if step.succeeded {
                                RichText::new("OK").strong().color(Color32::from_rgb(98, 224, 184))
                            } else {
                                RichText::new("ERR").strong().color(Color32::from_rgb(245, 182, 92))
                            };
                            ui.horizontal_wrapped(|ui| {
                                ui.monospace(format!("#{}", step.step_index + 1));
                                ui.strong(&step.tool_name);
                                ui.label(badge);
                                ui.monospace(&step.arguments_json);
                            });
                            let preview: String = step.output.chars().take(480).collect();
                            ui.label(RichText::new(preview).monospace().size(12.0).color(Color32::from_rgb(186, 198, 224)));
                        });
                    }
                });
            }
        });
    }

    fn branch_conversation(&mut self, from_index: usize, up_to_message: usize) {
        let Some(src) = self.conversations.get(from_index).cloned() else {
            return;
        };
        let end = up_to_message.min(src.messages.len());
        let id = now_unix()
            .wrapping_mul(1_000_003)
            .wrapping_add(self.conversations.len() as u64)
            .wrapping_add(7);
        self.conversations.push(Conversation {
            id,
            title: format!("{} · branch", src.title),
            updated_unix: now_unix(),
            messages: src.messages[..end].to_vec(),
            parent_id: Some(src.id),
        });
        self.selected = self.conversations.len() - 1;
        self.rename_buffer.clear();
        self.pending_attachments.clear();
        self.confirm_delete_id = None;
        self.context_preview_dirty = true;
        self.follow_stream_bottom = true;
        self.save();
    }

    fn draw_chat(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let selected_conversation_id = self.conversations.get(self.selected).map(|c| c.id);
        let model_summary = self.loaded_model_summary();
        let model_telemetry = self.loaded_telemetry();
        let reasoning_mode = self.mode == Mode::Reasoning;

        // Clean obsidian/amethyst outer container (#0D0B14)
        egui::Frame::new()
            .fill(palette::BG_PRIMARY)
            .corner_radius(egui::CornerRadius::same(12))
            .inner_margin(egui::Margin::same(10))
            .show(ui, |ui| {
                // Header bar (#171320): sidebar toggle, title, real model badge, inspector toggle
                let header_title = self
                    .conversations
                    .get(self.selected)
                    .map(|c| {
                        if c.parent_id.is_some() {
                            format!("{}  (branch)", c.title)
                        } else {
                            c.title.clone()
                        }
                    })
                    .unwrap_or_else(|| "New conversation".into());

                palette::header_frame().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        let sb_lbl = if self.sidebar_open { "« Chats" } else { "» Chats" };
                        if ui
                            .small_button(RichText::new(sb_lbl).color(palette::TEXT_SECONDARY))
                            .on_hover_text("Toggle conversation sidebar")
                            .clicked()
                        {
                            self.sidebar_open = !self.sidebar_open;
                        }
                        ui.separator();
                        ui.label(
                            RichText::new(&header_title)
                                .strong()
                                .size(15.0)
                                .color(palette::TEXT_PRIMARY),
                        );
                        ui.add_space(6.0);
                        if let Some((mid, backend, vram_b)) = &model_summary {
                            if ui.available_width() >= 280.0 {
                                let fam = model_telemetry
                                    .as_ref()
                                    .map(|t| t.family_badge)
                                    .unwrap_or("NATIVE");
                                let badge_txt = if *vram_b > 0 {
                                    format!(
                                        "{mid} · {fam} · {backend} ({:.0} MiB)",
                                        *vram_b as f64 / (1024.0 * 1024.0)
                                    )
                                } else {
                                    format!("{mid} · {fam} · {backend}")
                                };
                                theme::pill_badge(ui, &badge_txt, palette::ACCENT_VIOLET);
                            }
                        } else if ui.available_width() >= 260.0 {
                            theme::pill_badge(ui, "No model loaded", theme::AMBER);
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let insp_lbl = if self.inspector_open {
                                "Hide Inspector"
                            } else {
                                "Inspector"
                            };
                            if ui
                                .small_button(RichText::new(insp_lbl).color(theme::CYAN))
                                .on_hover_text("Toggle Runtime Intelligence Inspector")
                                .clicked()
                            {
                                self.inspector_open = !self.inspector_open;
                            }
                            let drawer_lbl = if self.show_model_drawer {
                                "Hide Models"
                            } else {
                                "Models"
                            };
                            if ui
                                .small_button(RichText::new(drawer_lbl).color(palette::TEXT_SECONDARY))
                                .on_hover_text("Toggle Q-Hub / Local Model Drawer")
                                .clicked()
                            {
                                self.show_model_drawer = !self.show_model_drawer;
                            }
                        });
                    });
                });

                ui.add_space(8.0);

                // Three-region horizontal workspace
                let mut regenerate = false;
                let mut resend_edited: Option<(usize, String)> = None;
                let mut branch_at: Option<usize> = None;

                ui.horizontal_top(|ui| {
                    // Region 1: Collapsible Left Sidebar (#14111E)
                    if self.sidebar_open {
                        ui.allocate_ui_with_layout(
                            egui::vec2(248.0, ui.available_height()),
                            egui::Layout::top_down(egui::Align::LEFT),
                            |ui| {
                                palette::sidebar_frame().show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new("Q-SYNAPSE")
                                                .strong()
                                                .size(13.5)
                                                .color(palette::ACCENT_VIOLET),
                                        );
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                if ui
                                                    .button(
                                                        RichText::new("+ New Chat")
                                                            .color(palette::TEXT_PRIMARY),
                                                    )
                                                    .clicked()
                                                {
                                                    self.new_conversation();
                                                }
                                            },
                                        );
                                    });
                                    ui.add_space(4.0);
                                    ui.add(
                                        egui::TextEdit::singleline(&mut self.search)
                                            .desired_width(f32::INFINITY)
                                            .hint_text("Search conversations…"),
                                    );
                                    ui.add_space(4.0);
                                    let query = self.search.to_lowercase();
                                    let list_h = (ui.available_height() - 210.0).clamp(64.0, 460.0);
                                    egui::ScrollArea::vertical()
                                        .id_salt("qsynapse_sidebar_scroll")
                                        .max_height(list_h)
                                        .show(ui, |ui| {
                                            for index in (0..self.conversations.len()).rev() {
                                                let conversation = &self.conversations[index];
                                                let matches = query.is_empty()
                                                    || conversation
                                                        .title
                                                        .to_lowercase()
                                                        .contains(&query)
                                                    || conversation.messages.iter().any(|m| {
                                                        m.content.to_lowercase().contains(&query)
                                                    });
                                                if !matches {
                                                    continue;
                                                }
                                                let active = self.selected == index;
                                                let lbl = if conversation.parent_id.is_some() {
                                                    format!("↳ {}", conversation.title)
                                                } else {
                                                    conversation.title.clone()
                                                };
                                                let frame_bg = if active {
                                                    palette::BG_USER_BUBBLE
                                                } else {
                                                    Color32::TRANSPARENT
                                                };
                                                let border = if active {
                                                    palette::BORDER_VIOLET
                                                } else {
                                                    Color32::TRANSPARENT
                                                };
                                                egui::Frame::new()
                                                    .fill(frame_bg)
                                                    .stroke(egui::Stroke::new(1.0_f32, border))
                                                    .corner_radius(egui::CornerRadius::same(7))
                                                    .inner_margin(egui::Margin::symmetric(8, 5))
                                                    .show(ui, |ui| {
                                                        ui.set_width(ui.available_width());
                                                        let text_col = if active {
                                                            palette::TEXT_PRIMARY
                                                        } else {
                                                            palette::TEXT_SECONDARY
                                                        };
                                                        let resp = ui.add(
                                                            egui::Label::new(
                                                                RichText::new(lbl)
                                                                    .color(text_col)
                                                                    .size(12.5),
                                                            )
                                                            .truncate()
                                                            .sense(egui::Sense::click()),
                                                        );
                                                        if resp.clicked() {
                                                            self.selected = index;
                                                            self.rename_buffer =
                                                                conversation.title.clone();
                                                            self.confirm_delete_id = None;
                                                            self.pending_attachments.clear();
                                                            self.context_preview_dirty = true;
                                                            self.follow_stream_bottom = true;
                                                        }
                                                    });
                                            }
                                        });
                                    ui.separator();
                                    if let Some(conversation) =
                                        self.conversations.get(self.selected).cloned()
                                    {
                                        if self.rename_buffer.is_empty() {
                                            self.rename_buffer = conversation.title.clone();
                                        }
                                        ui.horizontal(|ui| {
                                            ui.add(
                                                egui::TextEdit::singleline(&mut self.rename_buffer)
                                                    .desired_width(145.0),
                                            );
                                            if ui.small_button("Rename").clicked() {
                                                let trimmed = self.rename_buffer.trim();
                                                if !trimmed.is_empty()
                                                    && let Some(c) =
                                                        self.conversations.get_mut(self.selected)
                                                {
                                                    c.title = trimmed.to_owned();
                                                    self.save();
                                                }
                                            }
                                        });
                                        ui.horizontal_wrapped(|ui| {
                                            if ui.small_button("Duplicate").clicked() {
                                                let mut dup = conversation.clone();
                                                dup.id = now_unix()
                                                    .wrapping_mul(1_000_003)
                                                    .wrapping_add(self.conversations.len() as u64);
                                                dup.title.push_str(" (copy)");
                                                dup.updated_unix = now_unix();
                                                dup.parent_id = Some(conversation.id);
                                                self.conversations.push(dup);
                                                self.selected = self.conversations.len() - 1;
                                                self.pending_attachments.clear();
                                                self.context_preview_dirty = true;
                                                self.save();
                                            }
                                            if ui.small_button("Export…").clicked()
                                                && let Some(path) = rfd::FileDialog::new()
                                                    .add_filter("JSON", &["json"])
                                                    .set_file_name("qsynapse-conversation.json")
                                                    .save_file()
                                                && let Some(c) =
                                                    self.conversations.get(self.selected)
                                            {
                                                let export = serde_json::to_vec_pretty(c)
                                                    .and_then(|bytes| {
                                                        fs::write(path, bytes)
                                                            .map_err(serde_json::Error::io)
                                                    });
                                                if let Err(error) = export {
                                                    self.status = format!(
                                                        "Conversation export failed: {error}"
                                                    );
                                                }
                                            }
                                            // Safe delete with inline confirmation
                                            if self.confirm_delete_id == Some(conversation.id) {
                                                if ui
                                                    .small_button(
                                                        RichText::new("Confirm Delete")
                                                            .color(theme::CRIMSON),
                                                    )
                                                    .clicked()
                                                {
                                                    self.conversations.remove(self.selected);
                                                    self.selected = self.selected.min(
                                                        self.conversations.len().saturating_sub(1),
                                                    );
                                                    self.rename_buffer.clear();
                                                    self.confirm_delete_id = None;
                                                    self.pending_attachments.clear();
                                                    self.context_preview_dirty = true;
                                                    self.save();
                                                }
                                                if ui.small_button("Cancel").clicked() {
                                                    self.confirm_delete_id = None;
                                                }
                                            } else if ui
                                                .small_button(
                                                    RichText::new("Delete").color(theme::AMBER),
                                                )
                                                .clicked()
                                            {
                                                self.confirm_delete_id = Some(conversation.id);
                                            }
                                        });
                                    }
                                    ui.separator();
                                    egui::CollapsingHeader::new("Generation settings")
                                        .default_open(false)
                                        .show(ui, |ui| {
                                            ui.label("System prompt");
                                            let mut changed = ui
                                                .add(
                                                    egui::TextEdit::multiline(
                                                        &mut self.system_prompt,
                                                    )
                                                    .desired_rows(2)
                                                    .desired_width(f32::INFINITY),
                                                )
                                                .changed();
                                            changed |= ui
                                                .add(
                                                    egui::Slider::new(
                                                        &mut self.max_tokens,
                                                        1..=4096,
                                                    )
                                                    .text("Max tokens"),
                                                )
                                                .changed();
                                            ui.add(
                                                egui::Slider::new(&mut self.temperature, 0.0..=2.0)
                                                    .text("Temp"),
                                            );
                                            ui.add(
                                                egui::Slider::new(&mut self.top_p, 0.05..=1.0)
                                                    .text("Top-P"),
                                            );
                                            ui.add(
                                                egui::Slider::new(
                                                    &mut self.repeat_penalty,
                                                    1.0..=1.8,
                                                )
                                                .text("Repeat"),
                                            );
                                            changed |= ui
                                                .add(
                                                    egui::Slider::new(
                                                        &mut self.context_turns,
                                                        0..=MAX_CONTEXT_HISTORY_TURNS,
                                                    )
                                                    .text("Prior turns"),
                                                )
                                                .changed();
                                            if changed {
                                                self.context_preview_dirty = true;
                                            }
                                        });
                                });
                            },
                        );
                        ui.add_space(10.0);
                    }

                    // Reserve right inspector width if open
                    let inspector_reserve = if self.inspector_open { 276.0 } else { 0.0 };
                    let center_w = (ui.available_width() - inspector_reserve).max(320.0);

                    // Region 2: Spacious Centered Conversation Column
                    ui.allocate_ui_with_layout(
                        egui::vec2(center_w, ui.available_height()),
                        egui::Layout::top_down(egui::Align::LEFT),
                        |ui| {
                            let col_max = center_w.min(860.0);
                            let side_pad = ((center_w - col_max) * 0.5).max(0.0);
                            let transcript_h = (ui.available_height() - 196.0).max(200.0);

                            let scroll_out = egui::ScrollArea::vertical()
                                .id_salt("qsynapse_transcript_scroll")
                                .max_height(transcript_h)
                                .auto_shrink([false, false])
                                .stick_to_bottom(self.follow_stream_bottom)
                                .show(ui, |ui| {
                                    ui.add_space(8.0);
                                    let is_empty = self
                                        .conversations
                                        .get(self.selected)
                                        .is_none_or(|c| c.messages.is_empty());
                                    if is_empty {
                                        ui.add_space(36.0);
                                        ui.vertical_centered(|ui| {
                                            ui.label(
                                                RichText::new("Quantum Morph Laboratory")
                                                    .size(22.0)
                                                    .strong()
                                                    .color(palette::TEXT_PRIMARY),
                                            );
                                            ui.add_space(4.0);
                                            ui.label(
                                                RichText::new("Native, local-first conversation backed by Q-Core & QMF v1.")
                                                    .size(13.5)
                                                    .color(palette::TEXT_SECONDARY),
                                            );
                                            if model_summary.is_none() {
                                                ui.add_space(8.0);
                                                ui.label(
                                                    RichText::new("Select a local QMF model in the Models drawer to begin.")
                                                        .color(theme::AMBER),
                                                );
                                            }
                                        });
                                    } else if let Some(conversation) =
                                        self.conversations.get_mut(self.selected)
                                    {
                                        let message_count = conversation.messages.len();
                                        for (index, message) in conversation
                                            .messages
                                            .iter_mut()
                                            .enumerate()
                                            .take(message_count)
                                        {
                                            ui.horizontal(|ui| {
                                                ui.add_space(side_pad);
                                                ui.allocate_ui_with_layout(
                                                    egui::vec2(col_max, 0.0),
                                                    egui::Layout::top_down(egui::Align::LEFT),
                                                    |ui| {
                                                        if message.role == "user" {
                                                            // Right-aligned user bubble (#302440)
                                                            ui.with_layout(
                                                                egui::Layout::right_to_left(
                                                                    egui::Align::TOP,
                                                                ),
                                                                |ui| {
                                                                    let max_b =
                                                                        (col_max * 0.78).max(220.0);
                                                                    palette::user_bubble_frame()
                                                                        .show(ui, |ui| {
                                                                            ui.set_max_width(max_b);
                                                                            ui.with_layout(
                                                                                egui::Layout::top_down(
                                                                                    egui::Align::LEFT,
                                                                                ),
                                                                                |ui| {
                                                                                    if ui
                                                                                        .add(
                                                                                            egui::TextEdit::multiline(&mut message.content)
                                                                                                .frame(false)
                                                                                                .desired_rows(1)
                                                                                                .desired_width(max_b - 24.0)
                                                                                                .text_color(palette::TEXT_PRIMARY),
                                                                                        )
                                                                                        .changed()
                                                                                    {
                                                                                        self.context_preview_dirty = true;
                                                                                    }
                                                                                    ui.add_space(4.0);
                                                                                    ui.horizontal(|ui| {
                                                                                        if ui.small_button("Copy").clicked() {
                                                                                            ui.ctx().copy_text(message.content.clone());
                                                                                        }
                                                                                        if ui.small_button("Branch").on_hover_text("Fork a new conversation from this message").clicked() {
                                                                                            branch_at = Some(index + 1);
                                                                                        }
                                                                                        if !self.worker_active
                                                                                            && ui.small_button("Resend").clicked()
                                                                                        {
                                                                                            resend_edited = Some((index, message.content.clone()));
                                                                                        }
                                                                                    });
                                                                                },
                                                                            );
                                                                        });
                                                                },
                                                            );
                                                        } else {
                                                            // Open, spacious assistant response
                                                            palette::assistant_canvas_frame().show(
                                                                ui,
                                                                |ui| {
                                                                    ui.set_max_width(col_max);
                                                                    let parsed =
                                                                        parse_emitted_reasoning(
                                                                            &message.content,
                                                                        );
                                                                    let streaming_open = if !parsed
                                                                        .detected
                                                                        && self.worker_active
                                                                        && index + 1 == message_count
                                                                    {
                                                                        reasoning::detect_open_streaming_reasoning(
                                                                            &message.content,
                                                                        )
                                                                    } else {
                                                                        None
                                                                    };

                                                                    if parsed.detected {
                                                                        palette::reasoning_frame()
                                                                            .show(ui, |ui| {
                                                                                egui::CollapsingHeader::new(
                                                                                    RichText::new("Thought process · emitted reasoning")
                                                                                        .color(palette::ACCENT_VIOLET),
                                                                                )
                                                                                .id_salt(("reason", index))
                                                                                .default_open(reasoning_mode)
                                                                                .show(ui, |ui| {
                                                                                    show_markdown(ui, &parsed.reasoning);
                                                                                });
                                                                            });
                                                                        ui.add_space(6.0);
                                                                        show_markdown(
                                                                            ui,
                                                                            &parsed.answer,
                                                                        );
                                                                    } else if let Some(open) =
                                                                        streaming_open
                                                                    {
                                                                        let lbl = reasoning::reasoning_label(
                                                                            open.kind,
                                                                            open.is_open,
                                                                        );
                                                                        palette::reasoning_frame()
                                                                            .show(ui, |ui| {
                                                                                egui::CollapsingHeader::new(
                                                                                    RichText::new(lbl)
                                                                                        .color(theme::CYAN),
                                                                                )
                                                                                .id_salt(("reason_live", index))
                                                                                .default_open(true)
                                                                                .show(ui, |ui| {
                                                                                    show_markdown(
                                                                                        ui,
                                                                                        &open.reasoning_text,
                                                                                    );
                                                                                });
                                                                            });
                                                                    } else {
                                                                        show_markdown(
                                                                            ui,
                                                                            &message.content,
                                                                        );
                                                                    }

                                                                    ui.add_space(4.0);
                                                                    ui.horizontal(|ui| {
                                                                        if ui
                                                                            .small_button("Copy")
                                                                            .clicked()
                                                                        {
                                                                            ui.ctx().copy_text(
                                                                                message
                                                                                    .content
                                                                                    .clone(),
                                                                            );
                                                                        }
                                                                        if index + 1
                                                                            == message_count
                                                                            && !self.worker_active
                                                                            && ui
                                                                                .small_button(
                                                                                    "Regenerate",
                                                                                )
                                                                                .clicked()
                                                                        {
                                                                            regenerate = true;
                                                                        }
                                                                        if ui
                                                                            .small_button("Branch")
                                                                            .on_hover_text(
                                                                                "Fork conversation here",
                                                                            )
                                                                            .clicked()
                                                                        {
                                                                            branch_at =
                                                                                Some(index + 1);
                                                                        }
                                                                    });
                                                                },
                                                            );
                                                        }
                                                    },
                                                );
                                            });
                                            ui.add_space(12.0);
                                        }
                                    }
                                });

                            // Respect manual upward scrolling + Return to latest button
                            let near_bottom = scroll_out.state.offset.y
                                + scroll_out.inner_rect.height()
                                + 40.0
                                >= scroll_out.content_size.y;
                            if self.follow_stream_bottom && !near_bottom {
                                self.follow_stream_bottom = false;
                            } else if near_bottom {
                                self.follow_stream_bottom = true;
                            }
                            if !self.follow_stream_bottom {
                                ui.vertical_centered(|ui| {
                                    if ui
                                        .small_button(
                                            RichText::new("↓ Return to latest")
                                                .color(theme::CYAN),
                                        )
                                        .clicked()
                                    {
                                        self.follow_stream_bottom = true;
                                    }
                                });
                            }

                            // Centered Composer (#191422)
                            ui.add_space(6.0);
                            ui.horizontal(|ui| {
                                ui.add_space(side_pad);
                                ui.allocate_ui_with_layout(
                                    egui::vec2(col_max, 0.0),
                                    egui::Layout::top_down(egui::Align::LEFT),
                                    |ui| {
                                        if !self.pending_attachments.is_empty() {
                                            let mut remove_att = None;
                                            ui.horizontal_wrapped(|ui| {
                                                for (idx, att) in
                                                    self.pending_attachments.iter().enumerate()
                                                {
                                                    theme::pill_badge(
                                                        ui,
                                                        &format!(
                                                            "{} ({} B)",
                                                            att.name,
                                                            att.content.len()
                                                        ),
                                                        palette::ACCENT_VIOLET,
                                                    );
                                                    if ui.small_button("×").clicked() {
                                                        remove_att = Some(idx);
                                                    }
                                                }
                                            });
                                            if let Some(idx) = remove_att {
                                                self.pending_attachments.remove(idx);
                                                self.context_preview_dirty = true;
                                            }
                                            ui.add_space(4.0);
                                        }

                                        palette::composer_frame().show(ui, |ui| {
                                            let resp = ui.add(
                                                egui::TextEdit::multiline(&mut self.composer)
                                                    .frame(false)
                                                    .desired_rows(2)
                                                    .desired_width(f32::INFINITY)
                                                    .hint_text(
                                                        "Message Q-Core… (Enter to send • Shift+Enter newline • Esc stop)",
                                                    ),
                                            );
                                            if resp.changed() {
                                                self.context_preview_dirty = true;
                                            }
                                            let send_key = resp.has_focus()
                                                && ctx.input(|i| {
                                                    i.key_pressed(egui::Key::Enter)
                                                        && (i.modifiers.command
                                                            || !i.modifiers.shift)
                                                });
                                            if send_key
                                                && !self.worker_active
                                                && (!self.composer.trim().is_empty()
                                                    || !self.pending_attachments.is_empty())
                                            {
                                                self.follow_stream_bottom = true;
                                                self.begin_chat(ctx, false);
                                            }
                                            if self.worker_active
                                                && self.chat_cancel.is_some()
                                                && ctx.input(|i| i.key_pressed(egui::Key::Escape))
                                            {
                                                if let Some(cancel) = &self.chat_cancel {
                                                    cancel.store(true, Ordering::SeqCst);
                                                }
                                                self.status = "Cancellation requested (Esc); partial output retained.".into();
                                            }

                                            ui.add_space(4.0);
                                            ui.horizontal(|ui| {
                                                if ui
                                                    .add_enabled(
                                                        !self.worker_active,
                                                        egui::Button::new("Attach text…"),
                                                    )
                                                    .on_hover_text(
                                                        "UTF-8 text only; max 4 files / 512 KiB total",
                                                    )
                                                    .clicked()
                                                {
                                                    self.choose_text_attachments();
                                                }
                                                if self.context_preview_dirty {
                                                    self.refresh_context_preview();
                                                }
                                                if let Some(preview) = &self.context_preview {
                                                    ui.label(
                                                        RichText::new(preview)
                                                            .size(11.5)
                                                            .color(palette::TEXT_DIM),
                                                    );
                                                }
                                                ui.with_layout(
                                                    egui::Layout::right_to_left(egui::Align::Center),
                                                    |ui| {
                                                        if self.worker_active
                                                            && self.chat_cancel.is_some()
                                                        {
                                                            if ui
                                                                .button(
                                                                    RichText::new("Stop")
                                                                        .color(theme::CRIMSON)
                                                                        .strong(),
                                                                )
                                                                .clicked()
                                                            {
                                                                if let Some(cancel) =
                                                                    &self.chat_cancel
                                                                {
                                                                    cancel.store(
                                                                        true,
                                                                        Ordering::SeqCst,
                                                                    );
                                                                }
                                                                self.status = "Cancellation requested; partial output retained.".into();
                                                            }
                                                        } else if ui
                                                            .add_enabled(
                                                                !self.worker_active
                                                                    && (!self
                                                                        .composer
                                                                        .trim()
                                                                        .is_empty()
                                                                        || !self
                                                                            .pending_attachments
                                                                            .is_empty()),
                                                                egui::Button::new(
                                                                    RichText::new("Send")
                                                                        .color(theme::TEXT_PRIMARY)
                                                                        .strong(),
                                                                ),
                                                            )
                                                            .clicked()
                                                        {
                                                            self.follow_stream_bottom = true;
                                                            self.begin_chat(ctx, false);
                                                        }
                                                    },
                                                );
                                            });
                                        });

                                        if let Some(metrics) = metrics_for_conversation(
                                            &self.latest_metrics,
                                            selected_conversation_id,
                                        ) {
                                            ui.label(
                                                RichText::new(metrics)
                                                    .size(11.5)
                                                    .color(Color32::from_rgb(100, 216, 187)),
                                            );
                                        } else {
                                            ui.label(
                                                RichText::new(&self.status)
                                                    .size(11.5)
                                                    .color(palette::TEXT_DIM),
                                            );
                                        }
                                    },
                                );
                            });
                        },
                    );

                    // Region 3: Collapsible Runtime Intelligence Inspector (measured values only)
                    if self.inspector_open {
                        ui.add_space(10.0);
                        ui.allocate_ui_with_layout(
                            egui::vec2(262.0, ui.available_height()),
                            egui::Layout::top_down(egui::Align::LEFT),
                            |ui| {
                                palette::inspector_frame().show(ui, |ui| {
                                    ui.label(
                                        RichText::new("RUNTIME INSPECTOR")
                                            .strong()
                                            .size(12.5)
                                            .color(theme::CYAN),
                                    );
                                    ui.separator();
                                    let row = |ui: &mut egui::Ui, k: &str, v: &str| {
                                        ui.horizontal(|ui| {
                                            ui.label(
                                                RichText::new(k)
                                                    .size(11.5)
                                                    .color(palette::TEXT_DIM),
                                            );
                                            ui.with_layout(
                                                egui::Layout::right_to_left(egui::Align::Center),
                                                |ui| {
                                                    ui.label(
                                                        RichText::new(v)
                                                            .size(11.5)
                                                            .color(palette::TEXT_PRIMARY),
                                                    );
                                                },
                                            );
                                        });
                                    };
                                    if let Some((mid, backend, vram_b)) = &model_summary {
                                        row(ui, "Model", mid);
                                        row(ui, "Backend", backend);
                                        row(
                                            ui,
                                            "Weight VRAM",
                                            &if *vram_b > 0 {
                                                format!(
                                                    "{:.1} MiB",
                                                    *vram_b as f64 / (1024.0 * 1024.0)
                                                )
                                            } else {
                                                "Unavailable".into()
                                            },
                                        );
                                        if let Some(tel) = &model_telemetry {
                                            row(ui, "Architecture", tel.family_badge);
                                            if tel.family_badge == "GEMMA 4" {
                                                ui.add_space(4.0);
                                                ui.colored_label(
                                                    theme::AMBER,
                                                    "PLE residency note: Gemma 4 embed_tokens_per_layer stays CPU-resident while decoder & LM head run on GPU.",
                                                );
                                            }
                                            if let Some(moe) = &tel.sparse_moe {
                                                row(
                                                    ui,
                                                    "MoE Cache Hit",
                                                    &format!(
                                                        "{:.1}%",
                                                        moe.expert_cache_hit_rate * 100.0
                                                    ),
                                                );
                                            }
                                        }
                                    } else {
                                        row(ui, "Model", "None loaded");
                                        row(ui, "Backend", "Unavailable");
                                        row(ui, "Weight VRAM", "Unavailable");
                                    }
                                    row(
                                        ui,
                                        "KV Cache",
                                        if self.use_int8_kv { "INT8" } else { "FP32" },
                                    );
                                    row(
                                        ui,
                                        "Context limit",
                                        &self
                                            .context_limit
                                            .map(|c| c.to_string())
                                            .unwrap_or_else(|| "Unavailable".into()),
                                    );
                                    ui.separator();
                                    ui.label(
                                        RichText::new("Latest measured telemetry")
                                            .size(11.5)
                                            .color(palette::TEXT_SECONDARY),
                                    );
                                    if let Some(metrics) = metrics_for_conversation(
                                        &self.latest_metrics,
                                        selected_conversation_id,
                                    ) {
                                        ui.label(
                                            RichText::new(metrics)
                                                .size(11.5)
                                                .color(Color32::from_rgb(100, 216, 187)),
                                        );
                                    } else {
                                        ui.weak("Unavailable until a turn completes.");
                                    }
                                });
                            },
                        );
                    }
                });

                if let Some(end) = branch_at {
                    self.branch_conversation(self.selected, end);
                } else if let Some((index, edited_text)) = resend_edited {
                    if let Some(conversation) = self.conversations.get_mut(self.selected) {
                        conversation.messages.truncate(index);
                    }
                    self.composer = edited_text;
                    self.follow_stream_bottom = true;
                    self.begin_chat(ctx, false);
                } else if regenerate {
                    self.follow_stream_bottom = true;
                    self.begin_chat(ctx, true);
                }
            });
    }
}

enum ChatTarget {
    InProcess(Arc<Mutex<CoreInferenceService>>),
    Loopback(SocketAddr),
}

fn run_agent_loop(
    target: ChatTarget,
    mut request: ChatCompletionRequest,
    perms: &AgentPermissions,
    conversation_id: u64,
    cancel: &Arc<AtomicBool>,
    sender: &mpsc::Sender<Event>,
    ctx: &egui::Context,
) -> Result<String, String> {
    let max_rounds = perms.max_steps.clamp(1, 6);
    let mut step_counter = 0usize;
    let mut last_metrics = String::new();

    for round in 0..max_rounds {
        if cancel.load(Ordering::SeqCst) {
            return Err("agent run cancelled by user".into());
        }
        let mut round_text = String::new();
        let mut publish = |text: &str| {
            round_text.push_str(text);
            let _ = sender.send(Event::ChatText {
                conversation_id,
                text: text.to_owned(),
            });
            ctx.request_repaint();
            !cancel.load(Ordering::SeqCst)
        };
        let (full_text, metrics_summary, validated_calls) = match &target {
            ChatTarget::InProcess(service) => {
                let guard = service
                    .lock()
                    .map_err(|_| "Q-Core service lock is poisoned".to_owned())?;
                let resp = guard.generate_chat_cancellable(
                    &request,
                    qml_serve::service::next_completion_id(),
                    cancel,
                    &mut publish,
                )?;
                let content = resp
                    .choices
                    .first()
                    .map(|c| c.message.content.clone())
                    .unwrap_or_else(|| round_text.clone());
                let calls = resp
                    .choices
                    .first()
                    .and_then(|c| c.message.tool_calls.clone())
                    .unwrap_or_default();
                (content, format_chat_metrics(&resp.qml_metrics), calls)
            }
            ChatTarget::Loopback(address) => {
                let tok = read_daemon_token(&default_app_data_dir());
                let client = QmlServeClient::with_token(*address, tok)?;
                let resp = client.stream_chat(&request, cancel, &mut publish)?;
                let calls = request
                    .tools
                    .as_deref()
                    .and_then(|defs| extract_validated_tool_calls(&resp.content, defs))
                    .unwrap_or_default();
                (resp.content, format_remote_metrics(&resp.metrics), calls)
            }
        };
        last_metrics = metrics_summary;

        if validated_calls.is_empty() || round + 1 >= max_rounds {
            break;
        }

        request
            .messages
            .push(ChatMessage::new("assistant", full_text));
        let mut tool_summary = String::new();
        for call in &validated_calls {
            let record = execute_tool_call(step_counter, call, perms);
            step_counter += 1;
            let status_tag = if !record.permitted {
                "DENIED"
            } else if record.succeeded {
                "OK"
            } else {
                "ERROR"
            };
            tool_summary.push_str(&format!(
                "\n<tool_response name=\"{}\" status=\"{}\">\n{}\n</tool_response>\n",
                record.tool_name, status_tag, record.output
            ));
            let _ = sender.send(Event::AgentStep(record));
            ctx.request_repaint();
        }
        let _ = sender.send(Event::ChatText {
            conversation_id,
            text: "\n\n".to_owned(),
        });
        ctx.request_repaint();
        request.messages.push(ChatMessage {
            role: "tool".into(),
            content: tool_summary,
            tool_calls: None,
            tool_call_id: validated_calls.first().map(|c| c.id.clone()),
            name: validated_calls.first().map(|c| c.function.name.clone()),
        });
    }

    Ok(format!(
        "Agent ({step_counter} tool call(s)) · {last_metrics}"
    ))
}

/// Start the same executable in hidden, detached loopback-service mode.
pub fn spawn_standalone_service(
    qmf: &Path,
    config: &Path,
    tokenizer: &Path,
    model_id: &str,
    port: u16,
    backend: QCoreBackend,
) -> Result<Child, String> {
    if port == 0 || model_id.trim().is_empty() {
        return Err("service port and model ID must be non-empty and non-zero".into());
    }
    for (label, path) in [("QMF", qmf), ("config", config), ("tokenizer", tokenizer)] {
        if !path.is_file() {
            return Err(format!(
                "standalone service {label} does not exist: {}",
                path.display()
            ));
        }
    }
    let executable = std::env::current_exe()
        .map_err(|error| format!("could not locate desktop executable: {error}"))?;
    let log_dir = crate::state::app_data_dir().join("logs");
    fs::create_dir_all(&log_dir)
        .map_err(|error| format!("could not create QML Serve log directory: {error}"))?;
    let log = OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_dir.join("qml-serve-child.log"))
        .map_err(|error| format!("could not open QML Serve child log: {error}"))?;
    let stderr = log
        .try_clone()
        .map_err(|error| format!("could not duplicate QML Serve log handle: {error}"))?;
    let mut command = Command::new(executable);
    command
        .arg("--qml-serve-child")
        .arg("--qmf")
        .arg(qmf)
        .arg("--config")
        .arg(config)
        .arg("--tokenizer")
        .arg(tokenizer)
        .arg("--model-id")
        .arg(model_id.trim())
        .arg("--port")
        .arg(port.to_string())
        .arg("--backend")
        .arg(match backend {
            QCoreBackend::Cpu => "cpu",
            _ => "gpu",
        })
        .stdin(Stdio::null())
        .stdout(Stdio::from(log))
        .stderr(Stdio::from(stderr));
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_BREAKAWAY_FROM_JOB: u32 = 0x0100_0000;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_BREAKAWAY_FROM_JOB | CREATE_NO_WINDOW);
        match command.spawn() {
            Ok(child) => Ok(child),
            Err(first_error) => {
                command.creation_flags(CREATE_NO_WINDOW);
                command.spawn().map_err(|fallback_error| {
                    format!(
                        "service child spawn failed with breakaway ({first_error}) and fallback ({fallback_error})"
                    )
                })
            }
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
        command
            .spawn()
            .map_err(|error| format!("could not spawn standalone QML Serve child: {error}"))
    }
    #[cfg(not(any(windows, unix)))]
    {
        command
            .spawn()
            .map_err(|error| format!("could not spawn standalone QML Serve child: {error}"))
    }
}

fn show_markdown(ui: &mut egui::Ui, markdown: &str) {
    let mut table_idx = 0usize;
    for block in latex::parse_markdown_blocks(markdown) {
        match block {
            latex::MdBlock::Code { lang, body } => show_code_block(ui, lang, &body),
            latex::MdBlock::MathBlock(tex) => {
                ui.add_space(3.0);
                latex::show_math_block(ui, &tex);
                ui.add_space(3.0);
            }
            latex::MdBlock::Table { headers, rows } => {
                let id = ui.make_persistent_id(("qsynapse_md_table", table_idx, headers.len()));
                table_idx += 1;
                ui.add_space(3.0);
                theme::glass_card().show(ui, |ui| {
                    egui::Grid::new(id)
                        .striped(true)
                        .spacing([14.0, 6.0])
                        .show(ui, |ui| {
                            for h in &headers {
                                ui.label(
                                    RichText::new(h).strong().size(14.0).color(theme::AMETHYST),
                                );
                            }
                            ui.end_row();
                            for row in &rows {
                                for cell in row {
                                    ui.add(
                                        egui::Label::new(inline_markdown(cell))
                                            .wrap()
                                            .selectable(true),
                                    );
                                }
                                ui.end_row();
                            }
                        });
                });
                ui.add_space(3.0);
            }
            latex::MdBlock::Heading { level, text } => {
                let size = match level {
                    1 => 22.0,
                    2 => 19.0,
                    _ => 16.5,
                };
                ui.label(
                    RichText::new(text)
                        .strong()
                        .size(size)
                        .color(Color32::from_rgb(197, 174, 255)),
                );
            }
            latex::MdBlock::Bullet(item) => {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("•").size(15.0).color(theme::CYAN));
                    ui.add(
                        egui::Label::new(inline_markdown(item))
                            .wrap()
                            .selectable(true),
                    );
                });
            }
            latex::MdBlock::Spacer => ui.add_space(4.0),
            latex::MdBlock::Paragraph(line) => {
                ui.add(
                    egui::Label::new(inline_markdown(line))
                        .wrap()
                        .selectable(true),
                );
            }
        }
    }
}

fn inline_markdown(line: &str) -> egui::text::LayoutJob {
    let mut job = egui::text::LayoutJob::default();
    let regular = egui::TextFormat {
        font_id: egui::FontId::proportional(15.0),
        color: Color32::from_rgb(220, 226, 244),
        ..Default::default()
    };
    let strong = egui::TextFormat {
        font_id: egui::FontId::proportional(15.0),
        color: Color32::from_rgb(236, 228, 255),
        ..Default::default()
    };
    let inline_code = egui::TextFormat {
        font_id: egui::FontId::monospace(13.5),
        color: Color32::from_rgb(116, 218, 236),
        ..Default::default()
    };
    let inline_math = egui::TextFormat {
        font_id: egui::FontId::monospace(14.5),
        color: Color32::from_rgb(152, 238, 252),
        background: Color32::from_rgba_unmultiplied(34, 211, 238, 22),
        ..Default::default()
    };
    for run in latex::split_inline_runs(line) {
        match run {
            latex::InlineRun::Text(s) => job.append(&s, 0.0, regular.clone()),
            latex::InlineRun::Bold(s) => job.append(&s, 0.0, strong.clone()),
            latex::InlineRun::Code(s) => job.append(&s, 0.0, inline_code.clone()),
            latex::InlineRun::Math(s) => job.append(&s, 0.0, inline_math.clone()),
        }
    }
    job
}

fn show_code_block(ui: &mut egui::Ui, language: &str, code: &str) {
    ui.group(|ui| {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(if language.is_empty() {
                    "CODE"
                } else {
                    language
                })
                .small()
                .color(Color32::from_rgb(135, 194, 219)),
            );
            if ui.small_button("Copy code").clicked() {
                ui.ctx().copy_text(code.to_owned());
            }
        });
        ui.add(
            egui::Label::new(highlight_code(code, language))
                .wrap()
                .selectable(true),
        );
    });
}

fn highlight_code(code: &str, language: &str) -> egui::text::LayoutJob {
    let mut job = egui::text::LayoutJob::default();
    let lower_language = language.to_ascii_lowercase();
    let keywords: &[&str] = if lower_language.contains("python") || lower_language == "py" {
        &[
            "def", "class", "return", "if", "else", "elif", "for", "while", "import", "from", "as",
            "with", "try", "except", "True", "False", "None", "and", "or", "not", "in", "lambda",
        ]
    } else if lower_language.contains("javascript")
        || lower_language == "js"
        || lower_language == "ts"
        || lower_language.contains("typescript")
    {
        &[
            "const",
            "let",
            "var",
            "function",
            "return",
            "if",
            "else",
            "for",
            "while",
            "class",
            "new",
            "import",
            "export",
            "async",
            "await",
            "true",
            "false",
            "null",
            "undefined",
        ]
    } else {
        &[
            "fn", "let", "mut", "pub", "struct", "enum", "impl", "trait", "use", "mod", "return",
            "if", "else", "match", "for", "while", "loop", "async", "await", "Self", "self",
            "true", "false", "where", "const", "type",
        ]
    };
    let default = Color32::from_rgb(213, 220, 237);
    let text_format = |color| egui::TextFormat {
        font_id: egui::FontId::monospace(13.0),
        color,
        ..Default::default()
    };
    let bytes = code.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        let start = index;
        let byte = bytes[index];
        let color;
        if (byte == b'/' && bytes.get(index + 1) == Some(&b'/')) || byte == b'#' {
            index = bytes[index..]
                .iter()
                .position(|b| *b == b'\n')
                .map_or(bytes.len(), |offset| index + offset);
            color = Color32::from_rgb(127, 183, 139);
        } else if byte == b'\'' || byte == b'"' || byte == b'`' {
            let quote = byte;
            index += 1;
            while index < bytes.len() {
                if bytes[index] == b'\\' {
                    index = (index + 2).min(bytes.len());
                    continue;
                }
                let end = bytes[index] == quote;
                index += 1;
                if end {
                    break;
                }
            }
            color = Color32::from_rgb(232, 187, 125);
        } else if byte.is_ascii_alphabetic() || byte == b'_' {
            index += 1;
            while index < bytes.len()
                && (bytes[index].is_ascii_alphanumeric() || bytes[index] == b'_')
            {
                index += 1;
            }
            let token = &code[start..index];
            color = if keywords.contains(&token) {
                Color32::from_rgb(192, 150, 255)
            } else {
                default
            };
        } else if byte.is_ascii_digit() {
            index += 1;
            while index < bytes.len()
                && (bytes[index].is_ascii_alphanumeric()
                    || bytes[index] == b'.'
                    || bytes[index] == b'_')
            {
                index += 1;
            }
            color = Color32::from_rgb(122, 204, 229);
        } else {
            let width = code[index..].chars().next().map_or(1, char::len_utf8);
            index += width;
            color = default;
        }
        job.append(&code[start..index], 0.0, text_format(color));
    }
    job
}

fn format_chat_metrics(metrics: &qml_serve::service::ChatMetrics) -> String {
    let reuse = if metrics.kv_prefix_reused_tokens > 0 {
        format!(" · KV reuse {} tok", metrics.kv_prefix_reused_tokens)
    } else {
        String::new()
    };
    format!(
        "Prompt {} tok{reuse} · completion {} tok · prefill {:.3}s · TTFT {} · decode {:.3}s ({:.2} tok/s) · total {:.3}s · KV {} · stop {:?}",
        metrics.prompt_tokens,
        metrics.completion_tokens,
        metrics.prefill_micros as f64 / 1_000_000.0,
        metrics
            .time_to_first_token_micros
            .map(|value| format!("{:.3}s", value as f64 / 1_000_000.0))
            .unwrap_or_else(|| "n/a".into()),
        metrics.decode_micros as f64 / 1_000_000.0,
        metrics.decode_tokens_per_second,
        metrics.end_to_end_micros as f64 / 1_000_000.0,
        metrics.kv_cache_mode,
        metrics.finish_reason,
    )
}

fn format_remote_metrics(metrics: &serde_json::Value) -> String {
    let number = |key: &str| metrics.get(key).and_then(serde_json::Value::as_u64);
    let prompt = number("prompt_tokens");
    let completion = number("completion_tokens");
    let decode_tps = metrics
        .get("decode_tokens_per_second")
        .and_then(serde_json::Value::as_f64);
    match (prompt, completion, decode_tps) {
        (Some(prompt), Some(completion), Some(tps)) => format!(
            "Standalone QML Serve · prompt {prompt} tok · completion {completion} tok · decode {tps:.2} tok/s"
        ),
        (Some(prompt), Some(completion), None) => {
            format!("Standalone QML Serve · prompt {prompt} tok · completion {completion} tok")
        }
        _ => format!("Standalone QML Serve · metrics {}", metrics),
    }
}

fn standalone_port_path() -> PathBuf {
    crate::state::app_data_dir()
        .join("qsynapse")
        .join("service-port.txt")
}

fn load_standalone_port() -> u16 {
    fs::read_to_string(standalone_port_path())
        .ok()
        .and_then(|text| text.trim().parse::<u16>().ok())
        .filter(|port| (1024..=u16::MAX).contains(port))
        .unwrap_or(DEFAULT_SERVE_PORT)
}

fn save_standalone_port(port: u16) {
    if !(1024..=u16::MAX).contains(&port) {
        return;
    }
    let path = standalone_port_path();
    if let Some(parent) = path.parent()
        && fs::create_dir_all(parent).is_ok()
    {
        let _ = fs::write(path, format!("{port}\n"));
    }
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs())
}

fn resolve_discovered_sidecars(qmf: &Path) -> (PathBuf, PathBuf) {
    let mut cfg = resolved_sidecar(
        "",
        qmf,
        &[
            "runtime-config-1024.json",
            "runtime-config.json",
            "config.json",
        ],
    );
    let mut tok = resolved_sidecar("", qmf, &["tokenizer.json"]);
    let lower_name = qmf
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_lowercase();
    let fallback_dirs: &[&str] = if lower_name.contains("qwen3-32b") || lower_name.contains("qwen3")
    {
        &[
            r"D:\QML-TITAN\original-models\Qwen3-32B",
            r"D:\QML-TITAN\original-models\Qwen--Qwen3-32B",
        ]
    } else {
        &[r"D:\QML-HF-PUBLISH", r"D:\QML-COLOSSUS\original-model"]
    };
    for dir in fallback_dirs.iter().map(Path::new) {
        if !cfg.is_file() {
            for name in [
                "runtime-config-1024.json",
                "runtime-config.json",
                "config.json",
            ] {
                let candidate = dir.join(name);
                if candidate.is_file() {
                    cfg = candidate;
                    break;
                }
            }
        }
        if !tok.is_file() {
            let candidate = dir.join("tokenizer.json");
            if candidate.is_file() {
                tok = candidate;
            }
        }
    }
    (cfg, tok)
}

fn inspect_qmf_summary(path: &Path) -> Option<(u64, f64, String)> {
    let meta = fs::metadata(path).ok()?;
    let bytes = meta.len();
    let file = fs::File::open(path).ok()?;
    let budget = qml_format::QmfBudget {
        max_manifest_bytes: qml_format::QMF_V1_MAX_MANIFEST_BYTES,
        max_file_bytes: qml_format::DEFAULT_QMF_V1_MAX_FILE_BYTES,
    };
    let reader = QmfFileReader::open(file, &budget).ok()?;
    let m = reader.manifest();
    let total_params = comparison::summarize_manifest(m).map_or(0, |(count, _)| count);
    let bpp = if total_params > 0 {
        (bytes as f64 * 8.0) / total_params as f64
    } else {
        0.0
    };
    Some((bytes, bpp, m.transformation.clone()))
}

fn discover_local_qmfs(qhub: &[RegisteredModel]) -> Vec<DiscoveredQmf> {
    let mut seen = std::collections::BTreeSet::new();
    let mut out = Vec::new();
    for entry in qhub {
        let key = entry.qmf_path.display().to_string().to_lowercase();
        if entry.qmf_path.is_file() && seen.insert(key) {
            out.push(DiscoveredQmf {
                id: entry.id.clone(),
                qmf_path: entry.qmf_path.clone(),
                config_path: entry.config_path.clone(),
                tokenizer_path: entry.tokenizer_path.clone(),
                qmf_bytes: entry.qmf_bytes,
                effective_bpp: entry.bits_per_parameter,
                representation: entry.representation.clone(),
                ready: entry.config_path.is_file() && entry.tokenizer_path.is_file(),
            });
        }
    }
    for dir_str in [
        r"D:\QML-CHIMERA\compressed-qmf",
        r"D:\QML-TITAN\compressed-qmf",
        r"D:\QML-HF-PUBLISH",
    ] {
        let dir = Path::new(dir_str);
        let Ok(entries) = fs::read_dir(dir) else {
            continue;
        };
        let mut candidates = Vec::new();
        for item in entries.flatten() {
            let p = item.path();
            if p.is_dir() {
                if let Ok(sub) = fs::read_dir(&p) {
                    for sub_item in sub.flatten() {
                        candidates.push(sub_item.path());
                    }
                }
            } else {
                candidates.push(p);
            }
        }
        for path in candidates {
            if path
                .extension()
                .and_then(|e| e.to_str())
                .is_none_or(|e| !e.eq_ignore_ascii_case("qmf"))
                || !path.is_file()
            {
                continue;
            }
            let key = path.display().to_string().to_lowercase();
            if !seen.insert(key) {
                continue;
            }
            let id = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("local-qmf")
                .to_owned();
            let (qmf_bytes, effective_bpp, representation) = inspect_qmf_summary(&path)
                .unwrap_or_else(|| {
                    (
                        fs::metadata(&path).map_or(0, |m| m.len()),
                        0.0,
                        "unknown".to_owned(),
                    )
                });
            let (config_path, tokenizer_path) = resolve_discovered_sidecars(&path);
            let ready = config_path.is_file() && tokenizer_path.is_file();
            out.push(DiscoveredQmf {
                id,
                qmf_path: path,
                config_path,
                tokenizer_path,
                qmf_bytes,
                effective_bpp,
                representation,
                ready,
            });
        }
    }
    out
}

fn last_model_prefs_path() -> PathBuf {
    crate::state::app_data_dir()
        .join("qsynapse")
        .join("last_model.json")
}

fn load_last_model_prefs() -> Option<LastModelPrefs> {
    let bytes = fs::read(last_model_prefs_path()).ok()?;
    serde_json::from_slice(&bytes).ok()
}

fn save_last_model_prefs(prefs: &LastModelPrefs) {
    let path = last_model_prefs_path();
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(bytes) = serde_json::to_vec_pretty(prefs) {
        let tmp = path.with_extension("json.tmp");
        if fs::write(&tmp, bytes).is_ok() {
            let _ = fs::rename(tmp, path);
        }
    }
}

fn resolved_sidecar(explicit: &str, qmf: &Path, names: &[&str]) -> PathBuf {
    let explicit = PathBuf::from(explicit.trim());
    if explicit.is_file() {
        return explicit;
    }
    let parent = qmf.parent().unwrap_or_else(|| Path::new("."));
    names
        .iter()
        .map(|name| parent.join(name))
        .find(|path| path.is_file())
        .unwrap_or(explicit)
}

fn load_conversations(path: &Path) -> Vec<Conversation> {
    let Ok(metadata) = fs::metadata(path) else {
        return Vec::new();
    };
    if metadata.len() as usize > MAX_HISTORY_FILE_BYTES {
        return Vec::new();
    }
    fs::read(path)
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .unwrap_or_default()
}

fn is_importable_hub_qmf_filename(filename: &str) -> bool {
    !filename.is_empty()
        && filename.len() <= 160
        && filename.to_ascii_lowercase().ends_with(".qmf")
        && !filename.contains(['/', '\\', ':'])
        && filename
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-'))
}

fn is_verified_importable_hub_qmf_file(file: &HubFile) -> bool {
    is_importable_hub_qmf_filename(&file.rfilename) && file.lfs.is_some()
}

fn is_supported_text_attachment(path: &Path) -> bool {
    const SUPPORTED_EXTENSIONS: &[&str] = &[
        "txt", "md", "markdown", "rst", "csv", "tsv", "json", "yaml", "yml", "toml", "xml", "html",
        "css", "js", "ts", "rs", "py", "log",
    ];
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            SUPPORTED_EXTENSIONS
                .iter()
                .any(|supported| extension.eq_ignore_ascii_case(supported))
        })
}

fn read_text_attachment(path: &Path) -> Result<TextAttachment, String> {
    if !is_supported_text_attachment(path) {
        return Err("unsupported extension; select a supported UTF-8 text file".into());
    }
    let file = fs::File::open(path).map_err(|error| format!("could not open file: {error}"))?;
    let metadata = file
        .metadata()
        .map_err(|error| format!("could not inspect file: {error}"))?;
    if !metadata.is_file() {
        return Err("selected path is not a regular file".into());
    }
    if metadata.len() > MAX_TEXT_ATTACHMENT_BYTES as u64 {
        return Err(format!(
            "file exceeds the {} KiB per-file limit",
            MAX_TEXT_ATTACHMENT_BYTES / 1024
        ));
    }
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    file.take((MAX_TEXT_ATTACHMENT_BYTES + 1) as u64)
        .read_to_end(&mut bytes)
        .map_err(|error| format!("could not read file: {error}"))?;
    if bytes.len() > MAX_TEXT_ATTACHMENT_BYTES {
        return Err(format!(
            "file grew beyond the {} KiB per-file limit while being read",
            MAX_TEXT_ATTACHMENT_BYTES / 1024
        ));
    }
    let content = String::from_utf8(bytes).map_err(|_| {
        "file is not valid UTF-8 text; binary or malformed input is rejected".to_owned()
    })?;
    if content.chars().any(|character| {
        character == '\0' || (character.is_control() && !matches!(character, '\n' | '\r' | '\t'))
    }) {
        return Err("file contains binary/control characters and is not accepted as text".into());
    }
    let name = path
        .file_name()
        .and_then(|value| value.to_str())
        .filter(|value| !value.is_empty())
        .ok_or_else(|| "file name is not valid Unicode".to_owned())?;
    let name: String = name
        .chars()
        .filter(|character| !character.is_control())
        .take(128)
        .collect();
    if name.is_empty() {
        return Err("file name is empty after sanitization".into());
    }
    Ok(TextAttachment { name, content })
}

fn build_user_message(prompt: &str, attachments: &[TextAttachment]) -> Result<String, String> {
    if prompt.len() > MAX_COMPOSED_USER_MESSAGE_BYTES {
        return Err(format!(
            "typed message exceeds the {} KiB composed-message limit",
            MAX_COMPOSED_USER_MESSAGE_BYTES / 1024
        ));
    }
    if attachments.len() > MAX_TEXT_ATTACHMENTS {
        return Err(format!(
            "at most {MAX_TEXT_ATTACHMENTS} text files may be attached"
        ));
    }
    let attachment_bytes = attachments.iter().try_fold(0usize, |total, attachment| {
        total.checked_add(attachment.content.len())
    });
    let attachment_bytes = attachment_bytes.ok_or_else(|| "attachment size overflow".to_owned())?;
    if attachment_bytes > MAX_TEXT_ATTACHMENT_TOTAL_BYTES {
        return Err(format!(
            "attachments exceed the {} KiB combined limit",
            MAX_TEXT_ATTACHMENT_TOTAL_BYTES / 1024
        ));
    }
    if prompt.trim().is_empty() && attachments.is_empty() {
        return Err("enter a message or attach a text file".into());
    }
    let mut message = prompt.to_owned();
    for attachment in attachments {
        if attachment.name.is_empty()
            || attachment.name.len() > 128
            || attachment.name.chars().any(char::is_control)
        {
            return Err("attachment has an invalid display name".into());
        }
        message.push_str("\n\n[Attached text: ");
        message.push_str(&attachment.name);
        message.push_str("]\n");
        message.push_str(&attachment.content);
        message.push_str("\n[End attached text]");
        if message.len() > MAX_COMPOSED_USER_MESSAGE_BYTES {
            return Err(format!(
                "typed text and attachments exceed the {} KiB composed-message limit",
                MAX_COMPOSED_USER_MESSAGE_BYTES / 1024
            ));
        }
    }
    Ok(message)
}

/// Return a user-facing reason when loading would overlap active work or residency.
fn model_load_block_reason(
    worker_active: bool,
    local_model_loaded: bool,
    local_server_active: bool,
    standalone_endpoint_active: bool,
) -> Option<&'static str> {
    if worker_active {
        Some("Wait for the active operation to finish before loading a model.")
    } else if local_model_loaded || local_server_active {
        Some("Unload the current Q-Core model before loading another bundle.")
    } else if standalone_endpoint_active {
        Some(
            "Stop the managed child or disconnect from the existing loopback endpoint before loading a model.",
        )
    } else {
        None
    }
}

/// Select the current user turn plus at most `prior_turns` recent user turns.
/// The input slice is never modified; callers retain the full persisted history.
fn select_recent_turns(messages: &[ChatMessage], prior_turns: usize) -> Vec<ChatMessage> {
    let user_positions: Vec<usize> = messages
        .iter()
        .enumerate()
        .filter_map(|(index, message)| (message.role == "user").then_some(index))
        .collect();
    let Some(last_user_position) = user_positions.last().copied() else {
        return Vec::new();
    };
    let start_turn = user_positions
        .len()
        .saturating_sub(prior_turns.saturating_add(1));
    let start_position = user_positions[start_turn];
    messages[start_position..=last_user_position].to_vec()
}

/// Build a preview request from only the selected prior turns and a pending current user turn.
fn prepare_context_messages(
    history: &[ChatMessage],
    current_user_message: ChatMessage,
    prior_turns: usize,
) -> Vec<ChatMessage> {
    let user_positions: Vec<usize> = history
        .iter()
        .enumerate()
        .filter_map(|(index, message)| (message.role == "user").then_some(index))
        .collect();
    let start_position = if prior_turns == 0 || user_positions.is_empty() {
        history.len()
    } else {
        user_positions[user_positions.len().saturating_sub(prior_turns)]
    };
    let mut messages = history[start_position..].to_vec();
    messages.push(current_user_message);
    messages
}

fn context_usage_label(
    prompt_tokens: usize,
    context_limit: usize,
    requested_output_tokens: usize,
    prior_turns: usize,
) -> String {
    if context_limit == 0 {
        return format!(
            "Exact prompt preview: {prompt_tokens} tokens; active endpoint context limit is unknown."
        );
    }
    let remaining = context_limit.saturating_sub(prompt_tokens);
    if prompt_tokens >= context_limit {
        format!(
            "Prompt: {prompt_tokens}/{context_limit} tokens; no generation slot remains. Older conversation history is still saved locally."
        )
    } else if requested_output_tokens > remaining {
        format!(
            "Prompt: {prompt_tokens}/{context_limit} tokens; only {remaining} remain, below the requested {requested_output_tokens}. Reduce prior turns or output length."
        )
    } else {
        format!(
            "Prompt: {prompt_tokens}/{context_limit} tokens · output reserve {requested_output_tokens} · {remaining} available. Sending at most {prior_turns} prior user turn(s); older history remains saved locally."
        )
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
struct EmittedReasoning {
    detected: bool,
    reasoning: String,
    answer: String,
}

/// Split only complete literal `<think>...</think>`, Gemma 4 `<|channel>thought...<channel|>`,
/// or legacy `<|thought>...<thought|>` spans from emitted text.
/// The caller retains the original source string for copy, storage, and export.
fn parse_emitted_reasoning(raw: &str) -> EmittedReasoning {
    let mut parsed = EmittedReasoning::default();
    let mut cursor = 0;
    while cursor < raw.len() {
        let remaining = &raw[cursor..];
        let candidates = [
            ("<|channel>thought\n", "<channel|>"),
            ("<|channel>thought", "<channel|>"),
            ("<think>", "</think>"),
            ("<|thought>", "<thought|>"),
        ];
        let selected = candidates
            .into_iter()
            .filter_map(|(open, close)| remaining.find(open).map(|pos| (pos, open, close)))
            .min_by_key(|&(pos, _, _)| pos);
        let Some((open_offset, open_tag, close_tag)) = selected else {
            parsed.answer.push_str(remaining);
            break;
        };
        let open = cursor + open_offset;
        let reasoning_start = open + open_tag.len();
        let Some(close_offset) = raw[reasoning_start..].find(close_tag) else {
            // An incomplete or malformed marker pair is ordinary text.
            parsed.answer.push_str(&raw[cursor..]);
            break;
        };
        let close = reasoning_start + close_offset;
        let after_close = close + close_tag.len();
        parsed.answer.push_str(&raw[cursor..open]);
        if parsed.detected && !parsed.reasoning.ends_with('\n') {
            parsed.reasoning.push('\n');
        }
        parsed.reasoning.push_str(&raw[reasoning_start..close]);
        parsed.detected = true;
        cursor = after_close;
    }
    if raw.is_empty() {
        parsed.answer.clear();
    }
    if !parsed.detected {
        parsed.answer = raw.to_owned();
    }
    parsed
}

fn metrics_for_conversation(
    latest: &Option<(u64, String)>,
    selected_id: Option<u64>,
) -> Option<&str> {
    let selected_id = selected_id?;
    latest.as_ref().and_then(|(conversation_id, metrics)| {
        (*conversation_id == selected_id).then_some(metrics.as_str())
    })
}

#[cfg(test)]
mod tests {
    use super::{
        Conversation, MAX_COMPOSED_USER_MESSAGE_BYTES, MAX_HISTORY_FILE_BYTES,
        MAX_TEXT_ATTACHMENT_BYTES, MAX_TEXT_ATTACHMENT_TOTAL_BYTES, QSynapseState, TextAttachment,
        build_user_message, context_usage_label, highlight_code, inline_markdown,
        is_importable_hub_qmf_filename, is_verified_importable_hub_qmf_file, load_conversations,
        metrics_for_conversation, model_load_block_reason, now_unix, parse_emitted_reasoning,
        prepare_context_messages, read_text_attachment, select_recent_turns,
    };
    use qml_serve::{ChatMessage, HubFile, LfsMetadata};
    use std::fs;
    use std::io::ErrorKind;
    use std::net::{SocketAddr, TcpListener};

    #[test]
    fn model_loading_requires_an_idle_single_residency_state() {
        assert_eq!(model_load_block_reason(false, false, false, false), None);
        assert!(
            model_load_block_reason(true, false, false, false)
                .unwrap()
                .contains("active operation")
        );
        assert!(
            model_load_block_reason(false, true, false, false)
                .unwrap()
                .contains("Unload")
        );
        assert!(
            model_load_block_reason(false, false, true, false)
                .unwrap()
                .contains("Unload")
        );
        assert!(
            model_load_block_reason(false, false, false, true)
                .unwrap()
                .contains("disconnect")
        );
    }

    #[test]
    fn disconnecting_an_existing_loopback_endpoint_never_sends_shutdown() {
        let listener = TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0))).unwrap();
        listener.set_nonblocking(true).unwrap();
        let address = listener.local_addr().unwrap();
        let mut state = QSynapseState {
            standalone_addr: Some(address),
            standalone_model: Some("externally managed".into()),
            ..QSynapseState::default()
        };

        state.stop_standalone_service();

        assert_eq!(state.standalone_addr, None);
        assert_eq!(state.standalone_model, None);
        assert!(state.server_message.contains("process was left running"));
        assert_eq!(listener.accept().unwrap_err().kind(), ErrorKind::WouldBlock);
    }

    #[test]
    fn markdown_inline_and_code_highlighter_emit_formatted_runs() {
        let markdown = inline_markdown("**bold** and `value`");
        assert_eq!(markdown.text, "bold and value");
        assert!(
            markdown
                .sections
                .iter()
                .any(|section| section.format.color
                    == eframe::egui::Color32::from_rgb(236, 228, 255))
        );
        assert!(
            markdown
                .sections
                .iter()
                .any(|section| section.format.font_id.family == eframe::egui::FontFamily::Monospace)
        );

        let code = highlight_code("fn answer() { let value = 42; }", "rust");
        assert_eq!(code.text, "fn answer() { let value = 42; }");
        assert!(
            code.sections
                .iter()
                .any(|section| section.format.color
                    == eframe::egui::Color32::from_rgb(192, 150, 255))
        );
        assert!(
            code.sections
                .iter()
                .any(|section| section.format.color
                    == eframe::egui::Color32::from_rgb(122, 204, 229))
        );
    }

    #[test]
    fn hub_inventory_only_offers_safe_root_level_qmf_files() {
        assert!(is_importable_hub_qmf_filename("qmr200.qmf"));
        assert!(is_importable_hub_qmf_filename("INT4_model.QMF"));
        let verified = HubFile {
            rfilename: "qmr200.qmf".into(),
            size: Some(42),
            lfs: Some(LfsMetadata {
                sha256: "a".repeat(64),
                size: 42,
            }),
        };
        let missing_lfs = HubFile {
            rfilename: "qmr200.qmf".into(),
            size: Some(42),
            lfs: None,
        };
        assert!(is_verified_importable_hub_qmf_file(&verified));
        assert!(!is_verified_importable_hub_qmf_file(&missing_lfs));
        for name in [
            "",
            "../model.qmf",
            "nested/model.qmf",
            "C:\\model.qmf",
            "model.qmf?download=1",
            "model.qmf ",
            &"x".repeat(161),
        ] {
            assert!(!is_importable_hub_qmf_filename(name), "accepted {name:?}");
        }
    }

    #[test]
    fn reasoning_mode_keeps_ordinary_model_output_unmodified() {
        let ordinary = "I can help with that. No private reasoning is provided.";
        let parsed = parse_emitted_reasoning(ordinary);
        assert!(!parsed.detected);
        assert!(parsed.reasoning.is_empty());
        assert_eq!(parsed.answer, ordinary);
    }

    #[test]
    fn recorded_qmr200_response_uses_reasoning_ordinary_fallback() {
        let run: serde_json::Value = serde_json::from_str(include_str!(
            "../../../experiments/qsynapse/2026-12-05-qmr200-standalone-chat/run.json"
        ))
        .expect("captured QMR-200 run record must remain valid JSON");
        assert_eq!(run["result"].as_str(), Some("passed"));
        assert_eq!(
            run["lifecycle"]["streamed_chat_completed_after_launcher_exit"].as_bool(),
            Some(true)
        );
        let raw = run["response"]["unedited_assistant_text"]
            .as_str()
            .expect("real model response must be preserved");
        let parsed = parse_emitted_reasoning(raw);
        assert!(!parsed.detected);
        assert!(parsed.reasoning.is_empty());
        assert_eq!(parsed.answer, raw);
    }

    #[test]
    fn reasoning_mode_separates_only_complete_emitted_think_spans() {
        let raw = "preamble<think>emitted trace</think>answer";
        let parsed = parse_emitted_reasoning(raw);
        assert!(parsed.detected);
        assert_eq!(parsed.reasoning, "emitted trace");
        assert_eq!(parsed.answer, "preambleanswer");
        assert_eq!(raw, "preamble<think>emitted trace</think>answer");

        let multiple =
            parse_emitted_reasoning("<think>first</think>middle<think>second</think>end");
        assert!(multiple.detected);
        assert_eq!(multiple.reasoning, "first\nsecond");
        assert_eq!(multiple.answer, "middleend");

        let gemma_channel =
            parse_emitted_reasoning("<|channel>thought\ndeliberate\n<channel|>final answer");
        assert!(gemma_channel.detected);
        assert_eq!(gemma_channel.reasoning, "deliberate\n");
        assert_eq!(gemma_channel.answer, "final answer");
    }

    #[test]
    fn incomplete_or_orphan_reasoning_markers_remain_ordinary_text() {
        for raw in [
            "before<think>unfinished",
            "<|channel>thought\nunfinished",
            "</think>orphan",
            "plain",
        ] {
            let parsed = parse_emitted_reasoning(raw);
            assert!(!parsed.detected, "misclassified {raw:?}");
            assert!(parsed.reasoning.is_empty());
            assert_eq!(parsed.answer, raw);
        }
    }

    #[test]
    fn latest_metrics_are_not_reused_for_another_conversation() {
        let latest = Some((42, "tokens=12 · total=3.0s".to_owned()));
        assert_eq!(
            metrics_for_conversation(&latest, Some(42)),
            Some("tokens=12 · total=3.0s")
        );
        assert_eq!(metrics_for_conversation(&latest, Some(7)), None);
        assert_eq!(metrics_for_conversation(&latest, None), None);
    }

    #[test]
    fn context_selection_sends_only_recent_turns_without_mutating_saved_history() {
        let messages = vec![
            ChatMessage::new("user", "old question"),
            ChatMessage::new("assistant", "old answer"),
            ChatMessage::new("user", "recent question"),
            ChatMessage::new("assistant", "recent answer"),
            ChatMessage::new("user", "current question"),
        ];
        let selected = select_recent_turns(&messages, 1);
        assert_eq!(
            selected
                .iter()
                .map(|message| message.content.as_str())
                .collect::<Vec<_>>(),
            ["recent question", "recent answer", "current question"]
        );
        assert_eq!(messages.len(), 5);
        assert_eq!(messages[0].content, "old question");
        assert_eq!(
            select_recent_turns(&messages, 0)
                .iter()
                .map(|message| message.content.as_str())
                .collect::<Vec<_>>(),
            ["current question"]
        );
        assert_eq!(
            select_recent_turns(&messages, 99)
                .iter()
                .map(|message| message.content.as_str())
                .collect::<Vec<_>>(),
            messages
                .iter()
                .map(|message| message.content.as_str())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn context_accounting_reports_exact_reserve_and_no_slot_cases() {
        let within = context_usage_label(80, 100, 20, 3);
        assert!(within.contains("80/100 tokens"));
        assert!(within.contains("20 available"));
        assert!(within.contains("older history remains saved locally"));

        let over_requested = context_usage_label(80, 100, 21, 3);
        assert!(over_requested.contains("only 20 remain"));
        assert!(over_requested.contains("below the requested 21"));

        let no_slot = context_usage_label(100, 100, 1, 0);
        assert!(no_slot.contains("no generation slot remains"));
        let unknown = context_usage_label(12, 0, 1, 0);
        assert!(unknown.contains("context limit is unknown"));
    }

    #[test]
    fn preview_context_clones_only_selected_recent_turns_and_keeps_prior_answers() {
        let history = vec![
            ChatMessage::new("user", "old question"),
            ChatMessage::new("assistant", "old answer"),
            ChatMessage::new("user", "recent question"),
            ChatMessage::new("assistant", "recent answer"),
        ];
        let with_recent =
            prepare_context_messages(&history, ChatMessage::new("user", "current"), 1);
        assert_eq!(
            with_recent
                .iter()
                .map(|message| message.content.as_str())
                .collect::<Vec<_>>(),
            ["recent question", "recent answer", "current"]
        );
        let without_history =
            prepare_context_messages(&history, ChatMessage::new("user", "current"), 0);
        assert_eq!(without_history.len(), 1);
        assert_eq!(without_history[0].content, "current");
        assert_eq!(history.len(), 4);
    }

    #[test]
    fn text_attachment_assembly_is_bounded_and_keeps_source_text_verbatim() {
        let text = "# Notes\nUse `exact bytes`.\n";
        let message = build_user_message(
            "Summarize these notes.",
            &[TextAttachment {
                name: "notes.md".into(),
                content: text.into(),
            }],
        )
        .unwrap();
        assert!(message.starts_with("Summarize these notes.\n\n[Attached text: notes.md]\n"));
        assert!(message.contains(text));
        assert!(message.ends_with("\n[End attached text]"));

        let too_many = vec![
            TextAttachment {
                name: "a.txt".into(),
                content: String::new()
            };
            5
        ];
        assert!(
            build_user_message("read", &too_many)
                .unwrap_err()
                .contains("at most 4")
        );
        let too_large = TextAttachment {
            name: "large.txt".into(),
            content: "x".repeat(MAX_TEXT_ATTACHMENT_TOTAL_BYTES + 1),
        };
        assert!(
            build_user_message("read", &[too_large])
                .unwrap_err()
                .contains("combined limit")
        );
        assert!(
            build_user_message(&"x".repeat(MAX_COMPOSED_USER_MESSAGE_BYTES + 1), &[])
                .unwrap_err()
                .contains("composed-message limit")
        );
        assert!(
            build_user_message(
                "read",
                &[TextAttachment {
                    name: "bad\nname.txt".into(),
                    content: "text".into(),
                }]
            )
            .unwrap_err()
            .contains("invalid display name")
        );
    }

    #[test]
    fn text_attachment_import_rejects_unsupported_malformed_binary_and_oversized_files() {
        let root = std::env::temp_dir().join(format!(
            "qml-qsynapse-attachment-{}-{}",
            now_unix(),
            std::process::id()
        ));
        fs::create_dir_all(&root).unwrap();
        let valid = root.join("notes.MD");
        fs::write(&valid, "valid UTF-8\nλ\n").unwrap();
        let loaded = read_text_attachment(&valid).unwrap();
        assert_eq!(loaded.name, "notes.MD");
        assert_eq!(loaded.content, "valid UTF-8\nλ\n");

        let unsupported = root.join("scan.pdf");
        fs::write(&unsupported, b"not PDF support").unwrap();
        assert!(
            read_text_attachment(&unsupported)
                .unwrap_err()
                .contains("unsupported extension")
        );
        let malformed = root.join("malformed.txt");
        fs::write(&malformed, [0xff, 0xfe]).unwrap();
        assert!(
            read_text_attachment(&malformed)
                .unwrap_err()
                .contains("not valid UTF-8")
        );
        let binary = root.join("binary.txt");
        fs::write(&binary, b"text\0binary").unwrap();
        assert!(
            read_text_attachment(&binary)
                .unwrap_err()
                .contains("binary/control")
        );
        let oversized = root.join("oversized.txt");
        fs::write(&oversized, vec![b'x'; MAX_TEXT_ATTACHMENT_BYTES + 1]).unwrap();
        assert!(
            read_text_attachment(&oversized)
                .unwrap_err()
                .contains("per-file limit")
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn conversation_history_roundtrips_and_oversized_files_are_ignored() {
        let root = std::env::temp_dir().join(format!(
            "qml-qsynapse-test-{}-{}",
            now_unix(),
            std::process::id()
        ));
        fs::create_dir_all(&root).unwrap();
        let path = root.join("history.json");
        let expected = Conversation {
            id: 17,
            title: "Test".into(),
            updated_unix: now_unix(),
            messages: vec![ChatMessage::new("user", "persist me")],
            parent_id: None,
        };
        fs::write(&path, serde_json::to_vec(&vec![expected.clone()]).unwrap()).unwrap();
        let loaded = load_conversations(&path);
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].messages[0].content, "persist me");
        fs::write(&path, vec![b' '; MAX_HISTORY_FILE_BYTES + 1]).unwrap();
        assert!(load_conversations(&path).is_empty());
        fs::remove_dir_all(root).unwrap();
    }
}
