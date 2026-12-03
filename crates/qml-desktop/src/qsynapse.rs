//! Native Q-Synapse workspace orchestration. Only Chat is currently executable;
//! other mode tabs remain explicit, non-operational roadmap surfaces.

use eframe::egui::{self, Color32, RichText};
use qml_runtime::QCoreBackend;
use qml_serve::{
    ChatCompletionRequest, ChatMessage, CoreInferenceService, DownloadProgress,
    DownloadedModelBundle, HuggingFaceClient, ServeHandle, start_loopback_server,
};
use serde::{Deserialize, Serialize};
use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

const DEFAULT_REPOSITORY: &str = "ShamelesAbyss/Qwen2.5-Coder-14B-Instruct-QMF";
const DEFAULT_REVISION: &str = "5a21fc1da6a7ce45eee47c6c87fa20c7b94bd765";
const DEFAULT_QMF: &str = "qmr200.qmf";
const MAX_HISTORY_FILE_BYTES: usize = 32 * 1024 * 1024;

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
}

enum Event {
    DownloadProgress(DownloadProgress),
    Downloaded(Result<DownloadedModelBundle, String>),
    Loaded(Result<Arc<Mutex<CoreInferenceService>>, String>),
    ChatText {
        conversation_id: u64,
        text: String,
    },
    ChatFinished {
        conversation_id: u64,
        result: Result<String, String>,
    },
}

/// Stateful native Q-Synapse workspace with local-only persistence and model residency.
pub struct QSynapseState {
    mode: Mode,
    repo_id: String,
    revision: String,
    qmf_filename: String,
    download_root: String,
    qmf_path: String,
    config_path: String,
    tokenizer_path: String,
    model_id: String,
    use_gpu: bool,
    max_tokens: usize,
    temperature: f64,
    system_prompt: String,
    composer: String,
    search: String,
    rename_buffer: String,
    conversations: Vec<Conversation>,
    selected: usize,
    service: Option<Arc<Mutex<CoreInferenceService>>>,
    serve_handle: Option<ServeHandle>,
    server_message: String,
    status: String,
    progress: Option<DownloadProgress>,
    download_cancel: Arc<AtomicBool>,
    chat_cancel: Option<Arc<AtomicBool>>,
    receiver: Option<Receiver<Event>>,
    worker_active: bool,
    latest_metrics: Option<String>,
    imported_path: Option<PathBuf>,
}

impl Default for QSynapseState {
    fn default() -> Self {
        let data_dir = crate::state::app_data_dir();
        let history_path = data_dir.join("qsynapse").join("conversations.json");
        let conversations = load_conversations(&history_path);
        let selected = conversations.len().saturating_sub(1);
        Self {
            mode: Mode::Chat,
            repo_id: DEFAULT_REPOSITORY.to_owned(),
            revision: DEFAULT_REVISION.to_owned(),
            qmf_filename: DEFAULT_QMF.to_owned(),
            download_root: data_dir.join("models").display().to_string(),
            qmf_path: String::new(),
            config_path: String::new(),
            tokenizer_path: String::new(),
            model_id: "qmr200-local".to_owned(),
            use_gpu: false,
            max_tokens: 128,
            temperature: 0.0,
            system_prompt: "You are a helpful assistant. Be accurate and concise.".to_owned(),
            composer: String::new(),
            search: String::new(),
            rename_buffer: String::new(),
            conversations,
            selected,
            service: None,
            serve_handle: None,
            server_message: "QML Serve is stopped; no network listener is active.".to_owned(),
            status: "Choose a local QMF bundle or download a pinned public model, then load it into Q-Core.".to_owned(),
            progress: None,
            download_cancel: Arc::new(AtomicBool::new(false)),
            chat_cancel: None,
            receiver: None,
            worker_active: false,
            latest_metrics: None,
            imported_path: None,
        }
    }
}

impl QSynapseState {
    pub fn take_imported_path(&mut self) -> Option<PathBuf> {
        self.imported_path.take()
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
                Event::DownloadProgress(progress) => self.progress = Some(progress),
                Event::Downloaded(Ok(bundle)) => {
                    self.qmf_path = bundle.qmf_path.display().to_string();
                    self.config_path = bundle.config_path.display().to_string();
                    self.tokenizer_path = bundle.tokenizer_path.display().to_string();
                    self.model_id = format!("{}:{}", bundle.repo_id, bundle.variant);
                    self.imported_path = Some(bundle.qmf_path.clone());
                    self.progress = None;
                    self.worker_active = false;
                    self.receiver = None;
                    self.status = format!(
                        "Verified {} bytes from {} at {}; QMF is ready for explicit import/load.",
                        bundle.total_bytes, bundle.repo_id, bundle.revision
                    );
                }
                Event::Downloaded(Err(error)) => {
                    self.progress = None;
                    self.worker_active = false;
                    self.receiver = None;
                    self.status = format!("Download/import failed safely: {error}");
                }
                Event::Loaded(Ok(service)) => {
                    self.service = Some(service);
                    self.worker_active = false;
                    self.receiver = None;
                    self.status = "Q-Core model loaded; the desktop and optional loopback API share this single residency.".to_owned();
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
                    match result {
                        Ok(metrics) => {
                            self.latest_metrics = Some(metrics);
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
            }
        }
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
        thread::spawn(move || {
            let result = HuggingFaceClient::new().and_then(|client| {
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
            QCoreBackend::GpuFull
        } else {
            QCoreBackend::Cpu
        };
        let model_id = self.model_id.clone();
        let (sender, receiver) = mpsc::channel();
        self.receiver = Some(receiver);
        self.worker_active = true;
        self.status =
            format!("Loading QMF into Q-Core ({backend:?}); this may use substantial RAM/VRAM…");
        let ctx = ctx.clone();
        thread::spawn(move || {
            let loaded = CoreInferenceService::load(model_id, &qmf, &config, &tokenizer, backend)
                .map(|service| Arc::new(Mutex::new(service)));
            let _ = sender.send(Event::Loaded(loaded));
            ctx.request_repaint();
        });
    }

    fn begin_chat(&mut self, ctx: &egui::Context, regenerate: bool) {
        if self.worker_active {
            return;
        }
        let Some(service) = self.service.as_ref().cloned() else {
            self.status = "Load a model into Q-Core before starting a conversation.".into();
            return;
        };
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
        } else if !regenerate {
            let prompt = self.composer.trim().to_owned();
            if prompt.is_empty() {
                return;
            }
            conversation.messages.push(ChatMessage {
                role: "user".into(),
                content: prompt.clone(),
            });
            if conversation.title == "New conversation" {
                conversation.title = prompt.chars().take(56).collect();
            }
            self.composer.clear();
        }
        if conversation
            .messages
            .last()
            .is_none_or(|message| message.role != "user")
        {
            return;
        }
        conversation.messages.push(ChatMessage {
            role: "assistant".into(),
            content: String::new(),
        });
        conversation.updated_unix = now_unix();
        let conversation_id = conversation.id;
        let messages = conversation.messages[..conversation.messages.len() - 1].to_vec();
        let request = ChatCompletionRequest {
            model: None,
            messages,
            prompt: None,
            system_prompt: Some(self.system_prompt.clone()),
            max_tokens: Some(self.max_tokens.clamp(1, 4096)),
            temperature: Some(self.temperature.clamp(0.0, 2.0)),
            seed: Some(0),
            stream: Some(false),
        };
        let (sender, receiver) = mpsc::channel();
        self.receiver = Some(receiver);
        self.worker_active = true;
        let cancel = Arc::new(AtomicBool::new(false));
        self.chat_cancel = Some(Arc::clone(&cancel));
        self.status = "Q-Core is generating; output streams into this conversation.".into();
        let ctx = ctx.clone();
        thread::spawn(move || {
            let result = service.lock()
                .map_err(|_| "Q-Core service lock is poisoned".to_owned())
                .and_then(|service| {
                    service.generate_chat(&request, |text| {
                        let _ = sender.send(Event::ChatText { conversation_id, text: text.to_owned() });
                        ctx.request_repaint();
                        !cancel.load(Ordering::SeqCst)
                    }).map(|response| format!(
                        "Prompt {} tokens · completion {} tokens · prefill {:.3}s · TTFT {} · decode {:.3}s ({:.2} tok/s) · total {:.3}s · stop {:?}",
                        response.qml_metrics.prompt_tokens,
                        response.qml_metrics.completion_tokens,
                        response.qml_metrics.prefill_micros as f64 / 1_000_000.0,
                        response.qml_metrics.time_to_first_token_micros.map(|v| format!("{:.3}s", v as f64 / 1_000_000.0)).unwrap_or_else(|| "n/a".into()),
                        response.qml_metrics.decode_micros as f64 / 1_000_000.0,
                        response.qml_metrics.decode_tokens_per_second,
                        response.qml_metrics.end_to_end_micros as f64 / 1_000_000.0,
                        response.qml_metrics.finish_reason,
                    ))
                });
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
        });
        self.selected = self.conversations.len() - 1;
        self.rename_buffer.clear();
        self.save();
    }

    fn draw_model_panel(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.heading(RichText::new("MODEL • Q-CORE").color(Color32::from_rgb(191, 157, 255)));
        ui.label("Download uses pinned public Hub metadata, LFS hashes and staged no-overwrite publication.");
        egui::CollapsingHeader::new("Public Hugging Face import")
            .default_open(self.service.is_none())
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
            .default_open(self.qmf_path.is_empty())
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
        ui.horizontal(|ui| {
            ui.label("Model ID");
            ui.text_edit_singleline(&mut self.model_id);
            ui.checkbox(&mut self.use_gpu, "Q-Core GpuFull");
            if ui
                .add_enabled(!self.worker_active, egui::Button::new("Load model"))
                .clicked()
            {
                self.start_load(ctx);
            }
        });
        if let Some(service) = &self.service {
            let model = service
                .lock()
                .map(|s| {
                    format!(
                        "Loaded: {} · context {} · {}",
                        s.model_id(),
                        s.context_limit(),
                        s.backend().backend
                    )
                })
                .unwrap_or_else(|_| "Loaded service lock poisoned".into());
            ui.label(RichText::new(model).color(Color32::from_rgb(98, 220, 185)));
            ui.horizontal(|ui| {
                if self.serve_handle.is_none() && ui.button("Start loopback QML Serve").clicked() {
                    match start_loopback_server(
                        Arc::clone(service),
                        SocketAddr::from(([127, 0, 0, 1], 4317)),
                    ) {
                        Ok(handle) => {
                            self.server_message =
                                format!("Serving only on {}", handle.local_addr());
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
            });
        }
        ui.label(RichText::new(&self.server_message).color(Color32::from_rgb(96, 196, 227)));
    }

    pub fn show(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        self.poll();
        ui.heading(
            RichText::new("Q-SYNAPSE")
                .size(26.0)
                .strong()
                .color(Color32::from_rgb(223, 210, 255)),
        );
        ui.label(
            RichText::new(
                "Native interactive workspace • PRISM observatory identity • local-first Q-Core",
            )
            .color(Color32::from_rgb(145, 157, 188)),
        );
        ui.separator();
        ui.horizontal(|ui| {
            for (mode, label) in [
                (Mode::Chat, "Chat"),
                (Mode::Reasoning, "Reasoning"),
                (Mode::Agent, "Agent"),
                (Mode::Comparison, "Comparison"),
            ] {
                if ui.selectable_label(self.mode == mode, label).clicked() {
                    self.mode = mode;
                }
            }
        });
        ui.add_space(6.0);
        self.draw_model_panel(ui, ctx);
        ui.separator();
        if self.mode != Mode::Chat {
            let (name, note) = match self.mode {
                Mode::Reasoning => (
                    "Reasoning mode",
                    "Only explicitly emitted supported reasoning tokens may be separated. The current ChatML-only path does not claim or synthesize hidden reasoning.",
                ),
                Mode::Agent => (
                    "Agent mode",
                    "No model-validated structured tool calling or sandboxed execution is enabled yet. No commands or files are executed from generated text.",
                ),
                Mode::Comparison => (
                    "Comparison laboratory",
                    "Synchronized multi-representation runs and reproducible report export are not yet wired to Q-Core.",
                ),
                Mode::Chat => unreachable!(),
            };
            ui.group(|ui| {
                ui.heading(name);
                ui.label(note);
            });
            ui.label("This mode is intentionally informational until the corresponding runtime behavior and safety gates are implemented.");
            ui.label(RichText::new(&self.status).color(Color32::from_rgb(105, 218, 187)));
            return;
        }
        self.draw_chat(ui, ctx);
    }

    fn draw_chat(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.columns(2, |columns| {
            let side = &mut columns[0];
            side.set_min_width(235.0);
            side.horizontal(|ui| {
                ui.heading("Conversations");
                if ui.button("＋").on_hover_text("New conversation").clicked() { self.new_conversation(); }
            });
            side.text_edit_singleline(&mut self.search).on_hover_text("Search conversation titles and messages");
            let query = self.search.to_lowercase();
            egui::ScrollArea::vertical().max_height(260.0).show(side, |ui| {
                for index in 0..self.conversations.len() {
                    let conversation = &self.conversations[index];
                    let matches = query.is_empty() || conversation.title.to_lowercase().contains(&query) || conversation.messages.iter().any(|m| m.content.to_lowercase().contains(&query));
                    if matches && ui.selectable_label(self.selected == index, &conversation.title).clicked() { self.selected = index; self.rename_buffer = conversation.title.clone(); }
                }
            });
            if let Some(conversation) = self.conversations.get(self.selected).cloned() {
                if self.rename_buffer.is_empty() { self.rename_buffer = conversation.title.clone(); }
                side.horizontal(|ui| {
                    ui.text_edit_singleline(&mut self.rename_buffer);
                    if ui.small_button("Rename").clicked() {
                        if let Some(c) = self.conversations.get_mut(self.selected) { c.title = self.rename_buffer.trim().to_owned(); }
                        self.save();
                    }
                });
                side.horizontal(|ui| {
                    if ui.small_button("Duplicate").clicked() {
                        let mut duplicate = conversation.clone();
                        duplicate.id = now_unix().wrapping_mul(1_000_003).wrapping_add(self.conversations.len() as u64);
                        duplicate.title.push_str(" (copy)");
                        duplicate.updated_unix = now_unix();
                        self.conversations.push(duplicate);
                        self.selected = self.conversations.len() - 1;
                        self.save();
                    }
                    if ui.small_button("Delete").clicked() {
                        self.conversations.remove(self.selected);
                        self.selected = self.selected.min(self.conversations.len().saturating_sub(1));
                        self.rename_buffer.clear();
                        self.save();
                    }
                    if ui.small_button("Export JSON…").clicked()
                        && let Some(path) = rfd::FileDialog::new().add_filter("JSON", &["json"]).set_file_name("qsynapse-conversation.json").save_file()
                        && let Some(c) = self.conversations.get(self.selected)
                    {
                        let export = serde_json::to_vec_pretty(c).and_then(|bytes| fs::write(path, bytes).map_err(serde_json::Error::io));
                        if let Err(error) = export { self.status = format!("Conversation export failed: {error}"); }
                    }
                });
            }
            side.separator();
            egui::CollapsingHeader::new("System prompt & generation").default_open(false).show(side, |ui| {
                ui.label("System prompt");
                ui.add(egui::TextEdit::multiline(&mut self.system_prompt).desired_rows(3));
                ui.add(egui::Slider::new(&mut self.max_tokens, 1..=1024).text("Maximum new tokens"));
                ui.add(egui::Slider::new(&mut self.temperature, 0.0..=2.0).text("Temperature"));
                ui.label("Context limit is enforced by the loaded Q-Core config; unsupported settings are not exposed.");
            });
            let main = &mut columns[1];
            let title = self.conversations.get(self.selected).map(|c| c.title.clone()).unwrap_or_else(|| "Conversation".into());
            main.heading(title);
            let mut regenerate = false;
            let mut resend_edited: Option<(usize, String)> = None;
            egui::ScrollArea::vertical().max_height(400.0).stick_to_bottom(true).show(main, |ui| {
                if let Some(conversation) = self.conversations.get_mut(self.selected) {
                    let message_count = conversation.messages.len();
                    for index in 0..message_count {
                        let message = &mut conversation.messages[index];
                        let who = if message.role == "assistant" { "Q-Core" } else { "You" };
                        ui.group(|ui| {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(who).strong().color(if message.role == "assistant" { Color32::from_rgb(147, 211, 255) } else { Color32::from_rgb(207, 185, 255) }));
                                if ui.small_button("Copy").clicked() { ui.ctx().copy_text(message.content.clone()); }
                                if message.role == "assistant" && index + 1 == message_count && !self.worker_active && ui.small_button("Regenerate").clicked() { regenerate = true; }
                            });
                            if message.role == "user" {
                                ui.add(egui::TextEdit::multiline(&mut message.content).desired_rows(2).desired_width(f32::INFINITY));
                                if !self.worker_active && ui.small_button("Resend edited prompt").clicked() {
                                    resend_edited = Some((index, message.content.clone()));
                                }
                            } else {
                                show_markdown(ui, &message.content);
                            }
                        });
                    }
                }
            });
            if let Some((index, edited_text)) = resend_edited {
                if let Some(conversation) = self.conversations.get_mut(self.selected) { conversation.messages.truncate(index); }
                self.composer = edited_text;
                self.begin_chat(ctx, false);
            } else if regenerate {
                self.begin_chat(ctx, true);
            }
            main.separator();
            main.add(egui::TextEdit::multiline(&mut self.composer).desired_rows(3).desired_width(f32::INFINITY).hint_text("Message Q-Core… (Enter is newline; use Send to submit)"));
            main.horizontal(|ui| {
                if ui.add_enabled(!self.worker_active && !self.composer.trim().is_empty(), egui::Button::new("Send")).clicked() { self.begin_chat(ctx, false); }
                if self.worker_active && self.chat_cancel.is_some() && ui.button("Stop generation").clicked() {
                    if let Some(cancel) = &self.chat_cancel { cancel.store(true, Ordering::SeqCst); }
                    self.status = "Cancellation requested; current generated text will be retained.".into();
                }
            });
            if let Some(metrics) = &self.latest_metrics { main.label(RichText::new(metrics).color(Color32::from_rgb(100, 216, 187))); }
            main.label(RichText::new(&self.status).color(Color32::from_rgb(144, 156, 188)));
        });
    }
}

fn show_markdown(ui: &mut egui::Ui, markdown: &str) {
    let mut in_code = false;
    let mut language = String::new();
    let mut code = String::new();
    for line in markdown.lines() {
        let trimmed = line.trim_start();
        if let Some(fence) = trimmed.strip_prefix("```") {
            if in_code {
                show_code_block(ui, &language, &code);
                code.clear();
                language.clear();
                in_code = false;
            } else {
                language = fence.trim().to_owned();
                in_code = true;
            }
            continue;
        }
        if in_code {
            code.push_str(line);
            code.push('\n');
            continue;
        }
        if let Some(heading) = line.strip_prefix("### ") {
            ui.label(
                RichText::new(heading)
                    .strong()
                    .size(16.0)
                    .color(Color32::from_rgb(197, 174, 255)),
            );
        } else if let Some(heading) = line.strip_prefix("## ") {
            ui.label(
                RichText::new(heading)
                    .strong()
                    .size(19.0)
                    .color(Color32::from_rgb(197, 174, 255)),
            );
        } else if let Some(heading) = line.strip_prefix("# ") {
            ui.label(
                RichText::new(heading)
                    .strong()
                    .size(22.0)
                    .color(Color32::from_rgb(197, 174, 255)),
            );
        } else if let Some(item) = line.strip_prefix("- ").or_else(|| line.strip_prefix("* ")) {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("•").color(Color32::from_rgb(82, 203, 226)));
                ui.add(
                    egui::Label::new(inline_markdown(item))
                        .wrap()
                        .selectable(true),
                );
            });
        } else if line.trim().is_empty() {
            ui.add_space(3.0);
        } else {
            ui.add(
                egui::Label::new(inline_markdown(line))
                    .wrap()
                    .selectable(true),
            );
        }
    }
    if in_code {
        show_code_block(ui, &language, &code);
    }
}

fn inline_markdown(line: &str) -> egui::text::LayoutJob {
    let mut job = egui::text::LayoutJob::default();
    let regular = egui::TextFormat {
        font_id: egui::FontId::proportional(14.0),
        color: Color32::from_rgb(214, 219, 235),
        ..Default::default()
    };
    let strong = egui::TextFormat {
        font_id: egui::FontId::proportional(14.0),
        color: Color32::from_rgb(236, 228, 255),
        ..Default::default()
    };
    let inline_code = egui::TextFormat {
        font_id: egui::FontId::monospace(13.0),
        color: Color32::from_rgb(116, 218, 236),
        ..Default::default()
    };
    let mut rest = line;
    while !rest.is_empty() {
        let bold_at = rest.find("**");
        let code_at = rest.find('`');
        let next = match (bold_at, code_at) {
            (Some(a), Some(b)) => Some((a.min(b), if a <= b { "**" } else { "`" })),
            (Some(a), None) => Some((a, "**")),
            (None, Some(b)) => Some((b, "`")),
            (None, None) => None,
        };
        let Some((index, delimiter)) = next else {
            job.append(rest, 0.0, regular.clone());
            break;
        };
        if index > 0 {
            job.append(&rest[..index], 0.0, regular.clone());
        }
        let content_start = index + delimiter.len();
        if let Some(relative_end) = rest[content_start..].find(delimiter) {
            let end = content_start + relative_end;
            let format = if delimiter == "**" {
                strong.clone()
            } else {
                inline_code.clone()
            };
            job.append(&rest[content_start..end], 0.0, format);
            rest = &rest[end + delimiter.len()..];
        } else {
            job.append(delimiter, 0.0, regular.clone());
            rest = &rest[content_start..];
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

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs())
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

#[cfg(test)]
mod tests {
    use super::{
        Conversation, MAX_HISTORY_FILE_BYTES, highlight_code, inline_markdown, load_conversations,
        now_unix,
    };
    use qml_serve::ChatMessage;
    use std::fs;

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
            messages: vec![ChatMessage {
                role: "user".into(),
                content: "persist me".into(),
            }],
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
