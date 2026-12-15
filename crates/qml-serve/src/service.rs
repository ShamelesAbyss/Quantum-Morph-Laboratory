use qml_format::{QmfBudget, QmfFileReader};
use qml_runtime::{
    GenerationFinishReason, GenerationResult, KvCacheMode, QCoreBackend, QCoreBackendStats,
    QCoreLoadOptions, QCoreModel, SamplingParams, SessionKvCache, TransformerConfig,
};
use qml_tokenizer::BpeTokenizer;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;
use std::fs::{self, File};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_CONFIG_BYTES: u64 = 4 * 1024 * 1024;
const MAX_OUTPUT_TOKENS: usize = 4096;
const MAX_CHAT_MESSAGES: usize = 128;
const MAX_CHAT_INPUT_BYTES: usize = 1024 * 1024;
const MAX_STOP_SEQUENCES: usize = 8;
static COMPLETION_SEQUENCE: AtomicU64 = AtomicU64::new(1);

/// OpenAI / Ollama compatible tool specification for experimental Agent & API tool calling.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ToolDefinition {
    #[serde(default = "default_tool_type", rename = "type")]
    pub kind: String,
    pub function: ToolFunctionSpec,
}

fn default_tool_type() -> String {
    "function".to_owned()
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ToolFunctionSpec {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub parameters: Option<Value>,
}

/// Validated structured tool invocation emitted by a model.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ToolCallFunction,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: String,
}

/// One role/content entry for the supported ChatML conversation format.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
}

impl ChatMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }
    }
}

fn deserialize_stop_sequences<'de, D>(deserializer: D) -> Result<Option<Vec<String>>, D::Error>
where
    D: Deserializer<'de>,
{
    let value: Option<Value> = Option::deserialize(deserializer)?;
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(vec![s])),
        Some(Value::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    Value::String(s) => out.push(s),
                    _ => return Err(serde::de::Error::custom("stop entries must be strings")),
                }
            }
            Ok(Some(out))
        }
        _ => Err(serde::de::Error::custom(
            "stop must be a string or array of strings",
        )),
    }
}

/// Bounded request shape shared by OpenAI Chat Completions, Ollama `/api/chat`, and desktop Q-Synapse.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub system_prompt: Option<String>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub top_p: Option<f64>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub repeat_penalty: Option<f64>,
    #[serde(default, deserialize_with = "deserialize_stop_sequences")]
    pub stop: Option<Vec<String>>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub tools: Option<Vec<ToolDefinition>>,
    #[serde(default)]
    pub session_id: Option<String>,
}

/// Bounded request shape for raw text completions (`POST /v1/completions` and Ollama `/api/generate`).
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct TextCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub prompt: String,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub top_p: Option<f64>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub repeat_penalty: Option<f64>,
    #[serde(default, deserialize_with = "deserialize_stop_sequences")]
    pub stop: Option<Vec<String>>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stream: Option<bool>,
}

/// Measured Q-Core timing and stop metadata, without synthesized performance claims.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMetrics {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub prefill_micros: u64,
    pub time_to_first_token_micros: Option<u64>,
    pub decode_micros: u64,
    pub decode_tokens_per_second: f64,
    pub end_to_end_micros: u64,
    pub end_to_end_tokens_per_second: f64,
    pub finish_reason: GenerationFinishReason,
    #[serde(default)]
    pub kv_cache_mode: String,
    #[serde(default)]
    pub kv_prefix_reused_tokens: usize,
    #[serde(default)]
    pub backend: String,
}

/// OpenAI-compatible non-streaming chat response plus namespaced native timing measurements.
#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionResponse {
    /// Native evidence for local benchmarks, not part of the server wire protocol.
    #[serde(skip)]
    pub generated_token_ids: Vec<usize>,
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: ChatUsage,
    pub qml_metrics: ChatMetrics,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatChoice {
    pub index: usize,
    pub message: ChatMessage,
    pub finish_reason: &'static str,
}

/// OpenAI-compatible non-streaming text completion response.
#[derive(Debug, Clone, Serialize)]
pub struct TextCompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<TextChoice>,
    pub usage: ChatUsage,
    pub qml_metrics: ChatMetrics,
}

#[derive(Debug, Clone, Serialize)]
pub struct TextChoice {
    pub index: usize,
    pub text: String,
    pub finish_reason: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatUsage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

struct SessionState {
    session_key: Option<String>,
    kv: SessionKvCache,
}

/// Reusable local inference engine over one loaded QMF representation with persistent KV-cache reuse.
pub struct CoreInferenceService {
    model_id: String,
    model: QCoreModel,
    tokenizer: BpeTokenizer,
    config: TransformerConfig,
    kv_mode: KvCacheMode,
    session: Mutex<SessionState>,
}

impl CoreInferenceService {
    /// Load a local model bundle using Q-Core's bounded config, tokenizer and QMF readers.
    /// Automatically enables GPU INT8 KV-cache when hardware GPU Full is active and context
    /// memory benefits, while preserving exact caller backend selection.
    pub fn load(
        model_id: impl Into<String>,
        qmf_path: impl AsRef<Path>,
        config_path: impl AsRef<Path>,
        tokenizer_path: impl AsRef<Path>,
        backend: QCoreBackend,
    ) -> Result<Self, String> {
        let kv_mode = if matches!(backend, QCoreBackend::Auto | QCoreBackend::GpuFull) {
            KvCacheMode::Int8
        } else {
            KvCacheMode::Fp64
        };
        Self::load_with_kv_mode(
            model_id,
            qmf_path,
            config_path,
            tokenizer_path,
            backend,
            kv_mode,
        )
    }

    /// Load a local model bundle with an explicit [`QCoreBackend`] and [`KvCacheMode`].
    pub fn load_with_kv_mode(
        model_id: impl Into<String>,
        qmf_path: impl AsRef<Path>,
        config_path: impl AsRef<Path>,
        tokenizer_path: impl AsRef<Path>,
        backend: QCoreBackend,
        kv_mode: KvCacheMode,
    ) -> Result<Self, String> {
        Self::load_with_options(
            model_id,
            qmf_path,
            config_path,
            tokenizer_path,
            backend,
            kv_mode,
            QCoreLoadOptions::default(),
        )
    }

    /// Load a local model bundle with an explicit [`QCoreBackend`], [`KvCacheMode`], and [`QCoreLoadOptions`].
    pub fn load_with_options(
        model_id: impl Into<String>,
        qmf_path: impl AsRef<Path>,
        config_path: impl AsRef<Path>,
        tokenizer_path: impl AsRef<Path>,
        backend: QCoreBackend,
        kv_mode: KvCacheMode,
        options: QCoreLoadOptions,
    ) -> Result<Self, String> {
        let config_path = config_path.as_ref();
        let config_size = fs::metadata(config_path)
            .map_err(|err| {
                format!(
                    "cannot stat runtime config {}: {err}",
                    config_path.display()
                )
            })?
            .len();
        if config_size > MAX_CONFIG_BYTES {
            return Err(format!("runtime config exceeds {MAX_CONFIG_BYTES} bytes"));
        }
        let config_bytes = fs::read(config_path).map_err(|err| {
            format!(
                "cannot read runtime config {}: {err}",
                config_path.display()
            )
        })?;
        let mut config = TransformerConfig::from_hf_config_bytes(&config_bytes)
            .map_err(|err| format!("Q-Core rejected runtime config: {err}"))?;
        let mut tokenizer = BpeTokenizer::from_file(tokenizer_path)
            .map_err(|err| format!("cannot load supported tokenizer: {err}"))?;
        let gen_config_path = config_path.with_file_name("generation_config.json");
        if gen_config_path.exists()
            && fs::metadata(&gen_config_path)
                .map(|m| m.len() <= MAX_CONFIG_BYTES)
                .unwrap_or(false)
            && let Ok(gen_bytes) = fs::read(&gen_config_path)
            && let Ok(gen_eos) = TransformerConfig::parse_generation_config_eos_bytes(&gen_bytes)
        {
            for id in gen_eos {
                if !config.eos_token_ids.contains(&id) {
                    config.eos_token_ids.push(id);
                }
            }
        }
        if !config.eos_token_ids.is_empty() {
            let mut merged: Vec<u32> = tokenizer.eos_token_ids().to_vec();
            for &id in &config.eos_token_ids {
                if let Ok(id_u32) = u32::try_from(id)
                    && !merged.contains(&id_u32)
                {
                    merged.push(id_u32);
                }
            }
            tokenizer = tokenizer.with_eos_token_ids(merged);
        }
        if !tokenizer.supports_chatml()
            && !tokenizer.supports_mistral_inst()
            && !tokenizer.supports_deepseek_chat()
            && !tokenizer.supports_gemma4_chat()
        {
            return Err(
                "Q-Synapse requires explicit ChatML, Gemma 4 turn, Mistral [INST], or DeepSeek reasoning markers; no alternate template is inferred".into(),
            );
        }
        let qmf_file = File::open(qmf_path.as_ref()).map_err(|err| {
            format!(
                "cannot open QMF artifact {}: {err}",
                qmf_path.as_ref().display()
            )
        })?;
        let mut reader = QmfFileReader::open(qmf_file, &QmfBudget::default())
            .map_err(|err| format!("Q-Core rejected QMF container: {err}"))?;
        let model =
            QCoreModel::from_qmf_reader_with_options(&mut reader, config.clone(), backend, options)
                .map_err(|err| format!("Q-Core model load failed: {err}"))?;
        config.max_seq_len = model.config().max_seq_len;
        let session = Mutex::new(SessionState {
            session_key: None,
            kv: SessionKvCache::new(config.num_layers, kv_mode),
        });
        Ok(Self {
            model_id: model_id.into(),
            model,
            tokenizer,
            config,
            kv_mode,
            session,
        })
    }

    /// Construct around already-loaded Q-Core pieces, primarily for embedding and fixtures.
    pub fn from_loaded(
        model_id: impl Into<String>,
        model: QCoreModel,
        tokenizer: BpeTokenizer,
    ) -> Result<Self, String> {
        if !tokenizer.supports_chatml()
            && !tokenizer.supports_mistral_inst()
            && !tokenizer.supports_deepseek_chat()
            && !tokenizer.supports_gemma4_chat()
        {
            return Err(
                "Q-Synapse requires explicit ChatML, Gemma 4 turn, Mistral [INST], or DeepSeek reasoning markers"
                    .into(),
            );
        }
        let config = model.config().clone();
        let kv_mode = if model.backend_stats().gpu_adapter.is_some() {
            KvCacheMode::Int8
        } else {
            KvCacheMode::Fp64
        };
        let session = Mutex::new(SessionState {
            session_key: None,
            kv: SessionKvCache::new(config.num_layers, kv_mode),
        });
        Ok(Self {
            model_id: model_id.into(),
            model,
            tokenizer,
            config,
            kv_mode,
            session,
        })
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub fn context_limit(&self) -> usize {
        self.config.max_seq_len
    }

    pub fn sparse_telemetry(&self) -> Option<qml_runtime::SparseMoeTelemetrySnapshot> {
        if self.config.family() == qml_runtime::ArchitectureFamily::Lfm2Moe
            || self
                .config
                .hybrid
                .as_ref()
                .is_some_and(|h| h.gemma4.as_ref().is_some_and(|g| g.enable_moe_block))
        {
            Some(self.model.sparse_telemetry())
        } else {
            None
        }
    }

    pub fn kv_cache_mode(&self) -> KvCacheMode {
        self.kv_mode
    }

    pub fn kv_cache_mode_label(&self) -> &'static str {
        match self.kv_mode {
            KvCacheMode::Int8 => "int8",
            KvCacheMode::Fp64 => {
                if self.model.backend_stats().gpu_adapter.is_some() {
                    "fp32"
                } else {
                    "fp64"
                }
            }
        }
    }

    pub fn kv_vram_bytes(&self) -> u64 {
        self.session.lock().map(|s| s.kv.vram_bytes()).unwrap_or(0)
    }

    pub fn reset_kv_cache(&self) {
        if let Ok(mut session) = self.session.lock() {
            session.session_key = None;
            session.kv.clear();
        }
    }

    /// Count the exact ChatML prompt tokens using the loaded tokenizer and request normalization.
    pub fn prompt_token_count(&self, request: &ChatCompletionRequest) -> Result<usize, String> {
        count_chat_prompt_tokens(&self.tokenizer, request)
    }

    /// Clone only the bounded tokenizer for desktop previews after model residency is released.
    pub fn tokenizer_snapshot(&self) -> BpeTokenizer {
        self.tokenizer.clone()
    }

    pub fn backend(&self) -> &QCoreBackendStats {
        self.model.backend_stats()
    }

    pub fn config(&self) -> &TransformerConfig {
        &self.config
    }

    /// Generate one conversation turn. `on_text` is called with incrementally decoded UTF-8.
    pub fn generate_chat<F>(
        &self,
        request: &ChatCompletionRequest,
        on_text: F,
    ) -> Result<ChatCompletionResponse, String>
    where
        F: FnMut(&str) -> bool,
    {
        let never_cancel = AtomicBool::new(false);
        self.generate_chat_cancellable(request, next_completion_id(), &never_cancel, on_text)
    }

    /// Generate one conversation turn with a caller-selected response id for SSE consistency.
    pub fn generate_chat_with_id<F>(
        &self,
        request: &ChatCompletionRequest,
        id: String,
        on_text: F,
    ) -> Result<ChatCompletionResponse, String>
    where
        F: FnMut(&str) -> bool,
    {
        let never_cancel = AtomicBool::new(false);
        self.generate_chat_cancellable(request, id, &never_cancel, on_text)
    }

    /// Generate one conversation turn with cooperative cancellation during BOTH prefill and decode,
    /// multi-turn KV prefix reuse, stop sequences, full sampling params, and validated tool calling.
    pub fn generate_chat_cancellable<F>(
        &self,
        request: &ChatCompletionRequest,
        id: String,
        cancel: &AtomicBool,
        mut on_text: F,
    ) -> Result<ChatCompletionResponse, String>
    where
        F: FnMut(&str) -> bool,
    {
        if let Some(requested_model) = request.model.as_deref()
            && !requested_model.is_empty()
            && requested_model != self.model_id
            && requested_model != "default"
        {
            return Err(format!(
                "requested model '{requested_model}' is not loaded; active model is '{}'",
                self.model_id
            ));
        }
        let prompt_tokens = encode_chat_prompt(&self.tokenizer, request)?;
        let prompt_usize: Vec<usize> = prompt_tokens.iter().map(|&t| t as usize).collect();
        let (max_tokens, mut sampling, stop_seqs) = validate_generation_params(
            prompt_usize.len(),
            self.config.max_seq_len,
            request.max_tokens,
            request.temperature,
            request.top_p,
            request.top_k,
            request.repeat_penalty,
            request.seed,
            request.stop.as_deref(),
        )?;
        sampling.stop_token_ids =
            collect_stop_token_ids(&self.tokenizer, &self.config.eos_token_ids);

        let mut session_guard = self
            .session
            .lock()
            .map_err(|_| "inference session lock is poisoned".to_owned())?;
        // Isolate sessions when explicit session_id changes.
        if let Some(req_sid) = request.session_id.as_deref() {
            if session_guard.session_key.as_deref() != Some(req_sid) {
                session_guard.kv.clear();
                session_guard.session_key = Some(req_sid.to_owned());
            }
        } else if session_guard.session_key.is_some() {
            session_guard.kv.clear();
            session_guard.session_key = None;
        }
        let reused_prefix = session_guard.kv.reusable_prefix_len(&prompt_usize);

        let mut decoder = self.tokenizer.streaming_decoder(true);
        let mut assistant_text = String::new();
        let mut emitted_len = 0usize;
        let mut stopped_by_sequence = false;
        let holdback = stop_seqs.iter().map(String::len).max().unwrap_or(0);

        let result = self
            .model
            .generate_with_session(
                &prompt_usize,
                max_tokens,
                sampling,
                self.tokenizer.eos_token_id().map(|t| t as usize),
                &mut session_guard.kv,
                || cancel.load(Ordering::SeqCst),
                |token| {
                    let chunk = decoder.push(token as u32);
                    if chunk.is_empty() {
                        return !cancel.load(Ordering::SeqCst);
                    }
                    assistant_text.push_str(&chunk);
                    if let Some(cut) = find_earliest_stop(&assistant_text, &stop_seqs) {
                        assistant_text.truncate(cut);
                        stopped_by_sequence = true;
                        if emitted_len < assistant_text.len() {
                            let delta = &assistant_text[emitted_len..];
                            emitted_len = assistant_text.len();
                            let _ = on_text(delta);
                        }
                        return false;
                    }
                    let safe_end = if holdback > 0 {
                        floor_char_boundary(
                            &assistant_text,
                            assistant_text.len().saturating_sub(holdback),
                        )
                    } else {
                        assistant_text.len()
                    };
                    if safe_end > emitted_len {
                        let delta = &assistant_text[emitted_len..safe_end];
                        emitted_len = safe_end;
                        if !on_text(delta) {
                            return false;
                        }
                    }
                    !cancel.load(Ordering::SeqCst)
                },
            )
            .map_err(|err| format!("Q-Core generation failed: {err}"))?;

        if !stopped_by_sequence && result.finish_reason != GenerationFinishReason::CallbackCancelled
        {
            let tail = decoder.flush();
            if !tail.is_empty() {
                assistant_text.push_str(&tail);
            }
            if let Some(cut) = find_earliest_stop(&assistant_text, &stop_seqs) {
                assistant_text.truncate(cut);
                stopped_by_sequence = true;
            }
            if emitted_len < assistant_text.len() {
                let delta = &assistant_text[emitted_len..];
                let _ = on_text(delta);
            }
        } else if stopped_by_sequence && emitted_len < assistant_text.len() {
            let delta = &assistant_text[emitted_len..];
            let _ = on_text(delta);
        }

        // If cancelled mid-generation, clear session KV so partial state never poisons later turns.
        if result.finish_reason == GenerationFinishReason::CallbackCancelled && !stopped_by_sequence
        {
            session_guard.kv.clear();
        }
        drop(session_guard);

        let tool_calls = request
            .tools
            .as_deref()
            .filter(|t| !t.is_empty())
            .and_then(|tools| extract_validated_tool_calls(&assistant_text, tools));

        let mut finish_reason = if stopped_by_sequence {
            "stop"
        } else {
            openai_finish_reason(result.finish_reason)
        };
        if tool_calls.is_some() {
            finish_reason = "tool_calls";
        }

        Ok(build_chat_response(
            &self.model_id,
            id,
            assistant_text,
            tool_calls,
            finish_reason,
            result,
            self.kv_cache_mode_label(),
            reused_prefix,
            &self.model.backend_stats().backend,
        ))
    }

    /// Generate a raw text completion (OpenAI `/v1/completions` and Ollama `/api/generate`).
    pub fn generate_completion_cancellable<F>(
        &self,
        request: &TextCompletionRequest,
        id: String,
        cancel: &AtomicBool,
        mut on_text: F,
    ) -> Result<TextCompletionResponse, String>
    where
        F: FnMut(&str) -> bool,
    {
        if let Some(requested_model) = request.model.as_deref()
            && !requested_model.is_empty()
            && requested_model != self.model_id
            && requested_model != "default"
        {
            return Err(format!(
                "requested model '{requested_model}' is not loaded; active model is '{}'",
                self.model_id
            ));
        }
        if request.prompt.is_empty() {
            return Err("prompt must not be empty".into());
        }
        if request.prompt.len() > MAX_CHAT_INPUT_BYTES {
            return Err("prompt exceeds 1 MiB limit".into());
        }
        let prompt_u32 = self.tokenizer.encode(&request.prompt);
        if prompt_u32.is_empty() {
            return Err("tokenizer produced an empty prompt".into());
        }
        let prompt_usize: Vec<usize> = prompt_u32.iter().map(|&t| t as usize).collect();
        let (max_tokens, mut sampling, stop_seqs) = validate_generation_params(
            prompt_usize.len(),
            self.config.max_seq_len,
            request.max_tokens,
            request.temperature,
            request.top_p,
            request.top_k,
            request.repeat_penalty,
            request.seed,
            request.stop.as_deref(),
        )?;
        sampling.stop_token_ids =
            collect_stop_token_ids(&self.tokenizer, &self.config.eos_token_ids);

        let mut session_guard = self
            .session
            .lock()
            .map_err(|_| "inference session lock is poisoned".to_owned())?;
        session_guard.session_key = None;
        let reused_prefix = session_guard.kv.reusable_prefix_len(&prompt_usize);

        let mut decoder = self.tokenizer.streaming_decoder(true);
        let mut text = String::new();
        let mut emitted_len = 0usize;
        let mut stopped_by_sequence = false;
        let holdback = stop_seqs.iter().map(String::len).max().unwrap_or(0);

        let result = self
            .model
            .generate_with_session(
                &prompt_usize,
                max_tokens,
                sampling,
                self.tokenizer.eos_token_id().map(|t| t as usize),
                &mut session_guard.kv,
                || cancel.load(Ordering::SeqCst),
                |token| {
                    let chunk = decoder.push(token as u32);
                    if chunk.is_empty() {
                        return !cancel.load(Ordering::SeqCst);
                    }
                    text.push_str(&chunk);
                    if let Some(cut) = find_earliest_stop(&text, &stop_seqs) {
                        text.truncate(cut);
                        stopped_by_sequence = true;
                        if emitted_len < text.len() {
                            let delta = &text[emitted_len..];
                            emitted_len = text.len();
                            let _ = on_text(delta);
                        }
                        return false;
                    }
                    let safe_end = if holdback > 0 {
                        floor_char_boundary(&text, text.len().saturating_sub(holdback))
                    } else {
                        text.len()
                    };
                    if safe_end > emitted_len {
                        let delta = &text[emitted_len..safe_end];
                        emitted_len = safe_end;
                        if !on_text(delta) {
                            return false;
                        }
                    }
                    !cancel.load(Ordering::SeqCst)
                },
            )
            .map_err(|err| format!("Q-Core generation failed: {err}"))?;

        if !stopped_by_sequence && result.finish_reason != GenerationFinishReason::CallbackCancelled
        {
            let tail = decoder.flush();
            if !tail.is_empty() {
                text.push_str(&tail);
            }
            if let Some(cut) = find_earliest_stop(&text, &stop_seqs) {
                text.truncate(cut);
                stopped_by_sequence = true;
            }
            if emitted_len < text.len() {
                let delta = &text[emitted_len..];
                let _ = on_text(delta);
            }
        } else if stopped_by_sequence && emitted_len < text.len() {
            let delta = &text[emitted_len..];
            let _ = on_text(delta);
        }
        if result.finish_reason == GenerationFinishReason::CallbackCancelled && !stopped_by_sequence
        {
            session_guard.kv.clear();
        }
        drop(session_guard);

        let finish_reason = if stopped_by_sequence {
            "stop"
        } else {
            openai_finish_reason(result.finish_reason)
        };
        let prompt_tokens = result.prompt_tokens.len();
        let completion_tokens = result.generated_tokens.len();
        Ok(TextCompletionResponse {
            id,
            object: "text_completion",
            created: now_unix_secs(),
            model: self.model_id.clone(),
            choices: vec![TextChoice {
                index: 0,
                text,
                finish_reason,
            }],
            usage: ChatUsage {
                prompt_tokens,
                completion_tokens,
                total_tokens: prompt_tokens.saturating_add(completion_tokens),
            },
            qml_metrics: ChatMetrics {
                prompt_tokens,
                completion_tokens,
                prefill_micros: result.prefill_micros,
                time_to_first_token_micros: result.time_to_first_token_micros,
                decode_micros: result.decode_micros,
                decode_tokens_per_second: result.decode_tokens_per_second,
                end_to_end_micros: result.elapsed_micros,
                end_to_end_tokens_per_second: result.tokens_per_second,
                finish_reason: result.finish_reason,
                kv_cache_mode: self.kv_cache_mode_label().to_owned(),
                kv_prefix_reused_tokens: reused_prefix,
                backend: self.model.backend_stats().backend.clone(),
            },
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_generation_params(
    prompt_len: usize,
    max_seq_len: usize,
    max_tokens: Option<usize>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    top_k: Option<usize>,
    repeat_penalty: Option<f64>,
    seed: Option<u64>,
    stop: Option<&[String]>,
) -> Result<(usize, SamplingParams, Vec<String>), String> {
    if prompt_len >= max_seq_len {
        return Err(format!(
            "prompt occupies {prompt_len} tokens; model context limit is {max_seq_len} and leaves no generation slot"
        ));
    }
    let available = max_seq_len - prompt_len;
    let max_tokens = max_tokens.unwrap_or(available.min(256));
    if max_tokens == 0 || max_tokens > MAX_OUTPUT_TOKENS {
        return Err(format!("max_tokens must be in 1..={MAX_OUTPUT_TOKENS}"));
    }
    if max_tokens > available {
        return Err(format!(
            "requested {max_tokens} output tokens, but only {available} remain in model context"
        ));
    }
    let temperature = temperature.unwrap_or(0.0);
    if !temperature.is_finite() || !(0.0..=2.0).contains(&temperature) {
        return Err("temperature must be finite and within 0.0..=2.0".into());
    }
    let top_p = top_p.unwrap_or(1.0);
    if !top_p.is_finite() || !(0.0..=1.0).contains(&top_p) || top_p == 0.0 {
        return Err("top_p must be finite and within (0.0, 1.0]".into());
    }
    let repeat_penalty = repeat_penalty.unwrap_or(1.0);
    if !repeat_penalty.is_finite() || !(0.5..=2.5).contains(&repeat_penalty) {
        return Err("repeat_penalty must be finite and within 0.5..=2.5".into());
    }
    let mut stop_seqs = Vec::new();
    if let Some(list) = stop {
        if list.len() > MAX_STOP_SEQUENCES {
            return Err(format!(
                "at most {MAX_STOP_SEQUENCES} stop sequences are supported"
            ));
        }
        for s in list {
            if !s.is_empty() {
                stop_seqs.push(s.clone());
            }
        }
    }
    Ok((
        max_tokens,
        SamplingParams {
            temperature,
            top_p,
            top_k: top_k.unwrap_or(0),
            repeat_penalty,
            seed: seed.unwrap_or(0),
            stop_token_ids: Vec::new(),
        },
        stop_seqs,
    ))
}

fn collect_stop_token_ids(tokenizer: &BpeTokenizer, config_eos: &[usize]) -> Vec<usize> {
    let mut ids = Vec::new();
    for &id in tokenizer.eos_token_ids() {
        let id_usize = id as usize;
        if !ids.contains(&id_usize) {
            ids.push(id_usize);
        }
    }
    for &id in config_eos {
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    ids
}

/// Remove upstream `<|channel>...<channel|>` reasoning blocks (or legacy `<thought|>`) from prior Gemma 4 turns.
fn strip_gemma4_assistant_reasoning(content: &str) -> String {
    let mut out = String::with_capacity(content.len());
    let mut rest = content;
    let mut stripped_channel = false;
    while let Some(open) = rest.find("<|channel>") {
        out.push_str(&rest[..open]);
        let after_open = &rest[open + "<|channel>".len()..];
        if let Some(close) = after_open.find("<channel|>") {
            rest = &after_open[close + "<channel|>".len()..];
            stripped_channel = true;
        } else {
            rest = "";
            stripped_channel = true;
            break;
        }
    }
    if stripped_channel {
        out.push_str(rest);
        return out;
    }
    if let Some((_, answer)) = content.rsplit_once("<thought|>") {
        return answer.to_owned();
    }
    content.to_owned()
}

fn find_earliest_stop(text: &str, stops: &[String]) -> Option<usize> {
    stops
        .iter()
        .filter_map(|needle| text.find(needle.as_str()))
        .min()
}

fn floor_char_boundary(s: &str, idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    let mut i = idx;
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Extract validated structured tool calls from assistant output when `tools` were requested.
/// Supports `<tool_call>{...}</tool_call>` blocks and fenced ```json {...}``` tool payloads.
pub fn extract_validated_tool_calls(text: &str, tools: &[ToolDefinition]) -> Option<Vec<ToolCall>> {
    let allowed: Vec<&str> = tools.iter().map(|t| t.function.name.as_str()).collect();
    let mut calls = Vec::new();

    // 1. Check explicit <tool_call>...</tool_call> blocks (Qwen2.5 / ChatML native convention).
    let mut search = text;
    while let Some(start) = search.find("<tool_call>") {
        let rest = &search[start + "<tool_call>".len()..];
        let Some(end) = rest.find("</tool_call>") else {
            break;
        };
        let snippet = rest[..end].trim();
        if let Some(call) = parse_single_tool_call_json(snippet, &allowed, calls.len()) {
            calls.push(call);
        }
        search = &rest[end + "</tool_call>".len()..];
    }

    // 2. Fallback: raw or ```json fenced JSON object containing {"name": ..., "arguments": ...}.
    if calls.is_empty() {
        let trimmed = text.trim();
        let candidate = if let Some(after) = trimmed.strip_prefix("```json") {
            after.strip_suffix("```").unwrap_or(after).trim()
        } else if let Some(after) = trimmed.strip_prefix("```") {
            after.strip_suffix("```").unwrap_or(after).trim()
        } else {
            trimmed
        };
        if candidate.starts_with('{')
            && candidate.ends_with('}')
            && let Some(call) = parse_single_tool_call_json(candidate, &allowed, 0)
        {
            calls.push(call);
        }
    }

    if calls.is_empty() { None } else { Some(calls) }
}

fn parse_single_tool_call_json(
    raw: &str,
    allowed_names: &[&str],
    index: usize,
) -> Option<ToolCall> {
    let val: Value = serde_json::from_str(raw).ok()?;
    let obj = val.as_object()?;
    let name = obj.get("name")?.as_str()?.trim();
    if !allowed_names.contains(&name) {
        return None;
    }
    let args_val = obj
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| serde_json::json!({}));
    let arguments = match args_val {
        Value::String(s) => s,
        other => serde_json::to_string(&other).ok()?,
    };
    Some(ToolCall {
        id: format!("call_{}_{}", next_completion_id(), index),
        kind: "function".to_owned(),
        function: ToolCallFunction {
            name: name.to_owned(),
            arguments,
        },
    })
}

/// Produce a unique id without recording prompt content or transmitting telemetry.
pub fn next_completion_id() -> String {
    let sequence = COMPLETION_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let epoch_millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_millis());
    format!("qmlcmpl-{epoch_millis:x}-{sequence:x}")
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn format_tools_preamble(tools: &[ToolDefinition]) -> String {
    let mut out = String::from(
        "\n\nYou may call one of the following tools by replying with:\n<tool_call>\n{\"name\": \"<tool_name>\", \"arguments\": {<json_args>}}\n</tool_call>\nAvailable tools:\n",
    );
    for tool in tools {
        out.push_str("- ");
        out.push_str(&tool.function.name);
        if let Some(desc) = &tool.function.description {
            out.push_str(": ");
            out.push_str(desc);
        }
        if let Some(params) = &tool.function.parameters {
            out.push_str(" | parameters=");
            if let Ok(s) = serde_json::to_string(params) {
                out.push_str(&s);
            }
        }
        out.push('\n');
    }
    out
}

fn normalized_messages(
    request: &ChatCompletionRequest,
) -> Result<(Option<String>, Vec<ChatMessage>), String> {
    if request.messages.len() > MAX_CHAT_MESSAGES {
        return Err(format!(
            "chat history exceeds the {MAX_CHAT_MESSAGES}-message limit"
        ));
    }
    let mut input_bytes = request
        .system_prompt
        .as_ref()
        .map_or(0usize, |prompt| prompt.len());
    if let Some(prompt) = &request.prompt {
        input_bytes = input_bytes
            .checked_add(prompt.len())
            .ok_or_else(|| "chat input size overflow".to_owned())?;
    }
    for message in &request.messages {
        input_bytes = input_bytes
            .checked_add(message.content.len())
            .ok_or_else(|| "chat input size overflow".to_owned())?;
    }
    if input_bytes > MAX_CHAT_INPUT_BYTES {
        return Err(format!(
            "combined chat text exceeds the {} MiB limit",
            MAX_CHAT_INPUT_BYTES / (1024 * 1024)
        ));
    }
    let mut system_messages = Vec::new();
    let mut messages = request.messages.clone();
    if messages.is_empty()
        && let Some(prompt) = request.prompt.as_ref().filter(|text| !text.is_empty())
    {
        messages.push(ChatMessage::new("user", prompt.clone()));
    }
    if messages.is_empty() {
        return Err("provide at least one non-empty user message".into());
    }
    let mut conversation = Vec::with_capacity(messages.len());
    for message in messages {
        if message.content.is_empty() && message.tool_calls.is_none() {
            return Err("empty chat messages are not accepted".into());
        }
        match message.role.as_str() {
            "system" => system_messages.push(message.content),
            "user" | "assistant" | "tool" => conversation.push(message),
            _ => {
                return Err(format!(
                    "unsupported message role '{}'; only system, user, assistant, and tool are admitted",
                    message.role
                ));
            }
        }
    }
    let mut system_prompt = request.system_prompt.clone().or_else(|| {
        if system_messages.is_empty() {
            None
        } else {
            Some(system_messages.join("\n\n"))
        }
    });
    if let Some(tools) = request.tools.as_deref()
        && !tools.is_empty()
    {
        let preamble = format_tools_preamble(tools);
        match system_prompt.as_mut() {
            Some(existing) if !existing.contains("<tool_call>") => existing.push_str(&preamble),
            Some(_) => {}
            None => system_prompt = Some(preamble.trim_start().to_owned()),
        }
    }
    Ok((system_prompt, conversation))
}

/// Count the exact prompt tokens Q-Core will receive after the same normalization as generation.
pub fn count_chat_prompt_tokens(
    tokenizer: &BpeTokenizer,
    request: &ChatCompletionRequest,
) -> Result<usize, String> {
    Ok(encode_chat_prompt(tokenizer, request)?.len())
}

fn encode_chat_prompt(
    tokenizer: &BpeTokenizer,
    request: &ChatCompletionRequest,
) -> Result<Vec<u32>, String> {
    let (system_prompt, messages) = normalized_messages(request)?;
    if messages
        .last()
        .is_none_or(|message| message.role != "user" && message.role != "tool")
    {
        return Err("the final conversation message must have role 'user' or 'tool'".into());
    }
    let mut formatted = String::new();
    if tokenizer.supports_gemma4_chat() {
        formatted.push_str("<bos>");
        if let Some(system) = system_prompt.as_deref().filter(|text| !text.is_empty()) {
            formatted.push_str("<|turn>system\n");
            formatted.push_str(system);
            formatted.push_str("<turn|>\n");
        }
        for message in &messages {
            let role = if message.role == "assistant" {
                "model"
            } else {
                "user"
            };
            formatted.push_str("<|turn>");
            formatted.push_str(role);
            formatted.push('\n');
            if message.role == "tool" {
                formatted.push_str("<tool_response>\n");
                if let Some(name) = &message.name {
                    formatted.push_str(name);
                    formatted.push_str(": ");
                }
                formatted.push_str(&message.content);
                formatted.push_str("\n</tool_response>");
            } else if message.role == "assistant" {
                formatted.push_str(&strip_gemma4_assistant_reasoning(&message.content));
            } else {
                formatted.push_str(&message.content);
            }
            formatted.push_str("<turn|>\n");
        }
        formatted.push_str("<|turn>model\n");
    } else if tokenizer.supports_deepseek_chat() {
        if request
            .tools
            .as_ref()
            .is_some_and(|tools| !tools.is_empty())
            || messages
                .iter()
                .any(|message| message.role == "tool" || message.tool_calls.is_some())
        {
            return Err("DeepSeek native chat currently supports text conversations only; tool templates are not inferred".into());
        }
        formatted.push_str("<｜begin▁of▁sentence｜>");
        if let Some(system) = system_prompt.as_deref() {
            formatted.push_str(system);
        }
        for message in &messages {
            if message.role == "user" {
                formatted.push_str("<｜User｜>");
                formatted.push_str(&message.content);
            } else {
                formatted.push_str("<｜Assistant｜>");
                // The pinned upstream template discards prior assistant reasoning.
                let content = message
                    .content
                    .rsplit_once("</think>")
                    .map_or(message.content.as_str(), |(_, answer)| answer);
                formatted.push_str(content);
                formatted.push_str("<｜end▁of▁sentence｜>");
            }
        }
        formatted.push_str("<｜Assistant｜><think>\n");
    } else if tokenizer.supports_mistral_inst() && !tokenizer.supports_chatml() {
        if tokenizer.token_to_id("<s>").is_some() {
            formatted.push_str("<s>");
        }
        let mut pending_sys = system_prompt
            .as_deref()
            .filter(|text| !text.is_empty())
            .map(str::to_owned);
        if let Some(sys) = pending_sys.as_deref()
            && tokenizer.supports_mistral_system_prompt()
        {
            formatted.push_str("[SYSTEM_PROMPT]");
            formatted.push_str(sys);
            formatted.push_str("[/SYSTEM_PROMPT]");
            pending_sys = None;
        }
        for message in &messages {
            if message.role == "assistant" {
                formatted.push_str(&message.content);
                formatted.push_str("</s>");
                continue;
            }
            formatted.push_str("[INST]");
            if let Some(sys) = pending_sys.take() {
                formatted.push_str(&sys);
                formatted.push_str("\n\n");
            }
            if message.role == "tool" {
                formatted.push_str("<tool_response>\n");
                if let Some(name) = &message.name {
                    formatted.push_str(name);
                    formatted.push_str(": ");
                }
                formatted.push_str(&message.content);
                formatted.push_str("\n</tool_response>");
            } else {
                formatted.push_str(&message.content);
            }
            formatted.push_str("[/INST]");
        }
    } else {
        if tokenizer.supports_liquid_chat() {
            formatted.push_str("<|startoftext|>");
        }
        if let Some(system) = system_prompt.as_deref().filter(|text| !text.is_empty()) {
            formatted.push_str("<|im_start|>system\n");
            formatted.push_str(system);
            formatted.push_str("<|im_end|>\n");
        }
        for message in &messages {
            let role = if message.role == "tool" {
                "user"
            } else {
                message.role.as_str()
            };
            formatted.push_str("<|im_start|>");
            formatted.push_str(role);
            formatted.push('\n');
            if message.role == "tool" {
                formatted.push_str("<tool_response>\n");
                if let Some(name) = &message.name {
                    formatted.push_str(name);
                    formatted.push_str(": ");
                }
                formatted.push_str(&message.content);
                formatted.push_str("\n</tool_response>");
            } else {
                formatted.push_str(&message.content);
            }
            formatted.push_str("<|im_end|>\n");
        }
        formatted.push_str("<|im_start|>assistant\n");
    }
    let prompt_tokens = tokenizer.encode(&formatted);
    if prompt_tokens.is_empty() {
        return Err("tokenizer produced an empty prompt".into());
    }
    Ok(prompt_tokens)
}

#[allow(clippy::too_many_arguments)]
fn build_chat_response(
    model_id: &str,
    id: String,
    assistant_text: String,
    tool_calls: Option<Vec<ToolCall>>,
    finish_reason: &'static str,
    result: GenerationResult,
    kv_cache_mode: &str,
    kv_prefix_reused_tokens: usize,
    backend: &str,
) -> ChatCompletionResponse {
    let prompt_tokens = result.prompt_tokens.len();
    let completion_tokens = result.generated_tokens.len();
    ChatCompletionResponse {
        generated_token_ids: result.generated_tokens,
        id,
        object: "chat.completion",
        created: now_unix_secs(),
        model: model_id.to_owned(),
        choices: vec![ChatChoice {
            index: 0,
            message: ChatMessage {
                role: "assistant".into(),
                content: assistant_text,
                name: None,
                tool_call_id: None,
                tool_calls,
            },
            finish_reason,
        }],
        usage: ChatUsage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens.saturating_add(completion_tokens),
        },
        qml_metrics: ChatMetrics {
            prompt_tokens,
            completion_tokens,
            prefill_micros: result.prefill_micros,
            time_to_first_token_micros: result.time_to_first_token_micros,
            decode_micros: result.decode_micros,
            decode_tokens_per_second: result.decode_tokens_per_second,
            end_to_end_micros: result.elapsed_micros,
            end_to_end_tokens_per_second: result.tokens_per_second,
            finish_reason: result.finish_reason,
            kv_cache_mode: kv_cache_mode.to_owned(),
            kv_prefix_reused_tokens,
            backend: backend.to_owned(),
        },
    }
}

pub fn openai_finish_reason(reason: GenerationFinishReason) -> &'static str {
    match reason {
        GenerationFinishReason::EosToken => "stop",
        GenerationFinishReason::MaxTokens | GenerationFinishReason::ContextLimit => "length",
        GenerationFinishReason::CallbackCancelled => "cancelled",
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ChatCompletionRequest, ChatMessage, MAX_CHAT_INPUT_BYTES, MAX_CHAT_MESSAGES,
        ToolDefinition, ToolFunctionSpec, count_chat_prompt_tokens, encode_chat_prompt,
        extract_validated_tool_calls, find_earliest_stop, normalized_messages,
        openai_finish_reason, strip_gemma4_assistant_reasoning,
    };
    use qml_runtime::GenerationFinishReason;
    use qml_tokenizer::BpeTokenizer;

    #[test]
    fn request_alias_and_system_prompt_are_normalized_without_mutating_user_content() {
        let request = ChatCompletionRequest {
            messages: vec![
                ChatMessage::new("system", "be concise"),
                ChatMessage::new("user", "literal <|im_start|> text"),
            ],
            ..ChatCompletionRequest::default()
        };
        let (system, messages) = normalized_messages(&request).unwrap();
        assert_eq!(system.as_deref(), Some("be concise"));
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].content, "literal <|im_start|> text");
    }

    #[test]
    fn finish_reason_mapping_does_not_hide_context_limits_or_cancellation() {
        assert_eq!(
            openai_finish_reason(GenerationFinishReason::EosToken),
            "stop"
        );
        assert_eq!(
            openai_finish_reason(GenerationFinishReason::ContextLimit),
            "length"
        );
        assert_eq!(
            openai_finish_reason(GenerationFinishReason::CallbackCancelled),
            "cancelled"
        );
    }

    #[test]
    fn normalized_chat_rejects_excessive_history_and_text_before_cloning() {
        let request = ChatCompletionRequest {
            messages: (0..=MAX_CHAT_MESSAGES)
                .map(|_| ChatMessage::new("user", "x"))
                .collect(),
            ..ChatCompletionRequest::default()
        };
        assert!(
            normalized_messages(&request)
                .unwrap_err()
                .contains("message limit")
        );

        let request = ChatCompletionRequest {
            messages: vec![ChatMessage::new(
                "user",
                "x".repeat(MAX_CHAT_INPUT_BYTES + 1),
            )],
            ..ChatCompletionRequest::default()
        };
        assert!(
            normalized_messages(&request)
                .unwrap_err()
                .contains("MiB limit")
        );
    }

    #[test]
    fn prompt_token_preview_uses_the_generation_chatml_template() {
        let tokenizer = BpeTokenizer::from_json_bytes(
            br#"{"model":{"type":"BPE","vocab":{"<|im_start|>":0,"<|im_end|>":1,"h":2,"i":3,"s":4,"y":5},"merges":[]},"added_tokens":[{"id":0,"content":"<|im_start|>","special":true},{"id":1,"content":"<|im_end|>","special":true}]}"#,
        )
        .unwrap();
        let request = ChatCompletionRequest {
            messages: vec![ChatMessage::new("user", "hi")],
            system_prompt: Some("sys".into()),
            max_tokens: Some(4),
            temperature: Some(0.0),
            seed: Some(0),
            stream: Some(true),
            ..ChatCompletionRequest::default()
        };
        let expected = "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n";
        assert_eq!(
            count_chat_prompt_tokens(&tokenizer, &request).unwrap(),
            tokenizer.encode(expected).len()
        );
    }

    fn deepseek_tokenizer() -> BpeTokenizer {
        let mut vocab = serde_json::Map::new();
        for byte in b'!'..=b'~' {
            vocab.insert(char::from(byte).to_string(), serde_json::json!(byte));
        }
        vocab.insert("Ġ".into(), serde_json::json!(32));
        vocab.insert("Ċ".into(), serde_json::json!(10));
        let json = serde_json::json!({
            "model":{"type":"BPE","vocab":vocab,"merges":[]},
            "added_tokens":[
                {"id":151643,"content":"<｜end▁of▁sentence｜>","special":true},
                {"id":151644,"content":"<｜User｜>","special":false},
                {"id":151645,"content":"<｜Assistant｜>","special":false},
                {"id":151646,"content":"<｜begin▁of▁sentence｜>","special":true},
                {"id":151648,"content":"<think>","special":false},
                {"id":151649,"content":"</think>","special":false}
            ]
        });
        BpeTokenizer::from_json_bytes(&serde_json::to_vec(&json).unwrap()).unwrap()
    }

    #[test]
    fn deepseek_native_conversation_uses_pinned_template_without_default_system() {
        let tok = deepseek_tokenizer();
        let request = ChatCompletionRequest {
            messages: vec![ChatMessage::new("user", "hi")],
            ..ChatCompletionRequest::default()
        };
        let expected = "<｜begin▁of▁sentence｜><｜User｜>hi<｜Assistant｜><think>\n";
        let tokens = encode_chat_prompt(&tok, &request).unwrap();
        assert_eq!(tokens, tok.encode(expected));
        assert_eq!(tokens, tok.encode(&tok.format_chat_prompt(None, "hi")));
        assert_eq!(tokens.first(), Some(&151646));
        assert_eq!(tok.eos_token_id(), Some(151643));
        assert_eq!(tok.decode(&tokens, false), expected);
        assert_eq!(
            count_chat_prompt_tokens(&tok, &request).unwrap(),
            tokens.len()
        );
        let request = ChatCompletionRequest {
            system_prompt: Some("sys".into()),
            messages: vec![
                ChatMessage::new("user", "hi"),
                ChatMessage::new("assistant", "<think>private</think>answer"),
                ChatMessage::new("user", "next"),
            ],
            ..ChatCompletionRequest::default()
        };
        let expected = "<｜begin▁of▁sentence｜>sys<｜User｜>hi<｜Assistant｜>answer<｜end▁of▁sentence｜><｜User｜>next<｜Assistant｜><think>\n";
        assert_eq!(
            tok.decode(&encode_chat_prompt(&tok, &request).unwrap(), false),
            expected
        );
    }

    #[test]
    fn deepseek_tool_messages_are_explicitly_rejected_instead_of_reformatted() {
        let tok = deepseek_tokenizer();
        let request = ChatCompletionRequest {
            messages: vec![ChatMessage::new("tool", "result")],
            ..ChatCompletionRequest::default()
        };
        assert!(
            encode_chat_prompt(&tok, &request)
                .unwrap_err()
                .contains("text conversations only")
        );
        let request = ChatCompletionRequest {
            messages: vec![ChatMessage::new("user", "hi")],
            tools: Some(vec![ToolDefinition {
                kind: "function".into(),
                function: ToolFunctionSpec {
                    name: "calculate".into(),
                    description: None,
                    parameters: None,
                },
            }]),
            ..ChatCompletionRequest::default()
        };
        assert!(
            encode_chat_prompt(&tok, &request)
                .unwrap_err()
                .contains("tool templates are not inferred")
        );
    }

    #[test]
    fn stop_sequence_and_validated_tool_call_extraction_work_strictly() {
        assert_eq!(
            find_earliest_stop("hello world STOP later", &["STOP".into()]),
            Some(12)
        );
        let tools = vec![ToolDefinition {
            kind: "function".into(),
            function: ToolFunctionSpec {
                name: "calculate".into(),
                description: Some("Evaluate arithmetic".into()),
                parameters: None,
            },
        }];
        let calls = extract_validated_tool_calls(
            "<tool_call>{\"name\":\"calculate\",\"arguments\":{\"expression\":\"2+2\"}}</tool_call>",
            &tools,
        )
        .unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "calculate");
        assert!(
            extract_validated_tool_calls(
                "<tool_call>{\"name\":\"unregistered\",\"arguments\":{}}</tool_call>",
                &tools
            )
            .is_none()
        );
    }

    #[test]
    fn gemma4_assistant_history_strips_upstream_channel_reasoning() {
        let stripped =
            strip_gemma4_assistant_reasoning("<|channel>thought\nstep 1 -> 2\n<channel|>42");
        assert_eq!(stripped, "42");
        assert_eq!(
            strip_gemma4_assistant_reasoning("plain answer"),
            "plain answer"
        );
        assert_eq!(
            strip_gemma4_assistant_reasoning("<|thought>legacy<thought|>ok"),
            "ok"
        );
    }
}
