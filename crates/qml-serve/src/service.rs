use qml_format::{QmfBudget, QmfFileReader};
use qml_runtime::{
    GenerationFinishReason, GenerationResult, QCoreBackend, QCoreModel, TransformerConfig,
};
use qml_tokenizer::BpeTokenizer;
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_CONFIG_BYTES: u64 = 4 * 1024 * 1024;
const MAX_OUTPUT_TOKENS: usize = 4096;
const MAX_CHAT_MESSAGES: usize = 128;
const MAX_CHAT_INPUT_BYTES: usize = 1024 * 1024;
static COMPLETION_SEQUENCE: AtomicU64 = AtomicU64::new(1);

/// One role/content entry for the supported ChatML conversation format.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// Bounded request shape shared by the loopback HTTP API and desktop workspace.
#[derive(Debug, Clone, Deserialize, Serialize)]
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
    pub seed: Option<u64>,
    #[serde(default)]
    pub stream: Option<bool>,
}

/// Measured Q-Core timing and stop metadata, without synthesized performance claims.
#[derive(Debug, Clone, Serialize)]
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
}

/// OpenAI-compatible non-streaming response plus namespaced native timing measurements.
#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: &'static str,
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

#[derive(Debug, Clone, Serialize)]
pub struct ChatUsage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

/// Reusable local inference engine over one loaded QMF representation.
pub struct CoreInferenceService {
    model_id: String,
    model: QCoreModel,
    tokenizer: BpeTokenizer,
    config: TransformerConfig,
}

impl CoreInferenceService {
    /// Load a local model bundle using Q-Core's bounded config, tokenizer and QMF readers.
    pub fn load(
        model_id: impl Into<String>,
        qmf_path: impl AsRef<Path>,
        config_path: impl AsRef<Path>,
        tokenizer_path: impl AsRef<Path>,
        backend: QCoreBackend,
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
        let config = TransformerConfig::from_hf_config_bytes(&config_bytes)
            .map_err(|err| format!("Q-Core rejected runtime config: {err}"))?;
        let tokenizer = BpeTokenizer::from_file(tokenizer_path)
            .map_err(|err| format!("cannot load supported tokenizer: {err}"))?;
        if !tokenizer.supports_chatml() {
            return Err(
                "this Q-Synapse release requires a tokenizer with explicit ChatML special tokens; no alternate template is inferred".into(),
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
        let model = QCoreModel::from_qmf_reader_with_backend(&mut reader, config.clone(), backend)
            .map_err(|err| format!("Q-Core model load failed: {err}"))?;
        Ok(Self {
            model_id: model_id.into(),
            model,
            tokenizer,
            config,
        })
    }

    /// Construct around already-loaded Q-Core pieces, primarily for embedding and fixtures.
    pub fn from_loaded(
        model_id: impl Into<String>,
        model: QCoreModel,
        tokenizer: BpeTokenizer,
    ) -> Result<Self, String> {
        if !tokenizer.supports_chatml() {
            return Err("Q-Synapse currently requires explicit ChatML tokenizer tokens".into());
        }
        let config = model.config().clone();
        Ok(Self {
            model_id: model_id.into(),
            model,
            tokenizer,
            config,
        })
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub fn context_limit(&self) -> usize {
        self.config.max_seq_len
    }

    /// Count the exact ChatML prompt tokens using the loaded tokenizer and request normalization.
    pub fn prompt_token_count(&self, request: &ChatCompletionRequest) -> Result<usize, String> {
        count_chat_prompt_tokens(&self.tokenizer, request)
    }

    /// Clone only the bounded tokenizer for desktop previews after model residency is released.
    pub fn tokenizer_snapshot(&self) -> BpeTokenizer {
        self.tokenizer.clone()
    }

    pub fn backend(&self) -> &qml_runtime::QCoreBackendStats {
        self.model.backend_stats()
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
        self.generate_chat_with_id(request, next_completion_id(), on_text)
    }

    /// Generate one conversation turn with a caller-selected response id for SSE consistency.
    pub fn generate_chat_with_id<F>(
        &self,
        request: &ChatCompletionRequest,
        id: String,
        mut on_text: F,
    ) -> Result<ChatCompletionResponse, String>
    where
        F: FnMut(&str) -> bool,
    {
        if let Some(requested_model) = request.model.as_deref()
            && requested_model != self.model_id
            && requested_model != "default"
        {
            return Err(format!(
                "requested model '{requested_model}' is not loaded; active model is '{}'",
                self.model_id
            ));
        }
        let prompt_tokens = encode_chat_prompt(&self.tokenizer, request)?;
        if prompt_tokens.len() >= self.config.max_seq_len {
            return Err(format!(
                "prompt occupies {} tokens; model context limit is {} and leaves no generation slot",
                prompt_tokens.len(),
                self.config.max_seq_len
            ));
        }
        let available = self.config.max_seq_len - prompt_tokens.len();
        let max_tokens = request.max_tokens.unwrap_or(available.min(256));
        if max_tokens == 0 || max_tokens > MAX_OUTPUT_TOKENS {
            return Err(format!("max_tokens must be in 1..={MAX_OUTPUT_TOKENS}"));
        }
        if max_tokens > available {
            return Err(format!(
                "requested {max_tokens} output tokens, but only {available} remain in model context"
            ));
        }
        let temperature = request.temperature.unwrap_or(0.0);
        if !temperature.is_finite() || !(0.0..=2.0).contains(&temperature) {
            return Err("temperature must be finite and within 0.0..=2.0".into());
        }
        let seed = request.seed.unwrap_or(0);
        let mut decoder = self.tokenizer.streaming_decoder(true);
        let mut assistant_text = String::new();
        let result = self
            .model
            .generate_with_callback(
                &prompt_tokens
                    .iter()
                    .map(|&token| token as usize)
                    .collect::<Vec<_>>(),
                max_tokens,
                temperature,
                self.tokenizer.eos_token_id().map(|token| token as usize),
                seed,
                |token| {
                    let chunk = decoder.push(token as u32);
                    if chunk.is_empty() {
                        return true;
                    }
                    assistant_text.push_str(&chunk);
                    on_text(&chunk)
                },
            )
            .map_err(|err| format!("Q-Core generation failed: {err}"))?;
        if result.finish_reason != GenerationFinishReason::CallbackCancelled {
            let tail = decoder.flush();
            if !tail.is_empty() {
                assistant_text.push_str(&tail);
                let _ = on_text(&tail);
            }
        }
        Ok(build_response(&self.model_id, id, assistant_text, result))
    }
}

/// Produce a unique id without recording prompt content or transmitting telemetry.
pub fn next_completion_id() -> String {
    let sequence = COMPLETION_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let epoch_millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_millis());
    format!("qmlcmpl-{epoch_millis:x}-{sequence:x}")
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
        messages.push(ChatMessage {
            role: "user".into(),
            content: prompt.clone(),
        });
    }
    if messages.is_empty() {
        return Err("provide at least one non-empty user message".into());
    }
    let mut conversation = Vec::with_capacity(messages.len());
    for message in messages {
        if message.content.is_empty() {
            return Err("empty chat messages are not accepted".into());
        }
        match message.role.as_str() {
            "system" => system_messages.push(message.content),
            "user" | "assistant" => conversation.push(message),
            _ => {
                return Err(format!(
                    "unsupported message role '{}'; only system, user, and assistant are admitted",
                    message.role
                ));
            }
        }
    }
    let system_prompt = request.system_prompt.clone().or_else(|| {
        if system_messages.is_empty() {
            None
        } else {
            Some(system_messages.join("\n\n"))
        }
    });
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
    if messages.last().is_none_or(|message| message.role != "user") {
        return Err("the final conversation message must have role 'user'".into());
    }
    let mut formatted = String::new();
    if let Some(system) = system_prompt.as_deref().filter(|text| !text.is_empty()) {
        formatted.push_str("<|im_start|>system\n");
        formatted.push_str(system);
        formatted.push_str("<|im_end|>\n");
    }
    for message in &messages {
        formatted.push_str("<|im_start|>");
        formatted.push_str(&message.role);
        formatted.push('\n');
        formatted.push_str(&message.content);
        formatted.push_str("<|im_end|>\n");
    }
    formatted.push_str("<|im_start|>assistant\n");
    let prompt_tokens = tokenizer.encode(&formatted);
    if prompt_tokens.is_empty() {
        return Err("tokenizer produced an empty prompt".into());
    }
    Ok(prompt_tokens)
}

fn build_response(
    model_id: &str,
    id: String,
    assistant_text: String,
    result: GenerationResult,
) -> ChatCompletionResponse {
    let prompt_tokens = result.prompt_tokens.len();
    let completion_tokens = result.generated_tokens.len();
    ChatCompletionResponse {
        id,
        object: "chat.completion",
        model: model_id.to_owned(),
        choices: vec![ChatChoice {
            index: 0,
            message: ChatMessage {
                role: "assistant".into(),
                content: assistant_text,
            },
            finish_reason: openai_finish_reason(result.finish_reason),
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
        count_chat_prompt_tokens, normalized_messages, openai_finish_reason,
    };
    use qml_runtime::GenerationFinishReason;
    use qml_tokenizer::BpeTokenizer;

    #[test]
    fn request_alias_and_system_prompt_are_normalized_without_mutating_user_content() {
        let request = ChatCompletionRequest {
            model: None,
            messages: vec![
                ChatMessage {
                    role: "system".into(),
                    content: "be concise".into(),
                },
                ChatMessage {
                    role: "user".into(),
                    content: "literal <|im_start|> text".into(),
                },
            ],
            prompt: None,
            system_prompt: None,
            max_tokens: None,
            temperature: None,
            seed: None,
            stream: None,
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
            model: None,
            messages: (0..=MAX_CHAT_MESSAGES)
                .map(|_| ChatMessage {
                    role: "user".into(),
                    content: "x".into(),
                })
                .collect(),
            prompt: None,
            system_prompt: None,
            max_tokens: None,
            temperature: None,
            seed: None,
            stream: None,
        };
        assert!(
            normalized_messages(&request)
                .unwrap_err()
                .contains("message limit")
        );

        let request = ChatCompletionRequest {
            messages: vec![ChatMessage {
                role: "user".into(),
                content: "x".repeat(MAX_CHAT_INPUT_BYTES + 1),
            }],
            ..request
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
            model: None,
            messages: vec![ChatMessage {
                role: "user".into(),
                content: "hi".into(),
            }],
            prompt: None,
            system_prompt: Some("sys".into()),
            max_tokens: Some(4),
            temperature: Some(0.0),
            seed: Some(0),
            stream: Some(true),
        };
        let expected = "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n";
        assert_eq!(
            count_chat_prompt_tokens(&tokenizer, &request).unwrap(),
            tokenizer.encode(expected).len()
        );
    }
}
