//! Pure safe Rust Hugging Face `tokenizer.json` Byte-Level BPE tokenizer.
//!
//! Supports GPT-2 / SmolLM / SmolLM2 / Llama-3 / Qwen2-style `tokenizer.json`
//! files without any Python or C++ runtime dependencies.

use serde::Deserialize;
use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::Path;

/// Maximum permitted `tokenizer.json` file size (64 MiB) to bound memory use.
pub const MAX_TOKENIZER_FILE_BYTES: u64 = 64 * 1024 * 1024;

/// Errors returned while loading or using a tokenizer.
#[derive(Debug)]
pub enum TokenizerError {
    Io(std::io::Error),
    FileTooLarge { size: u64, max: u64 },
    Json(serde_json::Error),
    UnsupportedModelType(String),
    InvalidMergeEntry(String),
    MissingVocab,
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "tokenizer I/O error: {err}"),
            Self::FileTooLarge { size, max } => {
                write!(f, "tokenizer.json size {size} exceeds limit {max} bytes")
            }
            Self::Json(err) => write!(f, "tokenizer.json parse error: {err}"),
            Self::UnsupportedModelType(kind) => {
                write!(
                    f,
                    "unsupported tokenizer model type '{kind}' (expected BPE)"
                )
            }
            Self::InvalidMergeEntry(entry) => {
                write!(f, "invalid BPE merge entry: '{entry}'")
            }
            Self::MissingVocab => write!(f, "tokenizer.json contains an empty vocabulary"),
        }
    }
}

impl std::error::Error for TokenizerError {}

impl From<std::io::Error> for TokenizerError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

impl From<serde_json::Error> for TokenizerError {
    fn from(value: serde_json::Error) -> Self {
        Self::Json(value)
    }
}

/// Raw JSON schema for Hugging Face `tokenizer.json`.
#[derive(Debug, Deserialize)]
struct HfTokenizerJson {
    #[serde(default)]
    added_tokens: Vec<HfAddedToken>,
    #[serde(default)]
    pre_tokenizer: Option<serde_json::Value>,
    #[serde(default)]
    normalizer: Option<serde_json::Value>,
    model: HfModel,
}

#[derive(Debug, Deserialize)]
struct HfAddedToken {
    id: u32,
    content: String,
    #[serde(default)]
    special: bool,
}

#[derive(Debug, Deserialize)]
struct HfModel {
    #[serde(rename = "type")]
    model_type: Option<String>,
    vocab: HashMap<String, u32>,
    #[serde(default)]
    merges: Vec<MergeEntry>,
    #[serde(default)]
    byte_fallback: bool,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum MergeEntry {
    SpaceSeparated(String),
    Pair([String; 2]),
}

/// Pure-Rust Byte-Level BPE tokenizer loaded from a Hugging Face `tokenizer.json`.
#[derive(Debug, Clone)]
pub struct BpeTokenizer {
    vocab: HashMap<String, u32>,
    id_to_token: Vec<String>,
    merges: HashMap<(String, String), usize>,
    /// Added/special tokens sorted by descending byte length for greedy matching.
    added_tokens: Vec<(String, u32, bool)>,
    special_ids: HashMap<u32, String>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    split_individual_digits: bool,
    qwen2_split: bool,
    normalize_nfc: bool,
    byte_fallback: bool,
    metaspace_replace: bool,
    bos_token_id: Option<u32>,
    eos_token_id: Option<u32>,
    eos_token_ids: Vec<u32>,
}

impl BpeTokenizer {
    /// Loads a Hugging Face `tokenizer.json` from disk with bounded file size.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, TokenizerError> {
        let mut file = File::open(path)?;
        let size = file.metadata()?.len();
        if size > MAX_TOKENIZER_FILE_BYTES {
            return Err(TokenizerError::FileTooLarge {
                size,
                max: MAX_TOKENIZER_FILE_BYTES,
            });
        }
        let mut buf = Vec::with_capacity(size as usize);
        file.read_to_end(&mut buf)?;
        Self::from_json_bytes(&buf)
    }

    /// Parses a Hugging Face `tokenizer.json` from UTF-8 bytes.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, TokenizerError> {
        let parsed: HfTokenizerJson = serde_json::from_slice(bytes)?;
        if let Some(kind) = &parsed.model.model_type
            && kind != "BPE"
        {
            return Err(TokenizerError::UnsupportedModelType(kind.clone()));
        }
        if parsed.model.vocab.is_empty() {
            return Err(TokenizerError::MissingVocab);
        }

        let mut vocab = parsed.model.vocab;
        let mut special_ids = HashMap::new();
        let mut added_tokens = Vec::with_capacity(parsed.added_tokens.len());

        for tok in parsed.added_tokens {
            vocab.entry(tok.content.clone()).or_insert(tok.id);
            if tok.special {
                special_ids.insert(tok.id, tok.content.clone());
            }
            added_tokens.push((tok.content, tok.id, tok.special));
        }
        // Longest token first for greedy special-token splitting.
        added_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        let max_id = vocab.values().copied().max().unwrap_or(0) as usize;
        let mut id_to_token = vec![String::new(); max_id + 1];
        for (tok, &id) in &vocab {
            if let Some(slot) = id_to_token.get_mut(id as usize) {
                *slot = tok.clone();
            }
        }

        let mut merges = HashMap::with_capacity(parsed.model.merges.len());
        for (rank, entry) in parsed.model.merges.into_iter().enumerate() {
            let (left, right) = match entry {
                MergeEntry::SpaceSeparated(s) => {
                    let mut parts = s.splitn(2, ' ');
                    let a = parts
                        .next()
                        .ok_or_else(|| TokenizerError::InvalidMergeEntry(s.clone()))?;
                    let b = parts
                        .next()
                        .ok_or_else(|| TokenizerError::InvalidMergeEntry(s.clone()))?;
                    (a.to_string(), b.to_string())
                }
                MergeEntry::Pair([a, b]) => (a, b),
            };
            merges.insert((left, right), rank);
        }

        let split_individual_digits = detect_individual_digits(parsed.pre_tokenizer.as_ref());
        let qwen2_split = detect_qwen2_split(parsed.pre_tokenizer.as_ref());
        let normalize_nfc = parsed.normalizer.as_ref().is_some_and(|normalizer| {
            normalizer.get("type").and_then(|kind| kind.as_str()) == Some("NFC")
        });
        let byte_fallback = parsed.model.byte_fallback;
        let metaspace_replace =
            detect_metaspace_replace(parsed.normalizer.as_ref(), parsed.pre_tokenizer.as_ref());
        let (byte_to_char, char_to_byte) = gpt2_byte_unicode_tables();

        let bos_token_id = vocab
            .get("<｜begin▁of▁sentence｜>")
            .or_else(|| vocab.get("<|im_start|>"))
            .or_else(|| vocab.get("<|startoftext|>"))
            .or_else(|| vocab.get("<|begin_of_text|>"))
            .or_else(|| vocab.get("<bos>"))
            .or_else(|| vocab.get("<s>"))
            .or_else(|| vocab.get("<|endoftext|>"))
            .copied();
        let mut eos_token_ids = Vec::new();
        let eos_token_id = if vocab.contains_key("<bos>")
            && vocab.contains_key("<|turn>")
            && vocab.contains_key("<turn|>")
        {
            for marker in ["<turn|>", "<eos>"] {
                if let Some(&id) = vocab.get(marker)
                    && !eos_token_ids.contains(&id)
                {
                    eos_token_ids.push(id);
                }
            }
            eos_token_ids.first().copied()
        } else {
            let primary = vocab
                .get("<｜end▁of▁sentence｜>")
                .or_else(|| vocab.get("<|im_end|>"))
                .or_else(|| vocab.get("<|end_of_text|>"))
                .or_else(|| vocab.get("</s>"))
                .or_else(|| vocab.get("<eos>"))
                .or_else(|| vocab.get("<|endoftext|>"))
                .copied();
            if let Some(id) = primary {
                eos_token_ids.push(id);
            }
            primary
        };

        Ok(Self {
            vocab,
            id_to_token,
            merges,
            added_tokens,
            special_ids,
            byte_to_char,
            char_to_byte,
            split_individual_digits,
            qwen2_split,
            normalize_nfc,
            byte_fallback,
            metaspace_replace,
            bos_token_id,
            eos_token_id,
            eos_token_ids,
        })
    }

    /// Returns the total vocabulary size (max token id + 1).
    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    /// Returns the detected BOS token ID, if present.
    pub fn bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
    }

    /// Returns the detected EOS token ID, if present.
    pub fn eos_token_id(&self) -> Option<u32> {
        self.eos_token_id
    }

    /// Returns all recognized EOS/turn-termination token IDs in priority order.
    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }

    /// Returns true if `id` is any recognized EOS/turn-termination token ID.
    pub fn is_eos(&self, id: u32) -> bool {
        self.eos_token_id == Some(id) || self.eos_token_ids.contains(&id)
    }

    /// Override or extend the tokenizer's EOS token ID set (for example from `generation_config.json`).
    pub fn with_eos_token_ids(mut self, ids: Vec<u32>) -> Self {
        let mut deduped = Vec::with_capacity(ids.len());
        for id in ids {
            if !deduped.contains(&id) {
                deduped.push(id);
            }
        }
        if let Some(primary) = self.eos_token_id
            && !deduped.contains(&primary)
        {
            deduped.insert(0, primary);
        } else if self.eos_token_id.is_none() {
            self.eos_token_id = deduped.first().copied();
        }
        self.eos_token_ids = deduped;
        self
    }

    /// Looks up a token ID by exact token string.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.vocab.get(token).copied()
    }

    /// Returns true if `id` is registered as a special token.
    pub fn is_special_token(&self, id: u32) -> bool {
        self.special_ids.contains_key(&id)
    }

    /// Returns true if this tokenizer supports ChatML `<|im_start|>` / `<|im_end|>`.
    pub fn supports_chatml(&self) -> bool {
        self.vocab.contains_key("<|im_start|>") && self.vocab.contains_key("<|im_end|>")
    }

    /// Detect the explicit DeepSeek-R1 conversation and reasoning markers.
    /// This does not infer a template from the architecture or the model name.
    pub fn supports_deepseek_chat(&self) -> bool {
        [
            "<｜begin▁of▁sentence｜>",
            "<｜end▁of▁sentence｜>",
            "<｜User｜>",
            "<｜Assistant｜>",
            "<think>",
            "</think>",
        ]
        .iter()
        .all(|marker| self.vocab.contains_key(*marker))
    }

    /// Returns true if this tokenizer uses Liquid `<|startoftext|>` prefix with ChatML markers.
    pub fn supports_liquid_chat(&self) -> bool {
        self.vocab.contains_key("<|startoftext|>") && self.supports_chatml()
    }

    /// Returns true if this tokenizer supports Mistral `[INST]` / `[/INST]` instruct markers.
    pub fn supports_mistral_inst(&self) -> bool {
        self.vocab.contains_key("[INST]") && self.vocab.contains_key("[/INST]")
    }

    /// Returns true if this tokenizer includes Mistral v7 `[SYSTEM_PROMPT]` / `[/SYSTEM_PROMPT]` markers.
    pub fn supports_mistral_system_prompt(&self) -> bool {
        self.vocab.contains_key("[SYSTEM_PROMPT]") && self.vocab.contains_key("[/SYSTEM_PROMPT]")
    }

    /// Returns true if this tokenizer supports Gemma 4 `<bos>` / `<eos>` / `<|turn>` / `<turn|>` markers.
    pub fn supports_gemma4_chat(&self) -> bool {
        self.vocab.contains_key("<bos>")
            && self.vocab.contains_key("<eos>")
            && self.vocab.contains_key("<|turn>")
            && self.vocab.contains_key("<turn|>")
    }

    /// Returns true if this Gemma 4 tokenizer includes the upstream `<|think|>` reasoning control token.
    pub fn supports_gemma4_thinking(&self) -> bool {
        self.supports_gemma4_chat() && self.vocab.contains_key("<|think|>")
    }

    /// Formats a system + user prompt into ChatML, Liquid ChatML (`<|startoftext|>`), Gemma 4 turns, DeepSeek R1, or Mistral `[INST]`.
    pub fn format_chat_prompt(&self, system: Option<&str>, user_prompt: &str) -> String {
        self.format_chat_prompt_with_thinking(system, user_prompt, false)
    }

    /// Formats a system + user prompt while honoring Gemma 4's optional `<|think|>` system turn preamble.
    pub fn format_chat_prompt_with_thinking(
        &self,
        system: Option<&str>,
        user_prompt: &str,
        enable_thinking: bool,
    ) -> String {
        if self.supports_gemma4_chat() {
            let think_prefix = if enable_thinking && self.vocab.contains_key("<|think|>") {
                Some("<|think|>\n")
            } else {
                None
            };
            match (think_prefix, system.filter(|s| !s.trim().is_empty())) {
                (Some(think), Some(sys)) => format!(
                    "<bos><|turn>system\n{think}{sys}<turn|>\n<|turn>user\n{user_prompt}<turn|>\n<|turn>model\n"
                ),
                (Some(think), None) => format!(
                    "<bos><|turn>system\n{think}<turn|>\n<|turn>user\n{user_prompt}<turn|>\n<|turn>model\n"
                ),
                (None, Some(sys)) => format!(
                    "<bos><|turn>system\n{sys}<turn|>\n<|turn>user\n{user_prompt}<turn|>\n<|turn>model\n"
                ),
                (None, None) => format!("<bos><|turn>user\n{user_prompt}<turn|>\n<|turn>model\n"),
            }
        } else if self.supports_deepseek_chat() {
            // The pinned upstream template supplies no default system message
            // and prefills the opening reasoning marker before generation.
            format!(
                "<｜begin▁of▁sentence｜>{}<｜User｜>{user_prompt}<｜Assistant｜><think>\n",
                system.unwrap_or("")
            )
        } else if self.supports_chatml() {
            let prefix = if self.supports_liquid_chat() {
                "<|startoftext|>"
            } else {
                ""
            };
            let sys = system.unwrap_or("You are a helpful AI assistant.");
            format!(
                "{prefix}<|im_start|>system\n{sys}<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
            )
        } else if self.supports_mistral_inst() {
            let bos = if self.vocab.contains_key("<s>") {
                "<s>"
            } else {
                ""
            };
            match system.filter(|s| !s.trim().is_empty()) {
                Some(sys) if self.supports_mistral_system_prompt() => {
                    format!("{bos}[SYSTEM_PROMPT]{sys}[/SYSTEM_PROMPT][INST]{user_prompt}[/INST]")
                }
                Some(sys) => format!("{bos}[INST]{sys}\n\n{user_prompt}[/INST]"),
                None => format!("{bos}[INST]{user_prompt}[/INST]"),
            }
        } else {
            user_prompt.to_string()
        }
    }

    /// Encodes a UTF-8 string into token IDs, honoring added/special tokens.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let normalized = if self.normalize_nfc {
            icu_normalizer::ComposingNormalizer::new_nfc().normalize(text)
        } else {
            std::borrow::Cow::Borrowed(text)
        };
        let text = normalized.as_ref();
        let mut ids = Vec::new();
        let mut cursor = 0usize;

        while cursor < text.len() {
            // Find the earliest added token match starting at or after `cursor`.
            let mut next_match: Option<(usize, usize, u32)> = None;
            for (tok, id, _) in &self.added_tokens {
                if tok.is_empty() {
                    continue;
                }
                if let Some(rel) = text[cursor..].find(tok.as_str()) {
                    let abs_start = cursor + rel;
                    let replace = match next_match {
                        None => true,
                        Some((best_start, best_len, _)) => {
                            abs_start < best_start
                                || (abs_start == best_start && tok.len() > best_len)
                        }
                    };
                    if replace {
                        next_match = Some((abs_start, tok.len(), *id));
                    }
                }
            }

            match next_match {
                Some((start, len, id)) => {
                    if start > cursor {
                        self.encode_plain_segment(&text[cursor..start], &mut ids);
                    }
                    ids.push(id);
                    cursor = start + len;
                }
                None => {
                    self.encode_plain_segment(&text[cursor..], &mut ids);
                    break;
                }
            }
        }

        ids
    }

    fn encode_plain_segment(&self, segment: &str, out: &mut Vec<u32>) {
        if self.metaspace_replace {
            let replaced = segment.replace(' ', "\u{2581}");
            let mut symbols: Vec<String> = Vec::with_capacity(replaced.chars().count());
            for ch in replaced.chars() {
                let mut buf = [0u8; 4];
                let s = ch.encode_utf8(&mut buf);
                if self.vocab.contains_key(s) {
                    symbols.push(s.to_owned());
                } else if self.byte_fallback {
                    for &b in s.as_bytes() {
                        symbols.push(format!("<0x{b:02X}>"));
                    }
                } else {
                    symbols.push(s.to_owned());
                }
            }
            for bpe_tok in self.bpe_merge_symbols(symbols) {
                if let Some(&id) = self.vocab.get(&bpe_tok) {
                    out.push(id);
                } else if self.byte_fallback {
                    for &b in bpe_tok.as_bytes() {
                        let byte_tok = format!("<0x{b:02X}>");
                        if let Some(&id) = self.vocab.get(&byte_tok) {
                            out.push(id);
                        }
                    }
                }
            }
            return;
        }
        let pieces = if self.qwen2_split {
            pretokenize_qwen2(segment)
        } else {
            pretokenize_gpt2(segment, self.split_individual_digits)
        };
        for piece in pieces {
            let encoded_piece: String = piece
                .as_bytes()
                .iter()
                .map(|&b| self.byte_to_char[b as usize])
                .collect();
            for bpe_tok in self.bpe_merge(&encoded_piece) {
                if let Some(&id) = self.vocab.get(&bpe_tok) {
                    out.push(id);
                } else {
                    // Fallback to individual byte-level chars if unseen.
                    for ch in bpe_tok.chars() {
                        let s = ch.to_string();
                        if let Some(&id) = self.vocab.get(&s) {
                            out.push(id);
                        }
                    }
                }
            }
        }
    }

    fn bpe_merge(&self, token: &str) -> Vec<String> {
        let word: Vec<String> = token.chars().map(|c| c.to_string()).collect();
        self.bpe_merge_symbols(word)
    }

    fn bpe_merge_symbols(&self, mut word: Vec<String>) -> Vec<String> {
        if word.len() <= 1 {
            return word;
        }

        loop {
            let mut best_rank = usize::MAX;
            let mut best_idx = None;
            for i in 0..word.len() - 1 {
                if let Some(&rank) = self.merges.get(&(word[i].clone(), word[i + 1].clone()))
                    && rank < best_rank
                {
                    best_rank = rank;
                    best_idx = Some(i);
                }
            }
            let Some(idx) = best_idx else {
                break;
            };
            let merged = format!("{}{}", word[idx], word[idx + 1]);
            // Merge all non-overlapping occurrences of this pair left-to-right.
            let left = word[idx].clone();
            let right = word[idx + 1].clone();
            let mut next = Vec::with_capacity(word.len());
            let mut i = 0;
            while i < word.len() {
                if i + 1 < word.len() && word[i] == left && word[i + 1] == right {
                    next.push(merged.clone());
                    i += 2;
                } else {
                    next.push(word[i].clone());
                    i += 1;
                }
            }
            word = next;
            if word.len() <= 1 {
                break;
            }
        }

        word
    }

    /// Decodes a sequence of token IDs back into a UTF-8 string.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        let mut out = String::new();
        let mut pending_bytes = Vec::new();

        for &id in ids {
            if let Some(special) = self.special_ids.get(&id) {
                if !pending_bytes.is_empty() {
                    out.push_str(&String::from_utf8_lossy(&pending_bytes));
                    pending_bytes.clear();
                }
                if !skip_special_tokens {
                    out.push_str(special);
                }
                continue;
            }

            if let Some(tok) = self.id_to_token.get(id as usize) {
                if self.byte_fallback
                    && let Some(b) = parse_byte_fallback_token(tok)
                {
                    pending_bytes.push(b);
                    continue;
                }
                if self.metaspace_replace {
                    if !pending_bytes.is_empty() {
                        out.push_str(&String::from_utf8_lossy(&pending_bytes));
                        pending_bytes.clear();
                    }
                    out.push_str(&tok.replace('\u{2581}', " "));
                    continue;
                }
                for ch in tok.chars() {
                    if let Some(&b) = self.char_to_byte.get(&ch) {
                        pending_bytes.push(b);
                    } else {
                        if !pending_bytes.is_empty() {
                            out.push_str(&String::from_utf8_lossy(&pending_bytes));
                            pending_bytes.clear();
                        }
                        out.push(ch);
                    }
                }
            }
        }

        if !pending_bytes.is_empty() {
            out.push_str(&String::from_utf8_lossy(&pending_bytes));
        }
        out
    }

    /// Decodes a single token ID for streaming display.
    pub fn decode_token(&self, id: u32, skip_special_tokens: bool) -> String {
        self.decode(&[id], skip_special_tokens)
    }

    /// Creates a stateful [`StreamingDecoder`] that buffers partial multi-byte UTF-8
    /// sequences across token boundaries (preventing replacement glyphs on Greek
    /// symbols, math notation, or emojis split across BPE tokens).
    pub fn streaming_decoder(&self, skip_special_tokens: bool) -> StreamingDecoder<'_> {
        StreamingDecoder {
            tokenizer: self,
            skip_special_tokens,
            pending_bytes: Vec::new(),
        }
    }
}

/// Stateful incremental UTF-8 decoder for token-by-token BPE streaming.
pub struct StreamingDecoder<'a> {
    tokenizer: &'a BpeTokenizer,
    skip_special_tokens: bool,
    pending_bytes: Vec<u8>,
}

impl<'a> StreamingDecoder<'a> {
    /// Push the next generated token ID and return any newly completed UTF-8 text.
    pub fn push(&mut self, id: u32) -> String {
        let mut out = String::new();
        if let Some(special) = self.tokenizer.special_ids.get(&id) {
            out.push_str(&self.flush());
            if !self.skip_special_tokens {
                out.push_str(special);
            }
            return out;
        }
        if let Some(tok) = self.tokenizer.id_to_token.get(id as usize) {
            if self.tokenizer.byte_fallback
                && let Some(b) = parse_byte_fallback_token(tok)
            {
                self.pending_bytes.push(b);
                self.drain_valid_utf8(&mut out);
                return out;
            }
            if self.tokenizer.metaspace_replace {
                out.push_str(&self.flush());
                out.push_str(&tok.replace('\u{2581}', " "));
                return out;
            }
            for ch in tok.chars() {
                if let Some(&b) = self.tokenizer.char_to_byte.get(&ch) {
                    self.pending_bytes.push(b);
                } else {
                    out.push_str(&self.flush());
                    out.push(ch);
                }
            }
        }
        self.drain_valid_utf8(&mut out);
        out
    }

    /// Flush any remaining buffered bytes at end-of-stream.
    pub fn flush(&mut self) -> String {
        if self.pending_bytes.is_empty() {
            return String::new();
        }
        let text = String::from_utf8_lossy(&self.pending_bytes).into_owned();
        self.pending_bytes.clear();
        text
    }

    fn drain_valid_utf8(&mut self, out: &mut String) {
        loop {
            match std::str::from_utf8(&self.pending_bytes) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending_bytes.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        if let Ok(prefix) = std::str::from_utf8(&self.pending_bytes[..valid_up_to])
                        {
                            out.push_str(prefix);
                        }
                        self.pending_bytes.drain(..valid_up_to);
                    }
                    if let Some(invalid_len) = err.error_len() {
                        // Truly invalid byte sequence; emit replacement and continue.
                        out.push('\u{FFFD}');
                        self.pending_bytes.drain(..invalid_len);
                    } else {
                        // Incomplete multi-byte UTF-8 sequence; wait for next token.
                        break;
                    }
                }
            }
        }
    }
}

fn parse_byte_fallback_token(tok: &str) -> Option<u8> {
    if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
        u8::from_str_radix(&tok[3..5], 16).ok()
    } else {
        None
    }
}

fn detect_metaspace_replace(
    normalizer: Option<&serde_json::Value>,
    pre_tokenizer: Option<&serde_json::Value>,
) -> bool {
    let norm_replace = normalizer.is_some_and(|n| {
        n.get("type").and_then(|v| v.as_str()) == Some("Replace")
            && n.pointer("/pattern/String").and_then(|v| v.as_str()) == Some(" ")
            && n.get("content").and_then(|v| v.as_str()) == Some("\u{2581}")
    });
    let pre_split = pre_tokenizer.is_some_and(|p| {
        p.get("type").and_then(|v| v.as_str()) == Some("Split")
            && p.pointer("/pattern/String").and_then(|v| v.as_str()) == Some(" ")
            && p.get("behavior").and_then(|v| v.as_str()) == Some("MergedWithPrevious")
    });
    norm_replace || pre_split
}

fn detect_individual_digits(pre_tokenizer: Option<&serde_json::Value>) -> bool {
    let Some(val) = pre_tokenizer else {
        return false;
    };
    if val.get("type").and_then(|v| v.as_str()) == Some("Digits") {
        return val
            .get("individual_digits")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
    }
    if detect_qwen2_split(Some(val)) {
        return true;
    }
    if let Some(list) = val.get("pretokenizers").and_then(|v| v.as_array()) {
        return list.iter().any(|item| detect_individual_digits(Some(item)));
    }
    false
}

fn detect_qwen2_split(pre_tokenizer: Option<&serde_json::Value>) -> bool {
    const PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    let Some(val) = pre_tokenizer else {
        return false;
    };
    if val.get("type").and_then(|v| v.as_str()) == Some("Split")
        && val.get("behavior").and_then(|v| v.as_str()) == Some("Isolated")
        && val.get("invert").and_then(|v| v.as_bool()) == Some(false)
        && val.pointer("/pattern/Regex").and_then(|v| v.as_str()) == Some(PATTERN)
    {
        return true;
    }
    val.get("pretokenizers")
        .and_then(|v| v.as_array())
        .is_some_and(|nodes| nodes.iter().any(|node| detect_qwen2_split(Some(node))))
}

/// Ordered manual implementation of the explicitly recognized Qwen2 Split regex.
/// Unlike GPT-2 it attaches one non-letter/number prefix to letters, splits all
/// numeric characters, folds contraction case, and groups newline suffixes.
fn pretokenize_qwen2(input: &str) -> Vec<&str> {
    use icu_properties::{
        CodePointMapData,
        props::{GeneralCategory, GeneralCategoryGroup},
    };
    let categories = CodePointMapData::<GeneralCategory>::new();
    let letter = |c| GeneralCategoryGroup::Letter.contains(categories.get(c));
    let number = |c| GeneralCategoryGroup::Number.contains(categories.get(c));
    let consume = |start: usize, predicate: &dyn Fn(char) -> bool| {
        let mut end = start;
        for c in input[start..].chars() {
            if !predicate(c) {
                break;
            }
            end += c.len_utf8();
        }
        end
    };
    let mut pieces = Vec::new();
    let mut start = 0;
    while start < input.len() {
        let rest = &input[start..];
        let mut contraction = None;
        for pattern in ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"] {
            let mut chars = rest.chars();
            let mut bytes = 0;
            let mut matches = true;
            for expected in pattern.chars() {
                match chars.next() {
                    Some(actual)
                        if actual.to_ascii_lowercase() == expected
                            || (actual == 'ſ' && expected == 's') =>
                    {
                        bytes += actual.len_utf8()
                    }
                    _ => {
                        matches = false;
                        break;
                    }
                }
            }
            if matches {
                contraction = Some(bytes);
                break;
            }
        }
        if let Some(bytes) = contraction {
            pieces.push(&input[start..start + bytes]);
            start += bytes;
            continue;
        }
        let first = rest.chars().next().unwrap();
        let letters_at = if letter(first) {
            start
        } else {
            start + first.len_utf8()
        };
        if (letter(first) || (first != '\r' && first != '\n' && !number(first)))
            && input[letters_at..].chars().next().is_some_and(letter)
        {
            let end = consume(letters_at, &letter);
            pieces.push(&input[start..end]);
            start = end;
            continue;
        }
        if number(first) {
            let end = start + first.len_utf8();
            pieces.push(&input[start..end]);
            start = end;
            continue;
        }
        let punctuation_at = if first == ' ' { start + 1 } else { start };
        let punctuation = |c: char| !c.is_whitespace() && !letter(c) && !number(c);
        if input[punctuation_at..]
            .chars()
            .next()
            .is_some_and(punctuation)
        {
            let end = consume(punctuation_at, &punctuation);
            let end = consume(end, &|c| c == '\r' || c == '\n');
            pieces.push(&input[start..end]);
            start = end;
            continue;
        }
        // All remaining characters are whitespace. The newline alternative
        // consumes through the final CR/LF, leaving later horizontal spaces.
        let end = consume(start, &char::is_whitespace);
        let whitespace = &input[start..end];
        let mut last_newline_end = None;
        let mut last_char_start = start;
        for (offset, c) in whitespace.char_indices() {
            last_char_start = start + offset;
            if c == '\r' || c == '\n' {
                last_newline_end = Some(start + offset + c.len_utf8())
            }
        }
        let end = last_newline_end.unwrap_or({
            if end < input.len() && last_char_start > start {
                last_char_start
            } else {
                end
            }
        });
        debug_assert!(end > start);
        pieces.push(&input[start..end]);
        start = end;
    }
    pieces
}

/// Standard GPT-2 bijective mapping between raw bytes `0..=255` and printable
/// Unicode code points.
fn gpt2_byte_unicode_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    bs.extend(b'!'..=b'~');
    bs.extend(0xA1u8..=0xACu8);
    bs.extend(0xAEu8..=0xFFu8);

    let mut cs: Vec<u32> = bs.iter().map(|&b| u32::from(b)).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }

    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs) {
        let ch = char::from_u32(c).expect("GPT-2 byte unicode scalar is valid");
        byte_to_char[b as usize] = ch;
        char_to_byte.insert(ch, b);
    }
    (byte_to_char, char_to_byte)
}

/// Pure-Rust implementation of the GPT-2 byte-level pre-tokenizer regex:
/// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
/// with optional `Digits { individual_digits: true }` pre-splitting.
fn pretokenize_gpt2(input: &str, split_individual_digits: bool) -> Vec<&str> {
    let mut out = Vec::new();
    let mut idx = 0usize;
    let bytes = input.as_bytes();

    while idx < input.len() {
        let rest = &input[idx..];

        // 1. English contractions: 's, 't, 're, 've, 'm, 'll, 'd
        if let Some(len) = match_contraction(rest) {
            out.push(&input[idx..idx + len]);
            idx += len;
            continue;
        }

        // 2. Optional single ASCII space followed by letters, digits, or punctuation.
        let (has_lead_space, after_space) = if bytes[idx] == b' ' {
            (true, idx + 1)
        } else {
            (false, idx)
        };

        if after_space < input.len() {
            let next_ch = input[after_space..].chars().next().unwrap();
            if next_ch.is_alphabetic() {
                let mut end = after_space;
                for (off, c) in input[after_space..].char_indices() {
                    if c.is_alphabetic() {
                        end = after_space + off + c.len_utf8();
                    } else {
                        break;
                    }
                }
                out.push(&input[idx..end]);
                idx = end;
                continue;
            }
            if next_ch.is_numeric() {
                if split_individual_digits {
                    if has_lead_space {
                        out.push(&input[idx..after_space]);
                        idx = after_space;
                    }
                    let d_len = next_ch.len_utf8();
                    out.push(&input[idx..idx + d_len]);
                    idx += d_len;
                } else {
                    let mut end = after_space;
                    for (off, c) in input[after_space..].char_indices() {
                        if c.is_numeric() {
                            end = after_space + off + c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    out.push(&input[idx..end]);
                    idx = end;
                }
                continue;
            }
            if !next_ch.is_whitespace() {
                let mut end = after_space;
                for (off, c) in input[after_space..].char_indices() {
                    if !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric() {
                        end = after_space + off + c.len_utf8();
                    } else {
                        break;
                    }
                }
                out.push(&input[idx..end]);
                idx = end;
                continue;
            }
        }

        // 3. Whitespace runs: `\s+(?!\S)|\s+`
        let mut ws_end = idx;
        let mut last_ws_start = idx;
        for (off, c) in rest.char_indices() {
            if c.is_whitespace() {
                last_ws_start = idx + off;
                ws_end = idx + off + c.len_utf8();
            } else {
                break;
            }
        }
        if ws_end < input.len() && last_ws_start > idx {
            // Leave the final whitespace character attached to the following token.
            out.push(&input[idx..last_ws_start]);
            idx = last_ws_start;
        } else {
            out.push(&input[idx..ws_end]);
            idx = ws_end;
        }
    }

    out
}

fn match_contraction(s: &str) -> Option<usize> {
    for pat in ["'re", "'ve", "'ll", "'s", "'t", "'m", "'d"] {
        if s.starts_with(pat) {
            return Some(pat.len());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_tokenizer_json() -> &'static str {
        r#"{
            "version": "1.0",
            "added_tokens": [
                {"id": 0, "content": "<|endoftext|>", "special": true},
                {"id": 1, "content": "<|im_start|>", "special": true},
                {"id": 2, "content": "<|im_end|>", "special": true}
            ],
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Digits", "individual_digits": true},
                    {"type": "ByteLevel", "add_prefix_space": false}
                ]
            },
            "model": {
                "type": "BPE",
                "vocab": {
                    "<|endoftext|>": 0,
                    "<|im_start|>": 1,
                    "<|im_end|>": 2,
                    "h": 3,
                    "e": 4,
                    "l": 5,
                    "o": 6,
                    "he": 7,
                    "ll": 8,
                    "hello": 9,
                    "Ġ": 10,
                    "w": 11,
                    "r": 12,
                    "d": 13,
                    "Ġw": 14,
                    "or": 15,
                    "ld": 16,
                    "Ġworld": 17,
                    "!": 18,
                    "1": 19,
                    "2": 20,
                    "Ċ": 21
                },
                "merges": [
                    "h e",
                    "l l",
                    "he ll",
                    "hell o",
                    "Ġ w",
                    "o r",
                    "l d",
                    "Ġw or",
                    "Ġwor ld"
                ]
            }
        }"#
    }

    #[test]
    fn bpe_encode_decode_round_trip_and_special_tokens() {
        let tok = BpeTokenizer::from_json_bytes(sample_tokenizer_json().as_bytes())
            .expect("valid sample tokenizer");
        assert_eq!(tok.bos_token_id(), Some(1));
        assert_eq!(tok.eos_token_id(), Some(2));
        assert!(tok.supports_chatml());

        let ids = tok.encode("<|im_start|>hello world! 12<|im_end|>");
        assert_eq!(ids.first().copied(), Some(1));
        assert_eq!(ids.last().copied(), Some(2));
        // Digits are split individually: '1' (19) and '2' (20).
        assert!(ids.contains(&19));
        assert!(ids.contains(&20));

        let decoded_keep = tok.decode(&ids, false);
        assert_eq!(decoded_keep, "<|im_start|>hello world! 12<|im_end|>");
        let decoded_skip = tok.decode(&ids, true);
        assert_eq!(decoded_skip, "hello world! 12");
    }

    fn deepseek_fixture() -> serde_json::Value {
        let (byte_chars, _) = gpt2_byte_unicode_tables();
        let mut vocab = serde_json::Map::new();
        for (id, ch) in byte_chars.iter().enumerate() {
            vocab.insert(ch.to_string(), serde_json::json!(id));
        }
        vocab.insert("12".into(), serde_json::json!(256));
        serde_json::json!({
            "normalizer":{"type":"NFC"},
            "pre_tokenizer":{"type":"Sequence","pretokenizers":[
                {"type":"Split","pattern":{"Regex":r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"},"behavior":"Isolated","invert":false},
                {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}
            ]},
            "added_tokens":[
                {"id":151643,"content":"<｜end▁of▁sentence｜>","special":true},
                {"id":151644,"content":"<｜User｜>","special":false},
                {"id":151645,"content":"<｜Assistant｜>","special":false},
                {"id":151646,"content":"<｜begin▁of▁sentence｜>","special":true},
                {"id":151648,"content":"<think>","special":false},
                {"id":151649,"content":"</think>","special":false}
            ],
            "model":{"type":"BPE","vocab":vocab,"merges":["1 2"]}
        })
    }

    fn from_value(value: &serde_json::Value) -> BpeTokenizer {
        BpeTokenizer::from_json_bytes(&serde_json::to_vec(value).unwrap()).unwrap()
    }

    #[test]
    fn deepseek_chat_template_has_explicit_bos_eos_and_reasoning_prefill() {
        let tok = from_value(&deepseek_fixture());
        assert!(tok.supports_deepseek_chat());
        assert!(!tok.supports_chatml());
        assert_eq!(tok.bos_token_id(), Some(151646));
        assert_eq!(tok.eos_token_id(), Some(151643));
        let prompt = tok.format_chat_prompt(None, "Compute 12+3.");
        assert_eq!(
            prompt,
            "<｜begin▁of▁sentence｜><｜User｜>Compute 12+3.<｜Assistant｜><think>\n"
        );
        assert_eq!(tok.encode(&prompt).first(), Some(&151646));
        assert_eq!(tok.decode(&[151648, 151649], true), "<think></think>");
        assert_eq!(tok.decode(&[151646, 151643], true), "");
        assert_eq!(
            tok.format_chat_prompt(Some("sys"), "hi"),
            "<｜begin▁of▁sentence｜>sys<｜User｜>hi<｜Assistant｜><think>\n"
        );
        let mut incomplete = deepseek_fixture();
        incomplete["added_tokens"].as_array_mut().unwrap().pop();
        assert!(!from_value(&incomplete).supports_deepseek_chat());
    }

    #[test]
    fn declared_qwen_split_prevents_cross_digit_bpe_merges_only_for_exact_contract() {
        let fixture = deepseek_fixture();
        let tok = from_value(&fixture);
        assert_eq!(tok.encode("12"), vec![49, 50]);
        for (field, value) in [
            ("invert", serde_json::json!(true)),
            ("behavior", serde_json::json!("Removed")),
        ] {
            let mut changed = fixture.clone();
            changed["pre_tokenizer"]["pretokenizers"][0][field] = value;
            assert_eq!(from_value(&changed).encode("12"), vec![256]);
        }
        let mut changed = fixture;
        changed["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] =
            serde_json::json!(r"\p{N}+");
        assert_eq!(from_value(&changed).encode("12"), vec![256]);
    }

    #[test]
    fn recognized_qwen_split_respects_ordered_unicode_and_newline_boundaries() {
        for (input, expected) in [
            ("hello.World", vec!["hello", ".World"]),
            (
                "Don't DON'T I'd I'D",
                vec!["Don", "'t", " DON", "'T", " I", "'d", " I", "'D"],
            ),
            ("1 234", vec!["1", " ", "2", "3", "4"]),
            ("x!\r\n  y", vec!["x", "!\r\n", " ", " y"]),
            ("\talpha", vec!["\talpha"]),
            ("\r\n\n  ", vec!["\r\n\n", "  "]),
            ("😀word", vec!["😀word"]),
            ("ⅣA", vec!["Ⅳ", "A"]),
            ("e\u{301}x", vec!["e", "\u{301}x"]),
            ("one_\nfoo", vec!["one", "_\n", "foo"]),
            ("A'ſ", vec!["A", "'ſ"]),
        ] {
            let actual = pretokenize_qwen2(input);
            assert_eq!(actual, expected, "{input:?}");
            assert_eq!(actual.concat(), input);
        }
        let mut fixture = deepseek_fixture();
        fixture["model"]["vocab"][".x"] = serde_json::json!(257);
        fixture["model"]["vocab"]["'T"] = serde_json::json!(258);
        fixture["model"]["vocab"]["!Ċ"] = serde_json::json!(259);
        fixture["model"]["merges"] = serde_json::json!(["1 2", ". x", "' T", "! Ċ"]);
        let tok = from_value(&fixture);
        assert_eq!(tok.encode(".x"), vec![257]);
        assert_eq!(tok.encode("X'T"), vec![88, 258]);
        assert_eq!(tok.encode("!\n"), vec![259]);
        fixture["pre_tokenizer"] = serde_json::Value::Null;
        let legacy = from_value(&fixture);
        assert_eq!(legacy.encode(".x"), vec![46, 120]);
        assert_eq!(legacy.encode("X'T"), vec![88, 39, 84]);
        assert_eq!(legacy.encode("!\n"), vec![33, 10]);
    }

    #[test]
    fn declared_nfc_normalization_handles_combining_marks_and_hangul_without_touching_legacy() {
        let mut fixture = deepseek_fixture();
        let tok = from_value(&fixture);
        for (decomposed, composed) in [("Cafe\u{301}", "Café"), ("\u{1100}\u{1161}", "가")] {
            assert_eq!(tok.encode(decomposed), tok.encode(composed));
            assert_eq!(tok.decode(&tok.encode(decomposed), false), composed);
        }
        fixture.as_object_mut().unwrap().remove("normalizer");
        let legacy = from_value(&fixture);
        assert_ne!(legacy.encode("e\u{301}"), legacy.encode("é"));
        assert_eq!(legacy.decode(&legacy.encode("e\u{301}"), false), "e\u{301}");
    }

    #[test]
    fn gpt2_byte_table_is_bijective() {
        let (b2c, c2b) = gpt2_byte_unicode_tables();
        assert_eq!(c2b.len(), 256);
        for b in 0u8..=255u8 {
            assert_eq!(c2b.get(&b2c[b as usize]), Some(&b));
        }
    }

    #[test]
    fn streaming_decoder_buffers_split_multibyte_utf8() {
        // Greek capital Sigma 'Σ' is UTF-8 [0xCE, 0xA3]; split across two byte tokens.
        let (b2c, _) = gpt2_byte_unicode_tables();
        let c1 = b2c[0xCE];
        let c2 = b2c[0xA3];
        let json = format!(
            r#"{{
                "version": "1.0",
                "added_tokens": [],
                "model": {{
                    "type": "BPE",
                    "vocab": {{ "{c1}": 0, "{c2}": 1, "!": 2 }},
                    "merges": []
                }}
            }}"#
        );
        let tok = BpeTokenizer::from_json_bytes(json.as_bytes()).unwrap();
        let mut dec = tok.streaming_decoder(true);
        assert_eq!(dec.push(0), "");
        assert_eq!(dec.push(1), "Σ");
        assert_eq!(dec.push(2), "!");
        assert_eq!(dec.flush(), "");
    }

    #[test]
    fn mistral_inst_prompt_formatting_and_bos_eos() {
        let json = r#"{
            "version": "1.0",
            "added_tokens": [
                {"id": 1, "content": "<s>", "special": true},
                {"id": 2, "content": "</s>", "special": true},
                {"id": 3, "content": "[INST]", "special": true},
                {"id": 4, "content": "[/INST]", "special": true},
                {"id": 17, "content": "[SYSTEM_PROMPT]", "special": true},
                {"id": 18, "content": "[/SYSTEM_PROMPT]", "special": true}
            ],
            "model": {
                "type": "BPE",
                "vocab": {"h": 19, "i": 20},
                "merges": []
            }
        }"#;
        let tok = BpeTokenizer::from_json_bytes(json.as_bytes()).unwrap();
        assert!(!tok.supports_chatml());
        assert!(tok.supports_mistral_inst());
        assert!(tok.supports_mistral_system_prompt());
        assert_eq!(tok.bos_token_id(), Some(1));
        assert_eq!(tok.eos_token_id(), Some(2));
        let formatted_sys = tok.format_chat_prompt(Some("sys"), "hi");
        assert_eq!(
            formatted_sys,
            "<s>[SYSTEM_PROMPT]sys[/SYSTEM_PROMPT][INST]hi[/INST]"
        );
        let ids = tok.encode(&formatted_sys);
        assert_eq!(ids.first().copied(), Some(1));
        assert_eq!(ids.last().copied(), Some(4));
        assert_eq!(tok.format_chat_prompt(None, "hi"), "<s>[INST]hi[/INST]");
    }

    #[test]
    #[ignore = "requires QML_TEST_MISTRAL_TOKENIZER path to real Mistral tokenizer.json"]
    fn real_mistral_24b_tokenizer_loads_and_roundtrips() {
        let path = std::env::var("QML_TEST_MISTRAL_TOKENIZER")
            .expect("set QML_TEST_MISTRAL_TOKENIZER to test real file");
        let tok = BpeTokenizer::from_file(&path).expect("load mistral tokenizer.json");
        assert!(tok.supports_mistral_inst());
        assert!(tok.supports_mistral_system_prompt());
        assert_eq!(tok.bos_token_id(), Some(1));
        assert_eq!(tok.eos_token_id(), Some(2));
        let prompt = tok.format_chat_prompt(None, "Compute 17 * 24.");
        assert_eq!(prompt, "<s>[INST]Compute 17 * 24.[/INST]");
        let ids = tok.encode(&prompt);
        assert_eq!(ids.first().copied(), Some(1));
        assert_eq!(ids.last().copied(), Some(4));
        let text = "Hello world! def is_prime(n): return n > 1";
        let roundtrip = tok.decode(&tok.encode(text), true);
        assert_eq!(roundtrip, text);
    }

    #[test]
    fn gemma4_metaspace_byte_fallback_and_turn_formatting_roundtrips() {
        let json = r#"{
            "version": "1.0",
            "added_tokens": [
                {"id": 0, "content": "<pad>", "special": true},
                {"id": 1, "content": "<eos>", "special": true},
                {"id": 2, "content": "<bos>", "special": true},
                {"id": 3, "content": "<unk>", "special": true},
                {"id": 105, "content": "<|turn>", "special": true},
                {"id": 106, "content": "<turn|>", "special": true},
                {"id": 107, "content": "<|channel>", "special": true},
                {"id": 108, "content": "<channel|>", "special": true},
                {"id": 109, "content": "<|think|>", "special": true}
            ],
            "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"},
            "pre_tokenizer": {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": false},
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "Replace", "pattern": {"String": "\u2581"}, "content": " "},
                    {"type": "ByteFallback"},
                    {"type": "Fuse"}
                ]
            },
            "model": {
                "type": "BPE",
                "byte_fallback": true,
                "vocab": {
                    "<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3,
                    "H": 10, "e": 11, "l": 12, "o": 13, "ll": 14, "lo": 15,
                    "\u2581": 16, "w": 17, "r": 18, "d": 19,
                    "\u2581w": 20, "world": 21, "\u2581world": 22,
                    "<0xCE>": 30, "<0xA3>": 31, "<0x21>": 32,
                    "<|turn>": 105, "<turn|>": 106, "<|channel>": 107, "<channel|>": 108, "<|think|>": 109
                },
                "merges": [["l", "l"], ["\u2581", "w"]]
            }
        }"#;
        let tok = BpeTokenizer::from_json_bytes(json.as_bytes()).unwrap();
        assert!(tok.supports_gemma4_chat());
        assert!(tok.supports_gemma4_thinking());
        assert_eq!(tok.bos_token_id(), Some(2));
        assert_eq!(tok.eos_token_id(), Some(106));
        assert_eq!(tok.eos_token_ids(), &[106, 1]);
        assert!(tok.is_eos(106) && tok.is_eos(1) && !tok.is_eos(2));
        let extended = tok.clone().with_eos_token_ids(vec![1, 106, 50]);
        assert_eq!(extended.eos_token_ids(), &[1, 106, 50]);
        assert!(extended.is_eos(50));

        let text = "Hello w! Σ";
        let ids = tok.encode(text);
        assert_eq!(tok.decode(&ids, true), text);

        // Verify streaming multi-byte UTF-8 <0xCE><0xA3> decodes without replacement glyph.
        let mut dec = tok.streaming_decoder(true);
        assert_eq!(dec.push(30), "");
        assert_eq!(dec.push(31), "Σ");

        let prompt = tok.format_chat_prompt(Some("Be concise."), "Hi");
        assert_eq!(
            prompt,
            "<bos><|turn>system\nBe concise.<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n"
        );
        let think_prompt = tok.format_chat_prompt_with_thinking(Some("Be concise."), "Hi", true);
        assert_eq!(
            think_prompt,
            "<bos><|turn>system\n<|think|>\nBe concise.<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n"
        );
        let think_no_sys = tok.format_chat_prompt_with_thinking(None, "Hi", true);
        assert_eq!(
            think_no_sys,
            "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n"
        );
        let pids = tok.encode(&think_prompt);
        assert_eq!(pids.first().copied(), Some(2));
        assert_eq!(tok.token_to_id("<|turn>"), Some(105));
        assert_eq!(tok.token_to_id("<|think|>"), Some(109));
    }
}
