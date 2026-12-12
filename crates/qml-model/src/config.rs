//! Bounded parser for Hugging Face transformer `config.json` metadata.
//!
//! Identifies common decoder-only architectures (Llama, Mistral, Qwen2, GPT-2,
//! Phi, Gemma, SmolLM, etc.) without executing code or loading weights.

use serde::{Deserialize, Serialize};
use std::io::Read;

/// Maximum `config.json` file size accepted (1 MiB).
pub const MAX_CONFIG_BYTES: u64 = 1024 * 1024;

/// Parsed architectural summary of a transformer model configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelConfig {
    #[serde(default)]
    pub model_type: Option<String>,
    #[serde(default)]
    pub architectures: Vec<String>,
    #[serde(default)]
    pub hidden_size: Option<usize>,
    #[serde(default)]
    pub num_hidden_layers: Option<usize>,
    #[serde(default)]
    pub num_attention_heads: Option<usize>,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(default)]
    pub intermediate_size: Option<usize>,
    #[serde(default)]
    pub vocab_size: Option<usize>,
    #[serde(default)]
    pub max_position_embeddings: Option<usize>,
    #[serde(default)]
    pub rms_norm_eps: Option<f64>,
    #[serde(default)]
    pub rope_theta: Option<f64>,
    #[serde(default)]
    pub tie_word_embeddings: Option<bool>,
    #[serde(default)]
    pub torch_dtype: Option<String>,
    #[serde(default)]
    pub dtype: Option<String>,
    #[serde(default)]
    pub text_config: Option<Box<ModelConfig>>,
}

impl ModelConfig {
    /// Parse a `config.json` stream with a strict 1 MiB ceiling.
    pub fn from_reader<R: Read>(reader: R) -> Result<Self, String> {
        let mut bytes = Vec::new();
        reader
            .take(MAX_CONFIG_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| format!("I/O error reading config.json: {e}"))?;
        if bytes.len() as u64 > MAX_CONFIG_BYTES {
            return Err(format!(
                "config.json exceeds maximum allowed size of {MAX_CONFIG_BYTES} bytes"
            ));
        }
        let mut cfg: Self =
            serde_json::from_slice(&bytes).map_err(|e| format!("invalid config.json: {e}"))?;
        cfg.promote_nested_text_config();
        Ok(cfg)
    }

    fn promote_nested_text_config(&mut self) {
        let Some(text) = self.text_config.as_ref() else {
            return;
        };
        if self.hidden_size.is_none() {
            self.hidden_size = text.hidden_size;
        }
        if self.num_hidden_layers.is_none() {
            self.num_hidden_layers = text.num_hidden_layers;
        }
        if self.num_attention_heads.is_none() {
            self.num_attention_heads = text.num_attention_heads;
        }
        if self.num_key_value_heads.is_none() {
            self.num_key_value_heads = text.num_key_value_heads;
        }
        if self.intermediate_size.is_none() {
            self.intermediate_size = text.intermediate_size;
        }
        if self.vocab_size.is_none() {
            self.vocab_size = text.vocab_size;
        }
        if self.max_position_embeddings.is_none() {
            self.max_position_embeddings = text.max_position_embeddings;
        }
        if self.rms_norm_eps.is_none() {
            self.rms_norm_eps = text.rms_norm_eps;
        }
        if self.rope_theta.is_none() {
            self.rope_theta = text.rope_theta;
        }
        if self.tie_word_embeddings.is_none() {
            self.tie_word_embeddings = text.tie_word_embeddings;
        }
        if self.torch_dtype.is_none() {
            self.torch_dtype = self
                .dtype
                .clone()
                .or_else(|| text.torch_dtype.clone())
                .or_else(|| text.dtype.clone());
        }
    }

    /// Infer the canonical architecture family label if recognized.
    pub fn architecture_family(&self) -> String {
        if let Some(ref mt) = self.model_type {
            return mt.clone();
        }
        if let Some(first) = self.architectures.first() {
            return first.clone();
        }
        "unknown".to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::ModelConfig;
    use std::io::Cursor;

    #[test]
    fn parses_llama_style_config_safely() {
        let json = br#"{
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "hidden_size": 576,
            "num_hidden_layers": 30,
            "num_attention_heads": 9,
            "num_key_value_heads": 3,
            "intermediate_size": 1536,
            "vocab_size": 49152,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "tie_word_embeddings": true,
            "torch_dtype": "bfloat16",
            "ignored_extra_field": 123
        }"#;
        let cfg = ModelConfig::from_reader(Cursor::new(json)).unwrap();
        assert_eq!(cfg.architecture_family(), "llama");
        assert_eq!(cfg.hidden_size, Some(576));
        assert_eq!(cfg.num_hidden_layers, Some(30));
        assert_eq!(cfg.num_key_value_heads, Some(3));
        assert_eq!(cfg.tie_word_embeddings, Some(true));
    }

    #[test]
    fn parses_gemma4_nested_text_config() {
        let json = br#"{
            "architectures": ["Gemma4ForConditionalGeneration"],
            "model_type": "gemma4",
            "dtype": "bfloat16",
            "tie_word_embeddings": true,
            "text_config": {
                "model_type": "gemma4_text",
                "hidden_size": 1536,
                "intermediate_size": 6144,
                "num_hidden_layers": 35,
                "num_attention_heads": 8,
                "num_key_value_heads": 1,
                "rms_norm_eps": 1e-6,
                "max_position_embeddings": 131072,
                "vocab_size": 262144
            }
        }"#;
        let cfg = ModelConfig::from_reader(Cursor::new(json)).unwrap();
        assert_eq!(cfg.architecture_family(), "gemma4");
        assert_eq!(cfg.hidden_size, Some(1536));
        assert_eq!(cfg.num_hidden_layers, Some(35));
        assert_eq!(cfg.num_key_value_heads, Some(1));
        assert_eq!(cfg.vocab_size, Some(262144));
        assert_eq!(cfg.torch_dtype.as_deref(), Some("bfloat16"));
    }
}
