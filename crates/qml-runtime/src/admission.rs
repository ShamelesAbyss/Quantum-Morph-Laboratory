//! Admission for decoder and Liquid hybrid families, not a universal HF adapter.
use crate::{
    ArchitectureFamily, Gemma4Config, HybridConfig, LayerKind, RopeScalingConfig, RuntimeError,
    TransformerConfig, VisionConfig, VisionLayerKind,
};
use serde::{
    Deserialize, Deserializer,
    de::{Error, MapAccess, Visitor},
};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fmt;

/// Parse scalar integer or non-empty array of integers for `eos_token_id`, deduplicated in order.
pub(super) fn parse_eos_token_ids(
    value: Option<&Value>,
    field: &str,
) -> Result<Vec<usize>, RuntimeError> {
    let Some(val) = value else {
        return Ok(Vec::new());
    };
    if val.is_null() {
        return Ok(Vec::new());
    }
    let mut ids = Vec::new();
    match val {
        Value::Number(n) => {
            let id = n
                .as_u64()
                .ok_or_else(|| invalid(format!("{field} must be a non-negative integer")))?;
            ids.push(
                usize::try_from(id)
                    .map_err(|_| invalid(format!("{field} token id exceeds platform usize")))?,
            );
        }
        Value::Array(arr) => {
            if arr.is_empty() {
                return Err(invalid(format!("{field} array must not be empty")));
            }
            for item in arr {
                let id = item.as_u64().ok_or_else(|| {
                    invalid(format!("{field} elements must be non-negative integers"))
                })?;
                let id_usize = usize::try_from(id)
                    .map_err(|_| invalid(format!("{field} token id exceeds platform usize")))?;
                if !ids.contains(&id_usize) {
                    ids.push(id_usize);
                }
            }
        }
        _ => {
            return Err(invalid(format!(
                "{field} must be an integer or non-empty integer array"
            )));
        }
    }
    Ok(ids)
}

pub(super) fn merge_eos_ids(target: &mut Vec<usize>, extra: Vec<usize>) {
    for id in extra {
        if !target.contains(&id) {
            target.push(id);
        }
    }
}

/// Extract deduplicated `eos_token_id` entries from an upstream `generation_config.json`.
pub(super) fn parse_generation_config_eos_ids(bytes: &[u8]) -> Result<Vec<usize>, RuntimeError> {
    let parsed: Value = serde_json::from_slice(bytes)
        .map_err(|e| invalid(format!("generation_config.json parse error: {e}")))?;
    let obj = parsed
        .as_object()
        .ok_or_else(|| invalid("generation_config.json root must be a JSON object"))?;
    parse_eos_token_ids(obj.get("eos_token_id"), "generation_config.eos_token_id")
}

fn unique_extra<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<BTreeMap<String, Value>, D::Error> {
    struct Fields;
    impl<'de> Visitor<'de> for Fields {
        type Value = BTreeMap<String, Value>;
        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("configuration fields without duplicate keys")
        }
        fn visit_map<A: MapAccess<'de>>(self, mut access: A) -> Result<Self::Value, A::Error> {
            let mut fields = BTreeMap::new();
            while let Some((key, value)) = access.next_entry::<String, Value>()? {
                if fields.insert(key.clone(), value).is_some() {
                    return Err(A::Error::custom(format!("duplicate config field {key:?}")));
                }
            }
            Ok(fields)
        }
    }
    deserializer.deserialize_map(Fields)
}

#[derive(Deserialize)]
struct RopeConfig {
    #[serde(rename = "type")]
    legacy_type: Option<String>,
    rope_type: Option<String>,
    factor: Option<f64>,
    partial_rotary_factor: Option<f64>,
    attention_factor: Option<f64>,
    attn_factor: Option<f64>,
    low_freq_factor: Option<f64>,
    high_freq_factor: Option<f64>,
    beta_fast: Option<f64>,
    beta_slow: Option<f64>,
    mscale: Option<f64>,
    mscale_all_dim: Option<f64>,
    truncate: Option<bool>,
    rope_theta: Option<f64>,
    original_max_position_embeddings: Option<usize>,
    #[serde(flatten, deserialize_with = "unique_extra")]
    extra: BTreeMap<String, Value>,
}

enum RopeParametersField {
    Flat(Box<RopeConfig>),
    PerLayer(BTreeMap<String, RopeConfig>),
}

impl<'de> Deserialize<'de> for RopeParametersField {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let map = unique_extra(deserializer)?;
        let is_per_layer = map
            .keys()
            .any(|k| matches!(k.as_str(), "full_attention" | "sliding_attention"));
        let raw = Value::Object(map.into_iter().collect());
        if is_per_layer {
            serde_json::from_value::<BTreeMap<String, RopeConfig>>(raw)
                .map(Self::PerLayer)
                .map_err(D::Error::custom)
        } else {
            serde_json::from_value::<RopeConfig>(raw)
                .map(|v| Self::Flat(Box::new(v)))
                .map_err(D::Error::custom)
        }
    }
}

#[derive(Deserialize)]
struct HfConfig {
    model_type: Option<String>,
    architectures: Option<Vec<String>>,
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_heads: Option<usize>,
    #[serde(default)]
    num_key_value_heads: KvHeads,
    head_dim: Option<usize>,
    hidden_act: Option<String>,
    rms_norm_eps: Option<f64>,
    norm_eps: Option<f64>,
    block_norm_eps: Option<f64>,
    rope_theta: Option<f64>,
    max_position_embeddings: Option<usize>,
    #[serde(default)]
    tie_word_embeddings: bool,
    #[serde(default)]
    tie_embedding: bool,
    rope_scaling: Option<RopeConfig>,
    rope_parameters: Option<RopeParametersField>,
    partial_rotary_factor: Option<f64>,
    rotary_dim: Option<usize>,
    #[serde(default)]
    rope_interleaved: bool,
    #[serde(default)]
    use_sliding_window: bool,
    #[serde(default = "default_sliding_window")]
    sliding_window: Option<usize>,
    max_window_layers: Option<usize>,
    layer_types: Option<Vec<String>>,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    mlp_bias: bool,
    // Liquid LFM2 / LFM3 / LFM2-MoE parameters
    #[serde(rename = "conv_L_cache")]
    conv_l_cache: Option<usize>,
    #[serde(default)]
    conv_bias: bool,
    conv_dim: Option<usize>,
    #[serde(default)]
    block_auto_adjust_ff_dim: bool,
    block_ffn_dim_multiplier: Option<f64>,
    block_multiple_of: Option<usize>,
    block_dim: Option<usize>,
    block_ff_dim: Option<usize>,
    block_use_swiglu: Option<bool>,
    use_pos_enc: Option<bool>,
    #[serde(default)]
    use_sandwich_norm: bool,
    num_dense_layers: Option<usize>,
    num_experts: Option<usize>,
    num_experts_per_tok: Option<usize>,
    moe_intermediate_size: Option<usize>,
    #[serde(default)]
    norm_topk_prob: bool,
    routed_scaling_factor: Option<f64>,
    #[serde(default)]
    use_expert_bias: bool,
    #[serde(flatten, deserialize_with = "unique_extra")]
    extra: BTreeMap<String, Value>,
}

#[derive(Default)]
enum KvHeads {
    #[default]
    Missing,
    Provided(Option<usize>),
}

impl<'de> Deserialize<'de> for KvHeads {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Option::<usize>::deserialize(deserializer).map(Self::Provided)
    }
}

fn default_sliding_window() -> Option<usize> {
    Some(4096)
}

fn invalid(message: impl Into<String>) -> RuntimeError {
    RuntimeError::InvalidConfig(message.into())
}

fn number(value: &Value, name: &str) -> Result<f64, RuntimeError> {
    value
        .as_f64()
        .filter(|v| v.is_finite())
        .ok_or_else(|| invalid(format!("{name} must be a finite number")))
}

fn require_unit(value: f64, name: &str) -> Result<(), RuntimeError> {
    if value != 1.0 {
        return Err(invalid(format!(
            "{name} must be 1; partial/scaled execution is unsupported"
        )));
    }
    Ok(())
}

fn is_liquid_family(family: &str) -> bool {
    matches!(family, "lfm2" | "lfm2_moe" | "lfm3")
}

/// Only explicitly classified metadata may be ignored. Unknown computation controls fail closed.
fn validate_extra(extra: &BTreeMap<String, Value>, family: &str) -> Result<(), RuntimeError> {
    let liquid = is_liquid_family(family);
    for (name, value) in extra {
        match name.as_str() {
            "_name_or_path"
            | "name_or_path"
            | "_commit_hash"
            | "transformers_version"
            | "torch_dtype"
            | "dtype"
            | "bos_token_id"
            | "eos_token_id"
            | "pad_token_id"
            | "sep_token_id"
            | "decoder_start_token_id"
            | "tokenizer_class"
            | "initializer_range"
            | "finetuning_task"
            | "task_specific_params"
            | "id2label"
            | "label2id"
            | "problem_type"
            | "return_dict"
            | "output_attentions"
            | "output_hidden_states"
            | "use_cache"
            | "is_decoder"
            | "torchscript"
            | "_attn_implementation"
            | "_attn_implementation_internal"
            | "_attn_implementation_autoset" => {}
            // Exporter hints, not alternative native execution controls. Keep
            // architecture identity authoritative and require the documented types.
            "is_llama_config" => {
                if value
                    .as_bool()
                    .is_none_or(|is_llama| is_llama != (family == "llama"))
                {
                    return Err(invalid(
                        "is_llama_config must be a boolean matching the architecture",
                    ));
                }
            }
            "transformers.js_config" => {
                if !value.is_object() {
                    return Err(invalid(
                        "transformers.js_config must be an exporter metadata object",
                    ));
                }
            }
            "block_mlp_init_scale"
            | "block_out_init_scale"
            | "block_use_xavier_init"
            | "conv_use_xavier_init"
            | "full_attn_idxs"
                if liquid => {}
            "auto_map" if family == "lfm3" => {
                let obj = value
                    .as_object()
                    .ok_or_else(|| invalid("lfm3 auto_map must be an object"))?;
                for (k, v) in obj {
                    let s = v
                        .as_str()
                        .ok_or_else(|| invalid(format!("lfm3 auto_map.{k} must be a string")))?;
                    if !s.contains("lfm3") {
                        return Err(invalid(format!("unsupported lfm3 auto_map target {s:?}")));
                    }
                }
            }
            "attention_dropout" | "hidden_dropout" | "hidden_dropout_prob" => {
                if !value.is_null() && !(0.0..=1.0).contains(&number(value, name)?) {
                    return Err(invalid(format!("{name} must be in [0, 1]")));
                }
            }
            "pretraining_tp" => {
                if !value.is_null() && value.as_u64().is_none_or(|v| v == 0) {
                    return Err(invalid("pretraining_tp must be a positive integer"));
                }
            }
            "is_encoder_decoder"
            | "add_cross_attention"
            | "tie_encoder_decoder"
            | "trust_remote_code"
            | "qk_layernorm"
            | "qk_norm"
            | "use_alibi"
            | "alibi"
            | "use_mrope"
            | "use_logn_attn" => {
                if !value.is_null() && value != &Value::Bool(false) {
                    return Err(invalid(format!("unsupported active feature {name}")));
                }
            }
            "quantization_config" | "auto_map" => {
                if !value.is_null() && !value.as_object().is_some_and(|v| v.is_empty()) {
                    return Err(invalid(format!("unsupported active feature {name}")));
                }
            }
            "cross_attention_hidden_size" => {
                if !value.is_null() {
                    return Err(invalid("cross-attention is unsupported"));
                }
            }
            "attn_logit_softcapping" | "final_logit_softcapping" => {
                if !value.is_null() && number(value, name)? != 0.0 {
                    return Err(invalid(format!("unsupported active feature {name}")));
                }
            }
            "position_embedding_type" => {
                if !matches!(value.as_str(), Some("rope" | "rotary")) {
                    return Err(invalid("only rotary position embeddings are supported"));
                }
            }
            _ => {
                return Err(invalid(format!(
                    "unrecognized config field {name:?}; its execution semantics are not verified"
                )));
            }
        }
    }
    Ok(())
}

fn validate_rope(
    value: &RopeConfig,
    name: &str,
    theta: &mut Option<f64>,
    allow_partial_rotary: bool,
    partial_out: &mut Option<f64>,
    allow_scaled_rope: bool,
    max_pos_hint: Option<usize>,
) -> Result<Option<RopeScalingConfig>, RuntimeError> {
    if let (Some(a), Some(b)) = (&value.legacy_type, &value.rope_type)
        && a != b
    {
        return Err(invalid(format!("conflicting {name} type and rope_type")));
    }
    let kind = value
        .rope_type
        .as_deref()
        .or(value.legacy_type.as_deref())
        .unwrap_or("default");
    if let Some(partial) = value.partial_rotary_factor {
        if allow_partial_rotary {
            if !partial.is_finite() || partial <= 0.0 || partial > 1.0 {
                return Err(invalid(format!(
                    "{name}.partial_rotary_factor must be in (0, 1]"
                )));
            }
            if partial < 1.0 {
                *partial_out = Some(partial);
            }
        } else {
            require_unit(partial, &format!("{name}.partial_rotary_factor"))?;
        }
    }
    if let Some(nested) = value.rope_theta {
        if theta.is_some_and(|top| top != nested) {
            return Err(invalid("conflicting RoPE theta values"));
        }
        *theta = Some(nested);
    }
    if value.original_max_position_embeddings == Some(0) {
        return Err(invalid(format!(
            "{name}.original_max_position_embeddings must be positive"
        )));
    }
    if let Some(key) = value.extra.keys().next() {
        return Err(invalid(format!("unsupported RoPE parameter {name}.{key}")));
    }

    match kind {
        "default" => {
            for (key, factor) in [
                ("factor", value.factor),
                ("attention_factor", value.attention_factor),
            ] {
                if let Some(factor) = factor {
                    require_unit(factor, &format!("{name}.{key}"))?;
                }
            }
            for (field, present) in [
                ("low_freq_factor", value.low_freq_factor.is_some()),
                ("high_freq_factor", value.high_freq_factor.is_some()),
                ("beta_fast", value.beta_fast.is_some()),
                ("beta_slow", value.beta_slow.is_some()),
                ("mscale", value.mscale.is_some()),
                ("mscale_all_dim", value.mscale_all_dim.is_some()),
                ("truncate", value.truncate.is_some()),
                ("attn_factor", value.attn_factor.is_some()),
            ] {
                if present {
                    return Err(invalid(format!(
                        "unsupported RoPE parameter {name}.{field} for default rope_type"
                    )));
                }
            }
            Ok(None)
        }
        "linear" if value.factor == Some(1.0) => {
            if let Some(factor) = value.attention_factor {
                require_unit(factor, &format!("{name}.attention_factor"))?;
            }
            for (field, present) in [
                ("low_freq_factor", value.low_freq_factor.is_some()),
                ("high_freq_factor", value.high_freq_factor.is_some()),
                ("beta_fast", value.beta_fast.is_some()),
                ("beta_slow", value.beta_slow.is_some()),
                ("mscale", value.mscale.is_some()),
                ("mscale_all_dim", value.mscale_all_dim.is_some()),
                ("truncate", value.truncate.is_some()),
                ("attn_factor", value.attn_factor.is_some()),
            ] {
                if present {
                    return Err(invalid(format!(
                        "unsupported RoPE parameter {name}.{field} for linear rope_type"
                    )));
                }
            }
            Ok(None)
        }
        "llama3" if allow_scaled_rope => {
            if let Some(af) = value.attention_factor {
                require_unit(af, &format!("{name}.attention_factor"))?;
            }
            for (field, present) in [
                ("beta_fast", value.beta_fast.is_some()),
                ("beta_slow", value.beta_slow.is_some()),
                ("mscale", value.mscale.is_some()),
                ("mscale_all_dim", value.mscale_all_dim.is_some()),
                ("truncate", value.truncate.is_some()),
                ("attn_factor", value.attn_factor.is_some()),
            ] {
                if present {
                    return Err(invalid(format!(
                        "unsupported RoPE parameter {name}.{field} for llama3 rope_type"
                    )));
                }
            }
            let factor = value
                .factor
                .ok_or_else(|| invalid(format!("{name}.factor is required for llama3 RoPE")))?;
            let low_freq_factor = value.low_freq_factor.ok_or_else(|| {
                invalid(format!(
                    "{name}.low_freq_factor is required for llama3 RoPE"
                ))
            })?;
            let high_freq_factor = value.high_freq_factor.ok_or_else(|| {
                invalid(format!(
                    "{name}.high_freq_factor is required for llama3 RoPE"
                ))
            })?;
            let original_max_position_embeddings =
                value.original_max_position_embeddings.ok_or_else(|| {
                    invalid(format!(
                        "{name}.original_max_position_embeddings is required for llama3 RoPE"
                    ))
                })?;
            let cfg = RopeScalingConfig::Llama3 {
                factor,
                low_freq_factor,
                high_freq_factor,
                original_max_position_embeddings,
            };
            cfg.validate()?;
            Ok(Some(cfg))
        }
        "yarn" if allow_scaled_rope => {
            for (field, present) in [
                ("low_freq_factor", value.low_freq_factor.is_some()),
                ("high_freq_factor", value.high_freq_factor.is_some()),
            ] {
                if present {
                    return Err(invalid(format!(
                        "unsupported RoPE parameter {name}.{field} for yarn rope_type"
                    )));
                }
            }
            if value.attention_factor.is_some() && value.attn_factor.is_some() {
                return Err(invalid(format!(
                    "conflicting {name}.attention_factor and {name}.attn_factor"
                )));
            }
            let original_max_position_embeddings = value
                .original_max_position_embeddings
                .or(max_pos_hint)
                .ok_or_else(|| {
                    invalid(format!(
                        "{name}.original_max_position_embeddings is required for yarn RoPE"
                    ))
                })?;
            let factor = match value.factor {
                Some(f) => f,
                None => max_pos_hint
                    .map(|m| m as f64 / original_max_position_embeddings as f64)
                    .ok_or_else(|| invalid(format!("{name}.factor is required for yarn RoPE")))?,
            };
            let beta_fast = value.beta_fast.unwrap_or(32.0);
            let beta_slow = value.beta_slow.unwrap_or(1.0);
            let cfg = RopeScalingConfig::Yarn {
                factor,
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
                attention_factor: value.attention_factor,
                mscale: value.mscale,
                mscale_all_dim: value.mscale_all_dim,
                truncate: value.truncate.unwrap_or(true),
                legacy_attn_factor: value.attn_factor,
            };
            cfg.validate()?;
            Ok(Some(cfg))
        }
        _ => Err(invalid(format!(
            "unsupported active {name} rope_type {kind:?}"
        ))),
    }
}

#[derive(Deserialize)]
struct Lfm3VlVisionHfConfig {
    hidden_size: usize,
    intermediate_size: usize,
    layer_types: Option<Vec<String>>,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    patch_size: usize,
    temporal_patch_size: usize,
    in_channels: usize,
    spatial_merge_size: usize,
    conv_kernel_size: usize,
    norm_eps: Option<f64>,
    rope_parameters: Option<RopeParametersField>,
}

#[derive(Deserialize)]
struct Lfm3VlTopHfConfig {
    model_type: Option<String>,
    architectures: Option<Vec<String>>,
    text_config: Value,
    vision_config: Lfm3VlVisionHfConfig,
    downsample_factor: usize,
    projector_bias: Option<bool>,
    projector_hidden_act: Option<String>,
    projector_hidden_size: usize,
    projector_layer_norm_eps: Option<f64>,
    image_token_id: usize,
    vision_start_token_id: usize,
    vision_end_token_id: usize,
    #[serde(default)]
    tie_word_embeddings: bool,
    bos_token_id: Option<Value>,
    eos_token_id: Option<Value>,
    pad_token_id: Option<Value>,
    #[allow(dead_code)]
    video_token_id: Option<usize>,
    #[serde(flatten, deserialize_with = "unique_extra")]
    extra: BTreeMap<String, Value>,
}

#[derive(Deserialize)]
struct ArchitecturePeek {
    model_type: Option<String>,
    architectures: Option<Vec<String>>,
}

pub(super) fn parse(bytes: &[u8]) -> Result<TransformerConfig, RuntimeError> {
    if bytes.len() > 1024 * 1024 {
        return Err(invalid("config.json exceeds the 1 MiB admission limit"));
    }
    if let Ok(peek) = serde_json::from_slice::<ArchitecturePeek>(bytes) {
        let is_vl = peek.model_type.as_deref() == Some("lfm3_vl")
            || peek
                .architectures
                .as_ref()
                .is_some_and(|arr| arr.iter().any(|v| v == "Lfm3VlForConditionalGeneration"));
        if is_vl {
            return parse_lfm3_vl(bytes);
        }
        let is_gemma4_top = matches!(
            peek.model_type.as_deref(),
            Some("gemma4" | "gemma4_unified")
        ) || peek
            .architectures
            .as_ref()
            .is_some_and(|arr| arr.iter().any(|v| v == "Gemma4ForConditionalGeneration"));
        if is_gemma4_top {
            return parse_gemma4_top(bytes);
        }
        let is_gemma4_text = matches!(
            peek.model_type.as_deref(),
            Some("gemma4_text" | "gemma4_unified_text")
        ) || peek
            .architectures
            .as_ref()
            .is_some_and(|arr| arr.iter().any(|v| v == "Gemma4ForCausalLM"));
        if is_gemma4_text {
            let text_val: Value = serde_json::from_slice(bytes)
                .map_err(|e| invalid(format!("gemma4 text config parse error: {e}")))?;
            return parse_gemma4_text_value(text_val, false, false);
        }
    }
    let raw: HfConfig = serde_json::from_slice(bytes)
        .map_err(|e| invalid(format!("config.json parse error: {e}")))?;
    parse_text_hf_config(raw)
}

fn parse_lfm3_vl(bytes: &[u8]) -> Result<TransformerConfig, RuntimeError> {
    let top: Lfm3VlTopHfConfig = serde_json::from_slice(bytes)
        .map_err(|e| invalid(format!("lfm3_vl config parse error: {e}")))?;
    if top.model_type.as_deref().is_some_and(|m| m != "lfm3_vl") {
        return Err(invalid("conflicting lfm3_vl model_type"));
    }
    if let Some(archs) = &top.architectures
        && archs.as_slice() != ["Lfm3VlForConditionalGeneration"]
    {
        return Err(invalid("unsupported lfm3_vl architectures list"));
    }
    if top
        .projector_hidden_act
        .as_deref()
        .is_some_and(|act| act != "gelu")
    {
        return Err(invalid(
            "only GELU multimodal projector activation is supported",
        ));
    }
    for key in top.extra.keys() {
        match key.as_str() {
            "dtype"
            | "torch_dtype"
            | "transformers_version"
            | "auto_map"
            | "_name_or_path"
            | "name_or_path"
            | "_commit_hash"
            | "use_cache" => {}
            _ => {
                return Err(invalid(format!(
                    "unrecognized lfm3_vl config field {key:?}; execution semantics unverified"
                )));
            }
        }
    }
    let top_eos = parse_eos_token_ids(top.eos_token_id.as_ref(), "lfm3_vl.eos_token_id")?;
    let _ = (&top.bos_token_id, &top.pad_token_id);

    let mut raw_text: HfConfig = serde_json::from_value(top.text_config)
        .map_err(|e| invalid(format!("lfm3_vl.text_config parse error: {e}")))?;
    if top.tie_word_embeddings {
        raw_text.tie_word_embeddings = true;
    }
    let mut cfg = parse_text_hf_config(raw_text)?;
    let mut merged_eos = top_eos;
    merge_eos_ids(&mut merged_eos, std::mem::take(&mut cfg.eos_token_ids));
    cfg.eos_token_ids = merged_eos;
    if cfg.family() != ArchitectureFamily::Lfm3 {
        return Err(invalid(
            "lfm3_vl text_config must belong to the lfm3 family",
        ));
    }

    let vc = &top.vision_config;
    let raw_types = vc
        .layer_types
        .as_deref()
        .ok_or_else(|| invalid("lfm3_vl vision_config requires explicit layer_types"))?;
    let mut vtypes = Vec::with_capacity(raw_types.len());
    for lt in raw_types {
        match lt.as_str() {
            "conv" => vtypes.push(VisionLayerKind::Conv),
            "full_attention" => vtypes.push(VisionLayerKind::FullAttention),
            _ => {
                return Err(invalid(format!(
                    "unsupported lfm3_vl vision layer_type {lt:?}"
                )));
            }
        }
    }
    let mut v_theta = None;
    if let Some(RopeParametersField::Flat(rp)) = &vc.rope_parameters {
        if let Some(rt) = rp.rope_type.as_deref()
            && rt != "axial"
        {
            return Err(invalid(format!(
                "lfm3_vl vision_config requires axial RoPE, got {rt:?}"
            )));
        }
        v_theta = rp.rope_theta;
    }
    let vision = VisionConfig {
        hidden_size: vc.hidden_size,
        intermediate_size: vc.intermediate_size,
        layer_types: vtypes,
        num_attention_heads: vc.num_attention_heads,
        num_key_value_heads: vc.num_key_value_heads,
        patch_size: vc.patch_size,
        temporal_patch_size: vc.temporal_patch_size,
        in_channels: vc.in_channels,
        spatial_merge_size: vc.spatial_merge_size,
        conv_kernel_size: vc.conv_kernel_size,
        norm_eps: vc.norm_eps.unwrap_or(1e-5),
        rope_theta: v_theta.unwrap_or(1_000_000.0),
        downsample_factor: top.downsample_factor,
        projector_hidden_size: top.projector_hidden_size,
        projector_bias: top.projector_bias.unwrap_or(true),
        projector_layer_norm_eps: top.projector_layer_norm_eps.unwrap_or(1e-6),
        image_token_id: top.image_token_id,
        vision_start_token_id: top.vision_start_token_id,
        vision_end_token_id: top.vision_end_token_id,
    };
    vision.validate()?;
    if let Some(h) = cfg.hybrid.as_mut() {
        h.vision = Some(vision);
    }
    Ok(cfg)
}

fn parse_text_hf_config(raw: HfConfig) -> Result<TransformerConfig, RuntimeError> {
    let from_arch = match raw.architectures.as_deref() {
        None | Some([]) => None,
        Some([name]) => match name.as_str() {
            "LlamaForCausalLM" => Some("llama"),
            "Qwen2ForCausalLM" => Some("qwen2"),
            "Qwen3ForCausalLM" => Some("qwen3"),
            "MistralForCausalLM" => Some("mistral"),
            "Lfm2ForCausalLM" => Some("lfm2"),
            "Lfm2MoeForCausalLM" => Some("lfm2_moe"),
            "Lfm3ForCausalLM" => Some("lfm3"),
            _ => return Err(invalid(format!("unsupported architecture {name:?}"))),
        },
        Some(_) => {
            return Err(invalid(
                "architectures must identify exactly one supported causal decoder",
            ));
        }
    };
    let family = match (raw.model_type.as_deref(), from_arch) {
        (
            Some(model @ ("llama" | "qwen2" | "qwen3" | "mistral" | "lfm2" | "lfm2_moe" | "lfm3")),
            arch,
        ) if arch.is_none_or(|arch| arch == model) => model,
        (None, Some(arch)) => arch,
        (None, None) => {
            return Err(invalid(
                "missing supported model_type or architectures identity",
            ));
        }
        _ => {
            return Err(invalid(
                "unsupported or conflicting model_type/architectures identity",
            ));
        }
    };
    let liquid = is_liquid_family(family);

    if raw
        .hidden_act
        .as_deref()
        .is_some_and(|act| !matches!(act, "silu" | "swish"))
    {
        return Err(invalid("only SiLU (swish) activation is supported"));
    }
    if raw.block_use_swiglu == Some(false) {
        return Err(invalid("only SwiGLU MLP is supported in Liquid models"));
    }
    if raw.use_pos_enc == Some(false) {
        return Err(invalid("disabling rotary position encoding is unsupported"));
    }
    if raw.attention_bias || raw.mlp_bias {
        return Err(invalid(
            "attention_bias/MLP bias layouts are unsupported; standard optional Qwen2 q/k/v biases remain supported",
        ));
    }
    if raw.rope_interleaved {
        return Err(invalid("interleaved RoPE is unsupported"));
    }
    if let Some(factor) = raw.partial_rotary_factor {
        require_unit(factor, "partial_rotary_factor")?;
    }
    if !liquid
        && (raw.conv_l_cache.is_some()
            || raw.conv_bias
            || raw.use_sandwich_norm
            || raw.num_experts.is_some()
            || raw.num_dense_layers.is_some()
            || raw.moe_intermediate_size.is_some())
    {
        return Err(invalid(
            "Liquid hybrid/MoE parameters are only supported for lfm2/lfm2_moe/lfm3 models",
        ));
    }
    if let Some(nh) = raw.num_heads
        && nh != raw.num_attention_heads
    {
        return Err(invalid("conflicting num_heads and num_attention_heads"));
    }
    if let Some(bd) = raw.block_dim
        && bd != raw.hidden_size
    {
        return Err(invalid("conflicting block_dim and hidden_size"));
    }
    if let Some(cd) = raw.conv_dim
        && cd != raw.hidden_size
    {
        return Err(invalid("conv_dim must match hidden_size"));
    }
    if let Some(bfd) = raw.block_ff_dim
        && bfd != raw.intermediate_size
    {
        return Err(invalid("conflicting block_ff_dim and intermediate_size"));
    }

    validate_extra(&raw.extra, family)?;

    let mut theta = raw.rope_theta;
    let mut full_partial_rotary = None;
    let mut sliding_theta = None;
    let mut rope_scaling: Option<RopeScalingConfig> = None;

    if let Some(rs) = &raw.rope_scaling {
        rope_scaling = validate_rope(
            rs,
            "rope_scaling",
            &mut theta,
            false,
            &mut full_partial_rotary,
            true,
            raw.max_position_embeddings,
        )?;
    }
    match &raw.rope_parameters {
        Some(RopeParametersField::Flat(rp)) => {
            let param_scaling = validate_rope(
                rp,
                "rope_parameters",
                &mut theta,
                family == "lfm3",
                &mut full_partial_rotary,
                true,
                raw.max_position_embeddings,
            )?;
            match (&rope_scaling, param_scaling) {
                (Some(a), Some(b)) if a != &b => {
                    return Err(invalid("conflicting rope_scaling and rope_parameters"));
                }
                (None, Some(b)) => rope_scaling = Some(b),
                _ => {}
            }
        }
        Some(RopeParametersField::PerLayer(map)) => {
            if family != "lfm3" {
                return Err(invalid(
                    "per-layer rope_parameters maps are only supported for lfm3 models",
                ));
            }
            for (k, v) in map {
                match k.as_str() {
                    "full_attention" => {
                        let _ = validate_rope(
                            v,
                            "rope_parameters.full_attention",
                            &mut theta,
                            true,
                            &mut full_partial_rotary,
                            false,
                            raw.max_position_embeddings,
                        )?;
                    }
                    "sliding_attention" => {
                        let mut dummy_partial = None;
                        let _ = validate_rope(
                            v,
                            "rope_parameters.sliding_attention",
                            &mut sliding_theta,
                            false,
                            &mut dummy_partial,
                            false,
                            raw.max_position_embeddings,
                        )?;
                    }
                    _ => {
                        return Err(invalid(format!(
                            "unsupported per-layer rope_parameters key {k:?}"
                        )));
                    }
                }
            }
        }
        None => {}
    }

    let rms_norm_eps = match (raw.rms_norm_eps, raw.norm_eps, raw.block_norm_eps) {
        (Some(a), Some(b), _) if (a - b).abs() > 1e-12 => {
            return Err(invalid("conflicting rms_norm_eps and norm_eps"));
        }
        (Some(a), _, Some(c)) if (a - c).abs() > 1e-12 => {
            return Err(invalid("conflicting rms_norm_eps and block_norm_eps"));
        }
        (_, Some(b), Some(c)) if (b - c).abs() > 1e-12 => {
            return Err(invalid("conflicting norm_eps and block_norm_eps"));
        }
        (a, b, c) => a.or(b).or(c).unwrap_or(if family == "mistral" || liquid {
            1e-5
        } else {
            1e-6
        }),
    };

    let intermediate_size = if liquid && raw.block_auto_adjust_ff_dim {
        let shrunk = ((2usize.saturating_mul(raw.intermediate_size)) / 3) as f64
            * raw.block_ffn_dim_multiplier.unwrap_or(1.0);
        let mult = raw.block_multiple_of.unwrap_or(256).max(1);
        (shrunk as usize).div_ceil(mult) * mult
    } else {
        raw.intermediate_size
    };

    let hybrid = if liquid {
        let arch_family = match family {
            "lfm2" => ArchitectureFamily::Lfm2,
            "lfm2_moe" => ArchitectureFamily::Lfm2Moe,
            "lfm3" => ArchitectureFamily::Lfm3,
            _ => unreachable!(),
        };
        let raw_types = raw.layer_types.as_ref().ok_or_else(|| {
            invalid("Liquid lfm2/lfm2_moe/lfm3 models require explicit layer_types")
        })?;
        if raw_types.len() != raw.num_hidden_layers {
            return Err(invalid("layer_types length must equal num_hidden_layers"));
        }
        let mut parsed_types = Vec::with_capacity(raw_types.len());
        for kind in raw_types {
            match kind.as_str() {
                "conv" => parsed_types.push(LayerKind::Conv),
                "full_attention" => parsed_types.push(LayerKind::FullAttention),
                "sliding_attention" if family == "lfm3" => {
                    parsed_types.push(LayerKind::SlidingAttention);
                }
                _ => {
                    return Err(invalid(format!(
                        "unsupported layer_type {kind:?} for {family}"
                    )));
                }
            }
        }
        let conv_l_cache = raw
            .conv_l_cache
            .unwrap_or(if family == "lfm3" { 7 } else { 3 });
        let sw = if parsed_types.contains(&LayerKind::SlidingAttention) {
            raw.sliding_window
        } else {
            None
        };
        Some(HybridConfig {
            family: arch_family,
            layer_types: parsed_types,
            conv_l_cache,
            conv_bias: raw.conv_bias,
            sliding_window: sw,
            use_sandwich_norm: raw.use_sandwich_norm,
            full_attn_partial_rotary_factor: full_partial_rotary,
            sliding_attn_rope_theta: sliding_theta,
            has_attn_output_gate: family == "lfm3",
            num_dense_layers: if family == "lfm2_moe" {
                raw.num_dense_layers.unwrap_or(2)
            } else {
                raw.num_hidden_layers
            },
            num_experts: raw.num_experts.unwrap_or(0),
            num_experts_per_tok: raw.num_experts_per_tok.unwrap_or(0),
            moe_intermediate_size: raw.moe_intermediate_size.unwrap_or(0),
            norm_topk_prob: raw.norm_topk_prob,
            routed_scaling_factor: raw.routed_scaling_factor.unwrap_or(1.0),
            use_expert_bias: raw.use_expert_bias,
            vision: None,
            gemma4: None,
        })
    } else {
        None
    };

    let eos_token_ids = parse_eos_token_ids(raw.extra.get("eos_token_id"), "eos_token_id")?;

    let cfg = TransformerConfig {
        vocab_size: raw.vocab_size,
        hidden_size: raw.hidden_size,
        intermediate_size,
        num_layers: raw.num_hidden_layers,
        num_heads: raw.num_attention_heads,
        num_kv_heads: match raw.num_key_value_heads {
            KvHeads::Missing if family == "qwen2" => 32,
            KvHeads::Missing | KvHeads::Provided(None) => raw.num_attention_heads,
            KvHeads::Provided(Some(heads)) => heads,
        },
        head_dim: raw
            .head_dim
            .filter(|_| matches!(family, "qwen3" | "mistral" | "lfm3" | "lfm2" | "lfm2_moe"))
            .filter(|&hd| hd.saturating_mul(raw.num_attention_heads) != raw.hidden_size),
        rms_norm_eps,
        rope_theta: theta.unwrap_or(if liquid { 1_000_000.0 } else { 10_000.0 }),
        rope_scaling,
        max_seq_len: raw.max_position_embeddings.unwrap_or(match family {
            "qwen2" | "mistral" => 32768,
            "qwen3" => 40960,
            "lfm2" | "lfm2_moe" | "lfm3" => 128000,
            _ => 2048,
        }),
        tie_word_embeddings: raw.tie_word_embeddings || raw.tie_embedding,
        eos_token_ids,
        hybrid,
    };
    cfg.validate()?;
    if !matches!(family, "qwen3" | "mistral" | "lfm3" | "lfm2" | "lfm2_moe")
        && raw.head_dim.is_some_and(|dim| dim != cfg.head_dim())
    {
        return Err(invalid(
            "head_dim must match hidden_size / num_attention_heads (full-head RoPE)",
        ));
    }
    if raw.rotary_dim.is_some_and(|dim| dim != cfg.head_dim()) {
        return Err(invalid("rotary_dim must match head_dim (full-head RoPE)"));
    }
    if !liquid {
        if let Some(types) = raw.layer_types {
            if types.len() != cfg.num_layers || types.iter().any(|kind| kind != "full_attention") {
                return Err(invalid(
                    "layer_types must contain one full_attention entry per layer; sliding/hybrid attention is unsupported",
                ));
            }
        } else if (family == "mistral" && raw.sliding_window.is_some())
            || (raw.use_sliding_window
                && raw.sliding_window.is_some()
                && raw.max_window_layers.unwrap_or(28) < cfg.num_layers)
        {
            return Err(invalid("active sliding-window attention is unsupported"));
        }
    }
    Ok(cfg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lfm3_vl_config_admits_vision_and_language_backbones() {
        let raw = r#"{
          "architectures": ["Lfm3VlForConditionalGeneration"],
          "model_type": "lfm3_vl",
          "downsample_factor": 2,
          "image_token_id": 125030,
          "vision_start_token_id": 125009,
          "vision_end_token_id": 125010,
          "projector_bias": true,
          "projector_hidden_act": "gelu",
          "projector_hidden_size": 4096,
          "projector_layer_norm_eps": 1e-6,
          "tie_word_embeddings": true,
          "text_config": {
            "model_type": "lfm3",
            "vocab_size": 128000,
            "hidden_size": 2048,
            "intermediate_size": 7680,
            "num_hidden_layers": 2,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "conv_L_cache": 7,
            "conv_bias": false,
            "layer_types": ["conv", "full_attention"],
            "norm_eps": 1e-5,
            "max_position_embeddings": 128000,
            "use_sandwich_norm": true,
            "rope_parameters": {
              "full_attention": {"rope_type": "default", "rope_theta": 1000000.0, "partial_rotary_factor": 0.5}
            }
          },
          "vision_config": {
            "model_type": "lfm3_vl_vision",
            "hidden_size": 1024,
            "intermediate_size": 2560,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "layer_types": ["conv", "full_attention"],
            "patch_size": 16,
            "temporal_patch_size": 2,
            "in_channels": 3,
            "spatial_merge_size": 2,
            "conv_kernel_size": 3,
            "norm_eps": 1e-5,
            "rope_parameters": {"rope_type": "axial", "rope_theta": 1000000.0}
          }
        }"#;
        let cfg = parse(raw.as_bytes()).expect("lfm3_vl config should admit");
        assert_eq!(cfg.family(), ArchitectureFamily::Lfm3);
        assert_eq!(cfg.text_model_prefix(), "model.language_model");
        let vc = cfg.vision().expect("vision config must attach");
        assert_eq!(vc.image_token_id, 125030);
        assert_eq!(vc.patch_dim(), 3 * 2 * 16 * 16);
    }

    #[test]
    fn gemma4_configs_admit_e2b_12b_and_26b_moe_and_reject_unknown_controls() {
        let e2b = r#"{
          "architectures": ["Gemma4ForConditionalGeneration"],
          "model_type": "gemma4",
          "dtype": "bfloat16",
          "tie_word_embeddings": true,
          "audio_config": {"model_type": "gemma4_audio"},
          "vision_config": {"model_type": "gemma4_vision"},
          "image_token_id": 258880,
          "audio_token_id": 258881,
          "text_config": {
            "model_type": "gemma4_text",
            "vocab_size": 262144,
            "hidden_size": 1536,
            "intermediate_size": 6144,
            "num_hidden_layers": 6,
            "num_attention_heads": 8,
            "num_key_value_heads": 1,
            "head_dim": 256,
            "global_head_dim": 512,
            "num_global_key_value_heads": null,
            "attention_k_eq_v": false,
            "hidden_activation": "gelu_pytorch_tanh",
            "final_logit_softcapping": 30.0,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 131072,
            "sliding_window": 512,
            "num_kv_shared_layers": 2,
            "use_double_wide_mlp": true,
            "hidden_size_per_layer_input": 256,
            "vocab_size_per_layer_input": 262144,
            "layer_types": [
              "sliding_attention", "sliding_attention", "sliding_attention",
              "full_attention", "sliding_attention", "full_attention"
            ],
            "rope_parameters": {
              "full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25},
              "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0}
            }
          }
        }"#;
        let cfg = parse(e2b.as_bytes()).expect("gemma4 E2B config should admit");
        assert_eq!(cfg.family(), ArchitectureFamily::Gemma4);
        assert_eq!(cfg.text_model_prefix(), "model.language_model");
        assert_eq!(cfg.effective_head_dim(0), 256);
        assert_eq!(cfg.effective_head_dim(3), 512);
        assert!(cfg.is_kv_shared_layer(4));
        assert!(cfg.is_kv_shared_layer(5));
        assert!(!cfg.is_kv_shared_layer(3));
        assert_eq!(cfg.gemma4().unwrap().hidden_size_per_layer_input, 256);

        let moe_26b = r#"{
          "architectures": ["Gemma4ForConditionalGeneration"],
          "model_type": "gemma4",
          "tie_word_embeddings": true,
          "text_config": {
            "model_type": "gemma4_text",
            "vocab_size": 262144,
            "hidden_size": 2816,
            "intermediate_size": 2112,
            "moe_intermediate_size": 704,
            "enable_moe_block": true,
            "num_experts": 128,
            "top_k_experts": 8,
            "num_hidden_layers": 2,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "num_global_key_value_heads": 2,
            "attention_k_eq_v": true,
            "head_dim": 256,
            "global_head_dim": 512,
            "hidden_activation": "gelu_pytorch_tanh",
            "final_logit_softcapping": 30.0,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 262144,
            "sliding_window": 1024,
            "layer_types": ["sliding_attention", "full_attention"],
            "rope_parameters": {
              "full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25},
              "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0}
            }
          }
        }"#;
        let mcfg = parse(moe_26b.as_bytes()).expect("gemma4 26B-A4B config should admit");
        assert_eq!(mcfg.family(), ArchitectureFamily::Gemma4);
        assert_eq!(mcfg.effective_num_kv_heads(0), 8);
        assert_eq!(mcfg.effective_num_kv_heads(1), 2);
        assert!(mcfg.gemma4().unwrap().enable_moe_block);

        let bad_act = e2b.replace("gelu_pytorch_tanh", "unknown_act");
        assert!(parse(bad_act.as_bytes()).is_err());

        let bad_extra = e2b.replace(
            "\"use_double_wide_mlp\": true",
            "\"use_double_wide_mlp\": true, \"mystery_control\": 7",
        );
        assert!(parse(bad_extra.as_bytes()).is_err());
    }
}

#[derive(Deserialize)]
struct Gemma4TopHfConfig {
    model_type: Option<String>,
    architectures: Option<Vec<String>>,
    text_config: Value,
    #[serde(default)]
    tie_word_embeddings: Option<bool>,
    #[serde(flatten, deserialize_with = "unique_extra")]
    extra: BTreeMap<String, Value>,
}

#[derive(Deserialize)]
struct Gemma4TextHfConfig {
    model_type: Option<String>,
    architectures: Option<Vec<String>>,
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    global_head_dim: usize,
    num_global_key_value_heads: Option<usize>,
    #[serde(default)]
    attention_k_eq_v: bool,
    hidden_activation: Option<String>,
    final_logit_softcapping: Option<f64>,
    rms_norm_eps: Option<f64>,
    max_position_embeddings: Option<usize>,
    sliding_window: Option<usize>,
    layer_types: Option<Vec<String>>,
    #[serde(default)]
    tie_word_embeddings: Option<bool>,
    #[serde(default)]
    num_kv_shared_layers: usize,
    #[serde(default)]
    use_double_wide_mlp: bool,
    #[serde(default)]
    hidden_size_per_layer_input: usize,
    #[serde(default)]
    vocab_size_per_layer_input: usize,
    #[serde(default)]
    enable_moe_block: bool,
    num_experts: Option<usize>,
    top_k_experts: Option<usize>,
    moe_intermediate_size: Option<usize>,
    expert_intermediate_size: Option<usize>,
    #[serde(default)]
    attention_bias: bool,
    rope_theta: Option<f64>,
    rope_parameters: Option<RopeParametersField>,
    #[serde(flatten, deserialize_with = "unique_extra")]
    extra: BTreeMap<String, Value>,
}

fn parse_gemma4_top(bytes: &[u8]) -> Result<TransformerConfig, RuntimeError> {
    let top: Gemma4TopHfConfig = serde_json::from_slice(bytes)
        .map_err(|e| invalid(format!("gemma4 config parse error: {e}")))?;
    if top
        .model_type
        .as_deref()
        .is_some_and(|m| !matches!(m, "gemma4" | "gemma4_unified"))
    {
        return Err(invalid("conflicting gemma4 top-level model_type"));
    }
    if let Some(archs) = &top.architectures
        && archs.as_slice() != ["Gemma4ForConditionalGeneration"]
    {
        return Err(invalid("unsupported gemma4 architectures list"));
    }
    for key in top.extra.keys() {
        match key.as_str() {
            "dtype"
            | "torch_dtype"
            | "initializer_range"
            | "transformers_version"
            | "_name_or_path"
            | "name_or_path"
            | "_commit_hash"
            | "use_cache"
            | "bos_token_id"
            | "eos_token_id"
            | "pad_token_id"
            | "image_token_id"
            | "audio_token_id"
            | "video_token_id"
            | "boi_token_id"
            | "eoi_token_id"
            | "boa_token_id"
            | "eoa_token_id"
            | "eoa_token_index"
            | "vision_soft_tokens_per_image"
            | "vision_config"
            | "audio_config" => {}
            _ => {
                return Err(invalid(format!(
                    "unrecognized gemma4 top-level config field {key:?}; execution semantics unverified"
                )));
            }
        }
    }
    let top_eos = parse_eos_token_ids(top.extra.get("eos_token_id"), "gemma4.eos_token_id")?;
    let mut cfg = parse_gemma4_text_value(
        top.text_config,
        top.tie_word_embeddings.unwrap_or(true),
        true,
    )?;
    let mut merged_eos = top_eos;
    merge_eos_ids(&mut merged_eos, std::mem::take(&mut cfg.eos_token_ids));
    cfg.eos_token_ids = merged_eos;
    Ok(cfg)
}

fn validate_gemma4_rope(
    rp: &RopeConfig,
    name: &str,
    allow_proportional: bool,
) -> Result<(Option<f64>, Option<f64>), RuntimeError> {
    if let (Some(a), Some(b)) = (&rp.legacy_type, &rp.rope_type)
        && a != b
    {
        return Err(invalid(format!("conflicting {name} type and rope_type")));
    }
    let kind = rp
        .rope_type
        .as_deref()
        .or(rp.legacy_type.as_deref())
        .unwrap_or("default");
    if kind != "default" && !(allow_proportional && kind == "proportional") {
        return Err(invalid(format!(
            "unsupported active {name} rope_type {kind:?}"
        )));
    }
    for (k, v) in [
        ("factor", rp.factor),
        ("attention_factor", rp.attention_factor),
    ] {
        if let Some(val) = v {
            require_unit(val, &format!("{name}.{k}"))?;
        }
    }
    if let Some(p) = rp.partial_rotary_factor
        && (!p.is_finite() || p <= 0.0 || p > 1.0)
    {
        return Err(invalid(format!(
            "{name}.partial_rotary_factor must be in (0, 1]"
        )));
    }
    if let Some(key) = rp.extra.keys().next() {
        return Err(invalid(format!("unsupported RoPE parameter {name}.{key}")));
    }
    Ok((rp.rope_theta, rp.partial_rotary_factor))
}

fn parse_gemma4_text_value(
    value: Value,
    top_tie: bool,
    use_multimodal_prefix: bool,
) -> Result<TransformerConfig, RuntimeError> {
    let raw: Gemma4TextHfConfig = serde_json::from_value(value)
        .map_err(|e| invalid(format!("gemma4 text_config parse error: {e}")))?;
    if let Some(mt) = raw.model_type.as_deref()
        && !matches!(mt, "gemma4_text" | "gemma4_unified_text")
    {
        return Err(invalid(format!(
            "unsupported gemma4 text model_type {mt:?}"
        )));
    }
    if let Some(archs) = &raw.architectures
        && !archs.is_empty()
        && archs.as_slice() != ["Gemma4ForCausalLM"]
    {
        return Err(invalid("unsupported gemma4 text architectures list"));
    }
    if raw.attention_bias {
        return Err(invalid("gemma4 attention_bias is unsupported"));
    }
    if raw
        .hidden_activation
        .as_deref()
        .is_some_and(|act| !matches!(act, "gelu_pytorch_tanh" | "gelu"))
    {
        return Err(invalid(format!(
            "unsupported gemma4 hidden_activation {:?}; expected gelu_pytorch_tanh",
            raw.hidden_activation
        )));
    }
    for (key, val) in &raw.extra {
        match key.as_str() {
            "dtype"
            | "torch_dtype"
            | "initializer_range"
            | "transformers_version"
            | "_name_or_path"
            | "name_or_path"
            | "_commit_hash"
            | "use_cache"
            | "bos_token_id"
            | "eos_token_id"
            | "pad_token_id" => {}
            "attention_dropout" => {
                if !val.is_null() && !(0.0..=1.0).contains(&number(val, key)?) {
                    return Err(invalid("attention_dropout must be in [0, 1]"));
                }
            }
            "use_bidirectional_attention" => {
                if !val.is_null() && val.as_str() == Some("all") {
                    return Err(invalid(
                        "bidirectional full-sequence text attention is unsupported for causal decoding",
                    ));
                }
            }
            _ => {
                return Err(invalid(format!(
                    "unrecognized gemma4 text_config field {key:?}; execution semantics unverified"
                )));
            }
        }
    }

    let raw_types = raw
        .layer_types
        .as_deref()
        .ok_or_else(|| invalid("gemma4 text_config requires explicit layer_types"))?;
    if raw_types.len() != raw.num_hidden_layers {
        return Err(invalid(
            "gemma4 layer_types length must equal num_hidden_layers",
        ));
    }
    let mut layer_types = Vec::with_capacity(raw_types.len());
    for lt in raw_types {
        match lt.as_str() {
            "sliding_attention" => layer_types.push(LayerKind::SlidingAttention),
            "full_attention" => layer_types.push(LayerKind::FullAttention),
            _ => return Err(invalid(format!("unsupported gemma4 layer_type {lt:?}"))),
        }
    }

    let mut full_theta = raw.rope_theta;
    let mut sliding_theta = raw.rope_theta;
    let mut full_partial = None;
    match &raw.rope_parameters {
        Some(RopeParametersField::Flat(rp)) => {
            let (t, p) = validate_gemma4_rope(rp, "rope_parameters", true)?;
            if t.is_some() {
                full_theta = t;
                sliding_theta = t;
            }
            full_partial = p;
        }
        Some(RopeParametersField::PerLayer(map)) => {
            for (k, v) in map {
                match k.as_str() {
                    "full_attention" => {
                        let (t, p) =
                            validate_gemma4_rope(v, "rope_parameters.full_attention", true)?;
                        if t.is_some() {
                            full_theta = t;
                        }
                        full_partial = p;
                    }
                    "sliding_attention" => {
                        let (t, _) =
                            validate_gemma4_rope(v, "rope_parameters.sliding_attention", false)?;
                        if t.is_some() {
                            sliding_theta = t;
                        }
                    }
                    _ => {
                        return Err(invalid(format!(
                            "unsupported gemma4 rope_parameters key {k:?}"
                        )));
                    }
                }
            }
        }
        None => {}
    }

    let full_theta = full_theta.unwrap_or(1_000_000.0);
    let sliding_theta = sliding_theta.unwrap_or(10_000.0);
    let moe_inter = raw
        .moe_intermediate_size
        .or(raw.expert_intermediate_size)
        .unwrap_or(0);
    let g4 = Gemma4Config {
        global_head_dim: raw.global_head_dim,
        num_global_kv_heads: raw.num_global_key_value_heads,
        attention_k_eq_v: raw.attention_k_eq_v,
        num_kv_shared_layers: raw.num_kv_shared_layers,
        use_double_wide_mlp: raw.use_double_wide_mlp,
        hidden_size_per_layer_input: raw.hidden_size_per_layer_input,
        vocab_size_per_layer_input: raw.vocab_size_per_layer_input,
        final_logit_softcapping: raw.final_logit_softcapping,
        full_attn_rope_theta: full_theta,
        full_attn_partial_rotary_factor: full_partial,
        sliding_attn_rope_theta: sliding_theta,
        enable_moe_block: raw.enable_moe_block,
        use_multimodal_prefix,
    };

    let eos_token_ids = parse_eos_token_ids(
        raw.extra.get("eos_token_id"),
        "gemma4.text_config.eos_token_id",
    )?;

    let cfg = TransformerConfig {
        vocab_size: raw.vocab_size,
        hidden_size: raw.hidden_size,
        intermediate_size: raw.intermediate_size,
        num_layers: raw.num_hidden_layers,
        num_heads: raw.num_attention_heads,
        num_kv_heads: raw.num_key_value_heads,
        head_dim: Some(raw.head_dim),
        rms_norm_eps: raw.rms_norm_eps.unwrap_or(1e-6),
        rope_theta: full_theta,
        rope_scaling: None,
        max_seq_len: raw.max_position_embeddings.unwrap_or(131_072),
        tie_word_embeddings: raw.tie_word_embeddings.unwrap_or(top_tie),
        eos_token_ids,
        hybrid: Some(HybridConfig {
            family: ArchitectureFamily::Gemma4,
            layer_types,
            conv_l_cache: 0,
            conv_bias: false,
            sliding_window: raw.sliding_window,
            use_sandwich_norm: false,
            full_attn_partial_rotary_factor: full_partial,
            sliding_attn_rope_theta: Some(sliding_theta),
            has_attn_output_gate: false,
            num_dense_layers: if raw.enable_moe_block {
                0
            } else {
                raw.num_hidden_layers
            },
            num_experts: if raw.enable_moe_block {
                raw.num_experts.unwrap_or(0)
            } else {
                0
            },
            num_experts_per_tok: if raw.enable_moe_block {
                raw.top_k_experts.unwrap_or(0)
            } else {
                0
            },
            moe_intermediate_size: if raw.enable_moe_block { moe_inter } else { 0 },
            norm_topk_prob: true,
            routed_scaling_factor: 1.0,
            use_expert_bias: false,
            vision: None,
            gemma4: Some(g4),
        }),
    };
    cfg.validate()?;
    Ok(cfg)
}
