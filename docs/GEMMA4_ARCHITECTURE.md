# Gemma 4 Architecture Specification & QML Support Matrix

> **Scope Notice:** QML (`v0.12.2 | REFRACTION`) implements pure-Rust text-decoder architecture inspection, admission, compression, calibration, and native execution (CPU, `GpuHybrid`, and dense/PLE/KV-shared `GpuFull`) for Google's Gemma 4 (`model_type: "gemma4"` / `"gemma4_unified"`) family under Apache-2.0. Audio encoders (`audio_tower`) and vision encoders (`vision_tower`) remain architectural audit / deferred multimodal stages and are explicitly separated from validated text execution.

## 1. Official Google Gemma 4 Model Inventory

Verified directly against Hugging Face `google/gemma-4-*` `config.json` manifests (Apache-2.0):

| Variant | Hugging Face ID | `model_type` | `layers` | `hidden` | `intermediate` | Sliding `head_dim` / KV | Full `head_dim` / KV | `attention_k_eq_v` | PLE (`d_ple`) | `kv_shared` | `double_wide_mlp` | MoE (`experts` / `top_k`) |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|
| **E2B** | `google/gemma-4-E2B-it` | `gemma4` | 35 | 1536 | 6144 | 256 / 1 KV | 512 / 1 KV | `false` | 256 | 20 | `true` | None |
| **E4B** | `google/gemma-4-E4B-it` | `gemma4` | 42 | 2560 | 10240 | 256 / 2 KV | 512 / 2 KV | `false` | 256 | 18 | `false` | None |
| **12B Unified** | `google/gemma-4-12B-it` | `gemma4_unified` | 48 | 3840 | 15360 | 256 / 8 KV | 512 / 1 KV | `true` | 0 | 0 | `false` | None |
| **26B-A4B MoE** | `google/gemma-4-26B-A4B-it` | `gemma4` | 30 | 2816 | 2112 | 256 / 8 KV | 512 / 2 KV | `true` | 0 | 0 | `false` | 128 / 8 (`moe_inter = 704`) |
| **31B Dense** | `google/gemma-4-31B-it` | `gemma4` | 60 | 5376 | 21504 | 256 / 16 KV | 512 / 4 KV | `true` | 0 | 0 | `false` | None |

Common invariants across all five Gemma 4 text backbones:

- **Vocabulary & Embedding:** `vocab_size = 262,144`, `tie_word_embeddings = true`, embedding scaled by $\sqrt{d_{\text{model}}}$ (`hidden_size**0.5`).
- **Normalization:** `Gemma4RMSNorm` (`rms_norm_eps = 1e-6`), with `q_norm` and `k_norm` on attention heads, and a scaleless `v_norm` (`with_scale = false`) on value states. Four-norm decoder sandwich: `input_layernorm`, `post_attention_layernorm`, `pre_feedforward_layernorm`, `post_feedforward_layernorm`.
- **Attention Scaling & Masking:** Fixed `scaling = 1.0` (owing to QK-RMSNorm bounding head norms), alternating sliding-window local attention (`sliding_window = 512` on E2B/E4B or `1024` on 12B/26B/31B) with `full_attention` every 5 layers (E2B) or 6 layers (E4B/12B/26B/31B).
- **Positional Encoding:** Per-layer-type RoPE (`rope_parameters`):
  - `sliding_attention`: standard full-head RoPE with `rope_theta = 10_000.0`.
  - `full_attention`: proportional RoPE (`rope_type = "proportional"`, `partial_rotary_factor = 0.25`, `rope_theta = 1_000_000.0`), rotating `rope_angles = floor(0.25 * head_dim / 2)` pairs with `theta^(2i / head_dim)` and leaving remaining dimensions unrotated (`NoPE`).
- **Activation & Logits:** `gelu_pytorch_tanh` GeGLU (`gate_proj`, `up_proj`, `down_proj`), learnable `layer_scalar` (`[1]`) residual multiplier per decoder block, and `final_logit_softcapping = 30.0` (`30.0 * tanh(logits / 30.0)`).

## 2. Distinctive Architectural Mechanisms

### 2.1 Per-Layer Embeddings (PLE — E2B & E4B)
When `hidden_size_per_layer_input > 0`:
1. Token IDs are looked up in `model.language_model.embed_tokens_per_layer.weight` (`[vocab, num_layers * d_ple]`) and scaled by $\sqrt{d_{\text{ple}}}$.
2. Hidden token embeddings $e \in \mathbb{R}^{d_{\text{model}}}$ are projected through `per_layer_model_projection` (`d_model -> num_layers * d_ple`), scaled by $d_{\text{model}}^{-1/2}$, reshaped to `[num_layers, d_ple]`, and normalized via `per_layer_projection_norm`.
3. Combined per-layer inputs are blended by $2^{-1/2}$: $p^{(\ell)} = \frac{1}{\sqrt{2}} (\text{proj}^{(\ell)} + \text{tok}^{(\ell)})$.
4. Inside decoder layer $\ell$, after FFN residual:
   $$h \leftarrow h + \text{post\_per\_layer\_input\_norm}\!\left(W_{\text{pl\_proj}}^{(\ell)} \left(\text{GeLU}_{\tanh}(W_{\text{pl\_gate}}^{(\ell)} h) \odot p^{(\ell)}\right)\right)$$
5. Finally $h \leftarrow \text{layer\_scalar}^{(\ell)} \cdot h$.

### 2.2 Attention Key=Value Optimization & Shared KV Layers
- **Key-Equals-Value (`attention_k_eq_v = true` on `full_attention`):** On `12B`, `26B-A4B`, and `31B`, full-attention layers omit `v_proj.weight` and derive normalized value states directly from pre-norm raw `k_proj` projections via scaleless `v_norm(k_raw)` while normalizing `k_norm(k_raw)` + RoPE separately for keys. Also `full_attention` overrides KV heads to `num_global_key_value_heads` only when `attention_k_eq_v` is active.
- **KV Sharing (`num_kv_shared_layers > 0` on E2B & E4B):** The final `num_kv_shared_layers` decoder blocks omit `k_proj`, `v_proj`, `k_norm`, and `v_norm` and reuse `(key_states, value_states)` produced by the last non-shared layer matching their `layer_type`. Notice `use_double_wide_mlp` doubles dense MLP `intermediate_size` specifically on `"reuse"` KV-shared layers (`20..34` on E2B).

### 2.3 Sparse MoE Parallel Branch (`26B-A4B`)
On `enable_moe_block = true`, `hidden_states` feeds BOTH the dense MLP (`post_feedforward_layernorm_1`) AND the parallel sparse MoE branch (`residual -> router -> top_k=8 softmax normalized * per_expert_scale`), where `router` applies scaleless `RMSNorm(hidden_states) * router.scale * hidden_size^-0.5` before `router.proj`, and `experts` uses fused `gate_up_proj` (`[E, 2*d_moe, d_model]`) + `down_proj` (`[E, d_model, d_moe]`) weighted summed through `pre_feedforward_layernorm_2` / `post_feedforward_layernorm_2` and added to the dense branch.

### 2.4 Tokenizer & Chat Template
Gemma 4 `tokenizer.json` uses a `BPE` model (`262,144` vocab, `514,639` merges) with SentencePiece-style whitespace normalization (`" "` → `"▁"`), `Split(" ", MergedWithPrevious)` pre-tokenization, `ByteFallback` (`<0xXX>`), multi-EOS termination (`config.json` `[1, 106]`, `generation_config.json` `[1, 106, 50]` across `<eos>` and `<turn|>`), and turn/channel control tokens (`<bos>`, `<eos>`, `<|turn>`, `<turn|>`, `<|think|>`, `<|channel>`, `<channel|>` where thinking emits `<|channel>thought\n...\n<channel|>`).

## 3. QML v0.12.2 Support Matrix

| Capability | Text Backbone (`E2B`, `E4B`, `12B`, `26B-A4B`, `31B`) | Vision (`vision_tower`) | Audio (`audio_tower`) |
|---|---|---|---|
| Safetensors / Sharded Inspection | Supported | Metadata Only | Metadata Only |
| Config Admission (`admission.rs`) | Native Admitted (text-config parsing) | Explicit Metadata Ignored / Text-Only | Explicit Metadata Ignored / Text-Only |
| Tensor Role Classification (`qml-scope`) | Native (`per_layer_*`, `router.*`, `experts.*`, `layer_scalar`) | Classified `Other` | Classified `Other` |
| Tokenizer & Chat Template (`qml-tokenizer`) | Native (`Metaspace`/`ByteFallback` + `<\|turn>`/`<turn\|>` + `<\|think\|>` + `<\|channel>thought...<channel\|>` + multi-EOS `[<turn\|>, <eos>]`) | Image token IDs reserved | Audio token IDs reserved |
| Protected Control Weights (`is_protected_control_weight`) | Protected (`Norm`, `Bias`, `MoeRouter`, `LayerScalar`, `PerLayerScale`) | — | — |
| Native Execution (`Cpu` / `GpuHybrid` / `GpuFull`) | `GpuFull` (`Fp32`/`Int8` KV, `head_dim <= 512`) for Dense/PLE/KV-shared (`E2B`, `E4B`, `12B`, `31B`); `GpuHybrid` + `Cpu` for `26B-A4B` MoE | Unsupported (explicit diagnostic) | Unsupported (explicit diagnostic) |
| Compression (`INT3`, `QMR`, `MAP-B`) | Text linear projections & PLE projections | Preserved/Excluded from text runtime | Preserved/Excluded from text runtime |

Hardware safety on an 8 GiB VRAM laptop (RTX 4070 + 32 GiB RAM):
- **Recommended validation & text target:** `google/gemma-4-E2B-it` (`~9.54 GiB` full multimodal Safetensors) or text-only synthetic/compressed bundles; `31B` (~60+ GiB BF16) and `26B-A4B` (~50+ GiB BF16) exceed single-laptop full BF16 VRAM and require bounded streaming / disk-backed QMF compression or explicit host memory preflight before loading.
- **`v0.12.2 | REFRACTION` Native `GpuFull` Verification:** Synthetic HF-matching fixtures establish `<= 3.36e-6` max (`<= 4.26e-7` mean) `CPU Fp64` vs `GpuFull Fp32 KV` parity across E2B (PLE + KV-share + double-wide MLP), 12B (`k_eq_v` + global KV), and `head_dim = 256/512` sliding-window eviction, while per-head symmetric `Int8 KV` tracks CPU `Int8` quantization variance (`0.3023` max / `0.0376` mean vs CPU's `0.2633` max / `0.0292` mean at `head_dim = 512`, `attn_scale = 1.0`).
