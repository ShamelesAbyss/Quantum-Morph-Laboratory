# PROJECT CHIMERA — LiquidAI Architecture Reconnaissance & Runtime Specification

**Milestone:** v0.9.0 (`PROJECT CHIMERA | Hybrid Intelligence`)  
**Upstream Catalog:** [`huggingface.co/LiquidAI`](https://huggingface.co/LiquidAI)  
**Machine-Readable Inventory:** [recon.json](../experiments/chimera-v0.9.0/recon.json)

---

## 1. Licensing & Redistribution Governance

All 10 inspected LiquidAI targets (`LFM2.5-350M`, `LFM3-1.7B`, `LFM2.5-8B-A1B`, `LFM2.5-24B-A2B`, `LFM3-VL-2B`, `LFM3-Audio-2B`, `LFM3-Omni-2B`, `LFM3-1.7B-Base`, `d1-2B`, `d1-Omni-2B`) are **ungated** and released under **`LFM Open License v1.0`** (`license: other`, `license_name: lfm1.0`).

Key redistribution obligations (Section 4 & Section 5):
1. Compressed QMF artifacts are **Derivative Works** under Section 1 & Section 2.
2. Every redistributed repository MUST include the exact verbatim upstream `LICENSE` file (`LFM Open License v1.0`).
3. Every redistributed repository MUST carry prominent notices stating that the artifact is a modified QMF compressed conversion, retain all upstream attribution, and **must NEVER be labeled `mit` or `apache-2.0`** in Hugging Face metadata or model cards.
4. Commercial Use is subject to the $10M annual revenue threshold in Section 5 unless qualifying under Section 5(c).

---

## 2. Target Inventory & Compatibility Matrix

| Target Model | Pinned Revision (SHA) | Architecture / `model_type` | Safetensors Size | Params (Total / Active) | Native Q-Core Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `LiquidAI/LFM2.5-350M` | `9921cd4d82c0e3986887aa4b376f9446729ef8a3` | `Lfm2ForCausalLM` (`lfm2`) | 0.660 GiB | ~354M / 354M | **Target — Hybrid LFM2 (Milestone 2)** |
| `LiquidAI/LFM3-1.7B` | `f382538cba9c99c6706a608e91c567c7b530b751` | `Lfm3ForCausalLM` (`lfm3`) | 3.220 GiB | ~1.73B / 1.73B | **Target — Hybrid LFM3 (Milestone 2)** |
| `LiquidAI/LFM2.5-8B-A1B` | `dd83f5cb02aa2938b66bba9a9998d38d0517c1f3` | `Lfm2MoeForCausalLM` (`lfm2_moe`) | 15.773 GiB | ~8.47B / ~1.5B | **Target — Sparse MoE Hybrid (Milestone 3)** |
| `LiquidAI/LFM2.5-24B-A2B` | `3dc4cd09c9a2a99e1e819693e79d3aba5e9bb4f2` | `Lfm2MoeForCausalLM` (`lfm2_moe`) | 44.651 GiB | ~24B / ~2.3B | **Flagship — Sparse MoE Hybrid (Milestone 3)** |
| `LiquidAI/LFM3-VL-2B` | `2c4698d322e04fd09df81e41d9a21dbe88b438ea` | `Lfm3VlForConditionalGeneration` (`lfm3_vl`) | 3.573 GiB | ~1.92B | **Target — Native Vision-Language (Milestone 4)** |
| `LiquidAI/LFM3-Audio-2B` | `58b8831d765fdb2e68e67595b0ff638616c7f8ce` | `Lfm3AudioForConditionalGeneration` (`lfm3_audio`) | 3.867 GiB | ~2.08B | **Audit / End-to-End Scope Check (Milestone 4)** |
| `LiquidAI/LFM3-Omni-2B` | `8a1db8d1217a2d50931d2b2e65038c9b362e2a83` | `Lfm3OmniForConditionalGeneration` (`lfm3_omni`) | 4.173 GiB | ~2.24B | **Audit / End-to-End Scope Check (Milestone 4)** |

---

## 3. Exact Mathematical Specification Verified Against Upstream Reference Code

### 3.1 LFM2 / LFM2-MoE Hybrid Operator Schedule (`lfm2`, `lfm2_moe`)
- **Layer Schedule:** Explicit `layer_types: Vec<String>` containing `"conv"` and `"full_attention"`.
  - `LFM2.5-350M`: 16 layers (`10 conv`, `6 full_attention` at indices `[2, 5, 8, 10, 12, 14]`), `hidden_size=1024`, `block_auto_adjust_ff_dim=true` adjusting `intermediate_size=6656` -> `(((int(2 * 6656 / 3) + 255) // 256) * 256) = 4608`.
  - `LFM2.5-8B-A1B`: 24 layers (`18 conv`, `6 full_attention`), `num_dense_layers=2` (`intermediate_size=7168`), 22 MoE layers (`32` experts, `top_k=4`, `moe_intermediate_size=1792`), `rope_theta=5_000_000`.
  - `LFM2.5-24B-A2B`: 40 layers (`30 conv`, `10 full_attention`), `num_dense_layers=2` (`intermediate_size=11776`), 38 MoE layers (`64` experts, `top_k=4`, `moe_intermediate_size=1536`), `rope_theta=10_000_000`, `max_position_embeddings=131072`.
- **Gated Short Convolution (`Lfm2ShortConv`, `conv_L_cache = 3`):**
  1. `h_norm = operator_norm(h)`
  2. `[B, C, x] = split_3(in_proj(h_norm))` where `in_proj: D -> 3*D` (`[3072, 1024]` or `[6144, 2048]`, `conv_bias=false`).
  3. `u = B * x` (elementwise Hadamard gate pre-conv).
  4. Maintain rolling causal state `conv_state[d, 0..K]` (`K = conv_L_cache`), shift left by 1, insert `u[d]` at slot `K - 1`, and compute causal depthwise convolution:
     `conv_out[d] = sum_{k=0..K-1} conv_state[d, k] * conv_weight[d, 0, k]` (plus optional `conv.bias`).
  5. `y = C * conv_out`, then `out_proj(y)`, residual add.
- **Attention (`Lfm2Attention`):**
  - `q_proj`, `k_proj`, `v_proj`, **`out_proj`** (note LFM2 names output projection `out_proj` rather than `o_proj`).
  - Per-head RMSNorm BEFORE RoPE: **`q_layernorm`**, **`k_layernorm`** over `head_dim`.
  - Standard half-split RoPE in f32, GQA attention, residual add.
- **Embeddings & Output Head:**
  - `model.embed_tokens.weight` + `model.embedding_norm.weight` (final RMSNorm); `tie_embedding` / `tie_word_embeddings = true`.

### 3.2 LFM3 Hybrid Architecture (`lfm3`, `LiquidAI/LFM3-1.7B`)
Extends LFM2 with four exact mathematical refinements verified from `modeling_lfm3.py` and `lfm3_conv.py`:
1. **Width-7 Gated Short Conv (`conv_L_cache = 7`):** Same `(B, C, x)` projection & gating algebra as LFM2, with kernel width `7`.
2. **Three-Way Layer Schedule:** `24` layers mixing `"conv"` (`13`), `"full_attention"` (`6` at `[2, 6, 10, 14, 18, 22]`), and `"sliding_attention"` (`5` at `[4, 8, 12, 16, 20]`, `sliding_window = 256`).
3. **Heterogeneous RoPE (`Lfm3RotaryEmbedding`):**
   - `sliding_attention`: `rope_theta = 10_000.0`, `partial_rotary_factor = 1.0`.
   - `full_attention`: `rope_theta = 1_000_000.0`, `partial_rotary_factor = 0.5`. Crucially, inverse frequencies are computed against full `head_dim = 128` for `rope_angles = int(0.5 * 128) // 2 = 32` pairs (`2*i / 128`), and padded with zeros for the trailing `32` angles (`cos=1, sin=0` unrotated tail)!
4. **Per-Head Attention Output Gate & Sandwich Norms:**
   - LFM3 names attention tensors `self_attn.{q_proj, k_proj, v_proj, o_proj, q_norm, k_norm, gate_proj}`.
   - `gate = sigmoid(gate_proj(operator_norm(h)))` (`[num_heads]`) multiplies each attention head's output vector BEFORE `o_proj`.
   - `use_sandwich_norm = true`: applies `post_operator_norm` before operator residual addition and `post_ffn_norm` before FFN residual addition.

### 3.3 LFM2-MoE Sparse Routing (`lfm2_moe`)
Verified directly from `modeling_lfm2_moe.py` and Safetensors headers (`LFM2.5-8B-A1B`, `LFM2.5-24B-A2B`):
- **Hybrid Dense + Sparse Layer Split:** Layers `0..num_dense_layers` (`num_dense_layers = 2`) use dense SwiGLU (`w1`, `w2`, `w3`); layers `num_dense_layers..num_layers` use `Lfm2MoeSparseMoeBlock` with `num_experts` independent `experts.{e}.{w1, w2, w3}.weight` MLPs.
- **Router Algebra (`Lfm2MoeTopKRouter`):**
  1. `logits = gate.weight @ x` (`[num_experts]`, float32).
  2. `probs = sigmoid(logits)` (**sigmoid**, NOT softmax).
  3. If `use_expert_bias`: `selection_scores = probs + expert_bias`; select `top_k` (`4`) indices from `selection_scores`, then gather weights from un-biased **`probs`** at those indices!
  4. If `norm_topk_prob`: normalize gathered weights `w /= (w.sum() + 1e-6)`.
  5. Multiply by `routed_scaling_factor` (`1.0`).
  6. Evaluate **ONLY** the `top_k = 4` selected experts (`w2(silu(w1(x)) * w3(x))`) and accumulate weighted sum. Never evaluate inactive experts.

### 3.4 LFM3-VL Vision-Language Architecture (`lfm3_vl`, `LiquidAI/LFM3-VL-2B`)
Verified directly from `modeling_lfm3_vl.py` and `image_processing_lfm3_vl.py`:
- **Image Preprocessing (`Lfm3VlImageProcessor`):** Bicubic `smart_resize` to multiples of `patch_size * spatial_merge_size = 32` (within `[65_536, 16_777_216]` pixels), `1/255` rescale + `[0.5, 0.5, 0.5]` normalization, and `(bh, bw, mh, mw) -> [c, t=2, py=16, px=16]` merge-block patchification (`patch_dim = 1536`).
- **Vision Tower (`Lfm3VlVisionModel`):** Linear `patchifier` (`1536 -> 1024`) + `embedding_norm`, axial 2D RoPE over `(h, w)` patch coordinates (`theta = 1_000_000.0`), and 14 hybrid layers mixing `Lfm3VlVisionConv2d` (3x3 depthwise padded 2D conv over scatter-to-raster patches with `B * x` / `C * conv_out` gating) and bidirectional `Lfm3VlVisionAttention` (16 Q / 8 KV GQA heads with `q_layernorm`/`k_layernorm`).
- **Multimodal Projector & Token Splicing:** `Lfm3VlMultiModalProjector` applies `LayerNorm` -> concatenates `downsample_factor^2 = 4` consecutive tokens (`[4096]`) -> `linear_1` (bias) -> exact `GELU` -> `linear_2` (bias) -> `2048`-dim text embeddings spliced at `image_token_id = 125030` before `model.language_model.*` (`Lfm3Model`).

### 3.5 Honest Architectural Scope Audit: `LFM3-Audio-2B` & `LFM3-Omni-2B`
Inspected directly from pinned upstream configs (`experiments/chimera-v0.9.0/recon.json`):
- **`LiquidAI/LFM3-Audio-2B` (`sha=58b8831d765fdb2e68e67595b0ff638616c7f8ce`, `lfm3_audio`, `3.867 GiB`):** Introduces four components outside causal decoder-only Q-Core text/VL paths: an audio waveform frontend (`preprocessor`), a continuous conformal/convolutional audio encoder (`encoder`), an autoregressive sub-token `depthformer` predicting multi-codebook RVQ frames (`codebooks`), and non-autoregressive `maskgit_steps` iterative discrete audio decoding (`interleaved_n_text` / `interleaved_n_audio`).
- **`LiquidAI/LFM3-Omni-2B` (`sha=8a1db8d1217a2d50931d2b2e65038c9b362e2a83`, `lfm3_omni`, `4.173 GiB`):** Combines the `Lfm3Vl` vision backbone (`vision_config` + `projector_*`) with `audio_encoder_config`, `depth_config`, and `maskgit_schedule` for end-to-end tri-modal text/image/audio streaming.
- **v0.9.0 Scope Determination:** Text/Hybrid (`LFM2.5-350M`, `LFM3-1.7B`), Sparse MoE Hybrid (`LFM2.5-8B-A1B`, `LFM2.5-24B-A2B`), and Vision-Language (`LFM3-VL-2B`) are natively implemented, parity-verified, and compressed/published in `QMF v1`. Full pure-Rust STFT/Mel audio DSP, RVQ `depthformer`, and `maskgit` discrete audio synthesis (`lfm3_audio` / `lfm3_omni`) require dedicated codec runtime primitives and are cleanly gated as explicit follow-on architecture work rather than approximated or silently faked.

---

## 4. Tensor Protection & QMF Precision Rules

- **Strictly Protected (FP16/BF16/FP32, never low-bit quantized):**
  - All normalization weights: `embedding_norm`, `operator_norm`, `post_operator_norm`, `ffn_norm`, `post_ffn_norm`, `q_layernorm`, `k_layernorm`, `q_norm`, `k_norm`.
  - Short-conv depthwise 1D & 2D kernels: `*.conv.conv.weight` (`[D, 1, L]`) and `*.conv.spatial_conv.weight` (`[D, 1, 3, 3]`).
  - LFM3 per-head attention gate: `*.self_attn.gate_proj.weight` (`[num_heads, D]`).
  - MoE router parameters: `*.feed_forward.gate.weight` and `*.feed_forward.expert_bias`.
  - Vision tower & multimodal projector (`vision_tower.*`, `multi_modal_projector.*`): protected at `INT4/INT3` under `QMR-*` profiles (`floor_spec` priority 11).
- **Compressible 2D Linear Operators (`INT3` single baseline + adaptive `QMR-*` ladder):**
  - `conv.in_proj`, `conv.out_proj`, `self_attn.{q,k,v,out,o}_proj`, `feed_forward.{w1,w2,w3}`, and `feed_forward.experts.{e}.{w1,w2,w3}` + embeddings (`embed_tokens` / `lm_head`).
