# PROJECT CONVERGENCE — WAVE II | PRISMATIC: Gemma 4 E2B-it Platform Audit & Blocker Record

**Status:** **BLOCKED on Frozen `v0.12.3 | KEYSTONE` Platform Defect (Compression Halted — No Compromised Artifacts Published)**  
**Target Model:** [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it) (`4adf15748de9e1a0097b6274cee9c15836c41c37`, `apache-2.0`, ungated)  
**Frozen Experimental Platform:** [`v0.12.3 | KEYSTONE`](https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/releases/tag/v0.12.3) (`qml 0.12.3`, commit `4eb250bb0bd9950123f039bb89b4d0b0e4b09d65`)  
**Executable Identity (`qml.exe`):** `18,393,088` bytes · SHA-256 `e5a870e591be3ab783dd14537afa311712d570f3ed6d1e2445076e74aee8b8d4`  
**Artifact & Blocker Ledger:** [`experiments/prismatic/gemma-4-e2b-it/`](../../experiments/prismatic/gemma-4-e2b-it/BLOCKER_REPORT.json)

---

## 1. Executive Summary

During **WAVE II | PRISMATIC (Model 1)** execution against the frozen **`v0.12.3 | KEYSTONE`** Windows x64 portable binary, `google/gemma-4-E2B-it` passed pinned source acquisition, Safetensors/scope inspection, Gemma 4 architecture admission, bounded streaming BF16 reference evaluation (`_ref_logits.qref`), and streaming GPTQ calibration (`_cal_profile.qcal`), **before failing hard during Stage 5 (`INT3_HADAMARD` compression)** at tensor `1,579 / 2,011`:

```text
forge INT3_HADAMARD failed: model payload error: tensor "model.language_model.embed_tokens_per_layer.weight" requires 18790481920 bytes, exceeding per-tensor budget 8589934592 bytes
```

In accordance with campaign stop-on-defect governance — *"If a material correctness defect is discovered, preserve the evidence and stop affected experiments rather than generating compromised research results"* — and to avoid conflicting repository modifications ahead of **`v0.13.0 | LUMINA`**, all downstream compression, parity benchmarks, Hugging Face publication, and subsequent model runs (`E4B-it`, `12B-it`) remain **STOPPED**, and all verified source weights, streaming caches, and forensic evidence are preserved for LUMINA engineering.

---

## 2. Verified Source & Completed Stage Evidence

All 9 pinned upstream files from `google/gemma-4-E2B-it` (`4adf15748de9e1a0097b6274cee9c15836c41c37`, `apache-2.0`) were acquired via `curl.exe`, verified against Hugging Face LFS SHA-256 digests, and locked read-only locally (`D:\QML-GENESIS\source-models\prismatic\gemma-4-E2B-it\`):

| Component / Prefix | Tensors | Parameters | Safetensors Data Bytes | Notes |
|---|---:|---:|---:|---|
| `model.language_model.*` | 600 | 4,647,449,891 | 9,294,899,782 (`8.657 GiB`) | Includes `2,751,463,424` embedding + PLE params (`59.2%` of text backbone) |
| `model.audio_tower.*` | 751 | 304,825,088 | 609,650,176 (`0.568 GiB`) | Multimodal Conformer audio encoder |
| `model.vision_tower.*` | 658 | 167,365,056 | 334,730,112 (`0.312 GiB`) | Multimodal SigLIP-style vision encoder |
| `model.embed_audio` | 1 | 2,359,296 | 4,718,592 (`0.004 GiB`) | Audio multimodal projection |
| `model.embed_vision` | 1 | 1,179,648 | 2,359,296 (`0.002 GiB`) | Vision multimodal projection |
| **Total (`model.safetensors`)** | **2,011** | **5,123,178,979** | **10,246,357,958** (`9.543 GiB`) | File size `10,246,621,918` B · SHA-256 `2db5482b20d746879bb3ef79b5203e9075a2e2b98f54ec7c2f281c1477ddc550` |

Completed campaign stages (`prismatic-gemma-4-e2b-it-general-1797300175`, context `2048`):

1. **`source_inspection`:** Completed (`1 file(s), 9.54 GiB, 5123178979 parameters, SHA-256 recorded`). `scope-shard-1.json` recorded `max_quantization_susceptibility_tensor = model.language_model.layers.29.self_attn.o_proj.weight` (`45.52485`).
2. **`architecture_admission`:** Completed (`gemma4 — 35 layers, hidden 1536, vocab 262144, hybrid`; sliding `head_dim=256`, global `head_dim=512`, `num_key_value_heads=1`, `num_kv_shared_layers=20`, `hidden_size_per_layer_input=256`, `use_double_wide_mlp=true`, `final_logit_softcapping=30.0`).
3. **`reference_evaluation`:** Completed (`streaming BF16 reference logits` cached to `_ref_logits.qref`, `184,550,308` bytes, SHA-256 `81b6e23b53db3b9510840cd75fdde54dcfaca214fe37c8fd7e67775850c75c8b`).
4. **`calibration`:** Completed (`streaming GPTQ calibration`, `general` corpus, `6` docs / `190` tokens, `execution_cache_identity = afd84b43f461546eaaab06ce6c1fa7eb98900d28b2a59a74724cdc71233bb689`, cached to `_cal_profile.qcal`, `164,991,970` bytes, SHA-256 `235539b523554ed190b36cba5c1f8e042741f4c2ac8e8318fa7720a28c2fa64c`).
5. **`bf16-memory-preflight.json`:** Refused resident BF16 (`9.54 GiB` total / `8.66 GiB` text exceeds `7.76 GiB` RTX 4070 VRAM and leaves narrow host RAM margin once KV cache and runtime scratch are allocated under the immutable `6.0 GiB` safety floor from `17.71 GiB` initial free RAM).

---

## 3. Root Cause Analysis & Engineering Action Items for `v0.13.0 | LUMINA`

### Blocker #1 (Critical): Whole-Tensor `f64` Materialization Exceeds `PayloadBudget` and Safe Host RAM
- **Observed Failure:** `crates/qml-forge/src/lib.rs:1020` (`file.read_tensor_f64(&info.name, budget)?`, and similarly `crates/qml-genesis/src/lib.rs:377`) decodes every Safetensors tensor in full into an intermediate `Vec<f64>` (`8` bytes/element) validated against `PayloadBudget::DEFAULT_MAX_TENSOR_BYTES = 8 GiB` (`8,589,934,592` bytes, `crates/qml-model/src/payload.rs:21`).
- **Why Gemma 4 Breaks It:** Gemma 4 `E2B-it` stores a fused 35-layer Per-Layer Embedding table `model.language_model.embed_tokens_per_layer.weight` with shape `[262144, 8960]` = `2,348,810,240` parameters (`4,697,620,480` bytes / `4.375 GiB` in BF16). Decoding it as `f64` requires **`18,790,481,920` bytes (`17.50 GiB`)**, exceeding the `8 GiB` per-tensor cap by `2.19×` — and even without the cap, materializing `17.50 GiB` for one tensor on a `32 GB` workstation (`17.71 GiB` free preflight) would breach the `6.0 GiB` safety floor (`0.21 GiB << 6.0 GiB`). Note also that `environment.json` reports DX12/Vulkan `max_storage_buffer_binding_size = 2,147,483,647` (`2 GiB - 1`), so uncompressed or large multi-GiB single-buffer uploads cannot bind directly on WGPU without slicing or host-staged row lookup.
- **LUMINA Fix Direction:** Replace whole-tensor `read_tensor_f64` during QMF forging with row-chunked streaming decoding/quantization (`PayloadBudget.stream_chunk_elements` or row-blocked `f32`/`f64` slice iteration across `[vocab_size, dim]`), keeping single-allocation working sets bounded well below both `DEFAULT_MAX_TENSOR_BYTES` and `min_free_ram_gib = 6.0`.

### Secondary LUMINA Engineering Findings (Observed During Source/Runtime Audit)
1. **Multimodal Tower Quantization & Runtime Loading (`audio_tower` / `vision_tower`):**
   - `model.safetensors` bundles `751` `model.audio_tower.*` tensors (`0.568 GiB`) and `658` `model.vision_tower.*` tensors (`0.312 GiB`) alongside `600` `model.language_model.*` tensors (`8.657 GiB`).
   - `forge` spent steps `0–1,578` quantizing audio and vision weights before reaching `embed_tokens_per_layer`, and `crates/qml-runtime/src/lib.rs:2675` loads `VisionTower` whenever `vision_config` exists in `config.json`, consuming extra RAM/VRAM even in text-only campaigns. LUMINA should add explicit text-backbone filtering / opt-in multimodal preservation rules for QMF forging and runtime loading.
2. **Gemma 4 Multi-EOS & Thinking-Channel Alignment:**
   - Upstream `config.json` defines `eos_token_id: [1, 106]` (`<eos>`, `<turn|>`), `generation_config.json` defines `[1, 106, 50]`, and `tokenizer_config.json` / `chat_template.jinja` use `<|think|>` with `<|channel>thought\n...<channel|>` rather than `<|thought>/<thought|>`.
   - `crates/qml-tokenizer/src/lib.rs:208–222` tracks only a single `Option<u32>` `eos_token_id` (preferring `<turn|>` when present). Supporting multi-ID stop token sets and aligning Gemma 4 thinking-channel formatting/parsing with `chat_template.jinja` should accompany LUMINA's `GpuFull` qualification.

---

## 4. Ecosystem & Local Preservation Status

- **Hugging Face Publication:** **None performed.** No compromised or partial Gemma 4 QMF files were uploaded. The official master collection baseline remains unchanged at **15 repositories / 42 QMF artifacts / `106,521,198,845` weight bytes**.
- **Preserved Local Workspace Artifacts (for `v0.13.0 | LUMINA` reuse):**
  - Pinned source checkpoint (read-only): `D:\QML-GENESIS\source-models\prismatic\gemma-4-E2B-it\`
  - Frozen `v0.12.3 | KEYSTONE` binary: `D:\QML-GENESIS\tools\v0.12.3\portable\qml.exe`
  - Verified streaming reference & calibration caches: `D:\QML-GENESIS\compressed-artifacts\prismatic\prismatic-gemma-4-e2b-it-general-1797300175\profiles\_ref_logits.qref` and `_cal_profile.qcal`
  - Preserved repository evidence bundle: [`experiments/prismatic/gemma-4-e2b-it/`](../../experiments/prismatic/gemma-4-e2b-it/BLOCKER_REPORT.json)
