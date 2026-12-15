# PROJECT CONVERGENCE — WAVE II | PRISMATIC: Gemma 4 E2B-it Research Archive & Blocker History

**Status:** **PUBLISHED & CLOSED (Emergency Closure on Frozen `v0.12.4 | TITANFORGE` — `E4B-it` / `12B-it` Not Started)**  
**Target Model:** [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it) (`4adf15748de9e1a0097b6274cee9c15836c41c37`, `apache-2.0`, `text_only` scope)  
**Hugging Face Archive:** [`ShamelesAbyss/Gemma-4-E2B-it-QMF`](https://huggingface.co/ShamelesAbyss/Gemma-4-E2B-it-QMF) (`e417e9f5274add12f0a5bc63ea800f1b084d577d`, `library_name: quantum-morph-laboratory`)  
**Frozen Production Platform:** [`v0.12.4 | TITANFORGE`](https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/releases/tag/v0.12.4) (`qml 0.12.4`, commit `c11ff33f0558294c881795808e1c806f98564bae`, Windows `qml.exe` SHA-256 `6a8f3d0e16fb504b47560c6701ef131e63e17d956b28e06227bb39647a4c8c90`)  
**Machine-Readable Evidence:** [`FINAL_RESULTS.json`](../../experiments/prismatic/gemma-4-e2b-it/FINAL_RESULTS.json) · [`reasoning-audit.json`](../../experiments/prismatic/gemma-4-e2b-it/reasoning-audit.json) · [`public-verification.json`](../../experiments/prismatic/gemma-4-e2b-it/public-verification.json) · [`BLOCKER_REPORT.json`](../../experiments/prismatic/gemma-4-e2b-it/BLOCKER_REPORT.json)

---

## Part I — `v0.12.4 | TITANFORGE` Resolution, Complete Suites & Emergency Closure (`2026-12-15`)

Following remediation and stable publication of **`v0.12.4 | TITANFORGE`** (bounded `256 MiB` row-chunked Safetensors FP64 compression, explicit `--scope text-only` tower exclusion, segmented Vulkan/DX12 GPU storage buffers, CPU-resident `[262144, 8960]` Per-Layer Embeddings, multi-EOS `[1, 106, 50]`, and `<|channel>thought\n...<channel|>` reasoning alignment), all three compressed representations of `google/gemma-4-E2B-it` (`text_only`: `600` tensors, `4,647,449,891` params, `9,294,899,782` BF16 bytes) were compressed cleanly and evaluated **100% GPU-resident (`277` GPU / `0` CPU ops, INT8 KV)** on Windows 11 (`Intel Core i9-14900HX`, `32 GiB RAM`, `RTX 4070 Laptop 8 GiB / Vulkan`, `10` CPU threads, immutable `6.0 GiB` free host RAM floor), reusing the verified `_ref_logits.qref` (`81b6e23b...`) and `_cal_profile.qcal` (`235539b5...`) caches.

### 1. Compression, Residency & Numerical Fidelity

| Variant | Artifact Size | Complete BPP | Ratio vs Text BF16 | GPU Weight VRAM | Mean Frob Err | Cand PPL (`Ref 22750.86`) | PPL Ratio | Mean KL | Top-1 | Final Cosine | Comp. Fid | SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`int3-general.qmf`** | `1,889,247,236` B | `3.2521` | `4.920×` | `888.2 MiB` | **`0.2154`** | `14,582.29` | `0.641×` | **`1.8455`** | **`60.80%`** | `0.9942` | **`80.40%`** | `adc54ec3a34f2923c28f2b54e23ecbefa32a8efed1f2c193e0b9e8018cec49fa` |
| `qmr-300-general.qmf` | `1,742,806,511` B | `3.0000` | `5.333×` | `748.5 MiB` | `0.2402` | `30,344.78` | `1.334×` | `1.9635` | `56.25%` | `0.9928` | `65.61%` | `345e53086e7fc52acd9c0c9eaa91d0e5d4acfd26a44f0edf7e57e5bf04771124` |
| `qmr-275-latex.qmf` *(collapse)* | `1,597,569,409` B | `2.7500` | `5.818×` | `612.3 MiB` | `0.3384` | `12,413.08` | `0.546×` | `2.8655` | `48.86%` | `0.9964` | `74.43%` | `31319dfeacefba2e8ec2b9b6746b766c8cfdbd2531071f6efe2dc69420629ca8` |

All three artifacts also passed `ctx=8192` (`INT8` KV) `GpuFull` VRAM preflight admission (`19.60`, `15.20`, and `12.18 tok/s`, preserving `18.68–18.70 GiB` free host RAM). Note again that scalar calibration perplexity is non-predictive of downstream task competence: `qmr-275-latex` dropped calibration PPL to `0.546×` while collapsing on every benchmark.

### 2. Core Suites (`ctx=2048`), `MICRO` (`max=128`), Adaptive Specialization & Extended Reasoning (`8K/4K`)

| Variant | TITAN `/12` | CHIMERA `/12` | SCRIBE `/16` | CONVERGENCE `/24` | MICRO `/10` | `8K/4K` Extended Reasoning (`--chat --think`) | Adaptive Specialization Decision |
|---|---:|---:|---:|---:|---:|---|---|
| **`int3-general.qmf`** | **`8/12`** (`32.04 tok/s`, `2` loops) | **`9/12`** (`30.70 tok/s`, `0` loops) | `0/16` (`28.14 tok/s`) | **`3/24`** (`27.01 tok/s`) | **`9/10`** (`18.68 GiB` free) | **`12/12` done:** `0/12` strict (`11/12` capped in `<|channel>thought`, `R10` closed in `243` tok @ `30.14 tok/s`) | **Triggered `qmr-275-latex`** (`CHIMERA 9/12 >= 9/12`) |
| `qmr-300-general.qmf` | `1/12` (`31.24 tok/s`, `4` loops) | `3/12` (`25.30 tok/s`, `4` loops) | `0/16` (`26.26 tok/s`) | `1/24` (`26.69 tok/s`) | `3/10` (`18.83 GiB` free) | **Interrupted (`7/12` done pre-BSOD):** `0/7` strict (`7` capped at `4096` tok; `R05,R06,R10,R11,R12` incomplete) | Below threshold |
| `qmr-275-latex.qmf` | `0/12` (`20.16 tok/s`) | `0/12` (`20.31 tok/s`) | `0/16` (`23.10 tok/s`) | `0/24` (`20.01 tok/s`) | `0/10` (`18.72 GiB` free) | *Skipped following `0/64` standard suite collapse* | Catastrophic precision cliff (`1024`-token repetition) |

### 3. Operational Findings, Host BSOD & Notes for `v0.13.0 | LUMINA` / Codex

- **Sub-`3.25 bpp` Gemma 4 E2B cliff:** `int3-general.qmf` (`3.252 bpp`) retained strong `TITAN` (`8/12`), `CHIMERA` (`9/12`), and `MICRO` (`9/10`), whereas `qmr-300-general.qmf` (`3.000 bpp`) degraded sharply and `qmr-275-latex.qmf` (`2.750 bpp`) collapsed `0/64` + `0/10`. Meanwhile, under greedy `--temperature 0 --think` on `8K/4K`, `E2B` entered repetition inside `<|channel>thought` on `11/12` `int3-general` and `7/7` observed `qmr-300-general` cases (upstream recommends `temp=1.0, top_p=0.95, top_k=64` for thinking mode).
- **LUMINA engineering notes:**
  1. `profile_tensor_for_resonance_chunked` currently runs 10 separate row-chunked disk reads/quantizations sequentially on `[262144, 8960]` (~38 min in `QMR-300` Pass 1); unifying Pass 1 into one single chunked scan under `rayon_pool` will speed up large-PLE (`E4B`/`12B`/`31B`) campaigns by `~8–10×`.
  2. Transient Windows Vulkan `0xc0000005` process exits occurred sporadically between consecutive subprocesses (`INT3/convergence` run 1, `QMR-275/chimera` run 1, and `qmr-300-general` reasoning `R01`), recovering cleanly on retry with WGPU/Vulkan cooldown.
  3. **Emergency Closure (Host BSOD):** During re-execution of the 5 remaining `qmr-300-general` reasoning cases (`R05`, `R06`, `R10`, `R11`, `R12`, after `R05`/`R06`/`R10` initially hit the `300s` per-case timeout), the workstation experienced a Windows BSOD. Under **EMERGENCY PRISMATIC CLOSURE**, all remaining evaluations and destructive cleanups were halted; all 3 completed `.qmf` artifacts were published to [`ShamelesAbyss/Gemma-4-E2B-it-QMF`](https://huggingface.co/ShamelesAbyss/Gemma-4-E2B-it-QMF) (`e417e9f5274add12f0a5bc63ea800f1b084d577d`) and reconciled into the master collection (**`16` repositories / `45` QMF artifacts / `111,750,822,001` weight bytes**).
  4. **Codex Continuation (if completing remaining `5` cases later):** All preserved `R01–R04, R07–R09` checkpoints remain at `D:\QML-GENESIS\benchmark-evidence\prismatic\gemma-4-e2b-it\reasoning\qmr-300-general\` and the runner is preserved at `D:\QML-GENESIS\scratch\prismatic\run_prismatic_reasoning.py` (`timeout=420s`, reusing all completed cases automatically).

---

## Part II — Historical Blocker Record on Frozen `v0.12.3 | KEYSTONE` (Preserved Unchanged)

**Historical Status:** **BLOCKED on Frozen `v0.12.3 | KEYSTONE` Platform Defect (Compression Halted — Later Resolved in `v0.12.4 | TITANFORGE`)**  
**Frozen Experimental Platform:** [`v0.12.3 | KEYSTONE`](https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/releases/tag/v0.12.3) (`qml 0.12.3`, commit `4eb250bb0bd9950123f039bb89b4d0b0e4b09d65`)  
**Executable Identity (`qml.exe`):** `18,393,088` bytes · SHA-256 `e5a870e591be3ab783dd14537afa311712d570f3ed6d1e2445076e74aee8b8d4`  
**Preserved Blocker Ledger:** [`experiments/prismatic/gemma-4-e2b-it/BLOCKER_REPORT.json`](../../experiments/prismatic/gemma-4-e2b-it/BLOCKER_REPORT.json)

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

- **Historical `v0.12.3` Preservation Note:** No artifacts were uploaded during the halted `v0.12.3` run; all verified source weights and `_ref_logits.qref` / `_cal_profile.qcal` caches were subsequently reused cleanly under `v0.12.4 | TITANFORGE` (Part I above).
- **Preserved Local Workspace Artifacts (for `v0.13.0 | LUMINA` reuse):**
  - Pinned source checkpoint (read-only): `D:\QML-GENESIS\source-models\prismatic\gemma-4-E2B-it\`
  - Frozen `v0.12.3 | KEYSTONE` binary: `D:\QML-GENESIS\tools\v0.12.3\portable\qml.exe`
  - Verified streaming reference & calibration caches: `D:\QML-GENESIS\compressed-artifacts\prismatic\prismatic-gemma-4-e2b-it-general-1797300175\profiles\_ref_logits.qref` and `_cal_profile.qcal`
  - Preserved repository evidence bundle: [`experiments/prismatic/gemma-4-e2b-it/`](../../experiments/prismatic/gemma-4-e2b-it/BLOCKER_REPORT.json)
