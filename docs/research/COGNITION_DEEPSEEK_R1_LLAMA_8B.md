# COGNITION Model 3 — `deepseek-ai/DeepSeek-R1-Distill-Llama-8B`

**Campaign:** `PROJECT CONVERGENCE — WAVE I | COGNITION`  
**Platform:** `qml 0.12.1` (`v0.12.1 | RESONANCE`, commit `c85f8d71986f6b1eccc9c1fc16aa61f0b03d1027`, Windows portable binary SHA-256 `f6af0eb633dd14818661ab63df156baa41bb73520a3b83aea4ff8df060db2378`)  
**Machine-Readable Archive:** [`experiments/cognition/deepseek-r1-llama-8b/FINAL_RESULTS.json`](../../experiments/cognition/deepseek-r1-llama-8b/FINAL_RESULTS.json)  
**Hugging Face Bundle:** https://huggingface.co/ShamelesAbyss/DeepSeek-R1-Distill-Llama-8B-QMF

---

## 1. Platform Transition (`v0.12.0` -> `v0.12.1 | RESONANCE`)

- **Historical `v0.12.0` Blocker Record:** On frozen `v0.12.0`, `DeepSeek-R1-Distill-Llama-8B` failed Stage 2 architecture admission because of active `llama3` frequency-dependent RoPE scaling (`factor = 8.0`, `low_freq_factor = 1.0`, `high_freq_factor = 4.0`, `original_max_position_embeddings = 8192`). Preserved in [`v0.12.0-blocker-record.json`](../../experiments/cognition/deepseek-r1-llama-8b/v0.12.0-blocker-record.json).
- **`v0.12.1 | RESONANCE` Resolution:** Implemented native `llama3` and `yarn` RoPE scaling across CPU, `GpuHybrid`, `GpuFull` (`WGPU/Vulkan`), INT8 KV, and streaming BF16 reference evaluation (`< 1e-13` inverse-frequency & embedding parity vs `transformers`, plus zero-diff targeted regression checks on `SmolLM2-135M`, `DeepSeek-R1-Distill-Qwen-1.5B`, and `DeepSeek-R1-Distill-Qwen-7B`). Models 1–2 remain historical `v0.12.0` measurements; Model 3 onward run on verified published `v0.12.1`.

---

## 2. Source, Hardware Admission & BF16 Safety Gate

- **Upstream Model:** `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` (`mit` license)
- **Pinned Revision:** `6a6f4aa4197940add57724a7707d069478df56b1`
- **Architecture:** `LlamaForCausalLM` (`llama`, `32` layers, `hidden_size=4096`, `32` attention heads, `8` KV heads, `head_dim=128`, `rope_theta=500000.0`, `llama3` RoPE scaling, vocab `128,256`, `291` tensors, `8,030,261,248` parameters)
- **Reasoning Markers & EOS Verified:** `<think>` = `128013`, `</think>` = `128014`, EOS = `128001`
- **Source Safetensors (2 Shards):** `16,060,556,354` bytes (`14.96 GiB`: shard 1 `8,667,826,246` B, shard 2 `7,392,730,108` B)
- **Resident BF16 Refusal (`bf16-memory-preflight.json`):** Refused under the host `6.0 GiB` free RAM floor and `7.76 GiB` VRAM ceiling (`17,531,375,616` B / `16.33 GiB` free RAM leaves only `1.37 GiB` after `14.96 GiB`). Bounded **`streaming_reference=true`** computed exact BF16 reference logits (`Ref PPL = 14.562754`).

| Representation | Exact Bytes | Effective BPP | Ratio vs Source | GPU Weight VRAM | Full-File SHA-256 |
|---|---:|---:|---:|---:|---|
| `int3-general.qmf` | `3,263,344,138` | `3.251047` | `4.9215×` | `3,052,146,448` B (`2.84 GiB`) | `359a8813cadd4addf3c719a08a69727e2ec694863b869b02fc35f82b767bdef9` |
| `qmr-300-general.qmf` | `3,011,288,482` | `2.999941` | `5.3334×` | `2,800,090,192` B (`2.61 GiB`) | `2c82a2a192691633b7f8a0da88472cef4339faf8e08f9c3ac1284557e75a7589` |

---

## 3. Numerical Fidelity, `GpuFull` Parity & 74-Task Suites

- **`GpuFull` (`--backend gpu`) Parity Preflight (`ctx=2048`, `int8` KV, `max=128`):**
  - `int3-general`: Exact bit-for-bit token parity through the first `73` generated tokens; both backends derived `888` and `1806`; **`20.28 tok/s`** (`GpuFull`) vs `2.57 tok/s` (`gpu-hybrid`, **`7.89×`** speedup).
  - `qmr-300-general`: Phrasing varied at token 3 (`I will` vs `I'll`), with both backends deriving exact `254`; **`19.05 tok/s`** (`GpuFull`) vs `2.31 tok/s` (`gpu-hybrid`, **`8.25×`** speedup).
- All 74 standard tasks and 12 supplemental reasoning tasks executed **100% GPU-resident** (`225` GPU operators, `0` CPU fallbacks, `138,412,032` B / `132.00 MiB` peak INT8 KV at `ctx=2048`).

| Variant | Mean Frobenius Err | Cand PPL (`Ref 14.5628`) | PPL Ratio | Mean KL | Top-1 | Composite Fidelity | TITAN `/12` | CHIMERA `/12` | SCRIBE `/16` | CONVERGENCE `/24` | MICRO `/10` | Adaptive Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `int3-general` | `0.2223` | `17.355482` | `1.1918×` | `0.238697` | `84.12%` | `84.01%` | `5/12` (`26.59 tok/s`) | `3/12` (`25.75 tok/s`) | `1/16` (`25.06 tok/s`) | `4/24` (`22.78 tok/s`) | `0/10` | Skip (`0` qualifiers) |
| `qmr-300-general` | `0.2302` | `17.628460` | `1.2105×` | `0.352503` | `78.82%` | `80.72%` | `5/12` (`23.40 tok/s`) | `3/12` (`23.58 tok/s`) | `1/16` (`22.62 tok/s`) | `3/24` (`21.40 tok/s`) | `0/10` | Skip (`0` qualifiers) |

| Reasoning (`ctx=8192`, `max=4096`, `GpuFull`) | Strict `<final>` Pass | Raw `\boxed{...}` Exact Match (Diagnostic) | Closed `</think>` | Capped (`4096`) | Repeated-Line Flags |
|---|---:|---:|---:|---:|---:|
| `int3-general` | **`3/12`** (`R02`, `R03`, `R07`) | `0/12` | `8/12` | `4` | `3` |
| `qmr-300-general` | `0/12` | **`4/12`** | **`11/12`** | `1` | `2` |

---

## 4. Comparative Findings

- Compared against `Qwen-7B` (`v0.12.0`), `Llama-8B` (`v0.12.1`) compresses slightly more favorably under `QMR-300` relative perplexity (`1.2105×` vs `1.3523×`, composite fidelity `80.72%` vs `74.47%`) while supporting full `llama3` RoPE context expansion cleanly in `2.61–2.84 GiB` VRAM (`132.00 MiB` INT8 KV vs `57.75 MiB` for `Qwen-7B`, reflecting `8` vs `4` GQA KV heads across `32` vs `28` layers).
- On supplemental `ctx=8192` / `max=4096` reasoning, `int3-general` earned QML's highest strict `<final>` contract score so far (**`3/12`**) despite hitting 4 generation caps, whereas `qmr-300-general` completed reasoning chains more reliably (**`11/12`** closed `</think>`, only `1` cap) and solved **`4/12`** tasks accurately via standard `\boxed{...}` formatting rather than `<final>` tags.
- Neither variant met canonical specialization thresholds (`>= 9/12` TITAN/CHIMERA or `>= 12/16` SCRIBE), so no conditional `QMR-275 LaTeX` artifact was forged.
