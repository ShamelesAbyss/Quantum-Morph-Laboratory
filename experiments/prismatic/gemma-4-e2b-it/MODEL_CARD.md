---
library_name: quantum-morph-laboratory
license: apache-2.0
license_link: https://ai.google.dev/gemma/docs/gemma_4_license
base_model: google/gemma-4-E2B-it
base_model_revision: 4adf15748de9e1a0097b6274cee9c15836c41c37
base_model_relation: quantized
pipeline_tag: text-generation
language:
- en
tags:
- qmf
- qmr
- qmr-300
- qmr-275
- gemma4
- text-only
- quantum-morph-laboratory
- experimental
- calibration
---

<p align="center">
  <img src="./assets/qml-hero-banner.svg" alt="Quantum Morph Laboratory PRISM Identity" width="100%" />
</p>

# Gemma-4-E2B-it (Text Backbone) — Native QMF Bundle (`WAVE II | PRISMATIC`)

**Maximum retained intelligence per byte.**  
**Preserve the intelligence. Condense the representation. Democratize the hardware.**

Published by **ShamelesAbyss** under **Quantum Morph Laboratory (QML)** **`v0.12.4 | TITANFORGE`** (commit `c11ff33f0558294c881795808e1c806f98564bae`).  
These are **text-only QMF v1** container artifacts (`--scope text-only`, excluding upstream `vision_tower` and `audio_tower` weights) compressed and evaluated strictly in pure safe Rust (`#![forbid(unsafe_code)]`, zero Python runtime dependencies) and executed **100% GPU-resident** (`277` GPU ops / `0` CPU fallbacks) on an **8 GiB consumer laptop GPU** with segmented Vulkan/DX12 storage buffers and CPU-resident Per-Layer Embeddings (`embed_tokens_per_layer`, `[262144, 8960]`).

- Official GitHub Repository: https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory
- Official `v0.12.4 | TITANFORGE` Release: https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/releases/tag/v0.12.4
- Official Research Report: [`PRISMATIC_GEMMA4_E2B.md`](https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/blob/main/docs/research/PRISMATIC_GEMMA4_E2B.md)
- Master Hugging Face Collection: https://huggingface.co/collections/ShamelesAbyss/quantum-morph-laboratory-6b15f26335f8a6a66b63fa0c

> **Emergency Closure & Honest Limitations Notice:**  
> 1. **`qmr-275-latex.qmf` Collapse Warning:** Triggered automatically by our Adaptive Specialization Protocol (`int3-general` scored `9/12` on CHIMERA `>= 9/12`), **`qmr-275-latex.qmf` suffered catastrophic behavioral collapse** (`0/12` TITAN, `0/12` CHIMERA, `0/16` SCRIBE, `0/24` CONVERGENCE, `0/10` MICRO) due to persistent 1024-token repetition loops below `3.0 bpp`. It is published explicitly as **negative scientific research evidence**, NOT for deployment.  
> 2. **`qmr-300-general` Sub-3.25 bpp Cliff:** `qmr-300-general.qmf` (`3.000 bpp`) also drops sharply vs `int3-general.qmf` (`1/12` TITAN, `3/12` CHIMERA, `3/10` MICRO). Use **`int3-general.qmf`** (`8/12` TITAN, `9/12` CHIMERA, `9/10` MICRO, `32.04 tok/s`) for usable text inference.  
> 3. **Partial Extended Reasoning Closure (`8K/4K` `--chat --think`):** Following an unexpected host Windows BSOD, `int3-general` completed `12/12` extended reasoning tasks (`0/12` strict pass under greedy `--think`, `11/12` capped at `4096` tokens inside `<|channel>thought`), while `qmr-300-general` completed **`7/12`** cases before interruption (`R05`, `R06`, `R10`, `R11`, `R12` incomplete — no missing results are fabricated).

---

## Upstream Provenance, Scope & Platform History

| Field | Verified Identity |
|---|---|
| Upstream Model | [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it) |
| Pinned Upstream Revision | `4adf15748de9e1a0097b6274cee9c15836c41c37` |
| Upstream License | Apache 2.0 (`LICENSE` included; [upstream terms](https://ai.google.dev/gemma/docs/gemma_4_license)) |
| Artifact Scope | `text_only` (`600` language-model tensors, `4,647,449,891` parameters; excludes `vision_tower` & `audio_tower`) |
| Architecture | `Gemma4ForConditionalGeneration` (`gemma4_text`, 35 layers, hidden `1536`, intermediate `6144`, `head_dim=256` / global `512`, `20` KV-shared layers, `use_double_wide_mlp=true`, PLE `[262144, 8960]`, tied embeddings) |
| Total Source Safetensors | `10,246,621,918` bytes (`9.54 GiB` across `2,011` tensors / `5,123,178,979` total params; text backbone `9,294,899,782` BF16 bytes) |
| Resident BF16 Safety Gate | Refused (`~8.66–9.54 GiB` exceeds `7.76 GiB` RTX 4070 VRAM ceiling); exact BF16 reference logits computed via bounded `streaming_reference=true` (`_ref_logits.qref` SHA-256 `81b6e23b...`) |
| QML Engine Platform | `qml 0.12.4` (`v0.12.4 | TITANFORGE`, commit `c11ff33f0558294c881795808e1c806f98564bae`, Windows `qml.exe` SHA-256 `6a8f3d0e16fb504b47560c6701ef131e63e17d956b28e06227bb39647a4c8c90`) |
| Prior Halted Platform | `v0.12.3 | KEYSTONE` halted cleanly at tensor `1,579 / 2,011` (`embed_tokens_per_layer.weight` `17.50 GiB` whole-tensor decode > `8 GiB` budget); remediated in `v0.12.4` via `256 MiB` row-chunked compression and segmented GPU storage buffers |

---

## Published QMF Artifacts & Checksums

| Artifact | Variant | Exact Bytes | Complete BPP | Ratio vs Text BF16 | GPU Weight VRAM | Recommendation | Full-File SHA-256 |
|---|---|---:|---:|---:|---:|---|---|
| **`int3-general.qmf`** | INT3 Hadamard + GPTQ | `1,889,247,236` | `3.2521` | `4.920×` (`5.424×` vs full) | `888.2 MiB` | **Recommended** | `adc54ec3a34f2923c28f2b54e23ecbefa32a8efed1f2c193e0b9e8018cec49fa` |
| `qmr-300-general.qmf` | QMR-300 CONVERGENCE MAP-B + GPTQ | `1,742,806,511` | `3.0000` | `5.333×` (`5.879×` vs full) | `748.5 MiB` | Research only (accuracy cliff) | `345e53086e7fc52acd9c0c9eaa91d0e5d4acfd26a44f0edf7e57e5bf04771124` |
| `qmr-275-latex.qmf` | QMR-275 LaTeX (Adaptive Specialization) | `1,597,569,409` | `2.7500` | `5.818×` (`6.414×` vs full) | `612.3 MiB` | **Do not deploy (`0/64` collapse)** | `31319dfeacefba2e8ec2b9b6746b766c8cfdbd2531071f6efe2dc69420629ca8` |

---

## Measured Numerical Fidelity & Full-GPU Residency

Measured natively on `Windows 11` (`Intel Core i9-14900HX`, `32 GiB RAM`, `NVIDIA GeForce RTX 4070 Laptop GPU 8 GiB / Vulkan`, `RAYON_NUM_THREADS=10`, immutable `6.0 GiB` free RAM floor) using bounded streaming BF16 reference logits (`Ref PPL = 22,750.86`, raw Q4 calibration text perplexity). All three QMFs executed **`277` GPU ops / `0` CPU ops (`GpuFull`, INT8 KV)** and cleared **`ctx=8192`** VRAM admission (`19.60`, `15.20`, and `12.18 tok/s` preflight). Note that scalar calibration perplexity ratios do not predict downstream task quality (`qmr-275` drops calibration PPL while collapsing to `0/64` on benchmarks).

| Variant | Mean Rel Frobenius Err | Cand PPL (`Ref 22750.86`) | PPL Ratio | Mean Logit KL | Top-1 Agreement | Final Layer Cosine | Composite Fidelity | Eval `tok/s` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`int3-general`** | **`0.2154`** | `14,582.29` | `0.641×` | **`1.8455`** | **`60.80%`** | `0.9942` | **`80.40%`** | `17.08` |
| `qmr-300-general` | `0.2402` | `30,344.78` | `1.334×` | `1.9635` | `56.25%` | `0.9928` | `65.61%` | `15.36` |
| `qmr-275-latex` | `0.3384` | `12,413.08` | `0.546×` | `2.8655` | `48.86%` | `0.9964` | `74.43%` | `37.45` |

---

## Benchmark & Reasoning Results (`--backend gpu`, `GpuFull`, INT8 KV)

| Variant | TITAN `/12` | CHIMERA `/12` | SCRIBE `/16` | CONVERGENCE `/24` | MICRO `/10` (`max=128`) | Extended Reasoning (`8K/4K`, `--chat --think`) | Adaptive Gate |
|---|---:|---:|---:|---:|---:|---|---|
| **`int3-general`** | **`8/12`** (`32.04 tok/s`, `2` loops) | **`9/12`** (`30.70 tok/s`, `0` loops) | `0/16` (`28.14 tok/s`) | **`3/24`** (`27.01 tok/s`) | **`9/10`** (`18.68 GiB` min free) | `12/12` done: **`0/12` strict** (`11/12` `4096`-capped in `<\|channel>thought`, `R10` closed in `243` tok) | Triggered LaTeX (`CHIMERA 9/12`) |
| `qmr-300-general` | `1/12` (`31.24 tok/s`, `4` loops) | `3/12` (`25.30 tok/s`, `4` loops) | `0/16` (`26.26 tok/s`) | `1/24` (`26.69 tok/s`) | `3/10` (`18.83 GiB` min free) | **Interrupted (`7/12` done pre-BSOD)**: `0/7` strict (`7` capped); `R05,R06,R10,R11,R12` incomplete | Below threshold |
| `qmr-275-latex` | `0/12` (`20.16 tok/s`, collapsed) | `0/12` (`20.31 tok/s`, collapsed) | `0/16` (`23.10 tok/s`, collapsed) | `0/24` (`20.01 tok/s`, collapsed) | `0/10` (`18.72 GiB` min free) | *Skipped after `0/64` standard suite collapse* | Negative research evidence |

---

## Hardware & Usage Instructions (Q-Hub / Q-Synapse / `qml` CLI `v0.12.4+`)

```bash
# Recommended text-only variant (~888.2 MiB GPU weights + CPU PLE table)
qml pull ShamelesAbyss/Gemma-4-E2B-it-QMF --variant int3-general.qmf

# Generate with native chat formatting on full GPU (`--scope text-only` / derived context configs included)
qml generate int3-general.qmf \
  --config gemma-4-e2b-it-context2048.json \
  --tokenizer tokenizer.json \
  --prompt "Compute 17 * 24." \
  --backend gpu --kv-cache int8 --max-tokens 256 --temperature 0 --chat
```

- **Minimum Hardware (`text-only`):** `64-bit` Windows/Linux CPU, `>= 8 GiB` free host RAM (`embed_tokens_per_layer` stays in CPU RAM; observe QML's `6.0 GiB` free RAM floor), and `>= 2 GiB` Vulkan/DX12 GPU VRAM (`888.2 MiB` weights + INT8 KV cache + workspace) for `100%` GPU-resident linear/attention execution (`277 GPU ops / 0 CPU fallbacks`).

---

In loving memory of Ashlan Haley Rapponotti. 💜
