<div align="center">

<p>
  <img src="assets/brand/qml-hero-banner.svg" alt="Quantum Morph Laboratory — v0.12.0 CONVERGENCE" width="100%"/>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/qml-logo-dark.svg"/>
  <source media="(prefers-color-scheme: light)" srcset="assets/brand/qml-logo-light.svg"/>
  <img src="assets/brand/qml-logo-dark.svg" alt="Quantum Morph Laboratory" width="440"/>
</picture>

<p>
  <a href="https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/actions/workflows/ci.yml"><img src="https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/actions/workflows/ci.yml/badge.svg?branch=main" alt="Repository Build Status"/></a>
  <a href="https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/releases"><img src="assets/badges/version.svg" alt="Release v0.13.0"/></a>
  <img src="assets/badges/rust-safe.svg" alt="Pure Safe Rust"/>
  <img src="assets/badges/research.svg" alt="Experimental Research"/>
  <a href="LICENSE"><img src="assets/badges/license-mit.svg" alt="MIT License"/></a>
  <img src="assets/badges/platforms.svg" alt="Windows and Linux x64"/>
  <a href="docs/QSYNAPSE_HF_DISCOVERY.md#published-quantum-morph-laboratory-model-archives"><img src="assets/badges/huggingface.svg" alt="45 Verified QMF Models on Hugging Face"/></a>
</p>

<p>
  <a href="#get-quantum-morph-laboratory">Get QML</a> ·
  <a href="docs/QSYNAPSE_HF_DISCOVERY.md#published-quantum-morph-laboratory-model-archives">HF Model Archives</a> ·
  <a href="#scientific-highlights">Benchmarks</a> ·
  <a href="#native-architecture">Architecture</a> ·
  <a href="#prism--q-synapse-showcase">Screenshots</a> ·
  <a href="#research--documentation-index">Docs</a> ·
  <a href="docs/releases/v0.13.0.md">v0.13.0 Notes</a>
</p>

</div>

**Quantum Morph Laboratory (QML)** is an independent, local-first artificial intelligence research laboratory written in pure safe Rust (`#![forbid(unsafe_code)]`, zero Python runtime). Rather than wrapping llama.cpp, Ollama, or GGUF, QML develops its own compression geometry (**QMR**), binary container specification (**QMF v1**), hardware-accelerated Vulkan/WGPU execution engine (**Q-Core**) with **Sparse MoE** routing and a bounded dynamic **GPU Expert Cache**, desktop workspace (**Q-Synapse**), shared registry (**Q-Hub**), and 3D telemetry chamber (**PRISM**).

> **Research Scope Notice:** "Quantum-inspired" refers strictly to classical mathematics (Walsh–Hadamard incoherence, Cholesky GPTQ compensation, spectral diagnostics, and sensitivity-weighted bit allocation). QMF, QMR, RMQ, MAP, Q-Core, and Q-Synapse Agent tools are active experimental software evaluated on bounded local benchmarks rather than production-certified LLM runtimes. Pure-Rust `Lfm3Vl` vision/projector modules (`vision.rs`) pass offline unit tests and remain experimental pending live-weight parity validation; `LFM3-Audio-2B` and `LFM3-Omni-2B` remain architectural audit only ([CHIMERA_ARCHITECTURE.md](docs/CHIMERA_ARCHITECTURE.md)).

<p align="center"><img src="assets/brand/qml-divider.svg" alt="" width="100%"/></p>

## Get Quantum Morph Laboratory

**LUMINA (`v0.13.0`)** delivers the redesigned obsidian/amethyst **Q-Synapse** conversational workspace (three-region layout, truthful DeepSeek/Gemma 4 reasoning drawers, branching, inline delete confirmation, multiline composer, Runtime Intelligence Inspector), **Q-UPDATE** (`qml-update` + `qml-updater` native transactional updates from official GitHub Releases with hardened pure-Rust archive extraction and automatic rollback), and **single-pass shared chunked MAP-B screening** (`10× -> 1×` chunk reads across linear quantizers). See the [LUMINA release notes](docs/releases/v0.13.0.md), [Q-Synapse guide](docs/QSYNAPSE_GUIDE.md), and [Q-UPDATE architecture](docs/QUPDATE_ARCHITECTURE.md).

**TITANFORGE (`v0.12.4`)** resolves the Gemma 4 `google/gemma-4-E2B-it` real-checkpoint compression, multimodal scope, segmented WGPU buffer, multi-EOS (`[1, 106, 50]`), and `<|channel>thought` reasoning blockers while preserving full `v0.12.3` regression parity. See the [TITANFORGE release notes](docs/releases/v0.12.4.md) and [KEYSTONE release notes](docs/releases/v0.12.3.md) for the verified scope and limitations.

**CONVERGENCE / REFRACTION (`v0.12.2`)** advances QML's cross-architecture era with native single-submission **Gemma 4 `GpuFull`** execution (`E2B`, `E4B`, `12B`, `31B`; `head_dim <= 512`, sliding-window masking, proportional RoPE, PLE, KV sharing, `k_eq_v`, `GEGLU_TANH`, 4-norm sandwich, `layer_scalar`, and softcapping across `Fp32` and `Int8` KV caches, with `26B-A4B` MoE cleanly routed via `GpuHybrid`), building on `v0.12.1 | RESONANCE` (**Llama 3** and **YaRN** RoPE scaling), **Block-Hessian MAP-B sensitivity** with **condition-aware GPTQ shrinkage damping**, and the frozen 24-task **`convergence-suite-v1`** cross-domain benchmark across a unified 74-task evaluation workflow. Models 1–2 of Wave I retain verified historical `v0.12.0` provenance while Models 3–5 retain verified `v0.12.1 | RESONANCE` provenance; the [Wave II GENESIS ledger](docs/research/PROJECT_GENESIS_WAVE2.md) and [PROJECT CONVERGENCE governance](docs/research/PROJECT_CONVERGENCE.md) track experimental campaigns separately.

For LaTeX work, open **Q-Synapse > SCRIBE**. You can edit a local document, review model-proposed changes and run the frozen benchmark on a compatible QMF. Check counts are not mathematical correctness scores. See the [SCRIBE operator guide and release notes](docs/releases/v0.11.0.md) for compiler availability and reproducible commands.

Compiled executables, portable packages, source archives, release notes and SHA-256 checksums for **Windows x64** (`qml-desktop.exe` + portable ZIP) and **Linux x64** (`tar.gz`) are distributed exclusively through the native [GitHub Releases](https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/releases) page. No Rust toolchain, Python installation, or external daemon is required to run distributed builds.

| Distribution Channel | Contents | Where to Inspect |
|---|---|---|
| **Native Desktop & CLI (`v0.13.0`)** | Standalone Windows `.exe`, Windows portable `.zip` (incl. `qml-updater.exe` & `qml-managed-files.json`), Linux `.tar.gz`, source archive, manifest & checksums | [GitHub Releases](https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/releases) · [v0.13.0 Release Notes](docs/releases/v0.13.0.md) |
| **Hugging Face QMF Collection (`45` Artifacts)** | Verified Gemma 4 `E2B-it` (`Apache-2.0`, `text_only`), `24B`, `14B`, DeepSeek `14B` / `0528-Qwen3-8B` / `Llama-8B` / `Qwen-7B` / `Qwen-1.5B` (`MIT`), `7B`, `1.5B`, SmolLM2 `135M` / `360M` / `1.7B` (`Apache-2.0`), plus Liquid Hybrid/MoE `8B-A1B`, `1.7B`, `350M` (`LFM Open License v1.0`) QMF-v1 bundles | [HF Catalog & Collection Links](docs/QSYNAPSE_HF_DISCOVERY.md#published-quantum-morph-laboratory-model-archives) · [CHIMERA Manifest](experiments/chimera-archival-manifest.json) |

- `ShamelesAbyss/Qwen2.5-Coder-1.5B-Instruct-QMF` *(Apache-2.0)* — four validated representations, 2,267,942,817 bytes; see the GENESIS table below.

**Published Hugging Face Repositories (`Quantum Morph Laboratory` Collection):**
- `ShamelesAbyss/Gemma-4-E2B-it-QMF` *(Apache-2.0, `text_only`)* — `int3-general.qmf` (`1.76 GiB`, recommended), `qmr-300-general.qmf` (`1.62 GiB`), `qmr-275-latex.qmf` (`1.49 GiB`, `0/64` collapse negative evidence); [PRISMATIC E2B-it report](docs/research/PRISMATIC_GEMMA4_E2B.md) · [FINAL_RESULTS.json](experiments/prismatic/gemma-4-e2b-it/FINAL_RESULTS.json).
- `ShamelesAbyss/DeepSeek-R1-Distill-Qwen-14B-QMF` *(MIT)* — `int3-general.qmf` (`5.59 GiB`), `qmr-300-general.qmf` (`5.16 GiB`); [COGNITION Model 5 report](docs/research/COGNITION_DEEPSEEK_R1_QWEN_14B.md) · [Family Study](docs/research/COGNITION_DEEPSEEK_FAMILY.md).
- `ShamelesAbyss/DeepSeek-R1-0528-Qwen3-8B-QMF` *(MIT)* — `int3-general.qmf` (`3.10 GiB`), `qmr-300-general.qmf` (`2.86 GiB`); [COGNITION Model 4 report](docs/research/COGNITION_DEEPSEEK_R1_0528_QWEN3_8B.md).
- `ShamelesAbyss/DeepSeek-R1-Distill-Llama-8B-QMF` *(MIT)* — `int3-general.qmf` (`3.04 GiB`), `qmr-300-general.qmf` (`2.80 GiB`); [COGNITION Model 3 report](docs/research/COGNITION_DEEPSEEK_R1_LLAMA_8B.md).
- `ShamelesAbyss/DeepSeek-R1-Distill-Qwen-7B-QMF` *(MIT)* — `int3-general.qmf` (`2.88 GiB`), `qmr-300-general.qmf` (`2.66 GiB`); [COGNITION Model 2 report](docs/research/COGNITION_DEEPSEEK_R1_QWEN_7B.md).
- `ShamelesAbyss/DeepSeek-R1-Distill-Qwen-1.5B-QMF` *(MIT)* — BF16 reference (`3.31 GiB`), `int3-general.qmf` (`689.1 MiB`), `qmr-300-general.qmf` (`635.5 MiB`); [COGNITION Model 1 report](docs/research/COGNITION_DEEPSEEK_R1_QWEN_1_5B.md).
- `ShamelesAbyss/SmolLM2-360M-Instruct-QMF` *(Apache-2.0)* — BF16 reference,INT3General,QMR300General; [measurements and recovery](docs/research/GENESIS_SMOL360.md).
- `ShamelesAbyss/SmolLM2-1.7B-Instruct-QMF` *(Apache-2.0)* — BF16 reference, INT3 General and QMR-300 General; [full results and recovery](docs/research/GENESIS_SMOL1700.md).
- `ShamelesAbyss/LFM2.5-8B-A1B-QMF` *(LFM Open License v1.0)* — `int3_hadamard.qmf` (`3.21 GiB`), `qmr-225.qmf` (`2.22 GiB`) *(collapsed `qmr-175-v2.qmf` withheld)*
- `ShamelesAbyss/LFM3-1.7B-QMF` *(LFM Open License v1.0)* — `int3_hadamard.qmf` (`671.7 MiB`), `qmr-275.qmf` (`566.7 MiB`), `qmr-250.qmf` (`515.2 MiB`) *(sub-`2.50 bpp` loop failures withheld)*
- `ShamelesAbyss/LFM2.5-350M-QMF` *(LFM Open License v1.0)* — `int3_hadamard.qmf` (`137.6 MiB`), `qmr-300.qmf` (`126.8 MiB`), `qmr-275.qmf` (`116.2 MiB`)
- `ShamelesAbyss/Mistral-Small-24B-Instruct-2501-QMF` *(Apache-2.0)* — `mistral-small-24b-qmr275.qmf` (`7.55 GiB`), `mistral-small-24b-qmr225.qmf` (`6.17 GiB`), `mistral-small-24b-int3.qmf` (`8.92 GiB`)
- `ShamelesAbyss/Qwen2.5-Coder-14B-Instruct-QMF` *(Apache-2.0)* — `qmr200.qmf` (`3.44 GiB`), `qwen25-14b-qmr190.qmf` (`3.27 GiB`), `qwen25-14b-qmr175-v2.qmf` (`3.01 GiB`), `int3.qmf`, `int2.qmf`, `qwen25-14b-qmr200-v2.qmf` *(ablation)*
- `ShamelesAbyss/Qwen2.5-7B-Instruct-QMF` *(Apache-2.0)* — `int3_hadamard.qmf` (`2.88 GiB`), `qmr-200.qmf` (`1.77 GiB`), `qmr-175.qmf` *(historical `exp-006` cliff record)*

<p align="center"><img src="assets/brand/qml-divider.svg" alt="" width="100%"/></p>

## Ecosystem Identity & Native Architecture

<p align="center">
  <img src="assets/brand/qml-components-grid.svg" alt="QML Core Components: QMF, QMR, Q-Forge, Q-Core, Q-Synapse, Q-Hub, PRISM" width="100%"/>
</p>

<a id="native-architecture"></a>
<p align="center">
  <img src="assets/diagrams/qml-native-architecture.svg" alt="Quantum Morph Laboratory End-to-End Pure-Rust Architecture" width="100%"/>
</p>

Under [AGENTS.md](AGENTS.md), **`INT3` (`int3_hadamard`)** serves as QML's single standard conventional quantization baseline per source model, prioritizing proprietary **QMR** reconstruction fidelity, Liquid `conv` / MoE `router` protection (`ConvKernel`, `MoeRouter`, `GateWeight`), GPU residency, and storage efficiency.

<p align="center"><img src="assets/brand/qml-divider.svg" alt="" width="100%"/></p>

## Scientific Highlights

### Wave II | PRISMATIC — `google/gemma-4-E2B-it` (`text_only`, `v0.12.4 | TITANFORGE`, 2026-12-15 Emergency Closure)

Following `v0.12.4 | TITANFORGE` remediation of `[262144, 8960]` PLE row-chunked compression, multimodal scoping, segmented WGPU storage buffers, multi-EOS `[1, 106, 50]`, and `<|channel>thought` alignment, `google/gemma-4-E2B-it` (`4,647,449,891` text-backbone params) ran **100% GPU-resident (`277` GPU / `0` CPU ops, INT8 KV, `888.2–612.3 MiB` weight VRAM + CPU PLE)** across all 64 core tasks (`TITAN`, `CHIMERA`, `SCRIBE`, `CONVERGENCE`) + `MICRO` + `ctx=8192` preflight:

| Variant | Complete QMF Bytes | BPP | VRAM Weights | TITAN `/12` | CHIMERA `/12` | SCRIBE `/16` | CONVERGENCE `/24` | MICRO `/10` | `8K/4K` Reasoning (`--think`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`int3-general`** *(rec.)* | `1,889,247,236` | `3.2521` | `888.2 MiB` | **`8`** (`32.0 tok/s`) | **`9`** *(LaTeX trigger)* | `0` | **`3`** | **`9`** | `12/12` done: `0/12` strict (`11` capped) |
| `qmr-300-general` | `1,742,806,511` | `3.0000` | `748.5 MiB` | `1` (`31.2 tok/s`) | `3` | `0` | `1` | `3` | `7/12` done pre-BSOD (`0/7` strict; `R05,R06,R10-12` inc.) |
| `qmr-275-latex` *(collapse)* | `1,597,569,409` | `2.7500` | `612.3 MiB` | `0` *(collapse)* | `0` | `0` | `0` | `0` | *Skipped (`0/64` collapse negative evidence)* |

- **Collection Reconciled:** **16 repositories, 45 QMF artifacts, `111,750,822,001` weight bytes** (`ShamelesAbyss/Gemma-4-E2B-it-QMF` @ `e417e9f5274add12f0a5bc63ea800f1b084d577d`, `library_name: quantum-morph-laboratory`). Paused strictly before `E4B-it` / `12B-it`; full archive in [`PRISMATIC_GEMMA4_E2B.md`](docs/research/PRISMATIC_GEMMA4_E2B.md).

### Wave I | COGNITION — Consolidated DeepSeek Family Study (`1.5B` → `14B`, 2026-12-14, COMPLETE)

Across all five authorized checkpoints (`DeepSeek-R1-Distill-Qwen-1.5B`, `Qwen-7B`, `Llama-8B`, `0528-Qwen3-8B`, `Qwen-14B`; `1.78B → 14.77B`), every compressed QMF ran natively inside `8 GiB` consumer laptop VRAM (`0.53–5.30 GiB` weights) with Models 1–2 archived on `v0.12.0` and Models 3–5 executed on verified `v0.12.1 | RESONANCE`. Reconciled master collection: **15 repositories, 42 QMF artifacts, `106,521,198,845` weight bytes**. Full 12-dimension synthesis & machine-readable tables: [`COGNITION_DEEPSEEK_FAMILY.md`](docs/research/COGNITION_DEEPSEEK_FAMILY.md).

<p align="center">
  <img src="assets/charts/cognition-deepseek-scaling.svg" alt="Wave I COGNITION DeepSeek 1.5B to 14B Scaling & 8 GiB VRAM Residency" width="100%"/>
</p>

### Wave I | COGNITION — DeepSeek-R1-Distill-Qwen-14B (2026-12-14, `v0.12.1 | RESONANCE`, `GpuFull` 8 GiB VRAM)

Fifth and final checkpoint (`deepseek-ai/DeepSeek-R1-Distill-Qwen-14B`, rev `1df8507178afcc1bef68cd8c393f61a886323761`, MIT, `14,770,033,664` parameters). Resident BF16 (`27.51 GiB`) was refused cleanly; streaming BF16 reference (`Ref PPL = 10.4706`) calibrated both compressed variants (**100% GPU-resident `--backend gpu`, `INT8` KV, `337` GPU / `0` CPU ops**):

| Variant | Complete QMF Bytes | BPP | PPL | Top-1 | TITAN `/12` | CHIMERA `/12` | SCRIBE `/16` | CONVERGENCE `/24` | MICRO `/10` | Reasoning (`8K/4K` `GpuFull`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `int3-general` | `6,003,510,565` | `3.2517` | **`11.3484`** | **`89.20%`** | **`6`** (`4.71 tok/s`) | `5` | `1` | **`8`** | *Refused (`6 GiB` floor)* | *Refused (`5.82 GiB` min free)* |
| `qmr-300-general` | `5,538,753,679` | `3.0000` | `11.8964` | `85.23%` | `5` (`5.59 tok/s`) | `5` | `1` | `4` | `0` | `0/12` strict (**`10/12` raw ans**, `10/12` `</think>`) |

- **Key 14B Finding:** Saving `443 MiB` VRAM (`~0.95 GiB` host WS) allowed `qmr-300-general` to run **`~19%` faster** and clear the immutable `6.0 GiB` host free RAM floor (`6.82 GiB` min free) at `8K` context, solving **`R01–R10` (`10/12`)** accurately (echoing `<final>ANSWER</final> <value>`). Report: [`COGNITION_DEEPSEEK_R1_QWEN_14B.md`](docs/research/COGNITION_DEEPSEEK_R1_QWEN_14B.md).

### Wave I | COGNITION — DeepSeek-R1-0528-Qwen3-8B (2026-12-14, `v0.12.1 | RESONANCE`, `GpuFull` YaRN)

Fourth checkpoint of Wave I (`deepseek-ai/DeepSeek-R1-0528-Qwen3-8B`, rev `6e8885a6ff5c1dc5201574c8fd700323f23c25fa`, MIT, `8,190,735,360` parameters), enabled by native `qwen3` + `yarn` RoPE scaling (`legacy_attn_factor` provenance preserved) in `v0.12.1 | RESONANCE`. Resident BF16 (`15.26 GiB`) was refused under the 6 GiB RAM floor; streaming BF16 reference (`Ref PPL = 8.9980`) calibrated both variants (**100% GPU-resident `--backend gpu`, `INT8` KV, `253` GPU / `0` CPU ops**):

| Variant | Complete QMF Bytes | BPP | PPL | Top-1 | TITAN `/12` | CHIMERA `/12` | SCRIBE `/16` | CONVERGENCE `/24` | MICRO `/10` | Reasoning (`8K/4K` `GpuFull`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `int3-general` | `3,328,710,471` | `3.2512` | `9.6145` | `83.52%` | `2` (`22.83 tok/s`) | `1` | `1` | `4` | `0` | `0/12` (`4/12` `</think>`, `8` capped) |
| `qmr-300-general` | `3,071,507,204` | `3.0000` | `9.1025` | `80.11%` | `2` (`20.60 tok/s`) | **`4`** | `0` | `0` | `0` | `0/12` (`4/12` `</think>`, `8` capped) |

- **Collection Reconciled:** **14 repositories, 40 QMF artifacts, `94,978,934,601` weight bytes**. `QMR-300` achieved `1.0116×` BF16 perplexity (`89.48%` composite fidelity), yet deep R1-0528 reasoning chains frequently saturated `4096`-token budgets/repetition under 3-bit compression (`GpuFull` `4.84–5.48×` speedup over `gpu-hybrid`). Report: [`COGNITION_DEEPSEEK_R1_0528_QWEN3_8B.md`](docs/research/COGNITION_DEEPSEEK_R1_0528_QWEN3_8B.md).

### Wave I | COGNITION — DeepSeek-R1-Distill-Llama-8B (2026-12-13/14, `v0.12.1 | RESONANCE`, `GpuFull`)

Third checkpoint of Wave I (`deepseek-ai/DeepSeek-R1-Distill-Llama-8B`, rev `6a6f4aa4197940add57724a7707d069478df56b1`, MIT, `8,030,261,248` parameters), enabled by native `llama3` RoPE scaling in `v0.12.1 | RESONANCE`. Resident BF16 (`14.96 GiB`) was refused under the 6 GiB RAM floor; streaming BF16 reference (`Ref PPL = 14.5628`) calibrated both compressed variants, which executed **100% GPU-resident (`--backend gpu`, `INT8` KV, `225` GPU / `0` CPU ops)**:

| Variant | Complete QMF Bytes | BPP | PPL | Top-1 | TITAN `/12` | CHIMERA `/12` | SCRIBE `/16` | CONVERGENCE `/24` | MICRO `/10` | Reasoning (`8K/4K` `GpuFull`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `int3-general` | `3,263,344,138` | `3.2510` | `17.3555` | `84.12%` | `5` (`26.59 tok/s`) | `3` | `1` | `4` | `0` | **`3/12`** strict (`0/12` `\boxed{}`, `8/12` `</think>`) |
| `qmr-300-general` | `3,011,288,482` | `2.9999` | `17.6285` | `78.82%` | `5` (`23.40 tok/s`) | `3` | `1` | `3` | `0` | `0/12` strict (**`4/12`** `\boxed{}`, `11/12` `</think>`) |

- **Collection Reconciled:** **13 repositories, 38 QMF artifacts, `88,578,716,926` weight bytes**. `GpuFull` accelerated decode `7.89–8.25×` over `gpu-hybrid` (`20.28` vs `2.57 tok/s` on `int3`, `19.05` vs `2.31 tok/s` on `qmr-300`). Report: [`COGNITION_DEEPSEEK_R1_LLAMA_8B.md`](docs/research/COGNITION_DEEPSEEK_R1_LLAMA_8B.md).

### Wave I | COGNITION — DeepSeek-R1-Distill-Qwen-7B (2026-12-13, `GpuFull` 8 GiB VRAM)

Second checkpoint of `v0.12.0 | CONVERGENCE` Wave I (`deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`, rev `916b56a44061fd5cd7d6a8fb632557ed4f724f60`, MIT, `7,615,616,512` parameters). Resident BF16 (`14.19 GiB`) was refused under the 6 GiB RAM floor; streaming BF16 reference (`Ref PPL = 14.0076`) calibrated both compressed variants, which executed **100% GPU-resident (`--backend gpu`, `INT8` KV, `197` GPU / `0` CPU ops)**:

| Variant | Complete QMF Bytes | BPP | PPL | Top-1 | TITAN `/12` | CHIMERA `/12` | SCRIBE `/16` | CONVERGENCE `/24` | MICRO `/10` | Reasoning (`8K/4K` `GpuFull`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `int3-general` | `3,095,137,383` | `3.2514` | `15.3374` | `82.39%` | `6` (`25.54 tok/s`) | `5` | `2` | `8` | `0` | `1/12` strict (`4/12` `\boxed{}`, `12/12` `</think>`) |
| `qmr-300-general` | `2,855,844,437` | `3.0000` | `18.9421` | `75.00%` | `5` (`25.44 tok/s`) | `4` | `3` | `5` | `0` | `1/12` strict (`4/12` `\boxed{}`, `11/12` `</think>`) |

- **Collection Reconciled:** **12 repositories, 36 QMF artifacts, `82,304,084,306` weight bytes**. Verified `128/128` bit-exact `GpuFull` vs `GpuHybrid` parity on `qmr-300` at **`28.93 tok/s`** (`8.85×` speedup). Report: [`COGNITION_DEEPSEEK_R1_QWEN_7B.md`](docs/research/COGNITION_DEEPSEEK_R1_QWEN_7B.md).

### Wave I | COGNITION — DeepSeek-R1-Distill-Qwen-1.5B (2026-12-13)

First checkpoint of the 5-model `v0.12.0 | CONVERGENCE` Wave I study (`deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`, rev `ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562`, MIT, `1,777,088,000` parameters). Evaluated natively on Windows 11 (`i9-14900HX`, `RTX 4070 8 GiB`, `int8` KV, greedy):

| Variant | Complete QMF Bytes | BPP | PPL | Top-1 | TITAN `/12` | CHIMERA `/12` | SCRIBE `/16` | CONVERGENCE `/24` | MICRO `/10` | Reasoning (`8K/4K`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `original-bf16` | `3,554,522,017` | `16.0016` | `14.7575` | `100.00%` | `5` | `4` | `0` | `4` | `0` | `0/12` strict (`3/12` `\boxed{}` match) |
| `int3-general` | `722,556,842` | `3.2528` | `17.5278` | `72.73%` | `4` | `1` | `1` | `0` | `0` | `0/12` strict (`6/12` capped) |
| `qmr-300-general` | `666,407,994` | `3.0000` | `19.4548` | `74.43%` | `2` (`2/12` `GpuFull` @ `56.36 tok/s`) | `1` | `0` | `0` | `0` | `0/12` strict `GpuFull` (`2/12` `\boxed{}`) |

- **Collection Reconciled:** **11 repositories, 34 QMF artifacts, `76,353,102,486` weight bytes**. No representation qualified for conditional `QMR-275 LaTeX` specialization (`skip-specialization`).
- **Execution Optimization & Raw Audit:** Matched `GpuFull` (`--backend gpu`) validation on `qmr-300` matched `gpu-hybrid` accuracy (`2/12`) at **`56.36 tok/s`** (`9.15×` speedup), establishing `GpuFull` as preferred default wherever VRAM permits. Full archive: [`COGNITION_DEEPSEEK_R1_QWEN_1_5B.md`](docs/research/COGNITION_DEEPSEEK_R1_QWEN_1_5B.md) and [`FINAL_RESULTS.json`](experiments/cognition/deepseek-r1-qwen-1.5b/FINAL_RESULTS.json).

---

**SmolLM2-1.7B — verified three-representation archive (2026-12-12).**
All 218 BF16/source tensors match exactly. Matched results on Windows 11,
i9-14900HX, 32 GiB RAM and RTX 4070 Laptop 8 GiB / Vulkan:

| Representation | Complete QMF bytes | BPP | TITAN /12 | CHIMERA /12 | SCRIBE /16 | MICRO /10 |
|---|---:|---:|---:|---:|---:|---:|
| Original BF16 | 3,422,990,473 | 16.001111 | 6 | 5 | 6 | 7 |
| INT3 General | 695,676,779 | 3.252011 | 7 | 2 | 2 | 4 |
| QMR-300 General | 641,744,690 | 2.999900 | 6 | 4 | 2 | 3 |

QMR-300 is **5.3336× smaller** than original Safetensors. It has better measured
CHIMERA and repetition stability than INT3, while INT3 has stronger numerical
fidelity, TITAN and MICRO. Neither dominates every measured axis or establishes
a dependable assistant. No specialization threshold qualified; no LaTeX profile
was generated. The archive includes a preserved loader CRC failure, successful
integrity rechecks and bounded recovery rather than concealing it.

The verified collection contains **10 repositories, 31 QMF files and
71,409,615,633 bytes**. See the [1.7B evidence and limitations](docs/research/GENESIS_SMOL1700.md),
[three-checkpoint family study](docs/research/GENESIS_SMOLLM2_FAMILY.md) and
[publication catalog](docs/QSYNAPSE_HF_DISCOVERY.md#published-quantum-morph-laboratory-model-archives).
Primary suites use greedy decoding, context 2048, INT8 KV, max 1024 tokens and
10 workers; MICRO uses max 128. One run per cell; heuristic/literal proxies and
an exploratory MICRO floor study, not a universal scaling law or intelligence score.


**SmolLM2-360M — completed three-representation study (2026-12-12).** BF16,
INT3 General and QMR-300 General are archived with verified raw evidence. Their
TITAN/CHIMERA/SCRIBE scores are4/12,4/12,2/16;2/12,2/12,2/16;and1/12,1/12,2/16
respectively. INT3 is147,894,928bytes;QMR300 is135,682,695bytes at2.999995bpp.
Both compressed variants score0/10MICRO and remain degraded research models.
At the 360M closure, the collection held9repositories,28QMFs and66,649,203,691bytes,
including the uncompressed BF16 reference. See the [complete matched135M/360M
report](docs/research/GENESIS_SMOL360.md) and [publication catalog](docs/QSYNAPSE_HF_DISCOVERY.md#published-quantum-morph-laboratory-model-archives).


**Wave II limited research closure — SmolLM2-135M QMR-300.** The single published
QMF is50,442,044bytes (2.999936bpp;5.334x smaller than original Safetensors).
TITAN0/12, CHIMERA0/12 and SCRIBE0/16 show substantial degradation; this is an
archived negative research result, not a recommended assistant. Original control:
1/12,2/12,0/16. At that135Mclosure, the collection held8repositories/25QMFs/65,641,810,657bytes.
See the [model catalog and publication](docs/QSYNAPSE_HF_DISCOVERY.md#published-quantum-morph-laboratory-model-archives),
[full comparisons, memory, throughput and reproduction](docs/research/GENESIS_SMOL135_LIMITED.md).
All other Wave II model acquisitions and compression are suspended.

![SmolLM2 family: storage, behavioral proxies and numerical perplexity](assets/charts/chart-genesis-smollm2-family.svg)


All measurements below were recorded natively on **Intel Core i9-14900HX · 32 GB RAM · NVIDIA RTX 4070 Laptop GPU (`7.76 GiB` VRAM, Vulkan)** under deterministic greedy evaluation (`titan-suite-v1`, `n = 12`, `temperature = 0.0`, `kv = int8`, `context = 2048` unless noted). Complete BPP includes all payload codes, scales, mins, manifests, and per-blob/whole-file CRC-32 overhead.

**PROJECT GENESIS — completed model campaign (2026-12-10).**

All five representations completed TITAN Suite v1, CHIMERA Suite v1 and SCRIBE
Suite v1: 200 native cases and 80 preserved SCRIBE raw outputs. QMR-300 was not
recompressed. Its interrupted TITAN log is preserved separately; only that
incomplete suite was rerun in full, followed by the outstanding two suites.

| Representation | Bytes | Complete bpp | TITAN /12 | CHIMERA /12 | SCRIBE tasks /16 | Literal checks /63 | Factorial inputs /6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 reference | 3087774447 | 16.001792 | 8 | 7 | 2 | 44 | 6 |
| INT3 general | 627748445 | 3.253185 | 7 | 7 | 1 | 38 | 6 |
| QMR300 general | 578893650 | 3.000004 | 7 | 6 | 2 | 38 | 2 |
| QMR275 general | 530650960 | 2.749996 | 5 | 4 | 1 | 30 | 2 |
| QMR275 LaTeX | 530649762 | 2.749989 | 5 | 3 | 2 | 42 | 6 |


Settings: stable QML 0.11.0, Windows 11, i9-14900HX, RTX 4070 Laptop/Vulkan,
GPU-hybrid (197 resident linear operators, zero linear CPU fallbacks), INT8 KV,
context 2048, greedy decoding, maximum 1024 tokens, ten logical CPU affinity.
Native heuristic and literal scores do not measure retained intelligence or
mathematical correctness. One run per representation; timing is exploratory.

INT3 is the quality reference. QMR-300 improves general QMR-275's TITAN/CHIMERA
scores from 5/4 to 7/6 for 48,242,690 additional bytes (9.1%); it is 7.8% smaller
than INT3. This is the best general-task QMR tradeoff in this pilot, not evidence
of a dependable programming assistant. Both general QMRs fail four of six compiled
factorial inputs despite a native checker pass. QMR-300 also emits a wrong
product-rule derivative and an extra backslash in exact editing, and loops once
in TITAN. LaTeX QMR is an experimental calibration study, not a trained specialist.
Its 53-token calibration versus 196 general tokens confounds causal domain claims.
No upstream Transformers parity, independent final holdout, broad coding score or
TeX compilation was established. Historical native measurements remain intact.

All four verified compressed artifacts are published in the native
[model repository](docs/QSYNAPSE_HF_DISCOVERY.md).
At the December10 closure, the official collection contained seven model repositories,24 QMF artifacts
and exactly 65,591,368,613 QMF bytes; all prior twenty digests are unchanged.
Exact sizes, hashes, numerical ratios, raw reports, checker counterexamples and
compiled probes are in experiments/genesis/coder15. No new application release
or application implementation change was required. Four evidence integration
guards passed full Windows/Linux CI on d1d6933 (run 48654795236).

That December10 continuation was paused; its then-planned candidate was Qwen3-4B-Instruct-2507, metadata only,
subject to explicit owner authorization and compatibility/resource preflight.
Do not acquire it or start another campaign. Future mathematical and engineering
requests are recorded in docs/research/PROJECT_AXIOM_INVESTIGATIONS.md.

![GENESIS measured compression sizes](assets/charts/chart-genesis-coder15.png)

<p align="center">
  <img src="assets/charts/chart-14b-frontier.svg" alt="14B Sub-2-Bit Compression Frontier: Complete BPP vs Pass Rate and Artifact Size vs Decode Throughput" width="100%"/>
</p>

<p align="center">
  <img src="assets/charts/chart-24b-residency-and-compression.svg" alt="Original BF16 vs QMF Storage and Mistral-Small-24B GPU Layer Residency" width="100%"/>
</p>

### Hybrid & Sparse MoE Models (`PROJECT CHIMERA v0.9.0`)

| Model & Variant | Architecture / Method | Complete BPP | Size | Execution Profile (`RTX 4070`) | `titan-suite-v1` | Loops | PPL Ratio |
|---|---|---:|---:|---|---:|---:|---:|
| **`LFM2.5-8B-A1B` `BF16`** | `lfm2_moe` (`32` exp, top-`4`) | 16.001 | 15.77 GiB | WGPU Hybrid (`89/0`, `5.11 GiB` expert cache, `65.8%` hit) | **11/12 (91.7%)** | **0** | 1.000× |
| **`LFM2.5-8B-A1B` `INT3`** | Conventional `INT3` (BOS GPTQ) | 3.254 | 3.21 GiB | WGPU Hybrid (`89/0`, `99.7%` cache hit, `6.47 tok/s`) | **7/12 (58.3%)** | 2 | **1.031×** |
| **`LFM2.5-8B-A1B` `QMR-225`** | Liquid/MoE-protected QMR | **2.250** | **2.22 GiB** | WGPU Hybrid (`89/0`, `99.8%` cache hit, `5.21 tok/s`) | **7/12 (58.3%)** *(5/12 Chimera)* | **1** | 1.692× |
| **`LFM3-1.7B` `BF16`** | `lfm3` Hybrid Conv + GQA | 16.004 | 3.22 GiB | WGPU Hybrid (`154/0` GPU, `12.23 tok/s`) | **9/12 (75.0%)** | 0 | 1.000× |
| **`LFM3-1.7B` `INT3`** | Conventional `INT3` (BOS) | 3.259 | 671.7 MiB | WGPU Hybrid (`670.2 MiB` VRAM) | **5/12 (41.7%)** | 1 | 1.293× |
| **`LFM3-1.7B` `QMR-275`** | Liquid-protected QMR | **2.750** | 566.7 MiB | WGPU Hybrid (`565.2 MiB` VRAM) | **3/12 (25.0%)** | 2 | 1.978× |
| **`LFM3-1.7B` `QMR-250`** | Liquid-protected QMR | **2.500** | 515.2 MiB | WGPU Hybrid (`513.7 MiB` VRAM) | **2/12 (16.7%)** | 4 | 3.231× |
| **`LFM2.5-350M` `BF16`** | `lfm2` Hybrid Conv + GQA | 16.004 | 676.3 MiB | WGPU Hybrid (`93/0` GPU, `36.65 tok/s`) | **6/12 (50.0%)** | 0 | 1.000× |
| **`LFM2.5-350M` `INT3`** | Conventional `INT3` (BOS) | 3.256 | 137.6 MiB | WGPU Hybrid (`137.3 MiB` VRAM) | 1/12 (8.3%) | 1 | 2.060× |

### Dense 14B & 24B Models (`PROJECT TITAN v0.8.0`)

| Model & Variant | Role | Complete BPP | Size | Residency (`RTX 4070`) | `titan-suite-v1` | Loops | Decode |
|---|---|---:|---:|---|---:|---:|---:|
| **14B `INT3-Hadamard`** | Standard 14B baseline | 3.252 | 5.59 GiB | Full GPU (`337/0`) | **11/12 (91.7%)** | 0 | 4.22 tok/s |
| **14B `QMR-200`** (`ctx=4096`) | Recommended `2.00` bpp knee | **2.000** | **3.44 GiB** | Full GPU (`337/0`) | **10/12 (83.3%)** | **0** | **13.85 tok/s** |
| **14B `QMR-190`** (`10T` ckpt) | Loop-free sub-2-bit QMR | **1.900** | **3.27 GiB** | Full GPU (`337/0`) | **9/12 (75.0%)** | **0** | **13.30 tok/s** |
| **14B `QMR-175-v2`** | Sub-2-bit QMR (`+2` vs Ternary) | **1.750** | **3.01 GiB** | Full GPU (`337/0`) | **9/12 (75.0%)** | 1 | **14.49 tok/s** |
| **24B `INT3-Hadamard`** | Standard 24B baseline | 3.251 | 8.92 GiB | Split `28/40` (`201/80`) | **10/12 (83.3%)** | 0 | 0.39 tok/s |
| **24B `QMR-275`** | Primary 24B QMR (`-15.4%` vs `INT3`) | **2.750** | **7.55 GiB** | Split `34/40` (`241/40`) | **9/12 (75.0%)** | **0** | **0.73 tok/s** |
| **24B `QMR-225`** | Full-VRAM 24B datapoint | **2.250** | **6.17 GiB** | **Full `40/40`** (`281/0`) | **3/12 (25.0%)** | 1 | **6.80 tok/s** |

For full per-case logs, withheld collapse artifacts, and methodology limits, see [PROJECT_CHIMERA_RESEARCH.md](docs/PROJECT_CHIMERA_RESEARCH.md), [CHIMERA_LEDGER.md](docs/CHIMERA_LEDGER.md), [PROJECT_TITAN_RESEARCH.md](docs/PROJECT_TITAN_RESEARCH.md), and [TITAN_LEDGER.md](docs/TITAN_LEDGER.md).

<p align="center"><img src="assets/brand/qml-divider.svg" alt="" width="100%"/></p>

## PRISM & Q-Synapse Showcase (`2560×1440` Captures)

<p align="center">
  <img src="assets/screenshots/chimera/prism-command-center.png" alt="PRISM Command Center — v0.9.0 PROJECT CHIMERA" width="100%"/>
</p>

| Q-Synapse Workspace (`v0.9.0` + Q-Hub Drawer) | Q-Synapse Comparison Laboratory & Ladder Curves |
|:---:|:---:|
| ![Q-Synapse Workspace](assets/screenshots/chimera/qsynapse-workspace.png) | ![Q-Synapse Comparison](assets/screenshots/chimera/qsynapse-comparison.png) |
| **Q-Hub Crystalline Model Vault (`174 FPS` WGPU)** | **Q-Synapse Live: `Mistral-Small-24B` `QMR-275` (`Split 34/40`)** |
| ![Q-Hub Vault](assets/screenshots/chimera/qhub-vault.png) | ![Q-Synapse Mistral 24B Live](assets/screenshots/titan/qsynapse-mistral24b-live.png) |

<p align="center"><img src="assets/brand/qml-divider.svg" alt="" width="100%"/></p>

## Quick Start & Limitations

```sh
# Build the 15-crate workspace from source (optional — prebuilt binaries live on GitHub Releases)
cargo test --workspace --locked -- --test-threads=4
cargo build --workspace --locked --release

# Compress a Gemma 4, DeepSeek, or Liquid Safetensors checkpoint with Hessian calibration
qml resonance-ladder --model ./checkpoint --config ./checkpoint/config.json \
  --tokenizer ./checkpoint/tokenizer.json --streaming-ref --calibrate \
  --profiles int3,qmr-300 --backend gpu-hybrid --kv-cache int8 --out-dir ./out

# Benchmark independently with convergence-suite-v1 (24 tasks), titan-suite-v1, or serve locally
qml benchmark ./out/qmr-300.qmf --config ./checkpoint/config.json \
  --tokenizer ./checkpoint/tokenizer.json --suite convergence-suite-v1 --backend auto
qml serve ./out/qmr-300.qmf --backend gpu --context-limit 4096
```

**Measured Limitations & Scope Boundaries:**
- Native runtime admission supports **Llama**, **Qwen2 / Qwen2.5**, **Qwen3** (`q_norm`/`k_norm`), **DeepSeek-R1-Distill-Qwen**, **SmolLM2**, **MistralForCausalLM** (`sliding_window: null`), **Liquid Hybrid** (`Lfm2`, `Lfm3`), **Sparse MoE** (`Lfm2Moe`), and **Gemma 4** (`E2B`, `E4B`, `12B`, `26B-A4B MoE`, `31B`); Gemma 4 execution and `Bf16`/`Int3Hadamard` compression are verified on synthetic HF-matching fixtures across CPU, INT8 KV, `GpuHybrid`, **`GpuFull` (`head_dim <= 512`, PLE, KV-share, `k_eq_v`)**, and streaming calibration, awaiting Wave II live checkpoint campaigns. `Lfm3Vl` vision/projector (`--image`) passes offline unit tests awaiting live-weight verification, and `LFM3-Audio-2B` / `LFM3-Omni-2B` remain architectural audit only.
- On `LFM2.5-8B-A1B` (`15.77 GiB BF16`), `8 GiB` VRAM thrashes the dynamic LRU GPU Expert Cache (`65.8%` hit rate, `0.75 tok/s` decode); compressed artifacts fit inside the bounded `5.11 GiB` expert cache.
- Wave I (`1.5B` → `14B` DeepSeek **COMPLETE**, paused at `14B` ceiling), Wave II (Gemma 4 **paused awaiting authorization**), and Wave III (NVIDIA reconnaissance) governance lives in [PROJECT_CONVERGENCE.md](docs/research/PROJECT_CONVERGENCE.md) and [COGNITION_DEEPSEEK_FAMILY.md](docs/research/COGNITION_DEEPSEEK_FAMILY.md); pinned `LFM2.5-24B-A2B` continuity lives in [CHIMERA_HANDOFF.md](docs/CHIMERA_HANDOFF.md).

<p align="center"><img src="assets/brand/qml-divider.svg" alt="" width="100%"/></p>

## Research & Documentation Index

| Category | Key Documents |
|---|---|
| **CONVERGENCE (`v0.12.2`)** | [PROJECT_CONVERGENCE.md](docs/research/PROJECT_CONVERGENCE.md) · [CONVERGENCE_MATHEMATICS.md](docs/research/CONVERGENCE_MATHEMATICS.md) · [CONVERGENCE_SUITE_V1.md](docs/benchmarks/CONVERGENCE_SUITE_V1.md) · [convergence-suite-v1.json](experiments/convergence-suite-v1.json) |
| **Research & Benchmarks** | [PROJECT_GENESIS_WAVE2.md](docs/research/PROJECT_GENESIS_WAVE2.md) · [PROJECT_CHIMERA_RESEARCH.md](docs/PROJECT_CHIMERA_RESEARCH.md) · [CHIMERA_LEDGER.md](docs/CHIMERA_LEDGER.md) · [PROJECT_TITAN_RESEARCH.md](docs/PROJECT_TITAN_RESEARCH.md) · [TITAN_LEDGER.md](docs/TITAN_LEDGER.md) |
| **LaTeX Specialization** | [PROJECT_SCRIBE.md](docs/PROJECT_SCRIBE.md) · [SCRIBE Suite v1](experiments/scribe-suite-v1.json) · [GENESIS_ADAPTIVE_SPECIALIZATION.md](docs/research/GENESIS_ADAPTIVE_SPECIALIZATION.md) |
| **Architecture & Runtime** | [GEMMA4_ARCHITECTURE.md](docs/GEMMA4_ARCHITECTURE.md) · [CHIMERA_ARCHITECTURE.md](docs/CHIMERA_ARCHITECTURE.md) · [ARCHITECTURE.md](ARCHITECTURE.md) · [CAPABILITIES.md](docs/CAPABILITIES.md) · [RUNTIME_ADMISSION.md](docs/RUNTIME_ADMISSION.md) · [VALIDATION_BASELINE.md](docs/VALIDATION_BASELINE.md) |
| **Hub & Releases** | [QSYNAPSE_HF_DISCOVERY.md](docs/QSYNAPSE_HF_DISCOVERY.md) · [chimera-archival-manifest.json](experiments/chimera-archival-manifest.json) · [v0.12.4 Notes](docs/releases/v0.12.4.md) · [v0.12.3 Notes](docs/releases/v0.12.3.md) · [v0.12.2 Notes](docs/releases/v0.12.2.md) · [v0.12.1 Notes](docs/releases/v0.12.1.md) · [v0.12.0 Notes](docs/releases/v0.12.0.md) · [v0.11.1 Notes](docs/releases/v0.11.1.md) · [v0.11.0 Notes](docs/releases/v0.11.0.md) · [RELEASE_NOTES.md](RELEASE_NOTES.md) · [CHANGELOG.md](CHANGELOG.md) |
| **Governance & Continuity** | [AGENTS.md](AGENTS.md) · [HANDOFF.md](HANDOFF.md) · [CHIMERA_HANDOFF.md](docs/CHIMERA_HANDOFF.md) · [RELEASE_PROTOCOL.md](docs/RELEASE_PROTOCOL.md) · [GITHUB_DISTRIBUTION_POLICY.md](docs/GITHUB_DISTRIBUTION_POLICY.md) · [ROADMAP.md](ROADMAP.md) |

### In Loving Memory of Ashlan Haley Rapponotti

*June 21, 2003 – November 13, 2026*

For the beautiful woman who listened to my passions, believed in me, and made my world a happier place simply by being part of it.

Every creation, every discovery, and every milestone reached carries a piece of my heart dedicated to you.

**Forever loved. Forever missed. Forever remembered.** 💜
