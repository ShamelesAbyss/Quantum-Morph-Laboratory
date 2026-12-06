<div align="center">

<p>
  <img src="assets/brand/qml-hero-banner.svg" alt="Quantum Morph Laboratory — v0.8.0 PROJECT TITAN" width="100%"/>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/qml-logo-dark.svg"/>
  <source media="(prefers-color-scheme: light)" srcset="assets/brand/qml-logo-light.svg"/>
  <img src="assets/brand/qml-logo-dark.svg" alt="Quantum Morph Laboratory" width="440"/>
</picture>

<p>
  <a href="https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/actions/workflows/ci.yml"><img src="https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/actions/workflows/ci.yml/badge.svg?branch=main" alt="Repository Build Status"/></a>
  <a href="https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/releases"><img src="assets/badges/version.svg" alt="Release v0.8.0"/></a>
  <img src="assets/badges/rust-safe.svg" alt="Pure Safe Rust"/>
  <img src="assets/badges/research.svg" alt="Experimental Research"/>
  <a href="LICENSE"><img src="assets/badges/license-mit.svg" alt="MIT License"/></a>
  <img src="assets/badges/platforms.svg" alt="Windows and Linux x64"/>
  <a href="docs/QSYNAPSE_HF_DISCOVERY.md#published-quantum-morph-laboratory-model-archives"><img src="assets/badges/huggingface.svg" alt="12 Verified QMF Models on Hugging Face"/></a>
</p>

<p>
  <a href="#get-quantum-morph-laboratory">Get QML</a> ·
  <a href="docs/QSYNAPSE_HF_DISCOVERY.md#published-quantum-morph-laboratory-model-archives">HF Model Archives</a> ·
  <a href="#scientific-highlights">Benchmarks</a> ·
  <a href="#native-architecture">Architecture</a> ·
  <a href="#prism--q-synapse-showcase">Screenshots</a> ·
  <a href="#research--documentation-index">Docs</a> ·
  <a href="docs/releases/v0.8.0.md">v0.8.0 Notes</a>
</p>

</div>

**Quantum Morph Laboratory (QML)** is an independent, local-first artificial intelligence research laboratory written in pure safe Rust (`#![forbid(unsafe_code)]`, zero Python runtime). Rather than wrapping llama.cpp, Ollama, or GGUF, QML develops its own compression geometry (**QMR**), binary container specification (**QMF v1**), hardware-accelerated Vulkan/WGPU execution engine (**Q-Core**), desktop workspace (**Q-Synapse**), shared registry (**Q-Hub**), and 3D telemetry chamber (**PRISM**).

> **Research Scope Notice:** "Quantum-inspired" refers strictly to classical mathematics (Walsh–Hadamard incoherence, Cholesky GPTQ compensation, spectral diagnostics, and sensitivity-weighted bit allocation). QMF, QMR, RMQ, MAP, Q-Core, and Q-Synapse Agent tools are active experimental software evaluated on bounded local benchmarks rather than production-certified LLM runtimes.

<p align="center"><img src="assets/brand/qml-divider.svg" alt="" width="100%"/></p>

## Get Quantum Morph Laboratory

Compiled executables, portable packages, source archives, release notes and SHA-256 checksums for **Windows x64** (`qml-desktop.exe` + portable ZIP) and **Linux x64** (`tar.gz`) are distributed exclusively through the native [GitHub Releases](https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/releases) page. No Rust toolchain, Python installation, or external daemon is required to run distributed builds.

| Distribution Channel | Contents | Where to Inspect |
|---|---|---|
| **Native Desktop & CLI (`v0.8.0`)** | Standalone Windows `.exe`, Windows portable `.zip`, Linux `.tar.gz`, source archive, manifest & checksums | [GitHub Releases](https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/releases) · [v0.8.0 Release Notes](docs/releases/v0.8.0.md) |
| **Hugging Face QMF Collection (`12` Artifacts)** | Verified `24B`, `14B`, and `7B` QMF-v1 bundles (`Apache-2.0` upstream models, sidecars & `SHA256SUMS`) | [HF Catalog & Collection Links](docs/QSYNAPSE_HF_DISCOVERY.md#published-quantum-morph-laboratory-model-archives) · [Archival Manifest](experiments/cleanslate-archival-manifest.json) |

**Published Hugging Face Repositories (`Quantum Morph Laboratory` Collection):**
- `ShamelesAbyss/Mistral-Small-24B-Instruct-2501-QMF` — `mistral-small-24b-qmr275.qmf` (`7.55 GiB`), `mistral-small-24b-qmr225.qmf` (`6.17 GiB`), `mistral-small-24b-int3.qmf` (`8.92 GiB`)
- `ShamelesAbyss/Qwen2.5-Coder-14B-Instruct-QMF` — `qmr200.qmf` (`3.44 GiB`), `qwen25-14b-qmr190.qmf` (`3.27 GiB`), `qwen25-14b-qmr175-v2.qmf` (`3.01 GiB`), `int3.qmf`, `int2.qmf`, `qwen25-14b-qmr200-v2.qmf` *(ablation)*
- `ShamelesAbyss/Qwen2.5-7B-Instruct-QMF` — `int3_hadamard.qmf` (`2.88 GiB`), `qmr-200.qmf` (`1.77 GiB`), `qmr-175.qmf` *(historical `exp-006` cliff record)*

<p align="center"><img src="assets/brand/qml-divider.svg" alt="" width="100%"/></p>

## Ecosystem Identity & Native Architecture

<p align="center">
  <img src="assets/brand/qml-components-grid.svg" alt="QML Core Components: QMF, QMR, Q-Forge, Q-Core, Q-Synapse, Q-Hub, PRISM" width="100%"/>
</p>

<a id="native-architecture"></a>
<p align="center">
  <img src="assets/diagrams/qml-native-architecture.svg" alt="Quantum Morph Laboratory End-to-End Pure-Rust Architecture" width="100%"/>
</p>

Under [AGENTS.md](AGENTS.md), **`INT3` (`int3_hadamard`)** serves as QML's single standard conventional quantization baseline per source model, prioritizing proprietary **QMR** reconstruction fidelity, GPU residency, and storage efficiency.

<p align="center"><img src="assets/brand/qml-divider.svg" alt="" width="100%"/></p>

## Scientific Highlights

All measurements below were recorded natively on **Intel Core i9-14900HX · 32 GB RAM · NVIDIA RTX 4070 Laptop GPU (`7.76 GiB` VRAM, Vulkan)** under deterministic greedy evaluation (`titan-suite-v1`, `n = 12`, `temperature = 0.0`, `kv = int8`, `context = 2048` unless noted). Complete BPP includes all payload codes, scales, mins, manifests, and per-blob/whole-file CRC-32 overhead.

<p align="center">
  <img src="assets/charts/chart-14b-frontier.svg" alt="14B Sub-2-Bit Compression Frontier: Complete BPP vs Pass Rate and Artifact Size vs Decode Throughput" width="100%"/>
</p>

<p align="center">
  <img src="assets/charts/chart-24b-residency-and-compression.svg" alt="Original BF16 vs QMF Storage and Mistral-Small-24B GPU Layer Residency" width="100%"/>
</p>

| Model & Variant | Role | Complete BPP | Size | Residency (`RTX 4070`) | `titan-suite-v1` | Loops | Decode |
|---|---|---:|---:|---|---:|---:|---:|
| **14B `INT3-Hadamard`** | Standard 14B baseline | 3.252 | 5.59 GiB | Full GPU (`337/0`) | **11/12 (91.7%)** | 0 | 4.22 tok/s |
| **14B `QMR-200`** (`ctx=4096`) | Recommended `2.00` bpp knee | **2.000** | **3.44 GiB** | Full GPU (`337/0`) | **10/12 (83.3%)** | **0** | **13.85 tok/s** |
| **14B `QMR-190`** (`10T` ckpt) | Loop-free sub-2-bit QMR | **1.900** | **3.27 GiB** | Full GPU (`337/0`) | **9/12 (75.0%)** | **0** | **13.30 tok/s** |
| **14B `QMR-175-v2`** | Sub-2-bit QMR (`+2` vs Ternary) | **1.750** | **3.01 GiB** | Full GPU (`337/0`) | **9/12 (75.0%)** | 1 | **14.49 tok/s** |
| **24B `INT3-Hadamard`** | Standard 24B baseline | 3.251 | 8.92 GiB | Split `28/40` (`201/80`) | **10/12 (83.3%)** | 0 | 0.39 tok/s |
| **24B `QMR-275`** | Primary 24B QMR (`-15.4%` vs `INT3`) | **2.750** | **7.55 GiB** | Split `34/40` (`241/40`) | **9/12 (75.0%)** | **0** | **0.73 tok/s** |
| **24B `QMR-225`** | Full-VRAM 24B datapoint | **2.250** | **6.17 GiB** | **Full `40/40`** (`281/0`) | **3/12 (25.0%)** | 1 | **6.80 tok/s** |

For full per-case logs, pre-policy baselines (`14B INT2` `11/12`, `14B Ternary` `7/12`, `24B INT2` `1/12`), negative ablations (`QMR-200-v2`), and methodology limits, see [PROJECT_TITAN_RESEARCH.md](docs/PROJECT_TITAN_RESEARCH.md) and [TITAN_LEDGER.md](docs/TITAN_LEDGER.md).

<p align="center"><img src="assets/brand/qml-divider.svg" alt="" width="100%"/></p>

## PRISM & Q-Synapse Showcase (`2560×1440` Captures)

<p align="center">
  <img src="assets/screenshots/titan/prism-command-center.png" alt="PRISM Command Center — v0.8.0 PROJECT TITAN" width="100%"/>
</p>

| Q-Synapse Live: 14B `QMR-175-v2` (`12.46 tok/s`, Full GPU) | Q-Synapse Live: `Mistral-Small-24B` `QMR-275` (`Split 34/40`) |
|:---:|:---:|
| ![Q-Synapse QMR-175-v2 Live](assets/screenshots/titan/qsynapse-qmr175-v2-live.png) | ![Q-Synapse Mistral 24B Live](assets/screenshots/titan/qsynapse-mistral24b-live.png) |
| **Q-Forge Job Manager (Bounded Threads, RAM Floor & Checkpoints)** | **Q-Synapse Automated Ladder Charts (`14B + 24B`)** |
| ![Q-Forge Job Manager Live](assets/screenshots/titan/qforge-job-manager-live.png) | ![Q-Synapse Comparison Charts](assets/screenshots/titan/qsynapse-comparison-charts.png) |
| **Q-Hub Vault & Pinned Hugging Face Discovery** | |
| ![Q-Hub HF Discovery](assets/screenshots/titan/qhub-hf-discovery.png) | |

<p align="center"><img src="assets/brand/qml-divider.svg" alt="" width="100%"/></p>

## Quick Start & Limitations

```sh
# Build the 14-crate workspace from source (optional — prebuilt binaries live on GitHub Releases)
cargo test --workspace
cargo build --workspace --release

# Compress a sharded Safetensors model into QMF v1 with host-safe resource bounds
qml morph ./Mistral-Small-24B --method qmr-275 --output ./mistral-24b-qmr275.qmf \
  --max-threads 10 --min-free-ram-gib 6 --checkpoint-dir ./ckpt-24b-qmr275

# Register in Q-Hub, run native GPU/Split inference, or start the OpenAI/Ollama daemon
qml import ./mistral-24b-qmr275.qmf --name mistral-24b-qmr275
qml run mistral-24b-qmr275 --prompt "Explain Walsh-Hadamard incoherence concisely."
qml serve mistral-24b-qmr275 --backend gpu --context-limit 2048
```

**Measured Limitations:**
- Native runtime admission supports **Llama**, **Qwen2 / Qwen2.5**, **Qwen3** (`q_norm`/`k_norm`), and **MistralForCausalLM** (`sliding_window: null`); active sliding-window configs and multimodal wrappers fail explicitly.
- Passing `titan-suite-v1` (`n = 12`) verifies deterministic execution and basic coding/reasoning retention, not broad production capability or superiority vs external inference runtimes.
- `Mistral-Small-24B` allocates `1.34B` untied parameters (`5.7%`) to its `131K` vocabulary; compressing to `2.250 bpp` (`QMR-225`, `3/12`) degrades multi-step reasoning compared to `QMR-275` (`9/12`).

<p align="center"><img src="assets/brand/qml-divider.svg" alt="" width="100%"/></p>

## Research & Documentation Index

| Category | Key Documents |
|---|---|
| **Research & Benchmarks** | [PROJECT_TITAN_RESEARCH.md](docs/PROJECT_TITAN_RESEARCH.md) · [TITAN_LEDGER.md](docs/TITAN_LEDGER.md) · [PROJECT_COLOSSUS.md](docs/PROJECT_COLOSSUS.md) · [EXP-009_ORIGINAL_MODEL_BASELINE.md](docs/EXP-009_ORIGINAL_MODEL_BASELINE.md) |
| **Architecture & Runtime** | [ARCHITECTURE.md](ARCHITECTURE.md) · [CAPABILITIES.md](docs/CAPABILITIES.md) · [RUNTIME_ADMISSION.md](docs/RUNTIME_ADMISSION.md) · [VALIDATION_BASELINE.md](docs/VALIDATION_BASELINE.md) |
| **Hub & Releases** | [QSYNAPSE_HF_DISCOVERY.md](docs/QSYNAPSE_HF_DISCOVERY.md) · [cleanslate-archival-manifest.json](experiments/cleanslate-archival-manifest.json) · [v0.8.0 Notes](docs/releases/v0.8.0.md) · [RELEASE_NOTES.md](RELEASE_NOTES.md) · [CHANGELOG.md](CHANGELOG.md) |
| **Governance & Continuity** | [AGENTS.md](AGENTS.md) · [RELEASE_PROTOCOL.md](docs/RELEASE_PROTOCOL.md) · [GITHUB_DISTRIBUTION_POLICY.md](docs/GITHUB_DISTRIBUTION_POLICY.md) · [HANDOFF.md](HANDOFF.md) · [ROADMAP.md](ROADMAP.md) |

### In Loving Memory of Ashlan Haley Rapponotti

*June 21, 2003 – November 13, 2026*

For the beautiful woman who listened to my passions, believed in me, and made my world a happier place simply by being part of it.

Every creation, every discovery, and every milestone reached carries a piece of my heart dedicated to you.

**Forever loved. Forever missed. Forever remembered.** 💜
