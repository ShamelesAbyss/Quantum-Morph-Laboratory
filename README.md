<div align="center">

# Quantum Morph Laboratory

### **v0.8.0 | PROJECT TITAN — Adaptive Evolution**

**Don't just compress intelligence. Transform its representation.**

<a href="https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/actions/workflows/ci.yml"><img src="https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/actions/workflows/ci.yml/badge.svg?branch=main" alt="Repository Build Status"/></a>
![Public Version v0.8.0](assets/badges/version.svg)
![Experimental Research](assets/badges/research.svg)

*Proprietary Sub-3-Bit Neural Compression · Native Vulkan/WGPU & CPU Inference · Pure Safe Rust (`#![forbid(unsafe_code)]`)*

[Latest Public Releases](https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/releases) ·
[Technical Research Report](docs/PROJECT_TITAN_RESEARCH.md) ·
[Experiment Ledger](docs/TITAN_LEDGER.md) ·
[Architecture](ARCHITECTURE.md)

</div>

---

## Overview

**Quantum Morph Laboratory (QML)** is an independent, local-first artificial intelligence ecosystem written in **100% pure safe Rust** (`#![forbid(unsafe_code)]`, zero Python runtime dependencies). Rather than wrapping external inference backends or conventional formats, QML builds its own end-to-end compression, container, GPU compute, runtime, and desktop stack:

- **Q-Forge & Proprietary QMR (`Quantum-Morph Resonance`):** Behavior-weighted, sensitivity-calibrated mixed-precision and rank/ternary/Hadamard transformations (`QMR-175-v2`, `QMR-190`, `QMR-200`, `QMR-225`, `QMR-275`) packed into deterministic, CRC-32 + SHA-256 verified **QMF v1** containers (`64 GiB` container ceiling).
- **Resource-Bounded Checkpointed Compression:** Host-safe `ForgeResourcePolicy` (`--max-threads`, `--min-free-ram-gib`), atomic Pass-1 checkpointing (`resonance-pass1.ckpt.json`), cooperative Pause/Resume/Cancel, and live **Compression Job Manager** telemetry.
- **Q-Core Native Engine:** GPU-resident L1-unrolled **WGSL** matvec kernels over **Vulkan/WGPU** with automatic VRAM-fit (`Full-Resident`) and layer-split (`Split-Resident`) scheduling, **INT8 KV-cache**, prefix KV reuse, and native admission for **Llama**, **Qwen2/Qwen2.5**, **Qwen3** (`q_norm`/`k_norm`), and **MistralForCausalLM** (`[INST]` / `[SYSTEM_PROMPT]`).
- **Q-Synapse & QML Serve:** Integrated local AI workspace featuring streaming Chat, Reasoning, Experimental Agent tools, Sequential Comparison plots, shared **Q-Hub** local registry, pinned Hugging Face Safetensors/QMF discovery, and loopback **OpenAI-compatible + Ollama-compatible** HTTP APIs (`:11435`).
- **PRISM WGPU 3D Observatory:** Hardware-accelerated HDR visual instrumentation across Command Center, Q-Scope, Q-Entangle, Q-Forge Morphogenesis Chamber, Q-Behavior, and Q-Synapse.

> **Experimental Status:** QMF v0/v1, QMR, RMQ, MAP, Q-Core, Q-Genesis, and Q-Synapse Agent tools remain active research prototypes. Measurements below reflect deterministic local runs rather than claims of production LLM maturity.

---

## PROJECT TITAN Visual Showcase (`2560×1440` Native WGPU Captures)

<p align="center">
  <img src="assets/screenshots/titan/prism-command-center.png" alt="PRISM Command Center — v0.8.0 PROJECT TITAN" width="100%"/>
</p>
<p align="center"><em>PRISM Computational Observatory Command Center (v0.8.0 PROJECT TITAN, WGPU 169 FPS, RTX 4070 + 32T host telemetry).</em></p>

| Q-Synapse Live: 14B `QMR-175-v2` (3.01 GiB, `12.46 tok/s`, Full GPU) | Q-Synapse Live: `Mistral-Small-24B` `QMR-275` (`Split 34/40`, Native Python) |
|:---:|:---:|
| ![Q-Synapse QMR-175-v2 Live](assets/screenshots/titan/qsynapse-qmr175-v2-live.png) | ![Q-Synapse Mistral 24B Live](assets/screenshots/titan/qsynapse-mistral24b-live.png) |
| **Q-Forge Compression Job Manager (Bounded 10T, RAM Floor, Live Pause/Cancel)** | **Automated Compression Ladder Charts (14B + 24B Measured Curves)** |
| ![Q-Forge Job Manager Live](assets/screenshots/titan/qforge-job-manager-live.png) | ![Q-Synapse Comparison Charts](assets/screenshots/titan/qsynapse-comparison-charts.png) |
| **Q-Hub Vault & Live Hugging Face Pinned-SHA Discovery** | |
| ![Q-Hub HF Discovery](assets/screenshots/titan/qhub-hf-discovery.png) | |

---

## Verified TITAN Experimental Results (`titan-suite-v1`)

All metrics below were measured natively on **Intel Core i9-14900HX · 32 GB RAM · NVIDIA GeForce RTX 4070 Laptop GPU (7.76 GiB VRAM, Vulkan)** using deterministic `titan-suite-v1` (`12` prompts, `temperature=0.0`, `kv=int8`, `context=2048` unless noted). Under our [QMR-first & storage conservation policy](AGENTS.md), **`INT3` (`int3_hadamard`) serves as our single standard conventional baseline per source model**.

### 14B Sub-2-Bit Progression (`Qwen/Qwen2.5-Coder-14B-Instruct`, `14.77B` params)

| Variant | Representation | Complete BPP | Artifact Size | Residency | Pass Rate (`12` cases) | Loops | Mean Decode | Mean TTFT | Notes |
|---|---|---:|---:|---|---:|---:|---:|---:|---|
| **`INT3-Hadamard`** | Standard 3-bit baseline | 3.252 | 5.59 GiB | Full GPU | **11/12 (91.7%)** | 0 | 4.22 tok/s | 9,145.7 ms | Single 14B conventional baseline (`+7.4%` WGSL L1) |
| **`QMR-200`** | Proprietary QMR (`Resonance`) | **2.000** | **3.44 GiB** | Full GPU (`ctx=4096`) | **10/12 (83.3%)** | **0** | **13.85 tok/s** | **3,530.6 ms** | High-efficiency `2.00 bpp` knee |
| **`QMR-190`** | Proprietary QMR (`MapB`, 10T ckpt) | **1.900** | **3.27 GiB** | Full GPU | **9/12 (75.0%)** | **0** | **13.30 tok/s** | **3,710.9 ms** | Loop-free sub-2-bit (`mean_rel_frob=0.3653`) |
| **`QMR-175-v2`** | Proprietary QMR (`MapB`) | **1.750** | **3.01 GiB** | Full GPU | **9/12 (75.0%)** | 1 | **14.49 tok/s** | **3,529.7 ms** | **+2 tasks vs 14B Ternary (`7/12`)** at ~3.0 GiB |

### 24B Cross-Architecture Scaling (`mistralai/Mistral-Small-24B-Instruct-2501`, Apache-2.0, `23.57B` params)

| Variant | Representation | Complete BPP | Artifact Size | Residency (`GPU/CPU Ops`) | Pass Rate (`12` cases) | Loops | Mean Decode | Mean TTFT | Notes |
|---|---|---:|---:|---|---:|---:|---:|---:|---|
| **`INT3-Hadamard`** | Standard 3-bit baseline | 3.251 | 8.92 GiB | Split `28/40` (`201/80`) | **10/12 (83.3%)** | 0 | 0.39 tok/s | 107,772.3 ms | Validates `MistralForCausalLM` + `[INST]` |
| **`QMR-275`** | Proprietary QMR (`MapB`, 10T ckpt) | **2.750** | **7.55 GiB** | Split `34/40` (`241/40`) | **9/12 (75.0%)** | **0** | **0.73 tok/s** | **56,144.9 ms** | **1.86x faster decode & 1.37 GiB smaller** vs `INT3` |
| **`QMR-225`** | Proprietary QMR (`MapB`, 10T ckpt) | **2.250** | **6.17 GiB** | **Full `40/40`** (`281/0`) | **3/12 (25.0%)** | 1 | **6.80 tok/s** | **6,169.4 ms** | **3x accuracy & 5x fewer loops** vs pre-policy `int2` (`1/12`) |

Full experimental ledgers, pre-policy ablation comparisons (`QMR-200-v2` negative results, 14B `INT2`/`Ternary`, 24B `INT2`), and Windows Bugcheck `0x133` stability notes are documented in [PROJECT_TITAN_RESEARCH.md](docs/PROJECT_TITAN_RESEARCH.md) and [TITAN_LEDGER.md](docs/TITAN_LEDGER.md).

---

## Native Architecture Support & Hugging Face QMR Readiness

| Architecture | Verified Features | Status |
|---|---|---|
| **LlamaForCausalLM** | Standard RoPE, GQA, RMSNorm, ChatML / raw prompts | Native CPU + WGPU |
| **Qwen2 / Qwen2.5** | Attention QKV biases, tied/untied embeddings, ChatML (`<\|im_start\|>`) | Native CPU + WGPU |
| **Qwen3ForCausalLM** | Explicit `head_dim != hidden/heads`, per-head `q_norm`/`k_norm`, zero QKV bias | Native CPU + WGPU |
| **MistralForCausalLM** | Explicit `head_dim`, `rope_theta=1e8`, `sliding_window: null`, `[INST]`/`[SYSTEM_PROMPT]` | Native CPU + WGPU |

- **Canonical Shard Filtering:** Hugging Face checkpoint inspection skips monolithic `consolidated.safetensors` when indexed numbered shards exist.
- **Published Hugging Face QMF Archives:** Validated `24B` (`ShamelesAbyss/Mistral-Small-24B-Instruct-2501-QMF`), `14B` (`ShamelesAbyss/Qwen2.5-Coder-14B-Instruct-QMF`), and `7B` (`ShamelesAbyss/Qwen2.5-7B-Instruct-QMF`) QMF-v1 bundles (`12` verified artifacts, `LICENSE`, `ATTRIBUTION.md`, tokenizers, configs, and `SHA256SUMS`) are archived under the `Quantum Morph Laboratory` collection and searchable directly via Q-Hub; see [Published HF Catalog & Discovery](docs/QSYNAPSE_HF_DISCOVERY.md), [cleanslate-archival-manifest.json](experiments/cleanslate-archival-manifest.json), and [QSYNAPSE_HF_E2E.md](docs/QSYNAPSE_HF_E2E.md).

---

## Installation & Quick Start

Compiled executables, portable packages, source archives, release notes and SHA-256 checksums for **Windows x64** and **Linux x64** are distributed through the native GitHub [Releases](https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/releases) page. No Rust, Cargo, or Python installation is required to run published desktop or CLI builds.

### Build from Source (Rust Workspace — 14 Crates)

```sh
cargo test --workspace
cargo build --workspace --release
```

### Quick CLI Workflows

```sh
# Compress a sharded Safetensors checkpoint into proprietary QMR with host-safe resource caps
qml morph ./Mistral-Small-24B --method qmr-275 --output ./mistral-24b-qmr275.qmf \
  --max-threads 10 --min-free-ram-gib 6 --checkpoint-dir ./ckpt-24b-qmr275

# Register in shared Q-Hub vault and run interactive or single-shot GPU inference
qml import ./mistral-24b-qmr275.qmf --name mistral-24b-qmr275
qml run mistral-24b-qmr275 --prompt "Explain Hadamard incoherence concisely."

# Launch standalone OpenAI + Ollama loopback daemon (127.0.0.1:11435)
qml serve mistral-24b-qmr275 --backend gpu --context-limit 2048

# Verify deterministic accuracy and throughput
qml benchmark ./mistral-24b-qmr275.qmf --config ./config.json --tokenizer ./tokenizer.json \
  --backend gpu --context-limit 2048 --json-out bench.json
```

---

## Workspace Crates (`14` Pure-Rust Crates)

| Crate | Responsibility |
|---|---|
| `qml-core` | Core matrix/vector primitives, deterministic RNG, atomic publication, SHA-256 |
| `qml-hardware` | CPU capability probe & WGPU/Vulkan WGSL L1-unrolled matvec kernels |
| `qml-model` | Read-only Safetensors & GGUF inspection, bounded chunk streaming |
| `qml-quant` | Proprietary QMR / RMQ / MAP / Hadamard / Echo operators & byte accounting |
| `qml-format` | Deterministic QMF v0/v1 serialization (`64 GiB` default ceiling, CRC-32 + SHA-256) |
| `qml-scope` | Spectral, sensitivity & cross-layer neural anatomy diagnostics |
| `qml-behavior` | Behavior-aware RSA & layer sensitivity calibration |
| `qml-genesis` | Multi-objective evolutionary representation search |
| `qml-forge` | Resource-bounded, Pass-1 checkpointed Safetensors → QMF pipeline |
| `qml-runtime` | Native Q-Core inference engine, admission gate, INT8 KV-cache & Split/Full GPU residency |
| `qml-tokenizer` | Pure-Rust BPE tokenizer, ChatML & Mistral `[INST]`/`[SYSTEM_PROMPT]` templates |
| `qml-serve` | Q-Hub local registry, Hugging Face pinned-SHA discovery & loopback OpenAI/Ollama HTTP APIs |
| `qml-cli` | Unified `qml` scientific laboratory, Hub, benchmark, and serve CLI |
| `qml-desktop` | Native desktop application with PRISM WGPU observatory & Q-Synapse workspace |

---

## Governance & Documentation

- **Agent Policy & QMR-First Rules:** [AGENTS.md](AGENTS.md) · [MASTER_DEVELOPMENT_DIRECTIVE.md](MASTER_DEVELOPMENT_DIRECTIVE.md)
- **Capabilities & Validation:** [CAPABILITIES.md](docs/CAPABILITIES.md) · [RUNTIME_ADMISSION.md](docs/RUNTIME_ADMISSION.md) · [VALIDATION_BASELINE.md](docs/VALIDATION_BASELINE.md)
- **Release & Distribution Governance:** [RELEASE_PROTOCOL.md](docs/RELEASE_PROTOCOL.md) · [GITHUB_DISTRIBUTION_POLICY.md](docs/GITHUB_DISTRIBUTION_POLICY.md)
- **Continuity:** [HANDOFF.md](HANDOFF.md) · [CHANGELOG.md](CHANGELOG.md) · [RELEASE_NOTES.md](RELEASE_NOTES.md) · [ROADMAP.md](ROADMAP.md)

### In Loving Memory of Ashlan Haley Rapponotti

*June 21, 2003 – November 13, 2026*

For the beautiful woman who listened to my passions, believed in me, and made my world a happier place simply by being part of it.

Every creation, every discovery, and every milestone reached carries a piece of my heart dedicated to you.

**Forever loved. Forever missed. Forever remembered.** 💜
