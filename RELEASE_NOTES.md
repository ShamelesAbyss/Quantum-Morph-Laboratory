# v0.9.0 | PROJECT CHIMERA: Hybrid Intelligence

**Current Release:** `v0.9.0` (`PROJECT CHIMERA: Hybrid Intelligence`)  
**Canonical Release Notes:** [`docs/releases/v0.9.0.md`](docs/releases/v0.9.0.md)  
**Full Change History:** [`CHANGELOG.md`](CHANGELOG.md)  
**Continuity & Preservation:** [`docs/CHIMERA_HANDOFF.md`](docs/CHIMERA_HANDOFF.md)

Compiled executables, portable packages, source archives, release notes and SHA-256 checksums are available through the repository's [GitHub Releases section](https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/releases).

> **Research Scope:** Quantum Morph Laboratory remains experimental research software (`#![forbid(unsafe_code)]`, zero Python runtime). Multimodal `Lfm3Vl` vision (`vision.rs`) passes unit tests but awaits live-weight validation; `LFM3-Audio-2B` and `LFM3-Omni-2B` remain architectural audit only (`docs/CHIMERA_ARCHITECTURE.md`).

---

## Release Summary (`v0.9.0`)

- **Native Liquid Hybrid Execution (`Lfm2`, `Lfm3`):** Pure-safe-Rust short-gated 1D conv + GQA attention with `q_layernorm` / `k_layernorm`, layer-selective RoPE, `<|startoftext|>` BOS priming, ChatML formatting, and `<think>` reasoning trace support.
- **Native Sparse MoE & Dynamic GPU Expert Cache (`Lfm2Moe`):** Stacked `w1`/`w2`/`w3` top-k routing paired with a VRAM-bounded LRU GPU Expert Cache (~`5.11 GiB` cap on `8 GiB` RTX 4070) and live `runtime.sparse_moe` telemetry.
- **Architecture-Aware Compression (`qml-scope`, `qml-quant`):** `ConvKernel`, `MoeRouter`, and `GateWeight` sensitivity floors in `ResonanceMapB`, preserving QML's single-`INT3` conventional baseline policy (`AGENTS.md`).
- **PRISM, Q-Synapse, Q-Hub & Benchmark Upgrades:** Added Liquid/MoE identification badges, sparse/hybrid live telemetry overlays, authentic `2560x1440` CHIMERA screenshots, and the 12-case `chimera-suite-v1` benchmark suite.
- **Published Liquid QMF Bundles (`LFM Open License v1.0`):** Archived and verified `ShamelesAbyss/LFM2.5-350M-QMF` and `ShamelesAbyss/LFM3-1.7B-QMF` alongside `LFM2.5-8B-A1B` BF16 `11/12` telemetry in [`docs/PROJECT_CHIMERA_RESEARCH.md`](docs/PROJECT_CHIMERA_RESEARCH.md) and [`docs/CHIMERA_LEDGER.md`](docs/CHIMERA_LEDGER.md).

### In Loving Memory of Ashlan Haley Rapponotti

*June 21, 2003 – November 13, 2026*

For the beautiful woman who listened to my passions, believed in me, and made my world a happier place simply by being part of it.

Every creation, every discovery, and every milestone reached carries a piece of my heart dedicated to you.

**Forever loved. Forever missed. Forever remembered.** 💜
