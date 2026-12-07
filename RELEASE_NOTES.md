# v0.9.1 | CHIMERA Security Hotfix

**Current Release:** `v0.9.1` (`CHIMERA Security Hotfix`)  
**Canonical Release Notes:** [`docs/releases/v0.9.1.md`](docs/releases/v0.9.1.md)  
**Full Change History:** [`CHANGELOG.md`](CHANGELOG.md)  
**Continuity & Preservation:** [`docs/CHIMERA_HANDOFF.md`](docs/CHIMERA_HANDOFF.md)

Compiled executables, portable packages, source archives, release notes and SHA-256 checksums are available through the repository's [GitHub Releases section](https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/releases).

> **Research Scope:** Quantum Morph Laboratory remains experimental research software (`#![forbid(unsafe_code)]`, zero Python runtime). Multimodal `Lfm3Vl` vision (`vision.rs`) passes unit tests but awaits live-weight validation; `LFM3-Audio-2B` and `LFM3-Omni-2B` remain architectural audit only (`docs/CHIMERA_ARCHITECTURE.md`).

---

## Release Summary (`v0.9.1`)

- **Security Patch (`serde_json 1.0.157`):** Updated `serde_json` from `1.0.154` to `1.0.157` in `Cargo.lock` to resolve `RUSTSEC-2026-0649` and `RUSTSEC-2026-0650` cleanly across `cargo deny check` and CI.
- **Preserved CHIMERA `v0.9.0` Architecture:** Native Liquid Hybrid (`Lfm2`, `Lfm3`), Sparse MoE (`Lfm2Moe`), bounded LRU GPU Expert Cache, architecture-aware QMR compression, `chimera-suite-v1`, Q-Hub Liquid/MoE badges, and PRISM telemetry remain unchanged.
- **Verified Hugging Face QMF Collection (`20` Artifacts):** Archived and verified `ShamelesAbyss/LFM2.5-350M-QMF`, `ShamelesAbyss/LFM3-1.7B-QMF`, and `ShamelesAbyss/LFM2.5-8B-A1B-QMF` (`LFM Open License v1.0`) in [`docs/PROJECT_CHIMERA_RESEARCH.md`](docs/PROJECT_CHIMERA_RESEARCH.md) and [`docs/CHIMERA_LEDGER.md`](docs/CHIMERA_LEDGER.md).

### In Loving Memory of Ashlan Haley Rapponotti

*June 21, 2003 – November 13, 2026*

For the beautiful woman who listened to my passions, believed in me, and made my world a happier place simply by being part of it.

Every creation, every discovery, and every milestone reached carries a piece of my heart dedicated to you.

**Forever loved. Forever missed. Forever remembered.** 💜
