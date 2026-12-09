# v0.10.0 | PROJECT CONVERGENCE

**Current Release:** `v0.10.0` (`PROJECT CONVERGENCE`)  
**Canonical Release Notes:** [`docs/releases/v0.10.0.md`](docs/releases/v0.10.0.md)  
**Full Change History:** [`CHANGELOG.md`](CHANGELOG.md)  
**Local Validation:** [`docs/LOCAL_VALIDATION_GUIDE.md`](docs/LOCAL_VALIDATION_GUIDE.md) · **Incident:** [`docs/incidents/2026-12-24B-CRC32.md`](docs/incidents/2026-12-24B-CRC32.md)

Compiled executables, portable packages, source archives, release notes and SHA-256 checksums are available through the repository's [GitHub Releases section](https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/releases).

> **Research Scope:** Quantum Morph Laboratory remains experimental research software (`#![forbid(unsafe_code)]`, zero Python runtime). The 24B Resonance-ladder `QMF CRC-32 checksum mismatch` incident is still **awaiting local confirmation**. No GPU, RTX 4070 or local-drive measurements were performed for this release. Multimodal `Lfm3Vl` still awaits validation on live weights. `LFM3-Audio-2B` and `LFM3-Omni-2B` remain at the architectural-audit stage.

---

## Release Summary (`v0.10.0`)

- **Research Campaigns (`qml-campaign`):**
  - resumable, 12-stage, auditable campaigns with one directory per campaign
  - measured-only reports
  - SHA-256-verified recovery bundles and local archival manifests
- **Desktop Advanced Research Campaigns (`qml-desktop`):**
  - Q-Forge campaign controller with estimate, confirm, live stages and telemetry, Cancel, Resume and history
  - Pause is not offered because it is not supported
- **Ladder Event Protocol (`qml-cli`):** `resonance-ladder --events` provides machine-readable progress.
- **GPTQ Numerical Correction (`qml-quant`):**
  - exact Hadamard Hessian rotation for tail and multi-block calibration segments, with misaligned layouts refused
  - duplicate-tensor guard for sharded calibration
- **Release Verification:** unauthenticated public verification waits out GitHub API rate limits instead of failing.

### In Loving Memory of Ashlan Haley Rapponotti

*June 21, 2003 – November 13, 2026*

For the beautiful woman who listened to my passions, believed in me, and made my world a happier place simply by being part of it.

Every creation, every discovery, and every milestone reached carries a piece of my heart dedicated to you.

**Forever loved. Forever missed. Forever remembered.** 💜
