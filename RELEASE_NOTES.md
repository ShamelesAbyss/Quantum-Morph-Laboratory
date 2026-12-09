# v0.10.1 | CONVERGENCE: Refinement

**Current Release:** `v0.10.1` (`CONVERGENCE: Refinement`)  
**Canonical Release Notes:** [`docs/releases/v0.10.1.md`](docs/releases/v0.10.1.md)  
**Full Change History:** [`CHANGELOG.md`](CHANGELOG.md)  
**Local Validation:** [`docs/LOCAL_VALIDATION_GUIDE.md`](docs/LOCAL_VALIDATION_GUIDE.md) · **Incident:** [`docs/incidents/2026-12-24B-CRC32.md`](docs/incidents/2026-12-24B-CRC32.md)

Compiled executables, portable packages, source archives, release notes and SHA-256 checksums are available through the repository's [GitHub Releases section](https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/releases).

> **Research Scope:** Quantum Morph Laboratory remains experimental research software (`#![forbid(unsafe_code)]`, zero Python runtime). The 24B Resonance-ladder `QMF CRC-32 checksum mismatch` incident is still **awaiting local confirmation**. No GPU, RTX 4070 or local-drive measurements were performed for this release. The QMF v1 schema, allocations and GPTQ defaults are unchanged.

---

## Release Summary (`v0.10.1`)

- **Release identity:** a single source (`qml_core::release`) drives every desktop version label. The app now shows `v0.10.1 PROJECT CONVERGENCE`.
- **Campaign configuration (`qml-desktop`):**
  - full-width, validated path fields
  - auto-detection of `config.json`, `tokenizer.json`, campaign name and the bundled engine
  - saved operator preferences (never the profile selection)
  - tooltips, a storage-need estimate and a full confirmation summary
- **Campaign correctness (`qml-campaign`):** out-of-range context limits are rejected before a run starts. New end-to-end tests cover calibration with benchmarks, and cancel with resume.
- **System Observatory:** measured frame-timing percentiles, VRAM reported as unavailable, and a copyable diagnostics report without personal identifiers.
- **Q-Core CPU kernels:** bit-identical INT8, INT4 and INT3/INT2 matvec optimisations. Measured on a cloud CPU: decode is 1.3–3.0× faster. GPU paths are unchanged.
- **Research only:** a GPTQ Hessian block-size API and synthetic experiment. The default stays at 64.

### In Loving Memory of Ashlan Haley Rapponotti

*June 21, 2003 – November 13, 2026*

For the beautiful woman who listened to my passions, believed in me, and made my world a happier place simply by being part of it.

Every creation, every discovery, and every milestone reached carries a piece of my heart dedicated to you.

**Forever loved. Forever missed. Forever remembered.** 💜
