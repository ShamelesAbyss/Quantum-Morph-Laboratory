# v0.9.2 | CHIMERA: Integrity & Reliability

**Current Release:** `v0.9.2` (`CHIMERA: Integrity & Reliability`)  
**Canonical Release Notes:** [`docs/releases/v0.9.2.md`](docs/releases/v0.9.2.md)  
**Full Change History:** [`CHANGELOG.md`](CHANGELOG.md)  
**Local Validation:** [`docs/LOCAL_VALIDATION_GUIDE.md`](docs/LOCAL_VALIDATION_GUIDE.md) · **Incident:** [`docs/incidents/2026-12-24B-CRC32.md`](docs/incidents/2026-12-24B-CRC32.md)

Compiled executables, portable packages, source archives, release notes and SHA-256 checksums are available through the repository's [GitHub Releases section](https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/releases).

> **Research Scope:** Quantum Morph Laboratory remains experimental research software (`#![forbid(unsafe_code)]`, zero Python runtime). The 24B Resonance-ladder `QMF CRC-32 checksum mismatch` incident is **awaiting local confirmation**: this release adds located, classified integrity diagnostics and safer defaults, but does not claim the original failure is resolved. Multimodal `Lfm3Vl` still awaits live-weight validation; `LFM3-Audio-2B` and `LFM3-Omni-2B` remain architectural audit only.

---

## Release Summary (`v0.9.2`)

- **Located Integrity Failures (`qml-format`):** CRC-32 mismatches report stage, owner, byte offset/length, expected and observed CRCs, and a `persistent` / `unstable` class. Scratch-to-stage copies are verified per blob with bounded re-reads; validation strength is unchanged or stricter.
- **Ladder Resource Safety (`qml-cli`):** `resonance-ladder` now honours scratch, checkpoint, thread, free-RAM and temporary-storage limits, and places scratch on the output volume by default.
- **Sharded Calibration Cache (`qml-quant`):** profiles over the 512 MiB envelope budget persist as provenance-bound, SHA-256-verified shard sets instead of being silently dropped.
- **Archival Audit:** corrected `LFM2.5-350M-QMF` `qmr-300.qmf` checksum and added manifest regression tests ([`docs/archival/HF_INVENTORY_AUDIT_2026-12.md`](docs/archival/HF_INVENTORY_AUDIT_2026-12.md)).

### In Loving Memory of Ashlan Haley Rapponotti

*June 21, 2003 – November 13, 2026*

For the beautiful woman who listened to my passions, believed in me, and made my world a happier place simply by being part of it.

Every creation, every discovery, and every milestone reached carries a piece of my heart dedicated to you.

**Forever loved. Forever missed. Forever remembered.** 💜
