# v0.8.0 | PROJECT TITAN — Adaptive Evolution

**Current Release:** `v0.8.0` (`PROJECT TITAN — Adaptive Evolution`)  
**Canonical Release Notes:** [`docs/releases/v0.8.0.md`](docs/releases/v0.8.0.md)  
**Full Change History:** [`CHANGELOG.md`](CHANGELOG.md)

Compiled executables, portable packages, source archives, release notes and SHA-256 checksums are available through the repository's [GitHub Releases section](https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/releases).

> **Research Scope:** Quantum Morph Laboratory remains experimental research software (`#![forbid(unsafe_code)]`, zero Python runtime). Results reflect bounded local deterministic evaluations (`titan-suite-v1`, `n = 12`) rather than claims of production LLM maturity.

---

## Release Summary (`v0.8.0`)

- **Host-Safe Checkpointed Compression:** Bounded `ForgeResourcePolicy` (`--max-threads`, `--min-free-ram-gib`), atomic Pass-1 checkpointing (`resonance-pass1.ckpt.json`), cooperative `Pause` / `Resume` / `Cancel`, and live Compression Job Manager telemetry.
- **24B Cross-Architecture Expansion & 64 GiB Containers:** Added native `MistralForCausalLM` (`[INST]` / `[SYSTEM_PROMPT]` chat formatting, canonical shard deduplication) and `Qwen3ForCausalLM`, plus `64 GiB` QMF v1 limits and bounded CRC-32 transient read retry.
- **L1-Unrolled WGSL Acceleration & Verified `14B` / `24B` Empirical Curves (`RTX 4070 7.76 GiB VRAM`):**
  - `14B QMR-200` (`3.44 GiB`, `ctx = 4096`): **`10/12 (83.3%)`**, `0` loops, `13.85 tok/s`.
  - `14B QMR-190` (`3.27 GiB`): **`9/12 (75.0%)`**, `0` loops, `13.30 tok/s`.
  - `14B QMR-175-v2` (`3.01 GiB`): **`9/12 (75.0%)`**, `14.49 tok/s` (`+2` tasks vs `1.727 bpp` Ternary `7/12`).
  - `24B QMR-275` (`7.55 GiB`, Split `34/40`): **`9/12 (75.0%)`**, `0` loops, `0.73 tok/s` (`15.4%` smaller and `1.86x` faster decode than `24B INT3` `8.92 GiB`, `10/12`, `0.39 tok/s`).
  - `24B QMR-225` (`6.17 GiB`, Full `40/40` GPU): **`3/12 (25.0%)`**, `1` loop, `6.80 tok/s`.
- **Archived Hugging Face QMF Collection & Research Docs:** See [`docs/PROJECT_TITAN_RESEARCH.md`](docs/PROJECT_TITAN_RESEARCH.md), [`docs/TITAN_LEDGER.md`](docs/TITAN_LEDGER.md), and [`docs/QSYNAPSE_HF_DISCOVERY.md`](docs/QSYNAPSE_HF_DISCOVERY.md).

### In Loving Memory of Ashlan Haley Rapponotti

*June 21, 2003 – November 13, 2026*

For the beautiful woman who listened to my passions, believed in me, and made my world a happier place simply by being part of it.

Every creation, every discovery, and every milestone reached carries a piece of my heart dedicated to you.

**Forever loved. Forever missed. Forever remembered.** 💜
