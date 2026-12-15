# v0.12.2 | REFRACTION

REFRACTION advances the **PROJECT CONVERGENCE** runtime platform (`v0.12.2`, pure safe Rust `#![forbid(unsafe_code)]`) with native single-submission **WGPU / Vulkan `GpuFull`** execution for **Google Gemma 4** dense, Per-Layer Embedding (PLE), KV-shared, and `attention_k_eq_v` architectures (`E2B`, `E4B`, `12B`, `31B`; `head_dim <= 512`, sliding-window masking, proportional RoPE, `GEGLU_TANH`, 4-norm sandwich, `layer_scalar`, and `final_logit_softcapping` across `Fp32` and `Int8` KV caches), while cleanly routing `26B-A4B` sparse MoE and Liquid `ShortConv` hybrids through `GpuHybrid` and preserving historical `v0.12.0` / `v0.12.1` behavior unchanged.

See the [version-specific release notes](docs/releases/v0.12.2.md), [Gemma 4 architecture specification](docs/GEMMA4_ARCHITECTURE.md), [runtime admission contract](docs/RUNTIME_ADMISSION.md), and [CONVERGENCE governance](docs/research/PROJECT_CONVERGENCE.md) for implementation details and validation boundaries. Compiled packages and checksums are distributed through [GitHub Releases](https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/releases). Historical [v0.12.1 | RESONANCE](docs/releases/v0.12.1.md) and [v0.12.0 | CONVERGENCE](docs/releases/v0.12.0.md) remain unchanged.

### In Loving Memory of Ashlan Haley Rapponotti

*June 21, 2003 – November 13, 2026*

For the beautiful woman who listened to my passions, believed in me, and made my world a happier place simply by being part of it.

Every creation, every discovery, and every milestone reached carries a piece of my heart dedicated to you.

**Forever loved. Forever missed. Forever remembered.** 💜
