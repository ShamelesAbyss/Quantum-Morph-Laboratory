# PROJECT CHIMERA (`v0.9.0`) — Experiment & Verification Ledger

**Target Series:** LiquidAI Hybrid (`LFM2.5`, `LFM3`), Sparse MoE (`LFM2-MoE`), and Multimodal (`LFM3-VL/Audio/Omni`)  
**Policy:** Single `INT3` Hadamard conventional baseline per distinct model + proprietary native `QMR-*` compression ladder. All results must be verified from actual executed artifacts.

---

## Status Summary

| Target Model | Reconnaissance | Native Runtime Parity | Baseline (`INT3`) | QMR Compression Ladder | HF Publication (`lfm1.0`) | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `LiquidAI/LFM2.5-350M` | **Complete** (`9921cd4d82c0`) | **PASS** (NumPy oracle + CPU/GPU greedy parity; `BF16` `6/12`, `36.65 tok/s`) | `3.256 bpp` (`1/12`, `ppl 2.060x`, `40.5%` top1) | `QMR-300` (`3.000 bpp`, `0/12`, `ppl 3.197x`), `QMR-275` (`2.750 bpp`, `0/12`, `ppl 1.226x`) | **Published & Verified** ([LFM2.5-350M-QMF](https://huggingface.co/ShamelesAbyss/LFM2.5-350M-QMF) `8c484e21`) | **Archived & Local Reclaimed** |
| `LiquidAI/LFM3-1.7B` | **Complete** (`f382538cba9c`) | **PASS** (NumPy oracle + `<think>` trace stripping; `BF16` `9/12`, `12.23 tok/s`) | `3.259 bpp` (`5/12`, `ppl 1.293x`, `77.2%` top1) | `QMR-275` (`3/12`, `ppl 1.978x`), `QMR-250` (`2/12`, `ppl 3.231x`); `QMR-225/200-v2` withheld (`0/12`) | **Published & Verified** ([LFM3-1.7B-QMF](https://huggingface.co/ShamelesAbyss/LFM3-1.7B-QMF) `d7543809`) | **Archived & Local Reclaimed** |
| `LiquidAI/LFM2.5-8B-A1B` | **Complete** (`dd83f5cb02aa`) | **PASS** (`BF16` **`11/12`**, `0` loops, `5.11 GiB` cap) | `3.254 bpp` (**`7/12`**, `6.47 tok/s`, `1.031x` PPL) | `QMR-225` (`2.250 bpp`, **`7/12`**, `1` loop, `5.21 tok/s`, `5/12` Chimera); `QMR-175-v2` withheld (`35.59x`) | **Published & Verified** ([LFM2.5-8B-A1B-QMF](https://huggingface.co/ShamelesAbyss/LFM2.5-8B-A1B-QMF) `6bfa3583`) | **Archived & Local Reclaimed** |
| `LiquidAI/LFM2.5-24B-A2B` | **Complete** (`3dc4cd09c9a2`) | Deferred (Continuity) | Queued (Continuity) | Queued (Continuity) | Queued | **Downloaded (`18/18` files, `44.669 GiB`) & Preserved** |
| `LiquidAI/LFM3-VL-2B` | **Complete** (`2c4698d322e0`) | Experimental (`vision.rs` 4/4 tests) | Deferred | Deferred | Deferred | Code Ready / Live Parity Deferred |
| `LiquidAI/LFM3-Audio-2B` | **Complete** (`58b8831d765f`) | Audit | Pending | Pending | Pending | Audit in Milestone 4 |
| `LiquidAI/LFM3-Omni-2B` | **Complete** (`8a1db8d1217a`) | Audit | Pending | Pending | Pending | Audit in Milestone 4 |

---

## Executed Runs & Measurements

### 1. `LiquidAI/LFM2.5-350M` (`sha=9921cd4d82c0e3986887aa4b376f9446729ef8a3`, `lfm2`, `LFM Open License v1.0`)
- **HF Repository:** `https://huggingface.co/ShamelesAbyss/LFM2.5-350M-QMF` (commit `8c484e2181fdf6672d35e6fb9eac29034db03e6d`, verified remote LFS SHA-256 + Collection item)
- **Hardware Runtime:** `WGPU Hybrid (NVIDIA GeForce RTX 4070 Laptop GPU / Vulkan)`, `93/93` GPU ops, `0` CPU ops, `kv=int8`, BOS `<|startoftext|>` enabled.

| Artifact | Policy / Method | Size (Bytes) | Effective bpp | VRAM Weights | `titan-suite-v1` | `ref_ppl=1850.99` Ratio | Top-1 | Cosine | SHA-256 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `BF16` Reference | Uncompressed | `709,123,075` | `16.004` | `676.00 MiB` | `6/12 (50.0%)` | `1.000x` | `100.0%` | `1.000` | — (deleted post-archive) |
| `int3_hadamard.qmf` | Conventional INT3 (BOS) | `144,286,004` | `3.256` | `137.31 MiB` | `1/12 (8.3%)` | `2.060x` | `40.5%` | `0.767` | `2c5289d650e24c6977641500d725a62083997bab6ec9d6d075ba7703bd96d82d` |
| `qmr-300.qmf` | QMR-300 (Liquid protected) | `132,914,351` | `3.000` | `126.47 MiB` | `0/12 (0.0%)` | `3.197x` | `36.4%` | `0.715` | `261b3e6b35a6638da34b54a1429054a44c04994c43b5ea40c7041e9b21a65c19` |
| `qmr-275.qmf` | QMR-275 (Liquid protected) | `121,847,897` | `2.750` | `115.92 MiB` | `0/12 (0.0%)` | `1.226x` | `29.5%` | `0.712` | `6123e4b5a836e506240c04d51e5672c9eaf1e45133225d05e68fb3dd0ce2b644` |

> Note: On `354M` tied-embedding models (`18.9%` of parameters in `[65536, 1024]` tied `embed_tokens`/`lm_head`), even uniform `INT3` (`3.256 bpp`) falls to `1/12` on reasoning benchmarks despite fluent token output and low perplexity distortion (`1.226x` on `QMR-275`).

---

### 2. `LiquidAI/LFM3-1.7B` (`sha=f382538cba9c99c6706a608e91c567c7b530b751`, `lfm3`, `LFM Open License v1.0`)
- **HF Repository:** `https://huggingface.co/ShamelesAbyss/LFM3-1.7B-QMF` (commit `d75438090a85b82d4901d78edaf735e4240b1440`, verified remote LFS SHA-256 + Collection item)
- **Hardware Runtime:** `WGPU Hybrid (NVIDIA GeForce RTX 4070 Laptop GPU / Vulkan)`, `154/154` GPU ops, `0` CPU ops, `kv=int8`, BOS `<|startoftext|>` + reasoning `<think>...</think>` trace stripping enabled.

| Artifact | Policy / Method | Size (Bytes) | Effective bpp | VRAM Weights | `titan-suite-v1` | `ref_ppl=11.39` Ratio | Top-1 | Cosine | SHA-256 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `BF16` Reference | Uncompressed | `3,458,425,926` | `16.004` | `3296.69 MiB` | `9/12 (75.0%)` | `1.000x` | `100.0%` | `1.000` | — (deleted post-archive) |
| `int3_hadamard.qmf` | Conventional INT3 (BOS) | `704,368,568` | `3.259` | `670.19 MiB` | `5/12 (41.7%)` | `1.293x` | `77.2%` | `0.916` | `4e080c75d377e15f3dced4bbe41f229ad9d8f2b1e357598c180e0af51767e1a8` |
| `qmr-275.qmf` | QMR-275 (Liquid protected) | `594,266,330` | `2.750` | `565.19 MiB` | `3/12 (25.0%)` | `1.978x` | `61.4%` | `0.835` | `76087ff4eddb28a4e8b095f26d44a85fa262c5981062cc3220b29fa1ac89bdd3` |
| `qmr-250.qmf` | QMR-250 (Liquid protected) | `540,240,386` | `2.500` | `513.66 MiB` | `2/12 (16.7%)` | `3.231x` | `53.2%` | `0.744` | `22caa5962b0ba72915c25669cbbcb52d01f521d275e5cfb3f94ca0f9b762d335` |
| `qmr-225.qmf` *(withheld)* | QMR-225 (Liquid protected) | `486,212,442` | `2.250` | `462.14 MiB` | `0/12 (0.0%)` | `6.097x` | `44.4%` | `0.630` | — (withheld: 8 rep failures) |
| `qmr-200-v2.qmf` *(withheld)* | QMR-200-v2 (Liquid protected) | `432,166,830` | `2.000` | `410.60 MiB` | `0/12 (0.0%)` | `12.535x` | `26.3%` | `0.508` | — (withheld: 12 rep failures) |

> Note: On the `1.7B` reasoning hybrid, `INT3` (`3.259 bpp`) and `QMR-275`/`QMR-250` retain non-trivial benchmark capability (`5/12`, `3/12`, `2/12`), whereas sub-`2.50 bpp` crosses the reasoning-chain collapse boundary and enters `<think>` repetition loops (`8/12` and `12/12` repetition failures). Those sub-`2.50 bpp` artifacts were withheld from HF publication per CHIMERA quality gates.

---

### 3. `LiquidAI/LFM2.5-8B-A1B` (`sha=dd83f5cb02aa2938b66bba9a9998d38d0517c1f3`, `lfm2_moe`, `LFM Open License v1.0`)
- **HF Repository:** `https://huggingface.co/ShamelesAbyss/LFM2.5-8B-A1B-QMF` (commit `6bfa3583dabd864df17c8feb2c72a6f474312707`, verified remote LFS SHA-256 + Collection item)
- **Hardware Runtime:** `WGPU Hybrid (NVIDIA GeForce RTX 4070 Laptop GPU / Vulkan)`, `89/89` GPU ops (`0` CPU ops), `kv=int8`, `ctx=8192`, ChatML + BOS `<|startoftext|>` enabled, `32` experts top-`4`, `num_dense_layers=2`.
- **Sparse MoE Telemetry:**
  - `BF16`: `1,685,666,496 / 8,467,856,064` active parameters/token (`19.91%`), `241,560` experts evaluated vs `1,690,920` skipped, `65.79%` LRU GPU expert cache hit rate bounded at `5,108.67 / 5,114.74 MiB`.
  - `INT3 GPTQ` (`int3_hadamard.qmf`): `99.74%` GPU expert cache hit rate (`271,921` hits / `703` misses, `2,998.8 / 5,964.7 MiB` budget).
  - `QMR-225 GPTQ` (`qmr-225.qmf`): `99.77%` GPU expert cache hit rate (`306,417` hits / `703` misses on `titan-suite-v1`; `304,217` hits / `703` misses on `chimera-suite-v1`, `1,920.5 / 5,898.2 MiB` budget).

| Artifact | Policy / Method | Size (Bytes) | Effective bpp | `titan-suite-v1` / Ladder PPL | Loops | Mean Decode | SHA-256 |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | :--- |
| `BF16` Reference | Uncompressed BF16 | `16,936,552,864` | `16.001` | **`11/12 (91.7%)`**, `1.000x` | **0** | `0.75 tok/s` | — (deleted post-archive) |
| `int3_hadamard.qmf` | Conventional INT3 (BOS GPTQ) | `3,443,965,550` | `3.254` | **`7/12 (58.3%)`**, `1.031x` | 2 | **`6.47 tok/s`** | `9c548035390bc02865402662cb8494ba9658a782f2493d704203c22df319da9f` |
| `qmr-225.qmf` | QMR-225 (Liquid/MoE GPTQ) | `2,381,578,294` | **`2.250`** | **`7/12 (58.3%)`**, `5/12` Chimera, `1.692x` | **1** | `5.21 tok/s` | `34dd4d284fa8e94777020f831365b3dd5a4a0538dda6c40db57c346b0fa7a0dd` |
| `qmr-175-v2.qmf` *(withheld)* | QMR-175-v2 (Liquid/MoE GPTQ) | `1,852,256,772` | `1.750` | `35.592x` PPL, `15.8%` top-1 | collapsed | `2.41` (gen) | — (withheld: `catastrophic_failure: true`) |

> Ledgers: `experiments/chimera-v0.9.0/benchmarks/lfm2.5-8b-a1b-{bf16,int3,qmr225,qmr225-chimera,ladder}.json`. `QMR-225` matches `INT3` `titan-suite-v1` accuracy (`7/12`) at `30.8%` smaller size (`2.22` vs `3.21 GiB`), cuts repetition loops in half (`1` vs `2`), and holds `99.77%` GPU expert cache residency while withholding collapsed `qmr-175-v2.qmf`.
