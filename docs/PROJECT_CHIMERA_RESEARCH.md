# PROJECT CHIMERA (`v0.9.0`) — Hybrid Intelligence Technical Research Report

**Repository:** `ShamelesAbyss/Quantum-Morph-Laboratory`  
**Hardware Platform:** Intel Core i9-14900HX (32 logical cores) · 32 GB (31.78 GiB) RAM · NVIDIA GeForce RTX 4070 Laptop GPU (`7.76 GiB` VRAM, Vulkan/WGPU) · Windows 11  
**Evaluation Harnesses:** `titan-suite-v1` (`n = 12`, greedy `temperature = 0.0`, `kv = int8`) and `chimera-suite-v1` (`n = 12` Liquid/MoE/Structured checks)  
**Licensing & Policy Governance:** Pure safe Rust (`#![forbid(unsafe_code)]`, zero Python runtime), single conventional `INT3` Hadamard baseline per source model (`AGENTS.md`), strict upstream `LFM Open License v1.0` redistribution metadata (`license: other`, `license_name: lfm1.0`).

---

## 1. Executive Summary

PROJECT CHIMERA (`v0.9.0 | Hybrid Intelligence`) extends Quantum Morph Laboratory beyond pure dense Transformer models into **LiquidAI Hybrid Convolution + GQA models** (`LFM2.5`, `LFM3`) and **Sparse Mixture-of-Experts (`Lfm2Moe`)** execution with a **VRAM-bounded dynamic LRU GPU Expert Cache** on an `8 GiB` consumer laptop GPU:

1. **Native Liquid Hybrid Execution (`lfm2`, `lfm3`):**
   - Admitted `Lfm2ForCausalLM` and `Lfm3` alternating short-gated causal 1D convolution blocks (`in_proj -> B * x -> depthwise short_conv(k=3) -> C * y -> out_proj`) and grouped-query self-attention blocks with per-head `q_layernorm` / `k_layernorm` (`no_rope_by_layer` / partial RoPE).
   - Validated against a pinned-revision NumPy BF16 forward oracle (`cos = 1.0`, exact greedy ChatML parity across CPU & WGPU Hybrid), including `<|startoftext|>` BOS priming and `<think>...</think>` reasoning trace stripping in `titan-suite-v1`.
2. **Native Sparse Mixture-of-Experts & Dynamic LRU GPU Expert Cache (`lfm2_moe`):**
   - Implemented stacked 3D expert routing (`w1`, `w2`, `w3` gate/up/down projections across 32/64 experts with sigmoid normalized top-k selection) without loading every inactive expert into VRAM simultaneously.
   - Added an explicit host-backed dynamic LRU GPU Expert Cache bounded under available VRAM (~`5.11 GiB` budget on `7.76 GiB` RTX 4070), plus machine-readable `runtime.sparse_moe` telemetry tracking active parameters/token, routed vs skipped experts, cache hit rate, resident bytes, and expert transfer traffic.
3. **Architecture-Aware Compression Protection (`qml-scope`, `qml-quant`):**
   - Extended `LayerRole` taxonomy (`ConvKernel`, `MoeRouter`, `GateWeight`, plus vision-tower / projector tiers) so `ResonanceMapB` shields tiny but numerically sensitive short-conv, MoE router, and operator-gate tensors at higher precision while compressing dense/expert FFN projections aggressively.
4. **Honest Scope & Continuity Preservation:**
   - **Verified & Published (`LFM Open License v1.0`):** `LiquidAI/LFM2.5-350M` (`ShamelesAbyss/LFM2.5-350M-QMF`) and `LiquidAI/LFM3-1.7B` (`ShamelesAbyss/LFM3-1.7B-QMF`).
   - **Verified BF16 MoE Reference + Active Ladder:** `LiquidAI/LFM2.5-8B-A1B` (`11/12 = 91.7%` BF16 baseline, `0` repetition loops, `1.686B / 8.468B` active parameters/token).
   - **Preserved / Experimental / Audit-Only:** `LFM2.5-24B-A2B` checkpoint shards are preserved locally for continuation; `Lfm3Vl` vision/projector pure-Rust implementation passes unit tests (`4/4`) but remains experimental pending live-weight verification; `LFM3-Audio-2B` & `LFM3-Omni-2B` are architecture-audit only (`docs/CHIMERA_ARCHITECTURE.md`).

---

## 2. Validated Liquid Dense-Hybrid Models (`LFM2.5-350M` & `LFM3-1.7B`)

Full per-artifact SHA-256 digests and HF collection provenance live in [`docs/CHIMERA_LEDGER.md`](CHIMERA_LEDGER.md) and [`experiments/chimera-archival-manifest.json`](../experiments/chimera-archival-manifest.json).

### 2.1 `LiquidAI/LFM2.5-350M` (`sha=9921cd4d82c0`, `WGPU Hybrid 93/93 GPU ops`, `kv=int8`)

| Artifact | Policy | Size (B) | Complete BPP | VRAM Weights | `titan-suite-v1` | PPL Ratio | Top-1 | Cosine | HF Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`BF16` Reference** | Uncompressed | 709,123,075 | 16.004 | 676.00 MiB | **6/12 (50.0%)** | 1.000× | 100.0% | 1.000 | Local reclaimed |
| **`int3_hadamard.qmf`** | Conventional `INT3` (BOS) | 144,286,004 | 3.256 | 137.31 MiB | **1/12 (8.3%)** | 2.060× | 40.5% | 0.767 | Verified LFS |
| **`qmr-300.qmf`** | QMR-300 (Liquid protected) | 132,914,351 | 3.000 | 126.47 MiB | 0/12 (0.0%) | 3.197× | 36.4% | 0.715 | Verified LFS |
| **`qmr-275.qmf`** | QMR-275 (Liquid protected) | 121,847,897 | 2.750 | 115.92 MiB | 0/12 (0.0%) | **1.226×** | 29.5% | 0.712 | Verified LFS |

### 2.2 `LiquidAI/LFM3-1.7B` (`sha=f382538cba9c`, `WGPU Hybrid 154/154 GPU ops`, `kv=int8`)

| Artifact | Policy | Size (B) | Complete BPP | VRAM Weights | `titan-suite-v1` | PPL Ratio | Top-1 | Cosine | HF Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`BF16` Reference** | Uncompressed | 3,458,425,926 | 16.004 | 3,296.69 MiB | **9/12 (75.0%)** | 1.000× | 100.0% | 1.000 | Local reclaimed |
| **`int3_hadamard.qmf`** | Conventional `INT3` (BOS) | 704,368,568 | 3.259 | 670.19 MiB | **5/12 (41.7%)** | **1.293×** | **77.2%** | **0.916** | Verified LFS |
| **`qmr-275.qmf`** | QMR-275 (Liquid protected) | 594,266,330 | 2.750 | 565.19 MiB | **3/12 (25.0%)** | 1.978× | 61.4% | 0.835 | Verified LFS |
| **`qmr-250.qmf`** | QMR-250 (Liquid protected) | 540,240,386 | 2.500 | 513.66 MiB | **2/12 (16.7%)** | 3.231× | 53.2% | 0.744 | Verified LFS |
| *`qmr-225.qmf` (withheld)* | QMR-225 | 486,212,442 | 2.250 | 462.14 MiB | 0/12 | 6.097× | 44.4% | 0.630 | Withheld (8 loops) |
| *`qmr-200-v2.qmf` (withheld)* | QMR-200-v2 | 432,166,830 | 2.000 | 410.60 MiB | 0/12 | 12.535× | 26.3% | 0.508 | Withheld (12 loops) |

**Empirical Finding:** Tiny hybrids (`354M` with `18.9%` parameters in tied `65,536 x 1,024` embeddings) and sub-`2.50 bpp` `1.7B` reasoning models (`<think>` loops below `2.50 bpp`) show sharp sub-3-bit reasoning cliffs. Withholding `qmr-225` and `qmr-200-v2` enforced QML's non-publication rule for collapsed artifacts.

---

## 3. Sparse MoE Execution & Dynamic GPU Cache (`LiquidAI/LFM2.5-8B-A1B`)

On `LiquidAI/LFM2.5-8B-A1B` (`24` layers, `2` dense + `22` 32-expert top-`4` MoE layers, `128,000` vocab, `LFM Open License v1.0`), `Q-Core` executed genuine sparse top-`4/32` routing in `WGPU Hybrid` (`89` GPU operators, `0` CPU operators, `kv=int8`):

- **BF16 Reference (`LFM2.5-8B-A1B-BF16.qmf`, `16,936,552,864 B`, `16.001 bpp`):**
  - **`titan-suite-v1`: `11/12 (91.7%)`**, `0` repetition loops (`mean_decode = 0.75 tok/s`). The sole failure (`instruction_constraint_no_x`) occurred when the verbose `<think>` trace discussed avoiding the letter `'x'` until reaching `max_tokens = 256`.
  - **Measured `sparse_moe` Telemetry:** `1,685,666,496` active parameters/token vs `8,467,856,064` total (`19.91%` active), `241,560` expert evaluations vs `1,690,920` skipped (exact `1:7` active-to-skipped ratio for `k=4` of `32` experts), `65.79%` GPU expert cache hit rate strictly bounded at `5,108.67 MiB / 5,114.74 MiB` on an `8 GiB` RTX 4070.
- **BOS-Calibrated Quantized Ladder & HF Publication ([`ShamelesAbyss/LFM2.5-8B-A1B-QMF`](https://huggingface.co/ShamelesAbyss/LFM2.5-8B-A1B-QMF), `lfm1.0`):**
  - **`int3_hadamard.qmf` (`3.254 bpp`, `3,443,965,550 B` = `3.21 GiB`):** **`7/12 (58.3%)`** (`titan-suite-v1`, `2` loops), **`6.47 tok/s`** mean decode (`8.6×` faster than `BF16`), `1.031×` ladder PPL ratio (`54.4%` top-1, `0.868` cosine), and **`99.74%`** GPU expert cache hit rate (`2,998.8 MiB` resident).
  - **`qmr-225.qmf` (`2.250 bpp`, `2,381,578,294 B` = `2.22 GiB`):** **`7/12 (58.3%)`** (`titan-suite-v1`, **`1` loop** — half of `INT3`), **`5/12 (41.7%)`** (`chimera-suite-v1`), **`5.21 tok/s`** mean decode (`8.53s` load), `1.692×` ladder PPL ratio (`52.6%` top-1, `0.846` cosine), and **`99.77%`** GPU expert cache hit rate (`1,920.5 MiB` resident, `30.8%` smaller than `INT3`).
  - *`qmr-175-v2.qmf` (`1.750 bpp`, `1,852,256,772 B`):* Measured `35.592×` PPL (`15.8%` top-1, `catastrophic_failure: true`) and withheld from public distribution as the MoE sub-2-bit collapse datapoint.

---

## 4. Continuity Status of Unfinished Targets

- **`LiquidAI/LFM2.5-24B-A2B`:** Pinned source shards are preserved under `D:\QML-CHIMERA\original-models\LFM2.5-24B-A2B` for the next research session (`docs/CHIMERA_HANDOFF.md`).
- **`LiquidAI/LFM3-VL-2B` (`vision.rs`):** Pure-Rust vision tower (`smart_resize`, bicubic resizer, axial 2D RoPE, spatial-merge conv + projector) passes unit tests; live BF16 weights check is explicitly deferred.
- **`LiquidAI/LFM3-Audio-2B` & `LFM3-Omni-2B`:** Architectural schema & codec requirements documented in [`docs/CHIMERA_ARCHITECTURE.md`](CHIMERA_ARCHITECTURE.md) (§3.5); runtime unsupported in `v0.9.0`.
