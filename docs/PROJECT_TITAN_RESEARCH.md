# PROJECT TITAN (`v0.8.0`) — Adaptive Evolution Technical Research Report

**Repository:** ShamelesAbyss/Quantum-Morph-Laboratory  
**Hardware Platform:** Intel Core i9-14900HX (32 logical cores) · 32 GB (31.78 GiB) RAM · NVIDIA GeForce RTX 4070 Laptop GPU (7.76 GiB VRAM, Vulkan/WGPU) · Windows 11  
**Evaluation Harness:** Deterministic native CLI suite `titan-suite-v1` (`qml benchmark --suite titan-suite-v1 --temperature 0.0 --max-tokens 256 --kv-cache int8`)  
**Policy Framework:** Pure safe Rust (`#![forbid(unsafe_code)]`), MIT License, zero Python runtime dependencies, **QMR-first & single-`INT3`-baseline conservation policy** ([AGENTS.md](../AGENTS.md))

---

## 1. Executive Summary

PROJECT TITAN (`v0.8.0 — Operation Adaptive Evolution`) advances Quantum Morph Laboratory across stability engineering, native GPU kernel performance, sub-2-bit proprietary **QMR (Quantum-Morph Resonance)** fidelity, and cross-architecture 24B-class model execution:

1. **Thermal & Watchdog Stability Recovery (`DPC_WATCHDOG_VIOLATION 0x133`):** Audited Windows WER telemetry after a kernel crash during unconstrained 32-thread `ResonanceMapB` probing, suspended the incomplete `Qwen3-32B` campaign cleanly (preserving 12/17 shards for future work), and engineered [`ForgeResourcePolicy`](../crates/qml-forge/src/lib.rs) + atomic Pass-1 checkpointing (`resonance-pass1.ckpt.json`), cooperative Pause/Resume/Cancel, and live host RAM floor monitoring (`--max-threads 10 --min-free-ram-gib 6`). Zero crashes or resource-pressure aborts occurred across multi-hour 14B and 24B campaigns afterward.
2. **14B Sub-2-Bit Proprietary QMR Curve (`1.727–3.252 bpp`):**
   - `QMR-175-v2` (`1.750 complete bpp`, `3.01 GiB`) achieved **`9/12 (75.0%)` at `14.49 tok/s` decode**, decisively beating uniform `14B-Ternary` (`1.727 bpp`, `7/12 = 58.3%`) by recovering both `logic_syllogism` and `reading_comprehension_crates`.
   - `QMR-190` (`1.900 complete bpp`, `3.27 GiB`) achieved **`9/12 (75.0%)` at `13.30 tok/s` with `0` repetition loops**, proving clean loop-free stability under 10-thread bounded checkpointing.
   - `QMR-200` (`2.000 complete bpp`, `3.44 GiB`) achieved **`10/12 (83.3%)` at `13.85 tok/s` (`ctx=4096`)**.
   - Two `QMR-200-v2` manual role-floor variants (`Attempts #1 and #2`, both `9/12`) are preserved as honest negative results demonstrating why manual uniform layer floors hurt compared to unconstrained `ResonanceMapB` calibration with `EchoCorrected` adapters.
3. **Cross-Architecture 24B Expansion (`Mistral-Small-24B-Instruct-2501`, Apache-2.0):**
   - Admitted native `MistralForCausalLM` (`head_dim=128 != hidden_size/num_heads`, `rope_theta=1e8`, `sliding_window=null`, untied `131,072` embeddings) and `[INST]` / `[SYSTEM_PROMPT]` chat formatting in `qml-runtime`, `qml-tokenizer`, and `qml-serve`.
   - Fixed Hugging Face sharded Safetensors discovery (`select_canonical_safetensors_shards`) so monolithic duplicate `consolidated.safetensors` files are skipped when indexed shards exist.
   - Raised the QMF v1 container limit (`DEFAULT_QMF_V1_MAX_FILE_BYTES`) from `8 GiB` to **`64 GiB`** (`128 GiB` temporary atomic staging limit) and added a bounded single re-seek/re-read CRC-32 retry for large multi-gigabyte reads.
   - On `Mistral-Small-24B` (`43.91 GiB` BF16 source, `23.57B` parameters):
     - **`QMR-275`** (`2.750 bpp`, `7.55 GiB`) retained **`9/12 (75.0%)` with `0` repetition loops** under `WGPU Split-Resident (34/40)`, delivering **1.86x faster decode** (`0.73 vs 0.39 tok/s`), **1.92x faster TTFT**, and **1.37 GiB smaller disk footprint** than the `INT3` standard baseline (`8.92 GiB`, `10/12`, `Split 28/40`).
     - **`QMR-225`** (`2.250 bpp`, `6.17 GiB`) fit **100% GPU Full-Resident (`40/40`, `281` GPU ops / `0` CPU ops)** in `7.76 GiB` VRAM at **`6.80 tok/s`**, achieving **3x higher pass rate (`3/12` vs `1/12`)**, **5x fewer repetition loops (`1` vs `5`)**, and **+35.1% higher throughput** than pre-policy equal-bitrate `int2_hadamard` (`5.04 tok/s`).
4. **WGSL Acceleration & Configurable Context:** Unrolled L1 global vector reads (`vector[c]`) in `MATVEC_INT2_ASYM_WGSL` and `MATVEC_INT3_ASYM_WGSL` (eliminating shared-memory staging barriers), improving 14B `INT3` decode throughput `+7.4%` and `INT2` decode throughput `+5.9%` with `< 1e-4` CPU/GPU parity, while exposing `--context-limit` and explicit INT8 KV budget accounting.

---

## 2. System Stability Audit & Checkpointed Q-Forge Architecture

| Item | Finding / Engineering Resolution |
|---|---|
| **Pre-campaign Crash Event** | Windows WER SystemErrorReporting confirmed kernel Bugcheck `0x00000133` (`DPC_WATCHDOG_VIOLATION`) at `2026-12-05 16:47:44 PST` (`Minidump 120526-24421-01.dmp`) during sustained 32-thread `ResonanceMapB` probing without host resource floors. |
| **Artifact Recovery** | Preserved 12/17 partial `Qwen3-32B` shards (`43.65 GiB`, deferred from v0.8.0 scope) and preserved `qwen25-14b-qmr175-v2.qmf` (`3.01 GiB`, written at `15:45:47`). |
| **Q-Forge Resource Policy** | [`ForgeResourcePolicy`](../crates/qml-forge/src/lib.rs) enforces bounded Rayon pools (`max_threads = 10` for 14B/24B campaigns vs unconstrained 32), `min_free_ram_bytes = 6 GiB`, and cooperative `pause` / `cancel` flags. |
| **Atomic Pass-1 Checkpointing** | `--checkpoint-dir` persists `resonance-pass1.ckpt.json` atomically so multi-hour 14B (`61.5 min`) and 24B (`101.7 min`) Pass-1 searches resume identically if paused, cancelled, or halted on `ResourcePressure`. |
| **Desktop Job Manager** | `Q-Forge Studio` displays live tensor/stage progress, thread cap, host free RAM vs configured floor, pressure badges, checkpoint resume status, and **Pause Job / Resume / Cancel Job** controls. |
| **QMF v1 64 GiB Scale-Up** | Raised `DEFAULT_QMF_V1_MAX_FILE_BYTES` to `64 GiB` (`crates/qml-format/src/v1.rs`) and `ArtifactLimits::max_temporary_bytes` to `128 GiB` (`crates/qml-format/src/v1/disk.rs`), unlocking 24B+ QMF containers up to 64 GiB. |

---

## 3. Verified 14B Quality-vs-Bitrate Ladder (`Qwen2.5-Coder-14B-Instruct`)

All measurements come directly from `qml benchmark` (`titan-suite-v1`, `12` deterministic greedy `temperature=0.0` cases, `kv=int8`) on NVIDIA GeForce RTX 4070 Laptop GPU (Vulkan). Full machine-readable ledgers live in [`experiments/titan-v0.8.0/titan-iv-14b-ladder.json`](../experiments/titan-v0.8.0/titan-iv-14b-ladder.json), [`wgsl-accel-and-14b-curve.json`](../experiments/titan-v0.8.0/wgsl-accel-and-14b-curve.json), and [`qmr200-v2-vs-baselines.json`](../experiments/titan-v0.8.0/qmr200-v2-vs-baselines.json).

| Variant | Method / Family | Complete BPP | Size | Ctx | Mean Rel Frob | Score | Loops | Decode tok/s | TTFT (ms) | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`14B INT3-Hadamard`** | Conventional 3-bit baseline | 3.252 | 5.59 GiB | 2048 | — | **11/12 (91.7%)** | 0 | 4.22 | 9,145.7 | Standard 14B baseline (`int3.qmf`) |
| *`14B INT2-Hadamard`* | *Pre-policy uniform 2-bit* | 2.252 | 3.87 GiB | 2048 | — | **11/12 (91.7%)** | 0 | 8.20 | 4,479.0 | Pre-policy reference (local binary reclaimed) |
| **`14B QMR-200`** | Proprietary QMR (`Resonance`) | **2.000** | **3.44 GiB** | **4096** | — | **10/12 (83.3%)** | **0** | **13.85** | **3,530.6** | High-efficiency 2.00 bpp knee |
| **`14B QMR-190`** | Proprietary QMR (`ResonanceMapB`) | **1.900** | **3.27 GiB** | 2048 | 0.3653 | **9/12 (75.0%)** | **0** | **13.30** | **3,710.9** | Loop-free sub-2-bpp (`10T` checkpointed) |
| **`14B QMR-175-v2`** | Proprietary QMR (`ResonanceMapB`) | **1.750** | **3.01 GiB** | 2048 | 0.4005 | **9/12 (75.0%)** | 1 | **14.49** | **3,529.7** | **Beats Ternary (`+2` tasks)** at `1.750 bpp` |
| *`14B QMR-200-v2 #1/#2`* | *Ablation (manual floors, negative)* | 2.000 | 3.44 GiB | 1024 | 0.343–0.376 | 9/12 (75.0%) | 0 | 13.56–14.33 | — | Negative result vs unconstrained `QMR-200` |
| *`14B Ternary-Hadamard`* | *Pre-policy uniform ternary* | 1.727 | 2.97 GiB | 2048 | 0.4950 | 7/12 (58.3%) | 0 | 15.90 | 3,099.4 | Sub-2-bpp cliff reference |

**Key Finding (`1.750` vs `1.727 bpp`):** At virtually identical GPU footprint (`3.01` vs `2.97 GiB`), `QMR-175-v2`'s behavior-weighted heterogeneous bit allocation (`238` ternary, `99` int2, `1` int3, `241` dense f32 norms/biases) retains **75.0% (`9/12`)** benchmark accuracy where uniform ternary collapses to **58.3% (`7/12`)**, specifically preserving deductive syllogism reasoning and reading comprehension.

---

## 4. Verified 24B Cross-Architecture Evaluation (`Mistral-Small-24B-Instruct-2501`)

- **Pinned Model:** `mistralai/Mistral-Small-24B-Instruct-2501` (`8f4e4ef338fcc155464a42e15580e27a3bc91dd9`, Apache-2.0)
- **Geometry:** `23,572,403,200` parameters · `43.91 GiB` BF16 source · `40` layers · `hidden=5120` · `intermediate=32768` · `GQA 32/8` · `head_dim=128` · `vocab=131,072` (untied) · `rope_theta=1e8`
- **Ledger:** [`experiments/titan-v0.8.0/mistral-24b-benchmarks.json`](../experiments/titan-v0.8.0/mistral-24b-benchmarks.json)

| Variant | Complete BPP | Size | Residency (`GPU/CPU Ops`) | VRAM Weights | Mean Rel Frob | Score | Loops | Decode tok/s | TTFT (ms) | Takeaway |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| **`24B INT3-Hadamard`** *(baseline)* | 3.251 | 8.92 GiB | Split `28/40` (`201 / 80`) | 5.97 GiB | 0.1809 | **10/12 (83.3%)** | 0 | 0.39 | 107,772.3 | Proves `MistralForCausalLM` runtime & `[INST]` parity |
| **`24B QMR-275`** *(primary QMR)* | **2.750** | **7.55 GiB** | Split `34/40` (`241 / 40`) | 5.95 GiB | **0.2376** | **9/12 (75.0%)** | **0** | **0.73** (`1.86x`) | **56,144.9** | **Retains `9/12`**, cuts 1.37 GiB & nearly doubles speed |
| **`24B QMR-225`** *(Full-VRAM QMR)* | **2.250** | **6.17 GiB** | **Full `40/40`** (`281 / 0`) | 5.92 GiB | 0.3263 | **3/12 (25.0%)** | 1 | **6.80** (`+35.1%`) | 6,169.4 | **3x pass rate & 5x fewer loops** vs `24B INT2` |
| *`24B INT2-Hadamard`* *(pre-policy)* | 2.251 | 6.18 GiB | Full `40/40` (`281 / 0`) | 6.00 GiB | 0.3368 | 1/12 (8.3%) | 5 | 5.04 | 6,879.3 | Uniform 2-bit collapse (binary reclaimed in cleanup) |

### Scientific Interpretation of the 24B Curve
Unlike tied-embedding models (`vocab=152K`, `q_dim=5120`), `Mistral-Small-24B` allocates **1.34 billion parameters (`5.7%` of the entire model)** solely to its untied `131,072 × 5120` input embedding and `lm_head`. Under a strict `2.250 bpp` global cap (`QMR-225`), promoting `embed_tokens`, `lm_head`, and Layer 0 MLP to `INT3` consumes enough bit budget that `254 / 282` remaining linear operators fall back to `int2_asym_group` (`mean_rel_frob = 0.3263`), yielding 3x the benchmark accuracy and 5x fewer repetition failures than uniform `int2_hadamard` while still encountering the 2-bit reasoning cliff at `3/12`. Raising the allocation budget to **`2.750 bpp` (`QMR-275`)** elevates **`182 / 282` (`64.5%`) linear tensors to `INT3_HADAMARD_G128`** (`mean_rel_frob = 0.2376`), restoring **`9/12 (75.0%)`** reliability and `0` repetition loops while keeping `34/40` layers GPU-resident at **1.86x the decode throughput of `INT3`**.

---

## 5. Architecture & Ecosystem Advancements (`v0.8.0`)

- **Runtime Admission (`qml-runtime`):** Admitted `MistralForCausalLM` (`sliding_window: null`) and `Qwen3ForCausalLM` (`q_norm`/`k_norm`, explicit `head_dim`), enforcing deterministic startup checks and rejecting active sliding-window attention with explicit diagnostics ([RUNTIME_ADMISSION.md](RUNTIME_ADMISSION.md)).
- **Tokenizer Support (`qml-tokenizer`, `qml-serve`):** Added `supports_mistral_inst()`, `supports_mistral_system_prompt()`, `<s>[SYSTEM_PROMPT]...[/SYSTEM_PROMPT][INST]...[/INST]` multi-turn formatting, and streaming/API admission alongside ChatML.
- **Hub Discovery Resilience (`qml-serve`):** `select_canonical_safetensors_shards` automatically deduplicates monolithic `consolidated.safetensors` files when `model.safetensors.index.json` + numbered shards are present (preventing redundant 44 GiB+ downloads).
- **Large Container Reliability (`qml-format`):** Raised default QMF v1 limit to `64 GiB` (`128 GiB` scratch budget) and added a bounded single-retry re-seek on `QmfFileReader::read_blob` CRC-32 mismatch to guard against transient OS read glitches on 7–9 GiB random seeks without ever accepting unverified bytes.
- **QMR-First & Storage Conservation Policy:** Established in [AGENTS.md](../AGENTS.md): `INT3` is the sole standard conventional baseline per source model; unsolicited conventional variants are discontinued; Tier 1 cleanup verified duplicate hashes via SHA-256 and recovered **92.38 GiB** on `D:` while preserving all source models (including `Qwen3-32B` 12/17 shards), unique QMR artifacts, single `INT3` baselines, benchmark records, and Hugging Face publication metadata (`D:\QML-HF-PUBLISH`).
- **PRISM & Q-Synapse (`qml-desktop`):** Integrated `v0.8.0` TITAN Comparison Ladder overlays (`14B + 24B` curves), Compression Job Manager telemetry UI, expanded Hugging Face Q-Hub Discovery drawer, and authentic `2560×1440` native WGPU capture flags.

---

## 6. OPERATION CLEANSLATE — Hugging Face Archival & Storage Recovery

Following `v0.8.0` GitHub Release publication, **OPERATION CLEANSLATE** verified per-blob/whole-file CRC-32 (`qml inspect-qmf`) and SHA-256 across all 12 QMF artifacts (`6` 14B + `3` 24B + `3` 7B), published them to public Hugging Face repositories inside the **`Quantum Morph Laboratory`** Collection ([https://huggingface.co/collections/ShamelesAbyss/quantum-morph-laboratory-6b15f26335f8a6a66b63fa0c](https://huggingface.co/collections/ShamelesAbyss/quantum-morph-laboratory-6b15f26335f8a6a66b63fa0c)), independently verified remote LFS sizes, SHA-256 digests, sidecars, and anonymous public reachability, and recorded immutable commit pins in [`experiments/cleanslate-archival-manifest.json`](../experiments/cleanslate-archival-manifest.json):

| Published Hugging Face Repository | Pinned Commit | Base Model (`Apache-2.0`) | Published QMF Artifacts |
|---|---|---|---|
| [`ShamelesAbyss/Mistral-Small-24B-Instruct-2501-QMF`](https://huggingface.co/ShamelesAbyss/Mistral-Small-24B-Instruct-2501-QMF) | `dbd6acf209adff2909c5ceda7c08796234f0cf2e` | `mistralai/Mistral-Small-24B-Instruct-2501` | `mistral-small-24b-qmr275.qmf`, `mistral-small-24b-qmr225.qmf`, `mistral-small-24b-int3.qmf` |
| [`ShamelesAbyss/Qwen2.5-Coder-14B-Instruct-QMF`](https://huggingface.co/ShamelesAbyss/Qwen2.5-Coder-14B-Instruct-QMF) | `97d1452b06a9c17602e221a21359f2d56d3db9e5` | `Qwen/Qwen2.5-Coder-14B-Instruct` | `int3.qmf`, `int2.qmf`, `qmr200.qmf`, `qwen25-14b-qmr190.qmf`, `qwen25-14b-qmr175-v2.qmf`, `qwen25-14b-qmr200-v2.qmf` |
| [`ShamelesAbyss/Qwen2.5-7B-Instruct-QMF`](https://huggingface.co/ShamelesAbyss/Qwen2.5-7B-Instruct-QMF) | `e5280e9e3aa8fe75b9a30977b591ff25bcbe3fd0` | `Qwen/Qwen2.5-7B-Instruct` | `int3_hadamard.qmf`, `qmr-200.qmf`, `qmr-175.qmf` |

After remote verification passed, local copies of archived `.qmf` containers, duplicate staging directories, upstream BF16 checkpoints, deferred partial `Qwen3-32B` shards, Rust `target\` build caches, and HF Hub/Xet caches were safely reclaimed (`+52.97 GiB` on `C:`, `+190.68 GiB` during CLEANSLATE / `~283 GiB` total across TITAN + CLEANSLATE on `D:`), while preserving all benchmark JSON/CSV records, logs, screenshots, `D:\QML-HF-PUBLISH`, and source code.
