# PROJECT TITAN (`v0.8.0`) — Development & Research Ledger

**Campaign:** `PROJECT TITAN — Intelligence Beyond Hardware` (`v0.8.0`)  
**Workspace:** `C:\Users\Shame\.gemini\antigravity\scratch\Quantum-Morph-Laboratory`  
**Artifact Storage:** `D:\QML-TITAN\` (original models, compressed QMF, calibration caches, benchmarks, checkpoints, manifests)  
**Target Hardware:** Intel Core i9-14900HX (32T), 32 GB RAM, NVIDIA GeForce RTX 4070 Laptop GPU (7.76 GiB VRAM, Vulkan), Windows 11, 2560×1440  
**Starting Checkpoint:** `v0.7.0 | PROJECT NEXUS` (`cfd17bb496cf82a7febbf0b24c57f498d0843eda`)

---

## 1. Milestone Checklist

| Milestone | Scope | Status | Commit / Notes |
|---|---|---|---|
| **TITAN I — Foundation** | Audit hardware/D: storage, create `D:\QML-TITAN\`, record Dec 5 14B baseline, implement `qml benchmark` (`titan-suite-v1`), CI clean | **COMPLETE** | Commit `30d35c0` (`D:\QML-TITAN\`, `421.31 GB` free) |
| **TITAN II — Fidelity** | CPU/GPU prefix-reuse parity test, reproduce 14B baselines on `titan-suite-v1`, sharded calibration loader, engineer & test `QMR-200-v2` (Attempts #1 & #2) | **COMPLETE (Negative Result)** | Attempt #1/#2 scored `9/12` vs `QMR-200` `10/12` and `INT2` `11/12` eff.; documented honestly below |
| **TITAN III — Transmutation** | Finalize 27B/32B Qwen target (`Qwen/Qwen3-32B` vs fallback), implement `Qwen3ForCausalLM` + adaptive GPU/RAM split, stream calibrate & forge QMF | Pending | Requires `head_dim=128`, `q_norm`/`k_norm`, 64 layers |
| **TITAN IV — Deep Compression** | Layer sensitivity sweeps across `1.90`, `1.80`, `1.75`, `1.65`, `1.50` bpp; promote viable candidates; reject cliffed variants honestly | Pending | Measure full effective bpp & quality-vs-bpp curve |
| **TITAN V — Acceleration** | Eliminate `INT2_ASYM`/`INT3_ASYM` inner-loop WGSL `workgroupBarrier()` stalls, verify parity, configurable 2048/4096/8192 context + VRAM KV budget | **COMPLETE** | `INT2` +5.9% (`8.20 tok/s`), `INT3` +7.4% (`4.22 tok/s`), TTFT `-9.2%/-9.4%`; `QMR-200` validated at `ctx=4096` (`396 MiB` KV, `13.85 tok/s`) |
| **TITAN VI — Q-Synapse UX** | Spacious chat-first layout, Settings/Models drawer, native LaTeX math + table rendering, auto Q-Hub discovery/drag-drop/model cards, expanded Comparison charts, screenshots | **COMPLETE** | Right `Models & Serve Drawer` (cards + context rung + curl), `latex.rs` math+tables, drag-drop & `last_model.json`, dual `egui_plot` Comparison charts; live screenshots verified |
| **TITAN VII — Verification** | Controlled benchmark campaigns, Linux/Windows CI green, strict Clippy & `cargo deny check`, `docs/PROJECT_TITAN_RESEARCH.md` | Pending | Reproducible JSON/CSV + unedited outputs |
| **TITAN VIII — Publication** | Bump `0.8.0`, README/RELEASE_NOTES/CHANGELOG, tagged release CI + all 6 mandatory assets + unauthenticated verification | Pending | Preserve Ashlan's exact memorial verbatim |

---

## 2. Historical Owner-Conducted Baseline (December 5, 2026)

Hardware: NVIDIA GeForce RTX 4070 Laptop GPU (8 GB), WGPU/Vulkan Full-Resident, INT8 KV-cache, 1024-token context.  
Model family: `Qwen/Qwen2.5-Coder-14B-Instruct` (`14.77B` parameters) across three existing QMF v1 variants under `D:\QML-HF-PUBLISH\`:

| Variant | Storage | Effective BPP | Reported VRAM | Comparative Decode | TTFT | Tokens | Total Time | Multi-Step Notebook/Pen JSON |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **QMR-200** | 3.44 GiB | 2.00 bpp | 3,219.8 MiB | 14.14 tok/s | 5.737 s | 93 | 12.312 s | Partial: understood math structure, emitted unevaluated expressions inside invalid JSON |
| **INT2 Hadamard** | 3.87 GiB | 2.25 bpp | 3,755.9 MiB | 6.83 tok/s | 9.359 s | 226 | 42.458 s | Passed: $28 + $18 = $46, -$6.90 = $39.10, change $10.90 in valid JSON |
| **INT3 Hadamard** | 5.59 GiB | 3.25 bpp | 5,423.7 MiB | 3.39 tok/s | 20.878 s | 253 | 95.492 s | Passed: correct steps and valid final JSON |

Also observed in QMR-200: `17 * 24 = 408`, Paris capital, Python string reversal, Rayleigh scattering, chocolate cake ingredients, Python primes (`254` tokens @ `13.58 tok/s` in `23.322 s`), and decode up to `16.41 tok/s`; weaknesses included string-reversal dry-run trace error, Swedish meatball recipe repetition/ingredients, incomplete multi-step arithmetic, invalid JSON, and occasional redundancy. See [`experiments/titan-v0.8.0/baseline-2026-12-05.json`](../experiments/titan-v0.8.0/baseline-2026-12-05.json).

---

## 3. Architectural & Root-Cause Findings Log

1. **QMR-200 vs INT2 Tensor Mix Inspection (`D:\QML-HF-PUBLISH\qmr200.qmf`):** `inspect-qmf --json` confirmed `qmr200.qmf` WAS already activation-calibrated (`calibration_tokens=1340`) and contains 579 tensors (338 matrices + 241 norms/biases): **225 `ternary_packed` (66.6%)**, `82 int2_asym_group`, `20 int3_asym_group`, `11 echo_corrected` (`embed_tokens` at `int3`, `lm_head` at `int2`, and early/final `o_proj`/`q_proj`/`k_proj` protected via `echo_corrected`).
2. **WGSL Throughput Root Cause (`crates/qml-hardware/src/lib.rs`):** `MATVEC_INT2_ASYM_WGSL` and `MATVEC_INT3_ASYM_WGSL` perform shared-memory `x_tile` loads + two `workgroupBarrier()` synchronizations inside every 32-word tile loop, whereas `MATVEC_TERNARY_PACKED_WGSL` reads `vector` directly through GPU L1/texture cache with zero inner-loop barriers.
3. **27B/32B Target Reconnaissance:** Inspected live Hugging Face API on 2026-12-05:
   - `Qwen/Qwen3-32B` (`sha: 9216db5781bf21249d130ec9da846c4624c16137`, **Apache 2.0**, 4.17M downloads, 17 shards): `qwen3` / `Qwen3ForCausalLM`, 64 layers, `hidden_size=5120`, `64` Q heads, `8` KV heads, explicit `head_dim=128`, per-head `q_norm`/`k_norm`, `rope_theta=1e6`.
   - `Qwen/Qwen2.5-Coder-32B-Instruct` (`sha: 381fc969f78efac66bc87ff7ddeadb7e73c218a7`, **Apache 2.0**, 14 shards): `qwen2` / `Qwen2ForCausalLM`, 64 layers, `hidden_size=5120`, `40` Q heads, `8` KV heads, `rope_theta=1e6` (already supported by Q-Core `qwen2`).
   - `Qwen/Qwen3.8-27B` is multimodal/hybrid (`qwen3_5` `linear_attention` + `full_attention`), making **`Qwen/Qwen3-32B`** (plus `Qwen3ForCausalLM` native support) the cleanest modern Apache-2.0 dense reasoning + coding target!

---

## 4. Reproducible `titan-suite-v1` 14B Benchmark Results (RTX 4070 Vulkan, Context 1024)

| Variant | Complete BPP | Size | Raw / Effective Score | Loops | Decode tok/s | Notes |
|---|---:|---:|---:|---:|---:|---|
| **`INT3-Hadamard`** (`int3.qmf`) | 3.252 | 5.59 GiB | 10/12 (11/12 eff.) | 0 | 3.92 | Case 12 solved `900 requests` cleanly (caught by pre-fix 3-gram false positive); failed zero-CoT Sarah (`9,14,23`). |
| **`INT2-Hadamard`** (`int2.qmf`) | 2.252 | 3.87 GiB | 10/12 (11/12 eff.) | 0 | 7.74 | Case 12 solved `900 requests` cleanly; passed `rust_loop_trace` (`12`); failed zero-CoT Sarah (`9,14,23`). |
| **`QMR-200` (Legacy Control)** | 2.000 | 3.44 GiB | **10/12** | 0 | 13.75 | Passed `900 requests`; failed `sarah_reasoning_json` (`9,10,19`) & `rust_loop_trace` (`20`). |
| **`QMR-200-v2` Attempt #1** | 2.000 | 3.44 GiB | 9/12 | 0 | 13.56 | Negative result: `G256` floor starved `embed_tokens`/`lm_head`/`layer 46`. |
| **`QMR-200-v2` Attempt #2** | 2.000 | 3.44 GiB | 9/12 | 0 | **14.33** | Negative result: `Int3` embed+head without Echo forced `149` MLP/down tensors to Ternary (`0.497` err at L46). |

See [`experiments/titan-v0.8.0/qmr200-v2-vs-baselines.json`](../experiments/titan-v0.8.0/qmr200-v2-vs-baselines.json).

---

## 5. Failed Approaches & Negative Results

1. **Zero-CoT Strict JSON Multi-Step Sensitivity:** Even 3.252-bpp `INT3-Hadamard` failed `sarah_reasoning_json` (`9, 14, 23`) when asked to output raw JSON without step-by-step CoT reasoning (whereas CoT prompting on Dec 5 succeeded on `INT2`/`INT3`).
2. **`QMR-200-v2` Attempt #1 (`Int2HadamardG256` role floor, 4,184s forge):** Forcing `down_proj` and `q/o_proj` onto `g=256` consumed the 2.00-bpp budget, downgraded `embed_tokens` to `G256` (`0.3406` error) and `layer 46 down_proj` to `0.3983`, and scored `9/12` (failing `rust_loop_trace=8` and `225*4=880`).
3. **`QMR-200-v2` Attempt #2 (`Int3` embed+head, `Int2G128` k/v/o, zero Echo, 3,032s forge):** Spent budget on `Int3` `embed+lm_head` (~632 MB) + `o_proj` while omitting `EchoCorrected`, forcing late MLP blocks (`layer 46 down_proj=0.4968`) into Ternary (`0.3759` mean error vs `0.3431` in Attempt #1), again scoring `9/12` (`rust_loop_trace=10`, `225*4=880`). **Key Insight:** At exactly `2.00 bpp`, legacy `QMR-200`'s calibrated `EchoCorrected` low-rank adapters + flexible unconstrained MAP-B outperformed manual rigid floors; meanwhile uniform `INT2-Hadamard` at `2.252 bpp` remains higher accuracy (`11/12` eff.), making WGSL `INT2`/`INT3` acceleration high-impact!

---

## 6. TITAN V Acceleration & Full 14B Quality-vs-BPP Empirical Curve (`titan-suite-v1`)

Removed shared-memory `x_tile` staging and inner-loop `workgroupBarrier()` calls from `MATVEC_INT2_ASYM_WGSL` and `MATVEC_INT3_ASYM_WGSL` (`crates/qml-hardware/src/lib.rs`, L1 unrolled `vector[c]` reads, verified CPU/GPU `< 1e-4`), and replaced the hardcoded `.min(4096)` cap with configurable `--context-limit` + `QCoreLoadOptions` VRAM KV budget tracking.

| Variant | Complete BPP | Size | Context | KV VRAM | Score | Decode tok/s | TTFT (ms) | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`INT3-Hadamard`** (`int3.qmf`) | 3.252 | 5.59 GiB | 2048 | 198 MiB | **11/12 (91.7%)** | **4.22** (+7.4%) | **9,145.7** (-9.3%) | Baseline `3.92 tok/s` @ `10,088.5 ms` TTFT (`ctx=1024`) |
| **`INT2-Hadamard`** (`int2.qmf`) | 2.252 | 3.87 GiB | 2048 | 198 MiB | **11/12 (91.7%)** | **8.20** (+5.9%) | **4,479.0** (-9.2%) | Baseline `7.74 tok/s` @ `4,933.7 ms` TTFT (`ctx=1024`) |
| **`QMR-200`** (`qmr200.qmf`) | 2.000 | 3.44 GiB | **4096** | 396 MiB | **10/12 (83.3%)** | **13.85** | **3,530.6** | Zero loops at 4096 context (`18.1 s` cold load) |
| **`14B-Ternary`** (`ternary_hadamard`) | 1.727 | 2.97 GiB | 2048 | 198 MiB | **7/12 (58.3%)** | **15.90** | **3,099.4** | **Observed sub-2-bpp cliff**: lost syllogism, Maya comprehension, `900 requests` |

See [`experiments/titan-v0.8.0/wgsl-accel-and-14b-curve.json`](../experiments/titan-v0.8.0/wgsl-accel-and-14b-curve.json).

