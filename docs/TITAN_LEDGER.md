# PROJECT TITAN (`v0.8.0`) — Development & Research Ledger

**Campaign:** `PROJECT TITAN — Operation Adaptive Evolution` (`v0.8.0`)  
**Workspace:** `C:\Users\Shame\.gemini\antigravity\scratch\Quantum-Morph-Laboratory`  
**Artifact Storage:** `D:\QML-TITAN\` (original models, compressed QMF, calibration caches, benchmarks, checkpoints, manifests)  
**Target Hardware:** Intel Core i9-14900HX (32T), 32 GB RAM, NVIDIA GeForce RTX 4070 Laptop GPU (7.76 GiB VRAM, Vulkan), Windows 11, 2560×1440  
**Starting Checkpoint:** `v0.7.0 | PROJECT NEXUS` (`cfd17bb496cf82a7febbf0b24c57f498d0843eda`)

---

## 1. Revised Milestone Checklist (Adaptive Evolution)

| Milestone | Scope | Status | Commit / Notes |
|---|---|---|---|
| **TITAN I — Recovery** | Kernel-crash audit (`0x133 DPC_WATCHDOG_VIOLATION`), preserve `Qwen3-32B` partial shards (12/17) & `14B QMR-175-v2` (`9/12`, `14.49 tok/s`), revise 20–24B strategy, push clean recovery state | **COMPLETE** | Crash `12/5/2026 4:47:44 PM` audited; `14B QMR-175-v2` + partial `Qwen3-32B` preserved intact on `D:\` |
| **TITAN II — Stability** | Hardware-aware thread capping, free-RAM pressure guard, Pass-1/tensor checkpointing & auto-resume, `qml morph` live telemetry, Q-Forge Compression Job Manager (Pause/Resume/Cancel) | **COMPLETE** | Commit `0ee77c9` (tested: pressure guard, Pass-1 checkpoint resume, pause/resume) |
| **TITAN III — Fidelity** | Validate checkpointed `14B QMR-190`, verify native inference correctness, preserve full 14B empirical frontier | **COMPLETE** | `QMR-190` (`1.900 bpp`, `9/12`, `0` loops, `13.30 tok/s`) & `QMR-175-v2` (`1.750 bpp`, `9/12`, `14.49 tok/s` vs `Ternary` `7/12`) |
| **TITAN IV — Architectural Expansion** | Implement native `MistralForCausalLM` support (`head_dim=128`, `sliding_window=null`) + `[INST]` / `[SYSTEM_PROMPT]` tokenizer chat formatting | **COMPLETE** | Commit `5e95188` (`Mistral` CPU/GPU parity + real `Mistral-Small-24B` 17.08 MB `tokenizer.json` test passed) |
| **TITAN V — Transmutation** | Download, compress (`INT3` control + proprietary `QMR-225` / `QMR-275`), and execute `Mistral-Small-24B-Instruct-2501` natively on RTX 4070 | **COMPLETE** | `QMR-275` (`7.55 GiB`, `9/12`, `0` loops, `0.73 tok/s`, Split `34/40`) & `QMR-225` (`6.17 GiB`, `Full 40/40`, `6.80 tok/s`) |
| **TITAN VI — Optimization** | WGSL barrier removal (`INT2`/`INT3` accelerated), configurable `2048/4096/8192` context, VRAM/Split-Residency tuning | **COMPLETE** | `INT2` +5.9% (`8.20 tok/s`), `INT3` +7.4% (`4.22 tok/s`), `QMR-200 ctx=4096` (`13.85 tok/s`), `Qwen3` + Split-Residency (`86f9446`) |
| **TITAN VII — Synapse** | Spacious chat layout, right `Models & Serve` drawer, native LaTeX math/tables, drag-drop & autoload, `egui_plot` Comparison charts, Job Manager UI, fresh screenshots | **COMPLETE** | Six `2560×1440` WGPU screenshots in `assets/screenshots/titan/` (`2ded867`) |
| **TITAN VIII — Publication** | Controlled benchmark summaries, `docs/PROJECT_TITAN_RESEARCH.md`, bump `0.8.0`, Linux/Windows CI & `cargo-deny`, 6-asset GitHub Release + unauthenticated audit | **COMPLETE** | `Rust CI` `47690663052`, `v0.8.0 Release` `47691420652` (all 6 assets), CLEANSLATE HF archival (`3ca4b55`) |

---

## 1A. Kernel Crash Recovery Audit & 20–24B Target Selection (December 5, 2026)

1. **Incident Telemetry:** Windows System Event Log (`Microsoft-Windows-WER-SystemErrorReporting`, Event ID `1001`) recorded bugcheck **`0x00000133` (`DPC_WATCHDOG_VIOLATION`, `C:\Windows\Minidump\120526-24421-01.dmp`)** at `12/5/2026 4:47:44 PM` (unexpected shutdown `4:33:39 PM`), occurring after ~44 minutes of unconstrained 32-thread `14B QMR-190` (`ResonanceMapB`) saturation concurrent with `Qwen/Qwen3-32B` disk/network I/O.
2. **Preserved Assets on `D:\QML-TITAN\`:**
   - `compressed-qmf\qwen25-14b-qmr175-v2.qmf` (`3,230,839,644 B` = `3.01 GiB`, `1.750 complete bpp`, `mean_rel_frobenius_error = 0.4005`): verified **`9/12 (75.0%)`** on `titan-suite-v1` at **`14.49 tok/s`** decode (`20,160 ms` load, `3,529.7 ms` mean TTFT, `2,922 MiB` weights + `198 MiB` INT8 KV in RTX 4070 VRAM), recovering both `logic_syllogism` and `reading_comprehension_crates` over `14B Ternary-Hadamard` (`7/12 = 58.3%`).
   - `compressed-qmf\qwen25-14b-ternary.qmf` (`3,188,161,323 B` = `2.97 GiB`, `1.727 bpp`), `qwen25-14b-qmr200-v2.qmf`, plus complete `14B INT3`/`INT2`/`QMR-200 ctx=4096` WGSL acceleration records.
   - Partial `Qwen/Qwen3-32B` pull (12/17 completed shards, `46.9 GB` under `.qml-ckpt-stage-Qwen--Qwen3-32B--safetensors--9216db5781bf`) preserved untouched on `D:\` while the 32B campaign is deferred from `v0.8.0`.
3. **20–24B Candidate Evaluation (Hugging Face API Inspection, 2026-12-05):**
   - **`mistralai/Mistral-Small-24B-Instruct-2501` — SELECTED PRIMARY TARGET:** Apache-2.0, ungated (`73,207` monthly downloads), pure-text `MistralForCausalLM`, clean `bfloat16` across 11 shards (`47.14 GB` / `23.57B` parameters), 40 layers, `hidden_size=5120`, `intermediate_size=32768`, `32` attention heads, `8` KV heads, explicit `head_dim=128`, `sliding_window=null`, standard unscaled RoPE (`rope_theta=1e8`), and full `tokenizer.json` (`<s>`/`</s>`, `LlamaTokenizer` / `[INST]`). At `2.00–2.25 bpp` (`~5.49–6.18 GiB` + `160 MiB` INT8 KV at `ctx=2048`), it targets **Full-Resident / near-full Split-Resident RTX 4070 execution**.
   - `mistralai/Devstral-Small-2-24B-Instruct-2512` (Apache-2.0): `Mistral3ForConditionalGeneration` multimodal wrapper (`ministral3` + `pixtral`), static `fp8` quantized source weights + `yarn` RoPE (`factor=48`, `llama_4_scaling_beta=0.1`).
   - `mistralai/Mistral-Small-3.2-24B-Instruct-2506` (Apache-2.0): `Mistral3ForConditionalGeneration` multimodal wrapper (`pixtral` + `tekken.json`, no `tokenizer.json`).
   - `mistralai/Devstral-Small-2507` (Apache-2.0): clean pure-text `MistralForCausalLM` BF16 (`40` layers, `head_dim=128`), immediate follow-on candidate once `tekken.json` or tokenizer support is added.
   - `mistralai/Codestral-22B-v0.1`: non-Apache license (`other`). `openai/gpt-oss-20b`: 32-expert MoE + `mxfp4` + `yarn` + `sliding_window=128`.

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
| **`QMR-190`** (`qmr190.qmf`, bounded 10T) | 1.900 | 3.27 GiB | 2048 | 198 MiB | **9/12 (75.0%)** | **13.30** | **3,710.9** | `0` loops; coherent LaTeX math (`840` on `225*4`), `mean_rel_frob=0.3653` |
| **`QMR-175-v2`** (`qmr175-v2.qmf`) | 1.750 | 3.01 GiB | 2048 | 198 MiB | **9/12 (75.0%)** | **14.49** | **3,529.7** | `1` loop; **beats Ternary** (`+2` tasks: `logic_syllogism`, `reading_comprehension`), `mean_rel_frob=0.4005` |
| **`14B-Ternary`** (`ternary_hadamard`) | 1.727 | 2.97 GiB | 2048 | 198 MiB | **7/12 (58.3%)** | **15.90** | **3,099.4** | **Observed sub-2-bpp cliff**: lost syllogism, Maya comprehension, `900 requests` |

See [`experiments/titan-v0.8.0/wgsl-accel-and-14b-curve.json`](../experiments/titan-v0.8.0/wgsl-accel-and-14b-curve.json) and [`experiments/titan-v0.8.0/titan-iv-14b-ladder.json`](../experiments/titan-v0.8.0/titan-iv-14b-ladder.json).

---

## 7. TITAN VI — Native `Mistral-Small-24B-Instruct-2501` Validation (RTX 4070, 7.76 GiB VRAM)

Expanded Q-Core and Q-Forge cleanly beyond Qwen2.5 into `MistralForCausalLM` (`mistralai/Mistral-Small-24B-Instruct-2501`, pinned `8f4e4ef338fcc155464a42e15580e27a3bc91dd9`, Apache-2.0, 23,572,403,200 params, 43.91 GiB BF16, untied 131,072 vocab embeddings, explicit `head_dim=128`, `rope_theta=1e8`, `sliding_window=null`, `[INST]`/`[SYSTEM_PROMPT]` chat template), raised the default QMF container budget to `64 GiB` (`128 GiB` temporary staging budget) for 24B+ artifacts, and evaluated both equal-bitrate compression and consumer-GPU intelligence retention on `titan-suite-v1` (`ctx=2048`, `kv=int8`).

| Variant | Complete BPP | Size | Residency (`gpu_ops/cpu_ops`) | Mean Rel Frob | Score | Loops | Decode tok/s | TTFT (ms) | Notes |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| **`INT3-Hadamard`** (24B baseline) | 3.251 | 8.92 GiB | Split `28/40` (`201/80`) | 0.1809 | **10/12 (83.3%)** | 0 | 0.39 | 107,772.3 | Single standard 24B conventional baseline |
| **`QMR-275`** (24B primary QMR) | **2.750** | **7.55 GiB** | Split `34/40` (`241/40`) | **0.2376** | **9/12 (75.0%)** | **0** | **0.73** (`1.86x`) | **56,144.9** | **182 `INT3`, 100 `INT2`, 81 `F32`**; 1.37 GiB smaller & 1.86x faster than `INT3` |
| **`QMR-225`** (24B Full-VRAM QMR) | 2.250 | 6.17 GiB | **Full `40/40`** (`281/0`) | 0.3263 | **3/12 (25.0%)** | 1 | **6.80** (`+35.1%`) | 6,169.4 | **3x accuracy**, **5x fewer loops** vs equal-bitrate `int2` (`131K` vocab pressure) |
| *`INT2-Hadamard`* *(historical pre-policy)* | 2.251 | 6.18 GiB | Full `40/40` (`281/0`) | 0.3368 | 1/12 (8.3%) | 5 | 5.04 | 6,879.3 | Local `.qmf` reclaimed in Tier 1 storage cleanup (`92.38 GiB` recovered on `D:`) |

See [`experiments/titan-v0.8.0/mistral-24b-benchmarks.json`](../experiments/titan-v0.8.0/mistral-24b-benchmarks.json).


