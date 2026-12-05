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
| **TITAN I — Foundation** | Audit hardware/D: storage, create `D:\QML-TITAN\`, record Dec 5 14B baseline, implement `qml benchmark` (`titan-suite-v1`), CI clean | **IN PROGRESS** | `D:\QML-TITAN\` created (`421.31 GB` free on `D:`) |
| **TITAN II — Fidelity** | CPU/GPU parity audit, reproduce Dec 5 14B baseline, root-cause QMR-200 vs INT2 quality gap, engineer QMR-v2, compress & benchmark 14B `QMR-200-v2` | Pending | Target: match/exceed INT2 multi-step arithmetic & JSON validity at ~2.00 bpp |
| **TITAN III — Transmutation** | Finalize 27B/32B Qwen target (`Qwen/Qwen3-32B` vs fallback), implement `Qwen3ForCausalLM` + adaptive GPU/RAM split, stream calibrate & forge QMF | Pending | Requires `head_dim=128`, `q_norm`/`k_norm`, 64 layers |
| **TITAN IV — Deep Compression** | Layer sensitivity sweeps across `1.90`, `1.80`, `1.75`, `1.65`, `1.50` bpp; promote viable candidates; reject cliffed variants honestly | Pending | Measure full effective bpp & quality-vs-bpp curve |
| **TITAN V — Acceleration** | Eliminate `INT2_ASYM`/`INT3_ASYM` inner-loop WGSL `workgroupBarrier()` stalls, verify parity, configurable 2048/4096/8192 context + VRAM KV budget | Pending | Preserve QMR speed advantage & boost INT2/INT3 |
| **TITAN VI — Q-Synapse UX** | Spacious chat-first layout, Settings/Models drawer, native LaTeX math + table rendering, auto Q-Hub discovery/drag-drop/model cards, expanded Comparison charts, screenshots | Pending | Target 2560×1440 readability & accessibility |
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

1. **QMR-200 vs INT2 Tensor Mix Inspection (`D:\QML-HF-PUBLISH\qmr200.qmf`):** `inspect-qmf --json` revealed 579 tensors (338 weight matrices + 241 norms/biases/metadata): **225 `ternary_packed` (66.6%)**, `82 int2_asym_group`, `20 int3_asym_group`, `11 echo_corrected`. Assigning two-thirds of a 14B model to symmetric 3-level ternary (`{-1, 0, +1}`) using uncalibrated layer priors explains the arithmetic/JSON fragility relative to 4-level asymmetric `INT2_ASYM`.
2. **WGSL Throughput Root Cause (`crates/qml-hardware/src/lib.rs`):** `MATVEC_INT2_ASYM_WGSL` and `MATVEC_INT3_ASYM_WGSL` perform shared-memory `x_tile` loads + two `workgroupBarrier()` synchronizations inside every 32-word tile loop, whereas `MATVEC_TERNARY_PACKED_WGSL` reads `vector` directly through GPU L1/texture cache with zero inner-loop barriers.
3. **27B/32B Target Reconnaissance:** Inspected live Hugging Face API on 2026-12-05:
   - `Qwen/Qwen3-32B` (`sha: 9216db5781bf21249d130ec9da846c4624c16137`, **Apache 2.0**, 4.17M downloads, 17 shards): `qwen3` / `Qwen3ForCausalLM`, 64 layers, `hidden_size=5120`, `64` Q heads, `8` KV heads, explicit `head_dim=128`, per-head `q_norm`/`k_norm`, `rope_theta=1e6`.
   - `Qwen/Qwen2.5-Coder-32B-Instruct` (`sha: 381fc969f78efac66bc87ff7ddeadb7e73c218a7`, **Apache 2.0**, 14 shards): `qwen2` / `Qwen2ForCausalLM`, 64 layers, `hidden_size=5120`, `40` Q heads, `8` KV heads, `rope_theta=1e6` (already supported by Q-Core `qwen2`).
   - `Qwen/Qwen3.8-27B` is multimodal/hybrid (`qwen3_5` `linear_attention` + `full_attention`), making **`Qwen/Qwen3-32B`** (plus `Qwen3ForCausalLM` native support) the cleanest modern Apache-2.0 dense reasoning + coding target!

---

## 4. Failed Approaches & Negative Results

- *(To be recorded rigorously as experiments execute — negative results will never be concealed.)*
