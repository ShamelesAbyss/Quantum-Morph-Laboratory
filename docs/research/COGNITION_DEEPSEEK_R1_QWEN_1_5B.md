# COGNITION Model 1 — `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`

**Campaign:** `PROJECT CONVERGENCE — WAVE I | COGNITION`  
**Platform:** `qml 0.12.0` (`v0.12.0 | CONVERGENCE`, source commit `f769ae53b443b06705269286e6ae4a06f871571e`, Windows portable binary SHA-256 `2c852ed6c019ff8b11ce51184a3cd084f44be1964c9ce8d6fb6fb65ec51ac1f0`)  
**Machine-Readable Archive:** [`experiments/cognition/deepseek-r1-qwen-1.5b/FINAL_RESULTS.json`](../../experiments/cognition/deepseek-r1-qwen-1.5b/FINAL_RESULTS.json)  
**Hugging Face Bundle:** https://huggingface.co/ShamelesAbyss/DeepSeek-R1-Distill-Qwen-1.5B-QMF

---

## 1. Source, Admission & Representations

- **Upstream Model:** `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`
- **Pinned Revision:** `ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562` (MIT license)
- **Architecture:** `Qwen2ForCausalLM` (`qwen2`, 28 layers, `hidden_size=1536`, 12 attention / 2 KV heads, vocab `151,936`, 339 tensors, `1,777,088,000` parameters)
- **Reasoning Markers & EOS Verified:** `<think>` = token `151648`, `</think>` = token `151649`, EOS = `151643` (`<｜end▁of▁sentence｜>`)
- **Original Safetensors:** `3,554,214,621` bytes (`sha256: 58858233513d76b8703e72eed6ce16807b523328188e13329257fb9594462945`)
- **Calibration:** General QML corpus (`6` documents, `197` tokens, disjoint from all suites; execution cache identity `d3bb015832f79a3775ce794d78f9b98b4b2a32c49a4929bff90b8712098788a2`)

| Representation | Exact Bytes | Effective BPP | Ratio vs Safetensors | GPU Weight Bytes | Full-File SHA-256 |
|---|---:|---:|---:|---:|---|
| `original-bf16.qmf` | `3,554,522,017` | `16.001558` | `0.9999×` | `3,087,141,968` | `3d78aa88ec7fb5ac4640b0765719119c9bbe44222591f50347759afb2112b6ef` |
| `int3-general.qmf` | `722,556,842` | `3.252768` | `4.9189×` | `627,078,224` | `915ed610ec51633a716c5dc6304d2b15e1aaa69e5e07a8d17b38eb3da6745e1c` |
| `qmr-300-general.qmf` | `666,407,994` | `3.000000` | `5.3334×` | `570,929,008` | `16b9c4ec3973016097cdd59d68f3d79f5721be55dd13063362b4fb54be270237` |

- **Exact Source Control (`qml compare`):** `original-bf16.qmf` measured `0.0` mean/max relative Frobenius error and `0.0` mean/max matvec relative error across `198` tensors.

---

## 2. Numerical Fidelity & 74-Task Standard Benchmark Results

| Variant | Ref PPL | Cand PPL | PPL Ratio | Mean KL | Top-1 | Composite Fidelity | TITAN `/12` | CHIMERA `/12` | SCRIBE `/16` | CONVERGENCE `/24` | MICRO `/10` | Adaptive Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `original-bf16` | `14.757532` | `14.757532` | `1.0000×` | `0.000000` | `100.00%` | `100.00%` | `5/12` | `4/12` | `0/16` | `4/24` | `0/10` | Skip (`0` qualifiers) |
| `int3-general` | `14.757532` | `17.527814` | `1.1877×` | `0.323513` | `72.73%` | `78.46%` | `4/12` | `1/12` | `1/16` | `0/24` | `0/10` | Skip (`0` qualifiers) |
| `qmr-300-general` | `14.757532` | `19.454795` | `1.3183×` | `0.509867` | `74.43%` | `75.14%` | `2/12` | `1/12` | `0/16` | `0/24` | `0/10` | Skip (`0` qualifiers) |

- Canonical Adaptive Specialization Policy evaluation (`experiments/cognition/deepseek-r1-qwen-1.5b/adaptive-specialization/next-stage-plan.json`): `qualifies = false`, `action = skip-specialization`.
- Note on `INT3` vs `QMR-300` numerics: `INT3` (`3.2528` bpp) achieved lower perplexity (`17.5278` vs `19.4548`) and KL divergence (`0.3235` vs `0.5099`), while `QMR-300` (`3.0000` bpp, `56.15 MB` smaller) achieved slightly higher Top-1 token agreement (`74.43%` vs `72.73%`).
- `MICRO` (`max_tokens=128`) scored `0/10` on all three variants including BF16 because the chat template prefills `<think>\n` and `128` tokens is exhausted inside `<think>` deliberation on every scored task (`M01–M10`).

---

## 3. `GpuFull` (`--backend gpu`) Parity Preflight & Supplemental Reasoning Audit

All primary campaign suites (`TITAN`, `CHIMERA`, `SCRIBE`, `CONVERGENCE`) and initial reasoning runs (`original-bf16`, `int3-general`, `qmr-300-general` `R01–R04`) ran on `gpu-hybrid`. At owner authorization (Option 2), a bounded `GpuFull` preflight tested `--backend gpu` (`INT8` KV, greedy, `ctx=8192` / `ctx=2048`):

- **128-token Generation Parity (`ctx=8192`):** `original-bf16` (`48.15 tok/s`, prefix match `53/128`), `int3-general` (`72.88 tok/s`, prefix match `22/128`), and `qmr-300-general` (`71.82 tok/s`, prefix match `39/128`) diverged only from expected floating-point order tie-breaking in greedy argmax. Both `original-bf16` backends derived `254`.
- **Matched `TITAN` Suite Validation (`qmr-300-general`, `ctx=2048`, `max=1024`):**
  - `gpu-hybrid`: **`2/12`** at **`6.16 tok/s`** mean decode
  - `gpu` (`GpuFull`): **`2/12`** at **`56.36 tok/s`** mean decode (`9.15×` speedup; `197` GPU ops, `0` CPU ops, `573,434,224` bytes weight VRAM + `30,277,632` bytes peak INT8 KV VRAM).
- **Transient Driver Failure Note:** During `qmr-300-general-gpufull` `R06` (`attempt-0001`), `qml.exe` encountered a single NVIDIA Vulkan driver fault (`nvoglv64.dll` `0xc0000005`, preserved unmodified); `attempt-0002` through `R12` completed cleanly.

| Reasoning Suite (`ctx=8192`, `max=4096`) | Backend | Strict `<final>` Pass | Raw `\boxed{...}` Match | Closed `</think>` | Capped (`4096` tok) | Repeated-Line Flags |
|---|---|---:|---:|---:|---:|---:|
| `original-bf16` | `gpu-hybrid` | `0/12` | **`3/12`** (`R01`, `R03`, `R06`) | `11/12` | `2/12` | `2` |
| `int3-general` | `gpu-hybrid` | `0/12` | `0/12` (`R07` got `-6` in prose) | `6/12` | `6/12` | `4` |
| `qmr-300-general` (`R01–R04`) | `gpu-hybrid` | `0/4` | `0/4` | `1/4` | `3/4` | `3` |
| `qmr-300-general-gpufull` | `gpu` (`GpuFull`) | `0/12` | **`2/12`** (`R06`, `R07`) | `7/12` | `5/12` | `4` |

### Key Conclusions & Boundaries
- At `1.5B`, Distill-Qwen-1.5B strongly prefers `\boxed{...}` output even under explicit `<final>...</final>` prompting, causing `0/12` strict pass rates despite `3/12` BF16 / `2/12` `QMR-300` exact boxed mathematical solutions.
- Compression from BF16 to 3.0–3.25 bpp noticeably increased `4096`-token budget exhaustion (`2/12 → 5–6/12`) and reasoning repetition (`2/12 → 4/12`), motivating the scale-up comparison across `7B`, `8B Llama`, `8B Qwen3-0528`, and `14B`.
- All benchmark throughput measurements strictly attribute backend (`gpu-hybrid` vs `gpu`) and make no unmatched cross-backend speed claims.
