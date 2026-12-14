# COGNITION Model 5 — `deepseek-ai/DeepSeek-R1-Distill-Qwen-14B`

**Campaign:** `PROJECT CONVERGENCE — WAVE I | COGNITION` (`14B` Authorized Ceiling)  
**Platform:** `qml 0.12.1` (`v0.12.1 | RESONANCE`, commit `c85f8d71986f6b1eccc9c1fc16aa61f0b03d1027`, Windows portable binary SHA-256 `f6af0eb633dd14818661ab63df156baa41bb73520a3b83aea4ff8df060db2378`)  
**Machine-Readable Archive:** [`experiments/cognition/deepseek-r1-qwen-14b/FINAL_RESULTS.json`](../../experiments/cognition/deepseek-r1-qwen-14b/FINAL_RESULTS.json)  
**Hugging Face Bundle:** https://huggingface.co/ShamelesAbyss/DeepSeek-R1-Distill-Qwen-14B-QMF

---

## 1. Upstream Provenance, Hardware Admission & Host RAM Floor

- **Upstream Model:** `deepseek-ai/DeepSeek-R1-Distill-Qwen-14B` (`mit` license)
- **Pinned Revision:** `1df8507178afcc1bef68cd8c393f61a886323761`
- **Architecture:** `Qwen2ForCausalLM` (`qwen2`, `48` layers, `hidden_size=5120`, `intermediate_size=13824`, `40` attention heads, `8` KV heads, `rope_theta=1000000.0`, `use_sliding_window=false`, vocab `152,064`, `579` tensors, `14,770,033,664` parameters)
- **Source Safetensors (4 Shards):** `29,540,133,872` bytes (`27.51 GiB`)
- **Resident BF16 Refusal (`bf16-memory-preflight.json`):** Refused under the `7.76 GiB` VRAM ceiling and `6.0 GiB` host free RAM floor (`17,007,681,536` B / `15.84 GiB` free RAM at preflight). Bounded **`streaming_reference=true`** computed exact BF16 reference logits (`Ref PPL = 10.470629`) while keeping `14.74+ GiB` host RAM free (`pressure_warning=false`).
- **8 GiB Laptop Residency & Immutable `6.0 GiB` Host RAM Floor (`int3-ram-floor-record.json`):**
  - Inside `campaign run`, both **`int3-general.qmf`** (`5,688,420,880` B / `5.30 GiB` GPU weight alloc, `337/337` GPU ops) and **`qmr-300-general.qmf`** (`5,223,662,288` B / `4.86 GiB` GPU weight alloc, `337/337` GPU ops) executed **100% GPU-resident (`GpuFull`, `INT8` KV)** across all `64` core campaign tasks (`TITAN`, `CHIMERA`, `SCRIBE`, `CONVERGENCE`).
  - Under subsequent per-subprocess `MICRO` / `Reasoning` runners with desktop apps holding `~13.8 GiB` host RAM (`~18.0 GiB` free out of `31.78 GiB`): **`qmr-300-general.qmf`** (`11.10 GiB` peak working set) cleared the immutable `6.0 GiB` floor cleanly (`min_free_GiB = 6.82 GiB`) and completed both `MICRO` and `8K/4K` `Reasoning` on **`GpuFull` (`--backend gpu`)**, whereas **`int3-general.qmf`** (`12.05 GiB` peak working set) dipped to `5.82 GiB` free on both `gpu` and `gpu-hybrid`, triggering strict safety refusal (`refused_by_6gib_host_ram_safety_floor`) without closing user applications or bypassing the floor.

| Representation | Exact Bytes | Effective BPP | Ratio vs Source | GPU Weight VRAM | Full-File SHA-256 |
|---|---:|---:|---:|---:|---|
| `int3-general.qmf` | `6,003,510,565` | `3.251725` | `4.9205×` | `5,688,420,880` B (`5.30 GiB`) | `d9669814fe9ddaa7571de4aa08dc8f1ebc07b2a9cb36b8a2fe5027a52f1a872a` |
| `qmr-300-general.qmf` | `5,538,753,679` | `2.999995` | `5.3334×` | `5,223,662,288` B (`4.86 GiB`) | `2c5eb036412b5f3ae3aede3258fc51e6c90d0b19a7519ac0d053364115d48b81` |

---

## 2. Numerical Fidelity, `GpuFull` Parity & Suites

- **`GpuFull` (`--backend gpu`) vs `GpuHybrid` Parity Preflight (`ctx=2048`, `int8` KV, `max=128`):**
  - `int3-general`: **128/128 bit-exact token parity** (`3.89 tok/s` `GpuFull` vs `2.65 tok/s` `gpu-hybrid`).
  - `qmr-300-general`: **128/128 bit-exact token parity** (`4.70 tok/s` `GpuFull` vs `1.79 tok/s` `gpu-hybrid`, **`2.63×`** speedup).
- All campaign suites ran **100% GPU-resident** (`337` GPU operators, `0` CPU fallbacks, `207,618,048` B / `198.00 MiB` peak INT8 KV at `ctx=2048`).

| Variant | Mean Frobenius Err | Cand PPL (`Ref 10.4706`) | PPL Ratio | Mean KL | Top-1 | Composite Fidelity | TITAN `/12` | CHIMERA `/12` | SCRIBE `/16` | CONVERGENCE `/24` | MICRO `/10` | Adaptive Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `int3-general` | `0.2270` | **`11.348359`** | **`1.0838×`** | **`0.123414`** | **`89.20%`** | **`90.74%`** | **`6/12`** (`4.71 tok/s`) | `5/12` (`4.72 tok/s`) | `1/16` (`4.56 tok/s`) | **`8/24`** (`4.35 tok/s`) | Refused (`6 GiB` floor) | Skip (`0` qualifiers) |
| `qmr-300-general` | **`0.2240`** | `11.896446` | `1.1362×` | `0.202889` | `85.23%` | `86.62%` | `5/12` (`5.59 tok/s`) | `5/12` (`5.66 tok/s`) | `1/16` (`5.47 tok/s`) | `4/24` (`5.08 tok/s`) | `0/10` | Skip (`0` qualifiers) |

| Reasoning (`ctx=8192`, `max=4096`, greedy, `int8` KV) | Backend | Strict `<final>` Pass | Raw Ground-Truth Output Match (Diagnostic) | Closed `</think>` | Capped (`4096`) |
|---|---|---:|---:|---:|---:|
| `int3-general` | *Refused (`6 GiB` RAM floor)* | — | — | — | — |
| `qmr-300-general` | `gpu` (`GpuFull`) | `0/12` | **`10/12`** (`R01–R10` exact answers; wrote `<final>ANSWER</final> <val>`) | **`10/12`** | `2` (`R11` inline loop, `R12` cap) |

---

## 3. Critical Scientific Insights

- **Highest Numerical & Structural Fidelity in Wave I:** `14B int3-general` set the Wave I highs for KL divergence (`0.1234`), Top-1 token agreement (`89.20%`), and composite fidelity (`90.74%`), matching `CONVERGENCE` (`8/24`) and `TITAN` (`6/12`) peaks.
- **Exact Memory Advantage of `QMR-300` on 8 GiB Hardware:** At `14B`, saving **`464.76 MB`** (`443.2 MiB` VRAM, `~0.95 GiB` host working set) both raised `GpuFull` decode throughput by **`+17–20%`** (`5.08–5.66 tok/s` vs `4.35–4.72 tok/s`) and provided the `0.82 GiB` RAM margin needed to clear the `6.0 GiB` host safety floor cleanly.
- **Raw Reasoning Audit (`10/12` Correct vs `0/12` Strict Contract):** On `8K/4K` Reasoning, `14B qmr-300-general` closed `</think>` in **338–2,097 tokens** on `R01–R10` and produced the **exact ground-truth solution on all 10 (`10/12`)** (`254`, `2418`, `220.32`, `Alice=knave,Bob=knight`, `{x:2,y:3,heading:"W"}`, `834`, `-6`, `1..=n`, `{gcd:42,lcm:252}`, `four`), failing the frozen strict regex solely by echoing `<final>ANSWER</final> <value>` (or a JSON fence on `R09`) instead of `<final><value></final>`.
