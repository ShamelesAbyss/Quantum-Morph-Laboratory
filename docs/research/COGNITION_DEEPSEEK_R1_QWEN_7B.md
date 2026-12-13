# COGNITION Model 2 — `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`

**Campaign:** `PROJECT CONVERGENCE — WAVE I | COGNITION`  
**Platform:** `qml 0.12.0` (`v0.12.0 | CONVERGENCE`, commit `f769ae53b443b06705269286e6ae4a06f871571e`, Windows portable binary SHA-256 `2c852ed6c019ff8b11ce51184a3cd084f44be1964c9ce8d6fb6fb65ec51ac1f0`)  
**Machine-Readable Archive:** [`experiments/cognition/deepseek-r1-qwen-7b/FINAL_RESULTS.json`](../../experiments/cognition/deepseek-r1-qwen-7b/FINAL_RESULTS.json)  
**Hugging Face Bundle:** https://huggingface.co/ShamelesAbyss/DeepSeek-R1-Distill-Qwen-7B-QMF

---

## 1. Source, Hardware Admission & BF16 Safety Gate

- **Upstream Model:** `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` (`mit` license)
- **Pinned Revision:** `916b56a44061fd5cd7d6a8fb632557ed4f724f60`
- **Architecture:** `Qwen2ForCausalLM` (`qwen2`, 28 layers, `hidden_size=3584`, `4` KV heads, vocab `152,064`, `339` tensors, `7,615,616,512` parameters)
- **Reasoning Markers & EOS Verified:** `<think>` = `151648`, `</think>` = `151649`, EOS = `151643`
- **Source Safetensors (2 Shards):** `15,231,271,850` bytes (`14.19 GiB`: shard 1 `8,606,596,466` B, shard 2 `6,624,675,384` B)
- **Resident BF16 Refusal (`deepseek-r1-qwen-7b-bf16-memory-preflight.json`):** Refused under the host `6.0 GiB` free RAM floor and `7.76 GiB` VRAM ceiling (`15.17 GiB` free RAM at preflight leaves only `~0.98 GiB` after `14.19 GiB`). Bounded **`streaming_reference=true`** computed exact BF16 reference logits (`Ref PPL = 14.007603`).

| Representation | Exact Bytes | Effective BPP | Ratio vs Source | GPU Weight VRAM | Full-File SHA-256 |
|---|---:|---:|---:|---:|---|
| `int3-general.qmf` | `3,095,137,383` | `3.251358` | `4.9210×` | `2,875,697,232` B (`2.68 GiB`) | `92f9f429e3159a8f4df7c3005e374553285cd8f9b90a87f72ded6fabab641a45` |
| `qmr-300-general.qmf` | `2,855,844,437` | `2.999988` | `5.3334×` | `2,636,403,856` B (`2.46 GiB`) | `aaf88218b99e7dc5279d090643adf8e6f5ff928849055c9e87a886adc99c1f9a` |

---

## 2. Numerical Fidelity, `GpuFull` Parity & 74-Task Suites

- **`GpuFull` (`--backend gpu`) Parity Preflight (`ctx=8192`, `int8` KV, `max=128`):**
  - `qmr-300-general`: **128/128 bit-exact token match**, `28.93 tok/s` (`GpuFull`) vs `3.27 tok/s` (`gpu-hybrid`, **`8.85×`** speedup).
  - `int3-general`: Both backends derived exact `254` (phrasing differed from token 0), `32.14 tok/s` (`GpuFull`) vs `3.57 tok/s` (`gpu-hybrid`, **`9.00×`** speedup).
- All 74 standard tasks and 12 supplemental reasoning tasks executed **100% GPU-resident** (`197` GPU operators, `0` CPU fallbacks, `60,555,264` B KV peak at `ctx=2048`).

| Variant | Mean Frobenius Err | Cand PPL (`Ref 14.0076`) | PPL Ratio | Mean KL | Top-1 | Composite Fidelity | TITAN `/12` | CHIMERA `/12` | SCRIBE `/16` | CONVERGENCE `/24` | MICRO `/10` | Adaptive Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `int3-general` | `0.2326` | `15.337372` | `1.0949×` | `0.260639` | `82.39%` | `86.86%` | `6/12` (`25.54 tok/s`) | `5/12` (`26.55 tok/s`) | `2/16` (`24.76 tok/s`) | `8/24` (`25.68 tok/s`) | `0/10` | Skip (`0` qualifiers) |
| `qmr-300-general` | `0.2321` | `18.942105` | `1.3523×` | `0.465759` | `75.00%` | `74.47%` | `5/12` (`25.44 tok/s`) | `4/12` (`24.75 tok/s`) | `3/16` (`24.68 tok/s`) | `5/24` (`23.31 tok/s`) | `0/10` | Skip (`0` qualifiers) |

| Reasoning (`ctx=8192`, `max=4096`, `GpuFull`) | Strict `<final>` Pass | Raw `\boxed{...}` Exact Match | Closed `</think>` | Capped (`4096`) | Repeated-Line Flags |
|---|---:|---:|---:|---:|---:|
| `int3-general` | `1/12` | `4/12` | `12/12` | `1` | `1` |
| `qmr-300-general` | `1/12` | `4/12` | `11/12` | `1` | `1` |

---

## 3. Scaling Observation (`1.5B` → `7B`)
- Moving from `1.5B` to `7B` substantially reduced compressed reasoning collapse: `</think>` completion jumped from `6/12` → `12/12` (`INT3`) and `7/12` → `11/12` (`QMR-300`), `4096`-token budget caps dropped from `5–6/12` → `1/12`, `\boxed{}` mathematical solutions rose from `0–2/12` → `4/12`, and `convergence-suite-v1` improved from `0/24` (`1.5B` compressed) to **`8/24` (`INT3`)** and **`5/24` (`QMR-300`)**.
- Both `7B` variants still fall below canonical specialization thresholds (`>= 9/12` TITAN/CHIMERA or `>= 12/16` SCRIBE), so no `QMR-275 LaTeX` profile was forged.
