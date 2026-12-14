# COGNITION Model 4 — `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B`

**Campaign:** `PROJECT CONVERGENCE — WAVE I | COGNITION`  
**Platform:** `qml 0.12.1` (`v0.12.1 | RESONANCE`, commit `c85f8d71986f6b1eccc9c1fc16aa61f0b03d1027`, Windows portable binary SHA-256 `f6af0eb633dd14818661ab63df156baa41bb73520a3b83aea4ff8df060db2378`)  
**Machine-Readable Archive:** [`experiments/cognition/deepseek-r1-0528-qwen3-8b/FINAL_RESULTS.json`](../../experiments/cognition/deepseek-r1-0528-qwen3-8b/FINAL_RESULTS.json)  
**Hugging Face Bundle:** https://huggingface.co/ShamelesAbyss/DeepSeek-R1-0528-Qwen3-8B-QMF

---

## 1. Upstream Provenance, YaRN RoPE & Hardware Admission

- **Upstream Model:** `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B` (`mit` license)
- **Pinned Revision:** `6e8885a6ff5c1dc5201574c8fd700323f23c25fa`
- **Architecture:** `Qwen3ForCausalLM` (`qwen3`, `36` layers, `hidden_size=4096`, `32` attention heads, `8` KV heads, `head_dim=128`, `q_norm`/`k_norm`, `rope_theta=1000000.0`, `yarn` RoPE scaling `factor=4.0`, `original_max_position_embeddings=32768`, vocab `151,936`, `399` tensors, `8,190,735,360` parameters)
- **YaRN `attn_factor` Provenance (`v0.12.1 | RESONANCE`):** Upstream `config.json` emits `"attn_factor": 0.8782488562869419`. In agreement with Hugging Face `transformers`, `vLLM`, and `llama.cpp` reference implementations, `qml v0.12.1` preserves `"attn_factor"` in `legacy_attn_factor` without aliasing `"attention_factor"`, applying canonical YaRN magnitude scaling `get_mscale(4.0) = 1.138629436111989`.
- **Sidecar Note:** Upstream repository revision `6e8885a6ff5c1dc5201574c8fd700323f23c25fa` omits `generation_config.json` (`eos_token_id = 151645` sourced from `config.json`; `<think>` = `151667`, `</think>` = `151668`).
- **Source Safetensors (2 Shards):** `16,381,516,796` bytes (`15.26 GiB`: shard 1 `8,610,202,930` B, shard 2 `7,771,313,866` B)
- **Resident BF16 Refusal (`bf16-memory-preflight.json`):** Refused under the host `6.0 GiB` free RAM floor and `7.76 GiB` VRAM ceiling (`17,319,907,328` B free RAM leaves `0.87 GiB` after `15.26 GiB`). Bounded **`streaming_reference=true`** computed exact BF16 reference logits (`Ref PPL = 8.997954`).

| Representation | Exact Bytes | Effective BPP | Ratio vs Source | GPU Weight VRAM | Full-File SHA-256 |
|---|---:|---:|---:|---:|---|
| `int3-general.qmf` | `3,328,710,471` | `3.251196` | `4.9213×` | `3,078,346,448` B (`2.87 GiB`) | `a70f9ac03b3afbec4b6386c94a625ec33182518f02802e7478a646627fb7acf9` |
| `qmr-300-general.qmf` | `3,071,507,204` | `2.999982` | `5.3334×` | `2,821,143,536` B (`2.63 GiB`) | `f4c5024745415f45def9c645d87e875ae39ce0be68c61307460092cd2448fa6a` |

---

## 2. Numerical Fidelity, `GpuFull` Parity & 74-Task Suites

- **`GpuFull` (`--backend gpu`) Parity Preflight (`ctx=2048`, `int8` KV, `max=128`):**
  - `int3-general`: Exact bit-for-bit token parity through the first `42` generated tokens; **`18.36 tok/s`** (`GpuFull`) vs `3.35 tok/s` (`gpu-hybrid`, **`5.48×`** speedup).
  - `qmr-300-general`: Phrasing diverged at token 2 with both backends executing `37 * 20 = 740, 37 * 4 = 148, 740 + 148 = 888`; **`16.59 tok/s`** (`GpuFull`) vs `3.43 tok/s` (`gpu-hybrid`, **`4.84×`** speedup).
- All 74 standard tasks and 12 supplemental reasoning tasks executed **100% GPU-resident** (`253` GPU operators, `0` CPU fallbacks, `155,713,536` B / `148.50 MiB` peak INT8 KV at `ctx=2048`).

| Variant | Mean Frobenius Err | Cand PPL (`Ref 8.9980`) | PPL Ratio | Mean KL | Top-1 | Composite Fidelity | TITAN `/12` | CHIMERA `/12` | SCRIBE `/16` | CONVERGENCE `/24` | MICRO `/10` | Adaptive Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `int3-general` | `0.2261` | `9.614538` | `1.0685×` | `0.260925` | `83.52%` | `88.55%` | `2/12` (`22.83 tok/s`) | `1/12` (`22.22 tok/s`) | `1/16` (`21.86 tok/s`) | `4/24` (`21.52 tok/s`) | `0/10` | Skip (`0` qualifiers) |
| `qmr-300-general` | `0.2358` | **`9.102451`** | **`1.0116×`** | `0.416577` | `80.11%` | **`89.48%`** | `2/12` (`20.60 tok/s`) | **`4/12`** (`19.07 tok/s`) | `0/16` (`19.53 tok/s`) | `0/24` (`17.25 tok/s`) | `0/10` | Skip (`0` qualifiers) |

| Reasoning (`ctx=8192`, `max=4096`, `GpuFull`) | Strict `<final>` Pass | Raw `\boxed{...}` Exact Match (Diagnostic) | Closed `</think>` | Capped (`4096`) | Repeated-Line Flags |
|---|---:|---:|---:|---:|---:|
| `int3-general` | `0/12` | `0/12` | `4/12` | `8` | `3` |
| `qmr-300-general` | `0/12` | `0/12` | `4/12` | `8` | `4` |

---

## 3. Scientific Findings (Numerical Fidelity vs. Long-Horizon Reasoning Length)

- **Highest Relative Numerical Fidelity at 8B:** On standard calibration text (`Ref PPL = 8.9980`), `qmr-300-general` achieved the lowest perplexity distortion in Wave I (`1.0116×`, `89.48%` composite fidelity), beating `int3-general` (`1.0685×`, `88.55%` fidelity), and outperformed `INT3` on `CHIMERA` (`4/12` vs `1/12`).
- **Numerical Fidelity vs. Behavioral Collapse under Deep Reasoning Budgets:** Despite near-BF16 calibration perplexity, `DeepSeek-R1-0528-Qwen3-8B` naturally generates substantially longer chains of thought than the original R1 distills; after 3-bit compression under greedy decoding (`temperature = 0`), **6–9/16 `SCRIBE`** tasks and **7–13/24 `CONVERGENCE`** tasks triggered repetition failures, and **`8/12`** supplemental reasoning cases exhausted the fixed `4096`-token budget before closing `</think>`, yielding `0/12` strict and `0/12` `\boxed{}` matches. This provides crisp controlled evidence that calibration-text perplexity (`1.01×`) alone does not prevent long-horizon reasoning-length overflow and repetition drift under `3.0–3.25 bpp` compression.
- Neither variant met canonical specialization thresholds (`>= 9/12` TITAN/CHIMERA or `>= 12/16` SCRIBE), so no conditional `QMR-275 LaTeX` artifact was forged.
