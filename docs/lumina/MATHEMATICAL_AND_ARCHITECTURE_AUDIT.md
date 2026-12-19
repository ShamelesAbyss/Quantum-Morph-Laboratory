# OPERATION LUMINA — Mathematical, Compression, GPU & Architecture Audit

**Date:** 2026-12-19  
**Scope:** `AXIOM` (math/quantization), `QUASAR` (MAP-B bounded-memory screening), `PRISM` (WGPU/Vulkan `GpuFull` & `head_dim=512` INT8 KV), `SPECTER` (Gemma 4 & cross-architecture matrix), `SENTINEL` (security/crash/resource lifetimes).

---

## 1. `QUASAR` — Single-Pass Shared Chunked MAP-B Screening (`implemented` & `unit-tested`)

- **Defect / Bottleneck Found (`crates/qml-quant/src/resonance.rs`):** Previously, `profile_tensor_for_resonance_chunked` performed **10 separate row-chunked decode/read passes** across oversized tensors (1 Frobenius/probe pass + 9 sequential `quantize_from_row_chunks` passes for `tern128..q8`), decoding `[262144, 8960]` (`17.50 GiB` as FP64) 10 times (~38 min on Gemma 4 E2B-it `QMR-300` Pass 1) and accumulating all 9 full quantized matrices in host RAM simultaneously.
- **Fix Landed:** Refactored `profile_tensor_for_resonance_chunked` to align `step` to `lcm(align_q4, align_q8)` when within `2×`, read each row chunk **exactly once**, compute Frobenius norm + probe matvecs, evaluate all 9 linear quantizers **in parallel via Rayon** on the shared immutable `&chunk`, accumulate `header_bytes + sum(body_bytes)` and squared probe residuals, and **immediately drop** each quantized chunk matrix.
- **Verified Equivalence:** `chunked_quantizers_and_resonance_profile_match_whole_matrix_exactly` passed with exact `total_bytes`, `< 1e-12` matvec relative error parity vs `profile_tensor_for_resonance_calibrated`, and a hard assertion verifying `read_chunk` executes **`1×` per chunk** (`10× -> 1×` for linear candidates; `11× -> 2×` when `include_vq == true`). Real physical wall-clock speedup on a Gemma 4 E2B-it `[262144, 8960]` fixture is reported separately in `PHYSICAL_QUALIFICATION_REPORT.md` (not extrapolated from call counts alone).

## 2. `AXIOM` — Quantization & Numerical Integrity Audit (`source-audited` & `unit-tested`)

- `hadamard_hessian_rotation_preserves_quadratic_form_exactly`, `condition_aware_shrinkage_stabilizes_ill_conditioned_gptq`, `hessian_weighted_map_b_ablation_reduces_calibrated_output_distortion`, `gemma4_ple_role_weights_and_floors_protect_per_layer_projections`, and `baseline_row_chunked_assembly_is_bit_identical_to_whole_matrix` all pass (`37/37` tests in `qml-quant`).
- **PRISMATIC E2B-it Fidelity Diagnosis (Honest Assessment):** Preserved archive results (`int3-general`: `8/12` TITAN, `9/12` CHIMERA, `9/10` MICRO, `KL 1.846`; `qmr-300-general`: `1/12` TITAN, `3/12` CHIMERA, `3/10` MICRO, `KL 1.964`; `qmr-275-latex`: `0/64` collapse, `KL 2.865`) reflect a **sharp sub-`3.25 bpp` behavioral cliff** on the heavily embedding/PLE-dominated `E2B` backbone (`59.2%` embedding/PLE params) combined with greedy `temperature=0` `--think` loops (upstream Gemma 4 recommends `temp=1.0, top_p=0.95, top_k=64` for thinking mode). No arithmetic bug was found in `qmr-300` quantization itself.

## 3. `PRISM` — WGPU `head_dim=512` INT8 KV & Residency Audit (`source-audited`)

- Audited `ROPE_AND_KV_APPEND_INT8_WGSL` (`crates/qml-hardware/src/gpu_full.rs:573–715`):
  - Per-head `absmax` reduction across `512` floats (`64` threads × `8` floats), safe zero guard (`select(..., 0.0, sh_mk[0] <= 0.0)`), symmetric `i8` packing (`4× i8 / u32`, `words_per_head = 128`), and uniform workgroup control flow (`head = wid.x`).
  - **Root cause of wider INT8 KV delta at `head_dim=512` vs `head_dim=64..128`:** Single-scalar per-head absmax shares one quantization step across **512 dimensions** (4–8× wider), so any single outlier channel inflates step size across the other 511 channels. Indexing and packing are mathematically faithful.
- **Residency Truthfulness:** Q-Synapse Runtime Inspector now explicitly discloses that Gemma 4 `embed_tokens_per_layer` resides in **CPU RAM** while transformer layers and LM head execute on GPU (`277 GPU / 0 CPU ops`).

## 4. `SPECTER` — Supported Architecture Matrix

| Family | Key Features | Physical Status |
|---|---|---|
| `Qwen2` / `Qwen2.5` (`1.5B–14B`) | GQA, biases, standard RoPE, `GpuFull` | Physically qualified (`TITAN`, `GENESIS`, `COGNITION`) |
| `Qwen3` (`0528-8B`) | `q_norm`/`k_norm`, YaRN RoPE, `GpuFull` | Physically qualified (`COGNITION`) |
| `Llama 3` (`DeepSeek-Llama-8B`) | Wavelength-band `llama3` RoPE, `GpuFull` | Physically qualified (`COGNITION`) |
| `Mistral` (`Small-24B`) | Sliding/GQA, split/full residency | Physically qualified (`TITAN`) |
| `Liquid AI` (`LFM2`, `LFM3`, `LFM2.5-8B-A1B`) | `ShortConv` hybrid, sparse MoE + dynamic GPU expert cache | Physically qualified (`CHIMERA`); `LFM3-VL`/`Audio`/`Omni` experimental/audit-only |
| `SmolLM2` (`135M–1.7B`) | Standard Transformer, `GpuFull` | Physically qualified (`GENESIS`) |
| `Gemma 4` (`E2B-it`, `text_only`) | PLE, KV sharing, proportional RoPE, `head_dim=256/512`, GeGLU, 4-norm sandwich, softcap, multi-EOS `[1,106,50]`, `<\|channel>thought` | `E2B-it` `text_only` physically qualified (`v0.12.4`); **`E4B-it`, `12B-it`, `26B-A4B`, `31B` NOT physically qualified** |

## 5. `SENTINEL` — Crash & Security Summary

- See [`INCIDENT_AUDIT.md`](INCIDENT_AUDIT.md): `qml.exe` `0xc0000005` offsets `0x90784e`/`0x90785c` coincided with 7 unrelated `MsMpEng.exe` `0xc0000005` crashes + `setup.tmp` crash and 2 separate BSOD minidumps (`12/05` and `12/15`). Root cause remains unresolved pending host/dump diagnostics.
- `Q-UPDATE` security boundaries audited: zero `unsafe`, HTTPS + host allowlist + redirect cap, strict non-downgrade `SignaturePolicy`, hardened ZIP/TAR.GZ extractors, TOCTOU SHA-256 re-verification, `UpdateLock`, active workload refusal, durable rollback journal, `cargo deny check` clean (`advisories/bans/licenses/sources ok`).
