# Roadmap

Status key: **Done** means implemented, tested, and verified on `main`; **Experimental** means working research implementation with reproducible benchmarks; **Next** is planned future work. The complete master directive is preserved in [`MASTER_DEVELOPMENT_DIRECTIVE.md`](MASTER_DEVELOPMENT_DIRECTIVE.md).

## Active owner-authorized assignment — PROJECT GENESIS

Current software checkpoint: [v0.11.1 Divergence](docs/releases/v0.11.1.md). Completed GENESIS evaluations retain their original engine attribution. This release does not authorize or restart supplemental model compression, evaluation, publication or archive changes. The [GENESIS handoff](docs/handoffs/PROJECT-GENESIS.md)
records current progress and limits. Historical roadmap authorizations below do
not restart previous campaigns or authorize a new application milestone.

## Historical milestone — PROJECT NEXUS / Q-Synapse v0.7.0

This active request supersedes the historical stop/authorization language below only for PROJECT NEXUS. Phase 1's pinned Hugging Face QMR-200 download/import was verified against the preserved local artifact. Phase 2 adds the Q-Synapse native Chat workspace, Q-Core loading, and explicit loopback QML Serve HTTP/SSE; the local QMR-200 path loaded, passed `/health`, streamed a real chat reply, and preserved its raw response. Follow-up detached-child tests now prove health and streamed Chat after hidden-launcher exit, then graceful shutdown (14.03 GiB free-RAM preflight; 1,474.42 seconds). They do not automate graphical-window closure. Phase 4 now adds bounded public Hub identifier search and a file inventory pinned to an immutable commit SHA; this stage is metadata-only and offers only root-level QMFs with LFS SHA-256 for explicit verified import. See [`docs/QSYNAPSE_HF_E2E.md`](docs/QSYNAPSE_HF_E2E.md), [`docs/QSYNAPSE_HF_DISCOVERY.md`](docs/QSYNAPSE_HF_DISCOVERY.md), and [`docs/QSYNAPSE_IMPLEMENTATION_STATUS.md`](docs/QSYNAPSE_IMPLEMENTATION_STATUS.md).

The conservative Reasoning parser/display is implemented for complete literal `<think>...</think>` spans, with raw output preserved and ordinary-output fallback. Its synthetic marker tests are complemented by a regression against the preserved real QMR-200 `Hello!` response, which verifies unchanged no-marker fallback only; no real reasoning-marker emission, reasoning-specific measurement, or graphical interaction is verified. Bounded text attachments and user-controlled request-context trimming are now implemented: up to four UTF-8 text files, 256 KiB each, 512 KiB combined, with a 768 KiB composed-user-message ceiling; PDF/OCR and binary inputs are unsupported. The user may send 0–63 prior turns plus the current turn; older transcript data stays saved, and exact ChatML prompt-token/context reserve is shown when the local tokenizer is known. Tests cover selection, saved-history preservation, prompt budgeting, and malformed/oversized attachments. Basic model switching safety is now implemented: one desktop model at a time, explicit unload, load blocking during active work or any known model/listener/standalone endpoint, and disconnect-only behavior for a service not created by the desktop. This guard is covered by tests but does not demonstrate sequential real-artifact replacement or measured RAM/VRAM peaks. Comparison now has an implemented local sequential QMF runner/UI with shared request settings, integrity/sidecar identities, representation summaries, measured available-RAM samples, raw response capture, explicit cancellation outcomes, and create-new JSON export; only synthetic artifact/report validation has run, and no real multi-artifact generation result exists. This is not a completed milestone: real-model reasoning-marker and GUI validation, safe Agent execution, real-artifact Comparison (including a defensible BF16 baseline where feasible), measured real-artifact switching, automated graphical-window-close validation, and PRISM responsive/accessibility visual modes remain unfinished. Detached-child Chat is validated after hidden-launcher exit only; do not represent it as graphical-window-close evidence. Hub discovery is limited to public ungated metadata and safe root-level QMFs with verifiable LFS hashes; gated/private access, authentication and nested-QMF import remain unavailable. Preserve prior capabilities, research, releases, distribution rules and the exact memorial. Implement and validate each increment on `main`; do not tag or publish v0.7.0 until the entire requested specification and all repository release gates pass.

## Completed Foundations & Milestones (`v0.1.0-alpha.1` → `v0.6.0`)

- **Done — Foundation & MIT License:** Public repository on `main`, Rust 2024 workspace (13 safe-Rust crates), `#![forbid(unsafe_code)]`, zero Python dependencies, Windows + Ubuntu CI, `cargo-deny` zero-ignored-advisories policy, MIT License (`LICENSE`), automated public GitHub Releases with SHA-256 checksums, and 17-topic source-backed prior-art review.
- **Done — Milestones I–IV (Q-Scope, Baselines, RMQ, MAP, Out-of-Core QMF v1 & Atomic Q-Forge):** Streaming Safetensors & GGUF v2/v3 readers, exact bit-level codecs, one-sided Jacobi & HMT SVD, Grassmannian cross-layer affinity, conventional baselines, outlier-peeled RMQ Shared-Basis/Core, affinity-gated RMQ, constant-memory two-pass MAP, out-of-core `QmfFileReader`, and atomic Q-Forge with cooperative cancellation.
- **Done — PROJECT ACCELERATION, Q-Behavior & PROJECT PRISM (`v0.2.0-alpha.1` → `v0.3.0`):** Persistent GPU-resident compressed inference (`GpuHybrid`), `qml-behavior` mechanistic tracing/RSA/reversible causal ablations, stratified `qml-genesis` with QMF export, and the **PROJECT PRISM** native multi-pass WGPU 3D scientific observatory (`7` WGSL shaders, `Rgba16Float` HDR bloom, interactive 3D picking across 7 workspaces, `157–187 FPS`).
- **Done (Experimental) — PROJECT RESONANCE & EVENT HORIZON Wave I (`v0.4.0`):** Complete-artifact Sub-3-Bit Ladder (`QMR-300..150`), blockwise Randomized FWHT incoherence (`−37.9%` / `−39.5%` KL, `137.5×` / `209.4×` lower PPLx at zero extra bytes), LS-refitted `INT3`/`INT2`/base-3 `TERNARY`, LUT RVQ, PROJECT ECHO, variance-additive `MAP-B`, 4-category Capability Retention Suite, 9 persistent GPU WGSL matvec kernels, Consumer VRAM Fit Matrix, and `exp-004` Stage A benchmarks.
- **Done (Experimental) — PROJECT EVENT HORIZON Wave II (`v0.5.0`–`v0.5.1`):** Activation-Aware Blockwise Cholesky GPTQ + Hadamard (`qml-quant::gptq`), single-submission `QCoreBackend::GpuFull` (`22.1×` speedup, `40.7–63.3 tok/s`), Qwen2 biases, multi-shard `SafetensorsSource`, GGUF K-quants (`Q2_K..Q6_K`), `ReferenceSuiteCache`, hardware-only WGPU compute selection, and `exp-005` Stage A/B/C scaling (`360M → 1.5B → 1.7B → 2-shard 3B`).
- **Done (Experimental) — PROJECT EVENT HORIZON Wave III (`v0.6.0`):**
  - **Layer-by-Layer Streaming BF16 Calibration & Reference Engine (`qml-runtime::streaming`):** Calibrates and reference-evaluates `14.19 GiB` 4-shard `Qwen2.5-7B-Instruct` in **`444.5 MiB` peak VRAM** (`196.8s`) with compact binary `QCAL1` & `QREF1` disk caching (`PayloadBudget` up to `8 GiB/tensor`, `64 GiB/total`).
  - **GPU-Resident Per-Head INT8 KV-Cache (`gpu_full.rs`):** `ROPE_AND_KV_APPEND_INT8_WGSL` + `GQA_ATTN_INT8_WGSL` delivering `~3.88×` smaller KV VRAM natively in `GpuFull` (`--kv-cache int8`).
  - **10th Persistent GPU WGSL Kernel (`MATVEC_VQ_WGSL`) & `fit_vq_calibrated`:** Direct GPU execution for all 10 compressed formats (`< 1e-4` CPU/GPU parity) + honest uncompensated RVQ negative control (`exp-006`).
  - **Stage D `Qwen2.5-7B-Instruct` (`7.62B`, `14.19 GiB` BF16) Live 8 GB GPU Breakthrough (`exp-006`):** `INT4` (`PPLx 0.98×`, `90.9%` Top-1, `3.71 GiB`), `INT3` (`PPLx 1.07×`, `86.3%` Top-1, `2.68 GiB`), **`INT2` (`2.251 bpp`, `PPLx 1.43×`, `65.7%` Top-1, `1.85 GiB` VRAM, `9.7 tok/s`)**, and **`QMR-200_GPTQ` (`2.000` exact complete bpp, `PPLx 2.13×`, `52.6%` Top-1, `1.63 GiB` VRAM — `8.00×` smaller than BF16, `9.1 tok/s`, breaking the 2.000 bpp barrier!)**.

## PROJECT AEGIS (v0.6.1)

Scoped artifact publication, required output projection correctness, bounded provenance-checked caches and accurate numerical fidelity terminology. Later milestones require separate authorization; no Wave IV work is included.

## PROJECT ATLAS (v0.6.2)

Disk-backed QMF v1 construction and Q-Forge integration with independent resource limits, verified AEGIS-safe publication and synthetic validation only. This establishes construction foundations; 14B/27B/32B experiments, sampled MAP-B, persistent/resumable jobs, new quantizers and architecture support remain separate unauthorized assignments.

## Next Milestones (PROJECT EVENT HORIZON Wave IV & Beyond)

The owner subsequently authorized PROJECT COLOSSUS v0.6.5 using exclusively
Qwen2.5-Coder-14B-Instruct, superseding the earlier 22B–24B selection. This one
experiment reuses existing algorithms and records objective coding-task
correctness separately from numerical fidelity. Only throughput reporting may
change in the application. All experiment data stays under D:\QML-COLOSSUS;
no additional model, new compression algorithm, architecture implementation or
graphical change is authorized. See experiment 007 and docs/PROJECT_COLOSSUS.md.
Stop after its validated, independently verified native public release.
Future items below remain proposals rather than authorization.

PROJECT SENTINEL v0.6.4 is strictly limited to runtime configuration admission, optional attention-bias correctness, synthetic validation and a verified release. The owner requires a stop after SENTINEL. No next milestone, real-model download, architecture implementation or compression/graphics work is authorized by this assignment. Its exact admission subset is documented in docs/RUNTIME_ADMISSION.md; independent real-model inference comparison remains outside this milestone.

CONTINUUM supersedes earlier authorization limits for continued correctness and scientific development, but does not validate the large-model projections below. The v0.6.3 restoration checkpoint establishes permanent distribution compliance and verifiable release infrastructure. The next correctness gates are strict supported-configuration admission, malformed optional-tensor errors and provenance-pinned independent small-model reference validation; see docs/CAPABILITIES.md. Large-model fit and performance remain unverified hypotheses.

- **Next — Stage E (`14B`) & Stage F (`27B–32B`) on 8 GB Consumer GPUs:** Add sampled-row fast `MAP-B` Pass 1 screening (10× faster on `7B–32B`), resumable layer-checkpointed disk streaming in Q-Forge, and benchmark `14B` (`~3.4–4.2 GiB` at `2.00–2.25 bpp`) and `27B–32B` (`~6.8–7.6 GiB` at `1.75–2.00 bpp`) live on an 8 GB RTX 4070!
- **Next — Breaking `< 2.00 bpp` (`1.75–1.50 bpp`) via Hessian-Compensated Lattice/Trellis Quantization:** Combine Wave III's `MATVEC_VQ_WGSL` + `H⁻¹` Cholesky error compensation (QuIP#/QTIP-style E8/trellis + block-128 GPTQ + PV-Tuning coordinate refinement) to push `7B–32B` below `1.75 bpp` cleanly.
- **Next — Extended Architectures & Hierarchical Activation-Calibrated Q-Genesis:** Add Mistral/Gemma/MoE routing, connect `qml-genesis` to cached `QCAL1`/`QREF1` evaluation, and expand long-context & coding/math capability suites.

---

## LUMINA, TITANFORGE & KEYSTONE distribution and ecosystem

- [v0.13.0 | LUMINA](docs/releases/v0.13.0.md): three-region obsidian/amethyst Q-Synapse conversational redesign, native transactional `Q-UPDATE` (`qml-update` + `qml-updater`), single-pass shared chunked MAP-B screening, and mathematical/GPU/incident audits.
- [v0.12.4 | TITANFORGE](docs/releases/v0.12.4.md): bounded-memory row-chunked compression (`embed_tokens_per_layer`), `--scope text-only` isolation, segmented WGPU storage buffers, and upstream Gemma 4 multi-EOS / `<|channel>thought` reasoning compliance.
- **Wave II | PRISMATIC Model 1 (`google/gemma-4-E2B-it` Emergency Closure, 2026-12-15):** Executed `int3-general.qmf` (`8/12` TITAN, `9/12` CHIMERA, `9/10` MICRO), `qmr-300-general.qmf` (`1/12` TITAN, `3/12` CHIMERA, `3/10` MICRO), and Adaptive-Specialization-triggered `qmr-275-latex.qmf` (`0/64` + `0/10 MICRO` repetition collapse) `100%` GPU-resident (`277/0`, INT8 KV), published all three to [`ShamelesAbyss/Gemma-4-E2B-it-QMF`](https://huggingface.co/ShamelesAbyss/Gemma-4-E2B-it-QMF) (`e417e9f5274add12f0a5bc63ea800f1b084d577d`, `16` repos / `45` QMFs / `111,750,822,001` B), recorded partial `8K/4K` reasoning (`12/12` `int3`, `7/12` `qmr-300` prior to host BSOD), preserved all local checkpoints without cleanup, and paused before `E4B-it` / `12B-it` (see [`PRISMATIC_GEMMA4_E2B.md`](docs/research/PRISMATIC_GEMMA4_E2B.md)).
- [v0.12.3 | KEYSTONE](docs/releases/v0.12.3.md): portable Linux packaging, pinned Hub loading, target-specific notices/SBOMs, and release validation.
- Hugging Face library registration (`library_name: quantum-morph-laboratory`) is merged and live on [`ShamelesAbyss/Gemma-4-E2B-it-QMF`](https://huggingface.co/ShamelesAbyss/Gemma-4-E2B-it-QMF).

## PROJECT CONVERGENCE (`v0.12.0` → `v0.12.2 | REFRACTION`) — Cross-Architecture Expansion

- **Delivered in `v0.12.0 | CONVERGENCE`, `v0.12.1 | RESONANCE`, & `v0.12.2 | REFRACTION`:**
  - Native **Gemma 4** admission, tokenizer/chat formatting, PLE, KV sharing, `k_eq_v`, proportional RoPE, and `26B-A4B` dense+fused-3D MoE runtime across CPU, INT8 KV, `GpuHybrid`, streaming calibration, and (`v0.12.2 | REFRACTION`) native single-submission **`GpuFull`** (`head_dim <= 512`, `Fp32`/`Int8` KV) for dense/PLE/KV-shared architectures (`docs/GEMMA4_ARCHITECTURE.md`, `docs/releases/v0.12.2.md`).
  - Native **Llama 3** & **YaRN** RoPE scaling (`v0.12.1 | RESONANCE`) across CPU, `GpuHybrid`, streaming BF16 reference/calibration, and `GpuFull` (`Fp32`/`Int8` KV), unblocking Models 3–4 (`docs/releases/v0.12.1.md`).
  - **Mathematical Evolution:** Block-Hessian quadratic distortion (`hessian_quadratic_rel_error`), Hessian-weighted `MAP-B` screening, condition-aware GPTQ shrinkage damping, and Gemma 4 PLE role protections (`docs/research/CONVERGENCE_MATHEMATICS.md`).
  - **Frozen `convergence-suite-v1` (24 Tasks / 8 Categories):** Deterministic cross-domain benchmark integrated into CLI, `qml-campaign`, and Q-Synapse/Desktop campaign selectors (`74` total tasks across 5 suites).
- **Authorized Wave Progression (`v0.12.0 | CONVERGENCE`):**
  - **Wave I | COGNITION (COMPLETE 2026-12-14 — Paused at 14B Ceiling):** Completed sequential execution & anonymous verification of (1) `DeepSeek-R1-Distill-Qwen-1.5B` (`v0.12.0`, `11 repos`), (2) `DeepSeek-R1-Distill-Qwen-7B` (`v0.12.0`, `12 repos`), (3) `DeepSeek-R1-Distill-Llama-8B` (`v0.12.1`, `13 repos`), (4) `DeepSeek-R1-0528-Qwen3-8B` (`v0.12.1`, `14 repos`), and (5) `DeepSeek-R1-Distill-Qwen-14B` (`v0.12.1`, [`COGNITION_DEEPSEEK_R1_QWEN_14B.md`](docs/research/COGNITION_DEEPSEEK_R1_QWEN_14B.md), **`15 repos / 42 QMFs / 106,521,198,845 bytes`**), plus consolidated family study ([`COGNITION_DEEPSEEK_FAMILY.md`](docs/research/COGNITION_DEEPSEEK_FAMILY.md)). Stopped strictly at `14B`.
  - **Wave II | PRISMATIC (Deferred — Awaiting Explicit Authorization After Wave I):** Gemma 4 family compression & scaling studies (`E2B` -> `E4B` -> `12B` / `26B-A4B` / `31B`)
  - **Wave III | NEXUS (Deferred):** NVIDIA open-weight / Nemotron architecture reconnaissance first
