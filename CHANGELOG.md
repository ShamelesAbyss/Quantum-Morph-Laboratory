## v0.13.0 | LUMINA (2026-12-19)

The Conversational Renaissance, native transactional updater, and single-pass MAP-B screening (`docs/releases/v0.13.0.md`):

- **Q-Synapse Conversational Redesign (`crates/qml-desktop`):** Three-region obsidian/amethyst layout (`#0D0B14`, `#14111E`, `#171320`, `#191422`, `#302440`, `#514065`) with collapsible sidebar, branching (`parent_id`), inline delete confirmation, clean active-model header, centered conversation column, right-aligned editable user bubbles, open assistant prose, truthful completed/streaming DeepSeek `<think>` & Gemma 4 `<|channel>thought` reasoning drawers, `Return to latest` auto-scroll, multiline Enter/Shift+Enter composer, and collapsible Runtime Intelligence Inspector (explicit Gemma 4 CPU-resident PLE vs GPU decoder distinction).
- **Q-UPDATE Native Application Lifecycle (`crates/qml-update`, `qml-updater`):** Official GitHub Releases API check, strict `semver` filtering, HTTPS host/redirect allowlist, zero-new-dependency hardened pure-Rust ZIP/TAR.GZ extractors, explicit `SignaturePolicy` (no silent downgrade), `qml-managed-files.json`, `UpdateLock`, active-workload refusal, TOCTOU SHA-256 re-verification, startup health marker handshake, automatic rollback, desktop panel (`src/qupdate_ui.rs`), and real Windows `qml-updater.exe` OS process-handoff E2E qualification (`docs/lumina/QUPDATE_E2E_QUALIFICATION.md`).
- **Single-Pass Shared Chunked MAP-B (`crates/qml-quant/src/resonance.rs`):** Reads each bounded row chunk once (`10× -> 1×` across all 9 linear quantizers), evaluates candidates in parallel via Rayon, and drops quantized chunk matrices immediately while preserving exact `total_bytes` and `< 1e-12` matvec error parity.
- **Audits (`docs/lumina/`):** Non-destructive crash/BSOD Event Log audit (`INCIDENT_AUDIT.md`), `ROPE_AND_KV_APPEND_INT8_WGSL` `head_dim=512` absmax analysis, cross-architecture matrix (`MATHEMATICAL_AND_ARCHITECTURE_AUDIT.md`), and RTX 4070 qualification (`PHYSICAL_QUALIFICATION_REPORT.md`).

## Research archive — PRISMATIC Model 1 (`google/gemma-4-E2B-it` Emergency Closure, 2026-12-15, no new application release)

- Published and anonymously verified `ShamelesAbyss/Gemma-4-E2B-it-QMF` (rev `e417e9f5274add12f0a5bc63ea800f1b084d577d`, Apache-2.0, `library_name: quantum-morph-laboratory`, `text_only` scope, executed on frozen `v0.12.4 | TITANFORGE`): `int3-general.qmf` (`1,889,247,236` B, `3.2521` bpp, `888.2 MiB` VRAM, TITAN `8/12`, CHIMERA `9/12`, MICRO `9/10`), `qmr-300-general.qmf` (`1,742,806,511` B, `3.0000` bpp, `748.5 MiB` VRAM, TITAN `1/12`, CHIMERA `3/12`, MICRO `3/10`), and Adaptive-Specialization-triggered `qmr-275-latex.qmf` (`1,597,569,409` B, `2.7500` bpp, `612.3 MiB` VRAM, `0/64` + `0/10 MICRO` repetition collapse preserved explicitly as negative research evidence), reconciling the master Hugging Face collection to **16 repositories, 45 QMF artifacts, `111,750,822,001` weight bytes**.
- Executed `100%` GPU-resident (`277` GPU / `0` CPU ops, INT8 KV) across all four core suites (`64` tasks) + `MICRO` (`10+2` tasks) + `ctx=8192` VRAM preflight (`12.18–19.60 tok/s`), reusing verified `_ref_logits.qref` & `_cal_profile.qcal`; on supplemental `8K/4K` `--chat --think` reasoning, `int3-general` completed `12/12` (`0/12` strict, `11/12` capped in `<|channel>thought`) while `qmr-300-general` completed `7/12` before a host Windows BSOD triggered an immediate non-destructive Emergency Closure preserving all local artifacts and checkpoints under [`docs/research/PRISMATIC_GEMMA4_E2B.md`](docs/research/PRISMATIC_GEMMA4_E2B.md) and [`experiments/prismatic/gemma-4-e2b-it/`](experiments/prismatic/gemma-4-e2b-it/FINAL_RESULTS.json).

## v0.12.4 | TITANFORGE (2026-12-15)

Real pretrained Gemma 4 engineering remediation (`docs/releases/v0.12.4.md`):

- **Bounded-memory chunked compression (`qml-model`, `qml-quant`, `qml-forge`, `qml-genesis`):** Added bounded `256 MiB` row-chunked safetensors FP64 readers and streaming chunked quantization/MAP-B paths, resolving the `17.50 GiB` whole-tensor decode failure on `[262144, 8960]` (`embed_tokens_per_layer.weight`) without raising `DEFAULT_MAX_TENSOR_BYTES` (`16.78–17.00 / 31.78 GiB` free host RAM maintained during real `E2B-it` qualification).
- **Multimodal scope isolation (`--scope text-only` / `--text-only`):** Isolated text-backbone tensors from `vision_tower`/`audio_tower` during compression and inference, recorded `model_scope` in QMF v1 manifests, and skipped unnecessary vision tower loading.
- **Segmented GPU storage buffers & honest residency:** Partitioned `PersistentGpuMatrix` across `max_storage_buffer_binding_size` with aligned row offsets on Vulkan/DX12, pinned `embed_tokens_per_layer` CPU-only, and gated `WGPU Full-Resident` telemetry on `full.has_lm_head()`.
- **Gemma 4 multi-EOS & upstream reasoning:** Admitted `eos_token_id` arrays (`[1, 106]` and `generation_config.json` `[1, 106, 50]`), wired `SamplingParams.stop_token_ids` + `TransformerConfig.eos_token_ids` across all decode backends, and aligned `<|think|>` prompts and `<|channel>thought\n...<channel|>` extraction with upstream Gemma 4 templates.
- **Pretrained qualification:** Verified `google/gemma-4-E2B-it` text-only `int3_hadamard.qmf` (`1,889,247,236` B, `3.252 bpp`, `888.2 MiB` VRAM, `KL = 1.846`, `Top-1 = 60.8%`) and `qmr-300.qmf` (`1,742,806,511` B, `3.000 bpp`, `748.5 MiB` VRAM, `KL = 1.964`, `Top-1 = 56.2%`), 100% greedy parity across `Cpu`/`GpuHybrid`/`GpuFull Fp32`/`GpuFull Int8`, and bit-exact regressions vs `v0.12.3` (`DeepSeek-R1-Distill-Qwen-1.5B` + `SmolLM2-135M`).

## v0.12.3 | KEYSTONE (2026-12-15)

- Verify pinned Hugging Face revisions and sidecars before registration and select the correct archived runtime configuration.
- Build Linux releases with a glibc 2.39 maximum symbol requirement for both native executables.
- Generate target-specific third-party notices and CycloneDX SBOMs, and enforce completeness and byte integrity in CI and release packaging.
- Gate publication on CPU inference from the exact packaged Windows and Linux CLIs.

## v0.12.2 | REFRACTION (2026-12-14)

Native single-submission **Gemma 4 `GpuFull`** execution (`docs/releases/v0.12.2.md`):

- Expanded `qml-hardware::gpu_full` WGSL kernels (`TokenStepParams`, `LayerAttnParams`, `head_dim <= 512`, `sh_k`/`sh_v` `512` floats, 8 per-thread attention accumulators) to support alternating sliding-window attention (`head_dim = 256`) and full attention (`global_head_dim = 512`), proportional RoPE (`rotary_pairs`), fixed `attn_scale`, raw K->V copy (`VEC_COPY_WGSL` for `attention_k_eq_v`), scaleless `v_norm`, and zero-allocation KV sharing across consumer layers (`num_kv_shared_layers`).
- Implemented `GEGLU_TANH_WGSL`, per-layer `intermediate_size` (`use_double_wide_mlp`), 4-norm decoder sandwich (`post_operator_norm`, `post_ffn_norm`), `GEGLU_TANH_OFFSET_WGSL` for chunked-prefill and decode **Per-Layer Embeddings (PLE)**, `VEC_SCALE_WGSL` (`layer_scalar`), $\sqrt{d_{\text{model}}}$ embedding scaling, and `final_logit_softcapping`.
- Admitted dense/PLE/KV-shared Gemma 4 (`E2B`, `E4B`, `12B`, `31B`) in `try_build_gpu_full_or_split` while fail-closing `26B-A4B` sparse MoE, Liquid `ShortConv`, and gated-attention layers to `GpuHybrid`, and added synthetic `head_dim = 512`, PLE, KV-share, `k_eq_v`, `INT3` Hadamard, and prefix-reuse `GpuFull` parity suites (`< 1e-3` `Fp32` KV and bounded `Int8` KV vs CPU).

## Research archive — COGNITION Model 5 & Wave I Closure (`DeepSeek-R1-Distill-Qwen-14B` + Consolidated Family Study, 2026-12-14, no new application release)

- Published and anonymously verified `ShamelesAbyss/DeepSeek-R1-Distill-Qwen-14B-QMF` (rev `589603ee54a47e1c3261824e6b4fbe5e7213ee6a`, MIT, `v0.12.1 | RESONANCE`): `int3-general.qmf` (`6,003,510,565` B, `3.2517` bpp, PPL `10.4706 -> 11.3484`, Top-1 `89.20%`, composite `90.74%`, TITAN `6/12`, CONVERGENCE `8/24`) and `qmr-300-general.qmf` (`5,538,753,679` B, `3.0000` bpp, PPL `11.8964`, Top-1 `85.23%`, composite `86.62%`), reconciling the master collection to **15 repositories, 42 QMFs, `106,521,198,845` weight bytes**.
- Verified **100% GPU-resident `GpuFull` execution** (`337/337` GPU ops, `0` CPU fallbacks, `128/128` bit-exact parity) within `8 GiB` VRAM (`4.86–5.30 GiB` weight VRAM); `qmr-300-general` cleared the `6.0 GiB` host RAM floor through `8K/4K` Reasoning (`10/12` closed `</think>`, `10/12` exact raw answers `R01–R10`), while `int3-general` `MICRO`/`Reasoning` (`12.05 GiB` peak WS -> `5.82 GiB` free) was safely refused under desktop baseline load (`int3-ram-floor-record.json`).
- Published Consolidated 5-Model COGNITION Family Study ([`COGNITION_DEEPSEEK_FAMILY.md`](docs/research/COGNITION_DEEPSEEK_FAMILY.md)), comparative SVG charts (`assets/charts/cognition-deepseek-scaling.svg`, `cognition-fidelity-vs-behavior.svg`), and machine-readable tables (`experiments/cognition/family-study/`), closing Wave I at the `14B` ceiling awaiting Wave II authorization.

## Research archive — COGNITION Model 4 (`DeepSeek-R1-0528-Qwen3-8B`, 2026-12-14, no new application release)

- Published and anonymously verified `ShamelesAbyss/DeepSeek-R1-0528-Qwen3-8B-QMF` (rev `4298dcf16323f7d40fe807113ab6362eb72497df`, MIT, executed on published `v0.12.1 | RESONANCE` with native `qwen3` + `yarn` RoPE scaling): `int3-general.qmf` (`3,328,710,471` B, `3.2512` bpp, PPL `8.9980 -> 9.6145`, Top-1 `83.52%`, composite `88.55%`) and `qmr-300-general.qmf` (`3,071,507,204` B, `3.0000` bpp, PPL `9.1025`, Top-1 `80.11%`, composite `89.48%`), reconciling the master collection to **14 repositories, 40 QMFs, `94,978,934,601` weight bytes**.
- Executed all 74 standard tasks + 12 supplemental `8K/4K` reasoning cases **100% GPU-resident (`--backend gpu`, `GpuFull`, `INT8` KV, `253/253` GPU ops)** (`4.84–5.48×` faster than `gpu-hybrid`), refusing `15.26 GiB` resident BF16 cleanly under the 6 GiB RAM floor (`skip-specialization` under canonical policy); despite tight `1.0116×–1.0685×` calibration perplexity, deep R1-0528 trajectories hit `8/12` reasoning token caps (`0/12` pass). Archived under `experiments/cognition/deepseek-r1-0528-qwen3-8b/` and [`docs/research/COGNITION_DEEPSEEK_R1_0528_QWEN3_8B.md`](docs/research/COGNITION_DEEPSEEK_R1_0528_QWEN3_8B.md).

## Research archive — COGNITION Model 3 (`DeepSeek-R1-Distill-Llama-8B`, 2026-12-14, no new application release)

- Published and anonymously verified `ShamelesAbyss/DeepSeek-R1-Distill-Llama-8B-QMF` (rev `17ffd95a8995d98120616668c505fe7caaac33ed`, MIT, executed on published `v0.12.1 | RESONANCE` with native `llama3` RoPE scaling): `int3-general.qmf` (`3,263,344,138` B, `3.2510` bpp, PPL `14.5628 -> 17.3555`, Top-1 `84.12%`) and `qmr-300-general.qmf` (`3,011,288,482` B, `2.9999` bpp, PPL `17.6285`, Top-1 `78.82%`), reconciling the master collection to **13 repositories, 38 QMFs, `88,578,716,926` weight bytes**.
- Executed all 74 standard tasks + 12 supplemental `8K/4K` reasoning cases **100% GPU-resident (`--backend gpu`, `GpuFull`, `INT8` KV, `225/225` GPU ops)** (`7.89–8.25×` faster than `gpu-hybrid`), refusing `14.96 GiB` resident BF16 cleanly under the 6 GiB RAM floor (`skip-specialization` under canonical policy); `int3-general` achieved `3/12` strict `<final>` reasoning passes while `qmr-300-general` closed `11/12` `</think>` with `4/12` `\boxed{...}` matches. Archived under `experiments/cognition/deepseek-r1-llama-8b/` and [`docs/research/COGNITION_DEEPSEEK_R1_LLAMA_8B.md`](docs/research/COGNITION_DEEPSEEK_R1_LLAMA_8B.md).

## v0.12.1 | RESONANCE (2026-12-13)

Native Llama 3 and YaRN rotary positional mathematics (`docs/releases/v0.12.1.md`):

- Implemented native **Llama 3** wavelength-band RoPE scaling (`llama3`) and **YaRN** NTK-by-parts RoPE scaling (`yarn`, with `mscale` attention magnitude scaling and explicit `attn_factor` provenance tracking vs Hugging Face `attention_factor`) across CPU inference, `GpuHybrid`, streaming BF16 reference & calibration, and `GpuFull` WGPU/Vulkan (`ROPE_AND_KV_APPEND_WGSL` + `ROPE_AND_KV_APPEND_INT8_WGSL` via precomputed `rope_inv_freq` storage buffer and `rope_attention_factor` uniform params).
- Updated `admission.rs` (`rope_scaling` + flat `rope_parameters`) with strict validation and fail-closed rejection for conflicting/malformed/unsupported (`dynamic`, `longrope`, unknown) configs, preserved Gemma 4 proportional RoPE, and advanced cache provenance to `RESONANCE-cache-v4-liquid-bos-hessian64-rope`.
- Verified `< 1e-13` `inv_freq` parity against `transformers v4.51.0` reference fixtures (`DeepSeek-R1-Distill-Llama-8B` and `DeepSeek-R1-0528-Qwen3-8B`), CPU/`GpuHybrid`/`GpuFull`/streaming parity, and `32/32` (`1.5B`/`7B` QMR-300) + `11/11` (`SmolLM2-135M`) bit-exact greedy regressions vs `v0.12.0`.

## Research archive — COGNITION Model 2 (`DeepSeek-R1-Distill-Qwen-7B`, 2026-12-13, no application release)

- Published and anonymously verified `ShamelesAbyss/DeepSeek-R1-Distill-Qwen-7B-QMF` (rev `7a5fdf562b2e3da9fdba9d7dfac2fe33d3036f4a`, MIT): `int3-general.qmf` (`3,095,137,383` B, `3.2514` bpp, PPL `14.0076 -> 15.3374`, Top-1 `82.39%`) and `qmr-300-general.qmf` (`2,855,844,437` B, `3.0000` bpp, PPL `18.9421`, Top-1 `75.00%`), reconciling the master collection to **12 repositories, 36 QMFs, `82,304,084,306` weight bytes**.
- Executed all 74 standard tasks + 12 supplemental `8K/4K` reasoning cases **100% GPU-resident (`--backend gpu`, `GpuFull`, `INT8` KV)** at `~23–32 tok/s` decode (`8.85–9.00×` faster than `gpu-hybrid`, `128/128` bit-exact parity on `qmr-300`), refusing `14.19 GiB` resident BF16 cleanly under the 6 GiB RAM floor (`skip-specialization` under canonical policy). Archived under `experiments/cognition/deepseek-r1-qwen-7b/` and [`docs/research/COGNITION_DEEPSEEK_R1_QWEN_7B.md`](docs/research/COGNITION_DEEPSEEK_R1_QWEN_7B.md).

## Research archive — COGNITION Model 1 (`DeepSeek-R1-Distill-Qwen-1.5B`, 2026-12-13, no application release)

- Published and anonymously verified `ShamelesAbyss/DeepSeek-R1-Distill-Qwen-1.5B-QMF` (rev `b58377263b87d47b194c09e1ebc7fd90c6caae8a`, MIT): `original-bf16.qmf` (`3,554,522,017` B), `int3-general.qmf` (`722,556,842` B), and `qmr-300-general.qmf` (`666,407,994` B), reconciling the master Hugging Face collection to **11 repositories, 34 QMFs, `76,353,102,486` weight bytes**.
- Completed all 74 standard tasks (`TITAN`, `CHIMERA`, `SCRIBE`, `CONVERGENCE`, `MICRO`) + supplemental `8K/4K` DeepSeek reasoning evaluation across all representations (`skip-specialization` under canonical Adaptive Specialization policy).
- Verified `GpuFull` (`--backend gpu`) matched `TITAN` score parity (`2/12`) on `qmr-300-general` at `56.36 tok/s` decode (`9.15×` speedup over `gpu-hybrid`) and completed `R01–R12` reasoning on `GpuFull`, preserving `experiments/cognition/deepseek-r1-qwen-1.5b/` and [`docs/research/COGNITION_DEEPSEEK_R1_QWEN_1_5B.md`](docs/research/COGNITION_DEEPSEEK_R1_QWEN_1_5B.md).

GENESIS closure (2026-12-12): SmolLM2-1.7B archive commit `0ead13d2575b0631a2a72315fdcf9b2d195e30a8` passed CI (`49033093249`); audited staging cleanup reclaimed `4,760,411,942` bytes across 3 redundant files (`cleanup-manifest.json`). PROJECT GENESIS SmolLM2 campaign sequence (`135M`, `360M`, `1.7B`) is formally closed; DeepSeek R1 Distill Qwen 7B is transferred to PROJECT CONVERGENCE Wave I. No application release.

Smol360 closure: both publications and archive CI verified; six redundant staging copies reclaimed2,014,786,068bytes. Original/canonical models and unique evidence retained; campaign paused. No application release.

## v0.12.0 | CONVERGENCE (2026-12-12)

Cross-architecture expansion, Block-Hessian quantization calibration, and the 24-task `convergence-suite-v1` benchmark (`docs/releases/v0.12.0.md`):

- Added native **Gemma 4** architecture support (`E2B`, `E4B`, `12B`, `26B-A4B MoE`, `31B`) across HF admission, SentencePiece `Replace` + `<0xXX>` byte-fallback tokenization, `<|thought>...<thought|>` trace parsing, Per-Layer Embeddings (PLE), KV sharing, `attention_k_eq_v`, proportional RoPE, fused 3D MoE experts, CPU/INT8-KV/`GpuHybrid` inference, and streaming BF16 calibration.
- Added Block-Hessian quadratic distortion (`hessian_quadratic_rel_error`), calibrated Hessian-weighted `MAP-B` sensitivity screening, condition-aware GPTQ shrinkage damping, and Gemma 4 PLE role protections (`docs/research/CONVERGENCE_MATHEMATICS.md`).
- Added frozen 24-task **`convergence-suite-v1`** across 8 categories (`spec_sha256: 9a8b5978be127edaff15c19bc8c1221912bc6481f05cac798bdf420e9af98bea`), wired into `qml benchmark`, `qml-campaign` (`74` total tasks across 5 suites), and Q-Synapse/Desktop campaign selectors while keeping canonical GENESIS adaptive specialization thresholds untouched.
- Established permanent Wave I (`COGNITION` / `DeepSeek-R1-Distill-Qwen-7B`), Wave II (`PRISMATIC` / Gemma 4), and Wave III (`NEXUS` / NVIDIA reconnaissance) governance (`docs/research/PROJECT_CONVERGENCE.md`) and refreshed repository/desktop branding to `v0.12.0 | CONVERGENCE`.

## Research archive — December 12, 2026 (no application release)

- Published and anonymously verified SmolLM2-1.7B BF16, INT3 General and QMR-300
  General with all primary/MICRO outputs, numerical/control checks and recovery sidecars.
- Applied the canonical adaptive specialization gate: no qualifier, no LaTeX artifact.
- Added the nine-row SmolLM2 family comparison, storage/behavior/PPL visualization,
  allocation diagnostics, case transitions and evidence-integrity regressions.
- Reconciled the master HF collection to10repositories/31QMFs/71,409,615,633bytes.
- Preserved a failed BF16 MICRO loader attempt with stable SHA/streamedCRC and
  bounded recovery; cause unresolved. No application/version/dependency change.


## Research archive — Smol360 (December12,2026)

Completed BF16,INT3General,QMR300General with native numerical/behavioral/memory
measurements, matched135M comparisons, all raw outputs, verified HFpublication and
collection reconciliation. Added byte-integrity regression coverage and comparative
SVG/data tables. These are degraded research models, not a new application release.
The repository-governed adaptive policy remains prospective; no extra profile or
model was acquired. See docs/research/GENESIS_SMOL360.md.

## Research archive — Smol135 limited closure (December 11, 2026)

Published the existing QMR-300 General negative result with source provenance,
frozen comparisons, raw evidence and observed memory/throughput. Added an offline
evidence-integrity guard, comparative storage chart and verified archive/cleanup
records. Broader GENESIS execution is suspended; no application release/version
change. See docs/research/GENESIS_SMOL135_LIMITED.md.

# Changelog

## v0.11.1 | Divergence (2026-12-11)

- Admit the tested SmolLM2 exporter metadata without enabling unsupported model features.
- Add DeepSeek R1 Distill Qwen chat formatting and exact emitted reasoning/final-answer token accounting, with raw evidence retained.
- Validate GENESIS reports and CSV digests on resume; reuse verified suites and run missing pairs without overwriting prior evidence.
- Release redundant BF16 host backing only after successful GPU admission, preserve embeddings and CPU fallback, and check allocation limits and budgets.
- Record sampled process working set and free system RAM separately from logical weight counters and physical VRAM.
- Repair the glyph dependency pair and lock CI/release resolution. Add model-free protocol, recovery, architecture, telemetry and allocation regressions.

See the [Divergence release notes](docs/releases/v0.11.1.md). Historical measurements retain their original versions and settings.

All five matched representations are complete; all four compressed variants are public. See [final handoff](docs/handoffs/PROJECT-GENESIS.md) for results, verification and limitations. Earlier entries below preserve intermediate checkpoints.

## PROJECT GENESIS — completed model campaign (2026-12-10)

Software remains v0.11.0. Established independent campaign storage, permanent
operations coordination and pinned first-model admission after bounded GPU smoke.
Reconciled the six-repository, 20-QMF archive. Published and anonymously verified
metadata-only provenance/recovery/checksum corrections, with all published QMF
digests and measurements retained. Added original pinned Mistral generation and
template sidecars. Fifteen historical benchmark JSONs received portable machine
path labels only; original/private and Git-history evidence remains. Native
compression/evaluation is active; no new-model quality or publication is claimed
at the initial checkpoint. Subsequent matched results: BF16 TITAN 8/12,
CHIMERA 7/12, SCRIBE 2/16 tasks / 44/63 checks; INT3 7/12, 7/12, 1/16 / 38/63;
general QMR-275 5/12, 4/12, 1/16 / 30/63. Separate compiled Rust factorial probes
pass 6/6, 6/6 and 2/6 bounded inputs; frozen native scores were not changed.
Added raw-byte and corpus-provenance integrity guards without application or
dependency changes. Policy tests: 6 passed; release-contract tests: 11 passed;
complete Windows/Linux CI passed the initial three new integrity tests. The
fourth corpus-provenance guard awaits its next CI run. LaTeX calibration uses
53 tokens versus 196 general tokens, so comparisons are descriptive, not causal.
See the [GENESIS handoff](docs/handoffs/PROJECT-GENESIS.md).

## v0.11.0 | PROJECT ASCENSION

Implemented the frozen SCRIBE runner, raw-output replay, local scientific editor, isolated Linux compilation and bounded proposed corrections. Campaigns support multiple suites, engine compatibility checks, calibration corpora and resume identity verification. Added offline publication review, CPU Hadamard parity tests and MoE routing checks. See [release notes](docs/releases/v0.11.0.md) for commands, evidence limits and known gaps.

## v0.10.1 — CONVERGENCE: Refinement (2026-12-09)

- **Release Identity (`qml-core`):** new `qml_core::release` module (version from the manifest, project name, release title). The desktop labels use it, which corrects the stale `PROJECT CHIMERA` label. Tests tie `RELEASE_NOTES.md` and `docs/releases/v<version>.md` to it.
- **Campaign Configuration (`qml-desktop`):**
  - responsive full-width form with an aligned label column, monospace paths and full-path tooltips
  - required and optional markers
  - per-field path validation; BEGIN is disabled with listed problems
  - auto-detection of `config.json`, `tokenizer.json` and the campaign name (operator edits preserved)
  - preferences saved in `campaign-preferences.json` (profile selection never saved)
  - tooltips for mathematical and resource options
  - **Storage needed (est.)** tile
  - expanded confirmation summary
- **Campaign Validation (`qml-campaign`):** `CONTEXT_LIMIT_RANGE` (256–131072). Out-of-range context limits are rejected before start instead of failing at the benchmark stage.
- **Tests (`qml-cli`):**
  - e2e campaign with GPTQ calibration and `chimera-suite-v1` benchmarks
  - e2e cancel then resume
  - the synthetic tokenizer gains ChatML markers
- **System Observatory (`qml-desktop`):**
  - bounded frame-timing statistics (median/p95/p99/max of UI build time and frame interval)
  - VRAM reported as unavailable
  - copyable diagnostics report without host name, user name or paths
- **GPTQ Research API (`qml-quant`):** `with_research_block_size`, `validate_research_hessian_block_size`, `hessian_storage_bytes` and `MAX_HESSIAN_BLOCK_SIZE`, plus a synthetic block-size experiment (`research/VELOCITY_GPTQ_BLOCK_EXPERIMENT.md`). The default stays at 64.
- **Q-Core CPU Kernels (`qml-quant`):** INT8, INT4 and INT3/INT2 matvec kernels hoist the group-metadata decode and the per-group input sums. Outputs are bit-identical, verified against the old kernels. Measured on a cloud CPU: decode is 1.3–3.0× faster. Timing harness: `crates/qml-runtime/tests/qcore_perf.rs` (ignored by default). Report: `research/VELOCITY_QCORE_CPU_PERF.md`.
- **Policy:** permanent attribution policy added to `AGENTS.md`.

## v0.10.0 — PROJECT CONVERGENCE (2026-12-09)

- **Research Campaign Orchestration (`qml-campaign`, new crate):**
  - 12 dependency-ordered stages with atomic `campaign.json` state, interruption marking and resume reuse; stale artifacts move to `recovery/superseded/`
  - campaign directory layout
  - traversal-safe source resolution and architecture admission; resource estimates are labelled as estimates
  - measured-only reports (`not measured` otherwise)
  - SHA-256-verified recovery bundle and local archival (`SHA256SUMS.txt`, `archival-manifest.json`)
- **Ladder Event Protocol (`qml-cli`):** `resonance-ladder --events` emits `QML-EVENT` lines for resources, stages, profile progress and results.
- **Desktop Advanced Research Campaigns (`qml-desktop`):**
  - Q-Forge mode toggle and campaign controller with estimate, confirm and live stage grid and telemetry
  - Cancel and Resume (Pause is not offered)
  - profile results with Register in Q-Hub and Open in Q-Synapse
  - history with Reopen, Resume, Rerun with changes, Export report and measured-only comparison
  - auto-detected engine path
  - Not rendered in the cloud (no GPU surface).
- **GPTQ Hadamard Hessian Correction (`qml-quant`):**
  - New `rotate_hessian_segment_hadamard`: `S·H·S` on tail columns and per-sub-block `Q·H·Qᵀ` for multi-block segments.
  - `build_gptq_block_plans` returns `Result` and refuses misaligned calibration and Hadamard layouts.
  - `load_sharded_dir` rejects tensors duplicated across shards.
- **MoE Expert Calibration Naming (`qml-runtime`):** expert `w2` accumulators use the text-model prefix.
- **Documentation:**
  - GUI-first `docs/LOCAL_VALIDATION_GUIDE.md`
  - QMF v1 size bound corrected to `64 GiB`
  - VQ initialization described as farthest-point
- **Release Verifier:** `scripts/verify-public-release.ps1` retries only HTTP 403/429, waiting until the advertised rate-limit reset (bounded at 70 minutes). It stays unauthenticated, and its integrity checks are unchanged.
- **Tests:** end-to-end campaign test through the real `qml` binary, Hadamard segment quadratic-form tests, and a duplicate-shard rejection test.

## v0.9.2 — CHIMERA: Integrity & Reliability (2026-12-08)

- **Located, Classified Container Integrity Failures (`qml-format`):** Added `QmfError::IntegrityFailure` (`IntegrityDiagnostic`: stage, owner, offset, length, expected/observed CRC-32, `persistent` vs `unstable` class), per-blob verified scratch-to-stage copy with bounded re-reads (`INTEGRITY_REREADS=2`, `MAX_COPY_ATTEMPTS=2`), overlap/out-of-bounds blob rejection, `PublicationIntegrityReport`, and `DiskBuildOptions::for_output` (scratch on the output volume). Fault-injection and 2/4/8 GiB boundary tests.
- **Forge Reporting (`qml-forge`):** `ForgeReport` records `integrity_copy_attempts`, `integrity_recovered_reads` and `integrity_verified_blobs`; `forge_path_to_file_atomic` places scratch beside the output.
- **Resonance-Ladder Resource Controls (`qml-cli`):** `--scratch-dir`, `--checkpoint-dir`, `--max-threads`, `--min-free-ram-gib`, `--max-temp-gib`/`--max-temp-bytes`, `--max-builder-memory-bytes`, `--max-tensor-bytes`, `--max-artifact-bytes`, `--progress`; bounded global worker pool; strict `--backend`/`--kv-cache` parsing; integrity guidance and recovered-read warnings.
- **Sharded Verified Calibration Cache (`qml-quant`):** `save_sharded_verified`, `load_sharded_verified`, `save_auto_verified`, `estimated_cache_bytes`; staged rename publication, never-overwrite, stale-identity/tamper/missing-shard/missing-manifest rejection.
- **Archival Audit:** Corrected `LFM2.5-350M-QMF` `qmr-300.qmf` SHA-256 in `experiments/chimera-archival-manifest.json` and `docs/CHIMERA_LEDGER.md`; added `crates/qml-format/tests/archival_manifests.rs` and `docs/archival/HF_INVENTORY_AUDIT_2026-12.md`.
- **Dependency Maintenance (`Cargo.lock`):** Updated yanked `serde`/`serde_core`/`serde_derive` `1.0.229` → `1.0.230` so `cargo deny check` passes without suppression.
- **Incident:** 24B `QMF CRC-32 checksum mismatch` documented in `docs/incidents/2026-12-24B-CRC32.md` as **awaiting local confirmation**; owner steps in `docs/LOCAL_VALIDATION_GUIDE.md`.

## v0.9.1 — CHIMERA Security Hotfix (2026-12-07)

- **Dependency Security Patch (`Cargo.lock`):** Updated `serde_json` from `1.0.154` to `1.0.157` to resolve **`RUSTSEC-2026-0649`** and **`RUSTSEC-2026-0650`** cleanly under `cargo deny check`.
- **Archived & Verified Liquid MoE Results Included on `main`:** Packages all `v0.9.0` PROJECT CHIMERA capabilities alongside the completed `ShamelesAbyss/LFM2.5-8B-A1B-QMF` publication (`INT3` `7/12` @ `6.47 tok/s`, `QMR-225` `7/12` `titan-suite-v1` / `5/12` `chimera-suite-v1` @ `5.21 tok/s`, `99.77%` GPU expert cache hit rate). No functional, compression math, or branding changes.

## v0.9.0 — PROJECT CHIMERA: Hybrid Intelligence (2026-12-06)

- **Native LiquidAI Hybrid Inference (`qml-runtime`, `qml-tokenizer`):**
  - Admitted `Lfm2ForCausalLM` and `Lfm3` hybrid architectures mixing gated short causal 1D convolution blocks (`in_proj -> B * x -> short_conv(k=3) -> C * y -> out_proj`) with grouped-query self-attention (`q_layernorm` / `k_layernorm`, layer-selective `no_rope_by_layer` / partial RoPE), validated against pinned NumPy BF16 forward oracles and CPU/WGPU-Hybrid parity (`LFM2.5-350M` `6/12` `BF16` at `36.65 tok/s`; `LFM3-1.7B` `9/12` `BF16` at `12.23 tok/s`).
  - Wired `<|startoftext|>` BOS priming, ChatML formatting, and `<think>...</think>` reasoning trace extraction across `qml benchmark`, `qml generate`, and `Q-Synapse`.
- **Native Sparse Mixture-of-Experts & Dynamic GPU Expert Cache (`qml-runtime`, `qml-hardware`):**
  - Implemented `Lfm2Moe` sparse routing over stacked 3D expert tensors (`w1`/`w2`/`w3`, normalized sigmoid top-k selection) and a bounded LRU GPU Expert Cache (~`5.11 GiB` VRAM cap on an `8 GiB` RTX 4070) with machine-readable `runtime.sparse_moe` telemetry.
  - Verified `LiquidAI/LFM2.5-8B-A1B` (`32` experts top-`4`, `16.001 bpp` BF16) at **`11/12 (91.7%)` with `0` repetition loops** (`1.686B / 8.468B` active parameters/token, `241,560` evaluated vs `1,690,920` skipped experts, `65.79%` GPU cache hit rate at `5,108.7 / 5,114.7 MiB`).
- **Architecture-Aware Compression, Observatory & Benchmark Suite (`qml-scope`, `qml-quant`, `qml-serve`, `qml-desktop`, `qml-cli`):**
  - Protected `ConvKernel`, `MoeRouter`, `GateWeight`, and experimental vision-tower/projector tensors inside `ResonanceMapB` sensitivity floors while enforcing the single-`INT3`-baseline rule (`AGENTS.md`).
  - Added the 12-case `chimera-suite-v1` benchmark suite, Q-Hub Liquid/MoE architecture compatibility badges, live sparse/hybrid telemetry cards in PRISM Command Center & Q-Synapse, and experimental pure-Rust `Lfm3Vl` vision/projector unit tests (`4/4` passing; live-weight parity & `LFM3-Audio/Omni-2B` runtime explicitly deferred).
- **Published Liquid QMF Bundles (`LFM Open License v1.0`) & Continuity Preservation:**
  - Archived and remote-LFS-verified [`ShamelesAbyss/LFM2.5-350M-QMF`](https://huggingface.co/ShamelesAbyss/LFM2.5-350M-QMF) (`int3_hadamard`, `qmr-300`, `qmr-275`) and [`ShamelesAbyss/LFM3-1.7B-QMF`](https://huggingface.co/ShamelesAbyss/LFM3-1.7B-QMF) (`int3_hadamard`, `qmr-275`, `qmr-250`; withholding sub-`2.50 bpp` loop failures), preserving upstream `LFM Open License v1.0` verbatim (`license_name: lfm1.0`).
  - Preserved [`docs/CHIMERA_HANDOFF.md`](docs/CHIMERA_HANDOFF.md), [`docs/PROJECT_CHIMERA_RESEARCH.md`](docs/PROJECT_CHIMERA_RESEARCH.md), [`docs/CHIMERA_LEDGER.md`](docs/CHIMERA_LEDGER.md), and pinned flagship `LFM2.5-24B-A2B` source weights locally for continuity.

## v0.8.0 — PROJECT TITAN: Adaptive Evolution (2026-12-06)

- **Host-Safe Checkpointed Compression (`qml-forge`, `qml-cli`, `qml-desktop`):**
  - Added [`ForgeResourcePolicy`](crates/qml-forge/src/lib.rs) (`--max-threads`, `--min-free-ram-gib`), `ForgeJobTelemetry`, `ForgeError::ResourcePressure`, cooperative `pause`/`cancel`, atomic Pass-1 checkpoint persistence & bit-identical resume (`--checkpoint-dir`, `resonance-pass1.ckpt.json`), and the desktop **Compression Job Manager** UI.
- **24B Cross-Architecture Support (`qml-runtime`, `qml-tokenizer`, `qml-serve`, `qml-format`):**
  - Admitted `MistralForCausalLM` (`head_dim`, `rope_theta=1e8`, `sliding_window: null`) and `Qwen3ForCausalLM` (`q_norm`/`k_norm`), plus Mistral `[INST]` / `[SYSTEM_PROMPT]` tokenization (`supports_mistral_inst()`, `supports_mistral_system_prompt()`).
  - Deduplicated monolithic `consolidated.safetensors` during indexed HF shard selection (`select_canonical_safetensors_shards`).
  - Raised `DEFAULT_QMF_V1_MAX_FILE_BYTES` to `64 GiB` and `ArtifactLimits::max_temporary_bytes` to `128 GiB`; added bounded single re-seek/re-read CRC-32 retry in `QmfFileReader::read_blob`.
- **WGSL Acceleration & Verified 14B/24B Empirical Results (`titan-suite-v1`, RTX 4070):**
  - Removed shared-memory staging and inner-loop `workgroupBarrier()` synchronization from `MATVEC_INT2_ASYM_WGSL` and `MATVEC_INT3_ASYM_WGSL` (`+7.4%` decode on 14B `INT3`, `+5.9%` on 14B `INT2`); exposed configurable `--context-limit`.
  - **14B `Qwen2.5-Coder-14B-Instruct`:** `QMR-175-v2` (`1.750 bpp`, `3.01 GiB`) scored **`9/12 (75.0%)` @ `14.49 tok/s`**, beating uniform ternary (`7/12 = 58.3%`); `QMR-190` (`1.900 bpp`, `3.27 GiB`) achieved **`9/12` @ `13.30 tok/s` with `0` loops**; documented negative `QMR-200-v2` role-floor attempts (`9/12`).
  - **24B `Mistral-Small-24B-Instruct-2501`:** `QMR-275` (`2.750 bpp`, `7.55 GiB`, `Split 34/40`) scored **`9/12 (75.0%)` with `0` loops at `0.73 tok/s`** (`1.86x` faster & `1.37 GiB` smaller than `INT3` `10/12` @ `0.39 tok/s`); `QMR-225` (`2.250 bpp`, `6.17 GiB`, `Full 40/40`) ran at **`6.80 tok/s`** (`3x` accuracy & `5x` fewer loops vs pre-policy `int2`).
- **QMR-First Policy, Research Docs & Visual Showcase:**
  - Established permanent QMR-first & single-`INT3`-baseline conservation rules in [`AGENTS.md`](AGENTS.md); verified duplicates and reclaimed `92.38 GiB` on `D:`.
  - Added [`docs/PROJECT_TITAN_RESEARCH.md`](docs/PROJECT_TITAN_RESEARCH.md), updated [`docs/TITAN_LEDGER.md`](docs/TITAN_LEDGER.md), captured 6 `2560×1440` screenshots in `assets/screenshots/titan/`, added `14B + 24B` charts to `Q-Synapse Comparison`, and bumped workspace/packaging identifiers to `0.8.0`.

## v0.7.0 — PROJECT NEXUS: The Independent Intelligence Ecosystem (2026-12-05)

- **Inference Performance Revolution (`qml-format`, `qml-hardware`, `qml-runtime`):**
  - Replaced bit-by-bit CRC-32 with safe-Rust slice-by-8 IEEE 802.3 CRC-32 (`~25×` faster container verification).
  - Reengineered all 10 WGSL compressed matvec kernels (`FP32`, `FP16`, `BF16`, `INT8_SYM`, `Q4_0`, `Q4_1`, `INT3_ASYM`, `INT2_ASYM`, `TERNARY_PACKED`, `VECTOR_QUANT`) to warp-cooperative coalesced `@workgroup_size(32, 8)` with division-free bit shifts, exact reciprocal ternary decode, shared-memory input caching, and `@workgroup_size(64)` Hadamard rotation (`< 1e-4` CPU/GPU parity).
  - Implemented chunked 16-token zero-`lm_head` GPU prefill, zero-`f64` decode sampling, `QCoreBackend::Auto` with explicit `fallback_reason`, persistent multi-turn `SessionKvCache` prefix reuse with O(1) GPU KV truncation, `top_p`/`top_k`/`repeat_penalty`/`stop` sequences, and cooperative cancellation during both prefill and decode.
  - Measured on NVIDIA RTX 4070 Laptop GPU (8 GB VRAM) running `Qwen2.5-Coder-14B-Instruct` (`qmr200.qmf`, `3.44 GiB`, `2.00 bpp`, `3,219.8 MiB` VRAM, `INT8` KV): **`16.41 s` load** (`30.8×` faster than `v0.6.5` Q-Synapse) and **`12.65–14.01 tok/s` decode** (`~480–522×` faster than `v0.6.5` Q-Synapse).
- **Concurrent QML Serve Daemon & OpenAI / Ollama APIs (`qml-serve`):**
  - Built concurrent loopback-only (`127.0.0.1:11435`) HTTP/1.1 daemon (up to 32 concurrent connections, bounded queue, instant non-blocking `/health` & `/status` measured at `24.13 ms` during live 14B GPU generation).
  - Implemented OpenAI (`/v1/models`, `/v1/chat/completions`, `/v1/completions`) and Ollama (`/api/version`, `/api/tags`, `/api/ps`, `/api/show`, `/api/chat`, `/api/generate`) endpoints with SSE/NDJSON streaming, management auth tokens (`X-QML-Token` / `Authorization: Bearer`), discovery files, idle auto-unload, `Expect: 100-continue`, Windows accepted-socket blocking reset, and graceful TCP FIN shutdown.
- **Shared Q-Hub Registry, CLI & Resumable Hugging Face Importer (`qml-serve`, `qml-cli`):**
  - Added shared persistent `ModelRegistry` (`registry.json`) and 10 ecosystem CLI commands (`serve`, `status`, `ps`, `stop`, `pull`, `import`, `list`, `show`, `rm`, `run`).
  - Added resumable HTTP `Range` downloads with SHA-256 verification, model card fetching, masked in-memory HF bearer token support, and Safetensors checkpoint compatibility inspection + Q-Forge handoff.
- **Q-Synapse Workspace, Desktop Q-Forge & PRISM NEXUS 3D Observatory (`qml-desktop`):**
  - Defaulted Q-Synapse to `Hardware GPU (Auto)` + `INT8 KV Cache`; added Q-Hub selector, live streaming `<think>` view, Experimental Agent Mode (explicit per-tool permissions, safe calculator, strictly path-confined read-only workspace tools, Q-Hub inventory, shell disabled), `Top-P`/`Repeat Penalty`, `Ctrl+Enter`/`Esc`, and Immersive vs Minimal Focus mode.
  - Upgraded Desktop Q-Forge to disk-backed sharded checkpoint transformation (`forge_path_to_file_atomic_with_options`) with non-destructive sidecar copying and automatic Q-Hub registration.
  - Added live-reactive NEXUS Computational Singularity, interactive 3D Q-Hub Crystalline Model Vault, Q-Synapse Harmonic Intelligence Chamber, adaptive GPU render throttling during active inference, persisted UI Font Scale (`0.85x–1.40x`), and dismissible First-Run Quick-Start Guide.
  - Recorded complete RTX 4070 E2E validation in `docs/PROJECT_NEXUS_VALIDATION.md` and `experiments/nexus-v0.7.0/rtx4070-e2e-validation.json`.

## v0.7.0 development history — PROJECT NEXUS / Q-Synapse (superseded by v0.7.0 release)

This entry records validated development increments, not a release or a claim that the v0.7.0 specification is complete. Added Q-Core-backed local QMF inference, an explicit loopback HTTP/SSE chat service with periodic keepalives and cancellation, and the native Q-Synapse Chat workspace with local conversation persistence and editing tools. The pinned Hugging Face QMR-200 bundle download/import was verified against the preserved local artifact. A real local QMR-200 CPU run completed model load, health check and streamed chat (`Hello!`); load took 505.930 s and the 14-token/3-token chat took 866.584 s over HTTP. Its exact raw SSE and machine-readable measurements remain under `experiments/qsynapse/2026-12-03-qmr200-cpu-http-e2e/`. A separate real QMR-200 detached-service lifecycle test passed after a 16.64 GiB free-RAM preflight: health succeeded after hidden-launcher exit and the child stopped cleanly on loopback shutdown in a 518.22 s whole test. Raw output and the machine-readable lifecycle record are in `experiments/qsynapse/2026-12-03-qmr200-standalone-lifecycle/`; graphical-window closure and detached-child Chat were not exercised.

Added bounded public Hugging Face model search, explicit SHA metadata expansion, and file inventory inspection pinned to a full commit SHA. Discovery is metadata-only; the UI enables only safe root-level QMF files with LFS SHA-256 provenance and reuses the existing explicit, verified import path. Offline regression tests and the opt-in public metadata-only search/pinned-inventory smoke test passed; no weights were downloaded. API contract, sources, boundaries and evidence are recorded in `docs/QSYNAPSE_HF_DISCOVERY.md`.

The Reasoning view now separates only complete literal `<think>...</think>` spans actually emitted in the assistant text. Ordinary or incomplete output remains ordinary; raw storage, copy and export are unchanged. Total Q-Core/service metrics are associated with their source conversation, and separate reasoning token/time metrics are not claimed. Synthetic marker/fallback and stale-metric tests passed; no real checkpoint has been verified to emit these markers. The earlier qml-runtime suite passed 24 tests; current offline focused tests pass (qml-serve library 16, qml-desktop 10). Formatting, the workspace build and strict direct Clippy for changed crates pass. Full workspace Clippy remains blocked by the existing unrelated `needless_range_loop` in `qml-quant/src/resonance.rs:1427`.

Bounded text attachments and user-controlled context selection are now available in Chat. Attachments accept only the explicit UTF-8 text/code allowlist, up to four files at 256 KiB each and 512 KiB combined, with a 768 KiB composed-message ceiling; malformed UTF-8, binary/control characters and PDFs/OCR are rejected. Users select 0–63 prior turns for the outbound request; persisted history remains unchanged. Prompt tokens are counted by the same normalized ChatML encoder as Q-Core generation and compared with the requested output reserve/context limit when known. New unit tests cover turn selection, previous assistant inclusion in previews, accounting, attachment assembly and rejection/resource limits.

The exact failing offline workspace build was reproduced and fixed by adding the missing attachment/context helpers. A stale `qml-cli` test initializer was also updated with the current measured generation fields; afterward `cargo fmt --all -- --check`, `cargo build --workspace --offline`, `cargo test --workspace --offline`, and strict direct Clippy for `qml-serve`, `qml-desktop`, and `qml-cli` all passed. The full-workspace Clippy gate still stops at the unrelated `clippy::needless_range_loop` in `qml-quant/src/resonance.rs:1427`. A fresh `cargo deny check` reports `webpki-roots 1.0.12`'s `CDLA-Permissive-2.0` as not explicitly allowed; no dependency or allowlist change was made. This remains a release-policy review item.

The opt-in public Hub metadata smoke test and detached QMR-200 lifecycle test passed 1/1 each; the earlier two-hour lifecycle attempt without a final result is preserved as inconclusive, not counted. Peak process RAM was not sampled, and CPU latency is very high. Real-model Reasoning validation, Agent, Comparison, measured real-artifact model switching, automated graphical-window-close validation, PRISM visual/accessibility work, dependency-policy resolution, and full cross-platform release validation remain outstanding. No v0.7.0 tag or public release has been created; see `docs/QSYNAPSE_IMPLEMENTATION_STATUS.md`.

The first model-switching safety increment adds an explicit desktop unload control and blocks another load while work, a desktop model/listener, or any standalone endpoint is active. Unload stops the owned in-process listener and clears model-specific context/tokenizer preview state and cached metrics. Stop applies only to a child created by this desktop; a pre-existing loopback service is disconnect-only, and a socket-level regression verifies no shutdown request is sent. The focused desktop suite passes 17 tests, including the two new lifecycle regressions. Full workspace tests/build and strict direct Clippy for changed crates pass. Sequential switching across real model artifacts, memory/VRAM high-water measurement, and graphical interaction remain unverified.

The detached-child QMR-200 test now also sends a real streamed Chat turn after the hidden launcher exits, then verifies graceful shutdown. With 14.03 GiB free RAM at preflight, the CPU child returned `Hello!` to `Reply with a short greeting.` (14 prompt tokens, 3 completion tokens, EOS; temperature 0.0; max 8 new tokens). Prefill/TTFT/decode/end-to-end were 816.007725/816.012838/111.847327/927.855052 seconds; client Chat took 927.883 seconds; the complete test passed in 1,474.42 seconds. The unedited output, native metrics and run limitations are retained in `experiments/qsynapse/2026-12-05-qmr200-standalone-chat/`. This validates hidden-launcher exit only; graphical-window-close testing and peak process RAM measurement remain open.

The same preserved `run.json` now anchors a regression test against the Reasoning view's literal-marker parser: its real QMR-200 `Hello!` response is accepted as ordinary output unchanged. This establishes the no-marker fallback for that captured response only; it does not establish any real reasoning-marker format or graphical UI behavior. Agent and Comparison remain informational, and the unreleased v0.7.0 feature and release gates remain open.

## v0.6.5 — PROJECT NEXUS foundation

This stable application checkpoint packages the implemented Q-Synapse foundation while PROJECT NEXUS continues as unreleased v0.7.0 development. It adds pinned Hugging Face QMF bundle import with streamed LFS SHA-256 verification and no-overwrite staging; bounded public metadata-only model discovery and immutable-revision file inventory; local QMF/config/tokenizer selection and Q-Core loading; explicit loopback HTTP/SSE with health, streamed Chat, cancellation and long-prefill heartbeats; and optional detached-service controls. The native workspace adds searchable local conversation management, prompt edit/resend and regeneration, bounded UTF-8 text attachments, user-selected prior-turn context with token-budget preview, and a conservative literal-marker Reasoning view that preserves raw messages. A sequential 2–8-QMF Comparison runner enforces shared model/config/tokenizer identity constraints and writes create-new reports with verified identities, outcomes and unedited responses; its evidence is synthetic/report-path validation only, not a real-artifact benchmark.

Real local QMR-200 tests validate load/serve/chat and detached-child Chat after hidden-launcher exit, with measured CPU timings and limitations preserved in the experiment records. They do not prove broad model quality, useful CPU throughput, process peak memory or operation after graphical-window closure. Agent execution remains unavailable/informational; Comparison still lacks genuine multi-artifact inference; real reasoning-marker emission, model-switch/resource behavior and the requested PRISM responsive/accessibility work remain unfinished. v0.7.0 remains untagged and unreleased until its complete specification and release gates pass.

The CI repair also tracks the previously ignored lifecycle evidence required by repository policy, uses OS-native TLS roots without weakening the license allowlist, updates the yanked `pin-project-lite` dependency, and fixes strict Clippy findings without suppressions. The exact release commit, cross-platform CI, dependency policy, native packages, integrity assets and independent public verification are recorded in `HANDOFF.md` and the tagged Actions workflow. No compression algorithm or historical experiment was altered.

## v0.6.4 — PROJECT SENTINEL

Strict Llama/Qwen2 HF architecture and active-feature admission replaces silently ignored controls. Validate activation, attention geometry, RoPE, active versus inactive sliding windows, finite constants and checked dimension spans; correct omitted family defaults and avoid unbacked layer-directory reservations. Optional q/k/v biases remain optional only when absent; present malformed, non-finite, CRC-corrupt or unreadable tensors now fail with named errors in memory, file-backed QMF and streaming BF16 loaders. A runtime semantics/effective-settings fingerprint prevents stale reference/calibration cache reuse without modifying old files or formats. Nineteen new synthetic tests preserve AEGIS output-projection regressions and existing backends. No model downloads, new dependencies, compression/graphics changes or new model-quality claims. Stop after the verified SENTINEL release.

## v0.6.3 — PROJECT CONTINUUM

Restore original artwork and structured scientific presentation; permanently enforce native GitHub Releases-only distribution and the exact memorial through owner rules and Rust CI checks. Harden release validation, complete offline packaging, source archive, source-bound integrity manifest, optional configured signing, scoped permissions, non-overwriting publication and independent public verification. No numerical algorithms, Prism renderer or historical measurements change. Architecture admission and independent real-model reference reassessment remain subsequent work.

## v0.6.2 — PROJECT ATLAS

Disk-backed QMF v1 construction shares encoders with the retained memory builder. Q-Forge streams verified artifacts with independent file, builder-memory, disk, tensor and manifest limits, configurable scratch, explicit overwrite, cancellation and repeated source/index protection. Synthetic parity/resource/cleanup tests instrument bounded builder storage. Quantizer/cluster workspace remains a memory bottleneck. No large-model scientific validation is claimed.


## v0.6.1 — PROJECT AEGIS

Safe no-clobber/authorized artifact publication; strict untied output projections; bounded, checksummed and provenance-verified caches; composite numerical fidelity terminology. Legacy caches are preserved and require regeneration. See RELEASE_NOTES.md and HANDOFF.md.



## `v0.6.0` — PROJECT EVENT HORIZON Wave III (2026-11-26)

- **Layer-by-Layer Streaming BF16 Calibration & Exact Reference Evaluator (`qml-runtime::streaming`, `qml-model::payload`):**
  - Added `stream_calibrate_and_reference` streaming single-file and multi-shard Safetensors checkpoints **one transformer layer at a time** (with `read_tensor_rows_f64` distinct-row embedding seek, zero-`f64` `read_tensor_bf16_bits`, and `<= 32,768`-row chunked `lm_head` GPU evaluation), enabling `14.19 GiB` 7B (and `14B–32B`) calibration & exact BF16 reference evaluation in **`444.5 MiB` peak VRAM** on an 8 GB consumer GPU.
  - Raised default `PayloadBudget` ceilings to `8 GiB/tensor` and `64 GiB/total`, and added compact binary disk caching for `ModelCalibrationProfile` (`QCAL1`) and `ReferenceSuiteCache` (`QREF1`) with automatic cache reuse in `qml resonance-ladder`.
- **GPU-Resident Per-Head INT8 KV-Cache (`qml-hardware::gpu_full`, `qml-runtime`, `qml-cli`):**
  - Added `GpuKvMode::Int8` (`ROPE_AND_KV_APPEND_INT8_WGSL` + `GQA_ATTN_INT8_WGSL`) packing 4× signed `i8` codes per `u32` word with per-head `f32` scales inside VRAM (`~3.88×` smaller KV VRAM than FP32 at `head_dim=128`), exposed via `--kv-cache int8` in `qml generate` and `qml resonance-ladder`.
- **10th Persistent GPU WGSL Kernel (`MATVEC_VQ_WGSL`) & Activation-Weighted 2-Stage RVQ (`qml-hardware`, `qml-quant::gptq`, `qml-forge`, `qml-runtime`):**
  - Implemented `GpuMatrixKind::VectorQuant` and `MATVEC_VQ_WGSL`, wired directly into `GpuHybrid` and single-submission `GpuFull` (`< 1e-4` CPU/GPU parity across all 10 compressed matrix formats).
  - Added `fit_vq_calibrated` (Hadamard-rotated activation-weighted 1/2-stage RVQ with joint alternating stage refinement) and `rvq-200` / `rvq-175` / `rvq-150` CLI ladder presets.
- **Stage D `Qwen2.5-7B-Instruct` (`7.62B`, `14.19 GiB` BF16) Live 8 GB GPU Breakthrough (`exp-006`):**
  - Stream-calibrated 4-shard `14.19 GiB` `Qwen2.5-7B-Instruct` in `196.8s` at **`444.5 MiB` peak VRAM**; all `197/197` compressed projections ran natively on `GpuFull` + GPU INT8 KV-cache (`0` CPU fallback).
  - `INT4_Q4_0_GPTQ` (`4.501 bpp`, `3,795.1 MiB` VRAM, `6.8 tok/s`): `PPLx = 0.98×`, `KL = 0.077`, `Top-1 = 90.9%`, `Ret = 95.4%`.
  - `INT3_HADAMARD_GPTQ` (`3.251 bpp`, `2,741.5 MiB` VRAM, `6.8 tok/s`): `PPLx = 1.07×`, `KL = 0.164`, `Top-1 = 86.3%`, `Ret = 89.7%`.
  - **`INT2_HADAMARD_GPTQ` (`2.251 bpp`, `1,898.7 MiB` VRAM — `7.11×` smaller than BF16, `9.7 tok/s`):** **`PPLx = 1.43×`, `KL = 0.854`, `Top-1 = 65.7%`, `Ret = 67.8%`** (`OK` — fluent explanations & Rust code generation in `1.85 GiB` VRAM!).
  - **`QMR-200_GPTQ` (`2.000` exact complete BPP, `1,670.4 MiB` VRAM — `8.00×` smaller than BF16, `9.1 tok/s`):** **`PPLx = 2.13×`, `KL = 1.633`, `Top-1 = 52.6%`, `Ret = 49.8%`** (`OK` — **exact `2.000 bpp` barrier broken!**).
  - Preserved honest sub-2-bit boundary (`QMR-175_GPTQ` `1.750 bpp` & `TERNARY_HADAMARD_GPTQ` `1.727 bpp` cliff at `PPLx 116–205×`) and `SmolLM2-360M` GPU `MATVEC_VQ_WGSL` negative control (`RVQ2_D8_G128` without Cholesky `H⁻¹` compensation: `KL = 9.865` vs `2.811` Cholesky `INT2`).

## `v0.5.1` — PROJECT EVENT HORIZON Wave II (Public Release Fix, 2026-11-26)
- **Strict WGSL Barrier Uniformity (`qml-hardware::gpu_full`):** Made every `workgroupBarrier()` in `HADAMARD_FWD_WGSL` strictly uniform across all 256 threads for clean cross-vendor WGSL/DX12/Vulkan/Metal execution.
- **Hardware-Only WGPU Compute Selection (`qml-hardware`):** `WgpuMatvecEngine::try_new()` now declines software CPU emulators (`wgpu::DeviceType::Cpu`, such as headless Windows WARP `Microsoft Basic Render Driver` or `llvmpipe`), allowing GPU-less systems and headless CI runners to fall back automatically to native multi-threaded Rayon CPU without software driver faults.

## `v0.5.0` — PROJECT EVENT HORIZON Wave II (2026-11-26)

- **Activation-Aware Blockwise Cholesky GPTQ + Hadamard Engine (`qml-quant::gptq`):**
  - Implemented streaming per-layer input activation covariance collection (`LayerCalibrationAccumulator`, `LayerCalibrationStats`, `ModelCalibrationProfile`, `64×64` block-diagonal `H_b = (2/N) X_bᵀ X_b`) and exact orthogonal Hadamard covariance rotation (`H_b' = Q_b H_b Q_bᵀ`).
  - Implemented Rayon-parallelized Blockwise Cholesky GPTQ with descending activation-salience ordering (`actorder`), Ledoit–Wolf-style adaptive sample shrinkage damping, activation-weighted least-squares affine/symmetric grid refitting (`fit_weighted_affine_group`, `fit_weighted_sym_scale`), and activation-weighted **PROJECT ECHO** (`fit_echo_calibrated`) across `INT4_SYM`, `INT3_ASYM`, `INT2_ASYM`, and `TERNARY_PACKED` with **zero extra storage bytes**.
- **Full GPU-Resident Single-Submission WGSL Transformer (`qml-hardware::gpu_full` + `qml-runtime::QCoreBackend::GpuFull`):**
  - Implemented 6 new WGSL compute shaders (`RMSNORM_WGSL`, `HADAMARD_FWD_WGSL` with bit-packed exact signs, `ROPE_AND_KV_APPEND_WGSL`, `GQA_ATTN_WGSL` with numerically stable online softmax, `SWIGLU_WGSL`, `VEC_ADD_WGSL`) chaining all 24–36 transformer layers + `lm_head` into **ONE single `CommandEncoder` submission per token** with zero intermediate CPU readbacks.
  - Raised `GPU_SCRATCH_MAX_ELEMS` to `262,144` (covering 152K Qwen2.5 & 256K Gemma vocabularies) and requested full `adapter.limits()` so multi-GB VRAM tensors upload cleanly.
  - Verified **`22.1×` real end-to-end speedup** (`1.84 -> 40.70 tok/s`, up to `63.3 tok/s` at 2-bit) over `GpuHybrid` on `SmolLM2-360M` (RTX 4070) with identical output and `< 1e-3` logit RMSE parity vs CPU.
- **Qwen2 Architecture, Sharded Multi-GB Streaming, INT8 KV-Cache & GGUF K-Quants (`qml-model`, `qml-forge`, `qml-runtime`, `qml-behavior`, `qml-cli`, `qml-desktop`):**
  - Added Qwen2/Qwen2.5 optional attention biases (`q_proj.bias`, `k_proj.bias`, `v_proj.bias`) across CPU, `GpuHybrid`, and `GpuFull`.
  - Added unified single + multi-shard `SafetensorsSource` (`model.safetensors.index.json`), zero-duplicate-RAM `forge_path_to_file_atomic`, raised default `PayloadBudget` to `4 GiB/tensor` & `32 GiB/total`, and added exact safe-Rust **GGUF K-quant** payload decoding (`Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`).
  - Added `KvCacheMode::Int8` (per-token symmetric INT8 + f16 scale KV-cache) and `ReferenceSuiteCache` (freeing 100% of BF16 reference VRAM before loading large compressed candidates).
  - Upgraded `qml resonance-ladder --calibrate`, `qml generate --backend gpu` (`GpuFull`), `qml morph` (sharded support), and `qml-desktop` Q-Core Inference Chamber to `QCoreBackend::GpuFull`.
- **Progressive Multi-Scale Real-Model Evidence (`exp-005`, Stage A `360M` → Stage B `1.5B` & `1.7B` → Stage C 2-Shard `3B`):**
  - `SmolLM2-360M`: GPTQ+Hadamard cut `INT3` KL by `−67.3%` (`1.910 -> 0.624`), `QMR-300` KL by `−61.8%` (`2.803 -> 1.072`), broke the `QMR-275` (`2.75 bpp`) cliff (`PPLx 3.52×`), and cut `INT2` PPLx by `196×` (`2,653.7× -> 13.53×`, `41,068×` vs plain 2-bit) at `63.3 tok/s`.
  - `SmolLM2-1.7B` (`3.42 GB` BF16): `INT3_HADAMARD_GPTQ` hit `83.0%` Top-1 in `663.9 MiB` VRAM, and **`QMR-250_GPTQ` (`2.500 bpp`, `510.5 MiB` VRAM, `22.6 tok/s`)** broke the `2.50 bpp` barrier (`PPLx = 2.79×`, `58.0%` Top-1).
  - `Qwen2.5-1.5B` (`3.09 GB` BF16, Qwen2 biases): `INT3_HADAMARD_GPTQ` achieved **`PPLx = 1.03×`** (`+3%` over BF16!) at `3.253 bpp` (`599.7 MiB` VRAM, `22.8 tok/s`), and **`INT2_HADAMARD_GPTQ` (`2.253 bpp`, `415.7 MiB` VRAM, `31.5 tok/s`)** broke the `2.25 bpp` 2-bit cliff (`PPLx = 4.12×`, `41.7%` Top-1).
  - **Stage C `Qwen2.5-3B` (2-shard `6.17 GB` BF16):** `INT4_Q4_0_GPTQ` hit **`PPLx = 1.01×`** (`91.4%` retention, `1.62 GiB` VRAM), `INT3_HADAMARD_GPTQ` hit **`PPLx = 1.07×`** (`KL = 0.237`, `1.17 GiB` VRAM), and **`INT2_HADAMARD_GPTQ` (`2.253 bpp`, `829.6 MiB` VRAM — `7.43×` smaller, `18.6 tok/s`)** achieved **`PPLx = 2.76×` (`OK`), `KL = 1.606`, `Top-1 = 55.4%`** with coherent English generation.

## `v0.4.0` — PROJECT RESONANCE & EVENT HORIZON Wave I (2026-11-26)

- **Sub-3-Bit Neural Representation Engine (`qml-quant::resonance`):**
  - Added deterministic blockwise Randomized Fast Walsh–Hadamard Transform (`fwht_in_place`, `apply_hadamard_forward`, `apply_hadamard_inverse`, `HadamardSpec`) with zero-overhead SplitMix64 sign vectors for incoherence processing.
  - Added closed-form least-squares alternating affine refit + Gaussian sigma-clipping (`fit_affine_uniform_group`) and Rayon row parallelism for `Int3AsymGroupMatrix` (8 codes / 3 bytes), `Int2AsymGroupMatrix` (4 codes / byte), and `TernaryPackedMatrix` (5 trits / byte base-3 packing, `1.60 bpp` raw, Lloyd–Max threshold).
  - Added `VectorQuantMatrix` (1/2-stage k-means++ Residual Vector Quantization with FP16 codebooks and zero-multiply LUT-accelerated `matvec`) and **PROJECT ECHO (`EchoCorrectedMatrix`)** pairing compact INT8 low-rank SVD adapters + optional sparse FP16 residuals with complete byte accounting.
  - Added the complete-artifact Sub-3-Bit Research Ladder (`ResonanceProfile`: `QMR-300` through `QMR-150`), `BehaviorImportanceMap`, variance-additive scale-invariant `allocate_resonance_map_b` allocator, fast probe-only matvec scoring, and `estimate_consumer_hardware_fit` (`1.7B–32B` VRAM planner).
- **Backward-Compatible QMF v1 Extension (`qml-format`):**
  - Extended `QmfRepresentation`, `QmfV1Builder`, `QmfOperator` (with `decode_row`), and out-of-core `QmfFileReader` to serialize, CRC-32 verify, and execute `Int3AsymGroup`, `Int2AsymGroup`, `TernaryPacked`, `VectorQuant`, and `EchoCorrected`.
- **9 Persistent GPU-Resident WGSL Compute Kernels (`qml-hardware` + `qml-runtime`):**
  - Added 3 direct-compressed sub-3-bit WGSL shaders (`MATVEC_INT3_ASYM_WGSL`, `MATVEC_INT2_ASYM_WGSL`, `MATVEC_TERNARY_WGSL`) with fast input Walsh–Hadamard pre-rotation inside `PersistentGpuMatrix::matvec`, verified to `< 1e-4` against CPU reference on NVIDIA RTX 4070 and exact 3-decimal full-model parity on `SmolLM2-135M`.
- **Q-Forge, Q-Behavior, Q-Genesis Extreme, CLI & Desktop (`qml-forge`, `qml-behavior`, `qml-genesis`, `qml-cli`, `qml-desktop`):**
  - Added sub-3-bit strategies (`Int3Hadamard`, `Int2Hadamard`, `TernaryHadamard`, `VectorQuant`, `Int2Echo`, `ResonanceMapB`, `BehaviorProtected`) to Q-Forge, `qml morph`, and Q-Forge Studio.
  - Added held-out 4-category **Capability Retention Suite** (`Reasoning`, `Coding`, `Knowledge`, `InstructionFollowing` + `catastrophic_failure` flag) and `derive_layer_importance_multipliers` to `qml-behavior`.
  - Added sub-3-bit genes (`Int3Hadamard`, `Int2Hadamard`, `TernaryHadamard`, `Int2Echo`) to `qml-genesis`, `qml resonance-ladder` to `qml-cli`, and the **Consumer VRAM Fit Matrix** to `qml-desktop` System Observatory.
- **Reproducible Real-Model Research (`exp-004`) & Evidence Audit:**
  - Archived full `SmolLM2-135M-Instruct` and `SmolLM2-360M-Instruct` sub-3-bit ladder measurements, matched-byte Hadamard controls (`−37.9%` / `−39.5%` Mean KL and `137.5×` / `209.4×` lower perplexity inflation with zero extra bytes), positive scaling confirmation (`135M -> 360M`), and the Layer-31 selective protection study (`experiments/exp-004-event-horizon-sub3bit.toml`).
  - Reconciled `README.md` `exp-003` metrics verbatim with `experiments/exp-003-smollm2-360m-gpu.toml` and fixed `.github/workflows/release.yml` so `workflow_dispatch` explicitly checks out `inputs.tag`.

## Earlier History (`v0.1.0-alpha.1` → `v0.3.0`)

- Initialized the Rust workspace with `qml-core`, `qml-format`, and `qml-cli`.
- Added safe dense-matrix primitives and unit tests.
- Added basic `qml help`, `qml version`, and `qml doctor` commands.
- Added Linux/Windows CI and project architecture, roadmap, build, contribution, handoff, and security documentation.
- Completed a first source-backed prior-art batch covering 17 topics, with detailed notes, an index, a comparative synthesis, and an updated novelty ledger.
- Added deterministic largest-pivot rank-one cross approximation, factorized matrix-vector multiplication, and reconstruction-error measurement as conventional CPU baselines.
- Added `qml demo-rank1` for a generated synthetic fixture and `qml inspect-qmf` for an experimental single-matrix QMF v0 container; both report limitations explicitly.
- Added QMF v0 deterministic serialization, bounded parsing, checksum validation, and tests for round trips, corruption, unsupported fields, non-finite values, and excessive declared shapes.
- Added `qml-model` with bounded, read-only Safetensors metadata inspection and text/JSON CLI reporting. The parser validates duplicate keys, dtype/shape size arithmetic, offsets, contiguous layouts, header/resource limits, and file length without reading payload bytes.
- Added property-based tests and generated F32/F4 differential fixtures checked by the exact-pinned Safetensors 0.8.0 dev dependency; no model weights or third-party datasets are included.
- Added a source-linked Safetensors research note and an architectural decision record for the header-only parser and its tradeoffs.
- **Milestone I — Q-Scope Foundation:**
  - Extended `qml-core` with full dense linear algebra (`transpose`, `matmul`, `matvec_transposed`, cosine similarity), deterministic SplitMix64 PRNG, exact one-sided Jacobi thin SVD, deterministic Halko–Martinsson–Tropp randomized SVD, spectral metrics (stable rank, Roy–Vetterli effective rank, energy ranks), and Grassmannian subspace affinity.
  - Extended `qml-model` with bounded & constant-memory streaming Safetensors tensor payload access (`SafetensorsFile`, `PayloadBudget`), exact safe-Rust dtype codecs (`F16`, `BF16`, `F8_E4M3`, `F8_E5M2`, `F32`, `F64`, ints, bool), sharded Safetensors index parser, Hugging Face `config.json` parser, and bounded read-only GGUF v2/v3 metadata inspector (`inspect_gguf`).
  - Added `qml-scope` (Q-Scope Neural Model Observatory) with two-pass streaming distributional statistics, sparsity & outlier detection, histogram/entropy estimation, quantization susceptibility proxy, 2D matrix SVD structure analysis, transformer role classification, and cross-layer subspace affinity analysis.
  - Added `qml scope` and `qml inspect-gguf` CLI commands and upgraded `qml doctor` with safe CPU SIMD feature detection.
- **Milestones II & III — Quantization Baselines, RMQ & MAP (`qml-quant`):**
  - Implemented reproducible conventional baselines (`FP16`, `BF16`, `INT8_SYM`, `INT8_ASYM`, `INT4_SYM_G32(Q4_0)`, `INT4_ASYM_G32(Q4_1)`, `INT4_SYM_G128`, `LowRankSvdMatrix`, `SparseResidual`) with exact complete byte accounting (`StorageBreakdown`) and direct compressed `LinearOperator::matvec`.
  - Implemented experimental RMQ Shared-Basis (`U_shared * C_l * V_sharedᵀ + R_l` via deterministic 2D-HOOI) and RMQ Shared-Core (`A_l * S * B_l + R_l`) engines with sparse outlier and INT4 residual options plus head-to-head baseline ablation (`compare_rmq_vs_baselines`), validated on both correlated clusters and uncorrelated full-rank Gaussian controls.
  - Implemented experimental MAP (Morphological Adaptive Precision) allocator combining local sensitivity, outlier crest factor, and bounded downstream spectral error-propagation amplification under a strict global byte budget.
- **Milestone IV — QMF v1 & Q-Forge (`qml-format` v1, `qml-forge`):**
  - Evolved `qml-format` with experimental QMF v1 (`QmfArchiveV1`, `QmfV1Builder`, `QmfOperator`) supporting multi-tensor directories, shared latent tables for RMQ cross-layer bases, FP32/FP16/BF16, groupwise INT8/INT4, truncated SVD, sparse COO FP16 residuals, deterministic JSON manifests, and per-blob + whole-file CRC-32 integrity checks (`research/qmf-experimental-v1.md`).
  - Added `qml-forge` transformation pipeline (`forge_safetensors_to_qmf`, `compare_safetensors_and_qmf`) preserving read-only source files and verifying direct compressed execution after full QMF v1 serialization round trips.
- **Milestone V — Q-Core Native Inference, Q-Genesis & Laboratory CLI (`qml-runtime`, `qml-genesis`, `qml-cli`):**
  - Added `qml-runtime` (Q-Core) native CPU decoder-only Transformer executing directly over QMF v1 compressed operators with RMSNorm, RoPE, Grouped-Query Attention + KV-cache, SwiGLU MLP, autoregressive token generation, and KL-divergence / perplexity evaluation.
  - Added `qml-genesis` (Q-Genesis) multi-objective evolutionary search discovering Pareto-optimal hybrid precision/SVD/RMQ genomes with persistent JSON experiment archives.
  - Integrated `baseline`, `rmq-ablate`, `morph`, `compare`, `infer-demo`, `genesis`, and QMF v0/v1 `inspect-qmf` into `qml-cli`.
- **Milestone VI — Algorithmic Refinements, Reproducible Benchmarks & Visual Identity:**
  - Added RPCA-inspired outlier-peeling refinement to `RmqSharedBasisCluster::fit`, cutting correlated-cluster reconstruction error by 49.2% at identical `0.867` effective bpp.
  - Added NSGA-II-style elite capping (`pop_size / 2` spaced across BPP) to `qml-genesis` so every generation breeds fresh crossover/mutated genomes.
  - Recorded measured release-mode Windows 11 / Intel i9-14900HX experimental data in `experiments/exp-001-rmq-map-qcore-baseline.toml`.
  - Created custom deep-obsidian/ultraviolet/cyan SVG visual identity (`assets/hero.svg`, `assets/architecture.svg`, `assets/benchmarks.svg`) and refreshed `README.md`, `ARCHITECTURE.md`, `ROADMAP.md`, `research/novelty-ledger.md`, and `HANDOFF.md`.
- **Project Singularity — Phase I (Audit Remediation & Core Hardening):**
  - Resolved Rust 1.99+ strict Clippy `clippy::chunks_exact_to_as_chunks` warnings in `qml-model` and `qml-format` using `as_chunks::<N>().0`.
  - Implemented pure safe Rust FIPS 180-4 SHA-256 (`qml_core::sha256`) verified against NIST vectors, and replaced placeholder hashes in `experiments/exp-001-rmq-map-qcore-baseline.toml` and `ForgeReport`/`CompareReport`.
  - Upgraded QMF v1 with configurable multi-GB `QmfBudget` (default 8 GiB), streaming header-only `inspect_qmf_v1_header`, `QmfLatentCache` (`Arc<QuantizedFactor>` runtime deduplication), first-class `RmqSharedCore` serialization/execution, and on-demand `decode_row`.
  - Refactored `qml-forge` to operate strictly tensor-by-tensor (single-tensor methods) and cluster-by-cluster (RMQ methods), bounding peak transformation memory, and added `--method rmq-core` to `qml-cli`.
  - Eliminated dense `f64` embedding table reconstruction in `qml-runtime` (`QCoreModel` now performs on-demand `embed_tokens.decode_row(token_id)` and supports `tie_word_embeddings` + `QmfLatentCache`).
  - Added matched-exact-byte-budget MAP vs uniform Q4_0 unit test in `qml-quant`.
- **Project Singularity — Phases II–IV (Real Pretrained Model Validation, WGPU Compute, Rayon Parallelism & Native Windows Desktop App `v0.1.0-alpha.1`):**
  - Added `qml-tokenizer`: pure safe Rust Hugging Face `tokenizer.json` Byte-Level BPE tokenizer with individual-digit pre-tokenization, special tokens, ChatML formatting, and streaming token decode.
  - Added `qml generate` CLI command and `TransformerConfig::from_hf_config_bytes` / `QCoreModel::generate_with_callback`.
  - Parallelized `qml-quant` compressed `matvec` kernels across CPU threads using `rayon`.
  - Validated the complete end-to-end pipeline on real `HuggingFaceTB/SmolLM2-135M-Instruct` (`experiments/exp-002-smollm2-135m.toml`): Q-Scope discovered strong adjacent-layer `k_proj` right-subspace Grassmannian affinity (`0.6455`), Q-Core generated coherent English text directly from compressed QMF v1 weights, quantization-only MAP at `4.521 bpp` beat uniform `Q4_0` (`4.511 bpp`) by 16.4% KL divergence, and the unrestricted SVD-8 MAP failure mode was honestly preserved as a negative control.
  - Added `qml-hardware`: cross-platform CPU/SIMD/RAM telemetry, WGPU GPU adapter discovery, resource presets, and a validated WGSL compute shader `f32` matvec prototype verified against CPU on NVIDIA RTX 4070 Laptop GPU.
  - Added `qml-desktop` (`v0.1.0-alpha.1`): native Windows desktop research workbench (`eframe`/`egui` + `egui_plot` + `rfd`) with Deep Obsidian / Ultraviolet / Electric Cyan visual identity, crash logging, persistent library state, and 10 real-engine views.
- **Project Prism (`v0.3.0` — Public Release & Distribution Overhaul):**
  - Published **Quantum Morph Laboratory `v0.3.0` | PROJECT PRISM** as a full, visible public GitHub Release (`draft: false`, `prerelease: false`, `make_latest: true`) with standardized standalone Windows x64 executable (`Quantum-Morph-Laboratory-v0.3.0-Windows-x64.exe`), Windows x64 Portable ZIP, Linux x64 tarball, and verified `SHA256SUMS.txt`.
  - Permanently upgraded `.github/workflows/release.yml` to enforce full validation (`fmt`, `clippy --workspace --all-targets -- -D warnings`, `test --workspace`), remove automatic hyphen-based prerelease hiding, verify SHA-256 checksums before publishing, and dynamically title releases from `RELEASE_NOTES.md`.
  - Added prominent top-of-README direct download badges/links (`/releases/latest` + direct asset URLs), comprehensive `RELEASE_NOTES.md`, and permanent release distribution rules in `AGENTS.md` and `HANDOFF.md`.
  - Migrated `qml-desktop` to native **WGPU (`wgpu 24`)** rendering via `eframe::egui_wgpu::CallbackTrait` with automatic 2.5D CPU fallback and **7 original WGSL shaders** (`BACKDROP_WGSL`, `CRYSTAL_WGSL`, `FILAMENT_WGSL`, `PARTICLE_WGSL`, `BLOOM_THRESHOLD_WGSL`, `BLOOM_BLUR_WGSL`, `COMPOSITE_WGSL`) driving an `Rgba16Float` HDR offscreen target, `Depth32Float` depth buffer, half-resolution separable 9-tap Gaussian selective bloom, and ACES filmic tone mapping.
  - Built pure-Rust `OrbitCamera` (orbit, pan, zoom, double-click reset, Perspective/Orthographic toggle, 3D ray-sphere picking, fullscreen 3D mode) and **7 interactive 3D workspaces**: Computational Singularity Command Center, Q-Scope 3D Neural Anatomy (6 visual modes on real measured tensors), Q-Entangle 3D Latent Constellation, Q-Forge Morphogenesis Chamber, Q-Genesis 3D Evolutionary Crucible (with recorded `parent_ids` lineage), Q-Behavior Dual Activation Observatory, and Hardware Observatory Computational Anatomy.
  - Added persisted **PROJECT PRISM Graphics Quality Presets** (`Minimal`, `Balanced`, `High`, `Ultra`, `Cinematic`), live measured FPS, 11 custom procedural vector subsystem icons, collapsible rail (`Ctrl+B`), global keyboard shortcuts (`1–9/0/-`, `F`, `P`, `R`, `Esc`), QMF proportional storage treemap + radial precision ring, Q-Core Zen Mode, procedural 64×64 window icon, `assets/qml-prism-logo.svg`, and 6 visually audited native GPU screenshots (`2560×1440` & `1920×1080` at `157–187 FPS` on RTX 4070) in `assets/screenshots/`.
- **Project Transcendence — Wave III (`v0.2.0-alpha.2` — Q-Behavior Mechanistic Observatory & Scalable Q-Genesis):**
  - Added 13th safe-Rust crate `qml-behavior` (`compare_model_behavior`, `run_intervention_study`, `LayerBehaviorMetrics`, Representational Similarity Analysis) and `QCoreModel::forward_token_with_trace` + reversible `LayerIntervention` (`ScaleResidual`, `AblateAttention`, `AblateMlp`) in `qml-runtime`.
  - Added `qml behavior` CLI command and the 11th real-engine desktop view (`Q-Behavior Observatory`) in `qml-desktop` with interactive `egui_plot` layer cosine/RSA/L2 drift curves and reversible causal intervention controls.
  - Upgraded `qml-genesis` with role- and depth-stratified tensor sampling (`select_stratified_tensor_names`), user preference profiles (`GenesisProfile`: `Balanced`, `Smallest`, `BestQuality`, `Fastest`), and direct Genome-to-QMF v1 export (`export_genome_to_qmf_v1`, `--export-qmf`).
  - Validated `qml behavior` live on `SmolLM2-360M-Instruct` (RTX 4070 Vulkan), discovering a sharp Layer 31 representational cliff under `Q4_0` (`Rel L2` tripling `0.2038 -> 0.6002`, `RSA` dropping `0.9813 -> 0.5697`) and verifying reversible Layer 0 MLP ablation (`KL = 17.23`, `100%` Top-1 flip).
- **Project Transcendence — Wave II (`v0.2.0-alpha.1` — PROJECT ACCELERATION: Persistent GPU-Resident Compressed Q-Core & SmolLM2-360M Validation):**
  - Added direct compressed WGSL compute shaders for `FP16`, `BF16`, and `Q4_1` (interleaved `(scale_f16, min_f16)` 1-instruction `unpack2x16float`) alongside `FP32`, `INT8_SYM`, and `Q4_0` in `qml-hardware`.
  - Implemented `PersistentGpuMatrix` and preallocated reusable scratch buffers (`GPU_SCRATCH_MAX_ELEMS = 131,072`) for zero per-token weight transfers, zero buffer allocations, and zero bind-group allocations.
  - Integrated `QCoreBackend::GpuHybrid` and `QCoreBackendStats` into `qml-runtime`, supporting persistent VRAM execution of all QMF v1 formats including `Arc<PersistentGpuMatrix>` deduplication for RMQ Shared-Basis/Core latents, with `--backend cpu|gpu` in `qml generate` and a GPU Hybrid toggle in `qml-desktop`.
  - Raised default `PayloadBudget` ceilings (`2 GiB` per tensor, `16 GiB` cumulative) and validated end-to-end on real `HuggingFaceTB/SmolLM2-360M-Instruct` (`723.7 MB`, `experiments/exp-003-smollm2-360m-gpu.toml`), achieving up to `20.97 tok/s` (`INT8_SYM` in `355.8 MiB` VRAM, `95.5%` Top-1) and `5.30×` GPU speedup over 32-thread CPU on `MAP 4.52 bpp` (`194.5 MiB` VRAM).
- **Project Transcendence — Wave I (`v0.1.0-alpha.2` — Audit Hardening, Out-of-Core Streaming & GGUF Payload Decoding):**
  - Added out-of-core file-backed `QmfFileReader<R: Read + Seek>` in `qml-format` (zero full-payload RAM buffering, lazy per-tensor seeking with `QmfLatentCache`, and 64 KiB streaming CRC-32 + SHA-256 verification) and wired it into `QCoreModel::from_qmf_reader`, `qml generate`, and `qml-desktop`.
  - Added `QmfArchiveV1::write_to_file_atomic` with canonicalized source-output alias protection (`QmfError::SourceOutputAlias`), sibling temporary file streaming, `sync_all()`, and atomic rename.
  - Refactored `MAP` (`MapLayerProfile`, `profile_layer_for_map`, `allocate_from_profiles`) into a genuinely two-pass streaming pipeline in `qml-quant` and `qml-forge` so decoded dense matrices are never retained together in memory.
  - Added true cooperative cancellation (`ForgeControl`, `ForgeError::Cancelled`) and live per-tensor progress callbacks to `qml-forge`, wired into `qml-desktop` Q-Forge Studio along with real `ResourcePreset` `PayloadBudget` enforcement and strictly opt-in model discovery.
  - Added bounded, read-only GGUF v2/v3 tensor payload decoding (`GgufFile`) in `qml-model` supporting `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, and `Q4_1` block layouts.
- **Project Singularity — Post-Audit Hardening & Wave II Enhancements (`v0.1.0-alpha.1`):**
  - Eliminated transitive `RUSTSEC-2026-0194` & `RUSTSEC-2026-0195` (`quick-xml 0.30.0` via `eframe`'s unused `accesskit` -> `atspi` -> `zbus_xml` chain) by using minimal `eframe` features (`default_fonts`, `glow`, `x11`, `wayland`), achieving green `cargo deny check` across advisories, bans, licenses, and sources with zero ignored vulnerabilities.
  - Added direct compressed GPU `INT8_SYM` (`extractBits` + `unpack2x16float`) and `Q4_0 (INT4_SYM)` (nibble unpack + `unpack2x16float`) WGSL compute shaders to `qml-hardware` (zero dense weight reconstruction in VRAM; `3.9×`–`7.1×` VRAM savings vs FP32), verified against CPU on NVIDIA RTX 4070 Laptop GPU.
  - Added stateful UTF-8 `StreamingDecoder` to `qml-tokenizer` and wired it into `qml generate` and `qml-desktop` Q-Core Inference Chamber to prevent replacement glyphs when multi-byte symbols (e.g., `Σ`) span BPE token boundaries.
  - Implemented `TransformStrategy::RmqAffinityGated` in `qml-forge`, `qml morph --method rmq-gated`, and `qml-desktop` Q-Forge Studio: gates RMQ Shared-Basis + sparse residual strictly to clusters exceeding a configurable Grassmannian subspace affinity threshold while routing low-affinity layers to `Q4_0` and embeddings/heads to `INT8_SYM`.
  - Upgraded `qml-desktop` QMF Explorer with an interactive per-representation payload breakdown bar chart, searchable Tensor Directory table, and Shared Latent table; upgraded System Observatory with multi-kernel (`FP32` / `INT8_SYM` / `Q4_0`) GPU self-testing; added native JSON report export to Q-Scope, Q-Forge, and Q-Genesis.
