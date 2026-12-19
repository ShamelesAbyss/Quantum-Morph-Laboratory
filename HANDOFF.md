## v0.13.0 | LUMINA — Conversational Renaissance, Q-UPDATE & Single-Pass MAP-B (2026-12-19)

- **Active Release Candidate (`v0.13.0 | LUMINA`):** Branch `lumina` builds cleanly with zero warnings across all 16 safe-Rust crates (`#![forbid(unsafe_code)]`, zero new third-party dependencies, `cargo deny` clean).
- **Delivered Capabilities:**
  1. **Q-Synapse Redesign (`crates/qml-desktop/src/qsynapse.rs`, `palette.rs`, `reasoning.rs`):** Three-region obsidian/amethyst layout (`#0D0B14`, `#14111E`, `#171320`, `#191422`, `#302440`, `#514065`), collapsible sidebar with branching (`parent_id`) & inline delete confirmation, truthful DeepSeek `<think>` / Gemma 4 `<|channel>thought` reasoning drawers, `Return to latest` streaming scroll, Enter/Shift+Enter composer, and Runtime Intelligence Inspector (CPU-resident PLE vs GPU decoder distinction). See [`docs/QSYNAPSE_GUIDE.md`](docs/QSYNAPSE_GUIDE.md).
  2. **Q-UPDATE Native Updater (`crates/qml-update`, `qml-updater`, `crates/qml-desktop/src/qupdate_ui.rs`):** Official GitHub Releases detection, HTTPS host/redirect allowlist, hardened pure-Rust ZIP/TAR.GZ extractors, explicit `SignaturePolicy` (no silent downgrade), `qml-managed-files.json`, `UpdateLock`, active-workload guard, TOCTOU SHA-256 re-verification, startup health handshake, automatic rollback, and verified real Windows OS process-handoff replacement + rollback E2E test (`docs/lumina/QUPDATE_E2E_QUALIFICATION.md`).
  3. **Single-Pass Shared Chunked MAP-B (`crates/qml-quant/src/resonance.rs`):** `10× -> 1×` chunk reads across all 9 linear quantizers evaluated in parallel via Rayon with exact `total_bytes` and `< 1e-12` matvec parity.
  4. **Audits:** [`docs/lumina/INCIDENT_AUDIT.md`](docs/lumina/INCIDENT_AUDIT.md) (documents `qml.exe` `0xc0000005` offsets `0x90784e`/`0x90785c` alongside 7 unrelated `MsMpEng.exe` crashes, `setup.tmp` crash, and two BSOD minidumps — root cause unresolved), [`docs/lumina/MATHEMATICAL_AND_ARCHITECTURE_AUDIT.md`](docs/lumina/MATHEMATICAL_AND_ARCHITECTURE_AUDIT.md), and [`docs/lumina/PHYSICAL_QUALIFICATION_REPORT.md`](docs/lumina/PHYSICAL_QUALIFICATION_REPORT.md).
- **Checkpoints:** See [`docs/lumina/CHECKPOINTS.md`](docs/lumina/CHECKPOINTS.md) (`C2 bb56e7b`, `C3 077caaf`, `C4 c8f21d7`, `C5 7feb72b`). Historical `v0.12.4` frozen executable and PRISMATIC research archives remain completely untouched.

## WAVE II | PRISMATIC Model 1 (`google/gemma-4-E2B-it`) — EMERGENCY CLOSURE (2026-12-15)

- **Trigger:** Host PC suffered an unexpected Windows BSOD while executing the remaining `qmr-300-general` extended reasoning cases (`R05, R06, R10, R11, R12`) under frozen `v0.12.4 | TITANFORGE`. Per **EMERGENCY PRISMATIC CLOSURE**, all further evaluations, compression, builds/releases, and destructive cleanups were halted immediately.
- **Frozen Platform (`v0.12.4 | TITANFORGE`):** `D:\QML-GENESIS\tools\v0.12.4\portable\qml.exe` (SHA-256 `6a8f3d0e16fb504b47560c6701ef131e63e17d956b28e06227bb39647a4c8c90`, commit `c11ff33f0558294c881795808e1c806f98564bae`).
- **Published Hugging Face Bundle:** [`ShamelesAbyss/Gemma-4-E2B-it-QMF`](https://huggingface.co/ShamelesAbyss/Gemma-4-E2B-it-QMF) at pinned commit **`e417e9f5274add12f0a5bc63ea800f1b084d577d`** (`apache-2.0`, `library_name: quantum-morph-laboratory`, `text_only` scope). Official collection reconciled to **16 repositories, 45 QMF artifacts, `111,750,822,001` weight bytes**:
  1. `int3-general.qmf` (`1,889,247,236` B, SHA-256 `adc54ec3a34f2923c28f2b54e23ecbefa32a8efed1f2c193e0b9e8018cec49fa`, `3.2521` bpp, `888.2 MiB` VRAM, **Recommended** — `TITAN 8/12`, `CHIMERA 9/12`, `SCRIBE 0/16`, `CONVERGENCE 3/24`, `MICRO 9/10`, Reasoning `12/12` done / `0/12` strict).
  2. `qmr-300-general.qmf` (`1,742,806,511` B, SHA-256 `345e53086e7fc52acd9c0c9eaa91d0e5d4acfd26a44f0edf7e57e5bf04771124`, `3.0000` bpp, `748.5 MiB` VRAM — `TITAN 1/12`, `CHIMERA 3/12`, `SCRIBE 0/16`, `CONVERGENCE 1/24`, `MICRO 3/10`, Reasoning **`7/12` completed pre-BSOD**, `R05, R06, R10, R11, R12` incomplete).
  3. `qmr-275-latex.qmf` (`1,597,569,409` B, SHA-256 `31319dfeacefba2e8ec2b9b6746b766c8cfdbd2531071f6efe2dc69420629ca8`, `2.7500` bpp, `612.3 MiB` VRAM — **negative research evidence**, `0/64` + `0/10 MICRO` repetition collapse).
- **Preserved Local Artifacts (NO Destructive Cleanup Performed):**
  - Source weights & configs: `D:\QML-GENESIS\source-models\prismatic\gemma-4-E2B-it\`
  - Canonical `v0.12.4` campaigns: `D:\QML-GENESIS\compressed-artifacts\prismatic\prismatic-gemma-4-e2b-it-titanforge-v0124\` & `prismatic-gemma-4-e2b-it-latex-v0124\`
  - Preserved KEYSTONE `v0.12.3` blocker & caches: `D:\QML-GENESIS\compressed-artifacts\prismatic\prismatic-gemma-4-e2b-it-general-1797300175\`
  - Partial reasoning evidence: `D:\QML-GENESIS\benchmark-evidence\prismatic\gemma-4-e2b-it\reasoning\` (`int3-general` `R01–R12`; `qmr-300-general` `R01–R04, R07–R09`)
  - MICRO evidence: `D:\QML-GENESIS\benchmark-evidence\prismatic\gemma-4-e2b-it\micro\`
  - Staging bundle & scripts: `D:\QML-GENESIS\publication-staging\prismatic-gemma-4-e2b-it-v0124\` & `D:\QML-GENESIS\scratch\prismatic\run_prismatic_reasoning.py`
  - Repo evidence: [`experiments/prismatic/gemma-4-e2b-it/`](experiments/prismatic/gemma-4-e2b-it/FINAL_RESULTS.json) & [`docs/research/PRISMATIC_GEMMA4_E2B.md`](docs/research/PRISMATIC_GEMMA4_E2B.md).
- **Resuming Later in Codex (if desired):** Execute `python -u D:\QML-GENESIS\scratch\prismatic\run_prismatic_reasoning.py` (automatically reuses all completed `int3-general` and `7/12` `qmr-300-general` cases and finishes `R05, R06, R10, R11, R12` under a `420s` per-case timeout), then rerun `harvest_and_stage_emergency.py` / sync repo. Do NOT start `E4B-it` or `12B-it` without explicit owner authorization.
- **LUMINA Pass-1 / Vulkan Notes:** Unify `profile_tensor_for_resonance_chunked` into one shared row-chunked scan (`~8–10×` speedup for large PLE tables) and investigate transient Vulkan `0xc0000005` process exits between sequential GPU subprocesses.

## v0.12.4 | TITANFORGE — KEYSTONE Blockers Remediated & Qualified (2026-12-15)

- **Active Release Remediation (`v0.12.4 | TITANFORGE`):** Resolved all engineering blockers encountered on frozen `v0.12.3 | KEYSTONE` during `google/gemma-4-E2B-it`:
  1. Bounded `256 MiB` row-chunked safetensors FP64 readers and chunked quantization/MAP-B compression for oversized `[262144, 8960]` PLE tables (`DEFAULT_MAX_TENSOR_BYTES` kept intact).
  2. Explicit `--scope text-only` / `--text-only` multimodal isolation recording `model_scope` in QMF manifests and skipping `VisionTower` initialization.
  3. Segmented `PersistentGpuMatrix` buffers across `max_storage_buffer_binding_size`, CPU-only `embed_tokens_per_layer` residency, and honest `full.has_lm_head()` residency reporting.
  4. Multi-EOS admission (`config.json` + `generation_config.json` `[1, 106, 50]`), `SamplingParams.stop_token_ids` enforcement across CPU/`GpuHybrid`/`GpuFull`/multimodal decode, and upstream Gemma 4 `<|think|>` + `<|channel>thought\n...<channel|>` support.
- **Pretrained Qualification & Regressions:** Passed `google/gemma-4-E2B-it` (`--scope text-only`) `int3_hadamard.qmf` (`1,889,247,236` B, `3.252 bpp`, `888.2 MiB` VRAM, `KL = 1.846`, `Top-1 = 60.8%`) and `qmr-300.qmf` (`1,742,806,511` B, `3.000 bpp`, `748.5 MiB` VRAM, `KL = 1.964`, `Top-1 = 56.2%`) while retaining `16.78–17.00 / 31.78 GiB` free host RAM; 100% greedy token parity across `Cpu`/`GpuHybrid`/`GpuFull Fp32`/`GpuFull Int8`, `31.20–36.25 tok/s` `GpuFull` decode (`277 GPU ops / 0 CPU ops`), clean `<turn|>` termination, and bit-exact regressions vs `v0.12.3` on `DeepSeek-R1-Distill-Qwen-1.5B` and `SmolLM2-135M-Instruct`.
- **Notes for `v0.13.0 | LUMINA` (Perplexity):** (a) `profile_tensor_for_resonance_chunked` currently performs 10 separate row-chunked disk reads/quantizations sequentially on `[262144, 8960]` (~38 min in `QMR-300` Pass 1); unifying Pass 1 into a single shared chunked scan under `rayon_pool` will accelerate `E4B`/`12B`/`31B` campaigns by ~8–10×. (b) Under greedy `INT3` `--think` on `17 * 24`, E2B entered an arithmetic repetition loop (`408` succeeded un-thinking); benchmark behavior across `int3` and `qmr-300` will be quantified in the full PRISMATIC Model 1 run.
- **Next Step:** Publish stable `v0.12.4`, freeze its verified Windows portable binary at `D:\QML-GENESIS\tools\v0.12.4\portable\qml.exe`, and execute the full PRISMATIC Model 1 (`google/gemma-4-E2B-it`) campaign without touching `E4B-it` or `12B-it`.

## Historical Record — WAVE II | PRISMATIC Model 1 KEYSTONE Blocker (2026-12-14)

- **Attempted Platform & Target:** Frozen `v0.12.3 | KEYSTONE` (`D:\QML-GENESIS\tools\v0.12.3\portable\qml.exe`, SHA-256 `e5a870e591be3ab783dd14537afa311712d570f3ed6d1e2445076e74aee8b8d4`) on [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it) (`4adf15748de9e1a0097b6274cee9c15836c41c37`, `apache-2.0`, `10,246,621,918` bytes, `2,011` tensors / `5,123,178,979` total params).
- **Completed Stages:** `source_inspection`, `architecture_admission` (`gemma4 — 35 layers, hidden 1536, vocab 262144`), bounded streaming BF16 `reference_evaluation` (`_ref_logits.qref`), and streaming GPTQ `calibration` (`_cal_profile.qcal`).
- **Hard Blocker (Campaign Stopped cleanly before benchmarks/HF upload):** Stage 5 (`compression`, `INT3_HADAMARD`) failed at tensor `1,579 / 2,011` on `model.language_model.embed_tokens_per_layer.weight` (`BF16`, `[262144, 8960]`, `4.375 GiB` on disk): `qml-forge` (`crates/qml-forge/src/lib.rs:1020`, also `qml-genesis/src/lib.rs:377`) decodes the entire tensor via `read_tensor_f64` (`18,790,481,920` bytes = `17.50 GiB`), exceeding `PayloadBudget::DEFAULT_MAX_TENSOR_BYTES` (`8,589,934,592` bytes / `8 GiB`) and exceeding safe host RAM headroom under the immutable `6.0 GiB` safety floor (`17.71 GiB` free preflight).
- **Action Items for `v0.13.0 | LUMINA`:** See [`docs/research/PRISMATIC_GEMMA4_E2B.md`](docs/research/PRISMATIC_GEMMA4_E2B.md) and [`experiments/prismatic/gemma-4-e2b-it/BLOCKER_REPORT.json`](experiments/prismatic/gemma-4-e2b-it/BLOCKER_REPORT.json) for (1) row-chunked streaming quantization for large PLE/vocab tables, (2) multimodal `audio_tower`/`vision_tower` scoping, and (3) Gemma 4 multi-EOS (`[1, 106, 50]`) + `<|think|>` / `<|channel>thought\n...<channel|>` chat template alignment.
- **Preservation State:** Zero application `crates/` files modified; zero HF publications (`15 repos / 42 QMFs / 106,521,198,845` bytes baseline untouched); local `E2B-it` source weights and verified `_ref_logits.qref` / `_cal_profile.qcal` caches preserved under `D:\QML-GENESIS\`; `E4B-it` and `12B-it` not started.

## v0.12.3 | KEYSTONE distribution checkpoint

- Stable tag `v0.12.3` points to `4eb250bb0bd9950123f039bb89b4d0b0e4b09d65`. Windows, Linux and dependency policy passed on the tagged source; both packaged CLIs generated on CPU with the exact pinned SmolLM2 INT3 pilot.
- Release run `49436180737` published all seven files and passed the public manifest/checksum contract, but its final compliance check compared a Windows CRLF checkout lock digest against Linux LF bytes. Independent public readback reproduced that exact projection, verified all seven downloads and the separate license and SBOM inventories, and confirmed Windows standalone/portable executable parity. The published tag and assets are unchanged. Future builds enforce canonical lock bytes on both targets.
- Based on public REFRACTION commit `de6b749b179df8cd71e11dcfda06459227d15132`; its public artifacts and checksums were independently verified.
- KEYSTONE is a distribution release, not a new research platform for frozen PRISMATIC runs. Retain REFRACTION executable identity and per-run provenance for those runs.
- Exact this-commit workspace CI and packaged CPU pilot results are recorded by GitHub Actions before publication. See [KEYSTONE release notes](docs/releases/v0.12.3.md) for commands and scope.

## PROJECT CONVERGENCE v0.12.2 | REFRACTION — WAVE I COMPLETE · READY FOR PRISMATIC (2026-12-14)

**Active Software Release Platform:** `v0.12.2 | REFRACTION` (adds native single-submission **Gemma 4 `GpuFull`** execution — `head_dim <= 512`, sliding-window masking, proportional RoPE, PLE, KV sharing, `k_eq_v`, `GEGLU_TANH`, 4-norm sandwich, `layer_scalar`, softcapping — on top of `v0.12.1 | RESONANCE`). Historical provenance remains preserved for Models 1–2 (`v0.12.0`) and Models 3–5 (`v0.12.1`).
**Authorized State:** Owner authorized continuous strictly-sequential execution of **WAVE I | COGNITION** across all 5 DeepSeek checkpoints (`1.5B` → `7B` → `8B Llama` → `8B Qwen3-0528` → `14B`) — now **COMPLETE**. `32B`/`70B`/full-scale DeepSeek remain out of scope; Wave II (`PRISMATIC` Gemma 4) and Wave III (`NEXUS` NVIDIA) await explicit post-REFRACTION execution/integration.

### Implemented Platform Additions (`v0.12.0` -> `v0.12.2`)
- **Native Gemma 4 `GpuFull` (`v0.12.2 | REFRACTION`, `docs/releases/v0.12.2.md`):** Single-submission WGPU/Vulkan execution (`head_dim <= 512`, `Fp32`/`Int8` KV) for dense, PLE, KV-shared, and `k_eq_v` Gemma 4 models (`E2B`, `E4B`, `12B`, `31B`), cleanly routing `26B-A4B` sparse MoE through `GpuHybrid`.
- **Native Llama 3 & YaRN RoPE Scaling (`v0.12.1 | RESONANCE`, `docs/releases/v0.12.1.md`):** Adds faithful wavelength-band `llama3` and NTK-by-parts `yarn` (`mscale` + explicit `attn_factor` provenance separation) across CPU, `GpuHybrid`, streaming BF16 reference/calibration, and `GpuFull` (`Fp32`/`Int8` KV), verified to `< 1e-13` `inv_freq` parity against `transformers v4.51.0` and bit-exact `SmolLM2-135M` + `DeepSeek-Qwen-1.5B`/`7B` greedy regressions.
- **Native Gemma 4 Architecture (`docs/GEMMA4_ARCHITECTURE.md`):** Admits `E2B`, `E4B`, `12B`, `26B-A4B MoE`, and `31B`; SentencePiece `Replace` + `<0xXX>` tokenizer; `<bos><|turn>...<turn|>` chat + `<|thought>...<thought|>` parsing; PLE, KV sharing, `attention_k_eq_v`, `use_double_wide_mlp`, `gelu_pytorch_tanh`, `final_logit_softcapping`, `layer_scalar`, fused 3D MoE routing; verified across CPU, `KvCacheMode::Int8`, `GpuHybrid`, and streaming BF16 parity (`< 1e-5` on synthetic HF-matching fixtures).
- **Mathematical Evolution (`docs/research/CONVERGENCE_MATHEMATICS.md`):** `hessian_quadratic_rel_error`, calibrated `MAP-B` screening (`hessian_rel_error`), condition-aware adaptive GPTQ shrinkage (`kappa_diag > 1e4`), and Gemma 4 PLE role protection floors.
- **Frozen `convergence-suite-v1` (`docs/benchmarks/CONVERGENCE_SUITE_V1.md`):** 24 tasks across 8 categories (`spec_sha256: 9a8b5978be127edaff15c19bc8c1221912bc6481f05cac798bdf420e9af98bea`), wired into `qml benchmark`, `qml-campaign` (`74` total tasks across 5 suites), and Desktop selectors; canonical GENESIS specialization thresholds preserved untouched.

### Completed Wave I | COGNITION (Sequential 1–5 COMPLETE · PAUSED at 14B Ceiling)
1. **Executed Models 1–2 as historical `v0.12.0` records and Models 3–5 exclusively on verified `v0.12.1 | RESONANCE`**, utilizing **`GpuFull` (`--backend gpu`, INT8 KV)** across all `7B–14B` main suites while enforcing the immutable `6.0 GiB` host free RAM safety floor.
2. **Final Authorized Model Status (`14B` ceiling — ALL 5 COMPLETE):**
   1. **`deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` (`ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562`, MIT) — COMPLETE & PUBLISHED (`v0.12.0`):** HF [`ShamelesAbyss/DeepSeek-R1-Distill-Qwen-1.5B-QMF`](https://huggingface.co/ShamelesAbyss/DeepSeek-R1-Distill-Qwen-1.5B-QMF) (`b58377263b87d47b194c09e1ebc7fd90c6caae8a`), **11 repos / 34 QMFs / `76,353,102,486` bytes**. Archived in [`experiments/cognition/deepseek-r1-qwen-1.5b/`](experiments/cognition/deepseek-r1-qwen-1.5b/) and [`docs/research/COGNITION_DEEPSEEK_R1_QWEN_1_5B.md`](docs/research/COGNITION_DEEPSEEK_R1_QWEN_1_5B.md).
   2. **`deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` (`916b56a44061fd5cd7d6a8fb632557ed4f724f60`, MIT) — COMPLETE & PUBLISHED (`v0.12.0`):** HF [`ShamelesAbyss/DeepSeek-R1-Distill-Qwen-7B-QMF`](https://huggingface.co/ShamelesAbyss/DeepSeek-R1-Distill-Qwen-7B-QMF) (`7a5fdf562b2e3da9fdba9d7dfac2fe33d3036f4a`), **12 repos / 36 QMFs / `82,304,084,306` bytes**. Archived in [`experiments/cognition/deepseek-r1-qwen-7b/`](experiments/cognition/deepseek-r1-qwen-7b/) and [`docs/research/COGNITION_DEEPSEEK_R1_QWEN_7B.md`](docs/research/COGNITION_DEEPSEEK_R1_QWEN_7B.md).
   3. **`deepseek-ai/DeepSeek-R1-Distill-Llama-8B` (`6a6f4aa4197940add57724a7707d069478df56b1`, MIT) — COMPLETE & PUBLISHED (`v0.12.1`):** HF [`ShamelesAbyss/DeepSeek-R1-Distill-Llama-8B-QMF`](https://huggingface.co/ShamelesAbyss/DeepSeek-R1-Distill-Llama-8B-QMF) (`17ffd95a8995d98120616668c505fe7caaac33ed`), **13 repos / 38 QMFs / `88,578,716,926` bytes**. Archived in [`experiments/cognition/deepseek-r1-llama-8b/`](experiments/cognition/deepseek-r1-llama-8b/) and [`docs/research/COGNITION_DEEPSEEK_R1_LLAMA_8B.md`](docs/research/COGNITION_DEEPSEEK_R1_LLAMA_8B.md).
   4. **`deepseek-ai/DeepSeek-R1-0528-Qwen3-8B` (`6e8885a6ff5c1dc5201574c8fd700323f23c25fa`, MIT) — COMPLETE & PUBLISHED (`v0.12.1`):** HF [`ShamelesAbyss/DeepSeek-R1-0528-Qwen3-8B-QMF`](https://huggingface.co/ShamelesAbyss/DeepSeek-R1-0528-Qwen3-8B-QMF) (`4298dcf16323f7d40fe807113ab6362eb72497df`), **14 repos / 40 QMFs / `94,978,934,601` bytes**. Archived in [`experiments/cognition/deepseek-r1-0528-qwen3-8b/`](experiments/cognition/deepseek-r1-0528-qwen3-8b/) and [`docs/research/COGNITION_DEEPSEEK_R1_0528_QWEN3_8B.md`](docs/research/COGNITION_DEEPSEEK_R1_0528_QWEN3_8B.md).
   5. **`deepseek-ai/DeepSeek-R1-Distill-Qwen-14B` (`1df8507178afcc1bef68cd8c393f61a886323761`, MIT) — COMPLETE & PUBLISHED (`v0.12.1`):** HF [`ShamelesAbyss/DeepSeek-R1-Distill-Qwen-14B-QMF`](https://huggingface.co/ShamelesAbyss/DeepSeek-R1-Distill-Qwen-14B-QMF) (`589603ee54a47e1c3261824e6b4fbe5e7213ee6a`), **15 repos / 42 QMFs / `106,521,198,845` bytes**. Archived in [`experiments/cognition/deepseek-r1-qwen-14b/`](experiments/cognition/deepseek-r1-qwen-14b/) and [`docs/research/COGNITION_DEEPSEEK_R1_QWEN_14B.md`](docs/research/COGNITION_DEEPSEEK_R1_QWEN_14B.md).
3. **Consolidated Study & Next Gate:** Published [`COGNITION_DEEPSEEK_FAMILY.md`](docs/research/COGNITION_DEEPSEEK_FAMILY.md), comparative SVG charts, and machine-readable tables under [`experiments/cognition/family-study/`](experiments/cognition/family-study/). Stopped strictly at the `14B` ceiling; awaiting explicit owner authorization for **Wave II | PRISMATIC** (Gemma 4).

---

## PROJECT GENESIS formally CLOSED — December 12, 2026

SmolLM2-1.7B archive commit `0ead13d2575b0631a2a72315fdcf9b2d195e30a8` passed full
Windows, Ubuntu, and dependency-policy GitHub CI (run `49033093249`). All 10 HF
repositories, 31 QMFs (`71,409,615,633` weight bytes), and HF revision
`c036c0f10f4623efc3d54da6c82704e21b795310` are anonymously verified. After CI passed,
audited staging-only cleanup removed the 3 redundant staging QMFs under
`publication-staging/wave2/smol1700-three-final/` (`4,760,411,942` bytes reclaimed;
D: free moved `537,926,205,440` → `542,686,621,696` bytes; C: free `171,391,090,688` →
`171,390,271,488` bytes; see `experiments/genesis-wave2/smol1700/cleanup-manifest.json`),
retaining source weights, canonical QMFs, calibration caches, checkpoints, and raw
evidence. The PROJECT GENESIS SmolLM2 campaign sequence (`135M`, `360M`, `1.7B`) is
now formally CLOSED; `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` is transferred to
PROJECT CONVERGENCE Wave I (not auto-launched under GENESIS). Transitioning to
PROJECT CONVERGENCE (`v0.12.0`).

## SmolLM2-1.7B: measurements and HF verification complete — December 12, 2026

Owner-authorized original BF16 / INT3 General / QMR-300 General only. Source
31b70e2e869a7173562077fd711b654946d38674, Apache-2.0. All 218 source/control
tensors are bit-exact. T/C/S: BF16 6/5/6, INT3 7/2/2, QMR300 6/4/2
(denominators12/12/16); MICRO7/4/3 of10, plus2unscored each. Nine primary
suites/120cases,36MICRO outputs and all3diagnostics are complete. Native numeric
PPL6.716336741/11.486864738/14.651492957; BF16 streaming/resident exact, KL0,
top1=1. Canonical adaptive checkpoint bound all9reports and3artifact hashes;
no independent threshold qualified, so specialized compression count is0.

HF ShamelesAbyss/SmolLM2-1.7B-Instruct-QMF revision
c036c0f10f4623efc3d54da6c82704e21b795310 passed all3full anonymous QMF SHA256/size
readbacks,327metadata readbacks and official collection membership. Collection
10repositories/31QMFs/71,409,615,633bytes; every prior artifact identity preserved.
Exact bytes/hashes, raw primary/MICRO outputs, sampled allocation/reconstruction,
memory/performance, configuration/provenance and reproduction are archived under
experiments/genesis-wave2/smol1700. Dedicated1.7B and three-checkpoint family
reports/charts preserve historical135M/360M measurements unchanged.

BF16 MICRO M11 attempt1 failed before generation with a loader CRC mismatch.
Complete SHA256 stayed unchanged, independent streamed CRC passed, and missing
M11 succeeded in attempt2; completed work was reused. Failed evidence is public;
cause remains unknown and the historical24B incident remains unresolved. Private
orchestration recovery corrected a previous-proof pathname and a post-evaluation
metadata-helper name; no scientific/native workload was unnecessarily repeated.

No application engine/algorithm/dependency/version change or new release.
Both memorial tails retain SHA256
532240ed8011deb2a90749058417954b54a65764cd2668049eb7bf40c681713b.
Remaining closure: validate/push GitHub evidence, verify Windows/Linux/dependency
CI, then audited redundant1700staging-only cleanup and final bookkeeping/report.
Preserve source/canonical QMFs/caches/checkpoints/unique evidence. No subsequent
model/profile is authorized. Earlier active/next-model statements below are
historical and do not restart completed work.

## SmolLM2-1.7B owner authorization — December 12, 2026

The owner accepted Smol360 closure and explicitly authorized SmolLM2-1.7B-Instruct
only: original BF16, INT3 General and QMR-300 General. Canonical adaptive policy
now applies: record every independent qualifier and create one QMR275 LaTeX
artifact only if its verified next-stage plan qualifies. No QMR275 General,
subsequent model, application modification/version/release is authorized.
Main synchronized at a21fe594378e5f4d94439450d0113a6bd2a282a5; clean tree and
Smol360 full publication/CI/cleanup handoff verified. No active heavy process.
Pinned source31b70e2e869a7173562077fd711b654946d38674, Apache-2.0,
3,422,777,952 Safetensors bytes, SHA256
f55217be716b6a997b97b9d8d7eb6fad02e00858f5010ec24f64603c3a98a0e8.
Claim recorded before acquisition; verified/read-only acquisition is running in
D:/QML-GENESIS/source-models/wave2/SmolLM2-1.7B-Instruct, isolated from global caches.
Initial drive accounting and owner directive preserved under audit/wave2/smol1700*.
Two bounded32-token synthetic GPU preflights passed with the frozen Smol baseline;
NVML responding,6GiB freeRAM floor. This does not resolve the historical24B incident.
Reuse native three-representation controller with sequential heavy stages,10workers,
2048context/INT8KV/1024greedy generated-token maximum and durable identity checks.
Acquisition/controller helper synthetic scope/arithmetic/path tests passed.
No1.7B results or public artifacts exist yet; later publication/analysis/CI/cleanup
must be completed before final pause. Preserve all prior evidence and memorials.

## Smol360 COMPLETE — dual publication verified, cleanup complete, STOP

All three authorized representations and every frozen evaluation are complete.
Scientific GitHub archive03a45512d9e5a9149317f403e677da5b5f4eb477 passed Windows,
Linux and dependency-policy CI48998084101. Seven evidence regressions, strict
locked focused Clippy, formatting,6policy tests,11release-contract tests, MICRO/
reasoning self-tests and adaptive controller/end-to-end tests passed locally.
Full locked workspace tests/build/Clippy passed remotely. No dependency or native
application implementation changed. Governance5e2759a also passed CI48955450246.

HF ShamelesAbyss/SmolLM2-360M-Instruct-QMF revision
d7a316b17697d152a668d0fdf0c9e5d88e0c5d4a contains all3QMFs,1,007,393,034weightbytes.
All3were independently streamed anonymously and matched SHA256/size;325metadata
files and official collection membership verified. Collection9repos/28QMFs/
66,649,203,691bytes,priorarchiveidentities unchanged. Exact scores,hashes,performance,
full raw evidence and comparison data are under experiments/genesis-wave2/smol360;
see docs/research/GENESIS_SMOL360.md. Both memorial tails remain byte-identical:
SHA256532240ed8011deb2a90749058417954b54a65764cd2668049eb7bf40c681713b.

After HF and GitHub verification, six redundant staging QMF copies were removed:
2,014,786,068bytes reclaimed. Original checkpoint, all3canonical QMFs, sidecars,
calibration caches, checkpoints, tools and unique/failed evidence are retained.
Broader bulk cleanup was blocked by automatic approval review; the safer staging
cleanup succeeded. Source/canonical files were never deleted. Freecapacity at
cleanup:C166437675008 bytes,D551569965056 bytes; exact initial and final utilization is in
cleanup-manifest.json. Changes in free capacity include unrelated activity; deleted
file sizes are the exact reclamation accounting. No previous workspace/global
cache/personaldata touched. Current source and canonical files still support
future audits without reacquisition, but no new work is authorized.

All controller/monitor/native processes have exited. There is no next-model queue
authorized to run. The adaptive protocol applies prospectively to a separately
authorized1.7Bcampaign; do not acquire it or start another profile/model/release.
Final cleanup-bookkeeping commit CI must be verified, then report and await owner.

## Smol360 scientific lifecycle complete; verified HF; GitHub/cleanup closure pending

All3authorized representations completed native numerical evaluation, all9primary
suites,3sampled diagnostics,36MICROgenerations and source/control verification.
BF16source290tensors are bit-exact; residentBF16 and streaming source match
PPL7.958892070557811,KL0,top1=1. Numerical secondary driver/library hashes are
recorded separately from the frozen primary executable. Primaryscores T/C/S:
BF16 4/4/2;INT3 2/2/2;QMR300 1/1/2 (12/12/16denominators). MICRO2/0/0 of10.
Sizes BF16=723,815,411;INT3=147,894,928;QMR300=135,682,695bytes. All3public
QMFs passed full anonymous SHA256/byte-count readback. HFrevisiond7a316b17697d152a668d0fdf0c9e5d88e0c5d4a;
325metadata files verified;collection9repos/28QMFs/66,649,203,691bytes.
All prior archive digests remain unchanged. See dedicatedreport and committed
experiments/genesis-wave2/smol360 for exact hashes,raw outputs,cachespecification,
measured process memory/throughput and recovery commands. No other model acquired.

Staging recovery corrected two private wrapper assumptions: publishedBF16 is not
a calibrated ladder row, and a single general-domain recipe tuple must not be
flattened byPowerShell. Failed staging and logs remain preserved. No compression,
primary benchmark, MICROgeneration or numerical evaluation was repeated; only
completed evidence was revalidated/exported. All native workloads have exited.
No application/dependency change or new release was made. Governancecommit5e2759a
passedWindows/Linux/dependencyCI48955450246;memorialtailSHA remains
532240ed8011deb2a90749058417954b54a65764cd2668049eb7bf40c681713b.

Next:commit/push scientific archive,verifyremoteCI,then audited360-only cleanup,
recordexactbytes/diskbeforeafter,final report andSTOP. Do not acquire1.7B/DeepSeek.

## Agent-agnostic adaptive governance integration — active360M scope unchanged

The owner added a permanent prospective specialization protocol and clarified
that it must be repository-governed for every agent. One canonical JSON policy
now supplies thresholds and ANY aggregation to the shared controller evaluator.
The controller stage binds actual artifact/report hashes, checks native case
outcomes and emits a durable qualification plus conditional next-stage plan.
Multiple qualifiers share one identical specialized artifact and retain distinct
analyses; unqualified models queue no specialization. Missing evidence fails
explicitly. Policy and template are prospective from the next separately
authorized1.7Bcampaign. No1.7Bacquisition or active360Mscope expansion occurred.

The evaluator's34synthetic regressions and controller path/case/summary/plan/
policy-binding checks pass without models or GPUs. End-to-end file-backed tests
also pass: all-below skip, one independent qualifier, exclusive checkpoint
preservation and changed-artifact rejection. The policy JSON is read directly
rather than copied into local agent rules; its byte hash/version bind every plan. Windows/Linux CI runs the
shared controller self-tests. Both permanent memorial files remain untouched.
The existing360Mcontroller continues independently; all three initial artifacts
are generated and numerical evaluation is complete. Primary behavioral suites
and secondary MICRO/publication remain ongoing. Preserve every completed stage.
Finish this governance checkpoint and verify CI, then complete the existing360M
HF+GitHub publication, verification and audited cleanup before pausing.

## SmolLM2-360M authorized three-representation campaign — ACTIVE

The owner accepted the135Mclosure and separately authorized ONLY SmolLM2-360M:
original BF16, INT3 General and QMR-300 General. QMR275/LaTeX, additional models
and application releases are not authorized. Existing five-representation evidence
and all Ashlan dependency/release work remain unchanged. Main synchronized at4b02579.

Pinned upstream revision:a10cc1512eabd3dde888204e902eca88bddb4951,Apache-2.0.
Verified original723,674,912bytes,SHA256
e6bffe7435d7ddc10fd3b9a9efd429dafbacb1cb17015fb5562664e7532bf86e;
361,821,120stored parameters,290tensors. Original/sidecars are read-only.
Two new bounded32token GPU preflights passed. Preflight Dfree553,457,319,936bytes;
system free RAM17297965056 bytes; NVML8188MiB total/2120MiB used,35C. No extra model acquired.

Existing controller is reused in a strictly narrowed private derivative: profiles
int3/qmr300 only, general corpus only; context2048,INT8KV,greedy,max1024tokens,
tenworkers/tenlogicalCPUs,6GiBfreeRAMfloor. Same immutable native executable as
135M:SHA256ab0af5f5491a5de302b9b4eb46c7b8304f73569ea8c55e49bf728ce7da966344.
Controller-recorded source0fc2b5c; deterministic rebuild equivalence is not claimed.
BF16forge and exact source comparison completed. Preliminary BF16 TITAN4/12,
zero loops; CHIMERA is active. Scores remain incomplete until all suites finish.
MICRO uses the unchanged frozen secondary exploratory protocol/max128tokens.
All three QMFs, includingBF16, are authorized for eventual HF publication.

A PowerShell async task completion leaked VoidTaskResult objects into the captured
log-path return. Explicit void-casts corrected only the private wrapper. The
completed BF16forge was recovered from its exit0,hash-verified exclusive report;
no recompression occurred. Preserve the failed wrapper log as engineering evidence.
An external Transformers/PyTorch reference runtime is not installed; none was
installed. Full raw-tensor precision verification and the existing independent
streaming native reference path are used; no external-runtime parity is claimed.

Independent hidden controller/monitors, source provenance, hashes, process records
and exact commands are preserved under the dedicated GENESIS scratch/audit paths.
Do not restart a running controller or blindly resume the old five-profile script.
Finish all3representations, publish/verify HF and GitHub, then perform audited
campaign-only cleanup and STOP. No next-model acquisition is authorized.

## Limited GENESIS closure — Smol135 QMR-300 published; STOP

The owner suspended the broader Wave II assignment. Latest main was fast-forwarded
through01b19b1, preserving Ashlan's537434a dependency repair and all release work.
No dependency, version, release workflow or application implementation was changed
for this closure. No new application release was created.

QMR-300 General was already complete and reused without recompression or benchmark
reruns:50,442,044bytes;2.999935531357215bpp;5.334053x smaller than269,060,552-byte
original source;SHA256477208e5528975885ba28149087e7e1171a6b61acd3ad1f6ee28a96709f05686.
TITAN0/12,CHIMERA0/12,SCRIBE0/16, held-out PPL39.513652/control17.341353.
This is a negative research deliverable, not a dependable assistant recommendation.
All five existing comparisons,80rawSCRIBE outputs,60MICRO outputs, calibration,
sampled diagnostics and source identity remain preserved. Original/control272tensor
exact precision verification was reused. The evidence regression checks all five
SCRIBE reports/raw bytes and the single published artifact identity/scores.

Public HF repository:ShamelesAbyss/SmolLM2-135M-Instruct-QMF.
Final revision:f18100298c36b708fac07c68d3f3eb35e742736a.
One full anonymous artifact readback and483full metadata readbacks passed; official
collection membership passed. Collection totals8repositories/25QMFs/65,641,810,657bytes;
all prior archive digests preserved. Recovery/config/tokenizer/licenses/checksums,
raw findings and native QML loading commands are published. Other weights remain
unpublished. See docs/research/GENESIS_SMOL135_LIMITED.md and the limited evidence
directory for exact results, observed memory/performance, publication and cleanup.

Three hash-verified redundant copies of publishedQMR300 were removed only after
remote verification, reclaiming151,326,132bytes. CanonicalQMR300, original model,
calibration/checkpoints, unpublishedINT3/QMR275variants and all unique/failed evidence
remain. Cfree171,363,287,040bytes;Dfree553,499,340,800bytes at cleanup. Filesystem
free-space deltas include independent writes; reclaimed bytes are exact file sizes.
Both memorials match01b19b1 byte-for-byte; tailSHA256
532240ed8011deb2a90749058417954b54a65764cd2668049eb7bf40c681713b.

Local frozen protocol self-tests passed; five evidence tests,6policy tests and
11release-contract tests passed. Formatting and locked focused strict Clippy passed.
Remote CI verification follows this research commit. No full locked workspace dependency rebuild
is needed for a documentation/evidence-test-only change; the dependency repair and
release already passed full locked CI. No dependency modifications were made here.

CONTINUATION IS SUSPENDED. No QML campaign/native job is active. The old continuation
and publication coordinator have exited and are not relaunched; their future-model
queues are not authorization. OnlySmol135source was acquired. Smol360,Smol1.7B and
DeepSeek7B remain unacquired. Existing D-only scratch/audit contains durable state,
originals, caches and resumable artifacts; consult the limited-directive handoff
before any future command. Explicit owner authorization is required to resume.
Application release management remains with Ashlan.

## v0.11.1 Divergence release checkpoint

Published December 11, 2026, as the latest stable native GitHub Release.
Source: `a94e907c5c3a265f49cf904c809ab7e56bd14da1`; annotated tag object:
`e233adfb8a0e2091dee6f824be3c55ed761dd4a1`. Rust CI 48833511721 and
release run 48835267194 both passed. The tagged release ran 320 workspace
tests on Linux and 318 on Windows with no failures; 11 Linux and 10 Windows
opt-in tests stayed ignored. Both passed locked strict Clippy, optimized
compilation, packaging and packaged CLI version checks. Dependency policy
passed. The anonymous verification job 150169869677 confirmed all six public
assets, complete SHA-256 coverage, the exact source, latest/stable flags,
Windows portable-to-standalone executable parity and Linux CLI execution.
Independent cloud downloads also matched all digests, native x64 headers and
both packaged memorials. The Linux binaries require glibc 2.43 (Ubuntu 26.04
runner); the Debian 13 cloud checkout has glibc 2.41 and cannot launch them.
The public Linux CLI launched on the GitHub runner. No graphical launch,
live-GPU model run or new GENESIS experiment was claimed.

See the [version-specific notes](docs/releases/v0.11.1.md) and the native
[GitHub Releases page](https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/releases).
GENESIS evidence, model artifacts and checkpoint processes were not touched.
Both permanent memorial sections retain their pre-release bytes.
Release work is paused pending further authorization.

## CI recovery checkpoint - December 11, 2026

Repair the font dependency pair exposed by Rust CI 48817678674: keep
non-yanked `owned_ttf_parser 0.25.3` and select `ab_glyph 0.2.33`, the
upstream version adapted to that parser. The Cargo-generated lock diff
changes only the glyph crate's version and checksum. CI uses the checked-in
lockfile for workspace tests, build, strict Clippy and dependency policy.

The BF16 runtime, hardware admission logic, GENESIS scripts and evidence
are unchanged. Both memorial files are byte-identical to the preceding
commit. This is a CI repair only, not a release or a new experiment.

## WAVE II BF16 resource admission checkpoint — December 11, 2026

Native BF16 matrices now release redundant CPU backing only after successful GPU
upload; embeddings retain row access, CPU/upload/budget fallbacks retain their
backing, and non-BF16 operators preserve existing retention. Checked pre-admission
and post-upload GPU budgets prevent overshoot and discard newly unused shared
latents on failure. Persistent GPU buffers are checked against device limits.
The optional QML_RUNTIME_MIN_FREE_RAM_BYTES floor reserves checked BF16 loader
headroom; default-disabled behavior preserves existing low-memory/CPU CI use.
Logical BF16 retained/released payload counters are explicitly not process or
physical GPU memory measurements. Required untied output projection stays required.

Validation: five pure runtime memory regressions and one hardware limit regression
passed;22SENTINEL architecture/optional-tensor regressions passed; strict all-target
runtime/hardware Clippy passed. The new live-GPU test is explicitly opt-in and has
not run while the primary campaign remains active. No7B memory-fit claim exists.
The bounded precision verifier independently compared all272Smol135 tensors:
134,515,008parameters, exact BF16 matrix bits and lossless FP32 vector expansion.

CI48816009001 exposed an upstream-yanked owned_ttf_parser0.25.1 transitive package.
Only that lock entry was updated to0.25.3, Apache-2.0, with no dependency graph or
graphical implementation change. Local cargo-deny passes advisories/bans/licenses/
sources with existing duplicate-version warnings. Repository policy6tests and
release contract11tests passed; both memorial tails match saved baseline SHA256
336b2791fbb66561e39deda4e571f3c50b1cc5feda8f599f25c52ba5cb4cbbde.
Full remote validation of this source checkpoint remains pending at commit time.

## WAVE II durable continuation — December 11, 2026

Smol135 canonical general campaign is complete: INT3 TITAN0/12, CHIMERA0/12,
SCRIBE1/16; QMR300 and QMR275 each0/12,0/12,0/16. These are native frozen-suite
results, not retained-intelligence estimates. Original remains1/12,2/12,0/16.
LaTeX QMR275 is integrity-verified at46,238,270bytes, SHA256
f756a11f8acbd1bb6516b7f6e0e8f5e3610bce612dc77d1a7493882a7b0c0a66;
its primary SCRIBE evaluation remains active at this checkpoint.

A private PowerShell dynamic-scope label collision inadvertently started a second
general campaign after the canonical one completed. Only the verified duplicate
process was stopped. All duplicate logs/results remain preserved and excluded
from primary findings; all three duplicate QMF hashes equal canonical artifacts.
The controller stage parameter now has a distinct name, and singleton profile
arrays are explicitly typed. Invalid pre-execution LaTeX configuration is also
preserved. No canonical experiment or source was deleted or overwritten.

The new frozen MICRO secondary protocol is explicitly post-hoc exploratory,
selected after observing the weak135M control. Ten objective cases and two
unscored coherence cases per representation do not replace the primary suites.
Its46checker/identity/preservation tests and two unscored-contract tests passed.
The reasoning runner now includes the required native generate subcommand;
19answer checks,5actual-token accounting checks and literal argv regression pass.
Windows/Linux CI runs both protocol self-tests without models or GPU inference.

A hidden sequential publication coordinator waits for the preserved135 controller,
requires validated staging and full anonymous publication verification before
acquiring360M, then applies the same gate before1.7B. Each stage/helper identity
is checked against recorded hashes. Its durable process/state records, private
commands and all acquisition/publication proofs are under the dedicated GENESIS
scratch/audit namespaces. No later model weights have been acquired yet.
DeepSeek acquisition remains gated on verified1.7B publication and a separately
validated immutable runtime capsule. No additional compression profile, application
release or cleanup has been performed. Memory-safety changes are uncommitted and
under focused validation; no7B memory-fit or live-GPU result is claimed.

## WAVE II verified recovery checkpoint

Native campaign resume now revalidates completed profile/suite report, CSV,
artifact, configuration, tokenizer, engine and generation-setting identities;
only missing/failed pairs execute. Altered or legacy-unverified completed data
fails explicitly and remains preserved. The original engine capsule is required
for strict compatible resume. New attempt logs use exclusive creation.
Validation:22campaign unit tests passed, including4new recovery tests/eight
mutation subcases;3CLI research-campaign integration tests passed; strict
all-target Clippy passed for campaign/CLI. No existing tests were weakened.
DeepSeek plain-text calibration/reference sequences now receive its declared
BOS151646 without duplication. Other families preserve existing preprocessing.
The new protocol-specific BOS regression passed. No DeepSeek weights or previous
campaign data were used/reprocessed. Runtime/tokenizer changes remain separate
from compression algorithms. Legacy Liquid detected-BOS priority was preserved;
its metadata/protocol consistency is a separate future investigation, not a
WAVE II finding or a reason to reopen old experiments.
Smol135 general artifacts are verified: INT3=55,232,732bytes;QMR300=50,442,044;
QMR275=46,238,373. Numerical PPL ratios1.68285/2.27858/3.58475 respectively.
INT3 primarybehavior0/12TITAN,0/12CHIMERA,1/16SCRIBE with repetition/cap failures;
QMR300 primarybehavior is active. Full experiment findings remain provisional
until allfive representations and the additional diagnostic review are complete.

WAVE II checkpoint: fde884e full Windows/Linux/dependency CI48698596839 passed. Bounded native sampled-diagnostics example added, three tests/strict Clippy/release build passed. Smol135 controller survived the usage interruption and is still in general-profile behavioral evaluation; do not start duplicates. Independent hidden continuation watcher waits for the original wrapper to finish, then uses verified stage recovery and approved diagnostics. No additional model weights acquired.

## WAVE II compatibility and measurement checkpoint

DeepSeek native conversation admission and official marker/BOS/EOS formatting,
declared NFC normalization and exact recognized Qwen2 Split boundaries are implemented.
ICU normalizer/properties2.4 are existing locked pure-Rust dependencies; direct
compiled-data-only dependencies add no new package/version. Legacy tokenizer paths
are preserved. DeepSeek distill is dense Qwen2, not MLA/MoE. No live DeepSeek
weights or model-parity result exists yet. Untied output projection stays required.
Native generate JSON now adds actual prompt/generated IDs, prefill/TTFT/decode
metrics, explicit end-to-end rate and finish reason; generation and rate formulas
are unchanged. The dedicated 12-task reasoning study counts actual reasoning IDs,
checks strict terminal final answers and preserves incomplete reasoning separately.
Validation: runtime44passed; service24passed/2existingopt-inignored;
tokenizer8passed/1existingopt-inignored; CLI telemetry2passed. Strict all-target
Clippy passed for all four changed crates. PowerShell19answer+5token-accounting
checks and suite/oracle checks passed. No existing test was weakened.
Smol135 primary native evaluation continues on its immutable recorded baseline
binary; original source/QMF comparisons are zero error. Read-only telemetry and
limited independent CPU compilation were present, so timing remains exploratory.

# Current assignment: GENESIS WAVE II DIVERGENCE — active

Owner authorization resumes GENESIS for sequential SmolLM2-135M/360M/1.7B and
DeepSeek-R1-Distill-Qwen-7B campaigns. The previous completed campaign and pause
records below are historical, not a cancellation of this new authorization.
See docs/research/PROJECT_GENESIS_WAVE2.md and the wave2 campaign registry.
Smol135 originals were downloaded, upstream-hash verified and made read-only.
Three new bounded synthetic GPU runs passed; original BF16 QMF is verified:
269,145,551 bytes, SHA3578a15246142c44d1047ee7a9b2cd3a5622dd242a856d467b21ea24f91171e6.
Harmless exporter metadata admission is corrected with two focused tests;
44 runtime unit tests passed, including AEGIS required output projection guards.
Initial tokenizer/service compatibility tests also passed; further exact DeepSeek
pretokenizer work and additive token-level telemetry remain in progress separately.
No new weights beyond Smol135 were acquired. No old campaign was restarted.
Local compliance checker must pass before every documentation/inventory commit.

## Preserved completed GENESIS campaign and CI history

Verified pre-push baseline: b80bb95, [CI run 48689485569](https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/actions/runs/48689485569), all successful: Windows/Linux formatting, policy, workspace tests, workspace builds, strict Clippy and dependency-policy. The permanent local-check requirement is documentation only; final commit receives the same remote gates.

Final reproduction/continuation instructions: [GENESIS reproduction](docs/research/GENESIS_REPRODUCTION.md). No jobs are running; telemetry has stopped.

Permanent workflow correction: AGENTS and operations rules now require the existing
repository compliance checker to pass locally before every research-documentation
or Hugging Face inventory commit/push. The README navigation fix is commit
`86820b1`; the actual model URL remains in the internal catalog. Policy enforcement,
research evidence, historical measurements and the permanent memorial are intact.

## Final archival verification and pause

Hugging Face final revision: 4bbaf6923f81fa54ffae6f21982c9e19a83db4b6. Anonymous public checks
verified all four remote LFS sizes/digests and HTTP 200 responses, plus full
SHA-256 readbacks of all 184 metadata/evidence files. Collection membership is
verified: 7 repositories /24 QMFs /65,591,368,613 bytes. Native recovery sidecars,
Apache-2.0 licensing, pinned source attribution, tokenizer, config and checksum
manifest are included. See experiments/genesis-archival-manifest.json and the
publication/anonymous-verification.json evidence. Research checkpoint:
0ce2c53458c334b1d27855289c57d4630c8dbbe6. Its README navigation failed the strict
policy gate; corrected to a local model catalog without weakening the policy.
Standalone policy tests now pass 6/6, release-contract tests 11/11, formatting
passes. Final commit CI is verified separately after push; do not mistake the
failed intermediate run48688437714 for a successful final validation.

Authorized cleanup removed only four byte-identical publication-staging QMF
copies after checking both remote and canonical identities: exactly
2267942817 bytes reclaimed. Canonical four compressed artifacts,
BF16 reference, original read-only source, both reusable calibration/reference
caches, checkpoints and unique evidence remain intact. GENESIS directory snapshot
total: 9280682322 logical bytes. C free:
181979480064 bytes; D free:
559891800064 bytes. See storage-conservation.json for
per-directory totals and measurement time; logical lengths differ from allocated
disk space, and OS drive changes may include unrelated activity.

All GENESIS operations are PAUSED. No new application release was created.
The previous checkout and all unrelated campaigns remain off-limits. The next
candidate, Qwen/Qwen3-4B-Instruct-2507, has metadata only and requires explicit
owner authorization and compatibility/resource preflight before acquisition.
Do not rerun old orchestration scripts: one includes compression. The exact
continuation workspace is D:\QML-GENESIS\repository; first commands are:

```powershell
Set-Location D:\QML-GENESIS\repository
git status --short
git log -1 --format=%H
Get-Content docs/handoffs/PROJECT-GENESIS.md
Get-Content experiments/genesis/campaign-registry.json
Get-Content D:\QML-GENESIS\audit\FINAL-GENESIS-HANDOFF.json
```

These are read-only continuation checks, not authorization to start another model.
The final private audit handoff records the final Git SHA and CI evidence after
push. Mathematical/engineering requests remain future work in the AXIOM ledger.

## GENESIS final campaign results — 2026-12-10

All five representations completed TITAN Suite v1, CHIMERA Suite v1 and SCRIBE
Suite v1: 200 native cases and 80 preserved SCRIBE raw outputs. QMR-300 was not
recompressed. Its interrupted TITAN log is preserved separately; only that
incomplete suite was rerun in full, followed by the outstanding two suites.

| Representation | Bytes | Complete bpp | TITAN /12 | CHIMERA /12 | SCRIBE tasks /16 | Literal checks /63 | Factorial inputs /6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 reference | 3087774447 | 16.001792 | 8 | 7 | 2 | 44 | 6 |
| INT3 general | 627748445 | 3.253185 | 7 | 7 | 1 | 38 | 6 |
| QMR300 general | 578893650 | 3.000004 | 7 | 6 | 2 | 38 | 2 |
| QMR275 general | 530650960 | 2.749996 | 5 | 4 | 1 | 30 | 2 |
| QMR275 LaTeX | 530649762 | 2.749989 | 5 | 3 | 2 | 42 | 6 |


Settings: stable QML 0.11.0, Windows 11, i9-14900HX, RTX 4070 Laptop/Vulkan,
GPU-hybrid (197 resident linear operators, zero linear CPU fallbacks), INT8 KV,
context 2048, greedy decoding, maximum 1024 tokens, ten logical CPU affinity.
Native heuristic and literal scores do not measure retained intelligence or
mathematical correctness. One run per representation; timing is exploratory.

INT3 is the quality reference. QMR-300 improves general QMR-275's TITAN/CHIMERA
scores from 5/4 to 7/6 for 48,242,690 additional bytes (9.1%); it is 7.8% smaller
than INT3. This is the best general-task QMR tradeoff in this pilot, not evidence
of a dependable programming assistant. Both general QMRs fail four of six compiled
factorial inputs despite a native checker pass. QMR-300 also emits a wrong
product-rule derivative and an extra backslash in exact editing, and loops once
in TITAN. LaTeX QMR is an experimental calibration study, not a trained specialist.
Its 53-token calibration versus 196 general tokens confounds causal domain claims.
No upstream Transformers parity, independent final holdout, broad coding score or
TeX compilation was established. Historical native measurements remain intact.

All four verified compressed artifacts are published in the native
[model repository](https://huggingface.co/ShamelesAbyss/Qwen2.5-Coder-1.5B-Instruct-QMF).
The official collection now contains seven model repositories, 24 QMF artifacts
and exactly 65,591,368,613 QMF bytes; all prior twenty digests are unchanged.
Exact sizes, hashes, numerical ratios, raw reports, checker counterexamples and
compiled probes are in experiments/genesis/coder15. No new application release
or application implementation change was required. Four evidence integration
guards passed full Windows/Linux CI on d1d6933 (run 48654795236).

Continuation is PAUSED. The next candidate is Qwen3-4B-Instruct-2507, metadata only,
subject to explicit owner authorization and compatibility/resource preflight.
Do not acquire it or start another campaign. Future mathematical and engineering
requests are recorded in docs/research/PROJECT_AXIOM_INVESTIGATIONS.md.

## Preserved earlier campaign checkpoints (historical)

# HANDOFF.md — Quantum Morph Laboratory

**Current Workspace Version:** `0.11.0` (PROJECT ASCENSION)
**Policy Authority:** [`AGENTS.md`](AGENTS.md) · [`docs/GITHUB_DISTRIBUTION_POLICY.md`](docs/GITHUB_DISTRIBUTION_POLICY.md) · [`docs/RELEASE_PROTOCOL.md`](docs/RELEASE_PROTOCOL.md)  
**Owner validation steps:** [`docs/LOCAL_VALIDATION_GUIDE.md`](docs/LOCAL_VALIDATION_GUIDE.md)

---

## PROJECT GENESIS — active owner-authorized model campaigns

The latest owner directive authorizes independent GENESIS model compression,
multi-suite scientific evaluation and verified Hugging Face publication on the
stable v0.11.0 distribution. See the [durable GENESIS handoff](docs/handoffs/PROJECT-GENESIS.md)
and [research ledger](docs/research/PROJECT_GENESIS_LEDGER.md). This supersedes
historical scope and stop language only for this assignment. The previous checkout
is strictly off-limits; the fresh clone and all new campaign storage are dedicated.
First-model source identity and bounded GPU smoke passed; the general campaign
has produced verified INT3 (627,748,445 bytes) and QMR-275 (530,650,960 bytes).
Matched BF16/INT3/general QMR results are respectively TITAN 8/12, 7/12, 5/12;
CHIMERA 7/12, 7/12, 4/12; SCRIBE 2/16, 1/16, 1/16 all-check tasks and 44/63,
38/63, 30/63 literal checks. All nine reports and 48 raw outputs are preserved.
Separate reviewed Rust factorial probes pass 6/6, 6/6 and 2/6 bounded inputs;
native scores remain unchanged. Exact source-edit checking exposes false
positives in the compressed outputs. The LaTeX QMR-275 campaign is active;
calibration used 53 tokens versus 196 general tokens. A justified, less aggressive
QMR-300 rung is planned next; no further model weights were acquired. No new HF
model publication or specialist capability is claimed yet. Scoped raw-byte Git
attributes and three offline integrity tests passed complete Windows/Linux CI
(`656e9ee`, run 48645634852); a fourth corpus-identity test awaits the next CI run.
Existing archival manifests now pin the verified metadata heads with complete
sidecar hashes/totals and retain previous commits; QMF entries are unchanged.
No application implementation or dependency was changed, and no local native
rebuild occurred. Only small standalone verification/code probes were compiled.
Six existing HF archives received verified metadata-only corrections; anonymous
readback confirms all 20 published weights unchanged. Fifteen CHIMERA JSONs have
portable path labels with all other bytes preserved. Standalone repository-policy
tests passed 6/6 and release-contract tests 11/11. Complete Windows/Linux CI passed
on `7790a5f` (run 48639468938). See the versioned handoff for
exact evidence, current native sequence and remaining work.
Operations roles, sequential acquisition, RAM/thread safeguards, immutable sources,
distribution policy and memorial protections remain mandatory. The 24B incident
remains unresolved. No application rebuild or new software release is planned.

## PROJECT ASCENSION: current implementation handoff

**Final release evidence:** [v0.11.0 | PROJECT ASCENSION](https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/releases/tag/v0.11.0) was published as the latest stable release at 2026-12-10 07:12:02 UTC. Source `787a3c85b8f33b99f8bfc3c8741bc19d0a2a90c9`; [Windows/Linux source CI](https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/actions/runs/48490558593), [packaging and anonymous public verification](https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/actions/runs/48491645708) and [preservation handoff CI](https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/actions/runs/48492361730) all succeeded. Six public assets, complete SHA-256 coverage, unsigned (signing not configured). No model released.

**NEXT AGENT: START HERE:** [Versioned ASCENSION stabilization handoff](docs/handoffs/v0.11.0-ASCENSION.md). It records every workstream, the tagged source, CI, compatibility gates, raw specialist snapshots, exact continuation commands and owner-side checks. Unfinished experiments are not authorized to restart automatically.

**Candidate validation:** Linux workspace tests: 295 passed, zero failed, 10 ignored by default. The opt-in TeX isolation test and paired CPU timing test were also run separately. Formatting, strict all-target Clippy, workspace build, cargo-deny, repository policy and release-contract unit tests passed locally. Compare both memorial tails with `ce8339f`. Cross-platform publication evidence belongs in a post-release entry only after independent verification.

Start with [v0.11.0 operator and release notes](docs/releases/v0.11.0.md). Based directly on both research commits through `ce8339f`; the frozen JSON and historical data were not replaced. Four obsolete remote branch tips were already reachable from main before deletion. Historical tags and published releases were retained.

| Area | How to verify | Limits |
|---|---|---|
| SCRIBE runner | `cargo test -p qml-cli scribe_benchmark`; run the campaign integration tests. Look for actual raw per-task UTF-8 files, the three input hashes, each checker result and rubric in the SCRIBE report. | 16 tasks, 63 checks. No target-model scores. No human semantic or compilation score in the benchmark. |
| Q-Synapse | Open SCRIBE with a local text model loaded; preview a selected-range edit, discard or apply in memory, then save to a new path. Run a standalone benchmark from Benchmarks or SCRIBE. | Linux software-rendered [editor](docs/screenshots/ascension-scribe-editor.png) and [benchmark](docs/screenshots/ascension-scribe-benchmarks.png) smoke captures only. No live 14B evaluation or Windows UI test. Single-file editing; no shell, auto-install, or source overwrite. |
| TeX isolation | On a supported Linux host run `cargo test -p qml-core isolated_tex_live_check -- --ignored --nocapture`. Valid article, genuine compiler error, disabled shell escape and host-file invisibility are tested. | No Windows compiler integration. No host fallback. Remote imports, external bibliography tools and full project builds are not supported. |
| Campaigns and recovery | `cargo test -p qml-cli --test research_campaign`; `qml campaign run CONFIG.json` or `qml campaign resume DIRECTORY`. CONFIG is the `config` object in a campaign record. Different suites have distinct result files and failures. | Resume re-verifies inputs and evaluated artifacts. Unhashed sources cannot prove identity. Retried suites may rerun; old run-specific evidence is preserved. |
| Quantization | `cargo test -p qml-quant hadamard_regression`; `RAYON_NUM_THREADS=2 cargo test --release -p qml-quant paired_hadamard_cpu_timings -- --ignored --nocapture`. | Cloud CPU microbenchmark, not model inference or owner hardware: 128x1024 rotation median 411.827 → 271.058 microseconds; disabled control 62.212 → 62.571. No GPU or quality inference. |
| Calibration and MoE | Local original domain fixtures or a small operator-provided text corpus; SHA-256 provenance, exact prompt overlap guard. Routing normalization and finite inputs tested. | Not a domain-trained model; not a universal deduplication filter. No live-weight parity claim. Tied-weight allocation and adaptive GPTQ defaults unchanged. |
| Model publishing | `qml prepare-publication MODEL.qmf` verifies whole-file CRC and emits only a review manifest with exact SHA-256 and size. | Does not authorize rights, supply a model card, change a Hub collection or upload anything. No credential required. |

**Stop conditions:** The Liquid 24B incident remains unresolved. Do not retry untrusted staging files, relax a checksum or change the owner's resource settings based on cloud results. Preserve original attempts and use the incident checklist. No dataset row was brought into training. Manus's two commits were research only. No 14B/1.5B Qwen specialization, novel scientific relationship, GPU acceleration or rendered frame-rate result was established.

**Not delivered in this milestone:** live-weight audio/omni/vision validation, new GPU kernels, tied-head and adaptive bit-allocation experiments, new Q-Genesis search integration, native Windows compilation, full workspace/document version management and authenticated Hub workflows. These are not implicit follow-on jobs. Model evaluation or publication requires suitable local evidence and separate publication approval. The [community reply draft](docs/SCRIBE_COMMUNITY_DRAFT.md) was not posted.

## Historical baseline: PROJECT CHIMERA and PROJECT SCRIBE (2026-12-10)

The active scope is limited to the owner-authorized LFM2.5-24B-A2B compression campaign and Qwen LaTeX-specialist investigation. Do not begin the older proposed follow-on campaigns below.

**CHIMERA:** All 18 preserved Liquid checkpoint files, including all 10 weight shards, were matched against upstream revision `3dc4cd09c9a2a99e1e819693e79d3aba5e9bb4f2`. Two monitored INT3-Hadamard attempts ended before producing a QMF, completed calibration/reference cache, checkpoint, or final run result. The first left an untrusted 26,690,924-byte staging file; both attempt directories and all partial evidence remain preserved. Neither log records a CRC/SHA failure, QML error, or resource guard trigger. Available RAM stayed above 15 GiB in both runs, so there is no measured basis to change the 10-thread and 6-GiB safeguards. Windows did not reboot. The simultaneous creation of local Manus processes just before the second device-process restart supports a Manus Desktop/runtime relaunch, but does not identify whether it was user-initiated or application-triggered. NVIDIA NVML still fails initialization; GPU-specific temperature telemetry remains unavailable. No QML process was present at the 06:07 UTC status check. No CHIMERA compression or GPU-intensive work is running.

**SCRIBE:** Metadata confirms the existing Qwen2.5-Coder-14B QMF repository and its public compression variants, but no 14B source weights or QMF artifact are present in the bounded local inventory. Two exact CC BY 4.0 dataset filters returned HTTP 503 (`dataset index is loading`); no row bodies were saved. The pinned 14B base is Apache-2.0. The pinned Qwen2.5-Coder-1.5B-Instruct is only a compact fallback candidate; its weights are not present. No dataset subset, training run, specialization, model-quality evaluation, or model publication exists. [`docs/PROJECT_SCRIBE.md`](docs/PROJECT_SCRIBE.md) records verified metadata and blockers; [`experiments/scribe-suite-v1.json`](experiments/scribe-suite-v1.json) freezes 16 synthetic LaTeX prompts with deterministic structural checks. The suite is a specification only; it is not integrated into QML or executed.

No cleanup, public model publication, GitHub software release, or Hugging Face collection change was performed. Continue only short metadata/documentation steps until the execution chain is stable and GPU-specific telemetry is resolved. Preserve the Liquid source, both interrupted runs, the untrusted stage, the rejected-provenance cache, and the original dirty local checkout.

---

## 000. PROJECT VELOCITY — Status (`v0.10.1 | CONVERGENCE: Refinement`)

This work ran in a cloud sandbox (Linux, 2 cores), with GitHub Actions on Windows and Linux. No GPU, RTX 4070, local-drive or rendered-GUI measurement was performed. The desktop cannot render in the sandbox (no Vulkan/EGL surface), so no screenshots exist and none are claimed.

| § | Objective | Status | Evidence / blocker |
|---|---|---|---|
| 2 | Permanent attribution policy in `AGENTS.md` | Implemented | `AGENTS.md` "Permanent attribution policy" |
| 3 | Memorial byte-for-byte; protections enforced | Verified | `repository_policy` and release contract; `cmp` of README/RELEASE_NOTES memorial tails |
| 4 | Narrow campaign inputs; responsive, aligned, validated form | Implemented, compiled, tested helpers; **not visually verified** | `campaigns.rs` `form_row`; owner checks in `docs/LOCAL_VALIDATION_GUIDE.md` §11 |
| 4 | Version label `PROJECT CHIMERA` → authoritative release identity | Implemented and tested | `qml_core::release`; notes-heading tests |
| 4 | Auto-detection, preferences, path validation, tooltips, storage estimate, confirmation summary, conservative defaults | Implemented; pure logic unit-tested | `crates/qml-desktop/src/campaign_form.rs` |
| 5 | Q-Core CPU performance (Specialist A) | Implemented; bit-identical; measured in the cloud (4 vCPU Xeon): decode 1.3–3.0× faster. Not independently re-measured on the owner CPU | `research/VELOCITY_QCORE_CPU_PERF.md`; `crates/qml-runtime/tests/qcore_perf.rs` |
| 6 | GPU/WGPU | Not measured (no GPU). Owner A/B instructions added | Guide §11 |
| 7 | Q-Synapse controls | Audited: temperature, top-p, repeat penalty, max tokens and context turns all reach the sampler. No change needed | `qsynapse.rs` → `qml-serve` → `SamplingParams` |
| 8 | Frame-time instrumentation (median/p95/p99), bounded | Implemented and unit-tested | `crates/qml-desktop/src/frame_stats.rs` |
| 9 | GPTQ block size (Specialist E) | Research API and synthetic experiment, including negative results; default unchanged (64) | `research/VELOCITY_GPTQ_BLOCK_EXPERIMENT.md` |
| 9 | Tied embeddings, MoE routing calibration, calibration corpus, Pass-1 vs Pass-2 | Deferred (tied head documented with a design sketch; would change shipped allocations) | Same document §8; `research/CONVERGENCE_MATH_AUDIT.md` |
| 10 | Calibration + benchmark e2e; cancel/resume | Implemented and passing | `crates/qml-cli/tests/research_campaign.rs` |
| 10 | Context limit propagation | Defect found and fixed: out-of-range values are now rejected before start | `CONTEXT_LIMIT_RANGE` |
| 10 | Both suites in one campaign | Deferred: needs a per-suite result schema. Run the second suite from the Benchmarks view or the CLI | Guide §6 |
| 10 | Campaign VRAM telemetry | Shown as unavailable (WGPU does not report VRAM) | Observatory |
| 11 | Observatory diagnostics report without identifiers | Implemented and unit-tested | `crates/qml-desktop/src/diagnostics.rs` |
| 15 | 24B CRC-32 | **Still awaiting local confirmation**; not claimed resolved | `docs/incidents/2026-12-24B-CRC32.md` |

### Release evidence (`v0.10.1`)
- Commit `e0003d6` on `main`. Rust CI run 48271443370 passed (Windows, Linux, dependency policy). Release run 48272931900 passed (build, assemble, publish, verify-public).
- The public release `v0.10.1 | CONVERGENCE: Refinement` is non-draft and marked latest, with 6 assets. An anonymous download passed `sha256sum -c` for every file.
- Local gates before tagging: `cargo fmt --check`, workspace `clippy -D warnings`, workspace tests (275 passed, 6 ignored, before the Q-Core patch; affected crates re-run after it: 90 passed), `cargo deny check`, `repository_policy`, `release_contract validate`.

### Next agent: start here
1. Read `AGENTS.md`, especially the permanent attribution policy and memorial protection. Work on `main` only. Never rewrite history or edit published releases.
2. Owner-only validation is pending (`docs/LOCAL_VALIDATION_GUIDE.md` §4–6, §11):
   - visual check of the campaign form at 1440p, on a small screen and at high DPI
   - GPU CPU-vs-hybrid timings
   - 24B CRC-32 re-run
   - re-running the Q-Core timing harness on the owner CPU
3. Deferred engineering, in suggested order:
   - running both benchmark suites in one campaign (needs a per-suite result map in `ProfileRecord` and the reports)
   - tied embedding/head allocation (design sketch in `research/VELOCITY_GPTQ_BLOCK_EXPERIMENT.md` §8; changes shipped allocations, so it needs an end-to-end KL check)
   - GPTQ block-size ablation on real activations
   - further Q-Core work: FP16 lookup table, INT4 nibble pairs, per-token allocations, prefill (`research/VELOCITY_QCORE_CPU_PERF.md`)
   - MoE routing calibration and the Pass-1 vs Pass-2 study
4. A `v0.11.0 | PROJECT VELOCITY` release is justified only after substantial, validated improvements. Update `RELEASE_TITLE` and `PROJECT` in `crates/qml-core/src/release.rs` with the version bump.

---

---

## 00. PROJECT CONVERGENCE — Final Status (`v0.10.0`)

This work ran in a cloud sandbox (Linux, 2 cores), with GitHub Actions on Windows and Linux. **None of the following was performed:**
- Legion 7, RTX 4070, local-drive or GPU measurement
- desktop GUI rendering, because the sandbox has no Vulkan or EGL surface

Every number below comes from CI or a cloud run of synthetic or small fixtures.

### Status by directive section

| § | Objective | Status | Evidence / blocker |
|---|---|---|---|
| 5 | QMF integrity failure: instrumentation, located/classified errors, verified copy, safer defaults | Completed (`v0.9.2`) | §0 below; [`docs/incidents/2026-12-24B-CRC32.md`](docs/incidents/2026-12-24B-CRC32.md) |
| 5 | 24B CRC-32 root cause | **Blocked: awaiting local confirmation** | Needs an owner re-run ([`docs/LOCAL_VALIDATION_GUIDE.md`](docs/LOCAL_VALIDATION_GUIDE.md) §4–5) |
| 6 | Shared campaign orchestration (`qml-campaign`): 12 stages, resume, layout, admission, estimates | Completed | `crates/qml-campaign`; e2e test `crates/qml-cli/tests/research_campaign.rs` |
| 6 | Desktop Advanced Research Campaigns view | **Partial**: compiled, Clippy-clean, engine path exercised end-to-end via CLI; **not visually verified** | `crates/qml-desktop/src/campaigns.rs`; owner visual check in guide §4 |
| 6 | Pause | Not offered (unsupported); Cancel and Resume are functional | `CampaignRunner` has no pause |
| 6 | Live VRAM telemetry in campaigns | Deferred | Desktop shows threads, RAM and scratch; VRAM must be read from `nvidia-smi` |
| 7 | Local archival: recovery bundle, `SHA256SUMS.txt`, `archival-manifest.json` | Completed | `crates/qml-campaign/src/archive.rs`; e2e archive verification |
| 7 | Hugging Face publication from campaigns | Deferred: needs separate owner authorization | Not implemented by design |
| 8 | Mathematical audit | Completed | [`research/CONVERGENCE_MATH_AUDIT.md`](research/CONVERGENCE_MATH_AUDIT.md) |
| 8 | Hadamard Hessian tail/multi-block defect | Completed (corrected and tested) | `rotate_hessian_segment_hadamard`; 1e-10 quadratic-form test |
| 8 | Sharded calibration duplicate guard; MoE expert `w2` prefix | Completed | `load_sharded_dir`; `qml-runtime` calibration |
| 8 | Block-diagonal GPTQ, calibration size, MoE Hessians, tied head, Pass-1 RTN, VQ error feedback | Deferred (documented as experiments P1–P9; no allocation changes) | Math audit §experiments |
| 9 | Q-Scope / Q-Behavior / Q-Entangle / Q-Genesis integration into compression | Deferred | Not started; needs measured evaluation |
| 10 | Liquid architectures beyond current support (`Lfm3Vl` live weights, Audio/Omni) | Deferred | Still at the architectural-audit stage |
| 11 | Runtime / GPU performance | Deferred: requires local GPU | No RTX 4070 numbers exist; none are claimed |
| 12 | Large-model resource governance | Completed (`v0.9.2` ladder limits, campaign estimates, scratch on output volume) | `LadderResources`; `estimate_resources` |
| 13 | External benchmark comparisons | Deferred | Requires local GPU runs |
| 14 | HF archival integrity: checksum correction and manifest regression tests | Completed | `crates/qml-format/tests/archival_manifests.rs` |
| 14 | HF card gaps (Mistral `generation_config.json` and chat template, `base_model_relation`, `library_name`, checksum naming, Qwen-Coder `int2.qmf`, 21 files with Windows paths) | Deferred: reported only; publication needs owner authorization | [`docs/archival/HF_INVENTORY_AUDIT_2026-12.md`](docs/archival/HF_INVENTORY_AUDIT_2026-12.md) |
| 15 | Publication tooling | Partial: public-release verifier hardened against rate limits; HF tooling unchanged | `scripts/verify-public-release.ps1` |
| 16 | Manuscript foundation | Partial: draft exists, spec inconsistencies reconciled | [`docs/research/QML_TECHNICAL_MANUSCRIPT_DRAFT.md`](docs/research/QML_TECHNICAL_MANUSCRIPT_DRAFT.md) |
| 17–19 | Visual identity, README governance, memorial | Completed: obsidian/ultraviolet/cyan preserved; memorial byte-identical (policy check) | `scripts/repository_policy.rs` |
| 21 | Releases `v0.9.2`, `v0.10.0` | Completed: both published, stable, and verified | §0.1, §00.1 |
| 22 | GUI-first local validation guide with CLI equivalents | Completed | [`docs/LOCAL_VALIDATION_GUIDE.md`](docs/LOCAL_VALIDATION_GUIDE.md) |

### Specialists
- **Archival auditor:** inventoried the published HF repositories. It found the `qmr-300.qmf` checksum error, which was corrected in `v0.9.2`, and the card gaps listed above.
- **Math auditor:** produced the CONVERGENCE math audit. The Hadamard tail defect was confirmed and fixed in `v0.10.0`. The other findings are recorded as experiments.

### Tests
On the `v0.10.0` branch before the version bump, `cargo test --workspace` gave 257 passed, 0 failed, 5 ignored (pre-existing). The following were also clean:
- `cargo fmt --check`
- `cargo clippy --workspace --all-targets -D warnings`
- `cargo deny check` (advisories, bans, licenses, sources)
- repository policy: 71 documents and the permanent memorial

### Remaining technical debt and open questions
- **24B incident class:** persistent versus unstable is unknown until the owner's re-run.
- **Hadamard correction impact:** the correction changes GPTQ outputs only for layers whose width is not a multiple of 64. No published artifact has been re-measured against it.
- **Standalone EXE engine:** the standalone `.exe` asset does not contain `qml.exe`, so campaign users of that asset must set the engine path.
- **HF metadata:** Hugging Face metadata drift remains until the owner authorizes publication.

### Continuation commands
```powershell
# Owner: GUI-first validation, see docs/LOCAL_VALIDATION_GUIDE.md §4. CLI equivalent:
qml resonance-ladder --model "$src24" --config "$src24\config.json" --tokenizer "$src24\tokenizer.json" --streaming-ref --calibrate --profiles "int3,qmr-200-v2,qmr-175-v2" --backend gpu-hybrid --kv-cache int8 --out-dir $out24 --max-threads 10 --min-free-ram-gib 6 --checkpoint-dir "$out24\.ckpt" --progress --events --json
```
```bash
# Developer reproduction
cargo fmt --all -- --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace && cargo deny check
rustc --edition=2024 -D warnings scripts/repository_policy.rs -o target/rp && ./target/rp .
```

### 00.1 `v0.10.0` release record
- `v0.10.0 | PROJECT CONVERGENCE` was published as a stable, non-draft, latest release: [GitHub Release v0.10.0](https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/releases/tag/v0.10.0).
  - Tag `v0.10.0` points to source commit `62bf992361bf3a2911a4708d1939a8784390bf17`, which was merged to `main` via PR #1.
  - Rust CI passed on PR run `48258277985` and on main run `48259104763`, each covering Windows, Linux and the dependency policy.
- Release run `48260136814` passed every job on its first attempt: both builds, dependency policy, assemble, publish and `verify-public`. Signing is not configured.
  - `verify-public` checked all 6 assets, the exact source commit, full SHA-256 coverage, and the latest and maturity flags.
- Independent check from the cloud sandbox:
  - all 6 assets downloaded anonymously matched `SHA256SUMS.txt`
  - the manifest `source_commit` matched
  - the published Linux binary printed `qml 0.10.0`
  - the portable ZIP contains `qml.exe` and `qml-desktop.exe`
- Earlier releases (`v0.9.2`, `v0.9.1`, `v0.9.0`) are unchanged.
- Commits on `main` for `v0.10.0`:
  - `3c9344d` campaign crate
  - `b0e1b0f` ladder `--events` and e2e test
  - `4fdf1ab` desktop campaigns view
  - `c8b2756` GPTQ Hadamard correction
  - `f83e234` release verifier and local guide
  - `87fcadd` `v0.9.2` record
  - `62bf992` release preparation

---

## 0. PROJECT CONVERGENCE — `v0.9.2` Integrity & Reliability

Work was executed in a cloud sandbox (2 cores, 7 GB RAM, Linux). No local hardware, drive, or GPU measurement was performed; nothing below is a Legion 7 / RTX 4070 result.

| Item | Status | Evidence |
|---|---|---|
| CRC-32 implementation audit | Completed | Slice-by-8 matches reference vectors; encoding sequential |
| Located, classified integrity errors | Completed | `QmfError::IntegrityFailure`, `IntegrityDiagnostic` (`qml-format`) |
| Verified scratch→stage copy, bounded re-reads | Completed | `copy_payload_verified`, fault-injection tests |
| 2/4/8 GiB offset coverage | Completed (synthetic) | Sparse `VirtualQmf` test; no real >8 GiB file written in cloud |
| Ladder resource controls & scratch on output volume | Completed | `LadderResources` (`qml-cli`) |
| Sharded verified calibration cache | Completed | `save_sharded_verified` / `load_sharded_verified` + 4 tests |
| Archival checksum correction | Completed | `qmr-300.qmf` SHA-256 fixed; `archival_manifests.rs` |
| 24B CRC-32 incident root cause | **Blocked — awaiting local confirmation** | [`docs/incidents/2026-12-24B-CRC32.md`](docs/incidents/2026-12-24B-CRC32.md) |
| HF card gaps (Mistral generation_config, `base_model_relation`, `library_name`, checksum naming, Qwen-Coder int2) | Deferred (reported only; needs operator-confirmed publication) | [`docs/archival/HF_INVENTORY_AUDIT_2026-12.md`](docs/archival/HF_INVENTORY_AUDIT_2026-12.md) |

Release run, source commit and public-asset verification for `v0.9.2` are recorded in §0.1.

### 0.1 Release record
- `v0.9.2 | CHIMERA: Integrity & Reliability` published as a stable, non-draft, latest release from source commit `fe2484b7565f44a35745b1b521c2bed8b54aa6cf`; Rust CI run `48254195182` passed.
- Release run `48255625022`: build (Windows, Linux), dependency-policy, assemble and publish succeeded on attempt 1. `verify-public` failed on attempts 1 and 2 with `API rate limit exceeded` (unauthenticated GitHub REST quota on the shared runner IP), not an integrity failure, and passed on attempt 3.
- Independent check from the cloud sandbox: all 6 assets downloaded anonymously matched `SHA256SUMS.txt`, and the published Linux `qml --version` printed `qml 0.9.2`. The rate-limit-aware verifier (v0.10.0) also passed against the live release.

---

## 1. PROJECT TITAN (`v0.8.0`) Status Summary

PROJECT TITAN (`v0.8.0 — Operation Adaptive Evolution`) completed all engineering, stability, cross-architecture 24B validation, storage conservation cleanup, visual capture, and documentation objectives:

1. **System Recovery & Checkpointed Q-Forge:**
   - Investigated host `DPC_WATCHDOG_VIOLATION` (`0x00000133`) during unconstrained 32-thread `Qwen3-32B` Pass-1 probing; deferred `Qwen3-32B` (12/17 partial shards preserved under `D:\QML-TITAN\original-models\.qml-ckpt-stage-Qwen--Qwen3-32B--safetensors--9216db5781bf`) and transitioned the campaign to `mistralai/Mistral-Small-24B-Instruct-2501`.
   - Shipped `ForgeResourcePolicy` (`--max-threads`, `--min-free-ram-gib`), `ForgeJobTelemetry`, atomic Pass-1 checkpointing (`resonance-pass1.ckpt.json`), Pause/Resume/Cancel controls, and the desktop Compression Job Manager.
   - Multi-hour `14B QMR-190` (`61.5 min`) and `24B QMR-225` / `QMR-275` (`101.7–103.8 min`) runs completed cleanly with `--max-threads 10 --min-free-ram-gib 6`.

2. **Verified 14B (`Qwen2.5-Coder-14B-Instruct`, RTX 4070) Ladder:**
   - `INT3-Hadamard` (`3.252 bpp`, `5.59 GiB`): `11/12 (91.7%)`, `0` loops, `4.22 tok/s`
   - `QMR-200` (`2.000 bpp`, `3.44 GiB`, `ctx=4096`): `10/12 (83.3%)`, `0` loops, `13.85 tok/s`
   - `QMR-190` (`1.900 bpp`, `3.27 GiB`): `9/12 (75.0%)`, `0` loops, `13.30 tok/s` (`mean_rel_frob=0.3653`)
   - `QMR-175-v2` (`1.750 bpp`, `3.01 GiB`): `9/12 (75.0%)`, `1` loop, `14.49 tok/s` (`mean_rel_frob=0.4005`; `+2` tasks over `14B Ternary` `7/12 = 58.3%`)
   - Negative ablations preserved honestly: `QMR-200-v2` Attempts #1 & #2 (`9/12`, `13.56–14.33 tok/s`).

3. **Verified 24B (`Mistral-Small-24B-Instruct-2501`, RTX 4070) Cross-Architecture Validation:**
   - Added native `MistralForCausalLM` admission (`qml-runtime`), `[INST]`/`[SYSTEM_PROMPT]` templating (`qml-tokenizer`, `qml-serve`), indexed shard deduplication (`qml-serve/hub.rs`), `64 GiB` QMF v1 limit / `128 GiB` scratch limit (`qml-format`), and bounded transient blob CRC-32 read retry (`qml-format/src/v1.rs`).
   - `INT3-Hadamard` (`3.251 bpp`, `8.92 GiB`, `Split 28/40`): `10/12 (83.3%)`, `0` loops, `0.39 tok/s`
   - `QMR-275` (`2.750 bpp`, `7.55 GiB`, `Split 34/40`): `9/12 (75.0%)`, `0` loops, `0.73 tok/s` (`1.86x` faster & `1.37 GiB` smaller than `INT3`)
   - `QMR-225` (`2.250 bpp`, `6.17 GiB`, `Full 40/40`): `3/12 (25.0%)`, `1` loop, `6.80 tok/s` (`3x` accuracy & `5x` fewer loops & `+35.1%` speed vs pre-policy `24B int2_hadamard` `1/12`, `5` loops, `5.04 tok/s`).

4. **QMR-First & Storage Conservation Policy:**
   - Enforced `INT3` as the single conventional baseline per source model in [`AGENTS.md`](AGENTS.md); verified duplicate hashes and reclaimed `92.38 GiB` on `D:` while preserving source models, unique QMR artifacts, single `INT3` baselines (`7B`, `14B`, `24B`), paused `Qwen3-32B` shards, benchmark logs, and Hugging Face publication metadata (`D:\QML-HF-PUBLISH`).

---

## 2. Archived Hugging Face Catalog & Preserved Local Evidence

All 12 validated QMF-v1 artifacts (`14B`, `24B`, `7B`) were archived to Hugging Face under the `Quantum Morph Laboratory` Collection and remotely verified (byte size, LFS SHA-256, sidecars, public anonymous access) in [`experiments/cleanslate-archival-manifest.json`](experiments/cleanslate-archival-manifest.json):

- `ShamelesAbyss/Mistral-Small-24B-Instruct-2501-QMF` (commit `dbd6acf209adff2909c5ceda7c08796234f0cf2e`)
- `ShamelesAbyss/Qwen2.5-Coder-14B-Instruct-QMF` (commit `97d1452b06a9c17602e221a21359f2d56d3db9e5`)
- `ShamelesAbyss/Qwen2.5-7B-Instruct-QMF` (commit `e5280e9e3aa8fe75b9a30977b591ff25bcbe3fd0`)

**Preserved Local Assets (`D:\` & `C:\`) after OPERATION CLEANSLATE Cleanup (`+52.97 GiB` freed on `C:`, `+190.68 GiB` freed on `D:`):**
- **Research & Evidence:** `D:\QML-TITAN\{benchmarks, logs, screenshots}`, `D:\QML-COLOSSUS\{experiment-results, reference-evaluation, exp-009}`
- **Publishing & CLI Environments:** `D:\QML-HF-PUBLISH`, `D:\QML-HF-CLI-ENV`
- **Archived Weights/Caches Removed Locally (Recoverable from Hugging Face):** local `.qmf` files, duplicate `D:\HuggingFace` staging, upstream BF16 shards (`Mistral-24B`, `Qwen2.5-14B`, `Qwen2.5-7B`), deferred partial `Qwen3-32B` shards, `cargo clean` `target\`, and HF Hub/Xet caches.

---

## 3. Next Scientific Research Objectives (`v0.9.0+`)

1. **Untied-Embedding Aware QMR Bit Allocation:** Add explicit vocab-table budget weighting (`lm_head` + `embed_tokens` consume `1.34B` parameters on 24B models with `131K` vocab) so `QMR-225`/`QMR-250` on large untied architectures avoids starving mid-stack MLP/attention matrices down to 2-bit.
2. **Async CPU↔GPU Split-Resident Prefetch & Batched Layer Transfer:** Optimize `Split-Resident` CPU operator layers (`28/40` to `34/40` on 8 GiB VRAM) to raise `24B QMR-275` throughput beyond `0.73 tok/s`.
3. **Fresh `Qwen3-32B` QMR Campaign (`D:` / Cloud / Desktop):** Re-fetch `Qwen/Qwen3-32B` on demand (cleanly reclaimed during OPERATION CLEANSLATE) and forge bounded checkpointed proprietary QMR variants once 32B runtime optimization begins.

Final archival correction: publication snapshots also use binary Git attributes, preserving exact remote SHA-256 identities across Windows/Linux checkouts. No model or application implementation changed.
