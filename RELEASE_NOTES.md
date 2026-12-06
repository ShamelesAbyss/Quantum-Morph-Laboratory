# v0.8.0 | PROJECT TITAN — Adaptive Evolution

**Quantum Morph Laboratory `v0.8.0` (PROJECT TITAN — Adaptive Evolution)** strengthens host-safe compression resilience, accelerates native WGPU sub-3-bit inference kernels, improves sub-2-bit proprietary **QMR (Quantum-Morph Resonance)** fidelity on 14B models, and expands native compression and GPU/Split inference into the **24B model class** (`mistralai/Mistral-Small-24B-Instruct-2501`), while establishing a permanent **QMR-first & single-`INT3`-baseline** storage conservation discipline.

> **Experimental Status:** QMF v0/v1, QMR, RMQ, MAP, Q-Core, Q-Genesis, and Q-Synapse Agent workflows remain active experimental research prototypes evaluated via deterministic local suites (`titan-suite-v1`), not production-certified LLM runtimes.

---

## Highlights in `v0.8.0`

### 1. Host-Safe Checkpointed Compression & Q-Forge Job Manager
- **Kernel Watchdog Recovery & Guardrails:** Following a host `DPC_WATCHDOG_VIOLATION` (`0x00000133`) during unconstrained 32-thread `ResonanceMapB` probing on an aborted `Qwen3-32B` campaign, `Qwen3-32B` (12/17 partial shards retained on disk) was deferred out of `v0.8.0` in favor of a hardware-aware 20–24B target (`Mistral-Small-24B-Instruct-2501`).
- **`ForgeResourcePolicy` & Live Telemetry:** Added bounded Rayon worker pools (`--max-threads`, safe host default clamping), a hard host free-RAM floor (`--min-free-ram-gib`), cooperative `pause` / `cancel` flags, and atomic Pass-1 checkpointing (`--checkpoint-dir` writing `resonance-pass1.ckpt.json` for bit-identical resume).
- **Desktop Job Manager UI:** `Q-Forge Studio` displays live tensor progress, active thread count, free RAM vs configured floor, resource-pressure warnings, checkpoint resume indicators, and **Pause Job / Resume / Cancel Job** controls.

### 2. Native `MistralForCausalLM` (24B) & `Qwen3` Runtime Expansion
- **Runtime Admission (`qml-runtime`):** Admitted `MistralForCausalLM` / `"mistral"` (unscaled RoPE `rope_theta=1e8`, explicit `head_dim=128 != hidden_size/num_heads`, untied `131,072` embeddings, `sliding_window: null` with explicit rejection of active sliding-window configs) alongside `Qwen3ForCausalLM` (`q_norm`/`k_norm`).
- **Mistral `[INST]` / `[SYSTEM_PROMPT]` Tokenization (`qml-tokenizer`, `qml-serve`):** Added `supports_mistral_inst()`, `supports_mistral_system_prompt()`, single/multi-turn `[INST]` formatting, and `QSynapseEngine` admission for both ChatML and Mistral `[INST]` tokenizers.
- **HF Canonical Shard Deduplication (`qml-serve`):** `select_canonical_safetensors_shards` skips duplicate monolithic `consolidated.safetensors` payloads when indexed numbered shards exist.
- **64 GiB QMF v1 Container Scale-Up (`qml-format`):** Raised `DEFAULT_QMF_V1_MAX_FILE_BYTES` to `64 GiB` (`128 GiB` temporary atomic staging limit) to support 24B+ `INT3`/`QMR` artifacts, plus a bounded single re-seek/re-read CRC-32 retry on transient `QmfFileReader::read_blob` read mismatches.

### 3. WGSL Sub-3-Bit Acceleration & Verified 14B / 24B Empirical Curves (`titan-suite-v1`, RTX 4070)
- **L1-Unrolled WGSL Kernels:** Eliminated shared-memory staging and inner-loop `workgroupBarrier()` synchronization from `MATVEC_INT2_ASYM_WGSL` and `MATVEC_INT3_ASYM_WGSL`, boosting 14B `INT3` decode throughput `+7.4%` (`4.22 tok/s`) and `INT2` `+5.9%` (`8.20 tok/s`) while making context limits configurable (`--context-limit`).
- **14B `Qwen2.5-Coder-14B-Instruct` Verified Results (`7.76 GiB` RTX 4070 VRAM, `kv=int8`):**
  - `INT3-Hadamard` (3.252 bpp, 5.59 GiB): **`11/12 (91.7%)`**, `0` loops, `4.22 tok/s` decode, `9,145.7 ms` TTFT.
  - `QMR-200` (2.000 bpp, 3.44 GiB, `ctx=4096`): **`10/12 (83.3%)`**, `0` loops, **`13.85 tok/s`** decode.
  - `QMR-190` (1.900 bpp, 3.27 GiB, 10T checkpointed): **`9/12 (75.0%)`**, **`0` loops**, **`13.30 tok/s`** decode.
  - `QMR-175-v2` (1.750 bpp, 3.01 GiB): **`9/12 (75.0%)`**, `1` loop, **`14.49 tok/s`** decode — outperforms uniform `14B-Ternary` (`7/12 = 58.3%` at `1.727 bpp`), recovering `logic_syllogism` and `reading_comprehension_crates`.
  - Documented negative `QMR-200-v2` role-floor attempts (`9/12`) alongside `2.252 bpp` pre-policy `INT2` (`11/12 @ 8.20 tok/s`).
- **24B `Mistral-Small-24B-Instruct-2501` Verified Results (`7.76 GiB` RTX 4070 VRAM, `ctx=2048`, `kv=int8`):**
  - `INT3-Hadamard` (`int3` standard baseline, 3.251 bpp, 8.92 GiB, Split `28/40`): **`10/12 (83.3%)`**, `0` loops, `0.39 tok/s` decode.
  - **`QMR-275`** (2.750 bpp, **7.55 GiB**, Split `34/40`, `241` GPU / `40` CPU ops): **`9/12 (75.0%)`**, **`0` loops**, **`0.73 tok/s` (`1.86x` faster decode & `1.92x` faster TTFT than `INT3`)**.
  - **`QMR-225`** (2.250 bpp, **6.17 GiB**, Full GPU `40/40`, `281` GPU / `0` CPU ops): **`3/12 (25.0%)`**, `1` loop, **`6.80 tok/s`** decode (**3x pass rate & 5x fewer loops & `+35.1%` faster** than pre-policy equal-bitrate `int2` `1/12`, `5` loops, `5.04 tok/s`).

### 4. QMR-First & Storage Conservation Policy + `2560×1440` Visual Showcase
- Established `INT3` as the sole conventional quantization baseline per source model in `AGENTS.md`, focusing research and Hugging Face publication on native QMR formats and reclaiming **`92.38 GiB`** of verified duplicates and superseded non-INT3 caches on `D:`.
- Added 6 authentic `2560×1440` WGPU screenshots in `assets/screenshots/titan/` and updated `Q-Synapse Comparison` with live `14B + 24B` measured curves.

---

# v0.7.0 | PROJECT NEXUS — The Independent Intelligence Ecosystem

**PROJECT NEXUS (`v0.7.0`)** elevates Quantum Morph Laboratory into a fast, native, local-first AI ecosystem powered by our own experimental compression technology (`QMF v1` / `QMR-200`) and hardware-accelerated safe-Rust inference engine — with **zero Python**, **`#![forbid(unsafe_code)]`**, and **MIT licensing**.

> **Experimental Research Software Notice:** Quantum Morph Laboratory remains experimental research software, not a commercial production server or universal LLM runtime. "Quantum-inspired" refers strictly to classical mathematics (Walsh–Hadamard incoherence, Cholesky GPTQ, spectral decompositions, Grassmannian subspace geometry), with no claim of physical quantum computation.

Compiled executables, portable packages, source archives, release notes and SHA-256 checksums are available through the repository's [GitHub Releases section](https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/releases).

---

## 1. Inference Performance Revolution (Measured on RTX 4070 Laptop GPU, 8 GB VRAM)

Reengineering the entire GPU execution and container verification stack transformed 14.8B-parameter `Qwen2.5-Coder-14B-Instruct` (`qmr200.qmf`, `3.44 GiB`, `2.00 bpp`) execution on an 8 GB consumer laptop GPU:

| Runtime / Release | Artifact (`14.77B`) | VRAM Weights | KV Cache | Load Time | Decode Throughput | E2E Throughput |
|---|---|---:|---|---:|---:|---:|
| `v0.6.5` Q-Synapse (CPU default) | `qmr200.qmf` (`2.00 bpp`) | 0 MiB (CPU) | FP64 | 505.93 s | 0.0268 tok/s | 0.0035 tok/s |
| `v0.6.5` Q-Core `GpuFull` | `qmr200.qmf` (`2.00 bpp`) | 3,219.8 MiB | INT8 | 54.70 s | ~2.1 tok/s | 1.55 tok/s (24 tok) |
| **`v0.7.0` NEXUS (`qml run`, Vulkan)** | **`qmr200.qmf` (`2.00 bpp`)** | **3,219.8 MiB** | **INT8** | **16.41 s** | **14.01 tok/s** | **4.56 tok/s (32 tok)** |
| **`v0.7.0` NEXUS (`qml serve`, 96 tok SSE)** | **`qmr200.qmf` (`2.00 bpp`)** | **3,219.8 MiB** | **INT8** | **19.69 s** | **12.91 tok/s** | **7.92 tok/s (96 tok)** |
| **`v0.7.0` NEXUS (`qml serve`, `/v1/completions`)** | **`qmr200.qmf` (`2.00 bpp`)** | **3,219.8 MiB** | **INT8** | resident | **13.89 tok/s** | **8.32 tok/s (24 tok)** |
| **`v0.7.0` NEXUS (`qml generate`, 96 tok)** | **`int2.qmf` (`2.25 bpp`)** | **3,755.9 MiB** | **INT8** | ~19.5 s | ~8.0 tok/s | **5.82 tok/s (96 tok)** |
| **`v0.7.0` NEXUS (`qml generate`, 96 tok)** | **`int3.qmf` (`3.25 bpp`)** | **5,423.8 MiB** | **INT8** | ~28.0 s | ~4.0 tok/s | **2.88 tok/s (96 tok)** |

- **Slice-by-8 IEEE 802.3 CRC-32 (`qml-format`):** Safe-Rust lookup tables cut 3.44 GiB container verification overhead by ~25×.
- **Warp-Cooperative Coalesced WGSL Kernels (`qml-hardware`):** All 10 compressed matvec kernels (`FP32`, `FP16`, `BF16`, `INT8_SYM`, `Q4_0`, `Q4_1`, `INT3_ASYM`, `INT2_ASYM`, `TERNARY_PACKED`, `VECTOR_QUANT`) upgraded to `@workgroup_size(32, 8)` with division-free bit shifts, exact reciprocal ternary decoding `(v * 171u) >> 9u`, shared-memory input caching, and `@workgroup_size(64)` Hadamard rotations (`< 1e-4` parity vs CPU `f64`).
- **Chunked Zero-`lm_head` GPU Prefill & Persistent KV Prefix Reuse (`qml-hardware`, `qml-runtime`):** Batches 16 prompt embeddings per GPU submission without intermediate `lm_head` projections or host readbacks, executes decode sampling directly in `f32`, and reuses matching multi-turn prompt prefixes (`66/181` prompt tokens reused in Turn-2 live validation) with O(1) GPU KV truncation.
- **Explicit Hardware GPU Auto-Selection:** `QCoreBackend::Auto` prefers hardware GPU (`GpuFull` → `GpuHybrid` → `Cpu`), enables `INT8 KV Cache` by default on GPU, and surfaces an explicit `fallback_reason` whenever GPU acceleration is unavailable — zero silent CPU fallback.

---

## 2. Concurrent QML Serve Daemon & OpenAI / Ollama Ecosystem Compatibility

- **Non-Blocking Loopback Daemon (`127.0.0.1:11435`):** Multi-connection HTTP/1.1 server (up to 32 concurrent connections, bounded inference queue) with an instant lock-free/RwLock control plane — `GET /health` and `GET /status` measured **24.13 ms** *during* active 14.8B GPU token streaming.
- **OpenAI-Compatible Endpoints:** `GET /v1/models`, `POST /v1/chat/completions` (SSE streaming + non-streaming + `tools` + `session_id` KV reuse), `POST /v1/completions` (SSE + non-streaming).
- **Ollama-Compatible Endpoints:** `GET /api/version`, `GET /api/tags`, `GET /api/ps`, `POST /api/show`, `POST /api/chat` (NDJSON streaming + non-streaming), `POST /api/generate` (NDJSON + non-streaming).
- **Loopback Security & Reliability:** Management endpoints (`/shutdown`, `/api/load`, `/api/unload`, `/cancel`) require the local auth token (`X-QML-Token` / `Authorization: Bearer`, rejecting unauthorized requests with HTTP `401`). Includes `Expect: 100-continue` support, per-connection blocking mode reset on Windows (`WSAEWOULDBLOCK` fix), graceful `Shutdown::Write` TCP FIN, discovery file (`daemon.json`), and configurable idle auto-unload.

---

## 3. Shared Q-Hub Model Registry, CLI Suite & Resumable Hugging Face Importer

- **Unified Q-Hub Registry (`<app_data_dir>/qhub/registry.json`):** Shared seamlessly by CLI, daemon, and desktop GUI. External local `.qmf` imports are non-destructive references that never delete user files.
- **10 New Ecosystem CLI Commands:** `qml serve`, `qml status`, `qml ps`, `qml stop`, `qml pull`, `qml import`, `qml list`, `qml show`, `qml rm`, and `qml run` alongside all 15 scientific laboratory commands (`scope`, `morph`, `compare`, `genesis`, `resonance-ladder`, etc.).
- **Resumable Hugging Face Importer & Checkpoint Inspector:** Supports HTTP `Range` resume with SHA-256 verification, model card (`README.md`) inspection, optional masked in-memory HF bearer token (never saved to disk, restricted to `huggingface.co`), and Safetensors checkpoint compatibility inspection with one-click handoff into Q-Forge.

---

## 4. Q-Synapse Intelligence Workspace, Desktop Q-Forge & PRISM NEXUS 3D Observatory

- **Q-Synapse Workspace:** Hardware GPU (`Auto`) + `INT8 KV` defaults; shared Q-Hub selector; live streaming `<think>` Reasoning view; **Experimental Agent Mode** (explicit per-tool permissions, safe recursive-descent math evaluator, strictly path-confined read-only workspace list/read/search, Q-Hub inventory, with shell/OS command execution intentionally disabled); `Top-P` & `Repeat Penalty` controls; `Ctrl+Enter` send & `Esc` cancel; Immersive vs Minimal Focus mode.
- **Desktop Q-Forge Upgrade:** Upgraded to disk-backed atomic construction (`forge_path_to_file_atomic_with_options`) supporting single `.safetensors`, `model.safetensors.index.json`, and sharded checkpoint folders, with non-destructive sidecar copying and automatic Q-Hub registration.
- **PRISM NEXUS Visuals & Usability:** Live-reactive **NEXUS Computational Singularity**, interactive 3D **Q-Hub Crystalline Model Vault** (click any model crystal to open in Q-Synapse), **Q-Synapse Harmonic Intelligence Chamber**, **adaptive GPU render throttling** during active token generation, persisted **UI Font Scale (`0.85x–1.40x`)**, and a dismissible **First-Run Quick-Start Guide**.

---

## 5. Verification, Policy Compliance & Known Limitations

- **Full Validation:** Formatting, strict all-target workspace Clippy (`-D warnings`), full workspace tests across all 14 safe-Rust crates, Windows and Linux release builds, `cargo-deny` policy, permanent documentation/memorial policy, live RTX 4070 E2E validation (`docs/PROJECT_NEXUS_VALIDATION.md`), and independent unauthenticated GitHub Release verification.
- **Known Limitations:** Q-Core / SENTINEL admits Llama and Qwen2/Qwen2.5 causal decoders with standard unscaled RoPE and full attention (other architectures fail explicitly). Experimental Agent Mode tool JSON reliability depends on model size and quantization bit width; shell execution remains disabled. Safe cross-platform WGPU does not expose GPU temperature or board power draw, and QML never fabricates those values.

---

# v0.6.5 | PROJECT NEXUS Foundation

This stable application checkpoint packages the current Q-Synapse foundation alongside the existing native laboratory. It is an experimental engineering release, **not** completion of PROJECT NEXUS, a production-readiness claim, or evidence of general model quality. v0.7.0 remains an unreleased development milestone.

## Implemented Q-Synapse capabilities

- **Pinned Hugging Face bundle import:** explicit QMF/config/tokenizer selection, bounded sidecar checks, streamed download with cancellation, Hub LFS SHA-256 verification, staged publication and no-overwrite behavior. The QMR-200 download/import test verified a 3,692,505,269-byte artifact at pinned revision `5a21fc1da6a7ce45eee47c6c87fa20c7b94bd765`, SHA-256 `5bd92f17d64d6085181ef3ace2af7e0078a0f494e73c63e4af678f963c2b2cd1`.
- **Public model discovery:** bounded identifier-text search with expanded immutable SHA metadata, followed by repository inventory inspection pinned to the full commit SHA. Discovery fetches metadata only; it does not download weights. Selection is restricted to safe root-level QMF files with verifiable LFS SHA-256 and supported sidecars. Gated/private access, semantic search, pagination and nested-QMF import are not supported.
- **Local inference and loopback service:** Q-Core loads a locally selected QMF, runtime config and tokenizer on the supported CPU/GPU backend. Optional QML Serve binds only to an explicit loopback address and exposes bounded health/model/chat endpoints with streamed SSE, cancellation and periodic heartbeat comments for long prefill.
- **Native Chat workspace:** background model loading; streamed/stoppable Chat; local searchable conversations with rename, duplicate, delete, export, prompt edit/resend, regeneration and copy; bounded persistence; explicit UTF-8 text/code attachments (up to four files, 256 KiB each and 512 KiB combined); and user-selected 0–63 prior turns. Attachments reject malformed UTF-8, binary/control content and unsupported PDF/OCR workflows. Prompt-token preview uses the normalized ChatML encoder and reports context/output reserve when the required local state is known.
- **Reasoning presentation:** only complete literal `<think>...</think>` spans actually emitted in assistant text are separated. Ordinary or incomplete-marker text remains ordinary, and the raw message remains intact for storage, copy and export. No hidden-reasoning access or separate reasoning-specific metrics are claimed.
- **Detached service and ownership controls:** the desktop can launch, observe, route Chat to and gracefully stop a child it owns. Loading is guarded while work, a desktop service/model or a standalone endpoint is active; an existing endpoint can be disconnected without sending it a shutdown request. Real QMR-200 tests validated health and streamed Chat after hidden-launcher exit followed by graceful loopback shutdown.
- **Comparison foundation:** a sequential local runner accepts 2–8 QMF variants only when declared model identity and config/tokenizer sidecars match and QMF hashes differ. Reports record artifact/sidecar identities, declared representation data, timings, selected backend and available resource metrics, outcomes and unedited responses. Current coverage uses a tiny synthetic QMF fixture; no genuine multi-artifact quality comparison is established.

## Measured evidence and limitations

The preserved local QMR-200 HTTP/SSE test loaded the 3,692,505,269-byte artifact in 505.930 seconds and generated `Hello!` for one short prompt; the full HTTP chat took 866.584 seconds on the CPU backend. A separate detached-child test returned `Hello!` after hidden-launcher exit, then shut down successfully; its preflight found 14.03 GiB free RAM and the whole test took 1,474.42 seconds. Exact raw responses and structured run records are linked from [`README.md`](README.md) and preserved under `experiments/qsynapse/`. Peak process RAM was not sampled. These tests validate execution paths only, not model quality, general capability, throughput superiority or behavior after graphical-window closure.

Agent mode is informational and does not execute generated commands. Comparison has no real multi-artifact inference evidence. No real checkpoint has been shown to emit the supported reasoning markers; marker UI interaction is unverified. Real-artifact model switching/resource reclamation, child crash/restart behavior, cross-platform lifecycle validation, graphical-window-close testing, broader native UI QA and PRISM responsive/accessibility modes remain open. These items, together with the complete v0.7.0 specification and its release gates, remain future work. Existing PRISM identity/artwork, MIT licensing, historical experiments and the exact memorial are preserved.

## Build, integrity and distribution

The release workflow gates the exact version tag/source commit on formatting, strict all-target workspace Clippy, full workspace tests, Windows and Linux release builds, cargo-deny policy, package/documentation/memorial validation and CLI version smoke tests. It publishes only through a full native GitHub Release and requires the standalone Windows executable, Windows portable package, Linux package, source archive, `RELEASE_MANIFEST.json` and `SHA256SUMS.txt`. The manifest binds the tag, exact source commit, asset sizes and SHA-256 identities; checksums cover all payloads and the manifest, with a signature bundle included only when signing is configured. Independent unauthenticated public verification checks the release flags, exact source, all assets, checksum coverage and packaged contents. Actual source commit, Actions results, signing mode and verification outcome are recorded in [`HANDOFF.md`](HANDOFF.md); checksums alone do not authenticate a producer.

No compression algorithm, PRISM artwork/identity, historical experimental result, MIT license, distribution policy or memorial text was changed for this checkpoint. The application remains experimental and platform graphics behavior depends on the target system.

---

# v0.6.4 | PROJECT SENTINEL

PROJECT SENTINEL corrects runtime input admission and optional attention-bias loading. This is a strictly scoped correctness release, not a new architecture implementation, compression technique, graphical redesign or model-quality result. The application remains experimental.

## Architecture admission

Previously, dimension-compatible Hugging Face configurations could silently ignore unsupported architecture, activation, rotary and window settings. Admission now requires an identified Llama/Qwen2 causal decoder and rejects contradictory or unsupported active controls with explicit errors. Duplicate root controls and nested rotary keys are rejected instead of allowing later neutral values to hide an active setting.

Supported inputs retain the existing SiLU/SwiGLU, grouped-query attention and full-head split-half RoPE computation. Default/unscaled rotary settings and identity factors are accepted. Scaled, partial, interleaved or hybrid rotary execution is not substituted. Explicit attention/head dimensions must match the existing decoder geometry. Active sliding windows and hybrid attention layer types fail; nominal window metadata remains harmless when disabled, when no layer uses it, or when explicit all-full-attention layer types control execution.

Numerical constants must be positive and finite in CPU/GPU precision, including a finite rotary angle range. Dimensions must be nonzero, satisfy head/KV relationships, fit the existing shader scalar interface and have checked addressable byte spans. An enormous declared layer count no longer causes an up-front layer-directory allocation before required tensors are checked. Configuration JSON is capped at 1 MiB. Classified checkpoint/interface metadata remains accepted; unclassified controls fail rather than being guessed harmless.

Omitted defaults now use epsilon 1e-6 and theta 10000 for both families, with Llama context 2048 and Qwen2 context 32768. Omitted KV heads use query heads for Llama and the HF default 32 for Qwen2; an explicit null uses query heads in both families. Explicit supported values, including Qwen2.5 checkpoint theta 1000000 and its KV-head count, are preserved. Results can differ from earlier incorrect epsilon/context/KV defaults when configuration values were omitted. Consult docs/RUNTIME_ADMISSION.md for exact admission rules. A family name alone does not establish support for scaled or otherwise extended variants.

## Optional tensor correctness

Memory QMF, file-backed QMF and streaming BF16 use the same presence, vector-shape, decoded-length and finite-value contract for q/k/v biases. An absent directory entry stays absent. A present tensor must contain the exact query or KV vector length. QMF dense encoding and payload byte lengths are checked before decoding to reject malformed sizes without large irrelevant allocations. CRC, I/O, decoding and representation errors propagate with the tensor name; they no longer become a silent no-bias fallback. Non-finite F32/F16/BF16 values are errors even if container checksums are valid.

The AEGIS untied lm_head requirement is unchanged. Missing or corrupt required output projections still fail, and explicitly tied embeddings retain their existing behavior. CPU, GpuHybrid and GpuFull construction use the validated inputs; no inference backend or shader was replaced.

## Runtime cache migration

Reference/calibration cache identity now also binds a Q-Core runtime-semantics domain and effective validated settings. This prevents earlier defaults or ignored bias failures from being silently reused as current reference evidence. Old cache files and cache formats are preserved; older provenance fails explicitly under SENTINEL. Regenerate into a new output directory instead of deleting or overwriting historical evidence. Cache serialization, integrity checks and safe publication algorithms are unchanged.

## Regression and release validation

Nineteen new synthetic tests exercise supported identities/defaults and representative family metadata, conflicting/missing/unknown architectures, activations and unsupported controls, attention geometry, rotary variants, active/inactive windows, numerical constants, dimension/input limits, unbacked directory counts and stable settings-sensitive runtime identity. Tensor cases cover absent/valid q/k/v biases, multi-token positive execution, wrong ranks/lengths, decoded-length mismatch, NaN/infinities across three floating encodings, CRC corruption, injected I/O failure and a streaming source truncated after metadata admission. Existing tests are retained.

The release is gated on formatting, strict workspace Clippy, full workspace tests, Windows/Linux workspace release builds, dependency policy, package/documentation/memorial checks, CLI smoke tests, complete checksums and independent unauthenticated public verification. Actual results and run references are recorded in HANDOFF.md and GitHub Actions. Publication includes the six established assets exclusively through native GitHub Releases: the Windows desktop executable, Windows portable desktop/CLI package, Linux desktop/CLI archive, source archive, source-bound release manifest and SHA-256 checksum file. Optional signing runs only when configured and must not be inferred from checksums.

Local validation passed all five required checks, all 140 Windows workspace tests (including 23 runtime tests), doc-tests, complete Windows package/archive checks and the packaged qml 0.6.4 smoke test. Existing tests were not weakened or removed. Exact-tag platform and public verification results are recorded by the release workflow.

## Usage, migration and limits

Launch the packaged qml-desktop graphical laboratory or use qml --help. Existing native inference commands and supported artifact representations are preserved. An unsupported-feature error identifies a configuration the current runtime cannot execute faithfully; do not interpret a family label as universal model compatibility.

No model was downloaded, deleted or newly benchmarked. No new dependency, compression mathematics, Project Prism renderer, GPU kernel, tokenizer algorithm, historical experiment or permanent distribution rule was changed. MIT licensing, artwork, repository history and the exact memorial are preserved.

Arithmetic admission is not a physical RAM/VRAM reservation or a large-model fit guarantee. Synthetic input tests do not establish pretrained-model quality, throughput or independent reference-runtime agreement. Safetensors lacks embedded checksums, so a structurally valid finite value change requires an independently expected source identity to detect. CRC/SHA-256 integrity does not authenticate an unsigned producer. No new graphical performance result is claimed. Stop after the verified SENTINEL milestone; subsequent work requires owner authorization.

---

# v0.6.3 | PROJECT CONTINUUM

This experimental engineering checkpoint restores the laboratory presentation and permanently enforces native GitHub Releases-only distribution. It does not add a compression method or establish new model-quality, memory, speed or architecture results.

## Repository restoration and permanent compliance

Original committed banners and screenshots, a classical architecture diagram, local informational badges and structured scientific documentation are restored. The exact memorial remains the final README section. Permanent AGENTS instructions, an always-applied project rule and native Rust CI checks reject prohibited distribution links, encoded asset routes, shorteners, alternate mirrors, missing or incorrectly cased images and memorial changes. Historical experiments, measurements, MIT licensing, Prism and mathematical implementations are preserved.

## Permanent release infrastructure

The release workflow now validates the exact tag, workspace version and source commit; gates publication on formatting, strict Clippy, workspace tests, Windows and Linux workspace release builds and dependency policy; smoke-tests the packaged CLI version; includes complete offline artwork and documentation; and publishes an explicit source archive. RELEASE_MANIFEST.json binds payload names, sizes, SHA-256 values and source identity. SHA256SUMS.txt covers every payload and the manifest. Optional Sigstore signing is enabled only when configured and verified against the tagged workflow identity. This release does not claim a configured signature.

Permissions are read-only by default, with scoped publication and optional signing jobs. Publication refuses existing releases and stages a new complete draft before making it public. An independent unauthenticated job verifies native public assets, manifest, checksum coverage, source identity, latest status and maturity flags. Release assets remain exclusively in native GitHub Releases.

## Usage and scientific limitations

Use the repository’s native Releases section for the actual desktop application, portable CLI packages, source, notes and checksums. Launch qml-desktop for the graphical laboratory or run qml --help for CLI usage. Packages require supported graphics drivers for graphical views; CLI smoke tests do not demonstrate graphical rendering performance.

Builder accounting remains distinct from process RSS. Quantizer tensors and workspace are not end-to-end memory bounded. Historical perplexity and token-agreement values are numerical fidelity measurements; they do not measure retained intelligence or general task capability. Current architecture/configuration admission and real-model independent reference reassessment remain future CONTINUUM work, documented in docs/CAPABILITIES.md. No new model was downloaded, benchmarked or claimed supported by this release.

## Validation evidence

The release workflow records format, strict lint, full regression, Windows/Linux release build, cargo-deny, package smoke and public verification results. HANDOFF.md records local results and any limitations. New regression cases cover version mismatch, unauthorized prerelease, manifest provenance, checksum coverage, tampering, missing payloads, exclusive creation and permanent documentation policy. Existing tests remain intact.

---

# v0.6.2 | PROJECT ATLAS

Compiled executables, portable packages, source archives, release notes and SHA-256 checksums are available through the repository's [GitHub Releases section](https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/releases).

Documentation distribution references follow the permanent owner compliance policy; historical measurements and published releases are unchanged.

PROJECT ATLAS adds bounded-memory QMF v1 artifact construction. It is a narrowly scoped engineering foundation, not a new compression algorithm or a large-model research result. Project Prism, GPU kernels, quantization mathematics, Q-Genesis, Q-Behavior and historical experiments are unchanged.

## Architecture and compatibility

The existing QmfV1Builder now shares its encoders between an in-memory payload store and an exclusively created disk payload store. Disk construction streams scalar encoding through a 64 KiB buffer and writes packed bytes in bounded chunks. Blob offsets, lengths and CRC-32 values remain identical. Shared latents are emitted once and referenced as before. The existing small-model builder and QMF v1 format remain available; no QMF v2 was introduced.

Q-Forge's path-to-file pipeline now uses the disk store by default for all existing strategies and calibration. It retains a tensor or cluster for the existing quantizer, rather than retaining the complete encoded model. The final header, deterministic JSON manifest, payload and trailer stream into an AEGIS sibling stage. Complete CRC-32 and SHA-256 are incremental. The stage is reopened through the existing file reader, checked against its full-file hash and every referenced blob CRC, then published only after cancellation and all backing source files (including the shard index) are rechecked.

## Independent resource controls

| Limit | Default | Scope |
|---|---:|---|
| Artifact file | 8 GiB | Complete serialized QMF file |
| Builder resident working memory | 256 MiB | Conservative manifest accounting plus bounded encoding/copy buffers |
| Temporary disk | 16 GiB | Combined owned payload scratch and final sibling stage, measured in logical bytes |
| Individual tensor allocation | 8 GiB | Decoded source tensor allocation and individual encoded blobs |
| Manifest | 16 MiB | Serialized manifest, independently bounded |

Use DiskBuildOptions and ArtifactLimits with forge_path_to_file_atomic_with_options, or the new morph flags: --scratch-dir, --max-artifact-bytes, --max-builder-memory-bytes, --max-temp-bytes, --max-tensor-bytes, --max-manifest-bytes and --overwrite. Values are explicit positive byte counts. Raising the artifact limit does not raise the memory limit. Existing reader defaults remain conservative; ArtifactLimits.reader_budget() enables explicit large-file metadata/streaming access.

Default publication refuses an existing destination. The --overwrite flag explicitly authorizes replacement, while source aliases remain forbidden. Scratch files are exclusively created and owned; cleanup never sweeps a directory. Free-space preflight runs at creation, periodically during payload writing, and before final staging. Preflight is advisory, not a reservation against other processes; actual I/O failures propagate. Temporary capacity must accommodate both the payload and final artifact at their peak overlap.

## Synthetic validation and measured builder storage

Regression coverage checks byte-for-byte parity across 17 transformation strategies, calibrated GPTQ parity, reader/operator compatibility, shared latent reuse, exact sizes/bpp/hashes, independent resource limits, integer overflow, exhausted scratch budgets, physical free-space preflight rejection, corrupt scratch data, malformed dimensions, metadata limits, cancellation during transformation and before publication, late shard hard-link aliases, source/index protection, failed publication and owned-file cleanup. A CLI integration test checks explicit limits and overwrite authorization. Existing tests are preserved.

| Synthetic encoded payload | Resident payload buffer | Encoding buffer | Conservative manifest/buffer accounting |
|---:|---:|---:|---:|
| 1,048,576 bytes | 0 bytes | 65,536 bytes | 151,280 bytes |
| 33,554,432 bytes | 0 bytes | 65,536 bytes | 151,728 bytes |

These are builder instrumentation measurements, not whole-process RSS measurements. The fixture holds eight tensors; only their lengths change. Borrowed fixture arrays, decoded tensors, operators, quantizer workspace and OS page cache are outside these builder storage counters. Validation results and CI links are recorded in HANDOFF.md.

## Remaining memory bottlenecks and limits

Individual quantizers still allocate dense tensors and workspace; RMQ can retain a cluster of dense matrices, and calibration profiles and reports occupy additional memory. The builder working-memory limit is conservative accounting for builder-owned state, not an operating-system RSS limiter. Some existing convenience readers and the CLI compare command still buffer a complete archive; use the file-backed reader with an explicit budget for large artifacts. Cancellation is cooperative between quantizer operations and within chunked encoding, copying and verification; a running numerical kernel is not preempted.

No additional pretrained models were downloaded, no deleted checkpoints were restored, no large real-model transformation was run, and no historical measurements were changed. **This assignment does not scientifically validate 14B, 27B or 32B model support.** Those experiments, sampled MAP-B optimization, resumable jobs, lattice methods and architecture extensions require separate authorization.

## Distribution

- Standalone Windows EXE (native GitHub Releases)
- Windows portable ZIP (native GitHub Releases)
- Linux x64 archive (native GitHub Releases)
- SHA256SUMS.txt (native GitHub Releases)

MIT licensing, historical releases and the permanent memorial dedication are preserved.

## Historical release notes (measurements preserved)



# v0.6.1 | PROJECT AEGIS

PROJECT AEGIS is a scoped correctness and artifact-safety release. QML remains experimental research software. Project Prism's graphical renderer, mathematical algorithms, supported Llama/Qwen2 architectures and CPU/GpuHybrid/GpuFull backends are preserved.

## Corrections

- Artifact publication exclusively creates randomized sibling staging files. Existing destinations require explicit overwrite authorization through `write_to_file_atomic_with_overwrite`; default Q-Forge refuses replacement. Authorized replacement uses platform atomic persistence without first deleting the old destination. Filesystem identity checks reject source hard-link aliases; destination symbolic links are rejected. Failed publication preserves existing artifacts.
- Untied `lm_head.weight` is mandatory in memory, lazy QMF loading and streaming BF16 execution. Loading errors propagate instead of substituting embedding weights. Streaming output projections validate dimensions and finite BF16 values. Explicitly tied models still reuse embeddings.
- QCAL2/QREF2 payloads use a versioned SHA-256 cache envelope with a 512 MiB file ceiling, checked lengths, bounded strings/counts/vectors, exact dimensions, finite values, duplicate-name rejection and trailing-data rejection.
- CLI provenance hashes all backing weight files, configuration, tokenizer, optional reference QMF, calibration/evaluation tokens, backend and reference/calibration modes. Reference caches also bind example labels and categories. Publication uses no-clobber staging and reports failures.
- Existing QCAL1/QREF1 files are preserved, marked unverified and rejected. Regenerate into a new output directory. Provenance-free legacy cache loading and saving APIs return explicit errors.
- The score is now `composite_numerical_fidelity_pct`: `100 × (0.5 × min(reference perplexity / candidate perplexity, 1) + 0.5 × top-1 agreement)`. It measures numerical fidelity, not retained intelligence or benchmark capability. Historical numerical results remain unchanged.

## Distribution

- Standalone Windows EXE (native GitHub Releases)
- Windows portable ZIP (native GitHub Releases)
- Linux x64 archive (native GitHub Releases)
- SHA256SUMS.txt (native GitHub Releases)

## Validation and limitations

Regression coverage includes failed/no-clobber publication, authorized replacement, hard-link aliases, distinct staging files, Unix symbolic links, missing untied projections in all three paths, corrupted lazy head payloads, cache round trips, provenance/dataset mismatches, malformed lengths, non-finite values and invalid dimensions. HANDOFF.md records actual checks and release verification.

Checksums detect corruption; they do not authenticate a malicious producer. Cache identity verification reads every backing weight byte once. Maximum cache decoding requires additional bounded memory for f64 values and collection overhead. Path-based publication assumes a user-controlled output directory; hostile concurrent replacement of ancestor directories is outside its guarantees. No additional models were downloaded, no new live-model measurements were performed and no subsequent milestone was started. MIT licensing and the permanent memorial dedication are preserved.

## Historical release notes (measurements preserved)

# Quantum Morph Laboratory v0.6.0 | PROJECT EVENT HORIZON Wave III

> *Don't just compress intelligence. Transform its representation.*

**Quantum Morph Laboratory `v0.6.0` (PROJECT EVENT HORIZON Wave III)** breaks the **8 GB consumer GPU ceiling** and the **exact `2.000 complete bits per parameter` barrier**: using a new **Layer-by-Layer Streaming BF16 Calibration & Exact Reference Engine** (`444.5 MiB` peak VRAM for `14.19 GiB` 7B checkpoints—scaling to `14B–32B`), **GPU-Resident Per-Head INT8 KV-Cache** (`~3.88×` smaller KV VRAM), and a **10th Persistent GPU WGSL Kernel (`MATVEC_VQ_WGSL`)**, QML transforms **4-shard `Qwen2.5-7B-Instruct` (`7.62B` params, `14.19 GiB` BF16)** into **`1.85 GiB` VRAM at pure 2-bit (`2.251 bpp`, `PPLx = 1.43×`, `65.7%` Top-1, `9.7 tok/s`)** and **`1.63 GiB` VRAM at exact `2.000 bpp` (`QMR-200_GPTQ`, `PPLx = 2.13×`, `52.6%` Top-1, `8.00×` smaller than BF16, `9.1 tok/s`)**—all in **100% safe Rust (`#![forbid(unsafe_code)]`)**, **zero Python**, **MIT Licensed**, atop the **PROJECT PRISM** native WGPU 3D scientific observatory.

> **Experimental Research Software Notice:** Quantum Morph Laboratory is active experimental scientific software—not a production inference server or commercial LLM runtime. Public binary releases let researchers and enthusiasts launch and explore the laboratory immediately without compiling from source, while preserving strict scientific honesty about experimental container formats (`QMF v0/v1`), sub-2-bit compression cliffs, negative controls, and known limitations. "Quantum-inspired" refers strictly to classical mathematics (spectral decompositions, tensor networks, Walsh–Hadamard incoherence, Grassmannian subspace geometry) and makes no claim of physical quantum computation.

---

## Historical release packages (`v0.6.0`)

| Platform | Package | Direct Download |
|---|---|---|
| **Windows 10/11 (x64)** | Standalone Native Desktop App (no installer, no terminal required) | `Quantum-Morph-Laboratory-v0.6.0-Windows-x64.exe` (native GitHub Releases) |
| **Windows 10/11 (x64)** | Portable Suite (`qml-desktop.exe` + `qml.exe` CLI + Docs + MIT License) | `Quantum-Morph-Laboratory-v0.6.0-Windows-x64-Portable.zip` (native GitHub Releases) |
| **Linux (x64)** | Portable Tarball (`qml-desktop` + `qml` CLI + Docs + MIT License) | `Quantum-Morph-Laboratory-v0.6.0-Linux-x64.tar.gz` (native GitHub Releases) |
| **All Platforms** | Cryptographic Checksums | `SHA256SUMS.txt` (native GitHub Releases) |

---

## Live Native WGPU Screenshots (PROJECT PRISM Observatory)

*Captured directly from the compiled Windows WGPU release binary running live on an NVIDIA GeForce RTX 4070 Laptop GPU (`157–187 FPS`, `2560×1440` & `1920×1080`).*

<p align="center">
  <img src="https://raw.githubusercontent.com/ShamelesAbyss/Quantum-Morph-Laboratory/v0.6.0/assets/screenshots/prism-command-center.png" alt="PROJECT PRISM Command Center — Computational Singularity (2560x1440 WGPU)" width="100%"/>
  <br/>
  <em><strong>Command Center — The Computational Singularity (2560×1440, 180 FPS):</strong> Interactive 3D orbital observatory core with clickable subsystem portals and real host telemetry.</em>
</p>

<table>
  <tr>
    <td width="50%" align="center">
      <img src="https://raw.githubusercontent.com/ShamelesAbyss/Quantum-Morph-Laboratory/v0.6.0/assets/screenshots/prism-qscope-anatomy.png" alt="Q-Scope 3D Neural Anatomy on real SmolLM2-135M" width="100%"/>
      <br/>
      <em><strong>Q-Scope 3D Neural Anatomy (Real SmolLM2-135M):</strong> 272 measured tensors across 30 transformer layers with 6 live visual modes, 32-bin histogram & SVD spectra.</em>
    </td>
    <td width="50%" align="center">
      <img src="https://raw.githubusercontent.com/ShamelesAbyss/Quantum-Morph-Laboratory/v0.6.0/assets/screenshots/prism-qentangle-constellation.png" alt="Q-Entangle 3D Latent Constellation on real SmolLM2-135M" width="100%"/>
      <br/>
      <em><strong>Q-Entangle Latent Constellation (Real SmolLM2-135M):</strong> 240 measured cross-layer Grassmannian subspace affinity pairs & 2D heatmap.</em>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="https://raw.githubusercontent.com/ShamelesAbyss/Quantum-Morph-Laboratory/v0.6.0/assets/screenshots/prism-qgenesis-crucible.png" alt="Q-Genesis 3D Evolutionary Crucible" width="100%"/>
      <br/>
      <em><strong>Q-Genesis Evolutionary Crucible:</strong> 3D objective space (BPP × Matvec Error × FLOPs) with recorded parent-child lineage & Pareto frontier.</em>
    </td>
    <td width="50%" align="center">
      <img src="https://raw.githubusercontent.com/ShamelesAbyss/Quantum-Morph-Laboratory/v0.6.0/assets/screenshots/prism-hardware-anatomy.png" alt="Hardware Observatory & PROJECT PRISM Graphics Controls" width="100%"/>
      <br/>
      <em><strong>Hardware Observatory & PRISM Controls:</strong> 3D CPU/WGPU schematic, 5 graphics presets, live FPS, Consumer VRAM Fit Matrix & WGSL compute self-tests.</em>
    </td>
  </tr>
</table>

---

## What's New in `v0.6.0` (PROJECT EVENT HORIZON Wave III)

### 1. Layer-by-Layer Streaming BF16 Calibration & Exact Reference Engine (`qml-runtime::streaming`)
- **Breaks the 8 GB VRAM Calibration Ceiling for `7B–32B` Models:** Streams single-file or multi-shard Safetensors checkpoints **one transformer layer at a time** (`SafetensorsSource::read_tensor_rows_f64` for exact distinct token embeddings + `read_tensor_bf16_bits` for zero-`f64` BF16 weight loading + `<= 32,768`-row chunked `lm_head` projection).
- **Measured Peak VRAM on `Qwen2.5-7B-Instruct` (`14.19 GiB` BF16, 4 shards):** Just **`444.5 MiB` peak VRAM** (`32.7×` smaller than full BF16 weights!) completing both 196-token Hessian calibration (`563.4 MiB` Hessians) AND exact BF16 reference logits across all 4 capability categories in **`196.8s`** on an 8 GB RTX 4070!
- **Compact Binary Disk Caching (`QCAL1` & `QREF1`):** `ModelCalibrationProfile::save_to_file`/`load_from_file` (`281.8 MiB` for 7B) and `ReferenceSuiteCache::save_to_file`/`load_from_file` (`101.5 MiB`) enable `< 1s` instant reuse across the entire `4.50 → 1.50 bpp` ladder; `PayloadBudget` raised to `8 GiB/tensor` and `64 GiB/total`.

### 2. GPU-Resident Per-Head INT8 KV-Cache in `GpuFullModel` (`~3.88×` Smaller KV VRAM)
- **2 New WGSL Shaders (`ROPE_AND_KV_APPEND_INT8_WGSL` & `GQA_ATTN_INT8_WGSL`):** Quantizes rotated K and V heads directly inside VRAM into packed 4× `i8`/word `u32` buffers + per-head `f32` scales with strictly uniform workgroup reductions, then computes online-softmax GQA directly from packed INT8 KV (`--kv-cache int8` in `qml generate` and `qml resonance-ladder`).
- **Verified Quality & Speed:** Automated GPU unit test proves `< 5e-2` max logit diff vs FP32 KV with `< 50%` KV VRAM (`3.88×` reduction at `head_dim=128`); live `Qwen2.5-7B` 2-bit generation runs at `7.86 tok/s` (`INT8 KV`) vs `7.80 tok/s` (`FP32 KV`).

### 3. 10th Persistent GPU WGSL Kernel (`MATVEC_VQ_WGSL`) & Activation-Weighted 2-Stage RVQ
- **Direct GPU Residual Vector Quantization (`qml-hardware` + `qml-runtime`):** Added `GpuMatrixKind::VectorQuant`, `MATVEC_VQ_WGSL`, and `WgpuMatvecEngine::upload_vector_quant`, wired into `GpuHybrid` and single-submission `GpuFull` (verified `< 1e-4` vs CPU on RTX 4070 — all 10 compressed operator formats now execute 100% natively in VRAM!).
- **Activation-Weighted 2-Stage RVQ (`fit_vq_calibrated`):** Added Hadamard-rotated activation-weighted k-means++ with 2-pass joint stage refinement (`rvq-200`, `rvq-175`, `rvq-150` CLI profiles).

### 4. Verified Stage D `Qwen2.5-7B-Instruct` Results (`exp-006` on 8 GB RTX 4070 — Breaking `2.000 bpp`!)
Measured live on Windows 11 x86_64 (Intel Core i9-14900HX, 8 GB NVIDIA GeForce RTX 4070 Laptop GPU, 4-shard `14.19 GiB` BF16 `Qwen/Qwen2.5-7B-Instruct`, `197/197` GPU ops, `0` CPU ops, GPU INT8 KV-cache; archived in [`experiments/exp-006-event-horizon-wave3-7b-sub2bit.toml`](https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/blob/v0.6.0/experiments/exp-006-event-horizon-wave3-7b-sub2bit.toml)):

| Profile | Exact BPP | Disk MiB (vs `14,525 MiB` BF16) | VRAM MiB | `GpuFull` Tok/s | PPLx | Mean KL | Top-1 | Numerical fidelity % | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`INT4_Q4_0_GPTQ`** | `4.501` | `4,086.5` (`3.55×`) | `3,795.1` | `6.8` | **`0.98×`** | **`0.077`** | **`90.9%`** | **`95.4%`** | **`OK`** |
| **`INT3_HADAMARD_GPTQ`** | **`3.251`** | **`2,951.8` (`4.92×`)** | **`2,741.5`** | `6.8` | **`1.07×`** | **`0.164`** | **`86.3%`** | **`89.7%`** | **`OK`** |
| **`INT2_HADAMARD_GPTQ`** | **`2.251`** | **`2,043.9` (`7.11×`)** | **`1,898.7` (`1.85 GiB`)** | **`9.7`** | **`1.43×`** | **`0.854`** | **`65.7%`** | **`67.8%`** | **`OK`** |
| **`QMR-200_GPTQ` (`MAP-B`)** | **`2.000`** | **`1,815.7` (`8.00×`!)** | **`1,670.4` (`1.63 GiB`)** | **`9.1`** | **`2.13×`** | **`1.633`** | **`52.6%`** | **`49.8%`** | **`OK`** (**2.000 bpp broken!**) |
| `QMR-175_GPTQ` (`MAP-B`) | `1.750` | `1,588.7` (`9.14×`) | `1,477.6` | `6.9` | `204.53×` | `6.403` | `8.0%` | `4.2%` | `CLIFF` *(honest sub-2-bit boundary)* |
| `TERNARY_HADAMARD_GPTQ` | `1.727` | `1,567.7` (`9.27×`) | `1,456.5` | `9.5` | `115.92×` | `5.948` | `6.3%` | `3.6%` | `CLIFF` *(honest sub-2-bit boundary)* |

- **Live 2-Bit & `2.000 bpp` Generation Quality (`Qwen2.5-7B-Instruct`):**
  - `INT2_HADAMARD_GPTQ` (`2.251 bpp`, `1.85 GiB` VRAM): *"Binary search is an efficient algorithm that repeatedly halves the search range to find a specific value in a sorted"* — plus fluent Rust slice-reversal code generation!
  - `QMR-200_GPTQ` (`2.000 bpp`, `1.63 GiB` VRAM — **`8.00×` smaller than BF16**): *"Binary search is a algorithm that divides a sorted list into smaller sublists."*
- **Honest GPU RVQ Negative Controls (`SmolLM2-360M`, 100% GPU-Resident `MATVEC_VQ_WGSL`):** `RVQ2_D8_G128_GPTQ` (`2.180 bpp`, `94.4 MiB`, `15.5 tok/s`: `KL = 9.865`, `PPLx = 16,167×`) and `RVQ2_D10_G128_GPTQ` (`1.790 bpp`, `77.5 MiB`, `15.5 tok/s`: `KL = 10.336`, `PPLx = 21,526×`) both trailed Cholesky-compensated `TERNARY_HADAMARD_GPTQ` (`1.738 bpp`, `KL = 5.397`, `PPLx = 161.98×`, `46.8 tok/s` with GPU INT8 KV-cache) and `INT2_HADAMARD_GPTQ` (`2.270 bpp`, `KL = 2.811`, `PPLx = 13.53×`), proving empirically that second-order Hessian compensation (`H⁻¹`) dominates uncompensated codebook geometry alone.

---

## Installation & Quick Start

### Windows (No Rust, Python, or Terminal Required)
1. **Fastest — Standalone Executable:** Download `Quantum-Morph-Laboratory-v0.6.0-Windows-x64.exe` (native GitHub Releases) and double-click it to launch the native desktop laboratory immediately.
2. **Full Portable Suite:** Download `Quantum-Morph-Laboratory-v0.6.0-Windows-x64-Portable.zip` (native GitHub Releases), extract it anywhere, and double-click `qml-desktop.exe` (or run `qml.exe --help` for the 15-command CLI, including `qml resonance-ladder --calibrate --kv-cache int8`).

### Linux (x86_64)
1. Download `Quantum-Morph-Laboratory-v0.6.0-Linux-x64.tar.gz` (native GitHub Releases).
2. Extract and launch:
   ```sh
   tar -xzf Quantum-Morph-Laboratory-v0.6.0-Linux-x64.tar.gz
   cd Quantum-Morph-Laboratory-v0.6.0-Linux-x64
   ./qml-desktop
   ```

---

## System Requirements

- **Operating System:** Windows 10/11 (64-bit x86_64) or Linux (x86_64 with X11/Wayland).
- **GPU (Recommended):** Any DirectX 12 or Vulkan 1.2+ hardware GPU for native WGPU 3D rendering and `GpuFull` single-submission compressed transformer execution (including `7B` models in `1.6–3.8 GiB` VRAM!). GPU-less systems automatically fall back to the 2.5D CPU renderer and Rayon multi-threaded CPU inference.
- **Memory:** 8 GB RAM minimum (16–32 GB RAM recommended for `3B–7B+` GPTQ transformation).
- **External Runtimes:** **None.** Zero Python, zero Node.js, zero CUDA toolkit installation required.

---

## SHA-256 Checksum Verification

Verify your download against `SHA256SUMS.txt` (native GitHub Releases):

- **Windows (PowerShell):**
  ```powershell
  Get-FileHash .\Quantum-Morph-Laboratory-v0.6.0-Windows-x64.exe -Algorithm SHA256
  ```
- **Linux:**
  ```sh
  sha256sum -c SHA256SUMS.txt --ignore-missing
  ```

---

## Known Limitations

- **Experimental Container Format:** `QMF v0/v1` are active research container formats and may evolve across future minor versions.
- **Sub-2-Bit (`<= 1.75 bpp`) Boundary:** Even at `7.62B` parameters, both uniform scalar ternary (`1.727 bpp`) and `QMR-175_GPTQ` (`1.750 bpp`) still cross into `CLIFF`; Hessian-compensated lattice/trellis quantization (QuIP#/QTIP-style E8 + block-128 GPTQ) and `14B–32B` scaling are targeted next.
- **Q-Forge `MAP-B` Pass 1 Screening Speed on `7B+`:** Profiling 8 full quantizers across 198 matrices during `MAP-B` Pass 1 currently takes ~15 minutes on `7.6B`; sampled-row screening for `14B–32B` models is planned for Wave IV.
- **Telemetry Honesty:** Safe cross-platform WGPU intentionally does not expose GPU die temperature, board power draw, or OS-wide VRAM usage; the laboratory never fabricates these values.
- **Windows SmartScreen:** Because this is an open-source MIT binary without a paid commercial code-signing certificate, Windows SmartScreen may display an "Unknown publisher" prompt on first launch; verify the SHA-256 checksum against `SHA256SUMS.txt` before running.

---

## Quality & Security Verification

- **License:** MIT ([LICENSE](https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/blob/main/LICENSE))
- **Rust CI (Windows & Ubuntu):** `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and all **88 automated tests** across **13 safe-Rust crates** (including all 18 WGSL GPU compute shaders, `MATVEC_VQ_WGSL` parity, GPU-resident INT8 KV-cache parity + VRAM reduction, Layer-by-Layer Streaming BF16 calibration parity, Cholesky GPTQ + Hadamard rotation proofs, GGUF K-quants, and PRISM multi-pass WGPU shaders) pass cleanly.
- **Dependency Policy (`cargo-deny 0.21.0`):** `advisories ok, bans ok, licenses ok, sources ok` — zero ignored advisories.

---

### In Loving Memory of Ashlan Haley Rapponotti

*June 21, 2003 – November 13, 2026*

For the beautiful woman who listened to my passions, believed in me, and made my world a happier place simply by being part of it.

Every creation, every discovery, and every milestone reached carries a piece of my heart dedicated to you.

**Forever loved. Forever missed. Forever remembered.** 💜
