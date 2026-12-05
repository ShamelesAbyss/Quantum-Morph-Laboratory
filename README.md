<p align="center">
  <img src="assets/hero.svg" alt="Quantum Morph Laboratory — classical mathematics, native execution, reproducible research" width="100%"/>
</p>

<p align="center">
  <img src="assets/badges/version.svg" alt="Milestone version v0.7.0"/>
  <a href="https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/actions/workflows/ci.yml"><img src="https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/actions/workflows/ci.yml/badge.svg?branch=main" alt="Windows and Linux Rust CI"/></a>
  <img src="assets/badges/research.svg" alt="Experimental research • native Rust • MIT"/>
</p>

<h3 align="center"><em>Don't just compress intelligence. Transform its representation.</em></h3>

Quantum Morph Laboratory is an experimental, local-first scientific laboratory for representing and executing neural networks with less stored information. It combines native model inspection, conventional compression baselines, shared latent representations, direct compressed operators and a working graphical observatory.

**Quantum-inspired means classical mathematics.** QML does not perform physical quantum computation, represent an actual quantum state, or establish quantum advantage. Compression findings remain conditional on their fixtures, models, hardware and evaluation protocols.

## Software distribution

Compiled executables, portable packages, source archives, release notes and SHA-256 checksums are available through the repository's [GitHub Releases section](https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/releases).

Native Windows and Linux packages contain the real graphical laboratory and CLI. Operating the application does not require Rust, Python, a cloud account or a subscription. Source builds require a Rust toolchain. Software distribution occurs exclusively through native GitHub Releases.

**v0.7.0 — PROJECT NEXUS: The Independent Intelligence Ecosystem:** native GPU-accelerated local AI ecosystem in 100% safe Rust (`#![forbid(unsafe_code)]`, zero Python, MIT). Features warp-cooperative coalesced WGSL compressed inference (`12.65–14.01 tok/s` decode and `16.41 s` load on 14.8B `Qwen2.5-Coder-14B-Instruct` `QMR-200` in `3,219.8 MiB` VRAM on an 8 GB RTX 4070), persistent multi-turn GPU KV prefix reuse, concurrent loopback QML Serve (`127.0.0.1:11435`) with OpenAI (`/v1/*`) and Ollama (`/api/*`) APIs, a shared Q-Hub model registry across CLI/daemon/GUI (`qml serve`, `qml pull`, `qml import`, `qml list`, `qml run`), Experimental Agent Mode with strictly path-confined local tools (shell execution disabled), disk-backed sharded Desktop Q-Forge, and PRISM NEXUS 3D views (Singularity, Q-Hub Vault, Q-Synapse Chamber). See [PROJECT NEXUS validation](docs/PROJECT_NEXUS_VALIDATION.md), [implementation status](docs/QSYNAPSE_IMPLEMENTATION_STATUS.md), and [release notes](RELEASE_NOTES.md).

## A scientific instrument, not a compression claim

Our question is whether relationships between tensors can reduce complete representation cost while retaining useful model behavior. QML separates:

- **Implemented mechanisms:** executable Rust readers, operators, quantizers, runtime backends and observatory views.
- **Synthetic evidence:** deterministic matrix, serialization, resource and inference fixtures.
- **Recorded real-model evidence:** model-specific experiments with explicit precision, hardware and evaluation conditions.
- **Research hypotheses:** possible improvements that still require controlled comparisons and reproduction.

The repository preserves unfavorable results and sub-2-bit failure boundaries. A small reconstruction error, agreeable sample or composite score does not establish retained intelligence.

## Architecture — representations through execution

<img src="assets/continuum-architecture.svg" alt="Read-only model ingestion, transformation, disk-backed QMF construction, direct runtime execution and scientific observation" width="100%"/>

| Layer | Responsibility | Current boundary |
|---|---|---|
| Q-Scope / qml-model | Read-only Safetensors, shard indexes, GGUF inspection, tensor statistics and spectra | Format inspection is distinct from end-to-end architecture support |
| Q-Forge / qml-quant | Conventional baselines, RMQ, MAP, GPTQ, rotations, sparse and low-rank corrections | Quantizers still allocate dense tensor or cluster workspace |
| QMF v1 / qml-format | Typed operators, shared latents, bounded parsing, CRC-32 and artifact SHA-256 | Experimental format; default reader and resource limits remain explicit |
| Q-Core / qml-runtime | Llama-style and Qwen2 decoder inference over compressed operators | SENTINEL validates the [supported configuration subset and optional tensors](docs/RUNTIME_ADMISSION.md); scaled/hybrid or other architectures are rejected |
| Q-Synapse / qml-serve | Shared Q-Hub registry, concurrent loopback OpenAI/Ollama daemon (`:11435`), resumable HF importer, native Chat/Reasoning/Experimental Agent/Comparison | Verified live on RTX 4070 (`24.13 ms` concurrent `/health`, `66/181` KV prefix reuse, HTTP `401` auth guard); Agent tool reliability remains experimental |
| Q-Behavior / Q-Genesis | Numerical comparisons, traces, reversible interventions and representation search | Composite numerical fidelity is not a task benchmark |
| PROJECT PRISM / qml-desktop | Native WGPU 3D scientific observatory, Q-Hub Vault, Q-Synapse Chamber, adaptive inference GPU throttling, UI font scale & onboarding | Live RTX 4070 WGPU captures at 180–181 FPS; cross-platform graphics depend on host drivers |

The 14 Rust crates separate mathematical foundations, format handling, transformation, execution and visualization. See [architecture](ARCHITECTURE.md), [capability reassessment](docs/CAPABILITIES.md) and the [research index](research/prior-art-index.md).

## PROJECT NEXUS (`v0.7.0`) — Measured RTX 4070 Ecosystem Validation

| Runtime / Release | 14.77B Artifact | VRAM Weights | KV Cache | Load Time | Decode Speed | E2E Speed |
|---|---|---:|---|---:|---:|---:|
| `v0.6.5` Q-Synapse (CPU) | `qmr200.qmf` (`2.00 bpp`) | 0 MiB | FP64 | 505.93 s | 0.0268 tok/s | 0.0035 tok/s |
| `v0.6.5` Q-Core `GpuFull` | `qmr200.qmf` (`2.00 bpp`) | 3,219.8 MiB | INT8 | 54.70 s | ~2.1 tok/s | 1.55 tok/s (24 tok) |
| **`v0.7.0` NEXUS (`qml run`)** | **`qmr200.qmf` (`2.00 bpp`)** | **3,219.8 MiB** | **INT8** | **16.41 s** | **14.01 tok/s** | **4.56 tok/s (32 tok)** |
| **`v0.7.0` NEXUS (`qml serve`, SSE)** | **`qmr200.qmf` (`2.00 bpp`)** | **3,219.8 MiB** | **INT8** | **19.69 s** | **12.91 tok/s** | **7.92 tok/s (96 tok)** |
| **`v0.7.0` NEXUS (`qml serve`, `/v1/completions`)** | **`qmr200.qmf` (`2.00 bpp`)** | **3,219.8 MiB** | **INT8** | resident | **13.89 tok/s** | **8.32 tok/s (24 tok)** |

Live concurrent `GET /health` + `GET /status` probes completed in **24.13 ms** *while* 14.8B GPU streaming was active; Turn-2 multi-turn chat reused **66/181 prompt tokens** directly from the GPU KV cache; unauthenticated `POST /shutdown` was rejected with **HTTP 401**. Full unedited measurements and limitations are recorded in [PROJECT NEXUS validation](docs/PROJECT_NEXUS_VALIDATION.md) and [`rtx4070-e2e-validation.json`](experiments/nexus-v0.7.0/rtx4070-e2e-validation.json). Historical `v0.6.5` CPU baseline evidence remains preserved in [`raw-http-sse-response.txt`](experiments/qsynapse/2026-12-03-qmr200-cpu-http-e2e/raw-http-sse-response.txt) and [`run.json`](experiments/qsynapse/2026-12-05-qmr200-standalone-chat/run.json).

## Mathematical representation concepts

For a layer matrix, independent low-rank approximation uses **W ≈ AB**. RMQ shared-basis experiments use **W_l ≈ U_shared C_l V_sharedᵀ + R_l**; shared-core variants use **W_l ≈ A_l S_shared B_l + R_l**. Residuals, indices and shared structures are part of the representation cost.

MAP selects per-layer representations subject to a byte budget using explicit numerical objectives. Orthogonal Hadamard rotations redistribute coordinates before lossy quantization. Activation-aware blockwise Cholesky GPTQ uses calibration statistics to reduce layer-output error. These are classical numerical methods, with conventional baselines and documented assumptions—not a claim that every combination improves a real model.

Implemented experimental operators include FP16/BF16, groupwise INT8/INT4, packed INT3/INT2/ternary, vector quantization, low-rank factors, shared RMQ factors and ECHO corrections. CPU reference implementations remain the correctness baseline for optional GPU execution.

## QMF and bounded artifact construction

QMF v1 stores a header, deterministic JSON manifest, encoded payload blobs and whole-file CRC trailer. Blob references carry offsets, lengths and CRC-32 checks. Shared latent factors are stored once and reused by compatible operators. Artifact SHA-256 records integrity; it does not authenticate a malicious producer.

PROJECT ATLAS streams encoded payloads to owned temporary disk storage, then streams and verifies a final sibling stage before safe publication. Separate limits govern artifact bytes, builder-owned resident accounting, combined temporary disk, individual tensor allocation and manifest bytes. Explicit overwrite authorization never authorizes replacing a protected source model.

Synthetic eight-tensor fixtures grew payload from **1,048,576 to 33,554,432 bytes**, with **zero resident payload buffer**, a **65,536-byte encoding buffer**, and **151,280–151,728 bytes** of conservative manifest/buffer accounting. These are builder counters, **not process RSS**. Dense tensors, RMQ clusters, quantizer workspace, calibration, reports and OS caches remain additional memory costs.

No 14B, 27B or 32B support was scientifically validated by ATLAS.

## PROJECT PRISM NEXUS — the native laboratory

<img src="assets/screenshots/nexus-command-center.png" alt="PROJECT NEXUS v0.7.0 native WGPU Command Center — Computational Singularity on RTX 4070" width="100%"/>

<table>
<tr>
<td width="50%"><img src="assets/screenshots/nexus-qhub-vault.png" alt="PROJECT NEXUS 3D Q-Hub Crystalline Model Vault"/><p><strong>Q-Hub Crystalline Model Vault:</strong> registered local QMF bundles colored by compression tier; click any crystal to open in Q-Synapse.</p></td>
<td width="50%"><img src="assets/screenshots/nexus-qsynapse-workspace.png" alt="PROJECT NEXUS Q-Synapse Workspace with Harmonic Chamber and Q-Hub Registry"/><p><strong>Q-Synapse Intelligence Workspace:</strong> hardware GPU + INT8 KV defaults, shared Q-Hub registry, Chat/Reasoning/Experimental Agent/Comparison, and Minimal Focus mode.</p></td>
</tr>
<tr>
<td width="50%"><img src="assets/screenshots/prism-qscope-anatomy.png" alt="Q-Scope native tensor inspection"/><p><strong>Q-Scope:</strong> tensor anatomy and numerical inspection.</p></td>
<td width="50%"><img src="assets/screenshots/prism-qforge-morphogenesis.png" alt="Q-Forge native representation workspace"/><p><strong>Q-Forge:</strong> disk-backed sharded Safetensors transformation and compression work.</p></td>
</tr>
</table>

These are genuine committed native GPU captures of the compiled application on an RTX 4070 Laptop GPU (`180–181 FPS`), not mockups. Render-frame rates are distinct from language-model generation throughput; active token streaming automatically throttles UI repaints to yield GPU bandwidth to inference.

## Recorded pretrained-model results

### COLOSSUS — verified source, experiment in progress

Experiment [007](experiments/exp-007-project-colossus.toml) selects only
Qwen2.5-Coder-14B-Instruct. All six original BF16 shards match their official
SHA-256 identities at the pinned revision. Native metadata inspection counts
**14,770,033,664 parameters** and **29,540,133,960 shard-file bytes** (29.54 GB).
The native streamed BF16 reference completed in 1,148.6 seconds with a reported
525.0 MiB layer-weight GPU peak and a separately sampled 3.45 GiB process RAM
peak. These are scoped calibration/reference measurements, not compressed
inference memory or a measured BF16 coding-task baseline.
INT3 construction also completed: **6,003,510,569 bytes at 3.251725 complete
bits per parameter**, with full staged integrity verification and safe atomic
publication. **INT3 passed 11/14 fixed tasks**, with failures in run encoding,
graph-path weight and strict JSON-only formatting. Corrected aggregate generation
rate was **0.534 emitted tokens/s including prefill**. All outputs reached EOS.
The separate short numerical corpus measured 1.0104× perplexity and 85.6%
top-1 agreement; these do not establish retained coding capability.
INT2 and QMR-200 trials remain in progress. The fixed protocol separates
14 objective coding/reasoning/explanation/instruction tasks from 1,340 disjoint
calibration tokens and 125 teacher-forced numerical-reference predictions.
See the [research report](docs/PROJECT_COLOSSUS.md) and
[complete inputs and harness](docs/COLOSSUS_REPRODUCTION.md).
All [raw task outputs](docs/COLOSSUS_TASK_OUTPUTS.md), including failures,
are preserved for inspection. Fourteen custom tasks, a 1024-token tested context
and this measured latency do not establish a generally useful programming
assistant.

Original BF16 task generation is unmeasured after available-RAM preflight;
streaming BF16 numerical references do not substitute for that task
baseline. The published approximately 9 GB Ollama Q4_K_M size is a storage
comparator only, with no measured quality comparison. Model, cache and QMF
artifacts remain outside Git under the dedicated D: experiment tree. The small,
text-only exp-008 report and raw prompt outputs are tracked at the user's request.

Experiment [008](experiments/exp-008-real-world-prompt-comparison.toml) adds two exact everyday and strict-format prompts over the existing 14B INT3, INT2 and QMR-200 artifacts. See the [report](docs/REAL_WORLD_COMPRESSION_PROMPT_EXPERIMENT.md) and [machine-readable raw responses and token IDs](experiments/exp-008-real-world-prompt-comparison/results.json). The BF16 text-generation baseline was not run; all three compressed variants failed literal JSON-only formatting by emitting Markdown fences. This two-prompt sample is illustrative, not a broad benchmark.

### EXP-009 — smaller-model BF16 baseline and INT4

The original 14B BF16 checkpoint was not safely runnable at preflight (29.54 GB of checkpoint files versus 15.51 GB free RAM), so EXP-009 used pinned `Qwen/Qwen2.5-3B-Instruct` instead. With the exact EXP-008 prompts and tokenizer/template, a 768-token cap, and CPU inference, both the 3B BF16 baseline and calibrated INT4 completed one run per prompt. Both returned the requested JSON as an unfenced, valid object; this does **not** answer whether the distinct 14B BF16 model would fence it. INT3, INT2, QMR-200, QMR-175 and QMR-150 were skipped after the free-RAM calibration gate failed. See the [EXP-009 report](docs/EXP-009_ORIGINAL_MODEL_BASELINE.md), [machine-readable results and raw responses](experiments/exp-009-bf16-baseline/results/results.json), and [full copy-ready Reddit response](experiments/exp-009-bf16-baseline/REDDIT_RESPONSE.md). Qwen Research License: non-commercial use only unless separately licensed. EXP-008 remains unchanged and is not combined with these CPU/768-token measurements.

### Historical exp-006 — Qwen2.5-7B-Instruct

The following measurements are retained from [exp-006](experiments/exp-006-event-horizon-wave3-7b-sub2bit.toml), recorded for Qwen2.5-7B-Instruct on an i9-14900HX, RTX 4070 Laptop GPU (8 GB), Windows 11 and the specified short evaluation corpus. They were **not rerun during repository restoration**.

| Representation | Complete artifact bpp | Artifact MiB | Reported GPU weight VRAM MiB | Tokens/s | Perplexity ratio vs BF16 | Top-1 agreement |
|---|---:|---:|---:|---:|---:|---:|
| INT4 GPTQ | 4.501 | 4,086.5 | 3,795.1 | 6.8 | 0.98 | 90.9% |
| INT3 Hadamard GPTQ | 3.251 | 2,951.8 | 2,741.5 | 6.8 | 1.07 | 86.3% |
| INT2 Hadamard GPTQ | 2.251 | 2,043.9 | 1,898.7 | 9.7 | 1.43 | 65.7% |
| QMR-200 GPTQ | 2.000 | 1,815.7 | 1,670.4 | 9.1 | 2.13 | 52.6% |
| QMR-175 GPTQ | 1.750 | 1,588.7 | 1,477.6 | 6.9 | 204.53 | 8.0% |
| Ternary Hadamard GPTQ | 1.727 | 1,567.7 | 1,456.5 | 9.5 | 115.92 | 6.3% |

Complete bpp includes serialized container overhead. Reported weight VRAM is not a measurement of total OS/driver memory, KV-cache overhead or process peak. The recorded calibration peak of 444.5 MiB describes layer-streaming VRAM, not whole-process RAM. The two lowest-rate rows show severe degradation; they are preserved as negative results.

Historical token-rate values above remain verbatim. COLOSSUS identified prompt
tokens being included in the generation-rate numerator and a ladder field
mixing evaluation and generation rates. New generation rates count emitted
tokens over total call time including prefill; new evaluation rates are
reported separately. The old rates cannot be corrected without their original
timing records and must not be compared directly with the corrected metric.

The composite numerical fidelity score combines perplexity ratio and top-1 token agreement. It is not retained intelligence, an independent task benchmark or evidence of a power law. Independent reference-runtime comparisons and broader task-level validation remain important research work.

<img src="assets/benchmarks.svg" alt="Historical QML benchmark visualization; definitions and experimental context are retained in the experiment records" width="100%"/>

Earlier records remain in [exp-001](experiments/exp-001-rmq-map-qcore-baseline.toml), [exp-002](experiments/exp-002-smollm2-135m.toml), [exp-003](experiments/exp-003-smollm2-360m-gpu.toml), [exp-004](experiments/exp-004-event-horizon-sub3bit.toml) and [exp-005](experiments/exp-005-event-horizon-wave2-gptq-scaling.toml).

## Reproducible source workflow

Use a supported Rust toolchain; see [build instructions](BUILD.md) for dependencies and platform details.

    cargo fmt --all -- --check
    cargo clippy --workspace --all-targets -- -D warnings
    cargo test --workspace
    cargo build --workspace --release
    cargo deny check

    cargo run --release -p qml-desktop
    cargo run --release -p qml-cli -- --help
    cargo run --release -p qml-cli -- import ./qmr200.qmf --name my-model
    cargo run --release -p qml-cli -- list
    cargo run --release -p qml-cli -- run my-model --prompt "Explain binary search."
    cargo run --release -p qml-cli -- serve --port 11435 --model my-model
    cargo run --release -p qml-cli -- scope ./model.safetensors
    cargo run --release -p qml-cli -- morph ./model.safetensors --method qmr-200 --output ./model.qmf

Keep original model files immutable. Use only appropriately licensed checkpoints. Match the model's actual architecture, configuration and tokenizer; unsupported features must not be silently substituted. Record model/config/tokenizer hashes, prompts, seeds, precision, hardware and complete byte accounting when evaluating results.

## Current limits and research direction

- QMF formats and novel representation combinations remain experimental.
- Safetensors ingestion and supported GGUF inspection/codecs do not imply universal GGUF-to-runtime support.
- Dense tensor/cluster quantization and some convenience readers remain memory bottlenecks.
- GPU availability and backend parity depend on actual adapters and supported operations; CPU references remain essential.
- Cache provenance, corruption checks and explicit source protection are required.
- Estimates about consumer-hardware fit are not measured 27B/32B runtime or model-quality results.
- CONTINUUM prioritizes reproducible native reference comparisons and useful model behavior before larger-model or novel-quantizer claims.

See the [roadmap](ROADMAP.md), [novelty ledger](research/novelty-ledger.md), [research synthesis](research/prior-art-synthesis.md), [QMF v1 notes](research/qmf-experimental-v1.md), [handoff](HANDOFF.md), [agent rules](AGENTS.md), [distribution policy](docs/GITHUB_DISTRIBUTION_POLICY.md) and [MIT license](LICENSE).

### In Loving Memory of Ashlan Haley Rapponotti

*June 21, 2003 – November 13, 2026*

For the beautiful woman who listened to my passions, believed in me, and made my world a happier place simply by being part of it.

Every creation, every discovery, and every milestone reached carries a piece of my heart dedicated to you.

**Forever loved. Forever missed. Forever remembered.** 💜
