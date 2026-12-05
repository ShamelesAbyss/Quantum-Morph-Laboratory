# Architecture

## Current Workspace (14 Safe Rust Crates)

```text
crates/
├── qml-core/      Validated dense matrices, SplitMix64 PRNG, one-sided Jacobi & HMT randomized SVD, spectral metrics, FIPS 180-4 SHA-256
├── qml-hardware/  CPU/SIMD/RAM telemetry, hardware-only WGPU compute, 10 compressed matvec WGSL shaders (incl. `MATVEC_VQ_WGSL`) + 8 `gpu_full.rs` shaders (incl. GPU INT8 KV-cache)
├── qml-model/     Bounded read-only single & multi-shard Safetensors (`SafetensorsSource`, direct row-seek & zero-f64 BF16 readers, 8 GiB/tensor) + GGUF v2/v3 incl. K-quants
├── qml-scope/     Q-Scope Neural Observatory: two-pass streaming moments, outliers, histograms, SVD spectra, cross-layer Grassmannian affinity
├── qml-quant/     Baselines, RMQ Shared-Basis/Core, MAP/MAP-B, Hadamard INT3/INT2/Ternary, RVQ (`fit_vq_calibrated`), ECHO, Blockwise Cholesky GPTQ (`gptq.rs`) & `QCAL1` disk cache
├── qml-format/    Experimental QMF v0 & multi-GB QMF v1: out-of-core QmfFileReader, atomic writer, Shared Latent Table, sub-3-bit ops, CRC-32 & SHA-256
├── qml-forge/     Q-Forge atomic single/multi-shard streaming pipeline (`forge_path_to_file_atomic`) with calibration GPTQ & RVQ, cancellation & verifier
├── qml-tokenizer/ Pure safe Rust Hugging Face tokenizer.json Byte-Level BPE tokenizer (SmolLM/Llama-3/Qwen2) with ChatML & stateful UTF-8 StreamingDecoder
├── qml-runtime/   Q-Core Llama/Qwen2 Transformer (`q/k/v` biases, FP32/FP64 & GPU INT8 KV-cache, `streaming.rs` <450 MiB VRAM 7B–32B calibration, `Cpu`, `GpuHybrid`, `GpuFull`)
├── qml-serve/     Q-Core local inference service, bounded loopback HTTP/SSE chat, health/models endpoints, 15-second keepalive and cancellation, plus bounded public Hugging Face search and SHA-pinned metadata inventory
├── qml-behavior/  Q-Behavior Mechanistic Observatory: hidden-state tracing, RSA, causal ablations, `ReferenceSuiteCache` (`QREF1` binary cache) & 4-category Capability Suite
├── qml-genesis/  Q-Genesis Extreme role/depth-stratified multi-objective NSGA-II evolution (incl. sub-3-bit & ECHO genes) + QMF v1 export
├── qml-cli/       `qml` laboratory CLI exposing 15 commands (incl. `--calibrate`, `--streaming-ref`, `--kv-cache int8`, `rvq-200/175/150`, sharded `morph` & `resonance-ladder`)
└── qml-desktop/   PROJECT PRISM native WGPU 3D desktop observatory and Q-Synapse Chat/Reasoning/Comparison workspace (7 PRISM WGSL shaders, HDR bloom, 11 existing views, `GpuFull` inference, VRAM Fit Matrix)
```

Every crate enforces `#![forbid(unsafe_code)]` via workspace lints. Zero Python dependencies exist anywhere in the normal, dev, or build dependency graph.

## End-to-End Data Flow

1. **Ingestion (`qml-model`):** Opens single `.safetensors`, multi-shard `model.safetensors.index.json` (`SafetensorsSource`, at most one shard open), or `.gguf` read-only, validates bounded headers (`<= 16 MiB`), supports direct row-seek (`read_tensor_rows_f64`) and zero-`f64` BF16 bit reads (`read_tensor_bf16_bits`), and decodes exact `F16`, `BF16`, `FP8`, `F32`, `F64`, `Q8_0`, `Q4_0`, `Q4_1`, and **GGUF K-quants (`Q2_K..Q6_K`)** under `PayloadBudget` ceilings (`8 GiB/tensor`, `64 GiB/total` default).
2. **Observatory (`qml-scope`):** Computes two-pass constant-memory streaming statistics, 2D singular-value spectra, transformer role classification, and cross-layer Grassmannian subspace affinity.
3. **Layer-by-Layer Streaming Calibration & Sub-3-Bit Compression (`qml-runtime::streaming` + `qml-quant::gptq`):** Streams `7B–32B` BF16 checkpoints **one transformer block at a time** (`< 450 MiB` peak VRAM on 7B) + `<= 32,768`-row chunked `lm_head` to record exact per-layer `input_rms`, `64×64` block-diagonal Hessians `H_b = (2/N) X_bᵀ X_b` (`QCAL1` binary cache), and exact BF16 reference logits (`QREF1` binary cache). `qml-quant::gptq` rotates covariances orthogonally (`Q H_b Qᵀ`), fits activation-weighted grids, and runs Rayon-parallelized Blockwise Cholesky GPTQ (`actorder` + adaptive shrinkage damping), calibrated ECHO, and calibrated RVQ (`fit_vq_calibrated`).
4. **Atomic Single & Sharded Transformation (`qml-forge` + `qml-format`):** `forge_path_to_file_atomic` streams single or sharded Safetensors checkpoints into deterministic QMF v1 containers via sibling temp files and atomic rename (`write_to_file_atomic`, source-output alias protection, zero duplicate full-file RAM buffer), with streaming CRC-32 + SHA-256 verification.
5. **Single-Submission Full GPU-Resident Execution + GPU INT8 KV-Cache (`qml-runtime` + `qml-hardware::gpu_full`):** Executes the complete Llama or Qwen2 transformer (`RMSNorm`, optional Qwen2 `q/k/v` biases, GPU bit-exact uniform-barrier `Hadamard FWHT`, `RoPE + FP32/INT8 KV-Append`, online-softmax `GQA Attention` over FP32 or packed INT8 KV, `SwiGLU`, residuals, and all **10 direct-compressed matvec shaders including `MATVEC_VQ_WGSL`**) inside a **single `wgpu::CommandEncoder` submission per token** (`QCoreBackend::GpuFull`). Declines software CPU WGPU emulators (`DeviceType::Cpu`) so GPU-less machines automatically use fast Rayon CPU.
6. **Mechanistic Interpretability & Capability Retention (`qml-behavior`):** Captures layerwise cosine/L2/RSA traces, executes reversible causal interventions, and evaluates compressed models against disk-cached `ReferenceSuiteCache` (`QREF1`) logits with zero reference VRAM contention.
7. **Evolutionary Discovery & PROJECT PRISM 3D Observatory (`qml-genesis` + `qml-desktop`):** Multi-objective NSGA-II representation discovery paired with the multi-pass WGPU 3D observatory (`Rgba16Float` HDR selective bloom, 3D ray picking, Consumer VRAM Fit Matrix).
8. **Local model chat service (`qml-serve` + `qml-desktop`):** The Q-Synapse workspace can search public Hub model identifiers and inspect a repository only at a full immutable commit SHA; this metadata-only stage transfers no weights and offers only safe root-level QMFs with an LFS SHA-256 for explicit verified import. It also selects local QMF/config/tokenizer sidecars, loads one model through Q-Core, and streams chat over explicit loopback HTTP/SSE. The Reasoning view separates only complete literal `<think>...</think>` spans from raw emitted text; storage, copy and export retain the unedited message, ordinary output falls back unchanged, and total metrics are tied to the source conversation. Synthetic tests cover marker parsing, while the preserved real QMR-200 `Hello!` output verifies only unchanged no-marker fallback; no real reasoning-marker emission or reasoning-specific metric is claimed. The Comparison view/runner accepts 2–8 local QMFs, requires equal declared model IDs and byte-identical config/tokenizer sidecars, hashes artifact/sidecar identities, records declared tensor representation counts, uses one shared request/backend and sequential residency, samples system available RAM, captures unedited responses/metrics, and exports create-new JSON reports. Its tiny QMF and cancellation tests are synthetic only; no real multi-artifact output is established, and source declarations are not authenticated. The API contract and discovery limits are in [`docs/QSYNAPSE_HF_DISCOVERY.md`](docs/QSYNAPSE_HF_DISCOVERY.md). Real QMR-200 in-process load/health/chat and detached-child health/streamed Chat/graceful shutdown after hidden-launcher exit are measured in [`docs/QSYNAPSE_HF_E2E.md`](docs/QSYNAPSE_HF_E2E.md). Graphical-window-close validation remains outstanding; Agent is informational.

Model loading is guarded to a single desktop residency: another load is blocked while a worker, loaded model/listener, or known standalone endpoint exists. The explicit unload control stops the owned in-process listener, drops the desktop service reference and clears model-specific context/tokenizer preview state; this is not a measured RAM/VRAM reclamation guarantee. A child started by the desktop can receive graceful shutdown, while an existing endpoint not owned by the desktop is disconnect-only and never receives an unsolicited `/shutdown` request. Real-artifact sequential switching and GUI-level validation remain open.

Q-Synapse accepts bounded UTF-8 text attachments from an explicit extension list (maximum four files, 256 KiB per file, 512 KiB combined, and 768 KiB per composed user message); invalid UTF-8, binary/control characters, and arbitrary PDF/OCR inputs are rejected. The user-controlled 0–63 prior-turn selector constructs only an outbound recent-history slice; it never deletes older persisted transcript entries. `qml-serve` exposes `count_chat_prompt_tokens` backed by the same normalized ChatML encoder used by inference, so prompt-token use and output reserve can be previewed exactly when the active local tokenizer and context ceiling are available. After standalone-child launch, a bounded tokenizer snapshot permits the same preview even though model weights are no longer resident in the desktop process.

## PROJECT ATLAS artifact construction

The in-memory and disk-backed QmfV1Builder stores share every encoder. Scalar encodings flush a fixed 64 KiB buffer; packed byte slices are written in bounded chunks. Only the manifest, uniqueness indexes and file/control state survive encoding. finish_disk releases uniqueness indexes and returns a DiskArtifact holding the manifest and owned scratch file. It never materializes the complete model payload as Vec<u8>.

Q-Forge's path publication defaults to disk mode. Existing in-memory APIs retain their behavior. Publication streams header, deterministic JSON manifest, payload and CRC trailer to an AEGIS sibling stage, incrementally computes CRC-32/SHA-256, reopens the stage with QmfFileReader, verifies complete-file and per-blob integrity without operator decoding, rechecks cancellation and every original shard/index, then performs authorized/no-clobber publication. The format remains QMF v1.

ArtifactLimits separates file bytes, builder resident accounting, combined temporary bytes, individual decoded tensor allocation and serialized manifest bytes. DiskBuildOptions selects scratch storage. ForgeControl is authoritative for forge cancellation; standalone disk builders use the options token. Individual tensor allocation is also clamped by PayloadBudget. ArtifactLimits.reader_budget() enables explicit large-file streaming while keeping default untrusted-input budgets.

Resident accounting conservatively reserves serialized manifest bytes × 16 for strings, nodes/capacities and temporary reader metadata, plus two 64 KiB I/O buffers. Reservations and serialized sizes use checked arithmetic and bounded counting writers. This is a builder-owned-state budget, not an OS RSS cap. Quantizer tensors, RMQ clusters, solver workspace, calibration and reports remain outside that accounting. Complete end-to-end bounded-memory quantization is not claimed.

Temporary usage is the logical payload plus final staged file at peak overlap, including when these occupy different volumes. Free space is checked before construction, periodically during encoding and before final staging; it is not reserved against concurrent writers. Actual I/O errors propagate. NamedTempFile guards clean up only owned files. Cancellation remains cooperative between numerical operations and during chunked encoding, copying and verification.

Synthetic tests cover 17 strategies and calibrated GPTQ byte equality, exact offsets/sizes/hashes, shared latents, malformed artifacts, resource failures, cancellation, source aliases, cleanup and 1 MiB/32 MiB builder storage instrumentation. No 14B/27B/32B scientific support claim follows.



## PROJECT AEGIS cache and publication contracts

QMF publication defaults to no replacement. Explicit authorized replacement uses safe sibling staging without destination deletion. Filesystem identities protect source aliases. QCAL2/QREF2 inside QMLCACHE2 envelopes bind CLI source/config/tokenizer/dataset identities and SHA-256 integrity. Legacy QCAL1/QREF1 files are unverified and require regeneration into a new output directory. The cache file budget is 512 MiB; decoded f64 payloads and collection overhead require additional bounded memory. Composite numerical fidelity is a perplexity/agreement score, not intelligence or benchmark capability.

## Safety and Resource Constraints

SENTINEL v0.6.4 admits only identified Llama/Qwen2 causal decoder configurations with supported SiLU, attention geometry, unscaled full-head RoPE and full attention. Unsupported active rotary/window/hybrid/normalization/bias layouts and unclassified configuration controls fail explicitly; known inactive metadata remains harmless. Family defaults, finite CPU/GPU constants and checked dimension/byte products are validated before loading. See [runtime admission](docs/RUNTIME_ADMISSION.md) for exact controls and limits.

Memory QMF, file-backed QMF and streaming BF16 share the optional attention-bias contract: missing directory entries remain absent; present q/k/v entries must have the exact vector rank, query/KV length and finite decoded values. Existing reader failures propagate with tensor context. Directories grow after successful layer loads rather than preallocating from an unbacked count. The AEGIS required untied lm_head behavior and all existing inference backends remain unchanged.

- `unsafe` is forbidden at workspace level (`Cargo.toml`).
- Imported model files are opened read-only and never modified; output writes use atomic staging with alias protection.
- All parsers bound header/manifest/file sizes and use checked integer arithmetic before allocation.
- CRC-32 verifies accidental corruption only; SHA-256 records source provenance and artifact integrity.
- QMF v0 and v1 remain experimental research formats and are not yet compatibility-stable.
