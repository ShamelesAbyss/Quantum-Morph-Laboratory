# Quantum Morph Laboratory: A Rust Toolchain for Sub-3-bit Post-Training Weight Compression on Consumer GPUs — Technical Manuscript Draft

**Status:** DRAFT skeleton for internal review. Not peer reviewed. Not a release note.
**Baseline:** `v0.9.1` (`43398d7`).
**Provenance rule:** Every quantitative result below is copied from a file already in this repository, and that file is named next to the number. No new experiments were run for this draft. Where a statement is a hypothesis, it is labelled **[hypothesis]**. Where QML follows published methods, those methods are cited. Nothing here claims novelty, state-of-the-art status, or any quantum advantage; "quantum-inspired" in QML means classical linear algebra only (`AGENTS.md`).
**Companion audit:** `research/CONVERGENCE_MATH_AUDIT.md` (implementation-level mathematics, weaknesses and proposed ablations).

---

## Abstract (draft)

We describe Quantum Morph Laboratory (QML), a Rust implementation of post-training weight-only compression for decoder language models, together with a bounded binary container (QMF v1) and a WGPU/Vulkan runtime targeting a single 8 GiB-class laptop GPU. The compression pipeline is built from established components:

- layer-wise second-order error compensation in the GPTQ/OBC family, restricted to block-diagonal Hessians;
- blockwise randomized Hadamard incoherence processing;
- asymmetric group INT2/INT3, packed ternary, and residual vector quantization;
- activation-scaled low-rank error correction;
- a greedy, byte-budgeted mixed-precision allocator ("QMR" profiles).

On the records in this repository, mixed-precision profiles near 2.0–2.25 complete bits per parameter (bpp) retain part of the reference task accuracy on 14B–24B dense models and an 8B-total/1B-active MoE model. Every recorded model of 8B parameters or fewer collapses at about 1.75 bpp. The evaluation suite has 12 tasks, which limits most pairwise comparisons to statistically inconclusive differences. We report these limits and the negative results alongside the positive ones.

---

## 1. Introduction

- Motivation: run 7B–24B open-weight models on one consumer laptop GPU (RTX 4070 Laptop, 7.76 GiB VRAM) by compressing weights below 3 bpp.
- Positioning (prior art, not claims): GPTQ ([arXiv:2210.17323](https://arxiv.org/abs/2210.17323)), AWQ ([arXiv:2306.00978](https://arxiv.org/abs/2306.00978)), QuIP/QuIP# ([arXiv:2307.13304](https://arxiv.org/abs/2307.13304), [arXiv:2402.04396](https://arxiv.org/abs/2402.04396)), AQLM ([arXiv:2401.06118](https://arxiv.org/abs/2401.06118)), QTIP ([arXiv:2406.11235](https://arxiv.org/abs/2406.11235)), SpQR ([arXiv:2306.03078](https://arxiv.org/abs/2306.03078)) and MoE-specific PTQ studies ([arXiv:2406.08155](https://arxiv.org/abs/2406.08155), [arXiv:2410.06270](https://arxiv.org/abs/2410.06270)).
- Contribution statement (engineering, to be finalized): an end-to-end Rust implementation with complete-byte accounting, bounded parsing, deterministic seeds, and a published ladder of measured artifacts, including failures.
- TODO: no claim of superiority over the above methods is possible yet. None were run on matched models, bytes and evaluation in this repository.

## 2. QMF v1 container

Source: `research/qmf-experimental-v1.md`, `crates/qml-format/src/v1.rs`.

- Layout: 32-byte header (magic `QMF\0`, version 1, little-endian flag, `manifest_len ≤ 16 MiB`, `payload_len`, zero reserved), then a canonical UTF-8 JSON manifest, contiguous payload blobs addressed by `(offset, len, crc32)`, and a whole-file CRC-32 trailer.
- Representations: dense f32/f16/bf16, INT8/INT4 groups, INT3/INT2 asymmetric groups with f16 scale+min, packed ternary (5 trits/byte), VQ/RVQ codebooks, low-rank error adapters (ECHO), RMQ shared latents.
- Safety: checked arithmetic, exact length match, duplicate-name rejection, bounded streaming reads.
- Editorial TODO: `research/qmf-experimental-v1.md` still states a total-size bound of 256 MiB, but the code default is `DEFAULT_QMF_V1_MAX_FILE_BYTES = 64 GiB` (`crates/qml-format/src/v1.rs:34`). The specification should be reconciled before the manuscript cites it.
- Complete bpp definition: \(8 \times\) total file bytes / parameter count, including scales, codebooks, adapters, FP32 one-dimensional tensors, manifest and CRC (`crates/qml-quant/src/lib.rs:67-72`; `experiments/exp-006-event-horizon-wave3-7b-sub2bit.toml`, `complete_byte_accounting`).

## 3. Quantization methodology

Full mathematics and code locations: `research/CONVERGENCE_MATH_AUDIT.md` §2.

### 3.1 Layer objective

Minimize \(\|WX-\widehat WX\|_F^2\) per linear layer, using Hessian blocks \(H_b = \tfrac{2}{N}X_bX_b^\top\) collected from the full-precision reference model. This is the GPTQ/OBC objective ([arXiv:2210.17323](https://arxiv.org/abs/2210.17323); [arXiv:2208.11580](https://arxiv.org/abs/2208.11580)).

### 3.2 Incoherence

Blockwise (64) randomized Hadamard with seeded Rademacher signs, following QuIP# ([arXiv:2402.04396](https://arxiv.org/abs/2402.04396)). Rotations are at block size 64 rather than full dimension (compare QuaRot, [arXiv:2404.00456](https://arxiv.org/abs/2404.00456)).

### 3.3 Error compensation

GPTQ column updates using the upper Cholesky factor of the damped inverse **within each 64-column Hessian block**, with per-block act-order and statically fitted groups. This is a block-diagonal approximation of GPTQ: there is no cross-block propagation. The manuscript must describe it this way, not as "GPTQ" without qualification.

### 3.4 Formats and effective bpp per tensor

| Format | Payload | Overhead | bpp at g = 128 |
|---|---|---|---:|
| INT3 asym | 3 | 32/g | 3.25 |
| INT2 asym | 2 | 32/g | 2.25 |
| Ternary (5 trits/byte) | 1.6 | 16/g | 1.725 |
| Q4_0 | 4 | 16/32 | 4.5 (g = 32) |
| VQ d8 K256 (1 stage, g64) | 1 | codebook + scales | 1.25 |

Ternary scale fitting follows TWN ([arXiv:1605.04711](https://arxiv.org/abs/1605.04711)). Sources: `crates/qml-quant/src/resonance.rs:768-1040`; `crates/qml-quant/src/gptq.rs`.

### 3.5 Error correction (ECHO)

Rank-8 INT8 SVD of the activation-scaled residual, which is the mechanism of LQER ([arXiv:2402.02446](https://arxiv.org/abs/2402.02446)) and ZeroQuant-V2 LoRC ([arXiv:2303.08302](https://arxiv.org/abs/2303.08302)).

### 3.6 Mixed-precision allocation (QMR profiles)

Per-tensor candidate profiling, role/importance priors, per-profile priority floors, then greedy marginal error reduction per byte under a total byte budget (`crates/qml-quant/src/resonance.rs:2215-2490`). Related work: HAWQ ([arXiv:1905.03696](https://arxiv.org/abs/1905.03696)), HAWQ-V2 ([arXiv:1911.03852](https://arxiv.org/abs/1911.03852)), OWQ ([arXiv:2306.02272](https://arxiv.org/abs/2306.02272)). The constants and floors are QML engineering choices without ablations so far.

### 3.7 Protected tensors

MoE routers and recurrent/conv control tensors are classified by name and kept in full precision (`crates/qml-scope/src/lib.rs:102-145`; `crates/qml-forge/src/lib.rs:973-995`).

## 4. Calibration

- Corpus: the ladder CLI uses six built-in English sentences (`crates/qml-cli/src/main.rs:2763-2770`). Recorded runs report 196 streaming calibration tokens for Qwen2.5-7B (`experiments/exp-006-event-horizon-wave3-7b-sub2bit.toml`) and 1,340 tokens over 17 passages for the 14B COLOSSUS run (`experiments/exp-007-project-colossus.toml`). For comparison, GPTQ used 128 × 2048-token C4 segments ([arXiv:2210.17323](https://arxiv.org/abs/2210.17323)).
- Statistics are collected from the reference (unquantized) forward pass, not sequentially from already-quantized layers.
- MoE: expert `w2` statistics come from routed tokens without router-weight scaling, and expert `w1/w3` reuse the all-token MLP-input statistics. Experts with no routed calibration tokens fall back to round-to-nearest (audit Finding 5).
- Damping: 1 % of the block mean diagonal, raised by a sample-size shrinkage term, with a retry schedule (audit §2.2).

## 5. Runtime

Sources: `docs/CHIMERA_ARCHITECTURE.md`, `docs/RUNTIME_ADMISSION.md`, `docs/TITAN_LEDGER.md`.

- WGPU (Vulkan) kernels operate directly on packed formats, using split-resident CPU/GPU layer placement when weights exceed VRAM, and an INT8 KV cache.
- Admission is an explicit configuration contract that rejects unsupported architectures and RoPE variants instead of guessing (`docs/RUNTIME_ADMISSION.md`).
- MoE: an LRU GPU expert cache. Recorded hit rates on LFM2.5-8B-A1B are 99.74 % (INT3) and 99.77 % (QMR-225) (`docs/CHIMERA_LEDGER.md`).

## 6. Hardware constraints

All recorded results use one laptop: Intel Core i9-14900HX, 32 GB RAM, NVIDIA GeForce RTX 4070 Laptop GPU (7.76 GiB VRAM, Vulkan) (`experiments/titan-v0.8.0/mistral-24b-benchmarks.json`, `hardware`). The 8B MoE BF16 reference ran under a 5.11 GiB expert-cache cap (`docs/CHIMERA_LEDGER.md`). Throughput numbers are therefore single-machine and include split-residency effects. For example, Mistral-24B INT3 ran at 0.39 tok/s split-resident, while QMR-225 ran at 6.80 tok/s fully GPU-resident (`experiments/titan-v0.8.0/mistral-24b-benchmarks.json`). These differences reflect memory residency, not kernel efficiency.

## 7. Experimental methodology

- Task suite: `titan-suite-v1`, n = 12 prompts with automatic pass/fail checks (`docs/TITAN_LEDGER.md`). LFM runs also report `chimera-suite-v1`.
- Distribution metrics: perplexity ratio, mean KL, top-1 agreement and cosine against the reference. On LFM2.5-8B-A1B these come from 57 next-token predictions (audit §4).
- Baselines: the published reference precision (BF16) and one conventional INT3-Hadamard-GPTQ artifact per model.
- Reporting obligations (from `AGENTS.md`): hardware, suite, n, units and limitations accompany every table.
- **Required before submission [hypothesis-free requirement]:** confidence intervals on all accuracies, paired tests on per-item outcomes, ≥ 50k-token held-out perplexity, and at least one external baseline (e.g. AutoGPTQ or AQLM) at matched bytes.

## 8. Results (recorded numbers only)

### 8.1 Dense 7B — distribution metrics

Source: `experiments/exp-006-event-horizon-wave3-7b-sub2bit.toml` (Qwen2.5-7B-Instruct).

| Format | Complete bpp | PPL ratio | Top-1 agreement | Status |
|---|---:|---:|---:|---|
| Q4_0 GPTQ | 4.501 | 0.98 | 90.9 % | — |
| INT3-Hadamard GPTQ | 3.251 | 1.07 | 86.3 % | — |
| INT2-Hadamard GPTQ | 2.251 | 1.43 | 65.7 % | — |
| QMR-200 GPTQ | 2.000 | 2.13 | 52.6 % | — |
| QMR-175 GPTQ | 1.750 | 204.53 | 8.0 % | CLIFF |
| Ternary-Hadamard GPTQ | 1.727 | 115.92 | 6.3 % | CLIFF |

### 8.2 Dense 14B — task accuracy curve

Source: `docs/TITAN_LEDGER.md` §6; `experiments/titan-v0.8.0/wgsl-accel-and-14b-curve.json` (Qwen2.5-Coder-14B, `titan-suite-v1`, n = 12, RTX 4070 Laptop).

| Format | Complete bpp | Pass | 95 % CI (Clopper–Pearson)¹ | Decode tok/s |
|---|---:|---:|---|---:|
| INT3 | 3.252 | 11/12 | [0.615, 0.998] | 4.22 |
| INT2 | 2.252 | 11/12 | [0.615, 0.998] | 8.20 |
| QMR-200 | 2.000 | 10/12 | [0.516, 0.979] | 13.85 |
| QMR-190 | 1.900 | 9/12 | [0.428, 0.945] | 13.30 |
| QMR-175-v2 | 1.750 | 9/12 | [0.428, 0.945] | 14.49 |
| Ternary | 1.727 | 7/12 | [0.277, 0.848] | 15.90 |

¹ Intervals computed for this draft from the recorded counts; they are not in the source file.

### 8.3 Dense 24B

Source: `experiments/titan-v0.8.0/mistral-24b-benchmarks.json` (Mistral-Small-24B-Instruct-2501).

| Format | Complete bpp | Pass | Mean rel. Frobenius | tok/s |
|---|---:|---:|---:|---:|
| INT3 | 3.251 | 10/12 | 0.1809 | 0.39 (split) |
| QMR-275 | 2.750 | 9/12 | 0.2376 | 0.73 |
| QMR-225 | 2.250 | 3/12 | 0.3263 | 6.80 (full GPU) |
| INT2 | 2.251 | 1/12 | 0.3368 | — (5 loops) |

### 8.4 MoE 8B-A1B and small hybrid models

Sources: `docs/CHIMERA_LEDGER.md`; `experiments/chimera-v0.9.0/benchmarks/lfm2.5-8b-a1b-ladder.json`.

| Model | Format | bpp | Pass | PPL ratio | Notes |
|---|---|---:|---:|---:|---|
| LFM2.5-8B-A1B | BF16 | 16.001 | 11/12 | 1.000 | 0 loops |
| LFM2.5-8B-A1B | INT3 | 3.254 | 7/12 | 1.031 | 2 loops, 6.47 tok/s |
| LFM2.5-8B-A1B | QMR-225 | 2.250 | 7/12 | 1.692 | 1 loop, 5.21 tok/s |
| LFM2.5-8B-A1B | QMR-175-v2 | 1.750 | — | 35.59 | collapsed, withheld |
| LFM3-1.7B | BF16 / INT3 / QMR-275 / QMR-250 | 16 / 3.259 / 2.75 / 2.5 | 9 / 5 / 3 / 2 of 12 | 1 / 1.293 / 1.978 / 3.231 | QMR-225 and QMR-200-v2 0/12, withheld |
| LFM2.5-350M | BF16 / INT3 / QMR-300 / QMR-275 | 16 / 3.256 / 3.0 / 2.75 | 6 / 1 / 0 / 0 of 12 | 1 / 2.060 / 3.197 / 1.226 | — |

## 9. Negative results (recorded)

- **Collapse at ~1.75 bpp at ≤ 8B parameters.** This holds for uniform ternary and for QMR-175 on Qwen2.5-7B (`experiments/exp-006-event-horizon-wave3-7b-sub2bit.toml`) and for QMR-175-v2 on LFM2.5-8B-A1B (`experiments/chimera-v0.9.0/benchmarks/lfm2.5-8b-a1b-ladder.json`).
- **Uncompensated residual VQ.** It was far worse than Hessian-compensated ternary at similar or higher bpp on SmolLM2-360M: RVQ2 d8 at 2.180 bpp gave KL 9.865, versus ternary-GPTQ at 1.738 bpp with KL 5.397 (`experiments/exp-006-event-horizon-wave3-7b-sub2bit.toml`, `gpu_vq_negative_controls`).
- **QMR-200-v2 on 14B.** Two attempts each scored 9/12, not improving on QMR-200's 10/12 (`experiments/titan-v0.8.0/qmr200-v2-vs-baselines.json`).
- **INT2 on Mistral-24B.** It scored 1/12 with 5 repetition loops (`experiments/titan-v0.8.0/mistral-24b-benchmarks.json`).

**[hypothesis]** The 8B MoE collapse follows from the QMR-175-v2 budget leaving ≤ ≈ 26 MB above uniform ternary, combined with the tied-embedding head receiving the embedding floor. Explanation and test: audit §6.3 and P4.

## 10. Limitations

- n = 12 task suite. Most adjacent-rung differences are not significant (e.g. 9/12 vs 7/12, Fisher exact p = 0.67; audit §4).
- Distribution metrics on the MoE model rest on 57 tokens.
- Calibration uses hundreds to ~1.3k tokens.
- The block-diagonal Hessian departs from published GPTQ.
- All results come from one hardware configuration.
- There are no external baselines at matched bytes.
- Hand-tuned allocator constants.
- One known Hessian tail-block defect affects layers whose input width is not a multiple of 64. It is believed not to affect recorded models (audit §5).

## 11. Reproducibility

- Pinned source revisions and SHA-256 artifact hashes are recorded in the ledgers (e.g. `experiments/titan-v0.8.0/mistral-24b-benchmarks.json`; `docs/CHIMERA_LEDGER.md`).
- Deterministic seeds govern Hadamard signs, probes and VQ sampling.
- Reproduction guides: `docs/COLOSSUS_REPRODUCTION.md`; `docs/RELEASE_PROTOCOL.md`.
- Validation gate: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` (`AGENTS.md`).
- TODO: version and hash the calibration corpus, and record per-tensor allocation plans for every published QMR artifact. The QMR-175-v2 8B plan is not in the repository.

## 12. References

All arXiv identifiers and titles were checked against the arXiv API on 2026-12-08. The complete table is in `research/CONVERGENCE_MATH_AUDIT.md` §8.

1. Frantar, Ashkboos, Hoefler, Alistarh. GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers. [arXiv:2210.17323](https://arxiv.org/abs/2210.17323)
2. Frantar, Singh, Alistarh. Optimal Brain Compression: A Framework for Accurate Post-Training Quantization and Pruning. [arXiv:2208.11580](https://arxiv.org/abs/2208.11580)
3. AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration. [arXiv:2306.00978](https://arxiv.org/abs/2306.00978)
4. QuIP: 2-Bit Quantization of Large Language Models With Guarantees. [arXiv:2307.13304](https://arxiv.org/abs/2307.13304)
5. QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks. [arXiv:2402.04396](https://arxiv.org/abs/2402.04396)
6. QTIP: Quantization with Trellises and Incoherence Processing. [arXiv:2406.11235](https://arxiv.org/abs/2406.11235)
7. Extreme Compression of Large Language Models via Additive Quantization. [arXiv:2401.06118](https://arxiv.org/abs/2401.06118)
8. GPTVQ: The Blessing of Dimensionality for LLM Quantization. [arXiv:2402.15319](https://arxiv.org/abs/2402.15319)
9. SpQR: A Sparse-Quantized Representation for Near-Lossless LLM Weight Compression. [arXiv:2306.03078](https://arxiv.org/abs/2306.03078)
10. SqueezeLLM: Dense-and-Sparse Quantization. [arXiv:2306.07629](https://arxiv.org/abs/2306.07629)
11. OWQ: Outlier-Aware Weight Quantization for Efficient Fine-Tuning and Inference of Large Language Models. [arXiv:2306.02272](https://arxiv.org/abs/2306.02272)
12. HAWQ: Hessian AWare Quantization of Neural Networks with Mixed-Precision. [arXiv:1905.03696](https://arxiv.org/abs/1905.03696)
13. HAWQ-V2: Hessian Aware trace-Weighted Quantization of Neural Networks. [arXiv:1911.03852](https://arxiv.org/abs/1911.03852)
14. LQER: Low-Rank Quantization Error Reconstruction for LLMs. [arXiv:2402.02446](https://arxiv.org/abs/2402.02446)
15. ZeroQuant-V2: Exploring Post-training Quantization in LLMs from Comprehensive Study to Low Rank Compensation. [arXiv:2303.08302](https://arxiv.org/abs/2303.08302)
16. EoRA: Fine-tuning-free Compensation for Compressed LLM with Eigenspace Low-Rank Approximation. [arXiv:2410.21271](https://arxiv.org/abs/2410.21271)
17. QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs. [arXiv:2404.00456](https://arxiv.org/abs/2404.00456)
18. Ternary Weight Networks. [arXiv:1605.04711](https://arxiv.org/abs/1605.04711)
19. QMoE: Practical Sub-1-Bit Compression of Trillion-Parameter Models. [arXiv:2310.16795](https://arxiv.org/abs/2310.16795)
20. QuantMoE-Bench: Examining Post-Training Quantization for Mixture-of-Experts. [arXiv:2406.08155](https://arxiv.org/abs/2406.08155)
21. Mixture Compressor for Mixture-of-Experts LLMs Gains More. [arXiv:2410.06270](https://arxiv.org/abs/2410.06270)
