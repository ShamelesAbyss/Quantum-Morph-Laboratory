# VELOCITY — GPTQ Hessian block size and cross-block compensation (synthetic, controlled)

**Status:** Research experiment on synthetic matrices only. These are **not** model results and imply nothing about perplexity, KL or task accuracy.
**Baseline:** `v0.10.0` (`41a9008`). **Code:** `crates/qml-quant/src/gptq.rs`.
**Follows up:** `research/CONVERGENCE_MATH_AUDIT.md` Finding 1, §6.2 and proposal P2.

## 1. Question

QML's GPTQ stores the layer Hessian as independent `bs × bs` diagonal blocks (`bs = DEFAULT_HESSIAN_BLOCK_SIZE = 64`) and compensates quantization error only inside each block. Published GPTQ (arXiv:2210.17323) compensates across all later columns using the full Hessian. With `bs = cols`, QML's per-block solver is a full-Hessian GPTQ with global act-order. The two differ only in compute scheduling, because GPTQ's B = 128 lazy batching does not change the result. The experiment asks three questions:

1. Does a larger block lower the held-out activation error E‖(W − Ŵ)x‖² for INT3 and INT4 GPTQ, with and without Hadamard?
2. What does it cost in calibration memory and wall-clock time?
3. When does it *not* help?

## 2. What changed in code

Nothing changed in production behaviour. `DEFAULT_HESSIAN_BLOCK_SIZE` stays 64, and every runtime/streaming/CLI collector still passes it explicitly. The changes are additive:

- `MAX_HESSIAN_BLOCK_SIZE = 4096`, the same bound the calibration-cache validator already enforces.
- `hessian_storage_bytes(cols, bs) -> Option<u64>` is the checked, exact f64 in-RAM size \(8\,(\lfloor c/b\rfloor b^2 + (c \bmod b)^2)\). On-disk QCAL caches store f32, which is half of this.
- `validate_research_hessian_block_size(bs, hadamard)` rejects `0`, values above 4096, and, when Hadamard is enabled, block sizes that are not a multiple of the Hadamard block. Without that check no exact local rotation exists (`rotate_hessian_segment_hadamard` returns `None`).
- `LayerCalibrationAccumulator::with_research_block_size(name, cols, bs, hadamard)` is an explicit research constructor that validates first. `LayerCalibrationAccumulator::block_size()` is a new accessor.

The quantizers were already block-size generic: they read `stats.block_size`. The packed output format and byte count do not depend on the block size, which is calibration-only. A test asserts identical `storage_breakdown().total_bytes()`.

## 3. Method

- **Weights:** `W ∈ ℝ^{64×512}`, i.i.d. N(0, 0.25²), `DeterministicRng` seed `s ∈ {11, 12, 13}`.
- **Activations, in-distribution:** a single call to the existing test helper `correlated_activation_samples(512, n_cal + 512, 1000 + s)` produces a rank-8 latent plus N(0, 0.15²) noise, with ×10 outlier channels at `c % 19 == 0`. The first `n_cal` draws are used for calibration and the remaining 512 are **held-out** test draws. They are disjoint samples from the same distribution. The helper draws its latent basis from the seed, so two different seeds give two different distributions. The split is therefore taken from one call.
- **Distribution shift:** calibration uses seed `1000 + s` and evaluation uses seed `5000 + s`, so the two sets have different latent bases. I believe this is the setting behind the audit's §6.2 numbers ("separate calibration and test draws").
- **Negative control:** i.i.d. N(0, 1) activations (seed `9000 + s`), for which the true \(H \propto I\).
- **Formats:**
  - INT3 asymmetric g = 64 (`quantize_int3_gptq`), without Hadamard and with `HadamardSpec(64, 0x5EED_0064)`.
  - INT4 symmetric Q4_0 g = 32 (`quantize_int4_sym_gptq`). This entry point has no Hadamard option, so INT4 + Hadamard was **not** measured.
  - Damping 0.01. The built-in sample shrinkage `0.08 · len / N` raises damping for large blocks at small N. At N = 512 and bs = 512 the damping is 0.08, compared with 0.01 at bs = 64. This confound works *against* large blocks.
- **Block sizes:** 64 (production), 128, 256, 512 (= full H).
- **Metric:** mean over seeds of the relative output error \(E\|(W-\hat W)x\|^2 / E\|Wx\|^2\) on the test draws. The percentage is relative to bs = 64, and "k/3" is the number of seeds on which the block beat bs = 64. RTN is the weight-only quantizer with the same grid.
- **Reproduce:** `cargo test -p qml-quant --release -- --ignored --nocapture gptq_block_size_experiment`. Error values are bit-for-bit deterministic. I ran it twice and the error values were identical; only the timings vary.
- **Hardware:** 4-vCPU Intel Xeon @ 2.90 GHz cloud sandbox, CPU only, release build.

## 4. Results

### 4.1 In-distribution held-out error (relative E‖ΔWx‖²)

n_cal = 512

| format | RTN | bs 64 | bs 128 | bs 256 | bs 512 (full) |
|---|---:|---:|---:|---:|---:|
| INT3 | 0.02841 | 0.00057 | 0.00039 (−31.7 %, 3/3) | 0.00032 (−43.7 %, 3/3) | 0.00029 (−48.9 %, 3/3) |
| INT3 + Hadamard | 0.02668 | 0.00100 | 0.00055 (−45.2 %, 3/3) | 0.00039 (−61.4 %, 3/3) | 0.00033 (−67.3 %, 3/3) |
| INT4 (Q4_0) | 0.00848 | 0.00015 | 0.00010 (−30.8 %, 3/3) | 0.00009 (−42.1 %, 3/3) | 0.00008 (−47.1 %, 3/3) |

n_cal = 4096

| format | RTN | bs 64 | bs 128 | bs 256 | bs 512 (full) |
|---|---:|---:|---:|---:|---:|
| INT3 | 0.02856 | 0.00057 | 0.00036 (−36.1 %, 3/3) | 0.00028 (−51.3 %, 3/3) | 0.00024 (−57.1 %, 3/3) |
| INT3 + Hadamard | 0.02696 | 0.00109 | 0.00052 (−52.2 %, 3/3) | 0.00031 (−71.3 %, 3/3) | 0.00022 (−79.5 %, 3/3) |
| INT4 (Q4_0) | 0.00855 | 0.00015 | 0.00010 (−32.1 %, 3/3) | 0.00007 (−49.1 %, 3/3) | 0.00006 (−56.4 %, 3/3) |

The fixture is nearly rank 8 (latent dimension 8, noise σ 0.15). GPTQ can therefore push almost all quantization error into the low-energy subspace, which is why GPTQ beats RTN by about 50× here. Treat these percentages as an upper-bound illustration of the mechanism, not as an expected gain on real activations.

### 4.2 Distribution shift (calibrate on one basis, test on another; n_cal = 4096)

| format | RTN | bs 64 | bs 128 | bs 256 | bs 512 (full) |
|---|---:|---:|---:|---:|---:|
| INT3 | 0.02739 | 0.01602 | 0.01443 (−9.9 %) | 0.01360 (−15.1 %) | 0.01261 (−21.3 %) |
| INT3 + Hadamard | 0.02883 | 0.01150 | 0.01021 (−11.2 %) | 0.00947 (−17.7 %) | 0.00812 (−29.4 %) |
| INT4 (Q4_0) | 0.00920 | 0.00435 | 0.00363 (−16.6 %) | 0.00338 (−22.3 %) | 0.00337 (−22.5 %) |

This setting is closest to the audit's §6.2. That table used INT3 g64 on 256 columns and measured −13 % at full H versus 64. The gains here are the same order of magnitude, which reproduces the audit's qualitative finding. Under shift the gain shrinks a lot compared with §4.1, but it stays monotone in block size for all three formats.

### 4.3 Negative control: i.i.d. activations (true H ∝ I; n_cal = 4096)

| format | RTN | bs 64 | bs 128 | bs 256 | bs 512 (full) |
|---|---:|---:|---:|---:|---:|
| INT3 | 0.02830 | 0.02889 | 0.02918 (+1.0 %) | 0.02955 (+2.3 %) | 0.03054 (+5.7 %) |
| INT3 + Hadamard | 0.02827 | 0.02873 | 0.02901 (+1.0 %) | 0.02932 (+2.1 %) | 0.03025 (+5.3 %) |
| INT4 (Q4_0) | 0.00936 | 0.00732 | 0.00738 (+0.8 %) | 0.00746 (+1.9 %) | 0.00767 (+4.8 %) |

**Negative results.**

1. With no cross-column correlation, larger blocks are slightly *worse*. The extra off-diagonal entries are pure sampling noise (≈ N/cols = 8 samples per dimension at bs = 512), and GPTQ compensates along those spurious directions. The gain from larger blocks therefore depends on real cross-block correlation, and it needs enough calibration tokens to estimate that correlation.
2. On i.i.d. activations, INT3 GPTQ is already about 2 % worse than RTN at bs = 64 (0.02889 vs 0.02830). INT4 is not. I did not investigate this here; a likely cause is the interaction between the weighted affine group refit and GPTQ updates on a near-flat Hessian. It is recorded as an open item.
3. In §4.1, INT3 + Hadamard at bs = 64 is *worse* than INT3 without Hadamard (0.00100 vs 0.00057). Larger blocks remove that penalty, and at bs = 512 Hadamard is best. On this fixture, rotation combined with block-local compensation interacts badly with the low-rank structure. This is a synthetic observation only.

### 4.4 Cost (cols = 512, rows = 64, n_cal = 4096, median of 3 runs)

| bs | Hessian RAM (f64) | accumulate (ms) | INT3 + Hadamard GPTQ (ms) | INT4 GPTQ (ms) |
|---:|---:|---:|---:|---:|
| 64 | 262,144 B | 58.5 | 3.8 | 2.4 |
| 128 | 524,288 B | 107.0 | 8.5 | 7.1 |
| 256 | 1,048,576 B | 202.1 | 32.4 | 28.5 |
| 512 | 2,097,152 B | 413.2 | 144.4 | 146.5 |

- **Memory** is exactly \(8 \cdot \text{cols} \cdot bs\) bytes when bs divides cols, which is linear in bs (`bs² × cols/bs blocks`). The on-disk cache needs half of that.
- **Accumulation time** is \(O(N \cdot \text{cols} \cdot bs/2)\), about linear: 7× from 64 to 512.
- **GPTQ time** is \(O(\text{cols}\cdot bs^2)\) for the per-block Cholesky/inverse plus \(O(\text{rows}\cdot\text{cols}\cdot bs)\) for the updates: about 38–60× from 64 to 512. Timings are wall-clock on a shared 4-vCPU sandbox (Rayon row parallelism) and are only indicative.

Projected Hessian RAM for one dense decoder layer, using `hessian_storage_bytes`. The four streams are attention-in `h`, o_proj-in `h`, mlp-in `h` and down-in `i`. The dimensions are illustrative and not taken from a specific model card.

| layer dims | bs 64 | bs 128 | bs 256 | bs 1024 |
|---|---:|---:|---:|---:|
| h = 2048, i = 8192 | 7.0 MiB | 14.0 MiB | 28.0 MiB | 112.0 MiB |
| h = 4096, i = 14336 | 13.0 MiB | 26.0 MiB | 52.0 MiB | 208.0 MiB |

Multiply by the layer count for whole-model profiles, and by the expert count for MoE `w2` streams. A 32-layer h = 4096 model goes from about 416 MiB at bs 64 to about 1.6 GiB at bs 256 in RAM. That is why the default is not changed silently.

## 5. Tests added (`gptq.rs`, `mod tests`)

| test | what it checks | tolerance / justification |
|---|---|---|
| `default_hessian_block_size_is_unchanged` | default stays 64 | exact |
| `research_block_size_validation_and_memory_accounting` | rejects 0 / >4096 / non-multiples of the Hadamard block / 0 columns; byte formula for full, tail and overflow cases; formula equals the accumulator's actual allocation | exact integer equality |
| `wide_hessian_blocks_contain_default_blocks_exactly` | bs = 256 statistics contain the bs = 64 blocks as diagonal sub-blocks (cols = 320, so the tail case is included); `input_rms` is identical | 1e-12 relative (summation order is identical) |
| `research_block_size_gptq_is_deterministic` | bs = 128 + Hadamard gives bit-identical reconstructions; packed bytes equal the bs = 64 result | exact |
| `larger_hessian_blocks_reduce_held_out_output_error` | 32 × 256 fixture, 2048 calibration / 256 held-out (seed 1011): GPTQ-64 beats RTN, and bs 256 beats bs 64 by at least 5 % for INT3, INT3 + Hadamard and INT4 | the 5 % margin is far below the measured in-distribution effect (§4.1), so it guards direction and a minimum effect, not an exact value |
| `gptq_block_size_experiment` (`#[ignore]`) | prints all tables above | n/a |

## 6. Interpretation and recommendation

- **Supported (synthetic):** with correlated activations and enough calibration samples, extending compensation across blocks lowers held-out output error monotonically for INT3, INT3 + Hadamard and INT4. The gain was about 10–29 % at full H under distribution shift and much more in-distribution on a near-low-rank fixture.
- **Not supported:** any claim about real LLM layers. The audit's P2 ablation (per-layer activation error plus end-to-end KL on real calibration data) is still needed. The i.i.d. control shows the effect can reverse when cross-column correlation is weak or N/bs is small.
- **Recommendation:** keep the production default at 64. Use `with_research_block_size` for P2 ablations, together with the P1 corpus increase, because large blocks need N ≫ bs. A global full-H GPTQ with lazy batching (P2's "full" arm) needs a different solver. Its memory is cols² × 8 B per stream (for example 128 MiB for i = 4096, or 1.5 GiB for i = 14336), which is beyond what block-diagonal storage can represent.

## 7. Compatibility

- QMF/QMR artifacts and their byte accounting are unchanged. The block size affects only calibration-time statistics.
- Calibration caches (QCAL2 single file and sharded sets) already store `block_size` and accept up to 4096, so research profiles round-trip. A cache built at bs ≠ 64 is a different profile. The runtime collectors still build bs = 64 profiles, and existing caches remain valid.
- Hadamard with bs ∈ {128, 256, …} uses the existing exact `rotate_hessian_segment_hadamard` path, including the sign-only tail (audit B1, fixed in v0.10.0). Calibration blocks that are not multiples of 64 are refused at construction by the research constructor and at plan-building time by the quantizers.
- No new dependencies and no `unsafe`.

## 8. Side investigation: tied embedding / output-head sensitivity (documentation only)

Audit Finding 3 is still present in `v0.10.0`. In `resonance.rs`, `is_head = lower.contains("lm_head")` (≈ line 2262) is false for tied models, because they have no `lm_head` tensor. The tied `embed_tokens` therefore gets the embed role boost (2.4 instead of 3.5) and the weaker embed floor. The runtime collectors already feed the lm_head activation stream into the tied embedding's statistics.

**Not implemented, for three reasons.**

1. It changes byte allocations of shipped QMR profiles. Under QMR-175-v2 the slack above ternary is ≤ about 1.4 % of the budget (audit §6.3). Raising a 65,536 × 2,048 tied embedding to the head floor (INT2 g128) would cost about 134 M × (2.25 − 1.725)/8 ≈ 8.8 MB, roughly a third of the total ≈ 26 MB slack on LFM2.5-8B-A1B. It would also displace the conv/KV floors.
2. Whether it helps can only be shown end to end (audit P4: KL/PPL on LFM2.5-350M / 8B-A1B), and that cannot be done in this sandbox.
3. Detecting a tied head reliably needs model metadata (`tie_word_embeddings` or the absence of `lm_head`) that the allocator does not currently receive. A name-only heuristic would be guessing, which AGENTS.md forbids.

**Suggested minimal design for a future change.** Pass an explicit `tied_output_head: bool` into the allocator from the loaded model config. When it is set, classify `embed_tokens` as `is_head` for role boost and floor. Gate the change behind a new profile version so existing profiles keep their plans, and pre-register P4's ablation.
