# CONVERGENCE Mathematical Evolution — Block-Hessian MAP-B & Condition-Aware GPTQ

**Version:** `v0.12.0 | CONVERGENCE`  
**Crates:** `qml-quant::gptq`, `qml-quant::resonance`  
**Archive Compatibility:** Full **QMF v1** wire compatibility preserved (binary container format unchanged)

---

## 1. Motivation from PROJECT GENESIS

During PROJECT GENESIS Wave 2 (`experiments/genesis-wave2`), sub-2.5-bit compression of compact architectures such as `SmolLM2-1.7B-Instruct` resulted in `0/3` qualifiers on `adaptive-specialization-v1.json` (`next-stage-plan.json`: `skip-specialization`).  

Analysis of the Pass-1 MAP-B allocator identified two structural gaps in diagonal-only activation heuristics:

1. **Diagonal-only screening misses intra-block correlation:** Prior screening weighted probe vectors solely by per-channel RMS (`diag(H)^{1/2}`), ignoring off-diagonal input covariance within each calibration block `H_b = (2 / N) X_b^T X_b`. Two weight matrices with identical column variances `diag(H)` can experience very different output distortion `||(W - \hat{W}) X||_F` when residual activations are concentrated along correlated subspaces.
2. **Sharp activation dynamic range destabilizes fixed GPTQ damping:** Compact attention gates, Per-Layer Embeddings (PLE), and deep residual projections often exhibit extreme input Hessian diagonal ratios (`kappa_diag > 1e4` up to `> 1e8`), causing unadjusted Cholesky inverses to amplify quantization error compensation along near-null coordinates.

---

## 2. Exact Mathematical Formulations

### 2.1 Block-Hessian Quadratic Distortion Metric

For an original weight matrix `W in R^{m x n}`, reconstructed matrix `\hat{W} in R^{m x n}` (`Delta_W = W - \hat{W}`), and block-diagonal calibration Hessian `H = block_diag(H_0, ..., H_{B-1})` with block size `b` (`DEFAULT_HESSIAN_BLOCK_SIZE = 64`), `qml-quant::gptq::hessian_quadratic_rel_error` computes the exact block-quadratic relative output distortion:

```text
e_H(W, \hat{W}) = sqrt(  sum_{r=0}^{m-1} sum_{k=0}^{B-1} (Delta_w_{r,k} H_k Delta_w_{r,k}^T)
                       / sum_{r=0}^{m-1} sum_{k=0}^{B-1} (w_{r,k} H_k w_{r,k}^T)        )
```

Notice that `sum_r w_r H w_r^T = (2 / N) ||W X||_F^2`, so `e_H(W, \hat{W})` equals the true calibrated linear-layer output distortion `||(W - \hat{W}) X||_F / ||W X||_F` under the block-diagonal covariance approximation, and reduces to exact unweighted Frobenius relative error `||W - \hat{W}||_F / ||W||_F` when `H_k = I` or when `hessian_blocks` is absent / degenerate (`denominator <= 1e-30`).

For giant tables (`max(rows, cols) > 8192`, such as `152K–262K` vocab embeddings or wide FFN tables) where dense reconstruction would consume excessive memory, `profile_tensor_for_resonance_calibrated` avoids dense materialization by computing `L_k = chol(H_k + 1e-6 * mean_diag * I)` and evaluating Cholesky-factored Hutchinson trace probes `z = L p`, `E[z z^T] = H`, requiring only `O(n)` temporary memory and a handful of `matvec` calls.

### 2.2 Hessian-Weighted MAP-B Global Bit Allocation

`ResonanceCandidateEval` records an optional additive field:

```rust
#[serde(default, skip_serializing_if = "Option::is_none")]
pub hessian_rel_error: Option<f64>
```

When calibrated Hessian blocks are present, `allocate_resonance_map_b` scores every bit-width upgrade `(cur -> cand)` using variance-additive calibrated squared-distortion gain per marginal byte:

```text
e_eff = cand.hessian_rel_error.unwrap_or(cand.matvec_rel_error)

Delta_L_i = w_i * P_i * (e_eff(cur)^2 - e_eff(cand)^2)
gain(i, cur -> cand) = Delta_L_i / max(bytes(cand) - bytes(cur), 1)
```

- Because independent layer quantization perturbations add in variance (`e^2`), prioritizing upgrades by `e_H^2` allocates bits directly where calibrated activation energy is highest under strict global container budget constraints.
- When no calibration profile is provided (`hessian_rel_error == None`), selection falls back identically to `matvec_rel_error`, preserving backward compatibility with uncalibrated profiles.

### 2.3 Condition-Aware Adaptive GPTQ Shrinkage Damping

Inside `build_gptq_block_plans`, each permuted `b x b` Hessian block `H_perm` measures its diagonal dynamic range:

```text
kappa_diag = max_i H_ii / max(min_i H_ii, 1e-12)
```

When `kappa_diag <= 1e4`, standard GPTQ block damping applies unmodified. When `kappa_diag > 1e4`, bounded diagonal shrinkage is applied prior to Cholesky factorization of `(H + lambda I)^{-1}`:

```text
alpha = clamp((log10(kappa_diag) - 4.0) / 8.0, 0.0, 0.25)
H_shrunk = (1 - alpha) * H_perm + alpha * mean_diag * I
```

This bounds condition amplification on near-singular directions without over-damping well-conditioned transformer blocks.

### 2.4 Gemma 4 Architectural Role Protections

Gemma 4 introduces compact **Per-Layer Embeddings (PLE)** gates and projections (`per_layer_input_gate`, `per_layer_projection`, `per_layer_model_projection`) alongside `lm_head`. Under `BehaviorImportanceMap::weight_for_tensor` and `allocate_resonance_map_b`:

- PLE projections and gates receive a `2.2x` importance multiplier in `BehaviorImportanceMap`, and dedicated MAP-B role boosts (`2.6x` projections, `2.4x` gates).
- Any model with `per_layer_*` tensors enables v2 role protection and assigns PLE tensors a priority-9 quality floor (`Int3HadamardG128` at target `>= 2.00 bpp`, `Int2HadamardG128` below `2.00 bpp`) subject to strict total-artifact budget compliance.

---

## 3. Deterministic Verification & Synthetic Unit Ablations

The following checks run in `crates/qml-quant` deterministic unit suites (`cargo test --locked -p qml-quant -- --nocapture`). **These are controlled synthetic unit validations, not real-LLM benchmark claims:**

| Test | What Was Verified | Observed Synthetic Result |
| :--- | :--- | :--- |
| `hessian_quadratic_rel_error_identity_and_anisotropic_checks` | Identity equivalence (`H = I`), anisotropic block-variance sensitivity (`100*I` vs `0.01*I`), and exact single-block `activation_output_rel_error` parity | Identity & single-block covariance match exact target to `< 1e-12`; block-0 perturbation yields `> 50x` block-1 weighted error |
| `condition_aware_shrinkage_stabilizes_ill_conditioned_gptq` | Adversarial `64 x 64` correlated Hessian with `kappa_diag > 1e7` passed through `quantize_int3_gptq` & `quantize_int2_gptq` | Finite convergence with `activation_output_rel_error < 0.35` (INT3) and `< 0.65` (INT2) |
| `gemma4_ple_role_weights_and_floors_protect_per_layer_projections` | Multi-tensor Gemma 4 PLE + bulk MLP allocation at `Qmr225` | `per_layer_projection` receives `>= Int3HadamardG128` protection floor within budget |
| `hessian_weighted_map_b_ablation_reduces_calibrated_output_distortion` | Synthetic 4-tensor block (`64 x 64` each) with uniform Frobenius norm & uniform `input_rms`, comparing uncalibrated vs Hessian-weighted MAP-B at exact identical `Qmr225` byte budget | Calibrated output distortion reduced from **`0.361548`** (uncalibrated) to **`0.341123`** (Hessian-weighted), a **`-5.65%`** relative output error reduction at zero extra bytes |

---

## 4. Computational Overhead, Compatibility & Limitations

- **Computational Overhead:** `hessian_quadratic_rel_error` executes row-parallel Rayon reductions over `64 x 64` diagonal blocks for matrices with `max(rows, cols) <= 8192`; giant matrices use `O(n)` Cholesky-factored probes (`4` matvecs). No extra calibration pass is required (`LayerCalibrationStats.hessian_blocks` is already collected).
- **QMF Format Compatibility:** Existing QMF v1 binary headers, CRC-32 checksums, and dequantization kernels remain 100% unchanged. `hessian_rel_error` uses additive optional JSON serialization (`skip_serializing_if = "Option::is_none"`).
- **Explicit Limitations:**
  - Block-diagonal covariance ignores correlations across distinct `64`-column block boundaries.
  - Matrices exceeding `8192` in either dimension rely on Cholesky-factored trace probes rather than dense full-matrix reconstruction during Pass-1 screening.
  - Real-world downstream perplexity and `convergence-suite-v1` task accuracy improvements require full end-to-end model quantization and runtime evaluation on physical weights, not synthetic unit ablation alone.
