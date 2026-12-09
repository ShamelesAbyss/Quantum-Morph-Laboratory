# CONVERGENCE — Implementation-Level Mathematical Audit of QML Compression

**Status:** Research audit (documentation only). No source code was changed by this audit.
**Baseline audited:** `v0.9.1` (`43398d7`, "release(v0.9.1): CHIMERA Security Hotfix").
**Scope:** `crates/qml-quant` (`gptq.rs`, `resonance.rs`, `map.rs`, `rmq.rs`, `baselines.rs`), `crates/qml-forge/src/lib.rs`, `crates/qml-scope`, `crates/qml-behavior`, `crates/qml-genesis`, the calibration collectors in `crates/qml-runtime` (`lib.rs`, `streaming.rs`), the ladder CLI in `crates/qml-cli/src/main.rs`, and the recorded results in `docs/`, `experiments/` and `research/`.
**Policy reminders (from `AGENTS.md`):** "quantum-inspired" means classical mathematics only. Nothing here claims novelty, superiority, or quantum advantage. Three categories are kept apart throughout: **established** (published prior art), **QML engineering** (QML's own implementation choices around established methods), and **unvalidated proposal** (hypotheses not yet backed by reproducible QML evidence).

Line numbers refer to the `v0.9.1` tree. "Synthetic" marks numbers produced by a throw-away audit test on synthetic matrices (Section 6). Those numbers are not model results.

---

## 0. Executive summary

1. **QML's "GPTQ" is a block-diagonal GPTQ, not the GPTQ algorithm.** The Hessian is stored as independent `64 × 64` diagonal blocks (`gptq.rs:31-33`, `gptq.rs:403-460`), and quantization error is compensated only inside each 64-column block (`gptq.rs:754-781`). GPTQ (Frantar et al., arXiv:2210.17323) uses a block size of B = 128 only for *lazy batching*. After each batch it performs global updates of the entire remaining W and H⁻¹, so error still flows to *all* later columns. In QML, the last column of every 64-block is effectively rounded to nearest with no downstream compensation. A synthetic ablation (Section 6.2) shows a 64 → 256 block increase lowering activation-weighted output error by about 11 % (INT2) and 13 % (INT3). The source comments call this "exact blockwise Cholesky GPTQ". That wording is accurate inside a block but should not be read as equivalent to the published algorithm.
2. **QMR-175-v2 has almost no budget to allocate.** At 1.75 bpp, the cheapest non-VQ candidate (ternary g = 128, 1.725 bpp; `resonance.rs:777`) leaves at most \(0.025 \cdot N/8\) bytes for every upgrade, before fixed FP32 overhead. On LFM2.5-8B-A1B (\(N \approx 8.47\cdot 10^9\)) that is ≤ ≈26 MB. The `Qmr175V2` floors (`resonance.rs:2382-2390`) spend most of it on conv/KV projections. Embedding, tied head, attention q/o and every expert therefore stay at ternary. The recorded collapse (35.59× PPL, `experiments/chimera-v0.9.0/benchmarks/lfm2.5-8b-a1b-ladder.json`) is consistent with a near-uniform-ternary model. Uniform ternary also collapsed at 7B (`experiments/exp-006-event-horizon-wave3-7b-sub2bit.toml`: 115.92× PPL). This is an analytic explanation, not a measured per-tensor allocation; the per-tensor plan for that artifact is not in the repo.
3. **A tied embedding is treated as an embedding, not as the output head.** `is_head = lower.contains("lm_head")` (`resonance.rs:2262`) is false for tied models, which have no `lm_head` tensor. The tied `embed_tokens` gets the weaker embed floor (`Qmr175V2`: ternary, prio 6; `Qmr165/150V2`: ternary g128, prio 7) instead of the head floor (Int2 g128, prio 10). The head-level role boost (3.5) is also replaced by 2.4. The calibration collector *does* know the tensor is the head (`runtime/src/lib.rs:2621-2625`, `streaming.rs` tail), but the allocator ignores this.
4. **Calibration data is three orders of magnitude below published practice.** The resonance-ladder CLI calibrates on **six sentences** (`crates/qml-cli/src/main.rs:2763-2770`). Recorded runs used 196 tokens (7B, `exp-006` `streaming_calibration_tokens = 196`) and 1,340 tokens (14B COLOSSUS, `exp-007`). GPTQ used 128 × 2048 = 262,144 C4 tokens (arXiv:2210.17323, §4). For MoE experts the problem compounds. Per-expert `w2` Hessians are built from routed tokens only (top-4 of 32 ⇒ ≈ 1/8 of tokens). Experts with zero hits get no Hessian and silently fall back to RTN (`forge/src/lib.rs:2045-2050` pattern).
5. **The MoE Hessians are not the objective's Hessians.** (a) Expert `w1`/`w3` reuse the all-token `mlp_in` Hessian (`runtime/src/lib.rs:2598-2605`, `streaming.rs:856-863`), not the routed-token Hessian. (b) Expert `w2` statistics accumulate the activated vector without the router weight \(g_{t,e}\) (`streaming.rs:772`). The layer output is \(\sum_e g_{t,e} W^{(2)}_e a_{t,e}\), so the correct proxy is \(H_e = \tfrac{2}{N}\sum_t g_{t,e}^2 a_{t,e}a_{t,e}^\top\). (c) The allocator weights experts by `param_count` like dense tensors, apart from a flat ×2.5 boost for non-experts (`resonance.rs:2297-2299`), instead of using measured routing frequency.
6. **Pass-1 sensitivity estimates differ from what Pass 2 ships.** MAP-B Pass 1 ranks candidates with RTN quantizers (`resonance.rs:2144-2147`) on **three** random probes scaled by `input_rms` (`resonance.rs:2111-2117`). Pass 2 then encodes the winner with GPTQ. The score is \(w_i \cdot |W_i| \cdot (e^2_{cur}-e^2_{cand})/\Delta\text{bytes}\) with *relative* errors (`resonance.rs:2455-2463`). Scaling relative error by parameter count is not a first-order model of loss sensitivity (compare HAWQ, arXiv:1905.03696; SqueezeLLM, arXiv:2306.07629).
7. **One small, provable defect (Hessian tail block under Hadamard).** `rotate_hessian_block_hadamard` returns the *unrotated* block when `n != hadamard.block_size` (`gptq.rs:344-346`). The weights' trailing `cols % 64` columns are still sign-flipped by `apply_hadamard_forward_with_signs` (`resonance.rs:84-86`). The correct tail Hessian is \(S H S\). The synthetic check measured a 40–52 % relative Frobenius mismatch on the tail block (Section 6.1). Its effect on output error was mixed in the synthetic test (one case better, one worse). None of the recorded models appear to have a `cols % 64 ≠ 0` linear input, so recorded results are probably unaffected. Fix and test in Section 5.
8. **Statistical power of `titan-suite-v1` (n = 12) is low.** 95 % Clopper–Pearson intervals: 7/12 → [0.277, 0.848]; 9/12 → [0.428, 0.945]; 11/12 → [0.615, 0.998]. Fisher exact two-sided tests: 14B QMR-175-v2 (9/12) vs 14B ternary (7/12) gives p = 0.67. Mistral-24B QMR-225 (3/12) vs INT2 (1/12) is not significant either. Only large gaps, such as 10/12 vs 3/12 (p = 0.012), separate. Perplexity/top-1 ratios on the 8B campaign come from 57 next-token predictions (top-1 = 31/57 for INT3; 9/57 for QMR-175-v2), so ratios such as 1.031× PPL carry wide uncertainty.

---

## 1. Notation

- \(W \in \mathbb{R}^{m\times n}\): one linear layer, \(y = Wx\). Columns index input features.
- \(X \in \mathbb{R}^{n\times N}\): calibration inputs (N tokens). The layer Hessian of \(\|WX - \widehat W X\|_F^2\) is \(H = 2XX^\top\). QML stores \(H_b = \tfrac{2}{N}X_bX_b^\top\) for 64-column blocks \(b\) (`gptq.rs:94-121`).
- \(Q = H_{64}\,\mathrm{diag}(s)\): blockwise randomized Hadamard with Rademacher signs \(s\) from SplitMix64 (`resonance.rs:34-91`). Weights rows are rotated \(W' = W Q^\top\), inputs \(x' = Qx\), so \(W'x' = Wx\).
- bpp: complete serialized bits per parameter (payload + scales/mins + codebooks + adapters + FP32 1-D tensors + manifest + CRC), as defined in `exp-006` `complete_byte_accounting`.

---

## 2. Technique-by-technique audit

### 2.1 Calibration statistics (`gptq.rs:36-160`, `runtime/src/lib.rs:2253-2631`, `runtime/src/streaming.rs`)

**As implemented.** For each linear input stream: \(\mathrm{rms}_j = \sqrt{\tfrac1N\sum_t x_{tj}^2}\) and \(H_b = \tfrac{2}{N}\sum_t x_{t,b}x_{t,b}^\top\) (upper triangle accumulated, symmetrized at finalize). q/k/v share `op_in`; gate/up (or w1/w3) share `mlp_in`; o_proj/out_proj and down/w2 have their own streams. For tied models `embed_tokens` receives the lm_head stream. Statistics come from the **BF16 reference** forward pass, not from a partially quantized model.

**Established basis.** GPTQ/OBC layer-wise objective (arXiv:2210.17323, arXiv:2208.11580). Original GPTQ quantizes layers *sequentially*: each layer's inputs come from already-quantized predecessors. QML's choice of full-precision inputs is a known simplification.

**Weaknesses.**
- Corpus size (Finding 4). Six sentences ≈ 150–200 tokens. Every 64×64 block then has at most ~200 observations, and expert `w2` blocks get ~25 on average.
- `load_sharded_dir` merges shards with `insert` and `calibration_tokens = max(...)` (`gptq.rs:256-258`). This is correct only if shards are tensor-disjoint. If a future token-sharded run supplies the same tensor twice, the earlier statistics are silently dropped rather than sample-weighted (\(H = (N_1H_1 + N_2H_2)/(N_1+N_2)\)). The current producers appear to be layer-disjoint, so this is not a present bug, but it deserves a guard.
- Non-streaming collector hard-codes `model.layers.{l}.feed_forward.experts.{e}.w2.weight` (`runtime/src/lib.rs:2318`) while every other name uses `lang_prefix` (`model.language_model` for VLMs). A future multimodal MoE would silently lose all expert-w2 calibration. The streaming collector uses the prefix correctly.
- MoE: Finding 5.

### 2.2 Hessian damping and Cholesky (`gptq.rs:403-575`)

**As implemented.** Per block: \(\lambda = \mathrm{clip}(\max(d, 0.08\cdot \tfrac{64}{N}),\ \cdot,\ 0.25)\cdot \overline{\mathrm{diag}(H_b)}\), with \(d = 0.01\) from all call sites (`forge/src/lib.rs:1183…2110`). Then \(L = \mathrm{chol}(H_b+\lambda I)\), \(H_b^{-1} = L^{-\top}L^{-1}\), and the upper factor \(U\) with \(U^\top U = H_b^{-1}\). On failure it retries with \(d \in \{0.05, 0.15, 0.50\}\), and finally falls back to \(U = I\) (RTN).

**Established basis.** GPTQ: "1 % of the average diagonal value", Cholesky reformulation (arXiv:2210.17323, §3 Step 3). The sample-size-dependent shrinkage is QML engineering, loosely analogous to Ledoit–Wolf shrinkage. No ablation exists in the repo.

**Weaknesses.**
- \(\lambda\) is normalized per *block* mean diagonal rather than the full-H mean. Blocks containing massive-activation channels get much larger absolute damping than neighbouring blocks.
- Explicit inverse via triangular inversion then a second Cholesky is \(O(n^3)\) with three factorizations. At n = 64 this is fine; it does not scale to full-H.
- The identity fallback is silent. No counter records how many blocks degrade to RTN.

### 2.3 GPTQ column loop (`gptq.rs:706-815` INT3, `818-915` INT2, `917-1046` ternary, `1093-1190` Q4_0)

**As implemented.** Within block \(b\), with activation ordering \(\pi\) = argsort of \(\mathrm{diag}(H_b)\) descending (`gptq.rs:434-436`):
\[
q_i = \mathrm{clamp}\big(\mathrm{round}((w_{\pi_i}-z_g)/s_g),0,q_{max}\big),\qquad
\delta_i = \frac{w_{\pi_i} - (s_g q_i + z_g)}{U_{ii}},\qquad
w_{\pi_j} \leftarrow w_{\pi_j} - \delta_i U_{ij}\ \ (j>i,\ j\in b).
\]
The algebra (row \(i\) of the upper Cholesky factor of \(H^{-1}\)) matches GPTQ Eq. (2)/(3) and its Cholesky form. Group scale and min \((s_g, z_g)\) are fitted **before** the loop on the rotated, un-updated weights (`gptq.rs:740-752`). This is equivalent to AutoGPTQ `static_groups=True`.

**Established basis.** GPTQ + act-order + static groups. With block-diagonal H there is no cross-block update, so for groups that span blocks (g = 128/256) the pre-fit is on weights that are never updated before their own block runs. Only intra-block drift can push weights outside \([z_g, z_g + q_{max}s_g]\) and cause clamping.

**Weaknesses.** Finding 1, block-diagonal truncation. Clamping after intra-block drift is not monitored; at INT2 (4 levels) and ternary (3 levels) clamp rate is a useful diagnostic.

### 2.4 Activation-weighted affine group fit (`gptq.rs:576-689`)

**As implemented.** Minimizes \(\sum_i w_i (x_i - (s q_i + z))^2\) with \(w_i = \mathrm{diag}(H_{rot})_i\). It tries five clip ranges \(\mu \pm k\sigma\) (\(k\in\{1.75,2.05,2.40,3.00,\infty\}\) for ≤ 3-bit), does three alternating least-squares refinements of \((s,z)\), and selects on the **f16-rounded** error.

**Established basis.** Weighted MSE clipping search, similar in spirit to AWQ's grid search (arXiv:2306.00978) and HQQ's error-driven zero/scale fit ([Badri & Shaji, 2023](https://mobiusml.github.io/hqq_blog/)). It is **not** AWQ: AWQ applies an equivalent per-input-channel scaling \(s = s_x^\alpha\) to weights and inverse-scales activations. QML only re-weights the fitting objective. Status: QML engineering.

**Weaknesses.** Selection uses diagonal weights only. Under Hadamard, \(\mathrm{diag}(QHQ^\top)\) is close to uniform by construction (incoherence), so the weighting is nearly flat after rotation.

### 2.5 Randomized Hadamard incoherence (`resonance.rs:34-170`, `gptq.rs:336-390`)

**As implemented.** Rotation is \(x' = H_{64}\,\mathrm{diag}(s)\,x\) on each full 64-block, normalized by \(1/\sqrt{64}\). The trailing `cols % 64` entries get sign flips only. Signs are a SplitMix64 stream (zero storage). Hessian blocks are rotated \(QH_bQ^\top\) (exact for full blocks: synthetic mismatch 5×10⁻¹⁶).

**Established basis.** QuIP incoherence processing (arXiv:2307.13304) and QuIP# randomized Hadamard transform (arXiv:2402.04396). QuaRot (arXiv:2404.00456) and SpinQuant (arXiv:2405.16406) use rotations at the full hidden dimension. QML's 64-block RHT spreads outliers only within 64 coordinates. That is weaker incoherence than a full-dimension or Kronecker-structured Hadamard: the QuIP μ-incoherence bound improves with dimension.

**Weaknesses.** Finding 7, tail-block bug. Block size 64 is shared with the Hessian block, so the two cannot be ablated independently today.

### 2.6 Ternary (`resonance.rs:768-1040`, `gptq.rs:917-1046`)

**As implemented.** 5 trits/byte (\(3^5=243\le256\)): 1.6 bpp payload (vs. \(\log_2 3 = 1.585\)) + f16 scale/group ⇒ \(1.6 + 16/g\). Scale is fitted by weighted Lloyd–Max iteration \(\alpha = \mathbb{E}_w[|v| : |v|>t]\), \(t = \alpha/2\), initialized at \(t = 0.7\,\mathbb{E}_w|v|\). Then a GPTQ loop with dead-zone \(|w|\le \alpha/2 \Rightarrow 0\).

**Established basis.** Ternary Weight Networks threshold/scale (arXiv:1605.04711). Ternary PTQ at scale: QMoE (arXiv:2310.16795; ternary experts with sub-1-bit dictionary coding). BitNet b1.58 (arXiv:2402.17764) is *trained* ternary, not PTQ, and is not a valid prior-art comparison for PTQ quality.

**Weaknesses.** Symmetric ternary has no zero-point, so any per-group mean offset is error. Recorded evidence places uniform ternary PTQ past the quality cliff at 0.36–8B (Section 4).

### 2.7 Vector / residual VQ (`resonance.rs:1040-1500`, `gptq.rs:1194-1467`)

**As implemented.** Hadamard-rotated rows are normalized per group by a weighted RMS (f16 scale). Codebooks (\(K\le256\), d = 8) are fitted by weighted Lloyd on ≤ 8192 sampled subvectors, with optional 2-stage RVQ and one pass of alternating code refinement. Initialization is **deterministic farthest-point (maximin)** (`gptq.rs:1313-1330`), not k-means++ D² sampling as the experiment records call it (`exp-006` `gpu_vq_negative_controls`). There is **no GPTQ error feedback**: the Cholesky plans are built only to read \(\mathrm{diag}(H)\) (`gptq.rs:1220`).

**Established basis.** Additive/multi-codebook quantization: AQLM (arXiv:2401.06118), lattice VQ in QuIP# (E8P), GPTVQ (arXiv:2402.15319; GPTQ-style error feedback for VQ), VPTQ (arXiv:2409.17066), trellis-coded QTIP (arXiv:2406.11235).

**Weaknesses.** Farthest-point init is outlier-seeking, which is a poor fit after Hadamard has produced near-Gaussian coordinates. The stage-2 codebook is not re-estimated after stage-0 codes are refined. The missing H⁻¹ feedback is consistent with the recorded VQ negative results (SmolLM2-360M RVQ2 KL ≈ 9.9–10.3 vs ternary-GPTQ 5.4, `exp-006`).

### 2.8 Project ECHO low-rank + sparse recovery (`gptq.rs:1469-1550`, `resonance.rs:1499-1760`)

**As implemented.** \(E = W - \widehat W_{base}\); truncated SVD of \(E\,\mathrm{diag}(\mathrm{rms})\) at rank r = 8. Factors \(L = U\sqrt{S}\), \(R = \sqrt{S}V^\top \mathrm{diag}(\mathrm{rms})^{-1}\), both INT8-symmetric. An optional top-fraction sparse residual is added.

**Established basis.** Activation-scaled low-rank error reconstruction: LQER (arXiv:2402.02446), ZeroQuant-V2 LoRC (arXiv:2303.08302), EoRA (arXiv:2410.21271; eigenspace of \(XX^\top\) rather than a diagonal scale), CALDERA (arXiv:2405.18886; \(W\approx Q+LR\) jointly). Sparse outlier residuals: SpQR (arXiv:2306.03078), SqueezeLLM dense-and-sparse (arXiv:2306.07629). Status: established mechanism, QML engineering in rank/precision choice.

**Weaknesses.** A diagonal \(\mathrm{rms}\) scale ignores the off-diagonal structure that EoRA exploits. Using \(H^{1/2}\) (a 64-block Cholesky factor, which is already available) would be a direct upgrade. Rank is fixed at 8, independent of tensor shape or residual spectrum.

### 2.9 MAP-B resonance allocator (`resonance.rs:1960-2490`, `forge/src/lib.rs:1800-2180`)

**As implemented.**
- Pass 1 per tensor: candidates {VQ d8 (1.25), ternary g128/g64 (1.725/1.85), ternary+ECHO r8, INT2 g256/g128/g64 (2.125/2.25/2.5), INT2+ECHO r8, INT3 g128/g64 (3.25/3.5), Q4_0 g32 (4.5), INT8 g64 (8.25)}. Each candidate is scored by mean relative error over 3 probes \(p_k\odot\mathrm{rms}\). Candidates are sorted by bytes.
- Priors: `BehaviorImportanceMap` (embed/head ×2.5, boundary blocks ×1.8, v/o/down ×1.25, conv ×1.6; `resonance.rs:1966-2015`). Role boosts for v2/Liquid/MoE (`resonance.rs:2270-2300`). Priority floors per profile (`resonance.rs:2302-2401`), applied greedily under the budget.
- Greedy: repeatedly apply the upgrade maximizing \(w_i |W_i| (e_{cur}^2 - e_{cand}^2)/\Delta b\) while \(\sum b \le B - B_{fixed}\).

**Established basis.** Sensitivity-guided mixed precision: HAWQ/HAWQ-V2 (arXiv:1905.03696, arXiv:1911.03852; Hessian trace), OWQ (arXiv:2306.02272; outlier columns in higher precision), SqueezeLLM (Fisher weighting), MoE-aware allocation (QuantMoE-Bench arXiv:2406.08155; MC-MoE arXiv:2410.06270, using activation frequency and routing scores). The greedy marginal-gain-per-byte allocation is the classic convex-hull/Lagrangian rate allocation. Status: QML engineering. The floor tables and boost constants are hand-tuned and have no ablation.

**Weaknesses.** Findings 2, 3, 5(c), 6. Also: floors that do not fit are silently skipped (`resonance.rs:2435`). The greedy is only optimal when per-tensor error-vs-bytes curves are convex (which the candidate set does not guarantee). Huge tables (> 8192 rows or cols) use a Frobenius proxy instead of a spectral norm and K = 64 VQ. For an untied embedding (a lookup table, not a matvec) the matvec probe error is the wrong metric. The relevant metric is per-row error weighted by token frequency.

### 2.10 RMQ shared basis / shared core (`rmq.rs`), MAP (`map.rs`), Genesis (`qml-genesis`)

**As implemented.** RMQ: \(W_l \approx U_s C_l V_s^\top + R_l\) via 2D-HOSVD/HOOI across clustered layers, with an alternative shared core \(A_l S B_l\). MAP: sensitivity \(\|W\|_F(1+0.15\ln(1+\text{crest}))\) with a spectral-norm propagation proxy (`map.rs:103-185`). Genesis: multi-objective evolutionary search over per-tensor genomes with a Pareto archive.

**Established basis.** Tucker/HOSVD (`research/literature/13-tucker.md`). Cross-layer weight sharing and basis sharing is a known direction (`research/prior-art-index.md`). Status: unvalidated proposal for LLM compression. The repo's own ledgers gate RMQ by measured affinity (`forge/src/lib.rs:1677`: never on embeddings/head), and no recorded large-model result relies on RMQ.

### 2.11 Behavior-derived importance (`qml-behavior/src/lib.rs:210-230`)

**As implemented.** Per layer: \(m_l = \mathrm{clip}(\mathrm{clip}(\ell_2^{(l)}/\bar\ell_2, 0.5, 4)\cdot(1 + 3(1-\mathrm{RSA}_l)), 0.75, 5)\).

**Basis.** Layer-drift heuristics; RSA is from representational-similarity literature. Status: unvalidated proposal. The constants are not fitted, and drift measured on one quantized model is used to reallocate another (a circular-validation risk unless train/test prompts are separated).

### 2.12 Hardware fit estimator (`resonance.rs:2520-2570`)

Uses `profile.target_bpp()` rather than measured complete bpp. KV bytes are \(2LTn_{kv}d_h\cdot b\), with INT8 at 1.125 B/elem, plus a fixed 0.55 GiB overhead. This is fine as an estimate. MoE expert-cache residency (recorded 99.7 % hit rates) is outside the model, so it should not be used to claim MoE fits.

---

## 3. Summary table

| Technique | QML location | Established basis | Status | Weaknesses | Proposal (ablation) |
|---|---|---|---|---|---|
| Calibration stats \(H_b=\tfrac2N X_bX_b^\top\) | `gptq.rs:36-160`; `runtime/src/lib.rs:2253`; `streaming.rs` | GPTQ/OBC (2210.17323, 2208.11580) | Established (non-sequential variant) | 6-sentence corpus (`cli/main.rs:2763`); 196–1,340 tokens recorded vs 262k in GPTQ; shard merge overwrites | P1: corpus sweep {200, 2k, 16k, 64k} tokens, fixed model/profile |
| Damping | `gptq.rs:446-449, 464-528` | GPTQ 1 % mean-diag | Established + QML shrinkage | per-block λ; silent RTN fallback | P7: λ ∈ {0.001, 0.01, 0.1}·full-H mean; log fallback count |
| Block-diagonal GPTQ (64) | `gptq.rs:31, 403-460, 754-781` | GPTQ uses full H with lazy batches | QML engineering (deviation) | no cross-block compensation | P2: H block {64, 256, 1024, full}; synthetic shows −11 % / −13 % err at 256 |
| Act-order per block | `gptq.rs:434-443` | GPTQ act-order | Established | ordering limited to 64 cols | covered by P2 |
| Static group fit | `gptq.rs:740-752` | AutoGPTQ static groups | Established | intra-block clamping unmonitored | log clamp rate per tensor |
| Weighted affine clip search | `gptq.rs:576-689` | AWQ/HQQ-style search | QML engineering | diag weights ~flat after RHT | P8: compare with true AWQ scaling at INT3 |
| RHT 64-block | `resonance.rs:34-170`; `gptq.rs:336-390` | QuIP, QuIP#, QuaRot | Established (smaller block) | tail-block Hessian bug; 64-dim incoherence | P5: Hadamard block {64, 256, full}; fix tail |
| Ternary 5-trit | `resonance.rs:768-1040`; `gptq.rs:917-1046` | TWN, QMoE | Established | below quality cliff ≤ 8B | — (use as floor only) |
| VQ / RVQ d8 | `resonance.rs:1040-1500`; `gptq.rs:1194-1467` | AQLM, GPTVQ, QuIP#, VPTQ, QTIP | QML engineering | no H⁻¹ feedback; maximin init | P9: GPTVQ-style feedback; k-means++ init |
| ECHO low-rank (+sparse) | `gptq.rs:1469-1550` | LQER, LoRC, EoRA, CALDERA, SpQR | Established mechanism | diagonal scaling; fixed r = 8 | P6: \(H^{1/2}\) scaling (EoRA) vs diag; r ∈ {4, 8, 16, 32} |
| MAP-B greedy + floors | `resonance.rs:2215-2490` | HAWQ, OWQ, Lagrangian bit allocation | QML engineering | RTN-vs-GPTQ mismatch; 3 probes; rel-err × params; hand floors | P3: GPTQ-in-Pass-1 + 32 calibrated probes; floors-off ablation |
| Tied head handling | `resonance.rs:2261-2262` | — | Defect in policy | tied embed gets embed floor | P4: treat tied embed as head |
| MoE router protection | `scope/src/lib.rs:143-145`; `forge/src/lib.rs:973-995` | MoE PTQ practice (2406.08155) | Established | none found (FP32) | keep |
| MoE expert Hessians | `streaming.rs:772, 856-863`; `runtime/src/lib.rs:2318, 2598` | GPTQ objective; MC-MoE | QML engineering | w1/w3 all-token H; w2 unweighted by gate; RTN fallback for 0-hit experts | P10: routed, \(g^2\)-weighted expert Hessians |
| MoE allocation weight | `resonance.rs:2297-2299` | QuantMoE-Bench, MC-MoE | QML engineering | flat ×2.5, no routing frequency | P10: weight by measured hit frequency |
| QMR-175/150 budgets | `resonance.rs:1822-1838, 2382-2400` | — | Unvalidated proposal | ≤ 1.4 % slack above ternary | P11: add 1.9–2.1 bpp menu items; report allocation histograms |
| RMQ shared basis | `rmq.rs` | Tucker/HOSVD | Unvalidated proposal | no large-model evidence | keep gated |
| Behavior multipliers | `qml-behavior/src/lib.rs:210` | — | Unvalidated proposal | hand constants; circular use | held-out prompt split |
| Eval protocol | `qml-behavior`; ledgers | — | QML engineering | n = 12 tasks; 57-token PPL | P12: ≥ 50k-token PPL + ≥ 200 tasks + CIs |

---

## 4. What the recorded evidence supports (and does not)

All numbers below are copied from repo records. None were recomputed.

| Model | Format | Complete bpp | Result | Source |
|---|---|---:|---|---|
| Qwen2.5-7B-Instruct | INT3-Hadamard GPTQ | 3.251 | PPL ×1.07, top-1 86.3 % | `experiments/exp-006-event-horizon-wave3-7b-sub2bit.toml` |
| Qwen2.5-7B-Instruct | INT2-Hadamard GPTQ | 2.251 | PPL ×1.43, top-1 65.7 % | same |
| Qwen2.5-7B-Instruct | QMR-200 GPTQ | 2.000 | PPL ×2.13, top-1 52.6 % | same |
| Qwen2.5-7B-Instruct | QMR-175 GPTQ | 1.750 | PPL ×204.53, top-1 8.0 % (CLIFF) | same |
| Qwen2.5-7B-Instruct | Ternary-Hadamard GPTQ | 1.727 | PPL ×115.92, top-1 6.3 % (CLIFF) | same |
| Qwen2.5-Coder-14B | INT3 / INT2 / QMR-200 / QMR-190 / QMR-175-v2 / Ternary | 3.252 / 2.252 / 2.000 / 1.900 / 1.750 / 1.727 | 11/12, 11/12, 10/12, 9/12, 9/12, 7/12 | `docs/TITAN_LEDGER.md` §6; `experiments/titan-v0.8.0/wgsl-accel-and-14b-curve.json` |
| Mistral-Small-24B | INT3 / QMR-275 / QMR-225 / INT2 | 3.251 / 2.750 / 2.250 / 2.251 | 10/12, 9/12, 3/12, 1/12 | `docs/TITAN_LEDGER.md` §7; `experiments/titan-v0.8.0/mistral-24b-benchmarks.json` |
| LFM2.5-8B-A1B (MoE) | INT3 / QMR-225 / QMR-175-v2 | 3.254 / 2.250 / 1.750 | 7/12 (PPL ×1.031) / 7/12 (PPL ×1.692) / PPL ×35.59, top-1 15.8 %, collapsed | `docs/CHIMERA_LEDGER.md` §3; `experiments/chimera-v0.9.0/benchmarks/lfm2.5-8b-a1b-ladder.json` |
| LFM3-1.7B | INT3 / QMR-275 / QMR-250 / QMR-225 / QMR-200-v2 | 3.259 / 2.75 / 2.5 / 2.25 / 2.0 | 5/12, 3/12, 2/12, 0/12, 0/12 | `docs/CHIMERA_LEDGER.md` §2 |

**Supported.** (i) Every recorded model ≤ 8B collapses at ≈ 1.73–1.75 bpp under both uniform ternary and QMR-175(-v2). (ii) The 14B dense model degrades gradually rather than collapsing at 1.75. (iii) Below 2.5 bpp the 1.7B reasoning model enters repetition loops.

**Not supported at conventional significance.** "QMR-175-v2 beats ternary on 14B" (9/12 vs 7/12, Fisher p = 0.67) and "QMR-225 matches INT3 on 8B-A1B" (7/12 vs 7/12; overlapping CIs [0.277, 0.848]). The 8B perplexity ratios come from 57 predictions (top-1 31/57 for INT3), so INT3's ×1.031 PPL alongside 54.4 % top-1 agreement should be read as high-variance.

---

## 5. Suspected bug (precise description; not edited)

**B1 — Tail Hessian block not sign-conjugated under Hadamard.**
- Location: `crates/qml-quant/src/gptq.rs:344-346` (`rotate_hessian_block_hadamard` early return when `n != hadamard.block_size`), reached from `gptq.rs:418-422` for the last block when `cols % 64 != 0`.
- Cause: `apply_hadamard_forward_with_signs` (`resonance.rs:84-86`) multiplies **all** coordinates, including the tail, by \(s\), and FWHTs only full blocks. In rotated coordinates the tail Hessian is therefore \(S_tH_tS_t\), \(S_t=\mathrm{diag}(s_{tail})\). The code uses \(H_t\). The GPTQ update \(w_j \mathrel{-}= \delta_i U_{ij}\) then has the wrong sign for every pair \((i,j)\) with \(s_i\ne s_j\). The diagonal is unaffected, so act-order is unchanged.
- A related latent hazard: if a calibration profile with `block_size != 64` is used with `HadamardSpec(64, …)`, *every* block takes the same early return and GPTQ runs with unrotated Hessians against rotated weights. `validate_cache` accepts block sizes up to 4096 (`gptq.rs:312`).
- Proposed fix: in `rotate_hessian_block_hadamard`, when `hadamard.is_enabled()` and `n < hadamard.block_size` and this is the tail block, return \(h'_{ij} = s_i s_j h_{ij}\) using `block_hadamard_signs`-style slicing of `hadamard_signs(block_col_offset + n, seed)[block_col_offset..]`. In `build_gptq_block_plans`, return an error (or disable rotation of H with a logged warning) when `hadamard.is_enabled() && stats.block_size != hadamard.block_size`.
- Proposed test: for `cols ∈ {96, 160}`, build stats from samples \(x\) and from rotated samples \(Qx\). Assert that the plan's tail Hessian equals the rotated-sample tail Hessian to 1e-10 relative Frobenius. This is the same check as the existing full-block quadratic-form test `hadamard_hessian_rotation_preserves_quadratic_form_exactly`, extended to the tail. Current code fails it with a 0.40–0.52 mismatch (Section 6.1).
- Impact: probably none on recorded campaigns. Hidden/intermediate sizes in the recorded models (Qwen2.5 14B: 5120/13824; Mistral 24B: 5120/32768; LFM2.5-8B-A1B: 2048/1792 per the ledgers) are multiples of 64. The bug matters for future architectures with non-multiple-of-64 input dimensions.

No other provable numerical bug was found. The GPTQ update algebra, the static-group equivalence, the full-block Hessian rotation, and the bpp formulas (\(3+32/g\), \(2+32/g\), \(1.6+16/g\)) were checked and are consistent.

---

## 6. Audit checks performed (synthetic; not model results)

A throw-away test module was compiled against `qml-quant` in a scratch copy (`cargo test -p qml-quant --release`). It was not committed. Matrices: 64 rows, Gaussian weights (σ = 0.25). Activations: the repo's `correlated_activation_samples` generator (rank-8 latent + noise + 10× outlier channels every 19th coordinate), with separate calibration and test draws.

### 6.1 Tail-block Hessian

| cols | tail | rel. Frobenius mismatch, tail | full-block mismatch | INT2 g32 output err: RTN / shipped GPTQ / sign-correct GPTQ |
|---:|---:|---:|---:|---|
| 96 | 32 | 0.5240 | 5.45e-16 | 0.2953 / 0.2451 / 0.2535 |
| 160 | 32 | 0.4012 | 5.20e-16 | 0.3043 / 0.2201 / 0.2132 |

The Hessian defect is real. Its effect on this synthetic output error is small and not consistently signed, so no quality claim follows.

### 6.2 Hessian block size (no Hadamard; 256 cols; INT2/INT3 g64; activation-weighted output rel. error on 256 test samples)

| N cal | block 16 | block 64 (shipped) | block 128 | block 256 (= full) |
|---:|---|---|---|---|
| 128 | 0.2784 / 0.1493 | 0.2297 / 0.1277 | 0.2279 / 0.1220 | 0.2216 / 0.1146 |
| 512 | 0.2817 / 0.1461 | 0.2454 / 0.1364 | 0.2314 / 0.1195 | 0.2228 / 0.1182 |
| 4096 | 0.2811 / 0.1488 | 0.2496 / 0.1340 | 0.2331 / 0.1256 | 0.2227 / 0.1169 |

RTN reference: INT2 0.3538, INT3 0.1776. Moving from 64 to full H lowered error by ≈ 11 % (INT2) and ≈ 13 % (INT3) at N = 4096. This synthetic generator has strong cross-block correlation by construction, so the size of the gain on real LLM activations is unknown. That is what P2 tests.

### 6.3 Budget arithmetic for QMR-175-v2 on LFM2.5-8B-A1B

\(B = 1{,}852{,}256{,}772\) B (recorded). Uniform ternary g128 would use \(1.725/1.75 \approx 98.6\,\%\) of B, so the upgrade slack is ≤ \(0.025N/8 \approx 26\) MB before the FP32 1-D tensors, routers, conv kernels and manifest are subtracted. Upgrading the tied 65,536 × 2,048 embedding/head (≈ 134M params, from the ledger's shapes) from ternary to INT3 g128 alone costs ≈ \(134\cdot10^6 \times 1.525/8 \approx 25.6\) MB. This is approximate and assumes the ledger's shapes; the exact plan was not recorded.

---

## 7. Prioritized, testable proposals

Each proposal is an **unvalidated proposal** until the stated ablation is run and recorded. Evaluation protocol for all: fixed seed, fixed source revision, the P12 metrics, and the existing INT3 baseline reused (per the QMR-first/INT3-only policy).

| # | Proposal | Change | Validating ablation | Success criterion (pre-registered) |
|---:|---|---|---|---|
| P1 | Larger, documented calibration corpus | replace the six-sentence `cal_texts` with a versioned local corpus (licensed text), configurable token count | {200, 2k, 16k, 64k} tokens × {INT2-GPTQ, QMR-200-v2} on LFM3-1.7B and Qwen2.5-7B | monotone KL/PPL decrease; report the token count where gains saturate |
| P2 | Larger Hessian blocks / full-H GPTQ with lazy batching | `DEFAULT_HESSIAN_BLOCK_SIZE` ∈ {64, 256, 1024, full}; f32 storage; global update after each batch as in GPTQ | per-layer activation error + end-to-end KL at INT2 on 1.7B/7B | full-H ≤ 64-block error on ≥ 90 % of layers; KL reduction with CI excluding 0 |
| P3 | Align Pass-1 with Pass-2 | profile candidates with the same GPTQ quantizer (or a calibrated subset) and ≥ 32 probes drawn from stored calibration inputs (or exact \(\mathrm{tr}(\Delta H\Delta^\top)\) from \(H_b\)) | compare predicted vs realized per-tensor error (Spearman ρ), then end-to-end KL at equal bytes | ρ ≥ 0.9; KL not worse at equal bytes |
| P4 | Tied-head policy | treat `embed_tokens` as head when no `lm_head` profile exists | QMR-175-v2/QMR-200-v2 on LFM2.5-350M and LFM2.5-8B-A1B, embed floor {ternary, INT2 g128, INT3 g128} | lower KL/PPL; record bytes spent |
| P5 | Hadamard block size + tail fix | B1 fix; allow `HadamardSpec` block ∈ {64, 256, hidden}; Hessian block ≥ Hadamard block | INT2-GPTQ per-layer error and KL on 1.7B | larger block ≤ error of 64 |
| P6 | EoRA-style ECHO | scale error by the \(H_b^{1/2}\) Cholesky factor instead of diag(rms); adaptive rank by residual spectrum energy | ECHO r ∈ {4, 8, 16} × {diag, H½} at equal bytes | lower activation error per byte |
| P7 | Damping sweep + telemetry | λ relative to full-H mean; count fallbacks | λ ∈ {1e-3, 1e-2, 1e-1} | report fallback counts; choose λ by held-out activation error |
| P8 | True AWQ scaling at INT3 | per-channel \(s=s_x^{\alpha}\) search, folded into the previous op | INT3 with/without, same bytes | not a regression vs current INT3 |
| P9 | VQ with error feedback | GPTVQ-style column/subvector H⁻¹ feedback; k-means++ D² init | RVQ2 vs ternary-GPTQ at ≈ 1.75–2.2 bpp on SmolLM2-360M (re-run recorded negative control) | RVQ KL below ternary-GPTQ KL at matched bpp |
| P10 | MoE-correct Hessians + routing-aware allocation | routed, \(g^2\)-weighted Hessians for w1/w3/w2; RTN-fallback count; allocator weight ∝ measured hit frequency (`hits` already collected) | LFM2.5-8B-A1B QMR-200-v2 with/without (≈ 33 MB extra Hessian RAM per layer for 32 experts at hidden 2048) | lower KL; fewer RTN-fallback experts |
| P11 | Menu items between 1.725 and 2.125 bpp | e.g. INT2 g512 (≈ 2.06), ternary + sparse outliers, or trellis/lattice 2-bit (QTIP/QuIP#) | allocation histograms + KL at QMR-190/180 | fewer tensors forced to ternary at equal bytes |
| P12 | Evaluation power | ≥ 50k held-out tokens for PPL/KL; ≥ 200 tasks or paired McNemar on per-item outcomes; report Clopper–Pearson CIs | re-score existing artifacts | all ladder claims carry CIs |

**Top three by expected value per cost:** P1 (corpus), P10 + P4 (MoE/tied-head Hessian and policy fixes), and P2 (Hessian block size). P12 should accompany all of them, because without it none of the above can be resolved on a 12-task suite.

---

## 8. Literature verified for this audit

All titles and arXiv identifiers below were checked against the arXiv API (export.arxiv.org) on 2026-12-08.

| Ref | Title (verbatim) | Identifier |
|---|---|---|
| GPTQ | GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers | [arXiv:2210.17323](https://arxiv.org/abs/2210.17323) |
| OBC | Optimal Brain Compression: A Framework for Accurate Post-Training Quantization and Pruning | [arXiv:2208.11580](https://arxiv.org/abs/2208.11580) |
| AWQ | AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration | [arXiv:2306.00978](https://arxiv.org/abs/2306.00978) |
| QuIP | QuIP: 2-Bit Quantization of Large Language Models With Guarantees | [arXiv:2307.13304](https://arxiv.org/abs/2307.13304) |
| QuIP# | QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks | [arXiv:2402.04396](https://arxiv.org/abs/2402.04396) |
| QTIP | QTIP: Quantization with Trellises and Incoherence Processing | [arXiv:2406.11235](https://arxiv.org/abs/2406.11235) |
| AQLM | Extreme Compression of Large Language Models via Additive Quantization | [arXiv:2401.06118](https://arxiv.org/abs/2401.06118) |
| PV-Tuning | PV-Tuning: Beyond Straight-Through Estimation for Extreme LLM Compression | [arXiv:2405.14852](https://arxiv.org/abs/2405.14852) |
| GPTVQ | GPTVQ: The Blessing of Dimensionality for LLM Quantization | [arXiv:2402.15319](https://arxiv.org/abs/2402.15319) |
| VPTQ | VPTQ: Extreme Low-bit Vector Post-Training Quantization for Large Language Models | [arXiv:2409.17066](https://arxiv.org/abs/2409.17066) |
| HQQ | Half-Quadratic Quantization of Large Machine Learning Models (Badri & Shaji, 2023; blog, not arXiv) | [mobiusml.github.io/hqq_blog](https://mobiusml.github.io/hqq_blog/) |
| SpQR | SpQR: A Sparse-Quantized Representation for Near-Lossless LLM Weight Compression | [arXiv:2306.03078](https://arxiv.org/abs/2306.03078) |
| SqueezeLLM | SqueezeLLM: Dense-and-Sparse Quantization | [arXiv:2306.07629](https://arxiv.org/abs/2306.07629) |
| OWQ | OWQ: Outlier-Aware Weight Quantization for Efficient Fine-Tuning and Inference of Large Language Models | [arXiv:2306.02272](https://arxiv.org/abs/2306.02272) |
| HAWQ | HAWQ: Hessian AWare Quantization of Neural Networks with Mixed-Precision | [arXiv:1905.03696](https://arxiv.org/abs/1905.03696) |
| HAWQ-V2 | HAWQ-V2: Hessian Aware trace-Weighted Quantization of Neural Networks | [arXiv:1911.03852](https://arxiv.org/abs/1911.03852) |
| LQER | LQER: Low-Rank Quantization Error Reconstruction for LLMs | [arXiv:2402.02446](https://arxiv.org/abs/2402.02446) |
| ZeroQuant-V2 | ZeroQuant-V2: Exploring Post-training Quantization in LLMs from Comprehensive Study to Low Rank Compensation | [arXiv:2303.08302](https://arxiv.org/abs/2303.08302) |
| EoRA | EoRA: Fine-tuning-free Compensation for Compressed LLM with Eigenspace Low-Rank Approximation | [arXiv:2410.21271](https://arxiv.org/abs/2410.21271) |
| CALDERA | Compressing Large Language Models using Low Rank and Low Precision Decomposition | [arXiv:2405.18886](https://arxiv.org/abs/2405.18886) |
| QuaRot | QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs | [arXiv:2404.00456](https://arxiv.org/abs/2404.00456) |
| SpinQuant | SpinQuant: LLM quantization with learned rotations | [arXiv:2405.16406](https://arxiv.org/abs/2405.16406) |
| TWN | Ternary Weight Networks | [arXiv:1605.04711](https://arxiv.org/abs/1605.04711) |
| BitNet b1.58 | The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits | [arXiv:2402.17764](https://arxiv.org/abs/2402.17764) |
| LLM.int8() | LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale | [arXiv:2208.07339](https://arxiv.org/abs/2208.07339) |
| QMoE | QMoE: Practical Sub-1-Bit Compression of Trillion-Parameter Models | [arXiv:2310.16795](https://arxiv.org/abs/2310.16795) |
| QuantMoE-Bench | QuantMoE-Bench: Examining Post-Training Quantization for Mixture-of-Experts | [arXiv:2406.08155](https://arxiv.org/abs/2406.08155) |
| MoQE | Mixture of Quantized Experts (MoQE): Complementary Effect of Low-bit Quantization and Robustness | [arXiv:2310.02410](https://arxiv.org/abs/2310.02410) |
| MC-MoE | Mixture Compressor for Mixture-of-Experts LLMs Gains More | [arXiv:2410.06270](https://arxiv.org/abs/2410.06270) |

GPTQ details quoted in this audit (B = 128 lazy batches with global updates; λ = 1 % of mean diagonal; 128 × 2048-token C4 calibration) come from §3–§4 of the arXiv v2 PDF.

---

## 9. Follow-up: Hessian block-size experiment (v0.10.0)

The P2 synthetic follow-up (block sizes 64/128/256/512 for INT3, INT3 + Hadamard and INT4 GPTQ, held-out activations, memory and time cost, and an i.i.d. negative control) is recorded in [`VELOCITY_GPTQ_BLOCK_EXPERIMENT.md`](VELOCITY_GPTQ_BLOCK_EXPERIMENT.md). The production default stays at `DEFAULT_HESSIAN_BLOCK_SIZE = 64`. Larger blocks are available only through the explicit, validated research constructor `LayerCalibrationAccumulator::with_research_block_size`.
