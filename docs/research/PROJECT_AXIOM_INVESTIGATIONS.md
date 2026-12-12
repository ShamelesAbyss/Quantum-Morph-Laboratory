# PROJECT AXIOM — investigation requests, not started

## SmolLM2 family investigation requests — December 12, 2026

Grounded in the completed135M/360M/1.7B comparison. These are requests for a
future owner-authorized AXIOM campaign, not authorization to implement or run them.

| Evidence | Mathematical / engineering request | Required acceptance evidence |
|---|---|---|
| 1.7B INT3/QMR mean Frobenius0.226587/0.226978 but KL0.6984/1.0083 and mixed behavioral ordering | Compare activation/Hessian-weighted error, logit margins and distribution tails; distinguish top1 stability from full KL | Per-role/layer error budget and held-out logit sensitivity, with uncertainty; no universal scalar fidelity claim |
| INT3 relative PPL1.68285/1.64397/1.71029; QMR2.27858/2.34081/2.18147 across scales | Separate parameter count, architecture/training, vocabulary-table fraction and allocation effects | Matched-bit/budget controls only after authorization; repeat seeds and fresh held-outs; no three-point scaling law |
| 1.7B INT3 TITAN7 exceeds BF166 via two gains/one loss, but CHIMERA2 and MICRO4 trail BF165/7 | Preserve case transitions; independently check coding, arithmetic, instructions and negative checker fixtures | Versioned future semantic/executable tests with isolated execution, while retaining all frozen v1 scores |
| QMR169outer operators mix128INT3/35INT2/3INT4/2ECHO/1ternary | Quantify group/container/vector overhead and role/layer allocation tradeoffs | Complete-byte accounting plus causal sensitivity controls; sampled reconstruction is not causal importance |
| No initial1.7B threshold qualified | Investigate specialization only in a future qualifying authorized campaign | Canonical policy/evidence-bound plan; disjoint calibration and independent held-out transfer evaluation; no retroactive specialization claim |
| BF16 MICRO M11 loader CRC failure, unchanged fullSHA, fresh streamedCRC passed, next attempt completed | Investigate source/storage/RAM/load-path alternatives without assuming cause; inspect current engine fixes before proposing work | Durable exact failure/exit telemetry, cold/warm repeated byte identities and bounded reproduction; retain failed evidence and integrity checks |
| Legacy frozen generate lacks finish/token IDs; primary timings vary with output length and loops | Distinguish historical frozen-engine limitations from current release capabilities | Matched work counts/telemetry and defensible memory peaks; no fabricated historical token or speed data |

See [family study](GENESIS_SMOLLM2_FAMILY.md), [1.7B report](GENESIS_SMOL1700.md)
and the archived qualification, raw outputs and loader-failure evidence. All earlier
requests remain historical; no additional model acquisition or engineering starts here.


Prepared for Perplexity's future owner-authorized assignment from the GENESIS
Qwen2.5-Coder-1.5B study. Founder attribution remains exclusively ShamelesAbyss.
These requests do not authorize another model, compression run or application
milestone. Preserve frozen v1 scores and historical outputs.

| Priority | Observed evidence | Requested investigation and acceptance evidence |
|---|---|---|
| 1: Checker validity | General QMR-275 and QMR-300 factorial passes CHIMERA but uses `1..n`; the compiled function passes only 2/6 bounded inputs, versus BF16/INT3/LaTeX-QMR 6/6. Fenced JSON and seven planets can pass nominally stricter requests. | Version future checker improvements; retain v1 results. Add safely isolated executable checks, exact count/format contracts and negative fixtures. Do not reinterpret old scores as corrected accuracy. |
| 1: Exact scientific editing | SCRIBE-10 passes native checks for all five completed representations, but exact untrimmed comparison fails INT3/general QMR because of an extra backslash. | Distinguish literal proxies, full-source preservation and semantics. Test single-character changes, added wrappers, reordered text and unchanged numeric/equation regions. |
| 1: Mathematical fidelity | BF16/INT3 have correct product-rule derivatives; general/LaTeX QMR-275 produce wrong derivatives. General QMR-275's Taylor output runs to 1024 tokens; LaTeX-QMR restores coefficients but remains instruction-inaccurate. | Examine per-role/per-layer distortion and tied embedding/output sensitivity without replacing algorithms. Validate on a fresh frozen mathematical holdout, with supported isolated compilation where available and independent semantic checks. |
| 2: Calibration controls | General corpus: six documents/196 tokens; LaTeX: four/53. Literal checks improve 30→42 and caps fall 4→0, while CHIMERA falls 4→3 and numerical PPL ratio worsens 1.232→1.430. | Token/document-budget-matched, rights-cleared calibration controls; repeat seeds/hardware where relevant. Separate corpus, sample-count and allocation effects. Calibration is not training or specialization. |
| 2: Fidelity versus behavior | Composite numerical fidelity and top-1 agreement do not establish correct generated code or mathematics. | Keep perplexity, agreement, distortion, task contracts, executable correctness and semantic review separate. Avoid retained-intelligence terminology and unsupported aggregate rankings. |
| 2: QMR precision tradeoff | QMR-300 increases complete size from about 530.65 MB to 578.89 MB; numerical PPL ratio improves to 1.156. Completed QMR-300: TITAN7/12, CHIMERA6/12, SCRIBE2/16 and38/63, factorial2/6; general QMR-275:5/4,1/16,30/63,2/6. Use completed reports, never the interrupted log. | Analyze completed matched results with actual counterexamples; account for post-hoc profile selection and one greedy pass. No new bit-allocation algorithm is authorized here. |
| 2: Resource propagation | Native campaign forwards max-workers to ladder, but not benchmark Rayon environment; context override is forwarded to benchmarks rather than ladder. GENESIS used inherited ten-logical-CPU affinity and a derived context-only config. | Focused explicit propagation and regression coverage if authorized; preserve original config and cache identity. Report actual backend/routing, scheduling and context. |
| 2: Durable interruption | Stopping the orchestration wrapper also stopped the current TITAN child; its partial log survived but no completed report existed. | Durable run-specific per-case output and graceful cancellation/flush contracts. Incomplete runs must never receive completed-suite scores. Keep old logs and avoid overwrite on resume. |
| 3: Timing interpretation | Ladder sample/evaluation timing and benchmark decode-only timing measure different work; one-run values vary with routing, output length and machine activity. | Audit definitions before any throughput correction; matched repeat measurements, TTFT/prefill/decode separation and clear uncertainty. No performance superiority is established by this pilot. |

Evidence: [GENESIS ledger](PROJECT_GENESIS_LEDGER.md),
[raw reports and compiled probes](../../experiments/genesis/coder15),
[semantic review](../../experiments/genesis/semantic-review.json) and
[exact edit check](../../experiments/genesis/coder15/exact-edit-review.json).

Future portfolio continuation remains **Qwen/Qwen3-4B-Instruct-2507**, subject to
fresh compatibility/resource/license preflight and explicit owner authorization.
No weights for that candidate were acquired. Independent Transformers parity,
matched 14B SCRIBE comparison, broad coding benchmarks, blinded human review and
Windows isolated TeX remain unmeasured/deferred. The Liquid 24B incident remains
unresolved; this small-model campaign does not close it or authorize a retry.
