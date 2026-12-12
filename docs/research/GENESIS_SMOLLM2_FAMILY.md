# SmolLM2 family: three-checkpoint GENESIS comparison

Completed initial135M/360M/1.7B measurements, December 12, 2026.
This is an exploratory comparison of three checkpoints, not a universal scaling
law or causal parameter-count experiment. Historical135Mfive-profile evidence is
preserved; this matched comparison selects its same three initial representations.

| Model / representation | Complete bytes | BPP | Source/QMF | TITAN | CHIMERA | SCRIBE | MICRO | Held-out PPL | PPL ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 135M original | 269145551 | 16.006871 | 0.9997x | 1/12 | 2/12 | 0/16 | 1/10 | 17.341353 | 1.000000 |
| 135M int3-general | 55232732 | 3.284852 | 4.8714x | 0/12 | 0/12 | 1/16 | 0/10 | 29.182864 | 1.682848 |
| 135M qmr300-general | 50442044 | 2.999936 | 5.3341x | 0/12 | 0/12 | 0/16 | 0/10 | 39.513652 | 2.278580 |
| 360M original | 723815411 | 16.003829 | 0.9998x | 4/12 | 4/12 | 2/16 | 2/10 | 7.958892 | 1.000000 |
| 360M int3-general | 147894928 | 3.270012 | 4.8932x | 2/12 | 2/12 | 2/16 | 0/10 | 13.084186 | 1.643971 |
| 360M qmr300-general | 135682695 | 2.999995 | 5.3336x | 1/12 | 1/12 | 2/16 | 0/10 | 18.630239 | 2.340808 |
| 1.7B original | 3422990473 | 16.001111 | 0.9999x | 6/12 | 5/12 | 6/16 | 7/10 | 6.716337 | 1.000000 |
| 1.7B int3-general | 695676779 | 3.252011 | 4.9201x | 7/12 | 2/12 | 2/16 | 4/10 | 11.486865 | 1.710287 |
| 1.7B qmr300-general | 641744690 | 2.999900 | 5.3336x | 6/12 | 4/12 | 2/16 | 3/10 | 14.651493 | 2.181471 |

![SmolLM2 family matched measurements](../../assets/charts/chart-genesis-smollm2-family.svg)

## What the measurements support

BF16 baseline TITAN1->4->6,CHIMERA2->4->5,SCRIBE0->2->6 and MICRO1->2->7
increase across these checkpoints, while absolute native PPL17.3414->7.9589->6.7163
decreases. Compressed135M/360MMICRO stays0;1.7B reaches4INT3 and3QMR300.
This supports a more useful elementary capability floor at1.7B on these fixtures,
not broad programming reliability or a validated intelligence score.

Compression resilience is not uniformly monotonic. INT3 relative PPL ratios
1.68285,1.64397,1.71029 worsen from360Mto1.7B despite better absolute PPL.
QMR300 ratios2.27858,2.34081,2.18147 improve at1.7B after worsening at360M.
QMR300 top1agreement47.1591%,57.3864%,72.1591% improves, while KL need not
share that ordering: agreement of argmax and full distribution divergence measure
different properties. Complete INT3BPP3.284852->3.270012->3.252011 includes
group scales, minima, vectors and container overhead. QMR stays approximately3BPP.
These are different-bit profiles, not matched-bit algorithm comparisons.

At1.7B nearly equal mean Frobenius errors0.226587/0.226978 coexist with INT3/QMR
PPL11.4869/14.6515,KL0.6984/1.0083 and mixed behavioral outcomes. INT3TITAN7
exceeds BF166 via two gains/one loss, yet CHIMERA2/SCRIBE2/MICRO4 trail BF16
5/6/7. QMR300CHIMERA4 and2loops outperform INT3CHIMERA2 and5loops, despite
worse numerical fidelity. No scalar reconstruction metric orders all capabilities.

Architectures also change: hidden sizes576/960/2048, layers30/32/24 and KV
heads3/5/32. Training/checkpoint differences, vocabulary-table proportions, tensor
shapes, allocation choices and KV demand confound a causal parameter-only claim.
Every primary run used the same immutable native executable, frozen suites,
GPU-hybrid,INT8 KV,context 2048,greedy,max 1024 tokens and10workers on Windows 11,
i9-14900HX,32 GiB RAM,RTX 4070Laptop 8 GiB/Vulkan. MICRO uses frozen128-token settings.
135M/360M data was reused unchanged, not regenerated. Native operator residency
and observed process/VRAM memory are reported per scale; linear residency is not
whole-transformer GPU execution. Generation lengths/loops confound speed rankings.

Matched scope:360primary cases across9representations, plus108MICROgenerations
(90strict scored contracts and18unscored outputs). TITAN/CHIMERA are heuristic
proxies; SCRIBE16tasks/63literal checks is not TeX compilation or semantic proof.
MICRO was selected post-hoc after135M and is exploratory. Numerical evaluation
uses only4raw-text prompts/176positions, not broad perplexity. One run per cell,
no confidence interval, training control, external-runtime parity or causal ablation.

## Adaptive specialization and unresolved questions

Only1.7B is prospectively governed by the canonical specialization protocol.
All9initial outcomes failed their independent thresholds; the verified plan
skips LaTeX completely. No negative or positive specialization effect is measured.
Historical findings are not retrospectively requalified or rewritten.

Future separately authorized AXIOM investigations should quantify activation/
Hessian-weighted error versus Frobenius, layer/role logit sensitivity, calibration
coverage, budget overhead and mixed-operator choices. Analyze logit margins and
distribution tails separately from top1 agreement. Use matched-bit controls only
with authorization, multiple held-out tasks/seeds and independent executable
correctness; avoid calibration leakage. Preserve case-level gains and regressions.
Investigate the frozen loader's single MICRO CRC mismatch with stable fullSHA and
streamedCRC, without presuming a software or hardware cause. Check current engine
fixes before proposing new work; no investigation here authorizes implementation.

See [135M](GENESIS_SMOL135_LIMITED.md),[360M](GENESIS_SMOL360.md),
[1.7B](GENESIS_SMOL1700.md) and machine-readable
[comparison](../../experiments/genesis-wave2/smol1700/matched-smollm2-family.json).
All original artifacts, unique evidence, unsuccessful attempts and caches remain
preserved. No subsequent model or application release is part of this campaign.
