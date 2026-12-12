# SmolLM2-1.7B: compression, behavior and adaptive qualification

Measured December 12, 2026 on Windows 11, i9-14900HX,32 GiB RAM and RTX 4070
Laptop 8 GiB/Vulkan. Exactly BF16 reference, INT3 General and QMR300 General;
no additional profile/model or application release. See the
[family study](GENESIS_SMOLLM2_FAMILY.md) and
[complete evidence](../../experiments/genesis-wave2/smol1700/FINAL_RESULTS.json).

## Source and matched protocol

[Official source](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct),
Apache-2.0, revision31b70e2e869a7173562077fd711b654946d38674.
Original Safetensors3,422,777,952bytes; SHA256
f55217be716b6a997b97b9d8d7eb6fad02e00858f5010ec24f64603c3a98a0e8.
All pinned original sidecars/weights verified and retained read-only. Stored
parameters1,711,376,384;218tensors,169matrices. All218BF16/source tensors match
exactly, including lossless BF16-to-F32 vector storage. The reference is QMF,
not the original Safetensors container; container overhead makes it slightly larger.

Reuse the frozen135M/360M native executable SHA256
ab0af5f5491a5de302b9b4eb46c7b8304f73569ea8c55e49bf728ce7da966344,
controller-recorded source0fc2b5c, version0.11.0. This is recorded provenance,
not deterministic rebuild equivalence. Ten workers/ten logical CPU affinity,
6 GiB free-RAM floor, sequential heavy stages, GPU-hybrid/INT8 KV/context 2048,
greedy primary max 1024 tokens. All169linear operators are GPU resident with
zero linear CPU fallbacks in every representation; host attention/norms remain.
No software engine, dependency, compression algorithm or application version changed.

TITAN/CHIMERA are heuristic proxies, SCRIBE16tasks/63literal checks is not TeX
compilation or semantic correctness. MICRO10strict contracts+2unscored outputs,
max 128 tokens, is the same post-hoc exploratory floor study frozen after135M,
not a fresh confirmatory holdout. Legacy native generate lacks finish/token-ID
telemetry; the documented conservative guard is retained without fabricated data.
General calibration remains6original documents/196tokens, disjoint from the
frozen benchmark questions. Quantization is not training or fine-tuning.

## Storage and outcomes

| Artifact | Exact bytes | SHA-256 |
|---|---:|---|
| `original-bf16.qmf` | 3422990473 | `6922c2c1c18654a87294c83e403956821015825c24c2938b353c7221f7cc4632` |
| `int3-general.qmf` | 695676779 | `218b981ce08455c2574aff03e4ee9f94324374eee28b9cc34c9e59c6efadb20d` |
| `qmr-300-general.qmf` | 641744690 | `01913c4539271b7457e05581e23c61782b8b6725c9991fb3c362d6133354ecec` |

| Model / representation | Complete bytes | BPP | Source/QMF | TITAN | CHIMERA | SCRIBE | MICRO | PPL | PPL ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.7B original | 3422990473 | 16.001111 | 0.9999x | 6/12 | 5/12 | 6/16 | 7/10 | 6.716337 | 1.000000 |
| 1.7B int3-general | 695676779 | 3.252011 | 4.9201x | 7/12 | 2/12 | 2/16 | 4/10 | 11.486865 | 1.710287 |
| 1.7B qmr300-general | 641744690 | 2.999900 | 5.3336x | 6/12 | 4/12 | 2/16 | 3/10 | 14.651493 | 2.181471 |

BF16/INT3/QMR300 respectively have0/6/2capped primary cases and0/5/2repetition
failures out of40. SCRIBE literal checks50/37/38 of63. INT3 gains the syllogism
and planet-list TITAN cases but loses the throughput arithmetic case versus BF16:
two gains and one loss, not a general compression benefit. QMR300 improves CHIMERA
and repetition stability over INT3 while losing one TITAN and one MICRO contract.
INT3 has stronger numerical/MICRO/TITAN results; QMR300 is53,932,089bytes smaller
and has better observed CHIMERA/stability. Neither dominates every measured axis.
These fixtures do not establish a dependable assistant; BF16 is the preferred
quality reference, with both compressed variants recommended only for research.

## Numerical and structural findings

Four fixed raw-text prompts/176next-token positions, not broad perplexity:

| Representation | PPL | PPL ratio | Mean logit KL | Top1 agreement |
|---|---:|---:|---:|---:|
| Original BF16 control | 6.716336741 | 1.000000000 | 0.000000000 | 100.0000% |
| INT3 General | 11.486864738 | 1.710287197 | 0.698415147 | 82.9545% |
| QMR-300 General | 14.651492957 | 2.181470870 | 1.008337463 | 72.1591% |

Resident BF16 exactly matches the verified native streaming-source reference.
This uses the existing separately hashed native driver/cached libraries, not an
external Transformers/PyTorch oracle or a new application build. Numerical
API cache behavior remains distinct from the primary generation configuration.
Composite numerical fidelity70.7121% INT3/58.9999%QMR300 is not intelligence.
Mean native relative Frobenius error0.2265874112 INT3 versus0.2269777252 QMR300
does not predict the mixed behavioral ordering or KL/PPL divergence. Compression
times126,061ms INT3 and971,573ms QMR300 are single-run forge measurements.

All169matrices per representation have deterministic sampled-row diagnostics:
<=64rows/allcolumns reconstruction and top16spectra on<=64x128submatrices,seed42.
These are not full ranks, activation sensitivity or causal layer ablations.
QMR outer operators:128INT3,35INT2,3INT4,2ECHO-corrected and1ternary; vectors
are separate. QMR300 denotes complete-artifact BPP, not uniform3bit weights.
Per-role errors, worst sampled tensors and parameter counts are archived in
diagnostics/allocation-reconstruction-summary.json with exact diagnostic hashes.

## Performance and memory

| Representation | Suite | Mean TTFT ms | Mean decode tok/s | Mean end-to-end tok/s | Generated tokens |
|---|---|---:|---:|---:|---:|
| original | titan-suite-v1 | 4266.55 | 10.740 | 3.961 | 436 |
| original | chimera-suite-v1 | 4298.85 | 11.588 | 3.617 | 483 |
| original | scribe-suite-v1 | 8120.42 | 9.977 | 3.927 | 1380 |
| int3-general | titan-suite-v1 | 4624.40 | 10.951 | 4.319 | 444 |
| int3-general | chimera-suite-v1 | 2717.54 | 19.213 | 6.917 | 377 |
| int3-general | scribe-suite-v1 | 9718.96 | 5.961 | 2.751 | 6629 |
| qmr300-general | titan-suite-v1 | 3803.26 | 13.952 | 4.814 | 465 |
| qmr300-general | chimera-suite-v1 | 4577.74 | 10.440 | 3.960 | 482 |
| qmr300-general | scribe-suite-v1 | 11001.82 | 6.819 | 2.457 | 2763 |

| Artifact | Suite | Observed kernel peak working-set bytes | Sampled GPU dedicated bytes |
|---|---|---:|---:|
| int3_hadamard | chimera-suite-v1 | 1750286336 | 923828224 |
| int3_hadamard | scribe-suite-v1 | 1750249472 | 923828224 |
| int3_hadamard | titan-suite-v1 | 1750446080 | 923828224 |
| original-bf16 | chimera-suite-v1 | 7368212480 | 3448799232 |
| original-bf16 | scribe-suite-v1 | 7368327168 | 3455074304 |
| original-bf16 | titan-suite-v1 | 7367880704 | 3448799232 |
| qmr-300 | chimera-suite-v1 | 1697452032 | 823001088 |
| qmr-300 | scribe-suite-v1 | 1697607680 | 823001088 |
| qmr-300 | titan-suite-v1 | 1697148928 | 823001088 |

Working-set counters preserve observed lifetime peaks; GPU samples are ten-second
lower bounds, not exact allocation peaks. Whole-device NVML includes other apps;
weight residency differs from allocated VRAM. Zero reported KV peak is uninstrumented,
not zero memory. Different response lengths/caps/loops and monitoring prevent
a compression-only speed advantage claim. One run, no uncertainty estimate.

## Adaptive decision and preserved loader anomaly

The canonical agent-agnostic policy checkpoint binds all9initial reports and
all3artifact digests: no TITAN>=9/12,CHIMERA>=9/12 or SCRIBE>=12/16 result.
The generated plan is skip-specialization, maximum0specialized compressions.
No LaTeX or QMR275General artifact was created; no transfer effect is inferred.

BF16 MICRO M11 attempt1 failed before generation with a native CRC mismatch.
Full artifact SHA256 remained unchanged and independent native streamed CRC
verification passed. Preserve the failed prompt/empty JSON/stderr and successful
attempt2; completed M01-M10 and all primary suites were reused, not rerun.
The cause is unknown. This does not resolve the historical24B incident or prove
universal loader reliability. Publication includes the anomaly and raw evidence.
Private controller recovery also corrected a previous-proof filename and a
post-evaluation metadata-helper name; completed scientific work was reused.

## Publication and reproduction

Target [SmolLM2-1.7B QMF repository](https://huggingface.co/ShamelesAbyss/SmolLM2-1.7B-Instruct-QMF).
Verified revision c036c0f10f4623efc3d54da6c82704e21b795310: all three QMF files
passed full anonymous size/SHA256 readback; 327 metadata files and collection
membership verified. Collection: 10 repositories,31 QMF files,71,409,615,633 bytes.
Exact identities and readbacks are recorded in public-verification.json. Native
loading commands and recovery instructions are in MODEL_CARD.md, with original
configuration/tokenizer/license sidecars on the verified HF revision.
Git contains evidence, not weights. Primary path-only exports retain source and
publication hashes; raw response bytes and historical135M/360M data remain unchanged.
See [reproduction](GENESIS_REPRODUCTION.md) and the final durable handoff for
workspace commands. Never trust a partial run, change matched settings to improve
a score, or bypass an integrity/policy failure.
