# SmolLM2-360M: three-representation GENESIS study

Completed measurements December 12, 2026. This campaign contains exactly original
BF16, calibrated INT3 General and calibrated QMR-300 General. No QMR-275, LaTeX
calibration, additional model acquisition or application release was performed.
The earlier five-representation135M study is preserved unchanged.

## Source, integrity and reproducibility

[Official source](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct),
revision `a10cc1512eabd3dde888204e902eca88bddb4951`, Apache-2.0.
361,821,120 stored parameters,290 tensors. Original Safetensors723,674,912bytes,
SHA-256 `e6bffe7435d7ddc10fd3b9a9efd429dafbacb1cb17015fb5562664e7532bf86e`.
All original sidecars and weights matched pinned upstream Git/LFS identities.
Every QMF passed per-blob/whole-file CRC and full SHA-256 checks.
All290source/control tensors matched exactly, including lossless FP32 vector
storage. The original reference QMF is723,815,411bytes: container overhead makes
it slightly larger than source Safetensors, not a compression result.

All primary suites use the exact recorded135M executable SHA-256
`ab0af5f5491a5de302b9b4eb46c7b8304f73569ea8c55e49bf728ce7da966344`,
controller-recorded source0fc2b5c, native version0.11.0. Source attribution is
recorded build provenance, not proof of deterministic rebuild equivalence.
Windows11, i9-14900HX,32GiB RAM, RTX4070 Laptop8GiB/Vulkan; ten workers/ten
logical CPU affinity,6GiB free-RAM floor. Primary settings: GPU-hybrid,INT8 KV,
context2048,greedy,max1024generated tokens. All225linear operators were GPU
resident with zero linear CPU fallbacks in each representation; host attention,
norms and other hybrid work remain. MICRO uses the same frozen runner/fixture,
max128tokens and otherwise matched settings, with its documented legacy completion
guard. No EOS/token-ID/TTFT data is fabricated where the old generate JSON lacks it.

## Matched results, storage and control comparison

| Model / representation | Complete bytes | BPP | Source/QMF | TITAN | CHIMERA | SCRIBE | MICRO | Held-out PPL | PPL ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 135M original | 269145551 | 16.006871 | 0.9997x | 1/12 | 2/12 | 0/16 | 1/10 | 17.341353 | 1.000000 |
| 135M int3-general | 55232732 | 3.284852 | 4.8714x | 0/12 | 0/12 | 1/16 | 0/10 | 29.182864 | 1.682848 |
| 135M qmr300-general | 50442044 | 2.999936 | 5.3341x | 0/12 | 0/12 | 0/16 | 0/10 | 39.513652 | 2.278580 |
| 360M original | 723815411 | 16.003829 | 0.9998x | 4/12 | 4/12 | 2/16 | 2/10 | 7.958892 | 1.000000 |
| 360M int3-general | 147894928 | 3.270012 | 4.8932x | 2/12 | 2/12 | 2/16 | 0/10 | 13.084186 | 1.643971 |
| 360M qmr300-general | 135682695 | 2.999995 | 5.3336x | 1/12 | 1/12 | 2/16 | 0/10 | 18.630239 | 2.340808 |

TITAN/CHIMERA are native heuristic proxies. SCRIBE has16tasks/63literal checks,
not semantic mathematical correctness or TeX compilation. MICRO has10strict
objective contracts plus2unscored coherence prompts per representation. It is a
post-hoc exploratory floor study selected after the135M control, not a fresh
confirmatory holdout. One run per representation, no confidence interval or causal
scaling claim. Model dimensions/checkpoint training also differ; parameter count
is not the only changed factor. Matched135M measurements were reused, not rerun.

![Matched Smol135/360 storage and behavioral proxies](../../assets/charts/chart-genesis-smol-comparison.svg)

## Numerical findings and reconstruction

The held-out native numerical set contains four short fixed raw-text examples,
176next-token positions, separate from the general calibration corpus. It is not
a broad perplexity benchmark. General calibration uses6original QML documents,
196tokens, unchanged across INT3 and QMR300. It is activation-aware GPTQ/Hadamard
compression, not training or fine-tuning. Actual complete BPP differs, so this is
not a matched-bit comparison: QMR300 is12,212,233bytes smaller than INT3.

INT3: PPL13.084186, ratio1.643971, mean logit KL0.624422, top1agreement68.75%,
composite numerical fidelity64.7892%. QMR300: PPL18.630239, ratio2.340808,
KL0.958277, top1agreement57.3864%, composite numerical fidelity50.0533%.
These numerical percentages do not measure retained intelligence or task capability.

A secondary driver reused the native verified streaming-reference cache and
existing capability-evaluation API to measure the resident BF16 QMF directly.
PPL7.958892070557811 exactly matched streaming source, KL0, top1agreement100%
over this set. The driver/source/linked-library hashes are archived separately;
this is an independently loaded native execution path, not an external
Transformers/PyTorch oracle. No external reference runtime was installed. The
numerical API's existing KV behavior is preserved and distinguished from the
primary generation configuration. Numerical evaluation did not recompress weights.

Native forge reported mean relative Frobenius error0.227945(INT3) versus
0.228769(QMR300), despite materially different KL/PPL and TITAN/CHIMERA scores.
Sampled per-layer/role diagnostics preserve exact row indices, reconstruction
errors, outlier bins and fixed-seed top16 spectra of<=64x128source submatrices.
They are not full-matrix rank, activation sensitivity or causal importance.

Compared with135M,360M improves absolute source/quantized PPL and top1agreement.
Relative PPL degradation improves slightly for INT3, but worsens slightly for
QMR300(2.340808versus2.278580). Behavioral results improve on the primary suites,
while both compressed360M variants still score0/10MICRO. Larger scale does not
uniformly improve every resilience measure. These few fixed cases cannot establish
a universal compression law.

## Capability limitations and checker counterexamples

The360M BF16 control scores4/12,4/12,2/16; INT3 scores2/12,2/12,2/16; QMR300
scores1/12,1/12,2/16. SCRIBE literal checks pass44/63,36/63and39/63respectively.
More literal checks do not necessarily produce more complete-task passes.
Native numerical catastrophic-failure flags remain false despite weak behavior;
file integrity and numerical thresholds are not behavioral success gates.
INT3 has14/40token-capped cases and10loops; QMR300 has17caps and15loops,
versus2caps/2loops for BF16. Raw responses, individual outcomes, cap reasons and
scoring evidence are preserved. No generated code execution or mathematical
correctness is inferred from coherent text. None is recommended as a dependable
programming assistant. INT3 is the stronger of these two compressed research
variants on measured TITAN/CHIMERA/numerical criteria; QMR300 offers lower storage
with further degradation. The original remains the reference for investigations.

## Observed process memory and throughput

| Artifact | Suite | Maximum observed kernel peak working-set counter bytes | Sampled GPU dedicated peak bytes |
|---|---|---:|---:|
| int3_hadamard | chimera-suite-v1 | 701222912 | 221188096 |
| int3_hadamard | scribe-suite-v1 | 668504064 | 221188096 |
| int3_hadamard | titan-suite-v1 | 668463104 | 221188096 |
| original-bf16 | chimera-suite-v1 | 1773465600 | 1131442176 |
| original-bf16 | scribe-suite-v1 | 1773953024 | 1132093440 |
| original-bf16 | titan-suite-v1 | 1773629440 | 1131442176 |
| qmr-300 | chimera-suite-v1 | 657371136 | 221188096 |
| qmr-300 | scribe-suite-v1 | 656547840 | 221188096 |
| qmr-300 | titan-suite-v1 | 656310272 | 221188096 |

Counters are sampled every ten seconds: the kernel lifetime peak counter carries
prior peaks, but an unobserved terminal peak may still be missed. GPU dedicated
peaks are sampled lower bounds, not exact allocations or whole-device usage.
Whole-device NVML includes other applications. Native weight residency differs
from allocated VRAM; equal WDDM page usage for INT3/QMR does not erase their file
size difference. Zero uninstrumented KV-peak fields do not mean zero KV allocation.

| Representation | Suite | Mean TTFT ms | Mean decode tok/s | Median decode tok/s | Mean end-to-end tok/s |
|---|---|---:|---:|---:|---:|
| original | titan-suite-v1 | 4398.58 | 11.297 | 10.878 | 3.908 |
| original | chimera-suite-v1 | 4019.96 | 11.598 | 11.650 | 4.327 |
| original | scribe-suite-v1 | 8576.51 | 9.407 | 9.871 | 3.524 |
| int3-general | titan-suite-v1 | 7502.32 | 7.309 | 9.594 | 3.238 |
| int3-general | chimera-suite-v1 | 11801.23 | 6.335 | 4.288 | 2.637 |
| int3-general | scribe-suite-v1 | 12042.84 | 5.581 | 4.171 | 2.875 |
| qmr300-general | titan-suite-v1 | 18153.27 | 3.662 | 1.955 | 1.997 |
| qmr300-general | chimera-suite-v1 | 22856.28 | 1.978 | 1.974 | 0.969 |
| qmr300-general | scribe-suite-v1 | 46698.56 | 1.822 | 1.776 | 1.072 |

Timing is exploratory. Output length, repetition, caps, prompt length, warmup,
background monitoring and limited independent CPU compilation affect averages.
Do not infer a compression-only speed advantage from these unmatched generated
sequences. All native per-task timing values remain available for inspection.

## Recovery, research follow-up and scope

The published bundle includes all three QMFs, original tokenizer/configuration,
context-only runtime override, Apache license/attribution, manifests, all raw
outputs, calibration identities and native recipes. QMFs require native QML,
not Transformers or llama.cpp. Obtain software via the ordinary GitHub Releases
page and verify bundle SHA256SUMS.txt before loading. Native v0.11.1 supports the
SmolLM2 exporter metadata; the original publishedv0.11.0 may reject it.

```text
qml prepare-publication qmr-300-general.qmf
qml generate qmr-300-general.qmf --config runtime-config.json --tokenizer tokenizer.json --backend gpu-hybrid --kv-cache int8 --chat --prompt "Explain binary search." --max-tokens 256 --temperature 0
```

Future mathematical investigations should explain the near-equal reported mean
reconstruction errors but differing logit/behavior outcomes, inspect role/layer
allocation and outlier effects, improve independent held-out confirmation and
characterize strict-format versus semantic failure without rescoring old evidence.
The [adaptive policy](GENESIS_ADAPTIVE_SPECIALIZATION.md) applies to future
separately authorized campaigns. It did not add profiles here or authorize1.7B.
No further campaign may start after this closure without explicit owner direction.
## Verified public archive

[SmolLM2-360M QMF repository](https://huggingface.co/ShamelesAbyss/SmolLM2-360M-Instruct-QMF),
revision `d7a316b17697d152a668d0fdf0c9e5d88e0c5d4a`. All3files were fully streamed anonymously and matched exact
byte counts/SHA-256; 325metadata files were also read back. Official collection
membership and unchanged prior artifact digests were verified. Totals:9repositories,
28QMFs,66,649,203,691QMFbytes. Exact hashes, recovery manifests and file readback
evidence are committed under experiments/genesis-wave2/smol360. Scientific archive commit03a45512d9e5a9149317f403e677da5b5f4eb477 passed Windows,
Linux and dependency-policy CI48998084101 before cleanup.

## Verified local cleanup and final pause

Six redundant staging QMF copies were removed after both publication gates passed,
reclaiming exactly2,014,786,068logical file bytes. Original weights, allthree canonical
QMFs, sidecars, reusable calibration caches/checkpoints, tools and all unique evidence
remain. No prior campaign, global cache or personal data was touched. Automatic
approval review blocked the broader bulk cleanup; narrower staging-only cleanup
succeeded. See the file-level cleanup-manifest.json for exact initial/before/after
drive snapshots and retained scope. Free space at cleanup: C166437675008 bytes;D551569965056 bytes.

All Smol360 operations are complete and paused. No1.7B,DeepSeek or other model
was acquired. No application release was created. Future execution requires
explicit owner authorization and the shared repository-governed policy.
