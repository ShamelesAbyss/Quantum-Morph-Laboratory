---
license: apache-2.0
base_model: HuggingFaceTB/SmolLM2-360M-Instruct
base_model_revision: a10cc1512eabd3dde888204e902eca88bddb4951
base_model_relation: quantized
pipeline_tag: text-generation
tags:
- quantum-morph-laboratory
- qmf
- qmr
- quantized
- experimental
---

# SmolLM2-360M-Instruct — native QMF research bundle

![Quantum Morph Laboratory](assets/qml-logo.svg)

PROJECT GENESIS WAVE II: DIVERGENCE. Published by **ShamelesAbyss**.
Original source: https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/tree/a10cc1512eabd3dde888204e902eca88bddb4951
These three QML QMF-v1 artifacts include a BF16 reference and two quantized derivatives, not GGUF
or Safetensors checkpoints and not directly loadable by Transformers/llama.cpp.
Use Quantum Morph Laboratory's native Q-Core runtime. Native software distribution
is exclusively through the ordinary GitHub Releases section:
https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/releases

## Measurements and recommendation

All variants are **experimental research representations**. These bounded native
fixtures do not establish a dependable programming assistant or preserved general
intelligence. No trained-specialist claim or dependable-use recommendation is made.
Any native catastrophic-failure flag, repetition and cap failures remain visible
in FINAL_RESULTS.json and raw reports; a verified file is not proof of useful output.

| Representation | Complete bytes | Complete bpp | TITAN | CHIMERA | SCRIBE tasks | Literal checks | Capped cases | Loops | Native PPL ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original BF16 control | 723815411 | 16.003829 | 4/12 | 4/12 | 2/16 | 44/63 | 2/40 | 2 | 1.000000 |
| INT3 General | 147894928 | 3.270012 | 2/12 | 2/12 | 2/16 | 36/63 | 14/40 | 10 | 1.643971 |
| QMR-300 General | 135682695 | 2.999995 | 1/12 | 1/12 | 2/16 | 39/63 | 17/40 | 15 | 2.340808 |

Original precision is a published BF16 QMF reference. All three use identical
frozen suites, greedy decoding, INT8 KV,
GPU-hybrid, context2048 and maximum1024 generated tokens. Windows11,
i9-14900HX,32GiB RAM, RTX4070 Laptop/Vulkan; ten-worker/ten-logical-CPU limits.
Actual residency, fallbacks, TTFT and decode/end-to-end rates are in each report;
hybrid execution includes host work. One run per representation, no statistical
or speed-superiority claim. Native version 0.11.0, controller-recorded
native source commit 0fc2b5c62fb2e6c21fd3622c497bb48e559f0258. Sampled diagnostics use source commit
062e2e2e520317efbc0e666fa2cc690fc8174cdc. Implementation/evidence checkpoint 5e2759a4f5ee46929f546bf261a9134a471f63a9 is not a claim
that all completed benchmark data was already committed at that checkpoint.
The controller records the native build source; deterministic rebuild equivalence
is not established by this publication.
Reproduction requires a native build/release containing the recorded WAVE II
admission fixes. The original v0.11.0 release can reject harmless SmolLM2 metadata;
consult the native release notes rather than silently deleting model features.
The tested executable SHA-256 is recorded in recovery-manifest.json.

TITAN/CHIMERA are native heuristic proxies. SCRIBE has16 tasks/63 literal checks,
not semantic mathematical or executable correctness. PPL and composite numerical
fidelity are numerical measures, not retained intelligence. Full source/QMF sizes
include container overhead; BPP uses stored source-parameter count. Original
source, all native measurements and all response strings remain unchanged.

General calibration: 6 original documents,
196 tokens. This is activation-aware calibrated
GPTQ/Hadamard compression, **not training or fine-tuning**. No LaTeX calibration or trained specialization is part of this campaign. Exact fixture/cache identities are included.
Layer diagnostics are deterministic sampled-row reconstruction and truncated
sample-submatrix spectral measurements, never full-matrix rank or activation
sensitivity. Rejected/unmeasured tensors remain labeled explicitly.

## Published artifact identities

| Artifact | Exact bytes | SHA-256 |
|---|---:|---|
| `original-bf16.qmf` | 723815411 | `d078a20ebf8d32854bc01b4d595fc4b1f08f00443ef18112d7c774276581b1f2` |
| `int3-general.qmf` | 147894928 | `fe5a6c460f7bce09c8a6d519b2d7af8a3db3c33c9b153b7aa0ea1a4c2fe878e8` |
| `qmr-300-general.qmf` | 135682695 | `710dc5d4bc928498728c9e5570ccc86425701e903b89be53f584d4c6a54a34ef` |

## Native recovery and reproduction

Keep QMF, original tokenizer/configuration, runtime-config.json and licensing
sidecars together. Verify SHA256SUMS.txt before loading. config.json is the original
upstream file; runtime-config.json is the documented context-only runtime override.
chat_template.jinja is copied/extracted from the original metadata when available.
Original BF16 weight values are redistributed in QMF; the upstream Safetensors
file itself is not uploaded. Reproduction requires obtaining the
pinned original Safetensors source and verifying source-provenance.json identities.
Native campaign recipes, calibration provenance,9 reports,48 raw SCRIBE outputs,
path-transformation evidence and sampled layer diagnostics are included.

```text
qml prepare-publication int3-general.qmf
qml generate int3-general.qmf --config runtime-config.json --tokenizer tokenizer.json --backend gpu-hybrid --kv-cache int8 --chat --prompt "Explain binary search." --max-tokens 256 --temperature 0
qml campaign run reproduction/general-campaign.json
```

Run heavyweight reproduction sequentially with ten workers and sixGiB free RAM.
Use new output namespaces. Preserve source files and unfinished evidence.
Apache-2.0 governs source-model derivatives; QML software and original fixtures
are separately MIT licensed. Original upstream README, attribution and license
are included. No universal coding, reasoning, mathematical-accuracy or upstream
Transformers-parity claim is established by these fixtures.

## Supplementary MICRO Suite v1

This post-hoc exploratory floor study was selected after the 135M BF16 control's
weak primary-suite results. It is not a fresh confirmatory holdout or a replacement
for TITAN, CHIMERA or SCRIBE. Primary totals remain 120 native cases and 48 raw
SCRIBE files. MICRO adds 60 generations: 50 elementary objective contracts and
10 unscored short coherence/explanation outputs across five representations.

| Representation | Strict objective results | Qualitative prompts | Responses | Completion evidence |
|---|---:|---|---|---|
| original-bf16 | 2/10 | 2 unscored | 12 preserved | legacy_inferred_not_capped |
| int3-general | 0/10 | 2 unscored | 12 preserved | legacy_cap_or_context_guard_failed, legacy_inferred_not_capped |
| qmr-300-general | 0/10 | 2 unscored | 12 preserved | legacy_cap_or_context_guard_failed, legacy_inferred_not_capped |

All three use the same frozen MICRO prompts, native executable and script, greedy
temperature0, seed42, INT8 KV, requested GPU-hybrid, context2048, max128 generated
tokens and ten-worker/ten-logical-CPU limits. Exact response and strict JSON
contracts do not count substrings, case-folded answers or explanation wrappers.
Unscored prompts have no correctness or semantic score. No generated code ran.
The immutable legacy Smol native binary has no actual token-ID/finish telemetry:
only successful exit, fewer than128 generated tokens and a full128-token budget
fitting context permit its conservative legacy_inferred_not_capped guard. Finish
reason stays unavailable and observed generation completion stays null; no EOS,
TTFT or decode-only metric is fabricated. Modern native telemetry instead requires
actual EOS completion. Raw JSON and schema-specific evidence remain included.
Native generate JSON does not attest actual GPU residency; primary runtime
telemetry is a separate artifact-identified observation. Small synthetic scores
are not retained intelligence, broad capability or a causal scaling law.
See reproduction/MICRO_PROTOCOL.md and benchmarks/micro for exact fixtures,
checksums, prompts, all raw responses and path-only export provenance.

## Measured memory and BF16 numerical control

| Artifact | Suite | Kernel peak working-set bytes | Sampled GPU dedicated peak bytes |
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

Process GPU values are ten-second samples, not absolute peaks. Whole-device NVML includes other applications; reported weight residency is distinct from allocated memory. TTFT, decode and end-to-end rates are preserved in each primary report. Timing is exploratory with read-only monitoring and limited background CPU compilation; no speed superiority claim.

The BF16 resident QMF was compared with the independently loaded native streaming source reference using the existing verified QREF cache, identical held-out tokens and existing native evaluation API. BF16 reference PPL=7.95889207055781; resident PPL=7.95889207055781; meanKL=0; top1=1. This secondary driver and linked-library hashes are recorded separately; it is not an external Transformers/PyTorch oracle or the primary immutable executable. No external reference runtime was installed. See benchmarks/bf16-resident-versus-streaming.json.

### In Loving Memory of Ashlan Haley Rapponotti

*June 21, 2003 – November 13, 2026*

For the beautiful woman who listened to my passions, believed in me, and made my world a happier place simply by being part of it.

Every creation, every discovery, and every milestone reached carries a piece of my heart dedicated to you.

**Forever loved. Forever missed. Forever remembered.** 💜
