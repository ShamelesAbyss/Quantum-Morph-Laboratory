---
license: apache-2.0
base_model: HuggingFaceTB/SmolLM2-1.7B-Instruct
base_model_revision: 31b70e2e869a7173562077fd711b654946d38674
base_model_relation: quantized
pipeline_tag: text-generation
tags:
- quantum-morph-laboratory
- qmf
- qmr
- quantized
- experimental
---

# SmolLM2-1.7B-Instruct — native QMF research bundle

![Quantum Morph Laboratory](assets/qml-logo.svg)

PROJECT GENESIS WAVE II: DIVERGENCE. Published by **ShamelesAbyss**.
Original source: https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/tree/31b70e2e869a7173562077fd711b654946d38674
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
| Original BF16 control | 3422990473 | 16.001111 | 6/12 | 5/12 | 6/16 | 50/63 | 0/40 | 0 | 1.000000 |
| INT3 General | 695676779 | 3.252011 | 7/12 | 2/12 | 2/16 | 37/63 | 6/40 | 5 | 1.710287 |
| QMR-300 General | 641744690 | 2.999900 | 6/12 | 4/12 | 2/16 | 38/63 | 2/40 | 2 | 2.181471 |

Original precision is a published BF16 QMF reference. All three use identical
frozen suites, greedy decoding, INT8 KV,
GPU-hybrid, context2048 and maximum1024 generated tokens. Windows11,
i9-14900HX,32GiB RAM, RTX4070 Laptop/Vulkan; ten-worker/ten-logical-CPU limits.
Actual residency, fallbacks, TTFT and decode/end-to-end rates are in each report;
hybrid execution includes host work. One run per representation, no statistical
or speed-superiority claim. Native version 0.11.0, controller-recorded
native source commit 0fc2b5c62fb2e6c21fd3622c497bb48e559f0258. Sampled diagnostics use source commit
062e2e2e520317efbc0e666fa2cc690fc8174cdc. Implementation/evidence checkpoint 5e4c39d7aa7acf22e323289474adffdfe12c0f75 is not a claim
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
| `original-bf16.qmf` | 3422990473 | `6922c2c1c18654a87294c83e403956821015825c24c2938b353c7221f7cc4632` |
| `int3-general.qmf` | 695676779 | `218b981ce08455c2574aff03e4ee9f94324374eee28b9cc34c9e59c6efadb20d` |
| `qmr-300-general.qmf` | 641744690 | `01913c4539271b7457e05581e23c61782b8b6725c9991fb3c362d6133354ecec` |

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
SCRIBE files. MICRO adds 36 generations: 30 elementary objective contracts and
6 unscored short coherence/explanation outputs across three representations.

| Representation | Strict objective results | Qualitative prompts | Responses | Completion evidence |
|---|---:|---|---|---|
| original-bf16 | 7/10 | 2 unscored | 12 preserved | legacy_inferred_not_capped |
| int3-general | 4/10 | 2 unscored | 12 preserved | legacy_inferred_not_capped |
| qmr-300-general | 3/10 | 2 unscored | 12 preserved | legacy_inferred_not_capped |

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

## Memory, numerical control and adaptive decision

| Artifact | Suite | Kernel peak working-set bytes | Sampled GPU dedicated bytes |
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

GPU values are sampled lower bounds; whole-device NVML includes other applications. Zero reported KV peak is uninstrumented, not zero allocation. Rates and generation lengths remain in the nine primary reports; no compression-only speed superiority is claimed.

BF16 resident versus verified native streaming source: PPL=6.71633674135516, reference=6.71633674135516, KL=0, top1=1. This secondary native driver and cached-library provenance is distinct from the primary immutable executable, not an external Transformers/PyTorch oracle.

The canonical repository adaptive gate verified all nine initial reports and chose skip-specialization: no threshold qualified, so no LaTeX artifact was generated. See benchmarks/adaptive-specialization for every score and policy digest. INT3 gains two TITAN cases and loses one versus BF16; this is not a general quality improvement. QMR300 is smaller and scored higher than INT3 on CHIMERA, while INT3 has better numerical fidelity and TITAN. No dependable-use recommendation follows from these small fixtures.

## Preserved loader failure and recovery

Original BF16 MICRO M11 attempt-0001 stopped before generation with a native
QMF CRC-32 mismatch. Its empty native JSON, stderr and exact prompt are preserved
under benchmarks/load-anomaly. Full artifact SHA-256 remained unchanged and an
independent native streamed CRC verification passed. M11 was retried into a fresh
attempt-0002; M01–M10 and every completed primary suite were reused unchanged.
No weights were modified or recompressed. The cause remains unknown; successful
readbacks do not resolve the historical large-model CRC incident or prove universal
loader reliability. Never ignore an integrity error: preserve failed evidence and
verify the expected complete digest before any bounded retry.

The numerical set contains four fixed raw-text prompts,176 next-token positions;
it is not broad perplexity or an external runtime oracle. INT3 mean relative
Frobenius reconstruction error is0.2265874112; QMR300 is0.2269777252, despite
materially different logit distributions and mixed behavioral outcomes. Reconstructed
weight error alone does not establish capability preservation.

### In Loving Memory of Ashlan Haley Rapponotti

*June 21, 2003 – November 13, 2026*

For the beautiful woman who listened to my passions, believed in me, and made my world a happier place simply by being part of it.

Every creation, every discovery, and every milestone reached carries a piece of my heart dedicated to you.

**Forever loved. Forever missed. Forever remembered.** 💜
