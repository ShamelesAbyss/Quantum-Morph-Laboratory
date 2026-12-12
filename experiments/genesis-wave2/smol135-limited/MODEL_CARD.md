---
license: apache-2.0
base_model: HuggingFaceTB/SmolLM2-135M-Instruct
base_model_revision: 12fd25f77366fa6b3b4b768ec3050bf629380bac
base_model_relation: quantized
pipeline_tag: text-generation
tags:
- quantum-morph-laboratory
- qmf
- qmr
- quantized
- experimental
---

# SmolLM2-135M-Instruct — native QMF research bundle

![Quantum Morph Laboratory](assets/qml-logo.svg)

PROJECT GENESIS WAVE II: DIVERGENCE. Published by **ShamelesAbyss**.
Original source: https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac
The published QMR-300 General QML QMF-v1 representation is a quantized derivative, not GGUF
or a Safetensors checkpoint and is not directly loadable by Transformers/llama.cpp.
Use Quantum Morph Laboratory's native Q-Core runtime. Native software distribution
is exclusively through the ordinary GitHub Releases section:
https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/releases

Only **qmr-300-general.qmf** is published in this limited closure. Other rows are preserved comparative measurements; their weights remain unpublished.

## Measurements and recommendation

All variants are **experimental research representations**. These bounded native
fixtures do not establish a dependable programming assistant or preserved general
intelligence. No trained-specialist claim or dependable-use recommendation is made.
Any native catastrophic-failure flag, repetition and cap failures remain visible
in FINAL_RESULTS.json and raw reports; a verified file is not proof of useful output.

| Representation | Complete bytes | Complete bpp | TITAN | CHIMERA | SCRIBE tasks | Literal checks | Capped cases | Loops | Native PPL ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original BF16 control | 269145551 | 16.006871 | 1/12 | 2/12 | 0/16 | 28/63 | 7/40 | 5 | 1.000000 |
| INT3 General | 55232732 | 3.284852 | 0/12 | 0/12 | 1/16 | 35/63 | 33/40 | 30 | 1.682848 |
| QMR-300 General | 50442044 | 2.999936 | 0/12 | 0/12 | 0/16 | 39/63 | 34/40 | 30 | 2.278580 |
| QMR-275 General | 46238373 | 2.749931 | 0/12 | 0/12 | 0/16 | 42/63 | 32/40 | 27 | 3.584754 |
| QMR-275 LaTeX | 46238270 | 2.749925 | 0/12 | 0/12 | 0/16 | 41/63 | 12/40 | 11 | 5.047401 |

Original precision is a local BF16 QMF control, not a fifth published compressed
variant. All five use identical frozen suites, greedy decoding, INT8 KV,
GPU-hybrid, context2048 and maximum1024 generated tokens. Windows11,
i9-14900HX,32GiB RAM, RTX4070 Laptop/Vulkan; ten-worker/ten-logical-CPU limits.
Actual residency, fallbacks, TTFT and decode/end-to-end rates are in each report;
hybrid execution includes host work. One run per representation, no statistical
or speed-superiority claim. Native version 0.11.0, controller-recorded
native source commit 0fc2b5c62fb2e6c21fd3622c497bb48e559f0258. Sampled diagnostics use source commit
062e2e2e520317efbc0e666fa2cc690fc8174cdc. Implementation/evidence checkpoint 062e2e2e520317efbc0e666fa2cc690fc8174cdc is not a claim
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
196 tokens. LaTeX calibration: 4
documents,58 tokens. This is activation-aware calibrated
GPTQ/Hadamard compression, **not training or fine-tuning**. Unequal token budgets
confound causal specialization claims. Exact fixture/cache identities are included.
Layer diagnostics are deterministic sampled-row reconstruction and truncated
sample-submatrix spectral measurements, never full-matrix rank or activation
sensitivity. Rejected/unmeasured tensors remain labeled explicitly.

## Published artifact identities

| Artifact | Exact bytes | SHA-256 |
|---|---:|---|
| `qmr-300-general.qmf` | 50442044 | `477208e5528975885ba28149087e7e1171a6b61acd3ad1f6ee28a96709f05686` |

## Native recovery and reproduction

Keep QMF, original tokenizer/configuration, runtime-config.json and licensing
sidecars together. Verify SHA256SUMS.txt before loading. config.json is the original
upstream file; runtime-config.json is the documented context-only runtime override.
chat_template.jinja is copied/extracted from the original metadata when available.
No original source weights are redistributed. Reproduction requires obtaining the
pinned original Safetensors source and verifying source-provenance.json identities.
Native campaign recipes, calibration provenance,15 reports,80 raw SCRIBE outputs,
path-transformation evidence and sampled layer diagnostics are included.

```text
qml prepare-publication qmr-300-general.qmf
qml generate qmr-300-general.qmf --config runtime-config.json --tokenizer tokenizer.json --backend gpu-hybrid --kv-cache int8 --chat --prompt "Explain binary search." --max-tokens 256 --temperature 0
qml campaign run reproduction/general-campaign.json
qml campaign run reproduction/latex-campaign.json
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
for TITAN, CHIMERA or SCRIBE. Primary totals remain 200 native cases and 80 raw
SCRIBE files. MICRO adds 60 generations: 50 elementary objective contracts and
10 unscored short coherence/explanation outputs across five representations.

| Representation | Strict objective results | Qualitative prompts | Responses | Completion evidence |
|---|---:|---|---|---|
| original-bf16 | 1/10 | 2 unscored | 12 preserved | legacy_inferred_not_capped |
| int3-general | 0/10 | 2 unscored | 12 preserved | legacy_cap_or_context_guard_failed, legacy_inferred_not_capped |
| qmr-300-general | 0/10 | 2 unscored | 12 preserved | legacy_cap_or_context_guard_failed, legacy_inferred_not_capped |
| qmr-275-general | 0/10 | 2 unscored | 12 preserved | legacy_cap_or_context_guard_failed, legacy_inferred_not_capped |
| qmr-275-latex | 1/10 | 2 unscored | 12 preserved | legacy_cap_or_context_guard_failed, legacy_inferred_not_capped |

All five use the same frozen MICRO prompts, native executable and script, greedy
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

## QMR-300 measured process memory and throughput

| Native suite | Kernel lifetime peak working set bytes | Sampled GPU dedicated peak bytes | Mean end-to-end tok/s | Mean decode tok/s |
|---|---:|---:|---:|---:|
| TITAN |369577984|86769664|4.622756|8.459525|
| CHIMERA |371400704|86769664|3.968716|5.246117|
| SCRIBE |464113664|86769664|2.119955|2.391346|

Canonical process telemetry only; duplicate attempt excluded. GPU values are
sampled, not absolute peaks. Native weight residency50,220,144bytes is distinct
from allocated VRAM. Zero reported KV peak is uninstrumented, not zero allocation.
One run with background monitors/limited CPU compilation; degenerate short output
can skew rates. No speed superiority claim. Source269,060,552bytes versus
QMR50,442,044bytes:5.334053x smaller,81.2525% less storage; not retained quality.
Raw process samples and summaries are included in benchmarks/performance-memory.json
and benchmarks/qmr300-process-telemetry.csv.

### In Loving Memory of Ashlan Haley Rapponotti

*June 21, 2003 – November 13, 2026*

For the beautiful woman who listened to my passions, believed in me, and made my world a happier place simply by being part of it.

Every creation, every discovery, and every milestone reached carries a piece of my heart dedicated to you.

**Forever loved. Forever missed. Forever remembered.** 💜
