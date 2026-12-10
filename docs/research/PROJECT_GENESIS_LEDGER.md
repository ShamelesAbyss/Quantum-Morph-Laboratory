# PROJECT GENESIS research ledger

## Scope and baseline

Owner-authorized model campaigns and archival refinement on v0.11.0 ASCENSION,
source 787a3c85b8f33b99f8bfc3c8741bc19d0a2a90c9; initial main
0620d7b43d6fc1a6829795565e28b3b6abba201c. No application redesign, historical
campaign restart or software release merely for model publication.
The working clone is independent. The previous checkout is strictly off-limits.

Initial anonymous inventory: six model repositories and six collection members.
Anonymous metadata reconciliation confirmed 20 QMF artifacts totalling exactly
63,323,425,796 bytes, each with an authoritative LFS SHA-256. The pinned snapshot
is in `experiments/genesis/hf-inventory-before.json`.

## Active claim

Qwen/Qwen2.5-Coder-1.5B-Instruct, revision
2e1fd397ee46e1388853d2af2c993145b0f1098a. No overlapping local QML compression
process was observed. Only metadata for subsequent candidates has been acquired;
no subsequent model weights may be acquired before this campaign is completed.

Use the verified native v0.11.0 distribution, maximum ten compression workers,
six GiB RAM floor, initial context 2048, INT8 KV, streaming reference and durable
calibration/checkpoints. General and LaTeX activation calibration are experiments,
not training or evidence of a LaTeX specialist. Preserve the frozen SCRIBE suite.

## Evidence and current limits

Actual workstation: Windows 11, i9-14900HX, 32 logical processors, approximately
31.78 GiB installed RAM, NVIDIA RTX 4070 Laptop GPU with 8188 MiB usable VRAM.
NVML responds; antivirus and real-time protection are enabled. Initial measured
available RAM was approximately 16.3 GiB; free D: capacity exceeded 569 GB.
Bounded synthetic GPU/storage preflight passed: three repeated GPU runs, matching
storage rereads, and native WGPU Hybrid/Vulkan routing on the physical RTX 4070
with 15 resident operators and zero CPU fallback operators. This is a smoke test,
not a hardware stress certification or foundation-model quality measurement.
The original checkpoint is 3,087,467,144 bytes; SHA-256
`c1b9b30e907950516ba3c646bdf570d8084c25a6410a0cdca80cf04b11bc13a8`
matches the pinned upstream LFS digest and the source is read-only.
Native admission accepted Qwen2, 28 layers, hidden size 1536, vocabulary 151936.
The general INT3/QMR-275 campaign has produced both verified artifacts and is
running matched task evaluation. General calibration used six documents and
196 tokens, corpus SHA-256
`0aed21d641953c10a7f84dfcf05bf72967a1a668763d3728b7e97c40f406751b`.
A derived runtime configuration changes only maximum context to 2048; the
upstream configuration is preserved. All three suites use 1024 maximum generated
tokens, deterministic native suite decoding, INT8 KV and GPU-hybrid execution.
The planned LaTeX-calibrated QMR-275 comparison uses the same evaluation settings.
Built-in general and LaTeX corpora are not token-budget matched: any comparison
is descriptive and cannot isolate a causal domain-calibration benefit.
Initial completed results: INT3 is 627,748,445 bytes (3.2531846 complete bpp),
TITAN 7/12, CHIMERA 7/12, SCRIBE 1/16 all-check-passing tasks and 38/63 literal
checks, one repetition loop. QMR-275 is 530,650,960 bytes (2.7499957 complete bpp);
its task evaluation is pending. Native reference-fixture perplexity ratios are
1.11838 (INT3) and 1.23189 (QMR); these are not task capability scores.
The source and two QMF digests are recorded in the GENESIS evidence directory.
Raw INT3 outputs and portable benchmark reports are preserved under
`experiments/genesis/coder15/general`; local originals remain unchanged.
The [non-executing review](../../experiments/genesis/semantic-review.json) records
literal-check false negatives and false positives separately. In particular,
SCRIBE-10 passes the native checks despite an unrequested leading backslash;
SCRIBE-14 has a correct derivative despite failing a literal notation check.
The original-precision native BF16 control has now completed. Its converted QMF
is 3,087,774,447 bytes and passes whole-file CRC/SHA verification; the original
Safetensors checkpoint remains unchanged. Matched results so far:

| Representation | TITAN /12 | CHIMERA /12 | SCRIBE all-check tasks /16 | Literal checks /63 | SCRIBE token-cap cases |
|---|---:|---:|---:|---:|---:|
| Original-precision BF16 | 8 | 7 | 2 | 44 | 0 |
| General INT3 | 7 | 7 | 1 | 38 | 1 |
| General QMR-275 | 5 | 4 | 1 | 30 | 4 |

These are native heuristic/structural outcomes on small fixed suites, not
independently established retained intelligence. The native BF16 reference is
not an independent Transformers parity check. One greedy run per representation
does not establish statistical performance differences. Raw reports retain
timing definitions, exact prompts, output text, input hashes and generation IDs.

Separate bounded functional checks compiled the unchanged generated Rust
factorial functions: BF16 and INT3 pass 6/6 inputs; QMR-275 passes 2/6 despite a
native heuristic pass. This is one function with six inputs, not a general coding
benchmark. Identical BF16/INT3 code shared its compiled binary. Exact untrimmed
SCRIBE-10 editing passes BF16 but fails INT3/QMR because of an extra backslash.
No generated TeX or Python was executed; these measures do not replace or alter
native checker scores. See `coder15/functional` and `coder15/exact-edit-review.json`.

LaTeX calibration completed with four documents and 53 tokens (general: six and
196). Both exported compact JSON arrays match native corpus SHA-256 provenance.
LaTeX QMR-275 compression/evaluation is active. One less aggressive existing
QMR-300 rung is planned after this sequence because QMR-275 underperformed INT3.
This is an exploratory profile choice informed by current results, not a new
independent final test set. No additional conventional baseline, algorithm or
model acquisition is involved. No new-model publication has completed yet.

SCRIBE has sixteen tasks and 63 deterministic structural checks. These are not
mathematical correctness scores. Windows isolated TeX compilation is unavailable;
no unsandboxed compiler fallback is authorized. The historical Liquid 24B
integrity incident remains unresolved and untouched.
