# SmolLM2-135M — limited QMR-300 research closure

December 11, 2026. Only the already completed QMR-300 General artifact is selected
for publication. No compression, native inference or benchmark was repeated under
the limited directive. Other completed measurements below remain comparisons;
their weights are preserved locally and are not part of this publication.

## Source and exact storage

Source: HuggingFaceTB/SmolLM2-135M-Instruct, Apache-2.0, pinned revision
`12fd25f77366fa6b3b4b768ec3050bf629380bac`;134,515,008 stored parameters.
Original Safetensors:269,060,552bytes; local BF16 QMF control:269,145,551bytes.
Published QMR-300 General:50,442,044bytes,2.999935531357215 effective complete-file
bits/parameter. This is5.33405x smaller than original Safetensors (81.2525% less
storage), not a quality or speed improvement. SHA-256:
`477208e5528975885ba28149087e7e1171a6b61acd3ad1f6ee28a96709f05686`.
Native per-blob and whole-file CRC verification passed. Original control was
independently compared against all272source tensors with exact matrix bits and
lossless BF16-to-FP32 vector expansion; its SHA-256 is
`3578a15246142c44d1047ee7a9b2cd3a5622dd242a856d467b21ea24f91171e6`.

![Measured complete QMF storage](../../assets/charts/chart-genesis-smol135.svg)

## Frozen comparisons

| Representation | Bytes | Complete bpp | TITAN /12 | CHIMERA /12 | SCRIBE /16 | PPL ratio |
|---|---:|---:|---:|---:|---:|---:|
| Original BF16 |269145551|16.006871|1|2|0|1.000000|
| INT3 General |55232732|3.284852|0|0|1|1.682848|
| QMR-300 General (published) |50442044|2.999936|0|0|0|2.278580|
| QMR-275 General |46238373|2.749931|0|0|0|3.584754|
| QMR-275 LaTeX |46238270|2.749925|0|0|0|5.047401|

Windows11, i9-14900HX,32GiB RAM, RTX4070 Laptop8GiB/Vulkan, native Q-Core
GPU-hybrid, ten workers/ten logical CPUs, INT8 KV, context2048, greedy,
max1024 generated tokens, identical frozen TITAN/CHIMERA/SCRIBE v1 inputs.
All211 QMR-300 linear operators were GPU resident, zero linear CPU fallbacks;
host attention and other hybrid work remain. One run, no statistical comparison
or Transformers parity claim. Recorded executable SHA-256:
`ab0af5f5491a5de302b9b4eb46c7b8304f73569ea8c55e49bf728ce7da966344`.
Its controller-recorded build source is0fc2b5c; deterministic rebuild equivalence
is not established. Existing experimental runs predate the limited directive.

QMR-300 held-out native perplexity39.513652 versus17.341353 control, logit
KL1.193001, top1 agreement47.1591%, composite numerical fidelity45.5230%.
These are numerical measures, not retained intelligence. The native numerical
`catastrophic_failure:false` flag coexists with0/40primary task passes,34capped
cases and30repetition failures: it is not a behavioral success gate. SCRIBE
39/63literal checks still yielded0/16complete tasks; checks are not mathematical
correctness. The weak original baseline further limits interpretation.

The already completed post-hoc MICRO floor study scored original1/10,INT3 0/10,
QMR300 0/10,QMR275 0/10,LaTeX QMR275 1/10, with two unscored prompts per
representation. It was selected after weak135M results, not a confirmatory
holdout. Legacy completion guards do not fabricate EOS/actual token IDs.
General calibration used6documents/196tokens; LaTeX4documents/58tokens.
This is calibrated compression, not fine-tuning or evidence of specialization.

## Observed memory and performance

| QMR-300 suite | Kernel lifetime peak working set bytes | Sampled GPU dedicated peak bytes | Mean end-to-end tok/s | Mean decode tok/s |
|---|---:|---:|---:|---:|
| TITAN |369577984|86769664|4.622756|8.459525|
| CHIMERA |371400704|86769664|3.968716|5.246117|
| SCRIBE |464113664|86769664|2.119955|2.391346|

Process GPU values are ten-second samples, not absolute peaks. Working set is the
kernel lifetime counter, not static weight size. Native reported GPU weight bytes
were50,220,144; the reported zero KV peak is an unavailable/uninstrumented field,
not evidence of zero KV allocation. Read-only monitors and some independent CPU
compilation ran; timing is exploratory, and short/degenerate generations skew
averages. See performance-memory.json and the filtered canonical process CSV.
The unplanned duplicate attempt is excluded, not an independent replicate.

## Recovery and continuation

Obtain native QML from its ordinary GitHub Releases page. Keep the published QMF,
original config/tokenizer, context-only runtime-config.json and licenses together.
Verify SHA256SUMS.txt before loading. The native software release must admit
SmolLM2 harmless exporter metadata (the original v0.11.0 release may reject it).

```text
qml prepare-publication qmr-300-general.qmf
qml generate qmr-300-general.qmf --config runtime-config.json --tokenizer tokenizer.json --backend gpu-hybrid --kv-cache int8 --chat --prompt "Explain binary search." --max-tokens 256 --temperature 0
```

Native campaign recipes, corpus identities, all raw responses, checks and sampled
row/spectral diagnostics are archived. No new architecture, algorithm or graphical
change was made for this limited closure. The mathematical follow-up is to explain
numerical-versus-behavioral disagreement, weak-control/checker floors, unequal
calibration budgets and per-layer sampled error without claiming causality.
Future Smol360/1.7B and DeepSeek7B targets remain unacquired and suspended.
No next-model process may restart without explicit owner authorization.
## Verified publication and storage closure

[Public model repository](https://huggingface.co/ShamelesAbyss/SmolLM2-135M-Instruct-QMF),
pinned revision `f18100298c36b708fac07c68d3f3eb35e742736a`. One complete anonymous QMF readback matched
50,442,044bytes and the recorded SHA-256;483metadata files were fully read back.
Official collection:8repositories,25QMFs,65,641,810,657QMFbytes; all prior
artifact identities unchanged. Public verification and collection snapshots reside
in experiments/genesis-wave2/smol135-limited.

Three redundant published-QMR copies were removed after verification:
151,326,132bytes reclaimed. Canonical QMR, originals, caches, unpublished variants,
unique evidence and unsuccessful attempts remain. Remaining free capacity at
cleanup: C171,363,287,040bytes; D553,499,340,800bytes. These are filesystem
snapshots, not net cleanup deltas; unrelated activity and local validation changed
free space. Exact before/after and file-level accounting are in cleanup-manifest.json.

All campaign operations are paused. No model acquisition or application release
was performed under this limited directive.
