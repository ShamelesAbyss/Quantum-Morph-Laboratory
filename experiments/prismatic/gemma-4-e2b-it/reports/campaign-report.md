# Research campaign report — prismatic-gemma-4-e2b-it-general

| Field | Value |
|---|---|
| Campaign ID | `prismatic-gemma-4-e2b-it-general-1797300175` |
| QML version | 0.12.3 |
| Source model | google/gemma-4-E2B-it |
| Source revision | 4adf15748de9e1a0097b6274cee9c15836c41c37 |
| Backend / KV cache | gpu / int8 |
| Reference evaluation | streaming |
| Calibration | GPTQ calibration |
| Benchmarks | not run |
| Runs | 1 |

## Stages

| # | Stage | Status | Detail |
|---|---|---|---|
| 1 | Source inspection | completed | 1 file(s), 9.54 GiB, 5123178979 parameters, SHA-256 recorded |
| 2 | Architecture admission | completed | gemma4 — 35 layers, hidden 1536, vocab 262144, hybrid |
| 3 | Reference evaluation | completed | streaming BF16 reference logits (verified cache published) |
| 4 | Calibration | completed | streaming GPTQ calibration |
| 5 | Compression | failed | engine failed (exit code: 1); see logs/ladder-run1.log |
| 6 | Artifact integrity verification | blocked | requires stage 5 (Compression) |
| 7 | Numerical evaluation | blocked | requires stage 6 (Artifact integrity verification) |
| 8 | Automated model benchmarks | blocked | requires stage 6 (Artifact integrity verification) |
| 9 | Runtime performance testing | blocked | requires stage 6 (Artifact integrity verification) |
| 10 | Scientific report generation | running |  |
| 11 | Recovery-bundle construction | pending |  |
| 12 | Research archival | pending |  |

## Profiles

| Profile | Status | Size (MiB) | bpp | PPL ratio | KL | Top-1 | Cosine | Eval tok/s | Bench pass | TTFT ms |
|---|---|---|---|---|---|---|---|---|---|---|
| INT3_HADAMARD | Failed | not measured | not measured | not measured | not measured | not measured | not measured | not measured | not measured | not measured |
| QMR-300 | Pending | not measured | not measured | not measured | not measured | not measured | not measured | not measured | not measured | not measured |

## Independent benchmark suites

| Profile | Suite | Status | Passed / total | Evidence |
|---|---|---|---|---|

## Failures

- **INT3_HADAMARD**: model payload error: tensor "model.language_model.embed_tokens_per_layer.weight" requires 18790481920 bytes, exceeding per-tensor budget 8589934592 bytes

## Warnings

- run 1: not completed: INT3_HADAMARD, QMR-300 — Resume retries them

## Method notes

- Numerical metrics compare each artifact against the reference logits computed (or reused from a verified cache) for this source; see the QML ladder documentation.
- Throughput figures are measured on the host and backend that ran this campaign (see `environment.json`). They are not transferable to other hardware.
- `not measured` marks values the engine did not report; nothing is estimated.
- Environment: `environment.json`. Source provenance: `source-manifest.json`. Full logs: `logs/`.
