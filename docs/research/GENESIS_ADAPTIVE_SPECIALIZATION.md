# GENESIS Adaptive Specialization Protocol

Adopted December 12, 2026. All development agents, including Codex, Ashlan,
Anti-Gravity, Perplexity, Manus and future agents, read the same repository policy.
Contributors and automation follow this shared governance as well.

## One authoritative policy

The sole machine-readable policy source is
[adaptive-specialization-v1.json](../../experiments/genesis/policies/adaptive-specialization-v1.json).
Threshold values, aggregation, applicability, conditional profile, required suites
and research guards are defined there. Other documents and templates reference
that file rather than maintaining independent threshold copies. Changes require
owner authorization and a versioned policy migration; preserve prior policy-bound
checkpoints and historical results. UTF-8/LF attributes preserve its byte identity.

The evaluator reads this repository file directly, records its SHA-256/version,
and has no caller-supplied threshold override. Qualification uses logical **ANY**
across initial representations and suites. Every qualifying representation/suite
is recorded with its score, denominator, artifact digest, report digest and reason.
Completeness of initial evidence is an input-integrity requirement, not a demand
that all suites achieve their thresholds. Missing evidence is an error, never an
unqualified result. MICRO is evaluated as usual but is not a qualification gate.

## Applicability and authorization

This policy applies starting with the next separately authorized SmolLM2-1.7B
campaign and subsequent authorized campaigns. It does not authorize acquiring that
model, beginning any campaign, adding a profile to the active 360M study or creating
an application release. Smol360 remains exactly BF16, INT3 General and QMR-300
General. Do not restart completed 135M or other historical experiments to apply
new thresholds retrospectively. Scope and acquisition authorization remain separate.

## Shared autonomous controller stage

[record-specialization-stage.ps1](../../experiments/genesis/controller/record-specialization-stage.ps1)
is the shared GENESIS controller checkpoint. It validates each initial QMF's
full-file SHA-256 and completed native reports, checks individual outcomes against
summaries and frozen runtime conditions, then invokes the canonical evaluator.
It rejects malformed, missing, duplicate, interrupted, wrong-artifact or wrong-policy
evidence and preserves existing output directories rather than overwriting them.
It emits verified score records, a policy-bound qualification checkpoint and a
programmatic next-stage plan. Every controller must consume that plan:

1. Finish the currently authorized general representations and their frozen suites.
2. Run the shared checkpoint using the [campaign template](../../experiments/genesis/templates/adaptive-campaign-v1.json).
3. A skip plan queues no specialized compression. Complete ordinary archival work.
4. A qualified plan queues one identical QMR-275 LaTeX artifact per identical
   configuration/calibration identity, not one duplicate per qualifying benchmark.
5. Evaluate the specialization with every established suite and analyze every
   qualifying benchmark separately, including positive and negative transfer.
6. Publish verified research to Hugging Face and GitHub, maintain the collection,
   verify integrity/CI/memorials, perform authorized cleanup, report and pause.

Do not use legacy unconditional five-profile controller recipes for a future
campaign. The checked-in template makes this checkpoint mandatory and routes the
conditional stage solely through its plan, not a manually assembled all-suite gate.
The active 360M private controller is intentionally not changed or restarted.

```powershell
pwsh -File experiments/genesis/controller/record-specialization-stage.ps1 -SelfTest
pwsh -File experiments/genesis/controller/record-specialization-stage.ps1 `
  -CampaignIndex NEW-CAMPAIGN-INDEX.json -EvidenceRoot AUTHORIZED-EVIDENCE-ROOT `
  -OutputDirectory NEW-QUALIFICATION-CHECKPOINT
```

The index contains the authorized model/revision and initial representations with
portable artifact/report paths and expected digests. Never substitute synthetic
self-test scores for native evidence. The controller stage performs no model
acquisition, compression, inference, network publication or cleanup itself; it
controls the next stage of the existing authorized GENESIS execution workflow.

## Calibration and scientific interpretation

Never calibrate on frozen questions, answers or near-duplicates. Record source,
corpus, normalized text and token identities, disjointness review and allocation
settings. Existing exact overlap checks are not proof that near-duplicates are
absent. Benchmark-informed calibration strategies are distinct exploratory
experiments; document their hypotheses and scope. A matched-bit general control
with equivalent token budgets is desirable, but requires separate authorization
when it adds an otherwise unauthorized compression profile.

LaTeX calibration is compression calibration, not training or fine-tuning.
Investigate reasoning, arithmetic, coding, formatting, instruction adherence,
generalization, document structure, editing, stability, numerical reconstruction
and cross-domain degradation. Do not assume LaTeX-only effects. Use the existing
sampled spectral/error diagnostics honestly: they do not measure full-matrix rank
or establish causal layer sensitivity. Preserve negative results and anomalies.
Improved native benchmark proxies do not establish increased intelligence or broad
capability. Distinguish exploratory selection effects from independent held-out
confirmation before making strong generalization claims.

## Regression and governance checks

The shared evaluator tests every representation/suite qualification independently,
exact boundaries, multiple simultaneous qualifiers, all-below cases and malformed
or incomplete evidence. Controller tests reject unsafe paths, altered summaries,
interrupted reports and wrong-policy checkpoints; they prove skip plans queue no
compression and multiple qualifiers share one artifact while retaining distinct
analyses and every required suite. Windows and Linux CI execute these tests without
models or GPUs. Existing repository policy, release-contract, frozen protocol,
memorial and dependency checks remain enabled.