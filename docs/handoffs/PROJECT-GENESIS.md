## PROJECT GENESIS SmolLM2 sequence — formally CLOSED (December 12, 2026)

SmolLM2-1.7B archive commit `0ead13d2575b0631a2a72315fdcf9b2d195e30a8` passed Windows,
Linux, and dependency-policy CI (run `49033093249`). All 10 HF repositories (`31`
QMFs, `71,409,615,633` bytes) and `SmolLM2-1.7B-Instruct-QMF` revision
`c036c0f10f4623efc3d54da6c82704e21b795310` are independently verified. Audited staging-only
cleanup removed 3 redundant staging QMFs (`4,760,411,942` bytes reclaimed;
`experiments/genesis-wave2/smol1700/cleanup-manifest.json`), retaining original weights,
canonical QMFs, calibration caches, checkpoints, adaptive qualification evidence, and all
raw outputs. The GENESIS SmolLM2 sequence (`135M`, `360M`, `1.7B`) is formally CLOSED,
and `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` is transferred to PROJECT CONVERGENCE
Wave I rather than auto-launching under GENESIS.

## SmolLM2-1.7B: measurements and HF verification complete — December 12, 2026

Owner-authorized original BF16 / INT3 General / QMR-300 General only. Source
31b70e2e869a7173562077fd711b654946d38674, Apache-2.0. All 218 source/control
tensors are bit-exact. T/C/S: BF16 6/5/6, INT3 7/2/2, QMR300 6/4/2
(denominators12/12/16); MICRO7/4/3 of10, plus2unscored each. Nine primary
suites/120cases,36MICRO outputs and all3diagnostics are complete. Native numeric
PPL6.716336741/11.486864738/14.651492957; BF16 streaming/resident exact, KL0,
top1=1. Canonical adaptive checkpoint bound all9reports and3artifact hashes;
no independent threshold qualified, so specialized compression count is0.

HF ShamelesAbyss/SmolLM2-1.7B-Instruct-QMF revision
c036c0f10f4623efc3d54da6c82704e21b795310 passed all3full anonymous QMF SHA256/size
readbacks,327metadata readbacks and official collection membership. Collection
10repositories/31QMFs/71,409,615,633bytes; every prior artifact identity preserved.
Exact bytes/hashes, raw primary/MICRO outputs, sampled allocation/reconstruction,
memory/performance, configuration/provenance and reproduction are archived under
experiments/genesis-wave2/smol1700. Dedicated1.7B and three-checkpoint family
reports/charts preserve historical135M/360M measurements unchanged.

BF16 MICRO M11 attempt1 failed before generation with a loader CRC mismatch.
Complete SHA256 stayed unchanged, independent streamed CRC passed, and missing
M11 succeeded in attempt2; completed work was reused. Failed evidence is public;
cause remains unknown and the historical24B incident remains unresolved. Private
orchestration recovery corrected a previous-proof pathname and a post-evaluation
metadata-helper name; no scientific/native workload was unnecessarily repeated.

No application engine/algorithm/dependency/version change or new release.
Both memorial tails retain SHA256
532240ed8011deb2a90749058417954b54a65764cd2668049eb7bf40c681713b.
Remaining closure: validate/push GitHub evidence, verify Windows/Linux/dependency
CI, then audited redundant1700staging-only cleanup and final bookkeeping/report.
Preserve source/canonical QMFs/caches/checkpoints/unique evidence. No subsequent
model/profile is authorized. Earlier active/next-model statements below are
historical and do not restart completed work.

## Smol360 final closure — PAUSED

HFpublication and GitHub scientific commit03a4551/CI48998084101 verified.
Six redundant staging QMFs removed;2,014,786,068bytes reclaimed. Canonical models,
original source,caches/checkpoints and evidence retained. See dedicatedreport,
cleanup-manifest.json and HANDOFF.md. No further model/profile/release authorized.

## Smol360 completed measurements and verified HF publication — December12,2026

Exactly BF16/INT3General/QMR300General completed all9native primary suites and
36MICROgenerations. ScoresT/C/S:4/4/2,2/2/2,1/1/2;denominators12/12/16.
MICRO2/10,0/10,0/10 with2unscored outputs each. All290BF16/source tensors match
exactly; residentBF16matches verified streaming reference PPL7.958892,KL0,top1=1.
HFrevision`d7a316b17697d152a668d0fdf0c9e5d88e0c5d4a`;all3artifacts/325metadatafiles anonymously read back.
Collection9repositories/28QMFs/66,649,203,691bytes. See the dedicated Smol360
report and experiments/genesis-wave2/smol360. GitHubCI and audited cleanup remain
the closure gates. No other model,profile or application release was started.

## Prospective adaptive specialization policy — December 12, 2026

All agents and future authorized controllers share the repository policy
`experiments/genesis/policies/adaptive-specialization-v1.json`. Its independent
ANY qualification and conditional next-stage plan replace any simultaneous
all-suite quality gate. Use the shared `record-specialization-stage.ps1` and
template; see `docs/research/GENESIS_ADAPTIVE_SPECIALIZATION.md`. This applies
from the next separately authorized1.7Bcampaign, not the active360Mthree-profile
run or historical experiments. No new model acquisition or release is authorized.

## Limited WAVE II closure — December 11, 2026

One completed SmolLM2-135M QMR-300 General artifact is published as a negative
research result:50,442,044bytes,2.999936bpp;TITAN0/12,CHIMERA0/12,SCRIBE0/16.
All existing five-representation results and raw evidence are preserved. Full
methodology, memory/performance and recovery appear in the Smol135 limited
research record and experiments/genesis-wave2/smol135-limited. The official
collection now contains8repositories/25QMFs/65,641,810,657bytes. Later targets
remain unacquired; queued controllers are disabled. Resume only after explicit
owner authorization. Ashlan's release and dependency changes remain intact; no
application release was made for this closure. Historical entries below remain
unchanged and do not authorize additional operations.

## Final archival verification and pause

Hugging Face final revision: 4bbaf6923f81fa54ffae6f21982c9e19a83db4b6. Anonymous public checks
verified all four remote LFS sizes/digests and HTTP 200 responses, plus full
SHA-256 readbacks of all 184 metadata/evidence files. Collection membership is
verified: 7 repositories /24 QMFs /65,591,368,613 bytes. Native recovery sidecars,
Apache-2.0 licensing, pinned source attribution, tokenizer, config and checksum
manifest are included. See experiments/genesis-archival-manifest.json and the
publication/anonymous-verification.json evidence. Research checkpoint:
0ce2c53458c334b1d27855289c57d4630c8dbbe6. Its README navigation failed the strict
policy gate; corrected to a local model catalog without weakening the policy.
Standalone policy tests now pass 6/6, release-contract tests 11/11, formatting
passes. Final commit CI is verified separately after push; do not mistake the
failed intermediate run48688437714 for a successful final validation.

Authorized cleanup removed only four byte-identical publication-staging QMF
copies after checking both remote and canonical identities: exactly
2267942817 bytes reclaimed. Canonical four compressed artifacts,
BF16 reference, original read-only source, both reusable calibration/reference
caches, checkpoints and unique evidence remain intact. GENESIS directory snapshot
total: 9280682322 logical bytes. C free:
181979480064 bytes; D free:
559891800064 bytes. See storage-conservation.json for
per-directory totals and measurement time; logical lengths differ from allocated
disk space, and OS drive changes may include unrelated activity.

All GENESIS operations are PAUSED. No new application release was created.
The previous checkout and all unrelated campaigns remain off-limits. The next
candidate, Qwen/Qwen3-4B-Instruct-2507, has metadata only and requires explicit
owner authorization and compatibility/resource preflight before acquisition.
Do not rerun old orchestration scripts: one includes compression. The exact
continuation workspace is D:\QML-GENESIS\repository; first commands are:

```powershell
Set-Location D:\QML-GENESIS\repository
git status --short
git log -1 --format=%H
Get-Content docs/handoffs/PROJECT-GENESIS.md
Get-Content experiments/genesis/campaign-registry.json
Get-Content D:\QML-GENESIS\audit\FINAL-GENESIS-HANDOFF.json
```

These are read-only continuation checks, not authorization to start another model.
The final private audit handoff records the final Git SHA and CI evidence after
push. Mathematical/engineering requests remain future work in the AXIOM ledger.

## GENESIS final campaign results — 2026-12-10

All five representations completed TITAN Suite v1, CHIMERA Suite v1 and SCRIBE
Suite v1: 200 native cases and 80 preserved SCRIBE raw outputs. QMR-300 was not
recompressed. Its interrupted TITAN log is preserved separately; only that
incomplete suite was rerun in full, followed by the outstanding two suites.

| Representation | Bytes | Complete bpp | TITAN /12 | CHIMERA /12 | SCRIBE tasks /16 | Literal checks /63 | Factorial inputs /6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 reference | 3087774447 | 16.001792 | 8 | 7 | 2 | 44 | 6 |
| INT3 general | 627748445 | 3.253185 | 7 | 7 | 1 | 38 | 6 |
| QMR300 general | 578893650 | 3.000004 | 7 | 6 | 2 | 38 | 2 |
| QMR275 general | 530650960 | 2.749996 | 5 | 4 | 1 | 30 | 2 |
| QMR275 LaTeX | 530649762 | 2.749989 | 5 | 3 | 2 | 42 | 6 |


Settings: stable QML 0.11.0, Windows 11, i9-14900HX, RTX 4070 Laptop/Vulkan,
GPU-hybrid (197 resident linear operators, zero linear CPU fallbacks), INT8 KV,
context 2048, greedy decoding, maximum 1024 tokens, ten logical CPU affinity.
Native heuristic and literal scores do not measure retained intelligence or
mathematical correctness. One run per representation; timing is exploratory.

INT3 is the quality reference. QMR-300 improves general QMR-275's TITAN/CHIMERA
scores from 5/4 to 7/6 for 48,242,690 additional bytes (9.1%); it is 7.8% smaller
than INT3. This is the best general-task QMR tradeoff in this pilot, not evidence
of a dependable programming assistant. Both general QMRs fail four of six compiled
factorial inputs despite a native checker pass. QMR-300 also emits a wrong
product-rule derivative and an extra backslash in exact editing, and loops once
in TITAN. LaTeX QMR is an experimental calibration study, not a trained specialist.
Its 53-token calibration versus 196 general tokens confounds causal domain claims.
No upstream Transformers parity, independent final holdout, broad coding score or
TeX compilation was established. Historical native measurements remain intact.

All four verified compressed artifacts are published in the native
[model repository](https://huggingface.co/ShamelesAbyss/Qwen2.5-Coder-1.5B-Instruct-QMF).
The official collection now contains seven model repositories, 24 QMF artifacts
and exactly 65,591,368,613 QMF bytes; all prior twenty digests are unchanged.
Exact sizes, hashes, numerical ratios, raw reports, checker counterexamples and
compiled probes are in experiments/genesis/coder15. No new application release
or application implementation change was required. Four evidence integration
guards passed full Windows/Linux CI on d1d6933 (run 48654795236).

Continuation is PAUSED. The next candidate is Qwen3-4B-Instruct-2507, metadata only,
subject to explicit owner authorization and compatibility/resource preflight.
Do not acquire it or start another campaign. Future mathematical and engineering
requests are recorded in docs/research/PROJECT_AXIOM_INVESTIGATIONS.md.

## Preserved earlier campaign checkpoints (historical)

# PROJECT GENESIS durable handoff

## 2026-12-10 — independent execution checkpoint

Owner-authorized scope is the supplied GENESIS directive, superseding obsolete
milestone assignments. Software remains v0.11.0 ASCENSION. No application source,
algorithm, renderer, frozen suite, published release or original model was changed.

Independent main clone established in the dedicated GENESIS repository directory.
The previous checkout is strictly off-limits. The existing audit directory and
historical Liquid 24B attempts are preserved. Operations roles and campaign claims
are recorded in AGENTS, the always-applied rule, operations guide and research ledger.

Completed: verified stable native executable/checksums; bounded synthetic GPU and
storage smoke; anonymous six-repository, 20-QMF, 63,323,425,796-byte inventory;
Apache-2.0/pinned-revision/configuration/tokenizer/tensor-layout admission; original
1.5B checkpoint size and official SHA-256 verification; read-only source protection.
Only the first model's weights were acquired. No later-model weights were acquired.

Active native campaign: `genesis-coder15-general-1796933645`, under the dedicated
compressed-artifacts directory. Native campaign records, logs, cache, checkpoints,
benchmark outputs and recovery bundle are canonical; caches remain adjacent to
profiles as required by the existing controller. Controller input is preserved in
the GENESIS checkpoints directory as `coder15-general-config.json`; the LaTeX
QMR-only input is `coder15-latex-config.json`. Heavy jobs must remain sequential.
Do not start a duplicate job while this campaign is active. Resume through
`qml campaign resume CAMPAIGN_DIRECTORY` only after checking processes and state.

Limits: ten workers, six GiB available RAM floor, 32 GiB temporary limit, INT8 KV,
2048 context and 1024 generated tokens per suite task. Original configuration
unchanged; a derived runtime copy limits maximum context to 2048. General/LaTeX
corpora are not token-matched, so do not claim causal specialization. SCRIBE's
63 literal checks across 16 tasks measure structure, not mathematical correctness.
Windows isolated TeX is unavailable. No unsandboxed compilation is permitted.

Validation so far: repository policy passed (82 documents, artwork and memorial).
Native synthetic GPU routing measured physical RTX 4070 Laptop Vulkan, 15 GPU
operators, zero CPU fallback. Three repeated smoke runs and storage rereads passed.
Source SHA matched official digest. Full workspace rebuild/tests are unnecessary
for these documentation-only changes and have not been claimed as local results.

## Archive refinement checkpoint

Published metadata-only updates to all six existing Hugging Face repositories.
Anonymous pinned readback matched each changed file's local SHA-256 and confirmed
every prior QMF size/digest unchanged. Correct quantized relation/base revision/
pipeline, original pinned Mistral generation config/template, native recovery,
canonical LF checksums and memorial completeness are now published. Per-file
evidence and exact Hub commits are committed in the GENESIS evidence directory.
Fifteen historical CHIMERA JSON files have only three machine path fields replaced
by portable labels; reverse substitution proved all other bytes unchanged.
Private originals and public Git history remain. Other historical docs/records
may still contain paths; immutable release notes were not rewritten.

Local standalone policy tests: 6 passed, zero failed. Release-contract tests:
11 passed, zero failed. No Cargo workspace rebuild performed. First durable
main checkpoint: `cc161c0`. General campaign remains active. A dedicated local
continuation script waits for that exact controller, validates its completed
state, then sequentially creates the original-precision BF16 reference, runs all
three suites, and runs the LaTeX QMR-275 campaign. It stops on failures and does
not upload or acquire any further models. Never start a duplicate sequence.

## First-model evidence checkpoint

General compression completed: INT3 627,748,445 bytes, SHA-256
`fcbba757f2f22280347d33e538e4a27ecd2388932070b2824f3ecbdfde228b2c`;
QMR-275 530,650,960 bytes, SHA-256
`01230504839a16aa946f4ca1657e84c064c2089820fda755e8f2ad11bcd215fb`.
Both native publication passes succeeded with zero recovered reads. Completed
INT3 suite results: TITAN 7/12, CHIMERA 7/12, SCRIBE 1/16 tasks / 38 of 63
literal checks, one loop. All three reports and sixteen raw UTF-8 files were
exported with raw-response/summary equality checks; only absolute paths changed.
Offline SCRIBE replay matched every per-check count and frozen specification hash.
The semantic review is explicitly non-executing and not independent human review.
It identifies mathematical errors and literal-check false positives/negatives;
do not relabel structural scores as mathematics or retained intelligence.

Task runs are bounded to ten logical CPUs through inherited process affinity;
the continuation also sets RAYON_NUM_THREADS=10. The native campaign's worker flag
is forwarded to the ladder but not its benchmark subprocesses, so the external
scheduling bound is documented rather than changing or rebuilding the engine.
All matched benchmark representations use this scheduling bound. Native source
compression used ten workers across the normal CPU affinity, so compression-time
comparisons across the later constrained sequence are not controlled experiments.

Main checkpoint `7790a5f9af0ced05b997067d4b3f0a8d43118979` passed complete Windows
and Linux CI, run 48639468938: formatting, policy, workspace tests/build, strict
Clippy, and cargo-deny. Evidence is in `experiments/genesis/validation-checkpoint.json`.
No local application rebuild occurred. Native model benchmarks remain in progress;
the original-precision reference and LaTeX comparison have not yet completed.

Remaining: complete multi-suite/reference evaluation;
review raw semantic evidence; publish only validated licensed artifacts and
sidecars; anonymously verify hashes, sizes, recovery and collection membership;
finish archival accounting; update results and storage accounting; consider
only audited redundant new staging cleanup after public verification. No public
model publication, collection expansion or foundation-model quality is claimed yet.
The unresolved historical Liquid 24B incident is not closed by the smoke test.

## Evidence integrity guard

Added scoped Git attributes to retain native GENESIS report/raw bytes on every
platform. Verified all sixteen current raw outputs against both local files and
committed Git blob bytes using the native response SHA-256 values. Added an
offline integration test that validates each published SCRIBE raw response,
length, SHA-256, frozen specification identity and 63-check coverage; synthetic
tests reject line-ending/content mutations and unsafe raw paths. No application
implementation, dependencies or native executable changed. Formatting passed;
these new test cases await Windows/Linux CI rather than a competing local build.

The guard subsequently passed full Windows/Linux CI on `656e9ee`, run 48645634852,
including the three new evidence tests, workspace tests/build, formatting, strict
Clippy, policy and dependency validation. The six existing archival manifests'
entries now retain previous commits and pin their verified metadata-only heads;
complete root sidecar sizes/SHA-256, schema versions and scoped QMF totals were
added without changing any QMF artifact record or historical measurement.
Exact six-document general and four-document LaTeX calibration fixture arrays
were exported; the general array hash exactly matches native provenance. The
LaTeX array identity will be checked against its later native run.

General QMR-275 task results now available: TITAN 5/12 and CHIMERA 4/12 (INT3:
7/12 on each). QMR SCRIBE remains active. Preserve these lower scores; do not
infer quality retention from its 15.5% size reduction or numerical fidelity.

## Matched BF16/general completion checkpoint

General campaign finished all twelve stages successfully. BF16 conversion and
whole-file verification completed: 3,087,774,447 bytes, SHA-256
`2de39d26c12562131f218e24ea21b85fb54e8f019d1b5093e32305f304ad724b`.
Matched BF16 scores: TITAN 8/12, CHIMERA 7/12, SCRIBE 2/16 tasks / 44/63 literal
checks, zero capped cases. INT3: 7/12, 7/12, 1/16 / 38/63, one capped case.
General QMR-275: 5/12, 4/12, 1/16 / 30/63, four capped cases. All nine reports
and 48 raw files are exported without changing response bytes or summaries.
The source control itself fails several tasks; independent Transformers parity
was not tested. Do not attribute every failure to compression or advertise a
mathematics score from literal checks.

Three manually reviewed pure Rust factorial outputs were compiled and tested on
0, 1, 2, 5, 10, 20 with a 30-second execution guard: BF16 6/6, INT3 6/6, QMR 2/6.
The identical BF16/INT3 harness reused its compiled binary. Compiler 1.100.1;
sources, stdout/stderr and result metadata are retained. These tiny probes ran
during calibration, outside timed inference. No TeX or Python was executed.
The QMR function's native checker pass is a false positive (exclusive loop bound).
Exact heading-only edit comparison passes BF16 but fails INT3/QMR (extra slash).

Current heavyweight work: `genesis-coder15-latex-1796937911`, QMR-275 only.
LaTeX calibration is complete: four original fixtures / 53 tokens versus six /
196 general tokens. Both exported corpus JSON hashes match native provenance;
caches remain separated by their execution identities. This comparison is not
token-matched or a causal demonstration of specialization. A fourth offline test
now protects these corpus identities; initial rustfmt layout differences were
fixed and formatting passes. Its CI validation is pending the next push.

The separately preregistered exploratory QMR-300 plan tests one less aggressive
existing rung after the active sequence because QMR-275 lost task performance.
Reuse verified general caches; do not overwrite existing artifacts, alter an
algorithm, generate another conventional baseline or acquire another model.
No new HF model has been published yet. Remaining: finish LaTeX and the justified
QMR-300 check, review outputs, select useful variants, publish/verify the new
repository and collection item, finish documentation/accounting and only then
reclaim audited duplicate new staging. All sources, caches and canonical QMFs
remain retained.
