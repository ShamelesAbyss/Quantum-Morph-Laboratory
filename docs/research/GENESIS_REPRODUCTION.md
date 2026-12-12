## SmolLM2-1.7B completed campaign: exact recovery point

Use the already verified source and artifacts; do not reacquire/recompress them.
HF revision c036c0f10f4623efc3d54da6c82704e21b795310, full SHA256 identities and
all settings are in [the1700recovery manifest](../../experiments/genesis-wave2/smol1700/recovery-manifest.json).
Initial primary suites use the identical frozen135M/360M native capsule; numerical
BF16 verification uses the separately hashed existing native driver. The current
application release is not silently substituted for the recorded executable.

```powershell
Set-Location D:\QML-GENESIS\repository
git status --short
Get-Content D:\QML-GENESIS\audit\wave2\SMOL1700-FINAL-HANDOFF.json
Get-Content D:\QML-GENESIS\audit\wave2\smol1700-controller.json
Get-Content D:\QML-GENESIS\audit\wave2\smol1700-adaptive-checkpoint\next-stage-plan.json
```

Preserved source: D:/QML-GENESIS/source-models/wave2/SmolLM2-1.7B-Instruct.
BF16: D:/QML-GENESIS/compressed-artifacts/wave2/smol1700-original/original-bf16.qmf.
INT3/QMR: D:/QML-GENESIS/compressed-artifacts/wave2/genesis-wave2-smol1700-general-1797100544/profiles.
MICRO: D:/QML-GENESIS/benchmarks/wave2/smol1700-micro-v1.
Calibration/checkpoints: the campaign profiles and D:/QML-GENESIS/checkpoints/wave2.
Private acquisition/controller/continuation/staging/publication scripts and all
attempt records are retained under scratch and audit/wave2. They must not be
blindly restarted: the native lifecycle,36MICRO outputs and adaptive gate are complete.

For an explicitly authorized independent reproduction, use the published general
campaign recipe (only int3/qmr-300), original pinned sidecars and a fresh output
namespace. Frozen source/build identity and calibration are required; do not rerun
completed original paths. Generate original primary reports with actual absolute
artifact paths, then construct a fresh adaptive index and call the canonical
record-specialization-stage.ps1. Portable public reports have path-only exports;
their original/publication hash mapping binds the already completed qualification.
Never overwrite a qualification checkpoint. MICRO runner reuses completed.json
only after hash/identity checks and creates new numbered attempts for missing work.
The single failed BF16M11attempt1 and successful attempt2 remain distinct.
No LaTeX stage was authorized by the actual gate. No new model or software release
is authorized by these instructions; final continuation requires owner approval.


Smol360 BF16/INT3/QMR300 reproduction and recorded engine/runtime/cache identities are in [the dedicated report](GENESIS_SMOL360.md) and experiments/genesis-wave2/smol360/reproduction. Historical135M recipes remain unchanged; do not apply its five-profile plan to360M.

## Prospective adaptive specialization policy — December 12, 2026

All agents and future authorized controllers share the repository policy
`experiments/genesis/policies/adaptive-specialization-v1.json`. Its independent
ANY qualification and conditional next-stage plan replace any simultaneous
all-suite quality gate. Use the shared `record-specialization-stage.ps1` and
template; see `docs/research/GENESIS_ADAPTIVE_SPECIALIZATION.md`. This applies
from the next separately authorized1.7Bcampaign, not the active360Mthree-profile
run or historical experiments. No new model acquisition or release is authorized.

SmolLM2-135M limited WAVE II reproduction is documented in [the frozen campaign record](GENESIS_SMOL135_LIMITED.md). This is instructions for explicit future reproduction, not authorization to restart acquisition/compression.

# GENESIS reproducibility and continuation

The current campaign is complete and paused. These commands document reproduction;
they are not instructions to repeat completed work or acquire another model.
Use the pinned source, native version and exact artifact/corpus identities in the
[archival manifest](../../experiments/genesis-archival-manifest.json) and
[recovery manifest](../../experiments/genesis/publication/recovery-manifest.json).
All raw responses, native reports and path-only export transformation digests are
in [the evidence directory](../../experiments/genesis/coder15).

On the owner workstation, the independent repository is
`D:\QML-GENESIS\repository`. Original source remains read-only under
`D:\QML-GENESIS\source-models\Qwen2.5-Coder-1.5B-Instruct`. Four canonical QMFs
remain under `compressed-artifacts`; only duplicate publication-staging copies
were deleted. Both campaigns retain `_cal_profile.qcal` and `_ref_logits.qref`.
Use `experiments/genesis/storage-conservation.json` for exact relative paths.

For a separately authorized reproduction, choose a **new** output directory; do
not overwrite canonical reports or the interrupted TITAN log. The benchmark
command used for the final QMR-300 evaluation had this form:

```powershell
$root = 'D:/QML-GENESIS'
$env:RAYON_NUM_THREADS = '10'
(Get-Process -Id $PID).ProcessorAffinity = [IntPtr]1023
$artifact = "$root/compressed-artifacts/genesis-coder15-general-1796933645/profiles/qmr-300.qmf"
# Set $newOutput to a fresh, explicitly authorized reproduction directory.
& "$root/tools/v0.11.0/qml.exe" benchmark $artifact --config "$root/calibration-caches/coder15-context2048.json" --tokenizer "$root/source-models/Qwen2.5-Coder-1.5B-Instruct/tokenizer.json" --suite titan-suite-v1 --backend gpu-hybrid --kv-cache int8 --context-limit 2048 --max-tokens 1024 --json-out "$newOutput/titan.json" --csv-out "$newOutput/titan.csv"
```

Use the same settings with `chimera-suite-v1` and `scribe-suite-v1`, with distinct
report paths. Keep the frozen SCRIBE spec and its SHA-256 unchanged. Native suite
seeds are SCRIBE 0, otherwise 42 plus case index. All five representations used
identical suite/context/token/KV/backend settings. Raw SCRIBE evidence can be
replayed offline; the committed replay verification records all five reports,
80 files and matching per-check counts. The four offline integration guards run
as part of workspace tests and validate raw bytes, hashes, paths and calibration
array identity. The narrow compiled Rust probes preserve original functions,
trusted six-input harnesses, compiler/test stdout and stderr; their intentional
model-output failures are evidence, not failing application regression tests.

General calibration used six original documents/196 tokens; LaTeX used four/53.
The SHA-256 identity is of the compact JSON string array, not newline-joined text.
Compression recipes are included in the Hub `reproduction` directory; they need
the separately supplied pinned source and must not overwrite existing artifacts.
QMR-300 reused the verified general caches; no second compression was performed
when completing its interrupted behavioral evaluation.

No fresh independent final holdout, upstream Transformers parity, broad coding
evaluation or TeX execution was performed. Frozen heuristic scores are not
executable or mathematical correctness. See the
[AXIOM investigation requests](PROJECT_AXIOM_INVESTIGATIONS.md) for these gaps.

The next foundation model remains `Qwen/Qwen3-4B-Instruct-2507`, pinned metadata
revision `cdbee75f17c01a7cc42f958dc650907174af0554`. No weights were acquired.
Resume only after explicit owner authorization, compatibility/resource preflight
and checking the final handoff and campaign registry. Do not rerun old orchestration
scripts, restart the unresolved Liquid 24B attempts or use the off-limits checkout.
