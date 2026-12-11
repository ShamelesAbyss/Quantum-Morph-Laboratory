# MICRO Suite v1 — exploratory SmolLM2 floor study

This twelve-case secondary protocol was selected **after** observing the
SmolLM2-135M original-precision control at TITAN 1/12, CHIMERA 2/12 and SCRIBE
0/16, together with compressed-output collapse. It is post-hoc exploratory
measurement near a baseline floor, **not a fresh confirmatory holdout**. It does
not replace, repair, rescore or aggregate the three frozen primary suites.

The fixture is frozen before any MICRO model results. Its exact UTF-8 SHA-256 is:

`e714dd1b6c1e5157e6d69b2a9638bda90d0a74f2d6baa923a5926e263f2b6089`

The runner rejects fixture mutations; changes require a separately versioned
protocol. Repository byte-preservation rules apply to this entire evidence tree.
Adding this protocol establishes no model score or scientific finding.

Ten objective cases cover literal word/number copying, 2+3, 9−4, a simple antonym,
one-hop class inclusion, a tiny Boolean JSON object, an exact three-line list,
a static Python addition trace and the next alphabet letter. Two additional
short coherence/explanation prompts retain raw outputs **without semantic or
correctness scores**. Generated Python or other model text is never executed.

Use exactly the same fixture, runner, executable and generation settings for
all five representations of each of the three SmolLM2 foundations: original
BF16, general INT3, general QMR-300, general QMR-275 and LaTeX QMR-275. Across
foundations, original model/config/tokenizer/source identities necessarily differ;
record them instead of claiming byte-identical inputs. Actual prompts are identical.

Fixed settings are native `qml generate --chat --json`, GPU-hybrid requested
backend, INT8 KV, context 2048, greedy temperature 0, at most 128 generated tokens,
the native fixed seed 42, ten Rayon workers and Windows logical-CPU affinity 1023.
The native single-turn chat formatter supplies its existing default system message;
the exact formatted prompt remains in native JSON. Modern schemas also retain
actual prompt/generated IDs; the pinned legacy Smol baseline does not provide
them. This differs from primary-suite prompting and token budgets.
No `<final>` wrapper is requested or stripped; no reasoning text is hidden.

Objective scoring compares the **entire** response after trimming only outer
whitespace. It is case-sensitive and does not accept substrings, code fences,
commentary, reordered lines, interior CRLF normalization or alternate answers.
The JSON case permits insignificant JSON whitespace but requires one complete
object, exactly the unique key `ok` and Boolean `true`. Duplicate/extra keys,
wrong case/types and trailing prose fail. A visible answer from a token/context
limited generation cannot pass. Modern native telemetry requires EOS completion
and a matching actual EOS ID. The immutable Smol baseline executable
`ab0af5f5491a5de302b9b4eb46c7b8304f73569ea8c55e49bf728ce7da966344`
does not emit token IDs, finish reason or separate prefill/decode/TTFT fields.
Only that pinned legacy executable may use a conservative completion guard:
successful native exit, fewer than 128 generated tokens, and enough context for
the full 128-token budget (`prompt_tokens + 128 <= 2048`). This is recorded as
`legacy_inferred_not_capped`, with finish reason unavailable and actual generation
completion null; it is never described as observed EOS. Missing legacy timing
fields stay null. Both text-contract matches and completion evidence are retained.

## Running and preserving evidence

First run checker tests without inference:

```powershell
./experiments/genesis-wave2/run-smol-micro.ps1 -SelfTest
```

The 46 checks cover positive objective fixtures; exact/JSON false positives;
newline and completion limits; changed run identities; exclusive creation;
unsafe evidence paths; valid completed-case replay; corrupt evidence rejection;
preservation of an earlier partial attempt; and acceptance of an under-budget
legacy exact answer while rejecting cap/context failures and unpinned legacy
schemas. Two unscored contracts are
checked separately. Self-test files are synthetic and confined to a temporary
namespace; no model, native executable or generated program runs.

For an owner-authorized sequential execution, use one verified local artifact and
a dedicated output namespace. Example shape (variables deliberately supplied by
the campaign controller):

```powershell
./experiments/genesis-wave2/run-smol-micro.ps1 `
  -Executable $pinnedNativeQml -Model $verifiedQmf `
  -Config $derivedContext2048Config -Tokenizer $originalTokenizer `
  -SourceCheckpoint $originalSafetensors `
  -SourceProvenance $verifiedSourceProvenanceJson `
  -OutputDirectory $newMicroOutputDirectory -Representation 'original-bf16'
```

The source proof is the established `smol*-source-provenance.json` format, with
model identifier, pinned revision and per-file checksums. The runner rechecks
original checkpoint/config/tokenizer bytes against it, verifies that the derived
configuration changes only context, and binds their hashes plus artifact,
executable, fixture, runner and fixed settings to an immutable run manifest.
Different inputs or settings require a new namespace; completed cases are not
silently reused under changed identities.

Published recovery bundles include that exact audit-schema proof as
`reproduction/micro-source-provenance.json`. The primary campaign's separate
`source-provenance.json` uses a different envelope and is not a substitute for
the MICRO runner's proof argument. Original Safetensors weights remain external.

Each case has exclusively created `attempt-NNNN` directories containing the
unchanged prompt, native stdout JSON, native stderr and exact response UTF-8.
SHA-256 and byte lengths bind all four files. `completed.json` is created only
after successful native execution and validation. Resume checks the run identity,
hashes, raw/native agreement, token accounting and independently replayed score.
A corrupt completed case stops explicitly. A failed/interrupted attempt remains
preserved; only that unfinished case uses the next unused attempt directory.
Summary JSON/CSV files also receive unique names. An OS file lease prevents two
controllers from using the same output namespace concurrently.

The runner refuses competing QML processes, checks six GiB free RAM before each
case, and monitors its own child for RAM pressure, time and bounded stdout/stderr
files. It terminates only its own failed/over-budget child. Memory readings are
approximately one-second process-working-set samples, not dedicated VRAM or
exact system allocation peaks. The native generation JSON does not emit physical
GPU residency/backend statistics; do not infer those from requested flags. Keep
matched primary benchmark telemetry as separate artifact-identified observations.

Ten elementary contracts, one greedy pass and a post-hoc floor-sensitive design
cannot establish retained intelligence, broad programming ability, mathematical
expertise, causal size laws or LaTeX specialization. Publish raw failures and the
original primary measurements alongside these supplementary results.
