# DIVERGENCE supplemental reasoning protocol

This is a new twelve-case synthetic final-answer study, not a replacement for
frozen TITAN Suite v1, CHIMERA Suite v1 or SCRIBE Suite v1. Preserve those scores
unchanged. No model has been evaluated merely by adding this protocol.

Run `run-deepseek-reasoning.ps1 -SelfTest` for nineteen positive/negative checker
fixtures, five token-accounting tests and fixture/oracle checks, without inference. The negative cases
include an expected answer inside reasoning followed by a wrong final answer,
unclosed or malformed reasoning, duplicate final blocks, trailing corrections,
code-fence wrappers, duplicate JSON keys, wrong types and extra keys.

For an authorized sequential run, pass the native executable, one verified local
QMF, the derived runtime configuration, original tokenizer, a new output namespace
and an explicit representation label. Example shape:

```powershell
./experiments/genesis-wave2/run-deepseek-reasoning.ps1 -Executable $nativeQml -Model $verifiedQmf -Config $runtimeConfig -Tokenizer $originalTokenizer -OutputDirectory $newCaseDirectory -Representation 'original precision'
```

The default reasoning study uses greedy decoding, INT8 KV, GPU-hybrid, an 8192
configuration context and a 4096 generated-token ceiling. The derived config must
declare exactly the requested context; original source configuration stays intact.
Use identical script/spec/executable/config/tokenizer/settings for all five
representations of a foundation. Native suite scores at context2048/max1024 remain
a different comparison. Do not compare these reasoning results directly against
different foundations' budgets or treat increased token allowance as quality gain.

Each case launches one actual `qml generate --chat --json` process. No model code
is executed. The native tokenizer must implement the pinned model's official
template and EOS semantics before DeepSeek inference is scientifically admitted.
The runner checks whether `formatted_prompt` ends in an opening `<think>` marker;
when it does, a generated closing marker is mandatory before scoring a final
answer. It handles one complete explicitly generated think span as well. Raw
native JSON/stderr, exact generated UTF-8 response, prompt, hashes, final-answer
decision and memory samples persist per case. Completed cases are hash-checked
and rescored offline on resume. Interrupted attempts are retained, with a new
attempt directory for retries. Manifest identities/settings must match on resume.

Final-answer correctness requires one terminal `<final>...</final>` block.
Surrounding inner whitespace is ignored, but answers are otherwise exact.
JSON contracts accept property reordering, reject duplicate or extra keys and
require exact shallow primitive types/values. Integer JSON answers are integers,
not numeric strings or floating syntax. A correct final answer does not prove
the preceding reasoning is valid or faithful. The debugging/coding cases are
static trace/repair contracts, not a broad compiled programming benchmark.

Additive native generate JSON telemetry preserves the actual prompt/generated
token-ID arrays, TTFT, prefill/decode duration, distinct decode and end-to-end
throughput, and runtime finish reason without changing generation behavior or
existing throughput definitions. The runner requires this telemetry and derives
exact per-case reasoning/final-region counts from actual generated IDs, using the
pinned tokenizer's `<think>` and `</think>` IDs and configuration EOS identities.
Reasoning marker and EOS IDs are excluded from content counts; the inherited
opening and newline in the prompt are not generated tokens. The final region
includes `<final>` wrappers and formatting, not only the answer payload. Counts
conserve total emitted IDs with separate marker, EOS and unclassified buckets.
Malformed sequences are marked unclassified with null reasoning/final counts.
Capped or prematurely terminated reasoning is incomplete and receives no final
answer credit. Visible think-span UTF-8 bytes and UTF-16 code units remain text
measurements, never token estimates. Finish reason distinguishes a budget stop
from EOS even if EOS occurs exactly at the requested ceiling. A repeated-line
flag is a limited diagnostic, not exhaustive loop proof.
The runner samples process working set and Windows free system RAM approximately
once per second, enforces the six-GiB floor and a per-case timeout, and preserves
failure logs. Use campaign-wide NVML telemetry for dedicated-VRAM measurements.
Subsecond memory peaks can be missed; sampled working set is not total system
allocation. No settings silently change across compressed representations.

Limits: twelve hand-designed fixtures, one greedy run by default, no statistical
claim, no blinded semantic review, no external reference parity established here,
and answer-format compliance can fail even where some mathematical reasoning is
correct. Report final-answer accuracy, format failures, reasoning completion,
token consumption and repetition diagnostics separately. Preserve failures.
