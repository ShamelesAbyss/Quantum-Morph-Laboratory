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

# PROJECT SCRIBE — LaTeX specialization status

**Current GENESIS study (2026-12-10):** The owner selected the pinned 1.5B Coder
checkpoint for a native compression/calibration study. Original BF16, general
INT3 and general QMR-275 have completed actual SCRIBE execution: 2/16, 1/16 and
1/16 all-check tasks; 44/63, 38/63 and 30/63 literal checks. A LaTeX-calibrated
QMR comparison is running. The [GENESIS ledger](research/PROJECT_GENESIS_LEDGER.md)
links raw output, exact-edit checks and qualified semantic/functional evidence.
These scores do not establish mathematical correctness or a specialist model.
No training corpus was downloaded and no model was fine-tuned. The earlier
14B feasibility record below remains historical; it does not describe the
current admitted 1.5B experiment or override the current owner authorization.

**Implementation update (v0.11.0):** The benchmark runner, replay, campaign integration and Q-Synapse workspace now exist. See the [operator instructions](releases/v0.11.0.md). The following research record describes the earlier specification freeze, not a model-quality result. No specialist model or curated training dataset has been produced.

**Status at the research freeze:** research preparation only; no model was trained or evaluated. The safe stopping point was a frozen 16-task benchmark specification and metadata-level feasibility review.

## What is verified

The target foundation is `Qwen/Qwen2.5-Coder-14B-Instruct` at revision `aedcc2d42b622764e023cf882b6652e646b95671`. Its public model metadata reports Apache-2.0 licensing, 14,770,033,664 parameters, and 29,540,133,960 bytes across BF16 checkpoint files. A bounded local inventory found no local copy of this checkpoint or its QMF variants. No weights were downloaded. The existing public QMF repository `ShamelesAbyss/Qwen2.5-Coder-14B-Instruct-QMF` is pinned at `97d1452b06a9c17602e221a21359f2d56d3db9e5` and marked Apache-2.0. Its public file inventory includes INT2, INT3, QMR-200, QMR-190, QMR-175-v2, and QMR-200-v2. These are existing compressed baselines, not LaTeX-specialized models or SCRIBE evaluation results. [1] [2] [3]

The dataset `scholarweave/arxiv-latex` is pinned at revision `4e0eec94aee83a2603311989476ba089b5fa81cc`. Its per-row `license` field is essential because the dataset metadata does not grant uniform rights to article bodies. The earlier exact-URI audit reported 67 rows labeled `http://creativecommons.org/licenses/by/4.0/`. Two records were inspected at metadata level; neither paper body was retained or used. Two subsequent exact-literal filter requests returned HTTP 503 with `dataset index is loading`. No rows or LaTeX bodies were saved from those failed requests. The unavailable endpoint was not retried again. [4] [5] [6]

The currently identified compact fallback is `Qwen/Qwen2.5-Coder-1.5B-Instruct` at revision `2e1fd397ee46e1388853d2af2c993145b0f1098a`, marked Apache-2.0 with a 3,087,467,144-byte BF16 weights file. Its weights are not local. This is a fallback candidate only; it has not been specialized, benchmarked, or selected over the 14B target. [7]

## Feasibility and stop conditions

The 14B BF16 files exceed the workstation’s 8 GiB of dedicated GPU memory and the source checkpoint is not present locally. A bounded environment inventory found Python installed but no PyTorch, Transformers, PEFT, TRL, or bitsandbytes packages. NVIDIA NVML initialization still fails, and no validated GPU temperature reading is available. These facts block a safe training proof-of-concept in the current environment. No training job was started. The 8 GiB limit alone is not a measured proof that every offloaded LoRA/QLoRA configuration is impossible; training feasibility remains unestablished until a local source, supported stack, and validated GPU telemetry are available. [1] [8]

The exact per-row CC BY 4.0 filter could not return metadata while the dataset index was loading. No dataset examples were admitted to a training set. Therefore there is no curated corpus, source-document split, adapter, specialized checkpoint, SCRIBE score, compilation result, or model publication. Do not call calibration fine-tuning. Do not download the complete corpus or model weights merely to continue this metadata audit.

## Frozen SCRIBE Suite v1 specification

[`experiments/scribe-suite-v1.json`](../experiments/scribe-suite-v1.json) defines 16 original, synthetic prompts and task-level checks covering document generation, equations, matrices/integrals, syntax and brace repair, environment repair, tables, citations/bibliography, scientific formatting, constrained edits, content preservation, package use, nested environments, mathematical semantics, multi-step repair, and clean-source output. The suite file is a specification, not an integrated or executed QML benchmark. It contains no model responses and no performance or quality scores.

For a future comparison, use the same exact prompt, common system instruction, requested output budget, and greedy decoding for each variant of a given foundation. Preserve each foundation’s own pinned tokenizer and chat template; do not swap tokenizers or pretend that different foundations share one. Record backend and any template/runtime differences. Save raw response bytes, token IDs where available, model/config/tokenizer hashes, completion reason, elapsed time, peak process memory, and exact software/hardware identity. Do not tune prompts or decoding after seeing model outputs.

The automatic checks in the specification are binary, deterministic string/structure checks. Mathematical truth, edit fidelity, and semantic correctness require a separately recorded blinded rubric; report those scores separately from compilation. Compilation is optional. If used, run an installed TeX engine inside an isolated, network-disabled sandbox with shell escape disabled, a fresh temporary directory, fixed time and memory limits, and no access to user files. If those controls are unavailable, omit compilation rather than running untrusted generated TeX unsandboxed.

## Next safe gate

Resume only after the GPU-specific telemetry is validated and the desktop execution chain has remained stable. Recheck the dataset viewer once only when its index is healthy, then inspect each returned row’s literal license, document ID, version/date, title, author and attribution fields before retaining metadata. Retrieve only a small, deduplicated set of explicitly CC BY 4.0 records; split train/validation/test by source document and keep test documents out of training. First assess whether a 14B adapter run fits a measured resource budget. If not, consider the pinned 1.5B candidate only after the same licensing and feasibility gates pass.

No repository or Hugging Face model publication is justified before actual specialization and meaningful held-out evaluation. No local cleanup is justified before a successful, independently verified publication.

## References

[1]: https://huggingface.co/Qwen/Qwen2.5-Coder-14B-Instruct "Qwen2.5-Coder-14B-Instruct model card"
[2]: https://huggingface.co/api/models/Qwen/Qwen2.5-Coder-14B-Instruct/revision/aedcc2d42b622764e023cf882b6652e646b95671?blobs=true "Pinned Qwen2.5-Coder-14B-Instruct repository metadata"
[3]: https://huggingface.co/ShamelesAbyss/Qwen2.5-Coder-14B-Instruct-QMF "Existing public Qwen2.5-Coder-14B-Instruct QMF repository"
[4]: https://huggingface.co/datasets/scholarweave/arxiv-latex "scholarweave arXiv LaTeX dataset card"
[5]: https://huggingface.co/api/datasets/scholarweave/arxiv-latex/revision/4e0eec94aee83a2603311989476ba089b5fa81cc?blobs=true "Pinned arXiv LaTeX dataset metadata"
[6]: https://creativecommons.org/licenses/by/4.0/ "Creative Commons Attribution 4.0 International deed"
[7]: https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct "Qwen2.5-Coder-1.5B-Instruct model card"
[8]: https://huggingface.co/docs/dataset-viewer/en/filter "Hugging Face Dataset Viewer filter documentation"


## Deterministic checker contract for a future runner

The suite JSON is the source of the exact prompt text. A future runner must preserve response bytes before scoring and must not trim whitespace, strip Markdown fences, repair LaTeX, or normalize line endings in the saved response. `contains_all`, `not_contains`, and `starts_with` operate on the unmodified UTF-8 response. `no_markdown_fence` fails if the response contains a triple-backtick delimiter anywhere. `single_line_only` counts physical LF-delimited lines after treating CRLF as one line break; it does not alter the stored response. `word_count_max` counts nonempty whitespace-separated tokens in the generated response.

For the listed synthetic cases, `balanced_braces` scans source text while ignoring unescaped percent comments through the next line ending; escaped `\{` and `\}` are literal characters and do not affect brace depth. `balanced_environments` uses a stack over literal `\begin{name}` and `\end{name}` commands outside comments and requires exact LIFO matches; it does not expand macros or interpret verbatim environments. `matches_regex` uses an anchored Rust-regex-compatible expression against the complete response. Any future implementation that cannot meet these semantics must report the check as unsupported instead of silently substituting a different rule.

These rules define how a future deterministic evaluator should behave. They are not an executed implementation, and no score is available.
