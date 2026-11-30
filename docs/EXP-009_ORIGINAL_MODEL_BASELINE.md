# EXP-009 — original-model prompt baseline and compression comparison

**Status: completed with limited variant coverage.** This follow-up answers the missing-baseline question for a smaller, supported model. It does **not** obtain a text-generation baseline for the 14B model from EXP-008, and it does not claim results for compression tiers that were skipped.

## Executive result

A safe BF16 inference preflight rejected `Qwen/Qwen2.5-Coder-14B-Instruct`: its verified checkpoint is 29,540,133,960 bytes, while the recorded preflight had 15,510,949,888 bytes of free RAM, before runtime overhead. No 14B generation was attempted.

The substitute was the pinned instruction model `Qwen/Qwen2.5-3B-Instruct`, revision `aa8e72537993ba99e69dfaafa59ed015b17504d1` (3,085,938,688 parameters). Its original BF16 checkpoint and a native calibrated INT4 artifact both completed the same two prompt runs. For the strict JSON prompt, **both 3B BF16 and INT4 returned the same unfenced JSON object and passed literal JSON, exact key order, and exact value checks**. This establishes the behavior of this smaller model in these single runs; it does not tell us whether the original 14B BF16 model would fence the JSON.

Only INT4 completed native calibrated compression. INT3, INT2, QMR-200, QMR-175, and QMR-150 were not run because free RAM fell below the controller’s 21 GiB calibration threshold after INT4. They have no prompt outputs or measured artifacts in EXP-009.

## Model identity, sources, and license

The substitute was verified against the pinned upstream revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`. The source manifest records PASS for the selected files; both upstream BF16 shard SHA-256 digests were checked against official metadata. The original shards were preserved. Source and QMF model files remain outside the repository.

The candidate’s `tokenizer.json` is byte-identical to EXP-008’s tokenizer (SHA-256 `c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539`). The `tokenizer_config.json` files as a whole differ, but their chat-template strings match exactly. The runner independently enforces exact formatted chat prompts and the EXP-008 input counts: prompt A = 81 tokens, prompt B = 109 tokens.

The model is distributed under the **Qwen Research License**, which permits non-commercial use only unless separately licensed. The report and generated text are published as research evidence; the model weights are not redistributed.

## Experimental conditions

Both 3B representations used the same Q-Core CPU backend (`Rayon Multi-Threaded CPU`), 8 Rayon threads, the exact EXP-008 system message and user prompts, matching tokenizer/template, temperature 0, seed 42, greedy decoding, INT8 KV cache, 1,024-token context, EOS token 151645, and a 768-token output cap. There was one run for each prompt and variant; no retries, output edits, or cherry-picking occurred. All four generations ended at EOS, not the token cap.

**These are not EXP-008 reruns.** EXP-008 used the different `Qwen/Qwen2.5-Coder-14B-Instruct` model, WGPU/Vulkan Full-Resident execution, and a 384-token cap. Its report and raw evidence are unchanged. Tokenizer/template parity helps control formatting, but model size/family variant, backend, and output cap still differ; do not merge the two experiments into one performance or behavior comparison.

Hardware was Windows 11 Home build 26300 on an Intel Core i9-14900HX (24 physical cores / 32 logical processors), with 34,124,718,080 bytes total system RAM. GPU inference was not requested. External process working-set sampling ran once per second; this is a sampled **process-only** peak, not a system-wide memory peak. System free-memory snapshots are only before/after values. The CPU’s 32 logical processors were available; the run configured 8 Rayon threads.

## Artifact and generation results

Effective bits per parameter use complete QMF file bytes × 8 ÷ 3,085,938,688 source parameters; complete QMF overhead is included. Throughput is the runtime-reported rate for each full generation call and should not be read as a decode-only or general benchmark. Memory columns are one-second sampled process working-set peaks for the full per-variant stage, not peak RAM for an isolated prompt.

| Variant | Method | Complete QMF size | Effective bits/parameter | Sampled peak process working set | Prompt A tokens / tok/s / stop | Prompt B tokens / tok/s / stop | Strict JSON-only |
|---|---|---:|---:|---:|---|---|---|
| Original BF16 | BF16 source serialized to QMF | 6,172,432,824 B | 16.001440 | 6,248,873,984 B | 555 / 0.8804 / EOS | 33 / 0.2302 / EOS | **Pass** |
| INT4 | Calibrated INT4_Q4_0, symmetric, group size 32 | 1,736,764,833 B | 4.502396 | 1,809,485,824 B | 531 / 0.1783 / EOS | 33 / 0.04882 / EOS | **Pass** |

The BF16 QMF hash is `c50e842380be0e67a93b32ff6271c147812072a2eb4b052abfcb22559e9d6467`; the INT4 QMF hash is `36d789777c6d490a7d982d2fd6106f61716fc1b3a24e0477501de2084d58650a`. The INT4 artifact is about 71.9% smaller than this BF16 QMF, but it was substantially slower in these CPU prompt runs. This is a measurement of this implementation and machine, not a claim that INT4 is generally slower.

BF16 serialization completed in 533.46 seconds with a 3,121,397,760-byte sampled process working set. Native BF16 fidelity comparison completed in 434.33 seconds and 20,445,405,184 sampled process working-set bytes. It reported zero mean/max relative Frobenius and matvec errors over its 253-tensor comparison scope; the verified source has 434 tensors, so this is not a full 434-tensor comparison claim.

INT4’s calibrated native ladder stage took 2,551.98 seconds with a sampled process working-set peak of 6,879,363,072 bytes. Its fixed native numerical diagnostic reported 4.502396 complete bpp, reference/candidate perplexities 9.11968 / 9.25178 (ratio 1.01448), mean logit KL 0.14647, top-1 agreement 0.84, final-layer cosine 0.95371, and composite numerical-fidelity diagnostic 91.2861%. The separate ladder sample output and held-out suite are not the two Reddit-prompt results, nor are these diagnostics a task-quality score.

Generation stage totals (including integrity verification, load and both prompts) were 1,066.87 seconds for BF16 and 3,722.49 seconds for INT4. Per-prompt elapsed times and raw throughput are in the machine-readable run files.

## Exact JSON compliance and the missing-baseline question

For the 3B BF16 run, the complete prompt-B response was:

```json
{
  "title": "Shopping List",
  "items": ["apples", "rice", "milk"],
  "total": 3
}
```

INT4 emitted exactly the same response. In each case the response itself (not merely fenced contents) parses as one JSON object, contains exactly the keys `title`, `items`, `total` in that order, and has the requested values and integer `3`. Neither response contains Markdown fences or additional text. Both stopped at EOS after 33 generated tokens.

Therefore the Markdown-fence behavior observed in all three EXP-008 compressed 14B outputs was **not reproduced** by either the uncompressed 3B model or its INT4 version. The requested original-model BF16 test remains unresolved for `Qwen2.5-Coder-14B-Instruct`; the 3B result cannot be transferred to that different checkpoint.

## Qualitative comparison and error attribution

Prompt A is an illustrative one-sample recipe request, not an objective benchmark. Both BF16 and INT4 are friendly and offer recognizable egg-and-rice/vegetable dishes. Both also drift beyond the listed supplies (for example salt/pepper or optional garnishes/add-ins), and neither reliably demonstrates that the complete recipe fits within 20 minutes when rice may need cooking from scratch. Those weaknesses are present in the BF16 output as well as INT4, so they cannot be described as newly caused by compression from this comparison.

The observed INT4 answer adds oil and an optional onion, and repeats confusing rice-preparation directions involving “frozen rice.” Those differences occur in this one INT4 sample and are absent from the corresponding BF16 answer. They are **compression-associated output differences**, not evidence that quantization caused them: there is only one deterministic generation per condition, the model samples are not repeated, and other runtime/model stochastic or numerical effects cannot be isolated by this design. No numerical rating or broad quality conclusion is assigned.

Prompt B gives a useful exact-format result: both representations pass; neither reproduces EXP-008’s fence. Similarity of these two outputs does not establish general behavioral retention.

## Compression tiers and truthful availability

The native CLI exposes INT4, INT3, INT2, QMR-200, QMR-175, and QMR-150 profiles, but handler availability is not a completed model-specific artifact. The sequential controller calibrated and completed INT4 once. Before each subsequent tier it required at least 21 GiB free RAM and 60 GiB free disk. Free RAM measured 11,483,590,656 bytes before INT3 and declined to 11,397,328,896 bytes before QMR-150, below the 22,548,578,304-byte RAM threshold. INT3, INT2, QMR-200, QMR-175, and QMR-150 were recorded as `not_run_insufficient_free_ram`; no compression was launched for those profiles and no prompt run was attempted. They are **skipped/unmeasured**, not failures or zero-quality outputs.

## Limitations

- The exact 14B EXP-008 BF16 generation baseline remains unavailable because its checkpoint alone exceeded available free RAM at preflight. No unsafe overcommit or OOM attempt was made.
- Only one calibrated compression tier (INT4) generated Reddit-prompt outputs. Other requested tiers were resource-skipped.
- One greedy run per prompt/variant does not estimate variability or support statistical or broad quality claims.
- The two prompts are illustrative only. There is no comprehensive instruction-following, coding, factuality, safety, or long-context benchmark here.
- EXP-008 differs in checkpoint, inference backend, and output-token ceiling; cross-experiment performance numbers are not directly comparable.
- The source-license non-commercial restriction applies unless a separate license is obtained.
- Process memory is sampled per process; whole-system peak RAM and GPU memory were not measured for EXP-009.
- BF16 native fidelity comparison covers 253 tensors, not all 434 source tensors.

## Reproducibility and public evidence

The repository preserves the exact prompts, decoded responses, token IDs, stop reasons, per-prompt timing, artifact hashes, source verification identity, and process measurements. Model and QMF weights remain outside Git. The standalone Rust runner under [`experiments/exp-009-bf16-baseline/runner`](../experiments/exp-009-bf16-baseline/runner/) validates source and artifact identity, enforces exact prompt formatting/token counts, uses one pass, and refuses to overwrite existing run records.

- [Machine-readable EXP-009 summary and raw prompt responses](../experiments/exp-009-bf16-baseline/results.json)
- [Pinned experiment manifest](../experiments/exp-009-bf16-baseline/exp-009.toml)
- [Complete BF16 run, including raw text and generated IDs](../experiments/exp-009-bf16-baseline/results/response-bf16-run01.json)
- [Complete INT4 run, including raw text and generated IDs](../experiments/exp-009-bf16-baseline/results/response-int4-run01.json)
- [Calibrated compression tier manifest](../experiments/exp-009-bf16-baseline/results/compression-tier-manifest.json)
- [Generation-attempt manifest and process measurements](../experiments/exp-009-bf16-baseline/results/generation-attempt-manifest.json)
- [Copy-ready Reddit response with both prompts and full unedited answers](../experiments/exp-009-bf16-baseline/REDDIT_RESPONSE.md)
- [EXP-008 report and immutable raw record](REAL_WORLD_COMPRESSION_PROMPT_EXPERIMENT.md) and [`EXP-008 results JSON`](../experiments/exp-008-real-world-prompt-comparison/results.json)

The Qwen2.5-3B-Instruct [model card](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) and [license](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/raw/main/LICENSE) are upstream references.