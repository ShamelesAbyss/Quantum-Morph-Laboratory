# Q-Core CPU Inference Performance Audit (v0.10.0, `main` @ 41a9008)

## Bottleneck

End-to-end decode on CPU is dominated by quantized matvec kernels (projection weights ≈ 13 M
elements/token for the bench model; measured kernel throughput × weight count accounts for
roughly 90% of decode time). Attention, RMSNorm, RoPE, sampling and per-token allocations are
small at these sizes and were not changed.

Two structural inefficiencies in `crates/qml-quant`:

1. **INT8_SYM / INT4_SYM / INT4_ASYM** (`baselines.rs`): every element executed an integer
   division (`idx / group_size`) and a full software `f16_to_f32` decode of its group scale
   (and min for ASYM) — i.e. metadata was decoded `group_size` times per group.
2. **INT3_ASYM/Hadamard and INT2_ASYM** (`resonance.rs`): the per-group input sum `xsum` is
   row-independent but was recomputed for every row (`rows`× redundant work); INT3 also reloaded
   the same 3-byte packed block once per code (8× redundant loads).

## Changes (all bit-identical)

- `for_each_group_run` helper: iterates contiguous same-group runs of the flat index range;
  scale/min decoded once per run. Per-element arithmetic (`(q*scale)*x`, `nibble*scale+min`) and
  accumulation order are unchanged. Handles groups straddling row boundaries (flat grouping) and
  odd column counts (nibble parity). `group_size == 0` is already rejected by all constructors and
  `from_parts`; overflow guarded by `saturating_add`.
- `group_input_sums`: per-group `xsum` computed once per matvec, same left-to-right order.
- INT3: one 24-bit load per 8-code block; codes visited in the same column order.
- No format, serialization, dependency, `unsafe`, or public API changes. Existing QMF files benefit
  directly (no regeneration). Extra memory: one `Vec<f64>` of `ceil(cols/group_size)` per INT3/INT2
  matvec (e.g. 8 values for 1024 cols, g128); none for INT8/INT4.

## Methodology

- Hardware: cloud sandbox, `Intel(R) Xeon(R) Processor @ 2.90GHz`, 4 vCPUs reported (shared,
  noisy); rustc/cargo 1.100.1 stable, `--release`, `CARGO_INCREMENTAL=0`, CPU backend only.
- Harness: `crates/qml-runtime/tests/qcore_perf.rs` (`#[ignore]`, no new deps):
  `cargo test --release -p qml-runtime --test qcore_perf -- --ignored --nocapture --test-threads=1`
  - Kernels: 2048×1024 deterministic Gaussian matrix; 3 warm-up calls, then 15 samples of 20
    matvecs each; reports median µs/matvec.
  - Decode: synthetic Llama (vocab 2048, hidden 512, inter 1536, 4 layers, 8 heads / 4 KV heads)
    forged via `forge_safetensors_to_qmf`, loaded with `QCoreModel::from_qmf` (CPU), 32 greedy
    `forward_token` steps; 1 warm-up + 7 samples, median ms/token.
- Before/after: 3 interleaved invocations each (`git stash` of the kernel changes ↔ patched),
  table shows the median of the 3 per-invocation medians. Raw lines below.

## Results

| Kernel (2048×1024) | Before µs | After µs | Speedup |
|---|---|---|---|
| INT8_SYM_G128 | 1888.1 | 645.5 | 2.92× |
| INT4_SYM_G32 | 2175.1 | 937.5 | 2.32× |
| INT4_ASYM_G32 | 3208.1 | 979.9 | 3.27× |
| INT3_HADAMARD_G128 | 1136.6 | 773.9 | 1.47× |
| INT3_ASYM_G64 | 1095.9 | 799.9 | 1.37× |
| FP16 (control, unchanged) | 962.0 | 947.2 | ~1.0× |
| RVQ_D8_2X256 (control, unchanged) | 1359.2 | 1379.3 | ~1.0× |

| End-to-end decode | Before ms/tok | After ms/tok | Speedup |
|---|---|---|---|
| INT8_SYM_G128 | 12.897 | 4.862 | 2.65× |
| INT4_ASYM_G32 | 21.611 | 7.240 | 2.98× |
| INT3_HADAMARD_G128 | 7.800 | 5.885 | 1.33× |
| FP16 (control) | 7.178 | 6.979 | ~1.0× |

Raw per-invocation medians — before: INT8 kernel 2046.4/1867.7/1888.1, INT4S 2267.1/2150.8/2175.1,
INT4A 3208.1/3217.1/3112.7, INT3H 1092.4/1136.6/1159.3, INT3A 1095.9/1147.0/1091.2, FP16
962.0/942.1/1126.3, RVQ 1474.6/1359.2/1330.2; decode INT8 12.927/12.829/12.897, INT4A
21.238/22.193/21.611, INT3H 7.614/8.033/7.800, FP16 6.937/7.459/7.178.
After: INT8 686.3/645.5/641.2, INT4S 1088.6/937.5/922.2, INT4A 979.9/1029.0/977.3, INT3H
771.5/794.6/773.9, INT3A 799.9/820.1/788.5, FP16 972.3/947.2/940.2, RVQ 1389.1/1379.3/1364.6;
decode INT8 4.809/4.903/4.862, INT4A 7.406/6.957/7.240, INT3H 5.977/5.873/5.885, FP16
7.037/6.803/6.979.

## Correctness evidence

- `baselines::tests::grouped_run_matvec_kernels_are_bit_identical_to_elementwise_reference`:
  verbatim copies of the old INT8_SYM/INT4_SYM/INT4_ASYM kernels vs new, compared with
  `f64::to_bits` over 7 shapes (groups straddling rows, odd cols, group > cols, group = 1,
  serial `rows<64` and rayon paths).
- `resonance::tests::int3_int2_matvec_kernels_are_bit_identical_to_per_row_reference`: same for
  INT3/INT2 over 6 shapes incl. group sizes not multiple of 8, ragged tails, Hadamard on/off.
- `baselines::tests::for_each_group_run_partitions_range_in_order`.
- End-to-end: greedy decode final token identical before/after for every strategy across all runs
  (FP16 6, INT8 804, INT4A 1154, INT3H 395).
- Tolerance: none needed — exact bit equality.

## Verification run locally (sandbox)

- `cargo fmt --all -- --check` ✔
- `cargo clippy -p qml-quant -p qml-runtime -p qml-format --all-targets -- -D warnings` ✔
- `cargo test -p qml-quant -p qml-format -p qml-runtime` ✔ (all pass; 2 timing tests ignored)
- `cargo test -p qml-forge` ✔
- Not run here: full `cargo clippy/test --workspace`, `cargo deny check`, Windows CI, GPU paths
  (GPU shaders untouched; CPU kernels feed the same outputs).

## Limitations / deferred

- Sandbox timings are noisy (shared vCPUs); FP16 control shows ±15% swings. Speedups on desktop
  CPUs will differ; re-run the harness locally.
- Not changed (measured as not dominant or out of scope): FP16/BF16 per-element decode (possible
  bit-identical 256 KiB f16→f32 LUT), VQ/RVQ (already LUT-based), Ternary kernel, per-matvec
  `hadamard_signs` regeneration (O(cols) RNG), per-token `Vec` allocations in
  `forward_tail_from_hidden`, attention, prefill matmul, model init.
- INT4 kernels could be further sped up by processing both nibbles per byte; deferred.
- Nothing committed or pushed; README/RELEASE_NOTES/memorial untouched; CHANGELOG/HANDOFF not
  updated (left to the integrator).
