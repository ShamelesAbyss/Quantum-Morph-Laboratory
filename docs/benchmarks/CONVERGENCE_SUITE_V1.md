# CONVERGENCE Suite v1 (`convergence-suite-v1`)

**Versioned Identifier:** `convergence-suite-v1`  
**Frozen Specification File:** [`experiments/convergence-suite-v1.json`](../../experiments/convergence-suite-v1.json)  
**Frozen Specification SHA-256:** `9a8b5978be127edaff15c19bc8c1221912bc6481f05cac798bdf420e9af98bea`  
**Scorer Implementation:** [`crates/qml-cli/src/convergence_benchmark.rs`](../../crates/qml-cli/src/convergence_benchmark.rs)

---

## 1. Purpose & Design Principles

`convergence-suite-v1` is a permanent, independently executable **24-task behavioral benchmark** evaluating integrated multi-stage reasoning, cross-domain knowledge synthesis, contextual retrieval, error repair, scientific documentation, strict constraint adherence, and logical contradiction detection without external proprietary judges or unsafe host code execution.

- **Disjointness Guarantee:** Every prompt (`CONV-01`–`CONV-24`) is strictly disjoint from all QML calibration corpora (`general`, `coding`, `scientific`, `latex` in `calibration_corpus.rs`).
- **Deterministic Execution:** Fixed greedy defaults (`temperature = 0.0`, `top_p = 1.0`, `seed = 42`, `max_new_tokens = 384`, `context_limit_tokens = 4096`).
- **Reasoning vs. Final Answer Separation:** When a model emits `<think>...</think>` or `<|thought>...<thought|>` traces, `split_reasoning_and_answer` separates reasoning word counts from the final answer. Automatic validators run **strictly against the final answer**—lengthy or correct intermediate reasoning cannot rescue an incorrect or truncated final answer.

---

## 2. Benchmark Structure (8 Categories x 3 Tasks = 24 Tasks)

| # | Category ID | Task IDs | Focus & Mixed Difficulty |
|---|---|---|---|
| 1 | `multi_stage_math_reasoning` | `CONV-01` – `CONV-03` | Multi-step throughput arithmetic, linear system + quadratic composition, bounded net-flow calculus |
| 2 | `algorithmic_problem_solving` | `CONV-04` – `CONV-06` | DP optimality trace (coin change), Dijkstra shortest-path trace, overflow-safe safe-Rust `lower_bound` |
| 3 | `cross_domain_integration` | `CONV-07` – `CONV-09` | Thermochemistry + kWh conversion, wire throughput + overhead framing, quantized VRAM + cloud run cost |
| 4 | `contextual_memory_retrieval` | `CONV-10` – `CONV-12` | Stateful cluster log reconciliation, ledger recall/replacement arithmetic, multi-exception retention policy |
| 5 | `error_detection_self_correction` | `CONV-13` – `CONV-15` | Harmonic vs. arithmetic mean flaw, off-by-one/underflow prefix-sum repair, LaTeX + physics/determinant repair |
| 6 | `scientific_reasoning_docs` | `CONV-16` – `CONV-18` | Dimensional analysis in LaTeX `align*`, calibration-vs-test leakage critique, `not measured`-preserving `tabular` |
| 7 | `complex_instruction_adherence` | `CONV-19` – `CONV-21` | Exact 4-key fence-free strict JSON schema, 3-line <45-word ordered `STEP1..STEP3`, descending primes + sum |
| 8 | `logical_consistency_contradiction` | `CONV-22` – `CONV-24` | Quantization/VRAM rule conflict checker, dense-vs-MoE statement contradiction pair, transitive schedule paradox |

---

## 3. Objective Validators & Scoring Telemetry

Every check is binary and deterministic (`no external AI judge`, `no untrusted host code execution`):

- **Validators (`Check` enum):** `exact_numeric`, `numeric_tolerance`, `valid_json_object_with_keys`, `valid_json_object_with_exact_keys` (strict `answer.trim()` parse, rejects surrounding prose), `json_array_len`, `json_string_array_equals`, `json_bool_equals`, `contains_all`, `contains_any` (case-insensitive), `not_contains`, `balanced_braces`, `balanced_environments`, `word_count_max`, `line_count_range`, `no_markdown_fence`, `ordered_tokens`.
- **Complete Pass Gate:** `complete_pass = all_checks_passed && !repetition_failure && !truncated` where `repetition_failure` triggers on 4+ occurrences of any word 3-gram and `truncated` triggers on unclosed `<think>` / `<|thought>` tags or hitting `max_new_tokens` before satisfying all checks.
- **Recorded Telemetry:** Total complete passes `/ 24`, partial diagnostic score (`passed_checks / total_checks`), per-category pass counts, per-check breakdown, reasoning vs. final-answer word counts, completion finish reasons, repetition counts, TTFT, decode/end-to-end throughput, CPU/GPU residency, and raw preserved text outputs (`convergence-raw-*/*.txt`).

---

## 4. Explicit Limitations

- **Structural vs. Semantic Boundaries:** Code tasks (`CONV-06`, `CONV-14`) verify structural invariants, safety constraints, and algorithmic markers deterministically without compiling or executing arbitrary model code on the host.
- **Specialization Status:** The candidate specialization threshold (`18/24`) remains exploratory and is **not active** under the canonical Adaptive Specialization Policy (`TITAN >= 9/12`, `CHIMERA >= 9/12`, `SCRIBE >= 12/16`).

---

## 5. Independent Execution

```sh
qml benchmark <MODEL_ID_OR_QMF> \
  --suite convergence-suite-v1 \
  --backend gpu-hybrid \
  --kv-cache int8 \
  --json-out ./convergence-report.json \
  --csv-out ./convergence-cases.csv
```
