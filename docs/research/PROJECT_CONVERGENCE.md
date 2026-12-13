# PROJECT CONVERGENCE — Permanent Cross-Architecture Research Governance

**Release Platform:** `v0.12.0 | CONVERGENCE`  
**Status:** Platform Engineering Complete · Production Campaigns Await Explicit Authorization

---

## 1. Mission & Architectural Continuity

PROJECT CONVERGENCE expands Quantum Morph Laboratory from its single-family/GENESIS foundation into an integrated cross-architecture quantization, calibration, inference, and verification laboratory written in pure safe Rust (`#![forbid(unsafe_code)]`, zero Python dependencies).

**Historical Preservation:**  
All PROJECT GENESIS results (`SmolLM2-135M`, `SmolLM2-360M`, `SmolLM2-1.7B`, `Qwen2.5-Coder-1.5B`), Hugging Face collection artifacts (**10 repositories, 31 QMFs, 71,409,615,633 bytes**), and canonical GENESIS manifests (`experiments/genesis-wave2/`) are permanently preserved unmodified.

---

## 2. Authoritative Research Waves

### Wave I | COGNITION — DeepSeek Reasoning Models (ACTIVE — Authorized 2026-12-12)
- **Authorized Sequential Model Queue (14B Ceiling, Superseding Prior 7B-First Order):**
  1. `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` (`ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562`, MIT)
  2. `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` (`916b56a44061fd5cd7d6a8fb632557ed4f724f60`, MIT)
  3. `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` (`6a6f4aa4197940add57724a7707d069478df56b1`, MIT)
  4. `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B` (`6e8885a6ff5c1dc5201574c8fd700323f23c25fa`, MIT)
  5. `deepseek-ai/DeepSeek-R1-Distill-Qwen-14B` (`1df8507178afcc1bef68cd8c393f61a886323761`, MIT)
- **Primary Research Objectives:**
  - Reasoning trace preservation vs. final-answer correctness (`<think>...</think>`)
  - Reasoning-token efficiency and token-cap truncation rates
  - Compression-induced reasoning collapse and repetition loops (`has_repeated_3gram_loop`)
  - Numerical fidelity (`KL divergence`, `perplexity`) vs. `convergence-suite-v1`, `titan-suite-v1`, `chimera-suite-v1`, `scribe-suite-v1`, and `micro-suite`
  - Adaptive LaTeX specialization (`QMR-275`) where canonical GENESIS thresholds qualify
- **Execution Gate:** Finish Wave I DeepSeek sequence, consolidated DeepSeek family study, and full GitHub + HF archival workflow before stopping for explicit Wave II (`PRISMATIC`) authorization.

### Wave II | PRISMATIC — Gemma 4 Model Family
- **Implemented Architecture Support (`v0.12.0`):** `E2B` (`5.1B`), `E4B` (`8.0B`), `12B` (`gemma4_unified`), `26B-A4B` (Sparse MoE + Dense MLP), `31B` (`256K` vocab, `attention_k_eq_v`, proportional RoPE)
- **Validation Status (`v0.12.0`):** Verified end-to-end across synthetic HF config admission, SentencePiece `Replace` + `<0xXX>` byte-fallback tokenizer, `<|thought>...<thought|>` trace parsing, Per-Layer Embeddings (PLE), KV sharing, `Qmf` BF16 & INT3 Hadamard compression, CPU/INT8-KV/`GpuHybrid` parity, and streaming BF16 calibration (`< 1e-5` logit parity). Live multi-gigabyte Hugging Face checkpoint acquisition and quantization campaigns remain deferred until authorized after Wave I.
- **Primary Research Objectives:** Architecture-aware compression of PLE gates/projections, parameter scaling across dense vs. sparse hybrid MoE (`26B-A4B`), tensor-role sensitivity, numerical reconstruction, integrated `74`-task behavioral preservation, and consumer `8 GiB` VRAM residency.

### Wave III | NEXUS — NVIDIA Open-Weight Models
- **Planned Target Class:** Applicable NVIDIA open-weight architectures (including relevant Nemotron families).
- **Mandatory Gate:** Full architectural inspection, tensor-role taxonomy, positional encoding / activation audit, and operator requirements analysis MUST precede any implementation or model acquisition. **No NVIDIA model download or compression is authorized under `v0.12.0`.**

---

## 3. Frozen Experimental Platform (`v0.12.0`)

Every future production CONVERGENCE compression and benchmark campaign MUST execute against the independently verified **`v0.12.0 | CONVERGENCE`** release binary and record all provenance fields in its campaign manifest:

1. Release tag (`v0.12.0`) and exact 40-char Git commit SHA
2. Binary executable SHA-256 (`Windows-x64.exe` / `Linux-x64` verified against `SHA256SUMS.txt`)
3. Upstream Hugging Face model ID, immutable commit revision, and weight file SHA-256s
4. Original BF16 `.qmf` identity, calibration corpus & `hessian_blocks` profile identity (`LayerCalibrationStats` SHA-256)
5. Benchmark specification versions and `spec_sha256` digests (`convergence-suite-v1`: `9a8b5978be127edaff15c19bc8c1221912bc6481f05cac798bdf420e9af98bea`)
6. Runtime backend (`gpu-hybrid` / `gpu` / `cpu`), KV cache mode (`int8` / `fp32` / `fp64`), `context_limit`, hardware GPU adapter, and CPU/RAM limits

---

## 4. Expanded 5-Suite Ecosystem (74 Tasks) & Adaptive Specialization

| Suite Identifier | Domain Scope | Scored Tasks | Role in Standard Campaign |
|---|---|---:|---|
| `titan-suite-v1` | Core reasoning, arithmetic, factual, JSON, code | 12 | Baseline capability & canonical qualifier (`>= 9/12`) |
| `chimera-suite-v1` | Alternative problem solving & generalization | 12 | Non-contaminated cross-check (`>= 9/12`) |
| `scribe-suite-v1` | Scientific & LaTeX authoring / repair | 16 | Structural formatting & LaTeX qualifier (`>= 12/16`) |
| `micro-suite` | Bounded instruction primitives | 10 | Compact-model signal floor |
| `convergence-suite-v1` | Integrated 8-category multi-stage reasoning | 24 | Cross-domain synthesis, contradiction & strict format (`>= 18/24` exploratory only) |
| **Total per Representation** | **Integrated 5-Suite Matrix** | **74** | Full evaluation across every authorized artifact |

**Canonical Adaptive Specialization Policy Preserved:**  
Initial campaign representations remain **Original BF16**, **INT3 General**, and **QMR-300 General**. Qualifying thresholds remain **`TITAN >= 9/12`**, **`CHIMERA >= 9/12`**, or **`SCRIBE >= 12/16`** in any initial representation, triggering **`QMR-275 LaTeX`** specialization and subsequent evaluation across all 5 suites (`74` tasks). The exploratory **`18/24`** CONVERGENCE threshold is explicitly **NOT active** as a specialization trigger pending empirical calibration and explicit versioned policy approval.

---

## 5. Standard 25-Step Campaign Lifecycle

1. Acquire & verify upstream HF revision and Safetensors checksums.
2. Perform architecture admission & VRAM/RAM safety preflight (`qml scope` / `qml inspect`).
3. Collect calibration Hessians on disjoint calibration corpora & forge authorized BF16 / INT3 / QMR representations.
4. Validate QMF container headers, per-blob CRC-32, whole-file CRC-32, and SHA-256.
5. Measure numerical reconstruction fidelity (`KL`, `perplexity`, Hessian quadratic error).
6–10. Execute `titan-suite-v1`, `chimera-suite-v1`, `scribe-suite-v1`, `micro-suite`, and `convergence-suite-v1` (`74` total tasks).
11. Run architecture-specific supplemental evaluations (e.g., native reasoning trace token audit for DeepSeek; PLE / KV-sharing / MoE sparsity telemetry for Gemma 4).
12–13. Evaluate canonical specialization qualification (`>= 9/12` TITAN/CHIMERA or `>= 12/16` SCRIBE); run `QMR-275 LaTeX` across all 5 suites when qualified.
14–22. Analyze results, publish validated bundles + cards to Hugging Face & official master collection, push immutable evidence to GitHub, reconcile repository/collection totals, verify green CI, and verify both permanent memorials byte-for-byte.
23–25. Perform audited redundant staging cleanup, deliver completion report, and pause for explicit owner authorization.

---

## 6. Permanent Execution Optimization Directive (`GpuFull` Preferred Default)

Effective across all active and future QML research campaigns, **`GpuFull` (`--backend gpu`) with INT8 KV caching** is the preferred execution backend wherever numerical validation, architecture compatibility, and hardware VRAM capacity permit:

1. **Mandatory Pre-Workload Backend Benchmarking:** Before launching multi-suite or long-context evaluations for any model or compressed artifact, run a bounded native backend preflight benchmarking `gpu` vs `gpu-hybrid` at the intended context length and KV-cache precision (`int8`).
2. **Numerical & Throughput Admission:** Verify numerical correctness (parity against validated `gpu-hybrid` / reference outputs), zero unexpected CPU operator fallbacks, safe VRAM headroom, and sustained decode throughput before committing to multi-hour runs.
3. **Hybrid Fallback Criteria:** Retain `gpu-hybrid` (or bounded streaming paths) ONLY when full GPU residency is unsupported by the architecture kernels, exceeds safe VRAM bounds, or proves demonstrably less suitable.
4. **Bottleneck Investigation:** Investigate sustained low GPU utilization (`< 25%`) or avoidable host CPU attention bottlenecks immediately rather than letting multi-hour workloads run uninspected.
5. **Provenance & Attribution Discipline:** Record the selected backend and justification in every campaign manifest and model report, clearly distinguish mixed-backend results, and never present unmatched cross-backend throughput numbers as controlled comparisons.
