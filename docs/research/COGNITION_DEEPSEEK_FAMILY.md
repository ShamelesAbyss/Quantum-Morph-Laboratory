# Consolidated DeepSeek Family Study — `PROJECT CONVERGENCE — WAVE I | COGNITION`

**Campaign:** `PROJECT CONVERGENCE — WAVE I | COGNITION` (`1.5B` → `14B` Authorized Sequence)  
**Machine-Readable Evidence:** [`experiments/cognition/family-study/family-summary.json`](../../experiments/cognition/family-study/family-summary.json) · [`family-summary.csv`](../../experiments/cognition/family-study/family-summary.csv)  
**Targeted Platform Regression Record (`v0.12.0` vs `v0.12.1`):** [`experiments/cognition/v0.12.1-regression-check.json`](../../experiments/cognition/v0.12.1-regression-check.json)  
**Master Hugging Face Collection:** https://huggingface.co/collections/ShamelesAbyss/quantum-morph-laboratory-6b15f26335f8a6a66b63fa0c

---

## 1. Scope, Binary Boundary & Methodological Transparency

Between December 12–14, 2026, Wave I evaluated **five sequential DeepSeek reasoning checkpoints (`1.78B` → `14.77B`)** across Qwen2.5, Llama 3, and Qwen3-0528 backbones on a single consumer workstation (`Windows 11`, `Intel Core i9-14900HX`, `32 GiB RAM` (`31.78 GiB` visible), `NVIDIA RTX 4070 Laptop GPU 8 GiB / Vulkan`, `10` CPU workers, `6.0 GiB` immutable free host RAM floor):

1. **`deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`** (`ad9f0ae0`, MIT, `1,777,088,000` params) — measured on frozen **`v0.12.0 | CONVERGENCE`** ([report](COGNITION_DEEPSEEK_R1_QWEN_1_5B.md)).
2. **`deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`** (`916b56a4`, MIT, `7,615,616,512` params) — measured on frozen **`v0.12.0 | CONVERGENCE`** ([report](COGNITION_DEEPSEEK_R1_QWEN_7B.md)).
3. **`deepseek-ai/DeepSeek-R1-Distill-Llama-8B`** (`6a6f4aa4`, MIT, `8,030,261,248` params) — measured on frozen **`v0.12.1 | RESONANCE`** after resolving the `v0.12.0` `llama3` RoPE blocker ([report](COGNITION_DEEPSEEK_R1_LLAMA_8B.md)).
4. **`deepseek-ai/DeepSeek-R1-0528-Qwen3-8B`** (`6e8885a6`, MIT, `8,190,735,360` params) — measured on frozen **`v0.12.1 | RESONANCE`** with native `qwen3` `q_norm`/`k_norm` + `yarn` RoPE (`legacy_attn_factor` provenance preserved) ([report](COGNITION_DEEPSEEK_R1_0528_QWEN3_8B.md)).
5. **`deepseek-ai/DeepSeek-R1-Distill-Qwen-14B`** (`1df85071`, MIT, `14,770,033,664` params) — measured on frozen **`v0.12.1 | RESONANCE`** ([report](COGNITION_DEEPSEEK_R1_QWEN_14B.md)).

### Explicit Platform Version Boundary (`v0.12.0` → `v0.12.1`)
- Models 1 and 2 remain **immutable `v0.12.0` historical measurements** and were NOT re-run from scratch under `v0.12.1`. Models 3–5 executed exclusively on the verified **`v0.12.1 | RESONANCE`** portable binary (`SHA-256: f6af0eb633dd14818661ab63df156baa41bb73520a3b83aea4ff8df060db2378`).
- Prior to publishing `v0.12.1`, greedy generation regressions (`--backend gpu --kv-cache int8`, `v0.12.0` vs `v0.12.1`) confirmed **bit-exact token-ID parity** on `SmolLM2-135M` BF16 (`11/11` tokens), `DeepSeek-R1-Distill-Qwen-1.5B` `QMR-300` (`32/32` tokens), and `DeepSeek-R1-Distill-Qwen-7B` `QMR-300` (`32/32` tokens), alongside `< 1e-13` RoPE inverse-frequency parity against `transformers v4.51.0`.
- **Causal Scope Caveat:** Because training data, architecture, tokenizer, RoPE scaling, and (at `1.5B` vs `7B–14B`) `gpu-hybrid` vs `GpuFull` execution co-vary across models, this study documents empirical checkpoint measurements rather than claiming a universal scaling law or isolating newly added `v0.12.0`/`v0.12.1` stabilization terms via controlled older-binary ablations.

![Wave I DeepSeek Scaling & 8 GiB VRAM Residency](../../assets/charts/cognition-deepseek-scaling.svg)

---

## 2. Consolidated Five-Model Quantitative Table

| Model · Profile (Ver) | QMF GiB | VRAM GiB | PPL (Cand/Ref) | PPL Ratio | Mean KL | Top-1 | Comp. Fid | TITAN `/12` | CHIMERA `/12` | SCRIBE `/16` | CONV `/24` | `8K/4K` Closed `</think>` | `8K/4K` Caps | `8K/4K` Diagnostic Match | Decode (`tok/s`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `1.5B` · `BF16` (`v0.12.0`) | `3.31` | `2.88` | `14.76 / 14.76` | `1.000×` | `0.000` | `100.0%` | `100.0%` | `5` | `4` | `0` | `4` | `11/12` | `2` | `3/12` (`\boxed{}`) | `7.85` *(hybrid)* |
| `1.5B` · `INT3` (`v0.12.0`) | `0.67` | `0.58` | `17.53 / 14.76` | `1.188×` | `0.324` | `72.7%` | `78.5%` | `4` | `1` | `1` | `0` | `6/12` | `6` | `0/12` (`\boxed{}`) | `19.87` *(hybrid)* |
| `1.5B` · `QMR-300` (`v0.12.0`) | `0.62` | `0.53` | `19.45 / 14.76` | `1.318×` | `0.510` | `74.4%` | `75.1%` | `2` | `1` | `0` | `0` | `7/12` | `5` | `2/12` (`\boxed{}`) | `6.16` *(h)* / `56.36` *(gpu)* |
| `7B` · `INT3` (`v0.12.0`) | `2.88` | `2.68` | `15.34 / 14.01` | `1.095×` | `0.261` | `82.4%` | `86.9%` | `6` | `5` | `2` | **`8`** | **`12/12`** | `1` | `4/12` (`\boxed{}`, `1/12` strict) | `25.54` *(GpuFull)* |
| `7B` · `QMR-300` (`v0.12.0`) | `2.66` | `2.46` | `18.94 / 14.01` | `1.352×` | `0.466` | `75.0%` | `74.5%` | `5` | `4` | **`3`** | `5` | `11/12` | `1` | `4/12` (`\boxed{}`, `1/12` strict) | `25.44` *(GpuFull)* |
| `Llama-8B` · `INT3` (`v0.12.1`) | `3.04` | `2.84` | `17.36 / 14.56` | `1.192×` | `0.239` | `84.1%` | `84.0%` | `5` | `3` | `1` | `4` | `8/12` | `4` | **`3/12` strict `<final>`** | `26.59` *(GpuFull)* |
| `Llama-8B` · `QMR-300` (`v0.12.1`) | `2.80` | `2.61` | `17.63 / 14.56` | `1.211×` | `0.353` | `78.8%` | `80.7%` | `5` | `3` | `1` | `3` | `11/12` | `1` | `4/12` (`\boxed{}`) | `23.40` *(GpuFull)* |
| `Qwen3-8B-0528` · `INT3` (`v0.12.1`) | `3.10` | `2.87` | `9.61 / 9.00` | `1.069×` | `0.261` | `83.5%` | `88.6%` | `2` | `1` | `1` | `4` | `4/12` | `8` | `0/12` | `22.83` *(GpuFull)* |
| `Qwen3-8B-0528` · `QMR-300` (`v0.12.1`) | `2.86` | `2.63` | **`9.10 / 9.00`** | **`1.012×`** | `0.417` | `80.1%` | **`89.5%`** | `2` | `4` | `0` | `0` | `4/12` | `8` | `0/12` | `20.60` *(GpuFull)* |
| `14B` · `INT3` (`v0.12.1`) | `5.59` | `5.30` | `11.35 / 10.47` | `1.084×` | **`0.123`** | **`89.2%`** | **`90.7%`** | **`6`** | `5` | `1` | **`8`** | *Refused (`6 GiB` floor)* | — | — | `4.71` *(GpuFull)* |
| `14B` · `QMR-300` (`v0.12.1`) | `5.16` | `4.86` | `11.90 / 10.47` | `1.136×` | `0.203` | `85.2%` | `86.6%` | `5` | **`5`** | `1` | `4` | `10/12` | `2` | **`10/12` raw ans** (`0/12` strict) | `5.59` *(GpuFull)* |

---

## 3. Synthesis Across the Twelve Research Dimensions

1. **Reasoning Preservation Across Parameter Scales (`1.5B` → `7B` → `8B` → `14B`):** Compressed `1.5B` suffered severe `4096`-token budget exhaustion (`5–6/12` capped, `6–7/12` `</think>` closure, `0/24` `CONVERGENCE`). Scaling to `7B–14B` markedly stabilized structured completion on the original R1 distills: `Qwen-7B` (`11–12/12` `</think>`, `1` cap, `4/12` `\boxed{}`), `Llama-8B` (`8–11/12` `</think>`, `3/12` strict `INT3`, `4/12` `\boxed{}` `QMR-300`), and `Qwen-14B QMR-300` (`10/12` `</think>`, **`10/12` exact answers** in `R01–R10`).
2. **Qwen2.5 vs. Llama 3 vs. Qwen3 Architectural Differences:** Under `QMR-300`, `Qwen2.5-7B` held lower KL/PPL on `INT3` (`1.095×` vs `1.352×`), whereas `Llama-8B` narrowed the `INT3`/`QMR-300` PPL gap (`1.192×` vs `1.211×`) and achieved `11/12` `</think>` closure on `QMR-300`. `Qwen3-8B-0528` (`q_norm`/`k_norm` + YaRN `factor=4.0`) recorded the lowest BF16 reference PPL (`9.00`) and compressed PPL distortion (`1.012×` `QMR-300`), while scaling to `48`-layer `14B` pushed KL down to **`0.123`** (`INT3`) and Top-1 up to **`89.2%`** while raising INT8 KV peak from `57.8 MiB` (`7B`) to `132.0 MiB` (`Llama-8B`), `148.5 MiB` (`Qwen3-8B`), and `198.0 MiB` (`14B`) at `ctx=2048`.
3. **Original R1 Distill vs. R1-0528 Distillation:** `DeepSeek-R1-0528-Qwen3-8B` had markedly better calibration-text fluency (`Ref PPL 9.00` vs `14.01–14.56`) than original R1 checkpoints, yet its unconstrained greedy reasoning traces are substantially deeper (`8/12` reasoning cases saturated `4096` tokens, `7–13/24` repetition failures in `CONVERGENCE`) than `Qwen-7B` (`1/12` cap) or `Llama-8B` (`1–4/12` caps).
4. **Hessian-Weighted Numerical Sensitivity (`CONVERGENCE` Mathematics):** Using `Block-Hessian` quadratic distortion screening, `MAP-B` bit allocation (`3.00 bpp` exact target), and condition-aware GPTQ damping, `QMR-300` preserved competitive final-layer cosine similarity (`0.855–0.950`) across 28–48 layers (`0.224` Frobenius error at `14B`), even achieving lower calibration PPL (`1.012×` vs `1.069×`) than higher-bpp `INT3` on `Qwen3-8B-0528`. Controlled ablations separating Hessian sensitivity vs. uniform damping without the v0.12.0 baseline change remain out of scope here.
5. **QMR-300 General (`3.00 bpp`) vs. INT3 General (`3.25 bpp`) Compression:** Across all 5 models, `INT3` (`~3.251 bpp`, `~4.92×` ratio) generally leads on KL (`0.123–0.324` vs `0.203–0.510`), Top-1 (`72.7%–89.2%` vs `74.4%–85.2%`), and `CONVERGENCE` (`8/24` at `7B` & `14B`), while `QMR-300` (`3.000 bpp`, `5.333×` ratio) trims **`~239–465 MB`** (`~0.23–0.44 GiB` VRAM). At the `14B` ceiling on an 8 GiB / 32 GiB laptop, that `~0.95 GiB` host working-set savings made `QMR-300` **`+17–20%` faster** (`5.08–5.66` vs `4.35–4.72 tok/s`) and uniquely allowed it to clear the immutable `6.0 GiB` host RAM safety floor at `8K` context.
6. **Perplexity, KL Divergence & Top-1 Token Agreement:** Perplexity ratio improved dramatically from `1.5B` (`1.19–1.32×`) to `14B` (`1.08–1.14×`), KL fell monotonically on `INT3` across Qwen2.5 scale (`0.324` → `0.261` → `0.123`) and `QMR-300` (`0.510` → `0.466` → `0.203`), and Top-1 rose from `72.7%` to **`89.2%` (`INT3`)** / **`85.2%` (`QMR-300`)**.
7. **Reasoning Efficiency, Length & Compression-Induced Collapse:** Short-budget **`MICRO` (`max=128`) scored `0/10` across every single DeepSeek representation including `1.5B BF16`** because DeepSeek-R1 always opens with multi-hundred-token `<think>` chains. Under `8K/4K` greedy budgets, collapse took two forms: infinite-loop saturation (`R11` on `14B QMR-300`: `"Wait, no, wait."`) and budget exhaustion from overlong exploration (`0528-Qwen3-8B`), whereas clean derivations resolved quickly (`338–2,097` tokens on `14B QMR-300 R01–R10`). Prompt wrapper compliance remained fragile: `14B QMR-300` computed `10/12` exact solutions (`R01–R10`) while echoing the prompt example text `<final>ANSWER</final> <value>` instead of `<final><value></final>`, and `7B` / `Llama-8B` frequently preferred `\boxed{...}` (`4/12`).
8. **Adaptive Specialization Outcomes:** Under frozen canonical GENESIS thresholds (`TITAN >= 9/12`, `CHIMERA >= 9/12`, or `SCRIBE >= 12/16`), **none** of the 5 DeepSeek checkpoints (`TITAN` peaks `6/12`, `CHIMERA` `5/12`, `SCRIBE` `3/16`) qualified for conditional `QMR-275 LaTeX` specialization (`5/5 skip-specialization`), largely because greedy short-budget chat/formatting/LaTeX gates penalize long `<think>` prefixes before final tags.
9. **Native Inference Performance & Resource Consumption:** Moving from `gpu-hybrid` to **`GpuFull` (`--backend gpu`, INT8 KV)** yielded **`5.5–9.0×` decode speedups** across `1.5B–8B` (`56.36 tok/s` at `1.5B`, `25–27 tok/s` at `7B–8B`, `18–23 tok/s` on `Qwen3-8B-0528`). At `14B`, both `INT3` (`5.30 GiB` VRAM weights) and `QMR-300` (`4.86 GiB` VRAM weights) still executed **100% GPU-resident** (`337/337` GPU ops, `0` CPU fallbacks) at `4.35–5.66 tok/s`, demonstrating practical sub-8-GiB laptop inference of compressed 14B models (`27.51 GiB` BF16 → `4.86 GiB` weight VRAM). Note that host Vulkan staging + dense F32 tables hit `12.05 GiB` peak working set on `14B INT3`, crossing the `6 GiB` free host RAM safety floor (`5.82 GiB` min free) under `18.0 GiB` baseline free RAM, whereas `14B QMR-300` (`11.10 GiB` peak WS) cleared at `6.82 GiB` min free.
10. **`CONVERGENCE` (`24`-Task Cross-Domain) Suite Progression:** Compressed models scaled from `0/24` (`1.5B`) to `4/24` (`Llama-8B` / `Qwen3-8B-0528 INT3`), `5/24` (`Qwen-7B QMR-300`), and **`8/24`** (`Qwen-7B INT3` and `Qwen-14B INT3`), showing clear capacity separation vs. pre-`7B` baselines even under strict greedy deterministic scoring.
11. **Numerical Fidelity vs. Behavioral Correctness (`cognition-fidelity-vs-behavior.svg`):** **Strong calibration-text perplexity (`1.012×` on `Qwen3-8B-0528 QMR-300`) does NOT imply superior downstream reasoning stability.** Conversely, `Qwen-7B` (`1.095–1.352×` PPL) and `Qwen-14B QMR-300` (`1.136×` PPL) completed far more reasoning problems (`4/12` `\boxed{}` and `10/12` raw ground truth, respectively) with far fewer loops and caps.

![COGNITION Fidelity vs Reasoning Behavior](../../assets/charts/cognition-fidelity-vs-behavior.svg)

12. **Comparison Against Historical GENESIS Findings:** Mirrors [`GENESIS_SMOLLM2_FAMILY.md`](GENESIS_SMOLLM2_FAMILY.md) in rejecting scalar PPL as a sole predictor of downstream reliability, while extending QML's scale proof by **`8.3×` parameters** over SmolLM2-1.7B (`14.77B` vs `1.7B`) and validating **100% GPU-resident native Rust execution (`GpuFull`)** across Llama 3 and YaRN Qwen3 attention architectures within `8 GiB` VRAM.

---

## 4. Collection Final State & Next Campaign Boundary

- **Published Wave I Bundles (All verified via anonymous `curl.exe` full-file SHA-256 readbacks):**
  1. `ShamelesAbyss/DeepSeek-R1-Distill-Qwen-1.5B-QMF` (`b58377263b87d47b194c09e1ebc7fd90c6caae8a`)
  2. `ShamelesAbyss/DeepSeek-R1-Distill-Qwen-7B-QMF` (`7a5fdf562b2e3da9fdba9d7dfac2fe33d3036f4a`)
  3. `ShamelesAbyss/DeepSeek-R1-Distill-Llama-8B-QMF` (`17ffd95a8995d98120616668c505fe7caaac33ed`)
  4. `ShamelesAbyss/DeepSeek-R1-0528-Qwen3-8B-QMF` (`4298dcf16323f7d40fe807113ab6362eb72497df`)
  5. `ShamelesAbyss/DeepSeek-R1-Distill-Qwen-14B-QMF` (`589603ee54a47e1c3261824e6b4fbe5e7213ee6a`)
- **Final Reconciled Master Collection:** **15 repositories, 42 QMF artifacts, `106,521,198,845` weight bytes**.
- **Campaign Boundary:** Execution stopped strictly at the **`14B` ceiling**. Larger DeepSeek checkpoints (`32B`, `70B`), **Wave II | PRISMATIC** (Gemma 4), and **Wave III | NEXUS** (NVIDIA) remain **paused** awaiting explicit owner authorization.
