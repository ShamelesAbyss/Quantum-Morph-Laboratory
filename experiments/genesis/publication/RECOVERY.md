---
license: apache-2.0
base_model: Qwen/Qwen2.5-Coder-1.5B-Instruct
base_model_revision: 2e1fd397ee46e1388853d2af2c993145b0f1098a
base_model_relation: quantized
pipeline_tag: text-generation
language:
- en
tags:
- qmf
- qmr
- quantized
- quantum-morph-laboratory
- experimental
- calibration
---

# Qwen2.5-Coder-1.5B-Instruct — native QMF research bundle

PROJECT GENESIS, 2026-12-10. Published by **ShamelesAbyss**. These are native
Quantum Morph Laboratory QMF-v1 artifacts. They are **not GGUF or directly
loadable by Transformers, llama.cpp or vLLM**. Use the stable QML v0.11.0 native
CLI through the project's ordinary GitHub Releases section:
https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/releases

The original source is Qwen/Qwen2.5-Coder-1.5B-Instruct at the immutable revision
above: 1,543,714,304 stored parameters, 3,087,467,144 source Safetensors bytes.
Apache-2.0 licensing, source SHA-256, configuration and tokenizer identities are
recorded in the source provenance and recovery manifest. The original checkpoint
was preserved read-only. Original source weights are not redistributed here.

## Representations and recommendation

**INT3 is the strongest fully evaluated general-purpose baseline in this pilot.**
No QMR variant established dependable general coding or scientific editing.
LaTeX-QMR-275 is a useful calibration-study representation, with improved literal
structure and exact editing relative to general QMR-275, but demonstrated
mathematical errors. General QMR-275 has substantial measured degradation.
QMR-300 completed TITAN7/12, CHIMERA6/12, SCRIBE2/16 tasks and38/63 checks. It improves general QMR-275 for9.1% more bytes, but fails4/6 factorial inputs and mathematical/exact-edit cases. The interrupted TITAN log is preserved; only its incomplete suite was rerun, without recompression.

All four compressed representations are published with explicit owner
authorization, including degraded experimental variants for reproducibility.
The original-precision BF16 control remains local and is reproducible from the
pinned upstream source; it is not an extra quantized baseline.

| Artifact | Complete bytes | Complete bpp | SHA-256 |
|---|---:|---:|---|
| `int3-general.qmf` | 627748445 | 3.253185 | `fcbba757f2f22280347d33e538e4a27ecd2388932070b2824f3ecbdfde228b2c` |
| `qmr-275-general.qmf` | 530650960 | 2.749996 | `01230504839a16aa946f4ca1657e84c064c2089820fda755e8f2ad11bcd215fb` |
| `qmr-275-latex.qmf` | 530649762 | 2.749989 | `de5a582807f4edbff4058ff1cd6d2f38a93f1ce82a45d9850f555371938b9c59` |
| `qmr-300-general.qmf` | 578893650 | 3.000004 | `face02d0fd4ac33c28dfef74ae5e5652df2e3a4939c25ae299b42f07464f52a0` |

Complete bpp includes the full QMF container, metadata, scales and checksums.

## Actual matched evaluation

Windows 11, i9-14900HX, approximately 32 GiB RAM, RTX 4070 Laptop GPU/Vulkan;
QML 0.11.0 WGPU Hybrid, 197 resident linear operators and zero linear CPU
fallbacks, INT8 KV, context 2048, greedy decoding, maximum 1024 generated tokens.
Ten-logical-CPU scheduling bound; one run per representation, no significance
claim. Hybrid execution still includes host work. Timing observations remain
in raw reports and are not a controlled speed superiority claim.

| Representation | TITAN /12 | CHIMERA /12 | SCRIBE all-check tasks /16 | Literal checks /63 | SCRIBE capped cases |
|---|---:|---:|---:|---:|---:|
| Original BF16 control | 8 | 7 | 2 | 44 | 0 |
| INT3 general | 7 | 7 | 1 | 38 | 1 |
| QMR-275 general | 5 | 4 | 1 | 30 | 4 |
| QMR-275 LaTeX | 5 | 3 | 2 | 42 | 0 |
| QMR-300 general | 7 | 6 | 2 | 38 | 0 |

These are small native heuristic/structural suites, **not retained intelligence,
general benchmark capability or mathematical accuracy**. The original control
also fails several tasks; independent Transformers parity was not tested.
SCRIBE's frozen SHA-256 is
3bb9f39bceec23e0b6476f533286b8b1f21b2589ae21aaf2859c300150bef6e0.
Its default 4096 context was explicitly overridden to 2048 for this campaign.

Separate compiled Rust factorial probes use six inputs (0,1,2,5,10,20): BF16 and
INT3 pass 6/6; general QMR-275 passes 2/6 despite a native checker pass; LaTeX-QMR
passes 6/6. QMR-300 passes 2/6. This is one function, not a general coding score. Exact untrimmed
SCRIBE-10 editing passes BF16 and LaTeX-QMR but fails INT3/general QMR-275 because
of an extra backslash; QMR-300 fails the same exact-edit check. Native scores are preserved unchanged. Frozen checkers
also accept some fenced JSON and do not establish executable correctness.

LaTeX-QMR produces a correct Taylor expansion but an incorrect product-rule
derivative. It is **not a trained LaTeX specialist**. General calibration used
six original snippets /196 tokens; LaTeX calibration used four /53 tokens.
Unequal token budgets confound causal domain attribution. This is activation
calibration and compression, not training or fine-tuning. No external training
corpus was acquired. Numerical fidelity and task evidence remain separate.

Native reference-fixture PPL ratios: INT3 1.118383; general QMR-275 1.231887;
LaTeX-QMR-275 1.430413; QMR-300 1.156029. These do not measure programming or
mathematical capability. The exploratory QMR-300 rung was chosen after observing
QMR-275 failures; there is no fresh independent final test set.

## Native use and recovery

Keep the QMF and sidecars together. Verify local files against SHA256SUMS.txt.
The original config.json is unchanged; runtime-config.json changes only maximum
context to 2048. chat_template.jinja is extracted verbatim from the original
tokenizer_config.json string. Generation config, vocabulary, merges, license and
upstream attribution are included. Source/cache identities and exact original
calibration fixtures are included; reusable binary caches remain local.

```text
qml generate int3-general.qmf --config runtime-config.json --tokenizer tokenizer.json --backend gpu-hybrid --kv-cache int8 --context-limit 2048 --chat --prompt "Explain binary search." --max-tokens 256 --temperature 0
qml prepare-publication qmr-275-latex.qmf
qml campaign run reproduction/general-campaign.json
qml campaign run reproduction/latex-campaign.json
```

Campaign reproduction requires the pinned original model.safetensors supplied
locally. Run heavyweight jobs sequentially, with ten workers and six GiB free
RAM. Do not overwrite source files. Full original benchmark reports and raw
per-task UTF-8 live under benchmarks; only local absolute path fields were
replaced with portable references, with transformation hashes recorded. Raw
responses and scores were not normalized, repaired or selectively discarded.
Functional probe source/results and exact-edit evidence are also included.

Windows isolated TeX compilation is unavailable and no TeX was executed. Python
outputs were statically reviewed, not executed. Rubric review was not blinded or
an independent human evaluation. Do not use these pilot results as evidence for
reliable scientific mathematics, unattended editing or broad coding competence.
See recovery-manifest.json, source provenance, calibration identities and the
complete raw evidence before drawing conclusions.

### In Loving Memory of Ashlan Haley Rapponotti

*June 21, 2003 – November 13, 2026*

For the beautiful woman who listened to my passions, believed in me, and made my world a happier place simply by being part of it.

Every creation, every discovery, and every milestone reached carries a piece of my heart dedicated to you.

**Forever loved. Forever missed. Forever remembered.** 💜
