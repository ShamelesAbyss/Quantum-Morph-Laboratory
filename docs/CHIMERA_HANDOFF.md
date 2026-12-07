# PROJECT CHIMERA — Recovery Checkpoint & Universal Agent Handoff

> **Status:** Active Operation Continuity Checkpoint (`v0.9.0 | PROJECT CHIMERA: Hybrid Intelligence`)
> **Generated:** 2026-12-06T22:41:30-08:00
> **Repository:** `https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory` (branch `main`, base commit `5202044` -> checkpoint commit follows immediately)
> **Hugging Face Collection:** `https://huggingface.co/collections/ShamelesAbyss/quantum-morph-laboratory-6b15f26335f8a6a66b63fa0c`

---

## 1. Completed & Pending Milestones

### Completed & Archived
1. **Milestone 0–1 — `LiquidAI/LFM2.5-350M` (`lfm2`, `sha=9921cd4d82c0e3986887aa4b376f9446729ef8a3`, `LFM Open License v1.0`)**
   - Native `Lfm2ForCausalLM` pure-safe-Rust runtime parity verified (NumPy oracle + CPU/WGPU-Hybrid greedy parity, `BF16` `6/12` `titan-suite-v1`, `36.65 tok/s`).
   - Published & LFS-verified: [`ShamelesAbyss/LFM2.5-350M-QMF`](https://huggingface.co/ShamelesAbyss/LFM2.5-350M-QMF) (commit `8c484e2181fdf6672d35e6fb9eac29034db03e6d`):
     - `int3_hadamard.qmf` (`144,286,004 B`, `3.256 bpp`, `1/12`, `ppl 2.060x`, SHA-256 `2c5289d650e24c6977641500d725a62083997bab6ec9d6d075ba7703bd96d82d`)
     - `qmr-300.qmf` (`132,914,351 B`, `3.000 bpp`, `0/12`, `ppl 3.197x`, SHA-256 `261b3e6b35a6638da34b54a44c04994c43b5ea40c7041e9b21a65c19`)
     - `qmr-275.qmf` (`121,847,897 B`, `2.750 bpp`, `0/12`, `ppl 1.226x`, SHA-256 `6123e4b5a836e506240c04d51e5672c9eaf1e45133225d05e68fb3dd0ce2b644`)
   - Local files reclaimed (`local_reclaimed: true`).

2. **Milestone 2 — `LiquidAI/LFM3-1.7B` (`lfm3`, `sha=f382538cba9c99c6706a608e91c567c7b530b751`, `LFM Open License v1.0`)**
   - Native `Lfm3` hybrid runtime parity verified (`BF16` `9/12`, `12.23 tok/s`).
   - Published & LFS-verified: [`ShamelesAbyss/LFM3-1.7B-QMF`](https://huggingface.co/ShamelesAbyss/LFM3-1.7B-QMF) (commit `d75438090a85b82d4901d78edaf735e4240b1440`):
     - `int3_hadamard.qmf` (`704,368,568 B`, `3.259 bpp`, `5/12`, `ppl 1.293x`, `77.2%` top-1, SHA-256 `4e080c75d377e15f3dced4bbe41f229ad9d8f2b1e357598c180e0af51767e1a8`)
     - `qmr-275.qmf` (`594,266,330 B`, `2.750 bpp`, `3/12`, `ppl 1.978x`, `61.4%` top-1, SHA-256 `76087ff4eddb28a4e8b095f26d44a85fa262c5981062cc3220b29fa1ac89bdd3`)
     - `qmr-250.qmf` (`540,240,386 B`, `2.500 bpp`, `2/12`, `ppl 3.231x`, `53.2%` top-1, SHA-256 `22caa5962b0ba72915c25669cbbcb52d01f521d275e5cfb3f94ca0f9b762d335`)
   - Quality-gated & withheld locally: `qmr-225.qmf` (`0/12`, `8` rep loops), `qmr-200-v2.qmf` (`0/12`, `12` rep loops).
   - Local files reclaimed (`local_reclaimed: true`).

### In Progress (Active Campaign Target)
3. **Milestone 3a — `LiquidAI/LFM2.5-8B-A1B` (`lfm2_moe`, `sha=dd83f5cb02aa2938b66bba9a9998d38d0517c1f3`, `LFM Open License v1.0`)**
   - `LFM2.5-8B-A1B-BF16.qmf` (`16,936,552,864 B`, `16.001 bpp`) built and ChatML CPU/WGPU-Hybrid parity verified (`<|im_start|>user\nWhat is 17 * 13?...` -> `221` identical on both backends).
   - `titan-suite-v1` BF16 baseline completed (`experiments/chimera-v0.9.0/benchmarks/lfm2.5-8b-a1b-bf16.json`): **11/12 (91.7%), 0 repetition loops**, `0.75 tok/s` mean decode on 8 GiB RTX 4070 WGPU Hybrid (`active_parameters_per_token: 1,685,666,496 / 8,467,856,064`, `experts_evaluated: 241,560`, `experts_skipped: 1,690,920`, `expert_cache_hit_rate: 65.79%`, `expert_cache_resident_bytes: 5,108,673,408 / 5,114,744,304`).
   - **Active background ladder (`task-7323`):** `qml.exe resonance-ladder --model D:\QML-CHIMERA\original-models\LFM2.5-8B-A1B\model.safetensors --config ...\config.json --tokenizer ...\tokenizer.json --streaming-ref --calibrate --profiles int3,qmr-225,qmr-175-v2 --backend gpu-hybrid --kv-cache int8 --out-dir D:\QML-CHIMERA\compressed-qmf\LFM2.5-8B-A1B --json`.
     - Streaming BF16 reference (`_ref_logits.qref`, `87,552,912 B`) and `int3_hadamard.qmf` (`3,443,965,550 B`) completed on disk; QMR ladder (`qmr-225`, `qmr-175-v2`) running at ~`2.6 GiB` RAM.

### Preserved Unfinished & Deferred Research
4. **Milestone 3b (Preserved) — `LiquidAI/LFM2.5-24B-A2B` (`lfm2_moe`, `sha=3dc4cd09c9a2a99e1e819693e79d3aba5e9bb4f2`, `LFM Open License v1.0`)**
   - **Active background download (`task-7115`):** `scripts/chimera/download_hf_pinned.py --repo LiquidAI/LFM2.5-24B-A2B --revision 3dc4cd09c9a2a99e1e819693e79d3aba5e9bb4f2 --dest-dir D:\QML-CHIMERA\original-models\LFM2.5-24B-A2B --workers 4`.
   - Status at checkpoint: Shards `00001`, `00002`, `00006`, `00007` plus metadata (`config.json`, `tokenizer.json`, `model.safetensors.index.json`, `LICENSE`, `README.md`) complete; `00003`–`00005` (~85%) and `00008` (~65%) actively downloading (`00009`–`00010` queued).
   - **Continuity Policy:** Do **not** delete `D:\QML-CHIMERA\original-models\LFM2.5-24B-A2B` (including completed or `.part` shards). Do not start 24B compression until a dedicated follow-up session with fresh quota.
5. **Milestone 4 (Experimental Code / Deferred Execution) — `LiquidAI/LFM3-VL-2B` (`lfm3_vl`, `sha=2c4698d322e04fd09df81e41d9a21dbe88b438ea`)**
   - Pure-safe-Rust `vision.rs` (`Lfm3VlVisionModel`, bicubic resize, axial 2D RoPE, projector, `generate_multimodal`, CLI `--image`) implemented & passing 4 unit tests in `qml-runtime`, **marked experimental/unvalidated against live model weights** (weights not downloaded to conserve bandwidth/quota).
6. **Audio/Omni Audit Only — `LiquidAI/LFM3-Audio-2B` & `LiquidAI/LFM3-Omni-2B`**
   - Architectural feasibility & tensor schemas audited in `docs/CHIMERA_ARCHITECTURE.md`; runtime execution explicitly unsupported/deferred in `v0.9.0`.

---

## 2. Architecture & Workspace Capability Matrix (`v0.9.0`)

| Capability | Status in `v0.9.0` | Key Files |
| :--- | :--- | :--- |
| Liquid Hybrid (`Lfm2`, `Lfm3`, gated ShortConv) | **Verified** (350M & 1.7B published) | `crates/qml-runtime/src/{admission.rs,lib.rs,streaming.rs}` |
| Sparse MoE (`Lfm2Moe`, top-k sigmoid/softmax routing) | **Verified** (8B-A1B BF16 11/12 + telemetry) | `crates/qml-runtime/src/{moe.rs,lib.rs}` |
| Dynamic LRU GPU Expert Cache (8 GiB VRAM bounded) | **Verified** (5.11 GiB cap enforced) | `crates/qml-runtime/src/lib.rs`, `crates/qml-hardware/src/` |
| Liquid/MoE Resonance Protection (`conv`, `router`, `gate`) | **Implemented & Tested** | `crates/qml-scope/src/lib.rs`, `crates/qml-quant/src/resonance.rs` |
| `chimera-suite-v1` (12 Liquid/MoE/Structured cases) | **Implemented & Unit-Tested** | `crates/qml-cli/src/benchmark_cli.rs` |
| Q-Hub Architecture Identification & Badges | **Implemented & Checked** | `crates/qml-serve/src/hub.rs`, `crates/qml-desktop/src/qsynapse.rs` |
| PRISM Observatory & Telemetry Badges | **Implemented & Checked** | `crates/qml-desktop/src/{main.rs,views.rs,qsynapse.rs}` |
| `Lfm3Vl` Vision Tower & `--image` CLI | **Experimental** (unit tests pass; live weights deferred) | `crates/qml-runtime/src/vision.rs`, `crates/qml-cli/src/main.rs` |
| `LFM3-Audio-2B` / `LFM3-Omni-2B` | **Unsupported / Audit Only** | `docs/CHIMERA_ARCHITECTURE.md` (§3.5) |

---

## 3. Exact Local Directories & Storage Inventory (Before Selective CLEANSLATE-II)

- **Workspace:** `C:\Users\Shame\.gemini\antigravity\scratch\Quantum-Morph-Laboratory` (`D:\` free ~`447 GiB`, `C:\` free ~`785 GiB` at checkpoint)
- `D:\QML-CHIMERA\original-models\LFM2.5-8B-A1B\` — Full upstream `LFM2.5-8B-A1B` weights & metadata (eligible for cleanup ONLY after `ShamelesAbyss/LFM2.5-8B-A1B-QMF` LFS verification).
- `D:\QML-CHIMERA\compressed-qmf\LFM2.5-8B-A1B\` — Contains `LFM2.5-8B-A1B-BF16.qmf` (`16,936,552,864 B`), `_ref_logits.qref` (`87,552,912 B`), `int3_hadamard.qmf` (`3,443,965,550 B`), plus active QMR outputs from `task-7323`.
- `D:\QML-CHIMERA\original-models\LFM2.5-24B-A2B\` — **PRESERVED FUTURE MODEL**: pinned `LiquidAI/LFM2.5-24B-A2B` (`18` files, `44.669 GiB` total) streaming via `task-7115`.

---

## 4. Exact Continuation Commands (Resuming `LFM2.5-24B-A2B` or `LFM3-VL-2B` Later)

### Build & Environment Requirements
- Rust stable toolchain (`rustfmt`, `clippy`, `cargo-deny`), `rustc --edition=2024`, PowerShell 5.1+ / `pwsh`, Python 3.14 with `huggingface_hub` (`hf auth whoami` already configured via local keyring/token), GitHub CLI `gh`.
- Always pass `--offline` for workspace builds when offline (`Cargo.lock` is complete).
- Never embed secrets/tokens in repo files or `README.md`. Preserve the exact 388-byte Ashlan Haley Rapponotti memorial at EOF of `README.md` and `RELEASE_NOTES.md`, and keep external URLs in `README.md` restricted to the three canonical GitHub URLs enforced by `scripts/repository_policy.rs`.

### Resume `LFM2.5-24B-A2B` Download (If Partially Completed)
```powershell
python scripts\chimera\download_hf_pinned.py `
  --repo "LiquidAI/LFM2.5-24B-A2B" `
  --revision "3dc4cd09c9a2a99e1e819693e79d3aba5e9bb4f2" `
  --dest-dir "D:\QML-CHIMERA\original-models\LFM2.5-24B-A2B" `
  --workers 4
```

### Run Flagship `LFM2.5-24B-A2B` Streaming Ladder & Benchmark
```powershell
$src = "D:\QML-CHIMERA\original-models\LFM2.5-24B-A2B"
$out = "D:\QML-CHIMERA\compressed-qmf\LFM2.5-24B-A2B"
.\target\release\qml.exe resonance-ladder `
  --model "$src" --config "$src\config.json" --tokenizer "$src\tokenizer.json" `
  --streaming-ref --calibrate --profiles "int3,qmr-200-v2,qmr-175-v2" `
  --backend gpu-hybrid --kv-cache int8 --out-dir $out --json |
  Out-File -Encoding utf8 "experiments\chimera-v0.9.0\benchmarks\lfm2.5-24b-a2b-ladder.json"
```

### Known Bottlenecks & Notes
- `LFM2.5-8B-A1B-BF16` (`15.77 GiB`) thrashes the ~`5.11 GiB` GPU expert cache (`~0.75 tok/s` decode, `65.8%` cache hit rate). Quantized `<= 3.5 GiB` artifacts (`int3`, `qmr-225`, `qmr-175-v2`) fit inside the bounded LRU GPU expert cache without swapping.
- `LiquidAI/LFM*` models require ChatML (`<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n`) and BOS `<|startoftext|>` (`qml benchmark` and `Q-Synapse` apply this automatically).
- On `LFM2.5-8B-A1B`, `qml resonance-ladder --streaming-ref --calibrate` emits `calibration cache not published: cache exceeds budget` when writing `_cal_profile.qcal` to disk, while still applying the in-memory `ModelCalibrationProfile` to all ladder profiles in the same command.

### Recommended Next Assignment (Post-`v0.9.0`)
- Complete `LFM2.5-24B-A2B` streaming BOS-calibrated quantization ladder (`int3`, `qmr-200-v2`, `qmr-175-v2`) from the preserved `D:\QML-CHIMERA\original-models\LFM2.5-24B-A2B` directory, publish `ShamelesAbyss/LFM2.5-24B-A2B-QMF` (`lfm1.0`), and perform live-weight parity validation for experimental `LFM3-VL-2B` (`vision.rs`).
