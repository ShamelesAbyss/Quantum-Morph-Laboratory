# PROJECT CHIMERA — Universal Agent Handoff & Continuity Record

> **Release Status:** **`v0.9.0 | PROJECT CHIMERA: Hybrid Intelligence` PUBLISHED & VERIFIED**  
> **Release URL:** `https://github.com/ShamelesAbyss/Quantum-Morph-Laboratory/releases/tag/v0.9.0`  
> **Git Branch & Release Tag:** `main` (`v0.9.0` -> `fe47a0a71a70d897538a71f335431007496deb80`, followed by this handoff commit on `main`)  
> **Generated:** 2026-12-06T23:18:30-08:00  
> **Hugging Face Collection:** `https://huggingface.co/collections/ShamelesAbyss/quantum-morph-laboratory-6b15f26335f8a6a66b63fa0c`

---

## 1. Release `v0.9.0` Verification Status (All 6 Assets Published)

GitHub Actions workflow run **`47768751231`** (`release(v0.9.0): PROJECT CHIMERA — Hybrid Intelligence`) succeeded across `build (ubuntu-latest)`, `build (windows-latest)`, `dependency-policy`, `assemble`, `publish`, and independent unauthenticated **`verify-public`**.

| Release Asset | Size (Bytes) | Verified GitHub SHA-256 |
|---|---:|---|
| `Quantum-Morph-Laboratory-v0.9.0-Windows-x64.exe` | 20,921,856 | `5780b704697ea8711922a61b082dacbeb199a403cb2d855b2d39f7cf0706b3e3` |
| `Quantum-Morph-Laboratory-v0.9.0-Windows-x64-Portable.zip` | 26,444,553 | `3d9f3bc6fa1996ecc37fc0156cc8577397e177b187cf64e39e950a6a57528d00` |
| `Quantum-Morph-Laboratory-v0.9.0-Linux-x64.tar.gz` | 29,638,231 | `71564f15b9c7823554178adece4a765039b782b70c9242393863d3218c22d5ca` |
| `Quantum-Morph-Laboratory-v0.9.0-Source.tar.gz` | 12,387,679 | `f1d0cafa865ae366210e7ce9ab96dafeb1d08c1acd66b571d84ffeb48897622e` |
| `RELEASE_MANIFEST.json` | 843 | `a1d0caea5c87c224dac44e2926d6629cf1db0c538d4dfbd0c41705f96a953e06` |
| `SHA256SUMS.txt` | 552 | `dee379f3984c9d097eeab0da97db0d39be6e74c9d3534a4a99d864c372c10df5` |

All local release gates passed before tagging `v0.9.0`: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --offline -- -D warnings`, `cargo test --workspace --offline`, `cargo deny check`, `scripts/repository_policy.rs` (`64` docs + exact 388-byte memorial + `6/6` tests), and `scripts/release_contract.rs` (`11/11` unit tests + `validate . v0.9.0 fe47a0a`).

---

## 2. Architecture & Capability Matrix

### Verified & Shipped in `v0.9.0`
- **LiquidAI Hybrid Execution (`lfm2`, `lfm3`):** Short-gated causal 1D convolution blocks (`in_proj -> B * x -> short_conv(k=3) -> C * y -> out_proj`) alternating with GQA (`q_layernorm` / `k_layernorm`, partial/layer-selective RoPE), `<|startoftext|>` BOS priming, ChatML formatting, and `<think>` reasoning handling (`crates/qml-runtime/src/{admission.rs,lib.rs,streaming.rs}`).
- **Sparse Mixture-of-Experts (`lfm2_moe`):** Stacked 3D `w1`/`w2`/`w3` expert routing with normalized sigmoid top-k selection (`crates/qml-runtime/src/{moe.rs,lib.rs}`).
- **Dynamic LRU GPU Expert Cache (`qml-runtime`, `qml-hardware`):** Bounded VRAM expert cache (~`5.11 GiB` cap on `7.76 GiB` RTX 4070) and live `runtime.sparse_moe` telemetry.
- **Architecture-Aware Compression (`qml-scope`, `qml-quant`):** `ConvKernel`, `MoeRouter`, and `GateWeight` sensitivity protection inside `ResonanceMapB` alongside the single-`INT3`-baseline policy (`AGENTS.md`).
- **Observatory, Hub & Benchmarks (`qml-serve`, `qml-desktop`, `qml-cli`):** Liquid/MoE Q-Hub compatibility badges (`crates/qml-serve/src/hub.rs`), PRISM & Q-Synapse live telemetry panels, `2560x1440` CHIMERA captures (`assets/screenshots/chimera/`), and the 12-case `chimera-suite-v1` suite (`crates/qml-cli/src/benchmark_cli.rs`).

### Experimental / Pending / Deferred Capabilities
- **`Lfm3VlForConditionalGeneration` (`crates/qml-runtime/src/vision.rs`, `qml-cli` `--image`):** Marked **Experimental**. Pure-safe-Rust `VisionTower` (`smart_resize`, bicubic image preprocessing, axial 2D RoPE, spatial-merge conv + projector, token splicing) compiles cleanly and passes 4 unit tests in `qml-runtime`, **but live model weights (`LiquidAI/LFM3-VL-2B`) have not been downloaded or parity-tested**.
- **`LFM3-Audio-2B` & `LFM3-Omni-2B`:** **Unsupported / Audit Only** (`docs/CHIMERA_ARCHITECTURE.md` §3.5).

---

## 3. Hugging Face Publication & Verification Status

All CHIMERA Liquid repositories are published under upstream **`LFM Open License v1.0`** (`license: other`, `license_name: lfm1.0`, `license_link: LICENSE`, verbatim upstream `LICENSE`, `ATTRIBUTION.md`, tokenizer/config recovery files, `SHA256SUMS.txt`), added to Collection [`ShamelesAbyss/quantum-morph-laboratory-6b15f26335f8a6a66b63fa0c`](https://huggingface.co/collections/ShamelesAbyss/quantum-morph-laboratory-6b15f26335f8a6a66b63fa0c), and tracked in `experiments/chimera-archival-manifest.json` (`18` verified QMF files total across `5` repos when combining CHIMERA's `6` + TITAN/CLEANSLATE's `12`).

| HF Repository | Pinned Commit | Public & Collection | Verified QMF Artifacts (LFS SHA-256 Confirmed) |
|---|---|---|---|
| `ShamelesAbyss/LFM2.5-350M-QMF` | `8c484e2181fdf6672d35e6fb9eac29034db03e6d` | Yes / Yes | `int3_hadamard.qmf` (`144,286,004 B`), `qmr-300.qmf` (`132,914,351 B`), `qmr-275.qmf` (`121,847,897 B`) |
| `ShamelesAbyss/LFM3-1.7B-QMF` | `d75438090a85b82d4901d78edaf735e4240b1440` | Yes / Yes | `int3_hadamard.qmf` (`704,368,568 B`), `qmr-275.qmf` (`594,266,330 B`), `qmr-250.qmf` (`540,240,386 B`) |
| `ShamelesAbyss/LFM2.5-8B-A1B-QMF` | *Not yet created* | Ready locally | Ladder complete: `int3_hadamard.qmf` (`3,443,965,550 B`, `1.031x` PPL), `qmr-225.qmf` (`2,381,578,294 B`, `1.692x` PPL); withhold `qmr-175-v2.qmf` (`35.59x`, collapsed) |
| `ShamelesAbyss/LFM2.5-24B-A2B-QMF` | *Not yet created* | Pending | All **`18/18` source files (`44.669 GiB`)** downloaded & size-verified locally (`10/10` shards complete) |

---

## 4. Measured CHIMERA Benchmark Summary (`RTX 4070`, `WGPU Hybrid`, `kv=int8`)

- **`LFM2.5-8B-A1B-BF16.qmf` (`16.001 bpp`, `15.77 GiB`, `titan-suite-v1`):** **`11/12 (91.7%)`**, `0` loops, `0.75 tok/s` mean decode (`active_parameters_per_token: 1,685,666,496 / 8,467,856,064`, `241,560` evaluated vs `1,690,920` skipped experts, `65.79%` GPU cache hit rate at `5,108.67 / 5,114.74 MiB`). Sole miss: case 6 (`instruction_constraint_no_x`) spent 256 tokens inside `<think>` mentioning `'x'`.
- **`LFM3-1.7B` (`titan-suite-v1`, `ref_ppl=11.39`):** `BF16` `9/12` (`12.23 tok/s`) · `INT3` `5/12` (`1.293x` PPL, `77.2%` top-1) · `QMR-275` `3/12` (`1.978x`) · `QMR-250` `2/12` (`3.231x`) · withheld `< 2.50 bpp` loop collapses (`qmr-225`, `qmr-200-v2`).
- **`LFM2.5-350M` (`titan-suite-v1`):** `BF16` `6/12` (`36.65 tok/s`) · `INT3` `1/12` (`2.060x` PPL) · `QMR-300` `0/12` (`3.197x`) · `QMR-275` `0/12` (`1.226x` PPL).

---

## 5. Preserved Local Models, Active Background Processes & Selective CLEANSLATE-II

### Active & Completed Operations at Final Handover
1. **`task-7323` (`qml.exe` `resonance-ladder`) — COMPLETED (`exit code 0`):** Finished all 3 BOS-calibrated profiles on `LFM2.5-8B-A1B` (`experiments/chimera-v0.9.0/benchmarks/lfm2.5-8b-a1b-ladder.json`):
   - `INT3_HADAMARD_GPTQ` (`3.254 bpp`, `3,443,965,550 B`): `1.031x` PPL (`71.50` vs `69.33`), `54.4%` top-1, `0.868` cosine, `2.95 tok/s` gen, `catastrophic_failure: false`.
   - `QMR-225_GPTQ` (`2.250 bpp`, `2,381,578,294 B`): `1.692x` PPL (`117.28`), `52.6%` top-1, `0.846` cosine, `2.24 tok/s` gen, `catastrophic_failure: false`.
   - `QMR-175-v2_GPTQ` (`1.750 bpp`, `1,852,256,772 B`): `35.592x` PPL, `catastrophic_failure: true` (`" a a a..."`) — **withhold from HF publication**.
2. **`task-7115` (`download_hf_pinned.py --workers 4`) — COMPLETED (`exit code 0`):** All **`18/18` files (`44.669 GiB`)** of `LiquidAI/LFM2.5-24B-A2B@3dc4cd09c9a2a99e1e819693e79d3aba5e9bb4f2` (`10/10` Safetensors shards + metadata) finished downloading and passed byte-size verification! Ready immediately for quantized ladder compression without re-downloading.

### Exact Preserved Local Directories (DO NOT DELETE UNTIL ARCHIVED ON HF)
- **`D:\QML-CHIMERA\original-models\LFM2.5-24B-A2B\`** (**`44.669 GiB` complete**, `18/18` files) — Pinned flagship source checkpoint (`10/10` shards verified).
- **`D:\QML-CHIMERA\original-models\LFM2.5-8B-A1B\`** (`15.79 GiB`) — Source weights & metadata (`LFM Open License v1.0`).
- **`D:\QML-CHIMERA\compressed-qmf\LFM2.5-8B-A1B\`** — `LFM2.5-8B-A1B-BF16.qmf` (`16,936,552,864 B`), `_ref_logits.qref` (`87,552,912 B`), `int3_hadamard.qmf` (`3,443,965,550 B`), `qmr-225.qmf` (`2,381,578,294 B`), `qmr-175-v2.qmf` (`1,852,256,772 B`).

### Selective CLEANSLATE-II Storage Recovery Table

| Drive / Path | Before Cleanup | After Cleanup | Recovered | Action Taken |
|---|---:|---:|---:|---|
| **`C:` Free / Used** | `159.68 GiB` free (`792.12 GiB` used) | **`176.05 GiB` free** (`775.75 GiB` used) | **`+16.37 GiB`** | Cleared `target\debug` (`15.4 GiB`), `target\release\{incremental,deps,build,.fingerprint}`, helper `target\*.exe/*.pdb` (preserved `target\release\{qml.exe,qml-desktop.exe}` = `0.061 GiB`) |
| **`D:` Free / Used** | `499.71 GiB` free (`454.15 GiB` used) | `493.19 GiB` free (`460.66 GiB` used) | `~0.01 GiB` freed *(offset by completed 24B + QMR-225 artifacts)* | Removed stale `D:\QML-HF-PUBLISH` staging (`0.01 GiB`); preserved complete `24B-A2B` (`44.67 GiB`) & active `8B-A1B` (`qmr-225` + `int3`) |

---

## 6. Environment, Tooling & Exact Continuation Commands

### Required Environment
- Rust stable toolchain (`rustc --edition=2024`, `rustfmt`, `clippy`, `cargo-deny`), PowerShell 5.1+ / `pwsh`, GitHub CLI (`gh`), Python 3.14 (`huggingface_hub`, `hf` CLI keyring login already configured — never commit tokens).
- Note: Running `cargo test --workspace` after CLEANSLATE-II requires recompiling tests (`target\debug` was cleared). Always keep the exact 388-byte Ashlan Haley Rapponotti memorial at EOF of `README.md` and `RELEASE_NOTES.md`, and keep `README.md` remote URLs restricted to the three canonical GitHub URLs enforced by `scripts/repository_policy.rs`.

### Continuation Step 1 — Complete & Publish `LFM2.5-8B-A1B-QMF` (If `task-7323` finished, else resume QMRs only)
```powershell
$repo = "C:\Users\Shame\.gemini\antigravity\scratch\Quantum-Morph-Laboratory"
$src  = "D:\QML-CHIMERA\original-models\LFM2.5-8B-A1B"
$out  = "D:\QML-CHIMERA\compressed-qmf\LFM2.5-8B-A1B"
$bench = "$repo\experiments\chimera-v0.9.0\benchmarks"

# All three artifacts (int3_hadamard.qmf, qmr-225.qmf, qmr-175-v2.qmf) and lfm2.5-8b-a1b-ladder.json are complete!
# Benchmark the two passing candidates on titan-suite-v1 & chimera-suite-v1, then publish int3_hadamard.qmf + qmr-225.qmf:
& "$repo\target\release\qml.exe" benchmark "$out\int3_hadamard.qmf" --config "$src\config.json" --tokenizer "$src\tokenizer.json" --suite titan-suite-v1 --backend auto --json-out "$bench\lfm2.5-8b-a1b-int3.json"
& "$repo\target\release\qml.exe" benchmark "$out\qmr-225.qmf" --config "$src\config.json" --tokenizer "$src\tokenizer.json" --suite titan-suite-v1 --backend auto --json-out "$bench\lfm2.5-8b-a1b-qmr225.json"
& "$repo\target\release\qml.exe" benchmark "$out\qmr-225.qmf" --config "$src\config.json" --tokenizer "$src\tokenizer.json" --suite chimera-suite-v1 --backend auto --json-out "$bench\lfm2.5-8b-a1b-qmr225-chimera.json"
# Publish int3_hadamard.qmf + qmr-225.qmf via scripts/chimera/publish_chimera_hf.py (lfm1.0, excluding collapsed qmr-175-v2.qmf)!
```

### Continuation Step 2 — Finish Download (if needed) & Compress `LiquidAI/LFM2.5-24B-A2B`
```powershell
python scripts\chimera\download_hf_pinned.py `
  --repo "LiquidAI/LFM2.5-24B-A2B" `
  --revision "3dc4cd09c9a2a99e1e819693e79d3aba5e9bb4f2" `
  --dest-dir "D:\QML-CHIMERA\original-models\LFM2.5-24B-A2B" `
  --workers 4

$src24 = "D:\QML-CHIMERA\original-models\LFM2.5-24B-A2B"
$out24 = "D:\QML-CHIMERA\compressed-qmf\LFM2.5-24B-A2B"
& .\target\release\qml.exe resonance-ladder `
  --model "$src24" --config "$src24\config.json" --tokenizer "$src24\tokenizer.json" `
  --streaming-ref --calibrate --profiles "int3,qmr-200-v2,qmr-175-v2" `
  --backend gpu-hybrid --kv-cache int8 --out-dir $out24 --json |
  Out-File -Encoding utf8 "experiments\chimera-v0.9.0\benchmarks\lfm2.5-24b-a2b-ladder.json"
```

### Known Bottlenecks
- `LFM2.5-8B-A1B-BF16` (`15.77 GiB`) swaps experts against the `5.11 GiB` RTX 4070 expert cache (`0.75 tok/s`, `65.8%` hit rate); quantized `<= 3.5 GiB` artifacts (`int3`, `qmr-225`, `qmr-175-v2`) fit entirely inside VRAM cache budget.
- `_cal_profile.qcal` emits `calibration cache not published: cache exceeds budget` on disk for 8B+ models while still applying the in-memory Hessian `ModelCalibrationProfile` during the same invocation.

### Recommended Next Development Assignment
- Execute **`PROJECT CHIMERA Wave II (`v0.9.1`)`**: benchmark & publish `ShamelesAbyss/LFM2.5-8B-A1B-QMF`, complete flagship `LiquidAI/LFM2.5-24B-A2B` (`int3`, `qmr-200-v2`, `qmr-175-v2`) from preserved local shards, validate live-weight parity for `crates/qml-runtime/src/vision.rs` on `LiquidAI/LFM3-VL-2B`, and reclaim local 8B/24B source files post-LFS verification.
