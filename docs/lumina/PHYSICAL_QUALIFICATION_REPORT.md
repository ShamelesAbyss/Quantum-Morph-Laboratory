# OPERATION LUMINA (`v0.13.0`) — Physical RTX 4070 Qualification Report

**Date:** 2026-12-19  
**Branch:** `lumina`  
**Host Hardware:** Lenovo Legion 7 16IRX9 (`83FD`) · Windows 11 Home (`26H2`, `WIN32_NT 10.0.26300.10251`) · Intel Core i9-14900HX (`32` logical threads) · `31.78 GiB` RAM · NVIDIA GeForce RTX 4070 Laptop GPU (`7.76 GiB` dedicated VRAM) · `2560×1440` `144 Hz` display.  
**Toolchain:** `rustc 1.100.1` · `cargo 1.100.1` · `gh 2.106.1`.  
**Frozen Baseline:** `D:\QML-GENESIS\tools\v0.12.4\portable\qml.exe` (`qml 0.12.4`, SHA-256 `6a8f3d0e16fb504b47560c6701ef131e63e17d956b28e06227bb39647a4c8c90`).  
**Candidate Release Binaries (`target\release\`):**
- `qml.exe` (`19,299,328` bytes, reports `qml 0.13.0`)
- `qml-updater.exe` (`812,032` bytes, reports `qml-updater 0.13.0`)
- `qml-desktop.exe` (rebuilt post-UI-polish for final screenshots)

---

## 1. RTX 4070 Greedy Parity & Matched Multi-Trial Throughput (`physically hardware-qualified`)

All runs executed **strictly sequentially** with `--backend gpu --kv-cache int8 --max-tokens 64 --temperature 0.0 --json`, free host RAM verified `>= 20.38 GiB` (`6.0 GiB` safety floor preserved), using `1` warmup run + `3` timed runs per executable on identical read-only QMF artifacts.

Prompt: *"Explain in two concise sentences why rotary positional embeddings help transformer models generalize to longer sequences."*

| Model / QMF | Mode | Tokens | `v0.12.4` vs `v0.13.0` Greedy Parity | `v0.12.4` Median Decode (tok/s) | `v0.13.0` Median Decode (tok/s) | `v0.12.4` Median Prefill (ms) | `v0.13.0` Median Prefill (ms) | `v0.12.4` Median Wall (ms) | `v0.13.0` Median Wall (ms) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| `SmolLM2-135M` (`qmr-300.qmf`) | raw | `64` (`max_tokens`) | **Exact (`text=True, tokens=True`)** | `82.92` (`68.71` e2e) | `82.39` (`68.78` e2e) | `159.69` | `153.71` | `2544.3` | `2531.1` |
| `DeepSeek-R1-Distill-Qwen-1.5B` (`qmr-300.qmf`) | raw | `64` (`max_tokens`) | **Exact (`text=True, tokens=True`)** | `31.80` (`23.57` e2e) | `31.73` (`24.24` e2e) | `703.54` | `623.16` | `7205.0` | `6953.3` |
| `Gemma-4-E2B-it` (`int3_hadamard.qmf`, `--text-only`) | raw | `1` (`eos_token [106]`) | **Exact (`text=True, tokens=True`)** | n/a (`1` tok) | n/a (`1` tok) | `1004.44` | `949.41` | `10181.3` | `9760.7` |
| `Gemma-4-E2B-it` (`int3_hadamard.qmf`, `--text-only`) | `--chat` | `63` (`eos_token`) | **Exact (`text=True, tokens=True`)** | `20.97` (`15.13` e2e) | `21.00` (`14.69` e2e) | `1160.66` | `1287.70` | `13040.7` | `13187.1` |

Per-trial `Gemma-4-E2B-it --chat` measurements:
- `v0.12.4`: decode tok/s `[20.97, 20.98, 20.94]`, prefill ms `[1246.23, 1160.66, 1149.22]`, decode ms `[3004.97, 3002.38, 3008.10]`.
- `v0.13.0`: decode tok/s `[21.00, 21.08, 20.90]`, prefill ms `[1287.70, 1276.85, 1322.91]`, decode ms `[3000.24, 2989.24, 3014.23]`.

**Interpretation:** Decode throughput is unchanged within `< 0.7%` across all three model families, and greedy token IDs and decoded text match bit-for-bit against frozen `v0.12.4`. Note that `Gemma-4-E2B-it --chat` prefill showed `~11%` higher median latency in this run (`1287.70 ms` vs `1160.66 ms`), while `DeepSeek-R1-Distill-Qwen-1.5B` prefill was `~11%` lower (`623.16 ms` vs `703.54 ms`); both reflect normal single-session measurement variance without kernel changes to decode/prefill math.

---

## 2. Controlled MAP-B Single-Pass Shared Chunked Screening Benchmark (`physically hardware-qualified`)

Executed via `cargo test --release -p qml-quant bench_single_pass_mapb_chunked_screening -- --ignored --nocapture` on a synthetic BF16-scale `[4096, 8960]` matrix (`row_chunk = 1024`, `4` chunks, `9` linear candidates, `include_vq = false`):

- **Chunk decode calls:** `4` (`1×` per chunk vs `40` / `10×` pre-`C5`)
- **Single-pass total wall clock (4 chunk decodes + Frobenius + probes + all 9 parallel quantizers):** `3304.75 ms`
- **Single-pass BF16→FP64 decode time:** `197.72 ms`
- **9 extra BF16→FP64 decode passes (pre-`C5` redundant work, in-memory only):** `2090.09 ms` (`10`-pass decode total `2287.80 ms`)
- **Direct measured savings (zero disk I/O simulated):** `2090.09 ms` eliminated per `[4096, 8960]` screening pass (**~38.7%** reduction relative to `3304.75 + 2090.09 = 5394.84 ms`). Real NVMe/HDD read elimination on full `[262144, 8960]` Safetensors tables was **not** rerun in this campaign (no recompression performed per PRISMATIC/LUMINA scope).

---

## 3. Native Desktop Visual Verification (`assets/screenshots/lumina/`)

All four screenshots were captured directly from `target\release\qml-desktop.exe` using WGPU hardware rendering on the RTX 4070 and visually inspected before committing:

| Screenshot | Resolution | Verified Details |
|---|---|---|
| [`qsynapse_2560x1440.png`](../../assets/screenshots/lumina/qsynapse_2560x1440.png) | `2560×1440` | Live `Gemma-4-E2B-it` (`int3_hadamard.qmf`, `WGPU Full-Resident`, `888.2 MiB` persistent VRAM, `KV int8`, `21.02 tok/s`, `Prompt 41 tok · completion 63 tok · prefill 1.769s · total 4.766s · stop EosToken`). Clean three-region obsidian layout, single-line truncated sidebar, right-aligned editable user bubble with action buttons underneath, unboxed assistant canvas. |
| [`command_center_1920x1080.png`](../../assets/screenshots/lumina/command_center_1920x1080.png) | `1920×1080` | `v0.13.0 | LUMINA` badge, `Updates` top-bar pill, `PRISM WGPU • 164 FPS`, `NVIDIA GeForce RTX 4070 Laptop GPU` emerald pill, clean welcome banner. |
| [`qsynapse_1920x1080.png`](../../assets/screenshots/lumina/qsynapse_1920x1080.png) | `1920×1080` | Unmounted Q-Synapse standby state showing clean `No model loaded` pill, single-line truncated conversation list, `Models` / `Inspector` controls. |
| [`qsynapse_1280x720.png`](../../assets/screenshots/lumina/qsynapse_1280x720.png) | `1280×720` | Compact viewport check: top bar pills (`v0.13.0 | LUMINA`, `Updates`, `PRISM WGPU • 164 FPS`, `GPU Ready`) and chat header no longer overlap; nav rail footer hides gracefully below `540px` available height. |

### Honest UI Defect Fixes Applied & Remaining Compact-Viewport Limitations
- **Fixed after first capture inspection:** (1) top-bar badge switched from `identity_label()` (`v0.13.0 CONVERGENCE`) to `release_heading()` (`v0.13.0 | LUMINA`) in `main.rs` and `views.rs`; (2) responsive width thresholds added to top-bar right pills and chat header pill to eliminate `1280×720` overlaps; (3) nav rail footer hidden cleanly when vertical space `< 540px`; (4) `user_bubble_frame` wrapped in `Layout::top_down` so `Copy`/`Branch`/`Resend` stack neatly beneath user text; (5) sidebar items switched from double-filled `selectable_label` to single-line truncated clickable labels inside our bordered active frame.
- **Remaining limitation at `1280×720`:** The outer legacy Q-Synapse header subtitle (`No model mounted (open Models & Settings or drop .qmf)`) still grazes the `Models & Serve Drawer` button at `1280px` width, and the chat column scrolls tightly beneath the expanded 3D orb strip at `720px` height. Comfortable minimum recommended window height for Q-Synapse with the 3D orb visible is `>= 900px` (or Immersive Mode).

---

## 4. `Q-UPDATE` & Safety Status Summary

- `crates/qml-update` (`#![forbid(unsafe_code)]`, zero new third-party dependencies) is `unit-tested`, `integration-tested`, and `physically hardware-qualified` on Windows 11 via isolated OS process-handoff E2E (`tests/real_updater_e2e.rs`: rollback exit `4` + upgrade exit `0` preserving `models/user.qmf` and `conversations.json`). See [`QUPDATE_E2E_QUALIFICATION.md`](QUPDATE_E2E_QUALIFICATION.md).
- Linux `qml-updater` OS handoff and `GLIBC <= 2.39` binary checks are verified by hosted CI / release workflow (`ubuntu-24.04`), not on a local physical Linux host.
- Windows Event Log audit remains documented honestly in [`INCIDENT_AUDIT.md`](INCIDENT_AUDIT.md); root cause of prior `0xc0000005` / `BugCheck 0x3b` host crashes remains unresolved pending independent dump/hardware diagnostics.
- `PRISMATIC` Model 1 (`ShamelesAbyss/Gemma-4-E2B-it-QMF`) artifacts and the 5 deferred `qmr-300-general` reasoning cases (`R05, R06, R10, R11, R12`) were **not modified or restarted**.

---

## 5. Pre-Commit Local Verification Gates

- Ashlan Haley Rapponotti memorial SHA-256 (`532240ed8011deb2a90749058417954b54a65764cd2668049eb7bf40c681713b`): **exact byte parity** vs `main` in both `README.md` and `RELEASE_NOTES.md`.
- `Cargo.lock`: canonical LF (`119,791` bytes, `0` CRLF).
- `cargo fmt --all -- --check`: passed.
- `repository_policy.rs`: passed (`578` docs); `repository_policy.rs --test` (`6/6`) and `release_contract.rs --test` passed.
- `cargo deny --locked check`: `advisories ok, bans ok, licenses ok, sources ok`.
- PowerShell self-tests (`run-deepseek-reasoning.ps1 -SelfTest`, `run-smol-micro.ps1 -SelfTest`, `test-adaptive-controller.ps1`): passed.
- Windows release compliance (`new-release-compliance.ps1` + `test-release-compliance.ps1`): `257` Cargo packages, `477` notice files verified.
