# v0.13.0 | LUMINA — engineering checkpoints

Durable checkpoint ledger for OPERATION LUMINA. Each entry records the commit,
scope, tests actually performed, measured results, remaining defects and exact
continuation instructions. Status vocabulary: implemented, source-audited,
unit-tested, integration-tested, CI-verified, tested on hosted runner,
physically hardware-qualified, not run, unavailable, failed, skipped.

## C0 — Baseline reconnaissance (2026-12-15)

- Baseline commit: `54b66f4` on `main` (`research: emergency PRISMATIC Model 1
  closure & HF archive`), directly after stable `v0.12.4 | TITANFORGE`
  (`c11ff33`, published 2026-12-15T05:09:55Z, seven assets,
  `signature_mode: not-configured`).
- Development branch: `lumina` (created from the baseline at the owner's
  explicit LUMINA instruction, which supersedes the general `main`-only rule in
  `AGENTS.md` for this campaign only). `main`, tags and published releases are
  not modified.
- Other remote branch: `keystone-qualification` (historical, untouched).
- Workspace: 15 crates; `qml-desktop` (eframe/egui 0.31 + wgpu 24) contains the
  current Q-Synapse implementation (`src/qsynapse.rs` and `src/qsynapse/`).
- Gemma 4 E2B-it PRISMATIC Model 1: **published under emergency closure** at
  Hugging Face `ShamelesAbyss/Gemma-4-E2B-it-QMF` (`e417e9f`) with all three QMF
  representations (`int3-general`, `qmr-300-general`, `qmr-275-latex`). Only
  the five extended `qmr-300-general` reasoning cases (R05, R06, R10, R11, R12)
  and final CI qualification remain outstanding. PRISMATIC is not restarted or
  modified by LUMINA.
- Hugging Face library registration (`quantum-morph-laboratory`) merged
  upstream: huggingface/huggingface.js PR #3064, merged 2026-12-15T10:12:06Z.
  LUMINA preserves this integration unchanged.
- Historical updater investigation: no updater implementation exists in any
  commit of any branch (searched for `self_update`, `check_for_update`,
  `Updater`, GitHub Releases API usage). The only matches are governance text
  prohibiting self-updaters that bypass native Releases distribution
  (`7982aa0`, `docs/GITHUB_DISTRIBUTION_POLICY.md`) and the PowerShell public
  release verifier. The reported earlier failed updater therefore cannot be
  located in this repository; no history is inferred.
- Frozen research executables (`D:\QML-GENESIS\tools\v0.12.x`) are on the
  owner's machine and are not accessible or affected from this environment.

## C1 — Division structure (2026-12-15)

Independent specialist agents, each in its own sandbox and branch off `lumina`;
root (AEGIS) integrates into `lumina` and owns HANDOFF/CHANGELOG/README/ROADMAP/
RELEASE_NOTES/version metadata.

| Division | Branch | Scope (directive sections) |
|---|---|---|
| Q-UPDATE | `lumina-qupdate` | X, XVIII (updater), packaging/governance amendment, Windows/Linux E2E |
| LUMINA + QUICKSILVER (desktop) | `lumina-qsynapse` | IV–IX, XVII, XX.A |
| AXIOM + QUASAR | `lumina-axiom` | XI, XII.A/B/D, XV, XX.C |
| SPECTER + PRISM + SENTINEL | `lumina-specter` | XII.C, XIII, XIV, XVI, XVIII, XX.B/E |
| AEGIS (root) | `lumina` | integration, CI, release candidate, handoff, XXVII report |

CI (`Rust CI`) now runs on pushes to `lumina` and `lumina-**`.

## C2 — Local workstation takeover, governance amendment & incident audit (2026-12-19)

- **Takeover:** Checked out local branch `lumina` from `origin/lumina` (`0091d7fbf835ef70739b2f999cb8bcb7a49d1f30`); verified `main` at `54b66f4`, `keystone-qualification` untouched, `rustc 1.100.1`, `cargo 1.100.1`, `gh 2.106.1`, `C:\` `121.27 GiB` free, `D:\` `499.61 GiB` free.
- **Frozen baseline verified:** `D:\QML-GENESIS\tools\v0.12.4\portable\qml.exe` SHA-256 `6a8f3d0e16fb504b47560c6701ef131e63e17d956b28e06227bb39647a4c8c90` (exact match to archived provenance).
- **Governance amended (`implemented`):** Updated `docs/GITHUB_DISTRIBUTION_POLICY.md`, `docs/RELEASE_PROTOCOL.md`, and `AGENTS.md` to record the narrowly scoped owner-authorized native `Q-UPDATE` updater (official GitHub Releases HTTPS origins only; zero bypass URLs in docs; memorial rules untouched).
- **Non-destructive incident audit (`source-audited`):** Recorded exact Windows Event Log facts in `docs/lumina/INCIDENT_AUDIT.md` — `qml.exe` (`v0.12.4`) `0xc0000005` clustered at offsets `0x90784e`/`0x90785c`, **7 separate `MsMpEng.exe` `0xc0000005` crashes + `setup.tmp` `0xc0000005`** across `12/13–12/18`, plus `BugCheck 0x3b` (`12/15`, `121526-20750-01.dmp`) and earlier `12/05` minidump (`120526-24421-01.dmp`). Root cause honestly reported as unresolved pending independent host/dump analysis.
- **Next:** Milestone 2 (`C3`) — implement `crates/qml-update`, `qml-updater` helper, packaging/release-contract wiring, and real isolated Windows E2E replacement + rollback qualification.

## C3 — `Q-UPDATE` engine, `qml-updater` helper & real Windows E2E (2026-12-19)

- **Implemented (`crates/qml-update`, `#![forbid(unsafe_code)]`, ZERO new third-party crates):**
  - `src/release_feed.rs`: Official GitHub Releases API client, strict `semver` checks, draft/prerelease exclusion, OS/arch asset matching, HTTPS + strict host allowlist (`github.com`, `api.github.com`, `objects.githubusercontent.com`, `release-assets.githubusercontent.com`), custom redirect guard, offline/rate-limit handling.
  - `src/security.rs`: `SHA256SUMS.txt` & `RELEASE_MANIFEST.json` verification, `SignaturePolicy` (`WarnUnsigned` explicit disclosure vs `RequireSigned` fail-closed), hardened pure-Rust ZIP (central-directory/Store/Deflate/CRC-32) and TAR.GZ extractors rejecting traversal, symlinks, hardlinks, duplicates, encrypted entries, and expansion bombs.
  - `src/transaction.rs` & `src/bin/qml_updater.rs`: Durable JSON journal (`pending -> backing_up -> replacing -> verifying_startup -> committed | rolling_back -> rolled_back`), `qml-managed-files.json` boundary excluding user data, `UpdateLock`, `check_no_active_workloads`, `check_install_writable`, TOCTOU SHA-256 re-verification before replace, startup health marker handshake, automatic rollback + anti-loop cap.
- **Packaging wired:** `scripts/package-release.ps1` now bundles `qml-updater` and emits `qml-managed-files.json`; `.github/workflows/release.yml` enforces Linux `GLIBC <= 2.39` on `qml-updater`.
- **Verified (`unit-tested`, `integration-tested`, `physically hardware-qualified` on Windows 11):** `cargo test -p qml-update` (5/5 including real Windows `qml-updater.exe` process handoff, space-containing install path, `models/user.qmf` preservation, forced crash rollback, and successful upgrade to `dummy 0.13.0`), `cargo clippy -p qml-update --all-targets -- -D warnings` (0 warnings), `cargo deny check` (`advisories ok, bans ok, licenses ok, sources ok`). Docs: `docs/QUPDATE_ARCHITECTURE.md`, `docs/lumina/QUPDATE_E2E_QUALIFICATION.md`.
- **Next:** Milestone 3 (`C4`) — `Q-Synapse` Conversational Renaissance & integrated `Q-Update` desktop UI.

## C4 — `Q-Synapse` Conversational Renaissance & integrated `Q-Update` desktop UI (2026-12-19)

- **Implemented (`crates/qml-desktop`):**
  - Reconstructed `draw_chat()` in `src/qsynapse.rs` using `src/qsynapse/palette.rs` (`#0D0B14`, `#14111E`, `#171320`, `#191422`, `#302440`, `#514065`): collapsible left sidebar (`+ New Chat`, search, history with violet active border, rename, duplicate, branch, inline delete confirmation, JSON export, collapsible generation settings), clean conversation header with real model/architecture/backend/VRAM badge, spacious centered conversation column (`max_width = 860px`, right-aligned editable user bubbles with Branch/Resend/Copy, open unboxed assistant responses with Markdown/LaTeX/code/Copy/Regenerate/Branch), smooth `stick_to_bottom` auto-scroll + `Return to latest`, polished multiline composer (`Enter` send / `Shift+Enter` newline / `Ctrl+Enter` send / `Esc` stop, real UTF-8 text attachments only), and collapsible Runtime Intelligence Inspector (real telemetry only, explicit Gemma 4 CPU-resident PLE vs GPU decoder distinction, sparse MoE hit rate).
  - Added `src/qsynapse/reasoning.rs` (streaming open `<|channel>thought`, `<think>`, and `<|thought>` detection without fabricating reasoning) and backward-compatible `parent_id: Option<u64>` branching on `Conversation`.
  - Added `src/qupdate_ui.rs` wired into `src/main.rs`: `emit_startup_health_marker_if_requested`, non-blocking startup/manual GitHub Releases check, consent-based auto-download toggle, progress/speed/cancel, unsigned disclosure, prominent `Update ready | Install and Restart` action with active-workload refusal (`is_generating`/`is_busy`/`campaigns.is_running`/`is_serving`), and rollback diagnostic surfacing.
- **Verified (`unit-tested`):** `cargo test -p qml-desktop` (39/39 passed, 1 ignored local QMR-200 lifecycle test; includes WGPU PRISM shader validation), `cargo clippy -p qml-desktop --all-targets -- -D warnings` (0 warnings), `repository-policy-check` passed.
- **Next:** Milestone 4 (`C5`) — `QUASAR` shared single-pass chunked MAP-B screening + `AXIOM`/`SPECTER`/`PRISM`/`SENTINEL` audits & measurements.

## C5 — `QUASAR` single-pass MAP-B & `AXIOM`/`PRISM`/`SPECTER`/`SENTINEL` audits (2026-12-19)

- **Optimized (`crates/qml-quant/src/resonance.rs`):** Refactored `profile_tensor_for_resonance_chunked` into a single shared bounded-memory row-chunk scan aligned to `lcm(align_q4, align_q8)` evaluating all 9 linear quantizers (`tern128..q8`) in parallel via Rayon and immediately dropping each quantized chunk matrix. Verified exact `total_bytes`, `< 1e-12` matvec error parity vs `profile_tensor_for_resonance_calibrated`, and `read_chunk` call count strictly `1×` per chunk (`10× -> 1×`).
- **Audited:** Recorded `AXIOM`, `QUASAR`, `PRISM` (`ROPE_AND_KV_APPEND_INT8_WGSL` `head_dim=512` single-scalar absmax root cause), `SPECTER` (cross-architecture matrix), and `SENTINEL` findings in `docs/lumina/MATHEMATICAL_AND_ARCHITECTURE_AUDIT.md`.
- **Verified:** `cargo test -p qml-quant` (37/37 passed, 2 ignored research benches), `cargo clippy --workspace --all-targets -- -D warnings` (0 warnings), `cargo fmt --all -- --check`, `repository-policy-check`.
- **Next:** Milestone 5 (`C6`) — physical RTX 4070 qualification & screenshots, version bump to `0.13.0 | LUMINA`, full workspace gates, CI, merge, tag & stable release publication.

## C6 — `v0.13.0 | LUMINA` physical qualification, screenshots & release preparation (2026-12-19)

- **Version & docs:** Bumped workspace to `0.13.0 | LUMINA` (`Cargo.toml`, `crates/qml-behavior/Cargo.toml`, `crates/qml-core/src/release.rs`, `assets/badges/version.svg`, `RELEASE_NOTES.md`, `README.md`, `CHANGELOG.md`, `ROADMAP.md`, `HANDOFF.md`, `docs/releases/v0.13.0.md`, `docs/QSYNAPSE_GUIDE.md`).
- **Physical RTX 4070 qualification (`physically hardware-qualified`):** Exact bit-for-bit greedy token ID & text parity vs frozen `v0.12.4` (`qml.exe` `6a8f3d0e...`) across `SmolLM2-135M (qmr-300)` (`82.39` vs `82.92` decode tok/s), `DeepSeek-R1-Distill-Qwen-1.5B (qmr-300)` (`31.73` vs `31.80` decode tok/s), and `Gemma-4-E2B-it (int3_hadamard, --text-only)` (raw `[106]` + `--chat` `63/63` tokens, `21.00` vs `20.97` decode tok/s).
- **MAP-B controlled release benchmark:** `bench_single_pass_mapb_chunked_screening` on `[4096, 8960]` (`row_chunk=1024`): `4` decode calls (`1×`/chunk), `3304.75 ms` total single-pass, `2090.09 ms` redundant BF16→FP64 decode overhead eliminated (before disk I/O).
- **Screenshots & UI polish:** Captured and visually inspected `assets/screenshots/lumina/{qsynapse_2560x1440,command_center_1920x1080,qsynapse_1920x1080,qsynapse_1280x720}.png`. Fixed top-bar badge (`release_heading()` -> `v0.13.0 | LUMINA`), responsive `1280×720` pill overflow, nav footer height guard, user bubble vertical layout, and single-line truncated sidebar labels. See [`PHYSICAL_QUALIFICATION_REPORT.md`](PHYSICAL_QUALIFICATION_REPORT.md).
- **Next:** Run final `cargo fmt` / `clippy` / `test --workspace --locked -- --test-threads=1` / `repository_policy`, commit `C6`, push `lumina` -> green `Rust CI`, merge to `main` -> green `Rust CI`, tag & publish stable `v0.13.0 | LUMINA`.
