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
