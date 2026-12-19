# Q-UPDATE Real Windows Process-Handoff E2E Qualification

**Date:** 2026-12-19  
**Host:** Lenovo Legion 7 16IRX9 · Windows 11 Home `26H2` (`26300.10251`) · `rustc 1.100.1`  
**Crate:** `crates/qml-update` (`#![forbid(unsafe_code)]`, zero new third-party dependencies)  
**Test Suite:** `cargo test -p qml-update`

## Executed Verification Matrix

| Check | Status | Evidence |
|---|---|---|
| Semver parsing, equal/older rejection, draft/prerelease exclusion, OS/arch asset selection | **Passed (`unit-tested`)** | `tests/qupdate_suite.rs::semver_and_prerelease_rules` |
| Strict HTTPS origin allowlist, `SHA256SUMS.txt` validation, `RequireSigned` non-downgrade | **Passed (`unit-tested`)** | `tests/qupdate_suite.rs::origin_allowlist_and_signature_policy_never_downgrade` |
| Hardened pure-Rust ZIP & TAR.GZ extraction (traversal, symlinks, duplicate names, expansion cap) | **Passed (`unit-tested`)** | `tests/qupdate_suite.rs::archive_extractors_reject_traversal_symlinks_duplicates_and_bombs` |
| Active workload refusal, concurrent `UpdateLock`, TOCTOU re-hash, rollback & user-data safety | **Passed (`integration-tested`)** | `tests/qupdate_suite.rs::workload_lock_toctou_and_rollback_preserve_user_data` |
| **Real Windows `qml-updater.exe` OS process handoff** (path with spaces, `models/user.qmf` & `conversations.json` preserved, forced crash startup rollback -> `exit 4` `RolledBack`, valid upgrade -> `exit 0` `Committed` + `--version` verified `dummy 0.13.0`) | **Passed (`physically hardware-qualified` on Windows 11)** | `tests/real_updater_e2e.rs::real_process_handoff_replace_restart_and_rollback` |
| Strict Clippy (`-D warnings`) | **Passed** | `cargo clippy -p qml-update --all-targets -- -D warnings` (0 warnings) |
| Supply chain (`cargo deny check`) | **Passed** | `advisories ok, bans ok, licenses ok, sources ok` |
| Linux `qml-updater` execution & `GLIBC <= 2.39` ABI check | **Pending hosted Linux CI** | Verified during `Rust CI` / `release.yml` on `ubuntu-24.04` |

## Honest Scope Disclosures

- Releases `<= v0.12.4` lack `qml-updater` and require a one-time manual upgrade to `v0.13.0` before in-app self-update is available.
- Current releases have `signature_mode: "not-configured"`; `SignaturePolicy::WarnUnsigned` displays an explicit disclosure that SHA-256 verifies integrity rather than independent publisher authentication, and `SignaturePolicy::RequireSigned` fails closed.
