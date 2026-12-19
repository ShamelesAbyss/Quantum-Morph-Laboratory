# Q-UPDATE Architecture & Security Boundary

**Introduced:** `v0.13.0 | LUMINA`  
**Crate:** `crates/qml-update` (`#![forbid(unsafe_code)]`)  
**Helper Binary:** `qml-updater` (`qml-updater.exe` on Windows, `qml-updater` on Linux)

---

## 1. Authorized Distribution Boundary

Per the owner-authorized exception in [`docs/GITHUB_DISTRIBUTION_POLICY.md`](GITHUB_DISTRIBUTION_POLICY.md), Q-UPDATE consumes **exclusively** official public GitHub Releases of `ShamelesAbyss/Quantum-Morph-Laboratory`:

- API endpoint: `https://api.github.com/repos/ShamelesAbyss/Quantum-Morph-Laboratory/releases/latest`
- Strict host allowlist enforced on initial requests and every redirect hop (`<= 5` redirects):
  - `github.com`
  - `api.github.com`
  - `objects.githubusercontent.com`
  - `release-assets.githubusercontent.com`
- HTTPS-only (`rustls-tls-native-roots`); embedded credentials and URL fragments are rejected.
- Drafts, prereleases, non-semver tags, equal/older versions, and unsupported OS/architecture targets are excluded automatically.

No private credentials, embedded signing keys, mirrors, proxies, or bypass download URLs are used.

## 2. Integrity, Signature Policy & Archive Hardening

1. **Checksum & Manifest Verification:** Downloads `SHA256SUMS.txt` and `RELEASE_MANIFEST.json` alongside the platform package (`Quantum-Morph-Laboratory-<tag>-Windows-x64-Portable.zip` or `Quantum-Morph-Laboratory-<tag>-Linux-x64.tar.gz`). Streams SHA-256 while downloading and refuses any size mismatch, duplicate conflicting checksum line, tag mismatch, or digest mismatch.
2. **No Silent Signature Downgrade:** `SignaturePolicy::WarnUnsigned` allows unsigned official releases (`signature_mode: "not-configured"`) while displaying an explicit disclosure that SHA-256 verifies integrity rather than independent publisher identity. `SignaturePolicy::RequireSigned` fails closed whenever a verified signature is absent.
3. **Hardened Pure-Rust Extractors (`extract_zip_safe`, `extract_tar_gz_safe`):**
   - Rejects path traversal (`..`), absolute/drive-prefixed paths, null bytes, and reserved Windows device names (`CON`, `PRN`, `AUX`, `NUL`, `COM1..9`, `LPT1..9`).
   - Rejects Unix symlinks, hardlinks, encrypted ZIP entries, unsupported compression methods (only Store/Deflate allowed), ZIP64 mismatch, duplicate normalized paths (case-insensitive), CRC-32 mismatches, and expansion exceeding per-file (`256 MiB`) or total (`1 GiB`) bounds.
   - Reuses existing locked dependencies (`flate2`, `crc32fast`, `qml-core`); zero new third-party crates added.

## 3. Managed-File Separation & Transactional Replacement

`scripts/package-release.ps1` generates `qml-managed-files.json` covering every packaged application file (`qml-desktop`, `qml`, `qml-updater`, `docs/`, `assets/`, `compliance/`, `LICENSE`). User-owned data (`models/`, conversations, preferences, research artifacts, caches) is never listed and never modified or removed.

### Transaction State Machine (`transaction.json`)

```text
pending -> backing_up -> replacing -> verifying_startup -> committed
             |              |                 |
             +--------------+-----------------+---> rolling_back -> rolled_back (or failed)
```

1. **Pre-handoff guards:** `UpdateLock` atomic `create_new` lockfile, `check_no_active_workloads` (blocks handoff during inference, compression, benchmarks, or active QML Serve), `check_install_writable` (honestly detects read-only/system-managed install directories), and full staged SHA-256 verification.
2. **Trusted helper (`qml-updater`):** Accepts **only** `--transaction <journal.json>` (never arbitrary commands or shell arguments). Waits boundedly for `parent_pid` exit so OS binary locks release.
3. **TOCTOU Protection:** Re-hashes every staged file against `managed_files` immediately before copying into `install_dir`.
4. **Atomic Replacement & Health Verification:** Backs up pre-existing managed files to `backup_dir`, copies each file to `.qml-new`, renames into place, and launches `install_dir/<primary_exe_rel>` with `QML_UPDATE_HEALTH_FILE` and `QML_UPDATE_TX_ID`. The new process writes `{ transaction_id, version, pid, ok: true }` on startup.
5. **Automatic Rollback & Loop Guard:** If launching fails, exits prematurely, times out, or emits a mismatched health marker, `qml-updater` restores every backed-up file and deletes newly added managed files (`attempts <= max_attempts = 2` prevents endless restart loops).

## 4. Platform Support & Bootstrap Note

- **Windows x64 Portable (`qml-desktop.exe` + `qml-updater.exe`):** Full transactional executable replacement and automatic rollback via detached helper.
- **Linux x64 (`tar.gz`):** Full release detection, verification, hardened `.tar.gz` extraction, and `qml-updater` transaction support (requires writable install directory; externally managed read-only directories fall back honestly).
- **Bootstrap:** Releases prior to `v0.13.0` (`<= v0.12.4`) do not contain `qml-updater` and require a one-time manual upgrade to `v0.13.0` before in-app self-updates become active.
