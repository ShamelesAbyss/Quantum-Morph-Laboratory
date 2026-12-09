# HANDOFF.md — Quantum Morph Laboratory

**Current Workspace Version:** `0.9.2` (**CHIMERA: Integrity & Reliability**, first milestone of PROJECT CONVERGENCE)  
**Policy Authority:** [`AGENTS.md`](AGENTS.md) · [`docs/GITHUB_DISTRIBUTION_POLICY.md`](docs/GITHUB_DISTRIBUTION_POLICY.md) · [`docs/RELEASE_PROTOCOL.md`](docs/RELEASE_PROTOCOL.md)  
**Owner validation steps:** [`docs/LOCAL_VALIDATION_GUIDE.md`](docs/LOCAL_VALIDATION_GUIDE.md)

---

## 0. PROJECT CONVERGENCE — `v0.9.2` Integrity & Reliability

Work was executed in a cloud sandbox (2 cores, 7 GB RAM, Linux). No local hardware, drive, or GPU measurement was performed; nothing below is a Legion 7 / RTX 4070 result.

| Item | Status | Evidence |
|---|---|---|
| CRC-32 implementation audit | Completed | Slice-by-8 matches reference vectors; encoding sequential |
| Located, classified integrity errors | Completed | `QmfError::IntegrityFailure`, `IntegrityDiagnostic` (`qml-format`) |
| Verified scratch→stage copy, bounded re-reads | Completed | `copy_payload_verified`, fault-injection tests |
| 2/4/8 GiB offset coverage | Completed (synthetic) | Sparse `VirtualQmf` test; no real >8 GiB file written in cloud |
| Ladder resource controls & scratch on output volume | Completed | `LadderResources` (`qml-cli`) |
| Sharded verified calibration cache | Completed | `save_sharded_verified` / `load_sharded_verified` + 4 tests |
| Archival checksum correction | Completed | `qmr-300.qmf` SHA-256 fixed; `archival_manifests.rs` |
| 24B CRC-32 incident root cause | **Blocked — awaiting local confirmation** | [`docs/incidents/2026-12-24B-CRC32.md`](docs/incidents/2026-12-24B-CRC32.md) |
| HF card gaps (Mistral generation_config, `base_model_relation`, `library_name`, checksum naming, Qwen-Coder int2) | Deferred (reported only; needs operator-confirmed publication) | [`docs/archival/HF_INVENTORY_AUDIT_2026-12.md`](docs/archival/HF_INVENTORY_AUDIT_2026-12.md) |

Release run, source commit and public-asset verification for `v0.9.2` are recorded in §0.1.

### 0.1 Release record
- `v0.9.2 | CHIMERA: Integrity & Reliability` published as a stable, non-draft, latest release from source commit `fe2484b7565f44a35745b1b521c2bed8b54aa6cf`; Rust CI run `48254195182` passed.
- Release run `48255625022`: build (Windows, Linux), dependency-policy, assemble and publish succeeded on attempt 1. `verify-public` failed on attempts 1 and 2 with `API rate limit exceeded` (unauthenticated GitHub REST quota on the shared runner IP), not an integrity failure, and passed on attempt 3.
- Independent check from the cloud sandbox: all 6 assets downloaded anonymously matched `SHA256SUMS.txt`, and the published Linux `qml --version` printed `qml 0.9.2`. The rate-limit-aware verifier (v0.10.0) also passed against the live release.

---

## 1. PROJECT TITAN (`v0.8.0`) Status Summary

PROJECT TITAN (`v0.8.0 — Operation Adaptive Evolution`) completed all engineering, stability, cross-architecture 24B validation, storage conservation cleanup, visual capture, and documentation objectives:

1. **System Recovery & Checkpointed Q-Forge:**
   - Investigated host `DPC_WATCHDOG_VIOLATION` (`0x00000133`) during unconstrained 32-thread `Qwen3-32B` Pass-1 probing; deferred `Qwen3-32B` (12/17 partial shards preserved under `D:\QML-TITAN\original-models\.qml-ckpt-stage-Qwen--Qwen3-32B--safetensors--9216db5781bf`) and transitioned the campaign to `mistralai/Mistral-Small-24B-Instruct-2501`.
   - Shipped `ForgeResourcePolicy` (`--max-threads`, `--min-free-ram-gib`), `ForgeJobTelemetry`, atomic Pass-1 checkpointing (`resonance-pass1.ckpt.json`), Pause/Resume/Cancel controls, and the desktop Compression Job Manager.
   - Multi-hour `14B QMR-190` (`61.5 min`) and `24B QMR-225` / `QMR-275` (`101.7–103.8 min`) runs completed cleanly with `--max-threads 10 --min-free-ram-gib 6`.

2. **Verified 14B (`Qwen2.5-Coder-14B-Instruct`, RTX 4070) Ladder:**
   - `INT3-Hadamard` (`3.252 bpp`, `5.59 GiB`): `11/12 (91.7%)`, `0` loops, `4.22 tok/s`
   - `QMR-200` (`2.000 bpp`, `3.44 GiB`, `ctx=4096`): `10/12 (83.3%)`, `0` loops, `13.85 tok/s`
   - `QMR-190` (`1.900 bpp`, `3.27 GiB`): `9/12 (75.0%)`, `0` loops, `13.30 tok/s` (`mean_rel_frob=0.3653`)
   - `QMR-175-v2` (`1.750 bpp`, `3.01 GiB`): `9/12 (75.0%)`, `1` loop, `14.49 tok/s` (`mean_rel_frob=0.4005`; `+2` tasks over `14B Ternary` `7/12 = 58.3%`)
   - Negative ablations preserved honestly: `QMR-200-v2` Attempts #1 & #2 (`9/12`, `13.56–14.33 tok/s`).

3. **Verified 24B (`Mistral-Small-24B-Instruct-2501`, RTX 4070) Cross-Architecture Validation:**
   - Added native `MistralForCausalLM` admission (`qml-runtime`), `[INST]`/`[SYSTEM_PROMPT]` templating (`qml-tokenizer`, `qml-serve`), indexed shard deduplication (`qml-serve/hub.rs`), `64 GiB` QMF v1 limit / `128 GiB` scratch limit (`qml-format`), and bounded transient blob CRC-32 read retry (`qml-format/src/v1.rs`).
   - `INT3-Hadamard` (`3.251 bpp`, `8.92 GiB`, `Split 28/40`): `10/12 (83.3%)`, `0` loops, `0.39 tok/s`
   - `QMR-275` (`2.750 bpp`, `7.55 GiB`, `Split 34/40`): `9/12 (75.0%)`, `0` loops, `0.73 tok/s` (`1.86x` faster & `1.37 GiB` smaller than `INT3`)
   - `QMR-225` (`2.250 bpp`, `6.17 GiB`, `Full 40/40`): `3/12 (25.0%)`, `1` loop, `6.80 tok/s` (`3x` accuracy & `5x` fewer loops & `+35.1%` speed vs pre-policy `24B int2_hadamard` `1/12`, `5` loops, `5.04 tok/s`).

4. **QMR-First & Storage Conservation Policy:**
   - Enforced `INT3` as the single conventional baseline per source model in [`AGENTS.md`](AGENTS.md); verified duplicate hashes and reclaimed `92.38 GiB` on `D:` while preserving source models, unique QMR artifacts, single `INT3` baselines (`7B`, `14B`, `24B`), paused `Qwen3-32B` shards, benchmark logs, and Hugging Face publication metadata (`D:\QML-HF-PUBLISH`).

---

## 2. Archived Hugging Face Catalog & Preserved Local Evidence

All 12 validated QMF-v1 artifacts (`14B`, `24B`, `7B`) were archived to Hugging Face under the `Quantum Morph Laboratory` Collection and remotely verified (byte size, LFS SHA-256, sidecars, public anonymous access) in [`experiments/cleanslate-archival-manifest.json`](experiments/cleanslate-archival-manifest.json):

- `ShamelesAbyss/Mistral-Small-24B-Instruct-2501-QMF` (commit `dbd6acf209adff2909c5ceda7c08796234f0cf2e`)
- `ShamelesAbyss/Qwen2.5-Coder-14B-Instruct-QMF` (commit `97d1452b06a9c17602e221a21359f2d56d3db9e5`)
- `ShamelesAbyss/Qwen2.5-7B-Instruct-QMF` (commit `e5280e9e3aa8fe75b9a30977b591ff25bcbe3fd0`)

**Preserved Local Assets (`D:\` & `C:\`) after OPERATION CLEANSLATE Cleanup (`+52.97 GiB` freed on `C:`, `+190.68 GiB` freed on `D:`):**
- **Research & Evidence:** `D:\QML-TITAN\{benchmarks, logs, screenshots}`, `D:\QML-COLOSSUS\{experiment-results, reference-evaluation, exp-009}`
- **Publishing & CLI Environments:** `D:\QML-HF-PUBLISH`, `D:\QML-HF-CLI-ENV`
- **Archived Weights/Caches Removed Locally (Recoverable from Hugging Face):** local `.qmf` files, duplicate `D:\HuggingFace` staging, upstream BF16 shards (`Mistral-24B`, `Qwen2.5-14B`, `Qwen2.5-7B`), deferred partial `Qwen3-32B` shards, `cargo clean` `target\`, and HF Hub/Xet caches.

---

## 3. Next Scientific Research Objectives (`v0.9.0+`)

1. **Untied-Embedding Aware QMR Bit Allocation:** Add explicit vocab-table budget weighting (`lm_head` + `embed_tokens` consume `1.34B` parameters on 24B models with `131K` vocab) so `QMR-225`/`QMR-250` on large untied architectures avoids starving mid-stack MLP/attention matrices down to 2-bit.
2. **Async CPU↔GPU Split-Resident Prefetch & Batched Layer Transfer:** Optimize `Split-Resident` CPU operator layers (`28/40` to `34/40` on 8 GiB VRAM) to raise `24B QMR-275` throughput beyond `0.73 tok/s`.
3. **Fresh `Qwen3-32B` QMR Campaign (`D:` / Cloud / Desktop):** Re-fetch `Qwen/Qwen3-32B` on demand (cleanly reclaimed during OPERATION CLEANSLATE) and forge bounded checkpointed proprietary QMR variants once 32B runtime optimization begins.
