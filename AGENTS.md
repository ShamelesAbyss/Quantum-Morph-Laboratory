## Permanent GENESIS adaptive specialization governance

The agent-agnostic authoritative policy is
`experiments/genesis/policies/adaptive-specialization-v1.json`.
Every agent and controller must use that same repository policy; do not maintain
local or duplicated threshold definitions. Follow
`docs/research/GENESIS_ADAPTIVE_SPECIALIZATION.md` and the shared controller stage
`experiments/genesis/controller/record-specialization-stage.ps1`.
Qualification is independent ANY-suite/ANY-initial-representation, never a
simultaneous all-suite quality gate. Record every qualifier and policy/evidence
digest. Consume the generated next-stage plan: skip specialization when none
qualify; otherwise reuse one QMR-275 LaTeX artifact for identical inputs, run all
established suites and analyze each qualifying benchmark separately. Keep
calibration disjoint from frozen questions/answers/near-duplicates; additional
out-of-scope controls require separate authorization. Preserve negative findings
and distinguish exploratory transfer observations from independent confirmation.
This policy begins with the next separately authorized SmolLM2-1.7B campaign and
later authorized campaigns. It does not expand active Smol360's three-profile
scope, authorize another model/release or retrospectively change past evidence.
Changes require explicit owner authorization and a versioned policy migration.
# Agent instructions

Before changing project direction, read this file, [`MASTER_DEVELOPMENT_DIRECTIVE.md`](MASTER_DEVELOPMENT_DIRECTIVE.md), [`HANDOFF.md`](HANDOFF.md), [`ROADMAP.md`](ROADMAP.md), [`ARCHITECTURE.md`](ARCHITECTURE.md), and relevant research/decision notes. These documents preserve the user's requirements; do not restart or duplicate completed work.

## Project philosophy

Permanent operational coordination: follow [docs/AGENT_OPERATIONS.md](docs/AGENT_OPERATIONS.md)
and the current campaign ledger before acquiring models or starting heavy jobs.

QML is a local-first computational research laboratory, not a chatbot or a thin wrapper around an inference engine. “Quantum-inspired” refers to classical mathematics only and must never imply physical quantum computation or quantum advantage. Treat RMQ, MAP, QMF, and other QML methods as proposals until mathematical definitions, comparison baselines, and reproducible evidence exist. Report failed experiments and limitations as carefully as successes.

## Technical constraints

- Rust is the primary implementation language. Do not add Python application code, scripts, or mandatory Python development/runtime dependencies. Introduce C++/CUDA/WGSL only with a justified, independently validated need.
- Keep the application local-first: no required account, cloud service, telemetry, API subscription, or remote transmission of weights/private experiment data.
- Preserve imported model files by default. Never commit weights, credentials, tokens, private datasets, or personal information.
- Keep `unsafe` forbidden at workspace level unless the owner explicitly revises that policy. Validate sizes, offsets, integer arithmetic, and resource budgets before allocations or accesses.
- Introduce crates only for cohesive responsibilities. Do not add placeholder crates or pretend unfinished commands work.
- Evaluate every dependency for purpose, license, security status, maintenance, and transitive Python independence. Keep `Cargo.lock` checked in. Test-only oracles must remain dev dependencies.
- The repository is licensed under the **MIT License** (`LICENSE`, approved by the repository owner); respect all third-party dependency licenses verified via `cargo-deny`.
- **Permanent Memorial Dedication:** The memorial dedication to **Ashlan Haley Rapponotti** at the end of `README.md` must remain intact throughout all future documentation updates, repository reorganizations, and releases. Never remove, alter, or relocate it.
- **Permanent Public Release Distribution Policy (MANDATORY):**
  - All future user-facing application releases **must** be published as full, visible public GitHub Releases (`draft: false`, `prerelease: false`, `make_latest: true`) with compiled downloadable assets, comprehensive `RELEASE_NOTES.md`, and only an ordinary informational link to the native GitHub Releases page in `README.md`.
  - Use clean semantic version numbers (`v0.3.0`, `v0.3.1`, `v0.4.0`, `v0.5.0`, etc.). Do **not** automatically classify development milestones as prereleases. Only use `alpha`, `beta`, or `prerelease: true` when explicitly authorized by the repository owner.
  - Experimental maturity must always be accurately and honestly documented inside `RELEASE_NOTES.md` and `README.md`; never confuse public binary distribution with a claim of production maturity.
  - Every public application release **must** include all four compiled/verified assets:
    - `Quantum-Morph-Laboratory-<version>-Windows-x64.exe` (standalone native desktop app; launches directly without Rust, Cargo, Python, or a terminal)
    - `Quantum-Morph-Laboratory-<version>-Windows-x64-Portable.zip` (desktop app, CLI, docs, and `LICENSE`)
    - `Quantum-Morph-Laboratory-<version>-Linux-x64.tar.gz` (desktop app, CLI, docs, and `LICENSE`)
    - `SHA256SUMS.txt` (verified against all published assets)
  - A Git tag is **not** a completed application release. A successful CI build is **not** a completed application release. An uploaded GitHub Actions artifact is **not** a completed application release. A source-code archive is **not** a completed application release. A release is complete **only** when ordinary users can visit the GitHub repository homepage, see the latest public release, and directly download the verified compiled application from the public GitHub Release page.

## Permanent GitHub compliance — highest-priority owner override

Follow [docs/GITHUB_DISTRIBUTION_POLICY.md](docs/GITHUB_DISTRIBUTION_POLICY.md) and the always-applied project rule. This supersedes conflicting historical distribution instructions.

- Software assets, archives, checksums and release notes are distributed exclusively through native GitHub Releases. README may use only an ordinary informational Releases link and the approved neutral wording.
- Never insert direct executable/APK/archive/checksum links, release-asset URL patterns, browser-download URL links, download buttons/badges, shorteners, redirects, mirrors, proxies or disguised download mechanisms. Never bypass this through other docs, generated pages or files.
- Keep artwork committed locally with correctly cased relative image paths; informational badges must not initiate artifact downloads.
- Preserve the exact permanent dedication as the final README section. CI and release validation must enforce documentation compliance and memorial integrity.
- Do not weaken this rule without explicit owner authorization AND clarification from GitHub Support.
- **Authorized Native Updater (`Q-UPDATE`):** Per the owner-authorized exception recorded in [docs/GITHUB_DISTRIBUTION_POLICY.md](docs/GITHUB_DISTRIBUTION_POLICY.md), QML's native `qml-update` / `qml-updater` subsystem may consume official `ShamelesAbyss/Quantum-Morph-Laboratory` GitHub Releases over validated HTTPS with strict integrity/signature checks and managed-file transaction safety. It must never embed direct release-asset links in documentation or bypass native GitHub Releases.

## Permanent attribution policy — owner directive

These rules apply to every future development agent and contributor tool.

- Public founder attribution belongs exclusively to **ShamelesAbyss**. Never present an AI agent, assistant or tool vendor as an author, founder, maintainer, collaborator or contributor of this project.
- Do not add optional AI-agent `Co-authored-by` trailers to commits. Where an agent platform makes a trailer mandatory and cannot be disabled, include only that required trailer, once, and keep such commits few and consolidated.
- Do not insert promotional agent or vendor footers, links or "created with" lines into pull requests, issues, comments, release notes or documentation.
- Do not add agent or vendor branding to the application, the README, release notes, artwork or generated reports.
- Commit with the owner's authorized Git identity where the platform permits it.
- Do not add any agent account as a repository collaborator or Hugging Face contributor.
- Never rewrite or amend historical commits, force-push, delete branches, move or modify tags, or edit published releases without explicit owner authorization.
- The memorial dedication to **Ashlan Haley Rapponotti** is permanent and non-negotiable: preserve it byte-for-byte in `README.md` and `RELEASE_NOTES.md`, and keep every automated memorial check (repository policy, CI and release validation) enabled and unweakened.

## Architecture and coding conventions

- Keep parsers and numerical kernels independently testable and free of CLI presentation concerns. Return descriptive errors for untrusted input; do not panic on malformed files.
- Bound input and allocation sizes before reading/allocating. Prefer checked arithmetic for dimensions, byte counts, and offsets. Never allocate proportional to a model payload for metadata-only operations.
- Make output deterministic where applicable. Preserve user input files; inspection commands are read-only.
- Document supported formats precisely. Unknown dtypes, fields, or semantics must fail explicitly rather than be guessed. A test oracle is evidence for fixtures, not proof of universal compatibility.
- Use synthetic or legally appropriate fixtures. Do not include downloaded weights or private datasets in tests or Git.

## Git workflow

- Work only on `main` (except owner-authorized temporary `lumina` / `lumina-**` development branches during OPERATION LUMINA). Do not create unauthorized branches, force-push, or rewrite published history.
- Before every research-documentation or Hugging Face inventory commit, compile and execute the existing `scripts/repository_policy.rs` checker locally against the repository. Never commit or push those documentation changes without a successful local compliance result. Preserve enforcement unchanged; correct offending navigation in the documentation instead.
- Inspect the working tree and existing changes before editing; do not overwrite work from another agent.
- Commit and push each meaningful validated milestone with a descriptive, focused message. Update `HANDOFF.md` before each milestone push and keep it accurate as status changes.

## Engineering and testing

Permanent release procedure: follow [docs/RELEASE_PROTOCOL.md](docs/RELEASE_PROTOCOL.md). Every coherent validated application milestone requires a real native GitHub Release with exact tag/version/source identity, Windows and Linux desktop/CLI packages, source archive, complete checksums and manifest, optional configured signature, all validation gates and independent public integrity verification. Default workflow permissions are read-only; publication and signing receive only their respective scoped permissions. Never overwrite historical releases. Documentation distribution restrictions remain authoritative.

For applicable changes, run:

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --workspace
cargo deny check
```

Add meaningful unit/integration/math/reference/property tests where appropriate, plus malformed-input, serialization, determinism, numerical-stability, resource-budget, regression, and reproducibility coverage. Use explicit tolerances with documented justification for approximate methods. Do not add meaningless tests, fake results, or unnecessary skips. Keep CPU-only CI functional; GPU validation is optional and must state whether it ran.

CI must cover Windows and Linux and run applicable formatting, lint, build, tests, and dependency security/license checks. Document any toolchain or external-service limitation rather than claiming a check passed.

## Research, security, and documentation

Keep measured results, established research, untested hypotheses, and QML contributions distinct. Cite primary or reputable sources beside claims. Do not claim novelty, patentability, quantum advantage, or performance superiority without evidence.

Update architecture, roadmap, changelog, experiment manifests, decision records, and handoff notes when relevant. README and CLI help must separate implemented, experimental, proposed, and unavailable capabilities. Never advance a milestone version to imply unfinished work is complete.

## QMR-first & storage conservation policy

- **Single Conventional Baseline (`INT3`):** Maintain `INT3` as the single standard conventional quantization baseline per source model and reuse existing `INT3` artifacts and benchmark results whenever possible.
- **No Unsolicited Conventional Variants:** Do not generate additional `INT2`, `INT4`, `INT8`, Hadamard `INT` variants, ternary baselines, or other conventional quantization artifacts unless explicitly authorized by the repository owner.
- **QMR-First Priority:** Prioritize native `QMR` formats, proprietary compression algorithms, reconstruction fidelity, GPU residency, native inference performance, and model intelligence retention; focus Hugging Face publications on native `QMR` artifacts.
- **Conservation & Cleanup Discipline:** Preserve original source models, active compression checkpoints, validated `QMR` artifacts, benchmark evidence, and one `INT3` baseline per model. Never delete local model artifacts or caches without auditing potential storage recovery and obtaining owner authorization.

## Permanent brand, README, and release notes governance

- **Absolute Memorial Protection:** Never rewrite, abbreviate, relocate, or remove the dedication to **Ashlan Haley Rapponotti** (`README.md`, `RELEASE_NOTES.md`), including exact name, dates, punctuation, and `💜`. Verify memorial integrity against committed history before pushing.
- **Branding & Visual Asset Preservation:** Preserve `assets/brand/*`, `assets/diagrams/*`, `assets/charts/*`, and `assets/badges/*` cleanly in Git; verify all image, `<source srcset>`, and relative documentation links resolve with exact case.
- **Front-Door README Architecture:** Keep `README.md` focused as a visual, scannable landing page; place exhaustive historical benchmark ledgers, logs, and API deep-dives under `docs/` and `experiments/`.
- **Permanent Release Notes Separation (MANDATORY):**
  - `README.md`: Stable public-facing project landing page.
  - `CHANGELOG.md`: Cumulative chronological history of changes.
  - `RELEASE_NOTES.md`: Focused summary/index for the current release, ending with the exact verbatim memorial.
  - `docs/releases/vX.Y.Z.md`: Immutable, version-specific release document (`~300–700` words for major releases; concise for patch releases) and sole source for GitHub Release descriptions (`--notes-file`).
  - **Strict Prohibition:** Never copy `README.md`, dump full historical `RELEASE_NOTES.md`, or duplicate the memorial into GitHub Release bodies.
- **Scientific & Numerical Accuracy:** State tested hardware, suite size (`titan-suite-v1`, `n = 12`), units, and limitations on all benchmark visuals and tables. Correct numerical errors transparently while preserving raw records.

## Permanent CONVERGENCE Research Governance (`v0.12.0+`)

- **Authoritative Program Specification:** Follow `docs/research/PROJECT_CONVERGENCE.md` for all Wave I (`COGNITION` / `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`), Wave II (`PRISMATIC` / Gemma 4), and Wave III (`NEXUS` / NVIDIA reconnaissance) work, alongside `docs/research/CONVERGENCE_MATHEMATICS.md` and `docs/benchmarks/CONVERGENCE_SUITE_V1.md`.
- **Frozen Platform & Provenance:** Execute production CONVERGENCE campaigns strictly with the active verified release executable (`v0.12.0` for Wave I Models 1–2; `v0.12.1` for Wave I Models 3–5+) and record tag, commit, executable SHA-256, model revision, source digests, calibration digest, and frozen `convergence-suite-v1` `spec_sha256`. Never claim mixed-version models shared an identical binary.
- **Canonical Adaptive Specialization Policy Preserved:** Evaluate all 5 suites (`74` scored tasks: `TITAN 12 + CHIMERA 12 + SCRIBE 16 + MICRO 10 + CONVERGENCE 24`) across authorized representations (`BF16`, `INT3 General`, `QMR-300 General`), while keeping canonical specialization qualification strictly at `TITAN >= 9/12`, `CHIMERA >= 9/12`, or `SCRIBE >= 12/16` (`QMR-275 LaTeX`). Do not activate exploratory `CONVERGENCE >= 18/24` without explicit versioned owner approval.
- **Wave Sequence Discipline:** Complete the authorized Wave I DeepSeek campaign and dual HF+GitHub publication before beginning Wave II Gemma 4 compression campaigns; never acquire NVIDIA models without prior architecture reconnaissance and explicit owner authorization.
- **Permanent Execution Optimization (`GpuFull` Default):** Establish `GpuFull` (`--backend gpu`) with INT8 KV caching as the preferred execution backend for all future QML research campaigns wherever numerical validation, architecture compatibility, and hardware VRAM capacity permit. Before beginning any expensive evaluation, benchmark available native backends, verify numerical correctness and sustained throughput at the intended context length, select the fastest validated memory-safe backend, record backend selection and justification in the campaign manifest, use `gpu-hybrid` only when full GPU execution is unsupported, unsafe, or demonstrably less suitable, and investigate sustained low GPU utilization or avoidable CPU bottlenecks before committing to multi-hour workloads. Never mix unmatched cross-backend throughput comparisons as controlled findings.
