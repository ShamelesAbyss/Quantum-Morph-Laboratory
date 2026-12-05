# PROJECT NEXUS / Q-Synapse implementation status

**Status date:** 2026-12-04. **Milestone:** v0.7.0 development, unreleased. No v0.7.0 tag or public release exists. This is a living status record; do not describe this milestone as complete until every requested feature and cross-platform release gate passes.

## Validated functional slice

- **Hugging Face source and verified bundle import:** the public model repository `ShamelesAbyss/Qwen2.5-Coder-14B-Instruct-QMF` is pinned to revision `5a21fc1da6a7ce45eee47c6c87fa20c7b94bd765`. The importer inspects bounded Hub metadata, selects a QMF and required sidecars, streams downloads with cancellation, validates the Hub LFS SHA-256 identities, stages in a fresh destination, and refuses destination replacement. The 3,692,505,269-byte QMR-200 download previously passed against the preserved local artifact; the import path remains pinned to a full commit SHA.
- **Hugging Face discovery:** bounded public search requests explicit expanded metadata, including immutable SHAs; repository inventory is fetched only at that full pinned commit. No weights are downloaded during discovery. Only safe root-level `.qmf` files with LFS SHA-256 metadata can be selected, after which the existing explicit verified import flow applies. The metadata-only query/inventory smoke test and offline regression tests passed; source contract, evidence and limits are in [`QSYNAPSE_HF_DISCOVERY.md`](QSYNAPSE_HF_DISCOVERY.md).
- **Local Q-Core loading and generation:** `qml-serve::CoreInferenceService` loads an existing local QMF, supported runtime config, and explicit ChatML tokenizer into the native Q-Core CPU or GPU backend. It exposes measured prefill, TTFT, decode, token count, end-to-end and finish-reason metadata. The public HTTP interface shares that loaded in-process service.
- **Loopback HTTP/SSE:** QML Serve binds only an explicit loopback address; the API has bounded HTTP headers/body, admitted local Host headers, `/health`, `/v1/models`, and streamed `/v1/chat/completions`. SSE emits 15-second comment heartbeats so long CPU prefill does not leave clients idle. These endpoints were exercised against local QMR-200 in the measured test below.
- **Native Chat workspace:** the desktop includes the pinned Hub bundle-download action; local QMF/config/tokenizer selection; background model load; one loaded model service shared with optional loopback serving; streamed and stoppable chat; local searchable conversations; rename, duplicate, delete and JSON export; prompt edit/resend; regeneration; copy; basic Markdown and lexical code highlighting; and configurable system prompt, output-token limit and temperature. Conversation persistence is bounded to 32 MiB. Users may attach up to four UTF-8 text files (256 KiB each, 512 KiB combined) from an explicit extension allowlist; malformed UTF-8, binary/control bytes, oversized files, and arbitrary PDF/OCR inputs are rejected. A composed user message is capped at 768 KiB. Users may select 0–63 prior turns for the outgoing request; full persisted conversation history is retained. Prompt-token accounting uses the same normalized ChatML encoder as Q-Core generation and reports output reserve against the loaded context limit when the model/tokenizer is known.
- **Conservative Reasoning display:** the Reasoning view separates only complete literal `<think>...</think>` spans present in emitted assistant text. Ordinary or incomplete-marker output remains ordinary text; the stored raw message and copy/export paths remain unedited. Metrics are total Q-Core/service metrics only and are bound to the conversation that produced them; no reasoning-specific token or duration measurement is exposed. Marker and fallback tests are synthetic; no real checkpoint has been verified to emit these markers.
- **Standalone service controls:** Q-Synapse can start a detached Q-Core child bound explicitly to `127.0.0.1`, persist its selected port, poll `/health`, route streamed Chat to a responding child, request graceful `/shutdown`, and show child-process status. The real QMR-200 child lifecycle test below proves health after the hidden launcher exits and graceful child exit; it does not automate closing the graphical window or send a chat turn through that detached child.

## Real local QMR-200 load → serve → chat evidence

The ignored opt-in test `crates/qml-serve/tests/qmr200_http_e2e.rs` passed on 2026-12-03 against the preserved local QMR-200 file from the pinned public source. The artifact identity was previously verified during the real Hub download gate: 3,692,505,269 bytes; SHA-256 `5bd92f17d64d6085181ef3ace2af7e0078a0f494e73c63e4af678f963c2b2cd1`. This inference test reused that local file and did not rehash the multi-gigabyte file on every run.

| Measurement | Recorded result |
|---|---:|
| Q-Core load | 505.930 s |
| Backend | Rayon multi-threaded CPU |
| Runtime context config | 1024 tokens |
| Chat prompt | `Reply with a short greeting.` |
| Request settings | temperature 0.0; requested maximum 8 new tokens; streamed HTTP/SSE |
| Prompt tokens | 14 |
| Completion tokens | 3 |
| Unedited assistant text | `Hello!` |
| Prefill | 757.776629 s |
| TTFT | 757.781788 s |
| Decode-only | 108.779747 s; 0.0275787 emitted tokens/s |
| End-to-end generation | 866.556377 s; 0.0034620 emitted tokens/s including prefill |
| HTTP chat request | 866.584 s |
| Whole test | 1,373.18 s; 1 passed, 0 failed |
| Peak process RAM | Not sampled. A ≥12 GiB free-RAM preflight gate was required; the exact free amount for this successful invocation was not retained. |

`/health` returned HTTP 200 with `{"model":"qmr200-local-e2e","status":"ok"}`. The full captured HTTP/SSE response (headers, heartbeat comments, raw token chunks, metrics, EOS stop reason and `[DONE]`) is preserved at [`experiments/qsynapse/2026-12-03-qmr200-cpu-http-e2e/raw-http-sse-response.txt`](../experiments/qsynapse/2026-12-03-qmr200-cpu-http-e2e/raw-http-sse-response.txt); machine-readable settings and measurements are in [`run.json`](../experiments/qsynapse/2026-12-03-qmr200-cpu-http-e2e/run.json). The durable full test log is `target/qmr200_http_e2e_heartbeat.log` in the local ignored build directory.

A first pre-heartbeat inference attempt also loaded the model in 509.631 s, but the chat leg ended with Windows socket timeout 10060 and no captured response; it is explicitly not counted as a pass. After adding periodic SSE comment heartbeats, a fresh run completed and emitted `Hello!`. No quality, general capability, throughput-superiority, or peak-memory claim follows from this one short prompt.

## Real detached QMR-200 service lifecycle evidence

The opt-in integration test `crates/qml-desktop/tests/qmr200_standalone_lifecycle.rs` passed on 2026-12-03. It used the previously verified pinned QMR-200 artifact (3,692,505,269 bytes; SHA-256 `5bd92f17d64d6085181ef3ace2af7e0078a0f494e73c63e4af678f963c2b2cd1`), the 661-byte runtime config, and the 7,031,645-byte tokenizer. Free physical RAM was **16.64 GiB** at preflight (minimum 12 GiB); no existing qml-desktop model process was found. CPU load and the complete launcher/health/shutdown test took **518.22 s**. Model-load time was not separately measured and peak process RAM was not sampled.

The native hidden launcher exited with code 0 after starting child PID 55092 on `127.0.0.1:4575`. The child then returned successful `/health` for model ID `qmr200-standalone-lifecycle` after launcher exit. The loopback `/shutdown` request succeeded and the child PID was absent within the test's 20-second shutdown deadline. This validates service-process independence from its launcher; the test does not simulate a graphical window close, send detached-child Chat, or measure inference throughput. The exact test output and structured record are preserved in [`experiments/qsynapse/2026-12-03-qmr200-standalone-lifecycle/standalone-test.log`](../experiments/qsynapse/2026-12-03-qmr200-standalone-lifecycle/standalone-test.log) and [`run.json`](../experiments/qsynapse/2026-12-03-qmr200-standalone-lifecycle/run.json). The first two-hour attempt is documented separately as inconclusive and is not counted as passing evidence.

## Requested features not yet complete

| Area | Current status | Remaining work before v0.7.0 |
|---|---|---|
| Reasoning mode | Conservative parser/display for complete literal `<think>...</think>` spans, with ordinary-output fallback and raw message preservation. Tests use synthetic markers only; real-model emission and graphical interaction are not verified. | Validate supported marker formats against actual target-model output; measure only runtime-exposed total fields; do not infer hidden reasoning or invent reasoning-specific metrics; test ordinary-chat fallback with real models. |
| Agent mode | Informational UI only; generated text is never executed. | Native model-validated tool capability detection; structured calls only when proven; explicit per-tool consent; bounded multi-step runs; constrained file operations; OS-backed command sandbox or leave commands disabled; cancellation, activity log, error recovery and model-specific reliability tests. |
| Comparison mode | Informational UI only. | Identical prompts/settings across source/candidate representations; BF16 where feasible and genuinely available INT4/INT3/INT2/QMR variants; sequential loading when memory requires; hashes, resources, token/context counts, TTFT/prefill/decode/total timing, notes and reproducible reports with raw outputs. |
| Attachments and context | Implemented for bounded UTF-8 text files from a strict extension allowlist; 4-file, per-file, aggregate, composed-message, malformed UTF-8, and binary/control-character limits are enforced. User context selection trims only the outgoing request to 0–63 prior turns plus the current turn; saved history remains intact. Exact prompt tokens use the generation ChatML encoding when a local tokenizer is known; system/output reserve and context limit are displayed. | Validate interaction with real loaded models and large histories; retain explicit non-support for arbitrary PDF/OCR and do not imply image/document extraction. |
| Hub discovery | Implemented: bounded public identifier search with expanded metadata, conservative gated handling, full-SHA-pinned inventory, safe root-level QMF selection only when an LFS SHA-256 is present, and reuse of the explicit verified importer. No weights are fetched during discovery. | Public ungated metadata only; no authentication, gated/private access, pagination, semantic search or nested-QMF import. API contract and limitations: [`QSYNAPSE_HF_DISCOVERY.md`](QSYNAPSE_HF_DISCOVERY.md). |
| Independent service lifecycle | Detached child start/status, health after hidden launcher exit, and graceful loopback shutdown passed a real QMR-200 process test. Desktop controls also route Chat to a healthy detached endpoint. | Add direct automated validation of graphical-window closure, detached-child Chat, child crash/restart handling, and cross-platform service lifecycle. Do not conflate hidden-launcher exit with GUI-close validation. |
| Model switching | Local bundle selection and load are present; safe low-memory replacement across multiple resident variants is not validated. | Implement explicit unload/single-residency switching, concurrency/resource checks, and user-visible load/unload state. |
| PROJECT PRISM | Existing PRISM identity and views are retained; Q-Synapse currently uses a functional native workspace. | Add the requested visual enhancements and accessible responsive, observatory/minimal presentation modes without regressing existing views. |
| Release gates | No v0.7.0 tag/release. | Complete full feature QA; Windows and Linux formatting/lint/build/test/security/dependency/license/package checks; verify all required native GitHub Release assets and release-policy compliance. |

## Validation record at this checkpoint

- `cargo fmt --all -- --check`: passed for the attachment/context and shared prompt-token-count changes.
- `cargo test --workspace --offline`: passed across the full workspace after repairing a stale `qml-cli` `GenerationResult` test initializer to include the current measured timing and finish-reason fields. Q-Synapse focused coverage now includes recent-turn selection, preview selection retaining prior assistant replies without mutating history, context/output-budget cases, bounded attachment assembly, and unsupported/malformed/binary/oversized-file rejection. Existing opt-in public-Hub, multi-GB download, real QMR-200 inference, and detached-child tests remain ignored in the ordinary suite.
- `cargo build --workspace --offline`: passed after the changes. An earlier failed build was reproduced; missing attachment/context helper definitions were added and the workspace then built successfully.
- Strict direct `cargo clippy --offline -p qml-serve -p qml-desktop -p qml-cli --all-targets --no-deps -- -D warnings`: passed.
- Opt-in `live_public_model_search_and_pinned_file_inventory_smoke`: passed 1/1 in 0.37 s. It queried public metadata, checked explicit immutable search SHA metadata, and inspected the existing QML repository at pinned revision `5a21fc1da6a7ce45eee47c6c87fa20c7b94bd765`; no model weights were downloaded.
- `cargo test --offline -p qml-desktop --test qmr200_standalone_lifecycle -- --ignored --nocapture`: passed, 1/1, in 518.22 s after the ≥12 GiB RAM preflight; raw output is committed in the experiment evidence directory.
- `cargo clippy --offline --workspace --all-targets -- -D warnings` remains blocked by the pre-existing `clippy::needless_range_loop` in `crates/qml-quant/src/resonance.rs:1427`; this unrelated numerical kernel was not modified. Strict direct Clippy for all changed crates passes as recorded above.
- A fresh `cargo deny check` did not pass: current transitive `webpki-roots 1.0.12` declares `CDLA-Permissive-2.0`, which is not explicitly allowed by the repository license policy. This increment changed neither dependencies nor the allowlist; license-policy review remains open before release.
- The earlier public metadata smoke test and pinned-inventory check passed 1/1 in 0.37 s; the real detached lifecycle test passed separately as recorded above. The README is unchanged by this increment, preserving its exact memorial section.
- Windows/Linux CI, packaging, graphical-window-close and detached-child Chat validation, additional feature QA, dependency-license policy review, and all v0.7.0 release gates remain incomplete.

The current implementation boundary and next-phase handoff are also recorded in [`HANDOFF.md`](../HANDOFF.md), [`ARCHITECTURE.md`](../ARCHITECTURE.md), and [`ROADMAP.md`](../ROADMAP.md).
