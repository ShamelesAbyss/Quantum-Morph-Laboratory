# Q-Synapse Hugging Face lifecycle evidence

## Public source inspected on 2026-12-03

The public model repository is `ShamelesAbyss/Qwen2.5-Coder-14B-Instruct-QMF`, pinned at revision `5a21fc1da6a7ce45eee47c6c87fa20c7b94bd765`. The repo card describes a QMF v1 research bundle for Qwen2.5-Coder-14B-Instruct. It is intended for Q-Core, not Transformers, vLLM, llama.cpp, or a hosted inference provider.

The account's collections API returned an empty list, so the actual source is a public **model repository**, not a Hugging Face Collection object. The model repository is public and ungated. Its current API inventory reports 13,853,377,240 bytes of storage and includes the three QMF files, runtime config, tokenizer, license, attribution, and SHA256SUMS.

| File | Bytes | SHA-256 |
|---|---:|---|
| `int2.qmf` | 4,157,361,402 | `8b583c51208b88d4951dc805ee603e113ca9cccf0e6e84332d3ae49a50071171` |
| `int3.qmf` | 6,003,510,569 | `181e5c6afa8cf1af9399b44212b9d8bc1e4be6e2c6a278d88616fed5e475a5c3` |
| `qmr200.qmf` | 3,692,505,269 | `5bd92f17d64d6085181ef3ace2af7e0078a0f494e73c63e4af678f963c2b2cd1` |
| `runtime-config-1024.json` | 661 | checked against model card and local source |
| `tokenizer.json` | 7,031,645 | checked against local Qwen tokenizer SHA-256 |

The `.qmf` SHA-256 values are the Hugging Face LFS object identities from the pinned-revision model API. The repo also supplies upstream `LICENSE`, `ATTRIBUTION.md`, `README.md`, `config.json`, `tokenizer_config.json`, `generation_config.json`, and `SHA256SUMS`. The original model card says the original source is `Qwen/Qwen2.5-Coder-14B-Instruct`, revision `aedcc2d42b622764e023cf882b6652e646b95671`; it does not include BF16 weights.

## Real download gate — passed 2026-12-03

The corrected end-to-end test `hub::tests::real_pinned_qmr200_download_matches_existing_local_artifact` passed against the public repository pinned at revision `5a21fc1da6a7ce45eee47c6c87fa20c7b94bd765`. It downloaded the 3,692,505,269-byte QMR-200 bundle to the fresh destination `D:\QML-COLOSSUS\hf-import-validation-20261203` (refusing to overwrite any pre-existing destination), validated the Hub-provided LFS identity and bundle sidecars, and compared the resulting QMF artifact with the preserved local `D:\QML-COLOSSUS\compressed-qmf\qmr200.qmf`. The test passed: 1 passed, 0 failed, elapsed 1,363.63 seconds. The expected SHA-256 for both source and destination is `5bd92f17d64d6085181ef3ace2af7e0078a0f494e73c63e4af678f963c2b2cd1`. This establishes the public download and artifact-identity gate; it does not yet establish a completed desktop import, model load, HTTP serve, or interactive chat.

## Real local QMR-200 load → serve → chat gate — passed 2026-12-03

The opt-in `crates/qml-serve/tests/qmr200_http_e2e.rs` integration test subsequently reused the preserved local QMR-200 artifact and loaded it through Q-Core on the Rayon multi-threaded CPU backend. The artifact had already passed the pinned Hub identity comparison above; the inference invocation did not rehash the entire file. Q-Core load took 505.930 seconds using `runtime-config-1024.json` and its local tokenizer sidecar. Loopback `/health` returned HTTP 200 with `{"model":"qmr200-local-e2e","status":"ok"}`.

The streamed `/v1/chat/completions` prompt was exactly `Reply with a short greeting.` with temperature `0.0` and `max_tokens: 8`. The unedited model content was `Hello!` (14 prompt tokens, 3 completion tokens, EOS). Recorded prefill was 757.776629 s; TTFT 757.781788 s; decode-only 108.779747 s (`0.027578663` emitted tokens/s); generation end-to-end 866.556377 s; HTTP request 866.584 s; full test 1,373.18 s. The pass followed the addition of 15-second SSE heartbeat comments. Peak process RAM was not sampled; the test enforced a minimum 12 GiB free-RAM preflight, but the precise available memory for this successful invocation was not retained. The single short greeting proves the local load/health/streaming path, not broad model quality or useful CPU performance.

An earlier pre-heartbeat attempt loaded the same artifact in 509.631 s but the chat request ended with Windows socket timeout 10060 and no captured response. That run is a failure, not an E2E pass. The exact successful response, including raw HTTP headers, heartbeat comments, emitted SSE token chunks and completion metrics, is preserved at [`experiments/qsynapse/2026-12-03-qmr200-cpu-http-e2e/raw-http-sse-response.txt`](../experiments/qsynapse/2026-12-03-qmr200-cpu-http-e2e/raw-http-sse-response.txt); its settings and measurements are in the adjacent [`run.json`](../experiments/qsynapse/2026-12-03-qmr200-cpu-http-e2e/run.json). The corresponding ignored local test logs are `target/qmr200_http_e2e_heartbeat.log` (pass) and `target/qmr200_http_e2e.log` (failed attempt).

This completes a real local-artifact-to-HTTP-chat path. It does **not** establish searchable Hub discovery, reasoning or agent functionality, comparisons/reports, attachments/context controls, or a standalone service that survives graphical desktop-window closure. See [`QSYNAPSE_IMPLEMENTATION_STATUS.md`](QSYNAPSE_IMPLEMENTATION_STATUS.md) for the current feature matrix and release boundary.

## Real detached QMR-200 service lifecycle gate — passed 2026-12-03

The opt-in `crates/qml-desktop/tests/qmr200_standalone_lifecycle.rs` test passed against the preserved, pinned QMR-200 source artifact. It measured **16.64 GiB free physical RAM** before launch (12 GiB required), found no existing qml-desktop process, and used the **3,692,505,269-byte** QMF (SHA-256 `5bd92f17d64d6085181ef3ace2af7e0078a0f494e73c63e4af678f963c2b2cd1`), 661-byte runtime config and 7,031,645-byte tokenizer. Backend was CPU. Launcher exit code was 0; child PID 55092 bound to `127.0.0.1:4575`. The child returned successful `/health` for `qmr200-standalone-lifecycle` after the launcher had exited. A loopback `POST /shutdown` succeeded, and the test confirmed the child process exited within 20 seconds. Whole-test elapsed time was **518.22 seconds**; no separate load duration or peak process RAM was measured.

The preserved raw output is [`standalone-test.log`](../experiments/qsynapse/2026-12-03-qmr200-standalone-lifecycle/standalone-test.log), with structured settings and limitations in [`run.json`](../experiments/qsynapse/2026-12-03-qmr200-standalone-lifecycle/run.json). The first test attempt ran to the two-hour background-job boundary without a final Rust result; it is recorded as **inconclusive and not counted** in [`attempt-01-inconclusive.txt`](../experiments/qsynapse/2026-12-03-qmr200-standalone-lifecycle/attempt-01-inconclusive.txt). The corrected test uses file-backed launcher diagnostics and a bounded launcher-exit wait, then passed on a fresh QMR-200 load.

That 2026-12-03 run establishes that the detached service child remained operational after its hidden launcher exited and stopped on loopback request. That run does **not** automate closing the graphical desktop window or generate a Chat completion through the detached child. The separate in-process QMR-200 HTTP/SSE `Hello!` run above was then the available Chat evidence; the follow-up detached-child Chat pass is recorded below. No peak-memory or quality claim is made.

## Follow-up detached-child streamed-Chat gate — passed 2026-12-05 UTC

The opt-in `qmr200_standalone_lifecycle` test was extended to issue a real streamed Chat request after the hidden launcher had exited. A fresh preflight measured **14.03 GiB free physical RAM** (12 GiB minimum) and found zero active QML model processes. It used the same pinned public QMR-200 artifact (3,692,505,269 bytes; previously verified LFS SHA-256 `5bd92f17d64d6085181ef3ace2af7e0078a0f494e73c63e4af678f963c2b2cd1`), 661-byte runtime config (SHA-256 `a588753edb612d7eb4a9c4b9bffd34483d4714f01de389ac77ea5b746af9ba90`), and 7,031,645-byte tokenizer (SHA-256 `c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539`). Backend was CPU and configured context was 1024 tokens. The QMF was not rehashed during inference; its identity was established by the earlier pinned Hub LFS verification.

The hidden launcher exited with code 0, then detached child PID 51492 returned health for `qmr200-standalone-lifecycle`. After that launcher exit, the client sent `Reply with a short greeting.` with temperature `0.0`, maximum 8 new tokens, streaming enabled, and no system prompt or seed. The unedited output was **`Hello!`** (14 prompt tokens, 3 completion tokens, EOS). Prefill was 816.007725 s; TTFT 816.012838 s; decode 111.847327 s (0.026822277 emitted tokens/s); end-to-end generation 927.855052 s (0.003233264 emitted tokens/s); client chat duration 927.883 s. The complete health/chat/shutdown test took **1,474.42 s**. Loopback `/shutdown` stopped the child within the 20-second gate.

The full captured test output and structured request/metrics/limitations record are [`standalone-chat-test.log`](../experiments/qsynapse/2026-12-05-qmr200-standalone-chat/standalone-chat-test.log) and [`run.json`](../experiments/qsynapse/2026-12-05-qmr200-standalone-chat/run.json). A Q-Synapse regression test reads that record and feeds its unedited `Hello!` response through the same parser used by Reasoning mode, confirming that this actual ordinary output remains unchanged when no supported marker is emitted. This validates the no-marker fallback for one response only; no real reasoning-marker emission, parser UI interaction, or model-quality inference is claimed. Peak process RAM was not sampled. The service evidence proves real Chat after **hidden-launcher exit**, not after a graphical-window close; no GUI-close automation or performance-superiority claim follows.

## Sources

- [1] Public model card: https://huggingface.co/ShamelesAbyss/Qwen2.5-Coder-14B-Instruct-QMF
- [2] Pinned model metadata and LFS sizes/hashes: https://huggingface.co/api/models/ShamelesAbyss/Qwen2.5-Coder-14B-Instruct-QMF?blobs=true
- [3] Public account profile: https://huggingface.co/ShamelesAbyss
- [4] Account collections API: https://huggingface.co/api/collections?owner=ShamelesAbyss
- [5] Upstream model page: https://huggingface.co/Qwen/Qwen2.5-Coder-14B-Instruct

## Live metadata parser note

The pinned-revision API response includes the standard root file `.gitattributes` in its `siblings` array. This file is not part of the selected Q-Core bundle; metadata inspection must therefore accept repository paths generally and apply strict single-component path validation only to selected files that are written to staging. This avoids rejecting a normal public Hub repository while retaining traversal protection at the write boundary. An initial run rejected this unselected metadata path; after correcting the selection boundary, the full live test passed as recorded above.
