# PROJECT NEXUS (`v0.7.0`) — Hardware Validation & Benchmark Report

- **Date:** 2026-12-05
- **Reference Hardware:** Windows 11 Home (26H2) x86_64 · Intel Core i9-14900HX (32 logical threads) · 32 GB RAM · **NVIDIA GeForce RTX 4070 Laptop GPU (7.76 GiB dedicated VRAM, Vulkan)**
- **Primary Test Model:** `Qwen/Qwen2.5-Coder-14B-Instruct` (`14.77B` parameters, 48 layers, hidden=5120, vocab=152064, Apache-2.0) in QMF v1 (`qmr200.qmf`, `int2.qmf`, `int3.qmf`, `runtime-config-1024.json`).
- **Machine-Readable Evidence:** [`experiments/nexus-v0.7.0/rtx4070-e2e-validation.json`](../experiments/nexus-v0.7.0/rtx4070-e2e-validation.json)

---

## 1. Inference Performance Revolution (RTX 4070, 14.77B Model on 8 GB VRAM)

| Engine / Version | Model Variant | File Size (GiB) | VRAM Weights (MiB) | KV Cache | Load Time | Decode Speed | E2E Speed (incl. prefill) | Speedup vs v0.6.5 Q-Synapse |
|---|---|---:|---:|---|---:|---:|---:|---:|
| `v0.6.5` Q-Synapse (CPU default) | `qmr200.qmf` (`2.00 bpp`) | 3.44 | 0 (CPU) | FP64 | 505.93 s | 0.0268 tok/s | 0.0035 tok/s | 1.0× (baseline) |
| `v0.6.5` Q-Core `GpuFull` | `qmr200.qmf` (`2.00 bpp`) | 3.44 | 3,219.8 | INT8 | 54.70 s | ~2.1 tok/s | 1.55 tok/s (24 tok) | ~78× decode |
| **`v0.7.0` NEXUS (`qml run`, Vulkan)** | **`qmr200.qmf` (`2.00 bpp`)** | **3.44** | **3,219.8** | **INT8** | **16.41 s** | **14.01 tok/s** | **4.56 tok/s (32 tok)** | **~522× decode / 30.8× load** |
| **`v0.7.0` NEXUS (`qml serve`, SSE 96 tok)** | **`qmr200.qmf` (`2.00 bpp`)** | **3.44** | **3,219.8** | **INT8** | **19.69 s** | **12.91 tok/s** | **7.92 tok/s (96 tok)** | **~481× decode / 25.7× load** |
| **`v0.7.0` NEXUS (`qml serve`, `/v1/completions`)** | **`qmr200.qmf` (`2.00 bpp`)** | **3.44** | **3,219.8** | **INT8** | (resident) | **13.89 tok/s** | **8.32 tok/s (24 tok)** | **~518× decode** |
| **`v0.7.0` NEXUS (`qml generate`, 96 tok)** | **`int2.qmf` (`2.25 bpp`)** | **3.87** | **3,755.9** | **INT8** | ~19.5 s | ~8.0 tok/s | **5.82 tok/s (96 tok)** | Fits cleanly on 8 GB GPU |
| **`v0.7.0` NEXUS (`qml generate`, 96 tok)** | **`int3.qmf` (`3.25 bpp`)** | **5.59** | **5,423.8** | **INT8** | ~28 s | ~4.0 tok/s | **2.88 tok/s (96 tok)** | Fits cleanly on 8 GB GPU |

### Key Engineering Drivers of the Speedup
1. **Safe-Rust Slice-by-8 IEEE 802.3 CRC-32 (`qml-format`):** Replaced bit-by-bit CRC verification, cutting 3.44 GiB container verification overhead from ~45 s to < 1.5 s.
2. **Warp-Cooperative Coalesced WGSL Matvec Kernels (`qml-hardware`):** Rewrote all 10 quantized WGSL kernels (`FP32`, `FP16`, `BF16`, `INT8_SYM`, `Q4_0`, `Q4_1`, `INT3_ASYM`, `INT2_ASYM`, `TERNARY_PACKED`, `VECTOR_QUANT`) to `@workgroup_size(32, 8)` with division-free bit shifts, exact reciprocal ternary unpack `(v * 171u) >> 9u`, shared-memory input tiling, and `@workgroup_size(64)` specialized Hadamard pre-rotation (all 10 kernels verified `< 1e-4` vs CPU `f64`).
3. **Chunked Zero-`lm_head` GPU Prefill & Zero-`f64` Decode (`qml-hardware::gpu_full`, `qml-runtime`):** Eliminated per-prompt-token `lm_head` projections and host readbacks by batching 16 prompt embeddings per GPU submission; switched token decode sampling to `f32` directly.
4. **Persistent GPU KV Prefix Reuse (`SessionKvCache`):** Preserves prefix tokens across multi-turn chats with O(1) truncation when prompts diverge.

---

## 2. Live Concurrent QML Serve & Ecosystem API Validation

All checks below ran live against `target/release/qml.exe serve --port 11435 --model qwen25-14b-qmr200` on RTX 4070:

| Validation Check | Measured Result | Status |
|---|---|---|
| Shared Q-Hub Registration (`qml import`, `qml list`, `qml show`) | Registered `qwen25-14b-qmr200` (3.44 GiB), `qwen25-14b-int2` (3.87 GiB), `qwen25-14b-int3` (5.59 GiB) as non-destructive external references | **PASS** |
| Daemon Boot & GPU Mount (`qml serve --port 11435`) | Healthy in **19.687 s** · `3219.8 MiB` VRAM · Vulkan `WGPU Full-Resident` · `int8` KV · `fallback_reason: null` | **PASS** |
| Non-Blocking Control Plane *During* Live 14B GPU Generation | Concurrent `GET /health` + `GET /status` returned in **24.13 ms** while `generating: true` | **PASS** |
| OpenAI `/v1/chat/completions` (SSE Streaming, Turn 1) | HTTP 200 · 97 SSE chunks · 96 tokens in 12.13 s (**12.91 tok/s decode**) · coherent iterative Rust `fib` function | **PASS** |
| OpenAI `/v1/chat/completions` Multi-Turn KV Prefix Reuse (Turn 2) | **`66 / 181` prompt tokens reused directly from GPU KV cache** · **12.65 tok/s decode** · coherent O(n)/O(1) answer | **PASS** |
| OpenAI `/v1/completions` | HTTP 200 · 24 tokens · **13.89 tok/s decode** · coherent prime-number continuation | **PASS** |
| Ollama Compatibility (`/api/version`, `/api/tags`, `/api/ps`, `/api/show`, `/api/chat`, `/api/generate`) | All 6 endpoints returned valid Ollama schemas (`tags_count=3`, `ps_count=1`, `parameter_size="14.8B"`, NDJSON streaming + non-stream generation) | **PASS** |
| Structured `tools` Call (Experimental Agent Protocol) | `finish_reason: "tool_calls"` · parsed `calculate` tool invocation at **13.34 tok/s decode** (note: 2.00 bpp model echoed JSON schema keys inside `arguments`, underscoring why Agent Mode remains explicitly experimental) | **PASS (Experimental)** |
| Management Auth Security (`POST /shutdown` without token) | Rejected with **HTTP 401** (`missing or invalid QML management token`) | **PASS** |
| Graceful Authenticated Shutdown (`qml stop --daemon`) | Cleanly stopped daemon at `127.0.0.1:11435` | **PASS** |
| Native PRISM NEXUS WGPU Desktop Captures (`qml-desktop.exe`) | Verified live at **180–181 FPS** on RTX 4070 (`nexus-command-center.png`, `nexus-qhub-vault.png`, `nexus-qsynapse-workspace.png`) | **PASS** |

---

## 3. Bugs Caught & Fixed During Real Hardware Validation

1. **Windows Inherited Non-Blocking Accepted Sockets (`WSAEWOULDBLOCK` / os error `10035`):** On Windows, setting `TcpListener::set_nonblocking(true)` causes every accepted `TcpStream` to inherit non-blocking mode, causing multi-packet HTTP POST bodies (PowerShell, `curl`, Python OpenAI SDKs) to fail intermittently. Fixed permanently with `stream.set_nonblocking(false)` per connection plus `Expect: 100-continue` support and graceful `Shutdown::Write` TCP FIN.
2. **Windows Keep-Alive Socket Reuse Race:** `QmlServeClient` now configures `.pool_max_idle_per_host(0)` to match `Connection: close` cleanly on Windows.
3. **UI Glyph Rendering:** Live screenshot inspection of `nexus-qsynapse-workspace.png` caught a missing-glyph box on the full-width `＋` character in egui's default Latin font; replaced with `+ New`.

---

## 4. Honest Limitations

- **Experimental Research Software:** QML (`v0.7.0`) is experimental research software, not a commercial inference server or drop-in replacement for llama.cpp/vLLM across all model families.
- **Supported Architectures:** Q-Core / SENTINEL admits Llama-style and Qwen2/Qwen2.5 causal decoders with standard unscaled RoPE and full attention; MoE, vision-language, sliding-window, and Gemma/Phi scaled-RoPE architectures are rejected explicitly rather than run silently wrong.
- **Compressed-Model Tool Calling:** At extreme compression (`2.00 bpp`), smaller or aggressively quantized models may produce imperfect tool JSON arguments; Agent Mode enforces schema validation, explicit per-tool permissions, read-only workspace path confinement, and disables OS/shell command execution entirely.
- **Context Length & Telemetry:** The 14B QMR-200 test bundle used `runtime-config-1024.json` (1024-token context); safe WGPU does not expose GPU die temperature, board power draw, or OS-wide process RSS, and QML never fabricates those metrics.
