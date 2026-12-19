# Q-Synapse User Guide (`v0.13.0 | LUMINA`)

Q-Synapse is Quantum Morph Laboratory's native, local-first conversational workspace powered directly by Q-Core and QMF v1 models.

## Layout

1. **Collapsible Left Sidebar (`« Chats`):** Click `+ New Chat`, search conversation titles and messages, rename, duplicate, branch, export JSON, safely delete (inline confirmation), and adjust generation parameters (`System prompt`, `Max tokens`, `Temperature`, `Top-P`, `Repeat penalty`, `Prior turns`).
2. **Conversation Header:** Shows the active conversation title, real loaded model/architecture/backend/VRAM badge, and toggles for `Models` and `Inspector`.
3. **Centered Conversation Column:** Right-aligned editable user bubbles (`Resend`, `Branch`, `Copy`), open readable assistant responses with Markdown, tables, fenced code blocks, LaTeX math, truthful collapsible reasoning drawers (DeepSeek `<think>` and Gemma 4 `<|channel>thought` spans only when actually emitted), `Copy`, `Regenerate`, `Branch`, and smart auto-scroll with `↓ Return to latest`.
4. **Multiline Composer:** Press `Enter` or `Ctrl+Enter` to send, `Shift+Enter` for a newline, `Esc` to stop generation, and `Attach text…` for real UTF-8 text files (up to 4 files / 512 KiB total).
5. **Runtime Intelligence Inspector:** Displays only measured runtime telemetry (architecture, backend, weight VRAM, KV mode, context limit, latest turn metrics, sparse MoE hit rate, and an explicit note that Gemma 4 `embed_tokens_per_layer` resides in CPU RAM while decoder layers and LM head execute on GPU).
