# Q-Synapse Hugging Face discovery

**Historical implementation status:** Implemented during v0.7.0 development; included in stable v0.11.0; focused offline tests and a metadata-only public API smoke test passed on 2026-12-04. This is discovery and provenance metadata only. It does not download or execute model weights.

## API contract and safety boundary

Q-Synapse sends a user-entered repository/model text query to the public Hugging Face `GET /api/models` endpoint. The request is bounded to 20 results in the desktop UI, sorts by downloads, and explicitly expands `sha`, `downloads`, `likes`, `gated`, `pipeline_tag`, and `lastModified`. Hugging Face documents the corresponding model-list search, filter, sort, limit, and expansion fields in its current Hub client reference [1]. The Hub API index points to the live OpenAPI contract [2].

Search results are summaries, not a file listing. Before showing repository contents, Q-Synapse requires the result's full 40-hex commit SHA and requests repository metadata at that exact revision. It rejects a response whose resolved SHA differs from the requested commit. The pinned metadata includes filenames, sizes and available LFS SHA-256 values. Gated repositories remain unavailable to the current public-only downloader; string access modes are treated conservatively as gated. API response bytes and repository file count are bounded.

No weights are fetched during search or inspection. The UI permits selection only of a safe root-level `.qmf` filename, then reuses the existing explicit download action, LFS SHA-256 validation, bounded sidecar checks, QMF reader admission and staged no-overwrite publication. Nested files remain visible in inventory but are not offered to the current importer. A QMF without a verifiable LFS identity cannot be treated as verified input.

## Live metadata-only check

On 2026-12-04, a public request using `search=Qwen2.5-Coder`, `limit=3`, `sort=downloads`, and repeated `expand` fields returned three model records with populated IDs, immutable SHAs, download/like counts, gating values and text-generation tags. For example, the response included `Qwen/Qwen2.5-Coder-14B-Instruct` at SHA `aedcc2d42b622764e023cf882b6652e646b95671`; this is only a record of the live search response, not an inference or newly downloaded artifact.

The opt-in test `qml-serve::hub::tests::live_public_model_search_and_pinned_file_inventory_smoke` passed 1/1 in 0.37 seconds. It searched three public results, checked that at least one immutable SHA was present, then inspected the existing QML repository at pinned revision `5a21fc1da6a7ce45eee47c6c87fa20c7b94bd765` and confirmed `qmr200.qmf` in the file inventory. The test downloads no model data. Default offline unit tests separately cover query bounds, expanded SHA parameters, conservative gated-field parsing and safe filename selection.

## Limits

Search is public, identifier-text search rather than semantic discovery. The current UI shows up to 20 results sorted by downloads, and the importer accepts only safe root-level `.qmf` files with verifiable LFS hashes and supported Q-Core sidecars. Gated/private repositories, authentication, pagination, alternate Hub endpoints, general artifact downloads and nested-QMF import are not implemented.

## Published Quantum Morph Laboratory Model Archives

**Current Master Collection Inventory:** **16 repositories, 45 QMF files, `111,750,822,001` weight bytes** ([official collection](https://huggingface.co/collections/ShamelesAbyss/quantum-morph-laboratory-6b15f26335f8a6a66b63fa0c)).

### Wave II | PRISMATIC (`v0.12.4 | TITANFORGE`) — Model 1 Emergency Closure

- [`ShamelesAbyss/Gemma-4-E2B-it-QMF`](https://huggingface.co/ShamelesAbyss/Gemma-4-E2B-it-QMF) (pinned commit `e417e9f5274add12f0a5bc63ea800f1b084d577d`, Apache-2.0, `text_only` scope, `v0.12.4 | TITANFORGE`) — `int3-general.qmf` (`1,889,247,236` B, recommended), `qmr-300-general.qmf` (`1,742,806,511` B), and `qmr-275-latex.qmf` (`1,597,569,409` B, negative `0/64` collapse research evidence); all three verified via anonymous Hub API LFS SHA-256 + anonymous curl readbacks of `README.md` / `SHA256SUMS.txt`. Notice: `qmr-300-general` `8K/4K` extended reasoning closed partially (`7/12`) following a host Windows BSOD. See [`PRISMATIC_GEMMA4_E2B.md`](research/PRISMATIC_GEMMA4_E2B.md) and [`public-verification.json`](../experiments/prismatic/gemma-4-e2b-it/public-verification.json).

### Wave I | COGNITION (`v0.12.0` -> `v0.12.1 | RESONANCE`) — COMPLETE (`15` Repos / `42` QMFs / `106,521,198,845` B Baseline)

- Consolidated synthesis: [Consolidated DeepSeek Family Study](research/COGNITION_DEEPSEEK_FAMILY.md).

- [`ShamelesAbyss/DeepSeek-R1-Distill-Qwen-14B-QMF`](https://huggingface.co/ShamelesAbyss/DeepSeek-R1-Distill-Qwen-14B-QMF) (pinned commit `589603ee54a47e1c3261824e6b4fbe5e7213ee6a`, MIT, `v0.12.1 | RESONANCE`) — `int3-general.qmf` (`6,003,510,565` B), `qmr-300-general.qmf` (`5,538,753,679` B); both passed full anonymous curl SHA-256 readbacks. See [`COGNITION_DEEPSEEK_R1_QWEN_14B.md`](research/COGNITION_DEEPSEEK_R1_QWEN_14B.md) and [`public-verification.json`](../experiments/cognition/deepseek-r1-qwen-14b/public-verification.json).
- [`ShamelesAbyss/DeepSeek-R1-0528-Qwen3-8B-QMF`](https://huggingface.co/ShamelesAbyss/DeepSeek-R1-0528-Qwen3-8B-QMF) (pinned commit `4298dcf16323f7d40fe807113ab6362eb72497df`, MIT, `v0.12.1 | RESONANCE`, YaRN) — `int3-general.qmf` (`3,328,710,471` B), `qmr-300-general.qmf` (`3,071,507,204` B); both passed full anonymous curl SHA-256 readbacks. See [`COGNITION_DEEPSEEK_R1_0528_QWEN3_8B.md`](research/COGNITION_DEEPSEEK_R1_0528_QWEN3_8B.md) and [`public-verification.json`](../experiments/cognition/deepseek-r1-0528-qwen3-8b/public-verification.json).
- [`ShamelesAbyss/DeepSeek-R1-Distill-Llama-8B-QMF`](https://huggingface.co/ShamelesAbyss/DeepSeek-R1-Distill-Llama-8B-QMF) (pinned commit `17ffd95a8995d98120616668c505fe7caaac33ed`, MIT, `v0.12.1 | RESONANCE`) — `int3-general.qmf` (`3,263,344,138` B), `qmr-300-general.qmf` (`3,011,288,482` B); both passed full anonymous curl SHA-256 readbacks. See [`COGNITION_DEEPSEEK_R1_LLAMA_8B.md`](research/COGNITION_DEEPSEEK_R1_LLAMA_8B.md) and [`public-verification.json`](../experiments/cognition/deepseek-r1-llama-8b/public-verification.json).
- [`ShamelesAbyss/DeepSeek-R1-Distill-Qwen-7B-QMF`](https://huggingface.co/ShamelesAbyss/DeepSeek-R1-Distill-Qwen-7B-QMF) (pinned commit `7a5fdf562b2e3da9fdba9d7dfac2fe33d3036f4a`, MIT) — `int3-general.qmf` (`3,095,137,383` B), `qmr-300-general.qmf` (`2,855,844,437` B); both passed full anonymous curl SHA-256 readbacks. See [`COGNITION_DEEPSEEK_R1_QWEN_7B.md`](research/COGNITION_DEEPSEEK_R1_QWEN_7B.md) and [`public-verification.json`](../experiments/cognition/deepseek-r1-qwen-7b/public-verification.json).
- [`ShamelesAbyss/DeepSeek-R1-Distill-Qwen-1.5B-QMF`](https://huggingface.co/ShamelesAbyss/DeepSeek-R1-Distill-Qwen-1.5B-QMF) (pinned commit `b58377263b87d47b194c09e1ebc7fd90c6caae8a`, MIT) — `original-bf16.qmf` (`3,554,522,017` bytes), `int3-general.qmf` (`722,556,842` bytes), `qmr-300-general.qmf` (`666,407,994` bytes); all three passed full anonymous HTTP SHA-256 readbacks. See [`COGNITION_DEEPSEEK_R1_QWEN_1_5B.md`](research/COGNITION_DEEPSEEK_R1_QWEN_1_5B.md) and [`public-verification.json`](../experiments/cognition/deepseek-r1-qwen-1.5b/public-verification.json).

### Historical GENESIS / CHIMERA / TITAN Archives (Preserved)

The [SmolLM2-1.7B archive](https://huggingface.co/ShamelesAbyss/SmolLM2-1.7B-Instruct-QMF),
revision `c036c0f10f4623efc3d54da6c82704e21b795310`, contains BF16 reference
3,422,990,473 bytes, INT3 General 695,676,779 bytes and QMR-300 General
641,744,690 bytes (Apache-2.0). All three full anonymous SHA-256 readbacks,
327 metadata readbacks and official collection membership passed. No LaTeX
qualification; compressed variants remain research representations. See the
[1.7B report](research/GENESIS_SMOL1700.md), [family study](research/GENESIS_SMOLLM2_FAMILY.md)
and [verification manifest](../experiments/genesis-wave2/smol1700/public-verification.json).


Current WAVE II inventory: **10 repositories,31 QMF files,71,409,615,633 bytes**. The [SmolLM2-360M archive](https://huggingface.co/ShamelesAbyss/SmolLM2-360M-Instruct-QMF) publishes BF16 reference723,815,411bytes,INT3General147,894,928bytes andQMR300General135,682,695bytes. These are research representations, not dependable-assistant recommendations. See [matched scientific results](research/GENESIS_SMOL360.md) and experiments/genesis-wave2/smol360/public-verification.json. The [SmolLM2-135M QMR-300 research archive](https://huggingface.co/ShamelesAbyss/SmolLM2-135M-Instruct-QMF) contains one50,442,044-byte artifact, SHA-256 `477208e5528975885ba28149087e7e1171a6b61acd3ad1f6ee28a96709f05686`. It is a degraded experimental variant, not recommended for dependable use. See [frozen comparisons and recovery](research/GENESIS_SMOL135_LIMITED.md). Prior archives and digests are preserved. The [completed 1.5B model](https://huggingface.co/ShamelesAbyss/Qwen2.5-Coder-1.5B-Instruct-QMF) contains INT3, general QMR-300, general QMR-275 and LaTeX QMR-275. See experiments/genesis/hf-inventory-after.json for exact current pins; the older list below is historical.


All validated QMF-v1 artifacts across PROJECT EVENT HORIZON (`v0.6.0`), PROJECT COLOSSUS (`v0.6.5`), PROJECT TITAN (`v0.8.0`), and PROJECT CHIMERA (`v0.9.0`) are publicly archived under the **`Quantum Morph Laboratory`** Hugging Face Collection ([collection link](https://huggingface.co/collections/ShamelesAbyss/quantum-morph-laboratory-6b15f26335f8a6a66b63fa0c)), with machine-verified LFS SHA-256 digests and sidecar inventory recorded in [`experiments/cleanslate-archival-manifest.json`](../experiments/cleanslate-archival-manifest.json) and [`experiments/chimera-archival-manifest.json`](../experiments/chimera-archival-manifest.json):

- [`ShamelesAbyss/LFM2.5-8B-A1B-QMF`](https://huggingface.co/ShamelesAbyss/LFM2.5-8B-A1B-QMF) (pinned commit `6bfa3583dabd864df17c8feb2c72a6f474312707`, LFM Open License v1.0) — `int3_hadamard.qmf`, `qmr-225.qmf` *(sub-2-bit `qmr-175-v2.qmf` withheld below quality gate)*
- [`ShamelesAbyss/LFM3-1.7B-QMF`](https://huggingface.co/ShamelesAbyss/LFM3-1.7B-QMF) (pinned commit `d75438090a85b82d4901d78edaf735e4240b1440`, LFM Open License v1.0) — `int3_hadamard.qmf`, `qmr-275.qmf`, `qmr-250.qmf` *(withholding sub-2.50 bpp loop failures)*
- [`ShamelesAbyss/LFM2.5-350M-QMF`](https://huggingface.co/ShamelesAbyss/LFM2.5-350M-QMF) (pinned commit `8c484e2181fdf6672d35e6fb9eac29034db03e6d`, LFM Open License v1.0) — `int3_hadamard.qmf`, `qmr-300.qmf`, `qmr-275.qmf`

- [`ShamelesAbyss/Mistral-Small-24B-Instruct-2501-QMF`](https://huggingface.co/ShamelesAbyss/Mistral-Small-24B-Instruct-2501-QMF) (pinned commit `dbd6acf209adff2909c5ceda7c08796234f0cf2e`, Apache-2.0) — `mistral-small-24b-qmr275.qmf`, `mistral-small-24b-qmr225.qmf`, `mistral-small-24b-int3.qmf`
- [`ShamelesAbyss/Qwen2.5-Coder-14B-Instruct-QMF`](https://huggingface.co/ShamelesAbyss/Qwen2.5-Coder-14B-Instruct-QMF) (pinned commit `97d1452b06a9c17602e221a21359f2d56d3db9e5`, Apache-2.0) — `int3.qmf`, `int2.qmf`, `qmr200.qmf`, `qwen25-14b-qmr190.qmf`, `qwen25-14b-qmr175-v2.qmf`, `qwen25-14b-qmr200-v2.qmf` *(negative ablation)*
- [`ShamelesAbyss/Qwen2.5-7B-Instruct-QMF`](https://huggingface.co/ShamelesAbyss/Qwen2.5-7B-Instruct-QMF) (pinned commit `e5280e9e3aa8fe75b9a30977b591ff25bcbe3fd0`, Apache-2.0) — `int3_hadamard.qmf`, `qmr-200.qmf`, `qmr-175.qmf` *(historical `exp-006` cliff datapoint)*

## References

[1]: https://huggingface.co/docs/huggingface_hub/en/package_reference/hf_api "Hugging Face Hub API client reference"
[2]: https://huggingface.co/.well-known/openapi.md "Hugging Face Hub OpenAPI reference"
[3]: https://huggingface.co/docs/hub/en/api "Hugging Face Hub API endpoints"
[4]: https://huggingface.co/docs/huggingface_hub/en/guides/search "Hugging Face search guide"
