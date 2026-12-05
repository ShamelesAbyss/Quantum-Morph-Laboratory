# Q-Synapse Hugging Face discovery

**Status:** Implemented in the current unreleased v0.7.0 development tree; focused offline tests and a metadata-only public API smoke test passed on 2026-12-04. This is discovery and provenance metadata only. It does not download or execute model weights.

## API contract and safety boundary

Q-Synapse sends a user-entered repository/model text query to the public Hugging Face `GET /api/models` endpoint. The request is bounded to 20 results in the desktop UI, sorts by downloads, and explicitly expands `sha`, `downloads`, `likes`, `gated`, `pipeline_tag`, and `lastModified`. Hugging Face documents the corresponding model-list search, filter, sort, limit, and expansion fields in its current Hub client reference [1]. The Hub API index points to the live OpenAPI contract [2].

Search results are summaries, not a file listing. Before showing repository contents, Q-Synapse requires the result's full 40-hex commit SHA and requests repository metadata at that exact revision. It rejects a response whose resolved SHA differs from the requested commit. The pinned metadata includes filenames, sizes and available LFS SHA-256 values. Gated repositories remain unavailable to the current public-only downloader; string access modes are treated conservatively as gated. API response bytes and repository file count are bounded.

No weights are fetched during search or inspection. The UI permits selection only of a safe root-level `.qmf` filename, then reuses the existing explicit download action, LFS SHA-256 validation, bounded sidecar checks, QMF reader admission and staged no-overwrite publication. Nested files remain visible in inventory but are not offered to the current importer. A QMF without a verifiable LFS identity cannot be treated as verified input.

## Live metadata-only check

On 2026-12-04, a public request using `search=Qwen2.5-Coder`, `limit=3`, `sort=downloads`, and repeated `expand` fields returned three model records with populated IDs, immutable SHAs, download/like counts, gating values and text-generation tags. For example, the response included `Qwen/Qwen2.5-Coder-14B-Instruct` at SHA `aedcc2d42b622764e023cf882b6652e646b95671`; this is only a record of the live search response, not an inference or newly downloaded artifact.

The opt-in test `qml-serve::hub::tests::live_public_model_search_and_pinned_file_inventory_smoke` passed 1/1 in 0.37 seconds. It searched three public results, checked that at least one immutable SHA was present, then inspected the existing QML repository at pinned revision `5a21fc1da6a7ce45eee47c6c87fa20c7b94bd765` and confirmed `qmr200.qmf` in the file inventory. The test downloads no model data. Default offline unit tests separately cover query bounds, expanded SHA parameters, conservative gated-field parsing and safe filename selection.

## Limits

Search is public, identifier-text search rather than semantic discovery. The current UI shows up to 20 results sorted by downloads, and the importer accepts only safe root-level `.qmf` files with verifiable LFS hashes and supported Q-Core sidecars. Gated/private repositories, authentication, pagination, alternate Hub endpoints, general artifact downloads and nested-QMF import are not implemented.

## References

[1]: https://huggingface.co/docs/huggingface_hub/en/package_reference/hf_api "Hugging Face Hub API client reference"
[2]: https://huggingface.co/.well-known/openapi.md "Hugging Face Hub OpenAPI reference"
[3]: https://huggingface.co/docs/hub/en/api "Hugging Face Hub API endpoints"
[4]: https://huggingface.co/docs/huggingface_hub/en/guides/search "Hugging Face search guide"
