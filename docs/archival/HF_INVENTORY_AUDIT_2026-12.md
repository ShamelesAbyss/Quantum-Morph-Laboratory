# Hugging Face Inventory Audit — 2026-12

Read-only audit of the public `ShamelesAbyss` Hugging Face model inventory against the committed archival manifests (`experiments/*archival-manifest*.json`). Performed 2026-12-09 UTC (2026-12-08 PST) against repository baseline `v0.9.1` using only anonymous public metadata endpoints (`/api/models?author=ShamelesAbyss`, `/api/models/<repo>/tree/main?recursive=true`, `/api/collections/<slug>`, and raw card/checksum/tokenizer-config text files). **No model weights were downloaded**; SHA-256 values are the remote Git LFS object ids (`lfs.oid`), cross-checked against each repository's published checksum file. Nothing on Hugging Face was modified.

## Summary

| Metric | Historical record | Live (2026-12) | Match |
| :--- | ---: | ---: | :---: |
| Model repositories (author `ShamelesAbyss`) | 6 | 6 | Yes |
| Collection items (`quantum-morph-laboratory-6b15f26335f8a6a66b63fa0c`) | — | 6 (all six repos) | — |
| `*.qmf` artifacts | 20 | 20 | Yes |
| Total `*.qmf` bytes | 63,323,425,796 | 63,323,425,796 | Yes |
| Manifest entries matching live size + LFS SHA-256 | — | 19 / 20 before fix, 20 / 20 after | — |
| Pinned commits equal to live `main` | — | 6 / 6 | Yes |
| `base_revision` resolvable on upstream (and equal to upstream `main`) | — | 6 / 6 | Yes |

## Repositories

| Repository | `main` commit | QMF | QMF bytes | Card license | Collection |
| :--- | :--- | ---: | ---: | :--- | :---: |
| `ShamelesAbyss/Mistral-Small-24B-Instruct-2501-QMF` | `dbd6acf209adff2909c5ceda7c08796234f0cf2e` | 3 | 24,310,634,135 | `apache-2.0` | Yes |
| `ShamelesAbyss/Qwen2.5-Coder-14B-Instruct-QMF` | `97d1452b06a9c17602e221a21359f2d56d3db9e5` | 6 | 24,284,411,711 | `apache-2.0` | Yes |
| `ShamelesAbyss/Qwen2.5-7B-Instruct-QMF` | `e5280e9e3aa8fe75b9a30977b591ff25bcbe3fd0` | 3 | 6,664,912,570 | `apache-2.0` | Yes |
| `ShamelesAbyss/LFM2.5-350M-QMF` | `8c484e2181fdf6672d35e6fb9eac29034db03e6d` | 3 | 399,048,252 | `other` / `lfm1.0` → `LICENSE` | Yes |
| `ShamelesAbyss/LFM3-1.7B-QMF` | `d75438090a85b82d4901d78edaf735e4240b1440` | 3 | 1,838,875,284 | `other` / `lfm1.0` → `LICENSE` | Yes |
| `ShamelesAbyss/LFM2.5-8B-A1B-QMF` | `6bfa3583dabd864df17c8feb2c72a6f474312707` | 2 | 5,825,543,844 | `other` / `lfm1.0` → `LICENSE` | Yes |

## QMF artifacts (live LFS metadata)

| Repository | Revision | File | Bytes | LFS SHA-256 |
| :--- | :--- | :--- | ---: | :--- |
| `ShamelesAbyss/Mistral-Small-24B-Instruct-2501-QMF` | `dbd6acf209ad` | `mistral-small-24b-int3.qmf` | 9577896449 | `cde0cd178108e8af17ea919e4b6c30c0181112428c63c2776e8663e445be130a` |
| `ShamelesAbyss/Mistral-Small-24B-Instruct-2501-QMF` | `dbd6acf209ad` | `mistral-small-24b-qmr225.qmf` | 6629728780 | `e6b9f547c77625b67d3271fc45e1492d1b57b24bfffa887079f037b741bef79f` |
| `ShamelesAbyss/Mistral-Small-24B-Instruct-2501-QMF` | `dbd6acf209ad` | `mistral-small-24b-qmr275.qmf` | 8103008906 | `12494de5a59333f30f4219513c201fa4b56ce1fbc119d2a4769f76d85a27407b` |
| `ShamelesAbyss/Qwen2.5-Coder-14B-Instruct-QMF` | `97d1452b06a9` | `int2.qmf` | 4157361402 | `8b583c51208b88d4951dc805ee603e113ca9cccf0e6e84332d3ae49a50071171` |
| `ShamelesAbyss/Qwen2.5-Coder-14B-Instruct-QMF` | `97d1452b06a9` | `int3.qmf` | 6003510569 | `181e5c6afa8cf1af9399b44212b9d8bc1e4be6e2c6a278d88616fed5e475a5c3` |
| `ShamelesAbyss/Qwen2.5-Coder-14B-Instruct-QMF` | `97d1452b06a9` | `qmr200.qmf` | 3692505269 | `5bd92f17d64d6085181ef3ace2af7e0078a0f494e73c63e4af678f963c2b2cd1` |
| `ShamelesAbyss/Qwen2.5-Coder-14B-Instruct-QMF` | `97d1452b06a9` | `qwen25-14b-qmr175-v2.qmf` | 3230839644 | `d44efbd8b3fcd34f56c53547f041e57ce9250750884e5f6a78b76bc925130517` |
| `ShamelesAbyss/Qwen2.5-Coder-14B-Instruct-QMF` | `97d1452b06a9` | `qwen25-14b-qmr190.qmf` | 3507740623 | `74a889ee286282301246a25cbd86d9bd2cbbf0aaa9572a789af376c3e8ead33f` |
| `ShamelesAbyss/Qwen2.5-Coder-14B-Instruct-QMF` | `97d1452b06a9` | `qwen25-14b-qmr200-v2.qmf` | 3692454204 | `8d01f8646fd1d00eb63654ba648729c6068b556793768c82d5091298ed829780` |
| `ShamelesAbyss/Qwen2.5-7B-Instruct-QMF` | `e5280e9e3aa8` | `int3_hadamard.qmf` | 3095137370 | `15d42f7b69442a83e666f09e16023c53c7c82d93ac51e1eeb104c6ebfb77a26e` |
| `ShamelesAbyss/Qwen2.5-7B-Instruct-QMF` | `e5280e9e3aa8` | `qmr-175.qmf` | 1665902309 | `2b07754cd7875012df5224ca1def8b67b7121b32cc0836906b66362119947ce0` |
| `ShamelesAbyss/Qwen2.5-7B-Instruct-QMF` | `e5280e9e3aa8` | `qmr-200.qmf` | 1903872891 | `dbcf864a66736c5aae97b85f78eaab59c9d30d6b91b57b41f6b90c1e138594a1` |
| `ShamelesAbyss/LFM2.5-350M-QMF` | `8c484e2181fd` | `int3_hadamard.qmf` | 144286004 | `2c5289d650e24c6977641500d725a62083997bab6ec9d6d075ba7703bd96d82d` |
| `ShamelesAbyss/LFM2.5-350M-QMF` | `8c484e2181fd` | `qmr-275.qmf` | 121847897 | `6123e4b5a836e506240c04d51e5672c9eaf1e45133225d05e68fb3dd0ce2b644` |
| `ShamelesAbyss/LFM2.5-350M-QMF` | `8c484e2181fd` | `qmr-300.qmf` | 132914351 | `261b3e6b35a6638da34b54a1429054a44c04994c43b5ea40c7041e9b21a65c19` |
| `ShamelesAbyss/LFM3-1.7B-QMF` | `d75438090a85` | `int3_hadamard.qmf` | 704368568 | `4e080c75d377e15f3dced4bbe41f229ad9d8f2b1e357598c180e0af51767e1a8` |
| `ShamelesAbyss/LFM3-1.7B-QMF` | `d75438090a85` | `qmr-250.qmf` | 540240386 | `22caa5962b0ba72915c25669cbbcb52d01f521d275e5cfb3f94ca0f9b762d335` |
| `ShamelesAbyss/LFM3-1.7B-QMF` | `d75438090a85` | `qmr-275.qmf` | 594266330 | `76087ff4eddb28a4e8b095f26d44a85fa262c5981062cc3220b29fa1ac89bdd3` |
| `ShamelesAbyss/LFM2.5-8B-A1B-QMF` | `6bfa3583dabd` | `int3_hadamard.qmf` | 3443965550 | `9c548035390bc02865402662cb8494ba9658a782f2493d704203c22df319da9f` |
| `ShamelesAbyss/LFM2.5-8B-A1B-QMF` | `6bfa3583dabd` | `qmr-225.qmf` | 2381578294 | `34dd4d284fa8e94777020f831365b3dd5a4a0538dda6c40db57c346b0fa7a0dd` |

All 20 LFS SHA-256 values above equal the corresponding lines of each repository's own `SHA256SUMS` / `SHA256SUMS.txt`, and every LFS size equals the Git tree size.

## Sidecar files

| Repository | config | tokenizer.json | tokenizer_config | generation_config | Chat template | LICENSE | ATTRIBUTION | Card | Checksums |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| Mistral-Small-24B-Instruct-2501-QMF | Yes | Yes | Yes | **No** | **None found** | Yes | Yes | Yes | `SHA256SUMS` (CRLF) |
| Qwen2.5-Coder-14B-Instruct-QMF | Yes | Yes | Yes | Yes | In `tokenizer_config.json` | Yes | Yes | Yes | `SHA256SUMS` (CRLF) |
| Qwen2.5-7B-Instruct-QMF | Yes | Yes | Yes | Yes | In `tokenizer_config.json` | Yes | Yes | Yes | `SHA256SUMS` (CRLF) |
| LFM2.5-350M-QMF | Yes | Yes | Yes | Yes | `chat_template.jinja` | Yes | Yes | Yes | `SHA256SUMS.txt` |
| LFM3-1.7B-QMF | Yes | Yes | Yes | Yes | `chat_template.jinja` | Yes | Yes | Yes | `SHA256SUMS.txt` |
| LFM2.5-8B-A1B-QMF | Yes | Yes | Yes | Yes | `chat_template.jinja` | Yes | Yes | Yes | `SHA256SUMS.txt` |

The `sidecars` list recorded in `cleanslate-archival-manifest.json` (three Apache-2.0 repositories) matches the live tree exactly (names and sizes). Each live `README.md` hash equals its entry in the repository checksum file.

## Discrepancies and corrections

| # | Location | Field | Old (committed) | New (authoritative remote) | Evidence |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `experiments/chimera-archival-manifest.json` | `ShamelesAbyss/LFM2.5-350M-QMF` → `qmr-300.qmf` `sha256` | `261b3e6b35a6638da34b54a44c04994c43b5ea40c7041e9b21a65c19` (56 hex) | `261b3e6b35a6638da34b54a1429054a44c04994c43b5ea40c7041e9b21a65c19` (64 hex) | LFS `oid` at `8c484e21…` and the repo's `SHA256SUMS.txt` agree; the old value is the correct digest with the 8 characters `1429054a` dropped after the first 23. |
| 2 | `docs/CHIMERA_LEDGER.md` (LFM2.5-350M table) | same digest | same 56-hex value | same 64-hex value | Same as #1. |

No other discrepancy was found: all other 19 manifest artifacts (size and SHA-256), all six `pinned_commit` values, all six `base_revision` values, the cleanslate sidecar inventory, and every 64-hex QMF digest quoted in `docs/`, `experiments/*.toml` and `crates/qml-serve/src/hub.rs` match live metadata. README size labels (MiB/GiB) are consistent with the exact byte counts.

## Gaps reported (not changed)

Hugging Face was not modified; these are recommendations for the repository owner.

1. **Mistral-Small-24B-Instruct-2501-QMF** ships no `generation_config.json` and no chat template (no `chat_template.jinja`, and `tokenizer_config.json` has no `chat_template` key).
2. **Base-model relation:** the three Apache-2.0 cards omit `base_model_relation: quantized`, so Hugging Face auto-tags them `base_model:finetune:<upstream>`. The three LFM cards set it correctly (`base_model:quantized:…`).
3. **Card metadata completeness:** only `LFM2.5-8B-A1B-QMF` declares `pipeline_tag` and `base_model_revision`; no card declares `library_name`. The upstream revision is recorded in the manifests but not in five of the six cards.
4. **Checksum file convention** differs: `SHA256SUMS` with CRLF line endings (TITAN/CLEANSLATE repos) versus `SHA256SUMS.txt` (CHIMERA repos). Both verify, but tooling must strip `\r`.
5. **Manifest schema drift:** `chimera-archival-manifest.json` has no `sidecars` inventory and no `collection.items`; `cleanslate-archival-manifest.json` has no `version`. Neither manifest records totals. `cleanslate`'s `collection.items` is a dated snapshot of three items (collection now has six).
6. **Policy note:** `Qwen2.5-Coder-14B-Instruct-QMF` publishes `int2.qmf` alongside `int3.qmf`, predating the single-`INT3`-baseline policy in `AGENTS.md`; reported for owner awareness only.
7. **Local filesystem paths:** 21 committed files under `experiments/` and `docs/` (mostly raw benchmark records in `experiments/chimera-v0.9.0/benchmarks/`) contain Windows drive-letter absolute paths in fields such as `qmf_path`. They were left untouched as raw records; consider redacting in a dedicated, owner-approved change.

## Automated validation

### GENESIS remediation — 2026-12-10

The original audit above is a historical snapshot. Owner-authorized GENESIS
remediation has now published metadata-only revisions to all six repositories.
Anonymous pinned readback verified every changed file against its local SHA-256;
all 20 prior QMF sizes and authoritative LFS SHA-256 digests remain unchanged.
Exact before/after commits and per-file evidence are recorded in
[`archive-refinement-verification.json`](../../experiments/genesis/archive-refinement-verification.json).

All six cards now declare quantized relation, pinned base revision and text
generation pipeline. Mistral now includes the original `generation_config.json`
and `chat_template.jinja` from upstream revision
`8f4e4ef338fcc155464a42e15580e27a3bc91dd9`, verified against upstream Git objects.
Every archive has `RECOVERY_GENESIS.md` and canonical LF `SHA256SUMS.txt`;
historical checksum filenames remain as matching aliases. Existing licenses,
attribution and all weights are retained. Original cards/sidecars are preserved
privately and through immutable Hub history. Missing memorials were added;
existing memorial wording was retained with the required final section heading.
Registry-oriented `qml pull`/`qml run` examples were replaced by explicit local-file
recovery commands; the registry commands remain supported. No generic Transformers/GGUF library compatibility is implied;
an unsupported Hub `library_name` was not invented.

Fifteen CHIMERA benchmark JSON files now replace only their three local artifact,
configuration and tokenizer paths with portable archive-root labels. A reversible
byte comparison verified that every other byte, including all raw outputs and
numeric measurements, is unchanged. Original files are preserved privately and
in Git history; per-file old/new SHA-256 evidence is in
[`historical-path-redactions.json`](../../experiments/genesis/historical-path-redactions.json).
This is a focused privacy correction, not a rewrite of scientific results.
Historical documentation, immutable release notes and older operational records
outside these fifteen benchmark files have not been broadly rewritten; any
remaining machine paths there are a disclosed limitation.

Current archival manifests now pin the verified metadata-refined commits and
retain each previous pinned commit. They include schema version, complete root
sidecar inventories with sizes/SHA-256, and per-repository/manifest QMF totals.
Original snapshots and all scientific measurements remain in Git history; every
QMF artifact record is unchanged. Each manifest's collection list covers its own
repositories, with the full six-repository inventory recorded separately, avoiding
duplicate entries across manifests. No historical INT2 artifact was deleted.

### Existing offline manifest validation

`crates/qml-format/tests/archival_manifests.rs` (`cargo test -p qml-format --test archival_manifests`) parses every `experiments/*archival-manifest*.json` offline and fails on: non-64-lowercase-hex `sha256`; duplicate `(repo, file)` entries (within or across manifests) and duplicate repositories/sidecars; missing or zero `size_bytes`; missing `repo_id`, `pinned_commit` or `license`; `pinned_commit`/`base_revision` not 40 lowercase hex; `url` not matching `repo_id`; path-like artifact names; files listed as both published and withheld; collection items not in the manifest; and recorded `totals` (`qmf_count`/`qmf_bytes`, manifest- or repository-level) that disagree with the computed sums. A synthetic regression test pins the exact former 56-character value. The test is structural; it cannot prove digests match remote objects, which requires a live audit like this one.
