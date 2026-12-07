"""Reusable Hugging Face QMF publisher and verifier for PROJECT CHIMERA (v0.9.0)."""

import argparse
import hashlib
import json
import pathlib
import shutil
import sys
from huggingface_hub import HfApi


COLLECTION_SLUG = "ShamelesAbyss/quantum-morph-laboratory-6b15f26335f8a6a66b63fa0c"


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Publish & verify a PROJECT CHIMERA QMF bundle on Hugging Face.")
    parser.add_argument("--spec-json", required=True, help="Path to JSON publish spec")
    args = parser.parse_args()

    spec = json.loads(pathlib.Path(args.spec_json).read_text(encoding="utf-8"))
    repo_id = spec["repo_id"]
    base_model = spec["base_model"]
    base_sha = spec["base_sha"]
    src_dir = pathlib.Path(spec["src_dir"])
    stage_dir = pathlib.Path(spec["stage_dir"])
    artifacts = spec["artifacts"]  # list of {"local_path": ..., "dest_name": ...}
    readme_text = spec["readme_markdown"]
    attribution_text = spec["attribution_markdown"]

    lic_src = src_dir / "LICENSE"
    if not lic_src.exists():
        raise FileNotFoundError(f"Missing upstream LICENSE at {lic_src}")
    lic_text = lic_src.read_text(encoding="utf-8", errors="replace")
    if "LFM Open License v1.0" not in lic_text:
        raise ValueError(f"Expected 'LFM Open License v1.0' in {lic_src}")

    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy verbatim upstream LICENSE and required metadata sidecars
    shutil.copy2(lic_src, stage_dir / "LICENSE")
    for sidecar in ["config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja"]:
        p = src_dir / sidecar
        if p.exists():
            shutil.copy2(p, stage_dir / sidecar)

    (stage_dir / "README.md").write_text(readme_text, encoding="utf-8", newline="\n")
    (stage_dir / "ATTRIBUTION.md").write_text(attribution_text, encoding="utf-8", newline="\n")

    # 2. Copy QMF artifacts & compute exact hashes
    artifact_records = []
    for item in artifacts:
        lp = pathlib.Path(item["local_path"])
        dest_name = item["dest_name"]
        if not lp.exists():
            raise FileNotFoundError(f"Missing artifact {lp}")
        dst = stage_dir / dest_name
        shutil.copy2(lp, dst)
        digest = sha256_file(dst)
        size_bytes = dst.stat().st_size
        artifact_records.append({
            "filename": dest_name,
            "size_bytes": size_bytes,
            "sha256": digest,
        })

    # 3. Write SHA256SUMS.txt covering all staged files (except SHA256SUMS.txt itself)
    sum_lines = []
    for p in sorted(stage_dir.iterdir(), key=lambda x: x.name):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            sum_lines.append(f"{sha256_file(p)}  {p.name}")
    (stage_dir / "SHA256SUMS.txt").write_text("\n".join(sum_lines) + "\n", encoding="utf-8", newline="\n")

    token_path = pathlib.Path.home() / ".cache" / "huggingface" / "token"
    token = token_path.read_text(encoding="utf-8").strip()
    api = HfApi(token=token)

    api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
    commit_info = api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(stage_dir),
        commit_message=spec.get("commit_message", f"Publish PROJECT CHIMERA v0.9.0 QMF artifacts for {base_model}"),
    )
    commit_oid = getattr(commit_info, "oid", None)

    # 4. Verify remote LFS SHA-256 and byte sizes against local calculations
    minfo = api.model_info(repo_id, files_metadata=True)
    remote_map = {s.rfilename: s for s in minfo.siblings}
    for rec in artifact_records:
        fn = rec["filename"]
        if fn not in remote_map:
            raise RuntimeError(f"Remote artifact missing after upload: {fn}")
        s = remote_map[fn]
        if s.lfs is None:
            raise RuntimeError(f"Expected LFS metadata for {fn}, got None")
        if s.lfs.sha256 != rec["sha256"] or s.lfs.size != rec["size_bytes"]:
            raise RuntimeError(
                f"Remote LFS verification failed for {fn}: "
                f"remote=({s.lfs.sha256}, {s.lfs.size}) != local=({rec['sha256']}, {rec['size_bytes']})"
            )
        rec["verified_remote_lfs"] = True

    for sidecar in ["LICENSE", "README.md", "ATTRIBUTION.md", "SHA256SUMS.txt", "config.json", "tokenizer.json"]:
        if sidecar not in remote_map:
            raise RuntimeError(f"Remote sidecar missing after upload: {sidecar}")

    # 5. Add repository to shared Quantum Morph Laboratory collection (idempotent check)
    col = api.get_collection(COLLECTION_SLUG)
    existing_ids = {item.item_id for item in col.items}
    if repo_id not in existing_ids:
        api.add_collection_item(
            collection_slug=COLLECTION_SLUG,
            item_id=repo_id,
            item_type="model",
            exists_ok=True,
        )

    out = {
        "repo_id": repo_id,
        "url": f"https://huggingface.co/{repo_id}",
        "pinned_commit": commit_oid or minfo.sha,
        "base_model": base_model,
        "base_revision": base_sha,
        "license": "LFM Open License v1.0",
        "collection": COLLECTION_SLUG,
        "qmf_artifacts": artifact_records,
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
