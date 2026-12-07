"""Resilient multi-stream 4 MiB streaming downloader for pinned Hugging Face repos (no hf-xet)."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import pathlib
import sys
import threading
import time
import urllib.request
from huggingface_hub import HfApi

_LOG_LOCK = threading.Lock()


def _log(msg: str) -> None:
    with _LOG_LOCK:
        print(msg, flush=True)


def download_file(url: str, dst: pathlib.Path, expected_size: int | None, token: str | None) -> None:
    if dst.exists() and expected_size is not None and dst.stat().st_size == expected_size:
        print(f"[skip] {dst.name} ({expected_size} B exact match)", flush=True)
        return

    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    max_attempts = 5
    for attempt in range(1, max_attempts + 1):
        try:
            existing = part.stat().st_size if part.exists() else 0
            headers = {"User-Agent": "qml-chimera-downloader/0.9.0"}
            if token:
                headers["Authorization"] = f"Bearer {token}"
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"

            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as resp:
                status = getattr(resp, "status", 200)
                if status == 200 and existing > 0:
                    existing = 0
                    mode = "wb"
                elif status == 206:
                    mode = "ab"
                else:
                    mode = "wb"

                written = existing
                t0 = time.time()
                last_log = t0
                with open(part, mode) as f:
                    while True:
                        chunk = resp.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                        written += len(chunk)
                        now = time.time()
                        if now - last_log >= 15.0:
                            elapsed = max(now - t0, 1e-3)
                            mb_s = (written - existing) / (1024 * 1024) / elapsed
                            pct = (100.0 * written / expected_size) if expected_size else 0.0
                            _log(
                                f"  {dst.name}: {written / (1024**3):.2f} / {(expected_size or 0) / (1024**3):.2f} GiB ({pct:.1f}%) @ {mb_s:.1f} MiB/s",
                            )
                            last_log = now

            actual = part.stat().st_size
            if expected_size is not None and actual != expected_size:
                raise RuntimeError(f"Size mismatch for {dst.name}: got {actual}, expected {expected_size}")
            os.replace(part, dst)
            _log(f"[done] {dst.name} ({actual} B)")
            return
        except Exception as exc:
            _log(f"[warn] attempt {attempt}/{max_attempts} failed for {dst.name}: {exc}")
            if attempt == max_attempts:
                raise
            time.sleep(3 * attempt)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--dest-dir", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--include-ext", nargs="*", default=[".safetensors", ".json", ".jinja", "LICENSE", "README.md"])
    args = parser.parse_args()

    token_path = pathlib.Path.home() / ".cache" / "huggingface" / "token"
    token = token_path.read_text(encoding="utf-8").strip() if token_path.exists() else None
    api = HfApi(token=token)
    info = api.model_info(args.repo, revision=args.revision, files_metadata=True)
    dest = pathlib.Path(args.dest_dir)
    dest.mkdir(parents=True, exist_ok=True)

    targets = []
    for s in info.siblings:
        rf = s.rfilename
        if "/" in rf:
            continue
        if rf in ("LICENSE", "README.md") or any(rf.endswith(ext) for ext in (".safetensors", ".json", ".jinja")):
            targets.append((rf, s.size))

    # Metadata first, shards in sorted order
    targets.sort(key=lambda x: (x[0].endswith(".safetensors"), x[0]))
    total_bytes = sum(sz or 0 for _, sz in targets)
    _log(f"Downloading {len(targets)} files ({total_bytes / (1024**3):.3f} GiB) from {args.repo}@{args.revision} with workers={args.workers}")

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {
            pool.submit(
                download_file,
                f"https://huggingface.co/{args.repo}/resolve/{args.revision}/{rf}",
                dest / rf,
                sz,
                token,
            ): rf
            for rf, sz in targets
        }
        for fut in as_completed(futs):
            fut.result()

    manifest = {
        "repo": args.repo,
        "revision": args.revision,
        "files": [{"filename": rf, "size_bytes": sz} for rf, sz in targets],
        "total_bytes": total_bytes,
    }
    (dest / "_download_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("ALL FILES DOWNLOADED AND SIZE-VERIFIED", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
