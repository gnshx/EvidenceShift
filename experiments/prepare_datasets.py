#!/usr/bin/env python3
"""Download and audit HaluBench and RAGTruth raw datasets with SHA-256 manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

from evidenceshift.data.halubench import load_halubench
from evidenceshift.data.ragtruth import load_ragtruth

RAGTRUTH_BASE = "https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    with urllib.request.urlopen(url, timeout=60) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["halubench", "ragtruth"],
        choices=["halubench", "ragtruth"],
    )
    args = parser.parse_args()

    manifest = {"datasets": {}}

    if "halubench" in args.datasets:
        from huggingface_hub import hf_hub_download

        hb_dir = args.output_dir / "halubench"
        hb_dir.mkdir(parents=True, exist_ok=True)
        cached = Path(
            hf_hub_download(
                repo_id="PatronusAI/HaluBench",
                filename="data/test-00000-of-00001.parquet",
                repo_type="dataset",
            )
        )
        dest = hb_dir / "test-00000-of-00001.parquet"
        if not dest.exists():
            shutil.copy2(cached, dest)
        examples, stats = load_halubench(dest)
        manifest["datasets"]["halubench"] = {
            "file": str(dest),
            "sha256": sha256_file(dest),
            "stats": stats,
            "n_examples": len(examples),
        }
        print(f"HaluBench OK: {len(examples)} examples ({stats})")

    if "ragtruth" in args.datasets:
        rt_dir = args.output_dir / "ragtruth"
        src_dest = rt_dir / "source_info.jsonl"
        resp_dest = rt_dir / "response.jsonl"
        download_file(f"{RAGTRUTH_BASE}/source_info.jsonl", src_dest)
        download_file(f"{RAGTRUTH_BASE}/response.jsonl", resp_dest)
        examples, stats = load_ragtruth(src_dest, resp_dest)
        manifest["datasets"]["ragtruth"] = {
            "source_info_sha256": sha256_file(src_dest),
            "response_sha256": sha256_file(resp_dest),
            "stats": stats,
            "n_examples": len(examples),
        }
        print(f"RAGTruth OK: {len(examples)} examples ({stats})")

    manifest_path = args.output_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote manifest: {manifest_path}")


if __name__ == "__main__":
    main()
