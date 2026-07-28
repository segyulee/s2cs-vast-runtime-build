#!/usr/bin/env python3
"""Build a checksummed, transfer-ready bundle before starting Vast billing."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

_CANONICAL = {
    "qa/trainer_value4k_band.jsonl": "4f73bb307c8bf6c47953c5a39caa4aa60243c0b24376db9249260031fb02deb0",
    "trajectories/verl/value4k_band17.parquet": "c716e9434eac18596ce87c90f09aeaa75d4160d29e29096043675fe380b2b46b",
}
_MODEL_DIRS = (
    "Qwen3-4B-Thinking-2507-768f209d",
    "bge-m3-5617a9f6",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _record(path: Path, relative_to: Path) -> dict[str, object]:
    return {
        "path": path.relative_to(relative_to).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def _copy_canonical(repo: Path, staging: Path) -> list[dict[str, object]]:
    records = []
    for relative, expected_hash in _CANONICAL.items():
        source = repo / "data" / relative
        if not source.is_file():
            raise FileNotFoundError(f"canonical data is missing: {source}")
        actual_hash = sha256(source)
        if actual_hash != expected_hash:
            raise RuntimeError(f"canonical data hash mismatch: {source}")
        target = staging / "data" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        records.append(_record(target, staging))
    return records


def _archive_source(repo: Path, staging: Path) -> dict[str, object]:
    archive = staging / "source" / "scholar-search-rl.tar.zst"
    archive.parent.mkdir(parents=True, exist_ok=True)
    temporary = archive.with_suffix(".tmp")
    command = [
        "tar",
        "--zstd",
        "--create",
        "--file",
        str(temporary),
        "--directory",
        str(repo.parent),
        "--exclude=scholar-search-rl/.git",
        "--exclude=scholar-search-rl/.env",
        "--exclude=scholar-search-rl/.venv",
        "--exclude=scholar-search-rl/data",
        "--exclude=scholar-search-rl/checkpoints",
        "--exclude=scholar-search-rl/logs",
        "--exclude=scholar-search-rl/src/s2cs/trainer/vendor",
        "--exclude=__pycache__",
        "--exclude=*.pyc",
        "scholar-search-rl",
    ]
    subprocess.run(command, check=True)
    os.replace(temporary, archive)
    return _record(archive, staging)


def _model_records(staging: Path) -> list[dict[str, object]]:
    records = []
    for directory in _MODEL_DIRS:
        model_root = staging / "models" / directory
        manifest = model_root / ".s2cs-model-manifest.json"
        if not manifest.is_file():
            raise FileNotFoundError(f"model manifest is missing: {manifest}")
        data = json.loads(manifest.read_text(encoding="utf-8"))
        for item in data["files"]:
            path = model_root / item["path"]
            if not path.is_file() or path.stat().st_size != item["bytes"]:
                raise RuntimeError(f"model artifact is missing or truncated: {path}")
            if sha256(path) != item["sha256"]:
                raise RuntimeError(f"model artifact hash mismatch: {path}")
        records.append(
            {
                "path": model_root.relative_to(staging).as_posix(),
                "manifest": manifest.relative_to(staging).as_posix(),
                "manifest_sha256": sha256(manifest),
                "bytes": data["total_bytes"],
                "revision": data["revision"],
                "files": len(data["files"]),
            }
        )
    return records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--staging-root",
        type=Path,
        default=Path("/mnt/DATA0/segyu/s2cs-vast-staging"),
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    repo = args.repo.expanduser().resolve()
    staging = args.staging_root.expanduser().resolve()
    staging.mkdir(parents=True, exist_ok=True)

    manifest = {
        "schema_version": 1,
        "vast_offer_id": 45_028_032,
        "source": _archive_source(repo, staging),
        "canonical_data": _copy_canonical(repo, staging),
        "models": _model_records(staging),
        "corpus": {
            "status": "external_pending",
            "required": [
                "processed/papers.duckdb",
                "processed/edges.parquet",
                "processed/papers_meta.parquet",
                "processed/embeddings_paper/",
                "processed/embeddings_chunk/",
            ],
        },
    }
    output = staging / "artifact-index.json"
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, output)
    print(output)
    print(f"prepared fixed artifacts: {sum(item['bytes'] for item in manifest['models']) / 2**30:.2f} GiB models")
    print("corpus paths remain pending until the laboratory embedding job finishes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
