#!/usr/bin/env python3
"""Download and checksum the immutable model snapshots used on Vast.ai."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import snapshot_download

_MANIFEST_NAME = ".s2cs-model-manifest.json"


@dataclass(frozen=True)
class ModelSnapshot:
    role: str
    repo_id: str
    revision: str
    directory: str


MODELS = (
    ModelSnapshot(
        role="trainer",
        repo_id="Qwen/Qwen3-4B-Thinking-2507",
        revision="768f209d9ea81521153ed38c47d515654e938aea",
        directory="Qwen3-4B-Thinking-2507-768f209d",
    ),
    ModelSnapshot(
        role="embedder",
        repo_id="BAAI/bge-m3",
        revision="5617a9f61b028005a4858fdac845db406aefb181",
        directory="bge-m3-5617a9f6",
    ),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(target: Path, model: ModelSnapshot) -> dict[str, object]:
    files = []
    total_bytes = 0
    for path in sorted(item for item in target.rglob("*") if item.is_file() and item.name != _MANIFEST_NAME):
        size = path.stat().st_size
        total_bytes += size
        files.append(
            {
                "path": path.relative_to(target).as_posix(),
                "bytes": size,
                "sha256": _sha256(path),
            }
        )
    return {
        "schema_version": 1,
        "role": model.role,
        "repo_id": model.repo_id,
        "revision": model.revision,
        "directory": model.directory,
        "total_bytes": total_bytes,
        "files": files,
    }


def verify_manifest(target: Path) -> list[str]:
    manifest_path = target / _MANIFEST_NAME
    if not manifest_path.is_file():
        return [f"manifest missing: {manifest_path}"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors = []
    for item in manifest.get("files", []):
        path = target / item["path"]
        if not path.is_file():
            errors.append(f"missing: {path}")
        elif path.stat().st_size != item["bytes"]:
            errors.append(f"size mismatch: {path}")
        elif _sha256(path) != item["sha256"]:
            errors.append(f"hash mismatch: {path}")
    return errors


def _write_manifest(target: Path, manifest: dict[str, object]) -> None:
    output = target / _MANIFEST_NAME
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, output)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/mnt/DATA0/segyu/s2cs-vast-staging/models"),
    )
    parser.add_argument(
        "--only",
        action="append",
        choices=[model.role for model in MODELS],
        help="download only this role; repeat to select more than one",
    )
    parser.add_argument("--verify-only", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    selected = [model for model in MODELS if not args.only or model.role in args.only]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    failed = False
    for model in selected:
        target = args.output_dir / model.directory
        if not args.verify_only:
            print(f"downloading {model.repo_id}@{model.revision} -> {target}", flush=True)
            snapshot_download(
                repo_id=model.repo_id,
                revision=model.revision,
                local_dir=target,
            )
            manifest = build_manifest(target, model)
            _write_manifest(target, manifest)
            print(
                f"checksummed {len(manifest['files'])} files ({manifest['total_bytes'] / 2**30:.2f} GiB)",
                flush=True,
            )
        errors = verify_manifest(target)
        if errors:
            failed = True
            print(f"{model.role}: FAILED", flush=True)
            for error in errors:
                print(f"  - {error}", flush=True)
        else:
            print(f"{model.role}: verified", flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
