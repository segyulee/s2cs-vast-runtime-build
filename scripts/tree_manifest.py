#!/usr/bin/env python3
"""Create or verify a SHA-256 manifest for a directory tree."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def iter_files(root: Path, manifest: Path):
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        if path == manifest or path.name.endswith((".tmp", ".partial")):
            continue
        yield path


def create(root: Path, manifest: Path, required: list[str]) -> None:
    for relative in required:
        if not (root / relative).exists():
            raise FileNotFoundError(f"required artifact is missing: {root / relative}")
    files = []
    total_bytes = 0
    for index, path in enumerate(iter_files(root, manifest), 1):
        size = path.stat().st_size
        total_bytes += size
        files.append(
            {
                "path": path.relative_to(root).as_posix(),
                "bytes": size,
                "sha256": sha256(path),
            }
        )
        if index % 100 == 0:
            print(f"checksummed {index} files", flush=True)
    payload = {
        "schema_version": 1,
        "root_name": root.name,
        "total_bytes": total_bytes,
        "files": files,
    }
    manifest.parent.mkdir(parents=True, exist_ok=True)
    temporary = manifest.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, manifest)
    print(f"manifested {len(files)} files ({total_bytes / 2**30:.2f} GiB): {manifest}")


def verify(root: Path, manifest: Path, exact: bool) -> list[str]:
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    expected = {item["path"]: item for item in payload["files"]}
    errors = []
    for relative, item in expected.items():
        path = root / relative
        if not path.is_file():
            errors.append(f"missing: {relative}")
        elif path.stat().st_size != item["bytes"]:
            errors.append(f"size mismatch: {relative}")
        elif sha256(path) != item["sha256"]:
            errors.append(f"hash mismatch: {relative}")
    if exact:
        actual = {path.relative_to(root).as_posix() for path in iter_files(root, manifest)}
        for relative in sorted(actual - set(expected)):
            errors.append(f"unexpected: {relative}")
    return errors


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    create_parser = subparsers.add_parser("create")
    create_parser.add_argument("root", type=Path)
    create_parser.add_argument("--manifest", type=Path)
    create_parser.add_argument("--require", action="append", default=[])

    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("root", type=Path)
    verify_parser.add_argument("--manifest", type=Path)
    verify_parser.add_argument("--exact", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    root = args.root.expanduser().resolve()
    manifest = (args.manifest or root / ".s2cs-tree-manifest.json").expanduser().resolve()
    if args.command == "create":
        create(root, manifest, args.require)
        return 0
    errors = verify(root, manifest, args.exact)
    if errors:
        for error in errors:
            print(error)
        return 1
    print(f"verified {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
