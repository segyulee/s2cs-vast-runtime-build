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
_METADATA_FILES = ("papers.duckdb", "edges.parquet", "papers_meta.parquet")
_CORPUS_REPOSITORY = "AlgorithmicResearchGroup/s2orc-cs-enriched"
_CORPUS_REVISION = "062f13fc37490221eac1ab6770e5adb0899819c4"
_BGE_REPOSITORY = "BAAI/bge-m3"
_BGE_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"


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


def _record_external(path: Path, logical_path: str) -> dict[str, object]:
    return {
        "path": logical_path,
        "source": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def _fresh_checksum_sidecar(path: Path) -> tuple[str, Path] | None:
    candidates = (
        Path(f"{path}.sha256"),
        path.parent.parent / "manifest" / f"{path.name}.sha256",
    )
    for checksum in candidates:
        if not checksum.is_file() or checksum.stat().st_mtime_ns < path.stat().st_mtime_ns:
            continue
        fields = checksum.read_text(encoding="utf-8").split()
        if not fields:
            continue
        digest = fields[0].lower()
        if len(digest) != 64:
            continue
        try:
            int(digest, 16)
        except ValueError:
            continue
        if len(fields) > 1 and Path(fields[-1].lstrip("*")).name != path.name:
            continue
        return digest, checksum
    return None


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
    source_files = subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "ls-files",
            "-co",
            "--exclude-standard",
            "-z",
        ],
        check=True,
        capture_output=True,
    ).stdout
    if not source_files:
        raise RuntimeError(f"Git returned no source files for archive: {repo}")
    command = [
        "tar",
        "--zstd",
        "--create",
        "--file",
        str(temporary),
        "--directory",
        str(repo),
        "--null",
        "--files-from=-",
        "--transform=s,^,scholar-search-rl/,",
    ]
    subprocess.run(command, input=source_files, check=True)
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


def _corpus_records(processed: Path) -> list[dict[str, object]]:
    records = []
    for name in _METADATA_FILES:
        path = processed / name
        if not path.is_file():
            raise FileNotFoundError(f"corpus metadata is missing: {path}")
        sidecar = _fresh_checksum_sidecar(path)
        if sidecar is None:
            records.append(_record_external(path, f"processed/{name}"))
            continue
        digest, checksum = sidecar
        records.append(
            {
                "path": f"processed/{name}",
                "source": str(path),
                "bytes": path.stat().st_size,
                "sha256": digest,
                "checksum_file": str(checksum),
            }
        )
    return records


def _snapshot_record(snapshot: Path) -> dict[str, object]:
    checksum = Path(f"{snapshot}.sha256")
    if not snapshot.is_file() or not checksum.is_file():
        raise FileNotFoundError(f"Milvus snapshot or checksum is missing: {snapshot}")
    expected = checksum.read_text(encoding="utf-8").split()[0]
    actual = sha256(snapshot)
    if actual != expected:
        raise RuntimeError(f"Milvus snapshot hash mismatch: {snapshot}")
    return {
        **_record_external(snapshot, "milvus-cold-snapshot.tar.zst"),
        "checksum_file": str(checksum),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--staging-root",
        type=Path,
        default=Path("/mnt/DATA0/segyu/s2cs-vast-staging"),
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("/shared/segyu/datasets/s3/processed"),
    )
    parser.add_argument(
        "--milvus-snapshot",
        type=Path,
        help="default: STAGING_ROOT/milvus-cold-snapshot.tar.zst",
    )
    parser.add_argument(
        "--offer-id",
        type=int,
        help="optional Vast offer selected at upload time; omit while the bundle is offer-independent",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    repo = args.repo.expanduser().resolve()
    staging = args.staging_root.expanduser().resolve()
    processed = args.processed_dir.expanduser().resolve()
    snapshot = (
        args.milvus_snapshot.expanduser().resolve()
        if args.milvus_snapshot
        else staging / "milvus-cold-snapshot.tar.zst"
    )
    staging.mkdir(parents=True, exist_ok=True)

    manifest = {
        "schema_version": 1,
        "vast_offer_id": args.offer_id,
        "source": _archive_source(repo, staging),
        "canonical_data": _copy_canonical(repo, staging),
        "models": _model_records(staging),
        "corpus": {
            "status": "preingested",
            "source": {
                "repository": _CORPUS_REPOSITORY,
                "revision": _CORPUS_REVISION,
            },
            "embedding": {
                "model": _BGE_REPOSITORY,
                "revision": _BGE_REVISION,
                "dimension": 1_024,
                "papers": {"rows": 1_117_706, "shards": 23, "learned_sparse": True},
                "chunks": {"rows": 34_091_607, "shards": 171, "learned_sparse": False},
            },
            "metadata": _corpus_records(processed),
            "milvus_snapshot": _snapshot_record(snapshot),
            "embedding_parquet_transfer_required": False,
        },
    }
    output = staging / "artifact-index.json"
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, output)
    print(output)
    print(f"prepared fixed artifacts: {sum(item['bytes'] for item in manifest['models']) / 2**30:.2f} GiB models")
    print("recorded verified metadata and pre-ingested Milvus cold snapshot")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
