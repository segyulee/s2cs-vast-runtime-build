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
_SECRET_BASENAMES = {
    ".env",
    "credentials.json",
    "id_ed25519",
    "id_rsa",
    "secrets.json",
}
_SECRET_SUFFIXES = (".key", ".p12", ".pem", ".pfx")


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
    status = subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    if status:
        raise RuntimeError("source bundle requires a clean Git worktree")
    commit = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    tracked_paths = subprocess.run(
        ["git", "-C", str(repo), "ls-tree", "-r", "--name-only", commit],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    rejected_paths = []
    for value in tracked_paths:
        path = Path(value)
        basename = path.name.lower()
        is_env_secret = basename.startswith(".env") and basename != ".env.example"
        if basename in _SECRET_BASENAMES or basename.endswith(_SECRET_SUFFIXES) or is_env_secret:
            rejected_paths.append(value)
    if rejected_paths:
        raise RuntimeError(
            f"source commit contains {len(rejected_paths)} secret-like tracked path(s); "
            "refusing to create a bundle"
        )
    archive = staging / "source" / "scholar-search-rl.tar.zst"
    archive.parent.mkdir(parents=True, exist_ok=True)
    temporary = archive.with_suffix(".tmp")
    git_archive = subprocess.Popen(
        [
            "git",
            "-C",
            str(repo),
            "archive",
            "--format=tar",
            "--prefix=scholar-search-rl/",
            commit,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if git_archive.stdout is None:
        raise RuntimeError("failed to open git archive stream")
    with temporary.open("wb") as output:
        compressor = subprocess.Popen(
            ["zstd", "--threads=0", "-19", "--stdout"],
            stdin=git_archive.stdout,
            stdout=output,
            stderr=subprocess.PIPE,
        )
        git_archive.stdout.close()
        compressor_stderr = compressor.communicate()[1]
    git_stderr = git_archive.stderr.read() if git_archive.stderr is not None else b""
    git_return = git_archive.wait()
    if git_return != 0 or compressor.returncode != 0:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            "source archive pipeline failed: "
            f"git={git_return}, zstd={compressor.returncode}, "
            f"stderr_bytes={len(git_stderr) + len(compressor_stderr)}"
        )
    os.replace(temporary, archive)
    record = _record(archive, staging)
    record.update(
        {
            "git_commit": commit,
            "clean_source": True,
            "archive_source": "git archive of exact commit",
        }
    )
    return record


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
    if not snapshot.is_file():
        raise FileNotFoundError(f"Milvus snapshot is missing: {snapshot}")
    checksum = _fresh_checksum_sidecar(snapshot)
    if checksum is None:
        raise FileNotFoundError(f"fresh Milvus snapshot checksum is missing: {snapshot}")
    digest, checksum_path = checksum
    return {
        "path": "milvus-cold-snapshot.tar.zst",
        "source": str(snapshot),
        "bytes": snapshot.stat().st_size,
        "sha256": digest,
        "checksum_file": str(checksum_path),
        "checksum_policy": "fresh-sidecar; transfer manifest re-hashes every byte",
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

    source = _archive_source(repo, staging)
    manifest = {
        "schema_version": 1,
        "vast_offer_id": args.offer_id,
        "source_git_commit": source["git_commit"],
        "build_source_clean": source["clean_source"],
        "source": source,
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
