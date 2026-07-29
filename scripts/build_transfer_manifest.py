#!/usr/bin/env python3
"""Create a 4 GiB, per-part SHA-256 transfer plan without copying source files."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PART_BYTES = 4 * 1024**3
SNAPSHOT_SHA256 = "7a8020113c9542cd978d47a55c88ffaa08017febb6b5ccf2d6e431018927d0cd"
PAPERS_DB_SHA256 = "713f3d45d8707268f0814a096aed60baefe689e8b0d49080d0885dee81e45a58"


@dataclass(frozen=True)
class ArtifactSpec:
    name: str
    source: Path
    destination: str
    mode: str = "file"
    expected_sha256: str | None = None
    checksum_sidecar: Path | None = None


def hash_file_parts(path: Path, part_bytes: int = DEFAULT_PART_BYTES) -> tuple[str, list[dict[str, object]]]:
    if part_bytes <= 0:
        raise ValueError("part_bytes must be positive")
    whole = hashlib.sha256()
    parts = []
    offset = 0
    with path.open("rb") as handle:
        while offset < path.stat().st_size:
            remaining = min(part_bytes, path.stat().st_size - offset)
            digest = hashlib.sha256()
            consumed = 0
            while consumed < remaining:
                chunk = handle.read(min(8 * 1024**2, remaining - consumed))
                if not chunk:
                    raise IOError(f"unexpected EOF while hashing {path}")
                digest.update(chunk)
                whole.update(chunk)
                consumed += len(chunk)
            parts.append(
                {
                    "index": len(parts),
                    "offset": offset,
                    "bytes": remaining,
                    "sha256": digest.hexdigest(),
                }
            )
            offset += remaining
    if not parts:
        parts.append(
            {
                "index": 0,
                "offset": 0,
                "bytes": 0,
                "sha256": hashlib.sha256(b"").hexdigest(),
            }
        )
    return whole.hexdigest(), parts


def _hash_part(path: Path, index: int, offset: int, size: int) -> dict[str, object]:
    digest = hashlib.sha256()
    consumed = 0
    with path.open("rb") as handle:
        handle.seek(offset)
        while consumed < size:
            chunk = handle.read(min(8 * 1024**2, size - consumed))
            if not chunk:
                raise IOError(f"unexpected EOF while hashing {path} part {index}")
            digest.update(chunk)
            consumed += len(chunk)
    return {
        "index": index,
        "offset": offset,
        "bytes": size,
        "sha256": digest.hexdigest(),
    }


def hash_file_parts_parallel(
    path: Path,
    part_bytes: int = DEFAULT_PART_BYTES,
    workers: int = 8,
) -> list[dict[str, object]]:
    """Hash independent transfer parts concurrently while reading every byte once."""
    if part_bytes <= 0 or workers <= 0:
        raise ValueError("part_bytes and workers must be positive")
    size = path.stat().st_size
    jobs = [
        (index, offset, min(part_bytes, size - offset))
        for index, offset in enumerate(range(0, size, part_bytes))
    ]
    if not jobs:
        return [_hash_part(path, 0, 0, 0)]
    with ThreadPoolExecutor(max_workers=min(workers, len(jobs))) as executor:
        return list(executor.map(lambda args: _hash_part(path, *args), jobs))


def _verified_sidecar(path: Path, sidecar: Path, expected_sha256: str) -> str:
    if not sidecar.is_file() or sidecar.stat().st_mtime_ns < path.stat().st_mtime_ns:
        raise RuntimeError(f"fresh checksum sidecar is required for parallel hashing: {sidecar}")
    fields = sidecar.read_text(encoding="utf-8").split()
    digest = fields[0].lower() if fields else ""
    if digest != expected_sha256:
        raise RuntimeError(f"checksum sidecar differs from authoritative SHA-256: {sidecar}")
    if len(fields) > 1 and Path(fields[-1].lstrip("*")).name != path.name:
        raise RuntimeError(f"checksum sidecar names a different file: {sidecar}")
    return digest


def build_artifact(
    spec: ArtifactSpec,
    prefix: str,
    part_bytes: int = DEFAULT_PART_BYTES,
    hash_workers: int = 8,
) -> dict[str, object]:
    source = spec.source.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"artifact source is missing: {source}")
    if spec.checksum_sidecar is not None:
        if spec.expected_sha256 is None:
            raise ValueError(f"checksum sidecar requires expected_sha256: {spec.name}")
        digest = _verified_sidecar(
            source,
            spec.checksum_sidecar.expanduser().resolve(),
            spec.expected_sha256,
        )
        parts = hash_file_parts_parallel(source, part_bytes, hash_workers)
        verification = "fresh-authoritative-sidecar+every-part-sha256"
    else:
        digest, parts = hash_file_parts(source, part_bytes)
        verification = "full-stream-sha256+every-part-sha256"
    if spec.expected_sha256 and digest != spec.expected_sha256:
        raise RuntimeError(f"artifact hash mismatch for {source}: {digest}")
    key_root = f"{prefix.strip('/')}/{spec.name}".strip("/")
    for part in parts:
        part["key"] = f"{key_root}/part-{int(part['index']):05d}"
    return {
        "name": spec.name,
        "source": str(source),
        "destination": spec.destination,
        "mode": spec.mode,
        "bytes": source.stat().st_size,
        "sha256": digest,
        "source_mtime_ns": source.stat().st_mtime_ns,
        "source_verification": verification,
        "parts": parts,
    }


def _model_specs(staging: Path) -> list[ArtifactSpec]:
    specs = []
    for directory in ("Qwen3-4B-Thinking-2507-768f209d", "bge-m3-5617a9f6"):
        root = staging / "models" / directory
        manifest = root / ".s2cs-model-manifest.json"
        if not manifest.is_file():
            raise FileNotFoundError(f"model manifest is missing: {manifest}")
        model_manifest = json.loads(manifest.read_text(encoding="utf-8"))
        expected = {item["path"]: item["sha256"] for item in model_manifest["files"]}
        expected[manifest.name] = hashlib.sha256(manifest.read_bytes()).hexdigest()
        for relative, digest in sorted(expected.items()):
            source = root / relative
            logical = f"models/{directory}/{relative}"
            specs.append(
                ArtifactSpec(
                    name=logical.replace("/", "__"),
                    source=source,
                    destination=f"/workspace/{logical}",
                    expected_sha256=digest,
                )
            )
    return specs


def default_specs(
    staging: Path,
    processed: Path,
    repo: Path,
    *,
    source_sha256: str | None = None,
) -> list[ArtifactSpec]:
    specs = [
        ArtifactSpec(
            name="milvus-cold-snapshot",
            source=staging / "milvus-cold-snapshot.tar.zst",
            destination="/workspace/services",
            mode="tar_zstd",
            expected_sha256=SNAPSHOT_SHA256,
            checksum_sidecar=Path(f"{staging / 'milvus-cold-snapshot.tar.zst'}.sha256"),
        ),
        ArtifactSpec(
            name="papers-duckdb",
            source=processed / "papers.duckdb",
            destination="/workspace/data/processed/papers.duckdb",
            expected_sha256=PAPERS_DB_SHA256,
            checksum_sidecar=processed.parent / "manifest/papers.duckdb.sha256",
        ),
        ArtifactSpec(
            name="edges-parquet",
            source=processed / "edges.parquet",
            destination="/workspace/data/processed/edges.parquet",
        ),
        ArtifactSpec(
            name="papers-meta-parquet",
            source=processed / "papers_meta.parquet",
            destination="/workspace/data/processed/papers_meta.parquet",
        ),
        ArtifactSpec(
            name="canonical-jsonl",
            source=repo / "data/qa/trainer_value4k_band.jsonl",
            destination="/workspace/data/qa/trainer_value4k_band.jsonl",
        ),
        ArtifactSpec(
            name="canonical-parquet",
            source=repo / "data/trajectories/verl/value4k_band17.parquet",
            destination="/workspace/data/trajectories/verl/value4k_band17.parquet",
        ),
        ArtifactSpec(
            name="source-bundle",
            source=staging / "source/scholar-search-rl.tar.zst",
            destination="/workspace/artifacts/scholar-search-rl.tar.zst",
            expected_sha256=source_sha256,
        ),
    ]
    return specs + _model_specs(staging)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--staging-root", type=Path, default=Path("/mnt/DATA0/segyu/s2cs-vast-staging"))
    parser.add_argument("--processed-dir", type=Path, default=Path("/shared/segyu/datasets/s3/processed"))
    parser.add_argument("--part-gib", type=int, choices=(4, 8, 16), default=4)
    parser.add_argument("--hash-workers", type=int, default=8)
    parser.add_argument("--prefix", default="s2cs/value4k-noseal-4xpro6000-v1")
    parser.add_argument("--output", type=Path)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    repo = args.repo.expanduser().resolve()
    staging = args.staging_root.expanduser().resolve()
    processed = args.processed_dir.expanduser().resolve()
    artifact_index_path = staging / "artifact-index.json"
    if not artifact_index_path.is_file():
        raise FileNotFoundError(f"artifact index is missing: {artifact_index_path}")
    artifact_index = json.loads(artifact_index_path.read_text(encoding="utf-8"))
    source_contract = artifact_index.get("source", {})
    if (
        artifact_index.get("build_source_clean") is not True
        or not artifact_index.get("source_git_commit")
        or source_contract.get("git_commit") != artifact_index.get("source_git_commit")
        or source_contract.get("clean_source") is not True
        or not source_contract.get("sha256")
    ):
        raise RuntimeError("artifact index does not describe one clean source commit")
    part_bytes = args.part_gib * 1024**3
    artifacts = [
        build_artifact(spec, args.prefix, part_bytes, args.hash_workers)
        for spec in default_specs(
            staging,
            processed,
            repo,
            source_sha256=source_contract["sha256"],
        )
    ]
    manifest = {
        "schema_version": 1,
        "source_git_commit": artifact_index["source_git_commit"],
        "build_source_clean": True,
        "part_bytes": part_bytes,
        "prefix": args.prefix,
        "artifacts": artifacts,
        "total_bytes": sum(int(artifact["bytes"]) for artifact in artifacts),
        "environment_policy": {
            "provider": "private-object-storage",
            "huggingface_forbidden": True,
            "contains_secrets": False,
        },
    }
    output = (args.output or staging / "transfer-plan-4gib.json").expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, output)
    print(output)
    print(f"{manifest['total_bytes'] / 10**9:.1f} GB in {sum(len(a['parts']) for a in artifacts)} objects")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
