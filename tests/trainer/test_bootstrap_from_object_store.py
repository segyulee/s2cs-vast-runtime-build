import hashlib
import subprocess
from pathlib import Path

import pytest

from scripts.bootstrap_from_object_store import restore_manifest, validate_manifest


def _artifact(
    tmp_path: Path,
    name: str,
    source: Path,
    destination: Path,
    mode: str,
    part_bytes: int = 4,
):
    objects = tmp_path / "objects" / name
    objects.mkdir(parents=True)
    payload = source.read_bytes()
    parts = []
    for index, offset in enumerate(range(0, len(payload), part_bytes)):
        chunk = payload[offset : offset + part_bytes]
        part = objects / f"part-{index:05d}"
        part.write_bytes(chunk)
        parts.append(
            {
                "index": index,
                "offset": offset,
                "bytes": len(chunk),
                "sha256": hashlib.sha256(chunk).hexdigest(),
                "key": f"test/{name}/part-{index:05d}",
                "url": part.as_uri(),
            }
        )
    return {
        "name": name,
        "destination": str(destination),
        "mode": mode,
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "parts": parts,
    }


def _snapshot(tmp_path: Path) -> Path:
    state = tmp_path / "state"
    for name in ("etcd", "minio", "milvus"):
        directory = state / name
        directory.mkdir(parents=True)
        (directory / "state.txt").write_text(name, encoding="utf-8")
    archive = tmp_path / "snapshot.tar.zst"
    subprocess.run(
        [
            "tar",
            "--zstd",
            "--create",
            "--file",
            str(archive),
            "--directory",
            str(state),
            "etcd",
            "minio",
            "milvus",
        ],
        check=True,
    )
    return archive


def test_restore_manifest_streams_snapshot_and_reassembles_files(tmp_path: Path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    metadata = tmp_path / "papers.duckdb"
    metadata.write_bytes(b"metadata-content")
    manifest = {
        "schema_version": 1,
        "artifacts": [
            _artifact(
                tmp_path,
                "snapshot",
                _snapshot(tmp_path),
                workspace / "services",
                "tar_zstd",
                part_bytes=7,
            ),
            _artifact(
                tmp_path,
                "metadata",
                metadata,
                workspace / "data/processed/papers.duckdb",
                "file",
                part_bytes=4,
            ),
        ],
    }

    restore_manifest(
        manifest,
        workspace,
        workspace / ".bootstrap/parts",
        snapshot_workers=2,
        auxiliary_workers=2,
    )

    assert (workspace / "services/.initialized").is_file()
    assert (workspace / "services/etcd/state.txt").read_text(encoding="utf-8") == "etcd"
    assert (workspace / "services/minio/state.txt").read_text(encoding="utf-8") == "minio"
    assert (workspace / "services/milvus/state.txt").read_text(encoding="utf-8") == "milvus"
    assert (workspace / "data/processed/papers.duckdb").read_bytes() == b"metadata-content"

    restore_manifest(
        manifest,
        workspace,
        workspace / ".bootstrap/parts",
        snapshot_workers=2,
        auxiliary_workers=2,
    )


def test_validate_manifest_rejects_destination_escape(tmp_path: Path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = tmp_path / "source"
    source.write_bytes(b"x")
    manifest = {
        "schema_version": 1,
        "artifacts": [
            _artifact(
                tmp_path,
                "escape",
                source,
                tmp_path / "outside",
                "file",
            )
        ],
    }

    with pytest.raises(ValueError, match="escapes workspace"):
        validate_manifest(manifest, workspace)
