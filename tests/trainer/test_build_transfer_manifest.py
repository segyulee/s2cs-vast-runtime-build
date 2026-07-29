import hashlib
from pathlib import Path

import pytest

from scripts.build_transfer_manifest import (
    ArtifactSpec,
    build_artifact,
    hash_file_parts,
    hash_file_parts_parallel,
)


def test_hash_file_parts_tracks_offsets_sizes_and_hashes(tmp_path: Path):
    source = tmp_path / "artifact.bin"
    source.write_bytes(b"abcdefghij")

    digest, parts = hash_file_parts(source, part_bytes=4)

    assert digest == hashlib.sha256(b"abcdefghij").hexdigest()
    assert [(part["offset"], part["bytes"]) for part in parts] == [(0, 4), (4, 4), (8, 2)]
    assert [part["sha256"] for part in parts] == [
        hashlib.sha256(b"abcd").hexdigest(),
        hashlib.sha256(b"efgh").hexdigest(),
        hashlib.sha256(b"ij").hexdigest(),
    ]
    assert hash_file_parts_parallel(source, part_bytes=4, workers=2) == parts


def test_build_artifact_adds_stable_object_keys(tmp_path: Path):
    source = tmp_path / "artifact.bin"
    source.write_bytes(b"abcdefghij")
    spec = ArtifactSpec(
        name="snapshot",
        source=source,
        destination="/workspace/services",
        mode="tar_zstd",
    )

    artifact = build_artifact(spec, "runs/run-1", part_bytes=4)

    assert artifact["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert [part["key"] for part in artifact["parts"]] == [
        "runs/run-1/snapshot/part-00000",
        "runs/run-1/snapshot/part-00001",
        "runs/run-1/snapshot/part-00002",
    ]


def test_build_artifact_rejects_wrong_authoritative_hash(tmp_path: Path):
    source = tmp_path / "artifact.bin"
    source.write_bytes(b"content")
    spec = ArtifactSpec(
        name="metadata",
        source=source,
        destination="/workspace/data/metadata",
        expected_sha256="0" * 64,
    )

    with pytest.raises(RuntimeError, match="artifact hash mismatch"):
        build_artifact(spec, "runs/run-1", part_bytes=4)


def test_build_artifact_accepts_fresh_authoritative_sidecar(tmp_path: Path):
    source = tmp_path / "artifact.bin"
    source.write_bytes(b"abcdefghij")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    sidecar = tmp_path / "artifact.bin.sha256"
    sidecar.write_text(f"{digest}  {source.name}\n", encoding="utf-8")
    spec = ArtifactSpec(
        name="metadata",
        source=source,
        destination="/workspace/data/metadata",
        expected_sha256=digest,
        checksum_sidecar=sidecar,
    )

    artifact = build_artifact(spec, "runs/run-1", part_bytes=4, hash_workers=2)

    assert artifact["sha256"] == digest
    assert artifact["source_verification"] == "fresh-authoritative-sidecar+every-part-sha256"
