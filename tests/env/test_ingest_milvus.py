from pathlib import Path

import pyarrow as pa
import pytest

from s2cs.env.etl import ingest_milvus
from s2cs.env.etl.ingest_milvus import IngestMilvusArgs, _ingest_chunks, _stage_shards


class _FakeMinio:
    def __init__(self):
        self.uploads: list[tuple[str, str, str]] = []
        self.objects: list[str] = []

    def fput_object(self, bucket: str, path: str, local: str) -> None:
        assert Path(local).is_file()
        self.uploads.append((bucket, path, local))

    def list_objects(self, bucket: str, prefix: str, recursive: bool):
        assert recursive is True
        return [
            type("Object", (), {"object_name": path})()
            for path in self.objects
            if path.startswith(prefix)
        ]


def test_stage_shards_is_parallel_safe_and_preserves_input_order(tmp_path: Path):
    shards = [tmp_path / f"shard_{index}.parquet" for index in range(4)]
    args = IngestMilvusArgs(stage_dir=tmp_path / "stage", stage_workers=2)
    minio = _FakeMinio()

    paths = _stage_shards(
        shards,
        "chunks",
        lambda shard: pa.table({"value": [shard.name]}),
        args,
        minio,
    )

    assert paths == [f"s2cs/chunks/{shard.name}" for shard in shards]
    assert len(minio.uploads) == len(shards)
    assert list((tmp_path / "stage").rglob("*.parquet")) == []


def test_stage_shards_reuses_completed_minio_objects(tmp_path: Path):
    shards = [tmp_path / f"shard_{index}.parquet" for index in range(3)]
    args = IngestMilvusArgs(
        stage_dir=tmp_path / "stage",
        s3_prefix="resume-test",
        stage_workers=2,
    )
    minio = _FakeMinio()
    minio.objects = ["resume-test/chunks/shard_1.parquet"]

    paths = _stage_shards(
        shards,
        "chunks",
        lambda shard: pa.table({"value": [shard.name]}),
        args,
        minio,
    )

    assert paths == [f"resume-test/chunks/{shard.name}" for shard in shards]
    assert sorted(path for _, path, _ in minio.uploads) == [
        "resume-test/chunks/shard_0.parquet",
        "resume-test/chunks/shard_2.parquet",
    ]


@pytest.mark.parametrize("entities", [1, 99])
def test_chunk_ingest_rejects_partial_collection(monkeypatch, entities: int):
    monkeypatch.setattr(ingest_milvus, "EXPECTED_CHUNK_ROWS", 100)
    collection = type("Collection", (), {"num_entities": entities})()

    with pytest.raises(RuntimeError, match="chunks collection is partial"):
        _ingest_chunks(collection, IngestMilvusArgs(), _FakeMinio())


def test_chunk_ingest_skips_only_exact_complete_collection(monkeypatch):
    monkeypatch.setattr(ingest_milvus, "EXPECTED_CHUNK_ROWS", 100)
    collection = type("Collection", (), {"num_entities": 100})()

    _ingest_chunks(collection, IngestMilvusArgs(), _FakeMinio())
