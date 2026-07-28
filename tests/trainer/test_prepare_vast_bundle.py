import hashlib
from pathlib import Path

from scripts.prepare_vast_bundle import _corpus_records, _snapshot_record


def test_corpus_and_snapshot_records_are_verified(tmp_path: Path):
    processed = tmp_path / "processed"
    processed.mkdir()
    for name in ("papers.duckdb", "edges.parquet", "papers_meta.parquet"):
        (processed / name).write_bytes(name.encode())

    snapshot = tmp_path / "milvus-cold-snapshot.tar.zst"
    snapshot.write_bytes(b"cold-state")
    digest = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    Path(f"{snapshot}.sha256").write_text(
        f"{digest}  {snapshot.name}\n",
        encoding="utf-8",
    )

    metadata = _corpus_records(processed)
    assert [record["path"] for record in metadata] == [
        "processed/papers.duckdb",
        "processed/edges.parquet",
        "processed/papers_meta.parquet",
    ]
    assert _snapshot_record(snapshot)["sha256"] == digest
