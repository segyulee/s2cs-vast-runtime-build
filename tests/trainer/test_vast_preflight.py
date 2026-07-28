from pathlib import Path

import duckdb

from scripts import vast_preflight


def test_index_preflight_rejects_unindexed_rows():
    complete = vast_preflight.Report()
    vast_preflight._validate_index_progress(
        complete,
        "chunks",
        "embedding",
        10,
        {
            "total_rows": 10,
            "indexed_rows": 10,
            "pending_index_rows": 0,
            "state": "Finished",
        },
    )
    assert complete.errors == []

    incomplete = vast_preflight.Report()
    vast_preflight._validate_index_progress(
        incomplete,
        "chunks",
        "embedding",
        10,
        {
            "total_rows": 10,
            "indexed_rows": 0,
            "pending_index_rows": 10,
            "state": "Finished",
        },
    )
    assert incomplete.errors == [
        "Milvus chunks.embedding index is incomplete: state=Finished, indexed=0, pending=10"
    ]


def test_corpus_preflight_requires_exact_row_counts(tmp_path: Path, monkeypatch):
    papers_db = tmp_path / "papers.duckdb"
    connection = duckdb.connect(str(papers_db))
    connection.execute("CREATE TABLE papers_text AS SELECT * FROM range(2)")
    connection.execute("CREATE TABLE papers_sections AS SELECT * FROM range(3)")
    connection.execute("CREATE TABLE papers_meta AS SELECT * FROM range(2)")
    connection.execute("CREATE SCHEMA fts_main_papers_text")
    connection.close()

    edges = tmp_path / "edges.parquet"
    duckdb.connect().execute(
        f"COPY (SELECT 1::BIGINT AS src, 2::BIGINT AS dst) TO '{edges}' (FORMAT PARQUET)"
    )

    monkeypatch.setattr(vast_preflight, "EXPECTED_PAPER_ROWS", 2)
    monkeypatch.setattr(vast_preflight, "EXPECTED_SECTION_ROWS", 3)
    monkeypatch.setattr(vast_preflight, "EXPECTED_EDGE_ROWS", 1)
    report = vast_preflight.Report()
    vast_preflight.check_corpus_files(report, papers_db, edges)

    assert report.errors == []
    assert report.checks["papers_text_rows"] == 2
    assert report.checks["papers_sections_rows"] == 3
    assert report.checks["papers_meta_rows"] == 2
    assert report.checks["duckdb_fts_schema"] is True
    assert report.checks["edge_rows"] == 1

    monkeypatch.setattr(vast_preflight, "EXPECTED_EDGE_ROWS", 2)
    mismatch = vast_preflight.Report()
    vast_preflight.check_corpus_files(mismatch, papers_db, edges)
    assert mismatch.errors == ["edges parquet has 1 rows; expected 2"]
