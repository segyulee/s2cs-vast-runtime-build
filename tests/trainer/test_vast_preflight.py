from pathlib import Path
from types import SimpleNamespace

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


def test_four_pro6000_hardware_profile_accepts_target_offer_shape(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(vast_preflight.os, "cpu_count", lambda: 128)
    monkeypatch.setattr(vast_preflight, "_ram_gib", lambda: 503.7)
    monkeypatch.setattr(
        vast_preflight.shutil,
        "disk_usage",
        lambda _path: SimpleNamespace(total=700 * 10**9, used=100 * 10**9, free=600 * 10**9),
    )
    monkeypatch.setattr(
        vast_preflight,
        "_gpu_inventory",
        lambda: [
            {
                "index": index,
                "name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
                "memory_gib": 95.6,
                "pci_bus_id": f"0000:{index:02x}:00.0",
            }
            for index in range(4)
        ],
    )
    report = vast_preflight.Report()

    vast_preflight.check_host(
        report,
        tmp_path,
        vast_preflight.HARDWARE_PROFILES["4xpro6000"],
    )

    assert report.errors == []
    assert report.checks["hardware_profile"] == "4xpro6000"


def test_four_pro6000_hardware_profile_rejects_48gb_gpu(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(vast_preflight.os, "cpu_count", lambda: 128)
    monkeypatch.setattr(vast_preflight, "_ram_gib", lambda: 503.7)
    monkeypatch.setattr(
        vast_preflight.shutil,
        "disk_usage",
        lambda _path: SimpleNamespace(total=700 * 10**9, used=100 * 10**9, free=600 * 10**9),
    )
    monkeypatch.setattr(
        vast_preflight,
        "_gpu_inventory",
        lambda: [
            {
                "index": index,
                "name": "NVIDIA RTX 6000 Ada",
                "memory_gib": 47.9,
                "pci_bus_id": f"0000:{index:02x}:00.0",
            }
            for index in range(4)
        ],
    )
    report = vast_preflight.Report()

    vast_preflight.check_host(
        report,
        tmp_path,
        vast_preflight.HARDWARE_PROFILES["4xpro6000"],
    )

    assert any("matches PRO 6000" in error for error in report.errors)
    assert any("less than 90 GiB VRAM" in error for error in report.errors)


def test_production_preflight_rejects_openrouter_embedding_environment():
    report = vast_preflight.Report()

    vast_preflight.check_production_environment(
        report,
        {
            "S2CS_EMBED_URL": "http://127.0.0.1:8000",
            "S2CS_EMBED_OPENAI_URL": "https://openrouter.ai/api/v1",
        },
    )

    assert report.checks["forbidden_openrouter_embedding_env_present"] == [
        "S2CS_EMBED_OPENAI_URL"
    ]
    assert report.errors == [
        "S2CS_EMBED_OPENAI_URL is forbidden for production local BGE-M3 retrieval"
    ]
