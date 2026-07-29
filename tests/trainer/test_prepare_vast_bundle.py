import hashlib
import subprocess
from pathlib import Path

import pytest

from scripts.prepare_vast_bundle import (
    _BGE_REVISION,
    _CORPUS_REVISION,
    _archive_source,
    _corpus_records,
    _snapshot_record,
    build_parser,
)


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
    snapshot_record = _snapshot_record(snapshot)
    assert snapshot_record["sha256"] == digest
    assert snapshot_record["checksum_policy"] == "fresh-sidecar; transfer manifest re-hashes every byte"


def test_corpus_record_reuses_a_fresh_checksum_sidecar(tmp_path: Path):
    processed = tmp_path / "processed"
    processed.mkdir()
    for name in ("papers.duckdb", "edges.parquet", "papers_meta.parquet"):
        (processed / name).write_bytes(name.encode())
    manifest = tmp_path / "manifest"
    manifest.mkdir()
    papers = processed / "papers.duckdb"
    digest = hashlib.sha256(papers.read_bytes()).hexdigest()
    sidecar = manifest / "papers.duckdb.sha256"
    sidecar.write_text(f"{digest}  {papers}\n", encoding="utf-8")

    records = _corpus_records(processed)

    assert records[0]["sha256"] == digest
    assert records[0]["checksum_file"] == str(sidecar)
    assert "checksum_file" not in records[1]


def test_bundle_is_offer_independent_until_an_offer_is_selected():
    parser = build_parser()

    assert parser.parse_args([]).offer_id is None
    assert parser.parse_args(["--offer-id", "45460795"]).offer_id == 45_460_795
    assert _CORPUS_REVISION == "062f13fc37490221eac1ab6770e5adb0899819c4"
    assert _BGE_REVISION == "5617a9f61b028005a4858fdac845db406aefb181"


def test_source_archive_requires_clean_commit_and_contains_exact_git_tree(tmp_path: Path):
    repo = tmp_path / "repo"
    staging = tmp_path / "staging"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / ".gitignore").write_text("data/\n.env.*\n!.env.example\n", encoding="utf-8")
    (repo / "tracked.py").write_text("tracked\n", encoding="utf-8")
    (repo / "new.py").write_text("new\n", encoding="utf-8")
    (repo / ".env.example").write_text("SAFE=\n", encoding="utf-8")
    (repo / ".env.secret").write_text("SECRET=value\n", encoding="utf-8")
    (repo / "credentials.json").write_text('{"secret": true}\n', encoding="utf-8")
    (repo / "signing.pem").write_text("private\n", encoding="utf-8")
    (repo / "data").mkdir()
    (repo / "data" / "private.jsonl").write_text("private\n", encoding="utf-8")
    subprocess.run(
        ["git", "-C", str(repo), "add", ".gitignore", "tracked.py", ".env.example"],
        check=True,
    )
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qm",
            "source",
        ],
        check=True,
    )

    with pytest.raises(RuntimeError, match="clean Git worktree"):
        _archive_source(repo, staging)

    (repo / "new.py").unlink()
    (repo / "credentials.json").unlink()
    (repo / "signing.pem").unlink()
    record = _archive_source(repo, staging)

    archive = staging / record["path"]
    listing = subprocess.run(
        ["tar", "--zstd", "--list", "--file", str(archive)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    assert sorted(listing) == [
        "scholar-search-rl/",
        "scholar-search-rl/.env.example",
        "scholar-search-rl/.gitignore",
        "scholar-search-rl/tracked.py",
    ]
    assert record["clean_source"] is True
    assert record["git_commit"] == subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
