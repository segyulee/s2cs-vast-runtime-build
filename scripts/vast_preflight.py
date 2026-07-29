#!/usr/bin/env python3
"""Fail-fast validation for a selected Vast training hardware profile."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

EXPECTED_PAPER_ROWS = 1_117_706
EXPECTED_SECTION_ROWS = 28_813_299
EXPECTED_CHUNK_ROWS = 34_091_607
EXPECTED_EDGE_ROWS = 752_801
PLANNED_WORKSPACE_GB = 700
MIN_WORKSPACE_GIB = 640
MIN_FREE_WORKSPACE_GIB = 80
FORBIDDEN_PRODUCTION_EMBED_ENV = (
    "OPENROUTER_API_KEY",
    "S2CS_EMBED_OPENAI_URL",
    "S2CS_EMBED_OPENAI_MODEL",
    "S2CS_EMBED_OPENAI_KEY",
)


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    gpu_count: int
    gpu_name_fragment: str
    min_gpu_memory_gib: float
    min_logical_cpus: int
    min_ram_gib: float


HARDWARE_PROFILES = {
    "8x5090": HardwareProfile(
        name="8x5090",
        gpu_count=8,
        gpu_name_fragment="5090",
        min_gpu_memory_gib=29,
        min_logical_cpus=128,
        min_ram_gib=700,
    ),
    "4xpro6000": HardwareProfile(
        name="4xpro6000",
        gpu_count=4,
        gpu_name_fragment="PRO 6000",
        min_gpu_memory_gib=90,
        min_logical_cpus=128,
        min_ram_gib=480,
    ),
}


@dataclass
class Report:
    checks: dict[str, object] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def require(self, condition: bool, message: str) -> None:
        if not condition:
            self.errors.append(message)


def check_production_environment(
    report: Report,
    environ: dict[str, str] | os._Environ[str] | None = None,
) -> None:
    values = os.environ if environ is None else environ
    present = [key for key in FORBIDDEN_PRODUCTION_EMBED_ENV if values.get(key)]
    report.checks["forbidden_openrouter_embedding_env_present"] = present
    for key in present:
        report.errors.append(f"{key} is forbidden for production local BGE-M3 retrieval")


def _ram_gib() -> float:
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("MemTotal:"):
            return int(line.split()[1]) / 1024**2
    return 0.0


def _gpu_inventory() -> list[dict[str, object]]:
    output = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,pci.bus_id",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    gpus = []
    for line in output.splitlines():
        index, name, memory_mib, bus_id = [value.strip() for value in line.split(",", 3)]
        gpus.append(
            {
                "index": int(index),
                "name": name,
                "memory_gib": int(memory_mib) / 1024,
                "pci_bus_id": bus_id,
            }
        )
    return gpus


def check_host(
    report: Report,
    workspace: Path,
    profile: HardwareProfile = HARDWARE_PROFILES["8x5090"],
) -> None:
    report.checks["hardware_profile"] = profile.name
    report.checks["cpu_logical"] = os.cpu_count() or 0
    report.checks["ram_gib"] = round(_ram_gib(), 1)
    report.require(
        (os.cpu_count() or 0) >= profile.min_logical_cpus,
        f"host has fewer than {profile.min_logical_cpus} logical CPUs",
    )
    report.require(
        _ram_gib() >= profile.min_ram_gib,
        f"host has less than {profile.min_ram_gib:g} GiB RAM",
    )

    if not workspace.is_dir():
        report.errors.append(f"workspace does not exist: {workspace}")
    else:
        usage = shutil.disk_usage(workspace)
        report.checks["workspace"] = {
            "path": str(workspace),
            "total_gib": round(usage.total / 2**30, 1),
            "used_gib": round(usage.used / 2**30, 1),
            "free_gib": round(usage.free / 2**30, 1),
        }
        report.require(
            usage.total / 2**30 >= MIN_WORKSPACE_GIB,
            f"workspace volume is smaller than the planned {PLANNED_WORKSPACE_GB} GB allocation",
        )
        report.require(
            usage.free / 2**30 >= MIN_FREE_WORKSPACE_GIB,
            f"workspace has less than {MIN_FREE_WORKSPACE_GIB} GiB free; do not start training",
        )

    shm = Path("/dev/shm")
    shm_gib = shutil.disk_usage(shm).total / 2**30 if shm.is_dir() else 0.0
    report.checks["shm_gib"] = round(shm_gib, 1)
    report.require(shm_gib >= 32, "/dev/shm is smaller than 32 GiB")

    try:
        gpus = _gpu_inventory()
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        report.errors.append(f"nvidia-smi failed: {exc}")
        return
    report.checks["gpus"] = gpus
    report.require(
        len(gpus) == profile.gpu_count,
        f"expected {profile.gpu_count} visible GPUs, found {len(gpus)}",
    )
    report.require(
        all(profile.gpu_name_fragment in str(gpu["name"]).upper() for gpu in gpus),
        f"not every visible GPU matches {profile.gpu_name_fragment}",
    )
    report.require(
        all(float(gpu["memory_gib"]) >= profile.min_gpu_memory_gib for gpu in gpus),
        f"a GPU has less than {profile.min_gpu_memory_gib:g} GiB VRAM",
    )
    report.require(len({gpu["pci_bus_id"] for gpu in gpus}) == len(gpus), "GPU PCI bus IDs are not unique")


def _json_request(url: str, payload: dict | None = None, timeout: float = 120) -> dict:
    body = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"} if body is not None else {},
        method="POST" if body is not None else "GET",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def _validate_index_progress(
    report: Report,
    collection_name: str,
    field_name: str,
    expected_entities: int,
    progress: dict[str, object],
) -> None:
    total_rows = int(progress.get("total_rows", -1))
    indexed_rows = int(progress.get("indexed_rows", -1))
    pending_rows = int(progress.get("pending_index_rows", -1))
    state = str(progress.get("state", ""))
    report.require(
        total_rows == expected_entities,
        f"Milvus {collection_name}.{field_name} index covers {total_rows:,} rows; "
        f"expected {expected_entities:,}",
    )
    report.require(
        indexed_rows == expected_entities and pending_rows == 0 and state == "Finished",
        f"Milvus {collection_name}.{field_name} index is incomplete: "
        f"state={state}, indexed={indexed_rows:,}, pending={pending_rows:,}",
    )


def check_fixed_artifacts(report: Report, repo: Path, models: Path) -> None:
    from s2cs.trainer.qwen3_lora_8x5090 import _CANONICAL_PARQUET, _check_canonical_data

    canonical_errors = _check_canonical_data(repo, repo / _CANONICAL_PARQUET)
    report.errors.extend(canonical_errors)
    report.checks["canonical_data"] = "ok" if not canonical_errors else "failed"

    from scripts.prefetch_vast_models import MODELS, verify_manifest

    model_results = {}
    for model in MODELS:
        target = models / model.directory
        errors = verify_manifest(target)
        model_results[model.role] = "ok" if not errors else errors
        report.errors.extend(errors)
    report.checks["models"] = model_results


def check_services(report: Report, embed_url: str, milvus_uri: str) -> None:
    try:
        health = _json_request(f"{embed_url.rstrip('/')}/health", timeout=10)
        report.checks["embed_health"] = health
        report.require(health.get("status") == "ok", "BGE-M3 health response is not ok")
        encoded = _json_request(
            f"{embed_url.rstrip('/')}/encode",
            {"texts": ["scientific literature retrieval"], "return_sparse": True},
        )
        report.require(len(encoded.get("dense", [[]])[0]) == 1024, "BGE-M3 dense vector dimension is not 1024")
        report.require(bool(encoded.get("sparse", [{}])[0]), "BGE-M3 learned-sparse vector is empty")
        report.checks["embed_probe"] = {
            "dense_dim": len(encoded.get("dense", [[]])[0]),
            "sparse_terms": len(encoded.get("sparse", [{}])[0]),
        }
    except Exception as exc:
        report.errors.append(f"BGE-M3 service check failed: {type(exc).__name__}: {exc}")

    try:
        from pymilvus import Collection, utility

        from s2cs.env.milvus_client import CHUNKS_COLLECTION, PAPERS_COLLECTION, MilvusEndpoint, connect

        connect(MilvusEndpoint(uri=milvus_uri))
        collections = set(utility.list_collections())
        report.require(PAPERS_COLLECTION in collections, "Milvus papers collection is missing")
        report.require(CHUNKS_COLLECTION in collections, "Milvus chunks collection is missing")
        details = {}
        expected = {
            PAPERS_COLLECTION: (
                EXPECTED_PAPER_ROWS,
                {
                    "embedding": {
                        "index_type": "HNSW",
                        "metric_type": "IP",
                        "params": {"M": 32, "efConstruction": 256},
                    },
                    "sparse_embedding": {
                        "index_type": "SPARSE_INVERTED_INDEX",
                        "metric_type": "IP",
                        "params": {},
                    },
                },
            ),
            CHUNKS_COLLECTION: (
                EXPECTED_CHUNK_ROWS,
                {
                    "embedding": {
                        "index_type": "HNSW",
                        "metric_type": "IP",
                        "params": {"M": 32, "efConstruction": 256},
                    },
                },
            ),
        }
        for name, (expected_entities, expected_indexes) in expected.items():
            if name not in collections:
                continue
            collection = Collection(name)
            actual_indexes = {index.field_name: index.params for index in collection.indexes}
            details[name] = {
                "entities": collection.num_entities,
                "indexes": actual_indexes,
                "index_progress": {},
            }
            report.require(
                collection.num_entities == expected_entities,
                f"Milvus {name} entity count is {collection.num_entities:,}; expected {expected_entities:,}",
            )
            report.require(
                set(actual_indexes) == set(expected_indexes),
                f"Milvus {name} index fields are {sorted(actual_indexes)}; "
                f"expected {sorted(expected_indexes)}",
            )
            for field, contract in expected_indexes.items():
                if field not in actual_indexes:
                    continue
                actual = actual_indexes[field]
                report.require(
                    actual.get("index_type") == contract["index_type"],
                    f"Milvus {name}.{field} index type is {actual.get('index_type')}; "
                    f"expected {contract['index_type']}",
                )
                report.require(
                    actual.get("metric_type") == contract["metric_type"],
                    f"Milvus {name}.{field} metric is {actual.get('metric_type')}; "
                    f"expected {contract['metric_type']}",
                )
                actual_params = actual.get("params", {})
                for key, value in contract["params"].items():
                    report.require(
                        int(actual_params.get(key, -1)) == value,
                        f"Milvus {name}.{field} {key} is {actual_params.get(key)}; expected {value}",
                    )
                index = next(index for index in collection.indexes if index.field_name == field)
                progress = utility.index_building_progress(name, index_name=index.index_name)
                details[name]["index_progress"][field] = progress
                _validate_index_progress(report, name, field, expected_entities, progress)
            collection.load()
        report.checks["milvus"] = details
    except Exception as exc:
        report.errors.append(f"Milvus check failed: {type(exc).__name__}: {exc}")


def check_judge_proxy(report: Report, health_url: str) -> None:
    try:
        parsed = urllib.parse.urlsplit(health_url)
        report.require(
            parsed.scheme == "http"
            and parsed.hostname == "127.0.0.1"
            and parsed.port == 8010
            and parsed.path == "/health",
            "judge credential proxy health URL must be http://127.0.0.1:8010/health",
        )
        health = _json_request(health_url, timeout=10)
        report.checks["judge_proxy_health"] = health
        report.require(health.get("status") == "ok", "judge credential proxy health response is not ok")
    except Exception as exc:
        report.errors.append(f"judge credential proxy check failed: {type(exc).__name__}")


def check_corpus_files(report: Report, papers_db: Path, edges: Path) -> None:
    files_present = True
    for name, path in (("papers_db", papers_db), ("edges", edges)):
        report.checks[name] = str(path)
        report.require(path.is_file(), f"{name} is missing: {path}")
        files_present = files_present and path.is_file()
    if not files_present:
        return
    try:
        import duckdb

        connection = duckdb.connect(str(papers_db), read_only=True)
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema='main'"
            ).fetchall()
        }
        report.checks["duckdb_tables"] = sorted(tables)
        report.require(
            {"papers_text", "papers_sections", "papers_meta"} <= tables,
            "papers DuckDB lacks one of papers_text/papers_sections/papers_meta",
        )
        if "papers_text" in tables:
            paper_rows = connection.execute("SELECT COUNT(*) FROM papers_text").fetchone()[0]
            report.checks["papers_text_rows"] = paper_rows
            report.require(
                paper_rows == EXPECTED_PAPER_ROWS,
                f"papers_text has {paper_rows:,} rows; expected {EXPECTED_PAPER_ROWS:,}",
            )
        if "papers_sections" in tables:
            section_rows = connection.execute("SELECT COUNT(*) FROM papers_sections").fetchone()[0]
            report.checks["papers_sections_rows"] = section_rows
            report.require(
                section_rows == EXPECTED_SECTION_ROWS,
                f"papers_sections has {section_rows:,} rows; expected {EXPECTED_SECTION_ROWS:,}",
            )
        if "papers_meta" in tables:
            meta_rows = connection.execute("SELECT COUNT(*) FROM papers_meta").fetchone()[0]
            report.checks["papers_meta_rows"] = meta_rows
            report.require(
                meta_rows == EXPECTED_PAPER_ROWS,
                f"papers_meta has {meta_rows:,} rows; expected {EXPECTED_PAPER_ROWS:,}",
            )
        schemas = {
            row[0]
            for row in connection.execute(
                "SELECT schema_name FROM information_schema.schemata"
            ).fetchall()
        }
        report.checks["duckdb_fts_schema"] = "fts_main_papers_text" in schemas
        report.require(
            "fts_main_papers_text" in schemas,
            "papers DuckDB lacks the papers_text FTS index schema",
        )
        edge_connection = duckdb.connect()
        edge_schema = edge_connection.execute(f"DESCRIBE SELECT * FROM read_parquet('{edges}')").fetchall()
        edge_columns = {row[0] for row in edge_schema}
        report.checks["edge_columns"] = sorted(edge_columns)
        report.require({"src", "dst"} <= edge_columns, "edges parquet lacks src/dst columns")
        edge_rows = edge_connection.execute(f"SELECT COUNT(*) FROM read_parquet('{edges}')").fetchone()[0]
        report.checks["edge_rows"] = edge_rows
        report.require(
            edge_rows == EXPECTED_EDGE_ROWS,
            f"edges parquet has {edge_rows:,} rows; expected {EXPECTED_EDGE_ROWS:,}",
        )
    except Exception as exc:
        report.errors.append(f"corpus schema check failed: {type(exc).__name__}: {exc}")


def smoke_tools(report: Report) -> None:
    try:
        from s2cs.env import build_tools

        tools = build_tools()
        papers = tools.search_papers("retrieval augmented generation", limit=3)
        snippets = tools.search_snippets("retrieval augmented generation", limit=3)
        report.require(bool(papers), "search_papers returned no results")
        report.require(bool(snippets), "search_snippets returned no results")
        probes = {
            "search_papers": papers,
            "search_snippets": snippets,
            "submit_answer": tools.submit_answer("preflight smoke test"),
        }
        if papers:
            paper_id = papers[0].corpus_id
            probes.update(
                {
                    "paper_info": tools.paper_info(paper_id),
                    "read_paper": tools.read_paper(paper_id, limit=5),
                    "find_in_paper": tools.find_in_paper(paper_id, "the", max_hits=1),
                    "list_references": tools.list_references(paper_id, limit=3),
                    "list_citations": tools.list_citations(paper_id, limit=3),
                    "find_similar": tools.find_similar(paper_id, limit=3),
                }
            )
        report.checks["tool_smoke"] = {name: type(value).__name__ for name, value in probes.items()}
        report.require(
            set(probes) == set(tools.keys()),
            f"tool smoke covered {sorted(probes)}; expected all nine tools {sorted(tools.keys())}",
        )
    except Exception as exc:
        report.errors.append(f"tool smoke test failed: {type(exc).__name__}: {exc}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hardware-profile",
        choices=sorted(HARDWARE_PROFILES),
        default="8x5090",
    )
    parser.add_argument("--workspace", type=Path, default=Path("/workspace"))
    parser.add_argument("--repo", type=Path, default=Path("/workspace/scholar-search-rl"))
    parser.add_argument("--models", type=Path, default=Path("/workspace/models"))
    parser.add_argument("--papers-db", type=Path, default=Path("/workspace/data/processed/papers.duckdb"))
    parser.add_argument("--edges", type=Path, default=Path("/workspace/data/processed/edges.parquet"))
    parser.add_argument("--embed-url", default="http://127.0.0.1:8000")
    parser.add_argument("--milvus-uri", default="http://127.0.0.1:19530")
    parser.add_argument("--judge-proxy-health-url", default="http://127.0.0.1:8010/health")
    parser.add_argument("--hardware-only", action="store_true")
    parser.add_argument("--smoke-tools", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    report = Report()
    check_production_environment(report)
    check_host(report, args.workspace, HARDWARE_PROFILES[args.hardware_profile])
    if not args.hardware_only:
        check_fixed_artifacts(report, args.repo, args.models)
        check_corpus_files(report, args.papers_db, args.edges)
        check_services(report, args.embed_url, args.milvus_uri)
        check_judge_proxy(report, args.judge_proxy_health_url)
        if args.smoke_tools and not report.errors:
            smoke_tools(report)
    print(json.dumps({"ok": not report.errors, **report.__dict__}, ensure_ascii=False, indent=2, default=str))
    return int(bool(report.errors))


if __name__ == "__main__":
    _ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(_ROOT))
    sys.path.insert(0, str(_ROOT / "src"))
    raise SystemExit(main())
