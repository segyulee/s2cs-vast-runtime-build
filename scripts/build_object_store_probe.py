#!/usr/bin/env python3
"""Build a private 4 GiB object-store probe plan from the snapshot prefix."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

DEFAULT_SOURCE = Path("/mnt/DATA0/segyu/s2cs-vast-staging/milvus-cold-snapshot.tar.zst")
DEFAULT_OUTPUT = Path("/mnt/DATA0/segyu/s2cs-vast-staging/r2-probe-plan.json")
DEFAULT_TOTAL_BYTES = 4 * 1024**3
DEFAULT_PART_BYTES = 512 * 1024**2
DEFAULT_PREFIX = "s2cs/probes/texas-r2-4gib-v1"
_READ_BYTES = 8 * 1024**2


def hash_prefix_parts(path: Path, total_bytes: int, part_bytes: int) -> tuple[str, list[dict]]:
    if total_bytes <= 0 or part_bytes <= 0 or total_bytes % part_bytes:
        raise ValueError("probe sizes must be positive and total_bytes must be divisible by part_bytes")
    if not path.is_file() or path.stat().st_size < total_bytes:
        raise ValueError(f"source must contain at least {total_bytes} bytes: {path}")

    whole = hashlib.sha256()
    parts = []
    with path.open("rb") as handle:
        for index, offset in enumerate(range(0, total_bytes, part_bytes)):
            part = hashlib.sha256()
            remaining = part_bytes
            while remaining:
                chunk = handle.read(min(_READ_BYTES, remaining))
                if not chunk:
                    raise IOError(f"unexpected EOF while hashing {path}")
                whole.update(chunk)
                part.update(chunk)
                remaining -= len(chunk)
            parts.append(
                {
                    "index": index,
                    "offset": offset,
                    "bytes": part_bytes,
                    "sha256": part.hexdigest(),
                }
            )
    return whole.hexdigest(), parts


def build_probe_plan(
    source: Path,
    total_bytes: int = DEFAULT_TOTAL_BYTES,
    part_bytes: int = DEFAULT_PART_BYTES,
    prefix: str = DEFAULT_PREFIX,
) -> dict:
    source = source.expanduser().resolve()
    digest, parts = hash_prefix_parts(source, total_bytes, part_bytes)
    key_root = f"{prefix.strip('/')}/snapshot-prefix".strip("/")
    for part in parts:
        part["key"] = f"{key_root}/part-{part['index']:05d}"
    return {
        "schema_version": 1,
        "part_bytes": part_bytes,
        "prefix": prefix,
        "total_bytes": total_bytes,
        "artifacts": [
            {
                "name": "snapshot-prefix-probe",
                "source": str(source),
                "destination": "/workspace/probe/snapshot-prefix-4gib.bin",
                "mode": "file",
                "bytes": total_bytes,
                "sha256": digest,
                "source_mtime_ns": source.stat().st_mtime_ns,
                "source_verification": "first-4gib-full-stream-sha256+every-part-sha256",
                "parts": parts,
            }
        ],
        "probe_contract": {
            "connections": len(parts),
            "minimum_sustained_mib_s": 200,
            "automatic_no_go_below_mib_s": 150,
            "maximum_first_byte_seconds": 2,
        },
        "environment_policy": {
            "provider": "private-object-storage",
            "huggingface_forbidden": True,
            "contains_secrets": False,
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--total-mib", type=int, default=4096)
    parser.add_argument("--part-mib", type=int, default=512)
    parser.add_argument("--prefix", default=DEFAULT_PREFIX)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    plan = build_probe_plan(
        args.source,
        args.total_mib * 1024**2,
        args.part_mib * 1024**2,
        args.prefix,
    )
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, output)
    print(output)
    print(f"{plan['total_bytes'] / 1024**3:.1f} GiB in {len(plan['artifacts'][0]['parts'])} objects")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
