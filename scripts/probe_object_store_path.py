#!/usr/bin/env python3
"""Measure a presigned object-store path from a disposable Vast instance."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.bootstrap_from_object_store import download_part


def first_byte_seconds(url: str) -> float:
    request = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    started = time.monotonic()
    with urllib.request.urlopen(request, timeout=30) as response:
        if len(response.read(1)) != 1:
            raise IOError("first-byte probe returned no data")
    return time.monotonic() - started


def benchmark_disk(staging: Path, size_mib: int = 4096) -> float:
    if shutil.which("fio") is None:
        raise RuntimeError("fio is required for the Vast disk probe")
    target = staging / "fio-probe.bin"
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        completed = subprocess.run(
            [
                "fio",
                "--name=s2cs-vast-write",
                f"--filename={target}",
                "--rw=write",
                "--bs=8M",
                f"--size={size_mib}M",
                "--direct=1",
                "--ioengine=libaio",
                "--iodepth=16",
                "--group_reporting=1",
                "--output-format=json",
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        result = json.loads(completed.stdout)
        return float(result["jobs"][0]["write"]["bw_bytes"]) / 1024**2
    finally:
        target.unlink(missing_ok=True)


def download_probe(artifact: dict, staging: Path, workers: int) -> tuple[float, list[Path]]:
    target = staging / artifact["name"]
    if target.exists():
        shutil.rmtree(target)
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        paths = list(
            executor.map(
                lambda part: download_part(artifact["name"], part, staging, retries=2),
                artifact["parts"],
            )
        )
    elapsed = time.monotonic() - started
    return elapsed, paths


def assess(
    throughput_mib_s: float,
    ttfb_seconds: float,
    disk_mib_s: float | None,
    minimum_mib_s: float,
    no_go_below_mib_s: float,
    max_ttfb_seconds: float,
    min_disk_mib_s: float,
) -> tuple[str, list[str]]:
    reasons = []
    if ttfb_seconds > max_ttfb_seconds:
        reasons.append(f"first-byte latency exceeds {max_ttfb_seconds:.1f}s")
    if disk_mib_s is not None and disk_mib_s < min_disk_mib_s:
        reasons.append(f"direct disk write is below {min_disk_mib_s:.0f} MiB/s")
    if throughput_mib_s < no_go_below_mib_s:
        reasons.append(f"verified transfer is below {no_go_below_mib_s:.0f} MiB/s")
        return "NO_GO", reasons
    if throughput_mib_s < minimum_mib_s:
        reasons.append(f"verified transfer is below target {minimum_mib_s:.0f} MiB/s")
        return "MARGINAL", reasons
    if reasons:
        return "NO_GO", reasons
    return "PASS", reasons


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--staging", type=Path, default=Path("/workspace/probe/staging"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-fio", action="store_true")
    parser.add_argument("--fio-size-mib", type=int, default=4096)
    parser.add_argument("--minimum-mib-s", type=float, default=200)
    parser.add_argument("--no-go-below-mib-s", type=float, default=150)
    parser.add_argument("--maximum-first-byte-seconds", type=float, default=2)
    parser.add_argument("--minimum-disk-mib-s", type=float, default=800)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    manifest = json.loads(args.manifest.expanduser().resolve().read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or len(manifest.get("artifacts", [])) != 1:
        raise ValueError("probe manifest must contain exactly one schema-v1 artifact")
    artifact = manifest["artifacts"][0]
    if len(artifact.get("parts", [])) != 8:
        raise ValueError("probe artifact must contain exactly eight parts")

    staging = args.staging.expanduser().resolve()
    staging.mkdir(parents=True, exist_ok=True)
    disk_mib_s = None if args.skip_fio else benchmark_disk(staging, args.fio_size_mib)
    ttfb = first_byte_seconds(artifact["parts"][0]["url"])
    elapsed, paths = download_probe(artifact, staging, args.workers)
    received = sum(path.stat().st_size for path in paths)
    throughput = received / 1024**2 / elapsed
    verdict, reasons = assess(
        throughput,
        ttfb,
        disk_mib_s,
        args.minimum_mib_s,
        args.no_go_below_mib_s,
        args.maximum_first_byte_seconds,
        args.minimum_disk_mib_s,
    )
    result = {
        "verdict": verdict,
        "destroy_probe_instance": True,
        "verified_bytes": received,
        "connections": args.workers,
        "elapsed_seconds": round(elapsed, 3),
        "verified_transfer_mib_s": round(throughput, 1),
        "first_byte_seconds": round(ttfb, 3),
        "direct_disk_write_mib_s": None if disk_mib_s is None else round(disk_mib_s, 1),
        "reasons": reasons,
    }
    print(json.dumps(result, indent=2))
    return 0 if verdict == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
