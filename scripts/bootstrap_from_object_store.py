#!/usr/bin/env python3
"""Download a presigned transfer manifest and restore Vast runtime artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_CHUNK_BYTES = 8 * 1024**2
_SERVICE_DIRS = ("etcd", "minio", "milvus")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _contract_digest(manifest: dict) -> str:
    contract = {
        "schema_version": manifest.get("schema_version"),
        "artifacts": [
            {
                "name": artifact["name"],
                "destination": artifact["destination"],
                "mode": artifact["mode"],
                "bytes": artifact["bytes"],
                "sha256": artifact["sha256"],
                "parts": [
                    {
                        "index": part["index"],
                        "bytes": part["bytes"],
                        "sha256": part["sha256"],
                        "key": part["key"],
                    }
                    for part in artifact["parts"]
                ],
            }
            for artifact in manifest["artifacts"]
        ],
    }
    encoded = json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def validate_manifest(manifest: dict, workspace: Path) -> None:
    if manifest.get("schema_version") != 1:
        raise ValueError("unsupported transfer manifest schema")
    names = set()
    for artifact in manifest.get("artifacts", []):
        name = str(artifact.get("name", ""))
        if not name or name in names or "/" in name or name in {".", ".."}:
            raise ValueError(f"unsafe or duplicate artifact name: {name!r}")
        names.add(name)
        if artifact.get("mode") not in {"file", "tar_zstd"}:
            raise ValueError(f"unsupported artifact mode for {name}")
        destination = Path(str(artifact.get("destination", "")))
        if not destination.is_absolute() or not destination.is_relative_to(workspace):
            raise ValueError(f"artifact destination escapes workspace: {destination}")
        parts = artifact.get("parts", [])
        if not parts:
            raise ValueError(f"artifact has no parts: {name}")
        expected_offset = 0
        for index, part in enumerate(parts):
            if int(part.get("index", -1)) != index:
                raise ValueError(f"non-contiguous part indexes for {name}")
            if int(part.get("offset", expected_offset)) != expected_offset:
                raise ValueError(f"non-contiguous part offsets for {name}")
            size = int(part.get("bytes", -1))
            if size < 0 or len(str(part.get("sha256", ""))) != 64:
                raise ValueError(f"invalid part metadata for {name} part {index}")
            if not part.get("url"):
                raise ValueError(f"presigned URL is missing for {name} part {index}")
            expected_offset += size
        if expected_offset != int(artifact.get("bytes", -1)):
            raise ValueError(f"part sizes do not match artifact size for {name}")


def _copy_local_url(url: str, destination: Path, offset: int) -> None:
    source = Path(urllib.request.url2pathname(url.removeprefix("file://")))
    mode = "ab" if offset else "wb"
    with source.open("rb") as reader, destination.open(mode) as writer:
        reader.seek(offset)
        shutil.copyfileobj(reader, writer, length=_CHUNK_BYTES)


def _download_once(url: str, destination: Path, offset: int) -> None:
    if url.startswith("file://"):
        _copy_local_url(url, destination, offset)
        return
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=120) as response:
        status = getattr(response, "status", 200)
        mode = "ab"
        if offset and status != 206:
            offset = 0
            mode = "wb"
        elif not offset:
            mode = "wb"
        with destination.open(mode) as writer:
            shutil.copyfileobj(response, writer, length=_CHUNK_BYTES)


def download_part(
    artifact_name: str,
    part: dict,
    staging: Path,
    retries: int = 3,
) -> Path:
    directory = staging / artifact_name
    directory.mkdir(parents=True, exist_ok=True)
    ready = directory / f"part-{int(part['index']):05d}.ready"
    partial = directory / f"part-{int(part['index']):05d}.partial"
    expected_bytes = int(part["bytes"])
    expected_sha256 = str(part["sha256"])
    if ready.is_file() and ready.stat().st_size == expected_bytes and sha256_file(ready) == expected_sha256:
        return ready
    if ready.exists():
        ready.unlink()
    if partial.exists() and partial.stat().st_size > expected_bytes:
        partial.unlink()

    for attempt in range(1, retries + 1):
        offset = partial.stat().st_size if partial.exists() else 0
        try:
            _download_once(str(part["url"]), partial, offset)
            if partial.stat().st_size != expected_bytes:
                raise IOError(f"received {partial.stat().st_size} of {expected_bytes} bytes")
            if sha256_file(partial) != expected_sha256:
                partial.unlink()
                raise IOError("SHA-256 mismatch")
            os.replace(partial, ready)
            return ready
        except (OSError, urllib.error.URLError) as exc:
            if attempt == retries:
                raise RuntimeError(
                    f"download failed for {artifact_name} part {part['index']} after {retries} attempts: "
                    f"{type(exc).__name__}"
                ) from None
            time.sleep(attempt)
    raise AssertionError("unreachable")


def iter_downloaded_parts(
    artifact: dict,
    staging: Path,
    executor: ThreadPoolExecutor,
    window: int,
):
    parts = artifact["parts"]
    futures = {}
    next_submit = 0
    for _ in range(min(window, len(parts))):
        part = parts[next_submit]
        futures[next_submit] = executor.submit(download_part, artifact["name"], part, staging)
        next_submit += 1
    for index, part in enumerate(parts):
        ready = futures.pop(index).result()
        if next_submit < len(parts):
            next_part = parts[next_submit]
            futures[next_submit] = executor.submit(
                download_part,
                artifact["name"],
                next_part,
                staging,
            )
            next_submit += 1
        yield part, ready


def _completed_part_prefix(path: Path, parts: list[dict]) -> int:
    if not path.exists():
        return 0
    size = path.stat().st_size
    total = 0
    for index, part in enumerate(parts):
        if size == total:
            return index
        total += int(part["bytes"])
    if size == total:
        return len(parts)
    path.unlink()
    return 0


def restore_file_artifact(
    artifact: dict,
    staging: Path,
    executor: ThreadPoolExecutor,
    window: int,
) -> None:
    destination = Path(artifact["destination"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    expected_size = int(artifact["bytes"])
    expected_sha256 = str(artifact["sha256"])
    if (
        destination.is_file()
        and destination.stat().st_size == expected_size
        and sha256_file(destination) == expected_sha256
    ):
        print(f"verified existing {artifact['name']}", flush=True)
        return

    temporary = destination.with_name(f".{destination.name}.bootstrap.partial")
    start_index = _completed_part_prefix(temporary, artifact["parts"])
    remaining = {part["index"]: part for part in artifact["parts"][start_index:]}
    if not remaining:
        if temporary.stat().st_size == expected_size and sha256_file(temporary) == expected_sha256:
            os.replace(temporary, destination)
            return
        temporary.unlink()
        start_index = 0
        remaining = {part["index"]: part for part in artifact["parts"]}

    sliced = {**artifact, "parts": list(remaining.values())}
    mode = "ab" if start_index else "wb"
    with temporary.open(mode) as output:
        for part, ready in iter_downloaded_parts(sliced, staging, executor, window):
            with ready.open("rb") as source:
                shutil.copyfileobj(source, output, length=_CHUNK_BYTES)
            output.flush()
            ready.unlink()
    if temporary.stat().st_size != expected_size or sha256_file(temporary) != expected_sha256:
        temporary.unlink()
        raise RuntimeError(f"assembled artifact verification failed: {artifact['name']}")
    os.replace(temporary, destination)
    print(f"restored {artifact['name']}", flush=True)


def _commit_service_directories(extracted: Path, destination: Path, state: Path) -> None:
    children = {path.name for path in extracted.iterdir()}
    if children != set(_SERVICE_DIRS):
        raise RuntimeError(f"snapshot top-level entries differ: {sorted(children)}")
    destination.mkdir(parents=True, exist_ok=True)
    for name in _SERVICE_DIRS:
        source = extracted / name
        target = destination / name
        marker = state / f"snapshot-{name}.committed"
        if marker.is_file():
            if not target.is_dir() or not any(target.iterdir()):
                raise RuntimeError(f"snapshot commit marker exists but target is absent: {target}")
            shutil.rmtree(source)
            continue
        if target.exists():
            if not target.is_dir() or any(target.iterdir()):
                raise RuntimeError(f"refusing to overwrite service state: {target}")
            target.rmdir()
        os.replace(source, target)
        marker.write_text("ok\n", encoding="utf-8")


def restore_snapshot_artifact(
    artifact: dict,
    workspace: Path,
    staging: Path,
    state: Path,
    executor: ThreadPoolExecutor,
    window: int,
) -> None:
    extracted = state / "services.restore.partial"
    if extracted.exists():
        shutil.rmtree(extracted)
    extracted.mkdir(parents=True)
    zstd = subprocess.Popen(
        ["zstd", "--decompress", "--stdout"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if zstd.stdout is None or zstd.stdin is None:
        raise RuntimeError("failed to create zstd pipeline")
    tar = subprocess.Popen(
        ["tar", "--extract", "--file=-", "--directory", str(extracted), "--no-same-owner"],
        stdin=zstd.stdout,
        stderr=subprocess.PIPE,
    )
    zstd.stdout.close()
    digest = hashlib.sha256()
    try:
        for _, ready in iter_downloaded_parts(artifact, staging, executor, window):
            with ready.open("rb") as source:
                while chunk := source.read(_CHUNK_BYTES):
                    digest.update(chunk)
                    zstd.stdin.write(chunk)
            ready.unlink()
        zstd.stdin.close()
        tar_stderr = tar.communicate()[1]
        zstd_stderr = zstd.stderr.read() if zstd.stderr is not None else b""
        zstd_return = zstd.wait()
    except BaseException:
        zstd.kill()
        tar.kill()
        raise
    if digest.hexdigest() != artifact["sha256"]:
        raise RuntimeError("concatenated snapshot SHA-256 mismatch")
    if zstd_return != 0 or tar.returncode != 0:
        raise RuntimeError(
            f"snapshot pipeline failed: zstd={zstd_return}, tar={tar.returncode}, "
            f"stderr_bytes={len(zstd_stderr) + len(tar_stderr)}"
        )
    _commit_service_directories(extracted, Path(artifact["destination"]), state)
    extracted.rmdir()
    print("restored milvus-cold-snapshot", flush=True)


def restore_manifest(
    manifest: dict,
    workspace: Path,
    staging: Path,
    snapshot_workers: int = 8,
    auxiliary_workers: int = 4,
) -> None:
    validate_manifest(manifest, workspace)
    state = workspace / ".bootstrap"
    state.mkdir(parents=True, exist_ok=True)
    initialized = workspace / "services/.initialized"
    contract_digest = _contract_digest(manifest)
    ready_marker = state / "object-restore.complete.json"
    if initialized.is_file() and ready_marker.is_file():
        ready = json.loads(ready_marker.read_text(encoding="utf-8"))
        if ready.get("contract_sha256") == contract_digest:
            print("object-store restore already complete", flush=True)
            return

    snapshots = [artifact for artifact in manifest["artifacts"] if artifact["mode"] == "tar_zstd"]
    files = [artifact for artifact in manifest["artifacts"] if artifact["mode"] == "file"]
    if len(snapshots) != 1:
        raise ValueError("exactly one tar_zstd Milvus snapshot is required")

    def restore_files() -> None:
        with ThreadPoolExecutor(max_workers=auxiliary_workers) as executor:
            for artifact in files:
                restore_file_artifact(artifact, staging, executor, auxiliary_workers)

    with ThreadPoolExecutor(max_workers=1) as coordinator:
        files_future = coordinator.submit(restore_files)
        with ThreadPoolExecutor(max_workers=snapshot_workers) as snapshot_executor:
            restore_snapshot_artifact(
                snapshots[0],
                workspace,
                staging,
                state,
                snapshot_executor,
                snapshot_workers,
            )
        files_future.result()

    completion = {
        "contract_sha256": contract_digest,
        "artifacts": len(manifest["artifacts"]),
        "bytes": sum(int(artifact["bytes"]) for artifact in manifest["artifacts"]),
    }
    temporary = ready_marker.with_suffix(".tmp")
    temporary.write_text(json.dumps(completion, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, ready_marker)
    initialized.parent.mkdir(parents=True, exist_ok=True)
    initialized_tmp = initialized.with_suffix(".tmp")
    initialized_tmp.write_text(json.dumps(completion, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(initialized_tmp, initialized)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("/workspace/transfer-runtime.json"))
    parser.add_argument("--workspace", type=Path, default=Path("/workspace"))
    parser.add_argument("--staging", type=Path, default=Path("/workspace/.bootstrap/parts"))
    parser.add_argument("--snapshot-workers", type=int, default=8)
    parser.add_argument("--auxiliary-workers", type=int, default=4)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    workspace = args.workspace.expanduser().resolve()
    manifest = json.loads(args.manifest.expanduser().resolve().read_text(encoding="utf-8"))
    started = time.monotonic()
    restore_manifest(
        manifest,
        workspace,
        args.staging.expanduser().resolve(),
        snapshot_workers=args.snapshot_workers,
        auxiliary_workers=args.auxiliary_workers,
    )
    elapsed = time.monotonic() - started
    total_bytes = sum(int(artifact["bytes"]) for artifact in manifest["artifacts"])
    print(
        json.dumps(
            {
                "ok": True,
                "elapsed_seconds": round(elapsed, 1),
                "aggregate_mib_per_second": round(total_bytes / 2**20 / max(elapsed, 0.001), 1),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
