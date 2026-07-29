#!/usr/bin/env python3
"""Upload/download only complete verl checkpoints through private R2.

Checkpoint tensor hashes are intentionally not calculated.  A checkpoint is
published by uploading every regular file, verifying each remote object size,
and writing ``complete.json`` last.  Download selection considers only prefixes
with that marker; actual trainer resume remains a Vast-stage validation.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import stat
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Iterable
from urllib.parse import urlsplit

_STEP_PATTERN = re.compile(r"(?:global_step_)?([0-9]+)")
_EXPERIMENT_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_IMAGE_PATTERN = re.compile(r".+@sha256:[0-9a-f]{64}")
_FINGERPRINT_PATTERN = re.compile(r"[0-9a-f]{64}")
_CREDENTIAL_KEYS = {
    "R2_ENDPOINT_URL",
    "R2_BUCKET",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_REGION",
}


@dataclass(frozen=True)
class R2Credentials:
    endpoint_url: str
    bucket: str
    access_key_id: str
    secret_access_key: str
    region: str = "auto"


def load_credentials(path: Path) -> R2Credentials:
    """Parse a mode-600 env file without evaluating shell code."""
    resolved = path.expanduser().resolve()
    if stat.S_IMODE(resolved.stat().st_mode) != 0o600:
        raise RuntimeError(f"R2 credential file must have mode 600: {resolved}")
    values: dict[str, str] = {}
    for line in resolved.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key, separator, raw = stripped.partition("=")
        if not separator or key not in _CREDENTIAL_KEYS:
            raise RuntimeError(f"unsupported entry in R2 credential file: {resolved}")
        try:
            value = json.loads(raw) if raw.startswith('"') else raw
        except json.JSONDecodeError:
            raise RuntimeError(f"invalid quoted entry in R2 credential file: {resolved}") from None
        if not isinstance(value, str) or not value:
            raise RuntimeError(f"empty R2 credential entry in: {resolved}")
        values[key] = value
    missing = _CREDENTIAL_KEYS - values.keys()
    if missing:
        raise RuntimeError(f"R2 credential file is missing {len(missing)} required entries: {resolved}")
    return R2Credentials(
        endpoint_url=values["R2_ENDPOINT_URL"],
        bucket=values["R2_BUCKET"],
        access_key_id=values["AWS_ACCESS_KEY_ID"],
        secret_access_key=values["AWS_SECRET_ACCESS_KEY"],
        region=values["AWS_REGION"],
    )


def make_client(credentials: R2Credentials):
    try:
        import boto3
    except ImportError as exc:
        raise RuntimeError("boto3 is required for R2 checkpoint transfer") from exc
    parsed = urlsplit(credentials.endpoint_url)
    if (
        parsed.scheme != "https"
        or not parsed.netloc
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("R2 endpoint must be an HTTPS origin without credentials")
    return boto3.client(
        "s3",
        endpoint_url=credentials.endpoint_url,
        region_name=credentials.region,
        aws_access_key_id=credentials.access_key_id,
        aws_secret_access_key=credentials.secret_access_key,
    )


def read_completed_checkpoint(source_root: Path) -> tuple[int, Path] | None:
    marker = source_root / "latest_checkpointed_iteration.txt"
    if not marker.is_file():
        return None
    value = marker.read_text(encoding="utf-8").strip()
    match = _STEP_PATTERN.fullmatch(value)
    if not match:
        raise ValueError(f"invalid checkpoint completion marker: {marker}")
    step = int(match.group(1))
    checkpoint = source_root / f"global_step_{step}"
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"completion marker points to a missing checkpoint: {checkpoint}")
    if checkpoint.name.endswith(".partial"):
        return None
    return step, checkpoint


def checkpoint_files(checkpoint: Path) -> list[tuple[PurePosixPath, Path, int]]:
    files = []
    for path in sorted(checkpoint.rglob("*")):
        if path.is_symlink():
            raise RuntimeError(f"checkpoint contains a symlink: {path}")
        if not path.is_file():
            continue
        relative = PurePosixPath(path.relative_to(checkpoint).as_posix())
        if ".." in relative.parts or relative.is_absolute():
            raise RuntimeError(f"unsafe checkpoint path: {relative}")
        if relative == PurePosixPath("complete.json"):
            raise RuntimeError("checkpoint contains the reserved complete.json marker path")
        files.append((relative, path, path.stat().st_size))
    if not files:
        raise RuntimeError(f"checkpoint contains no files: {checkpoint}")
    return files


def _safe_root(prefix: str, experiment: str) -> str:
    if not _EXPERIMENT_PATTERN.fullmatch(experiment):
        raise ValueError("experiment must contain only letters, digits, dot, underscore, or hyphen")
    normalized = prefix.strip("/")
    parts = PurePosixPath(normalized).parts
    if not normalized or ".." in parts:
        raise ValueError("prefix must be a specific safe object prefix")
    return f"{normalized}/{experiment}"


def _head(client, bucket: str, key: str) -> dict | None:
    try:
        return client.head_object(Bucket=bucket, Key=key)
    except client.exceptions.ClientError as exc:
        code = str(getattr(exc, "response", {}).get("Error", {}).get("Code", ""))
        if code in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise


def _get_json(client, bucket: str, key: str) -> dict | None:
    try:
        response = client.get_object(Bucket=bucket, Key=key)
    except client.exceptions.ClientError as exc:
        code = str(getattr(exc, "response", {}).get("Error", {}).get("Code", ""))
        if code in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise
    return json.loads(response["Body"].read())


def _validate_provenance(image_digest: str, config_fingerprint: str) -> None:
    if not _IMAGE_PATTERN.fullmatch(image_digest):
        raise ValueError("image digest must use registry/repository@sha256:<64 hex> form")
    if not _FINGERPRINT_PATTERN.fullmatch(config_fingerprint):
        raise ValueError("config fingerprint must be a lowercase SHA-256 value")


def build_complete_marker(
    *,
    step: int,
    files: Iterable[tuple[PurePosixPath, Path, int]],
    image_digest: str,
    config_fingerprint: str,
) -> dict:
    _validate_provenance(image_digest, config_fingerprint)
    entries = [{"path": str(relative), "bytes": size} for relative, _path, size in files]
    return {
        "schema_version": 1,
        "step": step,
        "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "files": entries,
        "total_bytes": sum(item["bytes"] for item in entries),
        "image_digest": image_digest,
        "config_fingerprint": config_fingerprint,
        "verification_policy": "file-list+size+complete-marker; no-full-checkpoint-sha256",
    }


def _marker_contract(marker: dict) -> dict:
    return {
        key: marker.get(key)
        for key in (
            "schema_version",
            "step",
            "files",
            "total_bytes",
            "image_digest",
            "config_fingerprint",
            "verification_policy",
        )
    }


def upload_completed_checkpoint(
    *,
    client,
    bucket: str,
    prefix: str,
    experiment: str,
    source_root: Path,
    image_digest: str,
    config_fingerprint: str,
) -> dict:
    completed = read_completed_checkpoint(source_root)
    if completed is None:
        return {"status": "no-complete-checkpoint"}
    step, checkpoint = completed
    files = checkpoint_files(checkpoint)
    marker = build_complete_marker(
        step=step,
        files=files,
        image_digest=image_digest,
        config_fingerprint=config_fingerprint,
    )
    root = f"{_safe_root(prefix, experiment)}/global_step_{step}"
    marker_key = f"{root}/complete.json"
    existing = _get_json(client, bucket, marker_key)
    if existing is not None:
        if _marker_contract(existing) != _marker_contract(marker):
            raise RuntimeError("published checkpoint marker differs; completed checkpoints are immutable")
        for item in existing["files"]:
            head = _head(client, bucket, f"{root}/{item['path']}")
            if head is None or int(head["ContentLength"]) != int(item["bytes"]):
                raise RuntimeError("published checkpoint object size differs from complete.json")
        return {
            "status": "already-complete",
            "step": step,
            "files": len(files),
            "total_bytes": marker["total_bytes"],
        }

    uploaded = 0
    skipped = 0
    for relative, path, size in files:
        key = f"{root}/{relative}"
        head = _head(client, bucket, key)
        if head is not None and int(head["ContentLength"]) == size:
            skipped += 1
        else:
            client.upload_file(
                str(path),
                bucket,
                key,
                ExtraArgs={
                    "Metadata": {
                        "checkpoint-step": str(step),
                        "file-bytes": str(size),
                    }
                },
            )
            uploaded += 1
        verified = _head(client, bucket, key)
        if verified is None or int(verified["ContentLength"]) != size:
            raise RuntimeError(f"remote checkpoint size verification failed for file {relative}")

    payload = (json.dumps(marker, sort_keys=True, separators=(",", ":")) + "\n").encode()
    client.put_object(
        Bucket=bucket,
        Key=marker_key,
        Body=payload,
        ContentLength=len(payload),
        ContentType="application/json",
        Metadata={"checkpoint-step": str(step), "marker": "complete"},
    )
    marker_head = _head(client, bucket, marker_key)
    if marker_head is None or int(marker_head["ContentLength"]) != len(payload):
        raise RuntimeError("remote complete.json size verification failed")
    return {
        "status": "uploaded",
        "step": step,
        "files": len(files),
        "uploaded_files": uploaded,
        "skipped_files": skipped,
        "total_bytes": marker["total_bytes"],
    }


def list_complete_steps(client, bucket: str, prefix: str, experiment: str) -> list[int]:
    root = _safe_root(prefix, experiment)
    continuation = None
    steps = set()
    while True:
        request = {"Bucket": bucket, "Prefix": f"{root}/global_step_"}
        if continuation:
            request["ContinuationToken"] = continuation
        page = client.list_objects_v2(**request)
        for item in page.get("Contents", []):
            match = re.fullmatch(rf"{re.escape(root)}/global_step_([0-9]+)/complete\.json", item["Key"])
            if match:
                steps.add(int(match.group(1)))
        if not page.get("IsTruncated"):
            break
        continuation = page.get("NextContinuationToken")
        if not continuation:
            raise RuntimeError("truncated R2 listing did not provide a continuation token")
    return sorted(steps)


def _validate_marker(marker: dict, expected_step: int) -> list[dict]:
    if marker.get("schema_version") != 1 or marker.get("step") != expected_step:
        raise RuntimeError("invalid checkpoint complete.json schema or step")
    _validate_provenance(str(marker.get("image_digest", "")), str(marker.get("config_fingerprint", "")))
    files = marker.get("files")
    if not isinstance(files, list) or not files:
        raise RuntimeError("checkpoint complete.json has no files")
    total = 0
    seen = set()
    for item in files:
        relative = PurePosixPath(str(item.get("path", "")))
        size = int(item.get("bytes", -1))
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or relative == PurePosixPath(".")
            or relative == PurePosixPath("complete.json")
            or relative in seen
            or size < 0
        ):
            raise RuntimeError("checkpoint complete.json contains an unsafe file entry")
        seen.add(relative)
        total += size
    if total != int(marker.get("total_bytes", -1)):
        raise RuntimeError("checkpoint complete.json total_bytes differs from its file list")
    return files


def _verify_local_files(root: Path, files: list[dict]) -> bool:
    return all(
        (root / item["path"]).is_file()
        and (root / item["path"]).stat().st_size == int(item["bytes"])
        for item in files
    )


def download_latest_checkpoint(
    *,
    client,
    bucket: str,
    prefix: str,
    experiment: str,
    destination_root: Path,
) -> dict:
    steps = list_complete_steps(client, bucket, prefix, experiment)
    if not steps:
        return {"status": "no-complete-checkpoint"}
    step = steps[-1]
    root = f"{_safe_root(prefix, experiment)}/global_step_{step}"
    marker = _get_json(client, bucket, f"{root}/complete.json")
    if marker is None:
        raise RuntimeError("listed complete.json disappeared during download")
    files = _validate_marker(marker, step)

    destination_root.mkdir(parents=True, exist_ok=True)
    final = destination_root / f"global_step_{step}"
    if final.exists():
        if not final.is_dir() or not _verify_local_files(final, files):
            raise RuntimeError(f"existing checkpoint differs from complete.json: {final}")
        status = "already-downloaded"
    else:
        partial = destination_root / f".global_step_{step}.partial"
        partial.mkdir(parents=True, exist_ok=True)
        for item in files:
            target = partial / item["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            expected_size = int(item["bytes"])
            if target.is_file() and target.stat().st_size == expected_size:
                continue
            temporary = target.with_name(f".{target.name}.partial")
            client.download_file(bucket, f"{root}/{item['path']}", str(temporary))
            if temporary.stat().st_size != expected_size:
                raise RuntimeError(f"downloaded checkpoint size differs for file {item['path']}")
            os.replace(temporary, target)
        if not _verify_local_files(partial, files):
            raise RuntimeError("downloaded checkpoint file list/size verification failed")
        os.replace(partial, final)
        status = "downloaded"

    marker_tmp = destination_root / ".latest_checkpointed_iteration.tmp"
    marker_tmp.write_text(f"{step}\n", encoding="utf-8")
    os.replace(marker_tmp, destination_root / "latest_checkpointed_iteration.txt")
    return {
        "status": status,
        "step": step,
        "files": len(files),
        "total_bytes": marker["total_bytes"],
        "image_digest": marker["image_digest"],
        "config_fingerprint": marker["config_fingerprint"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--credentials-file",
        type=Path,
        default=Path("/workspace/secrets/r2-checkpoint.env"),
    )
    parser.add_argument("--prefix", default="s2cs/checkpoints")
    parser.add_argument("--experiment", required=True)
    subparsers = parser.add_subparsers(dest="command", required=True)
    upload = subparsers.add_parser("upload")
    upload.add_argument("--source-root", type=Path, required=True)
    upload.add_argument("--image-digest", required=True)
    upload.add_argument("--config-fingerprint", required=True)
    download = subparsers.add_parser("download-latest")
    download.add_argument("--destination-root", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    credentials = load_credentials(args.credentials_file)
    client = make_client(credentials)
    if args.command == "upload":
        result = upload_completed_checkpoint(
            client=client,
            bucket=credentials.bucket,
            prefix=args.prefix,
            experiment=args.experiment,
            source_root=args.source_root.expanduser().resolve(),
            image_digest=args.image_digest,
            config_fingerprint=args.config_fingerprint,
        )
    else:
        result = download_latest_checkpoint(
            client=client,
            bucket=credentials.bucket,
            prefix=args.prefix,
            experiment=args.experiment,
            destination_root=args.destination_root.expanduser().resolve(),
        )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
