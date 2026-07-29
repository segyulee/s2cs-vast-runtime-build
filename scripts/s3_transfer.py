#!/usr/bin/env python3
"""Upload a transfer plan to private S3 and create a short-lived runtime manifest."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import stat
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit


@dataclass(frozen=True)
class ObjectStoreCredentials:
    endpoint_url: str
    bucket: str
    access_key_id: str
    secret_access_key: str
    region: str


def load_credentials(path: Path) -> ObjectStoreCredentials:
    """Load only the expected S3 fields from a mode-600 env file."""
    resolved = path.expanduser().resolve()
    if stat.S_IMODE(resolved.stat().st_mode) != 0o600:
        raise RuntimeError(f"object-store credential file must have mode 600: {resolved}")
    allowed = {
        "R2_ENDPOINT_URL",
        "R2_BUCKET",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_REGION",
    }
    values = {}
    for line in resolved.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key, separator, raw = stripped.partition("=")
        if not separator or key not in allowed:
            raise RuntimeError(f"unsupported entry in object-store credential file: {resolved}")
        try:
            value = json.loads(raw) if raw.startswith('"') else raw
        except json.JSONDecodeError:
            raise RuntimeError(f"invalid quoted entry in object-store credential file: {resolved}") from None
        if not isinstance(value, str) or not value:
            raise RuntimeError(f"empty object-store credential entry in: {resolved}")
        values[key] = value
    missing = allowed - values.keys()
    if missing:
        raise RuntimeError(
            f"object-store credential file is missing {len(missing)} required entries: {resolved}"
        )
    return ObjectStoreCredentials(
        endpoint_url=values["R2_ENDPOINT_URL"],
        bucket=values["R2_BUCKET"],
        access_key_id=values["AWS_ACCESS_KEY_ID"],
        secret_access_key=values["AWS_SECRET_ACCESS_KEY"],
        region=values["AWS_REGION"],
    )


class FileSlice(io.RawIOBase):
    """Seekable, bounded view of a file for one <=4 GiB S3 PutObject."""

    def __init__(self, path: Path, offset: int, length: int):
        self._handle = path.open("rb")
        self._start = offset
        self._length = length
        self._position = 0
        self._handle.seek(offset)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        if whence == os.SEEK_SET:
            position = offset
        elif whence == os.SEEK_CUR:
            position = self._position + offset
        elif whence == os.SEEK_END:
            position = self._length + offset
        else:
            raise ValueError(f"unsupported whence: {whence}")
        if not 0 <= position <= self._length:
            raise ValueError("seek outside file slice")
        self._position = position
        self._handle.seek(self._start + position)
        return position

    def readinto(self, buffer) -> int:
        remaining = self._length - self._position
        if remaining <= 0:
            return 0
        data = self._handle.read(min(len(buffer), remaining))
        size = len(data)
        buffer[:size] = data
        self._position += size
        return size

    def close(self) -> None:
        self._handle.close()
        super().close()


def _client(
    region: str,
    endpoint_url: str | None = None,
    *,
    access_key_id: str | None = None,
    secret_access_key: str | None = None,
):
    try:
        import boto3
    except ImportError as exc:
        raise RuntimeError("install the staging dependency group: uv sync --group staging") from exc
    if endpoint_url:
        parsed = urlsplit(endpoint_url)
        if parsed.scheme != "https" or not parsed.netloc or parsed.username or parsed.password:
            raise ValueError("--endpoint-url must be an HTTPS origin without embedded credentials")
        endpoint_url = endpoint_url.rstrip("/")
    kwargs = {"region_name": region, "endpoint_url": endpoint_url}
    if access_key_id is not None or secret_access_key is not None:
        if not access_key_id or not secret_access_key:
            raise ValueError("both object-store access key fields are required")
        kwargs["aws_access_key_id"] = access_key_id
        kwargs["aws_secret_access_key"] = secret_access_key
    return boto3.client("s3", **kwargs)


def _object_matches(client, bucket: str, part: dict) -> bool:
    try:
        head = client.head_object(Bucket=bucket, Key=part["key"])
    except client.exceptions.ClientError as exc:
        code = str(exc.response.get("Error", {}).get("Code", ""))
        if code in {"404", "NoSuchKey", "NotFound"}:
            return False
        raise
    return (
        int(head["ContentLength"]) == int(part["bytes"])
        and head.get("Metadata", {}).get("sha256") == part["sha256"]
    )


def upload_part(
    client,
    bucket: str,
    artifact: dict,
    part: dict,
    server_side_encryption: str | None = None,
) -> str:
    if _object_matches(client, bucket, part):
        return "skipped"
    source = Path(artifact["source"])
    with FileSlice(source, int(part["offset"]), int(part["bytes"])) as body:
        request = {
            "Bucket": bucket,
            "Key": part["key"],
            "Body": body,
            "ContentLength": int(part["bytes"]),
            "Metadata": {"sha256": part["sha256"]},
        }
        if server_side_encryption:
            request["ServerSideEncryption"] = server_side_encryption
        client.put_object(
            **request,
        )
    if not _object_matches(client, bucket, part):
        raise RuntimeError(f"S3 verification failed: {artifact['name']} part {part['index']}")
    return "uploaded"


def upload_plan(
    plan: dict,
    bucket: str,
    region: str,
    workers: int,
    endpoint_url: str | None = None,
    server_side_encryption: str | None = None,
    *,
    client=None,
) -> dict[str, int]:
    client = client or _client(region, endpoint_url)
    jobs = [
        (artifact, part)
        for artifact in plan["artifacts"]
        for part in artifact["parts"]
    ]
    counts = {"uploaded": 0, "skipped": 0}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                upload_part,
                client,
                bucket,
                artifact,
                part,
                server_side_encryption,
            ): (artifact["name"], part["index"])
            for artifact, part in jobs
        }
        for future in as_completed(futures):
            result = future.result()
            counts[result] += 1
            name, index = futures[future]
            print(f"{result}: {name} part {index}", flush=True)
    return counts


def verify_plan(
    plan: dict,
    client,
    bucket: str,
    *,
    workers: int = 16,
) -> dict[str, object]:
    """HEAD every planned object and verify size plus sha256 metadata."""
    jobs = [
        (artifact["name"], part)
        for artifact in plan["artifacts"]
        for part in artifact["parts"]
    ]
    failures = []

    def verify(job: tuple[str, dict]) -> tuple[str, int] | None:
        name, part = job
        if _object_matches(client, bucket, part):
            return None
        return name, int(part["index"])

    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        for result in executor.map(verify, jobs):
            if result is not None:
                failures.append({"artifact": result[0], "part": result[1]})
    return {
        "ok": not failures,
        "object_count": len(jobs),
        "total_bytes": sum(int(part["bytes"]) for _name, part in jobs),
        "verified_objects": len(jobs) - len(failures),
        "failures": failures,
    }


def presign_plan(
    plan: dict,
    client,
    bucket: str,
    expires_seconds: int,
) -> dict:
    runtime = {
        key: value
        for key, value in plan.items()
        if key not in {"environment_policy"}
    }
    runtime["artifacts"] = []
    for artifact in plan["artifacts"]:
        runtime_artifact = {key: value for key, value in artifact.items() if key != "source"}
        runtime_artifact["parts"] = []
        for part in artifact["parts"]:
            if not _object_matches(client, bucket, part):
                raise RuntimeError(f"S3 object is absent or unverified: {artifact['name']} part {part['index']}")
            runtime_part = dict(part)
            runtime_part["url"] = client.generate_presigned_url(
                "get_object",
                Params={"Bucket": bucket, "Key": part["key"]},
                ExpiresIn=expires_seconds,
            )
            runtime_artifact["parts"].append(runtime_part)
        runtime["artifacts"].append(runtime_artifact)
    runtime["credential_policy"] = {
        "kind": "presigned-get-only",
        "expires_seconds": expires_seconds,
        "long_lived_credential_on_vast": False,
    }
    return runtime


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("upload", "verify", "presign"):
        subparser = subparsers.add_parser(command)
        subparser.add_argument("--plan", type=Path, required=True)
        subparser.add_argument("--bucket")
        subparser.add_argument("--region", default="us-east-2")
        subparser.add_argument(
            "--credentials-file",
            type=Path,
            help="mode-600 env file read directly; avoids credentials in arguments or process environment",
        )
        subparser.add_argument(
            "--endpoint-url",
            help="S3-compatible HTTPS endpoint; R2 uses https://<account-id>.r2.cloudflarestorage.com",
        )
        if command in {"upload", "verify"}:
            subparser.add_argument("--workers", type=int, default=2)
        if command == "upload":
            subparser.add_argument(
                "--server-side-encryption",
                choices=("AES256",),
                help="send an explicit SSE-S3 header (omit for Cloudflare R2)",
            )
        elif command == "presign":
            subparser.add_argument("--expires-seconds", type=int, default=4 * 60 * 60)
            subparser.add_argument("--output", type=Path, required=True)
    return parser


def _connection(args) -> tuple[object, str]:
    if args.credentials_file:
        if args.bucket or args.endpoint_url:
            raise ValueError("--credentials-file may not be combined with --bucket or --endpoint-url")
        credentials = load_credentials(args.credentials_file)
        client = _client(
            credentials.region,
            credentials.endpoint_url,
            access_key_id=credentials.access_key_id,
            secret_access_key=credentials.secret_access_key,
        )
        return client, credentials.bucket
    if not args.bucket:
        raise ValueError("--bucket is required when --credentials-file is omitted")
    return _client(args.region, args.endpoint_url), args.bucket


def main() -> int:
    args = build_parser().parse_args()
    plan_path = args.plan.expanduser().resolve()
    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes)
    client, bucket = _connection(args)
    if args.command == "upload":
        print(
            json.dumps(
                upload_plan(
                    plan,
                    bucket,
                    args.region,
                    args.workers,
                    args.endpoint_url,
                    args.server_side_encryption,
                    client=client,
                ),
                sort_keys=True,
            )
        )
        return 0
    if args.command == "verify":
        result = verify_plan(plan, client, bucket, workers=args.workers)
        result["plan_sha256"] = hashlib.sha256(plan_bytes).hexdigest()
        print(json.dumps(result, sort_keys=True))
        return int(not result["ok"])

    runtime = presign_plan(
        plan,
        client,
        bucket,
        args.expires_seconds,
    )
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(runtime, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.chmod(temporary, 0o600)
    os.replace(temporary, output)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
