#!/usr/bin/env python3
"""Create and verify the private WNAM R2 probe bucket without printing credentials."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API_ROOT = "https://api.cloudflare.com/client/v4"


def _read_secret(path: Path) -> str:
    path = path.expanduser().resolve()
    if stat.S_IMODE(path.stat().st_mode) != 0o600:
        raise RuntimeError(f"credential file must have mode 600: {path}")
    value = path.read_text(encoding="utf-8").strip()
    if not value or "\n" in value:
        raise RuntimeError(f"credential file must contain exactly one non-empty line: {path}")
    return value


def _request(token: str, path: str, method: str = "GET", body: dict | None = None) -> dict:
    encoded = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(
        f"{API_ROOT}{path}",
        data=encoded,
        method=method,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Cloudflare API HTTP {exc.code} for {method} {path.split('?')[0]}") from None
    if not payload.get("success"):
        codes = [item.get("code") for item in payload.get("errors", [])]
        raise RuntimeError(f"Cloudflare API rejected {method} {path.split('?')[0]}; error codes={codes}")
    return payload


def _write_runtime_credentials(
    output: Path,
    account_id: str,
    token_id: str,
    token: str,
    bucket: str,
) -> None:
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    values = {
        "R2_ENDPOINT_URL": f"https://{account_id}.r2.cloudflarestorage.com",
        "R2_BUCKET": bucket,
        "AWS_ACCESS_KEY_ID": token_id,
        "AWS_SECRET_ACCESS_KEY": hashlib.sha256(token.encode()).hexdigest(),
        "AWS_REGION": "auto",
    }
    with temporary.open("w", encoding="utf-8") as handle:
        for key, value in values.items():
            handle.write(f"{key}={json.dumps(value)}\n")
    os.chmod(temporary, 0o600)
    os.replace(temporary, output)


def prepare(token_path: Path, output: Path, bucket: str) -> dict:
    token = _read_secret(token_path)
    try:
        accounts = _request(token, "/accounts?per_page=50").get("result") or []
        if len(accounts) != 1:
            raise RuntimeError(f"expected exactly one accessible Cloudflare account, got {len(accounts)}")
        account_id = str(accounts[0]["id"])
        quoted_bucket = urllib.parse.quote(bucket, safe="")
        buckets = _request(token, f"/accounts/{account_id}/r2/buckets?per_page=1000")
        matches = [item for item in buckets.get("result", {}).get("buckets", []) if item.get("name") == bucket]
        created = not matches
        if created:
            _request(
                token,
                f"/accounts/{account_id}/r2/buckets",
                method="POST",
                body={"name": bucket, "locationHint": "wnam", "storageClass": "Standard"},
            )
        details = _request(token, f"/accounts/{account_id}/r2/buckets/{quoted_bucket}")["result"]
        if details.get("name") != bucket:
            raise RuntimeError("Cloudflare returned a different bucket")
        if str(details.get("location", "")).lower() != "wnam":
            raise RuntimeError(f"bucket location is not WNAM: {details.get('location')!r}")
        if details.get("storage_class") != "Standard":
            raise RuntimeError(f"bucket storage class is not Standard: {details.get('storage_class')!r}")

        managed = _request(
            token,
            f"/accounts/{account_id}/r2/buckets/{quoted_bucket}/domains/managed",
        )["result"]
        if managed.get("enabled") is not False:
            raise RuntimeError("r2.dev public access is enabled")
        custom = _request(
            token,
            f"/accounts/{account_id}/r2/buckets/{quoted_bucket}/domains/custom",
        )["result"]
        if custom.get("domains"):
            raise RuntimeError("bucket has a custom public domain")

        verified = _request(token, f"/accounts/{account_id}/tokens/verify")["result"]
        if verified.get("status") != "active":
            raise RuntimeError("Cloudflare API token is not active")
        _write_runtime_credentials(output, account_id, str(verified["id"]), token, bucket)
        return {
            "ok": True,
            "created": created,
            "bucket": bucket,
            "storage_class": "Standard",
            "location": "wnam",
            "private": True,
            "runtime_credentials_mode": oct(stat.S_IMODE(output.expanduser().resolve().stat().st_mode)),
        }
    finally:
        token = ""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--token-file",
        type=Path,
        default=Path("~/.config/s2cs/cloudflare_api_token"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("~/.config/s2cs/r2-runtime.env"),
    )
    parser.add_argument("--bucket", default="s2cs-vast-staging-wnam")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    print(json.dumps(prepare(args.token_file, args.output, args.bucket), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
