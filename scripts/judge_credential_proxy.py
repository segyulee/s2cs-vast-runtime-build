#!/usr/bin/env python3
"""Loopback-only OpenAI-compatible proxy that injects a file-backed API key.

The upstream credential is read once from a mode-600 file.  It is never taken
from an environment variable, included in a command, or written to request
logs.  Ray workers authenticate to this proxy with a non-secret dummy value.
"""

from __future__ import annotations

import argparse
import json
import stat
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

_HOP_BY_HOP_HEADERS = {
    "connection",
    "content-length",
    "host",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}
_MAX_REQUEST_BYTES = 32 * 1024**2


def read_secret_file(path: Path) -> str:
    """Read one credential from a specific mode-600 file."""
    resolved = path.expanduser().resolve()
    mode = stat.S_IMODE(resolved.stat().st_mode)
    if mode != 0o600:
        raise RuntimeError(f"judge credential file must have mode 600: {resolved}")
    if resolved.stat().st_size > 16 * 1024:
        raise RuntimeError(f"judge credential file is unexpectedly large: {resolved}")
    value = resolved.read_text(encoding="utf-8").strip()
    if not value or "\n" in value or "\r" in value:
        raise RuntimeError(f"judge credential file must contain exactly one non-empty line: {resolved}")
    return value


def _validate_upstream(value: str) -> str:
    parsed = urllib.parse.urlsplit(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("upstream must be an HTTP(S) origin with an optional base path")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("upstream must not contain credentials, a query, or a fragment")
    return value.rstrip("/")


def _upstream_url(base: str, request_path: str) -> str:
    """Map proxy /v1/* paths below an upstream base that already ends in /v1."""
    parsed_request = urllib.parse.urlsplit(request_path)
    if not parsed_request.path.startswith("/v1/"):
        raise ValueError("only /v1/* requests are proxied")
    suffix = parsed_request.path[len("/v1") :]
    target = f"{base}{suffix}"
    if parsed_request.query:
        target = f"{target}?{parsed_request.query}"
    return target


class JudgeCredentialProxyHandler(BaseHTTPRequestHandler):
    """Forward requests without logging headers or bodies."""

    server_version = "s2cs-judge-proxy"
    sys_version = ""

    def log_message(self, _format: str, *_args: object) -> None:
        # BaseHTTPRequestHandler logs the raw request target by default.  Keep
        # the service silent so neither headers nor future query values leak.
        return

    def _health(self) -> None:
        payload = b'{"status":"ok"}\n'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _forward(self) -> None:
        if self.path == "/health":
            self._health()
            return
        try:
            target = _upstream_url(self.server.upstream, self.path)  # type: ignore[attr-defined]
        except ValueError:
            self.send_error(404)
            return

        raw_length = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_length)
        except ValueError:
            self.send_error(400)
            return
        if length < 0 or length > _MAX_REQUEST_BYTES:
            self.send_error(413)
            return
        body = self.rfile.read(length) if length else None
        headers = {
            key: value
            for key, value in self.headers.items()
            if key.lower() not in _HOP_BY_HOP_HEADERS and key.lower() != "authorization"
        }
        headers["Authorization"] = self.server.authorization  # type: ignore[attr-defined]
        request = urllib.request.Request(
            target,
            data=body,
            headers=headers,
            method=self.command,
        )
        upstream_error = False
        try:
            response = urllib.request.urlopen(
                request,
                timeout=self.server.upstream_timeout,  # type: ignore[attr-defined]
            )
        except urllib.error.HTTPError as exc:
            response = exc
            upstream_error = True
        except (OSError, urllib.error.URLError):
            # Report only the exception class through the status code.  Exception
            # strings can include URLs and are intentionally not logged.
            self.send_error(502)
            return

        with response:
            upstream_payload = response.read()
            if upstream_error:
                # Upstream errors can reflect request content. Never forward that
                # body to SDK exception strings, application logs, or reward traces.
                payload = b'{"error":{"message":"upstream request failed","type":"upstream_error"}}\n'
            else:
                payload = upstream_payload
            self.send_response(response.status)
            for key, value in response.headers.items():
                lowered = key.lower()
                safe_error_metadata = (
                    lowered == "retry-after" or lowered.startswith("ratelimit-") or lowered.startswith("x-ratelimit-")
                )
                if (not upstream_error and lowered not in _HOP_BY_HOP_HEADERS) or (
                    upstream_error and safe_error_metadata
                ):
                    self.send_header(key, value)
            if upstream_error:
                self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    do_DELETE = _forward
    do_GET = _forward
    do_PATCH = _forward
    do_POST = _forward
    do_PUT = _forward


class JudgeCredentialProxyServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def build_server(
    *,
    secret_file: Path,
    upstream: str,
    host: str = "127.0.0.1",
    port: int = 8010,
    upstream_timeout: float = 180.0,
) -> JudgeCredentialProxyServer:
    if host != "127.0.0.1":
        raise ValueError("judge credential proxy must bind exactly to 127.0.0.1")
    if not 0 <= port <= 65_535:
        raise ValueError("port must be between 0 and 65535")
    secret = read_secret_file(secret_file)
    server = JudgeCredentialProxyServer((host, port), JudgeCredentialProxyHandler)
    server.upstream = _validate_upstream(upstream)
    server.authorization = f"Bearer {secret}"
    server.upstream_timeout = upstream_timeout
    secret = ""
    return server


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--secret-file", type=Path, required=True)
    parser.add_argument("--upstream", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--upstream-timeout", type=float, default=180.0)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    server = build_server(
        secret_file=args.secret_file,
        upstream=args.upstream,
        host=args.host,
        port=args.port,
        upstream_timeout=args.upstream_timeout,
    )
    print(json.dumps({"status": "listening", "host": args.host, "port": args.port}), flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
