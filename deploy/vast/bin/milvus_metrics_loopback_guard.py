#!/usr/bin/env python3
"""Own Milvus's management port on loopback before Milvus starts.

Milvus 2.6.15 honors ``proxy.ip`` for its client-facing listener, but its
management server constructs ``:9091`` directly.  Binding this small, fixed
loopback health endpoint first makes the upstream wildcard bind fail closed
without modifying the packaged Milvus binary.
"""

from __future__ import annotations

import http.server
import json
import socket
from typing import Final

LOOPBACK_HOST: Final = "127.0.0.1"
MANAGEMENT_PORT: Final = 9091
MILVUS_HOST: Final = "127.0.0.1"
MILVUS_PORT: Final = 19530
READY_PATH: Final = "/_s2cs_loopback_guard"


def _milvus_listener_is_up() -> bool:
    try:
        with socket.create_connection((MILVUS_HOST, MILVUS_PORT), timeout=0.5):
            return True
    except OSError:
        return False


class LoopbackGuardHandler(http.server.BaseHTTPRequestHandler):
    """Expose only guard readiness and a minimal Milvus TCP liveness check."""

    server_version = "s2cs-loopback-guard"
    sys_version = ""

    def _respond(self, status: int, payload: dict[str, object] | None = None) -> None:
        body = b"" if payload is None else json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        if body:
            self.send_header("Content-Type", "application/json")
        self.end_headers()
        if self.command != "HEAD" and body:
            self.wfile.write(body)

    def _handle_read(self) -> None:
        if self.path == READY_PATH:
            self._respond(204)
            return
        if self.path == "/healthz":
            healthy = _milvus_listener_is_up()
            self._respond(
                200 if healthy else 503,
                {"component": "milvus", "healthy": healthy},
            )
            return
        self._respond(404, {"error": "not_found"})

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        self._handle_read()

    def do_HEAD(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        self._handle_read()

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        self._respond(405, {"error": "method_not_allowed"})

    def log_message(self, _format: str, *_args: object) -> None:
        return


class LoopbackGuardServer(http.server.ThreadingHTTPServer):
    """An IPv4-only server whose bind address cannot be widened by callers."""

    address_family = socket.AF_INET
    allow_reuse_address = False
    daemon_threads = True


def main() -> int:
    with LoopbackGuardServer((LOOPBACK_HOST, MANAGEMENT_PORT), LoopbackGuardHandler) as server:
        server.serve_forever(poll_interval=0.25)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
