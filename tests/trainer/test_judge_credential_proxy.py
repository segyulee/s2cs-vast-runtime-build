import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from scripts.judge_credential_proxy import build_server, read_secret_file


class _FakeUpstreamHandler(BaseHTTPRequestHandler):
    def log_message(self, _format, *_args):
        return

    def do_POST(self):
        length = int(self.headers["Content-Length"])
        self.server.observed = {
            "path": self.path,
            "authorization": self.headers.get("Authorization"),
            "body": self.rfile.read(length),
        }
        payload = b'{"ok":true}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def _serve(server):
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return thread


def test_proxy_injects_file_credential_without_logging_or_forwarding_dummy(tmp_path: Path, capsys):
    actual_key = "actual-upstream-key-never-log"
    secret_file = tmp_path / "judge.key"
    secret_file.write_text(f"{actual_key}\n", encoding="utf-8")
    secret_file.chmod(0o600)

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _FakeUpstreamHandler)
    upstream_thread = _serve(upstream)
    proxy = build_server(
        secret_file=secret_file,
        upstream=f"http://127.0.0.1:{upstream.server_port}/api/v1",
        port=0,
    )
    proxy_thread = _serve(proxy)
    try:
        body = json.dumps({"model": "judge", "messages": [{"role": "user", "content": "body-marker"}]}).encode()
        request = urllib.request.Request(
            f"http://127.0.0.1:{proxy.server_port}/v1/chat/completions",
            data=body,
            headers={
                "Authorization": "Bearer s2cs-local-proxy",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            assert json.load(response) == {"ok": True}

        assert upstream.observed == {
            "path": "/api/v1/chat/completions",
            "authorization": f"Bearer {actual_key}",
            "body": body,
        }
        captured = capsys.readouterr()
        assert actual_key not in captured.out + captured.err
        assert "body-marker" not in captured.out + captured.err
        assert proxy.server_address[0] == "127.0.0.1"
    finally:
        proxy.shutdown()
        upstream.shutdown()
        proxy_thread.join(timeout=5)
        upstream_thread.join(timeout=5)
        proxy.server_close()
        upstream.server_close()


def test_secret_file_requires_exact_mode_600(tmp_path: Path):
    secret_file = tmp_path / "judge.key"
    secret_file.write_text("secret\n", encoding="utf-8")
    secret_file.chmod(0o640)

    with pytest.raises(RuntimeError, match="mode 600"):
        read_secret_file(secret_file)


def test_proxy_rejects_non_loopback_bind(tmp_path: Path):
    secret_file = tmp_path / "judge.key"
    secret_file.write_text("secret\n", encoding="utf-8")
    secret_file.chmod(0o600)

    with pytest.raises(ValueError, match="127.0.0.1"):
        build_server(
            secret_file=secret_file,
            upstream="https://example.invalid/v1",
            host="0.0.0.0",
        )
