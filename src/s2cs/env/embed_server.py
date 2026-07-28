"""Batched HTTP server for BGE-M3 dense and learned-sparse query embeddings.

The protocol is intentionally the same one used by the recovered value4k
launcher:

* ``POST /encode`` with ``{"texts": [...], "return_sparse": true}``
* ``GET /health`` for readiness and queue statistics

Concurrent HTTP requests are coalesced into a single model call. This matters
for tool-heavy RL rollouts, where many agents issue one short query at nearly
the same time.
"""

from __future__ import annotations

import argparse
import json
import logging
import queue
import signal
import threading
import time
from collections import deque
from concurrent.futures import Future, TimeoutError
from dataclasses import asdict, dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Sequence

log = logging.getLogger(__name__)


@dataclass
class EmbedStats:
    started_at: float
    requests: int = 0
    texts: int = 0
    model_batches: int = 0
    failures: int = 0
    last_batch_size: int = 0
    last_batch_seconds: float = 0.0


@dataclass
class _EmbedJob:
    texts: list[str]
    return_sparse: bool
    future: Future


class BatchingEmbedder:
    """Merge concurrent requests into bounded BGE-M3 model batches."""

    def __init__(self, model: Any, *, max_batch: int = 32, wait_ms: int = 5) -> None:
        if max_batch <= 0:
            raise ValueError("max_batch must be positive")
        if wait_ms < 0:
            raise ValueError("wait_ms must be non-negative")
        self.model = model
        self.max_batch = max_batch
        self.wait_ms = wait_ms
        self._queue: queue.Queue[_EmbedJob | None] = queue.Queue()
        self._pending: deque[_EmbedJob] = deque()
        self._closed = threading.Event()
        self._stats = EmbedStats(started_at=time.time())
        self._stats_lock = threading.Lock()
        self._worker = threading.Thread(target=self._loop, name="BGEM3BatchWorker", daemon=True)
        self._worker.start()

    def encode(self, texts: Sequence[str], *, return_sparse: bool, timeout: float) -> dict:
        if self._closed.is_set():
            raise RuntimeError("embedding worker is closed")
        values = list(texts)
        if len(values) > self.max_batch:
            raise ValueError(f"one request may contain at most {self.max_batch} texts")
        future: Future = Future()
        self._queue.put(_EmbedJob(values, return_sparse, future))
        return future.result(timeout=timeout)

    def stats(self) -> dict[str, int | float]:
        with self._stats_lock:
            result = asdict(self._stats)
        result["queue_depth"] = self._queue.qsize() + len(self._pending)
        result["uptime_seconds"] = time.time() - self._stats.started_at
        return result

    def close(self) -> None:
        if self._closed.is_set():
            return
        self._closed.set()
        self._queue.put(None)
        self._worker.join(timeout=10)

    def _next_job(self, timeout: float | None = None) -> _EmbedJob | None:
        if self._pending:
            return self._pending.popleft()
        return self._queue.get(timeout=timeout)

    def _loop(self) -> None:
        while not self._closed.is_set():
            try:
                first = self._next_job(timeout=0.1)
            except queue.Empty:
                continue
            if first is None:
                break

            jobs = [first]
            text_count = len(first.texts)
            deadline = time.monotonic() + self.wait_ms / 1000
            while text_count < self.max_batch:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    candidate = self._next_job(timeout=remaining)
                except queue.Empty:
                    break
                if candidate is None:
                    self._closed.set()
                    break
                if text_count + len(candidate.texts) > self.max_batch:
                    self._pending.appendleft(candidate)
                    break
                jobs.append(candidate)
                text_count += len(candidate.texts)

            self._process(jobs)

    def _process(self, jobs: list[_EmbedJob]) -> None:
        texts = [text for job in jobs for text in job.texts]
        return_sparse = any(job.return_sparse for job in jobs)
        started = time.monotonic()
        try:
            if texts:
                output = self.model.encode(
                    texts,
                    return_dense=True,
                    return_sparse=return_sparse,
                    return_colbert_vecs=False,
                )
                dense = output["dense_vecs"]
                sparse = output.get("lexical_weights", [])
                if len(dense) != len(texts):
                    raise RuntimeError(f"model returned {len(dense)} dense vectors for {len(texts)} texts")
                if return_sparse and len(sparse) != len(texts):
                    raise RuntimeError(f"model returned {len(sparse)} sparse vectors for {len(texts)} texts")
            else:
                dense = []
                sparse = []

            offset = 0
            for job in jobs:
                end = offset + len(job.texts)
                result = {"dense": [_dense_to_list(vector) for vector in dense[offset:end]]}
                if job.return_sparse:
                    result["sparse"] = [_sparse_to_json(weights) for weights in sparse[offset:end]]
                else:
                    result["sparse"] = []
                job.future.set_result(result)
                offset = end

            with self._stats_lock:
                self._stats.requests += len(jobs)
                self._stats.texts += len(texts)
                self._stats.model_batches += 1
                self._stats.last_batch_size = len(texts)
                self._stats.last_batch_seconds = time.monotonic() - started
        except Exception as exc:
            log.exception("BGE-M3 batch failed (requests=%d texts=%d)", len(jobs), len(texts))
            with self._stats_lock:
                self._stats.failures += len(jobs)
            for job in jobs:
                if not job.future.done():
                    job.future.set_exception(exc)


def _dense_to_list(vector: Any) -> list[float]:
    values = vector.tolist() if hasattr(vector, "tolist") else list(vector)
    return [float(value) for value in values]


def _sparse_to_json(weights: Any) -> dict[str, float]:
    items = weights.items() if hasattr(weights, "items") else weights
    return {str(int(key)): float(value) for key, value in items}


@dataclass(frozen=True)
class ServerLimits:
    max_body_bytes: int = 2 * 1024 * 1024
    max_text_chars: int = 32_768
    max_total_chars: int = 262_144
    request_timeout: float = 120.0


class EmbedHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        embedder: BatchingEmbedder,
        *,
        model_name: str,
        device: str,
        limits: ServerLimits,
    ) -> None:
        self.embedder = embedder
        self.model_name = model_name
        self.device = device
        self.limits = limits
        super().__init__(address, EmbedRequestHandler)


class EmbedRequestHandler(BaseHTTPRequestHandler):
    server: EmbedHTTPServer

    def log_message(self, format: str, *args) -> None:
        log.debug("%s - %s", self.client_address[0], format % args)

    def _send_json(self, status: HTTPStatus, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path not in ("/health", "/metrics"):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
            return
        stats = self.server.embedder.stats()
        self._send_json(
            HTTPStatus.OK,
            {
                "status": "ok",
                "model": self.server.model_name,
                "device": self.server.device,
                "max_batch": self.server.embedder.max_batch,
                **stats,
            },
        )

    def do_POST(self) -> None:
        if self.path != "/encode":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > self.server.limits.max_body_bytes:
                raise ValueError("request body size is invalid")
            payload = json.loads(self.rfile.read(length))
            texts = payload.get("texts")
            if not isinstance(texts, list) or any(not isinstance(text, str) for text in texts):
                raise ValueError("texts must be a list of strings")
            if any(not text.strip() for text in texts):
                raise ValueError("texts must not contain empty strings")
            if any(len(text) > self.server.limits.max_text_chars for text in texts):
                raise ValueError("a text exceeds max_text_chars")
            if sum(map(len, texts)) > self.server.limits.max_total_chars:
                raise ValueError("request exceeds max_total_chars")
            return_sparse = payload.get("return_sparse", False)
            if not isinstance(return_sparse, bool):
                raise ValueError("return_sparse must be boolean")
            result = self.server.embedder.encode(
                texts,
                return_sparse=return_sparse,
                timeout=self.server.limits.request_timeout,
            )
            self._send_json(HTTPStatus.OK, result)
        except TimeoutError:
            self._send_json(HTTPStatus.GATEWAY_TIMEOUT, {"error": "embedding_timeout"})
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_request", "message": str(exc)})
        except Exception as exc:
            log.exception("embedding request failed")
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": "embedding_failed", "message": f"{type(exc).__name__}: {exc}"},
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Serve batched BGE-M3 dense+sparse query embeddings")
    parser.add_argument("--model", default="BAAI/bge-m3")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-batch", type=int, default=32)
    parser.add_argument("--wait-ms", type=int, default=5)
    parser.add_argument("--request-timeout", type=float, default=120.0)
    parser.add_argument("--max-text-chars", type=int, default=32_768)
    parser.add_argument("--max-total-chars", type=int, default=262_144)
    parser.add_argument(
        "--use-fp16",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="default: enabled on CUDA, disabled on CPU",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from FlagEmbedding import BGEM3FlagModel

    log.info("loading %s on %s", args.model, args.device)
    use_fp16 = args.use_fp16 if args.use_fp16 is not None else args.device.startswith("cuda")
    model = BGEM3FlagModel(args.model, use_fp16=use_fp16, devices=[args.device])
    embedder = BatchingEmbedder(model, max_batch=args.max_batch, wait_ms=args.wait_ms)
    server = EmbedHTTPServer(
        (args.host, args.port),
        embedder,
        model_name=args.model,
        device=args.device,
        limits=ServerLimits(
            request_timeout=args.request_timeout,
            max_text_chars=args.max_text_chars,
            max_total_chars=args.max_total_chars,
        ),
    )

    def stop_server(_signum, _frame) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop_server)
    signal.signal(signal.SIGINT, stop_server)
    log.info(
        "BGE-M3 server ready at http://%s:%d (max_batch=%d wait_ms=%d)",
        args.host,
        args.port,
        args.max_batch,
        args.wait_ms,
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()
        embedder.close()
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    raise SystemExit(main())
