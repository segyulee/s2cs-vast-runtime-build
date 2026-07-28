import json
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from s2cs.env.embed_server import BatchingEmbedder, EmbedHTTPServer, ServerLimits


class _FakeBGEM3:
    def __init__(self):
        self.calls: list[list[str]] = []
        self.lock = threading.Lock()

    def encode(self, texts, *, return_dense, return_sparse, return_colbert_vecs):
        with self.lock:
            self.calls.append(list(texts))
        time.sleep(0.02)
        result = {
            "dense_vecs": np.asarray([[float(len(text))] * 4 for text in texts], dtype=np.float32),
        }
        if return_sparse:
            result["lexical_weights"] = [{len(text): 1.0} for text in texts]
        return result


@pytest.fixture
def embed_http_server():
    model = _FakeBGEM3()
    embedder = BatchingEmbedder(model, max_batch=8, wait_ms=20)
    server = EmbedHTTPServer(
        ("127.0.0.1", 0),
        embedder,
        model_name="fake/bge-m3",
        device="cuda:0",
        limits=ServerLimits(request_timeout=2),
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    yield model, url
    server.shutdown()
    server.server_close()
    embedder.close()


def _request(url: str, path: str, payload: dict | None = None):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(
        url + path,
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=3) as response:
        return response.status, json.load(response)


def test_health_reports_model_and_readiness(embed_http_server):
    _, url = embed_http_server
    status, body = _request(url, "/health")

    assert status == 200
    assert body["status"] == "ok"
    assert body["model"] == "fake/bge-m3"
    assert body["max_batch"] == 8


def test_encode_returns_dense_and_sparse_contract(embed_http_server):
    _, url = embed_http_server
    status, body = _request(
        url,
        "/encode",
        {"texts": ["abc", "hello"], "return_sparse": True},
    )

    assert status == 200
    assert body["dense"] == [[3.0] * 4, [5.0] * 4]
    assert body["sparse"] == [{"3": 1.0}, {"5": 1.0}]


def test_concurrent_requests_share_one_model_batch(embed_http_server):
    model, url = embed_http_server
    barrier = threading.Barrier(3)
    results = []

    def call(text):
        barrier.wait()
        results.append(_request(url, "/encode", {"texts": [text], "return_sparse": True})[1])

    threads = [threading.Thread(target=call, args=(text,)) for text in ("abc", "hello")]
    for thread in threads:
        thread.start()
    barrier.wait()
    for thread in threads:
        thread.join()

    assert len(results) == 2
    assert len(model.calls) == 1
    assert sorted(model.calls[0]) == ["abc", "hello"]


def test_invalid_request_is_rejected(embed_http_server):
    _, url = embed_http_server
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        _request(url, "/encode", {"texts": [""]})

    assert exc_info.value.code == 400
