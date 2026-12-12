# SPDX-License-Identifier: MIT
"""Phase 8 service: routes, errors, concurrency, metrics, persistence."""

import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

import warpindex

pytestmark = [pytest.mark.native]


@pytest.fixture()
def server(tmp_path):
    if not warpindex.native_available():
        pytest.skip("native extension not built")
    from warpindex import server as srv

    s = srv.serve(port=0, data_dir=str(tmp_path))
    t = threading.Thread(target=s.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{s.server_address[1]}", tmp_path
    s.shutdown()


def call(base, method, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = r.read().decode()
            return r.status, (json.loads(raw) if raw.startswith("{") else raw)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode())


def test_end_to_end(server):
    base, data_dir = server
    assert call(base, "GET", "/health")[1]["status"] == "ok"
    x = np.random.default_rng(0).random((500, 8), dtype=np.float32)
    assert call(base, "POST", "/collections", {"name": "docs", "dimension": 8, "metric": "cosine"})[0] == 200
    assert call(base, "POST", "/collections", {"name": "docs", "dimension": 8})[0] == 400  # exists
    assert call(base, "POST", "/collections", {"name": "bad name!", "dimension": 8})[0] == 400
    st, r = call(base, "POST", "/collections/docs/add",
                 {"vectors": x.tolist(), "ids": list(range(500)), "labels": [i % 2 for i in range(500)]})
    assert st == 200 and r["size"] == 500
    st, r = call(base, "POST", "/collections/docs/search", {"queries": x[:3].tolist(), "k": 2, "labels": [1]})
    assert st == 200 and all(i % 2 == 1 for row in r["ids"] for i in row)
    st, r = call(base, "POST", "/collections/docs/search", {"queries": x[:1].tolist(), "k": 1})
    assert r["ids"][0][0] == 0
    assert call(base, "POST", "/collections/docs/delete", {"ids": [0]})[1]["size"] == 499
    assert call(base, "POST", "/collections/docs/search", {"queries": [[1, 2]], "k": 1})[0] == 400  # wrong dim
    assert call(base, "POST", "/collections/nope/search", {"queries": [[1] * 8]})[0] == 404
    assert call(base, "GET", "/nowhere")[0] == 404
    assert call(base, "POST", "/collections/docs/save", {})[0] == 200
    # Concurrent searches.
    errors = []

    def worker():
        for _ in range(20):
            if call(base, "POST", "/collections/docs/search", {"queries": x[:4].tolist(), "k": 5})[0] != 200:
                errors.append(1)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors
    metrics = call(base, "GET", "/metrics")[1]
    assert "warpindex_requests_total" in metrics and 'collection="docs"' in metrics
    # Persistence: a new service loads the saved collection.
    from warpindex import server as srv

    svc = srv.Service(str(data_dir))
    assert len(svc.collections["docs"].index) == 499


def test_ivf_collection(server):
    base, _ = server
    x = np.random.default_rng(1).random((2000, 8), dtype=np.float32)
    call(base, "POST", "/collections", {"name": "ivf", "dimension": 8, "type": "ivf_flat",
                                        "params": {"nlist": 8, "kmeans_iters": 2}})
    assert call(base, "POST", "/collections/ivf/add", {"vectors": x.tolist()})[0] == 400  # untrained
    assert call(base, "POST", "/collections/ivf/train", {"vectors": x.tolist()})[0] == 200
    assert call(base, "POST", "/collections/ivf/add", {"vectors": x.tolist()})[0] == 200
    st, r = call(base, "POST", "/collections/ivf/search", {"queries": x[:2].tolist(), "k": 3, "nprobe": 8})
    assert st == 200 and r["ids"][0][0] == 0
    assert call(base, "DELETE", "/collections/ivf")[0] == 200
