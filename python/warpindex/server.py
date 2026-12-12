# SPDX-License-Identifier: MIT
"""Phase 8: a small HTTP/JSON vector-search service (standard library only).

    python -m warpindex.server --port 8080 --data-dir ./collections [--device cuda:0]

Endpoints (JSON bodies; arrays as nested lists):
  GET    /health                          liveness
  GET    /metrics                         Prometheus text format
  GET    /collections                     names, types, sizes
  POST   /collections                     {"name", "dimension", "metric"?, "device"?,
                                           "type": "flat"|"ivf_flat"|"ivf_pq", "params"?: {...}}
  DELETE /collections/<name>
  POST   /collections/<name>/train        {"vectors"}                 (IVF types)
  POST   /collections/<name>/add          {"vectors", "ids"?, "labels"?}
  POST   /collections/<name>/search       {"queries", "k"?, "nprobe"?, "labels"?,
                                           "adaptive_ratio"?, "rerank"?}
  POST   /collections/<name>/delete       {"ids"}
  POST   /collections/<name>/save         writes <data-dir>/<name>.widx
On start, every <data-dir>/*.widx is loaded (persistence).

Concurrency: a readers-writer lock per collection; searches run in parallel
(the native search releases the GIL), mutations are exclusive.
Errors: 400 for invalid input (message in {"error": ...}), 404 for unknown
collections or routes. This is a reference service for experiments and demos,
not a hardened production server (no authentication, no TLS).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, Optional

import numpy as np

import warpindex

_NAME = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)


class RWLock:
    def __init__(self):
        self._cond = threading.Condition()
        self._readers = 0
        self._writer = False

    def read(self):
        return _Guard(self, False)

    def write(self):
        return _Guard(self, True)

    def _acquire(self, write):
        with self._cond:
            if write:
                while self._writer or self._readers:
                    self._cond.wait()
                self._writer = True
            else:
                while self._writer:
                    self._cond.wait()
                self._readers += 1

    def _release(self, write):
        with self._cond:
            if write:
                self._writer = False
            else:
                self._readers -= 1
            self._cond.notify_all()


class _Guard:
    def __init__(self, lock, write):
        self.lock, self.write = lock, write

    def __enter__(self):
        self.lock._acquire(self.write)

    def __exit__(self, *exc):
        self.lock._release(self.write)


class Metrics:
    def __init__(self):
        self._lock = threading.Lock()
        self.requests: Dict[tuple, int] = {}
        self.latency: Dict[str, list] = {}
        self.latency_sum: Dict[str, float] = {}
        self.queries = 0

    def observe(self, route: str, status: int, seconds: float, queries: int = 0):
        with self._lock:
            self.requests[(route, status)] = self.requests.get((route, status), 0) + 1
            b = self.latency.setdefault(route, [0] * (len(_BUCKETS) + 1))
            for i, edge in enumerate(_BUCKETS):
                if seconds <= edge:
                    b[i] += 1
            b[-1] += 1
            self.latency_sum[route] = self.latency_sum.get(route, 0.0) + seconds
            self.queries += queries

    def render(self, collections) -> str:
        out = ["# TYPE warpindex_requests_total counter"]
        with self._lock:
            for (route, status), n in sorted(self.requests.items()):
                out.append(f'warpindex_requests_total{{route="{route}",status="{status}"}} {n}')
            out.append("# TYPE warpindex_request_seconds histogram")
            for route, b in sorted(self.latency.items()):
                for edge, n in zip(_BUCKETS, b):
                    out.append(f'warpindex_request_seconds_bucket{{route="{route}",le="{edge}"}} {n}')
                out.append(f'warpindex_request_seconds_bucket{{route="{route}",le="+Inf"}} {b[-1]}')
                out.append(f'warpindex_request_seconds_sum{{route="{route}"}} {self.latency_sum[route]:.6f}')
                out.append(f'warpindex_request_seconds_count{{route="{route}"}} {b[-1]}')
            out.append(f"warpindex_queries_total {self.queries}")
        out.append("# TYPE warpindex_collection_vectors gauge")
        for name, c in sorted(collections.items()):
            out.append(f'warpindex_collection_vectors{{collection="{name}"}} {len(c.index)}')
        return "\n".join(out) + "\n"


class Collection:
    def __init__(self, index, kind: str):
        self.index = index
        self.kind = kind
        self.lock = RWLock()


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class Service:
    def __init__(self, data_dir: Optional[str] = None, default_device: str = "cpu"):
        self.data_dir = data_dir
        self.default_device = default_device
        self.collections: Dict[str, Collection] = {}
        self.lock = threading.Lock()
        self.metrics = Metrics()
        if data_dir:
            os.makedirs(data_dir, exist_ok=True)
            for f in sorted(os.listdir(data_dir)):
                if f.endswith(".widx") and _NAME.match(f[:-5]):
                    idx = warpindex.load(os.path.join(data_dir, f), default_device)
                    self.collections[f[:-5]] = Collection(idx, type(idx).__name__)

    def get(self, name: str) -> Collection:
        c = self.collections.get(name)
        if c is None:
            raise ApiError(404, f"no collection {name!r}")
        return c

    # ------------------------------------------------------------- handlers
    def create(self, body):
        name = body.get("name", "")
        if not _NAME.match(str(name)):
            raise ApiError(400, "name must be 1-64 characters [A-Za-z0-9_-]")
        kind = body.get("type", "flat")
        params = dict(body.get("params") or {})
        args = (int(body["dimension"]), body.get("metric", "l2"), body.get("device", self.default_device))
        if kind == "flat":
            idx = warpindex.FlatIndex(*args, **params)
        elif kind == "ivf_flat":
            idx = warpindex.IVFFlatIndex(*args, **params)
        elif kind == "ivf_pq":
            idx = warpindex.IVFPQIndex(*args, **params)
        else:
            raise ApiError(400, f"unknown type {kind!r}")
        with self.lock:
            if name in self.collections:
                raise ApiError(400, f"collection {name!r} exists")
            self.collections[name] = Collection(idx, type(idx).__name__)
        return {"name": name, "type": type(idx).__name__}

    def drop(self, name):
        with self.lock:
            if self.collections.pop(name, None) is None:
                raise ApiError(404, f"no collection {name!r}")
        return {"deleted": name}

    def list(self):
        return {"collections": [{"name": n, "type": c.kind, "size": len(c.index), "dimension": c.index.dimension,
                                 "metric": c.index.metric, "device": c.index.device}
                                for n, c in sorted(self.collections.items())]}

    def action(self, name, action, body):
        c = self.get(name)
        if action == "search":
            q = np.asarray(body["queries"], dtype=np.float32)
            kwargs = {k: body[k] for k in ("nprobe", "labels", "adaptive_ratio", "rerank") if k in body}
            with c.lock.read():
                s, i = c.index.search(q, int(body.get("k", 10)), **kwargs)
            return {"scores": np.where(np.isfinite(s), s, None).tolist(), "ids": i.tolist()}, q.shape[0] if q.ndim == 2 else 1
        with c.lock.write():
            if action == "train":
                if not hasattr(c.index, "train"):
                    raise ApiError(400, "this collection type needs no training")
                c.index.train(np.asarray(body["vectors"], dtype=np.float32))
                return {"trained": True}, 0
            if action == "add":
                c.index.add(np.asarray(body["vectors"], dtype=np.float32), ids=body.get("ids"),
                            labels=body.get("labels"))
                return {"size": len(c.index)}, 0
            if action == "delete":
                return {"deleted": c.index.remove(body["ids"]), "size": len(c.index)}, 0
            if action == "save":
                if not self.data_dir:
                    raise ApiError(400, "server started without --data-dir")
                path = os.path.join(self.data_dir, f"{name}.widx")
                c.index.save(path + ".tmp")
                os.replace(path + ".tmp", path)
                return {"path": path}, 0
        raise ApiError(404, f"unknown action {action!r}")


def make_handler(service: Service):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # quiet by default
            pass

        def _send(self, status, payload, content_type="application/json"):
            data = payload.encode() if isinstance(payload, str) else json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n == 0:
                return {}
            try:
                return json.loads(self.rfile.read(n))
            except json.JSONDecodeError as exc:
                raise ApiError(400, f"invalid JSON: {exc}") from None

        def _dispatch(self, method):
            t0 = time.perf_counter()
            parts = [p for p in self.path.split("?")[0].split("/") if p]
            route, status, nq = "/" + "/".join(parts[:1] + (["*"] if len(parts) > 1 else []) + parts[2:3]), 200, 0
            try:
                if method == "GET" and parts == ["health"]:
                    payload = {"status": "ok", "version": warpindex.__version__}
                elif method == "GET" and parts == ["metrics"]:
                    self._send(200, service.metrics.render(service.collections), "text/plain; version=0.0.4")
                    service.metrics.observe("/metrics", 200, time.perf_counter() - t0)
                    return
                elif method == "GET" and parts == ["collections"]:
                    payload = service.list()
                elif method == "POST" and parts == ["collections"]:
                    payload = service.create(self._body())
                elif method == "DELETE" and len(parts) == 2 and parts[0] == "collections":
                    payload = service.drop(parts[1])
                elif method == "POST" and len(parts) == 3 and parts[0] == "collections":
                    payload, nq = service.action(parts[1], parts[2], self._body())
                else:
                    raise ApiError(404, f"no route {method} {self.path}")
            except ApiError as exc:
                status, payload = exc.status, {"error": str(exc)}
            except (KeyError, TypeError) as exc:
                status, payload = 400, {"error": f"missing or invalid field: {exc}"}
            except (ValueError, RuntimeError) as exc:  # native errors map to these
                status, payload = 400, {"error": str(exc)}
            self._send(status, payload)
            service.metrics.observe(route, status, time.perf_counter() - t0, nq)

        def do_GET(self):
            self._dispatch("GET")

        def do_POST(self):
            self._dispatch("POST")

        def do_DELETE(self):
            self._dispatch("DELETE")

    return Handler


def serve(host="127.0.0.1", port=8080, data_dir=None, device="cpu") -> ThreadingHTTPServer:
    """Create (not start) the server; call ``serve_forever()`` on the result."""
    server = ThreadingHTTPServer((host, port), make_handler(Service(data_dir, device)))
    server.daemon_threads = True
    return server


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="WarpIndex HTTP service")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--data-dir", default=None, help="directory for saved collections (*.widx)")
    p.add_argument("--device", default="cpu", help="default device for new and loaded collections")
    a = p.parse_args(argv)
    srv = serve(a.host, a.port, a.data_dir, a.device)
    print(f"WarpIndex service on http://{a.host}:{srv.server_address[1]} (device {a.device})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
