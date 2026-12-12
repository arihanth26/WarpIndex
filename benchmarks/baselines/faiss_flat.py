# SPDX-License-Identifier: MIT
"""Optional FAISS Flat adapters (CPU and GPU).

FAISS is NOT a dependency of WarpIndex. If ``import faiss`` fails (or GPU
FAISS is requested without GPU support) the constructor raises
``BaselineUnavailable`` and the runner records that; nothing is substituted.

Metric mapping (kept equivalent to the WarpIndex contract):
    l2            -> IndexFlatL2 (squared L2, ascending)
    inner_product -> IndexFlatIP
    cosine        -> IndexFlatIP on L2-normalised copies of base and queries
                     (zero-norm rows stay zero, giving similarity 0.0)

STATUS: written but not executed — FAISS was unavailable in the development
environment.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from .base import BaselineUnavailable, SearchBackend


def _import_faiss():
    try:
        import faiss  # type: ignore
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise BaselineUnavailable(f"faiss is not installed ({exc})") from None
    return faiss


def _normalize(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return np.ascontiguousarray(np.where(n == 0, 0, x / np.where(n == 0, 1, n)), dtype=np.float32)


class FaissFlat(SearchBackend):
    kind = "exact"

    def __init__(self, metric: str, device: str = "cpu") -> None:
        super().__init__(metric, device)
        self.faiss = _import_faiss()
        self.name = "faiss-flat-gpu" if device.startswith("cuda") else "faiss-flat-cpu"
        if device.startswith("cuda") and not hasattr(self.faiss, "StandardGpuResources"):
            raise BaselineUnavailable("installed faiss has no GPU support (faiss-gpu required)")
        self.index = None

    def build(self, base: np.ndarray) -> None:
        f = self.faiss
        d = base.shape[1]
        cpu_index = f.IndexFlatL2(d) if self.metric == "l2" else f.IndexFlatIP(d)
        if self.device.startswith("cuda"):
            ordinal = int(self.device.split(":")[1]) if ":" in self.device else 0
            self._res = f.StandardGpuResources()
            self.index = f.index_cpu_to_gpu(self._res, ordinal, cpu_index)
        else:
            self.index = cpu_index
        x = _normalize(base) if self.metric == "cosine" else np.ascontiguousarray(base, np.float32)
        self.index.add(x)
        self._n = base.shape[0]
        self._d = d

    def memory_bytes(self):
        b = 4 * self._n * self._d
        return {"host": 0, "device": b} if self.device.startswith("cuda") else {"host": b, "device": 0}

    def search(self, queries: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        q = _normalize(queries) if self.metric == "cosine" else np.ascontiguousarray(queries, np.float32)
        s, i = self.index.search(q, k)
        # FAISS pads with -1 IDs and +/-max float scores; normalise padding to the WarpIndex contract.
        pad = i < 0
        if pad.any():
            s = s.copy()
            s[pad] = np.inf if self.metric == "l2" else -np.inf
        return s.astype(np.float32, copy=False), i.astype(np.int64, copy=False)


class FaissIVFFlat(SearchBackend):
    """FAISS IndexIVFFlat (CPU) / GpuIndexIVFFlat, same metric mapping as FaissFlat.

    Training uses at most ``max_train_points`` base rows (FAISS samples them);
    ``nprobe`` is a search-time parameter. STATUS: written, not executed here.
    """

    kind = "approximate"

    def __init__(self, metric: str, device: str = "cpu", nlist: int = 1024, nprobe: int = 16,
                 kmeans_iters: int = 20, max_train_points: int = 256 * 1024) -> None:
        super().__init__(metric, device)
        self.faiss = _import_faiss()
        self.name = "faiss-ivf-flat-" + ("gpu" if device.startswith("cuda") else "cpu")
        if device.startswith("cuda") and not hasattr(self.faiss, "StandardGpuResources"):
            raise BaselineUnavailable("installed faiss has no GPU support (faiss-gpu required)")
        self.params = dict(nlist=int(nlist), kmeans_iters=int(kmeans_iters), max_train_points=int(max_train_points))
        self.nprobe = int(nprobe)
        self.index = None

    def build(self, base: np.ndarray) -> None:
        f = self.faiss
        d = base.shape[1]
        nlist = self.params["nlist"]
        mt = f.METRIC_L2 if self.metric == "l2" else f.METRIC_INNER_PRODUCT
        quant = f.IndexFlatL2(d) if self.metric == "l2" else f.IndexFlatIP(d)
        cpu_index = f.IndexIVFFlat(quant, d, nlist, mt)
        cpu_index.cp.niter = self.params["kmeans_iters"]
        cpu_index.cp.max_points_per_centroid = max(1, self.params["max_train_points"] // nlist)
        x = _normalize(base) if self.metric == "cosine" else np.ascontiguousarray(base, np.float32)
        if self.device.startswith("cuda"):
            ordinal = int(self.device.split(":")[1]) if ":" in self.device else 0
            self._res = f.StandardGpuResources()
            self.index = f.index_cpu_to_gpu(self._res, ordinal, cpu_index)
        else:
            self.index = cpu_index
        self.index.train(x)
        self.index.add(x)
        self._n, self._d = base.shape

    def set_search_params(self, **params) -> None:
        unknown = set(params) - {"nprobe"}
        if unknown:
            raise ValueError(f"unknown IVF search parameters {sorted(unknown)}")
        if "nprobe" in params:
            self.nprobe = int(params["nprobe"])

    def index_params(self):
        return dict(self.params, nprobe=self.nprobe)

    def memory_bytes(self):
        b = 4 * self._n * self._d + 8 * self._n + 4 * self.params["nlist"] * self._d
        return {"host": 0, "device": b} if self.device.startswith("cuda") else {"host": b, "device": 0}

    def search(self, queries: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        self.index.nprobe = self.nprobe
        q = _normalize(queries) if self.metric == "cosine" else np.ascontiguousarray(queries, np.float32)
        s, i = self.index.search(q, k)
        pad = i < 0
        if pad.any():
            s = s.copy()
            s[pad] = np.inf if self.metric == "l2" else -np.inf
        return s.astype(np.float32, copy=False), i.astype(np.int64, copy=False)
