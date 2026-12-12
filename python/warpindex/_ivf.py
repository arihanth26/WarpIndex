# SPDX-License-Identifier: MIT
"""IVF wrappers: IVFFlatIndex (Phase 2), IVFPQIndex (Phase 2)."""

from __future__ import annotations

import numpy as np

from . import _native
from ._flat import _check_int, _IndexBase


class _IvfMixin(_IndexBase):
    @property
    def nlist(self) -> int:
        return self._index.nlist

    @property
    def nprobe(self) -> int:
        return self._index.nprobe

    @nprobe.setter
    def nprobe(self, value: int) -> None:
        self._index.nprobe = _check_int("nprobe", value, 1)

    @property
    def is_trained(self) -> bool:
        return self._index.is_trained

    def train(self, vectors) -> None:
        self._index.train(self._as_matrix(vectors, "vectors"))

    def list_sizes(self) -> np.ndarray:
        return np.asarray(self._index.list_sizes(), dtype=np.int64)

    def centroids(self) -> np.ndarray:
        return self._index.centroids()

    def probe_lists(self, queries, nprobe: int) -> np.ndarray:
        """The ``nprobe`` best lists per query, best first (probe traces, Phase 4)."""
        q = np.asarray(queries)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        return self._index.probe_lists(self._as_matrix(q, "queries"), _check_int("nprobe", nprobe, 1))

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(dimension={self.dimension}, metric={self.metric!r}, "
                f"device={self.device!r}, nlist={self.nlist}, nprobe={self.nprobe}, ntotal={self.ntotal})")


class IVFFlatIndex(_IvfMixin):
    """Approximate index: k-means coarse quantizer + exact scan of probed lists.

    ``train()`` (with at least ``nlist`` vectors) must come before ``add()``.
    ``search(..., nprobe=N)`` probes ``N`` lists (default: ``nprobe``);
    ``nprobe == nlist`` is exact. ``adaptive_ratio > 0`` probes fewer lists for
    easy queries (Phase 5). ``fp16_storage=True`` (CUDA) halves list memory.

    >>> import numpy as np, warpindex
    >>> x = np.random.rand(20000, 64).astype(np.float32)
    >>> index = warpindex.IVFFlatIndex(64, nlist=128, nprobe=8)
    >>> index.train(x); index.add(x)
    >>> scores, ids = index.search(x[:5], k=10)
    """

    def __init__(self, dimension: int, metric: str = "l2", device: str = "cpu", *, nlist: int = 1024,
                 nprobe: int = 16, kmeans_iters: int = 20, seed: int = 1234, max_train_points: int = 256 * 1024,
                 max_workspace_bytes: int = 1 << 30, fp16_storage: bool = False) -> None:
        native = _native.require()
        dimension = _check_int("dimension", dimension, 1)
        self._index = native.NativeIVFFlatIndex(dimension, str(metric), str(device), int(nlist), int(nprobe),
                                                int(kmeans_iters), int(seed), int(max_train_points),
                                                int(max_workspace_bytes), bool(fp16_storage))
        self.last_timings = None

    def set_centroids(self, centroids) -> None:
        """Use pre-trained centroids (``nlist x dimension``) instead of ``train``."""
        self._index.set_centroids(np.ascontiguousarray(centroids, dtype=np.float32))


class IVFPQIndex(_IvfMixin):
    """IVF with product-quantized residuals: ``m`` bytes per vector.

    ``dimension`` must be divisible by ``m`` (GPU: ``m <= 64``). With
    ``keep_raw=True`` the original vectors are also kept and
    ``search(..., rerank=R)`` re-scores the best ``k * R`` candidates exactly.
    """

    def __init__(self, dimension: int, metric: str = "l2", device: str = "cpu", *, nlist: int = 1024,
                 nprobe: int = 16, m: int = 16, kmeans_iters: int = 20, pq_iters: int = 20, seed: int = 1234,
                 max_train_points: int = 256 * 1024, keep_raw: bool = False,
                 max_workspace_bytes: int = 1 << 30) -> None:
        native = _native.require()
        dimension = _check_int("dimension", dimension, 1)
        self._index = native.NativeIVFPQIndex(dimension, str(metric), str(device), int(nlist), int(nprobe), int(m),
                                              int(kmeans_iters), int(pq_iters), int(seed), int(max_train_points),
                                              bool(keep_raw), int(max_workspace_bytes))
        self.last_timings = None

    @property
    def m(self) -> int:
        return self._index.m

    @property
    def code_bytes(self) -> int:
        return self._index.code_bytes

    def codebooks(self) -> np.ndarray:
        """``(m * 256, dimension / m)`` sub-centroids."""
        return self._index.codebooks()
