# SPDX-License-Identifier: MIT
"""Pythonic wrapper around the native IVF-Flat index (Phase 2)."""

from __future__ import annotations

import numpy as np

from . import _native
from ._flat import FlatIndex


class IVFFlatIndex(FlatIndex):
    """Approximate index: k-means coarse quantizer + exact scan of probed lists.

    ``train()`` must be called (with at least ``nlist`` vectors) before
    ``add()``. ``search(..., nprobe=N)`` probes ``N`` lists for that call
    (default: the ``nprobe`` attribute); ``nprobe == nlist`` gives exact
    results. ``device`` is ``"cpu"`` (reference) or ``"cuda:<N>"``; GPU search
    supports ``k <= 512``.

    >>> import numpy as np, warpindex
    >>> x = np.random.rand(20000, 64).astype(np.float32)
    >>> index = warpindex.IVFFlatIndex(64, nlist=128, nprobe=8)
    >>> index.train(x); index.add(x)
    >>> scores, ids = index.search(x[:5], k=10)
    """

    def __init__(
        self,
        dimension: int,
        metric: str = "l2",
        device: str = "cpu",
        *,
        nlist: int = 1024,
        nprobe: int = 16,
        kmeans_iters: int = 20,
        seed: int = 1234,
        max_train_points: int = 256 * 1024,
        max_workspace_bytes: int = 512 << 20,
    ) -> None:
        native = _native.require()
        if isinstance(dimension, bool) or not isinstance(dimension, (int, np.integer)):
            raise TypeError("dimension must be an int")
        if dimension < 1:
            raise ValueError(f"dimension must be >= 1 (got {dimension})")
        self._index = native.NativeIVFFlatIndex(
            int(dimension), str(metric), str(device), int(nlist), int(nprobe), int(kmeans_iters), int(seed),
            int(max_train_points), int(max_workspace_bytes),
        )
        self.last_timings = None

    def __repr__(self) -> str:
        return (
            f"IVFFlatIndex(dimension={self.dimension}, metric={self.metric!r}, device={self.device!r}, "
            f"nlist={self.nlist}, nprobe={self.nprobe}, ntotal={self.ntotal})"
        )

    @property
    def nlist(self) -> int:
        return self._index.nlist

    @property
    def nprobe(self) -> int:
        return self._index.nprobe

    @nprobe.setter
    def nprobe(self, value: int) -> None:
        self._index.nprobe = int(value)

    @property
    def is_trained(self) -> bool:
        return self._index.is_trained

    def train(self, vectors) -> None:
        self._index.train(self._as_matrix(vectors, "vectors"))

    def list_sizes(self) -> np.ndarray:
        return np.asarray(self._index.list_sizes(), dtype=np.int64)

    def centroids(self) -> np.ndarray:
        return self._index.centroids()
