# SPDX-License-Identifier: MIT
"""Pythonic wrapper around the native flat index."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from . import _native


class FlatIndex:
    """Exact (brute-force) vector index.

    Parameters
    ----------
    dimension:
        Embedding dimension (>= 1).
    metric:
        ``"l2"`` (squared Euclidean, smaller is better), ``"inner_product"`` /
        ``"ip"`` or ``"cosine"`` (larger is better).
    device:
        ``"cpu"``, ``"cuda:<N>"``, or a comma-separated list such as
        ``"cuda:0,cuda:1"`` to shard the vectors across devices (exact: results
        equal a single-device index). CUDA requires a CUDA-enabled build.
    max_workspace_bytes:
        CUDA only: bound on temporary device memory per search call.
    cuda_block_size:
        CUDA only: threads per block for the naive distance kernels.
    distance_kernel:
        CUDA only: ``"tiled"`` (default, Phase 1 shared-memory kernel) or
        ``"naive"`` (Phase 0 reference kernel). Both give bit-identical scores.
    topk:
        CUDA only: ``"auto"`` (default: fused scoring + selection for k <= 64,
        bitonic chunk select for k <= 512, else full sort), ``"fused"``,
        ``"bitonic"`` or ``"sort"`` (Phase 0 CUB sort). Identical results.

    Examples
    --------
    >>> import numpy as np, warpindex
    >>> index = warpindex.FlatIndex(dimension=128, metric="l2", device="cpu")
    >>> index.add(np.random.rand(10000, 128).astype(np.float32))
    >>> distances, ids = index.search(np.random.rand(32, 128).astype(np.float32), k=10)
    """

    def __init__(
        self,
        dimension: int,
        metric: str = "l2",
        device: str = "cpu",
        *,
        max_workspace_bytes: int = 512 << 20,
        cuda_block_size: int = 256,
        distance_kernel: str = "tiled",
        topk: str = "auto",
    ) -> None:
        native = _native.require()
        if isinstance(dimension, bool) or not isinstance(dimension, (int, np.integer)):
            raise TypeError("dimension must be an int")
        if dimension < 1:
            raise ValueError(f"dimension must be >= 1 (got {dimension})")
        self._index = native.NativeFlatIndex(
            int(dimension), str(metric), str(device), int(max_workspace_bytes), int(cuda_block_size),
            str(distance_kernel),
            str(topk),
        )
        self.last_timings: Optional[dict] = None

    # ------------------------------------------------------------------ info
    @property
    def dimension(self) -> int:
        return self._index.dimension

    @property
    def metric(self) -> str:
        return self._index.metric

    @property
    def device(self) -> str:
        return self._index.device

    @property
    def ntotal(self) -> int:
        return self._index.ntotal

    def __len__(self) -> int:
        return self._index.ntotal

    def __repr__(self) -> str:
        return (
            f"FlatIndex(dimension={self.dimension}, metric={self.metric!r}, "
            f"device={self.device!r}, ntotal={self.ntotal})"
        )

    def stats(self) -> dict:
        return self._index.stats()

    # --------------------------------------------------------------- mutation
    def add(self, vectors, ids=None) -> None:
        """Add an ``(n, dimension)`` array. ``ids`` (optional) must be unique,
        non-negative integers; otherwise IDs are assigned consecutively."""
        x = self._as_matrix(vectors, "vectors")
        if ids is None:
            self._index.add(x)
        else:
            ids = np.asarray(ids)
            if ids.ndim != 1:
                raise ValueError("ids must be a 1-D array")
            if ids.size and not np.issubdtype(ids.dtype, np.integer):
                raise ValueError("ids must be integers")
            self._index.add_with_ids(x, np.ascontiguousarray(ids, dtype=np.int64))

    def reset(self) -> None:
        self._index.reset()

    # ----------------------------------------------------------------- search
    def search(
        self, queries, k: int, *, collect_timings: bool = False, nprobe: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(scores, ids)`` of shape ``(nq, k)``.

        A 1-D ``queries`` array is treated as a single query. Scores are float32
        squared distances (L2) or similarities (IP / cosine), best first; ties
        are broken by ascending ID; missing neighbours are padded with
        ``(+inf | -inf, -1)``. With ``collect_timings=True`` (CUDA only) the
        per-phase CUDA-event timings are stored in ``self.last_timings``.
        """
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
            raise TypeError("k must be an int")
        q = np.asarray(queries)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        q = self._as_matrix(q, "queries")
        if nprobe is not None and (isinstance(nprobe, bool) or not isinstance(nprobe, (int, np.integer)) or nprobe < 1):
            raise ValueError("nprobe must be a positive int")
        scores, ids, timings = self._index.search(q, int(k), bool(collect_timings), int(nprobe or 0))
        self.last_timings = timings if collect_timings else None
        return scores, ids

    # ---------------------------------------------------------------- helpers
    def _as_matrix(self, x, name: str) -> np.ndarray:
        a = np.asarray(x)
        if a.ndim != 2:
            raise ValueError(f"{name} must be a 2-D array of shape (n, {self.dimension})")
        if a.shape[1] != self.dimension:
            raise ValueError(
                f"{name}: dimension mismatch (got {a.shape[1]}, index dimension is {self.dimension})"
            )
        # Copies only if the input is not already C-contiguous float32.
        return np.ascontiguousarray(a, dtype=np.float32)
