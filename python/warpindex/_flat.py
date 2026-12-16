# SPDX-License-Identifier: MIT
"""Pythonic wrappers around the native indexes (shared base + FlatIndex)."""

from __future__ import annotations

from typing import Iterable, Optional, Tuple

import numpy as np

from . import _native

ALL_LABELS = (1 << 64) - 1


def labels_to_mask(labels: Iterable[int]) -> int:
    """Bit mask for ``search(..., labels=...)``: labels must be in [0, 63]."""
    mask = 0
    for label in labels:
        label = int(label)
        if not 0 <= label <= 63:
            raise ValueError(f"label {label} outside [0, 63]")
        mask |= 1 << label
    return mask


def _check_int(name: str, v, minimum: int) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
        raise TypeError(f"{name} must be an int")
    if v < minimum:
        raise ValueError(f"{name} must be >= {minimum} (got {v})")
    return int(v)


class _IndexBase:
    """Behaviour shared by every index wrapper (wraps ``self._index``)."""

    _index = None
    last_timings: Optional[dict] = None

    @classmethod
    def _wrap(cls, native):
        obj = cls.__new__(cls)
        obj._index = native
        obj.last_timings = None
        return obj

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
        """Number of live (non-deleted) vectors."""
        return self._index.ntotal

    def __len__(self) -> int:
        return self._index.ntotal

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(dimension={self.dimension}, metric={self.metric!r}, "
                f"device={self.device!r}, ntotal={self.ntotal})")

    def stats(self) -> dict:
        return self._index.stats()

    # --------------------------------------------------------------- mutation
    def add(self, vectors, ids=None, labels=None) -> None:
        """Add an ``(n, dimension)`` array. ``ids`` (optional): unique,
        non-negative integers (otherwise consecutive IDs are assigned).
        ``labels`` (optional): per-vector labels in [0, 63] for filtering."""
        x = self._as_matrix(vectors, "vectors")
        if ids is None:
            if labels is not None:
                raise ValueError("labels need explicit ids")
            self._index.add(x)
            return
        ids = self._as_ids(ids)
        self._index.add_with_ids(x, ids)
        if labels is not None:
            self.set_labels(ids, labels)

    def set_labels(self, ids, labels) -> None:
        """Assign labels (0..63) to existing IDs (Phase 6 filtering)."""
        ids = self._as_ids(ids)
        labels = np.ascontiguousarray(np.asarray(labels), dtype=np.int32).reshape(-1)
        if labels.shape[0] != ids.shape[0]:
            raise ValueError("ids and labels must have the same length")
        self._index.set_labels(ids, labels)

    def set_tags(self, ids, indptr, tags) -> None:
        """Phase 12: replace the tags of existing IDs (GPU IVF-Flat).

        CSR layout: the tags of ``ids[i]`` are ``tags[indptr[i]:indptr[i + 1]]``
        (non-negative int32 tag ids, any order). A ``scipy.sparse.csr_matrix``
        with one row per id can be passed as ``indptr=m.indptr, tags=m.indices``.
        """
        ids = self._as_ids(ids)
        indptr = np.ascontiguousarray(np.asarray(indptr), dtype=np.int64).reshape(-1)
        tags = np.ascontiguousarray(np.asarray(tags), dtype=np.int32).reshape(-1)
        if indptr.shape[0] != ids.shape[0] + 1:
            raise ValueError("indptr must have len(ids) + 1 entries")
        self._index.set_tags(ids, indptr, tags)

    def remove(self, ids) -> int:
        """Delete IDs (unknown IDs are ignored). Returns the number deleted."""
        return int(self._index.remove_ids(self._as_ids(ids)))

    def export(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Live ``(vectors, ids, labels)`` in insertion order."""
        return self._index.export_rows()

    def save(self, path: str) -> None:
        """Write the index to ``path`` (load with ``warpindex.load``)."""
        self._index.save(str(path))

    def reset(self) -> None:
        self._index.reset()

    # ----------------------------------------------------------------- search
    def search(self, queries, k: int, *, collect_timings: bool = False, nprobe: Optional[int] = None,
               labels: Optional[Iterable[int]] = None, label_mask: Optional[int] = None,
               adaptive_ratio: float = 0.0, rerank: int = 0, tags=None, tag_exact_fraction: float = -1.0,
               tag_aware: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(scores, ids)`` of shape ``(nq, k)``.

        A 1-D ``queries`` array is a single query. Scores are float32 squared
        distances (L2) or similarities (IP / cosine), best first; ties by
        ascending ID; missing neighbours are padded with ``(+inf | -inf, -1)``.

        ``labels`` / ``label_mask`` restrict results to vectors with those
        labels. IVF indexes also accept ``nprobe`` and ``adaptive_ratio``;
        IVF-PQ accepts ``rerank``. GPU IVF-Flat accepts ``tags``: an
        ``(nq, T)`` int array (T <= 4, -1 = unused) of tags each result must
        carry (AND), with ``tag_exact_fraction`` (selectivity planner:
        negative = cost-based, else a fixed match fraction) and
        ``tag_aware`` (probe only lists holding matches); see set_tags.
        ``collect_timings=True`` (CUDA) stores
        CUDA-event phase timings in ``self.last_timings``.
        """
        k = _check_int("k", k, 1)
        q = np.asarray(queries)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        q = self._as_matrix(q, "queries")
        if nprobe is not None:
            nprobe = _check_int("nprobe", nprobe, 1)
        if labels is not None and label_mask is not None:
            raise ValueError("pass labels or label_mask, not both")
        mask = ALL_LABELS if labels is None and label_mask is None else (
            labels_to_mask(labels) if labels is not None else int(label_mask))
        if not 0 <= mask <= ALL_LABELS:
            raise ValueError("label_mask must fit in 64 bits")
        rerank = _check_int("rerank", rerank, 0)
        qt = None
        if tags is not None:
            qt = np.ascontiguousarray(np.asarray(tags), dtype=np.int32)
            if qt.ndim == 1:
                qt = qt.reshape(-1, 1)
            if qt.ndim != 2 or qt.shape[0] != q.shape[0] or not 1 <= qt.shape[1] <= 4:
                raise ValueError("tags must have shape (nq, T) with 1 <= T <= 4")
        scores, ids, timings = self._index.search(q, k, bool(collect_timings), int(nprobe or 0), mask,
                                                  float(adaptive_ratio), rerank, qt, float(tag_exact_fraction),
                                                  bool(tag_aware))
        self.last_timings = timings if collect_timings else None
        return scores, ids

    # ---------------------------------------------------------------- helpers
    def _as_matrix(self, x, name: str) -> np.ndarray:
        a = np.asarray(x)
        if a.ndim != 2:
            raise ValueError(f"{name} must be a 2-D array of shape (n, {self.dimension})")
        if a.shape[1] != self.dimension:
            raise ValueError(f"{name}: dimension mismatch (got {a.shape[1]}, index dimension is {self.dimension})")
        return np.ascontiguousarray(a, dtype=np.float32)

    @staticmethod
    def _as_ids(ids) -> np.ndarray:
        ids = np.asarray(ids)
        if ids.ndim != 1:
            raise ValueError("ids must be a 1-D array")
        if ids.size and not np.issubdtype(ids.dtype, np.integer):
            raise ValueError("ids must be integers")
        return np.ascontiguousarray(ids, dtype=np.int64)


class FlatIndex(_IndexBase):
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
        ``"cuda:0,cuda:1"`` for several devices (see ``mode``).
    mode:
        With several devices: ``"shard"`` (default; vectors split across
        devices, exact merge) or ``"replicate"`` (full copy per device, query
        batches split across them).
    max_workspace_bytes, cuda_block_size, distance_kernel, topk:
        CUDA tuning (see the README). ``distance_kernel`` "naive" and "tiled"
        give identical results; "gemm" (cuBLAS) and "gemm_tf32" (tensor
        cores) round differently, so scores differ slightly and near-ties may
        reorder (TF32: about 1e-3 relative).

    Examples
    --------
    >>> import numpy as np, warpindex
    >>> index = warpindex.FlatIndex(dimension=128, metric="l2", device="cpu")
    >>> index.add(np.random.rand(10000, 128).astype(np.float32))
    >>> distances, ids = index.search(np.random.rand(32, 128).astype(np.float32), k=10)
    """

    def __init__(self, dimension: int, metric: str = "l2", device: str = "cpu", *,
                 max_workspace_bytes: int = 512 << 20, cuda_block_size: int = 256,
                 distance_kernel: str = "tiled", topk: str = "auto", mode: str = "shard") -> None:
        native = _native.require()
        dimension = _check_int("dimension", dimension, 1)
        self._index = native.NativeFlatIndex(dimension, str(metric), str(device), int(max_workspace_bytes),
                                             int(cuda_block_size), str(distance_kernel), str(topk), str(mode))
        self.last_timings = None
