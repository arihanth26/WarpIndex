# SPDX-License-Identifier: MIT
"""NumPy exact-search baseline (float32, BLAS matmul + argpartition).

This is a *performance* baseline, distinct from the float64 correctness oracle
in ``warpindex.reference``. Scores use the BLAS-friendly expansions
    L2(q, x) = |q|^2 - 2 q.x + |x|^2      (clamped at 0)
    cos(q, x) = q.x / (|q| |x|)           (0 where a norm is 0)
which are faster but less accurate than direct differences; recall is
therefore measured against the oracle, not assumed. Ties are broken by
ascending ID to match the WarpIndex contract. Queries are processed in chunks
so the temporary (chunk x n) score matrix stays within ``max_chunk_bytes``.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from .base import SearchBackend


class NumpyFlat(SearchBackend):
    name = "numpy-flat"
    kind = "exact"

    def __init__(self, metric: str, device: str = "cpu", max_chunk_bytes: int = 256 << 20) -> None:
        if device != "cpu":
            from .base import BaselineUnavailable

            raise BaselineUnavailable("numpy-flat runs on the CPU only")
        super().__init__(metric, device)
        self.max_chunk_bytes = max_chunk_bytes
        self.base = np.zeros((0, 0), np.float32)

    def build(self, base: np.ndarray) -> None:
        self.base = np.ascontiguousarray(base, dtype=np.float32)
        self.sq_norms = np.einsum("ij,ij->i", self.base, self.base)
        self.norms = np.sqrt(self.sq_norms)

    def memory_bytes(self):
        return {"host": int(self.base.nbytes + self.sq_norms.nbytes + self.norms.nbytes), "device": 0}

    def _scores(self, q: np.ndarray) -> np.ndarray:
        dots = q @ self.base.T
        if self.metric == "l2":
            s = np.einsum("ij,ij->i", q, q)[:, None] - 2.0 * dots + self.sq_norms[None, :]
            return np.maximum(s, 0.0, out=s)
        if self.metric == "inner_product":
            return dots
        qn = np.sqrt(np.einsum("ij,ij->i", q, q))[:, None]
        denom = qn * self.norms[None, :]
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(denom == 0.0, np.float32(0.0), dots / np.where(denom == 0, 1, denom))

    def search(self, queries: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        q = np.ascontiguousarray(queries, dtype=np.float32)
        nq, n = q.shape[0], self.base.shape[0]
        higher = self.metric != "l2"
        out_s = np.full((nq, k), -np.inf if higher else np.inf, np.float32)
        out_i = np.full((nq, k), -1, np.int64)
        if n == 0:
            return out_s, out_i
        keep = min(k, n)
        chunk = max(1, self.max_chunk_bytes // max(1, 4 * n))
        ids = np.arange(n, dtype=np.int64)
        for lo in range(0, nq, chunk):
            s = self._scores(q[lo : lo + chunk]).astype(np.float32, copy=False)
            key = -s if higher else s
            for r in range(s.shape[0]):
                if keep < n:
                    # argpartition, then widen to include every score tied with the
                    # k-th so the ID tie-break is exact.
                    part = np.argpartition(key[r], keep - 1)[:keep]
                    kth = key[r, part].max()
                    cand = np.nonzero(key[r] <= kth)[0]
                else:
                    cand = ids
                order = cand[np.lexsort((cand, key[r, cand]))][:keep]
                out_s[lo + r, :keep] = s[r, order]
                out_i[lo + r, :keep] = order
        return out_s, out_i
