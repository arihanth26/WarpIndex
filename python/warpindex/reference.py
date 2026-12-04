# SPDX-License-Identifier: MIT
"""Independent NumPy reference implementation of WarpIndex exact search.

This module is a *second oracle*, written separately from the C++ reference
(src/cpu/) so that the two can cross-validate each other. It deliberately
favours clarity over speed: scores are computed in float64 one query at a
time, rounded once to float32, and ordered with a stable lexicographic sort.

It implements exactly the contract documented in
docs/architecture/INDEX_INTERFACE.md:

* ``l2``            -> squared Euclidean distance, ascending
* ``inner_product`` -> inner product, descending
* ``cosine``        -> cosine similarity, descending; 0.0 if either norm is 0
* equal float32 scores -> ascending ID
* ``k > n``         -> trailing slots padded with (worst score, -1)
* non-finite inputs, wrong dimensions, ``k < 1``, duplicate or negative IDs
  -> ``ValueError``

Do not use this module for benchmarking; see
``benchmarks/baselines/numpy_flat.py`` for the float32/BLAS NumPy baseline.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

__all__ = ["METRICS", "canonical_metric", "pairwise_scores", "exact_search", "worst_score"]

METRICS = ("l2", "inner_product", "cosine")

_ALIASES = {
    "l2": "l2",
    "euclidean": "l2",
    "sqeuclidean": "l2",
    "inner_product": "inner_product",
    "ip": "inner_product",
    "dot": "inner_product",
    "cosine": "cosine",
    "cos": "cosine",
}


def canonical_metric(metric: str) -> str:
    """Return the canonical metric name or raise ``ValueError``."""
    try:
        return _ALIASES[metric.lower()]
    except (KeyError, AttributeError):
        raise ValueError(
            f"unknown metric {metric!r} (expected one of: {', '.join(METRICS)})"
        ) from None


def higher_is_better(metric: str) -> bool:
    return canonical_metric(metric) != "l2"


def worst_score(metric: str) -> np.float32:
    return np.float32(-np.inf if higher_is_better(metric) else np.inf)


def _as_matrix(x, name: str, dim: Optional[int] = None) -> np.ndarray:
    a = np.asarray(x)
    if a.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array (got {a.ndim}-D)")
    if dim is not None and a.shape[1] != dim:
        raise ValueError(f"{name}: dimension mismatch (got {a.shape[1]}, expected {dim})")
    if a.shape[1] == 0:
        raise ValueError(f"{name}: dimension must be >= 1")
    a = a.astype(np.float32, copy=False)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name}: contains non-finite values")
    return a


def pairwise_scores(queries, base, metric: str = "l2") -> np.ndarray:
    """Return the (nq, n) float32 score matrix, computed in float64."""
    metric = canonical_metric(metric)
    q = _as_matrix(queries, "queries").astype(np.float64)
    x = _as_matrix(base, "base", q.shape[1]).astype(np.float64)
    out = np.empty((q.shape[0], x.shape[0]), dtype=np.float64)
    if metric == "cosine":
        xn = np.sqrt(np.sum(x * x, axis=1))
    for i in range(q.shape[0]):
        if metric == "l2":
            diff = x - q[i]
            out[i] = np.sum(diff * diff, axis=1)
        elif metric == "inner_product":
            out[i] = np.sum(x * q[i], axis=1)
        else:
            qn = np.sqrt(np.sum(q[i] * q[i]))
            dots = np.sum(x * q[i], axis=1)
            denom = qn * xn
            with np.errstate(invalid="ignore", divide="ignore"):
                out[i] = np.where(denom == 0.0, 0.0, dots / np.where(denom == 0.0, 1.0, denom))
    return out.astype(np.float32)


def _validate_ids(ids, n: int) -> np.ndarray:
    if ids is None:
        return np.arange(n, dtype=np.int64)
    ids = np.asarray(ids)
    if ids.ndim != 1 or ids.shape[0] != n:
        raise ValueError(f"ids: expected a 1-D array of {n} IDs")
    if not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("ids must be integers")
    ids = ids.astype(np.int64)
    if np.any(ids < 0):
        raise ValueError("ids: IDs must be >= 0 (-1 is reserved)")
    if np.unique(ids).shape[0] != n:
        raise ValueError("ids: duplicate IDs")
    return ids


def exact_search(
    base, queries, k: int, metric: str = "l2", ids=None
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact k-NN search.

    Returns ``(scores, ids)`` with shapes ``(nq, k)``, dtypes float32 / int64.
    """
    metric = canonical_metric(metric)
    if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or k < 1:
        raise ValueError(f"k must be an integer >= 1 (got {k!r})")
    k = int(k)
    q = _as_matrix(queries, "queries")
    b = np.asarray(base)
    if b.ndim == 2 and b.shape[0] == 0:
        x = np.zeros((0, q.shape[1]), dtype=np.float32)
        if b.shape[1] != q.shape[1]:
            raise ValueError("base: dimension mismatch")
    else:
        x = _as_matrix(b, "base", q.shape[1])
    n = x.shape[0]
    vid = _validate_ids(ids, n)

    nq = q.shape[0]
    out_s = np.full((nq, k), worst_score(metric), dtype=np.float32)
    out_i = np.full((nq, k), -1, dtype=np.int64)
    if n == 0 or nq == 0:
        return out_s, out_i

    scores = pairwise_scores(q, x, metric)
    keep = min(k, n)
    sign = -1.0 if higher_is_better(metric) else 1.0
    for i in range(nq):
        s = scores[i]
        # Primary key: score (best first); secondary: ID ascending. lexsort is
        # stable and compares -0.0 == +0.0, matching the C++ comparator.
        order = np.lexsort((vid, sign * s.astype(np.float64)))[:keep]
        out_s[i, :keep] = s[order]
        out_i[i, :keep] = vid[order]
    return out_s, out_i
