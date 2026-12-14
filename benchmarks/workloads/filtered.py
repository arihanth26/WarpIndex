# SPDX-License-Identifier: MIT
"""Filtered (tag-predicate) workloads for Phase 12.

Two sources:

* ``yfcc-10M``: the NeurIPS'23 Big-ANN filtered track (10M CLIP embeddings,
  uint8, d = 192, L2; ~200K tags; queries require 1 or 2 tags). Files are read
  from ``$WARPINDEX_DATA/yfcc100M`` in the competition formats (see
  ``scripts/datasets/download_yfcc.sh``).
* ``synthetic tags`` on any base/query set (e.g. SIFT1M): Zipf tag popularity
  and a correlation mode between tags and vector positions:

  - ``indep``: a vector carries tag t with probability p_t, independent of position;
  - ``corr``:  tag t sits on the p_t fraction of vectors with the largest
    projection on a random direction w_t, and queries come from that region;
  - ``anti``:  same tags, but each query is drawn from the opposite side
    (smallest projections), so its nearest neighbours rarely carry the tag.

A vector matches a query if it carries every query tag (AND). Ground truth is
exact over the matching vectors (``filtered_ground_truth``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

from benchmarks.workloads.datasets import data_dir


@dataclass
class FilteredWorkload:
    name: str
    base: np.ndarray                 # n x d float32
    queries: np.ndarray              # nq x d float32
    metric: str
    tag_indptr: np.ndarray           # n + 1 int64 (CSR rows = base vectors)
    tag_indices: np.ndarray          # nnz int32, sorted within each row
    query_tags: np.ndarray           # nq x T int32, -1 = unused
    gt: Optional[np.ndarray] = None  # nq x k ids (-1 = fewer matches), if supplied
    meta: Dict = field(default_factory=dict)

    def selectivity(self) -> np.ndarray:
        """Fraction of base vectors matching each query."""
        post = postings(self.tag_indptr, self.tag_indices)
        n = self.base.shape[0]
        out = np.zeros(len(self.queries))
        for q, row in enumerate(self.query_tags):
            out[q] = len(match_rows(post, row)) / n
        return out


# ------------------------------------------------------------------ helpers
def postings(indptr: np.ndarray, indices: np.ndarray) -> Dict[int, np.ndarray]:
    """tag -> sorted base rows carrying it."""
    rows = np.repeat(np.arange(len(indptr) - 1, dtype=np.int64), np.diff(indptr))
    order = np.argsort(indices, kind="stable")
    tags_sorted, rows_sorted = indices[order], rows[order]
    uniq, start = np.unique(tags_sorted, return_index=True)
    ends = np.append(start[1:], len(tags_sorted))
    return {int(t): rows_sorted[s:e] for t, s, e in zip(uniq, start, ends)}


def match_rows(post: Dict[int, np.ndarray], qtags: np.ndarray) -> np.ndarray:
    """Base rows carrying every tag of one query (AND)."""
    tags = [int(t) for t in qtags if t >= 0]
    if not tags:
        raise ValueError("query without tags")
    lists = sorted((post.get(t, np.empty(0, dtype=np.int64)) for t in tags), key=len)
    out = lists[0]
    for other in lists[1:]:  # binary-search the short list in the long one: O(m log n)
        if len(out) == 0:
            break
        pos = np.searchsorted(other, out)
        pos[pos == len(other)] = 0
        out = out[other[pos] == out] if len(other) else out[:0]
    return out


def filtered_ground_truth(base: np.ndarray, queries: np.ndarray, indptr: np.ndarray, indices: np.ndarray,
                          query_tags: np.ndarray, k: int, metric: str) -> np.ndarray:
    """Exact top-k over the vectors that match each query (ids = base rows;
    -1 when fewer than k match). Float64 scores, ties to the smaller row."""
    post = postings(indptr, indices)
    out = np.full((len(queries), k), -1, dtype=np.int64)
    for q in range(len(queries)):
        rows = match_rows(post, query_tags[q])
        if len(rows) == 0:
            continue
        x = base[rows].astype(np.float64)
        qv = queries[q].astype(np.float64)
        if metric == "l2":
            s = ((x - qv) ** 2).sum(1)
        elif metric == "inner_product":
            s = -(x @ qv)
        else:
            s = -(x @ qv) / np.maximum(np.linalg.norm(x, axis=1) * np.linalg.norm(qv), 1e-30)
        kk = min(k, len(rows))
        part = np.argpartition(s, kk - 1)[:kk] if len(rows) > kk else np.arange(len(rows))
        part = part[np.lexsort((rows[part], s[part]))]
        out[q, :kk] = rows[part]
    return out


def recall_filtered(found: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Per-query recall against ground truth that may hold -1 (fewer matches).
    A query with no matches has recall 1 if nothing was returned."""
    out = np.empty(len(gt))
    for q in range(len(gt)):
        truth = set(int(i) for i in gt[q] if i >= 0)
        got = set(int(i) for i in found[q] if i >= 0)
        out[q] = 1.0 if not truth and not got else len(truth & got) / max(len(truth), 1)
    return out


# ------------------------------------------------------------- synthetic
def make_synthetic_tags(base: np.ndarray, n_tags: int = 200, p_max: float = 0.5, p_min: float = 1e-5,
                        mode: str = "indep", seed: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Tags for every base vector. Popularity p_t falls geometrically from
    p_max to p_min (a Zipf-like ladder that spans the selectivity range).
    Returns (indptr, indices, popularity, directions)."""
    if mode not in ("indep", "corr", "anti"):
        raise ValueError("mode must be indep, corr or anti")
    rs = np.random.RandomState(seed)
    n, d = base.shape
    pop = np.geomspace(p_max, p_min, n_tags)
    dirs = rs.randn(n_tags, d).astype(np.float32)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    centred = base - base.mean(0, keepdims=True)
    rows_per_tag = []
    for t in range(n_tags):
        m = max(1, int(round(pop[t] * n)))
        if mode == "indep":
            rows = rs.choice(n, m, replace=False)
        else:
            proj = centred @ dirs[t]
            rows = np.argpartition(-proj, m - 1)[:m]
        rows_per_tag.append(np.sort(rows))
    tag_of = np.concatenate([np.full(len(r), t, dtype=np.int32) for t, r in enumerate(rows_per_tag)])
    row_of = np.concatenate(rows_per_tag).astype(np.int64)
    order = np.lexsort((tag_of, row_of))
    row_of, tag_of = row_of[order], tag_of[order]
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.add.at(indptr, row_of + 1, 1)
    np.cumsum(indptr, out=indptr)
    return indptr, tag_of, pop, dirs


def make_synthetic_queries(base: np.ndarray, queries: np.ndarray, indptr: np.ndarray, indices: np.ndarray,
                           pop: np.ndarray, dirs: np.ndarray, mode: str, per_tag: int = 5, two_tag_frac: float = 0.0,
                           seed: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """Query vectors and 1-tag (optionally 2-tag) predicates covering every
    tag's selectivity. indep: the dataset's own queries. corr: a perturbed
    base vector that carries the tag. anti: a perturbed base vector from the
    opposite side of the tag's direction (far from its matches)."""
    rs = np.random.RandomState(seed)
    n, d = base.shape
    post = postings(indptr, indices)
    centred = base - base.mean(0, keepdims=True)
    scale = float(np.std(base)) * 0.05
    qv, qt = [], []
    n_tags = len(pop)
    for t in range(n_tags):
        rows = post.get(t)
        if rows is None or len(rows) == 0:
            continue
        for j in range(per_tag):
            if mode == "indep":
                v = queries[rs.randint(len(queries))]
            elif mode == "corr":
                v = base[rows[rs.randint(len(rows))]] + rs.randn(d).astype(np.float32) * scale
            else:
                proj = centred @ dirs[t]
                far = np.argpartition(proj, 99)[:100]
                v = base[far[rs.randint(len(far))]] + rs.randn(d).astype(np.float32) * scale
            tags = [t, -1]
            if two_tag_frac > 0 and rs.rand() < two_tag_frac:
                tags[1] = int(rs.randint(0, max(1, n_tags // 4)))  # AND with a common tag
                if tags[1] == t:
                    tags[1] = -1
            qv.append(np.asarray(v, dtype=np.float32))
            qt.append(tags)
    return np.stack(qv).astype(np.float32), np.asarray(qt, dtype=np.int32)


# ------------------------------------------------------------------ YFCC
def _xbin(path: str, dtype, maxn: int = -1) -> np.ndarray:
    n, d = (int(v) for v in np.fromfile(path, dtype=np.uint32, count=2))
    if maxn > 0:
        n = min(n, maxn)
    return np.memmap(path, dtype=dtype, mode="r", offset=8, shape=(n, d))


def _sort_rows(indptr: np.ndarray, indices: np.ndarray) -> np.ndarray:
    rows = np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))
    return indices[np.lexsort((indices, rows))]


def yfcc_dir() -> str:
    return os.path.join(data_dir(), "yfcc100M")


def yfcc_available() -> bool:
    need = ("base.10M.u8bin", "base.metadata.10M.spmat", "query.public.100K.u8bin",
            "query.metadata.public.100K.spmat", "GT.public.ibin")
    return all(os.path.exists(os.path.join(yfcc_dir(), f)) for f in need)


def load_yfcc(max_base: Optional[int] = None, max_queries: Optional[int] = None) -> FilteredWorkload:
    """YFCC-10M filtered track. With max_base < 10M the official ground truth no
    longer applies; it is recomputed exactly over the subset."""
    d = yfcc_dir()
    nb = max_base or -1
    base_u8 = _xbin(os.path.join(d, "base.10M.u8bin"), np.uint8, nb)
    q_u8 = _xbin(os.path.join(d, "query.public.100K.u8bin"), np.uint8, max_queries or -1)
    base = np.empty(base_u8.shape, dtype=np.float32)
    for i in range(0, base.shape[0], 1 << 20):  # chunked uint8 -> float32
        base[i:i + (1 << 20)] = base_u8[i:i + (1 << 20)]
    queries = np.asarray(q_u8, dtype=np.float32)
    with open(os.path.join(d, "base.metadata.10M.spmat"), "rb") as f:
        nrow, _, nnz = (int(v) for v in np.fromfile(f, dtype=np.int64, count=3))
        indptr = np.fromfile(f, dtype=np.int64, count=nrow + 1)
        indices = np.fromfile(f, dtype=np.int32, count=nnz)
    if base.shape[0] < nrow:
        indptr = indptr[:base.shape[0] + 1].copy()
        indices = indices[:indptr[-1]].copy()
    indices = _sort_rows(indptr, indices)
    with open(os.path.join(d, "query.metadata.public.100K.spmat"), "rb") as f:
        qrow, _, qnnz = (int(v) for v in np.fromfile(f, dtype=np.int64, count=3))
        qptr = np.fromfile(f, dtype=np.int64, count=qrow + 1)
        qind = np.fromfile(f, dtype=np.int32, count=qnnz)
    nq = queries.shape[0]
    qtags = np.full((nq, 2), -1, dtype=np.int32)
    for q in range(nq):
        t = np.sort(qind[qptr[q]:qptr[q + 1]])[:2]
        qtags[q, :len(t)] = t
    gt = None
    if base.shape[0] == nrow:
        with open(os.path.join(d, "GT.public.ibin"), "rb") as f:
            n, k = (int(v) for v in np.fromfile(f, dtype=np.uint32, count=2))
            gt = np.fromfile(f, dtype=np.int32, count=n * k).reshape(n, k)[:nq].astype(np.int64)
    else:
        gt = filtered_ground_truth(base, queries, indptr, indices, qtags, 10, "l2")
    return FilteredWorkload("yfcc-10M" if base.shape[0] == nrow else f"yfcc-{base.shape[0]}", base, queries, "l2",
                            indptr, indices, qtags, gt, {"source": d})
