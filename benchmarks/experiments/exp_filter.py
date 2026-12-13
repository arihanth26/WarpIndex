# SPDX-License-Identifier: MIT
"""Phase 6: filtered search across selectivities.

Labels: 0.1% of vectors get the rare label 63; the rest get labels 0..62
uniformly. Filters select the rare label (0.1%) or the first L of 0..62
(L / 63 of the remainder). Methods:
  prefilter-flat   FlatIndex with label_mask (masked before Top-K; exact)
  prefilter-ivf    IVFFlatIndex with label_mask (nprobe fixed)
  postfilter-flat  unfiltered search for k' = ceil(1.5 k / s) then filter
                   (common baseline; may return fewer than k)
Recall is against the exact filtered oracle.
"""

from __future__ import annotations

import math

import numpy as np

from benchmarks.experiments.common import Recorder, parser, timed_search, workload
from benchmarks.runners.run_benchmark import ground_truth, recall_at_k


def main(argv=None):
    p = parser(__doc__)
    p.add_argument("--nlist", type=int, default=4096)
    p.add_argument("--nprobe", type=int, default=32)
    a = p.parse_args(argv)
    wl = workload(a)
    import warpindex

    rec = Recorder("exp_filter", a)
    n, d = wl.base.shape
    rng = np.random.default_rng(7)
    labels = rng.integers(0, 63, n).astype(np.int32)
    labels[rng.random(n) < 0.001] = 63
    ids = np.arange(n, dtype=np.int64)
    flat = warpindex.FlatIndex(d, wl.metric, a.device)
    flat.add(wl.base, ids=ids, labels=labels)
    nlist = 32 if a.quick else a.nlist
    ivf = warpindex.IVFFlatIndex(d, wl.metric, a.device, nlist=nlist)
    ivf.train(wl.base)
    ivf.add(wl.base, ids=ids, labels=labels)
    filters = [("rare", [63])] + [(f"first{L}", list(range(L))) for L in (1, 2, 4, 8, 16, 32, 63)]
    base = dict(dataset=wl.name, n=n, d=d, metric=wl.metric, k=a.k, device=a.device)
    for fname, allowed in filters:
        allowed_set = np.isin(labels, allowed)
        s = float(allowed_set.mean())
        sub = np.flatnonzero(allowed_set)
        local = ground_truth(wl.base[sub], wl.queries, a.k, wl.metric)[1]
        truth = np.where(local < 0, -1, ids[sub][local.clip(min=0)])

        def pre(index, extra):
            def run():
                def srch(q):
                    return index.search(q, a.k, labels=allowed, **extra)
                out = timed_search(srch, wl.queries, a.batch, a.reps)
                out["recall"] = float(recall_at_k(srch(wl.queries)[1], truth))
                return out
            return run

        rec.run(dict(base, method="prefilter-flat", filter=fname, selectivity=s), pre(flat, {}))
        rec.run(dict(base, method="prefilter-ivf", filter=fname, selectivity=s, nprobe=a.nprobe, filter_aware=True),
                pre(ivf, {"nprobe": min(a.nprobe, nlist)}))
        kp = min(n, int(math.ceil(1.5 * a.k / max(s, 1e-9))))

        def post():
            def srch(q):
                sc, ii = flat.search(q, kp)
                keep = np.isin(labels[np.clip(ii, 0, n - 1)], allowed) & (ii >= 0)
                out = np.full((q.shape[0], a.k), -1, np.int64)
                for r in range(q.shape[0]):
                    row = ii[r][keep[r]][: a.k]
                    out[r, : len(row)] = row
                return sc, out
            out = timed_search(srch, wl.queries, a.batch, a.reps)
            found = srch(wl.queries)[1]
            out["recall"] = float(recall_at_k(found, truth))
            out["underfilled"] = float((found < 0).any(axis=1).mean())
            out["k_prime"] = kp
            return out
        rec.run(dict(base, method="postfilter-flat", filter=fname, selectivity=s), post)
    rec.write(["method", "filter", "selectivity", "recall", "qps", "latency_p50_ms", "k_prime", "underfilled"])


if __name__ == "__main__":
    main()
