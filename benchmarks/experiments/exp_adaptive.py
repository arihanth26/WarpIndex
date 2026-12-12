# SPDX-License-Identifier: MIT
"""Phase 5: adaptive probing vs fixed nprobe (IVF-Flat).

For each fixed nprobe and each adaptive ratio (with nprobe as the cap), record
recall@k, QPS and the mean number of lists actually probed per query (the
rule is replayed in NumPy on the centroid scores, matching ivf_common.hpp).
"""

from __future__ import annotations

import numpy as np

from benchmarks.experiments.common import Recorder, parser, recall, timed_search, workload


def coarse_scores(q, cents, metric):
    if metric == "l2":
        return ((q[:, None, :].astype(np.float64) - cents[None]) ** 2).sum(-1)
    if metric == "cosine":
        qn = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-30)
        cn = cents / np.maximum(np.linalg.norm(cents, axis=1, keepdims=True), 1e-30)
        return qn @ cn.T
    return q @ cents.T


def probes_used(scores, metric, nprobe, ratio):
    order = np.sort(scores, axis=1) if metric == "l2" else -np.sort(-scores, axis=1)
    top = order[:, :nprobe]
    if ratio <= 0:
        return float(nprobe)
    best = top[:, :1]
    keep = top <= best * (1 + ratio) if metric == "l2" else top >= best - ratio * np.abs(best)
    # count = leading run of kept entries
    first_drop = np.where(~keep, np.arange(nprobe)[None, :], nprobe).min(axis=1)
    return float(np.maximum(first_drop, 1).mean())


def main(argv=None):
    p = parser(__doc__)
    p.add_argument("--nlist", type=int, default=4096)
    p.add_argument("--nprobes", default="4,8,16,32,64,128")
    p.add_argument("--ratios", default="0.02,0.05,0.1,0.2,0.4")
    a = p.parse_args(argv)
    wl = workload(a)
    import warpindex

    rec = Recorder("exp_adaptive", a)
    n, d = wl.base.shape
    nlist = 32 if a.quick else a.nlist
    idx = warpindex.IVFFlatIndex(d, wl.metric, a.device, nlist=nlist)
    idx.train(wl.base)
    idx.add(wl.base)
    truth = wl.truth(a.k)
    sc = coarse_scores(wl.queries, idx.centroids().astype(np.float64), wl.metric)
    base = dict(dataset=wl.name, n=n, d=d, metric=wl.metric, k=a.k, nlist=nlist, device=a.device)
    nprobes = [x for x in (int(v) for v in a.nprobes.split(",")) if x <= nlist]
    for npb in nprobes:
        for ratio in [0.0] + [float(r) for r in a.ratios.split(",")]:
            def run(npb=npb, ratio=ratio):
                def s(q):
                    return idx.search(q, a.k, nprobe=npb, adaptive_ratio=ratio)
                out = timed_search(s, wl.queries, a.batch, a.reps)
                out["recall"] = recall(s(wl.queries)[1], truth)
                out["mean_probes"] = probes_used(sc, wl.metric, npb, ratio)
                return out
            rec.run(dict(base, method="adaptive" if ratio > 0 else "fixed", nprobe=npb, ratio=ratio,
                         params=f"nprobe<={npb},ratio={ratio}"), run)
    rec.write(["method", "nprobe", "ratio", "mean_probes", "recall", "qps"])


if __name__ == "__main__":
    main()
