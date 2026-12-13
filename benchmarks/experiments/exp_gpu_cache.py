# SPDX-License-Identifier: MIT
"""Phase 4 on the GPU: a real IVF list cache vs all lists resident.

For each capacity (fraction of the index) and policy (lru, gdsf, static):
build an IVF-Flat index with gpu_cache_bytes = capacity (same centroids as the
resident index), warm it with warm-up queries, then search a list-skewed query
stream (Zipf over lists, as in exp_cache) and record QPS, hit rate, bytes
copied host->GPU per query, and whether results equal the resident index.
"""

from __future__ import annotations

import numpy as np

from benchmarks.experiments.common import Recorder, Skip, cuda_available, parser, timed_search, workload
from benchmarks.experiments.exp_cache import list_skewed_queries


def main(argv=None):
    p = parser(__doc__)
    p.add_argument("--nlist", type=int, default=4096)
    p.add_argument("--nprobe", type=int, default=16)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--capacities", default="0.05,0.1,0.2,0.4")
    p.add_argument("--stream-queries", type=int, default=4096)
    a = p.parse_args(argv)
    import warpindex

    rec = Recorder("exp_gpu_cache", a)
    if not cuda_available():
        rec.run({"method": "gpu-cache"}, lambda: (_ for _ in ()).throw(Skip("needs a CUDA build and GPU")))
        rec.write(["method"])
        return
    if not a.device.startswith("cuda"):
        a.device = "cuda:0"
    wl = workload(a)
    if a.quick:
        a.device = "cuda:0"
    n, d = wl.base.shape
    nlist = 32 if a.quick else a.nlist
    nq = 256 if a.quick else a.stream_queries
    npb = min(a.nprobe, nlist)
    caps = a.capacities
    if a.quick:  # tiny index: slots must still hold one query's probes
        npb, caps = 4, "0.3,0.6"
    resident = warpindex.IVFFlatIndex(d, wl.metric, a.device, nlist=nlist)
    resident.train(wl.base)
    resident.add(wl.base)
    list_of = np.concatenate([resident.probe_lists(wl.base[i:i + 65536], 1)[:, 0] for i in range(0, n, 65536)])
    q = list_skewed_queries(wl.base, list_of, nlist, nq, a.alpha, 11)
    warm = list_skewed_queries(wl.base, list_of, nlist, max(nq // 4, 1), a.alpha, 11)
    ref_s, ref_i = resident.search(q, a.k, nprobe=npb)
    total = int(sum(resident.list_sizes())) * d * 4
    base = dict(dataset=wl.name, n=n, d=d, metric=wl.metric, nlist=nlist, nprobe=npb, alpha=a.alpha, k=a.k,
                batch=a.batch, device=a.device)

    def res_run():
        out = timed_search(lambda b: resident.search(b, a.k, nprobe=npb), q, a.batch, a.reps)
        out["device_bytes"] = resident.stats()["device_bytes"]
        return out
    rec.run(dict(base, method="resident", policy="all-resident", capacity_frac=1.0, params="resident"), res_run)
    for frac in (float(c) for c in caps.split(",")):
        for pol in ("lru", "gdsf", "static"):
            def run(frac=frac, pol=pol):
                idx = warpindex.IVFFlatIndex(d, wl.metric, a.device, nlist=nlist, gpu_cache_bytes=int(frac * total),
                                             cache_policy=pol)
                idx.set_centroids(resident.centroids())
                idx.add(wl.base)
                idx.warm_cache(warm, npb)
                idx.reset_cache_stats()
                s, i = idx.search(q, a.k, nprobe=npb)
                exact = float((i == ref_i).mean())
                idx.reset_cache_stats()
                out = timed_search(lambda b: idx.search(b, a.k, nprobe=npb), q, a.batch, a.reps)
                st = idx.cache_stats()
                looked = st["hits"] + st["misses"]
                searched = (a.reps * len(q) + a.batch)  # timed passes + warm-up batch
                out.update(hit_rate=st["hits"] / looked if looked else 0.0, slots=st["slots"], pinned=st["pinned"],
                           bytes_per_query=st["bytes_h2d"] / searched, chunks=st["chunks"],
                           same_ids_as_resident=exact, device_bytes=idx.stats()["device_bytes"])
                return out
            rec.run(dict(base, method=pol, policy=pol, capacity_frac=frac, params=f"cap={frac}"), run)
    rec.write(["policy", "capacity_frac", "qps", "hit_rate", "bytes_per_query", "same_ids_as_resident",
               "device_bytes"])


if __name__ == "__main__":
    main()
