# SPDX-License-Identifier: MIT
"""Phase 4: which IVF lists to keep on the GPU (trace-driven).

1. Build an IVF-Flat index; list sizes in bytes = vectors * d * 4.
2. Generate query streams: stationary Zipf(alpha) popularity over database
   rows (alpha in --alphas) and a shifting stream (popularity permuted every
   phase).
3. Record probe traces (probe_lists, nprobe + prefetch extra lists).
4. Replay each trace through every policy (warpindex.caching) at capacities
   that are fractions of the index; transfer cost from the measured pinned
   H2D bandwidth (or --bandwidth when no GPU).
"""

from __future__ import annotations

import numpy as np

from benchmarks.experiments.common import Recorder, cuda_available, parser, workload
from benchmarks.workloads import synthetic


def main(argv=None):
    p = parser(__doc__)
    p.add_argument("--nlist", type=int, default=1024)
    p.add_argument("--nprobe", type=int, default=16)
    p.add_argument("--prefetch", type=int, default=4)
    p.add_argument("--alphas", default="0.6,0.9,1.1,1.4")
    p.add_argument("--capacities", default="0.02,0.05,0.1,0.2,0.4")
    p.add_argument("--stream-queries", type=int, default=20000)
    p.add_argument("--bandwidth", type=float, default=0.0, help="GB/s; 0 = measure (CUDA) or 20")
    a = p.parse_args(argv)
    import warpindex
    from warpindex import caching

    wl = workload(a)
    rec = Recorder("exp_cache", a)
    n, d = wl.base.shape
    nlist = 32 if a.quick else a.nlist
    nq = 512 if a.quick else a.stream_queries
    idx = warpindex.IVFFlatIndex(d, wl.metric, a.device, nlist=nlist)
    idx.train(wl.base)
    idx.add(wl.base)
    sizes = [int(s) * d * 4 for s in idx.list_sizes()]
    total = sum(sizes)
    bw = a.bandwidth or (warpindex.measure_h2d_bandwidth(256 << 20, int(a.device.split(":")[1]))
                         if a.device.startswith("cuda") and cuda_available() else 20.0)
    npb = min(a.nprobe, nlist)
    extra = min(a.prefetch, nlist - npb)

    def stream(kind, alpha, seed):
        if kind == "zipf":
            return synthetic.zipfian_queries(wl.base, nq, seed, alpha=alpha, similarity=0.9)
        parts = [synthetic.zipfian_queries(wl.base, nq // 4, seed + 100 * ph, alpha=alpha, similarity=0.9)
                 for ph in range(4)]
        return np.concatenate(parts)

    streams = [("zipf", float(al)) for al in a.alphas.split(",")] + [("shift", 1.1)]
    for kind, alpha in streams:
        q = stream(kind, alpha, 11)
        warm = stream(kind, alpha, 12)[: nq // 5]
        probes = idx.probe_lists(q, npb + extra)
        batches = caching.batches_from_probes(probes, a.batch, npb)
        pref = [probes[i:i + a.batch, npb:].reshape(-1).tolist() for i in range(0, len(probes), a.batch)] if extra else None
        warm_b = caching.batches_from_probes(idx.probe_lists(warm, npb), a.batch)
        for frac in (float(c) for c in a.capacities.split(",")):
            cap = int(frac * total)
            for pol in caching.POLICIES:
                for pf in ((False, True) if pref is not None and pol in ("lru", "gdsf") else (False,)):
                    def run(pol=pol, pf=pf, cap=cap):
                        r = caching.simulate(pol, batches, sizes, cap, bandwidth_gbps=bw, warmup=warm_b,
                                             prefetch_batches=pref if pf else None)
                        out = r.summary()
                        out["no_cache_ms"] = sum(sizes[i] for b in batches for i in set(b)) / (bw * 1e6)
                        return out
                    rec.run(dict(dataset=wl.name, stream=kind, alpha=alpha, capacity_frac=frac, policy=pol,
                                 prefetch=pf, nprobe=npb, nlist=nlist, bandwidth_gbps=bw, method=pol,
                                 params=f"{kind} a={alpha} cap={frac} pf={pf}"), run)
    rec.write(["stream", "alpha", "capacity_frac", "policy", "prefetch", "hit_rate", "bytes_moved", "modelled_ms",
               "batch_ms_p99"])


if __name__ == "__main__":
    main()
