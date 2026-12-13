# SPDX-License-Identifier: MIT
"""Phase 4: which IVF lists to keep on the GPU (trace-driven).

1. Build an IVF-Flat index; list sizes in bytes = vectors * d * 4; record the
   list of every base vector (probe_lists(base, 1)).
2. Query streams with list-level skew: each query picks a list from a
   Zipf(alpha) distribution over a random ranking of the lists, then a random
   member vector of that list plus small noise. "shift" re-ranks the lists
   every quarter of the stream (popularity drift).
3. Probe traces: probe_lists(queries, nprobe + prefetch); batches of
   --cache-batch queries (small, so a batch touches a fraction of the lists).
4. Replay through every policy (warpindex.caching) at capacities that are
   fractions of the index; transfer cost from the measured pinned H2D bandwidth
   (or --bandwidth without a GPU). Prefetch = the next-ranked lists.
"""

from __future__ import annotations

import numpy as np

from benchmarks.experiments.common import Recorder, cuda_available, parser, workload


def list_skewed_queries(base, list_of, nlist, n, alpha, seed, phases=1):
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(list_of == l) for l in range(nlist)]
    nonempty = np.array([l for l in range(nlist) if len(members[l])])
    w = 1.0 / np.arange(1, len(nonempty) + 1) ** alpha
    w /= w.sum()
    out = np.empty((n, base.shape[1]), np.float32)
    per = int(np.ceil(n / phases))
    scale = float(np.std(base)) * 0.01
    for ph in range(phases):
        ranking = rng.permutation(nonempty)
        lo, hi = ph * per, min(n, (ph + 1) * per)
        lists = ranking[rng.choice(len(ranking), size=hi - lo, p=w)]
        for i, l in zip(range(lo, hi), lists):
            out[i] = base[members[l][rng.integers(len(members[l]))]] + scale * rng.standard_normal(base.shape[1])
    return out


def main(argv=None):
    p = parser(__doc__)
    p.add_argument("--nlist", type=int, default=4096)
    p.add_argument("--nprobe", type=int, default=16)
    p.add_argument("--prefetch", type=int, default=4)
    p.add_argument("--alphas", default="0.6,1.0,1.4")
    p.add_argument("--capacities", default="0.02,0.05,0.1,0.2,0.4")
    p.add_argument("--stream-queries", type=int, default=4000)
    p.add_argument("--cache-batch", type=int, default=8)
    p.add_argument("--bandwidth", type=float, default=0.0, help="GB/s; 0 = measure (CUDA) or 20")
    a = p.parse_args(argv)
    import warpindex
    from warpindex import caching

    wl = workload(a)
    rec = Recorder("exp_cache", a)
    n, d = wl.base.shape
    nlist = 32 if a.quick else a.nlist
    nq = 256 if a.quick else a.stream_queries
    idx = warpindex.IVFFlatIndex(d, wl.metric, a.device, nlist=nlist)
    idx.train(wl.base)
    idx.add(wl.base)
    sizes = [int(s) * d * 4 for s in idx.list_sizes()]
    total = sum(sizes)
    list_of = np.concatenate([idx.probe_lists(wl.base[i:i + 65536], 1)[:, 0] for i in range(0, n, 65536)])
    bw = a.bandwidth or (warpindex.measure_h2d_bandwidth(256 << 20, int(a.device.split(":")[1]))
                         if a.device.startswith("cuda") and cuda_available() else 20.0)
    npb = min(a.nprobe, nlist)
    extra = min(a.prefetch, nlist - npb)
    streams = [("zipf", float(al)) for al in a.alphas.split(",")] + [("shift", 1.0)]
    for kind, alpha in streams:
        phases = 4 if kind == "shift" else 1
        q = list_skewed_queries(wl.base, list_of, nlist, nq, alpha, 11, phases)
        warm = list_skewed_queries(wl.base, list_of, nlist, max(nq // 4, 1), alpha, 11, 1)  # same ranking seed
        probes = idx.probe_lists(q, npb + extra)
        batches = caching.batches_from_probes(probes, a.cache_batch, npb)
        pref = ([probes[i:i + a.cache_batch, npb:].reshape(-1).tolist() for i in range(0, len(probes), a.cache_batch)]
                if extra else None)
        warm_b = caching.batches_from_probes(idx.probe_lists(warm, npb), a.cache_batch)
        uniq = np.mean([len(set(b)) for b in batches]) / nlist
        # No cache: every list of every batch is transferred (same latency model as the policies).
        no_cache_ms = sum(sizes[i] for b in batches for i in set(b)) / (bw * 1e6) + \
            sum(len(set(b)) for b in batches) * 10.0 / 1e3
        for frac in (float(c) for c in a.capacities.split(",")):
            cap = int(frac * total)
            for pol in caching.POLICIES:
                for pf in ((False, True) if pref is not None and pol in ("lru", "gdsf") else (False,)):
                    def run(pol=pol, pf=pf, cap=cap):
                        r = caching.simulate(pol, batches, sizes, cap, bandwidth_gbps=bw, warmup=warm_b,
                                             prefetch_batches=pref if pf else None)
                        out = r.summary()
                        out["no_cache_ms"] = no_cache_ms
                        out["batch_list_fraction"] = float(uniq)
                        return out
                    rec.run(dict(dataset=wl.name, stream=kind, alpha=alpha, capacity_frac=frac, policy=pol,
                                 prefetch=pf, nprobe=npb, nlist=nlist, cache_batch=a.cache_batch,
                                 bandwidth_gbps=bw, method=pol, params=f"{kind} a={alpha} cap={frac} pf={pf}"), run)
    rec.write(["stream", "alpha", "capacity_frac", "policy", "prefetch", "hit_rate", "bytes_moved", "modelled_ms",
               "no_cache_ms"])


if __name__ == "__main__":
    main()
