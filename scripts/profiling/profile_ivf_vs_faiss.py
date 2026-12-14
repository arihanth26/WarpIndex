#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""One search variant per process, for Nsight Systems kernel summaries (campaign 5).

    nsys profile ... python scripts/profiling/profile_ivf_vs_faiss.py --out DIR --variant ivf-inscan \\
        --dataset sift-128-euclidean --nprobe 32

Variants: ivf-inscan, ivf-twopass, faiss-ivf, flat-tiled, flat-gemm, flat-gemm-tf32, faiss-flat.
Builds the index, runs one warm-up pass and --reps timed passes over the queries in
batches of --batch, and writes <variant>.json with QPS and recall. The timing here
includes profiler overhead; use the experiment suite (exp_ivf) for reported QPS.
"""

from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from benchmarks.experiments.common import faiss_or_skip, normalized, parser, recall, workload  # noqa: E402

VARIANTS = ("ivf-inscan", "ivf-twopass", "faiss-ivf", "flat-tiled", "flat-gemm", "flat-gemm-tf32", "faiss-flat")
_KEEP = []


def build(variant, wl, a):
    d = wl.base.shape[1]
    if variant.startswith("faiss"):
        f = faiss_or_skip(True)
        prep = (lambda x: normalized(x)) if wl.metric == "cosine" else (lambda x: x)
        quant = f.IndexFlatL2(d) if wl.metric == "l2" else f.IndexFlatIP(d)
        mt = f.METRIC_L2 if wl.metric == "l2" else f.METRIC_INNER_PRODUCT
        cpu = quant if variant == "faiss-flat" else f.IndexIVFFlat(quant, d, a.nlist, mt)
        res = f.StandardGpuResources()
        _KEEP.append(res)
        idx = f.index_cpu_to_gpu(res, int(a.device.split(":")[1]), cpu)
        x = prep(wl.base)
        if variant == "faiss-ivf":
            idx.train(x)
        idx.add(x)
        if variant == "faiss-ivf":
            idx.nprobe = a.nprobe
        return lambda q: idx.search(prep(q), a.k)
    import warpindex
    if variant.startswith("flat"):
        kern = {"flat-tiled": "tiled", "flat-gemm": "gemm", "flat-gemm-tf32": "gemm_tf32"}[variant]
        idx = warpindex.FlatIndex(d, wl.metric, a.device, distance_kernel=kern)
        idx.add(wl.base)
        return lambda q: idx.search(q, a.k)
    topk = "bitonic" if variant == "ivf-twopass" else "fused"
    idx = warpindex.IVFFlatIndex(d, wl.metric, a.device, nlist=a.nlist, topk=topk)
    idx.train(wl.base)
    idx.add(wl.base)
    _KEEP.append(idx)
    return lambda q: idx.search(q, a.k, nprobe=a.nprobe)


def main(argv=None):
    p = parser(__doc__.splitlines()[0])
    p.add_argument("--variant", required=True, choices=VARIANTS)
    p.add_argument("--nlist", type=int, default=4096)
    p.add_argument("--nprobe", type=int, default=32)
    a = p.parse_args(argv)
    wl = workload(a)
    search = build(a.variant, wl, a)
    q = wl.queries

    def one_pass():
        ids = []
        for i in range(0, len(q), a.batch):
            ids.append(search(q[i:i + a.batch])[1])
        return ids

    one_pass()  # warm-up (also builds lazy state such as GEMM norms)
    t = time.perf_counter()
    for _ in range(a.reps):
        ids = one_pass()
    dt = (time.perf_counter() - t) / a.reps
    import numpy as np
    rec = recall(np.concatenate(ids), wl.truth(a.k))
    os.makedirs(a.out, exist_ok=True)
    out = dict(variant=a.variant, dataset=wl.name, nq=len(q), batch=a.batch, k=a.k, nlist=a.nlist,
               nprobe=a.nprobe, qps=len(q) / dt, recall=rec, note="includes profiler overhead")
    with open(os.path.join(a.out, f"{a.variant}.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
