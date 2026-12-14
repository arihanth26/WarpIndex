# SPDX-License-Identifier: MIT
"""Phases 1/2/9: recall vs QPS of exact and approximate GPU indexes.

Methods (each built once per run, then swept over nprobe / rerank):
  warpindex-flat            exact reference (recall 1.0), tiled kernel
  warpindex-flat-unpruned   exact, tiled kernel, top-k without the running bound (CUDA only)
  warpindex-flat-fused      exact, fused scoring + top-k kernel (the pre-campaign-7 auto at batch >= 128)
  warpindex-flat-gemm       exact, cuBLAS GEMM scoring (CUDA only)
  warpindex-flat-gemm-tf32  exact, GEMM on TF32 tensor cores (CUDA only)
  warpindex-ivf-flat        IVF-Flat, FP32 lists (in-scan top-k for k <= 64)
  warpindex-ivf-flat-twopass IVF-Flat, write every candidate then select (pre-campaign-5 path)
  warpindex-ivf-flat-fp16   IVF-Flat, FP16 lists (CUDA only)
  warpindex-ivf-pq-m<M>     IVF-PQ (keep_raw), rerank in {0, R}
  faiss-flat / faiss-ivf-flat / faiss-ivf-pq-m<M>   same settings, if installed

    python -m benchmarks.experiments.exp_ivf --out results/exp --dataset sift-128-euclidean
"""

from __future__ import annotations

import math
import time

from benchmarks.experiments.common import (Recorder, Skip, cuda_available, faiss_or_skip, normalized, parser,
                                           recall, timed_search, workload)


_FAISS_KEEPALIVE = []


def pq_m_choices(d: int):
    divs = [m for m in range(1, 65) if d % m == 0]
    out = []
    for target in (d / 8, d / 4):
        m = min(divs, key=lambda x: (abs(x - target), -x))
        if m not in out:
            out.append(m)
    return out


def main(argv=None):
    p = parser(__doc__)
    p.add_argument("--nlist", type=int, default=0, help="0 = 4 * sqrt(n) rounded to a power of two")
    p.add_argument("--nprobes", default="1,2,4,8,16,32,64,128")
    p.add_argument("--rerank", type=int, default=8)
    p.add_argument("--methods", default="all")
    a = p.parse_args(argv)
    wl = workload(a)
    import warpindex

    rec = Recorder("exp_ivf", a)
    n, d = wl.base.shape
    nlist = a.nlist or (32 if a.quick else 2 ** round(math.log2(4 * math.sqrt(n))))
    nprobes = [x for x in (int(v) for v in a.nprobes.split(",")) if x <= nlist]
    if a.quick:
        nprobes = [1, 4, nlist]
    truth = wl.truth(a.k)
    gpu = a.device.startswith("cuda")
    base = dict(dataset=wl.name, n=n, d=d, metric=wl.metric, k=a.k, batch=a.batch, device=a.device, nlist=nlist)
    # ',' or '+' separated ('+' survives sbatch --export, which splits on commas)
    want = set(a.methods.replace("+", ",").split(",")) if a.methods != "all" else None

    def enabled(name):
        return want is None or any(name.startswith(w) for w in want)

    def measure(search_fn, **extra):
        out = timed_search(search_fn, wl.queries, a.batch, a.reps)
        out["recall"] = recall(search_fn(wl.queries)[1], truth)
        out.update(extra)
        return out

    # ---------------- WarpIndex exact (tiled kernel, cuBLAS GEMM, GEMM on TF32 tensor cores)
    for kern, topk, suffix in (("tiled", "auto", ""), ("tiled", "bitonic", "-unpruned"), ("tiled", "fused", "-fused"),
                               ("gemm", "auto", "-gemm"), ("gemm_tf32", "auto", "-gemm-tf32")):
        name = "warpindex-flat" + suffix
        if not enabled(name) or (suffix and not gpu):
            continue

        def flat(kern=kern, topk=topk):
            idx = warpindex.FlatIndex(d, wl.metric, a.device, distance_kernel=kern, topk=topk)
            t = time.perf_counter()
            idx.add(wl.base)
            build = time.perf_counter() - t
            return measure(lambda q: idx.search(q, a.k), build_s=build, device_bytes=idx.stats()["device_bytes"])
        rec.run(dict(base, method=name, params="exact"), flat)

    # ---------------- WarpIndex IVF-Flat (fp32, fp16; fp32 also with the two-pass scan)
    for fp16, twopass in ((False, False), (True, False), (False, True)):
        name = "warpindex-ivf-flat" + ("-fp16" if fp16 else "") + ("-twopass" if twopass else "")
        if not enabled(name) or (twopass and not gpu):
            continue
        if fp16 and not gpu:
            rec.run(dict(base, method=name), lambda: (_ for _ in ()).throw(Skip("FP16 storage is CUDA only")))
            continue
        try:
            t = time.perf_counter()
            idx = warpindex.IVFFlatIndex(d, wl.metric, a.device, nlist=nlist, fp16_storage=fp16,
                                         topk="bitonic" if twopass else "auto")
            idx.train(wl.base)
            idx.add(wl.base)
            build = time.perf_counter() - t
        except Exception as exc:  # record once, skip the sweep
            rec.run(dict(base, method=name), lambda exc=exc: (_ for _ in ()).throw(exc))
            continue
        for npb in nprobes:
            rec.run(dict(base, method=name, nprobe=npb, params=f"nprobe={npb}"),
                    lambda npb=npb: measure(lambda q: idx.search(q, a.k, nprobe=npb), build_s=build,
                                            device_bytes=idx.stats()["device_bytes"]))
        del idx

    # ---------------- WarpIndex IVF-PQ
    for m in pq_m_choices(d):
        name = f"warpindex-ivf-pq-m{m}"
        if not enabled("warpindex-ivf-pq"):
            continue
        try:
            t = time.perf_counter()
            idx = warpindex.IVFPQIndex(d, wl.metric, a.device, nlist=nlist, m=m, keep_raw=True)
            idx.train(wl.base)
            idx.add(wl.base)
            build = time.perf_counter() - t
        except Exception as exc:
            rec.run(dict(base, method=name), lambda exc=exc: (_ for _ in ()).throw(exc))
            continue
        for npb in nprobes:
            for rr in (0, a.rerank):
                rec.run(dict(base, method=name, nprobe=npb, rerank=rr, params=f"nprobe={npb},rerank={rr}"),
                        lambda npb=npb, rr=rr: measure(lambda q: idx.search(q, a.k, nprobe=npb, rerank=rr),
                                                       build_s=build, code_bytes=idx.code_bytes,
                                                       device_bytes=idx.stats()["device_bytes"]))
        del idx

    # ---------------- FAISS baselines (same nlist / m / nprobe)
    def faiss_prep(x):
        return normalized(x) if wl.metric == "cosine" else x

    def faiss_index(kind, m=None):
        f = faiss_or_skip(gpu)
        mt = f.METRIC_L2 if wl.metric == "l2" else f.METRIC_INNER_PRODUCT
        quant = f.IndexFlatL2(d) if wl.metric == "l2" else f.IndexFlatIP(d)
        if kind == "flat":
            cpu = quant
        elif kind == "ivf":
            cpu = f.IndexIVFFlat(quant, d, nlist, mt)
        else:
            cpu = f.IndexIVFPQ(quant, d, nlist, m, 8, mt)
        idx = cpu
        if gpu:
            res = f.StandardGpuResources()
            _FAISS_KEEPALIVE.append(res)  # SWIG objects take no new attributes; keep the resources alive here
            idx = f.index_cpu_to_gpu(res, int(a.device.split(":")[1]), cpu)
        x = faiss_prep(wl.base)
        t = time.perf_counter()
        if kind != "flat":
            idx.train(x)
        idx.add(x)
        return idx, time.perf_counter() - t

    def faiss_search(idx, npb=None):
        def s(q):
            if npb is not None:
                idx.nprobe = npb
            return idx.search(faiss_prep(q), a.k)
        return s

    if enabled("faiss-flat"):
        def ff():
            idx, build = faiss_index("flat")
            return measure(faiss_search(idx), build_s=build)
        rec.run(dict(base, method="faiss-flat", params="exact"), ff)
    for kind, ms in (("ivf", [None]), ("pq", pq_m_choices(d))):
        for m in ms:
            name = "faiss-ivf-flat" if kind == "ivf" else f"faiss-ivf-pq-m{m}"
            if not enabled(name):
                continue
            try:
                idx, build = faiss_index(kind, m)
            except Exception as exc:
                rec.run(dict(base, method=name), lambda exc=exc: (_ for _ in ()).throw(exc))
                continue
            for npb in nprobes:
                rec.run(dict(base, method=name, nprobe=npb, params=f"nprobe={npb}"),
                        lambda npb=npb: measure(faiss_search(idx, npb), build_s=build))
            del idx
    rec.write(["method", "params", "recall", "qps", "latency_p50_ms", "build_s", "device_bytes"])


if __name__ == "__main__":
    main()
