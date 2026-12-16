# SPDX-License-Identifier: MIT
"""Phase 12: filtered (tag-predicate) search on the GPU.

    python -m benchmarks.experiments.exp_tags --out DIR --dataset synthetic --base sift-128-euclidean --mode indep,corr,anti
    python -m benchmarks.experiments.exp_tags --out DIR --dataset yfcc-10M [--max-queries 10000]

Methods (all on one GPU, same nlist / nprobe / k / batches):
  warpindex-planner   tag-aware probing + cost-based exact path (default planner)
  warpindex-planner-f<x> the same with a fixed selectivity threshold x (--exact-fraction)
  warpindex-aware     tag-aware probing only (no exact path)
  warpindex-unaware   prefiltered IVF: nprobe nearest lists, predicate checked in the scan
  warpindex-exact     every query answered from its smallest posting list (exact)
  warpindex-postfilter unfiltered IVF for k' = 10k and 50k candidates, predicate applied afterwards
  cuvs-ivf-flat       cuVS IVF-Flat with a bitset prefilter; cuVS IVF-Flat filters are one bitset per
                      search call, so each batch makes one call per distinct predicate (bitsets are
                      built outside the timed region, which favours cuVS)
  cuvs-brute-force    cuVS exact search with the same bitsets
  (cuvs-* are skipped if cuvs / cupy are not installed)

Per configuration: overall recall@k (mean over queries, ground truth exact over
matching vectors) and QPS over the whole query set, plus recall and QPS per
selectivity bucket (fraction of vectors matching the query).
"""

from __future__ import annotations

import time
from typing import Callable, Dict, List

import numpy as np

import argparse

from benchmarks.experiments.common import Recorder, Skip, cuda_available, normalized, parser
from benchmarks.workloads import filtered as F

BUCKETS = [(0.0, 1e-4), (1e-4, 1e-3), (1e-3, 1e-2), (1e-2, 1e-1), (1e-1, 1.01)]
BUCKET_NAMES = ["lt1e-4", "1e-4to1e-3", "1e-3to1e-2", "1e-2to1e-1", "ge1e-1"]


def load_workload(a) -> F.FilteredWorkload:
    if a.dataset == "yfcc-10M":
        if not F.yfcc_available():
            raise SystemExit(f"YFCC-10M files not found in {F.yfcc_dir()} (run scripts/datasets/download_yfcc.sh)")
        return F.load_yfcc(a.max_base, a.max_queries)
    # synthetic tags on a base set
    if a.quick:
        rs = np.random.RandomState(0)
        base, qs, metric = rs.rand(6000, 16).astype(np.float32), rs.rand(64, 16).astype(np.float32), "l2"
    else:
        from benchmarks.workloads import datasets as D
        ds = D.load(a.base, max_base=a.max_base)
        base, qs, metric = ds.base, ds.queries, ds.metric
    ip, ix, pop, dirs = F.make_synthetic_tags(base, a.n_tags, a.p_max, a.p_min, a.mode_one, seed=a.seed)
    qv, qt = F.make_synthetic_queries(base, qs, ip, ix, pop, dirs, a.mode_one, a.per_tag, a.two_tag, seed=a.seed + 1)
    if a.max_queries:
        sel = np.random.RandomState(a.seed + 2).permutation(len(qv))[:a.max_queries]
        qv, qt = qv[sel], qt[sel]
    gt = F.filtered_ground_truth(base, qv, ip, ix, qt, a.k, metric)
    return F.FilteredWorkload(f"synthetic-{a.mode_one}", base, qv, metric, ip, ix, qt, gt,
                              {"base": a.base, "n_tags": a.n_tags, "mode": a.mode_one})


def timed(search: Callable[[np.ndarray, np.ndarray], np.ndarray], qv: np.ndarray, qt: np.ndarray, batch: int,
          reps: int) -> Dict:
    """search(queries, tags) -> ids; returns QPS over reps full passes and the ids of the last pass."""
    idx = [(i, min(i + batch, len(qv))) for i in range(0, len(qv), batch)]
    search(qv[idx[0][0]:idx[0][1]], qt[idx[0][0]:idx[0][1]])  # warm-up
    ids = None
    t0 = time.perf_counter()
    for _ in range(reps):
        ids = np.concatenate([search(qv[a:b], qt[a:b]) for a, b in idx])
    return {"qps": reps * len(qv) / (time.perf_counter() - t0), "ids": ids}


def evaluate(rec: Recorder, base_cfg: Dict, search, wl: F.FilteredWorkload, sel: np.ndarray, a) -> None:
    """Overall run plus one run per selectivity bucket."""
    def overall():
        r = timed(search, wl.queries, wl.query_tags, a.batch, a.reps)
        rc = F.recall_filtered(r["ids"][:, :a.k], wl.gt[:, :a.k])
        out = {"qps": r["qps"], "recall": float(rc.mean()), "nq": len(wl.queries)}
        for (lo, hi), name in zip(BUCKETS, BUCKET_NAMES):
            m = (sel >= lo) & (sel < hi)
            out[f"recall_{name}"] = float(rc[m].mean()) if m.any() else None
            out[f"nq_{name}"] = int(m.sum())
        return out
    rec.run(dict(base_cfg, bucket="all"), overall)
    if a.no_buckets:
        return
    for (lo, hi), name in zip(BUCKETS, BUCKET_NAMES):
        m = np.where((sel >= lo) & (sel < hi))[0]
        if len(m) == 0:
            continue

        def one(m=m):
            r = timed(search, wl.queries[m], wl.query_tags[m], a.batch, a.reps)
            rc = F.recall_filtered(r["ids"][:, :a.k], wl.gt[m, :a.k])
            return {"qps": r["qps"], "recall": float(rc.mean()), "nq": len(m)}
        rec.run(dict(base_cfg, bucket=name), one)


def run_mode(a, rec: Recorder) -> None:
    wl = load_workload(a)
    sel = wl.selectivity()
    n, d = wl.base.shape
    nlist = a.nlist or (32 if a.quick else 4096)
    nprobes = [int(x) for x in a.nprobes.split(",")]
    want = None if a.methods == "all" else set(a.methods.replace("+", ",").split(","))
    on = lambda name: want is None or any(name.startswith(w) for w in want)  # noqa: E731
    family = lambda prefix: want is None or any(w.startswith(prefix) or prefix.startswith(w) for w in want)  # noqa: E731
    common = {"dataset": wl.name, "n": n, "d": d, "k": a.k, "nlist": nlist, "batch": a.batch,
              "sel_median": float(np.median(sel))}
    gpu = a.device.startswith("cuda") and cuda_available()
    ids = np.arange(n, dtype=np.int64)

    if gpu and family("warpindex"):
        import warpindex
        t = time.perf_counter()
        ix = warpindex.IVFFlatIndex(d, wl.metric, a.device, nlist=nlist)
        ix.train(wl.base)
        ix.add(wl.base, ids)
        ix.set_tags(ids, wl.tag_indptr, wl.tag_indices)
        build = time.perf_counter() - t

        def wi(npb, frac, aware):
            return lambda q, t: ix.search(q, a.k, nprobe=npb, tags=t, tag_exact_fraction=frac, tag_aware=aware)[1]

        variants = [("warpindex-planner", -1.0, True),
                    (f"warpindex-planner-f{a.exact_fraction:g}", a.exact_fraction, True),
                    ("warpindex-aware", 0.0, True), ("warpindex-unaware", 0.0, False)]
        for name, frac, aware in variants:
            if not on(name):
                continue
            for npb in nprobes:
                evaluate(rec, dict(common, method=name, params=f"nprobe={npb}", nprobe=npb, exact_fraction=frac,
                                   build_s=build), wi(npb, frac, aware), wl, sel, a)
        if on("warpindex-exact"):
            evaluate(rec, dict(common, method="warpindex-exact", params="exact", build_s=build),
                     wi(1, 1.0, True), wl, sel, a)
        if on("warpindex-postfilter"):
            post = F.postings(wl.tag_indptr, wl.tag_indices)

            def postfilter(npb, kk):
                def s(q, t):
                    found = ix.search(q, kk, nprobe=npb)[1]
                    out = np.full((len(q), a.k), -1, dtype=np.int64)
                    for i in range(len(q)):
                        allowed = F.match_rows(post, t[i])
                        keep = found[i][np.isin(found[i], allowed)][:a.k]
                        out[i, :len(keep)] = keep
                    return out
                return s
            for f in (10, 50):
                kk = min(512, a.k * f)
                for npb in nprobes:
                    evaluate(rec, dict(common, method=f"warpindex-postfilter-x{f}", params=f"nprobe={npb}",
                                       nprobe=npb, build_s=build), postfilter(npb, kk), wl, sel, a)
        del ix
    elif family("warpindex"):
        rec.run(dict(common, method="warpindex", params="-"), lambda: (_ for _ in ()).throw(Skip("needs a CUDA GPU")))

    if family("cuvs"):
        try:
            import cupy as cp
            from cuvs.neighbors import brute_force, filters, ivf_flat
        except Exception as exc:  # noqa: BLE001
            msg = f"cuvs not available: {type(exc).__name__}: {exc}"
            rec.run(dict(common, method="cuvs", params="-"), lambda msg=msg: (_ for _ in ()).throw(Skip(msg)))
            return
        if a.cuvs_max_queries and len(wl.queries) > a.cuvs_max_queries:
            m = np.arange(a.cuvs_max_queries)  # bitsets are cached on the GPU: bound their memory
            wl = F.FilteredWorkload(wl.name, wl.base, wl.queries[m], wl.metric, wl.tag_indptr, wl.tag_indices,
                                    wl.query_tags[m], wl.gt[m], dict(wl.meta, cuvs_subset=len(m)))
            sel = sel[m]
            common = dict(common, query_subset=len(m))
        base_np = normalized(wl.base) if wl.metric == "cosine" else wl.base
        metric = "sqeuclidean" if wl.metric == "l2" else "inner_product"
        base_gpu = cp.asarray(base_np)
        post = F.postings(wl.tag_indptr, wl.tag_indices)
        words = (n + 31) // 32
        bitsets: Dict[bytes, "cp.ndarray"] = {}

        def bitset_for(row: np.ndarray) -> "cp.ndarray":
            key = row.tobytes()
            if key not in bitsets:  # first use is the untimed warm-up pass
                bs = np.zeros(words, dtype=np.uint32)
                r = F.match_rows(post, row)
                np.bitwise_or.at(bs, r // 32, (np.uint32(1) << (r % 32).astype(np.uint32)))
                bitsets[key] = cp.asarray(bs)
            return bitsets[key]

        def grouped(search_one):
            """One cuVS call per distinct predicate in the batch (IVF-Flat filters
            are one bitset shared by all queries of a call)."""
            def s(q, t):
                out = np.full((len(q), a.k), -1, dtype=np.int64)
                keys = [row.tobytes() for row in t]
                for key in dict.fromkeys(keys):
                    m = np.array([i for i, kk in enumerate(keys) if kk == key])
                    pre = filters.from_bitset(bitset_for(t[m[0]]))
                    out[m] = search_one(cp.asarray(q[m]), pre)
                return out
            return s

        if on("cuvs-ivf-flat"):
            t0 = time.perf_counter()
            cidx = ivf_flat.build(ivf_flat.IndexParams(n_lists=nlist, metric=metric), base_gpu)
            cp.cuda.Stream.null.synchronize()
            build = time.perf_counter() - t0
            for npb in nprobes:
                sp = ivf_flat.SearchParams(n_probes=npb)

                def one(qg, pre, sp=sp):
                    _, nb = ivf_flat.search(sp, cidx, qg, a.k, filter=pre)
                    nb = cp.asnumpy(nb).astype(np.int64)
                    nb[nb >= n] = -1
                    return nb
                evaluate(rec, dict(common, method="cuvs-ivf-flat", params=f"nprobe={npb}", nprobe=npb,
                                   build_s=build, note="one call per distinct predicate; bitsets not timed"),
                         grouped(one), wl, sel, a)
        if on("cuvs-brute-force"):
            bidx = brute_force.build(base_gpu, metric=metric)

            def one_bf(qg, pre):
                _, nb = brute_force.search(bidx, qg, a.k, prefilter=pre)
                nb = cp.asnumpy(nb).astype(np.int64)
                nb[nb >= n] = -1
                return nb
            evaluate(rec, dict(common, method="cuvs-brute-force", params="exact",
                               note="one call per distinct predicate; bitsets not timed"),
                     grouped(one_bf), wl, sel, a)


def main(argv=None):
    p = parser(__doc__.splitlines()[0])
    p.add_argument("--base", default="sift-128-euclidean", help="synthetic: base/query vectors (ann-benchmarks name)")
    p.add_argument("--mode", default="indep,corr,anti", help="synthetic: comma list of indep | corr | anti")
    p.add_argument("--n-tags", type=int, default=200)
    p.add_argument("--p-max", type=float, default=0.5)
    p.add_argument("--p-min", type=float, default=1e-5)
    p.add_argument("--per-tag", type=int, default=5, help="synthetic: queries per tag")
    p.add_argument("--two-tag", type=float, default=0.25, help="synthetic: fraction of 2-tag AND queries")
    p.add_argument("--max-base", type=int, default=None)
    p.add_argument("--max-queries", type=int, default=None)
    p.add_argument("--nlist", type=int, default=0)
    p.add_argument("--nprobes", default="1,2,4,8,16,32,64,128")
    p.add_argument("--exact-fraction", type=float, default=1e-3)
    p.add_argument("--methods", default="all")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-buckets", action="store_true", help="skip the per-selectivity-bucket runs")
    p.add_argument("--cuvs-max-queries", type=int, default=0,
                   help="evaluate cuvs-* on the first N queries only (bitset memory); 0 = all")
    a = p.parse_args(argv)
    if a.quick:
        a.n_tags, a.per_tag, a.nprobes, a.reps, a.batch = 20, 2, "2,8", 1, 32
        if a.device.startswith("cuda") and not cuda_available():
            a.device = "cpu"
    modes: List[str] = a.mode.split(",") if a.dataset == "synthetic" else ["-"]
    if a.quick:
        modes = modes[:1]  # one output file per quick run (CI contract)
    for mode in modes:
        a.mode_one = mode
        tag = a.dataset if a.dataset != "synthetic" else f"synthetic-{mode}-{a.base if not a.quick else 'quick'}"
        a_rec = argparse.Namespace(**dict(vars(a), dataset=tag))
        rec = Recorder("exp_tags", a_rec)
        run_mode(a, rec)
        print("wrote", rec.write(["method", "params", "bucket", "recall", "qps", "nq", "status"]))


if __name__ == "__main__":
    main()
