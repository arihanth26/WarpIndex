#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Campaign-4 paper figures, each from named result files (no mixing of GPUs).

    python scripts/paper/make_figures_c4.py [--root results/published/pace-2026-12-13] [--out docs/paper/generated]

Writes:
  fig_faiss_gpu.pdf      SIFT1M recall vs QPS on one A100: WarpIndex campaign 4 and 7 vs FAISS GPU
  fig_filter_aware.pdf   filtered IVF recall vs selectivity, before vs filter-aware (H100)
  fig_rerank.pdf         IVF-PQ recall vs QPS with and without GPU reranking (H100)
  fig_gist.pdf           GIST1M recall vs QPS: IVF-Flat FP32/FP16, IVF-PQ + rerank (H100)
  fig_gpu_cache.pdf      real GPU list cache: QPS and hit rate vs capacity (H100)
Only records with status "ok" are plotted; nothing is interpolated.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

C4 = "campaign4"


def recs(root, rel):
    with open(os.path.join(root, rel)) as f:
        return [r for r in json.load(f)["records"] if r.get("status") == "ok"]


def save(fig, out, name, log, sources):
    fig.tight_layout()
    fig.savefig(os.path.join(out, name))
    plt.close(fig)
    log.extend(f"{name} <- {s}" for s in sources)


def series(rows, key):
    g = defaultdict(list)
    for r in rows:
        g[key(r)].append((r["recall"], r["qps"]))
    return {k: sorted(v) for k, v in g.items()}


def plot_lines(ax, groups, order=None):
    for name in order or sorted(groups):
        if name in groups:
            pts = groups[name]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=3, lw=1.2, label=name)


def fig_faiss_gpu(root, out, log, root7):
    """SIFT1M on one A100: WarpIndex before (campaign 4) and after (campaign 7) vs FAISS GPU."""
    before = f"{C4}/warpindex-c4-faiss-a100-7727978/exp/exp_ivf-sift-128-euclidean.json"
    after = ("campaign7/warpindex-c7-faiss-a100-7751209/exp/"
             "exp_ivf-sift-128-euclidean-warpindex-flat+warpindex-ivf-flat+faiss-flat+faiss-ivf-flat.json")
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    groups = [("WarpIndex IVF-Flat, campaign 4", recs(root, before), "warpindex-ivf-flat", "--"),
              ("WarpIndex IVF-Flat, campaign 7", recs(root7, after), "warpindex-ivf-flat", "-"),
              ("FAISS GPU IVF-Flat", recs(root7, after), "faiss-ivf-flat", "-")]
    for label, rows, meth, ls in groups:
        pts = sorted((r["recall"], r["qps"]) for r in rows if r["method"] == meth)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=3, lw=1.2, ls=ls, label=label)
    exact = [("WarpIndex exact (tiled), c7", "warpindex-flat", "s"), ("WarpIndex exact (GEMM TF32), c7",
             "warpindex-flat-gemm-tf32", "^"), ("FAISS GPU exact", "faiss-flat", "D")]
    rows7 = recs(root7, after)
    for label, meth, mk in exact:
        for r in rows7:
            if r["method"] == meth:
                ax.plot([r["recall"]], [r["qps"]], marker=mk, ms=5, ls="none", label=label)
    ax.set(xlabel="Recall@10", ylabel="QPS", yscale="log", title="SIFT1M on one A100: WarpIndex vs FAISS GPU")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6)
    save(fig, out, "fig_faiss_gpu.pdf", log, [before, "pace-2026-12-14/" + after])


def fig_filter_aware(root, out, log):
    before = "recovered/exp_filter-sift-128-euclidean.json"
    after = f"{C4}/warpindex-c4-filter-7727974/exp/exp_filter-sift-128-euclidean.json"
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for label, rel, meth in [("prefilter IVF (campaign 2)", before, "prefilter-ivf"),
                             ("filter-aware IVF (campaign 4)", after, "prefilter-ivf"),
                             ("postfilter flat", after, "postfilter-flat"),
                             ("prefilter flat (exact)", after, "prefilter-flat")]:
        pts = sorted((r["selectivity"], r["recall"]) for r in recs(root, rel) if r["method"] == meth)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=3, lw=1.2, label=label)
    ax.set(xlabel="Filter selectivity (fraction of vectors allowed)", ylabel="Recall@10", xscale="log",
           title="Filtered search on SIFT1M (H100, nprobe 32)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6)
    save(fig, out, "fig_filter_aware.pdf", log, [before, after])


def fig_rerank(root, out, log):
    src = f"{C4}/warpindex-c4-rerank-7727973/exp/exp_ivf-sift-128-euclidean-warpindex-ivf-pq.json"
    g = series(recs(root, src), lambda r: f"{r['method'].replace('warpindex-ivf-pq-', 'IVF-PQ ')}"
               + (" + GPU rerank" if r.get("rerank") else ""))
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    plot_lines(ax, g)
    ax.set(xlabel="Recall@10", ylabel="QPS", yscale="log", title="IVF-PQ on SIFT1M (H100): GPU reranking")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6)
    save(fig, out, "fig_rerank.pdf", log, [src])


def fig_gist(root, out, log):
    src = f"{C4}/warpindex-c4-gist-7727977/exp/exp_ivf-gist-960-euclidean-warpindex.json"
    rows = [r for r in recs(root, src) if r["method"] != "warpindex-flat"
            and not (r["method"].startswith("warpindex-ivf-pq") and not r.get("rerank"))]
    g = series(rows, lambda r: r["method"].replace("warpindex-", "") + (" + GPU rerank" if r.get("rerank") else ""))
    exact = [r for r in recs(root, src) if r["method"] == "warpindex-flat"]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    plot_lines(ax, g)
    for r in exact:
        ax.plot([r["recall"]], [r["qps"]], marker="s", ms=5, ls="none", label="flat (exact)")
    ax.set(xlabel="Recall@10", ylabel="QPS", yscale="log", title="GIST1M, d = 960 (H100)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6)
    save(fig, out, "fig_gist.pdf", log, [src])


def fig_gpu_cache(root, out, log):
    src = f"{C4}/warpindex-c4b-gpucache-7729815/exp/exp_gpu_cache-sift-128-euclidean.json"
    rows = recs(root, src)
    resident = [r["qps"] for r in rows if r["policy"] == "all-resident"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for pol in ("lru", "gdsf", "static"):
        pts = sorted((r["capacity_frac"], r["qps"], r["hit_rate"]) for r in rows if r["policy"] == pol)
        a1.plot([100 * p[0] for p in pts], [p[1] for p in pts], marker="o", ms=3, lw=1.2, label=pol.upper())
        a2.plot([100 * p[0] for p in pts], [p[2] for p in pts], marker="o", ms=3, lw=1.2, label=pol.upper())
    if resident:
        a1.axhline(resident[0], ls="--", lw=1, color="gray", label="all resident")
    a1.set(xlabel="GPU capacity (% of lists)", ylabel="QPS", yscale="log", title="Throughput")
    a2.set(xlabel="GPU capacity (% of lists)", ylabel="Hit rate", title="Hit rate")
    for a in (a1, a2):
        a.grid(alpha=0.3)
        a.legend(fontsize=6)
    save(fig, out, "fig_gpu_cache.pdf", log, [src])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", default="results/published/pace-2026-12-13")
    p.add_argument("--root7", default="results/published/pace-2026-12-14", help="campaigns 5-7")
    p.add_argument("--out", default="docs/paper/generated")
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    log = []
    fig_faiss_gpu(a.root, a.out, log, a.root7)
    for f in (fig_filter_aware, fig_rerank, fig_gist, fig_gpu_cache):
        f(a.root, a.out, log)
    with open(os.path.join(a.out, "sources_c4.txt"), "w") as fh:
        fh.write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
