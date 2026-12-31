# SPDX-License-Identifier: MIT
"""Figures, tables and number macros for the filtered-search paper
(docs/paper/filtered), built only from the measured campaign-10 JSON files in
results/published/pace-2026-12-31/campaign10.

    python scripts/paper/make_figures_filtered.py [--results DIR] [--out DIR]

Every number the paper states about WarpIndex or its baselines comes from the
macros written to generated/numbers.tex, so the text cannot drift from the data.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEF_RES = os.path.join(ROOT, "results", "published", "pace-2026-12-31", "campaign10")
DEF_OUT = os.path.join(ROOT, "docs", "paper", "filtered", "generated")

BUCKETS = ["lt1e-4", "1e-4to1e-3", "1e-3to1e-2", "1e-2to1e-1", "ge1e-1"]
BUCKET_TEX = [r"$<10^{-4}$", r"$10^{-4}$--$10^{-3}$", r"$10^{-3}$--$10^{-2}$", r"$10^{-2}$--$10^{-1}$",
              r"$\geq 10^{-1}$"]

# Categorical slots in fixed order (validated reference palette, light mode),
# each with its own marker and line style so identity never rests on colour.
STYLE = {
    "warpindex-planner": ("#257de0", "o", "-", "WarpIndex planner (cost-based)"),
    "warpindex-planner-f0.001": ("#f47230", "s", "--", "WarpIndex planner (fixed $10^{-3}$)"),
    "warpindex-aware": ("#00b894", "^", "-.", "Tag-aware probing only"),
    "warpindex-unaware": ("#f2a600", "v", ":", "Prefiltered IVF (unaware)"),
    "cuvs-ivf-flat": ("#ee7fac", "D", "-", "cuVS IVF-Flat + bitset"),
}
POINTS = {"cuvs-brute-force": ("#6a4ce2", "*", "cuVS brute force"),
          "warpindex-exact": ("#666666", "X", "WarpIndex exact (posting list)")}


def load(res: str) -> Dict[str, List[dict]]:
    out = {}
    for f in sorted(glob.glob(os.path.join(res, "*", "exp", "exp_tags-*.json"))):
        d = json.load(open(f))
        name = os.path.basename(f)
        key = "yfcc" if "yfcc" in name else name.split("-")[2]  # indep / corr / anti
        out[key] = [r for r in d["records"] if r["status"] == "ok"]
        out[key + ":meta"] = d  # type: ignore[assignment]
    return out


def rec(rs: List[dict], method: str, nprobe: Optional[int], bucket: str = "all") -> dict:
    for r in rs:
        if r["method"] == method and r.get("nprobe") == nprobe and r["bucket"] == bucket:
            return r
    raise KeyError((method, nprobe, bucket))


def curve(rs, method):
    pts = sorted((r["nprobe"], r["qps"], r["recall"]) for r in rs
                 if r["method"] == method and r["bucket"] == "all" and r.get("nprobe"))
    return [p[1] for p in pts], [p[2] for p in pts]


def style_axes(ax):
    ax.set_xscale("log")
    ax.grid(True, which="major", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#999999")
    ax.tick_params(colors="#444444", labelsize=7)


def tradeoff(ax, rs, methods, title=None):
    for m in methods:
        c, mk, ls, lab = STYLE[m]
        x, y = curve(rs, m)
        if x:
            ax.plot(x, y, color=c, marker=mk, linestyle=ls, linewidth=1.5, markersize=4, label=lab)
    for m, (c, mk, lab) in POINTS.items():
        try:
            r = rec(rs, m, None)
        except KeyError:
            continue
        ax.plot([r["qps"]], [r["recall"]], color=c, marker=mk, markersize=8, linestyle="none", label=lab)
    style_axes(ax)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Queries/s (log)", fontsize=8, color="#333333")
    if title:
        ax.set_title(title, fontsize=8, color="#191919")


def fig_yfcc(d, out):
    fig, ax = plt.subplots(figsize=(3.5, 3.2))
    tradeoff(ax, d["yfcc"], list(STYLE))
    ax.set_ylabel("Recall@10 (filtered)", fontsize=8, color="#333333")
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, fontsize=6, frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.22, 1, 1))
    fig.savefig(os.path.join(out, "yfcc_tradeoff.pdf"))
    plt.close(fig)


def fig_synth(d, out):
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.3), sharey=True)
    ms = ["warpindex-planner", "warpindex-planner-f0.001", "warpindex-unaware", "cuvs-ivf-flat"]
    names = {"indep": "independent", "corr": "correlated", "anti": "anti-correlated"}
    for ax, mode in zip(axes, ["indep", "corr", "anti"]):
        tradeoff(ax, d[mode], ms, f"SIFT1M, {names[mode]} tags")
    axes[0].set_ylabel("Recall@10 (filtered)", fontsize=8, color="#333333")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=6.5, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.savefig(os.path.join(out, "synth_tradeoff.pdf"))
    plt.close(fig)


def fig_buckets(d, out, nprobe=64):
    rs = d["yfcc"]
    ms = ["warpindex-planner", "warpindex-unaware", "cuvs-ivf-flat"]
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    w = 0.26
    for i, m in enumerate(ms):
        c, mk, ls, lab = STYLE[m]
        ys = [rec(rs, m, nprobe, b)["recall"] for b in BUCKETS]
        xs = [j + (i - 1) * (w + 0.02) for j in range(len(BUCKETS))]
        ax.bar(xs, ys, width=w, color=c, label=lab, edgecolor="white", linewidth=0.8,
               hatch=["", "////", "...."][i])
    ax.set_xticks(range(len(BUCKETS)))
    ax.set_xticklabels([b.replace("$", "") for b in
                        ["<1e-4", "1e-4\n..1e-3", "1e-3\n..1e-2", "1e-2\n..1e-1", ">=1e-1"]], fontsize=6.5)
    ax.set_xlabel("Query selectivity (fraction of vectors matching)", fontsize=7.5, color="#333333")
    ax.set_ylabel(f"Recall@10, nprobe {nprobe}", fontsize=7.5, color="#333333")
    ax.set_ylim(0, 1.05)
    ax.grid(True, axis="y", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors="#444444", labelsize=7)
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, fontsize=6, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(os.path.join(out, "yfcc_buckets.pdf"))
    plt.close(fig)


def k(x: float) -> str:
    """QPS as thousands with one decimal (e.g. 34.6k)."""
    return f"{x / 1000:.1f}k" if x >= 1000 else f"{x:.0f}"


def table_yfcc(d, out):
    rs = d["yfcc"]
    rows = []
    for np_ in (16, 32, 64, 128):
        cells = [str(np_)]
        for m in ("warpindex-planner", "warpindex-planner-f0.001", "warpindex-unaware", "cuvs-ivf-flat"):
            r = rec(rs, m, np_)
            cells.append(f"{r['recall']:.3f} & {k(r['qps'])}")
        rows.append(" & ".join(cells) + r" \\")
    bf, ex = rec(rs, "cuvs-brute-force", None), rec(rs, "warpindex-exact", None)
    body = "\n".join(rows)
    tex = rf"""\begin{{table*}}[t]
\centering
\caption{{YFCC-10M filtered track, A100 80\,GB PCIe, $k=10$, $n_{{\text{{list}}}}=16384$, batches of 256.
WarpIndex: 10{{,}}000 queries; cuVS: the first 2{{,}}000 (its per-call bitset makes larger runs impractical).
Exact baselines: cuVS brute force recall {bf['recall']:.3f} at {k(bf['qps'])}~q/s; WarpIndex posting-list exact
{ex['recall']:.3f} at {k(ex['qps'])}~q/s.}}
\label{{tab:yfcc}}
\small
\begin{{tabular}}{{r cc cc cc cc}}
\toprule
& \multicolumn{{2}}{{c}}{{Planner (cost-based)}} & \multicolumn{{2}}{{c}}{{Planner (fixed $10^{{-3}}$)}} &
\multicolumn{{2}}{{c}}{{Prefiltered IVF}} & \multicolumn{{2}}{{c}}{{cuVS IVF-Flat}} \\
$n_{{\text{{probe}}}}$ & Recall & q/s & Recall & q/s & Recall & q/s & Recall & q/s \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table*}}
"""
    open(os.path.join(out, "table_yfcc.tex"), "w").write(tex)


def table_synth(d, out):
    lines = []
    names = {"indep": "indep.", "corr": "corr.", "anti": "anti"}
    for mode in ("indep", "corr", "anti"):
        rs = d[mode]
        for np_ in (32, 64):
            cells = [names[mode] if np_ == 32 else "", str(np_)]
            for m in ("warpindex-planner", "warpindex-planner-f0.001", "warpindex-unaware", "cuvs-ivf-flat"):
                r = rec(rs, m, np_)
                cells.append(f"{r['recall']:.3f}/{k(r['qps'])}")
            lines.append(" & ".join(cells) + r" \\")
        pf = max((r for r in rs if r["method"].startswith("warpindex-postfilter") and r["bucket"] == "all"),
                 key=lambda r: r["recall"])
        bf = rec(rs, "cuvs-brute-force", None)
        lines.append(rf"& \multicolumn{{5}}{{l}}{{\footnotesize best post-filter {pf['recall']:.3f}/{k(pf['qps'])};"
                     rf" cuVS brute force {bf['recall']:.3f}/{k(bf['qps'])}}} \\")
        if mode != "anti":
            lines.append(r"\midrule")
    body = "\n".join(lines)
    tex = rf"""\begin{{table}}[t]
\centering
\caption{{SIFT1M with 200 synthetic tags (popularity $0.5$ to $10^{{-5}}$), 1{{,}}000 queries per mode, A100.
Cells: recall@10 / queries per second.}}
\label{{tab:synth}}
\footnotesize
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{l r c c c c}}
\toprule
Tags & $n_{{\text{{p}}}}$ & Planner & Fixed $10^{{-3}}$ & Prefiltered & cuVS IVF \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    open(os.path.join(out, "table_synth.tex"), "w").write(tex)


def macros(d, out):
    y = d["yfcc"]
    m: Dict[str, str] = {}

    def put(name, r):
        m[name + "R"] = f"{r['recall']:.3f}"
        m[name + "Q"] = k(r["qps"])

    for np_ in (1, 32, 64, 128):
        w = {1: "One", 32: "ThirtyTwo", 64: "SixtyFour", 128: "OneTwentyEight"}[np_]
        put("yPlan" + w, rec(y, "warpindex-planner", np_))
        put("yFix" + w, rec(y, "warpindex-planner-f0.001", np_))
        put("yUna" + w, rec(y, "warpindex-unaware", np_))
        put("yAwa" + w, rec(y, "warpindex-aware", np_))
        put("yCuv" + w, rec(y, "cuvs-ivf-flat", np_))
    put("yBf", rec(y, "cuvs-brute-force", None))
    put("yEx", rec(y, "warpindex-exact", None))
    for b, w in zip(BUCKETS, ["A", "B", "C", "D", "E"]):
        put("yPlanSixtyFourB" + w, rec(y, "warpindex-planner", 64, b))
        put("yCuvSixtyFourB" + w, rec(y, "cuvs-ivf-flat", 64, b))
        put("yUnaSixtyFourB" + w, rec(y, "warpindex-unaware", 64, b))
        m["yNqB" + w] = str(rec(y, "warpindex-planner", 64, b)["nq"])
    m["yBuild"] = f"{rec(y, 'warpindex-planner', 1)['build_s']:.0f}"
    m["ySelMedian"] = f"{rec(y, 'warpindex-planner', 1)['sel_median'] * 1000:.1f}" + r"\times10^{-3}"
    for mode in ("indep", "corr", "anti"):
        rs = d[mode]
        M = mode.capitalize()
        for np_, w in ((32, "ThirtyTwo"), (64, "SixtyFour"), (128, "OneTwentyEight")):
            put(f"s{M}Plan{w}", rec(rs, "warpindex-planner", np_))
            put(f"s{M}Fix{w}", rec(rs, "warpindex-planner-f0.001", np_))
            put(f"s{M}Una{w}", rec(rs, "warpindex-unaware", np_))
            put(f"s{M}Cuv{w}", rec(rs, "cuvs-ivf-flat", np_))
        put(f"s{M}Bf", rec(rs, "cuvs-brute-force", None))
        put(f"s{M}Ex", rec(rs, "warpindex-exact", None))
        for b, w in zip(BUCKETS, ["A", "B", "C", "D", "E"]):
            put(f"s{M}PlanThirtyTwoB{w}", rec(rs, "warpindex-planner", 32, b))
            put(f"s{M}FixThirtyTwoB{w}", rec(rs, "warpindex-planner-f0.001", 32, b))
            put(f"s{M}CuvThirtyTwoB{w}", rec(rs, "cuvs-ivf-flat", 32, b))
        pf = max((r for r in rs if r["method"].startswith("warpindex-postfilter") and r["bucket"] == "all"),
                 key=lambda r: r["recall"])
        put(f"s{M}Pf", pf)
    def ratio(a, b):
        return f"{a['qps'] / b['qps']:.0f}" if a["qps"] / b["qps"] >= 10 else f"{a['qps'] / b['qps']:.1f}"

    m["rPlanCuvSixtyFour"] = ratio(rec(y, "warpindex-planner", 64), rec(y, "cuvs-ivf-flat", 64))
    m["rPlanBfSixtyFour"] = ratio(rec(y, "warpindex-planner", 64), rec(y, "cuvs-brute-force", None))
    m["rPlanBfOneTwentyEight"] = ratio(rec(y, "warpindex-planner", 128), rec(y, "cuvs-brute-force", None))
    m["rPlanUnaOne"] = ratio(rec(y, "warpindex-unaware", 1), rec(y, "warpindex-planner", 1))
    m["parlayQ"] = "37.9k"  # Simhadri et al. (arXiv:2409.17424), Table 2, public queries, 8 vCPUs
    m["pctParlay"] = f"{100 * rec(y, 'warpindex-planner', 32)['qps'] / 37902:.0f}"
    meta = d["yfcc:meta"]
    m["gpu"] = meta["hardware"]["gpu"]
    m["commit"] = meta["git_commit"][:7]
    with open(os.path.join(out, "numbers.tex"), "w") as f:
        f.write("% Generated by scripts/paper/make_figures_filtered.py from campaign-10 JSON. Do not edit.\n")
        for name, v in sorted(m.items()):
            f.write(rf"\newcommand{{\{name}}}{{{v}}}" + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=DEF_RES)
    ap.add_argument("--out", default=DEF_OUT)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d = load(a.results)
    fig_yfcc(d, a.out)
    fig_synth(d, a.out)
    fig_buckets(d, a.out)
    table_yfcc(d, a.out)
    table_synth(d, a.out)
    macros(d, a.out)
    print("wrote", sorted(os.listdir(a.out)))


if __name__ == "__main__":
    main()
