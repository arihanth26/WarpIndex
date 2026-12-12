# SPDX-License-Identifier: MIT
"""Generate a self-contained HTML report from benchmark result files.

    python -m benchmarks.reporting.generate_report --results results/raw --out results/report.html

Rules
-----
* Only records read from result files are shown. The report never contains
  illustrative or placeholder numbers.
* With no valid ``status == "ok"`` records the report states, prominently,
  that experimental results are unavailable, and every section says so.
* Records failing schema validation are excluded and listed.
* Charts (Pareto curves, scaling plots) are inline SVG generated from the
  same records; a section without the data it needs says so explicitly.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import glob
import html
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

from benchmarks.runners import schema

TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "template.html")

# (section id, title, description, data requirement)
SECTIONS: List[Tuple[str, str, str]] = [
    ("summary", "Executive summary", "Headline throughput, latency and recall of measured backends."),
    ("config", "Experimental configuration", "Hardware, software, commits and profiles of the included runs."),
    ("throughput", "Throughput comparison", "Queries per second per backend and configuration."),
    ("latency", "Latency percentiles", "Per-batch end-to-end P50/P90/P95/P99 latency."),
    ("pareto", "Recall–throughput Pareto curves", "Requires approximate indexes (Phase 2)."),
    ("memory", "GPU memory consumption", "Persistent device memory per index."),
    ("kernel", "Kernel-level breakdown", "CUDA-event distance / Top-K / transfer time per batch."),
    ("batch", "Batch-size scaling", "QPS versus batch size."),
    ("dimension", "Embedding-dimension scaling", "QPS versus dimension."),
    ("dataset", "Dataset-size scaling", "QPS versus number of vectors."),
    ("multigpu", "Multi-GPU scaling", "Requires multi-GPU execution (Phase 7)."),
    ("hierarchical", "Hierarchical memory performance", "Requires the memory hierarchy (Phase 3)."),
    ("cache", "Cache hit rates", "Requires adaptive caching (Phase 4)."),
    ("filter", "Filter selectivity", "Requires filtered search (Phase 6)."),
    ("ablation", "Ablation studies", "Requires optimisation variants (Phase 1+)."),
]


def load_records(paths: Sequence[str]) -> Tuple[List[Dict[str, Any]], List[str]]:
    records, rejected = [], []
    for path in paths:
        try:
            with open(path) as f:
                doc = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            rejected.append(f"{path}: unreadable ({exc})")
            continue
        if doc.get("schema_version") != schema.SCHEMA_VERSION:
            rejected.append(f"{path}: unsupported schema_version {doc.get('schema_version')!r}")
            continue
        for rec in doc.get("records", []):
            problems = schema.validate_record(rec)
            if problems:
                rejected.append(f"{path}: {rec.get('experiment_id', '?')}: {problems[0]}")
            else:
                records.append(rec)
    return records, rejected


def _fmt(v: Any, digits: int = 3) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:,.{digits}f}" if abs(v) < 1e6 else f"{v:,.0f}"
    return html.escape(str(v))


def table(rows: List[Dict[str, Any]], cols: List[Tuple[str, str]]) -> str:
    head = "".join(f"<th>{html.escape(t)}</th>" for _, t in cols)
    body = "".join("<tr>" + "".join(f"<td>{_fmt(r.get(c))}</td>" for c, _ in cols) + "</tr>" for r in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def unavailable(msg: str) -> str:
    return f'<p class="na">No measurements available for this section. {html.escape(msg)}</p>'


def line_chart(series: Dict[str, List[Tuple[float, float]]], xlabel: str, ylabel: str, logx: bool = True) -> str:
    """Minimal dependency-free SVG line chart (log-x optional, linear y)."""
    import math

    pts = [p for s in series.values() for p in s if p[1] is not None]
    if len(pts) < 2:
        return ""
    W, H, L, B = 560, 260, 64, 40
    fx = (lambda v: math.log10(v)) if logx else (lambda v: v)
    xs = [fx(p[0]) for p in pts]
    ys = [p[1] for p in pts]
    x0, x1 = min(xs), max(xs) if max(xs) > min(xs) else min(xs) + 1
    y0, y1 = 0.0, max(ys) * 1.1 or 1.0

    def X(v):
        return L + (fx(v) - x0) / (x1 - x0) * (W - L - 16)

    def Y(v):
        return H - B - (v - y0) / (y1 - y0) * (H - B - 16)

    palette = ["#2a6f97", "#c8553d", "#588157", "#8e7dbe", "#d4a017", "#4a4e69"]
    parts = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img">',
             f'<line x1="{L}" y1="{H-B}" x2="{W-16}" y2="{H-B}" class="axis"/>',
             f'<line x1="{L}" y1="16" x2="{L}" y2="{H-B}" class="axis"/>',
             f'<text x="{(W+L)/2}" y="{H-8}" class="lbl" text-anchor="middle">{html.escape(xlabel)}</text>',
             f'<text x="14" y="{(H-B)/2}" class="lbl" transform="rotate(-90 14 {(H-B)/2})" text-anchor="middle">{html.escape(ylabel)}</text>',
             f'<text x="{L-6}" y="{Y(y1/1.1)+4}" class="tick" text-anchor="end">{y1/1.1:,.0f}</text>',
             f'<text x="{L-6}" y="{H-B+4}" class="tick" text-anchor="end">0</text>']
    legend_y = 20
    for i, (name, s) in enumerate(sorted(series.items())):
        s = sorted(p for p in s if p[1] is not None)
        if not s:
            continue
        c = palette[i % len(palette)]
        d = " ".join(f"{'M' if j == 0 else 'L'}{X(x):.1f},{Y(y):.1f}" for j, (x, y) in enumerate(s))
        parts.append(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="2"/>')
        for x, y in s:
            parts.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="3" fill="{c}"><title>{html.escape(name)}: x={x:g}, y={y:,.2f}</title></circle>')
        parts.append(f'<text x="{W-20}" y="{legend_y}" class="tick" text-anchor="end" fill="{c}">{html.escape(name)}</text>')
        legend_y += 14
    ticks = sorted({p[0] for p in pts})
    if len(ticks) > 8:  # many distinct x values (e.g. recall): evenly spaced labels instead
        lo, hi = ticks[0], ticks[-1]
        ticks = [lo + (hi - lo) * i / 5 for i in range(6)] if not logx else ticks[:: max(1, len(ticks) // 6)]
    for x in ticks:
        parts.append(f'<text x="{X(x):.1f}" y="{H-B+14}" class="tick" text-anchor="middle">{x:.4g}</text>')
    parts.append("</svg>")
    return "".join(parts)


def scaling_section(ok: List[Dict[str, Any]], vary: str, label: str) -> str:
    """Plot QPS vs `vary` for records where all other key parameters agree."""
    keys = ["metric", "k", "batch_size", "dataset.n", "dataset.d"]
    keys.remove(vary)
    groups: Dict[Tuple, Dict[str, List[Tuple[float, float]]]] = {}
    for r in ok:
        f = schema.flatten(r)
        g = tuple(f.get(k) for k in keys)
        groups.setdefault(g, {}).setdefault(r["backend"], []).append((float(f[vary]), r["qps"]))
    out = []
    for g, series in groups.items():
        if max(len(v) for v in series.values()) < 2:
            continue
        title = ", ".join(f"{k}={v}" for k, v in zip(keys, g))
        out.append(f"<h4>{html.escape(title)}</h4>" + line_chart(series, label, "QPS"))
    return "".join(out) or unavailable(f"Needs at least two {label} values with other parameters fixed.")


def pareto_section(ok: List[Dict[str, Any]]) -> str:
    """Recall@k (x) vs QPS (y) per backend for each workload with an approximate index.

    Exact backends appear as single points at their measured recall, so the
    curves show what an approximate index trades for speed."""
    if not any(r["backend_kind"] == "approximate" for r in ok):
        return unavailable("No approximate index has been measured; Pareto curves need IVF runs.")
    keys = ["metric", "k", "batch_size", "dataset.n", "dataset.d"]
    groups: Dict[Tuple, Dict[str, List[Tuple[float, float]]]] = {}
    has_approx = set()
    for r in ok:
        if r.get("recall_at_k") is None or r.get("qps") is None:
            continue
        f = schema.flatten(r)
        g = tuple(f.get(k) for k in keys)
        groups.setdefault(g, {}).setdefault(r["backend"], []).append((float(r["recall_at_k"]), r["qps"]))
        if r["backend_kind"] == "approximate":
            has_approx.add(g)
    out = []
    for g, series in groups.items():
        if g not in has_approx:
            continue
        title = ", ".join(f"{k}={v}" for k, v in zip(keys, g))
        rows = sorted(((b, x, y) for b, pts in series.items() for x, y in pts), key=lambda t: (t[0], t[1]))
        out.append(f"<h4>{html.escape(title)}</h4>" + line_chart(series, "recall@k", "QPS", logx=False) +
                   table([dict(backend=b, recall=x, qps=y) for b, x, y in rows],
                         [("backend", "Backend"), ("recall", "Recall@k"), ("qps", "QPS")]))
    return "".join(out) or unavailable("No workload had both recall and QPS for an approximate index.")


def build_sections(records: List[Dict[str, Any]], rejected: List[str]) -> Dict[str, str]:
    ok = [r for r in records if r["status"] == "ok"]
    other = [r for r in records if r["status"] != "ok"]
    s: Dict[str, str] = {}
    if not ok:
        for sid, _, desc in SECTIONS:
            s[sid] = unavailable(desc)
        s["config"] = unavailable("No completed runs were found.") + (
            table(other, [("experiment_id", "Experiment"), ("status", "Status"), ("status_reason", "Reason")])
            if other else "")
        return s

    base_cols = [("backend", "Backend"), ("device", "Device"), ("metric", "Metric"),
                 ("dataset.n", "n"), ("dataset.d", "d"), ("batch_size", "Batch"), ("k", "k")]
    flat = [schema.flatten(r) for r in ok]
    best = {}
    for r in flat:
        b = r["backend"]
        if b not in best or r["qps"] > best[b]["qps"]:
            best[b] = r
    s["summary"] = ("<p>Best measured QPS per backend (each at its own configuration; compare "
                    "configurations in the sections below).</p>" +
                    table(list(best.values()), base_cols + [("qps", "QPS"), ("latency_p99_ms", "P99 ms"),
                                                             ("recall_at_k", "Recall@k")]))
    runs = sorted({(r["run_id"], r["git_commit"], r["profile"], r.get("hardware.gpu") or "—",
                    r.get("hardware.cpu") or "—", r.get("software.nvcc") or "—") for r in flat})
    s["config"] = table([dict(zip(["run", "commit", "profile", "gpu", "cpu", "nvcc"], x)) for x in runs],
                        [("run", "Run"), ("commit", "Commit"), ("profile", "Profile"), ("gpu", "GPU"),
                         ("cpu", "CPU"), ("nvcc", "CUDA")])
    if other:
        s["config"] += "<h4>Not measured</h4>" + table(
            other, [("experiment_id", "Experiment"), ("status", "Status"), ("status_reason", "Reason")])
    s["throughput"] = table(flat, base_cols + [("qps", "QPS"), ("recall_at_k", "Recall@k"), ("index_build_s", "Build s")])
    s["latency"] = table(flat, base_cols + [("latency_p50_ms", "P50"), ("latency_p90_ms", "P90"),
                                            ("latency_p95_ms", "P95"), ("latency_p99_ms", "P99")])
    gpu = [r for r in flat if r.get("gpu_memory_bytes")]
    s["memory"] = table(gpu, base_cols + [("gpu_memory_bytes", "Device bytes"), ("cpu_memory_bytes", "Host bytes")]) if gpu \
        else unavailable("No GPU backend reported device memory.")
    kern = [r for r in flat if r.get("kernel_ms") is not None]
    s["kernel"] = table(kern, base_cols + [("kernel_ms", "Distance ms"), ("gpu_resident_ms", "GPU-resident ms"),
                                           ("h2d_ms", "H2D ms"), ("d2h_ms", "D2H ms"), ("latency_mean_ms", "End-to-end ms")]) if kern \
        else unavailable("No CUDA-event timings were recorded.")
    s["batch"] = scaling_section(ok, "batch_size", "batch size")
    s["dimension"] = scaling_section(ok, "dataset.d", "dimension")
    s["dataset"] = scaling_section(ok, "dataset.n", "vectors (n)")
    s["pareto"] = pareto_section(ok)
    for sid, _, desc in SECTIONS:
        s.setdefault(sid, unavailable(desc))
    if rejected:
        s["config"] += "<h4>Excluded inputs</h4><ul>" + "".join(f"<li>{html.escape(x)}</li>" for x in rejected) + "</ul>"
    return s


def render(records: List[Dict[str, Any]], rejected: List[str], title: str = "WarpIndex Benchmark Report") -> str:
    with open(TEMPLATE) as f:
        tpl = f.read()
    ok = [r for r in records if r["status"] == "ok"]
    banner = ("" if ok else
              '<div class="banner">Experimental results are unavailable. No measured benchmark records were '
              'found, so this report contains no performance numbers.</div>')
    sections = build_sections(records, rejected)
    toc = "".join(f'<li><a href="#{sid}">{html.escape(t)}</a></li>' for sid, t, _ in SECTIONS)
    body = "".join(f'<section id="{sid}"><h2>{html.escape(t)}</h2><p class="desc">{html.escape(d)}</p>{sections[sid]}</section>'
                   for sid, t, d in SECTIONS)
    meta = (f"Generated {_dt.datetime.now(_dt.timezone.utc):%Y-%m-%d %H:%M UTC} from "
            f"{len(records)} record(s) ({len(ok)} measured).")
    return (tpl.replace("{{TITLE}}", html.escape(title)).replace("{{META}}", html.escape(meta))
               .replace("{{BANNER}}", banner).replace("{{TOC}}", toc).replace("{{BODY}}", body))


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="results/raw", help="directory (searched recursively) or JSON files")
    p.add_argument("--out", default="results/report.html")
    p.add_argument("--title", default="WarpIndex Benchmark Report")
    args = p.parse_args(argv)
    if os.path.isdir(args.results):
        paths = sorted(glob.glob(os.path.join(args.results, "**", "*.json"), recursive=True))
    elif os.path.exists(args.results):
        paths = [args.results]
    else:
        print(f"note: {args.results} does not exist; generating a report without results")
        paths = []
    records, rejected = load_records(paths)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        f.write(render(records, rejected, args.title))
    print(f"wrote {args.out}: {len(records)} records, {len(rejected)} rejected")
    return 0


if __name__ == "__main__":
    sys.exit(main())
