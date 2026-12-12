# SPDX-License-Identifier: MIT
"""WarpIndex benchmark runner.

Examples (from the repository root)::

    # Show the plan, memory estimates and skip decisions; touches no data.
    python -m benchmarks.runners.run_benchmark --profile smoke --dry-run

    # Run a profile; writes results/raw/<run_id>.json and .csv
    python -m benchmarks.runners.run_benchmark --profile standard --output results/raw

Design rules
------------
* Profiles are explicit lists of sweeps; the full parameter space is never
  expanded implicitly. ``limits.max_experiments`` caps every profile.
* Resource checks run before any data is generated: an experiment whose
  estimated host memory exceeds ``limits.max_host_memory_gb`` (or the
  machine's available RAM) is recorded as ``skipped`` with the reason.
* A backend that cannot run is recorded as ``unavailable`` — never replaced.
* End-to-end latency is host wall-clock per batch (``time.perf_counter_ns``).
  CUDA-event phase timings come from a separate, synchronising pass.
* Recall@K is measured against a float64 exact oracle on ``recall_queries``
  queries.
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import itertools
import json
import os
import sys
import time
import uuid
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from benchmarks.baselines import BaselineUnavailable, create
from benchmarks.runners import schema, sysinfo
from benchmarks.workloads import synthetic

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIG_DIR = os.path.join(REPO_ROOT, "benchmarks", "configs")


# --------------------------------------------------------------------------- config
def load_profile(name_or_path: str) -> Dict[str, Any]:
    try:
        import yaml  # type: ignore
    except ImportError:
        sys.exit("PyYAML is required to read benchmark profiles: pip install pyyaml")
    path = name_or_path
    if not os.path.exists(path):
        path = os.path.join(CONFIG_DIR, f"{name_or_path}.yaml")
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if "sweeps" not in cfg:
        raise ValueError(f"{path} is not a runnable profile (no 'sweeps')")
    return cfg


def expand(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Expand each sweep's lists (bounded per sweep) into experiment dicts."""
    exps = []
    for sweep in cfg["sweeps"]:
        for n, d, metric, batch, k in itertools.product(
            sweep["dataset_sizes"], sweep["dimensions"], sweep["metrics"],
            sweep["batch_sizes"], sweep["top_k"],
        ):
            exps.append(dict(sweep=sweep["name"], n=int(n), d=int(d), metric=metric,
                             batch_size=int(batch), k=int(k)))
    # The same point can appear in several sweeps; measure it once.
    seen, unique = set(), []
    for e in exps:
        key = (e["n"], e["d"], e["metric"], e["batch_size"], e["k"])
        if key not in seen:
            seen.add(key)
            unique.append(e)
    return unique


def estimate_host_bytes(n: int, d: int, nq: int, k: int, batch: int) -> int:
    base = 4 * n * d
    generation = synthetic.estimate_bytes(n, d, nq, k)
    # numpy-flat keeps a float32 copy, norms and a bounded (256 MiB) score chunk;
    # the float64 oracle holds a float64 copy of the base (8nd) and <= 64 MiB of scores.
    oracle = 8 * n * d
    return base * 2 + generation + oracle + (256 << 20) + (64 << 20) + 16 * nq * k


# ------------------------------------------------------------------- ground truth
def ground_truth(base: np.ndarray, queries: np.ndarray, k: int, metric: str,
                 chunk_bytes: int = 64 << 20) -> Tuple[np.ndarray, np.ndarray]:
    """Exact top-k in float64 (BLAS expansion in float64), ties by ascending ID.

    Accurate to ~1e-12 relative for the synthetic data used here; validated
    against warpindex.reference on small inputs in tests/python/test_benchmarks.py.
    """
    x = base.astype(np.float64)
    q = queries.astype(np.float64)
    n = x.shape[0]
    keep = min(k, n)
    xsq = np.einsum("ij,ij->i", x, x)
    xn = np.sqrt(xsq)
    out_s = np.full((q.shape[0], k), np.nan)
    out_i = np.full((q.shape[0], k), -1, np.int64)
    rows = max(1, chunk_bytes // max(1, 8 * n))
    higher = metric != "l2"
    ids = np.arange(n)
    for lo in range(0, q.shape[0], rows):
        qc = q[lo:lo + rows]
        dots = qc @ x.T
        if metric == "l2":
            s = np.maximum(np.einsum("ij,ij->i", qc, qc)[:, None] - 2 * dots + xsq[None, :], 0)
        elif metric == "inner_product":
            s = dots
        else:
            den = np.sqrt(np.einsum("ij,ij->i", qc, qc))[:, None] * xn[None, :]
            s = np.where(den == 0, 0.0, dots / np.where(den == 0, 1, den))
        s32 = s.astype(np.float32)
        for r in range(s.shape[0]):
            key = -s32[r] if higher else s32[r]
            order = np.lexsort((ids, key))[:keep]
            out_s[lo + r, :keep] = s[r, order]
            out_i[lo + r, :keep] = order
    return out_s, out_i


def recall_at_k(found: np.ndarray, truth: np.ndarray) -> float:
    """Mean |found_q ∩ truth_q| / |truth_q| (valid IDs only)."""
    total = 0.0
    for f, t in zip(found, truth):
        t = t[t >= 0]
        if len(t) == 0:
            continue
        total += len(np.intersect1d(f[f >= 0], t)) / len(t)
    return total / max(1, len(truth))


# -------------------------------------------------------------------- measurement
def batches(q: np.ndarray, size: int) -> Iterable[np.ndarray]:
    for lo in range(0, q.shape[0], size):
        yield q[lo:lo + size]


def measure(backend, queries: np.ndarray, k: int, batch: int, warmup: int, reps: int) -> Dict[str, Any]:
    it = itertools.cycle(list(batches(queries, batch)))
    for _ in range(warmup):
        backend.search(next(it), k)
    lat_ns: List[int] = []
    total_q = 0
    t0 = time.perf_counter_ns()
    for _ in range(reps):
        for qb in batches(queries, batch):
            s = time.perf_counter_ns()
            backend.search(qb, k)
            lat_ns.append(time.perf_counter_ns() - s)
            total_q += qb.shape[0]
    wall = (time.perf_counter_ns() - t0) / 1e9
    lat_ms = np.asarray(lat_ns, dtype=np.float64) / 1e6
    return {
        "qps": float(total_q / wall) if wall > 0 else None,
        "latency_p50_ms": float(np.percentile(lat_ms, 50)),
        "latency_p90_ms": float(np.percentile(lat_ms, 90)),
        "latency_p95_ms": float(np.percentile(lat_ms, 95)),
        "latency_p99_ms": float(np.percentile(lat_ms, 99)),
        "latency_mean_ms": float(lat_ms.mean()),
        "num_queries": int(total_q),
    }


def phase_timings(backend, queries: np.ndarray, k: int, batch: int) -> Dict[str, Optional[float]]:
    keys = ("kernel_ms", "gpu_resident_ms", "h2d_ms", "d2h_ms")
    if not hasattr(backend, "search_with_timings") or not backend.device.startswith("cuda"):
        return dict.fromkeys(keys)
    acc = {key: [] for key in keys}
    for qb in batches(queries, batch):
        backend.search_with_timings(qb, k)
        t = backend.kernel_timings()
        if not t or t.get("distance_ms", -1) < 0:
            return dict.fromkeys(keys)
        acc["kernel_ms"].append(t["distance_ms"])
        acc["gpu_resident_ms"].append(t["distance_ms"] + t["topk_ms"])
        acc["h2d_ms"].append(t["h2d_ms"])
        acc["d2h_ms"].append(t["d2h_ms"])
    return {key: float(np.mean(v)) for key, v in acc.items()}


# --------------------------------------------------------------------------- backends
def backend_specs(cfg: Dict[str, Any], override: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """Normalise the profile's ``backends`` mapping.

    A value is either a device string (``numpy-flat: cpu``) or a dict::

        ivf-gpu:                       # label used in records
          backend: warpindex-ivf-flat-cuda   # registry name (default: the label)
          device: "cuda:0"
          params: {nlist: 1024}        # build-time parameters
          search: {nprobe: [1, 4, 16]} # search-time sweep (one record per value)
    """
    raw: Dict[str, Any] = dict(cfg["backends"])
    if override:
        raw = {b: raw.get(b, "cuda:0" if "cuda" in b or "gpu" in b else "cpu") for b in override}
    specs = []
    for label, v in raw.items():
        if isinstance(v, str):
            v = {"device": v}
        search = v.get("search") or {}
        keys = sorted(search)
        points = [dict(zip(keys, combo)) for combo in itertools.product(*(search[k] for k in keys))] or [{}]
        specs.append(dict(label=label, backend=v.get("backend", label), device=v.get("device", "cpu"),
                          params=dict(v.get("params") or {}), search_points=points))
    return specs


def _suffix(point: Dict[str, Any]) -> str:
    return "".join(f"/{k}={v}" for k, v in sorted(point.items()))


# --------------------------------------------------------------------------- runner
def base_record(ctx: Dict[str, Any], exp: Dict[str, Any], backend_name: str, device: str,
                dataset: Dict[str, Any]) -> Dict[str, Any]:
    rec = {name: None for name in schema.RECORD_FIELDS}
    rec.update(
        experiment_id=f"{ctx['run_id']}/{backend_name}/{exp['metric']}-n{exp['n']}-d{exp['d']}"
                      f"/k{exp['k']}/b{exp['batch_size']}",
        run_id=ctx["run_id"], timestamp_utc=_dt.datetime.now(_dt.timezone.utc).isoformat(),
        git_commit=ctx["git_commit"], git_dirty=ctx["git_dirty"], profile=ctx["profile"],
        status="failed", status_reason="", backend=backend_name, backend_kind="exact",
        device=device, precision=ctx["defaults"].get("precision", "fp32"),
        hardware=ctx["hardware"], software=ctx["software"], dataset=dataset,
        index={"type": "flat", "metric": exp["metric"]}, metric=exp["metric"], k=exp["k"],
        batch_size=exp["batch_size"], num_queries=0,
        warmup_iterations=int(ctx["defaults"].get("warmup_iterations", 1)),
        repetitions=int(ctx["defaults"].get("repetitions", 1)),
    )
    return rec


def plan(cfg: Dict[str, Any], args) -> List[Dict[str, Any]]:
    limits = cfg.get("limits", {})
    d = cfg.get("defaults", {})
    exps = expand(cfg)
    max_exp = int(limits.get("max_experiments", 100))
    if len(exps) > max_exp:
        raise SystemExit(f"profile expands to {len(exps)} experiments > limits.max_experiments={max_exp}")
    budget = float(limits.get("max_host_memory_gb", 8)) * (1 << 30)
    avail = sysinfo.available_ram_bytes()
    for e in exps:
        need = estimate_host_bytes(e["n"], e["d"], int(d.get("num_queries", 128)), e["k"], e["batch_size"])
        e["estimated_host_bytes"] = need
        e["skip_reason"] = None
        if limits.get("requires_allow_large") and not args.allow_large:
            e["skip_reason"] = "profile requires --allow-large"
        elif need > budget:
            e["skip_reason"] = f"estimated host memory {need / 2**30:.1f} GiB > profile limit {budget / 2**30:.1f} GiB"
        elif avail is not None and need > 0.8 * avail:
            e["skip_reason"] = f"estimated host memory {need / 2**30:.1f} GiB > 80% of available RAM"
    return exps


def run(cfg: Dict[str, Any], args) -> Dict[str, Any]:
    defaults = cfg.get("defaults", {})
    limits = cfg.get("limits", {})
    specs = backend_specs(cfg, args.backends)
    commit, dirty = sysinfo.git_state(REPO_ROOT)
    ctx = dict(
        run_id=args.run_id or _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6],
        git_commit=commit, git_dirty=dirty, profile=cfg["profile"], defaults=defaults,
        hardware=sysinfo.hardware(), software=sysinfo.software(),
    )
    exps = plan(cfg, args)
    records: List[Dict[str, Any]] = []
    nq = int(defaults.get("num_queries", 128))
    seed = int(defaults.get("seed", 1234))
    warmup = int(defaults.get("warmup_iterations", 1))
    reps = int(defaults.get("repetitions", 1))
    recall_q = int(limits.get("recall_queries", 128))

    # Group by dataset so each (n, d) workload is generated once.
    by_data: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
    for e in exps:
        by_data.setdefault((e["n"], e["d"]), []).append(e)

    for (n, d), group in by_data.items():
        runnable = [e for e in group if not e["skip_reason"]]
        wl = None
        if runnable:
            wl = synthetic.make_workload(
                n, d, nq, seed, base_distribution=defaults.get("base_distribution", "uniform"),
                query_distribution=defaults.get("query_distribution", "near"),
                similarity=float(defaults.get("similarity", 0.9)),
            )
        dataset = wl.metadata if wl else dict(n=n, d=d, nq=nq, seed=seed)
        truth_cache: Dict[Tuple[str, int], np.ndarray] = {}
        for metric in sorted({e["metric"] for e in group}):
            m_exps = [e for e in group if e["metric"] == metric]
            for spec in specs:
                bname, device = spec["label"], spec["device"]
                backend, build_s, unavailable = None, None, None
                if any(not e["skip_reason"] for e in m_exps):
                    try:
                        backend = create(spec["backend"], metric, device, **spec["params"])
                        t0 = time.perf_counter()
                        backend.build(wl.base)
                        build_s = time.perf_counter() - t0
                    except BaselineUnavailable as exc:
                        unavailable = str(exc)
                    except Exception as exc:  # a build failure is recorded for every experiment
                        unavailable = None
                        backend = exc
                for e in m_exps:
                    for point in spec["search_points"]:
                        rec = base_record(ctx, e, bname, device, dataset)
                        rec["experiment_id"] += _suffix(point)
                        rec["index_build_s"] = build_s
                        rec["index"] = dict(rec["index"], **spec["params"], **point)
                        if e["skip_reason"]:
                            rec.update(status="skipped", status_reason=e["skip_reason"])
                        elif unavailable:
                            rec.update(status="unavailable", status_reason=unavailable)
                        elif isinstance(backend, Exception):
                            rec.update(status="failed",
                                       status_reason=f"build: {type(backend).__name__}: {backend}")
                        else:
                            try:
                                rec["backend_kind"] = backend.kind
                                backend.set_search_params(**point)
                                rec["index"] = dict(rec["index"], type="ivf_flat" if "ivf" in spec["backend"]
                                                    else "flat", **backend.index_params())
                                rec.update(measure(backend, wl.queries, e["k"], e["batch_size"], warmup, reps))
                                rec.update(phase_timings(backend, wl.queries, e["k"], e["batch_size"]))
                                key = (metric, e["k"])
                                if key not in truth_cache:
                                    truth_cache[key] = ground_truth(wl.base, wl.queries[:recall_q], e["k"],
                                                                    metric)[1]
                                _, found = backend.search(wl.queries[:recall_q], e["k"])
                                rec["recall_at_k"] = recall_at_k(found, truth_cache[key])
                                mem = backend.memory_bytes()
                                rec["cpu_memory_bytes"] = int(mem["host"])
                                rec["gpu_memory_bytes"] = int(mem["device"])
                                rec.update(status="ok", status_reason="")
                            except Exception as exc:  # recorded, never hidden
                                rec.update(status="failed", status_reason=f"{type(exc).__name__}: {exc}")
                        rec["peak_rss_bytes"] = sysinfo.peak_rss_bytes()
                        records.append(rec)
                        if args.verbose:
                            print(f"[{rec['status']:>11}] {rec['experiment_id']} {rec['status_reason']}", flush=True)
                del backend
    return {"schema_version": schema.SCHEMA_VERSION, "run_id": ctx["run_id"], "profile": cfg["profile"],
            "description": cfg.get("description", ""), "records": records}


def write_outputs(run_doc: Dict[str, Any], out_dir: str) -> Tuple[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    jpath = os.path.join(out_dir, f"{run_doc['run_id']}.json")
    cpath = os.path.join(out_dir, f"{run_doc['run_id']}.csv")
    with open(jpath, "w") as f:
        json.dump(run_doc, f, indent=2, default=str)
    with open(cpath, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=schema.CSV_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for rec in run_doc["records"]:
            w.writerow(schema.flatten(rec))
    return jpath, cpath


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--profile", default="smoke", help="smoke | standard | large | path/to/profile.yaml")
    p.add_argument("--output", default=os.path.join(REPO_ROOT, "results", "raw"))
    p.add_argument("--backends", nargs="*", help="override the profile's backend list")
    p.add_argument("--run-id", default=None)
    p.add_argument("--allow-large", action="store_true", help="permit profiles marked requires_allow_large")
    p.add_argument("--dry-run", action="store_true", help="print the plan and exit without generating data")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)

    cfg = load_profile(args.profile)
    if args.dry_run:
        exps = plan(cfg, args)
        specs = backend_specs(cfg, args.backends)
        print(f"profile={cfg['profile']} experiments={len(exps)} backends="
              f"{[(sp['label'], sp['device'], len(sp['search_points'])) for sp in specs]}")
        for e in exps:
            status = f"SKIP ({e['skip_reason']})" if e["skip_reason"] else "run"
            print(f"  {e['sweep']:<14} n={e['n']:<9} d={e['d']:<5} {e['metric']:<14} "
                  f"batch={e['batch_size']:<4} k={e['k']:<4} est_host={e['estimated_host_bytes'] / 2**30:6.2f} GiB  {status}")
        return 0
    doc = run(cfg, args)
    bad = [(r["experiment_id"], pr) for r in doc["records"] if (pr := schema.validate_record(r))]
    if bad:
        print(f"WARNING: {len(bad)} records failed schema validation, first: {bad[0]}", file=sys.stderr)
    j, c = write_outputs(doc, args.output)
    counts: Dict[str, int] = {}
    for r in doc["records"]:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print(f"wrote {j} and {c}; record status counts: {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
