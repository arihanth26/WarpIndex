# SPDX-License-Identifier: MIT
"""Shared plumbing for the experiment scripts (Phases 2-9).

Every experiment:
  * takes --out DIR (writes <name>.json and summary.txt there), --quick (tiny
    CPU-sized run used by CI), --device, --dataset;
  * records the environment and git commit with each run;
  * records every configuration it tries, with status ok / skipped / failed
    and the reason, never substituting another method;
  * measures QPS as queries / wall-clock seconds over full passes after a
    warm-up, and recall@k against a float64 exact oracle.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from typing import Callable, Dict, List, Optional

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "python"))
sys.path.insert(0, ROOT)

from benchmarks.runners import sysinfo  # noqa: E402
from benchmarks.runners.run_benchmark import ground_truth, recall_at_k  # noqa: E402
from benchmarks.workloads import datasets, synthetic  # noqa: E402


def parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dataset", default="synthetic", help="synthetic | an ann-benchmarks name (see datasets.py)")
    p.add_argument("--n", type=int, default=1_000_000, help="synthetic: base vectors")
    p.add_argument("--d", type=int, default=128, help="synthetic: dimension")
    p.add_argument("--nq", type=int, default=2000)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--quick", action="store_true", help="tiny CPU run for CI")
    return p


class Workload:
    def __init__(self, name, base, queries, metric, meta):
        self.name, self.base, self.queries, self.metric, self.meta = name, base, queries, metric, meta
        self._truth: Dict[int, np.ndarray] = {}

    def truth(self, k: int) -> np.ndarray:
        if k not in self._truth:
            self._truth[k] = ground_truth(self.base, self.queries, k, self.metric)[1]
        return self._truth[k]


def workload(args, metric: Optional[str] = None) -> Workload:
    if args.quick:
        args.n, args.d, args.nq, args.reps, args.batch = 6000, 16, 64, 1, 32
        if args.device.startswith("cuda") and not cuda_available():
            args.device = "cpu"
    if args.dataset == "synthetic":
        wl = synthetic.make_workload(args.n, args.d, args.nq, 1234, base_distribution="clustered",
                                     query_distribution="near", similarity=0.8)
        return Workload("synthetic-clustered", wl.base, wl.queries, metric or "l2", wl.metadata)
    ds = datasets.load(args.dataset, max_queries=args.nq)
    return Workload(ds.name, ds.base, ds.queries, metric or ds.metric, ds.metadata)


def cuda_available() -> bool:
    try:
        import warpindex

        return warpindex.native_available() and warpindex.built_with_cuda() and warpindex.cuda_device_count() > 0
    except Exception:
        return False


def timed_search(search: Callable[[np.ndarray], tuple], queries: np.ndarray, batch: int, reps: int) -> dict:
    batches = [queries[i:i + batch] for i in range(0, len(queries), batch)]
    search(batches[0])  # warm-up
    lat = []
    t0 = time.perf_counter()
    for _ in range(reps):
        for b in batches:
            s = time.perf_counter()
            search(b)
            lat.append(time.perf_counter() - s)
    wall = time.perf_counter() - t0
    lat_ms = np.asarray(lat) * 1e3
    return {"qps": reps * len(queries) / wall, "latency_p50_ms": float(np.percentile(lat_ms, 50)),
            "latency_p99_ms": float(np.percentile(lat_ms, 99))}


def recall(found_ids: np.ndarray, truth: np.ndarray) -> float:
    return float(recall_at_k(found_ids, truth))


class Recorder:
    def __init__(self, name: str, args):
        # One output file per (experiment, dataset[, method filter]) so runs of
        # the same experiment on several datasets never overwrite each other.
        tag = getattr(args, "dataset", "synthetic")
        methods = getattr(args, "methods", "all")
        if methods and methods != "all":
            tag += "-" + methods.replace(",", "+")
        if getattr(args, "device", "cuda:0") == "cpu" and not getattr(args, "quick", False):
            tag += "-cpu"
        name = f"{name}-{tag}"
        self.name, self.args = name, args
        commit, dirty = sysinfo.git_state(ROOT)
        self.doc = {"experiment": name.split("-", 1)[0] if name.startswith("exp_") else name, "tag": name, "args": {k: v for k, v in vars(args).items()},
                    "git_commit": commit, "git_dirty": dirty, "hardware": sysinfo.hardware(),
                    "software": sysinfo.software(), "started": time.time(), "records": []}

    def run(self, config: dict, fn: Callable[[], dict]) -> Optional[dict]:
        """Run one configuration; exceptions become status=failed records."""
        rec = dict(config)
        try:
            rec.update(fn())
            rec.setdefault("status", "ok")
        except Skip as exc:
            rec.update(status="skipped", reason=str(exc))
        except Exception as exc:  # recorded, never hidden
            rec.update(status="failed", reason=f"{type(exc).__name__}: {exc}",
                       trace=traceback.format_exc(limit=3))
        self.doc["records"].append(rec)
        self._checkpoint()
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items() if k != "trace"}),
              flush=True)
        return rec

    def _checkpoint(self) -> None:
        """Save progress after every configuration, so a job stopped by its time
        limit keeps everything measured so far (marked "partial": true)."""
        os.makedirs(self.args.out, exist_ok=True)
        tmp = os.path.join(self.args.out, f"{self.name}.json.tmp")
        with open(tmp, "w") as f:
            json.dump(dict(self.doc, partial=True), f, indent=1, default=str)
        os.replace(tmp, os.path.join(self.args.out, f"{self.name}.json"))

    def write(self, columns: List[str]) -> str:
        os.makedirs(self.args.out, exist_ok=True)
        self.doc["finished"] = time.time()
        path = os.path.join(self.args.out, f"{self.name}.json")
        with open(path, "w") as f:
            json.dump(self.doc, f, indent=1, default=str)
        with open(os.path.join(self.args.out, f"{self.name}.summary.txt"), "w") as f:
            f.write(summary_table(self.doc["records"], columns))
        counts: Dict[str, int] = {}
        for r in self.doc["records"]:
            counts[r["status"]] = counts.get(r["status"], 0) + 1
        print(f"wrote {path}; status counts {counts}", flush=True)
        return path


class Skip(Exception):
    """Configuration cannot run here (missing dependency, no GPU)."""


def summary_table(records: List[dict], columns: List[str]) -> str:
    rows = [[_fmt(r.get(c)) for c in columns] for r in records if r.get("status") == "ok"]
    widths = [max(len(c), *(len(row[i]) for row in rows)) if rows else len(c) for i, c in enumerate(columns)]
    lines = ["  ".join(c.ljust(w) for c, w in zip(columns, widths))]
    lines += ["  ".join(v.ljust(w) for v, w in zip(row, widths)) for row in rows]
    for r in records:
        if r.get("status") != "ok":
            lines.append(f"[{r.get('status')}] {r.get('method', '')} {r.get('params', '')}: {r.get('reason', '')[:140]}")
    return "\n".join(lines) + "\n"


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    return "-" if v is None else str(v)


def faiss_or_skip(gpu: bool):
    try:
        import faiss  # type: ignore
    except ImportError:
        raise Skip("faiss not installed") from None
    if gpu and not hasattr(faiss, "StandardGpuResources"):
        raise Skip("faiss has no GPU support")
    return faiss


def normalized(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return np.ascontiguousarray(np.where(n == 0, 0, x / np.where(n == 0, 1, n)), dtype=np.float32)
