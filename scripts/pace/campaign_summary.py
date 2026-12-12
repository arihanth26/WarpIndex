#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compact text summary of the newest result directory per campaign job.

    python3 scripts/pace/campaign_summary.py [results/pace]

Reads only files the jobs wrote (job.log, ctest/pytest logs, benchmark JSON,
Nsight CSVs, scaling.jsonl) and prints measured values verbatim; nothing is
estimated or filled in. Missing outputs are reported as missing.
"""

from __future__ import annotations

import csv
import glob
import json
import os
import re
import sys

JOBS = ["corr-h100", "corr-v100", "corr-a100", "corr-l40s", "profile", "bench-std", "bench-ivf", "multi2", "multi4"]
JOBS2 = ["c2-corr-h100", "c2-corr-v100", "c2-ivf-synth", "c2-ivf-real", "c2-adapt", "c2-filter", "c2-stream",
         "c2-cache", "c2-scale", "c2-serve", "c2-paper"]


def newest(root: str, name: str):
    best = None
    for d in glob.glob(os.path.join(root, f"warpindex-{name}-*")):
        m = re.search(r"-(\d+)$", d)
        if m and (best is None or int(m.group(1)) > best[0]):
            best = (int(m.group(1)), d)
    return best


def tail(path: str, pattern: str, n: int = 3):
    if not os.path.exists(path):
        return []
    with open(path, errors="replace") as f:
        return [ln.rstrip() for ln in f if re.search(pattern, ln)][-n:]


def correctness(d: str):
    for ln in tail(os.path.join(d, "ctest_cpu.log"), r"tests passed|tests failed", 1):
        print("   ctest cpu :", ln.strip())
    for ln in tail(os.path.join(d, "ctest_cuda.log"), r"tests passed|tests failed|\*\*\*Failed|Skipped", 4):
        print("   ctest cuda:", ln.strip())
    for ln in tail(os.path.join(d, "pytest.log"), r"passed|failed|error", 1):
        print("   pytest    :", ln.strip())
    for ln in tail(os.path.join(d, "build.log"), r"error", 3):
        print("   build     :", ln.strip()[:160])


def bench(d: str):
    files = sorted(glob.glob(os.path.join(d, "raw", "*.json")))
    if not files:
        print("   no benchmark JSON (see benchmark.log)")
        for ln in tail(os.path.join(d, "benchmark.log"), r"Error|error|Traceback", 3):
            print("   ", ln[:160])
        return
    with open(files[-1]) as f:
        doc = json.load(f)
    counts = {}
    for r in doc["records"]:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print(f"   records: {counts}")
    print(f"   {'backend':<31}{'metric':<9}{'n':>8}{'d':>5}{'k':>4}{'b':>4}{'np':>4}{'QPS':>11}{'p50ms':>9}"
          f"{'resid_ms':>9}{'recall':>8}")
    for r in doc["records"]:
        if r["status"] != "ok":
            continue
        ds = r.get("dataset") or {}
        npb = (r.get("index") or {}).get("nprobe", "")
        res = r.get("gpu_resident_ms")
        print(f"   {r['backend']:<31}{r['metric']:<9}{ds.get('n', ''):>8}{ds.get('d', ''):>5}{r['k']:>4}"
              f"{r['batch_size']:>4}{str(npb):>4}{r['qps']:>11.0f}{r['latency_p50_ms']:>9.3f}"
              f"{(f'{res:.3f}' if res is not None else '-'):>9}{r['recall_at_k']:>8.4f}")
    for r in doc["records"]:
        if r["status"] in ("failed", "unavailable"):
            print(f"   [{r['status']}] {r['backend']} {r['metric']} k={r['k']}: {r['status_reason'][:110]}")


def profile(d: str):
    for f in sorted(glob.glob(os.path.join(d, "profiles", "*cuda_gpu_kern_sum*.csv"))):
        print(f"   nsys {os.path.basename(f)}")
        with open(f) as fh:
            rows = list(csv.DictReader(fh))
        for row in rows[:6]:
            name = row.get("Name", "")
            name = re.sub(r"\(.*", "", name)[:60]
            print(f"     {row.get('Time (%)', ''):>6}%  total {float(row.get('Total Time (ns)', 0)) / 1e6:9.3f} ms"
                  f"  n={row.get('Instances', ''):>5}  avg {float(row.get('Avg (ns)', 0)) / 1e6:8.3f} ms  {name}")
    want = ("Duration", "Memory Throughput", "DRAM Throughput", "Compute (SM) Throughput", "Achieved Occupancy")
    for f in sorted(glob.glob(os.path.join(d, "profiles", "ncu*.csv"))):
        print(f"   ncu {os.path.basename(f)}")
        seen = {}
        with open(f, errors="replace") as fh:
            lines = [ln for ln in fh if ln.startswith('"')]
        for row in csv.DictReader(lines):
            name = re.sub(r"\(.*", "", row.get("Kernel Name", ""))[:48]
            if row.get("Metric Name") in want:
                seen.setdefault(name, {}).setdefault(row["Metric Name"], f"{row['Metric Value']} {row['Metric Unit']}")
        for name, m in seen.items():
            print(f"     {name:<48} " + "; ".join(f"{k}={v}" for k, v in m.items()))
    for ln in tail(os.path.join(d, "job.log"), r"END ", 12):
        print("   ", ln)


def multi(d: str):
    for ln in tail(os.path.join(d, "job.log"), r"GPU \d|visible|scaling|END", 12):
        print("   ", ln)
    for ln in tail(os.path.join(d, "sharded.log"), r"passed|failed|skipped", 1):
        print("   sharded test:", ln.strip())
    p = os.path.join(d, "scaling.jsonl")
    if os.path.exists(p):
        with open(p) as f:
            for ln in f:
                if ln.strip().startswith("{"):
                    r = json.loads(ln)
                    print(f"   G={r['device'].count(',') + 1}  qps={r['qps']}  p50={r['latency_p50_ms']} ms  "
                          f"resident={r['gpu_resident_ms']} ms  ({r['device']})")


def experiments(d: str):
    for ln in tail(os.path.join(d, "job.log"), r"END |status", 20):
        print("   ", ln)
    for f in sorted(glob.glob(os.path.join(d, "exp", "*.summary.txt"))):
        print(f"   --- {os.path.basename(f)}")
        with open(f) as fh:
            lines = fh.read().splitlines()
        for ln in lines[:60]:
            print("   ", ln[:170])
        if len(lines) > 60:
            print(f"    ... {len(lines) - 60} more lines in {f}")
    for f in sorted(glob.glob(os.path.join(d, "*.log"))):
        if os.path.basename(f) in ("job.log",):
            continue
        for ln in tail(f, r"Traceback|Error|error:|FAILED|passed|failed", 3):
            print(f"   {os.path.basename(f)}: {ln.strip()[:170]}")
    if os.path.isdir(os.path.join(d, "paper")):
        print("   paper outputs:", ", ".join(sorted(os.listdir(os.path.join(d, "paper")))))


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    two = "--campaign2" in sys.argv
    root = args[0] if args else "results/pace"
    for name in (JOBS2 if two else JOBS):
        hit = newest(root, name)
        if not hit:
            print(f"== {name}: no result directory")
            continue
        jid, d = hit
        print(f"== {name} (job {jid}) {d}")
        for ln in tail(os.path.join(d, "job.log"), r"status|FAILED|WARNING", 3):
            print("   ", ln)
        if "corr" in name:
            correctness(d)
        elif name.startswith("c2-"):
            experiments(d)
        elif name.startswith("bench"):
            bench(d)
        elif name == "profile":
            profile(d)
        else:
            multi(d)
    return 0


if __name__ == "__main__":
    sys.exit(main())
