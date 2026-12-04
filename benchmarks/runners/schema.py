# SPDX-License-Identifier: MIT
"""Benchmark result schema (version 1).

One *record* describes one (backend, workload, index config, k, batch size)
measurement. Records are written as JSON (a run file holding run metadata and
a list of records) and as a flattened CSV with one row per record.

Timing classes (all milliseconds; ``null`` when not measured):

1. ``kernel_ms``        CUDA-event time of the distance kernel(s) only.
2. ``gpu_resident_ms``  CUDA-event time of all on-device work for the batch
                        (distance + Top-K), excluding host<->device transfers.
3. ``h2d_ms`` / ``d2h_ms`` CUDA-event transfer time (queries up, results down).
4. ``latency_*_ms``     host wall-clock (``time.perf_counter_ns``) from the
                        start of the search call to results available on the
                        host, per batch — end-to-end retrieval latency.

Phase timings (1-3) are collected in a separate pass because CUDA-event
collection synchronises per tile and would distort end-to-end numbers.
See docs/experiments/METRIC_DEFINITIONS.md for full definitions.
"""

from __future__ import annotations

from typing import Any, Dict, List

SCHEMA_VERSION = 1

# field -> (type(s), required, description)
RECORD_FIELDS: Dict[str, Any] = {
    "experiment_id": (str, True, "Unique ID: <run_id>/<backend>/<workload>/<k>/<batch>"),
    "run_id": (str, True, "ID of the runner invocation"),
    "timestamp_utc": (str, True, "ISO-8601 UTC time the record was produced"),
    "git_commit": (str, True, "HEAD commit of the WarpIndex checkout ('unknown' if unavailable)"),
    "git_dirty": (bool, True, "Working tree had uncommitted changes"),
    "profile": (str, True, "Benchmark profile name (smoke/standard/large/custom)"),
    "status": (str, True, "ok | skipped | unavailable | failed"),
    "status_reason": (str, False, "Why the record is not 'ok'"),
    "backend": (str, True, "Backend name from benchmarks/baselines/REGISTRY"),
    "backend_kind": (str, True, "exact | approximate"),
    "device": (str, True, "cpu | cuda:<N>"),
    "precision": (str, True, "fp32 (only precision in Phase 0)"),
    "hardware": (dict, True, "CPU model, cores, RAM, GPU names/memory/driver"),
    "software": (dict, True, "Python/NumPy/compiler/CUDA/library versions"),
    "dataset": (dict, True, "n, d, distributions, seed, similarity, ..."),
    "index": (dict, True, "index type, metric, backend-specific parameters"),
    "metric": (str, True, "l2 | inner_product | cosine"),
    "k": (int, True, "Neighbours per query"),
    "batch_size": (int, True, "Queries per search call"),
    "num_queries": (int, True, "Total measured queries"),
    "warmup_iterations": (int, True, "Untimed batches before measurement"),
    "repetitions": (int, True, "Measured passes over the query set"),
    "qps": ((float, type(None)), True, "Measured queries / total measured wall time"),
    "latency_p50_ms": ((float, type(None)), True, "Per-batch end-to-end latency percentiles"),
    "latency_p90_ms": ((float, type(None)), True, ""),
    "latency_p95_ms": ((float, type(None)), True, ""),
    "latency_p99_ms": ((float, type(None)), True, ""),
    "latency_mean_ms": ((float, type(None)), True, ""),
    "recall_at_k": ((float, type(None)), True, "Mean |result ∩ exact top-k| / k vs float64 oracle"),
    "kernel_ms": ((float, type(None)), True, "Mean per batch; CUDA events"),
    "gpu_resident_ms": ((float, type(None)), True, "Mean per batch; CUDA events"),
    "h2d_ms": ((float, type(None)), True, "Mean per batch; CUDA events"),
    "d2h_ms": ((float, type(None)), True, "Mean per batch; CUDA events"),
    "index_build_s": ((float, type(None)), True, "Wall-clock index construction time"),
    "gpu_memory_bytes": ((int, type(None)), True, "Persistent device memory of the index"),
    "cpu_memory_bytes": ((int, type(None)), True, "Persistent host memory of the index"),
    "peak_rss_bytes": ((int, type(None)), True, "Process peak RSS after the measurement"),
}

CSV_COLUMNS: List[str] = [
    "experiment_id", "run_id", "timestamp_utc", "git_commit", "profile", "status", "status_reason",
    "backend", "device", "precision", "metric", "dataset.n", "dataset.d", "dataset.base_distribution",
    "dataset.query_distribution", "dataset.seed", "k", "batch_size", "num_queries", "qps",
    "latency_p50_ms", "latency_p90_ms", "latency_p95_ms", "latency_p99_ms", "latency_mean_ms",
    "recall_at_k", "kernel_ms", "gpu_resident_ms", "h2d_ms", "d2h_ms", "index_build_s",
    "gpu_memory_bytes", "cpu_memory_bytes", "peak_rss_bytes", "hardware.gpu", "hardware.cpu",
]

STATUSES = ("ok", "skipped", "unavailable", "failed")


def validate_record(rec: Dict[str, Any]) -> List[str]:
    """Return a list of problems (empty if the record is valid)."""
    problems = []
    for name, (types, required, _) in RECORD_FIELDS.items():
        if name not in rec:
            if required:
                problems.append(f"missing field {name!r}")
            continue
        if not isinstance(rec[name], types) or (types is int and isinstance(rec[name], bool)):
            problems.append(f"field {name!r} has type {type(rec[name]).__name__}")
    if rec.get("status") not in STATUSES:
        problems.append(f"invalid status {rec.get('status')!r}")
    if rec.get("status") == "ok":
        for f in ("qps", "latency_p50_ms", "recall_at_k"):
            if rec.get(f) is None:
                problems.append(f"status ok but {f} is null")
    elif not rec.get("status_reason"):
        problems.append("non-ok record without status_reason")
    return problems


def flatten(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten one level of nested dicts with '.' for CSV output."""
    out: Dict[str, Any] = {}
    for k, v in rec.items():
        if isinstance(v, dict):
            for k2, v2 in v.items():
                out[f"{k}.{k2}"] = v2
        else:
            out[k] = v
    return out
