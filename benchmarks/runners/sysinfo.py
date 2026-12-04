# SPDX-License-Identifier: MIT
"""Hardware / software / provenance capture for benchmark records.

Only read-only, local queries are performed (no network). Every probe is
best-effort: a missing tool yields ``None`` rather than an exception.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from typing import Dict, Optional, Tuple


def _run(cmd, timeout=10) -> Optional[str]:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def git_state(repo_root: str) -> Tuple[str, bool]:
    if not shutil.which("git"):
        return "unknown", False
    commit = _run(["git", "-C", repo_root, "rev-parse", "HEAD"]) or "unknown"
    status = _run(["git", "-C", repo_root, "status", "--porcelain"])
    return commit, bool(status)


def cpu_model() -> Optional[str]:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def total_ram_bytes() -> Optional[int]:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None


def available_ram_bytes() -> Optional[int]:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def gpu_info() -> Optional[list]:
    if not shutil.which("nvidia-smi"):
        return None
    out = _run([
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.free,driver_version,compute_cap",
        "--format=csv,noheader,nounits",
    ])
    if not out:
        return None
    gpus = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 6:
            gpus.append({
                "index": int(parts[0]), "name": parts[1], "memory_total_mib": int(parts[2]),
                "memory_free_mib": int(parts[3]), "driver": parts[4], "compute_capability": parts[5],
            })
    return gpus


def hardware() -> Dict[str, object]:
    gpus = gpu_info()
    return {
        "hostname": platform.node(),
        "cpu": cpu_model(),
        "logical_cpus": os.cpu_count(),
        "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
        "ram_bytes": total_ram_bytes(),
        "gpu": ", ".join(g["name"] for g in gpus) if gpus else None,
        "gpus": gpus,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


def software() -> Dict[str, object]:
    import numpy as np

    info: Dict[str, object] = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "nvcc": None,
        "warpindex": None,
        "warpindex_cuda": None,
        "faiss": None,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    nvcc = _run(["nvcc", "--version"]) if shutil.which("nvcc") else None
    if nvcc:
        info["nvcc"] = nvcc.splitlines()[-1]
    try:
        import warpindex

        info["warpindex"] = warpindex.__version__
        info["warpindex_native"] = warpindex.native_available()
        info["warpindex_cuda"] = warpindex.built_with_cuda()
    except ImportError:
        pass
    try:
        import faiss  # type: ignore

        info["faiss"] = getattr(faiss, "__version__", "unknown")
    except ImportError:
        pass
    return info


def peak_rss_bytes() -> Optional[int]:
    try:
        import resource

        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(kb) * (1 if sys.platform == "darwin" else 1024)
    except (ImportError, OSError):
        return None
