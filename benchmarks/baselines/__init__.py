# SPDX-License-Identifier: MIT
"""Benchmark backend registry.

``create(name, metric, device)`` returns a ready backend or raises
``BaselineUnavailable`` with the reason. Status values:
  implemented  - code exists and is exercised by tests in this repository
  unvalidated  - code exists but has not been executed here (missing dependency)
  planned      - not implemented yet; always unavailable
"""

from __future__ import annotations

from typing import Callable, Dict, Tuple

from .base import BaselineUnavailable, SearchBackend

__all__ = ["BaselineUnavailable", "SearchBackend", "REGISTRY", "create", "status_table"]


def _numpy(metric, device):
    from .numpy_flat import NumpyFlat

    return NumpyFlat(metric, device)


def _warpindex(metric, device):
    from .warpindex_backend import WarpIndexFlat

    return WarpIndexFlat(metric, device)


def _warpindex_naive(metric, device):
    from .warpindex_backend import WarpIndexFlat

    return WarpIndexFlat(metric, device, distance_kernel="naive", topk="sort")


def _warpindex_tiled_sort(metric, device):
    from .warpindex_backend import WarpIndexFlat

    return WarpIndexFlat(metric, device, distance_kernel="tiled", topk="sort")


def _faiss(metric, device):
    from .faiss_flat import FaissFlat

    return FaissFlat(metric, device)


def _planned(name, phase):
    def make(metric, device):
        raise BaselineUnavailable(f"{name} adapter is planned for {phase}; not implemented in Phase 0")

    return make


# name -> (factory, required device kind, status, description)
REGISTRY: Dict[str, Tuple[Callable[[str, str], SearchBackend], str, str, str]] = {
    "numpy-flat": (_numpy, "cpu", "implemented", "NumPy float32 BLAS exact search"),
    "warpindex-flat-cpu": (_warpindex, "cpu", "implemented", "WarpIndex CPU reference flat index"),
    "warpindex-flat-cuda": (_warpindex, "cuda", "unvalidated", "WarpIndex CUDA flat index: tiled scoring + bitonic Top-K (Phase 1)"),
    "warpindex-flat-cuda-sort": (_warpindex_tiled_sort, "cuda", "implemented", "WarpIndex CUDA: tiled scoring + CUB sort (Phase 1 step 1)"),
    "warpindex-flat-cuda-naive-sort": (_warpindex_naive, "cuda", "implemented", "WarpIndex CUDA: naive scoring + CUB sort (Phase 0)"),
    "faiss-flat-cpu": (_faiss, "cpu", "unvalidated", "FAISS IndexFlat (CPU)"),
    "faiss-flat-gpu": (_faiss, "cuda", "unvalidated", "FAISS GpuIndexFlat"),
    "faiss-ivf-flat": (_planned("FAISS IVF-Flat", "Phase 2"), "any", "planned", "FAISS IVF-Flat"),
    "faiss-ivf-pq": (_planned("FAISS IVF-PQ", "Phase 2"), "any", "planned", "FAISS IVF-PQ"),
    "cuvs": (_planned("NVIDIA cuVS", "Phase 1/2"), "cuda", "planned", "NVIDIA cuVS brute-force / IVF / CAGRA"),
    "hnswlib": (_planned("hnswlib", "Phase 2"), "cpu", "planned", "HNSWlib graph index"),
}


def create(name: str, metric: str, device: str) -> SearchBackend:
    if name not in REGISTRY:
        raise KeyError(f"unknown backend {name!r}; known: {', '.join(REGISTRY)}")
    factory, kind, _, _ = REGISTRY[name]
    if kind == "cuda" and not device.startswith("cuda"):
        raise BaselineUnavailable(f"{name} requires a CUDA device (got {device!r})")
    if kind == "cpu" and device != "cpu":
        raise BaselineUnavailable(f"{name} runs on the CPU only (got {device!r})")
    return factory(metric, device)


def status_table():
    return [(n, k, s, d) for n, (_, k, s, d) in REGISTRY.items()]
