# SPDX-License-Identifier: MIT
"""Benchmark backend registry.

``create(name, metric, device, **params)`` returns a ready backend or raises
``BaselineUnavailable`` with the reason. Status values:
  implemented  - code exists and is exercised by tests in this repository
  unvalidated  - code exists but has not been executed here (missing dependency)
  planned      - not implemented yet; always unavailable
"""

from __future__ import annotations

from typing import Callable, Dict, Tuple

from .base import BaselineUnavailable, SearchBackend

__all__ = ["BaselineUnavailable", "SearchBackend", "REGISTRY", "create", "status_table"]


def _numpy(metric, device, **kw):
    from .numpy_flat import NumpyFlat

    return NumpyFlat(metric, device, **kw)


def _warpindex(distance_kernel="tiled", topk="auto"):
    def make(metric, device, **kw):
        from .warpindex_backend import WarpIndexFlat

        kw.setdefault("distance_kernel", distance_kernel)
        kw.setdefault("topk", topk)
        return WarpIndexFlat(metric, device, **kw)

    return make


def _warpindex_ivf(metric, device, **kw):
    from .warpindex_backend import WarpIndexIVFFlat

    return WarpIndexIVFFlat(metric, device, **kw)


def _faiss(metric, device, **kw):
    from .faiss_flat import FaissFlat

    return FaissFlat(metric, device, **kw)


def _faiss_ivf(metric, device, **kw):
    from .faiss_flat import FaissIVFFlat

    return FaissIVFFlat(metric, device, **kw)


def _planned(name, phase):
    def make(metric, device, **kw):
        raise BaselineUnavailable(f"{name} adapter is planned for {phase}; not implemented yet")

    return make


# name -> (factory, required device kind, status, description)
REGISTRY: Dict[str, Tuple[Callable[..., SearchBackend], str, str, str]] = {
    "numpy-flat": (_numpy, "cpu", "implemented", "NumPy float32 BLAS exact search"),
    "warpindex-flat-cpu": (_warpindex(), "cpu", "implemented", "WarpIndex CPU reference flat index"),
    "warpindex-flat-cuda": (_warpindex(), "cuda", "implemented",
                            "WarpIndex CUDA flat: tiled scoring + auto Top-K (fused k<=64, bitonic k<=512, else sort)"),
    "warpindex-flat-cuda-fused": (_warpindex(topk="fused"), "cuda", "unvalidated",
                                  "WarpIndex CUDA: fused scoring + per-block Top-K (Phase 1 step 3)"),
    "warpindex-flat-cuda-bitonic": (_warpindex(topk="bitonic"), "cuda", "implemented",
                                    "WarpIndex CUDA: tiled scoring + bitonic chunk Top-K (Phase 1 step 2)"),
    "warpindex-flat-cuda-sort": (_warpindex(topk="sort"), "cuda", "implemented",
                                 "WarpIndex CUDA: tiled scoring + CUB sort (Phase 1 step 1)"),
    "warpindex-flat-cuda-naive-sort": (_warpindex("naive", "sort"), "cuda", "implemented",
                                       "WarpIndex CUDA: naive scoring + CUB sort (Phase 0)"),
    "warpindex-ivf-flat-cpu": (_warpindex_ivf, "cpu", "implemented", "WarpIndex IVF-Flat CPU reference (Phase 2)"),
    "warpindex-ivf-flat-cuda": (_warpindex_ivf, "cuda", "unvalidated", "WarpIndex IVF-Flat on the GPU (Phase 2)"),
    "faiss-flat-cpu": (_faiss, "cpu", "unvalidated", "FAISS IndexFlat (CPU)"),
    "faiss-flat-gpu": (_faiss, "cuda", "unvalidated", "FAISS GpuIndexFlat"),
    "faiss-ivf-flat-cpu": (_faiss_ivf, "cpu", "unvalidated", "FAISS IndexIVFFlat (CPU)"),
    "faiss-ivf-flat-gpu": (_faiss_ivf, "cuda", "unvalidated", "FAISS GpuIndexIVFFlat"),
    "faiss-ivf-pq": (_planned("FAISS IVF-PQ", "Phase 3"), "any", "planned", "FAISS IVF-PQ"),
    "cuvs": (_planned("NVIDIA cuVS", "a later phase"), "cuda", "planned", "NVIDIA cuVS brute-force / IVF / CAGRA"),
    "hnswlib": (_planned("hnswlib", "a later phase"), "cpu", "planned", "HNSWlib graph index"),
}


def create(name: str, metric: str, device: str, **params) -> SearchBackend:
    if name not in REGISTRY:
        raise KeyError(f"unknown backend {name!r}; known: {', '.join(REGISTRY)}")
    factory, kind, _, _ = REGISTRY[name]
    if kind == "cuda" and not device.startswith("cuda"):
        raise BaselineUnavailable(f"{name} requires a CUDA device (got {device!r})")
    if kind == "cpu" and device != "cpu":
        raise BaselineUnavailable(f"{name} runs on the CPU only (got {device!r})")
    return factory(metric, device, **params)


def status_table():
    return [(n, k, s, d) for n, (_, k, s, d) in REGISTRY.items()]
