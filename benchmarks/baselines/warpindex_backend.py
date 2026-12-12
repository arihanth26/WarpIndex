# SPDX-License-Identifier: MIT
"""WarpIndex adapter for the benchmark runner."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from .base import BaselineUnavailable, SearchBackend


class WarpIndexFlat(SearchBackend):
    kind = "exact"

    def __init__(self, metric: str, device: str = "cpu", max_workspace_bytes: int = 512 << 20,
                 distance_kernel: str = "tiled", topk: str = "auto") -> None:
        super().__init__(metric, device)
        try:
            import warpindex
        except ImportError as exc:  # pragma: no cover
            raise BaselineUnavailable(f"warpindex package not importable ({exc})") from None
        if not warpindex.native_available():
            raise BaselineUnavailable("warpindex native extension not built")
        if device.startswith("cuda") and warpindex.cuda_device_count() == 0:
            raise BaselineUnavailable("no CUDA build or no visible GPU")
        self._wi = warpindex
        self.distance_kernel = distance_kernel
        self.topk = topk
        if device.startswith("cuda"):
            self.name = ("warpindex-flat-cuda" + ("" if distance_kernel == "tiled" else f"-{distance_kernel}")
                         + ("" if topk == "auto" else f"-{topk}"))
        else:
            self.name = "warpindex-flat-cpu"
        self.max_workspace_bytes = max_workspace_bytes
        self.index = None
        self._last: Optional[Dict[str, float]] = None

    def build(self, base: np.ndarray) -> None:
        self.index = self._wi.FlatIndex(
            dimension=base.shape[1], metric=self.metric, device=self.device,
            max_workspace_bytes=self.max_workspace_bytes, distance_kernel=self.distance_kernel,
            topk=self.topk,
        )
        self.index.add(base)

    def search(self, queries: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        return self.index.search(queries, k)

    def search_with_timings(self, queries: np.ndarray, k: int):
        """Separate pass with CUDA-event phase timings (adds synchronisation)."""
        out = self.index.search(queries, k, collect_timings=True)
        self._last = self.index.last_timings
        return out

    def kernel_timings(self):
        return self._last

    def memory_bytes(self):
        st = self.index.stats()
        return {"host": int(st["host_bytes"]), "device": int(st["device_bytes"])}
