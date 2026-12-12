# SPDX-License-Identifier: MIT
"""Common interface for benchmark backends (WarpIndex and external baselines).

Every backend implements the same exact-search contract so results are
comparable: float32 inputs, (nq, k) float32 scores and int64 IDs, best first,
L2 = squared Euclidean, ``inner_product``, ``cosine`` (similarity).

Availability rule: an adapter whose dependency is missing raises
``BaselineUnavailable`` from its constructor. Runners record the backend as
"unavailable" with the reason; they never substitute another implementation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple

import numpy as np


class BaselineUnavailable(RuntimeError):
    """The backend cannot run here (missing dependency, no GPU, not implemented)."""


class SearchBackend(ABC):
    #: Stable identifier written into result records, e.g. "numpy-flat".
    name: str = "abstract"
    #: "exact" or "approximate".
    kind: str = "exact"

    def __init__(self, metric: str, device: str = "cpu") -> None:
        self.metric = metric
        self.device = device

    @abstractmethod
    def build(self, base: np.ndarray) -> None:
        """Index ``base`` (n, d) float32."""

    @abstractmethod
    def search(self, queries: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """Return (scores, ids) of shape (nq, k)."""

    def set_search_params(self, **params) -> None:
        """Apply search-time parameters (e.g. ``nprobe``) before a measurement.

        Exact backends accept none; approximate backends override this."""
        if params:
            raise ValueError(f"{self.name} has no search parameters (got {sorted(params)})")

    def index_params(self) -> Dict[str, object]:
        """Build-time parameters recorded in each result's ``index`` field."""
        return {}

    def kernel_timings(self) -> Optional[Dict[str, float]]:
        """CUDA-event phase timings of the last search, if the backend has them."""
        return None

    def memory_bytes(self) -> Dict[str, int]:
        """Persistent index memory: {"host": bytes, "device": bytes}."""
        return {"host": 0, "device": 0}

    def info(self) -> Dict[str, object]:
        return {"name": self.name, "kind": self.kind, "metric": self.metric, "device": self.device}
