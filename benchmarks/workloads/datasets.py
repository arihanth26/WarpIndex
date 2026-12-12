# SPDX-License-Identifier: MIT
"""Real-data loaders (Phase 9).

Datasets come from ann-benchmarks (https://github.com/erikbern/ann-benchmarks)
as HDF5 files with ``train`` (base), ``test`` (queries), ``neighbors`` and a
``distance`` attribute. Download with ``scripts/datasets/download.sh``; files
are looked up in ``$WARPINDEX_DATA`` (default ``~/scratch/warpindex-data``).

  name                   n          d    metric
  sift-128-euclidean     1,000,000  128  l2
  glove-100-angular      1,183,514  100  cosine
  gist-960-euclidean     1,000,000  960  l2

``.fvecs`` / ``.ivecs`` (TEXMEX format) readers are included for other copies.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

KNOWN = {
    "sift-128-euclidean": "l2",
    "glove-100-angular": "cosine",
    "gist-960-euclidean": "l2",
    "deep-image-96-angular": "cosine",
}


def data_dir() -> str:
    return os.environ.get("WARPINDEX_DATA", os.path.expanduser("~/scratch/warpindex-data"))


@dataclass
class Dataset:
    name: str
    base: np.ndarray
    queries: np.ndarray
    neighbors: Optional[np.ndarray]
    metric: str

    @property
    def metadata(self):
        return {"name": self.name, "n": int(self.base.shape[0]), "d": int(self.base.shape[1]),
                "nq": int(self.queries.shape[0]), "metric": self.metric, "source": "ann-benchmarks"}


def available(name: str) -> bool:
    return os.path.exists(os.path.join(data_dir(), f"{name}.hdf5"))


def load(name: str, max_base: Optional[int] = None, max_queries: Optional[int] = None) -> Dataset:
    path = os.path.join(data_dir(), f"{name}.hdf5")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found; run scripts/datasets/download.sh {name}")
    try:
        import h5py  # type: ignore
    except ImportError:
        raise RuntimeError("h5py is required for ann-benchmarks datasets: pip install h5py") from None
    with h5py.File(path, "r") as f:
        base = np.ascontiguousarray(f["train"][: max_base or None], dtype=np.float32)
        q = np.ascontiguousarray(f["test"][: max_queries or None], dtype=np.float32)
        nb = np.asarray(f["neighbors"][: q.shape[0]]) if "neighbors" in f and max_base is None else None
        dist = f.attrs.get("distance", "")
    dist = dist.decode() if isinstance(dist, bytes) else str(dist)
    metric = {"euclidean": "l2", "angular": "cosine", "dot": "inner_product"}.get(dist, KNOWN.get(name, "l2"))
    return Dataset(name, base, q, nb, metric)


def read_fvecs(path: str, count: Optional[int] = None) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.int32, count=-1 if count is None else count * 1000000)
    d = int(raw[0])
    rows = raw.reshape(-1, d + 1)
    if count is not None:
        rows = rows[:count]
    return np.ascontiguousarray(rows[:, 1:].view(np.float32))


def read_ivecs(path: str) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.int32)
    d = int(raw[0])
    return np.ascontiguousarray(raw.reshape(-1, d + 1)[:, 1:])
