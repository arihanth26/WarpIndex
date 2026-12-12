# SPDX-License-Identifier: MIT
"""Out-of-core exact search (Phase 3) and index loading."""

from __future__ import annotations

from . import _native
from ._flat import _check_int, _IndexBase, FlatIndex
from ._ivf import IVFFlatIndex, IVFPQIndex


class StreamingFlatIndex(_IndexBase):
    """Exact index whose vectors stay in host RAM (pinned) or in a file.

    Searches stream ``chunk_rows`` vectors at a time to the GPU with copy /
    compute overlap. Results equal ``FlatIndex``. CUDA only.

    ``storage_path``: ``None`` = pinned RAM; a path = file tier (e.g. on NVMe).
    ``drop_page_cache=True`` evicts chunks from the OS cache after each read.
    """

    def __init__(self, dimension: int, metric: str = "l2", device: str = "cuda:0", *,
                 chunk_rows: int = 1 << 20, storage_path=None, drop_page_cache: bool = False,
                 max_workspace_bytes: int = 1 << 30, topk: str = "auto") -> None:
        native = _native.require()
        dimension = _check_int("dimension", dimension, 1)
        self._index = native.NativeStreamingIndex(dimension, str(metric), str(device),
                                                  _check_int("chunk_rows", chunk_rows, 1),
                                                  "" if storage_path is None else str(storage_path),
                                                  bool(drop_page_cache), int(max_workspace_bytes), str(topk))
        self.last_timings = None

    def last_stats(self) -> dict:
        """Chunks, bytes uploaded and time of the last search."""
        return self._index.last_stats()


_KINDS = {"flat": FlatIndex, "ivf_flat": IVFFlatIndex, "ivf_pq": IVFPQIndex, "streaming": StreamingFlatIndex}


def load(path, device: str = "cpu", *, max_workspace_bytes: int = 1 << 30):
    """Load an index written by ``index.save(path)`` onto ``device``
    (``"cpu"``, ``"cuda:0"``, or ``"cuda:0,cuda:1"`` for a sharded flat index)."""
    native = _native.require().load_index(str(path), str(device), int(max_workspace_bytes))
    return _KINDS[native.kind]._wrap(native)


def measure_h2d_bandwidth(bytes: int = 256 << 20, device: int = 0, pinned: bool = True, reps: int = 5) -> float:
    """Measured host-to-device copy bandwidth in GB/s (CUDA only)."""
    return float(_native.require().measure_h2d_bandwidth_gbps(int(bytes), int(device), bool(pinned), int(reps)))
