# SPDX-License-Identifier: MIT
"""WarpIndex: a GPU-native vector search engine (Phase 0 foundation).

Public API
----------
``FlatIndex``            exact index on ``device="cpu"`` or ``"cuda:<N>"``
``reference``            independent NumPy oracle (always available)
``native_available()``   whether the compiled extension is importable
``built_with_cuda()``    whether the extension was compiled with CUDA
``cuda_device_count()``  visible CUDA devices (0 without CUDA)
"""

from __future__ import annotations

from . import _native, reference
from ._flat import FlatIndex

__version__ = "0.1.0"

__all__ = [
    "FlatIndex",
    "reference",
    "native_available",
    "built_with_cuda",
    "cuda_device_count",
    "__version__",
]


def native_available() -> bool:
    return _native.available()


def built_with_cuda() -> bool:
    return _native.available() and bool(_native.require().built_with_cuda())


def cuda_device_count() -> int:
    return int(_native.require().cuda_device_count()) if _native.available() else 0
