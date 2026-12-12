# SPDX-License-Identifier: MIT
"""WarpIndex: a GPU-native vector search engine (Phase 0 foundation).

Public API
----------
``FlatIndex``            exact index on ``device="cpu"`` or ``"cuda:<N>"``
``IVFFlatIndex``         approximate IVF-Flat index (CPU reference or CUDA)
``reference``            independent NumPy oracle (always available)
``native_available()``   whether the compiled extension is importable
``built_with_cuda()``    whether the extension was compiled with CUDA
``cuda_device_count()``  visible CUDA devices (0 without CUDA)
"""

from __future__ import annotations

import os as _os

# In-tree builds place the compiled module in <build>/python_ext (one per GPU
# build). WARPINDEX_EXT_DIR puts that directory first on this package's search
# path so `warpindex._warpindex` resolves to the matching build.
_ext_dir = _os.environ.get("WARPINDEX_EXT_DIR")
if _ext_dir and _os.path.isdir(_ext_dir):
    __path__.insert(0, _ext_dir)  # type: ignore[name-defined]

from . import _native, reference  # noqa: E402
from ._flat import FlatIndex  # noqa: E402
from ._ivf import IVFFlatIndex  # noqa: E402

__version__ = "0.1.0"

__all__ = [
    "FlatIndex",
    "IVFFlatIndex",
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
