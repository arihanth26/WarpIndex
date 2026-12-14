# SPDX-License-Identifier: MIT
"""Locate the compiled extension without making it a hard import-time dependency.

``import warpindex`` always succeeds so that the pure-Python parts (the NumPy
reference, utilities) are usable on machines where the extension has not been
built. Constructing a native index without the extension raises an
``ImportError`` that explains how to build it. Nothing is silently substituted.
"""

from __future__ import annotations

from types import ModuleType
from typing import Optional

_module: Optional[ModuleType] = None
_error: Optional[BaseException] = None


def _preload_pip_cublas() -> None:  # pragma: no cover - depends on the environment
    """Load pip's cuBLAS pair (nvidia-cublas-cu12, e.g. pulled in by faiss-gpu)
    globally before the extension, if it is installed.

    The CUDA build links libcublas.so.12. If the toolkit's copy loads first and
    a pip package later loads its newer libcublas.so.12, the process ends up
    with mismatched libcublas/libcublasLt ("undefined symbol ...,
    libcublasLt.so.12"). Loading one consistent pair first avoids that; cuBLAS
    12.x is backward compatible with code built against an older 12.x.
    Set WARPINDEX_NO_CUBLAS_PRELOAD=1 to skip.
    """
    import ctypes
    import os

    if os.environ.get("WARPINDEX_NO_CUBLAS_PRELOAD"):
        return
    try:
        import nvidia.cublas  # type: ignore
    except ImportError:
        return
    for root in getattr(nvidia.cublas, "__path__", []):
        lib = os.path.join(root, "lib")
        lt, blas = os.path.join(lib, "libcublasLt.so.12"), os.path.join(lib, "libcublas.so.12")
        if os.path.exists(lt) and os.path.exists(blas):
            try:
                ctypes.CDLL(lt, mode=ctypes.RTLD_GLOBAL)
                ctypes.CDLL(blas, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass
            return


_preload_pip_cublas()

try:  # pragma: no cover - depends on the build
    from . import _warpindex as _module  # type: ignore[attr-defined, no-redef]
except ImportError as exc:  # pragma: no cover - depends on the build
    _error = exc


def available() -> bool:
    """True if the compiled extension ``warpindex._warpindex`` was imported."""
    return _module is not None


def require() -> ModuleType:
    """Return the extension module or raise an actionable ``ImportError``."""
    if _module is None:
        raise ImportError(
            "The WarpIndex native extension is not built. Install with `pip install .` "
            "(CPU) or `pip install . -C cmake.define.WARPINDEX_ENABLE_CUDA=ON` (CUDA), or "
            "configure CMake with -DWARPINDEX_BUILD_PYTHON=ON and add `python/` to PYTHONPATH. "
            f"Original error: {_error}"
        )
    return _module
