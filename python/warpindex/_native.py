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
