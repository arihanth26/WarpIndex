# SPDX-License-Identifier: MIT
"""Shared pytest configuration.

* Makes ``python/`` (the ``warpindex`` package) and the repository root (the
  ``benchmarks`` package) importable without installation.
* Registers markers and provides skip helpers so that native/GPU tests are
  skipped — never silently faked — when the extension or a GPU is missing.
"""

from __future__ import annotations

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_paths = [ROOT] if os.environ.get("WARPINDEX_TEST_INSTALLED") == "1" else [os.path.join(ROOT, "python"), ROOT]
for p in _paths:
    if p not in sys.path:
        sys.path.insert(0, p)

import warpindex  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line("markers", "native: requires the compiled warpindex extension")
    config.addinivalue_line("markers", "cuda: requires a CUDA build and a visible GPU")


def pytest_collection_modifyitems(config, items):
    native = warpindex.native_available()
    gpus = warpindex.cuda_device_count() if native else 0
    skip_native = pytest.mark.skip(reason="warpindex native extension not built")
    skip_cuda = pytest.mark.skip(reason="CUDA execution unavailable (no CUDA build or no visible GPU)")
    for item in items:
        if "native" in item.keywords and not native:
            item.add_marker(skip_native)
        if "cuda" in item.keywords and gpus == 0:
            item.add_marker(skip_cuda)


@pytest.fixture
def rng():
    return __import__("numpy").random.default_rng(1234)
