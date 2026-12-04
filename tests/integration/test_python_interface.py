# SPDX-License-Identifier: MIT
"""End-to-end check of the documented Python usage (README / project spec)."""

import numpy as np
import pytest

import warpindex

@pytest.mark.native
def test_readme_example_cpu():
    rng = np.random.default_rng(0)
    vectors = rng.random((10000, 128), dtype=np.float32)
    queries = rng.random((32, 128), dtype=np.float32)

    index = warpindex.FlatIndex(dimension=128, metric="l2", device="cpu")
    index.add(vectors)
    distances, ids = index.search(queries, k=10)

    assert distances.shape == (32, 10) and ids.shape == (32, 10)
    assert np.all(np.diff(distances, axis=1) >= 0)  # ascending L2
    _, ids_ref = warpindex.reference.exact_search(vectors, queries, 10, "l2")
    np.testing.assert_array_equal(ids, ids_ref)


def test_package_imports_without_native():
    # The pure-Python reference must always be importable.
    assert callable(warpindex.reference.exact_search)
    assert isinstance(warpindex.native_available(), bool)


@pytest.mark.native
@pytest.mark.cuda
def test_readme_example_cuda():
    rng = np.random.default_rng(0)
    vectors = rng.random((10000, 128), dtype=np.float32)
    queries = rng.random((32, 128), dtype=np.float32)
    index = warpindex.FlatIndex(dimension=128, metric="l2", device="cuda:0")
    index.add(vectors)
    distances, ids = index.search(queries, k=10)
    assert distances.shape == (32, 10)
    assert np.all(np.diff(distances, axis=1) >= 0)
