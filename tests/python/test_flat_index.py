# SPDX-License-Identifier: MIT
"""Python interface tests for warpindex.FlatIndex (CPU device).

Marked ``native``: skipped automatically when the extension is not built.
Native CPU vs NumPy reference tolerance: rtol=atol=1e-6 (both accumulate in
float64; see tests/integration/test_cpp_numpy_crosscheck.py).
"""

import numpy as np
import pytest

import warpindex
from warpindex import reference as ref

pytestmark = pytest.mark.native


def make_index(d=8, metric="l2"):
    return warpindex.FlatIndex(dimension=d, metric=metric, device="cpu")


def test_properties_and_repr():
    idx = make_index(16, "cosine")
    assert idx.dimension == 16 and idx.metric == "cosine" and idx.device == "cpu"
    assert len(idx) == 0 and "FlatIndex" in repr(idx)


@pytest.mark.parametrize("metric", ref.METRICS)
def test_matches_numpy_reference(rng, metric):
    base = rng.standard_normal((1000, 24)).astype(np.float32)
    q = rng.standard_normal((16, 24)).astype(np.float32)
    idx = make_index(24, metric)
    idx.add(base)
    s, i = idx.search(q, k=10)
    s_ref, i_ref = ref.exact_search(base, q, 10, metric)
    assert s.shape == (16, 10) and s.dtype == np.float32 and i.dtype == np.int64
    np.testing.assert_allclose(s, s_ref, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(i, i_ref)


def test_explicit_ids_and_auto_ids():
    idx = make_index(2)
    idx.add(np.array([[0, 0], [1, 1]], np.float32), ids=[100, 50])
    idx.add(np.array([[2, 2]], np.float32))
    _, i = idx.search(np.array([[2, 2]], np.float32), k=3)
    assert i.tolist() == [[101, 50, 100]]


def test_single_1d_query_and_dtype_conversion():
    idx = make_index(3)
    idx.add(np.eye(3, dtype=np.float64))  # converted to float32
    s, i = idx.search(np.array([1.0, 0.0, 0.0]), k=1)
    assert s.shape == (1, 1) and i[0, 0] == 0


def test_k_larger_than_n_and_empty():
    idx = make_index(2, "inner_product")
    s, i = idx.search(np.ones((1, 2), np.float32), k=3)
    assert (i == -1).all() and np.isneginf(s).all()
    idx.add(np.ones((2, 2), np.float32))
    s, i = idx.search(np.ones((1, 2), np.float32), k=3)
    assert i.tolist() == [[0, 1, -1]]


def test_errors():
    idx = make_index(4)
    with pytest.raises(ValueError):
        idx.add(np.ones((2, 3), np.float32))
    with pytest.raises(ValueError):
        idx.add(np.array([[1, np.nan, 0, 0]], np.float32))
    with pytest.raises(ValueError):
        idx.add(np.ones((2, 4), np.float32), ids=[1, 1])
    with pytest.raises(ValueError):
        idx.search(np.ones((1, 4), np.float32), k=0)
    with pytest.raises(TypeError):
        idx.search(np.ones((1, 4), np.float32), k=2.5)
    with pytest.raises(ValueError):
        warpindex.FlatIndex(dimension=0)
    with pytest.raises(ValueError):
        warpindex.FlatIndex(dimension=4, metric="hamming")
    with pytest.raises(ValueError):
        warpindex.FlatIndex(dimension=4, distance_kernel="fused")
    with pytest.raises(ValueError):
        warpindex.FlatIndex(dimension=4, topk="radix")
    assert len(idx) == 0


def test_cuda_device_in_cpu_only_build():
    if warpindex.built_with_cuda():
        pytest.skip("CUDA build")
    with pytest.raises(RuntimeError, match="without CUDA"):
        warpindex.FlatIndex(dimension=4, device="cuda:0")


def test_reset_and_stats():
    idx = make_index(4)
    idx.add(np.ones((5, 4), np.float32))
    st = idx.stats()
    assert st["ntotal"] == 5 and st["device"] == "cpu" and st["device_bytes"] == 0
    idx.reset()
    assert len(idx) == 0
