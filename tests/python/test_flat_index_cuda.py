# SPDX-License-Identifier: MIT
"""GPU correctness through the Python interface.

Marked ``cuda``: skipped automatically without a CUDA build and a visible GPU.

Tolerance (FP32 sequential accumulation on the GPU vs float64 reference):
    |gpu - ref| <= 2 (d + 2) 2^-24 * S + 1e-6
with S = sum of absolute terms (see docs/experiments/METRIC_DEFINITIONS.md).
For the uniform[-1, 1) data used here S <= d (IP), <= 4d (L2), <= 2 (cosine),
which gives the conservative per-metric bounds in ``_tol``. IDs may differ
only at near-ties within that tolerance.
"""

import numpy as np
import pytest

import warpindex
from warpindex import reference as ref

pytestmark = [pytest.mark.native, pytest.mark.cuda]


def _tol(metric, d):
    u = 2.0**-24
    s = {"l2": 4.0 * d, "inner_product": float(d), "cosine": 2.0}[metric]
    return 2 * (d + 2) * u * s + 1e-6


def _assert_close(base, q, metric, s, i, s_ref, i_ref):
    tol = _tol(metric, base.shape[1])
    np.testing.assert_allclose(s, s_ref, atol=tol, rtol=0)
    full = ref.pairwise_scores(q, base, metric)
    for r in range(i.shape[0]):
        for j in range(i.shape[1]):
            if i[r, j] != i_ref[r, j]:
                assert i[r, j] >= 0
                assert abs(full[r, i[r, j]] - s_ref[r, j]) <= tol


@pytest.mark.parametrize("topk", ["auto", "sort", "bitonic", "fused"])
@pytest.mark.parametrize("kernel", ["tiled", "naive"])
@pytest.mark.parametrize("metric", ref.METRICS)
@pytest.mark.parametrize("n,d,nq,k", [(10000, 128, 32, 10), (777, 129, 5, 100), (50, 3, 3, 64)])
def test_gpu_matches_reference(metric, n, d, nq, k, kernel, topk):
    rng = np.random.default_rng(n + d)
    base = rng.uniform(-1, 1, (n, d)).astype(np.float32)
    q = rng.uniform(-1, 1, (nq, d)).astype(np.float32)
    idx = warpindex.FlatIndex(dimension=d, metric=metric, device="cuda:0", distance_kernel=kernel, topk=topk)
    idx.add(base)
    s, i = idx.search(q, k=k)
    s_ref, i_ref = ref.exact_search(base, q, k, metric)
    _assert_close(base, q, metric, s, i, s_ref, i_ref)


def test_gpu_tiling_small_workspace():
    rng = np.random.default_rng(0)
    base = rng.uniform(-1, 1, (3000, 32)).astype(np.float32)
    q = rng.uniform(-1, 1, (64, 32)).astype(np.float32)
    idx = warpindex.FlatIndex(dimension=32, metric="l2", device="cuda:0", max_workspace_bytes=1 << 19,
                                topk="bitonic")  # fused needs too little workspace to tile
    idx.add(base)
    s, i = idx.search(q, k=10, collect_timings=True)
    assert idx.last_timings["num_tiles"] > 1
    s_ref, i_ref = ref.exact_search(base, q, 10, "l2")
    _assert_close(base, q, "l2", s, i, s_ref, i_ref)


def test_tiled_equals_naive_bitwise():
    rng = np.random.default_rng(3)
    base = rng.uniform(-1, 1, (513, 70)).astype(np.float32)
    q = rng.uniform(-1, 1, (40, 70)).astype(np.float32)
    for metric in ref.METRICS:
        out = []
        for kernel in ("naive", "tiled"):
            idx = warpindex.FlatIndex(dimension=70, metric=metric, device="cuda:0", distance_kernel=kernel)
            idx.add(base)
            out.append(idx.search(q, k=513))
        np.testing.assert_array_equal(out[0][0], out[1][0])
        np.testing.assert_array_equal(out[0][1], out[1][1])


@pytest.mark.parametrize("k", [1, 10, 333, 512, 600])
def test_bitonic_equals_sort(k):
    rng = np.random.default_rng(k)
    base = rng.uniform(-1, 1, (50000, 16)).astype(np.float32)
    q = rng.uniform(-1, 1, (9, 16)).astype(np.float32)
    for metric in ref.METRICS:
        out = []
        for topk in ("sort", "bitonic", "fused", "auto"):
            idx = warpindex.FlatIndex(dimension=16, metric=metric, device="cuda:0", topk=topk)
            idx.add(base)
            out.append(idx.search(q, k=k))
        for other in out[1:]:
            np.testing.assert_array_equal(out[0][0], other[0])
            np.testing.assert_array_equal(out[0][1], other[1])


def test_gpu_matches_native_cpu():
    rng = np.random.default_rng(7)
    base = rng.standard_normal((2000, 64)).astype(np.float32)
    q = rng.standard_normal((8, 64)).astype(np.float32)
    cpu = warpindex.FlatIndex(dimension=64, metric="inner_product", device="cpu")
    gpu = warpindex.FlatIndex(dimension=64, metric="inner_product", device="cuda:0")
    cpu.add(base)
    gpu.add(base)
    s_c, i_c = cpu.search(q, 20)
    s_g, i_g = gpu.search(q, 20)
    # standard_normal: S = sum|q_i x_i| ~ 0.8 d; use the d-based bound with margin.
    _assert_close(base, q, "inner_product", s_g, i_g, s_c, i_c)
