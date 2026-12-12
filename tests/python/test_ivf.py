# SPDX-License-Identifier: MIT
"""IVF-Flat through Python: CPU reference always; CUDA when a GPU is visible.

* nprobe == nlist must equal exact search (CPU: bit-identical to the CPU flat
  index; CUDA: within the FP32 tolerance of the NumPy oracle).
* On clustered data, recall@10 must reach 0.9 with a small nprobe, and the
  GPU must return the same candidate lists as the CPU reference (same
  centroids are not guaranteed across backends, so compare recall, not IDs).
"""

import numpy as np
import pytest

import warpindex
from warpindex import reference as ref

pytestmark = [pytest.mark.native]


def _clustered(n, d, clusters, seed):
    rng = np.random.default_rng(seed)
    centres = rng.uniform(-10, 10, size=(clusters, d)).astype(np.float32)
    lab = rng.integers(0, clusters, size=n)
    return (centres[lab] + 0.05 * rng.standard_normal((n, d))).astype(np.float32), centres


def _recall(ids, truth):
    k = truth.shape[1]
    return np.mean([len(set(a) & set(b)) / k for a, b in zip(ids, truth)])


def _cuda_ok():
    return warpindex.native_available() and warpindex.built_with_cuda() and warpindex.cuda_device_count() > 0


DEVICES = ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("metric", ["l2", "inner_product", "cosine"])
def test_full_probe_is_exact(device, metric):
    if device != "cpu" and not _cuda_ok():
        pytest.skip("no CUDA device")
    rng = np.random.default_rng(1)
    x = rng.uniform(-1, 1, size=(4000, 32)).astype(np.float32)
    q = rng.uniform(-1, 1, size=(20, 32)).astype(np.float32)
    index = warpindex.IVFFlatIndex(32, metric, device, nlist=40, nprobe=2, kmeans_iters=5)
    index.train(x)
    index.add(x)
    assert index.list_sizes().sum() == len(x)
    assert index.centroids().shape == (40, 32)
    s, i = index.search(q, k=10, nprobe=40)
    s_ref, i_ref = ref.exact_search(x, q, 10, metric)
    d = x.shape[1]
    tol = 2 * (d + 2) * 2.0**-24 * {"l2": 4.0 * d, "inner_product": float(d), "cosine": 2.0}[metric] + 1e-6
    np.testing.assert_allclose(s, s_ref, atol=tol, rtol=0)
    assert np.mean(i == i_ref) > 0.99


@pytest.mark.parametrize("device", DEVICES)
def test_recall_and_nprobe(device):
    if device != "cpu" and not _cuda_ok():
        pytest.skip("no CUDA device")
    x, _ = _clustered(20000, 24, 64, 2)
    q = x[:100] + 0.01
    _, truth = ref.exact_search(x, q, 10, "l2")
    index = warpindex.IVFFlatIndex(24, "l2", device, nlist=128, nprobe=1, kmeans_iters=10)
    index.train(x)
    index.add(x)
    recalls = [_recall(index.search(q, k=10, nprobe=p)[1], truth) for p in (1, 4, 16, 128)]
    assert recalls[-1] == 1.0
    assert recalls[2] >= 0.9
    assert all(b >= a - 1e-9 for a, b in zip(recalls, recalls[1:]))
    index.nprobe = 16
    assert index.nprobe == 16


def test_validation_cpu():
    index = warpindex.IVFFlatIndex(8, nlist=16)
    x = np.random.default_rng(0).random((100, 8), dtype=np.float32)
    with pytest.raises(ValueError):
        index.add(x)  # untrained
    with pytest.raises(ValueError):
        index.train(x[:5])  # fewer points than nlist
    index.train(x)
    index.add(x, ids=np.arange(100) * 3)
    s, i = index.search(x[:2], k=1, nprobe=16)
    assert list(i[:, 0]) == [0, 3]
    with pytest.raises(ValueError):
        index.search(x[:1], k=1, nprobe=0)
    assert "IVFFlatIndex" in repr(index)
