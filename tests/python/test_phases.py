# SPDX-License-Identifier: MIT
"""Python API for Phases 2-8: labels/filters, deletes, save/load, IVF-PQ,
adaptive probing, replication, streaming, probe traces.

CPU cases always run with the native extension; CUDA cases are marked."""

import numpy as np
import pytest

import warpindex
from warpindex import reference as ref

pytestmark = [pytest.mark.native]

DEVICES = ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)]


def _cuda_ok():
    return warpindex.native_available() and warpindex.built_with_cuda() and warpindex.cuda_device_count() > 0


def _skip(device):
    if device != "cpu" and not _cuda_ok():
        pytest.skip("no CUDA device")


def _data(n=3000, d=16, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(-1, 1, (n, d)).astype(np.float32), rng.uniform(-1, 1, (7, d)).astype(np.float32)


def _clustered(n, d, seed):
    rng = np.random.default_rng(seed)
    centres = np.random.default_rng(99).uniform(-10, 10, (60, d))
    return (centres[rng.integers(0, 60, n)] + 0.05 * rng.standard_normal((n, d))).astype(np.float32)


@pytest.mark.parametrize("device", DEVICES)
def test_labels_filter_and_delete(device):
    _skip(device)
    x, q = _data()
    ids = np.arange(len(x)) * 2
    labels = np.arange(len(x)) % 4
    index = warpindex.FlatIndex(16, "l2", device)
    index.add(x, ids=ids, labels=labels)
    assert index.remove(ids[:100]) == 100 and len(index) == len(x) - 100
    keep = (labels == 1) & (np.arange(len(x)) >= 100)
    s_ref, i_ref = ref.exact_search(x[keep], q, 10, "l2", ids=ids[keep])
    s, i = index.search(q, 10, labels=[1])
    np.testing.assert_array_equal(i, i_ref)
    np.testing.assert_allclose(s, s_ref, rtol=1e-5, atol=1e-5)
    assert warpindex.labels_to_mask([0, 3]) == 0b1001
    with pytest.raises(ValueError):
        index.search(q, 1, labels=[64])
    s0, i0 = index.search(q, 3, label_mask=0)
    assert (i0 == -1).all()


@pytest.mark.parametrize("device", DEVICES)
def test_save_load_all_kinds(device, tmp_path):
    _skip(device)
    x, q = _data(4000, 16, 1)
    indexes = [warpindex.FlatIndex(16, "cosine", device)]
    ivf = warpindex.IVFFlatIndex(16, "l2", device, nlist=20, nprobe=4, kmeans_iters=3)
    ivf.train(x)
    pq = warpindex.IVFPQIndex(16, "l2", device, nlist=20, nprobe=4, m=4, kmeans_iters=3, pq_iters=3, keep_raw=True)
    pq.train(x)
    indexes += [ivf, pq]
    for n, index in enumerate(indexes):
        index.add(x, ids=np.arange(len(x)) + 5, labels=np.arange(len(x)) % 3)
        index.remove([5, 6, 7])
        path = tmp_path / f"i{n}.widx"
        index.save(path)
        loaded = warpindex.load(path, device)
        assert type(loaded) is type(index) and len(loaded) == len(index)
        a = index.search(q, 8, labels=[2])
        b = loaded.search(q, 8, labels=[2])
        np.testing.assert_array_equal(a[1], b[1])
        np.testing.assert_allclose(a[0], b[0], rtol=1e-5, atol=1e-5)
    v, i, lab = indexes[0].export()
    assert v.shape == (3997, 16) and i[0] == 8 and lab[0] == 0


@pytest.mark.parametrize("device", DEVICES)
def test_ivf_pq_recall_rerank_and_adaptive(device):
    _skip(device)
    x = _clustered(20000, 32, 2)
    q = _clustered(50, 32, 3)
    _, truth = ref.exact_search(x, q, 10, "l2")
    pq = warpindex.IVFPQIndex(32, "l2", device, nlist=64, m=8, kmeans_iters=6, pq_iters=6, keep_raw=True)
    pq.train(x)
    pq.add(x)
    assert pq.code_bytes == 20000 * 8 and pq.codebooks().shape == (8 * 256, 4)

    def recall(ids):
        return np.mean([len(set(a) & set(b)) / 10 for a, b in zip(ids, truth)])

    r = recall(pq.search(q, 10, nprobe=16)[1])
    rr = recall(pq.search(q, 10, nprobe=16, rerank=8)[1])
    assert r >= 0.3 and rr >= 0.9 and rr >= r  # PQ alone is lossy on tight clusters; reranking must recover
    ivf = warpindex.IVFFlatIndex(32, "l2", device, nlist=64, kmeans_iters=6)
    ivf.train(x)
    ivf.add(x)
    full = recall(ivf.search(q, 10, nprobe=16)[1])
    adaptive = recall(ivf.search(q, 10, nprobe=16, adaptive_ratio=5.0)[1])
    assert full >= 0.95 and adaptive >= 0.5
    traces = ivf.probe_lists(q, 4)
    assert traces.shape == (50, 4) and (traces >= 0).all() and (traces < 64).all()


def test_replicate_mode_matches_single_cpu():
    x, q = _data(2000, 8, 4)
    a = warpindex.FlatIndex(8, "ip", "cpu")
    b = warpindex.FlatIndex(8, "ip", "cpu,cpu,cpu", mode="replicate")
    for idx in (a, b):
        idx.add(x)
    qq = np.random.default_rng(5).uniform(-1, 1, (25, 8)).astype(np.float32)
    np.testing.assert_array_equal(a.search(qq, 5)[1], b.search(qq, 5)[1])
    with pytest.raises(ValueError):
        warpindex.FlatIndex(8, "l2", "cpu,cpu", mode="mirror")


def test_streaming_needs_cuda():
    if _cuda_ok():
        pytest.skip("CUDA available: covered by the CUDA test")
    with pytest.raises(warpindex._native.require().NotSupportedError):
        warpindex.StreamingFlatIndex(8, device="cuda:0")


@pytest.mark.cuda
def test_streaming_equals_flat(tmp_path):
    if not _cuda_ok():
        pytest.skip("no CUDA device")
    x, q = _data(50000, 32, 6)
    flat = warpindex.FlatIndex(32, "l2", "cuda:0")
    flat.add(x)
    for path in (None, tmp_path / "vectors.bin"):
        s = warpindex.StreamingFlatIndex(32, "l2", "cuda:0", chunk_rows=7000, storage_path=path)
        s.add(x)
        np.testing.assert_array_equal(s.search(q, 20)[1], flat.search(q, 20)[1])
        st = s.last_stats()
        assert st["chunks"] == 8 and st["bytes_h2d"] >= x.nbytes
    assert warpindex.measure_h2d_bandwidth(64 << 20) > 1.0
