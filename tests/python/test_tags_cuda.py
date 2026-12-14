# SPDX-License-Identifier: MIT
"""Phase 12 tag predicates through the Python API (GPU IVF-Flat).

Marked ``cuda``: skipped automatically without a CUDA build and a visible GPU.
"""

import numpy as np
import pytest

import warpindex
from benchmarks.workloads import filtered as F

pytestmark = [pytest.mark.native, pytest.mark.cuda]


@pytest.fixture(scope="module")
def setup():
    rs = np.random.RandomState(3)
    base = rs.rand(12000, 24).astype(np.float32)
    ip, ix, pop, dirs = F.make_synthetic_tags(base, n_tags=40, p_max=0.4, p_min=2e-4, mode="corr")
    qv, qt = F.make_synthetic_queries(base, base[:50], ip, ix, pop, dirs, "corr", per_tag=2, two_tag_frac=0.4)
    idx = warpindex.IVFFlatIndex(24, "l2", "cuda:0", nlist=32)
    idx.train(base)
    ids = np.arange(len(base), dtype=np.int64)
    idx.add(base, ids)
    idx.set_tags(ids, ip, ix)
    gt = F.filtered_ground_truth(base, qv, ip, ix, qt, 10, "l2")
    return base, ip, ix, qv, qt, idx, gt


def test_every_result_satisfies_the_predicate(setup):
    base, ip, ix, qv, qt, idx, gt = setup
    post = F.postings(ip, ix)
    for frac, aware, npb in [(0.0, True, 4), (0.0, False, 4), (1e-2, True, 8), (1.0, True, 1)]:
        _, ids = idx.search(qv, 10, nprobe=npb, tags=qt, tag_exact_fraction=frac, tag_aware=aware)
        for q in range(len(qv)):
            allowed = set(F.match_rows(post, qt[q]).tolist())
            got = [i for i in ids[q] if i >= 0]
            assert len(got) == len(set(got))
            assert set(got) <= allowed


def test_exact_path_matches_ground_truth_and_full_ivf(setup):
    base, ip, ix, qv, qt, idx, gt = setup
    _, ex = idx.search(qv, 10, tags=qt, tag_exact_fraction=1.0)
    _, full = idx.search(qv, 10, nprobe=32, tags=qt, tag_exact_fraction=0.0, tag_aware=False)
    np.testing.assert_array_equal(ex, full)  # same scoring code on the same rows
    assert F.recall_filtered(ex, gt).mean() >= 0.99


def test_aware_probing_beats_unaware_on_rare_correlated_tags(setup):
    base, ip, ix, qv, qt, idx, gt = setup
    sel = F.FilteredWorkload("t", base, qv, "l2", ip, ix, qt, gt).selectivity()
    rare = sel < 0.01
    _, aw = idx.search(qv, 10, nprobe=2, tags=qt, tag_exact_fraction=0.0, tag_aware=True)
    _, un = idx.search(qv, 10, nprobe=2, tags=qt, tag_exact_fraction=0.0, tag_aware=False)
    assert F.recall_filtered(aw[rare], gt[rare]).mean() >= F.recall_filtered(un[rare], gt[rare]).mean()


def test_bad_tag_arguments(setup):
    base, ip, ix, qv, qt, idx, gt = setup
    with pytest.raises(ValueError):
        idx.search(qv, 10, tags=np.zeros((len(qv), 5), dtype=np.int32))
    with pytest.raises(Exception):
        idx.search(qv, 100, tags=qt)  # tag filters need k <= 64
