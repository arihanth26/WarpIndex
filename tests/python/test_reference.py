# SPDX-License-Identifier: MIT
"""Tests for the independent NumPy reference (warpindex.reference).

Tolerances: the reference computes in float64 and rounds once to float32, so
hand-computed expectations are compared with rtol=1e-6 (a few float32 ulps).
"""

import numpy as np
import pytest

from warpindex import reference as ref


def test_metric_aliases():
    assert ref.canonical_metric("L2") == "l2"
    assert ref.canonical_metric("ip") == "inner_product"
    assert ref.canonical_metric("cos") == "cosine"
    with pytest.raises(ValueError):
        ref.canonical_metric("manhattan")


def test_pairwise_hand_values():
    q = np.array([[1, 2, 3]], np.float32)
    x = np.array([[4, 6, 8], [1, 2, 3]], np.float32)
    np.testing.assert_allclose(ref.pairwise_scores(q, x, "l2"), [[50, 0]], rtol=1e-6)
    np.testing.assert_allclose(ref.pairwise_scores(q, x, "ip"), [[40, 14]], rtol=1e-6)
    cos = 40 / (np.sqrt(14) * np.sqrt(116))
    np.testing.assert_allclose(ref.pairwise_scores(q, x, "cosine"), [[cos, 1.0]], rtol=1e-6)


def test_single_query_order_and_ties():
    base = np.array([[1, 1], [0, 0], [1, 1], [3, 3]], np.float32)
    ids = np.array([9, 4, 2, 7])
    s, i = ref.exact_search(base, np.array([[1, 1]], np.float32), k=4, metric="l2", ids=ids)
    assert i.tolist() == [[2, 9, 4, 7]]  # two exact matches, tie -> smaller ID
    np.testing.assert_allclose(s, [[0, 0, 2, 8]])


def test_descending_for_similarities():
    base = np.array([[1, 0], [10, 0], [0, 1], [-1, 0]], np.float32)
    _, i = ref.exact_search(base, [[1, 0]], k=4, metric="inner_product")
    assert i.tolist() == [[1, 0, 2, 3]]
    _, i = ref.exact_search(base, [[1, 0]], k=4, metric="cosine")
    assert i.tolist() == [[0, 1, 2, 3]]


def test_batch_equals_single(rng):
    base = rng.standard_normal((300, 21)).astype(np.float32)
    q = rng.standard_normal((7, 21)).astype(np.float32)
    for m in ref.METRICS:
        sb, ib = ref.exact_search(base, q, 10, m)
        for j in range(7):
            ss, is_ = ref.exact_search(base, q[j : j + 1], 10, m)
            np.testing.assert_array_equal(ib[j], is_[0])
            np.testing.assert_array_equal(sb[j], ss[0])


def test_matches_full_sort_oracle(rng):
    base = rng.uniform(-1, 1, (200, 33)).astype(np.float32)
    q = rng.uniform(-1, 1, (5, 33)).astype(np.float32)
    for m in ref.METRICS:
        s, i = ref.exact_search(base, q, 15, m)
        full = ref.pairwise_scores(q, base, m)
        for j in range(5):
            order = np.argsort(-full[j] if m != "l2" else full[j], kind="stable")[:15]
            np.testing.assert_array_equal(i[j], order)


def test_empty_index_and_k_larger_than_n():
    q = np.ones((2, 3), np.float32)
    s, i = ref.exact_search(np.zeros((0, 3), np.float32), q, 4, "l2")
    assert (i == -1).all() and np.isposinf(s).all()
    s, i = ref.exact_search(np.eye(3, dtype=np.float32), q, 5, "ip")
    assert (i[:, 3:] == -1).all() and np.isneginf(s[:, 3:]).all()
    assert sorted(i[0, :3].tolist()) == [0, 1, 2]


def test_zero_norm_cosine():
    base = np.array([[0, 0], [1, 0], [-1, 0]], np.float32)
    s, i = ref.exact_search(base, [[0, 0]], 3, "cosine")
    assert s.tolist() == [[0, 0, 0]] and i.tolist() == [[0, 1, 2]]
    s, i = ref.exact_search(base, [[2, 0]], 3, "cosine")
    assert i.tolist() == [[1, 0, 2]] and s[0, 1] == 0.0
    assert not np.isnan(s).any()


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_rejected(bad):
    base = np.ones((3, 2), np.float32)
    with pytest.raises(ValueError):
        ref.exact_search(base, [[1, bad]], 1)
    base[1, 1] = bad
    with pytest.raises(ValueError):
        ref.exact_search(base, [[1, 1]], 1)


def test_invalid_arguments():
    base = np.ones((3, 2), np.float32)
    with pytest.raises(ValueError):
        ref.exact_search(base, [[1, 1, 1]], 1)  # dimension mismatch
    with pytest.raises(ValueError):
        ref.exact_search(base, [[1, 1]], 0)
    with pytest.raises(ValueError):
        ref.exact_search(base, [[1, 1]], -2)
    with pytest.raises(ValueError):
        ref.exact_search(base, [[1, 1]], 1, ids=[1, 1, 2])  # duplicate IDs
    with pytest.raises(ValueError):
        ref.exact_search(base, [[1, 1]], 1, ids=[-1, 0, 2])
    with pytest.raises(ValueError):
        ref.exact_search(base, [1, 1], 1)  # 1-D queries


@pytest.mark.parametrize("d", [1, 3, 127, 129, 1000, 1537])
def test_large_and_odd_dimensions(rng, d):
    base = rng.uniform(-1, 1, (40, d)).astype(np.float32)
    q = rng.uniform(-1, 1, (2, d)).astype(np.float32)
    s, i = ref.exact_search(base, q, 3, "l2")
    exact = ((base[None, :, :].astype(np.float64) - q[:, None, :]) ** 2).sum(-1)
    np.testing.assert_array_equal(i, np.argsort(exact, axis=1, kind="stable")[:, :3])
    np.testing.assert_allclose(s, np.sort(exact, axis=1)[:, :3], rtol=1e-6)
