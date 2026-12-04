# SPDX-License-Identifier: MIT
"""Cross-validate the C++ reference index against the NumPy reference.

Runs the ``warpindex_reference_cli`` executable (built with the C++ tests) and
compares its output to ``warpindex.reference.exact_search``. The binary is
found via the ``WARPINDEX_REFERENCE_CLI`` environment variable (set by CTest);
the test is skipped when it is absent.

Tolerance: both oracles accumulate in float64 and round once to float32, but
summation order differs (scalar loop vs NumPy pairwise summation), so float32
scores may differ by ~1 ulp. Scores are compared with rtol=1e-6, atol=1e-6.
IDs must match exactly except at near-ties, where the NumPy score of the C++
ID must be within the same tolerance of the NumPy score at that position.
"""

import os
import subprocess

import numpy as np
import pytest

from warpindex import reference as ref

CLI = os.environ.get("WARPINDEX_REFERENCE_CLI")
pytestmark = pytest.mark.skipif(
    not CLI or not os.path.exists(CLI), reason="WARPINDEX_REFERENCE_CLI not set (run via ctest)"
)


def run_cli(tmp_path, metric, k, base, queries, ids=None):
    b, q, out = tmp_path / "base.f32", tmp_path / "q.f32", tmp_path / "out"
    base.astype("<f4").tofile(b)
    queries.astype("<f4").tofile(q)
    args = [CLI, metric, str(k), str(base.shape[1]), str(b), str(q), str(out)]
    if ids is not None:
        idp = tmp_path / "ids.i64"
        np.asarray(ids, "<i8").tofile(idp)
        args.append(str(idp))
    proc = subprocess.run(args, capture_output=True, text=True)
    if proc.returncode != 0:
        return proc.returncode, None, None
    nq = queries.shape[0]
    s = np.fromfile(f"{out}.scores.f32", "<f4").reshape(nq, k)
    i = np.fromfile(f"{out}.ids.i64", "<i8").reshape(nq, k)
    return 0, s, i


def assert_equivalent(base, queries, ids, metric, s_cpp, i_cpp, s_np, i_np):
    np.testing.assert_allclose(s_cpp, s_np, rtol=1e-6, atol=1e-6)
    full = ref.pairwise_scores(queries, base, metric)
    pos = {int(v): j for j, v in enumerate(ids)}
    for q in range(i_np.shape[0]):
        for j in range(i_np.shape[1]):
            a, b = int(i_cpp[q, j]), int(i_np[q, j])
            if a != b:
                assert a != -1 and b != -1, (q, j, a, b)
                assert abs(full[q, pos[a]] - s_np[q, j]) <= 1e-6 + 1e-6 * abs(s_np[q, j])


@pytest.mark.parametrize("metric", ref.METRICS)
@pytest.mark.parametrize("n,d,nq,k", [(500, 64, 10, 10), (97, 129, 4, 100), (33, 1, 3, 5), (20, 1531, 2, 3)])
def test_crosscheck_random(tmp_path, metric, n, d, nq, k):
    rng = np.random.default_rng(n * 1000 + d)
    base = rng.uniform(-1, 1, (n, d)).astype(np.float32)
    queries = rng.uniform(-1, 1, (nq, d)).astype(np.float32)
    ids = rng.permutation(n * 3)[:n].astype(np.int64)
    rc, s_cpp, i_cpp = run_cli(tmp_path, metric, k, base, queries, ids)
    assert rc == 0
    s_np, i_np = ref.exact_search(base, queries, k, metric, ids=ids)
    assert_equivalent(base, queries, ids, metric, s_cpp, i_cpp, s_np, i_np)


@pytest.mark.parametrize("metric", ref.METRICS)
def test_crosscheck_duplicates_and_zero_vectors(tmp_path, metric):
    base = np.array([[0, 0, 0], [1, 2, 3], [1, 2, 3], [0, 0, 0], [-1, 0, 2]], np.float32)
    queries = np.array([[1, 2, 3], [0, 0, 0]], np.float32)
    ids = np.array([50, 40, 30, 20, 10])
    rc, s_cpp, i_cpp = run_cli(tmp_path, metric, 7, base, queries, ids)
    assert rc == 0
    s_np, i_np = ref.exact_search(base, queries, 7, metric, ids=ids)
    np.testing.assert_array_equal(i_cpp, i_np)  # exact ties must resolve identically
    np.testing.assert_allclose(s_cpp, s_np, rtol=1e-6, atol=1e-6)


def test_cli_rejects_duplicate_ids(tmp_path):
    base = np.ones((2, 2), np.float32)
    rc, _, _ = run_cli(tmp_path, "l2", 1, base, base, ids=[1, 1])
    assert rc == 3
