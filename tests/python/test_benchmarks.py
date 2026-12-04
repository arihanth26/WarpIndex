# SPDX-License-Identifier: MIT
"""Tests for the benchmark infrastructure: generators, baselines, runner, schema, report.

These tests exercise plumbing on tiny inputs written to pytest's tmp_path.
They do not produce or assert any performance number.
"""

import json
import os

import numpy as np
import pytest

from benchmarks import baselines
from benchmarks.baselines import BaselineUnavailable
from benchmarks.reporting import generate_report
from benchmarks.runners import run_benchmark as rb
from benchmarks.runners import schema
from benchmarks.workloads import synthetic
from warpindex import reference as ref

yaml = pytest.importorskip("yaml")


# ------------------------------------------------------------------ generators
@pytest.mark.parametrize("fn", [synthetic.uniform, synthetic.gaussian, synthetic.clustered])
def test_generators_deterministic(fn):
    a, b, c = fn(100, 16, seed=3), fn(100, 16, seed=3), fn(100, 16, seed=4)
    assert a.dtype == np.float32 and a.flags.c_contiguous and a.shape == (100, 16)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_near_query_similarity_extremes():
    base = synthetic.uniform(50, 8, 1)
    q = synthetic.near_queries(base, 10, seed=2, similarity=1.0)
    assert all(any(np.array_equal(row, b) for b in base) for row in q)
    with pytest.raises(ValueError):
        synthetic.near_queries(base, 10, seed=2, similarity=1.5)


def test_zipf_is_skewed():
    p = synthetic.zipf_probabilities(1000, 1.1)
    assert abs(p.sum() - 1) < 1e-12 and p[0] > 50 * p[-1]


def test_time_varying_shape_and_determinism():
    a = synthetic.time_varying_queries(200, 8, seed=5, phases=4)
    np.testing.assert_array_equal(a, synthetic.time_varying_queries(200, 8, seed=5, phases=4))
    assert a.shape == (200, 8)


@pytest.mark.parametrize("qd", ["random", "near", "zipfian", "time_varying"])
def test_make_workload(qd):
    wl = synthetic.make_workload(200, 12, 20, seed=1, base_distribution="clustered", query_distribution=qd)
    assert wl.base.shape == (200, 12) and wl.queries.shape == (20, 12)
    assert wl.metadata["query_distribution"] == qd


# ------------------------------------------------------------------- baselines
@pytest.mark.parametrize("metric", ref.METRICS)
def test_ground_truth_matches_reference(metric):
    base = synthetic.gaussian(300, 20, 1)
    q = synthetic.gaussian(12, 20, 2)
    _, ids = rb.ground_truth(base, q, 10, metric)
    _, ids_ref = ref.exact_search(base, q, 10, metric)
    np.testing.assert_array_equal(ids, ids_ref)


@pytest.mark.parametrize("metric", ref.METRICS)
def test_numpy_flat_matches_reference(metric):
    base = synthetic.gaussian(500, 32, 1)
    q = synthetic.gaussian(9, 32, 2)
    b = baselines.create("numpy-flat", metric, "cpu")
    b.build(base)
    s, i = b.search(q, 10)
    s_ref, i_ref = ref.exact_search(base, q, 10, metric)
    # float32 BLAS expansion: compare scores loosely, IDs via recall.
    np.testing.assert_allclose(s, s_ref, rtol=1e-4, atol=1e-3)
    assert rb.recall_at_k(i, i_ref) >= 0.99


def test_numpy_flat_ties_and_padding():
    b = baselines.create("numpy-flat", "l2", "cpu")
    b.build(np.ones((3, 2), np.float32))
    s, i = b.search(np.ones((1, 2), np.float32), 5)
    assert i.tolist() == [[0, 1, 2, -1, -1]] and np.isposinf(s[0, 3:]).all()


def test_unavailable_baselines_are_reported_not_substituted():
    for name in ("faiss-ivf-flat", "faiss-ivf-pq", "hnswlib"):
        with pytest.raises(BaselineUnavailable):
            baselines.create(name, "l2", "cpu")
    with pytest.raises(BaselineUnavailable):
        baselines.create("numpy-flat", "l2", "cuda:0")
    statuses = {n: s for n, _, s, _ in baselines.status_table()}
    assert statuses["numpy-flat"] == "implemented" and statuses["cuvs"] == "planned"


def test_recall_at_k():
    truth = np.array([[1, 2, 3], [4, 5, 6]])
    assert rb.recall_at_k(truth, truth) == 1.0
    assert rb.recall_at_k(np.array([[1, 2, 9], [7, 8, 9]]), truth) == pytest.approx(1 / 3)


# --------------------------------------------------------------------- runner
class Args:
    def __init__(self, **kw):
        self.backends = None
        self.run_id = "test-run"
        self.allow_large = False
        self.verbose = False
        self.__dict__.update(kw)


@pytest.mark.parametrize("profile", ["smoke", "standard", "large"])
def test_profiles_expand_within_limits(profile):
    cfg = rb.load_profile(profile)
    exps = rb.plan(cfg, Args())
    assert 0 < len(exps) <= cfg["limits"]["max_experiments"]
    if profile == "large":
        assert all(e["skip_reason"] == "profile requires --allow-large" for e in exps)


def test_parameter_space_is_not_runnable():
    with pytest.raises(ValueError):
        rb.load_profile("parameter_space")


def test_dry_run_cli(capsys):
    assert rb.main(["--profile", "smoke", "--dry-run"]) == 0
    assert "experiments=" in capsys.readouterr().out


def tiny_profile(tmp_path):
    cfg = {
        "profile": "unit-test",
        "limits": {"max_host_memory_gb": 2, "max_experiments": 10, "recall_queries": 8},
        "defaults": {"seed": 1, "num_queries": 8, "warmup_iterations": 1, "repetitions": 1,
                     "base_distribution": "uniform", "query_distribution": "near", "similarity": 0.9},
        "backends": {"numpy-flat": "cpu", "warpindex-flat-cuda": "cuda:0", "hnswlib": "cpu"},
        "sweeps": [{"name": "t", "dataset_sizes": [300], "dimensions": [8], "metrics": ["l2", "cosine"],
                    "batch_sizes": [4], "top_k": [5]}],
    }
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return str(path)


def test_runner_end_to_end_and_report(tmp_path):
    cfg = rb.load_profile(tiny_profile(tmp_path))
    doc = rb.run(cfg, Args())
    recs = doc["records"]
    assert len(recs) == 2 * 3
    for r in recs:
        assert schema.validate_record(r) == [], (r["experiment_id"], schema.validate_record(r))
    by = {(r["backend"], r["metric"]): r for r in recs}
    assert by[("numpy-flat", "l2")]["status"] == "ok"
    assert by[("numpy-flat", "l2")]["recall_at_k"] >= 0.99
    assert by[("hnswlib", "l2")]["status"] == "unavailable"
    j, c = rb.write_outputs(doc, str(tmp_path / "raw"))
    assert os.path.exists(j) and os.path.exists(c)
    assert json.load(open(j))["schema_version"] == schema.SCHEMA_VERSION

    out = tmp_path / "report.html"
    generate_report.main(["--results", str(tmp_path / "raw"), "--out", str(out)])
    text = out.read_text()
    assert "Experimental results are unavailable" not in text
    assert "numpy-flat" in text


def test_report_without_results_says_unavailable(tmp_path):
    out = tmp_path / "r.html"
    generate_report.main(["--results", str(tmp_path / "empty"), "--out", str(out)])
    text = out.read_text()
    assert "Experimental results are unavailable" in text
    assert "<td>" not in text  # no numeric tables at all


def test_report_rejects_invalid_records(tmp_path):
    bad = {"schema_version": schema.SCHEMA_VERSION, "records": [{"experiment_id": "x", "status": "ok"}]}
    (tmp_path / "bad.json").write_text(json.dumps(bad))
    records, rejected = generate_report.load_records([str(tmp_path / "bad.json")])
    assert records == [] and rejected
