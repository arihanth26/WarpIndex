# SPDX-License-Identifier: MIT
"""Every experiment script runs end to end in --quick mode (tiny, CPU) and
writes its JSON + summary. No performance numbers are asserted."""

import json
import os

import pytest

import warpindex

pytestmark = [pytest.mark.native]

EXPERIMENTS = ["exp_ivf", "exp_adaptive", "exp_filter", "exp_streaming", "exp_cache", "exp_scaling"]


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_quick(name, tmp_path):
    if not warpindex.native_available():
        pytest.skip("native extension not built")
    import importlib

    mod = importlib.import_module(f"benchmarks.experiments.{name}")
    mod.main(["--quick", "--device", "cpu", "--out", str(tmp_path)])
    with open(tmp_path / f"{name}.json") as f:
        doc = json.load(f)
    assert doc["records"], "no records"
    bad = [r for r in doc["records"] if r["status"] == "failed"]
    assert not bad, bad[0].get("reason")
    assert os.path.exists(tmp_path / f"{name}.summary.txt")
    if name in ("exp_ivf", "exp_adaptive", "exp_filter"):
        ok = [r for r in doc["records"] if r["status"] == "ok"]
        assert ok and all(0.0 <= r["recall"] <= 1.0 for r in ok)
