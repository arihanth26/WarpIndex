# SPDX-License-Identifier: MIT
"""Paper figure/table generation from (synthetic, test-only) result files."""

import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_tables_from_records(tmp_path):
    res = tmp_path / "results" / "job-1"
    res.mkdir(parents=True)
    recs = [{"status": "ok", "dataset": "toy", "method": "m1", "recall": 0.96, "qps": 100.0, "k": 10},
            {"status": "ok", "dataset": "toy", "method": "m1", "recall": 0.91, "qps": 300.0, "k": 10},
            {"status": "failed", "dataset": "toy", "method": "m2", "reason": "x"}]
    (res / "exp_ivf.json").write_text(json.dumps({"experiment": "exp_ivf", "records": recs}))
    out = tmp_path / "gen"
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "paper", "make_figures.py"), str(tmp_path / "results"),
                    "--out", str(out)], check=True)
    tab = (out / "tab_ivf.tex").read_text()
    assert "m1 & 300 & 100" in tab and "m2" not in tab
    assert "exp_ivf.json" in (out / "sources.txt").read_text()
