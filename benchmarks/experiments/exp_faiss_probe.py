# SPDX-License-Identifier: MIT
"""Diagnose FAISS availability (CPU and GPU) without risking the caller.

Each check runs in a child process, so a FAISS abort (e.g. a CUDA assertion
inside faiss-gpu) is recorded with its stderr instead of killing the job.
Records: faiss version, GPUs seen by FAISS, and pass/fail of a small exact
search on CPU and on each GPU index type used by the experiments.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

from benchmarks.experiments.common import Recorder, parser

CHECK = textwrap.dedent('''
    import sys, numpy as np, faiss
    kind = sys.argv[1]
    d = 64
    x = np.random.default_rng(0).random((20000, d), dtype=np.float32)
    q = x[:16].copy()
    if kind == "cpu-flat":
        idx = faiss.IndexFlatL2(d)
    else:
        res = faiss.StandardGpuResources()
        if kind == "gpu-flat":
            idx = faiss.GpuIndexFlatL2(res, d)
        elif kind == "gpu-ivf-flat":
            idx = faiss.index_cpu_to_gpu(res, 0, faiss.IndexIVFFlat(faiss.IndexFlatL2(d), d, 64))
        else:
            idx = faiss.index_cpu_to_gpu(res, 0, faiss.IndexIVFPQ(faiss.IndexFlatL2(d), d, 64, 16, 8))
    if not idx.is_trained:
        idx.train(x)
    idx.add(x)
    if hasattr(idx, "nprobe"):
        idx.nprobe = 64
    D, I = idx.search(q, 5)
    assert (I[:, 0] == np.arange(16)).all(), I[:, 0]
    print("ok", faiss.__version__, getattr(faiss, "get_num_gpus", lambda: 0)())
''')


def main(argv=None):
    p = parser(__doc__)
    a = p.parse_args(argv)
    rec = Recorder("exp_faiss_probe", a)
    kinds = ["cpu-flat"] if a.quick else ["cpu-flat", "gpu-flat", "gpu-ivf-flat", "gpu-ivf-pq"]
    for kind in kinds:
        def run(kind=kind):
            r = subprocess.run([sys.executable, "-c", CHECK, kind], capture_output=True, text=True, timeout=600)
            out = {"returncode": r.returncode, "stdout": r.stdout.strip()[-300:], "stderr": r.stderr.strip()[-1500:]}
            if r.returncode != 0:
                out["status"] = "failed"
                out["reason"] = (r.stderr.strip().splitlines() or ["no stderr"])[-1][:300]
            return out
        rec.run({"method": "faiss-probe", "params": kind}, run)
    rec.write(["method", "params", "returncode", "stdout"])


if __name__ == "__main__":
    main()
