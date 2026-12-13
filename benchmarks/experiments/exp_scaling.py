# SPDX-License-Identifier: MIT
"""Phase 7: multi-GPU sharding (capacity) and replication (throughput).

For G = 1, 2, 4, ... visible GPUs: QPS of FlatIndex on "cuda:0,...,cuda:G-1"
in mode "shard" and "replicate", same data and queries. Large batches keep
every GPU busy.
"""

from __future__ import annotations

import numpy as np

from benchmarks.experiments.common import Recorder, Skip, cuda_available, parser, timed_search


def main(argv=None):
    p = parser(__doc__)
    a = p.parse_args(argv)
    import warpindex

    rec = Recorder("exp_scaling", a)
    if a.quick or not cuda_available():
        g_max, devs = 2, lambda g: ",".join(["cpu"] * g)
        a.n, a.d, a.nq, a.batch, a.reps = 20000, 16, 256, 128, 1
    else:
        g_max, devs = warpindex.cuda_device_count(), lambda g: ",".join(f"cuda:{i}" for i in range(g))
        if a.batch < 1024:
            a.batch = 1024
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, (a.n, a.d)).astype(np.float32)
    q = rng.uniform(-1, 1, (max(a.nq, 4 * a.batch), a.d)).astype(np.float32)
    g = 1
    while g <= g_max:
        for mode in ("shard", "replicate"):
            def run(g=g, mode=mode):
                idx = warpindex.FlatIndex(a.d, "l2", devs(g), mode=mode, max_workspace_bytes=2 << 30)
                idx.add(x)
                out = timed_search(lambda b: idx.search(b, a.k), q, a.batch, a.reps)
                # Host merge cost of the shard results (sharded mode), one batch.
                idx.search(q[: a.batch], a.k, collect_timings=True)
                t = idx.last_timings or {}
                out["merge_ms"] = t.get("merge_ms", -1.0) if mode == "shard" else 0.0
                out["batch_ms"] = out["latency_p50_ms"]
                return out
            rec.run(dict(n=a.n, d=a.d, k=a.k, batch=a.batch, gpus=g, mode=mode, method=mode, params=f"G={g}"), run)
        g *= 2
    rec.write(["mode", "gpus", "qps", "latency_p50_ms", "merge_ms"])


if __name__ == "__main__":
    main()
