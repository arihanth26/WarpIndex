# SPDX-License-Identifier: MIT
"""Phase 3: out-of-core exact search.

For each index size n: QPS of the resident GPU FlatIndex (when it fits) and of
StreamingFlatIndex with vectors in pinned RAM (several chunk sizes) and in a
file (page cache dropped after each read). Also the measured pinned/pageable
H2D bandwidth, and per run the effective streamed bandwidth
bytes_h2d / wall. Data is uniform random (exactness is covered by the tests).
"""

from __future__ import annotations

import os
import tempfile

import numpy as np

from benchmarks.experiments.common import Recorder, Skip, cuda_available, parser, timed_search


def add_in_batches(index, n, d, seed, batch=1 << 20):
    rng = np.random.default_rng(seed)
    for lo in range(0, n, batch):
        index.add(rng.uniform(-1, 1, (min(batch, n - lo), d)).astype(np.float32))


def main(argv=None):
    p = parser(__doc__)
    p.add_argument("--sizes", default="2000000,8000000,32000000")
    p.add_argument("--chunks", default="262144,1048576,4194304")
    p.add_argument("--file-dir", default=None, help="directory for the file tier (default: $TMPDIR)")
    a = p.parse_args(argv)
    import warpindex

    rec = Recorder("exp_streaming", a)
    if not cuda_available():
        rec.run({"method": "streaming"}, lambda: (_ for _ in ()).throw(Skip("needs a CUDA build and GPU")))
        rec.write(["method"])
        return
    if not a.device.startswith("cuda"):
        a.device = "cuda:0"  # streaming is CUDA-only; a CPU request (e.g. --quick in tests) uses GPU 0
    d, k = a.d, a.k
    sizes = [int(s) for s in a.sizes.split(",")]
    chunks = [int(c) for c in a.chunks.split(",")]
    if a.quick:
        sizes, chunks, a.nq, a.reps = [50000], [8192], 64, 1
    q = np.random.default_rng(1).uniform(-1, 1, (a.nq, d)).astype(np.float32)
    dev = int(a.device.split(":")[1])
    for pinned in (True, False):
        rec.run({"method": "bandwidth", "pinned": pinned},
                lambda pinned=pinned: {"gbps": warpindex.measure_h2d_bandwidth(256 << 20, dev, pinned)})
    for n in sizes:
        base = dict(n=n, d=d, k=k, batch=a.batch, device=a.device, data_gb=n * d * 4 / 1e9)

        def resident():
            idx = warpindex.FlatIndex(d, "l2", a.device, max_workspace_bytes=4 << 30)
            add_in_batches(idx, n, d, n)
            return timed_search(lambda x: idx.search(x, k), q, a.batch, a.reps)
        rec.run(dict(base, method="resident-flat", params="gpu"), resident)
        for c in chunks:
            for tier in ("ram", "file"):
                if tier == "file" and c != chunks[len(chunks) // 2]:
                    continue

                def stream(c=c, tier=tier):
                    path = None
                    if tier == "file":
                        fd, path = tempfile.mkstemp(suffix=".vec", dir=a.file_dir)
                        os.close(fd)
                    try:
                        idx = warpindex.StreamingFlatIndex(d, "l2", a.device, chunk_rows=c, storage_path=path,
                                                           drop_page_cache=tier == "file",
                                                           max_workspace_bytes=4 << 30)
                        add_in_batches(idx, n, d, n)
                        out = timed_search(lambda x: idx.search(x, k), q, a.batch, a.reps)
                        idx.search(q[: a.batch], k)
                        st = idx.last_stats()
                        out.update(stream_gbps=st["bytes_h2d"] / (st["wall_ms"] * 1e6), read_ms=st["read_ms"],
                                   wall_ms=st["wall_ms"], chunks=st["chunks"])
                        return out
                    finally:
                        if path and os.path.exists(path):
                            os.remove(path)
                rec.run(dict(base, method=f"streaming-{tier}", chunk_rows=c, params=f"chunk={c}"), stream)
    rec.write(["method", "n", "params", "qps", "latency_p50_ms", "stream_gbps", "gbps"])


if __name__ == "__main__":
    main()
