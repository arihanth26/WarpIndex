# SPDX-License-Identifier: MIT
"""Phase 4 cache-policy simulator (pure Python, always runs)."""

import pytest

from warpindex import caching


def test_basic_hits_and_bytes():
    sizes = [100] * 4
    batches = [[0, 1], [0, 1], [2, 3], [0, 1]]
    r = caching.simulate("lru", batches, sizes, 200, bandwidth_gbps=1.0)
    assert r.accesses == 8 and r.hits == 2 and r.bytes_moved == 600
    big = caching.simulate("lru", batches, sizes, 400, bandwidth_gbps=1.0)
    assert big.hits == 4 and big.bytes_moved == 400


def test_belady_is_best_on_unit_sizes():
    import random

    rnd = random.Random(1)
    sizes = [1] * 30
    batches = [[min(29, int(rnd.paretovariate(1.2)) - 1) for _ in range(3)] for _ in range(400)]
    res = {p: caching.simulate(p, batches, sizes, 8, bandwidth_gbps=1.0, warmup=batches[:100]).hit_rate
           for p in caching.POLICIES}
    assert res["belady"] >= max(res[p] for p in ("lru", "lfu", "gdsf")) - 1e-9
    assert all(0.0 <= v <= 1.0 for v in res.values())


def test_static_and_prefetch_and_validation():
    sizes = [10, 10, 10, 1000]
    batches = [[0], [1], [0], [1], [3]]
    s = caching.simulate("static", batches, sizes, 20, bandwidth_gbps=1.0, warmup=[[0, 1]])
    assert s.hits == 4 and s.transfers == 1
    pf = caching.simulate("lru", [[0], [1], [2]], [10, 10, 10], 30, bandwidth_gbps=1.0,
                          prefetch_batches=[[1, 2], [], []])
    assert pf.hits == 2 and pf.prefetched_bytes == 20
    with pytest.raises(ValueError):
        caching.simulate("fifo", batches, sizes, 10, bandwidth_gbps=1.0)
    rows = caching.sweep(batches, sizes, [20, 2000], bandwidth_gbps=10.0)
    assert len(rows) == 2 * len(caching.POLICIES) and {"hit_rate", "batch_ms_p99"} <= set(rows[0])


def test_batches_from_probes():
    import numpy as np

    p = np.arange(12).reshape(4, 3)
    assert caching.batches_from_probes(p, 2, nprobe=2) == [[0, 1, 3, 4], [6, 7, 9, 10]]
