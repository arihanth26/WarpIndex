# SPDX-License-Identifier: MIT
"""Phase 4: GPU cache policies for IVF lists, evaluated on probe traces.

The question: if only part of an IVF index fits in GPU memory, which inverted
lists should stay resident? Each search touches the lists its queries probe
(``IVFFlatIndex.probe_lists``). A list that is not resident must be copied
host -> GPU (``size_bytes`` at the measured bandwidth, plus a per-transfer
latency). This module replays such traces against cache policies and
reports hit rates, bytes moved and modelled transfer time.

Policies (capacity in bytes; items have different sizes):
  ``lru``     least recently used
  ``lfu``     least frequently used (counts since admission, ties -> LRU)
  ``static``  the most frequently probed lists of a warm-up trace, pinned
  ``gdsf``    GreedyDual-Size-Frequency (cost-aware): priority
              ``clock + freq * cost / size``, ``cost`` = modelled transfer time
  ``belady``  offline optimum for unit sizes (evict the item reused furthest
              in the future); with variable sizes it is a strong reference,
              not a proven bound
Prefetching (``prefetch=p``): after each batch, also load the lists ranked
``nprobe + 1 .. nprobe + p`` for its queries (next-most-likely lists), if
they fit without evicting lists needed by the batch.

This is a trace-driven model (no GPU needed). The measured bandwidth comes
from ``warpindex.measure_h2d_bandwidth`` or the streaming experiments.
"""

from __future__ import annotations

import heapq
from collections import OrderedDict, defaultdict
from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

POLICIES = ("lru", "lfu", "static", "gdsf", "belady")


@dataclass
class CacheResult:
    policy: str
    capacity_bytes: int
    accesses: int = 0
    hits: int = 0
    bytes_moved: int = 0
    transfers: int = 0
    prefetched_bytes: int = 0
    modelled_ms: float = 0.0
    per_batch_ms: List[float] = field(default_factory=list)

    @property
    def hit_rate(self) -> float:
        return self.hits / self.accesses if self.accesses else 0.0

    def summary(self) -> dict:
        d = asdict(self)
        d.pop("per_batch_ms")
        d["hit_rate"] = self.hit_rate
        pb = np.asarray(self.per_batch_ms) if self.per_batch_ms else np.zeros(1)
        d["batch_ms_p50"] = float(np.percentile(pb, 50))
        d["batch_ms_p99"] = float(np.percentile(pb, 99))
        return d


class _Cache:
    def __init__(self, capacity: int, sizes: Sequence[int]):
        self.capacity = int(capacity)
        self.sizes = sizes
        self.used = 0
        self.resident: set = set()

    def fits(self, item) -> bool:
        return self.sizes[item] <= self.capacity

    def insert(self, item):
        self.resident.add(item)
        self.used += self.sizes[item]

    def remove(self, item):
        self.resident.discard(item)
        self.used -= self.sizes[item]


def simulate(policy: str, batches: Sequence[Sequence[int]], sizes: Sequence[int], capacity_bytes: int, *,
             bandwidth_gbps: float, latency_us: float = 10.0, warmup: Optional[Sequence[Sequence[int]]] = None,
             prefetch_batches: Optional[Sequence[Sequence[int]]] = None) -> CacheResult:
    """Replay ``batches`` (each: list ids probed by one search batch).

    ``warmup`` seeds ``static`` (and is not counted). ``prefetch_batches[i]``
    lists extra ids to prefetch after batch ``i`` (optional)."""
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}; one of {POLICIES}")
    res = CacheResult(policy, int(capacity_bytes))
    cache = _Cache(capacity_bytes, sizes)
    bw = bandwidth_gbps * 1e9 / 1e3  # bytes per ms

    def cost_ms(item) -> float:
        return sizes[item] / bw + latency_us / 1e3

    # Per-policy state
    lru: "OrderedDict[int, None]" = OrderedDict()
    freq: Dict[int, int] = defaultdict(int)
    clock = 0.0
    prio: Dict[int, float] = {}
    future: Dict[int, List[int]] = defaultdict(list)
    if policy == "belady":
        for t, b in enumerate(batches):
            for item in set(b):
                future[item].append(t)
        for item in future:
            future[item].reverse()  # pop() gives the next use
    if policy == "static":
        counts: Dict[int, int] = defaultdict(int)
        for b in warmup or batches:
            for item in b:
                counts[item] += 1
        for item, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            if cache.used + sizes[item] <= cache.capacity:
                cache.insert(item)

    def next_use(item, t):
        f = future.get(item)
        while f and f[-1] <= t:
            f.pop()
        return f[-1] if f else float("inf")

    def evict_one(protected, t):
        nonlocal clock
        cands = [i for i in cache.resident if i not in protected]
        if not cands:
            return False
        if policy == "lru":
            victim = next(i for i in lru if i in cache.resident and i not in protected)
            lru.pop(victim, None)
        elif policy == "lfu":
            order = {i: n for n, i in enumerate(lru)}
            victim = min(cands, key=lambda i: (freq[i], order.get(i, -1)))
            lru.pop(victim, None)
        elif policy == "gdsf":
            victim = min(cands, key=lambda i: (prio[i], i))
            clock = prio[victim]
            prio.pop(victim, None)
        elif policy == "belady":
            victim = max(cands, key=lambda i: (next_use(i, t), i))
        else:  # static never evicts
            return False
        cache.remove(victim)
        if policy == "lfu":
            freq.pop(victim, None)
        return True

    def admit(item, protected, t) -> bool:
        if not cache.fits(item):
            return False
        while cache.used + sizes[item] > cache.capacity:
            if not evict_one(protected, t):
                return False
        cache.insert(item)
        return True

    for t, batch in enumerate(batches):
        need = list(dict.fromkeys(int(i) for i in batch))  # unique, in probe order
        protected = set(need)
        batch_ms = 0.0
        for item in need:
            res.accesses += 1
            if item in cache.resident:
                res.hits += 1
            else:
                res.bytes_moved += sizes[item]
                res.transfers += 1
                batch_ms += cost_ms(item)
                if policy != "static":
                    admit(item, protected, t)
            freq[item] += 1
            if policy in ("lru", "lfu"):
                lru.pop(item, None)
                lru[item] = None
            if policy == "gdsf" and item in cache.resident:
                prio[item] = clock + freq[item] * cost_ms(item) / max(1, sizes[item])
        if prefetch_batches is not None and policy != "static":
            for item in dict.fromkeys(int(i) for i in prefetch_batches[t]):
                if item in cache.resident or cache.used + sizes[item] > cache.capacity:
                    continue  # prefetch only into free space
                cache.insert(item)
                res.prefetched_bytes += sizes[item]
                batch_ms += 0.0  # overlapped with compute by assumption (documented)
                if policy in ("lru", "lfu"):
                    lru[item] = None
                if policy == "gdsf":
                    prio[item] = clock + cost_ms(item) / max(1, sizes[item])
        res.per_batch_ms.append(batch_ms)
        res.modelled_ms += batch_ms
    return res


def batches_from_probes(probes: np.ndarray, batch_size: int, nprobe: Optional[int] = None) -> List[List[int]]:
    """Group a (nq, P) probe trace into per-batch list-id lists (first ``nprobe`` columns)."""
    p = probes if nprobe is None else probes[:, :nprobe]
    return [p[i:i + batch_size].reshape(-1).tolist() for i in range(0, p.shape[0], batch_size)]


def sweep(trace_batches, sizes, capacities: Iterable[int], *, bandwidth_gbps: float, latency_us: float = 10.0,
          policies: Sequence[str] = POLICIES, warmup=None, prefetch_batches=None) -> List[dict]:
    out = []
    for cap in capacities:
        for pol in policies:
            r = simulate(pol, trace_batches, sizes, cap, bandwidth_gbps=bandwidth_gbps, latency_us=latency_us,
                         warmup=warmup, prefetch_batches=prefetch_batches)
            out.append(r.summary())
    return out
