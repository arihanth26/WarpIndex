# Memory management

## Phase 0: what exists

| Memory | Owner | Lifetime | Size |
|---|---|---|---|
| Host vectors (CPU index) | `HostVectorStore` (`std::vector<float>`) | index | `4·n·d` |
| Host IDs and ID set (both indexes) | `IdRegistry` | index | `8·n` plus hash-set overhead |
| Device vectors | `DeviceBuffer<float>` | index; grows 1.5× | `4·cap·d` |
| Device norms (cosine) | `DeviceBuffer<float>` | index | `4·cap` |
| Rank → row map, IDs by rank | `DeviceBuffer<int32/int64>` | rebuilt on each `add` | `12·n` |
| Search workspace | `DeviceBuffer`s local to `search()` | one call | `≤ max_workspace_bytes` |
| Results | `SearchResult` vectors (host); handed to NumPy through a capsule (no copy) | caller | `12·nq·k` |

Rules:

- **RAII everywhere.** No raw `cudaMalloc` or `cudaFree` outside `DeviceBuffer`. Buffers are
  move-only, so every device allocation has exactly one owner.
- **Device affinity.** Every CUDA call on an index's resources runs under a `DeviceGuard`
  for that index's device. A buffer frees itself on its own device.
- **Failure atomicity.** `add` stages new data in fresh buffers or unused capacity and only
  then commits. A failed `add` leaves the index as it was.
- **Explicit limits.** Temporary GPU memory per search is bounded by `max_workspace_bytes`.
  The index refuses rather than oversubscribing.
- **Pageable transfers.** Phase 0 copies from pageable host memory, so "async" copies are
  partly synchronous. This is intentional and is measured separately (`h2d_ms`, `d2h_ms`).

Known costs: rebuilding the rank map on each `add` is O(n log n) on the host plus an
O(n) upload. Workspaces are allocated and freed on each search call.

## Phase 3: hierarchical design (planned, not implemented)

```text
            ┌─────────────── placement policy (Phase 3 static → Phase 4 adaptive) ─────────┐
 query ───► │ GPU HBM: hot partitions, workspaces (stream-ordered pool)                    │
            │ Host DRAM: warm partitions in pinned staging buffers (double-buffered)       │
            │ NVMe: cold partitions, memory-mapped or read with io_uring / GPUDirect Storage│
            └──────────────────────────────────────────────────────────────────────────────┘
```

Planned interfaces in `src/memory/` (names are provisional):

- `DevicePool`: stream-ordered sub-allocator with per-device budgets and high-water-mark
  statistics. It wraps `cudaMallocAsync` pools or a custom arena.
- `PinnedStagingRing`: N pinned buffers that overlap H2D copies of partition *i+1* with
  compute on partition *i*.
- `TierStore`: maps partition ID to its location (GPU, host or NVMe) and size; supports
  `ensure_resident(partitions, stream)` and reports transfer bytes.
- `PlacementPolicy`: static (by size or by expected frequency) in Phase 3; LRU, LFU and
  cost-aware policies in Phase 4.

Questions to answer then: the granularity of placement (IVF list vs fixed-size page); whether
pinned memory scales to host-sized indexes; what GPUDirect Storage needs on PACE (driver
and filesystem support must be verified); and how cache state interacts with
multi-GPU sharding (Phase 7).
