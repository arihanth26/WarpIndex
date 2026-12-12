# CUDA kernel design

> **Status:** the kernels below are **correctness-validated** against the CPU and NumPy
> references on NVIDIA V100 (sm_70) and H100 (sm_90) on PACE ICE (2026-12-12), using CUDA
> 12.6.1. Their **performance has not yet been characterised**: the memory-behaviour notes
> below are expectations to confirm with Nsight Compute. Validation is the first
> PACE ICE task (see [PHASE0_HANDOFF.md](../PHASE0_HANDOFF.md)).

## Phase 0 kernels (`src/cuda/`)

### Score kernels: `l2_scores_kernel`, `inner_product_scores_kernel`, `cosine_scores_kernel`

| Aspect | Design |
|---|---|
| Thread mapping | `grid = (ceil(n / B), tile_q)`, `block = (B)`. Thread `(r, q)` scores query `q` against the database vector at rank `r` (ascending-ID order) |
| Bounds | `if (r >= n \|\| q >= nq) return;` for the partial last block; `nq ≤ 65535` (grid.y limit), enforced by the host |
| Launch parameters | `IndexConfig::cuda_block_size` (positive multiple of 32, ≤ 1024; default 256) |
| Dimensions | Any `d ≥ 1`; sequential loop, no tiling or vector-width assumptions |
| Indexing | `int64` offsets throughout (`n × d` may exceed 2³¹) |
| Precision | FP32 inputs, FP32 FMA accumulation, FP32 output; `-0.0` normalised to `+0.0` |
| Cosine | Query and database norms precomputed (`row_norms_kernel`); `denom == 0 → 0.0` |
| Errors | `cudaGetLastError()` after every launch → `CudaError` with call site |

**Expected memory behaviour** (to confirm with Nsight Compute):

- *Database reads are uncoalesced.* Lanes `r … r+31` read rows that are `d` floats apart, at
  the same column. Every lane touches a different 32-byte sector, about 32 transactions per
  warp-iteration where a coalesced layout would need about 4. The `rank_to_row`
  indirection adds a scattered 4-byte read per thread.
- *Query reads are broadcast:* every lane reads the same address, which the L1 / read-only
  path serves cheaply.
- *No reuse across queries:* each database row is re-read from DRAM once per query in the
  tile. Arithmetic intensity is about 2 FLOP per 4–8 bytes, so the kernel should be firmly
  memory-bound, at a small fraction of peak DRAM bandwidth because of poor sector use.
- *Writes are coalesced* (`out[q * n + r]`, consecutive `r`).

### Top-K: CUB `DeviceSegmentedRadixSort` + `gather_topk_kernel`

- One segment per query, `n` (score, rank) pairs per segment. `SortPairs` is used for L2 and
  `SortPairsDescending` for the similarities.
- **Determinism:** CUB radix sorts are stable, and scores are laid out in ascending-ID
  order, so equal scores come out with the smaller ID first. This matches the CPU oracle.
- `gather_topk_kernel` (one thread per output slot) copies the first `k` entries, maps rank
  to ID, and pads slots `≥ n`.
- **Cost:** a full sort to get `k` elements. That is O(n) work per query with a large
  constant, plus about 16 bytes/score of scratch (scores, sorted scores, ranks in and out)
  and CUB temp storage. CUB's `int` item count limits each tile to `tile × n < 2³¹`.
- **This is not an optimised selection algorithm** and will not be presented as one.

### Workspace bound

Bytes per query row ≈ `16n + 4d + 12k + 8`, plus CUB temp storage. The tile is the largest
`T ≤ min(nq, 65535, INT_MAX / n)` with `T × per_row + temp ≤ max_workspace_bytes` (default
512 MiB). It is found by halving, with the exact CUB temp size queried each time. At
`n = 10⁷` one query needs about 160 MB, so the default budget allows a tile of about 3
queries. That is the main scalability limit of Phase 0.

### Device memory management

`DeviceBuffer<T>` (move-only RAII, bound to a device), `CudaStream` (non-blocking),
`CudaEvent` and `DeviceGuard` (scoped `cudaSetDevice`). Each `add` grows storage
geometrically (1.5×) into fresh buffers and commits only after every device operation has
succeeded. Search workspaces are allocated per call; Phase 3 replaces that with pooling.

## Replacement roadmap (Phase 1)

Each step is measured against the Phase 0 baseline and the CPU oracle, one change at a time.

| # | Change | Expected effect | How we'll check |
|---|---|---|---|
| 1 | **Coalesced, shared-memory tiled scoring:** a block loads a `T_x × d_tile` database tile and a `T_q × d_tile` query tile into shared memory and computes a `T_q × T_x` score tile (GEMM-like) | Database rows reused across queries; coalesced loads | DRAM bytes per score, sectors per request |
| 2 | **Vectorised loads** (`float4` when `d % 4 == 0` and aligned, scalar tail otherwise) | Fewer load instructions, better sector use | `ld.global.v4`, memory throughput |
| 3 | **Warp-level reductions** (`__shfl_down_sync`) for large `d` with one warp per pair | Parallelism when `n` is small and `d` is large | Kernel time vs `d` |
| 4 | **Warp-level Top-K:** each warp keeps a sorted register queue of size `k ≤ 32·m` and merges candidates with shuffles (bitonic merge) | Removes the full sort; O(n) selection with a small constant | Top-K time vs `k`, `n` |
| 5 | **Block-level merge:** per-warp lists merged in shared memory; bank-conflict-free layout (padding / swizzle) | Supports larger `k`; fewer global writes | Bank-conflict metrics |
| 6 | **Fused distance + Top-K:** scores never leave registers or shared memory; one pass produces per-block candidates, then a small merge | Workspace O(nq·k·blocks) instead of O(nq·n); large `n` becomes feasible | Workspace bytes, end-to-end QPS at n = 10⁷ |
| 7 | **Mixed precision** (FP16/BF16 storage with FP32 accumulation; optional tensor-core GEMM for scoring) | Bandwidth and capacity gains | Recall@k vs FP32 oracle, error bounds |
| 8 | **Launch and synchronisation hygiene:** pinned staging, CUDA Graphs for small batches | Lower small-batch latency | Nsight Systems API overhead |

Comparisons against FAISS `GpuIndexFlat` and cuVS brute-force must use the same `k`, batch
size, precision, data and GPU. See [BASELINE_MATRIX.md](../experiments/BASELINE_MATRIX.md).
