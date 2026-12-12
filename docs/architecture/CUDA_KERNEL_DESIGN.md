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

## Phase 1 step 1: tiled, coalesced scoring kernel (`tiled_scores_kernel`)

> **Status:** correctness-validated on H100 and V100 (bit-identical to the naive kernel); profiled on H100: 13.7× faster than the naive kernel, 23.5× less DRAM traffic, 4.00 sectors/request ([profile](../experiments/PHASE1_STEP1_PROFILE_H100.md)).
> Selected with `IndexConfig::distance_kernel = DistanceKernel::kTiled` (the new default) or
> `distance_kernel="tiled"` in Python. `"naive"` keeps the Phase 0 kernel for comparison.

| Aspect | Design |
|---|---|
| Block tile | 32 queries × 64 vectors; dimensions stepped 32 at a time through shared memory |
| Threads | `blockDim = (32, 8)` = 256. Each thread owns a 4 × 2 register tile (queries `ty + 8i`, vectors `tx + 32j`) |
| Loads | Lane `tx` loads dimension `d0 + tx`, so one warp reads 32 consecutive floats of one row: a coalesced 128-byte request. Row indices (`rank_to_row`) are gathered once per block into shared memory |
| Reuse | Each vector tile in shared memory serves all 32 queries in the block. For a 16-query search tile, the database is read from DRAM about once instead of once per query |
| Bank conflicts | Tiles padded by one column (`[32][33]`, `[32][65]`): the transposing stores and the compute reads are conflict-free |
| Numerics | Same FMA sequence over dimensions `0 … d−1` as the naive kernel (no padded terms are added), so scores are **bit-identical**. This is enforced by `tiled_kernel_bit_identical_to_naive` and `test_tiled_equals_naive_bitwise` |
| Shared memory | about 13 KB per block |

Measured against the [Phase 0 profile](../experiments/PHASE0_PROFILE_H100.md) (H100,
n = 10⁶, d = 128, 16-query tile): sectors per load request 16.45 → 4.00; DRAM bytes per tile
12.11 GB → 0.516 GB; kernel time 8.06 ms → 0.587 ms; SM throughput 6.1% → 79.9%. The Top-K
sort is unchanged in this step and is now 92% of GPU time, so total GPU time per tile
improved about 2.0×.

## Phase 1 step 2: multi-pass bitonic chunk select (`chunk_topk_kernel`)

> **Status:** correctness-validated on H100 and V100 (results identical to the CUB sort); profiled on H100: Top-K ≈6× faster, GPU time per 32-query batch 15.3 → 2.92 ms, ≈10.4× vs Phase 0 ([profile](../experiments/PHASE1_STEP2_PROFILE_H100.md)).
> `IndexConfig::topk_algorithm = TopKAlgorithm::kAuto` (default) uses it for k ≤ 512;
> `kSort` (Python `topk="sort"`) keeps the Phase 0 CUB sort for comparison and for k > 512.

| Aspect | Design |
|---|---|
| Pass | One block (512 threads) per (query, 2,048-score chunk). The chunk is loaded into shared memory (16 KB of keys + ranks), sorted best-first with a bitonic network (66 compare-exchange stages), and its best `kp = next_pow2(k)` pairs are written out |
| Passes | Each pass shrinks a row by 2048 / kp ≥ 4×. Passes repeat until one chunk remains. Example: n = 10⁶, k = 10 → 489 chunks × 16 = 7,824 candidates → 4 chunks → 1 chunk (3 passes) |
| Parallelism | First pass at n = 10⁶ with a 32-query tile: 489 × 32 ≈ 15,600 blocks, versus 32 segments for CUB |
| Order | (better score, then smaller rank); rank = ascending-ID position, so results are **identical** to the stable CUB sort. Enforced by `bitonic_topk_identical_to_sort` and `test_bitonic_equals_sort` |
| Padding | Out-of-range slots enter as (worst score, rank INT32_MAX) and become (worst score, ID −1) in the final gather |
| Workspace | Score row (4n) + two ping-pong candidate buffers (2 × 8 × ⌈n/2048⌉ × kp bytes per query): about 4.1 MB per query at n = 10⁶, k = 10, versus about 16 MB plus CUB temp for the sort. So query tiles grow from 16 to the whole batch |

Measured (H100, n = 10⁶, d = 128, k = 10, 32-query batch): Top-K ≈14 ms → ≈2.3 ms; the batch
now fits in one tile, so scoring takes 0.60 ms for 32 queries instead of 2 × 0.585 ms. The first
pass (≈2.25 ms) dominates, and Top-K is still ≈79% of GPU time. Step 3 (fusing scoring with
per-block candidate selection) removes the score row and the full first-pass sort.

## Phase 1 step 3: fused scoring + per-block Top-K (`fused_scores_topk_kernel`)

**Status: written, compiles in CI; GPU correctness and profile pending** (campaign jobs).

| Aspect | Design |
|---|---|
| Grid | x = ⌈n / 2048⌉ database chunks, y = ⌈nq / 32⌉ query groups; block (32, 8) = 256 threads |
| Scoring | Same tiled code as step 1 (32 queries × 64 vectors × 32 dims in shared memory, 4 × 2 register tile), so scores are bit-identical |
| Selection | Each query row keeps a 128-slot candidate list in shared memory: the best `kp` (k rounded up to a power of two, k ≤ 64) plus 64 staging slots. After each 64-vector tile, a score better than the current `kp`-th best is staged; if any row staged something (block-wide `any_new` flag), the 128-slot rows are bitonic-sorted |
| Output | The best `kp` (score, rank) pairs per block and query; `bitonic_reduce_and_gather` merges the ⌈n / 2048⌉ lists per query |
| Workspace | No score row: 8 × ⌈n / 2048⌉ × kp bytes per query (about 40 KB at n = 10⁶, k = 10, versus 4 MB for step 2) |
| Ties | Ranks follow ascending ID, and every comparison is (score, rank), so results equal the sort path exactly |
| Selection rule | `topk = auto` uses fused for k ≤ 64 with the tiled kernel, bitonic for k ≤ 512, otherwise CUB sort |

## Phase 2: IVF-Flat (`ivf_scan_kernel`, `src/cuda/gpu_ivf_flat_index.cu`)

**Status: written, compiles in CI; GPU correctness pending.** The CPU reference
(`src/cpu/ivf_flat_index.cpp`) is validated by `test_ivf` (6 cases).

| Step | Design |
|---|---|
| Training | Deterministic Lloyd k-means (`src/index/kmeans.cpp`): seeded sample of ≤ `max_train_points`, first `nlist` sampled points as initial centroids, assignment on the GPU (a `GpuFlatIndex` over the centroids, k = 1), mean update on the host in double; an empty cluster keeps its centroid; cosine re-normalises |
| Storage | Vectors grouped by list (counting sort), list offsets, each vector's global rank (ascending-ID order), IDs by rank. A host copy is kept and the device layout is rebuilt after each add (simple; incremental adds are later work) |
| Coarse search | `GpuFlatIndex` over the centroids with k = nprobe (ties by smaller list index); probe lists copied to the host |
| Scan | Grid (nprobe, queries), 256 threads = 8 warps. Each warp scores one list vector at a time: lanes read consecutive dimensions (coalesced), FMA, then a `__shfl_xor_sync` reduction. Output: (score, rank) into a padded row of nprobe × max_list slots per query |
| Select | `bitonic_reduce_and_gather` (k ≤ 512), same order as every exact path, so nprobe = nlist equals exact search |
| Known costs | The row is padded to the longest list (skewed lists waste work); one block per (query, list) is small for short lists. Batching queries per list (reusing list vectors from shared memory) is the next optimisation |

## Phase 7 (first part): sharded exact search (`src/distributed/sharded_flat_index.cpp`)

**Status: CPU tests validated (`test_sharded`); GPU test and scaling pending.** One flat index per
device (devices may repeat), contiguous balanced split, one host thread per shard, exact host
k-way merge on (score, ID) with padding last. The result equals a single index exactly.

## Replacement roadmap (Phase 1)

Each step is measured against the Phase 0 baseline and the CPU oracle, one change at a time.

| # | Change | Expected effect | How we'll check |
|---|---|---|---|
| 1 ✅ | **Coalesced, shared-memory tiled scoring** (done: 13.7×): a block loads a `T_x × d_tile` database tile and a `T_q × d_tile` query tile into shared memory and computes a `T_q × T_x` score tile (GEMM-like) | Database rows reused across queries; coalesced loads | DRAM bytes per score, sectors per request |
| 2 | **Vectorised loads** (`float4` when `d % 4 == 0` and aligned, scalar tail otherwise) | Fewer load instructions, better sector use | `ld.global.v4`, memory throughput |
| 3 | **Warp-level reductions** (`__shfl_down_sync`) for large `d` with one warp per pair | Parallelism when `n` is small and `d` is large | Kernel time vs `d` |
| 4 ✅ | **Warp-level Top-K** (done as the bitonic chunk select: Top-K ≈6× faster): each warp keeps a sorted register queue of size `k ≤ 32·m` and merges candidates with shuffles (bitonic merge) | Removes the full sort; O(n) selection with a small constant | Top-K time vs `k`, `n` |
| 5 | **Block-level merge:** per-warp lists merged in shared memory; bank-conflict-free layout (padding / swizzle) | Supports larger `k`; fewer global writes | Bank-conflict metrics |
| 6 🧪 | **Fused distance + Top-K** (written as step 3, awaiting GPU validation): scores never leave registers or shared memory; one pass produces per-block candidates, then a small merge | Workspace O(nq·k·blocks) instead of O(nq·n); large `n` becomes feasible | Workspace bytes, end-to-end QPS at n = 10⁷ |
| 7 | **Mixed precision** (FP16/BF16 storage with FP32 accumulation; optional tensor-core GEMM for scoring) | Bandwidth and capacity gains | Recall@k vs FP32 oracle, error bounds |
| 8 | **Launch and synchronisation hygiene:** pinned staging, CUDA Graphs for small batches | Lower small-batch latency | Nsight Systems API overhead |

Comparisons against FAISS `GpuIndexFlat` and cuVS brute-force must use the same `k`, batch
size, precision, data and GPU. See [BASELINE_MATRIX.md](../experiments/BASELINE_MATRIX.md).
