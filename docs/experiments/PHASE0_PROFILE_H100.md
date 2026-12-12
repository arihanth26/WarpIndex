# Phase 0 diagnostic profile (H100)

> **Diagnostic data, not benchmark results.** Nsight Compute replays each kernel many
> times, and Nsight Systems adds tracing overhead. These numbers explain *where* time goes
> in the Phase 0 kernels. They are not throughput claims.

## Setup

| Item | Value |
|---|---|
| Cluster / date | PACE ICE, `ice-gpu` partition, 2026-12-12 |
| GPU | NVIDIA H100 80GB HBM3 (sm_90) |
| Software | `cuda/12.6.1` (nvcc 12.6.68), Spack GCC 12.3.0; profiled with the Nsight tools on the node |
| Commit | `b1ed36c` scripts; kernels identical to `4944159` (comment-only differences) |
| Workload | `warpindex_flat_bench --device cuda:0 --n 1000000 --d 128 --nq 256 --batch 32 --k 10`, L2, uniform synthetic data |
| Tiling | 512 MiB workspace gives 2 tiles of 16 queries per 32-query batch |
| Jobs | Nsight Systems: 7707010 and 7707059; Nsight Compute: 7707059 (CSV output) |

## Nsight Systems: GPU time by kernel (job 7707010)

| Kernel | Share of GPU time | Avg per launch |
|---|---|---|
| `l2_scores_kernel` | 53.4% | 8.07 ms |
| CUB `DeviceSegmentedRadixSortKernel` (two variants) | 32.3% + 14.1% | 1.22 ms, 1.06 ms |
| `init_segments_kernel` | 0.3% | 0.04 ms |
| `gather_topk_kernel` | <0.1% | 0.002 ms |

Host-to-device copies are dominated by a single upload of the 512 MB dataset during
`add()`. Per-batch query and result transfers are negligible at this size.

## Nsight Compute: first launch of each kernel (job 7707059)

| Kernel | Duration | Memory throughput | DRAM throughput | SM throughput | Achieved occupancy | Registers | Sectors / load request | DRAM bytes read |
|---|---|---|---|---|---|---|---|---|
| `l2_scores_kernel` | 8.15 ms | 99.6% | 44.6% | 6.1% | 92.7% | 30 | 16.45 (2.114e9 / 1.285e8) | 12.12 GB |
| CUB segmented radix sort (onesweep pass) | 1.22 ms | 7.5% | 7.5% | 4.0% | 18.75% | 80 | 4.0 | 0.19 GB |
| `init_segments_kernel` | 0.04 ms | 37.0% | 31.1% | 57.2% | 34.0% | 16 | — | — |
| `gather_topk_kernel` | 0.003 ms | 9.5% | 0.2% | 0.0% | 8.4% | 16 | — | — |

## Interpretation

1. **The distance kernel is bound by memory-pipeline traffic caused by uncoalesced loads,
   not by DRAM bandwidth.** 16.45 sectors per request is the average of the database load
   (32 sectors: each lane reads a row 512 B away from its neighbour) and the query load
   (1 sector: a broadcast). This matches the design analysis in
   [CUDA_KERNEL_DESIGN.md](../architecture/CUDA_KERNEL_DESIGN.md). The kernel reads 12.1 GB
   from DRAM per 16-query tile, where a kernel that reads each database row once per tile
   would need about 0.51 GB (≈ 24× less). Occupancy is high, so the fix is the access
   pattern: tiling, coalescing and reuse across queries.
2. **The CUB segmented sort leaves most of the GPU idle.** With only 16 segments (one per
   query in the tile), the segmented sort runs with low occupancy (18.75%) and single-digit
   throughput on a 132-SM GPU. Its cost does not scale down with `k` (= 10 here).
3. **Both stages matter.** Distance ≈ 53% and Top-K ≈ 46% of GPU time, so optimising only
   one bounds the overall speedup at about 2× (Amdahl).

## Consequences for Phase 1 (order of work)

1. Tiled, coalesced scoring kernel (shared-memory tiles of database and queries, reused
   across the query tile). Target metric: DRAM bytes per tile → ~0.5 GB; sectors per
   request → ~4.
2. Warp-level select-k replacing the segmented sort, then fused distance + select-k so the
   `(tile × n)` score matrix is never materialised. This also removes the 16 B/score
   workspace that forces 16-query tiles at n = 10⁶.
3. Re-profile after each change with the same workload and commands, and record results
   in this format.
