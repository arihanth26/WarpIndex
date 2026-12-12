# Phase 1 step 1: tiled scoring kernel, diagnostic profile (H100)

> **Diagnostic data, not benchmark results.** Same workload and tools as the
> [Phase 0 profile](PHASE0_PROFILE_H100.md), so the two can be compared directly.

## Setup

| Item | Value |
|---|---|
| Cluster / date | PACE ICE, `ice-gpu`, 2026-12-12 |
| GPU | NVIDIA H100 80GB HBM3 (sm_90), `cuda/12.6.1` |
| Commit | `0e4e325` (branch `phase1-tiled-kernel`) |
| Workload | `warpindex_flat_bench --device cuda:0 --n 1000000 --d 128 --nq 256 --batch 32 --k 10`, L2; 2 tiles of 16 queries per batch |
| Jobs | correctness 7707155 (H100), 7707156 (V100); profiling 7707157 (`--kernel tiled` and `--kernel naive`) |

## Correctness

Both jobs passed: CUDA tests 2/2, pytest 94 passed and 1 skipped (the CPU-only-build check),
on H100 and V100. This includes `tiled_kernel_bit_identical_to_naive` (C++) and
`test_tiled_equals_naive_bitwise` (Python). Scores and full orderings are identical across
all three metrics and edge shapes (n % 64 ≠ 0, nq > 32, d % 32 ≠ 0, d = 1, d = 1537).

## Nsight Compute: scoring kernel, first launch (job 7707157)

| Metric | `l2_scores_kernel` (naive) | `tiled_scores_kernel` | Ratio |
|---|---|---|---|
| Duration | 8.061 ms | 0.587 ms | 13.7× faster |
| DRAM bytes read | 12.109 GB | 0.516 GB | 23.5× less |
| Sectors per load request | 16.45 | 4.00 | fully coalesced |
| Memory throughput | 99.6% | 74.1% | — |
| DRAM throughput | 45.1% | 29.3% | — |
| Compute (SM) throughput | 6.1% | 79.9% | now compute-bound |
| Achieved occupancy | 92.6% | 97.1% | — |

0.516 GB is essentially the 512 MB database read once per 16-query tile, plus queries and
indices: the reuse the design targeted.

## Nsight Systems: GPU time per 16-query tile (job 7707157)

| Stage | Naive | Tiled |
|---|---|---|
| Scoring kernel | 8.07 ms (53%) | 0.585 ms (7.7%) |
| CUB segmented sort (6 launches) | ≈ 6.99 ms (46%) | ≈ 6.99 ms (92%) |
| Init and gather | ≈ 0.04 ms | ≈ 0.04 ms |
| **Total** | **≈ 15.1 ms** | **≈ 7.6 ms (≈ 2.0×)** |

## Interpretation

- Hypothesis **H1 supported** on this configuration: tiling and coalescing gave a 13.7×
  faster scoring kernel and 23.5× less DRAM traffic.
- The end-to-end GPU gain (~2×) is the Amdahl limit predicted from the Phase 0 profile. The
  CUB segmented sort is now 92% of GPU time, so **Phase 1 step 2 (warp-level select-k, then
  fused scoring and select-k)** has the largest remaining payoff.
- The scoring kernel is now compute-bound (80% SM throughput). Further gains there need
  tensor cores, lower precision or algebraic reformulation (L2 via norms + inner product).
  These come later in Phase 1, after the Top-K work.
