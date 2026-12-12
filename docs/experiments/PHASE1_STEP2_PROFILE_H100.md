# Phase 1 step 2: bitonic chunk Top-K, diagnostic profile (H100)

> **Diagnostic data, not benchmark results.** CUDA-event and Nsight Systems timings from
> profiling runs of `warpindex_flat_bench`; same workload as the
> [Phase 0](PHASE0_PROFILE_H100.md) and [step 1](PHASE1_STEP1_PROFILE_H100.md) profiles.

## Setup

| Item | Value |
|---|---|
| Cluster / date | PACE ICE, `ice-gpu`, 2026-12-12 |
| GPU | NVIDIA H100 80GB HBM3 (sm_90), `cuda/12.6.1` |
| Commit | `d44d6a1` (branch `phase1-topk`) |
| Workload | `--n 1000000 --d 128 --nq 256 --batch 32 --k 10`, L2 |
| Jobs | correctness 7707509 (H100), 7707510 (V100); profiling 7707511 (`tiled:auto` and `tiled:sort`) |

## Correctness

Both jobs passed: pytest 117 passed and 1 skipped (the CPU-only-build check); CUDA tests 2/2.
Every GPU check now runs over {naive, tiled} × {sort, bitonic}. `bitonic_topk_identical_to_sort`
requires identical scores and IDs for n = 1, 100, 2048, 2049, 5000 and 200,000 (five passes), and
k = 1, 7, 10, 50, 64, 100, 512 and 513 (513 falls back to the sort). `bitonic_ties_and_duplicates_by_id`
resolves 5,000 identical vectors purely by ID.

## GPU time per 32-query batch (CUDA events, `gpu_resident_ms` = scoring + Top-K)

| Pipeline | Scoring (`kernel_ms`) | GPU-resident | vs Phase 0 |
|---|---|---|---|
| Phase 0: naive + CUB sort (job 7707010) | 16.27 ms | 30.37 ms | 1× |
| Step 1: tiled + CUB sort (job 7707511) | 1.18 ms | 15.29 ms | 2.0× |
| **Step 2: tiled + bitonic (job 7707511)** | **0.60 ms** | **2.92 ms** | **≈10.4×** |

## Nsight Systems kernel breakdown (job 7707511)

| Kernel (tiled + bitonic) | Instances | Avg | Notes |
|---|---|---|---|
| `chunk_topk_kernel` | 54 (3 passes × 18 batches) | 0.77 ms (median 0.03 ms, max 2.25 ms) | The first pass (all 10⁶ scores) costs ≈2.25 ms; passes 2–3 ≈0.03 ms each |
| `tiled_scores_kernel` | 18 (one tile per batch) | 0.598 ms | 32 queries per tile |
| `gather_selected_kernel` | 18 | 0.002 ms | — |

With the sort (step 1), each 32-query batch needed two 16-query tiles (0.585 ms scoring each)
and ≈7 ms of CUB sort per tile.

## Interpretation

- **Top-K ≈ 6× faster** (≈14 ms → ≈2.3 ms per batch). Results are identical to the stable sort.
- **Larger tiles halve scoring cost per query.** The bitonic workspace (≈4 MB/query vs ≈16 MB plus
  CUB temp) lets the whole 32-query batch fit in one tile. That fills the 32-query blocks of
  the tiled kernel, which were half-empty with 16-query tiles.
- **Remaining bottleneck:** Top-K is ≈79% of GPU time, almost all of it the first pass, which
  bitonic-sorts every 2,048-score chunk in full. Step 3 (scoring fused with per-block candidate
  selection, so the score row is never written or fully sorted) targets this.
