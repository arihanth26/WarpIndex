# Phase 1 step 3: fused scoring + Top-K, H100 profile

Job 7711691 (campaign 1), NVIDIA H100 80GB HBM3, n = 10^6, d = 128, k = 10,
18 batches of 32 queries, Nsight Systems kernel sums and Nsight Compute.
Raw CSVs: `results/published/pace-2026-12-13/campaign1/warpindex-profile-7711691/`.

| Variant | Kernels per batch | GPU time per batch |
|---|---|---|
| tiled + bitonic | tiled_scores 0.600 ms + chunk_topk 2.32 ms + gather | **2.92 ms** |
| tiled + fused | fused_scores_topk 3.563 ms + reduce 0.058 ms + gather | 3.62 ms |

Nsight Compute, fused kernel: 30.2% achieved occupancy, 62% SM throughput,
48% memory throughput, 4.4% DRAM throughput. The tiled scoring kernel alone
runs at 97% occupancy and 79–80% SM throughput.

**Hypothesis H2 (fusing removes the score row and wins) is not supported in
this form.** Writing and re-reading the score row is cheap on H100 (the
scoring kernel is compute-bound at 0.6 ms), while fusing selection into the
scoring block costs occupancy (45 KB shared memory per block for the
candidate rows) and serialises the block on bitonic merges whenever a
candidate enters. Decision: `topk="auto"` selects bitonic; `fused` stays as an
explicit option and as the memory-light path (no O(n) score row per query).
Possible follow-ups: register-level per-warp top-k, smaller candidate rows,
two-stage threshold filtering.
