# Hypotheses

Each hypothesis is phrased so that it can be shown false, with the experiment that would
test it. None has been tested yet. Status values: `untested`, `supported`, `refuted`,
`inconclusive`.

| ID | Hypothesis | Experiment | Primary metric | Status |
|---|---|---|---|---|
| H0 | The naive Phase 0 score kernel is DRAM-bandwidth bound with poor sector efficiency, and the CUB full-sort Top-K takes most of the search time when `k ≪ n`. | Nsight Compute on `l2_scores_kernel`; CUDA-event split of distance vs Top-K at n = 10⁶, k ∈ {1, 10, 100} | sectors/request, % peak DRAM, topk_ms / gpu_resident_ms | **partly supported** (H100, 2026-12-12; [profile](../experiments/PHASE0_PROFILE_H100.md)): scoring is memory-bound with 16.45 sectors/request and 24× excess DRAM traffic, but limited by memory-pipeline traffic (DRAM only 44.6%), not bandwidth. Top-K is **not** dominant: 46% vs 53% for scoring, at k = 10. The segmented sort runs at 18.75% occupancy. k = 1 and k = 100 not yet measured. |
| H1 | Shared-memory tiling plus coalesced loads raise score-kernel throughput by roughly an order of magnitude over H0's kernel at d ≥ 128. | Kernel ablation in Phase 1 | scores/s, DRAM bytes per score | **supported** (H100, 2026-12-12; [profile](../experiments/PHASE1_STEP1_PROFILE_H100.md)): 13.7× faster scoring kernel, 23.5× less DRAM traffic at n = 10⁶, d = 128 |
| H2 | A fused distance + warp-level Top-K removes the O(nq·n) workspace and beats materialise-then-select for k ≤ 128 at all batch sizes. | Phase 1, against the Phase 0 path, FAISS GpuIndexFlat and cuVS brute-force | QPS, workspace bytes | **partly tested** (H100, 2026-12-12; [profile](../experiments/PHASE1_STEP2_PROFILE_H100.md)): the non-fused bitonic select alone beats the full sort ≈6× at k = 10 and frees enough workspace to double the tile; the fused kernel is not built yet |
| H3 | For skewed (Zipfian) partition access, cost-aware GPU caching of IVF lists cuts GPU memory by 30–50% while keeping P99 latency within 10% of a fully resident index. | Phase 3–4, varying Zipf α and memory budget | GPU bytes, P99, recall | untested |
| H4 | Under distribution shift (time-varying queries), query-driven prefetching recovers the cache hit rate faster than LRU/LFU. | Phase 4 with the `time_varying` generator | hit rate over time, P99 | untested |
| H5 | Per-query difficulty estimates (e.g. centroid-distance gaps) let adaptive `nprobe` reach the same Recall@10 at lower mean cost than a fixed `nprobe`. | Phase 5 on SIFT1M / GIST1M / embedding datasets | recall vs mean probed lists | untested |
| H6 | Sharded flat/IVF search with a hierarchical Top-K merge scales at ≥ 80% efficiency to 4 GPUs for n ≥ 10⁸. | Phase 7 strong and weak scaling | efficiency | untested |

Risks to validity: synthetic data does not reproduce real embedding distributions, so every
claim must also be checked on real datasets. Uniform random data gives a nearly flat
distance distribution, which makes approximate search unrealistically hard. GPU clocks and
contention from other jobs on shared nodes must be recorded.
