# Measured results: campaigns 1 and 2 (PACE ICE, 2026-12-12/13)

Source data: `results/published/pace-2026-12-13/` (use `recovered/` for the
per-dataset experiment files). All runs: one NVIDIA H100 80GB HBM3 unless
noted, CUDA 12.6.1, k = 10, recall@10 against a float64 exact oracle.
QPS = queries / wall-clock seconds over full passes (batch 256 for the
experiment suite). Figures and tables: `docs/paper/generated/`.

## Correctness

| GPU | C++ CPU tests | C++ CUDA tests | Python tests |
|---|---|---|---|
| H100, V100, A100, L40S (campaign 1) | 9/9 | 5/5 | 188 passed, 2 skipped |
| H100, V100 (campaign 2, incl. `test_cuda_phases`) | 9/9 | 5/5 | 188 passed, 2 skipped |

## Phase 1: exact-search kernels (H100, n = 10^6, d = 128, 32-query batches)

| Variant | GPU time per batch | vs Phase 0 |
|---|---|---|
| naive scoring + CUB sort (Phase 0) | 30.22 ms | 1.0× |
| tiled scoring + CUB sort (step 1) | 15.33 ms | 2.0× |
| tiled scoring + bitonic Top-K (step 2) | **2.92 ms** | **10.3×** |
| fused scoring + Top-K (step 3) | 3.62 ms | 8.3× |

The fused kernel is **slower** than step 2: 3.56 ms per batch at 30% achieved
occupancy (about 45 KB of shared memory per block) against 0.60 ms scoring
plus 2.32 ms selection. `topk="auto"` therefore uses bitonic (changed after this
run); `topk="fused"` remains available. Details: `PHASE1_STEP3_PROFILE_H100.md`.

## Phase 2 (+ FP16): approximate search, recall vs QPS

SIFT1M (1,000,000 × 128, L2, nlist = 4096):

| Method | Setting | Recall@10 | QPS | GPU memory |
|---|---|---|---|---|
| exact flat | — | 1.000 | 10,348 | 524 MB |
| IVF-Flat FP32 | nprobe 32 | 0.915 | 78,282 | 526 MB |
| IVF-Flat FP32 | nprobe 64 | 0.966 | 55,301 | 526 MB |
| IVF-Flat FP16 | nprobe 64 | 0.966 | 55,785 | 270 MB |
| IVF-PQ m = 32 | nprobe 64, no rerank | 0.721 | 52,813 | 48 MB |
| IVF-PQ m = 32 | nprobe 64, rerank 8 | 0.968 | 15,648 | 48 MB (+ raw vectors in host RAM) |

* IVF-Flat reaches 7.6× the exact QPS at recall 0.915 and 5.3× at 0.966.
* FP16 lists halve GPU memory (GloVe: 257 vs 494 MB) at identical recall and
  slightly higher QPS.
* IVF-PQ cuts GPU memory about 11× (48 vs 524 MB); with exact reranking it
  reaches recall 0.97 but at about 16k QPS, because reranking runs on the host
  (CPU). Moving reranking to the GPU is the obvious next step.
* GloVe-100 (cosine, 1.18M × 100) is harder for IVF at this nlist: IVF-Flat
  reaches 0.918 at nprobe 128 (29.8k QPS vs 9.2k exact).
* FAISS comparisons did not run (adapter bug + a crash inside FAISS GPU);
  re-run in campaign 3.

## Phase 3: out-of-core exact search (H100, d = 128, k = 10, batch 256)

Measured host→device bandwidth: 55.4 GB/s pinned, 10.6 GB/s pageable.

| n | resident GPU | stream from pinned RAM (best chunk) | stream from file |
|---|---|---|---|
| 2M | 5,297 QPS | 4,286 QPS (81%) | 290 QPS |
| 8M | 1,363 QPS | 1,210 QPS (89%) | 125 QPS |
| 32M | 342 QPS | 317 QPS (**93%**), 21 GB/s streamed | 41 QPS, 2.8 GB/s |

Streaming from pinned RAM keeps 81–93% of resident throughput while using a
fixed, small amount of GPU memory; the file tier is bound by storage
read bandwidth (page cache dropped). Smaller chunks (256K–1M rows) overlap
best; 4M-row chunks lose throughput.

## Phase 4: caching

The campaign-2 trace design was flawed: batches of 256 queries × 16 probes
touched almost every list, so no policy could keep anything and all policies
tied (hit rate ≈ capacity fraction). Redesigned (list-level Zipf skew, small
batches) and re-run in campaign 3. The simulator itself is validated
(`tests/python/test_caching.py`).

## Phase 5: adaptive probing (negative result)

At equal mean probes the centroid-gap rule is **not better** than fixed nprobe
on SIFT1M (e.g. adaptive 15.9 probes → recall 0.793; fixed 16 → 0.819), and
QPS barely changes (78k → 82k at cap 32) because the GPU scan still launches
and pads all nprobe slots. Useful follow-ups: compact the probed slots per
batch, and learned termination (Li et al., SIGMOD 2020).

## Phase 6: filtered search (SIFT1M)

| Filter (selectivity) | prefilter flat | prefilter IVF (nprobe 32) | postfilter flat |
|---|---|---|---|
| rare label (0.1%) | recall 1.000, 9,623 QPS | 0.393, 77,071 QPS | 0.986, 1,534 QPS |
| 4 labels (6.3%) | 1.000, 9,571 | 0.820, 77,434 | 0.987, 8,975 |
| 32 labels (51%) | 1.000, 9,567 | 0.899, 77,140 | 0.997, 10,046 |

Prefiltering inside the GPU scan is exact at a cost that does not depend on
selectivity; postfiltering is 6.3× slower for rare filters and still misses
results (7.5% of queries under-filled). Filtered IVF loses recall at low
selectivity because the probed lists hold few allowed vectors: the known
weakness that filter-aware IVF/graph indexes address.

## Phase 7: multi-GPU

| Workload | 1 GPU | 2 GPUs | 4 GPUs |
|---|---|---|---|
| sharded, n = 4M (campaign 1, `flat_bench`) | 2,744 QPS | 5,250 (1.91×) | 9,435 (3.44×) |
| sharded, n = 16M (campaign 2) | 696 | 1,379 (1.98×) | 2,738 (3.94×) |
| replicated, n = 16M (campaign 2) | 696 | 1,380 (1.98×) | 2,741 (3.94×) |

Sharded results equal a single GPU exactly (`test_cuda_sharded`). For exact
search both modes do the same total work, so throughput scales alike;
sharding additionally divides memory per GPU.

## Phase 8

REST service on the GPU (create, add, filtered search, save, metrics, reload)
and the RAG demo passed on PACE (`campaign2/warpindex-c2-serve-*`).
