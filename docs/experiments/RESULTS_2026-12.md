# Measured results: campaigns 1-7 (PACE ICE, 2026-12-12/14)

Source data: `results/published/pace-2026-12-13/` (campaign-2 per-dataset
files: `recovered/`; campaign 3: `campaign2/warpindex-c3-*`; campaign 4: `campaign4/`). All runs: one NVIDIA H100 80GB HBM3 unless
noted, CUDA 12.6.1, k = 10, recall@10 against a float64 exact oracle.
QPS = queries / wall-clock seconds over full passes (batch 256 for the
experiment suite). Figures and tables: `docs/paper/generated/`.

## Correctness

| GPU | C++ CPU tests | C++ CUDA tests | Python tests |
|---|---|---|---|
| H100, V100, A100, L40S (campaign 1) | 9/9 | 5/5 | 188 passed, 2 skipped |
| H100, V100 (campaign 2, incl. `test_cuda_phases`) | 9/9 | 5/5 | 188 passed, 2 skipped |
| H100, A100 (campaign 4, commit 75f9030: paged GPU cache, GPU rerank, filter-aware IVF) | 9/9 | 5/5 | 190 passed, 2 skipped |
| H100 (campaign 4b, commit 330e206: batched cache copies) | 9/9 | 5/5 | 190 passed, 2 skipped |

The first campaign-4 H100 run (commit before 75f9030) failed the GPU-cache
equality test because fixed per-list slots could not hold one query's lists
when list sizes are skewed; kept in `campaign4/failed-before-fix/`.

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

End-to-end QPS, standard benchmark (campaign 3, job 7724546; n = 10^6, d = 128,
k = 10, L2; all 98 configurations ok):

| Batch | bitonic (auto) | fused | tiled + sort | naive + sort | NumPy (CPU) | FAISS flat (CPU) |
|---|---|---|---|---|---|---|
| 1 | 948 | 293 | 148 | 150 | 101 | 21 |
| 8 | 5,144 | 2,103 | 944 | 668 | 135 | 148 |
| 32 | 8,851 | 8,052 | 1,896 | 1,002 | 148 | 84 |
| 128 | 9,433 | **10,006** | 2,031 | 1,037 | 151 | 106 |
| 512 | 10,292 | **10,672** | 2,066 | 1,046 | 151 | 113 |

The fused kernel loses at small batches (few blocks per query group, low
occupancy) but is 4-6% faster at batch >= 128, where the score row it avoids
becomes large. A batch-size-aware `auto` (fused for nq >= 128) is a cheap
follow-up.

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
* **FAISS** (1.14.1). FAISS GPU cannot run on H100 with the pip wheel: it ships
  no sm_90 kernels (`CUDA error 209: no kernel image is available`); an A100
  comparison is prepared (`scripts/pace/submit_campaign4.sh`). FAISS CPU (24
  cores, same nlist / m / nprobe) on SIFT1M:

| Method | nprobe | FAISS CPU recall / QPS | WarpIndex H100 recall / QPS |
|---|---|---|---|
| IVF-Flat | 32 | 0.919 / 29,608 | 0.915 / 78,282 (2.6×) |
| IVF-Flat | 64 | 0.969 / 16,799 | 0.966 / 55,301 (3.3×) |
| IVF-PQ m = 32 (no rerank) | 64 | 0.728 / 25,400 | 0.721 / 52,813 (2.1×) |
| exact flat | — | 1.000 / 109 | 1.000 / 10,348 |

  Recall agrees with FAISS at equal settings (independent check of the IVF and
  PQ implementations). Index build: about 420 s on CPU (FAISS) vs seconds
  for WarpIndex's GPU k-means. This compares a GPU with a CPU, so it shows
  the value of the GPU path, not a like-for-like library comparison.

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

## Phase 4: caching IVF lists on the GPU (trace-driven)

SIFT1M, nlist 4096, nprobe 16, batches of 8 queries (each touches about 3% of
the lists), list-level Zipf skew; transfer cost from the measured 55.4 GB/s
plus 10 µs per transfer. Hit rate / reduction in modelled transfer time vs no
cache:

| Stream | GPU capacity | LRU | LFU | static | GDSF | Belady (offline optimum) |
|---|---|---|---|---|---|---|
| Zipf 1.0 | 5% | 0.11 / 11% | 0.15 / 16% | **0.22 / 22%** | 0.17 / 17% | 0.25 / 26% |
| Zipf 1.0 | 20% | 0.33 / 33% | 0.39 / 40% | **0.42 / 42%** | 0.39 / 40% | 0.60 / 61% |
| Zipf 1.4 | 20% | 0.59 / 59% | 0.66 / 66% | **0.69 / 69%** | 0.66 / 66% | 0.77 / 77% |
| shifting | 20% | 0.31 / 32% | 0.28 / 29% | 0.27 / 27% | **0.35 / 35%** | 0.60 / 60% |

* With stable popularity a static hot set (from a warm-up trace) is best;
  under popularity shifts the cost-aware GDSF is best and static degrades.
* Belady shows large headroom (60% vs 35-42% at 20% capacity): room for
  learned / predictive admission.
* Next-ranked-list prefetching did not help (within ±1%).
* Caveat: probe traces are real, transfer times are modelled. The campaign-2
  attempt is superseded (its 256-query batches touched almost every list, so
  all policies tied); its files are kept in `recovered/superseded/`.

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

**Filter-aware probing (campaign 4).** Filtered IVF searches now examine up
to max(16 x nprobe, 256) nearest lists and probe the nearest ones holding
allowed vectors (H100, nprobe 32):

| Filter (selectivity) | SIFT1M before | SIFT1M filter-aware | synthetic filter-aware |
|---|---|---|---|
| rare label (0.1%) | 0.393, 77,071 QPS | 0.784, 53,495 QPS | 0.9995, 57,729 QPS |
| 4 labels (6.3%) | 0.820, 77,434 | 0.820, 54,786 | 0.835, 59,519 |
| 32 labels (51%) | 0.899, 77,140 | 0.899, 53,497 | 0.855, 57,639 |

Rare-filter recall doubles; QPS drops about 30% because more centroids are
ranked per query, and stays 5.6x above exact prefiltering (9,637 QPS).

## Phase 7: multi-GPU

| Workload | 1 GPU | 2 GPUs | 4 GPUs |
|---|---|---|---|
| sharded, n = 4M (campaign 1, `flat_bench`) | 2,744 QPS | 5,250 (1.91×) | 9,435 (3.44×) |
| sharded, n = 16M (campaign 2) | 696 | 1,379 (1.98×) | 2,738 (3.94×) |
| replicated, n = 16M (campaign 2) | 696 | 1,380 (1.98×) | 2,741 (3.94×) |

Sharded results equal a single GPU exactly (`test_cuda_sharded`). For exact
search both modes do the same total work, so throughput scales alike;
sharding additionally divides memory per GPU.

## Campaign 4 additions (H100 unless noted)

**Batch-size-aware Top-K** (`c4-bench-std`, n = 10^6, d = 128, k = 10, QPS;
84/84 configurations ok). `auto` matches the best method at every batch size:

| Batch | auto | bitonic | fused | sort |
|---|---|---|---|---|
| 1 | 942 | 942 | 300 | 148 |
| 32 | 8,818 | 8,718 | 8,055 | 1,891 |
| 128 | 9,919 | 9,406 | 9,841 | 2,032 |
| 512 | 10,661 | 10,286 | 10,661 | 2,067 |

**GPU reranking for IVF-PQ** (`c4-rerank`, SIFT1M, nlist 4096, rerank
factor 8 = re-score 8k candidates with raw vectors on the GPU):

| Config | no rerank | GPU rerank |
|---|---|---|
| m = 32, nprobe 32 | 0.699, 76,172 QPS | 0.911, 67,193 QPS |
| m = 32, nprobe 64 | 0.721, 52,767 | 0.968, 47,803 |
| m = 16, nprobe 64 | 0.572, 51,910 | 0.948, 47,175 |

Reranking lifts recall past the PQ ceiling for about 9-12% of throughput.

**GIST1M, 960-d** (`c4-gist`, nlist 4096, 1,000 queries):

| Method | Recall | QPS | GPU memory |
|---|---|---|---|
| exact (flat) | 1.000 | 3,748 | 3.85 GB |
| IVF-Flat, nprobe 64 / 128 | 0.900 / 0.966 | 14,943 / 10,879 | 3.87 GB |
| IVF-Flat FP16, nprobe 64 / 128 | 0.900 / 0.965 | 18,068 / 14,591 | 1.95 GB |
| IVF-PQ m = 64 + rerank 8, nprobe 128 | 0.789 | 10,291 | codes 64 MB (raw kept for rerank) |

At high dimension FP16 storage is both half the memory and 1.2-1.3x faster
(the scan is bandwidth-bound). IVF-PQ with m = 64 (15 dims per sub-quantizer)
plateaus near 0.79 even with reranking; GIST needs larger m or OPQ.

**Real GPU list cache** (`c4b-gpucache`, commit 330e206, SIFT1M, nlist 4096,
nprobe 16, Zipf 1.0 query stream; ids identical to the resident index in every
run; GPU memory includes the staging buffer and page tables):

| Capacity (GPU MB) | LRU hit / QPS | GDSF hit / QPS | static hit / QPS |
|---|---|---|---|
| 5% (40) | 0.098 / 5,065 | 0.111 / 5,080 | 0.198 / 4,665 |
| 20% (117) | 0.253 / 7,161 | 0.262 / 7,297 | 0.369 / 7,154 |
| 40% (219) | 0.424 / 9,730 | 0.435 / 9,937 | 0.515 / 9,873 |
| all resident (526) | 1 / 98,257 | | |

Staging each missed list with one copy and scattering pages on the GPU made
the cache 3.1-3.6x faster than the first, page-by-page version (`c4-gpucache`,
kept in `campaign4/superseded-gpucache-pagewise-7727975/`: 3,150 QPS at 40%
LRU). Static pinning still has the highest hit rate but not the highest QPS:
pinned lists leave fewer evictable pages, so queries are processed in more,
smaller chunks. At 40% of the memory the cache serves about 10% of resident
throughput, so it is a capacity tool (indexes larger than the GPU), not a
speed-up.

**WarpIndex vs FAISS GPU** (`c4-faiss-a100`, NVIDIA A100-PCIE-40GB, FAISS
1.14.1 pip wheel, same harness: 2,000 queries, batch 256, 3 repetitions, k = 10,
nlist 4096):

| SIFT1M | WarpIndex recall / QPS | FAISS GPU recall / QPS | FAISS / WarpIndex |
|---|---|---|---|
| exact | 1.000 / 5,690 | 1.000 / 29,487 | 5.2x |
| IVF-Flat nprobe 16 | 0.819 / 53,272 | 0.826 / 412,789 | 7.7x |
| IVF-Flat nprobe 32 | 0.915 / 42,555 | 0.918 / 250,843 | 5.9x |
| IVF-Flat nprobe 64 | 0.966 / 27,411 | 0.967 / 140,774 | 5.1x |
| IVF-PQ m=32 nprobe 64 | 0.721 / 25,619 | 0.724 / 160,975 | 6.3x |

Recall agrees within 0.01 everywhere, so both do equivalent work, and FAISS
GPU is 5-8x faster on this GPU. WarpIndex's earlier advantage (2.6x at nprobe
32 on SIFT1M) is over FAISS on CPU only. Likely causes, not yet profiled: FAISS
computes exact distances as a cuBLAS GEMM and uses a more optimized list-scan
and k-selection path. WarpIndex's contributions are therefore the features
FAISS lacks (out-of-core streaming, list caching, in-scan label filtering with
filter-aware probing, deletes), not raw kernel speed. The synthetic dataset
shows the same pattern (`exp_ivf-synthetic.json`).

## Campaign 5 (Phase 11, A100, commit 9c90609)

Correctness: all C++/CUDA/Python tests pass on A100, including the new GEMM and
in-scan selection tests (`campaign5/warpindex-c5-corr-a100-7749839`).

**In-scan top-k for IVF-Flat** (SIFT1M, nlist 4096, 2,000 queries, batch 256,
A100, same harness as FAISS GPU 1.14.1):

| nprobe | Recall (WI / FAISS) | two-pass QPS | in-scan QPS | speed-up | FAISS GPU QPS | FAISS / WI before -> now |
|---|---|---|---|---|---|---|
| 1 | 0.260 / 0.259 | 108,317 | 113,903 | 1.05x | 1,076,573 | 9.9x -> 9.5x |
| 16 | 0.819 / 0.826 | 44,946 | 87,222 | 1.9x | 411,458 | 9.2x -> 4.7x |
| 32 | 0.915 / 0.918 | 42,547 | 73,876 | 1.7x | 250,303 | 5.9x -> 3.4x |
| 64 | 0.966 / 0.967 | 27,332 | 55,201 | 2.0x | 140,676 | 5.1x -> 2.5x |
| 128 | 0.991 / 0.992 | 15,882 | 48,756 | 3.1x | 74,511 | 4.7x -> 1.5x |

The synthetic set shows the same pattern (nprobe 64: 36,446 -> 54,886 QPS).
FP16 lists match FP32 throughput here. QPS barely rises as nprobe falls (114k
at nprobe 1), so about 2 ms per 256-query batch is fixed overhead. The Nsight
Systems profile attributes much of it to per-search allocation (about 1,100
cudaMalloc/cudaFree calls over 24 searches; cudaFree synchronises the device);
the in-scan kernel itself takes about 1.1 ms per batch at nprobe 32
(`ivf_scan_select_kernel`, 26.5 ms over 24 launches) vs 0.7 ms for FAISS's
`ivfInterleavedScan`.

**GEMM scoring for exact search** (SIFT1M, batch 256):

| Kernel | Recall | QPS |
|---|---|---|
| tiled (default) | 1.000 | 5,685 |
| cuBLAS SGEMM | 1.000 | 5,715 |
| cuBLAS TF32 | 1.000 (synthetic: 0.979) | 6,102 |
| FAISS GPU | 1.000 | 29,518 |

GEMM does not help: at this batch size scoring is not the bottleneck; top-k
selection over 10^6 scores per query is. TF32 changes near-ties (recall 0.979
on the clustered synthetic set), so the default stays `tiled`.

**Multi-GPU on L40S** (`campaign4-scale-any`, n = 16M, d = 128, k = 10,
batch 1,024): sharded 670 / 1,312 / 2,611 QPS on 1 / 2 / 4 GPUs (1.96x,
3.90x); replicated 664 / 1,311 / 2,619. The host merge of per-shard results
takes 0.16 ms (2 GPUs) and 0.40 ms (4 GPUs) of a 780 / 392 ms batch (0.1%).

## Campaign 6 (Phase 11 round 2, A100, commit 02735ed)

Changes: search scratch kept across calls; exact top-k with a per-query
running bound shared across chunks (identical results, tested). All tests pass
(`campaign6/warpindex-c6-corr-a100-7750377`).

**Exact search, SIFT1M, batch 256** (FAISS GPU in the same run: 29,544 QPS):

| WarpIndex variant | Recall | QPS | vs FAISS |
|---|---|---|---|
| tiled, `auto` (ran the fused kernel at batch >= 128) | 1.000 | 5,880 | 0.20x |
| tiled, unpruned bitonic | 1.000 | 5,991 | 0.20x |
| cuBLAS GEMM + pruned bitonic | 1.000 | 29,473 | 1.00x |
| cuBLAS TF32 + pruned bitonic | 1.000 (synthetic: 0.979) | 45,832 | 1.55x |

Pruned selection is the win (GEMM was +0.5% in campaign 5 with unpruned
selection, and the per-call scratch allocation is gone). The tiled `auto` row
never used pruning because auto chose the fused kernel at this batch size;
campaign 7 makes `auto` = pruned bitonic.

**IVF-Flat** (SIFT1M): in-scan 74,974 QPS at nprobe 32 (campaign 5: 73,876),
57,175 at 64 (55,201): scratch reuse is worth 1-8% here, so allocation was not
the main fixed cost. The two-pass scan gained 29-64% (larger buffers). The
IVF coarse search over 4096 centroids also ran on the fused kernel (one block
per 32 queries, a few SMs busy), the remaining suspect for the ~2 ms floor;
addressed by the same change in campaign 7.

## Campaign 7 (Phase 11 final, A100, commit 324161a)

`topk="auto"` now means pruned bitonic selection everywhere (the fused kernel
is explicit-only). That changes the default exact search and the IVF coarse
search over 4096 centroids. All tests pass (9 CPU, 5 CUDA, 190 Python).

**Before (campaign 4) and after (campaign 7), same A100 and harness, SIFT1M,
2,000 queries, batch 256, k = 10** (FAISS GPU 1.14.1 measured in each run):

| Method | Recall | Campaign 4 QPS | Campaign 7 QPS | FAISS GPU QPS | FAISS / WarpIndex, c4 -> c7 |
|---|---|---|---|---|---|
| exact, default (tiled) | 1.000 | 5,690 | 16,287 | 29,559 | 5.2x -> 1.8x |
| exact, `distance_kernel="gemm"` | 1.000 | -- | 29,525 | 29,559 | 1.00x |
| exact, `distance_kernel="gemm_tf32"` | 1.000 | -- | 45,788 | 29,559 | 0.65x |
| IVF-Flat nprobe 16 | 0.819 | 53,272 | 211,027 | 411,896 | 7.7x -> 2.0x |
| IVF-Flat nprobe 32 | 0.915 | 42,555 | 147,219 | 249,901 | 5.9x -> 1.7x |
| IVF-Flat nprobe 64 | 0.966 | 27,411 | 92,109 | 140,349 | 5.1x -> 1.5x |
| IVF-Flat nprobe 128 | 0.991 | -- | 52,244 | 74,465 | 1.4x |

Within campaign 7: unpruned bitonic 6,007 and the fused kernel 6,177 QPS for
exact search, so pruned selection is worth 2.7x with the tiled kernel (same
run). With GEMM scoring, pruning and scratch reuse together took exact search
from 5,715 (campaign 5) to 29,525 QPS; the two were not measured separately. IVF at nprobe 1 rose from 116,284 (campaign 6)
to 340,151 QPS: the coarse search was the fixed cost. The synthetic set shows
the same pattern (IVF nprobe 32: 143,679 vs FAISS 262,076, 1.8x; exact GEMM
27,246 vs 29,539). TF32 keeps recall 1.000 on SIFT1M but 0.979 on the
clustered synthetic set (near-ties), so it stays opt-in; the default stays the
tiled kernel because it matches the CPU reference bit for bit.

Gains by change (SIFT1M, IVF nprobe 32): in-scan top-k 42,547 -> 73,876
(campaign 5); scratch reuse -> 74,974 (campaign 6); coarse search on pruned
bitonic -> 147,219 (campaign 7).

## Phase 8

REST service on the GPU (create, add, filtered search, save, metrics, reload)
and the RAG demo passed on PACE (`campaign2/warpindex-c2-serve-*`).

## Phase 12: tag-filtered search (campaign 10, A100 80GB PCIe, commit 489b9d1)

Raw results: `results/published/pace-2026-12-31/campaign10`. All tests passed
in the same allocation (9 CPU, 5 CUDA, 195 Python). k = 10, batches of 256,
QPS over 3 passes from host memory.

**YFCC-10M** (Big-ANN'23 filtered track, nlist 16384, 10,000 queries; cuVS on
the first 2,000, one call per distinct predicate, bitsets built outside timing):

| nprobe | Planner (cost-based) | Planner (fixed 1e-3) | Prefiltered IVF | cuVS IVF-Flat |
|---|---|---|---|---|
| 16 | 0.806 @ 53.4k | 0.797 @ 17.3k | 0.584 @ 101.3k | 0.564 @ 2.1k |
| 32 | 0.914 @ 34.6k | 0.866 @ 15.8k | 0.679 @ 74.9k | 0.665 @ 2.1k |
| 64 | 0.977 @ 20.8k | 0.921 @ 13.7k | 0.765 @ 48.9k | 0.748 @ 2.1k |
| 128 | 0.993 @ 12.2k | 0.958 @ 11.0k | 0.837 @ 28.9k | 0.826 @ 2.0k |

Exact: cuVS brute force 0.998 @ 723 q/s; WarpIndex posting-list exact 1.000 @
248 q/s. Rarest predicates (< 1e-4 of vectors) at nprobe 64: planner 0.999,
prefiltered IVF 0.509, cuVS IVF-Flat 0.484. For reference (other hardware and
harness), the best Big-ANN'23 entry reported 37.9k q/s at recall >= 0.9 on
8 vCPUs (Simhadri et al., arXiv:2409.17424).

**SIFT1M + 200 synthetic tags** (nlist 4096, 1,000 queries per mode), recall @ q/s at nprobe 32:

| Tags | Planner | Fixed 1e-3 | Prefiltered IVF | cuVS IVF-Flat |
|---|---|---|---|---|
| independent | 0.909 @ 52.0k | 0.853 @ 94.3k | 0.440 @ 177.5k | 0.424 @ 3.8k |
| correlated | 0.955 @ 56.7k | 0.941 @ 90.3k | 0.758 @ 170.4k | 0.735 @ 3.8k |
| anti-correlated | 0.254 @ 30.4k | 0.591 @ 44.2k | 0.055 @ 193.1k | 0.029 @ 3.7k |

The cost-based planner's anti-correlated failure: when none of the candidate
lists holds the tag, probing selects no lists, the rule compares the posting
list with zero rows and keeps IVF, which then returns nothing. Not yet fixed.

Campaign 9 (commit fa0626a) recall matches campaign 10; its WarpIndex IVF QPS
is not valid (host-side AND estimate per query: prefiltered IVF at nprobe 1
fell from 156k to 9.2k q/s; back to 156.4k in campaign 10).
