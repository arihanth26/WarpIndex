# WarpIndex phases: what exists, how to run it, what validates it

Status labels: **validated** = tested here (CPU / CI) or on PACE GPUs ·
**awaiting GPU** = compiles in CI, GPU tests written, first GPU run is campaign 2.
Measured numbers: [experiments/RESULTS_2026-12.md](experiments/RESULTS_2026-12.md).

| Phase | Implemented | Where | Validation |
|---|---|---|---|
| 0 Foundation | build, API, CPU + NumPy oracles, naive CUDA kernels, CUB Top-K, benchmark runner, PACE scripts | `src/`, `benchmarks/`, `scripts/pace` | validated on V100, L40S, H100 |
| 1 Kernels | tiled scoring (step 1), bitonic Top-K (step 2), fused scoring + Top-K (step 3, measured slower; not the default), FP16 IVF list storage | `src/cuda/distance_kernels.cu`, `topk.cu`, `fused_topk.cu`, `gpu_ivf_flat_index.cu` | **validated** on 4 GPU types; 10.3× vs Phase 0 on H100 |
| 2 Approximate | GPU k-means, IVF-Flat, PQ, IVF-PQ (ADC tables in shared memory), exact reranking | `src/index/kmeans.cpp`, `pq.cpp`, `src/cpu/ivf_*`, `src/cuda/gpu_ivf_*` | **validated** on H100/V100; SIFT1M/GloVe recall–QPS measured |
| 3 Hierarchical memory | out-of-core exact search: pinned RAM or file (NVMe) tier, chunk streaming with copy/compute overlap, exact merge; H2D bandwidth probe | `src/cuda/streaming_flat_index.cu` | **validated**; 93% of resident QPS at 32M vectors |
| 4 Caching | LRU, LFU, static, GDSF (cost-aware), Belady reference, prefetching, on real IVF probe traces with measured bandwidth | `python/warpindex/caching.py`, `IVF*.probe_lists` | **measured**: static best for stable skew, GDSF under shifts; Belady headroom |
| 5 Adaptive search | per-query probe counts from the centroid-score gap (`adaptive_ratio`), CPU + GPU | `src/index/ivf_common.hpp` | **validated**; no gain over fixed nprobe (negative result) |
| 6 Filtered / dynamic | 64-label filters (`label_mask`), deletes (tombstones), in every index incl. GPU kernels; concurrent reads in the service | `src/index/labels.hpp`, mask in kernels | **validated**; exact prefiltering at constant cost |
| 7 Multi-GPU | sharding (exact merge), replication (query split) | `src/distributed/` | **validated**; 3.44–3.94× on 4 H100 |
| 8 Production | Python SDK, save/load (`warpindex.load`), REST service with metrics, RAG demo | `python/warpindex/server.py`, `src/index/persistence.cpp`, `examples/rag_demo.py` | tests in CI (`test_server`, `test_rag_demo`, `test_phases`) |
| 9 Evaluation | ANN-Benchmarks datasets (SIFT1M, GloVe-100, GIST1M), experiment scripts with FAISS baselines | `benchmarks/workloads/datasets.py`, `benchmarks/experiments/` | SIFT1M, GloVe-100 + FAISS CPU measured; FAISS GPU needs A100 (optional campaign 4) |
| 10 Publication | manuscript skeleton, bibliography, figure/table generator from measured results | `docs/paper/`, `scripts/paper/make_figures.py` | generator tested; inputs from campaigns |

## Running things

```bash
# Python API (CPU or CUDA)
import warpindex, numpy as np
x = np.random.rand(100000, 128).astype(np.float32)
pq = warpindex.IVFPQIndex(128, "l2", "cuda:0", nlist=1024, m=16, keep_raw=True)
pq.train(x); pq.add(x, ids=np.arange(len(x)), labels=np.arange(len(x)) % 4)
scores, ids = pq.search(x[:10], k=10, nprobe=32, rerank=8, labels=[1, 2], adaptive_ratio=0.1)
pq.save("pq.widx"); same = warpindex.load("pq.widx", "cuda:0")

# Out-of-core (RAM or NVMe file tier)
s = warpindex.StreamingFlatIndex(128, "l2", "cuda:0", chunk_rows=1 << 20, storage_path="/scratch/vec.bin")

# Service and RAG demo
python -m warpindex.server --port 8080 --data-dir ./collections --device cuda:0
python examples/rag_demo.py --corpus docs --query "How does fused Top-K work?"

# Experiments (any machine; --quick for a tiny CPU run)
python -m benchmarks.experiments.exp_ivf --dataset sift-128-euclidean --out results/exp
python scripts/paper/make_figures.py results --out docs/paper/generated
```

On PACE everything is submitted by `scripts/pace/submit_campaign2.sh` (see scripts/pace/README.md).

## Known limitations (by design for now)

* IVF-PQ for inner product: ADC error scales with |q| (as in FAISS); recall is below L2 at equal m. Cosine is ranked through L2 ADC on unit vectors and is not affected.
* GPU IVF re-uploads its list layout on every `add` (simple, O(n d)); incremental adds are future work.
* Streaming search re-uploads chunk metadata each search; results are exact.
* Phase 4 is trace-driven: probe traces are real, transfer time is modelled from measured bandwidth; a GPU-resident tiered IVF using these policies is future work.
* Multi-GPU merge is on the host; GPU-to-GPU (P2P/NCCL) Top-K merge is future work.
* The REST service has no authentication or TLS (reference service).

## Added after campaign 3 (validated in campaign 4 unless marked pending)

| Item | What changed | Validated by |
|---|---|---|
| Batch-size-aware Top-K | `topk="auto"` used fused for k <= 64 and >= 128 queries per call (measured 4-6% faster than unpruned bitonic on H100); superseded in Phase 11 by pruned bitonic | `c4-bench-std`: done |
| Filter-aware IVF probing | filtered IVF searches examine up to 16x nprobe candidate lists and probe the nearest ones that contain allowed vectors (CPU + GPU, same rule) | `test_cuda_phases`, `c4-filter`: done, rare-filter recall 0.393 -> 0.784 |
| GPU reranking (IVF-PQ) | with `keep_raw`, raw vectors are kept on the GPU (rank order) and candidates are re-scored there (`rerank_on_gpu=False` keeps host reranking) | `test_cuda_phases`, `c4-rerank`: done, recall 0.721 -> 0.968 at -9% QPS |
| Real GPU list cache | `IVFFlatIndex(..., gpu_cache_bytes=B, cache_policy="lru"/"gdsf"/"static")`: lists in pinned host memory, B bytes of 64-row list pages on the GPU, per-chunk copy-in, `warm_cache`, `cache_stats`; results identical to the resident index | `test_cuda_phases` (exact equality): done; `c4b-gpucache`: done, 3.1-3.6x faster than page-wise copies; about 10% of resident QPS at 40% capacity |
| Multi-GPU merge cost | sharded searches report the host merge time (`timings["merge_ms"]`), to decide whether a GPU-side merge is worth building | `c4-scale`: pending (queued) |
| GIST1M | 960-d evaluation of exact, IVF-Flat, FP16 and IVF-PQ (m = 64) | `c4-gist`: done |
| FAISS GPU | WarpIndex vs FAISS GPU on A100 (pip FAISS has no sm_90 kernels) | `c4-faiss-a100`: done; FAISS GPU is 5-8x faster at equal recall (reported) |

## Phase 11: closing the gap to FAISS GPU (done; campaigns 5-7)

Campaign 4 measured FAISS GPU 5-8x faster than WarpIndex at equal recall on an
A100. Two kernel changes target the two largest gaps; the previous paths stay
selectable so campaign 5 measures old and new side by side.

| Change | Option | Validation | Measurement |
|---|---|---|---|
| IVF-Flat scan keeps the best k per (query, list) in shared memory and writes only k candidates (k <= 64) | `IVFFlatIndex(topk="auto")` (new default; `"fused"` forces it, `"bitonic"` = previous two-pass scan) | `test_cuda_phases`: identical ids and scores to the two-pass scan (metrics, FP16, filters, k up to 64), list cache == resident | `c5-faiss-a100` (`warpindex-ivf-flat` vs `-twopass` vs `faiss-ivf-flat`), `c5-profile-a100` |
| Exact search scored with cuBLAS SGEMM plus a norm epilogue; optional TF32 tensor cores | `FlatIndex(distance_kernel="gemm" \| "gemm_tf32")` (default stays `"tiled"`) | `test_cuda_phases`: vs CPU with relative tolerance (1e-4 FP32, 2e-2 TF32), permuted ids, filters, add after search | `c5-faiss-a100` (`warpindex-flat-gemm[-tf32]` vs `faiss-flat`), `c5-profile-a100` |

Submit with `bash scripts/pace/submit_campaign5.sh` (A100; `--with-h100` adds an H100 check and run).

Campaign 5 (A100): in-scan selection is 1.7-3.1x faster than the two-pass
scan (FAISS gap at nprobe 32: 5.9x -> 3.4x); GEMM scoring gives +0.5% (FP32)
/ +7% (TF32) and stays opt-in. Second round, awaiting campaign 6:

| Change | Validation | Measurement |
|---|---|---|
| Search scratch kept across calls (grow-only, `reuse_buffer`), IVF and exact search | all existing GPU tests | `c6-faiss-a100` vs campaign 5 |
| Exact top-k with a per-query running bound shared across chunks (prunes scores strictly worse; ties kept) | `test_cuda_phases`: identical to unpruned, ties, filters, k up to 512 | `warpindex-flat` vs `warpindex-flat-unpruned` |

Submit with `bash scripts/pace/submit_campaign6.sh`.

Campaign 6: pruned selection makes GEMM exact search 29,473 QPS (= FAISS GPU,
29,544) and TF32 45,832 (1.55x FAISS, recall 1.000 on SIFT1M); scratch reuse
adds 1-8% to IVF. Third round, awaiting campaign 7: `topk="auto"` = pruned
bitonic everywhere (fused explicit-only), which also moves the IVF coarse
search off the fused kernel. Submit with `bash scripts/pace/submit_campaign7.sh`.

Campaign 7 (final): exact search 5,690 -> 16,287 QPS by default and 29,525
(GEMM, = FAISS GPU) / 45,788 (TF32, 1.55x FAISS GPU) opt-in; IVF-Flat at
nprobe 32 42,555 -> 147,219 QPS. FAISS GPU's lead at equal recall fell from
5-8x to 1.4-2.0x for IVF-Flat (nprobe 16-128). Details:
`docs/experiments/RESULTS_2026-12.md`, campaign 7.

## Phase 12: tag-filtered search on the GPU (done; campaigns 8-10)

Conjunctive tag predicates (up to 4 tags per query, any number per vector) on
GPU IVF-Flat: CSR tags + 64-bit Bloom signature checked in the scan,
tag-aware probing, and a per-query planner (IVF or exact scan of the shortest
posting list, split across blocks). API: `IVFFlatIndex.set_tags(ids, indptr,
tags)`, `search(..., tags=, tag_exact_fraction=-1 (cost-based) | f (fixed),
tag_aware=True)`. Benchmark: `benchmarks/experiments/exp_tags.py` (YFCC-10M
Big-ANN'23 filtered track and SIFT1M with synthetic tags; cuVS IVF-Flat and
brute force as baselines).

| Campaign | Commit | Outcome |
|---|---|---|
| 8 | e5a6d9b | first results; YFCC job timed out in the post-filter baseline; two-tag estimate and single-block exact path weak |
| 9 | fa0626a | cost-based planner, sum-of-min AND estimate, split exact path; recall valid, QPS not (host-side estimate per query) |
| 10 | 489b9d1 | estimate only in fixed mode; final numbers: YFCC 0.914 @ 34.6k and 0.977 @ 20.8k q/s (cuVS IVF-Flat 0.748 @ 2.1k) |

Open: the cost-based rule fails on anti-correlated tags when no candidate list
holds the tag (compare with the rows IVF would scan at full nprobe instead).
Paper: `docs/paper/filtered/` (numbers generated by
`scripts/paper/make_figures_filtered.py`).
