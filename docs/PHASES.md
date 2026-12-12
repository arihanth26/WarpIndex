# WarpIndex phases: what exists, how to run it, what validates it

Status labels: **validated** = tested here (CPU / CI) or on PACE GPUs ·
**awaiting GPU** = compiles in CI, GPU tests written, first GPU run is campaign 2.
Numbers live only in result files and `docs/experiments/`; none are claimed here.

| Phase | Implemented | Where | Validation |
|---|---|---|---|
| 0 Foundation | build, API, CPU + NumPy oracles, naive CUDA kernels, CUB Top-K, benchmark runner, PACE scripts | `src/`, `benchmarks/`, `scripts/pace` | validated on V100, L40S, H100 |
| 1 Kernels | tiled scoring (step 1), bitonic Top-K (step 2), fused scoring + Top-K (step 3), FP16 IVF list storage (mixed precision) | `src/cuda/distance_kernels.cu`, `topk.cu`, `fused_topk.cu`, `gpu_ivf_flat_index.cu` | steps 1-2 validated on H100/V100; step 3 + FP16 in campaigns 1/2 |
| 2 Approximate | GPU k-means, IVF-Flat, PQ, IVF-PQ (ADC tables in shared memory), exact reranking | `src/index/kmeans.cpp`, `pq.cpp`, `src/cpu/ivf_*`, `src/cuda/gpu_ivf_*` | CPU references validated (`test_ivf`, `test_ivf_pq`); GPU awaiting |
| 3 Hierarchical memory | out-of-core exact search: pinned RAM or file (NVMe) tier, chunk streaming with copy/compute overlap, exact merge; H2D bandwidth probe | `src/cuda/streaming_flat_index.cu` | awaiting GPU (`test_cuda_phases`, `exp_streaming`) |
| 4 Caching | LRU, LFU, static, GDSF (cost-aware), Belady reference, prefetching, on real IVF probe traces with measured bandwidth | `python/warpindex/caching.py`, `IVF*.probe_lists` | simulator validated (`test_caching`); traces from campaign 2 (`exp_cache`) |
| 5 Adaptive search | per-query probe counts from the centroid-score gap (`adaptive_ratio`), CPU + GPU | `src/index/ivf_common.hpp` | CPU validated; GPU awaiting (`exp_adaptive`) |
| 6 Filtered / dynamic | 64-label filters (`label_mask`), deletes (tombstones), in every index incl. GPU kernels; concurrent reads in the service | `src/index/labels.hpp`, mask in kernels | CPU validated (`test_filters_persistence`); GPU awaiting (`exp_filter`) |
| 7 Multi-GPU | sharding (exact merge), replication (query split) | `src/distributed/` | CPU validated; GPU: campaign 1 (`multi2/4`) and 2 (`exp_scaling`) |
| 8 Production | Python SDK, save/load (`warpindex.load`), REST service with metrics, RAG demo | `python/warpindex/server.py`, `src/index/persistence.cpp`, `examples/rag_demo.py` | tests in CI (`test_server`, `test_rag_demo`, `test_phases`) |
| 9 Evaluation | ANN-Benchmarks datasets (SIFT1M, GloVe-100, GIST1M), experiment scripts with FAISS baselines | `benchmarks/workloads/datasets.py`, `benchmarks/experiments/` | `--quick` runs in CI; full runs in campaign 2 |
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
