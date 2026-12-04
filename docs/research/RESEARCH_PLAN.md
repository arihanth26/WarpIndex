# Research plan

**Goal:** a GPU-native retrieval engine that improves throughput, tail latency, GPU memory
efficiency and multi-GPU scalability at high recall. Each improvement is measured against
strong, fairly configured baselines.

Each phase ends with a gate: correctness against the oracles, a measured comparison with the
previous phase, and an updated [DEVELOPMENT_STATUS.md](../DEVELOPMENT_STATUS.md).
Negative results are recorded, not dropped.

## Phases

### Phase 0: Foundation *(this commit)*
Build system, interfaces, CPU reference, initial CUDA implementation, tests, benchmark
infrastructure. **Exit gate (pending PACE):** the CUDA flat index compiles with `nvcc`,
passes `run_correctness.slurm`, and a smoke benchmark produces a valid result file.

### Phase 1: CUDA kernel optimisation
Coalesced memory access, shared-memory tiling, warp-level reductions, vectorised loads,
custom Top-K algorithms, fused similarity and Top-K, mixed precision, hardware-level
profiling. *Gate:* each change is shown with Nsight metrics, and the result is compared with
FAISS `GpuIndexFlat` and cuVS brute-force at equal precision, batch and `k`.

### Phase 2: Approximate nearest-neighbour search
GPU k-means, IVF-Flat, product quantisation, IVF-PQ, candidate pruning, exact reranking.
*Gate:* recall–QPS Pareto curves against FAISS IVF and cuVS IVF/CAGRA on SIFT1M and GIST1M.

### Phase 3: Hierarchical memory management
GPU memory pools, pinned host memory, asynchronous transfers, GPU/CPU/NVMe placement,
out-of-core retrieval. *Gate:* indexes larger than GPU memory served with a measured
transfer/compute overlap.

### Phase 4: Adaptive caching
Static placement baseline, LRU, LFU, cost-aware caching, query-driven partition
prefetching, workload distribution shifts (Zipfian and time-varying generators already exist).

### Phase 5: Query-adaptive search
Search difficulty estimation, adaptive partition probing (`nprobe`), adaptive candidate
budgets, adaptive precision, recall-aware and latency-aware execution.

### Phase 6: Filtered and dynamic search
GPU metadata filtering, fused filtered retrieval, concurrent updates, dynamic index maintenance.

### Phase 7: Multi-GPU scaling
Index sharding, replication, distributed Top-K merging, CUDA peer-to-peer, topology-aware
execution, strong and weak scaling.

### Phase 8: Production integration
Python SDK, REST API, concurrent request execution, index persistence, monitoring,
end-to-end RAG demonstration.

### Phase 9: Comprehensive evaluation
Competitive GPU baselines, realistic workloads, hardware profiling, ablations,
accuracy–performance trade-offs, reproducible HTML reports.

### Phase 10: Research publication
Literature review, novelty assessment, experimental validation, manuscript, artifact release.

## Research targets (aspirational; **none of these has been achieved**)

| Target | Compared against | Phase |
|---|---|---|
| 5–20× throughput | optimised CPU retrieval (FAISS CPU, multithreaded) | 1 |
| 10–30% throughput improvement where feasible | competitive GPU baselines (FAISS GPU, cuVS) | 1–2 |
| 15–30% lower P99 latency | static GPU indexing | 4–5 |
| 30–50% lower GPU memory footprint at comparable recall | static, fully resident indexes | 3–4 |
| ≥ 95% Recall@10 | exact float64 ground truth | 2+ |
| ≥ 80% scaling efficiency on 4 GPUs | 1 GPU, same workload | 7 |
| 100 M vectors | — | 3, 7 |
| 1 B vectors (stretch, hardware-dependent) | — | 3, 7 |

Baselines will not be weakened to meet these targets. Baselines get their documented best
settings, and a target that is missed is reported as missed, with an analysis of why.

## Novelty hypotheses to test

See [HYPOTHESES.md](HYPOTHESES.md). The likely publishable ideas are in Phases 3–5
(cost-aware tiering combined with query-adaptive budgets), not in the Phase 1 kernels,
where mature libraries are already strong. A literature check
([RELATED_WORK_PLAN.md](RELATED_WORK_PLAN.md)) comes before any novelty claim.
