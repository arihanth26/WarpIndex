# WarpIndex

**A GPU-native vector search and retrieval engine, written in CUDA C++.**

WarpIndex is a research-oriented retrieval engine for exact and approximate nearest-neighbour
search over embedding vectors. The long-term goal is to improve throughput, tail latency, GPU
memory efficiency and multi-GPU scalability at high recall. To get there it plans native CUDA
kernels, fused similarity + Top-K selection, IVF indexing, a GPU/CPU/NVMe memory hierarchy,
adaptive caching and query-adaptive search budgets.

> **Project status: Phase 0 (foundation), GPU-validated.** The CPU path, the Python
> extension and the CUDA flat index pass their correctness tests, including on NVIDIA V100
> L40S and H100 GPUs on Georgia Tech's PACE ICE cluster. **No performance results are published
> yet**: the baseline benchmark is in progress. **No performance results exist yet**, and none are
> claimed here. See [docs/DEVELOPMENT_STATUS.md](docs/DEVELOPMENT_STATUS.md).

## Why

Vector retrieval sits on the critical path of RAG, recommendation and semantic search.
GPU libraries such as FAISS and NVIDIA cuVS are strong at fixed, fully GPU-resident
workloads. Real deployments add pressure they handle less directly: indexes larger than GPU
memory, skewed and shifting query distributions, per-query difficulty, metadata filters, and
several GPUs. WarpIndex is built to study these trade-offs from the kernel level up, with
measurement infrastructure that treats correctness, reproducibility and fair baselines as
requirements.

## Architecture

```text
Python  warpindex.FlatIndex ─ pybind11 ─┐
C++     Index / IndexConfig / SearchParams / SearchResult (CUDA-free public headers)
        make_flat_index(device) ──► CpuFlatIndex   (float64 reference, oracle)
                                └─► GpuFlatIndex   (naive FP32 kernels + CUB Top-K)   [validated: V100, L40S, H100]
        shared: validation · ID registry · vector store · RAII CUDA buffers/streams/events
Bench   synthetic workloads · baselines (NumPy, FAISS*) · runner · JSON/CSV schema · HTML report
Ops     PACE ICE SLURM templates · Nsight Systems/Compute wrappers · GPU/CPU monitors
```

Details: [System architecture](docs/architecture/SYSTEM_ARCHITECTURE.md) ·
[Index contract](docs/architecture/INDEX_INTERFACE.md) ·
[CUDA kernel design](docs/architecture/CUDA_KERNEL_DESIGN.md) ·
[Memory management](docs/architecture/MEMORY_MANAGEMENT.md)

## Current implementation status

All ten phases have code; see **[docs/PHASES.md](docs/PHASES.md)** for what each phase contains, how to run it and
what validates it. Summary:

| Area | Status |
|---|---|
| Build, API, CPU/NumPy oracles, CUDA flat index (tiled, bitonic + pruned, fused, cuBLAS GEMM / TF32) | ✅ validated on V100, A100, L40S, H100 |
| IVF-Flat (in-scan top-k, FP16 lists), IVF-PQ with GPU re-ranking, adaptive probing, label filters, filter-aware probing, deletes | ✅ validated on GPU |
| Out-of-core streaming (pinned RAM / file tiers), paged GPU list cache, multi-GPU sharding + replication | ✅ validated on GPU |
| Cache-policy study (LRU/LFU/static/GDSF/Belady + prefetch) | ✅ real SIFT1M probe traces |
| Save/load, REST service with metrics, RAG demo, Python SDK | ✅ tested in CI and on a PACE GPU |
| ANN-Benchmarks datasets, experiment suite with FAISS baselines, paper | ✅ seven PACE campaigns, results in `results/published/` |

Measured on PACE ICE (details, hardware and caveats in
[docs/experiments/RESULTS_2026-12.md](docs/experiments/RESULTS_2026-12.md)):

* **Against FAISS GPU 1.14.1 on the same A100, equal recall (SIFT1M, batch 256):** IVF-Flat 147k QPS at
  recall@10 0.915 vs 250k for FAISS (1.7x behind; 5.9x before Phase 11), 92k vs 140k at 0.966 (1.5x); exact search
  29.5k QPS with `distance_kernel="gemm"` (= FAISS) and 45.8k with `"gemm_tf32"` (1.55x FAISS; recall 1.000 on SIFT1M,
  0.979 on a clustered synthetic set).
* Exact search kernels: 30.2 → 2.9 ms GPU time per 32-query batch at 1M × 128 on H100 (10.3× over Phase 0);
  a per-query running bound in the top-k selection gives another 2.7× with the tiled kernel (A100, same run).
* IVF-PQ: GPU re-ranking lifts recall from 0.721 to 0.968 at 3.1× the speed of host re-ranking (H100).
* Filters: in-scan prefiltering is exact at constant cost; filter-aware probing doubles IVF recall for a 0.1% label
  (0.393 → 0.784).
* Out-of-core: streaming 32M vectors from pinned RAM keeps 93% of resident throughput (H100).
* Multi-GPU: 3.44–3.94× on 4 H100s, 3.90× on 4 L40S; merging shard results costs 0.1% of a batch.
* Negative results kept: adaptive probing did not beat fixed probing; the GPU list cache extends capacity, not speed
  (about 10% of resident QPS at 40% capacity).

## Quick start (CPU)

```bash
# C++ library + tests (no CUDA required)
cmake --preset cpu-debug
cmake --build --preset cpu-debug
ctest --preset cpu-debug

# Python package (builds the extension with scikit-build-core + pybind11)
pip install .
```

```python
import numpy as np
import warpindex

vectors = np.random.rand(10000, 128).astype(np.float32)
queries = np.random.rand(32, 128).astype(np.float32)

index = warpindex.FlatIndex(dimension=128, metric="l2", device="cpu")
index.add(vectors)
distances, ids = index.search(queries, k=10)   # (32, 10) float32, (32, 10) int64
```

GPU (after a CUDA build: `pip install . -C cmake.define.WARPINDEX_ENABLE_CUDA=ON -C cmake.define.CMAKE_CUDA_ARCHITECTURES=80`):

```python
index = warpindex.FlatIndex(dimension=128, metric="l2", device="cuda:0")
```

Search semantics: `l2` returns squared distances in ascending order; `inner_product` and
`cosine` return similarities in descending order. Equal scores are ordered by ascending ID.
If `k` exceeds the index size, the extra slots are padded with `(±inf, -1)`.

## Technology stack

C++17 · CUDA (≥ 11.0) with CUB · CMake ≥ 3.21 · pybind11 / scikit-build-core · NumPy ·
pytest · Nsight Systems / Nsight Compute · SLURM (Georgia Tech PACE ICE). FAISS, cuVS and
HNSWlib are optional comparison baselines only. The core retrieval path does not depend on them.

## Benchmarking strategy

- Explicit **smoke / standard / large** profiles, never the full Cartesian product.
  Memory checks run before any data is generated.
- Four separate timing classes: **kernel-only** and **GPU-resident** (CUDA events),
  **H2D/D2H transfers** (CUDA events), and **end-to-end** latency (host wall clock),
  with P50/P90/P95/P99.
- **Recall@k** against a float64 exact oracle. Baselines get equal data, precision, batch
  size, `k` and hardware. Missing baselines are reported as unavailable, never substituted.
- Structured **JSON + CSV** records with git commit, hardware and software provenance, and an
  **HTML report** that states plainly when no measurements exist.

See [methodology](docs/experiments/BENCHMARK_METHODOLOGY.md),
[metric definitions](docs/experiments/METRIC_DEFINITIONS.md) and the
[baseline matrix](docs/experiments/BASELINE_MATRIX.md).

```bash
python -m benchmarks.runners.run_benchmark --profile standard --dry-run   # plan only
```

## Performance targets (aspirational, not achieved)

| Target | Against |
|---|---|
| 5–20× throughput | optimised CPU retrieval |
| 10–30% throughput where feasible | competitive GPU baselines |
| 15–30% lower P99 latency | static GPU indexing |
| 30–50% lower GPU memory at comparable recall | fully resident indexes |
| ≥ 95% Recall@10; ≥ 80% 4-GPU scaling efficiency; 100M vectors (1B stretch) | — |

Baselines will not be weakened to meet these targets, and missed targets will be reported.

## Development phases

| Phase | Focus |
|---|---|
| 0 | Foundation: build, interfaces, CPU reference, initial CUDA, tests, benchmark infrastructure ✅ |
| **1** | ***(steps 1–2 measured: ≈10× GPU time vs Phase 0 on H100; fused Top-K + FP16 written)*** CUDA kernel optimisation: coalescing, tiling, warp reductions, vectorised loads, custom and fused Top-K, mixed precision, profiling |
| **2** | ***(IVF-Flat + IVF-PQ written; CPU references tested)*** Approximate search: GPU k-means, IVF-Flat, PQ, IVF-PQ, pruning, exact reranking |
| **3** | ***(streaming RAM/NVMe written)*** Hierarchical memory: pools, pinned memory, async transfers, GPU/CPU/NVMe placement, out-of-core |
| **4** | ***(policy study written)*** Adaptive caching: static/LRU/LFU baselines, cost-aware caching, prefetching, distribution shift |
| **5** | ***(adaptive nprobe written)*** Query-adaptive search: difficulty estimation, adaptive probing, budgets and precision |
| **6** | ***(labels + deletes written)*** Filtered and dynamic search: GPU metadata filters, fused filtering, concurrent updates |
| **7** | ***(sharding + replication written)*** Multi-GPU: sharding, replication, distributed Top-K, P2P, topology-aware execution |
| **8** | ***(SDK, persistence, REST, RAG demo written)*** Production: Python SDK, REST API, concurrency, persistence, monitoring, RAG demo |
| **9** | ***(datasets + experiment suite written)*** Comprehensive evaluation: baselines, real workloads, profiling, ablations, reports |
| **10** | ***(manuscript skeleton + figure tooling)*** Research publication: literature review, novelty assessment, manuscript, artifact |

Full plan: [docs/research/RESEARCH_PLAN.md](docs/research/RESEARCH_PLAN.md) ·
[hypotheses](docs/research/HYPOTHESES.md) · [related-work plan](docs/research/RELATED_WORK_PLAN.md)

## Repository structure

```text
include/warpindex/   public C++ API (CUDA-free headers)
src/cpu/             reference distances, CPU flat index
src/cuda/            kernels, CUB Top-K, GPU flat index, RAII CUDA wrappers   [validated: V100, L40S, H100]
src/index/           validation, ID registry, vector store, factory
src/runtime/         version / capability queries
src/bindings/        pybind11 module
src/memory/, src/distributed/   future phases (README only)
python/warpindex/    Python package: FlatIndex, NumPy reference
benchmarks/          workloads, baselines, runners, configs, reporting
tests/               cpp/, cuda/, python/, integration/
scripts/             pace/ (SLURM templates), profiling/, environment/
docs/                architecture/, research/, experiments/, status and handoff
datasets/, results/  git-ignored data and outputs (README only)
```

## Known limitations (Phase 0)

- The GPU Top-K fully sorts each query's scores (CUB segmented radix sort). It materialises
  a `(tile × n)` score matrix, so large `n` forces small query tiles.
- The GPU kernels are deliberately naive: uncoalesced database reads, no tiling, FP32 only.
- Each `add` to the GPU index rebuilds an ID-order map on the host (O(n log n)).
- One CUDA stream per index: concurrent searches on one GPU index are not supported.
- Pageable host transfers; no memory pool; single GPU only.
- Up to 2³¹−1 vectors per GPU index.

## Publication possibilities

The likely contribution lies in the system-level phases: cost-aware GPU/CPU/NVMe tiering
combined with adaptive caching and query-adaptive budgets, evaluated against strong GPU
baselines. Whether this is novel will be decided after the related-work review in Phase 10.
It is not assumed.

## License

MIT. See [LICENSE](LICENSE).
