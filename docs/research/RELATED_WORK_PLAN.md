# Related-work plan

A reading and positioning plan, not a literature review. Bibliographic details (venues,
years, versions) must be checked against the primary sources before citing. Entries are
grouped by the WarpIndex phase they inform.

## GPU exact search and Top-K (Phase 1)

- **FAISS GPU** (Johnson, Douze, Jégou, *Billion-scale similarity search with GPUs*): WarpSelect / BlockSelect k-selection, GPU brute-force and IVF. The primary baseline and the main design reference for warp-level selection.
- **NVIDIA RAFT / cuVS**: brute-force kNN, select-k algorithms (including radix-based), IVF-Flat, IVF-PQ, CAGRA. Check what the current cuVS release provides before comparing.
- **GPU top-k selection** papers (e.g. radix- and bucket-based select-k such as *Dr. Top-k* and *RadiK*): to compare with the planned warp-queue design.
- CUTLASS / cuBLAS GEMM formulation of batched L2 / IP scoring: the roofline for tiled scoring.

## Approximate search (Phase 2)

- **Product Quantization** (Jégou, Douze, Schmid) and **IVF** inverted files; OPQ.
- **ScaNN** (anisotropic quantisation): CPU-oriented, but sets the bar for recall–throughput.
- **Graph indexes**: HNSW (Malkov and Yashunin); GPU graph search such as **CAGRA**, **GGNN** and **SONG**.
- Benchmarks: **ANN-Benchmarks** (Aumüller et al.) and the **big-ann-benchmarks** NeurIPS competitions (datasets, filtered and streaming tracks).

## Memory hierarchy and out-of-core (Phases 3–4)

- **DiskANN** / Vamana and **SPANN**: SSD-resident billion-scale ANN, memory–disk co-design.
- GPU out-of-core and unified-memory studies; **GPUDirect Storage**.
- Caching literature (LRU/LFU variants, cost-aware caching, learned prefetching) applied to partition-level placement.

## Adaptive and filtered search (Phases 5–6)

- Learned or adaptive early termination and adaptive `nprobe` work for IVF and graph indexes.
- Filtered ANN: **Filtered-DiskANN**, **ACORN**, and the big-ann-benchmarks filtered track.
- Streaming and fresh updates: **FreshDiskANN** and dynamic graph maintenance.

## Distributed retrieval (Phase 7)

- Multi-GPU sharding in FAISS and cuVS; distributed vector databases (e.g. Milvus) for system design context.

## Method for each entry

Write down: the problem setting, the hardware, the datasets, the baselines, the
recall/latency regime, the claimed gains, and the parts WarpIndex could reproduce. Then a
one-paragraph statement of how WarpIndex differs. Novelty is decided only after this, not
from the target list.
