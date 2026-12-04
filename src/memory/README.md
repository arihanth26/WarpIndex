# src/memory — hierarchical memory management (Phase 3, not implemented)

Phase 0 has only a minimal RAII device buffer (`src/cuda/device_buffer.hpp`).
This module is the future home of:

- **Device memory pools**: stream-ordered sub-allocation so per-search workspaces stop calling cudaMalloc/cudaFree.
- **Pinned host staging**: page-locked buffers for truly asynchronous H2D/D2H copies.
- **Tier placement**: GPU, CPU and NVMe placement of index partitions, with an explicit budget per tier.
- **Out-of-core retrieval**: streaming partitions that don't fit on the GPU, overlapping copies with compute.

See `docs/architecture/MEMORY_MANAGEMENT.md` for the planned interfaces. No placeholder code is added until Phase 3 starts.
