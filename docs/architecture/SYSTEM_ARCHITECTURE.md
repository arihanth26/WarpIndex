# System architecture

WarpIndex is a native CUDA C++ retrieval engine with a thin Python layer. Phase 0
builds the base the later phases need: one shared contract, two independent
correctness references, a first CUDA path, and infrastructure for measuring.

## Layers

```text
 Python API (python/warpindex)          FlatIndex, reference (NumPy oracle)
        │  pybind11 (src/bindings)       zero-copy results, GIL released
        ▼
 Public C++ API (include/warpindex)     Index, IndexConfig, SearchParams, SearchResult, errors
        │  make_flat_index(config)       backend dispatch on Device
        ├──────────────────────────────┐
        ▼                              ▼
 CPU backend (src/cpu)           CUDA backend (src/cuda)            [unvalidated]
   reference distances (f64)       GpuFlatIndex (pimpl, no CUDA in header)
   CpuFlatIndex (partial_sort)     naive score kernels · CUB segmented-sort Top-K
        │                          DeviceBuffer / CudaStream / CudaEvent (RAII)
        ▼                              │
 Shared index layer (src/index)  ◄─────┘
   validation · IdRegistry · HostVectorStore · type parsing
 Runtime (src/runtime)            version, build/runtime capability queries
```

Future modules have a home but no placeholder code yet: `src/memory` (Phase 3),
`src/distributed` (Phase 7). They are described in their own README files.

## Components

| Path | Responsibility | Status |
|---|---|---|
| `include/warpindex/` | Public, CUDA-free headers: types, config, matrix views, results, `Index` | implemented |
| `src/index/` | Validation, ID registry, host vector store, metric/device parsing, factory | implemented, tested |
| `src/cpu/` | Reference distances (float64 accumulation), `CpuFlatIndex` | implemented, tested |
| `src/cuda/` | Naive FP32 kernels, CUB Top-K, `GpuFlatIndex`, RAII CUDA wrappers | written; host code syntax-checked; **not compiled with nvcc, not run** |
| `src/runtime/` | `version()`, `built_with_cuda()`, `cuda_device_count()` | implemented (CPU path tested) |
| `src/bindings/` | pybind11 module `warpindex._warpindex` | written; **not compiled** (pybind11 unavailable) |
| `python/warpindex/` | `FlatIndex` wrapper, NumPy reference | wrapper untested without the extension; reference tested |
| `benchmarks/` | Workloads, baselines, runner, schema, report, C++ driver | implemented; plumbing tested; no experiments run |
| `scripts/pace`, `scripts/profiling` | Cluster job templates, profiler wrappers | written; syntax-checked only |

## Key design decisions

1. **One contract, several implementations.** Every backend implements the semantics in
   [INDEX_INTERFACE.md](INDEX_INTERFACE.md), including tie-breaking and padding. A
   GPU result can then be checked mechanically, not by eye.
2. **Two independent oracles.** A C++ float64 reference and a separately written NumPy
   float64 reference. They are cross-checked in CTest
   (`tests/integration/test_cpp_numpy_crosscheck.py`), so a bug shared by the CPU and GPU
   code paths would not hide behind a single oracle.
3. **Reference ≠ baseline.** The CPU reference is deliberately simple and slow. Competitive
   CPU numbers come from separate baselines (NumPy BLAS, FAISS), so correctness and
   performance aren't mixed up.
4. **CUDA-free public headers.** `GpuFlatIndex` uses pimpl. The factory, the bindings and the
   tests compile with any C++17 compiler, and a CPU-only build needs no CUDA at all.
5. **Bounded GPU memory.** The Phase 0 GPU path materialises a `(tile × n)` score matrix.
   The tile size is derived from an explicit byte budget (`max_workspace_bytes`), and the
   search fails with `ResourceLimitExceeded` rather than overrunning it.
6. **Deterministic ties on the GPU.** Scores are written in ascending-ID order (rank space)
   and sorted with a *stable* radix sort, which reproduces the CPU tie-break without a
   second sort key.
7. **Exceptions as the error model.** Exceptions map one-to-one to Python exception classes.
   Validation runs on the host before any device work, which gives the strong exception
   guarantee.

## Data flow of a GPU search (Phase 0)

1. Validate queries and `k` on the host.
2. Plan the query tile from the workspace budget.
3. Per tile: H2D copy of the queries, then (cosine only) the query norms, then the score
   kernel writes a `(tile × n)` matrix in ID order, then a CUB segmented sort, then a gather
   of the top `k` with rank → ID mapping and padding, then the D2H copy.
4. Synchronise the stream and return the host `SearchResult`.

Phase 1 replaces step 3's materialise-then-sort with fused, warp-level selection. See
[CUDA_KERNEL_DESIGN.md](CUDA_KERNEL_DESIGN.md).

## Build matrix

| Option | Default | Effect |
|---|---|---|
| `WARPINDEX_ENABLE_CUDA` | OFF | Adds `src/cuda`; fails at configure time with instructions if `nvcc` is missing |
| `WARPINDEX_CUDA_ARCHITECTURES` | `70;80;90` | Used when `CMAKE_CUDA_ARCHITECTURES` is not set |
| `WARPINDEX_BUILD_TESTS` | ON | C++ tests, the reference CLI and the C++/NumPy cross-check |
| `WARPINDEX_BUILD_PYTHON` | OFF | pybind11 module; fails with instructions if pybind11 is missing |
| `WARPINDEX_ENABLE_BENCHMARKS` | OFF | `warpindex_flat_bench` C++ driver |
| `WARPINDEX_WARNINGS_AS_ERRORS` | OFF | ON in the `cpu-debug` preset and in CI |
