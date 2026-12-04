# Index interface and search contract

Every backend follows this contract: the C++ CPU reference (`CpuFlatIndex`), the
CUDA flat index (`cuda::GpuFlatIndex`), the NumPy reference (`warpindex.reference`)
and every benchmark adapter. Tests compare backends against it.

## Types

| Concept | C++ | Python |
|---|---|---|
| Vector ID | `idx_t` = `int64_t`. Valid IDs are `0 … INT64_MAX`; `kInvalidId = -1` marks padding | `numpy.int64` |
| Vectors / queries | `MatrixView{const float* data, rows, cols}`: row-major, C-contiguous, FP32, non-owning | 2-D array, converted to C-contiguous `float32` (copied only if needed) |
| Metric | `Metric::{kL2, kInnerProduct, kCosine}` | `"l2"`, `"inner_product"` / `"ip"`, `"cosine"` |
| Device | `Device{kCpu|kCuda, ordinal}`, parsed from `"cpu"`, `"cuda"`, `"cuda:N"` | `device="cpu"` / `"cuda:0"` |
| Index config | `IndexConfig{dimension, metric, device, max_workspace_bytes, cuda_block_size}` | constructor arguments |
| Search config | `SearchParams{k, collect_timings}` | `search(queries, k, collect_timings=False)` |
| Result | `SearchResult{num_queries, k, scores, ids, timings}`, row-major `nq × k` | `(scores, ids)`, both `(nq, k)` |
| Statistics | `IndexStats{ntotal, dimension, metric, device, host_bytes, device_bytes}` | `index.stats()` dict |
| Backend | abstract `Index`; `make_flat_index(config)` picks the implementation | `FlatIndex` |

## Scores and ordering

| Metric | Score | Better | Row order |
|---|---|---|---|
| `l2` | squared Euclidean distance Σ(qᵢ−xᵢ)² (no square root) | lower | ascending |
| `inner_product` | Σ qᵢxᵢ | higher | descending |
| `cosine` | Σ qᵢxᵢ / (‖q‖‖x‖) | higher | descending |

- **Tie-break:** equal FP32 scores are ordered by ascending ID. This is independent of
  insertion order. `-0.0` and `+0.0` count as equal. This makes results deterministic
  across runs, batch sizes and backends, up to the floating-point differences described below.
- **Top-K:** row *q* holds the best `min(k, ntotal)` neighbours of query *q*, best first.
- **`k > ntotal`:** the remaining slots hold `(worst_score, -1)`, where `worst_score` is
  `+inf` for L2 and `-inf` for the similarity metrics. The output shape is always `nq × k`.
- **Empty index:** searching is not an error. Every slot is padding.
- **Zero queries:** returns an empty `0 × k` result.

## Validation (all backends throw `InvalidArgument` / Python `ValueError`)

| Condition | Behaviour |
|---|---|
| `dimension == 0` | rejected at construction |
| `vectors.cols` or `queries.cols` ≠ index dimension | rejected |
| Any NaN or ±Inf in vectors or queries | rejected; the message names the row and column |
| `k < 1` | rejected |
| ID < 0 | rejected (`-1` is reserved) |
| Duplicate ID within one `add_with_ids` call, or one already stored | rejected |
| Number of IDs ≠ number of vectors | rejected |
| Zero-norm vector with cosine | **allowed**: cosine is defined as `0.0`, never NaN |
| Duplicate vectors | allowed; tie-break by ID |

A rejected call leaves the index unchanged (strong exception guarantee).

**Automatic IDs:** `add()` without IDs assigns consecutive IDs starting at
`max(stored ID) + 1`, or at 0 for an empty index. `reset()` clears vectors and IDs.

## Numerical precision

Inputs and outputs are FP32 in Phase 0.

- The **CPU reference** and the **NumPy reference** accumulate in float64 and round once to
  FP32. Their scores agree to about 1 ulp. They can differ only because NumPy sums in a
  different order.
- The **CUDA kernels** accumulate sequentially in FP32 with FMA. They can differ from the
  references by the bound in [METRIC_DEFINITIONS.md](../experiments/METRIC_DEFINITIONS.md#numerical-tolerances).
  Two neighbours whose exact scores are within that bound may therefore swap positions.
  Tests accept such swaps only when the oracle confirms a near-tie.
- Non-finite inputs are rejected, but finite inputs can still overflow (for example
  ‖x‖² > FLT_MAX). In that case scores become `inf`, which is valid but no longer
  meaningful. Normalise extreme inputs before indexing.

## Errors

| C++ | Python | When |
|---|---|---|
| `InvalidArgument` | `ValueError` (`InvalidArgumentError`) | bad input |
| `NotSupported` | `RuntimeError` (`NotSupportedError`) | e.g. `cuda:0` in a CPU-only build |
| `ResourceLimitExceeded` | `RuntimeError` (`ResourceLimitError`) | the search workspace budget is too small for even one query |
| `CudaError` | `RuntimeError` (`CudaError`) | a CUDA call failed; the message names the call and the error |

## Thread safety and ownership

- An index owns its storage through RAII: `std::vector` on the host and `DeviceBuffer` on the GPU.
  Views passed to `add` and `search` are only read during the call. Nothing is retained.
- Concurrent `const` calls are safe on the CPU backend. On the CUDA backend, `search` uses
  the index's single stream, so concurrent searches on one GPU index are **not** safe.
  Mutating calls (`add`, `add_with_ids`, `reset`) always need exclusive access.
- The Python bindings release the GIL while the index computes. The same rules then apply
  across Python threads.
