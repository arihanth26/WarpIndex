# Baseline matrix

| Baseline | Adapter | Kind | Device | Phase 0 status | Notes |
|---|---|---|---|---|---|
| NumPy exact | `benchmarks/baselines/numpy_flat.py` | exact | CPU | **implemented, tested** | float32 BLAS; ties are resolved exactly |
| WarpIndex CPU reference | `warpindex_backend.py` | exact | CPU | implemented; Python path needs the extension | Correctness oracle, **not** a competitive baseline |
| WarpIndex CUDA flat | `warpindex_backend.py` | exact | GPU | **unvalidated** | Phase 0 naive kernels |
| FAISS CPU Flat | `faiss_flat.py` | exact | CPU | written, not run (FAISS not installed) | `IndexFlatL2` / `IndexFlatIP`; cosine through normalised IP |
| FAISS GPU Flat | `faiss_flat.py` | exact | GPU | written, not run | `index_cpu_to_gpu` |
| FAISS IVF-Flat | — | approximate | CPU/GPU | planned (Phase 2) | registry entry raises `BaselineUnavailable` |
| FAISS IVF-PQ | — | approximate | CPU/GPU | planned (Phase 2) | |
| NVIDIA cuVS | — | exact / approximate | GPU | planned (Phase 1–2) | brute-force, IVF-Flat, IVF-PQ, CAGRA |
| HNSWlib | — | approximate | CPU | planned (Phase 2) | |

All external dependencies are optional. `baselines.create()` raises `BaselineUnavailable`,
and the runner records it. No adapter falls back to another implementation.

## Keeping comparisons equivalent

| Dimension | Rule |
|---|---|
| Retrieval quality | Exact baselines must reach Recall@k ≈ 1.0 against the float64 oracle. Approximate baselines are compared on recall–QPS Pareto curves, or at matched recall (e.g. QPS at Recall@10 ≥ 0.95), never at matched parameters. |
| Metric semantics | L2 = squared distance for everyone. Cosine = IP on normalised vectors for FAISS, with the same zero-vector convention. Scores are compared after mapping to the WarpIndex contract. |
| Precision | Compare FP32 with FP32. Mixed-precision results (Phase 1) are reported separately, with their recall. |
| Batch size and k | Identical per comparison point. Every backend sees the same batches. |
| Data residency | State whether queries start on the host (end-to-end) or on the device (GPU-resident). Phase 0 WarpIndex always starts from host queries; FAISS GPU likewise when it is given NumPy inputs. |
| Hardware and software | Same node type, GPU model, driver, CUDA and CPU thread count; recorded in every record. |
| Tuning | Each baseline uses its documented best settings for the scenario (e.g. FAISS GPU temp memory, cuVS select-k algorithm). Tuning effort and settings are recorded. |
| Warm-up and repetitions | Same profile settings for all backends. |
