# Metric definitions

Every field of a benchmark record (`benchmarks/runners/schema.py`, schema version 1) is
defined here.

## Throughput and latency

| Metric | Definition |
|---|---|
| **QPS** | Total measured queries ÷ wall-clock time of the measured loop (after warm-up). Measured with `time.perf_counter_ns` (Python runner) or `std::chrono::steady_clock` (C++ driver). |
| **Latency P50/P90/P95/P99** | Percentiles (linear interpolation) of per-batch end-to-end latency: from entering `search()` to results being in host memory, including validation, H2D, compute, D2H and synchronisation. With batch size `B`, this is the latency of a `B`-query request, not of one query. |
| **Latency mean** | Arithmetic mean of the same samples. |

At least 100 samples per configuration are recommended for P99. The runner records the
sample count as `num_queries / batch_size`. P99 from fewer than 100 samples must be
labelled as such in reports.

## GPU phase timings (CUDA events)

Collected in a separate pass with `collect_timings=True`. Events are recorded on the index
stream around each phase and summed over query tiles. Values are per batch (mean over batches).

| Metric | Phases included |
|---|---|
| `kernel_ms` | distance / similarity kernel(s), including the cosine query-norm kernel |
| `gpu_resident_ms` | `kernel_ms` + Top-K (segment init, CUB sort, gather): all on-device work |
| `h2d_ms` | query upload |
| `d2h_ms` | score and ID download |

The four timing classes are therefore: (1) kernel-only = `kernel_ms`; (2) GPU-resident
search = `gpu_resident_ms`; (3) transfers = `h2d_ms + d2h_ms`; (4) end-to-end =
`latency_*_ms`. End-to-end is larger than (2) + (3) because of host validation, allocation,
launch and synchronisation overhead. That difference is itself worth reporting.

## Quality

**Recall@k** = mean over evaluated queries of |R_q ∩ G_q| / |G_q|. R_q is the set of
returned IDs (excluding −1 padding). G_q is the exact top-k from the float64 oracle
(`run_benchmark.ground_truth`, which the tests check against `warpindex.reference`).
Evaluated on the first `limits.recall_queries` queries.

Ties: when several vectors share the k-th score, any of them is a correct answer, but
ID-intersection recall can count a valid tie as a miss. Exact backends can therefore show
recall slightly below 1.0 on data with many duplicates. The synthetic generators avoid exact
duplicates unless similarity = 1.

## Memory

| Metric | Definition |
|---|---|
| `gpu_memory_bytes` | Persistent device bytes owned by the index (`IndexStats::device_bytes`), excluding transient search workspace (bounded by `max_workspace_bytes`) and the CUDA context |
| `cpu_memory_bytes` | Persistent host bytes owned by the index (approximate for hash sets) |
| `peak_rss_bytes` | Process peak RSS (`getrusage`) when the record is written; cumulative over the run |
| Node-level GPU memory | From `scripts/profiling/monitor_gpu.sh` (nvidia-smi), including context and workspace |

## Build

`index_build_s`: wall-clock time of `build()` / `add()`, including H2D upload for GPU indexes.

## Numerical tolerances

Unit roundoff u = 2⁻²⁴ ≈ 5.96 × 10⁻⁸ (FP32).

| Comparison | Tolerance | Justification |
|---|---|---|
| CPU reference vs hand-computed values | rel 1e-6 | Float64 accumulation, one rounding to FP32 (≤ 0.5 ulp ≈ 6e-8 relative); 1e-6 leaves margin |
| CPU reference vs long-double sums (d up to 4099) | abs 1e-6 + rel 1e-6 | Float64 accumulation error ≈ d·2⁻⁵³ ≪ FP32 rounding |
| C++ reference vs NumPy reference | rtol 1e-6, atol 1e-6; IDs equal except at confirmed near-ties | Both float64; different summation order can change the FP32 rounding by 1 ulp |
| CUDA (FP32 FMA) vs CPU/NumPy reference | \|Δ\| ≤ 2·(d+2)·u·S + 1e-6 | Standard bound for recursive summation: \|error\| ≤ γ_d·Σ\|terms\| with γ_d ≈ d·u. The factor 2 and the +2 cover the norm and division error (cosine) and the reference's own rounding. S = Σ(qᵢ−xᵢ)² (L2), Σ\|qᵢxᵢ\| (IP), Σ\|qᵢxᵢ\|/(‖q‖‖x‖)+1 (cosine) |
| CUDA IDs vs reference IDs | equal, or the reference score of the GPU's ID is within the tolerance above of the reference score at that rank | FP32 rounding may reorder true near-ties; any other mismatch is a bug |
| NumPy float32 BLAS baseline vs reference | rtol 1e-4, atol 1e-3; recall ≥ 0.99 | The expansion ‖q‖² − 2q·x + ‖x‖² cancels catastrophically for near neighbours; the baseline is a speed reference, not an oracle |

These bounds are worst-case style and deliberately loose. Phase 1 kernels that change the
summation order (tiling, tree reductions, mixed precision) must re-derive their bound and
update this table.
