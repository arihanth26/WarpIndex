# Profiling framework

Tools and wrappers for profiling on GPU nodes later. **Nothing here has been run
yet.** Profiler timings come from replayed, serialised kernels. They are for
diagnosis, not for reporting as benchmark results.

| Tool | Wrapper | Answers |
|---|---|---|
| CUDA events | built in (`SearchParams::collect_timings`, `--collect_timings` in Python) | Per-phase GPU time: H2D, distance, Top-K, D2H |
| Nsight Systems | `nsys_profile.sh` | Timeline, kernel launch overhead, CPU-GPU synchronisation, PCIe transfer volume and time |
| Nsight Compute | `ncu_profile.sh` | Per-kernel occupancy, SM and DRAM utilisation, memory throughput, warp efficiency, bank conflicts, registers |
| nvidia-smi | `monitor_gpu.sh` | Utilisation, memory, clocks, power and PCIe link over the whole job |
| /proc, `time -v` | `monitor_cpu.sh` | Host memory and load; peak RSS of a command |

## Metrics to collect, and where they come from

| Metric | Source (Nsight Compute unless noted) | Why it matters for WarpIndex |
|---|---|---|
| Achieved occupancy | `sm__warps_active.avg.pct_of_peak_sustained_active` (Occupancy section) | Latency hiding in memory-bound scoring |
| SM utilisation | SpeedOfLight `sm__throughput` | Compute vs memory bound |
| DRAM bandwidth | `dram__throughput.avg.pct_of_peak_sustained_elapsed` | The naive scoring kernel should be bandwidth-bound; this is its roofline |
| Global memory throughput / efficiency | MemoryWorkloadAnalysis (sectors per request, L1/L2 hit rates) | Quantifies the uncoalesced database reads of the Phase 0 kernel |
| Warp execution efficiency | `smsp__thread_inst_executed_per_inst_executed.ratio` (÷32) | Divergence (tail blocks, Top-K) |
| Shared-memory bank conflicts | `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_{ld,st}.sum` | Zero in Phase 0 (no shared memory); key for Phase 1 tiling |
| Register usage | `launch__registers_per_thread` (LaunchStats) | Occupancy limits for fused kernels |
| Kernel launch overhead | Nsight Systems `cuda_api_sum` vs `cuda_gpu_kern_sum` | Many small kernels per tile at small batch sizes |
| CPU-GPU synchronisation | Nsight Systems `cudaStreamSynchronize` time | The Phase 0 search synchronises once per call (or per tile with timings) |
| PCIe transfer volume | Nsight Systems `cuda_gpu_mem_size_sum` | Queries up and results down per batch; pageable copies in Phase 0 |

## Example (on a GPU node, after `scripts/pace/build_cuda.sh`)

```bash
export WARPINDEX_PROFILE_OUT=results/profiles/manual
scripts/profiling/nsys_profile.sh build/cuda-release/benchmarks/warpindex_flat_bench \
    --device cuda:0 --n 1000000 --d 128 --nq 256 --batch 32 --k 10
scripts/profiling/ncu_profile.sh  build/cuda-release/benchmarks/warpindex_flat_bench \
    --device cuda:0 --n 1000000 --d 128 --nq 32 --batch 32 --k 10 --warmup 0 --reps 1
```
