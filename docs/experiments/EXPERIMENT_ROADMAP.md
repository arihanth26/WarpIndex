# Experiment roadmap

Each experiment lists its prerequisite. Nothing on this list has been run.

| ID | Experiment | Prerequisite | Output |
|---|---|---|---|
| E0.1 | **GPU correctness**: `run_correctness.slurm` on each GPU type to be used | nvcc build on PACE | Pass/fail logs, environment capture |
| E0.2 | **Smoke benchmark**: `run_single_gpu.slurm` with `WARPINDEX_PROFILE=smoke` | E0.1 | First valid result file; report renders |
| E0.3 | **Phase 0 baseline**: `standard` profile with `warpindex-flat-cuda`, `numpy-flat` and (if installed) FAISS CPU/GPU | E0.2 | Baseline numbers that Phase 1 is compared against |
| E0.4 | **Phase 0 profile**: nsys + ncu on n = 10⁶, d = 128, batch 32, k = 10. **Done on H100** ([results](PHASE0_PROFILE_H100.md)) | E0.1 | H0 partly supported |
| E1.1 | **Tiled scoring kernel vs naive**: done on H100 ([results](PHASE1_STEP1_PROFILE_H100.md)) | E0.4 | H1 supported: 13.7× kernel, ≈2× total GPU time |
| E1.2 | **Bitonic chunk Top-K vs CUB sort**: done on H100 ([results](PHASE1_STEP2_PROFILE_H100.md)) | E1.1 | Top-K ≈6×; total ≈10.4× vs Phase 0 |
| E1.x | Further ablations: fused scoring + select, vectorisation, mixed precision (one change at a time) | E1.2 | Per-change speed-ups with Nsight evidence (H2) |
| E1.y | Comparison with FAISS GPU Flat and cuVS brute-force at equal settings | E1.x | Exact-search positioning |
| E2.x | IVF-Flat / IVF-PQ recall–QPS curves on SIFT1M and GIST1M vs FAISS and cuVS | Phase 2 code, dataset loaders | Pareto curves |
| E3.x | Out-of-core: index size 1–8× GPU memory; transfer/compute overlap | Phase 3 code | QPS and P99 vs memory budget |
| E4.x | Cache policies under Zipf α ∈ {0.6, 0.9, 1.1, 1.4} and time-varying shifts | Phase 4 code | Hit rate, P99, GPU bytes (H3, H4) |
| E5.x | Adaptive nprobe / budgets | Phase 5 code | Recall vs cost (H5) |
| E6.x | Filter selectivity sweeps (0.1%–100%) | Phase 6 code | QPS and recall vs selectivity |
| E7.x | 1→2→4 GPU strong and weak scaling | Phase 7 code, multi-GPU allocation | Scaling efficiency (H6) |

Exact commands for E0.1–E0.4 are in [PHASE0_HANDOFF.md](../PHASE0_HANDOFF.md).
