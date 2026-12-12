# Development status

_Last updated: 2026-12-12. Phase 0 and Phase 1 steps 1–2 GPU-validated. Everything else (Phases 1–10) is written and CPU/CI-tested where possible; GPU validation is campaign 1 (`submit_campaign.sh`) and campaign 2 (`submit_campaign2.sh`). Per-phase detail: [PHASES.md](PHASES.md)._

Labels: **validated** = built and tested here · **unvalidated** = written but not
compiled and/or not executed · **planned** = not written.

## Validation environment

All checks below ran on a CPU-only Linux development machine with no GPU and no CUDA
toolkit: Ubuntu 24.04, GCC 13.3, Clang 18.1, CMake 3.28, Ninja 1.11, Python 3.13, NumPy 2.5,
pytest 9.1. pybind11, scikit-build-core and FAISS were **not** installed, and nothing was
installed for this work.

GitHub Actions CI (run on the pushed commits) adds what this machine could not do: an
**nvcc compile** (CUDA 12.4.1 container, sm_70/80/90, compile and link only, no GPU) and a
**pybind11 wheel build** with the Python tests run against it. All six CI jobs pass.

**GPU validation on PACE ICE (2026-12-12).** The CUDA path was built and tested on real
hardware with `cuda/12.6.1`, Spack GCC 12.3.0 and `python/3.11.9`, partition `ice-gpu`:

| Job | GPU | Arch | Result |
|---|---|---|---|
| 7706972 | V100 | sm_70 | `test_cuda_device_buffer` and `test_cuda_flat_index` passed; pytest 62 passed, 23 skipped (no Python extension in that build) |
| 7706975 | H100 80GB HBM3 | sm_90 | both CUDA tests passed; pytest 62 passed, 23 skipped (same reason) |
| 7706974 | L40S | sm_89 | both CUDA tests passed (not skipped) |
| 7707007 | H100 | sm_90 | with the Python extension: CUDA tests passed; **pytest 84 passed, 1 skipped** (the skip is the CPU-only-build check) |
| 7707008 | H100 | sm_90 | smoke benchmark pipeline: 18/18 records `ok` (NumPy, CPU reference, CUDA via Python); Recall@10 = 1.0 for all |

**Phase 1 step 1 (tiled scoring kernel):** correctness passed on H100 (job 7707155) and V100
(7707156), 94 Python tests passed, bit-identical to the naive kernel. Profiled on H100 (7707157):
scoring kernel 8.06 → 0.587 ms, DRAM 12.1 → 0.516 GB per tile; the CUB sort is now 92% of GPU
time. See docs/experiments/PHASE1_STEP1_PROFILE_H100.md.

**Phase 1 step 2 (bitonic Top-K):** correctness passed on H100 (7707509) and V100 (7707510),
117 Python tests, identical to the CUB sort. Profiled on H100 (7707511): GPU time per 32-query
batch 15.29 ms (step 1) → 2.92 ms, ≈10.4× vs Phase 0 (30.37 ms). See
docs/experiments/PHASE1_STEP2_PROFILE_H100.md.

**Written, awaiting GPU validation** (submitted together by `scripts/pace/submit_campaign.sh`):

| Work | Local evidence | GPU job that validates it |
|---|---|---|
| Phase 1 step 3: fused scoring + Top-K (`topk=fused`, default for k ≤ 64) | Compiles (clang CUDA syntax check, CI nvcc); tests compare it with sort and bitonic | `corr-*` (all GPU types), `profile` |
| Phase 2: IVF-Flat, CPU reference | **validated**: `test_ivf` (6 cases) incl. exact equality at nprobe = nlist and recall ≥ 0.9 on clustered data | — |
| Phase 2: IVF-Flat, GPU (`GpuIvfFlatIndex`) | Compiles; `test_cuda_ivf` (3 cases) and `tests/python/test_ivf.py` | `corr-*`, `bench-ivf` |
| Phase 7: sharded exact index (`device="cuda:0,cuda:1"`) | **validated on CPU**: `test_sharded` (5 cases) | `corr-*` (`test_cuda_sharded`), `multi2`, `multi4` |
| Benchmarks: parameter sweeps, IVF profile, Pareto report, FAISS IVF adapters | `test_benchmarks.py` (incl. sweep, Pareto and end-to-end IVF runner tests) | `bench-std`, `bench-ivf` |

The smoke run checks the pipeline only; its timings are not reported as results.
**No performance results have been published yet** (the standard-profile baseline is pending).

## Component status

| Component | Status | Evidence |
|---|---|---|
| CMake build, presets, options, graceful CUDA/pybind11 failures | validated (CPU) | `cpu-debug` (GCC and Clang, `-Werror`), `cpu-release`, `cpu-asan` build cleanly; `-DWARPINDEX_ENABLE_CUDA=ON` and `-DWARPINDEX_BUILD_PYTHON=ON` stop with actionable messages when the tools are missing |
| Public API, validation, ID registry, vector store | validated | `test_api` (6 cases), `test_cpu_flat_index` (17) |
| CPU reference distances and flat index | validated | `test_distances` (7), `test_cpu_flat_index` (17); clean under ASan + UBSan |
| NumPy reference | validated | `tests/python/test_reference.py` |
| C++ ↔ NumPy oracle cross-validation | validated | CTest `python_cpp_numpy_crosscheck` (16 pytest cases through `warpindex_reference_cli`) |
| C++ example | validated (CPU) | CTest `example_quickstart_cpu` |
| CUDA kernels, CUB Top-K, `GpuFlatIndex`, `DeviceBuffer` | **validated (V100, L40S, H100)** | Correctness against the CPU oracle on PACE V100, L40S and H100 (jobs 7706972, 7706974, 7706975, 7707007); also compiles cleanly with nvcc 12.4 in CI. |
| CUDA tests (`tests/cuda`, 18 cases) | validated | Passed on V100 and H100 (not skipped) |
| pybind11 module, `FlatIndex` wrapper | validated (CPU and CUDA devices) | CI `python-extension`: `pip install .` builds the wheel; 57 passed, 28 skipped (skips: CUDA-only tests, plus the CLI cross-check that CTest runs) |
| Benchmark generators, NumPy baseline, runner, schema, report | validated (plumbing) | `tests/python/test_benchmarks.py` (27 cases, tiny inputs in temporary directories; no performance numbers asserted or kept) |
| C++ benchmark driver | validated (CPU plumbing) | Built in `cpu-release`; emits valid JSON; CUDA request fails cleanly in a CPU build |
| FAISS adapters | **unvalidated** | FAISS not installed |
| PACE SLURM templates | validated | `run_correctness.slurm`, `run_single_gpu.slurm` and `run_profiling.slurm` (after two wrapper fixes) ran successfully on ICE |
| CI workflow | validated | Runs 47429819643 and 47430264598: cpu (gcc), cpu (clang), sanitizers, python-extension, format, cuda-compile all pass |
| Phase 1 step 3, Phase 2 (IVF-Flat), Phase 7 (sharding) | written; see table above | campaign |
| Phases 3–6, 8–10 | planned | — |

## Exact commands run and results

```text
cmake --preset cpu-debug && cmake --build --preset cpu-debug && ctest --preset cpu-debug
    -> 0 warnings (-Werror); 5/5 CTest tests passed
CC=clang CXX=clang++ cmake -S . -B <dir> -G Ninja -DCMAKE_BUILD_TYPE=Debug -DWARPINDEX_WARNINGS_AS_ERRORS=ON; build; ctest
    -> 0 warnings; 5/5 passed
cmake --preset cpu-release && cmake --build --preset cpu-release && ctest --preset cpu-release
    -> 5/5 passed (includes warpindex_flat_bench)
cmake --preset cpu-asan && cmake --build --preset cpu-asan && ctest --preset cpu-asan
    -> 5/5 passed, no sanitizer reports
python3 -m pytest -q tests
    -> 46 passed, 39 skipped (skipped = need the native extension, a GPU, or the ctest-provided CLI)
clang++ -x cuda --cuda-host-only -nocudainc -nocudalib -fsyntax-only (stub headers) src/cuda/*.cu
    -> no errors (host side only)
clang-format --dry-run --Werror (all C++/CUDA sources) -> clean
python3 -m benchmarks.runners.run_benchmark --profile {smoke,standard,large} --dry-run -> plans printed, no data generated
```

## Known limitations

- A100 (sm_80) correctness run is queued, not yet confirmed.
- Diagnostic H100 profile recorded in docs/experiments/PHASE0_PROFILE_H100.md: the scoring kernel is uncoalesced (16.45 sectors/request, 12.1 GB DRAM read per 16-query tile), and the CUB segmented sort runs at 18.75% occupancy.
- PACE's system Python 3.9 has no development headers; the Python extension needs `module load python/3.11.9` (see scripts/pace/README.md).
- GPU Top-K = full segmented sort; the `(tile × n)` workspace limits large `n` (about 3 queries per tile at n = 10⁷ with 512 MiB).
- Naive uncoalesced FP32 kernels; pageable transfers; per-call workspace allocation; one stream per index.
- GPU `add` rebuilds the ID-order map (O(n log n) host + O(n) upload).
- The float64 ground-truth oracle in the runner copies the base to float64 (8·n·d bytes). This makes the 10M × {768, 1536} sweeps of the `large` profile exceed its 200 GiB guard, so they are skipped. A base-chunked oracle is needed before those runs.
- Recall uses ID intersection; exact ties at the k-th position can lower it slightly (documented).
