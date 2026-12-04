# Phase 0 handoff: next session plan

**Goal of the next session:** establish a **verified GPU baseline** on PACE ICE before any
kernel optimisation. Don't start Phase 1 until steps 1–4 pass on the same commit.

Placeholders `<...>` must be filled in with values checked on PACE (see
[scripts/pace/README.md](../scripts/pace/README.md#things-to-verify-on-pace-before-the-first-job)).
None of these commands has been run yet.

## Step 1: get the code onto PACE and build CPU-only (login node)

```bash
# On the GT VPN
ssh <gt-username>@<pace-ice-login-host>
git clone https://github.com/arihanth26/WarpIndex.git && cd WarpIndex
export WARPINDEX_CUDA_MODULE=<cuda-module>          # from: module avail cuda
source scripts/pace/setup_environment.sh             # venv + numpy/pyyaml/pytest/pybind11
scripts/environment/check_environment.sh
cmake --preset cpu-debug && cmake --build --preset cpu-debug && ctest --preset cpu-debug
```
**Expected:** 5/5 CTest tests pass, as in the development environment.

## Step 2: first nvcc compile (login node; compiling runs no GPU code)

```bash
WARPINDEX_CUDA_ARCH=<SM> scripts/pace/build_cuda.sh     # e.g. 80 for A100, 90 for H100
```
Fix compile errors in `src/cuda/*` and `src/bindings/python_module.cpp`. These are the
first real compiles of that code. Likely spots: CUB API details in `topk.cu` (argument types
for `DeviceSegmentedRadixSort` in your CUDA version), `std::max` initializer lists in device
translation units, pybind11 exception registration.

## Step 3: GPU correctness (compute node)

```bash
sbatch -A <ACCOUNT> -p <PARTITION> --gres=gpu:<GPU_TYPE>:1 --cpus-per-task=<CPUS> \
       --mem=<MEM> --time=00:30:00 \
       --export=ALL,WARPINDEX_CUDA_MODULE=<cuda-module>,WARPINDEX_CUDA_ARCH=<SM> \
       scripts/pace/run_correctness.slurm
# afterwards:
cat results/pace/warpindex-correctness-<jobid>/job.log
less results/pace/warpindex-correctness-<jobid>/ctest_cuda.log
```
**Pass criteria:** `test_cuda_device_buffer` and `test_cuda_flat_index` pass and are **not
skipped**. Pytest `-m cuda` tests pass. The environment capture shows the expected GPU.

If something fails:
- **Mismatched IDs beyond the tolerance:** suspect the rank map or the tie-break first.
- **Wrong padding:** check the gather kernel.
- **`ResourceLimitExceeded` in small tests:** the CUB temp size is larger than estimated; revisit `plan_tile`.
- **Sticky CUDA errors:** rerun the single test binary under `compute-sanitizer`.

Useful interactive alternative:
`salloc ... --gres=gpu:<GPU_TYPE>:1`, then
`compute-sanitizer build/cuda-release/tests/test_cuda_flat_index`.

## Step 4: smoke benchmark, then the Phase 0 baseline

```bash
sbatch ... --export=ALL,WARPINDEX_CUDA_MODULE=<cuda-module>,WARPINDEX_PROFILE=smoke scripts/pace/run_single_gpu.slurm
# check report.html, then:
sbatch ... --time=<longer> --export=ALL,WARPINDEX_CUDA_MODULE=<cuda-module>,WARPINDEX_PROFILE=standard \
       scripts/pace/run_single_gpu.slurm
```
Optional: `pip install faiss-gpu` or a FAISS conda environment, if the cluster policy allows,
to add the FAISS baselines. Without it they are recorded as unavailable.

## Step 5: profile the baseline

```bash
sbatch ... --export=ALL,WARPINDEX_CUDA_MODULE=<cuda-module> scripts/pace/run_profiling.slurm
```
Use the results to confirm or refute H0 (bandwidth-bound scoring, sort-dominated Top-K)
before choosing the first Phase 1 change.

## Then: Phase 1 entry criteria

- Steps 3 and 4 pass on a tagged commit (e.g. `v0.1.0-gpu-baseline`).
- Baseline result files are stored (`results/published/phase0/` with their run metadata).
- `docs/DEVELOPMENT_STATUS.md` is updated: CUDA components move to **validated**.
- First optimisation picked from the evidence (likely tiled scoring or warp Top-K; see
  [CUDA_KERNEL_DESIGN.md](architecture/CUDA_KERNEL_DESIGN.md#replacement-roadmap-phase-1)).
