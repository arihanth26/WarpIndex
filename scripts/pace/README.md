# PACE ICE integration templates

These scripts prepare WarpIndex GPU validation, benchmarking and profiling on
Georgia Tech's PACE ICE cluster. They are **templates**:

- None of them submits a job, authenticates, or connects to the VPN.
- They contain **no** account names, partitions, GPU types, module versions or
  resource sizes. Those must be checked on the cluster and passed in at
  submission time. Every value marked `<...>` below is a placeholder.
- They have **not been run yet**. Treat the first PACE session as the time to
  debug them.

| File | Purpose |
|---|---|
| `common.sh` | Shared helpers: result directories, logging, environment capture (sourced) |
| `setup_environment.sh` | Loads modules you name, creates/activates a venv, installs small Python deps (sourced) |
| `build_cuda.sh` | Configures and builds with CUDA, tests, benchmarks and the Python extension |
| `run_correctness.slurm` | CPU + CUDA test suites; GPU results checked against the CPU and NumPy references |
| `run_single_gpu.slurm` | Benchmark profile on one GPU, then the HTML report |
| `run_multi_gpu.slurm` | Phase 0: topology capture plus per-GPU correctness checks only (no multi-GPU retrieval yet) |
| `run_profiling.slurm` | Nsight Systems + Nsight Compute on the C++ benchmark driver, plus GPU/CPU monitors |

## Verified on PACE ICE (2026-12-12)

| Setting | Value that worked |
|---|---|
| Partition | `ice-gpu` (no `-A` needed for the student account used) |
| GPU `--gres` names | `v100`, `a100`, `a40`, `l40s`, `rtx_6000`, `h100`, `h200` (`mi210` and `r9700` are AMD and not usable) |
| CUDA module | `cuda/12.6.1` (supports sm_70 to sm_90; avoid `cuda/13.x` for V100) |
| Python | `python/3.11.9` module (system Python 3.9 lacks `Python.h`); set `WARPINDEX_EXTRA_MODULES=python/3.11.9` and a separate `WARPINDEX_VENV` |
| Build tool | `pip install ninja` inside the venv |
| Work location | scratch (`~/scratch` links to `/storage/ice1/...`); home quota is small |

Example that passed on an H100 (run from the repo root in scratch, venv active):

```bash
R=$HOME/scratch/WarpIndex
sbatch -p ice-gpu --gres=gpu:h100:1 --cpus-per-task=8 --mem=32G -t 00:45:00 \
  --export=ALL,WARPINDEX_CUDA_MODULE=cuda/12.6.1,WARPINDEX_EXTRA_MODULES=python/3.11.9,WARPINDEX_VENV=$R/.venv311,WARPINDEX_CUDA_ARCH=90,WARPINDEX_BUILD_DIR=$R/build/cuda-sm90-py,WARPINDEX_SKIP_PIP=1,WARPINDEX_PYTHON=1 \
  scripts/pace/run_correctness.slurm
```

## Things to verify on PACE before the first job

1. Your **charge account** and the **partition / QOS** for GPU jobs (PACE ICE docs, or `sacctmgr show assoc user=$USER`).
2. Available **GPU types** and the `--gres` syntax (`sinfo -o "%P %G"`).
3. The **CUDA module** name (`module avail cuda` / `module spider cuda`). It must provide CUDA ≥ 11.0 and `nvcc`.
4. Whether **Nsight Systems / Compute** come with that module or need their own (`module avail nsight`).
5. Whether the profiling nodes allow **GPU performance counters** (needed by `ncu`).
6. Which **filesystem** to use for builds and results (home vs. scratch quotas).
7. The **SM architecture** of the GPU type you'll use (e.g. `80` for A100, `90` for H100). Check it with `nvidia-smi --query-gpu=compute_cap --format=csv` on a GPU node.

## Parameters

| Parameter | How to set it |
|---|---|
| GPU count / type | `sbatch --gres=gpu:<GPU_TYPE>:<COUNT>` |
| CPU allocation | `sbatch --cpus-per-task=<CPUS>` (the build uses it for `-j`) |
| Memory | `sbatch --mem=<MEM>` |
| Duration | `sbatch --time=<HH:MM:SS>`; per-step limit `WARPINDEX_STEP_TIMEOUT_S` |
| GPU architecture | `WARPINDEX_CUDA_ARCH=<SM>` (auto-detected on a GPU node if unset) |
| CUDA module | `WARPINDEX_CUDA_MODULE=<module>`; extra modules: `WARPINDEX_EXTRA_MODULES` |
| Output directory | `WARPINDEX_RESULTS_DIR` (default `results/pace/`, ignored by git) |
| Benchmark profile | `WARPINDEX_PROFILE=smoke|standard|large`, `WARPINDEX_ALLOW_LARGE=1` |

Every job writes to `$WARPINDEX_RESULTS_DIR/<job-name>-<job-id>/`:
`job.log`, one log per step, `environment/` (nvidia-smi, topology, nvcc, lscpu,
modules, git commit), and any results, reports or profiles.

## Planned sequence (for you to run by hand later)

```bash
# 0. On your machine, on the GT VPN:
ssh <gt-username>@<pace-ice-login-host>        # host name from the PACE ICE docs
git clone https://github.com/arihanth26/WarpIndex.git && cd WarpIndex

# 1. Environment (login node: no GPU, so pass the arch explicitly)
export WARPINDEX_CUDA_MODULE=<cuda-module>
source scripts/pace/setup_environment.sh
scripts/environment/check_environment.sh

# 2. CPU-only sanity check on the login node (no GPU code runs)
cmake --preset cpu-debug && cmake --build --preset cpu-debug && ctest --preset cpu-debug

# 3. GPU correctness (submit from the repo root)
sbatch -A <ACCOUNT> -p <PARTITION> --gres=gpu:<GPU_TYPE>:1 --cpus-per-task=8 --mem=<MEM> --time=00:30:00 \
       --export=ALL,WARPINDEX_CUDA_MODULE=<cuda-module>,WARPINDEX_CUDA_ARCH=<SM> \
       scripts/pace/run_correctness.slurm

# 4. Only after step 3 passes: smoke benchmark, then the standard profile
sbatch ... --export=ALL,WARPINDEX_CUDA_MODULE=<cuda-module>,WARPINDEX_PROFILE=smoke scripts/pace/run_single_gpu.slurm
```

The `cpus-per-task=8` and `00:30:00` above are starting points for a small
correctness job, not measured requirements. Adjust them to what PACE allows.

## One-shot campaign (Phase 1 step 3, Phase 2, Phase 7)

From the PACE login node, after `git pull` in `~/scratch/WarpIndex`:

```bash
bash scripts/pace/submit_campaign.sh --dry-run   # optional: print the sbatch commands
bash scripts/pace/submit_campaign.sh             # installs FAISS if possible, then submits 9 jobs
# ... when squeue is empty:
bash scripts/pace/campaign_summary.sh            # compact summary of every job's results
```

Jobs: correctness on H100, V100, A100 and L40S (each with its own build directory
`build/camp-sm<arch>`, rebuilt from the current commit), then, only if H100 correctness
passes: profiling of four Top-K variants, the standard benchmark, the IVF benchmark,
and 2- and 4-GPU sharding jobs (checks plus a G = 1, 2, 4 scaling sweep).

## Campaign 2 (Phases 1–10, separate checkout)

Independent of campaign 1: it clones/updates `~/scratch/WarpIndex-c2` from `origin/main`, reuses the
`.venv311` venv, installs `h5py matplotlib` (+ FAISS), downloads SIFT1M and GloVe-100 into
`~/scratch/warpindex-data`, then submits 11 jobs (2 correctness, 8 experiment/service jobs after H100
correctness, 1 paper job after everything).

```bash
bash ~/scratch/WarpIndex/scripts/pace/submit_campaign2.sh --dry-run    # optional
bash ~/scratch/WarpIndex/scripts/pace/submit_campaign2.sh [--with-gist]
# ... when squeue is empty:
bash ~/scratch/WarpIndex-c2/scripts/pace/campaign_summary.sh --campaign2
```

## Campaign 5 (Phase 11: GEMM scoring, in-scan IVF top-k vs FAISS GPU)

```bash
cd ~/scratch/WarpIndex && git pull -q && bash scripts/pace/submit_campaign5.sh   # --dry-run, --with-h100
```

A100 correctness first; the FAISS comparison and the Nsight Systems profiles
depend on it. Uses its own checkout (`~/scratch/WarpIndex-c5`). Collect with
`bash ~/scratch/WarpIndex-c5/scripts/pace/collect_results.sh` (profiler
reports are skipped; their CSV kernel summaries are kept).
