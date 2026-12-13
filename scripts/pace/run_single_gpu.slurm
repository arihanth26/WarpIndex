#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#SBATCH --job-name=warpindex-single-gpu
#SBATCH --output=warpindex-single-gpu-%j.out
#
# Single-GPU benchmark run. Only run AFTER run_correctness.slurm has passed on
# the same commit and GPU type.
#
#   sbatch -A <ACCOUNT> -p <PARTITION> --gres=gpu:<GPU_TYPE>:1 \
#          --cpus-per-task=<CPUS> --mem=<MEM> --time=<HH:MM:SS> \
#          --export=ALL,WARPINDEX_CUDA_MODULE=<cuda module>,WARPINDEX_PROFILE=smoke \
#          scripts/pace/run_single_gpu.slurm
#
# Parameters (environment):
#   WARPINDEX_PROFILE        smoke | standard | large | path/to/profile.yaml (default smoke)
#   WARPINDEX_BACKENDS       optional space-separated backend override
#   WARPINDEX_ALLOW_LARGE    1 to permit the large profile
#   WARPINDEX_STEP_TIMEOUT_S per-step wall-clock limit in seconds (0 = none)
#   WARPINDEX_RESULTS_DIR    output root (default results/pace)
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(pwd)}/scripts/pace/common.sh"
source "${WARPINDEX_ROOT}/scripts/pace/setup_environment.sh"
capture_environment

[[ -x "${WARPINDEX_BUILD_DIR}/benchmarks/warpindex_flat_bench" ]] || \
  run_logged build "${WARPINDEX_ROOT}/scripts/pace/build_cuda.sh"

args=(--profile "${WARPINDEX_PROFILE:-smoke}" --output "${WARPINDEX_JOB_DIR}/raw" --verbose)
[[ -n "${WARPINDEX_BACKENDS:-}" ]] && args+=(--backends ${WARPINDEX_BACKENDS//+/ })  # "+" or spaces
[[ "${WARPINDEX_ALLOW_LARGE:-0}" == "1" ]] && args+=(--allow-large)

cd "${WARPINDEX_ROOT}"
export PYTHONPATH="${WARPINDEX_ROOT}/python:${WARPINDEX_ROOT}"
run_logged plan      python -m benchmarks.runners.run_benchmark "${args[@]}" --dry-run
run_logged benchmark python -m benchmarks.runners.run_benchmark "${args[@]}"
run_logged report    python -m benchmarks.reporting.generate_report \
  --results "${WARPINDEX_JOB_DIR}/raw" --out "${WARPINDEX_JOB_DIR}/report.html"
log "done: results in ${WARPINDEX_JOB_DIR}"
