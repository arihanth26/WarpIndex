#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#SBATCH --job-name=warpindex-profile
#SBATCH --output=warpindex-profile-%j.out
#
# Nsight Systems + Nsight Compute profiling of the C++ flat benchmark driver.
# Requires nsys/ncu on PATH (typically provided by the CUDA module or a
# separate Nsight module — verify with `module avail nsight`). Nsight Compute
# may need GPU performance-counter permissions on the node; if ncu reports
# ERR_NVGPUCTRPERM, ask PACE support rather than changing node settings.
#
#   sbatch -A <ACCOUNT> -p <PARTITION> --gres=gpu:<GPU_TYPE>:1 \
#          --cpus-per-task=<CPUS> --mem=<MEM> --time=<HH:MM:SS> \
#          --export=ALL,WARPINDEX_CUDA_MODULE=<cuda module>,WARPINDEX_PROFILE_ARGS="--n 1000000 --d 128 --batch 32 --k 10" \
#          scripts/pace/run_profiling.slurm
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(pwd)}/scripts/pace/common.sh"
source "${WARPINDEX_ROOT}/scripts/pace/setup_environment.sh"
capture_environment

[[ -x "${WARPINDEX_BUILD_DIR}/benchmarks/warpindex_flat_bench" ]] || \
  run_logged build "${WARPINDEX_ROOT}/scripts/pace/build_cuda.sh"

BENCH_ARGS="${WARPINDEX_PROFILE_ARGS:---n 1000000 --d 128 --nq 256 --batch 32 --k 10 --warmup 2 --reps 1}"
export WARPINDEX_PROFILE_OUT="${WARPINDEX_JOB_DIR}/profiles"
# Monitors run in the background for the whole job.
"${WARPINDEX_ROOT}/scripts/profiling/monitor_gpu.sh" "${WARPINDEX_JOB_DIR}/gpu_monitor.csv" & gpu_mon=$!
"${WARPINDEX_ROOT}/scripts/profiling/monitor_cpu.sh" "${WARPINDEX_JOB_DIR}/cpu_monitor.csv" & cpu_mon=$!
trap 'kill ${gpu_mon} ${cpu_mon} 2>/dev/null || true' EXIT

# Profile each variant in WARPINDEX_PROFILE_VARIANTS, as <distance kernel>:<topk>,
# separated by spaces or '+' ('+' survives sbatch --export).
# Default: the current pipeline (tiled:auto) and the previous step (tiled:sort).
VARIANTS="${WARPINDEX_PROFILE_VARIANTS:-tiled:auto tiled:sort}"
for variant in ${VARIANTS//+/ }; do
  kern="${variant%%:*}"
  topk="${variant##*:}"
  export WARPINDEX_PROFILE_TAG="${kern}-${topk}"
  # shellcheck disable=SC2086
  run_logged "nsys_${kern}_${topk}" "${WARPINDEX_ROOT}/scripts/profiling/nsys_profile.sh" \
    "${WARPINDEX_BUILD_DIR}/benchmarks/warpindex_flat_bench" --device cuda:0 --kernel "${kern}" --topk "${topk}" ${BENCH_ARGS}
  # shellcheck disable=SC2086
  run_logged "ncu_${kern}_${topk}" "${WARPINDEX_ROOT}/scripts/profiling/ncu_profile.sh" \
    "${WARPINDEX_BUILD_DIR}/benchmarks/warpindex_flat_bench" --device cuda:0 --kernel "${kern}" --topk "${topk}" ${BENCH_ARGS} --warmup 0 --reps 1
done
log "profiles in ${WARPINDEX_PROFILE_OUT}"
