#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# Nsight Systems timeline of any command (default: the flat benchmark driver).
#
#   scripts/profiling/nsys_profile.sh <command> [args...]
#
# Captures CUDA API calls, kernels, memcpy (PCIe transfer volume), NVTX ranges
# and OS runtime, then exports summary statistics:
#   * cuda_gpu_kern_sum   kernel time per kernel  -> launch overhead, Top-K vs distance split
#   * cuda_gpu_mem_size_sum / cuda_gpu_mem_time_sum -> H2D/D2H volume and time
#   * cuda_api_sum        cudaStreamSynchronize etc. -> CPU-GPU synchronisation cost
# Output: ${WARPINDEX_PROFILE_OUT:-results/profiles}/nsys-<timestamp>.{nsys-rep,*.csv}
# Never run automatically; intended for GPU nodes (see scripts/pace/run_profiling.slurm).
set -euo pipefail
[[ $# -ge 1 ]] || { echo "usage: $0 <command> [args...]" >&2; exit 64; }
command -v nsys >/dev/null 2>&1 || { echo "ERROR: nsys not found (load the CUDA / Nsight module)" >&2; exit 69; }

OUT="${WARPINDEX_PROFILE_OUT:-results/profiles}"
mkdir -p "${OUT}"
TAG="nsys-${WARPINDEX_PROFILE_TAG:+${WARPINDEX_PROFILE_TAG}-}$(date -u +%Y%m%dT%H%M%SZ)"

nsys profile \
  --trace=cuda,nvtx,osrt \
  --cuda-memory-usage=true \
  --sample=none \
  --force-overwrite=true \
  --output="${OUT}/${TAG}" \
  "$@"

nsys stats --force-export=true \
  --report cuda_gpu_kern_sum,cuda_gpu_mem_size_sum,cuda_gpu_mem_time_sum,cuda_api_sum \
  --format csv --output "${OUT}/${TAG}" "${OUT}/${TAG}.nsys-rep"
echo "Nsight Systems report: ${OUT}/${TAG}.nsys-rep"
