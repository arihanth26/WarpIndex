#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# Campaign 5: Nsight Systems kernel summaries of WarpIndex vs FAISS GPU on one
# GPU (A100 by default, since the FAISS pip wheel has no H100 kernels).
# One process per variant, so each nsys report holds one library's kernels.
#   WARPINDEX_PROFILE_DATASET   (default sift-128-euclidean)
#   WARPINDEX_PROFILE_VARIANTS  '+'-separated (default: all variants)
# Submitted by scripts/pace/submit_campaign5.sh.
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(pwd)}/scripts/pace/common.sh"
source "${WARPINDEX_ROOT}/scripts/pace/setup_environment.sh"
capture_environment

[[ -x "${WARPINDEX_BUILD_DIR}/benchmarks/warpindex_flat_bench" ]] || \
  run_logged build "${WARPINDEX_ROOT}/scripts/pace/build_cuda.sh"

export WARPINDEX_PROFILE_OUT="${WARPINDEX_JOB_DIR}/profiles"
mkdir -p "${WARPINDEX_PROFILE_OUT}"
DS="${WARPINDEX_PROFILE_DATASET:-sift-128-euclidean}"
VARIANTS="${WARPINDEX_PROFILE_VARIANTS:-ivf-inscan+ivf-twopass+faiss-ivf+flat-tiled+flat-gemm+flat-gemm-tf32+faiss-flat}"
export PYTHONPATH="${WARPINDEX_ROOT}/python:${WARPINDEX_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
status=0
for v in ${VARIANTS//+/ }; do
  export WARPINDEX_PROFILE_TAG="${v}"
  run_logged "nsys_${v}" "${WARPINDEX_ROOT}/scripts/profiling/nsys_profile.sh" \
    python "${WARPINDEX_ROOT}/scripts/profiling/profile_ivf_vs_faiss.py" --out "${WARPINDEX_PROFILE_OUT}" \
    --variant "${v}" --dataset "${DS}" --nq 2000 --reps 2 || status=1
done
# The C++ exact-search driver for the three scoring kernels (batch 256).
for kern in tiled gemm gemm_tf32; do
  export WARPINDEX_PROFILE_TAG="flatbench-${kern}"
  run_logged "nsys_flatbench_${kern}" "${WARPINDEX_ROOT}/scripts/profiling/nsys_profile.sh" \
    "${WARPINDEX_BUILD_DIR}/benchmarks/warpindex_flat_bench" --device cuda:0 --kernel "${kern}" --topk auto \
    --n 1000000 --d 128 --nq 2048 --batch 256 --k 10 --warmup 1 --reps 2 || status=1
done
log "profiles in ${WARPINDEX_PROFILE_OUT} (status ${status})"
exit "${status}"
