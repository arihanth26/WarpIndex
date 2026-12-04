#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#SBATCH --job-name=warpindex-multi-gpu
#SBATCH --output=warpindex-multi-gpu-%j.out
#
# Multi-GPU template. Distributed retrieval (sharding, distributed Top-K merge,
# peer-to-peer) is Phase 7 and NOT implemented. In Phase 0 this job only:
#   1. records the node's GPU topology (nvidia-smi topo -m, P2P capability);
#   2. runs the single-GPU CUDA correctness tests once per visible GPU, in
#      parallel, to confirm every device in the allocation behaves.
# It produces no scaling results.
#
#   sbatch -A <ACCOUNT> -p <PARTITION> --gres=gpu:<GPU_TYPE>:<GPU_COUNT> \
#          --cpus-per-task=<CPUS> --mem=<MEM> --time=<HH:MM:SS> \
#          --export=ALL,WARPINDEX_CUDA_MODULE=<cuda module> \
#          scripts/pace/run_multi_gpu.slurm
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(pwd)}/scripts/pace/common.sh"
source "${WARPINDEX_ROOT}/scripts/pace/setup_environment.sh"
capture_environment

[[ -x "${WARPINDEX_BUILD_DIR}/tests/test_cuda_flat_index" ]] || \
  run_logged build "${WARPINDEX_ROOT}/scripts/pace/build_cuda.sh"

(nvidia-smi topo -p2p r || true) > "${WARPINDEX_JOB_DIR}/p2p_read_capability.txt" 2>&1
ngpu="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)"
log "visible GPUs: ${ngpu} (Phase 7 multi-GPU retrieval is not implemented; per-device checks only)"

pids=()
for ((i = 0; i < ngpu; i++)); do
  CUDA_VISIBLE_DEVICES="$(nvidia-smi --query-gpu=index --format=csv,noheader | sed -n "$((i + 1))p" | tr -d ' ')" \
    "${WARPINDEX_BUILD_DIR}/tests/test_cuda_flat_index" > "${WARPINDEX_JOB_DIR}/gpu${i}_correctness.log" 2>&1 &
  pids+=($!)
done
status=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then log "GPU ${i}: correctness passed"; else log "GPU ${i}: FAILED (exit $?)"; status=1; fi
done
exit "${status}"
