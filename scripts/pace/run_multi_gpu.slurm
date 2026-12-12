#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#SBATCH --job-name=warpindex-multi-gpu
#SBATCH --output=warpindex-multi-gpu-%j.out
#
# Multi-GPU job (Phase 7, sharded exact search):
#   1. records the node's GPU topology and P2P capability;
#   2. runs the single-GPU CUDA correctness test once per visible GPU, in parallel;
#   3. runs test_cuda_sharded (sharded index == single-GPU index, exactly);
#   4. scaling (WARPINDEX_MULTI_SCALING=1, default): warpindex_flat_bench on
#      G = 1, 2, 4, ... visible GPUs with the same workload, one JSON line per G
#      in scaling.jsonl. Shards are searched in parallel host threads and merged
#      exactly on the host.
#
#   sbatch -A <ACCOUNT> -p <PARTITION> --gres=gpu:<GPU_TYPE>:<GPU_COUNT> \
#          --cpus-per-task=<CPUS> --mem=<MEM> --time=<HH:MM:SS> \
#          --export=ALL,WARPINDEX_CUDA_MODULE=<cuda module> \
#          scripts/pace/run_multi_gpu.slurm
#
# Parameters (environment):
#   WARPINDEX_MULTI_SCALING  1 = run the scaling sweep (default 1), 0 = checks only
#   WARPINDEX_SCALING_ARGS   flat_bench workload (default below)
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(pwd)}/scripts/pace/common.sh"
source "${WARPINDEX_ROOT}/scripts/pace/setup_environment.sh"
capture_environment

if [[ ! -x "${WARPINDEX_BUILD_DIR}/tests/test_cuda_sharded" || "${WARPINDEX_REBUILD:-0}" == "1" ]]; then
  run_logged build "${WARPINDEX_ROOT}/scripts/pace/build_cuda.sh"
fi

(nvidia-smi topo -p2p r || true) > "${WARPINDEX_JOB_DIR}/p2p_read_capability.txt" 2>&1
ngpu="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)"
log "visible GPUs: ${ngpu}"

pids=()
for ((i = 0; i < ngpu; i++)); do
  CUDA_VISIBLE_DEVICES="$(nvidia-smi --query-gpu=index --format=csv,noheader | sed -n "$((i + 1))p" | tr -d ' ')" \
    "${WARPINDEX_BUILD_DIR}/tests/test_cuda_flat_index" > "${WARPINDEX_JOB_DIR}/gpu${i}_correctness.log" 2>&1 &
  pids+=($!)
done
status=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then log "GPU ${i}: correctness passed"; else log "GPU ${i}: FAILED"; status=1; fi
done

run_logged sharded "${WARPINDEX_BUILD_DIR}/tests/test_cuda_sharded" || status=1

if [[ "${WARPINDEX_MULTI_SCALING:-1}" == "1" ]]; then
  ARGS="${WARPINDEX_SCALING_ARGS:---n 4000000 --d 128 --nq 2048 --batch 256 --k 10 --warmup 3 --reps 5}"
  out="${WARPINDEX_JOB_DIR}/scaling.jsonl"
  : > "${out}"
  g=1
  while ((g <= ngpu)); do
    devs="$(seq -s, -f 'cuda:%g' 0 $((g - 1)))"
    log "scaling: G=${g} devices=${devs}"
    # shellcheck disable=SC2086
    if "${WARPINDEX_BUILD_DIR}/benchmarks/warpindex_flat_bench" ${ARGS} --device "${devs}" \
         >> "${out}" 2>> "${WARPINDEX_JOB_DIR}/scaling.err"; then :; else log "scaling G=${g} FAILED"; status=1; fi
    g=$((g * 2))
  done
  log "scaling results: ${out}"
fi
exit "${status}"
