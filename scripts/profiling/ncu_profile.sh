#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# Nsight Compute kernel analysis of WarpIndex kernels.
#
#   scripts/profiling/ncu_profile.sh <command> [args...]
#
# Environment:
#   WARPINDEX_NCU_KERNELS  regex of kernels to profile
#                          (default: score/norm kernels and the gather kernel)
#   WARPINDEX_NCU_COUNT    max kernel launches to profile (default 10)
#   WARPINDEX_PROFILE_OUT  output directory (default results/profiles)
#
# Collected sections / metrics (see scripts/profiling/README.md for meaning):
#   SpeedOfLight, Occupancy, LaunchStats, MemoryWorkloadAnalysis,
#   SchedulerStats, WarpStateStats, ComputeWorkloadAnalysis, SourceCounters
#   + explicit metrics: shared-memory bank conflicts, warp execution efficiency,
#     DRAM throughput, registers per thread.
# Kernel replay serialises and re-runs kernels: ncu timings are NOT
# benchmark results. Never run automatically.
set -euo pipefail
[[ $# -ge 1 ]] || { echo "usage: $0 <command> [args...]" >&2; exit 64; }
command -v ncu >/dev/null 2>&1 || { echo "ERROR: ncu not found (load the CUDA / Nsight module)" >&2; exit 69; }

OUT="${WARPINDEX_PROFILE_OUT:-results/profiles}"
mkdir -p "${OUT}"
TAG="ncu-$(date -u +%Y%m%dT%H%M%SZ)"
KERNELS="${WARPINDEX_NCU_KERNELS:-regex:(l2_scores|inner_product_scores|cosine_scores|row_norms|gather_topk|init_segments)_kernel}"

ncu \
  --kernel-name "${KERNELS}" \
  --launch-count "${WARPINDEX_NCU_COUNT:-10}" \
  --section SpeedOfLight --section Occupancy --section LaunchStats \
  --section MemoryWorkloadAnalysis --section SchedulerStats --section WarpStateStats \
  --section ComputeWorkloadAnalysis --section SourceCounters \
  --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,smsp__thread_inst_executed_per_inst_executed.ratio,dram__throughput.avg.pct_of_peak_sustained_elapsed,launch__registers_per_thread,sm__warps_active.avg.pct_of_peak_sustained_active \
  --export "${OUT}/${TAG}" --force-overwrite \
  "$@"

# Newer Nsight Compute versions write a compressed .ncu-repz; older ones .ncu-rep.
REP=""
for ext in ncu-rep ncu-repz; do
  [[ -f "${OUT}/${TAG}.${ext}" ]] && REP="${OUT}/${TAG}.${ext}"
done
[[ -n "${REP}" ]] || { echo "ERROR: no Nsight Compute report written to ${OUT}/${TAG}.*" >&2; exit 1; }
ncu --import "${REP}" --page raw --csv > "${OUT}/${TAG}.csv"
echo "Nsight Compute report: ${REP}"
