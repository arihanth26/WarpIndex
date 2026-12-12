#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#SBATCH --job-name=warpindex-exp
#SBATCH --output=warpindex-exp-%j.out
#
# Runs one or more experiment scripts (benchmarks/experiments/*.py) on the
# allocated GPU(s), building first if needed. Results: results/pace/<job>/.
#
#   sbatch ... --export=ALL,...,WARPINDEX_EXPERIMENTS="exp_ivf:--dataset sift-128-euclidean;exp_cache" \
#          scripts/pace/run_experiment.slurm
#
# WARPINDEX_EXPERIMENTS: ';'-separated "<script>[:<extra args>]" entries.
# Each entry runs even if an earlier one failed; the job fails if any did.
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(pwd)}/scripts/pace/common.sh"
source "${WARPINDEX_ROOT}/scripts/pace/setup_environment.sh"
capture_environment

if [[ ! -x "${WARPINDEX_BUILD_DIR}/tests/test_cuda_phases" || "${WARPINDEX_REBUILD:-0}" == "1" ]]; then
  run_logged build "${WARPINDEX_ROOT}/scripts/pace/build_cuda.sh"
fi
cd "${WARPINDEX_ROOT}"
export PYTHONPATH="${WARPINDEX_ROOT}/python:${WARPINDEX_ROOT}"
status=0
IFS=';' read -ra ENTRIES <<< "${WARPINDEX_EXPERIMENTS:?set WARPINDEX_EXPERIMENTS}"
i=0
for entry in "${ENTRIES[@]}"; do
  script="${entry%%:*}"
  args=""
  [[ "${entry}" == *:* ]] && args="${entry#*:}"
  i=$((i + 1))
  # shellcheck disable=SC2086
  run_logged "${i}_${script}" python -m "benchmarks.experiments.${script}" --out "${WARPINDEX_JOB_DIR}/exp" \
    --device cuda:0 ${args} || status=1
done
log "experiments status: ${status} (results in ${WARPINDEX_JOB_DIR}/exp)"
exit "${status}"
