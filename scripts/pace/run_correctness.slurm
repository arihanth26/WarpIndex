#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#SBATCH --job-name=warpindex-correctness
#SBATCH --output=warpindex-correctness-%j.out
#
# GPU correctness validation: builds (if needed) and runs the CPU and CUDA test
# suites, comparing the CUDA flat index against the CPU and NumPy oracles.
#
# This template deliberately contains NO account, partition, GPU type, CPU,
# memory or time directives: those are cluster/allocation-specific and must be
# verified on PACE ICE and passed on the command line, e.g.
#
#   sbatch -A <ACCOUNT> -p <PARTITION> --gres=gpu:<GPU_TYPE>:1 \
#          --cpus-per-task=<CPUS> --mem=<MEM> --time=<HH:MM:SS> \
#          --export=ALL,WARPINDEX_CUDA_MODULE=<cuda module>,WARPINDEX_CUDA_ARCH=<SM> \
#          scripts/pace/run_correctness.slurm
#
# Submit from the repository root. This file never submits anything itself.
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(pwd)}/scripts/pace/common.sh"
source "${WARPINDEX_ROOT}/scripts/pace/setup_environment.sh"
capture_environment

if [[ ! -x "${WARPINDEX_BUILD_DIR}/tests/test_cuda_flat_index" || "${WARPINDEX_REBUILD:-0}" == "1" ]]; then
  run_logged build "${WARPINDEX_ROOT}/scripts/pace/build_cuda.sh"
fi

status=0
run_logged ctest_cpu  ctest --test-dir "${WARPINDEX_BUILD_DIR}" -L cpu  --output-on-failure || status=1
# CUDA tests exit 77 (CTest "Skipped") if no GPU is visible: check the log.
run_logged ctest_cuda ctest --test-dir "${WARPINDEX_BUILD_DIR}" -L cuda --output-on-failure || status=1
run_logged pytest env PYTHONPATH="${WARPINDEX_ROOT}/python:${WARPINDEX_ROOT}" \
  WARPINDEX_REFERENCE_CLI="${WARPINDEX_BUILD_DIR}/tests/warpindex_reference_cli" \
  python -m pytest -rs "${WARPINDEX_ROOT}/tests" --junitxml="${WARPINDEX_JOB_DIR}/pytest.xml" || status=1

if grep -q "Skipped" "${WARPINDEX_JOB_DIR}/ctest_cuda.log"; then
  log "WARNING: CUDA tests were SKIPPED — the job did not see a GPU. Not a validation."
  status=1
fi
log "correctness status: ${status} (logs in ${WARPINDEX_JOB_DIR})"
exit "${status}"
