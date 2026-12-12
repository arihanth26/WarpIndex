#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# Shared helpers for the PACE ICE job templates. Sourced, never executed.
# Nothing here submits jobs, authenticates, or assumes cluster-specific names.

set -euo pipefail

# Repository root (works when sourced from a job script inside scripts/pace/).
WARPINDEX_ROOT="${WARPINDEX_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
# NOTE: under SLURM the batch script is copied to a spool directory, so jobs
# should be submitted from the repository root or set WARPINDEX_ROOT explicitly.
if [[ ! -f "${WARPINDEX_ROOT}/CMakeLists.txt" ]]; then
  WARPINDEX_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
fi
export WARPINDEX_ROOT

export WARPINDEX_BUILD_DIR="${WARPINDEX_BUILD_DIR:-${WARPINDEX_ROOT}/build/cuda-release}"
export WARPINDEX_EXT_DIR="${WARPINDEX_EXT_DIR:-${WARPINDEX_BUILD_DIR}/python_ext}"
export WARPINDEX_RESULTS_DIR="${WARPINDEX_RESULTS_DIR:-${WARPINDEX_ROOT}/results/pace}"
JOB_TAG="${SLURM_JOB_NAME:-local}-${SLURM_JOB_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
export WARPINDEX_JOB_DIR="${WARPINDEX_JOB_DIR:-${WARPINDEX_RESULTS_DIR}/${JOB_TAG}}"
mkdir -p "${WARPINDEX_JOB_DIR}"

log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*" | tee -a "${WARPINDEX_JOB_DIR}/job.log"; }

require_var() {
  local name="$1" hint="$2"
  if [[ -z "${!name:-}" ]]; then
    echo "ERROR: ${name} is not set. ${hint}" >&2
    exit 64
  fi
}

# Record hardware/software/provenance for reproducibility.
capture_environment() {
  local out="${WARPINDEX_JOB_DIR}/environment"
  mkdir -p "${out}"
  {
    echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "hostname: $(hostname)"
    echo "slurm_job_id: ${SLURM_JOB_ID:-none}"
    echo "slurm_job_partition: ${SLURM_JOB_PARTITION:-none}"
    echo "slurm_cpus_per_task: ${SLURM_CPUS_PER_TASK:-none}"
    echo "slurm_mem_per_node: ${SLURM_MEM_PER_NODE:-none}"
    echo "slurm_gpus: ${SLURM_GPUS:-${SLURM_JOB_GPUS:-none}}"
    echo "cuda_visible_devices: ${CUDA_VISIBLE_DEVICES:-unset}"
    echo "git_commit: $(git -C "${WARPINDEX_ROOT}" rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "git_dirty: $(git -C "${WARPINDEX_ROOT}" status --porcelain 2>/dev/null | wc -l)"
  } > "${out}/summary.txt"
  (lscpu || true) > "${out}/lscpu.txt" 2>&1
  (free -b || true) > "${out}/memory.txt" 2>&1
  (nvidia-smi || echo "nvidia-smi unavailable") > "${out}/nvidia-smi.txt" 2>&1
  (nvidia-smi -q || true) > "${out}/nvidia-smi-q.txt" 2>&1
  (nvidia-smi topo -m || true) > "${out}/nvidia-topology.txt" 2>&1
  (nvcc --version || echo "nvcc unavailable") > "${out}/nvcc.txt" 2>&1
  (module list 2>&1 || true) > "${out}/modules.txt"
  (cmake --version; gcc --version; python3 --version; python3 -c "import numpy; print('numpy', numpy.__version__)") \
    > "${out}/toolchain.txt" 2>&1 || true
  log "environment captured in ${out}"
}

# Run a command with an optional wall-clock limit (seconds) and log its output.
run_logged() {
  local name="$1"; shift
  local limit="${WARPINDEX_STEP_TIMEOUT_S:-0}"
  log "BEGIN ${name}: $*"
  local rc=0
  if [[ "${limit}" -gt 0 ]]; then
    timeout "${limit}" "$@" > "${WARPINDEX_JOB_DIR}/${name}.log" 2>&1 || rc=$?
  else
    "$@" > "${WARPINDEX_JOB_DIR}/${name}.log" 2>&1 || rc=$?
  fi
  log "END ${name}: exit ${rc}"
  return "${rc}"
}
