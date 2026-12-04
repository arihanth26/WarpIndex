#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# Prepare a WarpIndex software environment on PACE ICE (or any Linux cluster).
#
# Usage (interactive shell or inside a job; SOURCE it so module loads persist):
#   export WARPINDEX_CUDA_MODULE="<cuda module name, from `module avail cuda`>"
#   export WARPINDEX_EXTRA_MODULES="<e.g. a cmake or gcc module, if needed>"   # optional
#   source scripts/pace/setup_environment.sh
#
# Nothing cluster-specific is hard-coded: module names and versions MUST be
# verified on the cluster (`module avail`, `module spider cuda`) and passed in.
# This script never authenticates, submits jobs or downloads datasets. It may
# create a Python virtual environment and pip-install the small Python deps
# listed below (numpy, pyyaml, pytest, pybind11, scikit-build-core).

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo "Please source this script: source scripts/pace/setup_environment.sh" >&2
  exit 64
fi

_wi_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

if command -v module >/dev/null 2>&1; then
  if [[ -n "${WARPINDEX_CUDA_MODULE:-}" ]]; then
    module load "${WARPINDEX_CUDA_MODULE}" || { echo "module load ${WARPINDEX_CUDA_MODULE} failed" >&2; return 1; }
  else
    echo "NOTE: WARPINDEX_CUDA_MODULE not set; skipping CUDA module load (run 'module avail cuda')." >&2
  fi
  for m in ${WARPINDEX_EXTRA_MODULES:-}; do
    module load "${m}" || { echo "module load ${m} failed" >&2; return 1; }
  done
else
  echo "NOTE: environment modules not available; using tools already on PATH." >&2
fi

# Python virtual environment (location configurable; default inside the repo, git-ignored).
export WARPINDEX_VENV="${WARPINDEX_VENV:-${_wi_root}/.venv}"
if [[ ! -d "${WARPINDEX_VENV}" ]]; then
  python3 -m venv "${WARPINDEX_VENV}" || return 1
fi
# shellcheck disable=SC1091
source "${WARPINDEX_VENV}/bin/activate"
if [[ "${WARPINDEX_SKIP_PIP:-0}" != "1" ]]; then
  python -m pip install --quiet --upgrade pip
  python -m pip install --quiet numpy pyyaml pytest pybind11 "scikit-build-core>=0.8" psutil
fi

echo "---- WarpIndex environment ----"
command -v nvcc >/dev/null && nvcc --version | tail -1 || echo "nvcc: not found (CUDA build will fail; load a CUDA module)"
command -v cmake >/dev/null && cmake --version | head -1 || echo "cmake: not found"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader || echo "nvidia-smi: no GPU visible (expected on login nodes)"
python -c "import sys, numpy; print('python', sys.version.split()[0], 'numpy', numpy.__version__)"
unset _wi_root
