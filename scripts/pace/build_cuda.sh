#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# Configure and build WarpIndex with CUDA, tests, benchmarks and (optionally)
# the Python extension.
#
#   source scripts/pace/setup_environment.sh        # loads CUDA, activates venv
#   WARPINDEX_CUDA_ARCH=80 scripts/pace/build_cuda.sh
#
# Environment:
#   WARPINDEX_CUDA_ARCH   CUDA SM target(s), e.g. "80" (A100), "90" (H100), "70;80".
#                         If unset and a GPU is visible, detected from nvidia-smi.
#                         Required on nodes without a GPU (e.g. login nodes).
#   WARPINDEX_BUILD_DIR   build directory (default build/cuda-release)
#   WARPINDEX_BUILD_TYPE  Release | Debug | RelWithDebInfo (default Release)
#   WARPINDEX_PYTHON      1 to build the pybind11 extension in-tree (default 1)
#   WARPINDEX_JOBS        parallel build jobs (default: SLURM_CPUS_PER_TASK or nproc)
#
# Compiling does not execute any GPU code.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD_DIR="${WARPINDEX_BUILD_DIR:-${ROOT}/build/cuda-release}"
BUILD_TYPE="${WARPINDEX_BUILD_TYPE:-Release}"
JOBS="${WARPINDEX_JOBS:-${SLURM_CPUS_PER_TASK:-$(nproc)}}"

if ! command -v nvcc >/dev/null 2>&1; then
  echo "ERROR: nvcc not found. Load a CUDA module first (see scripts/pace/README.md)." >&2
  exit 69
fi

ARCH="${WARPINDEX_CUDA_ARCH:-}"
if [[ -z "${ARCH}" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')"
    echo "Detected CUDA architecture ${ARCH} from nvidia-smi"
  else
    echo "ERROR: WARPINDEX_CUDA_ARCH is not set and no GPU is visible to detect it." >&2
    exit 64
  fi
fi

# Explicit OFF so a cached ON from an earlier configure cannot linger.
PY_ARGS=(-DWARPINDEX_BUILD_PYTHON=OFF)
if [[ "${WARPINDEX_PYTHON:-1}" == "1" ]]; then
  PYBIND_DIR="$(python3 -m pybind11 --cmakedir 2>/dev/null || true)"
  if [[ -z "${PYBIND_DIR}" ]]; then
    echo "ERROR: pybind11 not importable; run setup_environment.sh or set WARPINDEX_PYTHON=0." >&2
    exit 69
  fi
  PY_ARGS=(-DWARPINDEX_BUILD_PYTHON=ON "-Dpybind11_DIR=${PYBIND_DIR}" "-DPython_EXECUTABLE=$(command -v python3)")
fi

GEN=()
command -v ninja >/dev/null 2>&1 && GEN=(-G Ninja)

cmake -S "${ROOT}" -B "${BUILD_DIR}" "${GEN[@]}" \
  -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
  -DWARPINDEX_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="${ARCH}" \
  -DWARPINDEX_BUILD_TESTS=ON \
  -DWARPINDEX_ENABLE_BENCHMARKS=ON \
  "${PY_ARGS[@]}"
cmake --build "${BUILD_DIR}" -j "${JOBS}"
echo "Build complete: ${BUILD_DIR} (CUDA arch ${ARCH})"
