#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# Report which WarpIndex build options this machine can support. Read-only:
# installs nothing, contacts nothing.
#   scripts/environment/check_environment.sh
set -uo pipefail

check() {  # name, command...
  local name="$1"; shift
  if out="$("$@" 2>/dev/null | head -1)" && [[ -n "${out}" ]]; then
    printf '  %-14s %s\n' "${name}" "${out}"
  else
    printf '  %-14s %s\n' "${name}" "MISSING"
  fi
}

echo "System: $(uname -srm)"
echo "Toolchain:"
check cmake cmake --version
check ninja ninja --version
check c++ c++ --version
check nvcc bash -c "nvcc --version | tail -1"
check nvidia-smi nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader
check python3 python3 --version
echo "Python packages:"
for mod in numpy pytest yaml pybind11 scikit_build_core faiss psutil; do
  check "${mod}" python3 -c "import ${mod} as m; print(getattr(m, '__version__', 'installed'))"
done
echo
echo "CPU-only build + tests:   cmake --preset cpu-debug && cmake --build --preset cpu-debug && ctest --preset cpu-debug"
echo "CUDA build (needs nvcc):  cmake --preset cuda-release -DCMAKE_CUDA_ARCHITECTURES=<SM>"
echo "Python extension:         pip install .   (or -DWARPINDEX_BUILD_PYTHON=ON with pybind11)"
