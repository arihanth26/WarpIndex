// SPDX-License-Identifier: MIT
//
// CUDA runtime capability queries (compiled only in CUDA builds).
//
// STATUS: validated on NVIDIA V100 and H100, PACE ICE, 2026-12-12.
#include <cuda_runtime_api.h>

#include <string>

#include "warpindex/runtime.hpp"

namespace warpindex {

int cuda_device_count() noexcept {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  return count;
}

std::string cuda_unavailable_reason() {
  int count = 0;
  const cudaError_t st = cudaGetDeviceCount(&count);
  if (st != cudaSuccess) {
    (void)cudaGetLastError();
    return std::string("cudaGetDeviceCount failed: ") + cudaGetErrorName(st) + " (" + cudaGetErrorString(st) +
           ")";
  }
  if (count == 0) return "no CUDA devices visible (check CUDA_VISIBLE_DEVICES / GPU allocation)";
  return "";
}

}  // namespace warpindex
