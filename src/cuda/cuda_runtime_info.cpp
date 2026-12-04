// SPDX-License-Identifier: MIT
//
// CUDA runtime capability queries (compiled only in CUDA builds).
//
// STATUS: experimentally unvalidated — not yet compiled or executed on GPU
// hardware. See docs/DEVELOPMENT_STATUS.md.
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
