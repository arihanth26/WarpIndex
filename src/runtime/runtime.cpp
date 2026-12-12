// SPDX-License-Identifier: MIT
//
// Build/runtime capability queries. The CUDA-specific parts live in
// src/cuda/cuda_runtime_info.cpp and are only compiled in CUDA builds.
#include "warpindex/runtime.hpp"

#include "warpindex/error.hpp"

#ifndef WARPINDEX_VERSION
#define WARPINDEX_VERSION "0.0.0-unknown"
#endif

namespace warpindex {

const char* version() noexcept {
  return WARPINDEX_VERSION;
}

bool built_with_cuda() noexcept {
#if WARPINDEX_WITH_CUDA
  return true;
#else
  return false;
#endif
}

#if !WARPINDEX_WITH_CUDA
int cuda_device_count() noexcept {
  return 0;
}

std::string cuda_unavailable_reason() {
  return "WarpIndex was built without CUDA (-DWARPINDEX_ENABLE_CUDA=OFF)";
}
#endif

#if !WARPINDEX_WITH_CUDA
double measure_h2d_bandwidth_gbps(std::size_t, int, bool, int) {
  throw NotSupported("bandwidth measurement needs a CUDA build");
}
#endif

}  // namespace warpindex
