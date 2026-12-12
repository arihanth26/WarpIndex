// SPDX-License-Identifier: MIT
//
// CUDA error propagation helpers (internal).
//
// STATUS: correctness-validated on NVIDIA V100 (sm_70) and H100 (sm_90), PACE ICE,
// 2026-12-12. Performance not yet characterised. See docs/DEVELOPMENT_STATUS.md.
#pragma once

#include <cuda_runtime_api.h>

#include <string>

#include "warpindex/error.hpp"

namespace warpindex::cuda::detail {

[[noreturn]] inline void throw_cuda_error(cudaError_t status, const char* expr, const char* file, int line) {
  // Clear the sticky "last error" for non-sticky failures so later calls are
  // not misattributed. (Sticky errors such as illegal-address persist anyway.)
  (void)cudaGetLastError();
  throw CudaError(std::string(cudaGetErrorName(status)) + " (" + cudaGetErrorString(status) + ") in `" +
                  expr + "` at " + file + ":" + std::to_string(line));
}

}  // namespace warpindex::cuda::detail

/// Evaluates a CUDA runtime expression and throws warpindex::CudaError on failure.
#define WARPINDEX_CUDA_CHECK(expr)                                                        \
  do {                                                                                    \
    const cudaError_t wi_status_ = (expr);                                                \
    if (wi_status_ != cudaSuccess) {                                                      \
      ::warpindex::cuda::detail::throw_cuda_error(wi_status_, #expr, __FILE__, __LINE__); \
    }                                                                                     \
  } while (0)

/// Checks for asynchronous launch errors right after a kernel launch.
#define WARPINDEX_CUDA_CHECK_LAUNCH() WARPINDEX_CUDA_CHECK(cudaGetLastError())
