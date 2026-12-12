// SPDX-License-Identifier: MIT
//
// CUDA runtime capability queries (compiled only in CUDA builds).
//
// STATUS: validated on NVIDIA V100 and H100, PACE ICE, 2026-12-12.
#include <cuda_runtime_api.h>

#include <algorithm>
#include <string>
#include <vector>

#include "cuda/device_buffer.hpp"
#include "warpindex/error.hpp"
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

double measure_h2d_bandwidth_gbps(std::size_t bytes, int device, bool pinned, int reps) {
  if (bytes == 0 || reps < 1) throw InvalidArgument("bandwidth: bytes and reps must be positive");
  cuda::DeviceGuard guard(device);
  void* host = nullptr;
  std::vector<char> pageable;
  if (pinned) {
    WARPINDEX_CUDA_CHECK(cudaHostAlloc(&host, bytes, cudaHostAllocDefault));
  } else {
    pageable.assign(bytes, 1);
    host = pageable.data();
  }
  std::vector<double> gbps;
  try {
    cuda::DeviceBuffer<char> dev(bytes, device);
    cuda::CudaStream s(device);
    cuda::CudaEvent a, b;
    dev.copy_from_host(static_cast<const char*>(host), bytes, 0, s.get());  // warm-up
    s.synchronize();
    for (int r = 0; r < reps; ++r) {
      a.record(s.get());
      dev.copy_from_host(static_cast<const char*>(host), bytes, 0, s.get());
      b.record(s.get());
      s.synchronize();
      gbps.push_back(static_cast<double>(bytes) / (cuda::CudaEvent::elapsed_ms(a, b) * 1e6));
    }
  } catch (...) {
    if (pinned) (void)cudaFreeHost(host);
    throw;
  }
  if (pinned) (void)cudaFreeHost(host);
  std::sort(gbps.begin(), gbps.end());
  return gbps[gbps.size() / 2];
}

}  // namespace warpindex
