// SPDX-License-Identifier: MIT
//
// Build and runtime capability queries.
#pragma once

#include <cstddef>
#include <string>

namespace warpindex {

/// Library version string, e.g. "0.1.0".
const char* version() noexcept;

/// True if the library was compiled with the CUDA backend
/// (-DWARPINDEX_ENABLE_CUDA=ON).
bool built_with_cuda() noexcept;

/// Number of CUDA devices visible at runtime. Returns 0 in CPU-only builds and
/// when the CUDA runtime reports no device or fails to initialise (the reason
/// is available through cuda_unavailable_reason()).
int cuda_device_count() noexcept;

/// Human-readable reason why CUDA execution is unavailable, or an empty
/// string if at least one device is usable.
std::string cuda_unavailable_reason();

/// Phase 3/4 cost models: measured host -> device copy bandwidth in GB/s
/// (1e9 bytes/s), median of `reps` copies of `bytes` from pinned or pageable
/// host memory to `device`. Throws NotSupported without CUDA.
double measure_h2d_bandwidth_gbps(std::size_t bytes, int device, bool pinned, int reps = 5);

}  // namespace warpindex
