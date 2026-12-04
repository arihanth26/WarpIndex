// SPDX-License-Identifier: MIT
//
// Build and runtime capability queries.
#pragma once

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

}  // namespace warpindex
