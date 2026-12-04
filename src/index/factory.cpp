// SPDX-License-Identifier: MIT
//
// Backend dispatch for make_flat_index().
#include <memory>

#include "warpindex/cpu_flat_index.hpp"
#include "warpindex/error.hpp"
#include "warpindex/index.hpp"

#if WARPINDEX_WITH_CUDA
#include "cuda/gpu_flat_index.hpp"
#endif

namespace warpindex {

std::unique_ptr<Index> make_flat_index(const IndexConfig& config) {
  config.validate();
  switch (config.device.type) {
    case DeviceType::kCpu:
      return std::make_unique<CpuFlatIndex>(config);
    case DeviceType::kCuda:
#if WARPINDEX_WITH_CUDA
      return std::make_unique<cuda::GpuFlatIndex>(config);
#else
      throw NotSupported("device '" + config.device.to_string() +
                         "' requested, but WarpIndex was built without CUDA. "
                         "Rebuild with -DWARPINDEX_ENABLE_CUDA=ON on a machine with the "
                         "CUDA toolkit, or use device='cpu'.");
#endif
  }
  throw InvalidArgument("unknown device type");
}

}  // namespace warpindex
