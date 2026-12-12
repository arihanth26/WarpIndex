// SPDX-License-Identifier: MIT
// CPU-only builds: the streaming index needs CUDA.
#include "warpindex/error.hpp"
#include "warpindex/streaming_index.hpp"

namespace warpindex {
std::unique_ptr<StreamingIndex> make_streaming_flat_index(const IndexConfig& config, const StreamingConfig&) {
  config.validate();
  throw NotSupported("the streaming (out-of-core) index needs a CUDA build (-DWARPINDEX_ENABLE_CUDA=ON)");
}
}  // namespace warpindex
