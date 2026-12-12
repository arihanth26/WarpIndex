// SPDX-License-Identifier: MIT
//
// Out-of-core exact search (Phase 3: hierarchical memory).
//
// Vectors live in host memory (pinned RAM) or in a file (e.g. on NVMe), never
// all on the GPU. A search streams fixed-size chunks to the device through two
// buffers on two CUDA streams, so the upload of chunk i + 1 overlaps the
// scoring and selection of chunk i; per-chunk top-k lists are merged exactly
// on the host. Results equal a resident flat index (same (score, ID) order).
//
// Device memory: about 2 * chunk_rows * (4d + 24) bytes plus the per-query
// workspace, independent of the index size.
#pragma once

#include <cstddef>
#include <memory>
#include <string>

#include "warpindex/config.hpp"
#include "warpindex/index.hpp"

namespace warpindex {

struct StreamingConfig {
  std::size_t chunk_rows = std::size_t{1} << 20;  ///< vectors per streamed chunk
  /// "" = pinned host RAM. Otherwise a file path (created/truncated) holding
  /// the vectors; chunks are read with pread into pinned staging buffers.
  std::string storage_path;
  /// File tier only: drop each chunk from the OS page cache after reading,
  /// so repeated searches measure the storage device rather than RAM.
  bool drop_page_cache = false;
};

/// Bytes moved and time spent by the last search (for bandwidth studies).
struct StreamingStats {
  std::size_t chunks = 0;
  std::size_t bytes_h2d = 0;
  double wall_ms = 0.0;
  double read_ms = 0.0;  ///< file tier: time in pread
};

class StreamingIndex : public Index {
 public:
  virtual const StreamingConfig& streaming_config() const noexcept = 0;
  virtual StreamingStats last_stats() const = 0;
};

/// CUDA only (NotSupported in a CPU-only build or for a CPU device).
std::unique_ptr<StreamingIndex> make_streaming_flat_index(const IndexConfig& config,
                                                          const StreamingConfig& sc);

}  // namespace warpindex
