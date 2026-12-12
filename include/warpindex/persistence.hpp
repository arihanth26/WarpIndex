// SPDX-License-Identifier: MIT
//
// Index persistence (Phase 8).
//
// File format (little-endian, version 1):
//   "WARPIDX1" | u32 version | str kind | u64 dimension | i32 metric | payload
//   kind "flat":     vectors, ids, labels                      (live rows only)
//   kind "ivf_flat": IvfConfig, centroids, vectors, ids, labels
//   kind "ivf_pq":   IvfPqConfig, centroids, codebooks, codes, list ids,
//                    ids, labels, raw vectors (if kept)
// Deleted vectors are not written, so save + load compacts an index.
// A saved index can be loaded onto any device ("cpu", "cuda:0",
// "cuda:0,cuda:1" for a sharded flat index).
#pragma once

#include <memory>
#include <string>
#include <string_view>

#include "warpindex/config.hpp"
#include "warpindex/index.hpp"

namespace warpindex {

void save_index(const Index& index, const std::string& path);

/// `config` supplies runtime options (workspace, kernels); its dimension and
/// metric are taken from the file.
std::unique_ptr<Index> load_index(const std::string& path, std::string_view device,
                                  const IndexConfig& config = IndexConfig{});

}  // namespace warpindex
