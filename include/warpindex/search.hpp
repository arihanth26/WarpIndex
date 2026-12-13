// SPDX-License-Identifier: MIT
//
// Search results.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "warpindex/types.hpp"

namespace warpindex {

/// Optional per-phase timings (milliseconds) collected by the CUDA backend
/// with CUDA events when SearchParams::collect_timings is true. All values are
/// summed over the query tiles of one search call. A value < 0 means "not
/// measured" (the CPU backend never fills these).
struct SearchTimings {
  double h2d_ms = -1.0;       ///< Query upload (host -> device).
  double distance_ms = -1.0;  ///< Distance / similarity kernels.
  double topk_ms = -1.0;      ///< Top-K selection (sort + gather).
  double d2h_ms = -1.0;       ///< Result download (device -> host).
  int num_tiles = 0;          ///< Number of query tiles executed.
  double merge_ms = -1.0;     ///< Multi-device indexes: host merge of shard results.
};

/// Result of searching `num_queries` queries for `k` neighbours each.
///
/// Layout: row-major (num_queries x k). Row q holds the neighbours of query q
/// ordered best-first:
///   * L2: ascending squared distance;
///   * inner product / cosine: descending similarity;
///   * equal scores: ascending ID (deterministic tie-break).
/// Slots beyond the number of indexed vectors are padded with
/// (worst_score(metric), kInvalidId).
struct SearchResult {
  std::size_t num_queries = 0;
  std::size_t k = 0;
  std::vector<float> scores;  ///< num_queries * k
  std::vector<idx_t> ids;     ///< num_queries * k
  SearchTimings timings{};

  float score(std::size_t q, std::size_t j) const { return scores[q * k + j]; }
  idx_t id(std::size_t q, std::size_t j) const { return ids[q * k + j]; }
};

}  // namespace warpindex
