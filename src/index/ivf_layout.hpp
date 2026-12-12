// SPDX-License-Identifier: MIT
//
// Inverted-list layout shared by the GPU IVF indexes (internal, host-only).
// Rows are grouped by list (stable counting sort), and every row gets its
// global rank in ascending-ID order so (score, rank) ordering reproduces the
// (score, ID) tie-break on the device.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

#include "warpindex/error.hpp"
#include "warpindex/types.hpp"

namespace warpindex::detail {

struct ListLayout {
  std::vector<std::int64_t> offsets;      ///< nlist + 1
  std::vector<std::size_t> order;         ///< list position -> row
  std::vector<std::int32_t> rank_at_pos;  ///< list position -> global rank
  std::vector<idx_t> ids_by_rank;         ///< ascending IDs
  std::vector<std::size_t> sizes;         ///< rows per list
  std::int64_t max_list = 0;
};

inline ListLayout build_list_layout(const std::vector<std::int32_t>& list_of, const std::vector<idx_t>& ids,
                                    std::size_t nlist) {
  const std::size_t n = list_of.size();
  if (n > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
    throw ResourceLimitExceeded("GPU IVF supports at most 2^31-1 vectors");
  }
  ListLayout L;
  L.offsets.assign(nlist + 1, 0);
  for (std::int32_t l : list_of) ++L.offsets[static_cast<std::size_t>(l) + 1];
  for (std::size_t l = 0; l < nlist; ++l) L.offsets[l + 1] += L.offsets[l];
  std::vector<std::int64_t> cursor(L.offsets.begin(), L.offsets.end() - 1);
  L.order.resize(n);
  for (std::size_t r = 0; r < n; ++r) L.order[static_cast<std::size_t>(cursor[list_of[r]]++)] = r;
  std::vector<std::size_t> by_id(n);
  std::iota(by_id.begin(), by_id.end(), 0);
  std::sort(by_id.begin(), by_id.end(), [&ids](std::size_t a, std::size_t b) { return ids[a] < ids[b]; });
  std::vector<std::int32_t> rank_of_row(n);
  L.ids_by_rank.resize(n);
  for (std::size_t r = 0; r < n; ++r) {
    rank_of_row[by_id[r]] = static_cast<std::int32_t>(r);
    L.ids_by_rank[r] = ids[by_id[r]];
  }
  L.rank_at_pos.resize(n);
  for (std::size_t i = 0; i < n; ++i) L.rank_at_pos[i] = rank_of_row[L.order[i]];
  L.sizes.resize(nlist);
  for (std::size_t l = 0; l < nlist; ++l) {
    L.sizes[l] = static_cast<std::size_t>(L.offsets[l + 1] - L.offsets[l]);
    L.max_list = std::max<std::int64_t>(L.max_list, L.offsets[l + 1] - L.offsets[l]);
  }
  return L;
}

}  // namespace warpindex::detail
