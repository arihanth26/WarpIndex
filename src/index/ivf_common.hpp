// SPDX-License-Identifier: MIT
//
// Helpers shared by the IVF indexes (internal).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "warpindex/config.hpp"
#include "warpindex/error.hpp"
#include "warpindex/types.hpp"

namespace warpindex::detail {

/// Number of lists to probe for one query (Phase 5). `scores` holds the
/// query's `nprobe` best centroid scores, best first. ratio <= 0: nprobe.
inline std::size_t adaptive_probe_count(Metric metric, const float* scores, std::size_t nprobe,
                                        double ratio) {
  if (ratio <= 0.0 || nprobe <= 1) return nprobe;
  const double best = scores[0];
  std::size_t c = 1;
  for (; c < nprobe; ++c) {
    const double s = scores[c];
    const bool keep = metric == Metric::kL2 ? s <= best * (1.0 + ratio) : s >= best - ratio * std::fabs(best);
    if (!keep) break;
  }
  return c;
}

inline void validate_ivf_params(const SearchParams& p) {
  if (p.nprobe < 0) throw InvalidArgument("nprobe must be >= 0");
  if (!(p.adaptive_ratio >= 0.0) || !std::isfinite(p.adaptive_ratio)) {
    throw InvalidArgument("adaptive_ratio must be a finite value >= 0");
  }
  if (p.rerank < 0) throw InvalidArgument("rerank must be >= 0");
}

}  // namespace warpindex::detail
