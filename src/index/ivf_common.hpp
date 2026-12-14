// SPDX-License-Identifier: MIT
//
// Helpers shared by the IVF indexes (internal).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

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

/// Phase 6, filter-aware probing: per-list label histogram (nlist x 64).
/// allowed(l, mask) = vectors in list l whose label is in mask.
class ListLabelHist {
 public:
  void reset(std::size_t nlist) { h_.assign(nlist * 64, 0); }
  void add(std::size_t list, std::int32_t label) {
    if (label >= 0) ++h_[list * 64 + static_cast<std::size_t>(label)];
  }
  std::int64_t allowed(std::size_t list, std::uint64_t mask) const {
    std::int64_t s = 0;
    for (std::uint64_t m = mask; m; m &= m - 1)
      s += h_[list * 64 + static_cast<std::size_t>(__builtin_ctzll(m))];
    return s;
  }

 private:
  std::vector<std::int64_t> h_;
};

/// How many coarse candidates a filtered search examines (filter-aware probing).
inline std::size_t filtered_candidates(std::size_t nprobe, std::size_t nlist) {
  return std::min(nlist, std::max<std::size_t>(nprobe * 16, 256));
}

/// Chooses the lists to probe for one query from its coarse candidates
/// (`ncand`, best first). Unfiltered (hist == nullptr): the first nprobe,
/// trimmed by the adaptive rule. Filtered: the first nprobe candidates that
/// contain at least one allowed vector (lists with none are skipped), then the
/// adaptive rule over the chosen lists' scores. Writes the lists to `out` and
/// returns how many were chosen (0 if no candidate holds an allowed vector).
inline std::size_t select_probes(Metric metric, const float* cand_scores, const idx_t* cand_ids,
                                 std::size_t ncand, std::size_t nprobe, double ratio,
                                 const ListLabelHist* hist, std::uint64_t mask, std::int32_t* out) {
  std::vector<float> chosen_scores;
  chosen_scores.reserve(nprobe);
  std::size_t c = 0;
  for (std::size_t i = 0; i < ncand && c < nprobe; ++i) {
    if (cand_ids[i] < 0) break;
    if (hist != nullptr && hist->allowed(static_cast<std::size_t>(cand_ids[i]), mask) == 0) continue;
    out[c++] = static_cast<std::int32_t>(cand_ids[i]);
    chosen_scores.push_back(cand_scores[i]);
  }
  return c == 0 ? 0 : adaptive_probe_count(metric, chosen_scores.data(), c, ratio);
}

inline void validate_ivf_params(const SearchParams& p) {
  if (p.nprobe < 0) throw InvalidArgument("nprobe must be >= 0");
  if (!(p.adaptive_ratio >= 0.0) || !std::isfinite(p.adaptive_ratio)) {
    throw InvalidArgument("adaptive_ratio must be a finite value >= 0");
  }
  if (p.rerank < 0) throw InvalidArgument("rerank must be >= 0");
  if ((p.query_tags == nullptr) != (p.query_tag_stride == 0) || p.query_tag_stride < 0 ||
      p.query_tag_stride > kMaxQueryTags) {
    throw InvalidArgument("query_tags needs 1 <= query_tag_stride <= " + std::to_string(kMaxQueryTags) +
                          " (and stride 0 without tags)");
  }
  if (!(p.tag_exact_fraction >= 0.0) || !std::isfinite(p.tag_exact_fraction)) {
    throw InvalidArgument("tag_exact_fraction must be a finite value >= 0");
  }
}

}  // namespace warpindex::detail
