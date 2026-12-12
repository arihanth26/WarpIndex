// SPDX-License-Identifier: MIT
// Shared helpers for the Phase 2-8 tests.
#pragma once

#include <cstdio>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "test_util.hpp"
#include "warpindex/warpindex.hpp"

namespace wi {

// Gaussian-ish clusters: centres in [-10, 10]^d, spread 0.05.
inline std::vector<float> clustered(std::size_t n, std::size_t d, std::size_t clusters, std::uint64_t seed,
                                    std::uint64_t centre_seed = 777) {
  SplitMix64 crng(centre_seed), rng(seed);
  std::vector<float> centres(clusters * d), out(n * d);
  for (float& c : centres) c = crng.uniform(-10.0f, 10.0f);
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t c = static_cast<std::size_t>(rng.next() % clusters);
    for (std::size_t j = 0; j < d; ++j) out[i * d + j] = centres[c * d + j] + 0.05f * rng.uniform();
  }
  return out;
}

inline double recall(const warpindex::SearchResult& found, const warpindex::SearchResult& truth) {
  const std::size_t k = truth.k;
  double hits = 0, total = 0;
  for (std::size_t q = 0; q < truth.num_queries; ++q) {
    std::set<warpindex::idx_t> t;
    for (std::size_t j = 0; j < k; ++j) {
      if (truth.id(q, j) != warpindex::kInvalidId) t.insert(truth.id(q, j));
    }
    for (std::size_t j = 0; j < found.k; ++j) hits += t.count(found.id(q, j));
    total += static_cast<double>(t.size());
  }
  return total == 0 ? 1.0 : hits / total;
}

inline warpindex::SearchParams sp(std::int64_t k, std::int64_t nprobe = 0,
                                  std::uint64_t mask = warpindex::kAllLabels) {
  warpindex::SearchParams p;
  p.k = k;
  p.nprobe = nprobe;
  p.label_mask = mask;
  return p;
}

inline std::string temp_path(const std::string& name) {
  return std::string(std::getenv("TMPDIR") ? std::getenv("TMPDIR") : "/tmp") + "/warpindex_test_" + name;
}

}  // namespace wi
