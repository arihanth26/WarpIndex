// SPDX-License-Identifier: MIT
//
// Deterministic, platform-independent test data helpers. std::*_distribution
// output is implementation-defined, so we use SplitMix64 directly to make the
// same seed produce the same data with every compiler/standard library.
#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include "warpindex/cpu_flat_index.hpp"
#include "warpindex/matrix.hpp"

namespace wi {

class SplitMix64 {
 public:
  explicit SplitMix64(std::uint64_t seed) : state_(seed) {}
  std::uint64_t next() {
    std::uint64_t z = (state_ += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  /// Uniform float in [lo, hi) with 24 bits of randomness.
  float uniform(float lo = -1.0f, float hi = 1.0f) {
    const float u = static_cast<float>(next() >> 40) * (1.0f / 16777216.0f);
    return lo + (hi - lo) * u;
  }

 private:
  std::uint64_t state_;
};

/// Row-major (rows x cols) matrix with uniform values in [-1, 1).
inline std::vector<float> random_matrix(std::size_t rows, std::size_t cols, std::uint64_t seed) {
  SplitMix64 rng(seed);
  std::vector<float> m(rows * cols);
  for (float& x : m) x = rng.uniform();
  return m;
}

inline warpindex::MatrixView view(const std::vector<float>& m, std::size_t cols) {
  return warpindex::MatrixView{m.data(), cols ? m.size() / cols : 0, cols};
}

/// Independent brute-force oracle: scores every vector and fully sorts with
/// std::stable_sort (score order, then ID). Returns the top-k (score, id).
inline std::vector<std::pair<float, warpindex::idx_t>> brute_force_topk(
    warpindex::Metric metric, const float* query, const std::vector<float>& base,
    const std::vector<warpindex::idx_t>& ids, std::size_t dim, std::size_t k) {
  std::vector<std::pair<float, warpindex::idx_t>> all;
  const std::size_t n = ids.size();
  for (std::size_t i = 0; i < n; ++i) {
    all.emplace_back(warpindex::reference::score(metric, query, base.data() + i * dim, dim), ids[i]);
  }
  std::stable_sort(all.begin(), all.end(), [metric](const auto& a, const auto& b) {
    return warpindex::reference::ranks_before(metric, a.first, a.second, b.first, b.second);
  });
  all.resize(std::min(k, n));
  return all;
}

}  // namespace wi
