// SPDX-License-Identifier: MIT
#include "index/kmeans.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <string>

#include "warpindex/cpu_flat_index.hpp"
#include "warpindex/error.hpp"

namespace warpindex::detail {

namespace {
std::uint64_t splitmix(std::uint64_t& s) {
  std::uint64_t z = (s += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}
}  // namespace

void assign_cpu(Metric metric, MatrixView points, MatrixView centroids, std::vector<std::int64_t>& labels) {
  labels.assign(points.rows, 0);
  for (std::size_t i = 0; i < points.rows; ++i) {
    std::int64_t best = 0;
    float best_s = reference::score(metric, points.row(i), centroids.row(0), points.cols);
    for (std::size_t c = 1; c < centroids.rows; ++c) {
      const float s = reference::score(metric, points.row(i), centroids.row(c), points.cols);
      if (reference::ranks_before(metric, s, static_cast<idx_t>(c), best_s, best)) {
        best = static_cast<std::int64_t>(c);
        best_s = s;
      }
    }
    labels[i] = best;
  }
}

std::vector<float> kmeans_train(MatrixView x, std::size_t k, Metric metric, int iters, std::uint64_t seed,
                                std::size_t max_points, const AssignFn& assign) {
  const std::size_t d = x.cols;
  const std::size_t m = std::min(x.rows, max_points);
  if (k == 0) throw InvalidArgument("k-means: nlist must be >= 1");
  if (m < k) {
    throw InvalidArgument("k-means: need at least nlist = " + std::to_string(k) + " training vectors (got " +
                          std::to_string(m) + ")");
  }
  // Seeded partial Fisher-Yates: the first m entries of a shuffle of [0, n).
  std::vector<std::size_t> idx(x.rows);
  std::iota(idx.begin(), idx.end(), 0);
  std::uint64_t s = seed;
  for (std::size_t i = 0; i < m; ++i) {
    const std::size_t j = i + static_cast<std::size_t>(splitmix(s) % (x.rows - i));
    std::swap(idx[i], idx[j]);
  }
  std::vector<float> sample(m * d);
  for (std::size_t i = 0; i < m; ++i) std::copy(x.row(idx[i]), x.row(idx[i]) + d, sample.begin() + i * d);
  const MatrixView pts{sample.data(), m, d};

  std::vector<float> cent(sample.begin(), sample.begin() + k * d);
  auto normalise = [&](float* v) {
    double nn = 0.0;
    for (std::size_t j = 0; j < d; ++j) nn += static_cast<double>(v[j]) * v[j];
    if (nn > 0.0) {
      const double inv = 1.0 / std::sqrt(nn);
      for (std::size_t j = 0; j < d; ++j) v[j] = static_cast<float>(v[j] * inv);
    }
  };
  if (metric == Metric::kCosine) {
    for (std::size_t c = 0; c < k; ++c) normalise(cent.data() + c * d);
  }

  std::vector<std::int64_t> labels;
  std::vector<double> sums(k * d);
  std::vector<std::size_t> counts(k);
  for (int it = 0; it < iters; ++it) {
    assign(pts, MatrixView{cent.data(), k, d}, labels);
    std::fill(sums.begin(), sums.end(), 0.0);
    std::fill(counts.begin(), counts.end(), 0);
    for (std::size_t i = 0; i < m; ++i) {
      const auto c = static_cast<std::size_t>(labels[i]);
      ++counts[c];
      for (std::size_t j = 0; j < d; ++j) sums[c * d + j] += pts.row(i)[j];
    }
    for (std::size_t c = 0; c < k; ++c) {
      if (counts[c] == 0) continue;  // empty cluster keeps its centroid
      for (std::size_t j = 0; j < d; ++j) {
        cent[c * d + j] = static_cast<float>(sums[c * d + j] / static_cast<double>(counts[c]));
      }
      if (metric == Metric::kCosine) normalise(cent.data() + c * d);
    }
  }
  return cent;
}

}  // namespace warpindex::detail
