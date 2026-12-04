// SPDX-License-Identifier: MIT
//
// Minimal C++ usage of the WarpIndex public API.
//   ./warpindex_example_quickstart [cpu|cuda:0]
#include <cstdio>
#include <random>
#include <vector>

#include "warpindex/warpindex.hpp"

int main(int argc, char** argv) {
  const std::size_t n = 10000, d = 128, nq = 4;
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> uni(0.0f, 1.0f);
  std::vector<float> vectors(n * d), queries(nq * d);
  for (float& x : vectors) x = uni(rng);
  for (float& x : queries) x = uni(rng);

  warpindex::IndexConfig cfg;
  cfg.dimension = d;
  cfg.metric = warpindex::Metric::kL2;
  cfg.device = warpindex::Device::parse(argc > 1 ? argv[1] : "cpu");

  try {
    auto index = warpindex::make_flat_index(cfg);
    index->add(warpindex::MatrixView{vectors.data(), n, d});
    warpindex::SearchParams params;
    params.k = 5;
    const auto result = index->search(warpindex::MatrixView{queries.data(), nq, d}, params);
    for (std::size_t q = 0; q < result.num_queries; ++q) {
      std::printf("query %zu:", q);
      for (std::size_t j = 0; j < result.k; ++j) {
        std::printf(" (%lld, %.4f)", static_cast<long long>(result.id(q, j)), result.score(q, j));
      }
      std::printf("\n");
    }
  } catch (const warpindex::Error& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
