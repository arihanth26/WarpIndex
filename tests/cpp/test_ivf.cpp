// SPDX-License-Identifier: MIT
//
// CPU reference IVF-Flat: training determinism, list partitioning, exactness
// at nprobe == nlist, recall on clustered data, validation.
#include <algorithm>
#include <numeric>
#include <set>
#include <vector>

#include "index/kmeans.hpp"
#include "test_framework.hpp"
#include "test_util.hpp"
#include "warpindex/warpindex.hpp"

using namespace warpindex;

namespace {
const Metric kAllMetrics[] = {Metric::kL2, Metric::kInnerProduct, Metric::kCosine};

IndexConfig cfg(std::size_t d, Metric m) {
  IndexConfig c;
  c.dimension = d;
  c.metric = m;
  return c;
}

IvfConfig ivf(std::size_t nlist, std::size_t nprobe) {
  IvfConfig v;
  v.nlist = nlist;
  v.nprobe = nprobe;
  v.kmeans_iters = 8;
  return v;
}

SearchParams params(std::int64_t k, std::int64_t nprobe = 0) {
  SearchParams p;
  p.k = k;
  p.nprobe = nprobe;
  return p;
}

// Well-separated Gaussian clusters: centres in [-10, 10]^d, spread 0.05.
std::vector<float> clustered(std::size_t n, std::size_t d, std::size_t clusters, std::uint64_t seed) {
  wi::SplitMix64 rng(seed);
  std::vector<float> centres(clusters * d), out(n * d);
  for (float& c : centres) c = rng.uniform(-10.0f, 10.0f);
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t c = static_cast<std::size_t>(rng.next() % clusters);
    for (std::size_t j = 0; j < d; ++j) out[i * d + j] = centres[c * d + j] + 0.05f * rng.uniform();
  }
  return out;
}
}  // namespace

WI_TEST(kmeans_is_deterministic_and_needs_enough_points) {
  const auto x = wi::random_matrix(500, 8, 1);
  auto assign = [](MatrixView p, MatrixView c, std::vector<std::int64_t>& l) {
    detail::assign_cpu(Metric::kL2, p, c, l);
  };
  const auto a = detail::kmeans_train(wi::view(x, 8), 16, Metric::kL2, 5, 7, 400, assign);
  const auto b = detail::kmeans_train(wi::view(x, 8), 16, Metric::kL2, 5, 7, 400, assign);
  const auto c = detail::kmeans_train(wi::view(x, 8), 16, Metric::kL2, 5, 8, 400, assign);
  WI_CHECK(a == b);
  WI_CHECK(a != c);
  WI_CHECK_EQ(a.size(), 16u * 8u);
  WI_CHECK_THROWS_AS(detail::kmeans_train(wi::view(x, 8), 600, Metric::kL2, 1, 1, 1000, assign),
                     InvalidArgument);
}

WI_TEST(lists_partition_all_vectors) {
  const std::size_t n = 3000, d = 12;
  const auto x = wi::random_matrix(n, d, 2);
  IvfFlatIndex index(cfg(d, Metric::kL2), ivf(32, 4));
  index.train(wi::view(x, d));
  index.add(wi::view(x, d));
  const auto sizes = index.list_sizes();
  WI_CHECK_EQ(sizes.size(), 32u);
  WI_CHECK_EQ(std::accumulate(sizes.begin(), sizes.end(), std::size_t{0}), n);
  WI_CHECK_EQ(index.centroids().size(), 32u * d);
}

WI_TEST(full_probe_equals_exact_search) {
  const std::size_t n = 2500, d = 20, nq = 11;
  const auto x = wi::random_matrix(n, d, 3);
  const auto q = wi::random_matrix(nq, d, 4);
  std::vector<idx_t> ids(n);
  for (std::size_t i = 0; i < n; ++i) ids[i] = static_cast<idx_t>((i * 7919) % (5 * n));
  for (Metric m : kAllMetrics) {
    IvfFlatIndex index(cfg(d, m), ivf(25, 3));
    index.train(wi::view(x, d));
    index.add_with_ids(wi::view(x, d), IdView{ids.data(), n});
    CpuFlatIndex exact(d, m);
    exact.add_with_ids(wi::view(x, d), IdView{ids.data(), n});
    for (std::int64_t k : {1, 10, 100, 3000}) {
      const auto a = exact.search(wi::view(q, d), params(k));
      const auto b = index.search(wi::view(q, d), params(k, 25));
      const auto c = index.search(wi::view(q, d), params(k, 1000));  // clamped to nlist
      for (std::size_t i = 0; i < a.ids.size(); ++i) {
        WI_CHECK_EQ(a.ids[i], b.ids[i]);
        WI_CHECK_EQ(a.scores[i], b.scores[i]);
        WI_CHECK_EQ(a.ids[i], c.ids[i]);
      }
    }
  }
}

WI_TEST(recall_on_clustered_data) {
  const std::size_t n = 6000, d = 16, nq = 50, k = 10;
  const auto x = clustered(n, d, 40, 5);
  const auto q = clustered(nq, d, 40, 5);  // same centres (same seed), new points from the same mixture
  IvfFlatIndex index(cfg(d, Metric::kL2), ivf(64, 4));
  index.train(wi::view(x, d));
  index.add(wi::view(x, d));
  CpuFlatIndex exact(d, Metric::kL2);
  exact.add(wi::view(x, d));
  const auto a = exact.search(wi::view(q, d), params(k));
  const auto b = index.search(wi::view(q, d), params(k, 8));
  double hits = 0;
  for (std::size_t i = 0; i < nq; ++i) {
    std::set<idx_t> truth(a.ids.begin() + i * k, a.ids.begin() + (i + 1) * k);
    for (std::size_t j = 0; j < k; ++j) hits += truth.count(b.id(i, j));
  }
  WI_CHECK(hits / (nq * k) >= 0.9);
}

WI_TEST(nprobe_monotone_candidates_and_validation) {
  const std::size_t n = 1000, d = 8;
  const auto x = wi::random_matrix(n, d, 6);
  IvfFlatIndex index(cfg(d, Metric::kL2), ivf(16, 2));
  WI_CHECK_THROWS_AS(index.add(wi::view(x, d)), InvalidArgument);  // untrained
  const auto small = wi::random_matrix(10, d, 7);
  WI_CHECK_THROWS_AS(index.train(wi::view(small, d)), InvalidArgument);  // fewer points than nlist
  index.train(wi::view(x, d));
  index.add(wi::view(x, d));
  WI_CHECK_THROWS_AS(index.train(wi::view(x, d)), InvalidArgument);  // not empty
  WI_CHECK_THROWS_AS(index.set_nprobe(0), InvalidArgument);
  // Probing more lists can only add candidates: the best score never gets worse.
  const auto q = wi::random_matrix(5, d, 8);
  float prev[5];
  for (std::int64_t np : {1, 2, 4, 8, 16}) {
    const auto r = index.search(wi::view(q, d), params(1, np));
    for (std::size_t i = 0; i < 5; ++i) {
      if (np > 1) WI_CHECK(r.score(i, 0) <= prev[i]);
      prev[i] = r.score(i, 0);
    }
  }
  index.reset();
  WI_CHECK_EQ(index.size(), 0u);
  WI_CHECK(index.is_trained());
}

WI_TEST(factory_cpu_and_cuda_in_cpu_build) {
  auto cpu = make_ivf_flat_index(cfg(4, Metric::kL2), ivf(4, 1));
  WI_CHECK(cpu->device() == Device::cpu());
  if (!built_with_cuda()) {
    IndexConfig c = cfg(4, Metric::kL2);
    c.device = Device::cuda(0);
    WI_CHECK_THROWS_AS(make_ivf_flat_index(c, ivf(4, 1)), NotSupported);
  }
}

int main(int argc, char** argv) {
  return wi::run_all(argc, argv);
}
