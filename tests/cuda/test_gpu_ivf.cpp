// SPDX-License-Identifier: MIT
//
// GPU IVF-Flat: full probe equals exact search (within FP32 tolerance of the
// CPU oracle), recall on clustered data, k up to 512, padding when fewer
// candidates than k, and validation. Skipped (exit 77) without a GPU.
#include <cmath>
#include <set>
#include <string>
#include <vector>

#include "test_framework.hpp"
#include "test_util.hpp"
#include "warpindex/warpindex.hpp"

using namespace warpindex;

namespace {
void require_gpu() {
  if (cuda_device_count() == 0) WI_SKIP(cuda_unavailable_reason());
}

IndexConfig cfg(std::size_t d, Metric m, Device dev) {
  IndexConfig c;
  c.dimension = d;
  c.metric = m;
  c.device = dev;
  return c;
}

IvfConfig ivf(std::size_t nlist, std::size_t nprobe) {
  IvfConfig v;
  v.nlist = nlist;
  v.nprobe = nprobe;
  v.kmeans_iters = 6;
  return v;
}

SearchParams params(std::int64_t k, std::int64_t nprobe) {
  SearchParams p;
  p.k = k;
  p.nprobe = nprobe;
  return p;
}

double tol(Metric m, std::size_t d) {
  const double u = std::ldexp(1.0, -24);
  const double s = m == Metric::kL2 ? 4.0 * d : (m == Metric::kInnerProduct ? double(d) : 2.0);
  return 2.0 * (d + 2) * u * s + 1e-6;
}
}  // namespace

WI_TEST(gpu_full_probe_matches_exact) {
  require_gpu();
  const std::size_t n = 20000, d = 64, nq = 33, nlist = 50;
  const auto x = wi::random_matrix(n, d, 11);
  const auto q = wi::random_matrix(nq, d, 12);
  for (Metric m : {Metric::kL2, Metric::kInnerProduct, Metric::kCosine}) {
    auto g = make_ivf_flat_index(cfg(d, m, Device::cuda(0)), ivf(nlist, 4));
    g->train(wi::view(x, d));
    g->add(wi::view(x, d));
    CpuFlatIndex exact(d, m);
    exact.add(wi::view(x, d));
    for (std::int64_t k : {1, 10, 100, 512}) {
      const auto a = exact.search(wi::view(q, d), params(k, 0));
      const auto b = g->search(wi::view(q, d), params(k, static_cast<std::int64_t>(nlist)));
      std::size_t same = 0;
      for (std::size_t i = 0; i < a.ids.size(); ++i) {
        if (std::fabs(double(a.scores[i]) - b.scores[i]) > tol(m, d)) {
          WI_FAIL(metric_name(m) << " k=" << k << " slot " << i << ": " << a.scores[i] << " vs "
                                 << b.scores[i]);
        }
        same += a.ids[i] == b.ids[i];
      }
      WI_CHECK(same >= a.ids.size() * 99 / 100);
    }
  }
}

WI_TEST(gpu_recall_matches_cpu_reference_shape) {
  require_gpu();
  const std::size_t n = 50000, d = 32, nq = 64, k = 10;
  wi::SplitMix64 rng(5);
  std::vector<float> centres(100 * d), x(n * d);
  for (float& c : centres) c = rng.uniform(-10.0f, 10.0f);
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t c = rng.next() % 100;
    for (std::size_t j = 0; j < d; ++j) x[i * d + j] = centres[c * d + j] + 0.05f * rng.uniform();
  }
  std::vector<float> q(x.begin(), x.begin() + nq * d);
  for (float& v : q) v += 0.01f;
  auto g = make_ivf_flat_index(cfg(d, Metric::kL2, Device::cuda(0)), ivf(256, 16));
  g->train(wi::view(x, d));
  g->add(wi::view(x, d));
  CpuFlatIndex exact(d, Metric::kL2);
  exact.add(wi::view(x, d));
  const auto t = exact.search(wi::view(q, d), params(k, 0));
  const auto r = g->search(wi::view(q, d), params(k, 16));
  double hits = 0;
  for (std::size_t i = 0; i < nq; ++i) {
    std::set<idx_t> truth(t.ids.begin() + i * k, t.ids.begin() + (i + 1) * k);
    for (std::size_t j = 0; j < k; ++j) hits += truth.count(r.id(i, j));
  }
  WI_CHECK(hits / (nq * k) >= 0.9);
  WI_CHECK_EQ(g->stats().ntotal, n);
}

WI_TEST(gpu_padding_ids_incremental_add_reset) {
  require_gpu();
  const std::size_t d = 16;
  const auto x = wi::random_matrix(300, d, 21);
  auto g = make_ivf_flat_index(cfg(d, Metric::kL2, Device::cuda(0)), ivf(30, 1));
  WI_CHECK_THROWS_AS(g->add(wi::view(x, d)), InvalidArgument);
  g->train(wi::view(x, d));
  std::vector<idx_t> ids(300);
  for (std::size_t i = 0; i < 300; ++i) ids[i] = static_cast<idx_t>(1000 - i);
  g->add_with_ids(MatrixView{x.data(), 150, d}, IdView{ids.data(), 150});
  g->add_with_ids(MatrixView{x.data() + 150 * d, 150, d}, IdView{ids.data() + 150, 150});  // rebuild path
  CpuFlatIndex exact(d, Metric::kL2);
  exact.add_with_ids(wi::view(x, d), IdView{ids.data(), 300});
  const auto a = exact.search(MatrixView{x.data(), 5, d}, params(400, 0));
  const auto b = g->search(MatrixView{x.data(), 5, d}, params(400, 30));  // k > n: padded
  for (std::size_t i = 0; i < a.ids.size(); ++i) {
    WI_CHECK_EQ(a.ids[i] == kInvalidId, b.ids[i] == kInvalidId);
    WI_CHECK(std::fabs(double(a.scores[i]) - b.scores[i]) <= tol(Metric::kL2, d) || std::isinf(a.scores[i]));
  }
  WI_CHECK_THROWS_AS(g->search(MatrixView{x.data(), 1, d}, params(513, 1)), NotSupported);
  g->reset();
  WI_CHECK_EQ(g->size(), 0u);
  const auto e = g->search(MatrixView{x.data(), 1, d}, params(3, 1));
  WI_CHECK_EQ(e.ids[0], kInvalidId);
}

int main(int argc, char** argv) {
  return wi::run_all(argc, argv);
}
