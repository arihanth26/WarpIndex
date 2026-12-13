// SPDX-License-Identifier: MIT
//
// GPU correctness: the CUDA flat index must match the CPU reference index.
// Skipped (exit 77) when no CUDA device is visible.
//
// STATUS: correctness-validated on NVIDIA V100 (sm_70) and H100 (sm_90), PACE ICE,
// 2026-12-12. Performance not yet characterised. See docs/DEVELOPMENT_STATUS.md.
//
// Comparison policy (see docs/experiments/METRIC_DEFINITIONS.md):
//   The GPU accumulates in FP32 (FMA, sequential over d); the CPU oracle
//   accumulates in double and rounds once. For a pair (q, x) the GPU score may
//   differ from the oracle by at most
//       tol = 2 * (d + 2) * u * S + 1e-6,   u = 2^-24,
//   where S is the sum of absolute terms (sum |q_i - x_i|^2 for L2,
//   sum |q_i x_i| for IP, sum |q_i x_i| / (|q||x|) + 1 for cosine). This is the
//   standard gamma_d bound for recursive summation with a 2x safety factor.
//   Positions j must then satisfy:
//     * |gpu_score[j] - cpu_score[j]| <= tol, and
//     * gpu_id[j] == cpu_id[j], OR the oracle score of gpu_id[j] is within
//       tol of cpu_score[j] (a legitimate near-tie that FP32 rounding may
//       reorder).
#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <vector>

#include "cuda/gpu_flat_index.hpp"
#include "test_framework.hpp"
#include "test_util.hpp"
#include "warpindex/warpindex.hpp"

using namespace warpindex;

namespace {

void require_gpu() {
  if (cuda_device_count() == 0) WI_SKIP(cuda_unavailable_reason());
}

const Metric kAllMetrics[] = {Metric::kL2, Metric::kInnerProduct, Metric::kCosine};
const DistanceKernel kAllKernels[] = {DistanceKernel::kNaive, DistanceKernel::kTiled};
const TopKAlgorithm kAllTopK[] = {TopKAlgorithm::kSort, TopKAlgorithm::kBitonic, TopKAlgorithm::kFused};

IndexConfig gpu_config(std::size_t d, Metric m) {
  IndexConfig c;
  c.dimension = d;
  c.metric = m;
  c.device = Device::cuda(0);
  return c;
}

SearchParams with_k(std::int64_t k) {
  SearchParams p;
  p.k = k;
  return p;
}

double pair_tolerance(Metric m, const float* a, const float* b, std::size_t d) {
  const double u = std::ldexp(1.0, -24);
  double s = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < d; ++i) {
    const double x = a[i], y = b[i];
    if (m == Metric::kL2) {
      s += (x - y) * (x - y);
    } else {
      s += std::fabs(x * y);
    }
    na += x * x;
    nb += y * y;
  }
  if (m == Metric::kCosine) s = (na > 0 && nb > 0 ? s / std::sqrt(na * nb) : 0.0) + 1.0;
  return 2.0 * (static_cast<double>(d) + 2.0) * u * s + 1e-6;
}

struct Dataset {
  std::size_t d;
  std::vector<float> base;
  std::vector<idx_t> ids;
  std::unordered_map<idx_t, std::size_t> row_of;
};

void expect_match(Metric m, const Dataset& ds, const std::vector<float>& queries, const SearchResult& cpu,
                  const SearchResult& gpu) {
  WI_CHECK_EQ(gpu.num_queries, cpu.num_queries);
  WI_CHECK_EQ(gpu.k, cpu.k);
  for (std::size_t q = 0; q < cpu.num_queries; ++q) {
    const float* qv = queries.data() + q * ds.d;
    for (std::size_t j = 0; j < cpu.k; ++j) {
      const idx_t cid = cpu.id(q, j), gid = gpu.id(q, j);
      if (cid == kInvalidId) {
        WI_CHECK_EQ(gid, kInvalidId);
        WI_CHECK_EQ(gpu.score(q, j), cpu.score(q, j));
        continue;
      }
      const double tol = pair_tolerance(m, qv, ds.base.data() + ds.row_of.at(cid) * ds.d, ds.d);
      WI_CHECK_NEAR(gpu.score(q, j), cpu.score(q, j), tol, 0.0);
      if (gid != cid) {
        WI_CHECK(gid != kInvalidId && ds.row_of.count(gid) == 1);
        const float oracle = reference::score(m, qv, ds.base.data() + ds.row_of.at(gid) * ds.d, ds.d);
        WI_CHECK_NEAR(oracle, cpu.score(q, j), tol, 0.0);
      }
    }
  }
}

Dataset make_dataset(std::size_t n, std::size_t d, std::uint64_t seed, bool shuffled_ids) {
  Dataset ds{d, wi::random_matrix(n, d, seed), std::vector<idx_t>(n), {}};
  for (std::size_t i = 0; i < n; ++i) {
    ds.ids[i] = shuffled_ids ? static_cast<idx_t>((i * 7919) % (n * 3) + 5) : static_cast<idx_t>(i);
    ds.row_of[ds.ids[i]] = i;
  }
  return ds;
}

void check_against_cpu(std::size_t n, std::size_t d, std::size_t nq, std::size_t k, Metric m,
                       std::size_t workspace = std::size_t{512} << 20, int block = 256) {
  const Dataset ds = make_dataset(n, d, 1000 + n + d, /*shuffled_ids=*/true);
  const auto queries = wi::random_matrix(nq, d, 2000 + nq);
  CpuFlatIndex cpu(d, m);
  cpu.add_with_ids(wi::view(ds.base, d), IdView{ds.ids.data(), ds.ids.size()});
  const auto rc = cpu.search(wi::view(queries, d), with_k(static_cast<std::int64_t>(k)));
  for (DistanceKernel kern : kAllKernels) {  // every GPU check runs on every kernel x top-k pair
    for (TopKAlgorithm topk : kAllTopK) {
      IndexConfig cfg = gpu_config(d, m);
      cfg.max_workspace_bytes = workspace;
      cfg.cuda_block_size = block;
      cfg.distance_kernel = kern;
      cfg.topk_algorithm = topk;
      cuda::GpuFlatIndex gpu(cfg);
      gpu.add_with_ids(wi::view(ds.base, d), IdView{ds.ids.data(), ds.ids.size()});
      const auto rg = gpu.search(wi::view(queries, d), with_k(static_cast<std::int64_t>(k)));
      expect_match(m, ds, queries, rc, rg);
    }
  }
}

}  // namespace

// The tiled kernel performs the same FMA sequence as the naive kernel, so all
// scores (and therefore the full ordering) must be bit-identical. Shapes cover
// partial vector tiles (n % 64), partial query tiles (nq % 32, nq > 32),
// partial dimension steps (d % 32) and d < 32.
WI_TEST(tiled_kernel_bit_identical_to_naive) {
  require_gpu();
  const std::size_t shapes[][3] = {{777, 129, 37}, {64, 32, 32}, {65, 33, 33}, {1000, 1, 70}, {130, 1537, 5}};
  for (const auto& sh : shapes) {
    const std::size_t n = sh[0], d = sh[1], nq = sh[2];
    const auto base = wi::random_matrix(n, d, 11 + n);
    const auto queries = wi::random_matrix(nq, d, 13 + nq);
    for (Metric m : kAllMetrics) {
      SearchResult r[2];
      for (int v = 0; v < 2; ++v) {
        IndexConfig cfg = gpu_config(d, m);
        cfg.distance_kernel = kAllKernels[v];
        cuda::GpuFlatIndex gpu(cfg);
        gpu.add(wi::view(base, d));
        r[v] = gpu.search(wi::view(queries, d), with_k(static_cast<std::int64_t>(n)));  // full ordering
      }
      for (std::size_t i = 0; i < r[0].scores.size(); ++i) {
        if (r[0].scores[i] != r[1].scores[i] || r[0].ids[i] != r[1].ids[i]) {
          WI_FAIL("naive/tiled mismatch: metric "
                  << metric_name(m) << " n=" << n << " d=" << d << " nq=" << nq << " slot " << i << ": "
                  << r[0].scores[i] << "/" << r[0].ids[i] << " vs " << r[1].scores[i] << "/" << r[1].ids[i]);
        }
      }
    }
  }
}

// The bitonic select and the CUB stable sort order by the same strict total
// order (score, then rank = ascending ID), so their outputs must be identical.
// Shapes cover one partial chunk (n < 2048), exactly one chunk, one element
// over, and multi-pass reductions (n = 200000 with k = 512 takes 5 passes);
// k covers 1, a non-power of two, the 512 limit and 513 (falls back to sort).
WI_TEST(bitonic_topk_identical_to_sort) {
  require_gpu();
  const std::size_t shapes[][4] = {{100, 16, 3, 10},   {2048, 8, 4, 64},    {2049, 8, 4, 1},
                                   {5000, 33, 5, 100}, {200000, 8, 3, 512}, {3000, 4, 2, 513},
                                   {40, 3, 70, 50},    {1, 2, 2, 7}};
  for (const auto& sh : shapes) {
    const std::size_t n = sh[0], d = sh[1], nq = sh[2], k = sh[3];
    const auto base = wi::random_matrix(n, d, 31 + n);
    const auto queries = wi::random_matrix(nq, d, 37 + nq);
    for (Metric m : kAllMetrics) {
      SearchResult r[3];
      for (int v = 0; v < 3; ++v) {  // sort, bitonic, fused (fused falls back above k = 64)
        IndexConfig cfg = gpu_config(d, m);
        cfg.topk_algorithm = kAllTopK[v];
        cuda::GpuFlatIndex gpu(cfg);
        gpu.add(wi::view(base, d));
        r[v] = gpu.search(wi::view(queries, d), with_k(static_cast<std::int64_t>(k)));
      }
      for (int v = 1; v < 3; ++v) {
        for (std::size_t i = 0; i < r[0].scores.size(); ++i) {
          if (r[0].scores[i] != r[v].scores[i] || r[0].ids[i] != r[v].ids[i]) {
            WI_FAIL("top-k mismatch vs sort: " << topk_algorithm_name(kAllTopK[v]) << " metric "
                                               << metric_name(m) << " n=" << n << " k=" << k << " slot " << i
                                               << ": " << r[0].scores[i] << "/" << r[0].ids[i] << " vs "
                                               << r[v].scores[i] << "/" << r[v].ids[i]);
          }
        }
      }
    }
  }
}

// Vectors ordered so that every later vector is closer to the query: every
// 64-vector tile improves every query's best list, so the fused kernel merges
// on every tile and across block boundaries; nq = 70 spans three query blocks.
WI_TEST(fused_topk_worst_case_merges) {
  require_gpu();
  const std::size_t n = 5000, d = 8, nq = 70;
  std::vector<float> base(n * d);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < d; ++j) base[i * d + j] = static_cast<float>(n - i) * 1e-3f + 0.01f * j;
  }
  const auto queries = wi::random_matrix(nq, d, 5);
  for (Metric m : kAllMetrics) {
    for (std::int64_t k : {1, 10, 33, 64}) {
      SearchResult r[2];
      for (int v = 0; v < 2; ++v) {
        IndexConfig cfg = gpu_config(d, m);
        cfg.topk_algorithm = v == 0 ? TopKAlgorithm::kSort : TopKAlgorithm::kFused;
        cuda::GpuFlatIndex gpu(cfg);
        gpu.add(wi::view(base, d));
        r[v] = gpu.search(wi::view(queries, d), with_k(k));
      }
      for (std::size_t i = 0; i < r[0].ids.size(); ++i) {
        if (r[0].scores[i] != r[1].scores[i] || r[0].ids[i] != r[1].ids[i]) {
          WI_FAIL("fused mismatch: metric " << metric_name(m) << " k=" << k << " slot " << i);
        }
      }
    }
  }
}

WI_TEST(bitonic_ties_and_duplicates_by_id) {
  require_gpu();
  // 5000 identical vectors with shuffled IDs: every score ties, so the answer
  // is purely the k smallest IDs, across chunk and pass boundaries.
  const std::size_t n = 5000, d = 4, k = 300;
  std::vector<float> base(n * d, 0.5f);
  std::vector<idx_t> ids(n);
  for (std::size_t i = 0; i < n; ++i) ids[i] = static_cast<idx_t>((i * 7919) % 15000);
  for (Metric m : kAllMetrics) {
    cuda::GpuFlatIndex gpu(gpu_config(d, m));
    gpu.add_with_ids(wi::view(base, d), IdView{ids.data(), ids.size()});
    const std::vector<float> q = {0.1f, 0.2f, 0.3f, 0.4f};
    const auto r = gpu.search(wi::view(q, d), with_k(static_cast<std::int64_t>(k)));
    std::vector<idx_t> expect(ids);
    std::sort(expect.begin(), expect.end());
    for (std::size_t j = 0; j < k; ++j) WI_CHECK_EQ(r.id(0, j), expect[j]);
  }
}

WI_TEST(matches_cpu_small_all_metrics) {
  require_gpu();
  for (Metric m : kAllMetrics) check_against_cpu(1000, 64, 8, 10, m);
}

WI_TEST(matches_cpu_non_power_of_two_shapes) {
  require_gpu();
  for (Metric m : kAllMetrics) {
    check_against_cpu(257, 1, 3, 5, m);
    check_against_cpu(1023, 3, 5, 7, m);
    check_against_cpu(333, 129, 4, 100, m);
    check_against_cpu(100, 1537, 2, 10, m, std::size_t{512} << 20, 32);
  }
}

WI_TEST(k_larger_than_n_and_k_equal_one) {
  require_gpu();
  for (Metric m : kAllMetrics) {
    check_against_cpu(17, 8, 3, 50, m);
    check_against_cpu(500, 32, 4, 1, m);
  }
}

WI_TEST(batch_tiling_with_small_workspace) {
  require_gpu();
  // 2000 vectors -> ~32 KB per query row; a 256 KB budget forces many tiles.
  IndexConfig cfg = gpu_config(16, Metric::kL2);
  cfg.max_workspace_bytes = 256 * 1024;
  cfg.topk_algorithm = TopKAlgorithm::kBitonic;  // the fused path needs no score row and would not tile
  cuda::GpuFlatIndex probe(cfg);
  const auto base = wi::random_matrix(2000, 16, 9);
  probe.add(wi::view(base, 16));
  WI_CHECK(probe.plan_query_tile(100, 10) < 100);
  for (Metric m : kAllMetrics) check_against_cpu(2000, 16, 100, 10, m, 256 * 1024);
}

WI_TEST(workspace_too_small_throws) {
  require_gpu();
  IndexConfig cfg = gpu_config(8, Metric::kL2);
  cfg.max_workspace_bytes = 1024;
  cfg.topk_algorithm = TopKAlgorithm::kBitonic;  // fused needs only ~64 bytes per query here
  cuda::GpuFlatIndex gpu(cfg);
  const auto base = wi::random_matrix(1000, 8, 1);
  gpu.add(wi::view(base, 8));
  WI_CHECK_THROWS_AS(gpu.search(wi::view(base, 8), with_k(1)), ResourceLimitExceeded);
}

WI_TEST(empty_index_padded) {
  require_gpu();
  for (Metric m : kAllMetrics) {
    cuda::GpuFlatIndex gpu(gpu_config(4, m));
    const auto q = wi::random_matrix(2, 4, 3);
    const auto r = gpu.search(wi::view(q, 4), with_k(3));
    for (std::size_t i = 0; i < r.ids.size(); ++i) {
      WI_CHECK_EQ(r.ids[i], kInvalidId);
      WI_CHECK_EQ(r.scores[i], worst_score(m));
    }
  }
}

WI_TEST(tie_break_by_id_with_duplicates) {
  require_gpu();
  for (Metric m : kAllMetrics) {
    cuda::GpuFlatIndex gpu(gpu_config(3, m));
    const std::vector<float> base = {1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3};
    const std::vector<idx_t> ids = {40, 10, 30, 20};
    gpu.add_with_ids(wi::view(base, 3), IdView{ids.data(), ids.size()});
    const std::vector<float> q = {0.5f, -1.0f, 2.0f};
    const auto r = gpu.search(wi::view(q, 3), with_k(4));
    WI_CHECK_EQ(r.id(0, 0), 10);
    WI_CHECK_EQ(r.id(0, 1), 20);
    WI_CHECK_EQ(r.id(0, 2), 30);
    WI_CHECK_EQ(r.id(0, 3), 40);
  }
}

WI_TEST(zero_norm_cosine) {
  require_gpu();
  cuda::GpuFlatIndex gpu(gpu_config(3, Metric::kCosine));
  const std::vector<float> base = {0, 0, 0, 1, 0, 0, -1, 0, 0};
  gpu.add(wi::view(base, 3));
  const std::vector<float> zq = {0, 0, 0};
  const auto r = gpu.search(wi::view(zq, 3), with_k(3));
  for (std::size_t j = 0; j < 3; ++j) {
    WI_CHECK_EQ(r.score(0, j), 0.0f);
    WI_CHECK_EQ(r.id(0, j), static_cast<idx_t>(j));
  }
}

WI_TEST(incremental_adds_grow_storage) {
  require_gpu();
  for (Metric m : kAllMetrics) {
    const std::size_t d = 24;
    CpuFlatIndex cpu(d, m);
    cuda::GpuFlatIndex gpu(gpu_config(d, m));
    Dataset all{d, {}, {}, {}};
    for (int batch = 0; batch < 5; ++batch) {
      const auto chunk = wi::random_matrix(700, d, 50 + batch);  // crosses 1024-row capacity
      cpu.add(wi::view(chunk, d));
      gpu.add(wi::view(chunk, d));
      all.base.insert(all.base.end(), chunk.begin(), chunk.end());
    }
    for (std::size_t i = 0; i < cpu.size(); ++i) {
      all.ids.push_back(static_cast<idx_t>(i));
      all.row_of[static_cast<idx_t>(i)] = i;
    }
    WI_CHECK_EQ(gpu.size(), cpu.size());
    const auto q = wi::random_matrix(6, d, 99);
    expect_match(m, all, q, cpu.search(wi::view(q, d), with_k(20)), gpu.search(wi::view(q, d), with_k(20)));
  }
}

WI_TEST(validation_matches_cpu_contract) {
  require_gpu();
  cuda::GpuFlatIndex gpu(gpu_config(4, Metric::kL2));
  const std::vector<float> wrong = {1, 2, 3};
  WI_CHECK_THROWS_AS(gpu.add(wi::view(wrong, 3)), InvalidArgument);
  const std::vector<float> nan_row = {1, std::numeric_limits<float>::quiet_NaN(), 3, 4};
  WI_CHECK_THROWS_AS(gpu.add(wi::view(nan_row, 4)), InvalidArgument);
  const std::vector<float> ok = {1, 2, 3, 4, 5, 6, 7, 8};
  const std::vector<idx_t> dup = {3, 3};
  WI_CHECK_THROWS_AS(gpu.add_with_ids(wi::view(ok, 4), IdView{dup.data(), 2}), InvalidArgument);
  WI_CHECK_EQ(gpu.size(), 0u);
  gpu.add(wi::view(ok, 4));
  WI_CHECK_THROWS_AS(gpu.search(wi::view(ok, 4), with_k(0)), InvalidArgument);
  WI_CHECK_THROWS_AS(gpu.search(wi::view(nan_row, 4), with_k(1)), InvalidArgument);
}

WI_TEST(reset_and_stats) {
  require_gpu();
  cuda::GpuFlatIndex gpu(gpu_config(8, Metric::kCosine));
  const auto base = wi::random_matrix(10, 8, 4);
  gpu.add(wi::view(base, 8));
  const auto s = gpu.stats();
  WI_CHECK_EQ(s.ntotal, 10u);
  WI_CHECK(s.device_bytes >= 10u * 8u * sizeof(float));
  gpu.reset();
  WI_CHECK_EQ(gpu.size(), 0u);
  WI_CHECK_EQ(gpu.stats().device_bytes, 0u);
}

WI_TEST(timings_collected_when_requested) {
  require_gpu();
  cuda::GpuFlatIndex gpu(gpu_config(16, Metric::kL2));
  const auto base = wi::random_matrix(1000, 16, 4);
  gpu.add(wi::view(base, 16));
  SearchParams p = with_k(5);
  p.collect_timings = true;
  const auto r = gpu.search(wi::view(base, 16), p);
  WI_CHECK(r.timings.num_tiles >= 1);
  WI_CHECK(r.timings.distance_ms >= 0.0);
  WI_CHECK(r.timings.topk_ms >= 0.0);
}

WI_TEST(factory_dispatches_to_cuda) {
  require_gpu();
  auto index = make_flat_index(gpu_config(4, Metric::kL2));
  WI_CHECK(index->device() == Device::cuda(0));
}

int main(int argc, char** argv) {
  return wi::run_all(argc, argv);
}
