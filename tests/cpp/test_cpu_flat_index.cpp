// SPDX-License-Identifier: MIT
//
// CPU reference flat index: search semantics, edge cases and validation.
#include <cmath>
#include <limits>
#include <vector>

#include "test_framework.hpp"
#include "test_util.hpp"
#include "warpindex/warpindex.hpp"

using namespace warpindex;

namespace {
const Metric kAllMetrics[] = {Metric::kL2, Metric::kInnerProduct, Metric::kCosine};

SearchParams with_k(std::int64_t k) {
  SearchParams p;
  p.k = k;
  return p;
}
}  // namespace

WI_TEST(single_query_l2_hand_example) {
  CpuFlatIndex index(2, Metric::kL2);
  const std::vector<float> base = {0, 0, 1, 0, 0, 2, 5, 5};
  index.add(wi::view(base, 2));
  const std::vector<float> q = {0.9f, 0.1f};
  const auto r = index.search(wi::view(q, 2), with_k(3));
  WI_CHECK_EQ(r.num_queries, 1u);
  WI_CHECK_EQ(r.k, 3u);
  WI_CHECK_EQ(r.id(0, 0), 1);  // (1,0): 0.01 + 0.01
  WI_CHECK_EQ(r.id(0, 1), 0);  // (0,0): 0.81 + 0.01
  WI_CHECK_EQ(r.id(0, 2), 2);  // (0,2): 0.81 + 3.61
  WI_CHECK_NEAR(r.score(0, 0), 0.02, 1e-6, 1e-5);
  WI_CHECK_NEAR(r.score(0, 1), 0.82, 1e-6, 1e-5);
}

WI_TEST(inner_product_and_cosine_order_descending) {
  const std::vector<float> base = {1, 0, 10, 0, 0, 1, -1, 0};
  const std::vector<float> q = {1, 0};
  CpuFlatIndex ip(2, Metric::kInnerProduct);
  ip.add(wi::view(base, 2));
  auto r = ip.search(wi::view(q, 2), with_k(4));
  WI_CHECK_EQ(r.id(0, 0), 1);  // 10
  WI_CHECK_EQ(r.id(0, 1), 0);  // 1
  WI_CHECK_EQ(r.id(0, 2), 2);  // 0
  WI_CHECK_EQ(r.id(0, 3), 3);  // -1

  CpuFlatIndex cs(2, Metric::kCosine);
  cs.add(wi::view(base, 2));
  r = cs.search(wi::view(q, 2), with_k(4));
  // ids 0 and 1 both have cosine 1.0 -> tie broken by ID.
  WI_CHECK_EQ(r.id(0, 0), 0);
  WI_CHECK_EQ(r.id(0, 1), 1);
  WI_CHECK_EQ(r.id(0, 2), 2);
  WI_CHECK_EQ(r.id(0, 3), 3);
  WI_CHECK_NEAR(r.score(0, 0), 1.0, 1e-6, 0.0);
  WI_CHECK_NEAR(r.score(0, 3), -1.0, 1e-6, 0.0);
}

WI_TEST(batch_matches_single_queries_and_oracle) {
  const std::size_t n = 257, d = 19, nq = 13, k = 10;
  const auto base = wi::random_matrix(n, d, 42);
  const auto queries = wi::random_matrix(nq, d, 43);
  std::vector<idx_t> ids(n);
  for (std::size_t i = 0; i < n; ++i) ids[i] = static_cast<idx_t>(1000 + 7 * ((i * 37) % n));
  for (Metric m : kAllMetrics) {
    CpuFlatIndex index(d, m);
    index.add_with_ids(wi::view(base, d), IdView{ids.data(), ids.size()});
    const auto batch = index.search(wi::view(queries, d), with_k(k));
    for (std::size_t q = 0; q < nq; ++q) {
      const auto single = index.search(MatrixView{queries.data() + q * d, 1, d}, with_k(k));
      const auto oracle = wi::brute_force_topk(m, queries.data() + q * d, base, ids, d, k);
      for (std::size_t j = 0; j < k; ++j) {
        WI_CHECK_EQ(batch.id(q, j), single.id(0, j));
        WI_CHECK_EQ(batch.score(q, j), single.score(0, j));
        WI_CHECK_EQ(batch.id(q, j), oracle[j].second);
        WI_CHECK_EQ(batch.score(q, j), oracle[j].first);
      }
    }
  }
}

WI_TEST(deterministic_tie_break_by_id_not_insertion_order) {
  // Three identical vectors inserted with IDs in descending order.
  CpuFlatIndex index(3, Metric::kL2);
  const std::vector<float> base = {1, 1, 1, 1, 1, 1, 1, 1, 1};
  const std::vector<idx_t> ids = {30, 20, 10};
  index.add_with_ids(wi::view(base, 3), IdView{ids.data(), ids.size()});
  const std::vector<float> q = {0, 0, 0};
  for (int rep = 0; rep < 3; ++rep) {
    const auto r = index.search(wi::view(q, 3), with_k(3));
    WI_CHECK_EQ(r.id(0, 0), 10);
    WI_CHECK_EQ(r.id(0, 1), 20);
    WI_CHECK_EQ(r.id(0, 2), 30);
  }
}

WI_TEST(duplicate_vectors_are_allowed) {
  for (Metric m : kAllMetrics) {
    CpuFlatIndex index(4, m);
    const auto v = wi::random_matrix(1, 4, 5);
    std::vector<float> base;
    for (int i = 0; i < 5; ++i) base.insert(base.end(), v.begin(), v.end());
    index.add(wi::view(base, 4));
    WI_CHECK_EQ(index.size(), 5u);
    const auto r = index.search(wi::view(v, 4), with_k(5));
    for (std::size_t j = 0; j < 5; ++j) {
      WI_CHECK_EQ(r.id(0, j), static_cast<idx_t>(j));
      WI_CHECK_EQ(r.score(0, j), r.score(0, 0));
    }
  }
}

WI_TEST(duplicate_ids_rejected_and_state_unchanged) {
  CpuFlatIndex index(2, Metric::kL2);
  const std::vector<float> two = {1, 2, 3, 4};
  const std::vector<idx_t> dup_in_batch = {7, 7};
  WI_CHECK_THROWS_AS(index.add_with_ids(wi::view(two, 2), IdView{dup_in_batch.data(), 2}), InvalidArgument);
  WI_CHECK_EQ(index.size(), 0u);

  const std::vector<idx_t> ok = {7, 8};
  index.add_with_ids(wi::view(two, 2), IdView{ok.data(), 2});
  const std::vector<idx_t> clash = {9, 8};
  WI_CHECK_THROWS_AS(index.add_with_ids(wi::view(two, 2), IdView{clash.data(), 2}), InvalidArgument);
  WI_CHECK_EQ(index.size(), 2u);

  const std::vector<idx_t> negative = {-1, 100};
  WI_CHECK_THROWS_AS(index.add_with_ids(wi::view(two, 2), IdView{negative.data(), 2}), InvalidArgument);
  const std::vector<idx_t> wrong_count = {100};
  WI_CHECK_THROWS_AS(index.add_with_ids(wi::view(two, 2), IdView{wrong_count.data(), 1}), InvalidArgument);
  WI_CHECK_EQ(index.size(), 2u);
}

WI_TEST(auto_ids_continue_after_largest_id) {
  CpuFlatIndex index(1, Metric::kL2);
  const std::vector<float> one = {1.0f};
  const std::vector<idx_t> ids = {41};
  index.add_with_ids(wi::view(one, 1), IdView{ids.data(), 1});
  const std::vector<float> two = {2.0f, 3.0f};
  index.add(wi::view(two, 1));
  WI_CHECK_EQ(index.store().id(1), 42);
  WI_CHECK_EQ(index.store().id(2), 43);
}

WI_TEST(empty_index_returns_padded_results) {
  for (Metric m : kAllMetrics) {
    CpuFlatIndex index(3, m);
    const auto q = wi::random_matrix(2, 3, 9);
    const auto r = index.search(wi::view(q, 3), with_k(4));
    WI_CHECK_EQ(r.scores.size(), 8u);
    for (std::size_t i = 0; i < 8; ++i) {
      WI_CHECK_EQ(r.ids[i], kInvalidId);
      WI_CHECK_EQ(r.scores[i], worst_score(m));
    }
  }
}

WI_TEST(k_larger_than_ntotal_is_padded) {
  CpuFlatIndex index(2, Metric::kInnerProduct);
  const std::vector<float> base = {1, 0, 0, 1};
  index.add(wi::view(base, 2));
  const std::vector<float> q = {1, 1};
  const auto r = index.search(wi::view(q, 2), with_k(5));
  WI_CHECK_EQ(r.id(0, 0), 0);
  WI_CHECK_EQ(r.id(0, 1), 1);
  for (std::size_t j = 2; j < 5; ++j) {
    WI_CHECK_EQ(r.id(0, j), kInvalidId);
    WI_CHECK(std::isinf(r.score(0, j)) && r.score(0, j) < 0);
  }
}

WI_TEST(zero_queries_returns_empty_result) {
  CpuFlatIndex index(2, Metric::kL2);
  const std::vector<float> base = {1, 0};
  index.add(wi::view(base, 2));
  const auto r = index.search(MatrixView{nullptr, 0, 2}, with_k(3));
  WI_CHECK_EQ(r.num_queries, 0u);
  WI_CHECK(r.ids.empty());
}

WI_TEST(invalid_dimensions_rejected) {
  WI_CHECK_THROWS_AS(CpuFlatIndex(0, Metric::kL2), InvalidArgument);
  CpuFlatIndex index(4, Metric::kL2);
  const std::vector<float> wrong = {1, 2, 3};
  WI_CHECK_THROWS_AS(index.add(wi::view(wrong, 3)), InvalidArgument);
  WI_CHECK_THROWS_AS(index.search(wi::view(wrong, 3), with_k(1)), InvalidArgument);
  WI_CHECK_THROWS_AS(index.add(MatrixView{nullptr, 2, 4}), InvalidArgument);
  WI_CHECK_EQ(index.size(), 0u);
}

WI_TEST(invalid_k_rejected) {
  CpuFlatIndex index(2, Metric::kL2);
  const std::vector<float> q = {0, 0};
  WI_CHECK_THROWS_AS(index.search(wi::view(q, 2), with_k(0)), InvalidArgument);
  WI_CHECK_THROWS_AS(index.search(wi::view(q, 2), with_k(-3)), InvalidArgument);
}

WI_TEST(non_finite_values_rejected) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  for (float bad : {nan, inf, -inf}) {
    CpuFlatIndex index(3, Metric::kCosine);
    const std::vector<float> good = {1, 2, 3};
    index.add(wi::view(good, 3));
    const std::vector<float> v = {1, bad, 3};
    WI_CHECK_THROWS_AS(index.add(wi::view(v, 3)), InvalidArgument);
    WI_CHECK_EQ(index.size(), 1u);
    WI_CHECK_THROWS_AS(index.search(wi::view(v, 3), with_k(1)), InvalidArgument);
  }
}

WI_TEST(zero_norm_vectors_with_cosine) {
  CpuFlatIndex index(3, Metric::kCosine);
  const std::vector<float> base = {0, 0, 0, 1, 0, 0, -1, 0, 0};
  index.add(wi::view(base, 3));
  // Non-zero query: zero vector scores 0.0, between +1 and -1.
  const std::vector<float> q = {2, 0, 0};
  auto r = index.search(wi::view(q, 3), with_k(3));
  WI_CHECK_EQ(r.id(0, 0), 1);
  WI_CHECK_EQ(r.id(0, 1), 0);
  WI_CHECK_EQ(r.score(0, 1), 0.0f);
  WI_CHECK_EQ(r.id(0, 2), 2);
  // Zero query: every score is 0.0 -> pure ID order, no NaN.
  const std::vector<float> zq = {0, 0, 0};
  r = index.search(wi::view(zq, 3), with_k(3));
  for (std::size_t j = 0; j < 3; ++j) {
    WI_CHECK_EQ(r.score(0, j), 0.0f);
    WI_CHECK_EQ(r.id(0, j), static_cast<idx_t>(j));
  }
}

WI_TEST(large_non_power_of_two_dimension_search) {
  const std::size_t n = 50, d = 1531, k = 5;
  const auto base = wi::random_matrix(n, d, 77);
  const auto q = wi::random_matrix(2, d, 78);
  std::vector<idx_t> ids(n);
  for (std::size_t i = 0; i < n; ++i) ids[i] = static_cast<idx_t>(i);
  for (Metric m : kAllMetrics) {
    CpuFlatIndex index(d, m);
    index.add(wi::view(base, d));
    const auto r = index.search(wi::view(q, d), with_k(k));
    for (std::size_t qi = 0; qi < 2; ++qi) {
      const auto oracle = wi::brute_force_topk(m, q.data() + qi * d, base, ids, d, k);
      for (std::size_t j = 0; j < k; ++j) WI_CHECK_EQ(r.id(qi, j), oracle[j].second);
    }
  }
}

WI_TEST(self_query_finds_itself_first) {
  const std::size_t n = 100, d = 16;
  const auto base = wi::random_matrix(n, d, 3);
  CpuFlatIndex index(d, Metric::kL2);
  index.add(wi::view(base, d));
  const auto r = index.search(wi::view(base, d), with_k(1));
  for (std::size_t i = 0; i < n; ++i) {
    WI_CHECK_EQ(r.id(i, 0), static_cast<idx_t>(i));
    WI_CHECK_EQ(r.score(i, 0), 0.0f);
  }
}

WI_TEST(reset_and_stats) {
  CpuFlatIndex index(8, Metric::kInnerProduct);
  const auto base = wi::random_matrix(10, 8, 1);
  index.add(wi::view(base, 8));
  auto s = index.stats();
  WI_CHECK_EQ(s.ntotal, 10u);
  WI_CHECK_EQ(s.dimension, 8u);
  WI_CHECK(s.metric == Metric::kInnerProduct);
  WI_CHECK(s.device == Device::cpu());
  WI_CHECK(s.host_bytes >= 10u * 8u * sizeof(float));
  WI_CHECK_EQ(s.device_bytes, 0u);
  index.reset();
  WI_CHECK_EQ(index.size(), 0u);
  index.add(wi::view(base, 8));
  WI_CHECK_EQ(index.store().id(0), 0);  // auto IDs restart after reset
}

int main(int argc, char** argv) {
  return wi::run_all(argc, argv);
}
