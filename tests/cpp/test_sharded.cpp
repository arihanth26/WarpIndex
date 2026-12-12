// SPDX-License-Identifier: MIT
//
// Sharded flat index over CPU shards: the merge must reproduce a single
// index exactly. The same code path is used for multi-GPU sharding
// (tests/cuda/test_sharded_gpu.cpp).
#include <vector>

#include "test_framework.hpp"
#include "test_util.hpp"
#include "warpindex/sharded_index.hpp"
#include "warpindex/warpindex.hpp"

using namespace warpindex;

namespace {
const Metric kAllMetrics[] = {Metric::kL2, Metric::kInnerProduct, Metric::kCosine};

SearchParams with_k(std::int64_t k) {
  SearchParams p;
  p.k = k;
  return p;
}

IndexConfig cfg(std::size_t d, Metric m) {
  IndexConfig c;
  c.dimension = d;
  c.metric = m;
  return c;
}

void expect_identical(const SearchResult& a, const SearchResult& b) {
  WI_CHECK_EQ(a.ids.size(), b.ids.size());
  for (std::size_t i = 0; i < a.ids.size(); ++i) {
    if (a.ids[i] != b.ids[i] || a.scores[i] != b.scores[i]) {
      WI_FAIL("slot " << i << ": " << a.scores[i] << "/" << a.ids[i] << " vs " << b.scores[i] << "/"
                      << b.ids[i]);
    }
  }
}
}  // namespace

WI_TEST(device_list_parsing) {
  const auto d = parse_device_list("cuda:0, cuda:1,cpu");
  WI_CHECK_EQ(d.size(), 3u);
  WI_CHECK(d[1] == Device::cuda(1));
  WI_CHECK(d[2] == Device::cpu());
  WI_CHECK_THROWS_AS(parse_device_list("cuda:0,,cuda:1"), InvalidArgument);
  WI_CHECK_THROWS_AS(parse_device_list(""), InvalidArgument);
}

WI_TEST(sharded_equals_single_index) {
  const std::size_t n = 1003, d = 17, nq = 9;
  const auto base = wi::random_matrix(n, d, 1);
  const auto q = wi::random_matrix(nq, d, 2);
  std::vector<idx_t> ids(n);
  for (std::size_t i = 0; i < n; ++i) ids[i] = static_cast<idx_t>((i * 7919) % (3 * n));
  for (Metric m : kAllMetrics) {
    CpuFlatIndex single(d, m);
    single.add_with_ids(wi::view(base, d), IdView{ids.data(), n});
    for (std::size_t shards : {2u, 3u, 5u}) {
      ShardedFlatIndex sh(cfg(d, m), std::vector<Device>(shards, Device::cpu()));
      sh.add_with_ids(wi::view(base, d), IdView{ids.data(), n});
      WI_CHECK_EQ(sh.size(), n);
      for (std::int64_t k : {1, 10, 100, 2000}) {  // 2000 > n: padding through the merge
        expect_identical(single.search(wi::view(q, d), with_k(k)), sh.search(wi::view(q, d), with_k(k)));
      }
    }
  }
}

WI_TEST(sharded_ties_resolved_by_id_across_shards) {
  // Identical vectors spread over shards: the answer is the k smallest IDs.
  const std::size_t n = 50, d = 3;
  std::vector<float> base(n * d, 1.0f);
  std::vector<idx_t> ids(n);
  for (std::size_t i = 0; i < n; ++i) ids[i] = static_cast<idx_t>(1000 - 7 * i);
  ShardedFlatIndex sh(cfg(d, Metric::kL2), std::vector<Device>(4, Device::cpu()));
  sh.add_with_ids(wi::view(base, d), IdView{ids.data(), n});
  const std::vector<float> q = {0, 0, 0};
  const auto r = sh.search(wi::view(q, d), with_k(5));
  for (std::size_t j = 0; j < 5; ++j) WI_CHECK_EQ(r.id(0, j), static_cast<idx_t>(1000 - 7 * (49 - j)));
}

WI_TEST(sharded_balances_repeated_adds_and_rejects_duplicates) {
  ShardedFlatIndex sh(cfg(2, Metric::kL2), std::vector<Device>(3, Device::cpu()));
  for (int i = 0; i < 4; ++i) {
    const auto b = wi::random_matrix(5, 2, 10 + i);
    sh.add(wi::view(b, 2));
  }
  WI_CHECK_EQ(sh.size(), 20u);
  const auto sizes = sh.shard_sizes();
  for (std::size_t s : sizes) WI_CHECK(s >= 6 && s <= 7);
  const std::vector<float> two = {1, 2, 3, 4};
  const std::vector<idx_t> dup = {3, 4};  // auto IDs 0..19 already exist
  WI_CHECK_THROWS_AS(sh.add_with_ids(wi::view(two, 2), IdView{dup.data(), 2}), InvalidArgument);
  WI_CHECK_EQ(sh.size(), 20u);
  sh.reset();
  WI_CHECK_EQ(sh.size(), 0u);
  const auto r = sh.search(wi::view(two, 2), with_k(3));
  for (idx_t id : r.ids) WI_CHECK_EQ(id, kInvalidId);
}

WI_TEST(factory_for_device_lists) {
  auto one = make_flat_index_for_devices(cfg(4, Metric::kL2), "cpu");
  WI_CHECK(dynamic_cast<ShardedFlatIndex*>(one.get()) == nullptr);
  auto many = make_flat_index_for_devices(cfg(4, Metric::kL2), "cpu,cpu");
  WI_CHECK(dynamic_cast<ShardedFlatIndex*>(many.get()) != nullptr);
}

int main(int argc, char** argv) {
  return wi::run_all(argc, argv);
}
