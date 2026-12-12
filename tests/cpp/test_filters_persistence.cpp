// SPDX-License-Identifier: MIT
//
// Phase 5/6/8 on the CPU: label filters and deletes (flat, IVF-Flat, sharded),
// adaptive probing, and save/load round trips.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "index/ivf_common.hpp"
#include "test_framework.hpp"
#include "test_util_ext.hpp"

using namespace warpindex;

namespace {
IndexConfig cfg(std::size_t d, Metric m, Device dev = Device::cpu()) {
  IndexConfig c;
  c.dimension = d;
  c.metric = m;
  c.device = dev;
  return c;
}

// Oracle: exact search restricted to the allowed rows.
SearchResult filtered_oracle(const std::vector<float>& x, const std::vector<idx_t>& ids,
                             const std::vector<std::int32_t>& labels, std::size_t d, Metric m, MatrixView q,
                             std::int64_t k, std::uint64_t mask) {
  CpuFlatIndex o(d, m);
  std::vector<float> keep;
  std::vector<idx_t> kid;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (labels[i] >= 0 && ((mask >> labels[i]) & 1u)) {
      keep.insert(keep.end(), x.begin() + i * d, x.begin() + (i + 1) * d);
      kid.push_back(ids[i]);
    }
  }
  if (!kid.empty()) o.add_with_ids(MatrixView{keep.data(), kid.size(), d}, IdView{kid.data(), kid.size()});
  return o.search(q, wi::sp(k));
}

void expect_same(const SearchResult& a, const SearchResult& b) {
  WI_CHECK_EQ(a.ids.size(), b.ids.size());
  for (std::size_t i = 0; i < a.ids.size(); ++i) {
    WI_CHECK_EQ(a.ids[i], b.ids[i]);
    WI_CHECK_EQ(a.scores[i], b.scores[i]);
  }
}

struct Data {
  std::size_t n = 1500, d = 12;
  std::vector<float> x;
  std::vector<idx_t> ids;
  std::vector<std::int32_t> labels;
  std::vector<float> q;
  Data() : x(wi::random_matrix(1500, 12, 1)), q(wi::random_matrix(9, 12, 2)) {
    for (std::size_t i = 0; i < n; ++i) {
      ids.push_back(static_cast<idx_t>(3 * i + 1));
      labels.push_back(static_cast<std::int32_t>(i % 7));
    }
  }
};
}  // namespace

WI_TEST(flat_and_sharded_filters_match_oracle) {
  Data D;
  for (Metric m : {Metric::kL2, Metric::kInnerProduct, Metric::kCosine}) {
    std::vector<std::unique_ptr<Index>> indexes;
    indexes.push_back(make_flat_index(cfg(D.d, m)));
    indexes.push_back(make_flat_index_for_devices(cfg(D.d, m), "cpu,cpu,cpu"));
    for (auto& index : indexes) {
      index->add_with_ids(wi::view(D.x, D.d), IdView{D.ids.data(), D.n});
      index->set_labels(IdView{D.ids.data(), D.n}, D.labels.data());
      for (std::uint64_t mask :
           {kAllLabels, std::uint64_t{1}, std::uint64_t{0b1010}, std::uint64_t{1} << 63, std::uint64_t{0}}) {
        const auto want = filtered_oracle(D.x, D.ids, D.labels, D.d, m, wi::view(D.q, D.d), 20, mask);
        expect_same(index->search(wi::view(D.q, D.d), wi::sp(20, 0, mask)), want);
      }
    }
  }
}

WI_TEST(deletes_hide_vectors_and_update_size) {
  Data D;
  auto index = make_flat_index(cfg(D.d, Metric::kL2));
  index->add_with_ids(wi::view(D.x, D.d), IdView{D.ids.data(), D.n});
  std::vector<idx_t> del(D.ids.begin(), D.ids.begin() + 500);
  del.push_back(999999);  // unknown: ignored
  WI_CHECK_EQ(index->remove_ids(IdView{del.data(), del.size()}), 500u);
  WI_CHECK_EQ(index->remove_ids(IdView{del.data(), 3}), 0u);  // already deleted
  WI_CHECK_EQ(index->size(), D.n - 500);
  auto labels = D.labels;
  for (std::size_t i = 0; i < 500; ++i) labels[i] = kDeletedLabel;
  const auto want =
      filtered_oracle(D.x, D.ids, labels, D.d, Metric::kL2, wi::view(D.q, D.d), 2000, kAllLabels);
  expect_same(index->search(wi::view(D.q, D.d), wi::sp(2000)), want);
  // Deleted IDs stay reserved; labels on them are rejected.
  WI_CHECK_THROWS_AS(index->add_with_ids(MatrixView{D.x.data(), 1, D.d}, IdView{D.ids.data(), 1}),
                     InvalidArgument);
  const std::int32_t one = 1;
  WI_CHECK_THROWS_AS(index->set_labels(IdView{D.ids.data(), 1}, &one), InvalidArgument);
  const std::int32_t bad = 64;
  WI_CHECK_THROWS_AS(index->set_labels(IdView{D.ids.data() + 600, 1}, &bad), InvalidArgument);
}

WI_TEST(ivf_filters_deletes_and_adaptive) {
  Data D;
  IvfConfig v;
  v.nlist = 16;
  v.nprobe = 16;
  v.kmeans_iters = 4;
  for (Metric m : {Metric::kL2, Metric::kInnerProduct, Metric::kCosine}) {
    auto index = make_ivf_flat_index(cfg(D.d, m), v);
    index->train(wi::view(D.x, D.d));
    index->add_with_ids(wi::view(D.x, D.d), IdView{D.ids.data(), D.n});
    index->set_labels(IdView{D.ids.data(), D.n}, D.labels.data());
    std::vector<idx_t> del(D.ids.begin() + 100, D.ids.begin() + 300);
    index->remove_ids(IdView{del.data(), del.size()});
    auto labels = D.labels;
    for (std::size_t i = 100; i < 300; ++i) labels[i] = kDeletedLabel;
    for (std::uint64_t mask : {kAllLabels, std::uint64_t{0b100101}}) {
      // nprobe = nlist: exact on the allowed subset.
      const auto want = filtered_oracle(D.x, D.ids, labels, D.d, m, wi::view(D.q, D.d), 15, mask);
      expect_same(index->search(wi::view(D.q, D.d), wi::sp(15, 16, mask)), want);
    }
    // Adaptive: a huge ratio keeps every list (== nprobe), ratio 0 is off.
    SearchParams a = wi::sp(10, 16);
    a.adaptive_ratio = 1e9;
    expect_same(index->search(wi::view(D.q, D.d), a), index->search(wi::view(D.q, D.d), wi::sp(10, 16)));
    a.adaptive_ratio = 1e-9;  // keeps only the best list (or ties)
    const auto one = index->search(wi::view(D.q, D.d), a);
    const auto np1 = index->search(wi::view(D.q, D.d), wi::sp(10, 1));
    WI_CHECK(wi::recall(one, np1) >= 0.999);
    a.adaptive_ratio = -1.0;
    WI_CHECK_THROWS_AS(index->search(wi::view(D.q, D.d), a), InvalidArgument);
  }
}

WI_TEST(adaptive_probe_count_rule) {
  const float l2[] = {1.0f, 1.05f, 1.2f, 3.0f};
  WI_CHECK_EQ(warpindex::detail::adaptive_probe_count(Metric::kL2, l2, 4, 0.1), 2u);
  WI_CHECK_EQ(warpindex::detail::adaptive_probe_count(Metric::kL2, l2, 4, 0.25), 3u);
  WI_CHECK_EQ(warpindex::detail::adaptive_probe_count(Metric::kL2, l2, 4, 0.0), 4u);
  const float ip[] = {10.0f, 9.5f, 8.0f};
  WI_CHECK_EQ(warpindex::detail::adaptive_probe_count(Metric::kInnerProduct, ip, 3, 0.1), 2u);
}

WI_TEST(save_load_round_trips) {
  Data D;
  const std::string path = wi::temp_path("roundtrip.widx");
  IvfConfig v;
  v.nlist = 10;
  v.nprobe = 3;
  v.kmeans_iters = 3;
  for (int kind = 0; kind < 3; ++kind) {
    std::unique_ptr<Index> index;
    if (kind == 0) index = make_flat_index(cfg(D.d, Metric::kCosine));
    if (kind == 1) index = make_flat_index_for_devices(cfg(D.d, Metric::kL2), "cpu,cpu");
    if (kind == 2) {
      auto ivf = make_ivf_flat_index(cfg(D.d, Metric::kInnerProduct), v);
      ivf->train(wi::view(D.x, D.d));
      index = std::move(ivf);
    }
    index->add_with_ids(wi::view(D.x, D.d), IdView{D.ids.data(), D.n});
    index->set_labels(IdView{D.ids.data(), D.n}, D.labels.data());
    std::vector<idx_t> del(D.ids.begin(), D.ids.begin() + 50);
    index->remove_ids(IdView{del.data(), del.size()});
    save_index(*index, path);
    auto loaded = load_index(path, kind == 1 ? "cpu,cpu" : "cpu");
    WI_CHECK_EQ(loaded->size(), index->size());
    for (std::uint64_t mask : {kAllLabels, std::uint64_t{0b11}}) {
      expect_same(loaded->search(wi::view(D.q, D.d), wi::sp(25, 0, mask)),
                  index->search(wi::view(D.q, D.d), wi::sp(25, 0, mask)));
    }
  }
  std::remove(path.c_str());
  WI_CHECK_THROWS_AS(load_index(path, "cpu"), InvalidArgument);  // missing file
  {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    std::fputs("not an index", f);
    std::fclose(f);
  }
  WI_CHECK_THROWS_AS(load_index(path, "cpu"), InvalidArgument);
  std::remove(path.c_str());
}

WI_TEST(replicated_equals_single) {
  Data D;
  auto single = make_flat_index(cfg(D.d, Metric::kL2));
  auto rep = make_replicated_flat_index(cfg(D.d, Metric::kL2), "cpu,cpu,cpu");
  for (Index* ix : {single.get(), rep.get()}) {
    ix->add(wi::view(D.x, D.d));
    std::vector<idx_t> ids{5, 6, 7};
    ix->remove_ids(IdView{ids.data(), 3});
  }
  WI_CHECK_EQ(rep->size(), single->size());
  const auto big_q = wi::random_matrix(31, D.d, 9);  // uneven split over 3 replicas
  expect_same(rep->search(wi::view(big_q, D.d), wi::sp(12)),
              single->search(wi::view(big_q, D.d), wi::sp(12)));
}

int main(int argc, char** argv) {
  return wi::run_all(argc, argv);
}
