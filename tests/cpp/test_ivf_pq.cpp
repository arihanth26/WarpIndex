// SPDX-License-Identifier: MIT
//
// CPU reference IVF-PQ: ADC scores equal a direct reconstruction, recall on
// clustered data, reranking, cosine, filters, persistence, validation.
#include <cmath>
#include <cstdio>
#include <vector>

#include "index/pq.hpp"
#include "test_framework.hpp"
#include "test_util_ext.hpp"

using namespace warpindex;

namespace {
IndexConfig cfg(std::size_t d, Metric m) {
  IndexConfig c;
  c.dimension = d;
  c.metric = m;
  return c;
}
IvfPqConfig pqc(std::size_t nlist, std::size_t m, bool keep_raw = false) {
  IvfPqConfig p;
  p.ivf.nlist = nlist;
  p.ivf.nprobe = 4;
  p.ivf.kmeans_iters = 6;
  p.m = m;
  p.pq_iters = 6;
  p.keep_raw = keep_raw;
  return p;
}
}  // namespace

WI_TEST(adc_scores_match_reconstruction) {
  const std::size_t n = 3000, d = 16, nq = 5;
  const auto x = wi::random_matrix(n, d, 1);
  const auto q = wi::random_matrix(nq, d, 2);
  for (Metric m : {Metric::kL2, Metric::kInnerProduct}) {
    auto index = make_ivf_pq_index(cfg(d, m), pqc(8, 4));
    index->train(wi::view(x, d));
    index->add(wi::view(x, d));
    WI_CHECK_EQ(index->code_bytes(), n * 4);
    // Score each returned ID directly from its reconstruction c + B[code].
    const auto r = index->search(wi::view(q, d), wi::sp(10, 8));
    const auto cents = index->centroids(), cb = index->codebooks();
    // Rebuild codes for the returned ids by encoding again (deterministic).
    std::vector<std::int64_t> lists;
    detail::assign_cpu(m, wi::view(x, d), MatrixView{cents.data(), 8, d}, lists);
    const auto res = detail::residuals(wi::view(x, d), cents, lists);
    const auto codes = detail::pq_encode(MatrixView{res.data(), n, d}, 4, cb,
                                         [](MatrixView p, MatrixView c, std::vector<std::int64_t>& l) {
                                           detail::assign_cpu(Metric::kL2, p, c, l);
                                         });
    for (std::size_t i = 0; i < nq; ++i) {
      for (std::size_t j = 0; j < 10; ++j) {
        const auto id = static_cast<std::size_t>(r.id(i, j));
        std::vector<float> rec(d);
        for (std::size_t t = 0; t < d; ++t) {
          const std::size_t sub = t / 4, e = codes[id * 4 + sub];
          rec[t] = cents[static_cast<std::size_t>(lists[id]) * d + t] + cb[(sub * 256 + e) * 4 + t % 4];
        }
        const float want = reference::score(m, q.data() + i * d, rec.data(), d);
        WI_CHECK_NEAR(r.score(i, j), want, 1e-3, 1e-4);
      }
    }
  }
}

WI_TEST(recall_rerank_and_cosine) {
  const std::size_t n = 8000, d = 32, nq = 60;
  const auto x = wi::clustered(n, d, 50, 3);
  auto q = wi::clustered(nq, d, 50, 4);
  for (Metric m : {Metric::kL2, Metric::kCosine}) {
    CpuFlatIndex exact(d, m);
    exact.add(wi::view(x, d));
    const auto truth = exact.search(wi::view(q, d), wi::sp(10));
    auto index = make_ivf_pq_index(cfg(d, m), pqc(64, 8, true));
    index->train(wi::view(x, d));
    index->add(wi::view(x, d));
    const double r_pq = wi::recall(index->search(wi::view(q, d), wi::sp(10, 16)), truth);
    SearchParams rr = wi::sp(10, 16);
    rr.rerank = 8;
    const auto reranked = index->search(wi::view(q, d), rr);
    const double r_rr = wi::recall(reranked, truth);
    WI_CHECK(r_pq >= 0.5);
    WI_CHECK(r_rr >= 0.9);
    WI_CHECK(r_rr >= r_pq);
    // Reranked scores are exact.
    for (std::size_t i = 0; i < nq; ++i) {
      const auto id = static_cast<std::size_t>(reranked.id(i, 0));
      WI_CHECK_NEAR(reranked.score(i, 0), reference::score(m, q.data() + i * d, x.data() + id * d, d), 1e-6,
                    1e-6);
    }
  }
}

WI_TEST(filters_deletes_persistence) {
  const std::size_t n = 2000, d = 8;
  const auto x = wi::random_matrix(n, d, 5);
  const auto q = wi::random_matrix(4, d, 6);
  auto index = make_ivf_pq_index(cfg(d, Metric::kL2), pqc(10, 2, true));
  index->train(wi::view(x, d));
  index->add(wi::view(x, d));
  std::vector<idx_t> ids(n);
  std::vector<std::int32_t> labels(n);
  for (std::size_t i = 0; i < n; ++i) {
    ids[i] = static_cast<idx_t>(i);
    labels[i] = static_cast<std::int32_t>(i % 3);
  }
  index->set_labels(IdView{ids.data(), n}, labels.data());
  std::vector<idx_t> del{0, 1, 2, 3};
  WI_CHECK_EQ(index->remove_ids(IdView{del.data(), 4}), 4u);
  const auto r = index->search(wi::view(q, d), wi::sp(50, 10, 0b10));
  for (idx_t id : r.ids) WI_CHECK(id == kInvalidId || (id % 3 == 1 && id > 3));
  const std::string path = wi::temp_path("pq.widx");
  save_index(*index, path);
  auto loaded = load_index(path, "cpu");
  WI_CHECK_EQ(loaded->size(), n - 4);
  const auto r2 = loaded->search(wi::view(q, d), wi::sp(50, 10, 0b10));
  WI_CHECK(r.ids == r2.ids);
  WI_CHECK(r.scores == r2.scores);
  std::remove(path.c_str());
}

WI_TEST(validation) {
  WI_CHECK_THROWS_AS(make_ivf_pq_index(cfg(10, Metric::kL2), pqc(4, 3)),
                     InvalidArgument);  // 3 does not divide 10
  auto index = make_ivf_pq_index(cfg(8, Metric::kL2), pqc(4, 2));
  const auto few = wi::random_matrix(100, 8, 7);
  WI_CHECK_THROWS_AS(index->train(wi::view(few, 8)), InvalidArgument);  // < 256 points
  WI_CHECK_THROWS_AS(index->add(wi::view(few, 8)), InvalidArgument);    // untrained
  const auto x = wi::random_matrix(600, 8, 8);
  index->train(wi::view(x, 8));
  index->add(wi::view(x, 8));
  SearchParams p = wi::sp(5, 2);
  p.rerank = 2;  // keep_raw is false
  WI_CHECK_THROWS_AS(index->search(MatrixView{x.data(), 1, 8}, p), InvalidArgument);
  std::vector<float> v;
  std::vector<idx_t> i;
  std::vector<std::int32_t> l;
  WI_CHECK_THROWS_AS(index->export_rows(v, i, l), NotSupported);
  WI_CHECK_THROWS_AS(index->set_centroids(index->centroids()), NotSupported);
  WI_CHECK_EQ(index->probe_lists(MatrixView{x.data(), 2, 8}, 3).size(), 6u);
}

int main(int argc, char** argv) {
  return wi::run_all(argc, argv);
}
