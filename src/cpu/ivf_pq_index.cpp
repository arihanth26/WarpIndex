// SPDX-License-Identifier: MIT
//
// CPU reference IVF-PQ (the IVF-PQ oracle): ADC lookup tables in double.
#include <algorithm>
#include <vector>

#include "index/ivf_common.hpp"
#include "index/ivf_pq_base.hpp"
#include "index/pq.hpp"
#include "index/serialize.hpp"
#include "index/validation.hpp"
#include "warpindex/cpu_flat_index.hpp"
#include "warpindex/error.hpp"

#if WARPINDEX_WITH_CUDA
#include "cuda/gpu_ivf_pq_index.hpp"
#endif

namespace warpindex {

namespace {

class CpuIvfPqIndex final : public detail::IvfPqBase {
 public:
  using IvfPqBase::IvfPqBase;

  std::vector<std::int64_t> probe_lists(MatrixView queries, std::size_t nprobe) const override {
    detail::validate_matrix(queries, dimension(), "queries");
    if (!is_trained()) throw InvalidArgument("IVF: index is not trained");
    const auto q = prepare_queries(queries);
    const std::size_t np = std::min(std::max<std::size_t>(nprobe, 1), pq_.ivf.nlist);
    std::vector<std::int64_t> out(queries.rows * np);
    for (std::size_t i = 0; i < queries.rows; ++i) {
      const auto best = nearest(q.data() + i * dimension(), np);
      for (std::size_t j = 0; j < np; ++j) out[i * np + j] = best[j].second;
    }
    return out;
  }

  SearchResult search(MatrixView queries, const SearchParams& params) const override {
    detail::validate_k(params.k);
    detail::validate_matrix(queries, dimension(), "queries");
    detail::validate_ivf_params(params);
    const std::size_t nq = queries.rows, k = static_cast<std::size_t>(params.k);
    const std::size_t kk = params.rerank > 0 ? k * static_cast<std::size_t>(params.rerank) : k;
    SearchResult r;
    r.num_queries = nq;
    r.k = kk;
    r.scores.assign(nq * kk, worst_score(metric()));
    r.ids.assign(nq * kk, kInvalidId);
    if (nq > 0 && size() > 0 && is_trained() && params.label_mask != 0) scan(queries, params, kk, r);
    if (params.rerank > 0) return rerank_exact(queries, r, k);
    return r;
  }

 private:
  detail::AssignFn coarse_assign() const override {
    const Metric m = coarse_metric();
    return [m](MatrixView p, MatrixView c, std::vector<std::int64_t>& l) { detail::assign_cpu(m, p, c, l); };
  }
  detail::AssignFn l2_assign() const override {
    return [](MatrixView p, MatrixView c, std::vector<std::int64_t>& l) {
      detail::assign_cpu(Metric::kL2, p, c, l);
    };
  }
  void on_trained() override { lists_.assign(pq_.ivf.nlist, {}); }
  void on_rows_changed() override {
    lists_.assign(is_trained() ? pq_.ivf.nlist : 0, {});
    for (std::size_t r = 0; r < list_of_.size(); ++r)
      lists_[static_cast<std::size_t>(list_of_[r])].push_back(r);
  }

  std::vector<std::pair<float, idx_t>> nearest(const float* q, std::size_t count) const {
    const Metric m = coarse_metric();
    const std::size_t d = dimension();
    std::vector<std::pair<float, idx_t>> c(pq_.ivf.nlist);
    for (std::size_t i = 0; i < c.size(); ++i)
      c[i] = {reference::score(m, q, cents_.data() + i * d, d), static_cast<idx_t>(i)};
    std::partial_sort(c.begin(), c.begin() + static_cast<std::ptrdiff_t>(count), c.end(),
                      [m](const auto& a, const auto& b) {
                        return reference::ranks_before(m, a.first, a.second, b.first, b.second);
                      });
    c.resize(count);
    return c;
  }

  void scan(MatrixView queries, const SearchParams& params, std::size_t kk, SearchResult& r) const {
    const std::size_t d = dimension(), m = pq_.m, ds = dsub(), ks = detail::kPqKsub;
    // Cosine data and queries are unit vectors: rank by L2 ADC, report 1 - l2 / 2.
    const bool l2 = metric() != Metric::kInnerProduct;
    const bool cosine = metric() == Metric::kCosine;
    const Metric order_metric = metric();
    const auto qs = prepare_queries(queries);
    const std::size_t nprobe = effective_nprobe(params);
    std::vector<double> lut(m * ks);
    std::vector<double> qr(d);
    std::vector<std::pair<float, idx_t>> cand;
    for (std::size_t q = 0; q < queries.rows; ++q) {
      const float* qv = qs.data() + q * d;
      const auto best = nearest(qv, nprobe);
      std::vector<float> cs(best.size());
      for (std::size_t j = 0; j < best.size(); ++j) cs[j] = best[j].first;
      const std::size_t used =
          detail::adaptive_probe_count(coarse_metric(), cs.data(), best.size(), params.adaptive_ratio);
      cand.clear();
      for (std::size_t p = 0; p < used; ++p) {
        const std::size_t list = static_cast<std::size_t>(best[p].second);
        const float* c = cents_.data() + list * d;
        double base = 0.0;
        for (std::size_t j = 0; j < d; ++j) {
          qr[j] = l2 ? static_cast<double>(qv[j]) - c[j] : qv[j];
          if (!l2) base += static_cast<double>(qv[j]) * c[j];
        }
        for (std::size_t j = 0; j < m; ++j) {
          for (std::size_t e = 0; e < ks; ++e) {
            const float* b = cb_.data() + (j * ks + e) * ds;
            double acc = 0.0;
            for (std::size_t t = 0; t < ds; ++t) {
              const double x = qr[j * ds + t];
              acc += l2 ? (x - b[t]) * (x - b[t]) : x * b[t];
            }
            lut[j * ks + e] = acc;
          }
        }
        for (std::size_t row : lists_[list]) {
          if (!labels_.allowed(row, params.label_mask)) continue;
          double s = base;
          const std::uint8_t* code = codes_.data() + row * m;
          for (std::size_t j = 0; j < m; ++j) s += lut[j * ks + code[j]];
          if (cosine) s = 1.0 - 0.5 * s;
          cand.emplace_back(static_cast<float>(s), registry_.ids()[row]);
        }
      }
      const std::size_t keep = std::min(kk, cand.size());
      std::partial_sort(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(keep), cand.end(),
                        [order_metric](const auto& a, const auto& b) {
                          return reference::ranks_before(order_metric, a.first, a.second, b.first, b.second);
                        });
      for (std::size_t j = 0; j < keep; ++j) {
        r.scores[q * kk + j] = cand[j].first;
        r.ids[q * kk + j] = cand[j].second;
      }
    }
  }

  std::vector<std::vector<std::size_t>> lists_;
};

}  // namespace

std::unique_ptr<IvfPqIndex> make_ivf_pq_index(const IndexConfig& config, const IvfPqConfig& pq) {
  config.validate();
  pq.validate(config.dimension);
  if (config.device.type == DeviceType::kCpu) return std::make_unique<CpuIvfPqIndex>(config, pq);
#if WARPINDEX_WITH_CUDA
  return std::make_unique<cuda::GpuIvfPqIndex>(config, pq);
#else
  throw NotSupported("IVF-PQ on '" + config.device.to_string() +
                     "' requested, but WarpIndex was built without CUDA (-DWARPINDEX_ENABLE_CUDA=ON).");
#endif
}

std::unique_ptr<Index> load_ivf_pq_payload(std::istream& in, const IndexConfig& config) {
  const IvfPqConfig pq = detail::read_ivf_pq_config(in);
  detail::Reader r(in);
  auto cents = r.vec<float>();
  auto cb = r.vec<float>();
  auto lo = r.vec<std::int32_t>();
  auto codes = r.vec<std::uint8_t>();
  auto ids = r.vec<idx_t>();
  auto labels = r.vec<std::int32_t>();
  auto raw = r.vec<float>();
  auto index = make_ivf_pq_index(config, pq);
  index->restore(std::move(cents), std::move(cb), std::move(lo), std::move(codes), std::move(ids),
                 std::move(labels), std::move(raw));
  return index;
}

}  // namespace warpindex
