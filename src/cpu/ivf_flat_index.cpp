// SPDX-License-Identifier: MIT
//
// CPU reference IVF-Flat index (the IVF correctness oracle).
#include <algorithm>
#include <string>
#include <utility>

#include "index/kmeans.hpp"
#include "index/validation.hpp"
#include "warpindex/cpu_flat_index.hpp"
#include "warpindex/error.hpp"
#include "warpindex/ivf_index.hpp"

#if WARPINDEX_WITH_CUDA
#include "cuda/gpu_ivf_flat_index.hpp"
#endif

namespace warpindex {

void IvfConfig::validate() const {
  if (nlist == 0) throw InvalidArgument("IVF: nlist must be >= 1");
  if (nprobe == 0) throw InvalidArgument("IVF: nprobe must be >= 1");
  if (kmeans_iters < 0) throw InvalidArgument("IVF: kmeans_iters must be >= 0");
  if (max_train_points == 0) throw InvalidArgument("IVF: max_train_points must be >= 1");
}

IvfFlatIndex::IvfFlatIndex(const IndexConfig& config, const IvfConfig& ivf)
    : config_(config), ivf_(ivf), store_((config.validate(), config.dimension)) {
  ivf_.validate();
}

void IvfFlatIndex::train(MatrixView vectors) {
  detail::validate_matrix(vectors, dimension(), "training vectors");
  if (size() > 0) throw InvalidArgument("IVF: train() is only allowed while the index is empty");
  const Metric m = metric();
  centroids_ = detail::kmeans_train(
      vectors, ivf_.nlist, m, ivf_.kmeans_iters, ivf_.seed, ivf_.max_train_points,
      [m](MatrixView p, MatrixView c, std::vector<std::int64_t>& l) { detail::assign_cpu(m, p, c, l); });
  lists_.assign(ivf_.nlist, {});
}

void IvfFlatIndex::set_nprobe(std::size_t nprobe) {
  if (nprobe == 0) throw InvalidArgument("IVF: nprobe must be >= 1");
  ivf_.nprobe = nprobe;
}

std::vector<std::size_t> IvfFlatIndex::list_sizes() const {
  std::vector<std::size_t> s(lists_.size());
  for (std::size_t i = 0; i < lists_.size(); ++i) s[i] = lists_[i].size();
  return s;
}

void IvfFlatIndex::add(MatrixView vectors) {
  detail::validate_matrix(vectors, dimension(), "vectors");
  add_rows(vectors, store_.registry().prepare_auto(vectors.rows));
}

void IvfFlatIndex::add_with_ids(MatrixView vectors, IdView ids) {
  detail::validate_matrix(vectors, dimension(), "vectors");
  detail::validate_id_view(ids, vectors.rows);
  add_rows(vectors, store_.registry().prepare_explicit(ids));
}

void IvfFlatIndex::add_rows(MatrixView vectors, const std::vector<idx_t>& ids) {
  if (!is_trained()) throw InvalidArgument("IVF: call train() before adding vectors");
  if (vectors.rows == 0) return;
  std::vector<std::int64_t> labels;
  detail::assign_cpu(metric(), vectors, MatrixView{centroids_.data(), ivf_.nlist, dimension()}, labels);
  const std::size_t first = store_.size();
  store_.append(vectors, IdView{ids.data(), ids.size()});
  for (std::size_t i = 0; i < vectors.rows; ++i)
    lists_[static_cast<std::size_t>(labels[i])].push_back(first + i);
}

// The `count` best lists for v: (score, then list index), like any Top-K.
std::vector<std::size_t> IvfFlatIndex::nearest_lists(const float* v, std::size_t count) const {
  std::vector<std::pair<float, idx_t>> c(ivf_.nlist);
  for (std::size_t i = 0; i < ivf_.nlist; ++i) {
    c[i] = {reference::score(metric(), v, centroids_.data() + i * dimension(), dimension()),
            static_cast<idx_t>(i)};
  }
  const Metric m = metric();
  std::partial_sort(c.begin(), c.begin() + static_cast<std::ptrdiff_t>(count), c.end(),
                    [m](const auto& a, const auto& b) {
                      return reference::ranks_before(m, a.first, a.second, b.first, b.second);
                    });
  std::vector<std::size_t> out(count);
  for (std::size_t i = 0; i < count; ++i) out[i] = static_cast<std::size_t>(c[i].second);
  return out;
}

SearchResult IvfFlatIndex::search(MatrixView queries, const SearchParams& params) const {
  detail::validate_k(params.k);
  detail::validate_matrix(queries, dimension(), "queries");
  if (params.nprobe < 0) throw InvalidArgument("nprobe must be >= 0");
  const std::size_t nq = queries.rows, k = static_cast<std::size_t>(params.k);
  SearchResult r;
  r.num_queries = nq;
  r.k = k;
  r.scores.assign(nq * k, worst_score(metric()));
  r.ids.assign(nq * k, kInvalidId);
  if (nq == 0 || size() == 0 || !is_trained()) return r;
  const std::size_t nprobe =
      std::min(ivf_.nlist, params.nprobe > 0 ? static_cast<std::size_t>(params.nprobe) : ivf_.nprobe);
  const Metric m = metric();
  std::vector<std::pair<float, idx_t>> cand;
  for (std::size_t q = 0; q < nq; ++q) {
    cand.clear();
    for (std::size_t l : nearest_lists(queries.row(q), nprobe)) {
      for (std::size_t row : lists_[l]) {
        cand.emplace_back(reference::score(m, queries.row(q), store_.row(row), dimension()), store_.id(row));
      }
    }
    const std::size_t keep = std::min(k, cand.size());
    std::partial_sort(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(keep), cand.end(),
                      [m](const auto& a, const auto& b) {
                        return reference::ranks_before(m, a.first, a.second, b.first, b.second);
                      });
    for (std::size_t j = 0; j < keep; ++j) {
      r.scores[q * k + j] = cand[j].first;
      r.ids[q * k + j] = cand[j].second;
    }
  }
  return r;
}

void IvfFlatIndex::reset() {
  store_.clear();
  for (auto& l : lists_) l.clear();
}

IndexStats IvfFlatIndex::stats() const {
  IndexStats s;
  s.ntotal = size();
  s.dimension = dimension();
  s.metric = metric();
  s.device = Device::cpu();
  s.host_bytes = store_.memory_bytes() + centroids_.size() * sizeof(float) + size() * sizeof(std::size_t);
  return s;
}

std::unique_ptr<IvfIndex> make_ivf_flat_index(const IndexConfig& config, const IvfConfig& ivf) {
  config.validate();
  ivf.validate();
  if (config.device.type == DeviceType::kCpu) return std::make_unique<IvfFlatIndex>(config, ivf);
#if WARPINDEX_WITH_CUDA
  return std::make_unique<cuda::GpuIvfFlatIndex>(config, ivf);
#else
  throw NotSupported("IVF on '" + config.device.to_string() +
                     "' requested, but WarpIndex was built without CUDA (-DWARPINDEX_ENABLE_CUDA=ON).");
#endif
}

}  // namespace warpindex
