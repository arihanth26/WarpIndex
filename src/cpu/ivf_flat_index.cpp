// SPDX-License-Identifier: MIT
//
// CPU reference IVF-Flat index (the IVF correctness oracle).
#include <algorithm>
#include <string>
#include <utility>

#include "index/ivf_common.hpp"
#include "index/kmeans.hpp"
#include "index/labels.hpp"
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
  if (cache_policy != "lru" && cache_policy != "gdsf" && cache_policy != "static") {
    throw InvalidArgument("IVF: cache_policy must be lru, gdsf or static");
  }
  if (gpu_cache_bytes > 0 && fp16_storage)
    throw NotSupported("IVF: the GPU list cache does not support fp16_storage");
}

IvfFlatIndex::IvfFlatIndex(const IndexConfig& config, const IvfConfig& ivf)
    : config_(config),
      ivf_(ivf),
      store_((config.validate(), config.dimension)),
      labels_(std::make_unique<detail::LabelTable>()) {
  ivf_.validate();
}

IvfFlatIndex::~IvfFlatIndex() = default;

std::size_t IvfFlatIndex::size() const noexcept {
  return labels_->live();
}

void IvfFlatIndex::set_centroids(const std::vector<float>& centroids) {
  if (store_.size() > 0)
    throw InvalidArgument("IVF: set_centroids() is only allowed while the index is empty");
  if (centroids.size() != ivf_.nlist * dimension()) {
    throw InvalidArgument("IVF: centroids must have nlist x dimension values");
  }
  detail::validate_matrix(MatrixView{centroids.data(), ivf_.nlist, dimension()}, dimension(), "centroids");
  centroids_ = centroids;
  lists_.assign(ivf_.nlist, {});
}

std::vector<std::int64_t> IvfFlatIndex::probe_lists(MatrixView queries, std::size_t nprobe) const {
  detail::validate_matrix(queries, dimension(), "queries");
  if (!is_trained()) throw InvalidArgument("IVF: index is not trained");
  const std::size_t np = std::min(std::max<std::size_t>(nprobe, 1), ivf_.nlist);
  std::vector<std::int64_t> out(queries.rows * np);
  for (std::size_t q = 0; q < queries.rows; ++q) {
    const auto best = nearest_lists(queries.row(q), np);
    for (std::size_t j = 0; j < np; ++j) out[q * np + j] = best[j].second;
  }
  return out;
}

void IvfFlatIndex::set_labels(IdView ids, const std::int32_t* labels) {
  labels_->set(ids, labels);
}

std::size_t IvfFlatIndex::remove_ids(IdView ids) {
  return labels_->remove(ids).size();
}

void IvfFlatIndex::export_rows(std::vector<float>& vectors, std::vector<idx_t>& ids,
                               std::vector<std::int32_t>& labels) const {
  vectors.clear();
  ids.clear();
  labels.clear();
  for (std::size_t r = 0; r < store_.size(); ++r) {
    if (labels_->label(r) == kDeletedLabel) continue;
    vectors.insert(vectors.end(), store_.row(r), store_.row(r) + dimension());
    ids.push_back(store_.id(r));
    labels.push_back(labels_->label(r));
  }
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
  labels_->append(ids);
  for (std::size_t i = 0; i < vectors.rows; ++i)
    lists_[static_cast<std::size_t>(labels[i])].push_back(first + i);
}

// The `count` best lists for v: (score, then list index), like any Top-K.
std::vector<std::pair<float, idx_t>> IvfFlatIndex::nearest_lists(const float* v, std::size_t count) const {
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
  c.resize(count);
  return c;
}

SearchResult IvfFlatIndex::search(MatrixView queries, const SearchParams& params) const {
  detail::validate_k(params.k);
  detail::validate_matrix(queries, dimension(), "queries");
  detail::validate_ivf_params(params);
  const std::size_t nq = queries.rows, k = static_cast<std::size_t>(params.k);
  SearchResult r;
  r.num_queries = nq;
  r.k = k;
  r.scores.assign(nq * k, worst_score(metric()));
  r.ids.assign(nq * k, kInvalidId);
  if (nq == 0 || size() == 0 || !is_trained() || params.label_mask == 0) return r;
  const std::size_t nprobe =
      std::min(ivf_.nlist, params.nprobe > 0 ? static_cast<std::size_t>(params.nprobe) : ivf_.nprobe);
  const Metric m = metric();
  // Phase 6 filter-aware probing: with a filter (or deletes), examine more
  // coarse candidates and skip lists without allowed vectors.
  const bool filtered = !labels_->unfiltered(params.label_mask);
  detail::ListLabelHist hist;
  if (filtered) {
    hist.reset(ivf_.nlist);
    for (std::size_t l = 0; l < ivf_.nlist; ++l) {
      for (std::size_t row : lists_[l]) hist.add(l, labels_->label(row));
    }
  }
  const std::size_t ncand = filtered ? detail::filtered_candidates(nprobe, ivf_.nlist) : nprobe;
  std::vector<std::pair<float, idx_t>> cand;
  std::vector<float> cs(ncand);
  std::vector<idx_t> ci(ncand);
  std::vector<std::int32_t> chosen(nprobe);
  for (std::size_t q = 0; q < nq; ++q) {
    cand.clear();
    const auto best = nearest_lists(queries.row(q), ncand);
    for (std::size_t j = 0; j < best.size(); ++j) {
      cs[j] = best[j].first;
      ci[j] = best[j].second;
    }
    const std::size_t used =
        detail::select_probes(m, cs.data(), ci.data(), best.size(), nprobe, params.adaptive_ratio,
                              filtered ? &hist : nullptr, params.label_mask, chosen.data());
    for (std::size_t j = 0; j < used; ++j) {
      for (std::size_t row : lists_[static_cast<std::size_t>(chosen[j])]) {
        if (!labels_->allowed(row, params.label_mask)) continue;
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
  labels_->clear();
  for (auto& l : lists_) l.clear();
}

IndexStats IvfFlatIndex::stats() const {
  IndexStats s;
  s.ntotal = size();
  s.dimension = dimension();
  s.metric = metric();
  s.device = Device::cpu();
  s.host_bytes = store_.memory_bytes() + labels_->memory_bytes() + centroids_.size() * sizeof(float) +
                 size() * sizeof(std::size_t);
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
