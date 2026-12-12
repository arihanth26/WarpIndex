// SPDX-License-Identifier: MIT
#include "index/ivf_pq_base.hpp"

#include <algorithm>
#include <string>

#include "index/ivf_common.hpp"
#include "index/pq.hpp"
#include "index/serialize.hpp"
#include "index/validation.hpp"
#include "warpindex/cpu_flat_index.hpp"
#include "warpindex/error.hpp"

namespace warpindex::detail {

IvfPqBase::IvfPqBase(const IndexConfig& config, const IvfPqConfig& pq) : config_(config), pq_(pq) {
  config_.validate();
  pq_.validate(config_.dimension);
}

void IvfPqBase::set_nprobe(std::size_t nprobe) {
  if (nprobe == 0) throw InvalidArgument("IVF: nprobe must be >= 1");
  pq_.ivf.nprobe = nprobe;
}

std::vector<std::size_t> IvfPqBase::list_sizes() const {
  std::vector<std::size_t> s(is_trained() ? pq_.ivf.nlist : 0, 0);
  for (std::int32_t l : list_of_) ++s[static_cast<std::size_t>(l)];
  return s;
}

void IvfPqBase::set_centroids(const std::vector<float>&) {
  throw NotSupported("IVF-PQ needs codebooks as well as centroids: use train() or load_index()");
}

std::vector<float> IvfPqBase::prepare_queries(MatrixView q) const {
  std::vector<float> out(q.data, q.data + q.rows * q.cols);
  if (config_.metric == Metric::kCosine) normalize_rows(out, q.cols);
  return out;
}

std::size_t IvfPqBase::effective_nprobe(const SearchParams& p) const {
  return std::min(pq_.ivf.nlist, p.nprobe > 0 ? static_cast<std::size_t>(p.nprobe) : pq_.ivf.nprobe);
}

void IvfPqBase::train(MatrixView vectors) {
  validate_matrix(vectors, dimension(), "training vectors");
  if (registry_.size() > 0) throw InvalidArgument("IVF: train() is only allowed while the index is empty");
  const std::size_t d = dimension();
  // Deterministic sample (every s-th row) shared by the coarse and PQ stages.
  const std::size_t want = std::min(vectors.rows, pq_.ivf.max_train_points);
  if (want < std::max(pq_.ivf.nlist, kPqKsub)) {
    throw InvalidArgument("IVF-PQ: need at least max(nlist, 256) = " +
                          std::to_string(std::max(pq_.ivf.nlist, kPqKsub)) + " training vectors");
  }
  const std::size_t step = vectors.rows / want;
  std::vector<float> sample(want * d);
  for (std::size_t i = 0; i < want; ++i)
    std::copy(vectors.row(i * step), vectors.row(i * step) + d, sample.begin() + i * d);
  if (config_.metric == Metric::kCosine) normalize_rows(sample, d);
  const MatrixView sv{sample.data(), want, d};
  cents_ = kmeans_train(sv, pq_.ivf.nlist, coarse_metric(), pq_.ivf.kmeans_iters, pq_.ivf.seed, want,
                        coarse_assign());
  std::vector<std::int64_t> lists;
  coarse_assign()(sv, MatrixView{cents_.data(), pq_.ivf.nlist, d}, lists);
  const auto res = residuals(sv, cents_, lists);
  cb_ = pq_train(MatrixView{res.data(), want, d}, pq_.m, pq_.pq_iters, pq_.ivf.seed + 1, want, l2_assign());
  on_trained();
}

void IvfPqBase::add(MatrixView vectors) {
  validate_matrix(vectors, dimension(), "vectors");
  add_rows(vectors, registry_.prepare_auto(vectors.rows));
}

void IvfPqBase::add_with_ids(MatrixView vectors, IdView ids) {
  validate_matrix(vectors, dimension(), "vectors");
  validate_id_view(ids, vectors.rows);
  add_rows(vectors, registry_.prepare_explicit(ids));
}

void IvfPqBase::add_rows(MatrixView vectors, const std::vector<idx_t>& ids) {
  if (!is_trained()) throw InvalidArgument("IVF: call train() before adding vectors");
  if (vectors.rows == 0) return;
  const std::size_t d = dimension();
  std::vector<float> x(vectors.data, vectors.data + vectors.rows * d);
  if (config_.metric == Metric::kCosine) normalize_rows(x, d);
  const MatrixView xv{x.data(), vectors.rows, d};
  std::vector<std::int64_t> lists;
  coarse_assign()(xv, MatrixView{cents_.data(), pq_.ivf.nlist, d}, lists);
  const auto res = residuals(xv, cents_, lists);
  const auto codes = pq_encode(MatrixView{res.data(), vectors.rows, d}, pq_.m, cb_, l2_assign());
  // Commit (no throwing operations below except allocation).
  registry_.commit(ids);
  labels_.append(ids);
  for (std::int64_t l : lists) list_of_.push_back(static_cast<std::int32_t>(l));
  codes_.insert(codes_.end(), codes.begin(), codes.end());
  if (pq_.keep_raw) raw_.insert(raw_.end(), vectors.data, vectors.data + vectors.rows * d);
  on_rows_changed();
}

void IvfPqBase::set_labels(IdView ids, const std::int32_t* labels) {
  labels_.set(ids, labels);
  on_labels_changed();
}

std::size_t IvfPqBase::remove_ids(IdView ids) {
  const std::size_t n = labels_.remove(ids).size();
  if (n) on_labels_changed();
  return n;
}

void IvfPqBase::export_rows(std::vector<float>& vectors, std::vector<idx_t>& ids,
                            std::vector<std::int32_t>& labels) const {
  if (!pq_.keep_raw) throw NotSupported("IVF-PQ without keep_raw stores only codes; use save_index()");
  vectors.clear();
  ids.clear();
  labels.clear();
  const std::size_t d = dimension();
  for (std::size_t r = 0; r < list_of_.size(); ++r) {
    if (labels_.label(r) == kDeletedLabel) continue;
    vectors.insert(vectors.end(), raw_.begin() + static_cast<std::ptrdiff_t>(r * d),
                   raw_.begin() + static_cast<std::ptrdiff_t>((r + 1) * d));
    ids.push_back(registry_.ids()[r]);
    labels.push_back(labels_.label(r));
  }
}

void IvfPqBase::reset() {
  registry_.clear();
  labels_.clear();
  list_of_.clear();
  codes_.clear();
  raw_.clear();
  on_rows_changed();
}

IndexStats IvfPqBase::stats() const {
  IndexStats s;
  s.ntotal = size();
  s.dimension = dimension();
  s.metric = metric();
  s.device = device();
  s.host_bytes = codes_.size() + raw_.size() * sizeof(float) + list_of_.size() * sizeof(std::int32_t) +
                 registry_.memory_bytes() + labels_.memory_bytes() +
                 (cents_.size() + cb_.size()) * sizeof(float);
  return s;
}

SearchResult IvfPqBase::rerank_exact(MatrixView queries, const SearchResult& approx, std::size_t k) const {
  if (!pq_.keep_raw) throw InvalidArgument("rerank needs IvfPqConfig::keep_raw = true");
  const std::size_t nq = queries.rows, kk = approx.k, d = dimension();
  const Metric m = metric();
  SearchResult r;
  r.num_queries = nq;
  r.k = k;
  r.scores.assign(nq * k, worst_score(m));
  r.ids.assign(nq * k, kInvalidId);
  r.timings = approx.timings;
  std::vector<std::pair<float, idx_t>> c;
  for (std::size_t q = 0; q < nq; ++q) {
    c.clear();
    for (std::size_t j = 0; j < kk; ++j) {
      const idx_t id = approx.ids[q * kk + j];
      if (id == kInvalidId) continue;
      const std::int64_t row = labels_.row_of(id);
      if (row < 0) continue;
      c.emplace_back(reference::score(m, queries.row(q), raw_.data() + static_cast<std::size_t>(row) * d, d),
                     id);
    }
    const std::size_t keep = std::min(k, c.size());
    std::partial_sort(c.begin(), c.begin() + static_cast<std::ptrdiff_t>(keep), c.end(),
                      [m](const auto& a, const auto& b) {
                        return reference::ranks_before(m, a.first, a.second, b.first, b.second);
                      });
    for (std::size_t j = 0; j < keep; ++j) {
      r.scores[q * k + j] = c[j].first;
      r.ids[q * k + j] = c[j].second;
    }
  }
  return r;
}

void IvfPqBase::save_payload(std::ostream& out) const {
  write_ivf_pq_config(out, pq_);
  Writer w(out);
  w.vec(cents_);
  w.vec(cb_);
  // Live rows only (compaction).
  std::vector<std::int32_t> lo, lab;
  std::vector<std::uint8_t> codes;
  std::vector<idx_t> ids;
  std::vector<float> raw;
  const std::size_t d = dimension(), m = pq_.m;
  for (std::size_t r = 0; r < list_of_.size(); ++r) {
    if (labels_.label(r) == kDeletedLabel) continue;
    lo.push_back(list_of_[r]);
    lab.push_back(labels_.label(r));
    ids.push_back(registry_.ids()[r]);
    codes.insert(codes.end(), codes_.begin() + static_cast<std::ptrdiff_t>(r * m),
                 codes_.begin() + static_cast<std::ptrdiff_t>((r + 1) * m));
    if (pq_.keep_raw) {
      raw.insert(raw.end(), raw_.begin() + static_cast<std::ptrdiff_t>(r * d),
                 raw_.begin() + static_cast<std::ptrdiff_t>((r + 1) * d));
    }
  }
  w.vec(lo);
  w.vec(codes);
  w.vec(ids);
  w.vec(lab);
  w.vec(raw);
}

void IvfPqBase::restore(std::vector<float> centroids, std::vector<float> codebooks,
                        std::vector<std::int32_t> list_of, std::vector<std::uint8_t> codes,
                        std::vector<idx_t> ids, std::vector<std::int32_t> labels, std::vector<float> raw) {
  if (registry_.size() > 0) throw InvalidArgument("IVF-PQ restore: index must be empty");
  const std::size_t d = dimension(), n = ids.size();
  if (centroids.size() != pq_.ivf.nlist * d || codebooks.size() != pq_.m * kPqKsub * dsub() ||
      list_of.size() != n || codes.size() != n * pq_.m || labels.size() != n ||
      (pq_.keep_raw ? raw.size() != n * d : !raw.empty())) {
    throw InvalidArgument("IVF-PQ restore: inconsistent sizes");
  }
  for (std::int32_t l : list_of) {
    if (l < 0 || static_cast<std::size_t>(l) >= pq_.ivf.nlist)
      throw InvalidArgument("IVF-PQ restore: bad list id");
  }
  const auto checked = registry_.prepare_explicit(IdView{ids.data(), n});
  cents_ = std::move(centroids);
  cb_ = std::move(codebooks);
  on_trained();
  registry_.commit(checked);
  labels_.append(checked);
  list_of_ = std::move(list_of);
  codes_ = std::move(codes);
  raw_ = std::move(raw);
  std::vector<idx_t> li;
  std::vector<std::int32_t> ll;
  for (std::size_t i = 0; i < n; ++i) {
    if (labels[i] != 0) {
      li.push_back(ids[i]);
      ll.push_back(labels[i]);
    }
  }
  if (!li.empty()) labels_.set(IdView{li.data(), li.size()}, ll.data());
  on_rows_changed();
  on_labels_changed();
}

}  // namespace warpindex::detail
