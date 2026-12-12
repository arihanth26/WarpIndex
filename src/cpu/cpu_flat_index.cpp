// SPDX-License-Identifier: MIT
//
// CPU reference flat index: brute-force scoring + std::partial_sort Top-K.
// Complexity per query: O(n * d) scoring, O(n log k) selection, O(n) memory.
#include "warpindex/cpu_flat_index.hpp"

#include <algorithm>
#include <utility>
#include <vector>

#include "index/labels.hpp"
#include "index/validation.hpp"
#include "warpindex/error.hpp"

namespace warpindex {

CpuFlatIndex::CpuFlatIndex(std::size_t dimension, Metric metric)
    : metric_(metric), store_(dimension), labels_(std::make_unique<detail::LabelTable>()) {}

CpuFlatIndex::~CpuFlatIndex() = default;

std::size_t CpuFlatIndex::size() const noexcept {
  return labels_->live();
}

CpuFlatIndex::CpuFlatIndex(const IndexConfig& config)
    : CpuFlatIndex((config.validate(), config.dimension), config.metric) {
  if (config.device.type != DeviceType::kCpu) {
    throw InvalidArgument("CpuFlatIndex requires device 'cpu' (got '" + config.device.to_string() + "')");
  }
}

void CpuFlatIndex::add(MatrixView vectors) {
  const std::size_t before = store_.size();
  store_.append_auto(vectors);
  const auto& all = store_.registry().ids();
  labels_->append(std::vector<idx_t>(all.begin() + static_cast<std::ptrdiff_t>(before), all.end()));
}

void CpuFlatIndex::add_with_ids(MatrixView vectors, IdView ids) {
  store_.append(vectors, ids);
  labels_->append(std::vector<idx_t>(ids.data, ids.data + ids.size));
}

void CpuFlatIndex::reset() {
  store_.clear();
  labels_->clear();
}

void CpuFlatIndex::set_labels(IdView ids, const std::int32_t* labels) {
  labels_->set(ids, labels);
}

std::size_t CpuFlatIndex::remove_ids(IdView ids) {
  return labels_->remove(ids).size();
}

void CpuFlatIndex::export_rows(std::vector<float>& vectors, std::vector<idx_t>& ids,
                               std::vector<std::int32_t>& labels) const {
  vectors.clear();
  ids.clear();
  labels.clear();
  const std::size_t d = dimension();
  for (std::size_t r = 0; r < store_.size(); ++r) {
    if (labels_->label(r) == kDeletedLabel) continue;
    vectors.insert(vectors.end(), store_.row(r), store_.row(r) + d);
    ids.push_back(store_.id(r));
    labels.push_back(labels_->label(r));
  }
}

SearchResult CpuFlatIndex::search(MatrixView queries, const SearchParams& params) const {
  detail::validate_k(params.k);
  detail::validate_matrix(queries, dimension(), "queries");

  const std::size_t nq = queries.rows;
  const std::size_t k = static_cast<std::size_t>(params.k);
  const std::size_t rows = store_.size();
  const std::size_t d = dimension();
  const std::uint64_t mask = params.label_mask;

  SearchResult result;
  result.num_queries = nq;
  result.k = k;
  detail::validate_shape_overflow(nq, k, "result");
  result.scores.assign(nq * k, worst_score(metric_));
  result.ids.assign(nq * k, kInvalidId);

  std::vector<std::pair<float, idx_t>> candidates;
  candidates.reserve(rows);
  const Metric metric = metric_;
  auto better = [metric](const std::pair<float, idx_t>& a, const std::pair<float, idx_t>& b) {
    return reference::ranks_before(metric, a.first, a.second, b.first, b.second);
  };

  for (std::size_t q = 0; q < nq; ++q) {
    const float* qv = queries.row(q);
    candidates.clear();
    for (std::size_t i = 0; i < rows; ++i) {
      if (!labels_->allowed(i, mask)) continue;
      candidates.emplace_back(reference::score(metric_, qv, store_.row(i), d), store_.id(i));
    }
    const std::size_t keep = std::min(k, candidates.size());
    std::partial_sort(candidates.begin(), candidates.begin() + static_cast<std::ptrdiff_t>(keep),
                      candidates.end(), better);
    for (std::size_t j = 0; j < keep; ++j) {
      result.scores[q * k + j] = candidates[j].first;
      result.ids[q * k + j] = candidates[j].second;
    }
  }
  return result;
}

IndexStats CpuFlatIndex::stats() const {
  IndexStats s;
  s.ntotal = size();
  s.dimension = dimension();
  s.metric = metric_;
  s.device = Device::cpu();
  s.host_bytes = store_.memory_bytes() + labels_->memory_bytes();
  s.device_bytes = 0;
  return s;
}

}  // namespace warpindex
