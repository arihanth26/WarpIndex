// SPDX-License-Identifier: MIT
//
// CPU reference flat index: brute-force scoring + std::partial_sort Top-K.
// Complexity per query: O(n * d) scoring, O(n log k) selection, O(n) memory.
#include "warpindex/cpu_flat_index.hpp"

#include <algorithm>
#include <utility>
#include <vector>

#include "index/validation.hpp"
#include "warpindex/error.hpp"

namespace warpindex {

CpuFlatIndex::CpuFlatIndex(std::size_t dimension, Metric metric) : metric_(metric), store_(dimension) {}

CpuFlatIndex::CpuFlatIndex(const IndexConfig& config)
    : CpuFlatIndex((config.validate(), config.dimension), config.metric) {
  if (config.device.type != DeviceType::kCpu) {
    throw InvalidArgument("CpuFlatIndex requires device 'cpu' (got '" + config.device.to_string() + "')");
  }
}

void CpuFlatIndex::add(MatrixView vectors) {
  store_.append_auto(vectors);
}

void CpuFlatIndex::add_with_ids(MatrixView vectors, IdView ids) {
  store_.append(vectors, ids);
}

void CpuFlatIndex::reset() {
  store_.clear();
}

SearchResult CpuFlatIndex::search(MatrixView queries, const SearchParams& params) const {
  detail::validate_k(params.k);
  detail::validate_matrix(queries, dimension(), "queries");

  const std::size_t nq = queries.rows;
  const std::size_t k = static_cast<std::size_t>(params.k);
  const std::size_t n = store_.size();
  const std::size_t d = dimension();
  const std::size_t keep = std::min(k, n);

  SearchResult result;
  result.num_queries = nq;
  result.k = k;
  detail::validate_shape_overflow(nq, k, "result");
  result.scores.assign(nq * k, worst_score(metric_));
  result.ids.assign(nq * k, kInvalidId);

  std::vector<std::pair<float, idx_t>> candidates(n);
  const Metric metric = metric_;
  auto better = [metric](const std::pair<float, idx_t>& a, const std::pair<float, idx_t>& b) {
    return reference::ranks_before(metric, a.first, a.second, b.first, b.second);
  };

  for (std::size_t q = 0; q < nq; ++q) {
    const float* qv = queries.row(q);
    for (std::size_t i = 0; i < n; ++i) {
      candidates[i] = {reference::score(metric_, qv, store_.row(i), d), store_.id(i)};
    }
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
  s.host_bytes = store_.memory_bytes();
  s.device_bytes = 0;
  return s;
}

}  // namespace warpindex
