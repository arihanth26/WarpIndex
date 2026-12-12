// SPDX-License-Identifier: MIT
//
// CPU exact-search reference index (the correctness oracle).
//
// Design goals, in priority order: (1) obviously correct, (2) deterministic,
// (3) readable. It is deliberately NOT optimised: distances are accumulated
// in double precision with a plain loop, and Top-K uses std::partial_sort.
// A competitive CPU baseline (BLAS / SIMD / threads) is tracked separately so
// that reference correctness is never confused with baseline performance.
#pragma once

#include <cstddef>

#include "warpindex/config.hpp"
#include "warpindex/index.hpp"
#include "warpindex/vector_store.hpp"

namespace warpindex::detail {
class LabelTable;
}

namespace warpindex {

namespace reference {

/// Squared Euclidean distance, accumulated in double, rounded to float.
float l2_squared(const float* a, const float* b, std::size_t dim) noexcept;
/// Inner product, accumulated in double, rounded to float.
float inner_product(const float* a, const float* b, std::size_t dim) noexcept;
/// Cosine similarity, accumulated in double; 0.0 if either norm is zero.
float cosine_similarity(const float* a, const float* b, std::size_t dim) noexcept;
/// Dispatches on `metric`. Returns the score as defined in types.hpp.
float score(Metric metric, const float* a, const float* b, std::size_t dim) noexcept;

/// True if score `a` (with id `ida`) ranks strictly before score `b` (id `idb`)
/// under `metric`: better score first, then smaller ID. -0.0 and +0.0 compare
/// equal (IEEE), so they fall through to the ID tie-break.
inline bool ranks_before(Metric metric, float a, idx_t ida, float b, idx_t idb) noexcept {
  if (a != b) return higher_is_better(metric) ? a > b : a < b;
  return ida < idb;
}

}  // namespace reference

/// Exact flat index on the host. See index.hpp for the full contract.
class CpuFlatIndex final : public Index {
 public:
  CpuFlatIndex(std::size_t dimension, Metric metric);
  explicit CpuFlatIndex(const IndexConfig& config);

  std::size_t dimension() const noexcept override { return store_.dimension(); }
  Metric metric() const noexcept override { return metric_; }
  Device device() const noexcept override { return Device::cpu(); }
  std::size_t size() const noexcept override;

  void add(MatrixView vectors) override;
  void add_with_ids(MatrixView vectors, IdView ids) override;
  SearchResult search(MatrixView queries, const SearchParams& params) const override;
  void reset() override;
  IndexStats stats() const override;
  void set_labels(IdView ids, const std::int32_t* labels) override;
  std::size_t remove_ids(IdView ids) override;
  void export_rows(std::vector<float>& vectors, std::vector<idx_t>& ids,
                   std::vector<std::int32_t>& labels) const override;
  ~CpuFlatIndex() override;

  /// Direct access to stored vectors (row-major, insertion order).
  const HostVectorStore& store() const noexcept { return store_; }

 private:
  Metric metric_;
  HostVectorStore store_;
  std::unique_ptr<detail::LabelTable> labels_;
};

}  // namespace warpindex
