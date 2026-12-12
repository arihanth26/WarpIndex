// SPDX-License-Identifier: MIT
//
// GPU-resident exact flat index (CUDA backend).
//
// This header is deliberately free of CUDA includes (pimpl) so that host-only
// translation units — the factory, the Python bindings, tests — can use it
// with any C++17 compiler.
//
// STATUS: correctness-validated on NVIDIA V100 (sm_70) and H100 (sm_90), PACE ICE,
// 2026-12-12. Performance not yet characterised. See docs/DEVELOPMENT_STATUS.md.
//
// Search algorithm (per query tile of size T):
//   1. upload T queries (pageable H2D copy on the index stream);
//   2. cosine only: compute query norms;
//   3. naive score kernel -> (T x n) score matrix in ascending-ID order;
//   4. CUB stable segmented radix sort + gather -> (T x k) results;
//   5. download results (D2H).
// Temporary memory is O(T * n) and bounded by IndexConfig::max_workspace_bytes:
//   per query row ~ 16 n bytes (scores, sorted scores, ranks in/out)
//                 + 4 d (query) + 12 k (results) + CUB temp storage.
// T is the largest tile that fits the budget (also capped at 65535 and by
// the INT32 item limit of the CUB sort). If T would be 0 the search throws
// ResourceLimitExceeded instead of allocating.
//
// Persistent device memory: 4 n d (vectors) + 4 n (rank map) + 8 n (IDs by
// rank) + 4 n (norms, cosine only), plus geometric growth slack (1.5x).
#pragma once

#include <cstddef>
#include <memory>

#include "warpindex/config.hpp"
#include "warpindex/index.hpp"

namespace warpindex::cuda {

class GpuFlatIndex final : public Index {
 public:
  explicit GpuFlatIndex(const IndexConfig& config);
  ~GpuFlatIndex() override;

  std::size_t dimension() const noexcept override;
  Metric metric() const noexcept override;
  Device device() const noexcept override;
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

  /// Query tile size that search() would use for this many queries (for
  /// tests and benchmark planning). Throws ResourceLimitExceeded if even one
  /// query does not fit in the workspace budget.
  std::size_t plan_query_tile(std::size_t num_queries, std::size_t k) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace warpindex::cuda
