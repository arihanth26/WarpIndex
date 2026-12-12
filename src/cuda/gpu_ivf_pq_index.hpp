// SPDX-License-Identifier: MIT
//
// GPU IVF-PQ index (Phase 2). Host-only header.
//
// STATUS: compiles in CI; GPU correctness pending (campaign 2).
//
// Training and encoding run the assignment steps on the GPU (GpuFlatIndex,
// k = 1); the shared host state lives in detail::IvfPqBase. Search:
//   coarse   GpuFlatIndex over the centroids (k = nprobe), probes to host;
//   scan     ivfpq_scan_kernel, grid (nprobe, queries), 256 threads: the block
//            builds the m x 256 ADC lookup table for (query, list) in shared
//            memory (4 * (256 m + d) bytes; m <= 64), then each thread scores
//            list entries by summing m table lookups;
//   select   bitonic_reduce_and_gather (k * rerank <= 512);
//   rerank   optional exact rescoring on the host (keep_raw).
#pragma once

#include <memory>

#include "index/ivf_pq_base.hpp"

namespace warpindex::cuda {

class GpuIvfPqIndex final : public ::warpindex::detail::IvfPqBase {
 public:
  GpuIvfPqIndex(const IndexConfig& config, const IvfPqConfig& pq);
  ~GpuIvfPqIndex() override;

  std::vector<std::int64_t> probe_lists(MatrixView queries, std::size_t nprobe) const override;
  SearchResult search(MatrixView queries, const SearchParams& params) const override;
  IndexStats stats() const override;

 private:
  ::warpindex::detail::AssignFn coarse_assign() const override;
  ::warpindex::detail::AssignFn l2_assign() const override;
  void on_trained() override;
  void on_rows_changed() override;
  void on_labels_changed() override;

  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace warpindex::cuda
