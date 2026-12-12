// SPDX-License-Identifier: MIT
//
// GPU IVF-Flat index (Phase 2). Host-only header (pimpl).
//
// STATUS: Phase 2 work in progress. GPU correctness pending; see
// docs/DEVELOPMENT_STATUS.md.
//
// Layout and search:
//   * k-means: assignment on the GPU (a GpuFlatIndex over the current
//     centroids, k = 1), mean update on the host (index/kmeans.hpp).
//   * Storage: vectors grouped by list in device memory, list offsets, each
//     vector's global rank (ascending-ID order) and IDs by rank. A host copy
//     of the vectors and their list labels is kept so the device layout can be
//     rebuilt after each add (simple, O(n d) per add; Phase 3 makes it
//     incremental).
//   * Search: coarse step = GpuFlatIndex over the centroids (k = nprobe) with
//     the probe lists copied back to the host (a small round trip; fusing it
//     is future work). Scan step = one block per (query, probe): each warp
//     scores one list vector at a time (lanes over dimensions, coalesced
//     row reads, warp-shuffle sum) into a padded candidate row of
//     nprobe x max_list_length slots. Select step = bitonic_reduce_and_gather
//     (same (score, rank) order as every other path).
//   * Limits: k <= 512; workspace per query ~ 16 x nprobe x max_list bytes.
#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include "warpindex/ivf_index.hpp"

namespace warpindex::cuda {

class GpuIvfFlatIndex final : public IvfIndex {
 public:
  GpuIvfFlatIndex(const IndexConfig& config, const IvfConfig& ivf);
  ~GpuIvfFlatIndex() override;

  std::size_t dimension() const noexcept override;
  Metric metric() const noexcept override;
  Device device() const noexcept override;
  std::size_t size() const noexcept override;

  void train(MatrixView vectors) override;
  bool is_trained() const noexcept override;
  const IvfConfig& ivf_config() const noexcept override;
  void set_nprobe(std::size_t nprobe) override;
  std::vector<float> centroids() const override;
  std::vector<std::size_t> list_sizes() const override;

  void add(MatrixView vectors) override;
  void add_with_ids(MatrixView vectors, IdView ids) override;
  SearchResult search(MatrixView queries, const SearchParams& params) const override;
  void reset() override;
  IndexStats stats() const override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace warpindex::cuda
