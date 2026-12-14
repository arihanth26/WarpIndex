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

/// Nearest centroid per point on the GPU (ties -> smaller index). Shared by the GPU IVF indexes.
void ivf_assign_gpu(const IndexConfig& c, MatrixView points, MatrixView cents,
                    std::vector<std::int64_t>& out);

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
  void set_centroids(const std::vector<float>& centroids) override;
  std::vector<std::int64_t> probe_lists(MatrixView queries, std::size_t nprobe) const override;
  void warm_cache(MatrixView queries, std::size_t nprobe) override;
  IvfCacheStats cache_stats() const override;
  void reset_cache_stats() override;
  void set_labels(IdView ids, const std::int32_t* labels) override;
  void set_tags(IdView ids, const std::int64_t* indptr, const std::int32_t* tags) override;
  std::size_t remove_ids(IdView ids) override;
  void export_rows(std::vector<float>& vectors, std::vector<idx_t>& ids,
                   std::vector<std::int32_t>& labels) const override;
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
