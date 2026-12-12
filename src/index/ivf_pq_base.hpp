// SPDX-License-Identifier: MIT
//
// Host-side state and logic shared by the CPU and GPU IVF-PQ indexes
// (internal). Subclasses provide the assignment functions (CPU or GPU) and
// the search; device copies are refreshed through the on_* hooks.
#pragma once

#include <vector>

#include "index/kmeans.hpp"
#include "index/labels.hpp"
#include "warpindex/ivf_pq_index.hpp"
#include "warpindex/vector_store.hpp"

namespace warpindex::detail {

class IvfPqBase : public IvfPqIndex {
 public:
  IvfPqBase(const IndexConfig& config, const IvfPqConfig& pq);

  std::size_t dimension() const noexcept override { return config_.dimension; }
  Metric metric() const noexcept override { return config_.metric; }
  Device device() const noexcept override { return config_.device; }
  std::size_t size() const noexcept override { return labels_.live(); }

  void train(MatrixView vectors) override;
  bool is_trained() const noexcept override { return !cb_.empty(); }
  const IvfConfig& ivf_config() const noexcept override { return pq_.ivf; }
  const IvfPqConfig& pq_config() const noexcept override { return pq_; }
  void set_nprobe(std::size_t nprobe) override;
  std::vector<float> centroids() const override { return cents_; }
  std::vector<float> codebooks() const override { return cb_; }
  std::vector<std::size_t> list_sizes() const override;
  void set_centroids(const std::vector<float>& centroids) override;
  std::size_t code_bytes() const noexcept override { return codes_.size(); }

  void add(MatrixView vectors) override;
  void add_with_ids(MatrixView vectors, IdView ids) override;
  void set_labels(IdView ids, const std::int32_t* labels) override;
  std::size_t remove_ids(IdView ids) override;
  void export_rows(std::vector<float>& vectors, std::vector<idx_t>& ids,
                   std::vector<std::int32_t>& labels) const override;
  void reset() override;
  IndexStats stats() const override;
  void save_payload(std::ostream& out) const override;
  void restore(std::vector<float> centroids, std::vector<float> codebooks, std::vector<std::int32_t> list_of,
               std::vector<std::uint8_t> codes, std::vector<idx_t> ids, std::vector<std::int32_t> labels,
               std::vector<float> raw) override;

 protected:
  /// Metric used by the coarse quantizer (cosine data is normalised, so cosine).
  Metric coarse_metric() const noexcept { return config_.metric; }
  virtual AssignFn coarse_assign() const = 0;  ///< nearest centroid, coarse metric
  virtual AssignFn l2_assign() const = 0;      ///< nearest sub-centroid, L2
  virtual void on_trained() {}
  virtual void on_rows_changed() {}
  virtual void on_labels_changed() {}

  /// Query copy prepared for scoring (normalised for cosine).
  std::vector<float> prepare_queries(MatrixView q) const;
  /// Exact rescoring of approximate candidates with the raw vectors.
  SearchResult rerank_exact(MatrixView queries, const SearchResult& approx, std::size_t k) const;
  std::size_t effective_nprobe(const SearchParams& p) const;
  std::size_t dsub() const noexcept { return config_.dimension / pq_.m; }

  IndexConfig config_;
  IvfPqConfig pq_;
  std::vector<float> cents_;  // nlist x d
  std::vector<float> cb_;     // m x 256 x dsub
  IdRegistry registry_;
  LabelTable labels_;
  std::vector<std::int32_t> list_of_;  // per row
  std::vector<std::uint8_t> codes_;    // rows x m
  std::vector<float> raw_;             // rows x d (keep_raw only; original, not normalised)

 private:
  void add_rows(MatrixView vectors, const std::vector<idx_t>& ids);
};

}  // namespace warpindex::detail
