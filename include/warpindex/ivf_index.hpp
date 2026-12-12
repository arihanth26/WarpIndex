// SPDX-License-Identifier: MIT
//
// IVF-Flat approximate nearest-neighbour index (Phase 2).
//
// Training clusters a sample of vectors into `nlist` centroids with k-means
// (deterministic for a given seed). Each added vector is stored, unchanged, in
// the inverted list of its nearest centroid. A search scores the query
// against all centroids, probes the `nprobe` best lists, scores every vector
// in them exactly, and returns the top-k with the usual contract (score order,
// ties by ascending ID, padding with (worst, -1) when fewer than k candidates).
//
// With nprobe == nlist every vector is a candidate, so the result equals exact
// search (up to the backend's floating-point arithmetic).
//
// The coarse quantizer uses the index metric: nearest centroid by squared L2,
// by inner product, or by cosine (centroids are re-normalised each k-means
// iteration for cosine).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "warpindex/config.hpp"
#include "warpindex/index.hpp"
#include "warpindex/vector_store.hpp"

namespace warpindex {

struct IvfConfig {
  std::size_t nlist = 1024;   ///< Number of k-means centroids / inverted lists.
  std::size_t nprobe = 16;    ///< Default lists probed per query.
  int kmeans_iters = 20;      ///< Lloyd iterations.
  std::uint64_t seed = 1234;  ///< Training sample and initialisation seed.
  /// Training uses at most this many vectors (a seeded random sample).
  std::size_t max_train_points = std::size_t{256} * 1024;

  void validate() const;  ///< Throws InvalidArgument.
};

/// An IVF index: an Index that must be trained before vectors are added.
class IvfIndex : public Index {
 public:
  /// Runs k-means on (a sample of) `vectors`. Needs at least nlist vectors.
  /// Retraining is allowed only while the index is empty.
  virtual void train(MatrixView vectors) = 0;
  virtual bool is_trained() const noexcept = 0;
  virtual const IvfConfig& ivf_config() const noexcept = 0;
  virtual void set_nprobe(std::size_t nprobe) = 0;
  /// nlist x dimension, row-major (empty before training).
  virtual std::vector<float> centroids() const = 0;
  /// Vectors per inverted list (nlist entries).
  virtual std::vector<std::size_t> list_sizes() const = 0;
};

/// CPU reference implementation (the IVF correctness oracle): double-precision
/// scoring through warpindex::reference, simple and deterministic.
class IvfFlatIndex final : public IvfIndex {
 public:
  IvfFlatIndex(const IndexConfig& config, const IvfConfig& ivf);

  std::size_t dimension() const noexcept override { return config_.dimension; }
  Metric metric() const noexcept override { return config_.metric; }
  Device device() const noexcept override { return Device::cpu(); }
  std::size_t size() const noexcept override { return store_.size(); }

  void train(MatrixView vectors) override;
  bool is_trained() const noexcept override { return !centroids_.empty(); }
  const IvfConfig& ivf_config() const noexcept override { return ivf_; }
  void set_nprobe(std::size_t nprobe) override;
  std::vector<float> centroids() const override { return centroids_; }
  std::vector<std::size_t> list_sizes() const override;

  void add(MatrixView vectors) override;
  void add_with_ids(MatrixView vectors, IdView ids) override;
  SearchResult search(MatrixView queries, const SearchParams& params) const override;
  void reset() override;
  IndexStats stats() const override;

 private:
  void add_rows(MatrixView vectors, const std::vector<idx_t>& ids);
  std::vector<std::size_t> nearest_lists(const float* v, std::size_t count) const;

  IndexConfig config_;
  IvfConfig ivf_;
  std::vector<float> centroids_;
  HostVectorStore store_;
  std::vector<std::vector<std::size_t>> lists_;  // row indices into store_
};

/// Creates an IVF-Flat index on config.device (CPU reference or CUDA).
/// Throws NotSupported for CUDA in a CPU-only build.
std::unique_ptr<IvfIndex> make_ivf_flat_index(const IndexConfig& config, const IvfConfig& ivf);

}  // namespace warpindex
