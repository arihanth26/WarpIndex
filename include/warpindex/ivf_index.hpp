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
#include <string>
#include <vector>

#include "warpindex/config.hpp"
#include "warpindex/index.hpp"
#include "warpindex/vector_store.hpp"

namespace warpindex::detail {
class LabelTable;
}

namespace warpindex {

struct IvfConfig {
  std::size_t nlist = 1024;   ///< Number of k-means centroids / inverted lists.
  std::size_t nprobe = 16;    ///< Default lists probed per query.
  int kmeans_iters = 20;      ///< Lloyd iterations.
  std::uint64_t seed = 1234;  ///< Training sample and initialisation seed.
  /// Training uses at most this many vectors (a seeded random sample).
  std::size_t max_train_points = std::size_t{256} * 1024;
  /// Phase 1 mixed precision (GPU IVF-Flat only): store list vectors on the
  /// device as FP16 (half the memory and bandwidth), accumulate in FP32.
  /// Scores then carry FP16 rounding error (~1e-3 relative); the CPU
  /// reference ignores this flag.
  bool fp16_storage = false;
  /// Phase 4 GPU list cache (GPU IVF-Flat only). 0 = every list resident on
  /// the GPU. > 0: all lists live in pinned host memory and at most this many
  /// bytes of lists are cached on the GPU; each search copies missing lists
  /// in (one fixed-size slot of max-list-length rows per list).
  std::size_t gpu_cache_bytes = 0;
  /// Eviction policy for the GPU list cache: "lru", "gdsf" (cost-aware
  /// GreedyDual-Size-Frequency) or "static" (lists pinned by warm_cache(),
  /// the remaining slots LRU).
  std::string cache_policy = "lru";

  void validate() const;  ///< Throws InvalidArgument.
};

/// Counters of the GPU list cache (IvfConfig::gpu_cache_bytes > 0).
struct IvfCacheStats {
  std::size_t slots = 0;      ///< GPU cache capacity in pages of 64 list rows
  std::size_t resident = 0;   ///< lists currently cached
  std::size_t pinned = 0;     ///< lists pinned by warm_cache() ("static")
  std::size_t hits = 0;       ///< probed lists found on the GPU
  std::size_t misses = 0;     ///< probed lists copied in
  std::size_t bytes_h2d = 0;  ///< list bytes copied host -> GPU
  std::size_t chunks = 0;     ///< query chunks (each chunk's lists fit the cache)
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
  /// Vectors per inverted list (nlist entries; deleted vectors included).
  virtual std::vector<std::size_t> list_sizes() const = 0;

  /// Installs pre-trained centroids (nlist x dimension) instead of running
  /// k-means, e.g. when loading a saved index. Only while the index is empty.
  virtual void set_centroids(const std::vector<float>& centroids) = 0;

  /// The `nprobe` best lists per query (nq x nprobe, best first; ties ->
  /// smaller list index). Used for probe-trace studies (Phase 4 caching).
  virtual std::vector<std::int64_t> probe_lists(MatrixView queries, std::size_t nprobe) const = 0;

  /// GPU list cache only: preloads (lru/gdsf) or pins (static) the lists these
  /// warm-up queries probe most often.
  virtual void warm_cache(MatrixView queries, std::size_t nprobe) {
    (void)queries;
    (void)nprobe;
    throw NotSupported("warm_cache needs a GPU IVF-Flat index with gpu_cache_bytes > 0");
  }
  virtual IvfCacheStats cache_stats() const { return {}; }
  virtual void reset_cache_stats() {}
};

/// CPU reference implementation (the IVF correctness oracle): double-precision
/// scoring through warpindex::reference, simple and deterministic.
class IvfFlatIndex final : public IvfIndex {
 public:
  IvfFlatIndex(const IndexConfig& config, const IvfConfig& ivf);

  std::size_t dimension() const noexcept override { return config_.dimension; }
  Metric metric() const noexcept override { return config_.metric; }
  Device device() const noexcept override { return Device::cpu(); }
  std::size_t size() const noexcept override;
  ~IvfFlatIndex() override;

  void train(MatrixView vectors) override;
  void set_centroids(const std::vector<float>& centroids) override;
  std::vector<std::int64_t> probe_lists(MatrixView queries, std::size_t nprobe) const override;
  void set_labels(IdView ids, const std::int32_t* labels) override;
  std::size_t remove_ids(IdView ids) override;
  void export_rows(std::vector<float>& vectors, std::vector<idx_t>& ids,
                   std::vector<std::int32_t>& labels) const override;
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
  std::vector<std::pair<float, idx_t>> nearest_lists(const float* v, std::size_t count) const;

  IndexConfig config_;
  IvfConfig ivf_;
  std::vector<float> centroids_;
  HostVectorStore store_;
  std::vector<std::vector<std::size_t>> lists_;  // row indices into store_
  std::unique_ptr<detail::LabelTable> labels_;
};

/// Creates an IVF-Flat index on config.device (CPU reference or CUDA).
/// Throws NotSupported for CUDA in a CPU-only build.
std::unique_ptr<IvfIndex> make_ivf_flat_index(const IndexConfig& config, const IvfConfig& ivf);

}  // namespace warpindex
