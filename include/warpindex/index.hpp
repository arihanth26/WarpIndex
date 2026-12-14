// SPDX-License-Identifier: MIT
//
// The backend-independent index interface.
//
// Thread-safety: an Index is NOT internally synchronised.
//   * Concurrent const calls (search, size, stats, ...) are safe on the CPU
//     backend. On the CUDA backend, search uses the index's single CUDA stream
//     and scratch state, so concurrent searches on one GPU index are NOT safe.
//   * Mutating calls (add, add_with_ids, reset) require exclusive access.
// Callers that need concurrency must provide external synchronisation
// (a production request scheduler is planned for Phase 8).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "warpindex/config.hpp"
#include "warpindex/error.hpp"
#include "warpindex/matrix.hpp"
#include "warpindex/search.hpp"
#include "warpindex/types.hpp"

namespace warpindex {

/// Point-in-time statistics about an index.
struct IndexStats {
  std::size_t ntotal = 0;  ///< Number of stored vectors.
  std::size_t dimension = 0;
  Metric metric = Metric::kL2;
  Device device = Device::cpu();
  std::size_t host_bytes = 0;    ///< Bytes of host memory owned (approximate).
  std::size_t device_bytes = 0;  ///< Bytes of device memory owned (persistent).
};

/// Abstract exact/approximate vector index.
///
/// Input validation (common to every backend; violations throw
/// InvalidArgument and leave the index unchanged):
///   * vectors.cols / queries.cols must equal dimension();
///   * all values must be finite (no NaN / +-Inf);
///   * IDs must be >= 0, unique within the call and not already present;
///   * k must be >= 1.
class Index {
 public:
  virtual ~Index() = default;

  Index(const Index&) = delete;
  Index& operator=(const Index&) = delete;

  virtual std::size_t dimension() const noexcept = 0;
  virtual Metric metric() const noexcept = 0;
  virtual Device device() const noexcept = 0;
  virtual std::size_t size() const noexcept = 0;

  /// Adds vectors with automatically assigned IDs. The IDs are consecutive and
  /// start at (largest ID currently stored + 1), or 0 for an empty index.
  virtual void add(MatrixView vectors) = 0;

  /// Adds vectors with caller-supplied IDs (ids.size must equal vectors.rows).
  virtual void add_with_ids(MatrixView vectors, IdView ids) = 0;

  /// Exact (for flat indexes) k-nearest-neighbour search for every query row.
  /// Searching an empty index is not an error: every slot is padded.
  virtual SearchResult search(MatrixView queries, const SearchParams& params) const = 0;

  /// Removes all vectors. Keeps dimension, metric and device.
  virtual void reset() = 0;

  virtual IndexStats stats() const = 0;

  // ---- Optional capabilities (default: NotSupported) -----------------------

  /// Phase 6: sets the label (0..kMaxLabel) of existing, non-deleted IDs.
  /// All inputs are validated before anything changes.
  virtual void set_labels(IdView ids, const std::int32_t* labels) {
    (void)ids;
    (void)labels;
    throw NotSupported("this index type does not support labels");
  }

  /// Phase 12: replaces the tags of existing IDs. Tags of ids[i] are
  /// tags[indptr[i] .. indptr[i+1]) (CSR, int32 tag ids >= 0, any order,
  /// duplicates ignored). IDs never given tags carry none.
  virtual void set_tags(IdView ids, const std::int64_t* indptr, const std::int32_t* tags) {
    (void)ids;
    (void)indptr;
    (void)tags;
    throw NotSupported("this index type does not support tags");
  }

  /// Phase 6: deletes IDs (tombstones; storage is reclaimed by save/load or
  /// reset). Unknown or already-deleted IDs are ignored. Returns the number of
  /// vectors deleted. Deleted IDs stay reserved (cannot be re-added).
  virtual std::size_t remove_ids(IdView ids) {
    (void)ids;
    throw NotSupported("this index type does not support deletion");
  }

  /// Persistence (Phase 8): copies the live (non-deleted) rows in insertion
  /// order: vectors (rows x dimension), IDs and labels.
  virtual void export_rows(std::vector<float>& vectors, std::vector<idx_t>& ids,
                           std::vector<std::int32_t>& labels) const {
    (void)vectors;
    (void)ids;
    (void)labels;
    throw NotSupported("this index type cannot export its vectors");
  }

 protected:
  Index() = default;
};

/// Creates an exact flat index on the configured device.
/// Throws NotSupported if config.device is CUDA and the library was built
/// without CUDA, and InvalidArgument for invalid configuration.
std::unique_ptr<Index> make_flat_index(const IndexConfig& config);

}  // namespace warpindex
