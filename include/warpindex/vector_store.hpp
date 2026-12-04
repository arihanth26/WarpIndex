// SPDX-License-Identifier: MIT
//
// Host-side vector storage and ID bookkeeping shared by the flat indexes.
#pragma once

#include <cstddef>
#include <unordered_set>
#include <vector>

#include "warpindex/matrix.hpp"
#include "warpindex/types.hpp"

namespace warpindex {

/// Tracks the IDs stored in an index and enforces uniqueness.
///
/// IDs are kept in insertion order (row i of the store has ids()[i]).
/// Adding is two-phase so a failed validation never mutates state:
///   1. `prepare_*` validates and returns the IDs to append;
///   2. `commit` appends them once the backend has stored the vectors.
class IdRegistry {
 public:
  /// Validates caller IDs: each >= 0, unique within `ids`, not already stored.
  /// Throws InvalidArgument.
  std::vector<idx_t> prepare_explicit(IdView ids) const;

  /// Returns `count` consecutive IDs starting at next_auto_id().
  /// Throws InvalidArgument on int64 overflow.
  std::vector<idx_t> prepare_auto(std::size_t count) const;

  /// Appends previously prepared IDs. Never throws except std::bad_alloc.
  void commit(const std::vector<idx_t>& ids);

  void clear() noexcept;

  const std::vector<idx_t>& ids() const noexcept { return ids_; }
  std::size_t size() const noexcept { return ids_.size(); }
  bool contains(idx_t id) const { return set_.count(id) != 0; }

  /// max(stored ID) + 1, or 0 when empty.
  idx_t next_auto_id() const noexcept { return next_auto_id_; }

  std::size_t memory_bytes() const noexcept;

 private:
  std::vector<idx_t> ids_;
  std::unordered_set<idx_t> set_;
  idx_t next_auto_id_ = 0;
};

/// Contiguous, row-major float32 storage of n x dimension vectors with IDs.
/// Owns its memory (RAII through std::vector); copyable and movable.
class HostVectorStore {
 public:
  explicit HostVectorStore(std::size_t dimension);

  /// Appends rows with explicit IDs. Strong exception guarantee.
  void append(MatrixView vectors, IdView ids);
  /// Appends rows with automatically assigned IDs. Strong exception guarantee.
  void append_auto(MatrixView vectors);

  void clear() noexcept;

  std::size_t dimension() const noexcept { return dimension_; }
  std::size_t size() const noexcept { return registry_.size(); }
  const float* data() const noexcept { return data_.data(); }
  const float* row(std::size_t i) const noexcept { return data_.data() + i * dimension_; }
  idx_t id(std::size_t i) const noexcept { return registry_.ids()[i]; }
  const IdRegistry& registry() const noexcept { return registry_; }
  MatrixView view() const noexcept { return MatrixView{data_.data(), size(), dimension_}; }
  std::size_t memory_bytes() const noexcept;

 private:
  void append_rows(MatrixView vectors, const std::vector<idx_t>& ids);

  std::size_t dimension_;
  std::vector<float> data_;
  IdRegistry registry_;
};

}  // namespace warpindex
