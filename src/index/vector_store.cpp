// SPDX-License-Identifier: MIT
#include "warpindex/vector_store.hpp"

#include <limits>
#include <string>

#include "index/validation.hpp"
#include "warpindex/error.hpp"

namespace warpindex {

// ----------------------------------------------------------------------------
// IdRegistry
// ----------------------------------------------------------------------------

std::vector<idx_t> IdRegistry::prepare_explicit(IdView ids) const {
  std::vector<idx_t> out(ids.data, ids.data + ids.size);
  std::unordered_set<idx_t> batch;
  batch.reserve(out.size());
  for (std::size_t i = 0; i < out.size(); ++i) {
    const idx_t id = out[i];
    if (id < 0) {
      throw InvalidArgument("ids: negative ID " + std::to_string(id) + " at position " + std::to_string(i) +
                            " (IDs must be >= 0; -1 is reserved)");
    }
    if (set_.count(id) != 0) {
      throw InvalidArgument("ids: duplicate ID " + std::to_string(id) + " (already present in the index)");
    }
    if (!batch.insert(id).second) {
      throw InvalidArgument("ids: duplicate ID " + std::to_string(id) + " within the batch");
    }
  }
  return out;
}

std::vector<idx_t> IdRegistry::prepare_auto(std::size_t count) const {
  constexpr idx_t kMax = std::numeric_limits<idx_t>::max();
  if (count > 0 && static_cast<std::uint64_t>(count - 1) > static_cast<std::uint64_t>(kMax - next_auto_id_)) {
    throw InvalidArgument("automatic ID assignment would overflow int64");
  }
  std::vector<idx_t> out(count);
  for (std::size_t i = 0; i < count; ++i) out[i] = next_auto_id_ + static_cast<idx_t>(i);
  return out;
}

void IdRegistry::commit(const std::vector<idx_t>& ids) {
  ids_.reserve(ids_.size() + ids.size());
  set_.reserve(set_.size() + ids.size());
  for (idx_t id : ids) {
    ids_.push_back(id);
    set_.insert(id);
    // next_auto_id_ = max(id) + 1, saturating at INT64_MAX.
    if (id >= next_auto_id_) {
      next_auto_id_ = (id == std::numeric_limits<idx_t>::max()) ? id : id + 1;
    }
  }
}

void IdRegistry::clear() noexcept {
  ids_.clear();
  set_.clear();
  next_auto_id_ = 0;
}

std::size_t IdRegistry::memory_bytes() const noexcept {
  // ids_ storage plus a rough per-node estimate for the hash set.
  return ids_.capacity() * sizeof(idx_t) + set_.size() * (sizeof(idx_t) + 2 * sizeof(void*));
}

// ----------------------------------------------------------------------------
// HostVectorStore
// ----------------------------------------------------------------------------

HostVectorStore::HostVectorStore(std::size_t dimension) : dimension_(dimension) {
  if (dimension == 0) throw InvalidArgument("dimension must be >= 1");
}

void HostVectorStore::append(MatrixView vectors, IdView ids) {
  detail::validate_matrix(vectors, dimension_, "vectors");
  detail::validate_id_view(ids, vectors.rows);
  append_rows(vectors, registry_.prepare_explicit(ids));
}

void HostVectorStore::append_auto(MatrixView vectors) {
  detail::validate_matrix(vectors, dimension_, "vectors");
  append_rows(vectors, registry_.prepare_auto(vectors.rows));
}

void HostVectorStore::append_rows(MatrixView vectors, const std::vector<idx_t>& ids) {
  if (vectors.rows == 0) return;
  const std::size_t old_size = data_.size();
  data_.insert(data_.end(), vectors.data, vectors.data + vectors.size());
  try {
    registry_.commit(ids);
  } catch (...) {
    data_.resize(old_size);  // keep the strong guarantee on bad_alloc
    throw;
  }
}

void HostVectorStore::clear() noexcept {
  data_.clear();
  registry_.clear();
}

std::size_t HostVectorStore::memory_bytes() const noexcept {
  return data_.capacity() * sizeof(float) + registry_.memory_bytes();
}

}  // namespace warpindex
