// SPDX-License-Identifier: MIT
//
// Per-row labels and tombstones shared by every index (Phase 6), internal.
// Rows are in insertion order; an ID -> row map is kept for updates.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "warpindex/error.hpp"
#include "warpindex/matrix.hpp"
#include "warpindex/types.hpp"

namespace warpindex::detail {

class LabelTable {
 public:
  void append(const std::vector<idx_t>& ids) {
    for (idx_t id : ids) {
      row_of_[id] = labels_.size();
      labels_.push_back(0);
    }
  }
  void clear() {
    labels_.clear();
    row_of_.clear();
    deleted_ = 0;
  }
  std::size_t rows() const noexcept { return labels_.size(); }
  std::size_t deleted() const noexcept { return deleted_; }
  std::size_t live() const noexcept { return labels_.size() - deleted_; }
  const std::vector<std::int32_t>& by_row() const noexcept { return labels_; }
  std::int32_t label(std::size_t row) const noexcept { return labels_[row]; }

  /// True if `row` may be returned by a search with this mask.
  bool allowed(std::size_t row, std::uint64_t mask) const noexcept {
    const std::int32_t l = labels_[row];
    return l >= 0 && ((mask >> l) & 1u) != 0;
  }
  /// True when no row can be filtered out (fast paths may skip masking).
  bool unfiltered(std::uint64_t mask) const noexcept { return deleted_ == 0 && mask == kAllLabels; }

  /// Validates everything, then assigns. Returns the affected rows.
  std::vector<std::size_t> set(IdView ids, const std::int32_t* labels) {
    if (ids.size > 0 && labels == nullptr) throw InvalidArgument("labels: null pointer");
    std::vector<std::size_t> rows(ids.size);
    for (std::size_t i = 0; i < ids.size; ++i) {
      if (labels[i] < 0 || labels[i] > kMaxLabel) {
        throw InvalidArgument("labels: value " + std::to_string(labels[i]) + " outside [0, " +
                              std::to_string(kMaxLabel) + "]");
      }
      const auto it = row_of_.find(ids.data[i]);
      if (it == row_of_.end() || labels_[it->second] == kDeletedLabel) {
        throw InvalidArgument("labels: ID " + std::to_string(ids.data[i]) + " is not in the index");
      }
      rows[i] = it->second;
    }
    for (std::size_t i = 0; i < ids.size; ++i) labels_[rows[i]] = labels[i];
    return rows;
  }

  /// Tombstones known, live IDs. Returns the rows deleted.
  std::vector<std::size_t> remove(IdView ids) {
    std::vector<std::size_t> rows;
    for (std::size_t i = 0; i < ids.size; ++i) {
      const auto it = row_of_.find(ids.data[i]);
      if (it == row_of_.end() || labels_[it->second] == kDeletedLabel) continue;
      labels_[it->second] = kDeletedLabel;
      ++deleted_;
      rows.push_back(it->second);
    }
    return rows;
  }

  /// Row of a live ID, or -1 if unknown or deleted.
  std::int64_t row_of(idx_t id) const {
    const auto it = row_of_.find(id);
    if (it == row_of_.end() || labels_[it->second] == kDeletedLabel) return -1;
    return static_cast<std::int64_t>(it->second);
  }

  std::size_t memory_bytes() const noexcept {
    return labels_.capacity() * sizeof(std::int32_t) +
           row_of_.size() * (sizeof(idx_t) + 2 * sizeof(void*) + 8);
  }

 private:
  std::vector<std::int32_t> labels_;
  std::unordered_map<idx_t, std::size_t> row_of_;
  std::size_t deleted_ = 0;
};

}  // namespace warpindex::detail
