// SPDX-License-Identifier: MIT
//
// Non-owning views over row-major host matrices. Views never allocate and
// never copy; the caller owns the memory and must keep it alive for the
// duration of the call that receives the view.
#pragma once

#include <cstddef>
#include <cstdint>

#include "warpindex/types.hpp"

namespace warpindex {

/// Read-only view of a dense, row-major, C-contiguous float32 matrix of shape
/// (rows, cols). `data` may be null only when rows == 0.
struct MatrixView {
  const float* data = nullptr;
  std::size_t rows = 0;
  std::size_t cols = 0;

  const float* row(std::size_t i) const noexcept { return data + i * cols; }
  std::size_t size() const noexcept { return rows * cols; }
  bool empty() const noexcept { return rows == 0; }
};

/// Read-only view of a contiguous array of IDs.
struct IdView {
  const idx_t* data = nullptr;
  std::size_t size = 0;
};

}  // namespace warpindex
