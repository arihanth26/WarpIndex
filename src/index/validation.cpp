// SPDX-License-Identifier: MIT
#include "index/validation.hpp"

#include <cmath>
#include <limits>
#include <string>

#include "warpindex/error.hpp"

namespace warpindex::detail {

void validate_shape_overflow(std::size_t rows, std::size_t cols, const char* what) {
  if (cols != 0 && rows > std::numeric_limits<std::size_t>::max() / cols) {
    throw InvalidArgument(std::string(what) + ": shape overflows size_t");
  }
}

void validate_matrix(MatrixView m, std::size_t dimension, const char* what) {
  if (m.cols != dimension) {
    throw InvalidArgument(std::string(what) + ": dimension mismatch (got " + std::to_string(m.cols) +
                          ", index dimension is " + std::to_string(dimension) + ")");
  }
  validate_shape_overflow(m.rows, m.cols, what);
  if (m.rows > 0 && m.data == nullptr) {
    throw InvalidArgument(std::string(what) + ": null data pointer for non-empty matrix");
  }
  const std::size_t n = m.rows * m.cols;
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(m.data[i])) {
      const std::size_t r = i / m.cols;
      const std::size_t c = i % m.cols;
      throw InvalidArgument(std::string(what) + ": non-finite value at row " + std::to_string(r) +
                            ", column " + std::to_string(c));
    }
  }
}

void validate_k(std::int64_t k) {
  if (k < 1) {
    throw InvalidArgument("k must be >= 1 (got " + std::to_string(k) + ")");
  }
}

void validate_id_view(IdView ids, std::size_t expected) {
  if (ids.size != expected) {
    throw InvalidArgument("ids: expected " + std::to_string(expected) + " IDs, got " +
                          std::to_string(ids.size));
  }
  if (ids.size > 0 && ids.data == nullptr) {
    throw InvalidArgument("ids: null data pointer for non-empty ID array");
  }
}

}  // namespace warpindex::detail
