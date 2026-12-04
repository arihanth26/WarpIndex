// SPDX-License-Identifier: MIT
//
// Input validation shared by all backends (internal header).
#pragma once

#include <cstddef>
#include <cstdint>

#include "warpindex/matrix.hpp"

namespace warpindex::detail {

/// Checks that `m` has `dimension` columns, a non-null pointer when non-empty,
/// and only finite values. `what` names the argument in error messages
/// ("vectors", "queries"). Throws InvalidArgument.
void validate_matrix(MatrixView m, std::size_t dimension, const char* what);

/// Throws InvalidArgument unless k >= 1.
void validate_k(std::int64_t k);

/// Throws InvalidArgument unless ids.size == expected and ids.data is non-null
/// when non-empty.
void validate_id_view(IdView ids, std::size_t expected);

/// Throws InvalidArgument unless rows * cols fits in size_t.
void validate_shape_overflow(std::size_t rows, std::size_t cols, const char* what);

}  // namespace warpindex::detail
