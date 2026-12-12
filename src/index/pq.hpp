// SPDX-License-Identifier: MIT
//
// Product quantization helpers shared by the CPU and GPU IVF-PQ indexes
// (internal). Codebooks are m x 256 x dsub floats; codes are m bytes per row.
// Assignment (nearest sub-centroid, L2) is pluggable so the GPU index can run
// it on the device.
#pragma once

#include <cstdint>
#include <istream>
#include <ostream>
#include <vector>

#include "index/kmeans.hpp"
#include "warpindex/ivf_pq_index.hpp"
#include "warpindex/matrix.hpp"

namespace warpindex::detail {

inline constexpr std::size_t kPqKsub = 256;

/// Trains one 256-entry codebook per sub-space on (a sample of) residuals.
std::vector<float> pq_train(MatrixView residuals, std::size_t m, int iters, std::uint64_t seed,
                            std::size_t max_points, const AssignFn& l2_assign);

/// codes (rows x m) for the given residuals.
std::vector<std::uint8_t> pq_encode(MatrixView residuals, std::size_t m, const std::vector<float>& codebooks,
                                    const AssignFn& l2_assign);

/// Residuals x - c_list(x) (rows x d).
std::vector<float> residuals(MatrixView x, const std::vector<float>& centroids,
                             const std::vector<std::int64_t>& lists);

/// In-place L2 normalisation of rows (zero rows stay zero).
void normalize_rows(std::vector<float>& x, std::size_t d);

void write_ivf_pq_config(std::ostream& out, const IvfPqConfig& c);
IvfPqConfig read_ivf_pq_config(std::istream& in);

}  // namespace warpindex::detail
