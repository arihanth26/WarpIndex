// SPDX-License-Identifier: MIT
//
// Deterministic Lloyd k-means shared by the CPU and GPU IVF indexes
// (internal). The assignment step is pluggable so the GPU index can run it on
// the device while the update step (means) stays on the host.
#pragma once

#include <cstdint>
#include <functional>
#include <vector>

#include "warpindex/matrix.hpp"
#include "warpindex/types.hpp"

namespace warpindex::detail {

/// labels[i] = index of the best centroid for points.row(i) under the metric
/// (ties -> smaller centroid index).
using AssignFn =
    std::function<void(MatrixView points, MatrixView centroids, std::vector<std::int64_t>& labels)>;

/// CPU assignment through warpindex::reference (the oracle).
void assign_cpu(Metric metric, MatrixView points, MatrixView centroids, std::vector<std::int64_t>& labels);

/// Trains k centroids (k x d, row-major).
///  * sample: min(n, max_points) rows chosen by a seeded shuffle;
///  * init: the first k sampled rows;
///  * update: mean of assigned points in double; cosine re-normalises; an
///    empty cluster keeps its previous centroid.
/// Throws InvalidArgument if fewer than k points are available.
std::vector<float> kmeans_train(MatrixView x, std::size_t k, Metric metric, int iters, std::uint64_t seed,
                                std::size_t max_points, const AssignFn& assign);

}  // namespace warpindex::detail
