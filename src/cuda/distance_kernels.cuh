// SPDX-License-Identifier: MIT
//
// Naive FP32 distance / similarity kernels (internal).
//
// STATUS: correctness-validated on NVIDIA V100 (sm_70) and H100 (sm_90), PACE ICE,
// 2026-12-12. Performance not yet characterised. See docs/DEVELOPMENT_STATUS.md and
// docs/architecture/CUDA_KERNEL_DESIGN.md.
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

#include "warpindex/types.hpp"

namespace warpindex::cuda {

/// Launch parameters for the naive kernels.
struct DistanceLaunchConfig {
  int block_size = 256;  ///< Threads per block; positive multiple of 32, <= 1024.
};

/// Arguments of the flat score kernels. All pointers are device pointers.
///
///   base         (n x d) database vectors, row-major, insertion order
///   rank_to_row  (n)     maps rank r (position in ascending-ID order) to a row of `base`
///   base_norms   (n)     L2 norms of `base` rows, insertion order (cosine only, else null)
///   queries      (nq x d) query vectors, row-major
///   query_norms  (nq)    L2 norms of queries (cosine only, else null)
///   out          (nq x n) out[q * n + r] = score(query q, base row rank_to_row[r])
///
/// Writing scores in rank (= ascending ID) order lets the stable Top-K sort
/// reproduce the "equal score -> smaller ID first" tie-break of the CPU oracle.
struct FlatScoreArgs {
  const float* base = nullptr;
  const std::int32_t* rank_to_row = nullptr;
  const float* base_norms = nullptr;
  const float* queries = nullptr;
  const float* query_norms = nullptr;
  float* out = nullptr;
  std::int64_t n = 0;
  std::int64_t nq = 0;
  std::int64_t d = 0;
};

/// Computes out[i] = ||x_i||_2 for each of `rows` rows of `x` (rows x d).
/// One thread per row.
/// Phase 6: scores[q * n + r] = worst score for every rank r whose label is
/// deleted (< 0) or not in `mask`. rank_labels has n entries (rank order).
void launch_mask_scores(Metric metric, float* scores, const std::int32_t* rank_labels, std::uint64_t mask,
                        std::int64_t nq, std::int64_t n, cudaStream_t stream);

void launch_row_norms(const float* x, std::int64_t rows, std::int64_t d, float* out,
                      const DistanceLaunchConfig& cfg, cudaStream_t stream);

/// Tiled, coalesced scoring kernel (Phase 1). Same arguments and output as
/// launch_flat_scores; fixed 256-thread blocks; any nq <= 65535*32, any d >= 1.
/// Produces bit-identical scores to the naive kernels (same FMA sequence).
void launch_flat_scores_tiled(Metric metric, const FlatScoreArgs& args, cudaStream_t stream);

/// GEMM epilogue (Phase 11): dot holds q.x in insertion (row) order, nq x n.
/// Writes rank-order scores to `out`: L2 = max(|q|^2 + |x|^2 - 2 q.x, 0),
/// inner product = q.x, cosine = q.x / (|q| |x|) (0 for a zero norm).
/// rank_to_row == nullptr means rank == row; then `out` may equal `dot`.
/// qnorms / xnorms are Euclidean norms (needed for L2 and cosine).
void launch_gemm_epilogue(Metric metric, const float* dot, float* out, const std::int32_t* rank_to_row,
                          const float* qnorms, const float* xnorms, std::int64_t nq, std::int64_t n,
                          cudaStream_t stream);

/// Dispatches to the squared-L2 / inner-product / cosine kernel.
/// Requires nq <= 65535 (grid.y limit); callers tile larger batches.
void launch_flat_scores(Metric metric, const FlatScoreArgs& args, const DistanceLaunchConfig& cfg,
                        cudaStream_t stream);

}  // namespace warpindex::cuda
