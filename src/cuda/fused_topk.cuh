// SPDX-License-Identifier: MIT
//
// Phase 1 step 3: tiled scoring fused with per-block Top-K selection
// (internal).
//
// STATUS: Phase 1 work in progress. GPU correctness pending; see
// docs/DEVELOPMENT_STATUS.md.
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

#include "cuda/distance_kernels.cuh"
#include "warpindex/types.hpp"

namespace warpindex::cuda {

/// Largest k the fused kernel supports (kp = next_pow2(k) <= 64).
inline constexpr std::int64_t kFusedMaxK = 64;

inline bool fused_topk_supported(std::int64_t k) noexcept {
  return k >= 1 && k <= kFusedMaxK;
}

/// Scores every (query, vector) pair exactly like the tiled kernel (same FMA
/// sequence, bit-identical scores) but never writes the score matrix. Block
/// (x, y) covers vectors [x * 2048, x * 2048 + 2048) for 32 queries, keeps each
/// query's best kp = next_pow2(k) (score, rank) pairs in shared memory, and
/// writes them to cand_keys / cand_ranks at row q, slot x * kp. The output has
/// the same layout as the first bitonic pass (bitonic_candidates(n, k) slots
/// per row, stride cand_stride), so bitonic_reduce_and_gather finishes the job.
void launch_fused_scores_topk(Metric metric, const FlatScoreArgs& args, std::int64_t k, float* cand_keys,
                              std::int32_t* cand_ranks, std::int64_t cand_stride, cudaStream_t stream);

}  // namespace warpindex::cuda
