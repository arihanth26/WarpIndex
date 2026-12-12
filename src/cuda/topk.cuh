// SPDX-License-Identifier: MIT
//
// Initial GPU Top-K selection (internal): a correctness-first reference built
// on CUB's stable segmented radix sort. NOT an optimised selection algorithm;
// it fully sorts every query's n scores (O(n) work per query with large
// constants and ~16 bytes/score of scratch) to obtain k of them.
// See docs/architecture/CUDA_KERNEL_DESIGN.md for the replacement roadmap
// (warp-level selection, block-level merges, fused distance + Top-K).
//
// STATUS: correctness-validated on NVIDIA V100 (sm_70) and H100 (sm_90), PACE ICE,
// 2026-12-12. Performance not yet characterised. See docs/DEVELOPMENT_STATUS.md.
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

#include "warpindex/types.hpp"

namespace warpindex::cuda {

/// Device buffers used by one Top-K call over an (nq x n) score matrix.
/// All sizes are in elements. Owned by the caller (GpuFlatIndex workspace).
struct TopKWorkspace {
  float* keys_out = nullptr;          ///< nq * n sorted scores
  std::int32_t* ranks_in = nullptr;   ///< nq * n, ranks_in[q*n + r] = r
  std::int32_t* ranks_out = nullptr;  ///< nq * n, ranks permuted by the sort
  int* segment_offsets = nullptr;     ///< nq + 1, offsets[q] = q * n
  void* temp = nullptr;               ///< CUB temporary storage
  std::size_t temp_bytes = 0;
};

/// Bytes of CUB temporary storage needed to sort nq segments of n items.
/// Requires nq * n <= INT32_MAX.
std::size_t topk_temp_bytes(Metric metric, std::int64_t nq, std::int64_t n, cudaStream_t stream);

/// Selects the k best entries of each row of `scores` (nq x n, rank order).
///
/// Ordering: best score first (ascending for L2, descending otherwise); equal
/// scores keep rank order because the radix sort is stable, and rank order is
/// ascending-ID order, so ties resolve to the smaller ID — the same contract
/// as the CPU oracle. Slots j >= n are padded with (worst_score, kInvalidId).
///
/// Output: out_scores / out_ids are device arrays of nq x k.
/// `ids_by_rank` (n) maps rank -> vector ID (ascending).
void topk_select(Metric metric, const float* scores, std::int64_t nq, std::int64_t n, std::int64_t k,
                 const idx_t* ids_by_rank, TopKWorkspace& ws, float* out_scores, idx_t* out_ids,
                 int block_size, cudaStream_t stream);

}  // namespace warpindex::cuda
