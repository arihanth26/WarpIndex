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

// ----------------------------------------------------------------------------
// Phase 1 step 2: multi-pass bitonic chunk select.
//
// Pass: each block loads a chunk of kBitonicChunk (score, rank) pairs of one
// query into shared memory, bitonic-sorts it by (better score, then smaller
// rank), and writes its best kp = next_pow2(k) pairs. Each pass shrinks a row
// by kBitonicChunk / kp >= 4x; passes repeat until one chunk remains, whose
// first k entries are the answer. Ranks are ascending-ID order, so the result
// is identical to the stable CUB sort (a strict total order has one answer).
// ----------------------------------------------------------------------------
inline constexpr std::int64_t kBitonicChunk = 2048;
inline constexpr std::int64_t kBitonicMaxK = 512;

/// True if the bitonic path handles this k (1 <= k <= 512).
inline bool bitonic_topk_supported(std::int64_t k) noexcept {
  return k >= 1 && k <= kBitonicMaxK;
}

/// Smallest power of two >= k (k >= 1).
inline std::int64_t bitonic_kp(std::int64_t k) noexcept {
  std::int64_t p = 1;
  while (p < k) p <<= 1;
  return p;
}

/// Candidate slots per query after the first pass (the largest intermediate).
inline std::int64_t bitonic_candidates(std::int64_t n, std::int64_t k) noexcept {
  return ((n + kBitonicChunk - 1) / kBitonicChunk) * bitonic_kp(k);
}

/// Reduces per-query candidate rows to the final top-k and writes them as
/// (score, ID) with padding. Input row q: `seg` (key, rank) pairs starting at
/// in_keys + q * in_stride; `in_ranks` may be null, meaning rank = position.
/// Runs bitonic chunk passes (at least one) through the two scratch buffers,
/// never writing into the buffer it reads. Scratch buffers must hold
/// nq * bitonic_candidates(seg, k) pairs. Requires 1 <= k <= 512.
void bitonic_reduce_and_gather(Metric metric, const float* in_keys, const std::int32_t* in_ranks,
                               std::int64_t in_stride, std::int64_t seg, std::int64_t nq, std::int64_t k,
                               const idx_t* ids_by_rank, float* keys_a, std::int32_t* ranks_a, float* keys_b,
                               std::int32_t* ranks_b, float* out_scores, idx_t* out_ids, cudaStream_t stream);

/// Selects the best k of each row of `scores` (nq x n, rank order) into
/// out_scores / out_ids (nq x k, device). Scratch: two ping-pong candidate
/// buffers of nq * bitonic_candidates(n, k) keys and ranks each.
/// Requires bitonic_topk_supported(k) and nq <= 65535.
///
/// Phase 11: if `thresholds` (nq words of scratch) is given, the first pass
/// prunes with a per-query running bound: every chunk publishes the k-th best
/// score it holds, and later chunks drop scores strictly worse than the best
/// bound so far and sort only the survivors (ties are kept, so the result is
/// identical). Chunks are interleaved across queries so bounds tighten early.
void topk_select_bitonic(Metric metric, const float* scores, std::int64_t nq, std::int64_t n, std::int64_t k,
                         const idx_t* ids_by_rank, float* keys_a, std::int32_t* ranks_a, float* keys_b,
                         std::int32_t* ranks_b, float* out_scores, idx_t* out_ids, cudaStream_t stream,
                         std::uint32_t* thresholds = nullptr);

}  // namespace warpindex::cuda
