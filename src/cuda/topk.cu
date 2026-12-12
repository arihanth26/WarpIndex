// SPDX-License-Identifier: MIT
//
// Initial GPU Top-K: CUB DeviceSegmentedRadixSort + gather.
//
// STATUS: correctness-validated on NVIDIA V100 (sm_70) and H100 (sm_90), PACE ICE,
// 2026-12-12. Performance not yet characterised. See docs/DEVELOPMENT_STATUS.md.
//
// Steps for an (nq x n) tile:
//   1. init_segments_kernel: ranks_in[q*n + r] = r ; offsets[q] = q*n.
//   2. cub::DeviceSegmentedRadixSort::SortPairs[Descending] on (score, rank)
//      with one segment per query. CUB radix sorts are stable.
//   3. gather_topk_kernel: copy the first k (score, rank) of each segment,
//      translate rank -> ID, pad slots >= n.
#include <cuda_runtime.h>

#include <cub/device/device_segmented_radix_sort.cuh>
#include <limits>
#include <string>

#include "cuda/cuda_check.hpp"
#include "cuda/topk.cuh"

namespace warpindex::cuda {

namespace {

__global__ void init_segments_kernel(std::int32_t* __restrict__ ranks, int* __restrict__ offsets,
                                     std::int64_t nq, std::int64_t n) {
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t total = nq * n;
  if (i < total) ranks[i] = static_cast<std::int32_t>(i % n);
  if (i <= nq) offsets[i] = static_cast<int>(i * n);
}

// One thread per output slot (q, j).
__global__ void gather_topk_kernel(const float* __restrict__ sorted_scores,
                                   const std::int32_t* __restrict__ sorted_ranks,
                                   const idx_t* __restrict__ ids_by_rank, std::int64_t nq, std::int64_t n,
                                   std::int64_t k, float pad_score, float* __restrict__ out_scores,
                                   idx_t* __restrict__ out_ids) {
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nq * k) return;  // bounds check
  const std::int64_t q = i / k;
  const std::int64_t j = i % k;
  if (j < n) {
    const std::int64_t src = q * n + j;
    out_scores[i] = sorted_scores[src];
    out_ids[i] = ids_by_rank[sorted_ranks[src]];
  } else {
    out_scores[i] = pad_score;
    out_ids[i] = kInvalidId;
  }
}

void check_int_range(std::int64_t nq, std::int64_t n) {
  if (nq <= 0 || n <= 0 || nq > std::numeric_limits<int>::max() / n) {
    throw ResourceLimitExceeded("Top-K tile of " + std::to_string(nq) + " x " + std::to_string(n) +
                                " items exceeds the INT32 item limit of the CUB segmented sort");
  }
}

// Runs the (descending) segmented sort, or only queries temp storage if
// ws.temp == nullptr. Returns required temp bytes.
std::size_t run_sort(Metric metric, const float* keys_in, std::int64_t nq, std::int64_t n, TopKWorkspace& ws,
                     cudaStream_t stream) {
  std::size_t temp_bytes = ws.temp_bytes;
  const int items = static_cast<int>(nq * n);
  const int segments = static_cast<int>(nq);
  if (higher_is_better(metric)) {
    WARPINDEX_CUDA_CHECK(cub::DeviceSegmentedRadixSort::SortPairsDescending(
        ws.temp, temp_bytes, keys_in, ws.keys_out, ws.ranks_in, ws.ranks_out, items, segments,
        ws.segment_offsets, ws.segment_offsets + 1, 0, static_cast<int>(sizeof(float) * 8), stream));
  } else {
    WARPINDEX_CUDA_CHECK(cub::DeviceSegmentedRadixSort::SortPairs(
        ws.temp, temp_bytes, keys_in, ws.keys_out, ws.ranks_in, ws.ranks_out, items, segments,
        ws.segment_offsets, ws.segment_offsets + 1, 0, static_cast<int>(sizeof(float) * 8), stream));
  }
  return temp_bytes;
}

}  // namespace

std::size_t topk_temp_bytes(Metric metric, std::int64_t nq, std::int64_t n, cudaStream_t stream) {
  check_int_range(nq, n);
  TopKWorkspace probe;  // all pointers null -> CUB size query only
  probe.temp = nullptr;
  probe.temp_bytes = 0;
  return run_sort(metric, nullptr, nq, n, probe, stream);
}

void topk_select(Metric metric, const float* scores, std::int64_t nq, std::int64_t n, std::int64_t k,
                 const idx_t* ids_by_rank, TopKWorkspace& ws, float* out_scores, idx_t* out_ids,
                 int block_size, cudaStream_t stream) {
  if (nq == 0 || k == 0) return;
  check_int_range(nq, n);
  if (ws.temp == nullptr) throw InvalidArgument("topk_select: workspace temp storage not allocated");

  const std::int64_t init_items = nq * n > nq + 1 ? nq * n : nq + 1;
  const std::int64_t init_blocks = (init_items + block_size - 1) / block_size;
  init_segments_kernel<<<static_cast<unsigned>(init_blocks), block_size, 0, stream>>>(
      ws.ranks_in, ws.segment_offsets, nq, n);
  WARPINDEX_CUDA_CHECK_LAUNCH();

  run_sort(metric, scores, nq, n, ws, stream);

  const std::int64_t out_items = nq * k;
  const std::int64_t gather_blocks = (out_items + block_size - 1) / block_size;
  if (gather_blocks > std::numeric_limits<int>::max()) {
    throw ResourceLimitExceeded("Top-K gather grid exceeds 2^31-1 blocks");
  }
  gather_topk_kernel<<<static_cast<unsigned>(gather_blocks), block_size, 0, stream>>>(
      ws.keys_out, ws.ranks_out, ids_by_rank, nq, n, k, worst_score(metric), out_scores, out_ids);
  WARPINDEX_CUDA_CHECK_LAUNCH();
}

}  // namespace warpindex::cuda
