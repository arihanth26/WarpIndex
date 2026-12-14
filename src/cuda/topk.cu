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

// ============================================================================
// Phase 1 step 2: multi-pass bitonic chunk select (see topk.cuh).
//
// STATUS: Phase 1 work in progress. Compiles in CI; GPU correctness pending.
//
// Why: the Phase 0 profile showed the CUB segmented sort at 18.75% occupancy
// (one segment per query, 16 segments per tile on a 132-SM GPU) and 92% of GPU
// time once scoring was tiled. Here every query row is split into many
// 2048-element chunks, so a 16-query tile at n = 1e6 launches ~7800 blocks in
// the first pass, and only kp (not n) elements per chunk survive.
// ============================================================================
namespace warpindex::cuda {

namespace {

constexpr int kSelectThreads = 512;
constexpr int kChunk = static_cast<int>(kBitonicChunk);
constexpr std::int32_t kNoRank = std::numeric_limits<std::int32_t>::max();

// (a, ra) ranks strictly before (b, rb): better score first, then smaller rank.
template <bool Higher>
__device__ __forceinline__ bool ranks_before(float a, std::int32_t ra, float b, std::int32_t rb) {
  if (a != b) return Higher ? a > b : a < b;
  return ra < rb;
}

// grid = (chunks per row, rows); block = kSelectThreads.
template <bool Higher>
__global__ void __launch_bounds__(kSelectThreads)
    chunk_topk_kernel(const float* __restrict__ keys_in, const std::int32_t* __restrict__ ranks_in,
                      std::int64_t seg_len, std::int64_t in_stride, int kp, float* __restrict__ keys_out,
                      std::int32_t* __restrict__ ranks_out, std::int64_t out_stride) {
  __shared__ float sk[kChunk];
  __shared__ std::int32_t sr[kChunk];
  const std::int64_t q = blockIdx.y;
  const std::int64_t base = static_cast<std::int64_t>(blockIdx.x) * kChunk;
  const float sentinel =
      Higher ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();

  for (int i = threadIdx.x; i < kChunk; i += blockDim.x) {
    const std::int64_t idx = base + i;
    if (idx < seg_len) {  // bounds check: last chunk may be partial
      sk[i] = keys_in[q * in_stride + idx];
      sr[i] = ranks_in != nullptr ? ranks_in[q * in_stride + idx] : static_cast<std::int32_t>(idx);
    } else {
      sk[i] = sentinel;
      sr[i] = kNoRank;
    }
  }

  // Bitonic sort of kChunk elements, best first.
  for (int size = 2; size <= kChunk; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      __syncthreads();
      for (int t = threadIdx.x; t < kChunk / 2; t += blockDim.x) {
        const int lo = 2 * stride * (t / stride) + (t % stride);
        const int hi = lo + stride;
        const float a = sk[lo], b = sk[hi];
        const std::int32_t ra = sr[lo], rb = sr[hi];
        const bool ascending = (lo & size) == 0;
        const bool swap = ascending ? ranks_before<Higher>(b, rb, a, ra) : ranks_before<Higher>(a, ra, b, rb);
        if (swap) {
          sk[lo] = b;
          sk[hi] = a;
          sr[lo] = rb;
          sr[hi] = ra;
        }
      }
    }
  }
  __syncthreads();

  for (int i = threadIdx.x; i < kp; i += blockDim.x) {
    const std::int64_t o = q * out_stride + static_cast<std::int64_t>(blockIdx.x) * kp + i;
    keys_out[o] = sk[i];
    ranks_out[o] = sr[i];
  }
}

// ---- Phase 11: first pass with a per-query running bound -------------------
// Floats map to unsigned ints with the same order, so atomicMin/atomicMax can
// keep the best bound published by any chunk of a query.
__device__ __forceinline__ std::uint32_t ordered_bits(float f) {
  const std::uint32_t b = __float_as_uint(f);
  return (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
}
__device__ __forceinline__ float from_ordered_bits(std::uint32_t u) {
  return __uint_as_float((u & 0x80000000u) != 0u ? (u & 0x7fffffffu) : ~u);
}

template <bool Higher>
__global__ void init_thresholds_kernel(std::uint32_t* thr, std::int64_t nq) {
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < nq)
    thr[i] = ordered_bits(Higher ? -std::numeric_limits<float>::infinity()
                                 : std::numeric_limits<float>::infinity());  // bounds check above
}

// Linear grid: block b handles chunk b / nq of query b % nq, so the first wave
// covers every query and bounds tighten for all of them early.
template <bool Higher>
__global__ void __launch_bounds__(kSelectThreads)
    chunk_topk_pruned_kernel(const float* __restrict__ keys_in, std::int64_t seg_len, std::int64_t in_stride,
                             std::int64_t nq, int k, int kp, std::uint32_t* thr, float* __restrict__ keys_out,
                             std::int32_t* __restrict__ ranks_out, std::int64_t out_stride) {
  __shared__ float sk[kChunk];
  __shared__ std::int32_t sr[kChunk];
  __shared__ int count;
  const std::int64_t b = blockIdx.x;
  const std::int64_t q = b % nq, chunk = b / nq;
  const std::int64_t base = chunk * kChunk;
  const float sentinel =
      Higher ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();
  if (threadIdx.x == 0) count = 0;
  __syncthreads();
  const float bound = from_ordered_bits(thr[q]);
  // Keep scores not strictly worse than the bound (ties may still be needed).
  for (int i = threadIdx.x; i < kChunk; i += blockDim.x) {
    const std::int64_t idx = base + i;
    if (idx < seg_len) {  // bounds check: last chunk may be partial
      const float v = keys_in[q * in_stride + idx];
      if (Higher ? v >= bound : v <= bound) {
        const int pos = atomicAdd(&count, 1);
        sk[pos] = v;
        sr[pos] = static_cast<std::int32_t>(idx);
      }
    }
  }
  __syncthreads();
  const int cnt = count;
  int n = 1;
  while (n < cnt || n < kp) n <<= 1;
  for (int i = cnt + threadIdx.x; i < n; i += blockDim.x) {
    sk[i] = sentinel;
    sr[i] = kNoRank;
  }
  if (cnt > 1) {
    for (int size = 2; size <= n; size <<= 1) {
      for (int stride = size >> 1; stride > 0; stride >>= 1) {
        __syncthreads();
        for (int t = threadIdx.x; t < n / 2; t += blockDim.x) {
          const int lo = 2 * stride * (t / stride) + (t % stride);
          const int hi = lo + stride;
          const float a = sk[lo], c = sk[hi];
          const std::int32_t ra = sr[lo], rc = sr[hi];
          const bool ascending = (lo & size) == 0;
          const bool swap =
              ascending ? ranks_before<Higher>(c, rc, a, ra) : ranks_before<Higher>(a, ra, c, rc);
          if (swap) {
            sk[lo] = c;
            sk[hi] = a;
            sr[lo] = rc;
            sr[hi] = ra;
          }
        }
      }
    }
  }
  __syncthreads();
  // The k-th best score of this chunk bounds the k-th best of the whole row.
  if (threadIdx.x == 0 && cnt >= k) {
    const std::uint32_t u = ordered_bits(sk[k - 1]);
    if (Higher) {
      atomicMax(thr + q, u);
    } else {
      atomicMin(thr + q, u);
    }
  }
  for (int i = threadIdx.x; i < kp; i += blockDim.x) {
    const std::int64_t o = q * out_stride + chunk * kp + i;
    keys_out[o] = sk[i];
    ranks_out[o] = sr[i];
  }
}

// One thread per output slot (q, j): rank -> ID, sentinel -> padding.
__global__ void gather_selected_kernel(const float* __restrict__ keys, const std::int32_t* __restrict__ ranks,
                                       std::int64_t stride, const idx_t* __restrict__ ids_by_rank,
                                       std::int64_t nq, std::int64_t k, float pad_score,
                                       float* __restrict__ out_scores, idx_t* __restrict__ out_ids) {
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nq * k) return;  // bounds check
  const std::int64_t q = i / k, j = i % k;
  const std::int32_t r = ranks[q * stride + j];
  if (r == kNoRank) {
    out_scores[i] = pad_score;
    out_ids[i] = kInvalidId;
  } else {
    out_scores[i] = keys[q * stride + j];
    out_ids[i] = ids_by_rank[r];
  }
}

}  // namespace

void bitonic_reduce_and_gather(Metric metric, const float* in_keys, const std::int32_t* in_ranks,
                               std::int64_t in_stride, std::int64_t seg, std::int64_t nq, std::int64_t k,
                               const idx_t* ids_by_rank, float* keys_a, std::int32_t* ranks_a, float* keys_b,
                               std::int32_t* ranks_b, float* out_scores, idx_t* out_ids,
                               cudaStream_t stream) {
  if (nq == 0 || k == 0) return;
  if (!bitonic_topk_supported(k)) throw InvalidArgument("bitonic select: k must be in [1, 512]");
  if (nq > 65535) throw InvalidArgument("bitonic select: nq tile must be <= 65535");
  const std::int64_t kp = bitonic_kp(k);
  const std::int64_t stride = bitonic_candidates(seg, k);  // fixed stride of both scratch buffers

  const float* in_k = in_keys;
  const std::int32_t* in_r = in_ranks;
  for (;;) {
    const std::int64_t chunks = (seg + kBitonicChunk - 1) / kBitonicChunk;
    if (chunks > std::numeric_limits<int>::max())
      throw ResourceLimitExceeded("bitonic select: grid too large");
    // Never write into the buffer being read.
    float* out_k = (in_k == keys_a) ? keys_b : keys_a;
    std::int32_t* out_r = (in_k == keys_a) ? ranks_b : ranks_a;
    const dim3 grid(static_cast<unsigned>(chunks), static_cast<unsigned>(nq), 1);
    if (higher_is_better(metric)) {
      chunk_topk_kernel<true><<<grid, kSelectThreads, 0, stream>>>(
          in_k, in_r, seg, in_stride, static_cast<int>(kp), out_k, out_r, stride);
    } else {
      chunk_topk_kernel<false><<<grid, kSelectThreads, 0, stream>>>(
          in_k, in_r, seg, in_stride, static_cast<int>(kp), out_k, out_r, stride);
    }
    WARPINDEX_CUDA_CHECK_LAUNCH();
    in_k = out_k;
    in_r = out_r;
    in_stride = stride;
    seg = chunks * kp;
    if (chunks == 1) break;  // one sorted chunk left: its first kp entries are the top kp
  }

  const std::int64_t items = nq * k;
  const std::int64_t blocks = (items + 255) / 256;
  gather_selected_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
      in_k, in_r, in_stride, ids_by_rank, nq, k, worst_score(metric), out_scores, out_ids);
  WARPINDEX_CUDA_CHECK_LAUNCH();
}

void topk_select_bitonic(Metric metric, const float* scores, std::int64_t nq, std::int64_t n, std::int64_t k,
                         const idx_t* ids_by_rank, float* keys_a, std::int32_t* ranks_a, float* keys_b,
                         std::int32_t* ranks_b, float* out_scores, idx_t* out_ids, cudaStream_t stream,
                         std::uint32_t* thresholds) {
  const std::int64_t chunks = (n + kBitonicChunk - 1) / kBitonicChunk;
  if (thresholds == nullptr || nq == 0 || k == 0 || chunks < 2 ||
      chunks * nq > std::numeric_limits<int>::max()) {
    bitonic_reduce_and_gather(metric, scores, nullptr, n, n, nq, k, ids_by_rank, keys_a, ranks_a, keys_b,
                              ranks_b, out_scores, out_ids, stream);
    return;
  }
  if (!bitonic_topk_supported(k)) throw InvalidArgument("bitonic select: k must be in [1, 512]");
  if (nq > 65535) throw InvalidArgument("bitonic select: nq tile must be <= 65535");
  const std::int64_t kp = bitonic_kp(k);
  const std::int64_t stride = bitonic_candidates(n, k);
  const unsigned init_blocks = static_cast<unsigned>((nq + 255) / 256);
  const unsigned blocks = static_cast<unsigned>(chunks * nq);
  if (higher_is_better(metric)) {
    init_thresholds_kernel<true><<<init_blocks, 256, 0, stream>>>(thresholds, nq);
    WARPINDEX_CUDA_CHECK_LAUNCH();
    chunk_topk_pruned_kernel<true><<<blocks, kSelectThreads, 0, stream>>>(
        scores, n, n, nq, static_cast<int>(k), static_cast<int>(kp), thresholds, keys_a, ranks_a, stride);
  } else {
    init_thresholds_kernel<false><<<init_blocks, 256, 0, stream>>>(thresholds, nq);
    WARPINDEX_CUDA_CHECK_LAUNCH();
    chunk_topk_pruned_kernel<false><<<blocks, kSelectThreads, 0, stream>>>(
        scores, n, n, nq, static_cast<int>(k), static_cast<int>(kp), thresholds, keys_a, ranks_a, stride);
  }
  WARPINDEX_CUDA_CHECK_LAUNCH();
  // Remaining passes are the usual chunk merges over chunks * kp candidates.
  bitonic_reduce_and_gather(metric, keys_a, ranks_a, stride, chunks * kp, nq, k, ids_by_rank, keys_a, ranks_a,
                            keys_b, ranks_b, out_scores, out_ids, stream);
}

}  // namespace warpindex::cuda
