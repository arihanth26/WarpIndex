// SPDX-License-Identifier: MIT
//
// Phase 1 step 3: fused tiled scoring + per-block Top-K.
//
// STATUS: Phase 1 work in progress. Compiles in CI; GPU correctness pending.
//
// Block layout: blockDim = (32, 8) = 256 threads; block (bx, by) handles queries
// [by * 32, by * 32 + 32) and vectors (ranks) [bx * 2048, bx * 2048 + 2048), in 32
// tiles of 64 vectors.
//
// Per tile:
//   1. Score the 32 x 64 tile with the tiled kernel's exact code (shared-memory
//      tiles, coalesced loads, 4 x 2 register tile per thread). Same FMA
//      sequence -> bit-identical scores to tiled_scores_kernel.
//   2. Each thread compares its 8 scores with its query's current kp-th best
//      (the threshold). Only better candidates go to the query's staging slots;
//      the rest become sentinels. A block-wide flag records whether any query
//      received a candidate.
//   3. If any did: bitonic-sort each query's 128-slot row (best kp + 64 staged +
//      sentinel padding), best first. Most tiles after the first few skip this.
// At the end each query's best kp pairs are written out. Scores never touch
// global memory, which removes the 4n-byte score row per query and the first
// bitonic pass over it.
//
// Correctness of the threshold filter: ranks increase with tile order inside a
// block, and the order is (score, then rank), so a candidate that does not rank
// before the current kp-th best can never enter the final top kp.
//
// Shared memory: query tile 32x33 + vector tile 32x65 floats (12.5 KB), row
// indices 64 x 8 B, candidate rows 32 x 128 x (4 + 4) B = 32 KB. About 45 KB,
// under the 48 KB static limit.
#include <cuda_runtime.h>

#include <limits>
#include <string>

#include "cuda/cuda_check.hpp"
#include "cuda/fused_topk.cuh"
#include "cuda/topk.cuh"

namespace warpindex::cuda {

namespace {

constexpr int kFQ = 32;                 // queries per block
constexpr int kFX = 64;                 // vectors per tile
constexpr int kFD = 32;                 // dimensions per shared-memory step
constexpr int kFWarps = 8;              // blockDim.y
constexpr int kFLanes = 32;             // blockDim.x
constexpr int kFTQ = kFQ / kFWarps;     // 4 queries per thread
constexpr int kFTX = kFX / kFLanes;     // 2 vectors per thread
constexpr int kFChunk = 2048;           // vectors per block (== kBitonicChunk)
constexpr int kFTiles = kFChunk / kFX;  // 32 tiles
constexpr int kFRow = 128;              // candidate row: kp (<= 64) + 64 staged
constexpr std::int32_t kFNoRank = std::numeric_limits<std::int32_t>::max();
static_assert(kFChunk == kBitonicChunk, "fused output must match the bitonic pass layout");

template <bool Higher>
__device__ __forceinline__ bool fused_before(float a, std::int32_t ra, float b, std::int32_t rb) {
  if (a != b) return Higher ? a > b : a < b;
  return ra < rb;
}

template <Metric M>
__global__ void __launch_bounds__(kFLanes* kFWarps)
    fused_scores_topk_kernel(FlatScoreArgs a, int kp, float* __restrict__ cand_keys,
                             std::int32_t* __restrict__ cand_ranks, std::int64_t cand_stride) {
  constexpr bool kHigher = M != Metric::kL2;
  __shared__ float qs[kFD][kFQ + 1];
  __shared__ float xs[kFD][kFX + 1];
  __shared__ std::int64_t rows[kFX];
  __shared__ float ck[kFQ][kFRow];
  __shared__ std::int32_t cr[kFQ][kFRow];
  __shared__ int any_new;

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int tid = ty * kFLanes + tx;
  const std::int64_t chunk0 = static_cast<std::int64_t>(blockIdx.x) * kFChunk;
  const std::int64_t q0 = static_cast<std::int64_t>(blockIdx.y) * kFQ;
  const float sentinel =
      kHigher ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();

  for (int i = tid; i < kFQ * kFRow; i += kFLanes * kFWarps) {
    ck[i / kFRow][i % kFRow] = sentinel;
    cr[i / kFRow][i % kFRow] = kFNoRank;
  }
  if (tid == 0) any_new = 0;

  // Uniform across the block: number of 64-vector tiles that exist in this chunk.
  const std::int64_t remaining = a.n - chunk0;
  const int tiles = static_cast<int>(remaining >= kFChunk ? kFTiles : (remaining + kFX - 1) / kFX);

  for (int t = 0; t < tiles; ++t) {
    const std::int64_t r0 = chunk0 + static_cast<std::int64_t>(t) * kFX;
    __syncthreads();  // previous tile's merge and row use are complete
    for (int i = tid; i < kFX; i += kFLanes * kFWarps) {
      const std::int64_t r = r0 + i;
      rows[i] = r < a.n ? static_cast<std::int64_t>(a.rank_to_row[r]) : -1;  // bounds check
    }
    __syncthreads();

    // ---- 1. score the tile (identical to tiled_scores_kernel) ----
    float acc[kFTQ][kFTX];
#pragma unroll
    for (int i = 0; i < kFTQ; ++i) {
#pragma unroll
      for (int j = 0; j < kFTX; ++j) acc[i][j] = 0.0f;
    }
    for (std::int64_t d0 = 0; d0 < a.d; d0 += kFD) {
      const std::int64_t dim = d0 + tx;
      const bool dim_ok = dim < a.d;
#pragma unroll
      for (int i = 0; i < kFX / kFWarps; ++i) {
        const int rl = ty + kFWarps * i;
        const std::int64_t row = rows[rl];
        xs[tx][rl] = (row >= 0 && dim_ok) ? a.base[row * a.d + dim] : 0.0f;
      }
#pragma unroll
      for (int i = 0; i < kFQ / kFWarps; ++i) {
        const int ql = ty + kFWarps * i;
        const std::int64_t q = q0 + ql;
        qs[tx][ql] = (q < a.nq && dim_ok) ? a.queries[q * a.d + dim] : 0.0f;
      }
      __syncthreads();
      const int kmax = static_cast<int>(a.d - d0 < kFD ? a.d - d0 : kFD);
#pragma unroll 8
      for (int kk = 0; kk < kmax; ++kk) {
        float qv[kFTQ];
        float xv[kFTX];
#pragma unroll
        for (int i = 0; i < kFTQ; ++i) qv[i] = qs[kk][ty + kFWarps * i];
#pragma unroll
        for (int j = 0; j < kFTX; ++j) xv[j] = xs[kk][tx + kFLanes * j];
#pragma unroll
        for (int i = 0; i < kFTQ; ++i) {
#pragma unroll
          for (int j = 0; j < kFTX; ++j) {
            if (M == Metric::kL2) {
              const float diff = qv[i] - xv[j];
              acc[i][j] = fmaf(diff, diff, acc[i][j]);
            } else {
              acc[i][j] = fmaf(qv[i], xv[j], acc[i][j]);
            }
          }
        }
      }
      __syncthreads();
    }

    // ---- 2. stage candidates that beat the query's current kp-th best ----
    bool mine = false;
#pragma unroll
    for (int i = 0; i < kFTQ; ++i) {
      const int ql = ty + kFWarps * i;
      const std::int64_t q = q0 + ql;
      const float thr_k = ck[ql][kp - 1];
      const std::int32_t thr_r = cr[ql][kp - 1];
#pragma unroll
      for (int j = 0; j < kFTX; ++j) {
        const int rl = tx + kFLanes * j;
        const std::int64_t r = r0 + rl;
        float s = sentinel;
        std::int32_t rank = kFNoRank;
        if (q < a.nq && r < a.n) {  // bounds check
          float v = acc[i][j];
          if (M == Metric::kCosine) {
            const float denom = a.query_norms[q] * a.base_norms[rows[rl]];
            v = denom == 0.0f ? 0.0f : v / denom;
          }
          v = v == 0.0f ? 0.0f : v;  // normalise -0.0 exactly like the tiled kernel
          if (fused_before<kHigher>(v, static_cast<std::int32_t>(r), thr_k, thr_r)) {
            s = v;
            rank = static_cast<std::int32_t>(r);
            mine = true;
          }
        }
        ck[ql][kp + rl] = s;
        cr[ql][kp + rl] = rank;
      }
    }
    if (mine) any_new = 1;  // benign race: every writer stores 1
    __syncthreads();

    // ---- 3. merge: bitonic-sort every query's 128-slot row, best first ----
    if (any_new) {
      for (int size = 2; size <= kFRow; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
          for (int p = tid; p < kFQ * (kFRow / 2); p += kFLanes * kFWarps) {
            const int row = p / (kFRow / 2);
            const int u = p % (kFRow / 2);
            const int lo = 2 * stride * (u / stride) + (u % stride);
            const int hi = lo + stride;
            const float x = ck[row][lo], y = ck[row][hi];
            const std::int32_t rx = cr[row][lo], ry = cr[row][hi];
            const bool ascending = (lo & size) == 0;
            const bool swap =
                ascending ? fused_before<kHigher>(y, ry, x, rx) : fused_before<kHigher>(x, rx, y, ry);
            if (swap) {
              ck[row][lo] = y;
              ck[row][hi] = x;
              cr[row][lo] = ry;
              cr[row][hi] = rx;
            }
          }
          __syncthreads();
        }
      }
      // Slots past kp + 64 never receive staged values; keep them as sentinels
      // so discarded candidates cannot be counted twice.
      for (int i = tid; i < kFQ * (kFRow - kp - kFX); i += kFLanes * kFWarps) {
        const int row = i / (kFRow - kp - kFX);
        const int col = kp + kFX + i % (kFRow - kp - kFX);
        ck[row][col] = sentinel;
        cr[row][col] = kFNoRank;
      }
      if (tid == 0) any_new = 0;
    }
  }
  __syncthreads();

  for (int i = tid; i < kFQ * kp; i += kFLanes * kFWarps) {
    const int ql = i / kp, j = i % kp;
    const std::int64_t q = q0 + ql;
    if (q >= a.nq) continue;  // bounds check
    const std::int64_t o = q * cand_stride + static_cast<std::int64_t>(blockIdx.x) * kp + j;
    cand_keys[o] = ck[ql][j];
    cand_ranks[o] = cr[ql][j];
  }
}

}  // namespace

void launch_fused_scores_topk(Metric metric, const FlatScoreArgs& args, std::int64_t k, float* cand_keys,
                              std::int32_t* cand_ranks, std::int64_t cand_stride, cudaStream_t stream) {
  if (args.n == 0 || args.nq == 0) return;
  if (!fused_topk_supported(k)) throw InvalidArgument("fused top-k requires 1 <= k <= 64");
  if (metric == Metric::kCosine && (args.base_norms == nullptr || args.query_norms == nullptr)) {
    throw InvalidArgument("fused top-k: cosine requires base and query norms");
  }
  const int kp = static_cast<int>(bitonic_kp(k));
  const std::int64_t gx = (args.n + kFChunk - 1) / kFChunk;
  const std::int64_t gy = (args.nq + kFQ - 1) / kFQ;
  if (gx > std::numeric_limits<int>::max() || gy > 65535) {
    throw ResourceLimitExceeded("fused top-k: grid too large");
  }
  const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy), 1);
  const dim3 block(kFLanes, kFWarps, 1);
  switch (metric) {
    case Metric::kL2:
      fused_scores_topk_kernel<Metric::kL2>
          <<<grid, block, 0, stream>>>(args, kp, cand_keys, cand_ranks, cand_stride);
      break;
    case Metric::kInnerProduct:
      fused_scores_topk_kernel<Metric::kInnerProduct>
          <<<grid, block, 0, stream>>>(args, kp, cand_keys, cand_ranks, cand_stride);
      break;
    case Metric::kCosine:
      fused_scores_topk_kernel<Metric::kCosine>
          <<<grid, block, 0, stream>>>(args, kp, cand_keys, cand_ranks, cand_stride);
      break;
  }
  WARPINDEX_CUDA_CHECK_LAUNCH();
}

}  // namespace warpindex::cuda
