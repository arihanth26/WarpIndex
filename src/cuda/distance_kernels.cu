// SPDX-License-Identifier: MIT
//
// Naive FP32 distance / similarity kernels.
//
// STATUS: correctness-validated on NVIDIA V100 (sm_70) and H100 (sm_90), PACE ICE,
// 2026-12-12. Performance not yet characterised. See docs/DEVELOPMENT_STATUS.md.
//
// Thread mapping (flat score kernels)
// -----------------------------------
//   grid  = (ceil(n / blockDim.x), nq_tile, 1)
//   block = (block_size, 1, 1)
//   thread (blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y) computes ONE
//   score: query q = blockIdx.y against the database vector at rank r.
//   Each thread loops sequentially over all d dimensions, accumulating in FP32.
//
// Expected memory behaviour (why this is "naive")
// -----------------------------------------------
//   * Query reads: all threads of a block read the same query element at the
//     same time -> a broadcast served by L1/the read-only path. Cheap.
//   * Database reads: neighbouring threads read rows that are d floats apart,
//     at the same column -> every lane touches a different 32-byte sector.
//     Accesses are therefore UNCOALESCED (one transaction per lane per
//     iteration); L1/L2 reuse across iterations recovers part of the
//     bandwidth for small d only. The rank_to_row indirection adds one more
//     scattered 4-byte read per thread.
//   * No shared-memory tiling, no vectorised (float4) loads, no reuse of a
//     database row across queries: each database row is re-read from global
//     memory once per query. Arithmetic intensity ~ 0.25-0.5 FLOP/byte, so the
//     kernel is expected to be heavily memory-bound.
//   * Output writes out[q * n + r] are coalesced (consecutive r per warp).
// Phase 1 replaces this with tiled, coalesced, warp-cooperative kernels; this
// version exists as a simple, verifiable GPU baseline.
//
// Numerics
// --------
//   Sequential FP32 accumulation: worst-case relative error ~ d * 2^-24 of the
//   sum of absolute terms (see docs/experiments/METRIC_DEFINITIONS.md for the
//   tolerances used by the GPU-vs-CPU tests). -0.0 results are normalised to
//   +0.0 so that the radix-sort Top-K treats them as equal to +0.0, matching
//   the CPU oracle's IEEE comparison semantics.
#include <cuda_runtime.h>

#include <limits>
#include <string>

#include "cuda/cuda_check.hpp"
#include "cuda/distance_kernels.cuh"

namespace warpindex::cuda {

namespace {

__device__ __forceinline__ float normalize_zero(float s) {
  return s == 0.0f ? 0.0f : s;
}

__global__ void row_norms_kernel(const float* __restrict__ x, std::int64_t rows, std::int64_t d,
                                 float* __restrict__ out) {
  const std::int64_t row = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= rows) return;  // bounds check: last block may be partial
  const float* v = x + row * d;
  float acc = 0.0f;
  for (std::int64_t i = 0; i < d; ++i) acc = fmaf(v[i], v[i], acc);
  out[row] = sqrtf(acc);
}

__global__ void l2_scores_kernel(FlatScoreArgs a) {
  const std::int64_t r = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t q = blockIdx.y;
  if (r >= a.n || q >= a.nq) return;  // bounds check
  const float* x = a.base + static_cast<std::int64_t>(a.rank_to_row[r]) * a.d;
  const float* qv = a.queries + q * a.d;
  float acc = 0.0f;
  for (std::int64_t i = 0; i < a.d; ++i) {
    const float diff = qv[i] - x[i];
    acc = fmaf(diff, diff, acc);
  }
  a.out[q * a.n + r] = normalize_zero(acc);
}

__global__ void inner_product_scores_kernel(FlatScoreArgs a) {
  const std::int64_t r = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t q = blockIdx.y;
  if (r >= a.n || q >= a.nq) return;  // bounds check
  const float* x = a.base + static_cast<std::int64_t>(a.rank_to_row[r]) * a.d;
  const float* qv = a.queries + q * a.d;
  float acc = 0.0f;
  for (std::int64_t i = 0; i < a.d; ++i) acc = fmaf(qv[i], x[i], acc);
  a.out[q * a.n + r] = normalize_zero(acc);
}

__global__ void cosine_scores_kernel(FlatScoreArgs a) {
  const std::int64_t r = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t q = blockIdx.y;
  if (r >= a.n || q >= a.nq) return;  // bounds check
  const std::int64_t row = a.rank_to_row[r];
  const float* x = a.base + row * a.d;
  const float* qv = a.queries + q * a.d;
  float dot = 0.0f;
  for (std::int64_t i = 0; i < a.d; ++i) dot = fmaf(qv[i], x[i], dot);
  const float denom = a.query_norms[q] * a.base_norms[row];
  // Documented convention: cosine with a zero-norm vector is 0.0, never NaN.
  a.out[q * a.n + r] = denom == 0.0f ? 0.0f : normalize_zero(dot / denom);
}

template <Metric M>
__global__ void gemm_epilogue_kernel(const float* dot, float* out,  // may alias (in place)
                                     const std::int32_t* __restrict__ rank_to_row,
                                     const float* __restrict__ qnorms, const float* __restrict__ xnorms,
                                     std::int64_t n) {
  const std::int64_t r = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t q = blockIdx.y;
  if (r >= n) return;  // bounds check
  const std::int64_t row = rank_to_row != nullptr ? rank_to_row[r] : r;
  const float v = dot[q * n + row];
  float s = v;
  if (M == Metric::kL2) {
    const float qn = qnorms[q], xn = xnorms[row];
    s = fmaf(qn, qn, fmaf(xn, xn, -2.0f * v));
    s = s < 0.0f ? 0.0f : s;  // rounding can make a tiny distance negative
  } else if (M == Metric::kCosine) {
    const float denom = qnorms[q] * xnorms[row];
    s = denom == 0.0f ? 0.0f : v / denom;
  }
  out[q * n + r] = normalize_zero(s);
}

void validate_launch(const DistanceLaunchConfig& cfg) {
  if (cfg.block_size <= 0 || cfg.block_size > 1024 || cfg.block_size % 32 != 0) {
    throw InvalidArgument("CUDA block size must be a positive multiple of 32 and <= 1024 (got " +
                          std::to_string(cfg.block_size) + ")");
  }
}

dim3 grid_for(std::int64_t items, int block) {
  const std::int64_t blocks = (items + block - 1) / block;
  if (blocks > std::numeric_limits<int>::max()) {
    throw ResourceLimitExceeded("grid.x would exceed 2^31-1 blocks");
  }
  return dim3(static_cast<unsigned>(blocks), 1, 1);
}

}  // namespace

void launch_row_norms(const float* x, std::int64_t rows, std::int64_t d, float* out,
                      const DistanceLaunchConfig& cfg, cudaStream_t stream) {
  validate_launch(cfg);
  if (rows == 0) return;
  row_norms_kernel<<<grid_for(rows, cfg.block_size), cfg.block_size, 0, stream>>>(x, rows, d, out);
  WARPINDEX_CUDA_CHECK_LAUNCH();
}

void launch_flat_scores(Metric metric, const FlatScoreArgs& args, const DistanceLaunchConfig& cfg,
                        cudaStream_t stream) {
  validate_launch(cfg);
  if (args.n == 0 || args.nq == 0) return;
  if (args.nq > 65535) {
    throw InvalidArgument("launch_flat_scores: nq tile must be <= 65535 (grid.y limit)");
  }
  if (metric == Metric::kCosine && (args.base_norms == nullptr || args.query_norms == nullptr)) {
    throw InvalidArgument("launch_flat_scores: cosine requires base and query norms");
  }
  dim3 grid = grid_for(args.n, cfg.block_size);
  grid.y = static_cast<unsigned>(args.nq);
  const dim3 block(static_cast<unsigned>(cfg.block_size), 1, 1);
  switch (metric) {
    case Metric::kL2:
      l2_scores_kernel<<<grid, block, 0, stream>>>(args);
      break;
    case Metric::kInnerProduct:
      inner_product_scores_kernel<<<grid, block, 0, stream>>>(args);
      break;
    case Metric::kCosine:
      cosine_scores_kernel<<<grid, block, 0, stream>>>(args);
      break;
  }
  WARPINDEX_CUDA_CHECK_LAUNCH();
}

}  // namespace warpindex::cuda

// ============================================================================
// Phase 1: tiled, coalesced scoring kernel.
//
// STATUS: Phase 1 work in progress. Compiles in CI; correctness on GPU pending.
//
// Block tile: kBQ = 32 queries x kBX = 64 database vectors (ranks), stepping
// over dimensions kBD = 32 at a time through shared memory.
//
// Thread layout: blockDim = (32, 8). Lane tx (0..31) and warp ty (0..7).
//   * Loads: lane tx loads dimension d0 + tx of a row, so a warp reads 32
//     consecutive floats of ONE row: a coalesced 128-byte request (vs one
//     32-byte sector per lane in the naive kernel). Rows are gathered through
//     rank_to_row once per block into shared memory.
//   * Reuse: each vector tile in shared memory is used by all 32 queries of
//     the block, so database bytes read from DRAM drop by up to 32x relative
//     to one pass per query.
//   * Compute: each thread owns a 4 (queries ty + 8i) x 2 (vectors tx + 32j)
//     register tile. Within a warp, query reads are broadcasts and vector
//     reads are consecutive: no shared-memory bank conflicts. Tiles are padded
//     (+1 column) so the transposing stores are conflict-free as well.
//   * Numerics: the k-loop visits real dimensions 0..d-1 in order with the
//     same fmaf sequence as the naive kernels (no padded terms are added), so
//     scores are bit-identical to kNaive.
// ============================================================================
namespace warpindex::cuda {

namespace {

constexpr int kBQ = 32;
constexpr int kBX = 64;
constexpr int kBD = 32;
constexpr int kWarpsQ = 8;          // blockDim.y
constexpr int kLanes = 32;          // blockDim.x
constexpr int kTQ = kBQ / kWarpsQ;  // 4 queries per thread
constexpr int kTX = kBX / kLanes;   // 2 vectors per thread
static_assert(kBD == kLanes, "one lane per dimension in a load step");

template <Metric M>
__global__ void __launch_bounds__(kLanes* kWarpsQ) tiled_scores_kernel(FlatScoreArgs a) {
  __shared__ float qs[kBD][kBQ + 1];
  __shared__ float xs[kBD][kBX + 1];
  __shared__ std::int64_t rows[kBX];

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int tid = ty * kLanes + tx;
  const std::int64_t r0 = static_cast<std::int64_t>(blockIdx.x) * kBX;
  const std::int64_t q0 = static_cast<std::int64_t>(blockIdx.y) * kBQ;

  for (int i = tid; i < kBX; i += kLanes * kWarpsQ) {
    const std::int64_t r = r0 + i;
    rows[i] = r < a.n ? static_cast<std::int64_t>(a.rank_to_row[r]) : -1;  // bounds check
  }
  __syncthreads();

  float acc[kTQ][kTX];
#pragma unroll
  for (int i = 0; i < kTQ; ++i) {
#pragma unroll
    for (int j = 0; j < kTX; ++j) acc[i][j] = 0.0f;
  }

  for (std::int64_t d0 = 0; d0 < a.d; d0 += kBD) {
    const std::int64_t dim = d0 + tx;
    const bool dim_ok = dim < a.d;
#pragma unroll
    for (int i = 0; i < kBX / kWarpsQ; ++i) {
      const int rl = ty + kWarpsQ * i;
      const std::int64_t row = rows[rl];
      xs[tx][rl] = (row >= 0 && dim_ok) ? a.base[row * a.d + dim] : 0.0f;
    }
#pragma unroll
    for (int i = 0; i < kBQ / kWarpsQ; ++i) {
      const int ql = ty + kWarpsQ * i;
      const std::int64_t q = q0 + ql;
      qs[tx][ql] = (q < a.nq && dim_ok) ? a.queries[q * a.d + dim] : 0.0f;
    }
    __syncthreads();

    const int kmax = static_cast<int>(a.d - d0 < kBD ? a.d - d0 : kBD);
#pragma unroll 8
    for (int k = 0; k < kmax; ++k) {
      float qv[kTQ];
      float xv[kTX];
#pragma unroll
      for (int i = 0; i < kTQ; ++i) qv[i] = qs[k][ty + kWarpsQ * i];
#pragma unroll
      for (int j = 0; j < kTX; ++j) xv[j] = xs[k][tx + kLanes * j];
#pragma unroll
      for (int i = 0; i < kTQ; ++i) {
#pragma unroll
        for (int j = 0; j < kTX; ++j) {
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

#pragma unroll
  for (int i = 0; i < kTQ; ++i) {
    const std::int64_t q = q0 + ty + kWarpsQ * i;
    if (q >= a.nq) continue;  // bounds check
#pragma unroll
    for (int j = 0; j < kTX; ++j) {
      const int rl = tx + kLanes * j;
      const std::int64_t r = r0 + rl;
      if (r >= a.n) continue;  // bounds check
      float s = acc[i][j];
      if (M == Metric::kCosine) {
        const float denom = a.query_norms[q] * a.base_norms[rows[rl]];
        s = denom == 0.0f ? 0.0f : s / denom;
      }
      a.out[q * a.n + r] = s == 0.0f ? 0.0f : s;  // normalise -0.0
    }
  }
}

}  // namespace

void launch_flat_scores_tiled(Metric metric, const FlatScoreArgs& args, cudaStream_t stream) {
  if (args.n == 0 || args.nq == 0) return;
  if (metric == Metric::kCosine && (args.base_norms == nullptr || args.query_norms == nullptr)) {
    throw InvalidArgument("launch_flat_scores_tiled: cosine requires base and query norms");
  }
  const std::int64_t gx = (args.n + kBX - 1) / kBX;
  const std::int64_t gy = (args.nq + kBQ - 1) / kBQ;
  if (gx > std::numeric_limits<int>::max() || gy > 65535) {
    throw ResourceLimitExceeded("launch_flat_scores_tiled: grid too large");
  }
  const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy), 1);
  const dim3 block(kLanes, kWarpsQ, 1);
  switch (metric) {
    case Metric::kL2:
      tiled_scores_kernel<Metric::kL2><<<grid, block, 0, stream>>>(args);
      break;
    case Metric::kInnerProduct:
      tiled_scores_kernel<Metric::kInnerProduct><<<grid, block, 0, stream>>>(args);
      break;
    case Metric::kCosine:
      tiled_scores_kernel<Metric::kCosine><<<grid, block, 0, stream>>>(args);
      break;
  }
  WARPINDEX_CUDA_CHECK_LAUNCH();
}

namespace {
__global__ void mask_scores_kernel(float* scores, const std::int32_t* __restrict__ rank_labels,
                                   std::uint64_t mask, std::int64_t total, std::int64_t n, float worst) {
  for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < total;
       i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    const std::int32_t l = rank_labels[i % n];
    if (l < 0 || ((mask >> l) & 1u) == 0) scores[i] = worst;
  }
}
}  // namespace

void launch_mask_scores(Metric metric, float* scores, const std::int32_t* rank_labels, std::uint64_t mask,
                        std::int64_t nq, std::int64_t n, cudaStream_t stream) {
  const std::int64_t total = nq * n;
  if (total == 0) return;
  const int threads = 256;
  const auto blocks =
      static_cast<unsigned>(std::min<std::int64_t>((total + threads - 1) / threads, 65535 * 8));
  mask_scores_kernel<<<blocks, threads, 0, stream>>>(scores, rank_labels, mask, total, n,
                                                     worst_score(metric));
  WARPINDEX_CUDA_CHECK_LAUNCH();
}

void launch_gemm_epilogue(Metric metric, const float* dot, float* out, const std::int32_t* rank_to_row,
                          const float* qnorms, const float* xnorms, std::int64_t nq, std::int64_t n,
                          cudaStream_t stream) {
  if (nq <= 0 || n <= 0) return;
  if (metric != Metric::kInnerProduct && (qnorms == nullptr || xnorms == nullptr)) {
    throw InvalidArgument("launch_gemm_epilogue: L2 and cosine need query and base norms");
  }
  if (nq > 65535) throw InvalidArgument("launch_gemm_epilogue: at most 65535 queries per launch");
  const dim3 grid(static_cast<unsigned>((n + 255) / 256), static_cast<unsigned>(nq), 1);
  switch (metric) {
    case Metric::kL2:
      gemm_epilogue_kernel<Metric::kL2><<<grid, 256, 0, stream>>>(dot, out, rank_to_row, qnorms, xnorms, n);
      break;
    case Metric::kInnerProduct:
      gemm_epilogue_kernel<Metric::kInnerProduct>
          <<<grid, 256, 0, stream>>>(dot, out, rank_to_row, qnorms, xnorms, n);
      break;
    case Metric::kCosine:
      gemm_epilogue_kernel<Metric::kCosine>
          <<<grid, 256, 0, stream>>>(dot, out, rank_to_row, qnorms, xnorms, n);
      break;
  }
  WARPINDEX_CUDA_CHECK_LAUNCH();
}

}  // namespace warpindex::cuda
