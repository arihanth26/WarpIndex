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
