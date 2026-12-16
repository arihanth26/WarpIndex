// SPDX-License-Identifier: MIT
//
// Device selection, index configuration and search configuration.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "warpindex/types.hpp"

namespace warpindex {

/// Execution backend.
enum class DeviceType : std::uint8_t { kCpu = 0, kCuda = 1 };

/// A concrete execution device: "cpu" or "cuda:<ordinal>".
struct Device {
  DeviceType type = DeviceType::kCpu;
  int ordinal = 0;  ///< CUDA device ordinal; always 0 for the CPU.

  static Device cpu() noexcept { return Device{DeviceType::kCpu, 0}; }
  static Device cuda(int ordinal = 0) noexcept { return Device{DeviceType::kCuda, ordinal}; }

  /// Parses "cpu", "cuda" (== "cuda:0") or "cuda:<N>". Throws InvalidArgument.
  static Device parse(std::string_view text);

  /// "cpu" or "cuda:<N>".
  std::string to_string() const;

  bool operator==(const Device& o) const noexcept { return type == o.type && ordinal == o.ordinal; }
  bool operator!=(const Device& o) const noexcept { return !(*this == o); }
};

/// CUDA distance-kernel implementation (CUDA backend only).
///
/// | Kernel   | Design                                                         | Status |
/// |----------|----------------------------------------------------------------|--------|
/// | kNaive   | one thread per (query, vector); uncoalesced row reads (Phase 0) | validated |
/// | kTiled   | shared-memory tiles of 32 queries x 64 vectors x 32 dims;      | Phase 1 |
/// |          | coalesced loads, each vector tile reused by 32 queries         |        |
///
/// | kGemm    | cuBLAS SGEMM for the dot products + a norm epilogue        | Phase 11 |
/// | kGemmTf32| the same with TF32 tensor cores (Ampere and newer)          | Phase 11 |
///
/// kNaive and kTiled accumulate each score sequentially over dimensions with
/// the same FMA sequence, so they produce bit-identical scores. The GEMM
/// kernels sum in a different order (L2 as |q|^2 + |x|^2 - 2 q.x), so scores
/// differ by rounding (TF32: about 1e-3 relative) and near-ties may reorder.
enum class DistanceKernel : std::uint8_t { kNaive = 0, kTiled = 1, kGemm = 2, kGemmTf32 = 3 };

/// "naive", "tiled", "gemm" or "gemm_tf32".
std::string_view distance_kernel_name(DistanceKernel k) noexcept;
/// Parses "naive" / "tiled" / "gemm" / "gemm_tf32". Throws InvalidArgument.
DistanceKernel parse_distance_kernel(std::string_view name);

/// CUDA Top-K selection algorithm (CUDA backend only).
///
/// | Value    | Algorithm                                                       |
/// |----------|-----------------------------------------------------------------|
/// | kSort    | full CUB segmented radix sort of every score row (Phase 0)      |
/// | kBitonic | score row + multi-pass bitonic chunk select, k <= 512 (step 2)  |
/// | kFused   | tiled scoring fused with per-block selection, k <= 64 and the   |
/// |          | tiled kernel; no score row is written (Phase 1 step 3)          |
/// | kAuto    | kBitonic with a per-query running bound that prunes chunks      |
/// |          | (Phase 11; identical results) for k <= 512, else kSort.         |
/// |          | Explicit kBitonic keeps the unpruned selection for comparison.  |
/// | IVF-Flat | kAuto / kFused: in-scan top-k for k <= 64; kBitonic: two-pass   |
///
/// A requested algorithm that does not apply (k too large, naive kernel)
/// falls back down the list kFused -> kBitonic -> kSort. All order results by
/// (score, then ascending ID), so every algorithm returns identical results.
enum class TopKAlgorithm : std::uint8_t { kAuto = 0, kSort = 1, kBitonic = 2, kFused = 3 };

/// "auto", "sort", "bitonic" or "fused".
std::string_view topk_algorithm_name(TopKAlgorithm a) noexcept;
/// Parses "auto" / "sort" / "bitonic" / "fused". Throws InvalidArgument.
TopKAlgorithm parse_topk_algorithm(std::string_view name);

/// Construction-time configuration for a flat (exact) index.
struct IndexConfig {
  std::size_t dimension = 0;      ///< Embedding dimension; must be >= 1.
  Metric metric = Metric::kL2;    ///< Distance metric (fixed for the index lifetime).
  Device device = Device::cpu();  ///< Where vectors are stored and searched.

  /// Upper bound, in bytes, on temporary device memory used by one search call
  /// (CUDA backend only). The CUDA flat index materialises a
  /// (query_tile x ntotal) score matrix plus sort buffers; the query tile size
  /// is chosen so that the workspace never exceeds this budget. If a single
  /// query does not fit, search throws ResourceLimitExceeded.
  /// Search scratch per GPU index. Since Phase 11 the scratch is kept between
  /// searches (grow-only) instead of being allocated and freed per call, so an
  /// index holds up to this much device memory after its first search.
  std::size_t max_workspace_bytes = std::size_t{512} << 20;  // 512 MiB

  /// CUDA threads per block for the naive distance kernels (the tiled kernel
  /// always uses 256 threads). Must be a positive
  /// multiple of 32 and <= 1024. Ignored by the CPU backend.
  int cuda_block_size = 256;

  /// Which CUDA distance kernel to use. Ignored by the CPU backend.
  DistanceKernel distance_kernel = DistanceKernel::kTiled;

  /// Which CUDA Top-K selection to use. Ignored by the CPU backend.
  TopKAlgorithm topk_algorithm = TopKAlgorithm::kAuto;

  /// Throws InvalidArgument if any field is invalid.
  void validate() const;
};

/// Per-call search parameters.
struct SearchParams {
  /// Number of neighbours per query. Must be >= 1. If k exceeds the number of
  /// indexed vectors, trailing slots are padded with (worst_score, kInvalidId).
  std::int64_t k = 10;

  /// CUDA backend only: record per-phase CUDA-event timings into
  /// SearchResult::timings. Adds synchronisation; leave off for end-to-end runs.
  bool collect_timings = false;

  /// IVF indexes only: inverted lists to probe per query. 0 = the index's
  /// default (IvfConfig::nprobe); values above nlist are clamped to nlist.
  /// Flat indexes ignore it.
  std::int64_t nprobe = 0;

  /// Phase 6: allowed labels (bit L = label L). Default: all labels. Indexes
  /// without label support throw NotSupported for any other value.
  std::uint64_t label_mask = kAllLabels;

  /// Phase 5 (IVF only): adaptive probing. 0 = off (probe exactly nprobe
  /// lists). r > 0: probe the best list, then every further list (up to
  /// nprobe) whose centroid score is within a relative gap r of the best:
  ///   L2:            d_c <= d_best * (1 + r)
  ///   IP / cosine:   s_c >= s_best - r * |s_best|
  double adaptive_ratio = 0.0;

  /// IVF-PQ only: re-score the best k * rerank approximate candidates exactly
  /// (needs IvfPqConfig::keep_raw). 0 = return approximate (PQ) scores.
  std::int64_t rerank = 0;

  /// Phase 12 (GPU IVF-Flat): per-query tag predicates. `query_tags` points to
  /// nq x query_tag_stride int32 tag ids (row-major; -1 = unused slot). A
  /// vector matches a query if it carries every listed tag (AND). At most
  /// kMaxQueryTags per query; nullptr = no tag filter. The array must stay
  /// valid for the duration of the call. Needs tags set with set_tags().
  const std::int32_t* query_tags = nullptr;
  std::int64_t query_tag_stride = 0;
  /// Selectivity planner. Negative (default) = cost-based: a tag-filtered
  /// query is answered exactly from its shortest tag posting list when that
  /// list has no more rows than the lists IVF would scan. >= 0 = fixed
  /// threshold: exact when the estimated match count (sum over lists of the
  /// smallest per-list tag count) is at most this fraction of the index;
  /// 0 = never, >= 1 = always. Queries that provably match nothing return
  /// empty results in every mode.
  double tag_exact_fraction = -1.0;
  /// Probe only inverted lists that contain matching vectors (per-list tag
  /// counts; for several tags the smallest count is used as an upper bound).
  /// false = probe the nprobe nearest lists and filter inside them.
  bool tag_aware_probing = true;
};

/// Most tags in one query predicate (SearchParams::query_tag_stride).
inline constexpr std::int64_t kMaxQueryTags = 4;

}  // namespace warpindex
