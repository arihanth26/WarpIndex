// SPDX-License-Identifier: MIT
//
// Core scalar types and distance-metric semantics shared by every backend.
//
// The contract defined here is backend-independent: the CPU reference index,
// the CUDA flat index and the NumPy reference all implement exactly these
// semantics (see docs/architecture/INDEX_INTERFACE.md).
#pragma once

#include <cstdint>
#include <limits>
#include <string>
#include <string_view>

namespace warpindex {

/// Vector identifier. Valid user IDs are in [0, INT64_MAX].
/// The value kInvalidId (-1) is reserved for "no result" padding.
using idx_t = std::int64_t;

inline constexpr idx_t kInvalidId = -1;

/// Vector labels (Phase 6 filtering): every stored vector has a label in
/// [0, kMaxLabel] (default 0). SearchParams::label_mask selects the labels a
/// search may return (bit L set = label L allowed). Deleted vectors carry the
/// internal label kDeletedLabel and are never returned.
inline constexpr int kMaxLabel = 63;
inline constexpr std::int32_t kDeletedLabel = -1;
inline constexpr std::uint64_t kAllLabels = ~std::uint64_t{0};

/// Supported distance / similarity metrics.
///
/// | Metric       | Score returned            | Better score | Sort order |
/// |--------------|---------------------------|--------------|------------|
/// | kL2          | squared Euclidean dist.   | lower        | ascending  |
/// | kInnerProduct| <q, x>                    | higher       | descending |
/// | kCosine      | <q, x> / (|q| |x|)        | higher       | descending |
///
/// Cosine with a zero-norm query or database vector is defined as 0.0
/// (never NaN), so zero vectors are legal inputs for every metric.
enum class Metric : std::uint8_t {
  kL2 = 0,
  kInnerProduct = 1,
  kCosine = 2,
};

/// True when larger scores are better (inner product, cosine).
constexpr bool higher_is_better(Metric m) noexcept {
  return m != Metric::kL2;
}

/// The score used to pad result slots when fewer than k vectors exist:
/// +inf for L2 (worst distance) and -inf for similarities (worst similarity).
constexpr float worst_score(Metric m) noexcept {
  return higher_is_better(m) ? -std::numeric_limits<float>::infinity()
                             : std::numeric_limits<float>::infinity();
}

/// Canonical lower-case name: "l2", "inner_product", "cosine".
std::string_view metric_name(Metric m) noexcept;

/// Parses a metric name. Accepted aliases:
///   l2, euclidean, sqeuclidean            -> kL2
///   inner_product, ip, dot                -> kInnerProduct
///   cosine, cos                           -> kCosine
/// Throws InvalidArgument for unknown names.
Metric parse_metric(std::string_view name);

}  // namespace warpindex
