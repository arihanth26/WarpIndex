// SPDX-License-Identifier: MIT
//
// Metric names, device parsing and configuration validation.
#include "warpindex/types.hpp"

#include <cctype>
#include <string>

#include "warpindex/config.hpp"
#include "warpindex/error.hpp"

namespace warpindex {

namespace {
std::string to_lower(std::string_view s) {
  std::string out(s);
  for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return out;
}
}  // namespace

std::string_view metric_name(Metric m) noexcept {
  switch (m) {
    case Metric::kL2:
      return "l2";
    case Metric::kInnerProduct:
      return "inner_product";
    case Metric::kCosine:
      return "cosine";
  }
  return "unknown";
}

Metric parse_metric(std::string_view name) {
  const std::string n = to_lower(name);
  if (n == "l2" || n == "euclidean" || n == "sqeuclidean") return Metric::kL2;
  if (n == "inner_product" || n == "ip" || n == "dot") return Metric::kInnerProduct;
  if (n == "cosine" || n == "cos") return Metric::kCosine;
  throw InvalidArgument("unknown metric '" + std::string(name) +
                        "' (expected one of: l2, inner_product, cosine)");
}

std::string_view distance_kernel_name(DistanceKernel k) noexcept {
  switch (k) {
    case DistanceKernel::kNaive:
      return "naive";
    case DistanceKernel::kTiled:
      return "tiled";
    case DistanceKernel::kGemm:
      return "gemm";
    case DistanceKernel::kGemmTf32:
      return "gemm_tf32";
  }
  return "unknown";
}

DistanceKernel parse_distance_kernel(std::string_view name) {
  const std::string n = to_lower(name);
  if (n == "naive") return DistanceKernel::kNaive;
  if (n == "tiled") return DistanceKernel::kTiled;
  if (n == "gemm") return DistanceKernel::kGemm;
  if (n == "gemm_tf32") return DistanceKernel::kGemmTf32;
  throw InvalidArgument("unknown distance kernel '" + std::string(name) +
                        "' (expected 'naive', 'tiled', 'gemm' or 'gemm_tf32')");
}

std::string_view topk_algorithm_name(TopKAlgorithm a) noexcept {
  switch (a) {
    case TopKAlgorithm::kAuto:
      return "auto";
    case TopKAlgorithm::kSort:
      return "sort";
    case TopKAlgorithm::kBitonic:
      return "bitonic";
    case TopKAlgorithm::kFused:
      return "fused";
  }
  return "unknown";
}

TopKAlgorithm parse_topk_algorithm(std::string_view name) {
  const std::string n = to_lower(name);
  if (n == "auto") return TopKAlgorithm::kAuto;
  if (n == "sort") return TopKAlgorithm::kSort;
  if (n == "bitonic") return TopKAlgorithm::kBitonic;
  if (n == "fused") return TopKAlgorithm::kFused;
  throw InvalidArgument("unknown top-k algorithm '" + std::string(name) +
                        "' (expected 'auto', 'sort', 'bitonic' or 'fused')");
}

Device Device::parse(std::string_view text) {
  const std::string t = to_lower(text);
  if (t == "cpu") return Device::cpu();
  if (t == "cuda" || t == "gpu") return Device::cuda(0);
  const std::string prefix = "cuda:";
  if (t.size() > prefix.size() && t.compare(0, prefix.size(), prefix) == 0) {
    const std::string digits = t.substr(prefix.size());
    if (digits.size() <= 4 && digits.find_first_not_of("0123456789") == std::string::npos) {
      return Device::cuda(std::stoi(digits));
    }
  }
  throw InvalidArgument("invalid device '" + std::string(text) + "' (expected 'cpu', 'cuda' or 'cuda:<N>')");
}

std::string Device::to_string() const {
  return type == DeviceType::kCpu ? std::string("cpu") : "cuda:" + std::to_string(ordinal);
}

void IndexConfig::validate() const {
  if (dimension == 0) throw InvalidArgument("dimension must be >= 1");
  if (device.type == DeviceType::kCuda) {
    if (device.ordinal < 0) throw InvalidArgument("CUDA device ordinal must be >= 0");
    if (cuda_block_size <= 0 || cuda_block_size > 1024 || cuda_block_size % 32 != 0) {
      throw InvalidArgument("cuda_block_size must be a positive multiple of 32 and <= 1024 (got " +
                            std::to_string(cuda_block_size) + ")");
    }
    if (max_workspace_bytes == 0) throw InvalidArgument("max_workspace_bytes must be > 0");
    if (distance_kernel != DistanceKernel::kNaive && distance_kernel != DistanceKernel::kTiled &&
        distance_kernel != DistanceKernel::kGemm && distance_kernel != DistanceKernel::kGemmTf32) {
      throw InvalidArgument("invalid distance_kernel");
    }
    if (topk_algorithm != TopKAlgorithm::kAuto && topk_algorithm != TopKAlgorithm::kSort &&
        topk_algorithm != TopKAlgorithm::kBitonic && topk_algorithm != TopKAlgorithm::kFused) {
      throw InvalidArgument("invalid topk_algorithm");
    }
  }
}

}  // namespace warpindex
