// SPDX-License-Identifier: MIT
//
// Reference distance functions. Plain scalar loops accumulating in double so
// that the reference is as close as practical to the exact real-valued score;
// the result is rounded once to float, which is the precision returned by
// every backend.
#include <cmath>

#include "warpindex/cpu_flat_index.hpp"

namespace warpindex::reference {

float l2_squared(const float* a, const float* b, std::size_t dim) noexcept {
  double acc = 0.0;
  for (std::size_t i = 0; i < dim; ++i) {
    const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
    acc += d * d;
  }
  return static_cast<float>(acc);
}

float inner_product(const float* a, const float* b, std::size_t dim) noexcept {
  double acc = 0.0;
  for (std::size_t i = 0; i < dim; ++i) {
    acc += static_cast<double>(a[i]) * static_cast<double>(b[i]);
  }
  return static_cast<float>(acc);
}

float cosine_similarity(const float* a, const float* b, std::size_t dim) noexcept {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < dim; ++i) {
    const double x = a[i], y = b[i];
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  if (na == 0.0 || nb == 0.0) return 0.0f;  // documented zero-norm convention
  return static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb)));
}

float score(Metric metric, const float* a, const float* b, std::size_t dim) noexcept {
  switch (metric) {
    case Metric::kL2:
      return l2_squared(a, b, dim);
    case Metric::kInnerProduct:
      return inner_product(a, b, dim);
    case Metric::kCosine:
      return cosine_similarity(a, b, dim);
  }
  return 0.0f;
}

}  // namespace warpindex::reference
