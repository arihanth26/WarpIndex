// SPDX-License-Identifier: MIT
//
// Reference distance-function tests.
//
// Tolerances: the reference accumulates in double and rounds once to float,
// so for hand-computed values the only error is the final rounding
// (<= 0.5 ulp, i.e. relative 2^-24 ~ 6e-8). We use rel 1e-6 to leave margin.
// For long vectors we compare against a long-double accumulation; the double
// accumulation error is ~d * 2^-53 relative, far below the float rounding.
#include <cmath>
#include <limits>
#include <vector>

#include "test_framework.hpp"
#include "test_util.hpp"
#include "warpindex/cpu_flat_index.hpp"

using namespace warpindex;

WI_TEST(l2_hand_computed) {
  const float a[3] = {1.0f, 2.0f, 3.0f};
  const float b[3] = {4.0f, 6.0f, 8.0f};
  WI_CHECK_NEAR(reference::l2_squared(a, b, 3), 9.0 + 16.0 + 25.0, 0.0, 1e-6);
  WI_CHECK_EQ(reference::l2_squared(a, a, 3), 0.0f);
}

WI_TEST(inner_product_hand_computed) {
  const float a[4] = {1.0f, -2.0f, 3.0f, 0.5f};
  const float b[4] = {2.0f, 1.0f, -1.0f, 4.0f};
  WI_CHECK_NEAR(reference::inner_product(a, b, 4), 2.0 - 2.0 - 3.0 + 2.0, 0.0, 1e-6);
}

WI_TEST(cosine_hand_computed) {
  const float a[2] = {1.0f, 0.0f};
  const float b[2] = {1.0f, 1.0f};
  const float c[2] = {-3.0f, 0.0f};
  WI_CHECK_NEAR(reference::cosine_similarity(a, b, 2), 1.0 / std::sqrt(2.0), 0.0, 1e-6);
  WI_CHECK_NEAR(reference::cosine_similarity(a, c, 2), -1.0, 0.0, 1e-6);
  WI_CHECK_NEAR(reference::cosine_similarity(b, b, 2), 1.0, 0.0, 1e-6);
}

WI_TEST(cosine_is_scale_invariant) {
  const auto a = wi::random_matrix(1, 37, 1);
  auto b = wi::random_matrix(1, 37, 2);
  const float s1 = reference::cosine_similarity(a.data(), b.data(), 37);
  for (float& x : b) x *= 123.5f;
  const float s2 = reference::cosine_similarity(a.data(), b.data(), 37);
  WI_CHECK_NEAR(s1, s2, 1e-6, 1e-6);
}

WI_TEST(cosine_zero_norm_is_zero_not_nan) {
  const float z[3] = {0.0f, 0.0f, 0.0f};
  const float a[3] = {1.0f, 2.0f, 3.0f};
  WI_CHECK_EQ(reference::cosine_similarity(z, a, 3), 0.0f);
  WI_CHECK_EQ(reference::cosine_similarity(a, z, 3), 0.0f);
  WI_CHECK_EQ(reference::cosine_similarity(z, z, 3), 0.0f);
}

WI_TEST(large_and_non_power_of_two_dimensions) {
  for (std::size_t d : {1u, 3u, 7u, 31u, 33u, 127u, 129u, 1000u, 1536u, 4099u}) {
    const auto a = wi::random_matrix(1, d, 10 + d);
    const auto b = wi::random_matrix(1, d, 20 + d);
    long double l2 = 0, ip = 0, na = 0, nb = 0;
    for (std::size_t i = 0; i < d; ++i) {
      const long double x = a[i], y = b[i];
      l2 += (x - y) * (x - y);
      ip += x * y;
      na += x * x;
      nb += y * y;
    }
    const long double cs = ip / (std::sqrt(na) * std::sqrt(nb));
    WI_CHECK_NEAR(reference::l2_squared(a.data(), b.data(), d), static_cast<double>(l2), 1e-6, 1e-6);
    WI_CHECK_NEAR(reference::inner_product(a.data(), b.data(), d), static_cast<double>(ip), 1e-6, 1e-6);
    WI_CHECK_NEAR(reference::cosine_similarity(a.data(), b.data(), d), static_cast<double>(cs), 1e-6, 1e-6);
  }
}

WI_TEST(ranks_before_tie_break) {
  WI_CHECK(reference::ranks_before(Metric::kL2, 1.0f, 5, 2.0f, 0));
  WI_CHECK(reference::ranks_before(Metric::kInnerProduct, 2.0f, 5, 1.0f, 0));
  WI_CHECK(reference::ranks_before(Metric::kL2, 1.0f, 3, 1.0f, 4));
  WI_CHECK(!reference::ranks_before(Metric::kL2, 1.0f, 4, 1.0f, 3));
  // -0.0 and +0.0 are equal scores; the ID decides.
  WI_CHECK(reference::ranks_before(Metric::kCosine, -0.0f, 1, 0.0f, 2));
  WI_CHECK(reference::ranks_before(Metric::kCosine, 0.0f, 1, -0.0f, 2));
}

int main(int argc, char** argv) {
  return wi::run_all(argc, argv);
}
