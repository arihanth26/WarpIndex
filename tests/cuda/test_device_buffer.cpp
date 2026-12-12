// SPDX-License-Identifier: MIT
//
// DeviceBuffer RAII tests. Skipped (exit 77) when no CUDA device is visible.
//
// STATUS: correctness-validated on NVIDIA V100 (sm_70) and H100 (sm_90), PACE ICE,
// 2026-12-12. Performance not yet characterised. See docs/DEVELOPMENT_STATUS.md.
#include <numeric>
#include <vector>

#include "cuda/device_buffer.hpp"
#include "test_framework.hpp"
#include "warpindex/runtime.hpp"

using namespace warpindex;
using warpindex::cuda::DeviceBuffer;

namespace {
void require_gpu() {
  if (cuda_device_count() == 0) WI_SKIP(cuda_unavailable_reason());
}
}  // namespace

WI_TEST(roundtrip_host_device_host) {
  require_gpu();
  std::vector<float> src(1000);
  std::iota(src.begin(), src.end(), 0.5f);
  DeviceBuffer<float> buf(src.size(), 0);
  WI_CHECK_EQ(buf.size(), src.size());
  WI_CHECK_EQ(buf.bytes(), src.size() * sizeof(float));
  buf.copy_from_host(src.data(), src.size());
  std::vector<float> dst(src.size(), -1.0f);
  buf.copy_to_host(dst.data(), dst.size());
  WI_CHECK(dst == src);
}

WI_TEST(offset_copies_and_bounds) {
  require_gpu();
  DeviceBuffer<int> buf(10, 0);
  const std::vector<int> a = {1, 2, 3};
  buf.copy_from_host(a.data(), 3, 7);
  std::vector<int> out(3);
  buf.copy_to_host(out.data(), 3, 7);
  WI_CHECK(out == a);
  WI_CHECK_THROWS_AS(buf.copy_from_host(a.data(), 3, 8), InvalidArgument);
  WI_CHECK_THROWS_AS(buf.copy_to_host(out.data(), 11), InvalidArgument);
}

WI_TEST(move_semantics_transfer_ownership) {
  require_gpu();
  DeviceBuffer<double> a(16, 0);
  double* raw = a.data();
  DeviceBuffer<double> b(std::move(a));
  WI_CHECK(a.data() == nullptr);
  WI_CHECK_EQ(a.size(), 0u);
  WI_CHECK(b.data() == raw);
  DeviceBuffer<double> c;
  c = std::move(b);
  WI_CHECK(c.data() == raw);
  WI_CHECK(b.empty());
  c.release();
  WI_CHECK(c.empty());
  c.release();  // idempotent
}

WI_TEST(zero_size_buffer) {
  require_gpu();
  DeviceBuffer<float> z(0, 0);
  WI_CHECK(z.empty());
  WI_CHECK(z.data() == nullptr);
  z.copy_from_host(nullptr, 0);
}

WI_TEST(device_to_device_copy) {
  require_gpu();
  const std::vector<float> src = {1, 2, 3, 4};
  DeviceBuffer<float> a(4, 0), b(6, 0);
  a.copy_from_host(src.data(), 4);
  b.copy_from_device(a, 4, 2, 0);
  std::vector<float> out(4);
  b.copy_to_host(out.data(), 4, 2);
  WI_CHECK(out == src);
}

int main(int argc, char** argv) {
  return wi::run_all(argc, argv);
}
