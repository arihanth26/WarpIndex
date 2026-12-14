// SPDX-License-Identifier: MIT
//
// Minimal RAII wrappers for CUDA resources (internal):
//   * DeviceGuard     — scoped cudaSetDevice with restore.
//   * DeviceBuffer<T> — owning, move-only device allocation bound to one device.
//   * CudaStream      — owning non-blocking stream.
//   * CudaEvent       — owning event for timing.
//
// Ownership rules:
//   * A DeviceBuffer owns exactly one cudaMalloc allocation on `device()`.
//     It is freed in the destructor (errors there are swallowed, because
//     destructors must not throw; a failed cudaFree indicates a corrupted
//     context that the next checked call will report).
//   * Moving transfers ownership; the moved-from buffer is empty.
//   * Copies are deleted to make every device allocation explicit.
//
// This is intentionally NOT a memory pool or allocator; the hierarchical
// memory manager (pools, pinned host staging, NVMe tiers) is Phase 3.
//
// STATUS: correctness-validated on NVIDIA V100 (sm_70) and H100 (sm_90), PACE ICE,
// 2026-12-12. Performance not yet characterised. See docs/DEVELOPMENT_STATUS.md.
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <string>
#include <type_traits>
#include <utility>

#include "cuda/cuda_check.hpp"
#include "warpindex/error.hpp"

namespace warpindex::cuda {

/// Makes `device` current for the guard's lifetime, then restores the
/// previously current device.
class DeviceGuard {
 public:
  explicit DeviceGuard(int device) {
    WARPINDEX_CUDA_CHECK(cudaGetDevice(&previous_));
    if (previous_ != device) WARPINDEX_CUDA_CHECK(cudaSetDevice(device));
    switched_ = previous_ != device;
  }
  ~DeviceGuard() {
    if (switched_) (void)cudaSetDevice(previous_);
  }
  DeviceGuard(const DeviceGuard&) = delete;
  DeviceGuard& operator=(const DeviceGuard&) = delete;

 private:
  int previous_ = 0;
  bool switched_ = false;
};

template <typename T>
class DeviceBuffer {
  static_assert(std::is_trivially_copyable<T>::value, "DeviceBuffer requires trivially copyable T");

 public:
  DeviceBuffer() noexcept = default;

  /// Allocates `count` elements (uninitialised) on `device`. count == 0
  /// allocates nothing.
  DeviceBuffer(std::size_t count, int device) : device_(device) {
    if (count == 0) return;
    DeviceGuard guard(device_);
    void* p = nullptr;
    const cudaError_t st = cudaMalloc(&p, count * sizeof(T));
    if (st != cudaSuccess) {
      (void)cudaGetLastError();
      throw CudaError("cudaMalloc of " + std::to_string(count * sizeof(T)) + " bytes on device " +
                      std::to_string(device_) + " failed: " + cudaGetErrorString(st));
    }
    data_ = static_cast<T*>(p);
    size_ = count;
  }

  ~DeviceBuffer() { release(); }

  DeviceBuffer(DeviceBuffer&& o) noexcept
      : data_(std::exchange(o.data_, nullptr)), size_(std::exchange(o.size_, 0)), device_(o.device_) {}

  DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
    if (this != &o) {
      release();
      data_ = std::exchange(o.data_, nullptr);
      size_ = std::exchange(o.size_, 0);
      device_ = o.device_;
    }
    return *this;
  }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  T* data() noexcept { return data_; }
  const T* data() const noexcept { return data_; }
  std::size_t size() const noexcept { return size_; }
  std::size_t bytes() const noexcept { return size_ * sizeof(T); }
  bool empty() const noexcept { return size_ == 0; }
  int device() const noexcept { return device_; }

  /// Copies `count` elements from host `src` into this buffer at element
  /// `offset`. With a null stream the copy is synchronous (cudaMemcpy);
  /// otherwise it is enqueued on `stream` and `src` must stay valid until the
  /// stream reaches the copy. Pageable host memory makes "async" copies
  /// partially synchronous; pinned staging is a Phase 3 feature.
  void copy_from_host(const T* src, std::size_t count, std::size_t offset = 0,
                      cudaStream_t stream = nullptr) {
    check_range(offset, count, "copy_from_host");
    if (count == 0) return;
    DeviceGuard guard(device_);
    if (stream == nullptr) {
      WARPINDEX_CUDA_CHECK(cudaMemcpy(data_ + offset, src, count * sizeof(T), cudaMemcpyHostToDevice));
    } else {
      WARPINDEX_CUDA_CHECK(
          cudaMemcpyAsync(data_ + offset, src, count * sizeof(T), cudaMemcpyHostToDevice, stream));
    }
  }

  /// Copies `count` elements starting at element `offset` into host `dst`.
  /// Same stream semantics as copy_from_host.
  void copy_to_host(T* dst, std::size_t count, std::size_t offset = 0, cudaStream_t stream = nullptr) const {
    check_range(offset, count, "copy_to_host");
    if (count == 0) return;
    DeviceGuard guard(device_);
    if (stream == nullptr) {
      WARPINDEX_CUDA_CHECK(cudaMemcpy(dst, data_ + offset, count * sizeof(T), cudaMemcpyDeviceToHost));
    } else {
      WARPINDEX_CUDA_CHECK(
          cudaMemcpyAsync(dst, data_ + offset, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
    }
  }

  /// Device-to-device copy of `count` elements from `src` (same device).
  void copy_from_device(const DeviceBuffer& src, std::size_t count, std::size_t dst_offset = 0,
                        std::size_t src_offset = 0, cudaStream_t stream = nullptr) {
    check_range(dst_offset, count, "copy_from_device (dst)");
    src.check_range(src_offset, count, "copy_from_device (src)");
    if (count == 0) return;
    DeviceGuard guard(device_);
    WARPINDEX_CUDA_CHECK(cudaMemcpyAsync(data_ + dst_offset, src.data_ + src_offset, count * sizeof(T),
                                         cudaMemcpyDeviceToDevice, stream));
    if (stream == nullptr) WARPINDEX_CUDA_CHECK(cudaStreamSynchronize(nullptr));
  }

  /// Frees the allocation (idempotent).
  void release() noexcept {
    if (data_ != nullptr) {
      int prev = 0;
      const bool have_prev = cudaGetDevice(&prev) == cudaSuccess;
      if (have_prev && prev != device_) (void)cudaSetDevice(device_);
      (void)cudaFree(data_);
      if (have_prev && prev != device_) (void)cudaSetDevice(prev);
      data_ = nullptr;
      size_ = 0;
    }
  }

 private:
  void check_range(std::size_t offset, std::size_t count, const char* what) const {
    if (offset > size_ || count > size_ - offset) {
      throw InvalidArgument(std::string("DeviceBuffer::") + what + ": range [" + std::to_string(offset) +
                            ", " + std::to_string(offset + count) + ") exceeds buffer size " +
                            std::to_string(size_));
    }
  }

  T* data_ = nullptr;
  std::size_t size_ = 0;
  int device_ = 0;
};

/// Owning non-blocking CUDA stream on a fixed device.
class CudaStream {
 public:
  explicit CudaStream(int device) : device_(device) {
    DeviceGuard guard(device_);
    WARPINDEX_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
  }
  ~CudaStream() {
    if (stream_ != nullptr) {
      int prev = 0;
      const bool have_prev = cudaGetDevice(&prev) == cudaSuccess;
      if (have_prev && prev != device_) (void)cudaSetDevice(device_);
      (void)cudaStreamDestroy(stream_);
      if (have_prev && prev != device_) (void)cudaSetDevice(prev);
    }
  }
  CudaStream(const CudaStream&) = delete;
  CudaStream& operator=(const CudaStream&) = delete;
  CudaStream(CudaStream&& o) noexcept : stream_(std::exchange(o.stream_, nullptr)), device_(o.device_) {}
  CudaStream& operator=(CudaStream&&) = delete;

  cudaStream_t get() const noexcept { return stream_; }
  void synchronize() const { WARPINDEX_CUDA_CHECK(cudaStreamSynchronize(stream_)); }

 private:
  cudaStream_t stream_ = nullptr;
  int device_ = 0;
};

/// Owning CUDA event (timing enabled).
class CudaEvent {
 public:
  CudaEvent() { WARPINDEX_CUDA_CHECK(cudaEventCreate(&event_)); }
  ~CudaEvent() {
    if (event_ != nullptr) (void)cudaEventDestroy(event_);
  }
  CudaEvent(const CudaEvent&) = delete;
  CudaEvent& operator=(const CudaEvent&) = delete;

  void record(cudaStream_t stream) { WARPINDEX_CUDA_CHECK(cudaEventRecord(event_, stream)); }
  cudaEvent_t get() const noexcept { return event_; }

  /// Milliseconds between `start` and `stop` (both must have completed).
  static float elapsed_ms(const CudaEvent& start, const CudaEvent& stop) {
    float ms = 0.0f;
    WARPINDEX_CUDA_CHECK(cudaEventElapsedTime(&ms, start.event_, stop.event_));
    return ms;
  }

 private:
  cudaEvent_t event_ = nullptr;
};

/// Grow-only reuse of a scratch buffer kept by an index across searches: returns
/// `cached`, reallocated (old memory freed first) only when it holds fewer than
/// `count` elements. Avoids a cudaMalloc/cudaFree pair per search; cudaFree
/// synchronises the device, which dominated small-batch latency.
template <typename T>
DeviceBuffer<T>& reuse_buffer(DeviceBuffer<T>& cached, std::size_t count, int device) {
  if (cached.size() < count) {
    cached = DeviceBuffer<T>();
    cached = DeviceBuffer<T>(count, device);
  }
  return cached;
}

}  // namespace warpindex::cuda
