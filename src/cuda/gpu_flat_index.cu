// SPDX-License-Identifier: MIT
//
// GPU-resident exact flat index.
//
// STATUS: correctness-validated on NVIDIA V100 (sm_70) and H100 (sm_90), PACE ICE,
// 2026-12-12. Performance not yet characterised. See docs/DEVELOPMENT_STATUS.md.
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <mutex>
#include <numeric>
#include <string>
#include <vector>

#include "cuda/cuda_check.hpp"
#include "cuda/device_buffer.hpp"
#include "cuda/distance_kernels.cuh"
#include "cuda/fused_topk.cuh"
#include "cuda/gpu_flat_index.hpp"
#include "cuda/topk.cuh"
#include "index/labels.hpp"
#include "index/validation.hpp"
#include "warpindex/error.hpp"
#include "warpindex/vector_store.hpp"

namespace warpindex::cuda {

namespace {
constexpr std::size_t kMaxQueryTile = 65535;  // grid.y limit of the score kernels
constexpr std::size_t kMaxRows = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
constexpr std::size_t kMinCapacityRows = 1024;

int checked_device_count() {
  int count = 0;
  const cudaError_t st = cudaGetDeviceCount(&count);
  if (st != cudaSuccess) {
    (void)cudaGetLastError();
    throw CudaError(std::string("no usable CUDA device: cudaGetDeviceCount failed with ") +
                    cudaGetErrorName(st) + " (" + cudaGetErrorString(st) + ")");
  }
  return count;
}
}  // namespace

// Owns a cuBLAS handle (created on first GEMM search).
class BlasHandle {
 public:
  BlasHandle() = default;
  BlasHandle(const BlasHandle&) = delete;
  BlasHandle& operator=(const BlasHandle&) = delete;
  ~BlasHandle() {
    if (h_ != nullptr) cublasDestroy(h_);
  }
  cublasHandle_t get() {
    if (h_ == nullptr && cublasCreate(&h_) != CUBLAS_STATUS_SUCCESS) {
      h_ = nullptr;
      throw CudaError("cublasCreate failed");
    }
    return h_;
  }

 private:
  cublasHandle_t h_ = nullptr;
};

void check_blas(cublasStatus_t st, const char* what) {
  if (st != CUBLAS_STATUS_SUCCESS)
    throw CudaError(std::string(what) + " failed (cuBLAS status " + std::to_string(static_cast<int>(st)) +
                    ")");
}

struct GpuFlatIndex::Impl {
  // Search scratch kept across calls (grow-only, see reuse_buffer); searches
  // hold ws_mutex, so concurrent searches on one index serialise (they share
  // one stream anyway).
  struct Workspace {
    DeviceBuffer<float> d_queries;
    DeviceBuffer<float> d_qnorms;
    DeviceBuffer<float> d_dot;
    DeviceBuffer<float> d_scores;
    DeviceBuffer<float> d_out_scores;
    DeviceBuffer<idx_t> d_out_ids;
    DeviceBuffer<float> d_sorted;
    DeviceBuffer<std::int32_t> d_ranks_in;
    DeviceBuffer<std::int32_t> d_ranks_out;
    DeviceBuffer<int> d_offsets;
    DeviceBuffer<unsigned char> d_temp;
    DeviceBuffer<float> d_cand_keys_a;
    DeviceBuffer<float> d_cand_keys_b;
    DeviceBuffer<std::int32_t> d_cand_ranks_a;
    DeviceBuffer<std::int32_t> d_cand_ranks_b;
    DeviceBuffer<std::uint32_t> d_thr;  // per-query bounds for pruned selection
  } ws;
  std::mutex ws_mutex;

  explicit Impl(const IndexConfig& c) : config(c), dev(c.device.ordinal), stream(c.device.ordinal) {
    launch.block_size = c.cuda_block_size;
  }

  IndexConfig config;
  int dev;
  CudaStream stream;
  DistanceLaunchConfig launch;

  IdRegistry registry;  // host-side IDs, insertion order
  std::size_t capacity_rows = 0;
  DeviceBuffer<float> base;                // capacity_rows x d, insertion order
  DeviceBuffer<float> norms;               // capacity_rows (cosine only)
  DeviceBuffer<std::int32_t> rank_to_row;  // n, ascending-ID order -> row
  DeviceBuffer<idx_t> ids_by_rank;         // n, ascending IDs
  // Phase 6: labels/tombstones (host, insertion order) and their rank-order
  // device copy, re-uploaded lazily after a change.
  ::warpindex::detail::LabelTable labels;
  std::vector<std::int32_t> h_rank_to_row;
  DeviceBuffer<std::int32_t> rank_labels;
  bool labels_dirty = true;
  void upload_labels();
  // Phase 11 GEMM scoring: row norms (insertion order) for L2, rebuilt lazily;
  // rank_identity means rank == row, so the GEMM can write scores in place.
  BlasHandle blas;
  DeviceBuffer<float> gemm_norms;
  bool gemm_norms_dirty = true;
  bool rank_identity = false;
  bool gemm() const noexcept {
    return config.distance_kernel == DistanceKernel::kGemm ||
           config.distance_kernel == DistanceKernel::kGemmTf32;
  }

  std::size_t n() const noexcept { return registry.size(); }
  std::size_t d() const noexcept { return config.dimension; }
  bool cosine() const noexcept { return config.metric == Metric::kCosine; }

  void add_rows(MatrixView v, const std::vector<idx_t>& new_ids);
  enum class Path { kSort, kBitonic, kFused };
  std::size_t plan_tile(std::size_t nq, std::size_t k, Path path) const;
  // Resolves the configured algorithm for this k (see TopKAlgorithm docs).
  // nq: queries in the search call (0 = unknown, e.g. planning queries).
  Path path_for(std::size_t k, std::size_t nq = 0) const noexcept {
    const TopKAlgorithm alg = config.topk_algorithm;
    const auto kk = static_cast<std::int64_t>(k);
    if (alg == TopKAlgorithm::kSort) return Path::kSort;
    // kAuto = bitonic with the running bound (pruned) for k <= 512, sort
    // beyond. Campaign 4 (H100) had auto pick the fused kernel from 128 queries
    // per call (4-6% faster than unpruned bitonic); campaign 6 (A100) measured
    // pruned selection about 5x faster than both, and the fused kernel runs one
    // block per 32 queries, which leaves most SMs idle for small n (e.g. the
    // IVF coarse search over 4096 centroids). Fused is now explicit-only.
    (void)nq;
    const bool fusable = config.distance_kernel == DistanceKernel::kTiled && fused_topk_supported(kk);
    if (fusable && alg == TopKAlgorithm::kFused) return Path::kFused;
    return bitonic_topk_supported(kk) ? Path::kBitonic : Path::kSort;
  }
};

// Appends rows. All device work targets fresh buffers or unused capacity, so
// if anything throws, the committed state (registry, rank map) is unchanged.
void GpuFlatIndex::Impl::add_rows(MatrixView v, const std::vector<idx_t>& new_ids) {
  if (v.rows == 0) return;
  const std::size_t old_n = n();
  const std::size_t new_n = old_n + v.rows;
  if (new_n > kMaxRows) {
    throw ResourceLimitExceeded("GPU flat index supports at most 2^31-1 vectors in Phase 0");
  }
  DeviceGuard guard(dev);
  cudaStream_t s = stream.get();

  // 1. Ensure capacity (geometric growth, 1.5x) without touching live buffers.
  DeviceBuffer<float> grown_base, grown_norms;
  std::size_t new_capacity = capacity_rows;
  if (new_n > capacity_rows) {
    new_capacity = std::max({new_n, capacity_rows + capacity_rows / 2, kMinCapacityRows});
    ::warpindex::detail::validate_shape_overflow(new_capacity, d(), "device storage");
    grown_base = DeviceBuffer<float>(new_capacity * d(), dev);
    grown_base.copy_from_device(base, old_n * d(), 0, 0, s);
    if (cosine()) {
      grown_norms = DeviceBuffer<float>(new_capacity, dev);
      grown_norms.copy_from_device(norms, old_n, 0, 0, s);
    }
  }
  DeviceBuffer<float>& dst_base = grown_base.empty() ? base : grown_base;
  DeviceBuffer<float>& dst_norms = grown_norms.empty() ? norms : grown_norms;

  // 2. Upload new rows into the unused tail.
  dst_base.copy_from_host(v.data, v.rows * d(), old_n * d(), s);
  if (cosine()) {
    launch_row_norms(dst_base.data() + old_n * d(), static_cast<std::int64_t>(v.rows),
                     static_cast<std::int64_t>(d()), dst_norms.data() + old_n, launch, s);
  }

  // 3. Rebuild the ascending-ID rank map on the host (O(n log n)) and upload.
  std::vector<idx_t> all_ids(registry.ids());
  all_ids.insert(all_ids.end(), new_ids.begin(), new_ids.end());
  std::vector<std::int32_t> order(new_n);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(),
            [&all_ids](std::int32_t a, std::int32_t b) { return all_ids[a] < all_ids[b]; });
  std::vector<idx_t> sorted_ids(new_n);
  for (std::size_t r = 0; r < new_n; ++r) sorted_ids[r] = all_ids[order[r]];

  DeviceBuffer<std::int32_t> new_rank_to_row(new_n, dev);
  DeviceBuffer<idx_t> new_ids_by_rank(new_n, dev);
  new_rank_to_row.copy_from_host(order.data(), new_n, 0, s);
  new_ids_by_rank.copy_from_host(sorted_ids.data(), new_n, 0, s);
  stream.synchronize();  // host vectors above must outlive the async copies

  // 4. Commit (no CUDA calls below; only moves and host bookkeeping).
  if (!grown_base.empty()) {
    base = std::move(grown_base);
    if (cosine()) norms = std::move(grown_norms);
    capacity_rows = new_capacity;
  }
  rank_to_row = std::move(new_rank_to_row);
  ids_by_rank = std::move(new_ids_by_rank);
  registry.commit(new_ids);
  labels.append(new_ids);
  h_rank_to_row = std::move(order);
  labels_dirty = true;
  gemm_norms_dirty = true;
  rank_identity = true;
  for (std::size_t r = 0; r < h_rank_to_row.size(); ++r) {
    if (h_rank_to_row[r] != static_cast<std::int32_t>(r)) {
      rank_identity = false;
      break;
    }
  }
}

void GpuFlatIndex::Impl::upload_labels() {
  if (!labels_dirty) return;
  const std::size_t nn = n();
  std::vector<std::int32_t> by_rank(nn);
  for (std::size_t r = 0; r < nn; ++r) by_rank[r] = labels.label(static_cast<std::size_t>(h_rank_to_row[r]));
  DeviceBuffer<std::int32_t> buf(nn, dev);
  buf.copy_from_host(by_rank.data(), nn, 0, stream.get());
  stream.synchronize();
  rank_labels = std::move(buf);
  labels_dirty = false;
}

std::size_t GpuFlatIndex::Impl::plan_tile(std::size_t nq, std::size_t k, Path path) const {
  const std::size_t nn = n();
  if (nq == 0) return 0;
  if (nn == 0) return std::min(nq, kMaxQueryTile);
  const std::size_t budget = config.max_workspace_bytes;
  if (path != Path::kSort) {
    // Bitonic path: scores (4n) + two candidate buffers of (key, rank) pairs
    // (2 * 8 * candidates) + query (4d) + query norm (4) + results (12k).
    // Fused path: the same without the score row.
    const std::size_t cand = static_cast<std::size_t>(
        bitonic_candidates(static_cast<std::int64_t>(nn), static_cast<std::int64_t>(k)));
    const std::size_t score_row = path == Path::kFused ? 0 : (gemm() && !rank_identity ? 8 : 4) * nn;
    const std::size_t per_row_b = score_row + 16 * cand + 4 * d() + 4 + 12 * k;
    const std::size_t tile_b = std::min({nq, kMaxQueryTile, budget / per_row_b});
    if (tile_b > 0) return tile_b;
    throw ResourceLimitExceeded("GPU flat search: one query needs about " + std::to_string(per_row_b) +
                                " bytes of workspace for " + std::to_string(nn) +
                                " vectors, but max_workspace_bytes is " + std::to_string(budget) +
                                ". Raise IndexConfig::max_workspace_bytes.");
  }
  // Bytes per query row, excluding CUB temp storage:
  //   scores + sorted scores + ranks in + ranks out (4 * 4n), query (4d),
  //   query norm (4), segment offset (4), results (4k + 8k).
  const std::size_t per_row = 16 * nn + 4 * d() + 8 + 12 * k;
  std::size_t tile = std::min(
      {nq, kMaxQueryTile, static_cast<std::size_t>(std::numeric_limits<int>::max()) / nn, budget / per_row});
  while (tile > 0) {
    const std::size_t temp = topk_temp_bytes(config.metric, static_cast<std::int64_t>(tile),
                                             static_cast<std::int64_t>(nn), stream.get());
    if (tile * per_row + 4 + temp <= budget) return tile;
    tile /= 2;
  }
  throw ResourceLimitExceeded(
      "GPU flat search: one query needs about " + std::to_string(per_row) + " bytes of workspace for " +
      std::to_string(nn) +
      " vectors (plus sort scratch), but "
      "max_workspace_bytes is " +
      std::to_string(budget) +
      ". Raise IndexConfig::max_workspace_bytes; the Phase 0 GPU path materialises a full "
      "score row per query (fused Top-K that avoids this is planned for Phase 1).");
}

// ----------------------------------------------------------------------------

GpuFlatIndex::GpuFlatIndex(const IndexConfig& config) {
  config.validate();
  if (config.device.type != DeviceType::kCuda) {
    throw InvalidArgument("GpuFlatIndex requires a CUDA device (got '" + config.device.to_string() + "')");
  }
  const int count = checked_device_count();
  if (config.device.ordinal >= count) {
    throw InvalidArgument("CUDA device " + std::to_string(config.device.ordinal) + " requested but only " +
                          std::to_string(count) +
                          " device(s) are visible (check CUDA_VISIBLE_DEVICES / your job's GPU allocation)");
  }
  impl_ = std::make_unique<Impl>(config);
}

GpuFlatIndex::~GpuFlatIndex() = default;

std::size_t GpuFlatIndex::dimension() const noexcept {
  return impl_->d();
}
Metric GpuFlatIndex::metric() const noexcept {
  return impl_->config.metric;
}
Device GpuFlatIndex::device() const noexcept {
  return impl_->config.device;
}
std::size_t GpuFlatIndex::size() const noexcept {
  return impl_->labels.live();
}

void GpuFlatIndex::set_labels(IdView ids, const std::int32_t* labels) {
  impl_->labels.set(ids, labels);
  impl_->labels_dirty = true;
}

std::size_t GpuFlatIndex::remove_ids(IdView ids) {
  const std::size_t removed = impl_->labels.remove(ids).size();
  if (removed) impl_->labels_dirty = true;
  return removed;
}

void GpuFlatIndex::export_rows(std::vector<float>& vectors, std::vector<idx_t>& ids,
                               std::vector<std::int32_t>& labels) const {
  Impl& im = *impl_;
  const std::size_t nn = im.n(), d = im.d();
  std::vector<float> all(nn * d);
  if (nn) {
    DeviceGuard guard(im.dev);
    im.base.copy_to_host(all.data(), nn * d, 0, im.stream.get());
    im.stream.synchronize();
  }
  vectors.clear();
  ids.clear();
  labels.clear();
  for (std::size_t r = 0; r < nn; ++r) {
    if (im.labels.label(r) == kDeletedLabel) continue;
    vectors.insert(vectors.end(), all.begin() + static_cast<std::ptrdiff_t>(r * d),
                   all.begin() + static_cast<std::ptrdiff_t>((r + 1) * d));
    ids.push_back(im.registry.ids()[r]);
    labels.push_back(im.labels.label(r));
  }
}

void GpuFlatIndex::add(MatrixView vectors) {
  ::warpindex::detail::validate_matrix(vectors, dimension(), "vectors");
  impl_->add_rows(vectors, impl_->registry.prepare_auto(vectors.rows));
}

void GpuFlatIndex::add_with_ids(MatrixView vectors, IdView ids) {
  ::warpindex::detail::validate_matrix(vectors, dimension(), "vectors");
  ::warpindex::detail::validate_id_view(ids, vectors.rows);
  impl_->add_rows(vectors, impl_->registry.prepare_explicit(ids));
}

void GpuFlatIndex::reset() {
  DeviceGuard guard(impl_->dev);
  impl_->stream.synchronize();
  impl_->base.release();
  impl_->norms.release();
  impl_->rank_to_row.release();
  impl_->ids_by_rank.release();
  impl_->capacity_rows = 0;
  impl_->registry.clear();
  impl_->labels.clear();
  impl_->h_rank_to_row.clear();
  impl_->rank_labels.release();
  impl_->labels_dirty = true;
  impl_->gemm_norms.release();
  impl_->gemm_norms_dirty = true;
  impl_->rank_identity = false;
}

std::size_t GpuFlatIndex::plan_query_tile(std::size_t num_queries, std::size_t k) const {
  DeviceGuard guard(impl_->dev);
  return impl_->plan_tile(num_queries, k, impl_->path_for(k));
}

SearchResult GpuFlatIndex::search(MatrixView queries, const SearchParams& params) const {
  ::warpindex::detail::validate_k(params.k);
  ::warpindex::detail::validate_matrix(queries, dimension(), "queries");
  Impl& im = *impl_;
  std::lock_guard<std::mutex> ws_lock(im.ws_mutex);
  const Metric metric = im.config.metric;
  const std::size_t nq = queries.rows;
  const std::size_t k = static_cast<std::size_t>(params.k);
  const std::size_t n = im.n();
  const std::size_t d = im.d();

  SearchResult result;
  result.num_queries = nq;
  result.k = k;
  ::warpindex::detail::validate_shape_overflow(nq, k, "result");
  result.scores.assign(nq * k, worst_score(metric));
  result.ids.assign(nq * k, kInvalidId);
  if (nq == 0 || n == 0 || params.label_mask == 0) return result;  // nothing can match: all padded

  DeviceGuard guard(im.dev);
  cudaStream_t s = im.stream.get();
  // Phase 6: filtering needs the score row, so the fused path falls back to bitonic.
  const bool filtered = !im.labels.unfiltered(params.label_mask);
  if (filtered) im.upload_labels();
  Impl::Path path = im.path_for(k, nq);
  if (filtered && path == Impl::Path::kFused) path = Impl::Path::kBitonic;
  const std::size_t tile = im.plan_tile(nq, k, path);

  // Workspace sized for the largest tile; freed when this call returns.
  DeviceBuffer<float>& d_queries = reuse_buffer(im.ws.d_queries, tile * d, im.dev);
  const bool gemm = im.gemm() && path != Impl::Path::kFused;
  DeviceBuffer<float>& d_qnorms =
      reuse_buffer(im.ws.d_qnorms, im.cosine() || (gemm && metric == Metric::kL2) ? tile : 0, im.dev);
  DeviceBuffer<float>& d_dot = reuse_buffer(im.ws.d_dot, gemm && !im.rank_identity ? tile * n : 0, im.dev);
  if (gemm && metric == Metric::kL2 && im.gemm_norms_dirty) {
    im.gemm_norms = DeviceBuffer<float>(n, im.dev);
    launch_row_norms(im.base.data(), static_cast<std::int64_t>(n), static_cast<std::int64_t>(d),
                     im.gemm_norms.data(), im.launch, s);
    im.gemm_norms_dirty = false;
  }
  const bool bitonic = path != Impl::Path::kSort;  // bitonic or fused
  const bool fused = path == Impl::Path::kFused;
  DeviceBuffer<float>& d_scores = reuse_buffer(im.ws.d_scores, fused ? 0 : tile * n, im.dev);
  DeviceBuffer<float>& d_out_scores = reuse_buffer(im.ws.d_out_scores, tile * k, im.dev);
  DeviceBuffer<idx_t>& d_out_ids = reuse_buffer(im.ws.d_out_ids, tile * k, im.dev);
  // Sort path (Phase 0): sorted copy, ranks in/out, segment offsets, CUB temp.
  DeviceBuffer<float>& d_sorted = reuse_buffer(im.ws.d_sorted, bitonic ? 0 : tile * n, im.dev);
  DeviceBuffer<std::int32_t>& d_ranks_in = reuse_buffer(im.ws.d_ranks_in, bitonic ? 0 : tile * n, im.dev);
  DeviceBuffer<std::int32_t>& d_ranks_out = reuse_buffer(im.ws.d_ranks_out, bitonic ? 0 : tile * n, im.dev);
  DeviceBuffer<int>& d_offsets = reuse_buffer(im.ws.d_offsets, bitonic ? 0 : tile + 1, im.dev);
  const std::size_t temp_bytes =
      bitonic ? 0 : topk_temp_bytes(metric, static_cast<std::int64_t>(tile), static_cast<std::int64_t>(n), s);
  DeviceBuffer<unsigned char>& d_temp =
      reuse_buffer(im.ws.d_temp, bitonic ? 0 : std::max<std::size_t>(temp_bytes, 1), im.dev);
  // Bitonic path (Phase 1 step 2): two ping-pong candidate buffers.
  const std::size_t cand = bitonic ? tile * static_cast<std::size_t>(bitonic_candidates(
                                                static_cast<std::int64_t>(n), static_cast<std::int64_t>(k)))
                                   : 0;
  DeviceBuffer<float>& d_cand_keys_a = reuse_buffer(im.ws.d_cand_keys_a, cand, im.dev);
  DeviceBuffer<float>& d_cand_keys_b = reuse_buffer(im.ws.d_cand_keys_b, cand, im.dev);
  DeviceBuffer<std::int32_t>& d_cand_ranks_a = reuse_buffer(im.ws.d_cand_ranks_a, cand, im.dev);
  DeviceBuffer<std::int32_t>& d_cand_ranks_b = reuse_buffer(im.ws.d_cand_ranks_b, cand, im.dev);

  const bool timed = params.collect_timings;
  CudaEvent e0, e1, e2, e3, e4;
  if (timed) result.timings = SearchTimings{0.0, 0.0, 0.0, 0.0, 0};

  for (std::size_t q0 = 0; q0 < nq; q0 += tile) {
    const std::size_t rows = std::min(tile, nq - q0);
    if (timed) e0.record(s);
    d_queries.copy_from_host(queries.row(q0), rows * d, 0, s);
    if (timed) e1.record(s);

    if (im.cosine() || (gemm && metric == Metric::kL2)) {
      launch_row_norms(d_queries.data(), static_cast<std::int64_t>(rows), static_cast<std::int64_t>(d),
                       d_qnorms.data(), im.launch, s);
    }
    FlatScoreArgs args;
    args.base = im.base.data();
    args.rank_to_row = im.rank_to_row.data();
    args.base_norms = im.cosine() ? im.norms.data() : nullptr;
    args.queries = d_queries.data();
    args.query_norms = im.cosine() ? d_qnorms.data() : nullptr;
    args.out = d_scores.data();
    args.n = static_cast<std::int64_t>(n);
    args.nq = static_cast<std::int64_t>(rows);
    args.d = static_cast<std::int64_t>(d);
    const std::int64_t cand_stride =
        bitonic_candidates(static_cast<std::int64_t>(n), static_cast<std::int64_t>(k));
    if (fused) {
      // Scoring + first selection pass in one kernel; candidates land in buffer A.
      launch_fused_scores_topk(metric, args, static_cast<std::int64_t>(k), d_cand_keys_a.data(),
                               d_cand_ranks_a.data(), cand_stride, s);
    } else if (gemm) {
      // dot (row order) = base (n x d, row-major) . queries^T, as one column-major
      // n x rows GEMM: C = op(A) B with A = base viewed d x n (transposed).
      cublasHandle_t h = im.blas.get();
      check_blas(cublasSetStream(h, s), "cublasSetStream");
      check_blas(cublasSetMathMode(h, im.config.distance_kernel == DistanceKernel::kGemmTf32
                                          ? CUBLAS_TF32_TENSOR_OP_MATH
                                          : CUBLAS_DEFAULT_MATH),
                 "cublasSetMathMode");
      float* dot = im.rank_identity ? d_scores.data() : d_dot.data();
      const float one = 1.0f, zero = 0.0f;
      check_blas(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(n), static_cast<int>(rows),
                             static_cast<int>(d), &one, im.base.data(), static_cast<int>(d), d_queries.data(),
                             static_cast<int>(d), &zero, dot, static_cast<int>(n)),
                 "cublasSgemm");
      const float* xn =
          metric == Metric::kL2 ? im.gemm_norms.data() : (im.cosine() ? im.norms.data() : nullptr);
      launch_gemm_epilogue(metric, dot, d_scores.data(), im.rank_identity ? nullptr : im.rank_to_row.data(),
                           metric == Metric::kInnerProduct ? nullptr : d_qnorms.data(), xn,
                           static_cast<std::int64_t>(rows), static_cast<std::int64_t>(n), s);
    } else if (im.config.distance_kernel == DistanceKernel::kTiled) {
      launch_flat_scores_tiled(metric, args, s);
    } else {
      launch_flat_scores(metric, args, im.launch, s);
    }
    if (filtered) {
      launch_mask_scores(metric, d_scores.data(), im.rank_labels.data(), params.label_mask,
                         static_cast<std::int64_t>(rows), static_cast<std::int64_t>(n), s);
    }
    if (timed) e2.record(s);

    if (fused) {
      bitonic_reduce_and_gather(metric, d_cand_keys_a.data(), d_cand_ranks_a.data(), cand_stride, cand_stride,
                                static_cast<std::int64_t>(rows), static_cast<std::int64_t>(k),
                                im.ids_by_rank.data(), d_cand_keys_a.data(), d_cand_ranks_a.data(),
                                d_cand_keys_b.data(), d_cand_ranks_b.data(), d_out_scores.data(),
                                d_out_ids.data(), s);
    } else if (bitonic) {
      // Pruned selection unless "bitonic" was requested explicitly (the
      // pre-Phase-11 path, kept for comparison); both give identical results.
      std::uint32_t* thr = im.config.topk_algorithm == TopKAlgorithm::kBitonic
                               ? nullptr
                               : reuse_buffer(im.ws.d_thr, tile, im.dev).data();
      topk_select_bitonic(metric, d_scores.data(), static_cast<std::int64_t>(rows),
                          static_cast<std::int64_t>(n), static_cast<std::int64_t>(k), im.ids_by_rank.data(),
                          d_cand_keys_a.data(), d_cand_ranks_a.data(), d_cand_keys_b.data(),
                          d_cand_ranks_b.data(), d_out_scores.data(), d_out_ids.data(), s, thr);
    } else {
      TopKWorkspace ws;
      ws.keys_out = d_sorted.data();
      ws.ranks_in = d_ranks_in.data();
      ws.ranks_out = d_ranks_out.data();
      ws.segment_offsets = d_offsets.data();
      ws.temp = d_temp.data();
      ws.temp_bytes = d_temp.size();
      // CUB temp storage never grows for fewer items, but verify rather than assume.
      if (rows != tile) {
        const std::size_t need =
            topk_temp_bytes(metric, static_cast<std::int64_t>(rows), static_cast<std::int64_t>(n), s);
        if (need > ws.temp_bytes) {
          d_temp = DeviceBuffer<unsigned char>(need, im.dev);
          ws.temp = d_temp.data();
          ws.temp_bytes = need;
        }
      }
      topk_select(metric, d_scores.data(), static_cast<std::int64_t>(rows), static_cast<std::int64_t>(n),
                  static_cast<std::int64_t>(k), im.ids_by_rank.data(), ws, d_out_scores.data(),
                  d_out_ids.data(), im.launch.block_size, s);
    }
    if (timed) e3.record(s);

    d_out_scores.copy_to_host(result.scores.data() + q0 * k, rows * k, 0, s);
    d_out_ids.copy_to_host(result.ids.data() + q0 * k, rows * k, 0, s);
    if (timed) {
      e4.record(s);
      im.stream.synchronize();
      result.timings.h2d_ms += CudaEvent::elapsed_ms(e0, e1);
      result.timings.distance_ms += CudaEvent::elapsed_ms(e1, e2);
      result.timings.topk_ms += CudaEvent::elapsed_ms(e2, e3);
      result.timings.d2h_ms += CudaEvent::elapsed_ms(e3, e4);
      result.timings.num_tiles += 1;
    }
  }
  im.stream.synchronize();  // results are in pageable host memory owned by `result`
  if (filtered) {
    // Masked rows carry the worst score: anything with it is padding, not a match.
    const float worst = worst_score(metric);
    for (std::size_t i = 0; i < result.ids.size(); ++i) {
      if (result.scores[i] == worst) result.ids[i] = kInvalidId;
    }
  }
  return result;
}

IndexStats GpuFlatIndex::stats() const {
  IndexStats s;
  s.ntotal = size();
  s.dimension = dimension();
  s.metric = metric();
  s.device = device();
  s.host_bytes =
      impl_->registry.memory_bytes() + impl_->labels.memory_bytes() + 4 * impl_->h_rank_to_row.size();
  s.device_bytes = impl_->base.bytes() + impl_->norms.bytes() + impl_->rank_to_row.bytes() +
                   impl_->ids_by_rank.bytes() + impl_->rank_labels.bytes();
  return s;
}

}  // namespace warpindex::cuda
