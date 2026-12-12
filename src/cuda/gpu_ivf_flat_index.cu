// SPDX-License-Identifier: MIT
//
// GPU IVF-Flat index. See gpu_ivf_flat_index.hpp for the design.
//
// STATUS: Phase 2 work in progress. Compiles in CI; GPU correctness pending.
#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include "cuda/cuda_check.hpp"
#include "cuda/device_buffer.hpp"
#include "cuda/distance_kernels.cuh"
#include "cuda/gpu_flat_index.hpp"
#include "cuda/gpu_ivf_flat_index.hpp"
#include "cuda/topk.cuh"
#include "index/kmeans.hpp"
#include "index/validation.hpp"
#include "warpindex/error.hpp"
#include "warpindex/vector_store.hpp"

namespace warpindex::cuda {

namespace {

constexpr int kScanThreads = 256;
constexpr int kScanWarps = kScanThreads / 32;
constexpr std::size_t kAssignBatch = 65536;
constexpr std::int32_t kScanNoRank = std::numeric_limits<std::int32_t>::max();

// grid = (nprobe, rows); block = 256 threads = 8 warps.
template <Metric M>
__global__ void __launch_bounds__(kScanThreads)
    ivf_scan_kernel(const float* __restrict__ vecs, const float* __restrict__ norms,
                    const std::int64_t* __restrict__ offsets, const std::int32_t* __restrict__ list_ranks,
                    const float* __restrict__ queries, const float* __restrict__ qnorms,
                    const std::int32_t* __restrict__ probes, std::int64_t nprobe, std::int64_t d,
                    std::int64_t max_list, float* __restrict__ out_k, std::int32_t* __restrict__ out_r) {
  constexpr bool kHigher = M != Metric::kL2;
  const std::int64_t q = blockIdx.y, p = blockIdx.x;
  const std::int32_t list = probes[q * nprobe + p];
  const std::int64_t beg = offsets[list], len = offsets[list + 1] - offsets[list];
  const std::int64_t base = q * (nprobe * max_list) + p * max_list;
  const float* qv = queries + q * d;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;

  for (std::int64_t i = warp; i < len; i += kScanWarps) {
    const float* v = vecs + (beg + i) * d;
    float acc = 0.0f;
    for (std::int64_t j = lane; j < d; j += 32) {  // coalesced: lanes read consecutive dims
      if (M == Metric::kL2) {
        const float diff = qv[j] - v[j];
        acc = fmaf(diff, diff, acc);
      } else {
        acc = fmaf(qv[j], v[j], acc);
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) {
      float s = acc;
      if (M == Metric::kCosine) {
        const float denom = qnorms[q] * norms[beg + i];
        s = denom == 0.0f ? 0.0f : s / denom;
      }
      out_k[base + i] = s == 0.0f ? 0.0f : s;
      out_r[base + i] = list_ranks[beg + i];
    }
  }
  const float sentinel =
      kHigher ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();
  for (std::int64_t i = len + threadIdx.x; i < max_list; i += blockDim.x) {  // padding slots
    out_k[base + i] = sentinel;
    out_r[base + i] = kScanNoRank;
  }
}

IndexConfig coarse_config(const IndexConfig& c) {
  IndexConfig cc = c;
  cc.distance_kernel = DistanceKernel::kTiled;
  cc.topk_algorithm = TopKAlgorithm::kAuto;
  return cc;
}

// labels[i] = nearest centroid (ties -> smaller index), computed on the GPU in batches.
void assign_gpu(const IndexConfig& c, MatrixView points, MatrixView cents,
                std::vector<std::int64_t>& labels) {
  GpuFlatIndex idx(coarse_config(c));
  idx.add(cents);  // auto IDs 0 .. k-1 = centroid indices
  labels.assign(points.rows, 0);
  SearchParams sp;
  sp.k = 1;
  for (std::size_t s = 0; s < points.rows; s += kAssignBatch) {
    const std::size_t cnt = std::min(kAssignBatch, points.rows - s);
    const SearchResult r = idx.search(MatrixView{points.row(s), cnt, points.cols}, sp);
    for (std::size_t i = 0; i < cnt; ++i) labels[s + i] = r.ids[i];
  }
}

}  // namespace

struct GpuIvfFlatIndex::Impl {
  Impl(const IndexConfig& c, const IvfConfig& v)
      : config(c), ivf(v), dev(c.device.ordinal), stream(dev), store(c.dimension) {
    launch.block_size = c.cuda_block_size;
  }

  IndexConfig config;
  IvfConfig ivf;
  int dev;
  CudaStream stream;
  DistanceLaunchConfig launch;
  std::vector<float> cents;               // nlist x d (host)
  std::unique_ptr<GpuFlatIndex> coarse;   // GPU index over the centroids
  HostVectorStore store;                  // host copy of all vectors + IDs
  std::vector<std::int32_t> labels;       // list of each stored row
  std::vector<std::size_t> sizes;         // vectors per list
  DeviceBuffer<float> vecs, norms;        // list order
  DeviceBuffer<std::int64_t> offsets;     // nlist + 1
  DeviceBuffer<std::int32_t> list_ranks;  // list order -> global rank
  DeviceBuffer<idx_t> ids_by_rank;        // ascending IDs
  std::int64_t max_list = 0;

  std::size_t d() const noexcept { return config.dimension; }
  bool cosine() const noexcept { return config.metric == Metric::kCosine; }
  void rebuild();
  void add_rows(MatrixView v, const std::vector<idx_t>& ids);
};

void GpuIvfFlatIndex::Impl::rebuild() {
  const std::size_t n = store.size(), nlist = ivf.nlist;
  if (n > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
    throw ResourceLimitExceeded("GPU IVF supports at most 2^31-1 vectors in Phase 2");
  }
  DeviceGuard guard(dev);
  cudaStream_t s = stream.get();
  // Counting sort of rows by list (stable in insertion order).
  std::vector<std::int64_t> off(nlist + 1, 0);
  for (std::int32_t l : labels) ++off[static_cast<std::size_t>(l) + 1];
  for (std::size_t l = 0; l < nlist; ++l) off[l + 1] += off[l];
  std::vector<std::int64_t> cursor(off.begin(), off.end() - 1);
  std::vector<std::size_t> order(n);
  for (std::size_t r = 0; r < n; ++r) order[static_cast<std::size_t>(cursor[labels[r]]++)] = r;
  // Global ranks: position of each row in ascending-ID order.
  std::vector<std::size_t> by_id(n);
  std::iota(by_id.begin(), by_id.end(), 0);
  std::sort(by_id.begin(), by_id.end(),
            [this](std::size_t a, std::size_t b) { return store.id(a) < store.id(b); });
  std::vector<std::int32_t> rank_of_row(n);
  std::vector<idx_t> sorted_ids(n);
  for (std::size_t r = 0; r < n; ++r) {
    rank_of_row[by_id[r]] = static_cast<std::int32_t>(r);
    sorted_ids[r] = store.id(by_id[r]);
  }
  std::vector<float> lv(n * d());
  std::vector<std::int32_t> lr(n);
  for (std::size_t i = 0; i < n; ++i) {
    std::copy(store.row(order[i]), store.row(order[i]) + d(), lv.begin() + i * d());
    lr[i] = rank_of_row[order[i]];
  }
  DeviceBuffer<float> nv(n * d(), dev), nn(cosine() ? n : 0, dev);
  DeviceBuffer<std::int64_t> no(nlist + 1, dev);
  DeviceBuffer<std::int32_t> nr(n, dev);
  DeviceBuffer<idx_t> ni(n, dev);
  nv.copy_from_host(lv.data(), lv.size(), 0, s);
  no.copy_from_host(off.data(), off.size(), 0, s);
  nr.copy_from_host(lr.data(), n, 0, s);
  ni.copy_from_host(sorted_ids.data(), n, 0, s);
  if (cosine())
    launch_row_norms(nv.data(), static_cast<std::int64_t>(n), static_cast<std::int64_t>(d()), nn.data(),
                     launch, s);
  stream.synchronize();  // host staging vectors must outlive the copies
  vecs = std::move(nv);
  norms = std::move(nn);
  offsets = std::move(no);
  list_ranks = std::move(nr);
  ids_by_rank = std::move(ni);
  sizes.assign(nlist, 0);
  max_list = 0;
  for (std::size_t l = 0; l < nlist; ++l) {
    sizes[l] = static_cast<std::size_t>(off[l + 1] - off[l]);
    max_list = std::max<std::int64_t>(max_list, off[l + 1] - off[l]);
  }
}

void GpuIvfFlatIndex::Impl::add_rows(MatrixView v, const std::vector<idx_t>& ids) {
  if (!coarse) throw InvalidArgument("IVF: call train() before adding vectors");
  if (v.rows == 0) return;
  std::vector<std::int64_t> lab;
  assign_gpu(config, v, MatrixView{cents.data(), ivf.nlist, d()}, lab);
  store.append(v, IdView{ids.data(), ids.size()});
  for (std::int64_t l : lab) labels.push_back(static_cast<std::int32_t>(l));
  rebuild();
}

// ----------------------------------------------------------------------------

GpuIvfFlatIndex::GpuIvfFlatIndex(const IndexConfig& config, const IvfConfig& ivf) {
  config.validate();
  ivf.validate();
  if (config.device.type != DeviceType::kCuda)
    throw InvalidArgument("GpuIvfFlatIndex requires a CUDA device");
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || config.device.ordinal >= count) {
    (void)cudaGetLastError();
    throw InvalidArgument("CUDA device " + std::to_string(config.device.ordinal) + " is not available");
  }
  impl_ = std::make_unique<Impl>(config, ivf);
}

GpuIvfFlatIndex::~GpuIvfFlatIndex() = default;

std::size_t GpuIvfFlatIndex::dimension() const noexcept {
  return impl_->d();
}
Metric GpuIvfFlatIndex::metric() const noexcept {
  return impl_->config.metric;
}
Device GpuIvfFlatIndex::device() const noexcept {
  return impl_->config.device;
}
std::size_t GpuIvfFlatIndex::size() const noexcept {
  return impl_->store.size();
}
bool GpuIvfFlatIndex::is_trained() const noexcept {
  return impl_->coarse != nullptr;
}
const IvfConfig& GpuIvfFlatIndex::ivf_config() const noexcept {
  return impl_->ivf;
}
std::vector<float> GpuIvfFlatIndex::centroids() const {
  return impl_->cents;
}

std::vector<std::size_t> GpuIvfFlatIndex::list_sizes() const {
  return impl_->sizes.empty() ? std::vector<std::size_t>(is_trained() ? impl_->ivf.nlist : 0, 0)
                              : impl_->sizes;
}

void GpuIvfFlatIndex::set_nprobe(std::size_t nprobe) {
  if (nprobe == 0) throw InvalidArgument("IVF: nprobe must be >= 1");
  impl_->ivf.nprobe = nprobe;
}

void GpuIvfFlatIndex::train(MatrixView vectors) {
  ::warpindex::detail::validate_matrix(vectors, dimension(), "training vectors");
  if (size() > 0) throw InvalidArgument("IVF: train() is only allowed while the index is empty");
  Impl& im = *impl_;
  const IndexConfig c = im.config;
  im.cents = ::warpindex::detail::kmeans_train(
      vectors, im.ivf.nlist, c.metric, im.ivf.kmeans_iters, im.ivf.seed, im.ivf.max_train_points,
      [c](MatrixView p, MatrixView cen, std::vector<std::int64_t>& l) { assign_gpu(c, p, cen, l); });
  im.coarse = std::make_unique<GpuFlatIndex>(coarse_config(c));
  im.coarse->add(MatrixView{im.cents.data(), im.ivf.nlist, im.d()});
  im.sizes.assign(im.ivf.nlist, 0);
}

void GpuIvfFlatIndex::add(MatrixView vectors) {
  ::warpindex::detail::validate_matrix(vectors, dimension(), "vectors");
  impl_->add_rows(vectors, impl_->store.registry().prepare_auto(vectors.rows));
}

void GpuIvfFlatIndex::add_with_ids(MatrixView vectors, IdView ids) {
  ::warpindex::detail::validate_matrix(vectors, dimension(), "vectors");
  ::warpindex::detail::validate_id_view(ids, vectors.rows);
  impl_->add_rows(vectors, impl_->store.registry().prepare_explicit(ids));
}

void GpuIvfFlatIndex::reset() {
  Impl& im = *impl_;
  DeviceGuard guard(im.dev);
  im.stream.synchronize();
  im.store.clear();
  im.labels.clear();
  im.vecs.release();
  im.norms.release();
  im.offsets.release();
  im.list_ranks.release();
  im.ids_by_rank.release();
  im.sizes.assign(is_trained() ? im.ivf.nlist : 0, 0);
  im.max_list = 0;
}

SearchResult GpuIvfFlatIndex::search(MatrixView queries, const SearchParams& params) const {
  ::warpindex::detail::validate_k(params.k);
  ::warpindex::detail::validate_matrix(queries, dimension(), "queries");
  if (params.nprobe < 0) throw InvalidArgument("nprobe must be >= 0");
  Impl& im = *impl_;
  const Metric metric = im.config.metric;
  const std::size_t nq = queries.rows, k = static_cast<std::size_t>(params.k), d = im.d();
  SearchResult result;
  result.num_queries = nq;
  result.k = k;
  result.scores.assign(nq * k, worst_score(metric));
  result.ids.assign(nq * k, kInvalidId);
  if (nq == 0 || size() == 0 || !is_trained()) return result;
  if (!bitonic_topk_supported(static_cast<std::int64_t>(k))) throw NotSupported("GPU IVF supports k <= 512");

  const std::size_t nprobe =
      std::min(im.ivf.nlist, params.nprobe > 0 ? static_cast<std::size_t>(params.nprobe) : im.ivf.nprobe);
  // Coarse step: best nprobe lists per query (ties -> smaller list index).
  SearchParams cp;
  cp.k = static_cast<std::int64_t>(nprobe);
  const SearchResult coarse = im.coarse->search(queries, cp);
  std::vector<std::int32_t> probes(nq * nprobe);
  for (std::size_t i = 0; i < probes.size(); ++i) probes[i] = static_cast<std::int32_t>(coarse.ids[i]);

  DeviceGuard guard(im.dev);
  cudaStream_t s = im.stream.get();
  const std::int64_t seg = static_cast<std::int64_t>(nprobe) * im.max_list;
  const std::size_t cand = static_cast<std::size_t>(bitonic_candidates(seg, static_cast<std::int64_t>(k)));
  const std::size_t per_query =
      8 * static_cast<std::size_t>(seg) + 8 * cand + 4 * d + 4 + 4 * nprobe + 12 * k;
  const std::size_t tile = std::min({nq, std::size_t{65535}, im.config.max_workspace_bytes / per_query});
  if (tile == 0) {
    throw ResourceLimitExceeded("GPU IVF: one query needs about " + std::to_string(per_query) +
                                " bytes of workspace (nprobe x longest list); raise max_workspace_bytes or "
                                "lower nprobe");
  }
  DeviceBuffer<float> d_q(tile * d, im.dev), d_qn(im.cosine() ? tile : 0, im.dev);
  DeviceBuffer<std::int32_t> d_probes(tile * nprobe, im.dev);
  DeviceBuffer<float> d_ka(tile * static_cast<std::size_t>(seg), im.dev), d_kb(tile * cand, im.dev);
  DeviceBuffer<std::int32_t> d_ra(tile * static_cast<std::size_t>(seg), im.dev), d_rb(tile * cand, im.dev);
  DeviceBuffer<float> d_out_s(tile * k, im.dev);
  DeviceBuffer<idx_t> d_out_i(tile * k, im.dev);

  const bool timed = params.collect_timings;
  CudaEvent e0, e1, e2, e3, e4;
  if (timed) result.timings = SearchTimings{0.0, 0.0, 0.0, 0.0, 0};
  for (std::size_t q0 = 0; q0 < nq; q0 += tile) {
    const std::size_t rows = std::min(tile, nq - q0);
    if (timed) e0.record(s);
    d_q.copy_from_host(queries.row(q0), rows * d, 0, s);
    d_probes.copy_from_host(probes.data() + q0 * nprobe, rows * nprobe, 0, s);
    if (timed) e1.record(s);
    if (im.cosine()) {
      launch_row_norms(d_q.data(), static_cast<std::int64_t>(rows), static_cast<std::int64_t>(d), d_qn.data(),
                       im.launch, s);
    }
    const dim3 grid(static_cast<unsigned>(nprobe), static_cast<unsigned>(rows), 1);
    const auto np = static_cast<std::int64_t>(nprobe);
    const auto dd = static_cast<std::int64_t>(d);
    switch (metric) {
      case Metric::kL2:
        ivf_scan_kernel<Metric::kL2><<<grid, kScanThreads, 0, s>>>(
            im.vecs.data(), nullptr, im.offsets.data(), im.list_ranks.data(), d_q.data(), nullptr,
            d_probes.data(), np, dd, im.max_list, d_ka.data(), d_ra.data());
        break;
      case Metric::kInnerProduct:
        ivf_scan_kernel<Metric::kInnerProduct><<<grid, kScanThreads, 0, s>>>(
            im.vecs.data(), nullptr, im.offsets.data(), im.list_ranks.data(), d_q.data(), nullptr,
            d_probes.data(), np, dd, im.max_list, d_ka.data(), d_ra.data());
        break;
      case Metric::kCosine:
        ivf_scan_kernel<Metric::kCosine><<<grid, kScanThreads, 0, s>>>(
            im.vecs.data(), im.norms.data(), im.offsets.data(), im.list_ranks.data(), d_q.data(), d_qn.data(),
            d_probes.data(), np, dd, im.max_list, d_ka.data(), d_ra.data());
        break;
    }
    WARPINDEX_CUDA_CHECK_LAUNCH();
    if (timed) e2.record(s);
    bitonic_reduce_and_gather(metric, d_ka.data(), d_ra.data(), seg, seg, static_cast<std::int64_t>(rows),
                              static_cast<std::int64_t>(k), im.ids_by_rank.data(), d_ka.data(), d_ra.data(),
                              d_kb.data(), d_rb.data(), d_out_s.data(), d_out_i.data(), s);
    if (timed) e3.record(s);
    d_out_s.copy_to_host(result.scores.data() + q0 * k, rows * k, 0, s);
    d_out_i.copy_to_host(result.ids.data() + q0 * k, rows * k, 0, s);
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
  im.stream.synchronize();
  return result;
}

IndexStats GpuIvfFlatIndex::stats() const {
  const Impl& im = *impl_;
  IndexStats st;
  st.ntotal = size();
  st.dimension = dimension();
  st.metric = metric();
  st.device = device();
  st.host_bytes =
      im.store.memory_bytes() + im.labels.size() * sizeof(std::int32_t) + im.cents.size() * sizeof(float);
  st.device_bytes = im.vecs.bytes() + im.norms.bytes() + im.offsets.bytes() + im.list_ranks.bytes() +
                    im.ids_by_rank.bytes() + (im.coarse ? im.coarse->stats().device_bytes : 0);
  return st;
}

}  // namespace warpindex::cuda
