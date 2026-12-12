// SPDX-License-Identifier: MIT
//
// GPU IVF-Flat index. See gpu_ivf_flat_index.hpp for the design.
//
// STATUS: compiles in CI; GPU correctness pending (campaign jobs).
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#include "cuda/cuda_check.hpp"
#include "cuda/device_buffer.hpp"
#include "cuda/distance_kernels.cuh"
#include "cuda/gpu_flat_index.hpp"
#include "cuda/gpu_ivf_flat_index.hpp"
#include "cuda/half_bits.hpp"
#include "cuda/topk.cuh"
#include "index/ivf_common.hpp"
#include "index/ivf_layout.hpp"
#include "index/kmeans.hpp"
#include "index/labels.hpp"
#include "index/validation.hpp"
#include "warpindex/error.hpp"
#include "warpindex/vector_store.hpp"

namespace warpindex::cuda {

namespace {

constexpr int kScanThreads = 256;
constexpr int kScanWarps = kScanThreads / 32;
constexpr std::size_t kAssignBatch = 65536;
constexpr std::int32_t kScanNoRank = std::numeric_limits<std::int32_t>::max();

__device__ __forceinline__ float load_elem(const float* p, std::int64_t i) {
  return p[i];
}
__device__ __forceinline__ float load_elem(const std::uint16_t* p, std::int64_t i) {
  return __half2float(__ushort_as_half(p[i]));
}

// grid = (nprobe, rows); block = 256 threads = 8 warps; one warp per vector.
// Slots of unused probes (Phase 5), filtered/deleted rows (Phase 6) and list
// padding hold (worst, kScanNoRank), which the gather step turns into padding.
template <Metric M, typename T>
__global__ void __launch_bounds__(kScanThreads)
    ivf_scan_kernel(const T* __restrict__ vecs, const float* __restrict__ norms,
                    const std::int64_t* __restrict__ offsets, const std::int32_t* __restrict__ list_ranks,
                    const float* __restrict__ queries, const float* __restrict__ qnorms,
                    const std::int32_t* __restrict__ probes, std::int64_t nprobe, std::int64_t d,
                    std::int64_t max_list, const std::int32_t* __restrict__ labels, std::uint64_t mask,
                    const std::int32_t* __restrict__ counts, float* __restrict__ out_k,
                    std::int32_t* __restrict__ out_r) {
  constexpr bool kHigher = M != Metric::kL2;
  const float sentinel = kHigher ? -INFINITY : INFINITY;
  const std::int64_t q = blockIdx.y, p = blockIdx.x;
  const std::int64_t base = q * (nprobe * max_list) + p * max_list;
  if (counts != nullptr && p >= counts[q]) {
    for (std::int64_t i = threadIdx.x; i < max_list; i += blockDim.x) {
      out_k[base + i] = sentinel;
      out_r[base + i] = kScanNoRank;
    }
    return;
  }
  const std::int32_t list = probes[q * nprobe + p];
  const std::int64_t beg = offsets[list], len = offsets[list + 1] - offsets[list];
  const float* qv = queries + q * d;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;

  for (std::int64_t i = warp; i < len; i += kScanWarps) {
    const T* v = vecs + (beg + i) * d;
    float acc = 0.0f;
    for (std::int64_t j = lane; j < d; j += 32) {  // coalesced: lanes read consecutive dims
      const float x = load_elem(v, j);
      if (M == Metric::kL2) {
        const float diff = qv[j] - x;
        acc = fmaf(diff, diff, acc);
      } else {
        acc = fmaf(qv[j], x, acc);
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) {
      bool keep = true;
      if (labels != nullptr) {
        const std::int32_t l = labels[beg + i];
        keep = l >= 0 && ((mask >> l) & 1u) != 0;
      }
      if (!keep) {
        out_k[base + i] = sentinel;
        out_r[base + i] = kScanNoRank;
      } else {
        float s = acc;
        if (M == Metric::kCosine) {
          const float denom = qnorms[q] * norms[beg + i];
          s = denom == 0.0f ? 0.0f : s / denom;
        }
        out_k[base + i] = s == 0.0f ? 0.0f : s;
        out_r[base + i] = list_ranks[beg + i];
      }
    }
  }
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

}  // namespace

// labels[i] = nearest centroid (ties -> smaller index), computed on the GPU in batches.
void ivf_assign_gpu(const IndexConfig& c, MatrixView points, MatrixView cents,
                    std::vector<std::int64_t>& out) {
  GpuFlatIndex idx(coarse_config(c));
  idx.add(cents);  // auto IDs 0 .. k-1 = centroid indices
  out.assign(points.rows, 0);
  SearchParams sp;
  sp.k = 1;
  for (std::size_t s = 0; s < points.rows; s += kAssignBatch) {
    const std::size_t cnt = std::min(kAssignBatch, points.rows - s);
    const SearchResult r = idx.search(MatrixView{points.row(s), cnt, points.cols}, sp);
    for (std::size_t i = 0; i < cnt; ++i) out[s + i] = r.ids[i];
  }
}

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
  std::vector<float> cents;              // nlist x d (host)
  std::unique_ptr<GpuFlatIndex> coarse;  // GPU index over the centroids
  HostVectorStore store;                 // host copy of all vectors + IDs (insertion order)
  std::vector<std::int32_t> list_of;     // list of each stored row
  ::warpindex::detail::LabelTable labels;
  std::vector<std::size_t> list_rows;  // list position -> store row
  std::vector<std::size_t> sizes;      // vectors per list
  DeviceBuffer<float> vecs, norms;     // list order (vecs empty when FP16)
  DeviceBuffer<std::uint16_t> vecs16;  // list order, FP16 bits
  DeviceBuffer<std::int64_t> offsets;  // nlist + 1
  DeviceBuffer<std::int32_t> list_ranks;
  DeviceBuffer<idx_t> ids_by_rank;
  DeviceBuffer<std::int32_t> list_labels;
  bool labels_dirty = true;
  std::int64_t max_list = 0;

  std::size_t d() const noexcept { return config.dimension; }
  bool cosine() const noexcept { return config.metric == Metric::kCosine; }
  void rebuild();
  void upload_labels();
  void install_centroids(std::vector<float> c);
  void add_rows(MatrixView v, const std::vector<idx_t>& ids);
};

void GpuIvfFlatIndex::Impl::rebuild() {
  const std::size_t n = store.size(), nlist = ivf.nlist;
  auto L = ::warpindex::detail::build_list_layout(list_of, store.registry().ids(), nlist);
  DeviceGuard guard(dev);
  cudaStream_t s = stream.get();
  std::vector<float> lv(n * d());
  for (std::size_t i = 0; i < n; ++i)
    std::copy(store.row(L.order[i]), store.row(L.order[i]) + d(), lv.begin() + i * d());
  DeviceBuffer<float> nv(ivf.fp16_storage ? 0 : n * d(), dev), nn(cosine() ? n : 0, dev);
  DeviceBuffer<std::uint16_t> nv16(ivf.fp16_storage ? n * d() : 0, dev);
  DeviceBuffer<std::int64_t> no(nlist + 1, dev);
  DeviceBuffer<std::int32_t> nr(n, dev);
  DeviceBuffer<idx_t> ni(n, dev);
  std::vector<std::uint16_t> lv16;
  if (ivf.fp16_storage) {
    lv16.resize(lv.size());
    for (std::size_t i = 0; i < lv.size(); ++i) {
      lv16[i] = float_to_half_bits(lv[i]);
      lv[i] = half_bits_to_float(lv16[i]);  // norms of the stored (rounded) vectors
    }
    nv16.copy_from_host(lv16.data(), lv16.size(), 0, s);
  } else {
    nv.copy_from_host(lv.data(), lv.size(), 0, s);
  }
  no.copy_from_host(L.offsets.data(), L.offsets.size(), 0, s);
  nr.copy_from_host(L.rank_at_pos.data(), n, 0, s);
  ni.copy_from_host(L.ids_by_rank.data(), n, 0, s);
  DeviceBuffer<float> tmp;
  if (cosine() && n) {
    // Norms from FP32 copies of the stored values (exactly what the kernel reads).
    tmp = DeviceBuffer<float>(n * d(), dev);
    tmp.copy_from_host(lv.data(), lv.size(), 0, s);
    launch_row_norms(tmp.data(), static_cast<std::int64_t>(n), static_cast<std::int64_t>(d()), nn.data(),
                     launch, s);
  }
  stream.synchronize();  // host staging vectors must outlive the copies
  vecs = std::move(nv);
  vecs16 = std::move(nv16);
  norms = std::move(nn);
  offsets = std::move(no);
  list_ranks = std::move(nr);
  ids_by_rank = std::move(ni);
  list_rows = std::move(L.order);
  sizes = std::move(L.sizes);
  max_list = L.max_list;
  labels_dirty = true;
}

void GpuIvfFlatIndex::Impl::upload_labels() {
  if (!labels_dirty) return;
  const std::size_t n = list_rows.size();
  std::vector<std::int32_t> v(n);
  for (std::size_t i = 0; i < n; ++i) v[i] = labels.label(list_rows[i]);
  DeviceGuard guard(dev);
  DeviceBuffer<std::int32_t> buf(n, dev);
  buf.copy_from_host(v.data(), n, 0, stream.get());
  stream.synchronize();
  list_labels = std::move(buf);
  labels_dirty = false;
}

void GpuIvfFlatIndex::Impl::install_centroids(std::vector<float> c) {
  cents = std::move(c);
  coarse = std::make_unique<GpuFlatIndex>(coarse_config(config));
  coarse->add(MatrixView{cents.data(), ivf.nlist, d()});
  sizes.assign(ivf.nlist, 0);
}

void GpuIvfFlatIndex::Impl::add_rows(MatrixView v, const std::vector<idx_t>& ids) {
  if (!coarse) throw InvalidArgument("IVF: call train() before adding vectors");
  if (v.rows == 0) return;
  std::vector<std::int64_t> lab;
  ivf_assign_gpu(config, v, MatrixView{cents.data(), ivf.nlist, d()}, lab);
  store.append(v, IdView{ids.data(), ids.size()});
  for (std::int64_t l : lab) list_of.push_back(static_cast<std::int32_t>(l));
  labels.append(ids);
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
  return impl_->labels.live();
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
  if (impl_->store.size() > 0) throw InvalidArgument("IVF: train() is only allowed while the index is empty");
  Impl& im = *impl_;
  const IndexConfig c = im.config;
  im.install_centroids(::warpindex::detail::kmeans_train(
      vectors, im.ivf.nlist, c.metric, im.ivf.kmeans_iters, im.ivf.seed, im.ivf.max_train_points,
      [c](MatrixView p, MatrixView cen, std::vector<std::int64_t>& l) { ivf_assign_gpu(c, p, cen, l); }));
}

void GpuIvfFlatIndex::set_centroids(const std::vector<float>& centroids) {
  if (impl_->store.size() > 0)
    throw InvalidArgument("IVF: set_centroids() is only allowed while the index is empty");
  if (centroids.size() != impl_->ivf.nlist * dimension()) {
    throw InvalidArgument("IVF: centroids must have nlist x dimension values");
  }
  ::warpindex::detail::validate_matrix(MatrixView{centroids.data(), impl_->ivf.nlist, dimension()},
                                       dimension(), "centroids");
  impl_->install_centroids(centroids);
}

std::vector<std::int64_t> GpuIvfFlatIndex::probe_lists(MatrixView queries, std::size_t nprobe) const {
  ::warpindex::detail::validate_matrix(queries, dimension(), "queries");
  if (!is_trained()) throw InvalidArgument("IVF: index is not trained");
  SearchParams cp;
  cp.k = static_cast<std::int64_t>(std::min(std::max<std::size_t>(nprobe, 1), impl_->ivf.nlist));
  const SearchResult r = impl_->coarse->search(queries, cp);
  return std::vector<std::int64_t>(r.ids.begin(), r.ids.end());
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

void GpuIvfFlatIndex::set_labels(IdView ids, const std::int32_t* labels) {
  impl_->labels.set(ids, labels);
  impl_->labels_dirty = true;
}

std::size_t GpuIvfFlatIndex::remove_ids(IdView ids) {
  const std::size_t n = impl_->labels.remove(ids).size();
  if (n) impl_->labels_dirty = true;
  return n;
}

void GpuIvfFlatIndex::export_rows(std::vector<float>& vectors, std::vector<idx_t>& ids,
                                  std::vector<std::int32_t>& labels) const {
  const Impl& im = *impl_;
  vectors.clear();
  ids.clear();
  labels.clear();
  for (std::size_t r = 0; r < im.store.size(); ++r) {
    if (im.labels.label(r) == kDeletedLabel) continue;
    vectors.insert(vectors.end(), im.store.row(r), im.store.row(r) + im.d());
    ids.push_back(im.store.id(r));
    labels.push_back(im.labels.label(r));
  }
}

void GpuIvfFlatIndex::reset() {
  Impl& im = *impl_;
  DeviceGuard guard(im.dev);
  im.stream.synchronize();
  im.store.clear();
  im.list_of.clear();
  im.labels.clear();
  im.list_rows.clear();
  im.vecs.release();
  im.vecs16.release();
  im.norms.release();
  im.offsets.release();
  im.list_ranks.release();
  im.ids_by_rank.release();
  im.list_labels.release();
  im.labels_dirty = true;
  im.sizes.assign(is_trained() ? im.ivf.nlist : 0, 0);
  im.max_list = 0;
}

SearchResult GpuIvfFlatIndex::search(MatrixView queries, const SearchParams& params) const {
  ::warpindex::detail::validate_k(params.k);
  ::warpindex::detail::validate_matrix(queries, dimension(), "queries");
  ::warpindex::detail::validate_ivf_params(params);
  Impl& im = *impl_;
  const Metric metric = im.config.metric;
  const std::size_t nq = queries.rows, k = static_cast<std::size_t>(params.k), d = im.d();
  SearchResult result;
  result.num_queries = nq;
  result.k = k;
  result.scores.assign(nq * k, worst_score(metric));
  result.ids.assign(nq * k, kInvalidId);
  if (nq == 0 || size() == 0 || !is_trained() || params.label_mask == 0) return result;
  if (!bitonic_topk_supported(static_cast<std::int64_t>(k))) throw NotSupported("GPU IVF supports k <= 512");

  const std::size_t nprobe =
      std::min(im.ivf.nlist, params.nprobe > 0 ? static_cast<std::size_t>(params.nprobe) : im.ivf.nprobe);
  // Coarse step: best nprobe lists per query (ties -> smaller list index).
  SearchParams cp;
  cp.k = static_cast<std::int64_t>(nprobe);
  const SearchResult coarse = im.coarse->search(queries, cp);
  std::vector<std::int32_t> probes(nq * nprobe);
  for (std::size_t i = 0; i < probes.size(); ++i) probes[i] = static_cast<std::int32_t>(coarse.ids[i]);
  const bool adaptive = params.adaptive_ratio > 0.0;
  std::vector<std::int32_t> counts(adaptive ? nq : 0);
  for (std::size_t q = 0; q < counts.size(); ++q) {
    counts[q] = static_cast<std::int32_t>(::warpindex::detail::adaptive_probe_count(
        metric, coarse.scores.data() + q * nprobe, nprobe, params.adaptive_ratio));
  }
  const bool filtered = !im.labels.unfiltered(params.label_mask);
  if (filtered) im.upload_labels();

  DeviceGuard guard(im.dev);
  cudaStream_t s = im.stream.get();
  const std::int64_t seg = static_cast<std::int64_t>(nprobe) * im.max_list;
  const std::size_t cand = static_cast<std::size_t>(bitonic_candidates(seg, static_cast<std::int64_t>(k)));
  const std::size_t per_query =
      8 * static_cast<std::size_t>(seg) + 8 * cand + 4 * d + 8 + 4 * nprobe + 12 * k;
  const std::size_t tile = std::min({nq, std::size_t{65535}, im.config.max_workspace_bytes / per_query});
  if (tile == 0) {
    throw ResourceLimitExceeded("GPU IVF: one query needs about " + std::to_string(per_query) +
                                " bytes of workspace (nprobe x longest list); raise max_workspace_bytes or "
                                "lower nprobe");
  }
  DeviceBuffer<float> d_q(tile * d, im.dev), d_qn(im.cosine() ? tile : 0, im.dev);
  DeviceBuffer<std::int32_t> d_probes(tile * nprobe, im.dev), d_counts(adaptive ? tile : 0, im.dev);
  DeviceBuffer<float> d_ka(tile * static_cast<std::size_t>(seg), im.dev), d_kb(tile * cand, im.dev);
  DeviceBuffer<std::int32_t> d_ra(tile * static_cast<std::size_t>(seg), im.dev), d_rb(tile * cand, im.dev);
  DeviceBuffer<float> d_out_s(tile * k, im.dev);
  DeviceBuffer<idx_t> d_out_i(tile * k, im.dev);
  const std::int32_t* lbl = filtered ? im.list_labels.data() : nullptr;

  const bool timed = params.collect_timings;
  CudaEvent e0, e1, e2, e3, e4;
  if (timed) result.timings = SearchTimings{0.0, 0.0, 0.0, 0.0, 0};
  for (std::size_t q0 = 0; q0 < nq; q0 += tile) {
    const std::size_t rows = std::min(tile, nq - q0);
    if (timed) e0.record(s);
    d_q.copy_from_host(queries.row(q0), rows * d, 0, s);
    d_probes.copy_from_host(probes.data() + q0 * nprobe, rows * nprobe, 0, s);
    if (adaptive) d_counts.copy_from_host(counts.data() + q0, rows, 0, s);
    if (timed) e1.record(s);
    if (im.cosine()) {
      launch_row_norms(d_q.data(), static_cast<std::int64_t>(rows), static_cast<std::int64_t>(d), d_qn.data(),
                       im.launch, s);
    }
    const dim3 grid(static_cast<unsigned>(nprobe), static_cast<unsigned>(rows), 1);
    const auto np = static_cast<std::int64_t>(nprobe);
    const auto dd = static_cast<std::int64_t>(d);
    const std::int32_t* cnt = adaptive ? d_counts.data() : nullptr;
    const float* qn = im.cosine() ? d_qn.data() : nullptr;
    const float* bn = im.cosine() ? im.norms.data() : nullptr;
    auto launch_scan = [&](auto metric_tag, const auto* vec_ptr) {
      constexpr Metric MM = decltype(metric_tag)::value;
      ivf_scan_kernel<MM><<<grid, kScanThreads, 0, s>>>(
          vec_ptr, bn, im.offsets.data(), im.list_ranks.data(), d_q.data(), qn, d_probes.data(), np, dd,
          im.max_list, lbl, params.label_mask, cnt, d_ka.data(), d_ra.data());
    };
    auto by_storage = [&](auto metric_tag) {
      if (im.ivf.fp16_storage) {
        launch_scan(metric_tag, im.vecs16.data());
      } else {
        launch_scan(metric_tag, im.vecs.data());
      }
    };
    switch (metric) {
      case Metric::kL2:
        by_storage(std::integral_constant<Metric, Metric::kL2>{});
        break;
      case Metric::kInnerProduct:
        by_storage(std::integral_constant<Metric, Metric::kInnerProduct>{});
        break;
      case Metric::kCosine:
        by_storage(std::integral_constant<Metric, Metric::kCosine>{});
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
  st.host_bytes = im.store.memory_bytes() + im.list_of.size() * sizeof(std::int32_t) +
                  im.labels.memory_bytes() + im.cents.size() * sizeof(float);
  st.device_bytes = im.vecs.bytes() + im.vecs16.bytes() + im.norms.bytes() + im.offsets.bytes() +
                    im.list_ranks.bytes() + im.ids_by_rank.bytes() + im.list_labels.bytes() +
                    (im.coarse ? im.coarse->stats().device_bytes : 0);
  return st;
}

}  // namespace warpindex::cuda
