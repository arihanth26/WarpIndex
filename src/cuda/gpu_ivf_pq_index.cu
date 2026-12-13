// SPDX-License-Identifier: MIT
//
// GPU IVF-PQ index. See gpu_ivf_pq_index.hpp.
//
// STATUS: compiles in CI; GPU correctness pending (campaign 2).
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "cuda/cuda_check.hpp"
#include "cuda/device_buffer.hpp"
#include "cuda/gpu_flat_index.hpp"
#include "cuda/gpu_ivf_flat_index.hpp"
#include "cuda/gpu_ivf_pq_index.hpp"
#include "cuda/topk.cuh"
#include "index/ivf_common.hpp"
#include "index/ivf_layout.hpp"
#include "index/pq.hpp"
#include "index/validation.hpp"
#include "warpindex/error.hpp"

namespace warpindex::cuda {

namespace {

constexpr int kThreads = 256;
constexpr std::size_t kMaxM = 64;
constexpr std::int32_t kNoRank = std::numeric_limits<std::int32_t>::max();

// Mode 0 = L2 (ascending), 1 = inner product (descending), 2 = cosine
// (unit vectors, L2 ADC converted to 1 - l2 / 2, descending).
template <int Mode>
__global__ void __launch_bounds__(kThreads)
    ivfpq_scan_kernel(const std::uint8_t* __restrict__ codes, const std::int64_t* __restrict__ offsets,
                      const std::int32_t* __restrict__ list_ranks, const float* __restrict__ cents,
                      const float* __restrict__ cb, const float* __restrict__ queries,
                      const std::int32_t* __restrict__ probes, std::int64_t nprobe, std::int64_t d,
                      std::int64_t m, std::int64_t max_list, const std::int32_t* __restrict__ labels,
                      std::uint64_t mask, const std::int32_t* __restrict__ counts, float* __restrict__ out_k,
                      std::int32_t* __restrict__ out_r) {
  extern __shared__ float smem[];
  float* lut = smem;           // m * 256
  float* qr = smem + m * 256;  // d
  float* base_ip = qr + d;     // 1
  const bool l2 = Mode != 1;
  const float sentinel = Mode == 0 ? INFINITY : -INFINITY;
  const std::int64_t q = blockIdx.y, p = blockIdx.x;
  const std::int64_t base = q * (nprobe * max_list) + p * max_list;
  if (counts != nullptr && p >= counts[q]) {
    for (std::int64_t i = threadIdx.x; i < max_list; i += blockDim.x) {
      out_k[base + i] = sentinel;
      out_r[base + i] = kNoRank;
    }
    return;
  }
  const std::int32_t list = probes[q * nprobe + p];
  const float* qv = queries + q * d;
  const float* c = cents + static_cast<std::int64_t>(list) * d;
  for (std::int64_t j = threadIdx.x; j < d; j += blockDim.x) qr[j] = l2 ? qv[j] - c[j] : qv[j];
  if (Mode == 1 && threadIdx.x < 32) {  // <q, c>: one warp, shuffle reduction
    float acc = 0.0f;
    for (std::int64_t j = threadIdx.x; j < d; j += 32) acc = fmaf(qv[j], c[j], acc);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (threadIdx.x == 0) *base_ip = acc;
  }
  __syncthreads();
  const std::int64_t dsub = d / m;
  for (std::int64_t e = threadIdx.x; e < m * 256; e += blockDim.x) {
    const std::int64_t j = e / 256;
    const float* b = cb + e * dsub;
    const float* x = qr + j * dsub;
    float acc = 0.0f;
    for (std::int64_t t = 0; t < dsub; ++t) {
      if (l2) {
        const float diff = x[t] - b[t];
        acc = fmaf(diff, diff, acc);
      } else {
        acc = fmaf(x[t], b[t], acc);
      }
    }
    lut[e] = acc;
  }
  __syncthreads();
  const std::int64_t beg = offsets[list], len = offsets[list + 1] - offsets[list];
  const float b0 = Mode == 1 ? *base_ip : 0.0f;
  for (std::int64_t i = threadIdx.x; i < len; i += blockDim.x) {
    bool keep = true;
    if (labels != nullptr) {
      const std::int32_t l = labels[beg + i];
      keep = l >= 0 && ((mask >> l) & 1u) != 0;
    }
    if (!keep) {
      out_k[base + i] = sentinel;
      out_r[base + i] = kNoRank;
      continue;
    }
    const std::uint8_t* code = codes + (beg + i) * m;
    float s = b0;
    for (std::int64_t j = 0; j < m; ++j) s += lut[j * 256 + code[j]];
    if (Mode == 2) s = 1.0f - 0.5f * s;
    out_k[base + i] = s == 0.0f ? 0.0f : s;
    out_r[base + i] = list_ranks[beg + i];
  }
  for (std::int64_t i = len + threadIdx.x; i < max_list; i += blockDim.x) {
    out_k[base + i] = sentinel;
    out_r[base + i] = kNoRank;
  }
}

template <int Mode>
void launch_scan(dim3 grid, std::size_t smem, cudaStream_t s, const std::uint8_t* codes,
                 const std::int64_t* offsets, const std::int32_t* ranks, const float* cents, const float* cb,
                 const float* queries, const std::int32_t* probes, std::int64_t nprobe, std::int64_t d,
                 std::int64_t m, std::int64_t max_list, const std::int32_t* labels, std::uint64_t mask,
                 const std::int32_t* counts, float* out_k, std::int32_t* out_r) {
  if (smem > 48 * 1024) {
    WARPINDEX_CUDA_CHECK(cudaFuncSetAttribute(
        ivfpq_scan_kernel<Mode>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
  }
  ivfpq_scan_kernel<Mode><<<grid, kThreads, smem, s>>>(codes, offsets, ranks, cents, cb, queries, probes,
                                                       nprobe, d, m, max_list, labels, mask, counts, out_k,
                                                       out_r);
  WARPINDEX_CUDA_CHECK_LAUNCH();
}

// rank of each candidate ID (binary search in the ascending ids_by_rank);
// padding (-1) or unknown -> kNoRank.
__global__ void rank_of_ids_kernel(const idx_t* __restrict__ ids, std::int64_t total,
                                   const idx_t* __restrict__ by_rank, std::int64_t n,
                                   std::int32_t* __restrict__ ranks) {
  for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < total;
       i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    const idx_t id = ids[i];
    std::int32_t r = kNoRank;
    if (id >= 0) {
      std::int64_t lo = 0, hi = n;
      while (lo < hi) {
        const std::int64_t mid = (lo + hi) / 2;
        if (by_rank[mid] < id) {
          lo = mid + 1;
        } else {
          hi = mid;
        }
      }
      if (lo < n && by_rank[lo] == id) r = static_cast<std::int32_t>(lo);
    }
    ranks[i] = r;
  }
}

// Exact rescoring: grid = rows, 8 warps per block, one warp per candidate.
// Mode 0 = L2, 1 = IP, 2 = cosine (query already unit-normalised; divide by
// the stored norm of the raw vector).
template <int Mode>
__global__ void __launch_bounds__(kThreads)
    rerank_kernel(const float* __restrict__ raw, const float* __restrict__ norms,
                  const float* __restrict__ queries, std::int32_t* __restrict__ ranks, std::int64_t kk,
                  std::int64_t d, float* __restrict__ keys) {
  const std::int64_t q = blockIdx.x;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const float* qv = queries + q * d;
  for (std::int64_t j = warp; j < kk; j += kThreads / 32) {
    const std::int32_t r = ranks[q * kk + j];
    float acc = 0.0f;
    if (r != kNoRank) {
      const float* v = raw + static_cast<std::int64_t>(r) * d;
      for (std::int64_t t = lane; t < d; t += 32) {
        if (Mode == 0) {
          const float diff = qv[t] - v[t];
          acc = fmaf(diff, diff, acc);
        } else {
          acc = fmaf(qv[t], v[t], acc);
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
      float s;
      if (r == kNoRank) {
        s = Mode == 0 ? INFINITY : -INFINITY;
      } else if (Mode == 2) {
        s = norms[r] == 0.0f ? 0.0f : acc / norms[r];
      } else {
        s = acc;
      }
      keys[q * kk + j] = s == 0.0f ? 0.0f : s;
    }
  }
}

IndexConfig flat_config(const IndexConfig& c, std::size_t dim, Metric metric) {
  IndexConfig cc = c;
  cc.dimension = dim;
  cc.metric = metric;
  cc.distance_kernel = DistanceKernel::kTiled;
  cc.topk_algorithm = TopKAlgorithm::kAuto;
  return cc;
}

}  // namespace

struct GpuIvfPqIndex::Impl {
  explicit Impl(int device) : dev(device), stream(device) {}
  int dev;
  CudaStream stream;
  std::unique_ptr<GpuFlatIndex> coarse;
  DeviceBuffer<float> cents, cb;
  DeviceBuffer<std::uint8_t> codes;  // list order
  DeviceBuffer<std::int64_t> offsets;
  DeviceBuffer<std::int32_t> list_ranks, list_labels;
  DeviceBuffer<idx_t> ids_by_rank;
  std::vector<std::size_t> list_rows;
  std::int64_t max_list = 0;
  bool labels_dirty = true;
  DeviceBuffer<float> raw_by_rank, raw_norms;  // GPU reranking (keep_raw && rerank_on_gpu)
};

GpuIvfPqIndex::GpuIvfPqIndex(const IndexConfig& config, const IvfPqConfig& pq) : IvfPqBase(config, pq) {
  if (config.device.type != DeviceType::kCuda) throw InvalidArgument("GpuIvfPqIndex requires a CUDA device");
  if (pq.m > kMaxM) throw NotSupported("GPU IVF-PQ supports m <= 64");
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || config.device.ordinal >= count) {
    (void)cudaGetLastError();
    throw InvalidArgument("CUDA device " + std::to_string(config.device.ordinal) + " is not available");
  }
  impl_ = std::make_unique<Impl>(config.device.ordinal);
}

GpuIvfPqIndex::~GpuIvfPqIndex() = default;

::warpindex::detail::AssignFn GpuIvfPqIndex::coarse_assign() const {
  const IndexConfig c = config_;
  const Metric m = coarse_metric();
  return [c, m](MatrixView p, MatrixView cen, std::vector<std::int64_t>& l) {
    ivf_assign_gpu(flat_config(c, p.cols, m), p, cen, l);
  };
}

::warpindex::detail::AssignFn GpuIvfPqIndex::l2_assign() const {
  const IndexConfig c = config_;
  return [c](MatrixView p, MatrixView cen, std::vector<std::int64_t>& l) {
    ivf_assign_gpu(flat_config(c, p.cols, Metric::kL2), p, cen, l);
  };
}

void GpuIvfPqIndex::on_trained() {
  Impl& im = *impl_;
  DeviceGuard guard(im.dev);
  im.coarse = std::make_unique<GpuFlatIndex>(flat_config(config_, dimension(), coarse_metric()));
  im.coarse->add(MatrixView{cents_.data(), pq_.ivf.nlist, dimension()});
  DeviceBuffer<float> c(cents_.size(), im.dev), b(cb_.size(), im.dev);
  c.copy_from_host(cents_.data(), cents_.size(), 0, im.stream.get());
  b.copy_from_host(cb_.data(), cb_.size(), 0, im.stream.get());
  im.stream.synchronize();
  im.cents = std::move(c);
  im.cb = std::move(b);
}

void GpuIvfPqIndex::on_rows_changed() {
  Impl& im = *impl_;
  DeviceGuard guard(im.dev);
  cudaStream_t s = im.stream.get();
  auto L =
      ::warpindex::detail::build_list_layout(list_of_, registry_.ids(), is_trained() ? pq_.ivf.nlist : 0);
  const std::size_t n = list_of_.size(), m = pq_.m;
  std::vector<std::uint8_t> lc(n * m);
  for (std::size_t i = 0; i < n; ++i) {
    std::copy(codes_.begin() + static_cast<std::ptrdiff_t>(L.order[i] * m),
              codes_.begin() + static_cast<std::ptrdiff_t>((L.order[i] + 1) * m),
              lc.begin() + static_cast<std::ptrdiff_t>(i * m));
  }
  DeviceBuffer<std::uint8_t> dc(lc.size(), im.dev);
  DeviceBuffer<std::int64_t> doff(L.offsets.size(), im.dev);
  DeviceBuffer<std::int32_t> dr(n, im.dev);
  DeviceBuffer<idx_t> di(n, im.dev);
  dc.copy_from_host(lc.data(), lc.size(), 0, s);
  doff.copy_from_host(L.offsets.data(), L.offsets.size(), 0, s);
  dr.copy_from_host(L.rank_at_pos.data(), n, 0, s);
  di.copy_from_host(L.ids_by_rank.data(), n, 0, s);
  im.stream.synchronize();
  im.codes = std::move(dc);
  im.offsets = std::move(doff);
  im.list_ranks = std::move(dr);
  im.ids_by_rank = std::move(di);
  if (pq_.keep_raw && pq_.rerank_on_gpu) {
    // Raw vectors in rank (ascending-ID) order for GPU reranking.
    const std::size_t d = dimension();
    std::vector<float> rv(n * d), rn(config_.metric == Metric::kCosine ? n : 0);
    for (std::size_t i = 0; i < n; ++i) {
      const std::size_t row = L.order[i], rank = static_cast<std::size_t>(L.rank_at_pos[i]);
      std::copy(raw_.begin() + static_cast<std::ptrdiff_t>(row * d),
                raw_.begin() + static_cast<std::ptrdiff_t>((row + 1) * d),
                rv.begin() + static_cast<std::ptrdiff_t>(rank * d));
      if (!rn.empty()) {
        double nn = 0.0;
        for (std::size_t t = 0; t < d; ++t) nn += static_cast<double>(raw_[row * d + t]) * raw_[row * d + t];
        rn[rank] = static_cast<float>(std::sqrt(nn));
      }
    }
    DeviceBuffer<float> drv(rv.size(), im.dev), drn(rn.size(), im.dev);
    drv.copy_from_host(rv.data(), rv.size(), 0, s);
    if (!rn.empty()) drn.copy_from_host(rn.data(), rn.size(), 0, s);
    im.stream.synchronize();
    im.raw_by_rank = std::move(drv);
    im.raw_norms = std::move(drn);
  }
  im.list_rows = std::move(L.order);
  im.max_list = L.max_list;
  im.labels_dirty = true;
}

void GpuIvfPqIndex::on_labels_changed() {
  impl_->labels_dirty = true;
}

std::vector<std::int64_t> GpuIvfPqIndex::probe_lists(MatrixView queries, std::size_t nprobe) const {
  ::warpindex::detail::validate_matrix(queries, dimension(), "queries");
  if (!is_trained()) throw InvalidArgument("IVF: index is not trained");
  const auto q = prepare_queries(queries);
  SearchParams cp;
  cp.k = static_cast<std::int64_t>(std::min(std::max<std::size_t>(nprobe, 1), pq_.ivf.nlist));
  const SearchResult r = impl_->coarse->search(MatrixView{q.data(), queries.rows, dimension()}, cp);
  return std::vector<std::int64_t>(r.ids.begin(), r.ids.end());
}

SearchResult GpuIvfPqIndex::search(MatrixView queries, const SearchParams& params) const {
  ::warpindex::detail::validate_k(params.k);
  ::warpindex::detail::validate_matrix(queries, dimension(), "queries");
  ::warpindex::detail::validate_ivf_params(params);
  Impl& im = *impl_;
  const Metric metric = config_.metric;
  const std::size_t nq = queries.rows, k = static_cast<std::size_t>(params.k), d = dimension(), m = pq_.m;
  const std::size_t kk = params.rerank > 0 ? k * static_cast<std::size_t>(params.rerank) : k;
  if (params.rerank > 0 && !pq_.keep_raw) throw InvalidArgument("rerank needs IvfPqConfig::keep_raw = true");
  const bool gpu_rr = params.rerank > 0 && pq_.rerank_on_gpu;
  const std::size_t kout = gpu_rr ? k : kk;  // rows of the host result
  SearchResult result;
  result.num_queries = nq;
  result.k = kout;
  result.scores.assign(nq * kout, worst_score(metric));
  result.ids.assign(nq * kout, kInvalidId);
  if (nq == 0 || size() == 0 || !is_trained() || params.label_mask == 0) {
    return params.rerank > 0 && !gpu_rr ? rerank_exact(queries, result, k) : result;
  }
  if (!bitonic_topk_supported(static_cast<std::int64_t>(kk)))
    throw NotSupported("GPU IVF-PQ supports k * rerank <= 512");

  const auto qs = prepare_queries(queries);
  const std::size_t nprobe = effective_nprobe(params);
  SearchParams cp;
  cp.k = static_cast<std::int64_t>(nprobe);
  const SearchResult coarse = im.coarse->search(MatrixView{qs.data(), nq, d}, cp);
  std::vector<std::int32_t> probes(nq * nprobe);
  for (std::size_t i = 0; i < probes.size(); ++i) probes[i] = static_cast<std::int32_t>(coarse.ids[i]);
  const bool adaptive = params.adaptive_ratio > 0.0;
  std::vector<std::int32_t> counts(adaptive ? nq : 0);
  for (std::size_t q = 0; q < counts.size(); ++q) {
    counts[q] = static_cast<std::int32_t>(::warpindex::detail::adaptive_probe_count(
        coarse_metric(), coarse.scores.data() + q * nprobe, nprobe, params.adaptive_ratio));
  }
  const bool filtered = !labels_.unfiltered(params.label_mask);

  DeviceGuard guard(im.dev);
  cudaStream_t s = im.stream.get();
  if (filtered && im.labels_dirty) {
    std::vector<std::int32_t> v(im.list_rows.size());
    for (std::size_t i = 0; i < v.size(); ++i) v[i] = labels_.label(im.list_rows[i]);
    DeviceBuffer<std::int32_t> buf(v.size(), im.dev);
    buf.copy_from_host(v.data(), v.size(), 0, s);
    im.stream.synchronize();
    im.list_labels = std::move(buf);
    im.labels_dirty = false;
  }
  const std::int64_t seg = static_cast<std::int64_t>(nprobe) * im.max_list;
  const std::size_t cand = static_cast<std::size_t>(bitonic_candidates(seg, static_cast<std::int64_t>(kk)));
  const std::size_t per_query =
      8 * static_cast<std::size_t>(seg) + 8 * cand + 4 * d + 8 + 4 * nprobe + 12 * kk;
  const std::size_t tile = std::min({nq, std::size_t{65535}, config_.max_workspace_bytes / per_query});
  if (tile == 0)
    throw ResourceLimitExceeded("GPU IVF-PQ: workspace too small; raise max_workspace_bytes or lower nprobe");
  DeviceBuffer<float> d_q(tile * d, im.dev);
  DeviceBuffer<std::int32_t> d_probes(tile * nprobe, im.dev), d_counts(adaptive ? tile : 0, im.dev);
  DeviceBuffer<float> d_ka(tile * static_cast<std::size_t>(seg), im.dev), d_kb(tile * cand, im.dev);
  DeviceBuffer<std::int32_t> d_ra(tile * static_cast<std::size_t>(seg), im.dev), d_rb(tile * cand, im.dev);
  DeviceBuffer<float> d_out_s(tile * kk, im.dev);
  DeviceBuffer<idx_t> d_out_i(tile * kk, im.dev);
  const std::size_t cand2 = gpu_rr ? static_cast<std::size_t>(bitonic_candidates(
                                         static_cast<std::int64_t>(kk), static_cast<std::int64_t>(k)))
                                   : 0;
  DeviceBuffer<float> d_rk(gpu_rr ? tile * kk : 0, im.dev), d_rk2(tile * cand2, im.dev);
  DeviceBuffer<std::int32_t> d_rr(gpu_rr ? tile * kk : 0, im.dev), d_rr2(tile * cand2, im.dev);
  DeviceBuffer<float> d_fin_s(gpu_rr ? tile * k : 0, im.dev);
  DeviceBuffer<idx_t> d_fin_i(gpu_rr ? tile * k : 0, im.dev);
  const std::size_t smem = sizeof(float) * (m * 256 + d + 1);
  const std::int32_t* lbl = filtered ? im.list_labels.data() : nullptr;

  const bool timed = params.collect_timings;
  CudaEvent e0, e1, e2, e3, e4;
  if (timed) result.timings = SearchTimings{0.0, 0.0, 0.0, 0.0, 0};
  for (std::size_t q0 = 0; q0 < nq; q0 += tile) {
    const std::size_t rows = std::min(tile, nq - q0);
    if (timed) e0.record(s);
    d_q.copy_from_host(qs.data() + q0 * d, rows * d, 0, s);
    d_probes.copy_from_host(probes.data() + q0 * nprobe, rows * nprobe, 0, s);
    if (adaptive) d_counts.copy_from_host(counts.data() + q0, rows, 0, s);
    if (timed) e1.record(s);
    const dim3 grid(static_cast<unsigned>(nprobe), static_cast<unsigned>(rows), 1);
    const std::int32_t* cnt = adaptive ? d_counts.data() : nullptr;
    const auto np = static_cast<std::int64_t>(nprobe), dd = static_cast<std::int64_t>(d),
               mm = static_cast<std::int64_t>(m);
    if (metric == Metric::kL2) {
      launch_scan<0>(grid, smem, s, im.codes.data(), im.offsets.data(), im.list_ranks.data(), im.cents.data(),
                     im.cb.data(), d_q.data(), d_probes.data(), np, dd, mm, im.max_list, lbl,
                     params.label_mask, cnt, d_ka.data(), d_ra.data());
    } else if (metric == Metric::kInnerProduct) {
      launch_scan<1>(grid, smem, s, im.codes.data(), im.offsets.data(), im.list_ranks.data(), im.cents.data(),
                     im.cb.data(), d_q.data(), d_probes.data(), np, dd, mm, im.max_list, lbl,
                     params.label_mask, cnt, d_ka.data(), d_ra.data());
    } else {
      launch_scan<2>(grid, smem, s, im.codes.data(), im.offsets.data(), im.list_ranks.data(), im.cents.data(),
                     im.cb.data(), d_q.data(), d_probes.data(), np, dd, mm, im.max_list, lbl,
                     params.label_mask, cnt, d_ka.data(), d_ra.data());
    }
    if (timed) e2.record(s);
    bitonic_reduce_and_gather(metric, d_ka.data(), d_ra.data(), seg, seg, static_cast<std::int64_t>(rows),
                              static_cast<std::int64_t>(kk), im.ids_by_rank.data(), d_ka.data(), d_ra.data(),
                              d_kb.data(), d_rb.data(), d_out_s.data(), d_out_i.data(), s);
    if (gpu_rr) {
      const auto total = static_cast<std::int64_t>(rows * kk);
      const auto blocks =
          static_cast<unsigned>(std::min<std::int64_t>((total + kThreads - 1) / kThreads, 4096));
      rank_of_ids_kernel<<<blocks, kThreads, 0, s>>>(d_out_i.data(), total, im.ids_by_rank.data(),
                                                     static_cast<std::int64_t>(registry_.size()),
                                                     d_rr.data());
      WARPINDEX_CUDA_CHECK_LAUNCH();
      const auto kkl = static_cast<std::int64_t>(kk);
      if (metric == Metric::kL2) {
        rerank_kernel<0><<<static_cast<unsigned>(rows), kThreads, 0, s>>>(
            im.raw_by_rank.data(), nullptr, d_q.data(), d_rr.data(), kkl, dd, d_rk.data());
      } else if (metric == Metric::kInnerProduct) {
        rerank_kernel<1><<<static_cast<unsigned>(rows), kThreads, 0, s>>>(
            im.raw_by_rank.data(), nullptr, d_q.data(), d_rr.data(), kkl, dd, d_rk.data());
      } else {
        rerank_kernel<2><<<static_cast<unsigned>(rows), kThreads, 0, s>>>(
            im.raw_by_rank.data(), im.raw_norms.data(), d_q.data(), d_rr.data(), kkl, dd, d_rk.data());
      }
      WARPINDEX_CUDA_CHECK_LAUNCH();
      bitonic_reduce_and_gather(metric, d_rk.data(), d_rr.data(), kkl, kkl, static_cast<std::int64_t>(rows),
                                static_cast<std::int64_t>(k), im.ids_by_rank.data(), d_rk.data(), d_rr.data(),
                                d_rk2.data(), d_rr2.data(), d_fin_s.data(), d_fin_i.data(), s);
    }
    if (timed) e3.record(s);
    if (gpu_rr) {
      d_fin_s.copy_to_host(result.scores.data() + q0 * k, rows * k, 0, s);
      d_fin_i.copy_to_host(result.ids.data() + q0 * k, rows * k, 0, s);
    } else {
      d_out_s.copy_to_host(result.scores.data() + q0 * kk, rows * kk, 0, s);
      d_out_i.copy_to_host(result.ids.data() + q0 * kk, rows * kk, 0, s);
    }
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
  return params.rerank > 0 && !gpu_rr ? rerank_exact(queries, result, k) : result;
}

IndexStats GpuIvfPqIndex::stats() const {
  IndexStats st = IvfPqBase::stats();
  const Impl& im = *impl_;
  st.device_bytes = im.raw_by_rank.bytes() + im.raw_norms.bytes() + im.cents.bytes() + im.cb.bytes() +
                    im.codes.bytes() + im.offsets.bytes() + im.list_ranks.bytes() + im.list_labels.bytes() +
                    im.ids_by_rank.bytes() + (im.coarse ? im.coarse->stats().device_bytes : 0);
  return st;
}

}  // namespace warpindex::cuda
