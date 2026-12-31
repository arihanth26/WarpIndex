// SPDX-License-Identifier: MIT
//
// GPU IVF-Flat index. See gpu_ivf_flat_index.hpp for the design.
//
// Two storage modes:
//   * resident (gpu_cache_bytes == 0): all lists on the GPU (FP32 or FP16);
//   * GPU list cache (Phase 4, gpu_cache_bytes > 0): lists in pinned host
//     memory, a paged arena on the GPU (pages of 64 rows); each search is
//     split into query chunks whose probed lists fit the arena, missing lists
//     are copied in (evicting by LRU, GDSF or LRU around a pinned static set).
// The scan kernel addresses lists through per-list (begin, length) tables, so
// both modes share it.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <mutex>
#include <numeric>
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
// Paged (GPU list cache): row i of `list` lives at arena row
// page_table[page_start[list] + i / kPageRows] * kPageRows + i % kPageRows.
constexpr std::int64_t kPageRows = 64;

// Moves staged pages into the cache arena: staging page j -> arena page
// dst_page[j]. Lists are staged page-aligned with one host->device copy per
// array, so a miss costs a few large copies instead of several per page.
__global__ void scatter_pages_kernel(const std::int32_t* __restrict__ dst_page, std::int64_t d,
                                     const float* __restrict__ s_vecs,
                                     const std::int32_t* __restrict__ s_ranks,
                                     const float* __restrict__ s_norms, float* __restrict__ a_vecs,
                                     std::int32_t* __restrict__ a_ranks, float* __restrict__ a_norms) {
  const std::int64_t src = static_cast<std::int64_t>(blockIdx.x) * kPageRows;
  const std::int64_t dst = static_cast<std::int64_t>(dst_page[blockIdx.x]) * kPageRows;
  const std::int64_t n = kPageRows * d;
  for (std::int64_t i = threadIdx.x; i < n; i += blockDim.x) a_vecs[dst * d + i] = s_vecs[src * d + i];
  for (std::int64_t i = threadIdx.x; i < kPageRows; i += blockDim.x) {
    a_ranks[dst + i] = s_ranks[src + i];
    if (s_norms != nullptr) a_norms[dst + i] = s_norms[src + i];
  }
}

template <Metric M, typename T>
__global__ void __launch_bounds__(kScanThreads)
    ivf_scan_kernel(const std::int32_t* __restrict__ page_start, const std::int32_t* __restrict__ page_table,
                    const T* __restrict__ vecs, const float* __restrict__ norms,
                    const std::int64_t* __restrict__ list_beg, const std::int32_t* __restrict__ list_len,
                    const std::int32_t* __restrict__ list_ranks, const float* __restrict__ queries,
                    const float* __restrict__ qnorms, const std::int32_t* __restrict__ probes,
                    std::int64_t nprobe, std::int64_t d, std::int64_t max_list,
                    const std::int32_t* __restrict__ labels, std::uint64_t mask,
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
  const std::int64_t beg = list_beg[list], len = list_len[list];
  const float* qv = queries + q * d;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;

  for (std::int64_t i = warp; i < len; i += kScanWarps) {
    const std::int64_t row =
        page_table != nullptr
            ? static_cast<std::int64_t>(page_table[page_start[list] + i / kPageRows]) * kPageRows +
                  i % kPageRows
            : beg + i;
    const T* v = vecs + row * d;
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
        const std::int32_t l = labels[row];
        keep = l >= 0 && ((mask >> l) & 1u) != 0;
      }
      if (!keep) {
        out_k[base + i] = sentinel;
        out_r[base + i] = kScanNoRank;
      } else {
        float s = acc;
        if (M == Metric::kCosine) {
          const float denom = qnorms[q] * norms[row];
          s = denom == 0.0f ? 0.0f : s / denom;
        }
        out_k[base + i] = s == 0.0f ? 0.0f : s;
        out_r[base + i] = list_ranks[row];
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

// Pinned host array (GPU list cache staging).
template <typename T>
struct Pinned {
  T* ptr = nullptr;
  std::size_t n = 0;
  Pinned() = default;
  explicit Pinned(std::size_t count) : n(count) {
    if (n)
      WARPINDEX_CUDA_CHECK(
          cudaHostAlloc(reinterpret_cast<void**>(&ptr), n * sizeof(T), cudaHostAllocDefault));
  }
  ~Pinned() {
    if (ptr) (void)cudaFreeHost(ptr);
  }
  Pinned(Pinned&& o) noexcept : ptr(o.ptr), n(o.n) {
    o.ptr = nullptr;
    o.n = 0;
  }
  Pinned& operator=(Pinned&& o) noexcept {
    if (this != &o) {
      if (ptr) (void)cudaFreeHost(ptr);
      ptr = o.ptr;
      n = o.n;
      o.ptr = nullptr;
      o.n = 0;
    }
    return *this;
  }
  Pinned(const Pinned&) = delete;
  Pinned& operator=(const Pinned&) = delete;
};

// ---- In-scan selection (k <= 64): one block per (query, probe) keeps its best
// kslot candidates in shared memory and writes only those, instead of one slot
// per list row. Rows are scored in rounds of up to kSelBuf - kslot; after each
// round the buffer is bitonic-sorted (better first, ties -> smaller rank) and
// the first kslot entries are kept.
constexpr int kSelBuf = 1024;
constexpr int kSelMaxK = 64;

template <bool Higher>
__device__ __forceinline__ bool sel_before(float a, std::int32_t ra, float b, std::int32_t rb) {
  if (a != b) return Higher ? a > b : a < b;
  return ra < rb;
}

template <bool Higher>
__device__ void sel_sort(float* sk, std::int32_t* sr, int n) {  // n: power of two <= kSelBuf
  for (int size = 2; size <= n; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      for (int t = threadIdx.x; t < n / 2; t += blockDim.x) {
        const int i = 2 * stride * (t / stride) + (t % stride), j = i + stride;
        const bool forward = (i & size) == 0;
        const bool sw = forward ? sel_before<Higher>(sk[j], sr[j], sk[i], sr[i])
                                : sel_before<Higher>(sk[i], sr[i], sk[j], sr[j]);
        if (sw) {
          const float tk = sk[i];
          sk[i] = sk[j];
          sk[j] = tk;
          const std::int32_t tr = sr[i];
          sr[i] = sr[j];
          sr[j] = tr;
        }
      }
      __syncthreads();
    }
  }
}

// ---- Phase 12: tag predicates -------------------------------------------------
// Per list row: a 64-bit signature (OR of each tag's two hashed bits) and the
// sorted tag list (CSR). A query (AND of up to kMaxQueryTags tags, sorted,
// -1 padded) first tests the signature, then binary-searches each tag.
struct TagArgs {
  const std::uint64_t* sig = nullptr;
  const std::int64_t* tag_ptr = nullptr;
  const std::int32_t* tag_vals = nullptr;
  const std::int32_t* qtags = nullptr;  // rows x stride (tile-local query index)
  const std::uint64_t* qsig = nullptr;
  int stride = 0;
};

__device__ __forceinline__ bool row_has_tags(const TagArgs& t, std::int64_t row, std::int64_t q) {
  if (t.qtags == nullptr) return true;
  const std::uint64_t qs = t.qsig[q];
  if ((t.sig[row] & qs) != qs) return false;
  const std::int64_t b = t.tag_ptr[row], e = t.tag_ptr[row + 1];
  for (int i = 0; i < t.stride; ++i) {
    const std::int32_t want = t.qtags[q * t.stride + i];
    if (want < 0) break;
    std::int64_t lo = b, hi = e;
    while (lo < hi) {
      const std::int64_t mid = (lo + hi) / 2;
      if (t.tag_vals[mid] < want) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    if (lo == e || t.tag_vals[lo] != want) return false;
  }
  return true;
}

// Scores `len` rows (row_of(i) gives the storage row) against query q and keeps
// the best kslot in sk/sr[0, kslot), best first. Rows failing the label mask or
// the tag predicate are skipped before their distance is computed.
template <Metric M, typename T, typename RowOf>
__device__ void select_best_rows(RowOf row_of, std::int64_t len, const T* __restrict__ vecs,
                                 const float* __restrict__ norms, const std::int32_t* __restrict__ list_ranks,
                                 const float* __restrict__ qv, float qnorm, std::int64_t d, int kslot,
                                 const std::int32_t* __restrict__ labels, std::uint64_t mask,
                                 const TagArgs& tags, std::int64_t q, float* sk, std::int32_t* sr) {
  constexpr bool kHigher = M != Metric::kL2;
  const float sentinel = kHigher ? -INFINITY : INFINITY;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const std::int64_t round = kSelBuf - kslot;
  for (std::int64_t r0 = 0; r0 < len; r0 += round) {
    const std::int64_t cnt = len - r0 < round ? len - r0 : round;
    for (std::int64_t t = warp; t < cnt; t += kScanWarps) {
      const std::int64_t row = row_of(r0 + t);
      int ok = 1;
      if (lane == 0) {
        if (labels != nullptr) {
          const std::int32_t l = labels[row];
          ok = l >= 0 && ((mask >> l) & 1u) != 0;
        }
        if (ok) ok = row_has_tags(tags, row, q) ? 1 : 0;
      }
      ok = __shfl_sync(0xffffffffu, ok, 0);
      if (!ok) {
        if (lane == 0) {
          sk[kslot + t] = sentinel;
          sr[kslot + t] = kScanNoRank;
        }
        continue;
      }
      const T* v = vecs + row * d;
      float acc = 0.0f;
      for (std::int64_t j = lane; j < d; j += 32) {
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
        float sc = acc;
        if (M == Metric::kCosine) {
          const float denom = qnorm * norms[row];
          sc = denom == 0.0f ? 0.0f : sc / denom;
        }
        sk[kslot + t] = sc == 0.0f ? 0.0f : sc;
        sr[kslot + t] = list_ranks[row];
      }
    }
    __syncthreads();
    int n = 1;
    while (n < kslot + cnt) n <<= 1;
    sel_sort<kHigher>(sk, sr, n);
    for (int i = kslot + threadIdx.x; i < n; i += blockDim.x) {  // clear for the next round
      sk[i] = sentinel;
      sr[i] = kScanNoRank;
    }
    __syncthreads();
  }
}

template <Metric M, typename T>
__global__ void __launch_bounds__(kScanThreads)
    ivf_scan_select_kernel(const std::int32_t* __restrict__ page_start,
                           const std::int32_t* __restrict__ page_table, const T* __restrict__ vecs,
                           const float* __restrict__ norms, const std::int64_t* __restrict__ list_beg,
                           const std::int32_t* __restrict__ list_len,
                           const std::int32_t* __restrict__ list_ranks, const float* __restrict__ queries,
                           const float* __restrict__ qnorms, const std::int32_t* __restrict__ probes,
                           std::int64_t nprobe, std::int64_t d, int kslot,
                           const std::int32_t* __restrict__ labels, std::uint64_t mask,
                           const std::int32_t* __restrict__ counts, TagArgs tags, float* __restrict__ out_k,
                           std::int32_t* __restrict__ out_r) {
  constexpr bool kHigher = M != Metric::kL2;
  const float sentinel = kHigher ? -INFINITY : INFINITY;
  __shared__ float sk[kSelBuf];
  __shared__ std::int32_t sr[kSelBuf];
  const std::int64_t q = blockIdx.y, p = blockIdx.x;
  const std::int64_t base = (q * nprobe + p) * kslot;
  for (int i = threadIdx.x; i < kSelBuf; i += blockDim.x) {
    sk[i] = sentinel;
    sr[i] = kScanNoRank;
  }
  __syncthreads();
  if (!(counts != nullptr && p >= counts[q])) {
    const std::int32_t list = probes[q * nprobe + p];
    const std::int64_t beg = list_beg[list], len = list_len[list];
    auto row_of = [=](std::int64_t i) -> std::int64_t {
      return page_table != nullptr
                 ? static_cast<std::int64_t>(page_table[page_start[list] + i / kPageRows]) * kPageRows +
                       i % kPageRows
                 : beg + i;
    };
    select_best_rows<M>(row_of, len, vecs, norms, list_ranks, queries + q * d,
                        qnorms != nullptr ? qnorms[q] : 0.0f, d, kslot, labels, mask, tags, q, sk, sr);
  }
  for (int i = threadIdx.x; i < kslot; i += blockDim.x) {
    out_k[base + i] = sk[i];
    out_r[base + i] = sr[i];
  }
}

// Phase 12 exact path: answers tile query ex_q[e] from the rows of its shortest
// tag posting list (list-order positions), split over up to nprobe blocks.
template <Metric M, typename T>
__global__ void __launch_bounds__(kScanThreads)
    tag_exact_kernel(const T* __restrict__ vecs, const float* __restrict__ norms,
                     const std::int32_t* __restrict__ list_ranks, const float* __restrict__ queries,
                     const float* __restrict__ qnorms, std::int64_t d, int kslot, std::int64_t nprobe,
                     const std::int32_t* __restrict__ post_rows, const std::int64_t* __restrict__ ex_beg,
                     const std::int64_t* __restrict__ ex_len, const std::int32_t* __restrict__ ex_q,
                     const std::int32_t* __restrict__ labels, std::uint64_t mask, TagArgs tags,
                     float* __restrict__ out_k, std::int32_t* __restrict__ out_r) {
  constexpr bool kHigher = M != Metric::kL2;
  const float sentinel = kHigher ? -INFINITY : INFINITY;
  __shared__ float sk[kSelBuf];
  __shared__ std::int32_t sr[kSelBuf];
  for (int i = threadIdx.x; i < kSelBuf; i += blockDim.x) {
    sk[i] = sentinel;
    sr[i] = kScanNoRank;
  }
  __syncthreads();
  // Block (p, e) scans part p of exact query e's posting list; parts use the
  // query's probe segments (the scan left them empty), so the usual merge over
  // nprobe * kslot candidates combines them.
  const std::int64_t e = blockIdx.y, p = blockIdx.x;
  const std::int64_t q = ex_q[e], len = ex_len[e];
  std::int64_t nseg = (len + 1023) / 1024;  // about 1K rows per block, at most nprobe blocks
  nseg = nseg < 1 ? 1 : (nseg > nprobe ? nprobe : nseg);
  if (p >= nseg) return;  // segment already holds sentinels
  const std::int64_t chunk = (len + nseg - 1) / nseg;
  const std::int64_t lo = p * chunk, hi = lo + chunk < len ? lo + chunk : len;
  const std::int64_t beg = ex_beg[e] + lo;
  auto row_of = [=](std::int64_t i) -> std::int64_t { return post_rows[beg + i]; };
  select_best_rows<M>(row_of, hi > lo ? hi - lo : 0, vecs, norms, list_ranks, queries + q * d,
                      qnorms != nullptr ? qnorms[q] : 0.0f, d, kslot, labels, mask, tags, q, sk, sr);
  const std::int64_t base = (q * nprobe + p) * kslot;
  for (int i = threadIdx.x; i < kslot; i += blockDim.x) {
    out_k[base + i] = sk[i];
    out_r[base + i] = sr[i];
  }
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
  // Search scratch kept across calls (grow-only, see reuse_buffer); searches
  // hold ws_mutex, so concurrent searches on one index serialise (they share
  // one stream anyway).
  struct Workspace {
    DeviceBuffer<float> d_q;
    DeviceBuffer<float> d_qn;
    DeviceBuffer<std::int32_t> d_probes;
    DeviceBuffer<std::int32_t> d_counts;
    DeviceBuffer<float> d_ka;
    DeviceBuffer<float> d_kb;
    DeviceBuffer<std::int32_t> d_ra;
    DeviceBuffer<std::int32_t> d_rb;
    DeviceBuffer<float> d_out_s;
    DeviceBuffer<idx_t> d_out_i;
    DeviceBuffer<std::int32_t> d_qtags, d_exq;
    DeviceBuffer<std::uint64_t> d_qsig;
    DeviceBuffer<std::int64_t> d_exb, d_exl;
  } ws;
  std::mutex ws_mutex;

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
  std::vector<std::size_t> list_rows;   // list position -> store row
  std::vector<std::size_t> sizes;       // vectors per list
  std::vector<std::int64_t> h_offsets;  // nlist + 1 (list positions)
  DeviceBuffer<float> vecs, norms;      // list order (resident mode; vecs empty when FP16)
  DeviceBuffer<std::uint16_t> vecs16;   // list order, FP16 bits (resident mode)
  DeviceBuffer<std::int64_t> list_beg;  // nlist: start row of each list (resident or arena)
  DeviceBuffer<std::int32_t> list_len;  // nlist
  DeviceBuffer<std::int32_t> list_ranks;
  DeviceBuffer<idx_t> ids_by_rank;
  DeviceBuffer<std::int32_t> list_labels;
  bool labels_dirty = true;
  // ---- Phase 12: tags. Host CSR per insertion row (sorted, unique); device
  // copies in list order, rebuilt lazily (tags_dirty) after add / set_tags.
  std::vector<std::int64_t> row_tag_ptr{0};
  std::vector<std::int32_t> row_tag_vals;
  bool has_tags = false, tags_dirty = true;
  DeviceBuffer<std::int64_t> d_tag_ptr;
  DeviceBuffer<std::int32_t> d_tag_vals;
  DeviceBuffer<std::uint64_t> d_sig;
  DeviceBuffer<std::int32_t> d_post_rows;   // per tag: list positions, ascending
  std::vector<std::int64_t> h_post_ptr{0};  // vocab + 1
  std::vector<std::int64_t> h_tlc_ptr{0};   // per tag: (list, count) pairs, by list
  std::vector<std::int32_t> h_tlc_list, h_tlc_cnt;
  void extend_tag_rows() {
    while (row_tag_ptr.size() < store.size() + 1) row_tag_ptr.push_back(row_tag_ptr.back());
  }
  std::size_t tag_vocab() const noexcept { return h_post_ptr.size() - 1; }
  std::int64_t posting_len(std::int32_t t) const noexcept {
    return t >= 0 && static_cast<std::size_t>(t) < tag_vocab() ? h_post_ptr[t + 1] - h_post_ptr[t] : 0;
  }
  std::int32_t tag_list_count(std::int32_t t, std::int32_t list) const noexcept {
    if (t < 0 || static_cast<std::size_t>(t) >= tag_vocab()) return 0;
    const auto b = h_tlc_list.begin() + h_tlc_ptr[t], e = h_tlc_list.begin() + h_tlc_ptr[t + 1];
    const auto it = std::lower_bound(b, e, list);
    return it != e && *it == list ? h_tlc_cnt[static_cast<std::size_t>(it - h_tlc_list.begin())] : 0;
  }
  void upload_tags();
  std::int64_t max_list = 0;

  // ---- GPU list cache (gpu_cache_bytes > 0): paged arena ----
  // Lists are split into pages of kPageRows rows; a list's pages may sit
  // anywhere in the arena (page table), so uneven list sizes waste at most
  // one partial page per list.
  bool cached() const noexcept { return ivf.gpu_cache_bytes > 0; }
  Pinned<float> h_vecs, h_norms;  // list order, pinned
  Pinned<std::int32_t> h_ranks;
  std::size_t pages = 0;                // arena capacity in pages
  DeviceBuffer<float> a_vecs, a_norms;  // arena: pages x kPageRows rows
  DeviceBuffer<std::int32_t> a_ranks;
  std::vector<std::int32_t> page_start;    // nlist + 1: first page-table entry of each list
  std::vector<std::int32_t> h_page_table;  // per list page: arena page or -1
  DeviceBuffer<std::int32_t> d_page_start, d_page_table;
  // Staging for misses (page-aligned lists), flushed by scatter_pages_kernel.
  DeviceBuffer<float> s_vecs, s_norms;
  DeviceBuffer<std::int32_t> s_ranks, d_stage_dst;
  std::vector<std::int32_t> stage_dst;
  std::size_t stage_pages = 0, stage_used = 0;
  std::vector<std::int32_t> free_pages;
  std::vector<char> resident, pinned;
  std::vector<std::uint64_t> last_use;
  std::vector<double> freq, prio;
  std::size_t pinned_pages = 0, pinned_count = 0;
  double clock = 0.0;
  std::uint64_t tick = 0;
  IvfCacheStats cstats;

  std::size_t list_pages(std::size_t l) const noexcept {
    return static_cast<std::size_t>(page_start[l + 1] - page_start[l]);
  }
  std::size_t d() const noexcept { return config.dimension; }
  bool cosine() const noexcept { return config.metric == Metric::kCosine; }
  void rebuild();
  void setup_cache();
  void load_list(std::size_t list, cudaStream_t s);
  void flush_stage(cudaStream_t s);
  void evict_list(std::size_t list);
  bool make_room(std::size_t need_pages, const std::vector<char>& needed);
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
  std::vector<float> ln;
  if (cosine()) {
    ln.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
      double nn = 0.0;
      for (std::size_t j = 0; j < d(); ++j) nn += static_cast<double>(lv[i * d() + j]) * lv[i * d() + j];
      ln[i] = static_cast<float>(std::sqrt(nn));
    }
  }
  std::vector<std::int32_t> lens(nlist);
  for (std::size_t l = 0; l < nlist; ++l) lens[l] = static_cast<std::int32_t>(L.sizes[l]);
  DeviceBuffer<std::int32_t> nlen(nlist, dev), nr(cached() ? 0 : n, dev);
  DeviceBuffer<idx_t> ni(n, dev);
  nlen.copy_from_host(lens.data(), nlist, 0, s);
  ni.copy_from_host(L.ids_by_rank.data(), n, 0, s);
  if (!cached()) {
    DeviceBuffer<float> nv(ivf.fp16_storage ? 0 : n * d(), dev), nn(cosine() ? n : 0, dev);
    DeviceBuffer<std::uint16_t> nv16(ivf.fp16_storage ? n * d() : 0, dev);
    DeviceBuffer<std::int64_t> nb(nlist, dev);
    std::vector<std::uint16_t> lv16;
    if (ivf.fp16_storage) {
      lv16.resize(lv.size());
      for (std::size_t i = 0; i < lv.size(); ++i) {
        lv16[i] = float_to_half_bits(lv[i]);
        lv[i] = half_bits_to_float(lv16[i]);  // norms of the stored (rounded) vectors
      }
      nv16.copy_from_host(lv16.data(), lv16.size(), 0, s);
      if (cosine()) {
        for (std::size_t i = 0; i < n; ++i) {
          double nn2 = 0.0;
          for (std::size_t j = 0; j < d(); ++j) nn2 += static_cast<double>(lv[i * d() + j]) * lv[i * d() + j];
          ln[i] = static_cast<float>(std::sqrt(nn2));
        }
      }
    } else {
      nv.copy_from_host(lv.data(), lv.size(), 0, s);
    }
    if (cosine()) nn.copy_from_host(ln.data(), n, 0, s);
    nb.copy_from_host(L.offsets.data(), nlist, 0, s);
    nr.copy_from_host(L.rank_at_pos.data(), n, 0, s);
    stream.synchronize();  // host staging vectors must outlive the copies
    vecs = std::move(nv);
    vecs16 = std::move(nv16);
    norms = std::move(nn);
    list_beg = std::move(nb);
    list_ranks = std::move(nr);
  } else {
    stream.synchronize();
    Pinned<float> hv(n * d()), hn(cosine() ? n : 0);
    Pinned<std::int32_t> hr(n);
    std::copy(lv.begin(), lv.end(), hv.ptr);
    if (cosine()) std::copy(ln.begin(), ln.end(), hn.ptr);
    std::copy(L.rank_at_pos.begin(), L.rank_at_pos.end(), hr.ptr);
    h_vecs = std::move(hv);
    h_norms = std::move(hn);
    h_ranks = std::move(hr);
  }
  list_len = std::move(nlen);
  ids_by_rank = std::move(ni);
  list_rows = std::move(L.order);
  sizes = std::move(L.sizes);
  h_offsets = std::move(L.offsets);
  max_list = L.max_list;
  labels_dirty = true;
  tags_dirty = true;
  if (cached()) setup_cache();
}

void GpuIvfFlatIndex::Impl::setup_cache() {
  const std::size_t nlist = ivf.nlist;
  const std::size_t row_bytes = d() * sizeof(float) + sizeof(std::int32_t) + (cosine() ? sizeof(float) : 0);
  const std::size_t page_bytes = static_cast<std::size_t>(kPageRows) * row_bytes;
  pages = ivf.gpu_cache_bytes / page_bytes;
  if (pages == 0) {
    throw ResourceLimitExceeded("GPU list cache: gpu_cache_bytes is smaller than one page (" +
                                std::to_string(page_bytes) + " bytes)");
  }
  page_start.assign(nlist + 1, 0);
  for (std::size_t l = 0; l < nlist; ++l) {
    page_start[l + 1] = page_start[l] + static_cast<std::int32_t>((sizes[l] + kPageRows - 1) / kPageRows);
  }
  const std::size_t total_list_pages = static_cast<std::size_t>(page_start[nlist]);
  pages = std::min(pages, std::max<std::size_t>(total_list_pages, 1));  // never more than the whole index
  const std::size_t rows = pages * static_cast<std::size_t>(kPageRows);
  a_vecs = DeviceBuffer<float>(rows * d(), dev);
  a_norms = DeviceBuffer<float>(cosine() ? rows : 0, dev);
  a_ranks = DeviceBuffer<std::int32_t>(rows, dev);
  list_beg = DeviceBuffer<std::int64_t>(nlist, dev);
  std::vector<std::int64_t> zeros(nlist, 0);
  list_beg.copy_from_host(zeros.data(), nlist, 0, stream.get());
  d_page_start = DeviceBuffer<std::int32_t>(nlist + 1, dev);
  d_page_start.copy_from_host(page_start.data(), nlist + 1, 0, stream.get());
  h_page_table.assign(std::max<std::size_t>(total_list_pages, 1), -1);
  d_page_table = DeviceBuffer<std::int32_t>(h_page_table.size(), dev);
  std::size_t max_lp = 1;
  for (std::size_t l = 0; l < nlist; ++l) max_lp = std::max(max_lp, list_pages(l));
  stage_pages = std::max(max_lp, std::min<std::size_t>(pages, 128));
  const std::size_t srows = stage_pages * static_cast<std::size_t>(kPageRows);
  s_vecs = DeviceBuffer<float>(srows * d(), dev);
  s_norms = DeviceBuffer<float>(cosine() ? srows : 0, dev);
  s_ranks = DeviceBuffer<std::int32_t>(srows, dev);
  d_stage_dst = DeviceBuffer<std::int32_t>(stage_pages, dev);
  stage_dst.assign(stage_pages, 0);
  stage_used = 0;
  free_pages.resize(pages);
  for (std::size_t i = 0; i < pages; ++i) free_pages[i] = static_cast<std::int32_t>(pages - 1 - i);
  resident.assign(nlist, 0);
  pinned.assign(nlist, 0);
  last_use.assign(nlist, 0);
  freq.assign(nlist, 0.0);
  prio.assign(nlist, 0.0);
  pinned_pages = pinned_count = 0;
  clock = 0.0;
  cstats = IvfCacheStats{};
  cstats.slots = pages;
  stream.synchronize();
}

void GpuIvfFlatIndex::Impl::evict_list(std::size_t l) {
  for (std::int32_t e = page_start[l]; e < page_start[l + 1]; ++e) {
    free_pages.push_back(h_page_table[static_cast<std::size_t>(e)]);
    h_page_table[static_cast<std::size_t>(e)] = -1;
  }
  resident[l] = 0;
  if (ivf.cache_policy == "gdsf") clock = std::max(clock, prio[l]);
}

// Copies list `l` into free pages (caller ensured enough are free).
void GpuIvfFlatIndex::Impl::load_list(std::size_t l, cudaStream_t s) {
  const std::size_t beg = static_cast<std::size_t>(h_offsets[l]), len = sizes[l];
  const std::size_t lp = list_pages(l);
  if (stage_used + lp > stage_pages) flush_stage(s);
  const std::size_t at = stage_used * static_cast<std::size_t>(kPageRows);
  s_vecs.copy_from_host(h_vecs.ptr + beg * d(), len * d(), at * d(), s);
  s_ranks.copy_from_host(h_ranks.ptr + beg, len, at, s);
  if (cosine()) s_norms.copy_from_host(h_norms.ptr + beg, len, at, s);
  for (std::int32_t e = page_start[l]; e < page_start[l + 1]; ++e) {
    const std::int32_t pg = free_pages.back();
    free_pages.pop_back();
    h_page_table[static_cast<std::size_t>(e)] = pg;
    stage_dst[stage_used++] = pg;
  }
  resident[l] = 1;
  cstats.bytes_h2d += len * (d() * sizeof(float) + sizeof(std::int32_t) + (cosine() ? sizeof(float) : 0));
}

// Scatters staged pages into the arena (same stream, so the staging buffer
// is safely reused by later copies).
void GpuIvfFlatIndex::Impl::flush_stage(cudaStream_t s) {
  if (stage_used == 0) return;
  d_stage_dst.copy_from_host(stage_dst.data(), stage_used, 0, s);
  scatter_pages_kernel<<<static_cast<unsigned>(stage_used), 256, 0, s>>>(
      d_stage_dst.data(), static_cast<std::int64_t>(d()), s_vecs.data(), s_ranks.data(),
      cosine() ? s_norms.data() : nullptr, a_vecs.data(), a_ranks.data(),
      cosine() ? a_norms.data() : nullptr);
  WARPINDEX_CUDA_CHECK(cudaGetLastError());
  stage_used = 0;
}

// Evicts resident, unneeded, unpinned lists (policy order) until `need_pages`
// pages are free. Returns false if that is impossible.
bool GpuIvfFlatIndex::Impl::make_room(std::size_t need_pages, const std::vector<char>& needed) {
  while (free_pages.size() < need_pages) {
    std::size_t best = ivf.nlist;
    for (std::size_t l = 0; l < ivf.nlist; ++l) {
      if (!resident[l] || needed[l] || pinned[l]) continue;
      if (best == ivf.nlist) {
        best = l;
        continue;
      }
      const bool better =
          ivf.cache_policy == "gdsf" ? (prio[l] < prio[best]) : (last_use[l] < last_use[best]);
      if (better) best = l;
    }
    if (best == ivf.nlist) return false;
    evict_list(best);
  }
  return true;
}

namespace {
std::uint64_t tag_sig(std::int32_t t) {  // two hashed bits per tag (splitmix64)
  std::uint64_t z = static_cast<std::uint64_t>(t) + 0x9E3779B97F4A7C15ull;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  z ^= z >> 31;
  return (std::uint64_t{1} << (z & 63u)) | (std::uint64_t{1} << ((z >> 6) & 63u));
}
}  // namespace

void GpuIvfFlatIndex::Impl::upload_tags() {
  if (!tags_dirty) return;
  extend_tag_rows();
  const std::size_t n = list_rows.size();
  std::vector<std::int64_t> tp(n + 1, 0);
  for (std::size_t p = 0; p < n; ++p) {
    const std::size_t r = static_cast<std::size_t>(list_rows[p]);
    tp[p + 1] = tp[p] + (row_tag_ptr[r + 1] - row_tag_ptr[r]);
  }
  const std::size_t nnz = static_cast<std::size_t>(tp[n]);
  std::vector<std::int32_t> tv(nnz);
  std::vector<std::uint64_t> sig(n, 0);
  std::int32_t vmax = -1;
  for (std::size_t p = 0; p < n; ++p) {
    const std::size_t r = static_cast<std::size_t>(list_rows[p]);
    std::int64_t o = tp[p];
    for (std::int64_t j = row_tag_ptr[r]; j < row_tag_ptr[r + 1]; ++j) {
      const std::int32_t t = row_tag_vals[static_cast<std::size_t>(j)];
      tv[static_cast<std::size_t>(o++)] = t;
      sig[p] |= tag_sig(t);
      vmax = std::max(vmax, t);
    }
  }
  const std::size_t vocab = static_cast<std::size_t>(vmax + 1);
  // Posting lists: list positions per tag, ascending (lists are contiguous, so
  // the positions of one tag are grouped by list).
  h_post_ptr.assign(vocab + 1, 0);
  for (std::int32_t t : tv) ++h_post_ptr[static_cast<std::size_t>(t) + 1];
  for (std::size_t t = 0; t < vocab; ++t) h_post_ptr[t + 1] += h_post_ptr[t];
  std::vector<std::int32_t> post(nnz);
  {
    std::vector<std::int64_t> cur(h_post_ptr.begin(), h_post_ptr.end() - 1);
    for (std::size_t p = 0; p < n; ++p) {
      for (std::int64_t j = tp[p]; j < tp[p + 1]; ++j) {
        post[static_cast<std::size_t>(cur[static_cast<std::size_t>(tv[static_cast<std::size_t>(j)])]++)] =
            static_cast<std::int32_t>(p);
      }
    }
  }
  // Per tag: (list, count) runs, ascending list id.
  h_tlc_ptr.assign(vocab + 1, 0);
  h_tlc_list.clear();
  h_tlc_cnt.clear();
  for (std::size_t t = 0; t < vocab; ++t) {
    std::int32_t cur_list = -1;
    for (std::int64_t j = h_post_ptr[t]; j < h_post_ptr[t + 1]; ++j) {
      const std::size_t pos = static_cast<std::size_t>(post[static_cast<std::size_t>(j)]);
      const std::int32_t l = list_of[static_cast<std::size_t>(list_rows[pos])];
      if (l != cur_list) {
        h_tlc_list.push_back(l);
        h_tlc_cnt.push_back(0);
        cur_list = l;
      }
      ++h_tlc_cnt.back();
    }
    h_tlc_ptr[t + 1] = static_cast<std::int64_t>(h_tlc_list.size());
  }
  DeviceGuard guard(dev);
  cudaStream_t s = stream.get();
  d_tag_ptr = DeviceBuffer<std::int64_t>(n + 1, dev);
  d_tag_ptr.copy_from_host(tp.data(), n + 1, 0, s);
  d_tag_vals = DeviceBuffer<std::int32_t>(std::max<std::size_t>(nnz, 1), dev);
  if (nnz) d_tag_vals.copy_from_host(tv.data(), nnz, 0, s);
  d_sig = DeviceBuffer<std::uint64_t>(std::max<std::size_t>(n, 1), dev);
  if (n) d_sig.copy_from_host(sig.data(), n, 0, s);
  d_post_rows = DeviceBuffer<std::int32_t>(std::max<std::size_t>(nnz, 1), dev);
  if (nnz) d_post_rows.copy_from_host(post.data(), nnz, 0, s);
  stream.synchronize();
  tags_dirty = false;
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

void GpuIvfFlatIndex::set_tags(IdView ids, const std::int64_t* indptr, const std::int32_t* tags) {
  Impl& im = *impl_;
  if (ids.size == 0) return;
  if (ids.data == nullptr || indptr == nullptr) throw InvalidArgument("set_tags: null ids or indptr");
  for (std::size_t i = 0; i < ids.size; ++i) {
    if (indptr[i + 1] < indptr[i]) throw InvalidArgument("set_tags: indptr must be non-decreasing");
  }
  if (indptr[ids.size] > indptr[0] && tags == nullptr) throw InvalidArgument("set_tags: null tags");
  for (std::int64_t j = indptr[0]; j < indptr[ids.size]; ++j) {
    if (tags[j] < 0) throw InvalidArgument("set_tags: tag ids must be >= 0");
  }
  im.extend_tag_rows();
  const std::size_t n = im.store.size();
  std::vector<std::int64_t> repl(n, -1);
  for (std::size_t i = 0; i < ids.size; ++i) {
    const std::int64_t r = im.labels.row_of(ids.data[i]);
    if (r < 0) throw InvalidArgument("set_tags: unknown or deleted id " + std::to_string(ids.data[i]));
    repl[static_cast<std::size_t>(r)] = static_cast<std::int64_t>(i);
  }
  std::vector<std::int64_t> ptr(n + 1, 0);
  std::vector<std::int32_t> vals;
  vals.reserve(im.row_tag_vals.size() + static_cast<std::size_t>(indptr[ids.size] - indptr[0]));
  std::vector<std::int32_t> row;
  for (std::size_t r = 0; r < n; ++r) {
    if (repl[r] >= 0) {
      const std::size_t i = static_cast<std::size_t>(repl[r]);
      row.assign(tags + indptr[i], tags + indptr[i + 1]);
      std::sort(row.begin(), row.end());
      row.erase(std::unique(row.begin(), row.end()), row.end());
      vals.insert(vals.end(), row.begin(), row.end());
    } else {
      vals.insert(vals.end(), im.row_tag_vals.begin() + im.row_tag_ptr[r],
                  im.row_tag_vals.begin() + im.row_tag_ptr[r + 1]);
    }
    ptr[r + 1] = static_cast<std::int64_t>(vals.size());
  }
  im.row_tag_ptr = std::move(ptr);
  im.row_tag_vals = std::move(vals);
  im.has_tags = true;
  im.tags_dirty = true;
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
  im.list_beg.release();
  im.list_len.release();
  im.list_ranks.release();
  im.ids_by_rank.release();
  im.list_labels.release();
  im.a_vecs.release();
  im.a_norms.release();
  im.a_ranks.release();
  im.h_vecs = Pinned<float>();
  im.h_norms = Pinned<float>();
  im.h_ranks = Pinned<std::int32_t>();
  im.pages = 0;
  im.labels_dirty = true;
  im.row_tag_ptr.assign(1, 0);
  im.row_tag_vals.clear();
  im.has_tags = false;
  im.tags_dirty = true;
  im.sizes.assign(is_trained() ? im.ivf.nlist : 0, 0);
  im.max_list = 0;
}

void GpuIvfFlatIndex::warm_cache(MatrixView queries, std::size_t nprobe) {
  Impl& im = *impl_;
  if (!im.cached()) throw NotSupported("warm_cache needs gpu_cache_bytes > 0");
  if (im.pages == 0) throw InvalidArgument("warm_cache: add vectors first");
  const auto probes = probe_lists(queries, nprobe);
  std::vector<double> f(im.ivf.nlist, 0.0);
  for (std::int64_t l : probes) {
    if (l >= 0) f[static_cast<std::size_t>(l)] += 1.0;
  }
  std::vector<std::size_t> order(im.ivf.nlist);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&f](std::size_t a, std::size_t b) { return f[a] > f[b]; });
  const bool is_static = im.ivf.cache_policy == "static";
  // Static pins hot lists but keeps evictable at least a quarter of the pages
  // and enough for the nprobe largest lists (so any query still fits); the
  // evictable pages are managed LRU.
  std::size_t reserve = im.pages / 4;
  if (is_static) {
    std::vector<std::size_t> pg(im.ivf.nlist);
    for (std::size_t l = 0; l < im.ivf.nlist; ++l) pg[l] = im.list_pages(l);
    std::sort(pg.begin(), pg.end(), std::greater<>());
    std::size_t largest = 0;
    for (std::size_t i = 0; i < std::min(nprobe, pg.size()); ++i) largest += pg[i];
    reserve = std::min(im.pages, std::max(reserve, largest));
  }
  const std::size_t budget = is_static ? im.pages - reserve : im.pages;
  std::fill(im.pinned.begin(), im.pinned.end(), 0);
  im.pinned_pages = im.pinned_count = 0;
  DeviceGuard guard(im.dev);
  std::size_t used = 0;
  for (std::size_t i : order) {
    if (f[i] == 0.0) break;
    const std::size_t pg = im.list_pages(i);
    if (used + pg > budget) continue;
    if (!im.resident[i]) {
      if (im.free_pages.size() < pg) break;
      im.load_list(i, im.stream.get());
    }
    used += pg;
    im.freq[i] = f[i];
    im.prio[i] = f[i];
    im.last_use[i] = ++im.tick;
    if (is_static) {
      im.pinned[i] = 1;
      im.pinned_pages += pg;
      ++im.pinned_count;
    }
  }
  im.flush_stage(im.stream.get());
  im.stream.synchronize();
}

IvfCacheStats GpuIvfFlatIndex::cache_stats() const {
  IvfCacheStats s = impl_->cstats;
  s.slots = impl_->pages;
  s.pinned = impl_->pinned_count;
  s.resident = 0;
  for (char r : impl_->resident) s.resident += r != 0;
  return s;
}

void GpuIvfFlatIndex::reset_cache_stats() {
  const std::size_t pages = impl_->cstats.slots;
  impl_->cstats = IvfCacheStats{};
  impl_->cstats.slots = pages;
}

SearchResult GpuIvfFlatIndex::search(MatrixView queries, const SearchParams& params) const {
  ::warpindex::detail::validate_k(params.k);
  ::warpindex::detail::validate_matrix(queries, dimension(), "queries");
  ::warpindex::detail::validate_ivf_params(params);
  Impl& im = *impl_;
  std::lock_guard<std::mutex> ws_lock(im.ws_mutex);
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
  // Coarse step: best candidate lists per query (ties -> smaller list index).
  // Filtered searches examine more candidates and skip lists without allowed
  // vectors (filter-aware probing, same rule as the CPU reference).
  const bool filtered = !im.labels.unfiltered(params.label_mask);
  if (filtered && im.cached()) throw NotSupported("the GPU list cache does not support filtered search yet");
  // Phase 12: tag predicates (AND of up to kMaxQueryTags tags per query).
  const bool tagged = params.query_tags != nullptr;
  const std::size_t tstride = tagged ? static_cast<std::size_t>(params.query_tag_stride) : 0;
  std::vector<std::int32_t> qtags;           // nq x tstride, sorted, unique, -1 padded
  std::vector<std::uint64_t> qsig;           // nq
  std::vector<std::int64_t> ex_beg, ex_len;  // per query: shortest posting list
  std::vector<char> exact;                   // per query: answered from its posting list
  if (tagged) {
    if (!im.has_tags) throw InvalidArgument("query_tags given but set_tags() was never called");
    if (im.cached()) throw NotSupported("the GPU list cache does not support tag filters");
    if (k > static_cast<std::size_t>(kSelMaxK) || im.config.topk_algorithm == TopKAlgorithm::kBitonic ||
        im.config.topk_algorithm == TopKAlgorithm::kSort) {
      throw NotSupported("tag filters need k <= 64 and the in-scan IVF scan (topk auto or fused)");
    }
    im.upload_tags();
    qtags.assign(nq * tstride, -1);
    qsig.assign(nq, 0);
    ex_beg.assign(nq, 0);
    ex_len.assign(nq, 0);
    exact.assign(nq, 0);
    const double limit = params.tag_exact_fraction * static_cast<double>(size());
    std::vector<std::int32_t> t;
    for (std::size_t q = 0; q < nq; ++q) {
      t.clear();
      for (std::size_t j = 0; j < tstride; ++j) {
        const std::int32_t v = params.query_tags[q * tstride + j];
        if (v >= 0) t.push_back(v);
      }
      std::sort(t.begin(), t.end());
      t.erase(std::unique(t.begin(), t.end()), t.end());
      std::int64_t est = static_cast<std::int64_t>(size());
      std::int32_t best = -1;
      for (std::size_t j = 0; j < t.size(); ++j) {
        qtags[q * tstride + j] = t[j];
        qsig[q] |= tag_sig(t[j]);
        const std::int64_t len = im.posting_len(t[j]);
        if (best < 0 || len < est) {
          est = len;
          best = t[j];
        }
      }
      if (best < 0) continue;  // no tags in this query: unfiltered by tags
      // Match estimate for the AND: sum over lists of the smallest per-list
      // tag count (exact for one tag, an upper bound for several).
      // Only the fixed-threshold planner needs it, and only when the shortest
      // posting list is above the threshold: computing it for every query cost
      // about 0.1 ms per query on YFCC (campaign 9), slowing every mode.
      std::int64_t est_and = est;
      const bool fixed = params.tag_exact_fraction > 0.0 && params.tag_exact_fraction < 1.0;
      if (fixed && t.size() > 1 && est > 0 && static_cast<double>(est) > limit) {
        est_and = 0;
        const std::size_t b0 = static_cast<std::size_t>(im.h_tlc_ptr[static_cast<std::size_t>(best)]);
        const std::size_t e0 = static_cast<std::size_t>(im.h_tlc_ptr[static_cast<std::size_t>(best) + 1]);
        for (std::size_t j = b0; j < e0; ++j) {  // lists holding the rarest tag
          std::int32_t c = im.h_tlc_cnt[j];
          for (std::int32_t other : t) {
            if (other != best && c > 0) c = std::min(c, im.tag_list_count(other, im.h_tlc_list[j]));
          }
          est_and += c;
          if (static_cast<double>(est_and) > limit) break;  // above the threshold: IVF either way
        }
      }
      ex_beg[q] = est > 0 ? im.h_post_ptr[static_cast<std::size_t>(best)] : 0;
      ex_len[q] = est;  // the exact path scans the shortest posting list
      if (est_and == 0) {
        exact[q] = 1;  // provably no match: empty result
        ex_len[q] = 0;
      } else if (params.tag_exact_fraction >= 0.0 &&
                 (params.tag_exact_fraction >= 1.0 || static_cast<double>(est_and) <= limit)) {
        exact[q] = 1;  // fixed selectivity threshold
      }  // tag_exact_fraction < 0: cost-based, decided after probe selection
    }
  }
  const bool tag_aware = tagged && params.tag_aware_probing;
  const std::size_t ncand =
      filtered || tag_aware ? ::warpindex::detail::filtered_candidates(nprobe, im.ivf.nlist) : nprobe;
  SearchParams cp;
  cp.k = static_cast<std::int64_t>(ncand);
  const SearchResult coarse = im.coarse->search(queries, cp);
  ::warpindex::detail::ListLabelHist hist;
  if (filtered) {
    hist.reset(im.ivf.nlist);
    for (std::size_t r = 0; r < im.list_of.size(); ++r) {
      hist.add(static_cast<std::size_t>(im.list_of[r]), im.labels.label(r));
    }
    im.upload_labels();
  }
  const bool adaptive = params.adaptive_ratio > 0.0 || filtered || tagged;  // variable probe counts
  std::vector<std::int32_t> probes(nq * nprobe, 0);
  std::vector<std::int32_t> counts(nq, static_cast<std::int32_t>(nprobe));
  for (std::size_t q = 0; q < nq; ++q) {
    if (tagged && exact[q]) {
      counts[q] = 0;  // answered by the exact path
      continue;
    }
    if (tag_aware && qtags[q * tstride] >= 0) {
      // Filter-aware probing for tags: nearest lists whose smallest tag count
      // (an upper bound on matches for several tags) is non-zero.
      std::size_t c = 0;
      for (std::size_t j = 0; j < ncand && c < nprobe; ++j) {
        const idx_t l = coarse.ids[q * ncand + j];
        if (l < 0) break;
        bool ok = true;
        for (std::size_t u = 0; u < tstride && ok; ++u) {
          const std::int32_t tg = qtags[q * tstride + u];
          if (tg < 0) break;
          ok = im.tag_list_count(tg, static_cast<std::int32_t>(l)) > 0;
        }
        if (ok) probes[q * nprobe + c++] = static_cast<std::int32_t>(l);
      }
      counts[q] = static_cast<std::int32_t>(c);
      continue;
    }
    counts[q] = static_cast<std::int32_t>(::warpindex::detail::select_probes(
        metric, coarse.scores.data() + q * ncand, coarse.ids.data() + q * ncand, ncand, nprobe,
        params.adaptive_ratio, filtered ? &hist : nullptr, params.label_mask, probes.data() + q * nprobe));
  }
  if (tagged && params.tag_exact_fraction < 0.0) {
    // Cost-based planner: answer exactly when the shortest posting list has no
    // more rows than the lists IVF would scan (then exact is also cheaper).
    for (std::size_t q = 0; q < nq; ++q) {
      if (exact[q] || qtags[q * tstride] < 0) continue;
      std::int64_t ivf_rows = 0;
      for (std::int32_t p = 0; p < counts[q]; ++p) {
        ivf_rows += static_cast<std::int64_t>(im.sizes[static_cast<std::size_t>(probes[q * nprobe + p])]);
      }
      if (ex_len[q] <= ivf_rows) {
        exact[q] = 1;
        counts[q] = 0;
      }
    }
  }
  if (tagged) im.upload_labels();  // the scan also drops deleted rows

  DeviceGuard guard(im.dev);
  cudaStream_t s = im.stream.get();
  // In-scan selection writes kslot candidates per probed list instead of one
  // per list row (topk "fused" forces it, "bitonic" forces the old path).
  const bool in_scan = k <= static_cast<std::size_t>(kSelMaxK) &&
                       im.config.topk_algorithm != TopKAlgorithm::kBitonic &&
                       im.config.topk_algorithm != TopKAlgorithm::kSort;
  if (im.config.topk_algorithm == TopKAlgorithm::kFused && !in_scan) {
    throw NotSupported("GPU IVF in-scan selection (topk=fused) needs k <= 64");
  }
  const int kslot = static_cast<int>(bitonic_kp(static_cast<std::int64_t>(k)));
  const std::int64_t seg = static_cast<std::int64_t>(nprobe) * (in_scan ? kslot : im.max_list);
  const std::size_t cand = static_cast<std::size_t>(bitonic_candidates(seg, static_cast<std::int64_t>(k)));
  const std::size_t per_query =
      8 * static_cast<std::size_t>(seg) + 8 * cand + 4 * d + 8 + 4 * nprobe + 12 * k;
  const std::size_t tile = std::min({nq, std::size_t{65535}, im.config.max_workspace_bytes / per_query});
  if (tile == 0) {
    throw ResourceLimitExceeded("GPU IVF: one query needs about " + std::to_string(per_query) +
                                " bytes of workspace (nprobe x longest list); raise max_workspace_bytes or "
                                "lower nprobe");
  }
  DeviceBuffer<float>& d_q = reuse_buffer(im.ws.d_q, tile * d, im.dev);
  DeviceBuffer<float>& d_qn = reuse_buffer(im.ws.d_qn, im.cosine() ? tile : 0, im.dev);
  DeviceBuffer<std::int32_t>& d_probes = reuse_buffer(im.ws.d_probes, tile * nprobe, im.dev);
  DeviceBuffer<std::int32_t>& d_counts = reuse_buffer(im.ws.d_counts, adaptive ? tile : 0, im.dev);
  DeviceBuffer<float>& d_ka = reuse_buffer(im.ws.d_ka, tile * static_cast<std::size_t>(seg), im.dev);
  DeviceBuffer<float>& d_kb = reuse_buffer(im.ws.d_kb, tile * cand, im.dev);
  DeviceBuffer<std::int32_t>& d_ra = reuse_buffer(im.ws.d_ra, tile * static_cast<std::size_t>(seg), im.dev);
  DeviceBuffer<std::int32_t>& d_rb = reuse_buffer(im.ws.d_rb, tile * cand, im.dev);
  DeviceBuffer<float>& d_out_s = reuse_buffer(im.ws.d_out_s, tile * k, im.dev);
  DeviceBuffer<idx_t>& d_out_i = reuse_buffer(im.ws.d_out_i, tile * k, im.dev);
  const std::int32_t* lbl = filtered || tagged ? im.list_labels.data() : nullptr;

  // Query chunks: up to `tile` queries; with the GPU cache, also as many as
  // keep the pages of the chunk's unpinned lists within the evictable pages.
  std::vector<char> needed(im.cached() ? im.ivf.nlist : 0, 0);
  const std::size_t evictable = im.cached() ? im.pages - im.pinned_pages : 0;

  const bool timed = params.collect_timings;
  CudaEvent e0, e1, e2, e3, e4;
  if (timed) result.timings = SearchTimings{0.0, 0.0, 0.0, 0.0, 0};
  for (std::size_t q0 = 0; q0 < nq;) {
    std::size_t rows = std::min(tile, nq - q0);
    if (im.cached()) {
      std::fill(needed.begin(), needed.end(), 0);
      std::size_t unpinned_pages = 0, r = 0;
      for (; r < rows; ++r) {
        std::size_t add = 0;
        const std::size_t qq = q0 + r;
        std::vector<std::size_t> fresh;
        for (std::int32_t p = 0; p < counts[qq]; ++p) {
          const auto l = static_cast<std::size_t>(probes[qq * nprobe + static_cast<std::size_t>(p)]);
          if (!needed[l] && !im.pinned[l] && std::find(fresh.begin(), fresh.end(), l) == fresh.end()) {
            add += im.list_pages(l);
            fresh.push_back(l);
          }
        }
        if (unpinned_pages + add > evictable) break;
        unpinned_pages += add;
        for (std::int32_t p = 0; p < counts[qq]; ++p) {
          needed[static_cast<std::size_t>(probes[qq * nprobe + static_cast<std::size_t>(p)])] = 1;
        }
      }
      if (r == 0) {
        throw ResourceLimitExceeded(
            "GPU list cache: one query probes more list pages than the cache can hold (" +
            std::to_string(evictable) + " evictable pages of " + std::to_string(kPageRows) +
            " rows); raise gpu_cache_bytes");
      }
      rows = r;
      // Make every needed list resident (copies run in order on stream s).
      for (std::size_t l = 0; l < im.ivf.nlist; ++l) {
        if (!needed[l]) continue;
        if (im.resident[l]) {
          ++im.cstats.hits;
        } else {
          ++im.cstats.misses;
          if (!im.make_room(im.list_pages(l), needed)) {
            throw Error("GPU list cache: could not free pages (internal error)");
          }
          im.load_list(l, s);
        }
        im.freq[l] += 1.0;
        im.last_use[l] = ++im.tick;
        // GDSF: priority = clock + freq * cost / size, cost = size / bw + latency
        // (latency expressed as 256 KB of bandwidth, i.e. about 10 us at 25 GB/s).
        const double sz = static_cast<double>(std::max<std::size_t>(im.sizes[l], 1) * d * sizeof(float));
        im.prio[l] = im.clock + im.freq[l] * (1.0 + 262144.0 / sz);
      }
      im.flush_stage(s);
      im.d_page_table.copy_from_host(im.h_page_table.data(), im.h_page_table.size(), 0, s);
      ++im.cstats.chunks;
    }
    if (timed) e0.record(s);
    d_q.copy_from_host(queries.row(q0), rows * d, 0, s);
    d_probes.copy_from_host(probes.data() + q0 * nprobe, rows * nprobe, 0, s);
    if (adaptive) d_counts.copy_from_host(counts.data() + q0, rows, 0, s);
    TagArgs targs;
    std::vector<std::int32_t> ex_q;
    std::vector<std::int64_t> ex_b, ex_l;
    if (tagged) {
      DeviceBuffer<std::int32_t>& d_qtags = reuse_buffer(im.ws.d_qtags, tile * tstride, im.dev);
      DeviceBuffer<std::uint64_t>& d_qsig = reuse_buffer(im.ws.d_qsig, tile, im.dev);
      d_qtags.copy_from_host(qtags.data() + q0 * tstride, rows * tstride, 0, s);
      d_qsig.copy_from_host(qsig.data() + q0, rows, 0, s);
      targs.sig = im.d_sig.data();
      targs.tag_ptr = im.d_tag_ptr.data();
      targs.tag_vals = im.d_tag_vals.data();
      targs.qtags = d_qtags.data();
      targs.qsig = d_qsig.data();
      targs.stride = static_cast<int>(tstride);
      for (std::size_t r = 0; r < rows; ++r) {
        if (exact[q0 + r] && ex_len[q0 + r] > 0) {
          ex_q.push_back(static_cast<std::int32_t>(r));
          ex_b.push_back(ex_beg[q0 + r]);
          ex_l.push_back(ex_len[q0 + r]);
        }
      }
    }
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
    const float* bn = im.cosine() ? (im.cached() ? im.a_norms.data() : im.norms.data()) : nullptr;
    const std::int32_t* ranks = im.cached() ? im.a_ranks.data() : im.list_ranks.data();
    const std::int32_t* pst = im.cached() ? im.d_page_start.data() : nullptr;
    const std::int32_t* ptab = im.cached() ? im.d_page_table.data() : nullptr;
    auto launch_scan = [&](auto metric_tag, const auto* vec_ptr) {
      constexpr Metric MM = decltype(metric_tag)::value;
      if (in_scan) {
        ivf_scan_select_kernel<MM><<<grid, kScanThreads, 0, s>>>(
            pst, ptab, vec_ptr, bn, im.list_beg.data(), im.list_len.data(), ranks, d_q.data(), qn,
            d_probes.data(), np, dd, kslot, lbl, params.label_mask, cnt, targs, d_ka.data(), d_ra.data());
        if (!ex_q.empty()) {  // after the scan (same stream): fill segment 0 of exact-path queries
          DeviceBuffer<std::int32_t>& d_exq = reuse_buffer(im.ws.d_exq, ex_q.size(), im.dev);
          DeviceBuffer<std::int64_t>& d_exb = reuse_buffer(im.ws.d_exb, ex_q.size(), im.dev);
          DeviceBuffer<std::int64_t>& d_exl = reuse_buffer(im.ws.d_exl, ex_q.size(), im.dev);
          d_exq.copy_from_host(ex_q.data(), ex_q.size(), 0, s);
          d_exb.copy_from_host(ex_b.data(), ex_b.size(), 0, s);
          d_exl.copy_from_host(ex_l.data(), ex_l.size(), 0, s);
          const dim3 egrid(static_cast<unsigned>(np), static_cast<unsigned>(ex_q.size()), 1);
          tag_exact_kernel<MM><<<egrid, kScanThreads, 0, s>>>(
              vec_ptr, bn, ranks, d_q.data(), qn, dd, kslot, np, im.d_post_rows.data(), d_exb.data(),
              d_exl.data(), d_exq.data(), lbl, params.label_mask, targs, d_ka.data(), d_ra.data());
        }
      } else {
        ivf_scan_kernel<MM><<<grid, kScanThreads, 0, s>>>(
            pst, ptab, vec_ptr, bn, im.list_beg.data(), im.list_len.data(), ranks, d_q.data(), qn,
            d_probes.data(), np, dd, im.max_list, lbl, params.label_mask, cnt, d_ka.data(), d_ra.data());
      }
    };
    auto by_storage = [&](auto metric_tag) {
      if (im.cached()) {
        launch_scan(metric_tag, im.a_vecs.data());
      } else if (im.ivf.fp16_storage) {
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
    if (timed || im.cached()) {
      // The cache's host page table and probe arrays are reused next chunk.
      if (timed) e4.record(s);
      im.stream.synchronize();
    }
    if (timed) {
      result.timings.h2d_ms += CudaEvent::elapsed_ms(e0, e1);
      result.timings.distance_ms += CudaEvent::elapsed_ms(e1, e2);
      result.timings.topk_ms += CudaEvent::elapsed_ms(e2, e3);
      result.timings.d2h_ms += CudaEvent::elapsed_ms(e3, e4);
      result.timings.num_tiles += 1;
    }
    q0 += rows;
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
                  im.labels.memory_bytes() + im.cents.size() * sizeof(float) + im.h_vecs.n * sizeof(float) +
                  im.h_norms.n * sizeof(float) + im.h_ranks.n * sizeof(std::int32_t);
  st.device_bytes = im.vecs.bytes() + im.vecs16.bytes() + im.norms.bytes() + im.list_beg.bytes() +
                    im.list_len.bytes() + im.list_ranks.bytes() + im.ids_by_rank.bytes() +
                    im.list_labels.bytes() + im.a_vecs.bytes() + im.a_norms.bytes() + im.a_ranks.bytes() +
                    im.s_vecs.bytes() + im.s_norms.bytes() + im.s_ranks.bytes() + im.d_stage_dst.bytes() +
                    im.d_page_start.bytes() + im.d_page_table.bytes() +
                    (im.coarse ? im.coarse->stats().device_bytes : 0);
  return st;
}

}  // namespace warpindex::cuda
