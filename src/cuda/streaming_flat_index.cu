// SPDX-License-Identifier: MIT
//
// Out-of-core flat index (Phase 3). See include/warpindex/streaming_index.hpp.
//
// STATUS: compiles in CI; GPU correctness pending (campaign 2).
#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include "cuda/cuda_check.hpp"
#include "cuda/device_buffer.hpp"
#include "cuda/distance_kernels.cuh"
#include "cuda/fused_topk.cuh"
#include "cuda/topk.cuh"
#include "index/labels.hpp"
#include "index/validation.hpp"
#include "warpindex/cpu_flat_index.hpp"
#include "warpindex/error.hpp"
#include "warpindex/streaming_index.hpp"
#include "warpindex/vector_store.hpp"

namespace warpindex {

namespace cuda {
namespace {

using Clock = std::chrono::steady_clock;

struct PinnedBlock {
  float* ptr = nullptr;
  explicit PinnedBlock(std::size_t floats) {
    WARPINDEX_CUDA_CHECK(
        cudaHostAlloc(reinterpret_cast<void**>(&ptr), floats * sizeof(float), cudaHostAllocDefault));
  }
  ~PinnedBlock() {
    if (ptr) (void)cudaFreeHost(ptr);
  }
  PinnedBlock(const PinnedBlock&) = delete;
  PinnedBlock& operator=(const PinnedBlock&) = delete;
};

struct Chunk {
  std::vector<idx_t> ids;                 // insertion order
  std::vector<std::int32_t> rank_to_row;  // ascending-ID order -> chunk row
  std::vector<idx_t> ids_by_rank;         // ascending IDs
  void reindex() {
    rank_to_row.resize(ids.size());
    std::iota(rank_to_row.begin(), rank_to_row.end(), 0);
    std::sort(rank_to_row.begin(), rank_to_row.end(),
              [this](std::int32_t a, std::int32_t b) { return ids[a] < ids[b]; });
    ids_by_rank.resize(ids.size());
    for (std::size_t r = 0; r < ids.size(); ++r) ids_by_rank[r] = ids[rank_to_row[r]];
  }
};

class StreamingFlatIndex final : public StreamingIndex {
 public:
  StreamingFlatIndex(const IndexConfig& c, const StreamingConfig& sc)
      : config_(c), sc_(sc), dev_(c.device.ordinal), copy_(dev_), comp_(dev_) {
    if (sc_.chunk_rows == 0 ||
        sc_.chunk_rows > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
      throw InvalidArgument("streaming: chunk_rows must be in [1, 2^31)");
    }
    if (!sc_.storage_path.empty()) {
      fd_ = ::open(sc_.storage_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
      if (fd_ < 0) throw InvalidArgument("streaming: cannot open storage file '" + sc_.storage_path + "'");
    }
  }
  ~StreamingFlatIndex() override {
    if (fd_ >= 0) ::close(fd_);
  }

  std::size_t dimension() const noexcept override { return config_.dimension; }
  Metric metric() const noexcept override { return config_.metric; }
  Device device() const noexcept override { return config_.device; }
  std::size_t size() const noexcept override { return labels_.live(); }
  const StreamingConfig& streaming_config() const noexcept override { return sc_; }
  StreamingStats last_stats() const override { return stats_; }

  void add(MatrixView v) override {
    ::warpindex::detail::validate_matrix(v, dimension(), "vectors");
    add_rows(v, registry_.prepare_auto(v.rows));
  }
  void add_with_ids(MatrixView v, IdView ids) override {
    ::warpindex::detail::validate_matrix(v, dimension(), "vectors");
    ::warpindex::detail::validate_id_view(ids, v.rows);
    add_rows(v, registry_.prepare_explicit(ids));
  }
  void set_labels(IdView ids, const std::int32_t* l) override { labels_.set(ids, l); }
  std::size_t remove_ids(IdView ids) override { return labels_.remove(ids).size(); }

  void export_rows(std::vector<float>& vectors, std::vector<idx_t>& ids,
                   std::vector<std::int32_t>& labels) const override {
    vectors.clear();
    ids.clear();
    labels.clear();
    const std::size_t d = dimension();
    std::vector<float> buf(sc_.chunk_rows * d);
    for (std::size_t c = 0; c < chunks_.size(); ++c) {
      const float* src = read_chunk_host(c, buf.data());
      for (std::size_t i = 0; i < chunks_[c].ids.size(); ++i) {
        const std::size_t row = c * sc_.chunk_rows + i;
        if (labels_.label(row) == kDeletedLabel) continue;
        vectors.insert(vectors.end(), src + i * d, src + (i + 1) * d);
        ids.push_back(chunks_[c].ids[i]);
        labels.push_back(labels_.label(row));
      }
    }
  }

  void reset() override {
    registry_.clear();
    labels_.clear();
    chunks_.clear();
    ram_.clear();
    rows_ = 0;
    if (fd_ >= 0 && ::ftruncate(fd_, 0) != 0) throw Error("streaming: cannot truncate storage file");
  }

  IndexStats stats() const override {
    IndexStats s;
    s.ntotal = size();
    s.dimension = dimension();
    s.metric = metric();
    s.device = device();
    s.host_bytes = (fd_ < 0 ? ram_.size() * sc_.chunk_rows * dimension() * sizeof(float) : 0) +
                   registry_.memory_bytes() + labels_.memory_bytes() +
                   rows_ * (sizeof(idx_t) * 2 + sizeof(std::int32_t));
    s.device_bytes = 0;  // device buffers exist only during a search
    return s;
  }

  SearchResult search(MatrixView queries, const SearchParams& params) const override;

 private:
  void add_rows(MatrixView v, const std::vector<idx_t>& ids);
  const float* read_chunk_host(std::size_t c, float* staging) const;

  IndexConfig config_;
  StreamingConfig sc_;
  int dev_;
  CudaStream copy_, comp_;
  int fd_ = -1;
  IdRegistry registry_;
  ::warpindex::detail::LabelTable labels_;
  std::vector<Chunk> chunks_;
  std::vector<std::unique_ptr<PinnedBlock>> ram_;  // one pinned block per chunk (RAM tier)
  std::size_t rows_ = 0;
  mutable StreamingStats stats_;
};

void StreamingFlatIndex::add_rows(MatrixView v, const std::vector<idx_t>& ids) {
  if (v.rows == 0) return;
  const std::size_t d = dimension(), C = sc_.chunk_rows;
  DeviceGuard guard(dev_);
  for (std::size_t i = 0; i < v.rows; ++i) {
    const std::size_t row = rows_ + i, c = row / C, off = row % C;
    if (c == chunks_.size()) {
      chunks_.emplace_back();
      if (fd_ < 0) ram_.push_back(std::make_unique<PinnedBlock>(C * d));
    }
    if (fd_ < 0) std::memcpy(ram_[c]->ptr + off * d, v.row(i), d * sizeof(float));
    chunks_[c].ids.push_back(ids[i]);
  }
  if (fd_ >= 0) {
    const auto bytes = static_cast<std::size_t>(v.rows * d * sizeof(float));
    const auto pos = static_cast<off_t>(rows_ * d * sizeof(float));
    std::size_t done = 0;
    while (done < bytes) {
      const ssize_t w = ::pwrite(fd_, reinterpret_cast<const char*>(v.data) + done, bytes - done,
                                 pos + static_cast<off_t>(done));
      if (w <= 0) throw Error("streaming: write to storage file failed");
      done += static_cast<std::size_t>(w);
    }
  }
  for (std::size_t c = rows_ / C; c < chunks_.size(); ++c) chunks_[c].reindex();
  rows_ += v.rows;
  registry_.commit(ids);
  labels_.append(ids);
}

const float* StreamingFlatIndex::read_chunk_host(std::size_t c, float* staging) const {
  if (fd_ < 0) return ram_[c]->ptr;
  const std::size_t d = dimension();
  const std::size_t bytes = chunks_[c].ids.size() * d * sizeof(float);
  const auto pos = static_cast<off_t>(c * sc_.chunk_rows * d * sizeof(float));
  std::size_t done = 0;
  while (done < bytes) {
    const ssize_t r =
        ::pread(fd_, reinterpret_cast<char*>(staging) + done, bytes - done, pos + static_cast<off_t>(done));
    if (r <= 0) throw Error("streaming: read from storage file failed");
    done += static_cast<std::size_t>(r);
  }
#ifdef POSIX_FADV_DONTNEED
  if (sc_.drop_page_cache) (void)::posix_fadvise(fd_, pos, static_cast<off_t>(bytes), POSIX_FADV_DONTNEED);
#endif
  return staging;
}

SearchResult StreamingFlatIndex::search(MatrixView queries, const SearchParams& params) const {
  ::warpindex::detail::validate_k(params.k);
  ::warpindex::detail::validate_matrix(queries, dimension(), "queries");
  const Metric metric = config_.metric;
  const std::size_t nq = queries.rows, k = static_cast<std::size_t>(params.k), d = dimension(),
                    C = sc_.chunk_rows;
  const std::size_t nchunks = chunks_.size();
  SearchResult result;
  result.num_queries = nq;
  result.k = k;
  result.scores.assign(nq * k, worst_score(metric));
  result.ids.assign(nq * k, kInvalidId);
  stats_ = StreamingStats{};
  if (nq == 0 || size() == 0 || params.label_mask == 0) return result;
  if (!bitonic_topk_supported(static_cast<std::int64_t>(k)))
    throw NotSupported("streaming search supports k <= 512");
  const auto t_start = Clock::now();

  const bool filtered = !labels_.unfiltered(params.label_mask);
  const bool fused = !filtered && config_.distance_kernel == DistanceKernel::kTiled &&
                     config_.topk_algorithm == TopKAlgorithm::kFused &&
                     fused_topk_supported(static_cast<std::int64_t>(k));
  const auto Cl = static_cast<std::int64_t>(C);
  const std::size_t cand = static_cast<std::size_t>(bitonic_candidates(Cl, static_cast<std::int64_t>(k)));
  const std::size_t per_query = (fused ? 0 : 4 * C) + 16 * cand + 4 * d + 4 + 12 * k * nchunks;
  const std::size_t tile = std::min({nq, std::size_t{65535}, config_.max_workspace_bytes / per_query});
  if (tile == 0)
    throw ResourceLimitExceeded("streaming search: raise max_workspace_bytes or lower chunk_rows");

  DeviceGuard guard(dev_);
  cudaStream_t cs = copy_.get(), ks = comp_.get();
  DeviceBuffer<float> d_vec[2] = {DeviceBuffer<float>(C * d, dev_), DeviceBuffer<float>(C * d, dev_)};
  DeviceBuffer<float> d_norm[2] = {DeviceBuffer<float>(metric == Metric::kCosine ? C : 0, dev_),
                                   DeviceBuffer<float>(metric == Metric::kCosine ? C : 0, dev_)};
  DeviceBuffer<std::int32_t> d_r2r[2] = {DeviceBuffer<std::int32_t>(C, dev_),
                                         DeviceBuffer<std::int32_t>(C, dev_)};
  DeviceBuffer<idx_t> d_ids[2] = {DeviceBuffer<idx_t>(C, dev_), DeviceBuffer<idx_t>(C, dev_)};
  DeviceBuffer<std::int32_t> d_lab[2] = {DeviceBuffer<std::int32_t>(filtered ? C : 0, dev_),
                                         DeviceBuffer<std::int32_t>(filtered ? C : 0, dev_)};
  DeviceBuffer<float> d_q(tile * d, dev_), d_qn(metric == Metric::kCosine ? tile : 0, dev_);
  DeviceBuffer<float> d_scores(fused ? 0 : tile * C, dev_);
  DeviceBuffer<float> d_ka(tile * cand, dev_), d_kb(tile * cand, dev_);
  DeviceBuffer<std::int32_t> d_ra(tile * cand, dev_), d_rb(tile * cand, dev_);
  DeviceBuffer<float> d_res_s(nchunks * tile * k, dev_);
  DeviceBuffer<idx_t> d_res_i(nchunks * tile * k, dev_);
  std::unique_ptr<PinnedBlock> staging[2];
  std::unique_ptr<PinnedBlock> meta[2];   // pinned per-chunk metadata (rank_to_row, ids, labels)
  const std::size_t meta_floats = C * 4;  // 4 + 8 + 4 bytes per row
  for (int b = 0; b < 2; ++b) {
    if (fd_ >= 0) staging[b] = std::make_unique<PinnedBlock>(C * d);
    meta[b] = std::make_unique<PinnedBlock>(meta_floats);
  }
  CudaEvent copied[2], done[2];
  bool used[2] = {false, false};
  std::vector<float> res_s(nchunks * tile * k);
  std::vector<idx_t> res_i(nchunks * tile * k);
  std::vector<std::int32_t> lab_tmp(filtered ? C : 0);
  DistanceLaunchConfig launch;
  launch.block_size = config_.cuda_block_size;

  for (std::size_t q0 = 0; q0 < nq; q0 += tile) {
    const std::size_t rows = std::min(tile, nq - q0);
    d_q.copy_from_host(queries.row(q0), rows * d, 0, ks);
    if (metric == Metric::kCosine) {
      launch_row_norms(d_q.data(), static_cast<std::int64_t>(rows), static_cast<std::int64_t>(d), d_qn.data(),
                       launch, ks);
    }
    for (std::size_t c = 0; c < nchunks; ++c) {
      const int b = static_cast<int>(c & 1);
      const Chunk& ch = chunks_[c];
      const std::size_t cr = ch.ids.size();
      if (used[b]) {
        // Staging/metadata buffers b were last read by the copy of chunk c - 2.
        WARPINDEX_CUDA_CHECK(cudaEventSynchronize(copied[b].get()));
      }
      const auto r0 = Clock::now();
      const float* src = read_chunk_host(c, fd_ >= 0 ? staging[b]->ptr : nullptr);
      stats_.read_ms += std::chrono::duration<double, std::milli>(Clock::now() - r0).count();
      char* mp = reinterpret_cast<char*>(meta[b]->ptr);
      std::memcpy(mp, ch.rank_to_row.data(), cr * 4);
      std::memcpy(mp + 4 * C, ch.ids_by_rank.data(), cr * 8);
      if (filtered) {
        for (std::size_t r = 0; r < cr; ++r)
          lab_tmp[r] = labels_.label(c * C + static_cast<std::size_t>(ch.rank_to_row[r]));
        std::memcpy(mp + 12 * C, lab_tmp.data(), cr * 4);
      }
      if (used[b]) WARPINDEX_CUDA_CHECK(cudaStreamWaitEvent(cs, done[b].get(), 0));  // device buffer b free
      d_vec[b].copy_from_host(src, cr * d, 0, cs);
      d_r2r[b].copy_from_host(reinterpret_cast<const std::int32_t*>(mp), cr, 0, cs);
      d_ids[b].copy_from_host(reinterpret_cast<const idx_t*>(mp + 4 * C), cr, 0, cs);
      if (filtered) d_lab[b].copy_from_host(reinterpret_cast<const std::int32_t*>(mp + 12 * C), cr, 0, cs);
      copied[b].record(cs);
      used[b] = true;
      stats_.bytes_h2d += cr * (4 * d + 12 + (filtered ? 4 : 0));
      ++stats_.chunks;

      WARPINDEX_CUDA_CHECK(cudaStreamWaitEvent(ks, copied[b].get(), 0));
      if (metric == Metric::kCosine) {
        launch_row_norms(d_vec[b].data(), static_cast<std::int64_t>(cr), static_cast<std::int64_t>(d),
                         d_norm[b].data(), launch, ks);
      }
      FlatScoreArgs a;
      a.base = d_vec[b].data();
      a.rank_to_row = d_r2r[b].data();
      a.base_norms = metric == Metric::kCosine ? d_norm[b].data() : nullptr;
      a.queries = d_q.data();
      a.query_norms = metric == Metric::kCosine ? d_qn.data() : nullptr;
      a.out = d_scores.data();
      a.n = static_cast<std::int64_t>(cr);
      a.nq = static_cast<std::int64_t>(rows);
      a.d = static_cast<std::int64_t>(d);
      const std::int64_t stride =
          bitonic_candidates(static_cast<std::int64_t>(cr), static_cast<std::int64_t>(k));
      float* out_s = d_res_s.data() + c * tile * k;
      idx_t* out_i = d_res_i.data() + c * tile * k;
      if (fused) {
        launch_fused_scores_topk(metric, a, static_cast<std::int64_t>(k), d_ka.data(), d_ra.data(), stride,
                                 ks);
        bitonic_reduce_and_gather(metric, d_ka.data(), d_ra.data(), stride, stride,
                                  static_cast<std::int64_t>(rows), static_cast<std::int64_t>(k),
                                  d_ids[b].data(), d_ka.data(), d_ra.data(), d_kb.data(), d_rb.data(), out_s,
                                  out_i, ks);
      } else {
        if (config_.distance_kernel != DistanceKernel::kNaive) {  // GEMM options: tiled per chunk
          launch_flat_scores_tiled(metric, a, ks);
        } else {
          launch_flat_scores(metric, a, launch, ks);
        }
        if (filtered) {
          launch_mask_scores(metric, d_scores.data(), d_lab[b].data(), params.label_mask,
                             static_cast<std::int64_t>(rows), static_cast<std::int64_t>(cr), ks);
        }
        topk_select_bitonic(metric, d_scores.data(), static_cast<std::int64_t>(rows),
                            static_cast<std::int64_t>(cr), static_cast<std::int64_t>(k), d_ids[b].data(),
                            d_ka.data(), d_ra.data(), d_kb.data(), d_rb.data(), out_s, out_i, ks);
      }
      done[b].record(ks);
    }
    comp_.synchronize();
    d_res_s.copy_to_host(res_s.data(), nchunks * tile * k, 0, ks);
    d_res_i.copy_to_host(res_i.data(), nchunks * tile * k, 0, ks);
    comp_.synchronize();
    // Exact host merge of the per-chunk lists (each sorted by (score, ID)).
    const float worst = worst_score(metric);
    std::vector<std::size_t> pos(nchunks);
    for (std::size_t q = 0; q < rows; ++q) {
      std::fill(pos.begin(), pos.end(), 0);
      for (std::size_t j = 0; j < k; ++j) {
        std::size_t best = nchunks;
        float bs = 0;
        idx_t bi = kInvalidId;
        for (std::size_t c = 0; c < nchunks; ++c) {
          if (pos[c] >= k) continue;
          const std::size_t at = (c * tile + q) * k + pos[c];
          const idx_t id = res_i[at];
          const float sc = res_s[at];
          if (id == kInvalidId || (filtered && sc == worst)) continue;
          if (best == nchunks || reference::ranks_before(metric, sc, id, bs, bi)) {
            best = c;
            bs = sc;
            bi = id;
          }
        }
        if (best == nchunks) break;
        result.scores[(q0 + q) * k + j] = bs;
        result.ids[(q0 + q) * k + j] = bi;
        ++pos[best];
      }
    }
  }
  stats_.wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
  return result;
}

}  // namespace
}  // namespace cuda

std::unique_ptr<StreamingIndex> make_streaming_flat_index(const IndexConfig& config,
                                                          const StreamingConfig& sc) {
  config.validate();
  if (config.device.type != DeviceType::kCuda)
    throw NotSupported("the streaming (out-of-core) index needs a CUDA device");
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || config.device.ordinal >= count) {
    (void)cudaGetLastError();
    throw InvalidArgument("CUDA device " + std::to_string(config.device.ordinal) + " is not available");
  }
  return std::make_unique<cuda::StreamingFlatIndex>(config, sc);
}

}  // namespace warpindex
