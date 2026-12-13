// SPDX-License-Identifier: MIT
//
// Sharded flat index: parallel per-device search + exact k-way merge.
#include <algorithm>
#include <chrono>
#include <exception>
#include <string>
#include <thread>

#include "index/validation.hpp"
#include "warpindex/cpu_flat_index.hpp"
#include "warpindex/error.hpp"
#include "warpindex/sharded_index.hpp"

namespace warpindex {

namespace {

// (s_a, id_a) strictly before (s_b, id_b); padding (kInvalidId) is always last.
bool merged_before(Metric m, float sa, idx_t ida, float sb, idx_t idb) {
  if (ida == kInvalidId) return false;
  if (idb == kInvalidId) return true;
  return reference::ranks_before(m, sa, ida, sb, idb);
}

}  // namespace

std::vector<Device> parse_device_list(std::string_view text) {
  std::vector<Device> out;
  std::size_t start = 0;
  while (start <= text.size()) {
    const std::size_t comma = text.find(',', start);
    const std::size_t end = comma == std::string_view::npos ? text.size() : comma;
    std::string_view item = text.substr(start, end - start);
    while (!item.empty() && item.front() == ' ') item.remove_prefix(1);
    while (!item.empty() && item.back() == ' ') item.remove_suffix(1);
    if (item.empty()) throw InvalidArgument("empty entry in device list '" + std::string(text) + "'");
    out.push_back(Device::parse(item));
    if (comma == std::string_view::npos) break;
    start = comma + 1;
  }
  return out;
}

std::unique_ptr<Index> make_flat_index_for_devices(const IndexConfig& config, std::string_view device_list) {
  const std::vector<Device> devs = parse_device_list(device_list);
  if (devs.size() == 1) {
    IndexConfig c = config;
    c.device = devs.front();
    return make_flat_index(c);
  }
  return std::make_unique<ShardedFlatIndex>(config, devs);
}

ShardedFlatIndex::ShardedFlatIndex(const IndexConfig& config, const std::vector<Device>& devices)
    : config_(config), devices_(devices) {
  if (devices_.empty()) throw InvalidArgument("ShardedFlatIndex needs at least one device");
  for (const Device& dev : devices_) {
    IndexConfig c = config_;
    c.device = dev;
    shards_.push_back(make_flat_index(c));  // validates the config per device
  }
}

ShardedFlatIndex::~ShardedFlatIndex() = default;

void ShardedFlatIndex::add(MatrixView vectors) {
  detail::validate_matrix(vectors, dimension(), "vectors");
  add_rows(vectors, registry_.prepare_auto(vectors.rows));
}

void ShardedFlatIndex::add_with_ids(MatrixView vectors, IdView ids) {
  detail::validate_matrix(vectors, dimension(), "vectors");
  detail::validate_id_view(ids, vectors.rows);
  add_rows(vectors, registry_.prepare_explicit(ids));
}

// Rows are split into contiguous parts, giving each part to the currently
// smallest shard so shards stay balanced across repeated adds. Inputs are
// fully validated (dimension, finiteness, global ID uniqueness) before any
// shard is touched; a failure after that point is a resource error.
void ShardedFlatIndex::add_rows(MatrixView vectors, const std::vector<idx_t>& ids) {
  if (vectors.rows == 0) return;
  const std::size_t s = shards_.size();
  std::vector<std::size_t> order(s);
  for (std::size_t i = 0; i < s; ++i) order[i] = i;
  std::stable_sort(order.begin(), order.end(),
                   [this](std::size_t a, std::size_t b) { return shards_[a]->size() < shards_[b]->size(); });
  const std::size_t base = vectors.rows / s, extra = vectors.rows % s;
  std::size_t row = 0;
  for (std::size_t j = 0; j < s; ++j) {
    const std::size_t count = base + (j < extra ? 1 : 0);
    if (count == 0) continue;
    const MatrixView part{vectors.row(row), count, vectors.cols};
    shards_[order[j]]->add_with_ids(part, IdView{ids.data() + row, count});
    for (std::size_t i = row; i < row + count; ++i) shard_of_[ids[i]] = static_cast<std::uint32_t>(order[j]);
    row += count;
  }
  registry_.commit(ids);
}

SearchResult ShardedFlatIndex::search(MatrixView queries, const SearchParams& params) const {
  detail::validate_k(params.k);
  detail::validate_matrix(queries, dimension(), "queries");
  const std::size_t s = shards_.size();
  std::vector<SearchResult> parts(s);
  std::vector<std::exception_ptr> errors(s);
  {
    std::vector<std::thread> workers;
    workers.reserve(s);
    for (std::size_t i = 0; i < s; ++i) {
      workers.emplace_back([&, i] {
        try {
          parts[i] = shards_[i]->search(queries, params);
        } catch (...) {
          errors[i] = std::current_exception();
        }
      });
    }
    for (auto& w : workers) w.join();
  }
  for (const auto& e : errors) {
    if (e) std::rethrow_exception(e);
  }

  const std::size_t nq = queries.rows, k = static_cast<std::size_t>(params.k);
  SearchResult out;
  out.num_queries = nq;
  out.k = k;
  out.scores.assign(nq * k, worst_score(metric()));
  out.ids.assign(nq * k, kInvalidId);
  std::vector<std::size_t> pos(s);
  const auto merge_start = std::chrono::steady_clock::now();
  for (std::size_t q = 0; q < nq; ++q) {
    std::fill(pos.begin(), pos.end(), 0);
    for (std::size_t j = 0; j < k; ++j) {
      std::size_t best = s;
      for (std::size_t i = 0; i < s; ++i) {
        if (pos[i] >= k) continue;
        const float si = parts[i].score(q, pos[i]);
        const idx_t ii = parts[i].id(q, pos[i]);
        if (ii == kInvalidId) continue;
        if (best == s ||
            merged_before(metric(), si, ii, parts[best].score(q, pos[best]), parts[best].id(q, pos[best]))) {
          best = i;
        }
      }
      if (best == s) break;  // every shard exhausted: the rest stays padding
      out.scores[q * k + j] = parts[best].score(q, pos[best]);
      out.ids[q * k + j] = parts[best].id(q, pos[best]);
      ++pos[best];
    }
  }
  const double merge_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - merge_start).count();
  if (params.collect_timings) {
    // Shards run in parallel: report the slowest shard per phase.
    out.timings = SearchTimings{0.0, 0.0, 0.0, 0.0, 0};
    out.timings.merge_ms = merge_ms;
    for (const auto& p : parts) {
      out.timings.h2d_ms = std::max(out.timings.h2d_ms, p.timings.h2d_ms);
      out.timings.distance_ms = std::max(out.timings.distance_ms, p.timings.distance_ms);
      out.timings.topk_ms = std::max(out.timings.topk_ms, p.timings.topk_ms);
      out.timings.d2h_ms = std::max(out.timings.d2h_ms, p.timings.d2h_ms);
      out.timings.num_tiles = std::max(out.timings.num_tiles, p.timings.num_tiles);
    }
  }
  return out;
}

void ShardedFlatIndex::reset() {
  for (auto& sh : shards_) sh->reset();
  registry_.clear();
  shard_of_.clear();
}

std::size_t ShardedFlatIndex::size() const noexcept {
  std::size_t n = 0;
  for (const auto& sh : shards_) n += sh->size();
  return n;
}

void ShardedFlatIndex::set_labels(IdView ids, const std::int32_t* labels) {
  if (ids.size > 0 && labels == nullptr) throw InvalidArgument("labels: null pointer");
  std::vector<std::vector<idx_t>> sid(shards_.size());
  std::vector<std::vector<std::int32_t>> slab(shards_.size());
  for (std::size_t i = 0; i < ids.size; ++i) {
    const auto it = shard_of_.find(ids.data[i]);
    if (it == shard_of_.end())
      throw InvalidArgument("labels: ID " + std::to_string(ids.data[i]) + " is not in the index");
    if (labels[i] < 0 || labels[i] > kMaxLabel) throw InvalidArgument("labels: value outside [0, 63]");
    sid[it->second].push_back(ids.data[i]);
    slab[it->second].push_back(labels[i]);
  }
  for (std::size_t s = 0; s < shards_.size(); ++s) {
    if (!sid[s].empty()) shards_[s]->set_labels(IdView{sid[s].data(), sid[s].size()}, slab[s].data());
  }
}

std::size_t ShardedFlatIndex::remove_ids(IdView ids) {
  std::vector<std::vector<idx_t>> sid(shards_.size());
  for (std::size_t i = 0; i < ids.size; ++i) {
    const auto it = shard_of_.find(ids.data[i]);
    if (it != shard_of_.end()) sid[it->second].push_back(ids.data[i]);
  }
  std::size_t n = 0;
  for (std::size_t s = 0; s < shards_.size(); ++s) {
    if (!sid[s].empty()) n += shards_[s]->remove_ids(IdView{sid[s].data(), sid[s].size()});
  }
  return n;
}

void ShardedFlatIndex::export_rows(std::vector<float>& vectors, std::vector<idx_t>& ids,
                                   std::vector<std::int32_t>& labels) const {
  vectors.clear();
  ids.clear();
  labels.clear();
  std::vector<float> v;
  std::vector<idx_t> i;
  std::vector<std::int32_t> l;
  for (const auto& sh : shards_) {
    sh->export_rows(v, i, l);
    vectors.insert(vectors.end(), v.begin(), v.end());
    ids.insert(ids.end(), i.begin(), i.end());
    labels.insert(labels.end(), l.begin(), l.end());
  }
}

IndexStats ShardedFlatIndex::stats() const {
  IndexStats st;
  st.ntotal = size();
  st.dimension = dimension();
  st.metric = metric();
  st.device = device();
  st.host_bytes = registry_.memory_bytes();
  for (const auto& sh : shards_) {
    const IndexStats p = sh->stats();
    st.host_bytes += p.host_bytes;
    st.device_bytes += p.device_bytes;
  }
  return st;
}

std::vector<std::size_t> ShardedFlatIndex::shard_sizes() const {
  std::vector<std::size_t> out;
  for (const auto& sh : shards_) out.push_back(sh->size());
  return out;
}

// ---------------------------------------------------------------- replication

ReplicatedFlatIndex::ReplicatedFlatIndex(const IndexConfig& config, const std::vector<Device>& devices)
    : config_(config), devices_(devices) {
  if (devices_.empty()) throw InvalidArgument("ReplicatedFlatIndex needs at least one device");
  for (const Device& dev : devices_) {
    IndexConfig c = config_;
    c.device = dev;
    replicas_.push_back(make_flat_index(c));
  }
}

ReplicatedFlatIndex::~ReplicatedFlatIndex() = default;

template <typename F>
void ReplicatedFlatIndex::for_each_replica(F&& f) {
  // Replica 0 first: it validates the input, so a bad call changes nothing.
  f(*replicas_.front());
  std::vector<std::exception_ptr> errors(replicas_.size());
  std::vector<std::thread> workers;
  for (std::size_t r = 1; r < replicas_.size(); ++r) {
    workers.emplace_back([&, r] {
      try {
        f(*replicas_[r]);
      } catch (...) {
        errors[r] = std::current_exception();
      }
    });
  }
  for (auto& w : workers) w.join();
  for (const auto& e : errors) {
    if (e) std::rethrow_exception(e);
  }
}

void ReplicatedFlatIndex::add(MatrixView vectors) {
  detail::validate_matrix(vectors, dimension(), "vectors");
  // Explicit IDs keep every replica identical.
  std::vector<idx_t> ids(vectors.rows);
  const idx_t start = next_auto_;
  for (std::size_t i = 0; i < vectors.rows; ++i) ids[i] = start + static_cast<idx_t>(i);
  add_with_ids(vectors, IdView{ids.data(), ids.size()});
}

void ReplicatedFlatIndex::add_with_ids(MatrixView vectors, IdView ids) {
  for_each_replica([&](Index& r) { r.add_with_ids(vectors, ids); });
  for (std::size_t i = 0; i < ids.size; ++i) next_auto_ = std::max(next_auto_, ids.data[i] + 1);
}

SearchResult ReplicatedFlatIndex::search(MatrixView queries, const SearchParams& params) const {
  detail::validate_k(params.k);
  detail::validate_matrix(queries, dimension(), "queries");
  const std::size_t nq = queries.rows, k = static_cast<std::size_t>(params.k), R = replicas_.size();
  SearchResult out;
  out.num_queries = nq;
  out.k = k;
  out.scores.assign(nq * k, worst_score(metric()));
  out.ids.assign(nq * k, kInvalidId);
  if (nq == 0) return out;
  const std::size_t per = (nq + R - 1) / R;
  std::vector<SearchResult> parts(R);
  std::vector<std::exception_ptr> errors(R);
  std::vector<std::thread> workers;
  for (std::size_t r = 0; r < R; ++r) {
    const std::size_t q0 = r * per;
    if (q0 >= nq) break;
    const std::size_t cnt = std::min(per, nq - q0);
    workers.emplace_back([&, r, q0, cnt] {
      try {
        parts[r] = replicas_[r]->search(MatrixView{queries.row(q0), cnt, queries.cols}, params);
      } catch (...) {
        errors[r] = std::current_exception();
      }
    });
  }
  for (auto& w : workers) w.join();
  for (const auto& e : errors) {
    if (e) std::rethrow_exception(e);
  }
  if (params.collect_timings) out.timings = SearchTimings{0.0, 0.0, 0.0, 0.0, 0};
  for (std::size_t r = 0; r < R; ++r) {
    const std::size_t q0 = r * per;
    if (q0 >= nq) break;
    std::copy(parts[r].scores.begin(), parts[r].scores.end(),
              out.scores.begin() + static_cast<std::ptrdiff_t>(q0 * k));
    std::copy(parts[r].ids.begin(), parts[r].ids.end(),
              out.ids.begin() + static_cast<std::ptrdiff_t>(q0 * k));
    if (params.collect_timings) {
      out.timings.h2d_ms = std::max(out.timings.h2d_ms, parts[r].timings.h2d_ms);
      out.timings.distance_ms = std::max(out.timings.distance_ms, parts[r].timings.distance_ms);
      out.timings.topk_ms = std::max(out.timings.topk_ms, parts[r].timings.topk_ms);
      out.timings.d2h_ms = std::max(out.timings.d2h_ms, parts[r].timings.d2h_ms);
      out.timings.num_tiles = std::max(out.timings.num_tiles, parts[r].timings.num_tiles);
    }
  }
  return out;
}

void ReplicatedFlatIndex::reset() {
  for (auto& r : replicas_) r->reset();
  next_auto_ = 0;
}

IndexStats ReplicatedFlatIndex::stats() const {
  IndexStats st;
  st.ntotal = size();
  st.dimension = dimension();
  st.metric = metric();
  st.device = device();
  for (const auto& r : replicas_) {
    const IndexStats p = r->stats();
    st.host_bytes += p.host_bytes;
    st.device_bytes += p.device_bytes;
  }
  return st;
}

void ReplicatedFlatIndex::set_labels(IdView ids, const std::int32_t* labels) {
  for_each_replica([&](Index& r) { r.set_labels(ids, labels); });
}

std::size_t ReplicatedFlatIndex::remove_ids(IdView ids) {
  std::size_t n = 0;
  bool first = true;
  for_each_replica([&](Index& r) {
    const std::size_t m = r.remove_ids(ids);
    if (first) {
      n = m;
      first = false;
    }
  });
  return n;
}

void ReplicatedFlatIndex::export_rows(std::vector<float>& vectors, std::vector<idx_t>& ids,
                                      std::vector<std::int32_t>& labels) const {
  replicas_.front()->export_rows(vectors, ids, labels);
}

std::unique_ptr<Index> make_replicated_flat_index(const IndexConfig& config, std::string_view device_list) {
  return std::make_unique<ReplicatedFlatIndex>(config, parse_device_list(device_list));
}

}  // namespace warpindex
