// SPDX-License-Identifier: MIT
//
// Sharded flat index: one flat index per device, searched in parallel, with
// an exact host-side merge (Phase 7 starting point).
//
// Semantics are identical to a single flat index: every vector is scored by
// exactly one shard with the same kernels, and the merge applies the same
// (score, then ascending ID) order, so results equal the single-device result
// bit for bit when all shards use the same backend and kernels.
//
// Devices may repeat (e.g. {cuda:0, cuda:0}) and may be CPU devices; that is
// how the merge is tested on machines with one GPU or none.
//
// Thread-safety: as Index. search() runs one std::thread per shard
// internally; callers must not run concurrent searches on one sharded index.
#pragma once

#include <cstdint>
#include <memory>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "warpindex/config.hpp"
#include "warpindex/index.hpp"
#include "warpindex/vector_store.hpp"

namespace warpindex {

class ShardedFlatIndex final : public Index {
 public:
  /// `config.device` is ignored; one shard is created per entry of `devices`.
  ShardedFlatIndex(const IndexConfig& config, const std::vector<Device>& devices);
  ~ShardedFlatIndex() override;

  std::size_t dimension() const noexcept override { return config_.dimension; }
  Metric metric() const noexcept override { return config_.metric; }
  Device device() const noexcept override { return devices_.front(); }
  std::size_t size() const noexcept override;

  void add(MatrixView vectors) override;
  void add_with_ids(MatrixView vectors, IdView ids) override;
  SearchResult search(MatrixView queries, const SearchParams& params) const override;
  void reset() override;
  IndexStats stats() const override;
  void set_labels(IdView ids, const std::int32_t* labels) override;
  std::size_t remove_ids(IdView ids) override;
  void export_rows(std::vector<float>& vectors, std::vector<idx_t>& ids,
                   std::vector<std::int32_t>& labels) const override;

  std::size_t num_shards() const noexcept { return shards_.size(); }
  const std::vector<Device>& devices() const noexcept { return devices_; }
  /// Vectors stored on each shard.
  std::vector<std::size_t> shard_sizes() const;

 private:
  void add_rows(MatrixView vectors, const std::vector<idx_t>& ids);

  IndexConfig config_;
  std::vector<Device> devices_;
  std::vector<std::unique_ptr<Index>> shards_;
  IdRegistry registry_;
  std::unordered_map<idx_t, std::uint32_t> shard_of_;
};

/// Parses "cpu", "cuda:0" or a comma-separated list such as
/// "cuda:0,cuda:1,cuda:2". Throws InvalidArgument.
/// Phase 7 replication: every device holds a full copy; a search splits the
/// query batch into contiguous parts, one per replica, searched in parallel.
/// Throughput scales with replicas; capacity does not (see sharding for that).
class ReplicatedFlatIndex final : public Index {
 public:
  ReplicatedFlatIndex(const IndexConfig& config, const std::vector<Device>& devices);
  ~ReplicatedFlatIndex() override;

  std::size_t dimension() const noexcept override { return config_.dimension; }
  Metric metric() const noexcept override { return config_.metric; }
  Device device() const noexcept override { return devices_.front(); }
  std::size_t size() const noexcept override { return replicas_.front()->size(); }
  void add(MatrixView vectors) override;
  void add_with_ids(MatrixView vectors, IdView ids) override;
  SearchResult search(MatrixView queries, const SearchParams& params) const override;
  void reset() override;
  IndexStats stats() const override;
  void set_labels(IdView ids, const std::int32_t* labels) override;
  std::size_t remove_ids(IdView ids) override;
  void export_rows(std::vector<float>& vectors, std::vector<idx_t>& ids,
                   std::vector<std::int32_t>& labels) const override;
  std::size_t num_replicas() const noexcept { return replicas_.size(); }

 private:
  template <typename F>
  void for_each_replica(F&& f);
  IndexConfig config_;
  std::vector<Device> devices_;
  std::vector<std::unique_ptr<Index>> replicas_;
  idx_t next_auto_ = 0;
};

std::unique_ptr<Index> make_replicated_flat_index(const IndexConfig& config, std::string_view device_list);

std::vector<Device> parse_device_list(std::string_view text);

/// A flat index for one device, or a ShardedFlatIndex for several
/// ("cuda:0,cuda:1").
std::unique_ptr<Index> make_flat_index_for_devices(const IndexConfig& config, std::string_view device_list);

}  // namespace warpindex
