// SPDX-License-Identifier: MIT
#include "warpindex/persistence.hpp"

#include <cstring>
#include <fstream>

#include "index/serialize.hpp"
#include "warpindex/ivf_index.hpp"
#include "warpindex/ivf_pq_index.hpp"
#include "warpindex/sharded_index.hpp"

namespace warpindex {

namespace {
constexpr char kMagic[8] = {'W', 'A', 'R', 'P', 'I', 'D', 'X', '1'};
constexpr std::uint32_t kVersion = 1;

void write_ivf_config(detail::Writer& w, const IvfConfig& c) {
  w.pod<std::uint64_t>(c.nlist);
  w.pod<std::uint64_t>(c.nprobe);
  w.pod<std::int32_t>(c.kmeans_iters);
  w.pod<std::uint64_t>(c.seed);
  w.pod<std::uint64_t>(c.max_train_points);
  w.pod<std::uint8_t>(c.fp16_storage ? 1 : 0);
  w.pod<std::uint64_t>(c.gpu_cache_bytes);
  w.str(c.cache_policy);
}

IvfConfig read_ivf_config(detail::Reader& r) {
  IvfConfig c;
  c.nlist = r.pod<std::uint64_t>();
  c.nprobe = r.pod<std::uint64_t>();
  c.kmeans_iters = r.pod<std::int32_t>();
  c.seed = r.pod<std::uint64_t>();
  c.max_train_points = r.pod<std::uint64_t>();
  c.fp16_storage = r.pod<std::uint8_t>() != 0;
  c.gpu_cache_bytes = r.pod<std::uint64_t>();
  c.cache_policy = r.str(16);
  return c;
}

void apply_labels(Index& index, const std::vector<idx_t>& ids, const std::vector<std::int32_t>& labels) {
  std::vector<idx_t> li;
  std::vector<std::int32_t> ll;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (labels[i] != 0) {
      li.push_back(ids[i]);
      ll.push_back(labels[i]);
    }
  }
  if (!li.empty()) index.set_labels(IdView{li.data(), li.size()}, ll.data());
}

void check_rows(const std::vector<float>& v, const std::vector<idx_t>& ids,
                const std::vector<std::int32_t>& l, std::size_t d) {
  if (v.size() != ids.size() * d || l.size() != ids.size())
    throw InvalidArgument("index load: inconsistent row data");
}
}  // namespace

void save_index(const Index& index, const std::string& path) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) throw Error("index save: cannot open '" + path + "' for writing");
  detail::Writer w(out);
  out.write(kMagic, sizeof(kMagic));
  w.pod(kVersion);
  std::vector<float> v;
  std::vector<idx_t> ids;
  std::vector<std::int32_t> labels;
  if (const auto* pq = dynamic_cast<const IvfPqIndex*>(&index)) {
    w.str("ivf_pq");
    w.pod<std::uint64_t>(index.dimension());
    w.pod<std::int32_t>(static_cast<std::int32_t>(index.metric()));
    pq->save_payload(out);
  } else if (const auto* ivf = dynamic_cast<const IvfIndex*>(&index)) {
    w.str("ivf_flat");
    w.pod<std::uint64_t>(index.dimension());
    w.pod<std::int32_t>(static_cast<std::int32_t>(index.metric()));
    write_ivf_config(w, ivf->ivf_config());
    w.vec(ivf->centroids());
    index.export_rows(v, ids, labels);
    w.vec(v);
    w.vec(ids);
    w.vec(labels);
  } else {
    w.str("flat");
    w.pod<std::uint64_t>(index.dimension());
    w.pod<std::int32_t>(static_cast<std::int32_t>(index.metric()));
    index.export_rows(v, ids, labels);
    w.vec(v);
    w.vec(ids);
    w.vec(labels);
  }
  out.flush();
  if (!out) throw Error("index save: write to '" + path + "' failed");
}

std::unique_ptr<Index> load_index(const std::string& path, std::string_view device,
                                  const IndexConfig& config) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw InvalidArgument("index load: cannot open '" + path + "'");
  char magic[8];
  in.read(magic, sizeof(magic));
  if (!in || std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) {
    throw InvalidArgument("index load: '" + path + "' is not a WarpIndex file");
  }
  detail::Reader r(in);
  if (r.pod<std::uint32_t>() != kVersion) throw InvalidArgument("index load: unsupported file version");
  const std::string kind = r.str(64);
  IndexConfig c = config;
  c.dimension = r.pod<std::uint64_t>();
  const auto m = r.pod<std::int32_t>();
  if (m < 0 || m > 2) throw InvalidArgument("index load: corrupt metric");
  c.metric = static_cast<Metric>(m);
  c.validate();

  if (kind == "flat") {
    const auto v = r.vec<float>();
    const auto ids = r.vec<idx_t>();
    const auto labels = r.vec<std::int32_t>();
    check_rows(v, ids, labels, c.dimension);
    auto index = make_flat_index_for_devices(c, device);
    if (!ids.empty())
      index->add_with_ids(MatrixView{v.data(), ids.size(), c.dimension}, IdView{ids.data(), ids.size()});
    apply_labels(*index, ids, labels);
    return index;
  }
  if (kind == "ivf_flat") {
    const IvfConfig ivf = read_ivf_config(r);
    const auto cents = r.vec<float>();
    const auto v = r.vec<float>();
    const auto ids = r.vec<idx_t>();
    const auto labels = r.vec<std::int32_t>();
    check_rows(v, ids, labels, c.dimension);
    c.device = Device::parse(device);
    auto index = make_ivf_flat_index(c, ivf);
    index->set_centroids(cents);
    if (!ids.empty())
      index->add_with_ids(MatrixView{v.data(), ids.size(), c.dimension}, IdView{ids.data(), ids.size()});
    apply_labels(*index, ids, labels);
    return index;
  }
  if (kind == "ivf_pq") {
    c.device = Device::parse(device);
    return load_ivf_pq_payload(in, c);
  }
  throw InvalidArgument("index load: unknown index kind '" + kind + "'");
}

}  // namespace warpindex
