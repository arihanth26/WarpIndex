// SPDX-License-Identifier: MIT
//
// pybind11 bindings: module `warpindex._warpindex`.
//
// The public Python API (warpindex.FlatIndex, IVFFlatIndex, IVFPQIndex,
// StreamingFlatIndex, load) is a thin pure-Python layer in python/warpindex;
// this module exposes the native indexes with minimal policy.
//
// Memory: inputs are accepted as C-contiguous float32 / int64 / int32 arrays
// (`forcecast` converts other dtypes, copying only when necessary). Results
// are returned without copying: result vectors are moved into heap storage
// owned by a capsule attached to the returned NumPy arrays. The GIL is
// released while the index computes.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "warpindex/runtime.hpp"
#include "warpindex/warpindex.hpp"

namespace py = pybind11;
using namespace warpindex;

namespace {

using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;
using IdArray = py::array_t<idx_t, py::array::c_style | py::array::forcecast>;
using LabelArray = py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>;

MatrixView as_matrix(const FloatArray& a, const char* what) {
  if (a.ndim() != 2) {
    throw InvalidArgument(std::string(what) + " must be a 2-D array (got " + std::to_string(a.ndim()) +
                          "-D)");
  }
  return MatrixView{a.data(), static_cast<std::size_t>(a.shape(0)), static_cast<std::size_t>(a.shape(1))};
}

template <typename T>
py::array_t<T> to_numpy(std::vector<T>&& v, std::size_t rows, std::size_t cols) {
  auto* heap = new std::vector<T>(std::move(v));
  py::capsule owner(heap, [](void* p) { delete static_cast<std::vector<T>*>(p); });
  return py::array_t<T>({static_cast<py::ssize_t>(rows), static_cast<py::ssize_t>(cols)}, heap->data(),
                        owner);
}

template <typename T>
py::array_t<T> to_numpy_1d(std::vector<T>&& v) {
  auto* heap = new std::vector<T>(std::move(v));
  py::capsule owner(heap, [](void* p) { delete static_cast<std::vector<T>*>(p); });
  return py::array_t<T>({static_cast<py::ssize_t>(heap->size())}, heap->data(), owner);
}

IdView as_ids(const IdArray& ids) {
  if (ids.ndim() != 1) throw InvalidArgument("ids must be a 1-D array");
  return IdView{ids.data(), static_cast<std::size_t>(ids.shape(0))};
}

std::unique_ptr<Index> make_index(std::size_t dimension, const std::string& metric, const std::string& device,
                                  std::size_t max_workspace_bytes, int cuda_block_size,
                                  const std::string& distance_kernel, const std::string& topk,
                                  const std::string& mode) {
  IndexConfig c;
  c.dimension = dimension;
  c.metric = parse_metric(metric);
  c.device = parse_device_list(device).front();
  c.max_workspace_bytes = max_workspace_bytes;
  c.cuda_block_size = cuda_block_size;
  c.distance_kernel = parse_distance_kernel(distance_kernel);
  c.topk_algorithm = parse_topk_algorithm(topk);
  if (mode == "replicate") return make_replicated_flat_index(c, device);
  if (mode != "shard") throw InvalidArgument("mode must be 'shard' or 'replicate'");
  return make_flat_index_for_devices(c, device);  // "cuda:0,cuda:1" -> sharded
}

IndexConfig base_config(std::size_t dimension, const std::string& metric, const std::string& device,
                        std::size_t max_workspace_bytes) {
  IndexConfig c;
  c.dimension = dimension;
  c.metric = parse_metric(metric);
  c.device = Device::parse(device);
  c.max_workspace_bytes = max_workspace_bytes;
  return c;
}

std::unique_ptr<IvfIndex> make_ivf(std::size_t dimension, const std::string& metric,
                                   const std::string& device, std::size_t nlist, std::size_t nprobe,
                                   int kmeans_iters, std::uint64_t seed, std::size_t max_train_points,
                                   std::size_t max_workspace_bytes, bool fp16_storage,
                                   std::size_t gpu_cache_bytes, const std::string& cache_policy,
                                   const std::string& topk) {
  IvfConfig v;
  v.nlist = nlist;
  v.nprobe = nprobe;
  v.kmeans_iters = kmeans_iters;
  v.seed = seed;
  v.max_train_points = max_train_points;
  v.fp16_storage = fp16_storage;
  v.gpu_cache_bytes = gpu_cache_bytes;
  v.cache_policy = cache_policy;
  IndexConfig c = base_config(dimension, metric, device, max_workspace_bytes);
  c.topk_algorithm = parse_topk_algorithm(topk);
  return make_ivf_flat_index(c, v);
}

std::unique_ptr<IvfPqIndex> make_pq(std::size_t dimension, const std::string& metric,
                                    const std::string& device, std::size_t nlist, std::size_t nprobe,
                                    std::size_t m, int kmeans_iters, int pq_iters, std::uint64_t seed,
                                    std::size_t max_train_points, bool keep_raw,
                                    std::size_t max_workspace_bytes, bool rerank_on_gpu) {
  IvfPqConfig p;
  p.ivf.nlist = nlist;
  p.ivf.nprobe = nprobe;
  p.ivf.kmeans_iters = kmeans_iters;
  p.ivf.seed = seed;
  p.ivf.max_train_points = max_train_points;
  p.m = m;
  p.pq_iters = pq_iters;
  p.keep_raw = keep_raw;
  p.rerank_on_gpu = rerank_on_gpu;
  return make_ivf_pq_index(base_config(dimension, metric, device, max_workspace_bytes), p);
}

std::unique_ptr<StreamingIndex> make_stream(std::size_t dimension, const std::string& metric,
                                            const std::string& device, std::size_t chunk_rows,
                                            const std::string& storage_path, bool drop_page_cache,
                                            std::size_t max_workspace_bytes, const std::string& topk) {
  IndexConfig c = base_config(dimension, metric, device, max_workspace_bytes);
  c.topk_algorithm = parse_topk_algorithm(topk);
  StreamingConfig sc;
  sc.chunk_rows = chunk_rows;
  sc.storage_path = storage_path;
  sc.drop_page_cache = drop_page_cache;
  return make_streaming_flat_index(c, sc);
}

void add_train(IvfIndex& self, const FloatArray& vectors) {
  const MatrixView v = as_matrix(vectors, "vectors");
  py::gil_scoped_release nogil;
  self.train(v);
}

}  // namespace

PYBIND11_MODULE(_warpindex, m) {
  m.doc() = "WarpIndex native extension (use the `warpindex` package instead)";

  // Exception mapping. Derived types are registered after the base so that
  // pybind11 (which tries the most recently registered translator first)
  // maps each C++ type to its most specific Python class.
  auto& err_base = py::register_exception<Error>(m, "WarpIndexError", PyExc_RuntimeError);
  py::register_exception<InvalidArgument>(m, "InvalidArgumentError", PyExc_ValueError);
  py::register_exception<NotSupported>(m, "NotSupportedError", err_base.ptr());
  py::register_exception<CudaError>(m, "CudaError", err_base.ptr());
  py::register_exception<ResourceLimitExceeded>(m, "ResourceLimitError", err_base.ptr());

  m.def("version", &version);
  m.def("built_with_cuda", &built_with_cuda);
  m.def("cuda_device_count", &cuda_device_count);
  m.def("cuda_unavailable_reason", &cuda_unavailable_reason);

  py::class_<Index>(m, "NativeFlatIndex")
      .def(py::init(&make_index), py::arg("dimension"), py::arg("metric") = "l2", py::arg("device") = "cpu",
           py::arg("max_workspace_bytes") = std::size_t{512} << 20, py::arg("cuda_block_size") = 256,
           py::arg("distance_kernel") = "tiled", py::arg("topk") = "auto", py::arg("mode") = "shard")
      .def_property_readonly("dimension", &Index::dimension)
      .def_property_readonly("metric", [](const Index& i) { return std::string(metric_name(i.metric())); })
      .def_property_readonly("device", [](const Index& i) { return i.device().to_string(); })
      .def_property_readonly("ntotal", &Index::size)
      .def_property_readonly("kind",
                             [](const Index& i) -> std::string {
                               if (dynamic_cast<const IvfPqIndex*>(&i)) return "ivf_pq";
                               if (dynamic_cast<const IvfIndex*>(&i)) return "ivf_flat";
                               if (dynamic_cast<const StreamingIndex*>(&i)) return "streaming";
                               return "flat";
                             })
      .def("__len__", &Index::size)
      .def(
          "add",
          [](Index& self, const FloatArray& vectors) {
            const MatrixView v = as_matrix(vectors, "vectors");
            py::gil_scoped_release nogil;
            self.add(v);
          },
          py::arg("vectors"))
      .def(
          "add_with_ids",
          [](Index& self, const FloatArray& vectors, const IdArray& ids) {
            const MatrixView v = as_matrix(vectors, "vectors");
            const IdView iv = as_ids(ids);
            py::gil_scoped_release nogil;
            self.add_with_ids(v, iv);
          },
          py::arg("vectors"), py::arg("ids"))
      .def(
          "search",
          [](const Index& self, const FloatArray& queries, std::int64_t k, bool collect_timings,
             std::int64_t nprobe, std::uint64_t label_mask, double adaptive_ratio, std::int64_t rerank,
             const std::optional<LabelArray>& query_tags, double tag_exact_fraction, bool tag_aware_probing) {
            const MatrixView q = as_matrix(queries, "queries");
            SearchParams p;
            if (query_tags) {  // nq x T int32, -1 = unused slot
              if (query_tags->ndim() != 2 || static_cast<std::size_t>(query_tags->shape(0)) != q.rows) {
                throw InvalidArgument("query_tags must be a (nq, T) int32 array");
              }
              p.query_tags = query_tags->data();
              p.query_tag_stride = query_tags->shape(1);
            }
            p.tag_exact_fraction = tag_exact_fraction;
            p.tag_aware_probing = tag_aware_probing;
            p.k = k;
            p.collect_timings = collect_timings;
            p.nprobe = nprobe;
            p.label_mask = label_mask;
            p.adaptive_ratio = adaptive_ratio;
            p.rerank = rerank;
            SearchResult r;
            {
              py::gil_scoped_release nogil;
              r = self.search(q, p);
            }
            py::dict timings;
            timings["h2d_ms"] = r.timings.h2d_ms;
            timings["distance_ms"] = r.timings.distance_ms;
            timings["topk_ms"] = r.timings.topk_ms;
            timings["d2h_ms"] = r.timings.d2h_ms;
            timings["num_tiles"] = r.timings.num_tiles;
            timings["merge_ms"] = r.timings.merge_ms;
            const std::size_t nq = r.num_queries, kk = r.k;
            return py::make_tuple(to_numpy(std::move(r.scores), nq, kk), to_numpy(std::move(r.ids), nq, kk),
                                  timings);
          },
          py::arg("queries"), py::arg("k"), py::arg("collect_timings") = false, py::arg("nprobe") = 0,
          py::arg("label_mask") = kAllLabels, py::arg("adaptive_ratio") = 0.0, py::arg("rerank") = 0,
          py::arg("query_tags") = std::nullopt, py::arg("tag_exact_fraction") = 1e-3,
          py::arg("tag_aware_probing") = true)
      .def(
          "set_tags",
          [](Index& self, const IdArray& ids,
             const py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>& indptr,
             const LabelArray& tags) {
            if (indptr.ndim() != 1 || indptr.shape(0) != ids.shape(0) + 1 || tags.ndim() != 1) {
              throw InvalidArgument("set_tags: indptr must have len(ids) + 1 entries and tags must be 1-D");
            }
            const std::int64_t* ip = indptr.data();
            if (ip[ids.shape(0)] > tags.shape(0) || ip[0] < 0)
              throw InvalidArgument("set_tags: indptr out of range");
            py::gil_scoped_release nogil;
            self.set_tags(as_ids(ids), ip, tags.data());
          },
          py::arg("ids"), py::arg("indptr"), py::arg("tags"))
      .def(
          "set_labels",
          [](Index& self, const IdArray& ids, const LabelArray& labels) {
            if (labels.ndim() != 1 || labels.shape(0) != ids.shape(0)) {
              throw InvalidArgument("ids and labels must be 1-D arrays of the same length");
            }
            self.set_labels(as_ids(ids), labels.data());
          },
          py::arg("ids"), py::arg("labels"))
      .def(
          "remove_ids", [](Index& self, const IdArray& ids) { return self.remove_ids(as_ids(ids)); },
          py::arg("ids"))
      .def("export_rows",
           [](const Index& self) {
             std::vector<float> v;
             std::vector<idx_t> i;
             std::vector<std::int32_t> l;
             self.export_rows(v, i, l);
             const std::size_t n = i.size(), d = self.dimension();
             return py::make_tuple(to_numpy(std::move(v), n, d), to_numpy_1d(std::move(i)),
                                   to_numpy_1d(std::move(l)));
           })
      .def(
          "save",
          [](const Index& self, const std::string& path) {
            py::gil_scoped_release nogil;
            save_index(self, path);
          },
          py::arg("path"))
      .def("reset", &Index::reset)
      .def("stats", [](const Index& self) {
        const IndexStats s = self.stats();
        py::dict d;
        d["ntotal"] = s.ntotal;
        d["dimension"] = s.dimension;
        d["metric"] = std::string(metric_name(s.metric));
        d["device"] = s.device.to_string();
        d["host_bytes"] = s.host_bytes;
        d["device_bytes"] = s.device_bytes;
        return d;
      });

  py::class_<IvfIndex, Index>(m, "NativeIVFFlatIndex")
      .def(py::init(&make_ivf), py::arg("dimension"), py::arg("metric") = "l2", py::arg("device") = "cpu",
           py::arg("nlist") = 1024, py::arg("nprobe") = 16, py::arg("kmeans_iters") = 20,
           py::arg("seed") = 1234, py::arg("max_train_points") = std::size_t{256} * 1024,
           py::arg("max_workspace_bytes") = std::size_t{512} << 20, py::arg("fp16_storage") = false,
           py::arg("gpu_cache_bytes") = 0, py::arg("cache_policy") = "lru", py::arg("topk") = "auto")
      .def("train", &add_train, py::arg("vectors"))
      .def(
          "warm_cache",
          [](IvfIndex& self, const FloatArray& queries, std::size_t nprobe) {
            const MatrixView q = as_matrix(queries, "queries");
            py::gil_scoped_release nogil;
            self.warm_cache(q, nprobe);
          },
          py::arg("queries"), py::arg("nprobe"))
      .def("cache_stats",
           [](const IvfIndex& self) {
             const IvfCacheStats c = self.cache_stats();
             py::dict d;
             d["slots"] = c.slots;
             d["pages"] = c.slots;
             d["resident"] = c.resident;
             d["pinned"] = c.pinned;
             d["hits"] = c.hits;
             d["misses"] = c.misses;
             d["bytes_h2d"] = c.bytes_h2d;
             d["chunks"] = c.chunks;
             return d;
           })
      .def("reset_cache_stats", &IvfIndex::reset_cache_stats)
      .def_property_readonly("is_trained", &IvfIndex::is_trained)
      .def_property_readonly("nlist", [](const IvfIndex& i) { return i.ivf_config().nlist; })
      .def_property(
          "nprobe", [](const IvfIndex& i) { return i.ivf_config().nprobe; }, &IvfIndex::set_nprobe)
      .def("list_sizes", &IvfIndex::list_sizes)
      .def("centroids",
           [](const IvfIndex& i) {
             return to_numpy(i.centroids(), i.is_trained() ? i.ivf_config().nlist : 0, i.dimension());
           })
      .def(
          "set_centroids",
          [](IvfIndex& self, const FloatArray& c) {
            const MatrixView v = as_matrix(c, "centroids");
            self.set_centroids(std::vector<float>(v.data, v.data + v.rows * v.cols));
          },
          py::arg("centroids"))
      .def(
          "probe_lists",
          [](const IvfIndex& self, const FloatArray& queries, std::size_t nprobe) {
            const MatrixView q = as_matrix(queries, "queries");
            auto r = self.probe_lists(q, nprobe);
            const std::size_t np = q.rows ? r.size() / q.rows : 0;
            return to_numpy(std::move(r), q.rows, np);
          },
          py::arg("queries"), py::arg("nprobe"));

  py::class_<IvfPqIndex, IvfIndex>(m, "NativeIVFPQIndex")
      .def(py::init(&make_pq), py::arg("dimension"), py::arg("metric") = "l2", py::arg("device") = "cpu",
           py::arg("nlist") = 1024, py::arg("nprobe") = 16, py::arg("m") = 16, py::arg("kmeans_iters") = 20,
           py::arg("pq_iters") = 20, py::arg("seed") = 1234,
           py::arg("max_train_points") = std::size_t{256} * 1024, py::arg("keep_raw") = false,
           py::arg("max_workspace_bytes") = std::size_t{512} << 20, py::arg("rerank_on_gpu") = true)
      .def_property_readonly("m", [](const IvfPqIndex& i) { return i.pq_config().m; })
      .def_property_readonly("keep_raw", [](const IvfPqIndex& i) { return i.pq_config().keep_raw; })
      .def_property_readonly("code_bytes", &IvfPqIndex::code_bytes)
      .def("codebooks", [](const IvfPqIndex& i) {
        auto cb = i.codebooks();
        const std::size_t ds = i.dimension() / i.pq_config().m;
        const std::size_t rows = cb.size() / ds;
        return to_numpy(std::move(cb), rows, ds);
      });

  py::class_<StreamingIndex, Index>(m, "NativeStreamingIndex")
      .def(py::init(&make_stream), py::arg("dimension"), py::arg("metric") = "l2",
           py::arg("device") = "cuda:0", py::arg("chunk_rows") = std::size_t{1} << 20,
           py::arg("storage_path") = "", py::arg("drop_page_cache") = false,
           py::arg("max_workspace_bytes") = std::size_t{512} << 20, py::arg("topk") = "auto")
      .def("last_stats", [](const StreamingIndex& s) {
        const StreamingStats st = s.last_stats();
        py::dict d;
        d["chunks"] = st.chunks;
        d["bytes_h2d"] = st.bytes_h2d;
        d["wall_ms"] = st.wall_ms;
        d["read_ms"] = st.read_ms;
        return d;
      });

  m.def(
      "load_index",
      [](const std::string& path, const std::string& device, std::size_t max_workspace_bytes) {
        IndexConfig c;
        c.max_workspace_bytes = max_workspace_bytes;
        py::gil_scoped_release nogil;
        return load_index(path, device, c);
      },
      py::arg("path"), py::arg("device") = "cpu", py::arg("max_workspace_bytes") = std::size_t{512} << 20);
  m.def(
      "measure_h2d_bandwidth_gbps",
      [](std::size_t bytes, int device, bool pinned, int reps) {
        py::gil_scoped_release nogil;
        return measure_h2d_bandwidth_gbps(bytes, device, pinned, reps);
      },
      py::arg("bytes") = std::size_t{256} << 20, py::arg("device") = 0, py::arg("pinned") = true,
      py::arg("reps") = 5);
}
