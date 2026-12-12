// SPDX-License-Identifier: MIT
//
// pybind11 bindings: module `warpindex._warpindex`.
//
// The public Python API (warpindex.FlatIndex) is a thin pure-Python wrapper
// in python/warpindex/_flat.py that normalises NumPy inputs; this module
// exposes the native index with minimal policy.
//
// Memory: inputs are accepted as C-contiguous float32 / int64 arrays
// (`forcecast` converts other dtypes, copying only when necessary). Results
// are returned without copying: the SearchResult vectors are moved into
// heap storage owned by a capsule attached to the returned NumPy arrays.
// The GIL is released while the index computes.
//
// STATUS: built and tested on the CPU device in CI (python-extension job);
// the CUDA device path is untested. See docs/DEVELOPMENT_STATUS.md.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "warpindex/warpindex.hpp"

namespace py = pybind11;
using namespace warpindex;

namespace {

using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;
using IdArray = py::array_t<idx_t, py::array::c_style | py::array::forcecast>;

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

std::unique_ptr<Index> make_index(std::size_t dimension, const std::string& metric, const std::string& device,
                                  std::size_t max_workspace_bytes, int cuda_block_size,
                                  const std::string& distance_kernel, const std::string& topk) {
  IndexConfig c;
  c.dimension = dimension;
  c.metric = parse_metric(metric);
  c.device = parse_device_list(device).front();
  c.max_workspace_bytes = max_workspace_bytes;
  c.cuda_block_size = cuda_block_size;
  c.distance_kernel = parse_distance_kernel(distance_kernel);
  c.topk_algorithm = parse_topk_algorithm(topk);
  return make_flat_index_for_devices(c, device);  // "cuda:0,cuda:1" -> sharded
}

std::unique_ptr<IvfIndex> make_ivf(std::size_t dimension, const std::string& metric,
                                   const std::string& device, std::size_t nlist, std::size_t nprobe,
                                   int kmeans_iters, std::uint64_t seed, std::size_t max_train_points,
                                   std::size_t max_workspace_bytes) {
  IndexConfig c;
  c.dimension = dimension;
  c.metric = parse_metric(metric);
  c.device = Device::parse(device);
  c.max_workspace_bytes = max_workspace_bytes;
  IvfConfig v;
  v.nlist = nlist;
  v.nprobe = nprobe;
  v.kmeans_iters = kmeans_iters;
  v.seed = seed;
  v.max_train_points = max_train_points;
  return make_ivf_flat_index(c, v);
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
           py::arg("distance_kernel") = "tiled", py::arg("topk") = "auto")
      .def_property_readonly("dimension", &Index::dimension)
      .def_property_readonly("metric", [](const Index& i) { return std::string(metric_name(i.metric())); })
      .def_property_readonly("device", [](const Index& i) { return i.device().to_string(); })
      .def_property_readonly("ntotal", &Index::size)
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
            if (ids.ndim() != 1) throw InvalidArgument("ids must be a 1-D array");
            const IdView iv{ids.data(), static_cast<std::size_t>(ids.shape(0))};
            py::gil_scoped_release nogil;
            self.add_with_ids(v, iv);
          },
          py::arg("vectors"), py::arg("ids"))
      .def(
          "search",
          [](const Index& self, const FloatArray& queries, std::int64_t k, bool collect_timings,
             std::int64_t nprobe) {
            const MatrixView q = as_matrix(queries, "queries");
            SearchParams p;
            p.k = k;
            p.collect_timings = collect_timings;
            p.nprobe = nprobe;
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
            const std::size_t nq = r.num_queries, kk = r.k;
            return py::make_tuple(to_numpy(std::move(r.scores), nq, kk), to_numpy(std::move(r.ids), nq, kk),
                                  timings);
          },
          py::arg("queries"), py::arg("k"), py::arg("collect_timings") = false, py::arg("nprobe") = 0)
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
           py::arg("max_workspace_bytes") = std::size_t{512} << 20)
      .def(
          "train",
          [](IvfIndex& self, const FloatArray& vectors) {
            const MatrixView v = as_matrix(vectors, "vectors");
            py::gil_scoped_release nogil;
            self.train(v);
          },
          py::arg("vectors"))
      .def_property_readonly("is_trained", &IvfIndex::is_trained)
      .def_property_readonly("nlist", [](const IvfIndex& i) { return i.ivf_config().nlist; })
      .def_property(
          "nprobe", [](const IvfIndex& i) { return i.ivf_config().nprobe; }, &IvfIndex::set_nprobe)
      .def("list_sizes", &IvfIndex::list_sizes)
      .def("centroids", [](const IvfIndex& i) {
        return to_numpy(i.centroids(), i.is_trained() ? i.ivf_config().nlist : 0, i.dimension());
      });
}
