// SPDX-License-Identifier: MIT
#include "index/pq.hpp"

#include <algorithm>
#include <cmath>
#include <string>

#include "index/serialize.hpp"
#include "warpindex/error.hpp"

namespace warpindex {

void IvfPqConfig::validate(std::size_t dimension) const {
  ivf.validate();
  if (m == 0 || dimension % m != 0) {
    throw InvalidArgument("IVF-PQ: m = " + std::to_string(m) + " must divide the dimension " +
                          std::to_string(dimension));
  }
  if (pq_iters < 0) throw InvalidArgument("IVF-PQ: pq_iters must be >= 0");
}

namespace detail {

namespace {
std::vector<float> sub_matrix(MatrixView x, std::size_t j, std::size_t dsub) {
  std::vector<float> out(x.rows * dsub);
  for (std::size_t i = 0; i < x.rows; ++i) {
    std::copy(x.row(i) + j * dsub, x.row(i) + (j + 1) * dsub, out.begin() + i * dsub);
  }
  return out;
}
}  // namespace

std::vector<float> pq_train(MatrixView residuals, std::size_t m, int iters, std::uint64_t seed,
                            std::size_t max_points, const AssignFn& l2_assign) {
  const std::size_t dsub = residuals.cols / m;
  std::vector<float> cb(m * kPqKsub * dsub);
  for (std::size_t j = 0; j < m; ++j) {
    const auto sub = sub_matrix(residuals, j, dsub);
    const auto c = kmeans_train(MatrixView{sub.data(), residuals.rows, dsub}, kPqKsub, Metric::kL2, iters,
                                seed + 7919 * (j + 1), max_points, l2_assign);
    std::copy(c.begin(), c.end(), cb.begin() + j * kPqKsub * dsub);
  }
  return cb;
}

std::vector<std::uint8_t> pq_encode(MatrixView residuals, std::size_t m, const std::vector<float>& codebooks,
                                    const AssignFn& l2_assign) {
  const std::size_t dsub = residuals.cols / m;
  std::vector<std::uint8_t> codes(residuals.rows * m);
  std::vector<std::int64_t> lab;
  for (std::size_t j = 0; j < m; ++j) {
    const auto sub = sub_matrix(residuals, j, dsub);
    l2_assign(MatrixView{sub.data(), residuals.rows, dsub},
              MatrixView{codebooks.data() + j * kPqKsub * dsub, kPqKsub, dsub}, lab);
    for (std::size_t i = 0; i < residuals.rows; ++i) codes[i * m + j] = static_cast<std::uint8_t>(lab[i]);
  }
  return codes;
}

std::vector<float> residuals(MatrixView x, const std::vector<float>& centroids,
                             const std::vector<std::int64_t>& lists) {
  std::vector<float> r(x.rows * x.cols);
  for (std::size_t i = 0; i < x.rows; ++i) {
    const float* c = centroids.data() + static_cast<std::size_t>(lists[i]) * x.cols;
    for (std::size_t j = 0; j < x.cols; ++j) r[i * x.cols + j] = x.row(i)[j] - c[j];
  }
  return r;
}

void normalize_rows(std::vector<float>& x, std::size_t d) {
  for (std::size_t i = 0; i + d <= x.size(); i += d) {
    double nn = 0.0;
    for (std::size_t j = 0; j < d; ++j) nn += static_cast<double>(x[i + j]) * x[i + j];
    if (nn > 0.0) {
      const double inv = 1.0 / std::sqrt(nn);
      for (std::size_t j = 0; j < d; ++j) x[i + j] = static_cast<float>(x[i + j] * inv);
    }
  }
}

void write_ivf_pq_config(std::ostream& out, const IvfPqConfig& c) {
  Writer w(out);
  w.pod<std::uint64_t>(c.ivf.nlist);
  w.pod<std::uint64_t>(c.ivf.nprobe);
  w.pod<std::int32_t>(c.ivf.kmeans_iters);
  w.pod<std::uint64_t>(c.ivf.seed);
  w.pod<std::uint64_t>(c.ivf.max_train_points);
  w.pod<std::uint64_t>(c.m);
  w.pod<std::int32_t>(c.pq_iters);
  w.pod<std::uint8_t>(c.keep_raw ? 1 : 0);
  w.pod<std::uint8_t>(c.rerank_on_gpu ? 1 : 0);
}

IvfPqConfig read_ivf_pq_config(std::istream& in) {
  Reader r(in);
  IvfPqConfig c;
  c.ivf.nlist = r.pod<std::uint64_t>();
  c.ivf.nprobe = r.pod<std::uint64_t>();
  c.ivf.kmeans_iters = r.pod<std::int32_t>();
  c.ivf.seed = r.pod<std::uint64_t>();
  c.ivf.max_train_points = r.pod<std::uint64_t>();
  c.m = r.pod<std::uint64_t>();
  c.pq_iters = r.pod<std::int32_t>();
  c.keep_raw = r.pod<std::uint8_t>() != 0;
  c.rerank_on_gpu = r.pod<std::uint8_t>() != 0;
  return c;
}

}  // namespace detail
}  // namespace warpindex
