// SPDX-License-Identifier: MIT
//
// Tiny command-line driver around the CPU reference index, used by
// tests/integration/test_cpp_numpy_crosscheck.py to cross-validate the C++
// oracle against the independent NumPy oracle without needing the Python
// extension. Raw little-endian binary I/O keeps it dependency-free.
//
// Usage:
//   warpindex_reference_cli <metric> <k> <d> <base.f32> <queries.f32> <out_prefix> [ids.i64]
// Writes <out_prefix>.scores.f32 and <out_prefix>.ids.i64 (row-major nq x k).
// Exit codes: 0 ok, 2 usage/IO error, 3 warpindex::Error.
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "warpindex/warpindex.hpp"

namespace {
template <typename T>
bool read_file(const std::string& path, std::vector<T>& out) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return false;
  const std::streamsize bytes = f.tellg();
  if (bytes % static_cast<std::streamsize>(sizeof(T)) != 0) return false;
  out.resize(static_cast<std::size_t>(bytes) / sizeof(T));
  f.seekg(0);
  return static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), bytes));
}

template <typename T>
bool write_file(const std::string& path, const std::vector<T>& v) {
  std::ofstream f(path, std::ios::binary);
  return static_cast<bool>(
      f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(T))));
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 7 && argc != 8) {
    std::fprintf(stderr, "usage: %s <metric> <k> <d> <base.f32> <queries.f32> <out_prefix> [ids.i64]\n",
                 argv[0]);
    return 2;
  }
  try {
    const warpindex::Metric metric = warpindex::parse_metric(argv[1]);
    const long long k = std::atoll(argv[2]);
    const long long d = std::atoll(argv[3]);
    if (d < 1) {
      std::fprintf(stderr, "invalid dimension\n");
      return 2;
    }
    std::vector<float> base, queries;
    if (!read_file(argv[4], base) || !read_file(argv[5], queries)) {
      std::fprintf(stderr, "failed to read inputs\n");
      return 2;
    }
    const auto dim = static_cast<std::size_t>(d);
    warpindex::CpuFlatIndex index(dim, metric);
    const warpindex::MatrixView bv{base.data(), base.size() / dim, dim};
    if (argc == 8) {
      std::vector<warpindex::idx_t> ids;
      if (!read_file(argv[7], ids)) {
        std::fprintf(stderr, "failed to read ids\n");
        return 2;
      }
      index.add_with_ids(bv, warpindex::IdView{ids.data(), ids.size()});
    } else {
      index.add(bv);
    }
    warpindex::SearchParams p;
    p.k = k;
    const auto r = index.search(warpindex::MatrixView{queries.data(), queries.size() / dim, dim}, p);
    const std::string prefix = argv[6];
    if (!write_file(prefix + ".scores.f32", r.scores) || !write_file(prefix + ".ids.i64", r.ids)) {
      std::fprintf(stderr, "failed to write outputs\n");
      return 2;
    }
    return 0;
  } catch (const warpindex::Error& e) {
    std::fprintf(stderr, "warpindex error: %s\n", e.what());
    return 3;
  }
}
