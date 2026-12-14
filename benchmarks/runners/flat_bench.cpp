// SPDX-License-Identifier: MIT
//
// C++ benchmark driver for the flat indexes. Useful on cluster nodes where the
// Python extension is not built. Emits ONE JSON object per run on stdout with
// the timing fields of benchmarks/runners/schema.py (no recall: use the Python
// runner for recall against the float64 oracle).
//
//   warpindex_flat_bench --n 1000000 --d 128 --nq 1024 --batch 32 --k 10
//                        --metric l2 --device cuda:0 --warmup 5 --reps 5 --seed 1234
//
// Timing:
//   * latency_*: std::chrono::steady_clock around each search() call (host
//     wall-clock, end-to-end including transfers).
//   * kernel/gpu_resident/h2d/d2h: CUDA events via SearchParams::collect_timings
//     in a separate pass (CUDA devices only).
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "warpindex/warpindex.hpp"

namespace {

struct Args {
  std::size_t n = 100000, d = 128, nq = 1024, batch = 32;
  std::int64_t k = 10;
  std::string metric = "l2", device = "cpu";
  int warmup = 3, reps = 3;
  std::uint64_t seed = 1234;
  std::size_t workspace_mb = 512;
  std::string kernel = "tiled";
  std::string topk = "auto";
};

std::uint64_t splitmix(std::uint64_t& s) {
  std::uint64_t z = (s += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

std::vector<float> uniform(std::size_t count, std::uint64_t seed) {
  std::vector<float> v(count);
  for (float& x : v) x = static_cast<float>(splitmix(seed) >> 40) * (2.0f / 16777216.0f) - 1.0f;
  return v;
}

double percentile(std::vector<double> v, double p) {
  std::sort(v.begin(), v.end());
  const double pos = p / 100.0 * static_cast<double>(v.size() - 1);
  const std::size_t lo = static_cast<std::size_t>(pos);
  const std::size_t hi = std::min(lo + 1, v.size() - 1);
  return v[lo] + (v[hi] - v[lo]) * (pos - static_cast<double>(lo));
}

bool parse(int argc, char** argv, Args& a) {
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string key = argv[i];
    const char* val = argv[i + 1];
    if (key == "--n")
      a.n = std::strtoull(val, nullptr, 10);
    else if (key == "--d")
      a.d = std::strtoull(val, nullptr, 10);
    else if (key == "--nq")
      a.nq = std::strtoull(val, nullptr, 10);
    else if (key == "--batch")
      a.batch = std::strtoull(val, nullptr, 10);
    else if (key == "--k")
      a.k = std::strtoll(val, nullptr, 10);
    else if (key == "--metric")
      a.metric = val;
    else if (key == "--device")
      a.device = val;
    else if (key == "--warmup")
      a.warmup = std::atoi(val);
    else if (key == "--reps")
      a.reps = std::atoi(val);
    else if (key == "--seed")
      a.seed = std::strtoull(val, nullptr, 10);
    else if (key == "--workspace-mb")
      a.workspace_mb = std::strtoull(val, nullptr, 10);
    else if (key == "--kernel")
      a.kernel = val;
    else if (key == "--topk")
      a.topk = val;
    else
      return false;
  }
  return (argc % 2) == 1 && a.batch > 0 && a.nq > 0 && a.d > 0;
}

}  // namespace

int main(int argc, char** argv) {
  Args a;
  if (!parse(argc, argv, a)) {
    std::fprintf(
        stderr,
        "usage: %s [--n N] [--d D] [--nq NQ] [--batch B] [--k K] [--metric l2|inner_product|cosine]\n"
        "          [--device cpu|cuda:N|cuda:0,cuda:1,...] [--warmup W] [--reps R] [--seed S] "
        "[--workspace-mb MB]\n"
        "          [--kernel tiled|naive|gemm|gemm_tf32] [--topk auto|sort|bitonic|fused]\n",
        argv[0]);
    return 2;
  }
  try {
    using clock = std::chrono::steady_clock;
    warpindex::IndexConfig cfg;
    cfg.dimension = a.d;
    cfg.metric = warpindex::parse_metric(a.metric);
    cfg.device = warpindex::parse_device_list(a.device).front();
    cfg.max_workspace_bytes = a.workspace_mb << 20;
    cfg.distance_kernel = warpindex::parse_distance_kernel(a.kernel);
    cfg.topk_algorithm = warpindex::parse_topk_algorithm(a.topk);
    auto index = warpindex::make_flat_index_for_devices(cfg, a.device);  // "cuda:0,cuda:1" shards

    const auto base = uniform(a.n * a.d, a.seed);
    const auto queries = uniform(a.nq * a.d, a.seed + 7919);
    const auto b0 = clock::now();
    index->add(warpindex::MatrixView{base.data(), a.n, a.d});
    const double build_s = std::chrono::duration<double>(clock::now() - b0).count();

    warpindex::SearchParams p;
    p.k = a.k;
    auto batch_view = [&](std::size_t lo) {
      const std::size_t rows = std::min(a.batch, a.nq - lo);
      return warpindex::MatrixView{queries.data() + lo * a.d, rows, a.d};
    };
    for (int w = 0; w < a.warmup; ++w) (void)index->search(batch_view((w * a.batch) % a.nq), p);

    std::vector<double> lat_ms;
    std::size_t total = 0;
    const auto t0 = clock::now();
    for (int r = 0; r < a.reps; ++r) {
      for (std::size_t lo = 0; lo < a.nq; lo += a.batch) {
        const auto s = clock::now();
        const auto res = index->search(batch_view(lo), p);
        lat_ms.push_back(std::chrono::duration<double, std::milli>(clock::now() - s).count());
        total += res.num_queries;
      }
    }
    const double wall = std::chrono::duration<double>(clock::now() - t0).count();

    double kern = -1, resident = -1, h2d = -1, d2h = -1;
    if (cfg.device.type == warpindex::DeviceType::kCuda) {
      warpindex::SearchParams tp = p;
      tp.collect_timings = true;
      double sk = 0, sr = 0, sh = 0, sd = 0;
      std::size_t nb = 0;
      for (std::size_t lo = 0; lo < a.nq; lo += a.batch, ++nb) {
        const auto t = index->search(batch_view(lo), tp).timings;
        sk += t.distance_ms;
        sr += t.distance_ms + t.topk_ms;
        sh += t.h2d_ms;
        sd += t.d2h_ms;
      }
      kern = sk / nb, resident = sr / nb, h2d = sh / nb, d2h = sd / nb;
    }
    const auto st = index->stats();
    auto num = [](double v) { return v < 0 ? std::string("null") : std::to_string(v); };
    std::printf(
        "{\"backend\":\"warpindex-flat-%s\",\"distance_kernel\":\"%s\",\"topk\":\"%s\",\"device\":\"%s\","
        "\"metric\":\"%s\","
        "\"n\":%zu,\"d\":%zu,"
        "\"k\":%lld,\"batch_size\":%zu,\"num_queries\":%zu,\"warmup_iterations\":%d,\"repetitions\":%d,"
        "\"seed\":%llu,\"qps\":%s,\"latency_p50_ms\":%s,\"latency_p90_ms\":%s,\"latency_p95_ms\":%s,"
        "\"latency_p99_ms\":%s,\"kernel_ms\":%s,\"gpu_resident_ms\":%s,\"h2d_ms\":%s,\"d2h_ms\":%s,"
        "\"index_build_s\":%s,\"gpu_memory_bytes\":%zu,\"cpu_memory_bytes\":%zu,\"warpindex_version\":\"%s\"}"
        "\n",
        cfg.device.type == warpindex::DeviceType::kCuda ? "cuda" : "cpu",
        std::string(warpindex::distance_kernel_name(cfg.distance_kernel)).c_str(),
        std::string(warpindex::topk_algorithm_name(cfg.topk_algorithm)).c_str(), a.device.c_str(),
        std::string(warpindex::metric_name(cfg.metric)).c_str(), a.n, a.d, static_cast<long long>(a.k),
        a.batch, total, a.warmup, a.reps, static_cast<unsigned long long>(a.seed), num(total / wall).c_str(),
        num(percentile(lat_ms, 50)).c_str(), num(percentile(lat_ms, 90)).c_str(),
        num(percentile(lat_ms, 95)).c_str(), num(percentile(lat_ms, 99)).c_str(), num(kern).c_str(),
        num(resident).c_str(), num(h2d).c_str(), num(d2h).c_str(), num(build_s).c_str(), st.device_bytes,
        st.host_bytes, warpindex::version());
    return 0;
  } catch (const warpindex::Error& e) {
    std::fprintf(stderr, "warpindex error: %s\n", e.what());
    return 3;
  }
}
