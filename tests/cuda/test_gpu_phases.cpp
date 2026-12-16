// SPDX-License-Identifier: MIT
//
// GPU checks for Phases 1-8 features against the CPU references:
//   filters/deletes (flat, IVF-Flat, IVF-PQ, streaming), adaptive probing,
//   FP16 IVF storage, IVF-PQ recall, streaming == resident (RAM and file
//   tiers), replication, persistence onto the GPU, bandwidth probe, GEMM
//   scoring and in-scan IVF selection (Phase 11).
// Skipped (exit 77) without a GPU.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "test_framework.hpp"
#include "test_util_ext.hpp"
#include "warpindex/streaming_index.hpp"

using namespace warpindex;

namespace {
void require_gpu() {
  if (cuda_device_count() == 0) WI_SKIP(cuda_unavailable_reason());
}
IndexConfig cfg(std::size_t d, Metric m, Device dev) {
  IndexConfig c;
  c.dimension = d;
  c.metric = m;
  c.device = dev;
  return c;
}
double tol(Metric m, std::size_t d) {
  const double u = std::ldexp(1.0, -24);
  const double s = m == Metric::kL2 ? 4.0 * d : (m == Metric::kInnerProduct ? double(d) : 2.0);
  return 2.0 * (d + 2) * u * s + 1e-6;
}
// GPU result vs CPU oracle: scores within tolerance, IDs equal except near-ties.
void expect_close(const SearchResult& gpu, const SearchResult& cpu, Metric m, std::size_t d,
                  const char* what) {
  WI_CHECK_EQ(gpu.ids.size(), cpu.ids.size());
  std::size_t same = 0;
  for (std::size_t i = 0; i < cpu.ids.size(); ++i) {
    if (cpu.ids[i] == kInvalidId || gpu.ids[i] == kInvalidId) {
      if (cpu.ids[i] != gpu.ids[i]) WI_FAIL(what << ": padding differs at slot " << i);
      ++same;
      continue;
    }
    if (std::fabs(double(gpu.scores[i]) - cpu.scores[i]) > tol(m, d)) {
      WI_FAIL(what << ": slot " << i << " gpu " << gpu.scores[i] << " cpu " << cpu.scores[i]);
    }
    same += gpu.ids[i] == cpu.ids[i];
  }
  WI_CHECK(same * 100 >= cpu.ids.size() * 99);
}
// GEMM scores are rounded differently from the CPU's sequential sum: compare
// with a relative tolerance and require that most IDs agree.
void expect_close_rel(const SearchResult& gpu, const SearchResult& cpu, double rel, double min_same,
                      const char* what) {
  WI_CHECK_EQ(gpu.ids.size(), cpu.ids.size());
  std::size_t same = 0, real = 0;
  for (std::size_t i = 0; i < cpu.ids.size(); ++i) {
    if (cpu.ids[i] == kInvalidId || gpu.ids[i] == kInvalidId) {
      if (cpu.ids[i] != gpu.ids[i]) WI_FAIL(what << ": padding differs at slot " << i);
      continue;
    }
    ++real;
    const double c = cpu.scores[i], g = gpu.scores[i];
    if (std::fabs(g - c) > rel * std::max(1.0, std::fabs(c))) {
      WI_FAIL(what << ": slot " << i << " gpu " << g << " cpu " << c);
    }
    same += gpu.ids[i] == cpu.ids[i];
  }
  WI_CHECK(real == 0 || double(same) >= min_same * double(real));
}
struct Data {
  std::size_t n = 20000, d = 48;
  std::vector<float> x = wi::random_matrix(20000, 48, 11), q = wi::random_matrix(17, 48, 12);
  std::vector<idx_t> ids;
  std::vector<std::int32_t> labels;
  Data() {
    for (std::size_t i = 0; i < n; ++i) {
      ids.push_back(static_cast<idx_t>(7 * i + 3));
      labels.push_back(static_cast<std::int32_t>(i % 5));
    }
  }
  void fill(Index& ix) const {
    ix.add_with_ids(wi::view(x, d), IdView{ids.data(), n});
    ix.set_labels(IdView{ids.data(), n}, labels.data());
    std::vector<idx_t> del(ids.begin() + 1000, ids.begin() + 1500);
    ix.remove_ids(IdView{del.data(), del.size()});
  }
};
}  // namespace

WI_TEST(gpu_flat_filters_and_deletes) {
  require_gpu();
  Data D;
  for (Metric m : {Metric::kL2, Metric::kInnerProduct, Metric::kCosine}) {
    auto cpu = make_flat_index(cfg(D.d, m, Device::cpu()));
    D.fill(*cpu);
    for (const char* topk : {"auto", "sort"}) {
      IndexConfig c = cfg(D.d, m, Device::cuda(0));
      c.topk_algorithm = parse_topk_algorithm(topk);
      auto gpu = make_flat_index(c);
      D.fill(*gpu);
      WI_CHECK_EQ(gpu->size(), cpu->size());
      for (std::uint64_t mask : {kAllLabels, std::uint64_t{0b10}, std::uint64_t{0b10101}}) {
        for (std::int64_t k : {1, 10, 100}) {
          expect_close(gpu->search(wi::view(D.q, D.d), wi::sp(k, 0, mask)),
                       cpu->search(wi::view(D.q, D.d), wi::sp(k, 0, mask)), m, D.d, "flat filter");
        }
      }
    }
  }
}

WI_TEST(gpu_ivf_filters_adaptive_fp16) {
  require_gpu();
  Data D;
  for (Metric m : {Metric::kL2, Metric::kCosine}) {
    IvfConfig v;
    v.nlist = 40;
    v.nprobe = 40;
    v.kmeans_iters = 5;
    auto gpu = make_ivf_flat_index(cfg(D.d, m, Device::cuda(0)), v);
    gpu->train(wi::view(D.x, D.d));
    D.fill(*gpu);
    auto exact = make_flat_index(cfg(D.d, m, Device::cpu()));
    D.fill(*exact);
    // Full probe + filter == exact filtered search.
    expect_close(gpu->search(wi::view(D.q, D.d), wi::sp(20, 40, 0b110)),
                 exact->search(wi::view(D.q, D.d), wi::sp(20, 0, 0b110)), m, D.d, "ivf filter");
    // Adaptive with a huge ratio == fixed nprobe; small ratio probes fewer lists.
    SearchParams a = wi::sp(10, 8);
    a.adaptive_ratio = 1e9;
    const auto fixed = gpu->search(wi::view(D.q, D.d), wi::sp(10, 8));
    const auto big = gpu->search(wi::view(D.q, D.d), a);
    WI_CHECK(fixed.ids == big.ids);
    a.adaptive_ratio = 0.01;
    const double r_small = wi::recall(gpu->search(wi::view(D.q, D.d), a), fixed);
    WI_CHECK(r_small > 0.0);
    // FP16 storage: recall vs FP32 IVF at the same nprobe.
    IvfConfig h = v;
    h.fp16_storage = true;
    auto g16 = make_ivf_flat_index(cfg(D.d, m, Device::cuda(0)), h);
    g16->set_centroids(gpu->centroids());
    g16->add_with_ids(wi::view(D.x, D.d), IdView{D.ids.data(), D.n});
    auto f32 = make_ivf_flat_index(cfg(D.d, m, Device::cuda(0)), v);
    f32->set_centroids(gpu->centroids());
    f32->add_with_ids(wi::view(D.x, D.d), IdView{D.ids.data(), D.n});
    const double r16 = wi::recall(g16->search(wi::view(D.q, D.d), wi::sp(10, 40)),
                                  f32->search(wi::view(D.q, D.d), wi::sp(10, 40)));
    std::printf("fp16 recall vs fp32 (metric %d): %.4f\n", static_cast<int>(m), r16);
    WI_CHECK(r16 >= 0.95);
    WI_CHECK(g16->stats().device_bytes < f32->stats().device_bytes);
  }
}

WI_TEST(gpu_ivf_pq_matches_cpu_quality) {
  require_gpu();
  const std::size_t n = 30000, d = 64, nq = 64;
  const auto x = wi::clustered(n, d, 100, 21);
  const auto q = wi::clustered(nq, d, 100, 22);
  for (Metric m : {Metric::kL2, Metric::kCosine, Metric::kInnerProduct}) {
    auto exact = make_flat_index(cfg(d, m, Device::cpu()));
    exact->add(wi::view(x, d));
    const auto truth = exact->search(wi::view(q, d), wi::sp(10));
    IvfPqConfig p;
    p.ivf.nlist = 128;
    p.ivf.kmeans_iters = 8;
    p.m = 16;
    p.pq_iters = 8;
    p.keep_raw = true;
    auto gpu = make_ivf_pq_index(cfg(d, m, Device::cuda(0)), p);
    gpu->train(wi::view(x, d));
    gpu->add(wi::view(x, d));
    SearchParams rr = wi::sp(10, 16);
    rr.rerank = 10;
    const double r_pq = wi::recall(gpu->search(wi::view(q, d), wi::sp(10, 16)), truth);
    const double r_rr = wi::recall(gpu->search(wi::view(q, d), rr), truth);
    std::printf("gpu ivf-pq metric %d: recall %.3f, reranked %.3f\n", static_cast<int>(m), r_pq, r_rr);
    if (m != Metric::kInnerProduct) WI_CHECK(r_pq >= 0.5);
    WI_CHECK(r_rr >= 0.85);
    // GPU ADC == CPU ADC given the same codebooks/codes (restore into a CPU index).
    const std::string path = wi::temp_path("gpu_pq.widx");
    save_index(*gpu, path);
    auto cpu = load_index(path, "cpu");
    const auto a = gpu->search(wi::view(q, d), wi::sp(10, 16));
    const auto b = cpu->search(wi::view(q, d), wi::sp(10, 16));
    std::size_t same = 0;
    for (std::size_t i = 0; i < a.ids.size(); ++i) {
      same += a.ids[i] == b.ids[i];
      WI_CHECK_NEAR(a.scores[i], b.scores[i], 1e-3, 1e-4);
    }
    WI_CHECK(same * 100 >= a.ids.size() * 97);
    std::remove(path.c_str());
  }
}

WI_TEST(streaming_equals_resident) {
  require_gpu();
  Data D;
  for (Metric m : {Metric::kL2, Metric::kCosine}) {
    auto resident = make_flat_index(cfg(D.d, m, Device::cuda(0)));
    D.fill(*resident);
    for (int tier = 0; tier < 2; ++tier) {
      StreamingConfig sc;
      sc.chunk_rows = 3001;  // uneven chunks
      if (tier == 1) sc.storage_path = wi::temp_path("stream.bin");
      auto s = make_streaming_flat_index(cfg(D.d, m, Device::cuda(0)), sc);
      D.fill(*s);
      WI_CHECK_EQ(s->size(), resident->size());
      for (std::uint64_t mask : {kAllLabels, std::uint64_t{0b11}}) {
        for (std::int64_t k : {1, 10, 64, 200}) {
          const auto a = s->search(wi::view(D.q, D.d), wi::sp(k, 0, mask));
          const auto b = resident->search(wi::view(D.q, D.d), wi::sp(k, 0, mask));
          WI_CHECK(a.ids == b.ids);
          WI_CHECK(a.scores == b.scores);
        }
      }
      const auto st = s->last_stats();
      WI_CHECK(st.chunks == 7);
      WI_CHECK(st.bytes_h2d > D.n * D.d * 4);
      if (tier == 1) std::remove(sc.storage_path.c_str());
    }
  }
}

WI_TEST(replication_and_persistence_on_gpu) {
  require_gpu();
  Data D;
  const int ng = cuda_device_count();
  std::string devs = "cuda:0,cuda:0";
  if (ng >= 2) devs = "cuda:0,cuda:1";
  auto rep = make_replicated_flat_index(cfg(D.d, Metric::kL2, Device::cuda(0)), devs);
  auto single = make_flat_index(cfg(D.d, Metric::kL2, Device::cuda(0)));
  D.fill(*rep);
  D.fill(*single);
  const auto q = wi::random_matrix(301, D.d, 30);
  const auto a = rep->search(wi::view(q, D.d), wi::sp(10));
  const auto b = single->search(wi::view(q, D.d), wi::sp(10));
  WI_CHECK(a.ids == b.ids);
  const std::string path = wi::temp_path("gpu_flat.widx");
  save_index(*single, path);
  auto loaded = load_index(path, "cuda:0");
  const auto c = loaded->search(wi::view(q, D.d), wi::sp(10, 0, 0b1));
  const auto e = single->search(wi::view(q, D.d), wi::sp(10, 0, 0b1));
  WI_CHECK(c.ids == e.ids);
  std::remove(path.c_str());
  const double bw = measure_h2d_bandwidth_gbps(std::size_t{256} << 20, 0, true, 3);
  std::printf("pinned H2D bandwidth: %.2f GB/s\n", bw);
  WI_CHECK(bw > 1.0);
}

WI_TEST(gpu_list_cache_equals_resident) {
  require_gpu();
  const std::size_t n = 30000, d = 32;
  const auto x = wi::clustered(n, d, 60, 41);
  const auto q = wi::clustered(300, d, 60, 42);
  for (Metric m : {Metric::kL2, Metric::kCosine}) {
    IvfConfig v;
    v.nlist = 64;
    v.kmeans_iters = 5;
    auto resident = make_ivf_flat_index(cfg(d, m, Device::cuda(0)), v);
    resident->train(wi::view(x, d));
    resident->add(wi::view(x, d));
    const auto want = resident->search(wi::view(q, d), wi::sp(10, 8));
    const std::size_t total = n * d * 4;
    for (const char* policy : {"lru", "gdsf", "static"}) {
      for (double frac : {0.4, 0.7}) {
        IvfConfig c = v;
        c.gpu_cache_bytes = static_cast<std::size_t>(frac * static_cast<double>(total));
        c.cache_policy = policy;
        auto cached = make_ivf_flat_index(cfg(d, m, Device::cuda(0)), c);
        cached->set_centroids(resident->centroids());
        cached->add(wi::view(x, d));
        cached->warm_cache(MatrixView{q.data(), 50, d}, 8);
        cached->reset_cache_stats();
        const auto got = cached->search(wi::view(q, d), wi::sp(10, 8));
        WI_CHECK(got.ids == want.ids);
        WI_CHECK(got.scores == want.scores);
        const auto st = cached->cache_stats();
        std::printf("cache %s frac %.1f: slots %zu hits %zu misses %zu chunks %zu bytes %zu\n", policy, frac,
                    st.slots, st.hits, st.misses, st.chunks, st.bytes_h2d);
        WI_CHECK(st.slots > 0);
        WI_CHECK(st.resident > 0 && st.resident < 64);
        WI_CHECK(st.hits + st.misses > 0);
        WI_CHECK(st.chunks >= 1);
      }
    }
    // A cache smaller than one query's probes is reported, not silently wrong.
    IvfConfig tiny = v;
    tiny.gpu_cache_bytes = total / 64;
    auto t = make_ivf_flat_index(cfg(d, m, Device::cuda(0)), tiny);
    t->set_centroids(resident->centroids());
    t->add(wi::view(x, d));
    WI_CHECK_THROWS_AS(t->search(wi::view(q, d), wi::sp(10, 32)), ResourceLimitExceeded);
  }
}

WI_TEST(gpu_filter_aware_ivf_matches_cpu) {
  require_gpu();
  Data D;
  IvfConfig v;
  v.nlist = 40;
  v.kmeans_iters = 4;
  auto gpu = make_ivf_flat_index(cfg(D.d, Metric::kL2, Device::cuda(0)), v);
  gpu->train(wi::view(D.x, D.d));
  D.fill(*gpu);
  auto cpu = make_ivf_flat_index(cfg(D.d, Metric::kL2, Device::cpu()), v);
  cpu->set_centroids(gpu->centroids());
  D.fill(*cpu);
  for (std::uint64_t mask : {std::uint64_t{0b1}, std::uint64_t{0b10010}}) {
    const auto a = gpu->search(wi::view(D.q, D.d), wi::sp(10, 4, mask));
    const auto b = cpu->search(wi::view(D.q, D.d), wi::sp(10, 4, mask));
    // Same probing rule; FP32 (GPU) vs FP64 (CPU) can flip near-tied lists.
    const double overlap = wi::recall(a, b);
    std::printf("filter-aware overlap (mask %llu): %.4f\n", static_cast<unsigned long long>(mask), overlap);
    WI_CHECK(overlap >= 0.97);
    for (idx_t id : a.ids) WI_CHECK(id == kInvalidId || ((mask >> ((id - 3) / 7 % 5)) & 1u));
  }
}

WI_TEST(gpu_rerank_matches_host_rerank) {
  require_gpu();
  const std::size_t n = 20000, d = 64;
  const auto x = wi::clustered(n, d, 80, 51);
  const auto q = wi::clustered(40, d, 80, 52);
  for (Metric m : {Metric::kL2, Metric::kCosine, Metric::kInnerProduct}) {
    IvfPqConfig p;
    p.ivf.nlist = 64;
    p.ivf.kmeans_iters = 5;
    p.m = 16;
    p.pq_iters = 5;
    p.keep_raw = true;
    auto g = make_ivf_pq_index(cfg(d, m, Device::cuda(0)), p);
    g->train(wi::view(x, d));
    g->add(wi::view(x, d));
    const std::string path = wi::temp_path("rr.widx");
    save_index(*g, path);
    auto host = load_index(path, "cpu");  // same codebooks/codes; reranks on the host
    std::remove(path.c_str());
    SearchParams sp = wi::sp(10, 16);
    sp.rerank = 8;
    const auto a = g->search(wi::view(q, d), sp);
    const auto b = host->search(wi::view(q, d), sp);
    const double overlap = wi::recall(a, b);
    std::printf("gpu vs host rerank overlap (metric %d): %.4f\n", static_cast<int>(m), overlap);
    WI_CHECK(overlap >= 0.97);
    WI_CHECK_EQ(a.k, std::size_t{10});
    WI_CHECK(g->stats().device_bytes >= n * d * 4);  // raw vectors on the GPU
  }
}

WI_TEST(gpu_gemm_flat_matches_cpu) {
  require_gpu();
  Data D;
  // Descending IDs make rank order differ from insertion order (permuted epilogue).
  std::vector<idx_t> rev(D.n);
  for (std::size_t i = 0; i < D.n; ++i) rev[i] = static_cast<idx_t>(D.n - i);
  for (Metric m : {Metric::kL2, Metric::kInnerProduct, Metric::kCosine}) {
    for (const char* kern : {"gemm", "gemm_tf32"}) {
      const bool tf32 = std::string(kern) == "gemm_tf32";
      const double rel = tf32 ? 2e-2 : 1e-4, min_same = tf32 ? 0.85 : 0.98;
      for (int permuted = 0; permuted < 2; ++permuted) {
        auto cpu = make_flat_index(cfg(D.d, m, Device::cpu()));
        IndexConfig c = cfg(D.d, m, Device::cuda(0));
        c.distance_kernel = parse_distance_kernel(kern);
        auto gpu = make_flat_index(c);
        if (permuted) {
          cpu->add_with_ids(wi::view(D.x, D.d), IdView{rev.data(), D.n});
          gpu->add_with_ids(wi::view(D.x, D.d), IdView{rev.data(), D.n});
        } else {
          D.fill(*cpu);
          D.fill(*gpu);
        }
        for (std::uint64_t mask : {kAllLabels, std::uint64_t{0b10101}}) {
          for (std::int64_t k : {1, 10, 100}) {
            expect_close_rel(gpu->search(wi::view(D.q, D.d), wi::sp(k, 0, mask)),
                             cpu->search(wi::view(D.q, D.d), wi::sp(k, 0, mask)), rel, min_same, kern);
          }
        }
        // Adding more rows after a search must refresh the cached norms.
        const std::size_t nq = D.q.size() / D.d;
        std::vector<idx_t> more(nq);
        for (std::size_t i = 0; i < nq; ++i) more[i] = static_cast<idx_t>(10'000'000 + i);
        cpu->add_with_ids(wi::view(D.q, D.d), IdView{more.data(), nq});
        gpu->add_with_ids(wi::view(D.q, D.d), IdView{more.data(), nq});
        expect_close_rel(gpu->search(wi::view(D.q, D.d), wi::sp(10, 0)),
                         cpu->search(wi::view(D.q, D.d), wi::sp(10, 0)), rel, min_same, "gemm after add");
      }
    }
  }
}

WI_TEST(gpu_ivf_inscan_select_equals_two_pass) {
  require_gpu();
  Data D;
  for (Metric m : {Metric::kL2, Metric::kInnerProduct, Metric::kCosine}) {
    for (int fp16 = 0; fp16 < 2; ++fp16) {
      IvfConfig v;
      v.nlist = 32;
      v.nprobe = 8;
      v.kmeans_iters = 5;
      v.fp16_storage = fp16 != 0;
      IndexConfig cf = cfg(D.d, m, Device::cuda(0)), cb = cf;
      cf.topk_algorithm = TopKAlgorithm::kFused;    // in-scan selection
      cb.topk_algorithm = TopKAlgorithm::kBitonic;  // write every candidate, select after
      auto a = make_ivf_flat_index(cf, v), b = make_ivf_flat_index(cb, v);
      a->train(wi::view(D.x, D.d));
      b->set_centroids(a->centroids());
      D.fill(*a);
      D.fill(*b);
      for (std::uint64_t mask : {kAllLabels, std::uint64_t{0b10}}) {
        for (std::int64_t k : {1, 10, 33, 64}) {
          for (std::int64_t np : {1, 8, 32}) {
            const auto ra = a->search(wi::view(D.q, D.d), wi::sp(k, np, mask));
            const auto rb = b->search(wi::view(D.q, D.d), wi::sp(k, np, mask));
            WI_CHECK(ra.ids == rb.ids);
            WI_CHECK(ra.scores == rb.scores);
          }
        }
      }
      bool threw = false;
      try {
        a->search(wi::view(D.q, D.d), wi::sp(100, 8));
      } catch (const NotSupported&) {
        threw = true;
      }
      WI_CHECK(threw);  // in-scan selection is limited to k <= 64
    }
  }
  // GPU list cache + in-scan selection (auto) == resident index.
  IvfConfig v;
  v.nlist = 32;
  v.nprobe = 8;
  v.kmeans_iters = 5;
  auto res = make_ivf_flat_index(cfg(D.d, Metric::kL2, Device::cuda(0)), v);
  res->train(wi::view(D.x, D.d));
  res->add_with_ids(wi::view(D.x, D.d), IdView{D.ids.data(), D.n});
  IvfConfig cv = v;
  cv.gpu_cache_bytes = D.n * D.d * sizeof(float) / 2;
  auto cached = make_ivf_flat_index(cfg(D.d, Metric::kL2, Device::cuda(0)), cv);
  cached->set_centroids(res->centroids());
  cached->add_with_ids(wi::view(D.x, D.d), IdView{D.ids.data(), D.n});
  const auto r1 = res->search(wi::view(D.q, D.d), wi::sp(10, 8));
  const auto r2 = cached->search(wi::view(D.q, D.d), wi::sp(10, 8));
  WI_CHECK(r1.ids == r2.ids);
}

WI_TEST(gpu_pruned_select_equals_unpruned) {
  require_gpu();
  Data D;  // 20000 rows = 10 chunks of 2048
  // Many exact ties: rows repeat every 97, so equal scores cross chunk borders.
  std::vector<float> xt(D.x.size());
  for (std::size_t i = 0; i < D.n; ++i) {
    for (std::size_t j = 0; j < D.d; ++j) xt[i * D.d + j] = D.x[(i % 97) * D.d + j];
  }
  // 300 queries so the tile has many rows (pruning interleaves chunks across them).
  const std::vector<float> qs = wi::random_matrix(300, D.d, 13);
  for (Metric m : {Metric::kL2, Metric::kInnerProduct, Metric::kCosine}) {
    for (const std::vector<float>* xs : {&D.x, &xt}) {
      IndexConfig ca = cfg(D.d, m, Device::cuda(0)), cb = ca;
      ca.topk_algorithm = TopKAlgorithm::kAuto;     // pruned bitonic
      cb.topk_algorithm = TopKAlgorithm::kBitonic;  // unpruned
      auto a = make_flat_index(ca), b = make_flat_index(cb);
      a->add_with_ids(wi::view(*xs, D.d), IdView{D.ids.data(), D.n});
      b->add_with_ids(wi::view(*xs, D.d), IdView{D.ids.data(), D.n});
      a->set_labels(IdView{D.ids.data(), D.n}, D.labels.data());
      b->set_labels(IdView{D.ids.data(), D.n}, D.labels.data());
      for (std::uint64_t mask : {kAllLabels, std::uint64_t{0b100}}) {
        for (std::int64_t k : {1, 10, 65, 100, 512}) {
          for (std::size_t nq : {std::size_t{1}, std::size_t{17}, std::size_t{300}}) {
            const MatrixView qv{qs.data(), nq, D.d};
            const auto ra = a->search(qv, wi::sp(k, 0, mask));
            const auto rb = b->search(qv, wi::sp(k, 0, mask));
            WI_CHECK(ra.ids == rb.ids);
            WI_CHECK(ra.scores == rb.scores);
          }
        }
      }
    }
  }
}

// Phase 12: tag predicates (AND of 1-2 tags) on GPU IVF-Flat.
WI_TEST(gpu_ivf_tag_filters) {
  require_gpu();
  Data D;
  const std::size_t n = D.n, d = D.d;
  // Tags: 0-4 per vector, skewed (tag t has probability ~ 1 / (t + 2)), plus a
  // cluster-correlated tag 39 on rows whose first coordinate is small.
  std::vector<std::int64_t> indptr{0};
  std::vector<std::int32_t> tags;
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  std::vector<std::vector<std::int32_t>> row_tags(n);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::int32_t tg = 0; tg < 38; ++tg) {
      if (u(rng) < 0.6 / (tg + 2)) row_tags[i].push_back(tg);
    }
    if (D.x[i * d] < 0.05f) row_tags[i].push_back(39);
    for (std::int32_t tg : row_tags[i]) tags.push_back(tg);
    indptr.push_back(static_cast<std::int64_t>(tags.size()));
  }
  // Queries: 1 or 2 tags, from common to rare (and one unknown tag).
  const std::size_t nq = 40;
  const std::vector<float> qs = wi::random_matrix(nq, d, 21);
  std::vector<std::int32_t> qt(nq * 2, -1);
  for (std::size_t q = 0; q < nq; ++q) {
    qt[q * 2] = static_cast<std::int32_t>(q % 39 == 38 ? 39 : q % 30);
    if (q % 3 == 0) qt[q * 2 + 1] = static_cast<std::int32_t>((q * 7) % 12);
  }
  qt[(nq - 1) * 2] = 77;  // unknown tag: no results
  auto has_all = [&](std::size_t row, std::size_t q) {
    for (int j = 0; j < 2; ++j) {
      const std::int32_t want = qt[q * 2 + j];
      if (want < 0) continue;
      if (std::find(row_tags[row].begin(), row_tags[row].end(), want) == row_tags[row].end()) return false;
    }
    return true;
  };
  std::map<idx_t, std::size_t> row_of_id;
  for (std::size_t i = 0; i < n; ++i) row_of_id[D.ids[i]] = i;
  for (Metric m : {Metric::kL2, Metric::kInnerProduct, Metric::kCosine}) {
    IvfConfig v;
    v.nlist = 32;
    v.nprobe = 4;
    v.kmeans_iters = 5;
    auto ix = make_ivf_flat_index(cfg(d, m, Device::cuda(0)), v);
    ix->train(wi::view(D.x, d));
    ix->add_with_ids(wi::view(D.x, d), IdView{D.ids.data(), n});
    ix->set_tags(IdView{D.ids.data(), n}, indptr.data(), tags.data());
    const MatrixView qv{qs.data(), nq, d};
    auto run = [&](std::int64_t k, std::int64_t nprobe, double frac, bool aware) {
      SearchParams p = wi::sp(k, nprobe);
      p.query_tags = qt.data();
      p.query_tag_stride = 2;
      p.tag_exact_fraction = frac;
      p.tag_aware_probing = aware;
      return ix->search(qv, p);
    };
    for (std::int64_t k : {1, 10, 64}) {
      const auto ex = run(k, 4, 1.0, true);           // every query exact
      const auto full = run(k, 32, 0.0, false);       // IVF over all lists
      const auto full_aware = run(k, 32, 0.0, true);  // all lists that hold matches
      WI_CHECK(ex.ids == full.ids);                   // same scoring code -> identical
      WI_CHECK(ex.scores == full.scores);
      WI_CHECK(ex.ids == full_aware.ids);
      const auto a4 = run(k, 4, 0.0, true), u4 = run(k, 4, 0.0, false), p4 = run(k, 4, 1e-2, true);
      const auto c4 = run(k, 4, -1.0, true), c1 = run(k, 1, -1.0, true);  // cost-based planner
      // The exact path splits long posting lists over up to nprobe blocks; the
      // split must not change the result.
      const auto ex1 = run(k, 1, 1.0, true);
      WI_CHECK(ex1.ids == ex.ids);
      WI_CHECK(ex1.scores == ex.scores);
      for (const SearchResult* r : {&ex, &full, &full_aware, &a4, &u4, &p4, &c4, &c1}) {
        for (std::size_t q = 0; q < nq; ++q) {
          std::set<idx_t> seen;
          for (std::int64_t j = 0; j < k; ++j) {
            const idx_t id = r->ids[q * static_cast<std::size_t>(k) + static_cast<std::size_t>(j)];
            if (id == kInvalidId) continue;
            WI_CHECK(seen.insert(id).second);
            WI_CHECK(has_all(row_of_id.at(id), q));  // predicate holds for every result
          }
        }
      }
      // The exact path returns min(k, matches) results per query.
      for (std::size_t q = 0; q < nq; ++q) {
        std::size_t matches = 0;
        for (std::size_t i = 0; i < n; ++i) matches += has_all(i, q);
        std::size_t got = 0;
        for (std::int64_t j = 0; j < k; ++j) got += ex.ids[q * static_cast<std::size_t>(k) + j] != kInvalidId;
        WI_CHECK_EQ(got, std::min<std::size_t>(matches, static_cast<std::size_t>(k)));
      }
    }
    // Brute-force reference (double) agrees with the exact path within rounding.
    {
      const std::int64_t k = 10;
      const auto ex = run(k, 4, 1.0, true);
      std::size_t same = 0, total = 0;
      for (std::size_t q = 0; q < nq; ++q) {
        std::vector<std::pair<double, idx_t>> c;
        for (std::size_t i = 0; i < n; ++i) {
          if (!has_all(i, q)) continue;
          double dot = 0, dd = 0, qn = 0, xn = 0;
          for (std::size_t j = 0; j < d; ++j) {
            const double a = qs[q * d + j], b = D.x[i * d + j];
            dot += a * b;
            dd += (a - b) * (a - b);
            qn += a * a;
            xn += b * b;
          }
          const double sc =
              m == Metric::kL2 ? dd : (m == Metric::kInnerProduct ? -dot : -dot / std::sqrt(qn * xn));
          c.push_back({sc, D.ids[i]});
        }
        std::sort(c.begin(), c.end());
        std::set<idx_t> truth;
        for (std::size_t j = 0; j < std::min<std::size_t>(c.size(), k); ++j) truth.insert(c[j].second);
        for (std::int64_t j = 0; j < k; ++j) {
          const idx_t id = ex.ids[q * k + j];
          if (id == kInvalidId) continue;
          ++total;
          same += truth.count(id);
        }
      }
      WI_CHECK(total == 0 || double(same) >= 0.99 * double(total));
    }
    // Deleted rows never appear; set_tags rejects unknown ids.
    std::vector<idx_t> del(D.ids.begin(), D.ids.begin() + 2000);
    ix->remove_ids(IdView{del.data(), del.size()});
    const auto after = run(10, 8, 1e-2, true);
    const std::set<idx_t> dels(del.begin(), del.end());
    for (idx_t id : after.ids) WI_CHECK(dels.count(id) == 0);
    const idx_t bad = 999999999;
    const std::int64_t bp[2] = {0, 1};
    const std::int32_t bt = 1;
    WI_CHECK_THROWS_AS(ix->set_tags(IdView{&bad, 1}, bp, &bt), InvalidArgument);
  }
}

int main(int argc, char** argv) {
  return wi::run_all(argc, argv);
}
