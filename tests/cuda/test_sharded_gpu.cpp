// SPDX-License-Identifier: MIT
//
// Multi-GPU sharding: a ShardedFlatIndex must return exactly the single-GPU
// result. Shards on a repeated device (cuda:0, cuda:0) exercise the parallel
// search and merge on one GPU; with >= 2 visible GPUs every device is used.
// Skipped (exit 77) without a GPU.
#include <string>
#include <vector>

#include "test_framework.hpp"
#include "test_util.hpp"
#include "warpindex/warpindex.hpp"

using namespace warpindex;

namespace {
void require_gpu() {
  if (cuda_device_count() == 0) WI_SKIP(cuda_unavailable_reason());
}

void expect_identical(const SearchResult& a, const SearchResult& b, const std::string& what) {
  for (std::size_t i = 0; i < a.ids.size(); ++i) {
    if (a.ids[i] != b.ids[i] || a.scores[i] != b.scores[i]) {
      WI_FAIL(what << " slot " << i << ": " << a.scores[i] << "/" << a.ids[i] << " vs " << b.scores[i] << "/"
                   << b.ids[i]);
    }
  }
}

void check_devices(const std::string& list) {
  const std::size_t n = 30011, d = 96, nq = 37;
  const auto base = wi::random_matrix(n, d, 3);
  const auto q = wi::random_matrix(nq, d, 4);
  for (Metric m : {Metric::kL2, Metric::kInnerProduct, Metric::kCosine}) {
    IndexConfig c;
    c.dimension = d;
    c.metric = m;
    c.device = Device::cuda(0);
    auto single = make_flat_index(c);
    single->add(wi::view(base, d));
    auto sharded = make_flat_index_for_devices(c, list);
    sharded->add(wi::view(base, d));
    for (std::int64_t k : {1, 10, 64, 300}) {
      SearchParams p;
      p.k = k;
      expect_identical(single->search(wi::view(q, d), p), sharded->search(wi::view(q, d), p),
                       list + " metric " + std::string(metric_name(m)) + " k=" + std::to_string(k));
    }
  }
}
}  // namespace

WI_TEST(two_shards_on_one_gpu_equal_single_gpu) {
  require_gpu();
  check_devices("cuda:0,cuda:0");
}

WI_TEST(all_visible_gpus_equal_single_gpu) {
  require_gpu();
  const int g = cuda_device_count();
  if (g < 2) WI_SKIP("fewer than 2 GPUs visible");
  std::string list;
  for (int i = 0; i < g; ++i) list += (i ? ",cuda:" : "cuda:") + std::to_string(i);
  check_devices(list);
}

int main(int argc, char** argv) {
  return wi::run_all(argc, argv);
}
