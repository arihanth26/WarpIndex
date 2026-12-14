// SPDX-License-Identifier: MIT
//
// Public API: metric/device parsing, configuration validation, factory dispatch.
#include <string>

#include "test_framework.hpp"
#include "warpindex/warpindex.hpp"

using namespace warpindex;

WI_TEST(metric_parsing_and_names) {
  WI_CHECK(parse_metric("l2") == Metric::kL2);
  WI_CHECK(parse_metric("L2") == Metric::kL2);
  WI_CHECK(parse_metric("euclidean") == Metric::kL2);
  WI_CHECK(parse_metric("ip") == Metric::kInnerProduct);
  WI_CHECK(parse_metric("inner_product") == Metric::kInnerProduct);
  WI_CHECK(parse_metric("cosine") == Metric::kCosine);
  WI_CHECK_THROWS_AS(parse_metric("manhattan"), InvalidArgument);
  for (Metric m : {Metric::kL2, Metric::kInnerProduct, Metric::kCosine}) {
    WI_CHECK(parse_metric(metric_name(m)) == m);
  }
  WI_CHECK(!higher_is_better(Metric::kL2));
  WI_CHECK(higher_is_better(Metric::kCosine));
}

WI_TEST(device_parsing) {
  WI_CHECK(Device::parse("cpu") == Device::cpu());
  WI_CHECK(Device::parse("cuda") == Device::cuda(0));
  WI_CHECK(Device::parse("cuda:3") == Device::cuda(3));
  WI_CHECK_EQ(Device::cuda(2).to_string(), std::string("cuda:2"));
  WI_CHECK_THROWS_AS(Device::parse("cuda:"), InvalidArgument);
  WI_CHECK_THROWS_AS(Device::parse("cuda:-1"), InvalidArgument);
  WI_CHECK_THROWS_AS(Device::parse("tpu"), InvalidArgument);
}

WI_TEST(config_validation) {
  IndexConfig c;
  WI_CHECK_THROWS_AS(c.validate(), InvalidArgument);  // dimension 0
  c.dimension = 16;
  c.validate();
  c.device = Device::cuda(0);
  c.cuda_block_size = 100;
  WI_CHECK_THROWS_AS(c.validate(), InvalidArgument);
  c.cuda_block_size = 2048;
  WI_CHECK_THROWS_AS(c.validate(), InvalidArgument);
  c.cuda_block_size = 128;
  c.validate();
}

WI_TEST(distance_kernel_parsing) {
  WI_CHECK(parse_distance_kernel("naive") == DistanceKernel::kNaive);
  WI_CHECK(parse_distance_kernel("TILED") == DistanceKernel::kTiled);
  WI_CHECK_THROWS_AS(parse_distance_kernel("fused"), InvalidArgument);
  WI_CHECK_EQ(std::string(distance_kernel_name(DistanceKernel::kTiled)), std::string("tiled"));
  IndexConfig c;
  WI_CHECK(c.distance_kernel == DistanceKernel::kTiled);  // default
  WI_CHECK(parse_distance_kernel("gemm") == DistanceKernel::kGemm);
  WI_CHECK(parse_distance_kernel("GEMM_TF32") == DistanceKernel::kGemmTf32);
  WI_CHECK_EQ(std::string(distance_kernel_name(DistanceKernel::kGemmTf32)), std::string("gemm_tf32"));
  c.dimension = 8;
  c.device = Device::cuda(0);
  for (const char* k : {"naive", "tiled", "gemm", "gemm_tf32"}) {
    c.distance_kernel = parse_distance_kernel(k);
    c.validate();  // every named kernel is a valid configuration
  }
  WI_CHECK(parse_topk_algorithm("Sort") == TopKAlgorithm::kSort);
  WI_CHECK(parse_topk_algorithm("auto") == TopKAlgorithm::kAuto);
  WI_CHECK(parse_topk_algorithm("bitonic") == TopKAlgorithm::kBitonic);
  WI_CHECK(parse_topk_algorithm("FUSED") == TopKAlgorithm::kFused);
  for (TopKAlgorithm a :
       {TopKAlgorithm::kAuto, TopKAlgorithm::kSort, TopKAlgorithm::kBitonic, TopKAlgorithm::kFused}) {
    WI_CHECK(parse_topk_algorithm(topk_algorithm_name(a)) == a);
  }
  WI_CHECK_THROWS_AS(parse_topk_algorithm("radix"), InvalidArgument);
  WI_CHECK(c.topk_algorithm == TopKAlgorithm::kAuto);  // default
}

WI_TEST(factory_cpu) {
  IndexConfig c;
  c.dimension = 4;
  c.metric = Metric::kCosine;
  auto index = make_flat_index(c);
  WI_CHECK(index->device() == Device::cpu());
  WI_CHECK(index->metric() == Metric::kCosine);
  WI_CHECK_EQ(index->dimension(), 4u);
}

WI_TEST(factory_cuda_in_cpu_only_build) {
  if (built_with_cuda()) WI_SKIP("CUDA build: covered by tests/cuda");
  IndexConfig c;
  c.dimension = 4;
  c.device = Device::cuda(0);
  WI_CHECK_THROWS_AS(make_flat_index(c), NotSupported);
  WI_CHECK_EQ(cuda_device_count(), 0);
  WI_CHECK(!cuda_unavailable_reason().empty());
}

WI_TEST(version_string) {
  WI_CHECK(std::string(version()).size() > 0);
}

int main(int argc, char** argv) {
  return wi::run_all(argc, argv);
}
