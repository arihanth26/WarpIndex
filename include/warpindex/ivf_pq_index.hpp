// SPDX-License-Identifier: MIT
//
// IVF-PQ approximate index (Phase 2).
//
// Coarse quantizer: k-means over nlist centroids (as IVF-Flat). Each vector
// is stored as the product-quantization (PQ) code of its residual x - c:
// the d dimensions are split into m sub-spaces of d/m dimensions, each
// encoded by the nearest of 256 sub-centroids (one byte), so a vector takes
// m bytes instead of 4d.
//
// Asymmetric distance computation (ADC), per query and probed list:
//   L2:  ||q - c - r||^2  ~  sum_j || (q - c)_j - B_j[code_j] ||^2
//   IP:  <q, c + r>       ~  <q, c> + sum_j <q_j, B_j[code_j]>
//   cosine: vectors and queries are L2-normalised on entry and ranked by the
//           L2 ADC (equivalent on unit vectors); the score is 1 - l2 / 2.
// Note: IP-ADC error scales with |q| rather than |q - c|, so IVF-PQ recall for
// inner product is typically well below L2 at the same m (as in FAISS).
// Scores are therefore approximate. With keep_raw = true the original
// vectors are also kept (host memory) and SearchParams::rerank = R re-scores
// the best k*R approximate candidates exactly (the "exact reranking" stage).
#pragma once

#include <cstddef>
#include <cstdint>
#include <istream>
#include <memory>
#include <ostream>
#include <vector>

#include "warpindex/ivf_index.hpp"

namespace warpindex {

struct IvfPqConfig {
  IvfConfig ivf;          ///< nlist, nprobe, k-means settings (fp16_storage ignored)
  std::size_t m = 16;     ///< sub-quantizers; dimension % m == 0; GPU: m <= 64
  int pq_iters = 20;      ///< k-means iterations per sub-space codebook
  bool keep_raw = false;  ///< keep original vectors for exact reranking / export
  /// GPU index with keep_raw: also keep the raw vectors on the GPU (4 n d bytes)
  /// and rerank there; false = rerank on the host (CPU), as the CPU index does.
  bool rerank_on_gpu = true;

  void validate(std::size_t dimension) const;  ///< Throws InvalidArgument.
};

class IvfPqIndex : public IvfIndex {
 public:
  virtual const IvfPqConfig& pq_config() const noexcept = 0;
  /// m x 256 x (dimension / m) sub-centroids (empty before training).
  virtual std::vector<float> codebooks() const = 0;
  /// Bytes of compressed codes held (n x m).
  virtual std::size_t code_bytes() const noexcept = 0;
  /// Persistence: writes everything after the common header (see persistence.hpp).
  virtual void save_payload(std::ostream& out) const = 0;
  /// Persistence: restores a trained, populated index (only while empty).
  virtual void restore(std::vector<float> centroids, std::vector<float> codebooks,
                       std::vector<std::int32_t> list_of, std::vector<std::uint8_t> codes,
                       std::vector<idx_t> ids, std::vector<std::int32_t> labels, std::vector<float> raw) = 0;
};

/// Creates an IVF-PQ index on config.device (CPU reference or CUDA).
std::unique_ptr<IvfPqIndex> make_ivf_pq_index(const IndexConfig& config, const IvfPqConfig& pq);

/// Persistence helper used by load_index (reads the payload written by save_payload).
std::unique_ptr<Index> load_ivf_pq_payload(std::istream& in, const IndexConfig& config);

}  // namespace warpindex
