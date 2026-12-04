// SPDX-License-Identifier: MIT
//
// Exception hierarchy. WarpIndex reports errors with exceptions so that the
// C++ API, the CUDA backend and the Python bindings (pybind11 maps these to
// ValueError / RuntimeError / NotImplementedError) share one error model.
#pragma once

#include <stdexcept>
#include <string>

namespace warpindex {

/// Base class of every exception thrown by WarpIndex.
class Error : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

/// A caller supplied invalid input (bad dimension, non-finite value, k <= 0,
/// duplicate ID, ...). The index state is unchanged when this is thrown.
class InvalidArgument : public Error {
 public:
  using Error::Error;
};

/// The requested feature or device is not available in this build
/// (e.g. device="cuda:0" in a CPU-only build).
class NotSupported : public Error {
 public:
  using Error::Error;
};

/// A CUDA runtime or library call failed. The message contains the CUDA
/// error name, its description and the failing call site.
class CudaError : public Error {
 public:
  using Error::Error;
};

/// A configured resource limit (e.g. the search workspace budget) would be
/// exceeded. The message states the limit and how to raise it.
class ResourceLimitExceeded : public Error {
 public:
  using Error::Error;
};

}  // namespace warpindex
