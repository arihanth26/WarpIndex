# SPDX-License-Identifier: MIT
#
# WarpIndex top-level build.
#
# Options (all cache variables, see CMakePresets.json for common combinations):
#   WARPINDEX_ENABLE_CUDA        Build the CUDA backend (default OFF).
#   WARPINDEX_CUDA_ARCHITECTURES CUDA SM targets used when CMAKE_CUDA_ARCHITECTURES
#                                is not set (default "70;80;90").
#   WARPINDEX_BUILD_TESTS        Build C++ unit tests and register them with CTest (default ON).
#   WARPINDEX_BUILD_PYTHON       Build the pybind11 extension module (default OFF).
#   WARPINDEX_ENABLE_BENCHMARKS  Build the C++ benchmark driver (default OFF).
#   WARPINDEX_WARNINGS_AS_ERRORS Treat compiler warnings as errors (default OFF; ON in CI).
cmake_minimum_required(VERSION 3.21)

project(WarpIndex VERSION 0.1.0 DESCRIPTION "GPU-native vector search engine" LANGUAGES CXX)

option(WARPINDEX_ENABLE_CUDA "Build the CUDA backend" OFF)
option(WARPINDEX_BUILD_TESTS "Build unit tests" ON)
option(WARPINDEX_BUILD_PYTHON "Build Python bindings (requires pybind11)" OFF)
option(WARPINDEX_ENABLE_BENCHMARKS "Build the C++ benchmark driver" OFF)
option(WARPINDEX_WARNINGS_AS_ERRORS "Treat warnings as errors" OFF)
set(WARPINDEX_CUDA_ARCHITECTURES "70;80;90" CACHE STRING
    "CUDA architectures used when CMAKE_CUDA_ARCHITECTURES is not set (e.g. '80' for A100, '90' for H100)")

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

get_property(_wi_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(NOT _wi_multi_config AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
  message(STATUS "WarpIndex: no CMAKE_BUILD_TYPE given, defaulting to Release")
endif()

# ----------------------------------------------------------------------------
# CUDA (optional). Fails early with an actionable message if requested but
# unavailable. No CUDA path is hard-coded: CMake discovers nvcc through
# CMAKE_CUDA_COMPILER, CUDACXX or PATH (e.g. after `module load cuda`).
# ----------------------------------------------------------------------------
if(WARPINDEX_ENABLE_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(NOT CMAKE_CUDA_COMPILER)
    message(FATAL_ERROR
      "WARPINDEX_ENABLE_CUDA=ON but no CUDA compiler was found.\n"
      "  * Load or install the CUDA toolkit (>= 11.0) so that `nvcc` is on PATH\n"
      "    (on a cluster: `module avail cuda` then `module load cuda/<version>`), or\n"
      "  * point CMake at it: -DCMAKE_CUDA_COMPILER=/path/to/nvcc, or\n"
      "  * configure a CPU-only build with -DWARPINDEX_ENABLE_CUDA=OFF.")
  endif()
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "${WARPINDEX_CUDA_ARCHITECTURES}")
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit 11.0 REQUIRED)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_EXTENSIONS OFF)
  message(STATUS "WarpIndex: CUDA ${CUDAToolkit_VERSION}, architectures: ${CMAKE_CUDA_ARCHITECTURES}")
else()
  message(STATUS "WarpIndex: CUDA backend disabled (CPU-only build)")
endif()

# ----------------------------------------------------------------------------
# Warnings
# ----------------------------------------------------------------------------
add_library(warpindex_warnings INTERFACE)
if(MSVC)
  target_compile_options(warpindex_warnings INTERFACE $<$<COMPILE_LANGUAGE:CXX>:/W4>)
else()
  target_compile_options(warpindex_warnings INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic -Wshadow -Wnon-virtual-dtor>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>)
endif()
if(WARPINDEX_WARNINGS_AS_ERRORS)
  target_compile_options(warpindex_warnings INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:$<IF:$<BOOL:${MSVC}>,/WX,-Werror>>)
endif()

# ----------------------------------------------------------------------------
# Core library
# ----------------------------------------------------------------------------
set(WARPINDEX_CORE_SOURCES
  src/index/types.cpp
  src/index/validation.cpp
  src/index/vector_store.cpp
  src/index/factory.cpp
  src/cpu/distances.cpp
  src/cpu/cpu_flat_index.cpp
  src/cpu/ivf_flat_index.cpp
  src/cpu/ivf_pq_index.cpp
  src/index/ivf_pq_base.cpp
  src/index/pq.cpp
  src/index/persistence.cpp
  src/index/kmeans.cpp
  src/runtime/runtime.cpp
  src/distributed/sharded_flat_index.cpp)

if(WARPINDEX_ENABLE_CUDA)
  list(APPEND WARPINDEX_CORE_SOURCES
    src/cuda/cuda_runtime_info.cpp
    src/cuda/distance_kernels.cu
    src/cuda/topk.cu
    src/cuda/fused_topk.cu
    src/cuda/gpu_ivf_flat_index.cu
    src/cuda/gpu_ivf_pq_index.cu
    src/cuda/gpu_flat_index.cu
    src/cuda/streaming_flat_index.cu)
else()
  list(APPEND WARPINDEX_CORE_SOURCES src/index/streaming_stub.cpp)
endif()

add_library(warpindex_core STATIC ${WARPINDEX_CORE_SOURCES})
add_library(WarpIndex::core ALIAS warpindex_core)
target_include_directories(warpindex_core
  PUBLIC  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>
  PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(warpindex_core PUBLIC cxx_std_17)
target_compile_definitions(warpindex_core PRIVATE WARPINDEX_VERSION="${PROJECT_VERSION}")
find_package(Threads REQUIRED)
target_link_libraries(warpindex_core PRIVATE warpindex_warnings PUBLIC Threads::Threads)
set_target_properties(warpindex_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(WARPINDEX_ENABLE_CUDA)
  target_compile_definitions(warpindex_core PUBLIC WARPINDEX_WITH_CUDA=1)
  target_link_libraries(warpindex_core PUBLIC CUDA::cudart PRIVATE CUDA::cublas)
  set_target_properties(warpindex_core PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
  target_compile_options(warpindex_core PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -lineinfo>)
else()
  target_compile_definitions(warpindex_core PUBLIC WARPINDEX_WITH_CUDA=0)
endif()

# ----------------------------------------------------------------------------
# Sub-projects
# ----------------------------------------------------------------------------
if(WARPINDEX_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(WARPINDEX_BUILD_PYTHON)
  add_subdirectory(src/bindings)
endif()

if(WARPINDEX_ENABLE_BENCHMARKS)
  add_subdirectory(benchmarks)
endif()

# ----------------------------------------------------------------------------
# Install (library + public headers). The Python wheel installs only the
# extension module; see src/bindings/CMakeLists.txt.
# ----------------------------------------------------------------------------
if(NOT SKBUILD)
  include(GNUInstallDirs)
  install(TARGETS warpindex_core
          ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
  install(DIRECTORY include/warpindex DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
endif()

message(STATUS "WarpIndex ${PROJECT_VERSION}: CUDA=${WARPINDEX_ENABLE_CUDA} "
               "tests=${WARPINDEX_BUILD_TESTS} python=${WARPINDEX_BUILD_PYTHON} "
               "benchmarks=${WARPINDEX_ENABLE_BENCHMARKS}")
