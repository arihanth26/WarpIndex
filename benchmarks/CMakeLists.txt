# SPDX-License-Identifier: MIT
# C++ benchmark driver (enabled with -DWARPINDEX_ENABLE_BENCHMARKS=ON).
add_executable(warpindex_flat_bench runners/flat_bench.cpp)
target_link_libraries(warpindex_flat_bench PRIVATE WarpIndex::core warpindex_warnings)
