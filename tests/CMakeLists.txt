# SPDX-License-Identifier: MIT
#
# C++ and CUDA unit tests. Registered with CTest.
#   ctest -L cpu    -> CPU tests only
#   ctest -L cuda   -> CUDA tests (exit code 77 = skipped when no GPU is visible)

function(warpindex_add_test name)
  cmake_parse_arguments(ARG "" "LABEL" "SOURCES" ${ARGN})
  add_executable(${name} ${ARG_SOURCES})
  target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cpp ${PROJECT_SOURCE_DIR}/src)
  target_link_libraries(${name} PRIVATE WarpIndex::core warpindex_warnings)
  add_test(NAME ${name} COMMAND ${name})
  set_tests_properties(${name} PROPERTIES LABELS "${ARG_LABEL}" SKIP_RETURN_CODE 77 TIMEOUT 300)
endfunction()

warpindex_add_test(test_distances      LABEL cpu SOURCES cpp/test_distances.cpp)
warpindex_add_test(test_cpu_flat_index LABEL cpu SOURCES cpp/test_cpu_flat_index.cpp)
warpindex_add_test(test_api            LABEL cpu SOURCES cpp/test_api.cpp)
warpindex_add_test(test_sharded        LABEL cpu SOURCES cpp/test_sharded.cpp)
warpindex_add_test(test_ivf            LABEL cpu SOURCES cpp/test_ivf.cpp)
warpindex_add_test(test_ivf_pq         LABEL cpu SOURCES cpp/test_ivf_pq.cpp)
warpindex_add_test(test_filters_persistence LABEL cpu SOURCES cpp/test_filters_persistence.cpp)

# Keep the C++ example compiling (and runnable on the CPU) as part of the test suite.
add_executable(warpindex_example_quickstart ${PROJECT_SOURCE_DIR}/examples/cpp_quickstart.cpp)
target_link_libraries(warpindex_example_quickstart PRIVATE WarpIndex::core warpindex_warnings)
add_test(NAME example_quickstart_cpu COMMAND warpindex_example_quickstart cpu)
set_tests_properties(example_quickstart_cpu PROPERTIES LABELS cpu)

# CLI used by the Python C++/NumPy cross-validation test (not itself a test).
add_executable(warpindex_reference_cli cpp/reference_cli.cpp)
target_link_libraries(warpindex_reference_cli PRIVATE WarpIndex::core warpindex_warnings)

# Cross-validate the C++ oracle against the NumPy oracle when Python + NumPy
# + pytest are available at configure time.
find_package(Python 3.9 COMPONENTS Interpreter QUIET)
if(Python_Interpreter_FOUND)
  execute_process(COMMAND ${Python_EXECUTABLE} -c "import numpy, pytest"
                  RESULT_VARIABLE _wi_py_deps OUTPUT_QUIET ERROR_QUIET)
  if(_wi_py_deps EQUAL 0)
    add_test(NAME python_cpp_numpy_crosscheck
             COMMAND ${Python_EXECUTABLE} -m pytest -q
                     ${CMAKE_CURRENT_SOURCE_DIR}/integration/test_cpp_numpy_crosscheck.py
             WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    set_tests_properties(python_cpp_numpy_crosscheck PROPERTIES
      LABELS "cpu;python"
      ENVIRONMENT "WARPINDEX_REFERENCE_CLI=$<TARGET_FILE:warpindex_reference_cli>")
  endif()
endif()

if(WARPINDEX_ENABLE_CUDA)
  # GPU correctness tests: compare the CUDA flat index against the CPU oracle.
  # They exit with 77 (CTest "Skipped") when no CUDA device is available.
  warpindex_add_test(test_cuda_device_buffer LABEL cuda SOURCES cuda/test_device_buffer.cpp)
  warpindex_add_test(test_cuda_flat_index    LABEL cuda SOURCES cuda/test_gpu_flat_index.cpp)
  warpindex_add_test(test_cuda_sharded       LABEL cuda SOURCES cuda/test_sharded_gpu.cpp)
  warpindex_add_test(test_cuda_ivf           LABEL cuda SOURCES cuda/test_gpu_ivf.cpp)
  warpindex_add_test(test_cuda_phases        LABEL cuda SOURCES cuda/test_gpu_phases.cpp)
endif()
