# SPDX-License-Identifier: MIT
#
# Python extension module `warpindex._warpindex` (pybind11).
#
# pybind11 is located with find_package(pybind11 CONFIG). Provide it with
#   pip install pybind11      (then -Dpybind11_DIR=$(python -m pybind11 --cmakedir))
# or build through `pip install .`, which uses scikit-build-core and installs
# pybind11 automatically as a build requirement.

find_package(Python 3.9 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG QUIET)
if(NOT pybind11_FOUND)
  message(FATAL_ERROR
    "WARPINDEX_BUILD_PYTHON=ON but pybind11 was not found.\n"
    "  * pip install pybind11 and pass -Dpybind11_DIR=$(python -m pybind11 --cmakedir), or\n"
    "  * build the wheel with `pip install .` (scikit-build-core fetches pybind11), or\n"
    "  * configure with -DWARPINDEX_BUILD_PYTHON=OFF.")
endif()

pybind11_add_module(_warpindex MODULE python_module.cpp)
target_link_libraries(_warpindex PRIVATE WarpIndex::core)

if(SKBUILD)
  # Installed into the `warpindex` package directory of the wheel.
  install(TARGETS _warpindex LIBRARY DESTINATION warpindex)
else()
  # In-tree development: place the module next to the pure-Python sources so
  # `PYTHONPATH=python python -c "import warpindex"` picks it up.
  set_target_properties(_warpindex PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/python/warpindex")
endif()
