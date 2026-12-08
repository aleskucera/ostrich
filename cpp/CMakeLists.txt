cmake_minimum_required(VERSION 3.24)
project(ostrich_cpu LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(OSTRICH_CPU_PYTHON "Build the nanobind Python module" OFF)
option(OSTRICH_CPU_TESTS "Build the C++ unit tests" ON)
option(OSTRICH_CPU_NATIVE "Compile with -march=native" ON)

include(FetchContent)

# Each dependency is taken from the system if present, otherwise fetched at a pinned release.
find_package(Eigen3 3.4 QUIET NO_MODULE)
if(NOT Eigen3_FOUND)
  # SOURCE_SUBDIR points at a directory that does not exist: download only, do not add Eigen's
  # own CMake project (it is header-only).
  FetchContent_Declare(eigen
    URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    SOURCE_SUBDIR no-cmake)
  FetchContent_MakeAvailable(eigen)
  add_library(Eigen3::Eigen INTERFACE IMPORTED)
  set_target_properties(Eigen3::Eigen PROPERTIES INTERFACE_INCLUDE_DIRECTORIES ${eigen_SOURCE_DIR})
endif()

find_package(nlohmann_json 3.11 QUIET)
if(NOT nlohmann_json_FOUND)
  FetchContent_Declare(json
    URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_MakeAvailable(json)
endif()

add_library(ostrich_cpu
  src/model_io.cpp
  src/engine.cpp
  src/constraints.cpp
  src/linear_solver.cpp
  src/collision.cpp
  src/convex.cpp
  src/mesh.cpp
)
target_include_directories(ostrich_cpu PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(ostrich_cpu PUBLIC Eigen3::Eigen PRIVATE nlohmann_json::nlohmann_json)
set_target_properties(ostrich_cpu PROPERTIES POSITION_INDEPENDENT_CODE ON)
# -Wno-array-bounds: GCC >= 12 false positive on Eigen 3.4 vectorised fixed-size expressions.
target_compile_options(ostrich_cpu PRIVATE -Wall -Wextra -Wno-array-bounds)
if(OSTRICH_CPU_NATIVE)
  target_compile_options(ostrich_cpu PUBLIC -march=native)
endif()

if(OSTRICH_CPU_TESTS)
  find_package(doctest QUIET)
  if(NOT doctest_FOUND)
    FetchContent_Declare(doctest
      URL https://github.com/doctest/doctest/archive/refs/tags/v2.4.11.tar.gz
      DOWNLOAD_EXTRACT_TIMESTAMP TRUE
      SOURCE_SUBDIR no-cmake)
    FetchContent_MakeAvailable(doctest)
    add_library(doctest::doctest INTERFACE IMPORTED)
    set_target_properties(doctest::doctest PROPERTIES
      INTERFACE_INCLUDE_DIRECTORIES ${doctest_SOURCE_DIR})
  endif()
  enable_testing()
  add_executable(ostrich_cpu_tests tests/test_main.cpp tests/test_constraints.cpp tests/test_engine.cpp tests/test_collision.cpp)
  target_link_libraries(ostrich_cpu_tests PRIVATE ostrich_cpu doctest::doctest)
  add_test(NAME ostrich_cpu_tests COMMAND ostrich_cpu_tests)
endif()

add_executable(bench_step bench/bench_step.cpp)
target_link_libraries(bench_step PRIVATE ostrich_cpu)

if(OSTRICH_CPU_PYTHON)
  find_package(Python 3.12 COMPONENTS Interpreter Development.Module REQUIRED)
  # git, not a tarball: nanobind needs its robin_map submodule.
  FetchContent_Declare(nanobind
    GIT_REPOSITORY https://github.com/wjakob/nanobind.git
    GIT_TAG v2.4.0
    GIT_SHALLOW TRUE
    SOURCE_SUBDIR no-cmake)
  FetchContent_MakeAvailable(nanobind)
  find_package(nanobind CONFIG REQUIRED PATHS ${nanobind_SOURCE_DIR}/cmake NO_DEFAULT_PATH)
  nanobind_add_module(_ostrich_cpu NB_STATIC python/bindings.cpp)
  target_link_libraries(_ostrich_cpu PRIVATE ostrich_cpu)
endif()
