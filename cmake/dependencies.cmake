# Installed packages are used when found, otherwise sources are downloaded.
include(FetchContent)

find_package(Eigen3 3.4 QUIET NO_MODULE)
if(NOT TARGET Eigen3::Eigen)
  # Eigen is header-only: SOURCE_SUBDIR points nowhere on purpose, so that
  # its own CMake project is not configured.
  FetchContent_Declare(
    eigen
    URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
    SOURCE_SUBDIR header-only)
  FetchContent_MakeAvailable(eigen)
  add_library(hsys_eigen INTERFACE)
  target_include_directories(hsys_eigen SYSTEM INTERFACE ${eigen_SOURCE_DIR})
  add_library(Eigen3::Eigen ALIAS hsys_eigen)
endif()

set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
  FIND_PACKAGE_ARGS NAMES GTest)

set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
  benchmark
  URL https://github.com/google/benchmark/archive/refs/tags/v1.9.1.tar.gz
  FIND_PACKAGE_ARGS NAMES benchmark)

FetchContent_MakeAvailable(googletest benchmark)
