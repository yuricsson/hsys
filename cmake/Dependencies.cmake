include(FetchContent)

# Eigen: только заголовки. Несуществующий SOURCE_SUBDIR отключает сборку
# собственных тестов и примеров Eigen.
FetchContent_Declare(eigen
    URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
    SOURCE_SUBDIR headers-only)

set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz)

set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
FetchContent_Declare(benchmark
    URL https://github.com/google/benchmark/archive/refs/tags/v1.9.1.tar.gz)

FetchContent_MakeAvailable(eigen googletest benchmark)

add_library(hsys_eigen INTERFACE)
target_include_directories(hsys_eigen SYSTEM INTERFACE ${eigen_SOURCE_DIR})
