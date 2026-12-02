add_library(work4_core STATIC src/matmul_wmma.cu)
target_include_directories(work4_core PUBLIC include)
target_link_libraries(work4_core PUBLIC work3_core)

add_executable(work4_tests tests/test_matmul.cpp)
target_link_libraries(work4_tests PRIVATE work4_core Eigen3::Eigen GTest::gtest_main)
include(GoogleTest)
gtest_discover_tests(work4_tests TEST_PREFIX "work4." DISCOVERY_MODE PRE_TEST)

add_executable(work4_benchmarks benchmarks/bench_matmul.cpp)
target_link_libraries(work4_benchmarks PRIVATE work4_core benchmark::benchmark_main)
