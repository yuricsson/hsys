add_library(work5_core STATIC core/src/vecred.cu)
target_include_directories(work5_core PUBLIC core/include)
target_link_libraries(work5_core PUBLIC work1_core)

add_executable(work5_tests tests/vecred_test.cpp)
target_link_libraries(work5_tests PRIVATE work5_core Eigen3::Eigen GTest::gtest_main)
include(GoogleTest)
gtest_discover_tests(work5_tests)

add_executable(work5_benchmarks benchmarks/vecred_benchmark.cpp)
target_link_libraries(work5_benchmarks PRIVATE work5_core benchmark::benchmark_main)
