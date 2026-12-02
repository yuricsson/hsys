add_executable(work3_benchmarks bench_matmul.cpp)
target_include_directories(work3_benchmarks PRIVATE
    "${PROJECT_SOURCE_DIR}/work1/benchmarks/include"
    "${PROJECT_SOURCE_DIR}/work2/benchmarks/include")
target_link_libraries(work3_benchmarks PRIVATE work3_core benchmark::benchmark_main)
