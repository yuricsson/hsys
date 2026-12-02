option(HSYS_NATIVE_CPU "Let Eigen use every SIMD extension of this CPU" ON)

add_executable(work2_benchmarks
  src/bench_matmul_cuda.cpp
  src/bench_matmul_eigen.cpp)

# CudaTimer is shared with work1.
target_include_directories(work2_benchmarks
  PRIVATE include ${PROJECT_SOURCE_DIR}/work1/benchmarks/include)
target_link_libraries(work2_benchmarks
  PRIVATE hsys::work2_core Eigen3::Eigen benchmark::benchmark_main)

if(HSYS_NATIVE_CPU)
  if(MSVC)
    target_compile_options(work2_benchmarks PRIVATE /arch:AVX2)
  else()
    target_compile_options(work2_benchmarks PRIVATE -march=native)
  endif()
endif()
