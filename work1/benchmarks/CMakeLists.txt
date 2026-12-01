option(HSYS_NATIVE_CPU "Let Eigen use every SIMD extension of this CPU" ON)

add_executable(work1_benchmarks
  src/bench_vecadd_cuda.cpp
  src/bench_vecadd_eigen.cpp)

target_include_directories(work1_benchmarks PRIVATE include)
target_link_libraries(work1_benchmarks
  PRIVATE hsys::work1_core Eigen3::Eigen benchmark::benchmark_main)

if(HSYS_NATIVE_CPU)
  if(MSVC)
    target_compile_options(work1_benchmarks PRIVATE /arch:AVX2)
  else()
    target_compile_options(work1_benchmarks PRIVATE -march=native)
  endif()
endif()
