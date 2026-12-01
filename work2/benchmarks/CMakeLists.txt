option(HSYS_NATIVE_ARCH "Использовать векторные расширения CPU (AVX2/FMA)" ON)

add_executable(work2_benchmarks src/bench_matmul_cuda.cpp src/bench_matmul_eigen.cpp)
target_include_directories(work2_benchmarks PRIVATE include)
target_link_libraries(work2_benchmarks PRIVATE work2_core hsys_eigen benchmark::benchmark_main)

# Без этих флагов Eigen использует только SSE2, и сравнение с CPU будет нечестным.
if(HSYS_NATIVE_ARCH)
    if(MSVC)
        target_compile_options(work2_benchmarks PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/arch:AVX2>)
    else()
        target_compile_options(work2_benchmarks PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-march=native>)
    endif()
endif()
