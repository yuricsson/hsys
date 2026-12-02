#include <benchmark/benchmark.h>

#include <vector>

#include "hsys/bench/common.hpp"
#include "hsys/bench/cuda_timer.cuh"
#include "hsys/matmul_strategy.cuh"

namespace {

void BM_Matmul(benchmark::State& state, hsys::MatmulStrategy<float> strategy) {
    const auto n = static_cast<std::size_t>(state.range(0));
    hsys::Matrix<float> a(n, n);
    hsys::Matrix<float> b(n, n);
    hsys::Matrix<float> c(n, n);
    std::vector<float> input(n * n);
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(static_cast<int>(i % 31) - 15) / 16.0F;
    }
    a.data().copy_from_host(input.data());
    b.data().copy_from_host(input.data());

    const auto av = a.view();
    const auto bv = b.view();
    const auto cv = c.view();
    strategy(av, bv, cv, nullptr);
    HSYS_CUDA_CHECK(cudaDeviceSynchronize());

    hsys::bench::CudaTimer timer;
    for (auto _ : state) {
        timer.start();
        strategy(av, bv, cv, nullptr);
        state.SetIterationTime(timer.stop());
    }
    hsys::bench::report_complexity(state);
}

BENCHMARK_CAPTURE(BM_Matmul, naive, hsys::matmul_naive<float>)
    ->Apply(hsys::bench::matrix_sizes)
    ->UseManualTime()
    ->Complexity(benchmark::oNCubed);

BENCHMARK_CAPTURE(BM_Matmul, shmem, hsys::matmul_shmem<float>)
    ->Apply(hsys::bench::matrix_sizes)
    ->UseManualTime()
    ->Complexity(benchmark::oNCubed);

}  // namespace
