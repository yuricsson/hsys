#include <benchmark/benchmark.h>

#include <random>
#include <vector>

#include "hsys/bench/common.hpp"
#include "hsys/bench/cuda_timer.hpp"
#include "hsys/matmul.cuh"

namespace {

void fill_random(hsys::Matrix<float>& matrix) {
    std::mt19937 generator(42);
    std::uniform_real_distribution<float> distribution(-1.0F, 1.0F);
    std::vector<float> host(matrix.size());
    for (float& value : host) {
        value = distribution(generator);
    }
    matrix.data().copy_from_host(host.data());
}

void BM_MatmulCuda(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));

    // Выделение и копирование памяти выполняются до цикла измерений.
    hsys::Matrix<float> a(n, n);
    hsys::Matrix<float> b(n, n);
    hsys::Matrix<float> c(n, n);
    fill_random(a);
    fill_random(b);

    // Прогрев: первый запуск включает загрузку кёрнела на устройство.
    hsys::matmul_naive(a.view(), b.view(), c.view());
    HSYS_CUDA_CHECK(cudaDeviceSynchronize());

    hsys::bench::CudaTimer timer;
    for (auto _ : state) {
        timer.start();
        // Та же функция, что вызывается из operator*, но без выделения результата.
        hsys::matmul_naive(a.view(), b.view(), c.view());
        state.SetIterationTime(timer.stop());
    }
    hsys::bench::report_complexity(state);
}

BENCHMARK(BM_MatmulCuda)
    ->Name("matmul_cuda")
    ->Apply(hsys::bench::matrix_sizes)
    ->UseManualTime()
    ->Complexity(benchmark::oNCubed);

}  // namespace
