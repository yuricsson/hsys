#include <benchmark/benchmark.h>

#include <Eigen/Dense>

#include "hsys/bench/common.hpp"

namespace {

void BM_MatmulEigen(benchmark::State& state) {
    const auto n = static_cast<Eigen::Index>(state.range(0));
    const Eigen::MatrixXf a = Eigen::MatrixXf::Random(n, n);
    const Eigen::MatrixXf b = Eigen::MatrixXf::Random(n, n);
    Eigen::MatrixXf c(n, n);

    for (auto _ : state) {
        c.noalias() = a * b;  // noalias: без временной матрицы и выделения памяти.
        benchmark::DoNotOptimize(c.data());
        benchmark::ClobberMemory();
    }
    hsys::bench::report_complexity(state);
}

BENCHMARK(BM_MatmulEigen)
    ->Name("matmul_eigen")
    ->Apply(hsys::bench::matrix_sizes)
    ->UseRealTime()
    ->Complexity(benchmark::oNCubed);

}  // namespace
