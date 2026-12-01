#pragma once

#include <benchmark/benchmark.h>

namespace hsys::bench {

/// Квадратные матрицы n x n: 16, 32, ..., 1024.
inline void matrix_sizes(benchmark::internal::Benchmark* bench) {
    bench->RangeMultiplier(2)->Range(16, 1024)->Unit(benchmark::kMillisecond);
}

/// Общие счётчики: размер для оценки сложности и производительность (2n^3 операций).
inline void report_complexity(benchmark::State& state) {
    const auto n = static_cast<double>(state.range(0));
    state.SetComplexityN(state.range(0));
    state.counters["FLOPS"] =
        benchmark::Counter(2.0 * n * n * n, benchmark::Counter::kIsIterationInvariantRate);
}

}  // namespace hsys::bench
