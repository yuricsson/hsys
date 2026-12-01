#include <benchmark/benchmark.h>

#include <Eigen/Dense>

#include "hsys/bench/sizes.hpp"

namespace {

void eigen_vecadd(benchmark::State& state) {
  const auto n = static_cast<Eigen::Index>(state.range(0));

  // The result is preallocated, as in the CUDA benchmark.
  const Eigen::VectorXf a = Eigen::VectorXf::Ones(n);
  const Eigen::VectorXf b = Eigen::VectorXf::Ones(n);
  Eigen::VectorXf result = Eigen::VectorXf::Zero(n);

  for (auto _ : state) {
    result.noalias() = a + b;
    benchmark::DoNotOptimize(result.data());
    benchmark::ClobberMemory();
  }

  state.SetBytesProcessed(state.iterations() * state.range(0) * 3 *
                          static_cast<std::int64_t>(sizeof(float)));
  state.SetComplexityN(state.range(0));
}

BENCHMARK(eigen_vecadd)
    ->RangeMultiplier(hsys::bench::kSizeMultiplier)
    ->Range(hsys::bench::kMinSize, hsys::bench::kMaxSize)
    ->Unit(benchmark::kMicrosecond)
    ->Complexity(benchmark::oN);

}  // namespace
