#include <benchmark/benchmark.h>

#include <vector>

#include "hsys/bench/cuda_timer.cuh"
#include "hsys/bench/sizes.hpp"
#include "hsys/vecadd.cuh"

namespace {

void cuda_vecadd(benchmark::State& state) {
  const auto n = static_cast<std::size_t>(state.range(0));

  // Allocation and copying happen outside of the measured region.
  hsys::Vector<float> a(n);
  hsys::Vector<float> b(n);
  hsys::Vector<float> result(n);
  const std::vector<float> host(n, 1.0F);
  a.data().copy_from_host(host.data());
  b.data().copy_from_host(host.data());

  // Warm-up: the first launch includes one-time initialisation.
  hsys::add(a, b, result);
  HSYS_CUDA_CHECK(cudaDeviceSynchronize());

  hsys::bench::CudaTimer timer;
  for (auto _ : state) {
    timer.start();
    hsys::add(a, b, result);  // the computational part of operator+
    state.SetIterationTime(timer.stop());
  }

  state.SetBytesProcessed(state.iterations() * state.range(0) * 3 *
                          static_cast<std::int64_t>(sizeof(float)));
  state.SetComplexityN(state.range(0));
}

BENCHMARK(cuda_vecadd)
    ->RangeMultiplier(hsys::bench::kSizeMultiplier)
    ->Range(hsys::bench::kMinSize, hsys::bench::kMaxSize)
    ->UseManualTime()
    ->Unit(benchmark::kMicrosecond)
    ->Complexity(benchmark::oN);

}  // namespace
