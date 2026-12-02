#include "hsys/matmul_wmma.cuh"

#include <benchmark/benchmark.h>

#include <vector>

namespace {

class Event {
public:
    Event() { HSYS_CUDA_CHECK(cudaEventCreate(&event_)); }
    ~Event() { cudaEventDestroy(event_); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    operator cudaEvent_t() const noexcept { return event_; }

private:
    cudaEvent_t event_{};
};

void bench_product(benchmark::State& state, bool use_wmma) {
    try {
        if (use_wmma && !hsys::wmma_available()) {
            state.SkipWithError("WMMA requires a Tensor Core GPU and a compatible build");
            return;
        }
        const auto strategy = use_wmma ? hsys::matmul_wmma : hsys::matmul_shmem<__half>;
        const auto n = static_cast<std::size_t>(state.range(0));
        hsys::Matrix<__half> a(n, n), b(n, n), c(n, n);
        const std::vector<__half> input(a.size(), __float2half_rn(0.125f));
        a.data().copy_from_host(input.data());
        b.data().copy_from_host(input.data());
        const Event start, stop;

        strategy(a.view(), b.view(), c.view(), nullptr);
        HSYS_CUDA_CHECK(cudaDeviceSynchronize());
        for (auto _ : state) {
            HSYS_CUDA_CHECK(cudaEventRecord(start));
            strategy(a.view(), b.view(), c.view(), nullptr);
            HSYS_CUDA_CHECK(cudaEventRecord(stop));
            HSYS_CUDA_CHECK(cudaEventSynchronize(stop));

            float ms = 0.0f;
            HSYS_CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
            state.SetIterationTime(ms * 1e-3);
        }
        const auto flops = static_cast<double>(state.iterations()) * 2.0 * n * n * n;
        state.counters["FLOP/s"] = benchmark::Counter(flops, benchmark::Counter::kIsRate);
    } catch (const std::exception& error) {
        state.SkipWithError(error.what());
    }
}

void sizes(benchmark::internal::Benchmark* benchmark) {
    for (const int n : {16, 32, 64, 128, 256, 512, 1024}) {
        benchmark->Arg(n);
    }
}

BENCHMARK_CAPTURE(bench_product, Shmem, false)->Apply(sizes)->UseManualTime()->Unit(benchmark::kMillisecond);
BENCHMARK_CAPTURE(bench_product, WMMA, true)->Apply(sizes)->UseManualTime()->Unit(benchmark::kMillisecond);

}  // namespace
