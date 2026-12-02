#include <benchmark/benchmark.h>

#include <cstdint>
#include <cstdio>
#include <exception>

#include "hsys/data.cuh"
#include "hsys/vecred.cuh"

namespace {

using hsys::work5::Reduction;

class Event {
public:
    Event() { HSYS_CUDA_CHECK(cudaEventCreate(&event_)); }
    ~Event() {
        const auto status = cudaEventDestroy(event_);
        if (status != cudaSuccess) {
            std::fprintf(stderr, "cudaEventDestroy failed: %s\n", cudaGetErrorString(status));
        }
    }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    cudaEvent_t get() const { return event_; }

private:
    cudaEvent_t event_{};
};

void benchmark_reduction(benchmark::State& state, Reduction method) {
    try {
        const auto size = static_cast<std::size_t>(state.range(0));
        hsys::Data<float> result(1);
        hsys::Data<float> input(size);
        const hsys::work5::VectorView<float> vector{input.data(), size};
        const Event start;
        const Event stop;

        // 0x3e3e3e3e is a finite nonzero float.
        HSYS_CUDA_CHECK(cudaMemset(input.data(), 0x3e, size * sizeof(float)));
        HSYS_CUDA_CHECK(cudaMemset(result.data(), 0, sizeof(float)));
        hsys::work5::launch_vecred(method, vector, result.data());
        HSYS_CUDA_CHECK(cudaDeviceSynchronize());

        for (auto _ : state) {
            HSYS_CUDA_CHECK(cudaMemsetAsync(result.data(), 0, sizeof(float)));
            HSYS_CUDA_CHECK(cudaEventRecord(start.get()));
            hsys::work5::launch_vecred(method, vector, result.data());
            HSYS_CUDA_CHECK(cudaEventRecord(stop.get()));
            HSYS_CUDA_CHECK(cudaEventSynchronize(stop.get()));
            float milliseconds = 0.0f;
            HSYS_CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start.get(), stop.get()));
            state.SetIterationTime(milliseconds / 1000.0);
        }
        state.SetBytesProcessed(state.iterations() * static_cast<std::int64_t>(size)
                                * sizeof(float));
    } catch (const std::exception& error) {
        state.SkipWithError(error.what());
    }
}

void sizes(benchmark::internal::Benchmark* benchmark) {
    for (int exponent = 0; exponent <= 28; ++exponent) {
        benchmark->Arg(std::int64_t{8} << exponent);
    }
}

BENCHMARK_CAPTURE(benchmark_reduction, NoBr, Reduction::NoBr)
    ->Apply(sizes)->UseManualTime()->Unit(benchmark::kMicrosecond);
BENCHMARK_CAPTURE(benchmark_reduction, Br, Reduction::Br)
    ->Apply(sizes)->UseManualTime()->Unit(benchmark::kMicrosecond);

}  // namespace
