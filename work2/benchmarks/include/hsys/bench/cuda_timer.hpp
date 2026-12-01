#pragma once

#include <cuda_runtime.h>

#include "hsys/cuda_check.hpp"

namespace hsys::bench {

/// RAII-обёртка над cudaEvent_t.
class CudaEvent {
private:
    cudaEvent_t event_{nullptr};

public:
    CudaEvent() { HSYS_CUDA_CHECK(cudaEventCreate(&event_)); }
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;
    ~CudaEvent() { cudaEventDestroy(event_); }

    cudaEvent_t get() const noexcept { return event_; }
};

/// Измеряет время выполнения операций устройства между start() и stop().
class CudaTimer {
private:
    CudaEvent start_;
    CudaEvent stop_;

public:
    void start() { HSYS_CUDA_CHECK(cudaEventRecord(start_.get())); }

    /// Дожидается завершения операций и возвращает интервал в секундах.
    double stop() {
        HSYS_CUDA_CHECK(cudaEventRecord(stop_.get()));
        HSYS_CUDA_CHECK(cudaEventSynchronize(stop_.get()));
        float milliseconds = 0.0F;
        HSYS_CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start_.get(), stop_.get()));
        return static_cast<double>(milliseconds) * 1e-3;
    }
};

}  // namespace hsys::bench
