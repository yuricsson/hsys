#pragma once

#include "hsys/cuda_check.cuh"

namespace hsys::bench {

/// Measures device time between start() and stop() with CUDA events.
class CudaTimer {
 public:
  CudaTimer() {
    HSYS_CUDA_CHECK(cudaEventCreate(&start_));
    const cudaError_t status = cudaEventCreate(&stop_);
    if (status != cudaSuccess) {
      static_cast<void>(cudaEventDestroy(start_));
      HSYS_CUDA_CHECK(status);
    }
  }

  CudaTimer(const CudaTimer&) = delete;
  CudaTimer& operator=(const CudaTimer&) = delete;

  ~CudaTimer() {
    static_cast<void>(cudaEventDestroy(start_));
    static_cast<void>(cudaEventDestroy(stop_));
  }

  void start() { HSYS_CUDA_CHECK(cudaEventRecord(start_)); }

  /// Waits for the device and returns the elapsed time in seconds.
  double stop() {
    HSYS_CUDA_CHECK(cudaEventRecord(stop_));
    HSYS_CUDA_CHECK(cudaEventSynchronize(stop_));
    float milliseconds = 0.0F;
    HSYS_CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start_, stop_));
    return static_cast<double>(milliseconds) * 1e-3;
  }

 private:
  cudaEvent_t start_{};
  cudaEvent_t stop_{};
};

}  // namespace hsys::bench
