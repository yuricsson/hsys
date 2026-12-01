#pragma once

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace hsys {

/// Turns a CUDA Runtime API error code into a C++ exception.
inline void cuda_check(cudaError_t status, const char* expression,
                       const char* file, int line) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(file) + ":" + std::to_string(line) +
                             ": " + expression +
                             " failed: " + cudaGetErrorString(status));
  }
}

}  // namespace hsys

#define HSYS_CUDA_CHECK(expression) \
  ::hsys::cuda_check((expression), #expression, __FILE__, __LINE__)
