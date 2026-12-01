#pragma once

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace hsys {

/// Преобразует код ошибки CUDA Runtime в исключение.
inline void check_cuda(cudaError_t error, const char* expr, const char* file, int line) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + ": " + expr +
                                 " failed: " + cudaGetErrorString(error));
    }
}

}  // namespace hsys

#define HSYS_CUDA_CHECK(expr) ::hsys::check_cuda((expr), #expr, __FILE__, __LINE__)
