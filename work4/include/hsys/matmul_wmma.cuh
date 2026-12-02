#pragma once

#include "hsys/matmul_strategy.cuh"

namespace hsys {

bool wmma_available();

// Requires compact matrices with all dimensions divisible by 16,
// 32-byte-aligned buffers, and a compiled Tensor Core target.
void matmul_wmma(MatrixView<__half> a, MatrixView<__half> b, MatrixView<__half> c,
                 cudaStream_t stream = nullptr);

template <>
Matrix<__half> operator*(const Matrix<__half>& a, const Matrix<__half>& b);

}  // namespace hsys
