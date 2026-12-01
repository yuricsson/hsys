#pragma once

#include <cuda_runtime.h>

#include "hsys/matrix.cuh"
#include "hsys/matrix_view.cuh"

namespace hsys {

/// Асинхронно запускает вычисление c = a * b в потоке stream.
/// Память не выделяет. Матрица c не должна пересекаться по памяти с a и b.
/// Бросает std::invalid_argument при несовместимых размерах.
template <typename AtomT>
void matmul_naive(MatrixView<AtomT> a, MatrixView<AtomT> b, MatrixView<AtomT> c,
                  cudaStream_t stream = nullptr);

/// Произведение матриц на устройстве. Реализация для __half находится в work4_core.
template <typename AtomT>
Matrix<AtomT> operator*(const Matrix<AtomT>& lhs, const Matrix<AtomT>& rhs);

template <>
Matrix<__half> operator*(const Matrix<__half>& lhs, const Matrix<__half>& rhs);

}  // namespace hsys
