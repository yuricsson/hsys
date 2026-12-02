#pragma once

#include <cuda_runtime.h>

#include "hsys/matrix.cuh"
#include "hsys/matrix_view.cuh"

namespace hsys {

/// Асинхронно запускает вычисление c = a * b в потоке stream.
/// Память не выделяет. Матрица c не должна пересекаться по памяти с a и b.
/// Бросает std::invalid_argument при несовместимых размерах.
template <Numeric AtomT>
void matmul_naive(MatrixView<AtomT> a, MatrixView<AtomT> b, MatrixView<AtomT> c,
                  cudaStream_t stream = nullptr);

/// Произведение матриц на устройстве. Определено для float и double.
template <Numeric AtomT>
Matrix<AtomT> operator*(const Matrix<AtomT>& lhs, const Matrix<AtomT>& rhs);

}  // namespace hsys
