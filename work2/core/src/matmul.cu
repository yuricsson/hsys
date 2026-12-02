#include <stdexcept>

#include "hsys/cuda_check.cuh"
#include "hsys/matmul.cuh"

namespace hsys {

// [listing:kernel]
/// Наивное умножение: одна нить вычисляет один элемент c(row, col).
/// Разделяемая память не используется.
template <Numeric AtomT>
__global__ void kernel_matmul_naive(MatrixView<AtomT> a, MatrixView<AtomT> b,
                                    MatrixView<AtomT> c) {
  const std::size_t row =
      static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
  const std::size_t col =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

  if (row >= c.nrows() || col >= c.ncols()) {
    return;
  }

  AtomT sum{0};  // Накопление в регистре, а не в глобальной памяти.
  for (std::size_t p = 0; p < a.ncols(); ++p) {
    sum += a(row, p) * b(p, col);
  }
  c(row, col) = sum;
}
// [/listing]

namespace {

constexpr unsigned int kBlockDim = 16;

unsigned int blocks_for(std::size_t size) {
  return static_cast<unsigned int>((size + kBlockDim - 1) / kBlockDim);
}

}  // namespace

// [listing:operator]
template <Numeric AtomT>
void matmul_naive(MatrixView<AtomT> a, MatrixView<AtomT> b, MatrixView<AtomT> c,
                  cudaStream_t stream) {
  if (a.ncols() != b.nrows() || c.nrows() != a.nrows() ||
      c.ncols() != b.ncols()) {
    throw std::invalid_argument("matmul_naive: incompatible matrix dimensions");
  }
  if (c.size() == 0) {
    return;
  }

  const dim3 block(kBlockDim, kBlockDim);
  // Ось x сетки соответствует столбцам, ось y - строкам.
  const dim3 grid(blocks_for(c.ncols()), blocks_for(c.nrows()));
  kernel_matmul_naive<AtomT><<<grid, block, 0, stream>>>(a, b, c);
  HSYS_CUDA_CHECK(cudaGetLastError());
}

template <Numeric AtomT>
Matrix<AtomT> operator*(const Matrix<AtomT>& lhs, const Matrix<AtomT>& rhs) {
  if (lhs.ncols() != rhs.nrows()) {
    throw std::invalid_argument("operator*: incompatible matrix dimensions");
  }

  Matrix<AtomT> result(lhs.nrows(), rhs.ncols());
  matmul_naive(lhs.view(), rhs.view(), result.view());
  return result;
}
// [/listing]

template void matmul_naive(MatrixView<float>, MatrixView<float>,
                           MatrixView<float>, cudaStream_t);
template void matmul_naive(MatrixView<double>, MatrixView<double>,
                           MatrixView<double>, cudaStream_t);
template Matrix<float> operator*(const Matrix<float>&, const Matrix<float>&);
template Matrix<double> operator*(const Matrix<double>&, const Matrix<double>&);

}  // namespace hsys
