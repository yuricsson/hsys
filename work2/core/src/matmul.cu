#include "hsys/matmul.cuh"

#include <stdexcept>

#include "hsys/cuda_check.hpp"

namespace hsys {

/// Наивное умножение: одна нить вычисляет один элемент c(row, col).
/// Разделяемая память не используется.
template <typename AtomT>
__global__ void kernel_matmul_naive(MatrixView<AtomT> a, MatrixView<AtomT> b,
                                    MatrixView<AtomT> c) {
    const std::size_t row = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    const std::size_t col = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (row >= c.nrows() || col >= c.ncols()) {
        return;
    }

    AtomT sum{0};  // Накопление в регистре, а не в глобальной памяти.
    for (std::size_t p = 0; p < a.ncols(); ++p) {
        sum += a(row, p) * b(p, col);
    }
    c(row, col) = sum;
}

namespace {

constexpr unsigned int kBlockDim = 16;

unsigned int blocks_for(std::size_t size) {
    return static_cast<unsigned int>((size + kBlockDim - 1) / kBlockDim);
}

}  // namespace

template <typename AtomT>
void matmul_naive(MatrixView<AtomT> a, MatrixView<AtomT> b, MatrixView<AtomT> c,
                  cudaStream_t stream) {
    if (a.ncols() != b.nrows() || c.nrows() != a.nrows() || c.ncols() != b.ncols()) {
        throw std::invalid_argument("matmul_naive: incompatible matrix dimensions");
    }
    if (c.size() == 0) {
        return;
    }

    const dim3 block(kBlockDim, kBlockDim);
    const dim3 grid(blocks_for(c.ncols()), blocks_for(c.nrows()));  // x - столбцы, y - строки
    kernel_matmul_naive<AtomT><<<grid, block, 0, stream>>>(a, b, c);
    HSYS_CUDA_CHECK(cudaGetLastError());
}

template void matmul_naive(MatrixView<float>, MatrixView<float>, MatrixView<float>, cudaStream_t);
template void matmul_naive(MatrixView<double>, MatrixView<double>, MatrixView<double>,
                           cudaStream_t);
}  // namespace hsys
