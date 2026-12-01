#include "hsys/matmul_strategy.cuh"

#include "hsys/cuda_check.hpp"

namespace hsys {
namespace {

constexpr unsigned int kTile = 16;

std::size_t blocks_for(std::size_t size) {
    return size / kTile + (size % kTile != 0);
}

}  // namespace

template <typename AtomT>
__global__ void kernel_matmul_shmem(MatrixView<AtomT> a, MatrixView<AtomT> b,
                                    MatrixView<AtomT> c) {
    __shared__ AtomT tile_a[kTile][kTile];
    __shared__ AtomT tile_b[kTile][kTile];

    const auto x = threadIdx.x;
    const auto y = threadIdx.y;
    const auto row = static_cast<std::size_t>(blockIdx.y) * kTile + y;
    const auto col = static_cast<std::size_t>(blockIdx.x) * kTile + x;
    using Accumulator = std::conditional_t<std::is_same_v<AtomT, __half>, float, AtomT>;
    Accumulator sum{0};

    for (std::size_t base = 0; base < a.ncols(); base += kTile) {
        const auto a_col = base + x;
        const auto b_row = base + y;
        tile_a[y][x] = row < a.nrows() && a_col < a.ncols() ? a(row, a_col) : AtomT{0};
        tile_b[y][x] = b_row < b.nrows() && col < b.ncols() ? b(b_row, col) : AtomT{0};
        __syncthreads();

        #pragma unroll
        for (unsigned int p = 0; p < kTile; ++p) {
            sum += static_cast<Accumulator>(tile_a[y][p]) *
                   static_cast<Accumulator>(tile_b[p][x]);
        }

        __syncthreads();
    }

    if (row < c.nrows() && col < c.ncols()) {
        c(row, col) = static_cast<AtomT>(sum);
    }
}

template <typename AtomT>
void matmul_shmem(MatrixView<AtomT> a, MatrixView<AtomT> b, MatrixView<AtomT> c,
                  cudaStream_t stream) {
    if (a.ncols() != b.nrows() || c.nrows() != a.nrows() || c.ncols() != b.ncols()) {
        throw std::invalid_argument("matmul_shmem: incompatible matrix dimensions");
    }
    if (c.nrows() == 0 || c.ncols() == 0) {
        return;
    }

    const dim3 block(kTile, kTile);
    const dim3 grid(static_cast<unsigned int>(blocks_for(c.ncols())),
                    static_cast<unsigned int>(blocks_for(c.nrows())));
    kernel_matmul_shmem<<<grid, block, 0, stream>>>(a, b, c);
    HSYS_CUDA_CHECK(cudaGetLastError());
}

template <typename AtomT>
Matrix<AtomT> operator*(const Matrix<AtomT>& a, const Matrix<AtomT>& b) {
    return multiply(a, b, matmul_shmem<AtomT>);
}

template void matmul_shmem(MatrixView<float>, MatrixView<float>, MatrixView<float>, cudaStream_t);
template void matmul_shmem(MatrixView<double>, MatrixView<double>, MatrixView<double>, cudaStream_t);
template void matmul_shmem(MatrixView<__half>, MatrixView<__half>, MatrixView<__half>, cudaStream_t);
template Matrix<float> operator*(const Matrix<float>&, const Matrix<float>&);
template Matrix<double> operator*(const Matrix<double>&, const Matrix<double>&);

}  // namespace hsys
