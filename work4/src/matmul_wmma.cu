#include "hsys/matmul_wmma.cuh"

#include <cstdint>
#include <mma.h>

namespace hsys {
namespace {

constexpr unsigned int tile = 16;
constexpr unsigned int warp_size = 32;
constexpr unsigned int warps_per_block = 4;

bool tiled(std::size_t m, std::size_t n, std::size_t k) {
    return m % tile == 0 && n % tile == 0 && k % tile == 0;
}

__global__ void kernel_matmul_wmma(MatrixView<__half> a, MatrixView<__half> b,
                                    MatrixView<__half> c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    namespace wmma = nvcuda::wmma;
    const auto row = (static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y) * tile;
    const auto col = static_cast<std::size_t>(blockIdx.x) * tile;
    if (row >= c.nrows()) {
        return;
    }

    wmma::fragment<wmma::matrix_a, tile, tile, tile, __half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, tile, tile, tile, __half, wmma::row_major> fb;
    wmma::fragment<wmma::accumulator, tile, tile, tile, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    for (std::size_t k = 0; k < a.ncols(); k += tile) {
        wmma::load_matrix_sync(fa, &a(row, k), static_cast<unsigned int>(a.ncols()));
        wmma::load_matrix_sync(fb, &b(k, col), static_cast<unsigned int>(b.ncols()));
        wmma::mma_sync(acc, fa, fb, acc);
    }

    // Store first to get a documented row-major layout for the FP32 fragment.
    __shared__ __align__(32) float scratch[warps_per_block][tile * tile];
    float* output_tile = scratch[threadIdx.y];
    wmma::store_matrix_sync(output_tile, acc, tile, wmma::mem_row_major);
    __syncwarp();
    for (unsigned int i = threadIdx.x; i < tile * tile; i += warp_size) {
        c(row + i / tile, col + i % tile) = __float2half_rn(output_tile[i]);
    }
#else
    asm volatile("trap;");
#endif
}

}  // namespace

bool wmma_available() {
    cudaFuncAttributes attributes{};
    const cudaError_t status = cudaFuncGetAttributes(&attributes, kernel_matmul_wmma);
    if (status == cudaErrorNoKernelImageForDevice || status == cudaErrorInvalidDeviceFunction) {
        cudaGetLastError();
        return false;
    }
    HSYS_CUDA_CHECK(status);
    return attributes.binaryVersion >= 70 &&
           (attributes.ptxVersion == 0 || attributes.ptxVersion >= 70);
}

void matmul_wmma(MatrixView<__half> a, MatrixView<__half> b, MatrixView<__half> c,
                 cudaStream_t stream) {
    if (a.ncols() != b.nrows() || c.nrows() != a.nrows() || c.ncols() != b.ncols()) {
        throw std::invalid_argument("matmul_wmma: incompatible matrix dimensions");
    }
    if (c.nrows() == 0 || c.ncols() == 0) {
        return;
    }
    if (!tiled(c.nrows(), c.ncols(), a.ncols())) {
        throw std::invalid_argument("matmul_wmma: dimensions must be multiples of 16");
    }
    const auto aligned = [](MatrixView<__half> view) {
        return view.size() == 0 || reinterpret_cast<std::uintptr_t>(&view[0]) % 32 == 0;
    };
    if (!aligned(a) || !aligned(b) || !aligned(c)) {
        throw std::invalid_argument("matmul_wmma: buffers must be 32-byte aligned");
    }
    const auto tile_rows = c.nrows() / tile;
    const dim3 block(warp_size, warps_per_block);
    const dim3 grid(static_cast<unsigned int>(c.ncols() / tile),
                    static_cast<unsigned int>((tile_rows + warps_per_block - 1) / warps_per_block));
    kernel_matmul_wmma<<<grid, block, 0, stream>>>(a, b, c);
    HSYS_CUDA_CHECK(cudaGetLastError());
}

template <>
Matrix<__half> operator*(const Matrix<__half>& a, const Matrix<__half>& b) {
    if (a.ncols() != b.nrows()) {
        throw std::invalid_argument("operator*: incompatible matrix dimensions");
    }
    const bool use_wmma = a.nrows() != 0 && b.ncols() != 0 &&
                          tiled(a.nrows(), b.ncols(), a.ncols()) && wmma_available();
    return multiply(a, b, use_wmma ? matmul_wmma : matmul_shmem<__half>);
}

}  // namespace hsys
