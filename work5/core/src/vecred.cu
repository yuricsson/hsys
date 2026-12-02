#include "hsys/vecred.cuh"

#include <algorithm>

#include "hsys/cuda_check.cuh"

namespace hsys::work5 {
namespace {

constexpr unsigned block_size = 256;
constexpr unsigned warp_size = 32;
constexpr unsigned warps_per_block = block_size / warp_size;
constexpr std::size_t max_blocks = 1024;
static_assert(block_size % warp_size == 0 && warps_per_block <= warp_size);

__device__ float thread_sum(VectorView<float> vector) {
    const auto stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
    const auto start = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    float sum = 0.0f;
    for (auto index = start; index < vector.size; index += stride) {
        sum += vector.data[index];
    }
    return sum;
}

__global__ void kernel_vecred_nobr(VectorView<float> vector, float* result) {
    __shared__ float partial[block_size];
    const unsigned tid = threadIdx.x;
    partial[tid] = thread_sum(vector);
    __syncthreads();

    for (unsigned offset = block_size / 2; offset > 1; offset /= 2) {
        if (tid < offset) {
            partial[tid] += partial[tid + offset];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(result, partial[0] + partial[1]);
    }
}

template <unsigned Width>
__device__ float warp_sum(float sum) {
    for (unsigned offset = Width / 2; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset, Width);
    }
    return sum;
}

__global__ void kernel_vecred_br(VectorView<float> vector, float* result) {
    __shared__ float partial[warps_per_block];
    const unsigned lane = threadIdx.x % warp_size;
    const unsigned warp = threadIdx.x / warp_size;
    float sum = warp_sum<warp_size>(thread_sum(vector));
    if (lane == 0) {
        partial[warp] = sum;
    }
    __syncthreads();

    if (warp == 0) {
        sum = lane < warps_per_block ? partial[lane] : 0.0f;
        sum = warp_sum<warps_per_block>(sum);
        if (lane == 0) {
            atomicAdd(result, sum);
        }
    }
}

}  // namespace

void launch_vecred(Reduction method, VectorView<float> vector, float* device_result,
                   cudaStream_t stream) {
    if (vector.size == 0) {
        return;
    }
    const auto blocks = std::min(1 + (vector.size - 1) / block_size, max_blocks);
    if (method == Reduction::Br) {
        kernel_vecred_br<<<static_cast<unsigned>(blocks), block_size, 0, stream>>>(
            vector, device_result);
    } else {
        kernel_vecred_nobr<<<static_cast<unsigned>(blocks), block_size, 0, stream>>>(
            vector, device_result);
    }
    HSYS_CUDA_CHECK(cudaGetLastError());
}

}  // namespace hsys::work5
