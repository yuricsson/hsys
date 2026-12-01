#pragma once

#include <cuda_runtime.h>

#include <cstddef>

namespace hsys::work5 {

// Представление не владеет данными. Указатель должен быть доступен на GPU.
template <typename T>
struct VectorView {
    const T* data;
    std::size_t size;
};

enum class Reduction { NoBr, Br };

// Асинхронно прибавляет сумму вектора к *device_result.
// Для вычисления суммы обнулите результат в том же потоке перед запуском.
void launch_vecred(Reduction method, VectorView<float> vector, float* device_result,
                   cudaStream_t stream = nullptr);

}  // namespace hsys::work5
