#pragma once

#include <cstddef>
#include <cstdio>
#include <type_traits>
#include <utility>

#include "hsys/cuda_check.hpp"

namespace hsys {

/// RAII-владелец линейного буфера в памяти устройства.
template <typename AtomT>
requires std::is_trivially_copyable_v<AtomT>
class Data {
private:
    std::size_t size_{0};
    AtomT* data_{nullptr};

    std::size_t bytes() const noexcept { return size_ * sizeof(AtomT); }

    void release() noexcept {
        if (data_ != nullptr) {
            const cudaError_t error = cudaFree(data_);
            if (error != cudaSuccess) {  // Деструктор не должен бросать исключения.
                std::fprintf(stderr, "cudaFree failed: %s\n", cudaGetErrorString(error));
            }
        }
        data_ = nullptr;
        size_ = 0;
    }

public:
    explicit Data(std::size_t size) : size_(size) {
        if (size_ > 0) {
            HSYS_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&data_), bytes()));
        }
    }

    // Делегирование гарантирует вызов деструктора, если копирование бросит исключение.
    Data(const Data& other) : Data(other.size_) {
        if (size_ > 0) {
            HSYS_CUDA_CHECK(cudaMemcpy(data_, other.data_, bytes(), cudaMemcpyDeviceToDevice));
        }
    }

    Data(Data&& other) noexcept
        : size_(std::exchange(other.size_, 0)), data_(std::exchange(other.data_, nullptr)) {}

    Data& operator=(const Data& other) {
        if (this != &other) {
            *this = Data(other);  // Строгая гарантия: сначала копия, затем замена.
        }
        return *this;
    }

    Data& operator=(Data&& other) noexcept {
        if (this != &other) {
            release();
            size_ = std::exchange(other.size_, 0);
            data_ = std::exchange(other.data_, nullptr);
        }
        return *this;
    }

    AtomT* data() noexcept { return data_; }
    const AtomT* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }

    void copy_to_host(AtomT* host_ptr) const {
        if (size_ > 0) {
            HSYS_CUDA_CHECK(cudaMemcpy(host_ptr, data_, bytes(), cudaMemcpyDeviceToHost));
        }
    }

    void copy_from_host(const AtomT* host_ptr) {
        if (size_ > 0) {
            HSYS_CUDA_CHECK(cudaMemcpy(data_, host_ptr, bytes(), cudaMemcpyHostToDevice));
        }
    }

    ~Data() { release(); }
};

}  // namespace hsys
