#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <type_traits>

#include "hsys/numeric.hpp"

namespace hsys {

// [listing:view]
/// Non-owning view of a device array. It is passed to kernels by value.
template <Numeric AtomT>
class VectorView {
 public:
  __host__ __device__ VectorView(AtomT* data, std::size_t size) noexcept
      : data_(data), size_(size) {}

  __host__ __device__ std::size_t size() const noexcept { return size_; }

  // Elements live in device memory: dereference them in device code only.
  __host__ __device__ AtomT& operator[](std::size_t n) noexcept {
    return data_[n];
  }
  __host__ __device__ const AtomT& operator[](std::size_t n) const noexcept {
    return data_[n];
  }
  __host__ __device__ AtomT& operator()(std::size_t i) noexcept {
    return data_[i];
  }
  __host__ __device__ const AtomT& operator()(std::size_t i) const noexcept {
    return data_[i];
  }

 private:
  AtomT* data_;
  std::size_t size_;
};

static_assert(std::is_trivially_copyable_v<VectorView<float>>,
              "VectorView must be trivially copyable");
// [/listing]

}  // namespace hsys
