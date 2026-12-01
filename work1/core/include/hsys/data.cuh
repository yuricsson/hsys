#pragma once

#include <cstddef>
#include <utility>

#include "hsys/cuda_check.cuh"
#include "hsys/numeric.hpp"

namespace hsys {

// [listing:data]
/// Owner of a dynamically allocated array in device global memory (RAII).
template <Numeric AtomT>
class Data {
 public:
  explicit Data(std::size_t size) : size_(size) {
    if (size_ > 0) {
      void* memory = nullptr;
      HSYS_CUDA_CHECK(cudaMalloc(&memory, bytes()));
      data_ = static_cast<AtomT*>(memory);
    }
  }

  /// Deep copy. The delegated constructor has already completed, so the
  /// destructor releases the memory if cudaMemcpy throws.
  Data(const Data& other) : Data(other.size_) {
    if (size_ > 0) {
      HSYS_CUDA_CHECK(
          cudaMemcpy(data_, other.data_, bytes(), cudaMemcpyDeviceToDevice));
    }
  }

  Data(Data&& other) noexcept
      : size_(std::exchange(other.size_, 0)),
        data_(std::exchange(other.data_, nullptr)) {}

  /// Copy-and-swap: *this stays intact if the copy fails.
  Data& operator=(const Data& other) {
    if (this != &other) {
      Data copy(other);
      swap(copy);
    }
    return *this;
  }

  /// The previous array is released when `moved` goes out of scope.
  Data& operator=(Data&& other) noexcept {
    Data moved(std::move(other));
    swap(moved);
    return *this;
  }

  ~Data() {
    if (data_ != nullptr) {
      // A destructor must not throw, so the status is ignored.
      static_cast<void>(cudaFree(data_));
    }
  }

  AtomT* data() noexcept { return data_; }
  const AtomT* data() const noexcept { return data_; }
  std::size_t size() const noexcept { return size_; }

  /// Copies size() elements from the device to host_ptr.
  void copy_to_host(AtomT* host_ptr) const {
    if (size_ > 0) {
      HSYS_CUDA_CHECK(
          cudaMemcpy(host_ptr, data_, bytes(), cudaMemcpyDeviceToHost));
    }
  }

  /// Copies size() elements from host_ptr to the device.
  void copy_from_host(const AtomT* host_ptr) {
    if (size_ > 0) {
      HSYS_CUDA_CHECK(
          cudaMemcpy(data_, host_ptr, bytes(), cudaMemcpyHostToDevice));
    }
  }

 private:
  std::size_t bytes() const noexcept { return size_ * sizeof(AtomT); }

  void swap(Data& other) noexcept {
    std::swap(size_, other.size_);
    std::swap(data_, other.data_);
  }

  std::size_t size_{0};
  AtomT* data_{nullptr};
};
// [/listing]

}  // namespace hsys
