#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <type_traits>

#include "hsys/numeric.hpp"

namespace hsys {

// [listing:matrix_view]
/// Невладеющее представление матрицы в памяти устройства (row-major).
template <Numeric AtomT>
class MatrixView {
 private:
  AtomT* data_;
  std::size_t nrows_;
  std::size_t ncols_;

 public:
  __host__ __device__ MatrixView(AtomT* data, std::size_t nrows,
                                 std::size_t ncols) noexcept
      : data_(data), nrows_(nrows), ncols_(ncols) {}

  __host__ __device__ std::size_t size() const noexcept {
    return nrows_ * ncols_;
  }
  __host__ __device__ std::size_t nrows() const noexcept { return nrows_; }
  __host__ __device__ std::size_t ncols() const noexcept { return ncols_; }

  __host__ __device__ AtomT& operator[](std::size_t n) noexcept {
    return data_[n];
  }
  __host__ __device__ const AtomT& operator[](std::size_t n) const noexcept {
    return data_[n];
  }

  __host__ __device__ AtomT& operator()(std::size_t i, std::size_t j) noexcept {
    return data_[i * ncols_ + j];
  }
  __host__ __device__ const AtomT& operator()(std::size_t i,
                                              std::size_t j) const noexcept {
    return data_[i * ncols_ + j];
  }
};

static_assert(std::is_trivially_copyable_v<MatrixView<float>>,
              "MatrixView must be trivially copyable");
// [/listing]

}  // namespace hsys
