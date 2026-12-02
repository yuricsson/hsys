#pragma once

#include <cstddef>
#include <memory>
#include <utility>

#include "hsys/data.cuh"
#include "hsys/matrix_view.cuh"

namespace hsys {

// [listing:matrix]
/// Фасад: разделяемые данные (Data) и собственное представление (MatrixView).
/// Копия матрицы ссылается на те же данные, что и оригинал.
template <Numeric AtomT>
class Matrix {
 private:
  // Порядок объявления важен: view_ инициализируется указателем из data_.
  std::shared_ptr<Data<AtomT>> data_;
  MatrixView<AtomT> view_;

 public:
  Matrix(std::size_t nrows, std::size_t ncols)
      : data_(std::make_shared<Data<AtomT>>(nrows * ncols)),
        view_(data_->data(), nrows, ncols) {}

  Matrix(const Matrix&) = default;
  Matrix& operator=(const Matrix&) = default;

  // Перемещённая матрица не должна хранить представление чужой памяти.
  Matrix(Matrix&& other) noexcept
      : data_(std::move(other.data_)),
        view_(std::exchange(other.view_, MatrixView<AtomT>(nullptr, 0, 0))) {}

  Matrix& operator=(Matrix&& other) noexcept {
    if (this != &other) {
      data_ = std::move(other.data_);
      view_ = std::exchange(other.view_, MatrixView<AtomT>(nullptr, 0, 0));
    }
    return *this;
  }

  ~Matrix() = default;

  std::size_t size() const noexcept { return view_.size(); }
  std::size_t nrows() const noexcept { return view_.nrows(); }
  std::size_t ncols() const noexcept { return view_.ncols(); }

  // Предусловие для data(): матрица не была перемещена.
  Data<AtomT>& data() noexcept { return *data_; }
  const Data<AtomT>& data() const noexcept { return *data_; }

  MatrixView<AtomT>& view() noexcept { return view_; }
  const MatrixView<AtomT>& view() const noexcept { return view_; }
};
// [/listing]

}  // namespace hsys
