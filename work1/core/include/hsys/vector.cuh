#pragma once

#include <cstddef>
#include <memory>
#include <utility>

#include "hsys/data.cuh"
#include "hsys/vector_view.cuh"

namespace hsys {

// [listing:vector]
/// Facade over Data (aggregation) and VectorView (composition).
/// Copies of a Vector share the same device array.
template <Numeric AtomT>
class Vector {
 public:
  explicit Vector(std::size_t size)
      : data_(std::make_shared<Data<AtomT>>(size)),
        view_(data_->data(), data_->size()) {}

  Vector(const Vector&) = default;
  Vector& operator=(const Vector&) = default;

  // A moved-from vector must not keep a view of memory it no longer owns.
  Vector(Vector&& other) noexcept
      : data_(std::move(other.data_)),
        view_(std::exchange(other.view_, VectorView<AtomT>(nullptr, 0))) {}

  Vector& operator=(Vector&& other) noexcept {
    if (this != &other) {
      data_ = std::move(other.data_);
      view_ = std::exchange(other.view_, VectorView<AtomT>(nullptr, 0));
    }
    return *this;
  }

  ~Vector() = default;

  std::size_t size() const noexcept { return view_.size(); }

  // Precondition for data(): the vector has not been moved from.
  Data<AtomT>& data() noexcept { return *data_; }
  const Data<AtomT>& data() const noexcept { return *data_; }

  VectorView<AtomT>& view() noexcept { return view_; }
  const VectorView<AtomT>& view() const noexcept { return view_; }

 private:
  std::shared_ptr<Data<AtomT>> data_;
  VectorView<AtomT> view_;
};
// [/listing]

}  // namespace hsys
