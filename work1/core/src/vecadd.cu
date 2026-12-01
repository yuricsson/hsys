#include <cstddef>
#include <stdexcept>

#include "hsys/vecadd.cuh"

namespace hsys {
namespace {

constexpr unsigned int kBlockSize = 256;

// [listing:kernel]
/// c[i] = a[i] + b[i], one thread per element, one-dimensional grid.
template <Numeric AtomT>
__global__ void kernel_vecadd(VectorView<AtomT> a, VectorView<AtomT> b,
                              VectorView<AtomT> c) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < c.size()) {
    c[i] = a[i] + b[i];
  }
}
// [/listing]

}  // namespace

// [listing:operator]
template <Numeric AtomT>
void add(const Vector<AtomT>& lhs, const Vector<AtomT>& rhs,
         Vector<AtomT>& result) {
  const std::size_t n = lhs.size();
  if (rhs.size() != n || result.size() != n) {
    throw std::invalid_argument("hsys::add: vector sizes must match");
  }
  if (n == 0) {
    return;  // a grid with zero blocks is an invalid configuration
  }

  const auto grid_size =
      static_cast<unsigned int>((n + kBlockSize - 1) / kBlockSize);
  kernel_vecadd<AtomT>
      <<<grid_size, kBlockSize>>>(lhs.view(), rhs.view(), result.view());
  HSYS_CUDA_CHECK(cudaGetLastError());
}

template <Numeric AtomT>
Vector<AtomT> operator+(const Vector<AtomT>& lhs, const Vector<AtomT>& rhs) {
  if (lhs.size() != rhs.size()) {
    throw std::invalid_argument("hsys::operator+: vector sizes must match");
  }
  Vector<AtomT> result(lhs.size());
  add(lhs, rhs, result);
  return result;
}
// [/listing]

#define HSYS_INSTANTIATE_VECADD(T)                                      \
  template void add<T>(const Vector<T>&, const Vector<T>&, Vector<T>&); \
  template Vector<T> operator+ <T>(const Vector<T>&, const Vector<T>&);

HSYS_INSTANTIATE_VECADD(float)
HSYS_INSTANTIATE_VECADD(double)
HSYS_INSTANTIATE_VECADD(int)

#undef HSYS_INSTANTIATE_VECADD

}  // namespace hsys
