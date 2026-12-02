#include "hsys/matmul.cuh"

#include <stdexcept>

namespace hsys {

// [listing:operator]
template <Numeric AtomT>
Matrix<AtomT> operator*(const Matrix<AtomT>& lhs, const Matrix<AtomT>& rhs) {
  if (lhs.ncols() != rhs.nrows()) {
    throw std::invalid_argument("operator*: incompatible matrix dimensions");
  }

  Matrix<AtomT> result(lhs.nrows(), rhs.ncols());
  matmul_naive(lhs.view(), rhs.view(), result.view());
  return result;
}
// [/listing]

template Matrix<float> operator*(const Matrix<float>&, const Matrix<float>&);
template Matrix<double> operator*(const Matrix<double>&, const Matrix<double>&);

}  // namespace hsys
