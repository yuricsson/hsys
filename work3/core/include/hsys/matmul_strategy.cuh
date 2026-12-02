#pragma once

#include <stdexcept>

#include "hsys/matmul.cuh"

namespace hsys {

// Both strategies launch into an already allocated, non-aliasing output.
template <Numeric AtomT>
using MatmulStrategy = void (*)(MatrixView<AtomT>, MatrixView<AtomT>,
                                MatrixView<AtomT>, cudaStream_t);

template <Numeric AtomT>
void matmul_shmem(MatrixView<AtomT> a, MatrixView<AtomT> b, MatrixView<AtomT> c,
                  cudaStream_t stream = nullptr);

template <Numeric AtomT>
Matrix<AtomT> multiply(const Matrix<AtomT>& a, const Matrix<AtomT>& b,
                       MatmulStrategy<AtomT> strategy) {
    if (a.ncols() != b.nrows()) {
        throw std::invalid_argument("operator*: incompatible matrix dimensions");
    }

    Matrix<AtomT> c(a.nrows(), b.ncols());
    strategy(a.view(), b.view(), c.view(), nullptr);
    return c;
}

}  // namespace hsys
