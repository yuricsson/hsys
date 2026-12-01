#pragma once

#include <stdexcept>

#include "hsys/matmul.cuh"

namespace hsys {

// Both strategies launch into an already allocated, non-aliasing output.
template <typename AtomT>
using MatmulStrategy = void (*)(MatrixView<AtomT>, MatrixView<AtomT>,
                                MatrixView<AtomT>, cudaStream_t);

template <typename AtomT>
void matmul_shmem(MatrixView<AtomT> a, MatrixView<AtomT> b, MatrixView<AtomT> c,
                  cudaStream_t stream = nullptr);

template <typename AtomT>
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
