#pragma once

#include "hsys/vector.cuh"

namespace hsys {

/// Launches kernel_vecadd: result = lhs + rhs. No memory is allocated.
/// The launch is asynchronous with respect to the host.
/// Throws std::invalid_argument if the sizes differ.
template <Numeric AtomT>
void add(const Vector<AtomT>& lhs, const Vector<AtomT>& rhs,
         Vector<AtomT>& result);

/// Returns lhs + rhs in a newly allocated vector.
/// Throws std::invalid_argument if the sizes differ.
template <Numeric AtomT>
Vector<AtomT> operator+(const Vector<AtomT>& lhs, const Vector<AtomT>& rhs);

}  // namespace hsys
