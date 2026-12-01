#pragma once

#include <type_traits>

namespace hsys {

/// Element types supported by Data, VectorView and Vector.
template <typename T>
concept Numeric = std::is_arithmetic_v<T> && !std::is_same_v<T, bool>;

}  // namespace hsys
