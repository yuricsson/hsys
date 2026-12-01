#pragma once

#include <cstdint>

namespace hsys::bench {

// n = 8, 8^2, ..., 8^8
inline constexpr std::int64_t kSizeMultiplier = 8;
inline constexpr std::int64_t kMinSize = 8;
inline constexpr std::int64_t kMaxSize = std::int64_t{1} << 24;

}  // namespace hsys::bench
