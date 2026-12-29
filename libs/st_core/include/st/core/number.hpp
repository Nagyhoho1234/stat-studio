#pragma once
// Text to number. std::from_chars for floating point needs macOS 26, fast_float works everywhere.

#include <fast_float/fast_float.h>

namespace st::core {

inline fast_float::from_chars_result from_chars(const char* first, const char* last, double& value) noexcept {
    return fast_float::from_chars(first, last, value);
}

}  // namespace st::core
