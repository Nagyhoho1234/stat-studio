#pragma once
// =============================================================================
//  st/io/text_encoding.hpp - decoding of imported text files to UTF-8
// =============================================================================

#include "st/core/types.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace st::io {

enum class TextEncoding : std::uint8_t {
    Auto,  // byte order mark, else UTF-8 if valid, else Windows-1250
    Utf8,
    Utf16LE,
    Utf16BE,
    Windows1250,  // Central European
    Windows1252   // Western European
};

[[nodiscard]] bool is_valid_utf8(std::string_view s) noexcept;

// Convert file bytes to UTF-8 without a byte order mark.
[[nodiscard]] st::core::Result<std::string> decode_text(std::string_view bytes,
                                                        TextEncoding encoding = TextEncoding::Auto);

// "auto", "utf-8", "utf-16", "utf-16be", "windows-1250"/"cp1250", "windows-1252"/"cp1252".
[[nodiscard]] std::optional<TextEncoding> parse_text_encoding(std::string_view name);

}  // namespace st::io
