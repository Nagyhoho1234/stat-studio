#pragma once
// =============================================================================
//  file_util.hpp - whole-file reads and atomic writes (internal to st_io)
// =============================================================================

#include "st/core/types.hpp"

#include <filesystem>
#include <string>
#include <string_view>

namespace st::io::detail {

// UTF-8 text of a path; path.string() would use the ANSI code page on Windows
// and throw for characters outside it.
[[nodiscard]] std::string path_to_utf8(const std::filesystem::path& path);

[[nodiscard]] st::core::Result<std::string> read_entire_file(const std::filesystem::path& path);

// Write to a temporary file in the same folder, flush it to disk, then replace
// the target. On any failure the previous file is left untouched.
[[nodiscard]] st::core::Result<void> write_file_atomic(const std::filesystem::path& path,
                                                       std::string_view content);

}  // namespace st::io::detail
