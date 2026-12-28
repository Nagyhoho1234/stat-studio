#pragma once
// =============================================================================
//  st/io/tabular_io.hpp — CSV/TSV, clipboard delimited text, GeoEAS .dat,
//  and .stproj Session JSON persistence.
// =============================================================================

#include "st/core/types.hpp"
#include "st/model/datasheet.hpp"
#include "st/model/session.hpp"

#include <filesystem>
#include <string>
#include <string_view>

namespace st::io {

// Read a delimited text file (CSV, TSV, semicolon-separated).
// When delimiter == 0, auto-detects among ',', '\t', and ';'.
// Uses fast_float for numeric detection/parsing, RFC-4180 quote handling,
// blank/missing -> NaN for numeric columns, mixed values -> Text column.
[[nodiscard]] st::core::Result<st::model::Datasheet>
read_csv(const std::filesystem::path& path, char delimiter = 0);

// Write a Datasheet to a delimited text file with RFC-4180 quoting.
[[nodiscard]] st::core::Result<void>
write_csv(const st::model::Datasheet& sheet,
          const std::filesystem::path& path,
          char delimiter = ',');

// Parse delimited text in memory (e.g. clipboard paste from spreadsheets).
// When delimiter == 0, auto-detects among ',', '\t', and ';'.
[[nodiscard]] st::core::Result<st::model::Datasheet>
parse_delimited_text(std::string_view text,
                     std::string name = "Pasted",
                     char delimiter = 0);

// Read a Geostatistics Workbench / GSLIB compatible GeoEAS (.dat) file.
[[nodiscard]] st::core::Result<st::model::Datasheet>
read_geoeas(const std::filesystem::path& path);

// Write a Datasheet in GeoEAS (.dat) format using kNoDataValue for missing numerics.
[[nodiscard]] st::core::Result<void>
write_geoeas(const st::model::Datasheet& sheet,
             const std::filesystem::path& path,
             std::string_view title = {});

// Save a Session to a .stproj JSON file.
[[nodiscard]] st::core::Result<void>
save_project(const st::model::Session& session,
             const std::filesystem::path& path);

// Load a Session from a .stproj JSON file.
[[nodiscard]] st::core::Result<st::model::Session>
load_project(const std::filesystem::path& path);

}  // namespace st::io
