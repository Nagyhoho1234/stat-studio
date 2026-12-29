#pragma once
// =============================================================================
//  st/gw_bridge/gw_bridge.hpp — Geostatistics Workbench (.gwcol / .gwproj v1)
//  fusion bridge for StatStudio.
// =============================================================================

#include "st/core/types.hpp"
#include "st/model/datasheet.hpp"

#include <cstddef>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace st::gw_bridge {

inline constexpr std::string_view kGwcolMagic{"GWCOL\x00\x01\x00", 8};
inline constexpr std::string_view kGwprojFormat = "gwproj";
inline constexpr int kGwprojFormatVersion = 1;

struct GwprojSummary {
    std::string name;
    int version{0};
    std::string app;
    std::size_t dataset_count{0};
    std::size_t total_objects{0};
};

// Binary .gwcol v1 codec (column-major IEEE-754 f64le, NaN = missing).
[[nodiscard]] st::core::Result<st::model::Datasheet> read_gwcol(const std::filesystem::path& path);
[[nodiscard]] st::core::Result<void> write_gwcol(const st::model::Datasheet& sheet,
                                                 const std::filesystem::path& path);

// .gwproj v1 directory inspection, dataset import, and single-datasheet export.
// Note: .gwcol only stores numeric (f64le) columns; non-numeric columns are skipped on export.
[[nodiscard]] st::core::Result<std::vector<st::model::Datasheet>> import_gwproj_datasets(
    const std::filesystem::path& gwproj_dir);

// Refuses an existing project unless StatStudio wrote it and it holds only this datasheet.
[[nodiscard]] st::core::Result<void> export_datasheet_to_gwproj(
    const st::model::Datasheet& sheet,
    const std::filesystem::path& gwproj_dir,
    const std::string& project_name = {});

// Names of the columns an export leaves out (text and date columns), for a message to the user.
[[nodiscard]] std::vector<std::string> gwproj_skipped_columns(const st::model::Datasheet& sheet);

[[nodiscard]] st::core::Result<GwprojSummary> inspect_gwproj(
    const std::filesystem::path& gwproj_dir);

}  // namespace st::gw_bridge
