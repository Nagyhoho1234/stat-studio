#pragma once
// =============================================================================
//  st/io/html_publish.hpp — Self-contained HTML5 + inline SVG report export
// =============================================================================

#include "st/core/types.hpp"
#include "st/engine/output.hpp"

#include <filesystem>
#include <string>
#include <vector>

namespace st::io {

// Render a single PlotSpec to a standalone inline SVG element.
[[nodiscard]] std::string
render_plot_svg(const st::engine::PlotSpec& spec,
                int width = 760,
                int height = 420);

// Export a ProcedureOutput as a self-contained HTML5 document with styled tables,
// KPI scalars, summary text, warnings, and crisp inline SVG plots.
[[nodiscard]] std::string
export_output_html(const st::engine::ProcedureOutput& out,
                   const std::string& title = {});

// Write export_output_html(out, title) to a file on disk.
[[nodiscard]] st::core::Result<void>
write_output_html(const st::engine::ProcedureOutput& out,
                  const std::filesystem::path& path,
                  const std::string& title = {});

// Export a sequence of ProcedureOutputs as a single multi-section HTML5 report
// with a table of contents.
[[nodiscard]] std::string
export_session_html(const std::vector<st::engine::ProcedureOutput>& outputs,
                    const std::string& session_name = "StatStudio Report");

}  // namespace st::io
