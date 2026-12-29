#pragma once
// =============================================================================
//  describe_charts.hpp — rootograms, symmetry, mosaic, sky, star and sun ray
//  plots and the scatterplot matrix
// =============================================================================

#include "describe_fitpanes.hpp"

#include <string>
#include <vector>

namespace st::proc::detail {

// Options histogram_display, histogram_classes, histogram_lower and histogram_upper.
[[nodiscard]] std::vector<st::engine::OptionSpec> histogram_options();
[[nodiscard]] bool histogram_options_changed(const st::engine::ProcedureRequest& request);
// Frequencies of the values with the fitted distributions; square roots for a rootogram. The bars of a suspended
// rootogram hang from the curve of the first distribution.
[[nodiscard]] st::core::Result<st::engine::PlotSpec> frequency_histogram(const std::vector<double>& values, const std::vector<NamedDist>& dists,
                                                                         const st::engine::ProcedureRequest& request,
                                                                         const std::string& key, const std::string& x_label);

// Distances of the values at equal depth above and below the median.
[[nodiscard]] st::engine::PlotSpec symmetry_plot(const std::vector<double>& sorted, const std::string& x_label);

// Two-way table charts. Options chart_direction, chart_values, chart_decimals and sky_scale.
[[nodiscard]] std::vector<st::engine::OptionSpec> table_chart_options();
// Panes mosaic_chart and sky_chart.
[[nodiscard]] st::core::Result<bool> add_table_charts(st::engine::ProcedureOutput& out, const st::engine::ProcedureRequest& request,
                                                      const PairedCategoryData& table);

// Columns of equal length; NaN = missing.
struct GlyphData {
    std::vector<std::string> names;
    std::vector<std::vector<double>> columns;
    std::vector<std::string> labels;  // one per row
};
[[nodiscard]] st::engine::PlotSpec star_plot(const GlyphData& data, std::size_t first_row, bool sun_rays);

struct MatrixBoxes {
    bool show{false}, notch{false}, outliers{true}, mean{true}, diamond{false};
    double confidence{0.95};  // of the diamond
};
// codes: group of each row, or empty.
[[nodiscard]] st::engine::PlotSpec scatterplot_matrix(const GlyphData& data, const std::vector<std::string>& codes, const MatrixBoxes& boxes);

}  // namespace st::proc::detail
