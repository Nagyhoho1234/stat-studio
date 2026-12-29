#pragma once
// =============================================================================
//  st/engine/output.hpp — TableOutput, PlotSpec, SavedColumn, ProcedureOutput
// =============================================================================

#include "st/model/column.hpp"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <map>
#include <string>
#include <variant>
#include <vector>

namespace st::engine {

using CellValue = std::variant<std::monostate, double, int64_t, std::string, bool>;

struct TableOutput {
    std::string key;
    std::string title;
    std::vector<std::string> headers;
    std::vector<std::vector<CellValue>> rows;
    std::vector<std::string> footnotes;
    std::string summary_text;

    [[nodiscard]] nlohmann::json to_json() const;
    [[nodiscard]] std::string to_plain_text(int sig_digits = 6) const;
};

enum class PlotKind : uint8_t {
    Scatter,
    Line,
    Bar,
    Histogram,
    BoxWhisker,
    Violin,
    ProbabilityPlot,
    QuantilePlot,
    ControlChart,
    Pareto,
    Heatmap,
    Contour,
    Surface3D,
    DensityTrace,
    SymmetryPlot,
    Dendrogram,
    Pie,
    Polar,
    Radar,
    Ternary,
    Candlestick,
    Waterfall,
    Bubble,
    ParallelCoords,
    ErrorBar,
    MultiPanel,
    GeoMap,
    Diagram
};

struct PlotSeries {
    std::string name;
    PlotKind kind{PlotKind::Scatter};
    std::vector<double> x;
    std::vector<double> y;
    std::vector<double> z;
    std::vector<double> size;
    std::vector<double> lower;  // error bar / box Q1 / whisker low / LCL
    std::vector<double> upper;  // error bar / box Q3 / whisker high / UCL
    std::vector<double> extra;  // box median / high-low-close
    std::vector<std::string> labels;
    std::vector<size_t> row_indices;
    std::string color;
    std::string line_style{"solid"};  // "solid", "dash", "dot"
    double line_width{2.0};
    double marker_size{5.0};
    bool show_markers{true};
    bool show_line{false};
    bool stacked{false};        // bars / areas stack on the preceding stacked series
};

struct ReferenceLine {
    bool horizontal{true};
    double value{0.0};
    std::string label;
    std::string color{"#DC2626"};
    std::string style{"dash"};
};

struct PlotSpec {
    std::string key;
    std::string title;
    std::string subtitle;
    PlotKind kind{PlotKind::Scatter};
    std::string x_label;
    std::string y_label;
    std::string z_label;
    std::vector<PlotSeries> series;
    std::vector<ReferenceLine> ref_lines;
    // Matrix data for Heatmap / Contour / Surface3D
    std::vector<std::vector<double>> matrix;
    std::vector<std::string> row_labels;
    std::vector<std::string> col_labels;
    // Optional explicit axis bounds
    bool has_x_bounds{false};
    double x_min{0.0}, x_max{0.0};
    bool has_y_bounds{false};
    double y_min{0.0}, y_max{0.0};
    double jitter_x{0.0};
    double jitter_y{0.0};
    bool show_legend{true};
    std::vector<std::string> annotations;

    [[nodiscard]] nlohmann::json to_json() const;
    static PlotSpec from_json(const nlohmann::json& j);
};

struct SavedColumn {
    std::string key;
    st::model::Column column;
};

// A finished picture, e.g. a plot written by a user script. The bytes are untrusted: decode them
// with an image library, and embed SVG only as an <img> data URI, never as inline markup.
struct ImageOutput {
    std::string key;
    std::string title;
    std::string mime;  // "image/png" or "image/svg+xml"
    std::string bytes;
};

struct ProcedureOutput {
    std::string procedure_id;
    std::string title;
    std::string analysis_summary;
    std::vector<TableOutput> tables;
    std::vector<PlotSpec> plots;
    std::vector<ImageOutput> images;
    std::vector<SavedColumn> saveable_columns;
    std::vector<std::string> warnings;
    std::map<std::string, double> scalars;  // Key headline metrics for Dashboard / alerts / tests
    std::string alert_status{"ok"};         // "ok", "warning", "alert"

    [[nodiscard]] const TableOutput* find_table(std::string_view key) const noexcept;
    [[nodiscard]] const PlotSpec* find_plot(std::string_view key) const noexcept;
    [[nodiscard]] nlohmann::json to_json() const;
};

}  // namespace st::engine
