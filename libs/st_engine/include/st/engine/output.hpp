#pragma once
// =============================================================================
//  st/engine/output.hpp — TableOutput, PlotSpec, SavedColumn, ProcedureOutput
// =============================================================================

#include "st/model/column.hpp"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <map>
#include <optional>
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

// An outline in data coordinates, drawn below the series: a map region, a hexagonal cell. Without rings only the
// label is drawn. A plot with shapes is drawn as outlines, points and lines, whatever its kind.
struct PlotShape {
    std::string name;                        // for the tooltip
    std::string label;                       // text at (label_x, label_y); moved aside or left out where it does not fit
    double label_x{0.0}, label_y{0.0};
    std::string fill;                        // empty: not filled
    std::string line_color{"#94A3B8"};       // empty: no outline
    double line_width{0.8};
    std::vector<std::vector<double>> rings;  // x0, y0, x1, y1, ...; closed; a ring inside another one is a hole
    std::vector<double> rays;                // separate segments: x0, y0, x1, y1, ...
    std::string ray_color{"#1E3A8A"};
    double label_dx{0.0}, label_dy{0.0};     // not both 0: the user has moved the label by this much from (label_x, label_y)
};

struct PlotLegendEntry {
    std::string label;
    std::string color;  // empty: a heading
};

// One picture of a sequence, e.g. one time slice of a map. Empty members keep what the plot itself holds, so the
// frames share the outlines. `fills`, `names` and `labels` have one entry per shape.
struct PlotFrame {
    std::string label;     // "1965"
    std::string subtitle;
    std::vector<std::string> fills, names, labels;
    std::vector<PlotSeries> series;
    std::vector<PlotLegendEntry> legend;
    std::vector<std::string> annotations;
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
    std::vector<PlotShape> shapes;
    std::vector<PlotLegendEntry> legend;  // colour key of the shapes
    double aspect{0.0};      // pixels per y unit / pixels per x unit; 0: both axes fill the plot area
    bool show_axes{true};    // plots with shapes only
    // Sequence shown with a slider and playback buttons in the application. The plot itself is a copy of frames[frame],
    // so that static exports need not know about frames.
    std::vector<PlotFrame> frames;
    std::size_t frame{0};
    std::string frame_name;  // name of the slider: "Year"
    bool frame_playback{true};  // false: slider only
    // Heatmap
    std::vector<std::vector<bool>> crossed_cells;  // [row][column]: an X instead of the number, e.g. not significant
    int cell_decimals{-1};         // of the numbers in the cells; -1: default format
    bool show_cell_values{true};
    bool show_diagonal{true};      // false: cells with equal row and column are left blank
    bool has_z_bounds{false};      // colour scale from z_min to z_max instead of the range of the matrix
    double z_min{0.0}, z_max{0.0};
    // Surface3D: the part outside these limits is drawn in another colour. The columns run evenly from x_min to x_max
    // when has_x_bounds is set, otherwise col_labels must be numbers; likewise the rows with y_min, y_max, row_labels.
    std::optional<double> region_x_lower, region_x_upper, region_y_lower, region_y_upper;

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
