#include "st/engine/output.hpp"
#include "st/model/json_util.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace st::engine {

namespace {
nlohmann::json cell_to_json(const CellValue& c) {
    return std::visit([](const auto& v) -> nlohmann::json {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, std::monostate>) return nullptr;
        else if constexpr (std::is_same_v<T, double>) {
            if (!std::isfinite(v)) return nullptr;
            return v;
        } else {
            return v;
        }
    }, c);
}

std::string cell_to_string(const CellValue& c, int sig_digits) {
    return std::visit([sig_digits](const auto& v) -> std::string {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, std::monostate>) {
            return "";
        } else if constexpr (std::is_same_v<T, double>) {
            if (std::isnan(v)) return "NA";
            if (std::isinf(v)) return v > 0.0 ? "Infinity" : "-Infinity";
            std::ostringstream oss;
            oss << std::setprecision(sig_digits) << v;
            return oss.str();
        } else if constexpr (std::is_same_v<T, int64_t>) {
            return std::to_string(v);
        } else if constexpr (std::is_same_v<T, bool>) {
            return v ? "true" : "false";
        } else {
            return v;
        }
    }, c);
}

nlohmann::json vec_double_to_json(const std::vector<double>& vec) {
    nlohmann::json arr = nlohmann::json::array();
    for (double v : vec) {
        if (std::isfinite(v)) arr.push_back(v);
        else arr.push_back(nullptr);
    }
    return arr;
}

std::vector<double> json_to_vec_double(const nlohmann::json& j) {
    std::vector<double> out;
    if (!j.is_array()) return out;
    out.reserve(j.size());
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (const auto& el : j) out.push_back(el.is_number() ? el.get<double>() : nan);
    return out;
}
}  // namespace

nlohmann::json TableOutput::to_json() const {
    nlohmann::json rows_j = nlohmann::json::array();
    for (const auto& r : rows) {
        nlohmann::json rj = nlohmann::json::array();
        for (const auto& cell : r) rj.push_back(cell_to_json(cell));
        rows_j.push_back(std::move(rj));
    }
    return nlohmann::json{
        {"key", key},
        {"title", title},
        {"headers", headers},
        {"rows", std::move(rows_j)},
        {"footnotes", footnotes},
        {"summary_text", summary_text}
    };
}

std::string TableOutput::to_plain_text(int sig_digits) const {
    std::ostringstream oss;
    oss << title << "\n";
    if (!summary_text.empty()) {
        oss << summary_text << "\n";
    }
    const std::size_t ncols = headers.size();
    if (ncols == 0 && rows.empty()) return oss.str();

    std::vector<std::size_t> widths(ncols, 0);
    for (std::size_t c = 0; c < ncols; ++c) widths[c] = headers[c].size();
    std::vector<std::vector<std::string>> rendered;
    rendered.reserve(rows.size());
    for (const auto& r : rows) {
        std::vector<std::string> line;
        line.reserve(r.size());
        for (std::size_t c = 0; c < r.size(); ++c) {
            std::string s = cell_to_string(r[c], sig_digits);
            if (c < widths.size()) widths[c] = std::max(widths[c], s.size());
            line.push_back(std::move(s));
        }
        rendered.push_back(std::move(line));
    }
    for (std::size_t c = 0; c < ncols; ++c) {
        if (c) oss << " | ";
        oss << std::left << std::setw(static_cast<int>(widths[c])) << headers[c];
    }
    if (ncols) oss << "\n";
    for (std::size_t c = 0; c < ncols; ++c) {
        if (c) oss << "-+-";
        oss << std::string(widths[c], '-');
    }
    if (ncols) oss << "\n";
    for (const auto& line : rendered) {
        for (std::size_t c = 0; c < line.size(); ++c) {
            if (c) oss << " | ";
            const std::size_t w = (c < widths.size()) ? widths[c] : line[c].size();
            oss << std::left << std::setw(static_cast<int>(w)) << line[c];
        }
        oss << "\n";
    }
    for (const auto& fn : footnotes) oss << "* " << fn << "\n";
    return oss.str();
}

nlohmann::json PlotSpec::to_json() const {
    nlohmann::json series_j = nlohmann::json::array();
    for (const auto& s : series) {
        series_j.push_back({
            {"name", s.name},
            {"kind", static_cast<int>(s.kind)},
            {"x", vec_double_to_json(s.x)},
            {"y", vec_double_to_json(s.y)},
            {"z", vec_double_to_json(s.z)},
            {"size", vec_double_to_json(s.size)},
            {"lower", vec_double_to_json(s.lower)},
            {"upper", vec_double_to_json(s.upper)},
            {"extra", vec_double_to_json(s.extra)},
            {"labels", s.labels},
            {"row_indices", s.row_indices},
            {"color", s.color},
            {"line_style", s.line_style},
            {"line_width", s.line_width},
            {"marker_size", s.marker_size},
            {"show_markers", s.show_markers},
            {"show_line", s.show_line},
            {"stacked", s.stacked}
        });
    }
    nlohmann::json refs_j = nlohmann::json::array();
    for (const auto& rl : ref_lines) {
        refs_j.push_back({
            {"horizontal", rl.horizontal},
            {"value", rl.value},
            {"label", rl.label},
            {"color", rl.color},
            {"style", rl.style}
        });
    }
    nlohmann::json mat_j = nlohmann::json::array();
    for (const auto& row : matrix) mat_j.push_back(vec_double_to_json(row));
    return nlohmann::json{
        {"key", key},
        {"title", title},
        {"subtitle", subtitle},
        {"kind", static_cast<int>(kind)},
        {"x_label", x_label},
        {"y_label", y_label},
        {"z_label", z_label},
        {"series", std::move(series_j)},
        {"ref_lines", std::move(refs_j)},
        {"matrix", std::move(mat_j)},
        {"row_labels", row_labels},
        {"col_labels", col_labels},
        {"has_x_bounds", has_x_bounds},
        {"x_min", x_min}, {"x_max", x_max},
        {"has_y_bounds", has_y_bounds},
        {"y_min", y_min}, {"y_max", y_max},
        {"jitter_x", jitter_x},
        {"jitter_y", jitter_y},
        {"show_legend", show_legend},
        {"annotations", annotations}
    };
}

namespace {
using st::model::json_field_or;

PlotKind plot_kind(const nlohmann::json& j, PlotKind fallback) {
    const int k = json_field_or(j, "kind", static_cast<int>(fallback));
    return (k >= 0 && k <= static_cast<int>(PlotKind::Diagram)) ? static_cast<PlotKind>(k) : fallback;
}

// NaN is written as null; do not turn it into a line at 0.
double number_or_nan(const nlohmann::json& j, const char* key, double fallback) {
    if (j.is_object() && j.contains(key) && j[key].is_null()) return std::numeric_limits<double>::quiet_NaN();
    return json_field_or(j, key, fallback);
}
}  // namespace

// Never throws: fields of the wrong type take their defaults.
PlotSpec PlotSpec::from_json(const nlohmann::json& j) {
    PlotSpec p;
    if (!j.is_object()) return p;
    p.key = json_field_or(j, "key", std::string(""));
    p.title = json_field_or(j, "title", std::string(""));
    p.subtitle = json_field_or(j, "subtitle", std::string(""));
    p.kind = plot_kind(j, PlotKind::Scatter);
    p.x_label = json_field_or(j, "x_label", std::string(""));
    p.y_label = json_field_or(j, "y_label", std::string(""));
    p.z_label = json_field_or(j, "z_label", std::string(""));
    if (j.contains("series") && j["series"].is_array()) {
        for (const auto& sj : j["series"]) {
            PlotSeries s;
            s.name = json_field_or(sj, "name", std::string(""));
            s.kind = plot_kind(sj, p.kind);
            if (sj.contains("x")) s.x = json_to_vec_double(sj["x"]);
            if (sj.contains("y")) s.y = json_to_vec_double(sj["y"]);
            if (sj.contains("z")) s.z = json_to_vec_double(sj["z"]);
            if (sj.contains("size")) s.size = json_to_vec_double(sj["size"]);
            if (sj.contains("lower")) s.lower = json_to_vec_double(sj["lower"]);
            if (sj.contains("upper")) s.upper = json_to_vec_double(sj["upper"]);
            if (sj.contains("extra")) s.extra = json_to_vec_double(sj["extra"]);
            s.labels = json_field_or(sj, "labels", std::vector<std::string>{});
            s.row_indices = json_field_or(sj, "row_indices", std::vector<size_t>{});
            s.color = json_field_or(sj, "color", std::string(""));
            s.line_style = json_field_or(sj, "line_style", std::string("solid"));
            s.line_width = json_field_or(sj, "line_width", 2.0);
            s.marker_size = json_field_or(sj, "marker_size", 5.0);
            s.show_markers = json_field_or(sj, "show_markers", true);
            s.show_line = json_field_or(sj, "show_line", false);
            s.stacked = json_field_or(sj, "stacked", false);
            p.series.push_back(std::move(s));
        }
    }
    if (j.contains("ref_lines") && j["ref_lines"].is_array()) {
        for (const auto& rj : j["ref_lines"]) {
            p.ref_lines.push_back(ReferenceLine{
                json_field_or(rj, "horizontal", true),
                number_or_nan(rj, "value", 0.0),
                json_field_or(rj, "label", std::string("")),
                json_field_or(rj, "color", std::string("#DC2626")),
                json_field_or(rj, "style", std::string("dash"))
            });
        }
    }
    if (j.contains("matrix") && j["matrix"].is_array()) {
        for (const auto& rj : j["matrix"]) p.matrix.push_back(json_to_vec_double(rj));
    }
    p.row_labels = json_field_or(j, "row_labels", std::vector<std::string>{});
    p.col_labels = json_field_or(j, "col_labels", std::vector<std::string>{});
    p.has_x_bounds = json_field_or(j, "has_x_bounds", false);
    p.x_min = number_or_nan(j, "x_min", 0.0);
    p.x_max = number_or_nan(j, "x_max", 0.0);
    p.has_x_bounds = p.has_x_bounds && std::isfinite(p.x_min) && std::isfinite(p.x_max);
    p.has_y_bounds = json_field_or(j, "has_y_bounds", false);
    p.y_min = number_or_nan(j, "y_min", 0.0);
    p.y_max = number_or_nan(j, "y_max", 0.0);
    p.has_y_bounds = p.has_y_bounds && std::isfinite(p.y_min) && std::isfinite(p.y_max);
    p.jitter_x = json_field_or(j, "jitter_x", 0.0);
    p.jitter_y = json_field_or(j, "jitter_y", 0.0);
    p.show_legend = json_field_or(j, "show_legend", true);
    p.annotations = json_field_or(j, "annotations", std::vector<std::string>{});
    return p;
}

const TableOutput* ProcedureOutput::find_table(std::string_view key) const noexcept {
    for (const auto& t : tables) {
        if (t.key == key) return &t;
    }
    return nullptr;
}

const PlotSpec* ProcedureOutput::find_plot(std::string_view key) const noexcept {
    for (const auto& p : plots) {
        if (p.key == key) return &p;
    }
    return nullptr;
}

nlohmann::json ProcedureOutput::to_json() const {
    nlohmann::json tables_j = nlohmann::json::array();
    for (const auto& t : tables) tables_j.push_back(t.to_json());
    nlohmann::json plots_j = nlohmann::json::array();
    for (const auto& p : plots) plots_j.push_back(p.to_json());
    nlohmann::json saved_j = nlohmann::json::array();
    for (const auto& s : saveable_columns) {
        saved_j.push_back({{"key", s.key}, {"name", s.column.name}, {"size", s.column.size()}});
    }
    nlohmann::json images_j = nlohmann::json::array();
    for (const auto& i : images) {
        images_j.push_back({{"key", i.key}, {"title", i.title}, {"mime", i.mime}, {"size", i.bytes.size()}});
    }
    return nlohmann::json{
        {"procedure_id", procedure_id},
        {"title", title},
        {"analysis_summary", analysis_summary},
        {"alert_status", alert_status},
        {"scalars", scalars},
        {"warnings", warnings},
        {"tables", std::move(tables_j)},
        {"plots", std::move(plots_j)},
        {"images", std::move(images_j)},
        {"saveable_columns", std::move(saved_j)}
    };
}

}  // namespace st::engine
