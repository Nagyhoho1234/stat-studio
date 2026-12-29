#include "describe_charts.hpp"

#include "st/math/descriptive.hpp"
#include "st/math/distributions.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <set>

namespace st::proc::detail {

using namespace st::engine;

namespace {

using st::core::ErrorCode;
using st::core::make_error;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr const char* kFrame = "#94A3B8";

PlotSpec diagram(const std::string& key, const std::string& title) {
    PlotSpec p;
    p.key = key;
    p.title = title;
    p.kind = PlotKind::Diagram;
    p.show_legend = false;
    return p;
}

PlotSeries polyline(std::vector<double> x, std::vector<double> y, const std::string& color, double width = 1.0) {
    PlotSeries s;
    s.kind = PlotKind::Line;
    s.show_line = true;
    s.show_markers = false;
    s.color = color;
    s.line_width = width;
    s.x = std::move(x);
    s.y = std::move(y);
    return s;
}

PlotSeries captions() {
    PlotSeries s;
    s.kind = PlotKind::Scatter;
    s.show_markers = false;
    return s;
}

void add_caption(PlotSeries& s, double x, double y, std::string text) {
    s.x.push_back(x);
    s.y.push_back(y);
    s.labels.push_back(std::move(text));
}

struct Vec {
    double x, y;
};

// Parallelogram with corner o and edges a and b. Diagrams have no filled shapes, so a thick line runs to and fro
// inside it; extent is the size of the whole diagram.
void add_filled(PlotSpec& p, Vec o, Vec a, Vec b, const std::string& color, double extent) {
    const double cross = std::abs(a.x * b.y - a.y * b.x), length = std::hypot(a.x, a.y);
    const double height = length > 0.0 ? cross / length : 0.0;
    if (height > 1e-9 * extent && std::hypot(b.x, b.y) > 0.0) {
        const int strokes = std::clamp(static_cast<int>(std::ceil(250.0 * height / extent)), 1, 300);
        std::vector<double> x, y;
        for (int i = 0; i < strokes; ++i) {
            const double t = (i + 0.5) / strokes;
            const Vec from{o.x + t * b.x, o.y + t * b.y}, to{from.x + a.x, from.y + a.y};
            const bool forward = i % 2 == 0;
            for (const Vec& v : {forward ? from : to, forward ? to : from}) {
                x.push_back(v.x);
                y.push_back(v.y);
            }
        }
        p.series.push_back(polyline(std::move(x), std::move(y), color, 3.0));
    }
    p.series.push_back(polyline({o.x, o.x + a.x, o.x + a.x + b.x, o.x + b.x, o.x}, {o.y, o.y + a.y, o.y + a.y + b.y, o.y + b.y, o.y}, "#1F2937"));
}

std::string shorten(const std::string& s, std::size_t most) {
    if (s.size() <= most) return s;
    std::size_t end = most;
    while (end > 0 && (static_cast<unsigned char>(s[end]) & 0xC0U) == 0x80U) --end;  // not inside a UTF-8 character
    return s.substr(0, end) + "...";
}

std::string fixed(double v, int decimals) {
    char text[64];
    std::snprintf(text, sizeof text, "%.*f", decimals, v);
    return text;
}

}  // namespace

// --- Histogram ---------------------------------------------------------------

std::vector<OptionSpec> histogram_options() {
    return {{"histogram_display", "Display (histogram)", OptionKind::Enum, "Histogram", 0.0, 0.0, false,
             {"Histogram", "Rootogram", "SuspendedRootogram"},
             "Rootogram: square roots of the frequencies; suspended: its bars hang from the fitted curve"},
            {"histogram_classes", "Number of classes", OptionKind::Int, 0, 0.0, 500.0, true, {}, "Frequency Histogram; 0 = automatic"},
            {"histogram_lower", "Lower limit (histogram)", OptionKind::Double, nullptr, 0.0, 0.0, false, {}, "Of the first class; blank = automatic"},
            {"histogram_upper", "Upper limit (histogram)", OptionKind::Double, nullptr, 0.0, 0.0, false, {}, "Of the last class; blank = automatic"}};
}

bool histogram_options_changed(const ProcedureRequest& request) {
    return to_lower_ascii(request.option_str("histogram_display", "Histogram")) != "histogram" || request.option_int("histogram_classes", 0) != 0 ||
           optional_double(request, "histogram_lower") || optional_double(request, "histogram_upper");
}

st::core::Result<PlotSpec> frequency_histogram(const std::vector<double>& values, const std::vector<NamedDist>& dists, const ProcedureRequest& request,
                                               const std::string& key, const std::string& x_label) {
    const std::string display = to_lower_ascii(request.option_str("histogram_display", "Histogram"));
    const bool suspended = display == "suspendedrootogram", root = suspended || display == "rootogram";
    if (!root && display != "histogram") {
        return make_error(ErrorCode::InvalidArgument, "histogram_display must be Histogram, Rootogram or SuspendedRootogram");
    }
    const int classes = std::clamp(request.option_int("histogram_classes", 0), 0, 500);
    const auto lower = optional_double(request, "histogram_lower"), upper = optional_double(request, "histogram_upper");
    auto h = st::math::compute_histogram(values, classes);
    std::size_t outside = 0;
    if (lower || upper) {
        const double a = lower.value_or(h.edges.front()), b = upper.value_or(h.edges.back());
        if (!std::isfinite(a) || !std::isfinite(b) || !(a < b)) {
            return make_error(ErrorCode::InvalidArgument, "The lower limit of the histogram must be less than the upper limit");
        }
        const std::size_t k = h.counts.size();
        h.bin_width = (b - a) / static_cast<double>(k);
        for (std::size_t i = 0; i <= k; ++i) h.edges[i] = i == k ? b : a + h.bin_width * static_cast<double>(i);
        for (std::size_t i = 0; i < k; ++i) h.midpoints[i] = 0.5 * (h.edges[i] + h.edges[i + 1]);
        std::fill(h.counts.begin(), h.counts.end(), 0);
        for (double v : values) {
            if (v < a || v > b) ++outside;
            else ++h.counts[std::min(k - 1, static_cast<std::size_t>((v - a) / h.bin_width))];
        }
    }
    const double n = static_cast<double>(values.size());
    const auto scale = [&](double v) { return root ? std::sqrt(std::max(0.0, v)) : v; };
    const auto expected = [&](const NamedDist& d, double x) {  // frequency of a class centred at x
        const double v = h.bin_width * d.f.pdf(x);
        return std::isfinite(v) ? scale(n * v) : kNaN;
    };
    // Classes contain their lower limit, the last one both limits.
    const auto expected_class = [&](const NamedDist& d, std::size_t i) {
        if (!d.discrete) return expected(d, h.midpoints[i]);
        const auto edge = [&](std::size_t k) {
            const double e = h.edges[k], whole = std::round(e);
            return std::abs(e - whole) <= 1e-9 * std::max(1.0, std::abs(e)) ? whole : e;
        };
        const double top = i + 1 == h.counts.size() ? std::floor(edge(i + 1)) : std::ceil(edge(i + 1)) - 1.0;
        const double v = d.f.cdf(top) - d.f.cdf(std::ceil(edge(i)) - 1.0);
        return std::isfinite(v) ? scale(n * v) : kNaN;
    };

    PlotSpec p;
    p.key = key;
    p.title = std::string(suspended ? "Suspended Rootogram" : root ? "Rootogram" : "Frequency Histogram") + " for " + x_label;
    p.kind = suspended ? PlotKind::Bar : PlotKind::Histogram;
    p.x_label = x_label;
    p.y_label = root ? "SQRT(frequency)" : "Frequency";
    if (outside > 0) p.subtitle = std::to_string(outside) + " values are outside the limits of the histogram";
    PlotSeries bars;
    bars.name = "Data";
    bars.kind = p.kind;
    bars.color = kFrame;
    bars.x = h.midpoints;
    for (std::size_t i = 0; i < h.counts.size(); ++i) bars.y.push_back(scale(static_cast<double>(h.counts[i])));
    if (suspended) {
        bars.stacked = true;  // bars between lower and upper
        for (std::size_t i = 0; i < bars.y.size(); ++i) {
            const double top = dists.empty() ? bars.y[i] : expected_class(dists.front(), i);
            bars.upper.push_back(std::isfinite(top) ? top : 0.0);
            bars.lower.push_back(bars.upper.back() - bars.y[i]);
            bars.labels.push_back(fmt_num(h.midpoints[i], 4));
            bars.x[i] = static_cast<double>(i);
        }
        p.ref_lines.push_back({true, 0.0, "", "#DC2626", "solid"});
    } else if (h.counts.size() == 1) {  // otherwise the spacing of the midpoints gives the width
        bars.lower.assign(h.edges.begin(), h.edges.end() - 1);
        bars.upper.assign(h.edges.begin() + 1, h.edges.end());
    }
    p.series.push_back(std::move(bars));
    for (std::size_t j = 0; j < dists.size(); ++j) {
        std::vector<double> x, y;
        const bool classes_only = suspended || dists[j].discrete;
        const int points = classes_only ? static_cast<int>(h.midpoints.size()) : 201;
        for (int i = 0; i < points; ++i) {
            const double at = classes_only ? h.midpoints[static_cast<std::size_t>(i)] : h.edges.front() + (h.edges.back() - h.edges.front()) * i / 200.0;
            x.push_back(suspended ? static_cast<double>(i) : at);
            y.push_back(classes_only ? expected_class(dists[j], static_cast<std::size_t>(i)) : expected(dists[j], at));
        }
        p.series.push_back(curve(dists[j].label, std::move(x), std::move(y), palette_color(j)));
    }
    return p;
}

PlotSpec symmetry_plot(const std::vector<double>& sorted, const std::string& x_label) {
    PlotSpec p;
    p.key = "symmetry_plot";
    p.title = "Symmetry Plot for " + x_label;
    p.kind = PlotKind::SymmetryPlot;
    p.x_label = "Distance below median";
    p.y_label = "Distance above median";
    const std::size_t n = sorted.size();
    const double median = n % 2 == 1 ? sorted[n / 2] : 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]);
    PlotSeries s;
    s.name = x_label;
    s.kind = PlotKind::Scatter;
    s.color = palette_color(0);
    double top = 0.0;
    for (std::size_t i = 0; i < n / 2; ++i) {
        s.x.push_back(median - sorted[i]);
        s.y.push_back(sorted[n - 1 - i] - median);
        top = std::max({top, s.x.back(), s.y.back()});
    }
    p.series.push_back(std::move(s));
    p.series.push_back(curve("Symmetric", {0.0, top}, {0.0, top}, "#DC2626"));
    return p;
}

// --- Two-way tables ----------------------------------------------------------

std::vector<OptionSpec> table_chart_options() {
    return {{"chart_direction", "Direction (mosaic chart)", OptionKind::Enum, "Horizontal", 0.0, 0.0, false, {"Horizontal", "Vertical"}, "Orientation of the bars"},
            {"chart_values", "Display values (mosaic chart)", OptionKind::Enum, "None", 0.0, 0.0, false, {"None", "Percentages", "Frequencies"},
             "Percentages are of the whole table"},
            {"chart_decimals", "Decimal places (mosaic chart)", OptionKind::Int, 0, 0.0, 6.0, true, {}, "Of the displayed values"},
            {"sky_scale", "Plot (sky chart)", OptionKind::Enum, "Frequencies", 0.0, 0.0, false, {"Frequencies", "Percentages"}, "Scaling of the vertical axis"}};
}

namespace {

constexpr std::size_t kMaxLevels = 20;

PlotSpec mosaic(const PairedCategoryData& t, std::size_t rows, std::size_t cols, bool vertical, const std::string& values, int decimals) {
    auto p = diagram("mosaic_chart", "Mosaic Chart for " + t.row_name + " by " + t.col_name);
    p.show_legend = true;
    const double row_gap = 1.5, cell_gap = 0.8;
    const double total = t.counts.topLeftCorner(static_cast<Eigen::Index>(rows), static_cast<Eigen::Index>(cols)).sum();
    PlotSeries names = captions(), numbers = captions();
    for (std::size_t j = 0; j < cols; ++j) {  // legend entries, in the order of the columns
        p.series.push_back(polyline({0.0}, {0.0}, palette_color(j)));
        p.series.back().name = t.col_levels[j];
    }
    double at = 0.0;  // distance from the first row, along the direction in which the rows follow each other
    for (std::size_t i = 0; i < rows; ++i) {
        const double sum = t.counts.row(static_cast<Eigen::Index>(i)).head(static_cast<Eigen::Index>(cols)).sum();
        const double thick = total > 0.0 ? 100.0 * sum / total : 0.0;
        double along = 0.0;
        for (std::size_t j = 0; j < cols; ++j) {
            const double f = t.counts(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
            const double len = sum > 0.0 ? 100.0 * f / sum : 0.0;
            // An empty cell shrinks to a thin line.
            const Vec o = vertical ? Vec{at, along} : Vec{along, -at - thick};
            const Vec a = vertical ? Vec{thick, 0.0} : Vec{len, 0.0}, b = vertical ? Vec{0.0, len} : Vec{0.0, thick};
            add_filled(p, o, a, b, palette_color(j), 110.0);
            if (values != "none" && f > 0.0) {
                add_caption(numbers, o.x + 0.5 * a.x, o.y + 0.5 * b.y, values == "percentages" ? fixed(100.0 * f / total, decimals) + "%" : fixed(f, decimals));
            }
            along += len + cell_gap;
        }
        if (vertical) add_caption(names, at + 0.5 * thick, -5.0, shorten(t.row_levels[i], 14));
        else add_caption(names, -10.0, -at - 0.5 * thick, shorten(t.row_levels[i], 14));
        at += thick + row_gap;
    }
    p.series.push_back(std::move(names));
    if (!numbers.x.empty()) p.series.push_back(std::move(numbers));
    return p;
}

// Columns of a grid seen from the front, above and the right: rows run to the right, columns to the back.
PlotSpec sky(const PairedCategoryData& t, std::size_t rows, std::size_t cols, bool percent) {
    auto p = diagram("sky_chart", "SkyChart for " + t.row_name + " by " + t.col_name);
    const double r = static_cast<double>(rows), c = static_cast<double>(cols);
    const double unit = percent && t.total > 0.0 ? 100.0 / t.total : 1.0;
    const double top = unit * t.counts.topLeftCorner(static_cast<Eigen::Index>(rows), static_cast<Eigen::Index>(cols)).maxCoeff();
    const double lift = 0.4 * std::max(r, c), scale = top > 0.0 ? lift / top : 0.0;
    const Vec right{1.0, -0.12}, back{0.45, 0.4};
    const auto at = [&](double x, double d, double h) { return Vec{x * right.x + d * back.x, x * right.y + d * back.y + h}; };
    const double extent = std::max(r + 0.45 * c, 0.12 * r + 0.4 * c + lift);
    const auto line = [&](Vec a, Vec b) { p.series.push_back(polyline({a.x, b.x}, {a.y, b.y}, "#475569")); };
    // Vertical axis and the outline of the back walls
    line(at(0, c, 0), at(0, c, lift));
    line(at(0, c, lift), at(r, c, lift));
    line(at(r, c, 0), at(r, c, lift));
    line(at(0, 0, 0), at(0, 0, lift));
    line(at(0, 0, lift), at(0, c, lift));
    for (std::size_t j = cols; j-- > 0;) {  // the farthest cells first
        for (std::size_t i = 0; i < rows; ++i) {
            const double h = scale * unit * t.counts(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
            const double x = static_cast<double>(i), d = static_cast<double>(j);
            const Vec up{0.0, h};
            if (h > 0.0) {
                add_filled(p, at(x + 1.0, d, 0.0), back, up, "#4ADE80", extent);
                add_filled(p, at(x, d, 0.0), right, up, "#FDE68A", extent);
            }
            add_filled(p, at(x, d, h), right, back, "#CBD5E1", extent);
        }
    }
    PlotSeries text = captions();
    for (std::size_t i = 0; i < rows; ++i) {
        const Vec v = at(static_cast<double>(i) + 0.5, 0.0, 0.0);
        add_caption(text, v.x, v.y - (0.04 + (i % 2 == 0 ? 0.0 : 0.04)) * extent, shorten(t.row_levels[i], 14));
    }
    for (std::size_t j = 0; j < cols; ++j) {
        const Vec v = at(r, static_cast<double>(j) + 0.5, 0.0);
        add_caption(text, v.x + 0.06 * extent, v.y - 0.01 * extent, shorten(t.col_levels[j], 14));
    }
    for (int k = 0; k <= 4 && top > 0.0; ++k) {
        const Vec v = at(0.0, 0.0, lift * k / 4.0);
        line({v.x - 0.01 * extent, v.y}, v);
        add_caption(text, v.x - 0.05 * extent, v.y, fmt_num(top * k / 4.0, 3) + (percent ? "%" : ""));
    }
    p.series.push_back(std::move(text));
    p.subtitle = "Across: " + t.row_name + "; to the back: " + t.col_name + "; height: " + (percent ? "percentage" : "frequency");
    return p;
}

}  // namespace

st::core::Result<bool> add_table_charts(ProcedureOutput& out, const ProcedureRequest& request, const PairedCategoryData& t) {
    const std::string direction = to_lower_ascii(request.option_str("chart_direction", "Horizontal"));
    const std::string values = to_lower_ascii(request.option_str("chart_values", "None"));
    const std::string scale = to_lower_ascii(request.option_str("sky_scale", "Frequencies"));
    if ((direction != "horizontal" && direction != "vertical") || (values != "none" && values != "percentages" && values != "frequencies") ||
        (scale != "frequencies" && scale != "percentages")) {
        return make_error(ErrorCode::InvalidArgument, "Unknown chart_direction, chart_values or sky_scale");
    }
    const std::size_t rows = std::min(kMaxLevels, t.row_levels.size()), cols = std::min(kMaxLevels, t.col_levels.size());
    const auto add = [&](PlotSpec p) {
        if (rows < t.row_levels.size() || cols < t.col_levels.size()) {
            p.subtitle += (p.subtitle.empty() ? "" : ". ") + std::string("First ") + std::to_string(rows) + " rows and " + std::to_string(cols) + " columns of the table";
        }
        out.plots.push_back(std::move(p));
    };
    if (request.output_enabled("mosaic_chart", false)) {
        add(mosaic(t, rows, cols, direction == "vertical", values, std::clamp(request.option_int("chart_decimals", 0), 0, 6)));
    }
    if (request.output_enabled("sky_chart", false)) add(sky(t, rows, cols, scale == "percentages"));
    return true;
}

// --- Rows of several variables -----------------------------------------------

PlotSpec star_plot(const GlyphData& data, std::size_t first, bool sun) {
    auto p = diagram(sun ? "sunray_plot" : "star_plot", sun ? "Sun Ray Plots" : "Star Plots");
    const std::size_t k = data.columns.size(), rows = data.labels.size();
    if (k < 3) {
        p.subtitle = "At least 3 variables are needed";
        return p;
    }
    constexpr std::size_t kGlyphs = 25, kAcross = 5;
    std::vector<st::math::SummaryStats> stats;
    for (const auto& c : data.columns) {
        std::vector<double> v;
        std::copy_if(c.begin(), c.end(), std::back_inserter(v), [](double x) { return std::isfinite(x); });
        stats.push_back(describe_stats(v));
    }
    PlotSeries names = captions();
    for (std::size_t i = first; i < std::min(rows, first + kGlyphs); ++i) {
        const std::size_t pos = i - first;
        const double cx = 2.6 * static_cast<double>(pos % kAcross), cy = -2.8 * static_cast<double>(pos / kAcross);
        std::vector<double> x, y;
        for (std::size_t j = 0; j < k; ++j) {
            const double angle = 2.0 * kPi * static_cast<double>(j) / static_cast<double>(k);
            if (sun) p.series.push_back(polyline({cx, cx + std::cos(angle)}, {cy, cy + std::sin(angle)}, "#DC2626"));
            const double v = data.columns[j][i];
            const auto& s = stats[j];
            if (!std::isfinite(v)) continue;  // a missing value has no vertex
            double r = 0.5;                   // a constant variable
            if (sun && s.stddev > 0.0) r = 0.5 + (v - s.mean) / (6.0 * s.stddev);
            else if (!sun && s.range > 0.0) r = (v - s.minimum) / s.range;
            r = std::clamp(r, 0.05, 1.0);
            x.push_back(cx + r * std::cos(angle));
            y.push_back(cy + r * std::sin(angle));
        }
        if (!x.empty()) {
            x.push_back(x.front());
            y.push_back(y.front());
            auto outline = polyline(std::move(x), std::move(y), "#2563EB", 1.5);
            p.series.push_back(std::move(outline));
        }
        add_caption(names, cx, cy - 1.3, shorten(data.labels[i], 14));
    }
    if (names.x.empty()) p.subtitle = "No rows from the starting row number on";
    else {
        p.subtitle = "Counter-clockwise from the right: ";
        for (std::size_t j = 0; j < k; ++j) p.subtitle += (j ? ", " : "") + data.names[j];
        p.series.push_back(std::move(names));
    }
    return p;
}

PlotSpec scatterplot_matrix(const GlyphData& data, const std::vector<std::string>& codes, const MatrixBoxes& boxes) {
    constexpr std::size_t kMaxVars = 12, kMaxPoints = 1000;
    auto p = diagram("scatterplot_matrix", "Scatterplot Matrix");
    const std::size_t k = std::min(data.columns.size(), kMaxVars), n = data.labels.size();
    const std::size_t step = n > kMaxPoints ? (n + kMaxPoints - 1) / kMaxPoints : 1;
    if (k < data.columns.size()) p.subtitle = "First " + std::to_string(k) + " of " + std::to_string(data.columns.size()) + " variables";
    if (step > 1) p.subtitle += (p.subtitle.empty() ? "Every " : "; every ") + std::to_string(step) + "th row of " + std::to_string(n);
    std::vector<std::vector<double>> clean(k);
    std::vector<st::math::SummaryStats> stats;
    for (std::size_t j = 0; j < k; ++j) {
        std::copy_if(data.columns[j].begin(), data.columns[j].end(), std::back_inserter(clean[j]), [](double x) { return std::isfinite(x); });
        stats.push_back(describe_stats(clean[j]));
    }
    const auto scaled = [&](std::size_t j, double v) {
        return stats[j].range > 0.0 ? 0.05 + 0.9 * (v - stats[j].minimum) / stats[j].range : 0.5;
    };
    std::vector<std::string> groups = {""};
    if (!codes.empty()) {
        const std::set<std::string> all(codes.begin(), codes.end());
        groups.assign(all.begin(), all.end());
        p.show_legend = true;
    }
    PlotSeries names = captions();
    for (std::size_t r = 0; r < k; ++r) {
        for (std::size_t c = 0; c < k; ++c) {
            const double x0 = static_cast<double>(c), y0 = static_cast<double>(k - 1 - r);
            p.series.push_back(polyline({x0, x0 + 1.0, x0 + 1.0, x0, x0}, {y0, y0, y0 + 1.0, y0 + 1.0, y0}, kFrame));
            if (r != c) {
                for (std::size_t g = 0; g < groups.size(); ++g) {
                    PlotSeries pts;
                    pts.name = codes.empty() ? data.names[r] + " vs " + data.names[c] : r == 0 && c == 1 ? groups[g] : std::string();
                    pts.kind = PlotKind::Scatter;
                    pts.marker_size = 3.0;
                    pts.color = palette_color(g);
                    for (std::size_t i = 0; i < n; i += step) {
                        const double x = data.columns[c][i], y = data.columns[r][i];
                        if (!std::isfinite(x) || !std::isfinite(y) || (!codes.empty() && codes[i] != groups[g])) continue;
                        pts.x.push_back(x0 + scaled(c, x));
                        pts.y.push_back(y0 + scaled(r, y));
                    }
                    p.series.push_back(std::move(pts));
                }
                continue;
            }
            add_caption(names, x0 + 0.5, y0 + (boxes.show ? 0.85 : 0.5), data.names[r]);
            if (!boxes.show || clean[r].empty()) continue;
            const auto& s = stats[r];
            const double reach = 1.5 * s.iqr, mid = y0 + 0.4, h = 0.18, count = static_cast<double>(clean[r].size());
            double low = s.q1, high = s.q3;
            PlotSeries outside;
            outside.kind = PlotKind::Scatter;
            outside.marker_size = 3.0;
            outside.color = palette_color(0);
            const auto px = [&](double v) { return x0 + std::clamp(scaled(r, v), 0.0, 1.0); };
            for (double v : clean[r]) {
                if (v >= s.q1 - reach && v <= s.q3 + reach) {
                    low = std::min(low, v);
                    high = std::max(high, v);
                } else {
                    outside.x.push_back(px(v));
                    outside.y.push_back(mid);
                }
            }
            const char* blue = palette_color(0);
            // Notch: approximate confidence interval for the median (One Variable Analysis specification), at 95%.
            const double half = boxes.notch ? st::math::normal_quantile(0.975) * 1.25 * s.iqr / (1.35 * std::sqrt(count)) : 0.0;
            const double in = boxes.notch ? 0.5 * h : h;
            p.series.push_back(polyline({px(s.q1), px(s.median - half), px(s.median), px(s.median + half), px(s.q3), px(s.q3), px(s.median + half),
                                         px(s.median), px(s.median - half), px(s.q1), px(s.q1)},
                                        {mid + h, mid + h, mid + in, mid + h, mid + h, mid - h, mid - h, mid - in, mid - h, mid - h, mid + h}, blue, 1.5));
            p.series.push_back(polyline({px(s.median), px(s.median)}, {mid - in, mid + in}, blue, 1.5));
            p.series.push_back(polyline({px(low), px(s.q1)}, {mid, mid}, blue, 1.5));
            p.series.push_back(polyline({px(s.q3), px(high)}, {mid, mid}, blue, 1.5));
            if (boxes.mean) {
                const double m = px(s.mean);
                p.series.push_back(polyline({m - 0.03, m + 0.03, kNaN, m, m}, {mid, mid, kNaN, mid - 0.03, mid + 0.03}, "#DC2626", 1.5));
            }
            if (boxes.diamond && count >= 2.0) {
                const double w = st::math::t_quantile(0.5 + 0.5 * boxes.confidence, count - 1.0) * s.std_error;
                p.series.push_back(polyline({px(s.mean - w), px(s.mean), px(s.mean + w), px(s.mean), px(s.mean - w)}, {mid, mid + h, mid, mid - h, mid}, "#DC2626"));
            }
            if (boxes.outliers && !outside.x.empty()) p.series.push_back(std::move(outside));
        }
    }
    p.series.push_back(std::move(names));
    return p;
}

}  // namespace st::proc::detail
