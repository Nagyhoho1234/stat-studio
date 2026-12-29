#include "st/io/html_publish.hpp"
#include "st/io/shape_layout.hpp"

#include "file_util.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace st::io {

namespace {

using st::core::Result;
using st::engine::CellValue;
using st::engine::PlotKind;
using st::engine::PlotSeries;
using st::engine::PlotSpec;
using st::engine::ProcedureOutput;
using st::engine::ReferenceLine;
using st::engine::TableOutput;

constexpr double kPi = 3.14159265358979323846;

constexpr std::array<std::string_view, 10> kPalette{
    "#2563EB", "#DC2626", "#059669", "#D97706", "#7C3AED",
    "#0891B2", "#DB2777", "#4B5563", "#65A30D", "#EA580C"
};

[[nodiscard]] std::string series_color(const PlotSeries& s, std::size_t idx) {
    if (!s.color.empty()) return s.color;
    return std::string(kPalette[idx % kPalette.size()]);
}

[[nodiscard]] std::string xml_escape(std::string_view sv) {
    std::string out;
    out.reserve(sv.size() + 8);
    for (char ch : sv) {
        switch (ch) {
            case '&':  out += "&amp;"; break;
            case '<':  out += "&lt;"; break;
            case '>':  out += "&gt;"; break;
            case '"':  out += "&quot;"; break;
            case '\'': out += "&#39;"; break;
            default:   out.push_back(ch); break;
        }
    }
    return out;
}

// Shortens a label to max_chars characters. Counts UTF-8 code points, so a
// multi-byte character is never cut in half.
[[nodiscard]] std::string ellipsize(const std::string& text, std::size_t max_chars) {
    std::size_t chars = 0;
    std::size_t cut = text.size();
    for (std::size_t i = 0; i < text.size(); ++i) {
        if ((static_cast<unsigned char>(text[i]) & 0xC0U) == 0x80U) continue;
        ++chars;
        if (chars == max_chars) cut = i;
    }
    return chars > max_chars ? text.substr(0, cut) + "..." : text;
}

[[nodiscard]] std::string fmt_svg_coord(double v) {
    if (!std::isfinite(v)) return "0";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << v;
    return oss.str();
}

[[nodiscard]] std::string fmt_label(double v, int sig = 4) {
    if (!std::isfinite(v)) return "NA";
    if (v == 0.0) return "0";
    std::ostringstream oss;
    oss << std::setprecision(sig) << v;
    return oss.str();
}

[[nodiscard]] std::string fmt_fixed(double v, int decimals) {
    if (!std::isfinite(v)) return "NA";
    if (std::fabs(v) >= 1e15) return fmt_label(v);
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(std::clamp(decimals, 0, 15)) << v;
    const std::string s = oss.str();
    return s.find_first_not_of("-0.") == std::string::npos && s[0] == '-' ? s.substr(1) : s;  // no "-0.00"
}

// Tick label with enough digits to tell neighbouring ticks apart.
[[nodiscard]] std::string fmt_tick(double v, double step) {
    if (v == 0.0 || !(step > 0.0)) return fmt_label(v);
    const double digits = std::floor(std::log10(std::fabs(v))) - std::floor(std::log10(step)) + 1.0;
    return fmt_label(v, static_cast<int>(std::clamp(digits, 4.0, 15.0)));
}

[[nodiscard]] std::string dash_array(std::string_view style) {
    if (style == "dash") return " stroke-dasharray=\"6,4\"";
    if (style == "dot") return " stroke-dasharray=\"2,3\"";
    if (style == "dashdot") return " stroke-dasharray=\"7,3,2,3\"";
    return {};
}

struct NiceAxis {
    double lo{0.0};
    double hi{1.0};
    double step{0.2};
    std::vector<double> ticks;
};

[[nodiscard]] double nice_number(double range, bool round_val) {
    if (!(range > 0.0) || !std::isfinite(range)) return 1.0;
    const double exponent = std::floor(std::log10(range));
    const double fraction = range / std::pow(10.0, exponent);
    double nice_frac = 1.0;
    if (round_val) {
        if (fraction < 1.5) nice_frac = 1.0;
        else if (fraction < 3.0) nice_frac = 2.0;
        else if (fraction < 7.0) nice_frac = 5.0;
        else nice_frac = 10.0;
    } else {
        if (fraction <= 1.0) nice_frac = 1.0;
        else if (fraction <= 2.0) nice_frac = 2.0;
        else if (fraction <= 5.0) nice_frac = 5.0;
        else nice_frac = 10.0;
    }
    return nice_frac * std::pow(10.0, exponent);
}

[[nodiscard]] NiceAxis make_nice_axis(double min_v, double max_v,
                                      int target_ticks = 6,
                                      bool pad_zero_span = true) {
    NiceAxis ax;
    if (!std::isfinite(min_v) || !std::isfinite(max_v)) {
        min_v = 0.0;
        max_v = 1.0;
    }
    if (min_v > max_v) std::swap(min_v, max_v);
    constexpr double kLimit = 4e307;  // keeps max_v - min_v finite
    min_v = std::clamp(min_v, -kLimit, kLimit);
    max_v = std::clamp(max_v, -kLimit, kLimit);
    // "Constant" is judged relative to the values, so data around 1e-15 keep their shape.
    const double magnitude = std::max(std::fabs(min_v), std::fabs(max_v));
    if (max_v - min_v <= magnitude * 1e-12) {
        if (pad_zero_span) {
            const double delta = magnitude > 0.0 ? magnitude * 0.2 : 1.0;
            min_v -= delta;
            max_v += delta;
        } else {
            max_v = min_v + 1.0;
        }
    }
    const double range = nice_number(max_v - min_v, false);
    const int div = std::max(2, target_ticks - 1);
    ax.step = nice_number(range / static_cast<double>(div), true);
    ax.lo = std::floor(min_v / ax.step) * ax.step;
    ax.hi = std::ceil(max_v / ax.step) * ax.step;
    if (ax.hi <= ax.lo) ax.hi = ax.lo + ax.step;
    const double eps = ax.step * 1e-6;
    for (int i = 0; i < 40; ++i) {
        const double t = ax.lo + static_cast<double>(i) * ax.step;
        if (t > ax.hi + eps) break;
        ax.ticks.push_back(std::fabs(t) < eps ? 0.0 : t);
    }
    return ax;
}

struct PlotBox {
    double width{760.0};
    double height{420.0};
    double left{68.0};
    double right{24.0};
    double top{54.0};
    double bottom{54.0};

    [[nodiscard]] double inner_w() const noexcept { return std::max(20.0, width - left - right); }
    [[nodiscard]] double inner_h() const noexcept { return std::max(20.0, height - top - bottom); }
    [[nodiscard]] double x_to_px(double x, double x0, double x1) const noexcept {
        const double span = (x1 != x0) ? (x1 - x0) : 1.0;
        return left + (x - x0) / span * inner_w();
    }
    [[nodiscard]] double y_to_px(double y, double y0, double y1) const noexcept {
        const double span = (y1 != y0) ? (y1 - y0) : 1.0;
        return top + inner_h() - (y - y0) / span * inner_h();
    }
};

void svg_begin(std::ostringstream& svg, double width, double height, const PlotSpec& spec) {
    svg << "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 "
        << fmt_svg_coord(width) << " " << fmt_svg_coord(height)
        << "\" width=\"" << static_cast<int>(std::lround(width))
        << "\" height=\"" << static_cast<int>(std::lround(height))
        << "\" class=\"st-plot\" role=\"img\" aria-label=\""
        << xml_escape(spec.title.empty() ? "Plot" : spec.title) << "\">\n";
    svg << "<rect x=\"0\" y=\"0\" width=\"" << fmt_svg_coord(width)
        << "\" height=\"" << fmt_svg_coord(height)
        << "\" fill=\"#FFFFFF\" stroke=\"#E2E8F0\" stroke-width=\"1\" rx=\"6\"/>\n";
    if (!spec.title.empty()) {
        svg << "<text x=\"" << fmt_svg_coord(width * 0.5)
            << "\" y=\"24\" text-anchor=\"middle\" font-family=\"system-ui,-apple-system,Segoe UI,sans-serif\" "
            << "font-size=\"14\" font-weight=\"600\" fill=\"#0F172A\">"
            << xml_escape(spec.title) << "</text>\n";
    }
    if (!spec.subtitle.empty()) {
        svg << "<text x=\"" << fmt_svg_coord(width * 0.5)
            << "\" y=\"41\" text-anchor=\"middle\" font-family=\"system-ui,-apple-system,Segoe UI,sans-serif\" "
            << "font-size=\"11\" fill=\"#64748B\">"
            << xml_escape(spec.subtitle) << "</text>\n";
    }
}

void svg_draw_axes_grid(std::ostringstream& svg, const PlotBox& box,
                        const NiceAxis& x_ax, const NiceAxis& y_ax,
                        const std::string& x_label, const std::string& y_label,
                        bool draw_x_ticks = true) {
    // Plot frame
    svg << "<rect x=\"" << fmt_svg_coord(box.left) << "\" y=\"" << fmt_svg_coord(box.top)
        << "\" width=\"" << fmt_svg_coord(box.inner_w())
        << "\" height=\"" << fmt_svg_coord(box.inner_h())
        << "\" fill=\"#F8FAFC\" stroke=\"#CBD5E1\" stroke-width=\"1\"/>\n";

    // Y grid + ticks
    for (double yt : y_ax.ticks) {
        const double py = box.y_to_px(yt, y_ax.lo, y_ax.hi);
        svg << "<line x1=\"" << fmt_svg_coord(box.left) << "\" y1=\"" << fmt_svg_coord(py)
            << "\" x2=\"" << fmt_svg_coord(box.left + box.inner_w()) << "\" y2=\"" << fmt_svg_coord(py)
            << "\" stroke=\"#E2E8F0\" stroke-width=\"1\"/>\n";
        svg << "<text x=\"" << fmt_svg_coord(box.left - 8.0) << "\" y=\"" << fmt_svg_coord(py + 3.5)
            << "\" text-anchor=\"end\" font-family=\"system-ui,sans-serif\" font-size=\"10\" fill=\"#475569\">"
            << xml_escape(fmt_tick(yt, y_ax.step)) << "</text>\n";
    }

    // X grid + ticks
    if (draw_x_ticks) {
        for (double xt : x_ax.ticks) {
            const double px = box.x_to_px(xt, x_ax.lo, x_ax.hi);
            svg << "<line x1=\"" << fmt_svg_coord(px) << "\" y1=\"" << fmt_svg_coord(box.top)
                << "\" x2=\"" << fmt_svg_coord(px) << "\" y2=\"" << fmt_svg_coord(box.top + box.inner_h())
                << "\" stroke=\"#E2E8F0\" stroke-width=\"1\"/>\n";
            svg << "<text x=\"" << fmt_svg_coord(px) << "\" y=\"" << fmt_svg_coord(box.top + box.inner_h() + 15.0)
                << "\" text-anchor=\"middle\" font-family=\"system-ui,sans-serif\" font-size=\"10\" fill=\"#475569\">"
                << xml_escape(fmt_tick(xt, x_ax.step)) << "</text>\n";
        }
    }

    // Axis labels
    if (!x_label.empty()) {
        svg << "<text x=\"" << fmt_svg_coord(box.left + box.inner_w() * 0.5)
            << "\" y=\"" << fmt_svg_coord(box.height - 12.0)
            << "\" text-anchor=\"middle\" font-family=\"system-ui,sans-serif\" font-size=\"11\" font-weight=\"500\" fill=\"#334155\">"
            << xml_escape(x_label) << "</text>\n";
    }
    if (!y_label.empty()) {
        const double lx = 17.0;
        const double ly = box.top + box.inner_h() * 0.5;
        svg << "<text x=\"" << fmt_svg_coord(lx) << "\" y=\"" << fmt_svg_coord(ly)
            << "\" text-anchor=\"middle\" font-family=\"system-ui,sans-serif\" font-size=\"11\" font-weight=\"500\" fill=\"#334155\""
            << " transform=\"rotate(-90 " << fmt_svg_coord(lx) << " " << fmt_svg_coord(ly) << ")\">"
            << xml_escape(y_label) << "</text>\n";
    }
}

void svg_draw_ref_lines(std::ostringstream& svg, const PlotBox& box,
                        const std::vector<ReferenceLine>& refs,
                        double x0, double x1, double y0, double y1) {
    std::vector<std::array<double, 3>> texts;  // left, right, row of the labels of vertical lines
    for (const auto& rl : refs) {
        if (!std::isfinite(rl.value)) continue;
        const std::string col = rl.color.empty() ? "#DC2626" : rl.color;
        if (rl.horizontal) {
            if (rl.value < y0 || rl.value > y1) continue;
            const double py = box.y_to_px(rl.value, y0, y1);
            svg << "<line x1=\"" << fmt_svg_coord(box.left) << "\" y1=\"" << fmt_svg_coord(py)
                << "\" x2=\"" << fmt_svg_coord(box.left + box.inner_w()) << "\" y2=\"" << fmt_svg_coord(py)
                << "\" stroke=\"" << xml_escape(col) << "\" stroke-width=\"1.4\""
                << dash_array(rl.style) << "/>\n";
            if (!rl.label.empty()) {
                svg << "<text x=\"" << fmt_svg_coord(box.left + box.inner_w() - 4.0)
                    << "\" y=\"" << fmt_svg_coord(py - 4.0)
                    << "\" text-anchor=\"end\" font-family=\"system-ui,sans-serif\" font-size=\"9.5\" font-weight=\"600\" fill=\""
                    << xml_escape(col) << "\">" << xml_escape(rl.label) << "</text>\n";
            }
        } else {
            if (rl.value < x0 || rl.value > x1) continue;
            const double px = box.x_to_px(rl.value, x0, x1);
            svg << "<line x1=\"" << fmt_svg_coord(px) << "\" y1=\"" << fmt_svg_coord(box.top)
                << "\" x2=\"" << fmt_svg_coord(px) << "\" y2=\"" << fmt_svg_coord(box.top + box.inner_h())
                << "\" stroke=\"" << xml_escape(col) << "\" stroke-width=\"1.4\""
                << dash_array(rl.style) << "/>\n";
            if (!rl.label.empty()) {
                double chars = 0.0;
                for (const char ch : rl.label) chars += (static_cast<unsigned char>(ch) & 0xC0U) != 0x80U;
                const double width = 5.6 * chars, at = std::max(box.left, std::min(px + 4.0, box.left + box.inner_w() - width));
                double row = 0.0;  // one line lower as long as it would cover another label
                while (std::any_of(texts.begin(), texts.end(), [&](const auto& t) { return t[2] == row && at < t[1] + 4.0 && at + width + 4.0 > t[0]; })) ++row;
                texts.push_back({at, at + width, row});
                svg << "<text x=\"" << fmt_svg_coord(at)
                    << "\" y=\"" << fmt_svg_coord(box.top + 12.0 + 12.0 * row)
                    << "\" text-anchor=\"start\" font-family=\"system-ui,sans-serif\" font-size=\"9.5\" font-weight=\"600\" fill=\""
                    << xml_escape(col) << "\">" << xml_escape(rl.label) << "</text>\n";
            }
        }
    }
}

void svg_draw_legend(std::ostringstream& svg, const PlotBox& box, const PlotSpec& spec) {
    if (!spec.show_legend) return;
    std::vector<std::pair<std::string, std::string>> items;
    for (std::size_t i = 0; i < spec.series.size(); ++i) {
        // The captions of a diagram are no series to explain.
        const bool caption = spec.kind == PlotKind::Diagram && !spec.series[i].show_markers && !spec.series[i].show_line;
        if (!spec.series[i].name.empty() && !caption) {
            items.emplace_back(spec.series[i].name, series_color(spec.series[i], i));
        }
    }
    if (items.size() <= 1 && spec.kind != PlotKind::Pie) return;
    if (items.empty()) return;

    const double lx = box.left + box.inner_w() + 14.0;
    double ly = box.top + 10.0;
    for (const auto& [name, col] : items) {
        if (ly > box.top + box.inner_h()) break;
        svg << "<rect x=\"" << fmt_svg_coord(lx) << "\" y=\"" << fmt_svg_coord(ly - 8.0)
            << "\" width=\"10\" height=\"10\" rx=\"2\" fill=\"" << xml_escape(col) << "\"/>\n";
        svg << "<text x=\"" << fmt_svg_coord(lx + 15.0) << "\" y=\"" << fmt_svg_coord(ly + 1.0)
            << "\" font-family=\"system-ui,sans-serif\" font-size=\"10\" fill=\"#334155\">"
            << xml_escape(ellipsize(name, 16)) << "</text>\n";
        ly += 16.0;
    }
}

void svg_draw_annotations(std::ostringstream& svg, const PlotBox& box,
                          const std::vector<std::string>& annotations) {
    if (annotations.empty()) return;
    double ay = box.top + 14.0;
    for (const auto& note : annotations) {
        if (ay > box.top + box.inner_h() - 6.0) break;
        svg << "<text x=\"" << fmt_svg_coord(box.left + 8.0) << "\" y=\"" << fmt_svg_coord(ay)
            << "\" font-family=\"system-ui,sans-serif\" font-size=\"9.5\" fill=\"#475569\">"
            << xml_escape(note) << "</text>\n";
        ay += 13.0;
    }
}

void svg_empty_notice(std::ostringstream& svg, const PlotBox& box, std::string_view msg) {
    svg << "<rect x=\"" << fmt_svg_coord(box.left) << "\" y=\"" << fmt_svg_coord(box.top)
        << "\" width=\"" << fmt_svg_coord(box.inner_w())
        << "\" height=\"" << fmt_svg_coord(box.inner_h())
        << "\" fill=\"#F8FAFC\" stroke=\"#CBD5E1\" stroke-width=\"1\"/>\n";
    svg << "<text x=\"" << fmt_svg_coord(box.left + box.inner_w() * 0.5)
        << "\" y=\"" << fmt_svg_coord(box.top + box.inner_h() * 0.5)
        << "\" text-anchor=\"middle\" font-family=\"system-ui,sans-serif\" font-size=\"12\" fill=\"#94A3B8\">"
        << xml_escape(msg) << "</text>\n";
}

[[nodiscard]] bool has_legend_space(const PlotSpec& spec) {
    if (!spec.show_legend) return false;
    std::size_t named = 0;
    for (const auto& s : spec.series) {
        if (!s.name.empty()) ++named;
    }
    return named > 1;
}

void collect_xy_bounds(const PlotSpec& spec, bool include_zero_y,
                       double& x_min, double& x_max,
                       double& y_min, double& y_max,
                       bool& any_data) {
    x_min = std::numeric_limits<double>::infinity();
    x_max = -std::numeric_limits<double>::infinity();
    y_min = std::numeric_limits<double>::infinity();
    y_max = -std::numeric_limits<double>::infinity();
    any_data = false;

    for (const auto& s : spec.series) {
        const std::size_t n = s.y.size();
        for (std::size_t i = 0; i < n; ++i) {
            const double xv = (i < s.x.size()) ? s.x[i] : static_cast<double>(i + 1);
            const double yv = s.y[i];
            if (!std::isfinite(xv) || !std::isfinite(yv)) continue;
            x_min = std::min(x_min, xv);
            x_max = std::max(x_max, xv);
            y_min = std::min(y_min, yv);
            y_max = std::max(y_max, yv);
            if (i < s.lower.size() && std::isfinite(s.lower[i])) {
                y_min = std::min(y_min, s.lower[i]);
                y_max = std::max(y_max, s.lower[i]);
            }
            if (i < s.upper.size() && std::isfinite(s.upper[i])) {
                y_min = std::min(y_min, s.upper[i]);
                y_max = std::max(y_max, s.upper[i]);
            }
            any_data = true;
        }
    }
    if (any_data) {
        for (const auto& rl : spec.ref_lines) {
            if (!std::isfinite(rl.value)) continue;
            if (rl.horizontal) {
                y_min = std::min(y_min, rl.value);
                y_max = std::max(y_max, rl.value);
            } else {
                x_min = std::min(x_min, rl.value);
                x_max = std::max(x_max, rl.value);
            }
        }
        if (include_zero_y) {
            y_min = std::min(y_min, 0.0);
            y_max = std::max(y_max, 0.0);
        }
    }
    if (spec.has_x_bounds && std::isfinite(spec.x_min) && std::isfinite(spec.x_max)) {
        x_min = spec.x_min;
        x_max = spec.x_max;
    }
    if (spec.has_y_bounds && std::isfinite(spec.y_min) && std::isfinite(spec.y_max)) {
        y_min = spec.y_min;
        y_max = spec.y_max;
    }
}

void render_xy_plot(std::ostringstream& svg, const PlotBox& box, const PlotSpec& spec) {
    double x_min = 0.0, x_max = 1.0, y_min = 0.0, y_max = 1.0;
    bool any_data = false;
    const bool is_density = (spec.kind == PlotKind::DensityTrace);
    collect_xy_bounds(spec, is_density, x_min, x_max, y_min, y_max, any_data);
    if (!any_data) {
        svg_empty_notice(svg, box, "No data available");
        return;
    }

    NiceAxis x_ax = make_nice_axis(x_min, x_max, 6);
    NiceAxis y_ax = make_nice_axis(y_min, y_max, 6);
    if (spec.kind == PlotKind::Diagram) {
        // Plain geometry (cause-and-effect, Euler, scatterplot matrix, cube): no axes, and circles stay round.
        ShapeBounds b = shape_bounds(spec);
        const double dx = 0.05 * (b.x_max - b.x_min), dy = 0.08 * (b.y_max - b.y_min);
        b = {b.x_min - dx, b.x_max + dx, b.y_min - dy, b.y_max + dy};
        keep_aspect(b, 1.0, box.inner_w(), box.inner_h());
        x_ax.lo = b.x_min;
        x_ax.hi = b.x_max;
        y_ax.lo = b.y_min;
        y_ax.hi = b.y_max;
    } else {
        svg_draw_axes_grid(svg, box, x_ax, y_ax, spec.x_label, spec.y_label);
    }

    // Reference lines behind points
    svg_draw_ref_lines(svg, box, spec.ref_lines, x_ax.lo, x_ax.hi, y_ax.lo, y_ax.hi);

    // Find bubble size range if needed
    double size_min = std::numeric_limits<double>::infinity();
    double size_max = -std::numeric_limits<double>::infinity();
    if (spec.kind == PlotKind::Bubble) {
        for (const auto& s : spec.series) {
            for (double sz : s.size) {
                if (!std::isfinite(sz)) continue;
                size_min = std::min(size_min, sz);
                size_max = std::max(size_max, sz);
            }
        }
    }

    for (std::size_t si = 0; si < spec.series.size(); ++si) {
        const auto& s = spec.series[si];
        const std::string col = series_color(s, si);
        const std::size_t n = s.y.size();
        if (n == 0) continue;

        const bool use_line = s.show_line ||
                              s.kind == PlotKind::Line ||
                              s.kind == PlotKind::DensityTrace ||
                              spec.kind == PlotKind::Line ||
                              spec.kind == PlotKind::DensityTrace;
        const bool use_markers = s.show_markers &&
                                 s.kind != PlotKind::DensityTrace &&
                                 spec.kind != PlotKind::DensityTrace;

        // Confidence band / shaded density area
        if (s.kind == PlotKind::DensityTrace || spec.kind == PlotKind::DensityTrace) {
            std::ostringstream poly;
            bool first = true;
            double first_px = box.left;
            double last_px = box.left;
            for (std::size_t i = 0; i < n; ++i) {
                const double xv = (i < s.x.size()) ? s.x[i] : static_cast<double>(i + 1);
                const double yv = s.y[i];
                if (!std::isfinite(xv) || !std::isfinite(yv)) continue;
                const double px = box.x_to_px(xv, x_ax.lo, x_ax.hi);
                const double py = box.y_to_px(yv, y_ax.lo, y_ax.hi);
                if (first) {
                    first_px = px;
                    first = false;
                }
                last_px = px;
                poly << fmt_svg_coord(px) << "," << fmt_svg_coord(py) << " ";
            }
            if (!first) {
                const double base_py = box.y_to_px(0.0, y_ax.lo, y_ax.hi);
                svg << "<polygon points=\"" << fmt_svg_coord(first_px) << "," << fmt_svg_coord(base_py)
                    << " " << poly.str()
                    << fmt_svg_coord(last_px) << "," << fmt_svg_coord(base_py)
                    << "\" fill=\"" << xml_escape(col) << "\" fill-opacity=\"0.18\" stroke=\"none\"/>\n";
            }
        } else if (s.lower.size() == n && s.upper.size() == n &&
                   (spec.kind == PlotKind::ProbabilityPlot ||
                    spec.kind == PlotKind::QuantilePlot ||
                    spec.kind == PlotKind::Line)) {
            std::ostringstream upper_pts;
            std::vector<std::pair<double, double>> lower_pts;
            for (std::size_t i = 0; i < n; ++i) {
                const double xv = (i < s.x.size()) ? s.x[i] : static_cast<double>(i + 1);
                if (!std::isfinite(xv) || !std::isfinite(s.lower[i]) || !std::isfinite(s.upper[i])) continue;
                const double px = box.x_to_px(xv, x_ax.lo, x_ax.hi);
                upper_pts << fmt_svg_coord(px) << "," << fmt_svg_coord(box.y_to_px(s.upper[i], y_ax.lo, y_ax.hi)) << " ";
                lower_pts.emplace_back(px, box.y_to_px(s.lower[i], y_ax.lo, y_ax.hi));
            }
            if (!lower_pts.empty()) {
                svg << "<polygon points=\"" << upper_pts.str();
                for (auto it = lower_pts.rbegin(); it != lower_pts.rend(); ++it) {
                    svg << fmt_svg_coord(it->first) << "," << fmt_svg_coord(it->second) << " ";
                }
                svg << "\" fill=\"" << xml_escape(col) << "\" fill-opacity=\"0.12\" stroke=\"none\"/>\n";
            }
        }

        // Line segments (break on NaN)
        if (use_line) {
            std::ostringstream pts;
            auto flush_line = [&]() {
                const std::string str = pts.str();
                if (!str.empty()) {
                    svg << "<polyline fill=\"none\" stroke=\"" << xml_escape(col)
                        << "\" stroke-width=\"" << fmt_svg_coord(std::max(1.0, s.line_width))
                        << "\"" << dash_array(s.line_style)
                        << " points=\"" << str << "\"/>\n";
                    pts.str("");
                    pts.clear();
                }
            };
            for (std::size_t i = 0; i < n; ++i) {
                const double xv = (i < s.x.size()) ? s.x[i] : static_cast<double>(i + 1);
                const double yv = s.y[i];
                if (!std::isfinite(xv) || !std::isfinite(yv)) {
                    flush_line();
                    continue;
                }
                pts << fmt_svg_coord(box.x_to_px(xv, x_ax.lo, x_ax.hi)) << ","
                    << fmt_svg_coord(box.y_to_px(yv, y_ax.lo, y_ax.hi)) << " ";
            }
            flush_line();
        }

        // Error bars
        if (spec.kind == PlotKind::ErrorBar && s.lower.size() == n && s.upper.size() == n) {
            for (std::size_t i = 0; i < n; ++i) {
                const double xv = (i < s.x.size()) ? s.x[i] : static_cast<double>(i + 1);
                if (!std::isfinite(xv) || !std::isfinite(s.lower[i]) || !std::isfinite(s.upper[i])) continue;
                const double px = box.x_to_px(xv, x_ax.lo, x_ax.hi);
                const double py_lo = box.y_to_px(s.lower[i], y_ax.lo, y_ax.hi);
                const double py_hi = box.y_to_px(s.upper[i], y_ax.lo, y_ax.hi);
                svg << "<line x1=\"" << fmt_svg_coord(px) << "\" y1=\"" << fmt_svg_coord(py_lo)
                    << "\" x2=\"" << fmt_svg_coord(px) << "\" y2=\"" << fmt_svg_coord(py_hi)
                    << "\" stroke=\"" << xml_escape(col) << "\" stroke-width=\"1.4\"/>\n";
                svg << "<line x1=\"" << fmt_svg_coord(px - 4.0) << "\" y1=\"" << fmt_svg_coord(py_lo)
                    << "\" x2=\"" << fmt_svg_coord(px + 4.0) << "\" y2=\"" << fmt_svg_coord(py_lo)
                    << "\" stroke=\"" << xml_escape(col) << "\" stroke-width=\"1.4\"/>\n";
                svg << "<line x1=\"" << fmt_svg_coord(px - 4.0) << "\" y1=\"" << fmt_svg_coord(py_hi)
                    << "\" x2=\"" << fmt_svg_coord(px + 4.0) << "\" y2=\"" << fmt_svg_coord(py_hi)
                    << "\" stroke=\"" << xml_escape(col) << "\" stroke-width=\"1.4\"/>\n";
            }
        }

        // Markers
        if (use_markers) {
            const double base_r = std::clamp(s.marker_size * 0.65, 2.0, 8.0);
            for (std::size_t i = 0; i < n; ++i) {
                const double xv = (i < s.x.size()) ? s.x[i] : static_cast<double>(i + 1);
                const double yv = s.y[i];
                if (!std::isfinite(xv) || !std::isfinite(yv)) continue;
                double r = base_r;
                if (spec.kind == PlotKind::Bubble && i < s.size.size() &&
                    std::isfinite(s.size[i]) && size_max > size_min) {
                    const double frac = (s.size[i] - size_min) / (size_max - size_min);
                    r = 4.0 + frac * 16.0;
                }
                const double px = box.x_to_px(xv, x_ax.lo, x_ax.hi);
                const double py = box.y_to_px(yv, y_ax.lo, y_ax.hi);
                svg << "<circle cx=\"" << fmt_svg_coord(px) << "\" cy=\"" << fmt_svg_coord(py)
                    << "\" r=\"" << fmt_svg_coord(r)
                    << "\" fill=\"" << xml_escape(col)
                    << "\" fill-opacity=\"" << (spec.kind == PlotKind::Bubble ? "0.55" : "0.85")
                    << "\" stroke=\"#FFFFFF\" stroke-width=\"0.7\"/>\n";
            }
        }
    }

    // Diagrams carry captions as series without markers. Labels of points and lines stand beside them.
    if (spec.kind == PlotKind::Diagram) {
        for (const auto& s : spec.series) {
            const bool beside = s.show_markers || s.show_line;
            for (std::size_t i = 0; i < std::min({s.x.size(), s.y.size(), s.labels.size()}); ++i) {
                if (!std::isfinite(s.x[i]) || !std::isfinite(s.y[i]) || s.labels[i].empty()) continue;
                svg << "<text x=\"" << fmt_svg_coord(box.x_to_px(s.x[i], x_ax.lo, x_ax.hi) + (beside ? 6.0 : 0.0))
                    << "\" y=\"" << fmt_svg_coord(box.y_to_px(s.y[i], y_ax.lo, y_ax.hi) - (beside ? 5.0 : -3.5))
                    << "\" text-anchor=\"" << (beside ? "start" : "middle") << "\" font-family=\"system-ui,sans-serif\" font-size=\"10\" fill=\"#334155\" "
                    << "stroke=\"#FFFFFF\" stroke-width=\"3\" stroke-opacity=\"0.85\" paint-order=\"stroke\">"  // readable on lines
                    << xml_escape(s.labels[i]) << "</text>\n";
            }
        }
    }

    svg_draw_legend(svg, box, spec);
    svg_draw_annotations(svg, box, spec.annotations);
}

void render_control_chart(std::ostringstream& svg, const PlotBox& box, const PlotSpec& spec) {
    double x_min = 0.0, x_max = 1.0, y_min = 0.0, y_max = 1.0;
    bool any_data = false;
    collect_xy_bounds(spec, false, x_min, x_max, y_min, y_max, any_data);
    if (!any_data) {
        svg_empty_notice(svg, box, "No control chart data");
        return;
    }

    const NiceAxis x_ax = make_nice_axis(x_min, x_max, 6);
    const NiceAxis y_ax = make_nice_axis(y_min, y_max, 6);
    svg_draw_axes_grid(svg, box, x_ax, y_ax, spec.x_label, spec.y_label);
    svg_draw_ref_lines(svg, box, spec.ref_lines, x_ax.lo, x_ax.hi, y_ax.lo, y_ax.hi);

    // Determine flat UCL/LCL from ref_lines if present
    bool has_ucl = false, has_lcl = false;
    double flat_ucl = 0.0, flat_lcl = 0.0;
    for (const auto& rl : spec.ref_lines) {
        if (!rl.horizontal || !std::isfinite(rl.value)) continue;
        std::string lbl = rl.label;
        std::transform(lbl.begin(), lbl.end(), lbl.begin(),
                       [](char c) { return static_cast<char>(std::toupper(static_cast<unsigned char>(c))); });
        if (lbl.find("UCL") != std::string::npos) {
            has_ucl = true;
            flat_ucl = rl.value;
        } else if (lbl.find("LCL") != std::string::npos) {
            has_lcl = true;
            flat_lcl = rl.value;
        }
    }

    for (std::size_t si = 0; si < spec.series.size(); ++si) {
        const auto& s = spec.series[si];
        const std::string col = series_color(s, si);
        const std::size_t n = s.y.size();
        if (n == 0) continue;

        // Variable control limits (stepped lower/upper)
        if (s.lower.size() == n) {
            std::ostringstream lpts;
            for (std::size_t i = 0; i < n; ++i) {
                const double xv = (i < s.x.size()) ? s.x[i] : static_cast<double>(i + 1);
                if (!std::isfinite(xv) || !std::isfinite(s.lower[i])) continue;
                lpts << fmt_svg_coord(box.x_to_px(xv, x_ax.lo, x_ax.hi)) << ","
                     << fmt_svg_coord(box.y_to_px(s.lower[i], y_ax.lo, y_ax.hi)) << " ";
            }
            if (!lpts.str().empty()) {
                svg << "<polyline fill=\"none\" stroke=\"#DC2626\" stroke-width=\"1.2\" stroke-dasharray=\"5,3\" points=\""
                    << lpts.str() << "\"/>\n";
            }
        }
        if (s.upper.size() == n) {
            std::ostringstream upts;
            for (std::size_t i = 0; i < n; ++i) {
                const double xv = (i < s.x.size()) ? s.x[i] : static_cast<double>(i + 1);
                if (!std::isfinite(xv) || !std::isfinite(s.upper[i])) continue;
                upts << fmt_svg_coord(box.x_to_px(xv, x_ax.lo, x_ax.hi)) << ","
                     << fmt_svg_coord(box.y_to_px(s.upper[i], y_ax.lo, y_ax.hi)) << " ";
            }
            if (!upts.str().empty()) {
                svg << "<polyline fill=\"none\" stroke=\"#DC2626\" stroke-width=\"1.2\" stroke-dasharray=\"5,3\" points=\""
                    << upts.str() << "\"/>\n";
            }
        }

        // Data line
        std::ostringstream pts;
        for (std::size_t i = 0; i < n; ++i) {
            const double xv = (i < s.x.size()) ? s.x[i] : static_cast<double>(i + 1);
            if (!std::isfinite(xv) || !std::isfinite(s.y[i])) continue;
            pts << fmt_svg_coord(box.x_to_px(xv, x_ax.lo, x_ax.hi)) << ","
                << fmt_svg_coord(box.y_to_px(s.y[i], y_ax.lo, y_ax.hi)) << " ";
        }
        if (!pts.str().empty()) {
            svg << "<polyline fill=\"none\" stroke=\"" << xml_escape(col)
                << "\" stroke-width=\"1.6\" points=\"" << pts.str() << "\"/>\n";
        }

        // Points (highlight out-of-control points in alert red)
        for (std::size_t i = 0; i < n; ++i) {
            const double xv = (i < s.x.size()) ? s.x[i] : static_cast<double>(i + 1);
            const double yv = s.y[i];
            if (!std::isfinite(xv) || !std::isfinite(yv)) continue;
            bool ooc = false;
            if (i < s.upper.size() && std::isfinite(s.upper[i]) && yv > s.upper[i]) ooc = true;
            if (i < s.lower.size() && std::isfinite(s.lower[i]) && yv < s.lower[i]) ooc = true;
            if (has_ucl && yv > flat_ucl) ooc = true;
            if (has_lcl && yv < flat_lcl) ooc = true;

            const double px = box.x_to_px(xv, x_ax.lo, x_ax.hi);
            const double py = box.y_to_px(yv, y_ax.lo, y_ax.hi);
            svg << "<circle cx=\"" << fmt_svg_coord(px) << "\" cy=\"" << fmt_svg_coord(py)
                << "\" r=\"" << (ooc ? "4.5" : "3.0")
                << "\" fill=\"" << (ooc ? "#DC2626" : xml_escape(col))
                << "\" stroke=\"#FFFFFF\" stroke-width=\"0.9\"/>\n";
        }
    }

    svg_draw_legend(svg, box, spec);
    svg_draw_annotations(svg, box, spec.annotations);
}

void render_histogram(std::ostringstream& svg, const PlotBox& box, const PlotSpec& spec) {
    double x_min = 0.0, x_max = 1.0, y_min = 0.0, y_max = 1.0;
    bool any_data = false;
    collect_xy_bounds(spec, true, x_min, x_max, y_min, y_max, any_data);
    if (!any_data) {
        svg_empty_notice(svg, box, "No histogram data");
        return;
    }
    // lower and upper hold the class limits here, which are x values: only the heights count.
    const bool own_top = spec.has_y_bounds && std::isfinite(spec.y_max) && spec.y_max > 0.0;
    y_max = own_top ? spec.y_max : 0.0;
    for (const auto& s : spec.series) {
        for (double v : s.y) if (!own_top && std::isfinite(v)) y_max = std::max(y_max, v);
    }
    for (const auto& rl : spec.ref_lines) {
        if (!own_top && rl.horizontal && std::isfinite(rl.value)) y_max = std::max(y_max, rl.value);
    }

    // Expand X bounds slightly for bar width
    for (const auto& s : spec.series) {
        if (s.lower.size() == s.y.size() && s.upper.size() == s.y.size() && !s.y.empty()) {
            for (std::size_t i = 0; i < s.y.size(); ++i) {
                if (std::isfinite(s.lower[i])) x_min = std::min(x_min, s.lower[i]);
                if (std::isfinite(s.upper[i])) x_max = std::max(x_max, s.upper[i]);
            }
        } else if (s.x.size() >= 2) {
            const double bw = std::fabs(s.x[1] - s.x[0]);
            x_min = std::min(x_min, s.x.front() - bw * 0.5);
            x_max = std::max(x_max, s.x.back() + bw * 0.5);
        }
    }

    const NiceAxis x_ax = make_nice_axis(x_min, x_max, 6);
    const NiceAxis y_ax = make_nice_axis(0.0, y_max, 6);
    svg_draw_axes_grid(svg, box, x_ax, y_ax, spec.x_label, spec.y_label);

    const double base_py = box.y_to_px(0.0, y_ax.lo, y_ax.hi);

    for (std::size_t si = 0; si < spec.series.size(); ++si) {
        const auto& s = spec.series[si];
        const std::string col = series_color(s, si);
        const std::size_t n = s.y.size();
        if (n == 0) continue;

        const bool is_overlay = (s.kind == PlotKind::Line || s.kind == PlotKind::DensityTrace ||
                                 (s.show_line && si > 0));
        if (is_overlay) {
            std::ostringstream pts;
            for (std::size_t i = 0; i < n; ++i) {
                const double xv = (i < s.x.size()) ? s.x[i] : static_cast<double>(i);
                if (!std::isfinite(xv) || !std::isfinite(s.y[i])) continue;
                pts << fmt_svg_coord(box.x_to_px(xv, x_ax.lo, x_ax.hi)) << ","
                    << fmt_svg_coord(box.y_to_px(s.y[i], y_ax.lo, y_ax.hi)) << " ";
            }
            if (!pts.str().empty()) {
                svg << "<polyline fill=\"none\" stroke=\"" << xml_escape(col)
                    << "\" stroke-width=\"2.0\" points=\"" << pts.str() << "\"/>\n";
            }
            continue;
        }

        double default_bw = (x_ax.hi - x_ax.lo) / static_cast<double>(std::max<std::size_t>(1, n));
        if (s.x.size() >= 2) {
            const double diff = std::fabs(s.x[1] - s.x[0]);
            if (diff > 0.0) default_bw = diff;
        }

        for (std::size_t i = 0; i < n; ++i) {
            const double yv = s.y[i];
            if (!std::isfinite(yv)) continue;
            double x0 = 0.0, x1 = 0.0;
            if (i < s.lower.size() && i < s.upper.size() &&
                std::isfinite(s.lower[i]) && std::isfinite(s.upper[i])) {
                x0 = s.lower[i];
                x1 = s.upper[i];
            } else {
                const double xc = (i < s.x.size()) ? s.x[i] : (x_min + (static_cast<double>(i) + 0.5) * default_bw);
                x0 = xc - default_bw * 0.5;
                x1 = xc + default_bw * 0.5;
            }
            const double px0 = box.x_to_px(x0, x_ax.lo, x_ax.hi);
            const double px1 = box.x_to_px(x1, x_ax.lo, x_ax.hi);
            const double py = box.y_to_px(yv, y_ax.lo, y_ax.hi);
            const double bar_h = std::max(0.0, base_py - py);
            svg << "<rect x=\"" << fmt_svg_coord(std::min(px0, px1))
                << "\" y=\"" << fmt_svg_coord(py)
                << "\" width=\"" << fmt_svg_coord(std::max(1.0, std::fabs(px1 - px0) - 0.8))
                << "\" height=\"" << fmt_svg_coord(bar_h)
                << "\" fill=\"" << xml_escape(col)
                << "\" fill-opacity=\"0.75\" stroke=\"#FFFFFF\" stroke-width=\"0.8\"/>\n";
        }
    }

    svg_draw_ref_lines(svg, box, spec.ref_lines, x_ax.lo, x_ax.hi, y_ax.lo, y_ax.hi);
    svg_draw_legend(svg, box, spec);
    svg_draw_annotations(svg, box, spec.annotations);
}

void render_bar_chart(std::ostringstream& svg, const PlotBox& box, const PlotSpec& spec) {
    if (spec.series.empty()) {
        svg_empty_notice(svg, box, "No bar data");
        return;
    }
    const std::size_t n_ser = spec.series.size();
    const auto is_overlay = [&](std::size_t si) { return si > 0 && spec.series[si].show_line; };

    // Vertical extent of every bar. Stacked series share one slot per category; positive
    // and negative values stack separately unless the series states the segment ends itself.
    struct Segment { double lo; double hi; };
    std::size_t n_cats = 0;
    for (const auto& s : spec.series) n_cats = std::max({n_cats, s.y.size(), s.labels.size()});
    std::vector<double> pos(n_cats, 0.0), neg(n_cats, 0.0);
    std::vector<std::vector<Segment>> bars(n_ser);
    std::vector<std::size_t> slot(n_ser, 0);
    std::size_t n_slots = 0, stack_slot = n_ser;
    double y_min = 0.0, y_max = 0.0;
    bool any_val = false;
    const auto include = [&](double v) {
        if (!std::isfinite(v)) return;
        y_min = std::min(y_min, v);
        y_max = std::max(y_max, v);
        any_val = true;
    };
    for (std::size_t si = 0; si < n_ser; ++si) {
        const auto& s = spec.series[si];
        if (is_overlay(si)) {
            for (double v : s.y) include(v);
            continue;
        }
        if (!s.stacked) slot[si] = n_slots++;
        else if (stack_slot != n_ser) slot[si] = stack_slot;
        else slot[si] = stack_slot = n_slots++;
        const bool has_ends = s.stacked && s.lower.size() == s.y.size() && s.upper.size() == s.y.size();
        for (std::size_t ci = 0; ci < s.y.size(); ++ci) {
            const double v = s.y[ci];
            Segment seg{std::min(0.0, v), std::max(0.0, v)};
            if (has_ends) {
                seg = {s.lower[ci], s.upper[ci]};
            } else if (s.stacked && std::isfinite(v)) {
                double& edge = v >= 0.0 ? pos[ci] : neg[ci];
                seg = {std::min(edge, edge + v), std::max(edge, edge + v)};
                edge += v;
            }
            if (!std::isfinite(v)) seg = {v, v};
            include(seg.lo);
            include(seg.hi);
            bars[si].push_back(seg);
        }
    }
    if (n_cats == 0 || !any_val) {
        svg_empty_notice(svg, box, "No bar data");
        return;
    }

    const NiceAxis x_ax{0.0, static_cast<double>(n_cats), 1.0, {}};
    const NiceAxis y_ax = make_nice_axis(y_min, y_max, 6);
    svg_draw_axes_grid(svg, box, x_ax, y_ax, spec.x_label, spec.y_label, false);

    const double slot_w = box.inner_w() / static_cast<double>(n_cats);
    const double group_w = slot_w * 0.78;
    const double bar_w = group_w / static_cast<double>(std::max<std::size_t>(1, n_slots));

    for (std::size_t si = 0; si < n_ser; ++si) {
        const auto& s = spec.series[si];
        const std::string col = series_color(s, si);
        std::ostringstream line;
        for (std::size_t ci = 0; ci < s.y.size(); ++ci) {
            const double cx = box.left + (static_cast<double>(ci) + 0.5) * slot_w;
            if (is_overlay(si)) {
                if (std::isfinite(s.y[ci])) {
                    line << fmt_svg_coord(cx) << "," << fmt_svg_coord(box.y_to_px(s.y[ci], y_ax.lo, y_ax.hi)) << " ";
                }
                continue;
            }
            const Segment& seg = bars[si][ci];
            if (!std::isfinite(seg.lo) || !std::isfinite(seg.hi)) continue;
            if (s.stacked && seg.lo == seg.hi) continue;
            const double top_y = box.y_to_px(seg.hi, y_ax.lo, y_ax.hi);
            const double h = std::max(1.0, box.y_to_px(seg.lo, y_ax.lo, y_ax.hi) - top_y);
            svg << "<rect x=\"" << fmt_svg_coord(cx - group_w * 0.5 + static_cast<double>(slot[si]) * bar_w)
                << "\" y=\"" << fmt_svg_coord(top_y)
                << "\" width=\"" << fmt_svg_coord(std::max(1.0, bar_w - 1.5))
                << "\" height=\"" << fmt_svg_coord(h)
                << "\" fill=\"" << xml_escape(col)
                << "\" fill-opacity=\"0.85\"" << (s.stacked ? "" : " rx=\"2\"") << "/>\n";
        }
        if (!line.str().empty()) {
            svg << "<polyline fill=\"none\" stroke=\"" << xml_escape(col) << "\" stroke-width=\"2.0\""
                << dash_array(s.line_style) << " points=\"" << line.str() << "\"/>\n";
        }
    }

    // Category labels
    const std::size_t label_step = std::max<std::size_t>(1, (n_cats + 11) / 12);
    for (std::size_t ci = 0; ci < n_cats; ci += label_step) {
        std::string lbl;
        if (ci < spec.col_labels.size()) lbl = spec.col_labels[ci];
        else if (ci < spec.series[0].labels.size()) lbl = spec.series[0].labels[ci];
        else lbl = std::to_string(ci + 1);
        lbl = ellipsize(lbl, 12);
        const double cx = box.left + (static_cast<double>(ci) + 0.5) * slot_w;
        svg << "<text x=\"" << fmt_svg_coord(cx)
            << "\" y=\"" << fmt_svg_coord(box.top + box.inner_h() + 15.0)
            << "\" text-anchor=\"middle\" font-family=\"system-ui,sans-serif\" font-size=\"9.5\" fill=\"#475569\">"
            << xml_escape(lbl) << "</text>\n";
    }

    svg_draw_ref_lines(svg, box, spec.ref_lines, x_ax.lo, x_ax.hi, y_ax.lo, y_ax.hi);
    svg_draw_legend(svg, box, spec);
    svg_draw_annotations(svg, box, spec.annotations);
}

void render_pareto(std::ostringstream& svg, PlotBox box, const PlotSpec& spec) {
    box.right = std::max(box.right, 54.0);
    if (spec.series.empty() || spec.series[0].y.empty()) {
        svg_empty_notice(svg, box, "No Pareto data");
        return;
    }

    const auto& bar_s = spec.series[0];
    const std::size_t n = bar_s.y.size();
    double total = 0.0;
    for (double v : bar_s.y) {
        if (std::isfinite(v) && v > 0.0) {
            total += v;
        }
    }
    if (total <= 0.0) {
        svg_empty_notice(svg, box, "No positive Pareto values");
        return;
    }

    const NiceAxis x_ax{0.0, static_cast<double>(n), 1.0, {}};
    const NiceAxis y_ax = make_nice_axis(0.0, total, 6);
    svg_draw_axes_grid(svg, box, x_ax, y_ax, spec.x_label, spec.y_label, false);

    // Right Y-axis for cumulative %
    for (int pct = 0; pct <= 100; pct += 25) {
        const double py = box.y_to_px(static_cast<double>(pct), 0.0, 100.0);
        svg << "<text x=\"" << fmt_svg_coord(box.left + box.inner_w() + 6.0)
            << "\" y=\"" << fmt_svg_coord(py + 3.5)
            << "\" font-family=\"system-ui,sans-serif\" font-size=\"9.5\" fill=\"#DC2626\">"
            << pct << "%</text>\n";
    }

    const double slot_w = box.inner_w() / static_cast<double>(n);
    const double bar_w = slot_w * 0.72;
    const double zero_py = box.y_to_px(0.0, y_ax.lo, y_ax.hi);
    const std::string bar_col = series_color(bar_s, 0);

    std::vector<double> cum_pct;
    if (spec.series.size() >= 2 && spec.series[1].y.size() == n) {
        cum_pct = spec.series[1].y;
    } else {
        double running = 0.0;
        cum_pct.reserve(n);
        for (double v : bar_s.y) {
            if (std::isfinite(v) && v > 0.0) running += v;
            cum_pct.push_back(running / total * 100.0);
        }
    }

    std::ostringstream line_pts;
    for (std::size_t i = 0; i < n; ++i) {
        const double cx = box.left + (static_cast<double>(i) + 0.5) * slot_w;
        const double v = std::isfinite(bar_s.y[i]) ? bar_s.y[i] : 0.0;
        const double py = box.y_to_px(v, y_ax.lo, y_ax.hi);
        svg << "<rect x=\"" << fmt_svg_coord(cx - bar_w * 0.5)
            << "\" y=\"" << fmt_svg_coord(py)
            << "\" width=\"" << fmt_svg_coord(std::max(1.0, bar_w))
            << "\" height=\"" << fmt_svg_coord(std::max(0.0, zero_py - py))
            << "\" fill=\"" << xml_escape(bar_col) << "\" fill-opacity=\"0.82\" rx=\"2\"/>\n";

        if (i < bar_s.labels.size()) {
            const std::string lbl = ellipsize(bar_s.labels[i], 10);
            svg << "<text x=\"" << fmt_svg_coord(cx)
                << "\" y=\"" << fmt_svg_coord(box.top + box.inner_h() + 15.0)
                << "\" text-anchor=\"middle\" font-family=\"system-ui,sans-serif\" font-size=\"9.5\" fill=\"#475569\">"
                << xml_escape(lbl) << "</text>\n";
        }

        const double cpy = box.y_to_px(cum_pct[i], 0.0, 100.0);
        line_pts << fmt_svg_coord(cx) << "," << fmt_svg_coord(cpy) << " ";
    }

    svg << "<polyline fill=\"none\" stroke=\"#DC2626\" stroke-width=\"2.0\" points=\""
        << line_pts.str() << "\"/>\n";
    for (std::size_t i = 0; i < n; ++i) {
        const double cx = box.left + (static_cast<double>(i) + 0.5) * slot_w;
        const double cpy = box.y_to_px(cum_pct[i], 0.0, 100.0);
        svg << "<circle cx=\"" << fmt_svg_coord(cx) << "\" cy=\"" << fmt_svg_coord(cpy)
            << "\" r=\"3.2\" fill=\"#DC2626\" stroke=\"#FFFFFF\" stroke-width=\"0.8\"/>\n";
    }
    svg_draw_annotations(svg, box, spec.annotations);
}

struct ComputedBoxStats {
    double whisker_lo{0.0};
    double q1{0.0};
    double median{0.0};
    double q3{0.0};
    double whisker_hi{0.0};
    double mean{0.0};
    std::vector<double> outliers;
    std::vector<std::pair<double, double>> density;  // violin outline: value, density
    std::string label;
    std::string color;
    double x{0.0};  // position stated by the procedure; overlay series refer to it
};

[[nodiscard]] double linear_quantile(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) return 0.0;
    if (sorted.size() == 1) return sorted.front();
    const double idx = p * static_cast<double>(sorted.size() - 1);
    const auto lo = static_cast<std::size_t>(std::floor(idx));
    const auto hi = std::min(sorted.size() - 1, lo + 1);
    const double frac = idx - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

void render_box_whisker(std::ostringstream& svg, const PlotBox& box, const PlotSpec& spec) {
    std::vector<ComputedBoxStats> boxes;
    double max_density = 0.0;
    // Once a series says it is a box, the others (outside points, means) are drawn over the boxes.
    const auto is_box = [](const PlotSeries& s) {
        return s.kind == PlotKind::BoxWhisker || s.kind == PlotKind::Violin;
    };
    const bool typed = std::any_of(spec.series.begin(), spec.series.end(), is_box);
    for (std::size_t si = 0; si < spec.series.size(); ++si) {
        const auto& s = spec.series[si];
        if (typed && !is_box(s)) continue;
        const std::string col = series_color(s, si);

        // Pre-computed summary boxes: lower = Q1, upper = Q3, extra = median, size/z = whisker
        // ends (or extra[1], extra[2] when there is a single box).
        if (!s.lower.empty() && s.lower.size() == s.upper.size() &&
            s.extra.size() >= s.lower.size()) {
            for (std::size_t i = 0; i < s.lower.size(); ++i) {
                if (!std::isfinite(s.lower[i]) || !std::isfinite(s.upper[i]) ||
                    !std::isfinite(s.extra[i])) {
                    continue;
                }
                ComputedBoxStats bs;
                bs.q1 = s.lower[i];
                bs.q3 = s.upper[i];
                bs.median = s.extra[i];
                bs.mean = (i < s.y.size() && std::isfinite(s.y[i])) ? s.y[i] : bs.median;
                bs.whisker_lo = (i < s.size.size() && std::isfinite(s.size[i])) ? s.size[i] : bs.q1;
                bs.whisker_hi = (i < s.z.size() && std::isfinite(s.z[i])) ? s.z[i] : bs.q3;
                if (s.lower.size() == 1 && s.extra.size() >= 3 &&
                    std::isfinite(s.extra[1]) && std::isfinite(s.extra[2])) {
                    bs.whisker_lo = s.extra[1];
                    bs.whisker_hi = s.extra[2];
                }
                bs.whisker_lo = std::min(bs.whisker_lo, bs.q1);
                bs.whisker_hi = std::max(bs.whisker_hi, bs.q3);
                if (i < s.labels.size()) bs.label = s.labels[i];
                else if (i < spec.col_labels.size()) bs.label = spec.col_labels[i];
                else if (!s.name.empty() && s.lower.size() == 1) bs.label = s.name;
                else bs.label = "G" + std::to_string(i + 1);
                bs.color = col;
                bs.x = (s.x.size() == s.lower.size()) ? s.x[i] : static_cast<double>(boxes.size() + 1);
                // The density trace of a violin: x = value, y = density.
                if (spec.kind == PlotKind::Violin && s.lower.size() == 1 && s.x.size() > 2 &&
                    s.x.size() == s.y.size()) {
                    for (std::size_t k = 0; k < s.x.size(); ++k) {
                        if (!std::isfinite(s.x[k]) || !std::isfinite(s.y[k])) continue;
                        bs.density.emplace_back(s.x[k], std::max(0.0, s.y[k]));
                        max_density = std::max(max_density, s.y[k]);
                    }
                }
                boxes.push_back(std::move(bs));
            }
            continue;
        }

        // Compute box stats directly from raw y values
        std::vector<double> vals;
        vals.reserve(s.y.size());
        for (double v : s.y) {
            if (std::isfinite(v)) vals.push_back(v);
        }
        if (vals.empty()) continue;
        std::sort(vals.begin(), vals.end());
        ComputedBoxStats bs;
        bs.q1 = linear_quantile(vals, 0.25);
        bs.median = linear_quantile(vals, 0.5);
        bs.q3 = linear_quantile(vals, 0.75);
        const double iqr = bs.q3 - bs.q1;
        const double lo_fence = bs.q1 - 1.5 * iqr;
        const double hi_fence = bs.q3 + 1.5 * iqr;
        bs.whisker_lo = bs.q1;
        bs.whisker_hi = bs.q3;
        double sum = 0.0;
        for (double v : vals) {
            sum += v;
            if (v < lo_fence || v > hi_fence) {
                bs.outliers.push_back(v);
            } else {
                bs.whisker_lo = std::min(bs.whisker_lo, v);
                bs.whisker_hi = std::max(bs.whisker_hi, v);
            }
        }
        bs.mean = sum / static_cast<double>(vals.size());
        bs.label = s.name.empty() ? ("G" + std::to_string(si + 1)) : s.name;
        bs.color = col;
        bs.x = static_cast<double>(boxes.size() + 1);
        boxes.push_back(std::move(bs));
    }

    if (boxes.empty()) {
        svg_empty_notice(svg, box, "No box plot data");
        return;
    }

    double y_min = std::numeric_limits<double>::infinity();
    double y_max = -std::numeric_limits<double>::infinity();
    for (const auto& b : boxes) {
        y_min = std::min(y_min, b.whisker_lo);
        y_max = std::max(y_max, b.whisker_hi);
        for (double o : b.outliers) {
            y_min = std::min(y_min, o);
            y_max = std::max(y_max, o);
        }
        for (const auto& [value, density] : b.density) {
            y_min = std::min(y_min, value);
            y_max = std::max(y_max, value);
        }
    }
    if (typed) {
        for (const auto& s : spec.series) {
            if (is_box(s)) continue;
            for (double v : s.y) {
                if (!std::isfinite(v)) continue;
                y_min = std::min(y_min, v);
                y_max = std::max(y_max, v);
            }
        }
    }
    for (const auto& rl : spec.ref_lines) {
        if (rl.horizontal && std::isfinite(rl.value)) {
            y_min = std::min(y_min, rl.value);
            y_max = std::max(y_max, rl.value);
        }
    }

    const NiceAxis x_ax{0.0, static_cast<double>(boxes.size()), 1.0, {}};
    const NiceAxis y_ax = make_nice_axis(y_min, y_max, 6);
    svg_draw_axes_grid(svg, box, x_ax, y_ax, spec.x_label, spec.y_label, false);
    svg_draw_ref_lines(svg, box, spec.ref_lines, x_ax.lo, x_ax.hi, y_ax.lo, y_ax.hi);

    const double slot_w = box.inner_w() / static_cast<double>(boxes.size());
    const double box_w = std::min(56.0, slot_w * 0.5);

    for (std::size_t i = 0; i < boxes.size(); ++i) {
        const auto& b = boxes[i];
        const double cx = box.left + (static_cast<double>(i) + 0.5) * slot_w;
        const bool violin = !b.density.empty() && max_density > 0.0;
        const double bw = violin ? box_w * 0.25 : box_w;
        if (violin) {
            const double half = std::min(110.0, slot_w * 0.42);
            svg << "<polygon class=\"st-violin\" points=\"";
            for (const auto& [value, density] : b.density) {
                svg << fmt_svg_coord(cx + half * density / max_density) << ","
                    << fmt_svg_coord(box.y_to_px(value, y_ax.lo, y_ax.hi)) << " ";
            }
            for (auto it = b.density.rbegin(); it != b.density.rend(); ++it) {
                svg << fmt_svg_coord(cx - half * it->second / max_density) << ","
                    << fmt_svg_coord(box.y_to_px(it->first, y_ax.lo, y_ax.hi)) << " ";
            }
            svg << "\" fill=\"" << xml_escape(b.color) << "\" fill-opacity=\"0.25\" stroke=\""
                << xml_escape(b.color) << "\" stroke-width=\"1.2\"/>\n";
        }
        const double y_wlo = box.y_to_px(b.whisker_lo, y_ax.lo, y_ax.hi);
        const double y_q1 = box.y_to_px(b.q1, y_ax.lo, y_ax.hi);
        const double y_med = box.y_to_px(b.median, y_ax.lo, y_ax.hi);
        const double y_q3 = box.y_to_px(b.q3, y_ax.lo, y_ax.hi);
        const double y_whi = box.y_to_px(b.whisker_hi, y_ax.lo, y_ax.hi);

        // Whisker vertical stem + caps
        svg << "<line x1=\"" << fmt_svg_coord(cx) << "\" y1=\"" << fmt_svg_coord(y_wlo)
            << "\" x2=\"" << fmt_svg_coord(cx) << "\" y2=\"" << fmt_svg_coord(y_q1)
            << "\" stroke=\"" << xml_escape(b.color) << "\" stroke-width=\"1.4\"/>\n";
        svg << "<line x1=\"" << fmt_svg_coord(cx) << "\" y1=\"" << fmt_svg_coord(y_q3)
            << "\" x2=\"" << fmt_svg_coord(cx) << "\" y2=\"" << fmt_svg_coord(y_whi)
            << "\" stroke=\"" << xml_escape(b.color) << "\" stroke-width=\"1.4\"/>\n";
        svg << "<line x1=\"" << fmt_svg_coord(cx - bw * 0.25) << "\" y1=\"" << fmt_svg_coord(y_wlo)
            << "\" x2=\"" << fmt_svg_coord(cx + bw * 0.25) << "\" y2=\"" << fmt_svg_coord(y_wlo)
            << "\" stroke=\"" << xml_escape(b.color) << "\" stroke-width=\"1.4\"/>\n";
        svg << "<line x1=\"" << fmt_svg_coord(cx - bw * 0.25) << "\" y1=\"" << fmt_svg_coord(y_whi)
            << "\" x2=\"" << fmt_svg_coord(cx + bw * 0.25) << "\" y2=\"" << fmt_svg_coord(y_whi)
            << "\" stroke=\"" << xml_escape(b.color) << "\" stroke-width=\"1.4\"/>\n";

        // Box body
        svg << "<rect x=\"" << fmt_svg_coord(cx - bw * 0.5)
            << "\" y=\"" << fmt_svg_coord(y_q3)
            << "\" width=\"" << fmt_svg_coord(bw)
            << "\" height=\"" << fmt_svg_coord(std::max(1.5, y_q1 - y_q3))
            << "\" fill=\"" << xml_escape(b.color) << "\" fill-opacity=\"0.28\""
            << " stroke=\"" << xml_escape(b.color) << "\" stroke-width=\"1.6\" rx=\"2\"/>\n";

        // Median line
        svg << "<line x1=\"" << fmt_svg_coord(cx - bw * 0.5) << "\" y1=\"" << fmt_svg_coord(y_med)
            << "\" x2=\"" << fmt_svg_coord(cx + bw * 0.5) << "\" y2=\"" << fmt_svg_coord(y_med)
            << "\" stroke=\"" << xml_escape(b.color) << "\" stroke-width=\"2.4\"/>\n";

        // Outliers
        for (double o : b.outliers) {
            svg << "<circle cx=\"" << fmt_svg_coord(cx)
                << "\" cy=\"" << fmt_svg_coord(box.y_to_px(o, y_ax.lo, y_ax.hi))
                << "\" r=\"3.2\" fill=\"none\" stroke=\"#DC2626\" stroke-width=\"1.4\"/>\n";
        }

        // Group label
        svg << "<text x=\"" << fmt_svg_coord(cx)
            << "\" y=\"" << fmt_svg_coord(box.top + box.inner_h() + 16.0)
            << "\" text-anchor=\"middle\" font-family=\"system-ui,sans-serif\" font-size=\"10\" fill=\"#475569\">"
            << xml_escape(b.label) << "</text>\n";
    }

    // Outside points, group means and other series placed on the boxes' x positions
    for (std::size_t si = 0; typed && si < spec.series.size(); ++si) {
        const auto& s = spec.series[si];
        if (is_box(s)) continue;
        const std::string col = series_color(s, si);
        std::ostringstream line;
        for (std::size_t i = 0; i < std::min(s.x.size(), s.y.size()); ++i) {
            if (!std::isfinite(s.x[i]) || !std::isfinite(s.y[i])) continue;
            std::size_t nearest = 0;
            for (std::size_t k = 1; k < boxes.size(); ++k) {
                if (std::fabs(boxes[k].x - s.x[i]) < std::fabs(boxes[nearest].x - s.x[i])) nearest = k;
            }
            const double offset = std::clamp(s.x[i] - boxes[nearest].x, -0.5, 0.5);
            const double px = box.left + (static_cast<double>(nearest) + 0.5 + offset) * slot_w;
            const double py = box.y_to_px(s.y[i], y_ax.lo, y_ax.hi);
            line << fmt_svg_coord(px) << "," << fmt_svg_coord(py) << " ";
            if (s.show_markers) {
                svg << "<circle cx=\"" << fmt_svg_coord(px) << "\" cy=\"" << fmt_svg_coord(py)
                    << "\" r=\"3.2\" fill=\"none\" stroke=\"" << xml_escape(col) << "\" stroke-width=\"1.4\"/>\n";
            }
        }
        if (s.show_line && !line.str().empty()) {
            svg << "<polyline fill=\"none\" stroke=\"" << xml_escape(col) << "\" stroke-width=\"1.6\""
                << dash_array(s.line_style) << " points=\"" << line.str() << "\"/>\n";
        }
    }
    svg_draw_annotations(svg, box, spec.annotations);
}

[[nodiscard]] std::string heat_color(double t, bool diverging) {
    t = std::clamp(t, 0.0, 1.0);
    int r = 0, g = 0, b = 0;
    if (diverging) {
        // Blue (#2563EB) -> White (#F8FAFC) -> Red (#DC2626)
        if (t < 0.5) {
            const double u = t * 2.0;
            r = static_cast<int>(std::lround(37.0 + u * (248.0 - 37.0)));
            g = static_cast<int>(std::lround(99.0 + u * (250.0 - 99.0)));
            b = static_cast<int>(std::lround(235.0 + u * (252.0 - 235.0)));
        } else {
            const double u = (t - 0.5) * 2.0;
            r = static_cast<int>(std::lround(248.0 + u * (220.0 - 248.0)));
            g = static_cast<int>(std::lround(250.0 + u * (38.0 - 250.0)));
            b = static_cast<int>(std::lround(252.0 + u * (38.0 - 252.0)));
        }
    } else {
        // Light slate (#EFF6FF) -> Deep blue (#1E3A8A)
        r = static_cast<int>(std::lround(239.0 + t * (30.0 - 239.0)));
        g = static_cast<int>(std::lround(246.0 + t * (58.0 - 246.0)));
        b = static_cast<int>(std::lround(255.0 + t * (138.0 - 255.0)));
    }
    std::ostringstream oss;
    oss << "rgb(" << r << "," << g << "," << b << ")";
    return oss.str();
}

void render_heatmap(std::ostringstream& svg, PlotBox box, const PlotSpec& spec) {
    const std::size_t nrows = spec.matrix.size();
    std::size_t ncols = 0;
    for (const auto& row : spec.matrix) ncols = std::max(ncols, row.size());
    if (nrows == 0 || ncols == 0) {
        svg_empty_notice(svg, box, "No matrix data");
        return;
    }

    box.left = std::max(box.left, 82.0);
    box.right = std::max(box.right, 64.0);
    box.bottom = std::max(box.bottom, 64.0);

    double v_min = std::numeric_limits<double>::infinity();
    double v_max = -std::numeric_limits<double>::infinity();
    for (const auto& row : spec.matrix) {
        for (double v : row) {
            if (!std::isfinite(v)) continue;
            v_min = std::min(v_min, v);
            v_max = std::max(v_max, v);
        }
    }
    if (!std::isfinite(v_min)) {
        svg_empty_notice(svg, box, "No finite matrix values");
        return;
    }
    if (spec.has_z_bounds && spec.z_max > spec.z_min) {
        v_min = spec.z_min;
        v_max = spec.z_max;
    }
    const bool diverging = (v_min < 0.0 && v_max > 0.0);
    if (diverging) {
        const double mx = std::max(std::fabs(v_min), std::fabs(v_max));
        v_min = -mx;
        v_max = mx;
    }
    const double span = (v_max > v_min) ? (v_max - v_min) : 1.0;

    const double cw = box.inner_w() / static_cast<double>(ncols);
    const double ch = box.inner_h() / static_cast<double>(nrows);
    const bool show_vals = (nrows <= 14 && ncols <= 14);

    for (std::size_t r = 0; r < nrows; ++r) {
        for (std::size_t c = 0; c < ncols; ++c) {
            const double x = box.left + static_cast<double>(c) * cw;
            const double y = box.top + static_cast<double>(r) * ch;
            if (r == c && !spec.show_diagonal) {
                svg << "<rect x=\"" << fmt_svg_coord(x) << "\" y=\"" << fmt_svg_coord(y)
                    << "\" width=\"" << fmt_svg_coord(cw) << "\" height=\"" << fmt_svg_coord(ch)
                    << "\" fill=\"#FFFFFF\" stroke=\"#E2E8F0\" stroke-width=\"1\"/>\n";
                continue;
            }
            if (c >= spec.matrix[r].size() || !std::isfinite(spec.matrix[r][c])) {
                svg << "<rect x=\"" << fmt_svg_coord(x) << "\" y=\"" << fmt_svg_coord(y)
                    << "\" width=\"" << fmt_svg_coord(cw) << "\" height=\"" << fmt_svg_coord(ch)
                    << "\" fill=\"#F1F5F9\" stroke=\"#FFFFFF\" stroke-width=\"1\"/>\n";
                continue;
            }
            const double v = spec.matrix[r][c];
            const double t = (v - v_min) / span;
            svg << "<rect x=\"" << fmt_svg_coord(x) << "\" y=\"" << fmt_svg_coord(y)
                << "\" width=\"" << fmt_svg_coord(cw) << "\" height=\"" << fmt_svg_coord(ch)
                << "\" fill=\"" << heat_color(t, diverging)
                << "\" stroke=\"#FFFFFF\" stroke-width=\"1\"/>\n";
            const bool crossed = r < spec.crossed_cells.size() && c < spec.crossed_cells[r].size() && spec.crossed_cells[r][c];
            if (crossed ? std::min(cw, ch) >= 9.0 : show_vals && spec.show_cell_values) {
                const bool dark_bg = diverging ? (t < 0.22 || t > 0.78) : (t > 0.58);
                svg << "<text x=\"" << fmt_svg_coord(x + cw * 0.5)
                    << "\" y=\"" << fmt_svg_coord(y + ch * 0.5 + 3.5)
                    << "\" text-anchor=\"middle\" font-family=\"system-ui,sans-serif\" font-size=\"9.5\" fill=\""
                    << (dark_bg ? "#FFFFFF" : "#0F172A") << "\">"
                    << (crossed ? "X" : xml_escape(spec.cell_decimals >= 0 ? fmt_fixed(v, spec.cell_decimals) : fmt_label(v, 3))) << "</text>\n";
            }
        }
    }

    // Row labels
    for (std::size_t r = 0; r < std::min(nrows, spec.row_labels.size()); ++r) {
        std::string lbl = spec.row_labels[r];
        lbl = ellipsize(lbl, 12);
        svg << "<text x=\"" << fmt_svg_coord(box.left - 8.0)
            << "\" y=\"" << fmt_svg_coord(box.top + (static_cast<double>(r) + 0.5) * ch + 3.5)
            << "\" text-anchor=\"end\" font-family=\"system-ui,sans-serif\" font-size=\"9.5\" fill=\"#475569\">"
            << xml_escape(lbl) << "</text>\n";
    }
    // Col labels
    for (std::size_t c = 0; c < std::min(ncols, spec.col_labels.size()); ++c) {
        std::string lbl = spec.col_labels[c];
        lbl = ellipsize(lbl, 12);
        svg << "<text x=\"" << fmt_svg_coord(box.left + (static_cast<double>(c) + 0.5) * cw)
            << "\" y=\"" << fmt_svg_coord(box.top + box.inner_h() + 16.0)
            << "\" text-anchor=\"middle\" font-family=\"system-ui,sans-serif\" font-size=\"9.5\" fill=\"#475569\">"
            << xml_escape(lbl) << "</text>\n";
    }

    // Colorbar legend
    const double cb_x = box.left + box.inner_w() + 14.0;
    const double cb_w = 14.0;
    const int steps = 20;
    for (int i = 0; i < steps; ++i) {
        const double t = 1.0 - static_cast<double>(i) / static_cast<double>(steps - 1);
        const double sy = box.top + static_cast<double>(i) * (box.inner_h() / static_cast<double>(steps));
        const double sh = box.inner_h() / static_cast<double>(steps) + 0.5;
        svg << "<rect x=\"" << fmt_svg_coord(cb_x) << "\" y=\"" << fmt_svg_coord(sy)
            << "\" width=\"" << fmt_svg_coord(cb_w) << "\" height=\"" << fmt_svg_coord(sh)
            << "\" fill=\"" << heat_color(t, diverging) << "\" stroke=\"none\"/>\n";
    }
    svg << "<text x=\"" << fmt_svg_coord(cb_x + cb_w + 4.0) << "\" y=\"" << fmt_svg_coord(box.top + 8.0)
        << "\" font-family=\"system-ui,sans-serif\" font-size=\"9\" fill=\"#475569\">"
        << xml_escape(fmt_label(v_max, 3)) << "</text>\n";
    svg << "<text x=\"" << fmt_svg_coord(cb_x + cb_w + 4.0)
        << "\" y=\"" << fmt_svg_coord(box.top + box.inner_h())
        << "\" font-family=\"system-ui,sans-serif\" font-size=\"9\" fill=\"#475569\">"
        << xml_escape(fmt_label(v_min, 3)) << "</text>\n";
}

void render_pie(std::ostringstream& svg, const PlotBox& box, const PlotSpec& spec) {
    if (spec.series.empty() || spec.series[0].y.empty()) {
        svg_empty_notice(svg, box, "No pie data");
        return;
    }
    const auto& s = spec.series[0];
    double total = 0.0;
    for (double v : s.y) {
        if (std::isfinite(v) && v > 0.0) total += v;
    }
    if (total <= 0.0) {
        svg_empty_notice(svg, box, "No positive pie values");
        return;
    }

    const double cx = box.left + box.inner_w() * 0.36;
    const double cy = box.top + box.inner_h() * 0.5;
    const double radius = std::min(box.inner_w() * 0.33, box.inner_h() * 0.44);

    double angle = -kPi * 0.5;
    double leg_y = box.top + 16.0;
    const double leg_x = cx + radius + 34.0;

    for (std::size_t i = 0; i < s.y.size(); ++i) {
        const double v = s.y[i];
        if (!std::isfinite(v) || v <= 0.0) continue;
        const double frac = v / total;
        const double sweep = frac * 2.0 * kPi;
        const std::string col = std::string(kPalette[i % kPalette.size()]);

        if (frac >= 0.9999) {
            svg << "<circle cx=\"" << fmt_svg_coord(cx) << "\" cy=\"" << fmt_svg_coord(cy)
                << "\" r=\"" << fmt_svg_coord(radius) << "\" fill=\"" << col
                << "\" stroke=\"#FFFFFF\" stroke-width=\"1.5\"/>\n";
        } else {
            const double x1 = cx + radius * std::cos(angle);
            const double y1 = cy + radius * std::sin(angle);
            const double x2 = cx + radius * std::cos(angle + sweep);
            const double y2 = cy + radius * std::sin(angle + sweep);
            const int large_arc = (sweep > kPi) ? 1 : 0;
            svg << "<path d=\"M " << fmt_svg_coord(cx) << " " << fmt_svg_coord(cy)
                << " L " << fmt_svg_coord(x1) << " " << fmt_svg_coord(y1)
                << " A " << fmt_svg_coord(radius) << " " << fmt_svg_coord(radius)
                << " 0 " << large_arc << " 1 "
                << fmt_svg_coord(x2) << " " << fmt_svg_coord(y2)
                << " Z\" fill=\"" << col << "\" stroke=\"#FFFFFF\" stroke-width=\"1.5\"/>\n";
        }

        const std::string lbl = (i < s.labels.size()) ? s.labels[i] : ("Slice " + std::to_string(i + 1));
        if (leg_y < box.top + box.inner_h()) {
            svg << "<rect x=\"" << fmt_svg_coord(leg_x) << "\" y=\"" << fmt_svg_coord(leg_y - 9.0)
                << "\" width=\"11\" height=\"11\" rx=\"2\" fill=\"" << col << "\"/>\n";
            std::ostringstream entry;
            entry << lbl << " (" << fmt_label(frac * 100.0, 3) << "%)";
            svg << "<text x=\"" << fmt_svg_coord(leg_x + 17.0) << "\" y=\"" << fmt_svg_coord(leg_y)
                << "\" font-family=\"system-ui,sans-serif\" font-size=\"10.5\" fill=\"#334155\">"
                << xml_escape(entry.str()) << "</text>\n";
            leg_y += 18.0;
        }
        angle += sweep;
    }
}

// --- Small drawing helpers for the geometric plots below --------------------

using Points = std::vector<std::pair<double, double>>;  // pixel coordinates

void svg_text(std::ostringstream& svg, double x, double y, std::string_view text,
              std::string_view anchor = "middle", double font_size = 10.0) {
    if (text.empty()) return;
    svg << "<text x=\"" << fmt_svg_coord(x) << "\" y=\"" << fmt_svg_coord(y)
        << "\" text-anchor=\"" << anchor
        << "\" font-family=\"system-ui,sans-serif\" font-size=\"" << font_size << "\" fill=\"#475569\">"
        << xml_escape(text) << "</text>\n";
}

void svg_line(std::ostringstream& svg, double x1, double y1, double x2, double y2,
              std::string_view color, double width = 1.0) {
    svg << "<line x1=\"" << fmt_svg_coord(x1) << "\" y1=\"" << fmt_svg_coord(y1)
        << "\" x2=\"" << fmt_svg_coord(x2) << "\" y2=\"" << fmt_svg_coord(y2)
        << "\" stroke=\"" << xml_escape(color) << "\" stroke-width=\"" << fmt_svg_coord(width) << "\"/>\n";
}

void svg_circle(std::ostringstream& svg, double x, double y, double r,
                std::string_view fill, std::string_view stroke) {
    svg << "<circle cx=\"" << fmt_svg_coord(x) << "\" cy=\"" << fmt_svg_coord(y)
        << "\" r=\"" << fmt_svg_coord(r) << "\" fill=\"" << xml_escape(fill)
        << "\" stroke=\"" << xml_escape(stroke) << "\" stroke-width=\"0.8\"/>\n";
}

void svg_points(std::ostringstream& svg, const Points& pts) {
    svg << " points=\"";
    for (std::size_t i = 0; i < pts.size(); ++i) {
        if (i > 0) svg << " ";
        svg << fmt_svg_coord(pts[i].first) << "," << fmt_svg_coord(pts[i].second);
    }
    svg << "\"";
}

void svg_polygon(std::ostringstream& svg, const Points& pts, std::string_view cls,
                 std::string_view fill, double opacity, std::string_view stroke, double width) {
    if (pts.empty()) return;
    svg << "<polygon class=\"" << cls << "\"";
    svg_points(svg, pts);
    svg << " fill=\"" << xml_escape(fill) << "\" fill-opacity=\"" << fmt_svg_coord(opacity)
        << "\" stroke=\"" << xml_escape(stroke) << "\" stroke-width=\"" << fmt_svg_coord(width) << "\"/>\n";
}

void svg_polyline(std::ostringstream& svg, const Points& pts, const PlotSeries& s, std::string_view color) {
    if (pts.size() < 2) return;
    svg << "<polyline fill=\"none\" stroke=\"" << xml_escape(color)
        << "\" stroke-width=\"" << fmt_svg_coord(std::max(1.0, s.line_width)) << "\""
        << dash_array(s.line_style);
    svg_points(svg, pts);
    svg << "/>\n";
}

// Floating bars: each bar spans the running total before and after its step.
void render_waterfall(std::ostringstream& svg, const PlotBox& box, const PlotSpec& spec) {
    if (spec.series.empty() || spec.series[0].y.empty()) {
        svg_empty_notice(svg, box, "No waterfall data");
        return;
    }
    const auto& s = spec.series[0];
    const std::size_t n = s.y.size();
    std::vector<double> lo(n, 0.0), hi(n, 0.0);
    double running = 0.0, y_min = 0.0, y_max = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double start = running;
        if (std::isfinite(s.y[i])) running += s.y[i];
        lo[i] = std::min(start, running);
        hi[i] = std::max(start, running);
        if (s.lower.size() == n && s.upper.size() == n &&
            std::isfinite(s.lower[i]) && std::isfinite(s.upper[i])) {
            lo[i] = s.lower[i];
            hi[i] = s.upper[i];
        }
        y_min = std::min(y_min, lo[i]);
        y_max = std::max(y_max, hi[i]);
    }
    const NiceAxis x_ax{0.0, static_cast<double>(n), 1.0, {}};
    const NiceAxis y_ax = make_nice_axis(y_min, y_max, 6);
    svg_draw_axes_grid(svg, box, x_ax, y_ax, spec.x_label, spec.y_label, false);

    const double slot_w = box.inner_w() / static_cast<double>(n);
    const double bar_w = std::max(1.0, slot_w * 0.68);
    const std::size_t label_step = (n + 11) / 12;
    for (std::size_t i = 0; i < n; ++i) {
        const double cx = box.left + (static_cast<double>(i) + 0.5) * slot_w;
        const double top_y = box.y_to_px(hi[i], y_ax.lo, y_ax.hi);
        const double bottom_y = box.y_to_px(lo[i], y_ax.lo, y_ax.hi);
        svg << "<rect class=\"st-waterfall\" x=\"" << fmt_svg_coord(cx - bar_w * 0.5)
            << "\" y=\"" << fmt_svg_coord(top_y) << "\" width=\"" << fmt_svg_coord(bar_w)
            << "\" height=\"" << fmt_svg_coord(std::max(1.0, bottom_y - top_y))
            << "\" fill=\"" << (s.y[i] < 0.0 ? "#DC2626" : "#059669") << "\" fill-opacity=\"0.85\"/>\n";
        if (i % label_step == 0) {
            svg_text(svg, cx, box.top + box.inner_h() + 15.0,
                     i < s.labels.size() ? ellipsize(s.labels[i], 12) : std::to_string(i + 1));
        }
    }
    svg_draw_ref_lines(svg, box, spec.ref_lines, x_ax.lo, x_ax.hi, y_ax.lo, y_ax.hi);
    svg_draw_annotations(svg, box, spec.annotations);
}

// upper = high, lower = low, y = close, extra = open (optional).
void render_candlestick(std::ostringstream& svg, const PlotBox& box, const PlotSpec& spec) {
    double x_min = 0.0, x_max = 1.0, y_min = 0.0, y_max = 1.0;
    bool any_data = false;
    collect_xy_bounds(spec, false, x_min, x_max, y_min, y_max, any_data);
    if (!any_data) {
        svg_empty_notice(svg, box, "No price data");
        return;
    }
    const NiceAxis x_ax = make_nice_axis(x_min - 0.5, x_max + 0.5, 6);
    const NiceAxis y_ax = make_nice_axis(y_min, y_max, 6);
    svg_draw_axes_grid(svg, box, x_ax, y_ax, spec.x_label, spec.y_label);
    const auto px = [&](double v) { return box.x_to_px(v, x_ax.lo, x_ax.hi); };
    const auto py = [&](double v) { return box.y_to_px(v, y_ax.lo, y_ax.hi); };
    const double body_w = std::max(2.0, box.inner_w() / (x_ax.hi - x_ax.lo) * 0.56);

    for (std::size_t si = 0; si < spec.series.size(); ++si) {
        const auto& s = spec.series[si];
        const std::size_t n = s.y.size();
        const bool prices = n > 0 && s.lower.size() == n && s.upper.size() == n;
        Points line;
        for (std::size_t i = 0; i < n; ++i) {
            const double xv = (i < s.x.size()) ? s.x[i] : static_cast<double>(i + 1);
            const double close = s.y[i];
            if (!std::isfinite(xv) || !std::isfinite(close)) continue;
            if (!prices) {
                line.emplace_back(px(xv), py(close));
                continue;
            }
            if (!std::isfinite(s.lower[i]) || !std::isfinite(s.upper[i])) continue;
            const bool has_open = i < s.extra.size() && std::isfinite(s.extra[i]);
            const double open = has_open ? s.extra[i] : close;
            const std::string_view col = !has_open ? "#334155" : (close >= open ? "#059669" : "#DC2626");
            svg_line(svg, px(xv), py(s.lower[i]), px(xv), py(s.upper[i]), col, 1.3);
            if (has_open) {
                svg << "<rect class=\"st-candle\" x=\"" << fmt_svg_coord(px(xv) - body_w * 0.5)
                    << "\" y=\"" << fmt_svg_coord(py(std::max(open, close)))
                    << "\" width=\"" << fmt_svg_coord(body_w)
                    << "\" height=\"" << fmt_svg_coord(std::max(1.0, std::fabs(py(open) - py(close))))
                    << "\" fill=\"" << col << "\"/>\n";
            } else {
                svg_line(svg, px(xv), py(close), px(xv) + body_w * 0.5, py(close), col, 1.8);
            }
        }
        svg_polyline(svg, line, s, series_color(s, si));
    }
    svg_draw_ref_lines(svg, box, spec.ref_lines, x_ax.lo, x_ax.hi, y_ax.lo, y_ax.hi);
    svg_draw_legend(svg, box, spec);
    svg_draw_annotations(svg, box, spec.annotations);
}

// Series carry Cartesian coordinates: x = r cos(theta), y = r sin(theta).
void render_polar(std::ostringstream& svg, const PlotBox& box, const PlotSpec& spec) {
    double r_max = -1.0;
    for (const auto& s : spec.series) {
        for (std::size_t i = 0; i < std::min(s.x.size(), s.y.size()); ++i) {
            const double r = std::hypot(s.x[i], s.y[i]);
            if (std::isfinite(r)) r_max = std::max(r_max, r);
        }
    }
    if (r_max < 0.0) {
        svg_empty_notice(svg, box, "No polar data");
        return;
    }
    const NiceAxis r_ax = make_nice_axis(0.0, r_max > 0.0 ? r_max : 1.0, 5);
    const double cx = box.left + box.inner_w() * 0.5;
    const double cy = box.top + box.inner_h() * 0.5;
    const double radius = std::min(box.inner_w(), box.inner_h()) * 0.5 - 12.0;
    const double scale = radius / r_ax.hi;

    for (int deg = 0; deg < 360; deg += 45) {
        const double th = static_cast<double>(deg) * kPi / 180.0;
        svg_line(svg, cx, cy, cx + radius * std::cos(th), cy - radius * std::sin(th), "#CBD5E1");
        svg_text(svg, cx + (radius + 16.0) * std::cos(th), cy - (radius + 12.0) * std::sin(th) + 3.5,
                 std::to_string(deg) + "\xC2\xB0");
    }
    for (double t : r_ax.ticks) {
        if (t <= 0.0) continue;
        svg_circle(svg, cx, cy, t * scale, "none", "#CBD5E1");
        svg_text(svg, cx + 3.0, cy - t * scale - 2.0, fmt_tick(t, r_ax.step), "start", 9.0);
    }
    for (std::size_t si = 0; si < spec.series.size(); ++si) {
        const auto& s = spec.series[si];
        const std::string col = series_color(s, si);
        Points line;
        const auto flush = [&] {
            if (s.show_line) svg_polyline(svg, line, s, col);
            line.clear();
        };
        for (std::size_t i = 0; i < std::min(s.x.size(), s.y.size()); ++i) {
            if (!std::isfinite(s.x[i]) || !std::isfinite(s.y[i])) {
                flush();
                continue;
            }
            line.emplace_back(cx + s.x[i] * scale, cy - s.y[i] * scale);
            if (s.show_markers) svg_circle(svg, line.back().first, line.back().second, 3.2, col, "#FFFFFF");
        }
        flush();
    }
    svg_draw_legend(svg, box, spec);
    svg_draw_annotations(svg, box, spec.annotations);
}

// One spoke per variable; y holds the value on each spoke.
void render_radar(std::ostringstream& svg, const PlotBox& box, const PlotSpec& spec) {
    std::size_t n_axes = 0;
    double v_max = 0.0;
    for (const auto& s : spec.series) {
        n_axes = std::max(n_axes, s.y.size());
        for (double v : s.y) if (std::isfinite(v)) v_max = std::max(v_max, v);
    }
    if (n_axes == 0) {
        svg_empty_notice(svg, box, "No radar data");
        return;
    }
    if (!(v_max > 0.0)) v_max = 1.0;
    const double cx = box.left + box.inner_w() * 0.5;
    const double cy = box.top + box.inner_h() * 0.5;
    const double radius = std::min(box.inner_w(), box.inner_h()) * 0.5 - 14.0;
    const auto at = [&](std::size_t i, double r) {
        const double th = 2.0 * kPi * static_cast<double>(i) / static_cast<double>(n_axes);
        return std::pair{cx + r * std::sin(th), cy - r * std::cos(th)};
    };
    for (int k = 1; k <= 4; ++k) svg_circle(svg, cx, cy, radius * k / 4.0, "none", "#CBD5E1");
    for (std::size_t i = 0; i < n_axes; ++i) {
        const auto edge = at(i, radius);
        const auto lp = at(i, radius + 10.0);
        svg_line(svg, cx, cy, edge.first, edge.second, "#CBD5E1");
        const auto& series_labels = spec.series[0].labels;
        const std::string name = i < spec.col_labels.size() ? spec.col_labels[i]
                               : (i < series_labels.size() ? series_labels[i] : std::to_string(i + 1));
        const double dx = lp.first - cx;
        svg_text(svg, lp.first, lp.second + 3.5, ellipsize(name, 16),
                 std::fabs(dx) < 1.0 ? "middle" : (dx > 0.0 ? "start" : "end"));
    }
    for (std::size_t si = 0; si < spec.series.size(); ++si) {
        const auto& s = spec.series[si];
        const std::string col = series_color(s, si);
        Points pts;
        for (std::size_t i = 0; i < s.y.size(); ++i) {
            if (std::isfinite(s.y[i])) pts.push_back(at(i, radius * std::max(0.0, s.y[i]) / v_max));
        }
        svg_polygon(svg, pts, "st-radar", col, 0.12, col, 1.8);
    }
    svg_draw_legend(svg, box, spec);
    svg_draw_annotations(svg, box, spec.annotations);
}

// Two encodings are in use. Mixture designs give the three proportions in x, y, z.
// TERNARYPLOT gives the position in a unit triangle, x = b + c/2 and y = c*sqrt(3)/2,
// with z = a and the component names in col_labels.
void render_ternary(std::ostringstream& svg, const PlotBox& box, const PlotSpec& spec) {
    const double kH = std::sqrt(3.0) * 0.5;
    bool cartesian = true;
    bool proportions = true;
    bool any_data = false;
    for (const auto& s : spec.series) {
        for (std::size_t i = 0; i < std::min({s.x.size(), s.y.size(), s.z.size()}); ++i) {
            if (!std::isfinite(s.x[i]) || !std::isfinite(s.y[i]) || !std::isfinite(s.z[i])) continue;
            any_data = true;
            if (std::fabs(s.z[i] + s.x[i] + s.y[i] / std::sqrt(3.0) - 1.0) > 1e-6) cartesian = false;
            if (std::fabs(s.z[i] + s.x[i] + s.y[i] - 1.0) > 1e-6) proportions = false;
        }
    }
    if (!any_data) {
        svg_empty_notice(svg, box, "No ternary data");
        return;
    }
    // Points that all lie on one edge fit both; only TERNARYPLOT names the components.
    if (cartesian && proportions) cartesian = spec.col_labels.size() == 3;

    const double side = std::min(box.inner_w(), (box.inner_h() - 16.0) / kH);
    const double x0 = box.left + (box.inner_w() - side) * 0.5;
    const double y0 = box.top + 14.0 + side * kH;
    // Weights of the left, right and top vertex to pixels.
    const auto at = [&](double left, double right, double top) {
        const double sum = left + right + top;
        return std::pair{x0 + side * (right + 0.5 * top) / sum, y0 - side * kH * top / sum};
    };
    svg_polygon(svg, {at(1, 0, 0), at(0, 1, 0), at(0, 0, 1)}, "st-ternary", "#F8FAFC", 1.0, "#334155", 1.4);
    for (int k = 1; k < 5; ++k) {
        const double f = k / 5.0, g = 1.0 - f;
        const std::array<std::pair<std::pair<double, double>, std::pair<double, double>>, 3> grid{{
            {at(f, g, 0), at(f, 0, g)}, {at(g, f, 0), at(0, f, g)}, {at(g, 0, f), at(0, g, f)}}};
        for (const auto& [a, b] : grid) svg_line(svg, a.first, a.second, b.first, b.second, "#CBD5E1");
    }
    // Vertex names: left, right, top.
    std::array<std::string, 3> names{spec.y_label, spec.z_label, spec.x_label};
    if (spec.col_labels.size() == 3) {
        const auto& c = spec.col_labels;
        names = cartesian ? std::array{c[0], c[1], c[2]} : std::array{c[1], c[2], c[0]};
    }
    svg_text(svg, x0, y0 + 16.0, names[0]);
    svg_text(svg, x0 + side, y0 + 16.0, names[1]);
    svg_text(svg, x0 + side * 0.5, y0 - side * kH - 5.0, names[2]);

    for (std::size_t si = 0; si < spec.series.size(); ++si) {
        const auto& s = spec.series[si];
        const std::string col = series_color(s, si);
        for (std::size_t i = 0; i < std::min({s.x.size(), s.y.size(), s.z.size()}); ++i) {
            const auto pt = cartesian ? std::pair{x0 + side * s.x[i], y0 - side * s.y[i]}
                                      : at(s.y[i], s.z[i], s.x[i]);
            if (std::isfinite(pt.first) && std::isfinite(pt.second)) {
                svg_circle(svg, pt.first, pt.second, 4.0, col, "#FFFFFF");
            }
        }
    }
    svg_draw_legend(svg, box, spec);
    svg_draw_annotations(svg, box, spec.annotations);
}

// matrix[row = y][column = x] as a surface seen from above one corner.
void render_surface(std::ostringstream& svg, const PlotBox& box, const PlotSpec& spec) {
    const auto& m = spec.matrix;
    std::size_t cols = m.empty() ? 0 : m[0].size();
    double v_min = std::numeric_limits<double>::infinity();
    double v_max = -v_min;
    for (const auto& row : m) {
        cols = std::min(cols, row.size());
        for (double v : row) {
            if (!std::isfinite(v)) continue;
            v_min = std::min(v_min, v);
            v_max = std::max(v_max, v);
        }
    }
    const std::size_t rows = m.size();
    if (rows < 2 || cols < 2 || !std::isfinite(v_min)) {
        render_heatmap(svg, box, spec);
        return;
    }
    const double span = v_max > v_min ? v_max - v_min : 1.0;
    const double sx = box.inner_w() * 0.42;
    const double sy = box.inner_h() * 0.26;
    const double sz = box.inner_h() * 0.44;
    const double ox = box.left + box.inner_w() * 0.5;
    const double oy = box.top + sz + 8.0;
    // u runs along the columns, v along the rows, w is up; all in [0, 1].
    const auto project = [&](double u, double v, double w) {
        return std::pair{ox + (u - v) * sx, oy + (u + v) * sy - w * sz};
    };
    const auto at = [&](std::size_t r, std::size_t c) {
        return project(static_cast<double>(c) / static_cast<double>(cols - 1),
                       static_cast<double>(r) / static_cast<double>(rows - 1), (m[r][c] - v_min) / span);
    };
    svg_polygon(svg, {project(0, 0, 0), project(1, 0, 0), project(1, 1, 0), project(0, 1, 0)},
                "st-floor", "#F8FAFC", 1.0, "#94A3B8", 1.0);
    const auto edge = [&](std::pair<double, double> a, std::pair<double, double> b) {
        svg_line(svg, a.first, a.second, b.first, b.second, "#94A3B8");
    };
    edge(project(0, 0, 0), project(0, 0, 1));
    edge(project(1, 0, 0), project(1, 0, 1));
    edge(project(0, 1, 0), project(0, 1, 1));
    edge(project(0, 0, 1), project(1, 0, 1));
    edge(project(0, 0, 1), project(0, 1, 1));

    const auto outside = [](double t) {
        const auto [r, g, b] = outside_color(t);
        return "rgb(" + std::to_string(r) + "," + std::to_string(g) + "," + std::to_string(b) + ")";
    };
    const SurfaceRegion region(spec, rows, cols);
    // Far patches first, so that near ones cover them.
    for (std::size_t d = 0; d + 2 < rows + cols; ++d) {
        for (std::size_t r = 0; r + 1 < rows && r <= d; ++r) {
            const std::size_t c = d - r;
            if (c + 1 >= cols) continue;
            const double mean = 0.25 * (m[r][c] + m[r][c + 1] + m[r + 1][c] + m[r + 1][c + 1]);
            if (!std::isfinite(mean)) continue;
            if (!region.active()) {
                svg_polygon(svg, {at(r, c), at(r, c + 1), at(r + 1, c + 1), at(r + 1, c)}, "st-surface",
                            heat_color((mean - v_min) / span, false), 0.95, "#475569", 0.5);
                continue;
            }
            for (const auto& part : region.parts(r, c)) {
                const auto height = [&](std::size_t k) { return (part.z[k] - v_min) / span; };
                const Points corners = {project(part.u0, part.v0, height(0)), project(part.u1, part.v0, height(1)),
                                        project(part.u1, part.v1, height(2)), project(part.u0, part.v1, height(3))};
                const double t = (part.mean() - v_min) / span;
                svg_polygon(svg, corners, part.inside ? "st-surface" : "st-surface st-outside", part.inside ? heat_color(t, false) : outside(t), 0.95,
                            "#475569", 0.5);
                for (std::size_t k = 0; k < 4; ++k) {
                    const auto &a = corners[k], &b = corners[(k + 1) % 4];
                    if (part.limit[k]) svg_line(svg, a.first, a.second, b.first, b.second, "#0F172A", 2.0);
                }
            }
        }
    }
    if (region.active() && spec.show_legend) {
        double y = box.top + 6.0;
        for (const auto& [name, color] : {std::pair{"Within limits", heat_color(0.6, false)}, {"Outside limits", outside(0.6)}}) {
            const double x = box.left + box.inner_w() - 96.0;
            svg << "<rect class=\"st-region-key\" x=\"" << fmt_svg_coord(x) << "\" y=\"" << fmt_svg_coord(y) << "\" width=\"10\" height=\"10\" fill=\"" << color
                << "\" stroke=\"#475569\" stroke-width=\"0.5\"/>\n";
            svg_text(svg, x + 15.0, y + 9.0, name, "start");
            y += 16.0;
        }
    }

    const auto label = [&](std::pair<double, double> p, double dx, double dy, std::string_view text,
                           std::string_view anchor = "middle") {
        svg_text(svg, p.first + dx, p.second + dy, text, anchor);
    };
    // Columns vary along the front left edge (v = 1), rows along the front right edge (u = 1).
    if (spec.col_labels.size() >= cols) {
        label(project(0.05, 1, 0), -8.0, 14.0, spec.col_labels[0], "end");
        label(project(0.95, 1, 0), -8.0, 14.0, spec.col_labels[cols - 1], "end");
    }
    if (spec.row_labels.size() >= rows) {
        label(project(1, 0.05, 0), 8.0, 14.0, spec.row_labels[0], "start");
        label(project(1, 0.95, 0), 8.0, 14.0, spec.row_labels[rows - 1], "start");
    }
    label(project(0.5, 1, 0), -20.0, 18.0, spec.x_label, "end");
    label(project(1, 0.5, 0), 20.0, 18.0, spec.y_label, "start");
    label(project(0, 1, 0), -6.0, -2.0, fmt_label(v_min), "end");
    label(project(0, 1, 1), -6.0, 4.0, fmt_label(v_max), "end");
    label(project(0, 1, 1), 0.0, -8.0, spec.z_label);
    svg_draw_annotations(svg, box, spec.annotations);
}

[[nodiscard]] std::string format_cell(const CellValue& cell, bool& out_numeric) {
    return std::visit([&out_numeric](const auto& v) -> std::string {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, std::monostate>) {
            out_numeric = false;
            return {};
        } else if constexpr (std::is_same_v<T, double>) {
            out_numeric = true;
            if (std::isinf(v)) return v > 0 ? "Inf" : "-Inf";
            if (!std::isfinite(v)) return "NA";
            std::ostringstream oss;
            oss << std::setprecision(6) << v;
            return oss.str();
        } else if constexpr (std::is_same_v<T, int64_t>) {
            out_numeric = true;
            return std::to_string(v);
        } else if constexpr (std::is_same_v<T, bool>) {
            out_numeric = false;
            return v ? "true" : "false";
        } else {
            out_numeric = false;
            return v;
        }
    }, cell);
}

// Outlines with their points and lines: maps, sunflower plots.
void render_shapes(std::ostringstream& svg, PlotBox box, const PlotSpec& spec) {
    std::vector<std::pair<std::string, std::string>> key;  // label, colour ("" = heading)
    if (spec.show_legend) {
        for (const auto& e : spec.legend) key.emplace_back(e.label, e.color);
        std::size_t named = 0;
        for (const auto& s : spec.series) named += !s.name.empty() && !s.y.empty();
        for (std::size_t i = 0; i < spec.series.size(); ++i) {
            const auto& s = spec.series[i];
            if (!s.name.empty() && !s.y.empty() && (named > 1 || !spec.legend.empty())) key.emplace_back(s.name, series_color(s, i));
        }
    }
    constexpr double kCharWidth = 5.8;  // average of a 10 px sans-serif font
    const auto letters = [](const std::string& s) {
        return static_cast<double>(std::count_if(s.begin(), s.end(), [](char ch) { return (static_cast<unsigned char>(ch) & 0xC0) != 0x80; }));
    };
    std::size_t max_letters = 0;
    if (!key.empty()) {
        double widest = 0.0;
        for (const auto& [label, color] : key) widest = std::max(widest, letters(label));
        box.right = std::clamp(kCharWidth * widest + 40.0, 90.0, std::max(90.0, 0.3 * box.width));
        max_letters = static_cast<std::size_t>((box.right - 34.0) / kCharWidth);
    } else {
        box.right = 18.0;
    }
    if (!spec.show_axes) {
        box.left = 18.0;
        box.bottom = spec.annotations.empty() ? 14.0 : 28.0;
    }

    auto b = shape_bounds(spec);
    keep_aspect(b, spec.aspect, box.inner_w(), box.inner_h());
    if (spec.show_axes) {
        // Round tick values, but the axes end where the data do.
        const auto axis = [](double lo, double hi) {
            NiceAxis ax = make_nice_axis(lo, hi, 6);
            ax.lo = lo;
            ax.hi = hi;
            std::erase_if(ax.ticks, [&](double t) { return t < lo || t > hi; });
            return ax;
        };
        const NiceAxis x_ax = axis(b.x_min, b.x_max), y_ax = axis(b.y_min, b.y_max);
        svg_draw_axes_grid(svg, box, x_ax, y_ax, spec.x_label, spec.y_label);
        svg_draw_ref_lines(svg, box, spec.ref_lines, b.x_min, b.x_max, b.y_min, b.y_max);
    }
    const auto px = [&](double x) { return box.x_to_px(x, b.x_min, b.x_max); };
    const auto py = [&](double y) { return box.y_to_px(y, b.y_min, b.y_max); };

    std::vector<PixelShape> shapes(spec.shapes.size());
    std::vector<LabelRequest> labels;
    std::vector<Dot> dots;
    for (std::size_t i = 0; i < spec.shapes.size(); ++i) {
        const auto& s = spec.shapes[i];
        std::ostringstream path;
        for (const auto& ring : s.rings) {
            std::vector<double> at;
            for (std::size_t k = 0; k + 1 < ring.size(); k += 2) {
                if (!std::isfinite(ring[k]) || !std::isfinite(ring[k + 1])) continue;
                at.push_back(px(ring[k]));
                at.push_back(py(ring[k + 1]));
                path << (at.size() == 2 ? "M" : "L") << fmt_svg_coord(at[at.size() - 2]) << " " << fmt_svg_coord(at.back());
            }
            if (at.empty()) continue;
            path << "Z";
            shapes[i].rings.push_back(std::move(at));
        }
        shapes[i].measure();
        if (!shapes[i].rings.empty()) {
            svg << "<path d=\"" << path.str() << "\" fill=\"" << (s.fill.empty() ? "none" : xml_escape(s.fill)) << "\" fill-rule=\"evenodd\"";
            if (!s.line_color.empty()) {
                svg << " stroke=\"" << xml_escape(s.line_color) << "\" stroke-width=\"" << fmt_svg_coord(std::clamp(s.line_width, 0.1, 10.0))
                    << "\" stroke-linejoin=\"round\"";
            }
            svg << ">";
            if (!s.name.empty()) svg << "<title>" << xml_escape(s.name) << "</title>";
            svg << "</path>\n";
        }
        if (!s.label.empty() && std::isfinite(s.label_x) && std::isfinite(s.label_y)) {
            const double to_x = s.label_x + s.label_dx, to_y = s.label_y + s.label_dy;
            const bool moved = std::isfinite(to_x) && std::isfinite(to_y);
            labels.push_back({i, px(s.label_x), py(s.label_y), kCharWidth * letters(s.label) + 2.0, 11.0,
                              moved ? px(to_x) - px(s.label_x) : 0.0, moved ? py(to_y) - py(s.label_y) : 0.0});
        }
    }
    for (const auto& s : spec.shapes) {
        std::ostringstream path;
        for (std::size_t k = 0; k + 3 < s.rays.size(); k += 4) {
            if (!std::all_of(s.rays.begin() + static_cast<std::ptrdiff_t>(k), s.rays.begin() + static_cast<std::ptrdiff_t>(k + 4),
                             [](double v) { return std::isfinite(v); })) continue;
            path << "M" << fmt_svg_coord(px(s.rays[k])) << " " << fmt_svg_coord(py(s.rays[k + 1])) << "L" << fmt_svg_coord(px(s.rays[k + 2])) << " "
                 << fmt_svg_coord(py(s.rays[k + 3]));
        }
        if (const auto d = path.str(); !d.empty()) {
            svg << "<path class=\"st-rays\" d=\"" << d << "\" fill=\"none\" stroke=\"" << xml_escape(s.ray_color) << "\" stroke-width=\"0.8\"/>\n";
        }
    }

    for (std::size_t si = 0; si < spec.series.size(); ++si) {
        const auto& s = spec.series[si];
        const std::string col = series_color(s, si);
        const std::size_t n = std::min(s.x.size(), s.y.size());
        if (s.show_line) {
            std::string points;
            const auto flush = [&] {
                if (!points.empty()) {
                    svg << "<polyline fill=\"none\" stroke=\"" << xml_escape(col) << "\" stroke-width=\"" << fmt_svg_coord(std::max(1.0, s.line_width))
                        << "\"" << dash_array(s.line_style) << " points=\"" << points << "\"/>\n";
                }
                points.clear();
            };
            for (std::size_t i = 0; i < n; ++i) {
                if (std::isfinite(s.x[i]) && std::isfinite(s.y[i])) points += fmt_svg_coord(px(s.x[i])) + "," + fmt_svg_coord(py(s.y[i])) + " ";
                else flush();
            }
            flush();
        }
        if (!s.show_markers) continue;
        const bool sized = !s.size.empty();
        for (std::size_t i = 0; i < n; ++i) {
            if (!std::isfinite(s.x[i]) || !std::isfinite(s.y[i])) continue;
            const double r = sized ? (i < s.size.size() && std::isfinite(s.size[i]) ? std::clamp(s.size[i], 0.5, 200.0) : 3.0)
                                   : std::clamp(0.55 * s.marker_size, 1.2, 8.0);
            if (!labels.empty()) dots.push_back({px(s.x[i]), py(s.y[i]), r});
            svg << "<circle cx=\"" << fmt_svg_coord(px(s.x[i])) << "\" cy=\"" << fmt_svg_coord(py(s.y[i])) << "\" r=\"" << fmt_svg_coord(r)
                << "\" fill=\"" << xml_escape(col) << "\" fill-opacity=\"" << (sized ? "0.7" : "0.85") << "\" stroke=\"" << (sized ? "#1F2937" : "#FFFFFF")
                << "\" stroke-width=\"0.6\">";
            if (i < s.labels.size() && !s.labels[i].empty()) {
                svg << "<title>" << xml_escape(s.labels[i]);
                if (i < s.z.size() && std::isfinite(s.z[i])) svg << ": " << xml_escape(fmt_tick(s.z[i], std::max(std::abs(s.z[i]) * 1e-5, 1e-12)));
                svg << "</title>";
            }
            svg << "</circle>\n";
        }
    }

    const auto places = place_labels(labels, shapes, dots, box.left, box.top, box.left + box.inner_w(), box.top + box.inner_h());
    for (std::size_t i = 0; i < labels.size(); ++i) {
        const auto& at = places[i];
        if (!at.shown) continue;
        if (at.leader) {
            // Ends at the nearest edge of the text.
            const double ex = std::clamp(labels[i].x, at.x - 0.5 * labels[i].width, at.x + 0.5 * labels[i].width);
            const double ey = std::clamp(labels[i].y, at.y - 0.5 * labels[i].height, at.y + 0.5 * labels[i].height);
            svg << "<line class=\"st-leader\" x1=\"" << fmt_svg_coord(labels[i].x) << "\" y1=\"" << fmt_svg_coord(labels[i].y) << "\" x2=\"" << fmt_svg_coord(ex)
                << "\" y2=\"" << fmt_svg_coord(ey) << "\" stroke=\"#0F172A\" stroke-width=\"0.9\"/>\n";
        }
        svg << "<text x=\"" << fmt_svg_coord(at.x) << "\" y=\"" << fmt_svg_coord(at.y + 3.5)
            << "\" text-anchor=\"middle\" font-family=\"system-ui,sans-serif\" font-size=\"10\" font-weight=\"600\" fill=\"#0F172A\" "
            << "stroke=\"#FFFFFF\" stroke-width=\"2\" stroke-opacity=\"0.75\" paint-order=\"stroke\">" << xml_escape(spec.shapes[labels[i].shape].label) << "</text>\n";
    }

    const double lx = box.left + box.inner_w() + 14.0, bottom = box.top + box.inner_h();
    double ly = box.top + 10.0;
    for (std::size_t i = 0; i < key.size(); ++i) {
        if (ly + 16.0 > bottom && i + 1 < key.size()) {
            svg << "<text x=\"" << fmt_svg_coord(lx + 15.0) << "\" y=\"" << fmt_svg_coord(ly + 1.0)
                << "\" font-family=\"system-ui,sans-serif\" font-size=\"10\" fill=\"#64748B\">" << key.size() - i << " more</text>\n";
            break;
        }
        const auto& [label, color] = key[i];
        if (!color.empty()) {
            svg << "<rect x=\"" << fmt_svg_coord(lx) << "\" y=\"" << fmt_svg_coord(ly - 8.0) << "\" width=\"10\" height=\"10\" rx=\"2\" fill=\"" << xml_escape(color)
                << "\" stroke=\"#94A3B8\" stroke-width=\"0.5\"/>\n";
        }
        svg << "<text x=\"" << fmt_svg_coord(lx + (color.empty() ? 0.0 : 15.0)) << "\" y=\"" << fmt_svg_coord(ly + 1.0)
            << "\" font-family=\"system-ui,sans-serif\" font-size=\"10\"" << (color.empty() ? " font-weight=\"600\"" : "") << " fill=\"#334155\">"
            << xml_escape(ellipsize(label, max_letters)) << "</text>\n";
        ly += 16.0;
    }
    if (!spec.annotations.empty()) {
        std::string note;
        for (const auto& a : spec.annotations) note += (note.empty() ? "" : "  |  ") + a;
        svg << "<text x=\"" << fmt_svg_coord(spec.show_axes ? 10.0 : box.left) << "\" y=\"" << fmt_svg_coord(box.height - (spec.show_axes ? 2.0 : 10.0))
            << "\" font-family=\"system-ui,sans-serif\" font-size=\"9.5\" fill=\"#475569\">" << xml_escape(note) << "</text>\n";
    }
}

void append_html_table(std::ostringstream& html, const TableOutput& t) {
    html << "<section class=\"st-card\">\n";
    if (!t.title.empty()) {
        html << "<h3>" << xml_escape(t.title) << "</h3>\n";
    }
    if (!t.summary_text.empty()) {
        html << "<p class=\"st-muted\">" << xml_escape(t.summary_text) << "</p>\n";
    }
    html << "<div class=\"st-table-wrap\"><table class=\"st-table\">\n";
    if (!t.headers.empty()) {
        html << "<thead><tr>";
        for (const auto& h : t.headers) {
            html << "<th>" << xml_escape(h) << "</th>";
        }
        html << "</tr></thead>\n";
    }
    html << "<tbody>\n";
    for (const auto& row : t.rows) {
        html << "<tr>";
        for (const auto& cell : row) {
            bool is_num = false;
            const std::string text = format_cell(cell, is_num);
            if (is_num) {
                html << "<td class=\"num\">" << xml_escape(text) << "</td>";
            } else {
                html << "<td>" << xml_escape(text) << "</td>";
            }
        }
        html << "</tr>\n";
    }
    html << "</tbody></table></div>\n";
    if (!t.footnotes.empty()) {
        html << "<ul class=\"st-footnotes\">";
        for (const auto& fn : t.footnotes) {
            html << "<li>" << xml_escape(fn) << "</li>";
        }
        html << "</ul>\n";
    }
    html << "</section>\n";
}

[[nodiscard]] std::string alert_badge_html(std::string_view status) {
    if (status == "alert") {
        return "<span class=\"st-badge st-badge-alert\">ALERT</span>";
    }
    if (status == "warning") {
        return "<span class=\"st-badge st-badge-warn\">WARNING</span>";
    }
    return "<span class=\"st-badge st-badge-ok\">OK</span>";
}

[[nodiscard]] std::string base64_encode(std::string_view bytes) {
    constexpr std::string_view kAlphabet =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((bytes.size() + 2) / 3 * 4);
    for (std::size_t i = 0; i < bytes.size(); i += 3) {
        const std::size_t n = std::min<std::size_t>(3, bytes.size() - i);
        std::uint32_t v = 0;
        for (std::size_t k = 0; k < 3; ++k) {
            v = (v << 8U) | (k < n ? static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[i + k])) : 0U);
        }
        for (std::size_t k = 0; k < 4; ++k) {
            out.push_back(k <= n ? kAlphabet[(v >> (18U - 6U * k)) & 63U] : '=');
        }
    }
    return out;
}

// Pictures written by user scripts are untrusted. Browsers do not run scripts or load external
// files for an SVG inside <img>; as inline markup they would.
void append_image(std::ostringstream& html, const st::engine::ImageOutput& image) {
    const std::string title = xml_escape(!image.title.empty() ? image.title : image.key);
    html << "<figure class=\"st-card st-plot-card\">\n";
    if (image.mime == "image/png" || image.mime == "image/svg+xml") {
        html << "<img class=\"st-plot\" alt=\"" << title << "\" src=\"data:" << image.mime << ";base64,"
             << base64_encode(image.bytes) << "\"/>\n";
    } else {
        html << "<p class=\"st-muted\">Image not shown: unsupported type " << xml_escape(image.mime) << "</p>\n";
    }
    if (!title.empty()) html << "<figcaption>" << title << "</figcaption>\n";
    html << "</figure>\n";
}

void append_procedure_body(std::ostringstream& html, const ProcedureOutput& out) {
    html << "<div class=\"st-proc-meta\">"
         << alert_badge_html(out.alert_status);
    if (!out.procedure_id.empty()) {
        html << " <span class=\"st-proc-id\">" << xml_escape(out.procedure_id) << "</span>";
    }
    html << "</div>\n";

    if (!out.analysis_summary.empty()) {
        html << "<div class=\"st-summary\"><p>" << xml_escape(out.analysis_summary) << "</p></div>\n";
    }

    if (!out.warnings.empty()) {
        html << "<div class=\"st-warnings\"><strong>Warnings</strong><ul>";
        for (const auto& w : out.warnings) {
            html << "<li>" << xml_escape(w) << "</li>";
        }
        html << "</ul></div>\n";
    }

    if (!out.scalars.empty()) {
        html << "<div class=\"st-kpi-grid\">\n";
        for (const auto& [k, v] : out.scalars) {
            html << "<div class=\"st-kpi\"><div class=\"st-kpi-label\">"
                 << xml_escape(k)
                 << "</div><div class=\"st-kpi-value\">"
                 << xml_escape(std::isinf(v) ? std::string(v > 0.0 ? "\u221E" : "-\u221E") : fmt_label(v, 5))
                 << "</div></div>\n";
        }
        html << "</div>\n";
    }

    for (const auto& t : out.tables) {
        append_html_table(html, t);
    }

    if (!out.plots.empty() || !out.images.empty()) {
        html << "<div class=\"st-plots-grid\">\n";
        for (const auto& p : out.plots) {
            html << "<figure class=\"st-card st-plot-card\">\n"
                 << render_plot_svg(p)
                 << "</figure>\n";
        }
        for (const auto& image : out.images) append_image(html, image);
        html << "</div>\n";
    }
}

void append_html_head(std::ostringstream& html, std::string_view page_title) {
    html << "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n"
         << "<meta charset=\"utf-8\"/>\n"
         << "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\"/>\n"
         << "<title>" << xml_escape(page_title) << "</title>\n"
         << "<style>\n"
         << "body{font-family:system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;background:#F1F5F9;color:#0F172A;margin:0;padding:24px;line-height:1.5;}\n"
         << ".st-container{max-width:1120px;margin:0 auto;}\n"
         << ".st-header{background:#0F172A;color:#F8FAFC;padding:20px 26px;border-radius:10px;margin-bottom:20px;}\n"
         << ".st-header h1{margin:0;font-size:22px;font-weight:600;}\n"
         << ".st-header .st-sub{margin-top:4px;font-size:13px;color:#CBD5E1;}\n"
         << ".st-card{background:#FFFFFF;border:1px solid #E2E8F0;border-radius:8px;padding:16px 20px;margin-bottom:16px;box-shadow:0 1px 2px rgba(15,23,42,0.04);}\n"
         << ".st-card h3{margin:0 0 10px 0;font-size:15px;color:#1E293B;}\n"
         << ".st-muted{margin:0 0 10px 0;color:#64748B;font-size:13px;}\n"
         << ".st-summary{background:#EFF6FF;border-left:4px solid #2563EB;padding:12px 16px;border-radius:6px;margin-bottom:16px;font-size:14px;}\n"
         << ".st-summary p{margin:0;white-space:pre-line;}\n"
         << ".st-warnings{background:#FEF3C7;border-left:4px solid #D97706;padding:10px 16px;border-radius:6px;margin-bottom:16px;font-size:13px;color:#92400E;}\n"
         << ".st-warnings ul{margin:4px 0 0 18px;padding:0;}\n"
         << ".st-proc-meta{margin-bottom:12px;display:flex;align-items:center;gap:10px;}\n"
         << ".st-proc-id{font-family:ui-monospace,Consolas,monospace;font-size:12px;color:#64748B;background:#E2E8F0;padding:2px 8px;border-radius:4px;}\n"
         << ".st-badge{display:inline-block;padding:2px 9px;border-radius:999px;font-size:11px;font-weight:700;letter-spacing:0.04em;}\n"
         << ".st-badge-ok{background:#DCFCE7;color:#166534;}\n"
         << ".st-badge-warn{background:#FEF3C7;color:#92400E;}\n"
         << ".st-badge-alert{background:#FEE2E2;color:#991B1B;}\n"
         << ".st-kpi-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:12px;margin-bottom:16px;}\n"
         << ".st-kpi{background:#FFFFFF;border:1px solid #E2E8F0;border-radius:8px;padding:12px 14px;}\n"
         << ".st-kpi-label{font-size:11px;text-transform:uppercase;color:#64748B;letter-spacing:0.04em;margin-bottom:4px;}\n"
         << ".st-kpi-value{font-size:18px;font-weight:600;color:#0F172A;font-variant-numeric:tabular-nums;}\n"
         << ".st-table-wrap{overflow-x:auto;}\n"
         << ".st-table{width:100%;border-collapse:collapse;font-size:13px;}\n"
         << ".st-table th{background:#F8FAFC;color:#334155;font-weight:600;text-align:left;padding:8px 10px;border-bottom:2px solid #CBD5E1;}\n"
         << ".st-table td{padding:7px 10px;border-bottom:1px solid #E2E8F0;}\n"
         << ".st-table td.num{text-align:right;font-variant-numeric:tabular-nums;}\n"
         << ".st-table tbody tr:nth-child(even){background:#F8FAFC;}\n"
         << ".st-footnotes{margin:8px 0 0 0;padding-left:18px;font-size:12px;color:#64748B;}\n"
         << ".st-plots-grid{display:flex;flex-direction:column;gap:14px;}\n"
         << ".st-plot-card{margin:0;text-align:center;overflow-x:auto;}\n"
         << ".st-plot{max-width:100%;height:auto;display:inline-block;}\n"
         << ".st-toc ul{margin:6px 0 0 18px;padding:0;}\n"
         << ".st-toc a{color:#2563EB;text-decoration:none;}\n"
         << ".st-toc a:hover{text-decoration:underline;}\n"
         << ".st-section{margin-top:26px;padding-top:14px;border-top:2px solid #CBD5E1;}\n"
         << ".st-section h2{margin:0 0 8px 0;font-size:18px;color:#0F172A;}\n"
         << ".st-footer{margin-top:28px;font-size:12px;color:#64748B;text-align:center;}\n"
         << "</style>\n</head>\n<body>\n<div class=\"st-container\">\n";
}

}  // namespace

std::string render_plot_svg(const PlotSpec& spec, int width, int height) {
    PlotBox box;
    box.width = static_cast<double>(std::max(240, width));
    box.height = static_cast<double>(std::max(180, height));
    box.top = spec.title.empty() ? 24.0 : (spec.subtitle.empty() ? 42.0 : 54.0);
    if (has_legend_space(spec) && spec.kind != PlotKind::Pie && spec.kind != PlotKind::Heatmap) {
        box.right = 132.0;
    }

    std::ostringstream svg;
    svg_begin(svg, box.width, box.height, spec);

    if (!spec.shapes.empty()) {
        render_shapes(svg, box, spec);
        svg << "</svg>\n";
        return svg.str();
    }

    switch (spec.kind) {
        case PlotKind::Bar:
            render_bar_chart(svg, box, spec);
            break;
        case PlotKind::Waterfall:
            render_waterfall(svg, box, spec);
            break;
        case PlotKind::Candlestick:
            render_candlestick(svg, box, spec);
            break;
        case PlotKind::Polar:
            render_polar(svg, box, spec);
            break;
        case PlotKind::Radar:
            render_radar(svg, box, spec);
            break;
        case PlotKind::Ternary:
            render_ternary(svg, box, spec);
            break;
        case PlotKind::Surface3D:
            render_surface(svg, box, spec);
            break;
        case PlotKind::Diagram:
            if (!spec.series.empty() && spec.series[0].kind == PlotKind::Radar) render_radar(svg, box, spec);
            else render_xy_plot(svg, box, spec);
            break;
        case PlotKind::Histogram:
            render_histogram(svg, box, spec);
            break;
        case PlotKind::BoxWhisker:
        case PlotKind::Violin:
            render_box_whisker(svg, box, spec);
            break;
        case PlotKind::ControlChart:
            render_control_chart(svg, box, spec);
            break;
        case PlotKind::Pareto:
            render_pareto(svg, box, spec);
            break;
        case PlotKind::Heatmap:
        case PlotKind::Contour:
            render_heatmap(svg, box, spec);
            break;
        case PlotKind::Pie:
            render_pie(svg, box, spec);
            break;
        case PlotKind::Scatter:
        case PlotKind::Line:
        case PlotKind::ProbabilityPlot:
        case PlotKind::QuantilePlot:
        case PlotKind::DensityTrace:
        case PlotKind::SymmetryPlot:
        case PlotKind::Bubble:
        case PlotKind::ErrorBar:
        default:
            render_xy_plot(svg, box, spec);
            break;
    }

    svg << "</svg>\n";
    return svg.str();
}

std::string export_output_html(const ProcedureOutput& out, const std::string& title) {
    const std::string page_title = !title.empty()
                                       ? title
                                       : (!out.title.empty() ? out.title : out.procedure_id);
    std::ostringstream html;
    append_html_head(html, page_title.empty() ? "StatStudio Report" : page_title);

    html << "<header class=\"st-header\"><h1>"
         << xml_escape(page_title.empty() ? "StatStudio Analysis" : page_title)
         << "</h1><div class=\"st-sub\">Generated by StatStudio</div></header>\n";

    append_procedure_body(html, out);

    html << "<footer class=\"st-footer\">StatStudio HTML5 Report</footer>\n"
         << "</div>\n</body>\n</html>\n";
    return html.str();
}

Result<void> write_output_html(const ProcedureOutput& out,
                               const std::filesystem::path& path,
                               const std::string& title) {
    return detail::write_file_atomic(path, export_output_html(out, title));
}

std::string export_session_html(const std::vector<ProcedureOutput>& outputs,
                                const std::string& session_name) {
    const std::string title = session_name.empty() ? "StatStudio Report" : session_name;
    std::ostringstream html;
    append_html_head(html, title);

    html << "<header class=\"st-header\"><h1>" << xml_escape(title)
         << "</h1><div class=\"st-sub\">" << outputs.size()
         << (outputs.size() == 1 ? " analysis section" : " analysis sections")
         << " &middot; StatStudio Report</div></header>\n";

    if (!outputs.empty()) {
        html << "<nav class=\"st-card st-toc\"><h3>Contents</h3><ul>\n";
        for (std::size_t i = 0; i < outputs.size(); ++i) {
            const std::string sec_title = !outputs[i].title.empty()
                                              ? outputs[i].title
                                              : (!outputs[i].procedure_id.empty()
                                                     ? outputs[i].procedure_id
                                                     : ("Section " + std::to_string(i + 1)));
            html << "<li><a href=\"#section-" << (i + 1) << "\">"
                 << xml_escape(sec_title) << "</a></li>\n";
        }
        html << "</ul></nav>\n";
    }

    for (std::size_t i = 0; i < outputs.size(); ++i) {
        const std::string sec_title = !outputs[i].title.empty()
                                          ? outputs[i].title
                                          : (!outputs[i].procedure_id.empty()
                                                 ? outputs[i].procedure_id
                                                 : ("Section " + std::to_string(i + 1)));
        html << "<section id=\"section-" << (i + 1) << "\" class=\"st-section\">\n"
             << "<h2>" << (i + 1) << ". " << xml_escape(sec_title) << "</h2>\n";
        append_procedure_body(html, outputs[i]);
        html << "</section>\n";
    }

    html << "<footer class=\"st-footer\">StatStudio HTML5 Session Report</footer>\n"
         << "</div>\n</body>\n</html>\n";
    return html.str();
}

}  // namespace st::io
