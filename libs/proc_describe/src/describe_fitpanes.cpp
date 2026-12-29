#include "describe_fitpanes.hpp"

#include "st/engine/registry.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

namespace st::proc::detail {

using namespace st::engine;

namespace {
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
}  // namespace

double function_value(const std::string& what, const DistFunctions& f, double x, bool discrete) {
    if (what == "CDF") return f.cdf(x);
    if (what == "Survivor") return f.sf(x);
    if (what == "LogSurvivor") return std::log(f.sf(x));
    if (what == "Hazard") {
        const double s = f.sf(x);
        return s > 0.0 ? f.pdf(discrete ? x + 1.0 : x) / s : kNaN;  // P(X = x + 1 | X > x) for a discrete X
    }
    return f.pdf(x);
}

st::core::Result<std::vector<double>> parse_number_list(const std::string& text, const std::string& key,
                                                        std::size_t max_count) {
    std::vector<double> out;
    for (const auto& item : split_column_list(text)) {
        std::size_t used = 0;
        double v = kNaN;
        try { v = std::stod(item, &used); } catch (const std::exception&) { used = 0; }
        if (used != item.size() || !(std::abs(v) <= 1e75)) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, key + ": not a number: " + item);
        }
        out.push_back(v);
    }
    if (out.size() > max_count) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    key + ": at most " + std::to_string(max_count) + " values are allowed");
    }
    return out;
}

PlotSeries curve(std::string name, std::vector<double> x, std::vector<double> y, const char* color, const char* style) {
    PlotSeries s;
    s.name = std::move(name);
    s.kind = PlotKind::Line;
    s.x = std::move(x);
    s.y = std::move(y);
    s.show_markers = false;
    s.show_line = true;
    s.color = color;
    s.line_style = style;
    return s;
}

std::vector<OptionSpec> distribution_pane_options() {
    return {
        {"tail_x", "Tail areas at X", OptionKind::String, "", 0.0, 0.0, false, {},
         "Up to 10 comma-separated values; blank = 5 values across the range of the data"},
        {"critical_p", "Critical values at P", OptionKind::String, "0.01, 0.1, 0.5, 0.9, 0.99", 0.0, 0.0, false, {},
         "Up to 10 comma-separated lower tail areas between 0 and 1"},
        {"function", "Distribution function to plot", OptionKind::Enum, "PDF", 0.0, 0.0, false,
         {"PDF", "CDF", "Survivor", "LogSurvivor", "Hazard"}, "Function shown in the Distribution Functions plot"}};
}

std::vector<OutputPaneSpec> distribution_panes() {
    return {{"tail_areas", "Tail Areas", OutputKind::Table, true, {}},
            {"critical_values", "Critical Values", OutputKind::Table, true, {}},
            {"functions_plot", "Distribution Functions", OutputKind::Plot, false, {}}};
}

std::vector<SaveItemSpec> distribution_save_items() {
    return {{"tail_x", "X of the tail areas", "TAILX", "Values at which tail areas were computed"},
            {"tail_area", "Lower tail areas", "TAILAREA", "Lower tail area at each X, the second distribution is tail_area_2, and so on"},
            {"critical_p", "P of the critical values", "CRITP", "Lower tail areas of the critical values"},
            {"critical_value", "Critical values", "CRITVAL", "Critical value at each P, the second distribution is critical_value_2, and so on"}};
}

st::core::Result<PaneSettings> read_pane_settings(const ProcedureRequest& request, double data_min, double data_max) {
    PaneSettings s;
    s.lo = data_min;
    s.hi = data_max;
    auto xs = parse_number_list(request.option_str("tail_x"), "tail_x", 10);
    if (!xs) return xs.error();
    s.tail_x = std::move(*xs);
    if (s.tail_x.empty()) {
        for (int i = 0; i < 5; ++i) s.tail_x.push_back(data_min + (data_max - data_min) * i / 4.0);
    }
    auto ps = parse_number_list(request.option_str("critical_p", "0.01, 0.1, 0.5, 0.9, 0.99"), "critical_p", 10);
    if (!ps) return ps.error();
    s.critical_p = std::move(*ps);
    for (double p : s.critical_p) {
        if (!(p > 0.0 && p < 1.0)) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "critical_p: values must lie between 0 and 1");
        }
    }
    const std::string wanted = to_lower_ascii(request.option_str("function", "PDF"));
    for (const char* name : {"PDF", "CDF", "Survivor", "LogSurvivor", "Hazard"}) {
        if (to_lower_ascii(name) == wanted) s.function = name;
    }
    if (to_lower_ascii(s.function) != wanted) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument, "function must be PDF, CDF, Survivor, LogSurvivor or Hazard");
    }
    return s;
}

void add_distribution_panes(ProcedureOutput& out, const ProcedureRequest& request, const PaneSettings& st,
                            const std::vector<NamedDist>& dists, const std::string& x_label) {
    if (dists.empty()) return;
    TableOutput tails;
    tails.key = "tail_areas";
    tails.title = "Lower Tail Areas (P(X <= x)) for " + x_label;
    TableOutput crit;
    crit.key = "critical_values";
    crit.title = "Critical Values for " + x_label;
    tails.headers = {"X"};
    crit.headers = {"Lower Tail Area (<=)"};
    for (const auto& d : dists) {
        tails.headers.push_back(d.label);
        crit.headers.push_back(d.label);
    }
    for (double x : st.tail_x) tails.rows.push_back({x});
    for (double p : st.critical_p) crit.rows.push_back({p});
    using st::model::Column;
    out.saveable_columns.push_back({"tail_x", Column::make_numeric("TAILX", st.tail_x)});
    out.saveable_columns.push_back({"critical_p", Column::make_numeric("CRITP", st.critical_p)});
    for (std::size_t j = 0; j < dists.size(); ++j) {
        std::vector<double> areas, values;
        for (std::size_t i = 0; i < st.tail_x.size(); ++i) {
            areas.push_back(dists[j].f.cdf(st.tail_x[i]));
            tails.rows[i].push_back(num_cell(areas.back()));
        }
        for (std::size_t i = 0; i < st.critical_p.size(); ++i) {
            values.push_back(dists[j].f.quantile(st.critical_p[i]));
            crit.rows[i].push_back(num_cell(values.back()));
        }
        const std::string suffix = dists.size() > 1 ? "_" + std::to_string(j + 1) : std::string();
        const std::string key = j > 0 ? suffix : std::string();
        out.saveable_columns.push_back({"tail_area" + key, Column::make_numeric("TAILAREA" + suffix, std::move(areas))});
        out.saveable_columns.push_back({"critical_value" + key, Column::make_numeric("CRITVAL" + suffix, std::move(values))});
    }
    if (request.output_enabled("tail_areas")) out.tables.push_back(std::move(tails));
    if (request.output_enabled("critical_values")) out.tables.push_back(std::move(crit));

    if (request.output_enabled("functions_plot", false)) {
        PlotSpec p;
        p.key = "functions_plot";
        p.kind = PlotKind::Line;
        p.x_label = x_label;
        p.y_label = st.function == "PDF"           ? "Density"
                    : st.function == "CDF"         ? "Cumulative probability"
                    : st.function == "Survivor"    ? "Survival probability"
                    : st.function == "LogSurvivor" ? "Log survival probability"
                                                   : "Hazard";
        p.title = p.y_label + " of the Fitted Distribution" + (dists.size() > 1 ? "s" : "");
        const double pad = 0.1 * (st.hi - st.lo);
        for (std::size_t j = 0; j < dists.size(); ++j) {
            std::vector<double> xs, ys;
            if (dists[j].discrete) {
                const double a = std::floor(st.lo), step = std::max(1.0, std::ceil((st.hi - a) / 2000.0));
                for (double x = a; x <= st.hi + pad; x += step) xs.push_back(x);
            } else {
                for (int i = 0; i <= 200; ++i) xs.push_back(st.lo - pad + (st.hi - st.lo + 2.0 * pad) * i / 200.0);
            }
            for (double x : xs) {
                const double y = function_value(st.function, dists[j].f, x, dists[j].discrete);
                ys.push_back(std::isfinite(y) ? y : kNaN);
            }
            p.series.push_back(curve(dists[j].label, std::move(xs), std::move(ys), palette_color(j)));
        }
        out.plots.push_back(std::move(p));
    }
}

Limits percentile_normal_limits(double mean, double sd, double n, double p, double z) {
    const double zp = st::math::normal_quantile(p);
    const double a = 1.0 - z * z / (2.0 * (n - 1.0)), b = zp * zp - z * z / n;
    const double root = std::sqrt(zp * zp - a * b);
    if (!(a > 0.0) || !std::isfinite(root)) return {kNaN, kNaN};
    return {mean + sd * (zp - root) / a, mean + sd * (zp + root) / a};
}

PlotSpec quantile_plot(const std::vector<double>& sorted, const std::vector<NamedDist>& dists, const std::string& x_label) {
    PlotSpec p;
    p.key = "quantile_plot";
    p.title = "Quantile Plot - " + x_label;
    p.kind = PlotKind::QuantilePlot;
    p.x_label = x_label;
    p.y_label = "Cumulative probability";
    PlotSeries pts;
    pts.name = "Data";
    pts.kind = PlotKind::Scatter;
    pts.color = palette_color(0);
    const double n = static_cast<double>(sorted.size());
    for (std::size_t i = 0; i < sorted.size(); ++i) {
        pts.x.push_back(sorted[i]);
        pts.y.push_back((static_cast<double>(i) + 0.5) / n);
    }
    p.series.push_back(std::move(pts));
    for (std::size_t j = 0; j < dists.size(); ++j) {
        std::vector<double> xs, ys;
        for (int i = 0; i <= 200; ++i) {
            xs.push_back(sorted.front() + (sorted.back() - sorted.front()) * i / 200.0);
            ys.push_back(dists[j].f.cdf(xs.back()));
        }
        p.series.push_back(curve(dists[j].label, std::move(xs), std::move(ys), palette_color(j + 1)));
    }
    return p;
}

PlotSpec quantile_quantile_plot(const std::vector<double>& values, const std::vector<double>& prob, const NamedDist& dist,
                                const std::string& x_label) {
    PlotSpec p;
    p.key = "qq_plot";
    p.title = "Quantile-Quantile Plot: " + dist.label;
    p.kind = PlotKind::ProbabilityPlot;
    p.x_label = dist.label + " distribution";
    p.y_label = x_label;
    PlotSeries pts;
    pts.name = "Data";
    pts.kind = PlotKind::Scatter;
    pts.color = palette_color(0);
    double lo = std::numeric_limits<double>::infinity(), hi = -lo;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (!(prob[i] > 0.0 && prob[i] < 1.0)) continue;
        const double q = dist.f.quantile(prob[i]);
        if (!std::isfinite(q)) continue;
        pts.x.push_back(q);
        pts.y.push_back(values[i]);
        lo = std::min({lo, q, values[i]});
        hi = std::max({hi, q, values[i]});
    }
    const bool any = !pts.x.empty();
    p.series.push_back(std::move(pts));
    if (any) p.series.push_back(curve("y = x", {lo, hi}, {lo, hi}, "#DC2626", "dash"));
    return p;
}

std::vector<OptionSpec> density_trace_options() {
    return {{"density_method", "Density trace method", OptionKind::Enum, "Cosine", 0.0, 0.0, false,
             {"Cosine", "Boxcar"}, "Weighting function of the density trace"},
            {"density_width", "Density trace interval width (%)", OptionKind::Double, 60.0, 1.0, 100.0, true, {},
             "Width of the moving window, in percent of the range of the data"}};
}

PlotSpec density_trace_plot(const std::vector<double>& sorted, const ProcedureRequest& request, const std::string& x_label) {
    const bool cosine = request.option_str("density_method", "Cosine") != "Boxcar";
    const double range = sorted.back() - sorted.front();
    const double h = range * std::clamp(request.option_double("density_width", 60.0), 1.0, 100.0) / 100.0;
    PlotSpec p;
    p.key = "density_trace";
    p.title = "Density Trace - " + x_label;
    p.kind = PlotKind::Line;
    p.x_label = x_label;
    p.y_label = "Density";
    std::vector<double> xs, ys;
    for (int i = 0; i <= 100 && h > 0.0; ++i) {
        const double x = sorted.front() + range * i / 100.0;
        double sum = 0.0;
        const auto a = std::lower_bound(sorted.begin(), sorted.end(), x - 0.5 * h);
        const auto b = std::upper_bound(a, sorted.end(), x + 0.5 * h);
        if (cosine) {
            for (auto it = a; it != b; ++it) sum += 1.0 + std::cos(2.0 * std::numbers::pi * (x - *it) / h);
        } else {
            sum = static_cast<double>(b - a);
        }
        xs.push_back(x);
        ys.push_back(sum / (h * static_cast<double>(sorted.size())));
    }
    p.series.push_back(curve("Density", std::move(xs), std::move(ys), palette_color(0)));
    return p;
}

}  // namespace st::proc::detail
