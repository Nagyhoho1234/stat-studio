#include "describe_groups.hpp"

#include "describe_fitpanes.hpp"

#include "st/math/descriptive.hpp"
#include "st/math/distributions.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>

namespace st::proc::detail {

using namespace st::engine;

std::vector<OptionSpec> group_pane_options(const char* default_interval) {
    return {{"intervals", "Intervals", OptionKind::Enum, default_interval, 0.0, 0.0, false, {"StandardErrors", "ConfidenceLimits"},
             "Intervals of the Means Table and Means Plot"},
            {"confidence_level", "Confidence level (%)", OptionKind::Double, nullptr, 50.0, 99.99, true, {}, "Blank = system preference"},
            {"percentile_list", "Percentiles", OptionKind::String, "1, 5, 10, 25, 50, 75, 90, 95, 99", 0.0, 0.0, false, {},
             "Up to 10 comma-separated percentages between 0 and 100; 0 = none"},
            {"percentile_points", "Points (percentile plot)", OptionKind::Bool, true, 0.0, 0.0, false, {}, ""},
            {"percentile_lines", "Lines (percentile plot)", OptionKind::Bool, true, 0.0, 0.0, false, {}, ""},
            {"percentile_minimum", "Include minimum (percentile plot)", OptionKind::Bool, false, 0.0, 0.0, false, {}, ""},
            {"percentile_maximum", "Include maximum (percentile plot)", OptionKind::Bool, false, 0.0, 0.0, false, {}, ""},
            {"percentile_colors", "Add color between percentiles", OptionKind::Bool, false, 0.0, 0.0, false, {}, "Percentile plot"}};
}

std::vector<OutputPaneSpec> group_panes() {
    return {{"means_table", "Means Table", OutputKind::Table, true, {}},
            {"percentiles", "Percentiles Table", OutputKind::Table, true, {}},
            {"scatterplot", "Scatterplot", OutputKind::Plot, false, {}},
            {"means_plot", "Means Plot", OutputKind::Plot, false, {}},
            {"median_plot", "Median Plot", OutputKind::Plot, false, {}},
            {"sigma_plot", "Standard Deviation Plot", OutputKind::Plot, false, {}},
            {"range_plot", "Range Plot", OutputKind::Plot, false, {}},
            {"percentile_plot", "Percentile Plot", OutputKind::Plot, false, {}}};
}

st::core::Result<bool> add_group_panes(ProcedureOutput& out, const ProcedureRequest& request, const LabeledGroups& groups,
                                       const std::string& group_name, const std::string& data_name, const char* default_interval,
                                       bool percentiles_by_default) {
    const std::string intervals = to_lower_ascii(request.option_str("intervals", default_interval));
    const bool limits = intervals == "confidencelimits";
    if (!limits && intervals != "standarderrors") {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument, "intervals must be StandardErrors or ConfidenceLimits");
    }
    const double conf = normalize_conf_level(request.option_double("confidence_level", request.preferences.confidence_level));
    auto percents = parse_number_list(request.option_str("percentile_list", "1, 5, 10, 25, 50, 75, 90, 95, 99"), "percentile_list", 10);
    if (!percents) return percents.error();
    std::erase(*percents, 0.0);
    for (double p : *percents) {
        if (!(p > 0.0 && p < 100.0)) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "percentile_list must hold percentages between 0 and 100");
        }
    }

    const double nan = std::numeric_limits<double>::quiet_NaN();
    struct Row { double n, mean, se, lower, upper, median, sigma, range, min, max; std::vector<double> percentiles; };
    const auto summarize = [&](const std::vector<double>& v) {
        Row r{static_cast<double>(v.size()), nan, nan, nan, nan, nan, nan, nan, nan, nan, std::vector<double>(percents->size(), nan)};
        if (v.empty()) return r;
        const auto sorted = st::math::clean_and_sort(v);
        const auto s = describe_stats(sorted);
        r.mean = s.mean;
        r.se = s.std_error;
        r.median = s.median;
        r.sigma = s.stddev;
        r.range = s.range;
        r.min = sorted.front();
        r.max = sorted.back();
        if (v.size() >= 2) {
            const double h = limits ? st::math::t_quantile(0.5 + 0.5 * conf, r.n - 1.0) * r.se : r.se;
            r.lower = r.mean - h;
            r.upper = r.mean + h;
        }
        for (std::size_t j = 0; j < percents->size(); ++j) r.percentiles[j] = st::math::percentile_sorted(sorted, (*percents)[j]);
        return r;
    };
    std::vector<Row> rows;
    std::vector<double> all;
    for (const auto& [label, v] : groups) {
        rows.push_back(summarize(v));
        append(all, v);
    }
    const Row total = summarize(all);

    const std::string interval_name = limits ? fmt_num(100.0 * conf, 4) + "% Confidence Intervals" : std::string("Standard Error Intervals");
    const auto cap = static_cast<std::size_t>(std::max(1, request.preferences.max_table_rows));
    const auto table = [&](const char* key, const std::string& title, std::vector<std::string> headers,
                           const std::function<std::vector<CellValue>(const Row&)>& cells) {
        if (!request.output_enabled(key, std::string(key) != "percentiles" || percentiles_by_default)) return;
        TableOutput t;
        t.key = key;
        t.title = title;
        t.headers = std::move(headers);
        const auto add = [&](const std::string& label, const Row& r) {
            t.rows.push_back({label, static_cast<std::int64_t>(r.n)});
            append(t.rows.back(), cells(r));
        };
        for (std::size_t i = 0; i < std::min(cap, rows.size()); ++i) add(groups[i].first, rows[i]);
        add("Total", total);
        if (rows.size() > cap) t.footnotes.push_back("Showing the first " + std::to_string(cap) + " of " + std::to_string(rows.size()) + " groups.");
        out.tables.push_back(std::move(t));
    };
    table("means_table", "Means Table with " + interval_name, {group_name, "Count", "Mean", "Standard Error", "Lower Limit", "Upper Limit"},
          [](const Row& r) { return std::vector<CellValue>{num_cell(r.mean), num_cell(r.se), num_cell(r.lower), num_cell(r.upper)}; });
    if (!percents->empty()) {
        std::vector<std::string> headers = {group_name, "Count"};
        for (double p : *percents) headers.push_back(fmt_num(p) + "%");
        table("percentiles", "Percentiles - " + data_name, std::move(headers), [](const Row& r) {
            std::vector<CellValue> c;
            for (double v : r.percentiles) c.push_back(num_cell(v));
            return c;
        });
    }

    const auto plot = [&](const char* key, const std::string& title, PlotKind kind) {
        PlotSpec p;
        p.key = key;
        p.title = title;
        p.kind = kind;
        p.x_label = group_name;
        p.y_label = data_name;
        return p;
    };
    const auto statistic = [&](const std::string& name, const std::function<double(const Row&)>& value, std::size_t color) {
        PlotSeries s;
        s.name = name;
        s.kind = PlotKind::Line;
        s.show_line = true;
        s.color = palette_color(color);
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const double v = value(rows[i]);
            if (!std::isfinite(v)) continue;
            s.x.push_back(static_cast<double>(i + 1));
            s.y.push_back(v);
            s.labels.push_back(groups[i].first);
        }
        return s;
    };
    if (request.output_enabled("scatterplot", false)) {
        auto p = plot("scatterplot", "Scatterplot by " + group_name, PlotKind::Scatter);
        PlotSeries s;
        s.name = data_name;
        s.color = palette_color(0);
        for (std::size_t i = 0; i < groups.size(); ++i) {
            for (double v : groups[i].second) {
                s.x.push_back(static_cast<double>(i + 1));
                s.y.push_back(v);
                s.labels.push_back(groups[i].first);
            }
        }
        p.series.push_back(std::move(s));
        out.plots.push_back(std::move(p));
    }
    if (request.output_enabled("means_plot", false)) {
        auto p = plot("means_plot", "Means Plot with " + interval_name, PlotKind::ErrorBar);
        auto s = statistic("Mean", [](const Row& r) { return r.mean; }, 0);
        s.kind = PlotKind::ErrorBar;
        for (const auto& r : rows) {
            if (!std::isfinite(r.mean)) continue;
            s.lower.push_back(std::isfinite(r.lower) ? r.lower : r.mean);  // a single value has no interval
            s.upper.push_back(std::isfinite(r.upper) ? r.upper : r.mean);
        }
        p.series.push_back(std::move(s));
        out.plots.push_back(std::move(p));
    }
    const auto simple = [&](const char* key, const std::string& name, const std::function<double(const Row&)>& value) {
        if (!request.output_enabled(key, false)) return;
        auto p = plot(key, name + " Plot", PlotKind::Line);
        p.y_label = name + " of " + data_name;
        p.series.push_back(statistic(name, value, 0));
        out.plots.push_back(std::move(p));
    };
    simple("median_plot", "Median", [](const Row& r) { return r.median; });
    simple("sigma_plot", "Standard Deviation", [](const Row& r) { return r.sigma; });
    simple("range_plot", "Range", [](const Row& r) { return r.range; });
    if (request.output_enabled("percentile_plot", false)) {
        auto p = plot("percentile_plot", "Percentile Plot", PlotKind::Line);
        const bool points = request.option_bool("percentile_points", true), lines = request.option_bool("percentile_lines", true);
        std::vector<PlotSeries> series;
        for (std::size_t j = 0; j < percents->size(); ++j) {
            series.push_back(statistic(fmt_num((*percents)[j]) + "%", [j](const Row& r) { return r.percentiles[j]; }, j));
        }
        if (request.option_bool("percentile_colors", false)) {
            // Bands between neighbouring percentiles, behind the lines.
            std::vector<std::size_t> order(percents->size());
            for (std::size_t j = 0; j < order.size(); ++j) order[j] = j;
            std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return (*percents)[a] < (*percents)[b]; });
            for (std::size_t j = 1; j < order.size(); ++j) {
                const auto &below = series[order[j - 1]], &above = series[order[j]];
                PlotSeries band = above;
                band.name = below.name + " - " + above.name;
                band.show_markers = false;
                band.labels.clear();
                band.lower = below.y;
                band.upper = above.y;
                p.series.push_back(std::move(band));
            }
        }
        if (request.option_bool("percentile_minimum", false)) series.push_back(statistic("Minimum", [](const Row& r) { return r.min; }, percents->size()));
        if (request.option_bool("percentile_maximum", false)) series.push_back(statistic("Maximum", [](const Row& r) { return r.max; }, percents->size() + 1));
        if (!points && !lines) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "The percentile plot needs points, lines or both");
        for (auto& s : series) {
            if (!points) s.show_markers = false;
            if (!lines) {
                s.kind = PlotKind::Scatter;
                s.show_line = false;
            }
            p.series.push_back(std::move(s));
        }
        out.plots.push_back(std::move(p));
    }
    return true;
}

}  // namespace st::proc::detail
