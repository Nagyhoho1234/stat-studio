#pragma once
// =============================================================================
//  describe_fitpanes.hpp — tail areas, critical values, distribution functions
//  and related panes shared by the distribution-fitting procedures
// =============================================================================

#include "describe_helpers.hpp"
#include "describe_probdist.hpp"

#include <algorithm>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace st::proc::detail {

struct NamedDist {
    std::string label;
    DistFunctions f;
    bool discrete{false};
};

// Comma-separated numbers. An item that is not a finite number is an error naming the option.
[[nodiscard]] st::core::Result<std::vector<double>> parse_number_list(const std::string& text, const std::string& key,
                                                                      std::size_t max_count);

// Options tail_x, critical_p and function, their panes and their saved columns.
[[nodiscard]] std::vector<st::engine::OptionSpec> distribution_pane_options();
[[nodiscard]] std::vector<st::engine::OutputPaneSpec> distribution_panes();
[[nodiscard]] std::vector<st::engine::SaveItemSpec> distribution_save_items();

struct PaneSettings {
    std::vector<double> tail_x;
    std::vector<double> critical_p;
    std::string function;
    double lo{0.0};  // plotted range
    double hi{1.0};
};

[[nodiscard]] st::core::Result<PaneSettings> read_pane_settings(const st::engine::ProcedureRequest& request,
                                                                double data_min, double data_max);

void add_distribution_panes(st::engine::ProcedureOutput& out, const st::engine::ProcedureRequest& request,
                            const PaneSettings& settings, const std::vector<NamedDist>& dists,
                            const std::string& x_label);

// Empirical cumulative distribution of a sorted uncensored sample with the fitted curves.
[[nodiscard]] st::engine::PlotSpec quantile_plot(const std::vector<double>& sorted, const std::vector<NamedDist>& dists,
                                                 const std::string& x_label);
// Data against the quantiles of the first distribution at p; both vectors ascend together.
[[nodiscard]] st::engine::PlotSpec quantile_quantile_plot(const std::vector<double>& values, const std::vector<double>& p,
                                                          const NamedDist& dist, const std::string& x_label);

// Options density_method and density_width; f(x) = sum W((x - x_i) / h) / (h n).
[[nodiscard]] std::vector<st::engine::OptionSpec> density_trace_options();
[[nodiscard]] st::engine::PlotSpec density_trace_plot(const std::vector<double>& sorted,
                                                      const st::engine::ProcedureRequest& request,
                                                      const std::string& x_label);

[[nodiscard]] st::engine::PlotSeries curve(std::string name, std::vector<double> x, std::vector<double> y,
                                           const char* color, const char* style = "solid");

// Uniform on (0, 1), never 0 or 1; the same sequence on every platform.
[[nodiscard]] inline double uniform01(std::mt19937_64& rng) { return (static_cast<double>(rng() >> 11) + 0.5) * 0x1.0p-53; }

// Value of a distribution function: PDF, CDF, Survivor, LogSurvivor or Hazard.
[[nodiscard]] double function_value(const std::string& what, const DistFunctions& f, double x, bool discrete);

// Box-and-whisker data: one entry per group with lower/upper = quartiles, extra = median, y = mean and
// size/z = whisker ends. Whiskers reach the most extreme values within 1.5 interquartile ranges of the box;
// values beyond them form a separate scatter series.
class BoxSeries {
public:
    explicit BoxSeries(const std::string& color) {
        box_.name = "Box & Whisker";
        box_.kind = st::engine::PlotKind::BoxWhisker;
        box_.color = color;
        outside_.name = "Outside points";
        outside_.kind = st::engine::PlotKind::Scatter;
        outside_.color = color;
    }

    // rows: source row of each value, or empty when unknown.
    void add(const std::string& label, const st::math::SummaryStats& stats, const std::vector<double>& values,
             const std::vector<std::size_t>& rows = {}) {
        const double position = static_cast<double>(box_.x.size() + 1);
        const double reach = 1.5 * stats.iqr;
        double low = stats.q1, high = stats.q3;
        for (std::size_t i = 0; i < values.size(); ++i) {
            const double v = values[i];
            if (v < stats.q1 - reach || v > stats.q3 + reach) {
                outside_.x.push_back(position);
                outside_.y.push_back(v);
                if (!rows.empty()) outside_.row_indices.push_back(rows[i]);
            } else {
                low = std::min(low, v);
                high = std::max(high, v);
            }
        }
        box_.x.push_back(position);
        box_.y.push_back(stats.mean);
        box_.lower.push_back(stats.q1);
        box_.upper.push_back(stats.q3);
        box_.extra.push_back(stats.median);
        box_.size.push_back(low);
        box_.z.push_back(high);
        box_.labels.push_back(label);
    }

    void append_to(st::engine::PlotSpec& plot) {
        plot.series.push_back(std::move(box_));
        if (!outside_.x.empty()) plot.series.push_back(std::move(outside_));
    }

private:
    st::engine::PlotSeries box_;
    st::engine::PlotSeries outside_;
};

struct Limits { double lower, upper; };
// Normal-theory limits for the percentile with cumulative probability p, from the mean and standard deviation of
// n values. z = standard normal quantile of the confidence (two-sided: of (1 + confidence) / 2). The approximation
// xbar + s (zp -+ sqrt(zp^2 - a b)) / a with a = 1 - z^2 / (2 (n - 1)), b = zp^2 - z^2 / n reproduces every limit
// printed in the One Variable Analysis specification. NaN when the sample is too small.
[[nodiscard]] Limits percentile_normal_limits(double mean, double sd, double n, double p, double z);

template <typename T>
void append(std::vector<T>& to, std::vector<T> from) {
    for (auto& v : from) to.push_back(std::move(v));
}

}  // namespace st::proc::detail
