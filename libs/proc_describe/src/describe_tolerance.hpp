#pragma once
// =============================================================================
//  describe_tolerance.hpp — tolerance limits of samples from many distributions
// =============================================================================

#include "describe_censfit.hpp"

#include <optional>
#include <string>
#include <vector>

namespace st::proc::detail {

enum class LimitSide { TwoSided, Lower, Upper };

[[nodiscard]] st::core::Result<LimitSide> parse_limit_side(const std::string& text, const std::string& option);

// Limits that contain at least the proportion P of the population with the given confidence. NaN = not requested or not computable.
struct ToleranceLimits {
    double lower{0.0};
    double upper{0.0};
    double factor{0.0};         // K of the normal limits, otherwise NaN
    DistributionFit fit;        // fitted distribution, in the metric in which it was fitted
    std::vector<double> data;   // the sample in that metric (ascending)
    std::string fit_key;        // name and settings of the fit
    CensFitSettings fit_settings;
    std::string note;
};

struct ToleranceSettings {
    LimitSide side{LimitSide::TwoSided};
    double confidence{0.95};
    double proportion{0.99};
    double threshold{0.0};         // lognormal, Weibull, exponential, gamma, and T of the power transformation
    double pareto_threshold{1.0};
    double power{1.0};             // "Power" only
};

// Keys: Normal, Lognormal, Weibull, Power, Cauchy, Exponential, Exponential2, Gamma, Laplace, LargestExtremeValue, Pareto and
// SmallestExtremeValue. sorted: ascending, not constant.
[[nodiscard]] const std::vector<std::string>& tolerance_distributions();
[[nodiscard]] st::core::Result<ToleranceLimits> tolerance_limits(const std::string& key, const std::vector<double>& sorted,
                                                                 const ToleranceSettings& settings, const st::core::JobContext& job);

// Nonparametric limits from the d-th smallest and d-th largest of n values.
[[nodiscard]] double free_proportion(double n, double depth, double confidence, LimitSide side);
[[nodiscard]] double free_confidence(double n, double depth, double proportion, LimitSide side);

// Values in row order; labels may be null.
[[nodiscard]] st::engine::PlotSpec tolerance_run_chart(const NumericColumnData& data, const st::model::Column* labels);

// TOLERANCE for a "distribution" other than Nonparametric.
[[nodiscard]] std::vector<st::engine::OptionSpec> tolerance_options();
[[nodiscard]] st::core::Result<st::engine::ProcedureOutput> run_tolerance(const st::model::DataBook& databook, const st::engine::ProcedureRequest& request,
                                                                          const NumericColumnData& data, const st::core::JobContext& job);

// Panes "normal_tolerance" and "free_tolerance" of DISTFIT.
[[nodiscard]] std::vector<st::engine::OptionSpec> tolerance_pane_options();
[[nodiscard]] std::vector<st::engine::OutputPaneSpec> tolerance_panes();
[[nodiscard]] st::core::Result<bool> add_tolerance_panes(st::engine::ProcedureOutput& out, const st::engine::ProcedureRequest& request,
                                                         const std::vector<double>& sorted, const std::string& name);

}  // namespace st::proc::detail
