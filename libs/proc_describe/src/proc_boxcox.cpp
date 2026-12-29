// =============================================================================
//  proc_boxcox.cpp — BOXCOXREG, POWERTRANS
// =============================================================================

#include "describe_fitpanes.hpp"
#include "describe_gof.hpp"
#include "describe_helpers.hpp"

#include "st/engine/registry.hpp"
#include "st/math/descriptive.hpp"
#include "st/math/distributions.hpp"
#include "st/math/optimize.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

namespace st::proc {

using namespace st::engine;
using namespace st::proc::detail;

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kPowerLimit = 5.0;  // powers are searched in [-5, 5]

double yeojohnson_transform(double y, double lam) {
    if (y >= 0.0) {
        if (std::abs(lam) < 1e-7) return std::log1p(y);
        return (std::pow(y + 1.0, lam) - 1.0) / lam;
    } else {
        const double l2 = 2.0 - lam;
        if (std::abs(l2) < 1e-7) return -std::log1p(-y);
        return -(std::pow(1.0 - y, l2) - 1.0) / l2;
    }
}

double yeojohnson_profile_ll(const std::vector<double>& y, double lam) {
    const std::size_t n = y.size();
    const double nd = static_cast<double>(n);
    std::vector<double> yt(n);
    double sum = 0.0;
    double jac = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        yt[i] = yeojohnson_transform(y[i], lam);
        sum += yt[i];
        if (y[i] >= 0.0) jac += (lam - 1.0) * std::log1p(y[i]);
        else jac += (1.0 - lam) * std::log1p(-y[i]);
    }
    const double mean = sum / nd;
    double ss = 0.0;
    for (double v : yt) {
        const double d = v - mean;
        ss += d * d;
    }
    const double var = std::max(ss / nd, 1e-30);
    return -0.5 * nd * std::log(var) + jac;
}

// ---- Power model shared by both procedures ----------------------------------

struct PowerOptions {
    bool optimize{true};
    double power{1.0};
    double shift{0.0};
    double lambda_min{-2.0};
    double lambda_max{2.0};
    int resolution{20};
};

std::vector<OptionSpec> power_options() {
    return {
        {"optimize", "Optimize power", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Estimate the power instead of using the value below"},
        {"power", "Power (lambda1)", OptionKind::Double, 1.0, -kPowerLimit, kPowerLimit, true, {}, "Power used when Optimize is off"},
        {"shift", "Shift (lambda2)", OptionKind::Double, 0.0, 0.0, 0.0, false, {}, "Added to the data before the power is applied"},
        {"lambda_min", "Minimum lambda1 (MSE panes)", OptionKind::Double, -2.0, -kPowerLimit, kPowerLimit, true, {}, "Smallest power in the MSE table and plot"},
        {"lambda_max", "Maximum lambda1 (MSE panes)", OptionKind::Double, 2.0, -kPowerLimit, kPowerLimit, true, {}, "Largest power in the MSE table and plot"},
        {"resolution", "MSE table increments", OptionKind::Int, 20, 1.0, 200.0, true, {}, "Number of increments in the MSE table"}
    };
}

st::core::Result<PowerOptions> read_power_options(const ProcedureRequest& request) {
    PowerOptions o;
    o.optimize = request.option_bool("optimize", o.optimize);
    o.power = request.option_double("power", o.power);
    o.shift = request.option_double("shift", o.shift);
    o.lambda_min = request.option_double("lambda_min", o.lambda_min);
    o.lambda_max = request.option_double("lambda_max", o.lambda_max);
    o.resolution = request.option_int("resolution", o.resolution);
    const auto in_range = [](double v) { return std::abs(v) <= kPowerLimit; };  // false for NaN
    const char* problem = nullptr;
    if (!in_range(o.power)) problem = "power must be between -5 and 5";
    else if (!(std::abs(o.shift) <= 1e75)) problem = "shift must be a finite number";
    else if (!in_range(o.lambda_min) || !in_range(o.lambda_max)) problem = "lambda_min and lambda_max must be between -5 and 5";
    else if (!(o.lambda_min < o.lambda_max)) problem = "lambda_min must be less than lambda_max";
    else if (o.resolution < 1 || o.resolution > 200) problem = "resolution must be between 1 and 200";
    if (problem) return st::core::make_error(st::core::ErrorCode::InvalidArgument, problem);
    return o;
}

st::core::Error nonpositive_error(const std::string& name) {
    return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                name + " + shift must be positive for a Box-Cox transformation; increase the shift");
}

// The standardized Box-Cox transformation of positive values y + shift with geometric mean g:
//   W = 1 + ((y + shift)^lam - 1) / (lam g^(lam-1)),   or 1 + g ln(y + shift) when lam = 0.
class PowerModel {
public:
    PowerModel(const std::vector<double>& y, double shift) : shift_(shift) {
        log_u_.reserve(y.size());
        for (double v : y) log_u_.push_back(std::log(v + shift));
        log_g_ = std::accumulate(log_u_.begin(), log_u_.end(), 0.0) / static_cast<double>(y.size());
        for (double& v : log_u_) v -= log_g_;
    }

    [[nodiscard]] double geometric_mean() const { return std::exp(log_g_); }

    // W up to an additive constant. Written in terms of u = (y + shift) / g to avoid cancellation.
    [[nodiscard]] std::vector<double> scaled(double lam) const {
        const double g = geometric_mean();
        std::vector<double> out(log_u_.size());
        for (std::size_t i = 0; i < out.size(); ++i) out[i] = g * unit_power(log_u_[i], lam);
        return out;
    }

    [[nodiscard]] double offset(double lam) const {
        // W - scaled = 1 + g (1 - g^-lam) / lam
        return 1.0 - geometric_mean() * unit_power(-log_g_, lam);
    }

    [[nodiscard]] std::vector<double> transform(double lam) const {
        auto out = scaled(lam);
        const double c = offset(lam);
        for (double& v : out) v += c;
        return out;
    }

    // y for a value on the scaled() axis; NaN if no such y exists.
    [[nodiscard]] double inverse(double s, double lam) const {
        const double t = s / geometric_mean();
        double log_u = t;
        if (std::abs(lam) >= kZeroPower) {
            if (1.0 + lam * t <= 0.0) return kNaN;
            log_u = std::log1p(lam * t) / lam;
        }
        const double y = std::exp(log_u + log_g_) - shift_;
        return std::isfinite(y) ? y : kNaN;
    }

private:
    static constexpr double kZeroPower = 1e-10;
    static double unit_power(double log_u, double lam) {
        return std::abs(lam) < kZeroPower ? log_u : std::expm1(lam * log_u) / lam;
    }

    double shift_;
    double log_g_{0.0};
    std::vector<double> log_u_;  // ln((y + shift) / g)
};

double centered_ss(const std::vector<double>& v) {
    const double mean = std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
    double ss = 0.0;
    for (double x : v) ss += (x - mean) * (x - mean);
    return ss;
}

struct PowerFit {
    double lambda{1.0};
    double ci_lower{kNaN};  // NaN: not found within the search range, or power not estimated
    double ci_upper{kNaN};
    bool at_limit{false};
};

// Minimizes the error sum of squares sse(lambda); the 95% interval is the likelihood-ratio interval
// { lambda : n ln(sse(lambda) / sse_min) <= chi2(.95; 1) }.
st::core::Result<PowerFit> estimate_power(const std::function<double(double)>& sse, double n, const PowerOptions& o) {
    PowerFit fit;
    if (!o.optimize) {
        fit.lambda = o.power;
        if (!std::isfinite(sse(fit.lambda))) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "The data cannot be raised to this power without overflow");
        }
        return fit;
    }
    const auto nll = [&](double lam) {
        const double s = sse(lam);
        return std::isfinite(s) ? 0.5 * n * std::log(std::max(s, 1e-300)) : 1e300;
    };
    constexpr int kGrid = 100;
    const double step = 2.0 * kPowerLimit / kGrid;
    double best = 0.0;
    double best_val = nll(0.0);
    for (int i = 0; i <= kGrid; ++i) {
        const double lam = -kPowerLimit + step * i;
        const double v = nll(lam);
        if (v < best_val) {
            best_val = v;
            best = lam;
        }
    }
    const auto opt = st::math::minimize_1d(nll, std::max(-kPowerLimit, best - step), std::min(kPowerLimit, best + step), 1e-9, 200);
    fit.lambda = opt.x[0];
    if (opt.fval >= 1e299) {
        return st::core::make_error(st::core::ErrorCode::ConvergenceFailed, "The power cannot be estimated from these data");
    }
    fit.at_limit = std::abs(fit.lambda) > kPowerLimit - 1e-6;

    const double cutoff = opt.fval + 0.5 * st::math::chi2_quantile(0.95, 1.0);
    const auto crossing = [&](double end) {
        if (nll(end) < cutoff) return kNaN;
        double in = fit.lambda, outside = end;
        for (int i = 0; i < 100 && std::abs(outside - in) > 1e-10; ++i) {
            const double mid = 0.5 * (in + outside);
            (nll(mid) < cutoff ? in : outside) = mid;
        }
        return 0.5 * (in + outside);
    };
    if (!fit.at_limit) {
        fit.ci_lower = crossing(-kPowerLimit);
        fit.ci_upper = crossing(kPowerLimit);
    }
    return fit;
}

// Scalars and warnings common to both procedures.
void report_power(ProcedureOutput& out, const PowerFit& fit, const PowerOptions& o, double g) {
    out.scalars["lambda"] = fit.lambda;
    out.scalars["shift"] = o.shift;
    out.scalars["geometric_mean"] = g;
    if (!o.optimize) return;
    if (std::isfinite(fit.ci_lower)) out.scalars["ci_lower"] = fit.ci_lower;
    if (std::isfinite(fit.ci_upper)) out.scalars["ci_upper"] = fit.ci_upper;
    if (fit.at_limit) {
        out.warnings.push_back("The best power lies at the edge of the search range (-5 to 5); it is not a true optimum and has no confidence interval.");
        out.alert_status = "warning";
    } else if (std::isnan(fit.ci_lower) || std::isnan(fit.ci_upper)) {
        out.warnings.push_back("A confidence limit for the power lies outside the search range (-5 to 5) and is not shown.");
    }
}

std::vector<std::vector<CellValue>> power_rows(const PowerFit& fit, const PowerOptions& o, double g) {
    std::vector<std::vector<CellValue>> rows = {
        {o.optimize ? "Power (lambda1), optimized" : "Power (lambda1), specified", fit.lambda},
        {"Shift (lambda2)", o.shift},
        {"Geometric mean", g}
    };
    if (o.optimize) {
        rows.push_back({"Approx. 95% confidence limit for power, lower", num_cell(fit.ci_lower)});
        rows.push_back({"Approx. 95% confidence limit for power, upper", num_cell(fit.ci_upper)});
    }
    return rows;
}

TableOutput mse_table(const PowerOptions& o, const std::function<double(double)>& mse) {
    TableOutput t;
    t.key = "mse_table";
    t.title = "MSE Comparison Table (shift = " + fmt_num(o.shift) + ")";
    t.headers = {"lambda1", "MSE"};
    for (int i = 0; i <= o.resolution; ++i) {
        double lam = o.lambda_min + (o.lambda_max - o.lambda_min) * static_cast<double>(i) / o.resolution;
        if (std::abs(lam) < 1e-12) lam = 0.0;
        const double v = mse(lam);
        t.rows.push_back({lam, std::isfinite(v) ? CellValue{v} : CellValue{std::monostate{}}});
    }
    return t;
}

PlotSpec mse_plot(const PowerFit& fit, const PowerOptions& o, const std::function<double(double)>& mse) {
    PlotSpec p;
    p.key = "mse_plot";
    p.title = "MSE Comparison";
    p.kind = PlotKind::Line;
    p.x_label = "lambda1";
    p.y_label = "MSE";
    PlotSeries s;
    s.name = "MSE";
    s.kind = PlotKind::Line;
    for (int i = 0; i <= 100; ++i) {
        const double lam = o.lambda_min + (o.lambda_max - o.lambda_min) * i / 100.0;
        const double v = mse(lam);
        if (!std::isfinite(v)) continue;
        s.x.push_back(lam);
        s.y.push_back(v);
    }
    s.show_markers = false;
    s.show_line = true;
    s.color = palette_color(0);
    p.series.push_back(std::move(s));
    p.ref_lines.push_back({false, fit.lambda, "Power", "#DC2626", "dash"});
    if (std::isfinite(fit.ci_lower)) p.ref_lines.push_back({false, fit.ci_lower, "Lower 95%", "#16A34A", "dot"});
    if (std::isfinite(fit.ci_upper)) p.ref_lines.push_back({false, fit.ci_upper, "Upper 95%", "#16A34A", "dot"});
    return p;
}

// Z scores of the skewness and kurtosis of the transformed values (or residuals) against the power.
PlotSpec skewness_kurtosis_plot(const PowerFit& fit, const PowerOptions& o, const std::function<std::vector<double>(double)>& values) {
    PlotSpec p;
    p.key = "skewness_kurtosis_plot";
    p.title = "Skewness and Kurtosis Plot (shift = " + fmt_num(o.shift) + ")";
    p.kind = PlotKind::Line;
    p.x_label = "lambda1";
    p.y_label = "Z-score";
    std::array<std::vector<double>, 2> xs, ys;
    for (int i = 0; i <= 100; ++i) {
        const double lam = o.lambda_min + (o.lambda_max - o.lambda_min) * i / 100.0;
        const auto v = values(lam);
        if (!std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); })) continue;
        const std::array<ZTest, 2> tests = {skewness_z_test(v), kurtosis_z_test(v)};
        for (std::size_t j = 0; j < 2; ++j) {
            if (!tests[j].valid) continue;
            xs[j].push_back(lam);
            ys[j].push_back(tests[j].z);
        }
    }
    if (xs[0].empty()) p.subtitle = "Not computable: at least 8 varying values are required";
    else if (xs[1].empty()) p.subtitle = "Kurtosis is not computable: at least 20 values are required";
    if (!xs[0].empty()) p.series.push_back(curve("skewness", std::move(xs[0]), std::move(ys[0]), palette_color(0)));
    if (!xs[1].empty()) p.series.push_back(curve("kurtosis", std::move(xs[1]), std::move(ys[1]), palette_color(1)));
    for (double y : {-2.0, 0.0, 2.0}) p.ref_lines.push_back({true, y, "", "#475569", "dash"});
    p.ref_lines.push_back({false, fit.lambda, "Power", "#DC2626", "dash"});
    if (std::isfinite(fit.ci_lower)) p.ref_lines.push_back({false, fit.ci_lower, "Lower 95%", "#16A34A", "dot"});
    if (std::isfinite(fit.ci_upper)) p.ref_lines.push_back({false, fit.ci_upper, "Upper 95%", "#16A34A", "dot"});
    return p;
}

PlotSeries line_series(const std::string& name, std::vector<double> x, std::vector<double> y, const char* color,
                       const char* style = "solid") {
    PlotSeries s;
    s.name = name;
    s.kind = PlotKind::Line;
    s.x = std::move(x);
    s.y = std::move(y);
    s.show_markers = false;
    s.show_line = true;
    s.color = color;
    s.line_style = style;
    return s;
}

PlotSpec scatter_plot(const std::string& key, const std::string& title, const std::string& x_label,
                      const std::string& y_label, std::vector<double> x, std::vector<double> y) {
    PlotSpec p;
    p.key = key;
    p.title = title;
    p.kind = PlotKind::Scatter;
    p.x_label = x_label;
    p.y_label = y_label;
    PlotSeries s;
    s.name = "Data";
    s.kind = PlotKind::Scatter;
    s.x = std::move(x);
    s.y = std::move(y);
    s.color = palette_color(0);
    p.series.push_back(std::move(s));
    return p;
}

PlotSpec normal_qq_plot(std::vector<double> v, const std::string& name) {
    std::sort(v.begin(), v.end());
    const double n = static_cast<double>(v.size());
    std::vector<double> q(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) q[i] = st::math::normal_quantile((static_cast<double>(i) + 0.5) / n);
    const double mean = std::accumulate(v.begin(), v.end(), 0.0) / n;
    const double sd = std::sqrt(centered_ss(v) / (n - 1.0));
    const double q0 = q.front(), q1 = q.back();
    auto p = scatter_plot("qq_plot", "Normal Q-Q Plot for " + name, "Normal Quantiles", name, std::move(q), std::move(v));
    p.kind = PlotKind::ProbabilityPlot;
    p.series.push_back(line_series("Mean and sigma line", {q0, q1}, {mean + sd * q0, mean + sd * q1}, "#DC2626", "dash"));
    return p;
}

// =============================================================================
//  22. BOXCOXREG — Box-Cox Transformation of Y in a Simple Regression on X
// =============================================================================
class BoxCoxProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "BOXCOXREG",
            "Box-Cox Transformations",
            "Describe/Numeric Data/Box-Cox Transformations",
            "Describe",
            "Finds the power transformation of Y that minimizes the mean squared error of a linear regression on X, with ANOVA, lack-of-fit test, forecasts and residual diagnostics.",
            "Box-Cox Transformations.md",
            {"boxcox", "transformation", "regression", "lambda", "power"},
            {"BOXCOX"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Y (dependent variable)", InputKind::NumericColumn, true, "Values must be positive after adding the shift", ""},
            {"X", "X (independent variable)", InputKind::NumericColumn, true, "Numeric column", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        auto o = power_options();
        o.push_back({"confidence_level", "Confidence level (%)", OptionKind::Double, nullptr, 50.0, 99.99, true, {},
                     "For prediction and confidence limits; blank = system preference"});
        o.push_back({"forecast_at", "Forecast at X", OptionKind::String, "", 0.0, 0.0, false, {},
                     "Comma-separated values of X; blank = minimum and maximum of X"});
        append(o, std::vector<OptionSpec>{
            {"limit_type", "Type of limits", OptionKind::Enum, "Two-sided", 0.0, 0.0, false, {"Two-sided", "Lower", "Upper"},
             "Prediction and confidence limits, or a one-sided bound; applies to the forecasts, the plot and the saved limits"},
            {"prediction_limits", "Plot prediction limits", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Plot of Fitted Model"},
            {"confidence_limits", "Plot confidence limits", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Plot of Fitted Model"},
            {"shade_limits", "Shade 2-sided limits", OptionKind::Bool, false, 0.0, 0.0, false, {}, "Plot of Fitted Model"},
            {"x_resolution", "X-axis resolution", OptionKind::Int, 101, 2.0, 1001.0, true, {}, "Number of points in the Plot of Fitted Model"},
            {"residual_type", "Residuals to plot", OptionKind::Enum, "Ordinary", 0.0, 0.0, false, {"Ordinary", "Studentized"}, "Residual plots"}});
        return o;
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Power and Fit Statistics", OutputKind::Table, true, {}},
            {"coefficients", "Coefficients", OutputKind::Table, true, {}},
            {"anova", "Analysis of Variance with Lack-of-Fit", OutputKind::Table, true, {}},
            {"forecasts", "Predicted Values", OutputKind::Table, true, {}},
            {"unusual", "Unusual Residuals", OutputKind::Table, true, {}},
            {"influential", "Influential Points", OutputKind::Table, true, {}},
            {"mse_table", "MSE Comparison Table", OutputKind::Table, true, {}},
            {"fitted_plot", "Plot of Fitted Model", OutputKind::Plot, true, {}},
            {"mse_plot", "MSE Comparison Plot", OutputKind::Plot, true, {}},
            {"observed_plot", "Observed versus Predicted", OutputKind::Plot, true, {}},
            {"residual_x_plot", "Residuals versus X", OutputKind::Plot, true, {}},
            {"residual_pred_plot", "Residuals versus Predicted", OutputKind::Plot, false, {}},
            {"residual_row_plot", "Residuals versus Row", OutputKind::Plot, false, {}},
            {"qq_plot", "Residual Probability Plot", OutputKind::Plot, false, {}},
            {"skewness_kurtosis_plot", "Skewness and Kurtosis Plot", OutputKind::Plot, false, {}}
        };
    }

    std::vector<SaveItemSpec> save_items() const override {
        return {
            {"transformed", "Transformed Y (W)", "BOXCOX_DATA", "Standardized Box-Cox transformation of Y"},
            {"predicted", "Predicted Y", "PREDICTED", "Prediction in the original units"},
            {"residuals", "Residuals (W)", "RESIDUALS", "Residuals in the transformed metric"},
            {"studentized", "Studentized residuals", "SRESIDUALS", "Externally studentized residuals"},
            {"leverage", "Leverages", "LEVERAGES", "Leverage of each observation"},
            {"prediction_lower", "Lower limits for predictions", "LPLIMS", "Lower prediction limit of Y at each X"},
            {"prediction_upper", "Upper limits for predictions", "UPLIMS", "Upper prediction limit of Y at each X"},
            {"mean_lower", "Lower limits for forecast means", "LCLIMS", "Lower confidence limit for the mean at each X"},
            {"mean_upper", "Upper limits for forecast means", "UCLIMS", "Upper confidence limit for the mean at each X"}
        };
    }

    st::core::Result<ProcedureOutput> run(const st::model::DataBook& databook,
                                          const ProcedureRequest& request,
                                          st::core::JobContext& job) const override {
        using st::core::ErrorCode;
        using st::core::make_error;
        using st::math::DistKind;
        if (job.is_cancelled()) return make_error(ErrorCode::Cancelled, "Cancelled");
        const std::string y_in = request.input_str("Y"), x_in = request.input_str("X");
        if (y_in.empty() || x_in.empty()) return make_error(ErrorCode::InvalidArgument, "Both a Y and an X column are required");
        const auto md_res = extract_multi_numeric(databook, request, {y_in, x_in});
        if (!md_res) return md_res.error();
        const auto& md = *md_res;
        const auto& y = md.cols[0];
        const auto& x = md.cols[1];
        const std::string &y_name = md.names[0], &x_name = md.names[1];
        const std::size_t n = y.size();
        if (n < 4) return make_error(ErrorCode::InsufficientData, "At least 4 complete observations required");
        for (std::size_t j = 0; j < 2; ++j) {
            if (auto err = require_variation(md.cols[j], md.names[j])) return *err;
        }
        const auto po_res = read_power_options(request);
        if (!po_res) return po_res.error();
        const auto& po = *po_res;
        if (*std::min_element(y.begin(), y.end()) + po.shift <= 0.0) return nonpositive_error(y_name);
        std::vector<double> fx;
        for (const auto& item : split_column_list(request.option_str("forecast_at"))) {
            std::size_t used = 0;
            double v = kNaN;
            try { v = std::stod(item, &used); } catch (const std::exception&) { used = 0; }
            if (used != item.size() || !(std::abs(v) <= 1e75)) {
                return make_error(ErrorCode::InvalidArgument, "forecast_at: not a number: " + item);
            }
            fx.push_back(v);
        }
        if (fx.empty()) {
            const auto [mn, mx] = std::minmax_element(x.begin(), x.end());
            fx = {*mn, *mx};
        }

        // Regression on x. X does not change with the power, so its moments are computed once.
        const double nd = static_cast<double>(n);
        const double x_mean = std::accumulate(x.begin(), x.end(), 0.0) / nd;
        const double sxx = centered_ss(x);
        struct Line { double slope; double mean; double sst; double sse; };
        const auto regress = [&](const std::vector<double>& w) {
            Line l{0.0, std::accumulate(w.begin(), w.end(), 0.0) / nd, 0.0, 0.0};
            double sxy = 0.0;
            for (std::size_t i = 0; i < n; ++i) sxy += (x[i] - x_mean) * (w[i] - l.mean);
            l.slope = sxy / sxx;
            for (std::size_t i = 0; i < n; ++i) {
                const double d = w[i] - l.mean;
                const double e = d - l.slope * (x[i] - x_mean);
                l.sst += d * d;
                l.sse += e * e;
            }
            return l;
        };
        const PowerModel model(y, po.shift);
        const auto fit_res = estimate_power([&](double lam) { return regress(model.scaled(lam)).sse; }, nd, po);
        if (!fit_res) return fit_res.error();
        const auto& fit = *fit_res;
        const double lam = fit.lambda;
        const double g = model.geometric_mean();

        const auto w = model.scaled(lam);  // differs from W by the constant `offset`
        const double offset = model.offset(lam);
        const Line line = regress(w);
        const double df = nd - 2.0;
        const double mse = line.sse / df;
        const double ssm = std::max(0.0, line.sst - line.sse);
        const double b1 = line.slope;
        const double b0 = line.mean - b1 * x_mean + offset;
        if (!std::isfinite(line.sst) || !(line.sst > 0.0) || !std::isfinite(offset)) {
            return make_error(ErrorCode::InvalidArgument, "The transformed values cannot be computed; rescale Y or choose another power");
        }
        // An exact fit leaves only rounding error; its tests are infinite rather than merely huge.
        const bool exact = line.sse <= 1e-24 * line.sst;
        const double inf = std::numeric_limits<double>::infinity();
        const double se1 = exact ? 0.0 : std::sqrt(mse / sxx);
        const double se0 = exact ? 0.0 : std::sqrt(mse * (1.0 / nd + x_mean * x_mean / sxx));
        const auto ratio = [&](double a, double b) { return b > 0.0 ? a / b : (a == 0.0 ? kNaN : std::copysign(inf, a)); };
        const auto t_p = [&](double t) { return st::math::t_two_sided_p(t, df); };
        const double t0 = ratio(b0, se0), t1 = ratio(b1, se1);
        const double f = exact ? inf : ssm / mse;
        const double f_p = dist_sf(DistKind::FisherF, f, {1.0, df});
        const double r = std::copysign(std::sqrt(std::clamp(1.0 - line.sse / line.sst, 0.0, 1.0)), b1);

        std::vector<double> pred_w(n), resid(n), lever(n), stud(n, kNaN), pred_y(n), w_true(n), rows(n);
        double mae = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double dx = x[i] - x_mean;
            pred_w[i] = line.mean + b1 * dx;
            resid[i] = w[i] - pred_w[i];
            lever[i] = 1.0 / nd + dx * dx / sxx;
            const double h = 1.0 - lever[i];
            const double s2 = (line.sse - resid[i] * resid[i] / h) / (df - 1.0);
            if (!exact && h > 1e-12 && s2 > 0.0) stud[i] = resid[i] / std::sqrt(s2 * h);
            pred_y[i] = model.inverse(pred_w[i], lam);
            w_true[i] = w[i] + offset;
            rows[i] = static_cast<double>(md.row_indices[i] + 1);
            mae += std::abs(resid[i]) / nd;
        }

        ProcedureOutput out;
        out.procedure_id = "BOXCOXREG";
        out.title = "Box-Cox Transformations - " + y_name + " vs. " + x_name;
        report_power(out, fit, po, g);
        out.scalars["intercept"] = b0;
        out.scalars["slope"] = b1;
        out.scalars["se_intercept"] = se0;
        out.scalars["se_slope"] = se1;
        out.scalars["t_slope"] = t1;
        out.scalars["ss_model"] = ssm;
        out.scalars["ss_residual"] = line.sse;
        out.scalars["mse"] = mse;
        out.scalars["f_ratio"] = f;
        out.scalars["p_value"] = f_p;
        out.scalars["correlation"] = r;
        out.scalars["r_squared_pct"] = 100.0 * r * r;
        out.scalars["see"] = std::sqrt(mse);
        out.scalars["mae"] = mae;

        if (request.output_enabled("summary")) {
            TableOutput t;
            t.key = "summary";
            t.title = "Box-Cox Transformation of " + y_name;
            t.headers = {"Item", "Value"};
            t.rows = power_rows(fit, po, g);
            t.rows.push_back({"Number of observations", static_cast<std::int64_t>(n)});
            t.rows.push_back({"Correlation coefficient", r});
            t.rows.push_back({"R-squared (%)", 100.0 * r * r});
            t.rows.push_back({"Standard error of est.", std::sqrt(mse)});
            t.rows.push_back({"Mean absolute error", mae});
            t.footnotes.push_back("Model: W = " + fmt_num(b0) + (b1 < 0.0 ? " - " : " + ") + fmt_num(std::abs(b1)) + " * " + x_name);
            t.footnotes.push_back("W = 1 + ((Y + shift)^power - 1) / (power * g^(power - 1)), or 1 + g ln(Y + shift) "
                                  "when power = 0; g = geometric mean of Y + shift.");
            if (md.dropped_rows > 0) t.footnotes.push_back("Rows omitted because of missing values: " + std::to_string(md.dropped_rows));
            out.tables.push_back(std::move(t));
        }
        if (request.output_enabled("coefficients")) {
            TableOutput t;
            t.key = "coefficients";
            t.title = "Coefficients (dependent variable: transformed " + y_name + ")";
            t.headers = {"Parameter", "Estimate", "Std. Error", "T Statistic", "P-Value"};
            t.rows = {{"Intercept", b0, se0, num_cell(t0), num_cell(t_p(t0))},
                      {"Slope", b1, se1, num_cell(t1), num_cell(t_p(t1))}};
            out.tables.push_back(std::move(t));
        }
        if (request.output_enabled("anova")) {
            const CellValue blank = std::monostate{};
            TableOutput t;
            t.key = "anova";
            t.title = "Analysis of Variance";
            t.headers = {"Source", "Sum of Squares", "Df", "Mean Square", "F-Ratio", "P-Value"};
            t.rows = {{"Model", ssm, static_cast<std::int64_t>(1), ssm, f, f_p},
                      {"Residual", line.sse, static_cast<std::int64_t>(n - 2), mse, blank, blank}};
            // Lack of fit: needs replicated X values and more than 2 distinct ones.
            std::vector<std::size_t> idx(n);
            std::iota(idx.begin(), idx.end(), std::size_t{0});
            std::sort(idx.begin(), idx.end(), [&](std::size_t a, std::size_t b) { return x[a] < x[b]; });
            double pure = 0.0;
            std::size_t distinct = 0;
            for (std::size_t i = 0; i < n;) {
                std::vector<double> group;
                const double xv = x[idx[i]];
                for (; i < n && x[idx[i]] == xv; ++i) group.push_back(w[idx[i]]);
                pure += centered_ss(group);
                ++distinct;
            }
            if (distinct > 2 && distinct < n) {
                const double df_l = static_cast<double>(distinct - 2), df_p = static_cast<double>(n - distinct);
                const double lack = std::max(0.0, line.sse - pure);
                const double fl = exact ? kNaN : ratio(lack / df_l, pure / df_p);
                const double pl = std::isnan(fl) ? kNaN : dist_sf(DistKind::FisherF, fl, {df_l, df_p});
                t.rows.push_back({"  Lack-of-Fit", lack, static_cast<std::int64_t>(distinct - 2), lack / df_l, num_cell(fl), num_cell(pl)});
                t.rows.push_back({"  Pure Error", pure, static_cast<std::int64_t>(n - distinct), pure / df_p, blank, blank});
                out.scalars["ss_lack_of_fit"] = lack;
                out.scalars["ss_pure_error"] = pure;
                if (!std::isnan(fl)) {
                    out.scalars["f_lack_of_fit"] = fl;
                    out.scalars["p_lack_of_fit"] = pl;
                }
            }
            t.rows.push_back({"Total (Corr.)", line.sst, static_cast<std::int64_t>(n - 1), blank, blank, blank});
            out.tables.push_back(std::move(t));
        }

        // Limits are computed for W and transformed back. A limit with no counterpart in Y is blank.
        const double conf = normalize_conf_level(request.option_double("confidence_level", request.preferences.confidence_level));
        const std::string limit_type = to_lower_ascii(request.option_str("limit_type", "Two-sided"));
        if (limit_type != "two-sided" && limit_type != "lower" && limit_type != "upper") {
            return make_error(ErrorCode::InvalidArgument, "limit_type must be Two-sided, Lower or Upper");
        }
        const bool lower = limit_type != "upper", upper = limit_type != "lower", two_sided = lower && upper;
        const double tq = st::math::t_quantile(two_sided ? 0.5 + 0.5 * conf : conf, df);
        struct Forecast { double y, pred_lo, pred_hi, conf_lo, conf_hi; };
        const auto forecast = [&](double at) {
            const double c = line.mean + b1 * (at - x_mean);
            const double h = 1.0 / nd + (at - x_mean) * (at - x_mean) / sxx;
            const double hp = tq * std::sqrt(mse * (1.0 + h)), hc = tq * std::sqrt(mse * h);
            const auto low = [&](double v) { return lower ? model.inverse(v, lam) : kNaN; };
            const auto high = [&](double v) { return upper ? model.inverse(v, lam) : kNaN; };
            return Forecast{model.inverse(c, lam), low(c - hp), high(c + hp), low(c - hc), high(c + hc)};
        };
        if (request.output_enabled("forecasts")) {
            TableOutput t;
            t.key = "forecasts";
            t.title = "Predicted Values of " + y_name;
            const std::string pct = fmt_num(100.0 * conf, 5) + "% ";
            t.headers = {x_name, "Predicted " + y_name};
            for (const char* kind : {"Pred. ", "Conf. "}) {
                if (lower) t.headers.push_back(pct + kind + (two_sided ? "Lower" : "Lower Bound"));
                if (upper) t.headers.push_back(pct + kind + (two_sided ? "Upper" : "Upper Bound"));
            }
            bool open = false;
            for (double at : fx) {
                const auto v = forecast(at);
                t.rows.push_back({at, num_cell(v.y)});
                open = open || std::isnan(v.y);
                const auto add = [&](double lo, double hi) {
                    if (lower) t.rows.back().push_back(num_cell(lo));
                    if (upper) t.rows.back().push_back(num_cell(hi));
                    open = open || (lower && std::isnan(lo)) || (upper && std::isnan(hi));
                };
                add(v.pred_lo, v.pred_hi);
                add(v.conf_lo, v.conf_hi);
            }
            if (open) t.footnotes.push_back("Blank: the value of W lies outside the range of the transformation, so no finite Y corresponds to it.");
            out.tables.push_back(std::move(t));
        }

        // Rows selected by a rule, with their diagnostics.
        const auto diagnostics = [&](const std::string& key, const std::string& title, const std::string& none, auto&& pick) {
            TableOutput t;
            t.key = key;
            t.title = title;
            t.headers = {"Row", x_name, y_name, "Predicted " + y_name, "Residual", "Studentized Residual", "Leverage"};
            for (std::size_t i = 0; i < n; ++i) {
                if (!pick(i)) continue;
                t.rows.push_back({static_cast<std::int64_t>(md.row_indices[i] + 1), x[i], y[i], num_cell(pred_y[i]),
                                  num_cell(y[i] - pred_y[i]), num_cell(stud[i]), lever[i]});
            }
            if (t.rows.empty()) t.summary_text = none;
            out.tables.push_back(std::move(t));
        };
        if (request.output_enabled("unusual")) {
            diagnostics("unusual", "Unusual Residuals", "No studentized residuals of 2 or more in absolute value.",
                        [&](std::size_t i) { return std::abs(stud[i]) >= 2.0; });
        }
        if (request.output_enabled("influential")) {
            diagnostics("influential", "Influential Points", "No points with 3 or more times the average leverage.",
                        [&](std::size_t i) { return lever[i] >= 6.0 / nd; });
        }

        const auto mse_at = [&](double l) { return regress(model.scaled(l)).sse / df; };
        if (request.output_enabled("mse_table")) out.tables.push_back(mse_table(po, mse_at));

        if (request.output_enabled("fitted_plot")) {
            auto p = scatter_plot("fitted_plot", "Plot of Fitted Model", x_name, y_name, x, y);
            const auto [mn, mx] = std::minmax_element(x.begin(), x.end());
            std::vector<double> gx;
            std::array<std::vector<double>, 5> gy;
            const int points = std::clamp(request.option_int("x_resolution", 101), 2, 1001);
            for (int i = 0; i < points; ++i) {
                const double at = *mn + (*mx - *mn) * i / (points - 1.0);
                const auto v = forecast(at);
                gx.push_back(at);
                std::size_t k = 0;
                for (double val : {v.y, v.pred_lo, v.pred_hi, v.conf_lo, v.conf_hi}) gy[k++].push_back(val);
            }
            static constexpr const char* kNames[] = {"Fitted", "Prediction lower", "Prediction upper", "Confidence lower", "Confidence upper"};
            const std::array<bool, 5> show = {true, request.option_bool("prediction_limits", true), request.option_bool("prediction_limits", true),
                                              request.option_bool("confidence_limits", true),
                                              request.option_bool("confidence_limits", true)};
            if (two_sided && request.option_bool("shade_limits", false)) {
                p.kind = PlotKind::Line;  // the kind of plot in which bands are filled
                p.series.front().show_line = false;
                for (std::size_t k : {std::size_t{1}, std::size_t{3}}) {
                    if (!show[k]) continue;
                    PlotSeries s = curve(k == 1 ? "Prediction limits" : "Confidence limits", {}, {}, k == 1 ? "#94A3B8" : "#16A34A");
                    for (std::size_t i = 0; i < gx.size(); ++i) {
                        if (!std::isfinite(gy[0][i] + gy[k][i] + gy[k + 1][i])) continue;
                        s.x.push_back(gx[i]);
                        s.y.push_back(gy[0][i]);
                        s.lower.push_back(gy[k][i]);
                        s.upper.push_back(gy[k + 1][i]);
                    }
                    p.series.push_back(std::move(s));
                }
            }
            for (std::size_t k = 0; k < gy.size(); ++k) {
                if (!show[k] || (k > 0 && !(k % 2 == 1 ? lower : upper))) continue;
                std::vector<double> sx, sy;
                for (std::size_t i = 0; i < gx.size(); ++i) {
                    if (!std::isfinite(gy[k][i])) continue;
                    sx.push_back(gx[i]);
                    sy.push_back(gy[k][i]);
                }
                p.series.push_back(line_series(kNames[k], std::move(sx), std::move(sy), k == 0 ? "#DC2626" : k < 3 ? "#94A3B8" : "#16A34A",
                                               k == 0 ? "solid" : "dash"));
            }
            out.plots.push_back(std::move(p));
        }
        if (request.output_enabled("mse_plot")) out.plots.push_back(mse_plot(fit, po, mse_at));
        if (request.output_enabled("observed_plot")) {
            std::vector<double> px, py;
            for (std::size_t i = 0; i < n; ++i) {
                if (!std::isfinite(pred_y[i])) continue;
                px.push_back(pred_y[i]);
                py.push_back(y[i]);
            }
            const auto [mn, mx] = std::minmax_element(y.begin(), y.end());
            auto p = scatter_plot("observed_plot", "Observed versus Predicted " + y_name, "Predicted", "Observed", std::move(px), std::move(py));
            p.series.push_back(line_series("y = x", {*mn, *mx}, {*mn, *mx}, "#DC2626", "dash"));
            out.plots.push_back(std::move(p));
        }
        if (request.output_enabled("skewness_kurtosis_plot", false)) {
            out.plots.push_back(skewness_kurtosis_plot(fit, po, [&](double l) {
                auto v = model.scaled(l);
                const Line m = regress(v);
                for (std::size_t i = 0; i < n; ++i) v[i] -= m.mean + m.slope * (x[i] - x_mean);
                return v;
            }));
        }
        const std::string residual_type = to_lower_ascii(request.option_str("residual_type", "Ordinary"));
        if (residual_type != "ordinary" && residual_type != "studentized") {
            return make_error(ErrorCode::InvalidArgument, "residual_type must be Ordinary or Studentized");
        }
        const bool studentized = residual_type == "studentized";
        const auto residual_plot = [&](const char* key, const std::string& title, const std::string& label, std::vector<double> px, bool def) {
            if (!request.output_enabled(key, def)) return;
            auto p = scatter_plot(key, title, label, studentized ? "Studentized residual" : "Residual (W)", std::move(px), studentized ? stud : resid);
            p.ref_lines.push_back({true, 0.0, "", "#475569", "dash"});
            out.plots.push_back(std::move(p));
        };
        residual_plot("residual_x_plot", "Residuals versus " + x_name, x_name, x, true);
        std::vector<double> pred_true(n);
        for (std::size_t i = 0; i < n; ++i) pred_true[i] = pred_w[i] + offset;
        residual_plot("residual_pred_plot", "Residuals versus Predicted", "Predicted W", pred_true, false);
        residual_plot("residual_row_plot", "Residuals versus Row", "Row", rows, false);
        if (request.output_enabled("qq_plot", false)) out.plots.push_back([&] {
            std::vector<double> v = studentized ? stud : resid;
            std::erase_if(v, [](double e) { return std::isnan(e); });
            return normal_qq_plot(std::move(v), studentized ? "Studentized residuals" : "residuals");
        }());

        const auto save = [&](const char* key, const std::string& name, const std::vector<double>& v) {
            std::vector<double> full(md.total_rows, kNaN);
            for (std::size_t i = 0; i < n; ++i) full[md.row_indices[i]] = v[i];
            out.saveable_columns.push_back({key, st::model::Column::make_numeric(name + y_name, std::move(full))});
        };
        save("transformed", "BOXCOX_", w_true);
        save("predicted", "PRED_", pred_y);
        save("residuals", "RESID_", resid);
        save("studentized", "SRESID_", stud);
        save("leverage", "LEVER_", lever);
        std::array<std::vector<double>, 4> limits;
        for (std::size_t i = 0; i < n; ++i) {
            const auto v = forecast(x[i]);
            std::size_t k = 0;
            for (double b : {v.pred_lo, v.pred_hi, v.conf_lo, v.conf_hi}) limits[k++].push_back(b);
        }
        if (lower) save("prediction_lower", "LPLIMS_", limits[0]);
        if (upper) save("prediction_upper", "UPLIMS_", limits[1]);
        if (lower) save("mean_lower", "LCLIMS_", limits[2]);
        if (upper) save("mean_upper", "UCLIMS_", limits[3]);

        out.analysis_summary = "Power = " + fmt_num(lam, 4) +
                               (std::isfinite(fit.ci_lower) && std::isfinite(fit.ci_upper)
                                    ? " (approx. 95% CI " + fmt_num(fit.ci_lower, 4) + " to " + fmt_num(fit.ci_upper, 4) + ")" : std::string()) +
                               ", R-squared = " + fmt_num(100.0 * r * r) + "%.";
        return out;
    }
};

// =============================================================================
//  23. POWERTRANS — Power / Yeo-Johnson Transformations Comparison
// =============================================================================
class PowerTransProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "POWERTRANS",
            "Power Transformations",
            "Describe/Numeric Data/Power Transformations",
            "Describe",
            "Finds the Box-Cox power (with confidence interval) that best normalizes a column, and compares it with the identity, square root, log, reciprocal, cube root, square and Yeo-Johnson transformations.",
            "Power Transformations.md",
            {"power", "yeo-johnson", "log", "sqrt", "skewness", "normality"},
            {"POWERTRANSFORM", "YEOJOHNSON"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Data", InputKind::NumericColumn, true, "Numeric column to transform", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        auto o = power_options();
        o.push_back({"normality_chi2", "Include chi-squared test", OptionKind::Bool, false, 0.0, 0.0, false, {}, "Tests for Normality"});
        return o;
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Box-Cox Transformation", OutputKind::Table, true, {}},
            {"comparison", "Transformation Comparison", OutputKind::Table, true, {}},
            {"mse_table", "MSE Comparison Table", OutputKind::Table, true, {}},
            {"normality", "Tests for Normality", OutputKind::Table, true, {}},
            {"skewness_kurtosis_plot", "Skewness and Kurtosis Plot", OutputKind::Plot, false, {}},
            {"skew_plot", "Absolute Skewness Comparison", OutputKind::Plot, true, {}},
            {"mse_plot", "MSE Comparison Plot", OutputKind::Plot, true, {}},
            {"qq_plot", "Normal Q-Q Plot (Box-Cox)", OutputKind::Plot, true, {}}
        };
    }

    std::vector<SaveItemSpec> save_items() const override {
        return {
            {"transformed", "Box-Cox transformed values", "BOXCOX_DATA", "Standardized Box-Cox transformation at the estimated power"},
            {"best_transformed", "Best transformed column", "POWER_BEST", "Transformation with the highest Shapiro-Wilk W"}
        };
    }

    st::core::Result<ProcedureOutput> run(const st::model::DataBook& databook,
                                          const ProcedureRequest& request,
                                          st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const auto data_res = extract_numeric_column(databook, request, request.input_str("Data"));
        if (!data_res) return data_res.error();
        const auto& col = *data_res;
        const std::size_t n = col.values.size();
        if (n < 3) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "At least 3 observations required");
        }
        if (auto err = require_variation(col.values, col.name)) return *err;
        const auto po_res = read_power_options(request);
        if (!po_res) return po_res.error();
        const auto& po = *po_res;

        const double nd = static_cast<double>(n);
        const double min_v = *std::min_element(col.values.begin(), col.values.end());
        const bool all_pos = (min_v > 0.0);
        const bool all_nonneg = (min_v >= 0.0);

        struct TransRow {
            std::string name;
            std::vector<double> vals;
            double skew{0.0};
            double stnd_skew{0.0};
            double kurt{0.0};
            double sw_w{0.0};
            double sw_p{0.0};
            bool sw_valid{false};
        };

        std::vector<TransRow> results;
        std::string skipped;
        auto evaluate = [&](const std::string& label, std::vector<double> tv) {
            // A transformation that overflows, or squashes the data to a single value, is unusable.
            if (!std::all_of(tv.begin(), tv.end(), [](double v) { return std::abs(v) < 1e75; }) || is_constant(tv)) {
                skipped += (skipped.empty() ? "" : ", ") + label;
                return;
            }
            TransRow tr;
            tr.name = label;
            const auto s = describe_stats(tv);
            tr.skew = s.skewness;
            tr.stnd_skew = s.stnd_skewness;
            tr.kurt = s.kurtosis;
            const auto sw = shapiro_wilk_test(tv);
            tr.sw_w = sw.stat;
            tr.sw_p = sw.p_value;
            tr.sw_valid = sw.valid;
            tr.vals = std::move(tv);
            results.push_back(std::move(tr));
        };

        evaluate("Identity (x)", col.values);

        if (all_nonneg) {
            std::vector<double> v(n);
            for (std::size_t i = 0; i < n; ++i) v[i] = std::sqrt(col.values[i]);
            evaluate("Square Root (sqrt(x))", std::move(v));
        }
        if (all_pos) {
            std::vector<double> vl(n), vr(n);
            for (std::size_t i = 0; i < n; ++i) {
                vl[i] = std::log(col.values[i]);
                vr[i] = -1.0 / col.values[i];
            }
            evaluate("Log (ln(x))", std::move(vl));
            evaluate("Reciprocal (-1/x)", std::move(vr));
        }
        {
            std::vector<double> vs(n), vc(n);
            for (std::size_t i = 0; i < n; ++i) {
                vs[i] = col.values[i] * col.values[i];
                vc[i] = std::cbrt(col.values[i]);
            }
            evaluate("Cube Root (x^(1/3))", std::move(vc));
            evaluate("Square (x^2)", std::move(vs));
        }

        // Box-Cox
        ProcedureOutput out;
        std::optional<PowerModel> model;
        std::optional<PowerFit> fit;
        if (min_v + po.shift > 0.0) {
            model.emplace(col.values, po.shift);
            const auto fit_res = estimate_power([&](double lam) { return centered_ss(model->scaled(lam)); }, nd, po);
            if (!fit_res) return fit_res.error();
            fit = *fit_res;
            evaluate("Box-Cox (lam=" + fmt_num(fit->lambda, 3) + ")", model->scaled(fit->lambda));
        } else if (po.shift != 0.0) {
            return nonpositive_error(col.name);
        } else {
            out.warnings.push_back("Box-Cox omitted: it requires positive values. Set shift to a value greater than " +
                                   fmt_num(-min_v) + ".");
        }

        // Optimal Yeo-Johnson
        const auto yj_opt = st::math::minimize_1d([&](double lam) {
            return -yeojohnson_profile_ll(col.values, lam);
        }, -kPowerLimit, kPowerLimit, 1e-8, 150);
        const double yj_lam = yj_opt.x[0];
        if (std::abs(yj_lam) > kPowerLimit - 1e-6) {
            out.warnings.push_back("The best Yeo-Johnson power lies at the edge of the search range (-5 to 5); it is not a true optimum.");
        }
        {
            std::vector<double> vy(n);
            for (std::size_t i = 0; i < n; ++i) vy[i] = yeojohnson_transform(col.values[i], yj_lam);
            evaluate("Yeo-Johnson (lam=" + fmt_num(yj_lam, 3) + ")", std::move(vy));
        }

        if (results.empty()) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "No transformation can be computed for " + col.name);
        }
        // Highest Shapiro-Wilk W (same n, so same order as the P-value, which can underflow to a tie),
        // or lowest |skewness| when the test is not available.
        const bool use_sw = std::all_of(results.begin(), results.end(), [](const TransRow& r) { return r.sw_valid; });
        std::size_t best_idx = 0;
        double best_score = -std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < results.size(); ++i) {
            const double score = use_sw ? results[i].sw_w : -std::abs(results[i].skew);
            if (score > best_score) {
                best_score = score;
                best_idx = i;
            }
        }

        out.procedure_id = "POWERTRANS";
        out.title = "Power Transformations - " + col.name;
        if (fit) {
            report_power(out, *fit, po, model->geometric_mean());
            const auto mse = [&](double lam) { return centered_ss(model->scaled(lam)) / nd; };
            if (request.output_enabled("summary")) {
                TableOutput t;
                t.key = "summary";
                t.title = "Box-Cox Transformation for " + col.name;
                t.headers = {"Item", "Value"};
                t.rows = power_rows(*fit, po, model->geometric_mean());
                t.rows.insert(t.rows.begin(), {"Number of observations", static_cast<std::int64_t>(n)});
                t.footnotes.push_back("Transformed value = 1 + ((x + shift)^power - 1) / (power * g^(power - 1)), or "
                                      "1 + g ln(x + shift) when power = 0; g = geometric mean.");
                out.tables.push_back(std::move(t));
            }
            if (request.output_enabled("mse_table")) out.tables.push_back(mse_table(po, mse));
            if (request.output_enabled("mse_plot")) out.plots.push_back(mse_plot(*fit, po, mse));
            const auto transformed = model->transform(fit->lambda);
            auto normality = normality_table(model->scaled(fit->lambda), "transformed " + col.name,
                                             request.option_bool("normality_chi2", false), &out.scalars);
            if (request.output_enabled("normality")) out.tables.push_back(std::move(normality));
            if (request.output_enabled("skewness_kurtosis_plot", false)) {
                out.plots.push_back(skewness_kurtosis_plot(*fit, po, [&](double lam) { return model->scaled(lam); }));
            }
            if (request.output_enabled("qq_plot")) out.plots.push_back(normal_qq_plot(transformed, "transformed " + col.name));
            if (std::all_of(transformed.begin(), transformed.end(), [](double v) { return std::isfinite(v); })) {
                std::vector<double> full(col.total_rows, std::numeric_limits<double>::quiet_NaN());
                for (std::size_t i = 0; i < n; ++i) full[col.row_indices[i]] = transformed[i];
                out.saveable_columns.push_back({"transformed", st::model::Column::make_numeric("BOXCOX_" + col.name, std::move(full))});
            }
        }
        out.scalars["yeojohnson_lambda"] = yj_lam;
        out.scalars["best_skewness"] = results[best_idx].skew;
        if (results[best_idx].sw_valid) {
            out.scalars["best_shapiro_w"] = results[best_idx].sw_w;
            out.scalars["best_shapiro_pvalue"] = results[best_idx].sw_p;
        }

        if (request.output_enabled("comparison")) {
            TableOutput t;
            t.key = "comparison";
            t.title = "Comparison of Power Transformations";
            t.headers = {"Transformation", "Skewness", "Stnd. Skewness", "Excess Kurtosis", "Shapiro-Wilk W", "Shapiro-Wilk p"};
            for (const auto& tr : results) {
                t.rows.push_back({
                    tr.name, num_cell(tr.skew), num_cell(tr.stnd_skew), num_cell(tr.kurt),
                    tr.sw_valid ? CellValue{tr.sw_w} : CellValue{std::monostate{}},
                    tr.sw_valid ? CellValue{tr.sw_p} : CellValue{std::monostate{}}
                });
            }
            if (!skipped.empty()) t.footnotes.push_back("Not computable for these data: " + skipped + ".");
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("skew_plot")) {
            PlotSpec p;
            p.key = "skew_plot";
            p.title = "Absolute Skewness by Transformation";
            p.kind = PlotKind::Bar;
            p.x_label = "Transformation";
            p.y_label = "|Skewness|";
            PlotSeries s;
            s.name = "|Skewness|";
            s.kind = PlotKind::Bar;
            for (std::size_t i = 0; i < results.size(); ++i) {
                s.x.push_back(static_cast<double>(i));
                s.y.push_back(std::abs(results[i].skew));
                s.labels.push_back(results[i].name);
            }
            s.color = palette_color(0);
            p.series.push_back(std::move(s));
            out.plots.push_back(std::move(p));
        }

        const auto* orig_col = databook.resolve_column(col.name);
        const std::size_t total = orig_col ? orig_col->size() : n;
        std::vector<double> best_col(total, std::numeric_limits<double>::quiet_NaN());
        for (std::size_t i = 0; i < n; ++i) {
            if (col.row_indices[i] < total) best_col[col.row_indices[i]] = results[best_idx].vals[i];
        }
        out.saveable_columns.push_back({"best_transformed", st::model::Column::make_numeric("TRANS_" + col.name, std::move(best_col))});

        out.analysis_summary = "Recommended transformation: " + results[best_idx].name +
                               " (skew = " + fmt_num(results[best_idx].skew, 3) + ").";
        return out;
    }
};

}  // namespace

void register_boxcox_describe_procedures(ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<BoxCoxProcedure>());
    registry.register_procedure(std::make_shared<PowerTransProcedure>());
}

}  // namespace st::proc
