// =============================================================================
//  forecast_life_ts.cpp — TSDESCRIBE, TSSMOOTH, TSDECOMP, TSFORECAST,
//                         X13ARIMASEATS
// =============================================================================

#include "forecast_life_arima.hpp"
#include "forecast_life_common.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <numbers>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace st::proc::fl_detail {
namespace {

using namespace st::engine;

// Linear OLS trend fit y_t = a + b * t (t = 1..n)
struct LinearTrend {
    double intercept{0.0};
    double slope{0.0};
};

LinearTrend fit_linear_trend(const std::vector<double>& y) {
    const size_t n = y.size();
    if (n < 2) {
        return {n == 1 ? y[0] : 0.0, 0.0};
    }
    const double dn = static_cast<double>(n);
    const double t_mean = 0.5 * (dn + 1.0);
    double y_mean = 0.0;
    for (double v : y) y_mean += v;
    y_mean /= dn;

    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double dt = static_cast<double>(i + 1) - t_mean;
        num += dt * (y[i] - y_mean);
        den += dt * dt;
    }
    const double b = (den > 0.0) ? (num / den) : 0.0;
    const double a = y_mean - b * t_mean;
    return {a, b};
}

constexpr const char* kNeedsPositive =
    "A multiplicative model needs positive data; the series contains zero or negative values. Use the additive model.";

bool all_positive(const std::vector<double>& y) {
    return std::all_of(y.begin(), y.end(), [](double v) { return v > 0.0; });
}

struct HwWeights {
    double alpha{0.2}, beta{0.1}, gamma{0.1};
};

// Holt-Winters weights that minimize the mean squared one-step-ahead error.
HwWeights optimize_holt_winters(const std::vector<double>& y, int season, bool mult, const st::core::JobContext& job) {
    const auto weight = [](double v) { return 1e-4 + (1.0 - 2e-4) / (1.0 + std::exp(-v)); };
    const auto mse = [&](const std::vector<double>& v) {
        const double m = st::math::holt_winters(y, season, weight(v[0]), weight(v[1]), weight(v[2]), mult, 0).mse;
        return std::isfinite(m) ? m : 1e300;
    };
    const auto logit = [](double p) { return std::log(p / (1.0 - p)); };
    HwWeights best;
    double best_mse = std::numeric_limits<double>::infinity();
    for (const HwWeights& w : {HwWeights{0.2, 0.1, 0.1}, HwWeights{0.6, 0.05, 0.3}, HwWeights{0.1, 0.02, 0.6}, HwWeights{0.9, 0.3, 0.1}}) {
        job.throw_if_cancelled();
        auto opt = st::math::nelder_mead(mse, {logit(w.alpha), logit(w.beta), logit(w.gamma)}, 0.8, 1e-10, 600);
        if (opt.fval < best_mse) {
            best_mse = opt.fval;
            best = {weight(opt.x[0]), weight(opt.x[1]), weight(opt.x[2])};
        }
    }
    return best;
}

// Centered moving average of period m (handles even & odd m properly).
std::vector<double> centered_moving_average(const std::vector<double>& y, int m) {
    const size_t n = y.size();
    std::vector<double> trend(n, kNaN);
    if (m < 2 || static_cast<size_t>(m) > n) return trend;

    if (m % 2 == 1) {
        const int half = m / 2;
        for (size_t i = static_cast<size_t>(half); i + static_cast<size_t>(half) < n; ++i) {
            double s = 0.0;
            for (int k = -half; k <= half; ++k) {
                s += y[static_cast<size_t>(static_cast<int>(i) + k)];
            }
            trend[i] = s / static_cast<double>(m);
        }
    } else {
        const int half = m / 2;
        for (size_t i = static_cast<size_t>(half); i + static_cast<size_t>(half) < n; ++i) {
            double s = 0.5 * y[i - static_cast<size_t>(half)] +
                       0.5 * y[i + static_cast<size_t>(half)];
            for (int k = -half + 1; k <= half - 1; ++k) {
                s += y[static_cast<size_t>(static_cast<int>(i) + k)];
            }
            trend[i] = s / static_cast<double>(m);
        }
    }
    return trend;
}

// Fill leading/trailing NaNs in trend by local linear extrapolation.
std::vector<double> extrapolate_trend_ends(const std::vector<double>& trend) {
    const size_t n = trend.size();
    std::vector<double> out = trend;
    size_t first = n;
    size_t last = 0;
    for (size_t i = 0; i < n; ++i) {
        if (std::isfinite(out[i])) {
            if (first == n) first = i;
            last = i;
        }
    }
    if (first == n) return out;

    // Estimate slope near start and end using up to 5 finite points.
    if (first > 0) {
        const size_t k_end = std::min(last + 1, first + 5);
        double slope = 0.0;
        if (k_end > first + 1) {
            slope = (out[k_end - 1] - out[first]) / static_cast<double>(k_end - 1 - first);
        }
        for (size_t i = 0; i < first; ++i) {
            out[i] = out[first] - slope * static_cast<double>(first - i);
        }
    }
    if (last + 1 < n) {
        const size_t k_start = (last >= 4 + first) ? (last - 4) : first;
        double slope = 0.0;
        if (last > k_start) {
            slope = (out[last] - out[k_start]) / static_cast<double>(last - k_start);
        }
        for (size_t i = last + 1; i < n; ++i) {
            out[i] = out[last] + slope * static_cast<double>(i - last);
        }
    }
    return out;
}

// Apply symmetric Henderson moving average (9-term or 13-term) with edge renormalization.
std::vector<double> henderson_filter(const std::vector<double>& y, int length = 13) {
    static const std::vector<double> w13 = {
        -0.019, -0.028, 0.0, 0.066, 0.147, 0.214, 0.240,
        0.214, 0.147, 0.066, 0.0, -0.028, -0.019
    };
    static const std::vector<double> w9 = {
        -0.041, -0.010, 0.119, 0.267, 0.330,
        0.267, 0.119, -0.010, -0.041
    };
    const std::vector<double>& w = (length >= 13 && y.size() >= 13) ? w13 : w9;
    const int half = static_cast<int>(w.size()) / 2;
    const size_t n = y.size();
    if (n < w.size()) return y;

    std::vector<double> out(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        double num = 0.0;
        double den = 0.0;
        for (int k = -half; k <= half; ++k) {
            const int idx = static_cast<int>(i) + k;
            if (idx >= 0 && idx < static_cast<int>(n)) {
                const double wk = w[static_cast<size_t>(k + half)];
                num += wk * y[static_cast<size_t>(idx)];
                den += wk;
            }
        }
        out[i] = (std::abs(den) > 1e-12) ? (num / den) : y[i];
    }
    return out;
}

// 3x3 seasonal moving average along the sequence of values for one seasonal position.
std::vector<double> seasonal_3x3_filter(const std::vector<double>& vals) {
    const size_t m = vals.size();
    if (m < 3) {
        const double mean = m > 0
            ? std::accumulate(vals.begin(), vals.end(), 0.0) / static_cast<double>(m)
            : 0.0;
        return std::vector<double>(m, mean);
    }
    std::vector<double> pass1(m, 0.0);
    for (size_t i = 0; i < m; ++i) {
        if (i == 0) {
            pass1[i] = (vals[0] + vals[1]) * 0.5;
        } else if (i + 1 == m) {
            pass1[i] = (vals[m - 2] + vals[m - 1]) * 0.5;
        } else {
            pass1[i] = (vals[i - 1] + vals[i] + vals[i + 1]) / 3.0;
        }
    }
    std::vector<double> pass2(m, 0.0);
    for (size_t i = 0; i < m; ++i) {
        if (i == 0) {
            pass2[i] = (pass1[0] + pass1[1]) * 0.5;
        } else if (i + 1 == m) {
            pass2[i] = (pass1[m - 2] + pass1[m - 1]) * 0.5;
        } else {
            pass2[i] = (pass1[i - 1] + pass1[i] + pass1[i + 1]) / 3.0;
        }
    }
    return pass2;
}

// -----------------------------------------------------------------------------
// 1. TSDESCRIBE — Time Series - Descriptive Methods
// -----------------------------------------------------------------------------
class TsDescribeProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "TSDESCRIBE",
            "Time Series - Descriptive Methods",
            "Forecast/Descriptive Methods/Time Series - Descriptive Methods",
            "Forecast",
            "Computes ACF, PACF (Durbin-Levinson), Ljung-Box Q portmanteau tests, "
            "and FFT periodogram / power spectrum for a time series.",
            "Time Series - Descriptive Methods.md",
            {"time-series", "acf", "pacf", "periodogram", "fft", "ljung-box"},
            {"ACF", "CORRELOGRAM"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Time Series Data", InputKind::NumericColumn, true, "Ordered numeric time series"},
            {"Time", "Time Index (optional)", InputKind::NumericColumn, false, "Horizontal axis of the time sequence plot"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"MaxLag", "Maximum Lag", OptionKind::Int, 20, 1.0, 200.0, true, {},
             "Maximum lag for ACF and PACF"},
            {"DiffOrder", "Differencing Order", OptionKind::Int, 0, 0.0, 3.0, true, {},
             "Regular differencing order before ACF/PACF/spectrum"},
            {"SeasonalPeriod", "Seasonal Period", OptionKind::Int, 0, 0.0, 365.0, true, {},
             "Period of one seasonal difference, applied after regular differencing (0 = none)"},
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.9, true, {},
             "Confidence level for ACF/PACF bounds"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Series Summary", OutputKind::Table, true, {}},
            {"acf_pacf", "ACF / PACF / Ljung-Box", OutputKind::Table, true, {}},
            {"periodogram", "Periodogram / Power Spectrum", OutputKind::Table, true, {}},
            {"series_plot", "Time Series Plot", OutputKind::Plot, true, {}},
            {"acf_plot", "Autocorrelation Function (ACF)", OutputKind::Plot, true, {}},
            {"pacf_plot", "Partial Autocorrelation Function (PACF)", OutputKind::Plot, true, {}},
            {"spectrum_plot", "Periodogram Plot", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        const auto sd_res = extract_series(databook, req, "Data");
        if (!sd_res) return sd_res.error();
        const SeriesData& sd = *sd_res;
        const std::string& col_name = sd.name;
        const std::vector<double>& raw = sd.values;
        if (raw.size() < 4) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "TSDESCRIBE requires at least 4 finite observations");
        }

        const auto time_res = optional_column(databook, req, "Time");
        if (!time_res) return time_res.error();
        std::vector<std::string> warnings = sd.warnings;

        // Regular differences first, then one seasonal difference
        const int diff_order = std::clamp(req.option_int("DiffOrder", 0), 0, 3);
        const int seas_period = std::max(0, req.option_int("SeasonalPeriod", 0));
        std::vector<double> series = st::math::difference(raw, diff_order, 0);
        if (seas_period > 0) series = st::math::difference(series, 1, seas_period);

        // Horizontal axis: the Time column when it is usable, else the period number
        std::vector<double> axis = index_seq(raw.size());
        if (const auto* t_col = *time_res) {
            std::vector<double> t;
            for (size_t r : sd.rows) t.push_back(r < t_col->size() ? t_col->as_double(r) : kNaN);
            const bool ok = std::all_of(t.begin(), t.end(), [](double v) { return st::core::is_finite_data(v); }) &&
                            std::adjacent_find(t.begin(), t.end(), std::greater_equal<>()) == t.end();
            if (ok) axis = std::move(t);
            else warnings.push_back("The Time column has missing values or does not increase, so periods are numbered 1, 2, ... in row order.");
        }
        axis.erase(axis.begin(), axis.begin() + static_cast<std::ptrdiff_t>(raw.size() - series.size()));

        if (series.size() < 4) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "Series too short after differencing");
        }

        const size_t n = series.size();
        const int default_max_lag = std::min(20, static_cast<int>(n) - 1);
        int max_lag = req.option_int("MaxLag", default_max_lag);
        max_lag = std::clamp(max_lag, 1, static_cast<int>(n) - 1);
        const double conf = get_confidence_pct(req);
        const double z = st::math::normal_quantile(0.5 + 0.5 * conf / 100.0);

        const auto stats = st::math::compute_summary_stats(series);
        const auto acf = st::math::autocorrelation(series, max_lag);
        const auto pacf = st::math::partial_autocorrelation(acf);
        const auto spec = st::math::fft_power_spectrum(series);
        const auto lb_final = st::math::ljung_box_q(acf, n, max_lag, 0);

        ProcedureOutput out;
        out.warnings = warnings;
        out.procedure_id = "TSDESCRIBE";
        out.title = "Time Series - Descriptive Methods: " + col_name;
        out.scalars["n"] = static_cast<double>(n);
        out.scalars["mean"] = stats.mean;
        out.scalars["stddev"] = stats.stddev;
        out.scalars["acf_lag1"] = (acf.size() > 1) ? acf[1] : 0.0;
        out.scalars["pacf_lag1"] = (pacf.size() > 1) ? pacf[1] : 0.0;
        out.scalars["ljung_box_q"] = lb_final.statistic;
        out.scalars["ljung_box_p"] = lb_final.p_value;

        // Dominant frequency
        size_t peak_idx = 0;
        double peak_power = -1.0;
        for (size_t i = 1; i < spec.power.size(); ++i) {
            if (spec.power[i] > peak_power) {
                peak_power = spec.power[i];
                peak_idx = i;
            }
        }
        const double dom_freq = (peak_idx > 0 && peak_idx < spec.frequencies.size())
            ? spec.frequencies[peak_idx]
            : 0.0;
        out.scalars["dominant_frequency"] = dom_freq;
        out.scalars["dominant_power"] = (peak_idx > 0) ? peak_power : 0.0;

        out.analysis_summary = "Series '" + col_name + "' (n = " + std::to_string(n) +
            "): mean = " + fmt_num(stats.mean) + ", SD = " + fmt_num(stats.stddev) +
            ", ACF(1) = " + fmt_num(out.scalars["acf_lag1"]) +
            ", Ljung-Box Q(" + std::to_string(max_lag) + ") = " +
            fmt_num(lb_final.statistic) + " (p = " + fmt_num(lb_final.p_value) + ").";

        if (req.output_enabled("summary")) {
            TableOutput t;
            t.key = "summary";
            t.title = "Series Summary Statistics";
            t.headers = {"Statistic", "Value"};
            t.rows = {
                {cell_str("Observations"), cell_int(static_cast<int64_t>(n))},
                {cell_str("Differencing Order"), cell_int(diff_order)},
                {cell_str("Seasonal Difference (period, 0 = none)"), cell_int(seas_period)},
                {cell_str("Mean"), cell_num(stats.mean)},
                {cell_str("Std. Deviation"), cell_num(stats.stddev)},
                {cell_str("Minimum"), cell_num(stats.minimum)},
                {cell_str("Maximum"), cell_num(stats.maximum)},
                {cell_str("ACF(1)"), cell_num(out.scalars["acf_lag1"])},
                {cell_str("PACF(1)"), cell_num(out.scalars["pacf_lag1"])},
                {cell_str("Ljung-Box Q(" + std::to_string(max_lag) + ")"), cell_num(lb_final.statistic)},
                {cell_str("Ljung-Box p-value"), cell_num(lb_final.p_value)},
                {cell_str("Dominant Frequency"), cell_num(dom_freq)},
                {cell_str("Dominant Period"), cell_num(dom_freq > 1e-12 ? 1.0 / dom_freq : kNaN)}
            };
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("acf_pacf")) {
            TableOutput t;
            t.key = "acf_pacf";
            t.title = "Autocorrelation & Partial Autocorrelation";
            t.headers = {"Lag", "ACF", "ACF Bound", "PACF", "PACF Bound", "Ljung-Box Q", "p-value"};
            const double pacf_bound = z / std::sqrt(static_cast<double>(n));
            double sum_acf2 = 0.0;
            const size_t n_lags = std::min({acf.size(), pacf.size(), static_cast<size_t>(max_lag) + 1});
            for (size_t k = 1; k < n_lags; ++k) {
                const double acf_bound = z * std::sqrt((1.0 + 2.0 * sum_acf2) / static_cast<double>(n));
                sum_acf2 += acf[k] * acf[k];
                const auto lb = st::math::ljung_box_q(acf, n, static_cast<int>(k), 0);
                t.rows.push_back({
                    cell_int(static_cast<int64_t>(k)),
                    cell_num(acf[k]),
                    cell_num(acf_bound),
                    cell_num(pacf[k]),
                    cell_num(pacf_bound),
                    cell_num(lb.statistic),
                    cell_num(lb.p_value)
                });
            }
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("periodogram")) {
            TableOutput t;
            t.key = "periodogram";
            t.title = "FFT Periodogram / Power Spectrum";
            t.headers = {"Frequency (cycles/obs)", "Period", "Amplitude", "Power"};
            for (size_t i = 1; i < spec.frequencies.size(); ++i) {
                const double f = spec.frequencies[i];
                const double per = (f > 1e-12) ? (1.0 / f) : kNaN;
                const double amp = (i < spec.amplitude.size()) ? spec.amplitude[i] : kNaN;
                t.rows.push_back({cell_num(f), cell_num(per), cell_num(amp), cell_num(spec.power[i])});
            }
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("series_plot")) {
            PlotSpec p;
            p.key = "series_plot";
            p.title = "Time Sequence Plot: " + col_name;
            p.kind = PlotKind::Line;
            p.x_label = "Time";
            p.y_label = col_name;
            PlotSeries s;
            s.name = col_name;
            s.kind = PlotKind::Line;
            s.x = axis;
            s.y = series;
            s.show_line = true;
            s.show_markers = (n <= 100);
            p.series.push_back(std::move(s));
            out.plots.push_back(std::move(p));
        }

        const double white_band = z / std::sqrt(static_cast<double>(n));
        if (req.output_enabled("acf_plot")) {
            PlotSpec p;
            p.key = "acf_plot";
            p.title = "Sample Autocorrelation Function (ACF)";
            p.kind = PlotKind::Bar;
            p.x_label = "Lag";
            p.y_label = "ACF";
            p.has_y_bounds = true;
            p.y_min = -1.0;
            p.y_max = 1.0;
            PlotSeries s;
            s.name = "ACF";
            s.kind = PlotKind::Bar;
            const size_t n_lags = std::min(acf.size(), static_cast<size_t>(max_lag) + 1);
            for (size_t k = 1; k < n_lags; ++k) {
                s.x.push_back(static_cast<double>(k));
                s.y.push_back(acf[k]);
            }
            p.series.push_back(std::move(s));
            p.ref_lines.push_back({true, 0.0, "", "#334155", "solid"});
            p.ref_lines.push_back({true, white_band, "Upper CI", "#DC2626", "dash"});
            p.ref_lines.push_back({true, -white_band, "Lower CI", "#DC2626", "dash"});
            out.plots.push_back(std::move(p));
        }

        if (req.output_enabled("pacf_plot")) {
            PlotSpec p;
            p.key = "pacf_plot";
            p.title = "Sample Partial Autocorrelation Function (PACF)";
            p.kind = PlotKind::Bar;
            p.x_label = "Lag";
            p.y_label = "PACF";
            p.has_y_bounds = true;
            p.y_min = -1.0;
            p.y_max = 1.0;
            PlotSeries s;
            s.name = "PACF";
            s.kind = PlotKind::Bar;
            const size_t n_lags = std::min(pacf.size(), static_cast<size_t>(max_lag) + 1);
            for (size_t k = 1; k < n_lags; ++k) {
                s.x.push_back(static_cast<double>(k));
                s.y.push_back(pacf[k]);
            }
            p.series.push_back(std::move(s));
            p.ref_lines.push_back({true, 0.0, "", "#334155", "solid"});
            p.ref_lines.push_back({true, white_band, "Upper CI", "#DC2626", "dash"});
            p.ref_lines.push_back({true, -white_band, "Lower CI", "#DC2626", "dash"});
            out.plots.push_back(std::move(p));
        }

        if (req.output_enabled("spectrum_plot") && spec.frequencies.size() > 1) {
            PlotSpec p;
            p.key = "spectrum_plot";
            p.title = "Periodogram (Power Spectrum)";
            p.kind = PlotKind::Line;
            p.x_label = "Frequency (cycles/obs)";
            p.y_label = "Power";
            PlotSeries s;
            s.name = "Periodogram";
            s.kind = PlotKind::Line;
            s.x.assign(spec.frequencies.begin() + 1, spec.frequencies.end());
            s.y.assign(spec.power.begin() + 1, spec.power.end());
            s.show_line = true;
            s.show_markers = false;
            p.series.push_back(std::move(s));
            out.plots.push_back(std::move(p));
        }

        return out;
    }
};

// -----------------------------------------------------------------------------
// 2. TSSMOOTH — Time Series - Smoothing
// -----------------------------------------------------------------------------
class TsSmoothProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "TSSMOOTH",
            "Time Series - Smoothing",
            "Forecast/Smoothing/Time Series - Smoothing",
            "Forecast",
            "Smooths time series using Simple Moving Average (SMA), Simple Exponential "
            "Smoothing (SES), or Holt-Winters triple exponential smoothing.",
            "Time Series - Smoothing.md",
            {"smoothing", "sma", "exponential-smoothing", "holt-winters", "mse", "mape"},
            {"SMOOTH", "HOLTWINTERS"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Time Series Data", InputKind::NumericColumn, true, "Ordered numeric time series"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"Method", "Smoothing Method", OptionKind::Enum, "SES", 0.0, 0.0, false,
             {"SMA", "SES", "HoltWinters"}, "Smoothing algorithm"},
            {"Span", "Moving Average Span", OptionKind::Int, 3, 2.0, 100.0, true, {},
             "Window size for SMA"},
            {"Alpha", "Alpha (Level)", OptionKind::Double, 0.0, 0.0, 1.0, true, {},
             "Level smoothing weight (0 = optimize; for Holt-Winters all three weights are then optimized)"},
            {"Beta", "Beta (Trend)", OptionKind::Double, 0.1, 0.0, 1.0, true, {},
             "Trend smoothing weight for Holt-Winters"},
            {"Gamma", "Gamma (Seasonal)", OptionKind::Double, 0.1, 0.0, 1.0, true, {},
             "Seasonal smoothing weight for Holt-Winters"},
            {"SeasonLength", "Season Length", OptionKind::Int, 4, 2.0, 365.0, true, {},
             "Seasonal period for Holt-Winters"},
            {"Multiplicative", "Multiplicative Seasonality", OptionKind::Bool, false, 0.0, 0.0, false, {},
             "Use multiplicative Holt-Winters instead of additive"},
            {"Horizon", "Forecast Horizon", OptionKind::Int, 0, 0.0, 200.0, true, {},
             "Optional forecast steps ahead for Holt-Winters / SES"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Smoothing Summary & Accuracy", OutputKind::Table, true, {}},
            {"smoothed", "Smoothed Values & Residuals", OutputKind::Table, true, {}},
            {"overlay_plot", "Observed vs. Smoothed", OutputKind::Plot, true, {}}
        };
    }

    std::vector<SaveItemSpec> save_items() const override {
        return {
            {"smoothed", "Smoothed Series", "SMOOTHED", "One-step-ahead smoothed values"},
            {"residuals", "Residuals", "SMOOTH_RESID", "Observed minus smoothed values"}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        const auto sd_res = extract_series(databook, req, "Data");
        if (!sd_res) return sd_res.error();
        const SeriesData& sd = *sd_res;
        const std::string& col_name = sd.name;
        const std::vector<double>& y = sd.values;
        if (y.size() < 4) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "TSSMOOTH requires at least 4 finite observations");
        }

        const std::string method_raw = to_lower_copy(req.option_str("Method", "SES"));
        const int span = std::clamp(req.option_int("Span", 3), 2, static_cast<int>(y.size()));
        const double alpha = req.option_double("Alpha", 0.0);
        const double beta = std::clamp(req.option_double("Beta", 0.1), 0.0, 1.0);
        const double gamma = std::clamp(req.option_double("Gamma", 0.1), 0.0, 1.0);
        const int season_len = std::max(2, req.option_int("SeasonLength", 4));
        const bool mult = req.option_bool("Multiplicative", false);
        const int horizon = std::max(0, req.option_int("Horizon", 0));

        const size_t n = y.size();
        std::vector<double> fitted(n, kNaN);
        std::vector<double> resid(n, kNaN);
        std::vector<double> forecasts;
        std::string method_label;
        double used_alpha = alpha, used_beta = kNaN, used_gamma = kNaN;

        if (method_raw == "sma" || method_raw == "movingaverage") {
            method_label = "Simple Moving Average (span=" + std::to_string(span) + ")";
            fitted = st::math::simple_moving_average(y, span);
            for (size_t i = 0; i < n; ++i) {
                if (std::isfinite(fitted[i])) resid[i] = y[i] - fitted[i];
            }
            if (horizon > 0 && std::isfinite(fitted.back())) {
                forecasts.assign(static_cast<size_t>(horizon), fitted.back());
            }
        } else if (method_raw == "holtwinters" || method_raw == "hw") {
            if (n < static_cast<size_t>(2 * season_len)) {
                return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                            "Holt-Winters requires at least 2 * SeasonLength observations");
            }
            if (mult && !all_positive(y)) return invalid_arg(kNeedsPositive);
            const HwWeights w = (alpha > 0.0) ? HwWeights{alpha, beta, gamma} : optimize_holt_winters(y, season_len, mult, job);
            const auto hw = st::math::holt_winters(y, season_len, w.alpha, w.beta, w.gamma, mult, horizon);
            used_beta = w.beta;
            used_gamma = w.gamma;
            method_label = std::string("Holt-Winters (") + (mult ? "Multiplicative" : "Additive") +
                           ", s=" + std::to_string(season_len) + ")";
            fitted = hw.fitted;
            resid = hw.residuals;
            forecasts = hw.forecasts;
            used_alpha = hw.alpha;
        } else {
            const auto ses = st::math::simple_exp_smoothing(y, alpha);
            method_label = "Simple Exponential Smoothing";
            fitted = ses.fitted;
            resid = ses.residuals;
            used_alpha = ses.alpha;
            if (horizon > 0) {
                forecasts.assign(static_cast<size_t>(horizon), ses.level);
            }
        }

        if (method_raw == "sma") used_alpha = kNaN;
        for (size_t i = 0; i < n; ++i) resid[i] = sd.observed[i] - fitted[i];
        const auto metrics = compute_forecast_metrics(sd.observed, fitted);  // filled-in gaps do not count

        ProcedureOutput out;
        out.warnings = sd.warnings;
        out.procedure_id = "TSSMOOTH";
        out.title = "Time Series Smoothing (" + method_label + "): " + col_name;
        out.scalars["mse"] = metrics.mse;
        out.scalars["rmse"] = metrics.rmse;
        out.scalars["mae"] = metrics.mae;
        out.scalars["mape"] = metrics.mape;
        out.scalars["alpha"] = used_alpha;
        out.scalars["beta"] = used_beta;
        out.scalars["gamma"] = used_gamma;

        out.analysis_summary = method_label + " on '" + col_name + "': RMSE = " +
            fmt_num(metrics.rmse) + ", MAE = " + fmt_num(metrics.mae) +
            ", MAPE = " + fmt_num(metrics.mape) + "%.";

        if (req.output_enabled("summary")) {
            TableOutput t;
            t.key = "summary";
            t.title = "Smoothing Parameters & Accuracy";
            t.headers = {"Metric", "Value"};
            t.rows = {
                {cell_str("Method"), cell_str(method_label)},
                {cell_str("Observations"), cell_int(static_cast<int64_t>(n))},
                {cell_str("Evaluated Points"), cell_int(static_cast<int64_t>(metrics.count))},
                {cell_str("Alpha"), cell_num(used_alpha)},
                {cell_str("Beta"), cell_num(used_beta)},
                {cell_str("Gamma"), cell_num(used_gamma)},
                {cell_str("MSE"), cell_num(metrics.mse)},
                {cell_str("RMSE"), cell_num(metrics.rmse)},
                {cell_str("MAE"), cell_num(metrics.mae)},
                {cell_str("MAPE (%)"), cell_num(metrics.mape)},
                {cell_str("ME"), cell_num(metrics.me)},
                {cell_str("MPE (%)"), cell_num(metrics.mpe)}
            };
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("smoothed")) {
            TableOutput t;
            t.key = "smoothed";
            t.title = "Observed, Smoothed, and Residuals";
            t.headers = {"Period", "Observed", "Smoothed", "Residual"};
            for (size_t i = 0; i < n; ++i) {
                t.rows.push_back({
                    cell_int(static_cast<int64_t>(i + 1)),
                    cell_num(sd.observed[i]),
                    cell_num(fitted[i]),
                    cell_num(resid[i])
                });
            }
            for (size_t h = 0; h < forecasts.size(); ++h) {
                t.rows.push_back({
                    cell_int(static_cast<int64_t>(n + h + 1)),
                    std::monostate{},
                    cell_num(forecasts[h]),
                    std::monostate{}
                });
            }
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("overlay_plot")) {
            PlotSpec p;
            p.key = "overlay_plot";
            p.title = "Observed vs. Smoothed: " + col_name;
            p.kind = PlotKind::Line;
            p.x_label = "Time";
            p.y_label = col_name;
            PlotSeries s_obs;
            s_obs.name = "Observed";
            s_obs.kind = PlotKind::Line;
            s_obs.x = index_seq(n);
            s_obs.y = y;
            s_obs.show_line = true;
            s_obs.show_markers = (n <= 80);
            s_obs.color = "#2563EB";
            p.series.push_back(std::move(s_obs));

            PlotSeries s_fit;
            s_fit.name = "Smoothed";
            s_fit.kind = PlotKind::Line;
            for (size_t i = 0; i < n; ++i) {
                if (std::isfinite(fitted[i])) {
                    s_fit.x.push_back(static_cast<double>(i + 1));
                    s_fit.y.push_back(fitted[i]);
                }
            }
            s_fit.show_line = true;
            s_fit.show_markers = false;
            s_fit.color = "#DC2626";
            p.series.push_back(std::move(s_fit));

            if (!forecasts.empty()) {
                PlotSeries s_fc;
                s_fc.name = "Forecast";
                s_fc.kind = PlotKind::Line;
                s_fc.x = index_seq(forecasts.size(), static_cast<double>(n + 1));
                s_fc.y = forecasts;
                s_fc.show_line = true;
                s_fc.line_style = "dash";
                s_fc.color = "#16A34A";
                p.series.push_back(std::move(s_fc));
            }
            out.plots.push_back(std::move(p));
        }

        out.saveable_columns.push_back({"smoothed", sd.to_column("SMOOTHED", fitted, method_label)});
        out.saveable_columns.push_back({"residuals", sd.to_column("SMOOTH_RESID", resid, "Residuals")});
        return out;
    }
};

// -----------------------------------------------------------------------------
// 3. TSDECOMP — Classical Seasonal Decomposition
// -----------------------------------------------------------------------------
class TsDecompProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "TSDECOMP",
            "Seasonal Decomposition",
            "Forecast/Decomposition/Seasonal Decomposition",
            "Forecast",
            "Performs classical additive or multiplicative seasonal decomposition "
            "into trend-cycle, seasonal indices, seasonally adjusted, and residual components.",
            "Seasonal Decomposition.md",
            {"seasonal", "decomposition", "trend", "seasonally-adjusted"},
            {"DECOMPOSE"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Time Series Data", InputKind::NumericColumn, true, "Ordered numeric time series"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"SeasonLength", "Season Length", OptionKind::Int, 4, 2.0, 365.0, true, {},
             "Number of observations per seasonal cycle"},
            {"Multiplicative", "Multiplicative Model", OptionKind::Bool, false, 0.0, 0.0, false, {},
             "Use multiplicative decomposition (Y = T * S * I) instead of additive (Y = T + S + I)"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"seasonal_indices", "Seasonal Indices", OutputKind::Table, true, {}},
            {"components", "Decomposition Table", OutputKind::Table, true, {}},
            {"decomp_plot", "Observed, Trend & Seasonally Adjusted", OutputKind::Plot, true, {}},
            {"seasonal_plot", "Seasonal Indices", OutputKind::Plot, true, {}},
            {"residual_plot", "Irregular / Residual Component", OutputKind::Plot, true, {}}
        };
    }

    std::vector<SaveItemSpec> save_items() const override {
        return {
            {"trend", "Trend-Cycle", "TREND", "Centered moving average trend"},
            {"seasonal", "Seasonal Component", "SEASONAL", "Seasonal factor/offset"},
            {"adjusted", "Seasonally Adjusted", "SEAS_ADJ", "Seasonally adjusted series"},
            {"residual", "Residual / Irregular", "IRREGULAR", "Irregular component"}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        const auto sd_res = extract_series(databook, req, "Data");
        if (!sd_res) return sd_res.error();
        const SeriesData& sd = *sd_res;
        const std::string& col_name = sd.name;
        const std::vector<double>& y = sd.values;
        const int season_len = std::max(2, req.option_int("SeasonLength", 4));
        const bool mult = req.option_bool("Multiplicative", false);
        if (mult && !all_positive(y)) return invalid_arg(kNeedsPositive);
        if (y.size() < static_cast<size_t>(2 * season_len)) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "TSDECOMP requires at least 2 * SeasonLength observations");
        }

        const auto dec = st::math::seasonal_decompose(y, season_len, mult);
        const size_t n = y.size();
        std::vector<double> sa(n, kNaN);
        for (size_t i = 0; i < n; ++i) {
            if (mult) {
                sa[i] = (std::abs(dec.seasonal[i]) > 1e-12) ? (y[i] / dec.seasonal[i]) : kNaN;
            } else {
                sa[i] = y[i] - dec.seasonal[i];
            }
        }

        double max_idx = -1e300;
        double min_idx = 1e300;
        for (double s : dec.seasonal_indices) {
            max_idx = std::max(max_idx, s);
            min_idx = std::min(min_idx, s);
        }

        ProcedureOutput out;
        out.warnings = sd.warnings;
        out.procedure_id = "TSDECOMP";
        out.title = std::string("Seasonal Decomposition (") + (mult ? "Multiplicative" : "Additive") +
                    "): " + col_name;
        out.scalars["season_length"] = static_cast<double>(season_len);
        out.scalars["seasonal_range"] = max_idx - min_idx;
        out.scalars["max_seasonal_index"] = max_idx;
        out.scalars["min_seasonal_index"] = min_idx;

        const auto r_stats = st::math::compute_summary_stats(dec.residual);
        out.scalars["residual_std"] = r_stats.stddev;
        out.analysis_summary = std::string(mult ? "Multiplicative" : "Additive") +
            " seasonal decomposition (period=" + std::to_string(season_len) +
            ") on '" + col_name + "': seasonal span = " + fmt_num(max_idx - min_idx) +
            ", irregular SD = " + fmt_num(r_stats.stddev) + ".";

        if (req.output_enabled("seasonal_indices")) {
            TableOutput t;
            t.key = "seasonal_indices";
            t.title = "Seasonal Indices";
            t.headers = {"Season", "Index"};
            for (size_t s = 0; s < dec.seasonal_indices.size(); ++s) {
                t.rows.push_back({cell_int(static_cast<int64_t>(s + 1)), cell_num(dec.seasonal_indices[s])});
            }
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("components")) {
            TableOutput t;
            t.key = "components";
            t.title = "Seasonal Decomposition Components";
            t.headers = {"Period", "Observed", "Trend", "Seasonal", "Seasonally Adjusted", "Residual"};
            for (size_t i = 0; i < n; ++i) {
                t.rows.push_back({
                    cell_int(static_cast<int64_t>(i + 1)),
                    cell_num(y[i]),
                    cell_num(dec.trend[i]),
                    cell_num(dec.seasonal[i]),
                    cell_num(sa[i]),
                    cell_num(dec.residual[i])
                });
            }
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("decomp_plot")) {
            PlotSpec p;
            p.key = "decomp_plot";
            p.title = "Observed, Trend & Seasonally Adjusted";
            p.kind = PlotKind::Line;
            p.x_label = "Time";
            p.y_label = col_name;
            PlotSeries s1{"Observed", PlotKind::Line, index_seq(n), y};
            s1.show_line = true; s1.show_markers = false; s1.color = "#2563EB";
            PlotSeries s2;
            s2.name = "Trend";
            s2.kind = PlotKind::Line;
            for (size_t i = 0; i < n; ++i) {
                if (std::isfinite(dec.trend[i])) {
                    s2.x.push_back(static_cast<double>(i + 1));
                    s2.y.push_back(dec.trend[i]);
                }
            }
            s2.show_line = true; s2.show_markers = false; s2.color = "#DC2626";
            PlotSeries s3{"Seasonally Adjusted", PlotKind::Line, index_seq(n), sa};
            s3.show_line = true; s3.show_markers = false; s3.color = "#16A34A";
            p.series.push_back(std::move(s1));
            p.series.push_back(std::move(s2));
            p.series.push_back(std::move(s3));
            out.plots.push_back(std::move(p));
        }

        if (req.output_enabled("seasonal_plot")) {
            PlotSpec p;
            p.key = "seasonal_plot";
            p.title = "Seasonal Indices";
            p.kind = PlotKind::Bar;
            p.x_label = "Season";
            p.y_label = "Index";
            PlotSeries s;
            s.name = "Seasonal Index";
            s.kind = PlotKind::Bar;
            s.x = index_seq(dec.seasonal_indices.size());
            s.y = dec.seasonal_indices;
            p.series.push_back(std::move(s));
            p.ref_lines.push_back({true, mult ? 1.0 : 0.0, "Baseline", "#64748B", "dash"});
            out.plots.push_back(std::move(p));
        }

        if (req.output_enabled("residual_plot")) {
            PlotSpec p;
            p.key = "residual_plot";
            p.title = "Irregular / Residual Component";
            p.kind = PlotKind::Line;
            p.x_label = "Time";
            p.y_label = "Residual";
            PlotSeries s;
            s.name = "Residual";
            s.kind = PlotKind::Line;
            for (size_t i = 0; i < n; ++i) {
                if (std::isfinite(dec.residual[i])) {
                    s.x.push_back(static_cast<double>(i + 1));
                    s.y.push_back(dec.residual[i]);
                }
            }
            s.show_line = true; s.show_markers = true;
            p.series.push_back(std::move(s));
            p.ref_lines.push_back({true, mult ? 1.0 : 0.0, "", "#DC2626", "dash"});
            out.plots.push_back(std::move(p));
        }

        out.saveable_columns.push_back({"trend", sd.to_column("TREND", dec.trend)});
        out.saveable_columns.push_back({"seasonal", sd.to_column("SEASONAL", dec.seasonal)});
        out.saveable_columns.push_back({"adjusted", sd.to_column("SEAS_ADJ", sa)});
        out.saveable_columns.push_back({"residual", sd.to_column("IRREGULAR", dec.residual)});
        return out;
    }
};

// -----------------------------------------------------------------------------
// 4. TSFORECAST — Forecasting
// -----------------------------------------------------------------------------

struct ForecastSettings {
    int ar_order{2};
    bool yule_walker{true};
    int season{4};
    HwWeights hw;
    bool hw_optimize{false};
    bool mult{false};
    int horizon{10};
    double conf{0.95};
    ArimaOrder arima;
};

// A model whose coefficients come from the first n_est values and that is then run over the whole
// series: one-step-ahead predictions for every period, forecasts from the end of the series.
struct ForecastFit {
    std::string label;
    std::vector<double> fitted;
    std::vector<double> forecast, lower, upper;
    int n_coef{0};    // estimated coefficients, for AIC / BIC
    int fit_df{0};    // degrees of freedom taken from the Ljung-Box test
    double log_lik{kNaN}, aic{kNaN}, bic{kNaN};  // exact values where the model has a likelihood
    double sigma2{kNaN};
    TableOutput parameters;
    std::string note;
    std::vector<std::string> warnings;
};

st::core::Result<ForecastFit> fit_forecast_model(const std::string& model, const std::vector<double>& y, size_t n_est,
                                                 const ForecastSettings& set, const st::core::JobContext& job) {
    const size_t n = y.size();
    const std::vector<double> est(y.begin(), y.begin() + static_cast<std::ptrdiff_t>(n_est));
    const double ne = static_cast<double>(n_est);
    const auto hz = static_cast<size_t>(set.horizon);
    const double z = st::math::normal_quantile(0.5 + 0.5 * set.conf);
    ForecastFit f;
    f.fitted.assign(n, kNaN);
    f.parameters.headers = {"Parameter", "Estimate"};
    const auto add_param = [&f](const std::string& name, double v) {
        std::vector<CellValue> row = {cell_str(name), cell_num(v)};
        row.resize(f.parameters.headers.size(), std::monostate{});
        f.parameters.rows.push_back(std::move(row));
    };
    const auto add_forecast = [&f](double value, double half_width) {
        f.forecast.push_back(value);
        f.lower.push_back(value - half_width);
        f.upper.push_back(value + half_width);
    };
    // Sum of squared one-step errors over the estimation period
    const auto sse_est = [&] {
        double s = 0.0;
        for (size_t t = 0; t < n_est; ++t) {
            if (std::isfinite(f.fitted[t])) s += (y[t] - f.fitted[t]) * (y[t] - f.fitted[t]);
        }
        return s;
    };

    if (model == "mean") {
        const double mean = std::accumulate(est.begin(), est.end(), 0.0) / ne;
        std::fill(f.fitted.begin(), f.fitted.end(), mean);
        const double s = std::sqrt(sse_est() / (ne - 1.0));
        const double half = st::math::t_quantile(0.5 + 0.5 * set.conf, ne - 1.0) * s * std::sqrt(1.0 + 1.0 / ne);
        for (size_t h = 0; h < hz; ++h) add_forecast(mean, half);
        f.label = "Mean";
        f.n_coef = 1;
        add_param("Mean", mean);
    } else if (model == "randomwalk" || model == "randomwalkdrift") {
        const bool with_drift = (model == "randomwalkdrift");
        const double drift = with_drift ? (est.back() - est.front()) / (ne - 1.0) : 0.0;
        for (size_t t = 1; t < n; ++t) f.fitted[t] = y[t - 1] + drift;
        const double s = std::sqrt(sse_est() / (ne - (with_drift ? 2.0 : 1.0)));
        for (size_t h = 1; h <= hz; ++h) {
            const double hd = static_cast<double>(h);
            add_forecast(y.back() + hd * drift, z * s * std::sqrt(hd + (with_drift ? hd * hd / (ne - 1.0) : 0.0)));
        }
        f.label = with_drift ? "Random Walk with Drift" : "Random Walk";
        f.n_coef = with_drift ? 1 : 0;
        if (with_drift) add_param("Drift", drift);
    } else if (model == "lineartrend") {
        const LinearTrend tr = fit_linear_trend(est);
        for (size_t t = 0; t < n; ++t) f.fitted[t] = tr.intercept + tr.slope * static_cast<double>(t + 1);
        const double s = std::sqrt(sse_est() / (ne - 2.0));
        const double crit = st::math::t_quantile(0.5 + 0.5 * set.conf, ne - 2.0);
        const double t_bar = 0.5 * (ne + 1.0), stt = ne * (ne * ne - 1.0) / 12.0;
        for (size_t h = 1; h <= hz; ++h) {
            const double t = static_cast<double>(n + h);
            add_forecast(tr.intercept + tr.slope * t, crit * s * std::sqrt(1.0 + 1.0 / ne + (t - t_bar) * (t - t_bar) / stt));
        }
        f.label = "Linear Trend";
        f.n_coef = 2;
        add_param("Intercept", tr.intercept);
        add_param("Slope", tr.slope);
    } else if (model == "ses") {
        const double alpha = st::math::simple_exp_smoothing(est, 0.0).alpha;
        const auto run = st::math::simple_exp_smoothing(y, alpha);
        f.fitted = run.fitted;
        f.fitted[0] = kNaN;  // the first value only starts the recursion
        const double s = std::sqrt(sse_est() / (ne - 1.0));
        for (size_t h = 0; h < hz; ++h) add_forecast(run.level, z * s * std::sqrt(1.0 + static_cast<double>(h) * alpha * alpha));
        f.label = "Simple Exponential Smoothing";
        f.n_coef = 2;
        f.fit_df = 1;
        add_param("Alpha (optimized)", alpha);
    } else if (model == "holtwinters") {
        if (n_est < static_cast<size_t>(2 * set.season)) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "Holt-Winters requires at least 2 * SeasonLength observations");
        }
        if (set.mult && !all_positive(y)) return invalid_arg(kNeedsPositive);
        const HwWeights w = set.hw_optimize ? optimize_holt_winters(est, set.season, set.mult, job) : set.hw;
        const auto hw = st::math::holt_winters(y, set.season, w.alpha, w.beta, w.gamma, set.mult, set.horizon);
        f.fitted = hw.fitted;
        const double s = std::sqrt(sse_est() / ne);
        if (!set.mult) {
            // A shock e moves the j-step-ahead value by c_j e, c_j = alpha (1 + j beta) + gamma (1 - alpha) [j = season, 2 season, ...]
            double sum_c2 = 0.0;
            for (size_t h = 0; h < hz; ++h) {
                if (h > 0) {
                    const double c = w.alpha * (1.0 + static_cast<double>(h) * w.beta) +
                                     (h % static_cast<size_t>(set.season) == 0 ? w.gamma * (1.0 - w.alpha) : 0.0);
                    sum_c2 += c * c;
                }
                add_forecast(hw.forecasts[h], z * s * std::sqrt(1.0 + sum_c2));
            }
        } else {
            // No closed form: limits are quantiles of simulated futures of the same recursion
            constexpr size_t kPaths = 5000;
            st::math::StatRng rng(20240229ULL);
            std::vector<std::vector<double>> future(hz, std::vector<double>(kPaths));
            for (size_t path = 0; path < kPaths; ++path) {
                if (path % 256 == 0) job.throw_if_cancelled();
                double level = hw.level.back(), trend = hw.trend.back();
                std::vector<double> seasonal = hw.final_seasonal;
                for (size_t h = 0; h < hz; ++h) {
                    double& sf = seasonal[(n + h) % static_cast<size_t>(set.season)];
                    const double v = (level + trend) * sf + rng.normal(0.0, s);
                    const double next = w.alpha * v / sf + (1.0 - w.alpha) * (level + trend);
                    trend = w.beta * (next - level) + (1.0 - w.beta) * trend;
                    level = next;
                    sf = w.gamma * v / level + (1.0 - w.gamma) * sf;
                    future[h][path] = v;
                }
            }
            for (size_t h = 0; h < hz; ++h) {
                std::sort(future[h].begin(), future[h].end());
                f.forecast.push_back(hw.forecasts[h]);
                f.lower.push_back(st::math::percentile_sorted(future[h], 50.0 * (1.0 - set.conf)));
                f.upper.push_back(st::math::percentile_sorted(future[h], 50.0 * (1.0 + set.conf)));
            }
            f.note = "Prediction limits are quantiles of 5000 simulated futures (fixed seed).";
        }
        f.label = std::string("Holt-Winters (") + (set.mult ? "Mult" : "Add") + ", s=" + std::to_string(set.season) + ")";
        f.n_coef = 3 + set.season;
        f.fit_df = 3;
        const std::string how = set.hw_optimize ? " (optimized)" : "";
        add_param("Alpha" + how, w.alpha);
        add_param("Beta" + how, w.beta);
        add_param("Gamma" + how, w.gamma);
    } else if (model == "arima") {
        const auto res = fit_arima(est, set.arima, job);
        if (!res) return res.error();
        const ArimaFit& a = *res;
        const ArimaOrder& o = a.order;
        const auto run = forecast_arima(a, y, set.horizon);
        f.fitted = run.fitted;
        const double df = static_cast<double>(a.n_used - o.n_coef());
        const double crit = st::math::t_quantile(0.5 + 0.5 * set.conf, df);
        for (size_t h = 0; h < hz; ++h) add_forecast(run.forecast[h], crit * run.std_error[h]);
        f.label = o.label();
        f.n_coef = o.n_coef();
        f.fit_df = o.n_arma();
        f.log_lik = a.log_lik;
        f.aic = a.aic;
        f.bic = a.bic;
        f.sigma2 = a.sigma2;
        f.parameters.headers = {"Parameter", "Estimate", "Std. Error", "t-Statistic", "p-value"};
        const auto add_test = [&](const std::string& name, double v, double se) {
            const double tstat = se > 0.0 ? v / se : kNaN;
            f.parameters.rows.push_back({cell_str(name), cell_num(v), cell_num(se), cell_num(tstat),
                                         cell_num(st::math::t_two_sided_p(tstat, df))});
        };
        size_t i = 0;
        const std::pair<const char*, int> groups[] = {{"AR", o.p}, {"SAR", o.sp}, {"MA", o.q}, {"SMA", o.sq}};
        for (const auto& [name, count] : groups) {
            for (int j = 1; j <= count; ++j, ++i) add_test(std::string(name) + "(" + std::to_string(j) + ")", a.coef[i], a.std_error[i]);
        }
        if (o.constant) {
            add_test("Mean", a.mean, a.mean_se);
            add_param("Constant", a.constant);
        }
        f.note = "Exact maximum likelihood. Log-likelihood = " + fmt_num(a.log_lik, 8) + ", white noise variance = " + fmt_num(a.sigma2, 6) +
                 " with " + fmt_num(df, 8) + " degrees of freedom. Moving average terms are subtracted (Box-Jenkins form); "
                 "programs that add them show the opposite sign.";
        if (a.at_boundary) {
            f.warnings.push_back("A root of " + f.label + " lies on the unit circle, so standard errors are not available. "
                                 "The model probably has too many terms or too many differences.");
        } else if (!a.converged) {
            f.warnings.push_back("The estimation of " + f.label + " did not converge; the estimates are approximate.");
        }
    } else {
        const bool with_trend = (model == "artrend");
        const int p = set.ar_order;
        const auto ps = static_cast<size_t>(p);
        if (n_est < ps + 3) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "AR(" + std::to_string(p) + ") needs at least " + std::to_string(p + 3) + " observations");
        }
        const LinearTrend tr = with_trend ? fit_linear_trend(est) : LinearTrend{};
        const auto trend_at = [&](size_t t) { return with_trend ? tr.intercept + tr.slope * static_cast<double>(t + 1) : 0.0; };
        std::vector<double> work(n);
        for (size_t t = 0; t < n; ++t) work[t] = y[t] - trend_at(t);
        const auto ar_res = st::math::fit_ar({work.begin(), work.begin() + static_cast<std::ptrdiff_t>(n_est)}, p, 1,
                                             set.conf, set.yule_walker);
        if (!ar_res) return ar_res.error();
        const auto& ar = *ar_res;
        work.reserve(n + hz);
        std::vector<double> psi = {1.0};
        double sum_psi2 = 0.0;
        for (size_t t = ps; t < n + hz; ++t) {
            double v = ar.intercept;
            for (size_t j = 0; j < ps; ++j) v += ar.phi[j] * work[t - 1 - j];
            if (t < n) {
                f.fitted[t] = v + trend_at(t);
                continue;
            }
            work.push_back(v);
            sum_psi2 += psi.back() * psi.back();
            add_forecast(v + trend_at(t), z * std::sqrt(ar.sigma2 * sum_psi2));
            double next = 0.0;
            for (size_t j = 0; j < std::min(ps, psi.size()); ++j) next += ar.phi[j] * psi[psi.size() - 1 - j];
            psi.push_back(next);
        }
        f.label = (with_trend ? "Linear Trend + AR(" : "AR(") + std::to_string(p) + ")";
        f.n_coef = p + 1 + (with_trend ? 2 : 0);
        f.fit_df = p;
        f.parameters.headers = {"Parameter", "Estimate", "Std. Error", "t-Statistic", "p-value"};
        if (with_trend) {
            add_param("Trend Intercept", tr.intercept);
            add_param("Trend Slope", tr.slope);
        }
        add_param("AR Intercept", ar.intercept);
        const double df_ar = ne - static_cast<double>(p) - 1.0;
        for (size_t j = 0; j < ps; ++j) {
            const double se = ar.std_error[j] > 0.0 ? ar.std_error[j] : kNaN;
            const double tstat = ar.phi[j] / se;
            f.parameters.rows.push_back({cell_str("phi(" + std::to_string(j + 1) + ")"), cell_num(ar.phi[j]), cell_num(se),
                                         cell_num(tstat), cell_num(st::math::t_two_sided_p(tstat, df_ar))});
        }
        f.note = "Innovation Variance = " + fmt_num(ar.sigma2);
    }
    f.parameters.key = "parameters";
    f.parameters.title = "Model Parameters & Fit Summary";
    return f;
}

// Gaussian information criteria from m one-step errors; the error variance counts as a parameter.
std::pair<double, double> information_criteria(double mse, double m, int n_coef) {
    if (!(mse > 0.0)) return {kNaN, kNaN};
    const double minus_2ll = m * (std::log(2.0 * std::numbers::pi * mse) + 1.0);
    const double k = static_cast<double>(n_coef) + 1.0;
    return {minus_2ll + 2.0 * k, minus_2ll + k * std::log(m)};
}

ForecastMetrics metrics_between(const std::vector<double>& actual, const std::vector<double>& fitted, size_t from, size_t to) {
    const auto part = [&](const std::vector<double>& v) {
        return std::vector<double>(v.begin() + static_cast<std::ptrdiff_t>(from), v.begin() + static_cast<std::ptrdiff_t>(to));
    };
    return compute_forecast_metrics(part(actual), part(fitted));
}

// Tests of the one-step errors of the estimation period for randomness
struct ResidualTests {
    struct Item {
        std::string name;
        double statistic{kNaN}, p{kNaN};
        double count{kNaN}, expected{kNaN};  // runs tests only
    };
    Item median, updown, autocorrelation, mean, variance;
};

ResidualTests test_residuals(const std::vector<double>& e, int fit_df) {
    ResidualTests out;
    out.median.name = "Runs above and below median";
    out.updown.name = "Runs up and down";
    out.autocorrelation.name = "Ljung-Box";
    out.mean.name = "Difference in mean, 1st half to 2nd half (t)";
    out.variance.name = "Ratio of variances, 1st half to 2nd half (F)";
    const size_t n = e.size();
    if (n < 4) return out;
    // Residuals that are only rounding error carry no information
    const auto stats = st::math::compute_summary_stats(e);
    if (!(stats.variance > 0.0)) return out;

    // Number of sign changes + 1, large sample z with continuity correction (as in the documentation)
    const auto finish = [](ResidualTests::Item& item, double runs, double expected, double variance) {
        item.count = runs;
        item.expected = expected;
        if (!(variance > 0.0)) return;
        item.statistic = std::max(0.0, std::abs(runs - expected) - 0.5) / std::sqrt(variance);
        item.p = std::min(2.0 * st::math::normal_sf(item.statistic), 1.0);
    };
    const auto count_runs = [](const std::vector<double>& v, double& n_pos, double& n_neg) {
        double runs = 0.0, last = 0.0;
        for (double x : v) {
            if (x == 0.0) continue;
            (x > 0.0 ? n_pos : n_neg) += 1.0;
            if (last == 0.0 || (x > 0.0) != (last > 0.0)) runs += 1.0;
            last = x;
        }
        return runs;
    };
    {
        auto sorted = e;
        std::sort(sorted.begin(), sorted.end());
        const double med = 0.5 * (sorted[(n - 1) / 2] + sorted[n / 2]);
        std::vector<double> v;
        for (double x : e) v.push_back(x - med);
        double a = 0.0, b = 0.0;
        const double runs = count_runs(v, a, b);
        const double m = a + b, ab = 2.0 * a * b;
        if (a > 0.0 && b > 0.0) finish(out.median, runs, 1.0 + ab / m, ab * (ab - m) / (m * m * (m - 1.0)));
    }
    {
        std::vector<double> v;
        for (size_t i = 1; i < n; ++i) v.push_back(e[i] - e[i - 1]);
        double a = 0.0, b = 0.0;
        const double runs = count_runs(v, a, b);
        const double m = a + b + 1.0;  // equal neighbours count once
        if (m >= 4.0) finish(out.updown, runs, (2.0 * m - 1.0) / 3.0, (16.0 * m - 29.0) / 90.0);
    }
    const int lag = std::clamp(std::min(12, static_cast<int>(n) / 3), fit_df + 1, std::max(fit_df + 1, static_cast<int>(n) - 1));
    if (n > static_cast<size_t>(fit_df + 2) && lag < static_cast<int>(n)) {
        const auto lb = st::math::ljung_box_q(st::math::autocorrelation(e, lag), n, lag, fit_df);
        out.autocorrelation.name = "Ljung-Box, " + std::to_string(lag) + " lags";
        out.autocorrelation.statistic = lb.statistic;
        out.autocorrelation.p = lb.p_value;
    }
    const auto half = static_cast<std::ptrdiff_t>(n / 2);
    const auto s1 = st::math::compute_summary_stats({e.begin(), e.begin() + half});
    const auto s2 = st::math::compute_summary_stats({e.begin() + half, e.end()});
    const double n1 = static_cast<double>(half), n2 = static_cast<double>(n) - n1;
    const double pooled = ((n1 - 1.0) * s1.variance + (n2 - 1.0) * s2.variance) / (n1 + n2 - 2.0);
    if (n1 >= 2.0 && pooled > 0.0) {
        out.mean.statistic = (s1.mean - s2.mean) / std::sqrt(pooled * (1.0 / n1 + 1.0 / n2));
        out.mean.p = st::math::t_two_sided_p(out.mean.statistic, n1 + n2 - 2.0);
        if (s1.variance > 0.0 && s2.variance > 0.0) {
            const double f = s1.variance / s2.variance;
            out.variance.statistic = f;
            out.variance.p = 2.0 * std::min(st::math::f_sf(f, n1 - 1.0, n2 - 1.0), st::math::f_sf(1.0 / f, n2 - 1.0, n1 - 1.0));
        }
    }
    return out;
}

std::string significance_mark(double p) {
    if (std::isnan(p)) return "n/a";
    return p <= 0.001 ? "***" : (p <= 0.01 ? "**" : (p <= 0.05 ? "*" : "OK"));
}

std::vector<double> estimation_errors(const std::vector<double>& observed, const std::vector<double>& fitted, size_t n_est) {
    std::vector<double> e;
    for (size_t i = 0; i < n_est; ++i) {
        if (std::isfinite(observed[i]) && std::isfinite(fitted[i])) e.push_back(observed[i] - fitted[i]);
    }
    return e;
}

class TsForecastProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "TSFORECAST",
            "Forecasting",
            "Forecast/Forecasting/Forecasting",
            "Forecast",
            "Fits mean, random walk, trend, exponential smoothing, Holt-Winters, AR or seasonal ARIMA models (with automatic choice of the orders) and produces "
            "multi-step forecasts with prediction intervals, validation statistics, a model comparison and Ljung-Box diagnostics.",
            "Forecasting.md",
            {"forecast", "ar", "arima", "holt-winters", "prediction-interval", "aic", "bic"},
            {"TSAUTOCAST", "FORECAST"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Time Series Data", InputKind::NumericColumn, true, "Ordered numeric time series"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"Model", "Forecast Model", OptionKind::Enum, "AR", 0.0, 0.0, false,
             {"AR", "ARTrend", "HoltWinters", "SES", "Mean", "RandomWalk", "RandomWalkDrift", "LinearTrend", "ARIMA", "ARIMAAuto"},
             "Forecasting model family; ARIMAAuto compares all orders up to the limits below"},
            {"AROrder", "AR Order (p)", OptionKind::Int, 2, 1.0, 12.0, true, {},
             "Autoregressive lag order p"},
            {"Horizon", "Forecast Horizon", OptionKind::Int, 10, 1.0, 200.0, true, {},
             "Number of future periods to forecast"},
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.9, true, {},
             "Prediction interval confidence level"},
            {"UseYuleWalker", "Use Yule-Walker Estimation", OptionKind::Bool, true, 0.0, 0.0, false, {},
             "Use Yule-Walker (true) or OLS (false) for AR(p)"},
            {"SeasonLength", "Season Length (HW, ARIMA)", OptionKind::Int, 4, 2.0, 365.0, true, {},
             "Seasonal period for Holt-Winters and the seasonal ARIMA terms"},
            {"HoldOut", "Withhold for Validation", OptionKind::Int, 0, 0.0, 10000.0, true, {},
             "Periods at the end that are not used to fit the model but to check its one-step-ahead forecasts"},
            {"Alpha", "Alpha (HW)", OptionKind::Double, 0.2, 0.0, 0.99, true, {},
             "Level smoothing weight for Holt-Winters (0 = optimize all three weights)"},
            {"Beta", "Beta (HW)", OptionKind::Double, 0.1, 0.0, 0.99, true, {},
             "Trend smoothing weight for Holt-Winters"},
            {"Gamma", "Gamma (HW)", OptionKind::Double, 0.1, 0.0, 0.99, true, {},
             "Seasonal smoothing weight for Holt-Winters"},
            {"Multiplicative", "Multiplicative Seasonality (HW)", OptionKind::Bool, false, 0.0, 0.0, false, {},
             "Multiplicative Holt-Winters model"},
            {"ArimaP", "ARIMA: AR Order (p)", OptionKind::Int, 0, 0.0, 12.0, true, {}, "Nonseasonal autoregressive terms"},
            {"ArimaD", "ARIMA: Differencing (d)", OptionKind::Int, 1, 0.0, 3.0, true, {}, "Nonseasonal differences"},
            {"ArimaQ", "ARIMA: MA Order (q)", OptionKind::Int, 1, 0.0, 12.0, true, {}, "Nonseasonal moving average terms"},
            {"SeasonalP", "ARIMA: Seasonal AR Order (P)", OptionKind::Int, 0, 0.0, 3.0, true, {}, ""},
            {"SeasonalD", "ARIMA: Seasonal Differencing (D)", OptionKind::Int, 0, 0.0, 2.0, true, {}, ""},
            {"SeasonalQ", "ARIMA: Seasonal MA Order (Q)", OptionKind::Int, 0, 0.0, 3.0, true, {}, ""},
            {"ArimaConstant", "ARIMA: Constant", OptionKind::Enum, "Auto", 0.0, 0.0, false, {"Auto", "Yes", "No"},
             "Auto: a constant only when there is no differencing; ARIMAAuto decides by the criterion"},
            {"AutoSeasonal", "ARIMAAuto: Seasonal Terms", OptionKind::Bool, true, 0.0, 0.0, false, {},
             "Consider seasonal terms with the season length above"},
            {"MaxAR", "ARIMAAuto: Largest p", OptionKind::Int, 2, 0.0, 5.0, true, {}, ""},
            {"MaxMA", "ARIMAAuto: Largest q", OptionKind::Int, 2, 0.0, 5.0, true, {}, ""},
            {"MaxSeasonalAR", "ARIMAAuto: Largest P", OptionKind::Int, 1, 0.0, 2.0, true, {}, ""},
            {"MaxSeasonalMA", "ARIMAAuto: Largest Q", OptionKind::Int, 1, 0.0, 2.0, true, {}, ""},
            {"Criterion", "ARIMAAuto: Criterion", OptionKind::Enum, "AIC", 0.0, 0.0, false, {"AIC", "AICc", "BIC"},
             "The model with the smallest value is used"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"parameters", "Model Parameters & Diagnostics", OutputKind::Table, true, {}},
            {"forecasts", "Forecasts & Prediction Intervals", OutputKind::Table, true, {}},
            {"comparison", "Model Comparison", OutputKind::Table, true, {}},
            {"selection", "Automatic ARIMA Selection", OutputKind::Table, true, {}},
            {"residual_tests", "Tests for Randomness of Residuals", OutputKind::Table, true, {}},
            {"forecast_plot", "Time Series & Forecast Plot", OutputKind::Plot, true, {}}
        };
    }

    std::vector<SaveItemSpec> save_items() const override {
        return {
            {"forecasts", "Forecasts", "FORECAST", "Multi-step point forecasts"},
            {"residuals", "Residuals", "FC_RESID", "One-step-ahead model residuals"}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        const auto sd_res = extract_series(databook, req, "Data");
        if (!sd_res) return sd_res.error();
        const SeriesData& sd = *sd_res;
        const std::string& col_name = sd.name;
        const std::vector<double>& y = sd.values;
        const size_t n = y.size();
        const int hold_out = req.option_int("HoldOut", 0);
        if (hold_out < 0 || n < static_cast<size_t>(hold_out) + 6) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "TSFORECAST requires at least 6 observations besides those withheld for validation");
        }
        const size_t n_est = n - static_cast<size_t>(hold_out);

        std::string model = to_lower_copy(req.option_str("Model", "AR"));
        ForecastSettings set;
        set.ar_order = req.option_int("AROrder", 2);
        set.yule_walker = req.option_bool("UseYuleWalker", true);
        set.season = req.option_int("SeasonLength", 4);
        set.hw = {req.option_double("Alpha", 0.2), req.option_double("Beta", 0.1), req.option_double("Gamma", 0.1)};
        set.hw_optimize = !(set.hw.alpha > 0.0);
        set.mult = req.option_bool("Multiplicative", false);
        set.horizon = req.option_int("Horizon", 10);
        const double conf_pct = get_confidence_pct(req);
        set.conf = conf_pct / 100.0;
        if (set.ar_order < 1 || set.season < 2 || set.horizon < 1) {
            return invalid_arg("AR order and horizon must be at least 1 and the season length at least 2");
        }
        const int horizon = set.horizon;

        std::vector<TableOutput> selection;
        if (model == "arima") {
            set.arima = {req.option_int("ArimaP", 0), req.option_int("ArimaD", 1), req.option_int("ArimaQ", 1),
                         req.option_int("SeasonalP", 0), req.option_int("SeasonalD", 0), req.option_int("SeasonalQ", 0), set.season};
            const ArimaOrder& o = set.arima;
            if (std::min({o.p, o.d, o.q, o.sp, o.sd, o.sq}) < 0) return invalid_arg("ARIMA orders cannot be negative");
            const std::string c = to_lower_copy(req.option_str("ArimaConstant", "Auto"));
            set.arima.constant = c == "yes" || (c == "auto" && o.d + o.sd == 0);
        } else if (model == "arimaauto") {
            ArimaLimits lim{req.option_int("MaxAR", 2), req.option_int("MaxMA", 2), req.option_int("MaxSeasonalAR", 1),
                            req.option_int("MaxSeasonalMA", 1), req.option_bool("AutoSeasonal", true) ? set.season : 1,
                            to_lower_copy(req.option_str("Criterion", "AIC"))};
            const auto sel = select_arima({y.begin(), y.begin() + static_cast<std::ptrdiff_t>(n_est)}, lim, job);
            if (!sel) return sel.error();
            set.arima = sel->best;
            model = "arima";
            TableOutput t;
            t.key = "selection";
            t.title = "Automatic ARIMA Selection (best models)";
            t.headers = {"Rank", "Model", "Log-Likelihood", "AIC", "AICc", "BIC"};
            for (size_t i = 0; i < std::min<size_t>(10, sel->candidates.size()); ++i) {
                const auto& c = sel->candidates[i];
                t.rows.push_back({cell_int(static_cast<int64_t>(i + 1)), cell_str(c.order.label()), cell_num(c.log_lik),
                                  cell_num(c.aic), cell_num(c.aicc), cell_num(c.bic)});
            }
            t.footnotes.push_back(sel->differencing_note);
            t.footnotes.push_back(std::to_string(sel->candidates.size()) + " models were compared by " + req.option_str("Criterion", "AIC") + "." +
                                  (sel->n_failed > 0 ? " " + std::to_string(sel->n_failed) +
                                                           " other(s) were rejected: not estimable or with a root on the unit circle." : ""));
            t.footnotes.push_back("The limits and p-values of the chosen model do not include the uncertainty of choosing it.");
            selection.push_back(std::move(t));
        }

        auto fit_res = fit_forecast_model(model, y, n_est, set, job);
        if (!fit_res) return fit_res.error();
        ForecastFit& fit = *fit_res;
        const ForecastFit chosen_fit = fit;
        const std::string& model_label = fit.label;
        const std::vector<double>&fitted = fit.fitted, &fc = fit.forecast, &fc_lo = fit.lower, &fc_hi = fit.upper;
        TableOutput param_tbl = std::move(fit.parameters);
        std::vector<double> resid(n, kNaN);
        for (size_t i = 0; i < n; ++i) resid[i] = sd.observed[i] - fitted[i];

        // Accuracy uses observed values only, not the ones filled in for gaps.
        const auto metrics = metrics_between(sd.observed, fitted, 0, n_est);
        const auto valid = metrics_between(sd.observed, fitted, n_est, n);
        const auto approx = information_criteria(metrics.mse, static_cast<double>(metrics.count), fit.n_coef);
        const double aic = std::isnan(fit.aic) ? approx.first : fit.aic;
        const double bic = std::isnan(fit.bic) ? approx.second : fit.bic;
        const auto tests = test_residuals(estimation_errors(sd.observed, fitted, n_est), fit.fit_df);
        const double lb_q = tests.autocorrelation.statistic, lb_p = tests.autocorrelation.p;
        param_tbl.footnotes.push_back((fit.note.empty() ? "" : fit.note + " ") + "AIC = " + fmt_num(aic, 6) + ", BIC = " + fmt_num(bic, 6));
        param_tbl.footnotes.push_back("RMSE = " + fmt_num(metrics.rmse) +
            ", MAE = " + fmt_num(metrics.mae) +
            ", MAPE = " + fmt_num(metrics.mape) + "%" +
            (std::isfinite(lb_q) ? (", " + tests.autocorrelation.name + ": Q = " +
                fmt_num(lb_q) + " (p = " + fmt_num(lb_p) + ")") : ""));

        ProcedureOutput out;
        out.warnings = sd.warnings;
        out.warnings.insert(out.warnings.end(), fit.warnings.begin(), fit.warnings.end());
        out.procedure_id = "TSFORECAST";
        out.title = "Forecasting (" + model_label + "): " + col_name;
        out.scalars["rmse"] = metrics.rmse;
        out.scalars["mae"] = metrics.mae;
        out.scalars["mape"] = metrics.mape;
        out.scalars["validation_rmse"] = valid.rmse;
        out.scalars["validation_mae"] = valid.mae;
        out.scalars["validation_mape"] = valid.mape;
        out.scalars["aic"] = aic;
        out.scalars["bic"] = bic;
        out.scalars["ljung_box_q"] = lb_q;
        out.scalars["ljung_box_p"] = lb_p;
        out.scalars["runs_median_z"] = tests.median.statistic;
        out.scalars["runs_median_p"] = tests.median.p;
        out.scalars["runs_updown_z"] = tests.updown.statistic;
        out.scalars["runs_updown_p"] = tests.updown.p;
        if (model == "arima") {
            out.scalars["log_likelihood"] = fit.log_lik;
            out.scalars["sigma2"] = fit.sigma2;
            for (const auto& row : param_tbl.rows) {
                if (const auto* v = std::get_if<double>(&row[1])) out.scalars["coef_" + std::get<std::string>(row[0])] = *v;
            }
        }
        out.scalars["forecast_1"] = fc[0];
        out.scalars["forecast_last"] = fc.back();

        out.analysis_summary = model_label + " fitted to '" + col_name + "' (n=" +
            std::to_string(n) + "): RMSE = " + fmt_num(metrics.rmse) +
            ", AIC = " + fmt_num(aic) + ", BIC = " + fmt_num(bic) +
            (hold_out > 0 ? ", validation RMSE (last " + std::to_string(hold_out) + ") = " + fmt_num(valid.rmse) : std::string()) +
            ", 1-step forecast = " + fmt_num(fc[0]) + ".";

        if (req.output_enabled("parameters")) {
            out.tables.push_back(std::move(param_tbl));
        }

        if (req.output_enabled("forecasts")) {
            TableOutput t;
            t.key = "forecasts";
            t.title = std::to_string(horizon) + "-Step Forecasts (" + fmt_num(conf_pct, 4) + "% PI)";
            t.headers = {"Period", "Forecast", "Lower PI", "Upper PI"};
            for (int h = 0; h < horizon; ++h) {
                const auto sh = static_cast<size_t>(h);
                t.rows.push_back({
                    cell_int(static_cast<int64_t>(n + sh + 1)),
                    cell_num(fc[sh]),
                    cell_num(fc_lo[sh]),
                    cell_num(fc_hi[sh])
                });
            }
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("comparison")) {
            // Every model that can be fitted to this series, scored on the same estimation periods
            std::vector<ForecastFit> fits;
            std::vector<bool> chosen;
            if (model == "arima") {
                chosen.push_back(true);
                fits.push_back(chosen_fit);
            }
            for (const char* m : {"Mean", "RandomWalk", "RandomWalkDrift", "LinearTrend", "SES", "HoltWinters", "AR", "ARTrend"}) {
                auto other = fit_forecast_model(to_lower_copy(m), y, n_est, set, job);
                if (!other) continue;
                chosen.push_back(to_lower_copy(m) == model);
                fits.push_back(std::move(*other));
            }
            size_t from = 0;
            for (const auto& f : fits) {
                size_t first = 0;
                while (first < n_est && !std::isfinite(f.fitted[first])) ++first;
                from = std::max(from, first);
            }
            TableOutput t;
            t.key = "comparison";
            t.title = "Model Comparison (one-step-ahead errors)";
            t.headers = {"Model", "RMSE", "MAE", "MAPE (%)", "ME", "AIC", "Validation RMSE", "Validation MAPE (%)",
                         "RUNS", "RUNM", "AUTO", "MEAN", "VAR", "Selected"};
            for (size_t i = 0; i < fits.size(); ++i) {
                const auto m = metrics_between(sd.observed, fits[i].fitted, from, n_est);
                const auto v = metrics_between(sd.observed, fits[i].fitted, n_est, n);
                const auto rt = test_residuals(estimation_errors(sd.observed, fits[i].fitted, n_est), fits[i].fit_df);
                t.rows.push_back({cell_str(fits[i].label), cell_num(m.rmse), cell_num(m.mae), cell_num(m.mape), cell_num(m.me),
                                  cell_num(information_criteria(m.mse, static_cast<double>(m.count), fits[i].n_coef).first),
                                  cell_num(v.rmse), cell_num(v.mape), cell_str(significance_mark(rt.updown.p)),
                                  cell_str(significance_mark(rt.median.p)), cell_str(significance_mark(rt.autocorrelation.p)),
                                  cell_str(significance_mark(rt.mean.p)), cell_str(significance_mark(rt.variance.p)), cell_str(chosen[i] ? "yes" : "")});
            }
            t.footnotes.push_back("All models are scored on periods " + std::to_string(from + 1) + " to " + std::to_string(n_est) +
                                  ", so their RMSE and AIC (from the mean squared error) can be compared. Smaller is better.");
            t.footnotes.push_back("Tests of the residuals: RUNS = runs up and down, RUNM = runs above and below median, AUTO = Ljung-Box, "
                                  "MEAN and VAR = difference between the two halves. OK = not significant, * p <= 0.05, ** p <= 0.01, *** p <= 0.001.");
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("selection")) {
            for (auto& t : selection) out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("residual_tests")) {
            TableOutput t;
            t.key = "residual_tests";
            t.title = "Tests for Randomness of Residuals (estimation period)";
            t.headers = {"Test", "Runs", "Expected Runs", "Statistic", "p-value"};
            for (const auto* r : {&tests.median, &tests.updown, &tests.autocorrelation, &tests.mean, &tests.variance}) {
                t.rows.push_back({cell_str(r->name), cell_num(r->count), cell_num(r->expected), cell_num(r->statistic), cell_num(r->p)});
            }
            t.footnotes.push_back("Small p-values mean that the residuals are not purely random, so the model misses some structure.");
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("forecast_plot")) {
            PlotSpec p_spec;
            p_spec.key = "forecast_plot";
            p_spec.title = "Time Series & Forecasts (" + model_label + ")";
            p_spec.kind = PlotKind::Line;
            p_spec.x_label = "Time";
            p_spec.y_label = col_name;

            PlotSeries s_obs{"Observed", PlotKind::Line, index_seq(n), y};
            s_obs.show_line = true; s_obs.show_markers = (n <= 80); s_obs.color = "#2563EB";
            p_spec.series.push_back(std::move(s_obs));

            PlotSeries s_fit;
            s_fit.name = "Fitted";
            s_fit.kind = PlotKind::Line;
            for (size_t i = 0; i < n; ++i) {
                if (std::isfinite(fitted[i])) {
                    s_fit.x.push_back(static_cast<double>(i + 1));
                    s_fit.y.push_back(fitted[i]);
                }
            }
            s_fit.show_line = true; s_fit.show_markers = false; s_fit.color = "#F59E0B";
            p_spec.series.push_back(std::move(s_fit));

            PlotSeries s_fc{"Forecast", PlotKind::Line, index_seq(fc.size(), static_cast<double>(n + 1)), fc};
            s_fc.lower = fc_lo;
            s_fc.upper = fc_hi;
            s_fc.show_line = true; s_fc.show_markers = true; s_fc.color = "#DC2626";
            p_spec.series.push_back(std::move(s_fc));

            p_spec.ref_lines.push_back({false, static_cast<double>(n) + 0.5, "Forecast Origin", "#64748B", "dash"});
            out.plots.push_back(std::move(p_spec));
        }

        out.saveable_columns.push_back({"forecasts", st::model::Column::make_numeric("FORECAST", fc)});
        out.saveable_columns.push_back({"residuals", sd.to_column("FC_RESID", resid)});
        return out;
    }
};

// -----------------------------------------------------------------------------
// 5. X13ARIMASEATS — X-11 Iterative Seasonal Adjustment
// -----------------------------------------------------------------------------
class X13ArimaSeatsProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "X13ARIMASEATS",
            "Seasonal Adjustment using X-13ARIMA-SEATS",
            "Forecast/Seasonal Adjustment/X-13ARIMA-SEATS",
            "Forecast",
            "Performs seasonal adjustment with the X-11 moving-average filters (centered moving average trend, "
            "3x3 seasonal filter, Henderson trend-cycle). The regARIMA and SEATS steps of the Census Bureau program are not included.",
            "Seasonal Adjustment using X-13ARIMA-SEATS.md",
            {"x11", "x13", "seasonal-adjustment", "henderson", "trend-cycle"},
            {"X11", "SEATS"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Time Series Data", InputKind::NumericColumn, true, "Ordered seasonal time series"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"SeasonLength", "Season Length", OptionKind::Int, 12, 2.0, 365.0, true, {},
             "12 for monthly, 4 for quarterly"},
            {"Multiplicative", "Multiplicative Adjustment", OptionKind::Bool, true, 0.0, 0.0, false, {},
             "Use multiplicative SI ratios (false = additive)"},
            {"HendersonLength", "Henderson Filter Length", OptionKind::Enum, "13", 0.0, 0.0, false,
             {"9", "13"}, "Length of symmetric Henderson trend-cycle filter"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Adjustment Diagnostics", OutputKind::Table, true, {}},
            {"components", "X-11 Adjusted Series & Components", OutputKind::Table, true, {}},
            {"sa_plot", "Original vs. Seasonally Adjusted & Trend", OutputKind::Plot, true, {}},
            {"seasonal_plot", "Seasonal Factors Over Time", OutputKind::Plot, true, {}}
        };
    }

    std::vector<SaveItemSpec> save_items() const override {
        return {
            {"seasonally_adjusted", "Seasonally Adjusted", "X11_SA", "Final seasonally adjusted series"},
            {"seasonal_factor", "Seasonal Factor", "X11_SF", "Final seasonal factors"},
            {"trend", "Trend-Cycle", "X11_TREND", "Final Henderson trend-cycle"},
            {"irregular", "Irregular", "X11_IRREG", "Final irregular component"}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        const auto sd_res = extract_series(databook, req, "Data");
        if (!sd_res) return sd_res.error();
        const SeriesData& sd = *sd_res;
        const std::string& col_name = sd.name;
        const std::vector<double>& y = sd.values;
        const int s_len = std::max(2, req.option_int("SeasonLength", 12));
        if (y.size() < static_cast<size_t>(2 * s_len)) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "X13ARIMASEATS requires at least 2 * SeasonLength observations");
        }
        bool mult = req.option_bool("Multiplicative", true);
        std::vector<std::string> warnings = sd.warnings;
        if (mult && !all_positive(y)) {
            mult = false;
            warnings.push_back("The series contains zero or negative values, so the additive adjustment was used.");
        }
        const int h_len = (req.option_str("HendersonLength", "13") == "9") ? 9 : 13;
        const size_t n = y.size();
        const auto s_sz = static_cast<size_t>(s_len);

        // Helper: compute seasonal factors from SI ratios/differences with 3x3 seasonal filter & normalization.
        auto estimate_seasonal = [&](const std::vector<double>& trend) {
            std::vector<double> sf(n, mult ? 1.0 : 0.0);
            for (size_t pos = 0; pos < s_sz; ++pos) {
                std::vector<size_t> idxs;
                std::vector<double> si_vals;
                for (size_t i = pos; i < n; i += s_sz) {
                    if (std::isfinite(trend[i]) && (!mult || std::abs(trend[i]) > 1e-12)) {
                        idxs.push_back(i);
                        si_vals.push_back(mult ? (y[i] / trend[i]) : (y[i] - trend[i]));
                    }
                }
                const auto sm = seasonal_3x3_filter(si_vals);
                for (size_t k = 0; k < idxs.size(); ++k) {
                    sf[idxs[k]] = sm[k];
                }
            }
            // The factors of any full season average to 1 (0 for additive): divide by their centered
            // moving average; at the ends the nearest full season is used.
            std::vector<double> centre = centered_moving_average(sf, s_len);
            const size_t half = s_sz / 2;
            for (size_t i = 0; i < half; ++i) {
                centre[i] = centre[half];
                centre[n - 1 - i] = centre[n - 1 - half];
            }
            for (size_t i = 0; i < n; ++i) {
                if (mult) sf[i] /= centre[i];
                else sf[i] -= centre[i];
            }
            return sf;
        };

        // Pass 1: Initial centered MA trend -> initial SI ratios -> initial seasonal -> initial SA
        const std::vector<double> trend1 = extrapolate_trend_ends(centered_moving_average(y, s_len));
        const std::vector<double> sf1 = estimate_seasonal(trend1);
        std::vector<double> sa1(n, 0.0);
        for (size_t i = 0; i < n; ++i) {
            sa1[i] = mult ? (y[i] / std::max(sf1[i], 1e-12)) : (y[i] - sf1[i]);
        }

        // Pass 2: Henderson trend-cycle -> refined SI -> final seasonal -> final SA -> final Henderson trend
        const std::vector<double> trend2 = henderson_filter(sa1, h_len);
        const std::vector<double> sf_final = estimate_seasonal(trend2);
        std::vector<double> sa_final(n, 0.0);
        for (size_t i = 0; i < n; ++i) {
            sa_final[i] = mult ? (y[i] / std::max(sf_final[i], 1e-12)) : (y[i] - sf_final[i]);
        }
        const std::vector<double> trend_final = henderson_filter(sa_final, h_len);
        std::vector<double> irregular(n, 0.0);
        for (size_t i = 0; i < n; ++i) {
            irregular[i] = mult
                ? (sa_final[i] / std::max(std::abs(trend_final[i]), 1e-12))
                : (sa_final[i] - trend_final[i]);
        }

        // I/C ratio: mean absolute change of the irregular over that of the trend-cycle, as percent
        // changes in the multiplicative model so that the units of the data cancel
        double ic_num = 0.0;
        double ic_den = 0.0;
        for (size_t i = 1; i < n; ++i) {
            const auto change = [&](const std::vector<double>& v) {
                return std::abs(mult ? v[i] / v[i - 1] - 1.0 : v[i] - v[i - 1]);
            };
            ic_num += change(irregular);
            ic_den += change(trend_final);
        }
        const double ic_ratio = (ic_den > 0.0) ? (ic_num / ic_den) : kNaN;

        ProcedureOutput out;
        out.procedure_id = "X13ARIMASEATS";
        out.warnings = warnings;
        out.title = "Seasonal Adjustment (X-11 filters): " + col_name;
        out.scalars["season_length"] = static_cast<double>(s_len);
        out.scalars["sa_mean"] = st::math::compute_summary_stats(sa_final).mean;
        out.scalars["orig_std"] = st::math::compute_summary_stats(y).stddev;
        out.scalars["sa_std"] = st::math::compute_summary_stats(sa_final).stddev;
        out.scalars["ic_ratio"] = ic_ratio;
        out.analysis_summary = std::string("X-11 iterative ") + (mult ? "multiplicative" : "additive") +
            " seasonal adjustment (s=" + std::to_string(s_len) + ", Henderson-" +
            std::to_string(h_len) + "): orig SD = " + fmt_num(out.scalars["orig_std"]) +
            ", SA SD = " + fmt_num(out.scalars["sa_std"]) +
            ", I/C ratio = " + fmt_num(ic_ratio) + ".";

        if (req.output_enabled("summary")) {
            TableOutput t;
            t.key = "summary";
            t.title = "X-11 Seasonal Adjustment Diagnostics";
            t.headers = {"Metric", "Value"};
            t.rows = {
                {cell_str("Mode"), cell_str(mult ? "Multiplicative" : "Additive")},
                {cell_str("Seasonal Period"), cell_int(s_len)},
                {cell_str("Henderson Filter Length"), cell_int(h_len)},
                {cell_str("Original Std. Dev."), cell_num(out.scalars["orig_std"])},
                {cell_str("Seasonally Adjusted Std. Dev."), cell_num(out.scalars["sa_std"])},
                {cell_str("I/C Ratio"), cell_num(ic_ratio)}
            };
            t.footnotes.push_back("X-11 filters only (centered moving average, 3x3 seasonal, Henderson). No regARIMA extension or SEATS step is performed, so results differ from the X-13ARIMA-SEATS program.");
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("components")) {
            TableOutput t;
            t.key = "components";
            t.title = "Original, Seasonal Factor, Seasonally Adjusted & Trend";
            t.headers = {"Period", "Original", "Seasonal Factor", "Seasonally Adjusted", "Trend-Cycle", "Irregular"};
            for (size_t i = 0; i < n; ++i) {
                t.rows.push_back({
                    cell_int(static_cast<int64_t>(i + 1)),
                    cell_num(y[i]),
                    cell_num(sf_final[i]),
                    cell_num(sa_final[i]),
                    cell_num(trend_final[i]),
                    cell_num(irregular[i])
                });
            }
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("sa_plot")) {
            PlotSpec p;
            p.key = "sa_plot";
            p.title = "Original vs. Seasonally Adjusted & Trend-Cycle";
            p.kind = PlotKind::Line;
            p.x_label = "Time";
            p.y_label = col_name;
            PlotSeries s1{"Original", PlotKind::Line, index_seq(n), y};
            s1.show_line = true; s1.show_markers = false; s1.color = "#94A3B8";
            PlotSeries s2{"Seasonally Adjusted", PlotKind::Line, index_seq(n), sa_final};
            s2.show_line = true; s2.show_markers = false; s2.color = "#2563EB";
            PlotSeries s3{"Trend-Cycle", PlotKind::Line, index_seq(n), trend_final};
            s3.show_line = true; s3.show_markers = false; s3.color = "#DC2626";
            p.series.push_back(std::move(s1));
            p.series.push_back(std::move(s2));
            p.series.push_back(std::move(s3));
            out.plots.push_back(std::move(p));
        }

        if (req.output_enabled("seasonal_plot")) {
            PlotSpec p;
            p.key = "seasonal_plot";
            p.title = "Estimated Seasonal Factors";
            p.kind = PlotKind::Line;
            p.x_label = "Time";
            p.y_label = "Seasonal Factor";
            PlotSeries s{"Seasonal Factor", PlotKind::Line, index_seq(n), sf_final};
            s.show_line = true; s.show_markers = (n <= 80); s.color = "#16A34A";
            p.series.push_back(std::move(s));
            p.ref_lines.push_back({true, mult ? 1.0 : 0.0, "Baseline", "#64748B", "dash"});
            out.plots.push_back(std::move(p));
        }

        out.saveable_columns.push_back({"seasonally_adjusted", sd.to_column("X11_SA", sa_final)});
        out.saveable_columns.push_back({"seasonal_factor", sd.to_column("X11_SF", sf_final)});
        out.saveable_columns.push_back({"trend", sd.to_column("X11_TREND", trend_final)});
        out.saveable_columns.push_back({"irregular", sd.to_column("X11_IRREG", irregular)});
        return out;
    }
};

}  // namespace

void register_forecast_life_ts(st::engine::ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<TsDescribeProcedure>());
    registry.register_procedure(std::make_shared<TsSmoothProcedure>());
    registry.register_procedure(std::make_shared<TsDecompProcedure>());
    registry.register_procedure(std::make_shared<TsForecastProcedure>());
    registry.register_procedure(std::make_shared<X13ArimaSeatsProcedure>());
}

}  // namespace st::proc::fl_detail
