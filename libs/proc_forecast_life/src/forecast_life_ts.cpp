// =============================================================================
//  forecast_life_ts.cpp — TSDESCRIBE, TSSMOOTH, TSDECOMP, TSFORECAST,
//                         X13ARIMASEATS
// =============================================================================

#include "forecast_life_common.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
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
            {"Time", "Time Index (optional)", InputKind::NumericColumn, false, "Optional time index column"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"MaxLag", "Maximum Lag", OptionKind::Int, 20, 1.0, 200.0, true, {},
             "Maximum lag for ACF and PACF"},
            {"DiffOrder", "Differencing Order", OptionKind::Int, 0, 0.0, 3.0, true, {},
             "Regular differencing order before ACF/PACF/spectrum"},
            {"SeasonalPeriod", "Seasonal Period", OptionKind::Int, 0, 0.0, 365.0, true, {},
             "Optional seasonal differencing period (0 = none)"},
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
        std::string col_name = "Series";
        std::vector<double> raw = extract_series(databook, req, "Data", &col_name);
        if (raw.size() < 4) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "TSDESCRIBE requires at least 4 finite observations");
        }

        const int diff_order = std::clamp(req.option_int("DiffOrder", 0), 0, 3);
        const int seas_period = std::max(0, req.option_int("SeasonalPeriod", 0));
        std::vector<double> series = raw;
        if (diff_order > 0) {
            series = st::math::difference(series, diff_order, seas_period);
        }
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
            const size_t limit = std::min(spec.frequencies.size(), static_cast<size_t>(128));
            for (size_t i = 1; i < limit; ++i) {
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
            s.x = index_seq(n);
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
             "Level smoothing weight (0 = optimize for SES)"},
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
        std::string col_name = "Series";
        std::vector<double> y = extract_series(databook, req, "Data", &col_name);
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
        double used_alpha = alpha;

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
            const double hw_alpha = (alpha > 0.0) ? std::clamp(alpha, 0.01, 0.99) : 0.2;
            const auto hw = st::math::holt_winters(y, season_len, hw_alpha, beta, gamma, mult, horizon);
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

        const auto metrics = compute_forecast_metrics(y, fitted);

        ProcedureOutput out;
        out.procedure_id = "TSSMOOTH";
        out.title = "Time Series Smoothing (" + method_label + "): " + col_name;
        out.scalars["mse"] = metrics.mse;
        out.scalars["rmse"] = metrics.rmse;
        out.scalars["mae"] = metrics.mae;
        out.scalars["mape"] = metrics.mape;
        out.scalars["alpha"] = used_alpha;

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
                    cell_num(y[i]),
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

        out.saveable_columns.push_back({"smoothed", st::model::Column::make_numeric("SMOOTHED", fitted, method_label)});
        out.saveable_columns.push_back({"residuals", st::model::Column::make_numeric("SMOOTH_RESID", resid, "Residuals")});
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
        std::string col_name = "Series";
        std::vector<double> y = extract_series(databook, req, "Data", &col_name);
        const int season_len = std::max(2, req.option_int("SeasonLength", 4));
        const bool mult = req.option_bool("Multiplicative", false);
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

        out.saveable_columns.push_back({"trend", st::model::Column::make_numeric("TREND", dec.trend)});
        out.saveable_columns.push_back({"seasonal", st::model::Column::make_numeric("SEASONAL", dec.seasonal)});
        out.saveable_columns.push_back({"adjusted", st::model::Column::make_numeric("SEAS_ADJ", sa)});
        out.saveable_columns.push_back({"residual", st::model::Column::make_numeric("IRREGULAR", dec.residual)});
        return out;
    }
};

// -----------------------------------------------------------------------------
// 4. TSFORECAST — Forecasting (AR(p), AR-Trend, Holt-Winters)
// -----------------------------------------------------------------------------
class TsForecastProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "TSFORECAST",
            "Forecasting",
            "Forecast/Forecasting/Forecasting",
            "Forecast",
            "Fits AR(p), AR with linear trend, or Holt-Winters models and produces "
            "multi-step forecasts with prediction intervals, AIC/BIC, and Ljung-Box diagnostics.",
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
             {"AR", "ARTrend", "HoltWinters"}, "Forecasting model family"},
            {"AROrder", "AR Order (p)", OptionKind::Int, 2, 1.0, 12.0, true, {},
             "Autoregressive lag order p"},
            {"Horizon", "Forecast Horizon", OptionKind::Int, 10, 1.0, 200.0, true, {},
             "Number of future periods to forecast"},
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.9, true, {},
             "Prediction interval confidence level"},
            {"UseYuleWalker", "Use Yule-Walker Estimation", OptionKind::Bool, true, 0.0, 0.0, false, {},
             "Use Yule-Walker (true) or OLS (false) for AR(p)"},
            {"SeasonLength", "Season Length (HW)", OptionKind::Int, 4, 2.0, 365.0, true, {},
             "Seasonal period for Holt-Winters"},
            {"Alpha", "Alpha (HW)", OptionKind::Double, 0.2, 0.01, 0.99, true, {},
             "Level smoothing weight for Holt-Winters"},
            {"Beta", "Beta (HW)", OptionKind::Double, 0.1, 0.0, 0.99, true, {},
             "Trend smoothing weight for Holt-Winters"},
            {"Gamma", "Gamma (HW)", OptionKind::Double, 0.1, 0.0, 0.99, true, {},
             "Seasonal smoothing weight for Holt-Winters"},
            {"Multiplicative", "Multiplicative Seasonality (HW)", OptionKind::Bool, false, 0.0, 0.0, false, {},
             "Multiplicative Holt-Winters model"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"parameters", "Model Parameters & Diagnostics", OutputKind::Table, true, {}},
            {"forecasts", "Forecasts & Prediction Intervals", OutputKind::Table, true, {}},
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
        std::string col_name = "Series";
        std::vector<double> y = extract_series(databook, req, "Data", &col_name);
        if (y.size() < 6) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "TSFORECAST requires at least 6 finite observations");
        }

        const std::string model = to_lower_copy(req.option_str("Model", "AR"));
        const int p = std::clamp(req.option_int("AROrder", 2), 1, static_cast<int>(y.size()) - 3);
        const int horizon = std::clamp(req.option_int("Horizon", 10), 1, 200);
        const double conf_pct = get_confidence_pct(req);
        const double conf = conf_pct / 100.0;
        const bool use_yw = req.option_bool("UseYuleWalker", true);

        const size_t n = y.size();
        std::vector<double> fitted(n, kNaN);
        std::vector<double> resid(n, kNaN);
        std::vector<double> fc(static_cast<size_t>(horizon), 0.0);
        std::vector<double> fc_lo(static_cast<size_t>(horizon), 0.0);
        std::vector<double> fc_hi(static_cast<size_t>(horizon), 0.0);
        double aic = kNaN;
        double bic = kNaN;
        int fit_df = 0;

        TableOutput param_tbl;
        param_tbl.key = "parameters";
        param_tbl.title = "Model Parameters & Fit Summary";

        std::string model_label;
        if (model == "holtwinters" || model == "hw") {
            const int sl = std::max(2, req.option_int("SeasonLength", 4));
            if (n < static_cast<size_t>(2 * sl)) {
                return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                            "Holt-Winters requires at least 2 * SeasonLength observations");
            }
            const double alpha = std::clamp(req.option_double("Alpha", 0.2), 0.01, 0.99);
            const double beta = std::clamp(req.option_double("Beta", 0.1), 0.0, 0.99);
            const double gamma = std::clamp(req.option_double("Gamma", 0.1), 0.0, 0.99);
            const bool mult = req.option_bool("Multiplicative", false);
            const auto hw = st::math::holt_winters(y, sl, alpha, beta, gamma, mult, horizon);
            fitted = hw.fitted;
            resid = hw.residuals;
            fc = hw.forecasts;
            const double z = st::math::normal_quantile(0.5 + 0.5 * conf);
            for (int h = 0; h < horizon; ++h) {
                const double se_h = hw.rmse * std::sqrt(1.0 + static_cast<double>(h) * (alpha * alpha));
                fc_lo[static_cast<size_t>(h)] = fc[static_cast<size_t>(h)] - z * se_h;
                fc_hi[static_cast<size_t>(h)] = fc[static_cast<size_t>(h)] + z * se_h;
            }
            const double k_params = 3.0 + static_cast<double>(sl);
            aic = static_cast<double>(n) * std::log(std::max(hw.mse, 1e-18)) + 2.0 * k_params;
            bic = static_cast<double>(n) * std::log(std::max(hw.mse, 1e-18)) + k_params * std::log(static_cast<double>(n));
            fit_df = 3;
            model_label = std::string("Holt-Winters (") + (mult ? "Mult" : "Add") + ", s=" + std::to_string(sl) + ")";
            param_tbl.headers = {"Parameter", "Estimate"};
            param_tbl.rows = {
                {cell_str("Alpha"), cell_num(hw.alpha)},
                {cell_str("Beta"), cell_num(hw.beta)},
                {cell_str("Gamma"), cell_num(hw.gamma)},
                {cell_str("RMSE"), cell_num(hw.rmse)},
                {cell_str("MAE"), cell_num(hw.mae)},
                {cell_str("AIC"), cell_num(aic)},
                {cell_str("BIC"), cell_num(bic)}
            };
        } else {
            const bool with_trend = (model == "artrend" || model == "ar_trend");
            LinearTrend tr{0.0, 0.0};
            std::vector<double> work = y;
            if (with_trend) {
                tr = fit_linear_trend(y);
                for (size_t i = 0; i < n; ++i) {
                    work[i] = y[i] - (tr.intercept + tr.slope * static_cast<double>(i + 1));
                }
            }
            auto ar_res = st::math::fit_ar(work, p, horizon, conf, use_yw);
            if (!ar_res) return ar_res.error();
            const auto& ar = *ar_res;
            for (size_t i = 0; i < n; ++i) {
                const double tval = with_trend ? (tr.intercept + tr.slope * static_cast<double>(i + 1)) : 0.0;
                fitted[i] = std::isfinite(ar.fitted[i]) ? (ar.fitted[i] + tval) : kNaN;
                resid[i] = ar.residuals[i];
            }
            for (int h = 0; h < horizon; ++h) {
                const auto sh = static_cast<size_t>(h);
                const double tval = with_trend ? (tr.intercept + tr.slope * static_cast<double>(n + sh + 1)) : 0.0;
                fc[sh] = ar.forecasts[sh] + tval;
                fc_lo[sh] = ar.forecast_lower[sh] + tval;
                fc_hi[sh] = ar.forecast_upper[sh] + tval;
            }
            aic = ar.aic + (with_trend ? 4.0 : 0.0);
            bic = ar.bic + (with_trend ? 2.0 * std::log(static_cast<double>(n)) : 0.0);
            fit_df = p;
            model_label = with_trend
                ? ("Linear Trend + AR(" + std::to_string(p) + ")")
                : ("AR(" + std::to_string(p) + ")");

            param_tbl.headers = {"Parameter", "Estimate", "Std. Error", "t-Statistic", "p-value"};
            if (with_trend) {
                param_tbl.rows.push_back({cell_str("Trend Intercept"), cell_num(tr.intercept), std::monostate{}, std::monostate{}, std::monostate{}});
                param_tbl.rows.push_back({cell_str("Trend Slope"), cell_num(tr.slope), std::monostate{}, std::monostate{}, std::monostate{}});
            }
            param_tbl.rows.push_back({cell_str("AR Intercept"), cell_num(ar.intercept), std::monostate{}, std::monostate{}, std::monostate{}});
            const double df_ar = std::max(1.0, static_cast<double>(n) - static_cast<double>(p) - 1.0);
            for (int j = 0; j < p; ++j) {
                const auto sj = static_cast<size_t>(j);
                const double se = (sj < ar.std_error.size()) ? ar.std_error[sj] : kNaN;
                const double tstat = (std::isfinite(se) && se > 1e-12) ? (ar.phi[sj] / se) : kNaN;
                const double pval = std::isfinite(tstat) ? (2.0 * (1.0 - st::math::t_cdf(std::abs(tstat), df_ar))) : kNaN;
                param_tbl.rows.push_back({
                    cell_str("phi(" + std::to_string(j + 1) + ")"),
                    cell_num(ar.phi[sj]),
                    cell_num(se),
                    cell_num(tstat),
                    cell_num(pval)
                });
            }
            param_tbl.footnotes.push_back("Innovation Variance = " + fmt_num(ar.sigma2) +
                ", AIC = " + fmt_num(aic) + ", BIC = " + fmt_num(bic));
        }

        const auto metrics = compute_forecast_metrics(y, fitted);
        std::vector<double> fin_resid;
        for (double r : resid) {
            if (std::isfinite(r)) fin_resid.push_back(r);
        }
        const int lb_lag = std::clamp(std::min(12, static_cast<int>(fin_resid.size()) / 3), fit_df + 1,
                                      std::max(fit_df + 1, static_cast<int>(fin_resid.size()) - 1));
        double lb_q = kNaN;
        double lb_p = kNaN;
        if (fin_resid.size() > static_cast<size_t>(fit_df + 2)) {
            const auto r_acf = st::math::autocorrelation(fin_resid, lb_lag);
            const auto lb = st::math::ljung_box_q(r_acf, fin_resid.size(), lb_lag, fit_df);
            lb_q = lb.statistic;
            lb_p = lb.p_value;
        }
        param_tbl.footnotes.push_back("RMSE = " + fmt_num(metrics.rmse) +
            ", MAE = " + fmt_num(metrics.mae) +
            ", MAPE = " + fmt_num(metrics.mape) + "%" +
            (std::isfinite(lb_q) ? (", Ljung-Box Q(" + std::to_string(lb_lag) + ") = " +
                fmt_num(lb_q) + " (p = " + fmt_num(lb_p) + ")") : ""));

        ProcedureOutput out;
        out.procedure_id = "TSFORECAST";
        out.title = "Forecasting (" + model_label + "): " + col_name;
        out.scalars["rmse"] = metrics.rmse;
        out.scalars["mae"] = metrics.mae;
        out.scalars["mape"] = metrics.mape;
        out.scalars["aic"] = aic;
        out.scalars["bic"] = bic;
        out.scalars["ljung_box_q"] = lb_q;
        out.scalars["ljung_box_p"] = lb_p;
        out.scalars["forecast_1"] = fc[0];
        out.scalars["forecast_last"] = fc.back();

        out.analysis_summary = model_label + " fitted to '" + col_name + "' (n=" +
            std::to_string(n) + "): RMSE = " + fmt_num(metrics.rmse) +
            ", AIC = " + fmt_num(aic) + ", BIC = " + fmt_num(bic) +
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
        out.saveable_columns.push_back({"residuals", st::model::Column::make_numeric("FC_RESID", resid)});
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
            "Performs iterative X-11 style seasonal adjustment using centered moving average "
            "trend, seasonal-irregular ratios, 3x3 seasonal filtering, and Henderson trend-cycle.",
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
        std::string col_name = "Series";
        std::vector<double> y = extract_series(databook, req, "Data", &col_name);
        const int s_len = std::max(2, req.option_int("SeasonLength", 12));
        if (y.size() < static_cast<size_t>(2 * s_len)) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "X13ARIMASEATS requires at least 2 * SeasonLength observations");
        }
        bool mult = req.option_bool("Multiplicative", true);
        if (mult) {
            for (double v : y) {
                if (v <= 0.0) {
                    mult = false;
                    break;
                }
            }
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
            // Center/normalize within each rolling full season window.
            for (size_t i = 0; i < n; i += s_sz) {
                const size_t end = std::min(n, i + s_sz);
                double sum = 0.0;
                for (size_t j = i; j < end; ++j) sum += sf[j];
                const double avg = sum / static_cast<double>(end - i);
                for (size_t j = i; j < end; ++j) {
                    if (mult) {
                        if (std::abs(avg) > 1e-12) sf[j] /= avg;
                    } else {
                        sf[j] -= avg;
                    }
                }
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

        // Diagnostics: I/C ratio (mean |pct change| of irregular / trend-cycle)
        double ic_num = 0.0;
        double ic_den = 0.0;
        for (size_t i = 1; i < n; ++i) {
            ic_num += std::abs(irregular[i] - irregular[i - 1]);
            ic_den += std::abs(trend_final[i] - trend_final[i - 1]);
        }
        const double ic_ratio = (ic_den > 1e-12) ? (ic_num / ic_den) : 0.0;

        ProcedureOutput out;
        out.procedure_id = "X13ARIMASEATS";
        out.title = "X-11 / X-13ARIMA-SEATS Seasonal Adjustment: " + col_name;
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
            t.footnotes.push_back("Note: Native iterative X-11 filter (centered MA -> 3x3 SI -> Henderson trend-cycle).");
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

        out.saveable_columns.push_back({"seasonally_adjusted", st::model::Column::make_numeric("X11_SA", sa_final)});
        out.saveable_columns.push_back({"seasonal_factor", st::model::Column::make_numeric("X11_SF", sf_final)});
        out.saveable_columns.push_back({"trend", st::model::Column::make_numeric("X11_TREND", trend_final)});
        out.saveable_columns.push_back({"irregular", st::model::Column::make_numeric("X11_IRREG", irregular)});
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

}  // namespace st::proc::detail
