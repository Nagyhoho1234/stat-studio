// =============================================================================
//  forecast_life_x13.cpp — X13ARIMASEATS: seasonal adjustment with the regARIMA, X-11 and SEATS
//  steps (forecast_life_x13_*.cpp), and the plain X-11 moving-average filters.
// =============================================================================

#include "forecast_life_common.hpp"
#include "forecast_life_x13.hpp"

#include "st/math/goodness_of_fit.hpp"

#include <chrono>
#include <format>
#include <memory>
#include <optional>

namespace st::proc::fl_detail {

using namespace st::engine;

namespace {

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

// ---- Time indices -------------------------------------------------------------------------------

struct Period {
    int year{0};
    int period{0};
};

constexpr const char* kMonths[] = {"jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"};

// "1/68", "01/1968", "1968-01", "Jan 1968", "Q1/68", "1968Q1". Two-digit years are 1950 to 2049.
std::optional<Period> parse_period(const std::string& raw, int sp) {
    std::vector<std::string> numbers;
    int month = 0;
    for (size_t i = 0; i < raw.size();) {
        const auto uc = [&](size_t k) { return static_cast<unsigned char>(raw[k]); };
        size_t j = i;
        if (std::isdigit(uc(i))) {
            while (j < raw.size() && std::isdigit(uc(j))) ++j;
            numbers.push_back(raw.substr(i, j - i));
        } else if (std::isalpha(uc(i))) {
            while (j < raw.size() && std::isalpha(uc(j))) ++j;
            const std::string word = to_lower_copy(raw.substr(i, j - i));
            if (word != "q" && word != "m") {
                for (int k = 0; k < 12; ++k) {
                    if (word.rfind(kMonths[k], 0) == 0) month = k + 1;
                }
                if (month == 0 || sp != 12) return std::nullopt;
            }
        } else {
            j = i + 1;
        }
        i = j;
    }
    if (numbers.size() != (month > 0 ? 1u : 2u)) return std::nullopt;
    for (const auto& s : numbers) {
        if (s.size() > 4) return std::nullopt;
    }
    const size_t year_at = month > 0 || numbers[0].size() == 4 ? 0 : 1;
    const std::string& y = numbers[year_at];
    Period out{std::stoi(y), month > 0 ? month : std::stoi(numbers[1 - year_at])};
    if (y.size() == 2) out.year += out.year >= 50 ? 1900 : 2000;
    if (y.size() == 1 || y.size() == 3 || out.period < 1 || out.period > sp) return std::nullopt;
    return out;
}

st::core::Result<Period> start_from_indices(const st::model::Column& col, const SeriesData& sd, int sp) {
    Period start;
    for (size_t i = 0; i < sd.rows.size(); ++i) {
        const size_t r = sd.rows[i];
        const std::string where = "Time indices, row " + std::to_string(r + 1) + ": ";
        if (r >= col.size() || col.is_missing(r)) return invalid_arg(where + "the value is missing.");
        std::optional<Period> p;
        if (col.type == st::model::ColumnType::DateTime) {
            const std::chrono::sys_days day{std::chrono::days{static_cast<long long>(std::floor(col.datetime[r] / 86400.0))}};
            const std::chrono::year_month_day d{day};
            const int month = static_cast<int>(static_cast<unsigned>(d.month()));
            p = Period{static_cast<int>(d.year()), sp == 12 ? month : (month - 1) / 3 + 1};
        } else if (col.type == st::model::ColumnType::Text) {
            p = parse_period(col.text[r], sp);
        }
        if (!p) {
            return invalid_arg(where + "not a " + (sp == 12 ? "month such as 1/68, 1968-01 or Jan 1968." : "quarter such as Q1/68 or 1968-1.") +
                               " Without time indices enter the start year and period.");
        }
        if (i == 0) start = *p;
        const int expected = start.year * sp + start.period + static_cast<int>(i);
        if (p->year * sp + p->period != expected) {
            return invalid_arg(where + "the time indices must be consecutive " + (sp == 12 ? "months" : "quarters") + " in ascending order without gaps.");
        }
    }
    return start;
}

// ---- Adjustment with all steps --------------------------------------------------------------------

struct Decomposition {
    std::vector<double> trend, seasonal, irregular, adjusted;  // final components, original units
    std::vector<double> calendar, outliers, combined;          // factors or effects removed or kept
};

std::string transform_name(x13::Transform t) {
    switch (t) {
        case x13::Transform::Log: return "Logarithm";
        case x13::Transform::SquareRoot: return "Square root";
        case x13::Transform::Inverse: return "Inverse";
        case x13::Transform::Logistic: return "Logistic";
        default: return "None";
    }
}

std::string regressor_name(const x13::Series& s, const x13::Regressor& r) {
    static constexpr const char* kDays[] = {"Mon", "Tue", "Wed", "Thu", "Fri", "Sat"};
    switch (r.kind) {
        case x13::RegKind::Constant: return "Constant";
        case x13::RegKind::LeapYear: return "Leap Year";
        case x13::RegKind::Weekday: return "Weekday";
        case x13::RegKind::TradingDay: return kDays[std::clamp(r.arg, 1, 6) - 1];
        case x13::RegKind::Easter: return "Easter[" + std::to_string(r.arg) + "]";
        case x13::RegKind::AO: return "AO" + s.label(r.arg);
        case x13::RegKind::LS: return "LS" + s.label(r.arg);
        case x13::RegKind::TC: return "TC" + s.label(r.arg);
    }
    return "";
}

std::string poly_text(const x13::Poly& p) {
    std::string out;
    for (size_t k = 0; k < p.size(); ++k) out += std::format("{}{:.4f}", k ? " " : "", p[k]);
    return out;
}

PlotSpec line_plot(std::string key, std::string title, std::string y_label) {
    PlotSpec p;
    p.key = std::move(key);
    p.title = std::move(title);
    p.kind = PlotKind::Line;
    p.x_label = "Time";
    p.y_label = std::move(y_label);
    return p;
}

PlotSeries line_series(std::string name, std::vector<double> x, std::vector<double> y, const char* color, bool markers = false) {
    PlotSeries s;
    s.name = std::move(name);
    s.kind = PlotKind::Line;
    s.x = std::move(x);
    s.y = std::move(y);
    s.show_line = true;
    s.show_markers = markers;
    s.color = color;
    return s;
}

// -----------------------------------------------------------------------------
// X13ARIMASEATS
// -----------------------------------------------------------------------------
class X13ArimaSeatsProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "X13ARIMASEATS",
            "Seasonal Adjustment using X-13ARIMA-SEATS",
            "Forecast/Seasonal Adjustment/X-13ARIMA-SEATS",
            "Forecast",
            "Seasonal adjustment of monthly or quarterly data: regARIMA model with automatic transformation, calendar effects, "
            "outliers and orders, followed by the SEATS model-based decomposition or the X-11 filters.",
            "Seasonal Adjustment using X-13ARIMA-SEATS.md",
            {"x11", "x13", "seats", "regarima", "seasonal-adjustment", "henderson", "trend-cycle"},
            {"X11", "SEATS"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Time Series Data", InputKind::NumericColumn, true, "Ordered seasonal time series"},
            {"TimeIndices", "Time Indices", InputKind::AnyColumn, false, "Months (1/68, 1968-01, Jan 1968) or quarters (Q1/68), or dates"},
            {"TradingDays", "Trading Days Adjustment", InputKind::NumericColumn, false, "The data are divided by these values"}
        };
    }

    std::vector<OptionSpec> options() const override {
        const auto integer = [](const char* key, const char* label, int value, double lo, double hi, const char* text) {
            return OptionSpec{key, label, OptionKind::Int, value, lo, hi, true, {}, text};
        };
        const auto flag = [](const char* key, const char* label, bool value, const char* text) {
            return OptionSpec{key, label, OptionKind::Bool, value, 0.0, 0.0, false, {}, text};
        };
        const auto choice = [](const char* key, const char* label, std::vector<std::string> values, const char* text) {
            const std::string first = values.front();
            return OptionSpec{key, label, OptionKind::Enum, first, 0.0, 0.0, false, std::move(values), text};
        };
        return {
            choice("Method", "Adjustment Method", {"SEATS", "X11", "X11Filters"},
                   "SEATS or X-11 after the regARIMA step. X11Filters: only the moving averages, for any season length"),
            integer("SeasonLength", "Season Length", 12, 2.0, 365.0, "12 for monthly, 4 for quarterly; other lengths only with X11Filters"),
            {"StartYear", "Starting Year", OptionKind::Int, nullptr, 1600.0, 2100.0, true, {},
             "Year of the first row. Needed for trading day and Easter effects unless time indices are given"},
            integer("StartPeriod", "Starting Month or Quarter", 1, 1.0, 12.0, "Position of the first row in its year"),
            choice("Transformation", "Transformation", {"Automatic", "Logarithm", "SquareRoot", "Inverse", "Logistic", "None"},
                   "Applied before the model is fitted. Automatic: logarithm or none, by AICC"),
            choice("ArimaModel", "ARIMA Model", {"Automatic", "UserSpecified"}, "UserSpecified uses the orders below"),
            integer("ArimaP", "AR Order (p)", 0, 0.0, 3.0, "Nonseasonal autoregressive terms"),
            integer("ArimaD", "Differencing (d)", 1, 0.0, 2.0, "Nonseasonal differences"),
            integer("ArimaQ", "MA Order (q)", 1, 0.0, 3.0, "Nonseasonal moving average terms"),
            integer("SeasonalP", "Seasonal AR Order (P)", 0, 0.0, 1.0, ""),
            integer("SeasonalD", "Seasonal Differencing (D)", 1, 0.0, 1.0, ""),
            integer("SeasonalQ", "Seasonal MA Order (Q)", 1, 0.0, 1.0, ""),
            flag("IncludeConstant", "Constant in User-Specified Model", false, "Mean of the differenced series"),
            choice("OutlierDetection", "Outlier Critical Value", {"Automatic", "UserSpecified", "None"},
                   "Automatic: depends on the number of observations. None: no outlier detection"),
            {"CriticalValue", "User-Specified Critical Value", OptionKind::Double, 4.0, 3.0, 5.0, true, {}, "Smaller values flag more outliers"},
            flag("DetectAO", "Detect Additive Outliers", true, ""),
            flag("DetectLS", "Detect Level Shifts", true, ""),
            flag("DetectTC", "Detect Temporary Changes", false, ""),
            choice("MovableHolidays", "Movable Holidays", {"EasterTest", "DaysBeforeEaster", "None"},
                   "EasterTest: AICC test of effects over 1, 8 and 15 days before Easter"),
            integer("EasterDays", "Days before Easter", 1, 1.0, 25.0, "Length of the effect with DaysBeforeEaster"),
            choice("TradingDayAdjustment", "Trading Day Adjustment", {"Automatic", "OneCoefficient", "SixCoefficients", "None"},
                   "Automatic: AICC test between none, one and six coefficients"),
            {"HendersonLength", "Henderson Filter Length", OptionKind::Enum, "Automatic", 0.0, 0.0, false,
             {"Automatic", "5", "7", "9", "13", "23"}, "X11 and X11Filters. X11Filters accepts 9 and 13 (automatic: 13)"},
            choice("SeasonalFilter", "Seasonal Filter", {"Automatic", "3x1", "3x3", "3x5", "3x9", "3x15", "Stable"},
                   "X11 only. Automatic: by the moving seasonality ratio"),
            {"SigmaLower", "Lower Sigma Limit", OptionKind::Double, 1.5, 0.1, 10.0, true, {}, "X11: extreme values start to lose weight here"},
            {"SigmaUpper", "Upper Sigma Limit", OptionKind::Double, 2.5, 0.1, 10.0, true, {}, "X11: extreme values have no weight from here"},
            integer("ForecastYears", "Years of Forecasts", 1, 0.0, 5.0, "X11: the series is extended with model forecasts"),
            integer("BackcastYears", "Years of Backcasts", 0, 0.0, 5.0, "X11: the series is extended with model backcasts"),
            flag("Multiplicative", "Multiplicative Filters", true, "X11Filters only (false = additive); otherwise the transformation decides"),
            choice("SubseriesStyle", "Seasonal Subseries Style", {"VerticalLines", "ConnectedScatterplots"}, ""),
            flag("Cumulative", "Cumulative Annual Subseries", false, "Plot the running sum within each year")
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Adjustment Diagnostics", OutputKind::Table, true, {}},
            {"coefficients", "regARIMA Coefficients", OutputKind::Table, true, {}},
            {"model_selection", "Automatic Model Selection", OutputKind::Table, false, {}},
            {"components", "Adjusted Series & Components", OutputKind::Table, true, {}},
            {"effects", "Calendar and Outlier Effects", OutputKind::Table, false, {}},
            {"seasonality", "Seasonality by Season", OutputKind::Table, true, {}},
            {"seasonality_tests", "Tests for Seasonality", OutputKind::Table, true, {}},
            {"quality", "Quality Statistics M1 to M11", OutputKind::Table, true, {}},
            {"component_models", "SEATS Component Models", OutputKind::Table, false, {}},
            {"sa_plot", "Original vs. Seasonally Adjusted & Trend", OutputKind::Plot, true, {}},
            {"trend_plot", "Trend-Cycle Plot", OutputKind::Plot, false, {}},
            {"seasonal_plot", "Seasonal Factors Over Time", OutputKind::Plot, true, {}},
            {"irregular_plot", "Irregular Component", OutputKind::Plot, false, {}},
            {"adjusted_plot", "Seasonally Adjusted Data", OutputKind::Plot, false, {}},
            {"seasonal_subseries", "Seasonal Subseries Plot", OutputKind::Plot, false, {}},
            {"annual_subseries", "Annual Subseries Plot", OutputKind::Plot, false, {}}
        };
    }

    std::vector<SaveItemSpec> save_items() const override {
        return {
            {"data", "Data", "X13_DATA", "Original series after replacement of missing values"},
            {"seasonally_adjusted", "Seasonally Adjusted", "X11_SA", "Final seasonally adjusted series"},
            {"seasonal_factor", "Seasonal Factor", "X11_SF", "Final seasonal factors"},
            {"trend", "Trend-Cycle", "X11_TREND", "Final trend-cycle"},
            {"irregular", "Irregular", "X11_IRREG", "Final irregular component"}
        };
    }

    st::core::Result<ProcedureOutput> run(const st::model::DataBook& databook, const ProcedureRequest& req,
                                          st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        auto sd = extract_series(databook, req, "Data");
        if (!sd) return sd.error();
        const auto divisor = optional_column(databook, req, "TradingDays");
        if (!divisor) return divisor.error();
        if (*divisor) {
            for (size_t i = 0; i < sd->rows.size(); ++i) {
                const size_t r = sd->rows[i];
                const double d = r < (*divisor)->size() ? (*divisor)->as_double(r) : kNaN;
                if (!st::core::is_finite_data(d) || !(d > 0.0)) {
                    return invalid_arg("Trading days adjustment, row " + std::to_string(r + 1) + ": a positive number is needed.");
                }
                sd->values[i] /= d;
                sd->observed[i] /= d;
            }
        }
        return req.option_str("Method", "SEATS") == "X11Filters" ? run_filters(*sd, req) : run_model(databook, *sd, req, job);
    }

private:
    static void save_components(ProcedureOutput& out, const SeriesData& sd, const std::vector<double>& sa, const std::vector<double>& sf,
                                const std::vector<double>& trend, const std::vector<double>& irregular) {
        std::vector<double> data(sd.n_sheet, kNaN);
        for (size_t i = 0; i < sd.rows.size(); ++i) data[sd.rows[i]] = sd.values[i];
        out.saveable_columns.push_back({"data", st::model::Column::make_numeric("X13_DATA", std::move(data))});
        out.saveable_columns.push_back({"seasonally_adjusted", sd.to_column("X11_SA", sa)});
        out.saveable_columns.push_back({"seasonal_factor", sd.to_column("X11_SF", sf)});
        out.saveable_columns.push_back({"trend", sd.to_column("X11_TREND", trend)});
        out.saveable_columns.push_back({"irregular", sd.to_column("X11_IRREG", irregular)});
    }

    st::core::Result<ProcedureOutput> run_model(const st::model::DataBook& databook, const SeriesData& sd, const ProcedureRequest& req,
                                                st::core::JobContext& job) const;
    st::core::Result<ProcedureOutput> run_filters(const SeriesData& sd, const ProcedureRequest& req) const;
};

st::core::Result<ProcedureOutput> X13ArimaSeatsProcedure::run_model(const st::model::DataBook& databook, const SeriesData& sd,
                                                                    const ProcedureRequest& req, st::core::JobContext& job) const {
    using x13::Transform;
    const bool seats = req.option_str("Method", "SEATS") == "SEATS";
    const int sp = req.option_int("SeasonLength", 12);
    const auto n_size = sd.values.size();
    if (sp != 12 && sp != 4) {
        return invalid_arg("X-13ARIMA-SEATS needs monthly (season length 12) or quarterly (4) data. Use Method = X11Filters for other season lengths.");
    }
    if (n_size > 780) return invalid_arg("X-13ARIMA-SEATS accepts at most 780 observations; the series has " + std::to_string(n_size) + ".");
    if (n_size < static_cast<size_t>(3 * sp)) {
        return st::core::make_error(st::core::ErrorCode::InsufficientData, "X-13ARIMA-SEATS needs at least three years of data.");
    }
    if (std::all_of(sd.values.begin(), sd.values.end(), [&](double v) { return v == sd.values[0]; })) {
        return invalid_arg("The series is constant, so there is nothing to adjust.");
    }

    // ---- Dates ------------------------------------------------------------------------------------
    x13::Series s;
    s.y = sd.values;
    s.sp = sp;
    s.year = 2001;
    s.period = req.option_int("StartPeriod", 1);
    if (s.period > sp) return invalid_arg("The starting quarter must be 1 to 4.");
    const auto index_col = optional_column(databook, req, "TimeIndices");
    if (!index_col) return index_col.error();
    int start_year = req.option_int("StartYear", 0);
    if (*index_col) {
        const auto start = start_from_indices(**index_col, sd, sp);
        if (!start) return start.error();
        start_year = start->year;
        s.period = start->period;
    }
    const bool dated = start_year > 0;
    if (dated) s.year = start_year;
    if (!*index_col) {  // the start date belongs to the first selected row, which may be blank
        int offset = s.period - 1;
        for (size_t i = 0; i < sd.rows.front(); ++i) offset += req.is_row_excluded(i) ? 0 : 1;
        s.year += offset / sp;
        s.period = offset % sp + 1;
    }

    // ---- Options ------------------------------------------------------------------------------------
    std::vector<std::string> warnings = sd.warnings, skipped, notes;
    x13::RegArimaOptions opt;
    const std::string transformation = req.option_str("Transformation", "Automatic");
    if (transformation != "Automatic") {
        opt.transform = transformation == "Logarithm"    ? Transform::Log
                        : transformation == "SquareRoot" ? Transform::SquareRoot
                        : transformation == "Inverse"    ? Transform::Inverse
                        : transformation == "Logistic"   ? Transform::Logistic
                                                         : Transform::None;
        const bool power = opt.transform != Transform::None;
        const bool usable = std::all_of(s.y.begin(), s.y.end(), [&](double v) {
            return opt.transform == Transform::SquareRoot ? v >= 0.0 : v > 0.0 && (opt.transform != Transform::Logistic || v < 1.0);
        });
        if (power && !usable) {
            return invalid_arg(transformation + " transformation: the data must be " +
                               (opt.transform == Transform::Logistic     ? "between 0 and 1."
                                : opt.transform == Transform::SquareRoot ? "0 or larger."
                                                                         : "positive."));
        }
    }
    const std::string trading = req.option_str("TradingDayAdjustment", "Automatic");
    const std::string holidays = req.option_str("MovableHolidays", "EasterTest");
    opt.trading_day = trading == "OneCoefficient"    ? x13::TradingDayChoice::OneCoefficient
                      : trading == "SixCoefficients" ? x13::TradingDayChoice::SixCoefficients
                      : trading == "None"            ? x13::TradingDayChoice::None
                                                     : x13::TradingDayChoice::Automatic;
    opt.easter = holidays == "DaysBeforeEaster" ? x13::EasterChoice::Window
                 : holidays == "None"           ? x13::EasterChoice::None
                                                : x13::EasterChoice::Automatic;
    opt.easter_window = req.option_int("EasterDays", 1);
    const int last_year = s.year_of(s.n() - 1);
    if (opt.trading_day != x13::TradingDayChoice::None && (!dated || s.year < 1776)) {
        const std::string why = dated ? "needs data from 1776 on" : "needs a start date (time indices or a starting year)";
        if (trading != "Automatic") return invalid_arg("The trading day adjustment " + why + ".");
        opt.trading_day = x13::TradingDayChoice::None;
        skipped.push_back("trading days");
        notes.push_back("The automatic trading day adjustment was skipped: it " + why + ".");
    }
    if (opt.easter != x13::EasterChoice::None && (!dated || s.year < 1901 || last_year > 2099)) {
        const std::string why = dated ? "needs data from 1901 to 2099" : "needs a start date (time indices or a starting year)";
        if (holidays != "EasterTest") return invalid_arg("The Easter adjustment " + why + ".");
        opt.easter = x13::EasterChoice::None;
        skipped.push_back("Easter");
        notes.push_back("The Easter test was skipped: it " + why + ".");
    }
    const std::string outliers = req.option_str("OutlierDetection", "Automatic");
    opt.ao = req.option_bool("DetectAO", true);
    opt.ls = req.option_bool("DetectLS", true);
    opt.tc = req.option_bool("DetectTC", false);
    opt.detect_outliers = outliers != "None" && (opt.ao || opt.ls || opt.tc);
    if (outliers == "UserSpecified") opt.critical_value = req.option_double("CriticalValue", 4.0);
    const bool user_model = req.option_str("ArimaModel", "Automatic") == "UserSpecified";
    if (user_model) {
        opt.order = x13::Order{req.option_int("ArimaP", 0),    req.option_int("ArimaD", 1),    req.option_int("ArimaQ", 1),
                               req.option_int("SeasonalP", 0), req.option_int("SeasonalD", 1), req.option_int("SeasonalQ", 1)};
        opt.order_constant = req.option_bool("IncludeConstant", false);
    }
    const double sigma_lower = req.option_double("SigmaLower", 1.5), sigma_upper = req.option_double("SigmaUpper", 2.5);
    if (!(sigma_lower < sigma_upper)) return invalid_arg("The lower sigma limit must be smaller than the upper one.");

    // ---- regARIMA ---------------------------------------------------------------------------------------
    const auto fit = x13::fit_regarima(s, opt, job);
    if (!fit) return fit.error();
    const x13::Model& m = fit->model;
    notes.insert(notes.end(), fit->notes.begin(), fit->notes.end());
    const int n = s.n();
    const bool log_scale = m.transform == Transform::Log, plain = m.transform == Transform::None;
    const int ahead = seats ? 0 : sp * req.option_int("ForecastYears", 1), back = seats ? 0 : sp * req.option_int("BackcastYears", 0);
    const x13::Extension ext = x13::extend(s, m, back, ahead);
    const auto g = [&](double z) { return x13::back_transformed(m.transform, z); };
    const auto at = [&](const std::vector<double>& v, size_t t) { return v[t + static_cast<size_t>(back)]; };

    // ---- Seasonal adjustment ------------------------------------------------------------------------------
    Decomposition d;
    for (auto* v : {&d.trend, &d.seasonal, &d.irregular, &d.adjusted, &d.calendar, &d.outliers}) v->assign(n_size, 0.0);
    bool ratio = log_scale;  // seasonal and irregular are factors
    std::optional<x13::SeatsResult> seats_fit;
    std::optional<x13::Model> replacement;  // used by SEATS when the selected model has no admissible decomposition
    std::optional<x13::X11Result> x11_fit;
    std::optional<x13::Quality> quality;
    if (seats) {
        if (user_model) {
            auto res = x13::run_seats(s, m);
            if (!res) return res.error();
            seats_fit = std::move(*res);
        } else {
            auto res = x13::run_seats_automatic(s, m, job);
            if (!res) return res.error();
            if (!res->tried.empty()) {
                replacement = res->model;
                std::string between;
                for (size_t i = 1; i < res->tried.size(); ++i) {
                    if (res->tried[i] != res->tried[i - 1]) between += (between.empty() ? "" : ", ") + res->tried[i].label();
                }
                warnings.push_back("The selected ARIMA model " + m.order.label() + " " +
                                   (std::isfinite(res->first_irregular) ? "has no admissible decomposition: the irregular component would have the variance " + fmt_num(res->first_irregular, 4)
                                                                        : std::string("has higher orders than SEATS accepts, (3 2 3)(1 1 1)")) +
                                   ". SEATS used the model " + replacement->order.label() +
                                   " instead, found with the rules of X-13ARIMA-SEATS" + (between.empty() ? "" : " after " + between) +
                                   ". The calendar and outlier effects and the diagnostics belong to the selected model.");
            }
            seats_fit = std::move(res->result);
        }
        const auto& f = *seats_fit;
        notes.insert(notes.end(), f.notes.begin(), f.notes.end());
        // Mean of the seasonal factors over full years and of the irregular factors: 1 (sigsub.f, bias = 1)
        double seasonal_mean = 0.0, irregular_mean = 0.0;
        const size_t full = n_size / static_cast<size_t>(sp) * static_cast<size_t>(sp);
        for (size_t t = 0; t < n_size; ++t) {
            if (t < full) seasonal_mean += std::exp(f.seasonal_est[t]) / static_cast<double>(full);
            irregular_mean += std::exp(f.irregular_est[t]) / static_cast<double>(n_size);
        }
        for (size_t t = 0; t < n_size; ++t) {
            const double additive = ext.ao[t] + ext.tc[t], level = ext.ls[t];
            if (log_scale) {
                d.seasonal[t] = std::exp(f.seasonal_est[t]) / seasonal_mean;
                d.trend[t] = std::exp(f.trend_est[t] + level) * seasonal_mean * irregular_mean;
                d.adjusted[t] = std::exp(ext.linear[t] + additive + level) / d.seasonal[t];
                d.irregular[t] = d.adjusted[t] / d.trend[t];
            } else {
                d.trend[t] = g(f.trend_est[t] + level);
                d.adjusted[t] = g(ext.linear[t] - f.seasonal_est[t] + additive + level);
                d.seasonal[t] = plain ? f.seasonal_est[t] : g(ext.linear[t] + additive + level) - d.adjusted[t];
                d.irregular[t] = d.adjusted[t] - d.trend[t];
            }
        }
        if (f.transitory.variance > 0.0) {
            notes.push_back("The model has a transitory component; it is part of the irregular component shown here. The Census program lists it separately.");
        }
        if (f.seasonal.variance <= 0.0) warnings.push_back("The ARIMA model " + (replacement ? *replacement : m).order.label() + " has no seasonal component, so nothing was adjusted for season.");
        if (!plain && !log_scale) {
            notes.push_back("The components were estimated on the transformed scale. In the original units the seasonality and the irregular are differences.");
        }
    } else {
        ratio = !plain;
        x13::X11Input in;
        in.sp = sp;
        in.first = back;
        in.last = back + n - 1;
        in.first_period = s.period;  // whole years of backcasts do not change it
        in.mode = ratio ? x13::X11Mode::Multiplicative : x13::X11Mode::Additive;
        const std::string henderson = req.option_str("HendersonLength", "Automatic"), filter = req.option_str("SeasonalFilter", "Automatic");
        in.henderson = henderson == "Automatic" ? 0 : std::stoi(henderson);
        in.seasonal_filter = filter == "Automatic" ? 0 : filter == "Stable" ? 99 : std::stoi(filter.substr(2));
        in.sigma_lower = sigma_lower;
        in.sigma_upper = sigma_upper;
        for (double z : ext.linear) in.y.push_back(g(z));
        auto res = x13::run_x11(in, job);
        if (!res) return res.error();
        x11_fit = std::move(*res);
        const auto& f = *x11_fit;
        x13::QualityInput q;
        q.sp = sp;
        q.mode = in.mode;
        const double unit = ratio ? 1.0 : 0.0;
        for (size_t t = 0; t < n_size; ++t) {
            const double lin = at(ext.linear, t), additive = at(ext.ao, t) + at(ext.tc, t), level = at(ext.ls, t);
            const double cal = at(ext.calendar, t) + at(ext.easter, t);
            const auto effect = [&](double e) { return e == 0.0 ? unit : ratio ? g(lin + e) / g(lin) : e; };
            const auto apply = [&](double v, double e) { return ratio ? v * e : v + e; };
            const double all = effect(additive + level);
            d.seasonal[t] = at(f.seasonal, t);
            d.adjusted[t] = apply(at(f.adjusted, t), all);
            d.trend[t] = apply(at(f.trend, t), effect(level));
            d.irregular[t] = ratio ? d.adjusted[t] / d.trend[t] : d.adjusted[t] - d.trend[t];
            q.original.push_back(s.y[t]);
            q.adjusted.push_back(d.adjusted[t]);
            q.trend.push_back(at(f.trend, t));
            q.irregular.push_back(at(f.irregular, t));
            q.seasonal.push_back(d.seasonal[t]);
            q.weights.push_back(at(f.weights, t));
            q.calendar.push_back(effect(cal) * (m.leap_prior ? at(ext.prior, t) : 1.0));
            q.prior.push_back(all);
            q.level.push_back(effect(level));
            q.additive.push_back(effect(additive));
        }
        const auto drop_empty = [&](std::vector<double>& v) {
            if (std::all_of(v.begin(), v.end(), [&](double e) { return e == unit; })) v.clear();
        };
        for (auto* v : {&q.calendar, &q.prior, &q.level, &q.additive}) drop_empty(*v);
        quality = x13::quality_statistics(q, f);
        if (!plain && !log_scale) {
            notes.push_back("The transformation was used for the model only; the X-11 adjustment is multiplicative, with the calendar and outlier effects removed first.");
        }
    }
    for (size_t t = 0; t < n_size; ++t) {
        const double lin = at(ext.linear, t), cal = at(ext.calendar, t) + at(ext.easter, t);
        const double outlier = at(ext.ao, t) + at(ext.tc, t) + at(ext.ls, t);
        const double with_calendar = g(lin + cal + outlier) * (m.leap_prior ? at(ext.prior, t) : 1.0);
        d.calendar[t] = ratio ? with_calendar / g(lin + outlier) : with_calendar - g(lin + outlier);
        d.outliers[t] = ratio ? g(lin + outlier) / g(lin) : g(lin + outlier) - g(lin);
        d.combined.push_back(ratio ? s.y[t] / d.adjusted[t] : s.y[t] - d.adjusted[t]);
        if (!std::isfinite(d.adjusted[t]) || !std::isfinite(d.trend[t])) {
            return st::core::make_error(st::core::ErrorCode::ConvergenceFailed,
                                        "The adjustment left the range of the " + transform_name(m.transform) + " transformation; use another one.");
        }
    }

    // ---- Diagnostics ----------------------------------------------------------------------------------------
    const int n_diff = m.order.d + m.order.sd;
    const double qs_original = x13::qs_statistic(s.y, sp, n_diff), qs_adjusted = x13::qs_statistic(d.adjusted, sp, n_diff);
    const auto chi2_p = [](double q) { return std::isnan(q) ? kNaN : st::math::chi2_sf(q, 2.0); };
    double shapiro = kNaN, shapiro_p = kNaN;
    const auto [lo, hi] = std::minmax_element(m.resid.begin(), m.resid.end());
    if (m.resid.size() >= 3 && *hi > *lo) {
        const auto w = st::math::shapiro_wilk_test(m.resid);
        shapiro = w.statistic;
        shapiro_p = w.p_value;
    }
    int n_outliers = 0;
    for (const auto& r : m.regs) n_outliers += r.kind == x13::RegKind::AO || r.kind == x13::RegKind::LS || r.kind == x13::RegKind::TC;

    ProcedureOutput out;
    out.procedure_id = "X13ARIMASEATS";
    out.warnings = warnings;
    const std::string method = seats ? "SEATS" : "X-11";
    std::string skipped_text;
    for (const auto& v : skipped) skipped_text += (skipped_text.empty() ? "" : ", ") + v;
    out.title = skipped.empty() ? "X-13ARIMA-SEATS Seasonal Adjustment (" + method + "): " + sd.name
                                : "Seasonal Adjustment by regARIMA and " + method + " (without " + skipped_text + "): " + sd.name;
    const auto sd_of = [](const std::vector<double>& v) { return st::math::compute_summary_stats(v).stddev; };
    auto& k = out.scalars;
    k["season_length"] = sp;
    k["sa_mean"] = st::math::compute_summary_stats(d.adjusted).mean;
    k["orig_std"] = sd_of(s.y);
    k["sa_std"] = sd_of(d.adjusted);
    k["n"] = n;
    k["log_likelihood"] = m.log_lik;
    k["aic"] = m.aic;
    k["aicc"] = m.aicc;
    k["bic"] = m.bic;
    k["hq"] = m.hq;
    k["residual_variance"] = m.var;
    k["critical_value"] = opt.detect_outliers ? fit->critical_value : kNaN;
    k["n_outliers"] = n_outliers;
    k["ljung_box"] = fit->ljung_box;
    k["ljung_box_p"] = fit->ljung_box_p;
    k["shapiro_w"] = shapiro;
    k["shapiro_p"] = shapiro_p;
    k["qs_original"] = qs_original;
    k["qs_adjusted"] = qs_adjusted;
    k["qs_adjusted_p"] = chi2_p(qs_adjusted);
    k["d"] = m.order.d;
    k["seasonal_d"] = m.order.sd;
    if (quality) {
        k["ic_ratio"] = quality->ic_ratio;
        k["q"] = quality->q;
        k["q_without_m2"] = quality->q_without_m2;
        for (size_t i = 0; i < quality->m.size(); ++i) k["m" + std::to_string(i + 1)] = quality->m[i];
    }
    if (seats_fit) {
        k["trend_variance"] = seats_fit->trend.variance;
        k["seasonal_variance"] = seats_fit->seasonal.variance;
        k["transitory_variance"] = seats_fit->transitory.variance;
        k["irregular_variance"] = seats_fit->irregular_variance;
    }
    out.analysis_summary = method + " adjustment after the regARIMA model " + m.order.label() + " (" + (user_model ? "entered" : "selected automatically") +
                           ", transformation: " + transform_name(m.transform) + ", " + std::to_string(n_outliers) + " outlier(s)). QS for seasonality left in the adjusted series: " +
                           fmt_num(qs_adjusted) + " (p = " + fmt_num(chi2_p(qs_adjusted)) + ").";
    if (quality) out.analysis_summary += " Quality statistic Q = " + fmt_num(quality->q, 3) + (std::isnan(quality->q) ? "." : quality->q < 1.0 ? " (accepted)." : " (not accepted).");
    if (qs_adjusted > 0.0 && chi2_p(qs_adjusted) < 0.01) out.warnings.push_back("Seasonality remains in the seasonally adjusted series (QS test).");

    std::vector<std::string> labels(n_size);
    for (int t = 0; t < n; ++t) {
        labels[static_cast<size_t>(t)] = dated ? std::to_string(s.period_of(t)) + "/" + std::to_string(s.year_of(t)) : std::to_string(t + 1);
    }

    // ---- Tables ------------------------------------------------------------------------------------------------
    if (req.output_enabled("summary")) {
        TableOutput t;
        t.key = "summary";
        t.title = "X-13ARIMA-SEATS Seasonal Adjustment Diagnostics";
        t.headers = {"Metric", "Value"};
        const auto row = [&](const char* name, CellValue v) { t.rows.push_back({cell_str(name), std::move(v)}); };
        row("Adjustment method", cell_str(method));
        row("ARIMA model", cell_str(m.order.label()));
        if (replacement) row("ARIMA model used by SEATS", cell_str(replacement->order.label()));
        row("Transformation", cell_str(transform_name(m.transform)));
        row("Mode", cell_str(ratio ? "Multiplicative" : "Additive"));
        row("Seasonal Period", cell_int(sp));
        row("Observations", cell_int(n));
        if (dated) row("Time span", cell_str(labels.front() + " to " + labels.back()));
        row("Outlier critical value", opt.detect_outliers ? cell_num(fit->critical_value) : cell_str("no detection"));
        row("Log likelihood", cell_num(m.log_lik));
        row("AIC", cell_num(m.aic));
        row("AICc", cell_num(m.aicc));
        row("BIC", cell_num(m.bic));
        row("Hannan-Quinn", cell_num(m.hq));
        if (std::isfinite(fit->aicc_none)) row("AICc without transformation (test)", cell_num(fit->aicc_none));
        if (std::isfinite(fit->aicc_log)) row("AICc with logarithms (test)", cell_num(fit->aicc_log));
        row("Residual variance", cell_num(m.var));
        row("QS, original series", cell_num(qs_original));
        row("QS, seasonally adjusted series", cell_num(qs_adjusted));
        row("p-value (no seasonality in final)", cell_num(chi2_p(qs_adjusted)));
        row("Box-Ljung (no autocorrelation)", cell_num(fit->ljung_box));
        row("Box-Ljung p-value", cell_num(fit->ljung_box_p));
        row("Shapiro-Wilk W (normality)", cell_num(shapiro));
        row("Shapiro-Wilk p-value", cell_num(shapiro_p));
        row("Original Std. Dev.", cell_num(k["orig_std"]));
        row("Seasonally Adjusted Std. Dev.", cell_num(k["sa_std"]));
        if (x11_fit) {
            row("Henderson Filter Length", cell_int(x11_fit->henderson));
            row("Seasonal filter", cell_str(x11_fit->seasonal_filter));
            row("I/C Ratio", cell_num(quality->ic_ratio));
            row("Moving seasonality ratio", cell_num(x11_fit->msr));
        }
        t.footnotes = notes;
        t.footnotes.push_back(
            "Computed by an independent implementation of the methods of the Census Bureau program, not by the program. For 15 monthly and "
            "quarterly reference series the same models were selected, and the default adjustments agreed with version 1.1 build 61 "
            "within a relative difference of 0.00006 (SEATS) and 0.00005 (X-11). For series of 5 to 10 years the selected model was the same in 110 "
            "of 119 cases.");
        if (!skipped.empty()) t.footnotes.push_back("Not an X-13ARIMA-SEATS adjustment: the step(s) for " + skipped_text + " were left out.");
        out.tables.push_back(std::move(t));
    }

    if (req.output_enabled("coefficients")) {
        TableOutput t;
        t.key = "coefficients";
        t.title = "regARIMA Coefficients";
        t.headers = {"Term", "Estimate", "Std. Error", "z value", "p-value"};
        const auto row = [&](std::string name, double b, double se) {
            const double z = se > 0.0 ? b / se : kNaN;
            t.rows.push_back({cell_str(std::move(name)), cell_num(b), cell_num(se), cell_num(z),
                              cell_num(std::isnan(z) ? kNaN : 2.0 * st::math::normal_sf(std::abs(z)))});
        };
        double days = 0.0, days_var = 0.0;
        size_t n_days = 0;
        for (size_t i = 0; i < m.regs.size(); ++i) {
            const bool outlier = m.regs[i].kind == x13::RegKind::AO || m.regs[i].kind == x13::RegKind::LS || m.regs[i].kind == x13::RegKind::TC;
            std::string name = regressor_name(s, m.regs[i]);
            if (outlier && !dated) name = name.substr(0, 2) + " at " + std::to_string(m.regs[i].arg + 1);
            row(std::move(name), m.beta[i], m.beta_se[i]);
            if (m.regs[i].kind != x13::RegKind::TradingDay) continue;
            days -= m.beta[i];
            ++n_days;
            for (size_t j = 0; j < m.regs.size(); ++j) {
                if (m.regs[j].kind == x13::RegKind::TradingDay) days_var += m.beta_cov(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
            }
        }
        if (n_days > 0) row("Sun (derived)", days, std::sqrt(days_var));
        const auto arma_rows = [&](const x13::Model& model, const std::string& prefix) {
            const x13::Order& o = model.order;
            size_t i = 0;
            const auto arma = [&](const char* name, int count, int step) {
                for (int j = 1; j <= count; ++j, ++i) row(prefix + name + std::to_string(j * step), model.arma[i], i < model.arma_se.size() ? model.arma_se[i] : kNaN);
            };
            arma("AR-Nonseasonal-", o.p, 1);
            arma("AR-Seasonal-", o.sp, sp);
            arma("MA-Nonseasonal-", o.q, 1);
            arma("MA-Seasonal-", o.sq, sp);
        };
        arma_rows(m, "");
        if (replacement) {
            arma_rows(*replacement, "SEATS: ");
            t.footnotes.push_back("SEATS: parameters of the model " + replacement->order.label() + ", estimated from the series without the regression effects.");
        }
        t.footnotes.push_back("The effects refer to the transformed series. Moving average signs: (1 - theta B).");
        if (m.leap_prior) t.footnotes.push_back(std::string("The length of ") + (sp == 4 ? "the first quarter" : "February") +
                                                    " was divided out before the " + (log_scale ? "logarithm" : "transformation") + ", so there is no leap year term.");
        out.tables.push_back(std::move(t));
    }

    if (req.output_enabled("model_selection", false) && !fit->best_five.empty()) {
        TableOutput t;
        t.key = "model_selection";
        t.title = "Best Models of the Automatic Search";
        t.headers = {"Model", "BIC2"};
        for (const auto& [order, bic2] : fit->best_five) t.rows.push_back({cell_str(order.label()), cell_num(bic2)});
        t.footnotes.push_back("BIC per observation. The final model also depends on the later checks for unit roots, outliers and insignificant terms.");
        out.tables.push_back(std::move(t));
    }

    if (req.output_enabled("components")) {
        TableOutput t;
        t.key = "components";
        t.title = "Original, Seasonal Factor, Seasonally Adjusted & Trend";
        t.headers = {"Period", "Original", "Seasonal Factor", "Seasonally Adjusted", "Trend-Cycle", "Irregular"};
        for (size_t i = 0; i < n_size; ++i) {
            t.rows.push_back({dated ? cell_str(labels[i]) : cell_int(static_cast<int64_t>(i + 1)), cell_num(s.y[i]), cell_num(d.seasonal[i]),
                              cell_num(d.adjusted[i]), cell_num(d.trend[i]), cell_num(d.irregular[i])});
        }
        t.footnotes.push_back(ratio ? "Seasonally adjusted = trend-cycle x irregular. Calendar effects are removed from the adjusted series; "
                                      "level shifts belong to the trend-cycle, other outliers to the irregular."
                                    : "Seasonally adjusted = trend-cycle + irregular. Calendar effects are removed from the adjusted series; "
                                      "level shifts belong to the trend-cycle, other outliers to the irregular.");
        out.tables.push_back(std::move(t));
    }

    if (req.output_enabled("effects", false)) {
        TableOutput t;
        t.key = "effects";
        t.title = ratio ? "Calendar, Outlier and Combined Adjustment Factors" : "Calendar, Outlier and Combined Adjustment Effects";
        t.headers = {"Period", "Calendar", "Outliers", "Combined Adjustment"};
        for (size_t i = 0; i < n_size; ++i) t.rows.push_back({cell_str(labels[i]), cell_num(d.calendar[i]), cell_num(d.outliers[i]), cell_num(d.combined[i])});
        t.footnotes.push_back("The combined adjustment holds the seasonal and calendar effects. Outlier effects stay in the adjusted series.");
        out.tables.push_back(std::move(t));
    }

    if (req.output_enabled("seasonality")) {
        TableOutput t;
        t.key = "seasonality";
        t.title = "Average Seasonal Effect";
        t.headers = {"Season", "Index"};
        for (int j = 1; j <= sp; ++j) {
            double sum = 0.0;
            int count = 0;
            for (int i = 0; i < n; ++i) {
                if (s.period_of(i) != j) continue;
                sum += d.seasonal[static_cast<size_t>(i)];
                ++count;
            }
            t.rows.push_back({cell_int(j), cell_num(sum / count)});
        }
        t.footnotes.push_back(ratio ? "Factors: 1 is an average season." : "Differences from an average season, in the units of the data.");
        out.tables.push_back(std::move(t));
    }

    if (x11_fit && req.output_enabled("seasonality_tests")) {
        const auto& x = x11_fit->tests;
        TableOutput t;
        t.key = "seasonality_tests";
        t.title = "Tests for Seasonality";
        t.headers = {"Test", "Statistic", "p-value"};
        t.rows = {{cell_str("Stable seasonality, original series (table B1, F)"), cell_num(x.f_b1), cell_num(x.p_b1)},
                  {cell_str("Stable seasonality, SI values (table D8, F)"), cell_num(x.f_stable), cell_num(x.p_stable)},
                  {cell_str("Kruskal-Wallis, SI values (chi-squared)"), cell_num(x.kruskal_wallis), cell_num(x.p_kw)},
                  {cell_str("Moving seasonality (F)"), cell_num(x.f_moving), cell_num(x.p_moving)}};
        if (x.combined < 0) t.footnotes.push_back("Combined test: could not be computed.");
        else t.footnotes.push_back(std::string("Combined test: identifiable seasonality is ") +
                              (x.combined == 0 ? "present." : x.combined == 1 ? "probably not present." : "not present."));
        out.tables.push_back(std::move(t));
    }

    if (quality && req.output_enabled("quality")) {
        static constexpr const char* kMeaning[] = {
            "Contribution of the irregular over three months",
            "Contribution of the irregular to the stationary part of the variance",
            "Change of the irregular against the change of the trend-cycle",
            "Autocorrelation of the irregular (average duration of run)",
            "Months until the trend-cycle dominates the irregular",
            "Change of the irregular against the change of the seasonal",
            "Moving against stable seasonality",
            "Fluctuations of the seasonal, whole series",
            "Linear movement of the seasonal, whole series",
            "Fluctuations of the seasonal, recent years",
            "Linear movement of the seasonal, recent years"};
        TableOutput t;
        t.key = "quality";
        t.title = "Quality Control Statistics";
        t.headers = {"Statistic", "Value", "Measures"};
        for (size_t i = 0; i < quality->m.size(); ++i) t.rows.push_back({cell_str("M" + std::to_string(i + 1)), cell_num(quality->m[i]), cell_str(kMeaning[i])});
        t.rows.push_back({cell_str("Q"), cell_num(quality->q), cell_str("Weighted average of M1 to M11")});
        t.rows.push_back({cell_str("Q (without M2)"), cell_num(quality->q_without_m2), cell_str("")});
        t.footnotes.push_back("Values run from 0 to 3; values above 1 are a sign of trouble. " + std::to_string(quality->n_failed) + " of the M statistics failed.");
        out.tables.push_back(std::move(t));
    }

    if (seats_fit && req.output_enabled("component_models", false)) {
        const auto& f = *seats_fit;
        TableOutput t;
        t.key = "component_models";
        t.title = "Models for the Components";
        t.headers = {"Component", "Innovation Variance", "AR Polynomial in B", "MA Polynomial in B"};
        const auto row = [&](const char* name, const x13::Component& c) {
            if (c.variance > 0.0) t.rows.push_back({cell_str(name), cell_num(c.variance), cell_str(poly_text(c.ar)), cell_str(poly_text(c.ma))});
        };
        row("Trend-cycle", f.trend);
        row("Seasonal", f.seasonal);
        row("Transitory", f.transitory);
        t.rows.push_back({cell_str("Irregular"), cell_num(f.irregular_variance), cell_str("1.0000"), cell_str("1.0000")});
        row("Seasonally adjusted", f.adjusted);
        t.footnotes.push_back("Canonical decomposition; variances in units of the residual variance of the ARIMA model.");
        out.tables.push_back(std::move(t));
    }

    // ---- Plots -----------------------------------------------------------------------------------------------------
    std::vector<double> x(n_size);
    for (size_t i = 0; i < n_size; ++i) x[i] = dated ? s.year + (s.period - 1 + static_cast<double>(i)) / sp : static_cast<double>(i + 1);
    const std::string factor_label = ratio ? "Seasonal Factor" : "Seasonal Effect";
    const double base = ratio ? 1.0 : 0.0;
    if (req.output_enabled("sa_plot")) {
        PlotSpec p = line_plot("sa_plot", "Original vs. Seasonally Adjusted & Trend-Cycle", sd.name);
        p.series = {line_series("Original", x, s.y, "#94A3B8"), line_series("Seasonally Adjusted", x, d.adjusted, "#2563EB"),
                    line_series("Trend-Cycle", x, d.trend, "#DC2626")};
        out.plots.push_back(std::move(p));
    }
    if (req.output_enabled("trend_plot", false)) {
        PlotSpec p = line_plot("trend_plot", "Trend-Cycle Component Plot", sd.name);
        PlotSeries data = line_series("Data", x, s.y, "#94A3B8", true);
        data.show_line = false;
        p.series = {std::move(data), line_series("Trend-Cycle", x, d.trend, "#DC2626")};
        out.plots.push_back(std::move(p));
    }
    if (req.output_enabled("seasonal_plot")) {
        PlotSpec p = line_plot("seasonal_plot", "Estimated Seasonal Factors", factor_label);
        p.series = {line_series(factor_label, x, d.seasonal, "#16A34A", n <= 80)};
        p.ref_lines.push_back({true, base, "Baseline", "#64748B", "dash"});
        out.plots.push_back(std::move(p));
    }
    if (req.output_enabled("irregular_plot", false)) {
        PlotSpec p = line_plot("irregular_plot", "Irregular Component Plot", "Irregular");
        p.series = {line_series("Irregular", x, d.irregular, "#7C3AED", true)};
        p.ref_lines.push_back({true, base, "Baseline", "#64748B", "dash"});
        out.plots.push_back(std::move(p));
    }
    if (req.output_enabled("adjusted_plot", false)) {
        PlotSpec p = line_plot("adjusted_plot", "Seasonally Adjusted Data Plot", "Seasonally Adjusted");
        p.series = {line_series("Seasonally Adjusted", x, d.adjusted, "#2563EB", true)};
        out.plots.push_back(std::move(p));
    }
    if (req.output_enabled("seasonal_subseries", false)) {
        // The values of a season stand side by side around the number of the season.
        const bool connected = req.option_str("SubseriesStyle", "VerticalLines") == "ConnectedScatterplots";
        PlotSpec p = line_plot("seasonal_subseries", "Seasonal Subseries Plot", sd.name);
        p.x_label = "Season";
        const int cycles = s.year_of(n - 1) - s.year + 1;
        PlotSeries values = line_series("Data", {}, {}, "#2563EB", true), lines = line_series("Distance from the average", {}, {}, "#94A3B8"),
                   averages = line_series("Season average", {}, {}, "#DC2626");
        const auto gap = [](PlotSeries& series) {  // a missing value interrupts the line
            series.x.push_back(kNaN);
            series.y.push_back(kNaN);
        };
        for (int j = 1; j <= sp; ++j) {
            double sum = 0.0;
            std::vector<double> px, py;
            for (int i = 0; i < n; ++i) {
                if (s.period_of(i) != j) continue;
                px.push_back(j - 0.4 + 0.8 * (s.year_of(i) - s.year + 0.5) / cycles);
                py.push_back(s.y[static_cast<size_t>(i)]);
                sum += py.back();
            }
            const double mean = sum / static_cast<double>(py.size());
            for (size_t i = 0; i < px.size(); ++i) {
                values.x.push_back(px[i]);
                values.y.push_back(py[i]);
                lines.x.insert(lines.x.end(), {px[i], px[i]});
                lines.y.insert(lines.y.end(), {mean, py[i]});
                gap(lines);
            }
            gap(values);
            averages.x.insert(averages.x.end(), {j - 0.4, j + 0.4});
            averages.y.insert(averages.y.end(), {mean, mean});
            gap(averages);
        }
        values.show_line = connected;
        if (!connected) p.series.push_back(std::move(lines));
        p.series.push_back(std::move(values));
        p.series.push_back(std::move(averages));
        out.plots.push_back(std::move(p));
    }
    if (req.output_enabled("annual_subseries", false)) {
        const bool cumulative = req.option_bool("Cumulative", false);
        static constexpr const char* kColors[] = {"#2563EB", "#DC2626", "#16A34A", "#F59E0B", "#7C3AED", "#0891B2", "#DB2777", "#65A30D"};
        PlotSpec p = line_plot("annual_subseries", cumulative ? "Annual Subseries Plot (cumulative)" : "Annual Subseries Plot", sd.name);
        p.x_label = "Season";
        double total = 0.0;
        for (int i = 0; i < n; ++i) {
            const int cycle = s.year_of(i) - s.year;
            if (p.series.size() <= static_cast<size_t>(cycle)) {
                p.series.push_back(line_series(dated ? std::to_string(s.year_of(i)) : "Cycle " + std::to_string(cycle + 1), {}, {},
                                               kColors[static_cast<size_t>(cycle) % std::size(kColors)], true));
                total = 0.0;
            }
            const double v = s.y[static_cast<size_t>(i)];
            total += v;
            p.series.back().x.push_back(s.period_of(i));
            p.series.back().y.push_back(cumulative ? total : v);
        }
        out.plots.push_back(std::move(p));
    }
    save_components(out, sd, d.adjusted, d.seasonal, d.trend, d.irregular);
    return out;
}

// The moving averages of X-11 alone: no model, no calendar effects, no extreme values.
st::core::Result<ProcedureOutput> X13ArimaSeatsProcedure::run_filters(const SeriesData& sd, const ProcedureRequest& req) const {
    const std::string& col_name = sd.name;
    const std::vector<double>& y = sd.values;
    const int s_len = std::max(2, req.option_int("SeasonLength", 12));
    if (y.size() < static_cast<size_t>(2 * s_len)) {
        return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                    "X13ARIMASEATS requires at least 2 * SeasonLength observations");
    }
    bool mult = req.option_bool("Multiplicative", true);
    std::vector<std::string> warnings = sd.warnings;
    if (mult && !std::all_of(y.begin(), y.end(), [](double v) { return v > 0.0; })) {
        mult = false;
        warnings.push_back("The series contains zero or negative values, so the additive adjustment was used.");
    }
    const std::string henderson = req.option_str("HendersonLength", "Automatic");
    if (henderson != "Automatic" && henderson != "9" && henderson != "13") {
        return invalid_arg("The X11Filters method has Henderson filters of length 9 and 13 only.");
    }
    const int h_len = (henderson == "9") ? 9 : 13;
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
    save_components(out, sd, sa_final, sf_final, trend_final, irregular);
    return out;
}

}  // namespace

void register_forecast_life_x13(st::engine::ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<X13ArimaSeatsProcedure>());
}

}  // namespace st::proc::fl_detail
