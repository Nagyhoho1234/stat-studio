#pragma once
// =============================================================================
//  forecast_life_common.hpp — shared helpers for proc_forecast_life
// =============================================================================

#include "st/core/job.hpp"
#include "st/core/types.hpp"
#include "st/engine/output.hpp"
#include "st/engine/procedure.hpp"
#include "st/engine/registry.hpp"
#include "st/math/descriptive.hpp"
#include "st/math/distributions.hpp"
#include "st/math/linalg.hpp"
#include "st/math/nonparametric.hpp"
#include "st/math/optimize.hpp"
#include "st/math/rng.hpp"
#include "st/math/timeseries.hpp"
#include "st/model/column.hpp"
#include "st/model/datasheet.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace st::proc::fl_detail {

// Registration functions implemented in each module translation unit.
void register_forecast_life_ts(st::engine::ProcedureRegistry& registry);
void register_forecast_life_life(st::engine::ProcedureRegistry& registry);
void register_forecast_life_lifereg(st::engine::ProcedureRegistry& registry);
void register_forecast_life_kriging(st::engine::ProcedureRegistry& registry);
void register_forecast_life_x13(st::engine::ProcedureRegistry& registry);
void register_forecast_life_rel(st::engine::ProcedureRegistry& registry);
void register_forecast_life_sim(st::engine::ProcedureRegistry& registry);

inline constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

[[nodiscard]] inline std::string to_lower_copy(std::string_view s) {
    std::string out(s);
    std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return out;
}

[[nodiscard]] inline std::string trim_copy(std::string_view s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return std::string(s.substr(b, e - b));
}

[[nodiscard]] inline std::string fmt_num(double v, int prec = 4) {
    if (std::isnan(v)) return "n/a";
    if (std::isinf(v)) return v > 0.0 ? "infinite" : "-infinite";
    std::ostringstream oss;
    oss << std::setprecision(prec) << v;
    return oss.str();
}

[[nodiscard]] inline st::engine::CellValue cell_num(double v) {
    if (!std::isfinite(v)) return std::monostate{};
    return v;
}

[[nodiscard]] inline st::engine::CellValue cell_int(int64_t v) {
    return v;
}

[[nodiscard]] inline st::engine::CellValue cell_str(std::string v) {
    return v;
}

[[nodiscard]] inline double get_confidence_pct(const st::engine::ProcedureRequest& req,
                                               double fallback = 95.0) {
    double conf = req.option_double("Confidence", fallback);
    if (conf <= 0.0) conf = fallback;
    if (conf < 1.0) conf *= 100.0;  // accept either 0.95 or 95
    return std::clamp(conf, 50.0, 99.999);
}

[[nodiscard]] inline st::core::Error invalid_arg(std::string msg) {
    return st::core::make_error(st::core::ErrorCode::InvalidArgument, std::move(msg));
}

// Numbers separated by commas, semicolons or blanks. Anything that is not a number is an error.
[[nodiscard]] inline st::core::Result<std::vector<double>> parse_numbers(std::string_view raw,
                                                                         const std::string& label) {
    std::vector<double> vals;
    size_t i = 0;
    const auto is_sep = [](char c) {
        return std::isspace(static_cast<unsigned char>(c)) || c == ',' || c == ';';
    };
    while (i < raw.size()) {
        if (is_sep(raw[i])) {
            ++i;
            continue;
        }
        size_t j = i;
        while (j < raw.size() && !is_sep(raw[j])) ++j;
        const std::string token(raw.substr(i, j - i));
        double v = kNaN;
        size_t used = 0;
        try {
            v = std::stod(token, &used);
        } catch (const std::exception&) {
            used = 0;
        }
        if (used != token.size() || !std::isfinite(v)) {
            return invalid_arg(label + ": '" + token + "' is not a number.");
        }
        vals.push_back(v);
        i = j;
    }
    return vals;
}

[[nodiscard]] inline std::vector<double> extract_numeric_col(
    const st::model::Column& col,
    const st::engine::ProcedureRequest& req,
    std::vector<size_t>* out_rows = nullptr) {
    std::vector<double> vals;
    const size_t n = col.size();
    vals.reserve(n);
    if (out_rows) out_rows->reserve(n);
    for (size_t r = 0; r < n; ++r) {
        if (req.is_row_excluded(r)) continue;
        const double v = col.as_double(r);
        if (st::core::is_finite_data(v)) {
            vals.push_back(v);
            if (out_rows) out_rows->push_back(r);
        }
    }
    return vals;
}

// Column of an optional input: nullptr when the input is empty, an error when it names nothing.
[[nodiscard]] inline st::core::Result<const st::model::Column*> optional_column(
    const st::model::DataBook& db, const st::engine::ProcedureRequest& req, const std::string& key) {
    const std::string name = req.input_str(key);
    if (name.empty()) return static_cast<const st::model::Column*>(nullptr);
    const auto* col = db.resolve_column(name);
    if (!col) return invalid_arg(key + " column not found: " + name);
    return col;
}

[[nodiscard]] inline st::core::Result<const st::model::Column*> required_column(
    const st::model::DataBook& db, const st::engine::ProcedureRequest& req, const std::string& key) {
    if (req.input_str(key).empty()) return invalid_arg("Missing required input column: " + key);
    return optional_column(db, req, key);
}

// Ordered series. Blank cells inside the series are filled by linear interpolation so that later
// values keep their place in time; blanks at the ends are cut off. Excluded rows are left out.
struct SeriesData {
    std::string name;
    std::vector<double> values;    // with interpolated values
    std::vector<double> observed;  // missing (NaN) where a value was interpolated
    std::vector<size_t> rows;      // sheet row of each value
    size_t n_sheet{0};
    std::vector<std::string> warnings;

    // One value per sheet row; excluded and blank rows stay missing.
    [[nodiscard]] st::model::Column to_column(const std::string& col_name, const std::vector<double>& v,
                                              const std::string& comment = {}) const {
        std::vector<double> full(n_sheet, kNaN);
        for (size_t i = 0; i < rows.size() && i < v.size(); ++i) {
            if (std::isfinite(observed[i])) full[rows[i]] = v[i];
        }
        return st::model::Column::make_numeric(col_name, std::move(full), comment);
    }
};

[[nodiscard]] inline st::core::Result<SeriesData> extract_series(
    const st::model::DataBook& db,
    const st::engine::ProcedureRequest& req,
    const std::string& key) {
    const auto col_res = required_column(db, req, key);
    if (!col_res) return col_res.error();
    const st::model::Column& col = **col_res;
    SeriesData sd;
    sd.name = col.name;
    sd.n_sheet = col.size();
    for (size_t r = 0; r < col.size(); ++r) {
        if (req.is_row_excluded(r)) continue;
        const double v = col.as_double(r);
        const bool ok = st::core::is_finite_data(v);
        if (!ok && sd.observed.empty()) continue;
        sd.observed.push_back(ok ? v : kNaN);
        sd.rows.push_back(r);
    }
    while (!sd.observed.empty() && std::isnan(sd.observed.back())) {
        sd.observed.pop_back();
        sd.rows.pop_back();
    }
    sd.values = sd.observed;
    size_t n_filled = 0;
    size_t last = 0;  // last observed position
    for (size_t i = 1; i < sd.values.size(); ++i) {
        if (std::isnan(sd.observed[i])) continue;
        for (size_t j = last + 1; j < i; ++j) {
            const double w = static_cast<double>(j - last) / static_cast<double>(i - last);
            sd.values[j] = sd.observed[last] + w * (sd.observed[i] - sd.observed[last]);
            ++n_filled;
        }
        last = i;
    }
    if (n_filled > 0) {
        sd.warnings.push_back(std::to_string(n_filled) + " missing value(s) inside the series '" + sd.name +
                              "' were replaced by linear interpolation.");
    }
    return sd;
}

// ---- Censoring codes --------------------------------------------------------

[[nodiscard]] inline st::engine::OptionSpec censor_coding_option() {
    return {"CensorCoding", "Censoring codes", st::engine::OptionKind::Enum, "Spec", 0.0, 0.0, false,
            {"Spec", "EventIs1"},
            "Spec: 0 = failure, 1 = censored. EventIs1: 1 = failure, 0 = censored"};
}

[[nodiscard]] inline bool event_is_one(const st::engine::ProcedureRequest& req) {
    return to_lower_copy(req.option_str("CensorCoding", "Spec")) == "eventis1";
}

[[nodiscard]] inline std::string censor_coding_note(const st::engine::ProcedureRequest& req) {
    return event_is_one(req) ? "Censoring codes: 1 = failure, 0 = censored."
                             : "Censoring codes: 0 = failure, 1 = censored.";
}

// 1 = failure, 0 = right-censored, -1 = missing code. Words have a fixed meaning; numbers and
// yes/no answers follow the CensorCoding option.
[[nodiscard]] inline st::core::Result<int> parse_event_flag(const st::model::Column& col, size_t row,
                                                            bool one_is_event) {
    if (row >= col.size() || col.is_missing(row)) return -1;
    std::string s;
    double v = kNaN;
    if (col.type == st::model::ColumnType::Text) {
        s = to_lower_copy(trim_copy(col.text[row]));
        if (s.empty()) return -1;
        for (const char* w : {"c", "cens", "censored", "r", "right", "s", "suspended", "withdrawn"}) {
            if (s == w) return 0;
        }
        for (const char* w : {"f", "fail", "failed", "failure", "e", "event", "d", "dead", "death"}) {
            if (s == w) return 1;
        }
        if (s == "1" || s == "1.0" || s == "true" || s == "yes") v = 1.0;
        if (s == "0" || s == "0.0" || s == "false" || s == "no") v = 0.0;
    } else {
        v = col.as_double(row);
        if (std::isnan(v)) return -1;
        s = fmt_num(v);
    }
    if (v == 1.0) return one_is_event ? 1 : 0;
    if (v == 0.0) return one_is_event ? 0 : 1;
    return invalid_arg("Censoring column '" + col.name + "', row " + std::to_string(row + 1) + ": '" + s +
                       "' is not a valid code. Use 0 and 1; left-censored data are not supported here.");
}

struct ForecastMetrics {
    double mse{kNaN};
    double rmse{kNaN};
    double mae{kNaN};
    double mape{kNaN};
    double me{kNaN};
    double mpe{kNaN};
    size_t count{0};
};

[[nodiscard]] inline ForecastMetrics compute_forecast_metrics(
    const std::vector<double>& actual,
    const std::vector<double>& fitted) {
    ForecastMetrics m;
    const size_t n = std::min(actual.size(), fitted.size());
    double sum_e = 0.0;
    double sum_e2 = 0.0;
    double sum_ae = 0.0;
    double sum_ape = 0.0;
    double sum_pe = 0.0;
    size_t cnt_pct = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(actual[i]) || !std::isfinite(fitted[i])) continue;
        const double e = actual[i] - fitted[i];
        sum_e += e;
        sum_e2 += e * e;
        sum_ae += std::abs(e);
        if (std::abs(actual[i]) > 1e-12) {
            const double pe = 100.0 * e / actual[i];
            sum_pe += pe;
            sum_ape += std::abs(pe);
            ++cnt_pct;
        }
        ++m.count;
    }
    if (m.count > 0) {
        const double dn = static_cast<double>(m.count);
        m.me = sum_e / dn;
        m.mse = sum_e2 / dn;
        m.rmse = std::sqrt(m.mse);
        m.mae = sum_ae / dn;
    }
    if (cnt_pct > 0) {
        const double dp = static_cast<double>(cnt_pct);
        m.mpe = sum_pe / dp;
        m.mape = sum_ape / dp;
    }
    return m;
}

// Sequence helper: 1, 2, ..., n
[[nodiscard]] inline std::vector<double> index_seq(size_t n, double start = 1.0, double step = 1.0) {
    std::vector<double> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = start + step * static_cast<double>(i);
    }
    return v;
}

// p-value of F = (ss_num/df_num) / (sse/df_err). Sums of squares below `floor` count as zero:
// zero error with a real effect gives p = 0, and a test that does not exist gives NaN.
[[nodiscard]] inline double f_test_p(double ss_num, double df_num, double sse, double df_err, double floor) {
    if (!(df_num > 0.0) || !(df_err > 0.0)) return kNaN;
    ss_num = std::max(0.0, ss_num);
    if (sse <= floor) return ss_num > floor ? 0.0 : kNaN;
    return st::math::f_sf((ss_num / df_num) / (sse / df_err), df_num, df_err);
}

// Extract numeric columns with strict row alignment (drop row if any required column is missing or excluded).
[[nodiscard]] inline bool extract_aligned_columns(
    const std::vector<const st::model::Column*>& cols,
    const st::engine::ProcedureRequest& req,
    std::vector<std::vector<double>>& out_cols,
    std::vector<size_t>* out_rows = nullptr) {
    out_cols.assign(cols.size(), {});
    if (cols.empty()) return false;
    size_t max_n = 0;
    for (const auto* c : cols) {
        if (!c) return false;
        max_n = std::max(max_n, c->size());
    }
    if (out_rows) out_rows->clear();
    for (size_t r = 0; r < max_n; ++r) {
        if (req.is_row_excluded(r)) continue;
        bool ok = true;
        for (const auto* c : cols) {
            if (r >= c->size() || !st::core::is_finite_data(c->as_double(r))) {
                ok = false;
                break;
            }
        }
        if (!ok) continue;
        for (size_t j = 0; j < cols.size(); ++j) {
            out_cols[j].push_back(cols[j]->as_double(r));
        }
        if (out_rows) out_rows->push_back(r);
    }
    return !out_cols[0].empty();
}

}  // namespace st::proc::fl_detail
