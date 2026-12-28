#pragma once
// =============================================================================
//  forecast_life_common.hpp — shared helpers for proc_forecast_life
// =============================================================================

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
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace st::proc::fl_detail {

// Registration functions implemented in each module translation unit.
void register_forecast_life_ts(st::engine::ProcedureRegistry& registry);
void register_forecast_life_life(st::engine::ProcedureRegistry& registry);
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
    if (!std::isfinite(v)) return "NaN";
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
    return std::move(v);
}

[[nodiscard]] inline double get_confidence_pct(const st::engine::ProcedureRequest& req,
                                               double fallback = 95.0) {
    double conf = req.option_double("Confidence", fallback);
    if (conf <= 0.0) conf = fallback;
    if (conf < 1.0) conf *= 100.0;  // accept either 0.95 or 95
    return std::clamp(conf, 50.0, 99.999);
}

[[nodiscard]] inline std::vector<double> parse_double_list(std::string_view raw) {
    std::vector<double> vals;
    size_t i = 0;
    while (i < raw.size()) {
        while (i < raw.size() &&
               (std::isspace(static_cast<unsigned char>(raw[i])) || raw[i] == ',' || raw[i] == ';')) {
            ++i;
        }
        if (i >= raw.size()) break;
        size_t j = i;
        while (j < raw.size() && !std::isspace(static_cast<unsigned char>(raw[j])) &&
               raw[j] != ',' && raw[j] != ';') {
            ++j;
        }
        const std::string token(raw.substr(i, j - i));
        try {
            size_t consumed = 0;
            const double v = std::stod(token, &consumed);
            if (consumed > 0 && std::isfinite(v)) {
                vals.push_back(v);
            }
        } catch (...) {
            // Skip malformed tokens gracefully.
        }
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

// Extract ordered numeric series keeping row alignment (missing -> NaN) if preserve_gaps is true.
[[nodiscard]] inline std::vector<double> extract_series(
    const st::model::DataBook& db,
    const st::engine::ProcedureRequest& req,
    const std::string& key,
    std::string* out_name = nullptr) {
    const std::string col_name = req.input_str(key);
    if (col_name.empty()) return {};
    const auto* col = db.resolve_column(col_name);
    if (!col) return {};
    if (out_name) *out_name = col->name;
    return extract_numeric_col(*col, req);
}

// Parse censoring indicator: 1/true/"F"/"Fail"/"Failure"/"Event"/"1" => event (1),
// 0/false/"C"/"Cens"/"Censored"/"R"/"Right"/"0" => right-censored (0).
[[nodiscard]] inline int parse_event_flag(const st::model::Column& col, size_t row) {
    if (col.is_missing(row)) return 1;
    if (col.type == st::model::ColumnType::Text) {
        const std::string s = to_lower_copy(trim_copy(col.text[row]));
        if (s.empty()) return 1;
        if (s == "0" || s == "c" || s == "cens" || s == "censored" || s == "r" ||
            s == "right" || s == "false" || s == "no" || s == "suspended" || s == "s") {
            return 0;
        }
        return 1;
    }
    const double v = col.as_double(row);
    if (!std::isfinite(v)) return 1;
    return (v != 0.0) ? 1 : 0;
}

struct ForecastMetrics {
    double mse{0.0};
    double rmse{0.0};
    double mae{0.0};
    double mape{0.0};
    double me{0.0};
    double mpe{0.0};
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

// Numerical inverse Hessian via central finite differences for MLE standard errors.
template <typename Func>
[[nodiscard]] inline Eigen::MatrixXd numerical_hessian(Func&& f,
                                                       const std::vector<double>& x,
                                                       double rel_step = 1e-4) {
    const int k = static_cast<int>(x.size());
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(k, k);
    std::vector<double> h(static_cast<size_t>(k), rel_step);
    for (int i = 0; i < k; ++i) {
        h[static_cast<size_t>(i)] = rel_step * std::max(1.0, std::abs(x[static_cast<size_t>(i)]));
    }
    const double f0 = f(x);
    for (int i = 0; i < k; ++i) {
        const auto si = static_cast<size_t>(i);
        std::vector<double> xp = x;
        std::vector<double> xm = x;
        xp[si] += h[si];
        xm[si] -= h[si];
        H(i, i) = (f(xp) - 2.0 * f0 + f(xm)) / (h[si] * h[si]);
        for (int j = i + 1; j < k; ++j) {
            const auto sj = static_cast<size_t>(j);
            std::vector<double> xpp = x, xpm = x, xmp = x, xmm = x;
            xpp[si] += h[si]; xpp[sj] += h[sj];
            xpm[si] += h[si]; xpm[sj] -= h[sj];
            xmp[si] -= h[si]; xmp[sj] += h[sj];
            xmm[si] -= h[si]; xmm[sj] -= h[sj];
            const double val = (f(xpp) - f(xpm) - f(xmp) + f(xmm)) / (4.0 * h[si] * h[sj]);
            H(i, j) = val;
            H(j, i) = val;
        }
    }
    return H;
}

[[nodiscard]] inline Eigen::MatrixXd safe_invert_psd(const Eigen::MatrixXd& M) {
    const Eigen::Index n = M.rows();
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(0.5 * (M + M.transpose()));
    if (eig.info() != Eigen::Success) {
        return Eigen::MatrixXd::Zero(n, n);
    }
    Eigen::VectorXd vals = eig.eigenvalues();
    double max_ev = 0.0;
    for (Eigen::Index i = 0; i < n; ++i) {
        if (vals(i) > max_ev) max_ev = vals(i);
    }
    const double tol = std::max(1e-12, max_ev * 1e-10);
    Eigen::VectorXd inv_vals = Eigen::VectorXd::Zero(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        if (vals(i) > tol) inv_vals(i) = 1.0 / vals(i);
    }
    return eig.eigenvectors() * inv_vals.asDiagonal() * eig.eigenvectors().transpose();
}

// Normal/Lognormal/Weibull survival helpers (standardized z for AFT)
// Standard smallest extreme value (SEV) PDF/CDF/survival for Weibull AFT:
// if log(T) = mu + sigma * W, W ~ SEV => T ~ Weibull(shape=1/sigma, scale=exp(mu))
[[nodiscard]] inline double sev_log_pdf(double z) {
    const double ez = std::exp(std::clamp(z, -30.0, 30.0));
    return z - ez;
}
[[nodiscard]] inline double sev_survival(double z) {
    const double ez = std::exp(std::clamp(z, -30.0, 30.0));
    return std::exp(-ez);
}
[[nodiscard]] inline double sev_log_survival(double z) {
    return -std::exp(std::clamp(z, -30.0, 30.0));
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

}  // namespace st::proc::detail
