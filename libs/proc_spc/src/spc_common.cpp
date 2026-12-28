#include "spc_common.hpp"

#include <array>
#include <iomanip>
#include <set>
#include <sstream>
#include <unordered_map>

namespace st::proc::spc {

namespace {

// Tabulated ASTM STP 15D / Montgomery control chart constants for n = 2..25
struct RowConst {
    double d2;
    double d3;
    double c4;
    double A2;
    double A3;
    double B3;
    double B4;
    double D3;
    double D4;
};

constexpr double kPi = 3.14159265358979323846;

constexpr std::array<RowConst, 24> kTable = {{
    // n=2
    {1.128, 0.853, 0.7979, 1.880, 2.659, 0.000, 3.267, 0.000, 3.267},
    // n=3
    {1.693, 0.888, 0.8862, 1.023, 1.954, 0.000, 2.568, 0.000, 2.574},
    // n=4
    {2.059, 0.880, 0.9213, 0.729, 1.628, 0.000, 2.266, 0.000, 2.282},
    // n=5
    {2.326, 0.864, 0.9400, 0.577, 1.427, 0.000, 2.089, 0.000, 2.114},
    // n=6
    {2.534, 0.848, 0.9515, 0.483, 1.287, 0.030, 1.970, 0.000, 2.004},
    // n=7
    {2.704, 0.833, 0.9594, 0.419, 1.182, 0.118, 1.882, 0.076, 1.924},
    // n=8
    {2.847, 0.820, 0.9650, 0.373, 1.099, 0.185, 1.815, 0.136, 1.864},
    // n=9
    {2.970, 0.808, 0.9693, 0.337, 1.032, 0.239, 1.761, 0.184, 1.816},
    // n=10
    {3.078, 0.797, 0.9727, 0.308, 0.975, 0.284, 1.716, 0.223, 1.777},
    // n=11
    {3.173, 0.787, 0.9754, 0.285, 0.927, 0.321, 1.679, 0.256, 1.744},
    // n=12
    {3.258, 0.778, 0.9776, 0.266, 0.886, 0.354, 1.646, 0.283, 1.717},
    // n=13
    {3.336, 0.770, 0.9794, 0.249, 0.850, 0.382, 1.618, 0.307, 1.693},
    // n=14
    {3.407, 0.763, 0.9810, 0.235, 0.817, 0.406, 1.594, 0.328, 1.672},
    // n=15
    {3.472, 0.756, 0.9823, 0.223, 0.789, 0.428, 1.572, 0.347, 1.653},
    // n=16
    {3.532, 0.750, 0.9835, 0.212, 0.763, 0.448, 1.552, 0.363, 1.637},
    // n=17
    {3.588, 0.744, 0.9845, 0.203, 0.739, 0.466, 1.534, 0.378, 1.622},
    // n=18
    {3.640, 0.739, 0.9854, 0.194, 0.718, 0.482, 1.518, 0.391, 1.608},
    // n=19
    {3.689, 0.734, 0.9862, 0.187, 0.698, 0.497, 1.503, 0.403, 1.597},
    // n=20
    {3.735, 0.729, 0.9869, 0.180, 0.680, 0.510, 1.490, 0.415, 1.585},
    // n=21
    {3.778, 0.724, 0.9876, 0.173, 0.663, 0.523, 1.477, 0.425, 1.575},
    // n=22
    {3.819, 0.720, 0.9882, 0.167, 0.647, 0.534, 1.466, 0.434, 1.566},
    // n=23
    {3.858, 0.716, 0.9887, 0.162, 0.633, 0.545, 1.455, 0.443, 1.557},
    // n=24
    {3.895, 0.712, 0.9892, 0.157, 0.619, 0.555, 1.445, 0.451, 1.548},
    // n=25
    {3.931, 0.708, 0.9896, 0.153, 0.606, 0.565, 1.435, 0.459, 1.541}
}};

double approx_c4(int n) noexcept {
    // Exact formula: sqrt(2/(n-1)) * Gamma(n/2) / Gamma((n-1)/2)
    // Use lgamma for numerical stability at large n.
    const double dn = static_cast<double>(n);
    if (n <= 1) return 1.0;
    const double log_c4 = 0.5 * std::log(2.0 / (dn - 1.0)) +
                          std::lgamma(dn * 0.5) - std::lgamma((dn - 1.0) * 0.5);
    return std::exp(log_c4);
}

double approx_d2(int n) noexcept {
    // Numerical Gauss-Legendre / midpoint integral of 1 - Phi(x)^n - (1 - Phi(x))^n over [-7, 7]
    // Accurate to <1e-4 for n > 25.
    constexpr int kSteps = 280;
    constexpr double a = -7.0;
    constexpr double b = 7.0;
    constexpr double h = (b - a) / kSteps;
    const double dn = static_cast<double>(n);
    double sum = 0.0;
    for (int i = 0; i < kSteps; ++i) {
        const double x = a + (i + 0.5) * h;
        const double p = st::math::normal_cdf(x);
        sum += 1.0 - std::pow(p, dn) - std::pow(1.0 - p, dn);
    }
    return sum * h;
}

double approx_d3(int n, double d2) noexcept {
    // For large n, approximate using asymptotic variance of extreme order statistics
    // or double-free relation via Tippett formula. Use fast 1D-reduced approximation:
    // Var(R) ~ 2 * Var(X_(n)) * (1 - corr). For normal extremes, SD(X_(n)) ~ pi / (sqrt(6) * a_n)
    // where a_n = sqrt(2 ln n).
    const double dn = static_cast<double>(n);
    if (n <= 25) return kTable[static_cast<size_t>(n - 2)].d3;
    const double an = std::sqrt(2.0 * std::log(dn));
    // Calibrated mildly so it smoothly joins d3(25)=0.708
    const double sd_est = std::sqrt(2.0) * (kPi / std::sqrt(6.0)) / an;
    return (d2 > 0.0) ? std::max(0.1, sd_est) : 0.7;
}

}  // namespace

ChartConstants chart_constants(int n) noexcept {
    if (n < 2) n = 2;
    ChartConstants c{};
    if (n <= 25) {
        const auto& r = kTable[static_cast<size_t>(n - 2)];
        c.d2 = r.d2;
        c.d3 = r.d3;
        c.c4 = r.c4;
        c.A2 = r.A2;
        c.A3 = r.A3;
        c.B3 = r.B3;
        c.B4 = r.B4;
        c.D3 = r.D3;
        c.D4 = r.D4;
        c.E2 = 3.0 / r.d2;
        return c;
    }
    const double dn = static_cast<double>(n);
    c.c4 = approx_c4(n);
    c.d2 = approx_d2(n);
    c.d3 = approx_d3(n, c.d2);
    c.A2 = 3.0 / (c.d2 * std::sqrt(dn));
    c.A3 = 3.0 / (c.c4 * std::sqrt(dn));
    const double b_term = 3.0 * std::sqrt(std::max(0.0, 1.0 - c.c4 * c.c4)) / c.c4;
    c.B3 = std::max(0.0, 1.0 - b_term);
    c.B4 = 1.0 + b_term;
    c.D3 = std::max(0.0, 1.0 - 3.0 * c.d3 / c.d2);
    c.D4 = 1.0 + 3.0 * c.d3 / c.d2;
    c.E2 = 3.0 / c.d2;
    return c;
}

double const_d2(int n) noexcept { return chart_constants(n).d2; }
double const_d3(int n) noexcept { return chart_constants(n).d3; }
double const_c4(int n) noexcept { return chart_constants(n).c4; }
double const_A2(int n) noexcept { return chart_constants(n).A2; }
double const_A3(int n) noexcept { return chart_constants(n).A3; }
double const_B3(int n) noexcept { return chart_constants(n).B3; }
double const_B4(int n) noexcept { return chart_constants(n).B4; }
double const_D3(int n) noexcept { return chart_constants(n).D3; }
double const_D4(int n) noexcept { return chart_constants(n).D4; }
double const_E2(int n) noexcept { return chart_constants(n).E2; }

double const_m3_median_factor(int n) noexcept {
    // Factor for X-tilde +/- A2_median * R_bar (Montgomery / ASTM):
    // Approximately m3 * A2 where m3 = sqrt(pi/2) * sqrt(1 + ...) ~ 1.2533 for large odd n
    static constexpr std::array<double, 9> kM3 = {
        1.000, 1.160, 1.092, 1.198, 1.135, 1.214, 1.160, 1.223, 1.176
    };  // n = 2..10
    if (n <= 2) return kM3[0];
    if (n <= 10) return kM3[static_cast<size_t>(n - 2)];
    return (n % 2 == 1) ? 1.2533 : 1.21;
}

RunsAnalysis check_runs_rules(
    const std::vector<double>& values,
    double center,
    const std::vector<double>& sigma_per_point,
    double k_sigma,
    bool check_rules_2_to_4) {
    RunsAnalysis res;
    const size_t n = values.size();
    if (n == 0 || sigma_per_point.size() != n) return res;

    std::vector<double> z(n, std::numeric_limits<double>::quiet_NaN());
    for (size_t i = 0; i < n; ++i) {
        if (!st::core::is_finite_data(values[i])) continue;
        const double s = sigma_per_point[i];
        if (!std::isfinite(s) || s <= 0.0) {
            z[i] = (values[i] == center) ? 0.0 : (values[i] > center ? 1e9 : -1e9);
        } else {
            z[i] = (values[i] - center) / s;
        }
    }

    std::set<size_t> ooc;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(z[i])) continue;
        if (std::abs(z[i]) > k_sigma) {
            const std::string side = (z[i] > 0.0) ? "upper" : "lower";
            res.violations.push_back({i, 1, side,
                "Rule 1: point beyond " + fmt_num(k_sigma, 2) + " sigma (" + side + ")"});
            ooc.insert(i);
            ++res.rule1_count;
        }
    }

    if (check_rules_2_to_4) {
        const double t2 = (2.0 / 3.0) * k_sigma;
        const double t1 = (1.0 / 3.0) * k_sigma;

        // Rule 2: 2 of 3 consecutive points beyond 2 sigma on same side
        for (size_t i = 2; i < n; ++i) {
            int pos = 0, neg = 0;
            bool ok = true;
            for (size_t j = i - 2; j <= i; ++j) {
                if (!std::isfinite(z[j])) { ok = false; break; }
                if (z[j] > t2) ++pos;
                else if (z[j] < -t2) ++neg;
            }
            if (!ok) continue;
            if (pos >= 2) {
                res.violations.push_back({i, 2, "upper", "Rule 2: 2 of 3 points beyond +2 sigma"});
                ++res.rule2_count;
            } else if (neg >= 2) {
                res.violations.push_back({i, 2, "lower", "Rule 2: 2 of 3 points beyond -2 sigma"});
                ++res.rule2_count;
            }
        }

        // Rule 3: 4 of 5 consecutive points beyond 1 sigma on same side
        for (size_t i = 4; i < n; ++i) {
            int pos = 0, neg = 0;
            bool ok = true;
            for (size_t j = i - 4; j <= i; ++j) {
                if (!std::isfinite(z[j])) { ok = false; break; }
                if (z[j] > t1) ++pos;
                else if (z[j] < -t1) ++neg;
            }
            if (!ok) continue;
            if (pos >= 4) {
                res.violations.push_back({i, 3, "upper", "Rule 3: 4 of 5 points beyond +1 sigma"});
                ++res.rule3_count;
            } else if (neg >= 4) {
                res.violations.push_back({i, 3, "lower", "Rule 3: 4 of 5 points beyond -1 sigma"});
                ++res.rule3_count;
            }
        }

        // Rule 4: 8 consecutive points on the same side of the center line
        int run_pos = 0;
        int run_neg = 0;
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(z[i]) || z[i] == 0.0) {
                run_pos = 0;
                run_neg = 0;
                continue;
            }
            if (z[i] > 0.0) {
                ++run_pos;
                run_neg = 0;
                if (run_pos >= 8) {
                    res.violations.push_back({i, 4, "upper", "Rule 4: 8+ consecutive points above CL"});
                    ++res.rule4_count;
                }
            } else {
                ++run_neg;
                run_pos = 0;
                if (run_neg >= 8) {
                    res.violations.push_back({i, 4, "lower", "Rule 4: 8+ consecutive points below CL"});
                    ++res.rule4_count;
                }
            }
        }
    }

    res.ooc_indices.assign(ooc.begin(), ooc.end());
    return res;
}

RunsAnalysis check_runs_rules(
    const std::vector<double>& values,
    double center,
    double sigma,
    double k_sigma,
    bool check_rules_2_to_4) {
    return check_runs_rules(values, center, std::vector<double>(values.size(), sigma),
                            k_sigma, check_rules_2_to_4);
}

RunsAnalysis check_limits_and_runs(
    const std::vector<double>& values,
    double center,
    const std::vector<double>& lcl,
    const std::vector<double>& ucl,
    bool check_rules_2_to_4) {
    RunsAnalysis res;
    const size_t n = values.size();
    if (n == 0 || lcl.size() != n || ucl.size() != n) return res;

    std::set<size_t> ooc;
    for (size_t i = 0; i < n; ++i) {
        if (!st::core::is_finite_data(values[i])) continue;
        if (values[i] > ucl[i]) {
            res.violations.push_back({i, 1, "upper", "Rule 1: point above UCL"});
            ooc.insert(i);
            ++res.rule1_count;
        } else if (values[i] < lcl[i]) {
            res.violations.push_back({i, 1, "lower", "Rule 1: point below LCL"});
            ooc.insert(i);
            ++res.rule1_count;
        }
    }

    if (check_rules_2_to_4) {
        auto rel = [&](size_t i) -> double {
            if (!st::core::is_finite_data(values[i])) return std::numeric_limits<double>::quiet_NaN();
            if (values[i] >= center) {
                const double s = (ucl[i] - center) / 3.0;
                return (s > 0.0) ? (values[i] - center) / s : 0.0;
            }
            const double s = (center - lcl[i]) / 3.0;
            return (s > 0.0) ? (values[i] - center) / s : 0.0;
        };
        std::vector<double> z(n);
        for (size_t i = 0; i < n; ++i) z[i] = rel(i);

        for (size_t i = 2; i < n; ++i) {
            int pos = 0, neg = 0;
            bool ok = true;
            for (size_t j = i - 2; j <= i; ++j) {
                if (!std::isfinite(z[j])) { ok = false; break; }
                if (z[j] > 2.0) ++pos;
                else if (z[j] < -2.0) ++neg;
            }
            if (!ok) continue;
            if (pos >= 2) {
                res.violations.push_back({i, 2, "upper", "Rule 2: 2 of 3 points beyond +2 sigma"});
                ++res.rule2_count;
            } else if (neg >= 2) {
                res.violations.push_back({i, 2, "lower", "Rule 2: 2 of 3 points beyond -2 sigma"});
                ++res.rule2_count;
            }
        }
        for (size_t i = 4; i < n; ++i) {
            int pos = 0, neg = 0;
            bool ok = true;
            for (size_t j = i - 4; j <= i; ++j) {
                if (!std::isfinite(z[j])) { ok = false; break; }
                if (z[j] > 1.0) ++pos;
                else if (z[j] < -1.0) ++neg;
            }
            if (!ok) continue;
            if (pos >= 4) {
                res.violations.push_back({i, 3, "upper", "Rule 3: 4 of 5 points beyond +1 sigma"});
                ++res.rule3_count;
            } else if (neg >= 4) {
                res.violations.push_back({i, 3, "lower", "Rule 3: 4 of 5 points beyond -1 sigma"});
                ++res.rule3_count;
            }
        }
        int run_pos = 0, run_neg = 0;
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(z[i]) || z[i] == 0.0) { run_pos = 0; run_neg = 0; continue; }
            if (z[i] > 0.0) {
                ++run_pos; run_neg = 0;
                if (run_pos >= 8) {
                    res.violations.push_back({i, 4, "upper", "Rule 4: 8+ consecutive points above CL"});
                    ++res.rule4_count;
                }
            } else {
                ++run_neg; run_pos = 0;
                if (run_neg >= 8) {
                    res.violations.push_back({i, 4, "lower", "Rule 4: 8+ consecutive points below CL"});
                    ++res.rule4_count;
                }
            }
        }
    }

    res.ooc_indices.assign(ooc.begin(), ooc.end());
    return res;
}

std::string alert_status_from_runs(const RunsAnalysis& runs) {
    if (runs.rule1_count > 0) return "alert";
    if (!runs.violations.empty()) return "warning";
    return "ok";
}

st::core::Result<const st::model::Column*> require_column(
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request,
    const std::string& key) {
    const std::string name = request.input_str(key);
    if (name.empty()) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Missing required input column: " + key);
    }
    const auto* col = databook.resolve_column(name);
    if (!col) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Column not found: " + name);
    }
    return col;
}

std::vector<double> extract_numeric_column(
    const st::model::Column& col,
    const st::engine::ProcedureRequest& request) {
    std::vector<double> out;
    const size_t n = col.size();
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        if (request.is_row_excluded(i)) continue;
        const double v = col.as_double(i);
        if (st::core::is_finite_data(v)) out.push_back(v);
    }
    return out;
}

PairedXY extract_paired_numeric(
    const st::model::Column& xcol,
    const st::model::Column& ycol,
    const st::engine::ProcedureRequest& request) {
    PairedXY res;
    const size_t n = std::min(xcol.size(), ycol.size());
    res.x.reserve(n);
    res.y.reserve(n);
    res.row_indices.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        if (request.is_row_excluded(i)) continue;
        const double xv = xcol.as_double(i);
        const double yv = ycol.as_double(i);
        if (st::core::is_finite_data(xv) && st::core::is_finite_data(yv)) {
            res.x.push_back(xv);
            res.y.push_back(yv);
            res.row_indices.push_back(i);
        }
    }
    return res;
}

st::core::Result<std::vector<Subgroup>> extract_subgroups(
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request,
    const std::string& data_key,
    const std::string& group_key,
    int default_subgroup_size,
    bool allow_size_1) {
    const auto col_names = request.input_list(data_key);
    if (col_names.empty()) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Missing required input column(s): " + data_key);
    }

    std::vector<Subgroup> groups;
    if (col_names.size() > 1) {
        // Wide format: each row is a subgroup across the specified numeric columns
        std::vector<const st::model::Column*> cols;
        size_t max_rows = 0;
        for (const auto& name : col_names) {
            const auto* c = databook.resolve_column(name);
            if (!c) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                            "Column not found: " + name);
            }
            cols.push_back(c);
            max_rows = std::max(max_rows, c->size());
        }
        for (size_t r = 0; r < max_rows; ++r) {
            if (request.is_row_excluded(r)) continue;
            Subgroup sg;
            sg.label = std::to_string(r + 1);
            sg.start_row = r;
            for (const auto* c : cols) {
                if (r < c->size()) {
                    const double v = c->as_double(r);
                    if (st::core::is_finite_data(v)) sg.values.push_back(v);
                }
            }
            if (sg.values.size() >= (allow_size_1 ? 1u : 2u)) {
                groups.push_back(std::move(sg));
            }
        }
    } else {
        // Single column: grouped by group_key column, or chunked by SubgroupSize
        const auto* data_col = databook.resolve_column(col_names[0]);
        if (!data_col) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "Column not found: " + col_names[0]);
        }
        const std::string grp_name = request.input_str(group_key);
        if (!grp_name.empty()) {
            const auto* grp_col = databook.resolve_column(grp_name);
            if (!grp_col) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                            "Subgroup column not found: " + grp_name);
            }
            std::unordered_map<std::string, size_t> label_to_idx;
            const size_t n = std::min(data_col->size(), grp_col->size());
            for (size_t r = 0; r < n; ++r) {
                if (request.is_row_excluded(r)) continue;
                const double v = data_col->as_double(r);
                if (!st::core::is_finite_data(v) || grp_col->is_missing(r)) continue;
                const std::string lbl = grp_col->as_string(r);
                auto it = label_to_idx.find(lbl);
                if (it == label_to_idx.end()) {
                    label_to_idx.emplace(lbl, groups.size());
                    Subgroup sg;
                    sg.label = lbl;
                    sg.start_row = r;
                    sg.values.push_back(v);
                    groups.push_back(std::move(sg));
                } else {
                    groups[it->second].values.push_back(v);
                }
            }
            std::erase_if(groups, [&](const Subgroup& sg) {
                return sg.values.size() < (allow_size_1 ? 1u : 2u);
            });
        } else {
            int sg_size = request.option_int("SubgroupSize", default_subgroup_size);
            if (sg_size < (allow_size_1 ? 1 : 2)) sg_size = default_subgroup_size;
            const size_t sz = static_cast<size_t>(sg_size);
            std::vector<double> cur;
            size_t sg_num = 1;
            size_t start = 0;
            for (size_t r = 0; r < data_col->size(); ++r) {
                if (request.is_row_excluded(r)) continue;
                const double v = data_col->as_double(r);
                if (!st::core::is_finite_data(v)) continue;
                if (cur.empty()) start = r;
                cur.push_back(v);
                if (cur.size() == sz) {
                    groups.push_back({std::to_string(sg_num++), std::move(cur), start});
                    cur.clear();
                }
            }
            if (cur.size() >= (allow_size_1 ? 1u : 2u)) {
                groups.push_back({std::to_string(sg_num), std::move(cur), start});
            }
        }
    }

    if (groups.empty()) {
        return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                    "No valid subgroups found for analysis.");
    }
    return groups;
}

st::core::Result<NumericMatrixData> extract_numeric_matrix(
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request,
    const std::string& key,
    size_t min_cols,
    size_t min_rows) {
    const auto names = request.input_list(key);
    if (names.size() < min_cols) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Need at least " + std::to_string(min_cols) +
                                    " columns for input '" + key + "'.");
    }
    std::vector<const st::model::Column*> cols;
    size_t n_rows = std::numeric_limits<size_t>::max();
    for (const auto& name : names) {
        const auto* c = databook.resolve_column(name);
        if (!c) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "Column not found: " + name);
        }
        cols.push_back(c);
        n_rows = std::min(n_rows, c->size());
    }
    if (n_rows == std::numeric_limits<size_t>::max()) n_rows = 0;

    std::vector<size_t> valid_rows;
    valid_rows.reserve(n_rows);
    for (size_t r = 0; r < n_rows; ++r) {
        if (request.is_row_excluded(r)) continue;
        bool ok = true;
        for (const auto* c : cols) {
            if (!st::core::is_finite_data(c->as_double(r))) { ok = false; break; }
        }
        if (ok) valid_rows.push_back(r);
    }
    if (valid_rows.size() < min_rows) {
        return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                    "Insufficient complete rows for multivariate analysis.");
    }

    NumericMatrixData out;
    out.col_names = names;
    out.row_indices = std::move(valid_rows);
    out.matrix.resize(static_cast<Eigen::Index>(out.row_indices.size()),
                      static_cast<Eigen::Index>(cols.size()));
    for (size_t i = 0; i < out.row_indices.size(); ++i) {
        const size_t r = out.row_indices[i];
        for (size_t j = 0; j < cols.size(); ++j) {
            out.matrix(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) =
                cols[j]->as_double(r);
        }
    }
    return out;
}

std::string fmt_num(double v, int digits) {
    if (!std::isfinite(v)) return "NaN";
    std::ostringstream oss;
    oss << std::setprecision(digits) << v;
    return oss.str();
}

st::engine::PlotSpec make_control_chart_plot(
    const std::string& key,
    const std::string& title,
    const std::string& x_label,
    const std::string& y_label,
    const std::vector<double>& x,
    const std::vector<double>& y,
    const std::vector<double>& lcl,
    double cl,
    const std::vector<double>& ucl,
    const std::vector<size_t>& ooc_indices,
    const std::string& series_name) {
    st::engine::PlotSpec plot;
    plot.key = key;
    plot.title = title;
    plot.kind = st::engine::PlotKind::ControlChart;
    plot.x_label = x_label;
    plot.y_label = y_label;

    st::engine::PlotSeries main_s;
    main_s.name = series_name;
    main_s.kind = st::engine::PlotKind::ControlChart;
    main_s.x = x;
    main_s.y = y;
    main_s.lower = lcl;
    main_s.upper = ucl;
    main_s.color = "#2563EB";
    main_s.show_line = true;
    main_s.show_markers = true;
    main_s.marker_size = 5.0;
    plot.series.push_back(std::move(main_s));

    if (!ooc_indices.empty()) {
        st::engine::PlotSeries ooc_s;
        ooc_s.name = "Out of Control";
        ooc_s.kind = st::engine::PlotKind::Scatter;
        ooc_s.color = "#DC2626";
        ooc_s.show_line = false;
        ooc_s.show_markers = true;
        ooc_s.marker_size = 8.0;
        for (size_t idx : ooc_indices) {
            if (idx < x.size() && idx < y.size()) {
                ooc_s.x.push_back(x[idx]);
                ooc_s.y.push_back(y[idx]);
            }
        }
        plot.series.push_back(std::move(ooc_s));
    }

    // Add reference lines when limits are constant (or add representative CL always)
    auto is_const = [](const std::vector<double>& v) {
        if (v.empty()) return false;
        const double ref = v[0];
        for (double val : v) {
            if (std::abs(val - ref) > 1e-9 * (1.0 + std::abs(ref))) return false;
        }
        return true;
    };

    if (is_const(ucl)) {
        plot.ref_lines.push_back({true, ucl[0], "UCL = " + fmt_num(ucl[0]), "#DC2626", "dash"});
    } else if (!ucl.empty()) {
        st::engine::PlotSeries ucl_s;
        ucl_s.name = "UCL";
        ucl_s.kind = st::engine::PlotKind::Line;
        ucl_s.x = x;
        ucl_s.y = ucl;
        ucl_s.color = "#DC2626";
        ucl_s.line_style = "dash";
        ucl_s.show_line = true;
        ucl_s.show_markers = false;
        plot.series.push_back(std::move(ucl_s));
    }

    plot.ref_lines.push_back({true, cl, "CL = " + fmt_num(cl), "#16A34A", "solid"});

    if (is_const(lcl)) {
        plot.ref_lines.push_back({true, lcl[0], "LCL = " + fmt_num(lcl[0]), "#DC2626", "dash"});
    } else if (!lcl.empty()) {
        st::engine::PlotSeries lcl_s;
        lcl_s.name = "LCL";
        lcl_s.kind = st::engine::PlotKind::Line;
        lcl_s.x = x;
        lcl_s.y = lcl;
        lcl_s.color = "#DC2626";
        lcl_s.line_style = "dash";
        lcl_s.show_line = true;
        lcl_s.show_markers = false;
        plot.series.push_back(std::move(lcl_s));
    }

    return plot;
}

st::engine::TableOutput make_violations_table(
    const std::string& key,
    const std::string& title,
    const std::vector<double>& values,
    const RunsAnalysis& runs) {
    st::engine::TableOutput t;
    t.key = key;
    t.title = title;
    t.headers = {"Point", "Value", "Rule", "Side", "Description"};
    for (const auto& v : runs.violations) {
        const double val = (v.index < values.size()) ? values[v.index] : std::numeric_limits<double>::quiet_NaN();
        t.rows.push_back({
            static_cast<int64_t>(v.index + 1),
            val,
            static_cast<int64_t>(v.rule),
            v.side,
            v.message
        });
    }
    if (runs.violations.empty()) {
        t.summary_text = "No out-of-control points or runs rules violations detected.";
    } else {
        t.summary_text = std::to_string(runs.violations.size()) + " violation(s) detected (" +
                         "R1=" + std::to_string(runs.rule1_count) +
                         ", R2=" + std::to_string(runs.rule2_count) +
                         ", R3=" + std::to_string(runs.rule3_count) +
                         ", R4=" + std::to_string(runs.rule4_count) + ").";
    }
    return t;
}

st::engine::TableOutput make_chart_points_table(
    const std::string& key,
    const std::string& title,
    const std::string& stat_label,
    const std::vector<std::string>& labels,
    const std::vector<int>& sample_sizes,
    const std::vector<double>& values,
    const std::vector<double>& lcl,
    double cl,
    const std::vector<double>& ucl,
    const RunsAnalysis& runs) {
    st::engine::TableOutput t;
    t.key = key;
    t.title = title;
    t.headers = {"Subgroup", "n", stat_label, "LCL", "CL", "UCL", "Status"};
    std::set<size_t> ooc(runs.ooc_indices.begin(), runs.ooc_indices.end());
    for (size_t i = 0; i < values.size(); ++i) {
        std::string status = "OK";
        if (ooc.count(i)) status = (values[i] > ucl[i]) ? "High (OOC)" : "Low (OOC)";
        t.rows.push_back({
            (i < labels.size()) ? labels[i] : std::to_string(i + 1),
            static_cast<int64_t>((i < sample_sizes.size()) ? sample_sizes[i] : 1),
            values[i],
            (i < lcl.size()) ? lcl[i] : std::numeric_limits<double>::quiet_NaN(),
            cl,
            (i < ucl.size()) ? ucl[i] : std::numeric_limits<double>::quiet_NaN(),
            status
        });
    }
    return t;
}

st::engine::TableOutput make_kv_table(
    const std::string& key,
    const std::string& title,
    const std::vector<std::pair<std::string, st::engine::CellValue>>& rows,
    const std::string& summary_text) {
    st::engine::TableOutput t;
    t.key = key;
    t.title = title;
    t.headers = {"Statistic", "Value"};
    for (const auto& [k, v] : rows) {
        t.rows.push_back({k, v});
    }
    t.summary_text = summary_text;
    return t;
}

std::optional<double> opt_double_if_present(
    const st::engine::ProcedureRequest& request,
    const std::string& key) {
    if (request.options.is_object() && request.options.contains(key)) {
        const auto& v = request.options[key];
        if (v.is_number()) return v.get<double>();
        if (v.is_string()) {
            const std::string s = v.get<std::string>();
            if (!s.empty()) {
                try { return std::stod(s); } catch (...) {}
            }
        }
    }
    const auto s = request.input_str(key);
    if (!s.empty()) {
        try { return std::stod(s); } catch (...) {}
    }
    return std::nullopt;
}

}  // namespace st::proc::spc
