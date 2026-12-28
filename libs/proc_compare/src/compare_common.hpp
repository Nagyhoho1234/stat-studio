#pragma once
// =============================================================================
//  compare_common.hpp — shared internal helpers for proc_compare
// =============================================================================

#include "st/core/types.hpp"
#include "st/engine/output.hpp"
#include "st/engine/procedure.hpp"
#include "st/engine/registry.hpp"
#include "st/math/descriptive.hpp"
#include "st/math/distributions.hpp"
#include "st/math/linalg.hpp"
#include "st/math/nonparametric.hpp"
#include "st/model/column.hpp"
#include "st/model/datasheet.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <array>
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
#include <unordered_map>
#include <utility>
#include <vector>

namespace st::proc::cmp_detail {

inline constexpr double kPi = 3.14159265358979323846;

// ---- Formatting & cell helpers ----------------------------------------------

inline std::string fmt_num(double v, int digits = 6) {
    if (!std::isfinite(v)) return "NaN";
    std::ostringstream oss;
    oss << std::setprecision(digits) << v;
    return oss.str();
}

inline std::string fmt_fixed(double v, int decimals = 4) {
    if (!std::isfinite(v)) return "NaN";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(decimals) << v;
    return oss.str();
}

inline std::string fmt_pval(double p) {
    if (!std::isfinite(p)) return "NaN";
    if (p < 0.0001) return "< 0.0001";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4) << p;
    return oss.str();
}

inline st::engine::CellValue cell_num(double v) {
    if (!std::isfinite(v)) return std::monostate{};
    return v;
}

inline st::engine::CellValue cell_int(int64_t v) {
    return v;
}

inline st::engine::CellValue cell_str(std::string s) {
    return std::move(s);
}

inline st::engine::CellValue cell_blank() {
    return std::monostate{};
}

// ---- Option helpers ---------------------------------------------------------

inline double get_confidence_pct(const st::engine::ProcedureRequest& req,
                                 const std::string& key = "Confidence",
                                 double default_pct = 95.0) {
    double c = req.option_double(key, default_pct);
    if (c > 0.0 && c < 1.0) c *= 100.0;
    return std::clamp(c, 50.0, 99.999);
}

inline double get_alpha(const st::engine::ProcedureRequest& req,
                        const std::string& key = "Confidence",
                        double default_pct = 95.0) {
    return 1.0 - get_confidence_pct(req, key, default_pct) / 100.0;
}

inline double get_opt_double_or_input(const st::engine::ProcedureRequest& req,
                                      const std::string& key,
                                      double fallback) {
    if (req.options.is_object() && req.options.contains(key)) {
        return req.option_double(key, fallback);
    }
    const std::string s = req.input_str(key);
    if (!s.empty()) {
        try {
            return std::stod(s);
        } catch (...) {}
    }
    return fallback;
}

inline int get_opt_int_or_input(const st::engine::ProcedureRequest& req,
                                const std::string& key,
                                int fallback) {
    if (req.options.is_object() && req.options.contains(key)) {
        return req.option_int(key, fallback);
    }
    const std::string s = req.input_str(key);
    if (!s.empty()) {
        try {
            return std::stoi(s);
        } catch (...) {}
    }
    return fallback;
}

inline std::string get_opt_str_or_input(const st::engine::ProcedureRequest& req,
                                        const std::string& key,
                                        const std::string& fallback) {
    if (req.options.is_object() && req.options.contains(key)) {
        return req.option_str(key, fallback);
    }
    const std::string s = req.input_str(key);
    if (!s.empty()) return s;
    return fallback;
}

// ---- Column extraction ------------------------------------------------------

inline std::string format_factor_value(const st::model::Column& col, std::size_t row) {
    if (col.is_missing(row)) return "";
    if (col.type == st::model::ColumnType::Text) {
        return col.text[row];
    }
    if (col.type == st::model::ColumnType::Numeric) {
        const double v = col.numeric[row];
        if (std::isfinite(v) && std::floor(v) == v && std::abs(v) < 1e12) {
            return std::to_string(static_cast<long long>(v));
        }
        return fmt_num(v, 8);
    }
    return col.as_string(row);
}

struct ExtractedVec {
    std::vector<double> values;
    std::vector<std::size_t> rows;
};

inline ExtractedVec extract_numeric(const st::model::Column& col,
                                    const st::engine::ProcedureRequest& req) {
    ExtractedVec out;
    const std::size_t n = col.size();
    out.values.reserve(n);
    out.rows.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        if (req.is_row_excluded(i)) continue;
        const double v = col.as_double(i);
        if (!st::core::is_finite_data(v)) continue;
        out.values.push_back(v);
        out.rows.push_back(i);
    }
    return out;
}

struct PairedVec {
    std::vector<double> x;
    std::vector<double> y;
    std::vector<double> diff;
    std::vector<std::size_t> rows;
};

inline PairedVec extract_paired(const st::model::Column& col1,
                                const st::model::Column& col2,
                                const st::engine::ProcedureRequest& req) {
    PairedVec out;
    const std::size_t n = std::min(col1.size(), col2.size());
    out.x.reserve(n);
    out.y.reserve(n);
    out.diff.reserve(n);
    out.rows.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        if (req.is_row_excluded(i)) continue;
        const double a = col1.as_double(i);
        const double b = col2.as_double(i);
        if (!st::core::is_finite_data(a) || !st::core::is_finite_data(b)) continue;
        out.x.push_back(a);
        out.y.push_back(b);
        out.diff.push_back(a - b);
        out.rows.push_back(i);
    }
    return out;
}

struct GroupedData {
    std::vector<std::string> labels;
    std::vector<std::vector<double>> groups;
    std::vector<std::vector<std::size_t>> rows;
    std::vector<double> all_values;
    std::vector<std::size_t> all_group_idx;
    std::vector<std::size_t> all_rows;
    std::string response_name;
    std::string group_name;
};

inline st::core::Result<GroupedData> extract_grouped_data(
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& req,
    const std::string& data_key = "Data",
    const std::string& group_key = "Group") {
    GroupedData gd;
    const std::string gname = req.input_str(group_key);
    const std::vector<std::string> dlist = req.input_list(data_key);

    if (!gname.empty() && dlist.size() == 1) {
        const auto* dcol = databook.resolve_column(dlist[0]);
        const auto* gcol = databook.resolve_column(gname);
        if (!dcol) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "Data column not found: " + dlist[0]);
        }
        if (!gcol) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "Group column not found: " + gname);
        }
        gd.response_name = dcol->name;
        gd.group_name = gcol->name;
        std::map<std::string, std::size_t> label_to_idx;
        const std::size_t n = std::min(dcol->size(), gcol->size());
        for (std::size_t i = 0; i < n; ++i) {
            if (req.is_row_excluded(i)) continue;
            if (dcol->is_missing(i) || gcol->is_missing(i)) continue;
            const double v = dcol->as_double(i);
            if (!st::core::is_finite_data(v)) continue;
            const std::string lbl = format_factor_value(*gcol, i);
            if (lbl.empty()) continue;
            auto it = label_to_idx.find(lbl);
            std::size_t gidx = 0;
            if (it == label_to_idx.end()) {
                gidx = gd.labels.size();
                label_to_idx[lbl] = gidx;
                gd.labels.push_back(lbl);
                gd.groups.emplace_back();
                gd.rows.emplace_back();
            } else {
                gidx = it->second;
            }
            gd.groups[gidx].push_back(v);
            gd.rows[gidx].push_back(i);
            gd.all_values.push_back(v);
            gd.all_group_idx.push_back(gidx);
            gd.all_rows.push_back(i);
        }
        // Sort labels naturally (numeric if all parse as numbers, else lexicographic)
        bool all_num = !gd.labels.empty();
        std::vector<double> num_keys(gd.labels.size(), 0.0);
        for (std::size_t i = 0; i < gd.labels.size(); ++i) {
            try {
                std::size_t pos = 0;
                num_keys[i] = std::stod(gd.labels[i], &pos);
                if (pos != gd.labels[i].size()) all_num = false;
            } catch (...) {
                all_num = false;
            }
        }
        if (all_num && gd.labels.size() > 1) {
            std::vector<std::size_t> order(gd.labels.size());
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(),
                      [&](std::size_t a, std::size_t b) { return num_keys[a] < num_keys[b]; });
            std::vector<std::size_t> remap(order.size(), 0);
            GroupedData sorted;
            sorted.response_name = gd.response_name;
            sorted.group_name = gd.group_name;
            sorted.labels.resize(order.size());
            sorted.groups.resize(order.size());
            sorted.rows.resize(order.size());
            for (std::size_t i = 0; i < order.size(); ++i) {
                remap[order[i]] = i;
                sorted.labels[i] = gd.labels[order[i]];
                sorted.groups[i] = std::move(gd.groups[order[i]]);
                sorted.rows[i] = std::move(gd.rows[order[i]]);
            }
            sorted.all_values = std::move(gd.all_values);
            sorted.all_rows = std::move(gd.all_rows);
            sorted.all_group_idx.reserve(gd.all_group_idx.size());
            for (std::size_t g : gd.all_group_idx) sorted.all_group_idx.push_back(remap[g]);
            return sorted;
        }
        return gd;
    }

    if (dlist.size() >= 2) {
        gd.response_name = "Value";
        gd.group_name = "Sample";
        for (const auto& cname : dlist) {
            const auto* col = databook.resolve_column(cname);
            if (!col) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                            "Column not found: " + cname);
            }
            auto ev = extract_numeric(*col, req);
            if (ev.values.empty()) continue;
            const std::size_t gidx = gd.labels.size();
            gd.labels.push_back(col->name);
            for (std::size_t i = 0; i < ev.values.size(); ++i) {
                gd.all_values.push_back(ev.values[i]);
                gd.all_group_idx.push_back(gidx);
                gd.all_rows.push_back(ev.rows[i]);
            }
            gd.groups.push_back(std::move(ev.values));
            gd.rows.push_back(std::move(ev.rows));
        }
        return gd;
    }

    return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                "Provide either Data + Group or at least 2 Data columns");
}

// ---- Statistical helper functions -------------------------------------------

inline double two_sample_ks_pvalue(double d_stat, std::size_t n1, std::size_t n2) {
    if (d_stat <= 0.0) return 1.0;
    if (n1 == 0 || n2 == 0) return 1.0;
    const double n_eff = (static_cast<double>(n1) * static_cast<double>(n2)) /
                         static_cast<double>(n1 + n2);
    const double sq = std::sqrt(n_eff);
    const double lam = (sq + 0.12 + 0.11 / sq) * d_stat;
    if (lam < 1e-12) return 1.0;
    double sum = 0.0;
    for (int j = 1; j <= 100; ++j) {
        const double term = 2.0 * ((j % 2 == 1) ? 1.0 : -1.0) *
                            std::exp(-2.0 * static_cast<double>(j * j) * lam * lam);
        sum += term;
        if (std::abs(term) < 1e-12) break;
    }
    return std::clamp(sum, 0.0, 1.0);
}

inline double two_sample_ks_stat(const std::vector<double>& x,
                                 const std::vector<double>& y) {
    const auto sx = st::math::clean_and_sort(x);
    const auto sy = st::math::clean_and_sort(y);
    if (sx.empty() || sy.empty()) return 0.0;
    std::size_t i = 0;
    std::size_t j = 0;
    const double n1 = static_cast<double>(sx.size());
    const double n2 = static_cast<double>(sy.size());
    double d_max = 0.0;
    while (i < sx.size() && j < sy.size()) {
        const double val = std::min(sx[i], sy[j]);
        while (i < sx.size() && sx[i] == val) ++i;
        while (j < sy.size() && sy[j] == val) ++j;
        const double d = std::abs(static_cast<double>(i) / n1 - static_cast<double>(j) / n2);
        if (d > d_max) d_max = d;
    }
    return d_max;
}

// Studentized range distribution CDF & quantile via precomputed Gauss-Legendre nodes
inline double studentized_range_w(double w, int k,
                                  const std::vector<double>& z_nodes,
                                  const std::vector<double>& z_weights) {
    if (w <= 0.0) return 0.0;
    double total = 0.0;
    const double km1 = static_cast<double>(k - 1);
    for (std::size_t i = 0; i < z_nodes.size(); ++i) {
        const double diff = std::clamp(st::math::normal_cdf(z_nodes[i] + w) - z_weights[i + z_nodes.size()],
                                       0.0, 1.0);
        // z_weights packs [phi(z)*wt, Phi(z)] of size 2*N
        total += z_weights[i] * std::pow(diff, km1);
    }
    return std::clamp(static_cast<double>(k) * total, 0.0, 1.0);
}

inline double studentized_range_quantile(double p, int k, double df) {
    if (k <= 1) return 0.0;
    p = std::clamp(p, 1e-6, 1.0 - 1e-6);
    if (k == 2) {
        if (df > 1e6 || !std::isfinite(df)) {
            return std::sqrt(2.0) * st::math::normal_quantile(0.5 + 0.5 * p);
        }
        return std::sqrt(2.0) * st::math::t_quantile(0.5 + 0.5 * p, df);
    }

    // 16-point Gauss-Legendre on [-1, 1]
    static constexpr std::array<double, 16> kGlX = {
        -0.989400934991649932596, -0.944575023073232576078,
        -0.865631202387831743880, -0.755404408355003033895,
        -0.617876244402643748447, -0.458016777657227386342,
        -0.281603550779258913230, -0.095012509837637440185,
         0.095012509837637440185,  0.281603550779258913230,
         0.458016777657227386342,  0.617876244402643748447,
         0.755404408355003033895,  0.865631202387831743880,
         0.944575023073232576078,  0.989400934991649932596
    };
    static constexpr std::array<double, 16> kGlW = {
        0.027152459411754094852, 0.062253523938647892863,
        0.095158511682492784810, 0.124628971255533872052,
        0.149595988816576732081, 0.169156519395002538189,
        0.182603415044923588867, 0.189450610455068496285,
        0.189450610455068496285, 0.182603415044923588867,
        0.169156519395002538189, 0.149595988816576732081,
        0.124628971255533872052, 0.095158511682492784810,
        0.062253523938647892863, 0.027152459411754094852
    };

    // 2 panels covering [-6, 0] and [0, 6] => 32 quadrature points for z
    std::vector<double> z_nodes;
    std::vector<double> z_packed;  // first N: phi(z)*wt, next N: Phi(z)
    z_nodes.reserve(32);
    z_packed.resize(64);
    for (int panel = 0; panel < 2; ++panel) {
        const double a = (panel == 0) ? -6.0 : 0.0;
        const double b = (panel == 0) ? 0.0 : 6.0;
        const double half = 0.5 * (b - a);
        const double mid = 0.5 * (a + b);
        for (std::size_t i = 0; i < 16; ++i) {
            const double z = mid + half * kGlX[i];
            const std::size_t idx = static_cast<std::size_t>(panel) * 16 + i;
            z_nodes.push_back(z);
            z_packed[idx] = half * kGlW[i] * st::math::normal_pdf(z);
            z_packed[32 + idx] = st::math::normal_cdf(z);
        }
    }

    // Precompute scale factor nodes s = sqrt(chi2_quantile(u, df) / df)
    const bool inf_df = (!std::isfinite(df) || df > 1e5);
    std::vector<double> s_nodes;
    std::vector<double> s_weights;
    if (!inf_df) {
        s_nodes.reserve(16);
        s_weights.reserve(16);
        const double safe_df = std::max(df, 1.0);
        for (std::size_t j = 0; j < 16; ++j) {
            const double u = 0.5 * (kGlX[j] + 1.0);
            const double uc = std::clamp(u, 1e-7, 1.0 - 1e-7);
            const double chi2_v = st::math::chi2_quantile(uc, safe_df);
            s_nodes.push_back(std::sqrt(chi2_v / safe_df));
            s_weights.push_back(0.5 * kGlW[j]);
        }
    }

    auto cdf = [&](double q) -> double {
        if (inf_df) return studentized_range_w(q, k, z_nodes, z_packed);
        double acc = 0.0;
        for (std::size_t j = 0; j < s_nodes.size(); ++j) {
            acc += s_weights[j] * studentized_range_w(q * s_nodes[j], k, z_nodes, z_packed);
        }
        return std::clamp(acc, 0.0, 1.0);
    };

    double lo = 0.0;
    double hi = std::max(4.0, std::sqrt(2.0) * st::math::t_quantile(0.5 + 0.5 * p, std::max(df, 1.0)) * 2.0);
    while (cdf(hi) < p && hi < 500.0) hi *= 1.8;
    for (int iter = 0; iter < 50; ++iter) {
        const double mid = 0.5 * (lo + hi);
        if (cdf(mid) < p) lo = mid;
        else hi = mid;
        if (hi - lo < 1e-5) break;
    }
    return 0.5 * (lo + hi);
}

struct VarianceTestResult {
    double statistic{0.0};
    double df1{0.0};
    double df2{0.0};
    double p_value{1.0};
};

inline VarianceTestResult levene_test(const std::vector<std::vector<double>>& groups,
                                      bool use_median = false) {
    VarianceTestResult res;
    std::vector<std::vector<double>> z_groups;
    double grand_sum = 0.0;
    std::size_t total_n = 0;
    for (const auto& g : groups) {
        if (g.size() < 2) continue;
        double center = 0.0;
        if (use_median) {
            auto s = st::math::clean_and_sort(g);
            center = st::math::percentile_sorted(s, 50.0);
        } else {
            double sm = 0.0;
            for (double v : g) sm += v;
            center = sm / static_cast<double>(g.size());
        }
        std::vector<double> z;
        z.reserve(g.size());
        for (double v : g) {
            const double d = std::abs(v - center);
            z.push_back(d);
            grand_sum += d;
        }
        total_n += z.size();
        z_groups.push_back(std::move(z));
    }
    const std::size_t k = z_groups.size();
    if (k < 2 || total_n <= k) return res;
    const double grand_mean = grand_sum / static_cast<double>(total_n);
    double ss_between = 0.0;
    double ss_within = 0.0;
    for (const auto& z : z_groups) {
        double sm = 0.0;
        for (double v : z) sm += v;
        const double gm = sm / static_cast<double>(z.size());
        ss_between += static_cast<double>(z.size()) * (gm - grand_mean) * (gm - grand_mean);
        for (double v : z) ss_within += (v - gm) * (v - gm);
    }
    res.df1 = static_cast<double>(k - 1);
    res.df2 = static_cast<double>(total_n - k);
    const double ms_b = ss_between / res.df1;
    const double ms_w = ss_within / res.df2;
    res.statistic = (ms_w > 1e-18) ? ms_b / ms_w : 0.0;
    res.p_value = 1.0 - st::math::f_cdf(res.statistic, res.df1, res.df2);
    return res;
}

inline VarianceTestResult bartlett_test(const std::vector<std::vector<double>>& groups) {
    VarianceTestResult res;
    std::vector<double> dfs;
    std::vector<double> vars;
    double df_total = 0.0;
    double sum_df_var = 0.0;
    for (const auto& g : groups) {
        if (g.size() < 2) continue;
        const auto st = st::math::compute_summary_stats(g);
        if (st.count < 2 || st.variance <= 0.0) continue;
        const double df_i = static_cast<double>(st.count - 1);
        dfs.push_back(df_i);
        vars.push_back(st.variance);
        df_total += df_i;
        sum_df_var += df_i * st.variance;
    }
    const std::size_t k = dfs.size();
    if (k < 2 || df_total <= 0.0) return res;
    const double sp2 = sum_df_var / df_total;
    if (sp2 <= 0.0) return res;
    double sum_log = 0.0;
    double sum_inv_df = 0.0;
    for (std::size_t i = 0; i < k; ++i) {
        sum_log += dfs[i] * std::log(vars[i]);
        sum_inv_df += 1.0 / dfs[i];
    }
    const double num = df_total * std::log(sp2) - sum_log;
    const double c = 1.0 + (1.0 / (3.0 * static_cast<double>(k - 1))) * (sum_inv_df - 1.0 / df_total);
    res.statistic = std::max(0.0, num / c);
    res.df1 = static_cast<double>(k - 1);
    res.p_value = 1.0 - st::math::chi2_cdf(res.statistic, res.df1);
    return res;
}

// ---- Rank and SSE via SVD/QR for linear models ------------------------------

struct ModelFitSS {
    double sse{0.0};
    int rank{0};
};

inline ModelFitSS compute_design_sse(const Eigen::MatrixXd& X,
                                     const Eigen::VectorXd& y) {
    ModelFitSS out;
    if (X.rows() == 0 || y.size() != X.rows()) return out;
    if (X.cols() == 0) {
        out.sse = y.squaredNorm();
        out.rank = 0;
        return out;
    }
    Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(X);
    qr.setThreshold(1e-10);
    out.rank = static_cast<int>(qr.rank());
    const Eigen::VectorXd beta = qr.solve(y);
    const Eigen::VectorXd resid = y - X * beta;
    out.sse = resid.squaredNorm();
    return out;
}

inline Eigen::MatrixXd subset_columns(const Eigen::MatrixXd& X,
                                      const std::vector<int>& cols) {
    Eigen::MatrixXd sub(X.rows(), static_cast<Eigen::Index>(cols.size()));
    for (std::size_t j = 0; j < cols.size(); ++j) {
        sub.col(static_cast<Eigen::Index>(j)) = X.col(cols[j]);
    }
    return sub;
}

// Sum-to-zero coding row for factor with L levels: length L - 1
inline std::vector<double> sum_to_zero_code(int level_idx, int num_levels) {
    const int k = std::max(0, num_levels - 1);
    std::vector<double> code(static_cast<std::size_t>(k), 0.0);
    if (k == 0) return code;
    if (level_idx < k) {
        code[static_cast<std::size_t>(level_idx)] = 1.0;
    } else {
        std::fill(code.begin(), code.end(), -1.0);
    }
    return code;
}

// ---- Plot builders ----------------------------------------------------------

inline st::engine::PlotSpec make_boxplot_spec(
    const std::string& key,
    const std::string& title,
    const std::string& x_label,
    const std::string& y_label,
    const std::vector<std::string>& labels,
    const std::vector<std::vector<double>>& groups) {
    st::engine::PlotSpec plot;
    plot.key = key;
    plot.title = title;
    plot.kind = st::engine::PlotKind::BoxWhisker;
    plot.x_label = x_label;
    plot.y_label = y_label;
    plot.show_legend = false;

    st::engine::PlotSeries box;
    box.name = "Box & Whisker";
    box.kind = st::engine::PlotKind::BoxWhisker;
    box.color = "#2563EB";
    box.show_markers = true;

    st::engine::PlotSeries mean_pts;
    mean_pts.name = "Mean";
    mean_pts.kind = st::engine::PlotKind::Scatter;
    mean_pts.color = "#DC2626";
    mean_pts.marker_size = 6.0;
    mean_pts.show_markers = true;

    for (std::size_t i = 0; i < groups.size(); ++i) {
        const auto s = st::math::clean_and_sort(groups[i]);
        if (s.empty()) continue;
        const auto st = st::math::compute_summary_stats(s);
        const double xpos = static_cast<double>(i + 1);
        box.x.push_back(xpos);
        box.y.push_back(st.median);
        box.lower.push_back(st.q1);
        box.upper.push_back(st.q3);
        box.extra.push_back(st.median);
        box.labels.push_back(i < labels.size() ? labels[i] : std::to_string(i + 1));
        mean_pts.x.push_back(xpos);
        mean_pts.y.push_back(st.mean);
        mean_pts.labels.push_back(i < labels.size() ? labels[i] : std::to_string(i + 1));
    }
    plot.series.push_back(std::move(box));
    plot.series.push_back(std::move(mean_pts));
    return plot;
}

inline st::engine::PlotSeries make_histogram_series(
    const std::vector<double>& values,
    const std::string& name,
    const std::string& color,
    int nbins = 0) {
    st::engine::PlotSeries s;
    s.name = name;
    s.kind = st::engine::PlotKind::Histogram;
    s.color = color;
    const auto h = st::math::compute_histogram(values, nbins);
    s.x = h.midpoints;
    s.y.reserve(h.counts.size());
    for (std::size_t c : h.counts) s.y.push_back(static_cast<double>(c));
    return s;
}

inline st::engine::PlotSpec make_means_interval_plot(
    const std::string& key,
    const std::string& title,
    const std::string& x_label,
    const std::string& y_label,
    const std::vector<std::string>& labels,
    const std::vector<double>& means,
    const std::vector<double>& lowers,
    const std::vector<double>& uppers,
    double grand_mean = std::numeric_limits<double>::quiet_NaN()) {
    st::engine::PlotSpec plot;
    plot.key = key;
    plot.title = title;
    plot.kind = st::engine::PlotKind::ErrorBar;
    plot.x_label = x_label;
    plot.y_label = y_label;
    plot.show_legend = false;

    st::engine::PlotSeries s;
    s.name = "Means & Intervals";
    s.kind = st::engine::PlotKind::ErrorBar;
    s.color = "#2563EB";
    s.show_markers = true;
    for (std::size_t i = 0; i < means.size(); ++i) {
        s.x.push_back(static_cast<double>(i + 1));
        s.y.push_back(means[i]);
        s.lower.push_back(lowers[i]);
        s.upper.push_back(uppers[i]);
        s.labels.push_back(i < labels.size() ? labels[i] : std::to_string(i + 1));
    }
    plot.series.push_back(std::move(s));

    if (std::isfinite(grand_mean)) {
        st::engine::ReferenceLine rl;
        rl.horizontal = true;
        rl.value = grand_mean;
        rl.label = "Grand Mean";
        rl.color = "#64748B";
        rl.style = "dash";
        plot.ref_lines.push_back(std::move(rl));
    }
    return plot;
}

// Forward declarations of registration helpers from each translation unit
void register_compare_samples(st::engine::ProcedureRegistry& registry);
void register_compare_anova(st::engine::ProcedureRegistry& registry);
void register_compare_hyptest(st::engine::ProcedureRegistry& registry);
void register_compare_equiv(st::engine::ProcedureRegistry& registry);
void register_compare_misc(st::engine::ProcedureRegistry& registry);

}  // namespace st::proc::detail
