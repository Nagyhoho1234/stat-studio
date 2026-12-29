#pragma once
// =============================================================================
//  compare_common.hpp — shared internal helpers for proc_compare
// =============================================================================

#include "st/core/job.hpp"
#include "st/core/number.hpp"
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
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace st::proc::cmp_detail {

inline constexpr double kPi = 3.14159265358979323846;
inline constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
inline constexpr double kInf = std::numeric_limits<double>::infinity();

// ---- Formatting & cell helpers ----------------------------------------------

inline std::string fmt_num(double v, int digits = 6) {
    if (std::isnan(v)) return "n/a";
    if (std::isinf(v)) return v > 0.0 ? "Infinity" : "-Infinity";
    std::ostringstream oss;
    oss << std::setprecision(digits) << v;
    return oss.str();
}

inline std::string fmt_fixed(double v, int decimals = 4) {
    if (std::isnan(v)) return "n/a";
    if (std::isinf(v)) return v > 0.0 ? "Infinity" : "-Infinity";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(decimals) << v;
    return oss.str();
}

inline std::string fmt_pval(double p) {
    if (!std::isfinite(p)) return "not computable";
    if (p < 0.0001) return "< 0.0001";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4) << p;
    return oss.str();
}

inline st::engine::CellValue cell_num(double v) {
    if (std::isnan(v)) return std::monostate{};
    if (std::isinf(v)) return std::string(v > 0.0 ? "Infinity" : "-Infinity");
    return v;
}

inline st::engine::CellValue cell_int(int64_t v) {
    return v;
}

inline st::engine::CellValue cell_str(std::string s) {
    return s;
}

inline st::engine::CellValue cell_blank() {
    return std::monostate{};
}

// ---- Upper-tail probabilities and test statistics ----------------------------
//
// The tails are evaluated directly (never as 1 - cdf), so small p-values keep full relative accuracy.
// A statistic that cannot be computed is NaN; it is shown as a blank cell and never as p = 1.

enum class Tail { TwoSided, Greater, Less };

inline double t_upper(double t, double df) {
    if (std::isnan(t) || !(df > 0.0)) return kNaN;
    if (std::isinf(t)) return t > 0.0 ? 0.0 : 1.0;
    return st::math::t_sf(t, df);
}

inline double f_upper(double f, double df1, double df2) {
    if (std::isnan(f) || !(df1 > 0.0) || !(df2 > 0.0)) return kNaN;
    if (f <= 0.0) return 1.0;
    if (std::isinf(f)) return 0.0;
    return st::math::f_sf(f, df1, df2);
}

inline double chi2_upper(double x, double df) {
    if (std::isnan(x) || !(df > 0.0)) return kNaN;
    if (x <= 0.0) return 1.0;
    if (std::isinf(x)) return 0.0;
    return st::math::chi2_sf(x, df);
}

inline double normal_upper(double z) {
    if (std::isnan(z)) return kNaN;
    if (std::isinf(z)) return z > 0.0 ? 0.0 : 1.0;
    return st::math::normal_sf(z);
}

// Combine the two one-sided p-values P(X >= x) and P(X <= x).
inline double tail_p(double upper, double lower, Tail tail) {
    if (std::isnan(upper) || std::isnan(lower)) return kNaN;
    if (tail == Tail::Greater) return upper;
    if (tail == Tail::Less) return lower;
    return std::min(1.0, 2.0 * std::min(upper, lower));
}

inline double p_from_t(double t, double df, Tail tail) {
    return tail_p(t_upper(t, df), t_upper(-t, df), tail);
}
inline double p_from_z(double z, Tail tail) {
    return tail_p(normal_upper(z), normal_upper(-z), tail);
}
inline double p_from_f(double f, double df1, double df2, Tail tail) {
    if (std::isnan(f)) return kNaN;
    return tail_p(f_upper(f, df1, df2), std::isinf(f) ? 1.0 : st::math::f_cdf(f, df1, df2), tail);
}
inline double p_from_chi2(double x, double df, Tail tail) {
    if (std::isnan(x)) return kNaN;
    return tail_p(chi2_upper(x, df), std::isinf(x) ? 1.0 : st::math::chi2_cdf(x, df), tail);
}

// (difference / standard error). `scale` is the magnitude of the data, used to recognise a standard error
// or difference that is only rounding noise. Zero spread: +/-infinity if there is a difference, else NaN.
inline double t_ratio(double diff, double se, double scale) {
    const double tiny = 10.0 * std::numeric_limits<double>::epsilon() * std::abs(scale);
    if (std::isnan(diff) || std::isnan(se)) return kNaN;
    if (se > tiny) return diff / se;
    if (std::abs(diff) <= tiny) return kNaN;
    return diff > 0.0 ? kInf : -kInf;
}

// Sum of squares below which the variation is rounding noise for n values of magnitude max_abs.
inline double ss_noise(double n, double max_abs) {
    const double e = 1e-13 * max_abs;
    return n * e * e;
}

inline double max_abs(const std::vector<double>& v) {
    double m = 0.0;
    for (double x : v) m = std::max(m, std::abs(x));
    return m;
}

struct FTest {
    double f{kNaN};
    double p{kNaN};
};

inline FTest f_test(double ss_effect, double df_effect, double ss_error, double df_error, double noise) {
    FTest out;
    if (!(df_effect > 0.0) || !(df_error > 0.0) || std::isnan(ss_effect) || std::isnan(ss_error)) return out;
    if (ss_error > noise) {
        out.f = (ss_effect / df_effect) / (ss_error / df_error);
    } else if (ss_effect > noise) {
        out.f = kInf;
    } else {
        return out;
    }
    out.p = f_upper(out.f, df_effect, df_error);
    return out;
}

inline std::string decision_text(double p, double alpha) {
    if (std::isnan(p)) return "Not computable";
    return p < alpha ? "Reject H0" : "Do not reject H0";
}

inline std::string not_computable_note() {
    return "Blank entries could not be computed: the data show no variation to test against.";
}

// ---- Option helpers ---------------------------------------------------------

// Case-insensitive match of an enumerated option; an unknown value is an error, never a silent default.
inline st::core::Result<std::string> choice_option(const st::engine::ProcedureRequest& req,
                                                   const std::string& key,
                                                   const std::string& fallback,
                                                   const std::vector<std::string>& choices) {
    const std::string raw = req.option_str(key, fallback);
    auto lower = [](std::string v) {
        for (char& ch : v) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        return v;
    };
    for (const auto& c : choices) {
        if (lower(c) == lower(raw)) return c;
    }
    std::string list;
    for (const auto& c : choices) list += (list.empty() ? "" : ", ") + c;
    return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                key + " = '" + raw + "' is not valid. Choose one of: " + list);
}

inline st::core::Result<Tail> tail_option(const st::engine::ProcedureRequest& req) {
    auto c = choice_option(req, "Alternative", "two-sided", {"two-sided", "greater", "less"});
    if (!c) return c.error();
    if (*c == "greater") return Tail::Greater;
    if (*c == "less") return Tail::Less;
    return Tail::TwoSided;
}

inline st::math::Alternative rank_alternative(Tail t) {
    return t == Tail::Greater ? st::math::Alternative::Greater
                              : (t == Tail::Less ? st::math::Alternative::Less : st::math::Alternative::TwoSided);
}

inline std::string tail_name(Tail t) {
    return t == Tail::Greater ? "greater" : (t == Tail::Less ? "less" : "two-sided");
}

// True when the caller supplied a value (an option left at a null default counts as not supplied).
inline bool option_given(const st::engine::ProcedureRequest& req, const std::string& key) {
    if (!req.options.is_object()) return false;
    const auto it = req.options.find(key);
    return it != req.options.end() && !it->is_null() && !(it->is_string() && it->get<std::string>().empty());
}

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
    if (option_given(req, key)) {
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
    if (option_given(req, key)) {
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
    if (option_given(req, key)) {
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
        // Shortest text that round-trips, so distinct values never share a level.
        char buf[64];
        const auto res = std::to_chars(buf, buf + sizeof(buf), v);
        return std::string(buf, res.ptr);
    }
    return col.as_string(row);
}

// Display order of factor levels: ascending when every label is a number, otherwise unchanged.
inline std::vector<std::size_t> level_order(const std::vector<std::string>& labels) {
    std::vector<std::size_t> order(labels.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::vector<double> keys(labels.size(), 0.0);
    for (std::size_t i = 0; i < labels.size(); ++i) {
        const char* b = labels[i].data();
        const char* e = b + labels[i].size();
        const auto res = st::core::from_chars(b, e, keys[i]);
        if (res.ec != std::errc{} || res.ptr != e || b == e) return order;
    }
    std::stable_sort(order.begin(), order.end(),
                     [&](std::size_t a, std::size_t b) { return keys[a] < keys[b]; });
    return order;
}

inline std::vector<std::string> sorted_levels(const std::vector<std::string>& labels) {
    std::vector<std::string> out;
    out.reserve(labels.size());
    for (std::size_t i : level_order(labels)) out.push_back(labels[i]);
    return out;
}

// ---- Saved columns ----------------------------------------------------------

inline std::size_t sheet_rows(const st::model::DataBook& databook, const std::string& column_name) {
    std::size_t sheet = databook.active_sheet_index();
    if (databook.resolve_column(column_name, &sheet) == nullptr) return 0;
    return databook.sheet(sheet).row_count();
}

// One value per source row; rows that were excluded or incomplete are missing.
inline st::engine::SavedColumn make_saved(const std::string& key,
                                          const std::string& name,
                                          std::size_t total_rows,
                                          const std::vector<std::size_t>& rows,
                                          const std::vector<double>& values,
                                          const std::string& comment = {}) {
    std::vector<double> full(total_rows, kNaN);
    for (std::size_t i = 0; i < std::min(rows.size(), values.size()); ++i) {
        if (rows[i] < total_rows) full[rows[i]] = values[i];
    }
    return {key, st::model::Column::make_numeric(name, std::move(full), comment)};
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
    bool wide{false};                      // one column per sample instead of data + group columns
    std::vector<std::size_t> total_rows;   // sheet rows behind each sample column (one entry if not wide)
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
        // Numeric levels in ascending order; text levels stay in order of first appearance.
        const auto order = level_order(gd.labels);
        std::vector<std::size_t> remap(order.size(), 0);
        GroupedData sorted;
        sorted.response_name = gd.response_name;
        sorted.group_name = gd.group_name;
        sorted.total_rows = {sheet_rows(databook, dlist[0])};
        for (std::size_t i = 0; i < order.size(); ++i) {
            remap[order[i]] = i;
            sorted.labels.push_back(gd.labels[order[i]]);
            sorted.groups.push_back(std::move(gd.groups[order[i]]));
            sorted.rows.push_back(std::move(gd.rows[order[i]]));
        }
        sorted.all_values = std::move(gd.all_values);
        sorted.all_rows = std::move(gd.all_rows);
        for (std::size_t g : gd.all_group_idx) sorted.all_group_idx.push_back(remap[g]);
        return sorted;
    }

    if (dlist.size() >= 2) {
        gd.response_name = "Value";
        gd.group_name = "Sample";
        gd.wide = true;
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
            gd.total_rows.push_back(sheet_rows(databook, cname));
        }
        return gd;
    }

    return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                "Provide either Data + Group or at least 2 Data columns");
}

// ---- Statistical helper functions -------------------------------------------

inline double two_sample_ks_pvalue(double d_stat, std::size_t n1, std::size_t n2) {
    if (d_stat <= 0.0) return 1.0;
    if (n1 == 0 || n2 == 0) return kNaN;
    const double n_eff = (static_cast<double>(n1) * static_cast<double>(n2)) /
                         static_cast<double>(n1 + n2);
    const double sq = std::sqrt(n_eff);
    const double lam = sq * d_stat;  // large-sample distribution, as documented in the specification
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

// Composite 16-point Gauss-Legendre rule on [a, b]; nodes and weights are appended to x and w.
inline void gauss_nodes(double a, double b, int panels, std::vector<double>& x, std::vector<double>& w) {
    static constexpr std::array<double, 8> kGlX = {
        0.095012509837637440185, 0.281603550779258913230, 0.458016777657227386342, 0.617876244402643748447,
        0.755404408355003033895, 0.865631202387831743880, 0.944575023073232576078, 0.989400934991649932596};
    static constexpr std::array<double, 8> kGlW = {
        0.189450610455068496285, 0.182603415044923588867, 0.169156519395002538189, 0.149595988816576732081,
        0.124628971255533872052, 0.095158511682492784810, 0.062253523938647892863, 0.027152459411754094852};
    const double half = 0.5 * (b - a) / panels;
    for (int i = 0; i < panels; ++i) {
        const double mid = a + half * (2.0 * i + 1.0);
        for (std::size_t j = 0; j < kGlX.size(); ++j) {
            x.push_back(mid - half * kGlX[j]);
            w.push_back(half * kGlW[j]);
            x.push_back(mid + half * kGlX[j]);
            w.push_back(half * kGlW[j]);
        }
    }
}

// Quadrature rule for expectations over s = sqrt(chi-squared(df) / df), the ratio of a sample standard
// deviation to sigma: E g(s) = sum w[i] g(s[i]). Built in log(s), which stays smooth for any df.
// s_max cuts the range at a point beyond which g is zero, so that the rule never straddles the kink.
inline void sd_ratio_nodes(double df, std::vector<double>& s, std::vector<double>& w, double s_max = kInf) {
    const double a = 0.5 * std::log(st::math::chi2_quantile(1e-10, df) / df);
    const double b = std::min(std::log(s_max), 0.5 * std::log(st::math::chi2_quantile(1.0 - 1e-12, df) / df));
    if (!(b > a)) return;
    gauss_nodes(a, b, std::clamp(static_cast<int>(std::ceil((b - a) / 0.8)), 4, 32), s, w);
    const double log_c = std::log(2.0) + 0.5 * df * std::log(0.5 * df) - std::lgamma(0.5 * df);
    for (std::size_t i = 0; i < s.size(); ++i) {
        const double u = s[i];
        s[i] = std::exp(u);
        w[i] *= std::exp(log_c + df * u - 0.5 * df * s[i] * s[i]);  // f(s) ds = f(s) s du
    }
}

// Quantile of the studentized range of k means with df error degrees of freedom.
//   P(Q <= q) = Int f(s) W(q s) ds,   W(w) = k Int phi(z) [Phi(z + w) - Phi(z)]^(k-1) dz
// Both integrals use composite 16-point Gauss-Legendre rules; the outer one runs over log(s).
inline double studentized_range_quantile(double p, int k, double df) {
    if (k <= 1 || !(df > 0.0)) return kNaN;
    p = std::clamp(p, 1e-6, 1.0 - 1e-6);
    const bool inf_df = (!std::isfinite(df) || df > 1e5);
    if (k == 2) {
        const double u = 0.5 + 0.5 * p;
        return std::sqrt(2.0) * (inf_df ? st::math::normal_quantile(u) : st::math::t_quantile(u, df));
    }

    std::vector<double> z, zw;
    gauss_nodes(-8.0, 8.0, 8, z, zw);
    std::vector<double> z_cdf(z.size());
    for (std::size_t i = 0; i < z.size(); ++i) {
        z_cdf[i] = st::math::normal_cdf(z[i]);
        zw[i] *= st::math::normal_pdf(z[i]);
    }
    auto w_cdf = [&](double w) {
        double total = 0.0;
        for (std::size_t i = 0; i < z.size(); ++i) {
            total += zw[i] * std::pow(std::max(0.0, st::math::normal_cdf(z[i] + w) - z_cdf[i]), k - 1.0);
        }
        return static_cast<double>(k) * total;
    };

    std::vector<double> s, sw;
    if (!inf_df) sd_ratio_nodes(df, s, sw);
    auto cdf = [&](double q) {
        if (inf_df) return w_cdf(q);
        double acc = 0.0;
        for (std::size_t i = 0; i < s.size(); ++i) {
            if (sw[i] > 1e-18) acc += sw[i] * w_cdf(q * s[i]);
        }
        return acc;
    };

    // Illinois false position on a bracketing interval
    double lo = 0.0, f_lo = -p;
    double hi = 4.0, f_hi = cdf(hi) - p;
    while (f_hi < 0.0 && hi < 1e5) {
        lo = hi;
        f_lo = f_hi;
        hi *= 2.0;
        f_hi = cdf(hi) - p;
    }
    for (int iter = 0; iter < 80 && hi - lo > 1e-8 * hi; ++iter) {
        double mid = (iter % 4 == 3) ? 0.5 * (lo + hi) : hi - f_hi * (hi - lo) / (f_hi - f_lo);
        if (!(mid > lo && mid < hi)) mid = 0.5 * (lo + hi);
        const double fm = cdf(mid) - p;
        if (std::abs(fm) < 1e-13) return mid;
        if (fm < 0.0) {
            lo = mid;
            f_lo = fm;
            f_hi *= 0.5;
        } else {
            hi = mid;
            f_hi = fm;
            f_lo *= 0.5;
        }
    }
    return 0.5 * (lo + hi);
}

// Critical value for comparing k means with their overall mean (analysis of means). The k deviations have
// correlation -1/(k-1); for k = 2 they are equal and opposite, for k > 2 the Sidak bound on the multivariate
// t distribution is used (slightly conservative).
inline double anom_critical(double conf, std::size_t k, double df) {
    const double joint = (k <= 2) ? conf : std::pow(conf, 1.0 / static_cast<double>(k));
    const double u = 0.5 * (1.0 + joint);
    return std::isfinite(df) ? st::math::t_quantile(u, df) : st::math::normal_quantile(u);
}

struct VarianceTestResult {
    double statistic{kNaN};
    double df1{kNaN};
    double df2{kNaN};
    double p_value{kNaN};
};

inline VarianceTestResult levene_test(const std::vector<std::vector<double>>& groups,
                                      bool use_median = false) {
    VarianceTestResult res;
    std::vector<std::vector<double>> z_groups;
    double grand_sum = 0.0;
    double scale = 0.0;
    std::size_t total_n = 0;
    for (const auto& g : groups) {
        if (g.size() < 2) continue;
        scale = std::max(scale, max_abs(g));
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
    const auto ft = f_test(ss_between, res.df1, ss_within, res.df2, ss_noise(static_cast<double>(total_n), scale));
    res.statistic = ft.f;
    res.p_value = ft.p;
    return res;
}

inline VarianceTestResult bartlett_test(const std::vector<std::vector<double>>& groups) {
    VarianceTestResult res;
    std::vector<double> dfs;
    std::vector<double> vars;
    double df_total = 0.0;
    double sum_df_var = 0.0;
    std::size_t zero_groups = 0;
    for (const auto& g : groups) {
        if (g.size() < 2) continue;
        const auto st = st::math::compute_summary_stats(g);
        if (st.count < 2) continue;
        const double df_i = static_cast<double>(st.count - 1);
        dfs.push_back(df_i);
        const double noise = ss_noise(static_cast<double>(st.count), max_abs(g));
        if (st.variance * df_i <= noise) ++zero_groups;
        vars.push_back(st.variance);
        df_total += df_i;
        sum_df_var += df_i * st.variance;
    }
    const std::size_t k = dfs.size();
    if (k < 2 || df_total <= 0.0) return res;
    const double sp2 = sum_df_var / df_total;
    res.df1 = static_cast<double>(k - 1);
    if (zero_groups == k) return res;
    if (zero_groups > 0) {  // a constant group next to a varying one: the variances cannot be equal
        res.statistic = kInf;
        res.p_value = 0.0;
        return res;
    }
    double sum_log = 0.0;
    double sum_inv_df = 0.0;
    for (std::size_t i = 0; i < k; ++i) {
        sum_log += dfs[i] * std::log(vars[i]);
        sum_inv_df += 1.0 / dfs[i];
    }
    const double num = df_total * std::log(sp2) - sum_log;
    const double c = 1.0 + (1.0 / (3.0 * static_cast<double>(k - 1))) * (sum_inv_df - 1.0 / df_total);
    res.statistic = std::max(0.0, num / c);
    res.p_value = chi2_upper(res.statistic, res.df1);
    return res;
}

// ---- Rank-revealing least squares for linear models --------------------------
//
// Columns enter in order. A column that is a linear combination of earlier ones is aliased and skipped, so the
// residual never involves a division by a near-zero pivot, and the squared projections of y give the
// sequential (Type I) sums of squares directly. The design is first reduced to a small triangular matrix by
// blocked Householder QR; only a rank-deficient one then needs the column-by-column pass (Gram-Schmidt,
// orthogonalised twice).

struct LinearFit {
    int n{0};
    int rank{0};
    std::vector<int> kept;          // independent columns, in order
    std::vector<int> aliased;       // dependent columns
    Eigen::MatrixXd alias_coef;     // rank x aliased: X_aliased = X_kept * alias_coef
    Eigen::VectorXd effects;        // Q'y, one entry per kept column
    Eigen::VectorXd fitted;
    Eigen::VectorXd residuals;
    double sse{0.0};
    Eigen::MatrixXd reduced_X;      // small matrix with the same column geometry as X
    Eigen::VectorXd reduced_y;      // y in the same coordinates (the rest of y is pure residual)
    double reduced_sse{0.0};        // residual sum of squares of reduced_y on reduced_X
    Eigen::VectorXd beta;           // zero for aliased columns
    Eigen::MatrixXd xtx_inv;        // zero rows/columns for aliased columns

    // A linear combination x0'beta is estimable when it does not depend on how aliased columns are resolved.
    [[nodiscard]] bool estimable(const Eigen::VectorXd& x0) const {
        for (std::size_t a = 0; a < aliased.size(); ++a) {
            double implied = 0.0;
            double size = std::abs(x0(aliased[a]));
            for (std::size_t j = 0; j < kept.size(); ++j) {
                const double term = alias_coef(static_cast<Eigen::Index>(j), static_cast<Eigen::Index>(a)) * x0(kept[j]);
                implied += term;
                size += std::abs(term);
            }
            if (std::abs(implied - x0(aliased[a])) > 1e-7 * size) return false;
        }
        return true;
    }
};

inline LinearFit fit_linear(const Eigen::MatrixXd& X, const Eigen::VectorXd& y, bool with_coefficients,
                            const st::core::JobContext& job) {
    LinearFit out;
    const Eigen::Index n = X.rows();
    const Eigen::Index p = X.cols();
    out.n = static_cast<int>(n);
    const Eigen::Index m = std::min(n, p);
    const Eigen::VectorXd norms = X.colwise().norm().transpose();
    const Eigen::HouseholderQR<Eigen::MatrixXd> qr(X);
    job.throw_if_cancelled();
    out.reduced_X = qr.matrixQR().topRows(m).template triangularView<Eigen::Upper>();
    Eigen::VectorXd rotated = qr.householderQ().adjoint() * y;
    out.reduced_y = rotated.head(m);

    Eigen::MatrixXd R;
    Eigen::Index r = 0;
    bool full_rank = (p <= n);
    for (Eigen::Index j = 0; j < p && full_rank; ++j) full_rank = std::abs(out.reduced_X(j, j)) > 1e-9 * norms(j);
    if (full_rank) {
        r = p;
        R = out.reduced_X;
        for (Eigen::Index j = 0; j < p; ++j) out.kept.push_back(static_cast<int>(j));
        out.effects = out.reduced_y;
        rotated.head(p).setZero();
    } else {
        Eigen::MatrixXd Q(m, m);
        R = Eigen::MatrixXd::Zero(m, p);
        for (Eigen::Index j = 0; j < p; ++j) {
            job.throw_if_cancelled();
            Eigen::VectorXd v = out.reduced_X.col(j);
            for (int pass = 0; pass < 2 && r > 0; ++pass) {
                const Eigen::VectorXd c = Q.leftCols(r).transpose() * v;
                v.noalias() -= Q.leftCols(r) * c;
                R.col(j).head(r) += c;
            }
            const double norm = v.norm();
            if (r == m || !(norm > 1e-9 * norms(j))) {
                out.aliased.push_back(static_cast<int>(j));
                continue;
            }
            Q.col(r) = v / norm;
            R(r, j) = norm;
            out.kept.push_back(static_cast<int>(j));
            ++r;
        }
        out.effects = Eigen::VectorXd::Zero(r);
        for (int pass = 0; pass < 2 && r > 0; ++pass) {
            const Eigen::VectorXd c = Q.leftCols(r).transpose() * rotated.head(m);
            rotated.head(m).noalias() -= Q.leftCols(r) * c;
            out.effects += c;
        }
    }
    out.rank = static_cast<int>(r);
    out.reduced_sse = rotated.head(m).squaredNorm();
    out.residuals = qr.householderQ() * rotated;
    out.fitted = y - out.residuals;
    out.sse = out.residuals.squaredNorm();
    if (!with_coefficients) return out;

    Eigen::MatrixXd Rk(r, r);
    for (Eigen::Index j = 0; j < r; ++j) Rk.col(j) = R.col(out.kept[static_cast<std::size_t>(j)]).head(r);
    const auto tri = Rk.triangularView<Eigen::Upper>();
    const Eigen::VectorXd b = tri.solve(out.effects);
    const Eigen::MatrixXd Ri = tri.solve(Eigen::MatrixXd::Identity(r, r));
    const Eigen::MatrixXd V = Ri * Ri.transpose();
    out.beta = Eigen::VectorXd::Zero(p);
    out.xtx_inv = Eigen::MatrixXd::Zero(p, p);
    for (Eigen::Index i = 0; i < r; ++i) {
        const int ci = out.kept[static_cast<std::size_t>(i)];
        out.beta(ci) = b(i);
        for (Eigen::Index j = 0; j < r; ++j) out.xtx_inv(ci, out.kept[static_cast<std::size_t>(j)]) = V(i, j);
    }
    out.alias_coef.resize(r, static_cast<Eigen::Index>(out.aliased.size()));
    for (std::size_t a = 0; a < out.aliased.size(); ++a) {
        out.alias_coef.col(static_cast<Eigen::Index>(a)) = tri.solve(R.col(out.aliased[a]).head(r));
    }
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

// One box per group: lower/upper = quartiles, extra = median, y = mean, size/z = whisker ends. Whiskers reach the
// most extreme values within 1.5 interquartile ranges of the box; values beyond them are listed as outside points.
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

    st::engine::PlotSeries outside;
    outside.name = "Outside points";
    outside.kind = st::engine::PlotKind::Scatter;
    outside.color = "#2563EB";

    for (std::size_t i = 0; i < groups.size(); ++i) {
        const auto s = st::math::clean_and_sort(groups[i]);
        if (s.empty()) continue;
        const auto st = st::math::compute_summary_stats(s);
        const double xpos = static_cast<double>(box.x.size() + 1);
        const double reach = 1.5 * (st.q3 - st.q1);
        double whisker_low = st.q1, whisker_high = st.q3;
        for (double v : s) {
            if (v < st.q1 - reach || v > st.q3 + reach) {
                outside.x.push_back(xpos);
                outside.y.push_back(v);
            } else {
                whisker_low = std::min(whisker_low, v);
                whisker_high = std::max(whisker_high, v);
            }
        }
        box.x.push_back(xpos);
        box.y.push_back(st.mean);
        box.size.push_back(whisker_low);
        box.z.push_back(whisker_high);
        box.lower.push_back(st.q1);
        box.upper.push_back(st.q3);
        box.extra.push_back(st.median);
        box.labels.push_back(i < labels.size() ? labels[i] : std::to_string(i + 1));
        mean_pts.x.push_back(xpos);
        mean_pts.y.push_back(st.mean);
        mean_pts.labels.push_back(i < labels.size() ? labels[i] : std::to_string(i + 1));
    }
    plot.series.push_back(std::move(box));
    if (!outside.x.empty()) plot.series.push_back(std::move(outside));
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

// Smallest n in [lo, cap] with ok(n), for a condition that stays true once it holds (doubling + bisection).
template <class Pred>
st::core::Result<int> smallest_n(int lo, int cap, st::core::JobContext& job, Pred ok) {
    using st::core::ErrorCode;
    using st::core::make_error;
    int below = lo - 1;
    int n = lo;
    int step = 1;
    while (!ok(n)) {
        if (job.is_cancelled()) return make_error(ErrorCode::Cancelled, "Cancelled");
        if (n >= cap) {
            return make_error(ErrorCode::InvalidArgument,
                              "The required sample size is more than " + std::to_string(cap) +
                              ". Relax the target or look for a larger difference.");
        }
        below = n;
        n = std::min(cap, n + step);
        step *= 2;
    }
    while (n - below > 1) {
        if (job.is_cancelled()) return make_error(ErrorCode::Cancelled, "Cancelled");
        const int mid = below + (n - below) / 2;
        (ok(mid) ? n : below) = mid;
    }
    return n;
}

// Analysis of means: table and chart comparing each value with the overall one. half_width[i] is the
// distance of sample i's decision limits from the centre line, so it follows that sample's own size.
inline void add_anom(st::engine::ProcedureOutput& out,
                     bool want_table,
                     bool want_plot,
                     const std::string& what,
                     double conf_pct,
                     double center,
                     const std::vector<std::string>& labels,
                     const std::vector<double>& sizes,
                     const std::vector<double>& values,
                     const std::vector<double>& half_width,
                     double floor_limit = -kInf,
                     double ceil_limit = kInf) {
    std::vector<double> x, lo, hi;
    int beyond = 0;
    st::engine::TableOutput t;
    t.key = "anom";
    t.title = "Analysis of Means (" + fmt_num(conf_pct, 4) + "% Decision Limits)";
    t.headers = {"Sample", "Size", what, "LDL", "UDL", "Beyond Limits"};
    for (std::size_t i = 0; i < values.size(); ++i) {
        x.push_back(static_cast<double>(i + 1));
        lo.push_back(std::max(floor_limit, center - half_width[i]));
        hi.push_back(std::min(ceil_limit, center + half_width[i]));
        const bool out_of_limits = values[i] < lo[i] || values[i] > hi[i];
        if (out_of_limits) ++beyond;
        t.rows.push_back({cell_str(labels[i]), cell_num(sizes[i]), cell_num(values[i]), cell_num(lo[i]),
                          cell_num(hi[i]), cell_str(out_of_limits ? "*" : "")});
    }
    t.footnotes.push_back("Centerline = " + fmt_num(center) + ". Samples beyond limits: " + std::to_string(beyond) + ".");
    out.scalars["anom_beyond"] = beyond;
    if (want_table) out.tables.push_back(std::move(t));
    if (!want_plot) return;

    st::engine::PlotSpec p;
    p.key = "anom_plot";
    p.title = "ANOM Plot (" + fmt_num(conf_pct, 4) + "% Decision Limits)";
    p.kind = st::engine::PlotKind::ControlChart;
    p.x_label = "Sample";
    p.y_label = what;
    st::engine::PlotSeries pts;
    pts.name = what;
    pts.kind = st::engine::PlotKind::Scatter;
    pts.color = "#2563EB";
    pts.marker_size = 7.0;
    pts.x = x;
    pts.y = values;
    pts.labels = labels;
    p.series.push_back(std::move(pts));
    p.ref_lines.push_back({true, center, "Centerline", "#0F172A", "solid"});
    const bool equal = std::all_of(sizes.begin(), sizes.end(), [&](double v) { return v == sizes.front(); });
    if (equal) {
        p.ref_lines.push_back({true, hi.front(), "UDL", "#DC2626", "dash"});
        p.ref_lines.push_back({true, lo.front(), "LDL", "#DC2626", "dash"});
    } else {
        for (const auto& [name, lim] : {std::pair{"UDL", &hi}, std::pair{"LDL", &lo}}) {
            st::engine::PlotSeries s;
            s.name = name;
            s.kind = st::engine::PlotKind::Line;
            s.color = "#DC2626";
            s.line_style = "dash";
            s.show_line = true;
            s.show_markers = false;
            s.x = x;
            s.y = *lim;
            p.series.push_back(std::move(s));
        }
    }
    out.plots.push_back(std::move(p));
}

// Forward declarations of registration helpers from each translation unit
void register_compare_samples(st::engine::ProcedureRegistry& registry);
void register_compare_anova(st::engine::ProcedureRegistry& registry);
void register_compare_hyptest(st::engine::ProcedureRegistry& registry);
void register_compare_equiv(st::engine::ProcedureRegistry& registry);
void register_compare_misc(st::engine::ProcedureRegistry& registry);

}  // namespace st::proc::detail
