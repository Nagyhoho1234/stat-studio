#include "describe_helpers.hpp"

#include <boost/math/distributions/non_central_t.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>

namespace st::proc::detail {

std::string fmt_num(double v, int sig) {
    if (!std::isfinite(v)) return "N/A";
    std::ostringstream oss;
    oss << std::setprecision(sig) << v;
    return oss.str();
}

double normalize_conf_level(double raw, double fallback_frac) {
    if (!std::isfinite(raw) || raw <= 0.0) return fallback_frac;
    if (raw > 1.0 && raw < 100.0) return raw / 100.0;
    if (raw > 0.0 && raw < 1.0) return raw;
    return fallback_frac;
}

std::string to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char ch : s) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    return out;
}

st::core::Result<NumericColumnData> extract_numeric_column(
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request,
    const std::string& col_name) {
    if (col_name.empty()) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Required numeric column name is empty");
    }
    const auto* col = databook.resolve_column(col_name);
    if (!col) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Column not found: " + col_name);
    }
    if (col->type == st::model::ColumnType::Text) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Column is not numeric: " + col->name);
    }
    NumericColumnData out;
    out.name = col->name;
    out.units = col->units;
    out.total_rows = col->size();
    out.values.reserve(out.total_rows);
    out.row_indices.reserve(out.total_rows);
    for (std::size_t r = 0; r < out.total_rows; ++r) {
        if (request.is_row_excluded(r)) continue;
        const double v = col->as_double(r);
        if (st::core::is_finite_data(v)) {
            out.values.push_back(v);
            out.row_indices.push_back(r);
        } else {
            ++out.missing_count;
        }
    }
    return out;
}

st::core::Result<MultiNumericData> extract_multi_numeric(
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request,
    const std::vector<std::string>& col_names) {
    if (col_names.empty()) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "At least one numeric column is required");
    }
    std::vector<const st::model::Column*> ptrs;
    ptrs.reserve(col_names.size());
    std::size_t max_rows = 0;
    MultiNumericData out;
    for (const auto& name : col_names) {
        const auto* col = databook.resolve_column(name);
        if (!col) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "Column not found: " + name);
        }
        if (col->type == st::model::ColumnType::Text) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "Column is not numeric: " + col->name);
        }
        ptrs.push_back(col);
        out.names.push_back(col->name);
        max_rows = std::max(max_rows, col->size());
    }
    out.total_rows = max_rows;
    out.cols.resize(ptrs.size());
    for (std::size_t r = 0; r < max_rows; ++r) {
        if (request.is_row_excluded(r)) continue;
        bool ok = true;
        for (const auto* col : ptrs) {
            if (r >= col->size() || !st::core::is_finite_data(col->as_double(r))) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            ++out.dropped_rows;
            continue;
        }
        out.row_indices.push_back(r);
        for (std::size_t j = 0; j < ptrs.size(); ++j) {
            out.cols[j].push_back(ptrs[j]->as_double(r));
        }
    }
    return out;
}

st::core::Result<CategoryColumnData> extract_category_column(
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request,
    const std::string& col_name) {
    if (col_name.empty()) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Required column name is empty");
    }
    const auto* col = databook.resolve_column(col_name);
    if (!col) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Column not found: " + col_name);
    }
    CategoryColumnData out;
    out.name = col->name;
    const std::size_t nrows = col->size();
    out.values.reserve(nrows);
    out.row_indices.reserve(nrows);
    for (std::size_t r = 0; r < nrows; ++r) {
        if (request.is_row_excluded(r)) continue;
        if (col->is_missing(r)) {
            ++out.missing_count;
            continue;
        }
        out.values.push_back(col->as_string(r));
        out.row_indices.push_back(r);
    }
    return out;
}

st::core::Result<PairedCategoryData> extract_contingency(
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request,
    const std::string& row_col_name,
    const std::string& col_col_name,
    const std::string& freq_col_name) {
    const auto* rcol = databook.resolve_column(row_col_name);
    const auto* ccol = databook.resolve_column(col_col_name);
    if (!rcol) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Row variable column not found: " + row_col_name);
    }
    if (!ccol) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Column variable column not found: " + col_col_name);
    }
    const st::model::Column* fcol = nullptr;
    if (!freq_col_name.empty()) {
        fcol = databook.resolve_column(freq_col_name);
        if (!fcol || fcol->type == st::model::ColumnType::Text) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "Invalid frequency column: " + freq_col_name);
        }
    }
    PairedCategoryData out;
    out.row_name = rcol->name;
    out.col_name = ccol->name;
    const std::size_t nrows = std::min(rcol->size(), ccol->size());
    std::map<std::string, std::size_t> rmap;
    std::map<std::string, std::size_t> cmap;
    std::vector<double> wts;
    for (std::size_t r = 0; r < nrows; ++r) {
        if (request.is_row_excluded(r)) continue;
        if (rcol->is_missing(r) || ccol->is_missing(r)) continue;
        double w = 1.0;
        if (fcol) {
            if (r >= fcol->size()) continue;
            w = fcol->as_double(r);
            if (!st::core::is_finite_data(w) || w < 0.0) continue;
        }
        const std::string rv = rcol->as_string(r);
        const std::string cv = ccol->as_string(r);
        out.row_vals.push_back(rv);
        out.col_vals.push_back(cv);
        wts.push_back(w);
        rmap.try_emplace(rv, 0);
        cmap.try_emplace(cv, 0);
    }
    if (out.row_vals.empty()) {
        return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                    "No complete paired observations found");
    }
    std::size_t ri = 0;
    for (auto& [k, idx] : rmap) {
        idx = ri++;
        out.row_levels.push_back(k);
    }
    std::size_t ci = 0;
    for (auto& [k, idx] : cmap) {
        idx = ci++;
        out.col_levels.push_back(k);
    }
    out.counts = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(out.row_levels.size()),
                                       static_cast<Eigen::Index>(out.col_levels.size()));
    for (std::size_t i = 0; i < out.row_vals.size(); ++i) {
        const auto r_idx = static_cast<Eigen::Index>(rmap[out.row_vals[i]]);
        const auto c_idx = static_cast<Eigen::Index>(cmap[out.col_vals[i]]);
        out.counts(r_idx, c_idx) += wts[i];
        out.total += wts[i];
    }
    return out;
}

st::core::Result<GroupedData> extract_grouped_numeric(
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request,
    const std::string& data_col_name,
    const std::string& group_col_name) {
    const auto* dcol = databook.resolve_column(data_col_name);
    const auto* gcol = databook.resolve_column(group_col_name);
    if (!dcol || dcol->type == st::model::ColumnType::Text) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Invalid numeric data column: " + data_col_name);
    }
    if (!gcol) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Group column not found: " + group_col_name);
    }
    GroupedData out;
    out.data_name = dcol->name;
    out.group_name = gcol->name;
    const std::size_t nrows = std::min(dcol->size(), gcol->size());
    for (std::size_t r = 0; r < nrows; ++r) {
        if (request.is_row_excluded(r)) continue;
        const double v = dcol->as_double(r);
        if (!st::core::is_finite_data(v) || gcol->is_missing(r)) {
            ++out.missing_count;
            continue;
        }
        const std::string grp = gcol->as_string(r);
        out.groups[grp].push_back(v);
    }
    out.group_order.reserve(out.groups.size());
    for (const auto& [k, unused_vals] : out.groups) {
        (void)unused_vals;
        out.group_order.push_back(k);
    }
    if (out.groups.empty()) {
        return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                    "No valid grouped observations found");
    }
    return out;
}

// ---- Shapiro-Wilk (Royston AS R94 approximation) ---------------------------
namespace {
double poly_eval(const std::initializer_list<double>& coeffs, double x) {
    double acc = 0.0;
    for (double c : coeffs) acc = acc * x + c;
    return acc;
}
}  // namespace

NormalityResult shapiro_wilk_test(const std::vector<double>& raw) {
    NormalityResult res;
    const auto x = st::math::clean_and_sort(raw);
    const std::size_t n = x.size();
    if (n < 3 || n > 5000) return res;
    const double nd = static_cast<double>(n);

    const double mean = std::accumulate(x.begin(), x.end(), 0.0) / nd;
    double ss = 0.0;
    for (double v : x) {
        const double d = v - mean;
        ss += d * d;
    }
    if (ss <= 0.0) {
        res.stat = 1.0;
        res.p_value = 0.0;
        res.valid = true;
        return res;
    }

    const std::size_t half = n / 2;
    std::vector<double> m(n, 0.0);
    double m_ss = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double prob = (static_cast<double>(i + 1) - 0.375) / (nd + 0.25);
        m[i] = st::math::normal_quantile(prob);
        m_ss += m[i] * m[i];
    }

    std::vector<double> a(n, 0.0);
    if (n == 3) {
        const double s = std::sqrt(0.5);
        a[0] = -s;
        a[2] = s;
    } else {
        const double u = 1.0 / std::sqrt(nd);
        const double inv_sqrt_m = 1.0 / std::sqrt(m_ss);
        const double an = poly_eval({-2.706056, 4.434685, -2.071190, -0.147981, 0.221157, m[n - 1] * inv_sqrt_m}, u);
        a[n - 1] = an;
        a[0] = -an;
        double phi = 0.0;
        if (n <= 5) {
            phi = (m_ss - 2.0 * m[n - 1] * m[n - 1]) / (1.0 - 2.0 * an * an);
        } else {
            const double an1 = poly_eval({-3.582633, 5.682633, -1.752461, -0.293762, 0.042981, m[n - 2] * inv_sqrt_m}, u);
            a[n - 2] = an1;
            a[1] = -an1;
            phi = (m_ss - 2.0 * m[n - 1] * m[n - 1] - 2.0 * m[n - 2] * m[n - 2]) /
                  (1.0 - 2.0 * an * an - 2.0 * an1 * an1);
        }
        const double sqrt_phi = (phi > 0.0) ? std::sqrt(phi) : 1.0;
        const std::size_t start_i = (n <= 5) ? 1 : 2;
        for (std::size_t i = start_i; i < n - start_i; ++i) {
            a[i] = m[i] / sqrt_phi;
        }
    }

    double num = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        num += a[i] * x[i];
    }
    double W = (num * num) / ss;
    W = std::clamp(W, 0.0, 1.0);
    res.stat = W;
    res.valid = true;
    (void)half;

    if (W >= 1.0 - 1e-12) {
        res.p_value = 1.0;
        return res;
    }

    // Royston p-value transformation
    double z = 0.0;
    if (n == 3) {
        constexpr double stqr = 1.0471975511965976;  // pi/3
        const double p = (6.0 / kPi) * (std::asin(std::sqrt(W)) - stqr);
        res.p_value = std::clamp(p, 0.0, 1.0);
        return res;
    } else if (n <= 11) {
        const double gamma = 0.459 * nd - 2.273;
        const double lw = std::log(std::max(1.0 - W, 1e-15));
        if (gamma <= lw) {
            res.p_value = 0.0;
            return res;
        }
        const double y = -std::log(gamma - lw);
        const double mu = poly_eval({-0.0006714, 0.025054, -0.39978, 0.5440}, nd);
        const double sigma = std::exp(poly_eval({-0.0020322, 0.062767, -0.77857, 1.3822}, nd));
        z = (y - mu) / std::max(sigma, 1e-12);
    } else {
        const double ln = std::log(nd);
        const double y = std::log(std::max(1.0 - W, 1e-15));
        const double mu = poly_eval({0.0038915, -0.083751, -0.31082, -1.5861}, ln);
        const double sigma = std::exp(poly_eval({0.0030302, -0.082676, -0.4803}, ln));
        z = (y - mu) / std::max(sigma, 1e-12);
    }
    res.p_value = std::clamp(1.0 - st::math::normal_cdf(z), 0.0, 1.0);
    return res;
}

NormalityResult anderson_darling_normal_test(const std::vector<double>& raw) {
    NormalityResult res;
    const auto x = st::math::clean_and_sort(raw);
    const std::size_t n = x.size();
    if (n < 5) return res;
    const auto s = st::math::compute_summary_stats(x);
    if (s.stddev <= 0.0) return res;
    const double nd = static_cast<double>(n);
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double f1 = std::clamp(st::math::normal_cdf(x[i], s.mean, s.stddev), 1e-15, 1.0 - 1e-15);
        const double f2 = std::clamp(st::math::normal_cdf(x[n - 1 - i], s.mean, s.stddev), 1e-15, 1.0 - 1e-15);
        sum += (2.0 * static_cast<double>(i) + 1.0) * (std::log(f1) + std::log(1.0 - f2));
    }
    const double a2 = std::max(0.0, -nd - sum / nd);
    const double a2_star = a2 * (1.0 + 0.75 / nd + 2.25 / (nd * nd));
    double p = 1.0;
    if (a2_star >= 0.6) {
        p = std::exp(1.2937 - 5.709 * a2_star + 0.0186 * a2_star * a2_star);
    } else if (a2_star > 0.34) {
        p = std::exp(0.9177 - 4.279 * a2_star - 1.38 * a2_star * a2_star);
    } else if (a2_star > 0.2) {
        p = 1.0 - std::exp(-8.318 + 42.796 * a2_star - 59.938 * a2_star * a2_star);
    } else {
        p = 1.0 - std::exp(-13.436 + 101.14 * a2_star - 223.73 * a2_star * a2_star);
    }
    res.stat = a2;
    res.aux = a2_star;
    res.p_value = std::clamp(p, 0.0, 1.0);
    res.valid = true;
    return res;
}

Chi2IndepResult compute_chi2_independence(const Eigen::MatrixXd& obs) {
    Chi2IndepResult res;
    const Eigen::Index r = obs.rows();
    const Eigen::Index c = obs.cols();
    if (r < 2 || c < 2) return res;
    const Eigen::VectorXd row_sums = obs.rowwise().sum();
    const Eigen::VectorXd col_sums = obs.colwise().sum();
    const double total = row_sums.sum();
    if (total <= 0.0) return res;

    res.expected = Eigen::MatrixXd::Zero(r, c);
    res.std_residuals = Eigen::MatrixXd::Zero(r, c);
    double chi2 = 0.0;
    double yates = 0.0;
    for (Eigen::Index i = 0; i < r; ++i) {
        for (Eigen::Index j = 0; j < c; ++j) {
            const double e = (row_sums(i) * col_sums(j)) / total;
            res.expected(i, j) = e;
            if (e > 0.0) {
                const double d = obs(i, j) - e;
                chi2 += (d * d) / e;
                res.std_residuals(i, j) = d / std::sqrt(e);
                const double dy = std::max(0.0, std::abs(d) - 0.5);
                yates += (dy * dy) / e;
            }
        }
    }
    res.chi2 = chi2;
    res.df = static_cast<double>((r - 1) * (c - 1));
    res.p_value = std::clamp(1.0 - st::math::chi2_cdf(chi2, res.df), 0.0, 1.0);
    const double kmin = static_cast<double>(std::min(r - 1, c - 1));
    res.cramers_v = (kmin > 0.0) ? std::sqrt(chi2 / (total * kmin)) : 0.0;
    res.phi = std::sqrt(chi2 / total);
    res.contingency_coeff = std::sqrt(chi2 / (chi2 + total));
    if (r == 2 && c == 2) {
        res.yates_chi2 = yates;
        res.yates_p_value = std::clamp(1.0 - st::math::chi2_cdf(yates, 1.0), 0.0, 1.0);
    }
    return res;
}

namespace {
double log_factorial(std::int64_t n) {
    return std::lgamma(static_cast<double>(n) + 1.0);
}
double hypergeom_pmf(std::int64_t x, std::int64_t r1, std::int64_t r2, std::int64_t c1, std::int64_t n) {
    const double lp = log_factorial(r1) + log_factorial(r2) + log_factorial(c1) + log_factorial(n - c1)
                      - log_factorial(n) - log_factorial(x) - log_factorial(r1 - x)
                      - log_factorial(c1 - x) - log_factorial(r2 - c1 + x);
    return std::exp(lp);
}
}  // namespace

Fisher2x2Result compute_fisher_exact_2x2(std::int64_t a, std::int64_t b,
                                         std::int64_t c, std::int64_t d) {
    Fisher2x2Result res;
    if (a < 0 || b < 0 || c < 0 || d < 0) return res;
    const std::int64_t r1 = a + b;
    const std::int64_t r2 = c + d;
    const std::int64_t c1 = a + c;
    const std::int64_t n = r1 + r2;
    if (n == 0) return res;

    const std::int64_t xmin = std::max<std::int64_t>(0, c1 - r2);
    const std::int64_t xmax = std::min(r1, c1);
    const double p_obs = hypergeom_pmf(a, r1, r2, c1, n);
    double p_left = 0.0, p_right = 0.0, p_two = 0.0;
    for (std::int64_t x = xmin; x <= xmax; ++x) {
        const double px = hypergeom_pmf(x, r1, r2, c1, n);
        if (x <= a) p_left += px;
        if (x >= a) p_right += px;
        if (px <= p_obs * (1.0 + 1e-12)) p_two += px;
    }
    res.p_left = std::clamp(p_left, 0.0, 1.0);
    res.p_right = std::clamp(p_right, 0.0, 1.0);
    res.p_two_sided = std::clamp(p_two, 0.0, 1.0);
    if (b * c > 0) {
        res.odds_ratio = static_cast<double>(a * d) / static_cast<double>(b * c);
    } else if (a * d > 0) {
        res.odds_ratio = std::numeric_limits<double>::infinity();
    } else {
        res.odds_ratio = 0.0;
    }
    return res;
}

GrubbsTestResult compute_grubbs_test(const std::vector<double>& raw, double alpha) {
    GrubbsTestResult res;
    std::vector<double> vals;
    std::vector<std::size_t> orig_idx;
    for (std::size_t i = 0; i < raw.size(); ++i) {
        if (st::core::is_finite_data(raw[i])) {
            vals.push_back(raw[i]);
            orig_idx.push_back(i);
        }
    }
    const std::size_t n = vals.size();
    if (n < 3) return res;
    const auto s = st::math::compute_summary_stats(vals);
    if (s.stddev <= 0.0) return res;

    double max_abs = -1.0;
    std::size_t best_pos = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const double d = std::abs(vals[i] - s.mean);
        if (d > max_abs) {
            max_abs = d;
            best_pos = i;
        }
    }
    const double nd = static_cast<double>(n);
    const double g = max_abs / s.stddev;
    res.g_stat = g;
    res.index = orig_idx[best_pos];
    res.value = vals[best_pos];
    res.valid = true;

    const double df = nd - 2.0;
    const double t_crit = st::math::t_quantile(1.0 - alpha / (2.0 * nd), df);
    res.g_crit = ((nd - 1.0) / std::sqrt(nd)) * std::sqrt((t_crit * t_crit) / (df + t_crit * t_crit));

    const double denom = (nd - 1.0) * (nd - 1.0) / nd - g * g;
    if (denom <= 0.0) {
        res.p_value = 0.0;
    } else {
        const double t_sq = (df * g * g) / denom;
        const double t_abs = std::sqrt(std::max(0.0, t_sq));
        const double p_one = 1.0 - st::math::t_cdf(t_abs, df);
        res.p_value = std::clamp(2.0 * nd * p_one, 0.0, 1.0);
    }
    return res;
}

DixonTestResult compute_dixon_q_test(const std::vector<double>& raw) {
    DixonTestResult res;
    struct Item { double val; std::size_t idx; };
    std::vector<Item> items;
    for (std::size_t i = 0; i < raw.size(); ++i) {
        if (st::core::is_finite_data(raw[i])) {
            items.push_back({raw[i], i});
        }
    }
    const std::size_t n = items.size();
    if (n < 3) return res;
    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.val < b.val; });
    const double range = items.back().val - items.front().val;
    if (range <= 0.0) return res;

    const double q_lo = (items[1].val - items[0].val) / range;
    const double q_hi = (items[n - 1].val - items[n - 2].val) / range;
    if (q_hi >= q_lo) {
        res.q_stat = q_hi;
        res.index = items[n - 1].idx;
        res.value = items[n - 1].val;
        res.is_high = true;
    } else {
        res.q_stat = q_lo;
        res.index = items[0].idx;
        res.value = items[0].val;
        res.is_high = false;
    }
    res.valid = true;

    // Rorabacher (1991) two-sided alpha = 0.05 critical values for n = 3..30
    static constexpr std::array<double, 28> kCrit05 = {
        0.970, 0.829, 0.710, 0.625, 0.568, 0.526, 0.493, 0.466,  // 3..10
        0.444, 0.426, 0.410, 0.396, 0.384, 0.374, 0.365, 0.356,  // 11..18
        0.349, 0.342, 0.337, 0.331, 0.326, 0.321, 0.317, 0.312,  // 19..26
        0.308, 0.305, 0.301, 0.298                                // 27..30
    };
    const std::size_t idx = std::clamp<std::size_t>(n, 3, 30) - 3;
    res.q_crit_05 = kCrit05[idx];

    if (n == 3) {
        // Exact distribution approximation for n=3 two-sided
        const double q = std::clamp(res.q_stat, 0.0, 1.0);
        res.p_value = std::clamp((3.0 / kPi) * std::acos((2.0 * q - 1.0) / std::sqrt(q * q - q + 1.0)), 0.0, 1.0);
    } else {
        // Compare against alpha=0.10, 0.05, 0.01 critical thresholds for smooth approximation
        static constexpr std::array<double, 28> kCrit10 = {
            0.941, 0.765, 0.642, 0.560, 0.507, 0.468, 0.437, 0.412,
            0.392, 0.376, 0.361, 0.349, 0.338, 0.329, 0.320, 0.313,
            0.306, 0.300, 0.295, 0.290, 0.285, 0.281, 0.277, 0.273,
            0.269, 0.266, 0.263, 0.260
        };
        static constexpr std::array<double, 28> kCrit01 = {
            0.994, 0.926, 0.821, 0.740, 0.680, 0.634, 0.598, 0.568,
            0.542, 0.522, 0.503, 0.488, 0.475, 0.463, 0.452, 0.442,
            0.433, 0.425, 0.418, 0.411, 0.404, 0.399, 0.393, 0.388,
            0.384, 0.380, 0.376, 0.372
        };
        const double q10 = kCrit10[idx];
        const double q05 = kCrit05[idx];
        const double q01 = kCrit01[idx];
        if (res.q_stat >= q01) {
            res.p_value = std::clamp(0.01 * (1.0 - res.q_stat) / std::max(1.0 - q01, 1e-6), 0.0, 0.01);
        } else if (res.q_stat >= q05) {
            const double t = (res.q_stat - q05) / std::max(q01 - q05, 1e-6);
            res.p_value = 0.05 * (1.0 - t) + 0.01 * t;
        } else if (res.q_stat >= q10) {
            const double t = (res.q_stat - q10) / std::max(q05 - q10, 1e-6);
            res.p_value = 0.10 * (1.0 - t) + 0.05 * t;
        } else {
            const double t = std::clamp(res.q_stat / std::max(q10, 1e-6), 0.0, 1.0);
            res.p_value = 1.0 * (1.0 - t) + 0.10 * t;
        }
    }
    return res;
}

double normal_two_sided_k(double n, double p_prop, double conf) {
    if (n <= 1.0) return std::numeric_limits<double>::quiet_NaN();
    const double df = n - 1.0;
    const double zp = st::math::normal_quantile(0.5 * (1.0 + p_prop));
    const double chi2_low = st::math::chi2_quantile(1.0 - conf, df);
    // Howe (1969) with Guenther (1977) correction
    const double k_howe = zp * std::sqrt((df * (1.0 + 1.0 / n)) / std::max(chi2_low, 1e-12));
    const double corr = 1.0 + (n - 3.0 - chi2_low) / (2.0 * (n + 1.0) * (n + 1.0));
    return k_howe * std::sqrt(std::max(corr, 0.5));
}

double normal_one_sided_k(double n, double p_prop, double conf) {
    if (n <= 1.0) return std::numeric_limits<double>::quiet_NaN();
    const double df = n - 1.0;
    const double zp = st::math::normal_quantile(p_prop);
    const double ncp = zp * std::sqrt(n);
    boost::math::non_central_t_distribution<double> dist(df, ncp);
    return boost::math::quantile(dist, std::clamp(conf, 1e-9, 1.0 - 1e-9)) / std::sqrt(n);
}

NonparamTolResult compute_nonparam_tolerance(const std::vector<double>& sorted,
                                             double p_prop, double conf,
                                             bool two_sided) {
    NonparamTolResult res;
    const std::size_t n = sorted.size();
    if (n < 2) return res;

    // Exact: P(content >= p_prop) = sum_{j=0}^{s-r-1} C(n,j) p^j (1-p)^{n-j} = binom_cdf(s-r-1, n, p)
    // With m = (r - 1) + (n - s) observations trimmed outside [X_(r), X_(s)],
    // s - r = n - 1 - m, so k_max = s - r - 1 = n - 2 - m.
    auto conf_for_trimmed = [&](std::size_t m) -> double {
        if (m + 2 > n) return 0.0;
        const double k_max = static_cast<double>(n - 2 - m);
        return st::math::binomial_cdf(k_max, static_cast<double>(n), p_prop);
    };

    if (two_sided) {
        if (n < 2) return res;
        const double max_conf = conf_for_trimmed(0);
        if (max_conf < conf) {
            res.lower_rank = 1;
            res.upper_rank = n;
            res.lower_value = sorted.front();
            res.upper_value = sorted.back();
            res.achieved_conf = max_conf;
            res.feasible = false;
            return res;
        }
        std::size_t best_m = 0;
        double best_conf = max_conf;
        for (std::size_t m = 1; m + 2 <= n; ++m) {
            const double c_val = conf_for_trimmed(m);
            if (c_val >= conf) {
                best_m = m;
                best_conf = c_val;
            } else {
                break;
            }
        }
        const std::size_t trim_lo = best_m / 2;
        const std::size_t trim_hi = best_m - trim_lo;
        res.lower_rank = trim_lo + 1;
        res.upper_rank = n - trim_hi;
        res.lower_value = sorted[res.lower_rank - 1];
        res.upper_value = sorted[res.upper_rank - 1];
        res.achieved_conf = best_conf;
        res.feasible = true;
    } else {
        // One-sided upper bound X_(s): P(1 - F(X_(s)) <= 1-p) = P(F(X_(s)) >= p) = P(Bin(n, p) <= s - 1)
        auto one_conf = [&](std::size_t s_rank) -> double {
            return st::math::binomial_cdf(static_cast<double>(s_rank - 1), static_cast<double>(n), p_prop);
        };
        const double max_conf = one_conf(n);
        if (max_conf < conf) {
            res.lower_rank = 1;
            res.upper_rank = n;
            res.lower_value = sorted.front();
            res.upper_value = sorted.back();
            res.achieved_conf = max_conf;
            res.feasible = false;
            return res;
        }
        std::size_t best_s = n;
        double best_conf = max_conf;
        for (std::size_t s_rank = 1; s_rank <= n; ++s_rank) {
            const double c_val = one_conf(s_rank);
            if (c_val >= conf) {
                best_s = s_rank;
                best_conf = c_val;
                break;
            }
        }
        res.lower_rank = n - best_s + 1;
        res.upper_rank = best_s;
        res.lower_value = sorted[res.lower_rank - 1];
        res.upper_value = sorted[res.upper_rank - 1];
        res.achieved_conf = best_conf;
        res.feasible = true;
    }
    return res;
}

st::math::DistKind parse_dist_kind(const std::string& name) {
    const std::string s = to_lower_ascii(name);
    if (s == "normal" || s == "gaussian" || s == "norm") return st::math::DistKind::Normal;
    if (s == "lognormal" || s == "lognorm") return st::math::DistKind::Lognormal;
    if (s == "exponential" || s == "exp") return st::math::DistKind::Exponential;
    if (s == "weibull") return st::math::DistKind::Weibull;
    if (s == "gamma") return st::math::DistKind::Gamma;
    if (s == "beta") return st::math::DistKind::Beta;
    if (s == "logistic") return st::math::DistKind::Logistic;
    if (s == "loglogistic" || s == "log-logistic") return st::math::DistKind::Loglogistic;
    if (s == "extremevalue" || s == "extreme value" || s == "gumbel" || s == "sev" || s == "lev")
        return st::math::DistKind::ExtremeValue;
    if (s == "uniform" || s == "unif") return st::math::DistKind::Uniform;
    if (s == "cauchy") return st::math::DistKind::Cauchy;
    if (s == "laplace" || s == "double exponential") return st::math::DistKind::Laplace;
    if (s == "pareto") return st::math::DistKind::Pareto;
    if (s == "chisquared" || s == "chi-squared" || s == "chi2") return st::math::DistKind::ChiSquared;
    if (s == "studentt" || s == "student's t" || s == "t") return st::math::DistKind::StudentT;
    if (s == "fisherf" || s == "f") return st::math::DistKind::FisherF;
    if (s == "poisson") return st::math::DistKind::Poisson;
    if (s == "binomial") return st::math::DistKind::Binomial;
    if (s == "negativebinomial" || s == "negative binomial" || s == "negbin")
        return st::math::DistKind::NegativeBinomial;
    if (s == "geometric") return st::math::DistKind::Geometric;
    return st::math::DistKind::Normal;
}

std::string dist_kind_label(st::math::DistKind kind) {
    switch (kind) {
        case st::math::DistKind::Normal:           return "Normal";
        case st::math::DistKind::Lognormal:        return "Lognormal";
        case st::math::DistKind::Exponential:      return "Exponential";
        case st::math::DistKind::Weibull:          return "Weibull";
        case st::math::DistKind::Gamma:            return "Gamma";
        case st::math::DistKind::Beta:             return "Beta";
        case st::math::DistKind::Logistic:         return "Logistic";
        case st::math::DistKind::Loglogistic:      return "Loglogistic";
        case st::math::DistKind::ExtremeValue:     return "Extreme Value";
        case st::math::DistKind::Uniform:          return "Uniform";
        case st::math::DistKind::Cauchy:           return "Cauchy";
        case st::math::DistKind::Laplace:          return "Laplace";
        case st::math::DistKind::Pareto:           return "Pareto";
        case st::math::DistKind::ChiSquared:       return "Chi-Squared";
        case st::math::DistKind::StudentT:         return "Student's t";
        case st::math::DistKind::FisherF:          return "Fisher's F";
        case st::math::DistKind::Poisson:          return "Poisson";
        case st::math::DistKind::Binomial:         return "Binomial";
        case st::math::DistKind::NegativeBinomial: return "Negative Binomial";
        case st::math::DistKind::Geometric:        return "Geometric";
    }
    return "Normal";
}

double corr_pvalue(double r, std::size_t n) {
    if (n < 3 || !std::isfinite(r)) return 1.0;
    const double r_clamped = std::clamp(r, -1.0, 1.0);
    if (std::abs(r_clamped) >= 1.0 - 1e-12) return 0.0;
    const double df = static_cast<double>(n - 2);
    const double t_abs = std::abs(r_clamped) * std::sqrt(df / (1.0 - r_clamped * r_clamped));
    return std::clamp(2.0 * (1.0 - st::math::t_cdf(t_abs, df)), 0.0, 1.0);
}

double log_normal_pdf(double x, double mu, double sigma) {
    const double s = std::max(sigma, 1e-12);
    const double z = (x - mu) / s;
    return -0.5 * std::log(2.0 * kPi) - std::log(s) - 0.5 * z * z;
}

}  // namespace st::proc::detail
