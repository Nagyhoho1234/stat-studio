#include "st/math/goodness_of_fit.hpp"
#include "st/core/types.hpp"
#include "st/math/descriptive.hpp"
#include "st/math/distributions.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <utility>

namespace st::math {

namespace {

double eval_poly_horner(const double* coeffs, size_t count, double u) {
    // Evaluates coeffs[0] + coeffs[1]*u + ... + coeffs[count-1]*u^(count-1)
    double acc = 0.0;
    for (size_t i = count; i-- > 0;) {
        acc = acc * u + coeffs[i];
    }
    return acc;
}

// Rorabacher (1991), Analytical Chemistry 63(2):139-146, Table 1
// Two-sided critical values for Dixon Q (r10) for n = 3..30.
// Columns correspond to alpha = {0.20, 0.10, 0.05, 0.02, 0.01}.
constexpr std::array<double, 5> kDixonAlphas{0.20, 0.10, 0.05, 0.02, 0.01};
constexpr std::array<std::array<double, 5>, 28> kDixonCritTable{{
    {{0.886, 0.941, 0.970, 0.988, 0.994}},  // n = 3
    {{0.679, 0.765, 0.829, 0.889, 0.926}},  // n = 4
    {{0.557, 0.642, 0.710, 0.780, 0.821}},  // n = 5
    {{0.482, 0.560, 0.625, 0.698, 0.740}},  // n = 6
    {{0.434, 0.507, 0.568, 0.637, 0.680}},  // n = 7
    {{0.399, 0.468, 0.526, 0.590, 0.634}},  // n = 8
    {{0.370, 0.437, 0.493, 0.555, 0.598}},  // n = 9
    {{0.349, 0.412, 0.466, 0.527, 0.568}},  // n = 10
    {{0.332, 0.392, 0.444, 0.502, 0.542}},  // n = 11
    {{0.318, 0.376, 0.426, 0.482, 0.522}},  // n = 12
    {{0.305, 0.361, 0.410, 0.465, 0.503}},  // n = 13
    {{0.294, 0.349, 0.396, 0.450, 0.488}},  // n = 14
    {{0.285, 0.338, 0.384, 0.438, 0.475}},  // n = 15
    {{0.277, 0.329, 0.374, 0.426, 0.463}},  // n = 16
    {{0.269, 0.320, 0.365, 0.416, 0.452}},  // n = 17
    {{0.263, 0.313, 0.356, 0.407, 0.442}},  // n = 18
    {{0.258, 0.306, 0.349, 0.398, 0.433}},  // n = 19
    {{0.252, 0.300, 0.342, 0.391, 0.425}},  // n = 20
    {{0.247, 0.295, 0.337, 0.384, 0.418}},  // n = 21
    {{0.242, 0.290, 0.331, 0.378, 0.411}},  // n = 22
    {{0.238, 0.285, 0.326, 0.372, 0.404}},  // n = 23
    {{0.234, 0.281, 0.321, 0.367, 0.399}},  // n = 24
    {{0.230, 0.277, 0.317, 0.362, 0.393}},  // n = 25
    {{0.227, 0.273, 0.312, 0.357, 0.388}},  // n = 26
    {{0.224, 0.269, 0.308, 0.353, 0.384}},  // n = 27
    {{0.220, 0.266, 0.305, 0.349, 0.380}},  // n = 28
    {{0.218, 0.263, 0.301, 0.345, 0.376}},  // n = 29
    {{0.215, 0.260, 0.298, 0.341, 0.372}}   // n = 30
}};

double dixon_q_pvalue_from_table(double q, size_t n) {
    if (n == 3) {
        // Exact analytical two-sided p-value for Q10 with n = 3 normal observations.
        const double q_clamped = std::clamp(q, 0.0, 1.0);
        const double p_two = 1.0 - (6.0 / std::numbers::pi) *
                                       std::atan((2.0 * q_clamped - 1.0) / std::sqrt(3.0));
        return std::clamp(p_two, 0.0, 1.0);
    }

    if (n > 30) return std::numeric_limits<double>::quiet_NaN();  // beyond the published table
    const size_t row_idx = n - 3;
    const auto& row = kDixonCritTable[row_idx];

    if (q <= row[0]) {
        // Linear interpolation between (0, 1.0) and (row[0], 0.20) in log-p space.
        const double t = std::clamp(q / row[0], 0.0, 1.0);
        return std::clamp(std::exp(t * std::log(kDixonAlphas[0])), 0.0, 1.0);
    }
    for (size_t i = 0; i + 1 < row.size(); ++i) {
        if (q <= row[i + 1]) {
            const double t = (q - row[i]) / (row[i + 1] - row[i]);
            const double lp = std::log(kDixonAlphas[i]) +
                              t * (std::log(kDixonAlphas[i + 1]) - std::log(kDixonAlphas[i]));
            return std::clamp(std::exp(lp), 0.0, 1.0);
        }
    }
    // Extrapolate smoothly past alpha = 0.01 using last log-p slope.
    const double slope = (std::log(kDixonAlphas[4]) - std::log(kDixonAlphas[3])) /
                         (row[4] - row[3]);
    const double lp = std::log(kDixonAlphas[4]) + slope * (q - row[4]);
    return std::clamp(std::exp(lp), 0.0, 1.0);
}

}  // namespace

TestResult shapiro_wilk_test(const std::vector<double>& x) {
    TestResult r;
    r.name = "Shapiro-Wilk Normality Test";
    const auto sorted = clean_and_sort(x);
    const size_t n = sorted.size();
    if (n < 3 || n > 5000) {
        r.statistic = std::numeric_limits<double>::quiet_NaN();
        r.p_value = std::numeric_limits<double>::quiet_NaN();
        return r;
    }

    const double nd = static_cast<double>(n);
    const double mean = std::accumulate(sorted.begin(), sorted.end(), 0.0) / nd;
    double ssx = 0.0;
    // Work in units of the range, so that the squares cannot over- or underflow.
    const double spread = (sorted.back() > sorted.front()) ? sorted.back() - sorted.front() : 1.0;
    for (double v : sorted) {
        const double d = (v - mean) / spread;
        ssx += d * d;
    }
    if (effectively_constant(sorted)) {
        r.statistic = std::numeric_limits<double>::quiet_NaN();
        r.p_value = std::numeric_limits<double>::quiet_NaN();
        return r;
    }

    if (n == 3) {
        const double w = std::clamp(0.5 / ssx,
                                    0.75, 1.0);
        r.statistic = w;
        const double p = (6.0 / std::numbers::pi) *
                         (std::asin(std::sqrt(w)) - std::asin(std::sqrt(0.75)));
        r.p_value = std::clamp(p, 0.0, 1.0);
        return r;
    }

    // Royston (1992, 1995) Algorithm AS R94 weights.
    std::vector<double> m(n, 0.0);
    double m_ss = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double p = (static_cast<double>(i + 1) - 0.375) / (nd + 0.25);
        m[i] = normal_quantile(p);
        m_ss += m[i] * m[i];
    }
    const double inv_sqrt_mss = 1.0 / std::sqrt(m_ss);
    const double u = 1.0 / std::sqrt(nd);

    constexpr double kC1[6] = {0.0, 0.221157, -0.147981, -2.07119, 4.434685, -2.706056};
    constexpr double kC2[6] = {0.0, 0.042981, -0.293762, -1.752461, 5.682633, -3.582633};

    std::vector<double> a(n, 0.0);
    a[n - 1] = eval_poly_horner(kC1, 6, u) + m[n - 1] * inv_sqrt_mss;
    a[0] = -a[n - 1];

    double phi = 1.0;
    if (n <= 5) {
        phi = (m_ss - 2.0 * m[n - 1] * m[n - 1]) / (1.0 - 2.0 * a[n - 1] * a[n - 1]);
        const double inv_sqrt_phi = 1.0 / std::sqrt(std::max(phi, 1e-30));
        for (size_t i = 1; i + 1 < n; ++i) {
            a[i] = m[i] * inv_sqrt_phi;
        }
    } else {
        a[n - 2] = eval_poly_horner(kC2, 6, u) + m[n - 2] * inv_sqrt_mss;
        a[1] = -a[n - 2];
        phi = (m_ss - 2.0 * m[n - 1] * m[n - 1] - 2.0 * m[n - 2] * m[n - 2]) /
              (1.0 - 2.0 * a[n - 1] * a[n - 1] - 2.0 * a[n - 2] * a[n - 2]);
        const double inv_sqrt_phi = 1.0 / std::sqrt(std::max(phi, 1e-30));
        for (size_t i = 2; i + 2 < n; ++i) {
            a[i] = m[i] * inv_sqrt_phi;
        }
    }

    double num = 0.0;
    for (size_t i = 0; i < n; ++i) {
        num += a[i] * ((sorted[i] - mean) / spread);
    }
    const double w = std::clamp((num * num) / ssx, 0.0, 1.0);
    r.statistic = w;

    const double one_minus_w = std::max(1.0 - w, 1e-16);
    if (n <= 11) {
        const double gamma = 0.459 * nd - 2.273;
        const double ln_1mw = std::log(one_minus_w);
        if (gamma <= ln_1mw) {
            r.p_value = 0.0;
            return r;
        }
        const double y = -std::log(gamma - ln_1mw);
        const double mu = 0.5440 - 0.39978 * nd + 0.025054 * nd * nd - 0.0006714 * nd * nd * nd;
        const double sigma = std::exp(1.3822 - 0.77857 * nd + 0.062767 * nd * nd -
                                      0.0020322 * nd * nd * nd);
        const double z = (y - mu) / std::max(sigma, 1e-12);
        r.p_value = normal_sf(z);
    } else {
        const double ln = std::log(nd);
        const double y = std::log(one_minus_w);
        const double mu = -1.5861 - 0.31082 * ln - 0.083751 * ln * ln + 0.0038915 * ln * ln * ln;
        const double sigma = std::exp(-0.4803 - 0.082676 * ln + 0.0030302 * ln * ln);
        const double z = (y - mu) / std::max(sigma, 1e-12);
        r.p_value = normal_sf(z);
    }
    return r;
}

AndersonDarlingResult anderson_darling_normal(const std::vector<double>& x) {
    AndersonDarlingResult res;
    const auto sorted = clean_and_sort(x);
    const size_t n = sorted.size();
    if (n < 3) {
        res.a2 = std::numeric_limits<double>::quiet_NaN();
        res.a2_star = std::numeric_limits<double>::quiet_NaN();
        res.p_value = std::numeric_limits<double>::quiet_NaN();
        return res;
    }

    const double nd = static_cast<double>(n);
    const double mean = std::accumulate(sorted.begin(), sorted.end(), 0.0) / nd;
    double ss = 0.0;
    for (double v : sorted) {
        const double d = v - mean;
        ss += d * d;
    }
    const double sd = std::sqrt(ss / (nd - 1.0));
    if (effectively_constant(sorted)) {
        res.a2 = std::numeric_limits<double>::quiet_NaN();
        res.a2_star = std::numeric_limits<double>::quiet_NaN();
        res.p_value = std::numeric_limits<double>::quiet_NaN();
        return res;
    }

    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double z_lo = (sorted[i] - mean) / sd;
        const double z_hi = (sorted[n - 1 - i] - mean) / sd;
        const double p_lo = std::max(normal_cdf(z_lo), 1e-300);
        // Use symmetry Phi(-z) = 1 - Phi(z) to avoid cancellation in the upper tail.
        const double p_hi = std::max(normal_cdf(-z_hi), 1e-300);
        sum += static_cast<double>(2 * i + 1) * (std::log(p_lo) + std::log(p_hi));
    }

    res.a2 = std::max(0.0, -nd - sum / nd);
    const double a = res.a2 * (1.0 + 0.75 / nd + 2.25 / (nd * nd));
    res.a2_star = a;

    // D'Agostino & Stephens (1986), p. 127 piecewise p-value formula.
    double p = 1.0;
    if (a >= 13.0) {
        p = 0.0;  // the quadratic below turns upwards for large a; p < 1e-30 here
    } else if (a >= 0.6) {
        p = std::exp(1.2937 - 5.709 * a + 0.0186 * a * a);
    } else if (a > 0.34) {
        p = std::exp(0.9177 - 4.279 * a - 1.38 * a * a);
    } else if (a > 0.2) {
        p = 1.0 - std::exp(-8.318 + 42.796 * a - 59.938 * a * a);
    } else {
        p = 1.0 - std::exp(-13.436 + 101.14 * a - 223.73 * a * a);
    }
    res.p_value = std::clamp(p, 0.0, 1.0);
    return res;
}

RunsTestResult runs_test_above_below_median(const std::vector<double>& x) {
    RunsTestResult res;
    std::vector<double> clean;
    clean.reserve(x.size());
    for (double v : x) {
        if (st::core::is_finite_data(v)) clean.push_back(v);
    }
    res.p_value = std::numeric_limits<double>::quiet_NaN();
    if (clean.size() < 2) return res;

    auto sorted = clean;
    std::sort(sorted.begin(), sorted.end());
    const double med = percentile_sorted(sorted, 50.0);

    std::vector<int> signs;
    signs.reserve(clean.size());
    int n1 = 0;
    int n2 = 0;
    for (double v : clean) {
        if (v > med) {
            signs.push_back(1);
            ++n1;
        } else if (v < med) {
            signs.push_back(-1);
            ++n2;
        }
    }

    res.n_above = n1;
    res.n_below = n2;
    if (n1 == 0 || n2 == 0) {
        res.runs = (n1 + n2 > 0) ? 1 : 0;
        return res;
    }

    int runs = 1;
    for (size_t i = 1; i < signs.size(); ++i) {
        if (signs[i] != signs[i - 1]) ++runs;
    }
    res.runs = runs;

    const double n1d = static_cast<double>(n1);
    const double n2d = static_cast<double>(n2);
    const double nd = n1d + n2d;
    res.expected_runs = 1.0 + (2.0 * n1d * n2d) / nd;
    const double var = (2.0 * n1d * n2d * (2.0 * n1d * n2d - nd)) / (nd * nd * (nd - 1.0));
    if (!(var > 0.0)) return res;
    res.z_stat = (static_cast<double>(runs) - res.expected_runs) / std::sqrt(var);
    res.p_value = 2.0 * normal_sf(std::abs(res.z_stat));
    return res;
}

TestResult chi2_gof_test(const std::vector<double>& observed,
                         const std::vector<double>& expected,
                         int ddof) {
    TestResult r;
    r.name = "Chi-Squared Goodness-of-Fit Test";
    const size_t k = observed.size();
    r.p_value = std::numeric_limits<double>::quiet_NaN();
    if (k < 2) return r;

    std::vector<double> exp_vals = expected;
    if (exp_vals.empty()) {
        const double total = std::accumulate(observed.begin(), observed.end(), 0.0);
        if (total <= 0.0) return r;
        exp_vals.assign(k, total / static_cast<double>(k));
    }
    if (exp_vals.size() != k) {
        r.statistic = std::numeric_limits<double>::quiet_NaN();
        r.p_value = std::numeric_limits<double>::quiet_NaN();
        return r;
    }

    double chi2 = 0.0;
    for (size_t i = 0; i < k; ++i) {
        if (exp_vals[i] <= 0.0) {
            r.statistic = std::numeric_limits<double>::quiet_NaN();
            r.p_value = std::numeric_limits<double>::quiet_NaN();
            return r;
        }
        const double diff = observed[i] - exp_vals[i];
        chi2 += (diff * diff) / exp_vals[i];
    }

    const int df = std::max(1, static_cast<int>(k) - 1 - std::max(0, ddof));
    r.statistic = chi2;
    r.df = static_cast<double>(df);
    r.p_value = chi2_sf(chi2, r.df);
    return r;
}

Chi2IndependenceResult chi2_independence(const Eigen::MatrixXd& contingency_matrix) {
    Chi2IndependenceResult res;
    const Eigen::Index rows = contingency_matrix.rows();
    const Eigen::Index cols = contingency_matrix.cols();
    res.p_value = std::numeric_limits<double>::quiet_NaN();
    if (rows < 2 || cols < 2) {
        return res;
    }

    const Eigen::VectorXd row_sums = contingency_matrix.rowwise().sum();
    const Eigen::RowVectorXd col_sums = contingency_matrix.colwise().sum();
    const double total = row_sums.sum();
    if (total <= 0.0) {
        return res;
    }

    res.expected = (row_sums * col_sums) / total;
    double chi2 = 0.0;
    for (Eigen::Index i = 0; i < rows; ++i) {
        for (Eigen::Index j = 0; j < cols; ++j) {
            const double e = res.expected(i, j);
            if (e > 0.0) {
                const double diff = contingency_matrix(i, j) - e;
                chi2 += (diff * diff) / e;
            }
        }
    }

    res.chi2 = chi2;
    res.df = static_cast<double>((rows - 1) * (cols - 1));
    res.p_value = chi2_sf(chi2, res.df);
    res.phi = std::sqrt(chi2 / total);
    const double min_dim = static_cast<double>(std::min(rows - 1, cols - 1));
    res.cramers_v = (min_dim > 0.0) ? std::sqrt(chi2 / (total * min_dim)) : 0.0;
    return res;
}

FisherExactResult fisher_exact_2x2(int64_t a, int64_t b, int64_t c, int64_t d) {
    FisherExactResult res;
    if (a < 0 || b < 0 || c < 0 || d < 0) {
        res.p_value = std::numeric_limits<double>::quiet_NaN();
        res.p_left = std::numeric_limits<double>::quiet_NaN();
        res.p_right = std::numeric_limits<double>::quiet_NaN();
        res.odds_ratio = std::numeric_limits<double>::quiet_NaN();
        return res;
    }

    const double bc = static_cast<double>(b) * static_cast<double>(c);
    const double ad = static_cast<double>(a) * static_cast<double>(d);
    if (bc == 0.0) {
        res.odds_ratio = (ad > 0.0) ? std::numeric_limits<double>::infinity()
                                    : std::numeric_limits<double>::quiet_NaN();
    } else {
        res.odds_ratio = ad / bc;
    }

    const int64_t r1 = a + b;
    const int64_t r2 = c + d;
    const int64_t c1 = a + c;
    const int64_t x_min = std::max<int64_t>(0, c1 - r2);
    const int64_t x_max = std::min<int64_t>(r1, c1);

    // Weights relative to the mode, by the ratio of neighbouring hypergeometric terms. Unlike a
    // difference of lgamma values this stays accurate for large counts.
    const double dr1 = static_cast<double>(r1);
    const double dc1 = static_cast<double>(c1);
    const double shift = static_cast<double>(r2 - c1);
    const auto up = [&](int64_t x) {  // w(x + 1) / w(x)
        const double k = static_cast<double>(x);
        return (dr1 - k) / (k + 1.0) * ((dc1 - k) / (shift + k + 1.0));
    };
    const auto mode = std::clamp(
        static_cast<int64_t>((dr1 + 1.0) * ((dc1 + 1.0) / (static_cast<double>(r1 + r2) + 2.0))), x_min, x_max);
    double w_obs = 1.0;
    for (int64_t x = mode; x < a && w_obs > 0.0; ++x) w_obs *= up(x);
    for (int64_t x = mode; x > a && w_obs > 0.0; --x) w_obs /= up(x - 1);
    if (w_obs < std::numeric_limits<double>::min()) w_obs = 0.0;  // p-values below 1e-300 become 0

    // Same relative tolerance for ties as R.
    const double tie = w_obs * (1.0 + 1e-7);
    double total = 0.0;
    double p_left = 0.0;
    double p_right = 0.0;
    double p_two = 0.0;
    const auto add = [&](int64_t x, double w) {
        total += w;
        if (x <= a) p_left += w;
        if (x >= a) p_right += w;
        if (w <= tie) p_two += w;
    };
    // Terms fall off faster than geometrically away from the mode, so the rest is negligible for
    // every sum once a term is tiny relative to the observed one.
    const double negligible = std::max(1e-20 * std::min(w_obs, 1.0), std::numeric_limits<double>::min());
    add(mode, 1.0);
    double w = 1.0;
    for (int64_t x = mode; x < x_max; ++x) {
        w *= up(x);
        if (w < negligible) break;
        add(x + 1, w);
    }
    w = 1.0;
    for (int64_t x = mode; x > x_min; --x) {
        w /= up(x - 1);
        if (w < negligible) break;
        add(x - 1, w);
    }

    res.p_left = std::min(p_left / total, 1.0);
    res.p_right = std::min(p_right / total, 1.0);
    res.p_value = std::min(p_two / total, 1.0);
    return res;
}

LeveneResult levene_test(const std::vector<std::vector<double>>& groups, bool use_median) {
    LeveneResult res;
    res.used_median = use_median;

    std::vector<std::vector<double>> z_groups;
    std::vector<double> z_means;
    size_t total_n = 0;
    double z_grand_sum = 0.0;

    for (const auto& g : groups) {
        std::vector<double> clean;
        clean.reserve(g.size());
        for (double v : g) {
            if (st::core::is_finite_data(v)) clean.push_back(v);
        }
        if (clean.empty()) continue;

        double center = 0.0;
        if (use_median) {
            std::sort(clean.begin(), clean.end());
            center = percentile_sorted(clean, 50.0);
        } else {
            center = std::accumulate(clean.begin(), clean.end(), 0.0) /
                     static_cast<double>(clean.size());
        }

        std::vector<double> z;
        z.reserve(clean.size());
        double z_sum = 0.0;
        for (double v : clean) {
            const double d = std::abs(v - center);
            z.push_back(d);
            z_sum += d;
        }
        z_means.push_back(z_sum / static_cast<double>(z.size()));
        z_grand_sum += z_sum;
        total_n += z.size();
        z_groups.push_back(std::move(z));
    }

    const size_t k = z_groups.size();
    res.p_value = std::numeric_limits<double>::quiet_NaN();
    if (k < 2 || total_n <= k) {
        return res;
    }

    const double z_grand_mean = z_grand_sum / static_cast<double>(total_n);
    double ss_between = 0.0;
    double ss_within = 0.0;
    for (size_t i = 0; i < k; ++i) {
        const double db = z_means[i] - z_grand_mean;
        ss_between += static_cast<double>(z_groups[i].size()) * db * db;
        for (double zv : z_groups[i]) {
            const double dw = zv - z_means[i];
            ss_within += dw * dw;
        }
    }

    res.df1 = static_cast<double>(k - 1);
    res.df2 = static_cast<double>(total_n - k);
    const double ms_between = ss_between / res.df1;
    const double ms_within = ss_within / res.df2;
    // Deviations within rounding error of the data count as zero.
    double magnitude = 0.0;
    for (const auto& g : groups) {
        for (double v : g) if (st::core::is_finite_data(v)) magnitude = std::max(magnitude, std::abs(v));
    }
    const double noise = 8.0 * std::numeric_limits<double>::epsilon() * magnitude;
    if (std::sqrt(ms_within) <= noise) {
        const bool differ = std::sqrt(ms_between) > noise;
        res.f_stat = differ ? std::numeric_limits<double>::infinity() : std::numeric_limits<double>::quiet_NaN();
        res.p_value = differ ? 0.0 : std::numeric_limits<double>::quiet_NaN();
        return res;
    }

    res.f_stat = ms_between / ms_within;
    res.p_value = f_sf(res.f_stat, res.df1, res.df2);
    return res;
}

TestResult bartlett_test(const std::vector<std::vector<double>>& groups) {
    TestResult r;
    r.name = "Bartlett's Test for Homogeneity of Variances";

    std::vector<double> dfs;
    std::vector<double> vars;
    for (const auto& g : groups) {
        std::vector<double> clean;
        clean.reserve(g.size());
        for (double v : g) {
            if (st::core::is_finite_data(v)) clean.push_back(v);
        }
        if (clean.size() < 2) continue;
        if (effectively_constant(clean)) {
            r.statistic = std::numeric_limits<double>::quiet_NaN();
            r.p_value = std::numeric_limits<double>::quiet_NaN();
            return r;
        }
        const double nd = static_cast<double>(clean.size());
        const double mean = std::accumulate(clean.begin(), clean.end(), 0.0) / nd;
        double ss = 0.0;
        for (double v : clean) {
            const double d = v - mean;
            ss += d * d;
        }
        const double var = ss / (nd - 1.0);
        dfs.push_back(nd - 1.0);
        vars.push_back(var);
    }

    const size_t k = dfs.size();
    if (k < 2) {
        r.p_value = std::numeric_limits<double>::quiet_NaN();
        return r;
    }

    double sum_df = 0.0;
    double sum_df_var = 0.0;
    double sum_df_logvar = 0.0;
    double sum_inv_df = 0.0;
    for (size_t i = 0; i < k; ++i) {
        sum_df += dfs[i];
        sum_df_var += dfs[i] * vars[i];
        sum_df_logvar += dfs[i] * std::log(vars[i]);
        sum_inv_df += 1.0 / dfs[i];
    }

    const double sp2 = sum_df_var / sum_df;
    const double num = sum_df * std::log(sp2) - sum_df_logvar;
    const double kd = static_cast<double>(k);
    const double c = 1.0 + (1.0 / (3.0 * (kd - 1.0))) * (sum_inv_df - 1.0 / sum_df);

    r.statistic = std::max(0.0, num / c);
    r.df = kd - 1.0;
    r.p_value = chi2_sf(r.statistic, r.df);
    return r;
}

GrubbsResult grubbs_outlier_test(const std::vector<double>& x) {
    GrubbsResult res;
    std::vector<double> vals;
    std::vector<size_t> orig_idx;
    vals.reserve(x.size());
    orig_idx.reserve(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        if (st::core::is_finite_data(x[i])) {
            vals.push_back(x[i]);
            orig_idx.push_back(i);
        }
    }

    const size_t n = vals.size();
    if (n < 3) {
        res.g_stat = std::numeric_limits<double>::quiet_NaN();
        res.p_value = std::numeric_limits<double>::quiet_NaN();
        return res;
    }

    const double nd = static_cast<double>(n);
    const double mean = std::accumulate(vals.begin(), vals.end(), 0.0) / nd;
    double ss = 0.0;
    size_t max_pos = 0;
    double max_dev = -1.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = vals[i] - mean;
        ss += d * d;
        const double ad = std::abs(d);
        if (ad > max_dev) {
            max_dev = ad;
            max_pos = i;
        }
    }

    const double sd = std::sqrt(ss / (nd - 1.0));
    res.index = orig_idx[max_pos];
    res.value = vals[max_pos];
    if (effectively_constant(vals)) {
        res.g_stat = std::numeric_limits<double>::quiet_NaN();
        res.p_value = std::numeric_limits<double>::quiet_NaN();
        return res;
    }

    const double g = max_dev / sd;
    res.g_stat = g;

    const double g2 = g * g;
    const double denom = (nd - 1.0) * (nd - 1.0) - nd * g2;
    if (denom <= 0.0) {
        res.p_value = 0.0;
        return res;
    }

    const double t_stat = std::sqrt((nd * (nd - 2.0) * g2) / denom);
    const double p_two = nd * t_two_sided_p(t_stat, nd - 2.0);
    res.p_value = std::clamp(p_two, 0.0, 1.0);
    return res;
}

DixonQResult dixon_q_test(const std::vector<double>& x) {
    DixonQResult res;
    std::vector<std::pair<double, size_t>> items;
    items.reserve(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        if (st::core::is_finite_data(x[i])) {
            items.emplace_back(x[i], i);
        }
    }

    const size_t n = items.size();
    if (n < 3) {
        res.q_stat = std::numeric_limits<double>::quiet_NaN();
        res.p_value = std::numeric_limits<double>::quiet_NaN();
        return res;
    }

    std::sort(items.begin(), items.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    const double range = items[n - 1].first - items[0].first;
    if (effectively_constant(x)) {
        res.q_stat = std::numeric_limits<double>::quiet_NaN();
        res.index = items[0].second;
        res.value = items[0].first;
        res.p_value = std::numeric_limits<double>::quiet_NaN();
        return res;
    }

    const double q_low = (items[1].first - items[0].first) / range;
    const double q_high = (items[n - 1].first - items[n - 2].first) / range;
    if (q_high >= q_low) {
        res.q_stat = q_high;
        res.index = items[n - 1].second;
        res.value = items[n - 1].first;
        res.is_high = true;
    } else {
        res.q_stat = q_low;
        res.index = items[0].second;
        res.value = items[0].first;
        res.is_high = false;
    }

    res.p_value = dixon_q_pvalue_from_table(res.q_stat, n);
    return res;
}

}  // namespace st::math
