#include "describe_gof.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace st::proc::detail {

using namespace st::engine;

namespace {
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
}  // namespace

void finish_chi2(Chi2Gof& g, int parameters) {
    g.statistic = 0.0;
    for (const auto& c : g.classes) {
        if (c.expected > 0.0) g.statistic += (c.observed - c.expected) * (c.observed - c.expected) / c.expected;
        else if (c.observed > 0.0) g.statistic = kInf;
    }
    g.df = static_cast<int>(g.classes.size()) - 1 - parameters;
    g.p_value = g.df >= 1 ? st::math::chi2_sf(g.statistic, static_cast<double>(g.df)) : kNaN;
}

Chi2Gof chi2_equiprobable(const std::vector<double>& sorted, const std::function<double(double)>& quantile, int parameters,
                          double min_expected) {
    const double n = static_cast<double>(sorted.size());
    const int q = static_cast<int>(std::clamp(std::floor(n / min_expected), 1.0, 1000.0));
    Chi2Gof g;
    double lower = -kInf;
    auto from = sorted.begin();
    for (int i = 1; i <= q; ++i) {
        const double upper = i == q ? kInf : quantile(static_cast<double>(i) / q);
        const auto to = i == q ? sorted.end() : std::upper_bound(from, sorted.end(), upper);
        g.classes.push_back({lower, upper, static_cast<double>(to - from), n / q});
        from = to;
        lower = upper;
    }
    finish_chi2(g, parameters);
    return g;
}

TableOutput chi2_table(const Chi2Gof& g, const std::string& title, const std::string& key) {
    TableOutput t;
    t.key = key;
    t.title = title;
    t.headers = {"Class", "Lower Limit", "Upper Limit", "Observed Frequency", "Expected Frequency", "Chi-Squared"};
    for (const auto& c : g.classes) {
        const std::string label = std::isinf(c.lower) ? "at or below" : std::isinf(c.upper) ? "above" : "";
        t.rows.push_back({label, std::isfinite(c.lower) ? CellValue{c.lower} : CellValue{},
                          std::isfinite(c.upper) ? CellValue{c.upper} : CellValue{}, c.observed, c.expected,
                          num_cell(c.expected > 0.0 ? (c.observed - c.expected) * (c.observed - c.expected) / c.expected : kNaN)});
    }
    if (g.df >= 1) {
        t.footnotes.push_back("Chi-squared = " + fmt_num(g.statistic) + " with " + std::to_string(g.df) + " d.f.  P-value = " + fmt_num(g.p_value));
    } else {
        t.footnotes.push_back("The test cannot be performed: too few classes for the number of estimated parameters.");
    }
    return t;
}

EdfStatistics edf_statistics(const std::vector<double>& z) {
    const double n = static_cast<double>(z.size());
    EdfStatistics s{kNaN, kNaN, kNaN, kNaN, kNaN, kNaN, kNaN};
    if (z.empty()) return s;
    s.d_plus = s.d_minus = 0.0;
    double w2 = 1.0 / (12.0 * n), mean = 0.0, a = 0.0;
    for (std::size_t i = 0; i < z.size(); ++i) {
        const double k = static_cast<double>(i);
        s.d_plus = std::max(s.d_plus, (k + 1.0) / n - z[i]);
        s.d_minus = std::max(s.d_minus, z[i] - k / n);
        w2 += (z[i] - (2.0 * k + 1.0) / (2.0 * n)) * (z[i] - (2.0 * k + 1.0) / (2.0 * n));
        mean += z[i] / n;
        a += (2.0 * k + 1.0) * std::log(z[i]) + (2.0 * n - 2.0 * k - 1.0) * std::log1p(-z[i]);
    }
    s.d = std::max(s.d_plus, s.d_minus);
    s.v = s.d_plus + s.d_minus;
    s.w2 = w2;
    s.u2 = w2 - n * (mean - 0.5) * (mean - 0.5);
    s.a2 = -n - a / n;
    if (!std::isfinite(s.a2)) s.a2 = kInf;
    return s;
}

EdfStatistics edf_random_censoring(const std::vector<CensoredObs>& obs, const std::function<double(double)>& cdf) {
    EdfStatistics s{kNaN, kNaN, kNaN, kNaN, kNaN, kNaN, kNaN};
    const bool any_left = std::any_of(obs.begin(), obs.end(), [](const auto& o) { return o.left(); });
    const bool any_right = std::any_of(obs.begin(), obs.end(), [](const auto& o) { return o.right(); });
    if (any_left && any_right) return s;
    // Left-censored samples are right-censored after a reflection.
    const double sign = any_left ? -1.0 : 1.0;
    std::vector<std::pair<double, int>> v;  // value, 1 = censored (after the uncensored values it is tied with)
    for (const auto& o : obs) {
        if (o.exact()) v.emplace_back(sign * o.lo, 0);
        else v.emplace_back(any_left ? -o.hi : o.lo, 1);
    }
    std::sort(v.begin(), v.end());
    const auto fitted = [&](double x) { return any_left ? 1.0 - cdf(-x) : cdf(x); };
    const double n = static_cast<double>(v.size());
    double surv = 1.0;
    s.d_plus = s.d_minus = 0.0;
    // The formulas for complete samples with i/n replaced by the Kaplan-Meier estimate F_n, and so (i - 1)/n by
    // F_n - 1/n, evaluated at every observation, censored or not.
    for (std::size_t i = 0; i < v.size();) {
        std::size_t j = i;
        double events = 0.0;
        for (; j < v.size() && v[j].first == v[i].first; ++j) events += v[j].second == 0 ? 1.0 : 0.0;
        surv *= 1.0 - events / (n - static_cast<double>(i));
        const double f = fitted(v[i].first);
        s.d_plus = std::max(s.d_plus, 1.0 - surv - f);
        s.d_minus = std::max(s.d_minus, f - (1.0 - surv) + 1.0 / n);
        i = j;
    }
    if (any_left) std::swap(s.d_plus, s.d_minus);
    s.d = std::max(s.d_plus, s.d_minus);
    s.v = s.d_plus + s.d_minus;
    return s;
}

double ks_general_pvalue(double d) {
    if (!(d >= 0.0)) return kNaN;
    if (d < 0.22) return 1.0;
    if (d <= 0.80) return 1.0 - std::sqrt(2.0 * kPi) / d * std::exp(-kPi * kPi / (8.0 * d * d));
    if (d <= 3.15) return 2.0 * (std::exp(-2.0 * d * d) - std::exp(-8.0 * d * d) + std::exp(-18.0 * d * d));
    return 0.0;
}

namespace {
struct Moments {
    double m2{0.0}, m3{0.0}, m4{0.0};
};

Moments central_moments(const std::vector<double>& x) {
    const double n = static_cast<double>(x.size());
    double mean = 0.0, scale = 0.0;
    for (double v : x) mean += v / n;
    for (double v : x) scale = std::max(scale, std::abs(v - mean));
    Moments m;
    if (!(scale > 0.0) || is_constant(x)) return m;
    for (double v : x) {
        const double d = (v - mean) / scale;
        m.m2 += d * d / n;
        m.m3 += d * d * d / n;
        m.m4 += d * d * d * d / n;
    }
    return m;
}

ZTest z_result(double z) {
    ZTest t;
    t.z = z;
    t.p_value = std::erfc(std::abs(z) / std::sqrt(2.0));
    t.valid = std::isfinite(z);
    return t;
}
}  // namespace

ZTest skewness_z_test(const std::vector<double>& x) {
    const double n = static_cast<double>(x.size());
    const auto m = central_moments(x);
    if (n < 8.0 || !(m.m2 > 0.0)) return {};
    const double y = m.m3 / std::pow(m.m2, 1.5) * std::sqrt((n + 1.0) * (n + 3.0) / (6.0 * (n - 2.0)));
    const double beta2 = 3.0 * (n * n + 27.0 * n - 70.0) * (n + 1.0) * (n + 3.0) / ((n - 2.0) * (n + 5.0) * (n + 7.0) * (n + 9.0));
    const double w2 = -1.0 + std::sqrt(2.0 * (beta2 - 1.0));
    const double delta = 1.0 / std::sqrt(0.5 * std::log(w2));
    const double alpha = std::sqrt(2.0 / (w2 - 1.0));
    return z_result(delta * std::asinh(y / alpha));
}

ZTest kurtosis_z_test(const std::vector<double>& x) {
    const double n = static_cast<double>(x.size());
    const auto m = central_moments(x);
    if (n < 20.0 || !(m.m2 > 0.0)) return {};
    const double b2 = m.m4 / (m.m2 * m.m2);
    const double mean = 3.0 * (n - 1.0) / (n + 1.0);
    const double var = 24.0 * n * (n - 2.0) * (n - 3.0) / ((n + 1.0) * (n + 1.0) * (n + 3.0) * (n + 5.0));
    const double u = (b2 - mean) / std::sqrt(var);
    const double sb = 6.0 * (n * n - 5.0 * n + 2.0) / ((n + 7.0) * (n + 9.0)) *
                      std::sqrt(6.0 * (n + 3.0) * (n + 5.0) / (n * (n - 2.0) * (n - 3.0)));
    const double a = 6.0 + 8.0 / sb * (2.0 / sb + std::sqrt(1.0 + 4.0 / (sb * sb)));
    const double den = 1.0 + u * std::sqrt(2.0 / (a - 4.0));
    if (den == 0.0) return {};
    const double root = std::copysign(std::cbrt((1.0 - 2.0 / a) / std::abs(den)), den);
    return z_result((1.0 - 2.0 / (9.0 * a) - root) / std::sqrt(2.0 / (9.0 * a)));
}

TableOutput normality_table(const std::vector<double>& x, const std::string& name, bool chi2, std::map<std::string, double>* scalars) {
    TableOutput t;
    t.key = "normality";
    t.title = "Tests for Normality - " + name;
    t.headers = {"Test", "Statistic", "P-Value"};
    const auto add = [&](const std::string& label, const char* key, bool valid, double stat, double p) {
        if (valid) t.rows.push_back({label, stat, p});
        else t.rows.push_back({label, std::monostate{}, std::monostate{}});
        if (valid && scalars) {
            (*scalars)[std::string("normality_") + key] = stat;
            (*scalars)[std::string("normality_") + key + "_pvalue"] = p;
        }
    };
    if (chi2 && !is_constant(x)) {
        const auto s = st::math::compute_summary_stats(x);
        const auto sorted = st::math::clean_and_sort(x);
        // Number of classes given by the specification of Distribution Fitting (Uncensored Data).
        const double n = static_cast<double>(x.size()), k = std::min(100.0, std::ceil(3.7653 * std::pow(n - 1.0, 0.4)));
        const auto g = chi2_equiprobable(sorted, [&](double p) { return st::math::normal_quantile(p, s.mean, s.stddev); }, 2, n / (k + 0.5));
        add("Chi-Squared (" + std::to_string(g.classes.size()) + " equiprobable classes)", "chi2", std::isfinite(g.p_value), g.statistic, g.p_value);
    }
    const auto w = shapiro_wilk_test(x);
    add("Shapiro-Wilk W", "shapiro", w.valid, w.stat, w.p_value);
    const auto s = skewness_z_test(x);
    add("Skewness Z-score", "skewness", s.valid, s.z, s.p_value);
    const auto k = kurtosis_z_test(x);
    add("Kurtosis Z-score", "kurtosis", k.valid, k.z, k.p_value);
    if (!w.valid || !s.valid || !k.valid) {
        t.footnotes.push_back("Blank: not computable (constant data, fewer than 8 values for the skewness or 20 for the kurtosis test, "
                              "or a sample size outside the range of the Shapiro-Wilk test).");
    }
    return t;
}

}  // namespace st::proc::detail
