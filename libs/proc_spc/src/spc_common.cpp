#include "spc_common.hpp"

#include "st/core/number.hpp"
#include <array>
#include <cctype>
#include <charconv>
#include <iomanip>
#include <map>
#include <mutex>
#include <set>
#include <sstream>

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

// Var(R) = 2 * integral over x < y of [1 - F(y)^n - (1-F(x))^n + (F(y)-F(x))^n] - d2^2.
// The 0.04 grid is accurate to 2e-4 (d3(25) = 0.7086, table 0.708).
double integrate_d3(int n, double d2) {
    constexpr int kSteps = 400;
    constexpr double kLow = -8.0;
    constexpr double h = 16.0 / kSteps;
    const double dn = static_cast<double>(n);
    std::vector<double> cdf(kSteps), cdf_pow(kSteps), sf_pow(kSteps);
    for (int i = 0; i < kSteps; ++i) {
        const double x = kLow + (i + 0.5) * h;
        cdf[static_cast<size_t>(i)] = st::math::normal_cdf(x);
        cdf_pow[static_cast<size_t>(i)] = std::pow(cdf[static_cast<size_t>(i)], dn);
        sf_pow[static_cast<size_t>(i)] = std::pow(st::math::normal_cdf(-x), dn);
    }
    double sum = 0.0;
    for (size_t i = 0; i < static_cast<size_t>(kSteps); ++i) {
        sum += 0.5 * (1.0 - cdf_pow[i] - sf_pow[i]);
        for (size_t j = i + 1; j < static_cast<size_t>(kSteps); ++j) {
            sum += 1.0 - cdf_pow[j] - sf_pow[i] + std::pow(cdf[j] - cdf[i], dn);
        }
    }
    return std::sqrt(std::max(0.0, 2.0 * sum * h * h - d2 * d2));
}

// Standard error of the median of n standard normal values times sqrt(n). For even n the
// median averages order statistics m and m+1, so the joint density is integrated.
double integrate_median_factor(int n) {
    constexpr size_t kSteps = 3200;
    constexpr double kLow = -8.0;
    constexpr double h = 16.0 / static_cast<double>(kSteps);
    const double dn = static_cast<double>(n);
    const double m = static_cast<double>(n % 2 == 1 ? (n - 1) / 2 : n / 2);
    std::vector<double> x(kSteps + 1), f(kSteps + 1), lf(kSteps + 1), ls(kSteps + 1);
    for (size_t i = 0; i <= kSteps; ++i) {
        x[i] = kLow + static_cast<double>(i) * h;
        f[i] = st::math::normal_pdf(x[i]);
        lf[i] = std::log(st::math::normal_cdf(x[i]));
        ls[i] = std::log(st::math::normal_cdf(-x[i]));
    }
    double variance = 0.0;
    if (n % 2 == 1) {
        const double lc = std::lgamma(dn + 1.0) - 2.0 * std::lgamma(m + 1.0);
        for (size_t i = 0; i <= kSteps; ++i) {
            variance += x[i] * x[i] * f[i] * std::exp(lc + m * (lf[i] + ls[i])) * h;
        }
    } else {
        const double lc = 0.5 * (std::lgamma(dn + 1.0) - 2.0 * std::lgamma(m));
        double g0 = 0.0, g1 = 0.0, g2 = 0.0;  // integrals of y^j * upper part over y > x
        double prev = f[kSteps] * std::exp(lc + (m - 1.0) * ls[kSteps]);
        for (size_t i = kSteps; i-- > 0;) {
            const double cur = f[i] * std::exp(lc + (m - 1.0) * ls[i]);
            g0 += 0.5 * h * (cur + prev);
            g1 += 0.5 * h * (cur * x[i] + prev * x[i + 1]);
            g2 += 0.5 * h * (cur * x[i] * x[i] + prev * x[i + 1] * x[i + 1]);
            prev = cur;
            variance += f[i] * std::exp(lc + (m - 1.0) * lf[i]) *
                        (x[i] * x[i] * g0 + 2.0 * x[i] * g1 + g2) * 0.25 * h;
        }
    }
    return std::sqrt(dn * variance);
}

// Integrals above cost up to a millisecond; keep one result per subgroup size.
double cached(std::map<int, double>& cache, int n, double (*compute)(int)) {
    static std::mutex mutex;
    const std::lock_guard<std::mutex> lock(mutex);
    const auto it = cache.find(n);
    if (it != cache.end()) return it->second;
    return cache.emplace(n, compute(n)).first->second;
}

double d2_large(int n) {
    static std::map<int, double> cache;
    return cached(cache, n, [](int k) { return approx_d2(k); });
}

double d3_large(int n) {
    static std::map<int, double> cache;
    return cached(cache, n, [](int k) { return integrate_d3(k, approx_d2(k)); });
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
    c.d2 = d2_large(n);
    c.d3 = d3_large(n);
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
    static std::map<int, double> cache;
    return cached(cache, std::max(n, 2), [](int k) { return integrate_median_factor(k); });
}

// ---- Options ------------------------------------------------------------------

std::optional<double> parse_finite_number(std::string_view text) {
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front()))) text.remove_prefix(1);
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back()))) text.remove_suffix(1);
    if (!text.empty() && text.front() == '+') text.remove_prefix(1);
    double v = 0.0;
    const auto [end, ec] = st::core::from_chars(text.data(), text.data() + text.size(), v);
    if (ec != std::errc{} || end != text.data() + text.size() || !std::isfinite(v)) return std::nullopt;
    return v;
}

std::string option_text(const st::engine::ProcedureRequest& request, const std::string& key) {
    if (request.options.is_object() && request.options.contains(key)) {
        const auto& v = request.options[key];
        if (v.is_string()) return v.get<std::string>();
        if (!v.is_null()) return v.dump();
    }
    return {};
}

void OptionReader::fail(std::string message) {
    if (!error_) error_ = st::core::make_error(st::core::ErrorCode::InvalidArgument, std::move(message));
}

std::optional<double> OptionReader::parse(const std::string& key) {
    std::string text;
    if (request_.options.is_object() && request_.options.contains(key)) {
        const auto& v = request_.options[key];
        if (v.is_number()) {
            const double d = v.get<double>();
            if (!std::isfinite(d)) {
                fail("Option " + key + " must be a finite number.");
                return std::nullopt;
            }
            return d;
        }
        if (v.is_string()) {
            text = v.get<std::string>();
        } else if (!v.is_null()) {
            fail("Option " + key + " must be a number.");
            return std::nullopt;
        }
    }
    if (text.find_first_not_of(" \t\r\n") == std::string::npos) return std::nullopt;
    const auto d = parse_finite_number(text);
    if (!d) fail("Option " + key + ": '" + text + "' is not a number (use a decimal point).");
    return d;
}

double OptionReader::number(const std::string& key, double fallback, double lo, double hi) {
    const auto v = parse(key);
    if (!v) return fallback;
    if (*v < lo || *v > hi) {
        fail("Option " + key + " = " + fmt_num(*v, 6) + " is outside the allowed range " +
             fmt_num(lo, 6) + " to " + fmt_num(hi, 6) + ".");
        return fallback;
    }
    return *v;
}

int OptionReader::integer(const std::string& key, int fallback, int lo, int hi) {
    const double v = number(key, fallback, lo, hi);
    if (v != std::floor(v)) {
        fail("Option " + key + " must be a whole number.");
        return fallback;
    }
    return static_cast<int>(v);
}

std::optional<double> OptionReader::optional(const std::string& key) {
    if (request_.options.is_object() && request_.options.contains(key)) return parse(key);
    // Older scripts pass these values in the input fields.
    const std::string text = request_.input_str(key);
    if (text.empty()) return std::nullopt;
    const auto d = parse_finite_number(text);
    if (!d) fail(key + ": '" + text + "' is not a number (use a decimal point).");
    return d;
}

std::optional<double> OptionReader::optional_positive(const std::string& key) {
    const auto v = optional(key);
    if (v && *v <= 0.0) fail("Option " + key + " must be greater than 0.");
    return v;
}

double OptionReader::required(const std::string& key, const std::string& label) {
    const auto v = optional(key);
    if (!v) fail(label + " is required (option " + key + ").");
    return v.value_or(0.0);
}

std::string OptionReader::choice(const std::string& key, const std::string& fallback,
                                 const std::vector<std::string>& choices) {
    const std::string text = option_text(request_, key);
    if (text.empty()) return fallback;
    std::string list;
    for (const auto& c : choices) {
        if (st::model::Datasheet::name_eq(c, text)) return c;
        list += (list.empty() ? "" : ", ") + c;
    }
    fail("Option " + key + ": '" + text + "' is not one of " + list + ".");
    return fallback;
}

bool OptionReader::flag(const std::string& key, bool fallback) {
    return request_.option_bool(key, fallback);
}

RunsOptions read_runs_options(OptionReader& options) {
    RunsOptions r(options.flag("RunsRules", true));
    r.extended = r.enabled && options.flag("ExtendedRunsRules", false);
    return r;
}

st::engine::OptionSpec extended_runs_option() {
    return {"ExtendedRunsRules", "Apply Additional Runs Rules", st::engine::OptionKind::Bool, false, 0.0, 0.0,
            false, {}, "Also test for 15 points within 1 sigma, 8 points beyond 2 sigma and 8 alternating points."};
}

// ---- Runs rules ---------------------------------------------------------------

void RunsAnalysis::add(size_t index, int rule, std::string side, std::string message) {
    switch (rule) {
        case 1:
            ++rule1_count;
            if (ooc_indices.empty() || ooc_indices.back() != index) ooc_indices.push_back(index);
            break;
        case 2: ++rule2_count; break;
        case 3: ++rule3_count; break;
        case 4: ++rule4_count; break;
        case 5: ++rule5_count; break;
        case 6: ++rule6_count; break;
        case 7: ++rule7_count; break;
        case 8: ++rule8_count; break;
        default: ++rule9_count; break;
    }
    violations.push_back({index, rule, std::move(side), std::move(message)});
}

namespace {

// Rules 2 to 8. `side` holds value - center (0 = on the line); `z` holds the value in
// units of one third of a control-limit distance, or is empty when no zones exist.
void apply_pattern_rules(RunsAnalysis& res, const std::vector<double>& values,
                         const std::vector<double>& side, const std::vector<double>& z,
                         const RunsOptions& opt) {
    const size_t n = values.size();
    const auto zone_rule = [&](int rule, size_t window, int needed, double limit, const std::string& text) {
        for (size_t i = window - 1; i < n; ++i) {
            // The point being judged must itself be beyond the zone line.
            if (!std::isfinite(z[i]) || std::abs(z[i]) <= limit) continue;
            const double sign = (z[i] > 0.0) ? 1.0 : -1.0;
            int count = 0;
            for (size_t j = i + 1 - window; j <= i; ++j) {
                if (sign * z[j] > limit) ++count;
            }
            if (count >= needed) {
                res.add(i, rule, sign > 0.0 ? "upper" : "lower",
                        text + (sign > 0.0 ? "+" : "-") + (rule == 2 ? "2 sigma" : "1 sigma"));
            }
        }
    };
    if (opt.zones && !z.empty()) {
        zone_rule(2, 3, 2, 2.0, "Rule 2: 2 of 3 points beyond ");
        zone_rule(3, 5, 4, 1.0, "Rule 3: 4 of 5 points beyond ");
    }

    int same = 0, trend = 0, inside = 0, outside = 0, alternating = 0;
    double last_side = 0.0, last_step = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double s = std::isfinite(side[i]) ? side[i] : 0.0;
        same = (s == 0.0) ? 0 : ((s > 0.0) == (last_side > 0.0) && last_side != 0.0 ? same + 1 : 1);
        last_side = s;
        if (same >= 8) {
            res.add(i, 4, s > 0.0 ? "upper" : "lower",
                    s > 0.0 ? "Rule 4: 8+ consecutive points above CL" : "Rule 4: 8+ consecutive points below CL");
        }

        const double step = (i > 0 && std::isfinite(values[i] - values[i - 1])) ? values[i] - values[i - 1] : 0.0;
        const bool same_direction = step != 0.0 && last_step != 0.0 && (step > 0.0) == (last_step > 0.0);
        const bool reversed = step != 0.0 && last_step != 0.0 && !same_direction;
        // Both runs are counted in points: one step already joins two of them.
        trend = same_direction ? trend + 1 : (step != 0.0 ? 2 : 1);
        alternating = reversed ? alternating + 1 : (step != 0.0 ? 2 : 1);
        last_step = step;
        if (trend >= 8) {
            res.add(i, 5, step > 0.0 ? "upper" : "lower",
                    step > 0.0 ? "Rule 5: 8+ consecutive increasing points" : "Rule 5: 8+ consecutive decreasing points");
        }
        if (!opt.extended) continue;
        if (opt.zones && !z.empty()) {
            const double a = std::abs(z[i]);
            inside = (std::isfinite(a) && a < 1.0) ? inside + 1 : 0;
            outside = (std::isfinite(a) && a > 2.0) ? outside + 1 : 0;
            if (inside >= 15) res.add(i, 6, "both", "Rule 6: 15+ consecutive points within 1 sigma");
            if (outside >= 8) res.add(i, 7, "both", "Rule 7: 8+ consecutive points beyond 2 sigma");
        }
        if (alternating >= 8) res.add(i, 8, "both", "Rule 8: 8+ consecutive points alternating up and down");
    }
}

// Difference from the center line, with rounding noise treated as "on the line".
double offset_from_center(double value, double center) {
    const double d = value - center;
    return (std::abs(d) <= 1e-12 * std::max(std::abs(value), std::abs(center))) ? 0.0 : d;
}

}  // namespace

RunsAnalysis check_runs_rules(
    const std::vector<double>& values,
    const CenterLine& center,
    const std::vector<double>& sigma_per_point,
    double k_sigma,
    const RunsOptions& options) {
    RunsAnalysis res;
    const size_t n = values.size();
    if (n == 0 || sigma_per_point.size() != n) return res;

    std::vector<double> side(n, 0.0);
    std::vector<double> z(n, std::numeric_limits<double>::quiet_NaN());
    for (size_t i = 0; i < n; ++i) {
        if (!st::core::is_finite_data(values[i])) continue;
        side[i] = offset_from_center(values[i], center.at(i));
        const double s = sigma_per_point[i];
        if (std::isfinite(s) && s > 0.0) {
            z[i] = side[i] / s;
        } else {
            z[i] = (side[i] == 0.0) ? 0.0 : (side[i] > 0.0 ? 1e9 : -1e9);
        }
        if (std::abs(z[i]) > k_sigma) {
            const std::string name = (z[i] > 0.0) ? "upper" : "lower";
            res.add(i, 1, name, "Rule 1: point beyond " + fmt_num(k_sigma, 3) + " sigma (" + name + ")");
        }
        z[i] *= 3.0 / k_sigma;
    }
    if (options.enabled) apply_pattern_rules(res, values, side, z, options);
    return res;
}

RunsAnalysis check_runs_rules(
    const std::vector<double>& values,
    const CenterLine& center,
    double sigma,
    double k_sigma,
    const RunsOptions& options) {
    return check_runs_rules(values, center, std::vector<double>(values.size(), sigma), k_sigma, options);
}

RunsAnalysis check_limits_and_runs(
    const std::vector<double>& values,
    const CenterLine& center,
    const std::vector<double>& lcl,
    const std::vector<double>& ucl,
    const RunsOptions& options,
    const std::vector<double>& zone_sigma,
    const std::vector<double>& zone_sigma_below) {
    RunsAnalysis res;
    const size_t n = values.size();
    if (n == 0 || lcl.size() != n || ucl.size() != n) return res;

    std::vector<double> side(n, 0.0);
    std::vector<double> z;
    if (zone_sigma.size() == n) z.assign(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        if (!st::core::is_finite_data(values[i])) continue;
        side[i] = offset_from_center(values[i], center.at(i));
        if (!z.empty()) {
            const double sigma = (side[i] < 0.0 && zone_sigma_below.size() == n) ? zone_sigma_below[i] : zone_sigma[i];
            if (sigma > 0.0) z[i] = side[i] / sigma;
        }
        if (offset_from_center(values[i], ucl[i]) > 0.0) {
            res.add(i, 1, "upper", "Rule 1: point above UCL");
        } else if (offset_from_center(values[i], lcl[i]) < 0.0) {
            res.add(i, 1, "lower", "Rule 1: point below LCL");
        }
    }
    if (options.enabled) apply_pattern_rules(res, values, side, z, options);
    return res;
}

void apply_zero_run_rule(RunsAnalysis& runs, const std::vector<double>& values,
                         const std::vector<double>& prob_zero, double alpha) {
    double probability = 1.0;
    size_t length = 0;
    for (size_t i = 0; i < values.size() && i < prob_zero.size(); ++i) {
        if (values[i] != 0.0) {
            probability = 1.0;
            length = 0;
            continue;
        }
        probability *= prob_zero[i];
        ++length;
        if (probability <= alpha) {
            runs.add(i, 9, "lower", "Rule 9: " + std::to_string(length) + " consecutive zeros");
        }
    }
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

st::core::Result<const st::model::Column*> optional_column(
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request,
    const std::string& key) {
    if (request.input_str(key).empty()) return static_cast<const st::model::Column*>(nullptr);
    return require_column(databook, request, key);
}

std::vector<double> extract_numeric_column(
    const st::model::Column& col,
    const st::engine::ProcedureRequest& request) {
    return extract_series(col, request).values;
}

namespace {

// The application turns a Select expression into excluded rows. Those rows are not part of
// the series at all, while a row excluded by hand still occupies its place in it.
}  // namespace

bool is_filtered_out(const st::engine::ProcedureRequest& request, size_t row) {
    return !request.select_expr.empty() && request.is_row_excluded(row);
}

OrderedSeries extract_series(
    const st::model::Column& col,
    const st::engine::ProcedureRequest& request) {
    OrderedSeries out;
    bool gap = false;
    size_t position = 0;
    for (size_t r = 0; r < col.size(); ++r) {
        if (is_filtered_out(request, r)) continue;
        ++position;
        const double v = col.as_double(r);
        if (request.is_row_excluded(r) || !st::core::is_finite_data(v)) {
            gap = true;
            continue;
        }
        out.values.push_back(v);
        out.row_number.push_back(static_cast<double>(r + 1));
        out.position.push_back(static_cast<double>(position));
        out.labels.push_back(std::to_string(r + 1));
        out.follows_gap.push_back(gap && out.values.size() > 1);
        gap = false;
    }
    return out;
}

double OrderedSeries::MovingRanges::mean() const {
    double sum = 0.0;
    for (double r : ranges) sum += r;
    return ranges.empty() ? 0.0 : sum / static_cast<double>(ranges.size());
}

OrderedSeries::MovingRanges OrderedSeries::moving_ranges(size_t span) const {
    return moving_ranges_of(values, span);
}

OrderedSeries::MovingRanges OrderedSeries::moving_ranges_of(const std::vector<double>& v, size_t span) const {
    MovingRanges out;
    size_t run = 0;  // values since the last gap
    for (size_t i = 0; i < v.size(); ++i) {
        run = (i < follows_gap.size() && follows_gap[i]) ? 1 : run + 1;
        if (run < span) continue;
        const auto first = v.begin() + static_cast<std::ptrdiff_t>(i + 1 - span);
        const auto [lo, hi] = std::minmax_element(first, v.begin() + static_cast<std::ptrdiff_t>(i + 1));
        out.ranges.push_back(*hi - *lo);
        out.ends.push_back(i);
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

st::core::Result<SubgroupData> extract_subgroups(
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request,
    const std::string& data_key,
    const std::string& group_key,
    int default_subgroup_size) {
    const auto col_names = request.input_list(data_key);
    if (col_names.empty()) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Missing required input column(s): " + data_key);
    }
    std::vector<const st::model::Column*> cols;
    size_t n_rows = 0;
    for (const auto& name : col_names) {
        const auto* c = databook.resolve_column(name);
        if (!c) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Column not found: " + name);
        }
        cols.push_back(c);
        n_rows = std::max(n_rows, c->size());
    }
    auto grp_res = optional_column(databook, request, group_key);
    if (!grp_res) return grp_res.error();
    const st::model::Column* grp_col = *grp_res;

    const auto usable = [&](const st::model::Column& c, size_t r) {
        return r < c.size() && !request.is_row_excluded(r) && st::core::is_finite_data(c.as_double(r));
    };
    // Blank rows below the data are not empty subgroups.
    while (n_rows > 0 && std::none_of(cols.begin(), cols.end(),
                                      [&](const auto* c) { return usable(*c, n_rows - 1); })) {
        --n_rows;
    }

    std::vector<Subgroup> all;
    if (cols.size() > 1) {
        for (size_t r = 0; r < n_rows; ++r) {
            if (request.is_row_excluded(r)) continue;
            Subgroup sg;
            sg.label = (grp_col && r < grp_col->size() && !grp_col->is_missing(r)) ? grp_col->as_string(r)
                                                                                   : std::to_string(r + 1);
            sg.start_row = r;
            for (const auto* c : cols) {
                if (!usable(*c, r)) continue;
                sg.values.push_back(c->as_double(r));
                sg.rows.push_back(r);
            }
            all.push_back(std::move(sg));
        }
    } else if (grp_col) {
        for (size_t r = 0; r < std::min(n_rows, grp_col->size()); ++r) {
            if (request.is_row_excluded(r) || grp_col->is_missing(r)) continue;
            const std::string label = grp_col->as_string(r);
            if (all.empty() || all.back().label != label) all.push_back({label, {}, r, {}});
            if (!usable(*cols[0], r)) continue;
            all.back().values.push_back(cols[0]->as_double(r));
            all.back().rows.push_back(r);
        }
    } else {
        OptionReader opt(request);
        const auto size = static_cast<size_t>(opt.integer("SubgroupSize", default_subgroup_size, 2, 100000));
        if (opt.failed()) return opt.error();
        size_t position = 0;
        for (size_t r = 0; r < n_rows; ++r) {
            if (is_filtered_out(request, r)) continue;
            if (position % size == 0) all.push_back({std::to_string(position / size + 1), {}, r, {}});
            ++position;
            if (!usable(*cols[0], r)) continue;
            all.back().values.push_back(cols[0]->as_double(r));
            all.back().rows.push_back(r);
        }
    }

    SubgroupData out;
    std::string dropped;
    size_t n_dropped = 0;
    std::map<std::string, int> seen;
    for (auto& sg : all) {
        ++seen[sg.label];
        if (sg.values.size() >= 2) {
            out.groups.push_back(std::move(sg));
        } else if (++n_dropped <= 10) {
            dropped += (dropped.empty() ? "" : ", ") + sg.label;
        }
    }
    if (n_dropped > 0) {
        out.notes.push_back(std::to_string(n_dropped) + " subgroup(s) with fewer than 2 values were left out: " +
                            dropped + (n_dropped > 10 ? ", ..." : "") + ".");
    }
    if (grp_col && cols.size() == 1) {
        for (const auto& [label, count] : seen) {
            if (count > 1) {
                out.notes.push_back("Subgroup code '" + label + "' occurs in " + std::to_string(count) +
                                    " separate blocks of rows; each block is plotted as its own subgroup.");
                break;
            }
        }
    }
    if (out.groups.empty()) {
        return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                    "No subgroup has at least 2 values.");
    }
    return out;
}

st::core::Result<CountSampleData> extract_count_and_size(
    const st::model::DataBook& db,
    const st::engine::ProcedureRequest& req,
    CountKind kind,
    double default_size) {
    auto c_res = require_column(db, req, "Data");
    if (!c_res) return c_res.error();
    auto s_res = optional_column(db, req, "SampleSize");
    if (!s_res) return s_res.error();
    const st::model::Column* s_col = *s_res;
    OptionReader opt(req);
    const double fixed_size = opt.number("SampleSize", default_size, 1e-9, 1e12);
    if (opt.failed()) return opt.error();

    const auto series = extract_series(**c_res, req);
    CountSampleData kept;
    bool gap = false;
    for (size_t i = 0; i < series.values.size(); ++i) {
        gap = gap || series.follows_gap[i];
        const auto row = static_cast<size_t>(series.row_number[i]);
        const double c = series.values[i];
        double n = fixed_size;
        if (s_col) n = (row <= s_col->size()) ? s_col->as_double(row - 1) : std::numeric_limits<double>::quiet_NaN();
        if (!st::core::is_finite_data(n)) {
            gap = true;
            continue;
        }
        const std::string where = "Row " + std::to_string(row) + ": ";
        if (c < 0.0) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, where + "count " + fmt_num(c, 6) + " is negative.");
        }
        if (n <= 0.0) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        where + "sample size " + fmt_num(n, 6) + " must be greater than 0.");
        }
        if (kind == CountKind::Defectives && c > n) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                where + "count " + fmt_num(c, 6) + " exceeds the sample size " + fmt_num(n, 6) + ".");
        }
        kept.count.push_back(c);
        kept.size.push_back(n);
        kept.idx.push_back(static_cast<double>(row));
        kept.labels.push_back(std::to_string(row));
        kept.order.follows_gap.push_back(gap && kept.count.size() > 1);
        gap = false;
    }
    if (kept.count.empty()) {
        return st::core::make_error(st::core::ErrorCode::InsufficientData, "No valid rows found.");
    }
    return kept;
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
    const CenterLine& cl,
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
            if (!(std::abs(val - ref) <= 1e-9 * (1.0 + std::abs(ref)))) return false;  // NaN: the limit exists in places only
        }
        return true;
    };

    // A limit that does not exist (one-sided chart) is NaN throughout and is not drawn.
    const auto drawable = [](const std::vector<double>& v) {
        return std::any_of(v.begin(), v.end(), [](double a) { return std::isfinite(a); });
    };
    if (!drawable(ucl)) {
        plot.series.front().upper.clear();
    } else if (is_const(ucl)) {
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

    if (cl.per_point.empty() || is_const(cl.per_point)) {
        plot.ref_lines.push_back({true, cl.common, "CL = " + fmt_num(cl.common), "#16A34A", "solid"});
    } else {
        st::engine::PlotSeries cl_s;
        cl_s.name = "CL";
        cl_s.kind = st::engine::PlotKind::Line;
        cl_s.x = x;
        cl_s.y = cl.per_point;
        cl_s.color = "#16A34A";
        cl_s.show_line = true;
        cl_s.show_markers = false;
        plot.series.push_back(std::move(cl_s));
    }

    if (!drawable(lcl)) {
        plot.series.front().lower.clear();
    } else if (is_const(lcl)) {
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
    const RunsAnalysis& runs,
    const std::vector<std::string>& labels) {
    st::engine::TableOutput t;
    t.key = key;
    t.title = title;
    t.headers = {"Point", "Value", "Rule", "Side", "Description"};
    for (const auto& v : runs.violations) {
        const double val = (v.index < values.size()) ? values[v.index] : std::numeric_limits<double>::quiet_NaN();
        t.rows.push_back({
            (v.index < labels.size()) ? st::engine::CellValue{labels[v.index]}
                                      : st::engine::CellValue{static_cast<int64_t>(v.index + 1)},
            val,
            static_cast<int64_t>(v.rule),
            v.side,
            v.message
        });
    }
    if (runs.violations.empty()) {
        t.summary_text = "No out-of-control points or runs rules violations detected.";
    } else {
        std::string counts;
        const std::array<int, 9> by_rule = {runs.rule1_count, runs.rule2_count, runs.rule3_count, runs.rule4_count,
                                            runs.rule5_count, runs.rule6_count, runs.rule7_count, runs.rule8_count,
                                            runs.rule9_count};
        for (size_t r = 0; r < by_rule.size(); ++r) {
            if (by_rule[r] == 0) continue;
            counts += (counts.empty() ? "R" : ", R") + std::to_string(r + 1) + "=" + std::to_string(by_rule[r]);
        }
        t.summary_text = std::to_string(runs.violations.size()) + " violation(s) detected (" + counts + ").";
    }
    return t;
}

st::engine::TableOutput make_chart_points_table(
    const std::string& key,
    const std::string& title,
    const std::string& stat_label,
    const std::vector<std::string>& labels,
    const SampleSizes& sample_sizes,
    const std::vector<double>& values,
    const std::vector<double>& lcl,
    const CenterLine& cl,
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
        const double size = (i < sample_sizes.n.size()) ? sample_sizes.n[i] : 1.0;
        t.rows.push_back({
            (i < labels.size()) ? labels[i] : std::to_string(i + 1),
            (size == std::floor(size)) ? st::engine::CellValue{static_cast<int64_t>(size)}
                                       : st::engine::CellValue{size},
            values[i],
            (i < lcl.size()) ? lcl[i] : std::numeric_limits<double>::quiet_NaN(),
            cl.at(i),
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

std::optional<double> z_from_tail(double q) {
    if (!(q > 0.0) || !(q < 1.0)) return std::nullopt;
    return -st::math::normal_quantile(q);
}

double noncentral_t_cdf(double t, double df, double noncentrality) {
    // P(Z + delta <= t * U) with U = sqrt(chi2(df) / df), integrated over U (Simpson).
    if (!(df > 0.0) || !std::isfinite(t) || !std::isfinite(noncentrality)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double lo = std::sqrt(st::math::chi2_quantile(1e-14, df) / df);
    const double hi = std::sqrt(st::math::chi2_quantile(1.0 - 1e-14, df) / df);
    const double log_c = std::log(2.0) + 0.5 * df * std::log(0.5 * df) - std::lgamma(0.5 * df);
    constexpr int kSteps = 2000;
    const double h = (hi - lo) / kSteps;
    double sum = 0.0;
    for (int i = 0; i <= kSteps; ++i) {
        const double u = lo + i * h;
        if (u <= 0.0) continue;
        const double density = std::exp(log_c + (df - 1.0) * std::log(u) - 0.5 * df * u * u);
        const double weight = (i == 0 || i == kSteps) ? 1.0 : (i % 2 == 1 ? 4.0 : 2.0);
        sum += weight * density * st::math::normal_cdf(t * u - noncentrality);
    }
    return std::clamp(sum * h / 3.0, 0.0, 1.0);
}

st::core::Result<Eigen::MatrixXd> invert_covariance(
    const Eigen::MatrixXd& covariance,
    const std::vector<std::string>& names) {
    const Eigen::Index p = covariance.rows();
    Eigen::VectorXd scale(p);
    for (Eigen::Index j = 0; j < p; ++j) {
        if (!(covariance(j, j) > 0.0) || !std::isfinite(covariance(j, j))) {
            return st::core::make_error(st::core::ErrorCode::SingularMatrix,
                "Variable '" + (static_cast<size_t>(j) < names.size() ? names[static_cast<size_t>(j)]
                                                                       : std::to_string(j + 1)) +
                "' does not vary, so the covariance matrix cannot be inverted.");
        }
        scale(j) = 1.0 / std::sqrt(covariance(j, j));
    }
    const Eigen::MatrixXd corr = scale.asDiagonal() * covariance * scale.asDiagonal();
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(corr);
    if (eig.info() != Eigen::Success || eig.eigenvalues()(0) < 1e-10) {
        return st::core::make_error(st::core::ErrorCode::SingularMatrix,
            "Covariance matrix is singular: at least one variable is a linear combination of the others.");
    }
    const Eigen::MatrixXd corr_inv = eig.eigenvectors() * eig.eigenvalues().cwiseInverse().asDiagonal() *
                                     eig.eigenvectors().transpose();
    return Eigen::MatrixXd(scale.asDiagonal() * corr_inv * scale.asDiagonal());
}

}  // namespace st::proc::spc
