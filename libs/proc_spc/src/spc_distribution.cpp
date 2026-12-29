#include "spc_distribution.hpp"

#include "st/math/optimize.hpp"

#include <boost/math/special_functions/bessel.hpp>
#include <boost/math/special_functions/digamma.hpp>
#include <boost/math/special_functions/erf.hpp>
#include <boost/math/special_functions/trigamma.hpp>
#include <boost/math/tools/minima.hpp>

#include <cmath>
#include <numbers>
#include <numeric>

namespace st::proc::spc {

using st::core::ErrorCode;
using st::core::Result;
using st::math::DistKind;

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

std::optional<DistKind> library_kind(SpcDist kind) {
    switch (kind) {
        case SpcDist::Normal: return DistKind::Normal;
        case SpcDist::Cauchy: return DistKind::Cauchy;
        case SpcDist::Exponential: return DistKind::Exponential;
        case SpcDist::Gamma: return DistKind::Gamma;
        case SpcDist::Laplace: return DistKind::Laplace;
        case SpcDist::LargestExtremeValue: return DistKind::ExtremeValue;
        case SpcDist::Logistic: return DistKind::Logistic;
        case SpcDist::Loglogistic: return DistKind::Loglogistic;
        case SpcDist::Lognormal: return DistKind::Lognormal;
        case SpcDist::Pareto: return DistKind::Pareto;
        case SpcDist::Weibull: return DistKind::Weibull;
        default: return std::nullopt;
    }
}

double library_sf(DistKind kind, double x, const std::vector<double>& p) {
    const double a = p[0], b = p.size() > 1 ? p[1] : 1.0;
    const double z = (x - a) / b;
    switch (kind) {
        case DistKind::Normal: return st::math::normal_sf(x, a, b);
        case DistKind::Lognormal: return x <= 0.0 ? 1.0 : st::math::normal_sf(std::log(x), a, b);
        case DistKind::Exponential: return x <= 0.0 ? 1.0 : std::exp(-a * x);
        case DistKind::Weibull: return x <= 0.0 ? 1.0 : std::exp(-std::pow(x / b, a));
        case DistKind::Gamma: return st::math::gamma_sf(x, a, b);
        case DistKind::Logistic: return 1.0 / (1.0 + std::exp(z));
        case DistKind::Loglogistic: return x <= 0.0 ? 1.0 : 1.0 / (1.0 + std::exp((std::log(x) - a) / b));
        case DistKind::ExtremeValue: return -std::expm1(-std::exp(-z));
        case DistKind::Laplace: return z >= 0.0 ? 0.5 * std::exp(-z) : 1.0 - 0.5 * std::exp(z);
        case DistKind::Cauchy: return std::atan2(1.0, z) / std::numbers::pi;
        case DistKind::Pareto: return x <= b ? 1.0 : std::pow(b / x, a);
        default: return 1.0 - st::math::dist_cdf(kind, x, p);
    }
}

double library_cdf(DistKind kind, double x, const std::vector<double>& p) {
    if (kind == DistKind::Weibull) return x <= 0.0 ? 0.0 : -std::expm1(-std::pow(x / p[1], p[0]));
    if (kind == DistKind::Exponential) return x <= 0.0 ? 0.0 : -std::expm1(-p[0] * x);
    if (kind == DistKind::Pareto) return x <= p[1] ? 0.0 : -std::expm1(p[0] * std::log(p[1] / x));
    if (kind == DistKind::Cauchy) return std::atan2(1.0, -(x - p[0]) / p[1]) / std::numbers::pi;
    return st::math::dist_cdf(kind, x, p);
}

double log_normal_tail(double a) {  // ln P(Z > a), a >= 0
    if (a < 30.0) return std::log(st::math::normal_sf(a));
    const double r = 1.0 / (a * a);
    return -0.5 * a * a - std::log(a) - 0.5 * std::log(2.0 * std::numbers::pi) + std::log1p(-r * (1.0 - 3.0 * r * (1.0 - 5.0 * r)));
}

struct Tails { double below, above; };

// ln(1 + e^x)
double softplus(double x) { return x > 0.0 ? x + std::log1p(std::exp(-x)) : std::log1p(std::exp(x)); }

// Johnson curves: z = gamma + delta g((x - location) / scale) is standard normal. p[4] is the family.
constexpr double kSB = -1.0, kSL = 0.0;

double johnson_z(double x, const std::vector<double>& p) {
    const double y = (x - p[0]) / p[1];
    if (p[4] == kSB) return y <= 0.0 ? -kInf : (y >= 1.0 ? kInf : p[2] + p[3] * std::log(y / (1.0 - y)));
    if (p[4] == kSL) return y <= 0.0 ? -kInf : p[2] + p[3] * std::log(y);
    return p[2] + p[3] * std::asinh(y);
}
double johnson_x(double z, const std::vector<double>& p) {
    const double u = (z - p[2]) / p[3];
    if (p[4] == kSB) return p[0] + p[1] / (1.0 + std::exp(-u));
    return p[0] + p[1] * (p[4] == kSL ? std::exp(u) : std::sinh(u));
}

// Distributions that st_math does not have. x is relative to the threshold.
Tails own_tails(SpcDist kind, double x, const std::vector<double>& p) {
    switch (kind) {
        case SpcDist::SmallestExtremeValue: {
            const double e = std::exp((x - p[0]) / p[1]);
            return {-std::expm1(-e), std::exp(-e)};
        }
        case SpcDist::BirnbaumSaunders: {
            if (x <= 0.0) return {0.0, 1.0};
            const double z = (std::sqrt(x / p[1]) - std::sqrt(p[1] / x)) / p[0];
            return {st::math::normal_cdf(z), st::math::normal_sf(z)};
        }
        case SpcDist::InverseGaussian: {
            if (x <= 0.0) return {0.0, 1.0};
            const double root = std::sqrt(p[1] / x);
            const double b = root * (x / p[0] - 1.0), a = root * (x / p[0] + 1.0);
            const double second = std::exp(2.0 * p[1] / p[0] + log_normal_tail(a));
            return {std::min(1.0, st::math::normal_cdf(b) + second), std::max(0.0, st::math::normal_sf(b) - second)};
        }
        case SpcDist::ExponentialPower: {
            const double z = (x - p[0]) / p[1];
            const double tail = 0.5 * st::math::gamma_sf(std::pow(std::abs(z), p[2]), 1.0 / p[2], 1.0);
            return z >= 0.0 ? Tails{1.0 - tail, tail} : Tails{tail, 1.0 - tail};
        }
        case SpcDist::FoldedNormal: {
            if (x <= 0.0) return {0.0, 1.0};
            const double a = (x - p[0]) / p[1], b = (x + p[0]) / p[1];
            return {std::max(0.0, st::math::normal_cdf(a) - st::math::normal_sf(b)), st::math::normal_sf(a) + st::math::normal_sf(b)};
        }
        case SpcDist::HalfNormal: {
            if (x <= 0.0) return {0.0, 1.0};
            return {boost::math::erf(x / p[0] / std::numbers::sqrt2), 2.0 * st::math::normal_sf(x / p[0])};
        }
        case SpcDist::Maxwell: {
            if (x <= 0.0) return {0.0, 1.0};
            const double q = 0.5 * (x / p[0]) * (x / p[0]);
            return {st::math::gamma_cdf(q, 1.5, 1.0), st::math::gamma_sf(q, 1.5, 1.0)};
        }
        case SpcDist::Rayleigh: {
            if (x <= 0.0) return {0.0, 1.0};
            const double q = (x / p[0]) * (x / p[0]);
            return {-std::expm1(-q), std::exp(-q)};
        }
        case SpcDist::ParetoStandard: {
            if (x <= 1.0) return {0.0, 1.0};
            return {-std::expm1(-p[0] * std::log(x)), std::exp(-p[0] * std::log(x))};
        }
        case SpcDist::GeneralizedGamma: {
            if (x <= 0.0) return {0.0, 1.0};
            const double k = 1.0 / (p[2] * p[2]), q = k * std::exp(p[2] * (std::log(x) - p[0]) / p[1]);
            return {st::math::gamma_cdf(q, k, 1.0), st::math::gamma_sf(q, k, 1.0)};
        }
        case SpcDist::GeneralizedLogistic: {
            const double log_f = -p[2] * softplus(-(x - p[0]) / p[1]);
            return {std::exp(log_f), -std::expm1(log_f)};
        }
        case SpcDist::Johnson: {
            const double z = johnson_z(x, p);
            return {st::math::normal_cdf(z), st::math::normal_sf(z)};
        }
        default: return {kNaN, kNaN};
    }
}

double own_log_pdf(SpcDist kind, double x, const std::vector<double>& p) {
    const double log_root = 0.5 * std::log(2.0 * std::numbers::pi);
    switch (kind) {
        case SpcDist::SmallestExtremeValue: {
            const double z = (x - p[0]) / p[1];
            return z - std::exp(z) - std::log(p[1]);
        }
        case SpcDist::BirnbaumSaunders: {
            if (x <= 0.0) return -kInf;
            const double r = std::sqrt(x / p[1]), z = (r - 1.0 / r) / p[0];
            return std::log((r + 1.0 / r) / (2.0 * p[0] * x)) - log_root - 0.5 * z * z;
        }
        case SpcDist::InverseGaussian: {
            if (x <= 0.0) return -kInf;
            const double d = x / p[0] - 1.0;
            return 0.5 * std::log(p[1] / (x * x * x)) - log_root - 0.5 * p[1] * d * d / x;
        }
        case SpcDist::ExponentialPower:
            return std::log(p[2] / (2.0 * p[1])) - std::lgamma(1.0 / p[2]) - std::pow(std::abs(x - p[0]) / p[1], p[2]);
        case SpcDist::FoldedNormal: {
            if (x < 0.0) return -kInf;
            const double z = (x - p[0]) / p[1];
            return -std::log(p[1]) - log_root - 0.5 * z * z + std::log1p(std::exp(-2.0 * p[0] * x / (p[1] * p[1])));
        }
        case SpcDist::HalfNormal:
            return x < 0.0 ? -kInf : std::numbers::ln2 - std::log(p[0]) - log_root - 0.5 * (x / p[0]) * (x / p[0]);
        case SpcDist::Maxwell:
            return x <= 0.0 ? -kInf : std::numbers::ln2 - log_root + 2.0 * std::log(x) - 3.0 * std::log(p[0]) - 0.5 * (x / p[0]) * (x / p[0]);
        case SpcDist::Rayleigh:
            return x <= 0.0 ? -kInf : std::numbers::ln2 + std::log(x) - 2.0 * std::log(p[0]) - (x / p[0]) * (x / p[0]);
        case SpcDist::ParetoStandard: return x < 1.0 ? -kInf : std::log(p[0]) - (p[0] + 1.0) * std::log(x);
        case SpcDist::GeneralizedGamma: {
            if (x <= 0.0) return -kInf;
            const double k = 1.0 / (p[2] * p[2]), v = p[2] * (std::log(x) - p[0]) / p[1];
            return std::log(p[2] / (p[1] * x)) - std::lgamma(k) + k * (v + std::log(k) - std::exp(v));
        }
        case SpcDist::GeneralizedLogistic: {
            const double z = (x - p[0]) / p[1];
            return std::log(p[2] / p[1]) - z - (1.0 + p[2]) * softplus(-z);
        }
        case SpcDist::Johnson: {
            const double y = (x - p[0]) / p[1], z = johnson_z(x, p);
            if (!std::isfinite(z)) return -kInf;
            const double slope = p[4] == kSB ? y * (1.0 - y) : (p[4] == kSL ? y : std::sqrt(1.0 + y * y));
            return std::log(p[3] / (p[1] * slope)) - log_root - 0.5 * z * z;
        }
        default: return kNaN;
    }
}

// Largest value of f inside an interval, found on a grid and then refined. `inside` is false when
// f keeps rising towards an end, or gains no more than rounding error over the value there.
struct InteriorMaximum { double at{0.0}, value{-kInf}; bool inside{false}; };

template <typename F>
InteriorMaximum interior_maximum(const F& f, double from, double to, int steps, bool above_low_end = true) {
    const double h = (to - from) / steps;
    std::vector<double> v;
    for (int i = 0; i <= steps; ++i) v.push_back(f(from + i * h));
    int best = -1;
    for (int i = 1; i < steps; ++i) {
        const auto s = static_cast<size_t>(i);
        if (v[s] > v[s - 1] && v[s] >= v[s + 1] && (best < 0 || v[s] > v[static_cast<size_t>(best)])) best = i;
    }
    InteriorMaximum out;
    if (best < 0) return out;
    const double top = v[static_cast<size_t>(best)];
    if (!(top - v.back() > 1e-6) || (above_low_end && !(top - v.front() > 1e-6))) return out;
    std::uintmax_t evaluations = 100;
    out.at = boost::math::tools::brent_find_minima([&](double t) { return -f(t); }, from + (best - 1) * h, from + (best + 1) * h, 26, evaluations).first;
    out.value = f(out.at);
    out.inside = true;
    return out;
}

// Generalized logistic distribution of t with a given shape: density proportional to
// e^-z / (1 + e^-z)^(1 + shape), z = a t - b. Its log likelihood is concave in a and b, which
// hold the starting values and receive the result.
double fit_logistic(const std::vector<double>& t, double shape, double& a, double& b) {
    const double n = static_cast<double>(t.size());
    const auto value = [&](double a_, double b_) {
        double sum = n * std::log(shape * a_);
        for (double v : t) {
            const double z = a_ * v - b_;
            sum -= z + (1.0 + shape) * softplus(-z);
        }
        return sum;
    };
    double best = value(a, b);
    for (int i = 0; i < 100; ++i) {
        double ga = n / a, gb = 0.0, haa = n / (a * a), hab = 0.0, hbb = 0.0;
        for (double v : t) {
            const double q = 1.0 / (1.0 + std::exp(a * v - b)), g = (1.0 + shape) * q - 1.0, c = (1.0 + shape) * q * (1.0 - q);
            ga += g * v;
            gb -= g;
            haa += c * v * v;
            hab -= c * v;
            hbb += c;
        }
        const double det = haa * hbb - hab * hab;
        if (!(det > 0.0)) return -kInf;
        const double da = (hbb * ga - hab * gb) / det, db = (haa * gb - hab * ga) / det;
        if (ga * da + gb * db <= 1e-10 * n && a + da > 0.0) {  // the next step is exact to rounding
            a += da;
            b += db;
            return value(a, b);
        }
        double step = 1.0, next = -kInf;
        for (; step > 1e-10; step *= 0.5) {
            if (a + step * da > 0.0 && (next = value(a + step * da, b + step * db)) >= best) break;
        }
        if (step <= 1e-10) break;  // no further improvement within rounding
        a += step * da;
        b += step * db;
        best = next;
    }
    return best;
}

st::core::Error not_identifiable(const char* name, const std::string& reason) {
    return st::core::make_error(ErrorCode::InvalidArgument,
        "The " + std::string(name) + " distribution cannot be identified from these data: " + reason);
}

// ---- Johnson curves from the first four moments

// Squared skewness and kurtosis of an SU curve, w = exp(delta^-2), m = gamma / delta.
std::pair<double, double> su_shape(double w, double m) {
    const double c2 = std::cosh(2.0 * m), d = w * c2 + 1.0;
    const double s = w * (w + 2.0) * std::sinh(3.0 * m) + 3.0 * std::sinh(m);
    return {0.5 * w * (w - 1.0) * s * s / (d * d * d),
            (w * w * (w * w * (w * (w + 2.0) + 3.0) - 3.0) * std::cosh(4.0 * m) + 4.0 * w * w * (w + 2.0) * c2 + 3.0 * (2.0 * w + 1.0)) /
                (2.0 * d * d)};
}

struct ShapeMoments { double mean, sd, skewness, kurtosis; };

// Moments of 1 / (1 + exp((gamma - z) / delta)) for standard normal z. The trapezoidal rule
// converges geometrically once its step is small next to delta.
ShapeMoments sb_moments(double gamma, double delta) {
    const double h = std::min(0.25, 0.5 * delta);
    const int m = static_cast<int>(std::ceil(9.0 / h));
    std::vector<std::pair<double, double>> node;
    double total = 0.0, mean = 0.0;
    for (int i = -m; i <= m; ++i) {
        const double z = i * h, w = std::exp(-0.5 * z * z);
        node.emplace_back(w, 1.0 / (1.0 + std::exp((gamma - z) / delta)));
        total += w;
        mean += w * node.back().second;
    }
    mean /= total;
    double m2 = 0.0, m3 = 0.0, m4 = 0.0;
    for (const auto& [w, y] : node) {
        const double d = y / mean - 1.0;
        m2 += w * d * d / total;
        m3 += w * d * d * d / total;
        m4 += w * d * d * d * d / total;
    }
    return {mean, mean * std::sqrt(m2), m3 / std::pow(m2, 1.5), m4 / (m2 * m2)};
}

// Family and parameters with these moments (Johnson 1949). On the lognormal line the curve is SL.
Result<std::vector<double>> johnson_from_moments(const SampleMoments& s) {
    const auto fail = [](const std::string& reason) { return not_identifiable("Johnson", reason); };
    const double b1 = s.skewness * s.skewness, skew = std::sqrt(b1);
    double b2 = s.kurtosis + 3.0;
    if (!std::isfinite(b1) || !std::isfinite(b2)) return fail("the skewness and kurtosis need at least 4 different values.");
    if (b2 <= b1 + 1.0) return fail("no distribution has their bias-corrected skewness and kurtosis.");
    if (b1 < 1e-3 && std::abs(b2 - 3.0) < 1e-2) return fail("their skewness and kurtosis are those of a normal distribution. Use Normal.");

    const auto bisect = [](const auto& too_low, double lo, double hi) {
        for (int i = 0; i < 200 && hi - lo > 1e-15 * std::max(1.0, std::abs(hi)); ++i) {
            const double mid = 0.5 * (lo + hi);
            (too_low(mid) ? lo : hi) = mid;
        }
        return 0.5 * (lo + hi);
    };
    // Lognormal curve with this skewness: (w - 1)(w + 2)^2 = b1. Its kurtosis separates SB from SU.
    const double w_line = 1.0 + bisect([&](double v) { return v * (v + 3.0) * (v + 3.0) < b1; }, 0.0, std::max(1.0, b1));
    const double line = w_line * w_line * (w_line * (w_line + 2.0) + 3.0) - 3.0;
    constexpr double kNear = 1e-3;
    if (std::abs(b2 - line) < kNear) {
        if (s.skewness > 0.0) {
            const double delta = 1.0 / std::sqrt(std::log(w_line));
            const double spread = s.sd / std::sqrt(w_line * (w_line - 1.0));  // exp(-gamma / delta)
            return std::vector<double>{s.mean - spread * std::sqrt(w_line), 1.0, -delta * std::log(spread), delta, kSL};
        }
        b2 = line + kNear;  // SL has no curve skewed to the left; the nearest one is SU
    }
    if (b2 > line) {
        const auto m_for = [&](double w) { return bisect([&](double m) { return su_shape(w, m).first < b1; }, 0.0, 30.0); };
        const auto too_low = [&](double v) { return su_shape(1.0 + v, m_for(1.0 + v)).second < b2; };
        double hi = std::max(1e-3, 2.0 * (w_line - 1.0));
        while (too_low(hi) && hi < 1e6) hi *= 2.0;
        const double w = 1.0 + bisect(too_low, w_line - 1.0, hi), m = m_for(w);
        const double delta = 1.0 / std::sqrt(std::log(w));
        const double scale = s.sd / std::sqrt(0.5 * (w - 1.0) * (w * std::cosh(2.0 * m) + 1.0));
        const double side = s.skewness > 0.0 ? -1.0 : 1.0;  // sign of gamma
        return std::vector<double>{s.mean + side * scale * std::sqrt(w) * std::sinh(m), scale, side * delta * m, delta, 1.0};
    }
    // SB, for data skewed to the right; the other side is its mirror image.
    const double delta_line = b1 > 0.0 ? 1.0 / std::sqrt(std::log(w_line)) : 100.0;
    const auto gamma_for = [&](double delta) {
        return bisect([&](double g) { return sb_moments(g, delta).skewness < skew; }, 0.0, 300.0 * delta);
    };
    const double delta = bisect([&](double d) { return sb_moments(b1 > 0.0 ? gamma_for(d) : 0.0, d).kurtosis < b2; },
                                std::min(0.02, 0.5 * delta_line), std::min(100.0, delta_line));
    const double gamma = b1 > 0.0 ? gamma_for(delta) : 0.0;
    const auto found = sb_moments(gamma, delta);
    if (std::abs(found.skewness - skew) > 1e-6 || std::abs(found.kurtosis - b2) > 1e-6) {
        return fail("they fall into two separate groups, which is outside the range computed for SB curves.");
    }
    const double scale = s.sd / found.sd;
    if (s.skewness >= 0.0) return std::vector<double>{s.mean - scale * found.mean, scale, gamma, delta, kSB};
    return std::vector<double>{s.mean - scale * (1.0 - found.mean), scale, -gamma, delta, kSB};
}

// Generalized gamma: for a given shape, u^c / mean(u^c) has a gamma distribution, and the
// likelihood is concave in c = shape / scale.
double generalized_gamma_profile(const std::vector<double>& y, double shape, double& c, double& log_moment) {
    const double n = static_cast<double>(y.size()), k = 1.0 / (shape * shape);
    const double mean = std::accumulate(y.begin(), y.end(), 0.0) / n, top = *std::max_element(y.begin(), y.end());
    for (int i = 0; i < 100; ++i) {
        double s0 = 0.0, s1 = 0.0, s2 = 0.0;
        for (double v : y) {
            const double d = v - top, w = std::exp(c * d);
            s0 += w;
            s1 += w * d;
            s2 += w * d * d;
        }
        log_moment = c * top + std::log(s0 / n);  // ln mean(u^c)
        const double f = 1.0 / c + k * (mean - top - s1 / s0), slope = 1.0 / (c * c) + k * (s2 / s0 - (s1 / s0) * (s1 / s0));
        const double next = c + f / slope > 0.0 ? c + f / slope : 0.5 * c;
        const bool done = std::abs(next - c) <= 1e-13 * c;
        if (done) break;
        c = next;
    }
    return n * (std::log(c) - std::lgamma(k) + k * (std::log(k) + c * mean - log_moment - 1.0) - mean);
}

Result<SpcDistribution> fit_own(SpcDist kind, const std::vector<double>& x) {
    const double n = static_cast<double>(x.size());
    const auto s = st::math::compute_summary_stats(x);
    if (x.size() < 2 || st::math::effectively_constant(x)) {
        return st::core::make_error(ErrorCode::InvalidArgument, "Distribution fitting requires data that vary");
    }
    const bool zero_allowed = kind == SpcDist::FoldedNormal || kind == SpcDist::HalfNormal;
    if (zero_allowed ? s.minimum < 0.0 : spc_distribution_info(kind).positive && !(s.minimum > 0.0)) {
        return st::core::make_error(ErrorCode::InvalidArgument, std::string(spc_distribution_info(kind).name) +
                                                                    (zero_allowed ? " requires non-negative data" : " requires positive data"));
    }
    SpcDistribution d;
    d.kind = kind;
    const char* name = spc_distribution_info(kind).name;
    double square = 0.0;  // mean of (x / largest)^2
    for (double v : x) square += (v / s.maximum) * (v / s.maximum) / n;
    if (kind == SpcDist::SmallestExtremeValue) {
        std::vector<double> minus;
        for (double v : x) minus.push_back(-v);
        const auto fit = st::math::fit_distribution(DistKind::ExtremeValue, minus);
        if (!fit) return fit.error();
        d.params = {-fit->params[0], fit->params[1]};
    } else if (kind == SpcDist::InverseGaussian) {
        double sum = 0.0;
        for (double v : x) sum += (v - s.mean) * (v - s.mean) / v;
        d.params = {s.mean, n * s.mean * s.mean / sum};
    } else if (kind == SpcDist::BirnbaumSaunders) {
        // Likelihood equation for the scale b, which lies between the harmonic and the arithmetic mean.
        double inverse = 0.0;
        for (double v : x) inverse += 1.0 / v / n;
        const double r = 1.0 / inverse;
        const auto equation = [&](double b) {
            double k = 0.0;
            for (double v : x) k += 1.0 / (b + v) / n;
            k = 1.0 / k;
            return b * b - b * (2.0 * r + k) + r * (s.mean + k);
        };
        double lo = r, hi = s.mean;
        for (int i = 0; i < 200 && hi - lo > 1e-15 * hi; ++i) {
            const double mid = 0.5 * (lo + hi);
            (equation(mid) > 0.0 ? lo : hi) = mid;
        }
        const double b = 0.5 * (lo + hi);
        d.params = {std::sqrt(s.mean / b + b / r - 2.0), b};
    } else if (kind == SpcDist::HalfNormal) {
        d.params = {s.maximum * std::sqrt(square)};
    } else if (kind == SpcDist::Maxwell) {
        d.params = {s.maximum * std::sqrt(square / 3.0)};
    } else if (kind == SpcDist::Rayleigh) {
        d.params = {s.maximum * std::sqrt(square)};
    } else if (kind == SpcDist::ParetoStandard) {
        if (s.minimum < 1.0) return st::core::make_error(ErrorCode::InvalidArgument, "ParetoStandard requires data of at least 1");
        double sum = 0.0;
        for (double v : x) sum += std::log(v);
        d.params = {n / sum};
    } else if (kind == SpcDist::FoldedNormal) {
        // At the maximum location^2 + scale^2 is the mean square, which leaves one unknown: r = location / root mean square.
        const double root = s.maximum * std::sqrt(square);
        const auto value = [&](double r) {
            const double v = 1.0 - r * r;
            double sum = -0.5 * n * (std::log(v) + (1.0 + r * r) / v);
            for (double a : x) sum += softplus(-2.0 * r * a / root / v) + r * a / root / v;
            return sum;
        };
        const auto top = interior_maximum(value, 0.0, 1.0 - 1e-9, 200, false);
        // Data that spread at least like a half normal distribution have their maximum at location 0.
        const double r = top.inside && top.value > value(0.0) + 1e-9 ? top.at : 0.0;
        d.params = {r * root, root * std::sqrt(1.0 - r * r)};
    } else if (kind == SpcDist::GeneralizedGamma) {
        if (x.size() < 4) return not_identifiable(name, "at least 4 values are needed.");
        std::vector<double> y;
        for (double v : x) y.push_back(std::log(v));
        const auto log_stats = st::math::compute_summary_stats(y);
        const double sd = log_stats.stddev * std::sqrt((n - 1.0) / n), start = 1.0 / sd;
        double c = start, log_moment = 0.0;
        const auto value = [&](double log_shape) {
            const double v = generalized_gamma_profile(y, std::exp(log_shape), c, log_moment);
            if (!std::isfinite(v) || !std::isfinite(c)) c = start;
            return std::isfinite(v) ? v : -kInf;
        };
        const auto top = interior_maximum(value, std::log(0.03), std::log(30.0), 70);
        const double lognormal = -n * (log_stats.mean + std::log(sd) + 0.5 * std::log(2.0 * std::numbers::pi) + 0.5);
        if (!top.inside || !(top.value - lognormal > 1e-6)) {
            return not_identifiable(name, "the likelihood has no maximum at a positive shape. It keeps rising towards the Lognormal distribution "
                                          "(shape 0) or towards a distribution that ends at the largest value.");
        }
        (void)value(top.at);
        const double shape = std::exp(top.at);
        d.params = {log_moment / c, shape / c, shape};  // u^c / mean(u^c) = exp(shape (ln u - location) / scale)
    } else if (kind == SpcDist::GeneralizedLogistic) {
        if (x.size() < 4) return not_identifiable(name, "at least 4 values are needed.");
        std::vector<double> t;
        for (double v : x) t.push_back((v - s.mean) / s.stddev);
        double a = 1.8, b = 0.0;
        const auto value = [&](double log_shape) {
            const double v = fit_logistic(t, std::exp(log_shape), a, b);
            if (!std::isfinite(v)) a = 1.8, b = 0.0;
            return std::isfinite(v) ? v : -kInf;
        };
        const auto top = interior_maximum(value, std::log(0.02), std::log(2000.0), 30);
        if (!top.inside) {
            return not_identifiable(name, "the likelihood has no maximum in the shape. It keeps rising towards the LargestExtremeValue "
                                          "distribution (large shape) or towards an exponential distribution skewed to the left (shape 0).");
        }
        (void)value(top.at);
        d.params = {s.mean + s.stddev * b / a, s.stddev / a, std::exp(top.at)};
    } else if (kind == SpcDist::Johnson) {
        auto p = johnson_from_moments(sample_moments(x));
        if (!p) return p.error();
        d.params = *p;
        for (double v : x) {
            if (std::isfinite(johnson_z(v, d.params))) continue;
            return not_identifiable(name, "the curve with their skewness and kurtosis ends before the value " + fmt_num(v, 6) + ".");
        }
    } else {
        // Exponential power with density proportional to exp(-|z|^p), p from 1 (Laplace) to 50.
        const auto scale_for = [&](double centre, double p) {
            double sum = 0.0;
            for (double v : x) sum += std::pow(std::abs(v - centre) / s.stddev, p);
            return s.stddev * std::pow(p * sum / n, 1.0 / p);
        };
        const auto centre_for = [&](double p) {
            if (p <= 1.0) return s.median;
            return st::math::minimize_1d([&](double c) { return scale_for(c, p); }, s.minimum, s.maximum, 1e-10).x[0];
        };
        const auto objective = [&](double log_p) {
            const double p = std::exp(log_p);
            return std::log(scale_for(centre_for(p), p)) + 1.0 / p + std::lgamma(1.0 / p) - log_p;
        };
        double p = std::exp(st::math::minimize_1d(objective, 0.0, std::log(50.0), 1e-8).x[0]);
        if (objective(0.0) <= objective(std::log(p))) p = 1.0;
        const double centre = centre_for(p);
        d.params = {centre, scale_for(centre, p), p};
    }
    for (double v : x) d.log_likelihood += own_log_pdf(kind, v, d.params);
    return d;
}

}  // namespace

const std::vector<SpcDistInfo>& spc_distributions() {
    static const std::vector<SpcDistInfo> list = {
        {SpcDist::Normal, "Normal", false, false, {"mean", "std_dev"}},
        {SpcDist::Cauchy, "Cauchy", false, false, {"location", "scale"}},
        {SpcDist::Exponential, "Exponential", true, true, {"rate"}},
        {SpcDist::Gamma, "Gamma", true, true, {"shape", "scale"}},
        {SpcDist::Laplace, "Laplace", false, false, {"location", "scale"}},
        {SpcDist::LargestExtremeValue, "LargestExtremeValue", false, false, {"location", "scale"}},
        {SpcDist::Logistic, "Logistic", false, false, {"location", "scale"}},
        {SpcDist::Loglogistic, "Loglogistic", true, true, {"location_log", "scale_log"}},
        {SpcDist::Lognormal, "Lognormal", true, true, {"mu_log", "sigma_log"}},
        {SpcDist::Pareto, "Pareto", true, false, {"shape", "scale"}},
        {SpcDist::Weibull, "Weibull", true, true, {"shape", "scale"}},
        {SpcDist::BirnbaumSaunders, "BirnbaumSaunders", true, false, {"shape", "scale"}},
        {SpcDist::ExponentialPower, "ExponentialPower", false, false, {"location", "scale", "power"}},
        {SpcDist::InverseGaussian, "InverseGaussian", true, false, {"mean", "shape"}},
        {SpcDist::SmallestExtremeValue, "SmallestExtremeValue", false, false, {"location", "scale"}},
        {SpcDist::FoldedNormal, "FoldedNormal", true, false, {"location", "scale"}},
        {SpcDist::GeneralizedGamma, "GeneralizedGamma", true, false, {"location_log", "scale_log", "shape"}},
        {SpcDist::GeneralizedLogistic, "GeneralizedLogistic", false, false, {"location", "scale", "shape"}},
        {SpcDist::HalfNormal, "HalfNormal", true, true, {"scale"}},
        {SpcDist::Johnson, "Johnson", false, false, {"location", "scale", "gamma", "delta", "family"}},
        {SpcDist::Maxwell, "Maxwell", true, true, {"scale"}},
        {SpcDist::ParetoStandard, "ParetoStandard", true, false, {"shape"}},
        {SpcDist::Rayleigh, "Rayleigh", true, true, {"scale"}}};
    return list;
}

const SpcDistInfo& spc_distribution_info(SpcDist kind) {
    for (const auto& d : spc_distributions()) if (d.kind == kind) return d;
    return spc_distributions().front();
}

std::vector<std::string> spc_distribution_names() {
    std::vector<std::string> names;
    for (const auto& d : spc_distributions()) names.push_back(d.name);
    return names;
}

SpcDist spc_distribution_from_name(const std::string& name) {
    for (const auto& d : spc_distributions()) if (name == d.name) return d.kind;
    return SpcDist::Normal;
}

double SpcDistribution::pdf(double x) const {
    const auto lib = library_kind(kind);
    return lib ? st::math::dist_pdf(*lib, x - threshold, params) : std::exp(own_log_pdf(kind, x - threshold, params));
}
double SpcDistribution::cdf(double x) const {
    const auto lib = library_kind(kind);
    return lib ? library_cdf(*lib, x - threshold, params) : own_tails(kind, x - threshold, params).below;
}
double SpcDistribution::sf(double x) const {
    const auto lib = library_kind(kind);
    return lib ? library_sf(*lib, x - threshold, params) : own_tails(kind, x - threshold, params).above;
}

double SpcDistribution::quantile(double p) const {
    if (!(p >= 0.0 && p <= 1.0)) return kNaN;
    if (const auto lib = library_kind(kind)) return threshold + st::math::dist_quantile(*lib, p, params);
    switch (kind) {
        case SpcDist::SmallestExtremeValue: return threshold + params[0] + params[1] * std::log(-std::log1p(-p));
        case SpcDist::BirnbaumSaunders: {
            if (p == 0.0 || p == 1.0) return p == 0.0 ? threshold : kInf;
            const double h = 0.5 * params[0] * st::math::normal_quantile(p), r = h + std::sqrt(h * h + 1.0);
            return threshold + params[1] * r * r;
        }
        case SpcDist::ExponentialPower: {
            const double tail = std::min(p, 1.0 - p);
            const double z = std::pow(st::math::gamma_quantile(1.0 - 2.0 * tail, 1.0 / params[2], 1.0), 1.0 / params[2]);
            return threshold + params[0] + (p < 0.5 ? -z : z) * params[1];
        }
        case SpcDist::HalfNormal: return threshold - params[0] * st::math::normal_quantile(0.5 * (1.0 - p));
        case SpcDist::Maxwell: return threshold + params[0] * std::sqrt(2.0 * st::math::gamma_quantile(p, 1.5, 1.0));
        case SpcDist::Rayleigh: return threshold + params[0] * std::sqrt(-std::log1p(-p));
        case SpcDist::ParetoStandard: return threshold + std::exp(-std::log1p(-p) / params[0]);
        case SpcDist::GeneralizedGamma: {
            const double k = 1.0 / (params[2] * params[2]);
            return threshold + std::exp(params[0] + params[1] * std::log(st::math::gamma_quantile(p, k, 1.0) / k) / params[2]);
        }
        case SpcDist::GeneralizedLogistic: return threshold + params[0] - params[1] * std::log(std::expm1(-std::log(p) / params[2]));
        case SpcDist::Johnson: return threshold + johnson_x(st::math::normal_quantile(p), params);
        default: break;
    }
    // Inverse Gaussian and folded normal: bisection in ln(x).
    if (p == 0.0 || p == 1.0) return p == 0.0 ? threshold : kInf;
    double lo = std::log(kind == SpcDist::FoldedNormal ? params[0] + params[1] : params[0]) - 1.0, hi = lo + 2.0;
    const auto below = [&](double t) {
        const auto tail = own_tails(kind, std::exp(t), params);
        return p < 0.5 ? tail.below < p : tail.above > 1.0 - p;
    };
    while (!below(lo) && lo > -700.0) lo -= 1.0;
    while (below(hi) && hi < 700.0) hi += 1.0;
    for (int i = 0; i < 100 && hi - lo > 1e-15 * std::max(1.0, std::abs(hi)); ++i) {
        const double mid = 0.5 * (lo + hi);
        (below(mid) ? lo : hi) = mid;
    }
    return threshold + std::exp(0.5 * (lo + hi));
}

double SpcDistribution::z_score(double x) const {
    if (kind == SpcDist::Normal) return (x - threshold - params[0]) / params[1];
    if (kind == SpcDist::Johnson) return johnson_z(x - threshold, params);
    const double above = sf(x);
    return above < 0.5 ? score(above) : -score(cdf(x));
}

int SpcDistribution::estimated() const {
    const int count = static_cast<int>(params.size());
    if (kind != SpcDist::Johnson) return count;
    return count - (params[4] == kSL ? 2 : 1);  // the family is no parameter, and SL has a fixed scale
}

double SpcDistribution::from_z(double z) const {
    if (std::isnan(z)) return kNaN;
    if (kind == SpcDist::Normal) return threshold + params[0] + params[1] * z;
    if (kind == SpcDist::Lognormal) return threshold + std::exp(params[0] + params[1] * z);
    if (kind == SpcDist::Johnson) return threshold + johnson_x(z, params);
    // Symmetric, and its lower quantile would overflow far in the tail
    if (kind == SpcDist::ExponentialPower && z < 0.0) return 2.0 * (threshold + params[0]) - from_z(-z);
    if (z <= 0.0) return quantile(st::math::normal_cdf(z));
    // Above the median, p = 1 - tail loses the digits of the tail, so refine on the tail itself.
    const double tail = st::math::normal_sf(z);
    double lo = quantile(0.5), step = std::max(std::abs(quantile(0.9) - lo), 1e-300);
    double hi = lo + step;
    while (sf(hi) > tail && std::isfinite(hi)) hi += (step *= 2.0);
    if (!std::isfinite(hi)) return kInf;
    for (int i = 0; i < 200 && hi - lo > 1e-14 * std::max(std::abs(hi), std::abs(lo)); ++i) {
        const double mid = 0.5 * (lo + hi);
        (sf(mid) > tail ? lo : hi) = mid;
    }
    return 0.5 * (lo + hi);
}

std::string SpcDistribution::describe() const {
    const auto& names = spc_distribution_info(kind).params;
    std::string text;
    for (size_t i = 0; i < params.size(); ++i) {
        std::string value = fmt_num(params[i], 6);
        if (kind == SpcDist::Johnson && i == 4) value = params[4] == kSB ? "SB" : (params[4] == kSL ? "SL" : "SU");
        text += (i ? ", " : "") + names[i] + "=" + value;
    }
    return text;
}

Result<SpcDistribution> fit_spc_distribution(SpcDist kind, const std::vector<double>& data) {
    Result<SpcDistribution> out = SpcDistribution{};
    if (const auto lib = library_kind(kind)) {
        auto fit = st::math::fit_distribution(*lib, data);
        if (!fit) return fit.error();
        out->kind = kind;
        out->params = fit->params;
        out->log_likelihood = fit->log_likelihood;
    } else {
        out = fit_own(kind, data);
    }
    if (!out) return out;
    for (double v : out->params) {
        if (!std::isfinite(v)) {
            return st::core::make_error(ErrorCode::InvalidArgument, "The " + std::string(spc_distribution_info(kind).name) +
                                                                        " distribution cannot be fitted to these data.");
        }
    }
    return out;
}

namespace {

// Maximum of the log likelihood of positive data over the other parameters; -infinity when there is
// none. The search for a threshold evaluates it many times, so it avoids a general optimizer.
double profile_log_likelihood(SpcDist kind, const std::vector<double>& u) {
    const double n = static_cast<double>(u.size());
    double mean = 0.0, mean_log = 0.0, max_log = -kInf;
    std::vector<double> y;
    y.reserve(u.size());
    for (double v : u) {
        if (!(v > 0.0)) return -kInf;
        y.push_back(std::log(v));
        mean += v / n;
        mean_log += y.back() / n;
        max_log = std::max(max_log, y.back());
    }
    double var_log = 0.0;
    for (double v : y) var_log += (v - mean_log) * (v - mean_log) / n;
    const double sd = std::sqrt(var_log);
    if (!(sd > 0.0) || !std::isfinite(mean)) return -kInf;
    constexpr int kIterations = 100;

    if (kind == SpcDist::Maxwell || kind == SpcDist::Rayleigh) {
        double square = 0.0;
        for (double v : u) square += v * v / n;
        if (kind == SpcDist::Rayleigh) return n * (std::numbers::ln2 - std::log(square) + mean_log - 1.0);
        return n * (0.5 * std::log(2.0 / std::numbers::pi) - 1.5 * std::log(square / 3.0) + 2.0 * mean_log - 1.5);
    }
    if (kind == SpcDist::Lognormal) return -n * (mean_log + std::log(sd) + 0.5 * std::log(2.0 * std::numbers::pi) + 0.5);
    if (kind == SpcDist::Gamma) {
        const double s = std::log(mean) - mean_log;
        if (!(s > 0.0)) return -kInf;
        double k = (3.0 - s + std::sqrt((s - 3.0) * (s - 3.0) + 24.0 * s)) / (12.0 * s);
        for (int i = 0; i < kIterations; ++i) {
            const double step = (std::log(k) - boost::math::digamma(k) - s) / (1.0 / k - boost::math::trigamma(k));
            const double next = k - step > 0.0 ? k - step : 0.5 * k;
            const bool done = std::abs(next - k) <= 1e-13 * k;
            k = next;
            if (done) break;
        }
        return n * ((k - 1.0) * mean_log - k - k * std::log(mean / k) - std::lgamma(k));
    }
    if (kind == SpcDist::Weibull) {
        // The likelihood equation of the shape is increasing in it.
        double k = std::numbers::pi / std::sqrt(6.0) / sd, log_sum = 0.0;
        for (int i = 0; i < kIterations; ++i) {
            double s0 = 0.0, s1 = 0.0, s2 = 0.0;
            for (double v : y) {
                const double d = v - max_log, w = std::exp(k * d);
                s0 += w;
                s1 += w * d;
                s2 += w * d * d;
            }
            log_sum = std::log(s0 / n);
            const double f = s1 / s0 - 1.0 / k - (mean_log - max_log), slope = s2 / s0 - (s1 / s0) * (s1 / s0) + 1.0 / (k * k);
            const double next = k - f / slope > 0.0 ? k - f / slope : 0.5 * k;
            const bool done = std::abs(next - k) <= 1e-13 * k;
            k = next;
            if (done) break;
        }
        return n * (std::log(k) - k * max_log - log_sum + (k - 1.0) * mean_log - 1.0);
    }
    if (kind == SpcDist::Loglogistic) {
        // Logistic distribution of the logarithms
        std::vector<double> t;
        for (double v : y) t.push_back((v - mean_log) / sd);
        double a = std::numbers::pi / std::sqrt(3.0), b = 0.0;
        return fit_logistic(t, 1.0, a, b) - n * (std::log(sd) + mean_log);
    }
    return -kInf;
}

}  // namespace

Result<SpcDistribution> fit_with_threshold(SpcDist kind, const std::vector<double>& data) {
    const std::string name = spc_distribution_info(kind).name;
    if (!spc_distribution_info(kind).threshold) {
        return st::core::make_error(ErrorCode::InvalidArgument, "The threshold of the " + name + " distribution cannot be estimated.");
    }
    if (data.size() < 3 || st::math::effectively_constant(data)) {
        return st::core::make_error(ErrorCode::InvalidArgument, "Distribution fitting requires data that vary");
    }
    const auto [low, high] = std::minmax_element(data.begin(), data.end());
    const double smallest = *low, range = *high - *low;
    std::vector<double> u(data.size());
    const auto fit_at = [&](double threshold) {
        for (size_t i = 0; i < data.size(); ++i) u[i] = data[i] - threshold;
        auto fit = fit_spc_distribution(kind, u);
        if (fit) fit->threshold = threshold;
        return fit;
    };
    // The likelihood of these two increases up to the smallest value.
    if (kind == SpcDist::Exponential || kind == SpcDist::HalfNormal) return fit_at(smallest);

    // Profile likelihood over the distance d from the threshold to the smallest value. It can grow
    // without limit as d -> 0, so the estimate is the largest maximum inside the interval.
    const auto profile = [&](double log_d) {
        const double threshold = smallest - range * std::exp(log_d);
        for (size_t i = 0; i < data.size(); ++i) u[i] = data[i] - threshold;
        const double v = profile_log_likelihood(kind, u);
        return std::isfinite(v) ? v : -kInf;
    };
    const auto top = interior_maximum(profile, std::log(1e-6), std::log(1e3), 45, false);
    if (!top.inside) {
        return st::core::make_error(ErrorCode::InvalidArgument, "The likelihood of the " + name +
            " distribution has no maximum in the threshold for these data. Enter a known lower threshold instead of estimating it.");
    }
    return fit_at(smallest - range * std::exp(top.at));
}

std::vector<double> parse_distribution_params(const std::string& key, const std::string& text, SpcDist kind, OptionReader& opt) {
    std::vector<double> out;
    size_t pos = 0;
    while ((pos = text.find_first_not_of(" ,;\t", pos)) != std::string::npos) {
        const size_t end = std::min(text.find_first_of(" ,;\t", pos), text.size());
        const auto v = parse_finite_number(text.substr(pos, end - pos));
        if (!v) opt.fail("Option " + key + ": '" + text.substr(pos, end - pos) + "' is not a number.");
        out.push_back(v.value_or(1.0));
        pos = end;
    }
    const auto& info = spc_distribution_info(kind);
    std::string names;
    for (const auto& p : info.params) names += (names.empty() ? "" : ", ") + p;
    if (out.size() != info.params.size()) {
        opt.fail("Option " + key + " needs " + std::to_string(info.params.size()) + " values for the " + info.name +
                 " distribution: " + names + ".");
        out.assign(info.params.size(), 1.0);
    }
    for (size_t i = 0; i < out.size(); ++i) {
        const auto& p = info.params[i];
        if (kind == SpcDist::FoldedNormal && i == 0) {
            if (!(out[i] >= 0.0)) opt.fail("Option " + key + ": the parameter location must not be negative.");
            continue;
        }
        if (p == "family") {
            if (out[i] != -1.0 && out[i] != 0.0 && out[i] != 1.0) opt.fail("Option " + key + ": the Johnson family is -1 for SB, 0 for SL or 1 for SU.");
            continue;
        }
        const bool any_value = p == "location" || p == "gamma" || p == "location_log" || p == "mu_log" || (p == "mean" && kind == SpcDist::Normal);
        if (!any_value && !(out[i] > 0.0)) opt.fail("Option " + key + ": the parameter " + p + " must be greater than 0.");
    }
    return out;
}

int gof_classes(size_t n) { return std::max(2, static_cast<int>(std::ceil(2.0 * std::pow(static_cast<double>(n), 0.4)))); }

GoodnessOfFit goodness_of_fit(const SpcDistribution& dist, std::vector<double> data) {
    std::sort(data.begin(), data.end());
    const size_t n = data.size();
    const double dn = static_cast<double>(n);
    GoodnessOfFit g;
    const int classes = gof_classes(n);  // equiprobable
    std::vector<double> count(static_cast<size_t>(classes), 0.0);
    double plus = 0.0, minus = 0.0, mean = 0.0, a = 0.0;
    g.cramer = 1.0 / (12.0 * dn);
    for (size_t i = 0; i < n; ++i) {
        const double di = static_cast<double>(i);
        const double f = dist.cdf(data[i]);
        plus = std::max(plus, (di + 1.0) / dn - f);
        minus = std::max(minus, f - di / dn);
        mean += f / dn;
        g.cramer += std::pow(f - (di + 0.5) / dn, 2);
        a += (2.0 * di + 1.0) * (std::log(f) + std::log(dist.sf(data[n - 1 - i])));
        count[static_cast<size_t>(std::clamp(static_cast<int>(f * classes), 0, classes - 1))] += 1.0;
    }
    g.ks = std::max(plus, minus);
    g.kuiper = plus + minus;
    g.watson = g.cramer - dn * (mean - 0.5) * (mean - 0.5);
    g.anderson = -dn - a / dn;
    const double expected = dn / classes;
    for (double c : count) g.chi2 += (c - expected) * (c - expected) / expected;
    return g;
}

// Equations 18 to 20 of "Distribution Fitting (Uncensored Data)", as printed: the sign of the second term of
// equation 19 differs from the limiting distribution, so P is up to .018 too large just above .8.
double kolmogorov_p_value(double statistic, size_t n) {
    const double d = statistic * std::sqrt(static_cast<double>(n)), q = d * d;
    if (std::isnan(d)) return kNaN;
    if (d < 0.22) return 1.0;
    if (d <= 0.8) return 1.0 - std::sqrt(2.0 * std::numbers::pi) / d * std::exp(-std::numbers::pi * std::numbers::pi / (8.0 * q));
    return d > 3.15 ? 0.0 : 2.0 * std::exp(-2.0 * q) + std::exp(-8.0 * q) - std::exp(-18.0 * q);
}

// Kuiper (1960) with the finite-sample term of Stephens (1965), as in kuiper_false_positive_probability of
// astropy.stats (BSD licence).
double kuiper_p_value(double v, size_t n) {
    const double z = v * std::sqrt(static_cast<double>(n));
    if (!std::isfinite(z)) return kNaN;
    if (z < 0.3) return 1.0;  // the series converges too slowly; 1 - p is below 1e-15
    double main = 0.0, correction = 0.0;
    for (int m = 1; m * z < 19.0; ++m) {
        const double q = m * m * z * z, e = std::exp(-2.0 * q);
        main += 2.0 * (4.0 * q - 1.0) * e;
        correction += m * m * (4.0 * q - 3.0) * e;
    }
    return std::clamp(main - 8.0 * v / 3.0 * correction, 0.0, 1.0);
}

// Csorgo and Faraway (1996), equation 1.8: the limiting distribution (equation 1.2) and its term of order 1/n,
// written as in _cdf_cvm of scipy.stats (BSD licence).
double cramer_p_value(double w2, size_t n) {
    if (!std::isfinite(w2)) return std::isnan(w2) ? kNaN : 0.0;
    const double dn = static_cast<double>(n), x = w2, sx = 2.0 * std::sqrt(x);
    if (x <= std::max(0.012, 1.0 / (12.0 * dn))) return 1.0;
    if (x >= std::min(3.0, dn / 3.0)) return 0.0;  // below 1e-6, beyond the accuracy of the expansion
    const auto bessel = [](double order, double z) { return z > 350.0 ? 0.0 : std::exp(-z) * boost::math::cyl_bessel_k(order, z); };
    const double root_pi = std::sqrt(std::numbers::pi);
    const auto ed2 = [&](double y) {
        const double z = 0.25 * y * y;
        return std::pow(0.5 * y, 1.5) * (bessel(0.25, z) + bessel(0.75, z)) / root_pi;
    };
    const auto ed3 = [&](double y) {
        const double z = 0.25 * y * y;
        return std::pow(0.5 * y, 2.5) * (2.0 * bessel(0.25, z) + 3.0 * bessel(0.75, z) - bessel(1.25, z)) / root_pi;
    };
    const double y1 = std::pow(x, 0.75), y2 = std::pow(x, 1.25);
    double limit = 0.0, order_n = 0.0;
    for (int k = 0; k < 100; ++k) {
        const double q = 4.0 * k + 1.0, m = 2.0 * k + 1.0, ratio = std::exp(std::lgamma(k + 0.5) - std::lgamma(k + 1.0));
        const double term = ratio / (std::pow(std::numbers::pi, 1.5) * std::sqrt(x)) * std::sqrt(q) * bessel(0.25, q * q / (16.0 * x));
        const double a = m * ed2((q + 2.0) / sx) / (9.0 * y1) + ed3(q / sx) / (72.0 * y2) +
                         (m + 2.0) * (k + 0.5) * ed3((q + 4.0) / sx) / (6.0 * y2) + 7.0 * m * (ed2(q / sx) + ed2((q + 4.0) / sx)) / (144.0 * y1);
        limit += term;
        order_n -= ratio * a / std::numbers::pi;
        if (term < 1e-14 && ratio * a < 1e-14) break;
    }
    return std::clamp(1.0 - limit * (1.0 + 1.0 / (12.0 * dn)) - order_n / dn, 0.0, 1.0);
}

// Leading term of the limiting distribution with the modification of Stephens (1970), as in gof_new.py of statsmodels (BSD licence).
double watson_p_value(double u2, size_t n) {
    if (!std::isfinite(u2)) return std::isnan(u2) ? kNaN : 0.0;
    const double r = 1.0 / static_cast<double>(n), x = (u2 - 0.1 * r + 0.1 * r * r) * (1.0 + 0.8 * r);
    return std::min(1.0, 2.0 * std::exp(-2.0 * std::numbers::pi * std::numbers::pi * x));
}

// Marsaglia and Marsaglia (2004), "Evaluating the Anderson-Darling distribution", constants as in AnDarl.c of the
// CRAN package goftest 1.2-3 (GPL 2 or later).
double anderson_p_value(double a2, size_t n) {
    if (!std::isfinite(a2)) return std::isnan(a2) ? kNaN : 0.0;
    if (a2 <= 0.01) return 1.0;
    const auto poly = [](double z, std::initializer_list<double> c) {  // highest power first
        double sum = 0.0;
        for (double v : c) sum = sum * z + v;
        return sum;
    };
    const double x = a2 < 2.0
        ? std::exp(-1.2337141 / a2) / std::sqrt(a2) * poly(a2, {-0.00168691, 0.011672, -0.0347962, 0.0649821, -0.247105, -2.00012}) * -1.0
        : std::exp(-std::exp(poly(a2, {-0.0003146, 0.008056, -0.082433, 0.43424, -2.30695, 1.0776})));
    const double dn = static_cast<double>(n), c = 0.01265 + 0.1757 / dn;
    double fix = 0.0;
    if (x > 0.8) {
        fix = poly(x, {255.7844, -1116.360, 1950.646, -1705.091, 745.2337, -130.2137}) / dn;
    } else if (x < c) {
        const double t = x / c;
        fix = std::sqrt(t) * (1.0 - t) * (49.0 * t - 102.0) * (0.0037 / (dn * dn) + 0.00078 / dn + 0.00006) / dn;
    } else {
        const double t = (x - c) / (0.8 - c);
        fix = poly(t, {-1.91864, 8.259, -14.458, 14.6538, -6.54034, 0.00022633}) * -1.0 * (0.04213 + 0.01365 / dn) / dn;
    }
    return std::clamp(1.0 - x - fix, 0.0, 1.0);
}

// D'Agostino and Stephens (1986), table 4.9, as in cvm.test of the CRAN package nortest 1.0-4 (GPL 2 or later).
double cramer_normal_p_value(double w2, size_t n) {
    if (!std::isfinite(w2) || n < 8) return kNaN;
    const double w = w2 * (1.0 + 0.5 / static_cast<double>(n));
    if (w < 0.0275) return 1.0 - std::exp(-13.953 + 775.5 * w - 12542.61 * w * w);
    if (w < 0.051) return 1.0 - std::exp(-5.903 + 179.546 * w - 1515.29 * w * w);
    if (w < 0.092) return std::exp(0.886 - 31.62 * w + 10.897 * w * w);
    if (w < 1.1) return std::exp(1.111 - 34.242 * w + 12.832 * w * w);
    return 7.37e-10;  // smaller values cannot be computed
}

SampleMoments sample_moments(const std::vector<double>& x) {
    const auto s = st::math::compute_summary_stats(x);
    const double n = static_cast<double>(x.size());
    SampleMoments out{s.mean, s.stddev, kNaN, kNaN};
    if (x.size() < 4 || !(s.stddev > 0.0)) return out;
    double m2 = 0.0, m3 = 0.0, m4 = 0.0;
    for (double v : x) {
        const double d = (v - s.mean) / s.stddev;
        m2 += d * d / n;
        m3 += d * d * d / n;
        m4 += d * d * d * d / n;
    }
    out.skewness = m3 / std::pow(m2, 1.5) * std::sqrt(n * (n - 1.0)) / (n - 2.0);
    out.kurtosis = (n - 1.0) / ((n - 2.0) * (n - 3.0)) * ((n + 1.0) * (m4 / (m2 * m2) - 3.0) + 6.0);
    return out;
}

double score(double tail) {
    if (!(tail >= 0.0 && tail <= 1.0)) return kNaN;
    if (tail == 0.0) return kInf;
    return tail == 1.0 ? -kInf : -st::math::normal_quantile(tail);
}

// ---------------------------------------------------------------------------- transformations

const std::vector<std::string> kTransformations = {"None", "Logarithm", "Power", "BoxCox"};

double Transformation::apply(double x) const {
    const double u = x - threshold;
    if (!active) return u;
    return power == 0.0 ? std::log(u) : std::copysign(std::pow(u, power), power);
}
double Transformation::inverse(double y) const {
    if (!active) return y + threshold;
    if (power == 0.0) return threshold + std::exp(y);
    const double v = std::copysign(1.0, power) * y;
    return v > 0.0 ? threshold + std::pow(v, 1.0 / power) : kNaN;
}
double Transformation::slope(double x) const {
    if (!active) return 1.0;
    return power == 0.0 ? 1.0 / (x - threshold) : std::abs(power) * std::pow(x - threshold, power - 1.0);
}
std::string Transformation::describe() const {
    std::string text = power == 0.0 ? "natural logarithm" : "power " + fmt_num(power, 6);
    if (threshold != 0.0) text += " after subtracting " + fmt_num(threshold, 6);
    return text;
}

namespace {
// Power with the largest normal likelihood (Box and Cox).
double box_cox_power(const std::vector<double>& u) {
    std::vector<double> logs;
    double mean_log = 0.0;
    for (double v : u) {
        logs.push_back(std::log(v));
        mean_log += logs.back() / static_cast<double>(u.size());
    }
    const auto objective = [&](double lambda) {
        double mean = 0.0, ss = 0.0;
        std::vector<double> y;
        for (double lv : logs) {
            const double z = lv - mean_log;  // divided by the geometric mean, which removes the Jacobian
            y.push_back(std::abs(lambda) < 1e-12 ? z : std::expm1(lambda * z) / lambda);
            mean += y.back() / static_cast<double>(u.size());
        }
        for (double v : y) ss += (v - mean) * (v - mean);
        return std::log(ss);
    };
    return st::math::minimize_1d(objective, -5.0, 5.0).x[0];
}
}  // namespace

Result<Transformation> make_transformation(const std::vector<double>& x, const std::string& type, double power, double threshold,
                                           bool use_threshold, const std::vector<std::optional<double>>& limits) {
    Transformation t;
    t.active = type != "None";
    if (!t.active && !use_threshold) return t;
    t.threshold = threshold;
    if (!t.active) return t;
    std::vector<double> u;
    for (double v : x) {
        if (!(v > threshold)) {
            return st::core::make_error(ErrorCode::InvalidArgument, "The transformation needs data above the lower threshold (" +
                fmt_num(threshold, 6) + "), but the value " + fmt_num(v, 6) + " is not.");
        }
        u.push_back(v - threshold);
    }
    for (const auto& limit : limits) {
        if (limit && !(*limit > threshold)) {
            return st::core::make_error(ErrorCode::InvalidArgument, "The specification " + fmt_num(*limit, 6) +
                " is not above the lower threshold, so it has no transformed value. Leave a lower limit blank that cannot be violated.");
        }
    }
    if (type == "Logarithm") t.power = 0.0;
    if (type == "Power") t.power = power;
    if (type == "BoxCox") {
        if (st::math::effectively_constant(u)) {
            return st::core::make_error(ErrorCode::InsufficientData, "All values are equal, so no transformation can be estimated.");
        }
        t.power = box_cox_power(u);
    }
    if (std::abs(t.power) < 1e-6) t.power = 0.0;
    return t;
}

// ---------------------------------------------------------------------------- Pearson curves

namespace {

// Type IV: x = shift + a tan(t) with density proportional to cos(t)^r exp(-nu t).
std::vector<double> pearson_iv(double shift, double a, double r, double nu, const std::vector<double>& probabilities) {
    const double end = 0.5 * std::numbers::pi;
    const double mode = std::atan(-nu / r);
    const auto log_f = [&](double t) { return r * std::log(std::cos(t)) - nu * t; };
    const double top = log_f(mode);
    const auto edge = [&](double outer) {  // where the density has fallen by exp(-60)
        double in = mode, out = outer;
        for (int i = 0; i < 100; ++i) {
            const double mid = 0.5 * (in + out);
            (log_f(mid) - top > -60.0 ? in : out) = mid;
        }
        return in;
    };
    const double lo = edge(-end), hi = edge(end);
    constexpr int kCells = 4000;
    const double h = (hi - lo) / kCells;
    const auto cell = [&](double from, double width) {  // Gauss-Legendre with 3 points
        const double c = from + 0.5 * width, d = 0.5 * width * std::sqrt(0.6);
        return width / 18.0 * (5.0 * std::exp(log_f(c - d) - top) + 8.0 * std::exp(log_f(c) - top) + 5.0 * std::exp(log_f(c + d) - top));
    };
    std::vector<double> sum = {0.0};
    for (int i = 0; i < kCells; ++i) sum.push_back(sum.back() + cell(lo + i * h, h));
    std::vector<double> out;
    for (double p : probabilities) {
        const double want = p * sum.back();
        const auto at = std::min<size_t>(kCells - 1, static_cast<size_t>(std::max<std::ptrdiff_t>(
            0, std::upper_bound(sum.begin(), sum.end(), want) - sum.begin() - 1)));
        const double from = lo + static_cast<double>(at) * h;
        double in = 0.0, over = h;
        for (int i = 0; i < 60; ++i) {
            const double mid = 0.5 * (in + over);
            (sum[at] + cell(from, mid) < want ? in : over) = mid;
        }
        out.push_back(shift + a * std::tan(from + 0.5 * (in + over)));
    }
    return out;
}

}  // namespace

std::optional<std::vector<double>> pearson_quantiles(double skewness, double excess_kurtosis, const std::vector<double>& probabilities) {
    // f'/f = -(x + c1) / (c0 + c1 x + c2 x^2) for mean 0 and variance 1.
    const double b1 = skewness * skewness, b2 = excess_kurtosis + 3.0;
    if (!std::isfinite(b1) || !std::isfinite(b2) || !(b2 > b1 + 1.0 + 1e-9)) return std::nullopt;
    if (skewness < 0.0) {
        std::vector<double> mirrored;
        for (double p : probabilities) mirrored.push_back(1.0 - p);
        auto q = pearson_quantiles(-skewness, excess_kurtosis, mirrored);
        if (q) for (double& v : *q) v = -v;
        return q;
    }
    const double den = 10.0 * b2 - 12.0 * b1 - 18.0, num2 = 2.0 * b2 - 3.0 * b1 - 6.0;
    std::vector<double> out;
    if (std::abs(num2) < 1e-7) {  // type III, or normal
        for (double p : probabilities) {
            const double shape = 4.0 / b1;
            out.push_back(skewness < 1e-5 ? st::math::normal_quantile(p)
                                          : (st::math::gamma_quantile(p, shape, 1.0) - shape) / std::sqrt(shape));
        }
        return out;
    }
    if (num2 < 0.0) {  // type I and II: beta distribution between two ends
        const double r = 6.0 * (b2 - b1 - 1.0) / (6.0 + 3.0 * b1 - 2.0 * b2);  // sum of the two shapes
        const double spread = r * (r + 2.0) * std::sqrt(b1 / (b1 * (r + 2.0) * (r + 2.0) + 16.0 * (r + 1.0)));
        const double a = 0.5 * (r - spread), b = 0.5 * (r + spread);  // positive skewness: a < b
        const double mean = a / r, sd = std::sqrt(a * b / (r * r * (r + 1.0)));
        for (double p : probabilities) out.push_back((st::math::beta_quantile(p, a, b) - mean) / sd);
        return out;
    }
    const double c0 = (4.0 * b2 - 3.0 * b1) / den, c1 = skewness * (b2 + 3.0) / den, c2 = num2 / den;
    const double disc = c1 * c1 - 4.0 * c0 * c2;
    const double centre = -c1 / (2.0 * c2);
    const double m = 1.0 / (2.0 * c2);
    if (std::abs(disc) <= 1e-10 * c1 * c1) {  // type V: inverse gamma to the right of the double root
        const double shape = 2.0 * m - 1.0, scale = -(c1 + centre) / c2;
        for (double p : probabilities) out.push_back(centre + scale / st::math::gamma_quantile(1.0 - p, shape, 1.0));
        return out;
    }
    if (disc < 0.0) {  // type IV and VII
        const double a = std::sqrt(-disc) / (2.0 * c2);
        const double nu = (c1 + centre) / (c2 * a);
        return pearson_iv(centre, a, 2.0 * m - 2.0, nu, probabilities);
    }
    // Type VI: support above the larger root r2; f = (x - r1)^e1 (x - r2)^e2.
    const double r1 = centre - std::sqrt(disc) / (2.0 * c2), r2 = centre + std::sqrt(disc) / (2.0 * c2);
    const double e1 = (c1 + r1) / (c2 * (r2 - r1)), e2 = -(c1 + r2) / (c2 * (r2 - r1));
    // w = (r2 - r1) / (x - r1) has a beta distribution with these shapes.
    const double sa = -e1 - e2 - 1.0, sb = e2 + 1.0;
    for (double p : probabilities) out.push_back(r1 + (r2 - r1) / st::math::beta_quantile(1.0 - p, sa, sb));
    return out;
}

// ---------------------------------------------------------------------------- tolerance factors

double tolerance_factor_two_sided(double n, double population, double confidence) {
    const double z = st::math::normal_quantile(0.5 * (1.0 + population));
    const double chi = st::math::chi2_quantile(1.0 - confidence, n - 1.0);
    const double howe = z * std::sqrt((n - 1.0) * (1.0 + 1.0 / n) / chi);
    return howe * std::sqrt(std::max(1.0, 1.0 + (n - 3.0 - chi) / (2.0 * (n + 1.0) * (n + 1.0))));
}

double tolerance_factor_one_sided(double n, double population, double confidence) {
    const double root = std::sqrt(n), delta = st::math::normal_quantile(population) * root;
    double lo = 0.0, hi = std::max(1.0, 2.0 * delta);
    while (noncentral_t_cdf(hi, n - 1.0, delta) < confidence && hi < 1e9) hi *= 2.0;
    for (int i = 0; i < 100 && hi - lo > 1e-12 * hi; ++i) {
        const double mid = 0.5 * (lo + hi);
        (noncentral_t_cdf(mid, n - 1.0, delta) < confidence ? lo : hi) = mid;
    }
    return 0.5 * (lo + hi) / root;
}

}  // namespace st::proc::spc
