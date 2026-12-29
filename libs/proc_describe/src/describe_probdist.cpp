// =============================================================================
//  describe_probdist.cpp — distributions offered by PROBDIST and SAMPDIST
// =============================================================================

#include "describe_probdist.hpp"

#include "describe_helpers.hpp"

#include <boost/math/distributions/non_central_chi_squared.hpp>
#include <boost/math/distributions/non_central_f.hpp>
#include <boost/math/distributions/non_central_t.hpp>
#include <boost/math/distributions/triangular.hpp>
#include <boost/math/policies/policy.hpp>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <numbers>
#include <numeric>
#include <utility>

namespace st::proc::detail {

namespace {

namespace bm = boost::math;
namespace bp = boost::math::policies;
using st::math::DistKind;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

// Errors are reported through errno so that a series that fails to converge is not mistaken for a result.
using ErrnoPolicy = bp::policy<bp::domain_error<bp::errno_on_error>, bp::pole_error<bp::errno_on_error>,
                               bp::overflow_error<bp::ignore_error>, bp::evaluation_error<bp::errno_on_error>,
                               bp::rounding_error<bp::errno_on_error>>;

template <typename Fn>
double checked(const Fn& fn) {
    errno = 0;
    const double v = fn();
    const bool failed = errno == EDOM || errno == ERANGE;
    errno = 0;
    return failed ? kNaN : v;
}

double phi(double z) { return std::exp(-0.5 * z * z) / std::sqrt(2.0 * kPi); }
double Phi(double z) { return st::math::normal_cdf(z, 0.0, 1.0); }
double Phi_sf(double z) { return Phi(-z); }
double Phi_inv(double p) { return st::math::normal_quantile(p); }

// X = theta + scale * Y, where Y >= 0 is described by the given functions of y = (x - theta) / scale.
DistFunctions shifted(double theta, double scale, DistFunctions y) {
    return {
        [=, f = std::move(y.pdf)](double x) { return x < theta ? 0.0 : f((x - theta) / scale) / scale; },
        [=, f = std::move(y.cdf)](double x) { return x <= theta ? 0.0 : f((x - theta) / scale); },
        [=, f = std::move(y.sf)](double x) { return x <= theta ? 1.0 : f((x - theta) / scale); },
        [=, f = std::move(y.quantile)](double p) { return theta + scale * f(p); }};
}

DistFunctions from_st_math(DistKind kind, std::vector<double> p) {
    return {[=](double x) { return st::math::dist_pdf(kind, x, p); },
            [=](double x) { return st::math::dist_cdf(kind, x, p); },
            [=](double x) { return dist_sf(kind, x, p); },
            [=](double q) { return st::math::dist_quantile(kind, q, p); }};
}

// Distribution on the real line (or part of it) that becomes standard normal under z(x), dz = z'(x).
template <typename Z, typename DZ, typename Inv>
DistFunctions normal_transform(double lo, double hi, Z z, DZ dz, Inv inv) {
    return {
        [=](double x) {
            if (x <= lo || x >= hi) return 0.0;
            const double e = phi(z(x));
            return e > 0.0 ? e * dz(x) : 0.0;
        },
        [=](double x) { return x <= lo ? 0.0 : x >= hi ? 1.0 : Phi(z(x)); },
        [=](double x) { return x <= lo ? 1.0 : x >= hi ? 0.0 : Phi_sf(z(x)); },
        [=](double p) { return inv(Phi_inv(p)); }};
}

template <typename D>
DistFunctions from_boost(D d, double lo, double hi) {
    return {
        [=](double x) { return x < lo || x > hi ? 0.0 : checked([&] { return static_cast<double>(bm::pdf(d, x)); }); },
        [=](double x) { return x <= lo ? 0.0 : x >= hi ? 1.0 : checked([&] { return static_cast<double>(bm::cdf(d, x)); }); },
        [=](double x) { return x <= lo ? 1.0 : x >= hi ? 0.0 : checked([&] { return static_cast<double>(bm::cdf(bm::complement(d, x))); }); },
        [=](double p) { return checked([&] { return static_cast<double>(bm::quantile(d, p)); }); }};
}

// Density of the noncentral t distribution. The series in Boost returns 0 at the mode from a noncentrality of about 1000 on
// and takes seconds for one value there. This integrates
//   f(t) = C int_0^inf y^v exp(-(y - m)^2 / 2) dy,  m = delta t / sqrt(t^2 + v),
// over w = ln y with the trapezoidal rule, which converges geometrically for this integrand.
double noncentral_t_pdf(double t, double v, double delta) {
    if (v > 1e7) {  // t (1 - 1/(4v)) - delta is normal with variance 1 + t^2 / (2v)
        const double c = 1.0 - 0.25 / v, s2 = 1.0 + t * t / (2.0 * v), z = (t * c - delta) / std::sqrt(s2);
        return std::exp(-0.5 * z * z) / std::sqrt(2.0 * std::numbers::pi) * std::max(0.0, c + delta * t / (2.0 * v)) / (s2 * std::sqrt(s2));
    }
    const double q = t * t + v, m = delta * t / std::sqrt(q), root = std::sqrt(m * m + 4.0 * (v + 1.0));
    const double y0 = m >= 0.0 ? 0.5 * (m + root) : 2.0 * (v + 1.0) / (root - m);  // mode in w
    const double step = 0.2 / std::sqrt(y0 * y0 + v + 1.0);
    const auto term = [&](double w) {  // relative to the mode
        const double d = y0 * std::expm1(w);
        return std::exp((v + 1.0) * w - d * (y0 - m) - 0.5 * d * d);
    };
    double sum = 1.0;
    for (const double sign : {-1.0, 1.0}) {
        for (int k = 1; k < 10000; ++k) {
            const double a = term(sign * k * step);
            sum += a;
            if (!(a > 1e-18)) break;
        }
    }
    const double log_c = -0.5 * v * std::log1p(t * t / v) - 0.5 * std::log(q) - 0.5 * v * delta * delta / q - std::lgamma(0.5 * v) -
                         0.5 * (v - 1.0) * std::numbers::ln2 - 0.5 * std::log(std::numbers::pi) + (v + 1.0) * std::log(y0) - 0.5 * (y0 - m) * (y0 - m);
    return std::exp(log_c) * sum * step;
}

// P(T < t), or P(T > t) with `upper`, of the noncentral t distribution with delta > 100: the mean of P(chi^2_v > v (Z + delta)^2 / t^2)
// over the normal Z, by the trapezoidal rule.
double noncentral_t_tail(double t, double v, double delta, bool upper) {
    if (t <= 0.0) return upper ? 1.0 : 0.0;
    if (v > 1e7) {
        const double z = (t * (1.0 - 0.25 / v) - delta) / std::sqrt(1.0 + t * t / (2.0 * v));
        return upper ? Phi_sf(z) : Phi(z);
    }
    const double step = 0.2 * std::min(1.0, delta / std::sqrt(2.0 * v));
    double sum = 0.0;
    for (int k = static_cast<int>(-9.0 / step); k * step <= 9.0; ++k) {
        const double z = k * step, r = (z + delta) / t, x = 0.5 * v * r * r;
        sum += phi(z) * (upper ? bm::gamma_p(0.5 * v, x, ErrnoPolicy()) : bm::gamma_q(0.5 * v, x, ErrnoPolicy()));
    }
    return std::min(1.0, sum * step);
}

// Smallest integer k in [lo, hi] with cdf(k) >= p, starting from a guess that is off by at most a few units.
double settle_quantile(const std::function<double(double)>& cdf, double guess, double p, double lo, double hi) {
    if (std::isnan(guess)) return guess;
    double k = std::clamp(guess, lo, hi);
    for (int i = 0; i < 1000 && k > lo && cdf(k - 1.0) >= p; ++i) k -= 1.0;
    for (int i = 0; i < 1000 && k < hi && cdf(k) < p; ++i) k += 1.0;
    return k;
}

// Mixture of a point mass alpha at 0 with a count distribution.
DistFunctions zero_inflated(double alpha, DistKind kind, const std::vector<double>& p) {
    const DistFunctions base = from_st_math(kind, p);
    const auto cdf = [=](double x) { return x < 0.0 ? 0.0 : alpha + (1.0 - alpha) * base.cdf(x); };
    return {[=](double x) { return (x == 0.0 ? alpha : 0.0) + (1.0 - alpha) * base.pdf(x); }, cdf,
            [=](double x) { return x < 0.0 ? 1.0 : (1.0 - alpha) * base.sf(x); },
            [=](double q) {
                if (q <= cdf(0.0)) return 0.0;
                return settle_quantile(cdf, base.quantile((q - alpha) / (1.0 - alpha)), q, 0.0, kInf);
            }};
}

// Root of cdf(x) = p between lo and hi for a continuous distribution.
double bisect_quantile(const std::function<double(double)>& cdf, const std::function<double(double)>& sf, double p, double lo,
                       double hi) {
    for (int i = 0; i < 200; ++i) {
        const double mid = 0.5 * (lo + hi);
        if (mid <= lo || mid >= hi) break;
        const bool below = p < 0.5 ? cdf(mid) < p : sf(mid) > 1.0 - p;
        (below ? lo : hi) = mid;
    }
    return hi;
}

// Upper normal tail over density at b > 0.
double mills_ratio(double b) {
    if (b < 20.0) return Phi_sf(b) / phi(b);
    double f = b;
    for (int k = 30; k >= 1; --k) f = b + k / f;
    return 1.0 / f;
}

DistFunctions inverse_gaussian(double mean, double scale) {
    // The textbook term exp(2 scale / mean) Phi(-b) equals phi(a) * mills_ratio(b), which cannot overflow.
    const auto a = [=](double x) { return std::sqrt(scale / x) * (x / mean - 1.0); };
    const auto second = [=](double x) { return phi(a(x)) * mills_ratio(std::sqrt(scale / x) * (x / mean + 1.0)); };
    const std::function<double(double)> cdf = [=](double x) { return x <= 0.0 ? 0.0 : Phi(a(x)) + second(x); };
    const std::function<double(double)> sf = [=](double x) {
        return x <= 0.0 ? 1.0 : a(x) < 0.0 ? 1.0 - Phi(a(x)) - second(x) : std::max(0.0, Phi_sf(a(x)) - second(x));
    };
    return {[=](double x) { return x <= 0.0 ? 0.0 : std::sqrt(scale / x) / x * phi(a(x)); }, cdf, sf,
            [=](double p) {
                double lo = mean, hi = mean;
                while (cdf(lo) > p && lo > 0.0) lo *= 0.5;
                while (sf(hi) > 1.0 - p && std::isfinite(hi)) hi *= 2.0;
                return bisect_quantile(cdf, sf, p, lo, hi);
            }};
}

// The probabilities are built by recurrence from the mode and normalised by their sum. That stays exact for
// populations of up to 1e9, where log-gamma formulas lose digits, and both tails are summed from their far end.
DistFunctions hypergeometric(double population, double items, double sample) {
    struct Table {
        double first{0.0};  // value of the first entry; everything outside has probability 0 in a double
        std::vector<double> pmf, below, above;  // P(X = k), P(X <= k), P(X > k)
    };
    const double lo = std::max(0.0, items + sample - population);
    const double hi = std::min(items, sample);
    const double rest = population - items - sample;  // non-items left out of the sample, at x = 0
    const double mode = std::clamp(std::floor((items + 1.0) * (sample + 1.0) / (population + 2.0)), lo, hi);
    const auto up = [=](double x) { return (items - x) / (x + 1.0) * ((sample - x) / (rest + x + 1.0)); };  // p(x + 1) / p(x)

    std::vector<double> left, right{1.0};
    double term = 1.0;
    for (double x = mode; x < hi && (term *= up(x)) > 1e-300; x += 1.0) right.push_back(term);
    term = 1.0;
    for (double x = mode; x > lo && (term /= up(x - 1.0)) > 1e-300; x -= 1.0) left.push_back(term);

    auto t = std::make_shared<Table>();
    t->first = mode - static_cast<double>(left.size());
    t->pmf.assign(left.rbegin(), left.rend());
    t->pmf.insert(t->pmf.end(), right.begin(), right.end());
    const std::size_t n = t->pmf.size();
    std::sort(left.begin(), left.end());
    std::sort(right.begin(), right.end());
    const double total = std::accumulate(left.begin(), left.end(), 0.0) + std::accumulate(right.begin(), right.end(), 0.0);
    for (double& v : t->pmf) v /= total;
    t->below.resize(n);
    t->above.resize(n);
    std::partial_sum(t->pmf.begin(), t->pmf.end(), t->below.begin());
    for (std::size_t i = n - 1; i-- > 0;) t->above[i] = t->above[i + 1] + t->pmf[i + 1];
    for (double& v : t->below) v = std::min(v, 1.0);
    t->below.back() = 1.0;

    const std::shared_ptr<const Table> table = std::move(t);
    // Index of floor(x), -1 before the first entry; the last entry stands for everything beyond it.
    const auto at = [table](double x) {
        const double i = std::floor(x) - table->first;
        return i < 0.0 ? std::ptrdiff_t{-1}
                       : static_cast<std::ptrdiff_t>(std::min(i, static_cast<double>(table->pmf.size() - 1)));
    };
    return {[=](double x) {
                const double i = x - table->first;
                if (x != std::floor(x) || i < 0.0 || i >= static_cast<double>(table->pmf.size())) return 0.0;
                return table->pmf[static_cast<std::size_t>(i)];
            },
            [=](double x) { return at(x) < 0 ? 0.0 : table->below[static_cast<std::size_t>(at(x))]; },
            [=](double x) { return at(x) < 0 ? 1.0 : table->above[static_cast<std::size_t>(at(x))]; },
            [=](double p) {
                const auto it = std::lower_bound(table->below.begin(), table->below.end(), p);
                return table->first + static_cast<double>(it - table->below.begin());
            }};
}

struct LocalDist {
    DistInfo info;
    DistFunctions (*make)(const std::vector<double>&);
};

// Distributions of the specification that st_math does not provide. Parameter names, order and densities
// follow "Probability Distributions.md".
const std::vector<LocalDist>& local_dists() {
    using enum ParamRule;
    using V = std::vector<double>;
    static const std::vector<LocalDist> table = {
        {{"Bernoulli", "Bernoulli", true, {{{"event probability", 0.5, Probability}}}},
         [](const V& v) -> DistFunctions {
             const double p = v[0];
             return {[=](double x) { return x == 0.0 ? 1.0 - p : x == 1.0 ? p : 0.0; },
                     [=](double x) { return x < 0.0 ? 0.0 : x < 1.0 ? 1.0 - p : 1.0; },
                     [=](double x) { return x < 0.0 ? 1.0 : x < 1.0 ? p : 0.0; },
                     [=](double q) { return q <= 1.0 - p ? 0.0 : 1.0; }};
         }},
        {{"DiscreteUniform", "Discrete Uniform", true, {{{"lower limit", 0.0, Integer}, {"upper limit", 10.0, Integer}}}},
         [](const V& v) -> DistFunctions {
             const double a = v[0], b = v[1], n = b - a + 1.0;
             const std::function<double(double)> cdf = [=](double x) {
                 return x < a ? 0.0 : x >= b ? 1.0 : (std::floor(x) - a + 1.0) / n;
             };
             return {[=](double x) { return x >= a && x <= b && x == std::floor(x) ? 1.0 / n : 0.0; }, cdf,
                     [=](double x) { return x < a ? 1.0 : x >= b ? 0.0 : (b - std::floor(x)) / n; },
                     [=](double p) { return settle_quantile(cdf, a + std::ceil(p * n) - 1.0, p, a, b); }};
         }},
        {{"Hypergeometric", "Hypergeometric", true,
          {{{"population size", 100.0, PositiveInteger}, {"items of interest", 10.0, CountInteger}, {"sample size", 10.0, CountInteger}}}},
         [](const V& v) { return hypergeometric(v[0], v[1], v[2]); }},
        {{"ZeroInflatedNegativeBinomial", "Zero-Inflated Negative Binomial", true,
          {{{"successes", 1.0, Positive}, {"event probability", 0.5, Probability}, {"probability of an extra zero", 0.1, ZeroInflation}}}},
         [](const V& v) { return zero_inflated(v[2], DistKind::NegativeBinomial, {v[0], v[1]}); }},
        {{"ZeroInflatedPoisson", "Zero-Inflated Poisson", true,
          {{{"conditional mean", 1.0, Positive}, {"probability of an extra zero", 0.1, ZeroInflation}}}},
         [](const V& v) { return zero_inflated(v[1], DistKind::Poisson, {v[0]}); }},
        {{"Beta4", "Beta (4-parameter)", false,
          {{{"shape 1", 1.0, Positive}, {"shape 2", 1.0, Positive}, {"lower limit", 0.0, Any}, {"upper limit", 1.0, Any}}}},
         [](const V& v) { return shifted(v[2], v[3] - v[2], from_st_math(DistKind::Beta, {v[0], v[1]})); }},
        {{"BirnbaumSaunders", "Birnbaum-Saunders", false, {{{"shape", 1.0, Positive}, {"scale", 1.0, Positive}}}},
         [](const V& v) {
             const double shape = v[0], scale = v[1];
             return normal_transform(
                 0.0, kInf, [=](double x) { return (std::sqrt(x / scale) - std::sqrt(scale / x)) / shape; },
                 [=](double x) { return (std::sqrt(x / scale) + std::sqrt(scale / x)) / (2.0 * shape * x); },
                 [=](double z) { return scale * std::exp(2.0 * std::asinh(0.5 * shape * z)); });
         }},
        {{"Erlang", "Erlang", false, {{{"integer shape", 1.0, PositiveInteger}, {"rate", 1.0, Positive}}}},
         [](const V& v) { return from_st_math(DistKind::Gamma, {v[0], 1.0 / v[1]}); }},
        {{"Exponential2", "Exponential (2-parameter)", false, {{{"threshold", 0.0, Any}, {"rate", 1.0, Positive}}}},
         [](const V& v) { return shifted(v[0], 1.0 / v[1], from_st_math(DistKind::Exponential, {1.0})); }},
        {{"ExponentialPower", "Exponential Power", false,
          {{{"mean", 0.0, Any}, {"shape", 0.0, AboveMinusOne}, {"scale", 1.0, Positive}}}},
         [](const V& v) -> DistFunctions {
             // 0.5 |(x - mean) / scale|^(2 / (1 + shape)) has a gamma distribution with shape a.
             const double mean = v[0], a = 0.5 * (1.0 + v[1]), scale = v[2];
             const auto w = [=](double x) { return 0.5 * std::pow(std::abs(x - mean) / scale, 1.0 / a); };
             const double log_c = std::lgamma(1.0 + a) + (1.0 + a) * std::numbers::ln2 + std::log(scale);
             const auto tail = [=](double x) { return 0.5 * st::math::gamma_sf(w(x), a, 1.0); };
             return {[=](double x) { return std::exp(-w(x) - log_c); },
                     [=](double x) { return x < mean ? tail(x) : 1.0 - tail(x); },
                     [=](double x) { return x > mean ? tail(x) : 1.0 - tail(x); },
                     [=](double p) {
                         if (p == 0.5) return mean;
                         const double g = st::math::gamma_quantile(std::abs(2.0 * p - 1.0), a, 1.0);
                         return mean + std::copysign(scale * std::pow(2.0 * g, a), p - 0.5);
                     }};
         }},
        {{"FoldedNormal", "Folded Normal", false, {{{"location", 1.0, NonNegative}, {"scale", 1.0, Positive}}}},
         [](const V& v) -> DistFunctions {
             const double m = v[0] / v[1];
             DistFunctions y;
             y.pdf = [=](double x) { return phi(x - m) + phi(x + m); };
             y.cdf = [=](double x) { return x < m ? Phi(x - m) - Phi(-x - m) : 1.0 - Phi_sf(x - m) - Phi_sf(x + m); };
             y.sf = [=](double x) { return Phi_sf(x - m) + Phi_sf(x + m); };
             y.quantile = [=, sf = y.sf, cdf = y.cdf](double p) {
                 return bisect_quantile(cdf, sf, p, 0.0, m + Phi_inv(0.5 + 0.5 * p) + 1e-300);
             };
             return shifted(0.0, v[1], std::move(y));
         }},
        {{"Gamma3", "Gamma (3-parameter)", false, {{{"shape", 1.0, Positive}, {"rate", 1.0, Positive}, {"threshold", 0.0, Any}}}},
         [](const V& v) { return shifted(v[2], 1.0 / v[1], from_st_math(DistKind::Gamma, {v[0], 1.0})); }},
        {{"GeneralizedGamma", "Generalized Gamma", false, {{{"location", 0.0, Any}, {"scale", 1.0, Positive}, {"shape", 1.0, Positive}}}},
         [](const V& v) -> DistFunctions {
             // a exp(shape w) with w = (ln x - location) / scale has a gamma distribution with shape a = shape^-2.
             const double mu = v[0], sigma = v[1], lambda = v[2], a = 1.0 / (lambda * lambda);
             const auto g = [=](double x) { return a * std::exp(lambda * (std::log(x) - mu) / sigma); };
             return {[=](double x) {
                         if (x <= 0.0) return 0.0;
                         const double y = g(x);
                         const double d = st::math::dist_pdf(DistKind::Gamma, y, {a, 1.0});
                         return d > 0.0 ? d * y * lambda / (sigma * x) : 0.0;
                     },
                     [=](double x) { return x <= 0.0 ? 0.0 : st::math::gamma_cdf(g(x), a, 1.0); },
                     [=](double x) { return x <= 0.0 ? 1.0 : st::math::gamma_sf(g(x), a, 1.0); },
                     [=](double p) { return std::exp(mu + sigma / lambda * std::log(st::math::gamma_quantile(p, a, 1.0) / a)); }};
         }},
        {{"GeneralizedLogistic", "Generalized Logistic", false,
          {{{"location", 0.0, Any}, {"scale", 1.0, Positive}, {"shape", 1.0, Positive}}}},
         [](const V& v) -> DistFunctions {
             const double mu = v[0], scale = v[1], shape = v[2];
             const auto log_f = [=](double x) {  // ln F(x) = -shape ln(1 + e^-z)
                 const double z = (x - mu) / scale;
                 return -shape * (z > 0.0 ? std::log1p(std::exp(-z)) : std::log1p(std::exp(z)) - z);
             };
             return {[=](double x) {
                         const double z = (x - mu) / scale;
                         return shape / scale * std::exp(log_f(x)) / (1.0 + std::exp(z));
                     },
                     [=](double x) { return std::exp(log_f(x)); }, [=](double x) { return -std::expm1(log_f(x)); },
                     [=](double p) { return mu - scale * std::log(std::expm1(-std::log(p) / shape)); }};
         }},
        {{"HalfNormal", "Half Normal", false, {{{"scale", 1.0, Positive}, {"threshold", 0.0, Any}}}},
         [](const V& v) {
             return shifted(v[1], v[0], {[](double y) { return 2.0 * phi(y); },
                                         [](double y) { return std::erf(y / std::numbers::sqrt2); },
                                         [](double y) { return std::erfc(y / std::numbers::sqrt2); },
                                         [](double p) { return Phi_inv(0.5 + 0.5 * p); }});
         }},
        {{"InverseGaussian", "Inverse Gaussian", false, {{{"mean", 1.0, Positive}, {"scale", 1.0, Positive}}}},
         [](const V& v) { return inverse_gaussian(v[0], v[1]); }},
        {{"JohnsonSB", "Johnson SB", false,
          {{{"location", 0.0, Any}, {"scale", 1.0, Positive}, {"shape gamma", 0.0, Any}, {"shape delta", 1.0, Positive}}}},
         [](const V& v) {
             const double th = v[0], s = v[1], g = v[2], d = v[3];
             return normal_transform(
                 th, th + s, [=](double x) { return g + d * std::log((x - th) / (th + s - x)); },
                 [=](double x) { return d * s / ((x - th) * (th + s - x)); },
                 [=](double z) { return th + s / (1.0 + std::exp(-(z - g) / d)); });
         }},
        {{"JohnsonSL", "Johnson SL", false,
          {{{"location", 0.0, Any}, {"shape gamma", 0.0, Any}, {"shape delta", 1.0, Positive}}}},
         [](const V& v) {
             const double th = v[0], g = v[1], d = v[2];
             return normal_transform(
                 th, kInf, [=](double x) { return g + d * std::log(x - th); }, [=](double x) { return d / (x - th); },
                 [=](double z) { return th + std::exp((z - g) / d); });
         }},
        {{"JohnsonSU", "Johnson SU", false,
          {{{"location", 0.0, Any}, {"scale", 1.0, Positive}, {"shape gamma", 0.0, Any}, {"shape delta", 1.0, Positive}}}},
         [](const V& v) {
             const double th = v[0], s = v[1], g = v[2], d = v[3];
             return normal_transform(
                 -kInf, kInf, [=](double x) { return g + d * std::asinh((x - th) / s); },
                 [=](double x) { return d / std::hypot(s, x - th); },
                 [=](double z) { return th + s * std::sinh((z - g) / d); });
         }},
        {{"Loglogistic3", "Loglogistic (3-parameter)", false,
          {{{"location of logs", 0.0, Any}, {"scale of logs", 1.0, Positive}, {"threshold", 0.0, Any}}}},
         [](const V& v) { return shifted(v[2], 1.0, from_st_math(DistKind::Loglogistic, {v[0], v[1]})); }},
        {{"Lognormal3", "Lognormal (3-parameter)", false,
          {{{"mean of logs", 0.0, Any}, {"std. dev. of logs", 1.0, Positive}, {"threshold", 0.0, Any}}}},
         [](const V& v) { return shifted(v[2], 1.0, from_st_math(DistKind::Lognormal, {v[0], v[1]})); }},
        {{"Maxwell", "Maxwell", false, {{{"scale", 1.0, Positive}, {"threshold", 0.0, Any}}}},
         [](const V& v) {
             return shifted(v[1], v[0], {[](double y) { return 2.0 * y * y * phi(y); },
                                         [](double y) { return st::math::chi2_cdf(y * y, 3.0); },
                                         [](double y) { return st::math::chi2_sf(y * y, 3.0); },
                                         [](double p) { return std::sqrt(st::math::chi2_quantile(p, 3.0)); }});
         }},
        {{"NoncentralChiSquared", "Noncentral Chi-Squared", false, {{{"d.f.", 5.0, Positive}, {"noncentrality", 1.0, Noncentrality}}}},
         [](const V& v) {
             return from_boost(bm::non_central_chi_squared_distribution<double, ErrnoPolicy>(v[0], v[1]), 0.0, kInf);
         }},
        {{"NoncentralF", "Noncentral F", false,
          {{{"numerator d.f.", 1.0, Positive}, {"denominator d.f.", 10.0, Positive}, {"noncentrality", 1.0, Noncentrality}}}},
         [](const V& v) {
             return from_boost(bm::non_central_f_distribution<double, ErrnoPolicy>(v[0], v[1], v[2]), 0.0, kInf);
         }},
        {{"NoncentralT", "Noncentral t", false, {{{"d.f.", 5.0, Positive}, {"noncentrality", 1.0, Noncentrality}}}},
         [](const V& v) {
             auto f = from_boost(bm::non_central_t_distribution<double, ErrnoPolicy>(v[0], v[1]), -kInf, kInf);
             if (v[1] <= 100.0) return f;
             f.pdf = [df = v[0], delta = v[1]](double x) { return noncentral_t_pdf(x, df, delta); };
             f.cdf = [df = v[0], delta = v[1]](double x) { return noncentral_t_tail(x, df, delta, false); };
             f.sf = [df = v[0], delta = v[1]](double x) { return noncentral_t_tail(x, df, delta, true); };
             f.quantile = [cdf = f.cdf, sf = f.sf, delta = v[1]](double p) {
                 double lo = 0.0, hi = 2.0 * delta;
                 while (p < 0.5 ? cdf(hi) < p : sf(hi) > 1.0 - p) {
                     lo = hi;
                     hi *= 2.0;
                     if (!std::isfinite(hi)) return hi;
                 }
                 for (int i = 0; i < 60 && hi - lo > 1e-14 * hi; ++i) {
                     const double mid = 0.5 * (lo + hi);
                     ((p < 0.5 ? cdf(mid) < p : sf(mid) > 1.0 - p) ? lo : hi) = mid;
                 }
                 return hi;
             };
             return f;
         }},
        {{"Rayleigh", "Rayleigh", false, {{{"scale", 1.0, Positive}, {"threshold", 0.0, Any}}}},
         [](const V& v) {
             return shifted(v[1], v[0], {[](double y) { return 2.0 * y * std::exp(-y * y); },
                                         [](double y) { return -std::expm1(-y * y); },
                                         [](double y) { return std::exp(-y * y); },
                                         [](double p) { return std::sqrt(-std::log1p(-p)); }});
         }},
        {{"SmallestExtremeValue", "Smallest Extreme Value", false, {{{"mode", 0.0, Any}, {"scale", 1.0, Positive}}}},
         [](const V& v) -> DistFunctions {
             const double mode = v[0], scale = v[1];
             const auto e = [=](double x) { return std::exp((x - mode) / scale); };
             return {[=](double x) {
                         const double y = e(x);
                         return std::isfinite(y) ? y * std::exp(-y) / scale : 0.0;
                     },
                     [=](double x) { return -std::expm1(-e(x)); }, [=](double x) { return std::exp(-e(x)); },
                     [=](double p) { return mode + scale * std::log(-std::log1p(-p)); }};
         }},
        {{"Triangular", "Triangular", false, {{{"lower limit", 0.0, Any}, {"mode", 0.5, Any}, {"upper limit", 1.0, Any}}}},
         [](const V& v) {
             return from_boost(bm::triangular_distribution<double, ErrnoPolicy>(v[0], v[1], v[2]), v[0], v[2]);
         }},
        {{"U", "U", false, {{{"scale", 1.0, Positive}, {"mean", 0.0, Any}}}},
         [](const V& v) -> DistFunctions {
             const double a = v[0], b = v[1];
             return {[=](double x) {
                         const double y = (x - b) / a;
                         return std::abs(y) > 1.0 ? 0.0 : 1.0 / (kPi * a * std::sqrt((1.0 - y) * (1.0 + y)));
                     },
                     [=](double x) { return std::acos(std::clamp((b - x) / a, -1.0, 1.0)) / kPi; },
                     [=](double x) { return std::acos(std::clamp((x - b) / a, -1.0, 1.0)) / kPi; },
                     [=](double p) { return b - a * std::cos(kPi * p); }};
         }},
        {{"Weibull3", "Weibull (3-parameter)", false, {{{"shape", 1.0, Positive}, {"scale", 1.0, Positive}, {"threshold", 0.0, Any}}}},
         [](const V& v) { return shifted(v[2], 1.0, from_st_math(DistKind::Weibull, {v[0], v[1]})); }},
    };
    return table;
}

std::string param_error(const DistInfo& info, std::size_t i, const std::string& need) {
    return std::string(info.label) + ": param" + std::to_string(i + 1) + " (" + info.params[i].name + ") must be " + need;
}

// Conditions that involve more than one parameter. Empty when satisfied.
std::string relation_error(const DistInfo& info, const std::vector<double>& p) {
    const std::string key = info.key;
    // Integer searches stop making progress once counts exceed the resolution of a double.
    if (key == "Geometric" && !(p[0] >= 1e-9)) return param_error(info, 0, "at least 1e-9");
    if ((key == "NegativeBinomial" || key == "ZeroInflatedNegativeBinomial") && !(p[0] <= 1e12 * p[1])) {
        return param_error(info, 1, "large enough for a mean count of at most 1e12");
    }
    if (key == "Uniform" && !(p[0] < p[1])) return param_error(info, 1, "greater than param1");
    if (key == "DiscreteUniform" && !(p[0] <= p[1])) return param_error(info, 1, "at least as large as param1");
    if (key == "Beta4" && !(p[2] < p[3])) return param_error(info, 3, "greater than param3");
    if (key == "Hypergeometric") {
        if (!(p[1] <= p[0])) return param_error(info, 1, "at most the population size");
        if (!(p[2] <= p[0])) return param_error(info, 2, "at most the population size");
    }
    if (key == "Triangular") {
        if (!(p[0] < p[2])) return param_error(info, 2, "greater than param1");
        if (!(p[0] <= p[1] && p[1] <= p[2])) return param_error(info, 1, "between the lower and upper limits");
    }
    return {};
}

}  // namespace

const std::vector<DistInfo>& all_dist_info() {
    using enum DistKind;
    using enum ParamRule;
    static const std::vector<DistInfo> table = [] {
        std::vector<DistInfo> t = {
            {"Normal", "Normal", false, {{{"mean", 0.0, Any}, {"std. dev.", 1.0, Positive}}}, Normal},
            {"StudentT", "Student's t", false, {{{"d.f.", 5.0, Positive}}}, StudentT},
            {"ChiSquared", "Chi-Squared", false, {{{"d.f.", 5.0, Positive}}}, ChiSquared},
            {"FisherF", "Fisher's F", false, {{{"numerator d.f.", 1.0, Positive}, {"denominator d.f.", 10.0, Positive}}}, FisherF},
            {"Weibull", "Weibull", false, {{{"shape", 1.0, Positive}, {"scale", 1.0, Positive}}}, Weibull},
            {"Gamma", "Gamma", false, {{{"shape", 1.0, Positive}, {"scale", 1.0, Positive}}}, Gamma},
            {"Beta", "Beta", false, {{{"shape 1", 1.0, Positive}, {"shape 2", 1.0, Positive}}}, Beta},
            {"Poisson", "Poisson", true, {{{"mean", 1.0, Positive}}}, Poisson},
            {"Binomial", "Binomial", true, {{{"trials", 10.0, PositiveInteger}, {"event probability", 0.5, Probability}}}, Binomial},
            {"Exponential", "Exponential", false, {{{"rate", 1.0, Positive}}}, Exponential},
            {"Logistic", "Logistic", false, {{{"location", 0.0, Any}, {"scale", 1.0, Positive}}}, Logistic},
            {"Uniform", "Uniform", false, {{{"minimum", 0.0, Any}, {"maximum", 1.0, Any}}}, Uniform},
            {"Laplace", "Laplace", false, {{{"location", 0.0, Any}, {"scale", 1.0, Positive}}}, Laplace},
            {"Cauchy", "Cauchy", false, {{{"mode", 0.0, Any}, {"scale", 1.0, Positive}}}, Cauchy},
            {"Pareto", "Pareto", false, {{{"shape", 1.0, Positive}, {"minimum", 1.0, Positive}}}, Pareto},
            {"Lognormal", "Lognormal", false, {{{"mean of logs", 0.0, Any}, {"std. dev. of logs", 1.0, Positive}}}, Lognormal},
            {"Loglogistic", "Loglogistic", false, {{{"location of logs", 0.0, Any}, {"scale of logs", 1.0, Positive}}}, Loglogistic},
            {"ExtremeValue", "Extreme Value", false, {{{"mode", 0.0, Any}, {"scale", 1.0, Positive}}}, ExtremeValue},
            {"Geometric", "Geometric", true, {{{"event probability", 0.5, Probability}}}, Geometric},
            {"NegativeBinomial", "Negative Binomial", true, {{{"successes", 1.0, Positive}, {"event probability", 0.5, Probability}}}, NegativeBinomial},
        };
        for (const auto& d : local_dists()) t.push_back(d.info);
        return t;
    }();
    return table;
}

const DistInfo& dist_info(DistKind kind) {
    const auto& all = all_dist_info();
    return *std::find_if(all.begin(), all.end(), [&](const DistInfo& d) { return d.kind == kind; });
}

const DistInfo* find_dist_info(const std::string& name) {
    const std::string s = to_lower_ascii(name);
    for (const auto& d : all_dist_info()) {
        if (s == to_lower_ascii(d.key) || s == to_lower_ascii(d.label)) return &d;
    }
    const auto kind = parse_dist_kind(name);
    return kind ? &dist_info(*kind) : nullptr;
}

st::core::Result<std::vector<double>> resolve_params(const DistInfo& info,
                                                     const std::array<std::optional<double>, kMaxDistParams>& given) {
    std::vector<double> params;
    for (std::size_t i = 0; i < kMaxDistParams; ++i) {
        const DistParam& d = info.params[i];
        if (d.rule == ParamRule::None) continue;
        const double v = given[i].value_or(d.default_value);
        const bool whole = v == std::floor(v);
        const char* need = nullptr;
        // The extreme limits only keep the special functions away from overflow.
        if (!(std::abs(v) <= 1e100)) need = "a finite number (at most 1e100 in size)";
        else if (d.rule == ParamRule::Positive && !(v >= 1e-100)) need = "greater than 0";
        else if (info.discrete && (d.rule == ParamRule::Positive || d.rule == ParamRule::PositiveInteger) && !(v <= 1e9)) need = "at most 1e9";
        else if (d.rule == ParamRule::NonNegative && !(v >= 0.0)) need = "0 or greater";
        else if (d.rule == ParamRule::AboveMinusOne && !(v > -1.0)) need = "greater than -1";
        else if (d.rule == ParamRule::Probability && !(v > 0.0 && v < 1.0)) need = "between 0 and 1";
        else if (d.rule == ParamRule::ZeroInflation && !(v >= 0.0 && v < 1.0)) need = "at least 0 and less than 1";
        else if (d.rule == ParamRule::PositiveInteger && !(v >= 1.0 && whole)) need = "a positive whole number";
        else if (d.rule == ParamRule::CountInteger && !(v >= 0.0 && v <= 1e9 && whole)) need = "a whole number from 0 to 1e9";
        else if (d.rule == ParamRule::Integer && !(std::abs(v) <= 1e9 && whole)) need = "a whole number (at most 1e9 in size)";
        else if (d.rule == ParamRule::Noncentrality && !(v >= 0.0 && v <= 1e5)) need = "between 0 and 100000";
        if (need) return st::core::make_error(st::core::ErrorCode::InvalidArgument, param_error(info, i, need));
        params.push_back(v);
    }
    const std::string bad = relation_error(info, params);
    if (!bad.empty()) return st::core::make_error(st::core::ErrorCode::InvalidArgument, bad);
    return params;
}

std::string describe_params(const DistInfo& info, const std::vector<double>& params) {
    std::string out;
    for (std::size_t i = 0; i < params.size(); ++i) {
        out += (i ? ", " : "") + std::string(info.params[i].name) + " = " + fmt_num(params[i]);
    }
    return out;
}

DistFunctions make_dist_functions(const DistInfo& info, const std::vector<double>& params) {
    DistFunctions f;
    if (info.kind) {
        f = from_st_math(*info.kind, params);
    } else {
        const auto& local = local_dists();
        const auto it = std::find_if(local.begin(), local.end(),
                                     [&](const LocalDist& d) { return std::string(d.info.key) == info.key; });
        f = it->make(params);
    }
    f.quantile = [q = std::move(f.quantile)](double p) {
        const double x = q(p);
        return std::isfinite(x) ? x : kNaN;
    };
    return f;
}

}  // namespace st::proc::detail
