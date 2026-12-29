#include "st/math/distributions.hpp"
#include "st/math/descriptive.hpp"
#include "st/math/optimize.hpp"

#include <boost/math/distributions/beta.hpp>
#include <boost/math/distributions/binomial.hpp>
#include <boost/math/distributions/cauchy.hpp>
#include <boost/math/distributions/chi_squared.hpp>
#include <boost/math/distributions/exponential.hpp>
#include <boost/math/distributions/extreme_value.hpp>
#include <boost/math/distributions/fisher_f.hpp>
#include <boost/math/distributions/gamma.hpp>
#include <boost/math/distributions/geometric.hpp>
#include <boost/math/distributions/laplace.hpp>
#include <boost/math/distributions/logistic.hpp>
#include <boost/math/distributions/lognormal.hpp>
#include <boost/math/distributions/negative_binomial.hpp>
#include <boost/math/distributions/normal.hpp>
#include <boost/math/distributions/pareto.hpp>
#include <boost/math/distributions/poisson.hpp>
#include <boost/math/distributions/students_t.hpp>
#include <boost/math/distributions/uniform.hpp>
#include <boost/math/distributions/weibull.hpp>
#include <boost/math/policies/policy.hpp>
#include <boost/math/special_functions/digamma.hpp>

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <numbers>
#include <limits>

namespace st::math {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

// Never throw: errors give NaN / infinity, and discrete quantiles are the smallest k with
// CDF(k) >= p (Boost's default rounds lower-tail quantiles down).
namespace bmp = boost::math::policies;
using Policy = bmp::policy<
    bmp::domain_error<bmp::ignore_error>,
    bmp::pole_error<bmp::ignore_error>,
    bmp::overflow_error<bmp::ignore_error>,
    bmp::underflow_error<bmp::ignore_error>,
    bmp::denorm_error<bmp::ignore_error>,
    bmp::evaluation_error<bmp::ignore_error>,
    bmp::rounding_error<bmp::ignore_error>,
    bmp::indeterminate_result_error<bmp::ignore_error>,
    bmp::discrete_quantile<bmp::integer_round_up>>;

using NormalD = boost::math::normal_distribution<double, Policy>;
using LognormalD = boost::math::lognormal_distribution<double, Policy>;
using ExponentialD = boost::math::exponential_distribution<double, Policy>;
using WeibullD = boost::math::weibull_distribution<double, Policy>;
using GammaD = boost::math::gamma_distribution<double, Policy>;
using BetaD = boost::math::beta_distribution<double, Policy>;
using LogisticD = boost::math::logistic_distribution<double, Policy>;
using GumbelD = boost::math::extreme_value_distribution<double, Policy>;
using UniformD = boost::math::uniform_distribution<double, Policy>;
using CauchyD = boost::math::cauchy_distribution<double, Policy>;
using LaplaceD = boost::math::laplace_distribution<double, Policy>;
using ParetoD = boost::math::pareto_distribution<double, Policy>;
using ChiSquaredD = boost::math::chi_squared_distribution<double, Policy>;
using StudentD = boost::math::students_t_distribution<double, Policy>;
using FisherD = boost::math::fisher_f_distribution<double, Policy>;
using PoissonD = boost::math::poisson_distribution<double, Policy>;
using BinomialD = boost::math::binomial_distribution<double, Policy>;
using NegBinomialD = boost::math::negative_binomial_distribution<double, Policy>;
using GeometricD = boost::math::geometric_distribution<double, Policy>;

bool positive(double v) { return v > 0.0 && std::isfinite(v); }

// Evaluators for a continuous distribution on [lo, hi]. `ok` states that the parameters are valid.
template <typename D>
double c_pdf(bool ok, const D& d, double x, double lo = -kInf, double hi = kInf) {
    if (!ok || std::isnan(x)) return kNaN;
    if (std::isinf(x) || x < lo || x > hi) return 0.0;
    return boost::math::pdf(d, x);
}
template <typename D>
double c_cdf(bool ok, const D& d, double x, double lo = -kInf, double hi = kInf) {
    if (!ok || std::isnan(x)) return kNaN;
    if (x == -kInf || x <= lo) return 0.0;
    if (x == kInf || x >= hi) return 1.0;
    return boost::math::cdf(d, x);
}
template <typename D>
double c_sf(bool ok, const D& d, double x, double lo = -kInf, double hi = kInf) {
    if (!ok || std::isnan(x)) return kNaN;
    if (x == -kInf || x <= lo) return 1.0;
    if (x == kInf || x >= hi) return 0.0;
    return boost::math::cdf(boost::math::complement(d, x));
}
template <typename D>
double c_quantile(bool ok, const D& d, double p, double lo = -kInf, double hi = kInf) {
    if (!ok || !(p >= 0.0 && p <= 1.0)) return kNaN;
    if (p == 0.0) return lo;
    if (p == 1.0) return hi;
    try {
        return boost::math::quantile(d, p);
    } catch (const std::exception&) {  // some versions of Boost throw when the quantile is too small for a double
        return lo == 0.0 && c_cdf(true, d, std::numeric_limits<double>::min(), 0.0) >= p ? 0.0 : kNaN;
    }
}

// Discrete distributions on 0..hi.
template <typename D>
double d_pmf(bool ok, const D& d, double k, double hi = kInf) {
    if (!ok || std::isnan(k)) return kNaN;
    if (k < 0.0 || k > hi || std::isinf(k)) return 0.0;
    return boost::math::pdf(d, std::floor(k));
}
template <typename D>
double d_cdf(bool ok, const D& d, double k, double hi = kInf) {
    if (!ok || std::isnan(k)) return kNaN;
    if (k < 0.0) return 0.0;
    if (k >= hi) return 1.0;
    return boost::math::cdf(d, std::floor(k));
}

// Smallest k with CDF(k) >= p: normal-approximation start, steps that double until the answer is
// bracketed, then bisection. Boost's own discrete quantiles may step one value at a time.
template <typename D>
double d_quantile(bool ok, const D& d, double p, double hi = kInf) {
    if (!ok || !(p >= 0.0 && p <= 1.0)) return kNaN;
    if (p == 0.0) return 0.0;
    if (p == 1.0) return hi;
    const double mean = boost::math::mean(d);
    const double sd = std::sqrt(boost::math::variance(d));
    if (!std::isfinite(mean) || !std::isfinite(sd)) return kNaN;
    // CDF(k) >= p, accepting values that equal p up to rounding. Above the median the survival
    // function decides: there one step of k can change the CDF by less than its rounding error.
    bool failed = false;
    const auto reaches = [&](double k) {
        if (k >= hi) return true;
        const bool upper = p > 0.5;
        const double v = upper ? boost::math::cdf(boost::math::complement(d, k)) : boost::math::cdf(d, k);
        failed = failed || std::isnan(v);
        return upper ? v <= (1.0 - p) * (1.0 + 1e-14) + 4.5e-16 : v >= p * (1.0 - 1e-14);
    };
    double above = std::clamp(std::floor(mean + sd * normal_quantile(p)), 0.0, hi);
    double below = above;
    double step = std::max(1.0, std::ceil(0.01 * sd));
    if (reaches(above)) {
        do {
            above = below;
            below = std::max(-1.0, std::floor(above - step));
            step *= 2.0;
        } while (!failed && below >= 0.0 && reaches(below));
    } else {
        do {
            below = above;
            above = std::min(hi, std::ceil(below + step));
            step *= 2.0;
        } while (!failed && std::isfinite(above) && !reaches(above));
    }
    while (!failed && std::isfinite(above) && above - below > 1.0) {
        const double mid = std::floor(below + (above - below) / 2.0);
        if (mid <= below || mid >= above) break;  // beyond 2^53 not every integer is a double
        (reaches(mid) ? above : below) = mid;
    }
    return (failed || !std::isfinite(above)) ? kNaN : above;
}
}  // namespace

double normal_pdf(double x, double mu, double sigma) {
    const bool ok = std::isfinite(mu) && positive(sigma);
    return ok ? c_pdf(ok, NormalD(mu, sigma), x) : kNaN;
}
double normal_cdf(double x, double mu, double sigma) {
    const bool ok = std::isfinite(mu) && positive(sigma);
    return ok ? c_cdf(ok, NormalD(mu, sigma), x) : kNaN;
}
double normal_sf(double x, double mu, double sigma) {
    const bool ok = std::isfinite(mu) && positive(sigma);
    return ok ? c_sf(ok, NormalD(mu, sigma), x) : kNaN;
}
double normal_quantile(double p, double mu, double sigma) {
    const bool ok = std::isfinite(mu) && positive(sigma);
    return ok ? c_quantile(ok, NormalD(mu, sigma), p) : kNaN;
}

// Infinite df is the standard normal limit.
double t_pdf(double x, double df) { return df > 0.0 ? c_pdf(true, StudentD(df), x) : kNaN; }
double t_cdf(double x, double df) { return df > 0.0 ? c_cdf(true, StudentD(df), x) : kNaN; }
double t_sf(double x, double df) { return df > 0.0 ? c_sf(true, StudentD(df), x) : kNaN; }
double t_quantile(double p, double df) { return df > 0.0 ? c_quantile(true, StudentD(df), p) : kNaN; }
double t_two_sided_p(double t, double df) {
    return 2.0 * t_sf(std::abs(t), df);  // <= 1 since |t| >= 0; NaN propagates
}

double chi2_cdf(double x, double df) {
    return positive(df) ? c_cdf(true, ChiSquaredD(df), x, 0.0) : kNaN;
}
double chi2_sf(double x, double df) {
    return positive(df) ? c_sf(true, ChiSquaredD(df), x, 0.0) : kNaN;
}
double chi2_quantile(double p, double df) {
    return positive(df) ? c_quantile(true, ChiSquaredD(df), p, 0.0) : kNaN;
}

double f_cdf(double x, double df1, double df2) {
    return positive(df1) && positive(df2) ? c_cdf(true, FisherD(df1, df2), x, 0.0) : kNaN;
}
double f_sf(double x, double df1, double df2) {
    return positive(df1) && positive(df2) ? c_sf(true, FisherD(df1, df2), x, 0.0) : kNaN;
}
double f_quantile(double p, double df1, double df2) {
    return positive(df1) && positive(df2) ? c_quantile(true, FisherD(df1, df2), p, 0.0) : kNaN;
}

double weibull_pdf(double x, double shape, double scale) {
    if (!positive(shape) || !positive(scale)) return kNaN;
    if (x == 0.0) return shape < 1.0 ? kInf : (shape == 1.0 ? 1.0 / scale : 0.0);
    return c_pdf(true, WeibullD(shape, scale), x, 0.0);
}
double weibull_cdf(double x, double shape, double scale) {
    return positive(shape) && positive(scale) ? c_cdf(true, WeibullD(shape, scale), x, 0.0) : kNaN;
}
double weibull_quantile(double p, double shape, double scale) {
    return positive(shape) && positive(scale) ? c_quantile(true, WeibullD(shape, scale), p, 0.0) : kNaN;
}

double gamma_cdf(double x, double shape, double scale) {
    return positive(shape) && positive(scale) ? c_cdf(true, GammaD(shape, scale), x, 0.0) : kNaN;
}
double gamma_sf(double x, double shape, double scale) {
    return positive(shape) && positive(scale) ? c_sf(true, GammaD(shape, scale), x, 0.0) : kNaN;
}
double gamma_quantile(double p, double shape, double scale) {
    return positive(shape) && positive(scale) ? c_quantile(true, GammaD(shape, scale), p, 0.0) : kNaN;
}

double beta_cdf(double x, double a, double b) {
    return positive(a) && positive(b) ? c_cdf(true, BetaD(a, b), x, 0.0, 1.0) : kNaN;
}
double beta_sf(double x, double a, double b) {
    return positive(a) && positive(b) ? c_sf(true, BetaD(a, b), x, 0.0, 1.0) : kNaN;
}
double beta_quantile(double p, double a, double b) {
    return positive(a) && positive(b) ? c_quantile(true, BetaD(a, b), p, 0.0, 1.0) : kNaN;
}

double poisson_pmf(double k, double lambda) {
    if (lambda == 0.0 && !std::isnan(k)) return (k >= 0.0 && k < 1.0) ? 1.0 : 0.0;
    return positive(lambda) ? d_pmf(true, PoissonD(lambda), k) : kNaN;
}
double poisson_cdf(double k, double lambda) {
    if (lambda == 0.0 && !std::isnan(k)) return k >= 0.0 ? 1.0 : 0.0;
    return positive(lambda) ? d_cdf(true, PoissonD(lambda), k) : kNaN;
}

namespace {
bool binomial_ok(double n, double p) { return n >= 0.0 && std::isfinite(n) && p >= 0.0 && p <= 1.0; }
bool neg_binomial_ok(double r, double p) { return positive(r) && p > 0.0 && p <= 1.0; }
}  // namespace

double binomial_pmf(double k, double n, double p) {
    return binomial_ok(n, p) ? d_pmf(true, BinomialD(n, p), k, n) : kNaN;
}
double binomial_cdf(double k, double n, double p) {
    return binomial_ok(n, p) ? d_cdf(true, BinomialD(n, p), k, n) : kNaN;
}

double dist_pdf(DistKind kind, double x, const std::vector<double>& p) {
    const double a = p.size() > 0 ? p[0] : 0.0;
    const double b = p.size() > 1 ? p[1] : 1.0;
    const bool loc_scale = std::isfinite(a) && positive(b);
    switch (kind) {
        case DistKind::Normal:       return normal_pdf(x, a, b);
        case DistKind::Lognormal:    return c_pdf(loc_scale, LognormalD(a, b), x, 0.0);
        case DistKind::Exponential:  return c_pdf(positive(a), ExponentialD(a), x, 0.0);
        case DistKind::Weibull:      return weibull_pdf(x, a, b);
        case DistKind::Gamma:        return c_pdf(positive(a) && positive(b), GammaD(a, b), x, 0.0);
        case DistKind::Beta:         return c_pdf(positive(a) && positive(b), BetaD(a, b), x, 0.0, 1.0);
        case DistKind::Logistic:     return c_pdf(loc_scale, LogisticD(a, b), x);
        case DistKind::Loglogistic:
            if (x <= 0.0) return loc_scale ? 0.0 : kNaN;
            return c_pdf(loc_scale, LogisticD(a, b), std::log(x)) / x;
        case DistKind::ExtremeValue: return c_pdf(loc_scale, GumbelD(a, b), x);
        case DistKind::Uniform:      return c_pdf(std::isfinite(a) && std::isfinite(b) && a < b, UniformD(a, b), x, a, b);
        case DistKind::Cauchy:       return c_pdf(loc_scale, CauchyD(a, b), x);
        case DistKind::Laplace:      return c_pdf(loc_scale, LaplaceD(a, b), x);
        case DistKind::Pareto:       return c_pdf(positive(a) && positive(b), ParetoD(b, a), x, b);
        case DistKind::ChiSquared:   return c_pdf(positive(a), ChiSquaredD(a), x, 0.0);
        case DistKind::StudentT:     return t_pdf(x, a);
        case DistKind::FisherF:      return c_pdf(positive(a) && positive(b), FisherD(a, b), x, 0.0);
        case DistKind::Poisson:      return poisson_pmf(x, a);
        case DistKind::Binomial:     return binomial_pmf(x, a, b);
        case DistKind::NegativeBinomial: return d_pmf(neg_binomial_ok(a, b), NegBinomialD(a, b), x);
        case DistKind::Geometric:    return d_pmf(neg_binomial_ok(1.0, a), GeometricD(a), x);
    }
    return kNaN;
}

double dist_cdf(DistKind kind, double x, const std::vector<double>& p) {
    const double a = p.size() > 0 ? p[0] : 0.0;
    const double b = p.size() > 1 ? p[1] : 1.0;
    const bool loc_scale = std::isfinite(a) && positive(b);
    switch (kind) {
        case DistKind::Normal:       return normal_cdf(x, a, b);
        case DistKind::Lognormal:    return c_cdf(loc_scale, LognormalD(a, b), x, 0.0);
        case DistKind::Exponential:  return c_cdf(positive(a), ExponentialD(a), x, 0.0);
        case DistKind::Weibull:      return weibull_cdf(x, a, b);
        case DistKind::Gamma:        return gamma_cdf(x, a, b);
        case DistKind::Beta:         return beta_cdf(x, a, b);
        case DistKind::Logistic:     return c_cdf(loc_scale, LogisticD(a, b), x);
        case DistKind::Loglogistic:
            if (x <= 0.0) return loc_scale ? 0.0 : kNaN;
            return c_cdf(loc_scale, LogisticD(a, b), std::log(x));
        case DistKind::ExtremeValue: return c_cdf(loc_scale, GumbelD(a, b), x);
        case DistKind::Uniform:      return c_cdf(std::isfinite(a) && std::isfinite(b) && a < b, UniformD(a, b), x, a, b);
        case DistKind::Cauchy:       return c_cdf(loc_scale, CauchyD(a, b), x);
        case DistKind::Laplace:      return c_cdf(loc_scale, LaplaceD(a, b), x);
        case DistKind::Pareto:       return c_cdf(positive(a) && positive(b), ParetoD(b, a), x, b);
        case DistKind::ChiSquared:   return chi2_cdf(x, a);
        case DistKind::StudentT:     return t_cdf(x, a);
        case DistKind::FisherF:      return f_cdf(x, a, b);
        case DistKind::Poisson:      return poisson_cdf(x, a);
        case DistKind::Binomial:     return binomial_cdf(x, a, b);
        case DistKind::NegativeBinomial: return d_cdf(neg_binomial_ok(a, b), NegBinomialD(a, b), x);
        case DistKind::Geometric:    return d_cdf(neg_binomial_ok(1.0, a), GeometricD(a), x);
    }
    return kNaN;
}

double dist_quantile(DistKind kind, double prob, const std::vector<double>& p) {
    const double a = p.size() > 0 ? p[0] : 0.0;
    const double b = p.size() > 1 ? p[1] : 1.0;
    const bool loc_scale = std::isfinite(a) && positive(b);
    switch (kind) {
        case DistKind::Normal:       return normal_quantile(prob, a, b);
        case DistKind::Lognormal:    return c_quantile(loc_scale, LognormalD(a, b), prob, 0.0);
        case DistKind::Exponential:  return c_quantile(positive(a), ExponentialD(a), prob, 0.0);
        case DistKind::Weibull:      return weibull_quantile(prob, a, b);
        case DistKind::Gamma:        return gamma_quantile(prob, a, b);
        case DistKind::Beta:         return beta_quantile(prob, a, b);
        case DistKind::Logistic:     return c_quantile(loc_scale, LogisticD(a, b), prob);
        case DistKind::Loglogistic:  return std::exp(c_quantile(loc_scale, LogisticD(a, b), prob));
        case DistKind::ExtremeValue: return c_quantile(loc_scale, GumbelD(a, b), prob);
        case DistKind::Uniform:      return c_quantile(std::isfinite(a) && std::isfinite(b) && a < b, UniformD(a, b), prob, a, b);
        case DistKind::Cauchy:       return c_quantile(loc_scale, CauchyD(a, b), prob);
        case DistKind::Laplace:      return c_quantile(loc_scale, LaplaceD(a, b), prob);
        case DistKind::Pareto:       return c_quantile(positive(a) && positive(b), ParetoD(b, a), prob, b);
        case DistKind::ChiSquared:   return chi2_quantile(prob, a);
        case DistKind::StudentT:     return t_quantile(prob, a);
        case DistKind::FisherF:      return f_quantile(prob, a, b);
        case DistKind::Poisson:
            if (a == 0.0) return (prob >= 0.0 && prob <= 1.0) ? 0.0 : kNaN;
            return d_quantile(positive(a), PoissonD(a), prob);
        case DistKind::Binomial:
            if (binomial_ok(a, b) && (b == 0.0 || b == 1.0 || a == 0.0)) {
                return (prob >= 0.0 && prob <= 1.0) ? ((b == 1.0 && prob > 0.0) ? a : 0.0) : kNaN;
            }
            return d_quantile(binomial_ok(a, b), BinomialD(a, b), prob, a);
        case DistKind::NegativeBinomial: return d_quantile(neg_binomial_ok(a, b), NegBinomialD(a, b), prob);
        case DistKind::Geometric:    return d_quantile(neg_binomial_ok(1.0, a), GeometricD(a), prob);
    }
    return kNaN;
}

double ks_asymptotic_pvalue(double d_stat, size_t n) {
    if (std::isnan(d_stat)) return kNaN;
    if (n == 0 || d_stat <= 0.0) return 1.0;
    const double sq = std::sqrt(static_cast<double>(n));
    const double lambda = (sq + 0.12 + 0.11 / sq) * d_stat;
    if (lambda < 0.2) return 1.0;  // 1 - p < 1e-12; the alternating series converges too slowly
    double sum = 0.0;
    for (int j = 1; j <= 100; ++j) {
        const double term = std::exp(-2.0 * static_cast<double>(j * j) * lambda * lambda);
        sum += (j % 2 == 1 ? 1.0 : -1.0) * term;
        if (term < 1e-18) break;
    }
    return std::clamp(2.0 * sum, 0.0, 1.0);
}

namespace {

// Root of an increasing function of t = log(parameter), to full precision.
template <typename F>
double solve_increasing(const F& g, double t) {
    double lo = t - 1.0, hi = t + 1.0;
    for (int i = 0; i < 60 && g(lo) > 0.0; ++i) lo -= std::ldexp(1.0, std::min(i, 8));
    for (int i = 0; i < 60 && g(hi) < 0.0; ++i) hi += std::ldexp(1.0, std::min(i, 8));
    for (int i = 0; i < 200 && hi - lo > 1e-14 * std::max(1.0, std::abs(lo)); ++i) {
        const double mid = 0.5 * (lo + hi);
        (g(mid) < 0.0 ? lo : hi) = mid;
    }
    return 0.5 * (lo + hi);
}

double mean_of(const std::vector<double>& v) {
    double m = 0.0;
    for (int pass = 0; pass < 2; ++pass) {
        double acc = 0.0;
        for (double x : v) acc += (x - m) / static_cast<double>(v.size());
        m += acc;
    }
    return m;
}

// Maximum-likelihood location and scale of a family without closed form, searched on
// standardised data so that the units do not matter.
std::pair<double, double> fit_location_scale(DistKind kind, const std::vector<double>& x,
                                             double loc0, double scale0) {
    std::vector<double> z(x.size());
    std::transform(x.begin(), x.end(), z.begin(), [&](double v) { return (v - loc0) / scale0; });
    const auto nll = [&](const std::vector<double>& th) {
        const double scale = std::exp(th[1]);
        double sum = 0.0;
        for (double v : z) {
            const double u = std::abs((v - th[0]) / scale);
            sum += th[1] + (kind == DistKind::Cauchy ? std::log1p(u * u)
                                                     : u + 2.0 * std::log1p(std::exp(-u)));  // logistic
        }
        return sum;
    };
    auto opt = nelder_mead(nll, {0.0, 0.0}, 0.25, 1e-15, 4000);
    opt = nelder_mead(nll, opt.x, 0.05, 1e-15, 4000);
    return {loc0 + scale0 * opt.x[0], scale0 * std::exp(opt.x[1])};
}

}  // namespace

st::core::Result<DistFitResult> fit_distribution(DistKind kind, const std::vector<double>& data) {
    using st::core::ErrorCode;
    using st::core::make_error;
    const auto sorted = clean_and_sort(data);
    if (sorted.size() < 2) {
        return make_error(ErrorCode::InsufficientData, "Distribution fitting requires at least 2 observations");
    }
    const auto st = compute_summary_stats(sorted);
    const double nd = static_cast<double>(sorted.size());
    const bool positive_data = sorted.front() > 0.0;
    const bool one_parameter = kind == DistKind::Exponential || kind == DistKind::Poisson || kind == DistKind::Geometric;
    if (!one_parameter && effectively_constant(sorted)) {
        return make_error(ErrorCode::InvalidArgument, "Distribution fitting requires data that vary");
    }
    const auto need_positive = [](const char* name) {
        return make_error(ErrorCode::InvalidArgument, std::string(name) + " requires positive data");
    };
    std::vector<double> logs;
    if (positive_data) {
        for (double v : sorted) logs.push_back(std::log(v));
    }
    DistFitResult r;
    r.kind = kind;
    std::vector<double> ml_params;  // where the likelihood is evaluated, if not at r.params

    switch (kind) {
        case DistKind::Normal:
            r.name = "Normal";
            r.params = {st.mean, st.stddev};
            r.param_names = {"mean", "std_dev"};
            ml_params = {st.mean, st.stddev * std::sqrt((nd - 1.0) / nd)};
            break;
        case DistKind::Lognormal: {
            if (!positive_data) return need_positive("Lognormal");
            const double mu = mean_of(logs);
            double ss = 0.0;
            for (double v : logs) ss += (v - mu) * (v - mu);
            r.name = "Lognormal";
            r.params = {mu, std::sqrt(ss / nd)};
            r.param_names = {"mu_log", "sigma_log"};
            break;
        }
        case DistKind::Exponential:
            if (sorted.front() < 0.0 || st.mean <= 0.0) {
                return make_error(ErrorCode::InvalidArgument, "Exponential requires non-negative data with positive mean");
            }
            r.name = "Exponential";
            r.params = {1.0 / st.mean};
            r.param_names = {"rate"};
            break;
        case DistKind::Weibull: {
            if (!positive_data) return need_positive("Weibull");
            const double top = logs.back();
            const double mean_log = mean_of(logs) - top;
            // Profile likelihood equation in the shape, with data divided by the maximum.
            const auto moments = [&](double k) {
                double s0 = 0.0, s1 = 0.0;
                for (double lv : logs) {
                    const double w = std::exp(k * (lv - top));
                    s0 += w;
                    s1 += w * (lv - top);
                }
                return std::pair{s0, s1};
            };
            const double t = solve_increasing([&](double lk) {
                const double k = std::exp(lk);
                const auto [s0, s1] = moments(k);
                return s1 / s0 - 1.0 / k - mean_log;
            }, 0.0);
            const double shape = std::exp(t);
            r.name = "Weibull";
            r.params = {shape, std::exp(top + std::log(moments(shape).first / nd) / shape)};
            r.param_names = {"shape", "scale"};
            break;
        }
        case DistKind::Gamma: {
            if (!positive_data) return need_positive("Gamma");
            const double target = std::log(st.mean) - mean_of(logs);  // log(a) - digamma(a), > 0
            if (!(target > 0.0)) return make_error(ErrorCode::InvalidArgument, "Gamma requires data that vary");
            const double t = solve_increasing([&](double la) {
                return target - (la - boost::math::digamma(std::exp(la), Policy()));
            }, -std::log(2.0 * target));
            const double shape = std::exp(t);
            r.name = "Gamma";
            r.params = {shape, st.mean / shape};
            r.param_names = {"shape", "scale"};
            break;
        }
        case DistKind::Logistic:
        case DistKind::Loglogistic: {
            const bool log_scale = kind == DistKind::Loglogistic;
            if (log_scale && !positive_data) return need_positive("Loglogistic");
            const auto& x = log_scale ? logs : sorted;
            const auto sx = compute_summary_stats(x);
            if (!(sx.stddev > 0.0)) return make_error(ErrorCode::InvalidArgument, "Loglogistic requires data that vary");
            const auto [loc, scale] = fit_location_scale(DistKind::Logistic, x, sx.mean,
                                                         sx.stddev * std::sqrt(3.0) / std::numbers::pi);
            r.name = log_scale ? "Loglogistic" : "Logistic";
            r.params = {loc, scale};
            r.param_names = log_scale ? std::vector<std::string>{"location_log", "scale_log"}
                                      : std::vector<std::string>{"location", "scale"};
            break;
        }
        case DistKind::ExtremeValue: {
            // Scale equation b = mean(x) - sum(x w) / sum(w), w = exp(-x / b), with z = (x - min) / sd.
            const auto weights = [&](double b) {
                double s0 = 0.0, s1 = 0.0;
                for (double v : sorted) {
                    const double z = (v - st.minimum) / st.stddev;
                    const double w = std::exp(-z / b);
                    s0 += w;
                    s1 += w * z;
                }
                return std::pair{s0, s1};
            };
            const double z_mean = (st.mean - st.minimum) / st.stddev;
            const double b = std::exp(solve_increasing([&](double lb) {
                const auto [s0, s1] = weights(std::exp(lb));
                return std::exp(lb) - z_mean + s1 / s0;
            }, std::log(std::sqrt(6.0) / std::numbers::pi)));
            r.name = "Extreme Value";
            r.params = {st.minimum - st.stddev * b * std::log(weights(b).first / nd), st.stddev * b};
            r.param_names = {"location", "scale"};
            break;
        }
        case DistKind::Laplace: {
            double dev = 0.0;
            for (double v : sorted) dev += std::abs(v - st.median) / nd;
            r.name = "Laplace";
            r.params = {st.median, dev};
            r.param_names = {"location", "scale"};
            break;
        }
        case DistKind::Uniform:
            r.name = "Uniform";
            r.params = {st.minimum, st.maximum};
            r.param_names = {"min", "max"};
            break;
        case DistKind::Cauchy: {
            const double scale0 = st.iqr > 0.0 ? st.iqr / 2.0 : st.stddev;
            const auto [loc, scale] = fit_location_scale(kind, sorted, st.median, scale0);
            r.name = "Cauchy";
            r.params = {loc, scale};
            r.param_names = {"location", "scale"};
            break;
        }
        case DistKind::Pareto: {
            if (!positive_data) return need_positive("Pareto");
            double sum_l = 0.0;
            for (double lv : logs) sum_l += lv - logs.front();
            r.name = "Pareto";
            r.params = {nd / sum_l, sorted.front()};
            r.param_names = {"shape", "scale"};
            break;
        }
        case DistKind::Poisson:
            if (sorted.front() < 0.0 || st.mean <= 0.0) {
                return make_error(ErrorCode::InvalidArgument, "Poisson requires non-negative counts");
            }
            r.name = "Poisson";
            r.params = {st.mean};
            r.param_names = {"lambda"};
            break;
        case DistKind::Geometric:
            if (sorted.front() < 0.0) {
                return make_error(ErrorCode::InvalidArgument, "Geometric requires non-negative counts");
            }
            r.name = "Geometric";
            r.params = {1.0 / (1.0 + st.mean)};
            r.param_names = {"p"};
            break;
        case DistKind::Beta:
        case DistKind::ChiSquared:
        case DistKind::StudentT:
        case DistKind::FisherF:
        case DistKind::Binomial:
        case DistKind::NegativeBinomial:
            return make_error(ErrorCode::NotImplemented, "Fitting this distribution is not supported");
    }
    if (ml_params.empty()) ml_params = r.params;

    // Log-likelihood, AIC, BIC, KS, AD
    double ll = 0.0;
    double ks = 0.0;
    double ad = 0.0;
    for (size_t i = 0; i < sorted.size(); ++i) {
        const double p = std::max(dist_pdf(kind, sorted[i], ml_params), 1e-300);
        ll += std::log(p);
        const double cdf_i = std::clamp(dist_cdf(kind, sorted[i], r.params), 1e-12, 1.0 - 1e-12);
        const double cdf_r = std::clamp(dist_cdf(kind, sorted[sorted.size() - 1 - i], r.params), 1e-12, 1.0 - 1e-12);
        const double ecdf_hi = static_cast<double>(i + 1) / nd;
        const double ecdf_lo = static_cast<double>(i) / nd;
        ks = std::max(ks, std::max(std::abs(ecdf_hi - cdf_i), std::abs(cdf_i - ecdf_lo)));
        ad += (2.0 * static_cast<double>(i) + 1.0) * (std::log(cdf_i) + std::log(1.0 - cdf_r));
    }
    r.log_likelihood = ll;
    const double kparams = static_cast<double>(r.params.size());
    r.aic = 2.0 * kparams - 2.0 * ll;
    r.bic = kparams * std::log(nd) - 2.0 * ll;
    r.ks_stat = ks;
    r.ks_pvalue = ks_asymptotic_pvalue(ks, sorted.size());
    r.ad_stat = -nd - ad / nd;
    return r;
}

}  // namespace st::math
