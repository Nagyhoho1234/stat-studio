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

#include <algorithm>
#include <cmath>
#include <limits>

namespace st::math {

namespace {
double safe_p(double p) {
    return std::clamp(p, 1e-12, 1.0 - 1e-12);
}
}  // namespace

double normal_pdf(double x, double mu, double sigma) {
    return boost::math::pdf(boost::math::normal_distribution<>(mu, std::max(sigma, 1e-15)), x);
}
double normal_cdf(double x, double mu, double sigma) {
    return boost::math::cdf(boost::math::normal_distribution<>(mu, std::max(sigma, 1e-15)), x);
}
double normal_quantile(double p, double mu, double sigma) {
    return boost::math::quantile(boost::math::normal_distribution<>(mu, std::max(sigma, 1e-15)), safe_p(p));
}

double t_pdf(double x, double df) {
    return boost::math::pdf(boost::math::students_t_distribution<>(std::max(df, 1e-6)), x);
}
double t_cdf(double x, double df) {
    return boost::math::cdf(boost::math::students_t_distribution<>(std::max(df, 1e-6)), x);
}
double t_quantile(double p, double df) {
    return boost::math::quantile(boost::math::students_t_distribution<>(std::max(df, 1e-6)), safe_p(p));
}

double chi2_cdf(double x, double df) {
    if (x <= 0.0) return 0.0;
    return boost::math::cdf(boost::math::chi_squared_distribution<>(std::max(df, 1e-6)), x);
}
double chi2_quantile(double p, double df) {
    return boost::math::quantile(boost::math::chi_squared_distribution<>(std::max(df, 1e-6)), safe_p(p));
}

double f_cdf(double x, double df1, double df2) {
    if (x <= 0.0) return 0.0;
    return boost::math::cdf(boost::math::fisher_f_distribution<>(std::max(df1, 1e-6), std::max(df2, 1e-6)), x);
}
double f_quantile(double p, double df1, double df2) {
    return boost::math::quantile(boost::math::fisher_f_distribution<>(std::max(df1, 1e-6), std::max(df2, 1e-6)), safe_p(p));
}

double weibull_pdf(double x, double shape, double scale) {
    if (x <= 0.0) return 0.0;
    return boost::math::pdf(boost::math::weibull_distribution<>(shape, scale), x);
}
double weibull_cdf(double x, double shape, double scale) {
    if (x <= 0.0) return 0.0;
    return boost::math::cdf(boost::math::weibull_distribution<>(shape, scale), x);
}
double weibull_quantile(double p, double shape, double scale) {
    return boost::math::quantile(boost::math::weibull_distribution<>(shape, scale), safe_p(p));
}

double gamma_cdf(double x, double shape, double scale) {
    if (x <= 0.0) return 0.0;
    return boost::math::cdf(boost::math::gamma_distribution<>(shape, scale), x);
}
double gamma_quantile(double p, double shape, double scale) {
    return boost::math::quantile(boost::math::gamma_distribution<>(shape, scale), safe_p(p));
}

double beta_cdf(double x, double a, double b) {
    if (x <= 0.0) return 0.0;
    if (x >= 1.0) return 1.0;
    return boost::math::cdf(boost::math::beta_distribution<>(a, b), x);
}
double beta_quantile(double p, double a, double b) {
    return boost::math::quantile(boost::math::beta_distribution<>(a, b), safe_p(p));
}

double poisson_pmf(double k, double lambda) {
    if (k < 0.0 || lambda <= 0.0) return 0.0;
    return boost::math::pdf(boost::math::poisson_distribution<>(lambda), std::floor(k));
}
double poisson_cdf(double k, double lambda) {
    if (k < 0.0 || lambda <= 0.0) return 0.0;
    return boost::math::cdf(boost::math::poisson_distribution<>(lambda), std::floor(k));
}

double binomial_pmf(double k, double n, double p) {
    if (k < 0.0 || k > n) return 0.0;
    return boost::math::pdf(boost::math::binomial_distribution<>(n, std::clamp(p, 0.0, 1.0)), std::floor(k));
}
double binomial_cdf(double k, double n, double p) {
    if (k < 0.0) return 0.0;
    if (k >= n) return 1.0;
    return boost::math::cdf(boost::math::binomial_distribution<>(n, std::clamp(p, 0.0, 1.0)), std::floor(k));
}

double dist_pdf(DistKind kind, double x, const std::vector<double>& p) {
    const double a = p.size() > 0 ? p[0] : 0.0;
    const double b = p.size() > 1 ? p[1] : 1.0;
    switch (kind) {
        case DistKind::Normal:       return normal_pdf(x, a, b);
        case DistKind::Lognormal:    return x > 0 ? boost::math::pdf(boost::math::lognormal_distribution<>(a, std::max(b, 1e-12)), x) : 0.0;
        case DistKind::Exponential:  return x >= 0 ? boost::math::pdf(boost::math::exponential_distribution<>(std::max(a, 1e-12)), x) : 0.0;
        case DistKind::Weibull:      return weibull_pdf(x, std::max(a, 1e-6), std::max(b, 1e-12));
        case DistKind::Gamma:        return x > 0 ? boost::math::pdf(boost::math::gamma_distribution<>(std::max(a, 1e-6), std::max(b, 1e-12)), x) : 0.0;
        case DistKind::Beta:         return (x > 0 && x < 1) ? boost::math::pdf(boost::math::beta_distribution<>(std::max(a, 1e-6), std::max(b, 1e-6)), x) : 0.0;
        case DistKind::Logistic:     return boost::math::pdf(boost::math::logistic_distribution<>(a, std::max(b, 1e-12)), x);
        case DistKind::Loglogistic: {
            if (x <= 0) return 0.0;
            const double lx = std::log(x);
            return boost::math::pdf(boost::math::logistic_distribution<>(a, std::max(b, 1e-12)), lx) / x;
        }
        case DistKind::ExtremeValue: return boost::math::pdf(boost::math::extreme_value_distribution<>(a, std::max(b, 1e-12)), x);
        case DistKind::Uniform:      return boost::math::pdf(boost::math::uniform_distribution<>(a, std::max(b, a + 1e-12)), x);
        case DistKind::Cauchy:       return boost::math::pdf(boost::math::cauchy_distribution<>(a, std::max(b, 1e-12)), x);
        case DistKind::Laplace:      return boost::math::pdf(boost::math::laplace_distribution<>(a, std::max(b, 1e-12)), x);
        case DistKind::Pareto:       return x >= b ? boost::math::pdf(boost::math::pareto_distribution<>(std::max(b, 1e-12), std::max(a, 1e-12)), x) : 0.0;
        case DistKind::ChiSquared:   return x > 0 ? boost::math::pdf(boost::math::chi_squared_distribution<>(std::max(a, 1e-6)), x) : 0.0;
        case DistKind::StudentT:     return t_pdf(x, a);
        case DistKind::FisherF:      return x > 0 ? boost::math::pdf(boost::math::fisher_f_distribution<>(std::max(a, 1e-6), std::max(b, 1e-6)), x) : 0.0;
        case DistKind::Poisson:      return poisson_pmf(x, a);
        case DistKind::Binomial:     return binomial_pmf(x, a, b);
        case DistKind::NegativeBinomial: return x >= 0 ? boost::math::pdf(boost::math::negative_binomial_distribution<>(std::max(a, 1e-6), std::clamp(b, 1e-9, 1.0 - 1e-9)), std::floor(x)) : 0.0;
        case DistKind::Geometric:    return x >= 0 ? boost::math::pdf(boost::math::geometric_distribution<>(std::clamp(a, 1e-9, 1.0 - 1e-9)), std::floor(x)) : 0.0;
    }
    return 0.0;
}

double dist_cdf(DistKind kind, double x, const std::vector<double>& p) {
    const double a = p.size() > 0 ? p[0] : 0.0;
    const double b = p.size() > 1 ? p[1] : 1.0;
    switch (kind) {
        case DistKind::Normal:       return normal_cdf(x, a, b);
        case DistKind::Lognormal:    return x > 0 ? boost::math::cdf(boost::math::lognormal_distribution<>(a, std::max(b, 1e-12)), x) : 0.0;
        case DistKind::Exponential:  return x > 0 ? boost::math::cdf(boost::math::exponential_distribution<>(std::max(a, 1e-12)), x) : 0.0;
        case DistKind::Weibull:      return weibull_cdf(x, std::max(a, 1e-6), std::max(b, 1e-12));
        case DistKind::Gamma:        return gamma_cdf(x, std::max(a, 1e-6), std::max(b, 1e-12));
        case DistKind::Beta:         return beta_cdf(x, std::max(a, 1e-6), std::max(b, 1e-6));
        case DistKind::Logistic:     return boost::math::cdf(boost::math::logistic_distribution<>(a, std::max(b, 1e-12)), x);
        case DistKind::Loglogistic:  return x > 0 ? boost::math::cdf(boost::math::logistic_distribution<>(a, std::max(b, 1e-12)), std::log(x)) : 0.0;
        case DistKind::ExtremeValue: return boost::math::cdf(boost::math::extreme_value_distribution<>(a, std::max(b, 1e-12)), x);
        case DistKind::Uniform:      return boost::math::cdf(boost::math::uniform_distribution<>(a, std::max(b, a + 1e-12)), x);
        case DistKind::Cauchy:       return boost::math::cdf(boost::math::cauchy_distribution<>(a, std::max(b, 1e-12)), x);
        case DistKind::Laplace:      return boost::math::cdf(boost::math::laplace_distribution<>(a, std::max(b, 1e-12)), x);
        case DistKind::Pareto:       return x >= b ? boost::math::cdf(boost::math::pareto_distribution<>(std::max(b, 1e-12), std::max(a, 1e-12)), x) : 0.0;
        case DistKind::ChiSquared:   return chi2_cdf(x, a);
        case DistKind::StudentT:     return t_cdf(x, a);
        case DistKind::FisherF:      return f_cdf(x, a, b);
        case DistKind::Poisson:      return poisson_cdf(x, a);
        case DistKind::Binomial:     return binomial_cdf(x, a, b);
        case DistKind::NegativeBinomial: return x >= 0 ? boost::math::cdf(boost::math::negative_binomial_distribution<>(std::max(a, 1e-6), std::clamp(b, 1e-9, 1.0 - 1e-9)), std::floor(x)) : 0.0;
        case DistKind::Geometric:    return x >= 0 ? boost::math::cdf(boost::math::geometric_distribution<>(std::clamp(a, 1e-9, 1.0 - 1e-9)), std::floor(x)) : 0.0;
    }
    return 0.0;
}

double dist_quantile(DistKind kind, double prob, const std::vector<double>& p) {
    const double a = p.size() > 0 ? p[0] : 0.0;
    const double b = p.size() > 1 ? p[1] : 1.0;
    const double sp = safe_p(prob);
    switch (kind) {
        case DistKind::Normal:       return normal_quantile(sp, a, b);
        case DistKind::Lognormal:    return boost::math::quantile(boost::math::lognormal_distribution<>(a, std::max(b, 1e-12)), sp);
        case DistKind::Exponential:  return boost::math::quantile(boost::math::exponential_distribution<>(std::max(a, 1e-12)), sp);
        case DistKind::Weibull:      return weibull_quantile(sp, std::max(a, 1e-6), std::max(b, 1e-12));
        case DistKind::Gamma:        return gamma_quantile(sp, std::max(a, 1e-6), std::max(b, 1e-12));
        case DistKind::Beta:         return beta_quantile(sp, std::max(a, 1e-6), std::max(b, 1e-6));
        case DistKind::Logistic:     return boost::math::quantile(boost::math::logistic_distribution<>(a, std::max(b, 1e-12)), sp);
        case DistKind::Loglogistic:  return std::exp(boost::math::quantile(boost::math::logistic_distribution<>(a, std::max(b, 1e-12)), sp));
        case DistKind::ExtremeValue: return boost::math::quantile(boost::math::extreme_value_distribution<>(a, std::max(b, 1e-12)), sp);
        case DistKind::Uniform:      return boost::math::quantile(boost::math::uniform_distribution<>(a, std::max(b, a + 1e-12)), sp);
        case DistKind::Cauchy:       return boost::math::quantile(boost::math::cauchy_distribution<>(a, std::max(b, 1e-12)), sp);
        case DistKind::Laplace:      return boost::math::quantile(boost::math::laplace_distribution<>(a, std::max(b, 1e-12)), sp);
        case DistKind::Pareto:       return boost::math::quantile(boost::math::pareto_distribution<>(std::max(b, 1e-12), std::max(a, 1e-12)), sp);
        case DistKind::ChiSquared:   return chi2_quantile(sp, a);
        case DistKind::StudentT:     return t_quantile(sp, a);
        case DistKind::FisherF:      return f_quantile(sp, a, b);
        case DistKind::Poisson:      return boost::math::quantile(boost::math::poisson_distribution<>(std::max(a, 1e-6)), sp);
        case DistKind::Binomial:     return boost::math::quantile(boost::math::binomial_distribution<>(std::max(a, 1.0), std::clamp(b, 1e-9, 1.0 - 1e-9)), sp);
        case DistKind::NegativeBinomial: return boost::math::quantile(boost::math::negative_binomial_distribution<>(std::max(a, 1e-6), std::clamp(b, 1e-9, 1.0 - 1e-9)), sp);
        case DistKind::Geometric:    return boost::math::quantile(boost::math::geometric_distribution<>(std::clamp(a, 1e-9, 1.0 - 1e-9)), sp);
    }
    return 0.0;
}

double ks_asymptotic_pvalue(double d_stat, size_t n) {
    if (n == 0 || d_stat <= 0.0) return 1.0;
    const double sq = std::sqrt(static_cast<double>(n));
    const double lambda = (sq + 0.12 + 0.11 / sq) * d_stat;
    double sum = 0.0;
    for (int j = 1; j <= 100; ++j) {
        const double term = std::exp(-2.0 * static_cast<double>(j * j) * lambda * lambda);
        sum += (j % 2 == 1 ? 1.0 : -1.0) * term;
        if (term < 1e-12) break;
    }
    return std::clamp(2.0 * sum, 0.0, 1.0);
}

st::core::Result<DistFitResult> fit_distribution(DistKind kind, const std::vector<double>& data) {
    const auto sorted = clean_and_sort(data);
    if (sorted.size() < 2) {
        return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                    "Distribution fitting requires at least 2 observations");
    }
    const auto st = compute_summary_stats(sorted);
    const double nd = static_cast<double>(sorted.size());
    DistFitResult r;
    r.kind = kind;

    switch (kind) {
        case DistKind::Normal:
            r.name = "Normal";
            r.params = {st.mean, std::max(st.stddev, 1e-12)};
            r.param_names = {"mean", "std_dev"};
            break;
        case DistKind::Lognormal: {
            if (sorted.front() <= 0.0) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Lognormal requires positive data");
            }
            double sl = 0.0, sl2 = 0.0;
            for (double v : sorted) { double lv = std::log(v); sl += lv; sl2 += lv * lv; }
            const double mu = sl / nd;
            const double var = std::max((sl2 / nd) - mu * mu, 1e-12);
            r.name = "Lognormal";
            r.params = {mu, std::sqrt(var)};
            r.param_names = {"mu_log", "sigma_log"};
            break;
        }
        case DistKind::Exponential: {
            if (sorted.front() < 0.0 || st.mean <= 0.0) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Exponential requires non-negative data with positive mean");
            }
            r.name = "Exponential";
            r.params = {1.0 / st.mean};
            r.param_names = {"rate"};
            break;
        }
        case DistKind::Weibull: {
            if (sorted.front() <= 0.0) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Weibull requires positive data");
            }
            auto nll = [&](const std::vector<double>& th) {
                const double k = std::exp(th[0]);
                const double lam = std::exp(th[1]);
                double ll = 0.0;
                for (double v : sorted) {
                    const double p = weibull_pdf(v, k, lam);
                    if (p <= 0.0) return 1e30;
                    ll += std::log(p);
                }
                return -ll;
            };
            const auto opt = nelder_mead(nll, {std::log(1.5), std::log(std::max(st.mean, 1e-6))}, 0.25, 1e-7, 1000);
            r.name = "Weibull";
            r.params = {std::exp(opt.x[0]), std::exp(opt.x[1])};
            r.param_names = {"shape", "scale"};
            break;
        }
        case DistKind::Gamma: {
            if (sorted.front() <= 0.0 || st.variance <= 0.0) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Gamma requires positive variable data");
            }
            const double shape0 = std::max((st.mean * st.mean) / st.variance, 0.1);
            const double scale0 = std::max(st.variance / st.mean, 1e-6);
            auto nll = [&](const std::vector<double>& th) {
                const double a = std::exp(th[0]);
                const double b = std::exp(th[1]);
                double ll = 0.0;
                for (double v : sorted) {
                    const double p = dist_pdf(DistKind::Gamma, v, {a, b});
                    if (p <= 0.0) return 1e30;
                    ll += std::log(p);
                }
                return -ll;
            };
            const auto opt = nelder_mead(nll, {std::log(shape0), std::log(scale0)}, 0.2, 1e-7, 800);
            r.name = "Gamma";
            r.params = {std::exp(opt.x[0]), std::exp(opt.x[1])};
            r.param_names = {"shape", "scale"};
            break;
        }
        case DistKind::Logistic: {
            const double scale = std::max(st.stddev * std::sqrt(3.0) / 3.14159265358979323846, 1e-12);
            r.name = "Logistic";
            r.params = {st.mean, scale};
            r.param_names = {"location", "scale"};
            break;
        }
        case DistKind::ExtremeValue: {
            const double scale = std::max(st.stddev * std::sqrt(6.0) / 3.14159265358979323846, 1e-12);
            const double loc = st.mean - 0.5772156649 * scale;
            r.name = "Extreme Value";
            r.params = {loc, scale};
            r.param_names = {"location", "scale"};
            break;
        }
        case DistKind::Laplace: {
            r.name = "Laplace";
            r.params = {st.median, std::max(st.mean_abs_deviation, 1e-12)};
            r.param_names = {"location", "scale"};
            break;
        }
        case DistKind::Uniform: {
            r.name = "Uniform";
            r.params = {st.minimum, std::max(st.maximum, st.minimum + 1e-12)};
            r.param_names = {"min", "max"};
            break;
        }
        case DistKind::Cauchy: {
            r.name = "Cauchy";
            r.params = {st.median, std::max(st.iqr * 0.5, 1e-12)};
            r.param_names = {"location", "scale"};
            break;
        }
        case DistKind::Pareto: {
            if (sorted.front() <= 0.0) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Pareto requires positive data");
            }
            const double xm = sorted.front();
            double sum_l = 0.0;
            for (double v : sorted) sum_l += std::log(v / xm);
            const double alpha = (sum_l > 0.0) ? nd / sum_l : 1.0;
            r.name = "Pareto";
            r.params = {alpha, xm};
            r.param_names = {"shape", "scale"};
            break;
        }
        case DistKind::Poisson: {
            if (sorted.front() < 0.0 || st.mean <= 0.0) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Poisson requires non-negative counts");
            }
            r.name = "Poisson";
            r.params = {st.mean};
            r.param_names = {"lambda"};
            break;
        }
        default: {
            r.name = "Normal";
            r.params = {st.mean, std::max(st.stddev, 1e-12)};
            r.param_names = {"mean", "std_dev"};
            break;
        }
    }

    // Log-likelihood, AIC, BIC, KS, AD
    double ll = 0.0;
    double ks = 0.0;
    double ad = 0.0;
    for (size_t i = 0; i < sorted.size(); ++i) {
        const double p = std::max(dist_pdf(kind, sorted[i], r.params), 1e-300);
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
