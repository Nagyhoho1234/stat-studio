#pragma once
// =============================================================================
//  st/math/distributions.hpp — PDF/CDF/Quantile & MLE/MOM fitting
// =============================================================================

#include "st/core/types.hpp"

#include <string>
#include <vector>

namespace st::math {

enum class DistKind {
    Normal,
    Lognormal,
    Exponential,
    Weibull,
    Gamma,
    Beta,
    Logistic,
    Loglogistic,
    ExtremeValue,  // Gumbel (largest)
    Uniform,
    Cauchy,
    Laplace,
    Pareto,
    ChiSquared,
    StudentT,
    FisherF,
    Poisson,
    Binomial,
    NegativeBinomial,
    Geometric
};

struct DistFitResult {
    DistKind kind{DistKind::Normal};
    std::string name;
    std::vector<double> params;
    std::vector<std::string> param_names;
    double log_likelihood{0.0};
    double aic{0.0};
    double bic{0.0};
    double ks_stat{0.0};
    double ks_pvalue{0.0};
    double ad_stat{0.0};
};

// Standard distribution functions via Boost.Math.
// None of these throw: invalid parameters, NaN arguments and probabilities outside [0, 1]
// give NaN. Quantiles at p = 0 and p = 1 are the ends of the support. Discrete quantiles are
// the smallest k with CDF(k) >= p.
[[nodiscard]] double normal_pdf(double x, double mu = 0.0, double sigma = 1.0);
[[nodiscard]] double normal_cdf(double x, double mu = 0.0, double sigma = 1.0);
[[nodiscard]] double normal_quantile(double p, double mu = 0.0, double sigma = 1.0);

[[nodiscard]] double t_pdf(double x, double df);
[[nodiscard]] double t_cdf(double x, double df);
[[nodiscard]] double t_quantile(double p, double df);

[[nodiscard]] double chi2_cdf(double x, double df);
[[nodiscard]] double chi2_quantile(double p, double df);

[[nodiscard]] double f_cdf(double x, double df1, double df2);
[[nodiscard]] double f_quantile(double p, double df1, double df2);

[[nodiscard]] double weibull_pdf(double x, double shape, double scale);
[[nodiscard]] double weibull_cdf(double x, double shape, double scale);
[[nodiscard]] double weibull_quantile(double p, double shape, double scale);

[[nodiscard]] double gamma_cdf(double x, double shape, double scale);
[[nodiscard]] double gamma_quantile(double p, double shape, double scale);

[[nodiscard]] double beta_cdf(double x, double a, double b);
[[nodiscard]] double beta_quantile(double p, double a, double b);

[[nodiscard]] double poisson_pmf(double k, double lambda);
[[nodiscard]] double poisson_cdf(double k, double lambda);

[[nodiscard]] double binomial_pmf(double k, double n, double p);
[[nodiscard]] double binomial_cdf(double k, double n, double p);

// Upper tails P(X > x), accurate where 1 - cdf would underflow to 0.
[[nodiscard]] double normal_sf(double x, double mu = 0.0, double sigma = 1.0);
[[nodiscard]] double t_sf(double x, double df);
[[nodiscard]] double chi2_sf(double x, double df);
[[nodiscard]] double f_sf(double x, double df1, double df2);
[[nodiscard]] double gamma_sf(double x, double shape, double scale);
[[nodiscard]] double beta_sf(double x, double a, double b);
// P(|T| >= |t|)
[[nodiscard]] double t_two_sided_p(double t, double df);

// General dispatcher
[[nodiscard]] double dist_pdf(DistKind kind, double x, const std::vector<double>& params);
[[nodiscard]] double dist_cdf(DistKind kind, double x, const std::vector<double>& params);
[[nodiscard]] double dist_quantile(DistKind kind, double p, const std::vector<double>& params);

// Maximum-likelihood fit. Normal reports the n-1 standard deviation, but its log-likelihood (and so
// AIC and BIC) uses the ML estimate, which keeps the ranking comparable. ks_pvalue ignores that the
// parameters were estimated from the same data and is therefore too large: label it approximate.
// Errors: data outside the support or constant; NotImplemented for Beta, ChiSquared, StudentT,
// FisherF, Binomial and NegativeBinomial.
[[nodiscard]] st::core::Result<DistFitResult> fit_distribution(DistKind kind,
                                                               const std::vector<double>& data);

[[nodiscard]] double ks_asymptotic_pvalue(double d_stat, size_t n);

}  // namespace st::math
