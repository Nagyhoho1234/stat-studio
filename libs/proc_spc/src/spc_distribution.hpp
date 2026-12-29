#pragma once
// =============================================================================
//  spc_distribution.hpp — distributions, transformations, Pearson curves and
//  tolerance factors shared by the capability analyses and the ARIMA chart
// =============================================================================

#include "spc_common.hpp"

#include <array>
#include <functional>

namespace st::proc::spc {

// Distributions offered for non-normal data. Those up to Weibull are computed by st_math, the others here.
enum class SpcDist {
    Normal, Cauchy, Exponential, Gamma, Laplace, LargestExtremeValue, Logistic, Loglogistic, Lognormal, Pareto, Weibull,
    BirnbaumSaunders, ExponentialPower, InverseGaussian, SmallestExtremeValue,
    FoldedNormal, GeneralizedGamma, GeneralizedLogistic, HalfNormal, Johnson, Maxwell, ParetoStandard, Rayleigh
};

struct SpcDistInfo {
    SpcDist kind;
    const char* name;
    bool positive;   // data above a lower threshold
    bool threshold;  // the threshold itself can be estimated
    std::vector<std::string> params;
};

[[nodiscard]] const std::vector<SpcDistInfo>& spc_distributions();
[[nodiscard]] const SpcDistInfo& spc_distribution_info(SpcDist kind);
[[nodiscard]] std::vector<std::string> spc_distribution_names();
[[nodiscard]] SpcDist spc_distribution_from_name(const std::string& name);

// A distribution with its parameters; `threshold` is subtracted from the data first.
struct SpcDistribution {
    SpcDist kind{SpcDist::Normal};
    std::vector<double> params;
    double threshold{0.0};
    double log_likelihood{0.0};

    [[nodiscard]] double pdf(double x) const;
    [[nodiscard]] double cdf(double x) const;
    [[nodiscard]] double sf(double x) const;  // P(X > x), accurate far in the tail
    [[nodiscard]] double quantile(double p) const;
    [[nodiscard]] double z_score(double x) const;  // standard normal value with the same cumulative probability
    [[nodiscard]] int estimated() const;           // number of estimated parameters without a threshold
    [[nodiscard]] double from_z(double z) const;   // inverse of z_score
    [[nodiscard]] std::string describe() const;    // "shape=2, scale=5"; without the threshold
};

// Maximum likelihood; normal reports the n - 1 standard deviation as st_math does. Johnson curves
// match the mean, standard deviation, skewness and kurtosis instead. An error when the data do not
// determine the parameters, for example when the likelihood keeps rising towards a simpler distribution.
[[nodiscard]] st::core::Result<SpcDistribution> fit_spc_distribution(SpcDist kind, const std::vector<double>& data);
// Also estimates the lower threshold, from the profile likelihood.
[[nodiscard]] st::core::Result<SpcDistribution> fit_with_threshold(SpcDist kind, const std::vector<double>& data);

// "0.5, 2" as the parameters of `kind`; problems are reported to `opt`.
[[nodiscard]] std::vector<double> parse_distribution_params(const std::string& key, const std::string& text, SpcDist kind,
                                                            OptionReader& opt);

struct GoodnessOfFit {
    double chi2{0.0}, ks{0.0}, kuiper{0.0}, cramer{0.0}, watson{0.0}, anderson{0.0};  // infinite when a point has probability 0
};
[[nodiscard]] GoodnessOfFit goodness_of_fit(const SpcDistribution& dist, std::vector<double> data);
[[nodiscard]] int gof_classes(size_t n);  // equiprobable classes of the chi-squared statistic

// P-values of these statistics for a completely specified distribution. With estimated parameters
// they are too large, so they reject less often than they should.
[[nodiscard]] double kolmogorov_p_value(double d, size_t n);
[[nodiscard]] double kuiper_p_value(double v, size_t n);
[[nodiscard]] double cramer_p_value(double w2, size_t n);
[[nodiscard]] double watson_p_value(double u2, size_t n);  // only a rough bound above .25
[[nodiscard]] double anderson_p_value(double a2, size_t n);
// For a normal distribution with estimated mean and standard deviation.
[[nodiscard]] double cramer_normal_p_value(double w2, size_t n);

struct SampleMoments {
    double mean{0.0}, sd{0.0}, skewness{0.0}, kurtosis{0.0};  // bias-corrected; excess kurtosis; NaN for fewer than 4 values
};
[[nodiscard]] SampleMoments sample_moments(const std::vector<double>& x);

// Normal score with this probability beyond it; infinite when the probability is 0 or 1.
[[nodiscard]] double score(double tail);

// u = x - threshold; y = ln(u) or u^power. For a negative power y = -u^power, which keeps the order.
struct Transformation {
    bool active{false};
    double threshold{0.0};
    double power{1.0};

    [[nodiscard]] double apply(double x) const;
    // NaN when no value of the data can correspond to y.
    [[nodiscard]] double inverse(double y) const;
    [[nodiscard]] double slope(double x) const;
    [[nodiscard]] std::string describe() const;
};

extern const std::vector<std::string> kTransformations;  // None, Logarithm, Power, BoxCox

// Threshold is only used when a transformation is active or `use_threshold` is set. Every value
// and every entry of `limits` must lie above it.
[[nodiscard]] st::core::Result<Transformation> make_transformation(const std::vector<double>& x, const std::string& type, double power,
                                                                   double threshold, bool use_threshold,
                                                                   const std::vector<std::optional<double>>& limits);

// Quantiles of the Pearson curve with mean 0, standard deviation 1 and these moments.
// nullopt when no such curve exists (kurtosis + 2 must exceed skewness^2).
[[nodiscard]] std::optional<std::vector<double>> pearson_quantiles(double skewness, double excess_kurtosis,
                                                                   const std::vector<double>& probabilities);

// Two-sided normal tolerance factor (Howe, with Guenther's correction).
[[nodiscard]] double tolerance_factor_two_sided(double n, double population, double confidence);
// One-sided normal tolerance factor (noncentral t, exact).
[[nodiscard]] double tolerance_factor_one_sided(double n, double population, double confidence);

}  // namespace st::proc::spc
