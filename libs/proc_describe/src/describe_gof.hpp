#pragma once
// =============================================================================
//  describe_gof.hpp — goodness-of-fit statistics and tests for normality
// =============================================================================

#include "describe_helpers.hpp"

#include <functional>
#include <string>
#include <vector>

namespace st::proc::detail {

struct Chi2Class {
    double lower{0.0};  // -inf / +inf for the open classes
    double upper{0.0};
    double observed{0.0};
    double expected{0.0};
};

struct Chi2Gof {
    std::vector<Chi2Class> classes;
    double statistic{0.0};
    int df{0};
    double p_value{0.0};  // NaN when fewer than 1 degree of freedom remains
};

// Pearson test with floor(n / min_expected) equiprobable classes; parameters were estimated from the data.
[[nodiscard]] Chi2Gof chi2_equiprobable(const std::vector<double>& sorted, const std::function<double(double)>& quantile,
                                        int parameters, double min_expected);
// Statistic, degrees of freedom and p-value for given classes.
void finish_chi2(Chi2Gof& g, int parameters);
[[nodiscard]] st::engine::TableOutput chi2_table(const Chi2Gof& g, const std::string& title,
                                                 const std::string& key = "goodness_of_fit");

// Statistics based on the empirical distribution function. NaN = not defined.
struct EdfStatistics {
    double d_plus, d_minus, d;  // Kolmogorov-Smirnov
    double v;                   // Kuiper
    double w2;                  // Cramer-von Mises
    double u2;                  // Watson
    double a2;                  // Anderson-Darling
};

// z: fitted cumulative probabilities of the sample, ascending.
[[nodiscard]] EdfStatistics edf_statistics(const std::vector<double>& z);

// D and V against the Kaplan-Meier estimate, for samples with censoring on one side only.
[[nodiscard]] EdfStatistics edf_random_censoring(const std::vector<CensoredObs>& obs, const std::function<double(double)>& cdf);

// Statgraphics specification: P-value of the Kolmogorov-Smirnov test, d = sqrt(n) D. It applies to every
// continuous distribution but ignores that parameters were estimated, so it is conservative.
[[nodiscard]] double ks_general_pvalue(double d);

struct ZTest {
    double z{0.0};
    double p_value{0.0};
    bool valid{false};
};

// D'Agostino (1970) transformation of the skewness; n >= 8.
[[nodiscard]] ZTest skewness_z_test(const std::vector<double>& x);
// Anscombe and Glynn (1983) transformation of the kurtosis; n >= 20.
[[nodiscard]] ZTest kurtosis_z_test(const std::vector<double>& x);

// Shapiro-Wilk, skewness and kurtosis tests, plus the chi-squared test when chi2 is true.
[[nodiscard]] st::engine::TableOutput normality_table(const std::vector<double>& x, const std::string& name, bool chi2,
                                                      std::map<std::string, double>* scalars = nullptr);

}  // namespace st::proc::detail
