#pragma once
// =============================================================================
//  st/math/goodness_of_fit.hpp — normality, contingency, variance, outlier tests
// =============================================================================

#include "st/math/nonparametric.hpp"

#include <Eigen/Dense>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace st::math {

struct AndersonDarlingResult {
    double a2{0.0};       // raw A^2 statistic
    double a2_star{0.0};  // sample-size modified A^2*
    double p_value{1.0};
};

struct RunsTestResult {
    int runs{0};
    int n_above{0};
    int n_below{0};
    double expected_runs{0.0};
    double z_stat{0.0};
    double p_value{1.0};
};

struct Chi2IndependenceResult {
    double chi2{0.0};
    double df{0.0};
    double p_value{1.0};
    Eigen::MatrixXd expected;
    double cramers_v{0.0};
    double phi{0.0};
};

struct FisherExactResult {
    double p_value{1.0};  // two-sided exact p-value
    double p_left{1.0};
    double p_right{1.0};
    double odds_ratio{0.0};
};

struct LeveneResult {
    double f_stat{0.0};
    double df1{0.0};
    double df2{0.0};
    double p_value{1.0};
    bool used_median{true};
};

struct GrubbsResult {
    double g_stat{0.0};
    size_t index{0};  // index in original input vector
    double value{0.0};
    double p_value{1.0};
};

struct DixonQResult {
    double q_stat{0.0};
    size_t index{0};  // index in original input vector
    double value{0.0};
    double p_value{1.0};
    bool is_high{false};
};

// Tests that cannot be computed (too few values, constant data) return p_value = NaN.
//
// Shapiro-Wilk normality test (Royston AS R94 approximation, valid for 3 <= n <= 5000).
// Returns TestResult with statistic = W, p_value = p.
[[nodiscard]] TestResult shapiro_wilk_test(const std::vector<double>& x);

// Anderson-Darling normality test (D'Agostino & Stephens modification).
[[nodiscard]] AndersonDarlingResult anderson_darling_normal(const std::vector<double>& x);

// Wald-Wolfowitz runs test above and below the sample median (values equal to median omitted).
[[nodiscard]] RunsTestResult runs_test_above_below_median(const std::vector<double>& x);

// Pearson chi-squared goodness-of-fit test.
// If expected is empty, assumes uniform expected counts.
[[nodiscard]] TestResult chi2_gof_test(const std::vector<double>& observed,
                                       const std::vector<double>& expected = {},
                                       int ddof = 0);

// Pearson chi-squared test of independence on an r x c contingency table.
[[nodiscard]] Chi2IndependenceResult chi2_independence(const Eigen::MatrixXd& contingency_matrix);

// Fisher's exact test for a 2x2 contingency table [[a, b], [c, d]].
[[nodiscard]] FisherExactResult fisher_exact_2x2(int64_t a, int64_t b, int64_t c, int64_t d);

// Levene / Brown-Forsythe test for homogeneity of variances.
// When use_median == true (default), performs the robust Brown-Forsythe variant.
[[nodiscard]] LeveneResult levene_test(const std::vector<std::vector<double>>& groups,
                                       bool use_median = true);

// Bartlett's test for homogeneity of variances (assumes normality).
[[nodiscard]] TestResult bartlett_test(const std::vector<std::vector<double>>& groups);

// Grubbs' single-outlier test (two-sided, exact t-distribution relation).
[[nodiscard]] GrubbsResult grubbs_outlier_test(const std::vector<double>& x);

// Dixon's Q (r10) single-outlier test (two-sided; exact for n = 3, Rorabacher table for 4 <= n <= 30; p = NaN for n > 30).
[[nodiscard]] DixonQResult dixon_q_test(const std::vector<double>& x);

}  // namespace st::math
