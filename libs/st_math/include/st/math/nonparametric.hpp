#pragma once
// =============================================================================
//  st/math/nonparametric.hpp — ranks, Mann-Whitney, Wilcoxon, Kruskal-Wallis
// =============================================================================

#include <string>
#include <vector>

namespace st::math {

struct TestResult {
    std::string name;
    double statistic{0.0};
    double p_value{1.0};
    double df{0.0};
    double ci_lower{0.0};
    double ci_upper{0.0};
    bool has_ci{false};
    double z_score{0.0};  // normal approximation, when used
    bool exact{false};    // p_value comes from the exact null distribution
};

// Direction of the alternative: Greater means x tends to exceed mu0 (or y).
enum class Alternative { TwoSided, Less, Greater };

// Average ranks (1-based) with tie averaging.
[[nodiscard]] std::vector<double> compute_ranks(const std::vector<double>& x);

// Tests that cannot be computed (no usable data, everything tied) return p_value = NaN.
//
// Signed-rank: exact p for n <= 50 without ties or zero differences; otherwise the normal
// approximation with tie and continuity corrections.
[[nodiscard]] TestResult wilcoxon_signed_rank(const std::vector<double>& x, double mu0 = 0.0,
                                              Alternative alternative = Alternative::TwoSided);
// Exact binomial p.
[[nodiscard]] TestResult sign_test(const std::vector<double>& x, double mu0 = 0.0,
                                   Alternative alternative = Alternative::TwoSided);
// Exact p when min(n1, n2) <= 8 without ties; otherwise the normal approximation with tie and
// continuity corrections. statistic is U for x.
[[nodiscard]] TestResult mann_whitney_u(const std::vector<double>& x, const std::vector<double>& y,
                                        Alternative alternative = Alternative::TwoSided);
// Both are tie-corrected. Friedman drops blocks with missing values or the wrong length.
[[nodiscard]] TestResult kruskal_wallis(const std::vector<std::vector<double>>& groups);
[[nodiscard]] TestResult friedman_test(const std::vector<std::vector<double>>& blocks);
[[nodiscard]] double spearman_rho(const std::vector<double>& x, const std::vector<double>& y);
// tau-b (tie-corrected); NaN when either variable is constant.
[[nodiscard]] double kendall_tau(const std::vector<double>& x, const std::vector<double>& y);
// Same statistic with a p-value: exact for n <= 33 without ties, else the tie-corrected normal
// approximation without continuity correction (as in SciPy).
[[nodiscard]] TestResult kendall_tau_test(const std::vector<double>& x, const std::vector<double>& y,
                                          Alternative alternative = Alternative::TwoSided);

}  // namespace st::math
