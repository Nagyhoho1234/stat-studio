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
};

// Average ranks (1-based) with tie averaging.
[[nodiscard]] std::vector<double> compute_ranks(const std::vector<double>& x);

[[nodiscard]] TestResult wilcoxon_signed_rank(const std::vector<double>& x, double mu0 = 0.0);
[[nodiscard]] TestResult sign_test(const std::vector<double>& x, double mu0 = 0.0);
[[nodiscard]] TestResult mann_whitney_u(const std::vector<double>& x, const std::vector<double>& y);
[[nodiscard]] TestResult kruskal_wallis(const std::vector<std::vector<double>>& groups);
[[nodiscard]] TestResult friedman_test(const std::vector<std::vector<double>>& blocks);
[[nodiscard]] double spearman_rho(const std::vector<double>& x, const std::vector<double>& y);
[[nodiscard]] double kendall_tau(const std::vector<double>& x, const std::vector<double>& y);

}  // namespace st::math
