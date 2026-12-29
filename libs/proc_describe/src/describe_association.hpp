#pragma once
// =============================================================================
//  describe_association.hpp — association measures and ordinal tests for r x c tables
// =============================================================================

#include <Eigen/Dense>

#include <limits>
#include <vector>

namespace st::proc::detail {

inline constexpr double kUndefined = std::numeric_limits<double>::quiet_NaN();

// Asymmetric measure: value when neither, the row or the column variable is the dependent one.
struct DirectionalMeasure {
    double symmetric{kUndefined};
    double rows_dependent{kUndefined};
    double cols_dependent{kUndefined};
};

// NaN marks a quantity that is undefined for the table.
struct AssociationResult {
    double lr_chi2{kUndefined};
    double lr_p_value{kUndefined};
    DirectionalMeasure lambda;
    DirectionalMeasure uncertainty;
    DirectionalMeasure somers_d;
    DirectionalMeasure eta;  // symmetric part is never defined
    double gamma{kUndefined};
    double pearson_r{kUndefined};
    double pearson_p_value{kUndefined};
    double trend_m2{kUndefined};  // linear trend: (n - 1) r^2, chi-squared with 1 d.f.
    double trend_p_value{kUndefined};
    double tau_b{kUndefined};
    double tau_b_p_value{kUndefined};
    double tau_c{kUndefined};
    // Rank test of the row variable between columns: Mann-Whitney U (2 columns) or Kruskal-Wallis H.
    std::vector<double> mean_ranks;
    std::vector<double> col_totals;
    double rank_statistic{kUndefined};
    double rank_p_value{kUndefined};
};

// Rows and columns are taken as ordered; the scores are used by Pearson's r, eta and the trend test.
[[nodiscard]] AssociationResult compute_association(const Eigen::MatrixXd& counts, const std::vector<double>& row_scores,
                                                    const std::vector<double>& col_scores);

// Estimate with limits exp(log(estimate) -/+ z * se). NaN limits when a needed count is 0.
struct RatioEstimate {
    double estimate{kUndefined};
    double lower{kUndefined};
    double upper{kUndefined};
};

// Event = first column; ratio of row 1 to row 2 of a 2 x 2 table.
[[nodiscard]] RatioEstimate odds_ratio_2x2(const Eigen::MatrixXd& counts, double conf);
[[nodiscard]] RatioEstimate relative_risk_2x2(const Eigen::MatrixXd& counts, double conf);

}  // namespace st::proc::detail
