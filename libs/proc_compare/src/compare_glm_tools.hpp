#pragma once
// =============================================================================
//  compare_glm_tools.hpp — selection, transformation, MANOVA, comparisons and
//  diagnostics used by the General Linear Models procedure
// =============================================================================

#include "compare_linear_model.hpp"

#include <string>
#include <vector>

namespace st::proc::cmp_detail {

// ---- Stepwise selection -----------------------------------------------------

struct StepwiseOptions {
    bool forward{false};
    double p_enter{0.05};
    double p_remove{0.05};
    int max_steps{100};
    bool retain_lower{false};
};

struct StepwiseResult {
    std::vector<std::size_t> kept;  // indices of the selected terms, in the original order
    st::engine::TableOutput steps;
    int count{0};
    std::string warning;
};

StepwiseResult select_terms(const LinearModelDesign& d, const StepwiseOptions& o, st::core::JobContext& job);

// ---- Box-Cox transformation -------------------------------------------------

// The standardized transformation W = 1 + ((y + shift)^lambda - 1) / (lambda g^(lambda - 1)), or 1 + g ln(y + shift)
// for lambda = 0, with g the geometric mean of y + shift.
struct BoxCox {
    bool active{false};
    bool optimized{false};
    bool at_limit{false};
    double lambda{1.0};
    double shift{0.0};
    double log_g{0.0};
    double ci_lower{kNaN};  // NaN: outside the search range, or the power was not estimated
    double ci_upper{kNaN};

    [[nodiscard]] double apply(double y) const;    // NaN outside the domain
    [[nodiscard]] double inverse(double w) const;  // NaN when no y gives w
};

st::core::Result<BoxCox> fit_box_cox(const std::vector<double>& y, const std::string& name, const LinearModelDesign& d,
                                     double power, double shift, bool optimize, st::core::JobContext& job);

// ---- MANOVA -----------------------------------------------------------------

struct ManovaTest {
    double wilks{kNaN}, pillai{kNaN}, hotelling{kNaN}, roy_root{kNaN};  // roy_root is the largest eigenvalue of H E^-1
    double s{kNaN}, m{kNaN}, n{kNaN};
    struct F {
        double f{kNaN}, df1{kNaN}, df2{kNaN}, p{kNaN};
    };
    F f_wilks, f_pillai, f_hotelling, f_roy;
};

ManovaTest manova_test(const Eigen::MatrixXd& H, const Eigen::MatrixXd& E, double df_h, double df_e);

// ---- Comparisons of least squares means --------------------------------------

struct LevelMeans {
    std::string term;
    std::vector<std::string> labels;
    std::vector<std::size_t> counts;
    std::vector<double> mean, se;
    Eigen::MatrixXd rows;  // one row of coefficients per mean
    Eigen::MatrixXd cov;   // covariance of the means divided by the error mean square
    double ms{kNaN};
    double df{0.0};
    std::string skipped;   // levels whose mean cannot be estimated
};

LevelMeans level_means(const LinearModelDesign& d, const AnovaFitSummary& fit, std::size_t term, st::core::JobContext& job);

// c with P(max |T_i| <= c) = conf for t variables that share their error and have correlation matrix R.
double multivariate_t_quantile(double conf, const Eigen::MatrixXd& R, double df, const st::core::JobContext& job);

// Half-width multiplier of a method's interval for the difference of two of k means; NaN for a method without one.
double comparison_multiplier(const std::string& method, double conf, int k, double df, double comparisons);

const std::vector<std::string>& glm_range_methods();
st::core::Result<bool> add_multiple_range(st::engine::ProcedureOutput& out, const st::engine::ProcedureRequest& req,
                                          const LevelMeans& m, double conf_pct, const std::string& suffix, st::core::JobContext& job);

// Letters of the homogeneous groups of each mean (A = the group with the smallest mean).
std::vector<std::string> homogeneous_groups(const LevelMeans& m, const std::string& method, double conf);

// ---- Diagnostics ------------------------------------------------------------

struct Diagnostics {
    std::vector<double> fitted, residual, studentized, leverage, dfits, mahalanobis, cooks;  // per observation
    double mae{kNaN};
    double durbin_watson{kNaN};
    double dw_p{kNaN};
};

Diagnostics glm_diagnostics(const LinearModelDesign& d, const AnovaFitSummary& fit, st::core::JobContext& job);

}  // namespace st::proc::cmp_detail
