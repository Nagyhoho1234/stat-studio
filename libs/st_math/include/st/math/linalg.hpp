#pragma once
// =============================================================================
//  st/math/linalg.hpp — OLS, WLS, Ridge, QR/SVD, PCA helpers (Eigen-backed)
// =============================================================================

#include "st/core/types.hpp"

#include <Eigen/Dense>
#include <vector>

namespace st::math {

struct OlsResult {
    Eigen::VectorXd beta;
    Eigen::VectorXd std_error;
    Eigen::VectorXd t_stat;
    Eigen::VectorXd p_value;
    Eigen::VectorXd fitted;
    Eigen::VectorXd residuals;
    Eigen::VectorXd leverage;
    Eigen::VectorXd cooks_d;
    Eigen::MatrixXd cov_beta;
    double r_squared{0.0};
    double adj_r_squared{0.0};
    double sse{0.0};
    double ssr{0.0};
    double sst{0.0};
    double mse{0.0};
    double rmse{0.0};
    double f_stat{0.0};
    double f_pvalue{0.0};
    double durbin_watson{0.0};
    double press{0.0};
    double aic{0.0};
    double bic{0.0};
    int n{0};               // rows of X (including zero-weight rows)
    int p{0};               // columns of X
    int df_error{0};        // n_effective - rank
    int n_effective{0};     // rows with positive weight
    int rank{0};            // numerical rank of the weighted design
    int df_model{0};        // rank, less one for the intercept
    std::vector<bool> aliased;  // column j is a linear combination of earlier columns
    bool exact_fit{false};  // residuals are zero to rounding error
};

// Solve OLS / WLS for design matrix X (n x p) and response y (n).
// If has_intercept is true, X is expected to already include the column of 1s.
//
// Columns are centred and scaled internally, so results do not depend on units. Rank is
// determined left to right: an aliased column gets beta 0, a zero row/column in cov_beta and
// NaN SE/t/p; estimable predictions are unaffected.
// Exact fit: nonzero coefficients get t = +/-inf, p = 0. df_error == 0: every quantity that
// needs an error variance (mse, rmse, SE, t, p, F, cov_beta) is NaN.
// Errors: non-finite data, negative weights, wrong lengths, n < p, all-zero design.
[[nodiscard]] st::core::Result<OlsResult> fit_ols(
    const Eigen::MatrixXd& X,
    const Eigen::VectorXd& y,
    bool has_intercept = true,
    const Eigen::VectorXd& weights = Eigen::VectorXd{});

// Solve Ridge regression (penalizing columns 1..p-1 when has_intercept is true).
[[nodiscard]] st::core::Result<Eigen::VectorXd> fit_ridge(
    const Eigen::MatrixXd& X,
    const Eigen::VectorXd& y,
    double lambda,
    bool has_intercept = true);

// Compute correlation matrix for columns of M (n x k).
[[nodiscard]] Eigen::MatrixXd correlation_matrix(const Eigen::MatrixXd& M);
[[nodiscard]] Eigen::MatrixXd covariance_matrix(const Eigen::MatrixXd& M);

}  // namespace st::math
