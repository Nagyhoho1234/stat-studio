#pragma once
// =============================================================================
//  st/math/optimize.hpp — Brent 1D, Nelder-Mead, Levenberg-Marquardt
// =============================================================================

#include <Eigen/Dense>
#include <functional>
#include <vector>

namespace st::math {

struct OptimizeResult {
    std::vector<double> x;
    double fval{0.0};
    int iterations{0};
    bool converged{false};
    // levenberg_marquardt only:
    int rank{0};                   // numerical rank of the Jacobian at x
    Eigen::MatrixXd cov_unscaled;  // (J'J)^-1 at x; empty if rank < number of parameters.
                                   // Multiply by SSE / (n - p) for the asymptotic covariance.
};

// 1D minimization on [a, b] by golden-section search; f should be unimodal there.
[[nodiscard]] OptimizeResult minimize_1d(const std::function<double(double)>& f,
                                         double a, double b,
                                         double tol = 1e-9, int max_iter = 200);

// Derivative-free Nelder-Mead minimization. Converged when both the spread of f over the simplex
// (relative, tol) and the size of the simplex (relative, sqrt(tol)) are small. NaN counts as +inf.
[[nodiscard]] OptimizeResult nelder_mead(const std::function<double(const std::vector<double>&)>& f,
                                         const std::vector<double>& x0,
                                         double initial_step = 0.1,
                                         double tol = 1e-8,
                                         int max_iter = 2000);

// Nonlinear least squares via Levenberg-Marquardt (central-difference Jacobian, damping scaled by
// the column norms), so the result does not depend on the units of the data or the parameters.
// converged is true only at a stationary point with a full-rank Jacobian: either the residual is
// orthogonal to the Jacobian columns (relative offset <= max(tol, 1e-7)) or the undamped step is
// negligible. It is false if parameters are not identifiable from the data; check that and the
// fit itself, as a stationary point need not be the global minimum.
[[nodiscard]] OptimizeResult levenberg_marquardt(
    const std::function<Eigen::VectorXd(const Eigen::VectorXd&)>& residuals,
    const Eigen::VectorXd& x0,
    double tol = 1e-9,
    int max_iter = 500);

}  // namespace st::math
