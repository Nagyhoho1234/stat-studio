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
};

// 1D minimization on [a, b] via Brent's / golden-section method.
[[nodiscard]] OptimizeResult minimize_1d(const std::function<double(double)>& f,
                                         double a, double b,
                                         double tol = 1e-9, int max_iter = 200);

// Derivative-free Nelder-Mead minimization.
[[nodiscard]] OptimizeResult nelder_mead(const std::function<double(const std::vector<double>&)>& f,
                                         const std::vector<double>& x0,
                                         double initial_step = 0.1,
                                         double tol = 1e-8,
                                         int max_iter = 2000);

// Nonlinear least squares via Levenberg-Marquardt (numerical Jacobian).
[[nodiscard]] OptimizeResult levenberg_marquardt(
    const std::function<Eigen::VectorXd(const Eigen::VectorXd&)>& residuals,
    const Eigen::VectorXd& x0,
    double tol = 1e-9,
    int max_iter = 500);

}  // namespace st::math
