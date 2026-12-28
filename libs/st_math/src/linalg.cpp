#include "st/math/linalg.hpp"
#include "st/math/distributions.hpp"

#include <algorithm>
#include <cmath>

namespace st::math {

st::core::Result<OlsResult> fit_ols(
    const Eigen::MatrixXd& X,
    const Eigen::VectorXd& y,
    bool has_intercept,
    const Eigen::VectorXd& weights) {
    const int n = static_cast<int>(X.rows());
    const int p = static_cast<int>(X.cols());
    if (n <= 0 || p <= 0 || y.size() != n) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Invalid matrix dimensions for OLS");
    }
    if (n < p) {
        return st::core::make_error(st::core::ErrorCode::InsufficientData, "OLS requires n >= p observations");
    }

    const bool weighted = (weights.size() == n);
    const Eigen::VectorXd sw = weighted ? Eigen::VectorXd(weights.cwiseMax(0.0).cwiseSqrt()) : Eigen::VectorXd::Ones(n);
    Eigen::MatrixXd Xw = X.array().colwise() * sw.array();
    Eigen::VectorXd yw = y.array() * sw.array();

    // SVD-based stable least squares
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(Xw, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const auto sv = svd.singularValues();
    if (sv.size() == 0 || sv(0) <= 1e-15) {
        return st::core::make_error(st::core::ErrorCode::SingularMatrix, "Design matrix is zero/singular");
    }

    OlsResult r;
    r.n = n;
    r.p = p;
    r.df_error = std::max(0, n - p);
    r.beta = svd.solve(yw);
    r.fitted = X * r.beta;
    r.residuals = y - r.fitted;

    const Eigen::VectorXd rw = weighted ? (r.residuals.array() * sw.array()).matrix() : r.residuals;
    r.sse = rw.squaredNorm();
    const double ybar = weighted ? (yw.dot(sw) / std::max(sw.squaredNorm(), 1e-15)) : y.mean();
    const Eigen::VectorXd dy = has_intercept
        ? Eigen::VectorXd(((y.array() - ybar) * sw.array()).matrix())
        : yw;
    r.sst = dy.squaredNorm();
    r.ssr = std::max(0.0, r.sst - r.sse);
    r.r_squared = (r.sst > 0.0) ? std::clamp(1.0 - r.sse / r.sst, 0.0, 1.0) : 0.0;

    if (r.df_error > 0) {
        r.mse = r.sse / static_cast<double>(r.df_error);
        r.rmse = std::sqrt(r.mse);
        const int df_num = has_intercept ? std::max(1, p - 1) : p;
        r.adj_r_squared = (r.sst > 0.0 && n > (has_intercept ? 1 : 0))
            ? 1.0 - (r.sse / static_cast<double>(r.df_error)) / (r.sst / static_cast<double>(n - (has_intercept ? 1 : 0)))
            : r.r_squared;
        r.f_stat = (r.mse > 0.0) ? (r.ssr / static_cast<double>(df_num)) / r.mse : 0.0;
        r.f_pvalue = 1.0 - f_cdf(r.f_stat, static_cast<double>(df_num), static_cast<double>(r.df_error));
    }

    // (X^T W X)^{-1} via SVD pseudoinverse
    const Eigen::MatrixXd V = svd.matrixV();
    const double tol = 1e-12 * sv(0);
    Eigen::VectorXd inv_s2 = Eigen::VectorXd::Zero(sv.size());
    for (Eigen::Index i = 0; i < sv.size(); ++i) {
        if (sv(i) > tol) inv_s2(i) = 1.0 / (sv(i) * sv(i));
    }
    const Eigen::MatrixXd XtWX_inv = V * inv_s2.asDiagonal() * V.transpose();
    r.cov_beta = r.mse * XtWX_inv;
    r.std_error = r.cov_beta.diagonal().cwiseMax(0.0).cwiseSqrt();
    r.t_stat = Eigen::VectorXd::Zero(p);
    r.p_value = Eigen::VectorXd::Ones(p);
    for (int j = 0; j < p; ++j) {
        if (r.std_error(j) > 1e-15 && r.df_error > 0) {
            r.t_stat(j) = r.beta(j) / r.std_error(j);
            r.p_value(j) = 2.0 * (1.0 - t_cdf(std::abs(r.t_stat(j)), static_cast<double>(r.df_error)));
        }
    }

    // Leverage & Cook's distance
    const Eigen::MatrixXd U = svd.matrixU();
    r.leverage = U.rowwise().squaredNorm();
    r.cooks_d = Eigen::VectorXd::Zero(n);
    r.press = 0.0;
    for (int i = 0; i < n; ++i) {
        const double h = std::min(r.leverage(i), 0.999999);
        const double denom = 1.0 - h;
        const double e_loo = rw(i) / denom;
        r.press += e_loo * e_loo;
        if (r.mse > 0.0) {
            r.cooks_d(i) = (rw(i) * rw(i) * h) / (static_cast<double>(p) * r.mse * denom * denom);
        }
    }

    // Durbin-Watson statistic
    if (n > 1 && r.sse > 0.0) {
        double num = 0.0;
        for (int i = 1; i < n; ++i) {
            const double d = rw(i) - rw(i - 1);
            num += d * d;
        }
        r.durbin_watson = num / r.sse;
    }

    const double nd = static_cast<double>(n);
    const double sigma2_ml = std::max(r.sse / nd, 1e-300);
    const double ll = -0.5 * nd * (std::log(2.0 * 3.14159265358979323846 * sigma2_ml) + 1.0);
    r.aic = 2.0 * static_cast<double>(p + 1) - 2.0 * ll;
    r.bic = static_cast<double>(p + 1) * std::log(nd) - 2.0 * ll;
    return r;
}

st::core::Result<Eigen::VectorXd> fit_ridge(
    const Eigen::MatrixXd& X,
    const Eigen::VectorXd& y,
    double lambda,
    bool has_intercept) {
    const Eigen::Index p = X.cols();
    if (X.rows() != y.size() || p == 0) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Invalid matrix dimensions for Ridge");
    }
    Eigen::MatrixXd A = X.transpose() * X;
    for (Eigen::Index j = (has_intercept ? 1 : 0); j < p; ++j) {
        A(j, j) += std::max(lambda, 0.0);
    }
    Eigen::VectorXd b = X.transpose() * y;
    Eigen::VectorXd beta = A.ldlt().solve(b);
    return beta;
}

Eigen::MatrixXd covariance_matrix(const Eigen::MatrixXd& M) {
    if (M.rows() < 2) return Eigen::MatrixXd::Zero(M.cols(), M.cols());
    Eigen::MatrixXd centered = M.rowwise() - M.colwise().mean();
    return (centered.transpose() * centered) / static_cast<double>(M.rows() - 1);
}

Eigen::MatrixXd correlation_matrix(const Eigen::MatrixXd& M) {
    Eigen::MatrixXd cov = covariance_matrix(M);
    Eigen::VectorXd sd = cov.diagonal().cwiseMax(0.0).cwiseSqrt();
    Eigen::MatrixXd cor = Eigen::MatrixXd::Identity(M.cols(), M.cols());
    for (Eigen::Index i = 0; i < M.cols(); ++i) {
        for (Eigen::Index j = 0; j < M.cols(); ++j) {
            if (sd(i) > 0.0 && sd(j) > 0.0) {
                cor(i, j) = std::clamp(cov(i, j) / (sd(i) * sd(j)), -1.0, 1.0);
            }
        }
    }
    return cor;
}

}  // namespace st::math
