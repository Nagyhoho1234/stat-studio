#include "st/math/linalg.hpp"
#include "st/math/distributions.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <vector>

namespace st::math {

namespace {

constexpr double kEps = std::numeric_limits<double>::epsilon();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

// Weighted mean with one correction pass, safe against overflow for |x| up to ~1e300.
double stable_mean(const Eigen::VectorXd& x, const Eigen::VectorXd& w, double w_sum) {
    double m = 0.0;
    for (int pass = 0; pass < 2; ++pass) {
        double acc = 0.0;
        for (Eigen::Index i = 0; i < x.size(); ++i) acc += (w(i) / w_sum) * (x(i) - m);
        m += acc;
    }
    return m;
}

}  // namespace

st::core::Result<OlsResult> fit_ols(
    const Eigen::MatrixXd& X,
    const Eigen::VectorXd& y,
    bool has_intercept,
    const Eigen::VectorXd& weights) {
    using st::core::ErrorCode;
    using st::core::make_error;
    const Eigen::Index n = X.rows();
    const Eigen::Index p = X.cols();
    if (n <= 0 || p <= 0 || y.size() != n) {
        return make_error(ErrorCode::InvalidArgument, "Invalid matrix dimensions for OLS");
    }
    const bool weighted = weights.size() > 0;
    if (weighted && weights.size() != n) {
        return make_error(ErrorCode::InvalidArgument, "Weights must have one value per observation");
    }
    if (!X.allFinite() || !y.allFinite() || (weighted && !weights.allFinite())) {
        return make_error(ErrorCode::InvalidArgument, "Regression data contain missing or non-finite values");
    }
    if (weighted && weights.minCoeff() < 0.0) {
        return make_error(ErrorCode::InvalidArgument, "Weights must not be negative");
    }
    const Eigen::VectorXd w = weighted ? weights : Eigen::VectorXd(Eigen::VectorXd::Ones(n));
    const Eigen::VectorXd sw = w.cwiseSqrt();
    const Eigen::Index n_eff = (w.array() > 0.0).count();
    if (n_eff < p) {
        return make_error(ErrorCode::InsufficientData, "OLS requires n >= p observations");
    }
    const double w_sum = w.sum();

    // The intercept column, if one is present: any column that is constant where w > 0.
    Eigen::Index k0 = -1;
    if (has_intercept) {
        for (Eigen::Index j = 0; j < p && k0 < 0; ++j) {
            double c = 0.0;
            bool constant = true;
            for (Eigen::Index i = 0; i < n && constant; ++i) {
                if (w(i) <= 0.0) continue;
                if (c == 0.0) c = X(i, j);
                constant = (X(i, j) == c && c != 0.0);
            }
            if (constant) k0 = j;
        }
    }
    const bool centred = k0 >= 0;

    OlsResult r;
    r.n = static_cast<int>(n);
    r.p = static_cast<int>(p);
    r.n_effective = static_cast<int>(n_eff);
    r.aliased.assign(static_cast<std::size_t>(p), true);

    // Orthonormal basis Q and triangular factor R of the centred, unit-norm columns, built
    // left to right (Gram-Schmidt, applied twice) so that the later of two aliased columns drops.
    Eigen::MatrixXd Q(n, p);
    Eigen::MatrixXd R = Eigen::MatrixXd::Zero(p, p);
    Eigen::VectorXd col_mean = Eigen::VectorXd::Zero(p);
    Eigen::VectorXd col_scale = Eigen::VectorXd::Ones(p);
    std::vector<Eigen::Index> kept;
    Eigen::Index rank = 0;
    if (centred) {
        Q.col(0) = sw / std::sqrt(w_sum);
        kept.push_back(k0);
        r.aliased[static_cast<std::size_t>(k0)] = false;
        rank = 1;
    }
    for (Eigen::Index j = 0; j < p; ++j) {
        if (j == k0) continue;
        const Eigen::VectorXd xj = X.col(j);
        const double raw_norm = xj.cwiseProduct(sw).stableNorm();
        if (!(raw_norm > 0.0)) continue;
        if (centred) col_mean(j) = stable_mean(xj, w, w_sum);
        Eigen::VectorXd v = (xj.array() - col_mean(j)).matrix().cwiseProduct(sw);
        const double norm = v.stableNorm();
        if (!std::isfinite(norm) || norm <= 8.0 * kEps * raw_norm) continue;  // constant column
        v /= norm;
        Eigen::VectorXd coef = Eigen::VectorXd::Zero(rank);
        for (int pass = 0; pass < 2 && rank > 0; ++pass) {
            const Eigen::VectorXd c = Q.leftCols(rank).transpose() * v;
            v -= Q.leftCols(rank) * c;
            coef += c;
        }
        const double rest = v.norm();
        // Rounding in the raw column is magnified by centring; do not mistake it for signal.
        const double tol = std::max(1e-10, 64.0 * kEps * raw_norm / norm);
        if (rest <= tol) continue;
        col_scale(j) = norm;
        R.col(rank).head(rank) = coef;
        R(rank, rank) = rest;
        Q.col(rank) = v / rest;
        kept.push_back(j);
        r.aliased[static_cast<std::size_t>(j)] = false;
        ++rank;
    }
    if (rank == 0) {
        return make_error(ErrorCode::SingularMatrix, "Design matrix is zero/singular");
    }
    if (centred) {
        R(0, 0) = 1.0;
        R.row(0).tail(p - 1).setZero();  // the other columns are orthogonal to the intercept
    }

    // Solve with y centred and scaled to unit size, so that no square can overflow.
    const double y_mean = centred ? stable_mean(y, w, w_sum) : 0.0;
    Eigen::VectorXd yc = y.array() - y_mean;
    const double y_scale = yc.cwiseProduct(sw).cwiseAbs().maxCoeff();
    const double ys = (y_scale > 0.0) ? y_scale : 1.0;
    yc /= ys;
    const Eigen::VectorXd yw = yc.cwiseProduct(sw);
    const auto Qr = Q.leftCols(rank);
    const auto Rr = R.topLeftCorner(rank, rank).triangularView<Eigen::Upper>();
    Eigen::VectorXd qty = Qr.transpose() * yw;
    Eigen::VectorXd rw = yw - Qr * qty;
    const Eigen::VectorXd fix = Qr.transpose() * rw;
    qty += fix;
    rw -= Qr * fix;
    const Eigen::VectorXd gamma = Rr.solve(qty);
    const Eigen::MatrixXd Rinv = Rr.solve(Eigen::MatrixXd::Identity(rank, rank));

    // Back-transform: beta = A * gamma-space, cov(beta) = mse * A * A'.
    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(p, rank);
    r.beta = Eigen::VectorXd::Zero(p);
    const Eigen::Index first = centred ? 1 : 0;
    for (Eigen::Index m = first; m < rank; ++m) {
        const Eigen::Index j = kept[static_cast<std::size_t>(m)];
        r.beta(j) = gamma(m) / col_scale(j) * ys;
        A.row(j) = Rinv.row(m) / col_scale(j);
    }
    if (centred) {
        const double c0 = [&] {
            Eigen::Index i = 0;
            while (w(i) <= 0.0) ++i;
            return X(i, k0);
        }();
        double b0 = y_mean + ys * gamma(0) / std::sqrt(w_sum);
        Eigen::RowVectorXd a0 = Eigen::RowVectorXd::Zero(rank);
        a0(0) = 1.0 / std::sqrt(w_sum);
        for (Eigen::Index m = 1; m < rank; ++m) {
            const Eigen::Index j = kept[static_cast<std::size_t>(m)];
            b0 -= col_mean(j) * r.beta(j);
            a0 -= col_mean(j) * A.row(j);
        }
        r.beta(k0) = b0 / c0;
        A.row(k0) = a0 / c0;
    }

    // Residuals come from the orthogonal projection, not from X * beta, which can cancel badly.
    r.residuals.resize(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        if (sw(i) > 0.0) {
            r.residuals(i) = rw(i) / sw(i) * ys;
        } else {
            double fit = y_mean;
            for (Eigen::Index m = first; m < rank; ++m) {
                const Eigen::Index j = kept[static_cast<std::size_t>(m)];
                fit += (X(i, j) - col_mean(j)) * r.beta(j);
            }
            r.residuals(i) = y(i) - fit;
        }
    }
    r.fitted = y - r.residuals;

    r.rank = static_cast<int>(rank);
    r.df_error = static_cast<int>(n_eff - rank);
    r.df_model = static_cast<int>(has_intercept ? rank - 1 : rank);
    const double dfe = static_cast<double>(r.df_error);
    const double dfm = static_cast<double>(r.df_model);

    // Sums of squares in units of ys^2. Without an explicit constant column (cell-means coding)
    // the total is still taken about the weighted mean when an intercept is implied.
    const double sse = rw.squaredNorm();
    const double y_bar = (has_intercept && !centred) ? stable_mean(yc, w, w_sum) : 0.0;
    const double sst = ((yc.array() - y_bar).matrix().cwiseProduct(sw)).squaredNorm();
    const double ssr = std::max(0.0, sst - sse);

    // Size of the rounding error carried by the data themselves.
    double noise = y.cwiseProduct(sw).stableNorm() / ys;
    for (const Eigen::Index j : kept) {
        noise += std::abs(r.beta(j)) / ys * X.col(j).cwiseProduct(sw).stableNorm();
    }
    noise *= 4.0 * kEps;
    r.exact_fit = std::sqrt(sse) <= noise;
    const bool y_constant = std::sqrt(sst) <= noise;

    r.sse = sse * ys * ys;
    r.sst = sst * ys * ys;
    r.ssr = ssr * ys * ys;
    r.r_squared = (sst > 0.0 && !y_constant) ? std::clamp(1.0 - sse / sst, 0.0, 1.0) : 0.0;

    const double mse = (r.df_error > 0) ? sse / dfe : kNaN;
    r.mse = mse * ys * ys;
    r.rmse = std::sqrt(mse) * ys;
    r.adj_r_squared = kNaN;
    r.f_stat = kNaN;
    r.f_pvalue = kNaN;
    if (r.df_error > 0) {
        const double df_total = static_cast<double>(n_eff - (has_intercept ? 1 : 0));
        r.adj_r_squared = (sst > 0.0 && !y_constant) ? 1.0 - mse / (sst / df_total) : r.r_squared;
        if (r.df_model > 0 && !(r.exact_fit && y_constant)) {
            r.f_stat = r.exact_fit ? kInf : (ssr / dfm) / mse;
            r.f_pvalue = f_sf(r.f_stat, dfm, dfe);
        }
    }

    r.cov_beta = r.mse * (A * A.transpose());
    r.std_error = Eigen::VectorXd::Constant(p, kNaN);
    r.t_stat = Eigen::VectorXd::Constant(p, kNaN);
    r.p_value = Eigen::VectorXd::Constant(p, kNaN);
    for (Eigen::Index j = 0; j < p; ++j) {
        if (r.aliased[static_cast<std::size_t>(j)]) {
            r.cov_beta.row(j).setZero();
            r.cov_beta.col(j).setZero();
            continue;
        }
        if (r.df_error == 0) continue;
        const double unit_se = A.row(j).stableNorm();
        r.std_error(j) = r.rmse * unit_se;
        const double b = r.beta(j) / ys;
        if (r.exact_fit) {
            // Rounding error of the estimate itself; anything larger is a real coefficient.
            if (std::abs(b) > 100.0 * noise * unit_se) r.t_stat(j) = std::copysign(kInf, b);
        } else {
            r.t_stat(j) = b / (std::sqrt(mse) * unit_se);
        }
        r.p_value(j) = t_two_sided_p(r.t_stat(j), dfe);
    }

    // Leverage, Cook's distance, PRESS. A point with leverage 1 fixes its own fitted value, so
    // its deletion residual does not exist.
    r.leverage = Qr.rowwise().squaredNorm();
    r.cooks_d = Eigen::VectorXd::Constant(n, kNaN);
    double press = 0.0;
    for (Eigen::Index i = 0; i < n; ++i) {
        if (sw(i) <= 0.0) continue;
        const double h = std::min(r.leverage(i), 1.0);
        const double denom = 1.0 - h;
        const double e_loo = (denom > 1e-10) ? rw(i) / denom : kNaN;
        press += e_loo * e_loo;
        if (r.df_error > 0 && sse > 0.0) {
            r.cooks_d(i) = e_loo * e_loo * h / (static_cast<double>(rank) * mse);
        }
    }
    r.press = press * ys * ys;

    // Durbin-Watson over the observations that take part in the fit.
    if (n_eff > 1 && sse > 0.0) {
        double num = 0.0;
        double prev = kNaN;
        for (Eigen::Index i = 0; i < n; ++i) {
            if (sw(i) <= 0.0) continue;
            if (!std::isnan(prev)) num += (rw(i) - prev) * (rw(i) - prev);
            prev = rw(i);
        }
        r.durbin_watson = num / sse;
    }

    const double nd = static_cast<double>(n_eff);
    double log_w = 0.0;
    for (Eigen::Index i = 0; i < n; ++i) {
        if (w(i) > 0.0) log_w += std::log(w(i));
    }
    const double log_s2 = std::log(std::max(sse / nd, 1e-300)) + 2.0 * std::log(ys);
    const double ll = -0.5 * nd * (std::log(2.0 * std::numbers::pi) + log_s2 + 1.0) + 0.5 * log_w;
    const double n_params = static_cast<double>(rank + 1);
    r.aic = 2.0 * n_params - 2.0 * ll;
    r.bic = n_params * std::log(nd) - 2.0 * ll;
    return r;
}

st::core::Result<Eigen::VectorXd> fit_ridge(
    const Eigen::MatrixXd& X,
    const Eigen::VectorXd& y,
    double lambda,
    bool has_intercept) {
    using st::core::ErrorCode;
    using st::core::make_error;
    const Eigen::Index n = X.rows();
    const Eigen::Index p = X.cols();
    if (n != y.size() || p == 0 || n == 0) {
        return make_error(ErrorCode::InvalidArgument, "Invalid matrix dimensions for Ridge");
    }
    if (!X.allFinite() || !y.allFinite() || !std::isfinite(lambda) || lambda < 0.0) {
        return make_error(ErrorCode::InvalidArgument, "Ridge regression needs finite data and lambda >= 0");
    }
    if (lambda == 0.0) {
        auto ols = fit_ols(X, y, has_intercept);
        if (!ols) return ols.error();
        return std::move(ols->beta);
    }
    // Least squares on [X; sqrt(lambda) I], which avoids squaring the condition number. The
    // unpenalised intercept is removed by centring when column 0 is constant.
    const bool centre = has_intercept && X(0, 0) != 0.0 && (X.col(0).array() == X(0, 0)).all();
    const Eigen::Index first = centre ? 1 : 0;
    const Eigen::Index q = p - first;
    Eigen::VectorXd beta = Eigen::VectorXd::Zero(p);
    const double y_mean = centre ? y.mean() : 0.0;
    Eigen::RowVectorXd x_mean = Eigen::RowVectorXd::Zero(q);
    if (q > 0) {
        if (centre) x_mean = X.rightCols(q).colwise().mean();
        Eigen::MatrixXd A = Eigen::MatrixXd::Zero(n + q, q);
        A.topRows(n) = X.rightCols(q).rowwise() - x_mean;
        for (Eigen::Index j = 0; j < q; ++j) {
            const bool penalised = centre || !has_intercept || j > 0;
            A(n + j, j) = penalised ? std::sqrt(lambda) : 0.0;
        }
        Eigen::VectorXd b = Eigen::VectorXd::Zero(n + q);
        b.head(n) = y.array() - y_mean;
        beta.tail(q) = A.colPivHouseholderQr().solve(b);
    }
    if (centre) beta(0) = (y_mean - x_mean.dot(beta.tail(q))) / X(0, 0);
    if (!beta.allFinite()) return make_error(ErrorCode::SingularMatrix, "Ridge system is singular");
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
