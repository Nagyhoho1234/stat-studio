#include "st/math/optimize.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace st::math {

OptimizeResult minimize_1d(const std::function<double(double)>& f,
                           double a, double b, double tol, int max_iter) {
    constexpr double phi = 0.6180339887498948482;
    double c = b - phi * (b - a);
    double d = a + phi * (b - a);
    double fc = f(c);
    double fd = f(d);
    int iter = 0;
    while (iter < max_iter && std::abs(b - a) > tol) {
        if (fc < fd) {
            b = d;
            d = c;
            fd = fc;
            c = b - phi * (b - a);
            fc = f(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + phi * (b - a);
            fd = f(d);
        }
        ++iter;
    }
    const double xbest = 0.5 * (a + b);
    return OptimizeResult{{xbest}, f(xbest), iter, std::abs(b - a) <= tol};
}

OptimizeResult nelder_mead(const std::function<double(const std::vector<double>&)>& f,
                           const std::vector<double>& x0,
                           double initial_step,
                           double tol,
                           int max_iter) {
    const size_t dim = x0.size();
    if (dim == 0) return {};
    const auto eval = [&](const std::vector<double>& x) {
        const double v = f(x);
        return std::isnan(v) ? std::numeric_limits<double>::infinity() : v;
    };
    std::vector<std::vector<double>> simplex(dim + 1, x0);
    for (size_t i = 0; i < dim; ++i) {
        simplex[i + 1][i] += (std::abs(x0[i]) > 1e-6) ? std::abs(x0[i]) * initial_step : initial_step;
    }
    std::vector<double> start_size(dim);
    for (size_t i = 0; i < dim; ++i) start_size[i] = std::abs(simplex[i + 1][i] - x0[i]);
    const auto small_simplex = [&](size_t best) {
        for (const auto& vertex : simplex) {
            for (size_t j = 0; j < dim; ++j) {
                const double scale = std::max(std::abs(simplex[best][j]), start_size[j]);
                if (std::abs(vertex[j] - simplex[best][j]) > std::sqrt(tol) * scale) return false;
            }
        }
        return true;
    };
    std::vector<double> fvals(dim + 1);
    for (size_t i = 0; i <= dim; ++i) fvals[i] = eval(simplex[i]);

    std::vector<size_t> order(dim + 1);
    std::iota(order.begin(), order.end(), 0);
    int iter = 0;
    bool converged = false;

    std::vector<double> centroid(dim), xr(dim), xe(dim), xc(dim);
    while (iter < max_iter) {
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return fvals[a] < fvals[b]; });
        const size_t best = order.front();
        const size_t worst = order.back();
        const size_t second_worst = order[dim - 1];

        if (std::abs(fvals[worst] - fvals[best]) <= tol * (1.0 + std::abs(fvals[best])) &&
            small_simplex(best)) {
            converged = true;
            break;
        }
        std::fill(centroid.begin(), centroid.end(), 0.0);
        for (size_t i = 0; i < dim; ++i) {
            for (size_t j = 0; j < dim; ++j) centroid[j] += simplex[order[i]][j];
        }
        for (size_t j = 0; j < dim; ++j) centroid[j] /= static_cast<double>(dim);

        // Reflect
        for (size_t j = 0; j < dim; ++j) xr[j] = centroid[j] + 1.0 * (centroid[j] - simplex[worst][j]);
        const double fr = eval(xr);
        if (fr < fvals[second_worst] && fr >= fvals[best]) {
            simplex[worst] = xr;
            fvals[worst] = fr;
        } else if (fr < fvals[best]) {
            for (size_t j = 0; j < dim; ++j) xe[j] = centroid[j] + 2.0 * (xr[j] - centroid[j]);
            const double fe = eval(xe);
            if (fe < fr) { simplex[worst] = xe; fvals[worst] = fe; }
            else { simplex[worst] = xr; fvals[worst] = fr; }
        } else {
            for (size_t j = 0; j < dim; ++j) xc[j] = centroid[j] + 0.5 * (simplex[worst][j] - centroid[j]);
            const double fc = eval(xc);
            if (fc < fvals[worst]) {
                simplex[worst] = xc;
                fvals[worst] = fc;
            } else {
                for (size_t i = 1; i <= dim; ++i) {
                    const size_t idx = order[i];
                    for (size_t j = 0; j < dim; ++j) {
                        simplex[idx][j] = simplex[best][j] + 0.5 * (simplex[idx][j] - simplex[best][j]);
                    }
                    fvals[idx] = eval(simplex[idx]);
                }
            }
        }
        ++iter;
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return fvals[a] < fvals[b]; });
    return OptimizeResult{simplex[order.front()], fvals[order.front()], iter, converged};
}

namespace {

constexpr double kMinRelStep = 1e-14;

// Central-difference Jacobian. The step starts relative to the parameter (or to its starting value
// if it is 0) and is then checked against the response: a parameter that happens to be 0 or almost
// 0 gives no information about its own scale.
//  - Response lost in rounding: enlarge the step, but only keep the result if the difference
//    quotient is locally constant, so that a parameter without effect keeps its zero column.
//  - Response not finite, or large and visibly curved: shrink the step.
// r_scale is the typical size of the residual vector.
Eigen::MatrixXd numeric_jacobian(const std::function<Eigen::VectorXd(const Eigen::VectorXd&)>& residuals,
                                 const Eigen::VectorXd& x, const Eigen::VectorXd& x0,
                                 Eigen::Index rows, double r_scale) {
    constexpr double kRel = 6e-6;  // about eps^(1/3)
    Eigen::MatrixXd J(rows, x.size());
    Eigen::VectorXd xp = x;
    const auto difference = [&](Eigen::Index j, double h) -> Eigen::VectorXd {
        xp(j) = x(j) + h;
        const double up = xp(j);
        const Eigen::VectorXd hi = residuals(xp);
        xp(j) = x(j) - h;
        const double span = up - xp(j);
        const Eigen::VectorXd lo = residuals(xp);
        xp(j) = x(j);
        return (hi - lo) / span;
    };
    const auto agree = [](const Eigen::VectorXd& a, const Eigen::VectorXd& b) {
        return a.allFinite() && b.allFinite() && (a - b).stableNorm() <= 1e-3 * a.stableNorm();
    };
    for (Eigen::Index j = 0; j < x.size(); ++j) {
        const double typical = x(j) != 0.0 ? std::abs(x(j)) : (x0(j) != 0.0 ? std::abs(x0(j)) : 1.0);
        double h = kRel * typical;
        const double smallest = 16.0 * std::numeric_limits<double>::epsilon() * std::abs(x(j));
        Eigen::VectorXd d = difference(j, h);
        for (int attempt = 0; attempt < 100 && 0.1 * h > smallest; ++attempt) {
            if (d.allFinite() && d.stableNorm() * h <= 0.1 * r_scale) break;
            const Eigen::VectorXd closer = difference(j, 0.1 * h);
            if (agree(d, closer)) break;
            h *= 0.1;
            d = closer;
        }
        double response = d.stableNorm() * h;
        if (response < 1e-9 * r_scale) {
            double wide = h;
            for (int attempt = 0; attempt < 100; ++attempt) {
                wide *= response > 0.0 ? std::clamp(1e-6 * r_scale / response, 10.0, 1e3) : 1e3;
                const Eigen::VectorXd candidate = difference(j, wide);
                response = candidate.stableNorm() * wide;
                if (!std::isfinite(response)) break;
                if (response < 1e-7 * r_scale) continue;
                if (agree(candidate, difference(j, 0.1 * wide))) d = candidate;
                break;
            }
        }
        J.col(j) = d;
    }
    return J;
}

}  // namespace

OptimizeResult levenberg_marquardt(
    const std::function<Eigen::VectorXd(const Eigen::VectorXd&)>& residuals,
    const Eigen::VectorXd& x0,
    double tol,
    int max_iter) {
    const Eigen::Index p = x0.size();
    Eigen::VectorXd x = x0;
    Eigen::VectorXd r = residuals(x);
    double norm = r.stableNorm();
    const double start_norm = norm;  // the residual norm never increases
    OptimizeResult out;
    const auto finish = [&]() {
        out.x.assign(x.data(), x.data() + p);
        out.fval = norm * norm;
        return out;
    };
    const Eigen::Index n = r.size();
    if (p == 0 || n < p || !std::isfinite(norm)) return finish();

    double lambda = 1e-3;
    double growth = 2.0;
    Eigen::VectorXd scale = Eigen::VectorXd::Zero(p);
    while (true) {
        const Eigen::MatrixXd J = numeric_jacobian(residuals, x, x0, n, start_norm);
        if (!J.allFinite()) return finish();
        const Eigen::VectorXd col = J.colwise().stableNorm();

        // Undamped (Gauss-Newton) step from unit-norm columns: used for the convergence tests and
        // for the covariance. A column of zeros makes the problem rank deficient.
        Eigen::VectorXd unit = col;
        for (Eigen::Index j = 0; j < p; ++j) if (!(unit(j) > 0.0)) unit(j) = 1.0;
        Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr;
        qr.setThreshold(1e-9);  // differencing noise in J is of order 1e-10
        qr.compute(J * unit.cwiseInverse().asDiagonal());
        out.rank = static_cast<int>(qr.rank());
        out.cov_unscaled.resize(0, 0);
        const bool full_rank = out.rank == p;
        if (norm == 0.0) {
            out.converged = full_rank;
        } else if (full_rank) {
            const Eigen::VectorXd qtr = qr.householderQ().adjoint() * (r / norm);
            const Eigen::VectorXd step = -norm * qr.solve(r / norm).cwiseQuotient(unit);
            const bool orthogonal = qtr.head(p).norm() <= std::max(tol, 1e-7);
            const bool tiny_step = (step.array().abs() <= std::max(tol, kMinRelStep) * x.array().abs()).all();
            out.converged = orthogonal || tiny_step;
        }
        if (full_rank) {
            const Eigen::MatrixXd R_inv = qr.matrixR().topLeftCorner(p, p)
                                              .template triangularView<Eigen::Upper>()
                                              .solve(Eigen::MatrixXd::Identity(p, p));
            const Eigen::MatrixXd half =
                unit.cwiseInverse().asDiagonal() * (qr.colsPermutation() * R_inv);
            out.cov_unscaled = half * half.transpose();
        }
        if (out.converged || norm == 0.0 || out.iterations >= max_iter) return finish();

        // Damped steps until one reduces the sum of squares. Scales never shrink (More, 1978).
        for (Eigen::Index j = 0; j < p; ++j) scale(j) = std::max(scale(j), col(j));
        Eigen::VectorXd d = scale;
        for (Eigen::Index j = 0; j < p; ++j) if (!(d(j) > 0.0)) d(j) = 1.0;
        Eigen::MatrixXd A = Eigen::MatrixXd::Zero(n + p, p);
        A.topRows(n) = J * d.cwiseInverse().asDiagonal();
        Eigen::VectorXd b = Eigen::VectorXd::Zero(n + p);
        b.head(n) = -r / norm;
        bool accepted = false;
        while (!accepted) {
            if (out.iterations++ >= max_iter || lambda > 1e20) return finish();
            A.bottomRows(p) = std::sqrt(lambda) * Eigen::MatrixXd::Identity(p, p);
            const Eigen::VectorXd u = A.householderQr().solve(b);
            const Eigen::VectorXd x_new = x + norm * u.cwiseQuotient(d);
            if (x_new == x) return finish();
            const Eigen::VectorXd r_new = residuals(x_new);
            const double norm_new = r_new.stableNorm();
            const double ratio = norm_new / norm;
            const double actual = std::isfinite(norm_new) ? (1.0 - ratio) * (1.0 + ratio) : -1.0;
            const double predicted = (A.topRows(n) * u).squaredNorm() + 2.0 * lambda * u.squaredNorm();
            if (actual > 0.0) {
                const double rho = predicted > 0.0 ? actual / predicted : 1.0;
                lambda = std::max(lambda * std::max(1.0 / 3.0, 1.0 - std::pow(2.0 * rho - 1.0, 3.0)), 1e-15);
                growth = 2.0;
                x = x_new;
                r = r_new;
                norm = norm_new;
                accepted = true;
            } else {
                lambda *= growth;
                growth *= 2.0;
            }
        }
    }
}

}  // namespace st::math
