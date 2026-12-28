#include "st/math/optimize.hpp"

#include <algorithm>
#include <cmath>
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
    std::vector<std::vector<double>> simplex(dim + 1, x0);
    for (size_t i = 0; i < dim; ++i) {
        simplex[i + 1][i] += (std::abs(x0[i]) > 1e-6) ? std::abs(x0[i]) * initial_step : initial_step;
    }
    std::vector<double> fvals(dim + 1);
    for (size_t i = 0; i <= dim; ++i) fvals[i] = f(simplex[i]);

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

        if (std::abs(fvals[worst] - fvals[best]) <= tol * (1.0 + std::abs(fvals[best]))) {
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
        const double fr = f(xr);
        if (fr < fvals[second_worst] && fr >= fvals[best]) {
            simplex[worst] = xr;
            fvals[worst] = fr;
        } else if (fr < fvals[best]) {
            for (size_t j = 0; j < dim; ++j) xe[j] = centroid[j] + 2.0 * (xr[j] - centroid[j]);
            const double fe = f(xe);
            if (fe < fr) { simplex[worst] = xe; fvals[worst] = fe; }
            else { simplex[worst] = xr; fvals[worst] = fr; }
        } else {
            for (size_t j = 0; j < dim; ++j) xc[j] = centroid[j] + 0.5 * (simplex[worst][j] - centroid[j]);
            const double fc = f(xc);
            if (fc < fvals[worst]) {
                simplex[worst] = xc;
                fvals[worst] = fc;
            } else {
                for (size_t i = 1; i <= dim; ++i) {
                    const size_t idx = order[i];
                    for (size_t j = 0; j < dim; ++j) {
                        simplex[idx][j] = simplex[best][j] + 0.5 * (simplex[idx][j] - simplex[best][j]);
                    }
                    fvals[idx] = f(simplex[idx]);
                }
            }
        }
        ++iter;
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return fvals[a] < fvals[b]; });
    return OptimizeResult{simplex[order.front()], fvals[order.front()], iter, converged};
}

OptimizeResult levenberg_marquardt(
    const std::function<Eigen::VectorXd(const Eigen::VectorXd&)>& residuals,
    const Eigen::VectorXd& x0,
    double tol,
    int max_iter) {
    Eigen::VectorXd x = x0;
    const Eigen::Index p = x.size();
    Eigen::VectorXd r = residuals(x);
    double cost = r.squaredNorm();
    double lambda = 1e-3;
    int iter = 0;
    bool converged = false;

    while (iter < max_iter) {
        Eigen::MatrixXd J(r.size(), p);
        for (Eigen::Index j = 0; j < p; ++j) {
            const double h = 1e-6 * std::max(1.0, std::abs(x(j)));
            Eigen::VectorXd xp = x;
            xp(j) += h;
            J.col(j) = (residuals(xp) - r) / h;
        }
        Eigen::MatrixXd JtJ = J.transpose() * J;
        Eigen::VectorXd g = J.transpose() * r;
        if (g.lpNorm<Eigen::Infinity>() < tol) {
            converged = true;
            break;
        }
        Eigen::MatrixXd A = JtJ;
        for (Eigen::Index j = 0; j < p; ++j) A(j, j) += lambda * std::max(A(j, j), 1.0);
        Eigen::VectorXd step = A.ldlt().solve(-g);
        if (step.norm() <= tol * (1.0 + x.norm())) {
            converged = true;
            break;
        }
        Eigen::VectorXd x_new = x + step;
        Eigen::VectorXd r_new = residuals(x_new);
        const double cost_new = r_new.squaredNorm();
        if (cost_new < cost) {
            x = x_new;
            r = r_new;
            cost = cost_new;
            lambda = std::max(lambda * 0.3, 1e-12);
        } else {
            lambda = std::min(lambda * 5.0, 1e12);
        }
        ++iter;
    }

    OptimizeResult out;
    out.x.assign(x.data(), x.data() + x.size());
    out.fval = cost;
    out.iterations = iter;
    out.converged = converged;
    return out;
}

}  // namespace st::math
