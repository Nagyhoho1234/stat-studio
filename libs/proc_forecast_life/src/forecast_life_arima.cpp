// =============================================================================
//  forecast_life_arima.cpp — seasonal ARIMA by exact maximum likelihood
// =============================================================================

#include "forecast_life_arima.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>

namespace st::proc::fl_detail {
namespace {

constexpr int kMaxState = 110;      // limit for the dimension of the state vector
constexpr double kMaxTransformed = 6.0;  // tanh(6) = 0.99999

using Poly = std::vector<double>;  // coefficients of 1, B, B^2, ...

Poly multiply(const Poly& a, const Poly& b) {
    Poly out(a.size() + b.size() - 1, 0.0);
    for (size_t i = 0; i < a.size(); ++i) {
        for (size_t j = 0; j < b.size(); ++j) out[i + j] += a[i] * b[j];
    }
    return out;
}

// 1 - c1 B^step - c2 B^(2 step) - ...
Poly lag_poly(const double* c, int count, int step) {
    Poly out(static_cast<size_t>(count * step) + 1, 0.0);
    out[0] = 1.0;
    for (int i = 0; i < count; ++i) out[static_cast<size_t>((i + 1) * step)] = -c[i];
    return out;
}

Poly differencing_poly(const ArimaOrder& o) {
    const double one = 1.0;
    Poly out{1.0};
    for (int i = 0; i < o.d; ++i) out = multiply(out, lag_poly(&one, 1, 1));
    for (int i = 0; i < o.sd; ++i) out = multiply(out, lag_poly(&one, 1, o.season));
    return out;
}

std::vector<double> apply_differencing(const std::vector<double>& y, const Poly& delta) {
    std::vector<double> w;
    for (size_t t = delta.size() - 1; t < y.size(); ++t) {
        double v = 0.0;
        for (size_t k = 0; k < delta.size(); ++k) v += delta[k] * y[t - k];
        w.push_back(v);
    }
    return w;
}

// Partial autocorrelations -> coefficients of a stationary autoregression (Durbin-Levinson)
void from_partial(double* c, int count) {
    std::vector<double> prev;
    for (int k = 0; k < count; ++k) {
        prev.assign(c, c + k);
        for (int j = 0; j < k; ++j) c[j] = prev[static_cast<size_t>(j)] - c[k] * prev[static_cast<size_t>(k - 1 - j)];
    }
}

// The inverse; false when the coefficients are not stationary
bool to_partial(std::vector<double> c, std::vector<double>& partial) {
    partial = c;
    for (size_t k = c.size(); k-- > 0;) {
        const double r = c[k];
        partial[k] = r;
        if (!(std::abs(r) < 1.0)) return false;
        std::vector<double> prev(k);
        for (size_t j = 0; j < k; ++j) prev[j] = (c[j] + r * c[k - 1 - j]) / (1.0 - r * r);
        c = std::move(prev);
    }
    return true;
}

// State space form a(t+1) = T a(t) + R e, w(t) = a_0(t) (Harvey), T companion matrix of phi
struct Arma {
    Eigen::VectorXd phi, r;  // T(i, 0) = phi(i), T(i, i + 1) = 1
    bool has_ar{false};

    Arma(const ArimaOrder& o, const std::vector<double>& coef) {
        const double* c = coef.data();
        const Poly ar = multiply(lag_poly(c, o.p, 1), lag_poly(c + o.p, o.sp, o.season));
        const Poly ma = multiply(lag_poly(c + o.p + o.sp, o.q, 1), lag_poly(c + o.p + o.sp + o.q, o.sq, o.season));
        const auto m = static_cast<Eigen::Index>(std::max(ar.size() - 1, ma.size()));
        phi = Eigen::VectorXd::Zero(m);
        r = Eigen::VectorXd::Zero(m);
        for (size_t i = 1; i < ar.size(); ++i) phi(static_cast<Eigen::Index>(i) - 1) = -ar[i];
        for (size_t i = 0; i < ma.size(); ++i) r(static_cast<Eigen::Index>(i)) = ma[i];
        has_ar = o.p + o.sp > 0;
    }

    // Covariance of the state of the stationary process: V = T V T' + R R'
    [[nodiscard]] Eigen::MatrixXd stationary_cov() const {
        const Eigen::Index m = r.size();
        Eigen::MatrixXd v = r * r.transpose();
        if (!has_ar) {
            for (Eigen::Index i = m - 1; i-- > 0;) {
                for (Eigen::Index j = m - 1; j-- > 0;) v(i, j) += v(i + 1, j + 1);
            }
            return v;
        }
        Eigen::MatrixXd a = Eigen::MatrixXd::Zero(m, m);
        a.col(0) = phi;
        for (Eigen::Index i = 0; i + 1 < m; ++i) a(i, i + 1) = 1.0;
        for (int it = 0; it < 60; ++it) {  // each pass doubles the number of summed terms
            const Eigen::MatrixXd add = a * v * a.transpose();
            v += add;
            if (!(add.cwiseAbs().maxCoeff() > 1e-15 * v.cwiseAbs().maxCoeff())) break;
            a = (a * a).eval();
        }
        return v;
    }
};

struct FilterResult {
    std::vector<double> innovation, variance;  // variances in units of sigma^2
    double sum_log_f{0.0};
    double mean{0.0}, mean_information{0.0};   // of the mean, in units of 1 / sigma^2
    double ss{0.0};
    Eigen::VectorXd state;                     // one step past the end
    Eigen::MatrixXd cov;
};

// Kalman filter. `fixed_mean` == nullptr: the mean is replaced by its generalised least squares
// estimate when the model has one, and is zero otherwise.
FilterResult run_filter(const Arma& m, const std::vector<double>& w, bool with_mean, const double* fixed_mean) {
    const Eigen::Index k = m.r.size();
    const size_t n = w.size();
    FilterResult out;
    out.innovation.resize(n);
    out.variance.resize(n);
    std::vector<double> ones_innovation(n, 0.0);
    // Column 0 follows the data, column 1 a series of ones
    Eigen::MatrixXd a = Eigen::MatrixXd::Zero(k, 2);
    Eigen::MatrixXd p = m.stationary_cov();
    Eigen::VectorXd gain(k);
    const Eigen::MatrixXd rr = m.r * m.r.transpose();
    bool steady = false;
    double s11 = 0.0, s01 = 0.0;
    for (size_t t = 0; t < n; ++t) {
        const double f = steady ? 1.0 : p(0, 0);
        const double v0 = w[t] - a(0, 0), v1 = 1.0 - a(0, 1);
        out.innovation[t] = v0;
        ones_innovation[t] = v1;
        out.variance[t] = f;
        out.sum_log_f += std::log(f);
        s01 += v0 * v1 / f;
        s11 += v1 * v1 / f;
        gain = steady ? m.r : Eigen::VectorXd(p.col(0) / f);
        // The updated state has no uncertainty in its first element, so T P T' only shifts P
        for (Eigen::Index i = 0; i < k; ++i) {
            const bool last = i + 1 == k;
            a(i, 0) = m.phi(i) * w[t] + (last ? 0.0 : a(i + 1, 0) + gain(i + 1) * v0);
            a(i, 1) = m.phi(i) + (last ? 0.0 : a(i + 1, 1) + gain(i + 1) * v1);
        }
        if (!steady) {
            Eigen::MatrixXd next = rr;
            if (k > 1) {
                const auto g = gain.tail(k - 1);
                const Eigen::MatrixXd rest = p.bottomRightCorner(k - 1, k - 1) - f * g * g.transpose();
                next.topLeftCorner(k - 1, k - 1) += rest;
                steady = rest.cwiseAbs().maxCoeff() < 1e-15;
            } else {
                steady = true;
            }
            p = std::move(next);
        }
    }
    out.mean_information = s11;
    if (fixed_mean) out.mean = *fixed_mean;
    else if (with_mean) out.mean = s01 / s11;
    for (size_t t = 0; t < n; ++t) {
        out.innovation[t] -= out.mean * ones_innovation[t];
        out.ss += out.innovation[t] * out.innovation[t] / out.variance[t];
    }
    out.state = a.col(0) - out.mean * a.col(1);
    out.cov = steady ? rr : p;
    return out;
}

// Log-likelihood with sigma^2 at its maximum
double log_likelihood(const FilterResult& f) {
    const double n = static_cast<double>(f.innovation.size());
    if (!(f.ss > 0.0) || !std::isfinite(f.ss) || !std::isfinite(f.sum_log_f)) return -std::numeric_limits<double>::infinity();
    return -0.5 * n * (std::log(2.0 * std::numbers::pi * f.ss / n) + 1.0) - 0.5 * f.sum_log_f;
}

// Unrestricted numbers -> coefficients inside the stationary and invertible region
std::vector<double> to_coef(const ArimaOrder& o, const Eigen::VectorXd& x) {
    std::vector<double> c(static_cast<size_t>(o.n_arma()));
    for (size_t i = 0; i < c.size(); ++i) c[i] = std::tanh(x(static_cast<Eigen::Index>(i)));
    double* at = c.data();
    for (int count : {o.p, o.sp, o.q, o.sq}) {
        from_partial(at, count);
        at += count;
    }
    return c;
}

struct Optimum {
    Eigen::VectorXd x;
    double value{std::numeric_limits<double>::infinity()};
    int iterations{0};
    bool converged{false};
};

// BFGS with central difference gradients; every coordinate stays within +-kMaxTransformed
template <typename Fn>
Optimum minimise(const Fn& f, Eigen::VectorXd x, const st::core::JobContext& job) {
    const Eigen::Index k = x.size();
    const auto gradient = [&](const Eigen::VectorXd& at) {
        Eigen::VectorXd g(k);
        for (Eigen::Index i = 0; i < k; ++i) {
            constexpr double h = 1e-5;
            Eigen::VectorXd hi = at, lo = at;
            hi(i) += h;
            lo(i) -= h;
            g(i) = (f(hi) - f(lo)) / (2.0 * h);
            if ((at(i) >= kMaxTransformed && g(i) < 0.0) || (at(i) <= -kMaxTransformed && g(i) > 0.0)) g(i) = 0.0;
        }
        return g;
    };
    Optimum out;
    out.x = x;
    out.value = f(x);
    if (k == 0) {
        out.converged = true;
        return out;
    }
    if (!std::isfinite(out.value)) return out;
    Eigen::MatrixXd h_inv = Eigen::MatrixXd::Identity(k, k);
    Eigen::VectorXd g = gradient(x);
    for (out.iterations = 0; out.iterations < 200; ++out.iterations) {
        job.throw_if_cancelled();
        if (!g.allFinite()) return out;
        if (g.cwiseAbs().maxCoeff() < 1e-8) {
            out.converged = true;
            return out;
        }
        Eigen::VectorXd dir = -h_inv * g;
        if (!(dir.dot(g) < 0.0)) {
            h_inv.setIdentity();
            dir = -g;
        }
        if (const double len = dir.cwiseAbs().maxCoeff(); len > 1.0) dir /= len;
        double step = 1.0, value = out.value;
        Eigen::VectorXd next = out.x;
        bool moved = false;
        for (int cut = 0; cut < 40; ++cut, step *= 0.5) {
            next = (out.x + step * dir).cwiseMax(-kMaxTransformed).cwiseMin(kMaxTransformed);
            value = f(next);
            if (value < out.value + 1e-4 * g.dot(next - out.x)) {
                moved = true;
                break;
            }
        }
        if (!moved) {
            // No descent beyond rounding error: this is the minimum when the slope is flat
            out.converged = g.cwiseAbs().maxCoeff() < 1e-5;
            return out;
        }
        const Eigen::VectorXd s = next - out.x;
        out.x = next;
        out.value = value;
        const Eigen::VectorXd g_next = gradient(next);
        const Eigen::VectorXd dg = g_next - g;
        g = g_next;
        if (const double sy = s.dot(dg); sy > 1e-14) {
            const Eigen::VectorXd hy = h_inv * dg;
            h_inv += (sy + dg.dot(hy)) / (sy * sy) * s * s.transpose() - (hy * s.transpose() + s * hy.transpose()) / sy;
        }
    }
    return out;
}

// KPSS statistic for a constant level, Bartlett weights with 4 (n/100)^(1/4) lags
double kpss_level(const std::vector<double>& x) {
    const double n = static_cast<double>(x.size());
    const double mean = std::accumulate(x.begin(), x.end(), 0.0) / n;
    const auto lags = static_cast<size_t>(4.0 * std::pow(n / 100.0, 0.25));
    double cum = 0.0, eta = 0.0;
    for (double v : x) {
        cum += v - mean;
        eta += cum * cum;
    }
    double s2 = 0.0;
    for (size_t l = 0; l <= lags && l < x.size(); ++l) {
        double c = 0.0;
        for (size_t t = l; t < x.size(); ++t) c += (x[t] - mean) * (x[t - l] - mean);
        s2 += (l == 0 ? 1.0 : 2.0 * (1.0 - static_cast<double>(l) / (static_cast<double>(lags) + 1.0))) * c;
    }
    return s2 > 0.0 ? eta / (n * n) / (s2 / n) : 0.0;
}

double variance_of(const std::vector<double>& v) {
    std::vector<double> clean;
    std::copy_if(v.begin(), v.end(), std::back_inserter(clean), [](double x) { return std::isfinite(x); });
    return st::math::compute_summary_stats(clean).variance;
}

}  // namespace

std::string ArimaOrder::label() const {
    const auto triple = [](int a, int b, int c) {
        return "(" + std::to_string(a) + "," + std::to_string(b) + "," + std::to_string(c) + ")";
    };
    std::string s = "ARIMA" + triple(p, d, q);
    if (sp + sd + sq > 0) s += "x" + triple(sp, sd, sq) + std::to_string(season);
    return s + (constant ? " with constant" : "");
}

st::core::Result<ArimaFit> fit_arima(const std::vector<double>& y, const ArimaOrder& order,
                                     const st::core::JobContext& job, bool thorough, bool std_errors) {
    const int state = std::max(order.p + order.season * order.sp, order.q + order.season * order.sq + 1);
    if (state > kMaxState) {
        return invalid_arg("Seasonal ARIMA terms are not available for a season length of " + std::to_string(order.season) +
                           "; use seasonal differencing only, or Holt-Winters");
    }
    const int n_used = static_cast<int>(y.size()) - order.n_lost();
    if (n_used < order.n_coef() + 3) {
        return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                    order.label() + " needs at least " + std::to_string(order.n_lost() + order.n_coef() + 3) +
                                        " observations for estimation");
    }
    std::vector<double> w = apply_differencing(y, differencing_poly(order));
    const auto [mn, mx] = std::minmax_element(w.begin(), w.end());
    const double y_size = std::abs(*std::max_element(y.begin(), y.end(), [](double a, double b) { return std::abs(a) < std::abs(b); }));
    if ((order.constant ? *mx - *mn : std::max(std::abs(*mn), std::abs(*mx))) <= 1e-12 * y_size) {
        return invalid_arg(order.label() + " cannot be estimated: the differenced series has no variation");
    }
    // Work in units of the standard deviation about the origin of the model
    double centre = 0.0;
    if (order.constant) centre = std::accumulate(w.begin(), w.end(), 0.0) / static_cast<double>(w.size());
    double scale = 0.0;
    for (double& v : w) {
        v -= centre;
        scale += v * v;
    }
    scale = std::sqrt(scale / static_cast<double>(w.size()));
    for (double& v : w) v /= scale;

    const double n = static_cast<double>(n_used);
    const auto objective = [&](const Eigen::VectorXd& x) {
        const double ll = log_likelihood(run_filter(Arma(order, to_coef(order, x)), w, order.constant, nullptr));
        return -ll / n;
    };
    const Eigen::Index k = order.n_arma();
    Optimum best = minimise(objective, Eigen::VectorXd::Constant(k, 0.1), job);
    if (thorough && k > 0) {
        // The likelihood of mixed models can have several maxima
        const Eigen::Index n_ar = order.p + order.sp;
        for (const auto& [ar, ma] : {std::pair{0.7, 0.3}, {-0.4, 0.4}, {0.3, 1.0}, {1.2, -0.4}}) {
            Eigen::VectorXd start = Eigen::VectorXd::Constant(k, ma);
            start.head(n_ar).setConstant(ar);
            Optimum other = minimise(objective, start, job);
            if (other.value < best.value - 1e-10 || (!best.converged && other.converged && other.value <= best.value + 1e-10)) {
                best = std::move(other);
            }
        }
    }
    if (!std::isfinite(best.value)) return invalid_arg(order.label() + " could not be estimated for these data");

    ArimaFit fit;
    fit.order = order;
    fit.coef = to_coef(order, best.x);
    fit.iterations = best.iterations;
    fit.converged = best.converged;
    fit.at_boundary = k > 0 && best.x.cwiseAbs().maxCoeff() > 0.999 * std::atanh(0.9999);
    fit.n_used = n_used;
    const FilterResult run = run_filter(Arma(order, fit.coef), w, order.constant, nullptr);
    fit.sigma2_ml = run.ss / n * scale * scale;
    const double df = n - order.n_coef();
    fit.sigma2 = run.ss / df * scale * scale;
    fit.log_lik = log_likelihood(run) - n * std::log(scale);
    const double n_par = order.n_coef() + 1.0;
    fit.aic = -2.0 * fit.log_lik + 2.0 * n_par;
    fit.aicc = n - n_par - 1.0 > 0.0 ? fit.aic + 2.0 * n_par * (n_par + 1.0) / (n - n_par - 1.0) : std::numeric_limits<double>::infinity();
    fit.bic = -2.0 * fit.log_lik + n_par * std::log(n);
    fit.std_error.assign(fit.coef.size(), kNaN);
    if (order.constant) {
        fit.mean = centre + scale * run.mean;
        double at_one = 1.0;
        for (const auto& [from, count] : {std::pair{0, order.p}, std::pair{order.p, order.sp}}) {
            double s = 1.0;
            for (int i = 0; i < count; ++i) s -= fit.coef[static_cast<size_t>(from + i)];
            at_one *= s;
        }
        fit.constant = fit.mean * at_one;
    }

    // Observed information of (coefficients, mean); sigma^2 is profiled out, which leaves the
    // covariance of the other parameters unchanged.
    if (std_errors && !fit.at_boundary && order.n_coef() > 0) {
        const Eigen::Index m = order.n_coef();
        Eigen::VectorXd at(m), h(m);
        for (Eigen::Index i = 0; i < k; ++i) {
            at(i) = fit.coef[static_cast<size_t>(i)];
            h(i) = 1e-4;
        }
        if (order.constant) {
            at(k) = run.mean;
            h(k) = 1e-2 * std::sqrt(run.ss / n / run.mean_information);
        }
        const auto ll_at = [&](const Eigen::VectorXd& v) {
            const std::vector<double> c(v.data(), v.data() + k);
            // Outside the region the likelihood does not exist
            auto it = c.begin();
            for (int count : {order.p, order.sp, order.q, order.sq}) {
                std::vector<double> partial;
                if (!to_partial({it, it + count}, partial)) return kNaN;
                it += count;
            }
            const double mu = order.constant ? v(k) : 0.0;
            return log_likelihood(run_filter(Arma(order, c), w, order.constant, &mu));
        };
        const double centre_ll = ll_at(at);
        Eigen::MatrixXd info(m, m);
        for (Eigen::Index i = 0; i < m; ++i) {
            job.throw_if_cancelled();
            for (Eigen::Index j = 0; j <= i; ++j) {
                const auto shifted = [&](double si, double sj) {
                    Eigen::VectorXd v = at;
                    v(i) += si * h(i);
                    v(j) += sj * h(j);
                    return ll_at(v);
                };
                const double second = i == j
                    ? (shifted(1, 0) - 2.0 * centre_ll + shifted(-1, 0)) / (h(i) * h(i))
                    : (shifted(1, 1) - shifted(1, -1) - shifted(-1, 1) + shifted(-1, -1)) / (4.0 * h(i) * h(j));
                info(i, j) = info(j, i) = -second;
            }
        }
        if (info.allFinite()) {
            const Eigen::LDLT<Eigen::MatrixXd> ldlt(info);
            if (ldlt.isPositive() && ldlt.vectorD().minCoeff() > 0.0) {
                const Eigen::VectorXd var = ldlt.solve(Eigen::MatrixXd::Identity(m, m)).diagonal();
                for (Eigen::Index i = 0; i < k; ++i) fit.std_error[static_cast<size_t>(i)] = std::sqrt(var(i));
                if (order.constant) fit.mean_se = scale * std::sqrt(var(k));
            }
        }
    }
    return fit;
}

ArimaForecast forecast_arima(const ArimaFit& fit, const std::vector<double>& y, int horizon) {
    const Poly delta = differencing_poly(fit.order);
    const std::vector<double> w = apply_differencing(y, delta);
    const Arma model(fit.order, fit.coef);
    const FilterResult run = run_filter(model, w, false, &fit.mean);
    ArimaForecast out;
    out.fitted.assign(y.size(), kNaN);
    const size_t lost = y.size() - w.size();
    for (size_t t = 0; t < w.size(); ++t) out.fitted[t + lost] = y[t + lost] - run.innovation[t];

    const Eigen::Index k = model.r.size();
    const auto hz = static_cast<size_t>(horizon);
    const auto advance = [&](Eigen::VectorXd& z) {  // row vector z T
        const double first = z.dot(model.phi);
        for (Eigen::Index i = k - 1; i > 0; --i) z(i) = z(i - 1);
        z(0) = first;
    };
    // Weight of the state one step past the end in the value h steps ahead, for the differenced
    // series and summed up for the series itself: x(h) = z(h) - delta_1 x(h-1) - ...
    std::vector<Eigen::VectorXd> x;
    std::vector<double> psi, path = y;
    Eigen::VectorXd z = Eigen::VectorXd::Unit(k, 0);
    double later_shocks = 0.0;
    for (size_t h = 0; h < hz; ++h) {
        Eigen::VectorXd xh = z;
        double value = z.dot(run.state) + fit.mean;
        for (size_t j = 1; j < delta.size(); ++j) {
            value -= delta[j] * path[path.size() - j];
            if (j <= h) xh -= delta[j] * x[h - j];
        }
        path.push_back(value);
        out.forecast.push_back(value);
        out.std_error.push_back(std::sqrt(fit.sigma2 * (xh.dot(run.cov * xh) + later_shocks)));
        psi.push_back(xh.dot(model.r));  // effect of a shock h steps earlier
        later_shocks += psi.back() * psi.back();
        x.push_back(std::move(xh));
        advance(z);
    }
    return out;
}

st::core::Result<ArimaSelection> select_arima(const std::vector<double>& y, const ArimaLimits& lim,
                                              const st::core::JobContext& job) {
    ArimaSelection out;
    ArimaOrder base;
    base.season = std::max(1, lim.season);
    const auto s = static_cast<size_t>(base.season);
    double strength = 0.0;
    if (base.season > 1 && y.size() >= 3 * s) {
        const auto dec = st::math::seasonal_decompose(y, base.season, false);
        std::vector<double> both(y.size(), kNaN), rest(y.size(), kNaN);
        for (size_t i = 0; i < y.size(); ++i) {
            rest[i] = std::isfinite(dec.trend[i]) ? y[i] - dec.trend[i] - dec.seasonal[i] : kNaN;
            both[i] = rest[i] + dec.seasonal[i];
        }
        const double v = variance_of(both);
        strength = v > 0.0 ? std::max(0.0, 1.0 - variance_of(rest) / v) : 0.0;
        base.sd = strength > 0.64 ? 1 : 0;
    }
    constexpr double kKpss5 = 0.463;  // 5 % critical value, Kwiatkowski et al. (1992), table 1
    std::vector<double> kpss;
    for (base.d = 0; base.d < 2; ++base.d) {
        const auto w = apply_differencing(y, differencing_poly(base));
        if (w.size() < 8) break;
        kpss.push_back(kpss_level(w));
        if (kpss.back() <= kKpss5) break;
    }
    out.differencing_note = "Differencing: d = " + std::to_string(base.d) + " from KPSS level tests at 5% (statistic";
    for (double v : kpss) out.differencing_note += " " + fmt_num(v, 3);
    out.differencing_note += ")";
    if (base.season > 1) {
        out.differencing_note += ", D = " + std::to_string(base.sd) + " because the strength of the seasonal pattern is " +
                                 fmt_num(strength, 3) + (base.sd ? " (above 0.64)" : " (not above 0.64)");
    }
    out.differencing_note += ".";

    const int max_sp = base.season > 1 ? lim.max_sp : 0, max_sq = base.season > 1 ? lim.max_sq : 0;
    const auto score = [&](const ArimaCandidate& c) { return lim.criterion == "bic" ? c.bic : (lim.criterion == "aicc" ? c.aicc : c.aic); };
    // A constant after two differences would be a quadratic trend, so it is only tried up to one
    const int max_const = base.d + base.sd < 2 ? 1 : 0;
    std::string last_error;
    for (int c = 0; c <= max_const; ++c) {
        for (int p = 0; p <= lim.max_p; ++p) {
            for (int q = 0; q <= lim.max_q; ++q) {
                for (int sp = 0; sp <= max_sp; ++sp) {
                    for (int sq = 0; sq <= max_sq; ++sq) {
                        job.throw_if_cancelled();
                        ArimaOrder o = base;
                        o.p = p;
                        o.q = q;
                        o.sp = sp;
                        o.sq = sq;
                        o.constant = c != 0;
                        const auto fit = fit_arima(y, o, job, false, false);
                        if (!fit || fit->at_boundary || !std::isfinite(fit->aic)) {
                            ++out.n_failed;
                            if (!fit) last_error = fit.error().message;
                            continue;
                        }
                        out.candidates.push_back({o, fit->log_lik, fit->aic, fit->aicc, fit->bic});
                    }
                }
            }
        }
    }
    if (out.candidates.empty()) {
        return invalid_arg("No ARIMA model could be fitted" + (last_error.empty() ? std::string(".") : ": " + last_error));
    }
    std::stable_sort(out.candidates.begin(), out.candidates.end(),
                     [&](const auto& a, const auto& b) { return score(a) < score(b); });
    out.best = out.candidates.front().order;
    return out;
}

}  // namespace st::proc::fl_detail
