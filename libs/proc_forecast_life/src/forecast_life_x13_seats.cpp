// =============================================================================
//  forecast_life_x13_seats.cpp — SEATS step of X-13ARIMA-SEATS: canonical decomposition of the
//  ARIMA model into trend-cycle, seasonal, transitory and irregular components, and their minimum
//  mean squared error estimates.
//
//  Allocation of the roots and the defaults (rmod 0.5, epsphi 2 degrees, xl 0.99): sigsub.f (F1RST),
//  sigex.f and ansub9.f of the Census program, see forecast_life_x13.hpp. The estimates come from
//  the two-sided filter in the form of Burman (1980), J. R. Statist. Soc. A 143, 321-337, which is
//  exact for a finite series extended with the forecasts and backcasts of the model.
// =============================================================================

#include "forecast_life_x13.hpp"

#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <Eigen/QR>

#include <algorithm>
#include <cmath>
#include <complex>
#include <format>
#include <numbers>
#include <numeric>

namespace st::proc::fl_detail::x13 {

namespace {

constexpr double kTrendModulus = 0.5;      // rmod
constexpr double kSeasonalModulus = 0.9;   // when no other seasonal root exists
constexpr double kFrequencyWindow = 2.0;   // epsphi, degrees
constexpr double kLargestMa = 0.99;        // xl

// Symmetric function c0 + sum c_k (B^k + F^k), stored as c0, c1, ...
using Sym = std::vector<double>;

double at(const Sym& s, int k) {
    k = std::abs(k);
    return k < static_cast<int>(s.size()) ? s[static_cast<size_t>(k)] : 0.0;
}

int degree(const std::vector<double>& p) { return static_cast<int>(p.size()) - 1; }

Sym squared(const Poly& p) {  // p(B) p(F)
    Sym out(p.size(), 0.0);
    for (int k = 0; k <= degree(p); ++k) {
        for (int i = 0; i + k <= degree(p); ++i) out[static_cast<size_t>(k)] += p[static_cast<size_t>(i)] * p[static_cast<size_t>(i + k)];
    }
    return out;
}

Sym times(const Sym& a, const Sym& b) {
    const int na = degree(a), nb = degree(b);
    Sym out(static_cast<size_t>(na + nb + 1), 0.0);
    for (int k = 0; k <= na + nb; ++k) {
        for (int i = -na; i <= na; ++i) out[static_cast<size_t>(k)] += at(a, i) * at(b, k - i);
    }
    return out;
}

Sym plus(const Sym& a, const Sym& b, double factor = 1.0) {
    Sym out(std::max(a.size(), b.size()), 0.0);
    for (size_t k = 0; k < out.size(); ++k) out[k] = at(a, static_cast<int>(k)) + factor * at(b, static_cast<int>(k));
    return out;
}

double spectrum(const Sym& s, double w) {
    double sum = s[0];
    for (size_t k = 1; k < s.size(); ++k) sum += 2.0 * s[k] * std::cos(static_cast<double>(k) * w);
    return sum;
}

double absolute_sum(const Sym& s) {
    double sum = 0.0;
    for (double v : s) sum += std::abs(v);
    return sum;
}

// Smallest value over the frequencies 0 to pi of num / den.
double spectrum_minimum(const Sym& num, const Sym& den) {
    const double floor = 1e-13 * absolute_sum(den);
    const auto f = [&](double w) {
        const double d = spectrum(den, w);
        return d > floor ? spectrum(num, w) / d : 1e300;
    };
    constexpr int kGrid = 1440;
    std::vector<double> value(kGrid + 1);
    for (int i = 0; i <= kGrid; ++i) value[static_cast<size_t>(i)] = f(std::numbers::pi * i / kGrid);
    double best = *std::min_element(value.begin(), value.end());
    for (int i = 0; i <= kGrid; ++i) {
        const double v = value[static_cast<size_t>(i)];
        const bool left = i == 0 || v <= value[static_cast<size_t>(i - 1)];
        const bool right = i == kGrid || v <= value[static_cast<size_t>(i + 1)];
        if (!left || !right || v >= 1e300) continue;
        double a = std::numbers::pi * std::max(i - 1, 0) / kGrid, b = std::numbers::pi * std::min(i + 1, kGrid) / kGrid;
        const double g = std::numbers::phi - 1.0;
        double c = b - g * (b - a), d = a + g * (b - a), fc = f(c), fd = f(d);
        for (int it = 0; it < 60; ++it) {
            if (fc < fd) {
                b = d;
                d = c;
                fd = fc;
                c = b - g * (b - a);
                fc = f(c);
            } else {
                a = c;
                c = d;
                fc = fd;
                d = a + g * (b - a);
                fd = f(d);
            }
        }
        best = std::min({best, fc, fd});
    }
    return best;
}

std::vector<std::complex<double>> eigen_roots(const std::vector<double>& monic_tail) {
    // of x^k = c1 x^(k-1) + ... + ck
    const int k = static_cast<int>(monic_tail.size());
    std::vector<std::complex<double>> out;
    if (k == 0) return out;
    Eigen::MatrixXd c = Eigen::MatrixXd::Zero(k, k);
    for (int i = 0; i < k; ++i) c(0, i) = monic_tail[static_cast<size_t>(i)];
    for (int i = 1; i < k; ++i) c(i, i - 1) = 1.0;
    const Eigen::EigenSolver<Eigen::MatrixXd> es(c, false);
    for (int i = 0; i < k; ++i) out.push_back(es.eigenvalues()(i));
    return out;
}

// Moving average polynomial and innovation variance with the given autocovariances (spectrum >= 0).
struct Factored {
    Poly ma{1.0};
    double variance{0.0};
};

Factored factor(Sym s) {
    Factored out;
    const double size = absolute_sum(s);
    while (s.size() > 1 && std::abs(s.back()) <= 1e-13 * size) s.pop_back();
    const int q = degree(s);
    if (q == 0) {
        out.variance = std::max(s[0], 0.0);
        return out;
    }
    // Polynomial in x = B + F: B^k + F^k = x (B^(k-1) + F^(k-1)) - (B^(k-2) + F^(k-2)).
    std::vector<double> p(static_cast<size_t>(q + 1), 0.0);
    std::vector<double> prev{2.0}, cur{0.0, 1.0};
    p[0] = s[0];
    for (int k = 1; k <= q; ++k) {
        for (size_t i = 0; i < cur.size(); ++i) p[i] += s[static_cast<size_t>(k)] * cur[i];
        std::vector<double> next(cur.size() + 1, 0.0);
        for (size_t i = 0; i < cur.size(); ++i) next[i + 1] += cur[i];
        for (size_t i = 0; i < prev.size(); ++i) next[i] -= prev[i];
        prev = std::move(cur);
        cur = std::move(next);
    }
    std::vector<double> tail;
    for (int i = q - 1; i >= 0; --i) tail.push_back(-p[static_cast<size_t>(i)] / p[static_cast<size_t>(q)]);
    const std::vector<std::complex<double>> x = eigen_roots(tail);
    std::vector<double> on_circle;  // real x between -2 and 2: double roots of a spectrum that touches zero
    Poly ma{1.0};
    const auto conjugate_pair = [&](std::complex<double> z) { ma = multiply(ma, {1.0, -2.0 * z.real(), std::norm(z)}); };
    for (const auto& v : x) {
        if (std::abs(v.imag()) <= 1e-14 * std::abs(v)) {
            const double r = v.real();
            if (std::abs(r) < 2.0) {
                on_circle.push_back(r);
            } else {
                const double z = r > 0.0 ? 0.5 * (r - std::sqrt(r * r - 4.0)) : 0.5 * (r + std::sqrt(r * r - 4.0));
                ma = multiply(ma, {1.0, -z});
            }
        } else if (v.imag() > 0.0) {
            const std::complex<double> h = std::sqrt(v * v - 4.0);
            std::complex<double> z = 0.5 * (v - h);
            if (std::abs(z) > 1.0) z = 0.5 * (v + h);
            conjugate_pair(z);
        }
    }
    std::sort(on_circle.begin(), on_circle.end());
    if (on_circle.size() % 2 == 1) {  // the odd one is a zero at frequency 0 or pi, displaced by rounding
        const bool low = on_circle.front() + 2.0 < 2.0 - on_circle.back();
        ma = multiply(ma, {1.0, low ? 1.0 : -1.0});
        on_circle.erase(low ? on_circle.begin() : on_circle.end() - 1);
    }
    for (size_t i = 0; i + 1 < on_circle.size(); i += 2) {
        ma = multiply(ma, {1.0, -0.5 * (on_circle[i] + on_circle[i + 1]), 1.0});
    }
    out.ma = ma;
    out.variance = s[0] / squared(ma)[0];
    return out;
}

// ---- Estimates ---------------------------------------------------------------------------------

// Applies numerator(B, F) / (ma(B) ma(F)) to x, whose first and last ends obey ar(B) x = constant.
// Returns the values for the positions first .. first + n - 1.
class TwoSidedFilter {
public:
    TwoSidedFilter(const Poly& ar, const Poly& ma, const std::vector<double>& x, int n_back, int n)
        : ar_(ar), ma_(ma), x_(x), n_back_(n_back), n_(n), p_(degree(ar)), q_(degree(ma)) {
        Eigen::MatrixXd a = Eigen::MatrixXd::Zero(p_ + q_, p_ + q_);
        for (int i = 0; i < q_; ++i) {
            for (int k = 0; k <= p_; ++k) a(i, i + p_ - k) = ar_[static_cast<size_t>(k)];
        }
        for (int i = 0; i < p_; ++i) {
            for (int k = 0; k <= q_; ++k) a(q_ + i, i + k) = ma_[static_cast<size_t>(k)];
        }
        ends_ = a.fullPivLu();
    }

    std::vector<double> apply(const Sym& numerator) const {
        const int r = std::max(degree(numerator), q_);
        Eigen::MatrixXd a = Eigen::MatrixXd::Zero(r + 1, r + 1);  // g(B) ma(F) + g(F) ma(B) = numerator
        Eigen::VectorXd b(r + 1);
        for (int k = 0; k <= r; ++k) {
            b(k) = at(numerator, k);
            for (int j = 0; j <= q_; ++j) {
                const double c = ma_[static_cast<size_t>(j)];
                if (j + k <= r) a(k, j + k) += c;
                if (j - k >= 0) a(k, j - k) += c;
            }
        }
        const Eigen::VectorXd g = a.fullPivLu().solve(b);
        std::vector<double> reversed(x_.rbegin(), x_.rend());
        const int n_ahead = static_cast<int>(x_.size()) - n_back_ - n_;
        const std::vector<double> ahead = one_side(g, x_, n_back_, n_ahead);
        const std::vector<double> behind = one_side(g, reversed, n_ahead, n_back_);
        std::vector<double> out(static_cast<size_t>(n_));
        for (int t = 0; t < n_; ++t) out[static_cast<size_t>(t)] = ahead[static_cast<size_t>(t)] + behind[static_cast<size_t>(n_ - 1 - t)];
        return out;
    }

private:
    // g(F) / ma(F) x for the n values that start at x[first].
    std::vector<double> one_side(const Eigen::VectorXd& g, const std::vector<double>& x, int first, int beyond) const {
        const int r = static_cast<int>(g.size()) - 1;
        const auto value = [&](int t) { return x[static_cast<size_t>(first + t)]; };
        const auto numerator = [&](int t) {
            double sum = 0.0;
            for (int j = 0; j <= r; ++j) sum += g(j) * value(t + j);
            return sum;
        };
        const int start = n_ + beyond - r;  // the first position from which all values obey the equation of the ends
        double constant = 0.0;
        for (int k = 0; k <= p_; ++k) constant += ar_[static_cast<size_t>(k)] * value(start - k);
        if (constant != 0.0) constant *= g.sum() / std::accumulate(ma_.begin(), ma_.end(), 0.0);
        Eigen::VectorXd b(p_ + q_);
        for (int i = 0; i < q_; ++i) b(i) = constant;
        for (int i = 0; i < p_; ++i) b(q_ + i) = numerator(start - p_ + i);
        std::vector<double> y(static_cast<size_t>(start + q_), 0.0);
        if (p_ + q_ > 0) {
            const Eigen::VectorXd end = ends_.solve(b);
            for (int i = 0; i < p_ + q_; ++i) y[static_cast<size_t>(start - p_ + i)] = end(i);
        }
        for (int t = start - p_ - 1; t >= 0; --t) {
            double v = numerator(t);
            for (int k = 1; k <= q_; ++k) v -= ma_[static_cast<size_t>(k)] * y[static_cast<size_t>(t + k)];
            y[static_cast<size_t>(t)] = v;
        }
        return y;
    }

    const Poly& ar_;
    const Poly& ma_;
    const std::vector<double>& x_;
    int n_back_, n_, p_, q_;
    Eigen::FullPivLU<Eigen::MatrixXd> ends_;
};

bool beyond_limits(const Order& o) { return o.d > 2 || o.sd > 1 || o.sp > 1 || o.sq > 1 || o.p > 3 || o.q > 3; }

// Without an admissible decomposition only the variances are set, and the irregular one is negative.
st::core::Result<SeatsResult> decompose(const Series& s, const Model& model) {
    SeatsResult out;
    Model m = model;
    const Order& o = m.order;
    const int sp = m.seasonal_period, n = s.n();
    if (beyond_limits(o)) {
        return st::core::make_error(st::core::ErrorCode::NotImplemented,
                                    "SEATS accepts models up to (3 2 3)(1 1 1); the model is " + o.label() +
                                        ". Choose other orders or the X11 method.");
    }
    // Moving average parameters are kept away from the unit circle.
    const size_t first_ma = static_cast<size_t>(o.p + o.sp);
    const auto limit = [&](double& c, const char* what) {
        if (std::abs(c) <= kLargestMa) return;
        out.notes.push_back(std::format("The {} moving average parameter {:.4f} was set to {:.2f} for SEATS.", what, c,
                                        std::copysign(kLargestMa, c)));
        c = std::copysign(kLargestMa, c);
    };
    if (o.q == 1) limit(m.arma[first_ma], "nonseasonal");
    if (o.q > 1) {
        const auto first = m.arma.begin() + static_cast<std::ptrdiff_t>(first_ma);
        const auto roots = eigen_roots(std::vector<double>(first, first + o.q));  // inverse roots
        if (std::any_of(roots.begin(), roots.end(), [](const auto& z) { return std::abs(z) > kLargestMa; })) {
            std::vector<std::complex<double>> poly{1.0};
            for (auto z : roots) {
                if (std::abs(z) > kLargestMa) z *= kLargestMa / std::abs(z);
                poly.push_back(0.0);
                for (size_t i = poly.size() - 1; i > 0; --i) poly[i] -= z * poly[i - 1];
            }
            for (int i = 0; i < o.q; ++i) m.arma[first_ma + static_cast<size_t>(i)] = -poly[static_cast<size_t>(i) + 1].real();
            out.notes.push_back(std::format("The nonseasonal moving average roots on the unit circle were moved to {:.2f} for SEATS.", kLargestMa));
        }
    }
    if (o.sq == 1) limit(m.arma[first_ma + static_cast<size_t>(o.q)], "seasonal");

    // ---- Autoregressive roots -------------------------------------------------------------------
    Poly trend{1.0}, seasonal{1.0}, transitory{1.0};
    for (int i = 0; i < o.d + o.sd; ++i) trend = multiply(trend, {1.0, -1.0});
    if (o.sd == 1) seasonal = Poly(static_cast<size_t>(sp), 1.0);
    if (o.sp == 1) {
        const double c = m.arma[static_cast<size_t>(o.p)];
        if (c > 0.0) {
            const double root = std::pow(c, 1.0 / sp);
            trend = multiply(trend, {1.0, -root});
            Poly sum(static_cast<size_t>(sp));
            for (int i = 0; i < sp; ++i) sum[static_cast<size_t>(i)] = std::pow(root, i);
            seasonal = multiply(seasonal, sum);
        } else {
            Poly whole(static_cast<size_t>(sp + 1), 0.0);
            whole[0] = 1.0;
            whole[static_cast<size_t>(sp)] = -c;
            transitory = multiply(transitory, whole);
        }
    }
    const double seasonal_modulus = seasonal.size() > 1 ? kTrendModulus : kSeasonalModulus;
    std::vector<double> phi(m.arma.begin(), m.arma.begin() + o.p);
    while (!phi.empty() && std::abs(phi.back()) < 1e-14) phi.pop_back();
    for (const auto& z : eigen_roots(phi)) {
        const double modulus = std::abs(z);
        if (std::abs(z.imag()) < 1e-13) {
            const double r = z.real();
            Poly& target = r > 0.0 ? (r >= kTrendModulus ? trend : transitory)
                                   : (-r >= seasonal_modulus ? seasonal : transitory);
            target = multiply(target, {1.0, -r});
        } else if (z.imag() > 0.0) {
            const double angle = std::arg(z) * 180.0 / std::numbers::pi;
            bool near_seasonal = false;
            for (int i = 1; i <= sp / 2; ++i) near_seasonal = near_seasonal || std::abs(angle - 360.0 / sp * i) < kFrequencyWindow;
            Poly& target = modulus > kTrendModulus && angle < 180.0 / sp    ? trend
                           : near_seasonal && modulus >= seasonal_modulus ? seasonal
                                                                          : transitory;
            target = multiply(target, {1.0, -2.0 * z.real(), modulus * modulus});
        }
    }
    const Poly ma = ma_poly(m);
    const Poly ar = multiply(multiply(trend, seasonal), transitory);
    const int p = degree(ar), q = degree(ma);

    // ---- Partial fractions of the spectrum --------------------------------------------------------
    const Sym ft = squared(trend), fs = squared(seasonal), fc = squared(transitory);
    const Sym ts = times(ft, fs), tc = times(ft, fc), sc = times(fs, fc), all = times(ts, fc);
    const int size = std::max(p, q + 1);
    Eigen::MatrixXd a = Eigen::MatrixXd::Zero(size, size);
    Eigen::VectorXd b = Eigen::VectorXd::Zero(size);
    const Sym numerator = squared(ma);
    for (int k = 0; k <= q; ++k) b(k) = numerator[static_cast<size_t>(k)];
    int column = 0;
    const auto unknowns = [&](const Sym& cofactor, int count) {
        for (int j = 0; j < count; ++j, ++column) {
            Sym unit(static_cast<size_t>(j + 1), 0.0);
            unit.back() = 1.0;
            const Sym v = times(cofactor, unit);
            for (size_t k = 0; k < v.size(); ++k) a(static_cast<int>(k), column) = v[k];
        }
    };
    unknowns(sc, degree(trend));
    unknowns(tc, degree(seasonal));
    // A moving average that the denominator does not absorb (q > p) belongs to the transitory component
    const int n_transitory = degree(transitory) + (q > p ? q - p + 1 : 0);
    unknowns(ts, n_transitory);
    unknowns(all, q == p ? 1 : 0);
    const Eigen::VectorXd c = a.colPivHouseholderQr().solve(b);
    const double misfit = (a * c - b).cwiseAbs().maxCoeff();
    if (!c.allFinite() || misfit > 1e-8 * (1.0 + b.cwiseAbs().maxCoeff())) {
        return st::core::make_error(st::core::ErrorCode::SingularMatrix,
                                    "The spectrum of the model " + o.label() +
                                        " cannot be split between the components: their autoregressive roots coincide. "
                                        "Choose other orders or the X11 method.");
    }
    const auto part = [&](int from, int count) { return count > 0 ? Sym(c.data() + from, c.data() + from + count) : Sym{0.0}; };
    Sym ut = part(0, degree(trend));
    Sym us = part(degree(trend), degree(seasonal));
    Sym uc = part(degree(trend) + degree(seasonal), n_transitory);
    double irregular = q == p ? c(p) : 0.0;

    // ---- Canonical components: the noise goes to the irregular ----------------------------------------
    const auto canonical = [&](Sym& u, const Sym& f) {
        const double least = spectrum_minimum(u, f);
        u = plus(u, f, -least);
        irregular += least;
        return least;
    };
    const bool has_trend = trend.size() > 1, has_seasonal = seasonal.size() > 1;
    const bool has_transitory = transitory.size() > 1 || q > p;
    if (has_trend) out.trend_noise = canonical(ut, ft);
    if (has_seasonal) out.seasonal_noise = canonical(us, fs);
    if (has_transitory) out.transitory_noise = canonical(uc, fc);
    if (irregular < 0.0 && irregular > -1e-10) irregular = 0.0;
    out.irregular_variance = irregular;
    if (irregular < 0.0) return out;
    const auto component = [](const Poly& denominator, const Sym& u) {
        const Factored f = factor(u);
        return Component{denominator, f.ma, f.variance};
    };
    if (has_trend) out.trend = component(trend, ut);
    if (has_seasonal) out.seasonal = component(seasonal, us);
    if (has_transitory) out.transitory = component(transitory, uc);
    Sym adjusted = times(tc, Sym{irregular});
    if (has_trend) adjusted = plus(adjusted, times(ut, fc));
    if (has_transitory) adjusted = plus(adjusted, times(uc, ft));
    out.adjusted = component(multiply(trend, transitory), adjusted);

    // ---- Estimates ------------------------------------------------------------------------------------
    const int beyond = 2 * q + p + sp + 2;  // more than the filters need on either side
    if (n <= p + q) return st::core::make_error(st::core::ErrorCode::InsufficientData, "the series is too short for the model " + o.label());
    // Like the program, SEATS takes the mean of the differenced series for the constant of the model.
    double level = 0.0;  // the mean of a series without differences belongs to the trend
    for (size_t j = 0; j < m.regs.size(); ++j) {
        if (m.regs[j].kind != RegKind::Constant) continue;
        const std::vector<double> linear = extend(s, m, 0, 0).linear;
        const Poly delta = diff_poly(o, sp);
        const int lost = degree(delta);
        double sum = 0.0;
        for (int t = lost; t < n; ++t) {
            for (int k = 0; k <= lost; ++k) sum += delta[static_cast<size_t>(k)] * linear[static_cast<size_t>(t - k)];
        }
        m.beta[j] = sum / (n - lost);
        if (lost == 0) level = m.beta[j];
    }
    Extension ext = extend(s, m, beyond, beyond);
    const auto n_size = static_cast<size_t>(n);
    for (double& v : ext.linear) v -= level;
    const TwoSidedFilter filter(ar, ma, ext.linear, beyond, n);
    out.trend_est.assign(n_size, 0.0);
    out.seasonal_est.assign(n_size, 0.0);
    out.transitory_est.assign(n_size, 0.0);
    if (has_trend) out.trend_est = filter.apply(times(ut, sc));
    if (has_seasonal) out.seasonal_est = filter.apply(times(us, tc));
    if (has_transitory) out.transitory_est = filter.apply(times(uc, ts));
    out.irregular_est.resize(n_size);
    for (int t = 0; t < n; ++t) {
        const auto i = static_cast<size_t>(t);
        out.irregular_est[i] = ext.linear[static_cast<size_t>(t + beyond)] - out.trend_est[i] - out.seasonal_est[i] - out.transitory_est[i];
        out.trend_est[i] += level;
        if (!std::isfinite(out.irregular_est[i])) {
            return st::core::make_error(st::core::ErrorCode::ConvergenceFailed, "the SEATS filters did not give finite estimates");
        }
    }
    return out;
}

// Small models with a seasonal difference: parameters are moved to the border of the admissible region
// (KnownApprox in ansub5.f). `estimate_again` is set when an order was reduced instead.
bool known_approximation(Model& m, bool& estimate_again) {
    Order& o = m.order;
    estimate_again = false;
    if (beyond_limits(o) || o.sp != 0 || o.sd != 1 || o.p > 1 || o.q > 1) return false;
    const bool monthly = m.seasonal_period == 12;
    double phi = o.p == 1 ? m.arma[0] : 0.0, theta = o.q == 1 ? m.arma[static_cast<size_t>(o.p)] : 0.0;
    double seasonal = o.sq == 1 ? m.arma.back() : 0.0;
    bool keep = o.sq == 1;
    const auto drop = [&] {
        seasonal = 0.0;
        keep = false;
    };
    if (o.p == 0 && o.d == 0 && !monthly) {
        drop();
    } else if (o.p == 1 && o.d == 1 && o.q == 0 && o.sq == 0 && monthly) {
        phi = 0.55;
    } else if (o.d == 1 && o.q == 0 && o.sq == 1) {
        if (monthly) {
            if (phi <= 0.15) {
                drop();
            } else if (phi <= 0.33) {
                if (seasonal < 0.0) drop();
                else phi = 0.15;
            } else if (phi <= 0.5) {
                phi = 0.5;
                if (seasonal < 0.0) drop();
            } else {
                seasonal = 2.0 * phi - 1.0;
            }
        } else {
            if (phi <= -0.5) {
                seasonal = -0.35;
            } else if (phi <= -0.15) {
                seasonal = -phi - 0.4;
                if (std::abs(seasonal) < 1e-5) drop();
            } else if (phi <= 0.15) {
                seasonal = -0.25;
            } else if (phi <= 0.33) {
                phi = 0.15;
                seasonal = std::max(seasonal, -0.2);
            } else if (phi < 0.5) {
                phi = 0.5;
                if (seasonal < 0.0) drop();
            } else {
                seasonal = -0.3;
            }
        }
    } else if (monthly && o.d == 0 && o.p + o.q <= 1) {
        drop();
    } else if (!monthly && o.p == 1 && o.d == 0 && o.q == 0) {
        keep = true;
        if (seasonal > 0.95) seasonal = 0.95;
        else if (phi < 0.45 && phi > -0.65) drop();
        else seasonal = phi <= -0.65 ? -0.15 : -0.3;
    } else if (o.p == 0 && o.d >= 1) {
        if (o.d == 2) {
            if (seasonal < 0.1) {
                seasonal = 0.1;
                keep = true;
            }
            const double least = monthly ? 5.0 / 9.0 * (1.0 - seasonal) : 3.0 / 11.0 * (0.1 - seasonal) + 0.6;
            if (theta < least) {
                theta = least;
                o.q = 1;
            }
        }
        if (seasonal < 0.0) {
            drop();
            estimate_again = true;
        }
    } else {
        return false;
    }
    o.sq = keep ? 1 : 0;
    m.arma.clear();
    if (o.p == 1) m.arma.push_back(phi);
    if (o.q == 1) m.arma.push_back(theta);
    if (o.sq == 1) m.arma.push_back(seasonal);
    return true;
}

// Orders to try after the inadmissible model m (APPROXIMATE in ansub5.f). `mean` is the constant.
Order next_order(const Model& m, bool& mean) {
    Order o = m.order;
    if (beyond_limits(o)) {
        o = {std::min(o.p, 3), std::min(o.d, 2), std::min(o.q, 3), std::min(o.sp, 1), std::min(o.sd, 1), std::min(o.sq, 1)};
    } else if (o.p > 0) {
        const int differences = o.d + o.sd;
        double root = 0.0;  // largest positive real root
        for (const auto& z : eigen_roots({m.arma.begin(), m.arma.begin() + o.p})) {
            if (std::abs(z.imag()) < 1e-13) root = std::max(root, z.real());
        }
        if (root > 0.5) o.d = std::min(o.d + 1, 2);
        --o.p;
        o.q = std::min({o.q + 1, o.p + o.d, 3});
        if (o.d + o.sd > differences) mean = false;
    } else if (o.sp > 0) {
        if (m.arma[0] >= 0.0 || o.sd > 0) {
            o.sp = 0;
            o.sd = o.sq = 1;
        } else if (o.d != 1 || o.q != 1) {
            if (o.d == 0) mean = false;
            o.d = o.q = 1;
        } else if (o.sq == 1) {
            o.sq = 0;
        } else {
            o.sp = 0;
        }
    } else if (o.sd == 0) {
        if (o.sq > 0) o.sq = 0;
        else o.q = std::max(o.q - 1, 1);
    } else if (o.d == 0) {
        if (o.q >= 2) {
            --o.q;
        } else {
            o = Order{0, 1, 1, 0, 1, 1};
            mean = false;
        }
    } else if (o.d == 1) {
        o.q = o.q > 2 ? 2 : 1;
    } else {
        o.q = std::max(o.q - 1, 0);
    }
    return o;
}

}  // namespace

st::core::Result<SeatsResult> run_seats(const Series& s, const Model& m) {
    auto out = decompose(s, m);
    if (out && out->irregular_variance < 0.0) {
        return st::core::make_error(
            st::core::ErrorCode::NotImplemented,
            std::format("The model {} has no admissible decomposition: the irregular component would have the variance {:.4g}. "
                        "An entered model is not replaced. Enter other orders (the airline model (0 1 1)(0 1 1) is usually "
                        "admissible), or choose the automatic model selection or the X11 method.",
                        m.order.label(), out->irregular_variance));
    }
    return out;
}

st::core::Result<SeatsChoice> run_seats_automatic(const Series& s, const Model& selected, const st::core::JobContext& job) {
    SeatsChoice out;
    out.model = selected;
    const bool too_high = beyond_limits(selected.order);
    auto res = too_high ? st::core::Result<SeatsResult>(SeatsResult{}) : decompose(s, selected);
    if (!res) return res.error();
    if (too_high) res->irregular_variance = -std::numeric_limits<double>::infinity();
    out.first_irregular = res->irregular_variance;
    // Replacements are estimated from the series without regression effects, like SEATS does
    Series linear = s;
    bool mean = selected.has(RegKind::Constant);
    if (res->irregular_variance < 0.0) linear.y = extend(s, selected, 0, 0).linear;
    bool moved = false;  // the parameters were moved to the border already
    while (res->irregular_variance < 0.0) {
        job.throw_if_cancelled();
        const Order last = out.model.order;
        out.tried.push_back(last);
        Model next;
        next.order = last;
        next.arma = out.model.arma;
        next.seasonal_period = s.sp;
        bool estimate_again = true;
        const bool known = !moved && known_approximation(next, estimate_again);
        if (!known) {
            next.order = next_order(out.model, mean);
            estimate_again = true;
        }
        moved = known && !estimate_again;
        if (!moved && std::find(out.tried.begin(), out.tried.end(), next.order) != out.tried.end()) {
            return st::core::make_error(st::core::ErrorCode::ConvergenceFailed,
                                        "The selected model " + selected.order.label() +
                                            " has no admissible decomposition, and neither has any model that X-13ARIMA-SEATS would try "
                                            "instead. Enter other orders or choose the X11 method.");
        }
        if (mean) next.regs.push_back({RegKind::Constant});
        if (estimate_again) {
            // Mixed models can have several maxima of the likelihood: keep the best of some starting values
            std::optional<Model> best;
            std::optional<st::core::Error> failed;
            for (const double start : {0.1, -0.5, 0.5}) {
                Model candidate = next;
                candidate.arma.assign(static_cast<size_t>(next.order.n_arma()), 0.1);
                if (next.order.p > 0) candidate.arma[0] = start;
                if (next.order.q > 0) candidate.arma[static_cast<size_t>(next.order.p + next.order.sp)] = start;
                if (const auto done = estimate(linear, candidate); !done) {
                    if (!failed) failed = done.error();
                } else if (!best || candidate.log_lik > best->log_lik + 1e-6) {
                    best = std::move(candidate);
                }
                if (next.order.p == 0 || next.order.q == 0) break;
            }
            if (!best) return *failed;
            next = std::move(*best);
        } else {
            next.beta.assign(next.regs.size(), 0.0);  // the decomposition takes the mean of the differenced series
        }
        out.model = std::move(next);
        res = decompose(linear, out.model);
        if (!res) return res.error();
    }
    out.result = std::move(*res);
    return out;
}

}  // namespace st::proc::fl_detail::x13
