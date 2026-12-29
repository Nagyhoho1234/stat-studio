// =============================================================================
//  forecast_life_x13_model.cpp — regARIMA step of X-13ARIMA-SEATS: transformation,
//  calendar effects, outliers, automatic model selection, forecasts and backcasts.
//  Source of the decision rules: see forecast_life_x13.hpp.
// =============================================================================

#include "forecast_life_x13.hpp"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <complex>
#include <numbers>
#include <numeric>

namespace st::proc::fl_detail::x13 {

// ---- Calendar -------------------------------------------------------------------

namespace {

int floor_div(int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }

bool leap_year(int year) { return (year % 4 == 0 && year % 100 != 0) || year % 400 == 0; }

int month_days(int year, int month) {
    static constexpr int days[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    return month == 2 && leap_year(year) ? 29 : days[month - 1];
}

// Average over the years 1600 to 2099 of the share of the window that falls in February, March
// and April. (The program keeps the same averages as a table: estrmu.f.)
double easter_mean(int period, int sp, int window) {
    static const auto table = [] {
        std::vector<std::array<double, 12>> out(26);
        for (int w = 0; w <= 25; ++w) {
            for (int m = 0; m < 12; ++m) out[static_cast<size_t>(w)][static_cast<size_t>(m)] = 0.0;
            for (int year = 1600; year < 2100; ++year) {
                for (int m = 2; m <= 4; ++m) {
                    out[static_cast<size_t>(w)][static_cast<size_t>(m - 1)] += easter_share(year, m, 12, w) / 500.0;
                }
            }
        }
        return out;
    }();
    const auto& row = table[static_cast<size_t>(std::clamp(window, 0, 25))];
    if (sp == 12) return row[static_cast<size_t>(period - 1)];
    double sum = 0.0;
    for (int m = 3 * period - 3; m < 3 * period; ++m) sum += row[static_cast<size_t>(m)];
    return sum;
}

}  // namespace

int Series::year_of(int t) const { return year + floor_div(period - 1 + t, sp); }

int Series::period_of(int t) const {
    const int k = period - 1 + t;
    return k - floor_div(k, sp) * sp + 1;
}

std::string Series::label(int t) const {
    static constexpr const char* months[] = {"Jan", "Feb", "Mar", "Apr", "May", "Jun",
                                             "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"};
    const int p = period_of(t);
    return std::to_string(year_of(t)) + "." + (sp == 12 ? std::string(months[p - 1]) : std::to_string(p));
}

std::string Series::short_label(int t) const {
    const int yy = ((year_of(t) % 100) + 100) % 100;
    const std::string y2 = (yy < 10 ? "0" : "") + std::to_string(yy);
    const std::string p = std::to_string(period_of(t));
    return sp == 12 ? p + "/" + y2 : "Q" + p + "/" + y2;
}

long long day_number(int year, int month, int day) {
    long long y = year;
    int m = month - 3;
    if (m < 0) {
        m += 12;
        --y;
    }
    const auto fdiv = [](long long a, long long b) { return a >= 0 ? a / b : -((-a + b - 1) / b); };
    return 365 * y + fdiv(y, 4) - fdiv(y, 100) + fdiv(y, 400) + (153 * m + 2) / 5 + day - 1;
}

int weekday(int year, int month, int day) {
    // 1 March 0000 was a Wednesday in the proleptic Gregorian calendar
    return static_cast<int>(((day_number(year, month, day) + 3) % 7 + 7) % 7);
}

long long easter_day(int year) {  // Gregorian computus
    const int a = year % 19, b = year / 100, c = year % 100, d = b / 4, e = b % 4;
    const int f = (b + 8) / 25, g = (b - f + 1) / 3, h = (19 * a + b - d - g + 15) % 30;
    const int i = c / 4, k = c % 4, l = (32 + 2 * e + 2 * i - h - k) % 7, m = (a + 11 * h + 22 * l) / 451;
    const int month = (h + l - 7 * m + 114) / 31;
    return day_number(year, month, (h + l - 7 * m + 114) % 31 + 1);
}

double easter_share(int year, int period, int sp, int window) {
    const int first_month = sp == 12 ? period : 3 * period - 2;
    const int last_month = sp == 12 ? period : 3 * period;
    const long long begin = day_number(year, first_month, 1);
    const long long end = day_number(year, last_month, month_days(year, last_month));
    const long long easter = easter_day(year);
    const long long from = window > 0 ? easter - window : easter;
    const long long to = window > 0 ? easter - 1 : easter;
    const long long days = std::min(end, to) - std::max(begin, from) + 1;
    return days > 0 ? static_cast<double>(days) / std::max(1, window) : 0.0;
}

double leap_year_factor(const Series& s, int t) {
    const int p = s.period_of(t);
    const bool leap = leap_year(s.year_of(t));
    if (s.sp == 12) return p == 2 ? (leap ? 29.0 : 28.0) / 28.25 : 1.0;
    return p == 1 ? (leap ? 91.0 : 90.0) / 90.25 : 1.0;
}

double regressor_value(const Series& s, const Regressor& r, int t) {
    const int year = s.year_of(t);
    const int p = s.period_of(t);
    switch (r.kind) {
        case RegKind::Constant:
            return 1.0;
        case RegKind::LeapYear:
            if (p != (s.sp == 12 ? 2 : 1)) return 0.0;
            return leap_year(year) ? 0.75 : -0.25;
        case RegKind::Weekday:
        case RegKind::TradingDay: {
            std::array<int, 7> count{};
            const int first = s.sp == 12 ? p : 3 * p - 2;
            const int last = s.sp == 12 ? p : 3 * p;
            for (int m = first; m <= last; ++m) {
                const int start = weekday(year, m, 1);
                for (int d = 0; d < month_days(year, m); ++d) ++count[static_cast<size_t>((start + d) % 7)];
            }
            if (r.kind == RegKind::TradingDay) return count[static_cast<size_t>(r.arg)] - count[0];
            const int workdays = count[1] + count[2] + count[3] + count[4] + count[5];
            return workdays - 2.5 * (count[0] + count[6]);
        }
        case RegKind::Easter:
            return easter_share(year, p, s.sp, r.arg) - easter_mean(p, s.sp, r.arg);
        case RegKind::AO:
            return t == r.arg ? 1.0 : 0.0;
        case RegKind::LS:
            return t < r.arg ? -1.0 : 0.0;
        case RegKind::TC:
            return t < r.arg ? 0.0 : std::pow(0.7, 12.0 / s.sp * (t - r.arg));
    }
    return 0.0;
}

// ---- Transformations --------------------------------------------------------------

double transformed(Transform f, double y) {
    switch (f) {
        case Transform::None: return y;
        case Transform::Log: return std::log(y);
        case Transform::SquareRoot: return 0.25 + 2.0 * (std::sqrt(y) - 1.0);
        case Transform::Inverse: return 2.0 - 1.0 / y;
        case Transform::Logistic: return std::log(y / (1.0 - y));
    }
    return kNaN;
}

double back_transformed(Transform f, double z) {
    switch (f) {
        case Transform::None: return z;
        case Transform::Log: return std::exp(z);
        case Transform::SquareRoot: {
            const double root = 1.0 + (z - 0.25) / 2.0;
            return root >= 0.0 ? root * root : kNaN;
        }
        case Transform::Inverse: return z < 2.0 ? 1.0 / (2.0 - z) : kNaN;
        case Transform::Logistic: return 1.0 / (1.0 + std::exp(-z));
    }
    return kNaN;
}

namespace {

double log_jacobian(Transform f, double y) {  // log |dz/dy|
    switch (f) {
        case Transform::None: return 0.0;
        case Transform::Log: return -std::log(y);
        case Transform::SquareRoot: return -0.5 * std::log(y);
        case Transform::Inverse: return -2.0 * std::log(y);
        case Transform::Logistic: return -std::log(y - y * y);
    }
    return 0.0;
}

}  // namespace

// ---- Polynomials ------------------------------------------------------------------

Poly multiply(const Poly& a, const Poly& b) {
    Poly out(a.size() + b.size() - 1, 0.0);
    for (size_t i = 0; i < a.size(); ++i) {
        for (size_t j = 0; j < b.size(); ++j) out[i + j] += a[i] * b[j];
    }
    return out;
}

namespace {

// 1 - c1 B^step - c2 B^(2 step) - ...
Poly lag_poly(const double* c, int count, int step) {
    Poly out(static_cast<size_t>(count * step) + 1, 0.0);
    out[0] = 1.0;
    for (int i = 0; i < count; ++i) out[static_cast<size_t>((i + 1) * step)] = -c[i];
    return out;
}

Poly ar_poly(const Order& o, const double* arma, int sp) {
    return multiply(lag_poly(arma, o.p, 1), lag_poly(arma + o.p, o.sp, sp));
}

Poly ma_poly(const Order& o, const double* arma, int sp) {
    const double* theta = arma + o.p + o.sp;
    return multiply(lag_poly(theta, o.q, 1), lag_poly(theta + o.q, o.sq, sp));
}

struct Root {
    std::complex<double> value;
    double modulus;
};

// Roots of 1 - c1 z - ... - ck z^k
std::vector<Root> lag_roots(const double* c, int count) {
    while (count > 0 && std::abs(c[count - 1]) < 1e-14) --count;
    std::vector<Root> out;
    if (count == 0) return out;
    Eigen::MatrixXd companion = Eigen::MatrixXd::Zero(count, count);  // eigenvalues are 1/z
    for (int i = 0; i < count; ++i) companion(0, i) = c[i];
    for (int i = 1; i < count; ++i) companion(i, i - 1) = 1.0;
    const Eigen::EigenSolver<Eigen::MatrixXd> es(companion, false);
    for (int i = 0; i < count; ++i) {
        const std::complex<double> inv = es.eigenvalues()(i);
        const std::complex<double> z = std::abs(inv) > 0.0 ? 1.0 / inv : std::complex<double>(1e300, 0.0);
        out.push_back({z, std::abs(z)});
    }
    return out;
}

bool stationary(const double* c, int count) {
    if (count == 0) return true;
    if (count == 1) return std::abs(c[0]) < 1.0;
    std::vector<double> a(c, c + count);  // step-down recursion
    for (int k = count; k >= 1; --k) {
        const double r = a[static_cast<size_t>(k - 1)];
        if (!(std::abs(r) < 1.0)) return false;
        std::vector<double> b(static_cast<size_t>(k - 1));
        for (int i = 0; i < k - 1; ++i) {
            b[static_cast<size_t>(i)] = (a[static_cast<size_t>(i)] + r * a[static_cast<size_t>(k - 2 - i)]) / (1.0 - r * r);
        }
        a = std::move(b);
    }
    return true;
}

// Replaces roots inside the unit circle by their inverses; the likelihood does not change.
void make_invertible(double* c, int count) {
    if (count == 0) return;
    if (count == 1) {
        if (std::abs(c[0]) > 1.0) c[0] = 1.0 / c[0];
        return;
    }
    const auto roots = lag_roots(c, count);
    if (std::none_of(roots.begin(), roots.end(), [](const Root& r) { return r.modulus < 1.0; })) return;
    std::vector<std::complex<double>> poly{1.0};
    for (const Root& r : roots) {
        const std::complex<double> inv = r.modulus < 1.0 ? std::conj(r.value) : 1.0 / r.value;
        poly.push_back(0.0);
        for (size_t i = poly.size() - 1; i > 0; --i) poly[i] -= inv * poly[i - 1];
    }
    for (int i = 0; i < count; ++i) {
        c[i] = static_cast<size_t>(i + 1) < poly.size() ? -poly[static_cast<size_t>(i + 1)].real() : 0.0;
    }
}

}  // namespace

Poly ar_poly(const Model& m) {
    const int sp = m.seasonal_period;
    return ar_poly(m.order, m.arma.data(), sp);
}

Poly ma_poly(const Model& m) { return ma_poly(m.order, m.arma.data(), m.seasonal_period); }

Poly diff_poly(const Order& o, int sp) {
    const double one = 1.0;
    Poly out{1.0};
    for (int i = 0; i < o.d; ++i) out = multiply(out, lag_poly(&one, 1, 1));
    for (int i = 0; i < o.sd; ++i) out = multiply(out, lag_poly(&one, 1, sp));
    return out;
}

namespace {

// ---- Exact likelihood ---------------------------------------------------------------

struct Autocovariances {
    std::vector<double> gamma;  // in units of the innovation variance; empty when the process is not stationary
    std::vector<double> psi;    // coefficients of ma / ar
};

Autocovariances arma_autocovariances(const Poly& ar, const Poly& ma, int count) {
    Autocovariances result;
    auto& psi = result.psi;
    const auto idx = [](int i) { return static_cast<size_t>(i); };
    const int p = static_cast<int>(ar.size()) - 1;
    const int q = static_cast<int>(ma.size()) - 1;
    psi.assign(static_cast<size_t>(std::max(q, count)) + 1, 0.0);
    for (int j = 0; j < static_cast<int>(psi.size()); ++j) {
        double v = j <= q ? ma[idx(j)] : 0.0;
        for (int i = 1; i <= std::min(p, j); ++i) v -= ar[idx(i)] * psi[idx(j - i)];
        psi[idx(j)] = v;
    }
    Eigen::MatrixXd a = Eigen::MatrixXd::Zero(p + 1, p + 1);
    Eigen::VectorXd b = Eigen::VectorXd::Zero(p + 1);
    for (int k = 0; k <= p; ++k) {
        for (int i = 0; i <= p; ++i) a(k, std::abs(k - i)) += ar[idx(i)];
        for (int j = k; j <= q; ++j) b(k) += ma[idx(j)] * psi[idx(j - k)];
    }
    const Eigen::VectorXd g = a.partialPivLu().solve(b);
    if (!g.allFinite() || !(g(0) > 0.0)) return result;
    std::vector<double> out(static_cast<size_t>(std::max(count, p + 1)), 0.0);
    for (int k = 0; k < static_cast<int>(out.size()); ++k) {
        if (k <= p) {
            out[idx(k)] = g(k);
            continue;
        }
        double v = 0.0;
        for (int i = 1; i <= p; ++i) v -= ar[idx(i)] * out[idx(k - i)];
        for (int j = k; j <= q; ++j) v += ma[idx(j)] * psi[idx(j - k)];
        out[idx(k)] = v;
    }
    result.gamma = std::move(out);
    return result;
}

// Triangular transformation that turns n values of a stationary ARMA process into independent
// innovations: the autoregressive operator is applied from value m on, and the covariance matrix
// of the result, a band matrix, is factorised (Ansley, Biometrika 1979, 66, 59-65).
class ArmaFilter {
public:
    ArmaFilter(Poly ar, Poly ma, int n) : ar_(std::move(ar)), ma_(std::move(ma)), n_(n) {
        const int p = static_cast<int>(ar_.size()) - 1;
        const int q = static_cast<int>(ma_.size()) - 1;
        m_ = std::min(n, p == 0 ? 0 : std::max(p, q));
        band_ = std::max(m_ - 1, q);
        Autocovariances acov;
        if (m_ > 0) {
            acov = arma_autocovariances(ar_, ma_, m_);
            if (acov.gamma.empty()) return;
        }
        const std::vector<double>& gamma = acov.gamma;
        std::vector<double> ma_cov(static_cast<size_t>(q) + 1, 0.0);
        for (int k = 0; k <= q; ++k) {
            for (int j = 0; j + k <= q; ++j) ma_cov[idx(k)] += ma_[idx(j)] * ma_[idx(j + k)];
        }
        std::vector<double> cross(static_cast<size_t>(q) + 1, 0.0);  // cov(w_t, z_(t-k)), t beyond m
        for (int k = 0; k <= q; ++k) {
            for (int j = k; j <= q && m_ > 0; ++j) cross[idx(k)] += ma_[idx(j)] * acov.psi[idx(j - k)];
        }
        l_.assign(static_cast<size_t>(n) * static_cast<size_t>(band_ + 1), 0.0);
        for (int t = 0; t < n; ++t) {
            const int width = t < m_ ? t : q;
            for (int s = std::max(0, t - width); s <= t; ++s) {
                const int k = t - s;
                double v = t < m_ ? gamma[idx(k)] : s < m_ ? cross[idx(k)] : ma_cov[idx(k)];
                const int width_s = s < m_ ? s : q;
                for (int j = std::max({0, t - width, s - width_s}); j < s; ++j) v -= at(t, j) * at(s, j);
                if (k > 0) {
                    at(t, s) = v / at(s, s);
                } else {
                    if (!(v > 1e-13)) return;
                    at(t, t) = std::sqrt(v);
                    log_det_ += std::log(v);
                }
            }
        }
        ok_ = std::isfinite(log_det_);
    }

    [[nodiscard]] bool ok() const { return ok_; }
    [[nodiscard]] double log_det() const { return log_det_; }

    // z -> independent innovations; values before `first` are known to be zero
    void apply(double* z, int first = 0) const {
        const int p = static_cast<int>(ar_.size()) - 1;
        const int q = static_cast<int>(ma_.size()) - 1;
        for (int t = n_ - 1; t >= std::max(m_, first); --t) {
            double v = z[t];
            for (int k = 1; k <= std::min(p, t); ++k) v += ar_[idx(k)] * z[t - k];
            z[t] = v;
        }
        for (int t = first; t < n_; ++t) {
            const int width = t < m_ ? t : q;
            double v = z[t];
            for (int s = std::max(first, t - width); s < t; ++s) v -= at(t, s) * z[s];
            z[t] = v / at(t, t);
        }
    }

    // Product of the inverse covariance matrix with z, for a pure moving average
    [[nodiscard]] Eigen::VectorXd solve(Eigen::VectorXd z) const {
        apply(z.data());
        const int q = static_cast<int>(ma_.size()) - 1;
        for (int t = n_ - 1; t >= 0; --t) {
            z(t) /= at(t, t);
            for (int s = std::max(0, t - q); s < t; ++s) z(s) -= at(t, s) * z(t);
        }
        return z;
    }

    // Expected innovations a_t given the data, from the independent innovations e of the data
    [[nodiscard]] std::vector<double> expected_innovations(std::vector<double> e) const {
        const int p = static_cast<int>(ar_.size()) - 1;
        const int q = static_cast<int>(ma_.size()) - 1;
        for (int t = n_ - 1; t >= 0; --t) {  // L' x = e
            const double x = e[idx(t)] / at(t, t);
            e[idx(t)] = x;
            const int width = t < m_ ? t : q;
            for (int s = std::max(0, t - width); s < t; ++s) e[idx(s)] -= at(t, s) * x;
        }
        std::vector<double> x(e.size(), 0.0);
        for (int t = 0; t < n_; ++t) {
            x[idx(t)] += e[idx(t)];
            if (t < m_) continue;
            for (int k = 1; k <= std::min(p, t); ++k) x[idx(t - k)] += ar_[idx(k)] * e[idx(t)];
        }
        std::vector<double> a(e.size(), 0.0);
        for (int t = n_ - 1; t >= 0; --t) {
            double v = x[idx(t)];
            for (int k = 1; k <= q && t + k < n_; ++k) v += ma_[idx(k)] * x[idx(t + k)];
            for (int k = 1; k <= p && t + k < n_; ++k) v -= ar_[idx(k)] * a[idx(t + k)];
            a[idx(t)] = v;
        }
        return a;
    }

private:
    static size_t idx(int i) { return static_cast<size_t>(i); }
    [[nodiscard]] double& at(int t, int s) {
        return l_[static_cast<size_t>(t) * static_cast<size_t>(band_ + 1) + static_cast<size_t>(band_ - (t - s))];
    }
    [[nodiscard]] double at(int t, int s) const {
        return l_[static_cast<size_t>(t) * static_cast<size_t>(band_ + 1) + static_cast<size_t>(band_ - (t - s))];
    }

    Poly ar_, ma_;
    int n_{0}, m_{0}, band_{0};
    std::vector<double> l_;
    double log_det_{0.0};
    bool ok_{false};
};

// The residuals of the program for a stationary series w (armafl.f): with z_t the autoregressive
// operator applied to w from value p + 1 on, the first p values given z and made independent, the
// expected q innovations before z and the expected innovations of z. Their sum of squares is that of
// the independent innovations. Empty when they cannot be computed.
std::vector<double> program_residuals(const Eigen::VectorXd& w, const Poly& ar, const Poly& ma) {
    const int n = static_cast<int>(w.size());
    const int p = static_cast<int>(ar.size()) - 1, q = static_cast<int>(ma.size()) - 1, nz = n - p;
    const auto idx = [](int i) { return static_cast<size_t>(i); };
    if (nz < 1) return {};
    const ArmaFilter filter(Poly{1.0}, ma, nz);
    if (!filter.ok()) return {};
    Eigen::VectorXd z(nz);
    for (int t = 0; t < nz; ++t) {
        double v = 0.0;
        for (int k = 0; k <= p; ++k) v += ar[idx(k)] * w(p + t - k);
        z(t) = v;
    }
    const Eigen::VectorXd x = filter.solve(z);
    std::vector<double> out;
    out.reserve(static_cast<size_t>(n + q));
    if (p > 0) {
        const auto acov = arma_autocovariances(ar, ma, p);
        if (acov.gamma.empty()) return {};
        // covariance of w_i (i < p) with z_j is that at lag p + j - i, which ends at q
        Eigen::MatrixXd c = Eigen::MatrixXd::Zero(nz, p);
        for (int i = 0; i < p; ++i) {
            for (int j = 0; j < nz && p + j - i <= q; ++j) {
                const int lag = p + j - i;
                for (int k = lag; k <= q; ++k) c(j, i) += ma[idx(k)] * acov.psi[idx(k - lag)];
            }
        }
        Eigen::MatrixXd v(p, p);
        for (int i = 0; i < p; ++i) {
            const Eigen::VectorXd g = q > 0 ? filter.solve(c.col(i)) : Eigen::VectorXd(Eigen::VectorXd::Zero(nz));
            for (int j = 0; j < p; ++j) v(j, i) = acov.gamma[idx(std::abs(i - j))] - c.col(j).dot(g);
        }
        const Eigen::LLT<Eigen::MatrixXd> llt(v);
        if (llt.info() != Eigen::Success) return {};
        const Eigen::VectorXd first = llt.matrixL().solve(w.head(p) - c.transpose() * x);
        out.insert(out.end(), first.data(), first.data() + p);
    }
    for (int t = -q; t < nz; ++t) {
        double v = 0.0;
        for (int k = std::max(0, -t); k <= q && t + k < nz; ++k) v += ma[idx(k)] * x(t + k);
        out.push_back(v);
    }
    return out;
}

struct CoreFit {
    bool ok{false};
    bool converged{false};
    std::vector<double> arma, arma_se;
    Eigen::VectorXd beta;
    Eigen::MatrixXd cov;       // (X' V^-1 X)^-1
    double var{kNaN};
    double log_lik{kNaN};
    double bic2{kNaN};
    std::vector<double> resid;
};

struct CoreEval {
    bool ok{false};
    Eigen::VectorXd r;         // residuals times |V|^(1/2n)
    double log_det{0.0};
    Eigen::VectorXd beta;
    Eigen::VectorXd e;         // residuals
    Eigen::MatrixXd x;         // filtered regressors
};

CoreEval evaluate(const Eigen::VectorXd& w, const Eigen::MatrixXd& x, const Order& o, int sp,
                  const std::vector<double>& arma) {
    CoreEval ev;
    if (!stationary(arma.data(), o.p) || !stationary(arma.data() + o.p, o.sp)) return ev;
    const int n = static_cast<int>(w.size());
    const ArmaFilter filter(ar_poly(o, arma.data(), sp), ma_poly(o, arma.data(), sp), n);
    if (!filter.ok()) return ev;
    ev.log_det = filter.log_det();
    ev.e = w;
    filter.apply(ev.e.data());
    ev.x = x;
    for (Eigen::Index j = 0; j < x.cols(); ++j) filter.apply(ev.x.col(j).data());
    if (x.cols() > 0) {
        const Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(ev.x);
        if (qr.rank() < x.cols()) return ev;
        ev.beta = qr.solve(ev.e);
        ev.e -= ev.x * ev.beta;
    }
    ev.r = ev.e * std::exp(ev.log_det / (2.0 * n));
    ev.ok = ev.r.allFinite();
    return ev;
}

// Least squares in the scaled residuals (Levenberg-Marquardt); the regression coefficients are
// eliminated at every step.
CoreFit fit_core(const Eigen::VectorXd& w, const Eigen::MatrixXd& x, const Order& o, int sp,
                 std::vector<double> arma) {
    CoreFit fit;
    const size_t k = static_cast<size_t>(o.n_arma());
    const double n = static_cast<double>(w.size());
    if (w.size() <= x.cols() + o.n_arma() + 1) return fit;
    if (arma.size() != k) arma.assign(k, 0.1);
    CoreEval cur = evaluate(w, x, o, sp, arma);
    if (!cur.ok) {
        arma.assign(k, 0.1);
        cur = evaluate(w, x, o, sp, arma);
        if (!cur.ok) return fit;
    }
    double ssq = cur.r.squaredNorm();
    const double tiny = 1e-24 * std::max(w.squaredNorm(), 1e-300);
    if (!(ssq > tiny)) return fit;  // the regressors explain everything
    Eigen::MatrixXd jac(w.size(), static_cast<Eigen::Index>(k));
    const auto jacobian = [&] {
        for (size_t j = 0; j < k; ++j) {
            const double h = 1e-5;
            std::vector<double> up = arma, down = arma;
            up[j] += h;
            down[j] -= h;
            const CoreEval a = evaluate(w, x, o, sp, up);
            const CoreEval b = evaluate(w, x, o, sp, down);
            if (a.ok && b.ok) jac.col(static_cast<Eigen::Index>(j)) = (a.r - b.r) / (2.0 * h);
            else if (a.ok) jac.col(static_cast<Eigen::Index>(j)) = (a.r - cur.r) / h;
            else if (b.ok) jac.col(static_cast<Eigen::Index>(j)) = (cur.r - b.r) / h;
            else return false;
        }
        return jac.allFinite();
    };
    double lambda = 1e-3;
    std::vector<bool> held(k, false);
    const auto invert = [&](std::vector<double>& a) {
        double* theta = a.data() + o.p + o.sp;
        make_invertible(theta, o.q);
        make_invertible(theta + o.q, o.sq);
    };
    fit.converged = k == 0;
    for (int iter = 0; iter < 300 && !fit.converged; ++iter) {
        if (!jacobian()) break;
        for (size_t j = 0; j < k; ++j) {
            if (held[j]) jac.col(static_cast<Eigen::Index>(j)).setZero();
        }
        const Eigen::MatrixXd jtj = jac.transpose() * jac;
        const Eigen::VectorXd grad = jac.transpose() * cur.r;
        const auto newton_step = [&](double damping) {
            Eigen::MatrixXd a = jtj;
            for (Eigen::Index j = 0; j < a.rows(); ++j) {
                if (held[static_cast<size_t>(j)]) a(j, j) = 1.0;
                else a(j, j) += damping * (jtj(j, j) + 1e-12 * jtj.trace());
            }
            return Eigen::VectorXd(a.ldlt().solve(grad));
        };
        bool improved = false;
        for (int attempt = 0; attempt < 30; ++attempt) {
            const Eigen::VectorXd step = newton_step(lambda);
            if (!step.allFinite() || step.cwiseAbs().maxCoeff() < 1e-10) break;
            std::vector<double> trial = arma;
            for (size_t j = 0; j < k; ++j) trial[j] -= step(static_cast<Eigen::Index>(j));
            invert(trial);
            CoreEval next = evaluate(w, x, o, sp, trial);
            const double value = next.ok ? next.r.squaredNorm() : kNaN;
            if (value < ssq) {
                improved = ssq - value > 1e-12 * ssq;
                arma = std::move(trial);
                cur = std::move(next);
                ssq = value;
                lambda = std::max(lambda / 10.0, 1e-9);
                break;
            }
            lambda *= 10.0;
        }
        if (improved) continue;
        const Eigen::VectorXd step = newton_step(0.0);
        fit.converged = step.allFinite() && step.dot(grad) < 1e-6 * ssq;
        if (fit.converged) break;
        // Next to a unit root the likelihood is flat or falls off steeply and the linear model fails:
        // the other coefficients are optimised with that operator held
        bool more = false;
        for (const auto& [from, count] : {std::pair{0, o.p}, {o.p, o.sp}, {o.p + o.sp, o.q}, {o.p + o.sp + o.q, o.sq}}) {
            const auto roots = lag_roots(arma.data() + from, count);
            if (std::none_of(roots.begin(), roots.end(), [](const Root& r) { return r.modulus < 1.001; })) continue;
            for (int j = from; j < from + count; ++j) {
                more = more || !held[static_cast<size_t>(j)];
                held[static_cast<size_t>(j)] = true;
            }
        }
        if (!more) break;
        fit.converged = std::all_of(held.begin(), held.end(), [](bool h) { return h; });
        lambda = 1e-3;
    }
    invert(arma);
    CoreEval final_eval = evaluate(w, x, o, sp, arma);
    if (final_eval.ok) cur = std::move(final_eval);

    fit.ok = true;
    fit.arma = arma;
    fit.arma_se.assign(k, kNaN);
    fit.var = cur.e.squaredNorm() / n;
    fit.log_lik = -0.5 * (cur.log_det + n * (std::log(2.0 * std::numbers::pi * fit.var) + 1.0));
    fit.bic2 = (-2.0 * fit.log_lik + static_cast<double>(x.cols() + o.n_arma() + 1) * std::log(n)) / n;
    fit.beta = cur.beta;
    if (x.cols() > 0) {
        fit.cov = (cur.x.transpose() * cur.x).ldlt().solve(Eigen::MatrixXd::Identity(x.cols(), x.cols()));
    }
    const Eigen::VectorXd noise = x.cols() > 0 ? Eigen::VectorXd(w - x * cur.beta) : w;
    const auto scaled_residuals = [&](const std::vector<double>& a) {
        const ArmaFilter f(ar_poly(o, a.data(), sp), ma_poly(o, a.data(), sp), static_cast<int>(w.size()));
        const std::vector<double> e =
            f.ok() ? program_residuals(noise, ar_poly(o, a.data(), sp), ma_poly(o, a.data(), sp)) : std::vector<double>{};
        Eigen::VectorXd out = Eigen::Map<const Eigen::VectorXd>(e.data(), static_cast<Eigen::Index>(e.size()));
        return Eigen::VectorXd(out * std::exp(f.log_det() / (2.0 * n)));
    };
    // Information matrix from the derivatives of the residuals of the program, regression coefficients fixed
    bool have_jacobian = k > 0;
    for (size_t j = 0; j < k && have_jacobian; ++j) {
        std::vector<double> up = arma, down = arma;
        const auto inside = [&](const std::vector<double>& a) {
            return stationary(a.data(), o.p) && stationary(a.data() + o.p, o.sp);
        };
        up[j] += 1e-5;
        if (!inside(up)) up = arma;
        down[j] -= 1e-5;
        if (!inside(down)) down = arma;
        const Eigen::VectorXd a = scaled_residuals(up), b = scaled_residuals(down);
        have_jacobian = a.size() > 0 && a.size() == b.size() && up[j] > down[j];
        if (!have_jacobian) break;
        if (j == 0) jac.resize(a.size(), static_cast<Eigen::Index>(k));
        jac.col(static_cast<Eigen::Index>(j)) = (a - b) / (up[j] - down[j]);
    }
    if (have_jacobian && jac.allFinite()) {
        const Eigen::MatrixXd jtj = jac.transpose() * jac;
        const Eigen::FullPivLU<Eigen::MatrixXd> lu(jtj);
        if (lu.isInvertible()) {
            // As in the program, with the variance that is not scaled by the determinant
            const Eigen::MatrixXd cov = lu.inverse() * fit.var;
            for (size_t j = 0; j < k; ++j) {
                const auto jj = static_cast<Eigen::Index>(j);
                if (cov(jj, jj) > 0.0) fit.arma_se[j] = std::sqrt(cov(jj, jj));
            }
        }
    }
    fit.resid = program_residuals(noise, ar_poly(o, arma.data(), sp), ma_poly(o, arma.data(), sp));
    if (fit.resid.size() > static_cast<size_t>(w.size())) {  // as many as there are differenced values
        fit.resid.erase(fit.resid.begin(), fit.resid.end() - w.size());
    }
    if (fit.resid.empty()) fit.ok = false;
    return fit;
}

Eigen::VectorXd difference(const std::vector<double>& z, const Poly& delta) {
    const size_t lost = delta.size() - 1;
    Eigen::VectorXd w(static_cast<Eigen::Index>(z.size() - lost));
    for (size_t t = lost; t < z.size(); ++t) {
        double v = 0.0;
        for (size_t k = 0; k <= lost; ++k) v += delta[k] * z[t - k];
        w(static_cast<Eigen::Index>(t - lost)) = v;
    }
    return w;
}

std::vector<double> transformed_series(const Series& s, const Model& m) {
    std::vector<double> z(s.y.size());
    for (int t = 0; t < s.n(); ++t) {
        const double prior = m.leap_prior ? leap_year_factor(s, t) : 1.0;
        z[static_cast<size_t>(t)] = transformed(m.transform, s.y[static_cast<size_t>(t)] / prior);
    }
    return z;
}

Eigen::MatrixXd differenced_regressors(const Series& s, const std::vector<Regressor>& regs, const Poly& delta) {
    const Eigen::Index n_diff = s.n() - static_cast<Eigen::Index>(delta.size()) + 1;
    Eigen::MatrixXd x(n_diff, static_cast<Eigen::Index>(regs.size()));
    std::vector<double> col(s.y.size());
    for (size_t j = 0; j < regs.size(); ++j) {
        const auto jj = static_cast<Eigen::Index>(j);
        if (regs[j].kind == RegKind::Constant) {  // the mean of the differenced series
            x.col(jj).setOnes();
            continue;
        }
        for (int t = 0; t < s.n(); ++t) col[static_cast<size_t>(t)] = regressor_value(s, regs[j], t);
        x.col(jj) = difference(col, delta);
    }
    return x;
}

// Ljung-Box statistic of x at `lags` lags (acf.f)
double ljung_box(const std::vector<double>& x, int lags) {
    const int n = static_cast<int>(x.size());
    const double mean = std::accumulate(x.begin(), x.end(), 0.0) / n;
    double c0 = 0.0;
    for (double v : x) c0 += (v - mean) * (v - mean);
    double q = 0.0;
    for (int k = 1; k <= lags; ++k) {
        double c = 0.0;
        for (int t = k; t < n; ++t) c += (x[static_cast<size_t>(t)] - mean) * (x[static_cast<size_t>(t - k)] - mean);
        q += (c / c0) * (c / c0) / (n - k);
    }
    return q * n * (n + 2.0);
}

int ljung_box_lags(int sp, int n) {
    int lags = sp == 12 ? 24 : 4 * sp;
    if (sp == 4 && n >= 18 && n <= 22) lags = 6;
    return lags >= n ? n / 2 : lags;
}

}  // namespace

std::string Order::label() const {
    const auto part = [](int a, int b, int c) {
        return "(" + std::to_string(a) + " " + std::to_string(b) + " " + std::to_string(c) + ")";
    };
    return part(p, d, q) + part(sp, sd, sq);
}

bool Model::has(RegKind k) const {
    return std::any_of(regs.begin(), regs.end(), [k](const Regressor& r) { return r.kind == k; });
}

double Model::t_of(RegKind k) const {
    for (size_t j = 0; j < regs.size() && j < beta.size(); ++j) {
        if (regs[j].kind == k) return beta_se[j] > 0.0 ? beta[j] / beta_se[j] : kNaN;
    }
    return kNaN;
}

st::core::Result<void> estimate(const Series& s, Model& m) {
    m.seasonal_period = s.sp;
    const Poly delta = diff_poly(m.order, s.sp);
    const int n_diff = s.n() - static_cast<int>(delta.size()) + 1;
    if (n_diff <= m.order.n_arma() + static_cast<int>(m.regs.size()) + 2) {
        return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                    "The series is too short for the regARIMA model " + m.order.label() + ".");
    }
    const std::vector<double> z = transformed_series(s, m);
    const CoreFit fit = fit_core(difference(z, delta), differenced_regressors(s, m.regs, delta), m.order, s.sp, m.arma);
    if (!fit.ok) {
        return st::core::make_error(st::core::ErrorCode::ConvergenceFailed,
                                    "The regARIMA model " + m.order.label() + " could not be estimated: the series may be exactly predictable or its values too extreme.");
    }
    m.arma = fit.arma;
    m.arma_se = fit.arma_se;
    m.converged = fit.converged;
    m.var = fit.var;
    m.log_lik = fit.log_lik;
    m.bic2 = fit.bic2;
    m.resid = fit.resid;
    m.n_diff = n_diff;
    m.beta.assign(m.regs.size(), 0.0);
    m.beta_se.assign(m.regs.size(), kNaN);
    m.beta_cov = fit.cov * fit.var;
    for (size_t j = 0; j < m.regs.size(); ++j) {
        const auto jj = static_cast<Eigen::Index>(j);
        m.beta[j] = fit.beta(jj);
        m.beta_se[j] = std::sqrt(std::max(0.0, m.beta_cov(jj, jj)));
    }
    double jacobian = 0.0;
    for (size_t t = delta.size() - 1; t < s.y.size(); ++t) {
        if (m.transform == Transform::SquareRoot && s.y[t] == 0.0) continue;  // as in the Census program
        const double prior = m.leap_prior ? leap_year_factor(s, static_cast<int>(t)) : 1.0;
        jacobian += log_jacobian(m.transform, s.y[t] / prior) - std::log(prior);
    }
    const double ll = m.log_lik + jacobian;
    const double n = n_diff;
    const double np = m.n_param = m.order.n_arma() + static_cast<int>(m.regs.size()) + 1;
    m.aic = -2.0 * (ll - np);
    m.aicc = n > np + 1.0 ? -2.0 * (ll - n * np / (n - np - 1.0)) : kNaN;
    m.hq = -2.0 * (ll - std::log(std::log(n)) * np);
    m.bic = -2.0 * ll + np * std::log(n);
    return {};
}

double outlier_critical_value(int n, double alpha) {
    if (n <= 1) return st::math::normal_quantile(1.0 - alpha / 2.0);
    const auto a_of = [](double k) { return std::sqrt(2.0 * std::log(k)); };
    const auto b_of = [&](double k) {
        return (std::log(std::log(k)) + std::log(4.0 * std::numbers::pi)) / (2.0 * a_of(k));
    };
    const auto ljung = [&](double k) {  // setcvl.f
        const double pmod = 2.0 - std::sqrt(1.0 + alpha);
        return -std::log(-0.5 * std::log(pmod)) / a_of(k) + a_of(k) - b_of(k);
    };
    const double nodes[] = {2.0, 100.0, 200.0};
    Eigen::Matrix3d x;
    Eigen::Vector3d y;
    for (int i = 0; i < 3; ++i) {
        x(i, 0) = 1.0;
        x(i, 1) = b_of(nodes[i]);
        x(i, 2) = a_of(nodes[i]);
        y(i) = i == 0 ? st::math::normal_quantile((1.0 + std::sqrt(1.0 - alpha)) / 2.0) : ljung(nodes[i]);
    }
    const Eigen::Vector3d c = x.fullPivLu().solve(y);
    return c(0) + c(1) * b_of(n) + c(2) * a_of(n);
}

namespace {

// ---- Automatic choices ---------------------------------------------------------------------

int kind_rank(RegKind k) {
    switch (k) {
        case RegKind::Constant: return 0;
        case RegKind::LeapYear: return 1;
        case RegKind::Weekday:
        case RegKind::TradingDay: return 2;
        case RegKind::Easter: return 3;
        default: return 4;
    }
}

void insert_regressor(Model& m, const Regressor& r) {
    auto pos = m.regs.begin();
    while (pos != m.regs.end() && kind_rank(pos->kind) <= kind_rank(r.kind)) ++pos;
    m.regs.insert(pos, r);
}

template <typename Pred>
void remove_regressors(Model& m, Pred pred) {
    m.regs.erase(std::remove_if(m.regs.begin(), m.regs.end(), pred), m.regs.end());
    m.beta.clear();
    m.beta_se.clear();
}

bool is_trading_day(const Regressor& r) {
    return r.kind == RegKind::Weekday || r.kind == RegKind::TradingDay || r.kind == RegKind::LeapYear;
}

void set_order(Model& m, const Order& o) {
    m.order = o;
    m.arma.assign(static_cast<size_t>(o.n_arma()), 0.1);
}

double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t h = v.size() / 2;
    return v.size() % 2 == 1 ? v[h] : (v[h - 1] + v[h]) / 2.0;
}

class Selector {
public:
    Selector(const Series& s, const RegArimaOptions& opt, const st::core::JobContext& job)
        : s_(s), opt_(opt), job_(job) {}

    st::core::Result<RegArimaResult> run() {
        cv_ = opt_.detect_outliers ? opt_.critical_value.value_or(outlier_critical_value(s_.n())) : 1000001.0;
        if (auto r = choose_transform(); !r) return r.error();
        if (opt_.order) {
            set_order(m_, *opt_.order);
            if (opt_.order_constant) insert_regressor(m_, {RegKind::Constant});
            if (auto r = estimate(s_, m_); !r) return r.error();
            if (auto r = test_calendar(); !r) return r.error();
            if (opt_.detect_outliers) {
                if (auto r = detect_outliers(); !r) return r.error();
            }
        } else {
            if (auto r = select_model(); !r) return r.error();
        }
        if (auto r = estimate(s_, m_); !r) return r.error();
        if (!m_.converged) result_.notes.push_back("The estimation of the regARIMA model did not converge.");
        const Check c = check();
        result_.ljung_box = c.q;
        result_.ljung_box_df = c.df;
        result_.ljung_box_p = c.df > 0 ? st::math::chi2_sf(c.q, c.df) : kNaN;
        result_.critical_value = opt_.detect_outliers ? cv_ : kNaN;
        result_.model = m_;
        return result_;
    }

private:
    struct Check {
        double confidence{0.0};  // 1 - p of the Ljung-Box statistic
        double q{kNaN};
        int df{0};
        double rse{kNaN};
        double t_mean{0.0};
    };

    // trnaic.f: the airline model for the original and the logged data
    st::core::Result<void> choose_transform() {
        const auto with_user_terms = [&](Transform f) {
            Model m;
            m.transform = f;
            set_order(m, Order{0, 1, 1, 0, 1, 1});
            if (opt_.trading_day == TradingDayChoice::SixCoefficients || opt_.trading_day == TradingDayChoice::OneCoefficient) {
                add_trading_day(m, opt_.trading_day);
            }
            if (opt_.easter == EasterChoice::Window) insert_regressor(m, {RegKind::Easter, opt_.easter_window});
            return m;
        };
        if (opt_.transform) {
            m_ = with_user_terms(*opt_.transform);
            return {};
        }
        if (*std::min_element(s_.y.begin(), s_.y.end()) <= 0.0) {
            result_.notes.push_back("No transformation: the series contains values that are not positive.");
            m_ = with_user_terms(Transform::None);
            return {};
        }
        Model none = with_user_terms(Transform::None);
        Model log = with_user_terms(Transform::Log);
        if (opt_.order && opt_.order != none.order) {
            set_order(none, *opt_.order);
            set_order(log, *opt_.order);
        }
        if (opt_.order && opt_.order_constant) {
            insert_regressor(none, {RegKind::Constant});
            insert_regressor(log, {RegKind::Constant});
        }
        if (auto r = estimate(s_, none); !r) return r.error();
        if (auto r = estimate(s_, log); !r) return r.error();
        result_.aicc_none = none.aicc;
        result_.aicc_log = log.aicc;
        // The logarithm is preferred unless the original data are better by more than 2
        m_ = with_user_terms(log.aicc - 2.0 < none.aicc ? Transform::Log : Transform::None);
        return {};
    }

    void add_trading_day(Model& m, TradingDayChoice c) const {
        if (c == TradingDayChoice::None) return;
        bool regressor = m.transform == Transform::None;
        for (int t = 0; t < s_.n() && m.transform == Transform::Logistic; ++t) {  // dividing must not lead out of (0, 1)
            regressor = regressor || !(s_.y[static_cast<size_t>(t)] / leap_year_factor(s_, t) < 1.0);
        }
        if (regressor) insert_regressor(m, {RegKind::LeapYear});
        else m.leap_prior = true;
        if (c == TradingDayChoice::OneCoefficient) {
            insert_regressor(m, {RegKind::Weekday});
        } else {
            for (int d = 1; d <= 6; ++d) insert_regressor(m, {RegKind::TradingDay, d});
        }
    }

    static void remove_trading_day(Model& m) {
        remove_regressors(m, is_trading_day);
        m.leap_prior = false;
    }

    // tdaic.f and easaic.f
    st::core::Result<void> test_calendar() {
        if (job_.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        if (opt_.trading_day == TradingDayChoice::Automatic) {
            Model none = m_;
            remove_trading_day(none);
            none.arma.assign(none.arma.size(), 0.1);
            if (auto r = estimate(s_, none); !r) return r.error();
            Model best;
            bool found = false;
            for (const TradingDayChoice c : {TradingDayChoice::SixCoefficients, TradingDayChoice::OneCoefficient}) {
                Model trial = none;
                trial.arma.assign(trial.arma.size(), 0.1);
                add_trading_day(trial, c);
                if (!estimate(s_, trial) || !std::isfinite(trial.aicc)) continue;
                if (!found || trial.aicc <= best.aicc) best = std::move(trial);
                found = true;
            }
            m_ = found && none.aicc - best.aicc > 0.0 ? std::move(best) : std::move(none);
        }
        if (opt_.easter == EasterChoice::Automatic) {
            const auto easter = [](const Regressor& r) { return r.kind == RegKind::Easter; };
            Model none = m_;
            remove_regressors(none, easter);
            none.arma.assign(none.arma.size(), 0.1);
            if (auto r = estimate(s_, none); !r) return r.error();
            Model best;
            bool found = false;
            for (const int window : {1, 8, 15}) {
                Model trial = none;
                trial.arma.assign(trial.arma.size(), 0.1);
                insert_regressor(trial, {RegKind::Easter, window});
                if (!estimate(s_, trial) || !std::isfinite(trial.aicc)) continue;
                if (!found || best.aicc - trial.aicc > 0.0) best = std::move(trial);
                found = true;
            }
            m_ = found && none.aicc - best.aicc > 0.0 ? std::move(best) : std::move(none);
        }
        return {};
    }

    // chkmu.f: true when the model keeps a constant
    bool test_constant(double limit) {
        Model trial = m_;
        if (!trial.has(RegKind::Constant)) insert_regressor(trial, {RegKind::Constant});
        const bool keep = estimate(s_, trial) && trial.converged && std::abs(trial.t_of(RegKind::Constant)) >= limit;
        if (keep) m_ = std::move(trial);
        else remove_regressors(m_, [](const Regressor& r) { return r.kind == RegKind::Constant; });
        return keep;
    }

    // idotlr.f: adds the most significant outlier until none is left, then removes the ones that
    // lost their significance
    st::core::Result<void> detect_outliers() {
        const int n = s_.n();
        const std::array<RegKind, 3> kinds{RegKind::AO, RegKind::LS, RegKind::TC};
        const std::array<bool, 3> wanted{opt_.ao, opt_.ls, opt_.tc};
        std::vector<std::array<bool, 3>> open(static_cast<size_t>(n), wanted);
        open[0][1] = false;
        if (opt_.ao && opt_.ls) open[1][1] = open[static_cast<size_t>(n - 1)][1] = false;
        if (opt_.ao && opt_.tc) open[static_cast<size_t>(n - 1)][2] = false;
        for (const Regressor& r : m_.regs) {
            for (size_t k = 0; k < 3; ++k) {
                if (r.kind == kinds[k]) open[static_cast<size_t>(r.arg)][k] = false;
            }
        }
        if (auto r = estimate(s_, m_); !r) return r.error();
        const Poly delta = diff_poly(m_.order, s_.sp);
        const std::vector<double> z = transformed_series(s_, m_);
        std::vector<double> col(static_cast<size_t>(n));
        while (true) {
            if (job_.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
            std::vector<double> abs_resid(m_.resid.size());
            std::transform(m_.resid.begin(), m_.resid.end(), abs_resid.begin(), [](double v) { return std::abs(v); });
            const double sigma = median_of(std::move(abs_resid)) / 0.6745;
            if (!(sigma > 0.0)) break;
            const ArmaFilter filter(ar_poly(m_), ma_poly(m_), m_.n_diff);
            if (!filter.ok()) break;
            Eigen::VectorXd y = difference(z, delta);
            Eigen::MatrixXd x = differenced_regressors(s_, m_.regs, delta);
            filter.apply(y.data());
            for (Eigen::Index j = 0; j < x.cols(); ++j) filter.apply(x.col(j).data());
            Eigen::MatrixXd basis = x;  // orthonormal columns
            for (Eigen::Index j = 0; j < basis.cols(); ++j) {
                for (int pass = 0; pass < 2; ++pass) {
                    for (Eigen::Index i = 0; i < j; ++i) basis.col(j) -= basis.col(i).dot(basis.col(j)) * basis.col(i);
                }
                basis.col(j) /= std::max(basis.col(j).norm(), 1e-300);
            }
            y -= basis * (basis.transpose() * y).eval();
            double best = 0.0;
            size_t best_kind = 0;
            int best_t = -1;
            const int lost = static_cast<int>(delta.size()) - 1;
            for (int t = 0; t < n; ++t) {
                for (size_t k = 0; k < 3; ++k) {
                    if (!open[static_cast<size_t>(t)][k]) continue;
                    const Regressor r{kinds[k], t, true};
                    const int from = k == 1 && lost == 0 ? 0 : t;
                    std::fill(col.begin(), col.end(), 0.0);
                    for (int i = from; i < n; ++i) {
                        // A level shift is taken as a step up at t: the same up to a constant that differencing removes
                        col[static_cast<size_t>(i)] = k == 1 && lost > 0 ? 1.0 : regressor_value(s_, r, i);
                    }
                    Eigen::VectorXd o = difference(col, delta);
                    filter.apply(o.data(), std::max(0, from - lost));
                    const double full = o.squaredNorm();
                    const Eigen::VectorXd proj = basis.transpose() * o;
                    const double rest = full - proj.squaredNorm();
                    if (!(rest > 1e-10 * full)) {
                        open[static_cast<size_t>(t)][k] = false;
                        continue;
                    }
                    const double tval = o.dot(y) / std::sqrt(rest) / sigma;
                    // Of equivalent outliers (a level shift after an additive outlier) the last one is taken
                    if (std::abs(tval) > cv_ && std::abs(tval) > std::abs(best) * (1.0 - 1e-9)) {
                        best = tval;
                        best_kind = k;
                        best_t = t;
                    }
                }
            }
            if (best_t < 0) break;
            open[static_cast<size_t>(best_t)][best_kind] = false;
            Model trial = m_;
            trial.regs.push_back({kinds[best_kind], best_t, true});
            if (!estimate(s_, trial)) break;
            m_ = std::move(trial);
        }
        while (true) {
            if (job_.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
            size_t weakest = m_.regs.size();
            double smallest = cv_;
            for (size_t j = 0; j < m_.regs.size(); ++j) {
                if (!m_.regs[j].automatic) continue;
                const double t = std::abs(m_.beta[j] / m_.beta_se[j]);
                if (t < smallest) {
                    smallest = t;
                    weakest = j;
                }
            }
            if (weakest == m_.regs.size()) break;
            m_.regs.erase(m_.regs.begin() + static_cast<std::ptrdiff_t>(weakest));
            if (auto r = estimate(s_, m_); !r) return r.error();
        }
        return {};
    }

    [[nodiscard]] int n_outliers() const {
        return static_cast<int>(std::count_if(m_.regs.begin(), m_.regs.end(), [](const Regressor& r) { return r.automatic; }));
    }

    static void drop_outliers(Model& m) { remove_regressors(m, [](const Regressor& r) { return r.automatic; }); }

    // mdlchk.f
    [[nodiscard]] Check check() const {
        Check c;
        const int n = static_cast<int>(m_.resid.size());
        const int lags = ljung_box_lags(s_.sp, n);
        c.df = lags - m_.order.n_arma();
        c.q = ljung_box(m_.resid, lags);
        c.confidence = c.df > 0 ? 1.0 - st::math::chi2_sf(c.q, c.df) : 1.0;
        double mean = 0.0, square = 0.0;
        for (double a : m_.resid) {
            mean += a / n;
            square += a * a / n;
        }
        const double sd = std::sqrt(std::max(0.0, square - mean * mean) / n);
        c.t_mean = sd > 0.0 ? mean / sd : 0.0;
        c.rse = std::sqrt(m_.var);
        return c;
    }

    // pass0.f: drops calendar terms and a constant that are not significant
    bool drop_weak_terms(double constant_limit) {
        bool td = false, td_used = false, easter = false, easter_used = false;
        for (size_t j = 0; j < m_.regs.size(); ++j) {
            const double t = std::abs(m_.beta[j] / m_.beta_se[j]);
            if (is_trading_day(m_.regs[j])) {
                td = true;
                td_used = td_used || t >= 1.96;
            }
            if (m_.regs[j].kind == RegKind::Easter) {
                easter = true;
                easter_used = easter_used || t >= 1.96;
            }
        }
        if (td && !td_used) td_used = std::abs(derived_sunday_t()) >= 1.96;
        const bool drop_td = td && !td_used && opt_.trading_day == TradingDayChoice::Automatic;
        const bool drop_easter = easter && !easter_used && opt_.easter == EasterChoice::Automatic;
        const bool drop_constant = m_.has(RegKind::Constant) && std::abs(m_.t_of(RegKind::Constant)) < constant_limit;
        if (drop_td) remove_trading_day(m_);
        if (drop_easter) remove_regressors(m_, [](const Regressor& r) { return r.kind == RegKind::Easter; });
        if (drop_constant) remove_regressors(m_, [](const Regressor& r) { return r.kind == RegKind::Constant; });
        return drop_td || drop_easter || drop_constant;
    }

    // tstdrv.f: t value of the coefficient of Sunday (six coefficients) or of the weekend
    [[nodiscard]] double derived_sunday_t() const {
        double sum = 0.0, var = 0.0;
        for (size_t i = 0; i < m_.regs.size(); ++i) {
            if (m_.regs[i].kind != RegKind::TradingDay && m_.regs[i].kind != RegKind::Weekday) continue;
            sum -= m_.beta[i];
            for (size_t j = 0; j < m_.regs.size(); ++j) {
                if (m_.regs[j].kind != m_.regs[i].kind) continue;
                var += m_.beta_cov(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
            }
        }
        return var > 0.0 ? sum / std::sqrt(var) : 0.0;
    }

    // The transformed series without the regression effects (rmfix.f); the constant stays in.
    [[nodiscard]] std::vector<double> linearised() const {
        std::vector<double> z = transformed_series(s_, m_);
        for (size_t j = 0; j < m_.regs.size(); ++j) {
            if (m_.regs[j].kind == RegKind::Constant) continue;
            for (int t = 0; t < s_.n(); ++t) z[static_cast<size_t>(t)] -= m_.beta[j] * regressor_value(s_, m_.regs[j], t);
        }
        return z;
    }

    struct UnitRoots {
        int regular{0}, seasonal{0};
        double max_regular{-99999.0}, max_seasonal{-99999.0};
        bool stationary{true};
    };

    // chkrt1.f
    static UnitRoots unit_roots(const Order& o, const std::vector<double>& arma, double limit) {
        UnitRoots out;
        const auto scan = [&](const double* c, int count, int& units, double& largest) {
            for (const Root& r : lag_roots(c, count)) {
                if (r.modulus < 1.0) out.stationary = false;
                const double re = r.value.real(), im = r.value.imag();
                if (r.modulus <= limit && im <= 0.05 && re > 0.0) ++units;  // the sign of im counts, as in chkrt1.f
                else if (im <= 0.02 && re > 0.0) largest = std::max(largest, 1.0 / r.modulus);
            }
        };
        scan(arma.data(), o.p, out.regular, out.max_regular);
        scan(arma.data() + o.p, o.sp, out.seasonal, out.max_seasonal);
        return out;
    }

    // amdest.f and hrest.f: least squares estimates on lagged values and residuals of a long
    // autoregression (Hannan-Rissanen). Empty when they cannot be computed.
    static std::vector<double> hannan_rissanen(const Order& o, int sp, const Eigen::VectorXd& w) {
        const int n = static_cast<int>(w.size());
        const int p = o.p + sp * o.sp, q = o.q + sp * o.sq;
        const auto regress = [&](const Eigen::VectorXd& x, int pr, int ps, int qr, int qs, int min_lags) {
            std::vector<double> out;
            const int m = static_cast<int>(x.size());
            const int n35 = static_cast<int>(std::pow(std::log(static_cast<double>(m)), 2.0));
            const int floor_lags = std::max(n35, min_lags);
            int lags = std::max(floor_lags, n35);
            if (lags >= m) lags = std::min(floor_lags, m - m / 4);
            lags = std::min(lags, 50);
            Eigen::VectorXd a = Eigen::VectorXd::Zero(m);
            if (qr + qs > 0) {
                const Eigen::VectorXd c = x.array() - x.mean();
                std::vector<double> r(static_cast<size_t>(lags) + 1);
                const double c0 = c.squaredNorm();
                if (!(c0 > 0.0)) return out;
                for (int k = 0; k <= lags; ++k) r[static_cast<size_t>(k)] = c.head(m - k).dot(c.tail(m - k)) / c0;
                std::vector<double> phi, prev;
                double pv = 1.0;
                for (int k = 1; k <= lags; ++k) {
                    double sum = r[static_cast<size_t>(k)];
                    for (int j = 1; j < k; ++j) sum -= phi[static_cast<size_t>(j - 1)] * r[static_cast<size_t>(k - j)];
                    const double pacf = sum / pv;
                    prev = phi;
                    phi.push_back(pacf);
                    for (int j = 1; j < k; ++j) {
                        phi[static_cast<size_t>(j - 1)] = prev[static_cast<size_t>(j - 1)] - pacf * prev[static_cast<size_t>(k - 1 - j)];
                    }
                    pv *= 1.0 - pacf * pacf;
                    if (!(pv > 0.0)) return out;
                }
                for (int t = 0; t < m; ++t) {
                    a(t) = x(t);
                    for (int j = 1; j <= std::min(lags, t); ++j) a(t) -= phi[static_cast<size_t>(j - 1)] * x(t - j);
                }
            }
            const int cols = pr + ps * (pr + 1) + qr + qs * (qr + 1);
            const int lost = std::max(pr + sp * ps, qr + sp * qs);
            const int rows = m - lost;
            if (rows <= cols) return out;
            Eigen::MatrixXd xm(rows, cols);
            Eigen::VectorXd ym(rows);
            for (int i = 0; i < rows; ++i) {
                const int t = lost + i;
                int c = 0;
                for (int j = 1; j <= pr; ++j) xm(i, c++) = -x(t - j);
                for (int j = 1; j <= ps; ++j) {
                    for (int k = 0; k <= pr; ++k) xm(i, c++) = -x(t - j * sp - k);
                }
                for (int j = 1; j <= qr; ++j) xm(i, c++) = a(t - j);
                for (int j = 1; j <= qs; ++j) {
                    for (int k = 0; k <= qr; ++k) xm(i, c++) = a(t - j * sp - k);
                }
                ym(i) = x(t);
            }
            const Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qrd(xm);
            if (qrd.rank() < cols) return out;
            const Eigen::VectorXd b = qrd.solve(ym);
            if (!b.allFinite()) return out;
            for (int j = 0; j < pr; ++j) out.push_back(-b(j));
            for (int j = 1; j <= ps; ++j) out.push_back(-b((pr + 1) * j - 1));
            const int base = pr + ps * (pr + 1);
            for (int j = 0; j < qr; ++j) out.push_back(-b(base + j));
            for (int j = 1; j <= qs; ++j) out.push_back(-b(base + (qr + 1) * j - 1));
            return out;
        };
        std::vector<double> arma = regress(w, o.p, o.sp, o.q, o.sq, std::max(p, 2 * q));
        if (arma.empty() || p == 0 || q == 0) return arma;
        // The moving average part again, from the series without its autoregressive part
        const Poly ar = ar_poly(o, arma.data(), sp);
        Eigen::VectorXd u(n - p);
        for (int t = p; t < n; ++t) {
            double v = 0.0;
            for (int k = 0; k <= p; ++k) v += ar[static_cast<size_t>(k)] * w(t - k);
            u(t - p) = v;
        }
        const std::vector<double> ma = regress(u, 0, 0, o.q, o.sq, 2 * q);
        if (ma.empty()) return {};
        std::copy(ma.begin(), ma.end(), arma.begin() + o.p + o.sp);
        return arma;
    }

    struct Differences {
        int d{0}, sd{0};
        bool constant{false};
    };

    // iddiff.f: the number of regular and seasonal differences (at most 2 and 1)
    Differences identify_differences(const std::vector<double>& z) {
        const int sp = s_.sp;
        int d = 0, sd = 0;
        const UnitRoots nothing;
        double max_r = nothing.max_regular, max_s = nothing.max_seasonal;
        bool retry = false;
        Order o;
        const auto ml = [&](const Order& order, const std::vector<double>& start, bool constant) {
            const Eigen::VectorXd w = difference(z, diff_poly(order, sp));
            Eigen::MatrixXd x(w.size(), constant ? 1 : 0);
            x.setOnes();
            return fit_core(w, x, order, sp, start);
        };
        for (int round = 1;;) {
            if (round == 1) o = Order{2, 0, 0, 1, 0, 0};
            else o = Order{1, d, 1, 1, sd, 1};
            Eigen::VectorXd w = difference(z, diff_poly(o, sp));
            w.array() -= w.mean();
            std::vector<double> arma = hannan_rissanen(o, sp, w);
            bool use_ml = arma.empty();
            bool failed = false;
            std::vector<double> start = arma.empty() ? std::vector<double>{0.1, 0.1, round == 1 ? 0.1 : 0.2, 0.2} : arma;
            start.resize(static_cast<size_t>(o.n_arma()));
            UnitRoots roots;
            if (round == 1 && !use_ml) {
                roots = unit_roots(o, arma, 1.0 / 0.96);
                if (!roots.stationary) {
                    use_ml = true;
                    start.assign(3, 0.1);
                }
            }
            if (retry) {
                use_ml = true;
                start.assign(static_cast<size_t>(o.n_arma()), 0.1);
            }
            if (d == 0 && sd == 0 && round > 2) use_ml = true;
            if (use_ml) {
                const CoreFit fit = ml(o, start, false);
                failed = !fit.ok;
                if (fit.ok) arma = fit.arma;
                else if (arma.empty()) arma.assign(static_cast<size_t>(o.n_arma()), 0.0);
                if (round == 1) roots = unit_roots(o, arma, 1.0 / 0.96);
            }
            int changes = 0;
            retry = false;
            if (round == 1) {
                max_r = roots.max_regular;
                max_s = roots.max_seasonal;
                d += roots.regular;
                sd += roots.seasonal;
            } else {
                const double ar = arma[0], sar = arma[1], ma = arma[2], sma = arma[3];
                constexpr double kUpper = 0.88;
                double near_one = 1.005 - kUpper;
                cancel_ -= 0.002;
                if (!failed && kUpper >= 0.869) near_one += kUpper - 0.869;
                if (std::abs(1.0 - ar) <= near_one) {
                    if (ar > 1.02) {
                        retry = true;
                        changes = 1;
                    } else if (std::abs(ar - ma) > cancel_) {
                        ++changes;
                        ++d;
                    }
                } else if (std::abs(ar) > 1.12) {
                    retry = true;
                    changes = 1;
                }
                if (std::abs(1.0 - sar) <= 0.19) {
                    if (sar > 1.02) {
                        retry = true;
                        changes = 1;
                    } else if (std::abs(sar - sma) > cancel_ && sd == 0) {
                        ++changes;
                        ++sd;
                        if (retry) {
                            retry = false;
                            --changes;
                        }
                    }
                } else if (std::abs(sar) > 1.12) {
                    retry = true;
                    changes = 1;
                }
                const auto difference_more = [&] {
                    if (retry && changes == 1) {
                        retry = false;
                        changes = 0;
                    }
                    ++changes;
                    if (max_r > max_s) ++d;
                    else ++sd;
                };
                if ((std::abs(ar - ma) <= cancel_ || std::abs(sar - sma) <= cancel_) && round == 2 && d == 0 && sd == 0 &&
                    (max_r >= 0.9 || max_s >= 0.9)) {
                    difference_more();
                }
                // The two limits, 0.16 and 0.17, are those of iddiff.f.
                const bool seasonal_16 = std::abs(1.0 - sar) <= 0.16;
                const bool seasonal_17 = !seasonal_16 || std::abs(1.0 - sar) <= 0.17;
                if (round == 2 && d == 0 && sd == 0 &&
                    (((std::abs(1.0 - ar) <= 0.15 || seasonal_16) && (max_r >= 0.9 || max_s >= 0.88)) ||
                     ((std::abs(1.0 - ar) <= 0.16 || seasonal_17) && (max_r >= 0.91 || max_s >= 0.89)))) {
                    difference_more();
                }
                if (d == 0 && sd == 0 && (std::abs(1.0 - ar) <= 0.15 || std::abs(1.0 - sar) <= 0.25)) {
                    max_r = ar;
                    max_s = sar;
                    if (max_r > max_s) ++d;
                    else ++sd;
                }
                if (changes == 2) {  // only one of the two at a time
                    --d;
                    --sd;
                    if (failed) {
                        if (std::abs(ar) > std::abs(sar)) ++d;
                        else ++sd;
                    } else if (max_r > max_s) {
                        if (max_r > -9999.0) ++d;
                    } else if (max_s > -9999.0) {
                        ++sd;
                    }
                }
            }
            ++round;
            if (d >= 3) {
                d = 2;
                changes = 0;
            }
            if (sd >= 2) {
                sd = 1;
                changes = 0;
            }
            if (!((changes >= 1 && round <= 7) || round == 2)) break;
        }
        Differences out{d, sd, true};
        const int n = s_.n();
        if (d == 0 && sd == 0) {
            double mean = 0.0, square = 0.0;
            for (double v : z) {
                mean += v / n;
                square += v * v / n;
            }
            const double limit = n <= 80 ? 1.96 : n <= 200 ? 2.0 : 2.55;
            out.constant = std::abs(std::sqrt(static_cast<double>(n)) * mean / std::sqrt(square)) >= limit;
        } else {
            const CoreFit fit = ml(o, std::vector<double>(static_cast<size_t>(o.n_arma()), 0.1), true);
            const double t = fit.ok ? fit.beta(0) / std::sqrt(fit.cov(0, 0) * fit.var) : 0.0;
            const double limit = n <= 80 ? 1.96 : n <= 155 ? 1.98 : n <= 230 ? 2.1 : n <= 350 ? 2.3 : 2.5;
            out.constant = std::abs(t) >= limit;
        }
        return out;
    }

    // amdid.f: the orders with the best criterion BIC2 for given differences
    st::core::Result<Order> identify_orders(const std::vector<double>& z, int d, int sd) {
        struct Entry {
            Order order;
            double bic;
        };
        std::vector<Entry> best;  // ascending, at most five
        std::vector<Order> tried;
        const int sp = s_.sp;
        const Eigen::VectorXd w = difference(z, diff_poly(Order{0, d, 0, 0, sd, 0}, sp));
        const Eigen::MatrixXd none(w.size(), 0);
        const auto consider = [&](const Order& o) {
            if (std::any_of(best.begin(), best.end(), [&](const Entry& e) { return e.order == o; })) return;
            const CoreFit fit = fit_core(w, none, o, sp, {});
            if (!fit.ok || !fit.converged) return;
            const auto pos = std::find_if(best.begin(), best.end(), [&](const Entry& e) { return e.bic > fit.bic2; });
            best.insert(pos, {o, fit.bic2});
            if (best.size() > 5) best.pop_back();
        };
        for (int p = 0; p <= 1; ++p) {
            for (int q = 0; q <= 1; ++q) consider(Order{3, d, 0, p, sd, q});
        }
        Order cur{0, d, 0, 0, sd, 0};
        if (!best.empty()) {
            cur.sp = best[0].order.sp;
            cur.sq = best[0].order.sq;
        }
        best.clear();
        for (int p = 0; p <= 2; ++p) {
            for (int q = 0; q <= 2; ++q) {
                if (job_.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
                consider(Order{p, d, q, cur.sp, sd, cur.sq});
            }
        }
        if (best.empty()) {
            return st::core::make_error(st::core::ErrorCode::ConvergenceFailed,
                                        "The automatic model selection could not estimate any ARIMA model for this series.");
        }
        cur.p = best[0].order.p;
        cur.q = best[0].order.q;
        if (cur.n_arma() == 0 && best.size() > 1) {
            cur.p = best[1].order.p;
            cur.q = best[1].order.q;
        }
        for (int p = 0; p <= (sd == 1 ? 0 : 1); ++p) {
            for (int q = 0; q <= 1; ++q) consider(Order{cur.p, d, cur.q, p, sd, q});
        }
        result_.best_five.clear();
        for (const Entry& e : best) result_.best_five.emplace_back(e.order, e.bic);

        // A simpler model that is nearly as good is preferred
        size_t chosen = 0;
        const double spread = std::abs(best.front().bic - best.back().bic);
        const double scale = best.size() < 5 ? 1.0 : spread < 0.003 ? 0.0625 : spread < 0.03 ? 0.25 : 1.0;
        double near_ = 0.0025 * scale, wide = 0.0075 * scale;
        for (size_t i = 1; i < best.size(); ++i) {
            const Order& a = best[chosen].order;
            const Order& b = best[i].order;
            const int r1 = a.p + a.q, s1 = a.sp + a.sq, r2 = b.p + b.q, s2 = b.sp + b.sq;
            const double gap = std::abs(best[i].bic - best[chosen].bic);
            const bool take = (i == 1 && r1 == 0 && r2 == 1 && s2 == s1 && gap < near_) ||
                              (r2 < r1 && r2 > 0 && s2 == s1 && gap < near_) ||
                              (s2 < s1 && s2 > 0 && r2 == r1 && gap < near_) ||
                              (b.p < a.p && b.q == a.q && r2 > 0 && s2 == s1 && gap < wide);
            if (!take) continue;
            near_ -= std::abs(best[0].bic - best[i].bic);
            wide -= std::abs(best[0].bic - best[i].bic);
            chosen = i;
        }
        cur = best[chosen].order;
        if (cur.n_arma() == 0 && chosen + 1 < best.size()) cur = best[chosen + 1].order;
        return cur;
    }

    // automd.f
    st::core::Result<void> select_model() {
        const Order airline{0, 1, 1, 0, 1, 1};
        set_order(m_, airline);
        if (auto r = estimate(s_, m_); !r) return r.error();
        if (auto r = test_calendar(); !r) return r.error();
        bool constant = test_constant(1.96);
        if (auto r = estimate(s_, m_); !r) return r.error();
        if (opt_.detect_outliers) {
            if (auto r = detect_outliers(); !r) return r.error();
        }
        int outliers0 = n_outliers();
        double cv0 = cv_;
        if (drop_weak_terms(1.96)) {
            constant = m_.has(RegKind::Constant);
            if (auto r = estimate(s_, m_); !r) return r.error();
        }
        Check check0 = check();
        Order order0 = airline;
        bool constant0 = constant;
        Model backup = m_;
        double limit = 0.95;  // of the Ljung-Box confidence
        int loop = 1;
        bool is_default = false;
        Order o = airline;

        enum class Step { Differencing, Orders, Outliers, Verify };
        Step step = Step::Differencing;
        while (true) {
            if (job_.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
            if (step == Step::Differencing) {
                backup = m_;
                if (loop > 1 && n_outliers() == 0) {
                    step = Step::Outliers;
                } else {
                    const Differences dif = identify_differences(linearised());
                    o.d = dif.d;
                    o.sd = dif.sd;
                    constant = dif.constant;
                    is_default = false;
                    step = Step::Orders;
                }
            }
            if (step == Step::Orders) {
                const auto found = identify_orders(linearised(), o.d, o.sd);
                if (!found) return found.error();
                o = *found;
                is_default = o == order0 && constant == constant0;
                if (is_default && loop == 1) {
                    m_ = backup;
                    step = Step::Verify;
                } else {
                    if (!constant) remove_regressors(m_, [](const Regressor& r) { return r.kind == RegKind::Constant; });
                    if (loop == 1) drop_outliers(m_);
                    if (constant && !m_.has(RegKind::Constant)) insert_regressor(m_, {RegKind::Constant});
                    set_order(m_, o);
                    if (auto r = estimate(s_, m_); !r) return r.error();
                    if (auto r = test_calendar(); !r) return r.error();
                    step = Step::Outliers;
                }
            }
            if (step == Step::Outliers) {
                if (auto r = opt_.detect_outliers ? detect_outliers() : estimate(s_, m_); !r) return r.error();
            }
            Check c = check();
            if (loop > 2) break;

            // pass2.f: the default model is kept when it is as good
            const int outliers = n_outliers();
            const auto first = [&] { return m_.arma.empty() ? 0.0 : m_.arma[0]; };
            if (outliers0 <= outliers && (!(o == order0) || constant != constant0)) {
                const double a = c.confidence, b = check0.confidence;
                const bool back = (a < 0.95 && b < 0.75 && check0.rse < c.rse) || (loop == 1 && a >= 0.95 && b < 0.95) ||
                                  (a < 0.95 && b < 0.75 && b < a && check0.rse < kRseFactor * c.rse) ||
                                  (a >= 0.95 && b < 0.95 && check0.rse < (opt_.seasonal_adjustment ? kRseFactor : 1.0) * c.rse) ||
                                  (o.d == 0 && o.sd == 1 && o.p == 1 && first() >= 0.82 && o.sp == 0 && o.q <= 1 && o.sq == 1) ||
                                  (o.d == 1 && o.sd == 0 && o.p == 0 && first() >= 0.65 && o.sp == 1 && o.q == 1 && o.sq <= 1);
                if (back) {
                    m_ = backup;
                    is_default = true;
                    c = check0;
                    o = order0;
                    constant = constant0;
                }
            }
            check0 = c;
            outliers0 = outliers;
            limit += loop == 1 ? 0.025 : 0.015;
            if (!(c.confidence > limit)) break;
            const bool lower_cv = loop == 1 && opt_.detect_outliers && cv_ > 2.8;
            if (lower_cv) {
                cv0 = cv_;
                cv_ = std::max(2.8, cv_ * (1.0 - 0.14286));
            }
            order0 = o;
            constant0 = constant;
            ++loop;
            if ((loop <= 2 && opt_.detect_outliers) || (loop == 2 && lower_cv)) {
                step = is_default ? Step::Outliers : Step::Differencing;
                is_default = false;
                continue;
            }
            // Nothing passed the test: a general model
            o.p = 3;
            o.q = 1;
            if (o.sd > 0) o.sp = 0;
            o.sq = 1;
            for (;; --o.p) {
                set_order(m_, o);
                const auto r = estimate(s_, m_);
                if (r && m_.converged) break;
                if (o.p == 0) return r ? st::core::Result<void>{} : st::core::Result<void>(r.error());
            }
            if (!opt_.detect_outliers || (loop == 2 && !lower_cv)) {
                loop = 3;
            } else {
                cv_ = cv0;
                drop_outliers(m_);
                loop = std::max(loop, 3);
            }
            step = Step::Outliers;
        }

        if (drop_weak_terms(1.0)) {
            if (auto r = estimate(s_, m_); !r) return r.error();
            constant = m_.has(RegKind::Constant);
        }
        const auto redo = [&]() -> st::core::Result<void> {
            drop_outliers(m_);
            set_order(m_, o);
            if (auto r = estimate(s_, m_); !r) return r.error();
            if (opt_.detect_outliers) return detect_outliers();
            return {};
        };
        const UnitRoots roots = unit_roots(o, m_.arma, 1.05);
        bool changed = false;
        if (roots.regular > 0 && o.d <= 2) {
            --o.p;
            ++o.d;
            changed = true;
        }
        if (roots.seasonal > 0 && o.sd <= 1) {
            --o.sp;
            ++o.sd;
            changed = true;
        }
        if (changed) {
            set_order(m_, o);
            if (m_.has(RegKind::Constant)) test_constant(1.6);
            if (auto r = redo(); !r) return r.error();
        }
        if (o.d > 0 && o.q > 0) {  // testodf.f
            const double* theta = m_.arma.data() + o.p + o.sp;
            if (std::abs(std::accumulate(theta, theta + o.q, 0.0) - 1.0) < 0.001) {
                --o.d;
                --o.q;
                if (!m_.has(RegKind::Constant)) insert_regressor(m_, {RegKind::Constant});
                if (auto r = redo(); !r) return r.error();
                if (!test_constant(1.6)) {
                    if (auto r = estimate(s_, m_); !r) return r.error();
                }
            }
        }
        if (!m_.has(RegKind::Constant) && check().t_mean > 2.5) {  // one-sided, as in mdlchk.f
            insert_regressor(m_, {RegKind::Constant});
            if (auto r = estimate(s_, m_); !r) return r.error();
        }
        while (drop_weak_arma(o)) {  // tstmd2.f
            if (auto r = estimate(s_, m_); !r) return r.error();
        }
        return {};
    }

    // Removes the last ARMA coefficient of the group with the smallest t value when it is
    // negligible. False when nothing was removed.
    bool drop_weak_arma(Order& o) {
        if (o.n_arma() <= 1) return false;
        for (const auto& [from, count] : {std::pair{0, o.p}, {o.p, o.sp}, {o.p + o.sp, o.q}, {o.p + o.sp + o.q, o.sq}}) {
            for (const Root& r : lag_roots(m_.arma.data() + from, count)) {
                if (r.modulus <= 1.0 / 0.95) return false;
            }
        }
        const double small = s_.n() <= 150 ? 0.15 : 0.1;
        int* const counts[] = {&o.p, &o.sp, &o.q, &o.sq};
        int end = 0, chosen = -1, position = 0;
        double smallest = 1.0;
        for (int g = 0; g < 4; ++g) {
            end += *counts[g];
            if (*counts[g] == 0) continue;
            const size_t i = static_cast<size_t>(end - 1);
            const double t = std::abs(m_.arma[i] / m_.arma_se[i]);
            if (t < smallest && std::abs(m_.arma[i]) < small) {
                smallest = t;
                chosen = g;
                position = end - 1;
            }
        }
        if (chosen < 0) return false;
        --*counts[chosen];
        m_.arma.erase(m_.arma.begin() + position);
        m_.order = o;
        return true;
    }

    static constexpr double kRseFactor = 1.0 / (1.0 - 0.0125);

    const Series& s_;
    const RegArimaOptions& opt_;
    const st::core::JobContext& job_;
    Model m_;
    double cv_{0.0};
    double cancel_{0.1};
    RegArimaResult result_;
};

}  // namespace

st::core::Result<RegArimaResult> fit_regarima(const Series& s, const RegArimaOptions& opt,
                                              const st::core::JobContext& job) {
    return Selector(s, opt, job).run();
}

// ---- Forecasts and backcasts ------------------------------------------------------------------

Extension extend(const Series& s, const Model& m, int n_back, int n_ahead) {
    Extension ext;
    ext.n_back = n_back;
    ext.n_ahead = n_ahead;
    const int n = s.n();
    const int total = n_back + n + n_ahead;
    const auto at = [&](std::vector<double>& v, int t) -> double& { return v[static_cast<size_t>(t + n_back)]; };
    for (auto* v : {&ext.z, &ext.linear, &ext.z_se, &ext.calendar, &ext.easter, &ext.ao, &ext.ls, &ext.tc}) {
        v->assign(static_cast<size_t>(total), 0.0);
    }
    ext.prior.assign(static_cast<size_t>(total), 1.0);
    const std::vector<double> z = transformed_series(s, m);
    double mean = 0.0;  // of the differenced series
    for (int t = -n_back; t < n + n_ahead; ++t) {
        if (m.leap_prior) at(ext.prior, t) = leap_year_factor(s, t);
        for (size_t j = 0; j < m.regs.size(); ++j) {
            const Regressor& r = m.regs[j];
            if (r.kind == RegKind::Constant) {
                mean = m.beta[j];
                continue;
            }
            auto& target = r.kind == RegKind::Easter ? ext.easter
                           : r.kind == RegKind::AO   ? ext.ao
                           : r.kind == RegKind::LS   ? ext.ls
                           : r.kind == RegKind::TC   ? ext.tc
                                                     : ext.calendar;
            at(target, t) += m.beta[j] * regressor_value(s, r, t);
        }
    }
    const auto effects = [&](int t) {
        return at(ext.calendar, t) + at(ext.easter, t) + at(ext.ao, t) + at(ext.ls, t) + at(ext.tc, t);
    };
    for (int t = 0; t < n; ++t) at(ext.linear, t) = z[static_cast<size_t>(t)] - effects(t);

    const Poly delta = diff_poly(m.order, s.sp);
    const Poly ar = ar_poly(m), ma = ma_poly(m);
    const Poly full = multiply(ar, delta);
    const int lost = static_cast<int>(delta.size()) - 1;
    const auto predict = [&](std::vector<double> x, int steps, double mu) {  // values following x
        Eigen::VectorXd w = difference(x, delta);
        const int nw = static_cast<int>(w.size());
        w.array() -= mu;
        const ArmaFilter filter(ar, ma, nw);
        filter.apply(w.data());
        const std::vector<double> a = filter.expected_innovations({w.data(), w.data() + w.size()});
        double shift = mu;
        shift *= std::accumulate(ar.begin(), ar.end(), 0.0);
        for (int h = 1; h <= steps; ++h) {
            const int t = static_cast<int>(x.size());
            double v = shift;
            for (int k = 1; k < static_cast<int>(full.size()); ++k) v -= full[static_cast<size_t>(k)] * x[static_cast<size_t>(t - k)];
            for (int k = 1; k < static_cast<int>(ma.size()); ++k) {
                const int i = t - k - lost;
                if (i >= 0 && i < nw) v += ma[static_cast<size_t>(k)] * a[static_cast<size_t>(i)];
            }
            x.push_back(v);
        }
        return x;
    };
    const auto begin = ext.linear.begin() + n_back;
    if (n_ahead > 0) {
        const auto x = predict({begin, begin + n}, n_ahead, mean);
        std::copy(x.begin() + n, x.end(), begin + n);
        std::vector<double> psi(static_cast<size_t>(n_ahead), 0.0);
        double var = 0.0;
        for (int j = 0; j < n_ahead; ++j) {
            double v = j < static_cast<int>(ma.size()) ? ma[static_cast<size_t>(j)] : 0.0;
            for (int k = 1; k <= std::min(j, static_cast<int>(full.size()) - 1); ++k) {
                v -= full[static_cast<size_t>(k)] * psi[static_cast<size_t>(j - k)];
            }
            psi[static_cast<size_t>(j)] = v;
            var += v * v;
            at(ext.z_se, n + j) = std::sqrt(m.var * var);
        }
    }
    if (n_back > 0) {
        std::vector<double> reversed(begin, begin + n);
        std::reverse(reversed.begin(), reversed.end());
        const auto x = predict(std::move(reversed), n_back, (m.order.d + m.order.sd) % 2 == 0 ? mean : -mean);
        for (int j = 1; j <= n_back; ++j) at(ext.linear, -j) = x[static_cast<size_t>(n + j - 1)];
    }
    for (int t = -n_back; t < n + n_ahead; ++t) at(ext.z, t) = at(ext.linear, t) + effects(t);
    return ext;
}

// ---- Diagnostics --------------------------------------------------------------------------------

double qs_statistic(std::vector<double> x, int sp, int n_diff) {  // qsdiff.f, calcqs2.f
    const auto diff_once = [&x] {
        for (size_t i = 0; i + 1 < x.size(); ++i) x[i] = x[i + 1] - x[i];
        x.pop_back();
    };
    if (static_cast<int>(x.size()) <= 2 * sp + 4) return kNaN;
    n_diff = std::clamp(n_diff, 1, 2);
    for (int i = 0; i < n_diff; ++i) diff_once();
    const double mean = std::accumulate(x.begin(), x.end(), 0.0) / static_cast<double>(x.size());
    for (double& v : x) v -= mean;
    const auto rho = [&x](int k) {
        double c = 0.0, c0 = 0.0;
        for (double v : x) c0 += v * v;
        for (size_t t = static_cast<size_t>(k); t < x.size(); ++t) c += x[t] * x[t - static_cast<size_t>(k)];
        return c0 > 0.0 ? c / c0 : kNaN;
    };
    if (n_diff == 1) {  // still a trend when all of the first autocorrelations are positive
        bool positive = sp > 4 ? rho(sp) > 0.0 : true;
        for (int k = 1; k <= std::min(4, sp); ++k) positive = positive && rho(k) > (sp > 4 ? 0.0 : 0.2);
        if (positive) diff_once();  // qsdiff.f does not subtract the mean again
    }
    const double n = static_cast<double>(x.size());
    const double r1 = rho(sp), r2 = std::max(0.0, rho(2 * sp));
    if (std::isnan(r1)) return kNaN;
    if (r1 <= 0.0) return 0.0;
    return n * (n + 2.0) * (r1 * r1 / (n - sp) + r2 * r2 / (n - 2 * sp));
}

}  // namespace st::proc::fl_detail::x13
