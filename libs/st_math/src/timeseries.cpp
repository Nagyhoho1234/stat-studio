#include "st/math/timeseries.hpp"
#include "st/math/descriptive.hpp"
#include "st/core/types.hpp"
#include "st/math/distributions.hpp"
#include "st/math/linalg.hpp"
#include "st/math/optimize.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <numbers>
#include <numeric>

namespace st::math {

namespace {

std::vector<double> extract_finite(const std::vector<double>& x) {
    std::vector<double> out;
    out.reserve(x.size());
    for (double v : x) {
        if (st::core::is_finite_data(v)) {
            out.push_back(v);
        }
    }
    return out;
}

double vec_mean(const std::vector<double>& v) {
    if (v.empty()) return 0.0;
    const double s = std::accumulate(v.begin(), v.end(), 0.0);
    return s / static_cast<double>(v.size());
}

bool is_power_of_two(size_t n) {
    return n > 0 && (n & (n - 1)) == 0;
}

size_t next_power_of_two(size_t n) {
    size_t p = 1;
    while (p < n) {
        p <<= 1;
    }
    return p;
}

// Iterative Cooley-Tukey radix-2 FFT (size must be a power of 2).
void fft_radix2(std::vector<std::complex<double>>& a, bool inverse) {
    const size_t n = a.size();
    if (n <= 1) return;

    // Bit-reversal permutation.
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(a[i], a[j]);
        }
    }

    const double sign = inverse ? 1.0 : -1.0;
    for (size_t len = 2; len <= n; len <<= 1) {
        const double ang = sign * 2.0 * std::numbers::pi / static_cast<double>(len);
        const std::complex<double> wlen(std::cos(ang), std::sin(ang));
        const size_t half = len >> 1;
        for (size_t i = 0; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            for (size_t j = 0; j < half; ++j) {
                const std::complex<double> u = a[i + j];
                const std::complex<double> v = a[i + j + half] * w;
                a[i + j] = u + v;
                a[i + j + half] = u - v;
                w *= wlen;
            }
        }
    }

    if (inverse) {
        const double inv_n = 1.0 / static_cast<double>(n);
        for (auto& val : a) {
            val *= inv_n;
        }
    }
}

// Exact Bluestein chirp-z FFT for arbitrary length n >= 2.
std::vector<std::complex<double>> fft_bluestein(const std::vector<std::complex<double>>& x) {
    const size_t n = x.size();
    const size_t m = next_power_of_two(2 * n - 1);
    const int64_t two_n = static_cast<int64_t>(2 * n);

    std::vector<std::complex<double>> chirp(n);
    std::vector<std::complex<double>> a(m, std::complex<double>(0.0, 0.0));
    std::vector<std::complex<double>> b(m, std::complex<double>(0.0, 0.0));

    for (size_t k = 0; k < n; ++k) {
        const int64_t kk = static_cast<int64_t>(k);
        const int64_t rem = (kk * kk) % two_n;
        const double angle = std::numbers::pi * static_cast<double>(rem) / static_cast<double>(n);
        chirp[k] = std::complex<double>(std::cos(angle), -std::sin(angle));
        a[k] = x[k] * chirp[k];
        const std::complex<double> conj_c = std::conj(chirp[k]);
        b[k] = conj_c;
        if (k > 0) {
            b[m - k] = conj_c;
        }
    }

    fft_radix2(a, false);
    fft_radix2(b, false);
    for (size_t i = 0; i < m; ++i) {
        a[i] *= b[i];
    }
    fft_radix2(a, true);

    std::vector<std::complex<double>> out(n);
    for (size_t k = 0; k < n; ++k) {
        out[k] = a[k] * chirp[k];
    }
    return out;
}

// Levels below this are zero for the purpose of dividing by them.
double negligible_level(const std::vector<double>& z) {
    double largest = 0.0;
    for (double v : z) largest = std::max(largest, std::abs(v));
    return largest > 0.0 ? 1e-12 * largest : 1e-300;
}

std::vector<double> autocovariance(const std::vector<double>& z, int max_lag) {
    const size_t n = z.size();
    if (n == 0) return {};
    const size_t h = static_cast<size_t>(std::clamp(max_lag, 0, static_cast<int>(n) - 1));
    const double mu = vec_mean(z);
    const double inv_n = 1.0 / static_cast<double>(n);

    std::vector<double> gamma(h + 1, 0.0);
    for (size_t k = 0; k <= h; ++k) {
        double sum = 0.0;
        for (size_t t = k; t < n; ++t) {
            sum += (z[t] - mu) * (z[t - k] - mu);
        }
        gamma[k] = sum * inv_n;
    }
    return gamma;
}

}  // namespace

std::vector<double> autocorrelation(const std::vector<double>& x, int max_lag) {
    const auto z = extract_finite(x);
    if (z.empty()) return {};
    const auto gamma = autocovariance(z, max_lag);
    std::vector<double> acf(gamma.size(), 0.0);
    acf[0] = 1.0;
    if (!(gamma[0] > 0.0) || effectively_constant(z)) {  // undefined for a constant series
        std::fill(acf.begin() + 1, acf.end(), std::numeric_limits<double>::quiet_NaN());
        return acf;
    }
    for (size_t k = 1; k < gamma.size(); ++k) {
        acf[k] = std::clamp(gamma[k] / gamma[0], -1.0, 1.0);
    }
    return acf;
}

std::vector<double> partial_autocorrelation(const std::vector<double>& acf) {
    const size_t m = acf.size();
    if (m == 0) return {};
    std::vector<double> pacf(m, 0.0);
    pacf[0] = 1.0;
    if (m == 1) return pacf;

    std::vector<double> phi_prev(m, 0.0);
    std::vector<double> phi_curr(m, 0.0);

    phi_prev[1] = std::clamp(acf[1], -1.0, 1.0);
    pacf[1] = phi_prev[1];
    double v = 1.0 - phi_prev[1] * phi_prev[1];

    for (size_t k = 2; k < m; ++k) {
        if (v <= 1e-12) {
            break;
        }
        double num = acf[k];
        for (size_t j = 1; j < k; ++j) {
            num -= phi_prev[j] * acf[k - j];
        }
        const double phi_kk = std::clamp(num / v, -1.0, 1.0);
        phi_curr[k] = phi_kk;
        for (size_t j = 1; j < k; ++j) {
            phi_curr[j] = phi_prev[j] - phi_kk * phi_prev[k - j];
        }
        pacf[k] = phi_kk;
        v *= (1.0 - phi_kk * phi_kk);
        for (size_t j = 1; j <= k; ++j) {
            phi_prev[j] = phi_curr[j];
        }
    }
    return pacf;
}

std::vector<double> cross_correlation(const std::vector<double>& x,
                                      const std::vector<double>& y,
                                      int max_lag) {
    const size_t raw_n = std::min(x.size(), y.size());
    std::vector<double> cx;
    std::vector<double> cy;
    cx.reserve(raw_n);
    cy.reserve(raw_n);
    for (size_t i = 0; i < raw_n; ++i) {
        if (st::core::is_finite_data(x[i]) && st::core::is_finite_data(y[i])) {
            cx.push_back(x[i]);
            cy.push_back(y[i]);
        }
    }
    const size_t n = cx.size();
    if (n < 2) return {};
    const int h = std::clamp(max_lag, 0, static_cast<int>(n) - 1);
    const size_t out_len = static_cast<size_t>(2 * h + 1);
    std::vector<double> ccf(out_len, 0.0);

    const double mx = vec_mean(cx);
    const double my = vec_mean(cy);
    double ssx = 0.0;
    double ssy = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double dx = cx[i] - mx;
        const double dy = cy[i] - my;
        ssx += dx * dx;
        ssy += dy * dy;
    }
    const double denom = std::sqrt(ssx) * std::sqrt(ssy);
    if (!(denom > 0.0) || effectively_constant(cx) || effectively_constant(cy)) {
        std::fill(ccf.begin(), ccf.end(), std::numeric_limits<double>::quiet_NaN());
        return ccf;
    }

    for (int k = -h; k <= h; ++k) {
        double sum = 0.0;
        if (k >= 0) {
            const size_t uk = static_cast<size_t>(k);
            for (size_t t = 0; t + uk < n; ++t) {
                sum += (cx[t + uk] - mx) * (cy[t] - my);
            }
        } else {
            const size_t uk = static_cast<size_t>(-k);
            for (size_t t = 0; t + uk < n; ++t) {
                sum += (cx[t] - mx) * (cy[t + uk] - my);
            }
        }
        ccf[static_cast<size_t>(k + h)] = std::clamp(sum / denom, -1.0, 1.0);
    }
    return ccf;
}

TestResult ljung_box_q(const std::vector<double>& acf,
                       size_t n,
                       int max_lag,
                       int fit_df) {
    TestResult r;
    r.name = "Ljung-Box Q Test";
    if (acf.size() < 2 || n < 3 || max_lag < 1) {
        return r;
    }
    const size_t h = std::min({static_cast<size_t>(max_lag), acf.size() - 1, n - 1});
    if (h == 0) return r;

    double sum = 0.0;
    const double nd = static_cast<double>(n);
    for (size_t k = 1; k <= h; ++k) {
        const double rk = acf[k];
        sum += (rk * rk) / (nd - static_cast<double>(k));
    }
    r.statistic = nd * (nd + 2.0) * sum;
    const int df = std::max(1, static_cast<int>(h) - std::max(0, fit_df));
    r.df = static_cast<double>(df);
    r.p_value = chi2_sf(r.statistic, r.df);
    return r;
}

SpectrumResult fft_power_spectrum(const std::vector<double>& x) {
    SpectrumResult res;
    const auto z = extract_finite(x);
    const size_t n = z.size();
    if (n < 2) return res;

    const double mu = vec_mean(z);
    std::vector<std::complex<double>> buf(n);
    for (size_t i = 0; i < n; ++i) {
        buf[i] = std::complex<double>(z[i] - mu, 0.0);
    }

    if (is_power_of_two(n)) {
        fft_radix2(buf, false);
    } else {
        buf = fft_bluestein(buf);
    }

    const size_t bins = n / 2 + 1;
    res.frequencies.resize(bins);
    res.power.resize(bins);
    res.amplitude.resize(bins);

    const double nd = static_cast<double>(n);
    const bool even_n = (n % 2 == 0);
    for (size_t k = 0; k < bins; ++k) {
        res.frequencies[k] = static_cast<double>(k) / nd;
        const double mag = std::abs(buf[k]);
        res.power[k] = (mag * mag) / nd;
        const bool is_nyquist = even_n && (k == bins - 1);
        res.amplitude[k] = (k == 0 || is_nyquist) ? (mag / nd) : (2.0 * mag / nd);
    }
    return res;
}

std::vector<double> simple_moving_average(const std::vector<double>& x, int span) {
    const size_t n = x.size();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> out(n, nan);
    if (span <= 0 || n == 0 || static_cast<size_t>(span) > n) {
        return out;
    }
    const size_t w = static_cast<size_t>(span);
    for (size_t i = w - 1; i < n; ++i) {
        double sum = 0.0;
        size_t cnt = 0;
        for (size_t j = i + 1 - w; j <= i; ++j) {
            if (st::core::is_finite_data(x[j])) {
                sum += x[j];
                ++cnt;
            }
        }
        if (cnt == w) {
            out[i] = sum / static_cast<double>(w);
        }
    }
    return out;
}

SesResult simple_exp_smoothing(const std::vector<double>& x, double alpha) {
    SesResult res;
    const auto z = extract_finite(x);
    const size_t n = z.size();
    if (n == 0) return res;

    auto eval_sse = [&](double a) -> double {
        double level = z[0];
        double sse = 0.0;
        for (size_t t = 1; t < n; ++t) {
            const double err = z[t] - level;
            sse += err * err;
            level = a * z[t] + (1.0 - a) * level;
        }
        return sse;
    };

    double chosen_alpha = alpha;
    if (chosen_alpha <= 0.0) {
        if (n >= 3) {
            const auto opt = minimize_1d(eval_sse, 0.01, 0.99, 1e-6, 100);
            chosen_alpha = std::clamp(opt.x.empty() ? 0.3 : opt.x[0], 0.01, 0.99);
        } else {
            chosen_alpha = 0.5;
        }
    } else {
        chosen_alpha = std::clamp(chosen_alpha, 1e-6, 1.0);
    }

    res.alpha = chosen_alpha;
    res.fitted.resize(n);
    res.residuals.resize(n);

    double level = z[0];
    res.fitted[0] = level;
    res.residuals[0] = 0.0;
    double sse = 0.0;
    for (size_t t = 1; t < n; ++t) {
        res.fitted[t] = level;
        const double err = z[t] - level;
        res.residuals[t] = err;
        sse += err * err;
        level = chosen_alpha * z[t] + (1.0 - chosen_alpha) * level;
    }

    res.level = level;
    res.sse = sse;
    res.mse = (n > 1) ? (sse / static_cast<double>(n - 1)) : 0.0;
    res.rmse = std::sqrt(res.mse);
    return res;
}

HoltWintersResult holt_winters(const std::vector<double>& x,
                               int season_len,
                               double alpha,
                               double beta,
                               double gamma,
                               bool multiplicative,
                               int horizon) {
    HoltWintersResult res;
    res.alpha = std::clamp(alpha, 1e-6, 1.0);
    res.beta = std::clamp(beta, 0.0, 1.0);
    res.gamma = std::clamp(gamma, 0.0, 1.0);
    res.multiplicative = multiplicative;

    const auto z = extract_finite(x);
    const size_t n = z.size();
    if (season_len < 2 || n < static_cast<size_t>(season_len)) {
        return res;
    }
    const size_t m = static_cast<size_t>(season_len);

    const double tiny = negligible_level(z);

    // Initialize level (at t = -1), trend, and detrended seasonal indices.
    double sum1 = 0.0;
    for (size_t i = 0; i < m; ++i) sum1 += z[i];
    const double mean1 = sum1 / static_cast<double>(m);

    double B_prev = 0.0;
    if (n >= 2 * m) {
        double sum2 = 0.0;
        for (size_t i = m; i < 2 * m; ++i) sum2 += z[i];
        const double mean2 = sum2 / static_cast<double>(m);
        B_prev = (mean2 - mean1) / static_cast<double>(m);
    }

    const double md = static_cast<double>(m);
    double L_prev = mean1 - B_prev * (md + 1.0) * 0.5;
    std::vector<double> s_buf(m, multiplicative ? 1.0 : 0.0);
    for (size_t j = 0; j < m; ++j) {
        const double level_j = mean1 + B_prev * (static_cast<double>(j) - (md - 1.0) * 0.5);
        if (multiplicative) {
            s_buf[j] = (std::abs(level_j) > tiny) ? (z[j] / level_j) : 1.0;
        } else {
            s_buf[j] = z[j] - level_j;
        }
    }

    res.fitted.resize(n);
    res.residuals.resize(n);
    res.level.resize(n);
    res.trend.resize(n);
    res.seasonal.resize(n);

    double sse = 0.0;
    double sae = 0.0;
    for (size_t t = 0; t < n; ++t) {
        const size_t s_idx = t % m;
        const double s_old = s_buf[s_idx];
        double yhat = 0.0;
        double L_new = 0.0;
        double B_new = 0.0;
        double S_new = 0.0;

        if (multiplicative) {
            const double safe_s = (std::abs(s_old) > 1e-12) ? s_old : 1e-12;
            yhat = (L_prev + B_prev) * s_old;
            L_new = res.alpha * (z[t] / safe_s) + (1.0 - res.alpha) * (L_prev + B_prev);
            B_new = res.beta * (L_new - L_prev) + (1.0 - res.beta) * B_prev;
            const double safe_L = (std::abs(L_new) > tiny) ? L_new : tiny;
            S_new = res.gamma * (z[t] / safe_L) + (1.0 - res.gamma) * s_old;
        } else {
            yhat = L_prev + B_prev + s_old;
            L_new = res.alpha * (z[t] - s_old) + (1.0 - res.alpha) * (L_prev + B_prev);
            B_new = res.beta * (L_new - L_prev) + (1.0 - res.beta) * B_prev;
            S_new = res.gamma * (z[t] - L_new) + (1.0 - res.gamma) * s_old;
        }

        const double err = z[t] - yhat;
        res.fitted[t] = yhat;
        res.residuals[t] = err;
        res.level[t] = L_new;
        res.trend[t] = B_new;
        res.seasonal[t] = S_new;
        s_buf[s_idx] = S_new;
        L_prev = L_new;
        B_prev = B_new;
        sse += err * err;
        sae += std::abs(err);
    }

    res.final_seasonal = s_buf;
    res.sse = sse;
    res.mse = sse / static_cast<double>(n);
    res.rmse = std::sqrt(res.mse);
    res.mae = sae / static_cast<double>(n);

    if (horizon > 0) {
        res.forecasts.resize(static_cast<size_t>(horizon));
        for (int h = 1; h <= horizon; ++h) {
            const size_t s_idx = (n + static_cast<size_t>(h) - 1) % m;
            const double hd = static_cast<double>(h);
            if (multiplicative) {
                res.forecasts[static_cast<size_t>(h - 1)] = (L_prev + hd * B_prev) * s_buf[s_idx];
            } else {
                res.forecasts[static_cast<size_t>(h - 1)] = L_prev + hd * B_prev + s_buf[s_idx];
            }
        }
    }

    return res;
}

SeasonalDecomposeResult seasonal_decompose(const std::vector<double>& x,
                                           int season_len,
                                           bool multiplicative) {
    SeasonalDecomposeResult res;
    res.season_len = season_len;
    res.multiplicative = multiplicative;
    const auto z = extract_finite(x);
    const size_t n = z.size();
    res.observed = z;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    res.trend.assign(n, nan);
    res.seasonal.assign(n, nan);
    res.residual.assign(n, nan);
    if (season_len < 2 || n < static_cast<size_t>(2 * season_len)) {
        return res;
    }
    const size_t m = static_cast<size_t>(season_len);
    const size_t half = m / 2;

    // 1. Centered moving average trend.
    if (m % 2 == 1) {
        for (size_t t = half; t + half < n; ++t) {
            double sum = 0.0;
            for (size_t j = t - half; j <= t + half; ++j) {
                sum += z[j];
            }
            res.trend[t] = sum / static_cast<double>(m);
        }
    } else {
        for (size_t t = half; t + half < n; ++t) {
            double sum = 0.5 * z[t - half] + 0.5 * z[t + half];
            for (size_t j = t - half + 1; j < t + half; ++j) {
                sum += z[j];
            }
            res.trend[t] = sum / static_cast<double>(m);
        }
    }

    // 2. Average detrended series by seasonal position.
    const double tiny = negligible_level(z);
    std::vector<double> sums(m, 0.0);
    std::vector<size_t> counts(m, 0);
    for (size_t t = 0; t < n; ++t) {
        if (!std::isfinite(res.trend[t])) continue;
        const size_t s_idx = t % m;
        if (multiplicative) {
            if (std::abs(res.trend[t]) > tiny) {
                sums[s_idx] += z[t] / res.trend[t];
                ++counts[s_idx];
            }
        } else {
            sums[s_idx] += z[t] - res.trend[t];
            ++counts[s_idx];
        }
    }

    res.seasonal_indices.assign(m, multiplicative ? 1.0 : 0.0);
    for (size_t j = 0; j < m; ++j) {
        if (counts[j] > 0) {
            res.seasonal_indices[j] = sums[j] / static_cast<double>(counts[j]);
        }
    }

    // 3. Normalize seasonal indices (mean 0 for additive, mean 1 for multiplicative).
    const double idx_mean = vec_mean(res.seasonal_indices);
    if (multiplicative) {
        if (std::abs(idx_mean) > 1e-12) {
            for (double& v : res.seasonal_indices) v /= idx_mean;
        }
    } else {
        for (double& v : res.seasonal_indices) v -= idx_mean;
    }

    // 4. Tile seasonal component and compute residual.
    for (size_t t = 0; t < n; ++t) {
        res.seasonal[t] = res.seasonal_indices[t % m];
        if (!std::isfinite(res.trend[t])) continue;
        if (multiplicative) {
            const double denom = res.trend[t] * res.seasonal[t];
            if (std::abs(denom) > tiny) {
                res.residual[t] = z[t] / denom;
            }
        } else {
            res.residual[t] = z[t] - res.trend[t] - res.seasonal[t];
        }
    }

    return res;
}

std::vector<double> difference(const std::vector<double>& x,
                               int order,
                               int seasonal_period) {
    if (order <= 0) return x;
    const size_t lag = static_cast<size_t>(seasonal_period > 0 ? seasonal_period : 1);
    std::vector<double> curr = x;
    for (int d = 0; d < order; ++d) {
        if (curr.size() <= lag) {
            return {};
        }
        std::vector<double> next(curr.size() - lag);
        for (size_t i = lag; i < curr.size(); ++i) {
            next[i - lag] = curr[i] - curr[i - lag];
        }
        curr = std::move(next);
    }
    return curr;
}

st::core::Result<ArFitResult> fit_ar(const std::vector<double>& x,
                                     int p,
                                     int horizon,
                                     double conf_level,
                                     bool use_yule_walker) {
    if (p < 1) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument, "AR order p must be >= 1");
    }
    const auto z = extract_finite(x);
    const size_t n = z.size();
    const size_t ps = static_cast<size_t>(p);
    if (n <= ps + 1) {
        return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                    "AR(p) requires more than p + 1 observations");
    }

    ArFitResult res;
    res.p = p;
    res.mean = vec_mean(z);
    res.phi.assign(ps, 0.0);
    res.std_error.assign(ps, 0.0);
    res.used_yule_walker = use_yule_walker;

    if (use_yule_walker) {
        const auto gamma = autocovariance(z, p);
        if (gamma.size() < ps + 1 || !(gamma[0] > 0.0) || effectively_constant(z)) {
            return st::core::make_error(st::core::ErrorCode::SingularMatrix,
                                        "Series has zero variance for AR fit");
        }
        Eigen::MatrixXd R(p, p);
        Eigen::VectorXd r_vec(p);
        for (int i = 0; i < p; ++i) {
            r_vec(i) = gamma[static_cast<size_t>(i + 1)] / gamma[0];
            for (int j = 0; j < p; ++j) {
                const auto lag = static_cast<size_t>(std::abs(i - j));
                R(i, j) = gamma[lag] / gamma[0];
            }
        }
        Eigen::LDLT<Eigen::MatrixXd> ldlt(R);
        if (ldlt.info() != Eigen::Success) {
            return st::core::make_error(st::core::ErrorCode::SingularMatrix,
                                        "Yule-Walker Toeplitz system failed");
        }
        const Eigen::VectorXd phi_vec = ldlt.solve(r_vec);
        double phi_sum = 0.0;
        for (int i = 0; i < p; ++i) {
            res.phi[static_cast<size_t>(i)] = phi_vec(i);
            phi_sum += phi_vec(i);
        }
        res.intercept = res.mean * (1.0 - phi_sum);
        const double factor = std::max(1e-12, 1.0 - r_vec.dot(phi_vec));
        res.sigma2 = gamma[0] * factor;

        const Eigen::MatrixXd R_inv = ldlt.solve(Eigen::MatrixXd::Identity(p, p));
        const double scale = factor / static_cast<double>(n);
        for (int i = 0; i < p; ++i) {
            res.std_error[static_cast<size_t>(i)] = std::sqrt(std::max(0.0, scale * R_inv(i, i)));
        }
    } else {
        const int m = static_cast<int>(n - ps);
        Eigen::MatrixXd X(m, p + 1);
        Eigen::VectorXd y(m);
        for (int i = 0; i < m; ++i) {
            const size_t t = static_cast<size_t>(i) + ps;
            X(i, 0) = 1.0;
            for (int j = 0; j < p; ++j) {
                X(i, j + 1) = z[t - static_cast<size_t>(j + 1)];
            }
            y(i) = z[t];
        }
        auto ols = fit_ols(X, y, true);
        if (!ols) {
            return ols.error();
        }
        res.intercept = ols->beta(0);
        for (int j = 0; j < p; ++j) {
            res.phi[static_cast<size_t>(j)] = ols->beta(j + 1);
            res.std_error[static_cast<size_t>(j)] = ols->std_error(j + 1);
        }
        res.sigma2 = ols->mse;
    }

    // Fitted values, residuals, and information criteria.
    const double nan = std::numeric_limits<double>::quiet_NaN();
    res.fitted.assign(n, nan);
    res.residuals.assign(n, nan);
    double sse = 0.0;
    const size_t m_eff = n - ps;
    for (size_t t = ps; t < n; ++t) {
        double yhat = res.intercept;
        for (size_t j = 0; j < ps; ++j) {
            yhat += res.phi[j] * z[t - j - 1];
        }
        res.fitted[t] = yhat;
        const double err = z[t] - yhat;
        res.residuals[t] = err;
        sse += err * err;
    }
    const double sigma2_ml = std::max(sse / static_cast<double>(m_eff), 1e-300);
    const double md = static_cast<double>(m_eff);
    const double k_params = static_cast<double>(p + 2);  // intercept + p AR + sigma2
    res.log_likelihood = -0.5 * md * (std::log(2.0 * std::numbers::pi * sigma2_ml) + 1.0);
    res.aic = 2.0 * k_params - 2.0 * res.log_likelihood;
    res.bic = k_params * std::log(md) - 2.0 * res.log_likelihood;

    // Multi-step forecasts and MA(inf) psi-weight prediction intervals.
    if (horizon > 0) {
        const size_t hz = static_cast<size_t>(horizon);
        res.forecasts.resize(hz);
        res.forecast_lower.resize(hz);
        res.forecast_upper.resize(hz);

        std::vector<double> hist = z;
        hist.reserve(n + hz);
        for (size_t h = 0; h < hz; ++h) {
            double yhat = res.intercept;
            for (size_t j = 0; j < ps; ++j) {
                yhat += res.phi[j] * hist[hist.size() - 1 - j];
            }
            hist.push_back(yhat);
            res.forecasts[h] = yhat;
        }

        // Compute psi weights: psi_0 = 1, psi_k = sum_{j=1}^{min(k,p)} phi_j * psi_{k-j}.
        std::vector<double> psi(hz, 0.0);
        psi[0] = 1.0;
        for (size_t k = 1; k < hz; ++k) {
            double sum = 0.0;
            const size_t lim = std::min(k, ps);
            for (size_t j = 1; j <= lim; ++j) {
                sum += res.phi[j - 1] * psi[k - j];
            }
            psi[k] = sum;
        }

        const double cl = std::clamp(conf_level, 0.01, 0.9999);
        const double z_crit = normal_quantile(0.5 + 0.5 * cl);
        double cum_psi2 = 0.0;
        for (size_t h = 0; h < hz; ++h) {
            cum_psi2 += psi[h] * psi[h];
            const double se_h = std::sqrt(std::max(0.0, res.sigma2 * cum_psi2));
            res.forecast_lower[h] = res.forecasts[h] - z_crit * se_h;
            res.forecast_upper[h] = res.forecasts[h] + z_crit * se_h;
        }
    }

    return res;
}

}  // namespace st::math
