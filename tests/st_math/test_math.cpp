#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "st/core/types.hpp"
#include "st/math/descriptive.hpp"
#include "st/math/distributions.hpp"
#include "st/math/goodness_of_fit.hpp"
#include "st/math/linalg.hpp"
#include "st/math/nonparametric.hpp"
#include "st/math/optimize.hpp"
#include "st/math/rng.hpp"
#include "st/math/timeseries.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <set>
#include <string>
#include <utility>
#include <vector>

using Catch::Approx;

// =============================================================================
//  Descriptive Statistics
// =============================================================================

TEST_CASE("descriptive: clean_and_sort, percentile, summary stats", "[math][descriptive]") {
    const std::vector<double> raw{
        10.0, 2.0, std::numeric_limits<double>::quiet_NaN(), 8.0, 4.0,
        st::core::kNoDataValue, 6.0, 12.0, std::numeric_limits<double>::infinity()
    };
    const auto sorted = st::math::clean_and_sort(raw);
    REQUIRE(sorted == std::vector<double>{2.0, 4.0, 6.0, 8.0, 10.0, 12.0});
    REQUIRE(st::math::percentile_sorted(sorted, 50.0) == Approx(7.0));
    REQUIRE(st::math::percentile_sorted(sorted, 0.0) == Approx(2.0));
    REQUIRE(st::math::percentile_sorted(sorted, 100.0) == Approx(12.0));

    const auto s = st::math::compute_summary_stats(raw);
    REQUIRE(s.count == 6);
    REQUIRE(s.mean == Approx(7.0));
    REQUIRE(s.median == Approx(7.0));
    REQUIRE(s.minimum == Approx(2.0));
    REQUIRE(s.maximum == Approx(12.0));
    REQUIRE(s.range == Approx(10.0));
    REQUIRE(s.variance == Approx(14.0));
    REQUIRE(s.stddev == Approx(std::sqrt(14.0)));
    REQUIRE(s.sum == Approx(42.0));
    REQUIRE(s.geometric_mean.has_value());
    REQUIRE(*s.geometric_mean == Approx(std::pow(2.0 * 4.0 * 6.0 * 8.0 * 10.0 * 12.0, 1.0 / 6.0)));
    REQUIRE(s.harmonic_mean.has_value());
    REQUIRE(s.skewness == Approx(0.0).margin(1e-10));
}

TEST_CASE("descriptive: weighted mean, covariance, correlation, hist, kde, stem-leaf",
          "[math][descriptive]") {
    const std::vector<double> x{1.0, 2.0, 3.0, 4.0, 5.0};
    const std::vector<double> y{2.0, 4.0, 6.0, 8.0, 10.0};
    const std::vector<double> w{1.0, 1.0, 2.0, 1.0, 1.0};
    REQUIRE(st::math::weighted_mean(x, w) == Approx(3.0));
    REQUIRE(st::math::covariance_sample(x, y) == Approx(5.0));
    REQUIRE(st::math::correlation_pearson(x, y) == Approx(1.0));

    const auto hist = st::math::compute_histogram(x, 5);
    REQUIRE(hist.counts.size() == 5);
    const size_t total = std::accumulate(hist.counts.begin(), hist.counts.end(), size_t{0});
    REQUIRE(total == 5);
    REQUIRE(hist.cum_freq.back() == Approx(1.0));

    const auto kde = st::math::compute_kde(x, 128);
    REQUIRE(kde.x.size() == 128);
    REQUIRE(kde.density.size() == 128);
    double integral = 0.0;
    for (size_t i = 1; i < kde.x.size(); ++i) {
        integral += 0.5 * (kde.density[i] + kde.density[i - 1]) * (kde.x[i] - kde.x[i - 1]);
    }
    REQUIRE(integral == Approx(1.0).margin(0.05));

    const auto stem = st::math::format_stem_and_leaf({12.0, 13.0, 15.0, 21.0, 22.0, 30.0});
    REQUIRE(!stem.empty());
}

// =============================================================================
//  Distributions
// =============================================================================

TEST_CASE("distributions: CDF/quantile round-trips and known values", "[math][distributions]") {
    REQUIRE(st::math::normal_cdf(0.0) == Approx(0.5));
    REQUIRE(st::math::normal_quantile(0.975) == Approx(1.9599639845).margin(1e-6));
    REQUIRE(st::math::normal_cdf(st::math::normal_quantile(0.83, 5.0, 2.0), 5.0, 2.0) ==
            Approx(0.83).margin(1e-9));

    REQUIRE(st::math::t_cdf(0.0, 10.0) == Approx(0.5));
    REQUIRE(st::math::t_cdf(st::math::t_quantile(0.95, 12.0), 12.0) == Approx(0.95).margin(1e-9));

    REQUIRE(st::math::chi2_cdf(st::math::chi2_quantile(0.90, 5.0), 5.0) == Approx(0.90).margin(1e-9));
    REQUIRE(st::math::f_cdf(st::math::f_quantile(0.95, 3.0, 20.0), 3.0, 20.0) ==
            Approx(0.95).margin(1e-9));
    REQUIRE(st::math::weibull_cdf(st::math::weibull_quantile(0.7, 2.5, 4.0), 2.5, 4.0) ==
            Approx(0.7).margin(1e-9));
    REQUIRE(st::math::gamma_cdf(st::math::gamma_quantile(0.6, 3.0, 2.0), 3.0, 2.0) ==
            Approx(0.6).margin(1e-9));
    REQUIRE(st::math::beta_cdf(st::math::beta_quantile(0.4, 2.0, 5.0), 2.0, 5.0) ==
            Approx(0.4).margin(1e-9));

    REQUIRE(st::math::poisson_pmf(0.0, 2.0) == Approx(std::exp(-2.0)).margin(1e-12));
    REQUIRE(st::math::poisson_cdf(2.0, 2.0) ==
            Approx(std::exp(-2.0) * (1.0 + 2.0 + 2.0)).margin(1e-12));
    REQUIRE(st::math::binomial_pmf(2.0, 4.0, 0.5) == Approx(6.0 / 16.0).margin(1e-12));
    REQUIRE(st::math::binomial_cdf(2.0, 4.0, 0.5) == Approx(11.0 / 16.0).margin(1e-12));

    REQUIRE(st::math::ks_asymptotic_pvalue(0.0, 100) == Approx(1.0).margin(1e-6));
    REQUIRE(st::math::ks_asymptotic_pvalue(0.3, 100) < 0.001);
}

TEST_CASE("distributions: fit_distribution recovers parameters", "[math][distributions]") {
    st::math::StatRng rng(1001ULL);
    const auto norm_data = rng.normal_vec(600, 10.0, 2.5);
    const auto fit_n = st::math::fit_distribution(st::math::DistKind::Normal, norm_data);
    REQUIRE(fit_n.has_value());
    REQUIRE(fit_n->params[0] == Approx(10.0).margin(0.35));
    REQUIRE(fit_n->params[1] == Approx(2.5).margin(0.3));
    REQUIRE(fit_n->ks_pvalue > 0.05);

    const auto exp_data = rng.exponential_vec(600, 0.5);  // mean = 2.0
    const auto fit_e = st::math::fit_distribution(st::math::DistKind::Exponential, exp_data);
    REQUIRE(fit_e.has_value());
    REQUIRE(fit_e->params[0] == Approx(0.5).margin(0.08));
}

// =============================================================================
//  Linear Algebra (OLS, WLS, Ridge, Cov/Cor)
// =============================================================================

TEST_CASE("linalg: OLS, WLS, Ridge, covariance and correlation matrices", "[math][linalg]") {
    Eigen::MatrixXd X(6, 2);
    Eigen::VectorXd y(6);
    for (int i = 0; i < 6; ++i) {
        const double xi = static_cast<double>(i);
        X(i, 0) = 1.0;
        X(i, 1) = xi;
        y(i) = 3.0 + 2.0 * xi;
    }
    const auto ols = st::math::fit_ols(X, y, true);
    REQUIRE(ols.has_value());
    REQUIRE(ols->beta(0) == Approx(3.0).margin(1e-10));
    REQUIRE(ols->beta(1) == Approx(2.0).margin(1e-10));
    REQUIRE(ols->r_squared == Approx(1.0).margin(1e-10));
    REQUIRE(ols->sse == Approx(0.0).margin(1e-10));

    // Ridge shrinks slope toward 0 while leaving intercept unpenalized.
    const auto ridge = st::math::fit_ridge(X, y, 10.0, true);
    REQUIRE(ridge.has_value());
    REQUIRE(std::abs((*ridge)(1)) < std::abs(ols->beta(1)));

    // Weighted least squares should still recover exact noiseless line.
    const Eigen::VectorXd weights = (Eigen::VectorXd(6) << 1.0, 2.0, 3.0, 1.0, 2.0, 4.0).finished();
    const auto wls = st::math::fit_ols(X, y, true, weights);
    REQUIRE(wls.has_value());
    REQUIRE(wls->beta(0) == Approx(3.0).margin(1e-10));
    REQUIRE(wls->beta(1) == Approx(2.0).margin(1e-10));

    Eigen::MatrixXd M(4, 2);
    M << 1.0, 2.0,
         2.0, 4.0,
         3.0, 6.0,
         4.0, 8.0;
    const auto cov = st::math::covariance_matrix(M);
    const auto cor = st::math::correlation_matrix(M);
    REQUIRE(cov(0, 0) == Approx(5.0 / 3.0).margin(1e-10));
    REQUIRE(cov(0, 1) == Approx(10.0 / 3.0).margin(1e-10));
    REQUIRE(cor(0, 1) == Approx(1.0).margin(1e-10));
}

// =============================================================================
//  Nonparametric Tests
// =============================================================================

TEST_CASE("nonparametric: ranks, sign, wilcoxon, mann-whitney, KW, friedman, correlations",
          "[math][nonparametric]") {
    const auto ranks = st::math::compute_ranks({10.0, 20.0, 20.0, 40.0});
    REQUIRE(ranks[0] == Approx(1.0));
    REQUIRE(ranks[1] == Approx(2.5));
    REQUIRE(ranks[2] == Approx(2.5));
    REQUIRE(ranks[3] == Approx(4.0));

    const std::vector<double> shifted{11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0};
    REQUIRE(st::math::sign_test(shifted, 0.0).p_value < 0.01);
    REQUIRE(st::math::wilcoxon_signed_rank(shifted, 0.0).p_value < 0.01);

    const std::vector<double> g1{1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    const std::vector<double> g2{10.0, 11.0, 12.0, 13.0, 14.0, 15.0};
    const std::vector<double> g3{20.0, 21.0, 22.0, 23.0, 24.0, 25.0};
    REQUIRE(st::math::mann_whitney_u(g1, g2).p_value < 0.01);
    REQUIRE(st::math::kruskal_wallis({g1, g2, g3}).p_value < 0.001);

    const std::vector<std::vector<double>> blocks{
        {1.0, 2.0, 3.0}, {1.2, 2.3, 3.1}, {0.9, 2.1, 3.4},
        {1.1, 2.0, 2.9}, {1.0, 2.2, 3.2}, {0.8, 1.9, 3.3}
    };
    REQUIRE(st::math::friedman_test(blocks).p_value < 0.01);

    const std::vector<double> a{1.0, 2.0, 3.0, 4.0, 5.0};
    const std::vector<double> b{1.0, 8.0, 27.0, 64.0, 125.0};  // strictly monotonic
    REQUIRE(st::math::spearman_rho(a, b) == Approx(1.0));
    REQUIRE(st::math::kendall_tau(a, b) == Approx(1.0));
}

// =============================================================================
//  Optimization
// =============================================================================

TEST_CASE("optimize: minimize_1d, nelder_mead, levenberg_marquardt", "[math][optimize]") {
    const auto r1 = st::math::minimize_1d([](double x) { return (x - 3.5) * (x - 3.5) + 2.0; },
                                          -5.0, 10.0);
    REQUIRE(r1.converged);
    REQUIRE(r1.x[0] == Approx(3.5).margin(1e-6));
    REQUIRE(r1.fval == Approx(2.0).margin(1e-10));

    // Rosenbrock function: minimum at (1, 1).
    const auto r2 = st::math::nelder_mead(
        [](const std::vector<double>& p) {
            const double t1 = 1.0 - p[0];
            const double t2 = p[1] - p[0] * p[0];
            return t1 * t1 + 100.0 * t2 * t2;
        },
        {-1.2, 1.0}, 0.2, 1e-10, 4000);
    REQUIRE(r2.x[0] == Approx(1.0).margin(1e-3));
    REQUIRE(r2.x[1] == Approx(1.0).margin(1e-3));

    // Nonlinear least squares: fit y = a * exp(-b * t)
    const double true_a = 4.5;
    const double true_b = 0.7;
    Eigen::VectorXd t(20), y(20);
    for (int i = 0; i < 20; ++i) {
        t(i) = 0.2 * static_cast<double>(i);
        y(i) = true_a * std::exp(-true_b * t(i));
    }
    const Eigen::VectorXd x0 = (Eigen::VectorXd(2) << 2.0, 0.2).finished();
    const auto lm = st::math::levenberg_marquardt(
        [&](const Eigen::VectorXd& p) -> Eigen::VectorXd {
            return p(0) * (-p(1) * t).array().exp().matrix() - y;
        },
        x0);
    REQUIRE(lm.converged);
    REQUIRE(lm.x[0] == Approx(true_a).margin(1e-6));
    REQUIRE(lm.x[1] == Approx(true_b).margin(1e-6));
}

// =============================================================================
//  Time Series (Wave 1D)
// =============================================================================

TEST_CASE("timeseries: ACF, PACF, Ljung-Box Q on AR(1)", "[math][timeseries]") {
    st::math::StatRng rng(2026ULL);
    const size_t n = 1000;
    const double phi = 0.75;
    std::vector<double> x(n, 0.0);
    for (size_t t = 1; t < n; ++t) {
        x[t] = phi * x[t - 1] + rng.normal(0.0, 1.0);
    }

    const auto acf = st::math::autocorrelation(x, 10);
    REQUIRE(acf.size() == 11);
    REQUIRE(acf[0] == Approx(1.0));
    REQUIRE(acf[1] == Approx(phi).margin(0.08));
    REQUIRE(acf[2] == Approx(phi * phi).margin(0.10));

    const auto pacf = st::math::partial_autocorrelation(acf);
    REQUIRE(pacf.size() == 11);
    REQUIRE(pacf[0] == Approx(1.0));
    REQUIRE(pacf[1] == Approx(phi).margin(0.08));
    REQUIRE(std::abs(pacf[2]) < 0.12);
    REQUIRE(std::abs(pacf[3]) < 0.12);

    const auto lb_ar = st::math::ljung_box_q(acf, n, 10);
    REQUIRE(lb_ar.p_value < 0.001);

    // Pure white noise should pass Ljung-Box Q.
    const auto wn = rng.normal_vec(500, 0.0, 1.0);
    const auto wn_acf = st::math::autocorrelation(wn, 10);
    const auto lb_wn = st::math::ljung_box_q(wn_acf, wn.size(), 10);
    REQUIRE(lb_wn.df == Approx(10.0));
    REQUIRE(lb_wn.p_value > 0.05);
}

TEST_CASE("timeseries: cross_correlation peaks at true lag", "[math][timeseries]") {
    const size_t n = 200;
    std::vector<double> y(n), x(n, 0.0);
    for (size_t t = 0; t < n; ++t) {
        y[t] = std::sin(2.0 * std::numbers::pi * static_cast<double>(t) / 20.0);
    }
    // x[t + 3] = y[t] => peak at lag k = +3
    for (size_t t = 0; t + 3 < n; ++t) {
        x[t + 3] = y[t];
    }
    const int max_lag = 10;
    const auto ccf = st::math::cross_correlation(x, y, max_lag);
    REQUIRE(ccf.size() == static_cast<size_t>(2 * max_lag + 1));
    const auto it = std::max_element(ccf.begin(), ccf.end());
    const int peak_lag = static_cast<int>(it - ccf.begin()) - max_lag;
    REQUIRE(peak_lag == 3);
    REQUIRE(*it > 0.9);
}

TEST_CASE("timeseries: fft_power_spectrum detects sinusoid for power-of-2 and prime n",
          "[math][timeseries]") {
    auto check_length = [](size_t n, size_t k_target) {
        const double f0 = static_cast<double>(k_target) / static_cast<double>(n);
        std::vector<double> x(n);
        for (size_t t = 0; t < n; ++t) {
            x[t] = 3.0 * std::cos(2.0 * std::numbers::pi * f0 * static_cast<double>(t)) + 5.0;
        }
        const auto spec = st::math::fft_power_spectrum(x);
        REQUIRE(spec.frequencies.size() == n / 2 + 1);
        const auto it = std::max_element(spec.power.begin() + 1, spec.power.end());
        const size_t peak_idx = static_cast<size_t>(it - spec.power.begin());
        REQUIRE(peak_idx == k_target);
        REQUIRE(spec.frequencies[peak_idx] == Approx(f0).margin(1e-12));
        REQUIRE(spec.amplitude[peak_idx] == Approx(3.0).margin(1e-9));
    };

    check_length(128, 12);  // radix-2 FFT
    check_length(127, 11);  // Bluestein FFT (prime length)
}

TEST_CASE("timeseries: moving average, SES, Holt-Winters, decomposition, differencing",
          "[math][timeseries]") {
    const auto sma = st::math::simple_moving_average({1.0, 2.0, 3.0, 4.0, 5.0}, 3);
    REQUIRE(sma.size() == 5);
    REQUIRE(std::isnan(sma[0]));
    REQUIRE(std::isnan(sma[1]));
    REQUIRE(sma[2] == Approx(2.0));
    REQUIRE(sma[3] == Approx(3.0));
    REQUIRE(sma[4] == Approx(4.0));

    // Simple exponential smoothing with fixed alpha and auto-optimized alpha.
    const std::vector<double> level_series{10.0, 12.0, 11.0, 13.0, 12.0, 14.0, 13.0, 15.0};
    const auto ses_fixed = st::math::simple_exp_smoothing(level_series, 0.5);
    REQUIRE(ses_fixed.alpha == Approx(0.5));
    REQUIRE(ses_fixed.fitted[1] == Approx(10.0));
    REQUIRE(ses_fixed.fitted[2] == Approx(11.0));  // 0.5*12 + 0.5*10

    const auto ses_auto = st::math::simple_exp_smoothing(level_series, 0.0);
    REQUIRE(ses_auto.alpha >= 0.01);
    REQUIRE(ses_auto.alpha <= 0.99);
    REQUIRE(ses_auto.sse <= ses_fixed.sse + 1e-6);

    // Noiseless additive linear + seasonal series: Holt-Winters should recover exactly.
    const int m = 4;
    const std::vector<double> seas_add{-2.0, 3.0, 1.0, -2.0};
    std::vector<double> y_add(32);
    for (size_t t = 0; t < y_add.size(); ++t) {
        y_add[t] = 20.0 + 1.5 * static_cast<double>(t) + seas_add[t % static_cast<size_t>(m)];
    }
    const auto hw_add = st::math::holt_winters(y_add, m, 0.3, 0.2, 0.2, false, 4);
    REQUIRE(hw_add.rmse == Approx(0.0).margin(1e-9));
    REQUIRE(hw_add.forecasts.size() == 4);
    for (int h = 1; h <= 4; ++h) {
        const size_t t_future = y_add.size() + static_cast<size_t>(h) - 1;
        const double expected = 20.0 + 1.5 * static_cast<double>(t_future) +
                                seas_add[t_future % static_cast<size_t>(m)];
        REQUIRE(hw_add.forecasts[static_cast<size_t>(h - 1)] == Approx(expected).margin(1e-9));
    }

    // Multiplicative Holt-Winters tracks multiplicative seasonality closely.
    const std::vector<double> seas_mul{0.8, 1.2, 1.1, 0.9};
    std::vector<double> y_mul(40);
    for (size_t t = 0; t < y_mul.size(); ++t) {
        y_mul[t] = (50.0 + 2.0 * static_cast<double>(t)) * seas_mul[t % static_cast<size_t>(m)];
    }
    const auto hw_mul = st::math::holt_winters(y_mul, m, 0.4, 0.2, 0.3, true, 4);
    REQUIRE(hw_mul.forecasts.size() == 4);
    REQUIRE(hw_mul.rmse < 2.0);

    // Classical additive decomposition.
    const auto dec_add = st::math::seasonal_decompose(y_add, m, false);
    for (size_t j = 0; j < static_cast<size_t>(m); ++j) {
        REQUIRE(dec_add.seasonal_indices[j] == Approx(seas_add[j]).margin(1e-9));
    }
    for (size_t t = 2; t + 2 < y_add.size(); ++t) {
        REQUIRE(dec_add.residual[t] == Approx(0.0).margin(1e-9));
    }

    // Differencing (order 1, order 2, seasonal).
    const auto d1 = st::math::difference({1.0, 4.0, 9.0, 16.0, 25.0}, 1, 0);
    REQUIRE(d1 == std::vector<double>{3.0, 5.0, 7.0, 9.0});
    const auto d2 = st::math::difference({1.0, 4.0, 9.0, 16.0, 25.0}, 2, 0);
    REQUIRE(d2 == std::vector<double>{2.0, 2.0, 2.0});
    const auto ds = st::math::difference(y_add, 1, m);
    REQUIRE(ds.size() == y_add.size() - static_cast<size_t>(m));
    for (double v : ds) {
        REQUIRE(v == Approx(1.5 * static_cast<double>(m)).margin(1e-10));
    }
}

TEST_CASE("timeseries: fit_ar recovers AR(2) via Yule-Walker and OLS", "[math][timeseries]") {
    st::math::StatRng rng(999ULL);
    const size_t n = 1500;
    const double c = 2.0;
    const double phi1 = 0.6;
    const double phi2 = -0.25;
    std::vector<double> x(n, 0.0);
    for (size_t t = 2; t < n; ++t) {
        x[t] = c + phi1 * x[t - 1] + phi2 * x[t - 2] + rng.normal(0.0, 1.0);
    }

    const auto ar_yw = st::math::fit_ar(x, 2, 5, 0.95, true);
    REQUIRE(ar_yw.has_value());
    REQUIRE(ar_yw->phi[0] == Approx(phi1).margin(0.08));
    REQUIRE(ar_yw->phi[1] == Approx(phi2).margin(0.08));
    REQUIRE(ar_yw->intercept == Approx(c).margin(0.3));
    REQUIRE(ar_yw->sigma2 == Approx(1.0).margin(0.15));
    REQUIRE(ar_yw->forecasts.size() == 5);
    for (size_t h = 0; h < 5; ++h) {
        REQUIRE(ar_yw->forecast_lower[h] < ar_yw->forecasts[h]);
        REQUIRE(ar_yw->forecasts[h] < ar_yw->forecast_upper[h]);
    }
    // Prediction interval width must widen with horizon.
    const double w1 = ar_yw->forecast_upper[0] - ar_yw->forecast_lower[0];
    const double w5 = ar_yw->forecast_upper[4] - ar_yw->forecast_lower[4];
    REQUIRE(w5 > w1);

    const auto ar_ols = st::math::fit_ar(x, 2, 5, 0.95, false);
    REQUIRE(ar_ols.has_value());
    REQUIRE(ar_ols->phi[0] == Approx(ar_yw->phi[0]).margin(0.03));
    REQUIRE(ar_ols->phi[1] == Approx(ar_yw->phi[1]).margin(0.03));
}

// =============================================================================
//  Goodness of Fit & Diagnostic Tests (Wave 1D)
// =============================================================================

TEST_CASE("goodness_of_fit: Shapiro-Wilk and Anderson-Darling normality tests",
          "[math][gof]") {
    // Exact n = 3 case: {0, 0, 1} => W = 0.75, p = 0.0
    const auto sw3 = st::math::shapiro_wilk_test({0.0, 0.0, 1.0});
    REQUIRE(sw3.statistic == Approx(0.75).margin(1e-10));
    REQUIRE(sw3.p_value == Approx(0.0).margin(1e-10));

    st::math::StatRng rng(555ULL);
    const auto norm_data = rng.normal_vec(150, 5.0, 2.0);
    const auto exp_data = rng.exponential_vec(150, 1.0);

    const auto sw_norm = st::math::shapiro_wilk_test(norm_data);
    REQUIRE(sw_norm.statistic > 0.97);
    REQUIRE(sw_norm.p_value > 0.05);

    const auto sw_exp = st::math::shapiro_wilk_test(exp_data);
    REQUIRE(sw_exp.statistic < 0.92);
    REQUIRE(sw_exp.p_value < 0.001);

    const auto ad_norm = st::math::anderson_darling_normal(norm_data);
    REQUIRE(ad_norm.a2 >= 0.0);
    REQUIRE(ad_norm.a2_star >= ad_norm.a2);
    REQUIRE(ad_norm.p_value > 0.05);

    const auto ad_exp = st::math::anderson_darling_normal(exp_data);
    REQUIRE(ad_exp.a2 > 1.5);
    REQUIRE(ad_exp.p_value < 0.001);
}

TEST_CASE("goodness_of_fit: runs test above/below median", "[math][gof]") {
    // Strongly clustered sequence -> very few runs -> small p-value.
    const std::vector<double> clustered{
        1, 2, 1, 2, 1, 2, 1, 2, 1, 2,
        10, 11, 10, 11, 10, 11, 10, 11, 10, 11
    };
    const auto r_clus = st::math::runs_test_above_below_median(clustered);
    REQUIRE(r_clus.runs == 2);
    REQUIRE(r_clus.p_value < 0.001);

    // Alternating sequence -> maximum runs -> small p-value.
    const std::vector<double> alt{
        1, 10, 2, 11, 1, 10, 2, 11, 1, 10, 2, 11, 1, 10, 2, 11
    };
    const auto r_alt = st::math::runs_test_above_below_median(alt);
    REQUIRE(r_alt.runs == 16);
    REQUIRE(r_alt.z_stat > 3.0);
    REQUIRE(r_alt.p_value < 0.01);
}

TEST_CASE("goodness_of_fit: chi2 GOF, chi2 independence, Fisher exact 2x2",
          "[math][gof]") {
    const auto gof_eq = st::math::chi2_gof_test({20.0, 20.0, 20.0, 20.0});
    REQUIRE(gof_eq.statistic == Approx(0.0).margin(1e-12));
    REQUIRE(gof_eq.df == Approx(3.0));
    REQUIRE(gof_eq.p_value == Approx(1.0).margin(1e-12));

    const auto gof_bad = st::math::chi2_gof_test({50.0, 10.0, 10.0, 10.0});
    REQUIRE(gof_bad.statistic == Approx(60.0).margin(1e-10));
    REQUIRE(gof_bad.p_value < 1e-10);

    const auto gof_ddof = st::math::chi2_gof_test({25.0, 25.0, 25.0, 25.0}, {20.0, 30.0, 20.0, 30.0}, 1);
    REQUIRE(gof_ddof.df == Approx(2.0));

    // Independence test on strongly associated 2x3 table.
    Eigen::MatrixXd tbl(2, 3);
    tbl << 30.0, 10.0, 5.0,
            5.0, 15.0, 35.0;
    const auto ind = st::math::chi2_independence(tbl);
    REQUIRE(ind.df == Approx(2.0));
    REQUIRE(ind.chi2 > 30.0);
    REQUIRE(ind.p_value < 1e-6);
    REQUIRE(ind.cramers_v > 0.5);
    REQUIRE(ind.expected.rows() == 2);
    REQUIRE(ind.expected.cols() == 3);
    REQUIRE(ind.expected.sum() == Approx(tbl.sum()));

    // Classic Lady Tasting Tea: [[3, 1], [1, 3]]
    // Exact hypergeometric: p_right = (16 + 1)/70 = 17/70 = 0.24285714,
    // p_two_sided = 2 * 17/70 = 34/70 = 0.48571429, odds ratio = 9.
    const auto fe = st::math::fisher_exact_2x2(3, 1, 1, 3);
    REQUIRE(fe.p_right == Approx(17.0 / 70.0).margin(1e-10));
    REQUIRE(fe.p_value == Approx(34.0 / 70.0).margin(1e-10));
    REQUIRE(fe.odds_ratio == Approx(9.0).margin(1e-10));

    // Extreme 2x2 table: [[4, 0], [0, 4]] => p_right = 1/70, p_two = 2/70, OR = +inf.
    const auto fe_ext = st::math::fisher_exact_2x2(4, 0, 0, 4);
    REQUIRE(fe_ext.p_right == Approx(1.0 / 70.0).margin(1e-10));
    REQUIRE(fe_ext.p_value == Approx(2.0 / 70.0).margin(1e-10));
    REQUIRE(std::isinf(fe_ext.odds_ratio));
}

TEST_CASE("goodness_of_fit: Levene, Brown-Forsythe, and Bartlett variance tests",
          "[math][gof]") {
    st::math::StatRng rng(777ULL);
    const auto g1 = rng.normal_vec(60, 0.0, 1.0);
    const auto g2 = rng.normal_vec(60, 5.0, 1.0);
    const auto g3 = rng.normal_vec(60, -3.0, 4.0);

    // Equal variance groups.
    REQUIRE(st::math::levene_test({g1, g2}, true).p_value > 0.05);
    REQUIRE(st::math::levene_test({g1, g2}, false).p_value > 0.05);
    REQUIRE(st::math::bartlett_test({g1, g2}).p_value > 0.05);

    // Unequal variance groups.
    const auto lev_med = st::math::levene_test({g1, g2, g3}, true);
    REQUIRE(lev_med.df1 == Approx(2.0));
    REQUIRE(lev_med.df2 == Approx(177.0));
    REQUIRE(lev_med.p_value < 1e-6);
    REQUIRE(st::math::levene_test({g1, g2, g3}, false).p_value < 1e-6);
    REQUIRE(st::math::bartlett_test({g1, g2, g3}).p_value < 1e-6);
}

TEST_CASE("goodness_of_fit: Grubbs and Dixon Q outlier tests", "[math][gof]") {
    const std::vector<double> with_outlier{
        10.1, 10.2, 9.9, 10.0, 10.3, 9.8, 10.1, 25.0, 9.9, 10.0
    };
    const auto gr = st::math::grubbs_outlier_test(with_outlier);
    REQUIRE(gr.index == 7);
    REQUIRE(gr.value == Approx(25.0));
    REQUIRE(gr.g_stat > 2.5);
    REQUIRE(gr.p_value < 1e-6);

    const auto dx = st::math::dixon_q_test(with_outlier);
    REQUIRE(dx.index == 7);
    REQUIRE(dx.is_high);
    REQUIRE(dx.q_stat > 0.9);
    REQUIRE(dx.p_value < 0.01);

    // Exact n = 3 Dixon Q critical value check: Q_95 = 0.970 => p ~= 0.05.
    const auto dx3 = st::math::dixon_q_test({0.0, 0.03, 1.0});
    REQUIRE(dx3.q_stat == Approx(0.970).margin(1e-6));
    REQUIRE(dx3.p_value == Approx(0.05).margin(0.002));

    // Clean sample without outlier should not trigger.
    const std::vector<double> clean{10.0, 10.1, 9.9, 10.2, 9.8, 10.0, 10.1, 9.9};
    REQUIRE(st::math::grubbs_outlier_test(clean).p_value > 0.2);
    REQUIRE(st::math::dixon_q_test(clean).p_value > 0.2);
}

// =============================================================================
//  RNG (Wave 1D)
// =============================================================================

TEST_CASE("rng: reproducibility, distributions, sampling, and multivariate normal",
          "[math][rng]") {
    st::math::StatRng r1(42ULL);
    st::math::StatRng r2(42ULL);
    for (int i = 0; i < 10; ++i) {
        REQUIRE(r1.normal(3.0, 2.0) == r2.normal(3.0, 2.0));
    }

    const size_t n = 20000;
    auto mean_of = [](const std::vector<double>& v) {
        return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
    };

    REQUIRE(mean_of(r1.uniform_vec(n, 2.0, 6.0)) == Approx(4.0).margin(0.05));
    REQUIRE(mean_of(r1.normal_vec(n, -5.0, 2.0)) == Approx(-5.0).margin(0.05));
    REQUIRE(mean_of(r1.exponential_vec(n, 0.25)) == Approx(4.0).margin(0.15));

    double sum_gamma = 0.0, sum_beta = 0.0, sum_chi2 = 0.0, sum_pois = 0.0, sum_bin = 0.0;
    double sum_bern = 0.0, sum_geom = 0.0, sum_nb = 0.0, sum_logis = 0.0, sum_lap = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sum_gamma += r1.gamma(3.0, 2.0);        // mean = 6
        sum_beta += r1.beta(2.0, 5.0);          // mean = 2/7
        sum_chi2 += r1.chi2(4.0);               // mean = 4
        sum_pois += static_cast<double>(r1.poisson(3.5));
        sum_bin += static_cast<double>(r1.binomial(20, 0.3));  // mean = 6
        sum_bern += r1.bernoulli(0.4) ? 1.0 : 0.0;
        sum_geom += static_cast<double>(r1.geometric(0.25));   // mean = (1-p)/p = 3
        sum_nb += static_cast<double>(r1.negative_binomial(4, 0.5));  // mean = r(1-p)/p = 4
        sum_logis += r1.logistic(2.0, 1.5);
        sum_lap += r1.laplace(-1.0, 2.0);
    }
    const double nd = static_cast<double>(n);
    REQUIRE(sum_gamma / nd == Approx(6.0).margin(0.15));
    REQUIRE(sum_beta / nd == Approx(2.0 / 7.0).margin(0.01));
    REQUIRE(sum_chi2 / nd == Approx(4.0).margin(0.1));
    REQUIRE(sum_pois / nd == Approx(3.5).margin(0.08));
    REQUIRE(sum_bin / nd == Approx(6.0).margin(0.08));
    REQUIRE(sum_bern / nd == Approx(0.4).margin(0.02));
    REQUIRE(sum_geom / nd == Approx(3.0).margin(0.12));
    REQUIRE(sum_nb / nd == Approx(4.0).margin(0.12));
    REQUIRE(sum_logis / nd == Approx(2.0).margin(0.1));
    REQUIRE(sum_lap / nd == Approx(-1.0).margin(0.1));

    // Sampling without replacement yields unique valid indices.
    const auto idx = r1.sample_indices(20, 10, false);
    REQUIRE(idx.size() == 10);
    const std::set<size_t> uniq(idx.begin(), idx.end());
    REQUIRE(uniq.size() == 10);
    for (size_t i : idx) REQUIRE(i < 20);

    // Multivariate normal (SPD covariance).
    Eigen::VectorXd mu(2);
    mu << 2.0, -3.0;
    Eigen::MatrixXd cov(2, 2);
    cov << 4.0, 1.8,
           1.8, 1.0;
    const auto mvn = r1.multivariate_normal(mu, cov, 8000);
    REQUIRE(mvn.rows() == 8000);
    REQUIRE(mvn.cols() == 2);
    const Eigen::VectorXd est_mean = mvn.colwise().mean().transpose();
    const Eigen::MatrixXd est_cov = st::math::covariance_matrix(mvn);
    REQUIRE(est_mean(0) == Approx(mu(0)).margin(0.08));
    REQUIRE(est_mean(1) == Approx(mu(1)).margin(0.05));
    REQUIRE(est_cov(0, 0) == Approx(cov(0, 0)).margin(0.25));
    REQUIRE(est_cov(0, 1) == Approx(cov(0, 1)).margin(0.12));
    REQUIRE(est_cov(1, 1) == Approx(cov(1, 1)).margin(0.08));

    // Multivariate normal (rank-deficient PSD covariance -> LDLT fallback).
    Eigen::MatrixXd psd_cov(2, 2);
    psd_cov << 1.0, 1.0,
               1.0, 1.0;
    const auto mvn_psd = r1.multivariate_normal(Eigen::VectorXd::Zero(2), psd_cov, 200);
    REQUIRE(mvn_psd.allFinite());
    REQUIRE((mvn_psd.col(0) - mvn_psd.col(1)).cwiseAbs().maxCoeff() < 1e-10);
}

// =============================================================================
//  Reference values below come from SciPy 1.16 / statsmodels 0.14 or, for the badly
//  scaled regressions, from exact rational arithmetic on the same doubles.
// =============================================================================

namespace {
void check_rel(double got, double want, double rel = 1e-9) {
    INFO("got " << got << " want " << want);
    REQUIRE(got == Approx(want).epsilon(rel).margin(0.0));
}
}  // namespace

TEST_CASE("distributions: accurate upper tails", "[math][distributions]") {
    check_rel(st::math::normal_sf(9.0), 1.1285884059538324e-19);
    check_rel(st::math::t_two_sided_p(-15.0, 30.0), 1.7533296557484855e-15);
    check_rel(st::math::chi2_sf(200.0, 5.0), 2.840622898641554e-41);
    check_rel(st::math::f_sf(400.0, 3.0, 40.0), 7.533036113041845e-30);
    check_rel(st::math::beta_sf(0.999, 2.0, 9.0), 9.991e-27, 1e-8);
    check_rel(st::math::gamma_sf(80.0, 2.0, 1.5), 3.738470702299645e-22);
    REQUIRE(st::math::normal_sf(3.0, 3.0, 2.0) == Approx(0.5));
}

TEST_CASE("distributions: discrete quantile is the smallest k with CDF >= p", "[math][distributions]") {
    using st::math::DistKind;
    const std::vector<double> ps{0.05, 0.10, 0.25, 0.40, 0.50, 0.90};
    const std::vector<double> pois{1, 2, 3, 3, 4, 7};
    const std::vector<double> bin{3, 3, 5, 5, 6, 9};
    const std::vector<double> nb{2, 3, 4, 6, 7, 13};
    const std::vector<double> geo{0, 0, 1, 2, 3, 10};
    for (size_t i = 0; i < ps.size(); ++i) {
        CAPTURE(ps[i]);
        REQUIRE(st::math::dist_quantile(DistKind::Poisson, ps[i], {4.0}) == pois[i]);
        REQUIRE(st::math::dist_quantile(DistKind::Binomial, ps[i], {20.0, 0.3}) == bin[i]);
        REQUIRE(st::math::dist_quantile(DistKind::NegativeBinomial, ps[i], {5.0, 0.4}) == nb[i]);
        REQUIRE(st::math::dist_quantile(DistKind::Geometric, ps[i], {0.2}) == geo[i]);
    }
}

TEST_CASE("distributions: never throw, NaN for invalid input", "[math][distributions]") {
    using namespace st::math;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const std::vector<double> values{nan, -inf, inf, -1.0, 0.0, 1e-300, 0.5, 1.0, 2.0, 1e200, 1e308};
    for (int k = 0; k <= static_cast<int>(DistKind::Geometric); ++k) {
        const auto kind = static_cast<DistKind>(k);
        for (double a : values) {
            for (double b : values) {
                for (double x : values) {
                    REQUIRE_NOTHROW((void)dist_pdf(kind, x, {a, b}));
                    REQUIRE_NOTHROW((void)dist_cdf(kind, x, {a, b}));
                }
                for (double p : {nan, -0.1, 0.0, 1e-300, 0.3, 0.5, 1.0, 1.1}) {
                    REQUIRE_NOTHROW((void)dist_quantile(kind, p, {a, b}));
                }
            }
        }
        REQUIRE(std::isnan(dist_cdf(kind, nan, {0.5, 0.5})));
        REQUIRE(std::isnan(dist_quantile(kind, 1.5, {0.5, 0.75})));
    }
    REQUIRE(std::isnan(normal_cdf(1.0, 0.0, 0.0)));
    REQUIRE(std::isnan(t_cdf(1.0, 0.0)));
    REQUIRE(std::isnan(t_two_sided_p(nan, 5.0)));
    REQUIRE(t_two_sided_p(0.0, 5.0) == Approx(1.0));
    REQUIRE(std::isnan(f_sf(1.0, 2.0, 0.0)));
    REQUIRE(f_cdf(inf, 3.0, 5.0) == 1.0);
    REQUIRE(chi2_sf(inf, 3.0) == 0.0);
    REQUIRE(normal_quantile(1.0) == inf);
    REQUIRE(weibull_quantile(0.0, 2.0, 1.0) == 0.0);
    REQUIRE(poisson_cdf(0.0, 0.0) == 1.0);
}

TEST_CASE("linalg: OLS on badly scaled polynomials", "[math][linalg]") {
    // y = 3 + .02 (x-1987) + .001 (x-1987)^2 + .3 sin(1.7 i), x = 1950..2024
    const int n = 75;
    Eigen::MatrixXd X(n, 4);
    Eigen::VectorXd y(n);
    for (int i = 0; i < n; ++i) {
        const double x = 1950.0 + i;
        X.row(i) << 1.0, x, x * x, x * x * x;
        y(i) = 3.0 + 0.02 * (x - 1987.0) + 0.001 * (x - 1987.0) * (x - 1987.0) + 0.3 * std::sin(1.7 * i);
    }
    const auto quad = st::math::fit_ols(X.leftCols(3), y);
    REQUIRE(quad.has_value());
    check_rel(quad->beta(0), 3918.1636258840476, 1e-7);
    check_rel(quad->beta(1), -3.960524981250317, 1e-7);
    check_rel(quad->beta(2), 0.0010015779619261765, 1e-7);
    check_rel(quad->std_error(0), 233.9115772462319, 1e-7);
    check_rel(quad->std_error(2), 5.924980461675564e-05, 1e-7);
    check_rel(quad->sse, 3.3293081745931765, 1e-9);
    check_rel(quad->p_value(2), 8.993450164988083e-27, 1e-6);

    const auto cubic = st::math::fit_ols(X, y);
    REQUIRE(cubic.has_value());
    REQUIRE(cubic->rank == 4);
    check_rel(cubic->t_stat(3), -0.3096193136627874, 1e-4);
    check_rel(cubic->p_value(3), 0.7577573541985579, 1e-4);
    check_rel(cubic->sse, 3.3248190077436193, 1e-7);

    // Quadratic in epoch seconds.
    Eigen::MatrixXd E(40, 3);
    Eigen::VectorXd ye(40);
    for (int i = 0; i < 40; ++i) {
        const double t = 1.7e9 + 86400.0 * i;
        E.row(i) << 1.0, t, t * t;
        ye(i) = 10.0 + 0.3 * i - 0.01 * i * i + 0.2 * std::cos(2.1 * i);
    }
    const auto epoch = st::math::fit_ols(E, ye);
    REQUIRE(epoch.has_value());
    check_rel(epoch->t_stat(0), -50.37007423108514, 1e-4);
    check_rel(epoch->t_stat(2), -50.393473930489705, 1e-4);
    check_rel(epoch->sse, 0.8097444453320081, 1e-6);
}

TEST_CASE("linalg: OLS is independent of units", "[math][linalg]") {
    Eigen::MatrixXd X(8, 3);
    Eigen::VectorXd y(8);
    X.col(0).setOnes();
    X.col(1) << 1, 2, 3, 4, 5, 6, 7, 8;
    X.col(2) << 2, 1, 4, 3, 6, 5, 9, 7;
    y << 1.2, 2.9, 2.1, 4.4, 4.2, 6.6, 5.1, 8.3;
    const auto base = st::math::fit_ols(X, y);
    REQUIRE(base.has_value());
    for (double sx : {1e-150, 1e-13, 1e13, 1e150}) {
        for (double sy : {1e-200, 1e-16, 1e200}) {
            CAPTURE(sx, sy);
            // The slope scales as sy / sx, which has to be representable.
            if (const double lg = std::log10(sy) - std::log10(sx); std::abs(lg) > 300.0) continue;
            Eigen::MatrixXd Xs = X;
            Xs.col(1) *= sx;
            const auto r = st::math::fit_ols(Xs, y * sy);
            REQUIRE(r.has_value());
            REQUIRE(r->rank == 3);
            for (int j = 0; j < 3; ++j) check_rel(r->t_stat(j), base->t_stat(j), 1e-8);
            check_rel(r->f_stat, base->f_stat, 1e-8);
            check_rel(r->r_squared, base->r_squared, 1e-10);
        }
    }
}

TEST_CASE("linalg: rank-deficient OLS uses n - rank and flags aliased columns", "[math][linalg]") {
    Eigen::MatrixXd X(8, 5);
    Eigen::VectorXd y(8);
    X.col(0).setOnes();
    X.col(1) << 1, 2, 3, 4, 5, 6, 7, 8;
    X.col(2) << 2, 1, 4, 3, 6, 5, 9, 7;
    X.col(3) = X.col(1) + X.col(2);
    X.col(4).setConstant(98.6);
    y << 1.2, 2.9, 2.1, 4.4, 4.2, 6.6, 5.1, 8.3;
    const auto r = st::math::fit_ols(X, y);
    REQUIRE(r.has_value());
    REQUIRE(r->rank == 3);
    REQUIRE(r->df_error == 5);
    REQUIRE(r->df_model == 2);
    REQUIRE(r->aliased == std::vector<bool>{false, false, false, true, true});
    check_rel(r->mse, 0.10141254125412522);
    check_rel(r->f_stat, 186.529875032544);
    check_rel(r->f_pvalue, 2.0115179093484993e-05);
    check_rel(r->adj_r_squared, 0.9814844082217299);
    check_rel(r->press, 1.387381891836727);
    check_rel(r->beta(1), 1.5518151815181518);
    check_rel(r->std_error(2), 0.09680628056834394);
    REQUIRE(r->beta(3) == 0.0);
    REQUIRE(std::isnan(r->p_value(3)));
    REQUIRE(r->leverage.sum() == Approx(3.0));
}

TEST_CASE("linalg: exact, saturated and constant-response fits", "[math][linalg]") {
    const double inf = std::numeric_limits<double>::infinity();
    Eigen::MatrixXd X(3, 2);
    X << 1, 1, 1, 2, 1, 3;
    const auto exact = st::math::fit_ols(X, Eigen::Vector3d(2.0, 4.0, 6.0));
    REQUIRE(exact.has_value());
    REQUIRE(exact->exact_fit);
    REQUIRE(exact->t_stat(1) == inf);
    REQUIRE(exact->p_value(1) == 0.0);
    REQUIRE(std::isnan(exact->p_value(0)));  // the true intercept is zero: 0/0
    REQUIRE(exact->f_stat == inf);
    REQUIRE(exact->f_pvalue == 0.0);

    // Two points, two parameters: no error variance, hence no test.
    const auto sat = st::math::fit_ols(X.topRows(2), Eigen::Vector2d(2.0, 5.0));
    REQUIRE(sat.has_value());
    REQUIRE(sat->df_error == 0);
    REQUIRE(sat->beta(1) == Approx(3.0));
    REQUIRE(std::isnan(sat->f_pvalue));
    REQUIRE(std::isnan(sat->p_value(1)));

    const auto flat = st::math::fit_ols(X, Eigen::Vector3d(0.1, 0.1, 0.1));
    REQUIRE(flat.has_value());
    REQUIRE(std::isnan(flat->f_pvalue));
    REQUIRE(flat->beta(0) == Approx(0.1));

    // A small but real response is not a perfect fit.
    const auto tiny = st::math::fit_ols(X, Eigen::Vector3d(1e-20, 3e-20, 2e-20));
    REQUIRE(tiny.has_value());
    REQUIRE_FALSE(tiny->exact_fit);
    REQUIRE(tiny->p_value(1) == Approx(2.0 / 3.0));  // r = 0.5, n = 3
}

TEST_CASE("linalg: WLS drops zero weights and reports the weighted likelihood", "[math][linalg]") {
    Eigen::MatrixXd X(8, 2);
    X.col(0).setOnes();
    X.col(1) << 1, 2, 3, 4, 5, 6, 7, 8;
    const Eigen::VectorXd y = (Eigen::VectorXd(8) << 1.2, 2.9, 2.1, 4.4, 4.2, 6.6, 5.1, 8.3).finished();
    const Eigen::VectorXd w = (Eigen::VectorXd(8) << 1, 2, 0, 3, 1, 2, 4, 1).finished();
    const auto r = st::math::fit_ols(X, y, true, w);
    REQUIRE(r.has_value());
    REQUIRE(r->n_effective == 7);
    REQUIRE(r->df_error == 5);
    check_rel(r->beta(0), 1.337276785714287);
    check_rel(r->std_error(1), 0.18101913406411327);
    check_rel(r->r_squared, 0.7381978626076722);
    check_rel(r->aic, 24.82267881773673);
    REQUIRE(r->fitted(2) == Approx(1.337276785714287 + 3.0 * 0.6796875));

    REQUIRE_FALSE(st::math::fit_ols(X, y, true, w.head(5)).has_value());
    REQUIRE_FALSE(st::math::fit_ols(X, y, true, -w).has_value());
    Eigen::VectorXd bad = y;
    bad(3) = std::numeric_limits<double>::quiet_NaN();
    REQUIRE_FALSE(st::math::fit_ols(X, bad).has_value());
}

TEST_CASE("nonparametric: ties, continuity, exact p and alternatives", "[math][nonparametric]") {
    using st::math::Alternative;
    const std::vector<double> u{1, 2, 2, 3, 4, 4, 4, 5, 1, 2};
    const std::vector<double> v{3, 4, 4, 5, 5, 2, 6, 6, 4, 3};
    std::vector<double> d(u.size());
    for (size_t i = 0; i < u.size(); ++i) d[i] = v[i] - u[i];
    const std::vector<double> a{1.1, 2.2, 3.3, 4.4};
    const std::vector<double> b{2.5, 3.6, 4.7, 5.8, 6.9};
    const std::vector<double> e{1.5, -0.5, 2.5, 3.1, -2.2, 4.7, 0.3};
    struct Row { Alternative alt; double mw, mw_exact, sr, sr_exact, sign; };
    const std::vector<Row> rows{
        {Alternative::TwoSided, 0.04898112266412043, 0.1111111111111111, 0.03198726691866421, 0.21875, 0.021484375},
        {Alternative::Less, 0.024490561332060214, 0.05555555555555555, 0.9877495676931414, 0.921875, 0.9990234375},
        {Alternative::Greater, 0.9796199485951872, 0.9682539682539683, 0.015993633459332104, 0.109375, 0.0107421875}};
    for (const auto& r : rows) {
        const auto mw = st::math::mann_whitney_u(u, v, r.alt);
        REQUIRE(mw.statistic == 24.0);
        REQUIRE_FALSE(mw.exact);
        check_rel(mw.p_value, r.mw);
        REQUIRE(st::math::mann_whitney_u(a, b, r.alt).exact);
        check_rel(st::math::mann_whitney_u(a, b, r.alt).p_value, r.mw_exact);
        check_rel(st::math::wilcoxon_signed_rank(d, 0.0, r.alt).p_value, r.sr);
        check_rel(st::math::wilcoxon_signed_rank(e, 0.0, r.alt).p_value, r.sr_exact);
        check_rel(st::math::sign_test(d, 0.0, r.alt).p_value, r.sign);
    }
    const auto kw = st::math::kruskal_wallis({u, v, {2, 2, 3, 7}});
    check_rel(kw.statistic, 4.0553861788617915);
    check_rel(kw.p_value, 0.1316388501922956);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const auto fr = st::math::friedman_test({{1, 2, 2}, {3, 1, 2}, {1, 1, 3}, {2, 3, 3}, {1, 2, 3}, {1, nan, 2}});
    check_rel(fr.statistic, 3.6470588235294135);
    check_rel(fr.p_value, 0.16145490331307893);

    REQUIRE(std::isnan(st::math::wilcoxon_signed_rank({5, 5, 5}, 5.0).p_value));
    REQUIRE(std::isnan(st::math::sign_test({5, 5}, 5.0).p_value));
    REQUIRE(std::isnan(st::math::mann_whitney_u(std::vector<double>(10, 1.0), std::vector<double>(10, 1.0)).p_value));
    REQUIRE(std::isnan(st::math::kruskal_wallis({{1, 1}, {1, 1}}).p_value));
}

namespace {
// Body temperatures read off the stem-and-leaf display printed in "One Variable Analysis.md".
std::vector<double> spec_temperatures() {
    std::vector<double> out{96.3, 96.4, 100.8};
    const std::vector<std::pair<int, std::string>> rows{
        {96, "7789"}, {97, "0111222344444"}, {97, "556666777888888899999"},
        {98, "00000000000111222222222233333444444444"}, {98, "555666666666677777777888888888899"},
        {99, "000001112223344"}, {99, "59"}, {100, "0"}};
    for (const auto& [stem, leaves] : rows) {
        for (char leaf : leaves) out.push_back((stem * 10 + (leaf - '0')) / 10.0);
    }
    return out;
}
const std::vector<double> kSkewed{3.1, 4.7, 5.2, 6.6, 7.1, 7.4, 8.9, 9.3, 10.8, 12.5, 14.9, 21.7};
}  // namespace

TEST_CASE("descriptive: reproduces the spec's body temperature statistics", "[math][descriptive]") {
    const auto x = spec_temperatures();
    REQUIRE(x.size() == 130);
    const auto s = st::math::compute_summary_stats(x);
    REQUIRE(s.mean == Approx(98.2492).margin(5e-5));
    REQUIRE(s.stddev == Approx(0.733183).margin(5e-7));
    REQUIRE(s.winsorized_mean == Approx(98.2415).margin(5e-5));
    REQUIRE(s.winsorized_sigma == Approx(0.705612).margin(5e-7));
    REQUIRE(s.gini.value() == Approx(0.00414872).margin(5e-9));
    REQUIRE(s.skewness == Approx(-0.00441913).margin(5e-9));
    REQUIRE(s.kurtosis == Approx(0.780457).margin(5e-7));
    REQUIRE(s.sbi == Approx(0.714878).margin(5e-7));
    REQUIRE(s.sextile_1_6 == Approx(97.6));
    REQUIRE(s.sextile_5_6 == Approx(98.8));

    const auto sorted = st::math::clean_and_sort(x);
    const std::vector<std::pair<double, double>> table{{1, 96.4}, {5, 97.0}, {10, 97.25}, {25, 97.8}, {50, 98.3},
                                                       {75, 98.7}, {90, 99.1}, {95, 99.3}, {99, 100.0}};
    for (const auto& [pct, want] : table) {
        CAPTURE(pct);
        REQUIRE(st::math::percentile_sorted(sorted, pct) == Approx(want));
    }
    // SciPy wilcoxon(correction=True) on exact tenths; the spec prints 2.25961e-7.
    check_rel(st::math::wilcoxon_signed_rank(x, 98.6).p_value, 2.2554003667929122e-07, 1e-8);
}

TEST_CASE("descriptive: percentile edge cases", "[math][descriptive]") {
    const std::vector<double> x{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13};
    REQUIRE(st::math::percentile_sorted(x, 0) == 1.0);
    REQUIRE(st::math::percentile_sorted(x, 25) == 3.5);
    REQUIRE(st::math::percentile_sorted(x, 75) == 9.5);
    REQUIRE(st::math::percentile_sorted(x, 90) == 11.0);
    REQUIRE(st::math::percentile_sorted(x, 100) == 13.0);
    REQUIRE(st::math::percentile_sorted({4.0}, 30) == 4.0);
    // n*p/100 = 7 exactly on paper, 7.000000000000001 in floating point.
    std::vector<double> hundred(100);
    std::iota(hundred.begin(), hundred.end(), 1.0);
    REQUIRE(st::math::percentile_sorted(hundred, 7.0) == 7.5);
}

TEST_CASE("descriptive: constant and extreme data", "[math][descriptive]") {
    const auto c = st::math::compute_summary_stats(std::vector<double>(10, 0.1));
    REQUIRE(c.mean == 0.1);
    REQUIRE(c.stddev == 0.0);
    REQUIRE(c.gini.value() == 0.0);
    REQUIRE(std::isnan(c.skewness));
    REQUIRE(std::isnan(c.kurtosis));
    const auto base = st::math::compute_summary_stats(kSkewed);
    for (double k : {1e-200, 1e200}) {
        auto y = kSkewed;
        for (double& v : y) v *= k;
        const auto s = st::math::compute_summary_stats(y);
        check_rel(s.stddev / k, base.stddev);
        check_rel(s.skewness, base.skewness);
        check_rel(s.kurtosis, base.kurtosis, 1e-8);
        REQUIRE(st::math::shapiro_wilk_test(y).p_value == Approx(st::math::shapiro_wilk_test(kSkewed).p_value));
    }
    REQUIRE(st::math::compute_histogram(kSkewed, 2000000000).counts.size() == 10000);
    for (double v : {1e20, -1e300, 0.0}) {
        const auto h = st::math::compute_histogram(std::vector<double>(5, v), 7);
        REQUIRE(std::accumulate(h.counts.begin(), h.counts.end(), size_t{0}) == 5);
        REQUIRE(h.bin_width > 0.0);
    }
    REQUIRE(st::math::compute_kde(std::vector<double>(5, 2.0)).x.empty());
}

TEST_CASE("descriptive: stem-and-leaf display matches the spec", "[math][descriptive]") {
    const auto text = st::math::format_stem_and_leaf(spec_temperatures());
    INFO(text);
    for (const char* row : {"unit = 0.1", "1|2 represents 1.2", "LO|96.3 96.4\n", "     6   96|7789\n",
                            "    19   97|0111222344444\n", "    40   97|556666777888888899999\n",
                            "  (38)   98|00000000000111222222222233333444444444\n",
                            "    52   98|555666666666677777777888888888899\n", "    19   99|000001112223344\n",
                            "     4   99|59\n", "     2  100|0\n", "HI|100.8\n"}) {
        CAPTURE(row);
        REQUIRE(text.find(row) != std::string::npos);
    }
    const auto neg = st::math::format_stem_and_leaf({-15, -12, -7, -3, 0, 4, 8, 11, 19, 25, 31});
    INFO(neg);
    for (const char* row : {"-1|52\n", "-0|73\n", " 0|048\n", " 1|19\n", " 2|5\n", " 3|1\n"}) {
        CAPTURE(row);
        REQUIRE(neg.find(row) != std::string::npos);
    }
    REQUIRE(st::math::format_stem_and_leaf({1e20, 1e20, 1e20}).find("|000\n") != std::string::npos);
    REQUIRE(st::math::format_stem_and_leaf(kSkewed, false).find("HI|") == std::string::npos);
}

TEST_CASE("gof: large Anderson-Darling statistics and undefined tests", "[math][gof]") {
    std::vector<double> expo(8000);
    for (size_t i = 0; i < expo.size(); ++i) expo[i] = -std::log(1.0 - (static_cast<double>(i) + 0.5) / 8000.0);
    const auto ad = st::math::anderson_darling_normal(expo);
    REQUIRE(ad.a2_star > 153.0);
    REQUIRE(ad.p_value == 0.0);

    const std::vector<double> flat(12, 0.1);
    REQUIRE(std::isnan(st::math::shapiro_wilk_test(flat).p_value));
    REQUIRE(std::isnan(st::math::anderson_darling_normal(flat).p_value));
    REQUIRE(std::isnan(st::math::grubbs_outlier_test(flat).p_value));
    REQUIRE(std::isnan(st::math::dixon_q_test(flat).p_value));
    REQUIRE(std::isnan(st::math::runs_test_above_below_median(flat).p_value));
    REQUIRE(std::isnan(st::math::levene_test({flat, flat}).p_value));
    REQUIRE(std::isnan(st::math::bartlett_test({flat, flat}).p_value));
    REQUIRE(std::isnan(st::math::dixon_q_test(spec_temperatures()).p_value));  // n > 30

    check_rel(st::math::fisher_exact_2x2(812, 688, 688, 812).p_value, 6.99888439819563e-06, 1e-6);
    check_rel(st::math::fisher_exact_2x2(500, 500, 500, 500).p_value, 1.0);
    check_rel(st::math::fisher_exact_2x2(1510, 1490, 1490, 1510).p_value, 0.6237286931752888, 1e-6);
    REQUIRE(st::math::ks_asymptotic_pvalue(0.0001, 100) == 1.0);
}

TEST_CASE("nonparametric: Kendall tau-b", "[math][nonparametric]") {
    const std::vector<double> a{1, 2, 2, 3, 4, 4, 4, 5, 1, 2, 6, 3};
    const std::vector<double> b{3, 4, 4, 5, 5, 2, 6, 6, 4, 3, 7, 1};
    const auto tied = st::math::kendall_tau_test(a, b);
    check_rel(tied.statistic, 0.49159604012508745);
    check_rel(tied.p_value, 0.03901107897341813);
    const auto exact = st::math::kendall_tau_test({1, 2, 3, 4, 5, 6, 7}, {2, 1, 4, 3, 7, 5, 6});
    REQUIRE(exact.exact);
    check_rel(exact.statistic, 0.6190476190476191);
    check_rel(exact.p_value, 0.06904761904761905);
    REQUIRE(st::math::kendall_tau(a, a) == Approx(1.0));
    REQUIRE(std::isnan(st::math::kendall_tau(a, std::vector<double>(12, 3.0))));
}

TEST_CASE("distributions: fits are maximum likelihood", "[math][distributions]") {
    using st::math::DistKind;
    struct Fit { DistKind kind; double p0, p1, ll; };
    const std::vector<Fit> fits{
        {DistKind::Normal, 9.35, 5.133579293595878, -36.13483174380403},
        {DistKind::Logistic, 8.724976625764512, 2.6430596434863505, -35.83163871689964},
        {DistKind::ExtremeValue, 7.190141949729615, 3.5260683283617773, -34.47268197360759},
        {DistKind::Cauchy, 7.771977706670117, 2.3887871544835946, -36.76495024617129},
        {DistKind::Weibull, 2.0375055593942992, 10.609127274923157, -34.9790835731272},
        {DistKind::Gamma, 4.0345182003806555, 2.3175010252823505, -34.42796500719611},
        {DistKind::Laplace, 8.15, 3.6666666666666665, -35.90916197628247},
        {DistKind::Loglogistic, 2.105278456870174, 0.2935826443964551, -34.413410117449985}};
    for (const auto& f : fits) {
        const auto r = st::math::fit_distribution(f.kind, kSkewed);
        REQUIRE(r.has_value());
        CAPTURE(r->name);
        check_rel(r->params[0], f.p0, 1e-6);
        check_rel(r->params[1], f.p1, 1e-6);
        check_rel(r->log_likelihood, f.ll, 1e-9);
        if (f.kind != DistKind::Loglogistic) {  // units
            auto y = kSkewed;
            for (double& v : y) v *= 1e-10;
            const auto scaled = st::math::fit_distribution(f.kind, y);
            REQUIRE(scaled.has_value());
            check_rel(scaled->params[1], f.p1 * 1e-10, 1e-6);
        }
    }
    const auto beta = st::math::fit_distribution(DistKind::Beta, {0.2, 0.4, 0.5});
    REQUIRE_FALSE(beta.has_value());
    REQUIRE(beta.error().code == st::core::ErrorCode::NotImplemented);
    REQUIRE_FALSE(st::math::fit_distribution(DistKind::Normal, {2, 2, 2}).has_value());
}

TEST_CASE("optimize: Levenberg-Marquardt does not depend on units", "[math][optimize]") {
    const Eigen::VectorXd x = Eigen::VectorXd::LinSpaced(10, 1.0, 10.0);
    const Eigen::VectorXd ye =
        (Eigen::VectorXd(10) << 8.1, 6.0, 4.2, 3.3, 2.2, 1.7, 1.4, 0.9, 0.8, 0.5).finished();
    const Eigen::VectorXd ym =
        (Eigen::VectorXd(10) << 2.6, 4.1, 5.0, 5.9, 6.2, 6.8, 7.0, 7.4, 7.5, 7.8).finished();
    for (double sy : {1.0, 1e-9, 1e9}) {
        for (double sx : {1.0, 1e-6, 1e6}) {
            CAPTURE(sx, sy);
            const auto expo = [&](const Eigen::VectorXd& p) -> Eigen::VectorXd {
                return (p(0) * (p(1) * sx * x.array()).exp()).matrix() - ye * sy;
            };
            // References: scipy.optimize.curve_fit.
            const auto e = st::math::levenberg_marquardt(expo, Eigen::Vector2d(4.0 * sy, 0.0));
            REQUIRE(e.converged);
            REQUIRE(e.rank == 2);
            check_rel(e.x[0] / sy, 11.01987549484851, 1e-6);
            check_rel(e.x[1] * sx, -0.3094400276814808, 1e-6);
            check_rel(e.fval / sy / sy, 0.09472967889970127, 1e-8);
            const double mse = e.fval / 8.0;
            check_rel(std::sqrt(mse * e.cov_unscaled(0, 0)) / sy, 0.17416065925131644, 1e-5);
            check_rel(std::sqrt(mse * e.cov_unscaled(1, 1)) * sx, 0.0060033035101492585, 1e-5);

            const auto mm = [&](const Eigen::VectorXd& p) -> Eigen::VectorXd {
                return (p(0) * sx * x.array() / (p(1) + sx * x.array())).matrix() - ym * sy;
            };
            const auto m = st::math::levenberg_marquardt(mm, Eigen::Vector2d(8.5 * sy, 5.5 * sx));
            REQUIRE(m.converged);
            check_rel(m.x[0] / sy, 9.99254376808302, 1e-6);
            check_rel(m.x[1] / sx, 2.8990894792123214, 1e-6);
        }
    }
}

TEST_CASE("optimize: convergence flag is honest", "[math][optimize]") {
    const Eigen::VectorXd x = Eigen::VectorXd::LinSpaced(10, 1.0, 10.0);
    // a and b only enter as a product.
    const auto product = [&](const Eigen::VectorXd& p) -> Eigen::VectorXd {
        return p(0) * p(1) * x - Eigen::VectorXd(2.0 * x.array() + x.array().sin());
    };
    const auto r = st::math::levenberg_marquardt(product, Eigen::Vector2d(1.0, 1.0));
    REQUIRE_FALSE(r.converged);
    REQUIRE(r.rank == 1);
    REQUIRE(r.cov_unscaled.size() == 0);
    // Start where the model does not respond at all (the case of a Gompertz fit on calendar years).
    const auto dead = [&](const Eigen::VectorXd& p) -> Eigen::VectorXd {
        return (p(0) * (-800.0 * p(1) * x.array()).exp()).matrix() - x;
    };
    REQUIRE_FALSE(st::math::levenberg_marquardt(dead, Eigen::Vector2d(1.0, 1.0)).converged);
    const auto bad = [&](const Eigen::VectorXd& p) -> Eigen::VectorXd {
        return Eigen::VectorXd::Constant(10, std::log(p(0)));
    };
    REQUIRE_FALSE(st::math::levenberg_marquardt(bad, Eigen::VectorXd::Constant(1, -1.0)).converged);
    // Out of iterations.
    const auto rosenbrock = [](const Eigen::VectorXd& p) -> Eigen::VectorXd {
        return Eigen::Vector2d(10.0 * (p(1) - p(0) * p(0)), 1.0 - p(0));
    };
    REQUIRE_FALSE(st::math::levenberg_marquardt(rosenbrock, Eigen::Vector2d(-1.2, 1.0), 1e-9, 3).converged);
    const auto ok = st::math::levenberg_marquardt(rosenbrock, Eigen::Vector2d(-1.2, 1.0));
    REQUIRE(ok.converged);
    REQUIRE(ok.x[0] == Approx(1.0));
}

TEST_CASE("optimize: Nelder-Mead does not stop on symmetric vertices", "[math][optimize]") {
    const auto f = [](const std::vector<double>& v) { return (v[0] - 1.05) * (v[0] - 1.05); };
    const auto r = st::math::nelder_mead(f, {1.0});
    REQUIRE(r.converged);
    REQUIRE(r.x[0] == Approx(1.05).margin(1e-4));
    const auto g = [](const std::vector<double>& v) { return std::sqrt(v[0]) - v[0]; };
    REQUIRE_NOTHROW((void)st::math::nelder_mead([&](const auto& v) { return g(v) * g(v); }, {0.01}));
}

TEST_CASE("linalg: ridge", "[math][linalg]") {
    Eigen::MatrixXd X(8, 3);
    X.col(0).setOnes();
    X.col(1) << 1, 2, 3, 4, 5, 6, 7, 8;
    X.col(2) << 2, 1, 4, 3, 6, 5, 9, 7;
    const Eigen::VectorXd y = (Eigen::VectorXd(8) << 1.2, 2.9, 2.1, 4.4, 4.2, 6.6, 5.1, 8.3).finished();
    const auto r = st::math::fit_ridge(X, y, 2.5);
    REQUIRE(r.has_value());
    check_rel((*r)(0), 0.7969493980266131, 1e-8);
    check_rel((*r)(1), 1.15549923, 1e-7);
    check_rel((*r)(2), -0.35604236, 1e-7);
    REQUIRE_FALSE(st::math::fit_ridge(Eigen::MatrixXd(0, 2), Eigen::VectorXd(0), 1.0).has_value());
    REQUIRE_FALSE(st::math::fit_ridge(X, y, -1.0).has_value());
}

TEST_CASE("timeseries: autocorrelation is independent of units", "[math][timeseries]") {
    std::vector<double> z{1.0}, tiny;
    for (int i = 1; i < 60; ++i) z.push_back(0.7 * z.back() + std::sin(2.3 * i));
    for (double v : z) tiny.push_back(v * 1e-10);
    const auto a = st::math::autocorrelation(z, 5);
    const auto b = st::math::autocorrelation(tiny, 5);
    for (size_t k = 0; k < a.size(); ++k) REQUIRE(b[k] == Approx(a[k]));
    REQUIRE(st::math::fit_ar(tiny, 1, 0, 95.0, true).has_value());
    REQUIRE(std::isnan(st::math::autocorrelation(std::vector<double>(20, 0.1), 3)[1]));
    REQUIRE_FALSE(st::math::fit_ar(std::vector<double>(20, 0.1), 1, 0, 95.0, true).has_value());
}

TEST_CASE("optimize: derivative steps for parameters at or near zero", "[math][optimize]") {
    const Eigen::VectorXd x = Eigen::VectorXd::LinSpaced(10, 1.0, 10.0);
    const Eigen::VectorXd y =
        (Eigen::VectorXd(10) << 8.1, 6.0, 4.2, 3.3, 2.2, 1.7, 1.4, 0.9, 0.8, 0.5).finished();
    // The rate b is measured in units of 1 / scale; it starts at, near or far from 0.
    for (double scale : {1e-12, 1.0, 1e12}) {
        const auto model = [&](const Eigen::VectorXd& p) -> Eigen::VectorXd {
            return (p(0) * (p(1) / scale * x.array()).exp()).matrix() - y;
        };
        for (double start : {0.0, 1e-300, 1e-24, 1e-12, -1e-12}) {
            CAPTURE(scale, start);
            const auto r = st::math::levenberg_marquardt(model, Eigen::Vector2d(4.0, start * scale));
            REQUIRE(r.rank == 2);
            REQUIRE(r.converged);
            check_rel(r.x[0], 11.01987549484851, 1e-6);           // scipy curve_fit
            check_rel(r.x[1] / scale, -0.3094400276814808, 1e-6);
            const double se = std::sqrt(r.fval / 8.0 * r.cov_unscaled(1, 1)) / scale;
            check_rel(se, 0.0060033035101492585, 1e-5);
        }
    }

    // The estimate itself is (almost) zero: a straight line through data with slope 0, 1e-12.
    const Eigen::VectorXd noise = (Eigen::VectorXd(10) << 1, -1, -1, 1, 0, 0, 1, -1, -1, 1).finished();
    for (double slope : {0.0, 1e-12}) {
        for (double start : {0.0, 1e-12, 0.5}) {
            CAPTURE(slope, start);
            // noise is orthogonal to 1 and x, so the least-squares slope is exactly `slope`.
            const auto line = [&](const Eigen::VectorXd& p) -> Eigen::VectorXd {
                return p(0) * Eigen::VectorXd::Ones(10) + p(1) * x -
                       (3.0 * Eigen::VectorXd::Ones(10) + slope * x + noise);
            };
            const auto r = st::math::levenberg_marquardt(line, Eigen::Vector2d(1.0, start));
            REQUIRE(r.rank == 2);
            REQUIRE(r.converged);
            REQUIRE(r.x[1] == Approx(slope).margin(1e-7));
            check_rel(r.cov_unscaled(1, 1), 1.0 / 82.5, 1e-6);  // 1 / Sxx
        }
    }

    // No effect near 0 at any step: still reported as not identifiable.
    const auto inert = [&](const Eigen::VectorXd& p) -> Eigen::VectorXd {
        return p(0) * x + 0.0 * p(1) * x - y;
    };
    for (double start : {0.0, 1e-12, 1e12}) {
        const auto r = st::math::levenberg_marquardt(inert, Eigen::Vector2d(1.0, start));
        REQUIRE(r.rank == 1);
        REQUIRE_FALSE(r.converged);
    }
}

namespace {
double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
}  // namespace

TEST_CASE("distributions: discrete quantiles with extreme parameters are exact and fast", "[math][distributions]") {
    using st::math::DistKind;
    const std::vector<double> ps{1e-10, 0.01, 0.3, 0.5, 0.9, 0.999999};
    struct Row { DistKind kind; std::vector<double> params; std::vector<double> want; };
    const std::vector<Row> rows{
        // scipy.stats ppf (geom shifted to start at 0), each confirmed with 40-digit sums (mpmath).
        // SciPy's Poisson(1e9) CDF is wrong in the far tail: it gives ...319 for the last value.
        {DistKind::Poisson, {1e6}, {993645, 997674, 999475, 1000000, 1001282, 1004757}},
        {DistKind::Poisson, {1e9}, {999798843, 999926435, 999983417, 1000000000, 1000040526, 1000150320}},
        {DistKind::Poisson, {1e-9}, {0, 0, 0, 0, 0, 0}},
        {DistKind::Geometric, {1e-9}, {0, 10050335, 356674943, 693147180, 2302585091, 13815510551}},
        {DistKind::Geometric, {0.999}, {0, 0, 0, 0, 0, 1}},
        {DistKind::Binomial, {1e9, 0.3}, {299907818, 299966288, 299992401, 300000000, 300018571, 300068885}},
        {DistKind::Binomial, {1e9, 1e-8}, {0, 3, 8, 10, 14, 28}},
        {DistKind::NegativeBinomial, {5, 1e-6}, {26163, 1279103, 3633605, 4670904, 7993583, 23431509}},
        {DistKind::NegativeBinomial, {1e6, 0.5}, {991023, 996712, 999258, 999999, 1001813, 1006733}}};
    const auto t0 = std::chrono::steady_clock::now();
    for (const auto& row : rows) {
        for (size_t i = 0; i < ps.size(); ++i) {
            CAPTURE(static_cast<int>(row.kind), row.params[0], ps[i]);
            const double got = st::math::dist_quantile(row.kind, ps[i], row.params);
            // CDF(13815510550) is 3e-17 below 0.999999, less than the rounding of p itself.
            const bool tie = row.want[i] == 13815510551.0 && got == 13815510550.0;
            REQUIRE((got == row.want[i] || tie));
        }
    }
    REQUIRE(st::math::dist_quantile(DistKind::Geometric, 0.99999, {1e-9}) == 11512925459.0);  // mpmath
    // Beyond the integers a double can hold: finite and close, or NaN, but never a hang.
    for (double mean : {1e12, 1e15, 1e18, 1e100, 1e300}) {
        for (double p : ps) {
            const double pois = st::math::dist_quantile(DistKind::Poisson, p, {mean});
            const double geom = st::math::dist_quantile(DistKind::Geometric, p, {1.0 / mean});
            CAPTURE(mean, p, pois, geom);
            REQUIRE((std::isnan(pois) || std::abs(pois / mean - 1.0) < 1e-4));
            REQUIRE((std::isnan(geom) || p < 1e-9 || std::abs(geom / (-std::log1p(-p) * mean) - 1.0) < 1e-6));
        }
    }
    REQUIRE(seconds_since(t0) < 5.0);
}

TEST_CASE("gof: Fisher exact test with large counts is accurate and fast", "[math][gof]") {
    const auto t0 = std::chrono::steady_clock::now();
    const auto near_null = st::math::fisher_exact_2x2(20000000, 20001000, 20003000, 19998000);
    REQUIRE(near_null.p_value == Approx(0.5024827655453976).epsilon(1e-6));  // scipy.stats.fisher_exact
    REQUIRE(near_null.p_left == Approx(0.2512413827726988).epsilon(1e-6));
    REQUIRE(near_null.p_right == Approx(0.7489010798559856).epsilon(1e-6));
    REQUIRE(st::math::fisher_exact_2x2(10010000, 9990000, 9990000, 10010000).p_value ==
            Approx(2.5448258889766064e-10).epsilon(1e-6));
    REQUIRE(st::math::fisher_exact_2x2(5, 20000000, 30, 20000000).p_value ==
            Approx(2.236135064487569e-05).epsilon(1e-6));
    REQUIRE(st::math::fisher_exact_2x2(20000000, 0, 0, 20000000).p_value == 0.0);
    REQUIRE(seconds_since(t0) < 3.0);

    // Exact rational arithmetic.
    const auto a = st::math::fisher_exact_2x2(812, 688, 688, 812);
    check_rel(a.p_value, 6.998884398195653e-06, 1e-11);
    check_rel(a.p_left, 0.9999975247589593, 1e-11);
    check_rel(a.p_right, 3.4994421990978266e-06, 1e-11);
    check_rel(st::math::fisher_exact_2x2(700, 300, 300, 700).p_value, 3.5207855214947933e-73, 1e-10);
    const auto small = st::math::fisher_exact_2x2(2, 3, 4, 1);
    check_rel(small.p_value, 0.5238095238095238);
    check_rel(small.p_left, 0.2619047619047619);
    check_rel(small.p_right, 0.9761904761904762);
    REQUIRE(st::math::fisher_exact_2x2(0, 0, 0, 0).p_value == 1.0);
    REQUIRE(st::math::fisher_exact_2x2(0, 5, 0, 7).p_value == 1.0);
}
