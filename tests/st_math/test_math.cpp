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
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <set>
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
