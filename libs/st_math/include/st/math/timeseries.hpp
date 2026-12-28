#pragma once
// =============================================================================
//  st/math/timeseries.hpp — ACF, PACF, CCF, FFT, smoothing, decomposition, AR
// =============================================================================

#include "st/core/types.hpp"
#include "st/math/nonparametric.hpp"

#include <cstddef>
#include <vector>

namespace st::math {

struct SpectrumResult {
    std::vector<double> frequencies;  // cycles per sample, in [0, 0.5]
    std::vector<double> power;        // periodogram |X[k]|^2 / n
    std::vector<double> amplitude;    // one-sided amplitude spectrum
};

struct SesResult {
    std::vector<double> fitted;
    std::vector<double> residuals;
    double level{0.0};
    double alpha{0.0};
    double sse{0.0};
    double mse{0.0};
    double rmse{0.0};
};

struct HoltWintersResult {
    std::vector<double> fitted;
    std::vector<double> residuals;
    std::vector<double> level;
    std::vector<double> trend;
    std::vector<double> seasonal;
    std::vector<double> final_seasonal;  // length season_len
    std::vector<double> forecasts;       // length horizon
    double alpha{0.2};
    double beta{0.1};
    double gamma{0.1};
    bool multiplicative{false};
    double sse{0.0};
    double mse{0.0};
    double rmse{0.0};
    double mae{0.0};
};

struct SeasonalDecomposeResult {
    std::vector<double> observed;
    std::vector<double> trend;
    std::vector<double> seasonal;
    std::vector<double> residual;
    std::vector<double> seasonal_indices;  // length season_len
    int season_len{0};
    bool multiplicative{false};
};

struct ArFitResult {
    int p{0};
    double intercept{0.0};
    double mean{0.0};
    std::vector<double> phi;         // phi_1 .. phi_p
    std::vector<double> std_error;   // SE of phi_1 .. phi_p
    double sigma2{0.0};              // innovation variance
    std::vector<double> fitted;      // length n (leading p entries are NaN)
    std::vector<double> residuals;   // length n (leading p entries are NaN)
    std::vector<double> forecasts;   // length horizon
    std::vector<double> forecast_lower;
    std::vector<double> forecast_upper;
    double aic{0.0};
    double bic{0.0};
    double log_likelihood{0.0};
    bool used_yule_walker{true};
};

// Sample autocorrelation function (ACF) for lags 0..max_lag (divisor n).
// Output has size max_lag + 1 (clamped to available series length), acf[0] = 1.
[[nodiscard]] std::vector<double> autocorrelation(const std::vector<double>& x, int max_lag);

// Partial autocorrelation function (PACF) via Durbin-Levinson recursion.
// Input is ACF with acf[0] = 1. Output has same size with pacf[0] = 1.
[[nodiscard]] std::vector<double> partial_autocorrelation(const std::vector<double>& acf);

// Sample cross-correlation function (CCF) for lags -max_lag..+max_lag.
// Entry at index (max_lag + k) is corr(x[t + k], y[t]).
[[nodiscard]] std::vector<double> cross_correlation(const std::vector<double>& x,
                                                    const std::vector<double>& y,
                                                    int max_lag);

// Ljung-Box Q portmanteau test for residual autocorrelation up to max_lag.
// fit_df reduces degrees of freedom for previously fitted ARMA parameters.
[[nodiscard]] TestResult ljung_box_q(const std::vector<double>& acf,
                                     size_t n,
                                     int max_lag,
                                     int fit_df = 0);

// Power spectrum (periodogram) via iterative radix-2 FFT (Bluestein FFT for non-power-of-2 n).
[[nodiscard]] SpectrumResult fft_power_spectrum(const std::vector<double>& x);

// Trailing simple moving average of window length span (leading span-1 values are NaN).
[[nodiscard]] std::vector<double> simple_moving_average(const std::vector<double>& x, int span);

// Simple exponential smoothing. If alpha <= 0, optimizes alpha in [0.01, 0.99] by SSE.
[[nodiscard]] SesResult simple_exp_smoothing(const std::vector<double>& x, double alpha = 0.0);

// Holt-Winters triple exponential smoothing (additive or multiplicative).
[[nodiscard]] HoltWintersResult holt_winters(const std::vector<double>& x,
                                             int season_len,
                                             double alpha = 0.2,
                                             double beta = 0.1,
                                             double gamma = 0.1,
                                             bool multiplicative = false,
                                             int horizon = 0);

// Classical seasonal decomposition using centered moving average.
[[nodiscard]] SeasonalDecomposeResult seasonal_decompose(const std::vector<double>& x,
                                                         int season_len,
                                                         bool multiplicative = false);

// Differencing: applies lag `lag` differencing `order` times, where
// lag = (seasonal_period > 0 ? seasonal_period : 1).
[[nodiscard]] std::vector<double> difference(const std::vector<double>& x,
                                             int order = 1,
                                             int seasonal_period = 0);

// Fit AR(p) model via Yule-Walker (default) or OLS, with forecasts and prediction intervals.
[[nodiscard]] st::core::Result<ArFitResult> fit_ar(const std::vector<double>& x,
                                                   int p,
                                                   int horizon = 10,
                                                   double conf_level = 0.95,
                                                   bool use_yule_walker = true);

}  // namespace st::math
