#pragma once
// =============================================================================
//  forecast_life_arima.hpp — seasonal ARIMA by exact maximum likelihood
// =============================================================================

#include "forecast_life_common.hpp"

#include <string>
#include <vector>

namespace st::proc::fl_detail {

// (1 - phi B ..)(1 - PHI B^s ..) [(1-B)^d (1-B^s)^D y - mean] = (1 - theta B ..)(1 - THETA B^s ..) a
struct ArimaOrder {
    int p{0}, d{0}, q{0};
    int sp{0}, sd{0}, sq{0};
    int season{1};
    bool constant{false};

    [[nodiscard]] int n_arma() const { return p + q + sp + sq; }
    [[nodiscard]] int n_coef() const { return n_arma() + (constant ? 1 : 0); }
    [[nodiscard]] int n_lost() const { return d + season * sd; }  // values used up by differencing
    [[nodiscard]] std::string label() const;
};

struct ArimaFit {
    ArimaOrder order;
    std::vector<double> coef;       // phi, PHI, theta, THETA (moving average terms are subtracted)
    std::vector<double> std_error;  // NaN when not available
    double mean{0.0}, mean_se{kNaN};
    double constant{0.0};           // mean * (1 - sum phi)(1 - sum PHI)
    double sigma2_ml{kNaN};
    double sigma2{kNaN};            // residual sum of squares over n_used - n_coef
    double log_lik{kNaN};
    double aic{kNaN}, aicc{kNaN}, bic{kNaN};
    int n_used{0};
    int iterations{0};
    bool converged{false};
    bool at_boundary{false};        // a root lies practically on the unit circle
};

struct ArimaForecast {
    std::vector<double> fitted;    // one-step-ahead predictions, NaN for the first n_lost values
    std::vector<double> forecast;
    std::vector<double> std_error;
};

// Maximises the exact Gaussian likelihood of the differenced series. Stationarity and
// invertibility hold by construction. `thorough` tries several starting points.
[[nodiscard]] st::core::Result<ArimaFit> fit_arima(const std::vector<double>& y, const ArimaOrder& order,
                                                   const st::core::JobContext& job, bool thorough = true,
                                                   bool std_errors = true);

// Runs a fitted model over y (which may be longer than the estimation period) and forecasts from its end.
[[nodiscard]] ArimaForecast forecast_arima(const ArimaFit& fit, const std::vector<double>& y, int horizon);

struct ArimaLimits {
    int max_p{2}, max_q{2}, max_sp{1}, max_sq{1};
    int season{1};                  // 1 = no seasonal terms
    std::string criterion{"aic"};   // aic, aicc or bic
};

struct ArimaCandidate {
    ArimaOrder order;
    double log_lik{kNaN}, aic{kNaN}, aicc{kNaN}, bic{kNaN};
};

struct ArimaSelection {
    ArimaOrder best;
    std::vector<ArimaCandidate> candidates;  // best first
    int n_failed{0};                         // not fitted, or with a root on the unit circle
    std::string differencing_note;
};

// Chooses the differencing (KPSS test, strength of the seasonal pattern), then compares every
// combination of orders within the limits.
[[nodiscard]] st::core::Result<ArimaSelection> select_arima(const std::vector<double>& y, const ArimaLimits& limits,
                                                            const st::core::JobContext& job);

}  // namespace st::proc::fl_detail
