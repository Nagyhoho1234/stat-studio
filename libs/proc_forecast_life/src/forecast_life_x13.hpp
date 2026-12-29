#pragma once
// =============================================================================
//  forecast_life_x13.hpp — regARIMA, X-11 and SEATS steps of X-13ARIMA-SEATS
//
//  Written from the specification and from the Fortran source of the X-13ARIMA-SEATS
//  program of the U.S. Census Bureau (CRAN package x13binary 1.1.61.2, tools/x13as_html).
//  Its statement: a work of the U.S. Government, not subject to copyright in the United
//  States; royalty-free licence elsewhere. The routine names given in the comments are
//  the names of the files of that source.
// =============================================================================

#include "forecast_life_common.hpp"

#include <array>
#include <optional>
#include <string>
#include <vector>

namespace st::proc::fl_detail::x13 {

// ---- Series and calendar ----------------------------------------------------

struct Series {
    std::vector<double> y;
    int sp{12};           // 12 = monthly, 4 = quarterly
    int year{1900};
    int period{1};        // 1..sp, period of the first value

    [[nodiscard]] int n() const { return static_cast<int>(y.size()); }
    [[nodiscard]] int year_of(int t) const;     // t may lie outside the series
    [[nodiscard]] int period_of(int t) const;   // 1..sp
    [[nodiscard]] std::string label(int t) const;       // 1974.Mar or 1974.1
    [[nodiscard]] std::string short_label(int t) const; // 3/74 or Q1/74
};

// Days from 1 March 0000 of the Gregorian calendar; 0 = Sunday for weekday().
[[nodiscard]] long long day_number(int year, int month, int day);
[[nodiscard]] int weekday(int year, int month, int day);
[[nodiscard]] long long easter_day(int year);
// Share of the `window` days before Easter (0 = Easter Sunday itself) that fall in the period.
[[nodiscard]] double easter_share(int year, int period, int sp, int window);

// ---- regARIMA ----------------------------------------------------------------

enum class Transform { None, Log, SquareRoot, Inverse, Logistic };

enum class RegKind { Constant, LeapYear, Weekday, TradingDay, Easter, AO, LS, TC };

struct Regressor {
    RegKind kind{RegKind::Constant};
    int arg{0};             // weekday 1..6, Easter window, position of an outlier
    bool automatic{false};  // found by the outlier detection
};

struct Order {
    int p{0}, d{0}, q{0}, sp{0}, sd{0}, sq{0};
    bool operator==(const Order&) const = default;
    [[nodiscard]] int n_arma() const { return p + q + sp + sq; }
    [[nodiscard]] std::string label() const;  // (0 1 1)(0 1 1)
};

struct Model {
    Transform transform{Transform::None};
    bool leap_prior{false};  // log transform with trading days: the leap-year effect is divided out beforehand
    Order order;
    std::vector<double> arma;  // phi, PHI, theta, THETA with (1 - theta B)
    std::vector<Regressor> regs;

    // Filled by estimate()
    int seasonal_period{12};
    std::vector<double> beta, beta_se, arma_se;
    Eigen::MatrixXd beta_cov;
    bool converged{false};
    double var{kNaN};      // residual sum of squares over the number of differenced values
    double log_lik{kNaN};  // of the transformed series
    double aic{kNaN}, aicc{kNaN}, bic{kNaN}, hq{kNaN}, bic2{kNaN};
    int n_diff{0};         // number of differenced values
    int n_param{0};        // coefficients and the innovation variance
    std::vector<double> resid;  // residuals of the program, one per differenced value

    [[nodiscard]] bool has(RegKind k) const;
    [[nodiscard]] double t_of(RegKind k) const;  // of the first regressor of the kind; NaN when absent
};

enum class TradingDayChoice { Automatic, OneCoefficient, SixCoefficients, None };
enum class EasterChoice { Automatic, Window, None };

struct RegArimaOptions {
    std::optional<Transform> transform;       // empty = automatic
    TradingDayChoice trading_day{TradingDayChoice::Automatic};
    EasterChoice easter{EasterChoice::Automatic};
    int easter_window{1};
    bool detect_outliers{true};
    bool ao{true}, ls{true}, tc{false};
    std::optional<double> critical_value;     // empty = automatic
    std::optional<Order> order;               // empty = automatic
    bool order_constant{false};
    bool seasonal_adjustment{true};
};

struct RegArimaResult {
    Model model;
    double aicc_none{kNaN}, aicc_log{kNaN};   // of the automatic transformation test
    double critical_value{kNaN};              // used for the final model
    double ljung_box{kNaN}, ljung_box_p{kNaN};
    int ljung_box_df{0};
    std::vector<std::pair<Order, double>> best_five;  // with the criterion BIC2
    std::vector<std::string> notes;
};

[[nodiscard]] st::core::Result<RegArimaResult> fit_regarima(const Series& s, const RegArimaOptions& opt,
                                                            const st::core::JobContext& job);

// Exact maximum likelihood estimates for the regressors, orders and transformation in m.
[[nodiscard]] st::core::Result<void> estimate(const Series& s, Model& m);

// Value of a regressor at t, which may lie outside the series.
[[nodiscard]] double regressor_value(const Series& s, const Regressor& r, int t);
[[nodiscard]] double leap_year_factor(const Series& s, int t);  // 28/28.25, 29/28.25 or 1; quarters likewise
[[nodiscard]] double transformed(Transform f, double y);
[[nodiscard]] double back_transformed(Transform f, double z);

// Critical value of the outlier detection for n observations (setcv).
[[nodiscard]] double outlier_critical_value(int n, double alpha = 0.05);

// The series and the regression effects on the original scale, for t = -n_back .. n + n_ahead - 1.
struct Extension {
    int n_back{0}, n_ahead{0};
    std::vector<double> z;         // transformed series with forecasts, regression effects included
    std::vector<double> linear;    // transformed series without any regression effect except the constant
    std::vector<double> z_se;      // standard error of the forecasts, 0 inside the series
    std::vector<double> calendar, easter, ao, ls, tc;  // effects on the transformed scale
    std::vector<double> prior;     // leap-year factor divided out before the transformation
};
[[nodiscard]] Extension extend(const Series& s, const Model& m, int n_back, int n_ahead);

// ---- Polynomials ---------------------------------------------------------------

using Poly = std::vector<double>;  // coefficients of 1, B, B^2, ...
[[nodiscard]] Poly multiply(const Poly& a, const Poly& b);
[[nodiscard]] Poly ar_poly(const Model& m);     // without the differencing
[[nodiscard]] Poly ma_poly(const Model& m);
[[nodiscard]] Poly diff_poly(const Order& o, int sp);

// ---- X-11 ------------------------------------------------------------------------

enum class X11Mode { Multiplicative, Additive };

struct X11Input {
    std::vector<double> y;          // series without outlier and calendar effects, with forecasts and backcasts
    int first{0};                   // position of the first observed value
    int last{0};                    // position of the last observed value
    int sp{12};
    int first_period{1};            // period of y[0]
    X11Mode mode{X11Mode::Multiplicative};
    int henderson{0};               // 0 = automatic
    int seasonal_filter{0};         // 0 = automatic, otherwise 1 (3x1), 3, 5, 9, 15 or 99 (stable)
    double sigma_lower{1.5}, sigma_upper{2.5};
};

struct X11Tests {
    double f_stable{kNaN}, p_stable{kNaN};      // table D8, stable seasonality
    double f_moving{kNaN}, p_moving{kNaN};
    double kruskal_wallis{kNaN}, p_kw{kNaN};
    double f_b1{kNaN}, p_b1{kNaN};              // before the first step
    double m7{kNaN};
    int combined{-1};                           // 0 present, 1 probably not present, 2 not present
};

struct X11Result {
    std::vector<double> seasonal;   // D10, of all of y
    std::vector<double> adjusted;   // y without the seasonal component
    std::vector<double> trend;      // D12
    std::vector<double> irregular;
    std::vector<double> weights;    // C17, of the irregular values
    std::vector<double> si;         // D8, unmodified
    int henderson{0};
    double ic_ratio{kNaN};          // of table D12, before scaling to months
    double msr{kNaN};               // moving seasonality ratio of table D9A
    std::string seasonal_filter;
    bool filter_3x5{false};
    X11Tests tests;
};

[[nodiscard]] st::core::Result<X11Result> run_x11(const X11Input& in, const st::core::JobContext& job);

// Series on the scale of the original data that the monitoring statistics need (observed span only).
struct QualityInput {
    std::vector<double> original;       // A1
    std::vector<double> adjusted;       // D11
    std::vector<double> trend;          // D12 without level shifts
    std::vector<double> irregular;      // D13 without outliers
    std::vector<double> seasonal;       // D10
    std::vector<double> calendar;       // trading day and holiday factors, empty when there are none
    std::vector<double> prior;          // AO, LS and TC factors, empty when there are none
    std::vector<double> level;          // LS factors, empty when there are none
    std::vector<double> additive;       // AO and TC factors, empty when there are none
    std::vector<double> weights;
    int sp{12};
    X11Mode mode{X11Mode::Multiplicative};
};

struct Quality {
    std::array<double, 11> m{};    // NaN when not computed
    double q{kNaN}, q_without_m2{kNaN};
    int n_failed{0};
    int mcd{0};
    double ic_ratio{kNaN};
    std::vector<double> i_bar, c_bar, s_bar;    // average absolute changes over spans 1..sp
};
[[nodiscard]] Quality quality_statistics(const QualityInput& in, const X11Result& x11);

// ---- SEATS --------------------------------------------------------------------------

struct Component {
    Poly ar;              // non-stationary and stationary roots
    Poly ma;
    double variance{0.0}; // of the innovations, in units of the innovation variance of the series
};

struct SeatsResult {
    Component trend, seasonal, transitory, adjusted;
    double irregular_variance{0.0};
    double trend_noise{0.0}, seasonal_noise{0.0}, transitory_noise{0.0};  // minima of the spectra
    std::vector<double> trend_est, seasonal_est, irregular_est;  // of the transformed series
    std::vector<double> transitory_est;                          // not part of irregular_est
    std::vector<std::string> notes;
};

// Canonical decomposition of the model and estimates of the components for the observed values.
// NotImplemented when the model has no admissible decomposition.
[[nodiscard]] st::core::Result<SeatsResult> run_seats(const Series& s, const Model& m);

// Decomposition of an automatically selected model. If it has no admissible decomposition, it is
// replaced step by step with the rules of the Census program until a model has one.
struct SeatsChoice {
    SeatsResult result;
    Model model;                   // the one decomposed; a replacement is a model of the series without regression effects
    double first_irregular{0.0};   // of the selected model; negative: inadmissible, minus infinity: orders beyond (3 2 3)(1 1 1)
    std::vector<Order> tried;      // replaced models, the selected one first; empty when it was admissible
};
[[nodiscard]] st::core::Result<SeatsChoice> run_seats_automatic(const Series& s, const Model& m, const st::core::JobContext& job);

// ---- Diagnostics -----------------------------------------------------------------------

// QS statistic for seasonality: positive autocorrelation at the first two seasonal lags of the
// series after n_diff (1 or 2) differences. NaN when it cannot be computed.
[[nodiscard]] double qs_statistic(std::vector<double> x, int sp, int n_diff);

}  // namespace st::proc::fl_detail::x13
