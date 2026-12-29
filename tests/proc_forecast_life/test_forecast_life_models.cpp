// ARIMA models, residual tests, and Weibull methods, groups and goodness of fit, compared with
// statsmodels 0.14 (SARIMAX), SciPy 1.16 and the examples printed in the documentation ("spec").
#include "st/proc/forecast_life.hpp"
#include "st/core/job.hpp"
#include "st/engine/registry.hpp"
#include "st/model/datasheet.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <string>
#include <vector>

using Catch::Approx;
using namespace st::engine;
using namespace st::model;
using nlohmann::json;

namespace {

const double kNaN = std::nan("");

st::core::Result<ProcedureOutput> try_run(const std::string& id, const DataBook& db, const std::map<std::string, std::string>& inputs,
                                          const json& options = json::object(), bool cancel = false) {
    static const auto reg = [] {
        ProcedureRegistry r;
        st::proc::register_forecast_life_procedures(r);
        return r;
    }();
    ProcedureRequest req;
    for (const auto& [k, v] : inputs) req.inputs[k] = v;
    req.options = options;
    st::core::JobContext job;
    if (cancel) job.request_cancel();
    const auto proc = reg.find(id);
    REQUIRE(proc != nullptr);
    return execute_procedure(*proc, db, req, job);
}

ProcedureOutput run(const std::string& id, const DataBook& db, const std::map<std::string, std::string>& inputs,
                    const json& options = json::object()) {
    auto res = try_run(id, db, inputs, options);
    INFO(id << " " << options.dump() << ": " << (res ? std::string("ok") : res.error().message));
    REQUIRE(res.has_value());
    return std::move(*res);
}

DataBook book(const std::vector<std::pair<std::string, std::vector<double>>>& cols) {
    DataBook db;
    for (const auto& [name, v] : cols) db.active_sheet().add_column(Column::make_numeric(name, v));
    return db;
}

double num(const CellValue& c) {
    if (const auto* v = std::get_if<double>(&c)) return *v;
    if (const auto* i = std::get_if<int64_t>(&c)) return static_cast<double>(*i);
    return kNaN;
}

// Cell in the row whose first cell (or second, with a group column) is `name`
double cell(const ProcedureOutput& out, const std::string& table, const std::string& name, const std::string& header) {
    const auto* t = out.find_table(table);
    INFO(table << " / " << name << " / " << header);
    REQUIRE(t != nullptr);
    const auto h = std::find(t->headers.begin(), t->headers.end(), header);
    REQUIRE(h != t->headers.end());
    for (const auto& row : t->rows) {
        const auto* s = std::get_if<std::string>(&row[0]);
        if (s && *s == name) return num(row[static_cast<size_t>(h - t->headers.begin())]);
    }
    FAIL("row not found");
    return kNaN;
}

double cell(const ProcedureOutput& out, const std::string& table, size_t row, const std::string& header) {
    const auto* t = out.find_table(table);
    REQUIRE(t != nullptr);
    REQUIRE(row < t->rows.size());
    const auto h = std::find(t->headers.begin(), t->headers.end(), header);
    REQUIRE(h != t->headers.end());
    return num(t->rows[row][static_cast<size_t>(h - t->headers.begin())]);
}

// Monthly airline passengers 1949-1960 (Box, Jenkins and Reinsel, series G)
std::vector<double> log_airline() {
    std::vector<double> v = {
        112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118, 115, 126, 141, 135, 125, 149, 170, 170, 158, 133, 114, 140,
        145, 150, 178, 163, 172, 178, 199, 199, 184, 162, 146, 166, 171, 180, 193, 181, 183, 218, 230, 242, 209, 191, 172, 194,
        196, 196, 236, 235, 229, 243, 264, 272, 237, 211, 180, 201, 204, 188, 235, 227, 234, 264, 302, 293, 259, 229, 203, 229,
        242, 233, 267, 269, 270, 315, 364, 347, 312, 274, 237, 278, 284, 277, 317, 313, 318, 374, 413, 405, 355, 306, 271, 306,
        315, 301, 356, 348, 355, 422, 465, 467, 404, 347, 305, 336, 340, 318, 362, 348, 363, 435, 491, 505, 404, 359, 310, 337,
        360, 342, 406, 396, 420, 472, 548, 559, 463, 407, 362, 405, 417, 391, 419, 461, 472, 535, 622, 606, 508, 461, 390, 432};
    for (double& x : v) x = std::log(x);
    return v;
}

const std::vector<double> kArma11 = {
    48.94, 43.59, 46.3,  48.1,  52.24, 47.1,  51.19, 52.42, 48.64, 49.32, 55.06, 56.58, 55.11, 53.54, 55.5,  52.06, 51.33, 48.46, 49.97, 49.73,
    58.23, 51.85, 55.34, 56.18, 52.18, 55.26, 45.75, 49.92, 52.4,  43.46, 44.82, 50.93, 48.62, 46.04, 47.43, 47.02, 50.74, 51.01, 49.32, 47.87,
    49.14, 53.44, 51.86, 52.8,  50.74, 46.83, 47.2,  50.84, 50.12, 47.25, 44.3,  48.29, 47.65, 47.71, 47.83, 49.73, 50.35, 52.78, 53.58, 55.39};
const std::vector<double> kArima211 = {
    18.84, 18.85, 19.21, 20.99, 22.7,  23.2,  23.33, 25.13, 27.34, 28.69, 29.15, 27.52, 25.06, 25.44, 27.79, 29.68, 30.76, 30.45, 30.09, 29.23,
    28.95, 28.5,  27.87, 28.05, 28.19, 28.72, 29.66, 30.51, 32.12, 31.73, 28.86, 27.52, 28.9,  32.38, 35.27, 36.8,  36.15, 35.76, 36.74, 36.56,
    34.86, 33.59, 33.71, 31.32, 28.98, 28.79, 29.31, 29.82, 30.49, 29.84, 29.32, 29.18, 28.21, 27.6,  29.16, 29.26, 26.6,  22.93, 23.21, 24.99};
const std::vector<double> kSeasonal4 = {
    10.69, 10.3,  11.53, 11.76, 9.96, 8.96, 11.29, 11.16, 11.2,  10.05, 9.68, 10.52, 12.0,  10.97, 9.4,  9.81,
    10.08, 10.26, 10.93, 12.53, 11.55, 10.35, 10.48, 10.98, 10.29, 10.17, 10.32, 9.49, 10.48, 9.92, 9.2,  10.21,
    9.91,  11.72, 11.06, 10.73, 9.64, 10.04, 11.01, 9.93,  10.63, 8.44,  9.97,  10.78, 10.87, 9.94, 11.33, 9.96,
    9.28,  9.63,  11.62, 11.04, 10.15, 10.33, 11.33, 9.45, 6.92,  7.86,  8.29,  8.51,  7.38,  7.91, 9.58,  9.68};

const std::vector<double> kShock = {6700, 6950, 7820, 8790, 9120, 9660, 9820, 11310, 11690, 11850, 11880, 12140, 12200,
                                    12870, 13150, 13330, 13470, 14040, 14300, 17520, 17540, 17890, 18450, 18960, 18980, 19410,
                                    20100, 20100, 20150, 20320, 20900, 22700, 23490, 26510, 27410, 27490, 27890, 28100};
std::vector<double> shock_censored() {
    std::vector<double> c(kShock.size(), 1.0);
    for (int i : {0, 4, 12, 14, 18, 19, 26, 30, 31, 33, 35}) c[static_cast<size_t>(i)] = 0.0;
    return c;
}

struct ArimaCase {
    std::vector<double> y;
    json options;
    std::vector<std::pair<std::string, std::pair<double, double>>> coef;  // estimate and standard error, statsmodels sign for MA
    double sigma2, log_lik;                                               // NaN: not compared
    std::vector<double> forecast, se;                                     // 1, 2 and 14 steps ahead
    int n_used, n_coef;
    double t_quantile;                                                    // SciPy t.ppf(0.975, n_used - n_coef)
};

}  // namespace

TEST_CASE("ARIMA estimates, standard errors and forecasts match SARIMAX", "[proc_forecast_life][arima]") {
    const std::vector<ArimaCase> cases = {
        {log_airline(), {{"ArimaD", 1}, {"ArimaQ", 1}, {"SeasonalD", 1}, {"SeasonalQ", 1}, {"SeasonLength", 12}},
         {{"MA(1)", {-0.401823, 0.089645}}, {"SMA(1)", {-0.556937, 0.073105}}}, 0.0013481, 244.69648683,
         {6.110186, 6.053775, 6.150024}, {0.0367165, 0.042784, 0.0955001}, 131, 2, 1.9785245},
        {kArma11, {{"ArimaP", 1}, {"ArimaD", 0}, {"ArimaQ", 1}},
         {{"AR(1)", {0.688677, 0.199667}}, {"MA(1)", {-0.282508, 0.26127}}, {"Mean", {50.343327, 0.852208}}}, 8.691394, -150.1530259,
         {52.839383, 52.062304, 50.362891}, {2.948117, 3.1820182, 3.3791422}, 60, 3, 2.0024655},
        {kArima211, {{"ArimaP", 2}, {"ArimaD", 1}, {"ArimaQ", 1}},
         {{"AR(1)", {0.519723, 0.176973}}, {"AR(2)", {-0.412442, 0.146446}}, {"MA(1)", {0.457885, 0.179296}}}, 0.95129, -82.90207781,
         {25.46977, 24.984971, 24.703492}, {0.9753407, 2.1614161, 6.0315678}, 59, 3, 2.0032407},
        {kSeasonal4, {{"ArimaP", 1}, {"ArimaD", 0}, {"ArimaQ", 0}, {"SeasonalP", 1}, {"SeasonalQ", 1}, {"SeasonLength", 4}},
         {{"AR(1)", {0.523437, 0.104289}}, {"SAR(1)", {-0.194538, 0.398099}}, {"SMA(1)", {0.524518, 0.354881}}, {"Mean", {10.195071, 0.285555}}},
         0.768497, -82.86020891, {9.779183, 9.840131, 10.196751}, {0.8766394, 0.9894715, 1.10749}, 64, 4, 2.0002978},
        {kArima211, {{"ArimaP", 0}, {"ArimaD", 2}, {"ArimaQ", 2}},
         {{"MA(1)", {-0.158865, 0.085544}}, {"MA(2)", {-0.762924, 0.080736}}}, 1.140089, kNaN,
         {24.981327, 24.854264, 23.32951}, {1.0679713, 2.2379555, 9.0446301}, 58, 2, 2.0032407}};
    for (const auto& c : cases) {
        json o = c.options;
        o["Model"] = "ARIMA";
        o["Horizon"] = 14;
        const auto out = run("TSFORECAST", book({{"y", c.y}}), {{"Data", "y"}}, o);
        INFO(out.title);
        for (const auto& [name, ref] : c.coef) {
            // The documentation subtracts moving average terms, SARIMAX adds them
            const double sign = name.find("MA(") != std::string::npos ? -1.0 : 1.0;
            CHECK(cell(out, "parameters", name, "Estimate") == Approx(sign * ref.first).margin(1e-4));
            CHECK(cell(out, "parameters", name, "Std. Error") == Approx(ref.second).epsilon(2e-3));
        }
        if (!std::isnan(c.log_lik)) CHECK(out.scalars.at("log_likelihood") == Approx(c.log_lik).margin(1e-5));
        // Spec: sum of squares over n - k, and Student's t for the limits
        const double inflate = static_cast<double>(c.n_used) / (c.n_used - c.n_coef);
        CHECK(out.scalars.at("sigma2") == Approx(c.sigma2 * inflate).epsilon(1e-4));
        for (size_t i = 0; i < 3; ++i) {
            const size_t h = std::vector<size_t>{0, 1, 13}[i];
            CHECK(cell(out, "forecasts", h, "Forecast") == Approx(c.forecast[i]).epsilon(1e-4));
            const double half = 0.5 * (cell(out, "forecasts", h, "Upper PI") - cell(out, "forecasts", h, "Lower PI"));
            CHECK(half == Approx(c.t_quantile * c.se[i] * std::sqrt(inflate)).epsilon(1e-3));
        }
    }
    // -0.4018, -0.5569, sigma^2 0.001348 and log-likelihood 244.7 are also what R prints for this model
}

TEST_CASE("ARIMA special cases reduce to simpler models", "[proc_forecast_life][arima]") {
    // ARIMA(0,1,0) is the random walk
    const std::vector<double> y = {3, 5, 4, 8, 7, 9, 12, 10};
    const auto rw = run("TSFORECAST", book({{"y", y}}), {{"Data", "y"}}, {{"Model", "ARIMA"}, {"ArimaQ", 0}, {"Horizon", 4}});
    CHECK(rw.scalars.at("forecast_last") == Approx(10.0));
    CHECK(rw.scalars.at("sigma2") == Approx((4 + 1 + 16 + 1 + 4 + 9 + 4) / 7.0));
    CHECK((cell(rw, "forecasts", 3, "Upper PI") - 10.0) / (cell(rw, "forecasts", 0, "Upper PI") - 10.0) == Approx(2.0));
    // With a constant: random walk with drift
    const auto drift = run("TSFORECAST", book({{"y", y}}), {{"Data", "y"}}, {{"Model", "ARIMA"}, {"ArimaQ", 0}, {"ArimaConstant", "Yes"}, {"Horizon", 2}});
    CHECK(drift.scalars.at("forecast_last") == Approx(12.0));
    CHECK(cell(drift, "parameters", "Mean", "Estimate") == Approx(1.0));
    // ARIMA(0,0,0) with constant: sample mean
    const auto mean = run("TSFORECAST", book({{"y", y}}), {{"Data", "y"}}, {{"Model", "ARIMA"}, {"ArimaD", 0}, {"ArimaQ", 0}});
    CHECK(mean.scalars.at("forecast_last") == Approx(7.25));
}

TEST_CASE("ARIMA on differenced noise ends on the invertibility boundary and says so", "[proc_forecast_life][arima]") {
    // The SARIMAX likelihood of the irregular series is largest at 1 (documentation sign), that of
    // the slow wave sin(12.9898 i) = sin(0.4234 i) at -1
    std::vector<double> y, wave;
    for (int i = 0; i < 40; ++i) {
        y.push_back(10 + std::sin(i * i) * 3);
        wave.push_back(10 + std::sin(i * 12.9898) * 3);
    }
    const auto low = run("TSFORECAST", book({{"y", wave}}), {{"Data", "y"}}, {{"Model", "ARIMA"}, {"ArimaD", 1}, {"ArimaQ", 1}});
    CHECK(cell(low, "parameters", "MA(1)", "Estimate") >= -1.0);
    CHECK(cell(low, "parameters", "MA(1)", "Estimate") < -0.99);
    CHECK_FALSE(low.warnings.empty());
    const auto out = run("TSFORECAST", book({{"y", y}}), {{"Data", "y"}}, {{"Model", "ARIMA"}, {"ArimaD", 1}, {"ArimaQ", 1}});
    CHECK(cell(out, "parameters", "MA(1)", "Estimate") <= 1.0);
    CHECK(cell(out, "parameters", "MA(1)", "Estimate") > 0.99);
    CHECK_FALSE(out.warnings.empty());
    CHECK(std::isnan(cell(out, "parameters", "MA(1)", "Std. Error")));
    CHECK_FALSE(try_run("TSFORECAST", book({{"y", std::vector<double>(30, 5.0)}}), {{"Data", "y"}}, {{"Model", "ARIMA"}}).has_value());
    CHECK_FALSE(try_run("TSFORECAST", book({{"y", y}}), {{"Data", "y"}},
                        {{"Model", "ARIMA"}, {"SeasonLength", 20}, {"SeasonalD", 2}}).has_value());
}

TEST_CASE("ARIMA validation uses coefficients of the estimation period only", "[proc_forecast_life][arima]") {
    const auto y = log_airline();
    const json o = {{"Model", "ARIMA"}, {"SeasonalD", 1}, {"SeasonalQ", 1}, {"SeasonLength", 12}};
    json held = o;
    held["HoldOut"] = 24;
    const auto a = run("TSFORECAST", book({{"y", y}}), {{"Data", "y"}}, held);
    const auto b = run("TSFORECAST", book({{"y", {y.begin(), y.end() - 24}}}), {{"Data", "y"}}, o);
    CHECK(a.scalars.at("coef_MA(1)") == Approx(b.scalars.at("coef_MA(1)")).epsilon(1e-9));
    CHECK(a.scalars.at("rmse") == Approx(b.scalars.at("rmse")).epsilon(1e-9));
    CHECK(a.scalars.at("validation_rmse") > 0.0);
}

TEST_CASE("Automatic ARIMA selection finds the best model within its limits", "[proc_forecast_life][arima]") {
    // SARIMAX over p, q = 0..2 with d = 1, with and without constant: smallest AIC 173.8042 for (2,1,1),
    // then 175.2204 for (0,1,2)
    const auto out = run("TSFORECAST", book({{"y", kArima211}}), {{"Data", "y"}}, {{"Model", "ARIMAAuto"}, {"AutoSeasonal", false}});
    CHECK(out.title.find("ARIMA(2,1,1):") == std::string::npos);
    CHECK(out.title.find("ARIMA(2,1,1)") != std::string::npos);
    CHECK(cell(out, "selection", 0, "AIC") == Approx(173.8042).margin(1e-3));
    CHECK(cell(out, "selection", 1, "AIC") == Approx(175.2204).margin(1e-3));
    CHECK(out.scalars.at("aic") == Approx(173.8042).margin(1e-3));
    // Airline data: seasonal and ordinary differences are found, and the result is at least as good as the airline model
    const auto air = run("TSFORECAST", book({{"y", log_airline()}}), {{"Data", "y"}},
                         {{"Model", "ARIMAAuto"}, {"SeasonLength", 12}, {"MaxAR", 1}, {"MaxMA", 1}});
    CHECK(air.title.find(")12") != std::string::npos);
    const auto fixed = run("TSFORECAST", book({{"y", log_airline()}}), {{"Data", "y"}}, {{"Model", "ARIMA"}, {"SeasonalD", 1}, {"SeasonalQ", 1}, {"SeasonLength", 12}});
    CHECK(fixed.scalars.at("aic") == Approx(-2 * 244.69648683 + 6).margin(1e-4));
    CHECK(cell(air, "selection", 0, "AIC") <= fixed.scalars.at("aic") + 1e-6);
    const auto stop = try_run("TSFORECAST", book({{"y", kArima211}}), {{"Data", "y"}}, {{"Model", "ARIMAAuto"}}, true);
    REQUIRE_FALSE(stop.has_value());
    CHECK(stop.error().code == st::core::ErrorCode::Cancelled);
}

TEST_CASE("Residual tests follow the formulas of the documentation", "[proc_forecast_life][residual_tests]") {
    // Residuals of the mean model are the data minus their mean, so the tests can be done by hand.
    // y - median (5.5): - + - - + + - + + -  -> 7 runs, 5 above, 5 below; expected 1 + 50/10 = 6,
    // variance 50 * 40 / (100 * 9), z = (|7 - 6| - 0.5) / sqrt(2.2222)
    const std::vector<double> y = {1, 7, 2, 3, 9, 8, 4, 6, 10, 5};
    const auto out = run("TSFORECAST", book({{"y", y}}), {{"Data", "y"}}, {{"Model", "Mean"}});
    CHECK(cell(out, "residual_tests", "Runs above and below median", "Runs") == 7.0);
    CHECK(cell(out, "residual_tests", "Runs above and below median", "Expected Runs") == Approx(6.0));
    CHECK(out.scalars.at("runs_median_z") == Approx(0.5 / std::sqrt(20.0 / 9.0)));
    // Differences + - + + - - + + -  -> 6 runs; expected (2 * 10 - 1) / 3, variance (16 * 10 - 29) / 90
    CHECK(cell(out, "residual_tests", "Runs up and down", "Runs") == 6.0);
    CHECK(cell(out, "residual_tests", "Runs up and down", "Expected Runs") == Approx(19.0 / 3.0));
    CHECK(out.scalars.at("runs_updown_z") == 0.0);  // closer than the continuity correction
    // Spec, Golden Gate Bridge: 79 runs with 77 + 77 values give z = 0.0808469, 99 of 155 values give z = 0.670684.
    // The formulas used here, evaluated for those counts:
    CHECK((1.0 - 0.5) / std::sqrt(11858.0 * 11704.0 / (154.0 * 154.0 * 153.0)) == Approx(0.0808469).epsilon(1e-5));
    CHECK((4.0 - 0.5) / std::sqrt((16.0 * 155.0 - 29.0) / 90.0) == Approx(0.670684).epsilon(1e-5));
    // Halves 1 7 2 3 9 and 8 4 6 10 5: means 4.4 and 6.6, variances 11.8 and 5.8
    CHECK(cell(out, "residual_tests", 3, "Statistic") == Approx(-2.2 / std::sqrt(8.8 * 0.4)));
    CHECK(cell(out, "residual_tests", 4, "Statistic") == Approx(11.8 / 5.8));
    // A trend left in the residuals is detected
    std::vector<double> trend;
    for (int i = 0; i < 40; ++i) trend.push_back(i + (i % 3));
    CHECK(run("TSFORECAST", book({{"y", trend}}), {{"Data", "y"}}, {{"Model", "Mean"}}).scalars.at("runs_median_p") < 1e-6);
}

TEST_CASE("Multiplicative Holt-Winters limits match an independent simulation", "[proc_forecast_life][TSFORECAST]") {
    std::vector<double> y;
    const std::vector<double> s = {1.1, 0.9, 1.25, 0.75};
    for (int i = 0; i < 40; ++i) y.push_back((50 + 0.5 * i) * s[static_cast<size_t>(i % 4)] * (1 + 0.03 * std::sin(i * i)));
    const auto out = run("TSFORECAST", book({{"y", y}}), {{"Data", "y"}},
                         {{"Model", "HoltWinters"}, {"Multiplicative", true}, {"Alpha", 0.4}, {"Beta", 0.2}, {"Gamma", 0.3}, {"SeasonLength", 4}, {"Horizon", 8}});
    // NumPy, one million paths
    const std::vector<std::vector<double>> ref = {{0, 72.6926, 79.7881}, {3, 49.2893, 57.9770}, {7, 48.3316, 61.6784}};
    for (const auto& r : ref) {
        const auto h = static_cast<size_t>(r[0]);
        const double width = r[2] - r[1];
        CHECK(cell(out, "forecasts", h, "Lower PI") == Approx(r[1]).margin(0.04 * width));
        CHECK(cell(out, "forecasts", h, "Upper PI") == Approx(r[2]).margin(0.04 * width));
    }
}

// ---- Weibull -----------------------------------------------------------------------------------

TEST_CASE("Weibull rank regression uses median ranks adjusted for censoring", "[proc_forecast_life][WEIBULL]") {
    // SciPy linregress of ln t on ln(-ln(1 - (j - 0.3) / (n + 0.4)))
    const auto full = run("WEIBULL", book({{"t", {16, 34, 53, 75, 93, 120}}}), {{"Time", "t"}}, {{"Method", "RankRegression"}});
    CHECK(full.scalars.at("shape") == Approx(1.43966328).epsilon(1e-7));
    CHECK(full.scalars.at("scale") == Approx(76.1095958).epsilon(1e-7));
    CHECK(full.scalars.at("r_squared") == Approx(0.99118116).epsilon(1e-7));
    const auto cens = run("WEIBULL", book({{"t", kShock}, {"c", shock_censored()}}), {{"Time", "t"}, {"Censoring", "c"}}, {{"Method", "RankRegression"}});
    CHECK(cens.scalars.at("shape") == Approx(2.75326528).epsilon(1e-7));
    CHECK(cens.scalars.at("scale") == Approx(28554.7956).epsilon(1e-7));
    CHECK(std::isnan(cell(cens, "parameters", "Shape (beta)", "Std. Error")));
}

TEST_CASE("Weibull goodness of fit", "[proc_forecast_life][WEIBULL]") {
    // Statistics and Monte Carlo p-values from scipy.stats.goodness_of_fit
    const auto g = run("WEIBULL", book({{"t", {10, 11, 12, 13, 14, 15, 17, 19, 22, 30, 45, 80}}}), {{"Time", "t"}});
    CHECK(cell(g, "goodness_of_fit", "Kolmogorov-Smirnov D", "Statistic") == Approx(0.22171336).epsilon(1e-5));
    CHECK(cell(g, "goodness_of_fit", "Cramer-von Mises W^2", "Statistic") == Approx(0.15932625).epsilon(1e-5));
    CHECK(cell(g, "goodness_of_fit", "Anderson-Darling A^2", "Statistic") == Approx(0.92579178).epsilon(1e-5));
    CHECK(cell(g, "goodness_of_fit", "Kolmogorov-Smirnov D", "p-value") == Approx(0.109).margin(0.02));
    CHECK(cell(g, "goodness_of_fit", "Cramer-von Mises W^2", "p-value") == Approx(0.0135).margin(0.006));
    CHECK(cell(g, "goodness_of_fit", "Anderson-Darling A^2", "p-value") == Approx(0.0157).margin(0.006));

    // Spec, shock absorbers: D 0.0901357, modified form 0.568059, p >= 0.10. The printed D is the
    // largest distance above the fitted curve; below it the Kaplan-Meier curve is 0.1193 away.
    const auto s = run("WEIBULL", book({{"t", kShock}, {"c", shock_censored()}}), {{"Time", "t"}, {"Censoring", "c"}});
    const double plus = cell(s, "goodness_of_fit", "Kolmogorov-Smirnov D+", "Statistic");
    CHECK(plus == Approx(0.0901357).epsilon(1e-4));
    CHECK(plus * (std::sqrt(38.0) + 0.12 + 0.11 / std::sqrt(38.0)) == Approx(0.568059).epsilon(1e-4));
    CHECK(cell(s, "goodness_of_fit", "Kolmogorov-Smirnov D", "Statistic") == Approx(0.11928).epsilon(1e-3));
    CHECK(cell(s, "goodness_of_fit", "Kolmogorov-Smirnov D", "p-value") > 0.10);
    CHECK_FALSE(try_run("WEIBULL", book({{"t", kShock}, {"c", shock_censored()}}), {{"Time", "t"}, {"Censoring", "c"}}, {{"CensorType", "TypeI"}}).has_value());
}

TEST_CASE("Weibull goodness-of-fit p-values are uniform when the model holds", "[proc_forecast_life][WEIBULL]") {
    // 60 Weibull samples stopped at a fixed time (type I)
    double sum_d = 0.0, sum_a = 0.0;
    int small = 0;
    uint64_t state = 12345;
    const auto uniform = [&] {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return (static_cast<double>(state >> 11) + 0.5) / 9007199254740992.0;
    };
    for (int rep = 0; rep < 60; ++rep) {
        std::vector<double> t, c;
        for (int i = 0; i < 25; ++i) {
            const double x = 100 * std::pow(-std::log(uniform()), 1.0 / 1.8);
            t.push_back(std::min(x, 110.0));
            c.push_back(x > 110.0 ? 1.0 : 0.0);
        }
        const auto out = run("WEIBULL", book({{"t", t}, {"c", c}}), {{"Time", "t"}, {"Censoring", "c"}}, {{"CensorType", "TypeI"}});
        sum_d += out.scalars.at("ks_p");
        sum_a += out.scalars.at("ad_p");
        small += out.scalars.at("ad_p") < 0.1;
    }
    // Mean of 60 uniform numbers: 0.5 with standard deviation 0.037
    CHECK(sum_d / 60 == Approx(0.5).margin(0.13));
    CHECK(sum_a / 60 == Approx(0.5).margin(0.13));
    CHECK(small <= 14);
}

TEST_CASE("Weibull groups are fitted separately and compared", "[proc_forecast_life][WEIBULL]") {
    DataBook db = book({{"t", {12, 19, 25, 31, 40, 44, 20, 38, 52, 61, 75, 90}}, {"c", {0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0}}});
    db.active_sheet().add_column(Column::make_text("g", {"A", "A", "A", "A", "A", "A", "B", "B", "B", "B", "B", "B"}));
    const auto out = run("WEIBULL", db, {{"Time", "t"}, {"Censoring", "c"}, {"Group", "g"}});
    const auto a = run("WEIBULL", book({{"t", {12, 19, 25, 31, 40, 44}}, {"c", {0, 0, 0, 0, 0, 1}}}), {{"Time", "t"}, {"Censoring", "c"}});
    CHECK(out.scalars.at("shape_A") == Approx(a.scalars.at("shape")));
    CHECK(out.scalars.at("scale_A") == Approx(a.scalars.at("scale")));
    CHECK(out.scalars.at("scale_B") > out.scalars.at("scale_A"));
    // SciPy: maximum likelihood with separate, common-shape and pooled parameters
    CHECK(out.scalars.at("common_shape") == Approx(2.50409938).epsilon(1e-6));
    CHECK(out.scalars.at("equal_shape_chi2") == Approx(0.05216923).epsilon(1e-5));
    CHECK(out.scalars.at("equal_shape_p") == Approx(0.81933074).epsilon(1e-5));
    CHECK(out.scalars.at("equal_scale_chi2") == Approx(4.90295795).epsilon(1e-6));
    CHECK(out.scalars.at("equal_distribution_chi2") == Approx(4.95512718).epsilon(1e-6));
    CHECK(out.scalars.at("equal_distribution_p") == Approx(0.08394751).epsilon(1e-6));
    REQUIRE(out.find_plot("reliability_plot") != nullptr);
    CHECK(out.find_plot("reliability_plot")->series.size() == 2);
    CHECK_FALSE(try_run("WEIBULL", db, {{"Time", "t"}, {"Group", "nope"}}).has_value());
}

TEST_CASE("Weibull with an estimated threshold", "[proc_forecast_life][WEIBULL]") {
    // SciPy: numerical maximisation of the three-parameter likelihood; errors from its Hessian
    const auto a = run("WEIBULL", book({{"t", {62, 70, 76, 81, 85, 88, 91, 94, 97, 100, 103, 106, 110, 115, 122, 131}}}), {{"Time", "t"}}, {{"EstimateThreshold", true}});
    CHECK(a.scalars.at("shape") == Approx(2.82928535).epsilon(1e-4));
    CHECK(a.scalars.at("scale") == Approx(52.6859246).epsilon(1e-4));
    CHECK(a.scalars.at("threshold") == Approx(48.7943396).epsilon(1e-4));
    CHECK(a.scalars.at("log_likelihood") == Approx(-68.9118266).margin(1e-6));
    CHECK(a.scalars.at("se_shape") == Approx(1.57121841).epsilon(5e-3));
    CHECK(cell(a, "parameters", "Threshold", "Std. Error") == Approx(21.482641).epsilon(5e-3));
    const auto b = run("WEIBULL", book({{"t", {108, 115, 121, 124, 130, 133, 137, 141, 146, 152, 159, 165, 174, 188, 210}}}), {{"Time", "t"}}, {{"EstimateThreshold", true}});
    CHECK(b.scalars.at("shape") == Approx(1.47339508).epsilon(1e-4));
    CHECK(b.scalars.at("threshold") == Approx(105.713575).epsilon(1e-5));
    CHECK(std::isnan(cell(b, "parameters", "Threshold", "Std. Error")));  // shape below 2
    CHECK_FALSE(b.warnings.empty());
}

TEST_CASE("Weibayes without failures gives a lower bound for the scale", "[proc_forecast_life][WEIBULL]") {
    // Spec equation 8: (sum t^b / -ln 0.05)^(1/b)
    const auto out = run("WEIBULL", book({{"t", {100, 200, 300}}, {"c", {1, 1, 1}}}), {{"Time", "t"}, {"Censoring", "c"}}, {{"FixedShape", 2}});
    CHECK(out.scalars.at("scale") == Approx(std::sqrt(140000.0 / -std::log(0.05))));
    CHECK_FALSE(out.warnings.empty());
    CHECK_FALSE(try_run("WEIBULL", book({{"t", {100, 200, 300}}, {"c", {1, 1, 1}}}), {{"Time", "t"}, {"Censoring", "c"}}).has_value());
}

// ---- Fixes that had no test of their own -------------------------------------------------------

TEST_CASE("Interval life table reproduces the documentation", "[proc_forecast_life][LIFETABLE_INT]") {
    std::vector<double> u;
    for (int i = 1; i <= 12; ++i) u.push_back(50.0 * i);
    u.push_back(kNaN);  // the 18 patients beyond 600 days, in an open interval
    const auto out = run("LIFETABLE_INT", book({{"u", u}, {"d", {1, 0, 1, 4, 1, 1, 1, 4, 0, 4, 2, 2, 18}}, {"w", {5, 6, 1, 6, 2, 1, 2, 2, 0, 3, 1, 0, 0}}}),
                         {{"Upper", "u"}, {"Failures", "d"}, {"Censored", "w"}});
    struct Row { size_t i; double n, s, se_s, h, se_h, f, se_f; };
    for (const auto& r : std::vector<Row>{{0, 65.5, 1.0, 0.0, 0.000308, 0.000308, 0.000305, 0.000303},
                                          {3, 51.0, 0.966990, 0.023032, 0.001633, 0.000816, 0.001517, 0.000729},
                                          {7, 35.0, 0.826591, 0.053096, 0.002424, 0.001210, 0.001889, 0.000897},
                                          {9, 28.5, 0.732123, 0.064712, 0.003019, 0.001505, 0.002055, 0.000970},
                                          {11, 20.0, 0.573425, 0.076671, 0.002105, 0.001487, 0.001147, 0.000784}}) {
        INFO("interval " << r.i);
        CHECK(cell(out, "life_table", r.i, "Eff. Size") == Approx(r.n));
        CHECK(cell(out, "life_table", r.i, "S(start)") == Approx(r.s).margin(1e-6));
        CHECK(cell(out, "life_table", r.i, "SE(S start)") == Approx(r.se_s).margin(1e-6));
        CHECK(cell(out, "life_table", r.i, "Hazard") == Approx(r.h).margin(1e-6));
        CHECK(cell(out, "life_table", r.i, "SE(Hazard)") == Approx(r.se_h).margin(1e-6));
        CHECK(cell(out, "life_table", r.i, "Density") == Approx(r.f).margin(1e-6));
        CHECK(cell(out, "life_table", r.i, "SE(Density)") == Approx(r.se_f).margin(1e-6));
    }
}

TEST_CASE("A batch with two readings counts for the shelf life", "[proc_forecast_life][STABILITY]") {
    DataBook db = book({{"t", {0, 3, 6, 9, 12, 18, 0, 3, 6, 9, 12, 18, 0, 18}},
                        {"y", {100.1, 99.6, 99.2, 98.4, 98.1, 97.0, 100.4, 99.7, 99.5, 98.7, 98.2, 97.3, 100.0, 91.0}}});
    db.active_sheet().add_column(Column::make_text("b", {"A", "A", "A", "A", "A", "A", "B", "B", "B", "B", "B", "B", "C", "C"}));
    const auto out = run("STABILITY", db, {{"Time", "t"}, {"Response", "y"}, {"Batch", "b"}}, {{"LowerSpec", 90}});
    CHECK(out.scalars.at("shelf_life") == Approx(19.5107292).epsilon(1e-5));  // statsmodels, pooled error of separate lines
}

TEST_CASE("The fitted variogram matches a direct search", "[proc_forecast_life][KRIGING]") {
    std::vector<double> x, y, z;
    for (int i = 0; i < 7; ++i) {
        for (int j = 0; j < 7; ++j) {
            x.push_back(10.0 * i);
            y.push_back(10.0 * j);
            z.push_back(20 + 6 * std::sin(0.7 * i) + 4 * std::cos(0.9 * j));
        }
    }
    const auto db = book({{"x", x}, {"y", y}, {"z", z}});
    const std::map<std::string, std::string> in = {{"X", "x"}, {"Y", "y"}, {"Z", "z"}};
    const auto g = run("KRIGING", db, in, {{"Variogram", "Gaussian"}});
    CHECK(g.scalars.at("sill") == Approx(33.8423933).epsilon(1e-5));  // SciPy, two rounds of weighted least squares
    CHECK(g.scalars.at("range") == Approx(46.8145667).epsilon(1e-5));
    // The spherical fit runs into the largest range tried: reported, not hidden
    const auto s = run("KRIGING", db, in);
    CHECK(s.scalars.at("sill") == Approx(61.8874452).epsilon(1e-3));
    CHECK_FALSE(s.warnings.empty());
}

TEST_CASE("The time axis and the whole periodogram are shown", "[proc_forecast_life][TSDESCRIBE]") {
    std::vector<double> t, y;
    for (int i = 0; i < 400; ++i) {
        t.push_back(2000 + 0.25 * i);
        y.push_back(std::sin(2.6 * i));
    }
    const auto db = book({{"t", t}, {"y", y}});
    const auto out = run("TSDESCRIBE", db, {{"Data", "y"}, {"Time", "t"}}, {{"DiffOrder", 1}});
    REQUIRE(out.find_plot("series_plot") != nullptr);
    CHECK(out.find_plot("series_plot")->series.front().x.front() == Approx(2000.25));  // the first difference belongs to the second period
    // Highest frequency 1/2 (even length) is in the table
    const auto full = run("TSDESCRIBE", db, {{"Data", "y"}});
    const auto* p = full.find_table("periodogram");
    REQUIRE(p != nullptr);
    CHECK(p->rows.size() == 200);
    CHECK(num(p->rows.back()[0]) == Approx(0.5));
}

TEST_CASE("Simulated normal variables can be saved under their declared keys", "[proc_forecast_life][MVNORM_RNG]") {
    ProcedureRegistry reg;
    st::proc::register_forecast_life_procedures(reg);
    const auto declared = reg.find("MVNORM_RNG")->save_items();
    const auto out = run("MVNORM_RNG", DataBook{}, {});
    REQUIRE(declared.size() == out.saveable_columns.size());
    for (size_t i = 0; i < declared.size(); ++i) CHECK(declared[i].key == out.saveable_columns[i].key);
}
