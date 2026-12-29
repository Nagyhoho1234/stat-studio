// X13ARIMASEATS compared with the Census Bureau program X-13ARIMA-SEATS 1.1 build 61 (R packages
// seasonal and x13binary, CRAN), with closed forms and with exact regressions computed here.
#include "forecast_life_test_util.hpp"

#include "../../libs/proc_forecast_life/src/forecast_life_x13.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cstdio>
#include <numbers>

using Catch::Approx;
using namespace fl_test;
namespace x13 = st::proc::fl_detail::x13;

namespace {

// Data sets of R: AirPassengers, mdeaths, JohnsonJohnson
const std::vector<double> kAirline = {
    112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118, 115, 126, 141, 135, 125, 149, 170, 170, 158, 133, 114, 140,
    145, 150, 178, 163, 172, 178, 199, 199, 184, 162, 146, 166, 171, 180, 193, 181, 183, 218, 230, 242, 209, 191, 172, 194,
    196, 196, 236, 235, 229, 243, 264, 272, 237, 211, 180, 201, 204, 188, 235, 227, 234, 264, 302, 293, 259, 229, 203, 229,
    242, 233, 267, 269, 270, 315, 364, 347, 312, 274, 237, 278, 284, 277, 317, 313, 318, 374, 413, 405, 355, 306, 271, 306,
    315, 301, 356, 348, 355, 422, 465, 467, 404, 347, 305, 336, 340, 318, 362, 348, 363, 435, 491, 505, 404, 359, 310, 337,
    360, 342, 406, 396, 420, 472, 548, 559, 463, 407, 362, 405, 417, 391, 419, 461, 472, 535, 622, 606, 508, 461, 390, 432};
const std::vector<double> kMaleDeaths = {
    2134, 1863, 1877, 1877, 1492, 1249, 1280, 1131, 1209, 1492, 1621, 1846, 2103, 2137, 2153, 1833, 1403, 1288, 1186, 1133, 1053, 1347, 1545, 2066,
    2020, 2750, 2283, 1479, 1189, 1160, 1113, 970, 999, 1208, 1467, 2059, 2240, 1634, 1722, 1801, 1246, 1162, 1087, 1013, 959, 1179, 1229, 1655,
    2019, 2284, 1942, 1423, 1340, 1187, 1098, 1004, 970, 1140, 1110, 1812, 2263, 1820, 1846, 1531, 1215, 1075, 1056, 975, 940, 1081, 1294, 1341};
const std::vector<double> kJohnson = {
    0.71, 0.63, 0.85, 0.44, 0.61, 0.69, 0.92, 0.55, 0.72, 0.77, 0.92, 0.6, 0.83, 0.8, 1.0, 0.77, 0.92, 1.0, 1.24, 1.0,
    1.16, 1.3, 1.45, 1.25, 1.26, 1.38, 1.86, 1.56, 1.53, 1.59, 1.83, 1.86, 1.53, 2.07, 2.34, 2.25, 2.16, 2.43, 2.7, 2.25,
    2.79, 3.42, 3.69, 3.6, 3.6, 4.32, 4.32, 4.05, 4.86, 5.04, 5.04, 4.41, 5.58, 5.85, 6.57, 5.31, 6.03, 6.39, 6.93, 5.85,
    6.93, 7.74, 7.83, 6.12, 7.74, 8.91, 8.28, 6.84, 9.54, 10.26, 9.54, 8.73, 11.88, 12.06, 12.15, 8.91, 14.04, 12.96, 14.85, 9.99,
    16.2, 14.67, 16.02, 11.61};

DataBook dated(const std::vector<double>& y, int year, int sp) {
    DataBook db;
    std::vector<std::string> t;
    for (size_t i = 0; i < y.size(); ++i) {
        const int k = static_cast<int>(i);
        t.push_back((sp == 4 ? "Q" : "") + std::to_string(k % sp + 1) + "/" + std::to_string(year + k / sp));
    }
    db.active_sheet().add_column(Column::make_numeric("y", y));
    db.active_sheet().add_column(Column::make_text("t", t));
    return db;
}

const Inputs kInputs = {{"Data", "y"}, {"TimeIndices", "t"}};

struct Row {
    size_t row;
    double adjusted, seasonal, trend;
};

void check_components(const ProcedureOutput& out, const std::vector<Row>& expected, double tolerance, bool additive = false) {
    // additive seasonal effects are compared relative to the size of the data
    for (const auto& e : expected) {
        INFO("row " << e.row);
        CHECK(std::abs(cell(out, "components", e.row, "Seasonally Adjusted") - e.adjusted) <= tolerance * std::abs(e.adjusted));
        CHECK(std::abs(cell(out, "components", e.row, "Seasonal Factor") - e.seasonal) <= tolerance * (additive ? std::abs(e.adjusted) : 1.0));
        CHECK(std::abs(cell(out, "components", e.row, "Trend-Cycle") - e.trend) <= tolerance * std::abs(e.trend));
    }
}

std::vector<double> noisy_season(size_t n, double noise = 1.0) {
    std::vector<double> y;
    unsigned state = 12345;
    for (size_t i = 0; i < n; ++i) {
        state = state * 1103515245u + 12345u;
        const double u = static_cast<double>((state >> 16) & 0x7fff) / 32768.0 - 0.5;
        y.push_back(100.0 + 0.3 * static_cast<double>(i) + 10.0 * std::sin(static_cast<double>(i) * std::numbers::pi / 6.0) + 3.0 * noise * u);
    }
    return y;
}

}  // namespace

TEST_CASE("X-13 regARIMA selects and estimates the Census model for the airline data", "[proc_forecast_life][X13ARIMASEATS]") {
    const auto out = run("X13ARIMASEATS", dated(kAirline, 1949, 12), kInputs);
    const auto& k = out.scalars;
    CHECK(table(out, "coefficients").rows.size() == 5);
    const auto term = [&](const char* name, double b, double se) {
        INFO(name);
        CHECK(cell(out, "coefficients", name, "Estimate") == Approx(b).epsilon(1e-4));
        CHECK(cell(out, "coefficients", name, "Std. Error") == Approx(se).epsilon(1e-4));
    };
    term("Weekday", -0.0029496991, 0.0005231918);
    term("Easter[1]", 0.0177673736, 0.0071580298);
    term("AO1951.May", 0.1001558244, 0.0204386647);
    term("MA-Nonseasonal-1", 0.1156204139, 0.0858588060);
    term("MA-Seasonal-12", 0.4973600193, 0.0774677298);
    CHECK(k.at("log_likelihood") == Approx(267.963217574308).epsilon(1e-9));
    CHECK(k.at("aic") == Approx(946.662093458382).epsilon(1e-9));
    CHECK(k.at("aicc") == Approx(947.33951281322).epsilon(1e-9));
    CHECK(k.at("bic") == Approx(963.913277397589).epsilon(1e-9));
    CHECK(k.at("hq") == Approx(953.672020420599).epsilon(1e-9));
    CHECK(k.at("residual_variance") == Approx(0.00095380356446864).epsilon(1e-6));
    CHECK(k.at("ljung_box") == Approx(23.88498).epsilon(1e-5));
    CHECK(k.at("qs_original") == Approx(167.64858).epsilon(1e-7));
    CHECK(k.at("qs_adjusted") == 0.0);
    CHECK(k.at("shapiro_w") == Approx(0.99212).epsilon(1e-5));  // R shapiro.test of the residuals from 1950.02 on
    CHECK(cell(out, "summary", "AICc without transformation (test)", "Value") == Approx(1021.19194610079).epsilon(1e-8));
    CHECK(cell(out, "summary", "AICc with logarithms (test)", "Value") == Approx(987.384531442308).epsilon(1e-9));
    CHECK(out.title.find("X-13ARIMA-SEATS") != std::string::npos);
}

TEST_CASE("SEATS components match the Census program", "[proc_forecast_life][X13ARIMASEATS]") {
    // Logarithms, calendar effects, one additive outlier
    check_components(run("X13ARIMASEATS", dated(kAirline, 1949, 12), kInputs),
                     {{0, 122.713323405133, 0.901990892209697, 122.973179355913},
                      {1, 124.76565058494, 0.954217533996027, 124.314782445847},
                      {70, 256.033681986906, 0.797555679852933, 254.051500618263},
                      {143, 487.544729897485, 0.88476668527325, 489.582187454816}}, 1e-6);
    // A model with a transitory component, (0 0 1)(0 1 1)
    const auto deaths = run("X13ARIMASEATS", dated(kMaleDeaths, 1974, 12), kInputs);
    check_components(deaths, {{0, 1566.63324869319, 1.3621567152236, 1601.27791206406},
                              {1, 1514.97540601892, 1.22972293318981, 1601.35091402449},
                              {34, 1550.33658356674, 0.946246134903804, 1404.85273793523},
                              {71, 1035.72775719404, 1.29474178005328, 1396.41908439871}}, 3e-5);
    CHECK(deaths.scalars.at("transitory_variance") > 0.0);
    CHECK(notes(deaths, "summary").find("transitory") != std::string::npos);
    // Quarterly data
    check_components(run("X13ARIMASEATS", dated(kJohnson, 1960, 4), kInputs, {{"SeasonLength", 4}}),
                     {{0, 0.672979099671081, 1.05501047558091, 0.632362634972254},
                      {1, 0.628877279149129, 1.00178527812674, 0.635701951154574},
                      {40, 2.94949539089027, 0.945924515975553, 2.92825568019251},
                      {83, 15.3692563149831, 0.755404149820944, 15.3415906684827}}, 3e-5);
    // No transformation, entered orders, calendar effects with a leap year term
    check_components(run("X13ARIMASEATS", dated(kAirline, 1949, 12), kInputs,
                         {{"Transformation", "None"}, {"ArimaModel", "UserSpecified"}, {"ArimaP", 2}, {"ArimaQ", 0}}),
                     {{0, 123.041486092689, -14.7506414734552, 123.016203013009},
                      {28, 174.179748447143, 0.602118088430983, 169.061793029675},
                      {143, 486.075708765301, -54.5393531878972, 486.802351021729}}, 2e-5, true);
}

TEST_CASE("X-11 components and quality statistics match the Census program", "[proc_forecast_life][X13ARIMASEATS]") {
    const auto out = run("X13ARIMASEATS", dated(kAirline, 1949, 12), kInputs, {{"Method", "X11"}});
    check_components(out, {{0, 121.720230114009, 0.90935007237941, 122.240351385214},
                           {1, 124.523470961318, 0.956073345125063, 124.332046791426},
                           {70, 253.669310867448, 0.804989443161376, 251.678950836839},
                           {143, 491.878923656956, 0.876970558906644, 492.063634305195}}, 1e-6);
    const double m[] = {0.041, 0.042, 0.0, 0.283, 0.19, 0.703, 0.203, 0.418, 0.368, 0.431, 0.418};
    for (size_t i = 0; i < 11; ++i) {
        INFO("M" << i + 1);
        CHECK(std::abs(cell(out, "quality", i, "Value") - m[i]) <= 0.00051);
    }
    CHECK(std::abs(out.scalars.at("q") - 0.20) <= 0.0051);
    CHECK(std::abs(out.scalars.at("q_without_m2") - 0.22) <= 0.0051);
    CHECK(cell(out, "seasonality_tests", 0, "Statistic") == Approx(164.889).epsilon(1e-5));
    CHECK(cell(out, "seasonality_tests", 1, "Statistic") == Approx(215.358).epsilon(1e-5));
    CHECK(cell(out, "seasonality_tests", 2, "Statistic") == Approx(132.948).epsilon(1e-5));
    CHECK(cell(out, "seasonality_tests", 3, "Statistic") == Approx(3.557).epsilon(2e-4));
    CHECK(cell(out, "summary", "Henderson Filter Length", "Value") == 9.0);
    // Two years of backcasts and no forecasts
    check_components(run("X13ARIMASEATS", dated(kAirline, 1949, 12), kInputs, {{"Method", "X11"}, {"BackcastYears", 2}, {"ForecastYears", 0}}),
                     {{0, 121.918307687887, 0.907872678287643, 122.475876448155},
                      {28, 181.51040397305, 0.956026732775415, 165.381733301068},
                      {143, 490.947905510351, 0.878633618721211, 492.971618929198}}, 1e-6);
    // Additive adjustment
    check_components(run("X13ARIMASEATS", dated(kAirline, 1949, 12), kInputs,
                         {{"Method", "X11"}, {"Transformation", "None"}, {"ArimaModel", "UserSpecified"}, {"ArimaQ", 2}}),
                     {{0, 124.110981122816, -15.8215853180795, 125.568025007119},
                      {28, 181.287602923054, -6.50464977660648, 167.65499781938},
                      {143, 480.955473182027, -49.4192987064348, 483.151417091689}}, 2e-5, true);
}

TEST_CASE("X-13 calendar and outlier options match the Census program", "[proc_forecast_life][X13ARIMASEATS]") {
    const auto db = dated(kAirline, 1949, 12);
    const auto six = run("X13ARIMASEATS", db, kInputs,
                         {{"TradingDayAdjustment", "SixCoefficients"}, {"MovableHolidays", "DaysBeforeEaster"}, {"EasterDays", 8}});
    const std::pair<const char*, double> days[] = {{"Mon", -0.001926803}, {"Tue", -0.007411225}, {"Wed", -0.000892517}, {"Thu", -0.005397409},
                                                   {"Fri", 0.004533981}, {"Sat", 0.003473925}, {"Easter[8]", 0.015615920}};
    double sum = 0.0;
    for (const auto& [name, b] : days) {
        INFO(name);
        CHECK(cell(six, "coefficients", name, "Estimate") == Approx(b).margin(2e-6));
        if (std::string(name).size() == 3) sum += b;
    }
    CHECK(cell(six, "coefficients", "MA-Seasonal-12", "Estimate") == Approx(0.510687900).epsilon(1e-4));
    CHECK(cell(six, "coefficients", "Sun (derived)", "Estimate") == Approx(-sum).margin(2e-6));

    const auto out = run("X13ARIMASEATS", db, kInputs,
                         {{"TradingDayAdjustment", "OneCoefficient"}, {"MovableHolidays", "None"}, {"DetectTC", true},
                          {"OutlierDetection", "UserSpecified"}, {"CriticalValue", 3}});
    const std::pair<const char*, double> outliers[] = {{"AO1950.Jan", -0.061336087}, {"AO1951.May", 0.113177598}, {"TC1952.Mar", -0.070481381},
                                                       {"LS1953.Jun", -0.079225910}, {"AO1954.Feb", -0.063803643}, {"AO1960.Mar", -0.074134788}};
    for (const auto& [name, b] : outliers) CHECK(cell(out, "coefficients", name, "Estimate") == Approx(b).margin(1e-6));
    CHECK(out.scalars.at("n_outliers") == 6.0);

    const auto constant = run("X13ARIMASEATS", db, kInputs,
                              {{"TradingDayAdjustment", "None"}, {"MovableHolidays", "None"}, {"OutlierDetection", "None"},
                               {"ArimaModel", "UserSpecified"}, {"IncludeConstant", true}});
    CHECK(cell(constant, "coefficients", "Constant", "Estimate") == Approx(-0.0001625688).epsilon(1e-4));
    CHECK(cell(constant, "coefficients", "MA-Nonseasonal-1", "Estimate") == Approx(0.4020564595).epsilon(1e-5));
    CHECK(cell(constant, "coefficients", "MA-Seasonal-12", "Estimate") == Approx(0.5577156998).epsilon(1e-5));
}

TEST_CASE("The canonical decomposition has its closed form for (0 1 1)", "[proc_forecast_life][X13ARIMASEATS]") {
    // (1 - 0.4 B): the irregular takes (1 + 0.4)^2 / 4, the trend is (1 + B) with variance (1 - 0.4)^2 / 4
    x13::Series s;
    s.sp = 4;
    s.year = 2000;
    s.y = noisy_season(40);
    x13::Model m;
    m.seasonal_period = 4;
    m.order = {0, 1, 1, 0, 0, 0};
    m.arma = {0.4};
    const auto r = x13::run_seats(s, m);
    REQUIRE(r.has_value());
    CHECK(r->irregular_variance == Approx(0.49).epsilon(1e-9));
    CHECK(r->trend.variance == Approx(0.09).epsilon(1e-9));
    REQUIRE(r->trend.ma.size() == 2);
    CHECK(r->trend.ma[1] == Approx(1.0).epsilon(1e-9));
}

TEST_CASE("The airline decomposition matches the models the Census program prints", "[proc_forecast_life][X13ARIMASEATS]") {
    // Output for R's iip data: (0 1 1)(0 1 1) with 0.5969 and 0.99
    x13::Series s;
    s.year = 2000;
    s.y = noisy_season(96);
    x13::Model m;
    m.order = {0, 1, 1, 0, 1, 1};
    m.arma = {0.59694089743761, 0.99};
    const auto r = x13::run_seats(s, m);
    REQUIRE(r.has_value());
    CHECK(std::abs(r->trend.variance - 0.0402) < 6e-5);
    CHECK(std::abs(r->irregular_variance - 0.6312) < 6e-5);
    CHECK(std::abs(r->adjusted.variance - 0.990850) < 6e-7);
    const auto check = [](const x13::Poly& p, const std::vector<double>& e) {
        REQUIRE(p.size() == e.size());
        for (size_t i = 0; i < e.size(); ++i) CHECK(std::abs(p[i] - e[i]) < 1.1e-4);
    };
    check(r->trend.ma, {1, 0.0008, -0.9992});
    check(r->seasonal.ma, {1, 0.9183, 0.6961, 0.4188, 0.1390, -0.1103, -0.3102, -0.4524, -0.5376, -0.5743, -0.5821, -0.6051});
    check(r->adjusted.ma, {1, -1.5961, 0.5964});

    // The irregular is the regression of white noise with variance v on w = (1 - B)(1 - B^12) z.
    const int n = 96, nw = n - 13;
    Eigen::VectorXd ma = Eigen::VectorXd::Zero(14), delta = Eigen::VectorXd::Zero(14), w(nw);
    ma(0) = 1; ma(1) = -m.arma[0]; ma(12) = -0.99; ma(13) = m.arma[0] * 0.99;
    delta(0) = 1; delta(1) = -1; delta(12) = -1; delta(13) = 1;
    for (int t = 0; t < nw; ++t) {
        w(t) = 0;
        for (int j = 0; j <= 13; ++j) w(t) += delta(j) * s.y[static_cast<size_t>(t + 13 - j)];
    }
    Eigen::MatrixXd v = Eigen::MatrixXd::Zero(nw, nw), c = Eigen::MatrixXd::Zero(n, nw);
    for (int i = 0; i < nw; ++i) {
        for (int j = 0; j < nw; ++j) {
            for (int a = 0; a <= 13; ++a) {
                const int b = a + i - j;
                if (b >= 0 && b <= 13) v(i, j) += ma(a) * ma(b);
            }
        }
        for (int j = 0; j <= 13; ++j) c(i + 13 - j, i) = delta(j) * r->irregular_variance;
    }
    const Eigen::VectorXd irregular = c * v.ldlt().solve(w);
    for (int t = 0; t < n; ++t) CHECK(std::abs(r->irregular_est[static_cast<size_t>(t)] - irregular(t)) < 1e-7);
}

TEST_CASE("Models without admissible decomposition are refused", "[proc_forecast_life][X13ARIMASEATS]") {
    const auto db = dated(kAirline, 1949, 12);
    const json opt = {{"ArimaModel", "UserSpecified"}, {"ArimaQ", 2}, {"SeasonalD", 0}};
    const std::string message = failure("X13ARIMASEATS", db, kInputs, opt);
    CHECK(message.find("no admissible decomposition") != std::string::npos);
    json x11 = opt;
    x11["Method"] = "X11";
    CHECK(run("X13ARIMASEATS", db, kInputs, x11).scalars.at("n") == 144.0);
}

TEST_CASE("Inadmissible models are replaced like in the Census program", "[proc_forecast_life][X13ARIMASEATS]") {
    // Models used by the program (seatsmdl) for log(AirPassengers) without regressors when it is given the first model
    struct Case {
        x13::Order given, used;
    };
    x13::Series s;
    s.year = 1949;
    s.y = kAirline;
    const st::core::JobContext job;
    const auto choose = [&](const x13::Order& order) {
        x13::RegArimaOptions opt;
        opt.transform = x13::Transform::Log;
        opt.trading_day = x13::TradingDayChoice::None;
        opt.easter = x13::EasterChoice::None;
        opt.detect_outliers = false;
        opt.order = order;
        const auto fit = x13::fit_regarima(s, opt, job);
        REQUIRE(fit);
        auto out = x13::run_seats_automatic(s, fit->model, job);
        REQUIRE(out);
        return *out;
    };
    for (const auto& c : {Case{{0, 1, 2, 0, 0, 1}, {0, 1, 2, 0, 0, 0}}, Case{{0, 0, 1, 0, 1, 1}, {0, 0, 1, 0, 1, 0}}, Case{{0, 1, 1, 0, 0, 1}, {0, 1, 1, 0, 0, 0}},
                          Case{{0, 2, 0, 0, 1, 1}, {0, 2, 1, 0, 1, 1}}, Case{{2, 1, 1, 0, 1, 1}, {1, 1, 2, 0, 1, 1}}, Case{{0, 0, 3, 0, 1, 1}, {0, 0, 1, 0, 1, 0}}}) {
        INFO(c.given.label());
        const auto r = choose(c.given);
        REQUIRE(!r.tried.empty());
        CHECK(r.tried.front() == c.given);
        CHECK(r.first_irregular < 0.0);
        CHECK(r.model.order.label() == c.used.label());
        CHECK(r.result.irregular_variance >= 0.0);
    }
    CHECK(choose({0, 1, 1, 0, 1, 1}).tried.empty());

    // (0 2 0)(0 1 1): theta moves to 5/9 (1 - Theta). Seasonally adjusted values of the program for these parameters
    const auto r = choose({0, 2, 0, 0, 1, 1});
    CHECK(r.model.arma.at(0) == Approx(0.183847).epsilon(1e-3));
    double mean = 0.0;
    for (double v : r.result.seasonal_est) mean += std::exp(v) / 144.0;
    for (const auto& [t, sa] : {std::pair<size_t, double>{0, 123.299684724}, {66, 245.155491097}, {143, 487.044544767}}) {
        CHECK(s.y[t] / std::exp(r.result.seasonal_est[t]) * mean == Approx(sa).epsilon(1e-5));
    }
}

TEST_CASE("Automatic selection replaces an inadmissible model and says so", "[proc_forecast_life][X13ARIMASEATS]") {
    // Mean monthly temperatures in Nottingham, 1926 to 1929 (nottem of R). The program selects (0 1 1)(0 1 1) and
    // uses (0 1 1)(0 1 0).
    const std::vector<double> nottem = {39.2, 43.4, 43.4, 48.9, 50.6, 56.8, 62.5, 62.0, 57.5, 46.7, 41.6, 39.8, 39.4, 38.5, 45.3, 47.1,
                                        51.7, 55.0, 60.4, 60.5, 54.7, 50.3, 42.3, 35.2, 40.8, 41.1, 42.8, 47.3, 50.9, 56.4, 62.2, 60.5,
                                        55.4, 50.2, 43.0, 37.3, 34.8, 31.3, 41.0, 43.9, 53.1, 56.9, 62.5, 60.3, 59.8, 49.2, 42.9, 41.9};
    const auto out = run("X13ARIMASEATS", dated(nottem, 1926, 12), kInputs);
    const auto text_of = [&](const std::string& name) {
        for (const auto& r : table(out, "summary").rows) {
            if (const auto* k = std::get_if<std::string>(&r[0]); k && *k == name) return std::get<std::string>(r[1]);
        }
        return std::string();
    };
    CHECK(text_of("ARIMA model") == "(0 1 1)(0 1 1)");
    CHECK(text_of("ARIMA model used by SEATS") == "(0 1 1)(0 1 0)");
    const auto said = std::find_if(out.warnings.begin(), out.warnings.end(), [](const std::string& w) { return w.find("no admissible decomposition") != std::string::npos; });
    REQUIRE(said != out.warnings.end());
    CHECK(said->find("(0 1 1)(0 1 1)") != std::string::npos);
    CHECK(said->find("(0 1 1)(0 1 0) instead") != std::string::npos);
    CHECK(std::abs(cell(out, "coefficients", "SEATS: MA-Nonseasonal-1", "Estimate")) <= 1.0);
    // The same model entered by the user is refused
    const std::string message = failure("X13ARIMASEATS", dated(nottem, 1926, 12), kInputs, {{"ArimaModel", "UserSpecified"}});
    CHECK(message.find("no admissible decomposition") != std::string::npos);
}

TEST_CASE("Automatic selection for a short series", "[proc_forecast_life][X13ARIMASEATS]") {
    // AirPassengers 1949 to 1953. The program selects the airline model; on the way the seasonal AR of (0 1 0)(1 0 1) is next to 1.
    const std::vector<double> y(kAirline.begin(), kAirline.begin() + 60);
    const auto out = run("X13ARIMASEATS", dated(y, 1949, 12), kInputs);
    CHECK(out.analysis_summary.find("regARIMA model (0 1 1)(0 1 1) (selected automatically") != std::string::npos);
}

TEST_CASE("Square root, inverse and logistic transformation", "[proc_forecast_life][X13ARIMASEATS]") {
    // AirPassengers / 1000, model (0 1 1)(0 1 1). SEATS, with Easter[8]: the program was given the transformed series and
    // no transformation, and its results were transformed back. X-11, 3x5 and Henderson 13: the program was given the
    // series extended with the forecasts of its regARIMA run with the transformation.
    std::vector<double> y = kAirline;
    for (double& v : y) v /= 1000.0;
    struct Expected {
        const char *method, *transformation;
        std::vector<std::pair<double, double>> values;  // adjusted and trend in rows 1, 67 and 144
    };
    const std::vector<Expected> all = {
        {"SEATS", "SquareRoot", {{0.123961047951, 0.123350212242}, {0.242557141739, 0.239825664544}, {0.486550103899, 0.487504172224}}},
        {"SEATS", "Inverse", {{0.121903183705, 0.121677935696}, {0.241771195576, 0.23823166329}, {0.488138289506, 0.490430797894}}},
        {"SEATS", "Logistic", {{0.123469180312, 0.122938895263}, {0.242064467557, 0.239422741674}, {0.487624073481, 0.488635062239}}},
        {"X11", "SquareRoot", {{0.124013949028, 0.125294030683}, {0.247273331419, 0.242451487247}, {0.48837073462, 0.49148782982}}},
        {"X11", "Inverse", {{0.124015274635, 0.125296235621}, {0.247185216303, 0.242406227115}, {0.488407859851, 0.493488218735}}},
        {"X11", "Logistic", {{0.124013925483, 0.125293975465}, {0.247277931028, 0.242453704419}, {0.488562885699, 0.492133454603}}}};
    for (const auto& e : all) {
        INFO(e.method << " " << e.transformation);
        json opt = {{"Method", e.method}, {"Transformation", e.transformation}, {"ArimaModel", "UserSpecified"}, {"TradingDayAdjustment", "None"}, {"OutlierDetection", "None"}};
        if (std::string(e.method) == "SEATS") {
            opt["MovableHolidays"] = "DaysBeforeEaster";
            opt["EasterDays"] = 8;
        } else {
            opt["MovableHolidays"] = "None";
            opt["SeasonalFilter"] = "3x5";
            opt["HendersonLength"] = "13";
        }
        const auto out = run("X13ARIMASEATS", dated(y, 1949, 12), kInputs, opt);
        const size_t rows[] = {0, 66, 143};
        for (size_t i = 0; i < 3; ++i) {
            CHECK(cell(out, "components", rows[i], "Seasonally Adjusted") == Approx(e.values[i].first).epsilon(1e-5));
            CHECK(cell(out, "components", rows[i], "Trend-Cycle") == Approx(e.values[i].second).epsilon(1e-5));
        }
    }
}

TEST_CASE("Seasonal adjustment identities hold for every transformation", "[proc_forecast_life][X13ARIMASEATS]") {
    auto y = noisy_season(96);
    for (double& v : y) v /= 200.0;
    for (const char* method : {"SEATS", "X11"}) {
        for (const char* f : {"Logarithm", "SquareRoot", "Inverse", "Logistic", "None"}) {
            INFO(method << " " << f);
            const auto out = run("X13ARIMASEATS", dated(y, 1990, 12), kInputs, {{"Method", method}, {"Transformation", f}}, {"components", "effects", "summary"});
            const bool ratio = std::string(f) == "Logarithm" || (std::string(method) == "X11" && std::string(f) != "None");
            for (size_t i = 0; i < y.size(); ++i) {
                const double sa = cell(out, "components", i, "Seasonally Adjusted"), t = cell(out, "components", i, "Trend-Cycle"),
                             e = cell(out, "components", i, "Irregular"), all = cell(out, "effects", i, "Combined Adjustment"),
                             sf = cell(out, "components", i, "Seasonal Factor"), cal = cell(out, "effects", i, "Calendar");
                CHECK(sa == Approx(ratio ? t * e : t + e).epsilon(1e-9));
                CHECK(y[i] == Approx(ratio ? sa * all : sa + all).epsilon(1e-9));
                CHECK(std::abs(sa - (0.5 + 0.0015 * static_cast<double>(i))) < 0.03);  // the level without the season
                if (std::string(f) == "Logarithm" || std::string(f) == "None") CHECK(all == Approx(ratio ? sf * cal : sf + cal).epsilon(1e-7));
            }
        }
    }
}

TEST_CASE("X-13 dates come from time indices or the start options", "[proc_forecast_life][X13ARIMASEATS]") {
    const auto expected = run("X13ARIMASEATS", dated(kAirline, 1949, 12), kInputs).scalars.at("aicc");
    CHECK(run("X13ARIMASEATS", dated(kAirline, 1949, 12), {{"Data", "y"}}, {{"StartYear", 1949}}).scalars.at("aicc") == expected);
    // A blank first row still counts
    std::vector<double> shifted = kAirline;
    shifted.insert(shifted.begin(), std::nan(""));
    CHECK(run("X13ARIMASEATS", dated(shifted, 1948, 12), {{"Data", "y"}}, {{"StartYear", 1948}, {"StartPeriod", 12}}).scalars.at("aicc") == expected);
    static constexpr const char* kNames[] = {"Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"};
    for (int form = 0; form < 3; ++form) {
        DataBook db;
        std::vector<std::string> t;
        std::vector<double> seconds;
        long long day = -7670;  // 1949-01-01
        for (int i = 0; i < 144; ++i) {
            const int year = 1949 + i / 12, month = i % 12 + 1;
            char iso[16];
            std::snprintf(iso, sizeof iso, "%d-%02d", year, month);
            t.push_back(form == 0 ? std::string(iso) : std::string(kNames[month - 1]) + " " + std::to_string(year));
            seconds.push_back(static_cast<double>(day) * 86400.0);
            const bool leap = year % 4 == 0;
            day += month == 2 ? (leap ? 29 : 28) : month == 4 || month == 6 || month == 9 || month == 11 ? 30 : 31;
        }
        db.active_sheet().add_column(Column::make_numeric("y", kAirline));
        db.active_sheet().add_column(form == 2 ? Column::make_datetime("t", seconds) : Column::make_text("t", t));
        INFO("form " << form);
        CHECK(run("X13ARIMASEATS", db, kInputs).scalars.at("aicc") == expected);
    }
    // A gap, and quarters in monthly data
    auto y = kAirline;
    auto db = dated(y, 1949, 12);
    db.active_sheet().add_column(Column::make_text("bad", [&] { auto t = std::vector<std::string>(144, "1/49"); return t; }()));
    CHECK(failure("X13ARIMASEATS", db, {{"Data", "y"}, {"TimeIndices", "bad"}}).find("consecutive") != std::string::npos);
    CHECK(failure("X13ARIMASEATS", dated(kAirline, 1949, 12), kInputs, {{"SeasonLength", 4}}).find("not a quarter") != std::string::npos);

    // Without dates the calendar step is left out, and the output says so
    const auto out = run("X13ARIMASEATS", dated(kAirline, 1949, 12), {{"Data", "y"}});
    CHECK(out.title.find("X-13") == std::string::npos);
    CHECK(notes(out, "summary").find("Not an X-13ARIMA-SEATS adjustment") != std::string::npos);
    CHECK(failure("X13ARIMASEATS", dated(kAirline, 1949, 12), {{"Data", "y"}}, {{"TradingDayAdjustment", "OneCoefficient"}}).find("start date") != std::string::npos);
}

TEST_CASE("X-13 handles missing values, trading day divisors and unsuitable data", "[proc_forecast_life][X13ARIMASEATS]") {
    const Inputs data = {{"Data", "y"}};
    const json start = {{"StartYear", 2000}};
    auto y = noisy_season(120);
    std::vector<double> days;
    for (size_t i = 0; i < y.size(); ++i) days.push_back(20.0 + static_cast<double>(i % 3));
    auto product = y;
    for (size_t i = 0; i < y.size(); ++i) product[i] *= days[i];
    auto db = dated(product, 2000, 12);
    db.active_sheet().add_column(Column::make_numeric("days", days));
    const auto divided = run("X13ARIMASEATS", db, {{"Data", "y"}, {"TradingDays", "days"}}, start), plain = run("X13ARIMASEATS", dated(y, 2000, 12), data, start);
    CHECK(divided.scalars.at("aicc") == Approx(plain.scalars.at("aicc")).epsilon(1e-9));

    auto gap = y;
    gap[50] = std::nan("");
    const auto out = run("X13ARIMASEATS", dated(gap, 2000, 12), data, start);
    CHECK_FALSE(out.warnings.empty());
    CHECK(saved(out, "data")[50] == Approx(0.5 * (y[49] + y[51])));
    CHECK(std::isnan(saved(out, "trend")[50]));
    CHECK(saved(out, "trend").size() == 120);

    CHECK(failure("X13ARIMASEATS", dated(std::vector<double>(60, 5.0), 2000, 12), data).find("constant") != std::string::npos);
    CHECK(failure("X13ARIMASEATS", dated({1, 2, 3, 4, 5}, 2000, 12), data).find("three years") != std::string::npos);
    CHECK(failure("X13ARIMASEATS", dated(noisy_season(781), 1950, 12), data).find("780") != std::string::npos);
    CHECK(failure("X13ARIMASEATS", dated(y, 2000, 12), data, {{"SeasonLength", 7}}).find("X11Filters") != std::string::npos);
    CHECK(failure("X13ARIMASEATS", dated(y, 2000, 12), data, {{"Transformation", "Logistic"}}).find("between 0 and 1") != std::string::npos);
    CHECK_FALSE(try_run("X13ARIMASEATS", dated(y, 2000, 12), data, {{"CriticalValue", 9}}).has_value());
    CHECK_FALSE(try_run("X13ARIMASEATS", dated(y, 2000, 12), data, start, {}, true).has_value());
    auto negative = y;
    for (double& v : negative) v -= 120.0;
    CHECK(cell(run("X13ARIMASEATS", dated(negative, 2000, 12), data, start), "components", 0, "Original") < 0.0);
    CHECK(failure("X13ARIMASEATS", dated(negative, 2000, 12), data, {{"Transformation", "Logarithm"}}).find("positive") != std::string::npos);
}

TEST_CASE("Seasonality table and subseries plots describe the data", "[proc_forecast_life][X13ARIMASEATS]") {
    const auto db = dated(kAirline, 1949, 12);
    const auto out = run("X13ARIMASEATS", db, kInputs, {{"Cumulative", true}}, {"components", "seasonality", "seasonal_subseries", "annual_subseries"});
    double sum = 0.0, first = 0.0;
    for (size_t i = 0; i < 144; i += 12) {
        sum += cell(out, "components", i, "Seasonal Factor") / 12.0;
        first += kAirline[i] / 12.0;
    }
    CHECK(cell(out, "seasonality", 0, "Index") == Approx(sum));
    const auto* annual = out.find_plot("annual_subseries");
    REQUIRE(annual != nullptr);
    REQUIRE(annual->series.size() == 12);
    CHECK(annual->series[0].y.back() == 1520.0);  // total of 1949
    const auto* sub = out.find_plot("seasonal_subseries");
    REQUIRE(sub != nullptr);
    CHECK(sub->series.back().y[0] == Approx(first));
    CHECK(run("X13ARIMASEATS", db, kInputs, {{"SubseriesStyle", "ConnectedScatterplots"}}, {"seasonal_subseries"}).find_plot("seasonal_subseries")->series.size() == 2);
}

// ---- Findings of the second review ------------------------------------------------------------------

TEST_CASE("X-13 square roots accept a zero", "[proc_forecast_life][X13ARIMASEATS]") {
    CHECK(x13::back_transformed(x13::Transform::SquareRoot, -1.75) == 0.0);
    auto y = noisy_season(60);
    y[20] = 0.0;
    const auto out = run("X13ARIMASEATS", dated(y, 2000, 12), kInputs, {{"Transformation", "SquareRoot"}, {"Method", "SEATS"}});
    CHECK(std::isfinite(out.scalars.at("aicc")));
}

TEST_CASE("Trading days of proportions near 1 keep the data inside (0, 1)", "[proc_forecast_life][X13ARIMASEATS]") {
    auto y = noisy_season(60);
    for (double& v : y) v = std::clamp(v / 140.0, 0.05, 0.97);
    y[1] = 0.995;  // February 2001; divided by 28/28.25 it would exceed 1
    const auto out = run("X13ARIMASEATS", dated(y, 2001, 12), kInputs, {{"Transformation", "Logistic"}, {"TradingDayAdjustment", "OneCoefficient"}});
    CHECK(std::isfinite(out.scalars.at("aicc")));
}

TEST_CASE("SEATS calendar and seasonal effects make up the combined adjustment", "[proc_forecast_life][X13ARIMASEATS]") {
    const auto out = run("X13ARIMASEATS", dated(noisy_season(96), 2001, 12), kInputs,
                         {{"Transformation", "SquareRoot"}, {"Method", "SEATS"}, {"TradingDayAdjustment", "OneCoefficient"}, {"OutlierDetection", "None"}}, {"effects", "components"});
    // 2004 is a leap year: its length was divided out before the transformation
    CHECK(cell(out, "effects", 37, "Calendar") + cell(out, "components", 37, "Seasonal Factor") ==
          Approx(cell(out, "effects", 37, "Combined Adjustment")).epsilon(1e-9));
}

TEST_CASE("X-11 refuses a Henderson filter longer than the series", "[proc_forecast_life][X13ARIMASEATS]") {
    const auto r = try_run("X13ARIMASEATS", dated(noisy_season(48), 2001, 12), kInputs, {{"Method", "X11"}, {"HendersonLength", "101"}});
    CHECK_FALSE(r.has_value());
}

TEST_CASE("SEATS keeps moving average roots off the unit circle", "[proc_forecast_life][X13ARIMASEATS]") {
    x13::Series s;
    s.y = noisy_season(96);
    s.sp = 12;
    s.year = 2001;
    s.period = 1;
    x13::Model m;
    m.seasonal_period = 12;
    m.order = {0, 2, 2, 0, 0, 0};
    m.arma = {1.5, -0.5};  // (1 - B)(1 - 0.5 B)
    const auto r = x13::run_seats(s, m);
    INFO((r ? std::string() : r.error().message));
    REQUIRE(r.has_value());
    for (double v : r->trend_est) CHECK(std::isfinite(v));
}

TEST_CASE("Leading blanks count for the first year of the calendar", "[proc_forecast_life][X13ARIMASEATS]") {
    std::vector<double> y = noisy_season(48);
    y.insert(y.begin(), std::nan(""));
    DataBook db;
    db.active_sheet().add_column(Column::make_numeric("y", y));
    const auto r = try_run("X13ARIMASEATS", db, {{"Data", "y"}}, {{"StartYear", 1900}, {"StartPeriod", 12}, {"MovableHolidays", "DaysBeforeEaster"}});
    INFO((r ? std::string() : r.error().message));
    CHECK(r.has_value());
}
