// LIFEREG and KRIGING compared with R (survival 3.8 survreg, gstat krige and fit.variogram) and with
// the example printed in the documentation ("spec").
#include "forecast_life_test_util.hpp"

#include "st/math/kriging.hpp"

#include <numbers>

using Catch::Approx;
using namespace fl_test;
namespace fl = st::math;

namespace {

const std::vector<double> kTime = {
    4.25, 2.6, 3.61, 7.71, 14.33, 6.01, 8.3, 9.19, 5.92, 4.23, 0.92, 1.94, 5.12, 13.52, 7.94, 3.64,
    4.05, 4.26, 3.73, 10.34, 3.74, 3.99, 11.53, 6.15, 2.02, 1.85, 6.31, 12.89, 17.36, 3.01};
const std::vector<double> kCens = {
    0, 0, 0, 1, 0, -1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0,
    -1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0};
const std::vector<double> kX = {
    2.3, 3.6, 3.1, 1.2, 1.1, 1.3, 2.7, 1.5, 3.5, 3.3, 4.9, 4.4, 1.6, 2.2, 1.7, 3.6,
    3.2, 1.2, 3.7, 2.3, 2.8, 4.2, 2.0, 3.1, 3.9, 4.9, 2.7, 1.6, 1.2, 4.1};
const std::vector<double> kEast = {
    45.2, 50.8, 18.5, 9.4, 9.1, 98.2, 65.4, 52.8, 19.0, 44.1, 51.9, 45.7, 99.8, 31.5, 28.9, 84.7,
    95.8, 91.0, 98.0, 77.9, 8.7, 11.8, 10.1, 55.9, 19.1, 11.7, 21.3, 30.4, 21.1, 10.0, 21.3, 29.6};
const std::vector<double> kNorth = {
    56.0, 58.7, 51.2, 30.3, 81.0, 96.5, 61.6, 6.0, 24.2, 84.2, 64.0, 27.8, 99.6, 23.0, 7.0, 38.7,
    84.7, 47.0, 39.7, 27.0, 33.3, 24.6, 6.0, 44.7, 73.2, 42.1, 27.0, 88.5, 39.4, 98.9, 25.8, 7.3};
const std::vector<double> kValue = {
    20.23, 17.7, 20.81, 22.49, 18.93, 14.87, 13.93, 24.97, 26.82, 20.22, 16.5, 24.05, 16.4, 26.13, 28.86, 13.65,
    13.28, 13.15, 16.11, 17.09, 23.54, 24.57, 26.62, 18.04, 21.02, 22.31, 27.04, 22.22, 24.26, 21.09, 26.26, 28.24};

DataBook life_book() {
    DataBook db;
    std::vector<std::string> g;
    for (size_t i = 0; i < kTime.size(); ++i) g.push_back(std::string(1, "ABC"[i % 3]));
    db.active_sheet().add_column(Column::make_numeric("t", kTime));
    db.active_sheet().add_column(Column::make_numeric("c", kCens));
    db.active_sheet().add_column(Column::make_numeric("x", kX));
    db.active_sheet().add_column(Column::make_text("g", g));
    return db;
}

const Inputs kLife = {{"Time", "t"}, {"Censoring", "c"}, {"Predictors", "x"}, {"CategoricalFactors", "g"}};

DataBook points() {
    DataBook db;
    db.active_sheet().add_column(Column::make_numeric("x", kEast));
    db.active_sheet().add_column(Column::make_numeric("y", kNorth));
    db.active_sheet().add_column(Column::make_numeric("z", kValue));
    return db;
}
const Inputs kPoints = {{"X", "x"}, {"Y", "y"}, {"Z", "z"}};

}  // namespace

TEST_CASE("Life regression matches survreg with left and right censoring", "[proc_forecast_life][LIFEREG]") {
    struct Expected {
        const char* name;
        double scale, log_scale_se, log_lik, lr_x, lr_g;
        double b[4], se[4];
        double q[3], q_se[3];  // 10%, 50% and 90% at x = 2.5, g = B
    };
    const Expected all[] = {
        {"Weibull", 0.290279307, 0.1582820122, -49.2175071, 22.2649876, 2.71231084,
         {3.0072521137, -0.4350402406, 0.2225785876, -0.0547105925}, {0.2808413036, 0.0811140585, 0.1747023751, 0.1428826991},
         {4.43263862, 7.65867493, 10.8518162}, {0.726977487, 0.862335993, 1.16032288}},
        {"Exponential", 1.0, 0.0, -67.0458287, 4.50638475, 0.282753453,
         {2.989282220, -0.429582015, 0.118505601, -0.143939502}, {0.692359869, 0.196588850, 0.509890328, 0.488386520},
         {0.805304717, 5.29794953, 17.5994074}, {0.271375454, 1.78532849, 5.93073287}},
        {"Lognormal", 0.334161739, 0.1460340366, -49.6621518, 26.0669453, 2.54010888,
         {2.8587549626, -0.4341001252, 0.1912523608, -0.0688393937}, {0.2218218695, 0.0640094822, 0.1666926024, 0.1631604293},
         {4.64834625, 7.13317909, 10.9463111}, {0.60848775, 0.805257695, 1.39212302}},
        {"Loglogistic", 0.20174398, 0.1652979595, -50.5299048, 24.3951401, 2.10582784,
         {2.9219016348, -0.4494677959, 0.1785710179, -0.0816642092}, {0.2555564813, 0.0703203979, 0.1885835266, 0.1717551944},
         {4.63449079, 7.21962609, 11.246759}, {0.683309669, 0.908161729, 1.6160075}},
        {"Normal", 2.36316047, 0.146476821, -56.2159169, 19.4834464, 8.25472743,
         {12.480021450, -2.433838130, 2.842974736, -0.415066425}, {1.541924503, 0.435673416, 1.155863935, 1.147828920},
         {6.20988886, 9.23840086, 12.2669129}, {0.897159639, 0.779015678, 0.895773098}},
        {"Logistic", 1.37061614, 0.168688983, -56.4552216, 18.3322522, 7.41102874,
         {12.389732064, -2.384399688, 2.828964473, -0.329418645}, {1.693394455, 0.462047191, 1.250691908, 1.092731723},
         {6.24614586, 9.25769732, 12.2692488}, {1.03604822, 0.904615554, 1.0389525}},
        {"ExtremeValue", 2.00170812, 0.160081453, -55.4359608, 19.9395757, 11.7187363,
         {14.257258385, -2.749160819, 3.614397434, -0.525887901}, {1.828122637, 0.498974926, 1.261704298, 1.000506698},
         {6.49417523, 10.2651019, 12.6682433}, {1.16384425, 0.805265695, 0.76072262}}};
    const char* terms[] = {"Intercept", "x", "g=B", "g=C"};
    for (const auto& e : all) {
        INFO(e.name);
        const auto out = run("LIFEREG", life_book(), kLife, {{"Distribution", e.name}, {"FactorLevels", "x=2.5, g=B"}});
        CHECK(out.scalars.at("log_likelihood") == Approx(e.log_lik).epsilon(1e-8));
        CHECK(out.scalars.at("scale") == Approx(e.scale).epsilon(1e-6));
        for (size_t i = 0; i < 4; ++i) {
            CHECK(cell(out, "coefficients", terms[i], "Estimate") == Approx(e.b[i]).epsilon(2e-6));
            CHECK(cell(out, "coefficients", terms[i], "Std. Error") == Approx(e.se[i]).epsilon(1e-5));
        }
        if (e.log_scale_se > 0.0) {
            // delta method, and limits that are symmetric for the logarithm
            CHECK(cell(out, "coefficients", "Scale (sigma)", "Std. Error") == Approx(e.scale * e.log_scale_se).epsilon(1e-5));
            CHECK(cell(out, "coefficients", "Scale (sigma)", "Lower CI") == Approx(e.scale * std::exp(-1.959963985 * e.log_scale_se)).epsilon(1e-5));
        }
        CHECK(cell(out, "lr_tests", "x", "Chi-Squared") == Approx(e.lr_x).epsilon(1e-6));
        CHECK(cell(out, "lr_tests", "g", "Chi-Squared") == Approx(e.lr_g).epsilon(1e-6));
        const auto& p = table(out, "percentiles");
        int found = 0;
        for (const auto& row : p.rows) {
            for (size_t k = 0; k < 3; ++k) {
                if (num(row[0]) != std::vector<double>{10, 50, 90}[k]) continue;
                CHECK(num(row[1]) == Approx(e.q[k]).epsilon(1e-6));
                CHECK(num(row[2]) == Approx(e.q_se[k]).epsilon(1e-5));
                ++found;
            }
        }
        CHECK(found == 3);
    }
}

TEST_CASE("Life regression residuals follow their definitions", "[proc_forecast_life][LIFEREG]") {
    const auto out = run("LIFEREG", life_book(), kLife);
    const double b[] = {3.0072521137, -0.4350402406, 0.2225785876, -0.0547105925}, sigma = 0.290279307;
    for (size_t i = 0; i < kTime.size(); ++i) {
        const double mu = b[0] + b[1] * kX[i] + (i % 3 == 1 ? b[2] : i % 3 == 2 ? b[3] : 0.0);
        const double w = std::exp((std::log(kTime[i]) - mu) / sigma);  // follows the unit exponential distribution
        INFO("row " << i);
        CHECK(saved(out, "std_residuals")[i] == Approx(w).epsilon(1e-6));
        CHECK(saved(out, "cox_snell")[i] == Approx(-std::expm1(-w)).epsilon(1e-6));  // spec: distribution function at t
        CHECK(saved(out, "residuals")[i] == Approx(kTime[i] - std::exp(mu)).epsilon(1e-6));
    }
    // The other coding, words, and events only
    auto db = life_book();
    std::vector<std::string> words;
    for (double c : kCens) words.push_back(c == 1.0 ? "right" : c == -1.0 ? "left" : "failed");
    db.active_sheet().add_column(Column::make_text("w", words));
    Inputs in = kLife;
    in["Censoring"] = "w";
    CHECK(run("LIFEREG", db, in, {{"CensorCoding", "EventIs1"}}).scalars.at("log_likelihood") == Approx(-49.2175071).epsilon(1e-8));
}

TEST_CASE("Kriging matches gstat for every variogram model", "[proc_forecast_life][KRIGING]") {
    struct Expected {
        const char* model;
        double pred[4], var[4];  // at (10,10), (50,50), (90,90), (30,70)
    };
    // Exponential and Gaussian: ranges 40/3 and 40/sqrt(3) in gstat, whose functions have no factor 3
    const Expected all[] = {
        {"Circular", {26.0637644, 18.96907701, 14.98343037, 20.77041085}, {7.077157427, 7.251501247, 10.14660082, 10.48947007}},
        {"Exponential", {25.50953768, 19.08400075, 15.74879321, 20.54897552}, {11.41587362, 12.60487046, 15.16874784, 17.27635256}},
        {"Gaussian", {26.14882384, 19.15052541, 14.32845005, 21.3710126}, {3.683098264, 3.337816801, 6.192018022, 6.369320319}},
        {"Pentaspherical", {25.71913453, 19.05667186, 15.48220969, 20.90946954}, {9.171758096, 9.989152974, 13.1449851, 15.97206507}},
        {"Spherical", {25.91448798, 19.06094795, 15.15515843, 20.90761363}, {7.884869668, 8.327203359, 11.32633162, 12.7812142}},
        {"Power", {26.36631419, 19.10146578, 14.27368583, 20.84521194}, {3.928142703, 4.208562703, 6.067007236, 6.762618328}}};
    const double at[4][2] = {{10, 10}, {50, 50}, {90, 90}, {30, 70}};
    const json grid = {{"GridXFrom", 10}, {"GridXTo", 90}, {"GridXBy", 20}, {"GridYFrom", 10}, {"GridYTo", 90}, {"GridYBy", 20}};
    const auto check = [&](const json& options, const double (&pred)[4], const double (&var)[4]) {
        json opt = grid;
        opt.update(options);
        const auto out = run("KRIGING", points(), kPoints, opt, {"kriging_table"});
        const auto& t = table(out, "kriging_table");
        REQUIRE(t.rows.size() == 25);
        for (size_t k = 0; k < 4; ++k) {
            const auto row = std::find_if(t.rows.begin(), t.rows.end(), [&](const auto& r) {
                return std::abs(num(r[0]) - at[k][0]) < 1e-9 && std::abs(num(r[1]) - at[k][1]) < 1e-9;
            });
            REQUIRE(row != t.rows.end());
            CHECK(num((*row)[2]) == Approx(pred[k]).epsilon(1e-8));
            CHECK(num((*row)[3]) == Approx(var[k]).epsilon(1e-8));
        }
    };
    for (const auto& e : all) {
        INFO(e.model);
        if (std::string(e.model) == "Power") check({{"Variogram", "Power"}, {"Nugget", 1}, {"PowerFactor", 0.3}, {"PowerExponent", 1.2}}, e.pred, e.var);
        else check({{"Variogram", e.model}, {"Nugget", 2}, {"Sill", 22}, {"Range", 40}}, e.pred, e.var);
    }
    const double pred6[] = {26.397171, 19.02692296, 14.09078909, 20.62318361}, var6[] = {7.950635563, 8.424370936, 11.47857011, 13.23368405};
    check({{"Nugget", 2}, {"Sill", 22}, {"Range", 40}, {"MaxPoints", 6}}, pred6, var6);
}

TEST_CASE("Variogram fits match the documentation and gstat", "[proc_forecast_life][KRIGING]") {
    // Spec, LOG10(K): the printed lags and the fit with weights "counts and model"
    const std::vector<fl::VariogramLag> spec = {
        {40, 0.00725882, 1545}, {80, 0.00944553, 2135}, {120, 0.0107559, 2643}, {160, 0.0126, 4824}, {200, 0.0145756, 3916}, {240, 0.0162739, 5142},
        {280, 0.017451, 4748}, {320, 0.0183789, 5177}, {360, 0.0193334, 6547}, {400, 0.0196017, 4876}, {440, 0.0201391, 5630}, {480, 0.0194541, 4855},
        {520, 0.0198106, 5468}};
    fl::VariogramRequest request;
    request.nugget.reset();
    const auto fit = fl::fit_variogram(spec, request, 520);
    REQUIRE(fit.has_value());
    CHECK(fit->params.nugget == Approx(0.00520676).epsilon(1e-3));
    CHECK(fit->params.sill() == Approx(0.0198453).epsilon(1e-4));
    CHECK(fit->params.range == Approx(437.506).epsilon(5e-4));
    CHECK(100.0 * fit->r_squared == Approx(99.77).epsilon(1e-4));
    CHECK(fit->rmse == Approx(0.000243689).epsilon(1e-3));

    // gstat, fit.method = 1: weights are the numbers of pairs
    const std::vector<fl::VariogramLag> lags = {{5.844587101, 1.245376667, 15}, {15.196709764, 3.738732000, 50}, {24.971950084, 4.790490816, 49},
                                                {35.612214645, 12.114059483, 58}, {45.419983654, 18.430243182, 66}, {55.023594358, 24.730187143, 70}};
    request.model = "power";
    request.weights = "counts";
    const auto power = fl::fit_variogram(lags, request, 60);
    REQUIRE(power.has_value());
    CHECK(power->params.nugget == Approx(0.70027513).epsilon(1e-3));
    CHECK(power->params.scale == Approx(0.01564958836).epsilon(1e-3));
    CHECK(power->params.range == Approx(1.834083025).epsilon(1e-4));
}

TEST_CASE("Variogram models follow the equations of the documentation", "[proc_forecast_life][KRIGING]") {
    const auto shape = [](const char* model, double h) { return fl::VariogramParams{model, 0.0, 1.0, 10.0}.shape(h); };
    CHECK(shape("spherical", 5) == Approx(0.6875));
    CHECK(shape("pentaspherical", 5) == Approx(15.0 / 16 - 5.0 / 32 + 3.0 / 256));
    CHECK(shape("exponential", 5) == Approx(1 - std::exp(-1.5)));
    CHECK(shape("gaussian", 5) == Approx(1 - std::exp(-0.75)));
    CHECK(shape("circular", 5) == Approx(1 - 2 / std::numbers::pi * std::acos(0.5) + std::sqrt(0.75) / std::numbers::pi));
    CHECK(fl::VariogramParams{"power", 0.0, 2.0, 1.5}.gamma(4) == Approx(16.0));
    for (const char* m : {"spherical", "pentaspherical", "circular"}) CHECK(shape(m, 11) == 1.0);
}

TEST_CASE("Kriging keeps to its region and refuses unusable settings", "[proc_forecast_life][KRIGING]") {
    auto db = points();
    std::vector<double> bx(32, std::nan("")), by(32, std::nan(""));
    const double corners[4][2] = {{20, 20}, {80, 20}, {80, 80}, {20, 80}};
    for (size_t i = 0; i < 4; ++i) {
        bx[i] = corners[i][0];
        by[i] = corners[i][1];
    }
    db.active_sheet().add_column(Column::make_numeric("bx", bx));
    db.active_sheet().add_column(Column::make_numeric("by", by));
    Inputs in = kPoints;
    in["XBoundary"] = "bx";
    in["YBoundary"] = "by";
    const auto out = run("KRIGING", db, in, {{"GridXFrom", 0}, {"GridXTo", 100}, {"GridYFrom", 0}, {"GridYTo", 100}, {"GridXBy", 10}, {"GridYBy", 10}}, {"kriging_table"});
    for (const auto& row : table(out, "kriging_table").rows) {
        CHECK(num(row[0]) >= 20.0);
        CHECK(num(row[0]) <= 80.0);
        CHECK(num(row[1]) >= 20.0);
        CHECK(num(row[1]) <= 80.0);
    }
    CHECK_FALSE(try_run("KRIGING", points(), kPoints, {{"GridXFrom", 50}, {"GridXTo", 10}}).has_value());
    CHECK_FALSE(try_run("KRIGING", points(), kPoints, {{"PowerExponent", 2.5}}).has_value());
}

// ---- Findings of the second review ------------------------------------------------------------------

TEST_CASE("Life regression plots a factor that is still in the model", "[proc_forecast_life][LIFEREG]") {
    DataBook db;
    db.active_sheet().add_column(Column::make_numeric("t", {2, 3, 4.5, 5, 6.2, 7}));
    db.active_sheet().add_column(Column::make_numeric("c", {5, 5, 5, 5, 5, 5}));
    db.active_sheet().add_column(Column::make_numeric("x", {1, 2, 3, 4, 5, 6}));
    const auto out = run("LIFEREG", db, {{"Time", "t"}, {"Predictors", "c, x"}});
    CHECK_FALSE(out.warnings.empty());
    CHECK_FALSE(out.plots.empty());
}

TEST_CASE("Saved life regression forecasts include the rows without a time", "[proc_forecast_life][LIFEREG]") {
    DataBook db;
    db.active_sheet().add_column(Column::make_numeric("t", {4.25, 2.6, 3.61, 7.71, 14.33, 6.01}));
    db.active_sheet().add_column(Column::make_numeric("x", {2.3, 3.6, 3.1, 1.2, 1.1, 1.3, 2.5}));
    const auto out = run("LIFEREG", db, {{"Time", "t"}, {"Predictors", "x"}});
    int checked = 0;
    for (const auto& s : out.saveable_columns) {
        if (s.key != "predicted" && s.key != "se_mean" && s.key != "lower_mean" && s.key != "upper_mean") continue;
        INFO(s.key);
        REQUIRE(s.column.size() == 7);
        CHECK(std::isfinite(s.column.as_double(6)));
        ++checked;
    }
    CHECK(checked == 4);
}

TEST_CASE("Kriging grids follow very small areas", "[proc_forecast_life][KRIGING]") {
    DataBook db;
    db.active_sheet().add_column(Column::make_numeric("x", {0, 1e-7, 0, 1e-7, 5e-8}));
    db.active_sheet().add_column(Column::make_numeric("y", {0, 0, 1e-7, 1e-7, 5e-8}));
    db.active_sheet().add_column(Column::make_numeric("z", {1, 2, 3, 4, 2.4}));
    const auto out = run("KRIGING", db, kPoints, {{"GridX", 5}, {"GridY", 5}}, {"kriging_table"});
    const auto* t = out.find_table("kriging_table");
    REQUIRE(t != nullptr);
    double top = 0.0;
    for (const auto& row : t->rows) top = std::max(top, num(row.front()));
    CHECK(top == Approx(1e-7));
}
