// Reference values and input checks. Values marked "statsmodels" / "SciPy" were computed with those
// packages; "spec" values are printed in the program documentation; the rest is derived in place.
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
#include <numbers>
#include <string>
#include <vector>

using Catch::Approx;
using namespace st::engine;
using namespace st::model;
using nlohmann::json;

namespace {

const double kNaN = std::nan("");
using Columns = std::vector<std::pair<std::string, std::vector<double>>>;

const ProcedureRegistry& registry() {
    static const auto reg = [] {
        ProcedureRegistry r;
        st::proc::register_forecast_life_procedures(r);
        return r;
    }();
    return reg;
}

DataBook book(const Columns& cols) {
    DataBook db;
    for (const auto& [name, v] : cols) db.active_sheet().add_column(Column::make_numeric(name, v));
    return db;
}

st::core::Result<ProcedureOutput> try_run(const std::string& id, const DataBook& db, const std::map<std::string, std::string>& inputs,
                                          const json& options = json::object()) {
    ProcedureRequest req;
    for (const auto& [k, v] : inputs) req.inputs[k] = v;
    req.options = options;
    st::core::JobContext job;
    const auto proc = registry().find(id);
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

double num(const CellValue& c) {
    if (const auto* v = std::get_if<double>(&c)) return *v;
    if (const auto* i = std::get_if<int64_t>(&c)) return static_cast<double>(*i);
    return kNaN;
}

double cell(const ProcedureOutput& out, const std::string& table, size_t row, const std::string& header) {
    const auto* t = out.find_table(table);
    INFO(table << " row " << row << " column " << header);
    REQUIRE(t != nullptr);
    REQUIRE(row < t->rows.size());
    const auto it = std::find(t->headers.begin(), t->headers.end(), header);
    REQUIRE(it != t->headers.end());
    return num(t->rows[row][static_cast<size_t>(it - t->headers.begin())]);
}

std::vector<double> generate(size_t n, const std::function<double(double)>& f) {
    std::vector<double> v;
    for (size_t i = 0; i < n; ++i) v.push_back(f(static_cast<double>(i)));
    return v;
}

const std::vector<double> kShock = {6700, 6950, 7820, 8790, 9120, 9660, 9820, 11310, 11690, 11850, 11880, 12140, 12200,
                                    12870, 13150, 13330, 13470, 14040, 14300, 17520, 17540, 17890, 18450, 18960, 18980, 19410,
                                    20100, 20100, 20150, 20320, 20900, 22700, 23490, 26510, 27410, 27490, 27890, 28100};

// 0 = failure, 1 = censored, as in the documentation
std::vector<double> shock_censored() {
    std::vector<double> c(kShock.size(), 1.0);
    for (int i : {0, 4, 12, 14, 18, 19, 26, 30, 31, 33, 35}) c[static_cast<size_t>(i)] = 0.0;
    return c;
}

// Censored Cox data with ties
const std::vector<double> kCoxT = {1, 2, 2, 3, 3, 3, 4, 5, 6, 6, 7, 8};
const std::vector<double> kCoxC = {0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0};
const std::vector<double> kCoxZ = {1, 0, 1, 1, 0, 2, .5, 0, .2, 1, .3, -.4};

}  // namespace

// ---- Censoring -------------------------------------------------------------------------------

TEST_CASE("Shock absorber life data match the documentation", "[proc_forecast_life][WEIBULL][censoring]") {
    const auto c = shock_censored();
    std::vector<double> event;
    for (double v : c) event.push_back(1.0 - v);
    const auto db = book({{"km", kShock}, {"cens", c}, {"event", event}});
    const auto w = run("WEIBULL", db, {{"Time", "km"}, {"Censoring", "cens"}});
    CHECK(w.scalars.at("n_events") == 11.0);
    CHECK(w.scalars.at("n_censored") == 27.0);
    CHECK(w.scalars.at("shape") == Approx(3.16047).epsilon(2e-5));   // spec
    CHECK(w.scalars.at("scale") == Approx(27718.7).epsilon(2e-5));   // spec
    CHECK(w.scalars.at("mttf") == Approx(24811.5).epsilon(2e-5));    // spec
    // The other coding, chosen explicitly, gives the same fit
    const auto e = run("WEIBULL", db, {{"Time", "km"}, {"Censoring", "event"}}, {{"CensorCoding", "EventIs1"}});
    CHECK(e.scalars.at("shape") == Approx(w.scalars.at("shape")));

    const auto km = run("LIFETABLE_TIME", db, {{"Time", "km"}, {"Censoring", "cens"}});
    std::vector<double> s;
    const auto* t = km.find_table("km_table");
    REQUIRE(t != nullptr);
    CHECK(t->rows.size() == 37);  // one per distinct time, censored times included
    for (size_t i = 0; i < t->rows.size(); ++i) {
        if (cell(km, "km_table", i, "Events") > 0) s.push_back(cell(km, "km_table", i, "S(t)"));
    }
    const std::vector<double> spec = {.9737, .9450, .9087, .8708, .8273, .7838, .7184, .6286, .5388, .4311, .2874};
    REQUIRE(s.size() == spec.size());
    for (size_t i = 0; i < s.size(); ++i) CHECK(s[i] == Approx(spec[i]).margin(6e-5));
    CHECK(km.scalars.at("rmst") == Approx(22874.7).epsilon(1e-5));  // spec
    CHECK(km.scalars.at("rmst_se") == Approx(1282.885).epsilon(1e-5));
}

TEST_CASE("A censoring column must exist, and rows without a flag are left out", "[proc_forecast_life][censoring]") {
    auto c = shock_censored();
    c[0] = kNaN;
    const auto db = book({{"t", kShock}, {"c", c}, {"x", generate(kShock.size(), [](double i) { return std::fmod(i * 7, 5); })}});
    for (const char* id : {"WEIBULL", "LIFETABLE_TIME", "COXPH", "LIFEREG"}) {
        INFO(id);
        std::map<std::string, std::string> in = {{"Time", "t"}, {"Censoring", "cesnored"}};
        if (std::string(id) == "COXPH" || std::string(id) == "LIFEREG") in["Predictors"] = "x";
        CHECK_FALSE(try_run(id, db, in).has_value());
        in["Censoring"] = "c";
        CHECK_FALSE(run(id, db, in).warnings.empty());
    }
    CHECK(run("WEIBULL", db, {{"Time", "t"}, {"Censoring", "c"}}).scalars.at("n_events") == 10.0);
}

TEST_CASE("Weibull fits without a solution are refused, any time unit works", "[proc_forecast_life][WEIBULL]") {
    CHECK_FALSE(try_run("WEIBULL", book({{"t", {5, 5, 5, 5, 5}}}), {{"Time", "t"}}).has_value());
    const auto ref = run("WEIBULL", book({{"t", {3, 5, 8, 12, 20}}}), {{"Time", "t"}});
    for (double unit : {1e-12, 1e12}) {
        const auto w = run("WEIBULL", book({{"t", {3 * unit, 5 * unit, 8 * unit, 12 * unit, 20 * unit}}}), {{"Time", "t"}});
        CHECK(w.scalars.at("shape") == Approx(ref.scalars.at("shape")).epsilon(1e-8));
        CHECK(w.scalars.at("scale") == Approx(ref.scalars.at("scale") * unit).epsilon(1e-8));
    }
    // A threshold of 100 on data shifted by 100
    const auto th = run("WEIBULL", book({{"t", {103, 105, 108, 112, 120}}}), {{"Time", "t"}}, {{"Threshold", 100}});
    CHECK(th.scalars.at("shape") == Approx(ref.scalars.at("shape")).epsilon(1e-8));
}

TEST_CASE("Kaplan-Meier without failures stays at 1", "[proc_forecast_life][LIFETABLE_TIME]") {
    const auto out = run("LIFETABLE_TIME", book({{"t", {1, 2, 3}}, {"c", {1, 1, 1}}}), {{"Time", "t"}, {"Censoring", "c"}});
    CHECK(out.scalars.at("final_survival") == 1.0);
}

// ---- Regression --------------------------------------------------------------------------------

TEST_CASE("Cox regression ties, collinearity and separation", "[proc_forecast_life][COXPH]") {
    std::vector<double> twice;
    for (double z : kCoxZ) twice.push_back(2 * z);
    const auto db = book({{"t", kCoxT}, {"c", kCoxC}, {"z", kCoxZ}, {"z2", twice}});
    const std::map<std::string, std::string> in = {{"Time", "t"}, {"Censoring", "c"}, {"Predictors", "z"}};
    const auto br = run("COXPH", db, in);
    CHECK(br.scalars.at("beta_1") == Approx(0.98444195).epsilon(1e-6));  // statsmodels
    CHECK(br.scalars.at("log_likelihood") == Approx(-14.557611769).epsilon(1e-8));
    CHECK(cell(br, "coefficients", 0, "Std. Error") == Approx(0.5279756).epsilon(1e-6));
    const auto ef = run("COXPH", db, in, {{"Ties", "Efron"}});
    CHECK(ef.scalars.at("beta_1") == Approx(1.07143845).epsilon(1e-6));  // statsmodels
    CHECK(ef.scalars.at("log_likelihood") == Approx(-13.768875329).epsilon(1e-8));

    auto both = in;
    both["Predictors"] = "z,z2";
    const auto col = run("COXPH", db, both);
    CHECK(col.find_table("coefficients")->rows.size() == 1);
    CHECK(col.scalars.at("beta_1") == Approx(br.scalars.at("beta_1")));
    CHECK_FALSE(col.warnings.empty());

    // The group that fails first fails completely before the other: the estimate is infinite
    const auto sep = run("COXPH", book({{"t", {1, 2, 3, 4, 5, 6}}, {"g", {1, 1, 1, 0, 0, 0}}}), {{"Time", "t"}, {"Predictors", "g"}});
    CHECK_FALSE(sep.warnings.empty());
    CHECK(std::isnan(cell(sep, "coefficients", 0, "Std. Error")));
}

TEST_CASE("Life regression matches SciPy and drops redundant predictors", "[proc_forecast_life][LIFEREG]") {
    std::vector<double> twice;
    for (double z : kCoxZ) twice.push_back(2 * z);
    auto db = book({{"t", kCoxT}, {"c", kCoxC}, {"z", kCoxZ}, {"z2", twice}, {"one", std::vector<double>(12, 3.0)}});
    const auto a = run("LIFEREG", db, {{"Time", "t"}, {"Censoring", "c"}, {"Predictors", "z"}});
    CHECK(a.scalars.at("intercept") == Approx(1.9127664).epsilon(1e-5));  // SciPy maximum likelihood
    CHECK(a.scalars.at("slope_1") == Approx(-0.48156174).epsilon(1e-5));
    CHECK(a.scalars.at("scale") == Approx(0.43841605).epsilon(1e-5));
    const auto b = run("LIFEREG", db, {{"Time", "t"}, {"Censoring", "c"}, {"Predictors", "z,z2,one"}});
    CHECK(b.scalars.at("slope_1") == Approx(a.scalars.at("slope_1")).epsilon(1e-6));
    CHECK(b.scalars.at("lr_pvalue") == Approx(a.scalars.at("lr_pvalue")).epsilon(1e-6));  // one degree of freedom
    CHECK(b.warnings.size() >= 2);

    // A text predictor enters through its levels. Without censoring and with one factor the
    // lognormal model reproduces the group means of ln t.
    DataBook txt;
    txt.active_sheet().add_column(Column::make_numeric("t", {1, 4, 2, 8}));
    txt.active_sheet().add_column(Column::make_text("g", {"a", "a", "b", "b"}));
    const auto g = run("LIFEREG", txt, {{"Time", "t"}, {"Predictors", "g"}}, {{"Distribution", "Lognormal"}});
    CHECK(g.scalars.at("intercept") == Approx(std::log(2.0)).epsilon(1e-6));
    CHECK(g.scalars.at("slope_1") == Approx(std::log(2.0)).epsilon(1e-6));
}

// ---- Reliability -------------------------------------------------------------------------------

TEST_CASE("Interval life tables are sorted and validated", "[proc_forecast_life][LIFETABLE_INT]") {
    const std::map<std::string, std::string> in = {{"Upper", "u"}, {"Failures", "d"}};
    const auto a = run("LIFETABLE_INT", book({{"u", {1, 2, 3}}, {"d", {2, 3, 5}}}), in);
    const auto b = run("LIFETABLE_INT", book({{"u", {3, 1, 2}}, {"d", {5, 2, 3}}}), in);
    for (size_t i = 0; i < 3; ++i) {
        CHECK(cell(a, "life_table", i, "S(end)") == Approx(cell(b, "life_table", i, "S(end)")).margin(1e-12));
        CHECK(cell(b, "life_table", i, "Upper") == Approx(static_cast<double>(i + 1)));
    }
    CHECK(cell(b, "life_table", 0, "S(start)") == 1.0);
    CHECK_FALSE(try_run("LIFETABLE_INT", book({{"u", {1, 2, 3}}, {"d", {2, -3, 5}}}), in).has_value());
}

TEST_CASE("Repairable interval data survive reordering and blanks", "[proc_forecast_life][REPAIRABLE_INT]") {
    std::vector<double> d = {23, 9, 12, 19, 23, 16, 4, 2, 8, 7, 8, 12, 9, 19, 17, 24, 13, 23, 9};
    std::vector<double> u = generate(18, [](double i) { return 5000 * (i + 1); });
    u.push_back(93500);
    const std::map<std::string, std::string> in = {{"Upper", "u"}, {"Failures", "d"}};
    const auto a = run("REPAIRABLE_INT", book({{"u", u}, {"d", d}}), in);
    CHECK(a.scalars.at("total_failures") == 257.0);
    CHECK(a.scalars.at("beta") == Approx(0.94206).epsilon(1e-4));
    auto ur = u, dr = d;
    std::reverse(ur.begin(), ur.end());
    std::reverse(dr.begin(), dr.end());
    const auto b = run("REPAIRABLE_INT", book({{"u", ur}, {"d", dr}}), in);
    CHECK(b.scalars.at("total_failures") == 257.0);
    CHECK(b.scalars.at("beta") == Approx(a.scalars.at("beta")).epsilon(1e-9));
    d[3] = kNaN;
    const auto c = run("REPAIRABLE_INT", book({{"u", u}, {"d", d}}), in);
    CHECK(c.scalars.at("total_failures") == 238.0);
    CHECK_FALSE(c.warnings.empty());
}

TEST_CASE("Power-law process and trend test for failure-truncated data", "[proc_forecast_life][REPAIRABLE_TIME]") {
    const auto even = run("REPAIRABLE_TIME", book({{"t", {10, 20, 30, 40, 50, 60, 70, 80, 90, 100}}}), {{"Time", "t"}});
    CHECK(even.scalars.at("laplace_u") == Approx(0.0).margin(1e-12));  // evenly spaced: no trend
    const std::vector<double> late = {99, 99.5, 99.8, 99.9, 100};
    double s = 0.0;
    for (double t : late) s += std::log(100.0 / t);
    CHECK(run("REPAIRABLE_TIME", book({{"t", late}}), {{"Time", "t"}}).scalars.at("beta") == Approx(5.0 / s).epsilon(1e-6));
}

TEST_CASE("Demonstration test plans reach their confidence", "[proc_forecast_life][RELDEMO]") {
    const DataBook none;
    const auto spec = run("RELDEMO", none, {}, {{"Distribution", "Weibull"}, {"WeibullShape", 1.5}, {"Reliability", 0.9},
                                                {"MissionTime", 1000}, {"TestTime", 250}, {"AllowedFailures", 0}});
    CHECK(spec.scalars.at("sample_size") == 228.0);  // spec
    const auto given = run("RELDEMO", none, {}, {{"Distribution", "Weibull"}, {"WeibullShape", 1.5}, {"Reliability", 0.8},
                                                 {"MissionTime", 1000}, {"SampleSize", 20}, {"AllowedFailures", 3}, {"TestTime", 0}});
    CHECK(given.scalars.at("achieved_confidence") == Approx(95.0).epsilon(1e-6));
    // Without failures n units must each survive with probability 0.05^(1/n)
    const auto zero = run("RELDEMO", none, {}, {{"Distribution", "Weibull"}, {"WeibullShape", 2.0}, {"Reliability", 0.9},
                                                {"MissionTime", 100}, {"SampleSize", 10}, {"AllowedFailures", 0}, {"TestTime", 0}});
    CHECK(zero.scalars.at("test_time") == Approx(100 * std::sqrt(std::log(0.05) / 10 / std::log(0.9))).epsilon(1e-9));
    CHECK_FALSE(try_run("RELDEMO", none, {}, {{"Distribution", "Weibull"}, {"TestTime", 0}}).has_value());
    CHECK_FALSE(try_run("RELDEMO", none, {}, {{"Distribution", "Weibull"}, {"SampleSize", 2}, {"AllowedFailures", 3}}).has_value());
}

TEST_CASE("Shelf life is that of the worst batch", "[proc_forecast_life][STABILITY]") {
    DataBook db = book({{"t", {0, 3, 6, 9, 12, 18, 24, 0, 3, 6, 9, 12, 18, 24, 0, 3, 6, 9, 12, 18, 24}},
                        {"y", {100.2, 99.15, 98.8, 97.55, 97.1, 95.2, 94.1, 96.8, 96.55, 95.4, 94.95, 93.7, 92.6, 91.0,
                               102.1, 101.05, 100.7, 99.75, 98.9, 97.8, 95.8}}});
    std::vector<std::string> b;
    for (const char* n : {"A", "B", "C"}) b.insert(b.end(), 7, n);
    db.active_sheet().add_column(Column::make_text("batch", b));
    const auto out = run("STABILITY", db, {{"Time", "t"}, {"Response", "y"}, {"Batch", "batch"}}, {{"LowerSpec", 90}});
    CHECK(out.scalars.at("p_equal_slopes") == Approx(0.874534).epsilon(1e-5));  // statsmodels ANCOVA
    CHECK(out.scalars.at("shelf_life") == Approx(26.9068).epsilon(1e-4));       // parallel lines, batch B

    CHECK_FALSE(try_run("STABILITY", book({{"t", {6, 6, 6, 6}}, {"y", {99, 98, 97, 96}}}), {{"Time", "t"}, {"Response", "y"}}).has_value());
}

TEST_CASE("The exponential gap test uses the estimated-rate null distribution", "[proc_forecast_life][POINTPROC]") {
    // The 14 gaps between events; D from statsmodels, p from 200000 NumPy simulations of 14 gaps
    const auto out = run("POINTPROC", book({{"t", {0.3, 1.5, 2.2, 4.7, 4.8, 5.7, 7.5, 7.9, 11.0, 11.6, 11.8, 12.9, 13.4, 15.0, 15.8}}}), {{"Time", "t"}});
    CHECK(out.scalars.at("ks_exp_stat") == Approx(0.1603662).epsilon(1e-4));
    CHECK(out.scalars.at("ks_exp_p") == Approx(0.6465).margin(0.02));
    CHECK_FALSE(try_run("POINTPROC", book({{"t", {1, 2, 3, 9}}}), {{"Time", "t"}}, {{"EndTime", 5}}).has_value());
}

// ---- Time series -------------------------------------------------------------------------------

TEST_CASE("Gaps in a series keep their place in time", "[proc_forecast_life][timeseries]") {
    auto y = generate(40, [](double i) { return std::vector<double>{0, 10, 0, -10}[static_cast<size_t>(i) % 4]; });
    y[5] = y[18] = y[31] = kNaN;
    const auto db = book({{"y", y}});
    const auto desc = run("TSDESCRIBE", db, {{"Data", "y"}});
    CHECK(desc.scalars.at("n") == 40.0);
    CHECK(desc.scalars.at("dominant_frequency") == Approx(0.25));
    CHECK_FALSE(desc.warnings.empty());
    const auto dec = run("TSDECOMP", db, {{"Data", "y"}}, {{"SeasonLength", 4}});
    CHECK(cell(dec, "seasonal_indices", 1, "Index") == Approx(10.0).margin(1.5));
    CHECK(cell(dec, "seasonal_indices", 3, "Index") == Approx(-10.0).margin(1.5));
}

TEST_CASE("Saved series have the length of the sheet", "[proc_forecast_life][timeseries]") {
    auto y = generate(30, [](double i) { return 50 + i + 5 * std::sin(i * std::numbers::pi / 2); });
    y[0] = y[1] = y[29] = kNaN;
    y[10] = kNaN;
    const auto db = book({{"y", y}});
    const std::vector<std::pair<std::string, json>> runs = {{"TSSMOOTH", {{"Method", "SES"}}},
                                                            {"TSDECOMP", {{"SeasonLength", 4}}},
                                                            {"X13ARIMASEATS", {{"SeasonLength", 4}, {"HendersonLength", "9"}, {"Method", "X11Filters"}}}};
    for (const auto& [id, opt] : runs) {
        const auto out = run(id, db, {{"Data", "y"}}, opt);
        REQUIRE_FALSE(out.saveable_columns.empty());
        for (const auto& sc : out.saveable_columns) {
            INFO(id << " " << sc.key);
            REQUIRE(sc.column.size() == 30);
            CHECK(std::isnan(sc.column.as_double(0)));
            CHECK(std::isnan(sc.column.as_double(29)));
            CHECK(std::isfinite(sc.column.as_double(15)));
        }
    }
}

TEST_CASE("Differencing removes trend and season exactly", "[proc_forecast_life][TSDESCRIBE]") {
    const auto y = generate(48, [](double i) { return 3 * i + 7 * std::cos(2 * std::numbers::pi * i / 12) + (static_cast<int>(i) % 5 == 0 ? 1.0 : 0.0); });
    const auto db = book({{"y", y}});
    CHECK(run("TSDESCRIBE", db, {{"Data", "y"}}, {{"SeasonalPeriod", 12}}).scalars.at("n") == 36.0);
    CHECK(run("TSDESCRIBE", db, {{"Data", "y"}}, {{"SeasonalPeriod", 12}}).scalars.at("mean") == Approx(36.0).margin(0.2));
    CHECK(run("TSDESCRIBE", db, {{"Data", "y"}}, {{"SeasonalPeriod", 12}, {"DiffOrder", 1}}).scalars.at("n") == 35.0);
}

TEST_CASE("Seasonal adjustment is exact for a pure seasonal pattern, partial years included", "[proc_forecast_life][X13ARIMASEATS]") {
    const std::vector<double> pattern = {.7, .8, .9, 1, 1.1, 1.2, 1.3, 1.2, 1.1, 1, .9, .8};
    for (size_t n : {60u, 63u, 66u}) {
        const auto y = generate(n, [&](double i) { return 100 * pattern[static_cast<size_t>(i) % 12]; });
        const auto out = run("X13ARIMASEATS", book({{"y", y}}), {{"Data", "y"}}, {{"Method", "X11Filters"}});
        for (size_t i = 0; i < n; ++i) {
            CHECK(cell(out, "components", i, "Seasonal Factor") == Approx(pattern[i % 12]).epsilon(1e-9));
            CHECK(cell(out, "components", i, "Seasonally Adjusted") == Approx(100.0).epsilon(1e-9));
        }
    }
    // The I/C ratio does not depend on the units
    const auto noisy = generate(72, [&](double i) { return (100 + i + 3 * std::sin(i * 1.7)) * pattern[static_cast<size_t>(i) % 12]; });
    std::vector<double> scaled;
    for (double v : noisy) scaled.push_back(1000 * v);
    CHECK(run("X13ARIMASEATS", book({{"y", noisy}}), {{"Data", "y"}}, {{"Method", "X11Filters"}}).scalars.at("ic_ratio") ==
          Approx(run("X13ARIMASEATS", book({{"y", scaled}}), {{"Data", "y"}}, {{"Method", "X11Filters"}}).scalars.at("ic_ratio")).epsilon(1e-9));
}

TEST_CASE("Multiplicative models need positive data", "[proc_forecast_life][timeseries]") {
    const auto db = book({{"y", generate(24, [](double i) { return std::fmod(i, 4); })}});
    CHECK_FALSE(try_run("TSDECOMP", db, {{"Data", "y"}}, {{"Multiplicative", true}}).has_value());
    CHECK_FALSE(try_run("TSSMOOTH", db, {{"Data", "y"}}, {{"Method", "HoltWinters"}, {"Multiplicative", true}}).has_value());
    CHECK_FALSE(try_run("TSFORECAST", db, {{"Data", "y"}}, {{"Model", "HoltWinters"}, {"Multiplicative", true}}).has_value());
    const auto x = run("X13ARIMASEATS", db, {{"Data", "y"}}, {{"SeasonLength", 4}, {"Method", "X11Filters"}});
    CHECK_FALSE(x.warnings.empty());
}

TEST_CASE("Holt-Winters limits widen with trend and season uncertainty", "[proc_forecast_life][TSFORECAST]") {
    const double a = 0.5, b = 0.3, g = 0.1;
    const auto y = generate(96, [](double i) { return 100 + 0.5 * i + 8 * std::sin(i * std::numbers::pi / 6) + 2 * std::sin(i * i); });
    const auto out = run("TSFORECAST", book({{"y", y}}), {{"Data", "y"}}, {{"Model", "HoltWinters"}, {"SeasonLength", 12}, {"Alpha", a},
                                                                           {"Beta", b}, {"Gamma", g}, {"Horizon", 24}});
    const auto width = [&](size_t h) { return cell(out, "forecasts", h - 1, "Upper PI") - cell(out, "forecasts", h - 1, "Lower PI"); };
    // var_h / var_1 = 1 + sum c_j^2 with c_j = alpha (1 + j beta) + gamma (1 - alpha) [j a multiple of 12]
    for (size_t h : {2u, 6u, 12u, 13u, 24u}) {
        double v = 1.0;
        for (size_t j = 1; j < h; ++j) v += std::pow(a * (1 + static_cast<double>(j) * b) + (j % 12 == 0 ? g * (1 - a) : 0.0), 2);
        INFO("h = " << h);
        CHECK(width(h) / width(1) == Approx(std::sqrt(v)).epsilon(1e-9));
    }
}

TEST_CASE("Simple forecast models give their textbook forecasts", "[proc_forecast_life][TSFORECAST]") {
    const std::vector<double> y = {3, 5, 4, 8, 7, 9, 12, 10};
    const auto f = [&](const char* model) { return run("TSFORECAST", book({{"y", y}}), {{"Data", "y"}}, {{"Model", model}, {"Horizon", 2}}); };
    CHECK(f("Mean").scalars.at("forecast_last") == Approx(7.25));
    CHECK(f("RandomWalk").scalars.at("forecast_last") == Approx(10.0));
    CHECK(f("RandomWalkDrift").scalars.at("forecast_last") == Approx(12.0));  // 10 + 2 * (10 - 3) / 7
    // Least squares line through (1,3) ... (8,10): slope 49/42, mean 7.25 at 4.5
    CHECK(f("LinearTrend").scalars.at("forecast_1") == Approx(7.25 + 4.5 * 49.0 / 42.0));
    // The mean absolute percentage error of the random walk, by hand
    const auto rw = f("RandomWalk");
    double mae = 0.0;
    for (size_t i = 1; i < y.size(); ++i) mae += std::abs(y[i] - y[i - 1]) / 7.0;
    CHECK(rw.scalars.at("mae") == Approx(mae));
    CHECK(rw.find_table("comparison") != nullptr);
    // Withheld values are predicted from the coefficients of the first part
    const auto held = run("TSFORECAST", book({{"y", y}}), {{"Data", "y"}}, {{"Model", "Mean"}, {"HoldOut", 2}});
    CHECK(held.scalars.at("validation_mae") == Approx((6.0 + 4.0) / 2.0));  // mean of the first six is 6
}

TEST_CASE("Alpha = 0 optimises all Holt-Winters weights", "[proc_forecast_life][TSSMOOTH]") {
    const auto y = generate(60, [](double i) { return 20 + 0.8 * i + 6 * std::sin(i * std::numbers::pi / 2) + 2 * std::sin(i * 2.3); });
    const auto db = book({{"y", y}});
    const auto best = run("TSSMOOTH", db, {{"Data", "y"}}, {{"Method", "HoltWinters"}, {"Alpha", 0}});
    for (double a : {0.1, 0.2, 0.5}) {
        for (double b : {0.05, 0.1, 0.3}) {
            const auto fixed = run("TSSMOOTH", db, {{"Data", "y"}}, {{"Method", "HoltWinters"}, {"Alpha", a}, {"Beta", b}});
            CHECK(best.scalars.at("rmse") <= fixed.scalars.at("rmse") * (1 + 1e-6));
        }
    }
}

// ---- Simulation --------------------------------------------------------------------------------

TEST_CASE("Random number parameters are validated", "[proc_forecast_life][MC_RNG]") {
    const DataBook none;
    const std::vector<json> bad = {{{"Distribution", "Exponential"}, {"Param1", -2}},
                                   {{"Distribution", "Uniform"}, {"Param1", 5}, {"Param2", 1}},
                                   {{"Distribution", "Triangular"}, {"Param1", 5}, {"Param2", 1}, {"Param3", 0}},
                                   {{"Distribution", "Gamma"}, {"Param1", -1}},
                                   {{"Distribution", "Normal"}, {"Param2", -1}},
                                   {{"Distribution", "Binomial"}, {"Param2", 1.5}},
                                   {{"N", 0}}, {{"N", 1e12}}};
    for (const auto& o : bad) {
        INFO(o.dump());
        CHECK_FALSE(try_run("MC_RNG", none, {}, o).has_value());
    }
    // Empty parameters mean the usual ones: binomial n = 10, p = 0.5
    const auto b = run("MC_RNG", none, {}, {{"Distribution", "Binomial"}, {"N", 20000}});
    CHECK(b.scalars.at("mean") == Approx(5.0).margin(0.06));
    CHECK(b.scalars.at("stddev") == Approx(std::sqrt(2.5)).margin(0.05));
    // Mean of an exponential distribution with rate 4
    CHECK(run("MC_RNG", none, {}, {{"Distribution", "Exponential"}, {"Param1", 4}, {"N", 40000}}).scalars.at("mean") == Approx(0.25).margin(0.006));
}

TEST_CASE("Monte Carlo spec limits may be zero or absent", "[proc_forecast_life][MC_GENERAL]") {
    const DataBook none;
    // X1 - X2 with equal distributions: P(Y > 0) = 1/2
    const json base = {{"Model", "Difference"}, {"X1P1", 5}, {"X1P2", 1}, {"X2P1", 5}, {"X2P2", 1}, {"N", 40000}, {"CheckSpecs", true}};
    auto o = base;
    o["UpperSpec"] = 0;
    CHECK(run("MC_GENERAL", none, {}, o).scalars.at("prob_oos") == Approx(0.5).margin(0.01));
    CHECK_FALSE(try_run("MC_GENERAL", none, {}, base).has_value());
    o = base;
    o["X1P2"] = -1;
    o["UpperSpec"] = 0;
    CHECK_FALSE(try_run("MC_GENERAL", none, {}, o).has_value());
    CHECK_FALSE(try_run("MC_GENERAL", none, {}, {{"Model", "Nope"}}).has_value());
    // Three inputs from a script: 1 + 2 + 3
    const json inputs = {{{"name", "a"}, {"dist", "normal"}, {"p1", 1}, {"p2", 0}}, {{"name", "b"}, {"dist", "normal"}, {"p1", 2}, {"p2", 0}},
                         {{"name", "c"}, {"dist", "normal"}, {"p1", 3}, {"p2", 0}}};
    const auto three = run("MC_GENERAL", none, {}, {{"Inputs", inputs.dump()}, {"Model", "LinearSum"}});
    CHECK(three.scalars.at("mean") == Approx(6.0));
    for (const auto& w : three.warnings) CHECK(w.find("declared") == std::string::npos);
}

TEST_CASE("Simulated ARIMA paths continue the data", "[proc_forecast_life][MC_ARIMA]") {
    // y = i^2 has constant second differences, so d = 2 continues it exactly
    const auto db = book({{"y", generate(30, [](double i) { return i * i; })}});
    const auto out = run("MC_ARIMA", db, {{"Data", "y"}}, {{"DiffOrder", 2}, {"Horizon", 2}});
    CHECK(cell(out, "quantiles", 0, "Mean") == Approx(900.0));
    CHECK(cell(out, "quantiles", 1, "Mean") == Approx(961.0));
    CHECK_FALSE(try_run("MC_ARIMA", book({{"y", {1, 2, 3}}}), {{"Data", "y"}}).has_value());
    CHECK_FALSE(try_run("MC_ARIMA", DataBook{}, {}, {{"ARCoeffs", "0.5,x"}}).has_value());
    const auto rw = run("MC_ARIMA", DataBook{}, {}, {{"ARCoeffs", "1"}, {"Constant", 0.1}, {"Horizon", 3}});
    CHECK(std::abs(rw.scalars.at("final_mean")) < 2.0);  // starts at 0, not at 100000
    CHECK_FALSE(rw.warnings.empty());
    // One number is a list of one coefficient
    const auto ar = run("MC_ARIMA", DataBook{}, {}, {{"ARCoeffs", 0.2}, {"Horizon", 50}, {"Paths", 20000}});
    const double sd = 1.0 / std::sqrt(1 - 0.04);
    CHECK((ar.scalars.at("final_p95") - ar.scalars.at("final_p5")) / (2 * 1.644854) == Approx(sd).epsilon(0.03));
}

TEST_CASE("Impossible covariance matrices are refused", "[proc_forecast_life][MVNORM_RNG]") {
    const DataBook none;
    CHECK_FALSE(try_run("MVNORM_RNG", none, {}, {{"Covariance", "1,2,2,1"}}).has_value());
    CHECK_FALSE(try_run("MVNORM_RNG", none, {}, {{"Covariance", "1,0.9,0.1,1"}}).has_value());
    CHECK_FALSE(try_run("MVNORM_RNG", none, {}, {{"Covariance", "1,a,0,1"}}).has_value());
    CHECK(run("MVNORM_RNG", none, {}, {{"Covariance", "1,1,1,1"}}).scalars.at("sample_corr_12") == Approx(1.0).epsilon(1e-6));
}

TEST_CASE("Kriging is unit free, honours duplicates and fits its variogram", "[proc_forecast_life][KRIGING]") {
    std::vector<double> x, y, z, small;
    for (int i = 0; i < 7; ++i) {
        for (int j = 0; j < 7; ++j) {
            x.push_back(10.0 * i);
            y.push_back(10.0 * j);
            z.push_back(20 + 6 * std::sin(0.7 * i) + 4 * std::cos(0.9 * j));
            small.push_back(1e-6 * z.back());
        }
    }
    const std::map<std::string, std::string> in = {{"X", "x"}, {"Y", "y"}, {"Z", "z"}};
    const auto a = run("KRIGING", book({{"x", x}, {"y", y}, {"z", z}}), in);
    const auto b = run("KRIGING", book({{"x", x}, {"y", y}, {"z", small}}), in);
    CHECK(b.scalars.at("range") == Approx(a.scalars.at("range")).epsilon(1e-4));
    CHECK(b.scalars.at("max_var") == Approx(1e-12 * a.scalars.at("max_var")).epsilon(1e-3));
    CHECK(a.scalars.at("cv_rmse") < 3.0);  // the data vary by about 5
    CHECK(a.find_plot("variogram_plot") != nullptr);

    // The centre point measured twice, 1 below and 1 above: the prediction there is the mean
    auto x2 = x, y2 = y, z2 = z;
    x2.push_back(30);
    y2.push_back(30);
    z2.push_back(z[24] + 1);
    z2[24] -= 1;
    const auto d = run("KRIGING", book({{"x", x2}, {"y", y2}, {"z", z2}}), in, {{"Sill", 40}, {"Range", 30}});
    CHECK(d.scalars.at("center_pred") == Approx(z[24]).epsilon(1e-6));
    CHECK_FALSE(d.warnings.empty());
    CHECK_FALSE(try_run("KRIGING", book({{"x", {1, 1, 1, 1, 1}}, {"y", {2, 2, 2, 2, 2}}, {"z", {1, 2, 3, 4, 5}}}), in).has_value());
}

TEST_CASE("Kriging of many points uses neighbourhoods", "[proc_forecast_life][KRIGING]") {
    std::vector<double> x, y, z;
    for (int i = 0; i < 1500; ++i) {
        x.push_back(std::fmod(i * 61.803398875, 100.0));
        y.push_back(std::fmod(i * 41.421356237, 100.0));
        z.push_back(std::sin(x.back() / 15) + std::cos(y.back() / 20));
    }
    const auto db = book({{"x", x}, {"y", y}, {"z", z}});
    const std::map<std::string, std::string> in = {{"X", "x"}, {"Y", "y"}, {"Z", "z"}};
    const auto out = run("KRIGING", db, in, {{"Sill", 1}, {"Range", 40}});
    CHECK(out.scalars.at("center_pred") == Approx(std::sin(50.0 / 15) + std::cos(50.0 / 20)).margin(0.02));
}

TEST_CASE("Long kriging runs stop when cancelled", "[proc_forecast_life][KRIGING]") {
    ProcedureRequest req;
    req.inputs = {{"X", "x"}, {"Y", "y"}, {"Z", "z"}};
    st::core::JobContext job;
    job.request_cancel();
    const auto db = book({{"x", {0, 1, 0, 1, 2}}, {"y", {0, 0, 1, 1, 2}}, {"z", {1, 2, 3, 4, 6}}});
    const auto res = execute_procedure(*registry().find("KRIGING"), db, req, job);
    REQUIRE_FALSE(res.has_value());
    CHECK(res.error().code == st::core::ErrorCode::Cancelled);
}

TEST_CASE("Misspelled optional columns are errors", "[proc_forecast_life][inputs]") {
    const auto db = book({{"t", {1, 2, 3, 4, 5}}, {"y", {99, 98, 97, 96, 95}}, {"d", {1, 2, 1, 3, 2}}});
    CHECK_FALSE(try_run("REPAIRABLE_TIME", db, {{"Time", "t"}, {"SystemID", "nope"}}).has_value());
    CHECK_FALSE(try_run("REPAIRABLE_INT", db, {{"Upper", "t"}, {"Failures", "d"}, {"Units", "nope"}}).has_value());
    CHECK_FALSE(try_run("LIFETABLE_INT", db, {{"Upper", "t"}, {"Failures", "d"}, {"Censored", "nope"}}).has_value());
    CHECK_FALSE(try_run("STABILITY", db, {{"Time", "t"}, {"Response", "y"}, {"Batch", "nope"}}).has_value());
}

TEST_CASE("A rising response never reaches the lower limit", "[proc_forecast_life][STABILITY]") {
    const auto out = run("STABILITY", book({{"t", {0, 6, 12, 18, 24}}, {"y", {95, 96.1, 96.9, 98.2, 99}}}), {{"Time", "t"}, {"Response", "y"}}, {{"LowerSpec", 90}});
    CHECK(out.analysis_summary.find("not reached") != std::string::npos);
}

// ---- Declarations ------------------------------------------------------------------------------

TEST_CASE("Procedures declare every option they read", "[proc_forecast_life][options]") {
    // execute_procedure adds a warning for undeclared options; the defaults must be accepted as such
    for (const auto& meta : registry().list_all()) {
        INFO(meta.id);
        const auto proc = registry().find(meta.id);
        json all = json::object();
        for (const auto& o : proc->options()) {
            if (!o.default_value.is_null()) all[o.key] = o.default_value;
        }
        const auto res = try_run(meta.id, DataBook{}, {}, all);
        if (proc->inputs().empty()) CHECK(res.has_value());
        if (!res) CHECK(res.error().message.find("Option") == std::string::npos);
    }
}
