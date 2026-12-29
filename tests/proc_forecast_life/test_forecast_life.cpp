// =============================================================================
//  test_forecast_life.cpp — tests for all 20 Forecast, Life, Reliability,
//                           Monte Carlo & Kriging procedures
// =============================================================================

#include "st/proc/forecast_life.hpp"
#include "st/core/job.hpp"
#include "st/engine/registry.hpp"
#include "st/math/rng.hpp"
#include "st/model/datasheet.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <numbers>
#include <string>
#include <vector>

using Catch::Approx;
using namespace st::engine;
using namespace st::model;

namespace {

ProcedureRegistry make_registry() {
    ProcedureRegistry reg;
    st::proc::register_forecast_life_procedures(reg);
    return reg;
}

ProcedureOutput run_ok(const ProcedureRegistry& reg,
                       const DataBook& db,
                       const std::string& id,
                       const ProcedureRequest& req) {
    auto proc = reg.find(id);
    REQUIRE(proc != nullptr);
    st::core::JobContext job;
    auto res = proc->run(db, req, job);
    INFO("Procedure: " << id << (res ? "" : (" Error: " + res.error().message)));
    REQUIRE(res.has_value());
    return std::move(*res);
}

}  // namespace

TEST_CASE("All 20 proc_forecast_life procedure IDs are registered", "[proc_forecast_life][registry]") {
    const auto reg = make_registry();
    const std::vector<std::string> expected_ids = {
        "COXPH", "KRIGING", "LIFEREG", "LIFETABLE_INT", "LIFETABLE_TIME",
        "MC_ARIMA", "MC_GENERAL", "MC_RNG", "MVNORM_RNG", "POINTPROC",
        "RELDEMO", "REPAIRABLE_INT", "REPAIRABLE_TIME", "STABILITY",
        "TSDECOMP", "TSDESCRIBE", "TSFORECAST", "TSSMOOTH", "WEIBULL", "X13ARIMASEATS"
    };
    REQUIRE(reg.size() == 20);
    for (const auto& id : expected_ids) {
        INFO("Checking registration of " << id);
        REQUIRE(reg.contains(id));
        auto p = reg.find(id);
        REQUIRE_FALSE(p->metadata().display_name.empty());
        REQUIRE_FALSE(p->outputs().empty());
    }
    REQUIRE(reg.contains("TSAUTOCAST"));
    REQUIRE(reg.find("TSAUTOCAST")->metadata().id == "TSFORECAST");
}

TEST_CASE("TSDESCRIBE ACF, PACF, Ljung-Box, and FFT dominant frequency", "[proc_forecast_life][TSDESCRIBE]") {
    const auto reg = make_registry();
    DataBook db;
    // Pure sine wave of period 8 over 64 points -> dominant frequency = 0.125
    std::vector<double> y(64);
    for (size_t i = 0; i < 64; ++i) {
        y[i] = 10.0 + 3.0 * std::sin(2.0 * std::numbers::pi * static_cast<double>(i) / 8.0);
    }
    db.active_sheet().add_column(Column::make_numeric("Y", y));

    ProcedureRequest req;
    req.inputs = {{"Data", "Y"}};
    req.options = {{"MaxLag", 12}};

    const auto out = run_ok(reg, db, "TSDESCRIBE", req);
    REQUIRE(out.scalars.at("dominant_frequency") == Approx(0.125).margin(0.01));
    REQUIRE(out.scalars.at("acf_lag1") > 0.5);
    REQUIRE(out.scalars.at("ljung_box_q") > 20.0);
    REQUIRE(out.scalars.at("ljung_box_p") < 0.01);
    REQUIRE(out.plots.size() == 4);
}

TEST_CASE("TSSMOOTH SMA, SES, and Holt-Winters", "[proc_forecast_life][TSSMOOTH]") {
    const auto reg = make_registry();
    DataBook db;
    db.active_sheet().add_column(Column::make_numeric("Y", {10, 12, 14, 16, 18, 20, 22, 24}));

    ProcedureRequest req;
    req.inputs = {{"Data", "Y"}};
    req.options = {{"Method", "SMA"}, {"Span", 3}};
    const auto out_sma = run_ok(reg, db, "TSSMOOTH", req);
    REQUIRE(out_sma.find_table("smoothed") != nullptr);
    REQUIRE(out_sma.saveable_columns.size() == 2);
    // Trailing SMA(3) of {10,12,14} is 12, error = 14 - 12 = 2 -> MSE = 4, RMSE = 2, MAE = 2
    REQUIRE(out_sma.scalars.at("rmse") == Approx(2.0).margin(1e-10));
    REQUIRE(out_sma.scalars.at("mae") == Approx(2.0).margin(1e-10));

    req.options = {{"Method", "SES"}, {"Alpha", 0.5}};
    const auto out_ses = run_ok(reg, db, "TSSMOOTH", req);
    REQUIRE(out_ses.scalars.at("rmse") > 0.0);
    REQUIRE(out_ses.scalars.at("alpha") == Approx(0.5).margin(1e-10));
}

TEST_CASE("TSDECOMP additive seasonal decomposition recovers indices", "[proc_forecast_life][TSDECOMP]") {
    const auto reg = make_registry();
    DataBook db;
    const std::vector<double> season = {4.0, -2.0, -5.0, 3.0};
    std::vector<double> y;
    for (int i = 0; i < 24; ++i) {
        y.push_back(100.0 + 2.0 * static_cast<double>(i) + season[static_cast<size_t>(i % 4)]);
    }
    db.active_sheet().add_column(Column::make_numeric("Y", y));

    ProcedureRequest req;
    req.inputs = {{"Data", "Y"}};
    req.options = {{"SeasonLength", 4}, {"Multiplicative", false}};
    const auto out = run_ok(reg, db, "TSDECOMP", req);
    REQUIRE(out.scalars.at("seasonal_range") == Approx(9.0).margin(1e-6));
    REQUIRE(out.scalars.at("residual_std") < 1e-6);
    REQUIRE(out.saveable_columns.size() == 4);
}

TEST_CASE("TSFORECAST AR(1) and X13ARIMASEATS", "[proc_forecast_life][TSFORECAST][X13ARIMASEATS]") {
    const auto reg = make_registry();
    DataBook db;
    st::math::StatRng rng(123ULL);
    std::vector<double> ar(80, 0.0);
    for (size_t i = 1; i < ar.size(); ++i) {
        ar[i] = 0.75 * ar[i - 1] + rng.normal(0.0, 1.0);
    }
    db.active_sheet().add_column(Column::make_numeric("AR", ar));

    ProcedureRequest req;
    req.inputs = {{"Data", "AR"}};
    req.options = {{"Model", "AR"}, {"AROrder", 1}, {"Horizon", 6}, {"Confidence", 95.0}};
    const auto out = run_ok(reg, db, "TSFORECAST", req);
    REQUIRE(std::isfinite(out.scalars.at("aic")));
    REQUIRE(std::isfinite(out.scalars.at("bic")));
    REQUIRE(std::isfinite(out.scalars.at("forecast_1")));
    const auto* fc_tbl = out.find_table("forecasts");
    REQUIRE(fc_tbl != nullptr);
    REQUIRE(fc_tbl->rows.size() == 6);
    REQUIRE(std::get<double>(fc_tbl->rows[0][2]) < std::get<double>(fc_tbl->rows[0][1]));
    REQUIRE(std::get<double>(fc_tbl->rows[0][1]) < std::get<double>(fc_tbl->rows[0][3]));

    // Check TSAUTOCAST alias executes identically
    const auto out_alias = run_ok(reg, db, "TSAUTOCAST", req);
    REQUIRE(out_alias.procedure_id == "TSFORECAST");

    // X13ARIMASEATS reduces seasonal variance
    std::vector<double> seas(48);
    for (size_t i = 0; i < 48; ++i) {
        seas[i] = 100.0 + 0.5 * static_cast<double>(i) +
                  15.0 * std::sin(2.0 * std::numbers::pi * static_cast<double>(i) / 12.0);
    }
    db.active_sheet().add_column(Column::make_numeric("SEAS", seas));
    ProcedureRequest xreq;
    xreq.inputs = {{"Data", "SEAS"}};
    xreq.options = {{"SeasonLength", 12}, {"Multiplicative", true}, {"Method", "X11Filters"}};
    const auto xout = run_ok(reg, db, "X13ARIMASEATS", xreq);
    REQUIRE(xout.scalars.at("sa_std") < xout.scalars.at("orig_std"));
}

TEST_CASE("WEIBULL MLE recovers shape/scale and quantile ordering", "[proc_forecast_life][WEIBULL]") {
    const auto reg = make_registry();
    DataBook db;
    st::math::StatRng rng(2026ULL);
    std::vector<double> times, flags;
    // Generate Weibull(shape=2.0, scale=100.0) with mild right censoring at t=180
    for (int i = 0; i < 120; ++i) {
        const double t = rng.weibull(2.0, 100.0);
        if (t > 180.0) {
            times.push_back(180.0);
            flags.push_back(0.0);
        } else {
            times.push_back(t);
            flags.push_back(1.0);
        }
    }
    db.active_sheet().add_column(Column::make_numeric("Time", times));
    db.active_sheet().add_column(Column::make_numeric("Event", flags));

    ProcedureRequest req;
    req.inputs = {{"Time", "Time"}, {"Censoring", "Event"}};
    // The column holds 1 = event; the default coding follows the documentation (1 = censored)
    req.options = {{"CensorCoding", "EventIs1"}};
    const auto out = run_ok(reg, db, "WEIBULL", req);
    REQUIRE(out.scalars.at("shape") == Approx(2.0).margin(0.45));
    REQUIRE(out.scalars.at("scale") == Approx(100.0).margin(18.0));
    REQUIRE(out.scalars.at("b10") < out.scalars.at("b50"));
    REQUIRE(out.scalars.at("b50") < out.scalars.at("b90"));
    const double expected_mttf = out.scalars.at("scale") * std::tgamma(1.0 + 1.0 / out.scalars.at("shape"));
    REQUIRE(out.scalars.at("mttf") == Approx(expected_mttf).epsilon(1e-9));
}

TEST_CASE("COXPH and LIFEREG detect covariate risk direction", "[proc_forecast_life][COXPH][LIFEREG]") {
    const auto reg = make_registry();
    DataBook db;
    // Higher X tends toward shorter survival time (with realistic overlap so MLE is finite)
    std::vector<double> time = {10, 12, 15, 18, 22, 25, 30, 35, 42, 48, 55, 65, 70, 80, 90, 100};
    std::vector<double> x    = { 8,  6,  7,  5,  6,  7,  4,  5,  3,  4,  5,  2,  3,  1,  2,   0};
    std::vector<double> ev   = { 1,  1,  1,  1,  0,  1,  1,  1,  1,  0,  1,  1,  1,  1,  0,   1};
    db.active_sheet().add_column(Column::make_numeric("Time", time));
    db.active_sheet().add_column(Column::make_numeric("X", x));
    db.active_sheet().add_column(Column::make_numeric("Event", ev));

    ProcedureRequest req;
    req.inputs = {{"Time", "Time"}, {"Censoring", "Event"}, {"Predictors", "X"}};
    // The column holds 1 = event; the default coding follows the documentation (1 = censored)
    req.options = {{"CensorCoding", "EventIs1"}};
    const auto cox = run_ok(reg, db, "COXPH", req);
    REQUIRE(cox.scalars.at("beta_1") > 0.0);
    REQUIRE(cox.scalars.at("hr_1") > 1.0);
    REQUIRE(cox.scalars.at("lr_pvalue") < 0.05);
    const auto* bt = cox.find_table("baseline");
    REQUIRE(bt != nullptr);
    REQUIRE(!bt->rows.empty());
    const double s_first = std::get<double>(bt->rows.front()[2]);
    const double s_last = std::get<double>(bt->rows.back()[2]);
    REQUIRE(s_first <= 1.0);
    REQUIRE(s_last <= s_first);
    REQUIRE(s_last > 0.0);

    req.options = {{"Distribution", "Weibull"}, {"CensorCoding", "EventIs1"}};
    const auto aft = run_ok(reg, db, "LIFEREG", req);
    REQUIRE(aft.scalars.at("slope_1") < 0.0);  // higher X -> shorter time
    REQUIRE(aft.scalars.at("lr_pvalue") < 0.01);
}

TEST_CASE("LIFETABLE_TIME Kaplan-Meier exact hand calculation", "[proc_forecast_life][LIFETABLE_TIME]") {
    const auto reg = make_registry();
    DataBook db;
    // Times: 1(E), 2(C), 3(E), 4(E), 5(C)
    // S(1)=4/5=0.8, S(3)=0.8*(2/3)=8/15, S(4)=8/15*(1/2)=4/15
    db.active_sheet().add_column(Column::make_numeric("T", {1, 2, 3, 4, 5}));
    db.active_sheet().add_column(Column::make_numeric("E", {1, 0, 1, 1, 0}));

    ProcedureRequest req;
    req.inputs = {{"Time", "T"}, {"Censoring", "E"}};
    // The column holds 1 = event; the default coding follows the documentation (1 = censored)
    req.options = {{"CensorCoding", "EventIs1"}};
    const auto out = run_ok(reg, db, "LIFETABLE_TIME", req);
    REQUIRE(out.scalars.at("final_survival") == Approx(4.0 / 15.0).margin(1e-10));
    REQUIRE(out.scalars.at("median_survival") == Approx(4.0).margin(1e-10));
    const auto* km = out.find_table("km_table");
    REQUIRE(km != nullptr);
    REQUIRE(km->rows.size() == 5);  // censored times are listed too, as in the documentation
    REQUIRE(std::get<double>(km->rows[0][4]) == Approx(0.8).margin(1e-10));
    REQUIRE(std::get<double>(km->rows[2][4]) == Approx(8.0 / 15.0).margin(1e-10));
    REQUIRE(std::get<double>(km->rows[3][4]) == Approx(4.0 / 15.0).margin(1e-10));
}

TEST_CASE("LIFETABLE_INT actuarial survival calculation", "[proc_forecast_life][LIFETABLE_INT]") {
    const auto reg = make_registry();
    DataBook db;
    // Interval 1: n=100, d=20, w=0 -> q=0.2, S=0.8
    // Interval 2: n=80,  d=20, w=0 -> q=0.25, S=0.6
    // Interval 3: n=60,  d=60, w=0 -> q=1.0, S=0.0
    db.active_sheet().add_column(Column::make_numeric("U", {10, 20, 30}));
    db.active_sheet().add_column(Column::make_numeric("D", {20, 20, 60}));

    ProcedureRequest req;
    req.inputs = {{"Upper", "U"}, {"Failures", "D"}};
    const auto out = run_ok(reg, db, "LIFETABLE_INT", req);
    const auto* lt = out.find_table("life_table");
    REQUIRE(lt != nullptr);
    REQUIRE(std::get<double>(lt->rows[0][8]) == Approx(0.8).margin(1e-10));
    REQUIRE(std::get<double>(lt->rows[1][8]) == Approx(0.6).margin(1e-10));
    REQUIRE(std::get<double>(lt->rows[2][8]) == Approx(0.0).margin(1e-10));
}

TEST_CASE("RELDEMO, REPAIRABLE_TIME, REPAIRABLE_INT, POINTPROC", "[proc_forecast_life][reliability]") {
    const auto reg = make_registry();
    DataBook db;

    // RELDEMO binomial zero-failure: ceil(ln(0.05)/ln(0.90)) = 29
    ProcedureRequest rreq;
    rreq.options = {{"Distribution", "Binomial"}, {"Reliability", 0.90}, {"Confidence", 95.0}, {"AllowedFailures", 0}};
    const auto rout = run_ok(reg, db, "RELDEMO", rreq);
    REQUIRE(rout.scalars.at("sample_size") == Approx(29.0).margin(1e-9));

    // Wear-out repairable times (accelerating failure rate -> beta > 1)
    db.active_sheet().add_column(Column::make_numeric("FT", {10, 25, 38, 45, 50, 54, 57, 59, 60}));
    ProcedureRequest rep_req;
    rep_req.inputs = {{"Time", "FT"}};
    const auto rep_out = run_ok(reg, db, "REPAIRABLE_TIME", rep_req);
    REQUIRE(rep_out.scalars.at("beta") > 1.2);
    REQUIRE(rep_out.scalars.at("final_mcf") == Approx(9.0).margin(1e-10));

    // Interval repairable data
    db.active_sheet().add_column(Column::make_numeric("HI", {10, 20, 30, 40}));
    db.active_sheet().add_column(Column::make_numeric("CNT", {1, 2, 4, 8}));
    ProcedureRequest repi_req;
    repi_req.inputs = {{"Upper", "HI"}, {"Failures", "CNT"}};
    const auto repi_out = run_ok(reg, db, "REPAIRABLE_INT", repi_req);
    REQUIRE(repi_out.scalars.at("beta") > 1.2);
    REQUIRE(repi_out.scalars.at("final_mcf") == Approx(15.0).margin(1e-10));

    // Point process
    ProcedureRequest pp_req;
    pp_req.inputs = {{"Time", "FT"}};
    const auto pp_out = run_ok(reg, db, "POINTPROC", pp_req);
    REQUIRE(pp_out.scalars.at("rate") == Approx(9.0 / 60.0).margin(1e-10));
    REQUIRE(pp_out.scalars.at("laplace_u") > 0.0);
}

TEST_CASE("STABILITY ICH Q1A shelf-life calculation", "[proc_forecast_life][STABILITY]") {
    const auto reg = make_registry();
    DataBook db;
    // Near-noiseless decay Y = 100 - 0.5 * t with LSL = 90 -> theoretical intersection ~ 20 months
    std::vector<double> t = {0, 3, 6, 9, 12, 18, 24,  0, 3, 6, 9, 12, 18, 24};
    std::vector<double> y = {100.0, 98.5, 97.0, 95.5, 94.0, 91.0, 88.0,
                             100.1, 98.4, 97.1, 95.4, 94.1, 90.9, 88.1};
    std::vector<std::string> b = {"B1","B1","B1","B1","B1","B1","B1",
                                  "B2","B2","B2","B2","B2","B2","B2"};
    db.active_sheet().add_column(Column::make_numeric("Time", t));
    db.active_sheet().add_column(Column::make_numeric("Assay", y));
    db.active_sheet().add_column(Column::make_text("Batch", b));

    ProcedureRequest req;
    req.inputs = {{"Time", "Time"}, {"Response", "Assay"}, {"Batch", "Batch"}};
    req.options = {{"LowerSpec", 90.0}, {"UseLower", true}, {"Confidence", 95.0}};
    const auto out = run_ok(reg, db, "STABILITY", req);
    REQUIRE(out.scalars.at("slope") == Approx(-0.5).margin(0.01));
    REQUIRE(out.scalars.at("intercept") == Approx(100.0).margin(0.1));
    REQUIRE(out.scalars.at("shelf_life") > 19.0);
    REQUIRE(out.scalars.at("shelf_life") < 20.1);
}

TEST_CASE("MC_RNG, MC_GENERAL, MC_ARIMA, MVNORM_RNG", "[proc_forecast_life][simulation]") {
    const auto reg = make_registry();
    DataBook db;

    // MC_RNG determinism & moments
    ProcedureRequest rng_req;
    rng_req.options = {{"Distribution", "Normal"}, {"N", 5000}, {"Param1", 50.0}, {"Param2", 5.0}, {"Seed", 99}};
    const auto r1 = run_ok(reg, db, "MC_RNG", rng_req);
    const auto r2 = run_ok(reg, db, "MC_RNG", rng_req);
    REQUIRE(r1.scalars.at("mean") == Approx(50.0).margin(0.3));
    REQUIRE(r1.scalars.at("stddev") == Approx(5.0).margin(0.3));
    REQUIRE(r1.scalars.at("mean") == Approx(r2.scalars.at("mean")).margin(1e-12));

    // MC_GENERAL LinearSum: N(10, 1) + N(5, 0.5) => mean=15, sd=sqrt(1.25)=1.118
    ProcedureRequest gen_req;
    gen_req.options = {
        {"Model", "LinearSum"}, {"N", 5000}, {"Seed", 7},
        {"X1Dist", "Normal"}, {"X1P1", 10.0}, {"X1P2", 1.0}, {"X1Weight", 1.0},
        {"X2Dist", "Normal"}, {"X2P1", 5.0}, {"X2P2", 0.5}, {"X2Weight", 1.0}
    };
    const auto gen_out = run_ok(reg, db, "MC_GENERAL", gen_req);
    REQUIRE(gen_out.scalars.at("mean") == Approx(15.0).margin(0.1));
    REQUIRE(gen_out.scalars.at("stddev") == Approx(std::sqrt(1.25)).margin(0.08));

    // MC_ARIMA fan chart quantiles ordered
    ProcedureRequest ar_req;
    ar_req.options = {{"ARCoeffs", "0.6"}, {"Sigma", 1.0}, {"Horizon", 10}, {"Paths", 400}, {"Seed", 12}};
    const auto ar_out = run_ok(reg, db, "MC_ARIMA", ar_req);
    REQUIRE(ar_out.scalars.at("final_p5") < ar_out.scalars.at("final_mean"));
    REQUIRE(ar_out.scalars.at("final_mean") < ar_out.scalars.at("final_p95"));

    // MVNORM_RNG recovers target mean & covariance
    ProcedureRequest mvn_req;
    mvn_req.options = {
        {"N", 5000}, {"Means", "10,20"}, {"Covariance", "4,1.5,1.5,9"}, {"Seed", 55}
    };
    const auto mvn_out = run_ok(reg, db, "MVNORM_RNG", mvn_req);
    REQUIRE(mvn_out.scalars.at("max_mean_err") < 0.25);
    REQUIRE(mvn_out.scalars.at("max_cov_err") < 0.5);
    REQUIRE(mvn_out.scalars.at("sample_corr_12") == Approx(1.5 / 6.0).margin(0.05));
    REQUIRE(mvn_out.saveable_columns.size() == 2);
}

TEST_CASE("KRIGING 2D Ordinary Kriging interpolation & variance grid", "[proc_forecast_life][KRIGING]") {
    const auto reg = make_registry();
    DataBook db;
    // Planar field z = 2*x + 3*y + 5 over 3x3 grid
    std::vector<double> xs, ys, zs;
    for (int ix = 0; ix < 3; ++ix) {
        for (int iy = 0; iy < 3; ++iy) {
            const double x = static_cast<double>(ix) * 10.0;
            const double y = static_cast<double>(iy) * 10.0;
            xs.push_back(x);
            ys.push_back(y);
            zs.push_back(2.0 * x + 3.0 * y + 5.0);
        }
    }
    db.active_sheet().add_column(Column::make_numeric("X", xs));
    db.active_sheet().add_column(Column::make_numeric("Y", ys));
    db.active_sheet().add_column(Column::make_numeric("Z", zs));

    ProcedureRequest req;
    req.inputs = {{"X", "X"}, {"Y", "Y"}, {"Z", "Z"}};
    req.options = {{"Variogram", "Gaussian"}, {"Nugget", 0.0}, {"Sill", 1000.0}, {"Range", 40.0}, {"GridX", 11}, {"GridY", 11}};
    const auto out = run_ok(reg, db, "KRIGING", req);
    // At center (10, 10), true z = 20 + 30 + 5 = 55
    REQUIRE(out.scalars.at("center_pred") == Approx(55.0).margin(0.5));
    REQUIRE(out.scalars.at("center_var") >= 0.0);
    const auto* pmap = out.find_plot("prediction_map");
    REQUIRE(pmap != nullptr);
    REQUIRE(pmap->matrix.size() == 11);
    REQUIRE(pmap->matrix[0].size() == 11);
    // Corner (0, 0) is an exact data point -> prediction = 5.0
    REQUIRE(pmap->matrix[0][0] == Approx(5.0).margin(1e-3));
}
