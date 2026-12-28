#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "st/core/job.hpp"
#include "st/engine/registry.hpp"
#include "st/model/column.hpp"
#include "st/model/datasheet.hpp"
#include "st/proc/describe.hpp"

#include <cmath>
#include <string>
#include <vector>

using Catch::Approx;
using namespace st::engine;
using namespace st::model;

namespace {

ProcedureRegistry make_registry() {
    ProcedureRegistry reg;
    st::proc::register_describe_procedures(reg);
    return reg;
}

}  // namespace

TEST_CASE("All 23 proc_describe procedures are registered", "[proc_describe]") {
    auto reg = make_registry();
    const std::vector<std::string> expected = {
        "ONEVAR", "MULTVAR", "TABULATION", "FTABLE", "CROSSTABS",
        "CONTINGENCY", "PARETO", "ROWSTATS", "SUBSET", "OUTLIERS",
        "TOLERANCE", "TOLERANCELIMS", "DISTFIT", "CENSORED", "CENSOREDONEVAR",
        "MIXTURE_UNIV", "MIXTURE_BIV", "MIXTURE_NONNORM", "PROBDIST",
        "SAMPDIST", "SIXSIGMA", "BOXCOXREG", "POWERTRANS"
    };
    REQUIRE(reg.size() == expected.size());
    for (const auto& id : expected) {
        INFO("Checking procedure ID: " << id);
        REQUIRE(reg.contains(id));
        auto p = reg.find(id);
        REQUIRE(p != nullptr);
        REQUIRE(p->metadata().id == id);
    }
}

TEST_CASE("ONEVAR computes accurate summary statistics and outputs", "[proc_describe]") {
    auto reg = make_registry();
    DataBook db;
    db.active_sheet().add_column(Column::make_numeric("X", {10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0}));

    ProcedureRequest req;
    req.inputs["Data"] = "X";
    req.options["null_mean"] = 17.0;
    st::core::JobContext job;
    auto res = reg.find("ONEVAR")->run(db, req, job);
    REQUIRE(res.has_value());
    CHECK(res->scalars.at("count") == Approx(8.0));
    CHECK(res->scalars.at("mean") == Approx(17.0));
    CHECK(res->scalars.at("median") == Approx(17.0));
    CHECK(res->scalars.at("min") == Approx(10.0));
    CHECK(res->scalars.at("max") == Approx(24.0));
    CHECK(res->scalars.at("sum") == Approx(136.0));
    CHECK(res->scalars.at("stddev") == Approx(std::sqrt(24.0)).epsilon(1e-6));
    CHECK(res->scalars.at("t_stat") == Approx(0.0).margin(1e-9));
    CHECK(res->scalars.at("t_pvalue") == Approx(1.0).epsilon(1e-6));
    REQUIRE(res->find_table("summary") != nullptr);
    CHECK(res->find_table("summary")->rows.size() == 33);
    REQUIRE(res->plots.size() >= 6);
    REQUIRE(res->saveable_columns.size() == 3);
}

TEST_CASE("MULTVAR computes covariance and correlations accurately", "[proc_describe]") {
    auto reg = make_registry();
    DataBook db;
    db.active_sheet().add_column(Column::make_numeric("X", {1.0, 2.0, 3.0, 4.0, 5.0}));
    db.active_sheet().add_column(Column::make_numeric("Y", {2.0, 4.0, 6.0, 8.0, 10.0}));
    db.active_sheet().add_column(Column::make_numeric("Z", {5.0, 4.0, 3.0, 2.0, 1.0}));

    ProcedureRequest req;
    req.inputs["Data"] = "X, Y, Z";
    st::core::JobContext job;
    auto res = reg.find("MULTVAR")->run(db, req, job);
    REQUIRE(res.has_value());
    CHECK(res->scalars.at("r_0_1") == Approx(1.0).epsilon(1e-9));
    CHECK(res->scalars.at("cov_0_1") == Approx(5.0).epsilon(1e-9));
    REQUIRE(res->find_table("pearson") != nullptr);
    REQUIRE(res->find_table("spearman") != nullptr);
    REQUIRE(res->find_table("kendall") != nullptr);
    REQUIRE(res->find_plot("heatmap") != nullptr);
}

TEST_CASE("CONTINGENCY chi-squared and Fisher exact 2x2", "[proc_describe]") {
    auto reg = make_registry();
    DataBook db;
    // Lady tasting tea style strong association: [[10, 2], [2, 10]]
    db.active_sheet().add_column(Column::make_text("Row", {"A", "A", "B", "B"}));
    db.active_sheet().add_column(Column::make_text("Col", {"X", "Y", "X", "Y"}));
    db.active_sheet().add_column(Column::make_numeric("Freq", {10.0, 2.0, 2.0, 10.0}));

    ProcedureRequest req;
    req.inputs["RowVar"] = "Row";
    req.inputs["ColVar"] = "Col";
    req.inputs["Frequencies"] = "Freq";
    st::core::JobContext job;
    auto res = reg.find("CONTINGENCY")->run(db, req, job);
    REQUIRE(res.has_value());
    // Expected = 6 each, chi2 = 4 * (16/6) = 10.6667
    CHECK(res->scalars.at("chi2") == Approx(64.0 / 6.0).epsilon(1e-5));
    CHECK(res->scalars.at("df") == Approx(1.0));
    CHECK(res->scalars.at("cramers_v") == Approx(std::sqrt((64.0 / 6.0) / 24.0)).epsilon(1e-5));
    CHECK(res->scalars.at("odds_ratio") == Approx(25.0).epsilon(1e-5));
    CHECK(res->scalars.at("p_value") < 0.005);
    CHECK(res->scalars.at("fisher_pvalue") < 0.005);
}

TEST_CASE("PARETO sorts descending and accumulates 100%", "[proc_describe]") {
    auto reg = make_registry();
    DataBook db;
    db.active_sheet().add_column(Column::make_text("Defect", {"Scratch", "Dent", "Crack", "Paint"}));
    db.active_sheet().add_column(Column::make_numeric("Count", {15.0, 50.0, 10.0, 25.0}));

    ProcedureRequest req;
    req.inputs["Category"] = "Defect";
    req.inputs["Counts"] = "Count";
    st::core::JobContext job;
    auto res = reg.find("PARETO")->run(db, req, job);
    REQUIRE(res.has_value());
    CHECK(res->scalars.at("total") == Approx(100.0));
    CHECK(res->scalars.at("top_category_pct") == Approx(50.0));
    const auto* tbl = res->find_table("table");
    REQUIRE(tbl != nullptr);
    REQUIRE(tbl->rows.size() == 4);
    CHECK(std::get<std::string>(tbl->rows[0][1]) == "Dent");
    CHECK(std::get<double>(tbl->rows[3][5]) == Approx(100.0));
}

TEST_CASE("OUTLIERS detects extreme observation via Grubbs and IQR", "[proc_describe]") {
    auto reg = make_registry();
    DataBook db;
    db.active_sheet().add_column(Column::make_numeric("V", {10.0, 10.2, 9.8, 10.1, 9.9, 10.0, 10.1, 9.9, 10.0, 25.0}));

    ProcedureRequest req;
    req.inputs["Data"] = "V";
    st::core::JobContext job;
    auto res = reg.find("OUTLIERS")->run(db, req, job);
    REQUIRE(res.has_value());
    CHECK(res->scalars.at("grubbs_value") == Approx(25.0));
    CHECK(res->scalars.at("grubbs_pvalue") < 0.001);
    CHECK(res->scalars.at("iqr_outliers") >= 1.0);
    REQUIRE(res->find_plot("plot") != nullptr);
}

TEST_CASE("TOLERANCELIMS matches textbook normal k-factors", "[proc_describe]") {
    auto reg = make_registry();
    DataBook db;
    // n = 10 observations with known mean/sd
    db.active_sheet().add_column(Column::make_numeric("M", {98.0, 99.0, 100.0, 101.0, 102.0, 99.5, 100.5, 98.5, 101.5, 100.0}));

    ProcedureRequest req;
    req.inputs["Data"] = "M";
    req.options["confidence_level"] = 95.0;
    req.options["proportion"] = 95.0;
    req.options["two_sided"] = true;
    st::core::JobContext job;
    auto res = reg.find("TOLERANCELIMS")->run(db, req, job);
    REQUIRE(res.has_value());
    // Textbook two-sided (95%/95%, n=10) k ~= 3.379
    CHECK(res->scalars.at("k_two_sided") == Approx(3.379).epsilon(0.02));
    // Textbook one-sided (95%/95%, n=10) k ~= 2.911
    CHECK(res->scalars.at("k_one_sided") == Approx(2.911).epsilon(0.01));
    CHECK(res->scalars.at("ltl") < res->scalars.at("mean"));
    CHECK(res->scalars.at("utl") > res->scalars.at("mean"));
}

TEST_CASE("DISTFIT fits multiple distributions and ranks by AIC", "[proc_describe]") {
    auto reg = make_registry();
    DataBook db;
    std::vector<double> vals = {
        1.2, 2.1, 2.5, 3.0, 3.1, 3.4, 3.7, 4.0, 4.1, 4.3,
        4.6, 4.9, 5.1, 5.3, 5.5, 5.8, 6.2, 6.7, 7.1, 8.4
    };
    db.active_sheet().add_column(Column::make_numeric("X", vals));

    ProcedureRequest req;
    req.inputs["Data"] = "X";
    st::core::JobContext job;
    auto res = reg.find("DISTFIT")->run(db, req, job);
    REQUIRE(res.has_value());
    CHECK(res->scalars.at("models_fitted") >= 8.0);
    CHECK(std::isfinite(res->scalars.at("best_aic")));
    CHECK(res->scalars.at("best_ks") >= 0.0);
    CHECK(res->scalars.at("best_ks") <= 1.0);
    REQUIRE(res->find_plot("pdf_plot") != nullptr);
    REQUIRE(res->find_plot("qq_plot") != nullptr);
}

TEST_CASE("MIXTURE_UNIV recovers bimodal Gaussian components", "[proc_describe]") {
    auto reg = make_registry();
    DataBook db;
    std::vector<double> vals = {
        -5.5, -5.1, -4.9, -5.0, -4.8, -5.2, -5.3, -4.7, -5.0, -4.9,
        -5.1, -4.8,  5.0,  5.2,  4.8,  5.1,  4.9,  5.3,  4.7,  5.0,
         5.1,  4.9,  5.2,  4.8
    };
    db.active_sheet().add_column(Column::make_numeric("B", vals));

    ProcedureRequest req;
    req.inputs["Data"] = "B";
    st::core::JobContext job;
    auto res = reg.find("MIXTURE_UNIV")->run(db, req, job);
    REQUIRE(res.has_value());
    CHECK(res->scalars.at("w1") == Approx(0.5).margin(0.05));
    CHECK(res->scalars.at("mu1") == Approx(-5.0).margin(0.2));
    CHECK(res->scalars.at("mu2") == Approx(5.0).margin(0.2));
    CHECK(res->scalars.at("bic") < res->scalars.at("bic_single"));
}

TEST_CASE("SIXSIGMA computes DPMO, yield, and sigma level", "[proc_describe]") {
    auto reg = make_registry();
    DataBook db;
    ProcedureRequest req;
    req.options["units"] = 1000.0;
    req.options["opportunities"] = 10.0;
    req.options["defects"] = 34.0;
    req.options["z_shift"] = 1.5;
    st::core::JobContext job;
    auto res = reg.find("SIXSIGMA")->run(db, req, job);
    REQUIRE(res.has_value());
    // DPO = 34 / 10000 = 0.0034 -> DPMO = 3400 -> yield = 99.66% -> sigma ~ 4.2
    CHECK(res->scalars.at("dpu") == Approx(0.034).epsilon(1e-6));
    CHECK(res->scalars.at("dpo") == Approx(0.0034).epsilon(1e-6));
    CHECK(res->scalars.at("dpmo") == Approx(3400.0).epsilon(1e-4));
    CHECK(res->scalars.at("yield_pct") == Approx(99.66).epsilon(1e-4));
    CHECK(res->scalars.at("sigma_level") == Approx(4.206).margin(0.05));
}

TEST_CASE("BOXCOXREG finds lambda near 0 for lognormal-like data", "[proc_describe]") {
    auto reg = make_registry();
    DataBook db;
    // exp(symmetric values) -> optimal Box-Cox lambda should be ~0
    std::vector<double> vals;
    for (double z : {-2.0, -1.5, -1.0, -0.7, -0.4, -0.2, 0.0, 0.2, 0.4, 0.7, 1.0, 1.5, 2.0}) {
        vals.push_back(std::exp(z));
    }
    db.active_sheet().add_column(Column::make_numeric("Y", vals));

    ProcedureRequest req;
    req.inputs["Data"] = "Y";
    st::core::JobContext job;
    auto res = reg.find("BOXCOXREG")->run(db, req, job);
    REQUIRE(res.has_value());
    CHECK(res->scalars.at("lambda") == Approx(0.0).margin(0.25));
    CHECK(std::abs(res->scalars.at("skew_after")) < std::abs(res->scalars.at("skew_before")));
    REQUIRE(res->saveable_columns.size() == 1);
}
