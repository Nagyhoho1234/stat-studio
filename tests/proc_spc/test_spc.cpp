#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "st/core/job.hpp"
#include "st/engine/registry.hpp"
#include "st/model/datasheet.hpp"
#include "st/proc/spc.hpp"

#include <cmath>
#include <vector>

using Catch::Approx;
using namespace st::engine;
using namespace st::model;

namespace {

ProcedureRegistry make_registry() {
    ProcedureRegistry reg;
    st::proc::register_spc_procedures(reg);
    return reg;
}

}  // namespace

TEST_CASE("proc_spc registers all 50 SPEC_CATALOG IDs plus ACCEPTCHART", "[proc_spc][registry]") {
    const auto reg = make_registry();
    const std::vector<std::string> expected_ids = {
        "XBARRCHART", "XBARSCHART", "XBARSSCHART", "XCHART", "MEDIANRCHART",
        "PCHART", "PPRIMECHART", "NPCHART", "CCHART", "UCHART", "UPRIMECHART",
        "EWMA", "MACHART", "CUSUMCHART", "TABULARCUSUM",
        "GCHART", "TCHART", "ARIMACHART", "CUSCORECHART", "TOOLWEARCHART",
        "ACCEPTCHART", "CAPCHARTV", "CAPCHARTA", "RUNCHART",
        "TSQUARED", "MEWMA", "CTRLDESIGN",
        "CAPABILITY1", "CAPABILITY2", "CAPABILITYMVNEW",
        "ATTCAPABILITY1", "ATTCAPABILITY2", "MVTOLERANCE",
        "GAGESETUP", "GAGE_ANOVA", "GAGE_AVGRANGE", "GAGE_RANGE",
        "GAGE_GLM", "GAGE_ANALYTIC", "GAGE_RISK", "GAGE_SIGNAL", "GAGELINEARITY",
        "MILSTD105E", "MILSTD414", "MILSTD1916_ATTR", "MILSTD1916_VAR",
        "SEQSAMPLING", "COQ", "QFD", "CAUSEEFFECT", "PROCESSMAP"
    };
    REQUIRE(reg.size() == 51);
    for (const auto& id : expected_ids) {
        INFO("Checking procedure ID: " << id);
        REQUIRE(reg.contains(id));
        auto proc = reg.find(id);
        REQUIRE(proc != nullptr);
        CHECK(proc->metadata().id == id);
        CHECK(proc->metadata().category == "SPC");
    }
}

TEST_CASE("XBARRCHART computes exact Shewhart limits and detects OOC shift", "[proc_spc][xbarr]") {
    const auto reg = make_registry();
    auto proc = reg.find("XBARRCHART");
    REQUIRE(proc != nullptr);

    DataBook db;
    // 5 subgroups of size 5, with 5th subgroup shifted strongly upward
    db.active_sheet().add_column(Column::make_numeric("X", {
        10.0, 10.2, 9.8, 10.1, 9.9,     // mean=10.0, R=0.4
        10.1, 9.9, 10.0, 10.2, 9.8,     // mean=10.0, R=0.4
        9.9, 10.1, 10.0, 9.8, 10.2,     // mean=10.0, R=0.4
        10.0, 10.1, 9.9, 10.2, 9.8,     // mean=10.0, R=0.4
        12.0, 12.1, 11.9, 12.2, 11.8    // mean=12.0, R=0.4 (OOC!)
    }));
    ProcedureRequest req;
    req.inputs["Data"] = "X";
    req.options["SubgroupSize"] = 5;

    st::core::JobContext job;
    auto res = proc->run(db, req, job);
    REQUIRE(res.has_value());
    CHECK(res->scalars.at("xbar_cl") == Approx(10.4).epsilon(1e-6));
    CHECK(res->scalars.at("r_cl") == Approx(0.4).epsilon(1e-6));
    // d2(5)=2.326, A2(5)=0.577 => UCL = 10.4 + 3*(0.4/2.326)/sqrt(5) = 10.6307
    CHECK(res->scalars.at("xbar_ucl") == Approx(10.4 + 3.0 * (0.4 / 2.326) / std::sqrt(5.0)).epsilon(1e-3));
    CHECK(res->scalars.at("ooc_xbar") >= 1.0);
    CHECK(res->alert_status == "alert");
    CHECK(res->find_plot("xbar_plot") != nullptr);
    CHECK(res->find_plot("xbar_plot")->kind == PlotKind::ControlChart);
}

TEST_CASE("XCHART computes Individuals and Moving Range limits", "[proc_spc][xchart]") {
    const auto reg = make_registry();
    auto proc = reg.find("XCHART");
    DataBook db;
    db.active_sheet().add_column(Column::make_numeric("V", {10.0, 11.0, 10.0, 11.0, 10.0, 11.0, 10.0, 11.0}));
    ProcedureRequest req;
    req.inputs["Data"] = "V";
    st::core::JobContext job;
    auto res = proc->run(db, req, job);
    REQUIRE(res.has_value());
    // MR = {1,1,1,1,1,1,1} => MR_bar = 1.0, d2(2)=1.128 => sigma = 0.88652
    CHECK(res->scalars.at("i_cl") == Approx(10.5).epsilon(1e-6));
    CHECK(res->scalars.at("sigma_within") == Approx(1.0 / 1.128).epsilon(1e-3));
    CHECK(res->scalars.at("i_ucl") == Approx(10.5 + 3.0 / 1.128).epsilon(1e-3));
    CHECK(res->scalars.at("i_lcl") == Approx(10.5 - 3.0 / 1.128).epsilon(1e-3));
    CHECK(res->alert_status == "ok");
}

TEST_CASE("PCHART computes binomial control limits", "[proc_spc][pchart]") {
    const auto reg = make_registry();
    auto proc = reg.find("PCHART");
    DataBook db;
    db.active_sheet().add_column(Column::make_numeric("D", {4, 5, 6, 4, 5, 25}));
    db.active_sheet().add_column(Column::make_numeric("N", {100, 100, 100, 100, 100, 100}));
    ProcedureRequest req;
    req.inputs["Data"] = "D";
    req.inputs["SampleSize"] = "N";
    st::core::JobContext job;
    auto res = proc->run(db, req, job);
    REQUIRE(res.has_value());
    const double p_bar = 49.0 / 600.0;
    const double expected_ucl = p_bar + 3.0 * std::sqrt(p_bar * (1.0 - p_bar) / 100.0);
    CHECK(res->scalars.at("p_bar") == Approx(p_bar).epsilon(1e-6));
    CHECK(res->scalars.at("ucl_first") == Approx(expected_ucl).epsilon(1e-6));
    CHECK(res->scalars.at("ooc_count") == Approx(1.0));
    CHECK(res->alert_status == "alert");
}

TEST_CASE("EWMA and TABULARCUSUM detect sustained mean shift", "[proc_spc][ewma][cusum]") {
    const auto reg = make_registry();
    DataBook db;
    db.active_sheet().add_column(Column::make_numeric("Y", {
        0.1, -0.2, 0.0, 0.1, -0.1, 0.2, -0.1, 0.0,
        2.5, 2.7, 2.6, 2.8, 2.9, 2.7, 3.0, 2.8
    }));
    ProcedureRequest req;
    req.inputs["Data"] = "Y";
    req.options["TargetMean"] = "0.0";
    req.options["TargetSigma"] = "1.0";
    st::core::JobContext job;

    auto ewma = reg.find("EWMA")->run(db, req, job);
    REQUIRE(ewma.has_value());
    CHECK(ewma->scalars.at("ooc_count") >= 1.0);
    CHECK(ewma->alert_status == "alert");

    auto cusum = reg.find("TABULARCUSUM")->run(db, req, job);
    REQUIRE(cusum.has_value());
    CHECK(cusum->scalars.at("max_c_plus") > cusum->scalars.at("H"));
    CHECK(cusum->alert_status == "alert");
}

TEST_CASE("CAPABILITY1 computes exact Cp, Cpk, Pp, Ppk, Cpm, DPMO", "[proc_spc][capability]") {
    const auto reg = make_registry();
    DataBook db;
    // Alternating symmetric series: mean=10.0, all within [8,12], LSL=4, USL=16, Target=10
    db.active_sheet().add_column(Column::make_numeric("M", {
        9.0, 11.0, 9.0, 11.0, 9.0, 11.0, 9.0, 11.0, 9.0, 11.0
    }));
    ProcedureRequest req;
    req.inputs["Data"] = "M";
    req.options["LSL"] = "4.0";
    req.options["USL"] = "16.0";
    req.options["Target"] = "10.0";
    st::core::JobContext job;

    auto res = reg.find("CAPABILITY1")->run(db, req, job);
    REQUIRE(res.has_value());
    // Sample variance of 5x9 + 5x11 around mean 10: SS=10, df=9 => s = sqrt(10/9) = 1.05409255
    const double expected_so = std::sqrt(10.0 / 9.0);
    const double expected_pp = 12.0 / (6.0 * expected_so);
    CHECK(res->scalars.at("pp") == Approx(expected_pp).epsilon(1e-4));
    CHECK(res->scalars.at("ppk") == Approx(expected_pp).epsilon(1e-4));
    CHECK(res->scalars.at("cpm") == Approx(expected_pp).epsilon(1e-4));
    // Within sigma from MR=2.0: 2.0 / 1.128 = 1.77305
    CHECK(res->scalars.at("cp") == Approx(12.0 / (6.0 * (2.0 / 1.128))).epsilon(1e-3));
    CHECK(res->scalars.at("dpmo") < 100.0);
}

TEST_CASE("GAGE_ANOVA decomposes variance components correctly", "[proc_spc][gage]") {
    const auto reg = make_registry();
    DataBook db;
    // 3 parts (big differences), 2 operators (tiny diff), 2 replicates (tiny error)
    db.active_sheet().add_column(Column::make_text("Part", {
        "P1","P1","P1","P1", "P2","P2","P2","P2", "P3","P3","P3","P3"
    }));
    db.active_sheet().add_column(Column::make_text("Op", {
        "A","A","B","B", "A","A","B","B", "A","A","B","B"
    }));
    db.active_sheet().add_column(Column::make_numeric("Meas", {
        1.00,1.02,1.01,1.03,  5.00,5.02,5.01,5.03,  9.00,9.02,9.01,9.03
    }));
    ProcedureRequest req;
    req.inputs["Measurement"] = "Meas";
    req.inputs["Part"] = "Part";
    req.inputs["Operator"] = "Op";
    st::core::JobContext job;

    auto res = reg.find("GAGE_ANOVA")->run(db, req, job);
    REQUIRE(res.has_value());
    CHECK(res->scalars.at("pct_study_var_grr") < 5.0);
    CHECK(res->scalars.at("ndc") >= 10.0);
    CHECK(res->alert_status == "ok");
}

TEST_CASE("TSQUARED detects multivariate outlier", "[proc_spc][tsquared]") {
    const auto reg = make_registry();
    DataBook db;
    // Two correlated variables with a strong off-diagonal outlier at row 12
    db.active_sheet().add_column(Column::make_numeric("X1", {
        1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 5.5, 1.0
    }));
    db.active_sheet().add_column(Column::make_numeric("X2", {
        1.1, 1.9, 3.1, 3.9, 5.1, 5.9, 7.1, 7.9, 9.1, 9.9, 5.4, 10.0
    }));
    ProcedureRequest req;
    req.inputs["Variables"] = "X1,X2";
    req.options["Alpha"] = 0.05;
    st::core::JobContext job;

    auto res = reg.find("TSQUARED")->run(db, req, job);
    REQUIRE(res.has_value());
    CHECK(res->scalars.at("ooc_count") >= 1.0);
    CHECK(res->alert_status == "alert");
    CHECK(res->find_plot("plot") != nullptr);
}

TEST_CASE("MILSTD105E and SEQSAMPLING return valid acceptance plans", "[proc_spc][sampling]") {
    const auto reg = make_registry();
    DataBook db;
    st::core::JobContext job;

    ProcedureRequest r1;
    r1.options["LotSize"] = 1000;
    r1.options["AQL"] = 1.0;
    r1.options["InspectionLevel"] = "II";  // was 2: levels are now named as in the standard (S-1 to III)
    auto m105 = reg.find("MILSTD105E")->run(db, r1, job);
    REQUIRE(m105.has_value());
    CHECK(m105->scalars.at("sample_size") == Approx(80.0));
    CHECK(m105->scalars.at("pa_at_aql") >= 0.95);
    CHECK(m105->find_plot("oc_plot") != nullptr);

    ProcedureRequest r2;
    r2.options["AQL"] = 0.01;
    r2.options["LTPD"] = 0.05;
    r2.options["Alpha"] = 0.05;
    r2.options["Beta"] = 0.10;
    auto seq = reg.find("SEQSAMPLING")->run(db, r2, job);
    REQUIRE(seq.has_value());
    CHECK(seq->scalars.at("slope_s") > 0.01);
    CHECK(seq->scalars.at("slope_s") < 0.05);
    CHECK(seq->scalars.at("h1_accept") > 0.0);
    CHECK(seq->scalars.at("h2_reject") > 0.0);
    CHECK(seq->scalars.at("asn_p1") < seq->scalars.at("equiv_single_n"));
}
