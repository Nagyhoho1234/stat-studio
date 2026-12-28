// =============================================================================
//  test_compare.cpp — tests for all 25 Compare procedures (proc_compare)
// =============================================================================

#include "st/proc/compare.hpp"
#include "st/core/job.hpp"
#include "st/engine/registry.hpp"
#include "st/model/datasheet.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <string>
#include <vector>

using Catch::Approx;
using namespace st::engine;
using namespace st::model;

namespace {

ProcedureRegistry make_registry() {
    ProcedureRegistry reg;
    st::proc::register_compare_procedures(reg);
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

TEST_CASE("All 25 Compare procedure IDs are registered", "[proc_compare][registry]") {
    const auto reg = make_registry();
    const std::vector<std::string> expected_ids = {
        "TWOSAM", "PAIRED", "MULTSAM", "ONEWAY", "ANOVA",
        "VARCOMPS", "RM_ONEWAY", "RM_FACTORIAL", "GLM",
        "HYPTEST1", "HYPTEST2", "COMPAREPROPORTIONS", "COMPARERATES",
        "EQUIVONE", "EQUIVTWO", "EQUIVPAIRED", "EQUIVCROSSED", "EQUIVVAR1", "EQUIVVAR2",
        "MEDIANPOLISH", "ITEMRELIABILITY",
        "SAMSIZE1", "SAMSIZE2", "SAMSIZECAP", "SAMSIZETOL"
    };
    REQUIRE(reg.size() == 25);
    for (const auto& id : expected_ids) {
        INFO("Checking registration of " << id);
        REQUIRE(reg.contains(id));
        auto p = reg.find(id);
        REQUIRE(p->metadata().category == "Compare");
        REQUIRE_FALSE(p->metadata().display_name.empty());
        REQUIRE_FALSE(p->outputs().empty());
    }
}

TEST_CASE("TWOSAM pooled t, Welch t, F-test, Mann-Whitney, KS", "[proc_compare][TWOSAM]") {
    const auto reg = make_registry();
    DataBook db;
    // x1 = {10, 12, 14, 16, 18} -> mean=14, var=10
    // x2 = {6, 8, 10, 12, 14}   -> mean=10, var=10
    // diff=4, sp2=10, se=sqrt(10*(0.4))=2, t=2.0, df=8
    db.active_sheet().add_column(Column::make_numeric("A", {10, 12, 14, 16, 18}));
    db.active_sheet().add_column(Column::make_numeric("B", {6, 8, 10, 12, 14}));

    ProcedureRequest req;
    req.inputs = {{"Sample1", "A"}, {"Sample2", "B"}};
    req.options = {{"Confidence", 95.0}};

    const auto out = run_ok(reg, db, "TWOSAM", req);
    REQUIRE(out.scalars.at("mean1") == Approx(14.0).margin(1e-10));
    REQUIRE(out.scalars.at("mean2") == Approx(10.0).margin(1e-10));
    REQUIRE(out.scalars.at("diff") == Approx(4.0).margin(1e-10));
    REQUIRE(out.scalars.at("t_pooled") == Approx(2.0).margin(1e-10));
    REQUIRE(out.scalars.at("df_pooled") == Approx(8.0).margin(1e-10));
    REQUIRE(out.scalars.at("t_welch") == Approx(2.0).margin(1e-10));
    REQUIRE(out.scalars.at("df_welch") == Approx(8.0).margin(1e-10));
    REQUIRE(out.scalars.at("f_ratio") == Approx(1.0).margin(1e-10));
    REQUIRE(out.scalars.at("p_f") == Approx(1.0).margin(1e-10));
    REQUIRE(out.scalars.at("p_pooled") == Approx(0.0805162).margin(1e-4));
    REQUIRE(out.scalars.at("ks_stat") == Approx(0.4).margin(1e-10));
    REQUIRE(out.plots.size() >= 2);
}

TEST_CASE("PAIRED t-test, sign test, Wilcoxon signed-rank", "[proc_compare][PAIRED]") {
    const auto reg = make_registry();
    DataBook db;
    // diffs = {2, 4, 6, 8, 10} -> mean=6, var=10, sd=sqrt(10), se=sqrt(2), t=6/sqrt(2)=4.242640687
    db.active_sheet().add_column(Column::make_numeric("Before", {12, 14, 16, 18, 20}));
    db.active_sheet().add_column(Column::make_numeric("After",  {10, 10, 10, 10, 10}));

    ProcedureRequest req;
    req.inputs = {{"Sample1", "Before"}, {"Sample2", "After"}};
    const auto out = run_ok(reg, db, "PAIRED", req);
    REQUIRE(out.scalars.at("mean_diff") == Approx(6.0).margin(1e-10));
    REQUIRE(out.scalars.at("sd_diff") == Approx(std::sqrt(10.0)).margin(1e-10));
    REQUIRE(out.scalars.at("t_stat") == Approx(6.0 / std::sqrt(2.0)).margin(1e-8));
    REQUIRE(out.scalars.at("df") == Approx(4.0).margin(1e-10));
    REQUIRE(out.scalars.at("p_value") == Approx(0.0132356).margin(1e-4));
    REQUIRE(out.scalars.at("sign_stat") == Approx(5.0).margin(1e-10));
    REQUIRE(out.scalars.at("wilcoxon_w") == Approx(15.0).margin(1e-10));
    REQUIRE_FALSE(out.saveable_columns.empty());
}

TEST_CASE("ONEWAY and MULTSAM ANOVA exact decomposition & Tukey", "[proc_compare][ONEWAY][MULTSAM]") {
    const auto reg = make_registry();
    DataBook db;
    // Balanced 3 groups of 3:
    // G1: 1, 2, 3 (mean=2, SSW=2)
    // G2: 4, 5, 6 (mean=5, SSW=2)
    // G3: 7, 8, 9 (mean=8, SSW=2)
    // grand mean = 5, SSB = 3*(9 + 0 + 9) = 54, SSW = 6, SST = 60
    // dfB = 2, dfW = 6, MSB = 27, MSW = 1, F = 27
    db.active_sheet().add_column(Column::make_numeric("Y", {1, 2, 3, 4, 5, 6, 7, 8, 9}));
    db.active_sheet().add_column(Column::make_text("Grp", {"G1", "G1", "G1", "G2", "G2", "G2", "G3", "G3", "G3"}));

    ProcedureRequest req;
    req.inputs = {{"Data", "Y"}, {"Group", "Grp"}};
    req.options = {{"Method", "Tukey"}, {"Confidence", 95.0}};

    const auto out = run_ok(reg, db, "ONEWAY", req);
    REQUIRE(out.scalars.at("ss_between") == Approx(54.0).margin(1e-10));
    REQUIRE(out.scalars.at("ss_within") == Approx(6.0).margin(1e-10));
    REQUIRE(out.scalars.at("ss_total") == Approx(60.0).margin(1e-10));
    REQUIRE(out.scalars.at("f_stat") == Approx(27.0).margin(1e-10));
    REQUIRE(out.scalars.at("p_value") == Approx(0.001000).margin(1e-4));
    REQUIRE(out.scalars.at("r_squared") == Approx(0.9).margin(1e-10));
    REQUIRE(out.find_table("multiple_range") != nullptr);
    REQUIRE(out.find_table("multiple_range")->rows.size() == 3);

    const auto ms_out = run_ok(reg, db, "MULTSAM", req);
    REQUIRE(ms_out.scalars.at("f_stat") == Approx(27.0).margin(1e-10));
    REQUIRE(ms_out.find_plot("anom_plot") != nullptr);
}

TEST_CASE("ANOVA multifactor two-way balanced design", "[proc_compare][ANOVA]") {
    const auto reg = make_registry();
    DataBook db;
    // Balanced 2x2 with r=2:
    // y = 10 + 4*A + 2*B + eps
    db.active_sheet().add_column(Column::make_text("A", {"L", "L", "L", "L", "H", "H", "H", "H"}));
    db.active_sheet().add_column(Column::make_text("B", {"1", "1", "2", "2", "1", "1", "2", "2"}));
    db.active_sheet().add_column(Column::make_numeric("Y", {5, 7, 9, 11, 13, 15, 17, 19}));

    ProcedureRequest req;
    req.inputs = {{"Y", "Y"}, {"Factors", "A, B"}};
    req.options = {{"MaxOrder", 2}};

    const auto out = run_ok(reg, db, "ANOVA", req);
    // Grand mean = 12, A means: 8 vs 16 -> SS_A = 4*16 + 4*16 = 128
    // B means: 10 vs 14 -> SS_B = 4*4 + 4*4 = 32
    // Interaction SS_AB = 0, SSE = 4*(1) + 4*(1) = 8, MSE = 2
    REQUIRE(out.scalars.at("ss3_A") == Approx(128.0).margin(1e-8));
    REQUIRE(out.scalars.at("ss3_B") == Approx(32.0).margin(1e-8));
    REQUIRE(out.scalars.at("ss3_A:B") == Approx(0.0).margin(1e-8));
    REQUIRE(out.scalars.at("sse") == Approx(8.0).margin(1e-8));
    REQUIRE(out.scalars.at("mse") == Approx(2.0).margin(1e-8));
    REQUIRE(out.scalars.at("f_A") == Approx(64.0).margin(1e-8));
    REQUIRE(out.scalars.at("f_B") == Approx(16.0).margin(1e-8));
}

TEST_CASE("VARCOMPS balanced one-way random effects", "[proc_compare][VARCOMPS]") {
    const auto reg = make_registry();
    DataBook db;
    // Same as ONEWAY: MSB=27, MSW=1, n0=3 => var_group=(27-1)/3 = 26/3, var_error=1
    db.active_sheet().add_column(Column::make_numeric("Y", {1, 2, 3, 4, 5, 6, 7, 8, 9}));
    db.active_sheet().add_column(Column::make_text("Grp", {"G1", "G1", "G1", "G2", "G2", "G2", "G3", "G3", "G3"}));

    ProcedureRequest req;
    req.inputs = {{"Y", "Y"}, {"Factors", "Grp"}};
    const auto out = run_ok(reg, db, "VARCOMPS", req);
    REQUIRE(out.scalars.at("var_error") == Approx(1.0).margin(1e-10));
    REQUIRE(out.scalars.at("var_group") == Approx(26.0 / 3.0).margin(1e-10));
    REQUIRE(out.scalars.at("icc") == Approx((26.0 / 3.0) / (26.0 / 3.0 + 1.0)).margin(1e-10));
}

TEST_CASE("HYPTEST1 one-sample t, z, chi2, proportion, rate", "[proc_compare][HYPTEST1]") {
    const auto reg = make_registry();
    DataBook db;

    ProcedureRequest req;
    req.options = {
        {"TestType", "mean_t"},
        {"SampleMean", 105.0},
        {"StdDev", 10.0},
        {"N", 25.0},
        {"NullValue", 100.0},
        {"Confidence", 95.0}
    };
    const auto out_t = run_ok(reg, db, "HYPTEST1", req);
    REQUIRE(out_t.scalars.at("statistic") == Approx(2.5).margin(1e-10));
    REQUIRE(out_t.scalars.at("df") == Approx(24.0).margin(1e-10));
    REQUIRE(out_t.scalars.at("p_value") == Approx(0.019654).margin(1e-4));

    req.options = {
        {"TestType", "mean_z"},
        {"SampleMean", 103.92},
        {"StdDev", 10.0},
        {"N", 25.0},
        {"NullValue", 100.0}
    };
    const auto out_z = run_ok(reg, db, "HYPTEST1", req);
    REQUIRE(out_z.scalars.at("statistic") == Approx(1.96).margin(1e-8));
    REQUIRE(out_z.scalars.at("p_value") == Approx(0.05).margin(1e-3));

    req.options = {
        {"TestType", "variance"},
        {"StdDev", 2.0},
        {"N", 11.0},
        {"NullValue", 4.0}
    };
    const auto out_v = run_ok(reg, db, "HYPTEST1", req);
    REQUIRE(out_v.scalars.at("statistic") == Approx(10.0).margin(1e-10));
}

TEST_CASE("EQUIVTWO TOST equivalence test", "[proc_compare][EQUIVTWO]") {
    const auto reg = make_registry();
    DataBook db;
    ProcedureRequest req;
    req.options = {
        {"Mean1", 10.1}, {"Mean2", 10.0},
        {"StdDev1", 0.5}, {"StdDev2", 0.5},
        {"N1", 40.0}, {"N2", 40.0},
        {"LowerLimit", -1.0}, {"UpperLimit", 1.0},
        {"Alpha", 0.05}, {"EqualVar", true}
    };
    const auto out = run_ok(reg, db, "EQUIVTWO", req);
    REQUIRE(out.scalars.at("estimate") == Approx(0.1).margin(1e-10));
    REQUIRE(out.scalars.at("p_tost") < 0.001);
    REQUIRE(out.scalars.at("equivalent") == Approx(1.0));
    REQUIRE(out.scalars.at("ci_lower") > -1.0);
    REQUIRE(out.scalars.at("ci_upper") < 1.0);
}

TEST_CASE("MEDIANPOLISH recovers exact additive table", "[proc_compare][MEDIANPOLISH]") {
    const auto reg = make_registry();
    DataBook db;
    // Exact additive: M(i,j) = 10 + r_i + c_j with r = {-2, 0, 3}, c = {-1, 0, 4}
    db.active_sheet().add_column(Column::make_numeric("C1", {7, 9, 12}));
    db.active_sheet().add_column(Column::make_numeric("C2", {8, 10, 13}));
    db.active_sheet().add_column(Column::make_numeric("C3", {12, 14, 17}));

    ProcedureRequest req;
    req.inputs = {{"Data", "C1, C2, C3"}};
    const auto out = run_ok(reg, db, "MEDIANPOLISH", req);
    REQUIRE(out.scalars.at("sum_abs_residuals") == Approx(0.0).margin(1e-10));
    REQUIRE(out.scalars.at("grand_effect") == Approx(10.0).margin(1e-10));
    REQUIRE(out.scalars.at("row_effect_0") == Approx(-2.0).margin(1e-10));
    REQUIRE(out.scalars.at("row_effect_2") == Approx(3.0).margin(1e-10));
    REQUIRE(out.scalars.at("col_effect_0") == Approx(-1.0).margin(1e-10));
    REQUIRE(out.scalars.at("col_effect_2") == Approx(4.0).margin(1e-10));
}

TEST_CASE("ITEMRELIABILITY Cronbach's alpha", "[proc_compare][ITEMRELIABILITY]") {
    const auto reg = make_registry();
    DataBook db;
    // Identical items -> alpha = 1.0
    db.active_sheet().add_column(Column::make_numeric("Q1", {1, 2, 3, 4, 5}));
    db.active_sheet().add_column(Column::make_numeric("Q2", {2, 4, 6, 8, 10}));
    db.active_sheet().add_column(Column::make_numeric("Q3", {3, 6, 9, 12, 15}));

    ProcedureRequest req;
    req.inputs = {{"Data", "Q1, Q2, Q3"}};
    const auto out = run_ok(reg, db, "ITEMRELIABILITY", req);
    REQUIRE(out.scalars.at("standardized_alpha") == Approx(1.0).margin(1e-10));
    REQUIRE(out.scalars.at("cronbach_alpha") > 0.85);
    REQUIRE(out.find_table("item_stats") != nullptr);
    REQUIRE(out.find_table("item_stats")->rows.size() == 3);
}

TEST_CASE("SAMSIZE1, SAMSIZE2, SAMSIZECAP, SAMSIZETOL sample size checks", "[proc_compare][SAMSIZE]") {
    const auto reg = make_registry();
    DataBook db;

    // One-sample t: delta=0.5, sigma=1, alpha=0.05 (2-sided), power=0.80 -> textbook n = 34
    ProcedureRequest r1;
    r1.options = {{"TestType", "mean_t"}, {"Delta", 0.5}, {"StdDev", 1.0}, {"Alpha", 0.05}, {"Power", 0.80}};
    const auto o1 = run_ok(reg, db, "SAMSIZE1", r1);
    REQUIRE(o1.scalars.at("required_n") == Approx(34.0).margin(0.1));
    REQUIRE(o1.scalars.at("achieved_power") >= 0.80);

    // Two-sample t: delta=0.5, sigma=1, alpha=0.05 (2-sided), power=0.80 -> textbook n1 = n2 = 64
    ProcedureRequest r2;
    r2.options = {{"TestType", "means_t"}, {"Delta", 0.5}, {"StdDev", 1.0}, {"Alpha", 0.05}, {"Power", 0.80}};
    const auto o2 = run_ok(reg, db, "SAMSIZE2", r2);
    REQUIRE(o2.scalars.at("required_n1") == Approx(64.0).margin(0.1));
    REQUIRE(o2.scalars.at("required_n2") == Approx(64.0).margin(0.1));
    REQUIRE(o2.scalars.at("achieved_power") >= 0.80);

    // Nonparametric 2-sided tolerance limit: p=0.95, conf=95% -> exact Wilks n = 93
    ProcedureRequest rtol;
    rtol.options = {{"Distribution", "nonparametric"}, {"Coverage", 0.95}, {"Confidence", 95.0}, {"Sided", "two-sided"}};
    const auto otol = run_ok(reg, db, "SAMSIZETOL", rtol);
    REQUIRE(otol.scalars.at("required_n") == Approx(93.0).margin(0.1));

    // Capability Cpk sample size
    ProcedureRequest rcap;
    rcap.options = {{"Index", "Cpk"}, {"ExpectedValue", 1.33}, {"Margin", 0.2}, {"Confidence", 95.0}};
    const auto ocap = run_ok(reg, db, "SAMSIZECAP", rcap);
    REQUIRE(ocap.scalars.at("required_n") > 50.0);
    REQUIRE(ocap.scalars.at("achieved_half_width") <= 0.2);
}

TEST_CASE("Smoke test remaining registered procedures", "[proc_compare][smoke]") {
    const auto reg = make_registry();
    DataBook db;
    db.active_sheet().add_column(Column::make_numeric("Y", {10, 12, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21}));
    db.active_sheet().add_column(Column::make_numeric("X", {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}));
    db.active_sheet().add_column(Column::make_text("S", {"S1", "S1", "S2", "S2", "S3", "S3", "S4", "S4", "S5", "S5", "S6", "S6"}));
    db.active_sheet().add_column(Column::make_text("P", {"1", "2", "1", "2", "1", "2", "1", "2", "1", "2", "1", "2"}));
    db.active_sheet().add_column(Column::make_text("Q", {"TR", "TR", "TR", "TR", "TR", "TR", "RT", "RT", "RT", "RT", "RT", "RT"}));
    db.active_sheet().add_column(Column::make_numeric("Ev", {12, 18, 25}));
    db.active_sheet().add_column(Column::make_numeric("Tr", {100, 100, 100}));
    db.active_sheet().add_column(Column::make_text("Lbl", {"G1", "G2", "G3"}));

    // RM_ONEWAY
    {
        ProcedureRequest req;
        req.inputs = {{"Y", "Y"}, {"Subject", "S"}, {"Condition", "P"}};
        REQUIRE(run_ok(reg, db, "RM_ONEWAY", req).find_table("anova") != nullptr);
    }
    // RM_FACTORIAL
    {
        ProcedureRequest req;
        req.inputs = {{"Y", "Y"}, {"Subject", "S"}, {"WithinFactor", "P"}, {"BetweenFactor", "Q"}};
        REQUIRE(run_ok(reg, db, "RM_FACTORIAL", req).find_table("anova") != nullptr);
    }
    // GLM
    {
        ProcedureRequest req;
        req.inputs = {{"Y", "Y"}, {"Factors", "Q"}, {"Covariates", "X"}};
        REQUIRE(run_ok(reg, db, "GLM", req).scalars.at("r_squared") > 0.5);
    }
    // HYPTEST2
    {
        ProcedureRequest req;
        req.options = {{"TestType", "mean_t_pooled"}, {"Mean1", 10.0}, {"Mean2", 8.0}, {"StdDev1", 2.0}, {"StdDev2", 2.0}, {"N1", 20.0}, {"N2", 20.0}};
        REQUIRE(run_ok(reg, db, "HYPTEST2", req).find_table("results") != nullptr);
    }
    // COMPAREPROPORTIONS
    {
        ProcedureRequest req;
        req.inputs = {{"Events", "Ev"}, {"Trials", "Tr"}, {"Labels", "Lbl"}};
        REQUIRE(run_ok(reg, db, "COMPAREPROPORTIONS", req).find_table("chi2_test") != nullptr);
    }
    // COMPARERATES
    {
        ProcedureRequest req;
        req.inputs = {{"Events", "Ev"}, {"Exposure", "Tr"}, {"Labels", "Lbl"}};
        REQUIRE(run_ok(reg, db, "COMPARERATES", req).find_table("chi2_test") != nullptr);
    }
    // EQUIVONE
    {
        ProcedureRequest req;
        req.options = {{"SampleMean", 0.05}, {"StdDev", 0.5}, {"N", 40.0}, {"LowerLimit", -1.0}, {"UpperLimit", 1.0}};
        REQUIRE(run_ok(reg, db, "EQUIVONE", req).scalars.at("equivalent") == Approx(1.0));
    }
    // EQUIVPAIRED
    {
        ProcedureRequest req;
        req.inputs = {{"Sample1", "Y"}, {"Sample2", "Y"}};
        req.options = {{"LowerLimit", -1.0}, {"UpperLimit", 1.0}};
        REQUIRE(run_ok(reg, db, "EQUIVPAIRED", req).scalars.at("estimate") == Approx(0.0).margin(1e-10));
    }
    // EQUIVCROSSED
    {
        ProcedureRequest req;
        req.inputs = {{"Y", "Y"}, {"Subject", "S"}, {"Period", "P"}, {"Sequence", "Q"}};
        req.options = {{"LowerLimit", -5.0}, {"UpperLimit", 5.0}};
        REQUIRE(run_ok(reg, db, "EQUIVCROSSED", req).find_table("effects") != nullptr);
    }
    // EQUIVVAR1
    {
        ProcedureRequest req;
        req.options = {{"StdDev", 1.0}, {"N", 50.0}, {"LowerLimit", 0.5}, {"UpperLimit", 2.0}};
        REQUIRE(run_ok(reg, db, "EQUIVVAR1", req).scalars.at("p_tost") < 0.05);
    }
    // EQUIVVAR2
    {
        ProcedureRequest req;
        req.options = {{"StdDev1", 1.0}, {"StdDev2", 1.0}, {"N1", 60.0}, {"N2", 60.0}, {"LowerLimit", 0.5}, {"UpperLimit", 2.0}};
        REQUIRE(run_ok(reg, db, "EQUIVVAR2", req).scalars.at("p_tost") < 0.05);
    }
}
