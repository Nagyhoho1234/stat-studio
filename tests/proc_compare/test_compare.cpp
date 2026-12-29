// =============================================================================
//  test_compare.cpp — tests for all 25 Compare procedures (proc_compare)
// =============================================================================

#include "st/proc/compare.hpp"
#include "st/core/job.hpp"
#include "st/engine/registry.hpp"
#include "st/model/datasheet.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <chrono>
#include <cmath>
#include <limits>
#include <string>
#include <thread>
#include <utility>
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

std::string run_error(const DataBook& db, const std::string& id, const ProcedureRequest& req) {
    const auto reg = make_registry();
    st::core::JobContext job;
    const auto res = reg.find(id)->run(db, req, job);
    INFO("Procedure: " << id);
    REQUIRE_FALSE(res.has_value());
    return res.error().message;
}

ProcedureOutput run_new(const DataBook& db, const std::string& id, nlohmann::json options,
                        std::map<std::string, std::string> inputs = {}) {
    ProcedureRequest req;
    for (const auto& [k, v] : inputs) req.inputs[k] = v;
    req.options = std::move(options);
    return run_ok(make_registry(), db, id, req);
}

double num_cell(const TableOutput& t, std::size_t row, std::size_t col) {
    const auto& c = t.rows.at(row).at(col);
    if (const auto* d = std::get_if<double>(&c)) return *d;
    if (const auto* i = std::get_if<std::int64_t>(&c)) return static_cast<double>(*i);
    return std::numeric_limits<double>::quiet_NaN();
}

bool is_blank(const TableOutput& t, std::size_t row, std::size_t col) {
    return std::holds_alternative<std::monostate>(t.rows.at(row).at(col));
}

std::string text_cell(const TableOutput& t, std::size_t row, std::size_t col) {
    const auto* v = std::get_if<std::string>(&t.rows.at(row).at(col));
    return v ? *v : std::string{};
}

#include "linear_model_cases.inc"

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

    // Capability: the specification asks for a lower bound within a relative error of the estimate, not a two-sided
    // half-width (the old "Margin" option). Its example: Cpk 1.33, 10%, 95% -> 154.
    ProcedureRequest rcap;
    rcap.options = {{"Index", "Cpk"}, {"ExpectedValue", 1.33}, {"RelativeError", 10.0}, {"Confidence", 95.0}};
    const auto ocap = run_ok(reg, db, "SAMSIZECAP", rcap);
    REQUIRE(ocap.scalars.at("required_n") == 154.0);
    REQUIRE(ocap.scalars.at("lower_bound") >= 0.9 * 1.33);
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
    // EQUIVVAR1: limits are differences from the target standard deviation (specification), no longer variances
    {
        ProcedureRequest req;
        req.options = {{"StdDev", 1.0}, {"N", 50.0}, {"Target", 1.0}, {"LowerLimit", -0.5}, {"UpperLimit", 1.0}};
        REQUIRE(run_ok(reg, db, "EQUIVVAR1", req).scalars.at("p_tost") < 0.05);
    }
    // EQUIVVAR2
    {
        ProcedureRequest req;
        req.options = {{"StdDev1", 1.0}, {"StdDev2", 1.0}, {"N1", 60.0}, {"N2", 60.0}, {"LowerLimit", 0.5}, {"UpperLimit", 2.0}};
        REQUIRE(run_ok(reg, db, "EQUIVVAR2", req).scalars.at("p_tost") < 0.05);
    }
}

// ---- Regression tests. Expected values: specification examples, SciPy or statsmodels ("oracle" below) ----

TEST_CASE("Linear models match least squares for rank-deficient designs", "[proc_compare][ANOVA][GLM][rank]") {
    for (const auto& c : kLinearCases) {
        DataBook db;
        db.active_sheet().add_column(Column::make_numeric("Y", c.y));
        std::string factors, covariates;
        for (const auto& [name, v] : c.factors) {
            db.active_sheet().add_column(Column::make_text(name, v));
            factors += (factors.empty() ? "" : ",") + name;
        }
        for (const auto& [name, v] : c.covariates) {
            db.active_sheet().add_column(Column::make_numeric(name, v));
            covariates += (covariates.empty() ? "" : ",") + name;
        }
        INFO(c.name);
        const auto out = run_new(db, c.procedure, {{"MaxOrder", c.max_order}},
                                 {{"Y", "Y"}, {"Factors", factors}, {"Covariates", covariates}});
        CHECK(out.scalars.at("sse") == Approx(c.sse).epsilon(1e-8));
        CHECK(out.scalars.at("df_error") == c.df_error);
        CHECK(out.scalars.at("f_stat") == Approx(c.f).epsilon(1e-7));
        CHECK(out.scalars.at("p_value") == Approx(c.p).epsilon(1e-7));
        CHECK(out.scalars.at("adj_r_squared") == Approx(c.adj_r2).epsilon(1e-7).margin(1e-10));
        bool untestable = false;
        for (const auto& t : c.terms) {
            INFO(t.name);
            CHECK(out.scalars.at("df_" + t.name) == t.df);
            if (t.df > 0) {
                CHECK(out.scalars.at("ss3_" + t.name) == Approx(t.ss3).epsilon(1e-7).margin(1e-7));
            } else {
                CHECK(std::isnan(out.scalars.at("p_" + t.name)));
                untestable = true;
            }
        }
        if (untestable) CHECK_FALSE(out.warnings.empty());
    }
}

TEST_CASE("ANOVA blanks means that empty cells leave undetermined", "[proc_compare][ANOVA][rank]") {
    // Cell a2/b2 is empty. With the interaction, the means of a2 and of b2 would need that cell.
    DataBook db;
    db.active_sheet().add_column(Column::make_numeric("Y", {1, 2, 4, 3, 6, 7}));
    db.active_sheet().add_column(Column::make_text("A", {"a1", "a1", "a1", "a1", "a2", "a2"}));
    db.active_sheet().add_column(Column::make_text("B", {"b1", "b1", "b2", "b2", "b1", "b1"}));
    const auto out = run_new(db, "ANOVA", {{"MaxOrder", 2}}, {{"Y", "Y"}, {"Factors", "A,B"}});
    CHECK(out.scalars.at("sse") == Approx(1.5));
    CHECK(out.scalars.at("df_error") == 3.0);
    CHECK_FALSE(out.warnings.empty());
    const auto* t = out.find_table("ls_means");
    REQUIRE(t != nullptr);
    CHECK(num_cell(*t, 0, 2) == Approx(2.5));  // a1: (1.5 + 3.5) / 2
    CHECK(is_blank(*t, 1, 2));
    CHECK(num_cell(*t, 2, 2) == Approx(4.0));  // b1: (1.5 + 6.5) / 2
    CHECK(is_blank(*t, 3, 2));
}

TEST_CASE("ANOVA never fits more parameters than rows", "[proc_compare][ANOVA][rank]") {
    DataBook db;  // used to read outside the matrix
    db.active_sheet().add_column(Column::make_numeric("Y", {1, 5, 2, 7, 3, 4}));
    db.active_sheet().add_column(Column::make_text("Id", {"a", "b", "c", "d", "e", "f"}));
    db.active_sheet().add_column(Column::make_text("B", {"x", "x", "y", "y", "z", "z"}));
    for (const char* f : {"Id", "Id,B"}) {
        ProcedureRequest req;
        req.inputs = {{"Y", "Y"}, {"Factors", f}};
        CHECK(run_error(db, "ANOVA", req).find("residual degrees of freedom") != std::string::npos);
        CHECK(run_error(db, "GLM", req).find("residual degrees of freedom") != std::string::npos);
    }
    // 2 x 3 with one value per cell: the interaction is dropped, and the user is told
    db.active_sheet().add_column(Column::make_text("A", {"p", "q", "p", "q", "p", "q"}));
    const auto out = run_new(db, "ANOVA", {{"MaxOrder", 2}}, {{"Y", "Y"}, {"Factors", "A,B"}});
    CHECK(out.scalars.at("df_error") == 2.0);
    REQUIRE_FALSE(out.warnings.empty());
    CHECK(out.warnings.front().find("interactions were left out") != std::string::npos);
}

TEST_CASE("ANOVA accepts covariates, keeps scalars without panes and saves aligned columns", "[proc_compare][ANOVA]") {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    DataBook db;
    db.active_sheet().add_column(Column::make_numeric("Y", {1, nan, 3, 4, 100, 6.5, 7}));
    db.active_sheet().add_column(Column::make_text("G", {"a", "a", "a", "b", "b", "b", "b"}));
    ProcedureRequest req;
    req.inputs = {{"Y", "Y"}, {"Factors", "G"}};
    req.excluded_rows = {4};
    req.enabled_outputs = {"ls_means"};
    const auto out = run_ok(make_registry(), db, "ANOVA", req);
    CHECK(out.find_table("anova") == nullptr);
    CHECK(std::isfinite(out.scalars.at("f_G")));
    REQUIRE(out.saveable_columns.size() == 2);
    const auto& fit = out.saveable_columns.front().column;
    REQUIRE(fit.size() == 7);
    CHECK(fit.is_missing(1));
    CHECK(fit.is_missing(4));
    CHECK(fit.as_double(0) == Approx(2.0));
    CHECK(fit.as_double(6) == Approx(17.5 / 3.0));

    db.active_sheet().add_column(Column::make_numeric("X", {1, 2, 3, 4, 5, 6, 8}));
    req.inputs["Covariates"] = "X";
    CHECK(run_ok(make_registry(), db, "ANOVA", req).scalars.count("f_X") == 1);
}

TEST_CASE("Zero and tiny variance never look like a pass", "[proc_compare][zero-variance]") {
    DataBook db;
    db.active_sheet().add_column(Column::make_numeric("C5", {5, 5, 5, 5}));
    db.active_sheet().add_column(Column::make_numeric("C7", {7, 7, 7, 7}));
    db.active_sheet().add_column(Column::make_numeric("V", {1, 2, 3, 5}));
    db.active_sheet().add_column(Column::make_numeric("Tiny", {1e-10, 2e-10, 3e-10, 11e-10, 12e-10, 13e-10}));
    db.active_sheet().add_column(Column::make_text("G", {"a", "a", "a", "b", "b", "b"}));
    db.active_sheet().add_column(Column::make_numeric("Step", {1, 1, 1, 2, 2, 2}));

    const auto diff = run_new(db, "TWOSAM", {}, {{"Sample1", "C5"}, {"Sample2", "C7"}});
    CHECK(std::isinf(diff.scalars.at("t_pooled")));
    CHECK(diff.scalars.at("p_pooled") == 0.0);
    CHECK(std::isnan(diff.scalars.at("f_ratio")));
    const auto same = run_new(db, "TWOSAM", {}, {{"Sample1", "C5"}, {"Sample2", "C5"}});
    CHECK(std::isnan(same.scalars.at("p_pooled")));
    CHECK_FALSE(same.warnings.empty());
    const auto one = run_new(db, "TWOSAM", {}, {{"Sample1", "V"}, {"Sample2", "C5"}});
    CHECK(std::isinf(one.scalars.at("f_ratio")));
    CHECK(one.scalars.at("p_f") == 0.0);

    // Means 2e-10 and 12e-10, within SS 4e-20: F = 1.5e-18 / 1e-20 = 150
    const auto tiny = run_new(db, "ONEWAY", {}, {{"Data", "Tiny"}, {"Group", "G"}});
    CHECK(tiny.scalars.at("f_stat") == Approx(150.0).epsilon(1e-9));
    CHECK(tiny.scalars.at("p_value") == Approx(0.000255217).epsilon(1e-5));
    const auto step = run_new(db, "ONEWAY", {}, {{"Data", "Step"}, {"Group", "G"}});
    CHECK(std::isinf(step.scalars.at("f_stat")));
    CHECK(step.scalars.at("p_value") == 0.0);

    const auto h = run_new(db, "HYPTEST1", {{"SampleMean", 5.0}, {"StdDev", 0.0}, {"N", 10}});
    CHECK(h.scalars.at("p_value") == 0.0);
    CHECK(std::isnan(run_new(db, "HYPTEST1", {{"SampleMean", 0.0}, {"StdDev", 0.0}, {"N", 10}}).scalars.at("p_value")));

    // Equivalence with no spread is decided by position
    const auto in = run_new(db, "EQUIVPAIRED", {{"LowerLimit", -3.0}, {"UpperLimit", 3.0}}, {{"Sample1", "C5"}, {"Sample2", "C7"}});
    CHECK(in.scalars.at("equivalent") == 1.0);
    const auto outside = run_new(db, "EQUIVPAIRED", {{"LowerLimit", -1.0}, {"UpperLimit", 1.0}}, {{"Sample1", "C5"}, {"Sample2", "C7"}});
    CHECK(outside.scalars.at("equivalent") == 0.0);
}

TEST_CASE("Two-sample and paired tests follow the chosen alternative", "[proc_compare][TWOSAM][PAIRED]") {
    DataBook db;
    db.active_sheet().add_column(Column::make_numeric("A", {10, 12, 14, 16, 18}));
    db.active_sheet().add_column(Column::make_numeric("B", {6, 8, 10, 12, 14}));
    db.active_sheet().add_column(Column::make_numeric("D", {2, 4, 6, -1, 10.5, 3.5}));
    db.active_sheet().add_column(Column::make_numeric("Z", {0, 0, 0, 0, 0, 0}));
    auto p = [&](const char* alt, const char* key) {
        return run_new(db, "TWOSAM", {{"Alternative", alt}}, {{"Sample1", "A"}, {"Sample2", "B"}}).scalars.at(key);
    };
    // oracle: scipy.stats.mannwhitneyu, tie and continuity corrected
    CHECK(p("two-sided", "mann_whitney_p") == Approx(0.11384629800665805));
    CHECK(p("Greater", "mann_whitney_p") == Approx(0.056923149003329024));
    CHECK(p("less", "mann_whitney_p") == Approx(0.9634301001705455));
    CHECK(p("greater", "p_f") == Approx(0.5));

    auto q = [&](const char* alt, const char* key) {
        return run_new(db, "PAIRED", {{"Alternative", alt}}, {{"Sample1", "D"}, {"Sample2", "Z"}}).scalars.at(key);
    };
    CHECK(q("two-sided", "wilcoxon_p") == Approx(0.0625));
    CHECK(q("greater", "wilcoxon_p") == Approx(0.03125));
    CHECK(q("less", "wilcoxon_p") == Approx(0.984375));
    CHECK(q("two-sided", "sign_p") == Approx(0.21875));
    CHECK(q("greater", "sign_p") == Approx(0.109375));

    ProcedureRequest bad;
    bad.inputs = {{"Sample1", "A"}, {"Sample2", "B"}};
    bad.options = {{"Alternative", "bigger"}};
    CHECK(run_error(db, "TWOSAM", bad).find("two-sided, greater, less") != std::string::npos);
    bad.options = nlohmann::json::object();
    bad.inputs.erase("Sample2");
    CHECK(run_error(db, "TWOSAM", bad).find("Sample2") != std::string::npos);
}

TEST_CASE("TWOSAM reproduces the specification example", "[proc_compare][TWOSAM][spec]") {
    DataBook db;
    db.active_sheet().add_column(Column::make_numeric("A", {113, 116, 147, 114, 111, 132, 125, 109, 107, 114, 116, 98, 123, 126, 123}));
    db.active_sheet().add_column(Column::make_numeric("B", {112, 106, 100, 100, 100, 96, 97, 98, 104, 93, 96, 98}));
    const auto o = run_new(db, "TWOSAM", {}, {{"Sample1", "A"}, {"Sample2", "B"}});
    CHECK(o.scalars.at("t_welch") == Approx(5.42298).epsilon(1e-5));
    CHECK(o.scalars.at("mann_whitney_p") == Approx(0.00010177233831302964).epsilon(1e-8));  // SciPy; the text prints 0.000101812
    CHECK(o.scalars.at("ks_p") == Approx(0.000131017).epsilon(1e-5));  // large-sample form, as documented
}

TEST_CASE("Pairwise comparison methods and Welch's test", "[proc_compare][ONEWAY]") {
    DataBook db;
    db.active_sheet().add_column(Column::make_numeric("G1", {4, 5, 6, 5, 7}));
    db.active_sheet().add_column(Column::make_numeric("G2", {8, 9, 7, 12, 10, 9}));
    db.active_sheet().add_column(Column::make_numeric("G3", {5, 6, 5, 4}));
    auto table = [&](const char* method) {
        return *run_new(db, "ONEWAY", {{"Method", method}}, {{"Data", "G1,G2,G3"}}).find_table("multiple_range");
    };
    const auto gh = table("games-howell");  // oracle: scipy.stats.tukey_hsd(equal_var=False)
    CHECK(num_cell(gh, 0, 3) == Approx(-6.209898495710711).epsilon(1e-5));
    CHECK(num_cell(gh, 0, 4) == Approx(-1.3234348376226213).epsilon(1e-5));
    CHECK(num_cell(gh, 1, 3) == Approx(-1.5264608008090852).epsilon(1e-5));
    const auto sch = table("Scheffe");
    CHECK(0.5 * (num_cell(sch, 0, 4) - num_cell(sch, 0, 3)) == Approx(2.287242050696344).epsilon(1e-8));
    for (const char* step : {"SNK", "Duncan"}) {
        const auto t = table(step);
        CHECK(text_cell(t, 0, 5) == "*");
        CHECK(text_cell(t, 1, 5).empty());
        CHECK(text_cell(t, 2, 5) == "*");
        CHECK(is_blank(t, 0, 3));
    }
    const auto o = run_new(db, "ONEWAY", {}, {{"Data", "G1,G2,G3"}});  // oracle: statsmodels anova_oneway, scipy kruskal
    CHECK(o.scalars.at("welch_f") == Approx(12.627742342927942).epsilon(1e-9));
    CHECK(o.scalars.at("welch_p") == Approx(0.003349858356734546).epsilon(1e-8));
    CHECK(o.scalars.at("kw_stat") == Approx(10.117521367521363).epsilon(1e-9));
    CHECK(o.scalars.at("kw_p") == Approx(0.006353428542962218).epsilon(1e-8));
    ProcedureRequest bad;
    bad.inputs = {{"Data", "G1,G2,G3"}};
    bad.options = {{"Method", "Tuckey"}};
    CHECK(run_error(db, "ONEWAY", bad).find("Method") != std::string::npos);

    // Wide data: residuals come back as one column per sample
    REQUIRE(o.saveable_columns.size() == 9);
    CHECK(o.saveable_columns[0].column.as_double(0) == Approx(5.4));
}

TEST_CASE("Tukey intervals use accurate studentized range quantiles", "[proc_compare][ONEWAY][tukey]") {
    struct Case { int k; int df; double conf; double q; };  // oracle: scipy.stats.studentized_range.ppf
    for (const Case& c : {Case{10, 10, 99.0, 7.213349202850769}, Case{3, 5, 95.0, 4.601726054362554},
                          Case{4, 20, 95.0, 3.9582935609453833}, Case{3, 2, 95.0, 8.330782645637045},
                          Case{20, 60, 99.9, 6.994835590635151}}) {
        const int n = c.k + c.df;
        std::vector<double> y, g;
        for (int i = 0; i < n; ++i) {
            y.push_back(std::sin(1.7 * i) + 0.1 * (i % c.k));
            g.push_back(i % c.k + 1);
        }
        DataBook db;
        db.active_sheet().add_column(Column::make_numeric("Y", y));
        db.active_sheet().add_column(Column::make_numeric("G", g));
        const auto o = run_new(db, "ONEWAY", {{"Method", "Tukey"}, {"Confidence", c.conf}}, {{"Data", "Y"}, {"Group", "G"}});
        const auto* t = o.find_table("multiple_range");
        const double q = 0.5 * (num_cell(*t, 0, 4) - num_cell(*t, 0, 3)) / num_cell(*t, 0, 2) * std::sqrt(2.0);
        INFO("k=" << c.k << " df=" << c.df);
        CHECK(q == Approx(c.q).epsilon(2e-6));
    }
}

TEST_CASE("ANOM limits follow each sample's own size", "[proc_compare][MULTSAM][anom]") {
    DataBook db;
    db.active_sheet().add_column(Column::make_numeric("A", {1, 2, 3}));
    db.active_sheet().add_column(Column::make_numeric("B", {2, 3, 4, 5, 6, 4, 3, 5, 2}));
    const auto o = run_new(db, "MULTSAM", {}, {{"Data", "A,B"}});
    const auto* t = o.find_table("anom");
    REQUIRE(t != nullptr);
    const double w1 = num_cell(*t, 0, 4) - num_cell(*t, 0, 3);
    const double w2 = num_cell(*t, 1, 4) - num_cell(*t, 1, 3);
    CHECK(w1 / w2 == Approx(std::sqrt((9.0 / 3.0) / (3.0 / 9.0))));  // sqrt((N-n)/(N n)) with N = 12
    // For two samples ANOM is the t-test: |mean - grand| / half-width = |t| / t_crit
    const double t_crit = 2.2281388519649385;                        // t(.975, 10)
    const double half = 0.5 * w1;
    const double grand = 40.0 / 12.0;
    const double t_stat = std::sqrt(o.scalars.at("f_stat"));
    CHECK((grand - 2.0) / half == Approx(t_stat / t_crit).epsilon(1e-9));
}

TEST_CASE("Factor levels keep full precision and numeric order", "[proc_compare][levels]") {
    DataBook db;
    db.active_sheet().add_column(Column::make_numeric("Y", {1, 2, 5, 6, 9, 8}));
    db.active_sheet().add_column(Column::make_numeric("Close", {123456.781, 123456.781, 123456.784, 123456.784, 10, 10}));
    CHECK(run_new(db, "ONEWAY", {}, {{"Data", "Y"}, {"Group", "Close"}}).scalars.at("k") == 3.0);

    db.active_sheet().add_column(Column::make_numeric("S", {1, 1, 1, 2, 2, 2}));
    db.active_sheet().add_column(Column::make_numeric("T", {10, 2, 1, 10, 2, 1}));
    const auto o = run_new(db, "RM_ONEWAY", {}, {{"Y", "Y"}, {"Subject", "S"}, {"Condition", "T"}});
    bool found = false;
    for (const auto& t : o.tables) {
        if (t.rows.size() != 3 || text_cell(t, 0, 0) != "1") continue;
        found = true;
        CHECK(text_cell(t, 1, 0) == "2");
        CHECK(text_cell(t, 2, 0) == "10");
    }
    CHECK(found);
}

TEST_CASE("VARCOMPS uses exact coefficients for unbalanced nesting", "[proc_compare][VARCOMPS]") {
    DataBook db;
    db.active_sheet().add_column(Column::make_numeric("Y", {
        20.456, 20.607, 21.063, 22.387, 19.903, 19.381, 22.996, 20.568, 19.869, 19.484, 19.88, 19.291, 18.579,
        19.437, 19.183, 20.354, 20.647, 15.991, 16.317, 17.995, 15.843, 18.242, 13.087, 13.819, 13.607}));
    db.active_sheet().add_column(Column::make_text("F", {
        "f1", "f1", "f1", "f1", "f1", "f1", "f1", "f2", "f2", "f2", "f3", "f3", "f3",
        "f3", "f3", "f3", "f3", "f4", "f4", "f4", "f4", "f4", "f4", "f4", "f4"}));
    db.active_sheet().add_column(Column::make_text("S", {
        "0", "0", "0", "0", "1", "1", "2", "0", "0", "0", "0", "0", "1",
        "1", "1", "1", "1", "0", "1", "1", "2", "2", "3", "3", "3"}));
    // oracle: E(MS) coefficients computed from the projection matrices in NumPy, then solved
    const auto o = run_new(db, "VARCOMPS", {}, {{"Y", "Y"}, {"Factors", "F,S"}});
    CHECK(o.scalars.at("var_F") == Approx(5.611778644924776).epsilon(1e-9));
    CHECK(o.scalars.at("var_S") == Approx(2.0456095362606233).epsilon(1e-9));
    CHECK(o.scalars.at("var_error") == Approx(0.7129855388888889).epsilon(1e-9));
}

namespace {
// Specification example: 8 patients, 4 times. The data table prints 75 for patient 8 at time 2, but its own results
// (F 35.29 and every value checked below) only follow from 73, which is used here.
DataBook heart_rate() {
    const std::vector<std::vector<double>> v = {{72, 86, 81, 77}, {78, 83, 88, 81}, {71, 82, 81, 75}, {72, 83, 83, 69},
                                                {66, 79, 77, 66}, {74, 83, 84, 77}, {62, 73, 78, 70}, {69, 73, 76, 70}};
    DataBook db;
    for (std::size_t j = 0; j < 4; ++j) {
        std::vector<double> col;
        for (const auto& r : v) col.push_back(r[j]);
        db.active_sheet().add_column(Column::make_numeric("T" + std::to_string(j + 1), col));
    }
    return db;
}
}  // namespace

TEST_CASE("RM_ONEWAY sphericity and multivariate tests match the specification", "[proc_compare][RM_ONEWAY][spec]") {
    const auto o = run_new(heart_rate(), "RM_ONEWAY", {}, {{"Data", "T1,T2,T3,T4"}});
    const auto& s = o.scalars;
    CHECK(s.at("f_stat") == Approx(35.29).epsilon(1e-3));
    CHECK(s.at("mauchly_w") == Approx(0.682477).epsilon(1e-5));
    CHECK(s.at("mauchly_chi2") == Approx(2.18604).epsilon(1e-5));
    CHECK(s.at("mauchly_p") == Approx(0.82285).epsilon(1e-4));
    CHECK(s.at("gg_epsilon") == Approx(0.78935).epsilon(1e-4));
    CHECK(s.at("hf_epsilon") == Approx(1.0));
    CHECK(s.at("wilks_lambda") == Approx(0.0430805).epsilon(1e-5));
    CHECK(s.at("multivariate_f") == Approx(37.0206).epsilon(1e-5));
    CHECK(s.at("multivariate_p") == Approx(0.0008).epsilon(0.07));
}

TEST_CASE("Repeated measures reject duplicates and report dropped subjects", "[proc_compare][RM_ONEWAY][RM_FACTORIAL]") {
    DataBook db;
    db.active_sheet().add_column(Column::make_numeric("Y", {1, 3, 2, 5, 4, 5, 9}));
    db.active_sheet().add_column(Column::make_text("S", {"a", "a", "b", "b", "c", "c", "d"}));
    db.active_sheet().add_column(Column::make_text("C", {"1", "2", "1", "2", "1", "2", "1"}));
    db.active_sheet().add_column(Column::make_text("Dup", {"1", "1", "1", "2", "1", "2", "1"}));
    for (const auto& [id, factor] : {std::pair{"RM_ONEWAY", "Condition"}, std::pair{"RM_FACTORIAL", "WithinFactor"}}) {
        const auto o = run_new(db, id, {}, {{"Y", "Y"}, {"Subject", "S"}, {factor, "C"}});
        REQUIRE_FALSE(o.warnings.empty());
        CHECK(o.warnings.front().find("1 subject(s)") != std::string::npos);
        ProcedureRequest req;
        req.inputs = {{"Y", "Y"}, {"Subject", "S"}, {factor, "Dup"}};
        CHECK(run_error(db, id, req).find("more than one value") != std::string::npos);
    }
}

TEST_CASE("RM_FACTORIAL separates subjects by group and handles unequal groups", "[proc_compare][RM_FACTORIAL]") {
    DataBook db;
    db.active_sheet().add_column(Column::make_numeric("Y", kRmY));
    db.active_sheet().add_column(Column::make_text("S", kRmSubject));
    db.active_sheet().add_column(Column::make_numeric("T", kRmTime));
    db.active_sheet().add_column(Column::make_text("G", kRmGroup));
    const auto o = run_new(db, "RM_FACTORIAL", {}, {{"Y", "Y"}, {"Subject", "S"}, {"WithinFactor", "T"}, {"BetweenFactor", "G"}});
    CHECK(o.scalars.at("ss_error_within") == Approx(kRmSseWithin).epsilon(1e-8));
    CHECK(o.scalars.at("ss_within") == Approx(kRmSsTime).epsilon(1e-8));
    CHECK(o.scalars.at("ss_interaction") == Approx(kRmSsInteraction).epsilon(1e-8));
    CHECK(o.scalars.at("df_error_within") == 16.0);
    CHECK(o.scalars.at("f_between") == Approx(kRmFGroup).epsilon(1e-8));
}

TEST_CASE("Summary-statistics tests are exact and validate their inputs", "[proc_compare][HYPTEST1][HYPTEST2]") {
    DataBook db;
    // specification example: 225 of 500 against 0.5. Its formula is the exact binomial tail doubled (SciPy: 0.0283262);
    // the printed 0.0284265 is the normal approximation with continuity correction.
    const auto prop = run_new(db, "HYPTEST1", {{"TestType", "proportion"}, {"Events", 225}, {"N", 500}, {"NullValue", 0.5}});
    CHECK(prop.scalars.at("p_value") == Approx(0.028326160766195617).epsilon(1e-9));
    CHECK(prop.scalars.at("ci_lower") == Approx(0.405801).epsilon(1e-5));
    CHECK(prop.scalars.at("ci_upper") == Approx(0.494793).epsilon(1e-5));
    // specification example: pooled t
    const auto t = run_new(db, "HYPTEST2", {{"Mean1", 33.5}, {"Mean2", 31.6}, {"StdDev1", 4.33}, {"StdDev2", 5.26}, {"N1", 30}, {"N2", 40}});
    CHECK(t.scalars.at("statistic") == Approx(1.61036).epsilon(1e-5));
    CHECK(t.scalars.at("p_value") == Approx(0.111952).epsilon(1e-5));
    // far tail: 2 * scipy.stats.norm.sf(9)
    const auto z = run_new(db, "HYPTEST1", {{"TestType", "mean_z"}, {"SampleMean", 9.0}, {"StdDev", 1.0}, {"N", 1}});
    CHECK(z.scalars.at("p_value") == Approx(2 * 1.1285884059538324e-19).epsilon(1e-8).margin(0.0));
    // a zero rate cannot produce events
    const auto rate = run_new(db, "HYPTEST1", {{"TestType", "rate"}, {"Events", 5}, {"N", 10}, {"NullValue", 0.0}, {"Alternative", "greater"}});
    CHECK(rate.scalars.at("p_value") == 0.0);
    // no null value given: equal variances
    const auto f = run_new(db, "HYPTEST2", {{"TestType", "variance_f"}, {"StdDev1", 1.0}, {"StdDev2", 1.0}});
    CHECK(f.scalars.at("h0") == 1.0);
    CHECK(f.scalars.at("p_value") == Approx(1.0));
    // declared default for Events is what the code uses
    CHECK(run_new(db, "HYPTEST1", {{"TestType", "rate"}, {"NullValue", 1.0}}).scalars.at("statistic") == 15.0);
    // Fisher z; oracle: NumPy arctanh and scipy.stats.norm
    const auto c1 = run_new(db, "HYPTEST1", {{"TestType", "correlation"}, {"Correlation", 0.6}, {"NullValue", 0.3}, {"N", 30}});
    CHECK(c1.scalars.at("p_value") == Approx(0.04621904686825589).epsilon(1e-9));
    const auto c0 = run_new(db, "HYPTEST1", {{"TestType", "correlation"}, {"Correlation", 0.6}, {"N", 30}});
    CHECK(c0.scalars.at("p_value") == Approx(0.0004570552394050779).epsilon(1e-9));  // scipy.stats.t with r sqrt(28 / (1 - r^2))
    const auto c2 = run_new(db, "HYPTEST2", {{"TestType", "correlation"}, {"Correlation1", 0.6}, {"Correlation2", 0.3}, {"N1", 30}, {"N2", 40}});
    CHECK(c2.scalars.at("p_value") == Approx(0.1296046530218022).epsilon(1e-9));

    const std::vector<std::pair<std::string, nlohmann::json>> bad = {
        {"HYPTEST1", {{"TestType", "proportion"}, {"Events", 50}, {"N", 30}, {"NullValue", 0.5}}},
        {"HYPTEST1", {{"TestType", "proportion"}, {"Events", 5}, {"N", 30}}},
        {"HYPTEST1", {{"StdDev", -1.0}}},
        {"HYPTEST1", {{"TestType", "median"}}},
        {"HYPTEST2", {{"TestType", "proportion"}, {"Events1", 50}, {"N1", 30}}},
        {"HYPTEST2", {{"StdDev2", -1.0}}},
        {"EQUIVTWO", {{"N1", 1}, {"N2", 1}}},
        {"EQUIVVAR1", {{"N", 1}}},
        {"EQUIVVAR2", {{"N1", 1}}},
        {"SAMSIZE1", {{"TestType", "median"}}},
    };
    for (const auto& [id, options] : bad) {
        ProcedureRequest req;
        req.options = options;
        CHECK_FALSE(run_error(db, id, req).empty());
    }
}

TEST_CASE("Comparing proportions and rates: ANOM, warnings and zero counts", "[proc_compare][COMPAREPROPORTIONS][COMPARERATES]") {
    DataBook db;  // specification example: events With, trials With + Without
    db.active_sheet().add_column(Column::make_numeric("E", {5, 8, 18, 3, 17, 11, 25, 19, 18}));
    db.active_sheet().add_column(Column::make_numeric("N", {23, 43, 43, 41, 41, 42, 42, 39, 36}));
    const auto o = run_new(db, "COMPAREPROPORTIONS", {}, {{"Events", "E"}, {"Trials", "N"}});
    CHECK(o.scalars.at("chi2") == Approx(41.38).epsilon(1e-3));
    const auto* t = o.find_table("anom");
    REQUIRE(t != nullptr);
    CHECK(o.scalars.at("anom_beyond") == 2.0);
    CHECK(text_cell(*t, 3, 5) == "*");
    CHECK(text_cell(*t, 6, 5) == "*");

    DataBook bad;
    bad.active_sheet().add_column(Column::make_numeric("E", {9, 3, 0}));
    bad.active_sheet().add_column(Column::make_numeric("N", {5, 10, 12}));
    const auto w = run_new(bad, "COMPAREPROPORTIONS", {}, {{"Events", "E"}, {"Trials", "N"}});
    CHECK(w.scalars.at("k") == 2.0);
    REQUIRE_FALSE(w.warnings.empty());
    CHECK(w.warnings.front().find("row 1") != std::string::npos);
    const auto r = run_new(bad, "COMPARERATES", {}, {{"Events", "E"}, {"Exposure", "N"}});
    CHECK(r.find_table("pairwise")->rows.size() == 3);
    // 9 events in 5 units against 0 in 12: given 9 in total, the Clopper-Pearson lower limit is p = 0.025^(1/9),
    // and the rate ratio limit is p / (1 - p) * 12 / 5
    CHECK(text_cell(*r.find_table("pairwise"), 1, 1) == "Infinity");
    const double p_lo = std::pow(0.025, 1.0 / 9.0);
    CHECK(num_cell(*r.find_table("pairwise"), 1, 2) == Approx(12.0 / 5.0 * p_lo / (1.0 - p_lo)).epsilon(1e-8));
}

TEST_CASE("Equivalence tests reproduce the specification examples", "[proc_compare][equivalence][spec]") {
    DataBook db;
    const auto one = run_new(db, "EQUIVONE", {{"SampleMean", 744.26}, {"StdDev", 46.5586}, {"N", 50}, {"LowerLimit", 725}, {"UpperLimit", 775}});
    CHECK(one.scalars.at("p_lower") == Approx(0.00260204).epsilon(1e-3));
    CHECK(one.scalars.at("p_upper") == Approx(1.192740194791274e-05).epsilon(1e-8));  // SciPy t(49) tail; the text prints 0.0000120654

    // Limits on the standard deviation: target 50 +/- 5
    const auto v1 = run_new(db, "EQUIVVAR1", {{"StdDev", 46.5586}, {"N", 50}, {"Target", 50.0}, {"LowerLimit", -5.0}, {"UpperLimit", 5.0}});
    CHECK(v1.scalars.at("chi2_lower") == Approx(52.4531).epsilon(1e-5));
    CHECK(v1.scalars.at("chi2_upper") == Approx(35.1133).epsilon(1e-5));
    CHECK(v1.scalars.at("p_lower") == Approx(0.3416).epsilon(1e-3));
    CHECK(v1.scalars.at("p_upper") == Approx(0.0676).epsilon(1e-3));
    // Limits on the ratio of standard deviations; 0.8 and 1.2 are the defaults
    const auto v2 = run_new(db, "EQUIVVAR2", {{"StdDev1", 46.5586}, {"StdDev2", 40.3782}, {"N1", 50}, {"N2", 50}});
    CHECK(v2.scalars.at("ratio") == Approx(1.15306).epsilon(1e-5));
    CHECK(v2.scalars.at("f_lower") == Approx(2.07743).epsilon(1e-5));
    CHECK(v2.scalars.at("p_lower") == Approx(0.0059).epsilon(1e-2));
    CHECK(v2.scalars.at("p_upper") == Approx(0.3906).epsilon(1e-3));
    CHECK(v2.scalars.at("ci_lower") == Approx(0.909508).epsilon(1e-5));
    CHECK(v2.scalars.at("ci_upper") == Approx(1.46184).epsilon(1e-5));

    // Noninferiority looks at one limit only
    const auto ni = run_new(db, "EQUIVVAR2", {{"StdDev1", 46.5586}, {"StdDev2", 40.3782}, {"N1", 50}, {"N2", 50}, {"Hypothesis", "noninferior-lower"}});
    CHECK(ni.scalars.at("p_tost") == Approx(0.0059).epsilon(1e-2));
    CHECK(ni.scalars.at("equivalent") == 1.0);
}

TEST_CASE("EQUIVCROSSED direction and ratio match the specification example", "[proc_compare][EQUIVCROSSED][spec]") {
    DataBook db;
    db.active_sheet().add_column(Column::make_numeric("Y", kCrossY));
    db.active_sheet().add_column(Column::make_numeric("S", kCrossSubject));
    db.active_sheet().add_column(Column::make_numeric("P", kCrossPeriod));
    db.active_sheet().add_column(Column::make_text("Q", kCrossSequence));
    const std::map<std::string, std::string> in = {{"Y", "Y"}, {"Subject", "S"}, {"Period", "P"}, {"Sequence", "Q"}};
    const auto d = run_new(db, "EQUIVCROSSED", {{"LowerLimit", -10.0}, {"UpperLimit", 10.0}}, in);
    CHECK(d.scalars.at("treatment_effect") == Approx(-2.2875).epsilon(1e-4));  // test - reference
    CHECK(d.scalars.at("std_error") == Approx(3.73326).epsilon(1e-4));
    CHECK(d.scalars.at("p_treatment") == Approx(0.5463).epsilon(1e-3));
    CHECK(d.scalars.at("sequence_effect") == Approx(-9.59167).epsilon(1e-4));
    CHECK(d.scalars.at("period_effect") == Approx(-1.73125).epsilon(1e-4));
    CHECK(d.scalars.at("p_period") == Approx(0.6474).epsilon(1e-3));
    CHECK(text_cell(*d.find_table("confidence_interval"), 0, 0) == "T - R");

    const auto r = run_new(db, "EQUIVCROSSED", {{"Comparison", "ratio"}}, in);  // limits default to 0.9 and 1.1
    CHECK(r.scalars.at("ratio") == Approx(0.972293).epsilon(1e-4));
    CHECK(r.scalars.at("t_lower") == Approx(1.66674).epsilon(5e-3));
    CHECK(r.scalars.at("t_upper") == Approx(2.68508).epsilon(5e-3));
    CHECK(r.scalars.at("ci_lower") == Approx(0.897871).epsilon(1e-3));
    CHECK(r.scalars.at("ci_upper") == Approx(1.05193).epsilon(1e-3));
}

TEST_CASE("EQUIVCROSSED log analysis gives T/R and rejects bad layouts", "[proc_compare][EQUIVCROSSED]") {
    // Test doubles the response and there is no period effect: ln(T/R) = ln 2
    DataBook db;
    db.active_sheet().add_column(Column::make_numeric("Y", {10, 20, 12, 24.5, 21, 10.5, 25, 12}));
    db.active_sheet().add_column(Column::make_numeric("S", {1, 1, 2, 2, 3, 3, 4, 4}));
    db.active_sheet().add_column(Column::make_numeric("P", {1, 2, 1, 2, 1, 2, 1, 2}));
    db.active_sheet().add_column(Column::make_text("Q", {"RT", "RT", "RT", "RT", "TR", "TR", "TR", "TR"}));
    db.active_sheet().add_column(Column::make_numeric("P1", {1, 1, 1, 2, 1, 2, 1, 2}));
    db.active_sheet().add_column(Column::make_numeric("Zero", {0, 20, 12, 24.5, 21, 10.5, 25, 12}));
    const auto o = run_new(db, "EQUIVCROSSED", {{"LogTransform", true}}, {{"Y", "Y"}, {"Subject", "S"}, {"Period", "P"}, {"Sequence", "Q"}});
    const double expected = (std::log(2.0) + std::log(24.5 / 12.0) + std::log(2.0) + std::log(25.0 / 12.0)) / 4.0;
    CHECK(o.scalars.at("estimate") == Approx(expected).epsilon(1e-10));
    CHECK(text_cell(*o.find_table("confidence_interval"), 0, 0) == "ln(T/R)");
    ProcedureRequest req;
    req.inputs = {{"Y", "Y"}, {"Subject", "S"}, {"Period", "P1"}, {"Sequence", "Q"}};
    CHECK(run_error(db, "EQUIVCROSSED", req).find("more than one value") != std::string::npos);
    req.inputs = {{"Y", "Zero"}, {"Subject", "S"}, {"Period", "P"}, {"Sequence", "Q"}};
    req.options = {{"LogTransform", true}};
    CHECK(run_error(db, "EQUIVCROSSED", req).find("positive") != std::string::npos);
}

TEST_CASE("MEDIANPOLISH honours excluded rows, empty rows and duplicates", "[proc_compare][MEDIANPOLISH]") {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    DataBook db;
    db.active_sheet().add_column(Column::make_numeric("C1", {7, 9, 12, 900, nan}));
    db.active_sheet().add_column(Column::make_numeric("C2", {8, 10, 13, -50, nan}));
    db.active_sheet().add_column(Column::make_numeric("C3", {12, 14, 17, 3, nan}));
    ProcedureRequest req;
    req.inputs = {{"Data", "C1,C2,C3"}};
    req.excluded_rows = {3};
    const auto o = run_ok(make_registry(), db, "MEDIANPOLISH", req);
    CHECK(o.scalars.at("grand_effect") == Approx(10.0));
    CHECK(o.scalars.at("n_rows") == 3.0);
    CHECK_FALSE(o.warnings.empty());

    DataBook dup;
    dup.active_sheet().add_column(Column::make_numeric("Y", {1, 2, 3, 4, 5}));
    dup.active_sheet().add_column(Column::make_numeric("R", {1, 1, 2, 2, 2}));
    dup.active_sheet().add_column(Column::make_numeric("C", {1, 2, 1, 2, 2}));
    ProcedureRequest d;
    d.inputs = {{"Y", "Y"}, {"Row", "R"}, {"Col", "C"}};
    CHECK(run_error(dup, "MEDIANPOLISH", d).find("more than one value") != std::string::npos);
}

TEST_CASE("ITEMRELIABILITY bound matches the specification; undefined entries are blank", "[proc_compare][ITEMRELIABILITY][spec]") {
    const std::vector<std::vector<double>> q = {
        {5, 4, 4, 5, 5, 5}, {4, 4, 5, 4, 1, 5}, {4, 4, 4, 5, 3, 4}, {3, 3, 2, 4, 3, 4}, {5, 3, 4, 4, 5, 5},
        {1, 2, 2, 3, 5, 3}, {2, 2, 4, 3, 3, 3}, {1, 1, 2, 3, 5, 2}, {4, 5, 4, 5, 3, 5}, {3, 4, 4, 4, 2, 4},
        {4, 4, 5, 5, 3, 4}, {5, 5, 4, 5, 3, 5}, {4, 3, 4, 4, 2, 4}, {3, 2, 2, 4, 2, 2}, {3, 4, 3, 3, 1, 1}};
    DataBook db;
    for (std::size_t j = 0; j < 6; ++j) {
        std::vector<double> col;
        for (const auto& r : q) col.push_back(r[j]);
        db.active_sheet().add_column(Column::make_numeric("Q" + std::to_string(j + 1), col));
    }
    db.active_sheet().add_column(Column::make_numeric("K", std::vector<double>(15, 3.0)));
    const auto o = run_new(db, "ITEMRELIABILITY", {}, {{"Data", "Q1,Q2,Q3,Q4,Q5,Q6"}});
    CHECK(o.scalars.at("cronbach_alpha") == Approx(0.772503).epsilon(1e-5));
    CHECK(o.scalars.at("alpha_lower_bound") == Approx(0.582388).epsilon(1e-5));
    CHECK(is_blank(*run_new(db, "ITEMRELIABILITY", {}, {{"Data", "Q1,Q2"}}).find_table("item_stats"), 0, 7));
    CHECK(is_blank(*run_new(db, "ITEMRELIABILITY", {}, {{"Data", "Q1,Q2,K"}}).find_table("item_stats"), 2, 5));
}

TEST_CASE("Sample sizes: exact tests, honest limits and fast tolerance search", "[proc_compare][SAMSIZE]") {
    DataBook db;
    auto n1 = [&](nlohmann::json o) { return run_new(db, "SAMSIZE1", std::move(o)).scalars.at("required_n"); };
    // oracle: scipy.stats.binom / poisson, two-sided test with alpha/2 in each tail
    CHECK(n1({{"TestType", "proportion"}, {"P0", 0.5}, {"P1", 0.65}}) == 90.0);
    CHECK(n1({{"TestType", "proportion"}, {"P0", 0.05}, {"P1", 0.15}}) == 67.0);
    CHECK(n1({{"TestType", "rate"}, {"Rate0", 1.0}, {"Rate1", 1.5}}) == 41.0);
    CHECK(n1({{"Delta", 3.0}, {"StdDev", 3.0}, {"Power", 0.9}}) == 13.0);

    auto error = [&](const char* id, nlohmann::json o) {
        ProcedureRequest req;
        req.options = std::move(o);
        return run_error(db, id, req);
    };
    CHECK(error("SAMSIZE1", {{"Delta", 1e-6}}).find("more than 1000000") != std::string::npos);
    CHECK(error("SAMSIZE2", {{"Delta", 1e-6}}).find("more than 1000000") != std::string::npos);
    CHECK(error("SAMSIZE1", {{"TestType", "proportion"}, {"P0", 0.5}, {"P1", 0.5}}).find("no difference") != std::string::npos);

    // oracle: chi-squared bounds from the specification evaluated with SciPy
    CHECK(run_new(db, "SAMSIZECAP", {{"Index", "Cp"}}).scalars.at("required_n") == 139.0);
    CHECK(run_new(db, "SAMSIZECAP", {{"Index", "Cpm"}, {"MeanMinusTarget", 0.5}}).scalars.at("required_n") == 123.0);

    // One-sided normal: oracle scipy.stats.nct, k(67) = 1.998706 is the first <= 2
    const auto tol = run_new(db, "SAMSIZETOL", {{"Distribution", "normal"}, {"Sided", "one-sided"}, {"TargetK", 2.0}});
    CHECK(tol.scalars.at("required_n") == 67.0);
    CHECK(tol.scalars.at("achieved_k") == Approx(1.998705988967953).epsilon(1e-7));
    // used to hang: k very close to its limit 1.644854
    CHECK(run_new(db, "SAMSIZETOL", {{"Distribution", "normal"}, {"Sided", "one-sided"}, {"TargetK", 1.655}}).scalars.at("required_n") > 10000.0);
    CHECK(error("SAMSIZETOL", {{"Distribution", "normal"}, {"TargetK", 1.5}}).find("TargetK") != std::string::npos);

    // Tolerance limits inside 20-80 with mean 50, sd 10. The specification prints 244 from a simulation; its own
    // definition gives 88.8% at 244 (confirmed with 4 million simulated samples) and first reaches 90% at 254.
    const auto inc = run_new(db, "SAMSIZETOL", {{"Distribution", "normal"}, {"Coverage", 0.99}, {"LowerSpec", 20.0}, {"UpperSpec", 80.0},
                                                {"Mean", 50.0}, {"StdDev", 10.0}, {"InclusionPct", 90.0}});
    CHECK(inc.scalars.at("required_n") == 254.0);
    CHECK(inc.scalars.at("achieved_inclusion") == Approx(90.03843615349385).epsilon(1e-7));
}

namespace {

// Height of a plotted line at x, by linear interpolation.
double curve_at(const PlotSpec& p, double x) {
    const auto& s = p.series.at(0);
    for (std::size_t i = 1; i < s.x.size(); ++i) {
        if (s.x[i - 1] <= x + 1e-12 && x <= s.x[i] + 1e-12) {
            return s.y[i - 1] + (s.y[i] - s.y[i - 1]) * (x - s.x[i - 1]) / (s.x[i] - s.x[i - 1]);
        }
    }
    return std::numeric_limits<double>::quiet_NaN();
}

const PlotSpec& plot_named(const ProcedureOutput& o, const std::string& key) {
    for (const auto& p : o.plots) {
        if (p.key == key) return p;
    }
    FAIL("no plot " << key);
    return o.plots.front();
}

// The three samples of the equivalence specification, as columns of summary statistics.
DataBook yield_statistics() {
    DataBook db;
    db.active_sheet().add_column(Column::make_numeric("n", {50, 50, 50}));
    db.active_sheet().add_column(Column::make_numeric("mean", {744.26, 752.64, 775.68}));
    db.active_sheet().add_column(Column::make_numeric("sd", {46.5586, 40.3782, 49.4981}));
    db.active_sheet().add_column(Column::make_text("method", {"A", "B", "C"}));
    return db;
}
const std::map<std::string, std::string> kYieldInputs = {{"Sizes", "n"}, {"Means", "mean"}, {"StdDevs", "sd"}, {"Labels", "method"}};

// Milliken and Johnson heart rates: 24 subjects, 3 drugs, 4 times.
DataBook drug_heart_rate() {
    const std::vector<double> y = {
        72, 86, 81, 77, 78, 83, 88, 81, 71, 82, 81, 75, 72, 83, 83, 69, 66, 79, 77, 66, 74, 83, 84, 77, 62, 73, 78, 70, 69, 75, 76, 70,
        85, 86, 83, 80, 82, 86, 80, 84, 71, 78, 70, 75, 83, 88, 79, 81, 86, 85, 76, 76, 85, 82, 83, 80, 79, 83, 80, 81, 83, 84, 78, 81,
        69, 73, 72, 74, 66, 62, 67, 73, 84, 90, 88, 87, 80, 81, 77, 72, 72, 72, 69, 70, 65, 62, 65, 61, 75, 69, 69, 68, 71, 70, 65, 63};
    std::vector<std::string> drug, time;
    std::vector<double> subject;
    for (int i = 0; i < 96; ++i) {
        drug.push_back(i < 32 ? "AX23" : (i < 64 ? "BWW9" : "CONTROL"));
        subject.push_back(i / 4 + 1);
        time.push_back("T" + std::to_string(i % 4 + 1));
    }
    DataBook db;
    db.active_sheet().add_column(Column::make_numeric("HR", y));
    db.active_sheet().add_column(Column::make_text("Drug", drug));
    db.active_sheet().add_column(Column::make_numeric("Subject", subject));
    db.active_sheet().add_column(Column::make_text("Time", time));
    return db;
}

struct CancelResult {
    bool cancelled{false};
    double seconds{0.0};  // from the request to the return
};

CancelResult cancel_after(const DataBook& db, const std::string& id, const ProcedureRequest& req, int delay_ms) {
    const auto reg = make_registry();
    st::core::JobContext job;
    std::chrono::steady_clock::time_point asked;
    std::thread stopper([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
        asked = std::chrono::steady_clock::now();
        job.request_cancel();
    });
    const auto res = execute_procedure(*reg.find(id), db, req, job);
    const auto end = std::chrono::steady_clock::now();
    stopper.join();
    return {!res.has_value() && res.error().code == st::core::ErrorCode::Cancelled, std::chrono::duration<double>(end - asked).count()};
}

}  // namespace

TEST_CASE("Friedman test corrects for ties", "[proc_compare][RM_ONEWAY][friedman]") {
    // oracle: scipy.stats.friedmanchisquare; several patients have equal values at different times
    const auto o = run_new(heart_rate(), "RM_ONEWAY", {}, {{"Data", "T1,T2,T3,T4"}});
    CHECK(o.scalars.at("friedman_q") == Approx(20.692307692307676).epsilon(1e-10));
    CHECK(o.scalars.at("friedman_p") == Approx(0.00012195790963640919).epsilon(1e-8));
}

TEST_CASE("VARCOMPS keeps scalars and plot when its tables are off", "[proc_compare][VARCOMPS][panes]") {
    DataBook db;
    db.active_sheet().add_column(Column::make_numeric("Y", {10, 12, 14, 16, 20, 22}));
    db.active_sheet().add_column(Column::make_text("G", {"a", "a", "b", "b", "c", "c"}));
    ProcedureRequest req;
    req.inputs = {{"Y", "Y"}, {"Factors", "G"}};
    const auto all = run_ok(make_registry(), db, "VARCOMPS", req);
    req.enabled_outputs = {"plot"};
    const auto o = run_ok(make_registry(), db, "VARCOMPS", req);
    CHECK(o.tables.empty());
    REQUIRE(o.plots.size() == 1);
    CHECK(o.scalars == all.scalars);
    // Group means 11, 15, 21: MSB = 2 * 50.6667 / 2 = 50.6667, MSE = 2, component = (50.6667 - 2) / 2
    const auto& y = o.plots[0].series.at(0).y;
    REQUIRE(y.size() == 2);
    CHECK(y[0] / (y[0] + y[1]) == Approx(24.3333333333 / 26.3333333333).epsilon(1e-9));
}

TEST_CASE("Long ANOVA and Games-Howell runs stop when cancelled", "[proc_compare][cancel]") {
    const int n = 6000;
    std::vector<double> y;
    std::vector<double> a, b, g;
    std::vector<double> a2, b2;
    for (int i = 0; i < n; ++i) {
        const int u = (i * 7919) % 104729;
        y.push_back(std::sin(0.37 * u) + 0.01 * (i % 40));
        a.push_back(i % 40);
        b.push_back((i / 40) % 40);
        a2.push_back(i % 40);
        b2.push_back((i / 40 + (i % 40 < 20 ? 0 : 1)) % 37 + (i % 40 == 7 ? 3 : 0));
        g.push_back(i % 30);
    }
    DataBook db;
    db.active_sheet().add_column(Column::make_numeric("Y", y));
    db.active_sheet().add_column(Column::make_numeric("A", a));
    db.active_sheet().add_column(Column::make_numeric("B", b));
    db.active_sheet().add_column(Column::make_numeric("A2", a2));
    db.active_sheet().add_column(Column::make_numeric("B2", b2));
    db.active_sheet().add_column(Column::make_numeric("G", g));

    ProcedureRequest full, deficient, gh;
    full.inputs = {{"Y", "Y"}, {"Factors", "A,B"}};
    deficient.inputs = {{"Y", "Y"}, {"Factors", "A2,B2"}};
    gh.inputs = {{"Data", "Y"}, {"Group", "G"}};
    gh.options = {{"Method", "Games-Howell"}};
    for (const auto& [id, req] : {std::pair{"ANOVA", full}, std::pair{"ANOVA", deficient}, std::pair{"ONEWAY", gh}}) {
        const auto r = cancel_after(db, id, req, 400);
        INFO(id << " returned " << r.seconds << " s after the request");
        CHECK(r.cancelled);
        CHECK(r.seconds < 25.0);  // one matrix step is not interrupted: 5 s on an idle computer
    }
}

TEST_CASE("Wald-Wolfowitz runs test", "[proc_compare][TWOSAM][runs]") {
    DataBook db;
    db.active_sheet().add_column(Column::make_numeric("A", {113, 116, 147, 114, 111, 132, 125, 109, 107, 114, 116, 98, 123, 126, 123}));
    db.active_sheet().add_column(Column::make_numeric("B", {112, 106, 100, 100, 100, 96, 97, 98, 104, 93, 96, 98}));
    const auto o = run_new(db, "TWOSAM", {}, {{"Sample1", "A"}, {"Sample2", "B"}});
    CHECK(o.scalars.at("cross_sample_ties") == 2.0);
    CHECK(o.scalars.at("runs_min") == 6.0);
    CHECK(o.scalars.at("runs_max") == 6.0);
    CHECK(o.scalars.at("runs_p_exact") == Approx(0.0006969683372967799).epsilon(1e-10));  // printed 0.0007
    // Formulas (28) and (29); the text prints -3.12406 and -2.93662, which do not follow from its own variance
    CHECK(o.scalars.at("runs_z") == Approx(-3.3135675230376296).epsilon(1e-10));
    CHECK(o.scalars.at("runs_z_cc") == Approx(-3.114753471655372).epsilon(1e-10));
    CHECK(o.scalars.at("runs_p_z_cc") == Approx(0.0009204935295192294).epsilon(1e-9));

    // Every order of the tied values enumerated: 6 to 8 runs, average 20/3, average exact p 0.748677
    db.active_sheet().add_column(Column::make_numeric("X", {1, 2, 2, 3, 5}));
    db.active_sheet().add_column(Column::make_numeric("Y", {2, 3, 4, 4, 6}));
    const auto t = run_new(db, "TWOSAM", {{"MonteCarloIterations", 200000}}, {{"Sample1", "X"}, {"Sample2", "Y"}});
    CHECK(t.scalars.at("runs_min") == 6.0);
    CHECK(t.scalars.at("runs_max") == 8.0);
    CHECK(t.scalars.at("runs") == Approx(20.0 / 3.0).margin(0.01));
    CHECK(t.scalars.at("runs_p_exact") == Approx(0.7486772486772485).margin(0.002));
    const auto* table = t.find_table("wald_wolfowitz");
    REQUIRE(table != nullptr);
    CHECK(num_cell(*table, 0, 2) == Approx(0.6428571428571428).epsilon(1e-10));
    CHECK(num_cell(*table, 0, 4) == Approx(0.9603174603174602).epsilon(1e-10));
}

TEST_CASE("Sample sizes for a confidence interval width", "[proc_compare][SAMSIZE][interval]") {
    // oracle: the specification's inequalities searched one n at a time with SciPy
    DataBook db;
    auto n1 = [&](nlohmann::json o) {
        if (!o.contains("Control")) o["Control"] = "absolute_error";
        return run_new(db, "SAMSIZE1", std::move(o)).scalars.at("required_n");
    };
    CHECK(n1({{"TestType", "mean_z"}, {"StdDev", 5.0}, {"AbsoluteError", 1.0}}) == 97.0);
    CHECK(n1({{"TestType", "mean_t"}, {"StdDev", 5.0}, {"AbsoluteError", 1.0}}) == 99.0);
    CHECK(n1({{"TestType", "mean_t"}, {"StdDev", 5.0}, {"Mean", 20.0}, {"Control", "relative_error"}}) == 27.0);  // 10%
    CHECK(n1({{"TestType", "variance"}, {"StdDev", 3.0}, {"AbsoluteError", 0.5}}) == 95.0);
    CHECK(n1({{"TestType", "proportion"}, {"P0", 0.5}, {"AbsoluteError", 0.03}}) == 1098.0);
    CHECK(n1({{"TestType", "proportion"}, {"P0", 0.1}, {"AbsoluteError", 0.05}}) == 202.0);
    CHECK(n1({{"TestType", "rate"}, {"Rate0", 2.0}, {"AbsoluteError", 0.25}}) == 139.0);

    auto n2 = [&](nlohmann::json o) {
        o["Control"] = "absolute_error";
        return run_new(db, "SAMSIZE2", std::move(o)).scalars.at("required_n1");
    };
    CHECK(n2({{"TestType", "means_z"}, {"StdDev", 3.0}, {"AbsoluteError", 1.0}}) == 70.0);
    CHECK(n2({{"TestType", "means_t"}, {"StdDev", 3.0}, {"AbsoluteError", 1.0}}) == 71.0);
    CHECK(n2({{"TestType", "sigmas"}, {"SigmaRatio", 1.0}, {"AbsoluteError", 0.2}}) == 118.0);
    CHECK(n2({{"TestType", "sigmas"}, {"SigmaRatio", 1.5}, {"AbsoluteError", 0.4}, {"Ratio", 2.0}}) == 58.0);
    CHECK(n2({{"TestType", "proportions"}, {"P1", 0.5}, {"P2", 0.5}, {"AbsoluteError", 0.1}}) == 193.0);
    CHECK(n2({{"TestType", "rates"}, {"Rate1", 2.0}, {"Rate2", 2.0}, {"AbsoluteError", 0.3}}) == 171.0);
    CHECK(n2({{"TestType", "k_means"}, {"NumMeans", 3}, {"StdDev", 3.0}, {"AbsoluteError", 2.0}}) == 26.0);

    // Power of the two added comparisons, and power of a given sample size
    const auto k = run_new(db, "SAMSIZE2", {{"TestType", "k_means"}, {"NumMeans", 3}, {"StdDev", 3.0}, {"Delta", 3.0}, {"Power", 0.9}});
    CHECK(k.scalars.at("required_n1") == 27.0);
    CHECK(k.scalars.at("total_n") == 81.0);
    CHECK(k.scalars.at("achieved_power") == Approx(0.9077108360598454).epsilon(1e-8));
    const auto s = run_new(db, "SAMSIZE2", {{"TestType", "sigmas"}, {"SigmaRatio", 1.5}});
    CHECK(s.scalars.at("required_n1") == 50.0);
    CHECK(s.scalars.at("achieved_power") == Approx(0.8023131349923541).epsilon(1e-8));
    const auto given = run_new(db, "SAMSIZE1", {{"Control", "sample_size"}, {"SampleSize", 25}, {"Delta", 2.0}, {"StdDev", 5.0}});
    CHECK(given.scalars.at("required_n") == 25.0);
    CHECK(given.scalars.at("achieved_power") == Approx(0.4840182806955762).epsilon(1e-8));

    ProcedureRequest req;
    req.options = {{"Control", "absolute_error"}};
    CHECK(run_error(db, "SAMSIZE1", req).find("AbsoluteError") != std::string::npos);
    req.options = {{"Control", "relative_error"}};
    CHECK(run_error(db, "SAMSIZE1", req).find("Mean") != std::string::npos);
}

TEST_CASE("Power curves of the summary-statistics tests", "[proc_compare][HYPTEST1][HYPTEST2][power]") {
    // oracle: scipy.stats (nct, norm, binom, poisson, chi2, f)
    DataBook db;
    auto power = [&](const std::string& id, nlohmann::json o, double x) {
        return curve_at(plot_named(run_new(db, id, std::move(o)), "power_curve"), x);
    };
    CHECK(power("HYPTEST1", {{"N", 25}, {"StdDev", 9.0}, {"AssumedSigma", 5.0}}, 2.0) == Approx(0.4840182806955762).epsilon(1e-7));
    CHECK(power("HYPTEST1", {{"N", 25}, {"StdDev", 5.0}, {"TestType", "mean_z"}}, 2.0) == Approx(0.5160052739761748).epsilon(1e-9));
    CHECK(power("HYPTEST1", {{"N", 25}, {"StdDev", 5.0}, {"Alternative", "greater"}}, 2.0) == Approx(0.6172589974403255).epsilon(1e-7));
    CHECK(power("HYPTEST1", {{"N", 25}, {"StdDev", 5.0}, {"Alternative", "greater"}}, -1.0) == Approx(0.004430447735830165).epsilon(1e-6));
    CHECK(power("HYPTEST1", {{"N", 25}, {"StdDev", 5.0}}, 0.0) == Approx(0.05).epsilon(1e-9));
    CHECK(power("HYPTEST1", {{"TestType", "proportion"}, {"N", 100}, {"Events", 50}, {"NullValue", 0.5}}, 0.4) == Approx(0.4620933823483936).epsilon(1e-8));
    CHECK(power("HYPTEST1", {{"TestType", "proportion"}, {"N", 500}, {"Events", 250}, {"NullValue", 0.5}}, 0.45) == Approx(0.5894567759766518).margin(1e-3));  // text: about 60%
    CHECK(power("HYPTEST1", {{"TestType", "rate"}, {"N", 100}, {"Events", 100}, {"NullValue", 1.0}}, 1.3) == Approx(0.7964094932773366).epsilon(1e-8));
    CHECK(power("HYPTEST1", {{"TestType", "stddev"}, {"N", 25}, {"NullValue", 1.0}}, 1.5) == Approx(0.8268225141544399).margin(1e-3));
    CHECK(power("HYPTEST1", {{"TestType", "correlation"}, {"N", 28}}, 0.5) == Approx(0.7842334913443364).margin(1e-3));

    CHECK(power("HYPTEST2", {{"N1", 30}, {"N2", 40}, {"StdDev1", 4.33}, {"StdDev2", 5.26}}, 3.0) == Approx(0.7076984922953592).margin(1e-3));  // text: about 70%
    CHECK(power("HYPTEST2", {{"TestType", "variance_f"}}, 2.0) == Approx(0.4478027299446935).margin(1e-3));
    CHECK(power("HYPTEST2", {{"TestType", "proportion"}, {"N1", 100}, {"N2", 100}, {"Events1", 60}, {"Events2", 40}}, 0.2) == Approx(0.8122918205911365).margin(1e-3));

    // Not available for two correlations; nothing to draw without variation
    for (const auto& p : run_new(db, "HYPTEST2", {{"TestType", "correlation"}, {"Correlation1", 0.5}}).plots) CHECK(p.key != "power_curve");
    const auto flat = run_new(db, "HYPTEST1", {{"StdDev", 0.0}, {"SampleMean", 1.0}});
    for (const auto& p : flat.plots) CHECK(p.key != "power_curve");
    CHECK_FALSE(flat.warnings.empty());
}

TEST_CASE("Equivalence of three samples matches the specification", "[proc_compare][equivalence][multi][spec]") {
    const auto db = yield_statistics();
    const auto one = run_new(db, "EQUIVONE", {{"Target", 750.0}, {"LowerLimit", -25.0}, {"UpperLimit", 25.0}}, kYieldInputs);
    CHECK(one.scalars.at("comparisons") == 3.0);
    CHECK(one.scalars.at("comparisons_passed") == 2.0);
    CHECK(one.scalars.at("difference_1") == Approx(-5.74));
    CHECK(one.scalars.at("std_error_2") == Approx(5.71034).epsilon(1e-5));
    CHECK(one.scalars.at("t_lower_3") == Approx(7.23991).epsilon(1e-5));
    CHECK(one.scalars.at("p_lower_1") == Approx(0.00260204).epsilon(1e-4));
    CHECK(one.scalars.at("p_upper_2") == Approx(0.00013939093661527883).epsilon(1e-8));  // SciPy; the text prints 0.000139494
    CHECK(one.scalars.at("p_lower_3") == Approx(1.41071e-9).epsilon(1e-3));
    CHECK(one.scalars.at("p_tost_3") == Approx(0.538495).epsilon(1e-5));
    const auto* rows = one.find_table("tost_results");
    REQUIRE(rows != nullptr);
    REQUIRE(rows->rows.size() == 3);
    CHECK(text_cell(*rows, 2, 0) == "C v target");

    // Pooled, 1 - alpha interval: always reaches 0
    const nlohmann::json limits = {{"LowerLimit", -25.0}, {"UpperLimit", 25.0}};
    const auto two = run_new(db, "EQUIVTWO", limits, kYieldInputs);
    CHECK(text_cell(*two.find_table("tost_results"), 1, 0) == "A v C");
    CHECK(two.scalars.at("comparisons_passed") == 1.0);
    CHECK(two.scalars.at("std_error_1") == Approx(8.71562).epsilon(1e-6));
    CHECK(two.scalars.at("p_lower_1") == Approx(0.029729837070429286).epsilon(1e-8));
    CHECK(two.scalars.at("p_upper_2") == Approx(2.9630713683999255e-08).epsilon(1e-6));
    CHECK(two.scalars.at("p_tost_3") == Approx(0.41434395744434493).epsilon(1e-8));
    CHECK(two.scalars.at("ci_lower_1") == Approx(-22.8528).epsilon(1e-5));
    CHECK(two.scalars.at("ci_upper_1") == Approx(6.09277).epsilon(1e-5));
    CHECK(two.scalars.at("ci_lower_2") == Approx(-47.3782).epsilon(1e-5));
    CHECK(two.scalars.at("ci_upper_2") == 0.0);
    CHECK(two.find_table("confidence_interval")->title.find("95%") != std::string::npos);

    auto with = [&](nlohmann::json extra) {
        nlohmann::json o = limits;
        o.update(extra);
        return run_new(db, "EQUIVTWO", o, kYieldInputs);
    };
    const auto usual = with({{"CI1Minus2Alpha", true}});
    CHECK(usual.scalars.at("ci_upper_2") == Approx(-15.461826098346723).epsilon(1e-8));
    CHECK(usual.find_table("confidence_interval")->title.find("90%") != std::string::npos);
    // oracle: SciPy t and normal tails
    const auto all = with({{"StandardError", "pool-all"}});
    CHECK(all.scalars.at("df_1") == 147.0);
    CHECK(all.scalars.at("p_lower_1") == Approx(0.03532801710004889).epsilon(1e-8));
    CHECK(all.scalars.at("p_lower_3") == Approx(0.415134298822828).epsilon(1e-8));
    const auto welch = with({{"StandardError", "unequal"}});
    CHECK(welch.scalars.at("df_2") == Approx(97.63495709448868).epsilon(1e-9));
    CHECK(welch.scalars.at("p_lower_2") == Approx(0.7471586925796316).epsilon(1e-8));
    const auto z = with({{"StandardError", "z"}});
    CHECK(z.scalars.at("p_lower_1") == Approx(0.028265411189635905).epsilon(1e-9));
    CHECK(z.scalars.at("p_upper_1") == Approx(6.409635644897825e-05).epsilon(1e-8));

    const auto v1 = run_new(db, "EQUIVVAR1", {{"Target", 50.0}, {"LowerLimit", -5.0}, {"UpperLimit", 5.0}}, kYieldInputs);
    CHECK(v1.scalars.at("chi2_lower_3") == Approx(59.2854).epsilon(1e-5));
    CHECK(v1.scalars.at("p_lower_2") == Approx(0.8332).epsilon(1e-3));
    CHECK(v1.scalars.at("ci_lower_1") == Approx(40.0143).epsilon(1e-5));
    CHECK(v1.scalars.at("ci_lower_2") == Approx(34.7026).epsilon(1e-5));
    CHECK(v1.scalars.at("ci_upper_2") == 50.0);
    CHECK(v1.scalars.at("ci_upper_3") == Approx(59.4829).epsilon(1e-5));

    const auto v2 = run_new(db, "EQUIVVAR2", {}, kYieldInputs);
    CHECK(v2.scalars.at("ratio_2") == Approx(0.940615).epsilon(1e-5));
    CHECK(v2.scalars.at("p_lower_2") == Approx(0.1302).epsilon(1e-3));
    CHECK(v2.scalars.at("p_upper_3") == Approx(0.0040).epsilon(2e-2));
    CHECK(v2.scalars.at("ci_lower_3") == Approx(0.643445).epsilon(1e-5));
    CHECK(v2.scalars.at("ci_upper_3") == Approx(1.0342).epsilon(1e-4));
}

TEST_CASE("Equivalence input formats agree and paired columns use complete pairs", "[proc_compare][equivalence][multi]") {
    const double na = std::numeric_limits<double>::quiet_NaN();
    DataBook db;
    db.active_sheet().add_column(Column::make_numeric("a", {5.1, 6.2, 7.0, 5.5, 6.8, 7.7}));
    db.active_sheet().add_column(Column::make_numeric("b", {5.4, 6.0, na, 5.9, 6.5, 8.1}));
    db.active_sheet().add_column(Column::make_numeric("c", {4.9, 6.6, 7.3, 5.2, 7.1, 7.9}));
    db.active_sheet().add_column(Column::make_numeric("y", {5.1, 6.2, 7.0, 5.5, 6.8, 7.7, 5.4, 6.0, 5.9, 6.5, 8.1, 4.9, 6.6, 7.3, 5.2, 7.1, 7.9}));
    db.active_sheet().add_column(Column::make_text("s", {"a", "a", "a", "a", "a", "a", "b", "b", "b", "b", "b", "c", "c", "c", "c", "c", "c"}));
    for (const std::string id : {"EQUIVONE", "EQUIVTWO", "EQUIVVAR1", "EQUIVVAR2"}) {
        INFO(id);
        const auto wide = run_new(db, id, {}, {{"Data", "a,b,c"}});
        const auto stacked = run_new(db, id, {}, {{"Data", "y"}, {"Group", "s"}});
        CHECK(wide.scalars == stacked.scalars);
        REQUIRE(wide.find_table("sample_stats") != nullptr);
        CHECK(num_cell(*wide.find_table("sample_stats"), 1, 1) == 5.0);
        CHECK(num_cell(*wide.find_table("sample_stats"), 1, 3) == 8.1);
    }
    CHECK(run_new(db, "EQUIVTWO", {}, {{"Data", "a,c"}}).scalars == run_new(db, "EQUIVTWO", {}, {{"Sample1", "a"}, {"Sample2", "c"}}).scalars);

    // oracle: SciPy t tails of the pairwise differences
    const auto p = run_new(db, "EQUIVPAIRED", {{"LowerLimit", -0.5}, {"UpperLimit", 0.5}}, {{"Data", "a,b,c"}});
    CHECK(p.scalars.at("n_pairs_1") == 5.0);
    CHECK(p.scalars.at("n_pairs_2") == 6.0);
    CHECK(p.scalars.at("p_lower_1") == Approx(0.03395468090113546).epsilon(1e-8));
    CHECK(p.scalars.at("p_upper_2") == Approx(0.001791113254435184).epsilon(1e-8));
    CHECK(p.scalars.at("p_tost_3") == Approx(0.08371595054903762).epsilon(1e-8));

    ProcedureRequest req;
    req.inputs = {{"Data", "a,b,c"}, {"Sample1", "a"}, {"Sample2", "b"}};
    CHECK(run_error(db, "EQUIVTWO", req).find("only one kind") != std::string::npos);
    req.inputs = {{"Data", "a"}};
    CHECK(run_error(db, "EQUIVTWO", req).find("At least 2 samples") != std::string::npos);
}

TEST_CASE("GLM with a nested random factor matches the specification", "[proc_compare][GLM][random][spec]") {
    const auto db = drug_heart_rate();
    const std::map<std::string, std::string> in = {{"Y", "HR"}, {"Factors", "Drug,Subject,Time"}, {"RandomFactors", "Subject"}};
    const auto o = run_new(db, "GLM", {{"Effects", "Drug, Subject(Drug), Time, Drug*Time"}}, in);
    const auto& s = o.scalars;
    CHECK(s.at("ss3_Drug") == Approx(1333.0));
    CHECK(s.at("ss3_Subject(Drug)") == Approx(2337.91).epsilon(1e-5));
    CHECK(s.at("df_Subject(Drug)") == 21.0);
    // oracle: R 4.6.1 aov with Error(Subject), and nlme::lme for the variance component
    CHECK(s.at("f_Drug") == Approx(5.98677).epsilon(1e-6));
    CHECK(s.at("p_Drug") == Approx(0.0087612).epsilon(1e-5));
    CHECK(s.at("error_df_Drug") == Approx(21.0));
    CHECK(s.at("f_Time") == Approx(12.96177).epsilon(1e-6));
    CHECK(s.at("p_Drug*Time") == Approx(7.9673e-09).epsilon(1e-4));
    CHECK(s.at("var_Subject(Drug)") == Approx(25.97023808393).epsilon(1e-8));

    const auto* ems = o.find_table("ems");
    REQUIRE(ems != nullptr);
    CHECK(text_cell(*ems, 0, 2) == "(5)+4(2)+Q1");
    CHECK(text_cell(*ems, 1, 2) == "(5)+4(2)");
    CHECK(text_cell(*ems, 2, 2) == "(5)+Q2");
    CHECK(text_cell(*ems, 3, 2) == "(5)+Q3");
    CHECK(text_cell(*o.find_table("f_denominators"), 0, 3) == "(2)");

    // Least squares means: drugs use the subject error, subjects the residual
    const auto* ls = o.find_table("ls_means");
    REQUIRE(ls != nullptr);
    REQUIRE(ls->rows.size() == 3 + 24 + 4 + 12 + 1);
    CHECK(num_cell(*ls, 0, 6) == 32);
    CHECK(num_cell(*ls, 3, 6) == 4);
    CHECK(num_cell(*ls, 27, 6) == 24);
    CHECK(num_cell(*ls, 31, 6) == 8);
    CHECK(text_cell(*ls, 43, 0) == "GRAND MEAN");
    CHECK(num_cell(*ls, 43, 2) == Approx(76.4063).epsilon(1e-6));
    CHECK(num_cell(*ls, 43, 3) == Approx(0.278536).epsilon(3e-6));
    CHECK(num_cell(*ls, 43, 4) == Approx(75.8496).epsilon(1e-6));
    CHECK(num_cell(*ls, 43, 5) == Approx(76.9629).epsilon(1e-6));
    CHECK(num_cell(*ls, 43, 6) == 96);
    CHECK(num_cell(*ls, 0, 2) == Approx(76.2813).epsilon(1e-6));
    CHECK(num_cell(*ls, 0, 3) == Approx(1.86522).epsilon(1e-5));
    CHECK(num_cell(*ls, 0, 4) == Approx(72.4023).epsilon(1e-6));
    CHECK(num_cell(*ls, 3, 2) == Approx(79.0));
    CHECK(num_cell(*ls, 3, 3) == Approx(1.36454).epsilon(1e-5));
    CHECK(num_cell(*ls, 31, 3) == Approx(0.964878).epsilon(1e-5));

    // The letters of the specification mean the same model
    const auto letters = run_new(db, "GLM", {{"Effects", "A; B(A); C; A*C"}}, in);
    CHECK(letters.scalars == o.scalars);
}

TEST_CASE("GLM expected mean squares for unbalanced mixed models", "[proc_compare][GLM][random]") {
    // oracle: Hartley's synthesis in R 4.6.1: sums of squares of the indicator columns from lm.fit
    DataBook db;
    db.active_sheet().add_column(Column::make_numeric("y", {12.1, 13.4, 11.8, 15.2, 14.1, 9.7, 16.3, 17, 15.5, 16.8, 14.9, 13.2, 18.4, 17.7, 19.1, 10.2, 11.9, 20.3, 9.1, 16.6, 15, 8.8, 7.4, 9.9, 13.5, 14.8}));
    db.active_sheet().add_column(Column::make_numeric("A", {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3}));
    db.active_sheet().add_column(Column::make_numeric("B", {1, 1, 1, 2, 2, 3, 4, 4, 4, 4, 1, 1, 2, 2, 2, 3, 3, 4, 1, 2, 2, 3, 3, 3, 4, 4}));
    // Same model from the interaction order and from an effect list
    for (const nlohmann::json& options : {nlohmann::json{{"MaxOrder", 2}}, nlohmann::json{{"Effects", "A, B, A*B"}}}) {
        const auto o = run_new(db, "GLM", options, {{"Y", "y"}, {"Factors", "A,B"}, {"RandomFactors", "B"}});
        const std::string ab = options.contains("Effects") ? "A*B" : "A:B";
        const auto& s = o.scalars;
        CHECK(s.at("f_A") == Approx(11.714985562385).epsilon(1e-9));
        CHECK(s.at("error_df_A") == Approx(6.3432210489996).epsilon(1e-9));
        CHECK(s.at("p_A") == Approx(0.0074167595508684).epsilon(1e-8));
        CHECK(s.at("f_B") == Approx(25.527151058846).epsilon(1e-9));
        CHECK(s.at("p_B") == Approx(0.0006460482468614).epsilon(1e-8));
        CHECK(s.at("p_" + ab) == Approx(0.048633746023415).epsilon(1e-9));
        CHECK(s.at("var_B") == Approx(11.18632491919316).epsilon(1e-9));
        CHECK(s.at("var_" + ab) == Approx(0.87035590215354).epsilon(1e-9));
        CHECK(text_cell(*o.find_table("ems"), 0, 2) == "(4)+1.7802(3)+Q1");
        CHECK(text_cell(*o.find_table("ems"), 1, 2) == "(4)+5.3914(2)+1.7971(3)");
    }

    // Unbalanced nesting with a covariate
    DataBook nested;
    nested.active_sheet().add_column(Column::make_numeric("y", {5.1, 6.3, 7.7, 6.9, 9.4, 11.2, 8.3, 4.1, 5.6, 8.8, 9.1, 11, 6.2, 8.9, 10.4, 13.1, 3.3, 4, 7.1, 10.6, 9.2, 8}));
    nested.active_sheet().add_column(Column::make_numeric("Plant", {1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3}));
    nested.active_sheet().add_column(Column::make_numeric("Batch", {1, 1, 1, 1, 2, 2, 2, 3, 3, 1, 1, 1, 2, 2, 3, 3, 1, 1, 2, 2, 2, 2}));
    nested.active_sheet().add_column(Column::make_numeric("x", {1, 2, 4, 3, 2, 5, 1, 3, 4, 2, 2, 5, 1, 4, 3, 6, 2, 3, 1, 5, 4, 2}));
    const std::map<std::string, std::string> in = {{"Y", "y"}, {"Factors", "Plant,Batch"}, {"Covariates", "x"}, {"RandomFactors", "Batch"}};
    const auto o = run_new(nested, "GLM", {{"Effects", "Plant, Batch(Plant), x"}}, in);
    CHECK(o.scalars.at("f_Plant") == Approx(1.0499042758718).epsilon(1e-9));
    CHECK(o.scalars.at("error_df_Plant") == Approx(5.0004178806051).epsilon(1e-9));
    CHECK(o.scalars.at("p_Plant") == Approx(0.41620130419722).epsilon(1e-9));
    CHECK(o.scalars.at("f_x") == Approx(361.01367365542).epsilon(1e-9));
    CHECK(o.scalars.at("var_Batch(Plant)") == Approx(5.7124291697329).epsilon(1e-9));

    ProcedureRequest req;
    req.inputs = {{"Y", "y"}, {"Factors", "Plant,Batch"}, {"Covariates", "x"}, {"RandomFactors", "Batch"}};
    req.options = {{"Effects", "Plant, Batch(Lot)"}};
    CHECK(run_error(nested, "GLM", req).find("Lot") != std::string::npos);
}

namespace {

ProcedureOutput run_panes(const DataBook& db, const std::string& id, nlohmann::json options, std::map<std::string, std::string> inputs,
                          std::vector<std::string> panes) {
    ProcedureRequest req;
    for (const auto& [k, v] : inputs) req.inputs[k] = v;
    req.options = std::move(options);
    req.enabled_outputs = std::move(panes);
    return run_ok(make_registry(), db, id, req);
}

// Two crossed factors with unequal counts, a covariate, weights and three responses. Simulated once, then fixed.
DataBook unbalanced_design() {
    DataBook db;
    auto& s = db.active_sheet();
    s.add_column(Column::make_numeric("y1", {12.1, 13.4, 11.8, 15.2, 14.1, 9.7, 16.3, 17, 15.5, 16.8, 14.9, 13.2, 18.4, 17.7, 19.1, 10.2, 11.9, 20.3, 9.1, 16.6, 15, 8.8, 7.4, 9.9, 13.5, 14.8}));
    s.add_column(Column::make_numeric("y2", {5, 6.9, 5.9, 7.6, 6.5, 5.3, 9, 7.9, 6.4, 10.1, 7.8, 5.3, 9.9, 10.8, 8.8, 5, 6.2, 10.9, 7.1, 9.5, 8.2, 6.7, 7.1, 7.1, 7.7, 9.4}));
    s.add_column(Column::make_numeric("y3", {16.1, 16.3, 18.9, 20, 14, 19, 18.7, 17.2, 17.8, 21.5, 16.8, 15.2, 21.3, 16.5, 20.2, 17.5, 18.9, 16.8, 18.5, 17.2, 19.8, 17.4, 18.5, 17.5, 19.5, 18.9}));
    s.add_column(Column::make_numeric("A", {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3}));
    s.add_column(Column::make_numeric("B", {1, 1, 1, 2, 2, 3, 4, 4, 4, 4, 1, 1, 2, 2, 2, 3, 3, 4, 1, 2, 2, 3, 3, 3, 4, 4}));
    s.add_column(Column::make_numeric("x", {3.8, 5.1, 2, 2.3, 7.4, 3.1, 7.6, 6.2, 4.9, 3, 3.3, 4.3, 1.9, 4.5, 2.7, 5, 4.6, 6.8, 3.8, 3.7, 3.6, 5, 4.1, 5.7, 5.1, 5}));
    s.add_column(Column::make_numeric("w", {1.4, 1.1, 0.6, 1.7, 1.8, 1.1, 2.5, 1.5, 1, 2.1, 2.5, 1.1, 1.4, 2.4, 0.5, 1.7, 2.5, 1.1, 2.4, 1, 2, 1.1, 2.5, 2.2, 1.5, 1.5}));
    return db;
}

}  // namespace

TEST_CASE("GLM random slopes", "[proc_compare][GLM][random]") {
    // oracle: lme4 1.1 in R 4.4.2, REML. For balanced data with positive estimates the analysis of variance is the same, and
    // F for the average slope is the square of its t value.
    DataBook balanced;
    std::vector<double> group, x;
    for (int i = 0; i < 30; ++i) {
        group.push_back(i / 5 + 1);
        x.push_back(i % 5 - 2);
    }
    balanced.active_sheet().add_column(Column::make_numeric("y", {16.54, 17.62, 17.78, 18.87, 19.26, 20.7, 22.4, 22.64, 23.71, 24.22, 16.68, 17.07, 17.9, 18.11, 19.74, 18.67, 18.7, 19.71, 21.41, 22.91, 20.57, 22.05, 24.16, 25.88, 26.88, 17.07, 17.55, 18.72, 19.93, 19.11}));
    balanced.active_sheet().add_column(Column::make_numeric("g", group));
    balanced.active_sheet().add_column(Column::make_numeric("x", x));
    const auto o = run_new(balanced, "GLM", {{"Effects", "g, x, g*x"}}, {{"Y", "y"}, {"Factors", "g"}, {"Covariates", "x"}, {"RandomFactors", "g"}});
    CHECK(o.scalars.at("var_x*g") == Approx(0.129134827879718).epsilon(2e-5));
    CHECK(o.scalars.at("var_g") == Approx(6.601363766823823).epsilon(2e-5));
    CHECK(o.scalars.at("mse") == Approx(0.2089111111111).epsilon(1e-10));
    CHECK(o.scalars.at("f_x") == Approx(5.93402912857215 * 5.93402912857215).epsilon(2e-5));
    CHECK(o.scalars.at("error_df_x") == Approx(5.0));
    CHECK(o.scalars.at("p_x") == Approx(0.00193965587805494).epsilon(1e-8));

    // Unbalanced. oracle: Hartley's synthesis with qr() in R 4.4.2, indicator columns times x for the slopes
    const auto u = run_new(unbalanced_design(), "GLM", {{"Effects", "A, B, x, x*B"}},
                           {{"Y", "y1"}, {"Factors", "A,B"}, {"Covariates", "x"}, {"RandomFactors", "B"}});
    const auto& s = u.scalars;
    CHECK(s.at("f_A") == Approx(15.03277432211).epsilon(1e-9));
    CHECK(s.at("p_A") == Approx(2.118116664872e-4).epsilon(1e-8));
    CHECK(s.at("f_B") == Approx(4.70783041091647).epsilon(1e-9));
    CHECK(s.at("f_x") == Approx(0.3270077149980).epsilon(1e-8));
    CHECK(s.at("error_df_x") == Approx(5.0474565451738).epsilon(1e-8));
    CHECK(s.at("p_x") == Approx(0.5919510740571).epsilon(1e-8));
    CHECK(s.at("p_x*B") == Approx(0.4440754069414).epsilon(1e-8));
    CHECK(s.at("var_B") == Approx(13.173782057649523).epsilon(1e-8));
    CHECK(s.at("var_x*B") == Approx(-0.009846160217158).epsilon(1e-7));

    // The units of the covariate change the slope variance only
    DataBook scaled = unbalanced_design();
    std::vector<double> big;
    for (double v : {3.8, 5.1, 2.0, 2.3, 7.4, 3.1, 7.6, 6.2, 4.9, 3.0, 3.3, 4.3, 1.9, 4.5, 2.7, 5.0, 4.6, 6.8, 3.8, 3.7, 3.6, 5.0, 4.1, 5.7, 5.1, 5.0}) big.push_back(1e6 * v);
    scaled.active_sheet().add_column(Column::make_numeric("big", big));
    const auto v = run_new(scaled, "GLM", {{"Effects", "A, B, big, big*B"}}, {{"Y", "y1"}, {"Factors", "A,B"}, {"Covariates", "big"}, {"RandomFactors", "B"}});
    CHECK(v.scalars.at("p_big") == Approx(s.at("p_x")).epsilon(1e-7));
    CHECK(v.scalars.at("var_big*B") == Approx(1e-12 * s.at("var_x*B")).epsilon(1e-6));
}

TEST_CASE("GLM chosen error terms", "[proc_compare][GLM][random]") {
    // oracle: sums of squares from drop1() in R 4.4.2 (lm, contr.sum): A 57.267223748 (2), B 188.306948897 (3), A*B 15.423122263 (6)
    const DataBook db = unbalanced_design();
    std::map<std::string, std::string> in = {{"Y", "y1"}, {"Factors", "A,B"}};
    const auto o = run_new(db, "GLM", {{"Effects", "A, B, A*B"}, {"ErrorTerms", "A = A*B; B = None"}}, in);
    const double f = (57.267223748 / 2.0) / (15.423122263 / 6.0);
    CHECK(o.scalars.at("f_A") == Approx(f).epsilon(1e-9));
    CHECK(o.scalars.at("error_df_A") == 6.0);
    CHECK(o.scalars.at("p_A") == Approx(0.00955183244681017).epsilon(1e-8));
    CHECK(o.scalars.at("f_A*B") == Approx((15.423122263 / 6.0) / (12.526666667 / 14.0)).epsilon(1e-8));
    CHECK(is_blank(*o.find_table("anova"), 1, 6));  // no test, not P = 1

    // A choice overrides the automatic one for a random factor
    in["RandomFactors"] = "B";
    const auto r = run_new(db, "GLM", {{"Effects", "A, B, A*B"}, {"ErrorTerms", "A = Residual"}}, in);
    CHECK(r.scalars.at("f_A") == Approx((57.267223748 / 2.0) / (12.526666667 / 14.0)).epsilon(1e-9));
    CHECK(r.scalars.at("f_B") == Approx(25.527151058846).epsilon(1e-9));

    ProcedureRequest req;
    req.inputs = {{"Y", "y1"}, {"Factors", "A,B"}};
    for (const char* bad : {"A = C", "Z = A", "A = A", "A", "A = A*B; A = B"}) {
        req.options = {{"Effects", "A, B, A*B"}, {"ErrorTerms", bad}};
        INFO(bad);
        CHECK(run_error(db, "GLM", req).find("ErrorTerms") != std::string::npos);
    }
}

TEST_CASE("GLM MANOVA reproduces the specification example", "[proc_compare][GLM][manova]") {
    // Plastic film data (Johnson and Wichern) printed in the specification
    DataBook db;
    std::vector<double> a, b;
    for (int i = 0; i < 20; ++i) {
        a.push_back(i < 10 ? -10 : 10);
        b.push_back(i % 10 < 5 ? 1.0 : 1.5);
    }
    auto& s = db.active_sheet();
    s.add_column(Column::make_numeric("Tear", {6.5, 6.2, 5.8, 6.5, 6.5, 6.9, 7.2, 6.9, 6.1, 6.3, 6.7, 6.6, 7.2, 7.1, 6.8, 7.1, 7.0, 7.2, 7.5, 7.6}));
    s.add_column(Column::make_numeric("Gloss", {9.5, 9.9, 9.6, 9.6, 9.2, 9.1, 10, 9.9, 9.5, 9.4, 9.1, 9.3, 8.3, 8.4, 8.5, 9.2, 8.8, 9.7, 10.1, 9.2}));
    s.add_column(Column::make_numeric("Opacity", {4.4, 6.4, 3, 4.1, 0.8, 5.7, 2, 3.9, 1.9, 5.7, 2.8, 4.1, 3.8, 1.6, 3.4, 8.4, 5.2, 6.9, 2.7, 1.9}));
    s.add_column(Column::make_numeric("A", a));
    s.add_column(Column::make_numeric("B", b));
    {
        const auto o = run_new(db, "GLM", {{"Effects", "A, B, A*B"}, {"IncludeMANOVA", true}}, {{"Y", "Tear,Gloss,Opacity"}, {"Factors", "A,B"}});
        const auto& v = o.scalars;
        CHECK(v.at("wilks_A") == Approx(0.381858).epsilon(2e-6));
        CHECK(v.at("pillai_A") == Approx(0.618142).epsilon(2e-6));
        CHECK(v.at("hotelling_A") == Approx(1.61877).epsilon(3e-6));
        CHECK(v.at("roy_A") == Approx(1.61877 / 2.61877).epsilon(3e-6));  // the example prints the eigenvalue itself
        CHECK(v.at("wilks_p_A") == Approx(0.00303404).epsilon(2e-6));
        CHECK(v.at("wilks_p_B") == Approx(0.0247453).epsilon(2e-6));
        CHECK(v.at("wilks_A*B") == Approx(0.777106).epsilon(2e-6));
        CHECK(v.at("hotelling_p_A*B") == Approx(0.301782).epsilon(2e-6));
        const auto* m = o.find_table("manova");
        REQUIRE(m != nullptr);
        CHECK(num_cell(*m, 0, 3) == Approx(7.55427).epsilon(1e-6));
        CHECK(num_cell(*m, 0, 8) == 0.5);
        CHECK(num_cell(*m, 0, 9) == 6.0);
        const auto* h = o.find_table("manova_matrices");
        REQUIRE(h != nullptr);
        CHECK(num_cell(*h, 0, 2) == Approx(-1.5045));
        CHECK(num_cell(*h, 2, 3) == Approx(0.4205));
        CHECK(o.scalars.at("sse [Gloss]") == Approx(2.628));
        CHECK(o.scalars.at("sse") == Approx(1.764));
    }
    // The interaction is the same test when A and B are quantitative
    const auto q = run_new(db, "GLM", {{"Effects", "A, B, A*B"}, {"IncludeMANOVA", true}}, {{"Y", "Tear,Gloss,Opacity"}, {"Covariates", "A,B"}});
    CHECK(q.scalars.at("wilks_A*B") == Approx(0.777106).epsilon(2e-6));
}

TEST_CASE("GLM MANOVA for unbalanced data", "[proc_compare][GLM][manova]") {
    // oracle: car::Anova(type = 3) in R 4.4.2 and the F approximations of summary.manova
    const DataBook db = unbalanced_design();
    const std::map<std::string, std::string> in = {{"Y", "y1,y2,y3"}, {"Factors", "A,B"}, {"Covariates", "x"}};
    const auto o = run_new(db, "GLM", {{"IncludeMANOVA", true}}, in);
    const auto& v = o.scalars;
    CHECK(v.at("pillai_A") == Approx(0.976319657250269).epsilon(1e-9));
    CHECK(v.at("pillai_p_A") == Approx(2.93779195930171e-4).epsilon(1e-8));
    CHECK(v.at("wilks_p_A") == Approx(1.02714128160908e-4).epsilon(1e-8));
    CHECK(v.at("hotelling_p_A") == Approx(4.27361725977578e-5).epsilon(1e-8));
    CHECK(v.at("roy_A") == Approx(2.469453155175760 / 3.469453155175760).epsilon(1e-9));
    CHECK(v.at("wilks_B") == Approx(0.0525613959023327).epsilon(1e-9));
    CHECK(v.at("wilks_p_B") == Approx(1.89654651872767e-8).epsilon(1e-7));
    CHECK(v.at("pillai_p_B") == Approx(1.35624629329816e-5).epsilon(1e-7));
    CHECK(v.at("hotelling_p_B") == Approx(1.75645534024707e-11).epsilon(1e-6));
    CHECK(v.at("wilks_p_x") == Approx(9.53898825761035e-5).epsilon(1e-8));

    // Weighted, Type I in the order A, B, x: summary(manova(..., weights = w))
    auto weighted = in;
    weighted["Weights"] = "w";
    const auto w = run_new(db, "GLM", {{"Effects", "A, B, x"}, {"IncludeMANOVA", true}, {"SumsOfSquares", "Type I"}}, weighted);
    CHECK(w.scalars.at("wilks_A") == Approx(0.1945975484232978).epsilon(1e-9));
    CHECK(w.scalars.at("wilks_p_A") == Approx(5.28743313939225e-5).epsilon(1e-8));
    CHECK(w.scalars.at("wilks_p_B") == Approx(1.21714879023008e-6).epsilon(1e-7));
    CHECK(w.scalars.at("wilks_p_x") == Approx(2.55190465207739e-4).epsilon(1e-8));

    // The same data twice cannot give a multivariate test
    DataBook twin = unbalanced_design();
    twin.active_sheet().add_column(Column::make_numeric("copy", {12.1, 13.4, 11.8, 15.2, 14.1, 9.7, 16.3, 17, 15.5, 16.8, 14.9, 13.2, 18.4, 17.7, 19.1, 10.2, 11.9, 20.3, 9.1, 16.6, 15, 8.8, 7.4, 9.9, 13.5, 14.8}));
    ProcedureRequest req;
    req.inputs = {{"Y", "y1,copy"}, {"Factors", "A,B"}};
    req.options = {{"IncludeMANOVA", true}};
    const auto same = run_ok(make_registry(), twin, "GLM", req);
    CHECK(is_blank(*same.find_table("manova"), 0, 2));
    CHECK(is_blank(*same.find_table("manova"), 0, 6));
    CHECK_FALSE(same.warnings.empty());
    req.inputs["Y"] = "y1";
    CHECK(run_error(twin, "GLM", req).find("2 dependent") != std::string::npos);
}

TEST_CASE("GLM weights, Type I tests and models without a constant", "[proc_compare][GLM]") {
    // oracle: lm(weights = w), car::Anova(type = 3), anova() and vif() in R 4.4.2
    const DataBook db = unbalanced_design();
    const auto w = run_new(db, "GLM", {{"Effects", "A, B, x"}}, {{"Y", "y1"}, {"Factors", "A,B"}, {"Covariates", "x"}, {"Weights", "w"}});
    CHECK(w.scalars.at("f_A") == Approx(20.30302).epsilon(1e-6));
    CHECK(w.scalars.at("p_x") == Approx(0.706609581104007).epsilon(1e-9));
    CHECK(w.scalars.at("r_squared") == Approx(0.909423971655093).epsilon(1e-10));
    const auto* c = w.find_table("coefficients");
    REQUIRE(c != nullptr);
    CHECK(num_cell(*c, 0, 1) == Approx(13.9766594481867177).epsilon(1e-10));
    CHECK(num_cell(*c, 1, 2) == Approx(0.354773554974450).epsilon(1e-9));
    CHECK(num_cell(*c, 6, 7) == Approx(1.29367056035659).epsilon(1e-9));

    const auto t1 = run_new(db, "GLM", {{"Effects", "x, A, B"}, {"SumsOfSquares", "Type I"}},
                            {{"Y", "y1"}, {"Factors", "A,B"}, {"Covariates", "x"}, {"Weights", "w"}});
    CHECK(t1.scalars.at("f_x") == Approx(0.63488).epsilon(1e-5));
    CHECK(t1.scalars.at("f_A") == Approx(26.66793).epsilon(1e-6));
    CHECK(t1.scalars.at("f_B") == Approx(45.59926).epsilon(1e-6));

    const auto origin = run_new(db, "GLM", {{"Effects", "x, A"}, {"Constant", false}, {"SumsOfSquares", "Type I"}}, {{"Y", "y1"}, {"Factors", "A"}, {"Covariates", "x"}});
    CHECK(origin.scalars.at("sse") == Approx(693.6401691).epsilon(1e-9));
    CHECK(origin.scalars.at("df_error") == 23.0);
    CHECK(origin.scalars.at("f_x") == Approx(151.32595).epsilon(1e-7));
    CHECK(origin.scalars.at("f_stat") == Approx(51.48626569).epsilon(1e-8));
    CHECK(num_cell(*origin.find_table("coefficients"), 0, 1) == Approx(2.85988633606).epsilon(1e-9));
}

TEST_CASE("GLM stepwise selection", "[proc_compare][GLM][stepwise]") {
    const DataBook db = unbalanced_design();
    const std::map<std::string, std::string> in = {{"Y", "y1"}, {"Factors", "A,B"}, {"Covariates", "x"}};
    // From the Type III table of R: x has P = 0.81 in the full model, A and B are far below 0.05
    for (const char* method : {"forward", "backward"}) {
        const auto o = run_new(db, "GLM", {{"Effects", "A, B, x"}, {"Stepwise", method}}, in);
        CHECK(o.scalars.count("p_A") == 1);
        CHECK(o.scalars.count("p_B") == 1);
        CHECK(o.scalars.count("p_x") == 0);
        CHECK(o.scalars.at("stepwise_steps") == (std::string(method) == "forward" ? 2.0 : 1.0));
        CHECK(o.scalars.at("sse") == Approx(27.949788930).epsilon(1e-9));  // RSS of y ~ A + B in drop1()
    }
    // Nothing qualifies: a model with only a constant
    const auto none = run_new(db, "GLM", {{"Effects", "x"}, {"Stepwise", "forward"}, {"PToEnter", 1e-6}}, in);
    CHECK(none.scalars.at("df_error") == 25.0);
    CHECK_FALSE(none.warnings.empty());
    // A stays while A*B is in the model
    const auto kept = run_new(db, "GLM", {{"Effects", "x, A, x*A"}, {"Stepwise", "backward"}, {"PToRemove", 0.0}, {"PToEnter", 0.0}, {"MaxSteps", 1}, {"RetainLowerOrder", true}}, in);
    CHECK(text_cell(*kept.find_table("stepwise"), 0, 2) == "x*A");

    ProcedureRequest req;
    req.inputs = {{"Y", "y1"}, {"Factors", "A,B"}, {"Covariates", "x"}};
    for (const nlohmann::json& extra : {nlohmann::json{{"BoxCoxPower", 0.5}}, nlohmann::json{{"BoxCoxOptimize", true}}, nlohmann::json{{"ErrorTerms", "A = B"}}}) {
        req.options = extra;
        req.options["Stepwise"] = "forward";
        CHECK(run_error(db, "GLM", req).find("Stepwise") != std::string::npos);
    }
    req.options = {{"Stepwise", "forward"}};
    req.inputs["RandomFactors"] = "B";
    CHECK(run_error(db, "GLM", req).find("random") != std::string::npos);
}

TEST_CASE("GLM Box-Cox transformation", "[proc_compare][GLM][boxcox]") {
    // oracle: R 4.4.2: lm on the scaled power transformation, optimize() and uniroot() on its residual sum of squares
    DataBook db = unbalanced_design();
    std::map<std::string, std::string> in = {{"Y", "y1"}, {"Factors", "A,B"}, {"Covariates", "x"}};
    const auto o = run_new(db, "GLM", {{"BoxCoxOptimize", true}}, in);
    CHECK(o.scalars.at("sse") == Approx(27.1926882068738).epsilon(1e-10));
    const auto* t = o.find_table("box_cox");
    REQUIRE(t != nullptr);
    CHECK(num_cell(*t, 0, 1) == Approx(0.656170840783276).margin(2e-6));
    CHECK(num_cell(*t, 3, 1) == Approx(-0.162521583826143).margin(1e-7));
    CHECK(num_cell(*t, 4, 1) == Approx(1.53743589422341).margin(1e-7));

    // Predictions of a row without Y, back in the units of Y
    DataBook extra;
    const auto grow = [&](const char* name, std::vector<double> v, double last) {
        v.push_back(last);
        extra.active_sheet().add_column(Column::make_numeric(name, v));
    };
    const auto column = [&](const char* name) {
        std::vector<double> v;
        const auto* c = db.resolve_column(name);
        for (std::size_t i = 0; i < c->size(); ++i) v.push_back(c->as_double(i));
        return v;
    };
    grow("y1", column("y1"), std::numeric_limits<double>::quiet_NaN());
    grow("A", column("A"), 3);
    grow("B", column("B"), 1);
    grow("x", column("x"), 6.5);
    const auto half = run_new(extra, "GLM", {{"BoxCoxPower", 0.5}}, in);
    CHECK(half.scalars.at("ss3_B") == Approx(208.500139070519).epsilon(1e-9));
    const auto* r = half.find_table("reports");
    REQUIRE(r != nullptr);
    REQUIRE(r->rows.size() == 1);
    CHECK(num_cell(*r, 0, 0) == 27);
    CHECK(num_cell(*r, 0, 1) == Approx(10.5688633440004).epsilon(1e-9));
    CHECK(num_cell(*r, 0, 3) == Approx(8.04162299626186).epsilon(1e-9));
    CHECK(num_cell(*r, 0, 4) == Approx(13.4408912091611).epsilon(1e-9));

    ProcedureRequest req;
    req.inputs = {{"Y", "y1"}, {"Factors", "A,B"}};
    req.options = {{"BoxCoxPower", 0.0}, {"BoxCoxShift", -10.0}};
    CHECK_FALSE(run_error(db, "GLM", req).empty());  // the logarithm of a negative number
}

TEST_CASE("GLM residuals, influence and predictions", "[proc_compare][GLM][diagnostics]") {
    // oracle: hatvalues, rstudent, dffits, cooks.distance and predict in R 4.4.2; dwtest of lmtest
    const DataBook db = unbalanced_design();
    const auto o = run_new(db, "GLM", nlohmann::json::object(), {{"Y", "y1"}, {"Factors", "A,B"}, {"Covariates", "x"}});
    std::map<std::string, double> second;
    for (const auto& c : o.saveable_columns) second[c.key] = c.column.as_double(1);
    CHECK(second.at("leverages") == Approx(0.256928368176925).epsilon(1e-10));
    CHECK(second.at("studentized") == Approx(1.6474950239306949).epsilon(1e-10));
    CHECK(second.at("dfits") == Approx(0.9687568804116304).epsilon(1e-10));
    CHECK(second.at("cooks") == Approx(0.122974810008816923).epsilon(1e-10));
    CHECK(o.scalars.at("durbin_watson") == Approx(2.748838260148).epsilon(1e-11));
    CHECK(o.scalars.at("durbin_watson_p") == Approx(0.902171311558).margin(1e-3));  // a beta approximation

    // The specification's example. Its rows are in the order of the subjects.
    const DataBook heart = drug_heart_rate();
    const auto h = run_panes(heart, "GLM", {{"Effects", "Drug, Subject(Drug), Time, Drug*Time"}},
                             {{"Y", "HR"}, {"Factors", "Drug,Subject,Time"}, {"RandomFactors", "Subject"}},
                             {"statistics", "coefficients", "multiple_range", "unusual_residuals", "influential_points"});
    const auto* m = h.find_table("multiple_range");
    REQUIRE(m != nullptr);
    CHECK(text_cell(*m, 0, 4) == "A");
    CHECK(text_cell(*m, 1, 4) == "AB");
    CHECK(text_cell(*m, 2, 4) == "B");
    CHECK(num_cell(h.tables[static_cast<std::size_t>(m - h.tables.data()) + 1], 0, 3) == Approx(5.48564).epsilon(2e-6));
    const auto* unusual = h.find_table("unusual_residuals");
    REQUIRE(unusual != nullptr);
    CHECK(unusual->rows.size() == 5);
    const auto* influence = h.find_table("influential_points");
    REQUIRE(influence != nullptr);
    CHECK(influence->rows.size() == 9);
    CHECK(num_cell(*influence, 0, 2) == Approx(48.2486).epsilon(2e-6));
    CHECK(h.scalars.at("mae") == Approx(1.78841).epsilon(3e-6));

    const auto k = run_panes(heart, "GLM", {{"Effects", "Drug, Subject(Drug), Time, Drug*Time"}, {"RangeType", "user-specified"}, {"Contrasts", "0.5 0.5 -1"}},
                             {{"Y", "HR"}, {"Factors", "Drug,Subject,Time"}, {"RandomFactors", "Subject"}}, {"multiple_range"});
    REQUIRE(k.tables.size() == 2);
    CHECK(num_cell(k.tables[1], 0, 2) == Approx(6.75));
    // var(0.5 a + 0.5 b - c) is 3/4 of var(a - b); the example prints 4.75071, 1.4e-5 more than its own LSD limit gives
    CHECK(num_cell(k.tables[1], 0, 3) == Approx(5.48564 * std::sqrt(0.75)).epsilon(2e-6));
}

TEST_CASE("GLM multiple comparison limits", "[proc_compare][GLM][ranges]") {
    // oracle: emmeans in R 4.4.2 (B2 - B3 = 6.41674); Dunnett: 0.95 quantile 2.5489736 from mvtnorm::pmvt, error 1e-7
    const DataBook db = unbalanced_design();
    const std::map<std::string, std::string> in = {{"Y", "y1"}, {"Factors", "A,B"}, {"Covariates", "x"}};
    const std::map<std::string, double> lower = {{"LSD", 4.94946414626679}, {"Tukey", 4.44554733456819}, {"Scheffe", 4.26947122116103}, {"Bonferroni", 4.35297673672258}};
    for (const auto& [method, limit] : lower) {
        INFO(method);
        const auto o = run_panes(db, "GLM", {{"RangeFactor", "B"}, {"RangeMethod", method}}, in, {"multiple_range"});
        REQUIRE(o.tables.size() == 2);
        CHECK(text_cell(o.tables[1], 3, 0) == "2 - 3");
        CHECK(num_cell(o.tables[1], 3, 2) - num_cell(o.tables[1], 3, 3) == Approx(limit).epsilon(1e-6));
    }
    const auto d = run_panes(db, "GLM", {{"RangeFactor", "B"}, {"RangeMethod", "Dunnett"}, {"RangeType", "versus control"}}, in, {"multiple_range"});
    REQUIRE(d.tables.size() == 2);
    CHECK(num_cell(d.tables[1], 0, 3) / num_cell(d.tables[1], 0, 4) == Approx(2.548973633).epsilon(5e-5));
}

TEST_CASE("GLM square, cube and trellis plots", "[proc_compare][GLM][response]") {
    // oracle: numpy.linalg.lstsq for y1 ~ A + x + y2 + y3 + x*y2 with one intercept per level of A
    const std::array<double, 3> a = {3.1930536527836653, 3.0220546343301047, -0.35099651694640743};
    const double bx = 0.5484897553092904, b2 = 1.9067393581717602, b3 = -0.14308746726683297, bx2 = -0.07296835167382694;
    const double mean3 = 18.076923076923077;  // average of y3
    const DataBook db = unbalanced_design();
    const std::map<std::string, std::string> in = {{"Y", "y1"}, {"Factors", "A,B"}, {"Covariates", "x,y2,y3"}};
    const nlohmann::json model = {{"Effects", "A, x, y2, y3, x*y2"}};
    const auto o = run_panes(db, "GLM", model, in, {"square", "cube", "trellis", "contours_3d", "mesh_3d"});
    REQUIRE(o.plots.size() == 5);
    CHECK(o.warnings.empty());
    std::map<std::string, const PlotSpec*> plot;
    for (const auto& p : o.plots) plot[p.key] = &p;
    const auto series = [](const PlotSpec& p, const std::string& name) {
        const auto it = std::find_if(p.series.begin(), p.series.end(), [&](const auto& s) { return s.name == name; });
        REQUIRE(it != p.series.end());
        return *it;
    };
    const std::vector<double> square = {9.25075076937993, 10.297544351938818, 19.682537760329716, 18.275405676097805};
    const std::vector<double> cube = {9.834107366698557, 10.880900949257445, 20.265894357648342, 18.85876227341643, 8.76095136219731, 9.807744944756198, 19.192738353147096, 17.785606268915185};
    const auto s = series(*plot.at("square"), "Predicted"), c = series(*plot.at("cube"), "Predicted");
    REQUIRE(s.z.size() == 4);
    REQUIRE(c.z.size() == 8);
    for (std::size_t i = 0; i < 4; ++i) CHECK(s.z[i] == Approx(square[i]).epsilon(1e-9));
    for (std::size_t i = 0; i < 8; ++i) CHECK(c.z[i] == Approx(cube[i]).epsilon(1e-9));
    CHECK(s.labels[0] == "9.25075");
    CHECK(s.y[0] < s.y[2]);  // the high end of the second factor is on top

    // Every contour point of every panel has the value of its contour. With the level of the first axis fixed the model is a
    // straight line in the other factor, so points on the grid lines are exact.
    const auto check_trellis = [&](const PlotSpec& p, std::size_t panels, double y2_low, double y2_high) {
        CHECK(series(p, "Panel titles").labels.size() == panels);
        std::size_t points = 0;
        for (const auto& line : p.series) {
            if (line.kind != PlotKind::Line || line.name == "Panels") continue;
            const double level = std::stod(line.name);
            for (std::size_t i = 0; i < line.x.size(); ++i) {
                if (std::isnan(line.x[i])) continue;
                const auto column = static_cast<std::size_t>(line.x[i] / 1.3);
                const double x = 1.9 + (7.6 - 1.9) * (line.x[i] - 1.3 * static_cast<double>(column)) / 1.2;
                const double y2 = y2_low + (y2_high - y2_low) * line.y[i] / 0.8;
                const double value = a.at(column) + bx * x + b2 * y2 + b3 * mean3 + bx2 * x * y2;
                if (std::abs(value - level) > 1e-9) FAIL("level " << level << " drawn at " << value);
                ++points;
            }
        }
        CHECK(points > 100);
    };
    auto options = model;
    options["TrellisOneRow"] = true;
    const auto row = run_panes(db, "GLM", options, in, {"trellis"});
    check_trellis(row.plots.at(0), 3, 5.0, 10.9);
    options["Ranges"] = "y2 = 6, 9";
    options["Contours"] = "8, 20, 0.5";
    const auto part = run_panes(db, "GLM", options, in, {"trellis"});
    check_trellis(part.plots.at(0), 3, 6.0, 9.0);
    CHECK(part.plots.at(0).subtitle == "Contours from 8 to 20 by 0.5");

    // Two factors, and a quantitative one in steps
    options["TrellisFactors"] = "A, y3";
    options["Ranges"] = "y3 = 14, 20, 2";
    const auto two = run_panes(db, "GLM", options, in, {"trellis"});
    const auto titles = series(two.plots.at(0), "Panel titles");
    REQUIRE(titles.labels.size() == 12);
    CHECK(titles.labels[4] == "2, y3 = 16");

    ProcedureRequest req;
    req.inputs = {{"Y", "y1"}, {"Factors", "A,B"}, {"Covariates", "x,y2,y3"}};
    req.enabled_outputs = {"trellis"};
    for (const auto& [key, bad] : std::vector<std::pair<std::string, std::string>>{
             {"TrellisFactors", "x"}, {"TrellisFactors", "A,A"}, {"Ranges", "x = 5, 1"}, {"Ranges", "x = 1"}, {"Ranges", "A = 1, 2"}, {"Contours", "1, 2"}, {"Contours", "1, 2, 0"}, {"SurfaceFactors", "x"}}) {
        INFO(key << " " << bad);
        req.options = {{key, bad}};
        CHECK(run_error(db, "GLM", req).find(key) != std::string::npos);
    }
}

TEST_CASE("Simulated tolerance limits report progress, stop at once and state a short confidence level", "[proc_compare][SAMSIZETOL][cancel]") {
    // oracle: separate SciPy simulation, 20000 samples: 71.2% for one limit with n = 5, 85.7% for two with n = 11
    const auto one = run_new({}, "SAMSIZETOL", {{"Distribution", "cauchy"}, {"UpperSpec", 40.0}, {"Sided", "one-sided"}});
    CHECK(one.scalars.at("required_n") == 5.0);
    CHECK(one.scalars.at("simulated_confidence") == Approx(71.2).margin(2.3));
    REQUIRE(one.warnings.size() == 1);
    CHECK(one.warnings[0].find("large-sample") != std::string::npos);
    const auto two = run_new({}, "SAMSIZETOL", {{"Distribution", "cauchy"}, {"Location", 10.0}, {"LowerSpec", -30.0}, {"UpperSpec", 50.0}});
    CHECK(two.scalars.at("required_n") == 11.0);
    CHECK(two.scalars.at("simulated_confidence") == Approx(85.7).margin(1.8));
    CHECK(run_new({}, "SAMSIZETOL", {{"Distribution", "laplace"}, {"UpperSpec", 6.0}, {"Sided", "one-sided"}}).warnings.empty());

    ProcedureRequest req;
    req.options = {{"Distribution", "weibull"}, {"UpperSpec", 3.3}, {"Sided", "one-sided"}, {"Trials", 1000000}};
    const auto stopped = cancel_after({}, "SAMSIZETOL", req, 300);
    CHECK(stopped.cancelled);
    CHECK(stopped.seconds < 1.0);

    std::vector<double> seen;
    std::string stage;
    st::core::JobContext job;
    job.set_progress_callback([&](double f, std::string_view text) {
        seen.push_back(f);
        if (stage.empty()) stage = text;
    });
    req.options = {{"Distribution", "cauchy"}, {"UpperSpec", 40.0}, {"Sided", "one-sided"}, {"Trials", 200000}};
    REQUIRE(execute_procedure(*make_registry().find("SAMSIZETOL"), {}, req, job).has_value());
    CHECK(seen.size() > 10);
    CHECK(std::is_sorted(seen.begin(), seen.end()));
    CHECK(seen.back() == 1.0);
    CHECK(stage == "Simulating samples of n = 5");
}

TEST_CASE("Tolerance limit sample sizes for other distributions", "[proc_compare][SAMSIZETOL]") {
    // Exponential, one upper limit: 2n mean ~ chi-squared(2n), so the inclusion probability can be written down
    const auto e = run_new({}, "SAMSIZETOL", {{"Distribution", "exponential"}, {"Scale", 5.0}, {"UpperSpec", 28.0}, {"Sided", "one-sided"}});
    CHECK(e.scalars.at("required_n") == 23.0);  // SciPy: 88.863061% for n = 22
    CHECK(e.scalars.at("achieved_inclusion") == Approx(90.1995245134172).epsilon(1e-9));
    CHECK(e.scalars.at("inclusion_std_error") == 0.0);

    // Pareto is the exponential on a logarithmic scale; lognormal and reciprocal normal are the normal on another scale
    const auto pareto = run_new({}, "SAMSIZETOL", {{"Distribution", "pareto"}, {"Shape", 0.2}, {"UpperSpec", std::exp(28.0)}, {"Sided", "one-sided"}});
    CHECK(pareto.scalars.at("achieved_inclusion") == Approx(e.scalars.at("achieved_inclusion")).epsilon(1e-9));
    const auto normal = run_new({}, "SAMSIZETOL", {{"Distribution", "normal"}, {"Mean", 5.0}, {"StdDev", 0.5}, {"LowerSpec", 3.2}, {"UpperSpec", 6.9}});
    const auto logs = run_new({}, "SAMSIZETOL", {{"Distribution", "lognormal"}, {"Mean", 5.0}, {"StdDev", 0.5}, {"LowerSpec", std::exp(3.2)}, {"UpperSpec", std::exp(6.9)}});
    const auto inverse = run_new({}, "SAMSIZETOL", {{"Distribution", "normal after transformation"}, {"Power", -1.0}, {"Mean", 5.0}, {"StdDev", 0.5}, {"LowerSpec", 1 / 6.9}, {"UpperSpec", 1 / 3.2}});
    for (const auto* o : {&logs, &inverse}) {
        CHECK(o->scalars.at("required_n") == normal.scalars.at("required_n"));
        CHECK(o->scalars.at("achieved_inclusion") == Approx(normal.scalars.at("achieved_inclusion")).epsilon(1e-8));
    }
    CHECK(logs.scalars.at("upper_limit") == Approx(std::exp(normal.scalars.at("upper_limit"))));
    CHECK(inverse.scalars.at("upper_limit") == Approx(1 / normal.scalars.at("lower_limit")));

    // Simulated. oracle: separate simulation in SciPy 1.16 with its own estimates (standard error in percent as listed)
    struct Case {
        nlohmann::json options;
        double n, percent, error;
    };
    const std::vector<Case> cases = {
        {{{"Distribution", "cauchy"}, {"Location", 10.0}, {"Scale", 1.0}, {"LowerSpec", -30.0}, {"UpperSpec", 50.0}}, 11, 91.420, 0.198},
        {{{"Distribution", "laplace"}, {"Location", 10.0}, {"Scale", 1.0}, {"LowerSpec", 4.0}, {"UpperSpec", 16.0}}, 30, 90.650, 0.206},
        {{{"Distribution", "largest extreme value"}, {"Location", 10.0}, {"Scale", 1.0}, {"LowerSpec", 6.5}, {"UpperSpec", 18.0}}, 14, 91.880, 0.193},
        {{{"Distribution", "smallest extreme value"}, {"Location", 10.0}, {"Scale", 1.0}, {"LowerSpec", 2.0}, {"UpperSpec", 13.5}}, 14, 91.880, 0.193},
        {{{"Distribution", "weibull"}, {"Shape", 2.0}, {"Scale", 10.0}, {"LowerSpec", 0.8}, {"UpperSpec", 25.0}}, 87, 90.050, 0.386},
        {{{"Distribution", "gamma"}, {"Shape", 3.0}, {"Scale", 2.0}, {"LowerSpec", 0.7}, {"UpperSpec", 20.0}}, 93, 90.630, 0.206},
    };
    for (const auto& c : cases) {
        INFO(c.options.dump());
        const auto o = run_new({}, "SAMSIZETOL", c.options);
        CHECK(std::abs(o.scalars.at("required_n") - c.n) <= 1.0);
        const double error = std::hypot(c.error, o.scalars.at("inclusion_std_error"));
        if (o.scalars.at("required_n") == c.n) CHECK(std::abs(o.scalars.at("achieved_inclusion") - c.percent) < 4.0 * error);
        CHECK(run_new({}, "SAMSIZETOL", c.options).scalars == o.scalars);  // the seed makes it repeatable
    }

    ProcedureRequest req;
    req.options = {{"Distribution", "weibull"}};
    CHECK(run_error({}, "SAMSIZETOL", req).find("specification limits") != std::string::npos);
    req.options = {{"Distribution", "laplace"}, {"UpperSpec", 1.0}, {"Sided", "one-sided"}};
    CHECK(run_error({}, "SAMSIZETOL", req).find("No sample size") != std::string::npos);
    req.options = {{"Distribution", "laplace"}, {"UpperSpec", 2.4}, {"Sided", "one-sided"}, {"MaxN", 50}};
    CHECK(run_error({}, "SAMSIZETOL", req).find("n = 50") != std::string::npos);
}

TEST_CASE("Every box plot has whiskers and lists outside points", "[proc_compare][boxplot]") {
    // By hand: quartiles 3 and 8, median 5.5, fences -4.5 and 15.5, so the whiskers end at 1 and 9 and 30 is outside.
    const std::vector<double> v = {1, 2, 3, 4, 5, 6, 7, 8, 9, 30};
    std::vector<double> stacked, zero(10, 0.0), minus;
    std::vector<std::string> group;
    for (double x : v) minus.push_back(-x);
    for (std::size_t i = 0; i < 20; ++i) {
        stacked.push_back(i < 10 ? v[i] : minus[i - 10]);
        group.push_back(i < 10 ? "g1" : "g2");
    }
    DataBook db;
    db.active_sheet().add_column(Column::make_numeric("a", v));
    db.active_sheet().add_column(Column::make_numeric("b", minus));
    db.active_sheet().add_column(Column::make_numeric("zero", zero));
    db.active_sheet().add_column(Column::make_numeric("y", stacked));
    db.active_sheet().add_column(Column::make_text("g", group));
    const std::map<std::string, std::map<std::string, std::string>> cases = {
        {"TWOSAM", {{"Sample1", "a"}, {"Sample2", "b"}}},
        {"PAIRED", {{"Sample1", "a"}, {"Sample2", "zero"}}},
        {"ONEWAY", {{"Data", "y"}, {"Group", "g"}}},
        {"MULTSAM", {{"Data", "a,b"}}},
    };

    const auto reg = make_registry();
    for (const auto& meta : reg.list_all()) {
        const std::string id = meta.id;
        const auto proc = reg.find(id);
        INFO(id);
        for (const auto& pane : proc->outputs()) {
            // A new procedure with a box plot must be added to the cases above
            if (pane.kind == OutputKind::Plot && pane.key.find("box") != std::string::npos) CHECK(cases.count(id) == 1);
        }
        const auto it = cases.find(id);
        if (it == cases.end()) continue;
        std::size_t found = 0;
        for (const auto& p : run_new(db, id, {}, it->second).plots) {
            if (p.kind != PlotKind::BoxWhisker) continue;
            ++found;
            const auto& box = p.series.at(0);
            const std::size_t n = box.x.size();
            REQUIRE(n == (id == "PAIRED" ? 1U : 2U));
            for (const auto* field : {&box.y, &box.lower, &box.upper, &box.extra, &box.size, &box.z}) REQUIRE(field->size() == n);
            CHECK(box.labels.size() == n);
            CHECK(box.y[0] == Approx(7.5));
            CHECK(box.lower[0] == 3.0);
            CHECK(box.extra[0] == 5.5);
            CHECK(box.upper[0] == 8.0);
            CHECK(box.size[0] == 1.0);
            CHECK(box.z[0] == 9.0);
            const auto& outside = p.series.at(1);
            CHECK(outside.name == "Outside points");
            CHECK(outside.kind == PlotKind::Scatter);
            REQUIRE(outside.y.size() == n);
            CHECK(outside.x[0] == 1.0);
            CHECK(outside.y[0] == 30.0);
            if (n == 2) {
                CHECK(box.size[1] == -9.0);
                CHECK(box.z[1] == -1.0);
                CHECK(outside.x[1] == 2.0);
                CHECK(outside.y[1] == -30.0);
            }
        }
        CHECK(found == 1);
    }
}

// ---- Findings of the second review ------------------------------------------------------------------

TEST_CASE("Backward selection refuses a model without error degrees of freedom", "[proc_compare][GLM]") {
    DataBook db;
    auto& s = db.active_sheet();
    const std::vector<double> x5 = {0.3, 1.1, -0.4, 2.0, 0.9, -1.2};
    std::vector<double> y;
    for (double v : x5) y.push_back(100.0 * v);
    s.add_column(Column::make_numeric("y", y));
    s.add_column(Column::make_numeric("x1", {1, 2, 4, 3, 7, 5}));
    s.add_column(Column::make_numeric("x2", {2, 1, 1, 5, 3, 8}));
    s.add_column(Column::make_numeric("x3", {5, 3, 8, 1, 1, 2}));
    s.add_column(Column::make_numeric("x4", {1, 0, 0, 1, 5, 2}));
    s.add_column(Column::make_numeric("x5", x5));
    ProcedureRequest req;
    req.inputs = {{"Y", "y"}, {"Covariates", "x1, x2, x3, x4, x5"}};
    req.options = {{"Stepwise", "backward"}, {"MaxSteps", 1}};
    CHECK(run_error(db, "GLM", req).find("degrees of freedom") != std::string::npos);
}
