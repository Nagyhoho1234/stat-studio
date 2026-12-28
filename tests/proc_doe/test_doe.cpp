#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "st/core/job.hpp"
#include "st/engine/registry.hpp"
#include "st/model/column.hpp"
#include "st/model/datasheet.hpp"
#include "st/proc/doe.hpp"

#include <cmath>
#include <string>
#include <vector>

using Catch::Approx;
using st::core::JobContext;
using st::engine::ProcedureOutput;
using st::engine::ProcedureRegistry;
using st::engine::ProcedureRequest;
using st::model::Column;
using st::model::DataBook;

namespace {

ProcedureRegistry make_registry() {
    ProcedureRegistry reg;
    st::proc::register_doe_procedures(reg);
    return reg;
}

ProcedureOutput run_proc(const ProcedureRegistry& reg,
                         const std::string& id,
                         const DataBook& db,
                         const ProcedureRequest& req = {}) {
    auto proc = reg.find(id);
    REQUIRE(proc != nullptr);
    JobContext job;
    auto res = proc->run(db, req, job);
    REQUIRE(res.has_value());
    return std::move(*res);
}

const std::vector<std::string> kExpectedIds = {
    "DOEAUGMENT",
    "DOECREATE",
    "DOEFIT",
    "DOEMULTRESPONSE",
    "DOEOPTIMIZE",
    "DOEWIZARD",
    "DOEWIZ_ALIAS_OPTIMAL_DESIGNS",
    "DOEWIZ_COMPUTER_GENERATED_DESIGNS",
    "DOEWIZ_DEFINITIVE_SCREENING_DESIGNS",
    "DOEWIZ_INNER_OUTER_ARRAYS",
    "DOEWIZ_MIXTURE_DESIGNS",
    "DOEWIZ_MULTILEVEL_FACTORIAL_DESIGNS",
    "DOEWIZ_MULTI_FACTOR_CATEGORICAL_DESIGNS",
    "DOEWIZ_PROCESS_AND_MIXTURE_FACTORS",
    "DOEWIZ_QUANTITATIVE_AND_CATEGORICAL_FACTORS",
    "DOEWIZ_RESPONSE_SURFACE_DESIGNS",
    "DOEWIZ_ROBUST_PARAMETER_DESIGNS",
    "DOEWIZ_SCREENING_DESIGNS",
    "DOEWIZ_SINGLE_FACTOR_CATEGORICAL_DESIGNS",
    "DOEWIZ_VARIANCE_COMPONENT_DESIGNS",
    "DOE_INNEROUTER",
    "DOE_MIXTURE",
    "DOE_MULTICAT",
    "DOE_MULTILEVEL",
    "DOE_RSM",
    "DOE_SCREENING",
    "DOE_SINGLECAT",
    "DOE_VARCOMP",
    "SCREENINGSELECT"
};

}  // namespace

TEST_CASE("DOE registry contains all 29 exact procedure IDs", "[doe][registry]") {
    auto reg = make_registry();
    REQUIRE(reg.size() == 29);
    for (const auto& id : kExpectedIds) {
        INFO("Checking procedure ID: " << id);
        REQUIRE(reg.contains(id));
        auto p = reg.find(id);
        REQUIRE(p != nullptr);
        REQUIRE(p->metadata().id == id);
        REQUIRE(p->metadata().category == "DOE");
    }
}

TEST_CASE("Full and fractional 2-level factorials are strictly orthogonal", "[doe][factorial]") {
    auto reg = make_registry();
    DataBook db;

    SECTION("Full 2^3 factorial") {
        ProcedureRequest req;
        req.options = {
            {"design_type", "full_factorial"},
            {"n_factors", 3},
            {"model_order", "2fi"},
            {"center_points", 0}
        };
        auto out = run_proc(reg, "DOECREATE", db, req);
        REQUIRE(out.scalars.at("n_runs") == Approx(8.0));
        REQUIRE(out.scalars.at("d_efficiency") == Approx(100.0).margin(1e-6));
        REQUIRE(out.scalars.at("g_efficiency") == Approx(100.0).margin(1e-6));
        REQUIRE(out.scalars.at("a_efficiency") == Approx(100.0).margin(1e-6));
        REQUIRE(out.scalars.at("max_vif") == Approx(1.0).margin(1e-6));
        REQUIRE(out.scalars.at("max_abs_corr") == Approx(0.0).margin(1e-6));
        REQUIRE(out.scalars.at("is_orthogonal") == Approx(1.0));
        REQUIRE(out.saveable_columns.size() == 6);  // RunOrder, StdOrder, Block, A, B, C
    }

    SECTION("Full 2^3 with center points, blocking, randomization") {
        ProcedureRequest req;
        req.options = {
            {"design_type", "full_factorial"},
            {"n_factors", 3},
            {"center_points", 2},
            {"blocks", 2},
            {"randomize", true},
            {"seed", 123}
        };
        auto out = run_proc(reg, "DOE_SCREENING", db, req);
        REQUIRE(out.scalars.at("n_runs") == Approx(12.0));  // 8 + 2*2 centers
        REQUIRE(out.scalars.at("n_center_points") == Approx(4.0));
    }

    SECTION("Fractional 2^(5-1) Resolution V") {
        ProcedureRequest req;
        req.options = {
            {"design_type", "fractional"},
            {"n_factors", 5},
            {"fraction_p", 1},
            {"model_order", "2fi"}
        };
        auto out = run_proc(reg, "DOE_SCREENING", db, req);
        REQUIRE(out.scalars.at("n_runs") == Approx(16.0));
        REQUIRE(out.scalars.at("d_efficiency") == Approx(100.0).margin(1e-6));
        REQUIRE(out.scalars.at("is_orthogonal") == Approx(1.0));
        REQUIRE(out.find_table("alias_structure") != nullptr);
    }

    SECTION("Fractional 2^(4-1) Resolution IV") {
        ProcedureRequest req;
        req.options = {
            {"design_type", "fractional"},
            {"n_factors", 4},
            {"fraction_p", 1},
            {"model_order", "main"}
        };
        auto out = run_proc(reg, "DOE_SCREENING", db, req);
        REQUIRE(out.scalars.at("n_runs") == Approx(8.0));
        REQUIRE(out.scalars.at("is_orthogonal") == Approx(1.0));
        REQUIRE(out.scalars.at("alias_trace") == Approx(0.0).margin(1e-6));
    }
}

TEST_CASE("Plackett-Burman screening designs are strictly orthogonal", "[doe][pb]") {
    auto reg = make_registry();
    DataBook db;

    const std::vector<std::pair<int, int>> cases = {
        {7, 8}, {11, 12}, {15, 16}, {19, 20}, {23, 24}
    };
    for (const auto& [k, expected_n] : cases) {
        INFO("Plackett-Burman k=" << k << " N=" << expected_n);
        ProcedureRequest req;
        req.options = {
            {"design_type", "plackett_burman"},
            {"n_factors", k},
            {"model_order", "main"}
        };
        auto out = run_proc(reg, "DOE_SCREENING", db, req);
        REQUIRE(out.scalars.at("n_runs") == Approx(static_cast<double>(expected_n)));
        REQUIRE(out.scalars.at("d_efficiency") == Approx(100.0).margin(1e-6));
        REQUIRE(out.scalars.at("max_vif") == Approx(1.0).margin(1e-6));
        REQUIRE(out.scalars.at("max_abs_corr") == Approx(0.0).margin(1e-6));
        REQUIRE(out.scalars.at("is_orthogonal") == Approx(1.0));
    }
}

TEST_CASE("Definitive Screening Designs (DSD) have orthogonal main effects & zero 2FI aliasing", "[doe][dsd]") {
    auto reg = make_registry();
    DataBook db;

    const std::vector<std::pair<int, int>> cases = {
        {4, 9}, {6, 13}, {8, 17}, {9, 21}, {10, 21}
    };
    for (const auto& [k, expected_n] : cases) {
        INFO("DSD k=" << k << " expected N=" << expected_n);
        ProcedureRequest req;
        req.options = {{"n_factors", k}, {"model_order", "main"}};
        auto out = run_proc(reg, "DOEWIZ_DEFINITIVE_SCREENING_DESIGNS", db, req);
        REQUIRE(out.scalars.at("n_runs") == Approx(static_cast<double>(expected_n)));
        REQUIRE(out.scalars.at("is_orthogonal") == Approx(1.0));
        REQUIRE(out.scalars.at("max_abs_corr") == Approx(0.0).margin(1e-6));
        REQUIRE(out.scalars.at("max_vif") == Approx(1.0).margin(1e-6));
        REQUIRE(out.scalars.at("alias_trace") == Approx(0.0).margin(1e-6));
    }
}

TEST_CASE("Response Surface Designs: CCD and BBD", "[doe][rsm]") {
    auto reg = make_registry();
    DataBook db;

    SECTION("CCD rotatable k=3") {
        ProcedureRequest req;
        req.options = {
            {"design_type", "ccd"},
            {"n_factors", 3},
            {"alpha_type", "rotatable"},
            {"center_points", 6},
            {"model_order", "quadratic"}
        };
        auto out = run_proc(reg, "DOE_RSM", db, req);
        REQUIRE(out.scalars.at("n_runs") == Approx(20.0));  // 8 + 6 + 6
        REQUIRE(out.scalars.at("n_model_terms") == Approx(10.0));
        REQUIRE(out.scalars.at("df_error") == Approx(10.0));
        REQUIRE(out.scalars.at("d_efficiency") > 50.0);
        REQUIRE(out.find_plot("design_geometry") != nullptr);
    }

    SECTION("BBD k=3") {
        ProcedureRequest req;
        req.options = {
            {"design_type", "bbd"},
            {"n_factors", 3},
            {"center_points", 3},
            {"model_order", "quadratic"}
        };
        auto out = run_proc(reg, "DOEWIZ_RESPONSE_SURFACE_DESIGNS", db, req);
        REQUIRE(out.scalars.at("n_runs") == Approx(15.0));  // 12 + 3
        REQUIRE(out.scalars.at("n_model_terms") == Approx(10.0));
        REQUIRE(out.scalars.at("condition_number") < 100.0);
    }

    SECTION("BBD k=6 is full-rank quadratic") {
        ProcedureRequest req;
        req.options = {
            {"design_type", "bbd"},
            {"n_factors", 6},
            {"center_points", 6},
            {"model_order", "quadratic"}
        };
        auto out = run_proc(reg, "DOE_RSM", db, req);
        REQUIRE(out.scalars.at("n_runs") == Approx(54.0));  // 48 + 6
        REQUIRE(out.scalars.at("n_model_terms") == Approx(28.0));
        REQUIRE(out.alert_status == "ok");
    }
}

TEST_CASE("Mixture Designs sum to 1.0 per run", "[doe][mixture]") {
    auto reg = make_registry();
    DataBook db;

    SECTION("Simplex-Lattice {3, 2}") {
        ProcedureRequest req;
        req.options = {
            {"design_type", "simplex_lattice"},
            {"n_factors", 3},
            {"degree", 2},
            {"include_centroid", true}
        };
        auto out = run_proc(reg, "DOE_MIXTURE", db, req);
        REQUIRE(out.scalars.at("n_runs") == Approx(7.0));  // 6 lattice + 1 centroid
        const auto* tbl = out.find_table("design_runs");
        REQUIRE(tbl != nullptr);
        for (const auto& row : tbl->rows) {
            const double s = std::get<double>(row[4]) + std::get<double>(row[5]) + std::get<double>(row[6]);
            REQUIRE(s == Approx(1.0).margin(1e-9));
        }
        auto* pl = out.find_plot("design_geometry");
        REQUIRE(pl != nullptr);
        REQUIRE(pl->kind == st::engine::PlotKind::Ternary);
    }

    SECTION("Simplex-Centroid q=3 with lower bounds") {
        ProcedureRequest req;
        req.options = {
            {"design_type", "simplex_centroid"},
            {"n_factors", 3},
            {"lower_bounds", "0.1,0.2,0.1"}
        };
        auto out = run_proc(reg, "DOEWIZ_MIXTURE_DESIGNS", db, req);
        REQUIRE(out.scalars.at("n_runs") == Approx(7.0));
        const auto* tbl = out.find_table("design_runs");
        REQUIRE(tbl != nullptr);
        for (const auto& row : tbl->rows) {
            const double c1 = std::get<double>(row[4]);
            const double c2 = std::get<double>(row[5]);
            const double c3 = std::get<double>(row[6]);
            REQUIRE(c1 >= 0.1 - 1e-9);
            REQUIRE(c2 >= 0.2 - 1e-9);
            REQUIRE(c3 >= 0.1 - 1e-9);
            REQUIRE((c1 + c2 + c3) == Approx(1.0).margin(1e-9));
        }
    }
}

TEST_CASE("Optimal Designs (D-optimal & Alias-optimal) achieve full rank and high efficiency", "[doe][optimal]") {
    auto reg = make_registry();
    DataBook db;

    ProcedureRequest req_d;
    req_d.options = {{"n_factors", 3}, {"n_runs", 12}, {"model_order", "quadratic"}, {"n_tries", 6}};
    auto out_d = run_proc(reg, "DOEWIZ_COMPUTER_GENERATED_DESIGNS", db, req_d);
    REQUIRE(out_d.scalars.at("n_runs") == Approx(12.0));
    REQUIRE(out_d.scalars.at("n_model_terms") == Approx(10.0));
    REQUIRE(out_d.alert_status == "ok");
    REQUIRE(out_d.scalars.at("d_efficiency") > 40.0);

    ProcedureRequest req_a;
    req_a.options = {{"n_factors", 4}, {"n_runs", 12}, {"model_order", "main"}, {"n_tries", 6}};
    auto out_a = run_proc(reg, "DOEWIZ_ALIAS_OPTIMAL_DESIGNS", db, req_a);
    REQUIRE(out_a.scalars.at("n_runs") == Approx(12.0));
    REQUIRE(out_a.alert_status == "ok");
    REQUIRE(out_a.scalars.at("d_efficiency") > 70.0);
}

TEST_CASE("DOEFIT recovers exact quadratic model and produces diagnostics", "[doe][fit]") {
    auto reg = make_registry();

    // Generate a 2-factor face-centered CCD (9 runs + 3 extra centers = 12)
    DataBook design_db;
    ProcedureRequest rsm_req;
    rsm_req.options = {
        {"design_type", "ccd"},
        {"n_factors", 2},
        {"alpha_type", "face"},
        {"center_points", 4}
    };
    auto rsm_out = run_proc(reg, "DOE_RSM", design_db, rsm_req);
    REQUIRE(rsm_out.scalars.at("n_runs") == Approx(12.0));

    // Populate databook with factors and synthetic response:
    // Y = 50 + 10*A - 6*B + 4*A*B + 3*A^2 - 2*B^2
    DataBook db;
    Column colA, colB;
    for (const auto& sc : rsm_out.saveable_columns) {
        if (sc.key == "A") colA = sc.column;
        if (sc.key == "B") colB = sc.column;
    }
    REQUIRE(colA.size() == 12);
    REQUIRE(colB.size() == 12);

    std::vector<double> y_vals(12);
    for (size_t i = 0; i < 12; ++i) {
        const double a = colA.numeric[i];
        const double b = colB.numeric[i];
        y_vals[i] = 50.0 + 10.0 * a - 6.0 * b + 4.0 * a * b + 3.0 * a * a - 2.0 * b * b;
    }
    db.active_sheet().add_column(colA);
    db.active_sheet().add_column(colB);
    db.active_sheet().add_column(Column::make_numeric("Yield", y_vals));

    ProcedureRequest fit_req;
    fit_req.inputs = {{"Y", "Yield"}, {"Factors", "A,B"}};
    fit_req.options = {{"model_order", "quadratic"}};
    auto fit_out = run_proc(reg, "DOEFIT", db, fit_req);

    REQUIRE(fit_out.scalars.at("r_squared") == Approx(1.0).margin(1e-8));
    REQUIRE(fit_out.scalars.at("adj_r_squared") == Approx(1.0).margin(1e-8));
    REQUIRE(fit_out.scalars.at("df_pure_error") == Approx(3.0));
    REQUIRE(fit_out.find_table("anova") != nullptr);
    REQUIRE(fit_out.find_table("coefficients") != nullptr);
    REQUIRE(fit_out.find_plot("pareto_effects") != nullptr);
    REQUIRE(fit_out.find_plot("normal_prob_effects") != nullptr);
    REQUIRE(fit_out.find_plot("residuals_vs_fitted") != nullptr);
    REQUIRE(fit_out.saveable_columns.size() == 5);

    // Check recovered coefficients
    const auto* ctbl = fit_out.find_table("coefficients");
    REQUIRE(ctbl != nullptr);
    REQUIRE(ctbl->rows.size() == 6);
    REQUIRE(std::get<double>(ctbl->rows[0][2]) == Approx(50.0).margin(1e-6));
    REQUIRE(std::get<double>(ctbl->rows[1][2]) == Approx(10.0).margin(1e-6));
    REQUIRE(std::get<double>(ctbl->rows[2][2]) == Approx(-6.0).margin(1e-6));
    REQUIRE(std::get<double>(ctbl->rows[3][2]) == Approx(4.0).margin(1e-6));
    REQUIRE(std::get<double>(ctbl->rows[4][2]) == Approx(3.0).margin(1e-6));
    REQUIRE(std::get<double>(ctbl->rows[5][2]) == Approx(-2.0).margin(1e-6));
}

TEST_CASE("DOEMULTRESPONSE optimizes multiple responses via Derringer-Suich desirability", "[doe][desirability]") {
    auto reg = make_registry();
    DataBook db;

    // 2^2 replicated + center = 9 runs
    std::vector<double> a = {-1, 1, -1, 1, 0, -1, 1, 0, 0};
    std::vector<double> b = {-1, -1, 1, 1, 0, -1, -1, 1, 0};
    std::vector<double> y1, y2;
    for (size_t i = 0; i < a.size(); ++i) {
        y1.push_back(50.0 + 10.0 * a[i] + 5.0 * b[i]);   // maximize -> prefers high A, high B
        y2.push_back(20.0 + 8.0 * a[i] - 6.0 * b[i]);    // minimize -> prefers low A, high B
    }
    db.active_sheet().add_column(Column::make_numeric("A", a));
    db.active_sheet().add_column(Column::make_numeric("B", b));
    db.active_sheet().add_column(Column::make_numeric("Y1", y1));
    db.active_sheet().add_column(Column::make_numeric("Y2", y2));

    ProcedureRequest req;
    req.inputs = {{"Y", "Y1,Y2"}, {"Factors", "A,B"}};
    req.options = {
        {"model_order", "main"},
        {"goal", "maximize,minimize"},
        {"search_samples", 400}
    };
    auto out = run_proc(reg, "DOEMULTRESPONSE", db, req);
    // Analytical optimum on [-1,1]^2 is at (A=0.25, B=1.0) with D = sqrt(405/840) ~= 0.6944
    REQUIRE(out.scalars.at("composite_desirability") == Approx(0.6944).margin(0.02));
    REQUIRE(out.find_table("desirability_goals") != nullptr);
    REQUIRE(out.find_table("optimal_solution") != nullptr);
    REQUIRE(out.find_table("top_solutions") != nullptr);
    REQUIRE(out.find_plot("desirability_contour") != nullptr);
    REQUIRE(out.find_plot("desirability_bars") != nullptr);
}

TEST_CASE("DOEAUGMENT and SCREENINGSELECT work as expected", "[doe][augment][catalog]") {
    auto reg = make_registry();
    DataBook db;

    ProcedureRequest aug_req;
    aug_req.options = {{"augment_type", "foldover"}, {"n_factors", 4}};
    auto aug_out = run_proc(reg, "DOEAUGMENT", db, aug_req);
    REQUIRE(aug_out.scalars.at("n_runs") == Approx(16.0));
    REQUIRE(aug_out.find_table("augment_comparison") != nullptr);

    ProcedureRequest sel_req;
    sel_req.options = {{"n_factors", 5}, {"max_runs", 32}};
    auto sel_out = run_proc(reg, "SCREENINGSELECT", db, sel_req);
    REQUIRE(sel_out.scalars.at("n_candidates") >= 3.0);
    REQUIRE(sel_out.find_table("screening_catalog") != nullptr);
    REQUIRE(sel_out.find_plot("screening_runs_chart") != nullptr);
}

TEST_CASE("All 29 DOE procedures execute cleanly end-to-end", "[doe][smoke]") {
    auto reg = make_registry();
    DataBook db;
    // Provide sample columns for DOEFIT / DOEMULTRESPONSE
    db.active_sheet().add_column(Column::make_numeric("A", {-1, 1, -1, 1, -1, 1, -1, 1, 0}));
    db.active_sheet().add_column(Column::make_numeric("B", {-1, -1, 1, 1, -1, -1, 1, 1, 0}));
    db.active_sheet().add_column(Column::make_numeric("Y1", {10, 18, 12, 22, 11, 19, 13, 21, 15}));
    db.active_sheet().add_column(Column::make_numeric("Y2", {5, 8, 4, 7, 5.2, 7.9, 4.1, 7.1, 6}));

    for (const auto& id : kExpectedIds) {
        INFO("Smoke running: " << id);
        ProcedureRequest req;
        if (id == "DOEFIT") {
            req.inputs = {{"Y", "Y1"}, {"Factors", "A,B"}};
            req.options = {{"model_order", "2fi"}};
        } else if (id == "DOEMULTRESPONSE") {
            req.inputs = {{"Y", "Y1,Y2"}, {"Factors", "A,B"}};
            req.options = {{"model_order", "main"}};
        }
        auto out = run_proc(reg, id, db, req);
        REQUIRE(out.procedure_id == id);
        REQUIRE(!out.tables.empty());
        REQUIRE(!out.plots.empty());
    }
}
