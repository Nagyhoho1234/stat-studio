#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "st/core/job.hpp"
#include "st/engine/registry.hpp"
#include "st/model/datasheet.hpp"
#include "st/proc/relate.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <random>
#include <string>
#include <vector>

using Catch::Approx;
using st::core::JobContext;
using st::engine::ProcedureRegistry;
using st::engine::ProcedureRequest;
using st::model::Column;
using st::model::DataBook;

namespace {

ProcedureRegistry make_registry() {
    ProcedureRegistry reg;
    st::proc::register_relate_procedures(reg);
    return reg;
}

}  // namespace

TEST_CASE("All 34 Relate procedures are registered", "[proc_relate][registry]") {
    auto reg = make_registry();
    const std::vector<std::string> expected = {
        "SREG", "MREG", "POLYREG", "NONLINREG", "COMPAREREG", "CALIBRATE",
        "REGSELECT", "RIDGEREG", "PLS", "ORTHOREG", "PIECEWISE", "QUANTILEREG",
        "LOGISTIC", "MULTILOGISTIC", "ORDINALREG", "POISSONREG", "NEGBINREG", "ZINB", "PROBIT",
        "PCA", "FACTOR", "CLUSTER", "KMEANS", "DISCRIM", "CANONICAL", "CORRESP", "MCORRESP", "MDS", "MVNORM",
        "CART", "FOREST", "SVM", "NNCLASS", "TEXTMINING"
    };
    REQUIRE(reg.size() == 34);
    for (const auto& id : expected) {
        INFO("Checking procedure ID: " << id);
        auto p = reg.find(id);
        REQUIRE(p != nullptr);
        CHECK(p->metadata().id == id);
        CHECK(p->metadata().category == "Relate");
        CHECK(!p->inputs().empty());
        CHECK(!p->outputs().empty());
    }
}

TEST_CASE("SREG fits exact linear relationship and compares transforms", "[proc_relate][SREG]") {
    auto reg = make_registry();
    DataBook db;
    std::vector<double> x = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    std::vector<double> y;
    for (double v : x) y.push_back(3.0 + 2.5 * v);
    db.active_sheet().add_column(Column::make_numeric("X", x));
    db.active_sheet().add_column(Column::make_numeric("Y", y));

    ProcedureRequest req;
    req.inputs = {{"Y", "Y"}, {"X", "X"}};
    req.options = {{"model", "linear"}, {"predict_x", 12.0}, {"compare_all", true}};
    JobContext job;
    auto res = reg.find("SREG")->run(db, req, job);
    REQUIRE(res.has_value());
    CHECK(res->scalars.at("intercept") == Approx(3.0).margin(1e-6));
    CHECK(res->scalars.at("slope") == Approx(2.5).margin(1e-6));
    CHECK(res->scalars.at("r_squared") == Approx(1.0).margin(1e-8));
    CHECK(res->scalars.at("predicted_y") == Approx(33.0).margin(1e-6));
    REQUIRE(res->find_table("comparison") != nullptr);
    CHECK(res->find_table("comparison")->rows.size() >= 15);
    REQUIRE(res->saveable_columns.size() == 2);
}

TEST_CASE("MREG recovers multiple regression coefficients and VIF", "[proc_relate][MREG]") {
    auto reg = make_registry();
    DataBook db;
    std::vector<double> x1 = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    std::vector<double> x2 = {2, 5, 1, 8, 3, 7, 4, 9, 2, 6, 8, 3};
    std::vector<double> y;
    for (size_t i = 0; i < x1.size(); ++i) {
        y.push_back(5.0 + 1.5 * x1[i] - 0.8 * x2[i]);
    }
    db.active_sheet().add_column(Column::make_numeric("X1", x1));
    db.active_sheet().add_column(Column::make_numeric("X2", x2));
    db.active_sheet().add_column(Column::make_numeric("Y", y));

    ProcedureRequest req;
    req.inputs = {{"Y", "Y"}, {"X", "X1, X2"}};
    JobContext job;
    auto res = reg.find("MREG")->run(db, req, job);
    REQUIRE(res.has_value());
    CHECK(res->scalars.at("beta_0") == Approx(5.0).margin(1e-6));
    CHECK(res->scalars.at("beta_1") == Approx(1.5).margin(1e-6));
    CHECK(res->scalars.at("beta_2") == Approx(-0.8).margin(1e-6));
    CHECK(res->scalars.at("r_squared") == Approx(1.0).margin(1e-8));
    CHECK(res->scalars.at("max_vif") >= 1.0);
    CHECK(res->saveable_columns.size() == 3);
}

TEST_CASE("POLYREG fits quadratic model with sequential ANOVA", "[proc_relate][POLYREG]") {
    auto reg = make_registry();
    DataBook db;
    std::vector<double> x, y;
    for (int i = -5; i <= 5; ++i) {
        double xv = static_cast<double>(i);
        x.push_back(xv);
        y.push_back(2.0 - 3.0 * xv + 1.2 * xv * xv);
    }
    db.active_sheet().add_column(Column::make_numeric("X", x));
    db.active_sheet().add_column(Column::make_numeric("Y", y));

    ProcedureRequest req;
    req.inputs = {{"Y", "Y"}, {"X", "X"}};
    req.options = {{"degree", 2}};
    JobContext job;
    auto res = reg.find("POLYREG")->run(db, req, job);
    REQUIRE(res.has_value());
    CHECK(res->scalars.at("beta_0") == Approx(2.0).margin(1e-6));
    CHECK(res->scalars.at("beta_1") == Approx(-3.0).margin(1e-6));
    CHECK(res->scalars.at("beta_2") == Approx(1.2).margin(1e-6));
    CHECK(res->scalars.at("r_squared") == Approx(1.0).margin(1e-8));
}

TEST_CASE("NONLINREG fits exponential growth via Levenberg-Marquardt", "[proc_relate][NONLINREG]") {
    auto reg = make_registry();
    DataBook db;
    std::vector<double> x, y;
    for (int i = 0; i < 15; ++i) {
        double xv = 0.25 * static_cast<double>(i);
        x.push_back(xv);
        y.push_back(4.0 * std::exp(0.6 * xv));
    }
    db.active_sheet().add_column(Column::make_numeric("X", x));
    db.active_sheet().add_column(Column::make_numeric("Y", y));

    ProcedureRequest req;
    req.inputs = {{"Y", "Y"}, {"X", "X"}};
    req.options = {{"model", "exponential"}};
    JobContext job;
    auto res = reg.find("NONLINREG")->run(db, req, job);
    REQUIRE(res.has_value());
    CHECK(res->scalars.at("param_1") == Approx(4.0).margin(1e-3));
    CHECK(res->scalars.at("param_2") == Approx(0.6).margin(1e-3));
    CHECK(res->scalars.at("r_squared") == Approx(1.0).margin(1e-5));
}

TEST_CASE("RIDGEREG handles collinear predictors and reports optimal lambda", "[proc_relate][RIDGEREG]") {
    auto reg = make_registry();
    DataBook db;
    std::vector<double> x1, x2, y;
    for (int i = 1; i <= 20; ++i) {
        double v = static_cast<double>(i);
        double d = (i % 2 == 0) ? 0.05 : -0.05;
        x1.push_back(v);
        x2.push_back(v + d);
        y.push_back(1.0 + 2.0 * v + 0.5 * (i % 3));
    }
    db.active_sheet().add_column(Column::make_numeric("X1", x1));
    db.active_sheet().add_column(Column::make_numeric("X2", x2));
    db.active_sheet().add_column(Column::make_numeric("Y", y));

    ProcedureRequest req;
    req.inputs = {{"Y", "Y"}, {"X", "X1, X2"}};
    req.options = {{"lambda_max", 20.0}, {"n_steps", 21}};
    JobContext job;
    auto res = reg.find("RIDGEREG")->run(db, req, job);
    REQUIRE(res.has_value());
    CHECK(res->scalars.at("r_squared") > 0.95);
    CHECK(res->scalars.at("optimal_lambda") >= 0.0);
    REQUIRE(res->find_table("trace") != nullptr);
    CHECK(res->find_table("trace")->rows.size() == 21);
}

TEST_CASE("LOGISTIC separates binary classes with high AUC", "[proc_relate][LOGISTIC]") {
    auto reg = make_registry();
    DataBook db;
    std::vector<double> x, y;
    for (int i = 0; i < 30; ++i) {
        double xv = -3.0 + 0.2 * static_cast<double>(i);
        x.push_back(xv);
        y.push_back(xv >= 0.0 ? 1.0 : 0.0);
    }
    db.active_sheet().add_column(Column::make_numeric("X", x));
    db.active_sheet().add_column(Column::make_numeric("Y", y));

    ProcedureRequest req;
    req.inputs = {{"Y", "Y"}, {"X", "X"}};
    JobContext job;
    auto res = reg.find("LOGISTIC")->run(db, req, job);
    REQUIRE(res.has_value());
    CHECK(res->scalars.at("auc") > 0.95);
    CHECK(res->scalars.at("accuracy") >= 0.90);
    CHECK(res->scalars.at("beta_1") > 0.0);
    CHECK(res->find_plot("roc_plot") != nullptr);
}

TEST_CASE("POISSONREG recovers log-rate slope", "[proc_relate][POISSONREG]") {
    auto reg = make_registry();
    DataBook db;
    std::vector<double> x, y;
    for (int i = 0; i < 20; ++i) {
        double xv = 0.2 * static_cast<double>(i);
        x.push_back(xv);
        y.push_back(std::round(std::exp(0.5 + 0.7 * xv)));
    }
    db.active_sheet().add_column(Column::make_numeric("X", x));
    db.active_sheet().add_column(Column::make_numeric("Y", y));

    ProcedureRequest req;
    req.inputs = {{"Y", "Y"}, {"X", "X"}};
    JobContext job;
    auto res = reg.find("POISSONREG")->run(db, req, job);
    REQUIRE(res.has_value());
    CHECK(res->scalars.at("beta_0") == Approx(0.5).margin(0.15));
    CHECK(res->scalars.at("beta_1") == Approx(0.7).margin(0.08));
    CHECK(res->scalars.at("pseudo_r2") > 0.90);
}

TEST_CASE("PCA extracts dominant variance along correlated variables", "[proc_relate][PCA]") {
    auto reg = make_registry();
    DataBook db;
    std::vector<double> x1, x2, x3;
    for (int i = 1; i <= 25; ++i) {
        double t = static_cast<double>(i);
        double eps = (i % 2 == 0) ? 0.1 : -0.1;
        x1.push_back(t);
        x2.push_back(2.0 * t + eps);
        x3.push_back(-1.5 * t + 0.5 * eps);
    }
    db.active_sheet().add_column(Column::make_numeric("X1", x1));
    db.active_sheet().add_column(Column::make_numeric("X2", x2));
    db.active_sheet().add_column(Column::make_numeric("X3", x3));

    ProcedureRequest req;
    req.inputs = {{"Variables", "X1, X2, X3"}};
    JobContext job;
    auto res = reg.find("PCA")->run(db, req, job);
    REQUIRE(res.has_value());
    CHECK(res->scalars.at("pct_var_1") > 99.0);
    CHECK(res->scalars.at("eigenvalue_1") > 2.95);
    CHECK(res->saveable_columns.size() == 2);
}

TEST_CASE("KMEANS finds well-separated clusters with high silhouette", "[proc_relate][KMEANS]") {
    auto reg = make_registry();
    DataBook db;
    std::vector<double> x = {0.0, 0.2, -0.1, 0.1, 10.0, 10.2, 9.9, 10.1, 20.0, 20.1, 19.9, 20.2};
    std::vector<double> y = {0.0, -0.1, 0.2, 0.1, 0.0, 0.1, -0.2, 0.1, 10.0, 10.2, 9.8, 10.1};
    db.active_sheet().add_column(Column::make_numeric("X", x));
    db.active_sheet().add_column(Column::make_numeric("Y", y));

    ProcedureRequest req;
    req.inputs = {{"Variables", "X, Y"}};
    req.options = {{"k", 3}, {"n_init", 10}, {"seed", 7}};
    JobContext job;
    auto res = reg.find("KMEANS")->run(db, req, job);
    REQUIRE(res.has_value());
    CHECK(res->scalars.at("silhouette") > 0.85);
    CHECK(res->scalars.at("between_ss_pct") > 95.0);
}

TEST_CASE("DISCRIM classifies well-separated groups accurately", "[proc_relate][DISCRIM]") {
    auto reg = make_registry();
    DataBook db;
    std::vector<std::string> g;
    std::vector<double> x1, x2;
    for (int i = 0; i < 10; ++i) {
        double d = static_cast<double>(i) * 0.1;
        g.push_back("A"); x1.push_back(1.0 + d); x2.push_back(2.0 - d);
        g.push_back("B"); x1.push_back(6.0 + d); x2.push_back(2.5 + d);
        g.push_back("C"); x1.push_back(3.5 - d); x2.push_back(8.0 + d);
    }
    db.active_sheet().add_column(Column::make_text("G", g));
    db.active_sheet().add_column(Column::make_numeric("X1", x1));
    db.active_sheet().add_column(Column::make_numeric("X2", x2));

    ProcedureRequest req;
    req.inputs = {{"Group", "G"}, {"X", "X1, X2"}};
    JobContext job;
    auto res = reg.find("DISCRIM")->run(db, req, job);
    REQUIRE(res.has_value());
    CHECK(res->scalars.at("accuracy") == Approx(1.0).margin(1e-6));
}

TEST_CASE("CART handles classification and regression", "[proc_relate][CART]") {
    auto reg = make_registry();
    DataBook db;
    std::vector<double> x1, x2;
    std::vector<std::string> cls;
    std::vector<double> yr;
    for (int i = 0; i < 20; ++i) {
        double xv = static_cast<double>(i);
        x1.push_back(xv);
        x2.push_back(static_cast<double>(i % 3));
        cls.push_back(xv < 10.0 ? "Low" : "High");
        yr.push_back(xv < 10.0 ? 2.0 : 12.0);
    }
    db.active_sheet().add_column(Column::make_numeric("X1", x1));
    db.active_sheet().add_column(Column::make_numeric("X2", x2));
    db.active_sheet().add_column(Column::make_text("C", cls));
    db.active_sheet().add_column(Column::make_numeric("YR", yr));

    JobContext job;
    {
        ProcedureRequest req;
        req.inputs = {{"Y", "C"}, {"X", "X1, X2"}};
        req.options = {{"max_depth", 3}};
        auto res = reg.find("CART")->run(db, req, job);
        REQUIRE(res.has_value());
        CHECK(res->scalars.at("accuracy") == Approx(1.0).margin(1e-6));
    }
    {
        ProcedureRequest req;
        req.inputs = {{"Y", "YR"}, {"X", "X1, X2"}};
        req.options = {{"task", "regression"}, {"max_depth", 3}};
        auto res = reg.find("CART")->run(db, req, job);
        REQUIRE(res.has_value());
        CHECK(res->scalars.at("r_squared") == Approx(1.0).margin(1e-6));
    }
}

TEST_CASE("TEXTMINING extracts TF-IDF terms and document similarity", "[proc_relate][TEXTMINING]") {
    auto reg = make_registry();
    DataBook db;
    db.active_sheet().add_column(Column::make_text("Doc", {
        "statistical regression models and linear regression",
        "statistical analysis using linear models",
        "quantum mechanics and particle physics",
        "quantum physics wave equations"
    }));

    ProcedureRequest req;
    req.inputs = {{"Text", "Doc"}};
    req.options = {{"top_n", 10}, {"remove_stopwords", true}};
    JobContext job;
    auto res = reg.find("TEXTMINING")->run(db, req, job);
    REQUIRE(res.has_value());
    CHECK(res->scalars.at("n_documents") == Approx(4.0));
    CHECK(res->scalars.at("vocab_size") >= 5.0);
    auto* sim = res->find_table("similarity");
    REQUIRE(sim != nullptr);
    REQUIRE(sim->rows.size() == 4);
    // Diagonal cosine similarity == 1.0
    CHECK(std::get<double>(sim->rows[0][1]) == Approx(1.0).margin(1e-6));
    // Docs 0 & 1 share statistical/linear/models -> much more similar than Docs 0 & 2
    CHECK(std::get<double>(sim->rows[0][2]) > std::get<double>(sim->rows[0][3]));
}

TEST_CASE("Smoke test remaining Relate procedures", "[proc_relate][smoke]") {
    auto reg = make_registry();
    DataBook db;
    std::vector<double> x1, x2, x3, y, cnt, zcnt, bin, dose, tot, killed;
    std::vector<std::string> grp, cat1, cat2, ord;
    for (int i = 0; i < 24; ++i) {
        double v = static_cast<double>(i + 1);
        x1.push_back(v);
        x2.push_back(std::sin(0.5 * v) * 3.0 + static_cast<double>(i % 5));
        x3.push_back(std::cos(0.4 * v) * 2.0 + 0.3 * v);
        y.push_back(2.0 + 0.8 * v + (i > 12 ? 1.5 * (v - 12.0) : 0.0) + 0.2 * x2.back());
        cnt.push_back(static_cast<double>((i % 6) + 1 + i / 4));
        zcnt.push_back(i % 3 == 0 ? 0.0 : static_cast<double>(1 + i / 5));
        bin.push_back(i >= 12 ? 1.0 : 0.0);
        dose.push_back(0.5 * v);
        tot.push_back(10.0);
        killed.push_back(std::min(10.0, std::round(v / 2.5)));
        grp.push_back(i < 12 ? "G1" : "G2");
        cat1.push_back(i % 2 == 0 ? "R1" : "R2");
        cat2.push_back(i % 3 == 0 ? "C1" : (i % 3 == 1 ? "C2" : "C3"));
        ord.push_back(i < 8 ? "1" : (i < 16 ? "2" : "3"));
    }
    auto& sh = db.active_sheet();
    sh.add_column(Column::make_numeric("X1", x1));
    sh.add_column(Column::make_numeric("X2", x2));
    sh.add_column(Column::make_numeric("X3", x3));
    sh.add_column(Column::make_numeric("Y", y));
    sh.add_column(Column::make_numeric("CNT", cnt));
    sh.add_column(Column::make_numeric("ZCNT", zcnt));
    sh.add_column(Column::make_numeric("BIN", bin));
    sh.add_column(Column::make_numeric("DOSE", dose));
    sh.add_column(Column::make_numeric("TOT", tot));
    sh.add_column(Column::make_numeric("KILLED", killed));
    sh.add_column(Column::make_text("GRP", grp));
    sh.add_column(Column::make_text("CAT1", cat1));
    sh.add_column(Column::make_text("CAT2", cat2));
    sh.add_column(Column::make_text("ORD", ord));

    JobContext job;
    auto check_run = [&](const std::string& id, const std::map<std::string, std::string>& in,
                         nlohmann::json opts = nlohmann::json::object()) {
        INFO("Smoke testing: " << id);
        ProcedureRequest r;
        r.inputs = in;
        r.options = opts;
        auto out = reg.find(id)->run(db, r, job);
        REQUIRE(out.has_value());
        CHECK(out->procedure_id == id);
        CHECK(!out->tables.empty());
    };

    check_run("COMPAREREG", {{"Y", "Y"}, {"X", "X1"}, {"Group", "GRP"}});
    check_run("CALIBRATE", {{"Y", "Y"}, {"X", "X1"}}, {{"y_new", 15.0}});
    check_run("REGSELECT", {{"Y", "Y"}, {"X", "X1, X2, X3"}});
    check_run("PLS", {{"Y", "Y"}, {"X", "X1, X2, X3"}}, {{"n_components", 2}});
    check_run("ORTHOREG", {{"Y", "Y"}, {"X", "X1"}});
    check_run("PIECEWISE", {{"Y", "Y"}, {"X", "X1"}});
    check_run("QUANTILEREG", {{"Y", "Y"}, {"X", "X1, X2"}}, {{"tau", 0.5}});
    check_run("MULTILOGISTIC", {{"Y", "ORD"}, {"X", "X1, X2"}}, {{"max_iter", 100}});
    check_run("ORDINALREG", {{"Y", "ORD"}, {"X", "X1"}});
    check_run("NEGBINREG", {{"Y", "CNT"}, {"X", "X1"}});
    check_run("ZINB", {{"Y", "ZCNT"}, {"X", "X1"}});
    // KILLED never exceeds TOT; CNT does, which is now an error.
    check_run("PROBIT", {{"Dose", "DOSE"}, {"Response", "KILLED"}, {"Total", "TOT"}});
    check_run("FACTOR", {{"Variables", "X1, X2, X3"}}, {{"n_factors", 2}});
    check_run("CLUSTER", {{"Variables", "X1, X2, X3"}}, {{"n_clusters", 3}});
    check_run("CANONICAL", {{"Set1", "X1, X2"}, {"Set2", "X3, Y"}});
    check_run("CORRESP", {{"RowVar", "CAT1"}, {"ColVar", "CAT2"}});
    check_run("MCORRESP", {{"Variables", "CAT1, CAT2, GRP"}});
    check_run("MDS", {{"Variables", "X1, X2, X3"}}, {{"dimensions", 2}});
    check_run("MVNORM", {{"Variables", "X1, X2, X3"}});
    check_run("FOREST", {{"Y", "BIN"}, {"X", "X1, X2, X3"}}, {{"n_trees", 15}});
    check_run("SVM", {{"Y", "BIN"}, {"X", "X1, X2"}}, {{"kernel", "linear"}});
    check_run("SVM", {{"Y", "BIN"}, {"X", "X1, X2"}}, {{"kernel", "rbf"}});
    check_run("NNCLASS", {{"Y", "BIN"}, {"X", "X1, X2"}}, {{"epochs", 60}, {"hidden_units", 6}});
}

TEST_CASE("ZINB recovers overdispersion and zero-inflation rate on synthetic NB2 data", "[proc_relate][ZINB]") {
    auto reg = make_registry();
    DataBook db;

    // Generate synthetic zero-inflated negative binomial data:
    //   true structural zero probability pi = 0.35
    //   count model: mu = exp(1.2 + 0.3 * x)
    //   NB2 dispersion: alpha = 0.8 (size r = 1 / 0.8 = 1.25)
    std::mt19937 rng(20261228);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_real_distribution<double> ux(-1.5, 1.5);
    const double true_pi = 0.35;
    const double true_alpha = 0.8;
    const double r = 1.0 / true_alpha;

    const size_t n = 400;
    std::vector<double> x(n), y(n);
    for (size_t i = 0; i < n; ++i) {
        x[i] = ux(rng);
        if (u01(rng) < true_pi) {
            y[i] = 0.0;
        } else {
            const double mu = std::exp(1.2 + 0.3 * x[i]);
            // Gamma-Poisson mixture gives exact NB2(mu, alpha) with Var = mu + alpha * mu^2
            std::gamma_distribution<double> gamma_dist(r, mu / r);
            const double lambda = gamma_dist(rng);
            std::poisson_distribution<int> pois_dist(lambda);
            y[i] = static_cast<double>(pois_dist(rng));
        }
    }

    auto& sh = db.active_sheet();
    sh.add_column(Column::make_numeric("X", x));
    sh.add_column(Column::make_numeric("Y", y));

    JobContext job;
    {
        ProcedureRequest req;
        req.inputs = {{"Y", "Y"}, {"X", "X"}};
        req.options = {{"distribution", "NegativeBinomial"}};
        auto res = reg.find("ZINB")->run(db, req, job);
        REQUIRE(res.has_value());
        CHECK(res->scalars.at("alpha") > 0.1);
        CHECK(res->scalars.at("mean_zero_prob") == Approx(true_pi).margin(0.12));
        CHECK(std::isfinite(res->scalars.at("log_likelihood")));
        CHECK(std::isfinite(res->scalars.at("aic")));
        CHECK(std::isfinite(res->scalars.at("bic")));
        CHECK(std::isfinite(res->scalars.at("zero_fraction")));
        REQUIRE(res->find_table("count_model") != nullptr);
        REQUIRE(res->find_table("zero_model") != nullptr);
        REQUIRE(res->find_table("summary") != nullptr);
    }
    {
        ProcedureRequest req;
        req.inputs = {{"Y", "Y"}, {"X", "X"}};
        req.options = {{"distribution", "Poisson"}};
        auto res = reg.find("ZINB")->run(db, req, job);
        REQUIRE(res.has_value());
        CHECK(res->scalars.at("alpha") == Approx(0.0).margin(1e-12));
        CHECK(std::isfinite(res->scalars.at("log_likelihood")));
        CHECK(std::isfinite(res->scalars.at("aic")));
        CHECK(std::isfinite(res->scalars.at("bic")));
        CHECK(std::isfinite(res->scalars.at("mean_zero_prob")));
    }
}
