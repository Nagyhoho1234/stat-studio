// Properties of generated designs, recomputed here from the design_runs table only.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "st/core/job.hpp"
#include "st/engine/registry.hpp"
#include "st/model/datasheet.hpp"
#include "st/proc/doe.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <bit>
#include <cmath>
#include <map>
#include <set>
#include <string>
#include <vector>

using Catch::Approx;
using st::engine::ProcedureOutput;
using st::engine::ProcedureRequest;
using nlohmann::json;

namespace {

const st::engine::ProcedureRegistry& registry() {
    static const auto reg = [] {
        st::engine::ProcedureRegistry r;
        st::proc::register_doe_procedures(r);
        return r;
    }();
    return reg;
}

st::core::Result<ProcedureOutput> try_run(const std::string& id, const json& options) {
    ProcedureRequest req;
    req.options = options;
    st::core::JobContext job;
    const auto proc = registry().find(id);
    REQUIRE(proc != nullptr);
    return st::engine::execute_procedure(*proc, st::model::DataBook{}, req, job);
}

ProcedureOutput run(const std::string& id, const json& options) {
    auto res = try_run(id, options);
    INFO(id << " " << options.dump() << ": " << (res ? std::string("ok") : res.error().message));
    REQUIRE(res.has_value());
    return std::move(*res);
}

struct Design {
    Eigen::MatrixXd x;  // numeric factors; text factors are 0
    std::vector<std::vector<std::string>> text;
    std::vector<int> block, std_order;
    std::vector<std::string> type;
};

Design design_of(const ProcedureOutput& out) {
    const auto it = std::find_if(out.tables.begin(), out.tables.end(), [](const auto& t) { return t.key == "design_runs"; });
    REQUIRE(it != out.tables.end());
    Design d;
    const auto n = static_cast<Eigen::Index>(it->rows.size());
    const auto k = static_cast<Eigen::Index>(it->headers.size()) - 4;
    d.x = Eigen::MatrixXd::Zero(n, k);
    for (Eigen::Index i = 0; i < n; ++i) {
        const auto& row = it->rows[static_cast<size_t>(i)];
        d.std_order.push_back(static_cast<int>(std::get<int64_t>(row[1])));
        d.block.push_back(static_cast<int>(std::get<int64_t>(row[2])));
        d.type.push_back(std::get<std::string>(row[3]));
        std::vector<std::string> txt;
        for (Eigen::Index j = 0; j < k; ++j) {
            const auto& c = row[static_cast<size_t>(j) + 4];
            if (const auto* v = std::get_if<double>(&c)) d.x(i, j) = *v;
            else if (const auto* t = std::get_if<std::string>(&c)) txt.push_back(*t);
        }
        d.text.push_back(std::move(txt));
    }
    return d;
}

Design make(const std::string& id, const json& options) { return design_of(run(id, options)); }

bool has_warning(const ProcedureOutput& out, const std::string& text) {
    return std::any_of(out.warnings.begin(), out.warnings.end(), [&](const auto& w) { return w.find(text) != std::string::npos; });
}

// Shortest set of columns whose product is constant (the word length of the defining relation).
int resolution_from_matrix(const Eigen::MatrixXd& x, int longest) {
    const auto k = static_cast<uint32_t>(x.cols());
    int best = longest + 1;
    for (uint32_t m = 1; m < (1u << k); ++m) {
        const int len = std::popcount(m);
        if (len >= best) continue;
        double sum = 0.0;
        for (Eigen::Index i = 0; i < x.rows(); ++i) {
            double p = 1.0;
            for (uint32_t j = 0; j < k; ++j) {
                if (m & (1u << j)) p *= x(i, j);
            }
            sum += p;
        }
        if (std::abs(sum) == static_cast<double>(x.rows())) best = len;
    }
    return best;
}

// Intercept, main effects, squares (quadratic only) and two-factor interactions
Eigen::MatrixXd model_matrix(const Eigen::MatrixXd& x, bool quadratic, bool interactions = true) {
    std::vector<Eigen::VectorXd> cols{Eigen::VectorXd::Ones(x.rows())};
    for (Eigen::Index j = 0; j < x.cols(); ++j) cols.push_back(x.col(j));
    if (interactions) {
        for (Eigen::Index a = 0; a < x.cols(); ++a) {
            for (Eigen::Index b = a + 1; b < x.cols(); ++b) cols.push_back(x.col(a).cwiseProduct(x.col(b)));
        }
    }
    if (quadratic) {
        for (Eigen::Index j = 0; j < x.cols(); ++j) cols.push_back(x.col(j).cwiseAbs2());
    }
    Eigen::MatrixXd m(x.rows(), static_cast<Eigen::Index>(cols.size()));
    for (size_t j = 0; j < cols.size(); ++j) m.col(static_cast<Eigen::Index>(j)) = cols[j];
    return m;
}

Eigen::Index rank_of(const Eigen::MatrixXd& m) { return Eigen::ColPivHouseholderQR<Eigen::MatrixXd>(m).setThreshold(1e-9).rank(); }

double d_efficiency(const Eigen::MatrixXd& m) {
    const Eigen::VectorXd ev = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(m.transpose() * m).eigenvalues();
    if (ev.minCoeff() <= 0.0) return 0.0;
    return 100.0 * std::exp(ev.array().log().mean()) / static_cast<double>(m.rows());
}

void check_orthogonal(const Eigen::MatrixXd& x) {
    const Eigen::MatrixXd g = x.transpose() * x;
    for (Eigen::Index a = 0; a < x.cols(); ++a) {
        CHECK(std::abs(x.col(a).sum()) < 1e-9);
        for (Eigen::Index b = 0; b < a; ++b) CHECK(std::abs(g(a, b)) < 1e-9);
    }
}

// Every factor has mean zero inside every block, so no main effect is mixed with blocks
void check_blocks_clear_of_main_effects(const Design& d, int n_blocks) {
    std::map<int, std::pair<int, Eigen::VectorXd>> sums;
    for (Eigen::Index i = 0; i < d.x.rows(); ++i) {
        auto& s = sums.try_emplace(d.block[static_cast<size_t>(i)], 0, Eigen::VectorXd::Zero(d.x.cols())).first->second;
        ++s.first;
        s.second += d.x.row(i).transpose();
    }
    CHECK(static_cast<int>(sums.size()) == n_blocks);
    for (const auto& [b, s] : sums) {
        CHECK(s.first == d.x.rows() / n_blocks);
        CHECK(s.second.cwiseAbs().maxCoeff() < 1e-9);
    }
}

}  // namespace

TEST_CASE("Every 2^(k-p) fraction has the resolution of its defining relation", "[proc_doe][designs]") {
    // Highest resolutions for these sizes, found by exhaustive generator search
    const std::map<std::pair<int, int>, int> expected = {
        {{3, 1}, 3}, {{4, 1}, 4}, {{5, 1}, 5}, {{5, 2}, 3}, {{6, 1}, 6}, {{6, 2}, 4}, {{6, 3}, 3}, {{7, 1}, 7},
        {{7, 2}, 4}, {{7, 3}, 4}, {{7, 4}, 3}, {{8, 2}, 5}, {{8, 3}, 4}, {{8, 4}, 4}, {{9, 2}, 6}, {{9, 3}, 4},
        {{9, 4}, 4}, {{9, 5}, 3}, {{10, 2}, 6}, {{10, 3}, 5}, {{10, 4}, 4}, {{11, 3}, 6}, {{11, 4}, 5},
        {{11, 5}, 4}, {{12, 4}, 6}, {{12, 5}, 4}, {{12, 7}, 4}};
    const std::vector<std::string> roman = {"", "I", "II", "III", "IV", "V", "VI", "VII"};
    for (const auto& [kp, res] : expected) {
        const auto [k, p] = kp;
        INFO("2^(" << k << "-" << p << ")");
        const json opt = {{"design_type", "fractional"}, {"n_factors", k}, {"fraction_p", p}};
        const auto out = run("DOE_SCREENING", opt);
        const auto d = design_of(out);
        CHECK(d.x.rows() == (Eigen::Index{1} << (k - p)));
        CHECK(d.x.cwiseAbs().minCoeff() == 1.0);
        check_orthogonal(d.x);
        CHECK(resolution_from_matrix(d.x, k) == res);
        CHECK(out.analysis_summary.find("Resolution: " + roman[static_cast<size_t>(res)] + "\n") != std::string::npos);
        CHECK(design_of(run("DOE_SCREENING", opt)).x == d.x);  // was uninitialised memory for some sizes
    }
}

TEST_CASE("Fractions that do not exist are refused", "[proc_doe][designs]") {
    const std::vector<std::pair<int, int>> bad = {{5, 3}, {4, 2}, {6, 4}, {7, 5}, {8, 5}, {8, 6}, {9, 6}, {9, 7}, {10, 7}};
    for (const auto& [k, p] : bad) {
        INFO(k << "-" << p);
        CHECK_FALSE(try_run("DOE_SCREENING", {{"design_type", "fractional"}, {"n_factors", k}, {"fraction_p", p}}).has_value());
    }
}

TEST_CASE("Blocks of two-level designs leave all main effects clear", "[proc_doe][designs]") {
    struct Case { int k, p, blocks; };
    for (const auto& c : std::vector<Case>{{3, 0, 2}, {3, 0, 4}, {4, 0, 2}, {4, 0, 4}, {5, 0, 4}, {5, 0, 8}, {4, 1, 2}, {5, 1, 2}, {6, 2, 2}, {7, 3, 2}}) {
        INFO("2^(" << c.k << "-" << c.p << ") in " << c.blocks);
        const auto d = make("DOE_SCREENING", {{"design_type", c.p > 0 ? "fractional" : "full_factorial"}, {"n_factors", c.k},
                                              {"fraction_p", c.p}, {"blocks", c.blocks}});
        check_blocks_clear_of_main_effects(d, c.blocks);
    }
    CHECK_FALSE(try_run("DOE_SCREENING", {{"design_type", "full_factorial"}, {"n_factors", 3}, {"blocks", 3}}).has_value());
}

TEST_CASE("Randomisation stays within blocks and repeats for a seed", "[proc_doe][designs]") {
    const json opt = {{"design_type", "full_factorial"}, {"n_factors", 4}, {"blocks", 4}, {"randomize", true}, {"seed", 7}};
    const auto a = make("DOE_SCREENING", opt), b = make("DOE_SCREENING", opt);
    CHECK(a.x == b.x);
    CHECK(a.std_order == b.std_order);
    check_blocks_clear_of_main_effects(a, 4);
    int changes = 0;
    for (size_t i = 1; i < a.block.size(); ++i) changes += a.block[i] != a.block[i - 1];
    CHECK(changes == 3);
    CHECK_FALSE(std::is_sorted(a.std_order.begin(), a.std_order.end()));
    json other = opt;
    other["seed"] = 8;
    CHECK(make("DOE_SCREENING", other).std_order != a.std_order);

    const auto rcbd = make("DOE_SINGLECAT", {{"n_levels", 4}, {"replicates", 1}, {"blocks", 3}, {"randomize", true}});
    std::map<int, std::set<std::string>> seen;
    for (size_t i = 0; i < rcbd.block.size(); ++i) seen[rcbd.block[i]].insert(rcbd.text[i].at(0));
    REQUIRE(seen.size() == 3);
    for (const auto& [blk, treatments] : seen) CHECK(treatments.size() == 4);
    changes = 0;
    for (size_t i = 1; i < rcbd.block.size(); ++i) changes += rcbd.block[i] != rcbd.block[i - 1];
    CHECK(changes == 2);
}

TEST_CASE("Plackett-Burman and definitive screening designs", "[proc_doe][designs]") {
    for (int k = 4; k <= 23; ++k) {
        INFO("PB k=" << k);
        const auto d = make("DOE_SCREENING", {{"design_type", "plackett_burman"}, {"n_factors", k}});
        CHECK(d.x.cols() == k);
        check_orthogonal(d.x);
    }
    for (int k = 4; k <= 16; ++k) {
        INFO("DSD k=" << k);
        const auto d = make("DOE_SCREENING", {{"design_type", "dsd"}, {"n_factors", k}});
        CHECK(d.x.cols() == k);
        check_orthogonal(d.x);
        // Main effects are clear of squares and interactions
        for (Eigen::Index a = 0; a < k; ++a) {
            for (Eigen::Index b = a; b < k; ++b) {
                CHECK((d.x.transpose() * d.x.col(a).cwiseProduct(d.x.col(b))).cwiseAbs().maxCoeff() < 1e-9);
            }
        }
        if (k >= 15) CHECK(d.x.rows() == 33);  // conference matrix of order 16, not 18
    }
}

TEST_CASE("Response surface designs estimate the full quadratic model", "[proc_doe][designs]") {
    for (int k = 2; k <= 10; ++k) {
        INFO("CCD k=" << k);
        const auto d = make("DOE_RSM", {{"design_type", "ccd"}, {"n_factors", k}, {"center_points", 1}});
        const auto m = model_matrix(d.x, true);
        CHECK(rank_of(m) == m.cols());
        // Rotatable: the axial distance is the fourth root of the number of factorial points
        const double nf = static_cast<double>(d.x.rows() - 2 * k - 1);
        CHECK(d.x.maxCoeff() == Approx(std::pow(nf, 0.25)).epsilon(1e-9));
    }
    const std::map<int, int> bbd_edges = {{3, 12}, {4, 24}, {5, 40}, {6, 48}, {7, 56}};
    for (const auto& [k, edges] : bbd_edges) {
        INFO("BBD k=" << k);
        const auto d = make("DOE_RSM", {{"design_type", "bbd"}, {"n_factors", k}, {"center_points", 3}});
        CHECK(d.x.rows() == edges + 3);
        const auto m = model_matrix(d.x, true);
        CHECK(rank_of(m) == m.cols());
    }
}

TEST_CASE("Optimal designs reach the efficiency of a reference exchange search", "[proc_doe][designs]") {
    struct Case { int k, n, levels; const char* model; double reference; };
    for (const auto& c : std::vector<Case>{{5, 16, 3, "2fi", 98.3}, {6, 24, 3, "2fi", 91.7}, {6, 8, 3, "main", 100.0},
                                           {5, 24, 3, "quadratic", 47.8}, {10, 12, 2, "main", 100.0}}) {
        INFO("k=" << c.k << " n=" << c.n << " " << c.model);
        const auto out = run("DOEOPTIMIZE", {{"n_factors", c.k}, {"n_runs", c.n}, {"levels_per_factor", c.levels},
                                             {"model_order", c.model}, {"criterion", "D"}});
        const auto d = design_of(out);
        CHECK(d.x.rows() == c.n);
        const std::string model = c.model;
        const double eff = d_efficiency(model_matrix(d.x, model == "quadratic", model != "main"));
        CHECK(eff > 0.98 * c.reference);
        CHECK(out.scalars.at("d_efficiency") == Approx(eff).epsilon(1e-6));
    }
}

TEST_CASE("The I criterion minimises the average variance over the region", "[proc_doe][designs]") {
    // Moments of x uniform on [-1,1]: E x^2 = 1/3, E x^4 = 1/5
    const auto average_variance = [](const Eigen::MatrixXd& x) {
        const auto m = model_matrix(x, true);  // 1, a, b, ab, a^2, b^2
        Eigen::MatrixXd w = Eigen::MatrixXd::Zero(6, 6);
        w(0, 0) = 1.0;
        w(1, 1) = w(2, 2) = 1.0 / 3.0;
        w(3, 3) = w(4, 5) = w(5, 4) = 1.0 / 9.0;
        w(4, 4) = w(5, 5) = 1.0 / 5.0;
        w(0, 4) = w(4, 0) = w(0, 5) = w(5, 0) = 1.0 / 3.0;
        return ((m.transpose() * m).inverse() * w).trace();
    };
    const auto get = [&](const char* crit) {
        return run("DOEOPTIMIZE", {{"n_factors", 2}, {"n_runs", 10}, {"model_order", "quadratic"}, {"criterion", crit}});
    };
    const auto i_out = get("I");
    const double i_var = average_variance(design_of(i_out).x);
    CHECK(i_var < 0.39);  // an A-optimal design gives 0.386, a D-optimal one 0.444
    CHECK(i_var <= average_variance(design_of(get("D")).x) + 1e-9);
    CHECK(i_out.scalars.at("avg_pred_var") == Approx(i_var).epsilon(1e-6));
}

TEST_CASE("Requested sizes are honoured or refused, never altered", "[proc_doe][designs]") {
    CHECK(make("DOE_MULTILEVEL", {{"levels", "10,10,8"}}).x.rows() == 800);
    const auto big = make("DOE_MULTILEVEL", {{"levels", "20,30"}});
    CHECK(big.x.rows() == 600);
    CHECK(big.x.cols() == 2);
    CHECK(make("DOE_VARCOMP", {{"levels", "15,2,2"}, {"replicates", 1}}).block.size() == 60);
    CHECK_FALSE(try_run("DOE_MULTICAT", {{"levels", "8,8,8,8,8,8"}}).has_value());
    CHECK_FALSE(try_run("DOE_VARCOMP", {{"levels", "12,12,12,12"}}).has_value());
    CHECK_FALSE(try_run("DOE_INNEROUTER", {{"inner_array", "L4"}, {"n_control", 9}}).has_value());
    CHECK_FALSE(try_run("DOE_SCREENING", {{"factor_names", "x,x,y"}, {"n_factors", 3}}).has_value());
    CHECK_FALSE(try_run("DOE_SCREENING", {{"n_factors", 3}, {"low_vals", "10,abc,5"}}).has_value());
    CHECK_FALSE(try_run("DOE_SCREENING", {{"n_factors", 3}, {"low_vals", "10,0,0"}, {"high_vals", "5,1,1"}}).has_value());
}

TEST_CASE("Replicates multiply the runs of every design that offers them", "[proc_doe][designs]") {
    const std::vector<std::pair<std::string, json>> cases = {
        {"DOE_SCREENING", {{"design_type", "plackett_burman"}, {"n_factors", 7}}},
        {"DOE_SCREENING", {{"design_type", "dsd"}, {"n_factors", 6}}},
        {"DOE_RSM", {{"design_type", "ccd"}, {"center_points", 0}}},
        {"DOE_RSM", {{"design_type", "bbd"}, {"center_points", 0}}},
        {"DOE_MULTICAT", {{"levels", "2,3"}}},
        {"DOE_MIXTURE", {{"design_type", "simplex_lattice"}}},
        {"DOEWIZARD", {{"design_type", "screening"}, {"n_factors", 4}}}};
    for (const auto& [id, options] : cases) {
        INFO(id << options.dump());
        json twice = options;
        twice["replicates"] = 2;
        CHECK(design_of(run(id, twice)).block.size() == 2 * design_of(run(id, options)).block.size());
    }
}

TEST_CASE("Staggered nested designs give every stage the same degrees of freedom", "[proc_doe][designs]") {
    // Each top level holds one run per stage, so n = levels * stages
    CHECK(make("DOE_VARCOMP", {{"structure", "staggered"}, {"levels", "6,2,2,2"}, {"replicates", 1}}).block.size() == 24);
    CHECK(make("DOE_VARCOMP", {{"structure", "staggered"}, {"levels", "6,2,2,2,2"}, {"replicates", 1}}).block.size() == 30);
}

TEST_CASE("Mixture designs stay on the simplex and inside their bounds", "[proc_doe][designs]") {
    const auto out = run("DOE_MIXTURE", {{"design_type", "simplex_centroid"}, {"n_factors", 3}, {"lower_bounds", "0.2,0.1,0"}});
    const auto d = design_of(out);
    for (Eigen::Index i = 0; i < d.x.rows(); ++i) CHECK(d.x.row(i).sum() == Approx(1.0));
    CHECK(d.x.col(0).minCoeff() == Approx(0.2));
    CHECK(d.x.col(1).minCoeff() == Approx(0.1));
    CHECK(std::isfinite(out.scalars.at("max_vif")));
    CHECK_FALSE(try_run("DOE_MIXTURE", {{"lower_bounds", "0.5,0.4,0.3"}}).has_value());
    // Process x mixture: 3 blends, 3 binary blends, each with 1, z1, z2, z1*z2 at most
    const auto pm = run("DOEWIZ_PROCESS_AND_MIXTURE_FACTORS", {{"n_components", 3}, {"degree", 2}, {"n_process", 2}});
    CHECK(pm.scalars.at("n_model_terms") > 6.0);
    CHECK(std::isfinite(pm.scalars.at("max_vif")));
}

TEST_CASE("The screening catalogue only lists designs that exist", "[proc_doe][designs]") {
    const auto out = run("SCREENINGSELECT", {{"n_factors", 23}, {"max_runs", 128}});
    const auto it = std::find_if(out.tables.begin(), out.tables.end(), [](const auto& t) { return t.key == "screening_catalog"; });
    REQUIRE(it != out.tables.end());
    for (const auto& row : it->rows) {
        for (const auto& c : row) {
            // 23 factors in at most 128 runs cannot reach resolution V or more
            if (const auto* s = std::get_if<std::string>(&c)) CHECK(s->find("VII") == std::string::npos);
        }
    }
}

TEST_CASE("Declared defaults run cleanly and match what run() uses", "[proc_doe][designs]") {
    const std::set<std::string> need_data = {"DOEFIT", "DOEMULTRESPONSE"};
    for (const auto& meta : registry().list_all()) {
        const std::string& id = meta.id;
        if (need_data.contains(id)) continue;
        INFO(id);
        const auto proc = registry().find(id);
        st::core::JobContext job;
        const auto direct = proc->run(st::model::DataBook{}, ProcedureRequest{}, job);
        const auto res = try_run(id, json::object());
        REQUIRE(direct.has_value());
        REQUIRE(res.has_value());
        CHECK_FALSE(has_warning(*res, "declared"));
        CHECK(res->analysis_summary == direct->analysis_summary);
    }
}

TEST_CASE("Unknown choices are errors", "[proc_doe][designs]") {
    CHECK_FALSE(try_run("DOE_SCREENING", {{"design_type", "bogus"}}).has_value());
    CHECK_FALSE(try_run("DOEWIZARD", {{"design_type", "optimal"}}).has_value());
    CHECK_FALSE(try_run("DOEAUGMENT", {{"augment_type", "bogus"}}).has_value());
}

TEST_CASE("Optimal searches stop when cancelled", "[proc_doe][designs]") {
    ProcedureRequest req;
    st::core::JobContext job;
    job.request_cancel();
    const auto res = st::engine::execute_procedure(*registry().find("DOEOPTIMIZE"), st::model::DataBook{}, req, job);
    REQUIRE_FALSE(res.has_value());
    CHECK(res.error().code == st::core::ErrorCode::Cancelled);
}

TEST_CASE("A model that is too large for the design is reported", "[proc_doe][designs]") {
    const auto out = run("DOE_SCREENING", {{"design_type", "plackett_burman"}, {"n_factors", 11}, {"model_order", "quadratic"}});
    CHECK_FALSE(out.warnings.empty());
}

TEST_CASE("Blocks of the other designs leave the effects estimable", "[proc_doe][designs]") {
    // Rank of the model with block indicators = columns of the model + blocks - 1
    const auto rank_with_blocks = [](const Eigen::MatrixXd& model, const std::vector<int>& block, int n_blocks) {
        Eigen::MatrixXd m = Eigen::MatrixXd::Zero(model.rows(), model.cols() + n_blocks - 1);
        m.leftCols(model.cols()) = model;
        for (Eigen::Index i = 0; i < model.rows(); ++i) {
            if (const int b = block[static_cast<size_t>(i)]; b > 1) m(i, model.cols() + b - 2) = 1.0;
        }
        return rank_of(m);
    };
    for (int k : {4, 5}) {
        INFO("BBD k = " << k);
        const int blocks = k == 4 ? 3 : 2;  // the published blockings of these designs
        const auto d = make("DOE_RSM", {{"design_type", "bbd"}, {"n_factors", k}, {"center_points", 6}, {"blocks", blocks}});
        const auto m = model_matrix(d.x, true);
        CHECK(std::set<int>(d.block.begin(), d.block.end()).size() == static_cast<size_t>(blocks));
        CHECK(rank_with_blocks(m, d.block, blocks) == m.cols() + blocks - 1);
    }
    const auto ml = make("DOE_MULTILEVEL", {{"levels", "3,4"}, {"replicates", 2}, {"blocks", 2}});
    const auto m = model_matrix(ml.x, true);
    CHECK(rank_with_blocks(m, ml.block, 2) == m.cols() + 1);
    // Categorical: every cell occurs equally often in every block
    const auto mc = make("DOE_MULTICAT", {{"levels", "2,3"}, {"replicates", 3}, {"blocks", 3}});
    std::map<std::pair<int, std::vector<std::string>>, int> cells;
    for (size_t i = 0; i < mc.block.size(); ++i) ++cells[{mc.block[i], mc.text[i]}];
    CHECK(cells.size() == 18);
}

TEST_CASE("The G criterion lowers the largest prediction variance", "[proc_doe][designs]") {
    const auto largest = [](const Eigen::MatrixXd& x) {
        const auto m = model_matrix(x, true);
        const Eigen::MatrixXd inv = (m.transpose() * m).inverse();
        double worst = 0.0;
        for (int i = 0; i <= 20; ++i) {
            for (int j = 0; j <= 20; ++j) {
                Eigen::MatrixXd pt(1, 2);
                pt << -1.0 + 0.1 * i, -1.0 + 0.1 * j;
                const Eigen::RowVectorXd f = model_matrix(pt, true).row(0);
                worst = std::max(worst, (f * inv * f.transpose())(0, 0));
            }
        }
        return worst;
    };
    const json base = {{"n_factors", 2}, {"n_runs", 10}, {"model_order", "quadratic"}};
    json g = base, i = base;
    g["criterion"] = "G";
    i["criterion"] = "I";
    const double worst = largest(make("DOEOPTIMIZE", g).x);
    CHECK(worst >= 6.0 / 10.0);  // lower bound p / n
    CHECK(worst <= largest(make("DOEOPTIMIZE", i).x) + 1e-9);
}

TEST_CASE("Staggered nested designs estimate every stage", "[proc_doe][designs]") {
    const auto d = make("DOE_VARCOMP", {{"structure", "staggered"}, {"levels", "6,2,2,2"}, {"replicates", 1}});
    // Number of different units down to each stage: 6 levels with 1, 2, 3, 4 branches
    for (size_t stage = 1; stage <= 4; ++stage) {
        std::set<std::vector<std::string>> units;
        for (Eigen::Index r = 0; r < d.x.rows(); ++r) {
            std::vector<std::string> key;
            for (size_t j = 0; j < stage; ++j) {
                const auto& txt = d.text[static_cast<size_t>(r)];
                key.push_back(txt.empty() ? std::to_string(d.x(r, static_cast<Eigen::Index>(j))) : txt.at(j));
            }
            units.insert(key);
        }
        CHECK(units.size() == 6 * stage);
    }
}
