// DOEFIT, DOEMULTRESPONSE and DOEAUGMENT on data sheets, with independently derived values.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "st/core/job.hpp"
#include "st/engine/registry.hpp"
#include "st/model/datasheet.hpp"
#include "st/proc/doe.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <vector>

using Catch::Approx;
using st::engine::CellValue;
using st::engine::ProcedureOutput;
using st::engine::ProcedureRequest;
using st::model::Column;
using st::model::DataBook;
using nlohmann::json;

namespace {

st::core::Result<ProcedureOutput> try_run(const std::string& id, const DataBook& db, std::map<std::string, std::string> inputs,
                                          const json& options = json::object()) {
    static const auto reg = [] {
        st::engine::ProcedureRegistry r;
        st::proc::register_doe_procedures(r);
        return r;
    }();
    ProcedureRequest req;
    for (auto& [k, v] : inputs) req.inputs[k] = v;
    req.options = options;
    st::core::JobContext job;
    const auto proc = reg.find(id);
    REQUIRE(proc != nullptr);
    return st::engine::execute_procedure(*proc, db, req, job);
}

ProcedureOutput run(const std::string& id, const DataBook& db, std::map<std::string, std::string> inputs,
                    const json& options = json::object()) {
    auto res = try_run(id, db, std::move(inputs), options);
    INFO(id << ": " << (res ? std::string("ok") : res.error().message));
    REQUIRE(res.has_value());
    return std::move(*res);
}

DataBook book(const std::vector<std::pair<std::string, std::vector<double>>>& cols) {
    DataBook db;
    for (const auto& [name, v] : cols) db.active_sheet().add_column(Column::make_numeric(name, v));
    return db;
}

const st::engine::TableOutput& table(const ProcedureOutput& out, const std::string& key) {
    const auto it = std::find_if(out.tables.begin(), out.tables.end(), [&](const auto& t) { return t.key == key; });
    REQUIRE(it != out.tables.end());
    return *it;
}

const std::vector<CellValue>* find_row(const st::engine::TableOutput& t, const std::string& name) {
    for (const auto& r : t.rows) {
        if (std::get<std::string>(r[0]) == name) return &r;
    }
    return nullptr;
}

const std::vector<CellValue>& row(const st::engine::TableOutput& t, const std::string& name) {
    INFO(t.key << " row " << name);
    const auto* r = find_row(t, name);
    REQUIRE(r != nullptr);
    return *r;
}

double num(const CellValue& c) {
    if (const auto* v = std::get_if<double>(&c)) return *v;
    if (const auto* i = std::get_if<int64_t>(&c)) return static_cast<double>(*i);
    return std::nan("");
}

const double kNaN = std::nan("");
// 2^3 in standard order
const std::vector<double> kA = {-1, 1, -1, 1, -1, 1, -1, 1};
const std::vector<double> kB = {-1, -1, 1, 1, -1, -1, 1, 1};
const std::vector<double> kC = {-1, -1, -1, -1, 1, 1, 1, 1};

}  // namespace

TEST_CASE("DOEFIT reproduces the chemical reactor example", "[proc_doe][doefit]") {
    // 2^(5-1) with 3 centre points; reference: ordinary least squares in statsmodels
    const auto db = book({
        {"feed", {12.5, 10, 15, 10, 15, 10, 15, 10, 15, 12.5, 10, 15, 10, 15, 10, 15, 10, 15, 12.5}},
        {"cat", {1.5, 1, 1, 2, 2, 1, 1, 2, 2, 1.5, 1, 1, 2, 2, 1, 1, 2, 2, 1.5}},
        {"agi", {110, 100, 100, 100, 100, 120, 120, 120, 120, 110, 100, 100, 100, 100, 120, 120, 120, 120, 110}},
        {"temp", {160, 140, 140, 140, 140, 140, 140, 140, 140, 160, 180, 180, 180, 180, 180, 180, 180, 180, 160}},
        {"conc", {4.5, 6, 3, 3, 6, 3, 6, 6, 3, 4.5, 3, 6, 6, 3, 6, 3, 3, 6, 4.5}},
        {"y", {65, 56, 53, 63, 65, 53, 55, 67, 61, 67, 69, 45, 78, 93, 49, 60, 95, 82, 63}}});
    const auto out = run("DOEFIT", db, {{"Y", "y"}, {"Factors", "feed,cat,agi,temp,conc"}});
    const std::vector<double> ref = {65.2105, -1, 10.25, 0, 6.125, -3.125, .75, .25, -.375, .625, .75, 5.375, .625, .125, 1.125, -4.75};
    const auto& coef = table(out, "coefficients");
    REQUIRE(coef.rows.size() == ref.size());
    for (size_t i = 0; i < ref.size(); ++i) CHECK(num(coef.rows[i][2]) == Approx(ref[i]).margin(1e-4));
    CHECK(out.scalars.at("mse") == Approx(2.7193).epsilon(1e-4));
    CHECK(out.scalars.at("r_squared") == Approx(0.99756).epsilon(1e-4));
    CHECK(out.scalars.at("df_error") == 3.0);
    CHECK(out.scalars.at("df_pure_error") == 2.0);
}

TEST_CASE("DOEFIT drops aliased terms and says so", "[proc_doe][doefit]") {
    // 2^(4-1) with D = ABC, twice; y = 10 + 3A + 2B + 4AB and a replicate difference of 2*0.5
    std::vector<double> a, b, c, d, y;
    for (int r = 0; r < 2; ++r) {
        for (size_t i = 0; i < 8; ++i) {
            a.push_back(kA[i]);
            b.push_back(kB[i]);
            c.push_back(kC[i]);
            d.push_back(kA[i] * kB[i] * kC[i]);
            y.push_back(10 + 3 * kA[i] + 2 * kB[i] + 4 * kA[i] * kB[i] + (r == 0 ? 0.5 : -0.5));
        }
    }
    const auto out = run("DOEFIT", book({{"A", a}, {"B", b}, {"C", c}, {"D", d}, {"y", y}}), {{"Y", "y"}, {"Factors", "A,B,C,D"}});
    const auto& coef = table(out, "coefficients");
    CHECK(num(row(coef, "A")[2]) == Approx(3.0));
    CHECK(num(row(coef, "B")[2]) == Approx(2.0));
    CHECK(num(row(coef, "A*B")[2]) == Approx(4.0));  // not split over AB and CD
    CHECK(find_row(coef, "C*D") == nullptr);
    CHECK(out.scalars.at("n_aliased") == 3.0);
    CHECK(out.scalars.at("df_error") == 8.0);
    CHECK(out.scalars.at("df_pure_error") == 8.0);
    CHECK(out.scalars.at("mse") == Approx(16 * 0.25 / 8.0));
    CHECK_FALSE(out.warnings.empty());
    CHECK(find_row(table(out, "alias_structure"), "C*D") != nullptr);
}

TEST_CASE("DOEFIT reports effects of saturated and exact fits", "[proc_doe][doefit]") {
    // 2^2, y = 1 2 3 7: effect coefficients 5/4, 7/4, 3/4 so SS = 4 b^2 = 6.25, 12.25, 2.25
    const auto sat = run("DOEFIT", book({{"A", {-1, 1, -1, 1}}, {"B", {-1, -1, 1, 1}}, {"y", {1, 2, 3, 7}}}), {{"Y", "y"}, {"Factors", "A,B"}});
    const auto& an = table(sat, "anova");
    CHECK(num(row(an, "A")[1]) == Approx(6.25));
    CHECK(num(row(an, "B")[1]) == Approx(12.25));
    CHECK(num(row(an, "A*B")[1]) == Approx(2.25));
    CHECK(num(row(an, "Model")[1]) == Approx(20.75));
    CHECK(std::isnan(num(row(an, "A")[5])));
    CHECK(std::isnan(num(row(table(sat, "coefficients"), "A")[3])));

    std::vector<double> y;
    for (double v : kA) y.push_back(10 + 3 * v);
    const auto exact = run("DOEFIT", book({{"A", kA}, {"B", kB}, {"y", y}}), {{"Y", "y"}, {"Factors", "A,B"}}, {{"model_order", "main"}});
    CHECK(num(row(table(exact, "coefficients"), "A")[5]) == 0.0);
    CHECK(num(row(table(exact, "coefficients"), "A")[2]) == Approx(3.0));
    CHECK(std::isnan(num(row(table(exact, "coefficients"), "B")[5])));  // 0/0 is not a test
}

TEST_CASE("DOEFIT pools a categorical factor and removes blocks", "[proc_doe][doefit]") {
    // One-way layout: group means 2, 5, 11 (n = 3 each, within SS = 2 per group)
    DataBook db;
    std::vector<std::string> g;
    std::vector<double> y;
    for (const auto& [name, mean] : std::vector<std::pair<std::string, double>>{{"a", 2}, {"b", 5}, {"c", 11}}) {
        for (double e : {-1.0, 0.0, 1.0}) {
            g.push_back(name);
            y.push_back(mean + e);
        }
    }
    db.active_sheet().add_column(Column::make_text("g", g));
    db.active_sheet().add_column(Column::make_numeric("y", y));
    const auto out = run("DOEFIT", db, {{"Y", "y"}, {"Factors", "g"}}, {{"model_order", "main"}});
    const auto& r = row(table(out, "anova"), "g");
    CHECK(num(r[1]) == Approx(3 * (16.0 + 1.0 + 25.0)));  // grand mean 6
    CHECK(num(r[2]) == 2.0);
    CHECK(num(r[4]) == Approx(63.0));

    // 2^2 in two blocks that differ by 10: the shift must not end up in the error
    const std::vector<double> a = {-1, 1, -1, 1, -1, 1, -1, 1}, b = {-1, -1, 1, 1, -1, -1, 1, 1}, blk = {1, 1, 1, 1, 2, 2, 2, 2};
    std::vector<double> yb;
    for (size_t i = 0; i < 8; ++i) yb.push_back(2 * a[i] + b[i] + 10 * blk[i] + ((i == 0 || i == 7) ? 0.4 : 0.0));
    const auto db2 = book({{"A", a}, {"B", b}, {"blk", blk}, {"y", yb}});
    const auto with = run("DOEFIT", db2, {{"Y", "y"}, {"Factors", "A,B"}, {"Block", "blk"}}, {{"model_order", "main"}});
    const auto without = run("DOEFIT", db2, {{"Y", "y"}, {"Factors", "A,B"}}, {{"model_order", "main"}});
    CHECK(with.scalars.at("mse") < 0.1);
    CHECK(without.scalars.at("mse") > 10.0);
}

TEST_CASE("DOEFIT saves columns aligned with the source sheet", "[proc_doe][doefit]") {
    auto y = std::vector<double>{1, 5, kNaN, 9, 3, 8, 1, 4};
    const auto out = run("DOEFIT", book({{"A", kA}, {"B", kB}, {"y", y}}), {{"Y", "y"}, {"Factors", "A,B"}}, {{"model_order", "main"}});
    REQUIRE_FALSE(out.saveable_columns.empty());
    for (const auto& sc : out.saveable_columns) {
        INFO(sc.key);
        REQUIRE(sc.column.size() == 8);
        CHECK(std::isnan(sc.column.as_double(2)));
        CHECK(std::isfinite(sc.column.as_double(3)));
    }
}

TEST_CASE("Response goals are positional and validated", "[proc_doe][multresponse]") {
    std::vector<double> y1, y2;
    for (size_t i = 0; i < 8; ++i) {
        y1.push_back(10 + 2 * kA[i] + 0.01 * kC[i]);
        y2.push_back(20 + 5 * kB[i] - 0.01 * kC[i]);
    }
    const auto db = book({{"A", kA}, {"B", kB}, {"C", kC}, {"y1", y1}, {"y2", y2}});
    const std::map<std::string, std::string> in = {{"Y", "y1,y2"}, {"Factors", "A,B"}};
    // y1 as large as possible (A = 1), y2 on its target 20 (B = 0)
    const auto out = run("DOEMULTRESPONSE", db, in, {{"goal", "maximize,target"}, {"low", ",15"}, {"target", ",20"}, {"high", ",25"}, {"model_order", "main"}});
    const auto& sol = table(out, "optimal_solution");
    CHECK(num(row(sol, "A")[2]) == Approx(1.0).margin(0.05));
    CHECK(num(row(sol, "B")[2]) == Approx(0.0).margin(0.05));
    CHECK(num(row(sol, "y2")[3]) == Approx(20.0).margin(0.3));

    CHECK_FALSE(try_run("DOEMULTRESPONSE", db, in, {{"goal", "biggest"}}).has_value());
    CHECK_FALSE(try_run("DOEMULTRESPONSE", db, in, {{"goal", "maximize"}, {"low", "20,"}, {"high", "10,"}}).has_value());
    CHECK_FALSE(try_run("DOEMULTRESPONSE", db, in, {{"goal", "target"}, {"low", "5,15"}, {"target", "50,20"}, {"high", "12,25"}}).has_value());
}

TEST_CASE("Response optimisation picks a level of a text factor", "[proc_doe][multresponse]") {
    DataBook db;
    db.active_sheet().add_column(Column::make_text("g", {"x", "y", "z", "x", "y", "z"}));
    db.active_sheet().add_column(Column::make_numeric("r", {0.9, 8.9, 1.9, 1.1, 9.1, 2.1}));
    const auto out = run("DOEMULTRESPONSE", db, {{"Y", "r"}, {"Factors", "g"}}, {{"goal", "maximize"}, {"model_order", "main"}});
    const auto& sol = table(out, "optimal_solution");
    CHECK(std::get<std::string>(row(sol, "g")[3]) == "y");
    CHECK(num(row(sol, "r")[3]) == Approx(9.0));
}

namespace {
// Factor cells of the design table as text, sorted, for set comparisons
std::vector<std::string> run_keys(const ProcedureOutput& out, size_t first_row, size_t n_factors) {
    std::vector<std::string> keys;
    const auto& t = table(out, "design_runs");
    for (size_t i = first_row; i < t.rows.size(); ++i) {
        std::string k;
        for (size_t j = 0; j < n_factors; ++j) {
            const auto& c = t.rows[i][4 + j];
            k += (std::holds_alternative<std::string>(c) ? std::get<std::string>(c) : std::to_string(static_cast<int>(std::lround(num(c))))) + "|";
        }
        keys.push_back(k);
    }
    std::sort(keys.begin(), keys.end());
    return keys;
}
}  // namespace

TEST_CASE("Foldover adds the mirror runs", "[proc_doe][augment]") {
    // 2^(3-1), C = AB
    const std::vector<double> a = {-1, 1, -1, 1}, b = {-1, -1, 1, 1}, c = {1, -1, -1, 1};
    const auto db = book({{"A", a}, {"B", b}, {"C", c}});
    const auto full = run("DOEAUGMENT", db, {{"Factors", "A,B,C"}}, {{"augment_type", "foldover"}});
    auto keys = run_keys(full, 0, 3);
    CHECK(std::unique(keys.begin(), keys.end()) == keys.end());
    CHECK(keys.size() == 8);
    // Switching the signs of A only: C = -AB in the new half
    const auto one = run("DOEAUGMENT", db, {{"Factors", "A,B,C"}}, {{"augment_type", "single_factor_foldover"}, {"foldover_factor", 0}});
    CHECK(run_keys(one, 4, 3) == std::vector<std::string>{"-1|-1|-1|", "-1|1|1|", "1|-1|1|", "1|1|-1|"});

    DataBook txt;
    txt.active_sheet().add_column(Column::make_text("a", {"lo", "hi", "lo", "hi"}));
    txt.active_sheet().add_column(Column::make_text("b", {"p", "p", "q", "q"}));
    txt.active_sheet().add_column(Column::make_text("c", {"v", "u", "u", "v"}));
    auto tk = run_keys(run("DOEAUGMENT", txt, {{"Factors", "a,b,c"}}, {{"augment_type", "foldover"}}), 0, 3);
    CHECK(std::unique(tk.begin(), tk.end()) == tk.end());
    CHECK(tk.size() == 8);
}

TEST_CASE("Rotatable axial points use the number of factorial points", "[proc_doe][augment]") {
    std::vector<std::vector<double>> f(5);
    for (int i = 0; i < 16; ++i) {
        double e = 1.0;
        for (int j = 0; j < 4; ++j) {
            const double v = (i >> j) & 1 ? 1.0 : -1.0;
            f[static_cast<size_t>(j)].push_back(v);
            e *= v;
        }
        f[4].push_back(e);
    }
    for (auto& v : f) v.insert(v.end(), 3, 0.0);
    const auto out = run("DOEAUGMENT", book({{"A", f[0]}, {"B", f[1]}, {"C", f[2]}, {"D", f[3]}, {"E", f[4]}}), {{"Factors", "A,B,C,D,E"}},
                         {{"augment_type", "axial"}, {"alpha_type", "rotatable"}});
    double largest = 0.0;
    for (const auto& r : table(out, "design_runs").rows) largest = std::max(largest, num(r[4]));
    CHECK(largest == Approx(2.0));  // 16^(1/4), centre runs not counted
}
