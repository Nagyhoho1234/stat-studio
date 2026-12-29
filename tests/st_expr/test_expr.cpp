#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "st/core/types.hpp"
#include "st/expr/evaluator.hpp"
#include "st/model/datasheet.hpp"

#include <cmath>
#include <limits>
#include <numbers>
#include <string>
#include <vector>

using Catch::Approx;
using st::expr::evaluate_expression;
using st::expr::evaluate_select;
using st::expr::list_builtin_operators;

namespace {

st::model::DataBook make_sample_databook() {
    st::model::DataBook db;
    auto& a = db.sheet(0);
    a.add_column(st::model::Column::make_numeric("weight", {2705.0, 3560.0, 3375.0, 3405.0, 3640.0}));
    a.add_column(st::model::Column::make_numeric("horsepower", {140.0, 200.0, 172.0, 172.0, 208.0}));
    a.add_column(st::model::Column::make_text("make", {"Acura", "Acura", "Audi", "Audi", "BMW"}));

    const double nan = std::numeric_limits<double>::quiet_NaN();
    a.add_column(st::model::Column::make_numeric("miss", {1.0, nan, 4.0, st::core::kNoDataValue, 10.0}));

    auto& b = db.sheet(1);
    b.add_column(st::model::Column::make_numeric("temp", {10.0, 20.0, 30.0, 40.0, 50.0}));
    b.add_column(st::model::Column::make_numeric("short_col", {1.0, 2.0, 3.0}));
    return db;
}

}  // namespace

TEST_CASE("st_expr literals, precedence, and algebraic operators", "[expr]") {
    const auto db = make_sample_databook();

    auto r1 = evaluate_expression(db, "2 + 3 * 4");
    REQUIRE(r1.has_value());
    REQUIRE(r1->is_scalar);
    REQUIRE(r1->scalar_value == Approx(14.0));

    auto r2 = evaluate_expression(db, "(2 + 3) * 4");
    REQUIRE(r2.has_value());
    REQUIRE(r2->scalar_value == Approx(20.0));

    auto r3 = evaluate_expression(db, "-2^2");
    REQUIRE(r3.has_value());
    REQUIRE(r3->scalar_value == Approx(-4.0));

    auto r4 = evaluate_expression(db, "(-2)^2");
    REQUIRE(r4.has_value());
    REQUIRE(r4->scalar_value == Approx(4.0));

    auto r5 = evaluate_expression(db, "2^3^2");
    REQUIRE(r5.has_value());
    REQUIRE(r5->scalar_value == Approx(512.0));

    auto r6 = evaluate_expression(db, "2^-3");
    REQUIRE(r6.has_value());
    REQUIRE(r6->scalar_value == Approx(0.125));

    auto r7 = evaluate_expression(db, "1.4e6 + 2.5E3");
    REQUIRE(r7.has_value());
    REQUIRE(r7->scalar_value == Approx(1402500.0));

    auto r8 = evaluate_expression(db, "100 + 10 * horsepower / weight");
    REQUIRE(r8.has_value());
    REQUIRE_FALSE(r8->is_scalar);
    REQUIRE(r8->size() == 5);
    REQUIRE(r8->column.numeric[0] == Approx(100.0 + 10.0 * 140.0 / 2705.0));
    REQUIRE(r8->column.numeric[4] == Approx(100.0 + 10.0 * 208.0 / 3640.0));

    auto r9 = evaluate_expression(db, "+42", 4);
    REQUIRE(r9.has_value());
    REQUIRE(r9->is_scalar);
    REQUIRE(r9->scalar_value == Approx(42.0));
    REQUIRE(r9->size() == 4);
    REQUIRE(r9->column.numeric[3] == Approx(42.0));
}

TEST_CASE("st_expr case-insensitive column lookup and qualified sheet refs", "[expr]") {
    const auto db = make_sample_databook();

    auto r1 = evaluate_expression(db, "WEIGHT + a.HoRsEpOwEr");
    REQUIRE(r1.has_value());
    REQUIRE(r1->size() == 5);
    REQUIRE(r1->column.numeric[0] == Approx(2845.0));

    auto r2 = evaluate_expression(db, "B.temp + weight");
    REQUIRE(r2.has_value());
    REQUIRE(r2->size() == 5);
    REQUIRE(r2->column.numeric[0] == Approx(2715.0));
    REQUIRE(r2->column.numeric[4] == Approx(3690.0));

    auto r3 = evaluate_expression(db, "b.TEMP / 10");
    REQUIRE(r3.has_value());
    REQUIRE(r3->column.numeric[2] == Approx(3.0));
}

TEST_CASE("st_expr strings and boolean comparisons", "[expr]") {
    const auto db = make_sample_databook();

    auto rs = evaluate_expression(db, "make = \"Audi\"");
    REQUIRE(rs.has_value());
    REQUIRE(rs->column.numeric == std::vector<double>{0.0, 0.0, 1.0, 1.0, 0.0});

    // Case-sensitive string comparison
    auto rs_ci = evaluate_expression(db, "make = \"audi\"");
    REQUIRE(rs_ci.has_value());
    REQUIRE(rs_ci->column.numeric == std::vector<double>{0.0, 0.0, 0.0, 0.0, 0.0});

    auto rs_neq = evaluate_expression(db, "make <> \"Acura\"");
    REQUIRE(rs_neq.has_value());
    REQUIRE(rs_neq->column.numeric == std::vector<double>{0.0, 0.0, 1.0, 1.0, 1.0});

    auto rs_and = evaluate_expression(db, "weight < 3500 & horsepower < 150");
    REQUIRE(rs_and.has_value());
    REQUIRE(rs_and->column.numeric == std::vector<double>{1.0, 0.0, 0.0, 0.0, 0.0});

    auto rs_or = evaluate_expression(db, "weight < 3500 | horsepower > 200");
    REQUIRE(rs_or.has_value());
    REQUIRE(rs_or->column.numeric == std::vector<double>{1.0, 0.0, 1.0, 1.0, 1.0});

    auto rs_le = evaluate_expression(db, "horsepower <= 172");
    REQUIRE(rs_le.has_value());
    REQUIRE(rs_le->column.numeric == std::vector<double>{1.0, 0.0, 1.0, 1.0, 0.0});

    auto rs_ge = evaluate_expression(db, "horsepower >= 200");
    REQUIRE(rs_ge.has_value());
    REQUIRE(rs_ge->column.numeric == std::vector<double>{0.0, 1.0, 0.0, 0.0, 1.0});
}

TEST_CASE("st_expr select expressions and select-only helpers", "[expr]") {
    const auto db = make_sample_databook();

    auto all_sel = evaluate_select(db, "   ", 5);
    REQUIRE(all_sel.has_value());
    REQUIRE(*all_sel == std::vector<bool>{true, true, true, true, true});

    auto first = evaluate_select(db, "FIRST(2)", 5);
    REQUIRE(first.has_value());
    REQUIRE(*first == std::vector<bool>{true, true, false, false, false});

    auto last = evaluate_select(db, "LAST(2)", 5);
    REQUIRE(last.has_value());
    REQUIRE(*last == std::vector<bool>{false, false, false, true, true});

    auto rows = evaluate_select(db, "ROWS(2, 4)", 5);
    REQUIRE(rows.has_value());
    REQUIRE(*rows == std::vector<bool>{false, true, true, true, false});

    auto rnd = evaluate_select(db, "RANDOM(3)", 5);
    REQUIRE(rnd.has_value());
    REQUIRE(rnd->size() == 5);
    std::size_t true_count = 0;
    for (bool b : *rnd) {
        if (b) ++true_count;
    }
    REQUIRE(true_count == 3);

    auto combo = evaluate_select(db, "ROWS(1, 3) & make = \"Audi\"", 5);
    REQUIRE(combo.has_value());
    REQUIRE(*combo == std::vector<bool>{false, false, true, false, false});

    // Missing values become false in select
    auto miss_sel = evaluate_select(db, "miss > 2", 5);
    REQUIRE(miss_sel.has_value());
    REQUIRE(*miss_sel == std::vector<bool>{false, false, true, false, true});

    // Select-only helpers rejected in evaluate_expression
    REQUIRE_FALSE(evaluate_expression(db, "FIRST(2)").has_value());
    REQUIRE_FALSE(evaluate_expression(db, "LAST(2)").has_value());
    REQUIRE_FALSE(evaluate_expression(db, "RANDOM(2)").has_value());
    REQUIRE_FALSE(evaluate_expression(db, "ROWS(1, 3)").has_value());
}

TEST_CASE("st_expr math, trig, rounding, and distribution functions", "[expr]") {
    const auto db = make_sample_databook();

    REQUIRE(evaluate_expression(db, "ABS(-5.5)")->scalar_value == Approx(5.5));
    REQUIRE(evaluate_expression(db, "SQRT(16)")->scalar_value == Approx(4.0));
    REQUIRE(evaluate_expression(db, "LOG(EXP(2.5))")->scalar_value == Approx(2.5));
    REQUIRE(evaluate_expression(db, "LN(EXP(3))")->scalar_value == Approx(3.0));
    REQUIRE(evaluate_expression(db, "LOG10(1000)")->scalar_value == Approx(3.0));
    REQUIRE(evaluate_expression(db, "PI()")->scalar_value == Approx(std::numbers::pi));
    REQUIRE(evaluate_expression(db, "PI")->scalar_value == Approx(std::numbers::pi));
    // The operator documentation measures the plain names in degrees, the R names in radians.
    REQUIRE(evaluate_expression(db, "SINR(PI()/2)")->scalar_value == Approx(1.0));
    REQUIRE(evaluate_expression(db, "ATANR(1)")->scalar_value == Approx(std::numbers::pi / 4.0));
    REQUIRE(evaluate_expression(db, "SIN(90)")->scalar_value == Approx(1.0));
    REQUIRE(evaluate_expression(db, "COS(0)")->scalar_value == Approx(1.0));
    REQUIRE(evaluate_expression(db, "TAN(45)")->scalar_value == Approx(1.0));
    REQUIRE(evaluate_expression(db, "ASIN(1)")->scalar_value == Approx(90.0));
    REQUIRE(evaluate_expression(db, "ACOS(1)")->scalar_value == Approx(0.0));
    REQUIRE(evaluate_expression(db, "ATAN(1)")->scalar_value == Approx(45.0));
    REQUIRE(evaluate_expression(db, "SINH(0)")->scalar_value == Approx(0.0));
    REQUIRE(evaluate_expression(db, "COSH(0)")->scalar_value == Approx(1.0));
    REQUIRE(evaluate_expression(db, "TANH(0)")->scalar_value == Approx(0.0));
    REQUIRE(evaluate_expression(db, "ROUND(3.567)")->scalar_value == Approx(4.0));
    REQUIRE(evaluate_expression(db, "ROUND(3.567, 2)")->scalar_value == Approx(3.57));
    REQUIRE(evaluate_expression(db, "FLOOR(3.9)")->scalar_value == Approx(3.0));
    REQUIRE(evaluate_expression(db, "CEIL(3.1)")->scalar_value == Approx(4.0));
    REQUIRE(evaluate_expression(db, "INT(-3.9)")->scalar_value == Approx(-3.0));
    REQUIRE(evaluate_expression(db, "MOD(7.5, 2)")->scalar_value == Approx(1.5));
    REQUIRE(evaluate_expression(db, "POW(3, 4)")->scalar_value == Approx(81.0));
    REQUIRE(evaluate_expression(db, "SIGN(-10)")->scalar_value == Approx(-1.0));
    REQUIRE(evaluate_expression(db, "SIGN(0)")->scalar_value == Approx(0.0));
    REQUIRE(evaluate_expression(db, "SIGN(10)")->scalar_value == Approx(1.0));

    REQUIRE(evaluate_expression(db, "NORMAL(0)")->scalar_value == Approx(0.5));
    REQUIRE(evaluate_expression(db, "NORMAL(2, 0, 1)")->scalar_value == Approx(0.977249868).epsilon(1e-6));
    REQUIRE(evaluate_expression(db, "UNIFORM(0.25)")->scalar_value == Approx(0.25));
    REQUIRE(evaluate_expression(db, "UNIFORM(5, 0, 20)")->scalar_value == Approx(0.25));
    REQUIRE(evaluate_expression(db, "UNIFORM(-1, 0, 1)")->scalar_value == Approx(0.0));
    REQUIRE(evaluate_expression(db, "UNIFORM(2, 0, 1)")->scalar_value == Approx(1.0));
}

TEST_CASE("st_expr statistical summaries, sequential ops, and IF", "[expr]") {
    st::model::DataBook db;
    db.sheet(0).add_column(st::model::Column::make_numeric("x", {1.0, 2.0, 4.0}));
    db.sheet(0).add_column(st::model::Column::make_numeric("r", {8.0, 4.0, 9.0, 4.0, 2.0}));
    db.sheet(0).add_column(st::model::Column::make_numeric("s", {1.0, 2.0, 4.0, 6.0, 10.0}));
    db.sheet(0).add_column(st::model::Column::make_numeric("m", {1.0, std::numeric_limits<double>::quiet_NaN(), 3.0}));

    REQUIRE(evaluate_expression(db, "MIN(x)")->scalar_value == Approx(1.0));
    REQUIRE(evaluate_expression(db, "MAX(x)")->scalar_value == Approx(4.0));
    REQUIRE(evaluate_expression(db, "MIN(3, 1, 2)")->scalar_value == Approx(1.0));
    REQUIRE(evaluate_expression(db, "MAX(3, 1, 2)")->scalar_value == Approx(3.0));
    REQUIRE(evaluate_expression(db, "SUM(x)")->scalar_value == Approx(7.0));
    REQUIRE(evaluate_expression(db, "AVG(x)")->scalar_value == Approx(7.0 / 3.0));
    REQUIRE(evaluate_expression(db, "MEAN(x)")->scalar_value == Approx(7.0 / 3.0));
    REQUIRE(evaluate_expression(db, "MEDIAN(x)")->scalar_value == Approx(2.0));
    REQUIRE(evaluate_expression(db, "VAR(x)")->scalar_value == Approx(7.0 / 3.0));
    REQUIRE(evaluate_expression(db, "SD(x)")->scalar_value == Approx(std::sqrt(7.0 / 3.0)));
    REQUIRE(evaluate_expression(db, "COUNT(m)")->scalar_value == Approx(2.0));

    auto seq = evaluate_expression(db, "COUNT(1, 5, 2)");
    REQUIRE(seq.has_value());
    REQUIRE(seq->column.numeric == std::vector<double>{1.0, 3.0, 5.0});

    auto stdz = evaluate_expression(db, "STANDARDIZE(x)");
    REQUIRE(stdz.has_value());
    REQUIRE(stdz->column.numeric[0] == Approx(-0.8728715609).epsilon(1e-6));
    REQUIRE(stdz->column.numeric[1] == Approx(-0.2182178902).epsilon(1e-6));
    REQUIRE(stdz->column.numeric[2] == Approx(1.0910894512).epsilon(1e-6));

    auto rnk = evaluate_expression(db, "RANK(r)");
    REQUIRE(rnk.has_value());
    REQUIRE(rnk->column.numeric == std::vector<double>{4.0, 2.5, 5.0, 2.5, 1.0});

    auto diff1 = evaluate_expression(db, "DIFF(s)");
    REQUIRE(diff1.has_value());
    REQUIRE(std::isnan(diff1->column.numeric[0]));
    REQUIRE(diff1->column.numeric[1] == Approx(1.0));
    REQUIRE(diff1->column.numeric[2] == Approx(2.0));
    REQUIRE(diff1->column.numeric[3] == Approx(2.0));
    REQUIRE(diff1->column.numeric[4] == Approx(4.0));

    auto lag2 = evaluate_expression(db, "LAG(s, 2)");
    REQUIRE(lag2.has_value());
    REQUIRE(std::isnan(lag2->column.numeric[0]));
    REQUIRE(std::isnan(lag2->column.numeric[1]));
    REQUIRE(lag2->column.numeric[2] == Approx(1.0));
    REQUIRE(lag2->column.numeric[3] == Approx(2.0));
    REQUIRE(lag2->column.numeric[4] == Approx(4.0));

    auto lead1 = evaluate_expression(db, "LEAD(s, 1)");
    REQUIRE(lead1.has_value());
    REQUIRE(lead1->column.numeric[0] == Approx(2.0));
    REQUIRE(lead1->column.numeric[3] == Approx(10.0));
    REQUIRE(std::isnan(lead1->column.numeric[4]));

    auto cs = evaluate_expression(db, "CUMSUM(x)");
    REQUIRE(cs.has_value());
    REQUIRE(cs->column.numeric == std::vector<double>{1.0, 3.0, 7.0});

    auto if_num = evaluate_expression(db, "IF(x >= 2, x * 10, -1)");
    REQUIRE(if_num.has_value());
    REQUIRE(if_num->column.numeric == std::vector<double>{-1.0, 20.0, 40.0});

    auto if_txt = evaluate_expression(db, "IF(x >= 2, \"high\", \"low\")");
    REQUIRE(if_txt.has_value());
    REQUIRE(if_txt->is_text());
    REQUIRE(if_txt->column.text == std::vector<std::string>{"low", "high", "high"});

    auto if_miss = evaluate_expression(db, "IF(m > 0, 1, 0)");
    REQUIRE(if_miss.has_value());
    REQUIRE(if_miss->column.numeric[0] == Approx(1.0));
    REQUIRE(std::isnan(if_miss->column.numeric[1]));
    REQUIRE(if_miss->column.numeric[2] == Approx(1.0));
}

TEST_CASE("st_expr missing value propagation and error handling", "[expr]") {
    const auto db = make_sample_databook();

    auto m_add = evaluate_expression(db, "miss + 10");
    REQUIRE(m_add.has_value());
    REQUIRE(m_add->column.numeric[0] == Approx(11.0));
    REQUIRE(std::isnan(m_add->column.numeric[1]));
    REQUIRE(m_add->column.numeric[2] == Approx(14.0));
    REQUIRE(std::isnan(m_add->column.numeric[3]));
    REQUIRE(m_add->column.numeric[4] == Approx(20.0));

    auto div0 = evaluate_expression(db, "1 / 0");
    REQUIRE(div0.has_value());
    REQUIRE(std::isnan(div0->scalar_value));

    auto neg_sqrt = evaluate_expression(db, "SQRT(-4)");
    REQUIRE(neg_sqrt.has_value());
    REQUIRE(std::isnan(neg_sqrt->scalar_value));

    // Kleene three-valued logic
    auto kl = evaluate_expression(db, "(miss > 0) | (weight < 3600)");
    REQUIRE(kl.has_value());
    REQUIRE(kl->column.numeric[1] == Approx(1.0));  // NaN | 1 == 1
    REQUIRE(kl->column.numeric[3] == Approx(1.0));  // NaN | 1 == 1
    auto kl_miss = evaluate_expression(db, "(miss > 0) | (weight > 4000)");
    REQUIRE(kl_miss.has_value());
    REQUIRE(std::isnan(kl_miss->column.numeric[1])); // NaN | 0 == NaN
    REQUIRE(std::isnan(kl_miss->column.numeric[3])); // NaN | 0 == NaN
    auto kl2 = evaluate_expression(db, "(miss > 0) & (weight > 4000)");
    REQUIRE(kl2.has_value());
    REQUIRE(kl2->column.numeric[1] == Approx(0.0));  // NaN & 0 == 0
    REQUIRE(kl2->column.numeric[3] == Approx(0.0));  // NaN & 0 == 0
    auto kl3 = evaluate_expression(db, "(miss > 0) & (weight < 3600)");
    REQUIRE(kl3.has_value());
    REQUIRE(std::isnan(kl3->column.numeric[1]));     // NaN & 1 == NaN

    // Error cases
    REQUIRE_FALSE(evaluate_expression(db, "").has_value());
    REQUIRE_FALSE(evaluate_expression(db, "1 +").has_value());
    REQUIRE_FALSE(evaluate_expression(db, "(1 + 2").has_value());
    REQUIRE_FALSE(evaluate_expression(db, "\"unterminated").has_value());
    REQUIRE_FALSE(evaluate_expression(db, "1.4e").has_value());
    REQUIRE_FALSE(evaluate_expression(db, "no_such_col + 1").has_value());
    REQUIRE_FALSE(evaluate_expression(db, "NO_SUCH_FN(1)").has_value());
    REQUIRE_FALSE(evaluate_expression(db, "weight + B.short_col").has_value());
    REQUIRE_FALSE(evaluate_expression(db, "make + 1").has_value());
    REQUIRE_FALSE(evaluate_expression(db, "make = 1").has_value());
    REQUIRE_FALSE(evaluate_expression(db, "COUNT(1, 5, 0)").has_value());
    REQUIRE_FALSE(evaluate_expression(db, "LAG(weight, -1)").has_value());
    REQUIRE_FALSE(evaluate_select(db, "make", 5).has_value());

    const auto ops = list_builtin_operators();
    REQUIRE(ops.size() >= 40);
}

TEST_CASE("st_expr supports AND/OR boolean keywords", "[expr]") {
    const auto db = make_sample_databook();
    auto r_sym = evaluate_select(db, "weight < 3500 & make = \"Acura\"", 5);
    auto r_and = evaluate_select(db, "weight < 3500 AND make = \"Acura\"", 5);
    REQUIRE(r_sym.has_value());
    REQUIRE(r_and.has_value());
    REQUIRE(*r_and == *r_sym);

    auto r_pipe = evaluate_select(db, "make = \"Acura\" | make = \"BMW\"", 5);
    auto r_or = evaluate_select(db, "make = \"Acura\" or make = \"BMW\"", 5);
    REQUIRE(r_pipe.has_value());
    REQUIRE(r_or.has_value());
    REQUIRE(*r_or == *r_pipe);
}
