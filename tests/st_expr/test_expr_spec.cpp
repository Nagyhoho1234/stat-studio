// Functions of "STATGRAPHICS Operators.md". Expected values are the documentation's
// worked examples unless a comment says otherwise.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "st/expr/evaluator.hpp"
#include "st/model/datasheet.hpp"

#include <cmath>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace {

using Catch::Approx;
using st::expr::evaluate_expression;
using st::expr::evaluate_select;
using st::model::Column;
using Texts = std::vector<std::string>;

constexpr double kMiss = std::numeric_limits<double>::quiet_NaN();

st::model::DataBook make_book() {
    st::model::DataBook db;
    auto& a = db.sheet(0);
    a.add_column(Column::make_numeric("t", {0.0, 1.0, -1.0}));
    a.add_column(Column::make_numeric("deg", {0.0, 90.0, 180.0}));
    a.add_column(Column::make_numeric("grad", {0.0, 100.0, 200.0}));
    a.add_column(Column::make_numeric("x", {1.0, 2.0, 4.0}));
    a.add_column(Column::make_numeric("e", {2.0, 4.0, 6.0}));
    a.add_column(Column::make_numeric("s", {1.0, 2.0, 4.0, 6.0, 10.0}));
    a.add_column(Column::make_numeric("m", {1.0, 2.0, 4.0, 4.0}));
    a.add_column(Column::make_numeric("gap", {5.0, kMiss, 7.0}));
    a.add_column(Column::make_text("st", {"NJ", "VA", "MA", "VA", "NJ"}));
    a.add_column(Column::make_text("make", {"Ford", "", "Chevrolet"}));
    a.add_column(Column::make_text("d", {"4/15/16", "12/25/16"}));
    a.add_column(Column::make_text("tm", {"2:15:00", "15:30:20"}));
    return db;
}

double num(const std::string& expr) {
    const auto r = evaluate_expression(make_book(), expr);
    INFO(expr << ": " << (r ? std::string{} : r.error().message));
    REQUIRE(r.has_value());
    REQUIRE(r->is_scalar);
    return r->scalar_value;
}

void check_vec(const std::string& expr, const std::vector<double>& want) {
    const auto r = evaluate_expression(make_book(), expr);
    INFO(expr << ": " << (r ? std::string{} : r.error().message));
    REQUIRE(r.has_value());
    REQUIRE(r->column.numeric.size() == want.size());
    for (std::size_t i = 0; i < want.size(); ++i) {
        INFO("row " << i);
        if (std::isnan(want[i])) CHECK(std::isnan(r->column.numeric[i]));
        else CHECK(r->column.numeric[i] == Approx(want[i]).epsilon(2e-6).margin(1e-12));
    }
}

void check_text(const std::string& expr, const Texts& want) {
    const auto r = evaluate_expression(make_book(), expr);
    INFO(expr << ": " << (r ? std::string{} : r.error().message));
    REQUIRE(r.has_value());
    REQUIRE(r->is_text());
    CHECK(r->column.text == want);
}

std::string error_of(const std::string& expr) {
    const auto r = evaluate_expression(make_book(), expr);
    INFO(expr);
    REQUIRE_FALSE(r.has_value());
    return r.error().message;
}

}  // namespace

TEST_CASE("st_expr trigonometry in degrees, grads and radians", "[expr][spec]") {
    check_vec("SIN(deg)", {0, 1, 0});
    check_vec("COS(deg)", {1, 0, -1});
    check_vec("SING(grad)", {0, 1, 0});
    check_vec("COSG(grad)", {1, 0, -1});
    CHECK(num("TAN(30)") == Approx(0.577350).epsilon(1e-6));
    CHECK(num("TANG(100/3)") == Approx(0.577350).epsilon(1e-6));
    CHECK(num("TANR(1.04720)") == Approx(1.73205).epsilon(1e-5));
    check_vec("ACOS(t)", {90, 0, 180});
    check_vec("ACOSG(t)", {100, 0, 200});
    check_vec("ACOSR(t)", {1.5707963, 0, 3.1415927});
    check_vec("ASIN(t)", {0, 90, -90});
    check_vec("ASING(t)", {0, 100, -100});
    check_vec("ATAN(t)", {0, 45, -45});
    check_vec("ATANG(t)", {0, 50, -50});
    check_vec("ATANR(t)", {0, 0.78539816, -0.78539816});
    CHECK(num("SIND(90)") == 1.0);
    CHECK(num("COS(-90)") == 0.0);  // exact at quarter turns
    CHECK(std::isnan(num("TAN(90)")));
    CHECK(std::isnan(num("ASIN(1.5)")));
}

TEST_CASE("st_expr mathematical transformations", "[expr][spec]") {
    check_vec("EXP10(x)", {10, 100, 10000});
    check_vec("FACT(x)", {1, 2, 24});
    check_vec("GAMMA(e)", {1, 6, 120});
    check_vec("LNGAMMA(e)", {0, 1.791759, 4.787492});
    CHECK(num("FISHERZ(-0.5)") == Approx(-0.549306).epsilon(1e-5));
    CHECK(num("BOXCOX(10,2,0,15)") == Approx(4.3));
    CHECK(num("INVBOXCOX(4.3,2,0,15)") == Approx(10.0));
    CHECK(num("INVBOXCOX(BOXCOX(7,0,1,3),0,1,3)") == Approx(7.0));
    CHECK(num("LOGIT(0.2,0.01)") == Approx(-1.38629).epsilon(1e-5));
    CHECK(num("LOGIT(0,0.01)") == Approx(std::log(0.01 / 0.99)));
    CHECK(std::isnan(num("LOGIT(0)")));
    CHECK(num("INVLOGIT(-1.38629)") == Approx(0.2).epsilon(1e-5));
    CHECK(num("PROBIT(0.2,0.01)") == Approx(-0.841621).epsilon(1e-5));
    CHECK(num("INVPROBIT(-0.841623)") == Approx(0.2).epsilon(1e-5));
    CHECK(std::isnan(num("FACT(2.5)")));
    CHECK(std::isnan(num("GAMMA(-1)")));
}

TEST_CASE("st_expr distribution functions", "[expr][spec]") {
    CHECK(num("BETA(0.5,1,2)") == Approx(0.75));
    CHECK(num("INVBETA(0.75,1,2)") == Approx(0.5));
    // SciPy: chi2.cdf(5,3), chi2.ppf(0.8,3). The documentation prints 4.62224 for the latter.
    CHECK(num("CHISQUARE(5,3)") == Approx(0.8282028557).epsilon(1e-8));
    CHECK(num("INVCHISQUARE(0.8,3)") == Approx(4.6416276761).epsilon(1e-7));
    CHECK(num("SNEDECOR(2,3,10)") == Approx(0.8219925926).epsilon(1e-8));
    CHECK(num("INVSNEDECOR(0.8,3,10)") == Approx(1.8613987955).epsilon(1e-7));
    CHECK(num("STUDENT(2,3)") == Approx(0.9303370157).epsilon(1e-8));
    CHECK(num("INVSTUDENT(0.8,3)") == Approx(0.9784723124).epsilon(1e-7));
    CHECK(num("CHISQUARE(-1,3)") == 0.0);
    CHECK(std::isnan(num("CHISQUARE(5,0)")));
    CHECK(std::isnan(num("INVSTUDENT(1.2,3)")));
}

TEST_CASE("st_expr statistical summaries of the operator documentation", "[expr][spec]") {
    CHECK(num("Q25(x)") == 1.0);
    CHECK(num("Q75(x)") == 4.0);
    CHECK(num("IQR(x)") == 3.0);
    CHECK(num("PERCENTILE(s,90)") == 10.0);
    CHECK(num("PERCENTILE(s,40)") == 3.0);  // nq = 2: average of x(2) = 2 and x(3) = 4
    CHECK(num("CV(x)") == Approx(65.4654).epsilon(1e-5));
    CHECK(num("GEOMEAN(x)") == Approx(2.0));
    CHECK(num("GEOSD(x)") == Approx(2.0));
    CHECK(num("MODE(m)") == 4.0);
    CHECK(std::isnan(num("MODE(x)")));
    CHECK(num("SIZE(gap)") == 2.0);
    CHECK(num("SSKEW(x)") == Approx(0.661300).epsilon(1e-5));
    CHECK(num("SKURT(s)") == Approx(0.0674178).epsilon(1e-5));
    CHECK(num("KURTOSIS(s)") == Approx(0.147705).epsilon(1e-5));
    CHECK_FALSE(evaluate_expression(make_book(), "PERCENTILE(s,120)").has_value());
}

TEST_CASE("st_expr data selectors and pattern generators", "[expr][spec]") {
    check_vec("TAKE(s,2)", {1, 2});
    check_vec("TAKELAST(s,2)", {6, 10});
    check_vec("DROP(s,2)", {4, 6, 10});
    check_vec("DROPLAST(s,2)", {1, 2, 4});
    check_vec("TAKE(x,99)", {1, 2, 4});
    check_vec("FIRSTROWS(x,2)", {1, 2, kMiss});
    check_vec("LASTROWS(x,2)", {kMiss, 2, 4});
    check_vec("SELECT(s,s>2)", {kMiss, kMiss, 4, 6, 10});
    check_vec("COMPRESS(x,x<3)", {1, 2});
    check_vec("COMPRESS(gap,1)", {5, 7});
    CHECK(num("CELL(s,4)") == 6.0);
    // The documentation's INDEX(10 20 30,3) = 20 contradicts its own description of k.
    CHECK(num("INDEX(s,3)") == 4.0);
    check_vec("INDEX(s,x)", {1, 2, 6});
    CHECK_FALSE(evaluate_expression(make_book(), "INDEX(s,9)").has_value());
    check_vec("REP(x,3)", {1, 1, 1, 2, 2, 2, 4, 4, 4});
    check_vec("RESHAPE(x,7)", {1, 2, 4, 1, 2, 4, 1});
    check_vec("MDIFF(s,2)", {kMiss, kMiss, 1, 0, 2});
    check_vec("SDIFF(s,3)", {kMiss, kMiss, kMiss, 5, 8});
    check_text("TAKE(st,2)", {"NJ", "VA"});

    const auto ex = evaluate_select(make_book(), "EXCLUDE(3)", 5);
    REQUIRE(ex.has_value());
    CHECK(*ex == std::vector<bool>{true, true, false, true, true});
}

TEST_CASE("st_expr utility functions", "[expr][spec]") {
    check_vec("RECODE(st)", {2, 3, 1, 3, 2});
    check_vec("RECODE(gap)", {1, kMiss, 2});
    check_vec("REPLACE(m,4,7)", {1, 2, 7, 7});
    check_text("REPLACE(st,\"VA\",\"XX\")", {"NJ", "XX", "MA", "XX", "NJ"});
    check_vec("JOIN(x,gap)", {1, 2, 4, 5, kMiss, 7});
    check_vec("JOIN3(x,x,x)", {1, 2, 4, 1, 2, 4, 1, 2, 4});
    check_vec("JOIN4(1,2,3,4)", {1, 2, 3, 4});
    CHECK_FALSE(evaluate_expression(make_book(), "JOIN(x,st)").has_value());
    check_text("JUXTAPOSE(TAKE(st,2),\"Smith\")", {"NJ Smith", "VA Smith"});
    check_vec("CONTAINS(make,\"o\")", {1, kMiss, 1});
    check_vec("STARTSWITH(make,\"F\")", {1, kMiss, 0});
    check_vec("ENDSWITH(make,\"let\")", {0, kMiss, 1});
    check_text("LEFT(make,2)", {"Fo", "", "Ch"});
    check_text("RIGHT(make,3)", {"ord", "", "let"});
    check_text("MID(make,2,3)", {"ord", "", "hev"});
    check_vec("LEN(make)", {4, 0, 9});
    // Accented letters count as one character and change case ("Mérés őz").
    CHECK(num("LEN(\"M\xC3\xA9r\xC3\xA9s\")") == 5.0);
    check_text("LEFT(\"M\xC3\xA9r\xC3\xA9s\",2)", {"M\xC3\xA9"});
    check_text("UPPER(\"M\xC3\xA9r\xC3\xA9s \xC5\x91z\")", {"M\xC3\x89R\xC3\x89S \xC5\x90Z"});
    check_text("LOWER(\"\xC5\x90Z \xC3\x9C\")", {"\xC5\x91z \xC3\xBC"});
    check_text("PROPER(\"john o'neil SMITH\")", {"John O'neil Smith"});
    check_text("TRIM(\"  a  b \")", {"a  b"});
    check_text("STRIPBLANKS(\"John          Smith\")", {"John Smith"});
}

TEST_CASE("st_expr date and time functions", "[expr][spec]") {
    check_vec("DAY(d)", {15, 25});
    check_vec("DAYOFMONTH(d)", {15, 25});
    check_vec("DAYOFWEEK(d)", {6, 1});
    check_vec("DAYOFYEAR(d)", {106, 360});
    check_vec("MONTH(d)", {4, 12});
    check_vec("YEAR(d)", {2016, 2016});
    check_vec("HOUR(tm)", {2, 15});
    check_vec("MINUTE(tm)", {15, 30});
    check_vec("SECOND(tm)", {0, 20});
    CHECK(num("DATENUM(\"1/1/50\")") == 1.0);
    CHECK(num("DATENUM(\"1/1/05\")") == 20090.0);
    CHECK(num("DATENUM(\"1/1951\")") == 13.0);  // months count from January 1950
    CHECK(num("QUARTER(\"Q4/16\")") == 4.0);
    CHECK(num("DATENUM(\"2016-04-15\")") == 24212.0);  // Python datetime
    CHECK(num("HOUR(\"2016-04-15 3:05 PM\")") == 15.0);
    CHECK(num("YEAR(\"2016.04.15.\")") == 2016.0);
    CHECK_FALSE(evaluate_expression(make_book(), "YEAR(\"soon\")").has_value());
    CHECK_FALSE(evaluate_expression(make_book(), "YEAR(s)").has_value());

    st::model::DataBook db;  // 2016-04-15 02:15:07 UTC
    db.sheet(0).add_column(Column::make_datetime("when", {1460686507.0, kMiss}));
    CHECK(evaluate_expression(db, "DATENUM(when)")->column.numeric[0] == 24212.0);
    CHECK(evaluate_expression(db, "SECOND(when)")->column.numeric[0] == 7.0);
    CHECK(std::isnan(evaluate_expression(db, "YEAR(when)")->column.numeric[1]));
}

TEST_CASE("st_expr random generators follow their parameters and a seed", "[expr][spec]") {
    const auto mean_sd = [](const std::string& expr) {
        const auto r = evaluate_expression(make_book(), expr);
        INFO(expr);
        REQUIRE(r.has_value());
        const auto& v = r->column.numeric;
        const auto n = static_cast<double>(v.size());
        const double mean = std::accumulate(v.begin(), v.end(), 0.0) / n;
        double ss = 0.0;
        for (double x : v) ss += (x - mean) * (x - mean);
        return std::pair{mean, std::sqrt(ss / (n - 1.0))};
    };
    // Theoretical mean and standard deviation; 40000 draws give about 0.5% error.
    const auto check = [&](const std::string& expr, double mean, double sd) {
        const auto [m, s] = mean_sd(expr);
        INFO(expr);
        CHECK(m == Approx(mean).epsilon(0.03));
        CHECK(s == Approx(sd).epsilon(0.05));
    };
    check("REXPONENTIAL(40000,10,7)", 10.0, 10.0);
    check("RGAMMA(40000,2,0.1,7)", 20.0, std::sqrt(2.0) / 0.1);  // "scale" is a rate, as in the example
    check("RLOGNORMAL(40000,10,3,7)", 10.0, 3.0);
    check("RNORMAL(40000,10,3,7)", 10.0, 3.0);
    check("RWEIBULL(40000,2,10,7)", 8.8622693, 4.6325138);
    check("RINTEGER(40000,1,10,7)", 5.5, 2.8722813);

    const auto a = evaluate_expression(make_book(), "RNORMAL(5,0,1,42)");
    const auto b = evaluate_expression(make_book(), "RNORMAL(5,0,1,42)");
    REQUIRE(a.has_value());
    REQUIRE(b.has_value());
    CHECK(a->column.numeric == b->column.numeric);
    CHECK(*evaluate_select(make_book(), "RANDOM(2,9)", 5) == *evaluate_select(make_book(), "RANDOM(2,9)", 5));
    CHECK_FALSE(evaluate_expression(make_book(), "RNORMAL(5,0,1,-1)").has_value());
}

TEST_CASE("st_expr random generators use the preference seed", "[expr][spec]") {
    const auto draw = [](const std::string& expr, std::uint64_t seed) {
        const auto r = evaluate_expression(make_book(), expr, 0, seed);
        REQUIRE(r.has_value());
        return r->column.numeric;
    };
    CHECK(draw("RNORMAL(20)", 5) == draw("RNORMAL(20)", 5));
    CHECK(draw("RNORMAL(20)", 5) != draw("RNORMAL(20)", 6));
    CHECK(draw("RNORMAL(20)", 0) != draw("RNORMAL(20)", 0));            // 0 = new numbers each run
    CHECK(draw("RNORMAL(20,0,1,42)", 5) == draw("RNORMAL(20,0,1,42)", 6));  // own seed wins

    // Calls within one expression are independent: the difference of two N(0,1) has sd sqrt(2).
    const auto d = draw("RNORMAL(40000,0,1)-RNORMAL(40000,0,1)", 5);
    double ss = 0.0;
    for (const double x : d) ss += x * x;
    CHECK(std::sqrt(ss / 40000.0) == Approx(std::sqrt(2.0)).epsilon(0.03));
    // So are different expressions with the same seed.
    const auto x = draw("RNORMAL(40000,0,1)", 5), y = draw("RNORMAL(40000,0,2)", 5);
    double sxy = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) sxy += x[i] * y[i];
    CHECK(std::abs(sxy / 40000.0) < 0.05);  // covariance 0, standard error 0.01

    const auto pick = [](std::uint64_t seed) { return *evaluate_select(make_book(), "RANDOM(50)", 100, seed); };
    CHECK(pick(5) == pick(5));
    CHECK(pick(5) != pick(6));
}

TEST_CASE("st_expr long chains and deep nesting are safe", "[expr][robust]") {
    std::string sum = "1";
    for (int i = 1; i < 20000; ++i) sum += "+1";
    CHECK(num(sum) == 20000.0);

    const auto nested = [](int depth) {
        std::string e;
        for (int i = 0; i < depth; ++i) e += "ABS(";
        return e + "-3" + std::string(static_cast<std::size_t>(depth), ')');
    };
    CHECK(num(nested(100)) == 3.0);
    CHECK(num(std::string(100, '(') + "3" + std::string(100, ')')) == 3.0);
    CHECK(error_of(nested(5000)).find("too deep") != std::string::npos);
    CHECK(error_of(std::string(100000, '(')).find("too deep") != std::string::npos);
    CHECK(error_of(std::string(100000, '-') + "1").find("too deep") != std::string::npos);
}

TEST_CASE("st_expr select length must match the data", "[expr][select]") {
    st::model::DataBook db;
    db.sheet(0).add_column(Column::make_numeric("a", {1, 2, 3, 4}));
    db.sheet(0).add_column(Column::make_numeric("shorter", {1, 2}));
    db.sheet(1).add_column(Column::make_numeric("b", {1, 2}));
    // Used to exclude rows 3-4 without a word.
    CHECK_FALSE(evaluate_select(db, "B.b > 0", 4).has_value());
    CHECK_FALSE(evaluate_select(db, "a > 0", 2).has_value());
    // Blank cells below the last value of a column are missing, hence not selected.
    const auto r = evaluate_select(db, "shorter > 0", 4);
    REQUIRE(r.has_value());
    CHECK(*r == std::vector<bool>{true, true, false, false});
    // Row bounds beyond the integer range
    CHECK(*evaluate_select(db, "ROWS(2, 1e300)", 4) == std::vector<bool>{false, true, true, true});
}

TEST_CASE("st_expr missing text in comparisons", "[expr][select]") {
    st::model::DataBook db;
    db.sheet(0).add_column(Column::make_text("g", {"a", "", "b"}));
    CHECK(*evaluate_select(db, "g <> \"a\"", 3) == std::vector<bool>{false, false, true});
    CHECK(*evaluate_select(db, "g = \"\"", 3) == std::vector<bool>{false, true, false});
    CHECK(*evaluate_select(db, "g <> \"\"", 3) == std::vector<bool>{true, false, true});
    CHECK(*evaluate_select(db, "NOT(g = \"a\")", 3) == std::vector<bool>{false, false, true});
    CHECK(*evaluate_select(db, "g == \"b\"", 3) == std::vector<bool>{false, false, true});
    CHECK(*evaluate_select(db, "g != \"b\"", 3) == std::vector<bool>{true, false, false});
}

TEST_CASE("st_expr quoted and non-ASCII column names", "[expr]") {
    st::model::DataBook db;
    db.sheet(0).add_column(Column::make_numeric("Cu (ppm)", {1, 10, 100}));
    db.sheet(0).add_column(Column::make_numeric("M\xC3\xA9r\xC3\xA9s", {1, 2, 3}));
    db.sheet(0).add_column(Column::make_numeric("p.value", {4, 5, 6}));
    db.sheet(0).add_column(Column::make_numeric("a]b", {7, 8, 9}));
    db.sheet(1).add_column(Column::make_numeric("Cu (ppm)", {2, 3, 4}));
    const auto vec = [&](const std::string& e) {
        const auto r = evaluate_expression(db, e);
        INFO(e << ": " << (r ? std::string{} : r.error().message));
        REQUIRE(r.has_value());
        return r->column.numeric;
    };
    CHECK(vec("LOG10([Cu (ppm)])") == std::vector<double>{0, 1, 2});
    CHECK(vec("B.[cu (PPM)] + 1") == std::vector<double>{3, 4, 5});
    CHECK(vec("M\xC3\xA9r\xC3\xA9s * 2") == std::vector<double>{2, 4, 6});
    CHECK(vec("p.value + 0") == std::vector<double>{4, 5, 6});
    CHECK(vec("[p.value] + 0") == std::vector<double>{4, 5, 6});
    CHECK(vec("[a]]b] + 0") == std::vector<double>{7, 8, 9});
    CHECK_FALSE(evaluate_expression(db, "[Cu").has_value());
    CHECK_FALSE(evaluate_expression(db, "C.[Cu (ppm)]").has_value());
}

TEST_CASE("st_expr errors say where the problem is", "[expr]") {
    CHECK(error_of("1 + NOPE(2)").find("position 4") != std::string::npos);
    CHECK(error_of("1 + nope").find("position 4") != std::string::npos);
    CHECK(error_of("LAG(3, 1)").find("data column") != std::string::npos);
}
