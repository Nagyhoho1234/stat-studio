// Regression tests for the phase-1 audit findings (P1..P38). Expected values come from the
// specifications or from SciPy / statsmodels, never from this program's own output.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "st/core/job.hpp"
#include "st/engine/registry.hpp"
#include "st/model/column.hpp"
#include "st/model/datasheet.hpp"
#include "st/proc/plots_snapstats.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

using Catch::Approx;
using namespace st::engine;
using namespace st::model;

namespace {

constexpr double kMissing = std::numeric_limits<double>::quiet_NaN();

struct Bench {
    ProcedureRegistry reg;
    DataBook db;
    st::core::JobContext job;
    ProcedureRequest req;

    Bench() { st::proc::register_plots_snapstats_procedures(reg); }
    Bench& num(const std::string& name, std::vector<double> v) {
        db.active_sheet().add_column(Column::make_numeric(name, std::move(v)));
        return *this;
    }
    Bench& text(const std::string& name, std::vector<std::string> v) {
        db.active_sheet().add_column(Column::make_text(name, std::move(v)));
        return *this;
    }
    st::core::Result<ProcedureOutput> run(const std::string& id, nlohmann::json inputs, nlohmann::json options = nlohmann::json::object()) {
        req.inputs.clear();
        for (auto& [k, v] : inputs.items()) req.inputs[k] = v.get<std::string>();
        req.options = std::move(options);
        return execute_procedure(*reg.find(id), db, req, job);
    }
    ProcedureOutput ok(const std::string& id, nlohmann::json inputs, nlohmann::json options = nlohmann::json::object()) {
        INFO(id);
        auto r = run(id, std::move(inputs), std::move(options));
        REQUIRE(r.has_value());
        return *r;
    }
    bool fails(const std::string& id, nlohmann::json inputs, nlohmann::json options = nlohmann::json::object()) {
        return !run(id, std::move(inputs), std::move(options)).has_value();
    }
};

const TableOutput& table(const ProcedureOutput& o, const std::string& key) {
    const auto it = std::find_if(o.tables.begin(), o.tables.end(), [&](const auto& t) { return t.key == key; });
    REQUIRE(it != o.tables.end());
    return *it;
}
const PlotSpec& plot(const ProcedureOutput& o, const std::string& key) {
    const auto it = std::find_if(o.plots.begin(), o.plots.end(), [&](const auto& p) { return p.key == key; });
    REQUIRE(it != o.plots.end());
    return *it;
}
double cell(const TableOutput& t, std::size_t r, std::size_t c) {
    const auto& v = t.rows.at(r).at(c);
    if (const auto* d = std::get_if<double>(&v)) return *d;
    if (const auto* i = std::get_if<std::int64_t>(&v)) return static_cast<double>(*i);
    return kMissing;
}
std::string str(const TableOutput& t, std::size_t r, std::size_t c) {
    const auto* s = std::get_if<std::string>(&t.rows.at(r).at(c));
    return s ? *s : std::string();
}
bool warns(const ProcedureOutput& o, const std::string& part) {
    return std::any_of(o.warnings.begin(), o.warnings.end(), [&](const auto& w) { return w.find(part) != std::string::npos; });
}
std::string slurp(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::ostringstream s;
    s << in.rdbuf();
    return s.str();
}

}  // namespace

TEST_CASE("P1/P2 tests keep working for tiny values and zero variance", "[proc_plots_snapstats][regression]") {
    Bench b;
    b.num("T", {1e-9, 1.1e-9, 0.9e-9, 5e-9, 5.1e-9, 4.9e-9}).text("G", {"a", "a", "a", "b", "b", "b"});
    // scipy.stats.f_oneway
    auto r = b.ok("MULTIVARI", {{"Data", "T"}, {"Group", "G"}});
    CHECK(r.scalars.at("f_stat") == Approx(2400.0).epsilon(1e-9));
    CHECK(r.scalars.at("p_value") == Approx(1.0387794650850e-06).epsilon(1e-8));

    b.num("A", {1e-9, 1.1e-9, 0.9e-9, 1.05e-9, 0.95e-9}).num("B", {1.2e-9, 1.5e-9, 1.1e-9, 1.6e-9});
    // scipy.stats.ttest_ind(equal_var=False)
    r = b.ok("SNAPTWOSAM", {{"Sample1", "A"}, {"Sample2", "B"}});
    CHECK(r.scalars.at("p_value") == Approx(0.05527868827425584).epsilon(1e-8));

    b.num("C5", {5, 5, 5, 5}).num("C7", {7, 7, 7, 7}).num("C8", {8, 8, 8, 8});
    CHECK(b.ok("SNAPTWOSAM", {{"Sample1", "C5"}, {"Sample2", "C7"}}).scalars.at("p_value") == 0.0);
    CHECK(std::isnan(b.ok("SNAPTWOSAM", {{"Sample1", "C5"}, {"Sample2", "C5"}}).scalars.at("p_value")));

    b.num("P1", {1, 2, 3, 4}).num("P2", {4, 5, 6, 7});
    r = b.ok("SNAPPAIREDSAM", {{"Sample1", "P1"}, {"Sample2", "P2"}});
    CHECK(r.scalars.at("p_value") == 0.0);
    CHECK(std::isinf(cell(table(r, "tests"), 0, 1)));
    r = b.ok("SNAPPAIREDSAM", {{"Sample1", "P1"}, {"Sample2", "P1"}});
    CHECK(std::isnan(r.scalars.at("p_value")));
    CHECK(str(table(r, "tests"), 0, 3) == "Not computable");
}

TEST_CASE("P1 a perfect line has p = 0, not 1", "[proc_plots_snapstats][regression]") {
    Bench b;
    b.num("X", {1, 2, 3, 4, 5, 6}).num("Y", {5, 8, 11, 14, 17, 20});  // 2 + 3x
    std::vector<double> tiny = {5.1e-9, 7.9e-9, 11.2e-9, 13.9e-9, 17.1e-9, 19.8e-9};
    b.num("T", tiny);
    auto r = b.ok("STATLETREGRESSION", {{"X", "X"}, {"Y", "Y"}}, {{"model", "linear"}});
    CHECK(r.scalars.at("r_squared") == 1.0);
    CHECK(std::isinf(cell(table(r, "fit"), 5, 1)));
    CHECK(cell(table(r, "fit"), 6, 1) == 0.0);
    // scipy.stats.linregress(X, T).rvalue ** 2
    r = b.ok("STATLETREGRESSION", {{"X", "X"}, {"Y", "T"}}, {{"model", "linear"}});
    CHECK(r.scalars.at("r_squared") == Approx(0.9993544437642605).epsilon(1e-8));
}

TEST_CASE("P3/P33 one-sample SnapStat", "[proc_plots_snapstats][regression]") {
    Bench b;
    b.num("X", {4.1, 5.2, 3.9, 6.3, 5.0, 4.7, 5.8, 12.5});
    // scipy: ttest_1samp(x, 4), shapiro(x), chi-square interval for sigma
    auto r = b.ok("SNAPONESAM", {{"Data", "X"}}, {{"null_mean", 4.0}});
    CHECK(r.scalars.at("p_value") == Approx(0.08836656666316169).epsilon(1e-8));
    const auto& d = table(r, "summary");
    const std::size_t n = d.rows.size();
    CHECK(cell(d, n - 2, 1) == Approx(1.8312554615766468).epsilon(1e-8));
    CHECK(cell(d, n - 1, 1) == Approx(5.637097485773679).epsilon(1e-8));

    std::vector<double> big(5001);
    for (std::size_t i = 0; i < big.size(); ++i) big[i] = std::sin(static_cast<double>(i));
    b.num("Big", big);
    r = b.ok("SNAPONESAM", {{"Data", "Big"}});
    CHECK(warns(r, "5000"));
}

TEST_CASE("P4 box plot whiskers stop at the fences", "[proc_plots_snapstats][regression]") {
    Bench b;
    b.num("X", {4.1, 5.2, 3.9, 6.3, 5.0, 4.7, 5.8, 12.5});
    const auto r = b.ok("MBOXPLOT", {{"Data", "X"}});
    const auto& p = r.plots.at(0);
    REQUIRE(p.series.size() == 2);
    CHECK(p.series[0].size.at(0) == 3.9);
    CHECK(p.series[0].z.at(0) == 6.3);  // 12.5 is an outside point, not the whisker
    CHECK(p.series[1].kind == PlotKind::Scatter);
    CHECK(p.series[1].y == std::vector<double>{12.5});
}

TEST_CASE("P5/P15 wind rose is north-centred and averages valid speeds", "[proc_plots_snapstats][regression]") {
    Bench b;
    b.num("D", {0, 10, 350, 90, 90}).num("S", {5, kMissing, 1, 10, kMissing});
    const auto r = b.ok("STATLETWINDROSE", {{"Direction", "D"}, {"Speed", "S"}}, {{"sectors", 8}, {"speed_classes", 2}});
    const auto& t = table(r, "table");
    CHECK(str(t, 0, 0) == "N");
    CHECK(cell(t, 0, 2) == 3.0);
    CHECK(cell(t, 0, 4) == Approx(3.0));
    CHECK(str(t, 2, 0) == "E");
    CHECK(cell(t, 2, 4) == Approx(10.0));
    CHECK(std::isnan(cell(t, 4, 4)));
    // Outermost ring: north points up with radius 60 %, east to the right with 40 %.
    const auto& last = r.plots.at(0).series.back();
    CHECK(last.x.at(0) == Approx(0.0).margin(1e-9));
    CHECK(last.y.at(0) == Approx(60.0));
    CHECK(last.x.at(2) == Approx(40.0));
    CHECK(last.upper.at(0) - last.lower.at(0) == Approx(last.z.at(0)));
}

TEST_CASE("P6 scripts do not run unless allowed", "[proc_plots_snapstats][regression]") {
    Bench b;
    b.num("X", {1, 2});
    for (const char* id : {"PYTHON_EXEC", "R_EXEC"}) {
        const auto r = b.ok(id, nlohmann::json::object(), {{"script", "print(1)"}});
        CHECK(r.alert_status == "warning");
        CHECK(warns(r, "not executed"));
        CHECK(warns(r, "--allow-scripts"));
        CHECK(r.scalars.at("executed") == 0.0);
        CHECK(r.analysis_summary.find("NOT executed") != std::string::npos);
        CHECK(b.fails(id, nlohmann::json::object(), {{"script", "  \n"}}));
    }
}

TEST_CASE("P7 exchange writes a complete file and honours the selection", "[proc_plots_snapstats][regression]") {
    const auto dir = std::filesystem::temp_directory_path() / "st_plots_exchange_test";
    std::filesystem::create_directories(dir);
    const auto file = dir / "out.csv";
    const std::string path = file.generic_string();

    Bench b;
    b.num("x", {0.1, kMissing, 3.0}).text("name, full", {"a\"b", "NA", "c"});
    auto r = b.ok("PYTHON_EXCHANGE", nlohmann::json::object(), {{"path", path}, {"dataframe", "d1"}});
    CHECK(slurp(file) == "x,\"name, full\"\n0.1,\"a\"\"b\"\n,NA\n3,c\n");
    CHECK(table(r, "commands").summary_text.find("d1 = pd.read_csv(") != std::string::npos);

    b.req.excluded_rows = {1};
    r = b.ok("R_EXCHANGE", {{"Columns", "x"}}, {{"path", path}});
    CHECK(slurp(file) == "x\n0.1\n3\n");
    CHECK(r.scalars.at("rows_exported") == 2.0);
    CHECK(table(r, "commands").summary_text.find("read.csv(") != std::string::npos);
    b.req.excluded_rows.clear();

    // More rows than the old silent limit of 500.
    Bench big;
    big.num("v", std::vector<double>(1234, 1.5));
    r = big.ok("PYTHON_EXCHANGE", nlohmann::json::object(), {{"path", path}});
    const std::string all = slurp(file);
    CHECK(std::count(all.begin(), all.end(), '\n') == 1235);
    r = big.ok("PYTHON_EXCHANGE", nlohmann::json::object(), {{"path", path}, {"max_rows", 10}});
    CHECK(warns(r, "10 of 1234"));

    CHECK(b.fails("PYTHON_EXCHANGE", nlohmann::json::object(), {{"path", (dir / "no_such_dir" / "f.csv").generic_string()}}));
    CHECK(b.fails("PYTHON_EXCHANGE", nlohmann::json::object(), {{"path", path}, {"dataframe", "1; import os"}}));
    std::filesystem::remove_all(dir);
}

TEST_CASE("P8 unknown optional columns are errors", "[proc_plots_snapstats][regression]") {
    Bench b;
    b.num("X", {1, 2, 3, 4, 5}).num("Y", {2, 3, 5, 4, 6}).text("C", {"a", "b", "a", "b", "c"});
    CHECK(b.fails("XYPLOT", {{"X", "X"}, {"Y", "Y"}, {"Labels", "nope"}}));
    CHECK(b.fails("PIECHART", {{"Category", "C"}, {"Count", "nope"}}));
    CHECK(b.fails("PARETO", {{"Category", "C"}, {"Count", "nope"}}));
    CHECK(b.fails("BASELINEPLOT", {{"Data", "Y"}, {"Time", "nope"}}));
    CHECK(b.fails("PARALLELCOORDS", {{"Data", "X,Y"}, {"Group", "nope"}}));
    CHECK(b.fails("STATLETWINDROSE", {{"Direction", "X"}, {"Speed", "nope"}}));
    CHECK(b.fails("DATATABLE", {{"Columns", "X,nope"}}));
}

TEST_CASE("P9 kriging honours its parameters and uses every point", "[proc_plots_snapstats][regression]") {
    Bench b;
    std::vector<double> x, y, z;
    for (int i = 0; i < 20; ++i) {
        for (int j = 0; j < 20; ++j) {
            x.push_back(i);
            y.push_back(j);
            z.push_back(3.0 + 0.5 * i - 0.2 * j);
        }
    }
    b.num("X", x).num("Y", y).num("Z", z);
    // Grid nodes coincide with data points, so without a nugget kriging must return the data.
    const auto r = b.ok("STATLETKRIGING", {{"X", "X"}, {"Y", "Y"}, {"Z", "Z"}},
                        {{"grid_size", 20}, {"nugget", 0.0}, {"sill", 10.0}, {"range", 15.0}});
    const auto& m = plot(r, "estimate").matrix;
    CHECK(m.at(0).at(0) == Approx(3.0).epsilon(1e-3));
    CHECK(m.at(19).at(19) == Approx(8.7).epsilon(1e-3));
    CHECK(m.at(7).at(11) == Approx(7.1).epsilon(1e-3));
    CHECK(b.fails("STATLETKRIGING", {{"X", "X"}, {"Y", "Y"}, {"Z", "Z"}}, {{"nugget", 5.0}, {"sill", 2.0}}));
}

TEST_CASE("P10 sample sizes use Student's t and cannot overflow", "[proc_plots_snapstats][regression]") {
    Bench b;
    // Specification example: 10 vs 11, sigma 2, alpha 5 %, power 90 % -> n = 45, power about 90.6 %.
    auto r = b.ok("STATLETSAMSIZE", nlohmann::json::object(), {{"sigma", 2.0}, {"delta", 1.0}, {"alpha", 0.05}, {"power", 0.9}});
    CHECK(r.scalars.at("n_one_sample") == 45.0);
    CHECK(r.scalars.at("power_one_sample") == Approx(0.9062347482117975).epsilon(1e-8));
    // Closed form ((z.975 + z.90) / 0.5)^2 = 42.03 -> 43
    r = b.ok("STATLETSAMSIZE", nlohmann::json::object(), {{"sigma", 2.0}, {"delta", 1.0}, {"power", 0.9}, {"use_z", true}});
    CHECK(r.scalars.at("n_one_sample") == 43.0);
    r = b.ok("STATLETSAMSIZE", nlohmann::json::object(), {{"sigma", 11620.0}, {"delta", 1.0}});
    CHECK(r.scalars.at("n_one_sample") > 1.0e9);
    CHECK(b.fails("STATLETSAMSIZE", nlohmann::json::object(), {{"sigma", 1e9}, {"delta", 1e-6}}));
}

TEST_CASE("P11/P34 Box-Cox finds the maximum and survives huge data", "[proc_plots_snapstats][regression]") {
    Bench b;
    const std::vector<double> y = {1.2, 3.4, 2.2, 8.9, 15.3, 4.1, 2.7, 30.2, 6.6, 1.9};
    std::vector<double> huge = y;
    for (double& v : huge) v *= 1e80;
    b.num("Y", y).num("H", huge).num("C", std::vector<double>(10, 3.0));
    // scipy.stats.boxcox_llf maximised over [-2, 2]
    auto r = b.ok("STATLETTRANSFORM", {{"Data", "Y"}});
    CHECK(r.scalars.at("best_lambda") == Approx(-0.2975913320536826).margin(1e-5));
    CHECK(r.scalars.at("max_loglik") == Approx(-14.592492847664413).epsilon(1e-8));
    r = b.ok("STATLETTRANSFORM", {{"Data", "H"}});
    CHECK(r.scalars.at("best_lambda") == Approx(-0.2975913320536826).margin(1e-5));  // scale does not matter
    CHECK(b.fails("STATLETTRANSFORM", {{"Data", "C"}}));
}

TEST_CASE("P12 capability needs real specification limits", "[proc_plots_snapstats][regression]") {
    Bench b;
    b.num("W", {10.2, 9.8, 10.5, 10.1, 9.9, 10.3, 10.0, 9.7, 10.4, 10.1, 9.8, 10.2});
    for (const char* id : {"SNAPCAPABILITY", "STATLETCAPABILITY"}) {
        INFO(id);
        CHECK(b.fails(id, {{"Data", "W"}}));
        CHECK(b.fails(id, {{"Data", "W"}}, {{"lsl", 11.0}, {"usl", 9.0}}));
        CHECK(b.fails(id, {{"Data", "W"}}, {{"usl", 11.0}, {"subgroup_size", 25}}));
        const auto r = b.ok(id, {{"Data", "W"}}, {{"usl", 11.0}});
        CHECK(std::isnan(r.scalars.at("cp")));                                    // needs both limits
        CHECK(r.scalars.at("cpk") == Approx(0.8616666666666664).epsilon(1e-9));   // (11 - mean) / (3 MR-bar / 1.128)
        CHECK(r.scalars.at("ppm_total") == Approx(135.02038591392505).epsilon(1e-7));
    }
}

TEST_CASE("P12/P35 every option read is declared and defaults are accepted", "[proc_plots_snapstats][regression]") {
    Bench b;
    b.num("W", {10.2, 9.8, 10.5, 10.1, 9.9, 10.3}).num("X", {1, 2, 3, 4, 5, 6});
    for (const char* id : {"SNAPCAPABILITY", "STATLETCAPABILITY"}) {
        const auto r = b.ok(id, {{"Data", "W"}}, {{"lsl", 9.0}, {"usl", 11.0}, {"has_lsl", false}});
        CHECK(std::isnan(r.scalars.at("cp")));  // the switched-off limit is ignored
        CHECK(!warns(r, "has_lsl"));
    }
    const auto m = b.ok("MXYPLOT", {{"X", "X"}, {"Y", "W"}}, {{"connect_points", true}});
    CHECK(m.warnings.empty());
    CHECK(m.plots.at(0).series.at(0).show_line);
}

TEST_CASE("P13 gage study must be balanced with repeats", "[proc_plots_snapstats][regression]") {
    Bench b;
    b.num("M", {1, 2, 3, 4}).text("P", {"a", "a", "b", "b"}).text("O", {"1", "2", "1", "2"});
    CHECK(b.fails("SNAPGAGERR", {{"Measurement", "M"}, {"Part", "P"}, {"Operator", "O"}}));  // one trial each
    Bench u;
    u.num("M", {1, 1.1, 2, 2.1, 3, 3.1, 4}).text("P", {"a", "a", "a", "a", "b", "b", "b"}).text("O", {"1", "1", "2", "2", "1", "1", "2"});
    CHECK(u.fails("SNAPGAGERR", {{"Measurement", "M"}, {"Part", "P"}, {"Operator", "O"}}));
}

TEST_CASE("P14 constant X is never a perfect fit", "[proc_plots_snapstats][regression]") {
    Bench b;
    b.num("K", {2, 2, 2, 2, 2, 2, 2, 2}).num("Y", {1, 3, 2, 5, 4, 6, 8, 7}).num("Z", {1, 2, 3, 4, 5, 6, 7, 9});
    CHECK(b.fails("SNAPCURVEFIT", {{"X", "K"}, {"Y", "Y"}}));
    CHECK(b.fails("STATLETREGRESSION", {{"X", "K"}, {"Y", "Y"}}));
    CHECK(b.fails("STATLETSURFACE", {{"X", "K"}, {"Y", "Y"}, {"Z", "Z"}}));
    const auto r = b.ok("XYPLOT", {{"X", "K"}, {"Y", "Y"}});
    CHECK(std::isnan(r.scalars.at("r")));
    CHECK(r.plots.at(0).series.size() == 1);
}

TEST_CASE("P16 Venn diagram reads set combinations and draws matching areas", "[proc_plots_snapstats][regression]") {
    Bench b;
    b.text("S", {"A", "B", "A&B"}).num("N", {70, 50, 30});
    const auto r = b.ok("VENNEULER", {{"Sets", "S"}, {"Sizes", "N"}});
    const auto& t = table(r, "table");
    CHECK(cell(t, 0, 1) == 100.0);
    CHECK(cell(t, 1, 1) == 80.0);
    CHECK(cell(t, 2, 1) == 30.0);
    CHECK(r.scalars.at("jaccard_12") == Approx(30.0 / 150.0));
    CHECK(r.scalars.at("max_residual") < 0.5);  // two circles can always be exact
    // Circle areas are the set sizes.
    const auto& c = r.plots.at(0).series.at(0);
    const auto [lo, hi] = std::minmax_element(c.x.begin(), c.x.end());
    CHECK((*hi - *lo) / 2.0 == Approx(std::sqrt(100.0 / 3.14159265358979)).epsilon(1e-6));
}

TEST_CASE("P17 Likert plot of count data", "[proc_plots_snapstats][regression]") {
    Bench b;
    b.text("Cat", {"Academic", "Government", "White"});
    b.num("L1", {0, 2, 4}).num("L2", {5, 3, 11}).num("L3", {8, 5, 18}).num("L4", {78, 34, 167}).num("L5", {162, 27, 200});
    const auto r = b.ok("LIKERT", {{"Data", "L1,L2,L3,L4,L5"}, {"Categories", "Cat"}});
    // Values printed in the specification.
    const auto& s = table(r, "stats");
    CHECK(cell(s, 0, 1) == 253.0);
    CHECK(cell(s, 0, 2) == Approx(4.56917).epsilon(1e-5));
    CHECK(cell(s, 0, 3) == 5.0);
    CHECK(cell(s, 0, 5) == Approx(0.653478).epsilon(1e-5));
    CHECK(cell(s, 1, 2) == Approx(4.14085).epsilon(1e-5));
    CHECK(cell(s, 1, 5) == Approx(0.923798).epsilon(1e-5));
    CHECK(cell(s, 2, 3) == 4.5);
    CHECK(cell(s, 2, 5) == Approx(0.779808).epsilon(1e-5));
    const auto& neutral = r.plots.at(0).series.at(2);
    CHECK(neutral.lower.at(0) == Approx(-neutral.upper.at(0)));
    CHECK(neutral.y.at(0) == Approx(100.0 * 8 / 253));

    Bench q;
    q.text("Q", {"Agree", "Strongly Agree", "Disagree", "Neutral", "Agree"});
    const auto o = q.ok("LIKERT", {{"Data", "Q"}});
    std::vector<std::string> names;
    for (const auto& ser : o.plots.at(0).series) names.push_back(ser.name);
    CHECK(names == std::vector<std::string>{"Disagree", "Neutral", "Agree", "Strongly Agree"});
}

TEST_CASE("P18 stacked bars carry their segment ends", "[proc_plots_snapstats][regression]") {
    Bench b;
    b.num("A", {1, 2}).num("B", {3, 4});
    const auto r = b.ok("MBARCHART", {{"Data", "A,B"}}, {{"stacked", true}});
    const auto& s = r.plots.at(0).series;
    CHECK(s.at(0).stacked);
    CHECK(s.at(1).stacked);
    CHECK(s.at(1).lower == std::vector<double>{1, 2});
    CHECK(s.at(1).upper == std::vector<double>{4, 6});
}

TEST_CASE("P19 cases left out of a plot are announced", "[proc_plots_snapstats][regression]") {
    Bench b;
    std::vector<double> x(30), y(30);
    for (std::size_t i = 0; i < 30; ++i) {
        x[i] = static_cast<double>(i);
        y[i] = static_cast<double>(i * i);
    }
    b.num("X", x).num("Y", y);
    CHECK(warns(b.ok("RADARPLOT", {{"Data", "X,Y"}}), "10 of 30"));
    CHECK(warns(b.ok("STARGLYPHS", {{"Data", "X,Y"}}), "16 of 30"));
    const auto r = b.ok("CHERNOFF", {{"Data", "X,Y"}}, {{"max_cases", 30}});
    CHECK(r.warnings.empty());
    // P20: faces are drawn as outlines, with one text label per case.
    CHECK(r.plots.at(0).series.back().labels.size() == 30);
    CHECK(r.plots.at(0).series.front().kind == PlotKind::Line);
}

TEST_CASE("P21 capability control chart design", "[proc_plots_snapstats][regression]") {
    Bench b;
    const auto none = nlohmann::json::object();
    // Specification example: Cpk 1.5 vs 1.0, alpha 0.1 % lower, power 90 % -> n = 60, about 10 % accepted at 1.0.
    auto r = b.ok("STATLETCONTROL", none);
    CHECK(r.scalars.at("n") == 60.0);
    CHECK(r.scalars.at("lcl") == Approx(1.1463).margin(0.002));
    CHECK(1.0 - r.scalars.at("power") == Approx(0.0996).margin(0.002));
    // Exact chi-square, binomial and Poisson values from SciPy.
    r = b.ok("STATLETCONTROL", none, {{"parameter", "Cp"}});
    CHECK(r.scalars.at("n") == 54.0);
    CHECK(r.scalars.at("lcl") == Approx(1.147436944482833).epsilon(1e-8));
    CHECK(r.scalars.at("power") == Approx(0.9010768810035154).epsilon(1e-8));
    r = b.ok("STATLETCONTROL", none, {{"parameter", "proportion"}, {"centerline", 0.05}, {"alternative", 0.2}, {"alpha", 0.01}, {"power", 0.8}});
    CHECK(r.scalars.at("n") == 44.0);
    CHECK(r.scalars.at("ucl") == Approx(6.0 / 44.0));
    CHECK(r.scalars.at("power") == Approx(0.8044168078398884).epsilon(1e-8));
    CHECK(r.scalars.at("false_alarm") == Approx(0.005860095760989729).epsilon(1e-6));
    r = b.ok("STATLETCONTROL", none, {{"parameter", "rate"}, {"centerline", 0.5}, {"alternative", 1.5}, {"alpha", 0.01}, {"power", 0.8}});
    CHECK(r.scalars.at("n") == 10.0);
    CHECK(r.scalars.at("ucl") == Approx(1.1));
    CHECK(b.fails("STATLETCONTROL", none, {{"max_n", 10}}));
}

TEST_CASE("P21 surface statlet fits the linear model by default", "[proc_plots_snapstats][regression]") {
    Bench b;
    b.num("X", {1, 2, 3, 4, 5, 6, 7, 8}).num("Y", {2, 1, 4, 3, 6, 5, 8, 7}).num("Z", {3.1, 2.9, 7.2, 6.8, 11.1, 10.7, 15.3, 14.6});
    // statsmodels OLS
    auto r = b.ok("STATLETSURFACE", {{"X", "X"}, {"Y", "Y"}, {"Z", "Z"}});
    CHECK(table(r, "coeffs").rows.size() == 3);
    CHECK(cell(table(r, "coeffs"), 1, 1) == Approx(0.78125).epsilon(1e-9));
    CHECK(r.scalars.at("r_squared") == Approx(0.9995502994059219).epsilon(1e-9));
    r = b.ok("STATLETSURFACE", {{"X", "X"}, {"Y", "Y"}, {"Z", "Z"}}, {{"x_power", 0.0}, {"z_power", 0.0}});
    CHECK(cell(table(r, "coeffs"), 1, 1) == Approx(0.418226171072).epsilon(1e-9));
    CHECK(r.scalars.at("r_squared") == Approx(0.9769988744113525).epsilon(1e-9));
}

TEST_CASE("P22/P24 impossible values are rejected or reported", "[proc_plots_snapstats][regression]") {
    Bench b;
    b.num("H", {10, 8}).num("L", {9, 9}).num("C", {9.5, 8.5}).num("Neg", {-1, 2}).num("Pos", {1, 2});
    CHECK(b.fails("HIGHLOWCLOSE", {{"High", "H"}, {"Low", "L"}, {"Close", "C"}}));
    CHECK(b.fails("STATLETOHLC", {{"Open", "C"}, {"High", "H"}, {"Low", "L"}, {"Close", "C"}}));
    CHECK(b.fails("TERNARYPLOT", {{"A", "Neg"}, {"B", "Pos"}, {"C", "Pos"}}));
    CHECK(b.fails("TORNADOPLOT", {{"Left", "Neg"}, {"Right", "Pos"}}));

    Bench m;
    m.text("St", {" CA ", "Bavaria", "tx"}).num("V", {1, 2, 3});
    const auto r = m.ok("USMAP", {{"Region", "St"}, {"Value", "V"}});
    CHECK(r.scalars.at("matched_states") == 2.0);
    CHECK(warns(r, "Bavaria"));
    // Cities need coordinates; the locations visualizer takes them.
    m.num("Lon", {-0.1, 11.6, 2.3}).num("Lat", {51.5, 48.1, 48.9});
    CHECK(m.ok("STATLETVISUALIZEUS2", {{"Region", "St"}, {"Value", "V"}, {"Longitude", "Lon"}, {"Latitude", "Lat"}}).scalars.at("matched") == 3.0);
}

TEST_CASE("P23 rows without an X value are dropped", "[proc_plots_snapstats][regression]") {
    Bench b;
    b.num("T", {10, kMissing, 30}).num("Y", {1, 2, 3});
    const auto r = b.ok("BASELINEPLOT", {{"Data", "Y"}, {"Time", "T"}});
    bool found = false;
    for (const auto& s : r.plots.at(0).series) found = found || s.x == std::vector<double>{10, 30};
    CHECK(found);
    CHECK(warns(r, "1 row"));
}

TEST_CASE("P24 tornado plot is ordered by the total of both sides", "[proc_plots_snapstats][regression]") {
    Bench b;
    b.text("Cand", {"Bush", "Carson", "Cruz", "Kasich", "Rubio", "Trump"});
    b.num("Men", {2, 2, 21, 6, 15, 45}).num("Women", {5, 5, 16, 6, 22, 34});
    const auto r = b.ok("TORNADOPLOT", {{"Left", "Men"}, {"Right", "Women"}, {"Labels", "Cand"}});
    const auto& l = r.plots.at(0).series.at(0).labels;
    CHECK(l == std::vector<std::string>{"Trump", "Cruz", "Rubio", "Kasich", "Bush", "Carson"});
    CHECK(r.scalars.at("max_total") == 79.0);
}

TEST_CASE("P26 bad option values are errors, not silently replaced", "[proc_plots_snapstats][regression]") {
    Bench b;
    b.num("X", {1, 2, 3, 4, 5, 6}).num("Y", {2, 1, 4, 3, 6, 5});
    CHECK(b.fails("HISTOGRAM", {{"Data", "X"}}, {{"bins", 100000}}));
    CHECK(b.fails("PROBPLOT", {{"Data", "X"}}, {{"distribution", "Cauchy2"}}));
    CHECK(b.fails("CUSTOMCHART", {{"X", "X"}, {"Y", "Y"}}, {{"chart_type", "area"}}));
    CHECK(b.fails("STATLETFRACTAL", nlohmann::json::object(), {{"type", "dragon"}}));
    CHECK(b.fails("SNAPONESAM", {{"Data", "X"}}, {{"confidence", 150.0}}));
    const auto r = b.ok("STATLETFRACTAL", nlohmann::json::object(), {{"type", "fern"}});
    for (const auto& row : table(r, "summary").rows) {
        const auto* s = std::get_if<std::string>(&row.at(0));
        REQUIRE(s);
        CHECK(s->find("Hausdorff") == std::string::npos);
    }
}

TEST_CASE("P27/P28 single values get no interval and no density", "[proc_plots_snapstats][regression]") {
    Bench b;
    b.num("Y", {1, 2, 3, 9}).text("G", {"a", "a", "a", "b"});
    const auto d = b.ok("MDIAMONDPLOT", {{"Data", "Y"}, {"Group", "G"}});
    CHECK(warns(d, "'b'"));
    const auto v = b.ok("STATLETMVIOLIN", {{"Data", "Y"}, {"Group", "G"}});
    CHECK(v.scalars.at("n_groups") == 1.0);
    CHECK(warns(v, "'b'"));
}

TEST_CASE("P35 the data viewer and profile honour the row selection", "[proc_plots_snapstats][regression]") {
    Bench b;
    b.num("X", {1, 2, 3, kMissing});
    b.req.excluded_rows = {0, 3};
    CHECK(b.ok("DATATABLE", nlohmann::json::object()).scalars.at("rows") == 2.0);
    const auto r = b.ok("BIGDATA", nlohmann::json::object());
    CHECK(r.scalars.at("missing_cells") == 0.0);
    CHECK(cell(table(r, "profile"), 0, 4) == Approx(2.5));
}

TEST_CASE("P37 long computations can be cancelled", "[proc_plots_snapstats][regression]") {
    Bench b;
    b.num("X", {1, 2, 3, 4, 5, 6}).num("Y", {2, 1, 4, 3, 6, 5}).num("Z", {1, 3, 2, 5, 4, 7});
    b.job.request_cancel();
    for (const char* id : {"STATLETTRIVARIATE", "STATLETKRIGING", "STATLETBIVARIATE", "SURFACEPLOT"}) {
        INFO(id);
        CHECK(b.fails(id, {{"X", "X"}, {"Y", "Y"}, {"Z", "Z"}}));
    }
}

TEST_CASE("PARETO covers the former proc_describe version", "[proc_plots_snapstats][regression]") {
    Bench b;
    b.text("Defect", {"scratch", "dent", "chip", "bend", "dent"}).num("N", {30, 20, 25, 25, 0});
    b.num("Neg", {30, -20, 25, 25, 0}).text("Txt", {"30", "20", "25", "25", "0"});
    REQUIRE(b.reg.contains("PARETOCHART"));
    for (const char* key : {"Count", "Counts"}) {
        INFO(key);
        const auto r = b.ok("PARETOCHART", {{"Category", "Defect"}, {key, "N"}});
        CHECK(r.warnings.empty());
        CHECK(r.scalars.at("num_categories") == 4.0);
        CHECK(r.scalars.at("top_category_pct") == Approx(30.0));
        const auto& t = table(r, "table");
        CHECK(str(t, 0, 1) == "scratch");
        CHECK(str(t, 1, 1) == "bend");  // 25-25 tie: alphabetical
        CHECK(str(t, 2, 1) == "chip");
        CHECK(str(t, 3, 1) == "dent");
        CHECK(b.fails("PARETO", {{"Category", "Defect"}, {key, "Neg"}}));
        CHECK(b.fails("PARETO", {{"Category", "Defect"}, {key, "Txt"}}));
    }
}

TEST_CASE("P7 exports only ever write .csv files", "[proc_plots_snapstats][regression]") {
    const auto dir = std::filesystem::temp_directory_path() / "st_plots_export_paths";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const std::string d = dir.generic_string() + "/";
    Bench b;
    b.num("x", {1, 2});
    for (const char* id : {"PYTHON_EXCHANGE", "R_EXCHANGE"}) {
        for (const char* name : {"run.bat", "a", "a.csv.bat", ".csv", "a.csv:x.csv", "a.txt:s.csv", "a.csv.", "a.csv ", "con.csv", "NUL.x.csv",
                                 "com1 .csv", "LPT9.csv", "sub./a.csv", "aux/a.csv", "a\n.csv", "a?.csv", ""}) {
            INFO(id << " " << name);
            const auto r = b.run(id, nlohmann::json::object(), {{"path", d + name}});
            REQUIRE_FALSE(r.has_value());
            CHECK(r.error().code == st::core::ErrorCode::InvalidArgument);
        }
        CHECK(b.fails(id, nlohmann::json::object(), {{"path", "//?/" + d + "a.csv"}}));
        CHECK(b.fails(id, nlohmann::json::object(), {{"path", "c:a.csv"}}));
        CHECK(b.fails(id, nlohmann::json::object(), {{"dataframe", "con"}}));
    }
    CHECK(std::filesystem::is_empty(dir));

    // Somebody else's .part file survives, and no temporary file is left.
    std::ofstream(dir / "Out.CSV.part") << "keep";
    b.ok("PYTHON_EXCHANGE", nlohmann::json::object(), {{"path", d + "Out.CSV"}});
    b.ok("PYTHON_EXCHANGE", nlohmann::json::object(), {{"path", d + "Out.CSV"}});
    CHECK(slurp(dir / "Out.CSV") == "x\n1\n2\n");
    CHECK(slurp(dir / "Out.CSV.part") == "keep");
    CHECK(std::distance(std::filesystem::directory_iterator(dir), std::filesystem::directory_iterator()) == 2);
    std::filesystem::remove_all(dir);

    for (const char* id : {"PYTHON_EXCHANGE", "R_EXCHANGE", "PYTHON_EXEC", "R_EXEC"}) {
        const auto tags = b.reg.find(id)->metadata().tags;
        CHECK(std::count(tags.begin(), tags.end(), "side-effects") == 1);
    }
}

TEST_CASE("P10 sample sizes for the other parameters", "[proc_plots_snapstats][regression]") {
    Bench b;
    using J = nlohmann::json;
    auto n = [&](J o) {
        INFO(o.dump());
        const auto r = b.run("STATLETSAMSIZE", J::object(), o);
        INFO((r ? std::string() : r.error().message));
        REQUIRE(r.has_value());
        REQUIRE_FALSE(r->plots.at(0).series.at(0).x.empty());
        return r->scalars.at("n");
    };
    // Documented example: estimated Cpk 1.33, relative error 10 %, 95 % confidence -> 154.
    CHECK(n({{"parameter", "Cpk"}, {"null_value", 1.33}, {"relative_error", 10.0}}) == 154.0);
    // The rest: the documented formulas evaluated with SciPy.
    CHECK(n({{"parameter", "Cp"}}) == 139.0);
    CHECK(n({{"parameter", "Cpm"}}) == 129.0);
    CHECK(n({{"parameter", "Cpm"}, {"shift", 0.5}}) == 123.0);
    CHECK(n({{"parameter", "Cpm"}, {"shift", 1.0}}) == 94.0);
    CHECK(n({{"parameter", "sigma"}, {"sigma", 3.0}, {"delta", 1.0}, {"power", 0.9}}) == 63.0);
    CHECK(n({{"parameter", "sigma"}, {"sigma", 3.0}, {"delta", 1.0}, {"power", 0.9}, {"alternative", "upper"}}) == 53.0);
    CHECK(n({{"parameter", "sigma"}, {"sigma", 3.0}, {"delta", 1.0}, {"power", 0.9}, {"alternative", "lower"}}) == 27.0);
    CHECK(n({{"parameter", "sigma"}, {"sigma", 3.0}, {"delta", 0.5}, {"goal", "absolute error"}}) == 95.0);
    CHECK(n({{"parameter", "proportion"}, {"null_value", 0.3}, {"delta", 0.15}, {"power", 0.9}}) == 112.0);
    CHECK(n({{"parameter", "proportion"}, {"null_value", 0.3}, {"delta", 0.15}, {"power", 0.9}, {"alternative", "upper"}}) == 93.0);
    CHECK(n({{"parameter", "proportion"}, {"null_value", 0.3}, {"delta", 0.05}, {"goal", "absolute error"}}) == 364.0);
    CHECK(n({{"parameter", "rate"}, {"null_value", 2.0}, {"delta", 0.5}, {"power", 0.9}}) == 95.0);
    CHECK(n({{"parameter", "rate"}, {"null_value", 2.0}, {"relative_error", 12.5}, {"goal", "relative error"}}) == 139.0);
    CHECK(n({{"parameter", "sigma ratio"}, {"delta", 0.5}, {"power", 0.9}}) == 65.0);
    CHECK(n({{"parameter", "sigma ratio"}, {"delta", 0.5}, {"goal", "absolute error"}}) == 26.0);
    CHECK(n({{"parameter", "two proportions"}, {"null_value", 0.3}, {"delta", 0.1}, {"power", 0.9}}) == 439.0);
    CHECK(n({{"parameter", "two proportions"}, {"null_value", 0.3}, {"delta", 0.1}, {"goal", "absolute error"}}) == 162.0);
    CHECK(n({{"parameter", "two rates"}, {"null_value", 2.0}, {"delta", 0.5}, {"power", 0.9}}) == 163.0);
    CHECK(n({{"parameter", "two rates"}, {"null_value", 2.0}, {"delta", 0.5}, {"goal", "absolute error"}}) == 62.0);
    CHECK(n({{"parameter", "several means"}, {"samples", 4}, {"sigma", 3.0}, {"delta", 3.0}, {"power", 0.9}}) == 30.0);
    CHECK(n({{"parameter", "several means"}, {"samples", 4}, {"sigma", 3.0}, {"delta", 2.0}, {"goal", "absolute error"}}) == 31.0);
    CHECK(n({{"parameter", "correlation"}, {"null_value", 0.0}, {"delta", 0.3}, {"power", 0.9}}) == 111.0);
    CHECK(n({{"parameter", "correlation"}, {"null_value", 0.5}, {"delta", 0.2}, {"power", 0.9}}) == 186.0);
    CHECK(n({{"parameter", "correlation"}, {"null_value", 0.5}, {"delta", 0.1}, {"goal", "absolute error"}}) == 247.0);
    const auto r = b.ok("STATLETSAMSIZE", J::object(), {{"parameter", "proportion"}, {"null_value", 0.3}, {"delta", 0.15}, {"power", 0.9}});
    CHECK(r.scalars.at("achieved_power") == Approx(0.9055049230319402).epsilon(1e-9));

    // Long scan: scipy.stats.binom evaluated for every n from 1.
    CHECK(n({{"parameter", "proportion"}, {"null_value", 0.5}, {"delta", 0.01}, {"power", 0.9}}) == 26289.0);
    CHECK(b.fails("STATLETSAMSIZE", J::object(), {{"parameter", "rate"}, {"null_value", 1e6}, {"delta", 0.01}}));
    CHECK(b.fails("STATLETSAMSIZE", J::object(), {{"parameter", "proportion"}}));  // no null hypothesis
    CHECK(b.fails("STATLETSAMSIZE", J::object(), {{"parameter", "proportion"}, {"null_value", 0.3}, {"delta", 0.8}}));
    CHECK(b.fails("STATLETSAMSIZE", J::object(), {{"parameter", "sigma"}, {"sigma", 1.0}, {"delta", 2.0}, {"alternative", "lower"}}));
    CHECK(b.fails("STATLETSAMSIZE", J::object(), {{"parameter", "correlation"}, {"null_value", 0.0}, {"goal", "relative error"}}));
    CHECK(b.fails("STATLETSAMSIZE", J::object(), {{"parameter", "nonsense"}}));
}

TEST_CASE("P21 surface LOWESS smooth", "[proc_plots_snapstats][regression]") {
    Bench b;
    std::vector<double> x, y, z, plane;
    for (int i = 0; i < 30; ++i) {
        x.push_back((i * 7) % 30 / 3.0);
        y.push_back((i * 11) % 29 / 2.0);
        z.push_back(std::sin(x.back() / 2.0) + 0.1 * y.back());
        plane.push_back(1.0 + 2.0 * x.back() - 0.5 * y.back());
    }
    b.num("X", x).num("Y", y).num("Z", z).num("P", plane);
    auto r = b.ok("STATLETSURFACE", {{"X", "X"}, {"Y", "Y"}, {"Z", "Z"}}, {{"lowess", true}, {"window", 40.0}});
    const auto& m = plot(r, "lowess").matrix;
    // numpy.linalg.lstsq on the weighted local problem
    CHECK(m[0][0] == Approx(0.01642199713434187).epsilon(1e-9));
    CHECK(m[17][17] == Approx(0.1891085825970991).epsilon(1e-9));
    CHECK(m[4][9] == Approx(0.7440875305150615).epsilon(1e-9));
    // A plane is reproduced exactly.
    r = b.ok("STATLETSURFACE", {{"X", "X"}, {"Y", "Y"}, {"Z", "P"}}, {{"lowess", true}});
    CHECK(plot(r, "lowess").matrix[17][0] == Approx(1.0 - 0.5 * *std::max_element(y.begin(), y.end())).epsilon(1e-9));
    CHECK(b.ok("STATLETSURFACE", {{"X", "X"}, {"Y", "Y"}, {"Z", "Z"}}).plots.size() == 1);
}

TEST_CASE("TERNARYPLOT summary counts the mixtures", "[proc_plots_snapstats][regression]") {
    Bench b;
    b.num("A", {1, 2, 3, 0}).num("B", {1, 0, 2, 0}).num("C", {2, 2, 1, 0});
    const auto r = b.ok("TERNARYPLOT", {{"A", "A"}, {"B", "B"}, {"C", "C"}});
    CHECK(r.scalars.at("n") == 3.0);  // the last row sums to 0
    CHECK(r.analysis_summary.find("of 3 mixtures") != std::string::npos);
}
