// Map procedures, sunflower plot, optimal powers and sample sizes for unequal samples. Expected values come from the
// specifications, from the sources of the map data, or from SciPy, statsmodels and pyproj.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "../../libs/proc_plots_snapstats/src/maps.hpp"
#include "st/core/job.hpp"
#include "st/engine/registry.hpp"
#include "st/model/column.hpp"
#include "st/model/datasheet.hpp"
#include "st/proc/plots_snapstats.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <vector>

using Catch::Approx;
using namespace st::engine;
using namespace st::model;
using J = nlohmann::json;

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
    st::core::Result<ProcedureOutput> run(const std::string& id, const J& inputs, J options = J::object()) {
        req.inputs.clear();
        for (auto& [k, v] : inputs.items()) req.inputs[k] = v.get<std::string>();
        req.options = std::move(options);
        return execute_procedure(*reg.find(id), db, req, job);
    }
    ProcedureOutput ok(const std::string& id, const J& inputs, J options = J::object()) {
        INFO(id << " " << options.dump());
        auto r = run(id, inputs, std::move(options));
        INFO((r ? std::string() : r.error().message));
        REQUIRE(r.has_value());
        return *r;
    }
    std::string error(const std::string& id, const J& inputs, J options = J::object()) {
        const auto r = run(id, inputs, std::move(options));
        return r ? std::string() : r.error().message;
    }
};

bool warns(const ProcedureOutput& r, const std::string& what) {
    return std::any_of(r.warnings.begin(), r.warnings.end(), [&](const auto& w) { return w.find(what) != std::string::npos; });
}

std::string str(const CellValue& c) { return std::holds_alternative<std::string>(c) ? std::get<std::string>(c) : std::string(); }
double dbl(const CellValue& c) { return std::holds_alternative<double>(c) ? std::get<double>(c) : kMissing; }

const PlotShape* shape(const PlotSpec& p, const std::string& name) {
    const auto it = std::find_if(p.shapes.begin(), p.shapes.end(), [&](const auto& s) { return s.name.starts_with(name); });
    return it == p.shapes.end() ? nullptr : &*it;
}

bool inside(const PlotShape& s, double x, double y) {
    bool in = false;
    for (const auto& r : s.rings) {
        for (std::size_t i = 0, j = r.size() - 2; i < r.size(); j = i, i += 2) {
            if ((r[i + 1] > y) != (r[j + 1] > y) && x < (r[j] - r[i]) * (y - r[i + 1]) / (r[j + 1] - r[i + 1]) + r[i]) in = !in;
        }
    }
    return in;
}

struct TempDir {
    std::filesystem::path path = std::filesystem::temp_directory_path() / ("st_maps_" + std::to_string(std::random_device{}()));
    TempDir() { std::filesystem::create_directories(path); }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    std::string write(const std::string& name, const std::string& data) const {
        std::ofstream(path / name, std::ios::binary) << data;
        return (path / name).string();
    }
};

}  // namespace

// ---- Sunflower plot -----------------------------------------------------------------------------------------
TEST_CASE("Sunflower cells are the nearest hexagon centres", "[proc_plots_snapstats][sunflower]") {
    std::mt19937 gen(7);
    std::vector<double> x, y;
    for (int i = 0; i < 3000; ++i) {
        const double a = gen() / 4294967296.0, b = gen() / 4294967296.0;
        x.push_back(100.0 + 40.0 * a * a);
        y.push_back(-3.0 + 0.5 * b * a);
    }
    Bench b;
    b.num("X", x).num("Y", y);
    const int bins = 10;
    const auto r = b.ok("SUNFLOWERPLOT", {{"X", "X"}, {"Y", "Y"}}, {{"bins", bins}});

    // Brute force: a grid of 10 x 10 centres over the range of the data, every second row shifted by half a cell.
    const auto [x0, x1] = std::minmax_element(x.begin(), x.end());
    const auto [y0, y1] = std::minmax_element(y.begin(), y.end());
    const double dx = (*x1 - *x0) / (bins - 0.5), dy = (*y1 - *y0) / (bins - 1.0);
    std::map<std::pair<long, long>, std::int64_t> want;
    for (std::size_t i = 0; i < x.size(); ++i) {
        double best = 1e300, cx = 0.0, cy = 0.0;
        for (int row = 0; row < bins; ++row) {
            for (int col = 0; col < bins; ++col) {
                const double px = *x0 + (col + 0.5 * (row % 2)) * dx, py = *y0 + row * dy;
                const double d = std::hypot((x[i] - px) / dx, (y[i] - py) / dy * std::sqrt(0.75));
                if (d < best) best = d, cx = px, cy = py;
            }
        }
        ++want[{std::lround(cx * 1e6), std::lround(cy * 1e6)}];
    }
    const auto& t = r.tables.at(0);
    REQUIRE(t.rows.size() == want.size());
    std::int64_t total = 0;
    for (const auto& row : t.rows) {
        const auto n = std::get<std::int64_t>(row[2]);
        CHECK(want.at({std::lround(dbl(row[0]) * 1e6), std::lround(dbl(row[1]) * 1e6)}) == n);
        total += n;
    }
    CHECK(total == 3000);

    // Each flower is a hexagon around its centre with its rays inside.
    for (const auto& s : r.plots.at(0).shapes) {
        REQUIRE(s.rings.size() == 1);
        REQUIRE(s.rings[0].size() == 12);
        for (std::size_t k = 0; k + 3 < s.rays.size(); k += 4) CHECK(inside(s, s.rays[k + 2], s.rays[k + 3]));
    }
}

TEST_CASE("Sunflower petals follow the documented classes", "[proc_plots_snapstats][sunflower]") {
    // Well separated points with known multiplicity
    const std::vector<int> count = {1, 2, 3, 10, 11, 94, 95, 658, 659};
    std::vector<double> x, y;
    for (std::size_t k = 0; k < count.size(); ++k) {
        for (int i = 0; i < count[k]; ++i) {
            x.push_back(static_cast<double>(k));
            y.push_back(static_cast<double>(k));
        }
    }
    Bench b;
    b.num("X", x).num("Y", y);
    auto r = b.ok("SUNFLOWERPLOT", {{"X", "X"}, {"Y", "Y"}});
    // observations -> petals and observations per petal (specification: 1, 7, 49, 343; rounded)
    const std::map<std::int64_t, std::pair<std::int64_t, std::int64_t>> want = {
        {3, {3, 1}}, {10, {10, 1}}, {11, {2, 7}}, {94, {13, 7}}, {95, {2, 49}}, {658, {13, 49}}, {659, {2, 343}}};
    REQUIRE(r.tables.at(0).rows.size() == 9);
    std::size_t flowers = 0;
    for (const auto& row : r.tables.at(0).rows) {
        const auto n = std::get<std::int64_t>(row[2]);
        if (n < 3) {
            CHECK(std::holds_alternative<std::monostate>(row[3]));
            continue;
        }
        CHECK(std::get<std::int64_t>(row[3]) == want.at(n).first);
        CHECK(std::get<std::int64_t>(row[4]) == want.at(n).second);
        const auto* s = shape(r.plots.at(0), std::to_string(n) + " obs");
        REQUIRE(s);
        CHECK(s->rays.size() == 4 * static_cast<std::size_t>(want.at(n).first));
        CHECK(s->rays[0] == Approx(s->rays[2]).margin(1e-12));  // the first petal points up
        CHECK(s->rays[3] > s->rays[1]);
        ++flowers;
    }
    CHECK(flowers == 7);
    CHECK(r.plots.at(0).series.at(0).x.size() == 3);  // 1 + 2 single observations
    CHECK(r.plots.at(0).legend.size() == 4);
    CHECK(r.scalars.at("max_cell_count") == 659.0);

    r = b.ok("SUNFLOWERPLOT", {{"X", "X"}, {"Y", "Y"}}, {{"min_frequency", 11}});
    CHECK(r.scalars.at("sunflowers") == 5.0);
    CHECK(r.plots.at(0).series.at(0).x.size() == 16);
    const auto a = b.ok("SUNFLOWERPLOT", {{"X", "X"}, {"Y", "Y"}}, {{"randomize_angles", true}});
    CHECK(a.plots.at(0).shapes[0].rays[0] != a.plots.at(0).shapes[0].rays[2]);
    CHECK(a.plots.at(0).shapes[0].rays == b.ok("SUNFLOWERPLOT", {{"X", "X"}, {"Y", "Y"}}, {{"randomize_angles", true}}).plots.at(0).shapes[0].rays);
}

TEST_CASE("Sunflower plot of odd data", "[proc_plots_snapstats][sunflower]") {
    Bench b;
    b.num("C", {5, 5, 5, 5}).num("Z", {0, 0, 0, 0}).num("Y", {1, 2, 3, 4}).num("Big", {-1.7e308, 1.7e308, 0, 1}).num("Tiny", {1e-320, 2e-320, 3e-320, 4e-320});
    for (const char* x : {"C", "Z", "Big", "Tiny"}) {
        for (const char* y : {"C", "Z", "Y", "Big"}) {
            INFO(x << " " << y);
            const auto r = b.ok("SUNFLOWERPLOT", {{"X", x}, {"Y", y}}, {{"min_frequency", 1}});
            std::int64_t n = 0;
            for (const auto& row : r.tables.at(0).rows) n += std::get<std::int64_t>(row[2]);
            CHECK(n == 4);
            for (const auto& s : r.plots.at(0).shapes) for (const double v : s.rays) CHECK_FALSE(std::isnan(v));
        }
    }
}

// ---- Names --------------------------------------------------------------------------------------------------
TEST_CASE("Map names are matched in several spellings", "[proc_plots_snapstats][maps]") {
    Bench b;
    b.text("US", {" n. dakota", "NEW york", "d.c.", "Washington DC", "wa", "Cascadia"}).num("V", {1, 2, 3, 4, 5, 6});
    auto r = b.ok("USMAP", {{"Region", "US"}, {"Value", "V"}});
    CHECK(r.scalars.at("matched_states") == 4.0);  // North Dakota, New York, D.C. (twice, first row used), Washington
    CHECK(warns(r, "more than once"));
    const auto* t = r.find_table("unmatched");
    REQUIRE(t);
    REQUIRE(t->rows.size() == 1);
    CHECK(str(t->rows[0][0]) == "Cascadia");
    CHECK(warns(r, "Cascadia"));

    Bench w;
    w.text("Country", {"C\xC3\xB4te d'Ivoire", "Ivory Coast", "USA", "U.K.", "Bahamas, The", "DE", "Hungary", "Atlantis"}).num("V", {1, 2, 3, 4, 5, 6, 7, 8});
    r = w.ok("STATLETVISUALIZEUS", {{"Region", "Country"}, {"Value", "V"}});
    CHECK(r.scalars.at("matched") == 6.0);
    CHECK(r.scalars.at("unmatched") == 1.0);
    CHECK(r.analysis_summary.find("World") != std::string::npos);

    Bench f;
    f.text("Dep", {"01", "2A", "PARIS", "Bouches du Rhone", "C\xC3\xB4te-d'Or"}).num("V", {1, 2, 3, 4, 5});
    r = f.ok("STATLETUSMAP", {{"Region", "Dep"}, {"Value", "V"}});
    CHECK(r.scalars.at("matched") == 5.0);
    CHECK(r.analysis_summary.find("French") != std::string::npos);
    CHECK_FALSE(f.error("STATLETUSMAP", {{"Region", "Dep"}, {"Value", "V"}}, {{"map", "US states"}}).empty());
}

TEST_CASE("The built-in outlines contain known places", "[proc_plots_snapstats][maps]") {
    // Coordinates from the U.S. Gazetteer and Natural Earth place names; pairs of place and region.
    Bench b;
    b.text("City", {"Denver, CO", "Atlanta, Georgia", "Anchorage, AK", "Boise, ID", "Chicago (Illinois)", "Houston TX"}).num("V", {1, 2, 3, 4, 5, 6});
    const std::vector<std::string> state = {"Colorado", "Georgia", "Alaska", "Idaho", "Illinois", "Texas"};
    auto r = b.ok("STATLETVISUALIZEUS2", {{"Region", "City"}, {"Value", "V"}});
    REQUIRE(r.scalars.at("matched") == 6.0);
    auto check = [](const PlotSpec& p, const std::vector<std::string>& regions) {
        const auto& s = p.series.back();
        for (std::size_t i = 0; i < s.x.size(); ++i) {
            const auto k = static_cast<std::size_t>(s.z[i]) - 1;  // the value tells the row
            INFO(regions.at(k));
            const auto* outline = shape(p, regions.at(k));
            REQUIRE(outline);
            CHECK(inside(*outline, s.x[i], s.y[i]));
        }
    };
    check(r.plots.at(0), state);
    for (const char* projection : {"equirectangular", "mercator", "gall stereographic", "lambert conformal conic"}) {
        check(b.ok("STATLETVISUALIZEUS2", {{"Region", "City"}, {"Value", "V"}}, {{"projection", projection}}).plots.at(0), state);
    }

    Bench w;
    w.text("City", {"Budapest", "Nairobi", "Madrid, Spain", "Paris, France", "S\xC3\xA3o Paulo", "Ulaanbaatar"}).num("V", {1, 2, 3, 4, 5, 6});
    r = w.ok("STATLETVISUALIZEUS2", {{"Region", "City"}, {"Value", "V"}}, {{"map", "World"}});
    CHECK(r.scalars.at("matched") == 6.0);
    check(r.plots.at(0), {"Hungary", "Kenya", "Spain", "France", "Brazil", "Mongolia"});
}

TEST_CASE("Ambiguous cities are not placed at a guess", "[proc_plots_snapstats][maps]") {
    Bench b;
    b.text("City", {"Springfield", "Portland", "Portland, ME", "Gotham", "Miami, FL"}).num("V", {1, 2, 3, 4, 5});
    const J in = {{"Region", "City"}, {"Value", "V"}};
    auto r = b.ok("STATLETVISUALIZEUS2", in);
    CHECK(r.scalars.at("matched") == 2.0);
    CHECK(r.scalars.at("unmatched") == 3.0);
    CHECK(warns(r, "Springfield"));
    r = b.ok("STATLETVISUALIZEUS2", in, {{"ambiguous_cities", "use largest city"}});
    CHECK(r.scalars.at("matched") == 4.0);
    CHECK(warns(r, "Portland = OR"));
    CHECK(warns(r, "Gotham"));
}

// ---- Classes and brushing -----------------------------------------------------------------------------------
TEST_CASE("Demographic map classes, weights and labels", "[proc_plots_snapstats][maps]") {
    Bench b;
    b.text("S", {"AL", "AK", "AZ", "AR", "CA"}).num("V", {10, 20, 20.5, 30, 45}).num("W", {1, 2, 4, 8, 16}).text("L", {"low", "middle"});
    b.text("Party", {"D", "R", "R", "D", "I"}).num("K", {3, 1, 1, 2, 7});
    const J in = {{"Region", "S"}, {"Value", "V"}, {"Weights", "W"}, {"Labels", "L"}};
    auto r = b.ok("USMAP", in, {{"class_from", 10.0}, {"class_to", 40.0}, {"class_by", 10.0}});
    const auto* t = r.find_table("frequencies");
    REQUIRE(t);
    REQUIRE(t->rows.size() == 3);  // [10, 20], (20, 30], (30, 40]; 45 lies outside
    CHECK(str(t->rows[0][0]) == "low");
    CHECK(std::get<std::int64_t>(t->rows[0][1]) == 2);
    CHECK(dbl(t->rows[0][2]) == 3.0);
    CHECK(std::get<std::int64_t>(t->rows[1][1]) == 2);
    CHECK(dbl(t->rows[1][2]) == 12.0);
    CHECK(std::get<std::int64_t>(t->rows[2][1]) == 0);
    CHECK(warns(r, "outside"));
    CHECK(shape(r.plots.at(0), "Alabama")->fill == shape(r.plots.at(0), "Alaska")->fill);
    CHECK(shape(r.plots.at(0), "Alabama")->fill != shape(r.plots.at(0), "Arkansas")->fill);
    CHECK(shape(r.plots.at(0), "California")->fill.empty());

    r = b.ok("USMAP", {{"Region", "S"}, {"Value", "Party"}});
    CHECK(r.scalars.at("categories") == 3.0);
    r = b.ok("USMAP", {{"Region", "S"}, {"Value", "K"}});  // integers 1 to 7: discrete
    CHECK(r.scalars.at("categories") == 7.0);
    r = b.ok("USMAP", J::object());
    CHECK(r.find_table("identifiers")->rows.size() == 51);
    CHECK_FALSE(b.error("USMAP", {{"Region", "S"}, {"Value", "V"}}, {{"class_by", 1e-9}}).empty());
    CHECK_FALSE(b.error("USMAP", {{"Region", "S"}, {"Value", "Party"}}, {{"data_type", "continuous"}}).empty());
    CHECK_FALSE(b.error("USMAP", {{"Region", "S"}}).empty());

    // Brushing: the default cutoff lies midway, (10 + 45) / 2; the cutoff itself is blue.
    r = b.ok("STATLETUSMAP", {{"Region", "S"}, {"Value", "V"}});
    CHECK(r.scalars.at("cutoff") == 27.5);
    CHECK(r.scalars.at("blue_regions") == 3.0);
    r = b.ok("STATLETUSMAP", {{"Region", "S"}, {"Value", "V"}}, {{"cutoff", 20.0}});
    CHECK(r.scalars.at("blue_regions") == 2.0);
    CHECK(r.scalars.at("red_regions") == 3.0);
}

// ---- Time slices --------------------------------------------------------------------------------------------
TEST_CASE("Map visualizer data structures", "[proc_plots_snapstats][maps]") {
    Bench b;
    b.text("Name", {"Utah", "Iowa", "Utah", "Iowa"}).num("Y", {1, 2, 3, 4}).num("T", {2000, 2000, 2010, 2010});
    b.num("Utah", {1, 3}).num("Iowa", {2, 4}).num("Time", {2000, 2010});
    b.text("Id", {"Utah", "Iowa"}).num("2000", {1, 2}).num("2010", {3, 4});
    const J one = {{"Region", "Name"}, {"Value", "Y"}, {"Slicer", "T"}}, two = {{"Columns", "Utah,Iowa"}, {"Slicer", "Time"}}, three = {{"Region", "Id"}, {"Columns", "2000,2010"}};
    for (const auto& in : {one, two, three}) {
        for (const char* id : {"STATLETVISUALIZEUS", "STATLETVISUALIZEUS2"}) {
            const auto r = b.ok(id, in, {{"slice", "2010"}, {"map", "US states"}});
            CHECK(r.scalars.at("slices") == 2.0);
            CHECK(r.scalars.at("mean") == 3.5);
            CHECK(b.ok(id, in, {{"map", "US states"}}).scalars.at("mean") == 1.5);
        }
    }
    CHECK(b.error("STATLETVISUALIZEUS", one, {{"slice", "1999"}}).find("2000 to 2010") != std::string::npos);
    CHECK_FALSE(b.error("STATLETVISUALIZEUS", {{"Region", "Name"}}).empty());
    CHECK_FALSE(b.error("STATLETVISUALIZEUS", {{"Region", "Name"}, {"Value", "Name"}}).empty());

    // Bubble sizes between 3 and 15 px over all slices: value 1 -> 3, 4 -> 15; 3 -> 11.
    const auto r = b.ok("STATLETVISUALIZEUS2", one, {{"slice", "2010"}, {"highlight", "increases"}, {"highlight_increase", 150.0}});
    REQUIRE(r.plots.at(0).series.size() == 2);  // Utah + 200 %, Iowa + 100 %
    CHECK(r.plots.at(0).series[1].size.at(0) == Approx(11.0));
    CHECK(r.plots.at(0).series[0].size.at(0) == Approx(15.0));
}

TEST_CASE("Map visualizer replaces and smooths values", "[proc_plots_snapstats][maps]") {
    const std::size_t n = 12;
    const std::vector<double> y = {3, 5, 4, 8, 6, 9, 30, 11, 10, 14, 12, 15};
    // statsmodels.nonparametric.lowess(frac=5/12, it=0 and 1, delta=0)
    const std::vector<double> lowess = {3.200561784187, 4.232825361658, 5.431552587646, 6.282136894825, 7.431552587646, 14.153589315526, 18.547579298831, 16.153589315526, 11.431552587646, 12.282136894825, 13.431786897074, 14.452858057855};
    const std::vector<double> robust = {3.206094461603, 4.237896631564, 5.435815327622, 6.26359872952, 7.114203817561, 9.0, 10.0, 11.0, 11.114203817561, 12.263605569412, 13.431652608838, 14.474613520438};
    std::vector<double> t(n), square(n);
    for (std::size_t i = 0; i < n; ++i) {
        t[i] = static_cast<double>(i + 1);
        square[i] = t[i] * t[i];
    }
    Bench b;
    auto holes = square;
    holes[4] = holes[7] = kMissing;  // both neighbours on each side; and one more hole two steps away
    auto edge = square;
    edge[0] = kMissing;
    b.text("S", std::vector<std::string>(n, "Ohio")).num("T", t).num("Y", y).num("H", holes).num("E", edge);
    const auto at = [&](const char* col, std::size_t slice, J o) {
        o["slice"] = std::to_string(slice + 1);
        return b.ok("STATLETVISUALIZEUS", {{"Region", "S"}, {"Value", col}, {"Slicer", "T"}}, o).scalars.at("mean");
    };
    for (std::size_t i = 0; i < n; ++i) {
        CHECK(at("Y", i, {{"smoothing", "lowess"}, {"smoother_width", 5}}) == Approx(lowess[i]).epsilon(1e-9));
        CHECK(at("Y", i, {{"smoothing", "robust lowess"}, {"smoother_width", 5}}) == Approx(robust[i]).epsilon(1e-9));
    }
    CHECK(at("Y", 6, {{"smoothing", "running means"}, {"smoother_width", 3}}) == Approx(50.0 / 3.0));
    // (1,3), (2,5), (3,4) by least squares: 3 + t / 2
    CHECK(at("Y", 0, {{"smoothing", "running lines"}, {"smoother_width", 3}}) == Approx(3.5));
    // A quadratic trend is reproduced from four neighbours, a linear one from the two that follow: 2 * 4 - 9.
    CHECK(at("H", 4, {{"missing_values", "interpolation"}}) == Approx(25.0));
    CHECK(at("H", 7, {{"missing_values", "interpolation"}}) == Approx(64.0));
    CHECK(at("E", 0, {{"missing_values", "interpolation"}}) == Approx(-1.0));
    CHECK(at("H", 4, {{"missing_values", "same as previous"}}) == 16.0);
    CHECK(b.ok("STATLETVISUALIZEUS", {{"Region", "S"}, {"Value", "H"}, {"Slicer", "T"}}, {{"slice", "5"}}).scalars.at("matched") == 0.0);
}

TEST_CASE("Maps of extreme values", "[proc_plots_snapstats][maps]") {
    Bench b;
    b.text("S", {"CA", "TX", "NY", "FL"}).num("Wide", {-1.7e308, 1.7e308, 0, 1}).num("Same", {2, 2, 2, 2}).num("Tiny", {1e-320, 2e-320, 3e-320, 4e-320});
    for (const char* v : {"Wide", "Same", "Tiny"}) {
        INFO(v);
        const auto r = b.ok("STATLETVISUALIZEUS", {{"Region", "S"}, {"Value", v}});
        CHECK_FALSE(shape(r.plots.at(0), "Texas")->fill.empty());
        const auto q = b.ok("STATLETVISUALIZEUS2", {{"Region", "S"}, {"Value", v}});
        for (const double size : q.plots.at(0).series.back().size) CHECK((size >= 3.0 && size <= 15.0));
        (void)b.run("USMAP", {{"Region", "S"}, {"Value", v}});
    }
    CHECK(shape(b.ok("STATLETVISUALIZEUS", {{"Region", "S"}, {"Value", "Wide"}}).plots.at(0), "Texas")->fill == "#FF0000");
}

// ---- Coordinates, projections, files ------------------------------------------------------------------------
TEST_CASE("Map projections agree with pyproj", "[proc_plots_snapstats][maps]") {
    Bench b;
    b.text("P", {"west", "east"}).num("V", {1, 2}).num("Lon", {-122.4, -74.0}).num("Lat", {37.8, 40.7});
    const J in = {{"Region", "P"}, {"Value", "V"}, {"Longitude", "Lon"}, {"Latitude", "Lat"}};
    const auto place = [&](const char* projection) {
        const auto r = b.ok("STATLETVISUALIZEUS2", in, {{"projection", projection}, {"map", "US states"}});
        const auto& s = r.plots.at(0).series.at(0);  // larger bubble first
        return std::vector<double>{s.x.at(1), s.y.at(1), s.x.at(0), s.y.at(0)};
    };
    // Proj(proj='aea' / 'lcc', lat_1=22.8018, lat_2=49.3697, lat_0=36.0858, lon_0=-98.1888, R=1), in degrees
    const std::vector<double> albers = {-18.438065943750793, 4.005343478322537, 17.70778293902712, 6.891950035933237};
    const std::vector<double> lambert = {-18.42686721488098, 3.9948122583967356, 17.70845314003348, 6.727843245041798};
    const auto a = place("albers conic"), l = place("lambert conformal conic");
    for (std::size_t i = 0; i < 4; ++i) {
        CHECK(a[i] == Approx(albers[i]).epsilon(1e-9));
        CHECK(l[i] == Approx(lambert[i]).epsilon(1e-9));
    }
    Bench w;
    w.text("P", {"Paris"}).num("V", {1}).num("Lon", {2.35}).num("Lat", {48.85});
    const auto r = w.ok("STATLETVISUALIZEUS2", in, {{"projection", "mercator"}, {"map", "World"}});
    CHECK(r.plots.at(0).series.at(0).x.at(0) == Approx(2.35));
    CHECK(r.plots.at(0).series.at(0).y.at(0) == Approx(56.139744336388034).epsilon(1e-9));
}

TEST_CASE("Cylindrical projections agree with PROJ", "[proc_plots_snapstats][maps]") {
    // PROJ 9.5.1 through pyproj 3.7.2, R=1, converted to degrees. PROJ draws `gall` with x = lon / sqrt 2; here the
    // scale is x = lon, so both coordinates are sqrt 2 times those of PROJ.
    const std::vector<double> lon = {2.35, -122.4, 151.2, 20.0}, lat = {48.85, 37.8, -33.9, 80.0};
    const std::vector<double> gall_x = {1.6617009357883867, -86.54987001723343, 106.91454531540599, 14.142135623730951};
    const std::vector<double> gall_y = {44.42005968630431, 33.487852685828024, -29.810213416115506, 82.07234645480631};
    Bench b;
    b.text("P", {"a", "b", "c", "d"}).num("V", {4, 3, 2, 1}).num("Lon", lon).num("Lat", lat);
    const J in = {{"Region", "P"}, {"Value", "V"}, {"Longitude", "Lon"}, {"Latitude", "Lat"}};
    const auto gall = b.ok("STATLETVISUALIZEUS2", in, {{"projection", "gall stereographic"}, {"map", "World"}}).plots.at(0).series.at(0);
    const auto plain = b.ok("STATLETVISUALIZEUS2", in, {{"projection", "equirectangular"}, {"map", "World"}}).plots.at(0).series.at(0);
    REQUIRE(gall.x.size() == 4);
    for (std::size_t i = 0; i < 4; ++i) {
        CHECK(gall.x[i] == Approx(std::sqrt(2.0) * gall_x[i]).epsilon(1e-9));
        CHECK(gall.y[i] == Approx(std::sqrt(2.0) * gall_y[i]).epsilon(1e-9));
        CHECK(plain.x[i] == Approx(lon[i]));  // eqc
        CHECK(plain.y[i] == Approx(lat[i]));
    }
}

TEST_CASE("Map plots carry a frame for each slice", "[proc_plots_snapstats][maps]") {
    Bench b;
    b.text("S", {"TX", "CA", "TX", "CA", "TX", "NY"}).num("Year", {2000, 2000, 2001, 2001, 2002, 2002}).num("V", {0, 10, 20, 40, 100, 50});
    const J in = {{"Region", "S"}, {"Value", "V"}, {"Slicer", "Year"}};
    auto p = b.ok("STATLETVISUALIZEUS", in, {{"slice", "2001"}, {"region_labels", "identifier 1"}}).plots.at(0);
    REQUIRE(p.frames.size() == 3);
    CHECK(p.frame == 1);
    CHECK(p.frame_name == "Year");
    CHECK(p.frame_playback);
    CHECK(p.frames[2].label == "2002");
    CHECK(p.frames[2].subtitle == "Year = 2002");
    const auto index = [&](const std::string& name) {
        for (std::size_t i = 0; i < p.shapes.size(); ++i) if (p.shapes[i].name.starts_with(name)) return i;
        return p.shapes.size();
    };
    const auto tx = index("Texas"), ca = index("California"), ny = index("New York"), ohio = index("Ohio");
    REQUIRE(std::max({tx, ca, ny, ohio}) < p.shapes.size());
    // The plot itself is the chosen frame.
    for (std::size_t i = 0; i < p.shapes.size(); ++i) {
        CHECK(p.shapes[i].fill == p.frames[1].fills.at(i));
        CHECK(p.shapes[i].name == p.frames[1].names.at(i));
        CHECK(p.shapes[i].label == p.frames[1].labels.at(i));
    }
    // One scale: 0 blue, 50 green, 100 red
    CHECK(p.frames[0].fills[tx] == "#0000FF");
    CHECK(p.frames[2].fills[tx] == "#FF0000");
    CHECK(p.frames[2].fills[ny] == "#00FF00");
    CHECK(p.frames[2].names[tx] == "Texas: 100");
    CHECK(p.frames[2].names[ca] == "California: no data");
    CHECK(p.frames[2].fills[ca].empty());
    CHECK(p.frames[2].labels[ca].empty());
    CHECK(p.frames[2].labels[ny] == "NY");
    CHECK(p.frames[0].names[ohio] == "Ohio");
    CHECK(p.frames[0].legend.empty());

    // A scale for each slice: its smallest value is blue, its largest red.
    p = b.ok("STATLETVISUALIZEUS", in, {{"hold_scaling_constant", false}}).plots.at(0);
    CHECK(p.frame == 0);
    CHECK(p.frames[0].fills[ca] == "#FF0000");
    CHECK(p.frames[1].fills[tx] == "#0000FF");
    CHECK(p.frames[1].fills[ca] == "#FF0000");
    CHECK(p.frames[2].fills[ny] == "#0000FF");
    CHECK(p.frames[1].legend.back().label == "40");
    CHECK(p.legend.back().label == "10");

    // Given limits hold in any case, also for a slice that lies below them.
    p = b.ok("STATLETVISUALIZEUS", in, {{"hold_scaling_constant", false}, {"color_from", 50}, {"slice", "2002"}}).plots.at(0);
    CHECK(p.frames[1].fills[ca] == "#0000FF");
    CHECK(b.ok("STATLETVISUALIZEUS", {{"Region", "S"}, {"Value", "V"}}).plots.at(0).frames.empty());

    // Locations: radius between bubble_min and bubble_max
    auto q = b.ok("STATLETVISUALIZEUS2", in, {{"bubble_min", 2.0}, {"bubble_max", 12.0}, {"bubble_labels", "all"}}).plots.at(0);
    REQUIRE(q.frames.size() == 3);
    CHECK(q.frames[1].series.back().size == std::vector<double>{6.0, 4.0});  // 40 and 20 of 0..100
    CHECK(q.series.back().size == q.frames[0].series.back().size);
    CHECK(q.frames[0].labels.size() == q.shapes.size());
    CHECK(std::count(q.frames[2].labels.begin(), q.frames[2].labels.end(), "CA") == 0);
    CHECK(std::count(q.frames[2].labels.begin(), q.frames[2].labels.end(), "NY") == 1);
    CHECK(std::count_if(q.shapes.begin(), q.shapes.end(), [](const auto& s) { return s.label == "NY"; }) == 0);  // no value in 2000
    q = b.ok("STATLETVISUALIZEUS2", in, {{"bubble_min", 2.0}, {"bubble_max", 12.0}, {"hold_scaling_constant", false}}).plots.at(0);
    CHECK(q.frames[1].series.back().size == std::vector<double>{12.0, 2.0});

    // Brushing: one stop per value
    Bench c;
    c.text("S", {"TX", "CA", "NY", "OH"}).num("V", {1, 2, 2, 5});
    const auto m = c.ok("STATLETUSMAP", {{"Region", "S"}, {"Value", "V"}}).plots.at(0);
    REQUIRE(m.frames.size() == 4);  // 1, 2, 3 (the initial cutoff), 5
    CHECK(m.frame == 2);
    CHECK_FALSE(m.frame_playback);
    CHECK(m.subtitle == m.frames[2].subtitle);
    CHECK(m.frames[0].subtitle == "Blue regions (V <= 1): 1   Red regions (V > 1): 3");
    CHECK(m.frames[1].subtitle == "Blue regions (V <= 2): 3   Red regions (V > 2): 1");
}

TEST_CASE("Unusable coordinates are listed", "[proc_plots_snapstats][maps]") {
    Bench b;
    b.text("P", {"a", "b", "c", "d"}).num("V", {1, 2, 3, 4}).num("Lon", {10, 200, kMissing, 20}).num("Lat", {50, 50, 50, 95});
    const J in = {{"Region", "P"}, {"Value", "V"}, {"Longitude", "Lon"}, {"Latitude", "Lat"}};
    const auto r = b.ok("STATLETVISUALIZEUS2", in);
    CHECK(r.scalars.at("matched") == 1.0);
    CHECK(r.scalars.at("unmatched") == 3.0);
    // Names with coordinates in a separate table
    Bench s;
    s.text("P", {"Site 2", "site 1", "Site 9"}).num("V", {1, 2, 3}).text("N", {"Site 1", "Site 2"}).num("Lon", {10, 20}).num("Lat", {50, 51});
    J with = in;
    with["LocationNames"] = "N";
    const auto q = s.ok("STATLETVISUALIZEUS2", with);
    CHECK(q.scalars.at("matched") == 2.0);
    CHECK(warns(q, "Site 9"));
    CHECK(dbl(q.tables.at(0).rows.at(0)[1]) == 10.0);  // site 1 has the larger value and comes first
}

TEST_CASE("Statgraphics identifier files are refused with a reason", "[proc_plots_snapstats][maps]") {
    Bench b;
    b.text("S", {"A"}).num("V", {1});
    for (const char* file : {"C:/maps/us_states.sgd", "us_states.SGD"}) {
        const auto message = b.error("USMAP", {{"Region", "S"}, {"Value", "V"}}, {{"boundary_file", file}});
        CHECK(message.find("not supported") != std::string::npos);
        CHECK(message.find(".dbf") != std::string::npos);
    }
}

TEST_CASE("The letters without accents can be searched", "[proc_plots_snapstats][maps]") {
    const auto folds = st::proc::maps::letter_folds();
    CHECK(std::is_sorted(folds.begin(), folds.end(), [](const auto& a, const auto& b) { return a.letter < b.letter; }));
}

TEST_CASE("Map classes of one value and of neighbouring numbers", "[proc_plots_snapstats][maps]") {
    Bench b;
    b.text("R", {"Ohio", "Iowa", "Utah"}).num("Same", {5, 5, 5}).num("Tiny", {1e-300, 1.0000000000000002e-300, 1.0000000000000004e-300});
    for (const char* column : {"Same", "Tiny"}) {
        INFO(column);
        const auto r = b.ok("STATLETUSMAP", {{"Region", "R"}, {"Value", column}});
        for (const auto& s : r.plots.at(0).shapes) CHECK((s.fill.empty() || s.fill.size() == 7));
    }
    CHECK(b.ok("STATLETUSMAP", {{"Region", "R"}, {"Value", "Same"}}, {{"class_from", 0.0}, {"class_to", 1e-9}, {"class_by", 10.0}}).plots.size() == 1);
}

TEST_CASE("Boundary files", "[proc_plots_snapstats][maps]") {
    const TempDir dir;
    Bench b;
    b.text("R", {"west", "East", "North"}).num("V", {1, 2, 3});
    const J in = {{"Region", "R"}, {"Value", "V"}};
    const auto bna = dir.write("two.bna", "\"West\",\"W1\",5\r\n0,0\r\n10,0\r\n10,10\r\n0,10\r\n0,0\r\n\"East\",\"E1\",5\r\n10,0 20,0\r\n20,10 10,10\r\n10,0\r\n");
    auto r = b.ok("STATLETUSMAP", in, {{"boundary_file", bna}, {"projection", "equirectangular"}});
    CHECK(r.scalars.at("matched") == 2.0);
    CHECK(warns(r, "North"));
    REQUIRE(r.plots.at(0).shapes.size() == 2);

    // The same squares as a shapefile
    const auto little = [](std::uint32_t v) { return std::string{static_cast<char>(v), static_cast<char>(v >> 8), static_cast<char>(v >> 16), static_cast<char>(v >> 24)}; };
    const auto big = [&](std::uint32_t v) {
        auto s = little(v);
        std::reverse(s.begin(), s.end());
        return s;
    };
    const auto real = [](double v) { return std::string(reinterpret_cast<const char*>(&v), 8); };
    std::string records;
    for (int k = 0; k < 2; ++k) {
        const double x = 10.0 * k;
        std::string c = little(5) + real(x) + real(0) + real(x + 10) + real(10) + little(1) + little(5) + little(0);
        for (const auto& [px, py] : {std::pair{x, 0.0}, {x, 10.0}, {x + 10, 10.0}, {x + 10, 0.0}, {x, 0.0}}) c += real(px) + real(py);
        records += big(static_cast<std::uint32_t>(k + 1)) + big(static_cast<std::uint32_t>(c.size() / 2)) + c;
    }
    std::string shp = big(9994) + std::string(20, '\0') + big(static_cast<std::uint32_t>((100 + records.size()) / 2)) + little(1000) + little(5);
    for (const double v : {0.0, 0.0, 20.0, 10.0, 0.0, 0.0, 0.0, 0.0}) shp += real(v);
    shp += records;
    std::string dbf = std::string("\x03\x7c\x01\x01", 4) + little(2) + std::string{'\x41', '\0', '\x07', '\0'} + std::string(20, '\0');
    dbf += std::string("NAME\0\0\0\0\0\0\0C\0\0\0\0", 16) + std::string{'\x06', '\0'} + std::string(14, '\0') + "\r";
    dbf += " West   East  \x1a";
    const auto file = dir.write("two.shp", shp);
    CHECK_FALSE(b.error("STATLETUSMAP", in, {{"boundary_file", file}}).empty());  // no attribute table
    dir.write("two.dbf", dbf);
    r = b.ok("STATLETUSMAP", in, {{"boundary_file", file}});
    CHECK(r.scalars.at("matched") == 2.0);

    // Damaged files end with an error or fewer regions, never with a crash.
    for (std::size_t cut = 0; cut < shp.size(); cut += 13) {
        const auto part = dir.write("cut.shp", shp.substr(0, cut));
        dir.write("cut.dbf", dbf.substr(0, std::min(cut, dbf.size())));
        (void)b.run("STATLETUSMAP", in, {{"boundary_file", part}});
    }
    std::mt19937 gen(5);
    for (int i = 0; i < 300; ++i) {
        auto bad = shp;
        auto bad_dbf = dbf;
        for (int k = 0; k < 3; ++k) bad[gen() % bad.size()] = static_cast<char>(gen());
        bad_dbf[gen() % bad_dbf.size()] = static_cast<char>(gen());
        const auto part = dir.write("bad.shp", bad);
        dir.write("bad.dbf", bad_dbf);
        (void)b.run("STATLETUSMAP", in, {{"boundary_file", part}});
    }
    for (const char* text : {"", "\"a\"", "\"a\",\"b\",-5\n1,2\n", "\"a\",\"b\",99999999\n1,2\n", "\"a\",\"b\",4\nx,y\n", "garbage\n\n\n"}) {
        CHECK_FALSE(b.error("STATLETUSMAP", in, {{"boundary_file", dir.write("bad.bna", text)}}).empty());
    }
    CHECK_FALSE(b.error("STATLETUSMAP", in, {{"boundary_file", (dir.path / "none.bna").string()}}).empty());
    CHECK(b.error("STATLETUSMAP", in, {{"boundary_file", "\\\\server\\share\\x.bna"}}).find("network") != std::string::npos);
}

// ---- Surface fitting: optimal powers ------------------------------------------------------------------------
TEST_CASE("Optimal powers of the surface-fitting statlet", "[proc_plots_snapstats][surface]") {
    std::vector<double> x, y, z;
    for (int i = 0; i < 30; ++i) {
        x.push_back(1.0 + (i * 7) % 30 / 3.0);
        y.push_back(1.0 + (i * 11) % 29 / 2.0);
        z.push_back(std::pow(3.0 + 2.0 * std::sqrt(x.back()) + 1.5 * std::log(y.back()) + 0.02 * std::sin(5.0 * i), 2));
    }
    Bench b;
    b.num("X", x).num("Y", y).num("Z", z).num("N", std::vector<double>(30, -1.0));
    const J in = {{"X", "X"}, {"Y", "Y"}, {"Z", "Z"}};
    // scipy.optimize.minimize (Nelder-Mead) on numpy.linalg.lstsq residuals
    auto r = b.ok("STATLETSURFACE", in, {{"optimize", "predictors"}});
    CHECK(r.scalars.at("x_power") == Approx(0.86553634).margin(1e-4));
    CHECK(r.scalars.at("y_power") == Approx(0.09262961).margin(1e-4));
    CHECK(r.scalars.at("z_power") == 1.0);
    r = b.ok("STATLETSURFACE", in, {{"optimize", "response"}});
    CHECK(r.scalars.at("z_power") == Approx(1.0695336).margin(1e-4));
    CHECK(r.scalars.at("x_power") == 1.0);
    r = b.ok("STATLETSURFACE", in, {{"optimize", "all"}});
    CHECK(r.scalars.at("x_power") == Approx(0.50509965).margin(2e-3));
    CHECK(r.scalars.at("y_power") == Approx(0.00175021).margin(2e-3));
    CHECK(r.scalars.at("z_power") == Approx(0.50658725).margin(2e-3));
    CHECK(r.scalars.at("r_squared") > 0.9999);
    CHECK_FALSE(b.ok("STATLETSURFACE", in).scalars.contains("x_power"));
    CHECK(b.error("STATLETSURFACE", {{"X", "X"}, {"Y", "Y"}, {"Z", "N"}}, {{"optimize", "response"}}).find("positive") != std::string::npos);
    b.num("C", std::vector<double>(30, 4.0));
    CHECK(b.error("STATLETSURFACE", {{"X", "X"}, {"Y", "Y"}, {"Z", "C"}}, {{"optimize", "all"}}).find("constant") != std::string::npos);
}

// ---- Sample sizes -------------------------------------------------------------------------------------------
TEST_CASE("Sample sizes for unequal samples and a given n", "[proc_plots_snapstats][samsize]") {
    Bench b;
    const auto size = [&](J o) { return b.ok("STATLETSAMSIZE", J::object(), std::move(o)).scalars; };
    // The documented example
    auto r = b.ok("STATLETSAMSIZE", J::object(), {{"sigma", 2.0}, {"delta", 1.0}, {"null_value", 10.0}, {"power", 0.9}});
    CHECK(r.scalars.at("n_one_sample") == 45.0);
    CHECK(r.scalars.at("power_one_sample") == Approx(0.906234).margin(1e-6));
    const auto curve = std::find_if(r.plots.begin(), r.plots.end(), [](const auto& p) { return p.key == "mean_curve"; });
    REQUIRE(curve != r.plots.end());
    REQUIRE(curve->ref_lines.size() == 3);
    CHECK(curve->ref_lines[0].value == 11.0);
    CHECK(curve->ref_lines[1].value == Approx(9.39913).margin(1e-5));
    CHECK(curve->ref_lines[2].value == Approx(10.6009).margin(1e-4));

    // SciPy, with the formulas of "Sample Size Determination (Two Samples)"
    auto s = size({{"sigma", 2.0}, {"delta", 1.0}, {"power", 0.9}, {"first_percent", 20.0}});
    CHECK(s.at("n_first") == 53.0);
    CHECK(s.at("n_second") == 212.0);
    CHECK(s.at("power_two_sample") == Approx(0.9003418524422595).epsilon(1e-9));
    s = size({{"parameter", "sigma ratio"}, {"delta", 0.5}, {"power", 0.9}, {"first_percent", 25.0}});
    CHECK(s.at("n_first") == 43.0);
    CHECK(s.at("n_second") == 129.0);
    CHECK(s.at("achieved_power") == Approx(0.9003864823516796).epsilon(1e-9));
    s = size({{"parameter", "sigma ratio"}, {"delta", 0.5}, {"goal", "absolute error"}, {"first_percent", 25.0}});
    CHECK(s.at("n_first") == 21.0);
    CHECK(s.at("achieved_error") == Approx(0.48967432801747024).epsilon(1e-9));
    s = size({{"parameter", "two proportions"}, {"null_value", 0.3}, {"delta", 0.1}, {"power", 0.9}, {"first_percent", 70.0}});
    CHECK(s.at("n_first") == 733.0);
    CHECK(s.at("n_second") == 314.0);
    s = size({{"parameter", "two rates"}, {"null_value", 2.0}, {"delta", 0.5}, {"power", 0.9}, {"first_percent", 40.0}});
    CHECK(s.at("n_first") == 136.0);
    CHECK(s.at("n_second") == 204.0);

    s = size({{"goal", "user input n"}, {"n", 30}, {"sigma", 2.0}, {"delta", 1.0}});
    CHECK(s.at("power_one_sample") == Approx(0.7532302804241549).epsilon(1e-9));
    CHECK(s.at("power_two_sample") == Approx(0.47422063207905385).epsilon(1e-9));
    CHECK(s.at("error_limit") == Approx(0.7468122735161998).epsilon(1e-9));
    s = size({{"goal", "user input n"}, {"n", 30}, {"sigma", 2.0}, {"delta", 1.0}, {"first_percent", 75.0}});
    CHECK(s.at("n_second") == 10.0);
    CHECK(s.at("power_two_sample") == Approx(0.258991187344574).epsilon(1e-9));
    s = size({{"parameter", "proportion"}, {"goal", "user input n"}, {"n", 100}, {"null_value", 0.3}, {"delta", 0.15}});
    CHECK(s.at("achieved_power") == Approx(0.8657461081655112).epsilon(1e-9));
    CHECK(s.at("lower_limit") == Approx(0.21240642048953667).epsilon(1e-9));
    CHECK(s.at("upper_limit") == Approx(0.39981467617980415).epsilon(1e-9));
    s = size({{"parameter", "Cpk"}, {"goal", "user input n"}, {"n", 50}, {"null_value", 1.33}});
    CHECK(s.at("achieved_error") == Approx(0.17608659475864394).epsilon(1e-9));
    // An alternative outside the range of the parameter: the curve is still drawn, the power is not computable.
    r = b.ok("STATLETSAMSIZE", J::object(), {{"parameter", "proportion"}, {"goal", "user input n"}, {"null_value", 0.3}});
    CHECK_FALSE(r.scalars.contains("achieved_power"));
    CHECK_FALSE(r.plots.at(0).series.at(0).x.empty());
    CHECK_FALSE(b.error("STATLETSAMSIZE", J::object(), {{"goal", "user input n"}, {"n", 1}}).empty());
}
