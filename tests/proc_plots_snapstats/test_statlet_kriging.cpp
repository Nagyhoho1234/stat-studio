// STATLETKRIGING against direct solutions of the kriging equations (NumPy) and least squares fits of the
// sample variogram (SciPy least_squares). The data are those of the KRIGING tests.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "st/core/job.hpp"
#include "st/engine/registry.hpp"
#include "st/model/column.hpp"
#include "st/model/datasheet.hpp"
#include "st/proc/plots_snapstats.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

using Catch::Approx;
using namespace st::engine;
using namespace st::model;

namespace {

const std::vector<double> kEast = {
    45.2, 50.8, 18.5, 9.4, 9.1, 98.2, 65.4, 52.8, 19.0, 44.1, 51.9, 45.7, 99.8, 31.5, 28.9, 84.7,
    95.8, 91.0, 98.0, 77.9, 8.7, 11.8, 10.1, 55.9, 19.1, 11.7, 21.3, 30.4, 21.1, 10.0, 21.3, 29.6};
const std::vector<double> kNorth = {
    56.0, 58.7, 51.2, 30.3, 81.0, 96.5, 61.6, 6.0, 24.2, 84.2, 64.0, 27.8, 99.6, 23.0, 7.0, 38.7,
    84.7, 47.0, 39.7, 27.0, 33.3, 24.6, 6.0, 44.7, 73.2, 42.1, 27.0, 88.5, 39.4, 98.9, 25.8, 7.3};
const std::vector<double> kValue = {
    20.23, 17.7, 20.81, 22.49, 18.93, 14.87, 13.93, 24.97, 26.82, 20.22, 16.5, 24.05, 16.4, 26.13, 28.86, 13.65,
    13.28, 13.15, 16.11, 17.09, 23.54, 24.57, 26.62, 18.04, 21.02, 22.31, 27.04, 22.22, 24.26, 21.09, 26.26, 28.24};

struct Statlet {
    DataBook db;
    nlohmann::json inputs = {{"X", "X"}, {"Y", "Y"}, {"Z", "Z"}};

    Statlet(std::vector<double> x = kEast, std::vector<double> y = kNorth, std::vector<double> z = kValue) {
        add("X", std::move(x));
        add("Y", std::move(y));
        add("Z", std::move(z));
    }
    void add(const std::string& name, std::vector<double> v) { db.active_sheet().add_column(Column::make_numeric(name, std::move(v))); }
    // With an increment of 40 the grid points are 10, 50 and 90 in both directions
    Statlet& square() {
        add("XB", {10, 90, 90, 10, 10});
        add("YB", {10, 10, 90, 90, 10});
        inputs["XBoundary"] = "XB";
        inputs["YBoundary"] = "YB";
        return *this;
    }
    st::core::Result<ProcedureOutput> run(nlohmann::json options, std::vector<std::string> outputs = {}) const {
        ProcedureRegistry reg;
        st::proc::register_plots_snapstats_procedures(reg);
        st::core::JobContext job;
        ProcedureRequest req;
        for (const auto& [k, v] : inputs.items()) req.inputs[k] = v.get<std::string>();
        req.options = std::move(options);
        req.enabled_outputs = std::move(outputs);
        return execute_procedure(*reg.find("STATLETKRIGING"), db, req, job);
    }
    ProcedureOutput ok(nlohmann::json options, std::vector<std::string> outputs = {}) const {
        auto r = run(std::move(options), std::move(outputs));
        if (!r) FAIL(r.error().message);
        return *r;
    }
};

const PlotSpec& plot(const ProcedureOutput& o, const std::string& key) {
    const auto it = std::find_if(o.plots.begin(), o.plots.end(), [&](const auto& p) { return p.key == key; });
    REQUIRE(it != o.plots.end());
    return *it;
}

bool warned(const ProcedureOutput& o, const std::string& text) {
    return std::any_of(o.warnings.begin(), o.warnings.end(), [&](const auto& w) { return w.find(text) != std::string::npos; });
}

}  // namespace

TEST_CASE("Kriging Statlet: all variogram models", "[proc_plots_snapstats][STATLETKRIGING]") {
    struct Expected {
        const char* model;
        double z1, v1, z2, v2;  // at (10, 50) and (90, 10)
    };
    Statlet s;
    s.square();
    for (const auto& e : {Expected{"Circular", 20.871919719, 9.061320557, 19.399255406, 20.290752724},
                          Expected{"Exponential", 21.147035588, 14.493608572, 19.428722718, 22.068451781},
                          Expected{"Gaussian", 20.609518348, 4.906140539, 19.597442436, 18.727943274},
                          Expected{"Pentaspherical", 20.935766556, 12.274774427, 19.843641256, 22.522855253},
                          Expected{"Spherical", 20.916024670, 10.381783412, 19.577312882, 21.507502475}}) {
        INFO(e.model);
        const auto r = s.ok({{"variogram", e.model}, {"nugget", 2.0}, {"sill", 22.0}, {"range", 40.0}, {"response_increment", 40.0}});
        const auto &z = plot(r, "estimate").matrix, &v = plot(r, "variance").matrix;
        REQUIRE(z.size() == 3);
        REQUIRE(z[0].size() == 3);
        CHECK(z[1][0] == Approx(e.z1).epsilon(1e-7));
        CHECK(v[1][0] == Approx(e.v1).epsilon(1e-7));
        CHECK(z[0][2] == Approx(e.z2).epsilon(1e-7));
        CHECK(v[0][2] == Approx(e.v2).epsilon(1e-7));
    }
}

TEST_CASE("Kriging Statlet: radius and number of points", "[proc_plots_snapstats][STATLETKRIGING]") {
    // Distances from (50, 90): 8.27, 19.66, 26.07, 31.31, ...
    struct Expected {
        double radius;
        int most, least;
        double z, v;
    };
    Statlet s;
    s.square();
    for (const auto& e : {Expected{20, 64, 1, 20.615485627, 15.270768782}, Expected{30, 3, 1, 19.988388920, 14.635673542},
                          Expected{5, 64, 4, 20.015349945, 14.597450664}}) {
        INFO(e.radius);
        const auto r = s.ok({{"nugget", 2.0}, {"sill", 22.0}, {"range", 40.0}, {"response_increment", 40.0},
                             {"max_radius", e.radius}, {"max_points", e.most}, {"min_points", e.least}});
        CHECK(plot(r, "estimate").matrix[2][1] == Approx(e.z).epsilon(1e-7));
        CHECK(plot(r, "variance").matrix[2][1] == Approx(e.v).epsilon(1e-7));
    }
}

TEST_CASE("Kriging Statlet: sample variogram and fit", "[proc_plots_snapstats][STATLETKRIGING]") {
    const Statlet s;
    nlohmann::json opt = {{"variogram", "Power"}, {"weights", "Counts"}, {"include_nugget", false}, {"lag_increment", 10.0}, {"max_lag", 60.0}};
    const auto r = s.ok(opt);
    const auto& sample = plot(r, "variogram_plot").series.at(0);
    const std::vector<double> gamma = {3.033589189, 4.496357292, 8.584178409, 12.733759524, 20.393136429, 30.577524638};
    REQUIRE(sample.y.size() == gamma.size());
    for (size_t i = 0; i < gamma.size(); ++i) {
        CHECK(sample.x[i] == Approx(10.0 * static_cast<double>(i + 1)));
        CHECK(sample.y[i] == Approx(gamma[i]).epsilon(1e-8));
    }
    CHECK(r.scalars.at("nugget") == 0.0);
    CHECK(r.scalars.at("power_exponent") == Approx(1.94145930).epsilon(1e-5));
    CHECK(r.scalars.at("power_factor") == Approx(0.0105830358).epsilon(1e-4));
    opt["include_nugget"] = true;  // the exponent stops at its largest value
    const auto n = s.ok(opt);
    CHECK(n.scalars.at("nugget") == Approx(1.13385321).epsilon(1e-5));
    CHECK(n.scalars.at("power_factor") == Approx(0.00827445).epsilon(1e-5));
}

TEST_CASE("Kriging Statlet: region and maps", "[proc_plots_snapstats][STATLETKRIGING]") {
    Statlet s;
    s.add("XB", {10, 90, 10});
    s.add("YB", {10, 10, 90});
    s.inputs["XBoundary"] = "XB";
    s.inputs["YBoundary"] = "YB";
    const nlohmann::json opt = {{"response_increment", 40.0}};
    const auto r = s.ok(opt, {"location_plot", "scatter3d", "variogram_plot", "estimate", "estimate_surface", "variance", "variance_surface"});
    CHECK(r.plots.size() == 7);
    CHECK(warned(r, "closed with a straight line"));
    const auto& z = plot(r, "estimate").matrix;
    CHECK(std::isfinite(z[0][2]));  // corner of the triangle
    CHECK(std::isfinite(z[1][1]));  // on its long side
    CHECK(std::isnan(z[2][1]));
    CHECK(std::isnan(z[2][2]));
    CHECK(plot(r, "estimate_surface").kind == PlotKind::Surface3D);
    CHECK(plot(r, "scatter3d").series.at(0).z == kValue);
    const auto& edge = plot(r, "location_plot").series.at(1);
    CHECK(edge.x == std::vector<double>{10, 90, 10, 10});
    CHECK(s.ok(opt).plots.size() == 4);  // the three-dimensional plots are off unless asked for
    s.inputs.erase("YBoundary");
    CHECK(!s.run(opt));
}

TEST_CASE("Kriging Statlet: invalid settings and special data", "[proc_plots_snapstats][STATLETKRIGING]") {
    const Statlet s;
    for (const nlohmann::json& opt : std::vector<nlohmann::json>{
             {{"variogram", "Power"}, {"range", 5.0}}, {{"variogram", "Power"}, {"sill", 5.0}}, {{"include_nugget", false}, {"nugget", 1.0}},
             {{"min_points", 9}, {"max_points", 3}}, {{"lag_increment", 1000.0}}, {{"lag_increment", 1e-6}}, {{"response_increment", 1e-3}},
             {{"max_lag", 0.0}}, {{"max_radius", -1.0}}, {{"variogram", "Cubic"}}}) {
        INFO(opt.dump());
        CHECK(!s.run(opt));
    }
    // The same place twice counts as one point with the mean value
    auto x = kEast, y = kNorth, z = kValue;
    x.push_back(x[0]);
    y.push_back(y[0]);
    z.push_back(z[0] + 2.0);
    z[0] -= 2.0;
    const nlohmann::json opt = {{"nugget", 2.0}, {"sill", 22.0}, {"range", 40.0}};
    const auto twice = Statlet(x, y, z).ok(opt), once = s.ok(opt);
    CHECK(warned(twice, "share a location"));
    CHECK(plot(twice, "estimate").matrix[5][7] == Approx(plot(once, "estimate").matrix[5][7]).epsilon(1e-9));
    // No spatial correlation at all: alternating values on a grid give semivariances that fall with distance
    x.clear(), y.clear(), z.clear();
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            x.push_back(i);
            y.push_back(j);
            z.push_back((i + j) % 2);
        }
    }
    const auto flat = Statlet(x, y, z).ok({{"weights", "None"}, {"lag_increment", 1.0}, {"max_lag", 4.0}});
    CHECK(flat.scalars.at("sill") >= flat.scalars.at("nugget"));
    CHECK(std::isfinite(plot(flat, "estimate").matrix[3][3]));
}
