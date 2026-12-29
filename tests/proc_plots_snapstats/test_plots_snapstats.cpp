#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "st/core/job.hpp"
#include "st/engine/registry.hpp"
#include "st/model/column.hpp"
#include "st/model/datasheet.hpp"
#include "st/proc/plots_snapstats.hpp"

#include <cmath>
#include <string>
#include <vector>

using Catch::Approx;
using namespace st::engine;
using namespace st::model;

namespace {

ProcedureRegistry make_registry() {
    ProcedureRegistry reg;
    st::proc::register_plots_snapstats_procedures(reg);
    return reg;
}

DataBook make_sample_book() {
    DataBook db;
    auto& sh = db.active_sheet();
    sh.name = "Demo";

    sh.add_column(Column::make_numeric("X", {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0}));
    sh.add_column(Column::make_numeric("Y", {2.1, 4.2, 5.8, 8.1, 10.3, 12.0, 13.9, 16.2, 18.1, 20.0, 21.8, 24.3}));
    sh.add_column(Column::make_numeric("Z", {3.5, 4.0, 5.2, 4.8, 6.5, 7.1, 6.9, 8.2, 9.0, 8.6, 10.1, 11.3}));
    sh.add_column(Column::make_numeric("W", {10.2, 9.8, 10.5, 10.1, 9.9, 10.3, 10.0, 9.7, 10.4, 10.1, 9.8, 10.2}));
    sh.add_column(Column::make_numeric("G2", {12.1, 11.8, 12.4, 12.0, 11.9, 12.5, 12.2, 11.7, 12.6, 12.1, 11.9, 12.3}));
    sh.add_column(Column::make_numeric("Delta", {10.0, 5.0, -3.0, 8.0, -2.0, 4.0, 1.0, -1.0, 6.0, 2.0, -4.0, 3.0}));
    sh.add_column(Column::make_numeric("High", {102, 104, 103, 106, 108, 107, 109, 111, 110, 112, 114, 113}));
    sh.add_column(Column::make_numeric("Low",  {98,  99,  100, 101, 102, 103, 104, 105, 106, 107, 108, 109}));
    sh.add_column(Column::make_numeric("Open", {99,  101, 102, 103, 105, 104, 106, 108, 107, 109, 111, 110}));
    sh.add_column(Column::make_numeric("Close",{101, 102, 101, 105, 104, 106, 108, 107, 109, 111, 110, 112}));
    sh.add_column(Column::make_numeric("Dir",  {0, 15, 30, 45, 90, 120, 135, 180, 210, 270, 315, 350}));
    sh.add_column(Column::make_numeric("Spd",  {5, 6, 7, 8, 4, 9, 10, 6, 5, 11, 8, 7}));
    sh.add_column(Column::make_numeric("A",    {0.2, 0.3, 0.5, 0.1, 0.6, 0.4, 0.25, 0.35, 0.45, 0.2, 0.5, 0.3}));
    sh.add_column(Column::make_numeric("B",    {0.5, 0.4, 0.2, 0.6, 0.2, 0.3, 0.50, 0.40, 0.25, 0.5, 0.2, 0.4}));
    sh.add_column(Column::make_numeric("C",    {0.3, 0.3, 0.3, 0.3, 0.2, 0.3, 0.25, 0.25, 0.30, 0.3, 0.3, 0.3}));
    sh.add_column(Column::make_numeric("Set1", {1, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1}));
    sh.add_column(Column::make_numeric("Set2", {1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1}));
    sh.add_column(Column::make_text("Group",   {"G1","G1","G1","G1","G2","G2","G2","G2","G3","G3","G3","G3"}));
    sh.add_column(Column::make_text("Cat",     {"DefA","DefA","DefB","DefA","DefC","DefB","DefA","DefB","DefA","DefC","DefA","DefD"}));
    sh.add_column(Column::make_text("Part",    {"P1","P1","P1","P1","P2","P2","P2","P2","P3","P3","P3","P3"}));
    sh.add_column(Column::make_text("Op",      {"O1","O1","O2","O2","O1","O1","O2","O2","O1","O1","O2","O2"}));
    sh.add_column(Column::make_text("State",   {"CA","TX","NY","FL","IL","PA","OH","GA","NC","MI","NJ","VA"}));
    sh.add_column(Column::make_text("Likert1", {"Agree","Agree","Neutral","Disagree","Strongly Agree","Agree",
                                                "Neutral","Agree","Disagree","Strongly Agree","Agree","Neutral"}));
    return db;
}

}  // namespace

TEST_CASE("All 80 exact procedure IDs are registered", "[proc_plots_snapstats][registry]") {
    auto reg = make_registry();
    const std::vector<std::string> expected = {
        "BASELINEPLOT", "BIGDATA", "CHERNOFF", "COMPONENTLINE", "CUBICSPLINE",
        "CUSTOMCHART", "DATATABLE", "DIAMONDPLOT", "DOTDIAGRAM", "FACTORMEANS",
        "HEATMAP", "HIGHLOWCLOSE", "HISTOGRAM", "LIKERT", "MATRIXPLOT",
        "MBARCHART", "MBOXPLOT", "MDIAMONDPLOT", "MDOTDIAGRAM", "MULTIVARI",
        "MXYPLOT", "MXYZPLOT", "NORMALPLOT", "PARALLELCOORDS", "PARETO",
        "PIECHART", "POLARPLOT", "POPPYRAMID", "PROBPLOT", "PYTHON_EXCHANGE",
        "PYTHON_EXEC", "QUANTILEPLOT", "RADARPLOT", "R_EXCHANGE", "R_EXEC",
        "SNAPCAPABILITY", "SNAPCURVEFIT", "SNAPGAGERR", "SNAPMULTSAM", "SNAPONESAM",
        "SNAPPAIREDSAM", "SNAPTWOSAM", "SPHERICALPLOT", "STARGLYPHS", "STATLETBIVARIATE",
        "STATLETCAPABILITY", "STATLETCONTROL", "STATLETFRACTAL", "STATLETHISTOGRAM", "STATLETKRIGING",
        "STATLETMVIOLIN", "STATLETOHLC", "STATLETREGRESSION", "STATLETSAMSIZE", "STATLETSMOOTHING",
        "STATLETSPIRAL", "STATLETSURFACE", "STATLETTRANSFORM", "STATLETTRIVARIATE", "STATLETUSMAP",
        "STATLETVISUALIZE1D", "STATLETVISUALIZE2D", "STATLETVISUALIZE3D", "STATLETVISUALIZEMV", "STATLETVISUALIZEUS",
        "STATLETVISUALIZEUS2", "STATLETWINDROSE", "SUNFLOWERPLOT", "SURFACEPLOT", "TERNARYPLOT",
        "TORNADOPLOT", "TRELLIS", "USMAP", "VENNEULER", "VIOLINPLOT",
        "WATERFALL_3D", "WATERFALL_ORD", "WATERFALL_SEQ", "XPLOT", "XYPLOT"
    };
    REQUIRE(expected.size() == 80);
    REQUIRE(reg.size() == 80);
    for (const auto& id : expected) {
        INFO("Checking procedure ID: " << id);
        REQUIRE(reg.contains(id));
        auto p = reg.find(id);
        REQUIRE(p != nullptr);
        REQUIRE(p->metadata().id == id);
    }
}

TEST_CASE("Basic and business plot procedures run accurately", "[proc_plots_snapstats][basic]") {
    auto reg = make_registry();
    auto db = make_sample_book();
    st::core::JobContext job;

    {
        ProcedureRequest req; req.inputs = {{"X", "X"}, {"Y", "Y"}};
        auto r = reg.find("XYPLOT")->run(db, req, job);
        REQUIRE(r.has_value());
        CHECK(r->scalars.at("r") > 0.99);
        CHECK(r->plots.size() == 1);
    }
    {
        ProcedureRequest req; req.inputs = {{"X", "X"}, {"Y", "Y,Z"}};
        auto r = reg.find("MXYPLOT")->run(db, req, job);
        REQUIRE(r.has_value());
        CHECK(r->plots[0].series.size() == 2);
    }
    {
        ProcedureRequest req; req.inputs = {{"X", "X"}, {"Y", "Y"}, {"Z", "Z"}};
        REQUIRE(reg.find("MXYZPLOT")->run(db, req, job).has_value());
    }
    {
        ProcedureRequest req; req.inputs = {{"Data", "Y"}};
        REQUIRE(reg.find("XPLOT")->run(db, req, job).has_value());
        REQUIRE(reg.find("HISTOGRAM")->run(db, req, job).has_value());
        REQUIRE(reg.find("DIAMONDPLOT")->run(db, req, job).has_value());
        REQUIRE(reg.find("DOTDIAGRAM")->run(db, req, job).has_value());
        REQUIRE(reg.find("VIOLINPLOT")->run(db, req, job).has_value());
        REQUIRE(reg.find("QUANTILEPLOT")->run(db, req, job).has_value());
        REQUIRE(reg.find("NORMALPLOT")->run(db, req, job).has_value());
        REQUIRE(reg.find("PROBPLOT")->run(db, req, job).has_value());
    }
    {
        ProcedureRequest req; req.inputs = {{"Data", "W,G2"}};
        REQUIRE(reg.find("MBOXPLOT")->run(db, req, job).has_value());
        REQUIRE(reg.find("MDIAMONDPLOT")->run(db, req, job).has_value());
        REQUIRE(reg.find("MDOTDIAGRAM")->run(db, req, job).has_value());
        REQUIRE(reg.find("MBARCHART")->run(db, req, job).has_value());
        REQUIRE(reg.find("COMPONENTLINE")->run(db, req, job).has_value());
        REQUIRE(reg.find("WATERFALL_3D")->run(db, req, job).has_value());
    }
    {
        ProcedureRequest req; req.inputs = {{"Category", "Cat"}};
        auto pie = reg.find("PIECHART")->run(db, req, job);
        REQUIRE(pie.has_value());
        auto par = reg.find("PARETO")->run(db, req, job);
        REQUIRE(par.has_value());
        CHECK(par->scalars.at("top_pct") == Approx(50.0).epsilon(1e-6));
    }
    {
        ProcedureRequest req; req.inputs = {{"Data", "X,Y,Z"}};
        auto mp = reg.find("MATRIXPLOT")->run(db, req, job);
        REQUIRE(mp.has_value());
        CHECK(mp->plots[0].matrix.size() == 3);
        REQUIRE(reg.find("HEATMAP")->run(db, req, job).has_value());
    }
    {
        ProcedureRequest req; req.inputs = {{"X", "X"}, {"Y", "Y"}, {"Z", "Z"}};
        req.options = {{"grid_size", 10}};
        auto sp = reg.find("SURFACEPLOT")->run(db, req, job);
        REQUIRE(sp.has_value());
        CHECK(sp->plots.size() == 2);
    }
    {
        ProcedureRequest req; req.inputs = {{"X", "X"}, {"Y", "Y"}};
        REQUIRE(reg.find("CUBICSPLINE")->run(db, req, job).has_value());
        REQUIRE(reg.find("SUNFLOWERPLOT")->run(db, req, job).has_value());
    }
    {
        ProcedureRequest req; req.inputs = {{"Data", "Delta"}, {"Labels", "Cat"}};
        auto ws = reg.find("WATERFALL_SEQ")->run(db, req, job);
        REQUIRE(ws.has_value());
        CHECK(ws->scalars.at("total") == Approx(29.0));
        REQUIRE(reg.find("WATERFALL_ORD")->run(db, req, job).has_value());
        REQUIRE(reg.find("BASELINEPLOT")->run(db, req, job).has_value());
    }
    {
        ProcedureRequest req; req.inputs = {{"High", "High"}, {"Low", "Low"}, {"Close", "Close"}, {"Open", "Open"}};
        REQUIRE(reg.find("HIGHLOWCLOSE")->run(db, req, job).has_value());
    }
    {
        ProcedureRequest req; req.inputs = {{"Left", "W"}, {"Right", "G2"}};
        REQUIRE(reg.find("TORNADOPLOT")->run(db, req, job).has_value());
        REQUIRE(reg.find("POPPYRAMID")->run(db, req, job).has_value());
    }
    {
        ProcedureRequest req; req.inputs = {{"Data", "Likert1"}};
        REQUIRE(reg.find("LIKERT")->run(db, req, job).has_value());
    }
    {
        ProcedureRequest req; req.inputs = {{"X", "X"}, {"Y", "Y,Z"}};
        req.options = {{"chart_type", "line"}};
        REQUIRE(reg.find("CUSTOMCHART")->run(db, req, job).has_value());
    }
}

TEST_CASE("Multivariate and specialized plot procedures run accurately", "[proc_plots_snapstats][multiv]") {
    auto reg = make_registry();
    auto db = make_sample_book();
    st::core::JobContext job;

    {
        ProcedureRequest req; req.inputs = {{"Data", "X,Y,Z"}};
        REQUIRE(reg.find("CHERNOFF")->run(db, req, job).has_value());
        REQUIRE(reg.find("PARALLELCOORDS")->run(db, req, job).has_value());
        REQUIRE(reg.find("RADARPLOT")->run(db, req, job).has_value());
        REQUIRE(reg.find("STARGLYPHS")->run(db, req, job).has_value());
    }
    {
        ProcedureRequest req; req.inputs = {{"Response", "Y"}, {"Factors", "Group"}};
        REQUIRE(reg.find("FACTORMEANS")->run(db, req, job).has_value());
    }
    {
        ProcedureRequest req; req.inputs = {{"Data", "Y"}, {"Group", "Group"}};
        REQUIRE(reg.find("MULTIVARI")->run(db, req, job).has_value());
    }
    {
        ProcedureRequest req; req.inputs = {{"Radius", "Spd"}, {"Angle", "Dir"}};
        REQUIRE(reg.find("POLARPLOT")->run(db, req, job).has_value());
    }
    {
        ProcedureRequest req; req.inputs = {{"Radius", "Spd"}, {"Azimuth", "Dir"}, {"Elevation", "X"}};
        REQUIRE(reg.find("SPHERICALPLOT")->run(db, req, job).has_value());
    }
    {
        ProcedureRequest req; req.inputs = {{"A", "A"}, {"B", "B"}, {"C", "C"}};
        REQUIRE(reg.find("TERNARYPLOT")->run(db, req, job).has_value());
    }
    {
        ProcedureRequest req; req.inputs = {{"X", "X"}, {"Y", "Y"}, {"Group", "Group"}};
        REQUIRE(reg.find("TRELLIS")->run(db, req, job).has_value());
    }
    {
        ProcedureRequest req; req.inputs = {{"Region", "State"}, {"Value", "Y"}};
        auto m = reg.find("USMAP")->run(db, req, job);
        REQUIRE(m.has_value());
        CHECK(m->scalars.at("matched_states") == Approx(12.0));
    }
    {
        ProcedureRequest req; req.inputs = {{"Sets", "Set1,Set2"}};
        auto v = reg.find("VENNEULER")->run(db, req, job);
        REQUIRE(v.has_value());
        CHECK(v->scalars.at("n_sets") == Approx(2.0));
    }
}

TEST_CASE("All 7 SnapStats produce executive summaries and accurate metrics", "[proc_plots_snapstats][snapstats]") {
    auto reg = make_registry();
    auto db = make_sample_book();
    st::core::JobContext job;

    {
        ProcedureRequest req; req.inputs = {{"Data", "W"}}; req.options = {{"null_mean", 10.0}};
        auto r = reg.find("SNAPONESAM")->run(db, req, job);
        REQUIRE(r.has_value());
        CHECK(r->scalars.at("mean") == Approx(10.075).epsilon(1e-3));
        CHECK(!r->analysis_summary.empty());
        // Histogram, Q-Q plot, plus the box plot and time sequence plot the specification asks for.
        CHECK(r->plots.size() == 4);
    }
    {
        ProcedureRequest req; req.inputs = {{"Sample1", "W"}, {"Sample2", "G2"}};
        auto r = reg.find("SNAPTWOSAM")->run(db, req, job);
        REQUIRE(r.has_value());
        CHECK(r->scalars.at("p_value") < 0.01);
        CHECK(r->scalars.at("mean_diff") < -1.5);
    }
    {
        ProcedureRequest req; req.inputs = {{"Sample1", "G2"}, {"Sample2", "W"}};
        auto r = reg.find("SNAPPAIREDSAM")->run(db, req, job);
        REQUIRE(r.has_value());
        CHECK(r->scalars.at("mean_diff") > 1.5);
        CHECK(r->scalars.at("p_value") < 0.01);
    }
    {
        ProcedureRequest req; req.inputs = {{"Data", "Y"}, {"Group", "Group"}};
        auto r = reg.find("SNAPMULTSAM")->run(db, req, job);
        REQUIRE(r.has_value());
        CHECK(r->scalars.at("k_groups") == Approx(3.0));
        CHECK(r->scalars.at("p_value") < 0.01);
    }
    {
        ProcedureRequest req; req.inputs = {{"X", "X"}, {"Y", "Y"}};
        auto r = reg.find("SNAPCURVEFIT")->run(db, req, job);
        REQUIRE(r.has_value());
        CHECK(r->scalars.at("best_r_squared") > 0.99);
    }
    {
        ProcedureRequest req; req.inputs = {{"Data", "W"}};
        req.options = {{"lsl", 9.0}, {"usl", 11.0}, {"has_lsl", true}, {"has_usl", true}};
        auto r = reg.find("SNAPCAPABILITY")->run(db, req, job);
        REQUIRE(r.has_value());
        CHECK(r->scalars.at("cp") == Approx(0.9400).margin(0.01));
        CHECK(r->scalars.at("pp") > 1.0);
        CHECK(r->scalars.at("cpk") > 0.8);
    }
    {
        ProcedureRequest req; req.inputs = {{"Measurement", "Y"}, {"Part", "Part"}, {"Operator", "Op"}};
        auto r = reg.find("SNAPGAGERR")->run(db, req, job);
        REQUIRE(r.has_value());
        CHECK(r->scalars.at("ndc") >= 1.0);
    }
}

TEST_CASE("Statlets and tools/interface procedures run cleanly", "[proc_plots_snapstats][statlets]") {
    auto reg = make_registry();
    auto db = make_sample_book();
    st::core::JobContext job;

    {
        ProcedureRequest req; req.inputs = {{"X", "X"}, {"Y", "Y"}};
        req.options = {{"grid_size", 10}};
        REQUIRE(reg.find("STATLETBIVARIATE")->run(db, req, job).has_value());
        REQUIRE(reg.find("STATLETREGRESSION")->run(db, req, job).has_value());
        REQUIRE(reg.find("STATLETVISUALIZE2D")->run(db, req, job).has_value());
    }
    {
        ProcedureRequest req; req.inputs = {{"Data", "W"}};
        req.options = {{"lsl", 9.0}, {"usl", 11.0}};
        REQUIRE(reg.find("STATLETCAPABILITY")->run(db, req, job).has_value());
        REQUIRE(reg.find("STATLETHISTOGRAM")->run(db, req, job).has_value());
        REQUIRE(reg.find("STATLETSMOOTHING")->run(db, req, job).has_value());
        REQUIRE(reg.find("STATLETSPIRAL")->run(db, req, job).has_value());
        REQUIRE(reg.find("STATLETTRANSFORM")->run(db, req, job).has_value());
        REQUIRE(reg.find("STATLETVISUALIZE1D")->run(db, req, job).has_value());
    }
    {
        ProcedureRequest req;
        REQUIRE(reg.find("STATLETCONTROL")->run(db, req, job).has_value());
        REQUIRE(reg.find("STATLETSAMSIZE")->run(db, req, job).has_value());
        req.options = {{"points", 300}, {"type", "sierpinski"}};
        auto fr = reg.find("STATLETFRACTAL")->run(db, req, job);
        REQUIRE(fr.has_value());
        CHECK(fr->scalars.at("n_points") == Approx(300.0));
    }
    {
        ProcedureRequest req; req.inputs = {{"X", "X"}, {"Y", "Y"}, {"Z", "Z"}};
        req.options = {{"grid_size", 8}};
        REQUIRE(reg.find("STATLETKRIGING")->run(db, req, job).has_value());
        REQUIRE(reg.find("STATLETSURFACE")->run(db, req, job).has_value());
        REQUIRE(reg.find("STATLETTRIVARIATE")->run(db, req, job).has_value());
        REQUIRE(reg.find("STATLETVISUALIZE3D")->run(db, req, job).has_value());
    }
    {
        ProcedureRequest req; req.inputs = {{"Data", "W,G2"}};
        REQUIRE(reg.find("STATLETMVIOLIN")->run(db, req, job).has_value());
        REQUIRE(reg.find("STATLETVISUALIZEMV")->run(db, req, job).has_value());
    }
    {
        ProcedureRequest req; req.inputs = {{"Open", "Open"}, {"High", "High"}, {"Low", "Low"}, {"Close", "Close"}};
        REQUIRE(reg.find("STATLETOHLC")->run(db, req, job).has_value());
    }
    {
        ProcedureRequest req; req.inputs = {{"Region", "State"}, {"Value", "Y"}};
        REQUIRE(reg.find("STATLETUSMAP")->run(db, req, job).has_value());
        REQUIRE(reg.find("STATLETVISUALIZEUS")->run(db, req, job).has_value());
        REQUIRE(reg.find("STATLETVISUALIZEUS2")->run(db, req, job).has_value());
    }
    {
        ProcedureRequest req; req.inputs = {{"Direction", "Dir"}, {"Speed", "Spd"}};
        REQUIRE(reg.find("STATLETWINDROSE")->run(db, req, job).has_value());
    }
    {
        ProcedureRequest req;
        auto dt = reg.find("DATATABLE")->run(db, req, job);
        REQUIRE(dt.has_value());
        CHECK(dt->scalars.at("rows") == Approx(12.0));
        REQUIRE(reg.find("BIGDATA")->run(db, req, job).has_value());
        auto pyex = reg.find("PYTHON_EXCHANGE")->run(db, req, job);
        REQUIRE(pyex.has_value());
        CHECK(pyex->scalars.at("rows_exported") == Approx(12.0));
        auto rex = reg.find("R_EXCHANGE")->run(db, req, job);
        REQUIRE(rex.has_value());
        CHECK(rex->scalars.at("rows_exported") == Approx(12.0));
        req.options = {{"script", "print(1+1)"}};
        auto pyrun = reg.find("PYTHON_EXEC")->run(db, req, job);
        REQUIRE(pyrun.has_value());
        CHECK(!pyrun->warnings.empty());
        auto rrun = reg.find("R_EXEC")->run(db, req, job);
        REQUIRE(rrun.has_value());
        CHECK(!rrun->warnings.empty());
    }
}
