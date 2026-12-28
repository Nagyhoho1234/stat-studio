#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "st/io/html_publish.hpp"
#include "st/io/sample_datasets.hpp"
#include "st/io/tabular_io.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

namespace {

using Catch::Approx;
namespace fs = std::filesystem;

struct TempDir {
    fs::path path;
    explicit TempDir(std::string_view tag) {
        path = fs::temp_directory_path() / ("st_io_test_" + std::string(tag));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

}  // namespace

TEST_CASE("parse_delimited_text auto-detects comma, tab, and semicolon", "[io][csv]") {
    SECTION("Comma separated with quotes, blanks, and mixed column") {
        const std::string csv =
            "\xEF\xBB\xBF"
            "Name,Value,Mixed\r\n"
            "\"Smith, John\",12.5,100\r\n"
            "\"Say \"\"Hi\"\"\",,text\r\n"
            "Alice,-3.25e+1,200\r\n";
        auto res = st::io::parse_delimited_text(csv, "Test");
        REQUIRE(res.has_value());
        const auto& sh = *res;
        REQUIRE(sh.name == "Test");
        REQUIRE(sh.col_count() == 3);
        REQUIRE(sh.row_count() == 3);

        REQUIRE(sh.columns[0].type == st::model::ColumnType::Text);
        REQUIRE(sh.columns[0].text[0] == "Smith, John");
        REQUIRE(sh.columns[0].text[1] == "Say \"Hi\"");
        REQUIRE(sh.columns[0].text[2] == "Alice");

        REQUIRE(sh.columns[1].type == st::model::ColumnType::Numeric);
        REQUIRE(sh.columns[1].numeric[0] == Approx(12.5));
        REQUIRE(std::isnan(sh.columns[1].numeric[1]));
        REQUIRE(sh.columns[1].numeric[2] == Approx(-32.5));

        REQUIRE(sh.columns[2].type == st::model::ColumnType::Text);
        REQUIRE(sh.columns[2].text[0] == "100");
        REQUIRE(sh.columns[2].text[1] == "text");
    }

    SECTION("Tab separated clipboard paste") {
        const std::string tsv = "A\tB\tC\n1\t2.5\tfoo\n3\t4.5\tbar\n";
        auto res = st::io::parse_delimited_text(tsv, "Clipboard");
        REQUIRE(res.has_value());
        REQUIRE(res->col_count() == 3);
        REQUIRE(res->row_count() == 2);
        REQUIRE(res->columns[0].type == st::model::ColumnType::Numeric);
        REQUIRE(res->columns[1].numeric[1] == Approx(4.5));
        REQUIRE(res->columns[2].type == st::model::ColumnType::Text);
        REQUIRE(res->columns[2].text[0] == "foo");
    }

    SECTION("Semicolon separated") {
        const std::string ssv = "X;Y\n10;+20.5\n30;NA\n";
        auto res = st::io::parse_delimited_text(ssv, "Semi");
        REQUIRE(res.has_value());
        REQUIRE(res->col_count() == 2);
        REQUIRE(res->row_count() == 2);
        REQUIRE(res->columns[1].type == st::model::ColumnType::Numeric);
        REQUIRE(res->columns[1].numeric[0] == Approx(20.5));
        REQUIRE(std::isnan(res->columns[1].numeric[1]));
    }

    SECTION("Duplicate headers are disambiguated") {
        const std::string csv = "X,x,X\n1,2,3\n";
        auto res = st::io::parse_delimited_text(csv, "Dup");
        REQUIRE(res.has_value());
        REQUIRE(res->col_count() == 3);
        REQUIRE(res->columns[0].numeric[0] == Approx(1.0));
        REQUIRE(res->columns[1].numeric[0] == Approx(2.0));
        REQUIRE(res->columns[2].numeric[0] == Approx(3.0));
    }
}

TEST_CASE("CSV write and read round-trip", "[io][csv]") {
    TempDir tmp("csv_rt");
    const fs::path file = tmp.path / "sample.csv";

    st::model::Datasheet sh("RoundTrip");
    sh.add_column(st::model::Column::make_text("Label", {"alpha", "beta, two", "say \"hi\""}));
    sh.add_column(st::model::Column::make_numeric(
        "Score", {1.25, std::numeric_limits<double>::quiet_NaN(), -98.7654321}));

    REQUIRE(st::io::write_csv(sh, file).has_value());
    auto loaded = st::io::read_csv(file);
    REQUIRE(loaded.has_value());
    REQUIRE(loaded->col_count() == 2);
    REQUIRE(loaded->row_count() == 3);
    REQUIRE(loaded->columns[0].text[1] == "beta, two");
    REQUIRE(loaded->columns[0].text[2] == "say \"hi\"");
    REQUIRE(loaded->columns[1].numeric[0] == Approx(1.25));
    REQUIRE(std::isnan(loaded->columns[1].numeric[1]));
    REQUIRE(loaded->columns[1].numeric[2] == Approx(-98.7654321));
    REQUIRE(!loaded->source_path.empty());

    auto missing = st::io::read_csv(tmp.path / "does_not_exist.csv");
    REQUIRE_FALSE(missing.has_value());
    REQUIRE(missing.error().code == st::core::ErrorCode::FileNotFound);
}

TEST_CASE("GeoEAS write and read round-trip with nodata sentinel", "[io][geoeas]") {
    TempDir tmp("geoeas_rt");
    const fs::path file = tmp.path / "drillholes.dat";

    st::model::Datasheet sh("Drillholes");
    sh.add_column(st::model::Column::make_numeric("X", {10.0, 20.5, 30.25}));
    sh.add_column(st::model::Column::make_numeric(
        "Grade", {1.45, std::numeric_limits<double>::quiet_NaN(), 3.8}));
    sh.add_column(st::model::Column::make_text("Zone", {"Ore A", "Waste", ""}));

    REQUIRE(st::io::write_geoeas(sh, file, "Test GeoEAS Dataset").has_value());
    auto loaded = st::io::read_geoeas(file);
    REQUIRE(loaded.has_value());
    REQUIRE(loaded->name == "Test GeoEAS Dataset");
    REQUIRE(loaded->col_count() == 3);
    REQUIRE(loaded->row_count() == 3);
    REQUIRE(loaded->columns[0].numeric[2] == Approx(30.25));
    REQUIRE(loaded->columns[1].numeric[0] == Approx(1.45));
    REQUIRE(std::isnan(loaded->columns[1].numeric[1]));
    REQUIRE(loaded->columns[1].numeric[2] == Approx(3.8));
    REQUIRE(loaded->columns[2].type == st::model::ColumnType::Text);
    REQUIRE(loaded->columns[2].text[0] == "Ore A");
    REQUIRE(loaded->columns[2].text[1] == "Waste");
    REQUIRE(loaded->columns[2].text[2].empty());
}

TEST_CASE("Project save_project and load_project round-trip", "[io][project]") {
    TempDir tmp("proj_rt");
    const fs::path file = tmp.path / "demo.stproj";

    st::model::Session session;
    session.name = "Quality Study";
    auto& sheet = session.databook.sheet(0);
    sheet.name = "Data";
    sheet.add_column(st::model::Column::make_numeric("X", {1.0, 2.0, 3.0}));
    sheet.add_column(st::model::Column::make_text("Group", {"A", "B", "A"}));
    st::model::AnalysisInstance inst;
    inst.procedure_id = "describe.one_var";
    inst.title = "Summary of X";
    inst.inputs["variable"] = "X";
    session.add_analysis(inst);
    session.statlog_entries.push_back("Loaded data");

    REQUIRE(st::io::save_project(session, file).has_value());
    auto loaded = st::io::load_project(file);
    REQUIRE(loaded.has_value());
    REQUIRE(loaded->name == "Quality Study");
    REQUIRE(loaded->file_path == file.string());
    REQUIRE(loaded->databook.sheet(0).row_count() == 3);
    REQUIRE(loaded->databook.sheet(0).column("X")->numeric[1] == Approx(2.0));
    REQUIRE(loaded->analyses.size() == 1);
    REQUIRE(loaded->analyses[0].procedure_id == "describe.one_var");
    REQUIRE(loaded->statlog_entries.size() == 1);

    // Invalid JSON returns ParseError
    const fs::path bad = tmp.path / "bad.stproj";
    {
        std::ofstream ofs(bad);
        ofs << "{ not valid json";
    }
    auto bad_res = st::io::load_project(bad);
    REQUIRE_FALSE(bad_res.has_value());
    REQUIRE(bad_res.error().code == st::core::ErrorCode::ParseError);
}

TEST_CASE("Sample datasets list and load deterministically", "[io][samples]") {
    const auto infos = st::io::list_sample_datasets();
    REQUIRE(infos.size() == 7);

    const std::vector<std::tuple<std::string, std::size_t, std::vector<std::string>>> expected{
        {"bodytemp", 130, {"Temperature", "Gender", "HeartRate"}},
        {"cars", 60, {"Make", "Type", "MPG", "Weight", "Horsepower", "Price", "Domestic"}},
        {"process", 100, {"Subgroup", "Sample", "Measurement", "Defects", "Inspected"}},
        {"reactor_doe", 16, {"Temp", "Pressure", "Catalyst", "Yield", "Purity"}},
        {"airline_ts", 60, {"Period", "Passengers", "Season"}},
        {"weibull_life", 50, {"FailureTime", "Censored", "Stress", "Batch"}},
        {"iris", 60, {"SepalLen", "SepalWid", "PetalLen", "PetalWid", "Species"}}
    };

    for (const auto& [name, rows, cols] : expected) {
        auto ds = st::io::load_sample_dataset(name);
        REQUIRE(ds.has_value());
        REQUIRE(ds->row_count() == rows);
        REQUIRE(ds->col_count() == cols.size());
        for (const auto& col_name : cols) {
            REQUIRE(ds->column(col_name) != nullptr);
        }
    }

    // Case-insensitive load & determinism check
    auto ds1 = st::io::load_sample_dataset("BodyTemp");
    auto ds2 = st::io::load_sample_dataset("bodytemp");
    REQUIRE(ds1.has_value());
    REQUIRE(ds2.has_value());
    REQUIRE(ds1->column("Temperature")->numeric[0] == ds2->column("Temperature")->numeric[0]);

    auto unknown = st::io::load_sample_dataset("no_such_dataset");
    REQUIRE_FALSE(unknown.has_value());
}

TEST_CASE("HTML publish exports styled tables and inline SVG plots", "[io][html]") {
    st::engine::ProcedureOutput out;
    out.procedure_id = "test.summary";
    out.title = "Process <Review> & Summary";
    out.analysis_summary = "All key metrics are within limits.";
    out.alert_status = "warning";
    out.warnings.push_back("Sample size < 30 for subgroup 2.");
    out.scalars["Mean"] = 50.12;
    out.scalars["Cpk"] = 1.42;

    st::engine::TableOutput tbl;
    tbl.key = "stats";
    tbl.title = "Summary Statistics";
    tbl.headers = {"Metric", "Value"};
    tbl.rows = {
        {std::string("Mean"), 50.12},
        {std::string("Count"), int64_t{25}},
        {std::string("Valid"), true}
    };
    tbl.footnotes.push_back("Computed with n-1 denominator.");
    out.tables.push_back(tbl);

    // Scatter plot
    st::engine::PlotSpec scatter;
    scatter.key = "scatter";
    scatter.title = "X vs Y";
    scatter.kind = st::engine::PlotKind::Scatter;
    scatter.x_label = "X";
    scatter.y_label = "Y";
    st::engine::PlotSeries ss;
    ss.name = "Series A";
    ss.x = {1, 2, 3, 4};
    ss.y = {2, 3.5, 3.0, 5.0};
    scatter.series.push_back(ss);
    scatter.ref_lines.push_back({true, 3.5, "Target", "#DC2626", "dash"});
    out.plots.push_back(scatter);

    // Histogram
    st::engine::PlotSpec hist;
    hist.key = "hist";
    hist.title = "Histogram";
    hist.kind = st::engine::PlotKind::Histogram;
    st::engine::PlotSeries hs;
    hs.x = {1, 2, 3, 4};
    hs.y = {5, 12, 9, 3};
    hist.series.push_back(hs);
    out.plots.push_back(hist);

    // BoxWhisker from raw data
    st::engine::PlotSpec boxp;
    boxp.key = "box";
    boxp.title = "Box Plot";
    boxp.kind = st::engine::PlotKind::BoxWhisker;
    st::engine::PlotSeries bs1;
    bs1.name = "A";
    bs1.y = {1, 2, 3, 4, 5, 6, 15};
    boxp.series.push_back(bs1);
    out.plots.push_back(boxp);

    // ControlChart
    st::engine::PlotSpec cc;
    cc.key = "cc";
    cc.title = "X-bar Chart";
    cc.kind = st::engine::PlotKind::ControlChart;
    st::engine::PlotSeries cs;
    cs.x = {1, 2, 3, 4};
    cs.y = {50.0, 50.4, 52.5, 49.8};
    cc.series.push_back(cs);
    cc.ref_lines.push_back({true, 51.5, "UCL", "#DC2626", "dash"});
    cc.ref_lines.push_back({true, 50.0, "CL", "#059669", "solid"});
    cc.ref_lines.push_back({true, 48.5, "LCL", "#DC2626", "dash"});
    out.plots.push_back(cc);

    // Pareto
    st::engine::PlotSpec pareto;
    pareto.key = "pareto";
    pareto.title = "Defects Pareto";
    pareto.kind = st::engine::PlotKind::Pareto;
    st::engine::PlotSeries ps;
    ps.labels = {"Scratch", "Dent", "Crack"};
    ps.y = {45, 25, 10};
    pareto.series.push_back(ps);
    out.plots.push_back(pareto);

    // Heatmap
    st::engine::PlotSpec hm;
    hm.key = "hm";
    hm.title = "Correlation Matrix";
    hm.kind = st::engine::PlotKind::Heatmap;
    hm.matrix = {{1.0, -0.6}, {-0.6, 1.0}};
    hm.row_labels = {"X", "Y"};
    hm.col_labels = {"X", "Y"};
    out.plots.push_back(hm);

    // Pie
    st::engine::PlotSpec pie;
    pie.key = "pie";
    pie.title = "Breakdown";
    pie.kind = st::engine::PlotKind::Pie;
    st::engine::PlotSeries pies;
    pies.labels = {"Pass", "Fail"};
    pies.y = {85, 15};
    pie.series.push_back(pies);
    out.plots.push_back(pie);

    // ProbabilityPlot, QuantilePlot, DensityTrace, Line, Bar
    for (auto kind : {st::engine::PlotKind::Line,
                      st::engine::PlotKind::Bar,
                      st::engine::PlotKind::ProbabilityPlot,
                      st::engine::PlotKind::QuantilePlot,
                      st::engine::PlotKind::DensityTrace}) {
        st::engine::PlotSpec sp;
        sp.title = "KindTest";
        sp.kind = kind;
        st::engine::PlotSeries s;
        s.x = {1, 2, 3};
        s.y = {1, 2.5, 4};
        s.lower = {0.5, 2.0, 3.5};
        s.upper = {1.5, 3.0, 4.5};
        sp.series.push_back(s);
        const std::string svg = st::io::render_plot_svg(sp);
        REQUIRE(svg.find("<svg") != std::string::npos);
        REQUIRE(svg.find("</svg>") != std::string::npos);
    }

    const std::string html = st::io::export_output_html(out);
    REQUIRE(html.find("<!DOCTYPE html>") != std::string::npos);
    REQUIRE(html.find("Process &lt;Review&gt; &amp; Summary") != std::string::npos);
    REQUIRE(html.find("WARNING") != std::string::npos);
    REQUIRE(html.find("<table") != std::string::npos);
    REQUIRE(html.find("<svg") != std::string::npos);
    REQUIRE(html.find("Summary Statistics") != std::string::npos);
    REQUIRE(html.find("Sample size &lt; 30") != std::string::npos);

    TempDir tmp("html_out");
    const fs::path html_path = tmp.path / "report.html";
    REQUIRE(st::io::write_output_html(out, html_path).has_value());
    REQUIRE(fs::exists(html_path));

    const std::string sess_html = st::io::export_session_html({out, out}, "Full Report");
    REQUIRE(sess_html.find("Full Report") != std::string::npos);
    REQUIRE(sess_html.find("href=\"#section-1\"") != std::string::npos);
    REQUIRE(sess_html.find("href=\"#section-2\"") != std::string::npos);
}
