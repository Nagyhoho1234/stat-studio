#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "st/core/job.hpp"
#include "st/engine/procedure.hpp"
#include "st/engine/registry.hpp"
#include "st/math/descriptive.hpp"
#include "st/model/session.hpp"
#include "st/xmlscript/xml_script.hpp"

#include <memory>
#include <string>
#include <vector>

namespace {

class DummyStatsProc final : public st::engine::IProcedure {
public:
    st::engine::ProcedureMetadata metadata() const override {
        return {
            "DUMMYSTATS",
            "Dummy Statistics",
            "Test/Dummy Statistics",
            "Describe",
            "Computes mean and centered residuals for XML scripting tests.",
            "",
            {"test", "stats"},
            {"DSTATS"}
        };
    }

    std::vector<st::engine::InputFieldSpec> inputs() const override {
        return {
            {"Data", "Data Column", st::engine::InputKind::NumericColumn, true, "", ""}
        };
    }

    std::vector<st::engine::OptionSpec> options() const override {
        return {
            {"Scale", "Scale Factor", st::engine::OptionKind::Double, 1.0, 0.0, 100.0, true, {}, ""},
            {"Mode", "Mode", st::engine::OptionKind::Enum, "standard", 0.0, 0.0, false,
             {"standard", "robust"}, ""},
            {"IncludeResiduals", "Include Residuals", st::engine::OptionKind::Bool, true,
             0.0, 0.0, false, {}, ""}
        };
    }

    std::vector<st::engine::OutputPaneSpec> outputs() const override {
        return {
            {"Summary", "Summary Table", st::engine::OutputKind::Table, true, {}},
            {"Histogram", "Histogram Plot", st::engine::OutputKind::Plot, true, {}}
        };
    }

    std::vector<st::engine::SaveItemSpec> save_items() const override {
        return {
            {"Residuals", "Centered Residuals", "RESIDS", "x - mean(x)"}
        };
    }

    st::core::Result<st::engine::ProcedureOutput> run(
        const st::model::DataBook& databook,
        const st::engine::ProcedureRequest& request,
        st::core::JobContext&) const override {
        const std::string col_name = request.input_str("Data");
        const auto* col = databook.resolve_column(col_name);
        if (!col) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "Column not found: " + col_name);
        }
        const auto vals = col->finite_values();
        if (vals.empty()) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "No finite values in column: " + col_name);
        }

        const double scale = request.option_double("Scale", 1.0);
        const std::string mode = request.option_str("Mode", "standard");
        const bool include_resids = request.option_bool("IncludeResiduals", true);
        const double raw_mean = st::math::weighted_mean(vals);
        const double mean = raw_mean * scale;

        st::engine::ProcedureOutput out;
        out.procedure_id = "DUMMYSTATS";
        out.title = "DummyStats (" + col_name + ")";
        out.scalars["mean"] = mean;
        out.scalars["scale"] = scale;
        out.scalars["n"] = static_cast<double>(vals.size());
        out.analysis_summary = "mode=" + mode + "; select=" + request.select_expr;

        if (request.output_enabled("Summary")) {
            st::engine::TableOutput tbl;
            tbl.key = "Summary";
            tbl.title = "Summary";
            tbl.headers = {"Metric", "Value"};
            tbl.rows.push_back({"Mean", mean});
            tbl.rows.push_back({"Mode", mode});
            tbl.rows.push_back({"ConfidenceLevel", request.preferences.confidence_level});
            if (request.pane_options.contains("Summary") &&
                request.pane_options["Summary"].contains("Digits")) {
                tbl.rows.push_back({"Digits", request.pane_options["Summary"]["Digits"].get<int64_t>()});
            }
            out.tables.push_back(std::move(tbl));
        }

        if (request.output_enabled("Histogram")) {
            st::engine::PlotSpec plot;
            plot.key = "Histogram";
            plot.title = "Histogram";
            plot.kind = st::engine::PlotKind::Histogram;
            out.plots.push_back(std::move(plot));
        }

        if (include_resids) {
            std::vector<double> resids;
            resids.reserve(vals.size());
            for (double v : vals) {
                resids.push_back((v - raw_mean) * scale);
            }
            out.saveable_columns.push_back({
                "Residuals",
                st::model::Column::make_numeric("Residuals", std::move(resids))
            });
        }

        return out;
    }
};

}  // namespace

TEST_CASE("XML script parses globals, profile, data, proc, and saves results", "[xmlscript]") {
    st::model::Session session;
    st::engine::ProcedureRegistry registry;
    registry.register_procedure(std::make_shared<DummyStatsProc>());
    st::core::JobContext job;

    const std::string xml = R"XML(<?xml version="1.0"?>
<STATGRAPHICS>
  <GLOBALS>
    <SignificantDigits Value="8"/>
    <ConfidenceLevel Value="99"/>
    <Alpha Value="0.01"/>
    <TrimmedMeanPercent Value="10"/>
    <SortVariableNames Value="Yes"/>
    <MaxTableRows Value="250"/>
    <UseScientificNotation Value="true"/>
  </GLOBALS>
  <Profile ID="User1" Name="Corporate">
    <BackgroundColor Value="Yellow"/>
    <GridColor Value="#112233"/>
    <FontFamily Value="Consolas"/>
    <TitleFontSize Value="16"/>
    <ShowLegend Value="No"/>
    <Grid>Horizontal</Grid>
    <FillColor1 Value="#AA0000"/>
  </Profile>
  <data Source="mock://sample.csv" Sheet="B"/>
  <proc name="dummystats">
    <input>
      <data Value="chlorine"/>
      <Select Value="chlorine &gt; 0"/>
    </input>
    <options>
      <scale Value="2.0"/>
      <mode Value="robust"/>
      <includeresiduals Value="Yes"/>
    </options>
    <output>
      <table Name="summary">
        <Digits Value="4"/>
      </table>
    </output>
    <results>
      <save Item="residuals" Name="RESIDS"/>
    </results>
  </proc>
</STATGRAPHICS>
)XML";

    auto loader = [](const std::string& source) -> st::core::Result<st::model::Datasheet> {
        REQUIRE(source == "mock://sample.csv");
        st::model::Datasheet ds("Sample");
        ds.add_column(st::model::Column::make_numeric("chlorine", {1.0, 2.0, 3.0, 4.0, 5.0}));
        return ds;
    };

    auto res = st::xmlscript::execute_xml_script(xml, session, registry, job, loader);
    REQUIRE(res.has_value());
    REQUIRE(res->errors == 0);
    REQUIRE(res->procedures_run == 1);
    REQUIRE(res->outputs.size() == 1);

    // Globals applied
    CHECK(session.preferences.significant_digits == 8);
    CHECK(session.preferences.confidence_level == Catch::Approx(99.0));
    CHECK(session.preferences.alpha == Catch::Approx(0.01));
    CHECK(session.preferences.trimmed_mean_percent == Catch::Approx(10.0));
    CHECK(session.preferences.sort_variable_names);
    CHECK(session.preferences.max_table_rows == 250);
    CHECK(session.preferences.use_scientific_notation);

    // Profile applied
    CHECK(session.preferences.graphics_profile.id == "User1");
    CHECK(session.preferences.graphics_profile.background_color == "Yellow");
    CHECK(session.preferences.graphics_profile.grid_color == "#112233");
    CHECK(session.preferences.graphics_profile.font_family == "Consolas");
    CHECK(session.preferences.graphics_profile.title_font_size == 16);
    CHECK_FALSE(session.preferences.graphics_profile.show_legend);
    CHECK_FALSE(session.preferences.graphics_profile.show_grid_x);
    CHECK(session.preferences.graphics_profile.show_grid_y);
    CHECK(session.preferences.graphics_profile.palette.front() == "#AA0000");

    // Data loaded into sheet B and made active
    CHECK(session.databook.active_sheet_index() == 1);
    CHECK(session.databook.sheet(1).source_path == "mock://sample.csv");

    // Procedure output respects options, output filter, and pane options
    const auto& out = res->outputs.front();
    CHECK(out.procedure_id == "DUMMYSTATS");
    CHECK(out.scalars.at("mean") == Catch::Approx(6.0));
    CHECK(out.analysis_summary == "mode=robust; select=chlorine > 0");
    CHECK(out.tables.size() == 1);
    CHECK(out.plots.empty());  // Histogram was not listed in <output>

    const auto* tbl = out.find_table("Summary");
    REQUIRE(tbl != nullptr);
    REQUIRE(tbl->rows.size() == 4);
    CHECK(std::get<double>(tbl->rows[2][1]) == Catch::Approx(99.0));
    CHECK(std::get<int64_t>(tbl->rows[3][1]) == 4);

    // Saved result column written back into active sheet B
    const auto* saved_col = session.databook.sheet(1).column("RESIDS");
    REQUIRE(saved_col != nullptr);
    REQUIRE(saved_col->numeric.size() == 5);
    CHECK(saved_col->numeric[0] == Catch::Approx(-4.0));
    CHECK(saved_col->numeric[2] == Catch::Approx(0.0));
    CHECK(saved_col->numeric[4] == Catch::Approx(4.0));
    CHECK(session.run_log.size() == 1);
    CHECK(session.analyses.size() == 1);
}

TEST_CASE("XML script handles profile switching via globals GraphicsProfile", "[xmlscript]") {
    st::model::Session session;
    st::engine::ProcedureRegistry registry;
    st::core::JobContext job;

    const std::string xml = R"XML(
<statgraphics>
  <profile id="User1" name="Light">
    <BackgroundColor Value="#FFFFFF"/>
  </profile>
  <profile id="User2" name="Dark">
    <BackgroundColor Value="#1E1E1E"/>
  </profile>
  <globals>
    <GraphicsProfile Value="Light"/>
  </globals>
</statgraphics>
)XML";

    auto res = st::xmlscript::execute_xml_script(xml, session, registry, job);
    REQUIRE(res.has_value());
    CHECK(res->errors == 0);
    CHECK(session.preferences.graphics_profile.id == "User1");
    CHECK(session.preferences.graphics_profile.background_color == "#FFFFFF");
}

TEST_CASE("XML script reports parse errors and unknown procedures", "[xmlscript]") {
    st::model::Session session;
    st::engine::ProcedureRegistry registry;
    st::core::JobContext job;

    SECTION("Malformed XML returns ParseError") {
        auto res = st::xmlscript::execute_xml_script("<statgraphics><unclosed>", session, registry, job);
        REQUIRE_FALSE(res.has_value());
        CHECK(res.error().code == st::core::ErrorCode::ParseError);
    }

    SECTION("Wrong root element returns ParseError") {
        auto res = st::xmlscript::execute_xml_script("<other/>", session, registry, job);
        REQUIRE_FALSE(res.has_value());
        CHECK(res.error().code == st::core::ErrorCode::ParseError);
    }

    SECTION("Unknown procedure increments errors without aborting script") {
        registry.register_procedure(std::make_shared<DummyStatsProc>());
        session.databook.active_sheet().add_column(
            st::model::Column::make_numeric("x", {10.0, 20.0, 30.0}));

        const std::string xml = R"XML(
<statgraphics>
  <proc Name="DOES_NOT_EXIST"/>
  <proc Name="DSTATS">
    <input><Data Value="x"/></input>
  </proc>
</statgraphics>
)XML";
        auto res = st::xmlscript::execute_xml_script(xml, session, registry, job);
        REQUIRE(res.has_value());
        CHECK(res->errors == 1);
        CHECK(res->procedures_run == 1);
        REQUIRE(res->outputs.size() == 1);
        CHECK(res->outputs[0].scalars.at("mean") == Catch::Approx(20.0));
    }

    SECTION("Cancelled job returns Cancelled error") {
        job.request_cancel();
        auto res = st::xmlscript::execute_xml_script(
            "<statgraphics><globals><SignificantDigits Value=\"5\"/></globals></statgraphics>",
            session, registry, job);
        REQUIRE_FALSE(res.has_value());
        CHECK(res.error().code == st::core::ErrorCode::Cancelled);
    }
}

TEST_CASE("serialize_session_to_xml round-trips globals, profile, data, and analyses", "[xmlscript]") {
    st::model::Session src;
    st::engine::ProcedureRegistry registry;
    registry.register_procedure(std::make_shared<DummyStatsProc>());
    st::core::JobContext job;

    src.preferences.significant_digits = 7;
    src.preferences.confidence_level = 90.0;
    src.preferences.alpha = 0.10;
    src.preferences.trimmed_mean_percent = 12.5;
    src.preferences.sort_variable_names = true;
    src.preferences.graphics_profile.id = "User3";
    src.preferences.graphics_profile.background_color = "#FAFAFA";
    src.preferences.graphics_profile.grid_color = "#CCCCCC";
    src.preferences.graphics_profile.font_family = "Arial";
    src.preferences.graphics_profile.show_legend = false;

    auto& sheet_a = src.databook.sheet(0);
    sheet_a.source_path = "data/measurements.csv";
    sheet_a.add_column(st::model::Column::make_numeric("y", {2.0, 4.0, 6.0, 8.0}));

    st::model::AnalysisInstance inst;
    inst.procedure_id = "DUMMYSTATS";
    inst.inputs["Data"] = "y";
    inst.options["Scale"] = 3.0;
    inst.options["Mode"] = "standard";
    inst.enabled_outputs = {"Summary"};
    inst.save_mappings["Residuals"] = "Y_RESID";
    src.add_analysis(std::move(inst));

    const std::string xml = st::xmlscript::serialize_session_to_xml(src, true, true);
    CHECK(xml.find("<statgraphics>") != std::string::npos);
    CHECK(xml.find("<globals>") != std::string::npos);
    CHECK(xml.find("<profile id=\"User3\">") != std::string::npos);
    CHECK(xml.find("Source=\"data/measurements.csv\"") != std::string::npos);
    CHECK(xml.find("<proc Name=\"DUMMYSTATS\">") != std::string::npos);
    CHECK(xml.find("Item=\"Residuals\" Name=\"Y_RESID\"") != std::string::npos);

    // Re-execute serialized XML into a fresh session
    st::model::Session dst;
    auto loader = [](const std::string& source) -> st::core::Result<st::model::Datasheet> {
        REQUIRE(source == "data/measurements.csv");
        st::model::Datasheet ds("A");
        ds.add_column(st::model::Column::make_numeric("y", {2.0, 4.0, 6.0, 8.0}));
        return ds;
    };

    auto res = st::xmlscript::execute_xml_script(xml, dst, registry, job, loader);
    REQUIRE(res.has_value());
    CHECK(res->errors == 0);
    CHECK(res->procedures_run == 1);
    CHECK(dst.preferences.significant_digits == 7);
    CHECK(dst.preferences.confidence_level == Catch::Approx(90.0));
    CHECK(dst.preferences.alpha == Catch::Approx(0.10));
    CHECK(dst.preferences.trimmed_mean_percent == Catch::Approx(12.5));
    CHECK(dst.preferences.sort_variable_names);
    CHECK(dst.preferences.graphics_profile.id == "User3");
    CHECK(dst.preferences.graphics_profile.background_color == "#FAFAFA");
    CHECK(dst.preferences.graphics_profile.grid_color == "#CCCCCC");
    CHECK(dst.preferences.graphics_profile.font_family == "Arial");
    CHECK_FALSE(dst.preferences.graphics_profile.show_legend);
    CHECK(dst.databook.sheet(0).source_path == "data/measurements.csv");
    REQUIRE(res->outputs.size() == 1);
    CHECK(res->outputs[0].scalars.at("mean") == Catch::Approx(15.0));
    CHECK(res->outputs[0].plots.empty());
    REQUIRE(dst.databook.sheet(0).column("Y_RESID") != nullptr);
    CHECK(dst.databook.sheet(0).column("Y_RESID")->numeric[0] == Catch::Approx(-9.0));
}

namespace {

struct ScriptRun {
    st::model::Session session;
    st::engine::ProcedureRegistry registry;
    st::core::JobContext job;

    ScriptRun() { registry.register_procedure(std::make_shared<DummyStatsProc>()); }

    // Sources: "good" = one column v {1,2,3}, "other" = v {10,20}, anything else fails.
    st::xmlscript::ScriptExecutionResult run(const std::string& body) {
        auto loader = [](const std::string& source) -> st::core::Result<st::model::Datasheet> {
            if (source != "good" && source != "other") {
                return st::core::make_error(st::core::ErrorCode::FileNotFound, "no such file");
            }
            st::model::Datasheet ds(source);
            ds.add_column(st::model::Column::make_numeric(
                "v", source == "good" ? std::vector<double>{1.0, 2.0, 3.0} : std::vector<double>{10.0, 20.0}));
            return ds;
        };
        auto res = st::xmlscript::execute_xml_script("<statgraphics>" + body + "</statgraphics>",
                                                     session, registry, job, loader);
        REQUIRE(res.has_value());
        return std::move(*res);
    }
};

bool log_has(const st::xmlscript::ScriptExecutionResult& r, std::string_view text) {
    for (const auto& line : r.log) {
        if (line.find(text) != std::string::npos) return true;
    }
    return false;
}

const std::string kLoad = "<data Source=\"good\" Sheet=\"A\"/>";
const std::string kInput = "<input><Data Value=\"v\"/></input>";

}  // namespace

TEST_CASE("XML script reports misspelled and invalid content", "[xmlscript][errors]") {
    ScriptRun s;
    SECTION("unknown input: error in the log and a warning on the output") {
        const auto r = s.run(kLoad + "<proc Name=\"DSTATS\"><input><Data Value=\"v\"/><Slect Value=\"v&gt;1\"/></input></proc>");
        CHECK(r.errors == 1);
        CHECK(log_has(r, "no input 'Slect'"));
        REQUIRE(r.outputs.size() == 1);
        REQUIRE(r.outputs[0].warnings.size() == 1);
        CHECK(r.outputs[0].warnings[0].find("Slect") != std::string::npos);
    }
    SECTION("unknown option, pane and section are warnings") {
        const auto r = s.run(kLoad + "<proc Name=\"DSTATS\">" + kInput +
                             "<options><Bogus Value=\"1\"/></options><output><table Name=\"Nope\"/></output><extra/></proc>");
        CHECK(r.errors == 0);
        CHECK(r.warnings == 3);
        CHECK(log_has(r, "Option 'Bogus' is not declared"));
        CHECK(log_has(r, "no output 'Nope'"));
        CHECK(log_has(r, "<extra>"));
        CHECK(r.procedures_run == 1);
    }
    SECTION("an empty <output> asks for no panes") {
        const auto r = s.run(kLoad + "<proc Name=\"DSTATS\">" + kInput + "<output></output></proc>");
        REQUIRE(r.outputs.size() == 1);
        CHECK(r.outputs[0].tables.empty());
        CHECK(r.outputs[0].plots.empty());
        // The choice survives writing the session as a script and running that again.
        s.session.preferences.random_seed = 18446744073709551615ULL;
        s.session.databook.sheet(0).source_path = "good";
        ScriptRun again;
        const std::string xml = st::xmlscript::serialize_session_to_xml(s.session);
        const auto from = xml.find("<statgraphics>") + 14;
        const auto r2 = again.run(xml.substr(from, xml.rfind("</statgraphics>") - from));
        CHECK(r2.errors == 0);
        CHECK(again.session.preferences.random_seed == 18446744073709551615ULL);
        REQUIRE(r2.outputs.size() == 1);
        CHECK(r2.outputs[0].tables.empty());
    }
    SECTION("an option of the wrong type is an error and the procedure does not run") {
        const auto r = s.run(kLoad + "<proc Name=\"DSTATS\">" + kInput +
                             "<options><Scale Value=\"abc\"/></options></proc>");
        CHECK(r.errors == 1);
        CHECK(r.procedures_run == 0);
        CHECK(log_has(r, "option 'Scale': abc"));
    }
    SECTION("profile and global values") {
        const auto r = s.run("<profile id=\"P\"><Grid Value=\"diagonal\"/><Colour Value=\"red\"/></profile>"
                             "<globals><DefaultBins Value=\"2000000000\"/><SignificantDigits Value=\"99\"/></globals>");
        CHECK(r.errors == 3);
        CHECK(r.warnings == 1);
        CHECK(s.session.preferences.default_bins <= 1000);
        CHECK(s.session.preferences.significant_digits <= 17);
    }
}

TEST_CASE("XML script does not analyse stale data after a failed load", "[xmlscript][errors]") {
    ScriptRun s;
    const std::string proc = "<proc Name=\"DSTATS\">" + kInput + "</proc>";
    const auto r = s.run(kLoad + "<data Source=\"missing\" Sheet=\"A\"/>" + proc +
                         "<data Source=\"other\" Sheet=\"A\"/>" + proc);
    CHECK(r.errors == 2);  // the load and the skipped procedure
    CHECK(log_has(r, "Skipped procedure 'DSTATS'"));
    REQUIRE(r.outputs.size() == 1);
    CHECK(r.outputs[0].scalars.at("mean") == Catch::Approx(15.0));
}

TEST_CASE("Sheets changed by an XML script can be restored with undo", "[xmlscript][undo]") {
    ScriptRun s;
    auto& book = s.session.databook;
    book.sheet(1).add_column(st::model::Column::make_numeric("mine", {7.0}));
    book.set_active_sheet(0);
    const auto r = s.run("<data Source=\"good\" Sheet=\"B\"/><proc Name=\"DSTATS\">" + kInput +
                         "<results><save Item=\"Residuals\" Name=\"RES\"/></results></proc>");
    REQUIRE(r.errors == 0);
    REQUIRE(book.sheet(1).column("RES") != nullptr);
    CHECK(book.active_sheet_index() == 1);

    REQUIRE(s.session.undo().has_value());
    CHECK(book.sheet(1).column("RES") == nullptr);
    CHECK(book.sheet(1).column("v") != nullptr);
    REQUIRE(s.session.undo().has_value());
    REQUIRE(book.sheet(1).column("mine") != nullptr);
    CHECK(book.sheet(1).column("mine")->numeric == std::vector<double>{7.0});
    CHECK(book.active_sheet_index() == 0);
    REQUIRE(s.session.redo().has_value());
    REQUIRE(s.session.redo().has_value());
    CHECK(book.sheet(1).column("RES") != nullptr);
}

TEST_CASE("A serialized session replays on the right sheets", "[xmlscript]") {
    ScriptRun src;
    REQUIRE(src.run("<data Source=\"good\" Sheet=\"A\"/><data Source=\"other\" Sheet=\"B\"/>").errors == 0);
    src.session.databook.set_active_sheet(0);
    src.session.preferences.alpha = 0.1 + 0.2;  // needs 17 digits

    st::model::AnalysisInstance on_a;
    on_a.procedure_id = "DUMMYSTATS";
    on_a.inputs["Data"] = "v";
    on_a.excluded_rows = {0, 2};
    on_a.dependencies.push_back({1, 1, {}});
    st::model::AnalysisInstance on_b = on_a;
    on_b.excluded_rows.clear();
    on_b.dependencies[0].object_id = 2;
    src.session.add_analysis(on_a);
    src.session.add_analysis(on_b);
    std::string xml = st::xmlscript::serialize_session_to_xml(src.session);
    CHECK(xml.find("Value=\"1,3\"") != std::string::npos);

    ScriptRun dst;
    const auto from = xml.find("<statgraphics>") + 14;
    const auto r = dst.run(xml.substr(from, xml.rfind("</statgraphics>") - from));
    CHECK(r.errors == 0);
    CHECK(dst.session.databook.active_sheet_index() == 0);
    CHECK(dst.session.preferences.alpha == 0.1 + 0.2);
    REQUIRE(r.outputs.size() == 2);
    CHECK(r.outputs[0].scalars.at("mean") == Catch::Approx(2.0));   // sheet A
    CHECK(r.outputs[1].scalars.at("mean") == Catch::Approx(15.0));  // sheet B
    CHECK(dst.session.analyses[0].excluded_rows == std::vector<std::size_t>{0, 2});
}

namespace {

// Stands in for PYTHON_EXEC and records whether it was started.
class FakeExecProc final : public st::engine::IProcedure {
public:
    mutable int runs{0};
    mutable st::engine::ExternalCodePolicy seen;

    st::engine::ProcedureMetadata metadata() const override {
        st::engine::ProcedureMetadata m;
        m.id = "PYTHON_EXEC";
        m.display_name = "Python";
        m.aliases = {"PYRUN"};
        return m;
    }
    std::vector<st::engine::InputFieldSpec> inputs() const override { return {}; }
    std::vector<st::engine::OptionSpec> options() const override {
        return {{"script", "Script", st::engine::OptionKind::String, "", 0.0, 0.0, false, {}, ""}};
    }
    std::vector<st::engine::OutputPaneSpec> outputs() const override { return {}; }
    st::core::Result<st::engine::ProcedureOutput> run(const st::model::DataBook&,
                                                      const st::engine::ProcedureRequest& request,
                                                      st::core::JobContext&) const override {
        ++runs;
        seen = request.external_code;
        return st::engine::ProcedureOutput{};
    }
};

}  // namespace

TEST_CASE("XML scripts run external code only when the caller allows it", "[xmlscript][security]") {
    st::model::Session session;
    st::engine::ProcedureRegistry registry;
    const auto exec = std::make_shared<FakeExecProc>();
    registry.register_procedure(exec);
    st::core::JobContext job;
    // The alias, and every way a script might try to grant itself permission.
    const std::string xml =
        "<statgraphics><globals><external_code Value=\"true\"/><allowed Value=\"true\"/></globals>"
        "<proc Name=\"pyrun\" allowed=\"true\" external_code=\"true\"><input><allowed Value=\"true\"/></input>"
        "<options><script Value=\"print(1)\"/><external_code Value=\"true\"/><allowed Value=\"true\"/></options>"
        "<results><save Item=\"out\" Name=\"RES\"/></results></proc></statgraphics>";

    SECTION("not allowed: a visible warning, and the analysis is kept but not run") {
        int runner_calls = 0;
        // An application runner may add its own permission, so it must not be reached.
        const auto runner = [&](std::string_view, const st::engine::ProcedureRequest&, st::core::JobContext&)
            -> st::core::Result<st::engine::ProcedureOutput> {
            ++runner_calls;
            return st::engine::ProcedureOutput{};
        };
        const auto res = GENERATE(false, true)
            ? st::xmlscript::execute_xml_script(xml, session, registry, job, {}, runner)
            : st::xmlscript::execute_xml_script(xml, session, registry, job);
        REQUIRE(res.has_value());
        CHECK(exec->runs == 0);
        CHECK(runner_calls == 0);
        CHECK(res->procedures_run == 0);
        CHECK(res->warnings > 0);
        CHECK(log_has(*res, "The external code was not run"));
        CHECK_FALSE(log_has(*res, "Executed procedure"));
        REQUIRE(res->outputs.size() == 1);
        CHECK(res->outputs[0].alert_status == "warning");
        CHECK(res->outputs[0].analysis_summary.find("NOT EXECUTED") != std::string::npos);
        REQUIRE(session.analyses.size() == 1);
        CHECK(session.analyses[0].save_mappings.at("out") == "RES");
    }
    SECTION("allowed: the caller's policy reaches the procedure") {
        st::engine::ExternalCodePolicy policy;
        policy.allowed = true;
        policy.python_path = "C:/py/python.exe";
        policy.timeout_seconds = 7;
        const auto res = st::xmlscript::execute_xml_script(xml, session, registry, job, {}, {}, policy);
        REQUIRE(res.has_value());
        CHECK(exec->runs == 1);
        CHECK(exec->seen.allowed);
        CHECK(exec->seen.python_path == "C:/py/python.exe");
        CHECK(exec->seen.timeout_seconds == 7);
        // The policy is not written back into scripts.
        const std::string text = st::xmlscript::serialize_session_to_xml(session);
        CHECK(text.find("python.exe") == std::string::npos);
        CHECK(text.find("print(1)") != std::string::npos);
    }
}
