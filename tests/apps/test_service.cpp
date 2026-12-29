// =============================================================================
//  tests/apps/test_service.cpp — AppService: undo, saving results, scripts,
//  sheet scoping and error handling
// =============================================================================

#include "st/app/app_service.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using Catch::Approx;
using st::app::AppService;
using st::model::Column;
using st::model::Datasheet;

namespace {

void put(AppService& app, std::size_t sheet, std::vector<Column> cols) {
    REQUIRE(app.apply_sheet_edit(sheet, "Fill", [&](Datasheet& s) { s.columns = cols; }));
}

[[nodiscard]] st::engine::ProcedureOutput output_with(std::vector<std::pair<std::string, std::string>> keys) {
    st::engine::ProcedureOutput out;
    out.procedure_id = "T";
    for (const auto& [key, name] : keys) {
        out.saveable_columns.push_back({key, Column::make_numeric(name, {1.0, 2.0})});
    }
    return out;
}

[[nodiscard]] std::filesystem::path unique_dir(const std::string& stem) {
    const auto p = std::filesystem::temp_directory_path() / (stem + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(p);
    return p;
}

class Throwing final : public st::engine::IProcedure {
public:
    st::engine::ProcedureMetadata metadata() const override {
        st::engine::ProcedureMetadata m;
        m.id = "THROWS";
        m.display_name = "Throws";
        return m;
    }
    std::vector<st::engine::InputFieldSpec> inputs() const override {
        return {{"Data", "Data", st::engine::InputKind::NumericColumn, true, {}, {}}};
    }
    std::vector<st::engine::OutputPaneSpec> outputs() const override { return {}; }
    st::core::Result<st::engine::ProcedureOutput> run(const st::model::DataBook&,
                                                      const st::engine::ProcedureRequest&,
                                                      st::core::JobContext&) const override {
        throw std::runtime_error("boom");
    }
};

// Stands in for PYTHON_EXEC: counts what it was allowed to run.
class FakeExec final : public st::engine::IProcedure {
public:
    explicit FakeExec(std::string id = "PYTHON_EXEC") : id_(std::move(id)) {}
    st::engine::ProcedureMetadata metadata() const override {
        st::engine::ProcedureMetadata m;
        m.id = id_;
        m.display_name = id_;
        return m;
    }
    std::vector<st::engine::InputFieldSpec> inputs() const override { return {}; }
    std::vector<st::engine::OptionSpec> options() const override {
        st::engine::OptionSpec o;
        o.key = "script";
        o.label = "Script";
        o.kind = st::engine::OptionKind::String;
        o.default_value = "";
        return {o};
    }
    std::vector<st::engine::OutputPaneSpec> outputs() const override { return {}; }
    st::core::Result<st::engine::ProcedureOutput> run(const st::model::DataBook&,
                                                      const st::engine::ProcedureRequest& req,
                                                      st::core::JobContext&) const override {
        if (req.external_code.allowed) executed.push_back(req.option_str("script"));
        last = req.external_code;
        return st::engine::ProcedureOutput{};
    }
    mutable std::vector<std::string> executed;
    mutable st::engine::ExternalCodePolicy last;

private:
    std::string id_;
};

const std::string kExecScript =
    "<statgraphics><proc Name=\"PYTHON_EXEC\"><options><script>print(1)</script></options></proc></statgraphics>";

}  // namespace

TEST_CASE("Service: scripts run only with permission", "[service][external]") {
    AppService app;
    const auto python = std::make_shared<FakeExec>();
    const auto r = std::make_shared<FakeExec>("R_EXEC");
    const auto other = std::make_shared<FakeExec>("OTHER");
    for (const auto& p : {python, r, other}) app.registry().register_procedure(p);
    app.external_code().policy.python_path = "C:/py/python.exe";
    app.external_code().policy.timeout_seconds = 7;
    st::core::JobContext job;
    st::engine::ProcedureRequest req;
    req.options["script"] = "print(1)";

    REQUIRE(app.run_procedure("PYTHON_EXEC", req, job));
    CHECK(python->executed.empty());
    CHECK(python->last.python_path == "C:/py/python.exe");
    CHECK(python->last.timeout_seconds == 7);

    // A request cannot permit itself.
    req.external_code.allowed = true;
    REQUIRE(app.run_procedure("PYTHON_EXEC", req, job));
    CHECK(python->executed.empty());

    // Approval is for this text in this language.
    app.external_code().approve(*python, req);
    REQUIRE(app.run_procedure("PYTHON_EXEC", req, job));
    CHECK(python->executed == std::vector<std::string>{"print(1)"});
    REQUIRE(app.run_procedure("R_EXEC", req, job));
    CHECK(r->executed.empty());
    req.options["script"] = "print(1) ";
    REQUIRE(app.run_procedure("PYTHON_EXEC", req, job));
    CHECK(python->executed.size() == 1);
    // A second spelling of the option cannot slip in a text that was not shown.
    req.options = {{"script", "print(1)"}, {"SCRIPT", "evil()"}};
    REQUIRE(app.run_procedure("PYTHON_EXEC", req, job));
    CHECK(python->executed.size() == 1);
    // No text, nothing to approve.
    req.options = nlohmann::json::object();
    app.external_code().approve(*python, req);
    CHECK_FALSE(app.external_code().for_request(*python, req).allowed);

    // The general permission (statcli --allow-scripts) is for these two only.
    app.external_code().policy.allowed = true;
    req.options["script"] = "x";
    REQUIRE(app.run_procedure("R_EXEC", req, job));
    CHECK(r->executed.size() == 1);
    REQUIRE(app.run_procedure("OTHER", req, job));
    CHECK(other->executed.empty());
}

TEST_CASE("Service: an XML script runs no code without permission", "[service][external]") {
    AppService app;
    const auto python = std::make_shared<FakeExec>();
    app.registry().register_procedure(python);
    st::core::JobContext job;
    REQUIRE(app.run_xml_script(kExecScript, job));
    CHECK(python->executed.empty());
    CHECK(app.session().analyses.size() == 1);

    app.external_code().policy.allowed = true;
    REQUIRE(app.run_xml_script(kExecScript, job));
    CHECK(python->executed == std::vector<std::string>{"print(1)"});
}

TEST_CASE("Service: opening a project changes no permission", "[service][external]") {
    const auto dir = unique_dir("st_ext");
    AppService app;
    REQUIRE(app.run_xml_script(kExecScript, *std::make_unique<st::core::JobContext>()));
    app.external_code().policy.allowed = true;
    app.external_code().policy.python_path = "C:/secret/python.exe";
    REQUIRE(app.save_project(dir / "p.stproj"));
    std::ifstream in(dir / "p.stproj", std::ios::binary);
    const std::string text{std::istreambuf_iterator<char>(in), {}};
    in.close();
    CHECK(text.find("print(1)") != std::string::npos);
    CHECK(text.find("secret") == std::string::npos);
    CHECK(text.find("external_code") == std::string::npos);

    AppService fresh;
    REQUIRE(fresh.open_project(dir / "p.stproj"));
    CHECK_FALSE(fresh.external_code().policy.allowed);
    CHECK(fresh.external_code().policy.python_path.empty());
    std::filesystem::remove_all(dir);
}

TEST_CASE("Service: an exception in a procedure becomes an error, also with an expression input", "[service]") {
    AppService app;
    REQUIRE(app.registry().register_procedure(std::make_shared<Throwing>()));
    put(app, 0, {Column::make_numeric("x", {1, 2, 3})});
    st::core::JobContext job;
    for (const std::string data : {"x", "x*2"}) {
        st::engine::ProcedureRequest req;
        req.inputs["Data"] = data;
        const auto res = app.run_procedure("THROWS", req, job);
        REQUIRE_FALSE(res);
        CHECK(res.error().message.find("boom") != std::string::npos);
    }
}

TEST_CASE("Service: bad options are refused and unknown ones reported", "[service]") {
    AppService app;
    put(app, 0, {Column::make_numeric("x", {1, 2, 3, 4})});
    st::core::JobContext job;
    st::engine::ProcedureRequest req;
    req.inputs["Data"] = "x";
    req.options["confidence_level"] = "abc";
    CHECK_FALSE(app.run_procedure("ONEVAR", req, job));
    // The same through the expression path.
    req.inputs["Data"] = "x+0";
    CHECK_FALSE(app.run_procedure("ONEVAR", req, job));

    req.options = {{"no_such_option", 1}};
    const auto res = app.run_procedure("ONEVAR", req, job);
    REQUIRE(res);
    CHECK(std::any_of(res->warnings.begin(), res->warnings.end(), [](const std::string& w) {
        return w.find("no_such_option") != std::string::npos;
    }));
}

TEST_CASE("Service: import is undoable and undo restores the earlier data", "[service]") {
    AppService app;
    put(app, 0, {Column::make_numeric("mine", {1, 2, 3})});
    REQUIRE(app.load_sample("cars", 0));
    REQUIRE(app.session().databook.sheet(0).column("MPG") != nullptr);
    REQUIRE(app.undo());
    const auto& s = app.session().databook.sheet(0);
    REQUIRE(s.col_count() == 1);
    CHECK(s.columns[0].name == "mine");
    CHECK(s.columns[0].numeric == std::vector<double>{1, 2, 3});
    REQUIRE(app.redo());
    CHECK(app.session().databook.sheet(0).column("MPG") != nullptr);
}

TEST_CASE("Service: set_cell changes one cell and is undone alone", "[service]") {
    AppService app;
    put(app, 0, {Column::make_numeric("a", {1, 2}), Column::make_text("t", {"p", "q"})});
    REQUIRE(app.set_cell(0, 1, 0, 9.5, {}));
    REQUIRE(app.set_cell(0, 0, 1, 0.0, "new"));
    CHECK(app.session().databook.sheet(0).columns[0].numeric[1] == 9.5);
    CHECK(app.session().databook.sheet(0).columns[1].text[0] == "new");
    REQUIRE(app.undo());
    CHECK(app.session().databook.sheet(0).columns[1].text[0] == "p");
    CHECK(app.session().databook.sheet(0).columns[0].numeric[1] == 9.5);
    CHECK_FALSE(app.set_cell(0, 2, 0, 1.0, {}));
    CHECK_FALSE(app.set_cell(0, 0, 2, 1.0, {}));
}

TEST_CASE("Service: the modified flag follows changes, saving and opening", "[service]") {
    AppService app;
    CHECK_FALSE(app.is_modified());
    REQUIRE(app.load_sample("cars"));
    CHECK(app.is_modified());
    const auto dir = unique_dir("st_flag");
    REQUIRE(app.save_project(dir / "a.stproj"));
    app.mark_saved();
    CHECK_FALSE(app.is_modified());
    REQUIRE(app.undo());
    CHECK(app.is_modified());
    REQUIRE(app.open_project(dir / "a.stproj"));
    CHECK_FALSE(app.is_modified());
    CHECK(app.session().file_path == st::app::path_to_utf8(dir / "a.stproj"));
    std::filesystem::remove_all(dir);
}

TEST_CASE("Service: save_columns rejects unknown keys and repeated names", "[service]") {
    AppService app;
    put(app, 0, {Column::make_numeric("a", {1, 2})});
    const auto out = output_with({{"K1", "RESID"}, {"K2", "RESID"}});
    CHECK_FALSE(app.save_columns(out, {{"NOPE", "z"}}));
    CHECK_FALSE(app.save_columns(out, {{"K1", "z"}, {"K2", "Z"}}));
    CHECK(app.session().databook.sheet(0).col_count() == 1);

    const auto all = app.save_columns(out);
    REQUIRE(all);
    CHECK(*all == std::vector<std::string>{"RESID", "RESID_2"});
    // A given name is used as it is and replaces the column.
    const auto named = app.save_columns(output_with({{"K1", "x"}}), {{"K1", "a"}}, 0);
    REQUIRE(named);
    CHECK(app.session().databook.sheet(0).col_count() == 3);
    CHECK(app.session().databook.sheet(0).columns[0].numeric == std::vector<double>{1, 2});
}

TEST_CASE("Service: Select applies to the sheet the data comes from", "[service]") {
    AppService app;
    put(app, 0, {Column::make_numeric("z", {1, 1})});  // active, two rows only
    put(app, 1, {Column::make_numeric("v", {10, 20, 30, 40, 50, 60}),
                 Column::make_numeric("g", {1, 1, 2, 2, 2, 2})});
    app.session().databook.set_active_sheet(0);
    st::core::JobContext job;
    st::engine::ProcedureRequest req;
    req.inputs["Data"] = "B.v";
    req.select_expr = "g = 2";
    const auto res = app.run_procedure("ONEVAR", req, job);
    REQUIRE(res);
    CHECK(res->scalars.at("mean") == Approx(45.0));  // (30+40+50+60)/4
    CHECK(app.session().databook.active_sheet_index() == 0);

    req.inputs["Data"] = "B.v*2";
    const auto expr = app.run_procedure("ONEVAR", req, job);
    REQUIRE(expr);
    CHECK(expr->scalars.at("mean") == Approx(90.0));
}

TEST_CASE("Service: a script is one undo step and leaves nothing behind when unreadable", "[service]") {
    AppService app;
    put(app, 0, {Column::make_numeric("mine", {1, 2, 3})});
    st::core::JobContext job;
    CHECK_FALSE(app.run_xml_script("<statgraphics><data Source=", job));
    CHECK(app.session().databook.sheet(0).columns[0].name == "mine");

    const auto res = app.run_xml_script(
        "<statgraphics><data Source=\"sample:bodytemp\" Sheet=\"A\"/><data Source=\"sample:cars\" Sheet=\"B\"/>"
        "<proc Name=\"ONEVAR\"><input><Data>A.Temperature</Data></input></proc></statgraphics>", job);
    REQUIRE(res);
    CHECK(res->procedures_run == 1);
    CHECK(app.session().analyses.size() == 1);
    REQUIRE(app.session().databook.sheet(1).column("MPG") != nullptr);
    REQUIRE(app.undo());
    CHECK(app.session().databook.sheet(0).columns[0].name == "mine");
    CHECK(app.session().databook.sheet(1).columns.empty());
}

TEST_CASE("Service: .gwproj import uses empty sheets and reports what is left over", "[service]") {
    const auto dir = unique_dir("st_gwp");
    AppService src;
    put(src, 0, {Column::make_numeric("v", {1, 2, 3})});
    REQUIRE(src.export_gwproj(dir / "p.gwproj", "p"));

    AppService app;
    for (std::size_t i = 0; i < st::model::DataBook::kMaxSheets; ++i) {
        if (i != 4) put(app, i, {Column::make_numeric("keep", {double(i)})});
    }
    std::vector<std::string> skipped;
    const auto first = app.import_gwproj(dir / "p.gwproj", &skipped);
    REQUIRE(first);
    CHECK(*first == 1);
    CHECK(skipped.empty());
    CHECK(app.session().databook.sheet(4).column("v") != nullptr);
    CHECK(app.session().databook.sheet(0).columns[0].name == "keep");

    const auto second = app.import_gwproj(dir / "p.gwproj", &skipped);
    REQUIRE(second);
    CHECK(*second == 0);
    CHECK(skipped.size() == 1);
    std::filesystem::remove_all(dir);
}

TEST_CASE("Service: images get plain names and overwrite nothing", "[service]") {
    const auto dir = unique_dir("st_img_");
    st::engine::ProcedureOutput out;
    out.images = {{"image_1", "../../evil.png", "image/png", "one"},
                  {"image_2", "NUL", "image/svg+xml", "two"},
                  {"image_3", "plot.PNG", "image/png", "three"},
                  {"image_4", "plot.png", "image/png", "four"},
                  {"image_5", "x.gif", "image/gif", "five"}};
    const auto folder = dir / st::app::path_from_utf8("k\xC3\xA9pek");
    std::vector<std::string> notes;
    const auto saved = st::app::save_images(out, folder, &notes);
    REQUIRE(saved);
    REQUIRE(saved->size() == 4);
    std::vector<std::string> names;
    for (const auto& p : *saved) {
        CHECK(p.parent_path() == folder);
        names.push_back(p.filename().string());
    }
    CHECK(names == std::vector<std::string>{"______evil.png", "image_NUL.svg", "plot.png", "plot-2.png"});
    CHECK(notes.size() == 2);  // the renamed one and the unsupported type
    REQUIRE(st::app::save_images(out, folder));
    std::ifstream in((*saved)[2], std::ios::binary);
    std::string first;
    in >> first;
    CHECK(first == "three");
    in.close();
    std::filesystem::remove_all(dir);
}

TEST_CASE("Service: the random seed makes expressions repeatable", "[service]") {
    AppService app;
    REQUIRE(app.load_sample("bodytemp", 0));
    st::core::JobContext job;
    st::engine::ProcedureRequest req;
    req.inputs["Data"] = "Temperature";
    req.select_expr = "RANDOM(40)";
    const auto mean = [&] { return app.run_procedure("ONEVAR", req, job).value().scalars.at("mean"); };
    const auto drawn = [&] { return app.eval_expression("RNORMAL(5, 0, 1)", 5).value().column.numeric; };

    app.session().preferences.random_seed = 7;
    const double first = mean();
    const auto numbers = drawn();
    REQUIRE(numbers.size() == 5);
    CHECK(mean() == first);
    CHECK(drawn() == numbers);
    app.session().preferences.random_seed = 8;
    CHECK(mean() != first);
    CHECK(drawn() != numbers);
    app.session().preferences.random_seed = 0;
    CHECK(drawn() != drawn());
}

TEST_CASE("Service: a cancelled job reports Cancelled", "[service]") {
    AppService app;
    REQUIRE(app.load_sample("bodytemp"));
    st::core::JobContext job;
    job.request_cancel();
    st::engine::ProcedureRequest req;
    req.inputs["Data"] = "Temperature";
    const auto res = app.run_procedure("ONEVAR", req, job);
    REQUIRE_FALSE(res);
    CHECK(res.error().code == st::core::ErrorCode::Cancelled);
}
