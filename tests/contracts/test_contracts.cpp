#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "st/core/command.hpp"
#include "st/core/job.hpp"
#include "st/core/types.hpp"
#include "st/engine/registry.hpp"
#include "st/math/descriptive.hpp"
#include "st/math/distributions.hpp"
#include "st/math/linalg.hpp"
#include "st/math/nonparametric.hpp"
#include "st/math/optimize.hpp"
#include "st/model/session.hpp"

#include <cmath>
#include <array>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

using Catch::Approx;

namespace {
class DummyAddCommand final : public st::core::ICommand {
public:
    explicit DummyAddCommand(int& target, int delta) : target_(target), delta_(delta) {}
    std::string label() const override { return "Add"; }
    st::core::Result<void> execute() override { target_ += delta_; return {}; }
    st::core::Result<void> undo() override { target_ -= delta_; return {}; }
private:
    int& target_;
    int delta_;
};

class EchoProcedure final : public st::engine::IProcedure {
public:
    st::engine::ProcedureMetadata metadata() const override {
        return {"ECHO", "Echo Summary", "Tools/Echo", "Tools", "Contract test procedure", "", {"test"}, {"ECHO_ALIAS"}};
    }
    std::vector<st::engine::InputFieldSpec> inputs() const override {
        return {{"Data", "Data", st::engine::InputKind::NumericColumn, true, "", ""}};
    }
    std::vector<st::engine::OutputPaneSpec> outputs() const override {
        return {{"summary", "Summary", st::engine::OutputKind::Table, true, {}}};
    }
    st::core::Result<st::engine::ProcedureOutput> run(
        const st::model::DataBook& db,
        const st::engine::ProcedureRequest& req,
        st::core::JobContext&) const override {
        const auto* col = db.resolve_column(req.input_str("Data"));
        if (!col) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Column missing");
        const auto s = st::math::compute_summary_stats(col->finite_values());
        st::engine::ProcedureOutput out;
        out.procedure_id = "ECHO";
        out.title = "Echo Summary";
        out.scalars["mean"] = s.mean;
        out.scalars["count"] = static_cast<double>(s.count);
        st::engine::TableOutput t;
        t.key = "summary";
        t.title = "Summary";
        t.headers = {"Statistic", "Value"};
        t.rows = {{"Count", static_cast<int64_t>(s.count)}, {"Mean", s.mean}};
        out.tables.push_back(std::move(t));
        return out;
    }
};
}  // namespace

TEST_CASE("st_core Result and JobContext contracts", "[contracts]") {
    st::core::Result<int> ok = 42;
    REQUIRE(ok.has_value());
    REQUIRE(*ok == 42);

    st::core::Result<int> err = st::core::make_error(st::core::ErrorCode::InvalidArgument, "bad");
    REQUIRE_FALSE(err.has_value());
    REQUIRE(err.error().code == st::core::ErrorCode::InvalidArgument);
    REQUIRE(err.value_or(7) == 7);

    REQUIRE(st::core::is_nodata(st::core::kNoDataValue));
    REQUIRE(st::core::is_nodata(std::numeric_limits<double>::quiet_NaN()));
    REQUIRE_FALSE(st::core::is_nodata(12.34));

    st::core::JobContext job(4);
    REQUIRE(job.max_threads() == 4);
    REQUIRE_FALSE(job.is_cancelled());
    job.request_cancel();
    REQUIRE(job.is_cancelled());
}

TEST_CASE("st_model DataBook, Session undo/redo, JSON round-trip", "[contracts]") {
    st::model::Session session;
    session.name = "ContractTest";
    auto& sheetA = session.databook.active_sheet();
    sheetA.add_column(st::model::Column::make_numeric("Temp", {98.4, 98.2, 97.8, 99.0, 98.0}));
    session.databook.sheet(1).add_column(st::model::Column::make_numeric("Weight", {1.0, 2.0, 3.0}));

    REQUIRE(session.databook.resolve_column("temp") != nullptr);
    REQUIRE(session.databook.resolve_column("B.weight") != nullptr);
    REQUIRE(session.databook.resolve_column("B.weight")->size() == 3);

    int acc = 10;
    REQUIRE(session.execute(std::make_unique<DummyAddCommand>(acc, 5)).has_value());
    REQUIRE(acc == 15);
    REQUIRE(session.undo().has_value());
    REQUIRE(acc == 10);
    REQUIRE(session.redo().has_value());
    REQUIRE(acc == 15);

    st::model::AnalysisInstance inst;
    inst.procedure_id = "ECHO";
    inst.inputs["Data"] = "Temp";
    inst.dependencies.push_back({1, sheetA.rev, "Temp"});
    const auto aid = session.add_analysis(inst);
    REQUIRE_FALSE(session.find_analysis(aid)->stale);
    session.mark_sheet_changed(0);
    REQUIRE(session.find_analysis(aid)->stale);

    const auto j = session.to_json();
    auto restored = st::model::Session::from_json(j);
    REQUIRE(restored.has_value());
    REQUIRE(restored->name == "ContractTest");
    REQUIRE(restored->databook.resolve_column("Temp") != nullptr);
    REQUIRE(restored->databook.resolve_column("Temp")->size() == 5);
    REQUIRE(restored->analyses.size() == 1);
}

TEST_CASE("st_engine ProcedureRegistry & AnalysisRunner", "[contracts]") {
    st::engine::ProcedureRegistry reg;
    REQUIRE(reg.register_procedure(std::make_shared<EchoProcedure>()));
    REQUIRE(reg.contains("echo"));
    REQUIRE(reg.contains("ECHO_ALIAS"));

    st::model::Session session;
    session.databook.active_sheet().add_column(st::model::Column::make_numeric("X", {10.0, 20.0, 30.0, 40.0}));
    st::engine::AnalysisRunner runner(reg);
    st::engine::ProcedureRequest req;
    req.inputs["Data"] = "X";
    st::core::JobContext job;
    auto out = runner.run(session, "ECHO", req, job);
    REQUIRE(out.has_value());
    REQUIRE(out->scalars.at("count") == Approx(4.0));
    REQUIRE(out->scalars.at("mean") == Approx(25.0));
    REQUIRE(session.run_log.size() == 1);
    REQUIRE(session.run_log.front().success);
}

TEST_CASE("st_math baseline sanity checks", "[contracts]") {
    const std::vector<double> xs = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    const auto s = st::math::compute_summary_stats(xs);
    REQUIRE(s.count == 10);
    REQUIRE(s.mean == Approx(5.5));
    REQUIRE(s.median == Approx(5.5));
    REQUIRE(s.stddev == Approx(std::sqrt(9.1666666667)).epsilon(1e-6));

    REQUIRE(st::math::normal_cdf(0.0) == Approx(0.5));
    REQUIRE(st::math::normal_quantile(0.975) == Approx(1.9599639845).epsilon(1e-6));

    Eigen::MatrixXd X(5, 2);
    X << 1, 1, 1, 2, 1, 3, 1, 4, 1, 5;
    Eigen::VectorXd y(5);
    y << 3, 5, 7, 9, 11;
    auto ols = st::math::fit_ols(X, y, true);
    REQUIRE(ols.has_value());
    REQUIRE(ols->beta(0) == Approx(1.0).margin(1e-9));
    REQUIRE(ols->beta(1) == Approx(2.0).margin(1e-9));
    REQUIRE(ols->r_squared == Approx(1.0).margin(1e-9));

    const auto opt = st::math::nelder_mead(
        [](const std::vector<double>& v) { return (v[0] - 3.0) * (v[0] - 3.0) + (v[1] + 2.0) * (v[1] + 2.0); },
        {0.0, 0.0});
    REQUIRE(opt.x[0] == Approx(3.0).margin(1e-3));
    REQUIRE(opt.x[1] == Approx(-2.0).margin(1e-3));
}

namespace {
using st::engine::OptionKind;

// Behaviour is selected by the "mode" option; every effective option is echoed.
class ProbeProcedure final : public st::engine::IProcedure {
public:
    st::engine::ProcedureMetadata metadata() const override {
        return {"PROBE", "Probe", "Tools/Probe", "Tools", "", "", {}, {}};
    }
    std::vector<st::engine::InputFieldSpec> inputs() const override {
        return {{"Data", "Data", st::engine::InputKind::NumericColumnList, false, "", ""},
                {"N", "N", st::engine::InputKind::ScalarNumber, false, "", ""}};
    }
    std::vector<st::engine::OptionSpec> options() const override {
        return {{"mode", "Mode", OptionKind::Enum, "Echo", 0, 0, false, {"Echo", "Throw", "BadAlloc", "Int", "Cancel"}, ""},
                {"conf", "Confidence", OptionKind::Double, 95.0, 50.0, 99.9, true, {}, ""},
                {"bins", "Bins", OptionKind::Int, 0, 1, 100, true, {}, ""},
                {"flag", "Flag", OptionKind::Bool, true, 0, 0, false, {}, ""},
                {"text", "Text", OptionKind::String, "", 0, 0, false, {}, ""},
                {"target", "Target", OptionKind::Double, nullptr, 0, 0, false, {}, ""}};
    }
    std::vector<st::engine::OutputPaneSpec> outputs() const override { return {}; }
    st::core::Result<st::engine::ProcedureOutput> run(
        const st::model::DataBook&, const st::engine::ProcedureRequest& req,
        st::core::JobContext& job) const override {
        const auto mode = req.option_str("mode");
        if (mode == "Throw") throw std::runtime_error("boom");
        if (mode == "BadAlloc") throw std::bad_alloc();
        if (mode == "Int") throw 42;
        if (mode == "Cancel") {
            job.request_cancel();
            job.throw_if_cancelled();
        }
        st::engine::ProcedureOutput out;
        out.scalars["conf"] = req.option_double("conf", -1.0);
        out.scalars["bins"] = req.option_int("bins", -1);
        out.scalars["flag"] = req.option_bool("flag", false) ? 1.0 : 0.0;
        out.scalars["has_target"] = req.options.contains("target") ? 1.0 : 0.0;
        out.scalars["excluded"] = req.is_row_excluded(2) && req.is_row_excluded(7) && !req.is_row_excluded(5);
        out.analysis_summary = req.option_str("text");
        return out;
    }
};

class RequiredProcedure final : public st::engine::IProcedure {
public:
    st::engine::ProcedureMetadata metadata() const override { return {"REQ", "Req", "", "", "", "", {}, {}}; }
    std::vector<st::engine::InputFieldSpec> inputs() const override { return {}; }
    std::vector<st::engine::OptionSpec> options() const override {
        st::engine::OptionSpec usl{"USL", "Upper limit", OptionKind::Double, nullptr, 0, 0, false, {}, ""};
        usl.required = true;
        return {usl};
    }
    std::vector<st::engine::OutputPaneSpec> outputs() const override { return {}; }
    st::core::Result<st::engine::ProcedureOutput> run(const st::model::DataBook&,
                                                      const st::engine::ProcedureRequest&,
                                                      st::core::JobContext&) const override {
        return st::engine::ProcedureOutput{};
    }
};

st::core::Result<st::engine::ProcedureOutput> probe(const nlohmann::json& options,
                                                    const std::string& data = {}) {
    st::model::DataBook book;
    book.active_sheet().add_column(st::model::Column::make_numeric("X", {1.0, 2.0}));
    book.active_sheet().add_column(st::model::Column::make_numeric("Cu, ppm", {1.0, 2.0}));
    st::engine::ProcedureRequest req;
    req.options = options;
    if (!data.empty()) req.inputs["Data"] = data;
    req.excluded_rows = {7, 2, 2};
    st::core::JobContext job;
    return st::engine::execute_procedure(ProbeProcedure{}, book, req, job);
}
}  // namespace

TEST_CASE("execute_procedure turns every exception into an Error", "[contracts]") {
    using st::core::ErrorCode;
    REQUIRE(probe({{"mode", "Throw"}}).error().code == ErrorCode::InvalidArgument);
    REQUIRE(probe({{"mode", "Throw"}}).error().message.find("boom") != std::string::npos);
    REQUIRE(probe({{"mode", "BadAlloc"}}).error().code == ErrorCode::OutOfMemory);
    REQUIRE(probe({{"mode", "Int"}}).error().code == ErrorCode::InvalidArgument);
    REQUIRE(probe({{"mode", "Cancel"}}).error().code == ErrorCode::Cancelled);

    st::engine::ProcedureRegistry reg;
    reg.register_procedure(std::make_shared<ProbeProcedure>());
    st::model::Session session;
    st::engine::ProcedureRequest req;
    req.options["mode"] = "Throw";
    st::core::JobContext job;
    REQUIRE_FALSE(st::engine::AnalysisRunner(reg).run(session, "PROBE", req, job).has_value());
    REQUIRE(session.run_log.size() == 1);
    REQUIRE_FALSE(session.run_log.front().success);

    st::core::JobContext cancelled;
    cancelled.request_cancel();
    const auto res = st::engine::execute_procedure(ProbeProcedure{}, session.databook, {}, cancelled);
    REQUIRE(res.error().code == ErrorCode::Cancelled);
}

TEST_CASE("execute_procedure validates options and fills defaults", "[contracts]") {
    auto out = probe(nlohmann::json::object());
    REQUIRE(out.has_value());
    REQUIRE(out->scalars.at("conf") == 95.0);
    REQUIRE(out->scalars.at("bins") == 0.0);  // default outside the bounds means automatic
    REQUIRE(out->scalars.at("flag") == 1.0);
    REQUIRE(out->scalars.at("has_target") == 0.0);
    REQUIRE(out->scalars.at("excluded") == 1.0);
    REQUIRE(out->warnings.empty());

    out = probe({{"mode", "echo"}, {"CONF", "90"}, {"bins", 5.0}, {"flag", "No"}, {"text", 0.2}, {"target", ""}});
    REQUIRE(out.has_value());
    REQUIRE(out->scalars.at("conf") == 90.0);
    REQUIRE(out->scalars.at("bins") == 5.0);
    REQUIRE(out->scalars.at("flag") == 0.0);
    REQUIRE(out->scalars.at("has_target") == 0.0);
    REQUIRE(out->analysis_summary == "0.2");

    out = probe({{"confidnce", 50}});
    REQUIRE(out.has_value());
    REQUIRE(out->warnings.size() == 1);
    REQUIRE(out->warnings.front().find("confidnce") != std::string::npos);

    const std::vector<nlohmann::json> bad{
        {{"conf", "9x"}}, {{"conf", 1000}}, {{"conf", -50}}, {{"conf", "nan"}}, {{"conf", "inf"}},
        {{"bins", 2.9}}, {{"bins", 4294967297LL}}, {{"bins", "abc"}}, {{"flag", "maybe"}},
        {{"mode", "bogus"}}, {{"conf", nlohmann::json::array({1, 2})}}};
    for (const auto& options : bad) {
        CAPTURE(options.dump());
        const auto res = probe(options);
        REQUIRE_FALSE(res.has_value());
        REQUIRE(res.error().code == st::core::ErrorCode::InvalidArgument);
        REQUIRE(res.error().message.find("Option '") == 0);
    }

    st::core::JobContext job;
    st::engine::ProcedureRequest req;
    REQUIRE_FALSE(st::engine::execute_procedure(RequiredProcedure{}, {}, req, job).has_value());
    req.options["USL"] = 3;
    REQUIRE(st::engine::execute_procedure(RequiredProcedure{}, {}, req, job).has_value());
}

TEST_CASE("execute_procedure validates column inputs", "[contracts]") {
    const auto options = nlohmann::json::object();
    REQUIRE(probe(options, "x").has_value());
    REQUIRE(probe(options, "X, 12.5").has_value());
    REQUIRE(probe(options, "Cu, ppm").has_value());
    REQUIRE(probe(options, "X,\"Cu, ppm\"").has_value());
    const auto res = probe(options, "X,Nope");
    REQUIRE_FALSE(res.has_value());
    REQUIRE(res.error().message == "Input 'Data': column not found: Nope");
}

TEST_CASE("request helpers: list splitting and explicit outputs", "[contracts]") {
    using V = std::vector<std::string>;
    REQUIRE(st::engine::split_column_list("a, b;c\nd") == V{"a", "b", "c", "d"});
    REQUIRE(st::engine::split_column_list("POWER(a,2), b") == V{"POWER(a,2)", "b"});
    REQUIRE(st::engine::split_column_list("\"Cu, ppm\",b") == V{"Cu, ppm", "b"});
    REQUIRE(st::engine::split_column_list("IF(g=\"x,y\",1,0),[a,b]") == V{"IF(g=\"x,y\",1,0)", "[a,b]"});
    REQUIRE(st::engine::split_column_list("Cu (ppm,b") == V{"Cu (ppm", "b"});
    REQUIRE(st::engine::split_column_list("a),b") == V{"a)", "b"});

    st::engine::ProcedureRequest req;
    REQUIRE(req.output_enabled("t"));
    req.outputs_explicit = true;
    REQUIRE_FALSE(req.output_enabled("t"));
    req.enabled_outputs = {"t"};
    REQUIRE(req.output_enabled("t"));

    st::engine::PlotSpec plot;
    plot.series.emplace_back();
    plot.series.back().stacked = true;
    REQUIRE(st::engine::PlotSpec::from_json(plot.to_json()).series.at(0).stacked);
}

TEST_CASE("session: everything survives a save and reload", "[contracts]") {
    const double inf = std::numeric_limits<double>::infinity();
    st::model::Session s;
    s.name = "P";
    s.owner_password_hash = "h1";
    s.user_password_hash = "h2";
    s.read_only_user = true;
    s.preferences.random_seed = 18446744073709551615ULL;
    auto& a = s.databook.sheet(0);
    a.add_column(st::model::Column::make_numeric("x.1", {1.5, inf, -inf, std::nan("")}));
    a.weights.push_back({"w1", {0.5, 0.25}, st::model::ObjectId{7}});
    st::model::TransformTable t;
    t.kind = st::model::TransformTable::Kind::BoxCox;
    t.source_variable = "x.1";
    t.weight_set = "w1";
    t.table = {{1.0, -0.5}, {2.0, 0.5}};
    t.upper = {4, 1.5};
    t.lambda = 0.3;
    a.transforms.push_back(t);
    a.origin_shift = std::array<double, 3>{500000.0, 200000.0, 0.0};
    s.databook.sheet(3).name = "Empty but named";
    st::model::AnalysisInstance inst;
    inst.procedure_id = "ONEVAR";
    inst.outputs_explicit = true;
    const auto analysis_id = s.add_analysis(inst);
    const auto run_id = s.append_run("ONEVAR", false, "bad", 12.5);

    const auto text = s.to_json().dump();
    auto r = st::model::Session::from_json(nlohmann::json::parse(text));
    REQUIRE(r.has_value());
    REQUIRE(r->to_json().dump() == text);
    const auto& b = r->databook.sheet(0);
    REQUIRE(b.columns[0].numeric[1] == inf);
    REQUIRE(b.columns[0].numeric[2] == -inf);
    REQUIRE(std::isnan(b.columns[0].numeric[3]));
    REQUIRE(b.weights.at(0).w == std::vector<double>{0.5, 0.25});
    REQUIRE(b.weights[0].producer == st::model::ObjectId{7});
    REQUIRE(b.transforms.at(0).table == t.table);
    REQUIRE(b.transforms[0].weight_set == t.weight_set);
    REQUIRE(b.transforms[0].upper.option == 4);
    REQUIRE(b.origin_shift == a.origin_shift);
    REQUIRE(r->databook.sheet(3).name == "Empty but named");
    REQUIRE(r->analyses.at(0).outputs_explicit);
    REQUIRE(r->analyses[0].id == analysis_id);
    REQUIRE(r->run_log.at(0).message == "bad");
    REQUIRE(r->owner_password_hash == "h1");
    REQUIRE(r->read_only_user);
    REQUIRE(r->preferences.random_seed == s.preferences.random_seed);
    REQUIRE(r->append_run("X", true, "", 0.0) > run_id);
}

TEST_CASE("session: malformed projects give ParseError", "[contracts]") {
    const std::vector<std::string> bad{
        "[]", "{}", R"({"name":"package","version":"1.0"})", R"({"format":"statstudio.project.v2","sheets":[]})",
        R"({"sheets":{}})", R"({"sheets":[1]})", R"({"sheets":[],"name":5})", R"({"sheets":[{"rev":"x"}]})",
        R"({"sheets":[{"rev":-1}]})", R"({"sheets":[{"index":26}]})",
        R"({"sheets":[{"columns":[{"name":"a","type":9}]}]})", R"({"sheets":[{"columns":[{"name":"a","role":-1}]}]})",
        R"({"sheets":[{"columns":[{"name":"a","values":["text"]}]}]})", R"({"sheets":[],"statlog":[1]})",
        R"({"sheets":[],"analyses":[{"enabled_outputs":[3]}]})"};
    for (const auto& text : bad) {
        CAPTURE(text);
        const auto r = st::model::Session::from_json(nlohmann::json::parse(text));
        REQUIRE_FALSE(r.has_value());
        REQUIRE(r.error().code == st::core::ErrorCode::ParseError);
    }
    // Missing and null fields, as in older files, take their defaults.
    const auto ok = st::model::Session::from_json(nlohmann::json::parse(
        R"({"sheets":[{"name":null,"columns":[{"name":"a","type":0,"values":[1,null]}]}],"preferences":{"alpha":"x"}})"));
    REQUIRE(ok.has_value());
    REQUIRE(ok->databook.sheet(0).columns[0].size() == 2);
    REQUIRE(ok->preferences.alpha == 0.05);
}

TEST_CASE("plots: from_json never throws and keeps NaN reference lines", "[contracts]") {
    st::engine::PlotSpec p;
    p.has_x_bounds = true;
    p.x_min = std::nan("");
    p.ref_lines.emplace_back();
    p.ref_lines.back().value = std::nan("");
    const auto r = st::engine::PlotSpec::from_json(nlohmann::json::parse(p.to_json().dump()));
    REQUIRE(std::isnan(r.ref_lines.at(0).value));
    REQUIRE_FALSE(r.has_x_bounds);
    for (const char* text : {"3", R"({"kind":99,"title":4,"series":[1,{"kind":"x","labels":[1]}],"ref_lines":[null]})"}) {
        REQUIRE_NOTHROW((void)st::engine::PlotSpec::from_json(nlohmann::json::parse(text)));
    }
}

TEST_CASE("databook: dotted column names", "[contracts]") {
    st::model::DataBook book;
    book.sheet(0).add_column(st::model::Column::make_numeric("x.1", {1}));
    book.sheet(1).add_column(st::model::Column::make_numeric("Y", {2}));
    book.sheet(2).add_column(st::model::Column::make_numeric("T.test", {3}));
    std::size_t sheet = 99;
    REQUIRE(book.resolve_column("x.1", &sheet)->numeric[0] == 1.0);
    REQUIRE(sheet == 0);
    REQUIRE(book.resolve_column("A.x.1") != nullptr);
    REQUIRE(book.resolve_column("b.y", &sheet)->numeric[0] == 2.0);
    REQUIRE(sheet == 1);
    REQUIRE(book.resolve_column("T.test", &sheet)->numeric[0] == 3.0);
    REQUIRE(sheet == 2);
    REQUIRE(book.resolve_column("Q.nope") == nullptr);
}

namespace {
class FlakyCommand final : public st::core::ICommand {
public:
    explicit FlakyCommand(bool& fail) : fail_(fail) {}
    std::string label() const override { return "flaky"; }
    st::core::Result<void> execute() override { return act(); }
    st::core::Result<void> undo() override { return act(); }
private:
    st::core::Result<void> act() {
        if (fail_) throw std::runtime_error("boom");
        return {};
    }
    bool& fail_;
};
}  // namespace

TEST_CASE("session: undo and redo survive throwing commands", "[contracts]") {
    st::model::Session s;
    bool fail = false;
    REQUIRE(s.execute(std::make_unique<FlakyCommand>(fail)).has_value());
    fail = true;
    REQUIRE_FALSE(s.execute(std::make_unique<FlakyCommand>(fail)).has_value());
    REQUIRE_FALSE(s.undo().has_value());
    REQUIRE(s.can_undo());
    fail = false;
    REQUIRE(s.undo().has_value());
    fail = true;
    REQUIRE_FALSE(s.redo().has_value());
    REQUIRE(s.can_redo());
    fail = false;
    for (std::size_t i = 0; i < st::model::Session::kMaxUndo + 5; ++i) {
        REQUIRE(s.execute(std::make_unique<FlakyCommand>(fail)).has_value());
    }
    std::size_t depth = 0;
    while (s.can_undo()) { REQUIRE(s.undo().has_value()); ++depth; }
    REQUIRE(depth == st::model::Session::kMaxUndo);

    // An undo that restores an old revision number must not make it repeat.
    s.mark_sheet_changed(0);
    const auto before = s.databook.sheet(0).rev;
    s.mark_sheet_changed(0);
    const auto edited = s.databook.sheet(0).rev;
    s.databook.sheet(0).rev = before;
    s.mark_sheet_changed(0);
    REQUIRE(s.databook.sheet(0).rev > edited);
}

TEST_CASE("registry: duplicates are reported, search covers words and aliases", "[contracts]") {
    st::engine::ProcedureRegistry reg;
    REQUIRE(reg.register_procedure(std::make_shared<ProbeProcedure>()));
    REQUIRE_FALSE(reg.register_procedure(std::make_shared<ProbeProcedure>()));  // replaced, but reported
    REQUIRE(reg.list_all().size() == 1);
    REQUIRE(reg.search("tools probe").size() == 1);
    REQUIRE(reg.search("probe nothing").empty());
    REQUIRE(reg.search("").size() == 1);
}

namespace {
// Stands in for PYTHON_EXEC: reports the policy it was given.
class PolicyProcedure final : public st::engine::IProcedure {
public:
    st::engine::ProcedureMetadata metadata() const override { return {"POLICY", "Policy", "", "", "", "", {}, {}}; }
    std::vector<st::engine::InputFieldSpec> inputs() const override { return {}; }
    std::vector<st::engine::OutputPaneSpec> outputs() const override { return {}; }
    st::core::Result<st::engine::ProcedureOutput> run(const st::model::DataBook&,
                                                      const st::engine::ProcedureRequest& req,
                                                      st::core::JobContext&) const override {
        st::engine::ProcedureOutput out;
        out.scalars["allowed"] = req.external_code.allowed ? 1.0 : 0.0;
        out.scalars["timeout"] = req.external_code.timeout_seconds;
        out.scalars["paths_ok"] = req.external_code.python_path == "C:/secret-py/python.exe" &&
                                  req.external_code.r_path == "C:/secret-r/Rscript.exe";
        return out;
    }
};
}  // namespace

TEST_CASE("external code policy reaches the procedure but no file", "[contracts]") {
    st::engine::ProcedureRegistry reg;
    reg.register_procedure(std::make_shared<PolicyProcedure>());
    st::model::Session session;
    st::core::JobContext job;
    const st::engine::AnalysisRunner runner(reg);

    st::engine::ProcedureRequest req;
    auto out = runner.run(session, "POLICY", req, job);
    REQUIRE(out.has_value());
    REQUIRE(out->scalars.at("allowed") == 0.0);  // off unless the application grants it

    req.external_code = {true, "C:/secret-py/python.exe", "C:/secret-r/Rscript.exe", 7};
    out = runner.run(session, "POLICY", req, job);
    REQUIRE(out.has_value());
    REQUIRE(out->scalars.at("allowed") == 1.0);
    REQUIRE(out->scalars.at("timeout") == 7.0);
    REQUIRE(out->scalars.at("paths_ok") == 1.0);

    // Store the request the way the application does.
    st::model::AnalysisInstance inst;
    inst.procedure_id = "POLICY";
    inst.inputs = req.inputs;
    inst.options = req.options;
    inst.pane_options = req.pane_options;
    session.add_analysis(inst);
    session.preferences = req.preferences;
    const std::string text = session.to_json().dump() + out->to_json().dump();
    for (const char* leak : {"external_code", "python_path", "r_path", "secret-py", "secret-r", "timeout_seconds"}) {
        CAPTURE(leak);
        REQUIRE(text.find(leak) == std::string::npos);
    }

    // A hostile project or option cannot grant the permission.
    const nlohmann::json grant{{"allowed", true}, {"python_path", "C:/evil.exe"}};
    auto hostile = session.to_json();
    hostile["external_code"] = grant;
    hostile["preferences"]["external_code"] = grant;
    hostile["analyses"][0]["external_code"] = grant;
    hostile["analyses"][0]["options"]["external_code"] = grant;
    auto loaded = st::model::Session::from_json(hostile);
    REQUIRE(loaded.has_value());
    st::engine::ProcedureRequest reopened;
    reopened.options = loaded->analyses.at(0).options;
    reopened.preferences = loaded->preferences;
    out = runner.run(*loaded, "POLICY", reopened, job);
    REQUIRE(out.has_value());
    REQUIRE(out->scalars.at("allowed") == 0.0);
}
