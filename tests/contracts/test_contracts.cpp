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
#include <memory>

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
