// =============================================================================
//  tests/apps/test_apps.cpp — Catch2 end-to-end tests for st_app
// =============================================================================

#include "st/app/app_service.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <filesystem>
#include <string>

using Catch::Approx;

namespace {

std::filesystem::path make_temp_dir() {
    auto dir = std::filesystem::temp_directory_path() / "statstudio_test_apps";
    std::filesystem::create_directories(dir);
    return dir;
}

}  // namespace

TEST_CASE("AppService registers procedures and exposes domains", "[apps]") {
    st::app::AppService app;
    const auto domains = st::app::compiled_proc_domains();
    REQUIRE(!domains.empty());
    REQUIRE(app.registry().size() > 0);

    const auto samples = st::app::AppService::list_samples();
    REQUIRE(samples.size() >= 7);
}

TEST_CASE("AppService CSV, GeoEAS, and project round-trip", "[apps]") {
    st::app::AppService app;
    REQUIRE(app.load_sample("bodytemp").has_value());
    REQUIRE(app.session().databook.active_sheet().row_count() == 130);

    const auto tmp = make_temp_dir();
    const auto csv_path = tmp / "bodytemp_rt.csv";
    const auto dat_path = tmp / "bodytemp_rt.dat";
    const auto proj_path = tmp / "session_rt.stproj";

    REQUIRE(app.export_csv(csv_path).has_value());
    REQUIRE(app.export_geoeas(dat_path, "BodyTemp").has_value());
    REQUIRE(app.save_project(proj_path).has_value());

    st::app::AppService app2;
    REQUIRE(app2.import_csv(csv_path, ',', 1).has_value());
    REQUIRE(app2.session().databook.sheet(1).row_count() == 130);
    REQUIRE(app2.session().databook.sheet(1).column("Temperature") != nullptr);

    REQUIRE(app2.import_geoeas(dat_path, 2).has_value());
    REQUIRE(app2.session().databook.sheet(2).row_count() == 130);
    REQUIRE(app2.session().databook.sheet(2).column("Temperature") != nullptr);

    st::app::AppService app3;
    REQUIRE(app3.open_project(proj_path).has_value());
    REQUIRE(app3.session().databook.active_sheet().row_count() == 130);
}

TEST_CASE("AppService expression evaluation and computed column", "[apps]") {
    st::app::AppService app;
    REQUIRE(app.load_sample("bodytemp").has_value());

    auto scalar = app.eval_expression("MEAN(Temperature)");
    REQUIRE(scalar.has_value());
    REQUIRE(scalar->is_scalar);
    REQUIRE(scalar->scalar_value == Approx(98.25).margin(0.3));

    auto col_name = app.add_computed_column("TempC", "(Temperature - 32.0) * 5.0 / 9.0");
    REQUIRE(col_name.has_value());
    REQUIRE(*col_name == "TempC");
    const auto* tempc = app.session().databook.active_sheet().column("TempC");
    REQUIRE(tempc != nullptr);
    REQUIRE(tempc->size() == 130);
}

TEST_CASE("AppService runs procedures with Select filter, save_columns, XML, and HTML", "[apps]") {
    st::app::AppService app;
    st::core::JobContext job;

    if (app.registry().contains("ONEVAR")) {
        REQUIRE(app.load_sample("bodytemp").has_value());

        st::engine::ProcedureRequest req;
        req.inputs["Data"] = "Temperature";
        auto out = app.run_procedure("ONEVAR", req, job);
        REQUIRE(out.has_value());
        REQUIRE(!out->tables.empty());
        REQUIRE(!out->plots.empty());

        const std::string html = app.export_html_string(*out);
        REQUIRE(html.find("<svg") != std::string::npos);

        const auto tmp = make_temp_dir();
        const auto html_path = tmp / "onevar.html";
        REQUIRE(app.export_html(*out, html_path).has_value());
        REQUIRE(std::filesystem::exists(html_path));

        // Select filtering should reduce row count
        req.select_expr = "Gender = \"Female\"";
        auto out_f = app.run_procedure("ONEVAR", req, job);
        REQUIRE(out_f.has_value());
        if (out->scalars.contains("count") && out_f->scalars.contains("count")) {
            REQUIRE(out_f->scalars.at("count") < out->scalars.at("count"));
        }

        // Save columns if procedure provides any
        auto saved = app.save_columns(*out);
        REQUIRE(saved.has_value());
    }

    if (app.registry().contains("TWOSAM")) {
        REQUIRE(app.load_sample("bodytemp").has_value());
        st::engine::ProcedureRequest req;
        req.inputs["Data"] = "Temperature";
        req.inputs["Group"] = "Gender";
        auto out = app.run_procedure("TWOSAM", req, job);
        REQUIRE(out.has_value());
        REQUIRE(!out->tables.empty());
    }

    if (app.registry().contains("SREG")) {
        REQUIRE(app.load_sample("cars").has_value());
        st::engine::ProcedureRequest req;
        req.inputs["Y"] = "MPG";
        req.inputs["X"] = "Weight";
        auto out = app.run_procedure("SREG", req, job);
        REQUIRE(out.has_value());
        REQUIRE(out->scalars.contains("r_squared"));
        REQUIRE(out->scalars.at("r_squared") > 0.3);
    }

    if (app.registry().contains("XBARRCHART")) {
        REQUIRE(app.load_sample("process").has_value());
        st::engine::ProcedureRequest req;
        req.inputs["Data"] = "Measurement";
        req.inputs["Subgroup"] = "Subgroup";
        auto out = app.run_procedure("XBARRCHART", req, job);
        REQUIRE(out.has_value());
        REQUIRE(!out->plots.empty());
    }

    if (app.registry().contains("ONEVAR")) {
        const std::string xml =
            "<statgraphics>\n"
            "  <data Source=\"sample:bodytemp\" Sheet=\"A\"/>\n"
            "  <proc Name=\"ONEVAR\">\n"
            "    <input>\n"
            "      <Data>Temperature</Data>\n"
            "    </input>\n"
            "  </proc>\n"
            "</statgraphics>\n";
        auto xres = app.run_xml_script(xml, job);
        REQUIRE(xres.has_value());
        REQUIRE(xres->errors == 0);
        REQUIRE(xres->procedures_run == 1);

        const std::string roundtrip = app.serialize_xml(true, true);
        REQUIRE(roundtrip.find("ONEVAR") != std::string::npos);
    }
}

TEST_CASE("AppService wiring: expr inputs, XML Select, gwcol XML load, undo/redo", "[apps][wiring]") {
    st::app::AppService app;
    REQUIRE(app.load_sample("bodytemp").has_value());
    st::core::JobContext job;

    // 1. On-the-fly expression input (Wrap in Transform...)
    if (app.registry().contains("ONEVAR")) {
        st::engine::ProcedureRequest raw_req;
        raw_req.inputs = {{"Data", "Temperature"}};
        auto raw_res = app.run_procedure("ONEVAR", raw_req, job);
        REQUIRE(raw_res.has_value());

        st::engine::ProcedureRequest log_req;
        log_req.inputs = {{"Data", "LOG(Temperature)"}};
        auto log_res = app.run_procedure("ONEVAR", log_req, job);
        REQUIRE(log_res.has_value());
        REQUIRE(log_res->scalars.at("mean") < raw_res->scalars.at("mean"));
        REQUIRE(log_res->scalars.at("mean") == Catch::Approx(std::log(raw_res->scalars.at("mean"))).epsilon(0.01));

        // 2. XML <Select> filter executes through AppService::run_procedure
        const std::string xml =
            "<statgraphics>\n"
            "  <data Source=\"sample:bodytemp\" Sheet=\"A\"/>\n"
            "  <proc Name=\"ONEVAR\">\n"
            "    <input>\n"
            "      <Data>Temperature</Data>\n"
            "      <Select>Gender = \"Female\" AND Temperature > 98.0</Select>\n"
            "    </input>\n"
            "  </proc>\n"
            "</statgraphics>\n";
        auto xres = app.run_xml_script(xml, job);
        REQUIRE(xres.has_value());
        REQUIRE(xres->errors == 0);
        REQUIRE(xres->procedures_run == 1);
        REQUIRE(xres->outputs.front().scalars.at("count") < raw_res->scalars.at("count"));
        REQUIRE(xres->outputs.front().scalars.at("count") > 0.0);
    }

    // 3. Undo/redo of add_computed_column & save_columns
    const std::size_t cols_before = app.session().databook.active_sheet().col_count();
    auto comp = app.add_computed_column("TempF2", "Temperature + 1.0");
    REQUIRE(comp.has_value());
    REQUIRE(app.session().databook.active_sheet().col_count() == cols_before + 1);
    REQUIRE(app.session().can_undo());
    REQUIRE(app.session().undo().has_value());
    REQUIRE(app.session().databook.active_sheet().col_count() == cols_before);
    REQUIRE(app.session().can_redo());
    REQUIRE(app.session().redo().has_value());
    REQUIRE(app.session().databook.active_sheet().col_count() == cols_before + 1);

    // 4. XML script loading a .gwcol file
    const auto tmp_gwcol = std::filesystem::temp_directory_path() / "st_wiring_test.gwcol";
    REQUIRE(app.export_gwcol(tmp_gwcol).has_value());
    const std::string gw_xml =
        "<statgraphics>\n"
        "  <data Source=\"" + tmp_gwcol.string() + "\" Sheet=\"B\"/>\n"
        "  <proc Name=\"ONEVAR\"><input><Data>Temperature</Data></input></proc>\n"
        "</statgraphics>\n";
    auto gx = app.run_xml_script(gw_xml, job);
    std::error_code ec;
    std::filesystem::remove(tmp_gwcol, ec);
    REQUIRE(gx.has_value());
    REQUIRE(gx->errors == 0);
    REQUIRE(gx->procedures_run == 1);
}
