// =============================================================================
//  tests/apps/test_cli.cpp — statcli as a process: exit codes, streams, JSON
// =============================================================================

#include "st/app/app_service.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifndef _WIN32
#include <sys/wait.h>
#endif

namespace fs = std::filesystem;
using nlohmann::json;
using st::app::path_from_utf8;
using st::app::path_to_utf8;

namespace {

struct TempDir {
    // The name has characters outside every ANSI code page at once.
    fs::path path = fs::temp_directory_path() /
                    path_from_utf8("statcli_őrlés_Ω_" + std::to_string(std::random_device{}()));
    TempDir() { fs::remove_all(path); fs::create_directories(path); }
    ~TempDir() { std::error_code ec; fs::remove_all(path, ec); }
    [[nodiscard]] std::string file(const std::string& name) const { return path_to_utf8(path / path_from_utf8(name)); }
};

[[nodiscard]] std::string read_all(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::ostringstream os;
    os << in.rdbuf();
    return os.str();
}

void write_all(const std::string& utf8_path, const std::string& bytes) {
    std::ofstream(path_from_utf8(utf8_path), std::ios::binary) << bytes;
}

struct Run {
    int code{-1};
    std::string out;
    std::string err;
};

[[nodiscard]] Run statcli(const TempDir& dir, const std::vector<std::string>& args) {
    const fs::path out = dir.path / "stdout.txt";
    const fs::path err = dir.path / "stderr.txt";
    std::string cmd = "\"" ST_STATCLI_PATH "\"";
    for (const auto& a : args) cmd += " \"" + a + "\"";
    cmd += " >\"" + path_to_utf8(out) + "\" 2>\"" + path_to_utf8(err) + "\"";
    Run r;
#ifdef _WIN32
    r.code = _wsystem(path_from_utf8("\"" + cmd + "\"").wstring().c_str());
#else
    const int rc = std::system(cmd.c_str());
    r.code = WIFEXITED(rc) ? WEXITSTATUS(rc) : -1;
#endif
    r.out = read_all(out);
    r.err = read_all(err);
    return r;
}

[[nodiscard]] bool has(const std::string& text, const std::string& part) {
    return text.find(part) != std::string::npos;
}

}  // namespace

TEST_CASE("CLI: wrong command lines exit with 2 and leave stdout empty", "[cli]") {
    const TempDir dir;
    const std::vector<std::pair<std::vector<std::string>, std::string>> cases{
        {{}, "Usage"},
        {{"frobnicate"}, "unknown command"},
        {{"list", "--category", "Nope"}, "unknown category"},
        {{"list", "--category"}, "missing value after --category"},
        {{"describe"}, "needs a procedure ID"},
        {{"run"}, "needs a procedure ID"},
        {{"run", "ONEVAR", "--sample"}, "missing value after --sample"},
        {{"run", "ONEVAR", "--sample", "--json"}, "missing value after --sample"},
        {{"run", "ONEVAR", "--input", "Data=X"}, "--data"},
        {{"run", "ONEVAR", "--sample", "bodytemp", "--data", "x.csv"}, "only one"},
        {{"run", "ONEVAR", "--sample", "bodytemp", "--input", "Data"}, "name=value"},
        {{"run", "ONEVAR", "--sample", "bodytemp", "--input", "Dta=Temperature"}, "no input 'Dta'"},
        {{"run", "ONEVAR", "--sample", "bodytemp", "--input", "Data=Temperature", "--opt", "bogus=1"}, "no option 'bogus'"},
        {{"self-test", "extra"}, "no arguments"},
        {{"run", "ONEVAR", "--data", "x.csv", "--encoding", "klingon"}, "unknown encoding"},
        {{"run", "PYTHON_EXEC", "--python"}, "missing value after --python"},
        {{"run", "PYTHON_EXEC", "--python", "no/such/python"}, "no such program"},
        {{"run", "PYTHON_EXEC", "--script-timeout", "0"}, "whole number of seconds"},
        {{"script", "x.sgs", "--script-timeout", "5s"}, "whole number of seconds"},
    };
    for (const auto& [args, text] : cases) {
        const Run r = statcli(dir, args);
        INFO(text << " | stderr: " << r.err);
        CHECK(r.code == 2);
        CHECK(r.out.empty());
        CHECK(has(r.err, text));
    }
}

TEST_CASE("CLI: failures of the work itself exit with 1", "[cli]") {
    const TempDir dir;
    for (const auto& args : std::vector<std::vector<std::string>>{
             {"describe", "NOSUCHPROC"},
             {"run", "ONEVAR", "--data", dir.file("missing.csv"), "--input", "Data=x"},
             {"run", "ONEVAR", "--sample", "bodytemp", "--input", "Data=NoSuchColumn"},
             {"run", "ONEVAR", "--sample", "bodytemp", "--input", "Data=Temperature", "--opt", "confidence_level=abc"},
             {"script", dir.file("missing.sgs")}}) {
        const Run r = statcli(dir, args);
        INFO(args.front() << " " << args.back() << " | " << r.err);
        CHECK(r.code == 1);
        CHECK(r.out.empty());
        CHECK_FALSE(r.err.empty());
    }
}

TEST_CASE("CLI: help goes to stdout and succeeds", "[cli]") {
    const TempDir dir;
    for (const std::string cmd : {"list", "describe", "run", "script", "import-gwproj", "self-test"}) {
        const Run r = statcli(dir, {cmd, "--help"});
        CHECK(r.code == 0);
        CHECK(has(r.out, "statcli " + cmd));
        CHECK(r.err.empty());
    }
}

TEST_CASE("CLI: non-ASCII paths and columns; missing values stay valid JSON", "[cli]") {
    const TempDir dir;
    write_all(dir.file("őrlés.csv"), "Érték,b\n1,2\n3,4\n8,2\n");
    const Run r = statcli(dir, {"run", "ONEVAR", "--data", dir.file("őrlés.csv"), "--input", "Data=Érték",
                                "--json", "--html", dir.file("jelentés.html")});
    INFO(r.err);
    REQUIRE(r.code == 0);
    const json j = json::parse(r.out);
    CHECK(j.at("scalars").at("mean").get<double>() == Catch::Approx(4.0));  // (1+3+8)/3
    CHECK(has(r.out, "Érték"));
    CHECK(fs::file_size(path_from_utf8(dir.file("jelentés.html"))) > 0);

    // One observation: SD and friends do not exist.
    write_all(dir.file("one.csv"), "x\n5\n");
    const Run one = statcli(dir, {"run", "ONEVAR", "--data", dir.file("one.csv"), "--input", "Data=x", "--json"});
    if (one.code == 0) CHECK_NOTHROW(json::parse(one.out));
    else CHECK(one.out.empty());

    // The same bytes read as Central and Western European
    write_all(dir.file("enc.csv"), "n\xF5v\n1\n3\n");
    CHECK(statcli(dir, {"run", "ONEVAR", "--data", dir.file("enc.csv"), "--input", "Data=nőv"}).code == 0);
    CHECK(statcli(dir, {"run", "ONEVAR", "--data", dir.file("enc.csv"), "--encoding", "windows-1252",
                        "--input", "Data=nõv"}).code == 0);
    CHECK(statcli(dir, {"run", "ONEVAR", "--data", dir.file("enc.csv"), "--encoding", "windows-1252",
                        "--input", "Data=nőv"}).code == 1);

    // Text that is not UTF-8 must not end the program.
    write_all(dir.file("latin2.csv"), "g,x\n\xF5r,1\n\xF5r,2\nb,3\nb,5\n");
    const Run bad = statcli(dir, {"run", "ONEWAY", "--data", dir.file("latin2.csv"), "--input", "Data=x",
                                  "--input", "Group=g", "--json"});
    INFO(bad.err);
    REQUIRE(bad.code == 0);
    CHECK_NOTHROW(json::parse(bad.out));
}

TEST_CASE("CLI: --save writes the data with the result columns", "[cli]") {
    const TempDir dir;
    // y = 2x + 1, roughly
    write_all(dir.file("line.csv"), "x,y\n1,3\n2,5\n3,7.5\n4,8.5\n5,11\n");
    const Run r = statcli(dir, {"run", "SREG", "--data", dir.file("line.csv"), "--input", "Y=y", "--input", "X=x",
                                "--save", dir.file("out.csv")});
    INFO(r.err);
    REQUIRE(r.code == 0);
    st::app::AppService app;
    REQUIRE(app.import_csv(path_from_utf8(dir.file("out.csv"))));
    const auto& s = app.session().databook.active_sheet();
    REQUIRE(s.col_count() == 4);
    REQUIRE(s.row_count() == 5);
    // Least squares by hand: Sxy = 19.5, Sxx = 10, means 3 and 7.
    CHECK(s.columns[2].numeric[0] == Catch::Approx(7.0 + 1.95 * (1 - 3)));
    CHECK(s.columns[3].numeric[2] == Catch::Approx(7.5 - 7.0));
}

TEST_CASE("CLI: script output as JSON and HTML", "[cli]") {
    const TempDir dir;
    write_all(dir.file("a.sgs"),
              "<statgraphics><data Source=\"sample:bodytemp\" Sheet=\"A\"/>"
              "<proc Name=\"ONEVAR\"><input><Data>Temperature</Data></input></proc></statgraphics>");
    const Run r = statcli(dir, {"script", dir.file("a.sgs"), "--json", "--html", dir.file("a.html")});
    INFO(r.err);
    REQUIRE(r.code == 0);
    const json j = json::parse(r.out);
    CHECK(j.at("procedures_run") == 1);
    CHECK(j.at("errors") == 0);
    CHECK(j.at("outputs").at(0).at("procedure_id") == "ONEVAR");
    CHECK(has(read_all(path_from_utf8(dir.file("a.html"))), "<svg"));

    write_all(dir.file("bad.sgs"), "<statgraphics><proc Name=\"NOPE\"/></statgraphics>");
    CHECK(statcli(dir, {"script", dir.file("bad.sgs")}).code == 1);
}

TEST_CASE("CLI: import-gwproj names the datasets that did not fit", "[cli]") {
    const TempDir dir;
    CHECK(statcli(dir, {"import-gwproj", dir.file("none.gwproj")}).code == 1);
    st::app::AppService app;
    REQUIRE(app.load_sample("cars"));
    REQUIRE(app.export_gwproj(path_from_utf8(dir.file("p.gwproj")), "p"));
    const Run r = statcli(dir, {"import-gwproj", dir.file("p.gwproj"), "--save", dir.file("p.stproj")});
    INFO(r.err);
    CHECK(r.code == 0);
    CHECK(has(r.out, "Imported 1 of 1"));
    st::app::AppService back;
    REQUIRE(back.open_project(path_from_utf8(dir.file("p.stproj"))));
    CHECK(back.session().databook.sheet(0).row_count() == app.session().databook.sheet(0).row_count());
}

TEST_CASE("CLI: scripts need --allow-scripts", "[cli]") {
    const TempDir dir;
    const std::string marker = dir.file("ran.txt");
    std::string slashes = marker;
    std::replace(slashes.begin(), slashes.end(), '\\', '/');
    const std::string code = "script=open('" + slashes + "', 'w').close(); print(6*7)";
    const std::vector<std::string> args{"run", "PYTHON_EXEC", "--sample", "cars", "--opt", code};
    const Run off = statcli(dir, args);
    INFO(off.err);
    CHECK(off.code == 0);
    CHECK(has(off.err, "--allow-scripts"));
    CHECK_FALSE(fs::exists(path_from_utf8(marker)));

    write_all(dir.file("s.sgs"), "<statgraphics><proc Name=\"PYTHON_EXEC\"><options><script>open('" + slashes +
                                     "', 'w').close()</script></options></proc></statgraphics>");
    (void)statcli(dir, {"script", dir.file("s.sgs")});
    CHECK_FALSE(fs::exists(path_from_utf8(marker)));

    auto allowed = args;
    allowed.push_back("--allow-scripts");
    const Run on = statcli(dir, allowed);
    if (on.code != 0 && !fs::exists(path_from_utf8(marker))) SKIP("no usable Python: " << on.err);
    CHECK(has(on.out, "42"));
    CHECK(fs::exists(path_from_utf8(marker)));
    fs::remove(path_from_utf8(marker));
    const Run script = statcli(dir, {"script", dir.file("s.sgs"), "--allow-scripts"});
    INFO(script.out << script.err);
    CHECK(script.code == 0);
    CHECK(fs::exists(path_from_utf8(marker)));
}
