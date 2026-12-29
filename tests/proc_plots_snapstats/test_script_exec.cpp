// PYTHON_EXEC / R_EXEC with real interpreters. Without one the tests are reported as skipped.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "st/core/job.hpp"
#include "st/engine/registry.hpp"
#include "st/model/column.hpp"
#include "st/model/datasheet.hpp"
#include "st/proc/plots_snapstats.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

using namespace st::engine;
using namespace st::model;
namespace fs = std::filesystem;

namespace {

std::string u8(const char8_t* s) {
    const std::u8string t(s);
    return {t.begin(), t.end()};
}

std::string text(const fs::path& p) {
    const auto s = p.generic_u8string();
    return {s.begin(), s.end()};
}

// Private temporary root for one test, with blanks and non-ASCII letters in its name. The variables that
// select the temporary folder point to it, so tests running in parallel do not see each other's files.
class TempRoot {
public:
    TempRoot() : old_(fs::temp_directory_path()) {
        std::random_device rd;
        path_ = old_ / fs::path(u8"st őrülő teszt " + fs::path(std::to_string(rd())).u8string());
        fs::create_directories(path_);
        select(path_);
    }
    ~TempRoot() {
        select(old_);
        std::error_code ec;
        fs::remove_all(path_, ec);
    }
    TempRoot(const TempRoot&) = delete;
    TempRoot& operator=(const TempRoot&) = delete;
    [[nodiscard]] const fs::path& path() const { return path_; }

private:
    static void select(const fs::path& p) {
#ifdef _WIN32
        SetEnvironmentVariableW(L"TMP", p.c_str());
        SetEnvironmentVariableW(L"TEMP", p.c_str());
#else
        ::setenv("TMPDIR", p.c_str(), 1);
#endif
    }
    fs::path old_, path_;
};

struct ScriptBench {
    TempRoot temp;
    ProcedureRegistry reg;
    DataBook db;
    st::core::JobContext job;
    ProcedureRequest req;

    ScriptBench() {
        st::proc::register_plots_snapstats_procedures(reg);
        auto& sh = db.active_sheet();
        sh.add_column(Column::make_numeric("x", {1, 2, 3, std::numeric_limits<double>::quiet_NaN()}));
        sh.add_column(Column::make_text(u8(u8"név"), {u8(u8"árvíz"), "007", "a \"q\", b", "NA"}));
        req.external_code.allowed = true;
        req.external_code.timeout_seconds = 60;
    }
    st::core::Result<ProcedureOutput> run(const std::string& id, const std::string& script) {
        req.options = {{"script", script}};
        return execute_procedure(*reg.find(id), db, req, job);
    }
    // Nothing may be left in the temporary folder.
    bool clean() const { return fs::is_empty(temp.path()); }
    bool available(const std::string& id) {
        const auto r = run(id, id == "R_EXEC" ? "x <- 1" : "pass");
        if (!r) UNSCOPED_INFO(r.error().message);
        return r.has_value() || r.error().code != st::core::ErrorCode::FileNotFound;
    }
};

std::string text_of(const ProcedureOutput& o, const char* key) {
    const auto* t = o.find_table(key);
    return t ? t->summary_text : std::string();
}

bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

}  // namespace

#define NEED(bench, id) \
    if (!(bench).available(id)) SKIP("No interpreter for " id " on this machine")

TEST_CASE("Python script gets the data and returns columns", "[proc_plots_snapstats][script]") {
    ScriptBench b;
    NEED(b, "PYTHON_EXEC");
    auto r = b.run("PYTHON_EXEC", u8(u8"names = list(data)\n"
                                     u8"print('őű', names[1], list(data['név'])[:3])\n"
                                     u8"with open('results.csv', 'w', encoding='utf-8') as f:\n"
                                     u8"    f.write('double,label\\n')\n"
                                     u8"    for v, s in zip(data['x'], data['név']):\n"
                                     u8"        f.write(('%r,\"é%s\"\\n' % (2 * v, str(s)[:3])) if v == v and v is not None else ',\"z\"\\n')\n"));
    INFO((r ? std::string() : r.error().message));
    REQUIRE(r.has_value());
    CHECK(r->scalars.at("executed") == 1.0);
    CHECK(has(text_of(*r, "output"), u8(u8"őű név ['árvíz', '007', 'a \"q\", b']")));
    REQUIRE(r->saveable_columns.size() == 2);
    const auto& d = r->saveable_columns[0].column;
    CHECK(d.numeric.at(2) == 6.0);
    CHECK(d.is_missing(3));
    CHECK(r->saveable_columns[1].column.text.at(0) == u8(u8"éárv"));
    CHECK(b.clean());

    // With a selection the script sees 2 rows, and results go back to datasheet rows 2 and 3.
    b.req.excluded_rows = {0, 3};
    r = b.run("PYTHON_EXEC", "print(len(data['x']))\nopen('results.csv','w').write('r\\n10\\n20\\n')\n");
    REQUIRE(r.has_value());
    CHECK(text_of(*r, "output") == "2\n");
    const auto& back = r->saveable_columns.at(0).column;
    REQUIRE(back.size() == 3);
    CHECK(back.is_missing(0));
    CHECK(back.numeric[1] == 10.0);
    CHECK(back.numeric[2] == 20.0);
}

TEST_CASE("Failing Python scripts are errors", "[proc_plots_snapstats][script]") {
    ScriptBench b;
    NEED(b, "PYTHON_EXEC");
    auto r = b.run("PYTHON_EXEC", "x = 1\nthis is ( not python\n");
    REQUIRE_FALSE(r.has_value());
    CHECK(has(r.error().message, "SyntaxError"));
    CHECK(has(r.error().message, "line 2"));
    r = b.run("PYTHON_EXEC", "import sys\nprint('partial')\nsys.stderr.write('boom')\nsys.exit(3)\n");
    REQUIRE_FALSE(r.has_value());
    CHECK(has(r.error().message, "exit code 3"));
    CHECK(has(r.error().message, "boom"));
    CHECK(b.clean());
}

TEST_CASE("Python output on both pipes does not deadlock and is capped", "[proc_plots_snapstats][script]") {
    ScriptBench b;
    NEED(b, "PYTHON_EXEC");
    auto r = b.run("PYTHON_EXEC", "import sys\nfor i in range(3000):\n    sys.stderr.write('e' * 499 + '\\n')\n    sys.stdout.write('o' * 499 + '\\n')\n");
    REQUIRE(r.has_value());
    CHECK(text_of(*r, "output").size() == 1500000);
    CHECK(text_of(*r, "messages").size() == 1500000);
    r = b.run("PYTHON_EXEC", "import sys\nsys.stdout.write('x' * 6000000)\n");
    REQUIRE(r.has_value());
    CHECK(text_of(*r, "output").size() == 4u * 1024u * 1024u);
    CHECK(std::any_of(r->warnings.begin(), r->warnings.end(), [](const auto& w) { return has(w, "4 MB"); }));
    // Standard input is closed: input() must fail at once instead of hanging.
    CHECK_FALSE(b.run("PYTHON_EXEC", "input()").has_value());
}

TEST_CASE("Timeout and cancellation kill the whole process tree", "[proc_plots_snapstats][script]") {
    ScriptBench b;
    NEED(b, "PYTHON_EXEC");
    const auto mark = b.temp.path() / "child_mark.txt";
    // The child would write the file after 4 s if it survived its parent.
    const std::string script = "import subprocess, sys, time\n"
                               "subprocess.Popen([sys.executable, '-c', \"import time; time.sleep(4); open(r'" + text(mark) +
                               "', 'w').write('alive')\"])\n";

    b.req.external_code.timeout_seconds = 2;
    auto start = std::chrono::steady_clock::now();
    auto r = b.run("PYTHON_EXEC", script + "time.sleep(60)\n");
    REQUIRE_FALSE(r.has_value());
    CHECK(has(r.error().message, "2 seconds"));
    CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(15));

    b.req.external_code.timeout_seconds = 60;
    start = std::chrono::steady_clock::now();
    {
        std::jthread canceller([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(1500));
            b.job.request_cancel();
        });
        r = b.run("PYTHON_EXEC", script + "time.sleep(60)\n");
    }
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().code == st::core::ErrorCode::Cancelled);
    CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(15));

    std::this_thread::sleep_for(std::chrono::seconds(5));
    CHECK_FALSE(fs::exists(mark));
    CHECK(b.clean());
}

TEST_CASE("The data frame name is a plain identifier", "[proc_plots_snapstats][script]") {
    ScriptBench b;
    const auto run = [&](const char* id, const std::string& name, const std::string& script) {
        b.req.options = {{"script", script}, {"dataframe", name}};
        return execute_procedure(*b.reg.find(id), b.db, b.req, b.job);
    };
    for (const char* id : {"PYTHON_EXEC", "R_EXEC"}) {
        for (const std::string name : {"x': 1}); open('trace.txt', 'w'); ({'y", "x\ny", "a b", "1x", "_load", "x;y", "x\"", "x'", "a.b", "x\\", "d\xC3\xA9", "", "if", "#"}) {
            INFO(id << ": " << name);
            const auto r = run(id, name, "1");
            REQUIRE_FALSE(r.has_value());
            CHECK(r.error().code == st::core::ErrorCode::InvalidArgument);
        }
        CHECK_FALSE(run(id, std::string(101, 'x'), "1").has_value());
    }
    CHECK_FALSE(run("PYTHON_EXEC", "lambda", "1").has_value());
    CHECK_FALSE(run("R_EXEC", "NULL", "1").has_value());
    CHECK(b.clean());

    if (b.available("PYTHON_EXEC")) {
        const auto r = run("PYTHON_EXEC", "sales_2024", "print(len(sales_2024['x']), 'data' in globals())");
        REQUIRE(r.has_value());
        CHECK(has(text_of(*r, "output"), "4 False"));
    }
    if (b.available("R_EXEC")) {
        // Names of functions that the driver itself calls must not break it.
        for (const std::string name : {"sales_2024", "c", "names", "list"}) {
            const auto r = run("R_EXEC", name, "cat(nrow(" + name + "), names(" + name + ")[1])");
            INFO((r ? std::string() : r.error().message + r.error().detail));
            REQUIRE(r.has_value());
            CHECK(has(text_of(*r, "output"), "4 x"));
        }
    }
}

TEST_CASE("The timeout option only shortens the time limit", "[proc_plots_snapstats][script]") {
    ScriptBench b;
    NEED(b, "PYTHON_EXEC");
    const auto run = [&](const nlohmann::json& timeout, int policy, const char* script) {
        b.req.external_code.timeout_seconds = policy;
        b.req.options = {{"script", script}, {"timeout", timeout}};
        return execute_procedure(*b.reg.find("PYTHON_EXEC"), b.db, b.req, b.job);
    };
    const char* sleeper = "import time\ntime.sleep(40)";
    auto r = run(2, 60, sleeper);
    REQUIRE_FALSE(r.has_value());
    CHECK(has(r.error().message, "after 2 seconds"));
    r = run(86400, 2, sleeper);
    REQUIRE_FALSE(r.has_value());
    CHECK(has(r.error().message, "after 2 seconds"));
    r = run(nullptr, 2, sleeper);
    REQUIRE_FALSE(r.has_value());
    CHECK(has(r.error().message, "after 2 seconds"));
    r = run(500, 60, "pass");
    REQUIRE(r.has_value());
    std::string limit;
    for (const auto& row : r->find_table("status")->rows) if (std::get<std::string>(row[0]) == "Time limit (seconds)") limit = std::get<std::string>(row[1]);
    CHECK(limit.starts_with("60 "));
    for (const double bad : {0.0, -5.0, 1e9}) {
        r = run(bad, 2, sleeper);  // refused, or limited all the same
        CHECK_FALSE(r.has_value());
    }
    CHECK(b.clean());
}

TEST_CASE("A missing or relative interpreter path is a clear error", "[proc_plots_snapstats][script]") {
    ScriptBench b;
    for (const char* path : {"C:/no/such/python.exe", "python.exe", "/no/such/python"}) {
        b.req.external_code.python_path = path;
        const auto r = b.run("PYTHON_EXEC", "print(1)");
        REQUIRE_FALSE(r.has_value());
        CHECK(r.error().code == st::core::ErrorCode::FileNotFound);
        CHECK(has(r.error().message, path));
    }
}

TEST_CASE("The working folder may contain non-ASCII characters and spaces", "[proc_plots_snapstats][script]") {
    ScriptBench b;
    NEED(b, "PYTHON_EXEC");
    const auto r = b.run("PYTHON_EXEC", "import os\nprint(os.getcwd())\nopen('results.csv', 'w').write('a\\n1\\n')\nopen('p.png', 'w').close()\n");
    REQUIRE(r.has_value());
    CHECK(has(text_of(*r, "output"), u8(u8"st őrülő teszt")));
    CHECK(r->saveable_columns.size() == 1);
    // The empty p.png is no picture.
    CHECK(r->images.empty());
    CHECK(std::any_of(r->warnings.begin(), r->warnings.end(), [](const auto& w) { return has(w, "p.png is not a valid PNG"); }));
    CHECK(b.clean());
}

TEST_CASE("R scripts run on the data", "[proc_plots_snapstats][script]") {
    ScriptBench b;
    NEED(b, "R_EXEC");
    auto r = b.run("R_EXEC", u8(u8"cat('sum', sum(data$x, na.rm = TRUE), as.character(data[['név']][1:2]), nrow(data), '\\n')\n"
                                u8"write.csv(data.frame(sq = data$x^2, s = as.character(data[['név']])), 'results.csv', row.names = FALSE, fileEncoding = 'UTF-8')\n"));
    INFO((r ? std::string() : r.error().message));
    REQUIRE(r.has_value());
    CHECK(has(text_of(*r, "output"), u8(u8"sum 6 árvíz 007 4")));
    REQUIRE(r->saveable_columns.size() == 2);
    CHECK(r->saveable_columns[0].column.numeric.at(2) == 9.0);
    CHECK(r->saveable_columns[0].column.is_missing(3));
    CHECK(r->saveable_columns[1].column.text.at(1) == "007");
    CHECK(r->saveable_columns[1].column.text.at(3) == "NA");

    r = b.run("R_EXEC", "stop('bad thing')");
    REQUIRE_FALSE(r.has_value());
    CHECK(has(r.error().message, "bad thing"));
    CHECK_FALSE(b.run("R_EXEC", "x <- (").has_value());
    b.req.external_code.timeout_seconds = 2;
    r = b.run("R_EXEC", "Sys.sleep(60)");
    REQUIRE_FALSE(r.has_value());
    CHECK(has(r.error().message, "2 seconds"));
    CHECK(b.clean());
}

TEST_CASE("Pictures written by a Python script are returned", "[proc_plots_snapstats][script]") {
    ScriptBench b;
    NEED(b, "PYTHON_EXEC");
    const std::string head = "png = b'\\x89PNG\\r\\n\\x1a\\n'\n";
    auto r = b.run("PYTHON_EXEC", head + "open('b.png', 'wb').write(png + b'1')\nopen('a.svg', 'w').write('<svg xmlns=\"http://www.w3.org/2000/svg\"/>')\n"
                                         "open('bad.svg', 'w').write('text')\nopen('big.png', 'wb').write(png + bytes(21 * 1024 * 1024))\n");
    REQUIRE(r.has_value());
    REQUIRE(r->images.size() == 2);
    CHECK(r->images[0].title == "a.svg");
    CHECK(r->images[0].mime == "image/svg+xml");
    CHECK(r->images[1].title == "b.png");
    CHECK(r->images[1].mime == "image/png");
    CHECK(r->images[1].bytes == std::string("\x89PNG\r\n\x1a\n1"));
    CHECK(r->warnings.size() == 2);
    r = b.run("PYTHON_EXEC", head + "for i in range(23):\n    open('p%02d.png' % i, 'wb').write(png)\n");
    REQUIRE(r.has_value());
    CHECK(r->images.size() == 20);
    CHECK(r->images.back().title == "p19.png");
    REQUIRE(r->warnings.size() == 1);
    CHECK(has(r->warnings[0], "3 more"));
}

TEST_CASE("Open matplotlib figures are saved once", "[proc_plots_snapstats][script]") {
    ScriptBench b;
    NEED(b, "PYTHON_EXEC");
    if (!b.run("PYTHON_EXEC", "import matplotlib.pyplot").has_value()) SKIP("matplotlib is not installed");
    // Figure 1 is saved by the script and stays open, 2 is only shown, 3 is empty, 4 is closed.
    const auto r = b.run("PYTHON_EXEC", "import os, sys\nimport matplotlib.pyplot as plt\nplt.plot([1, 2])\nplt.savefig('mine.png')\n"
                                        "plt.figure()\nplt.plot([2, 1])\nplt.show()\nplt.figure()\nplt.figure()\nplt.plot([1])\nplt.close()\n"
                                        "os.chdir('tmp')\nsys.exit(0)\n");
    INFO((r ? std::string() : r.error().message));
    REQUIRE(r.has_value());
    REQUIRE(r->images.size() == 2);
    CHECK(r->images[0].title == "figure_002.png");
    CHECK(r->images[1].title == "mine.png");
    CHECK(b.clean());
}

namespace {
// Width and height from the header of a PNG file
std::vector<int> png_size(const std::string& data) {
    const auto at = [&](std::size_t i) {
        int v = 0;
        for (std::size_t k = 0; k < 4; ++k) v = 256 * v + static_cast<unsigned char>(data.at(i + k));
        return v;
    };
    return {at(16), at(20)};
}
}  // namespace

TEST_CASE("Unselected rows can be passed as missing values", "[proc_plots_snapstats][script]") {
    for (const std::string id : {"PYTHON_EXEC", "R_EXEC"}) {
        ScriptBench b;
        if (!b.available(id)) continue;
        const bool python = id == "PYTHON_EXEC";
        const std::string script = python ? "import csv\nrows = len(data['x'])\nwith open('results.csv', 'w', newline='') as f:\n    w = csv.writer(f)\n    w.writerow(['x'])\n"
                                            "    w.writerows([[('' if v is None or v != v else v)] if v == v and v is not None else ['NA'] for v in data['x']])\nprint('rows', rows)\n"
                                          : "cat('rows', nrow(data))\nwrite.csv(data.frame(x = data$x), 'results.csv', row.names = FALSE)\n";
        b.req.excluded_rows = {1};
        auto r = b.run(id, script);
        INFO((r ? std::string() : r.error().message));
        REQUIRE(r.has_value());
        CHECK(has(text_of(*r, "output"), "rows 3"));

        b.req.options = {{"script", script}, {"remove_unselected_rows", false}};
        r = execute_procedure(*b.reg.find(id), b.db, b.req, b.job);
        INFO((r ? std::string() : r.error().message));
        REQUIRE(r.has_value());
        CHECK(has(text_of(*r, "output"), "rows 4"));
        const auto& x = r->saveable_columns.at(0).column;
        REQUIRE(x.size() == 4);
        CHECK(x.numeric.at(0) == 1.0);
        CHECK(x.is_missing(1));  // the unselected row
        CHECK(x.numeric.at(2) == 3.0);
        CHECK(b.clean());
    }
}

TEST_CASE("The graph size reaches Python and R", "[proc_plots_snapstats][script]") {
    ScriptBench b;
    const auto size = [&](const std::string& id, const std::string& script, nlohmann::json options) {
        options["script"] = script;
        b.req.options = std::move(options);
        const auto r = execute_procedure(*b.reg.find(id), b.db, b.req, b.job);
        INFO((r ? std::string() : r.error().message));
        REQUIRE(r.has_value());
        REQUIRE(r->images.size() == 1);
        return png_size(r->images[0].bytes);
    };
    if (b.available("R_EXEC")) {
        CHECK(size("R_EXEC", "plot(1:3)", {}) == std::vector{960, 720});
        CHECK(size("R_EXEC", "plot(1:3)", {{"graph_width", 5.0}, {"graph_height", 4.5}}) == std::vector{600, 540});
        CHECK(size("R_EXEC", "plot(1:3)", {{"graph_width", 5.0}}) == std::vector{600, 720});
    }
    if (b.available("PYTHON_EXEC") && b.run("PYTHON_EXEC", "import matplotlib.pyplot").has_value()) {
        const std::string script = "import matplotlib.pyplot as plt\nplt.figure(dpi=100)\nplt.plot([1, 2])\n";
        CHECK(size("PYTHON_EXEC", script, {{"graph_width", 5.0}, {"graph_height", 3.0}}) == std::vector{500, 300});
    }
    b.req.options = {{"script", "1"}, {"graph_width", 1000.0}};
    CHECK_FALSE(execute_procedure(*b.reg.find("R_EXEC"), b.db, b.req, b.job).has_value());
}

TEST_CASE("R plots on the default device are returned", "[proc_plots_snapstats][script]") {
    ScriptBench b;
    NEED(b, "R_EXEC");
    auto r = b.run("R_EXEC", "plot(1:3)\nhist(c(1, 2, 2, 3))\n");
    INFO((r ? std::string() : r.error().message));
    REQUIRE(r.has_value());
    REQUIRE(r->images.size() == 2);
    CHECK(r->images[0].title == "Rplot001.png");
    CHECK(r->images[1].title == "Rplot002.png");
    CHECK(r->images[0].bytes != r->images[1].bytes);
    CHECK(r->warnings.empty());
    // No plot, an empty page, and the script's own device; dev.off() then a new default device.
    r = b.run("R_EXEC", "x <- 1");
    REQUIRE(r.has_value());
    CHECK(r->images.empty());
    r = b.run("R_EXEC", "plot.new()");
    REQUIRE(r.has_value());
    CHECK(r->images.empty());
    r = b.run("R_EXEC", "png('own.png')\nplot(1)\ninvisible(dev.off())\nplot(2)\ninvisible(dev.off())\nplot(3:1)\n");
    REQUIRE(r.has_value());
    CHECK(r->images.size() == 3);
    CHECK(b.clean());
}

TEST_CASE("A printed ggplot is returned", "[proc_plots_snapstats][script]") {
    ScriptBench b;
    // Packages belong to one R version, so try every installed one.
    std::vector<std::string> candidates = {""};
    std::error_code ec;
    for (fs::directory_iterator it("C:/Program Files/R", ec), end; !ec && it != end; it.increment(ec)) {
        const auto exe = it->path() / "bin" / "Rscript.exe";
        if (fs::exists(exe)) candidates.push_back(text(exe));
    }
    for (const auto& exe : candidates) {
        b.req.external_code.r_path = exe;
        if (!b.run("R_EXEC", "library(ggplot2)").has_value()) continue;
        // ggplotGrob() opens a page of its own, which stays empty.
        const auto r = b.run("R_EXEC", "library(ggplot2)\np <- ggplot(data.frame(a = 1:3), aes(a, a)) + geom_point()\n"
                                       "g <- ggplotGrob(p)\ninvisible(dev.off())\np\n");
        INFO((r ? std::string() : r.error().message));
        REQUIRE(r.has_value());
        CHECK(r->images.size() == 1);
        return;
    }
    SKIP("No R with ggplot2 on this machine");
}

TEST_CASE("Control characters in column names reach the scripts unchanged", "[proc_plots_snapstats][script]") {
    ScriptBench b;
    auto& sh = b.db.active_sheet();
    sh.add_column(Column::make_text("a\rb\tc\nd\x01\"\\e", {"p", "q", "r", "s"}));
    sh.add_column(Column::make_numeric("n\r1", {1, 2, 3, 4}));
    if (b.available("PYTHON_EXEC")) {
        const auto r = b.run("PYTHON_EXEC", "print(list(data['a\\rb\\tc\\nd\\x01\"\\\\e'])[3], sum(data['n\\r1']))");
        INFO((r ? std::string() : r.error().message));
        REQUIRE(r.has_value());
        CHECK(has(text_of(*r, "output"), "s 10"));
    } else {
        WARN("Python was not found; that part is skipped");
    }
    if (!b.available("R_EXEC")) SKIP("No interpreter for R_EXEC on this machine");
    const auto r = b.run("R_EXEC", "cat(as.character(data[['a\\rb\\tc\\nd\\x01\"\\\\e']])[4], sum(data[['n\\r1']]))");
    INFO((r ? std::string() : r.error().message));
    REQUIRE(r.has_value());
    CHECK(has(text_of(*r, "output"), "s 10"));
}
