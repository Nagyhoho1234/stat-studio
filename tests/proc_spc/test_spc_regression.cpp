// Regression tests for the SPC audit findings (SPC-01 to SPC-43). Expected values come from
// the worked examples of the product specification, from the published standards, or from an
// independent calculation named in the comment (scipy, or a hand formula).
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "st/core/job.hpp"
#include "st/engine/registry.hpp"
#include "st/model/datasheet.hpp"
#include "st/proc/spc.hpp"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

using Catch::Approx;
using namespace st::engine;
using namespace st::model;

namespace {

using NumCol = std::pair<std::string, std::vector<double>>;
using TextCol = std::pair<std::string, std::vector<std::string>>;
using Inputs = std::map<std::string, std::string>;
constexpr double kMissing = std::numeric_limits<double>::quiet_NaN();

struct Sheet {
    DataBook db;
    Sheet() = default;
    Sheet(std::initializer_list<NumCol> nums, std::initializer_list<TextCol> texts = {}) {
        for (const auto& c : nums) db.active_sheet().add_column(Column::make_numeric(c.first, c.second));
        for (const auto& c : texts) db.active_sheet().add_column(Column::make_text(c.first, c.second));
    }
};

const ProcedureRegistry& registry() {
    static const ProcedureRegistry reg = [] {
        ProcedureRegistry r;
        st::proc::register_spc_procedures(r);
        return r;
    }();
    return reg;
}

st::core::Result<ProcedureOutput> run(const std::string& id, const Sheet& sheet, Inputs inputs = {},
                                      nlohmann::json options = nlohmann::json::object(),
                                      std::vector<size_t> excluded = {}) {
    ProcedureRequest req;
    req.inputs = std::move(inputs);
    req.options = std::move(options);
    req.excluded_rows = std::move(excluded);
    st::core::JobContext job;
    const auto proc = registry().find(id);
    REQUIRE(proc != nullptr);
    return execute_procedure(*proc, sheet.db, req, job);
}

ProcedureOutput ok(const std::string& id, const Sheet& sheet, Inputs inputs = {},
                   nlohmann::json options = nlohmann::json::object(), std::vector<size_t> excluded = {}) {
    auto res = run(id, sheet, std::move(inputs), std::move(options), std::move(excluded));
    INFO(id << ": " << (res ? std::string("ok") : res.error().message));
    REQUIRE(res.has_value());
    return *res;
}

std::string error_of(const std::string& id, const Sheet& sheet, Inputs inputs = {},
                     nlohmann::json options = nlohmann::json::object()) {
    const auto res = run(id, sheet, std::move(inputs), std::move(options));
    INFO(id);
    REQUIRE_FALSE(res.has_value());
    return res.error().message;
}

bool contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

const TableOutput& table(const ProcedureOutput& out, const std::string& key) {
    const auto it = std::find_if(out.tables.begin(), out.tables.end(), [&](const TableOutput& t) { return t.key == key; });
    INFO("table " << key);
    REQUIRE(it != out.tables.end());
    return *it;
}

double num(const CellValue& c) {
    if (const auto* d = std::get_if<double>(&c)) return *d;
    if (const auto* i = std::get_if<int64_t>(&c)) return static_cast<double>(*i);
    return kMissing;
}

std::string text(const CellValue& c) {
    const auto* s = std::get_if<std::string>(&c);
    return s ? *s : std::string();
}

const PlotSeries* series(const PlotSpec* plot, const std::string& name) {
    if (!plot) return nullptr;
    for (const auto& s : plot->series) {
        if (s.name == name) return &s;
    }
    return nullptr;
}

const std::vector<double> kNoise = {10.1, 9.7, 10.4, 9.9, 10.2, 9.8, 10.0, 10.5, 9.6, 10.3,
                                    9.9, 10.1, 10.2, 9.7, 10.0, 10.3, 9.8, 10.1, 9.9, 10.4};

// AIAG MSA example: 10 parts, operators A, B, C, 3 trials (rows are parts).
Sheet aiag_grr() {
    const std::vector<double> m = {
        0.29, 0.41, 0.64, 0.08, 0.25, 0.07, 0.04, -0.11, -0.15,
        -0.56, -0.68, -0.58, -0.47, -1.22, -0.68, -1.38, -1.13, -0.96,
        1.34, 1.17, 1.27, 1.19, 0.94, 1.34, 0.88, 1.09, 0.67,
        0.47, 0.50, 0.64, 0.01, 1.03, 0.20, 0.14, 0.20, 0.11,
        -0.80, -0.92, -0.84, -0.56, -1.20, -1.28, -1.46, -1.07, -1.45,
        0.02, -0.11, -0.21, -0.20, 0.22, 0.06, -0.29, -0.67, -0.49,
        0.59, 0.75, 0.66, 0.47, 0.55, 0.83, 0.02, 0.01, 0.21,
        -0.31, -0.20, -0.17, -0.63, 0.08, -0.34, -0.46, -0.56, -0.49,
        2.26, 1.99, 2.01, 1.80, 2.12, 2.19, 1.77, 1.45, 1.87,
        -1.36, -1.25, -1.31, -1.68, -1.62, -1.50, -1.49, -1.77, -2.16};
    std::vector<std::string> p, o;
    for (int i = 0; i < 10; ++i) {
        for (int j = 0; j < 9; ++j) {
            p.push_back("P" + std::to_string(i + 1));
            o.push_back(std::string(1, static_cast<char>('A' + j / 3)));
        }
    }
    return Sheet({{"M", m}}, {{"P", p}, {"O", o}});
}
const Inputs kGage = {{"Measurement", "M"}, {"Part", "P"}, {"Operator", "O"}};

}  // namespace

// ---------------------------------------------------------------------------- SPC-01, 17, 18

TEST_CASE("SPC-01/17: bad option text is reported, not ignored or truncated", "[proc_spc][options]") {
    const Sheet s({{"X", kNoise}});
    const Inputs in = {{"Data", "X"}};
    CHECK(contains(error_of("CAPABILITY1", s, in, {{"LSL", "abc"}, {"USL", 13}}), "abc"));
    CHECK(contains(error_of("CAPABILITY1", s, in, {{"LSL", "7,5"}, {"USL", 13}}), "7,5"));
    CHECK(contains(error_of("XBARRCHART", s, in, {{"TargetSigma", -2}}), "TargetSigma"));
    CHECK(contains(error_of("XCHART", s, in, {{"TargetMean", "abc"}}), "abc"));
    CHECK_FALSE(run("XBARRCHART", s, in, {{"SubgroupSize", 0}}).has_value());
    CHECK_FALSE(run("XBARRCHART", s, in, {{"SigmaMultiplier", "nan"}}).has_value());
    CHECK_FALSE(run("CAPABILITYMVNEW", Sheet({{"a", kNoise}, {"b", kNoise}}), {{"Variables", "a,b"}},
                    {{"LSLList", "abc,1"}, {"USLList", "13,24"}}).has_value());
}

TEST_CASE("SPC-01/13/18: degenerate data give errors, not fabricated numbers", "[proc_spc][degenerate]") {
    const std::vector<double> five(12, 5.0);
    const Sheet constant({{"X", five}});
    const Inputs in = {{"Data", "X"}};
    for (const char* id : {"EWMA", "MACHART", "CUSUMCHART", "TABULARCUSUM", "CUSCORECHART", "ARIMACHART", "XCHART",
                           "XBARRCHART", "XBARSCHART", "XBARSSCHART", "MEDIANRCHART"}) {
        INFO(id);
        CHECK_FALSE(run(id, constant, in).has_value());
    }
    const nlohmann::json limits = {{"LSL", 4}, {"USL", 6}};
    for (const char* id : {"CAPABILITY1", "CAPABILITY2", "ACCEPTCHART"}) {
        INFO(id);
        CHECK_FALSE(run(id, constant, in, limits).has_value());
    }

    // Every procedure, on empty, tiny and huge data: a result has finite scalars.
    const double m = kMissing, h = 1e300;
    const std::vector<std::vector<double>> data = {{m, m, m, m, m, m}, {1.5, m, m, m, m, m}, {1.5, 2.0, 2.2, m, m, m}, {h, -h, h, 5, h, 2}};
    for (const auto& x : data) {
        const Sheet s({{"a", x}, {"b", {2.5, 9, 4, 1, 2, 8}}}, {{"g", {"x", "y", "x", "y", "x", "y"}}});
        for (const auto& meta : registry().list_all()) {
            const auto proc = registry().find(meta.id);
            Inputs inputs;
            for (const auto& f : proc->inputs()) {
                const bool list = f.kind == InputKind::NumericColumnList || f.kind == InputKind::AnyColumnList;
                inputs[f.key] = f.kind == InputKind::AnyColumn ? "g" : (list && f.key != "Data" ? "a,b" : (f.key == "SampleSize" ? "b" : "a"));
            }
            const auto res = run(meta.id, s, inputs);
            if (!res) continue;
            for (const auto& [key, value] : res->scalars) {
                INFO(meta.id << " " << key);
                CHECK(std::isfinite(value));
            }
        }
    }
}

// ---------------------------------------------------------------------------- MIL-STD tables

TEST_CASE("SPC-02: MIL-STD-1916 attributes plans come from the standard", "[proc_spc][milstd]") {
    // Specification example: lot 3073-5440, VL IV, normal -> code D, n = 160, i = 815, f = 1/34.
    const auto o = ok("MILSTD1916_ATTR", {}, {}, {{"LotSize", 4000}, {"VL", 4}});
    CHECK(o.scalars.at("sample_size") == 160);
    CHECK(o.scalars.at("clearance_number") == 815);
    CHECK(text(table(o, "continuous").rows.at(1).at(1)) == "1/34");
    CHECK(ok("MILSTD1916_ATTR", {}, {}, {{"LotSize", 4000}, {"VL", 4}, {"InspectionType", "Tightened"}}).scalars.at("sample_size") == 384);
    CHECK(ok("MILSTD1916_ATTR", {}, {}, {{"LotSize", 4000}, {"VL", 4}, {"InspectionType", "Reduced"}}).scalars.at("sample_size") == 64);
    CHECK(ok("MILSTD1916_ATTR", {}, {}, {{"LotSize", 50000}, {"VL", 7}, {"InspectionType", "Tightened"}}).scalars.at("sample_size") == 8192);
    // Table I puts lots of 100 at VL VII in code A, n = 1280: more than the lot.
    CHECK(contains(error_of("MILSTD1916_ATTR", {}, {}, {{"LotSize", 100}, {"VL", 7}}), "100% inspection"));
}

TEST_CASE("SPC-03: MIL-STD-1916 variables plans depend on the lot size", "[proc_spc][milstd]") {
    // Specification example: lot 2-170, VL I -> code A, n = 4, k = 1.21, F = 0.370.
    const auto a = ok("MILSTD1916_VAR", {}, {}, {{"LotSize", 100}, {"VL", 1}});
    CHECK(a.scalars.at("sample_size") == 4);
    CHECK(a.scalars.at("k_factor") == Approx(1.21));
    CHECK(a.scalars.at("f_factor") == Approx(0.370));
    // numpy simulation of all acceptance conditions (10^6 lots): 0.7565
    CHECK(a.scalars.at("pa_at_5pct") == Approx(0.7565).margin(0.006));
    CHECK(ok("MILSTD1916_VAR", {}, {}, {{"LotSize", 100000}, {"VL", 1}}).scalars.at("sample_size") == 9);

    // xbar 195, s 8.49, USL 209 -> k = 1.649, accepted.
    const auto acc = ok("MILSTD1916_VAR", {}, {}, {{"LotSize", 100}, {"VL", 1}, {"Mean", 195}, {"Sigma", 8.49}, {"USL", 209}});
    CHECK(acc.scalars.at("accepted") == 1.0);
    const Sheet d({{"X", {200, 201, 202, 203}}});
    // k = (203.5 - 201.5) / 1.291 = 1.55 passes; with USL 202.9 one unit is out and the lot fails.
    CHECK(ok("MILSTD1916_VAR", d, {{"Data", "X"}}, {{"LotSize", 100}, {"VL", 1}, {"USL", 203.5}}).scalars.at("accepted") == 1.0);
    CHECK(ok("MILSTD1916_VAR", d, {{"Data", "X"}}, {{"LotSize", 100}, {"VL", 1}, {"USL", 202.9}}).scalars.at("accepted") == 0.0);
}

TEST_CASE("SPC-04/41: MIL-STD-105E plans come from the standard", "[proc_spc][milstd]") {
    struct Case { int lot; const char* level; double aql; const char* type; int n; int ac; int re; };
    const std::vector<Case> cases = {
        {400, "II", 1.0, "Normal", 50, 1, 2},    {1000, "II", 1.0, "Normal", 80, 2, 3},   {20, "II", 2.5, "Normal", 5, 0, 1},
        {120, "II", 1.0, "Normal", 13, 0, 1},   // F has an up arrow to E
        {50, "II", 0.65, "Normal", 20, 0, 1},   // D has a down arrow to F
        {5000, "II", 1.0, "Normal", 200, 5, 6},  {20000, "II", 0.4, "Normal", 315, 3, 4}, {1000, "II", 15.0, "Normal", 80, 21, 22},
        {1000, "II", 1.0, "Tightened", 80, 1, 2}, {1000, "II", 1.0, "Reduced", 32, 1, 3},
        {60, "I", 1.0, "Normal", 13, 0, 1},      {1000, "S-4", 1.0, "Normal", 13, 0, 1}, {1000, "III", 1.0, "Normal", 125, 3, 4},
        {2000000, "III", 0.025, "Tightened", 3150, 1, 2}};
    for (const auto& c : cases) {
        INFO(c.lot << " " << c.level << " " << c.aql << " " << c.type);
        const auto o = ok("MILSTD105E", {}, {}, {{"LotSize", c.lot}, {"InspectionLevel", c.level}, {"AQL", c.aql},
                                                  {"InspectionType", c.type}, {"Attribute", "Nonconformities per unit"}});
        CHECK(o.scalars.at("sample_size") == c.n);
        CHECK(o.scalars.at("accept_number") == c.ac);
        CHECK(o.scalars.at("reject_number") == c.re);
    }
    // scipy: binom.cdf(2, 80, .01) and the root of binom.cdf(2, 80, p) = .10
    const auto s = ok("MILSTD105E", {}, {}, {{"LotSize", 1000}, {"AQL", 1.0}});
    CHECK(s.scalars.at("pa_at_aql") == Approx(0.95344681).epsilon(1e-6));
    CHECK(s.scalars.at("ltpd_10pct") == Approx(0.06515967).epsilon(1e-5));

    // Specification example: double plan, code H, 32 + 32, Ac/Re 0/2 and 1/2; Pa(5%) about 0.25.
    const auto d = ok("MILSTD105E", {}, {}, {{"LotSize", 400}, {"AQL", 1.0}, {"Plan", "Double"}});
    const auto& rows = table(d, "stages").rows;
    REQUIRE(rows.size() == 2);
    const std::vector<std::vector<double>> want = {{1, 32, 32, 0, 2}, {2, 32, 64, 1, 2}};
    for (size_t i = 0; i < 2; ++i) {
        for (size_t j = 0; j < 5; ++j) CHECK(num(rows[i][j]) == want[i][j]);
    }
    CHECK(d.scalars.at("asn_at_aql") == Approx(32 + 32 * 32 * 0.01 * std::pow(0.99, 31)).epsilon(1e-9));
    const auto* oc = series(d.find_plot("oc_plot"), "OC Curve");
    REQUIRE(oc != nullptr);
    const auto at = std::lower_bound(oc->x.begin(), oc->x.end(), 5.0) - oc->x.begin();
    CHECK(oc->y[static_cast<size_t>(at)] == Approx(0.2569).margin(0.01));

    // Table IV-A, code J, AQL 1.0: seven samples of 20, no acceptance on the first one.
    const auto m = ok("MILSTD105E", {}, {}, {{"LotSize", 1000}, {"AQL", 1.0}, {"Plan", "Multiple"}});
    REQUIRE(table(m, "stages").rows.size() == 7);
    CHECK(m.scalars.at("sample_size") == 20);
    CHECK(text(table(m, "stages").rows[0][3]) == "not permitted");
    CHECK(m.scalars.at("accept_number") == 4);
    CHECK(m.scalars.at("pa_at_aql") == Approx(0.95).margin(0.02));
    // Ac = 0 plans have no double version: the standard refers to the single plan.
    const auto z = ok("MILSTD105E", {}, {}, {{"LotSize", 120}, {"AQL", 1.0}, {"Plan", "Double"}});
    CHECK(z.scalars.at("stages") == 1);
    CHECK_FALSE(z.warnings.empty());

    CHECK(contains(error_of("MILSTD105E", {}, {}, {{"AQL", 1.2}}), "no plans for this AQL"));
    CHECK_FALSE(run("MILSTD105E", {}, {}, {{"AQL", 15.0}}).has_value());
    CHECK(contains(error_of("MILSTD105E", {}, {}, {{"LotSize", 10}, {"AQL", 1.0}}), "100% inspection"));
}

TEST_CASE("SPC-34: MIL-STD-414 plans and decisions", "[proc_spc][milstd]") {
    // 1957 tables: lot 41-65, level IV -> E; n = 7, k = 1.62, M = 3.55 at AQL 1.0.
    const auto a = ok("MILSTD414", {}, {}, {{"LotSize", 50}, {"AQL", 1.0}});
    CHECK(a.scalars.at("sample_size") == 7);
    CHECK(a.scalars.at("k_factor") == Approx(1.62));
    CHECK(a.scalars.at("max_pct_nonconforming") == Approx(3.55));
    // Tightened uses the AQL .65 column; the known-sigma plan has n = 3, k = 1.56.
    CHECK(ok("MILSTD414", {}, {}, {{"LotSize", 50}, {"InspectionType", "Tightened"}}).scalars.at("k_factor") == Approx(1.75));
    const auto k = ok("MILSTD414", {}, {}, {{"LotSize", 50}, {"Variability", "Known"}});
    CHECK(k.scalars.at("sample_size") == 3);
    CHECK(k.scalars.at("k_factor") == Approx(1.56));
    // Table D-4 as printed: code K, AQL .04 -> n = 3, M = .114.
    const auto r = ok("MILSTD414", {}, {}, {{"LotSize", 1000}, {"AQL", 0.04}, {"Variability", "Known"}, {"InspectionType", "Reduced"}});
    CHECK(r.scalars.at("sample_size") == 3);
    CHECK(r.scalars.at("max_pct_nonconforming") == Approx(0.114));
    CHECK(contains(error_of("MILSTD414", {}, {}, {{"AQL", 0.04}, {"InspectionType", "Tightened"}}), "Not available"));
    CHECK(contains(error_of("MILSTD414", {}, {}, {{"AQL", 15.0}, {"InspectionType", "Reduced"}}), "Not available"));

    // Specification example (revised code letters): n = 5, M = 3.33%, estimate 2.172%, accepted.
    const nlohmann::json spec = {{"CodeLetters", "Revised"}, {"LotSize", 40}, {"InspectionLevel", "II"}, {"AQL", 1.0},
                                 {"Mean", 195}, {"Sigma", 8.8}, {"USL", 209}};
    const auto e = ok("MILSTD414", {}, {}, spec);
    CHECK(e.scalars.at("sample_size") == 5);
    CHECK(e.scalars.at("est_pct_nonconforming") == Approx(2.172).margin(0.0005));
    CHECK(e.scalars.at("accepted") == 1.0);
    auto other = spec;
    other["LotSize"] = 500;
    CHECK(contains(error_of("MILSTD414", {}, {}, other), "Not available"));
}

TEST_CASE("SPC-06/07: SPRT sample numbers and the comparison plan", "[proc_spc][sampling]") {
    // Wald: (.95 ln(.1/.95) + .05 ln(.9/.05)) / (.01 ln 5 + .99 ln(.95/.99)) and the same at p2.
    const double a = std::log(0.1 / 0.95), b = std::log(0.9 / 0.05);
    const auto drift = [](double p) { return p * std::log(5.0) + (1 - p) * std::log(0.95 / 0.99); };
    const auto o = ok("SEQSAMPLING", {});
    CHECK(o.scalars.at("asn_p1") == Approx((0.95 * a + 0.05 * b) / drift(0.01)).epsilon(1e-9));
    CHECK(o.scalars.at("asn_p1") == Approx(80.619).epsilon(1e-4));
    CHECK(o.scalars.at("asn_p2") == Approx(57.548).epsilon(1e-4));
    // scipy search over binom.cdf: smallest c with both risks met is n = 132, c = 3.
    CHECK(o.scalars.at("equiv_single_n") == 132);
    CHECK(o.scalars.at("equiv_single_c") == 3);
    // Close qualities need a large plan; the old answer was a made-up (500, 10).
    const auto c = ok("SEQSAMPLING", {}, {}, {{"AQL", 0.01}, {"LTPD", 0.012}});
    CHECK(c.scalars.at("equiv_single_n") > 10000);
    CHECK_FALSE(run("SEQSAMPLING", {}, {}, {{"AQL", 0.3}, {"LTPD", 0.1}}).has_value());
}

// ---------------------------------------------------------------------------- control charts

TEST_CASE("SPC-05: Cuscore limits follow the detector", "[proc_spc][cuscore]") {
    std::vector<double> x(100);
    for (size_t i = 0; i < x.size(); ++i) x[i] = (i % 2 == 0) ? 1.0 : -1.0;
    const Sheet s({{"X", x}});
    const auto run_type = [&](const char* type) {
        return ok("CUSCORECHART", s, {{"Data", "X"}}, {{"FaultType", type}, {"TargetMean", 0}, {"TargetSigma", 1}});
    };
    // 3 sigma sqrt(sum r^2): sine of period 12 over 100 points gives 21.3717 (specification).
    CHECK(run_type("Sine").scalars.at("limit") == Approx(21.3717).epsilon(1e-5));
    CHECK(run_type("Step").scalars.at("limit") == Approx(30.0).epsilon(1e-12));
    CHECK(run_type("Ramp").scalars.at("limit") == Approx(3.0 * std::sqrt(338350.0)).epsilon(1e-12));
    CHECK(run_type("Spike").scalars.at("limit") == Approx(3.0).epsilon(1e-12));
    CHECK(run_type("Bump").scalars.at("limit") == Approx(3.0 * std::sqrt(5.0)).epsilon(1e-12));
    for (const char* type : {"Step", "Ramp", "Drift", "Spike", "Sine", "Bump"}) {
        INFO(type);
        CHECK(run_type(type).scalars.at("ooc_count") == 0.0);
    }
    x[50] = 6.0;
    const auto hit = ok("CUSCORECHART", Sheet({{"X", x}}), {{"Data", "X"}}, {{"FaultType", "Spike"}, {"TargetMean", 0}, {"TargetSigma", 1}});
    CHECK(hit.scalars.at("ooc_count") == 1.0);
}

TEST_CASE("SPC-08: NP chart uses the center of each sample", "[proc_spc][npchart]") {
    const Sheet s({{"D", {5, 5, 50, 5}}, {"N", {100, 100, 1000, 100}}});
    const auto o = ok("NPCHART", s, {{"Data", "D"}, {"SampleSize", "N"}});
    CHECK(o.scalars.at("ooc_count") == 0.0);
    CHECK(table(o, "violations").rows.empty());
    CHECK(o.scalars.at("ucl_first") == Approx(5 + 3 * std::sqrt(100 * 0.05 * 0.95)).epsilon(1e-9));
}

TEST_CASE("SPC-09: zone rules use the true sigma when the lower limit is clamped", "[proc_spc][runs]") {
    // n = 2: LCL(R) = 0 and D4 = 3.267. A range of 0.3 Rbar lies 0.9 true sigma below the center
    // line, but beyond two thirds of the distance to the clamped limit.
    std::vector<double> x;
    for (int i = 0; i < 12; ++i) {
        const double r = (i % 3 == 2) ? 2.4 : 0.3;
        x.push_back(10.0);
        x.push_back(10.0 + r);
    }
    const auto o = ok("XBARRCHART", Sheet({{"X", x}}), {{"Data", "X"}}, {{"SubgroupSize", 2}});
    CHECK(table(o, "r_violations").rows.empty());
}

TEST_CASE("SPC-19: V-mask agrees with the tabular CUSUM from the first point", "[proc_spc][cusum]") {
    const Sheet s({{"X", {13, 13, 13, 10, 10, 10}}});
    const nlohmann::json o = {{"TargetMean", 10}, {"TargetSigma", 1}};
    // C+ with K = .5: 2.5, 5.0, 7.5, 7.0, 6.5, 6.0; H = 5 is exceeded at points 3 to 6.
    CHECK(ok("TABULARCUSUM", s, {{"Data", "X"}}, o).scalars.at("ooc_count") == 4.0);
    CHECK(ok("CUSUMCHART", s, {{"Data", "X"}}, o).scalars.at("ooc_count") == 4.0);
}

TEST_CASE("SPC-21: missing values neither shift subgroups nor join moving ranges", "[proc_spc][missing]") {
    const double m = kMissing;
    const auto o = ok("XBARRCHART", Sheet({{"X", {1, 2, 3, m, 4, 5, 6, 7, 8}}}), {{"Data", "X"}}, {{"SubgroupSize", 3}});
    // Subgroups {1,2,3}, {4,5}, {6,7,8}: mean of all values weighted by size is 36/8.
    CHECK(o.scalars.at("subgroups") == 3.0);
    CHECK(o.scalars.at("xbar_cl") == Approx(36.0 / 8.0).epsilon(1e-12));

    // Moving ranges 1, 1 | 1, 1, 1: the jump across the gap does not count.
    const auto x = ok("XCHART", Sheet({{"X", {1, 2, 1, m, m, 9, 8, 9, 8}}}), {{"Data", "X"}});
    CHECK(x.scalars.at("mr_cl") == Approx(1.0).epsilon(1e-12));
    // An interactively excluded row leaves a gap as well.
    const auto e = ok("XCHART", Sheet({{"X", {1, 2, 1, 50, 9, 8, 9, 8}}}), {{"Data", "X"}}, nlohmann::json::object(), {3});
    CHECK(e.scalars.at("mr_cl") == Approx(1.0).epsilon(1e-12));
}

TEST_CASE("SPC-25: impossible counts are refused and fractional sizes kept", "[proc_spc][attributes]") {
    const Inputs in = {{"Data", "D"}, {"SampleSize", "N"}};
    const Sheet over({{"D", {5, 120}}, {"N", {100, 100}}}), negative({{"D", {5, -3}}, {"N", {100, 100}}});
    CHECK(contains(error_of("PCHART", over, in), "Row 2"));
    CHECK(contains(error_of("NPCHART", over, in), "Row 2"));
    for (const char* id : {"PCHART", "NPCHART", "CCHART", "UCHART"}) CHECK_FALSE(run(id, negative, in).has_value());
    CHECK_FALSE(run("PCHART", Sheet({{"D", {5, 6}}, {"N", {100, 100}}}), in, {{"TargetP", 5}}).has_value());
    // u-bar = 18 / 2.3 with inspection units .4, .5, 1.4; UCL(1) = u + 3 sqrt(u / .4).
    const auto u = ok("UCHART", Sheet({{"D", {5, 6, 7}}, {"N", {0.4, 0.5, 1.4}}}), in);
    CHECK(num(table(u, "table").rows[0][1]) == Approx(0.4));
    CHECK(u.scalars.at("ucl_first") == Approx(18 / 2.3 + 3 * std::sqrt(18 / 2.3 / 0.4)).epsilon(1e-9));
}

TEST_CASE("SPC-26: signals of the dispersion chart are listed", "[proc_spc][violations]") {
    // One wild pair in otherwise quiet data.
    std::vector<double> x;
    for (int i = 0; i < 60; ++i) x.push_back(1.0 + 0.1 * (i % 3));
    x[20] = -9;
    x[21] = 12;
    const Sheet s({{"X", x}});
    const std::vector<std::vector<std::string>> cases = {{"XBARSCHART", "s_violations"}, {"XCHART", "mr_violations"},
                                                         {"MEDIANRCHART", "r_violations"}, {"XBARSSCHART", "violations"},
                                                         {"XBARRCHART", "r_violations"}};
    for (const auto& c : cases) {
        INFO(c[0]);
        const auto o = ok(c[0], s, {{"Data", "X"}});
        CHECK(o.alert_status == "alert");
        CHECK_FALSE(table(o, c[1]).rows.empty());
    }
    table(ok("XBARSSCHART", s, {{"Data", "X"}}), "xbar_violations");
}

TEST_CASE("SPC-27: center line of the R chart follows the subgroup size", "[proc_spc][unequal]") {
    const Sheet s({{"X", {10.1, 9.8, 10.3, 9.9, 10.2, 11, 9.5, 10, 10.4, 9.7, 10.6, 9.9, 10, 10.2, 9.6}},
                   {"G", {1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4}}});
    const auto o = ok("XBARRCHART", s, {{"Data", "X"}, {"Subgroup", "G"}});
    const auto* plot = o.find_plot("r_plot");
    REQUIRE(plot != nullptr);
    const std::vector<double> d2 = {1.128, 2.534, 1.693, 2.059};  // Montgomery, n = 2, 6, 3, 4
    const double sigma = o.scalars.at("sigma_within");
    const auto cl = std::find_if(plot->series.begin(), plot->series.end(), [](const PlotSeries& p) { return p.name.rfind("CL", 0) == 0; });
    REQUIRE(cl != plot->series.end());
    REQUIRE(cl->y.size() == 4);
    for (size_t i = 0; i < 4; ++i) CHECK(cl->y[i] == Approx(d2[i] * sigma).epsilon(1e-3));
}

TEST_CASE("SPC-28: zone rules flag only points inside the zone", "[proc_spc][runs]") {
    const Sheet s({{"X", {0, 2.5, 2.5, 0, 0.1, -0.1}}});
    const auto o = ok("XCHART", s, {{"Data", "X"}}, {{"TargetMean", 0}, {"TargetSigma", 1}});
    const auto& rows = table(o, "violations").rows;
    REQUIRE(rows.size() == 1);
    CHECK(text(rows[0][0]) == "3");
    CHECK(num(rows[0][2]) == 2.0);

    // Rules E, F and G of the specification: 15 points within 1 sigma, 8 beyond 2 sigma, 8 alternating.
    const auto count = [](double size, int n, double rule) {
        std::vector<double> x;
        for (int i = 0; i < n; ++i) x.push_back(i % 2 == 0 ? size : -size);
        const auto e = ok("XCHART", Sheet({{"X", x}}), {{"Data", "X"}},
                          {{"TargetMean", 0}, {"TargetSigma", 1}, {"ExtendedRunsRules", true}});
        const auto& v = table(e, "violations").rows;
        return std::count_if(v.begin(), v.end(), [&](const auto& r) { return num(r[2]) == rule; });
    };
    CHECK(count(0.5, 14, 6) == 0);
    CHECK(count(0.5, 16, 6) == 2);
    CHECK(count(2.5, 7, 7) == 0);
    CHECK(count(2.5, 9, 7) == 2);
    CHECK(count(0.5, 7, 8) == 0);
    CHECK(count(0.5, 9, 8) == 2);
}

TEST_CASE("SPC-29: separate runs of one code stay separate subgroups", "[proc_spc][subgroups]") {
    const Sheet s({{"X", {1, 2, 3, 4, 5, 6, 7, 8, 9}}}, {{"G", {"a", "a", "b", "c", "c", "a", "a", "d", "d"}}});
    const auto o = ok("XBARRCHART", s, {{"Data", "X"}, {"Subgroup", "G"}});
    const auto& rows = table(o, "table").rows;
    REQUIRE(rows.size() == 4);
    const std::vector<double> means = {1.5, 4.5, 6.5, 8.5};
    for (size_t i = 0; i < 4; ++i) CHECK(num(rows[i][2]) == Approx(means[i]));
    CHECK_FALSE(o.warnings.empty());  // "b" has one value and is left out
}

TEST_CASE("SPC-31: tool wear chart does not depend on row order", "[proc_spc][toolwear]") {
    const Inputs in = {{"Data", "X"}, {"Time", "T"}};
    const auto a = ok("TOOLWEARCHART", Sheet({{"X", {1, 2.2, 3.1, 3.9, 5.2, 6}}, {"T", {1, 2, 3, 4, 5, 6}}}), in);
    const auto b = ok("TOOLWEARCHART", Sheet({{"X", {1, 6, 2.2, 5.2, 3.1, 3.9}}, {"T", {1, 6, 2, 5, 3, 4}}}), in);
    CHECK(a.scalars.at("sigma_mr") == Approx(b.scalars.at("sigma_mr")).epsilon(1e-9));
    for (const auto& p : a.plots) CHECK_FALSE(p.x_label.empty());
    CHECK_FALSE(run("TOOLWEARCHART", Sheet({{"X", {1, 2, 3.1, 4, 5.2}}, {"T", {1, 1, 1, 1, 1}}}), in).has_value());
}

TEST_CASE("SPC-15/32: acceptance chart needs limits and reports a process that is too wide", "[proc_spc][acceptchart]") {
    const Sheet s({{"X", kNoise}});
    const Inputs in = {{"Data", "X"}};
    CHECK(contains(error_of("ACCEPTCHART", s, in), "specification limit"));
    CHECK(contains(error_of("ACCEPTCHART", s, in, {{"LSL", 9.9}, {"USL", 10.1}, {"TargetSigma", 0.5}}), "too wide"));
    // UCL = USL - z(.99) sigma + 3 sigma / sqrt(5); beta risk: USL - z(.99) sigma - z(.95) sigma / sqrt(5).
    const auto a = ok("ACCEPTCHART", s, in, {{"USL", 12}, {"TargetSigma", 0.5}});
    CHECK(a.scalars.at("ucl_first") == Approx(12 - 2.3263479 * 0.5 + 3 * 0.5 / std::sqrt(5.0)).epsilon(1e-8));
    CHECK_FALSE(a.scalars.contains("lcl_first"));
    const auto b = ok("ACCEPTCHART", s, in, {{"USL", 12}, {"TargetSigma", 0.5}, {"Method", "Beta Risk"}});
    CHECK(b.scalars.at("ucl_first") == Approx(12 - 2.3263479 * 0.5 - 1.6448536 * 0.5 / std::sqrt(5.0)).epsilon(1e-8));
}

TEST_CASE("SPC-33: capability control charts use exact limits", "[proc_spc][capchart]") {
    // Specification example: target Cpk 2.0, n = 40, limits 1.47471 and 3.04702.
    const auto v = ok("CAPCHARTV", Sheet({{"C", {1.9, 2.1, 2.0, 2.2, 1.8, 2.0, 2.1, 1.9}}}), {{"Data", "C"}},
                      {{"SampleSize", "40"}, {"TargetCpk", 2.0}});
    CHECK(v.scalars.at("ucl_first") == Approx(3.04702).epsilon(1e-4));
    CHECK(v.scalars.at("lcl_first") == Approx(1.47471).epsilon(1e-4));
    // Poisson mean 5: upper limit 13, probability beyond it .000698 (scipy poisson.sf(13, 5) = .00069798998).
    const auto a = ok("CAPCHARTA", Sheet({{"D", {4, 6, 5, 5, 3, 7}}}), {{"Data", "D"}},
                      {{"Parameter", "Rate"}, {"SampleSize", 1}});
    CHECK(a.scalars.at("ucl_first") == Approx(13.0));
    CHECK(a.scalars.at("alpha_upper_first") == Approx(0.00069798998).epsilon(1e-6));
}

TEST_CASE("Rare event charts use the fitted distribution", "[proc_spc][gchart][tchart]") {
    // Constant sum check: m = 20 counts with total 82 -> p = (19/20) / (4.1 + 1).
    const std::vector<double> g = {1, 2, 1, 2, 3, 1, 0, 6, 11, 2, 0, 13, 4, 0, 2, 2, 10, 3, 1, 18};
    const auto o = ok("GCHART", Sheet({{"X", g}}), {{"Data", "X"}});
    CHECK(o.scalars.at("p_est") == Approx(0.95 / 5.1).epsilon(1e-9));
    CHECK(o.scalars.at("lcl") == Approx(0.0).margin(1e-12));
    CHECK_FALSE(run("GCHART", Sheet({{"X", {-5, -3, -2}}}), {{"Data", "X"}}).has_value());
    CHECK_FALSE(run("TCHART", Sheet({{"X", {0, 1, 2, 4, 5}}}), {{"Data", "X"}}).has_value());
    // The Weibull limits are the .00135, .5 and .99865 points of the fitted distribution.
    const auto t = ok("TCHART", Sheet({{"X", {3, 8, 5, 12, 7, 9, 4, 6, 10, 15, 2, 8}}}), {{"Data", "X"}});
    const double shape = t.scalars.at("shape"), scale = t.scalars.at("scale");
    // Maximum likelihood equations solved with scipy.optimize.brentq
    CHECK(shape == Approx(2.1873725).epsilon(1e-5));
    CHECK(scale == Approx(8.3932133).epsilon(1e-5));
    CHECK(t.scalars.at("cl_t") == Approx(scale * std::pow(std::log(2.0), 1 / shape)).epsilon(1e-9));
    CHECK(t.scalars.at("ucl_t") == Approx(scale * std::pow(-std::log(0.00135), 1 / shape)).epsilon(1e-3));
}

TEST_CASE("SPC-40: chart constants for large subgroups", "[proc_spc][constants]") {
    // Two subgroups of 100 with range 1: sigma = 1 / d2(100) = 1 / 5.01519, and
    // UCL(R) = 1 + 3 d3/d2 with d3(100) = .6052 (numerical integration in Python).
    std::vector<double> x;
    for (int i = 0; i < 200; ++i) x.push_back(static_cast<double>(i % 100) / 99.0);
    const auto o = ok("XBARRCHART", Sheet({{"X", x}}), {{"Data", "X"}}, {{"SubgroupSize", 100}});
    CHECK(o.scalars.at("sigma_within") == Approx(1.0 / 5.01519).epsilon(1e-4));
    CHECK(o.scalars.at("r_ucl") == Approx(1.0 + 3 * 0.6052 / 5.01519).epsilon(1e-4));
}

TEST_CASE("SPC-22/42: T-squared is scale free and separates the phases", "[proc_spc][tsquared]") {
    const std::vector<double> a = {9.058, 9.771, 9.565, 8.661, 12.242, 9.838, 9.291, 9.079, 10.078, 10.38,
                                   11.285, 9.894, 10.341, 10.878, 10.686, 9.256, 10.979, 10.603, 9.232, 8.082};
    const std::vector<double> b = {23.672, 20.767, 19.452, 17.307, 17.68, 20.43, 19.842, 18.685, 20.743, 21.383,
                                   19.507, 20.92, 19.565, 22.748, 19.324, 18.883, 21.014, 19.897, 15.77, 19.251};
    auto as = a, bs = b;
    for (double& v : as) v *= 1e-6;
    for (double& v : bs) v *= 1e6;
    const Sheet s({{"a", a}, {"b", b}}), scaled({{"a", as}, {"b", bs}});
    const Inputs in = {{"Variables", "a,b"}};
    // numpy/scipy reference values
    const auto o = ok("TSQUARED", s, in, {{"CovarianceMethod", "Successive differences"}});
    CHECK(o.scalars.at("t2_max") == Approx(8.17138552).epsilon(1e-7));
    CHECK(o.scalars.at("ucl") == Approx(9.04912547).epsilon(1e-6));
    const auto p2 = ok("TSQUARED", s, in, {{"Phase", "Phase II"}, {"BaselineRows", 12}});
    CHECK(p2.scalars.at("t2_max") == Approx(7.64967247).epsilon(1e-7));
    CHECK(p2.scalars.at("ucl") == Approx(26.97728217).epsilon(1e-6));
    CHECK(contains(error_of("TSQUARED", s, in, {{"Phase", "Phase II"}}), "BaselineRows"));

    for (const char* id : {"TSQUARED", "MEWMA"}) {
        INFO(id);
        const char* key = std::string(id) == "MEWMA" ? "final_t2" : "t2_max";
        CHECK(ok(id, scaled, in).scalars.at(key) == Approx(ok(id, s, in).scalars.at(key)).epsilon(1e-8));
    }
    CHECK(ok("MVTOLERANCE", scaled, in).scalars.at("pct_inside") == ok("MVTOLERANCE", s, in).scalars.at("pct_inside"));
    const Sheet singular({{"a", {1, 2, 3, 4, 5, 6, 7}}, {"b", {2, 4, 6, 8, 10, 12, 14}}});
    for (const char* id : {"TSQUARED", "MEWMA", "MVTOLERANCE"}) CHECK_FALSE(run(id, singular, in).has_value());
    CHECK_FALSE(run("CAPABILITYMVNEW", singular, in, {{"USLList", "9,20"}}).has_value());
}

TEST_CASE("SPC-43: run chart tests and chart design", "[proc_spc][runchart][ctrldesign]") {
    // 1..10: 2 runs about the median, expected 6, variance 2*25*40/(100*9); one run up,
    // expected 19/3, variance 131/90.
    const auto r = ok("RUNCHART", Sheet({{"X", {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}}}), {{"Data", "X"}});
    const auto phi = [](double z) { return 0.5 * std::erfc(-z / std::sqrt(2.0)); };
    CHECK(r.scalars.at("runs") == 2.0);
    CHECK(r.scalars.at("expected_runs") == Approx(6.0));
    CHECK(r.scalars.at("p_le") == Approx(phi((2.5 - 6) / std::sqrt(2000.0 / 900.0))).epsilon(1e-9));
    CHECK(r.scalars.at("runs_updown") == 1.0);
    CHECK(r.scalars.at("expected_runs_updown") == Approx(19.0 / 3.0));
    CHECK(r.scalars.at("p_le_updown") == Approx(phi((1.5 - 19.0 / 3.0) / std::sqrt(131.0 / 90.0))).epsilon(1e-6));
    CHECK(r.alert_status == "warning");
    const auto c = ok("RUNCHART", Sheet({{"X", {5, 5, 5, 5, 5, 5}}}), {{"Data", "X"}});
    CHECK_FALSE(c.scalars.contains("p_le"));

    // Specification example: 3-sigma chart, 1-sigma shift, ARL 2 -> n = 9.
    const auto d = ok("CTRLDESIGN", {}, {}, {{"SigmaMultiplier", 3}, {"TargetShift", 1}, {"DesiredARL", 2}});
    CHECK(d.scalars.at("subgroup_size") == 9.0);
    CHECK(d.scalars.at("arl_target") == Approx(2.0).epsilon(1e-6));
}

// ---------------------------------------------------------------------------- capability

TEST_CASE("SPC-18/35: capability of excellent processes stays monotone", "[proc_spc][capability]") {
    const Sheet s({{"X", kNoise}});
    double last = 0.0;
    for (double usl : {11.0, 11.5, 12.0, 12.5, 13.0, 14.0}) {
        const auto o = ok("CAPABILITY1", s, {{"Data", "X"}}, {{"USL", usl}});
        const double z = o.scalars.at("z_bench");
        CHECK(z > last);
        // One-sided limit: Z-bench is the standardized distance to it.
        CHECK(z == Approx((usl - 10.045) / o.scalars.at("sigma_overall")).epsilon(1e-8));
        last = z;
    }
}

TEST_CASE("SPC-14: multivariate capability from the joint normal probability", "[proc_spc][capability]") {
    const Sheet s({{"a", {9.058, 9.771, 9.565, 8.661, 12.242, 9.838, 9.291, 9.079, 10.078, 10.38,
                          11.285, 9.894, 10.341, 10.878, 10.686, 9.256, 10.979, 10.603, 9.232, 8.082}},
                   {"b", {23.672, 20.767, 19.452, 17.307, 17.68, 20.43, 19.842, 18.685, 20.743, 21.383,
                          19.507, 20.92, 19.565, 22.748, 19.324, 18.883, 21.014, 19.897, 15.77, 19.251}}});
    const Inputs in = {{"Variables", "a,b"}};
    // scipy.stats.multivariate_normal.cdf
    const auto o = ok("CAPABILITYMVNEW", s, in, {{"LSLList", "3,16"}, {"USLList", "11,24"}});
    CHECK(o.scalars.at("dpm") == Approx(169001.036).epsilon(1e-4));
    CHECK(o.scalars.at("z") == Approx(0.95812036).epsilon(1e-4));
    CHECK(o.scalars.at("mcpk") == Approx(0.31937345).epsilon(1e-4));
    const auto one = ok("CAPABILITYMVNEW", s, in, {{"LSLList", ",16"}, {"USLList", "12,"}});
    CHECK(one.scalars.at("dpm") == Approx(35463.7276).epsilon(1e-4));

    CHECK_FALSE(run("CAPABILITYMVNEW", s, in).has_value());
    CHECK_FALSE(run("CAPABILITYMVNEW", s, in, {{"USLList", "13"}}).has_value());
    CHECK_FALSE(run("CAPABILITYMVNEW", s, in, {{"LSLList", "13,24"}, {"USLList", "7,16"}}).has_value());
}

TEST_CASE("SPC-23: multivariate tolerance region of the lumber example", "[proc_spc][capability]") {
    const Sheet s({
        {"x1", {1889, 2403, 2119, 1645, 1976, 1712, 1943, 2104, 2983, 1745, 1710, 2046, 1840, 1867, 1859, 1954, 1325, 1419, 1828, 1725, 2276, 1899, 1633, 2061, 1856, 1727, 2168, 1655, 2326, 1490}},
        {"x2", {1651, 2048, 1700, 1627, 1916, 1712, 1685, 1820, 2794, 1600, 1591, 1907, 1841, 1685, 1649, 2149, 1170, 1371, 1634, 1594, 2189, 1614, 1513, 1867, 1493, 1412, 1896, 1675, 2301, 1382}},
        {"x3", {1561, 2087, 1815, 1110, 1614, 1439, 1271, 1717, 2412, 1384, 1518, 1627, 1595, 1493, 1389, 1180, 1002, 1252, 1602, 1313, 1547, 1422, 1290, 1646, 1356, 1238, 1701, 1414, 2065, 1214}},
        {"x4", {1778, 2197, 2222, 1533, 1883, 1546, 1671, 1874, 2581, 1508, 1667, 1898, 1741, 1678, 1714, 1281, 1176, 1308, 1755, 1646, 2111, 1477, 1516, 2037, 1533, 1469, 1834, 1597, 2234, 1284}},
    });
    const auto o = ok("MVTOLERANCE", s, {{"Variables", "x1,x2,x3,x4"}}, {{"Coverage", 0.9}, {"Confidence", 0.95}});
    // Specification: c = 13.2206 from a simulation with 100,000 repetitions.
    CHECK(o.scalars.at("tolerance_c2") == Approx(13.2206).epsilon(0.01));
    CHECK(o.scalars.at("pct_inside") == Approx(100.0 * 29 / 30));
    CHECK(o.scalars.at("beyond_bonferroni") == 1.0);
    const std::vector<std::pair<double, double>> want = {{1139.34, 2672.86}, {997.826, 2501.24}, {793.827, 2224.44}, {963.263, 2486.67}};
    const auto& rows = table(o, "limits").rows;
    REQUIRE(rows.size() == 4);
    for (size_t i = 0; i < 4; ++i) {
        // The specification uses an exact factor, 0.3% larger than Howe's approximation.
        CHECK(num(rows[i][3]) == Approx(want[i].first).epsilon(0.005));
        CHECK(num(rows[i][4]) == Approx(want[i].second).epsilon(0.005));
    }
}

TEST_CASE("SPC-16/38: attribute capability", "[proc_spc][capability]") {
    const Inputs in = {{"Data", "D"}, {"SampleSize", "N"}};
    const auto o = ok("ATTCAPABILITY2", Sheet({{"D", {516}}, {"N", {2600}}}), in);
    CHECK(o.scalars.at("dpu") == Approx(0.198462).epsilon(1e-5));
    CHECK(o.scalars.at("dpu_ci_lower") == Approx(0.181705).epsilon(1e-5));
    CHECK(o.scalars.at("dpu_ci_upper") == Approx(0.216348).epsilon(1e-5));
    const auto many = ok("ATTCAPABILITY2", Sheet({{"D", {30}}, {"N", {10}}}), in);
    CHECK_FALSE(many.scalars.contains("dpmo"));
    CHECK_FALSE(many.warnings.empty());

    const Sheet s({{"D", {12, 15, 8, 10}}, {"N", {50, 50, 50, 50}}});
    CHECK(ok("ATTCAPABILITY1", s, in).scalars.at("pct_defective") == Approx(22.5));
    for (const char* id : {"ATTCAPABILITY1", "ATTCAPABILITY2"}) {
        CHECK_FALSE(run(id, s, {{"Data", "D"}, {"SampleSize", "typo"}}).has_value());
    }
    CHECK_FALSE(run("ATTCAPABILITY1", Sheet({{"D", {120}}, {"N", {50}}}), in).has_value());
    CHECK_FALSE(ok("ATTCAPABILITY1", Sheet({{"D", {0, 0}}, {"N", {50, 50}}}), in).scalars.contains("z_bench"));
}

// ---------------------------------------------------------------------------- gage studies

TEST_CASE("SPC-10: range methods reproduce the specification examples", "[proc_spc][gage]") {
    const auto o = ok("GAGE_AVGRANGE", aiag_grr(), kGage);
    CHECK(o.scalars.at("ev") == Approx(0.200894).epsilon(1e-3));
    // The specification's formula gives d2*(3, 1) = 1.90023, hence AV = sqrt((.4446667 / 1.90023)^2
    // - EV^2 / 30) = .231113. Its printed example (AV .229711, R&R .305165) used the tabulated
    // 1.91155 instead; the formula is what is implemented, 0.6% from the printed AV.
    CHECK(o.scalars.at("av") == Approx(0.231113).epsilon(3e-4));
    CHECK(o.scalars.at("grr") == Approx(std::hypot(0.200944, 0.231113)).epsilon(3e-4));
    CHECK(o.scalars.at("pv") == Approx(1.10483).epsilon(1e-3));
    CHECK(o.scalars.at("tv") == Approx(1.1462).epsilon(1e-3));
    CHECK(o.scalars.at("ndc") == 5.0);

    const Sheet r({{"M", {.85, .75, 1, .45, .5, .8, .7, .95, .55, .6}}, {"P", {1, 2, 3, 4, 5, 1, 2, 3, 4, 5}}},
                  {{"O", {"A", "A", "A", "A", "A", "B", "B", "B", "B", "B"}}});
    const auto g = ok("GAGE_RANGE", r, kGage, {{"Tolerance", 0.5}});
    CHECK(g.scalars.at("grr") == Approx(0.0588672).epsilon(1e-3));
    CHECK(g.scalars.at("pct_tol_grr") == Approx(70.64).epsilon(1e-3));
    CHECK_FALSE(run("GAGE_RANGE", aiag_grr(), kGage).has_value());
}

TEST_CASE("SPC-11/12/43: ANOVA and GLM gage studies", "[proc_spc][gage]") {
    // AIAG manual: interaction pooled.
    for (const char* id : {"GAGE_ANOVA", "GAGE_GLM"}) {
        INFO(id);
        const auto o = ok(id, aiag_grr(), kGage);
        CHECK(o.scalars.at("ev") == Approx(0.199933).epsilon(1e-5));
        CHECK(o.scalars.at("av") == Approx(0.226838).epsilon(1e-5));
        CHECK(o.scalars.at("grr") == Approx(0.302373).epsilon(1e-5));
        CHECK(o.scalars.at("pv") == Approx(1.042327).epsilon(1e-5));
    }

    // Unbalanced data; references from explicit projection matrices in numpy.
    const Sheet u({{"P", {0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5}},
                   {"O", {0, 1, 1, 2, 2, 2, 0, 0, 1, 1, 1, 2, 0, 0, 0, 1, 2, 2, 0, 1, 1, 2, 2, 2, 0, 0, 1, 1, 1, 2, 0, 0, 0, 1, 2, 2}},
                   {"M", {0.9377, 1.0903, 0.6002, 1.5628, 1.4251, 1.1301, 1.2716, 1.2505, 1.4708, 1.6263, 1.2413, 1.7134,
                          -0.7846, -0.9523, -1.052, -0.8988, -0.4414, -0.3618, -0.163, 0.0508, -1.0646, -0.5179, -0.0036, -0.0779,
                          0.4925, 1.0626, 0.3937, 0.614, 1.3401, 1.2213, 1.1719, 0.8317, 1.3764, 1.6588, 1.5579, 1.7212}}});
    CHECK(contains(error_of("GAGE_ANOVA", u, kGage), "same number of trials"));
    const auto add = ok("GAGE_GLM", u, kGage);
    CHECK(num(table(add, "anova").rows[0][2]) == Approx(26.1880786).epsilon(1e-7));
    CHECK(num(table(add, "anova").rows[1][2]) == Approx(1.16778732).epsilon(1e-7));
    CHECK(add.scalars.at("pv") == Approx(std::sqrt(0.88865375)).epsilon(1e-6));
    CHECK(add.scalars.at("av") == Approx(std::sqrt(0.04549724)).epsilon(1e-6));
    CHECK(add.scalars.at("ev") == Approx(std::sqrt(0.08342398)).epsilon(1e-6));
    const auto inter = ok("GAGE_GLM", u, kGage, {{"IncludeInteraction", true}});
    CHECK(num(table(inter, "anova").rows[2][2]) == Approx(0.40876168).epsilon(1e-6));
    CHECK(inter.scalars.at("pv") == Approx(std::sqrt(0.89864964)).epsilon(1e-6));
    CHECK(inter.scalars.at("av") == Approx(std::sqrt(0.05015799)).epsilon(1e-6));  // interaction estimate < 0 -> 0
    CHECK(inter.scalars.at("ev") == Approx(std::sqrt(0.10706165)).epsilon(1e-6));

    // Identical replicates: repeatability is 0 and the interaction (SS 12.5) is real.
    const Sheet z({{"P", {1, 1, 1, 1, 2, 2, 2, 2}}, {"M", {1, 1, 3, 3, 4, 4, 1, 1}}}, {{"O", {"A", "A", "B", "B", "A", "A", "B", "B"}}});
    const auto i = ok("GAGE_ANOVA", z, kGage);
    CHECK(i.scalars.at("ev") == 0.0);
    CHECK(num(table(i, "anova").rows[2][2]) == Approx(12.5));
    CHECK(num(table(i, "anova").rows[2][5]) == 0.0);
}

TEST_CASE("SPC-13: gage studies without variation or replicates are refused", "[proc_spc][gage]") {
    const Sheet flat({{"P", {1, 1, 1, 1, 2, 2, 2, 2}}, {"M", {5, 5, 5, 5, 5, 5, 5, 5}}}, {{"O", {"A", "A", "B", "B", "A", "A", "B", "B"}}});
    for (const char* id : {"GAGE_AVGRANGE", "GAGE_ANOVA", "GAGE_GLM"}) CHECK(contains(error_of(id, flat, kGage), "no variation"));
    const Sheet once({{"P", {1, 1, 2, 2, 3, 3}}, {"M", {1, 1.2, 2, 2.1, 3, 3.3}}}, {{"O", {"A", "B", "A", "B", "A", "B"}}});
    CHECK(contains(error_of("GAGE_AVGRANGE", once, kGage), "at least 2 trials"));
}

TEST_CASE("SPC-20: attribute agreement study", "[proc_spc][gage]") {
    // Specification: A by B counts 44, 6, 3, 97 -> kappa .862944, 95% limits .776317 and .949571.
    std::vector<double> part, result;
    std::vector<std::string> op;
    const auto add = [&](int count, double a, double b) {
        for (int i = 0; i < count; ++i) {
            const double id = static_cast<double>(part.size() / 2 + 1);
            part.insert(part.end(), {id, id});
            result.insert(result.end(), {a, b});
            op.insert(op.end(), {"A", "B"});
        }
    };
    add(44, 0, 0);
    add(6, 0, 1);
    add(3, 1, 0);
    add(97, 1, 1);
    const auto k = ok("GAGE_RISK", Sheet({{"P", part}, {"M", result}}, {{"O", op}}), kGage);
    const auto& row = table(k, "kappa").rows.at(0);
    CHECK(num(row[6]) == Approx(0.862944).epsilon(1e-6));
    CHECK(num(row[7]) == Approx(0.776317).epsilon(1e-6));
    CHECK(num(row[8]) == Approx(0.949571).epsilon(1e-6));

    // One operator, 50 parts, 3 trials. 16 parts are bad and 34 good. 42 parts match on every
    // trial (specification: 84%, limits 70.89 and 92.83); 3 misses in 48 and 5 false alarms in 102
    // (specification, operator A: 6.25% and 4.90%).
    part.clear();
    result.clear();
    op.clear();
    std::vector<double> ref;
    for (int p = 0; p < 50; ++p) {
        const double truth = p < 16 ? 0 : 1;
        const bool wrong = p < 3 || (p >= 16 && p < 21);
        for (int t = 0; t < 3; ++t) {
            part.push_back(p);
            result.push_back(wrong && t == 0 ? 1 - truth : truth);
            ref.push_back(truth);
            op.push_back("A");
        }
    }
    auto in = kGage;
    in["Reference"] = "R";
    const auto a = ok("GAGE_RISK", Sheet({{"P", part}, {"M", result}, {"R", ref}}, {{"O", op}}), in);
    const auto& vs = table(a, "reference").rows.at(0);
    CHECK(num(vs[2]) == 42);
    CHECK(num(vs[5]) == Approx(84.0));
    CHECK(num(vs[6]) == Approx(70.89).epsilon(1e-4));
    CHECK(num(vs[7]) == Approx(92.83).epsilon(1e-4));
    const auto& sum = table(a, "operators").rows.at(0);
    CHECK(num(sum[2]) == Approx(100.0 * 142 / 150));
    CHECK(num(sum[3]) == Approx(6.25));
    CHECK(num(sum[4]) == Approx(100.0 * 5 / 102));

    result[0] = 2;
    CHECK_FALSE(run("GAGE_RISK", Sheet({{"P", part}, {"M", result}, {"R", ref}}, {{"O", op}}), in).has_value());
}

TEST_CASE("SPC-20: signal theory method", "[proc_spc][gage]") {
    // The six parts that define the specification example; %GRR = 29.1771.
    std::vector<double> part, result, ref;
    std::vector<std::string> op;
    const std::vector<std::pair<double, int>> parts = {{0.440, 0}, {0.446697, 0}, {0.460, 1}, {0.470832, 2}, {0.5, 2}, {0.542704, 2}, {0.55, 1}, {0.566152, 0}, {0.58, 0}};
    for (size_t p = 0; p < parts.size(); ++p) {
        for (int t = 0; t < 2; ++t) {
            part.push_back(static_cast<double>(p));
            ref.push_back(parts[p].first);
            result.push_back(parts[p].second > t ? 1 : 0);
            op.push_back("A");
        }
    }
    auto in = kGage;
    in["Reference"] = "R";
    const auto o = ok("GAGE_SIGNAL", Sheet({{"P", part}, {"M", result}, {"R", ref}}, {{"O", op}}), in, {{"Tolerance", 0.095}});
    CHECK(o.scalars.at("width_upper") == Approx(0.023448).epsilon(1e-9));
    CHECK(o.scalars.at("width_lower") == Approx(0.024135).epsilon(1e-9));
    CHECK(o.scalars.at("region2_width") == Approx(0.0237915).epsilon(1e-9));
    CHECK(o.scalars.at("pct_grr") == Approx(29.1771).epsilon(1e-5));
}

TEST_CASE("SPC-30: analytic method reproduces the specification example", "[proc_spc][gage]") {
    const Sheet s({{"x", {-.016, -.015, -.014, -.013, -.012, -.011, -.0105, -.01, -.008}},
                   {"a", {0, 1, 3, 5, 8, 16, 18, 20, 20}}, {"m", {20, 20, 20, 20, 20, 20, 20, 20, 20}}});
    const Inputs in = {{"Reference", "x"}, {"AcceptCount", "a"}, {"Trials", "m"}};
    const auto o = ok("GAGE_ANALYTIC", s, in, {{"LSL", -0.01}, {"USL", 0.01}});
    CHECK(o.scalars.at("slope") == Approx(602.452).epsilon(1e-5));
    CHECK(o.scalars.at("intercept") == Approx(7.48671).epsilon(1e-5));
    CHECK(o.scalars.at("r_squared") == Approx(0.95508).epsilon(1e-5));
    CHECK(o.scalars.at("mu_50") == Approx(-0.0124271).epsilon(1e-5));
    CHECK(o.scalars.at("bias") == Approx(0.00242706).epsilon(1e-5));
    CHECK(o.scalars.at("repeatability") == Approx(0.00855116).epsilon(1e-5));
    CHECK(o.scalars.at("repeatability_adjusted") == Approx(0.00791774).epsilon(1e-5));
    CHECK(o.scalars.at("t_stat") == Approx(9.59451).epsilon(1e-5));
    CHECK(o.scalars.at("p_value") == Approx(1.0209e-8).epsilon(1e-3));
    // Without a limit there is no bias (it used to be reported as 0).
    CHECK_FALSE(ok("GAGE_ANALYTIC", s, in).scalars.contains("bias"));
    auto typo = in;
    typo["Trials"] = "zzz";
    CHECK_FALSE(run("GAGE_ANALYTIC", s, typo).has_value());
    CHECK_FALSE(run("GAGE_ANALYTIC", Sheet({{"x", {1, 2, 3}}, {"a", {10, 10, 10}}, {"m", {20, 20, 20}}}), in).has_value());
    CHECK_FALSE(run("GAGE_ANALYTIC", Sheet({{"x", {1, 2, 3}}, {"a", {1, 10, 30}}, {"m", {20, 20, 20}}}), in).has_value());
}

TEST_CASE("SPC-43: gage linearity with lack-of-fit", "[proc_spc][gage]") {
    std::vector<double> r, m = {2.7, 2.5, 2.4, 2.5, 2.7, 2.4, 5.1, 3.9, 4.2, 5, 3.8, 3.8, 5.8, 5.7, 5.9, 5.9, 6, 6.1,
                                7.6, 7.7, 7.8, 7.7, 7.8, 7.7, 9.1, 9.3, 9.5, 9.3, 9.4, 9.4};
    for (int i = 0; i < 30; ++i) r.push_back(2.0 * (i / 6 + 1));
    const auto o = ok("GAGELINEARITY", Sheet({{"R", r}, {"M", m}}), {{"Reference", "R"}, {"Measurement", "M"}});
    // scipy.stats.linregress and an F test on the replicate variation
    CHECK(o.scalars.at("slope") == Approx(-0.14916667).epsilon(1e-6));
    CHECK(o.scalars.at("intercept") == Approx(0.85166667).epsilon(1e-6));
    CHECK(o.scalars.at("slope_pvalue") == Approx(5.026014e-9).epsilon(1e-5));
    CHECK(o.scalars.at("lack_of_fit_pvalue") == Approx(0.87426491).epsilon(1e-6));
    CHECK(o.scalars.at("process_variation") == 8.0);
    CHECK(o.scalars.at("linearity") == Approx(0.14916667 * 8).epsilon(1e-6));
    CHECK(o.scalars.at("pct_bias") == Approx(100 * 0.04333333 / 8).epsilon(1e-6));
}

// ---------------------------------------------------------------------------- quality management

TEST_CASE("SPC-16/36: process map yields", "[proc_spc][qm]") {
    const Sheet s({{"y", {98, 1, 0.5}}, {"f", {0.9, 1.0, 0.5}}, {"t", {1, 2, 3}}}, {{"s", {"cut", "weld", "paint"}}});
    CHECK(ok("PROCESSMAP", s, {{"Step", "s"}, {"Yield", "y"}}).scalars.at("rty_pct") == Approx(0.98 * 0.01 * 0.005 * 100));
    CHECK(ok("PROCESSMAP", s, {{"Step", "s"}, {"Yield", "f"}, {"CycleTime", "t"}}).scalars.at("rty_pct") == Approx(45.0));
    CHECK_FALSE(run("PROCESSMAP", s, {{"Step", "s"}, {"Yield", "zz"}}).has_value());
    CHECK_FALSE(run("PROCESSMAP", s, {{"Step", "s"}, {"Yield", "y"}}, {{"YieldScale", "Fraction"}}).has_value());
    CHECK_FALSE(ok("PROCESSMAP", s, {{"Step", "s"}}).scalars.contains("rty_pct"));
}

TEST_CASE("SPC-16: cost of quality with a revenue base", "[proc_spc][qm]") {
    const Sheet s({{"P", {1, 2, 3}}, {"A", {10, 15, 16}}, {"I", {30, 29, 32}}, {"E", {20, 21, 18}}, {"R", {100, kMissing, 100}}});
    Inputs in = {{"Prevention", "P"}, {"Appraisal", "A"}, {"InternalFailure", "I"}, {"ExternalFailure", "E"}, {"Revenue", "R"}};
    const auto o = ok("COQ", s, in);
    // Periods 1 and 3 only: (61 + 69) / 200.
    CHECK(num(table(o, "summary").rows.back().at(1)) == Approx(65.0));
    in["Revenue"] = "nope";
    CHECK_FALSE(run("COQ", s, in).has_value());
}

TEST_CASE("SPC-37: QFD labels and fishbone causes appear in the output", "[proc_spc][qm]") {
    const Sheet q({{"w", {10, 5, kMissing}}, {"h1", {9, 3, 1}}, {"h2", {1, 9, 9}}}, {{"L", {"Cost", "Size", "X"}}});
    const auto o = ok("QFD", q, {{"Importance", "w"}, {"Requirements", "h1,h2"}, {"Labels", "L"}});
    REQUIRE(table(o, "matrix").rows.size() == 2);
    CHECK(text(table(o, "matrix").rows[1][0]) == "Size");
    CHECK(num(table(o, "priorities").rows[0][1]) == Approx(105.0));

    std::vector<std::string> cat, cause;
    for (int i = 0; i < 9; ++i) {
        cat.push_back("cat" + std::to_string(i));
        cause.push_back("cause" + std::to_string(i));
    }
    const auto f = ok("CAUSEEFFECT", Sheet({}, {{"c", cat}, {"k", cause}}), {{"Category", "c"}, {"Cause", "k"}});
    const auto* causes = series(f.find_plot("plot"), "Causes");
    REQUIRE(causes != nullptr);
    CHECK(std::find(causes->labels.begin(), causes->labels.end(), "cause3") != causes->labels.end());
    const double end = series(f.find_plot("plot"), "Spine")->x.back();
    for (const auto& s : f.find_plot("plot")->series) CHECK(*std::max_element(s.x.begin(), s.x.end()) <= end);
}

// ---------------------------------------------------------------------------- added features

TEST_CASE("Mann-Kendall trend test", "[proc_spc][runchart]") {
    const auto mk = [](std::vector<double> x, const char* alternative) {
        return ok("RUNCHART", Sheet({{"X", std::move(x)}}), {{"Data", "X"}}, {{"TrendAlternative", alternative}}).scalars;
    };
    // n <= 10: exact, checked by listing all permutations (Python), without and with ties.
    CHECK(mk({3, 1, 4, 2, 6, 5, 7}, "Upward").at("mk_s") == 13.0);
    CHECK(mk({3, 1, 4, 2, 6, 5, 7}, "Upward").at("mk_p") == Approx(0.0345238095).epsilon(1e-8));
    CHECK(mk({3, 1, 4, 2, 6, 5, 7}, "Downward").at("mk_p") == Approx(0.9849206349).epsilon(1e-8));
    CHECK(mk({3, 1, 4, 2, 6, 5, 7}, "Two-sided").at("mk_p") == Approx(0.0690476190).epsilon(1e-8));
    CHECK(mk({2, 2, 1, 3, 3, 5, 4, 5}, "Upward").at("mk_p") == Approx(0.0087301587).epsilon(1e-8));
    // n > 10: S, its tie-corrected standard error and the continuity-corrected Z from numpy/scipy.
    auto x = kNoise;
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::round(1000 * (x[i] + 0.03 * static_cast<double>(i))) / 1000;
    const auto t = mk(x, "Two-sided");
    CHECK(t.at("mk_s") == 76.0);
    CHECK(t.at("mk_se") == Approx(30.82207).epsilon(1e-7));
    CHECK(t.at("mk_z") == Approx(2.43332132).epsilon(1e-7));
    CHECK(t.at("mk_p") == Approx(0.0149610177).epsilon(1e-7));
    // The specification's example has the same form: (515 - 1) / 335.42 = 1.5324, P = .1254.
    CHECK(mk(kNoise, "Two-sided").at("mk_se") == Approx(30.60501048).epsilon(1e-8));
    CHECK_FALSE(mk({5, 5, 5, 5, 5}, "Two-sided").contains("mk_p"));
}

TEST_CASE("T-squared with subgroups, entered standards and generalized variance", "[proc_spc][tsquared]") {
    const Sheet s({{"a", {9.058, 9.771, 9.565, 8.661, 12.242, 9.838, 9.291, 9.079, 10.078, 10.38,
                          11.285, 9.894, 10.341, 10.878, 10.686, 9.256, 10.979, 10.603, 9.232, 8.082}},
                   {"b", {23.672, 20.767, 19.452, 17.307, 17.68, 20.43, 19.842, 18.685, 20.743, 21.383,
                          19.507, 20.92, 19.565, 22.748, 19.324, 18.883, 21.014, 19.897, 15.77, 19.251}},
                   {"mu", {10, 20}}, {"cov", {1, 0.5, 0.5, 2}}, {"skew", {1, 0.5, 0.4, 2}},
                   {"g", {1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5}}});
    const Inputs in = {{"Variables", "a,b"}};
    Inputs std_in = in;
    std_in["StandardMeans"] = "mu";
    std_in["StandardCovariances"] = "cov";
    // All references from numpy and scipy.
    const auto known = ok("TSQUARED", s, std_in);
    CHECK(known.scalars.at("t2_max") == Approx(11.79255314).epsilon(1e-8));
    CHECK(known.scalars.at("ucl") == Approx(11.82900701).epsilon(1e-7));  // chi-square(.9973, 2)
    CHECK(ok("TSQUARED", s, std_in, {{"StandardSampleSize", 50}}).scalars.at("ucl") == Approx(13.96738088).epsilon(1e-6));

    const auto g = ok("TSQUARED", s, in, {{"SubgroupSize", 4}});
    CHECK(g.scalars.at("n") == 5.0);
    CHECK(g.scalars.at("t2_max") == Approx(2.35612914).epsilon(1e-7));
    CHECK(g.scalars.at("ucl") == Approx(15.93375243).epsilon(1e-6));
    CHECK(g.scalars.at("gv_max") == Approx(6.77558915).epsilon(1e-7));
    CHECK(g.scalars.at("gv_cl") == Approx(3.47164241).epsilon(1e-7));
    CHECK(g.scalars.at("gv_ucl") == Approx(19.38070656).epsilon(1e-7));
    CHECK(g.scalars.at("gv_lcl") == 0.0);
    CHECK(g.find_plot("gv_plot") != nullptr);
    auto by_code = in;
    by_code["Subgroup"] = "g";
    CHECK(ok("TSQUARED", s, by_code).scalars == g.scalars);

    const auto later = ok("TSQUARED", s, in, {{"SubgroupSize", 4}, {"Phase", "Phase II"}, {"BaselineRows", 3}});
    CHECK(later.scalars.at("t2_max") == Approx(1.9793727).epsilon(1e-7));
    CHECK(later.scalars.at("ucl") == Approx(40.64296052).epsilon(1e-6));

    const auto gs = ok("TSQUARED", s, std_in, {{"SubgroupSize", 4}});
    CHECK(gs.scalars.at("t2_max") == Approx(3.187052).epsilon(1e-7));
    CHECK(gs.scalars.at("gv_cl") == Approx(7.0 / 6.0).epsilon(1e-9));
    CHECK(gs.scalars.at("gv_ucl") == Approx(6.51300498).epsilon(1e-7));
    // Limit with k + 1, confirmed by simulation; the specification prints n + 1.
    CHECK(ok("TSQUARED", s, std_in, {{"SubgroupSize", 4}, {"StandardSampleSize", 30}}).scalars.at("ucl") ==
          Approx(13.21970995).epsilon(1e-6));

    // Too small for |S|: no chart, and a note says so.
    const auto two = ok("TSQUARED", s, in, {{"SubgroupSize", 2}});
    CHECK_FALSE(two.scalars.contains("gv_ucl"));
    CHECK_FALSE(two.warnings.empty());
    Inputs half = in;
    half["StandardMeans"] = "mu";
    CHECK_FALSE(run("TSQUARED", s, half).has_value());
    auto wrong = std_in;
    wrong["StandardCovariances"] = "skew";
    CHECK(contains(error_of("TSQUARED", s, wrong), "not symmetric"));
    wrong["StandardCovariances"] = "mu";
    CHECK_FALSE(run("TSQUARED", s, wrong).has_value());
    CHECK_FALSE(run("TSQUARED", s, std_in, {{"StandardSampleSize", 2}}).has_value());
}

TEST_CASE("Grouped tool wear data reproduce the specification example", "[proc_spc][toolwear]") {
    const std::vector<std::vector<double>> rows = {
        {.255, .256, .256, .257, .258}, {.255, .256, .257, .258, .258}, {.257, .257, .258, .258, .259},
        {.258, .258, .259, .260, .261}, {.259, .260, .260, .260, .262}, {.260, .262, .262, .263, .264},
        {.263, .263, .264, .264, .265}};
    std::vector<double> all, code;
    std::vector<std::vector<double>> col(5);
    for (size_t i = 0; i < rows.size(); ++i) {
        for (size_t j = 0; j < 5; ++j) {
            all.push_back(rows[i][j]);
            code.push_back(static_cast<double>(i + 1));
            col[j].push_back(rows[i][j]);
        }
    }
    const Sheet s({{"X1", col[0]}, {"X2", col[1]}, {"X3", col[2]}, {"X4", col[3]}, {"X5", col[4]}, {"all", all}, {"g", code},
                   {"means", {.2564, .2568, .2578, .2592, .2602, .2622, .2638}},
                   {"ranges", {.003, .003, .002, .003, .003, .004, .002}}, {"sizes", {5, 5, 5, 5, 5, 5, 5}}});
    const std::vector<ProcedureOutput> forms = {
        ok("TOOLWEARCHART", s, {{"Data", "X1,X2,X3,X4,X5"}}), ok("TOOLWEARCHART", s, {{"Data", "all"}}, {{"SubgroupSize", 5}}),
        ok("TOOLWEARCHART", s, {{"Data", "all"}, {"Subgroup", "g"}, {"Time", "g"}}),
        ok("TOOLWEARCHART", s, {{"Data", "means"}, {"Ranges", "ranges"}, {"Sizes", "sizes"}})};
    for (const auto& o : forms) {
        CHECK(o.scalars.at("intercept") == Approx(0.254429).epsilon(2e-6));
        CHECK(o.scalars.at("slope") == Approx(0.00126429).epsilon(1e-5));
        CHECK(o.scalars.at("sigma_within") == Approx(0.00122835).epsilon(1e-4));
        CHECK(o.scalars.at("cl_last") == Approx(0.263279).epsilon(2e-6));
        CHECK(o.scalars.at("ucl_last") == Approx(0.264927).epsilon(3e-6));
        CHECK(o.scalars.at("lcl_last") == Approx(0.261631).epsilon(3e-6));
        CHECK(o.scalars.at("r_cl") == Approx(0.00285714).epsilon(1e-5));
        CHECK(o.scalars.at("r_ucl") == Approx(0.0060414).epsilon(2e-4));
        CHECK(o.scalars.at("r_lcl") == 0.0);
        CHECK(o.scalars.at("ooc_count") == 0.0);
        CHECK(o.scalars.at("ooc_r") == 0.0);
    }
    CHECK_FALSE(run("TOOLWEARCHART", s, {{"Data", "means"}, {"Ranges", "ranges"}}).has_value());
}

TEST_CASE("Gage studies accept one row per part", "[proc_spc][gage]") {
    // The AIAG table as printed: parts in rows, columns A_1 to C_3.
    const Sheet lng = aiag_grr();
    std::vector<std::vector<double>> v(9);
    const auto* m = lng.db.resolve_column("M");
    REQUIRE(m != nullptr);
    for (size_t i = 0; i < 90; ++i) v[i % 9].push_back(m->as_double(i));
    const Sheet wide({{"A_1", v[0]}, {"A_2", v[1]}, {"A_3", v[2]}, {"B_1", v[3]}, {"B_2", v[4]}, {"B_3", v[5]},
                      {"C_1", v[6]}, {"C_2", v[7]}, {"C_3", v[8]}, {"Part", {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}}});
    const Inputs in = {{"Measurement", "A_1,A_2,A_3,B_1,B_2,B_3,C_1,C_2,C_3"}, {"Part", "Part"}};
    const auto same = [](const ProcedureOutput& a, const ProcedureOutput& b) {
        REQUIRE(a.scalars.size() == b.scalars.size());
        for (const auto& [key, value] : a.scalars) {
            INFO(key);
            CHECK(b.scalars.at(key) == Approx(value).epsilon(1e-9));
        }
    };
    for (const char* id : {"GAGE_ANOVA", "GAGE_AVGRANGE", "GAGE_GLM"}) {
        INFO(id);
        same(ok(id, lng, kGage), ok(id, wide, in, {{"Operators", 3}}));
    }
    Inputs unnamed = in;
    unnamed.erase("Part");  // rows are then numbered
    same(ok("GAGE_ANOVA", lng, kGage), ok("GAGE_ANOVA", wide, unnamed, {{"Operators", 3}}));
    CHECK(contains(error_of("GAGE_ANOVA", wide, in, {{"Operators", 4}}), "divide"));
    CHECK_FALSE(run("GAGE_ANOVA", wide, in).has_value());
    CHECK_FALSE(run("GAGE_ANOVA", lng, kGage, {{"Operators", 3}}).has_value());
    CHECK_FALSE(run("GAGE_ANOVA", lng, {{"Measurement", "M"}, {"Part", "P"}}).has_value());

    const Sheet r({{"A", {.85, .75, 1, .45, .5}}, {"B", {.8, .7, .95, .55, .6}}});
    CHECK(ok("GAGE_RANGE", r, {{"Measurement", "A,B"}}, {{"Operators", 2}}).scalars.at("grr") == Approx(0.0588672).epsilon(1e-3));

    // Attribute study: operators keep the names of their columns.
    const Sheet a({{"A_1", {1, 0, 1, 1}}, {"A_2", {1, 0, 1, 0}}, {"B_1", {1, 0, 1, 1}}, {"B_2", {1, 0, 0, 1}}, {"R", {1, 0, 1, 1}}});
    const auto o = ok("GAGE_RISK", a, {{"Measurement", "A_1,A_2,B_1,B_2"}, {"Reference", "R"}}, {{"Operators", 2}});
    const auto& vs = table(o, "reference").rows;
    REQUIRE(vs.size() == 2);
    CHECK(text(vs[0][0]) == "A");
    CHECK(num(vs[0][2]) == 3.0);
    CHECK(num(vs[1][2]) == 3.0);
    const Sheet sig({{"A_1", {0, 1, 1, 0}}, {"A_2", {0, 0, 1, 0}}, {"R", {1, 2, 3, 4}}});
    CHECK(ok("GAGE_SIGNAL", sig, {{"Measurement", "A_1,A_2"}, {"Reference", "R"}}, {{"Operators", 1}}).scalars.at("width_lower") == 2.0);
}

TEST_CASE("Gage accuracy plot and gage performance plot", "[proc_spc][gage]") {
    // The 60 measurements of the AIAG linearity study, one row per part. The specification prints
    // accuracy = -0.736667 + 0.131667 X, R-squared 71.432% and a lack-of-fit P-value of .3579.
    const std::vector<std::vector<double>> t = {
        {2.7, 2.5, 2.4, 2.5, 2.7, 2.3, 2.5, 2.5, 2.4, 2.4, 2.6, 2.4}, {5.1, 3.9, 4.2, 5.0, 3.8, 3.9, 3.9, 3.9, 3.9, 4.0, 4.1, 3.8},
        {5.8, 5.7, 5.9, 5.9, 6.0, 6.1, 6.0, 6.1, 6.4, 6.3, 6.0, 6.1}, {7.6, 7.7, 7.8, 7.7, 7.8, 7.8, 7.8, 7.7, 7.8, 7.5, 7.6, 7.7},
        {9.1, 9.3, 9.5, 9.3, 9.4, 9.5, 9.5, 9.5, 9.6, 9.2, 9.3, 9.4}};
    Sheet s({{"Reference", {2, 4, 6, 8, 10}}});
    std::string names;
    for (size_t j = 0; j < 12; ++j) {
        std::vector<double> c;
        for (const auto& row : t) c.push_back(row[j]);
        const std::string name = "Trial" + std::to_string(j + 1);
        s.db.active_sheet().add_column(Column::make_numeric(name, c));
        names += (j ? "," : "") + name;
    }
    const auto o = ok("GAGELINEARITY", s, {{"Reference", "Reference"}, {"Measurement", names}});
    CHECK(o.scalars.at("intercept") == Approx(0.736667).epsilon(1e-6));
    CHECK(o.scalars.at("slope") == Approx(-0.131667).epsilon(4e-6));
    CHECK(o.scalars.at("r_squared") == Approx(0.71432).epsilon(1e-5));
    CHECK(o.scalars.at("lack_of_fit_pvalue") == Approx(0.3579).epsilon(2e-4));
    const auto* plot = o.find_plot("accuracy_plot");
    REQUIRE(plot != nullptr);
    CHECK(series(plot, "Accuracy")->y.front() == Approx(-0.7));
    CHECK(series(plot, "Average Accuracy")->y.back() == Approx(10 - 112.6 / 12));
    // Prediction limits at the ends, from the t distribution in scipy.
    const auto* lo = series(plot, "Lower 95% prediction limit");
    const auto* hi = series(plot, "Upper 95% prediction limit");
    REQUIRE(lo != nullptr);
    REQUIRE(hi != nullptr);
    CHECK(lo->y.front() == Approx(-0.96466538).epsilon(1e-7));
    CHECK(hi->y.front() == Approx(0.01799872).epsilon(1e-6));
    CHECK(lo->y.back() == Approx(0.08866795).epsilon(1e-6));
    CHECK(hi->y.back() == Approx(1.07133205).epsilon(1e-7));

    // Performance plot of the analytic example: the curve is symmetric about the middle of the
    // acceptance interval (LSL - bias, USL - bias) and equals 1/2 at both of its ends.
    const Sheet g({{"x", {-.016, -.015, -.014, -.013, -.012, -.011, -.0105, -.01, -.008}},
                   {"a", {0, 1, 3, 5, 8, 16, 18, 20, 20}}});
    const Inputs in = {{"Reference", "x"}, {"AcceptCount", "a"}};
    const auto p = ok("GAGE_ANALYTIC", g, in, {{"LSL", -0.01}, {"USL", 0.01}});
    const auto* curve = series(p.find_plot("performance_plot"), "P(Accept)");
    REQUIRE(curve != nullptr);
    const auto at = [&](double x) {
        const size_t i = static_cast<size_t>(std::lower_bound(curve->x.begin(), curve->x.end(), x) - curve->x.begin());
        const double w = (x - curve->x[i - 1]) / (curve->x[i] - curve->x[i - 1]);
        return curve->y[i - 1] + w * (curve->y[i] - curve->y[i - 1]);
    };
    CHECK(at(-0.0124271) == Approx(0.5).margin(0.002));
    CHECK(at(0.0075729) == Approx(0.5).margin(0.002));
    CHECK(at(0.01) == Approx(0.0718446).margin(0.001));   // scipy: normal tail at 1.4622
    CHECK(at(-0.01) == Approx(0.9281554).margin(0.001));
    CHECK(ok("GAGE_ANALYTIC", g, in, {{"LSL", -0.01}}).find_plot("performance_plot") == nullptr);
}

TEST_CASE("OC and ARL curves of the capability charts", "[proc_spc][capchart]") {
    const auto at = [](const ProcedureOutput& o, const char* key, const char* name, double x) {
        const auto* c = series(o.find_plot(key), name);
        REQUIRE(c != nullptr);
        for (size_t i = 0; i < c->x.size(); ++i) {
            if (std::abs(c->x[i] - x) < 1e-9) return c->y[i];
        }
        FAIL("no grid point at " << x);
        return 0.0;
    };
    // Specification: about 36% of samples stay inside at a rate of 15 and 7% at 20; scipy poisson.cdf(13, .).
    const auto r = ok("CAPCHARTA", Sheet({{"D", {4, 6, 5, 5, 3, 7}}}), {{"Data", "D"}},
                      {{"Parameter", "Rate"}, {"SampleSize", 1}, {"Limits", "Upper"}});
    CHECK(at(r, "oc_plot", "Pr(accept)", 15) == Approx(0.3632178423).epsilon(1e-8));
    CHECK(at(r, "oc_plot", "Pr(accept)", 0) == 1.0);
    CHECK(at(r, "arl_plot", "ARL", 15) == Approx(1 / (1 - 0.3632178423)).epsilon(1e-8));
    CHECK(r.scalars.at("arl_at_target") == Approx(1 / 0.00069798998).epsilon(1e-6));
    // Binomial, n = 50, p = .1: limits 0 and 12 defectives (scipy binom).
    const auto b = ok("CAPCHARTA", Sheet({{"D", {5, 4, 6, 5}}}), {{"Data", "D"}}, {{"SampleSize", 50}});
    CHECK(at(b, "oc_plot", "Pr(accept)", 0.3) == Approx(0.2228657849).epsilon(1e-8));

    const Sheet c({{"C", {1.9, 2.1, 2.0, 2.2}}});
    // The curve printed in the specification passes .55 at 1.5 and at 3.0 (its text says 89% at 1.5).
    const auto v = ok("CAPCHARTV", c, {{"Data", "C"}}, {{"SampleSize", "40"}, {"TargetCpk", 2.0}});
    CHECK(at(v, "oc_plot", "Pr(accept)", 1.5) == Approx(0.5574161).epsilon(2e-5));
    CHECK(at(v, "oc_plot", "Pr(accept)", 3.0) == Approx(0.5535850).epsilon(2e-5));
    CHECK(v.scalars.at("arl_at_target") == Approx(1 / 0.0027).epsilon(1e-6));
    // Cp with 24 degrees of freedom: chi-square distribution of the estimate, scipy.
    const auto cp = ok("CAPCHARTV", c, {{"Data", "C"}}, {{"SampleSize", "25"}, {"TargetCpk", 1.33}, {"Parameter", "Cp"}});
    CHECK(cp.scalars.at("lcl_first") == Approx(0.9199553).epsilon(1e-6));
    CHECK(cp.scalars.at("arl_at_target") == Approx(1 / 0.0027).epsilon(1e-6));
}

// ---------------------------------------------------------------------------- contract

TEST_CASE("Declared option defaults are the effective ones", "[proc_spc][options]") {
    // Calling run() without options uses the defaults in the code; execute_procedure() fills in
    // the declared ones. Both must give the same result.
    std::vector<double> t, small;
    for (size_t i = 0; i < kNoise.size(); ++i) {
        t.push_back(static_cast<double>(i));
        small.push_back(static_cast<double>((i * 7) % 5 + 1));
    }
    const Sheet s({{"x", kNoise}, {"t", t}, {"c", small}});
    const std::vector<std::pair<std::string, Inputs>> cases = {
        {"XBARRCHART", {{"Data", "x"}}}, {"XBARSCHART", {{"Data", "x"}}}, {"XBARSSCHART", {{"Data", "x"}}}, {"XCHART", {{"Data", "x"}}},
        {"MEDIANRCHART", {{"Data", "x"}}}, {"PCHART", {{"Data", "c"}}}, {"PPRIMECHART", {{"Data", "c"}}}, {"NPCHART", {{"Data", "c"}}},
        {"CCHART", {{"Data", "c"}}}, {"UCHART", {{"Data", "c"}}}, {"UPRIMECHART", {{"Data", "c"}}}, {"EWMA", {{"Data", "x"}}},
        {"MACHART", {{"Data", "x"}}}, {"CUSUMCHART", {{"Data", "x"}}}, {"TABULARCUSUM", {{"Data", "x"}}}, {"GCHART", {{"Data", "c"}}},
        {"TCHART", {{"Data", "c"}}}, {"ARIMACHART", {{"Data", "x"}}}, {"CUSCORECHART", {{"Data", "x"}}},
        {"TOOLWEARCHART", {{"Data", "x"}, {"Time", "t"}}}, {"CAPCHARTV", {{"Data", "c"}}}, {"CAPCHARTA", {{"Data", "c"}}}, {"RUNCHART", {{"Data", "x"}}},
        {"TSQUARED", {{"Variables", "x,c"}}}, {"MEWMA", {{"Variables", "x,c"}}}, {"CTRLDESIGN", {}},
        {"ATTCAPABILITY1", {{"Data", "c"}}}, {"ATTCAPABILITY2", {{"Data", "c"}}}, {"MVTOLERANCE", {{"Variables", "x,c"}}}, {"GAGESETUP", {}},
        {"GAGELINEARITY", {{"Reference", "t"}, {"Measurement", "x"}}}, {"MILSTD105E", {}}, {"MILSTD414", {}}, {"MILSTD1916_ATTR", {}},
        {"MILSTD1916_VAR", {}}, {"SEQSAMPLING", {}}};
    for (const auto& [id, inputs] : cases) {
        INFO(id);
        ProcedureRequest req;
        req.inputs = inputs;
        st::core::JobContext job;
        const auto direct = registry().find(id)->run(s.db, req, job);
        const auto filled = run(id, s, inputs);
        REQUIRE(direct.has_value() == filled.has_value());
        if (direct) CHECK(direct->scalars == filled->scalars);
        else CHECK(direct.error().message == filled.error().message);
    }
}
