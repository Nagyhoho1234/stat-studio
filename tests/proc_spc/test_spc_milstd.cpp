// MIL-STD-1916 continuous sampling plans and the revised scheme of MIL-STD-414. Expected values come
// from the worked examples and tables of the published sources named in each test, not from the code.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "st/core/job.hpp"
#include "st/engine/registry.hpp"
#include "st/model/datasheet.hpp"
#include "st/proc/spc.hpp"

#include <array>
#include <string>
#include <variant>
#include <vector>

using Catch::Approx;
using namespace st::engine;

namespace {

st::core::Result<ProcedureOutput> run(const std::string& id, nlohmann::json options) {
    static const ProcedureRegistry reg = [] {
        ProcedureRegistry r;
        st::proc::register_spc_procedures(r);
        return r;
    }();
    ProcedureRequest req;
    req.options = std::move(options);
    const st::model::DataBook db;
    st::core::JobContext job;
    const auto proc = reg.find(id);
    REQUIRE(proc != nullptr);
    return execute_procedure(*proc, db, req, job);
}

ProcedureOutput ok(const std::string& id, const nlohmann::json& options) {
    auto res = run(id, options);
    INFO(id << " " << options.dump() << ": " << (res ? std::string("ok") : res.error().message));
    REQUIRE(res.has_value());
    return *res;
}

std::string error_of(const std::string& id, const nlohmann::json& options) {
    const auto res = run(id, options);
    INFO(id << " " << options.dump());
    REQUIRE_FALSE(res.has_value());
    return res.error().message;
}

bool contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

const TableOutput* find_table(const ProcedureOutput& o, const std::string& key) {
    for (const auto& t : o.tables) {
        if (t.key == key) return &t;
    }
    return nullptr;
}

std::string fraction(const ProcedureOutput& o, const std::string& key) {
    const auto* t = find_table(o, key);
    REQUIRE(t != nullptr);
    return std::get<std::string>(t->rows.at(1).at(1));
}

// ANSI/ASQC Z1.9-1980 as reproduced by J. K. Cook, "Revision to Military Standard 414", Naval Postgraduate
// School, 1983 (DTIC ADA136785, US government report). lot: a size with this letter at level II (Table III);
// n and n_known: Table IV; p10: percent nonconforming at Pa = 0.10, Table V. 0: no plan at this letter.
struct RevisedRow {
    const char* letter;
    int lot;
    int n;
    std::array<double, 11> p10;
    std::array<int, 11> n_known;
};
constexpr std::array<double, 11> kAql = {0.10, 0.15, 0.25, 0.40, 0.65, 1.0, 1.5, 2.5, 4.0, 6.5, 10.0};
const std::vector<RevisedRow> kRevised = {
    {"B", 8, 3, {0, 0, 0, 0, 0, 0, 0, 49.34, 52.83, 57.24, 62.08}, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
    {"C", 20, 4, {0, 0, 0, 0, 0, 34.88, 37.26, 41.15, 45.05, 50.13, 55.55}, {0, 0, 0, 0, 0, 2, 2, 2, 2, 3, 3}},
    {"D", 40, 5, {0, 0, 0, 0, 25.94, 28.40, 31.24, 34.98, 39.25, 44.55, 50.32}, {0, 0, 0, 0, 2, 2, 2, 3, 3, 3, 4}},
    {"E", 70, 7, {0, 0, 14.42, 16.33, 18.60, 21.09, 23.58, 27.43, 31.93, 37.28, 43.25}, {0, 0, 2, 2, 3, 3, 3, 4, 4, 5, 5}},
    {"F", 120, 10, {0, 7.95, 9.44, 11.15, 13.23, 15.23, 17.84, 21.40, 25.66, 30.99, 36.98}, {0, 3, 3, 3, 4, 4, 4, 5, 5, 6, 7}},
    {"G", 200, 15, {4.31, 5.07, 6.13, 7.58, 9.41, 11.12, 13.38, 16.77, 20.48, 25.76, 31.63}, {4, 4, 4, 5, 5, 6, 6, 7, 8, 9, 11}},
    {"H", 300, 20, {3.16, 3.85, 4.73, 5.88, 7.46, 9.23, 11.14, 14.25, 17.94, 23.01, 28.70}, {5, 5, 6, 6, 7, 7, 8, 9, 10, 12, 14}},
    {"I", 450, 25, {2.55, 3.08, 3.99, 4.93, 6.46, 7.97, 9.73, 12.81, 16.34, 21.24, 26.82}, {6, 6, 7, 8, 8, 9, 10, 11, 13, 15, 17}},
    {"J", 1000, 35, {1.90, 2.29, 3.02, 3.87, 5.10, 6.50, 8.07, 10.85, 14.11, 18.71, 24.23}, {8, 9, 9, 10, 11, 12, 14, 15, 18, 20, 24}},
    {"K", 2000, 50, {1.36, 1.70, 2.35, 3.07, 4.03, 5.33, 6.72, 9.23, 12.39, 16.72, 21.98}, {11, 12, 13, 14, 16, 17, 19, 22, 25, 29, 33}},
    {"L", 5000, 75, {0.97, 1.27, 1.74, 2.37, 3.24, 4.28, 5.58, 7.82, 10.70, 14.94, 19.95}, {16, 17, 19, 21, 23, 25, 28, 32, 36, 42, 49}},
    {"M", 20000, 100, {0.80, 1.05, 1.50, 2.06, 2.86, 3.81, 5.01, 7.11, 9.84, 13.89, 18.73}, {22, 23, 25, 27, 30, 33, 36, 42, 48, 55, 64}},
    {"N", 100000, 150, {0.62, 0.85, 1.21, 1.68, 2.36, 3.26, 4.34, 6.26, 8.78, 12.58, 17.44}, {31, 34, 37, 40, 44, 49, 54, 61, 70, 82, 95}},
    {"P", 200000, 200, {0.571, 0.763, 1.116, 1.567, 2.22, 3.02, 4.12, 5.98, 8.45, 12.19, 16.98}, {42, 45, 49, 54, 59, 65, 71, 81, 93, 109, 127}},
};

nlohmann::json revised(int lot, double aql, const char* variability = "Unknown", const char* level = "II") {
    return {{"CodeLetters", "Revised"}, {"RevisedPlans", "Derived"}, {"LotSize", lot}, {"InspectionLevel", level},
            {"AQL", aql}, {"Variability", variability}};
}

}  // namespace

TEST_CASE("MIL-STD-1916: alternative clearance number", "[proc_spc][milstd]") {
    // Specification example: i = 500 instead of 815 needs f of at least 0.101574 (1/9.84505); it reports 2/19.
    const auto a = ok("MILSTD1916_ATTR", {{"LotSize", 4000}, {"VL", 4}, {"TargetClearance", 500}});
    CHECK(a.scalars.at("clearance_number") == 815);
    CHECK(fraction(a, "continuous") == "1/34");
    CHECK(a.scalars.at("alt_clearance_number") == 500);
    CHECK(a.scalars.at("alt_min_sampling_fraction") == Approx(0.101574).margin(5e-7));
    CHECK(1.0 / a.scalars.at("alt_min_sampling_fraction") == Approx(9.84505).margin(5e-6));
    CHECK(fraction(a, "alternative") == "2/19");
    CHECK(a.scalars.at("alt_sampling_fraction") == Approx(2.0 / 19.0));

    // MIL-STD-1916, Figure 5: VL II, code C, n = 20, i = 50 instead of 116: f0 = 0.1612, valid f 1/6.
    const auto b = ok("MILSTD1916_ATTR", {{"LotSize", 900}, {"VL", 2}, {"TargetClearance", 50}});
    CHECK(b.scalars.at("sample_size") == 20);
    CHECK(b.scalars.at("clearance_number") == 116);
    CHECK(b.scalars.at("alt_min_sampling_fraction") == Approx(0.1612).margin(5e-5));
    CHECK(fraction(b, "alternative") == "1/6");

    // Smallest clearance number: f0(5, 4) = 0.8647750 by the formula of Figure 5 (Python), f0(5, 3) = 1.193.
    const auto c = ok("MILSTD1916_ATTR", {{"LotSize", 100}, {"VL", 1}, {"TargetClearance", 4}});
    CHECK(c.scalars.at("alt_min_sampling_fraction") == Approx(0.8647750).epsilon(1e-6));
    CHECK(fraction(c, "alternative") == "7/8");
    CHECK(contains(error_of("MILSTD1916_ATTR", {{"LotSize", 100}, {"VL", 1}, {"TargetClearance", 3}}), "too small"));

    // VL VII, code A: f0(1280, 968) is above 1 and f0(1280, 969) below it (same formula, Python).
    CHECK(contains(error_of("MILSTD1916_ATTR", {{"LotSize", 5000}, {"VL", 7}, {"TargetClearance", 968}}), "too small"));
    CHECK(ok("MILSTD1916_ATTR", {{"LotSize", 5000}, {"VL", 7}, {"TargetClearance", 969}}).scalars.at("alt_min_sampling_fraction") < 1.0);

    // Without the option nothing is added; a larger clearance number is not permitted.
    CHECK(find_table(ok("MILSTD1916_ATTR", {{"LotSize", 4000}, {"VL", 4}}), "alternative") == nullptr);
    CHECK(contains(error_of("MILSTD1916_ATTR", {{"LotSize", 4000}, {"VL", 4}, {"TargetClearance", 815}}), "less than the 815"));
    CHECK(contains(error_of("MILSTD1916_ATTR", {{"LotSize", 4000}, {"VL", 4}, {"TargetClearance", 300}, {"InspectionType", "Reduced"}}),
                   "no reduced plan"));
}

TEST_CASE("MIL-STD-1916: an alternative plan never samples less than the standard one", "[proc_spc][milstd]") {
    for (int vl = 1; vl <= 7; ++vl) {
        for (const int lot : {5000, 9000, 17000, 30000, 1000000}) {
            const auto base = ok("MILSTD1916_ATTR", {{"LotSize", lot}, {"VL", vl}});
            const int i = static_cast<int>(base.scalars.at("clearance_number"));
            const std::string f = fraction(base, "continuous");
            const double tabled = std::stod(f) / std::stod(f.substr(f.find('/') + 1));
            double previous = 1.0;
            for (const int target : {i / 2 + 1, 3 * i / 4, i - 1}) {
                const auto o = ok("MILSTD1916_ATTR", {{"LotSize", lot}, {"VL", vl}, {"TargetClearance", target}});
                const double value = o.scalars.at("alt_sampling_fraction");
                CHECK(value > o.scalars.at("alt_min_sampling_fraction"));
                CHECK(value > tabled);
                CHECK(value <= previous);
                previous = value;
            }
        }
    }
}

TEST_CASE("MIL-STD-1916: reduced inspection keeps the clearance number of normal inspection", "[proc_spc][milstd]") {
    // Table IV, note 2, and the example of Figure 4: VL II, code E, reduced f = 1/136, return to screening with i = 228.
    const auto e = ok("MILSTD1916_ATTR", {{"LotSize", 5000}, {"VL", 2}, {"InspectionType", "Reduced"}});
    CHECK(e.scalars.at("clearance_number") == 228);
    CHECK(fraction(e, "continuous") == "1/136");
    // VL I: column R has a sampling fraction but no clearance number.
    const auto r = ok("MILSTD1916_ATTR", {{"LotSize", 100}, {"VL", 1}, {"InspectionType", "Reduced"}});
    CHECK(r.scalars.at("clearance_number") == 27);
    CHECK(fraction(r, "continuous") == "1/48");
    CHECK(r.warnings.empty());
    // Tightened inspection uses the column to the left in both phases.
    const auto t = ok("MILSTD1916_ATTR", {{"LotSize", 4000}, {"VL", 4}, {"InspectionType", "Tightened"}});
    CHECK(t.scalars.at("clearance_number") == 1714);
    CHECK(fraction(t, "continuous") == "1/24");
}

TEST_CASE("MIL-STD-414: derived plans for the revised code letters", "[proc_spc][milstd]") {
    int plans = 0;
    for (const auto& row : kRevised) {
        for (size_t c = 0; c < kAql.size(); ++c) {
            INFO(row.letter << " AQL " << kAql[c]);
            if (row.p10[c] > 0.0 && !(row.lot == 40 && kAql[c] == 1.0)) {
                const auto o = ok("MILSTD414", revised(row.lot, kAql[c]));
                CHECK(o.scalars.at("sample_size") == row.n);
                // The operating characteristic is that of the published plan, within the rounding of k.
                CHECK(100.0 * o.scalars.at("ltpd_10pct") == Approx(row.p10[c]).epsilon(0.02).margin(0.006));
                REQUIRE(o.warnings.size() == 1);
                CHECK(contains(o.warnings[0], "not the published ANSI/ASQC Z1.9 table"));
                CHECK(contains(o.analysis_summary, "Derived plan"));
                ++plans;
            }
            if (row.n_known[c] > 0) {
                CHECK(ok("MILSTD414", revised(row.lot, kAql[c], "Known")).scalars.at("sample_size") == row.n_known[c]);
                ++plans;
            }
        }
    }
    CHECK(plans == 134 + 131);
    // Table III: lot 26-50 has letters B, B, C, D, F; B has no plan at AQL 1 and passes on to C.
    const std::vector<std::pair<const char*, int>> levels = {{"S3", 4}, {"S4", 4}, {"I", 4}, {"III", 10}};
    for (const auto& [level, n] : levels) CHECK(ok("MILSTD414", revised(50, 1.0, "Unknown", level)).scalars.at("sample_size") == n);
    // Limits of the lot size classes, level III: 280 I, 281 J, 500000 P.
    CHECK(ok("MILSTD414", revised(280, 1.0, "Unknown", "III")).scalars.at("sample_size") == 25);
    CHECK(ok("MILSTD414", revised(281, 1.0, "Unknown", "III")).scalars.at("sample_size") == 35);
    CHECK(ok("MILSTD414", revised(500001, 1.0, "Unknown", "S3")).scalars.at("sample_size") == 20);
}

TEST_CASE("MIL-STD-414: what the revised scheme does not offer", "[proc_spc][milstd]") {
    // The plan of the product specification stays as documented, and is not marked as derived.
    const auto spec = ok("MILSTD414", revised(40, 1.0));
    CHECK(spec.scalars.at("max_pct_nonconforming") == Approx(3.33));
    CHECK(spec.warnings.empty());

    auto o = revised(500, 1.0);
    o["RevisedPlans"] = "Tabled";
    CHECK(contains(error_of("MILSTD414", o), "Not available"));
    for (const char* type : {"Tightened", "Reduced"}) {
        o = revised(500, 1.0);
        o["InspectionType"] = type;
        CHECK(contains(error_of("MILSTD414", o), "Not available"));
    }
    for (const double aql : {0.04, 0.065, 1.2, 15.0}) CHECK(contains(error_of("MILSTD414", revised(500, aql)), "Not available"));
    CHECK(contains(error_of("MILSTD414", revised(500, 1.0, "Unknown", "IV")), "S3, S4, I, II and III"));
    CHECK(contains(error_of("MILSTD414", {{"LotSize", 500}, {"InspectionLevel", "S3"}}), "revised code letters"));
    CHECK(contains(error_of("MILSTD414", revised(5, 0.10)), "100% inspection"));
}

TEST_CASE("MIL-STD-414: known variability plans misprinted in Table D-3", "[proc_spc][milstd]") {
    // Table D-3 prints n = 6 (C, 4.0) and n = 39 (M, 6.5); Tables D-1 and D-4 print 2 and 29.
    const auto c = ok("MILSTD414", {{"LotSize", 30}, {"AQL", 4.0}, {"Variability", "Known"}, {"InspectionLevel", "III"}});
    CHECK(c.scalars.at("sample_size") == 2);
    CHECK(c.scalars.at("k_factor") == Approx(0.936));
    CHECK(c.scalars.at("max_pct_nonconforming") == Approx(9.27));
}
