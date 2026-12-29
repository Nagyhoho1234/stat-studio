// ARIMA control charts, general gage studies and confidence limits of capability indices.
// Expected values come from the product specification or from R 4.4.2, statsmodels, SciPy and
// numpy calculations that share no code with the library; each test names its source.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "st/core/job.hpp"
#include "st/engine/registry.hpp"
#include "st/model/datasheet.hpp"
#include "st/proc/spc.hpp"
#include "../../libs/proc_spc/src/spc_distribution.hpp"

#include <algorithm>
#include <cmath>
#include <array>
#include <initializer_list>
#include <limits>
#include <map>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

using Catch::Approx;
using namespace st::engine;
using namespace st::model;

namespace {

using NumCol = std::pair<std::string, std::vector<double>>;
using Inputs = std::map<std::string, std::string>;
constexpr double kMissing = std::numeric_limits<double>::quiet_NaN();

struct Sheet {
    DataBook db;
    Sheet(std::initializer_list<NumCol> cols) {
        for (const auto& c : cols) db.active_sheet().add_column(Column::make_numeric(c.first, c.second));
    }
};

st::core::Result<ProcedureOutput> run(const std::string& id, const Sheet& sheet, Inputs inputs, nlohmann::json options,
                                      st::core::JobContext* shared = nullptr) {
    static const ProcedureRegistry reg = [] {
        ProcedureRegistry r;
        st::proc::register_spc_procedures(r);
        return r;
    }();
    ProcedureRequest req;
    req.inputs = std::move(inputs);
    req.options = options.is_null() ? nlohmann::json::object() : std::move(options);
    st::core::JobContext local;
    st::core::JobContext& job = shared ? *shared : local;
    const auto proc = reg.find(id);
    REQUIRE(proc != nullptr);
    return execute_procedure(*proc, sheet.db, req, job);
}

ProcedureOutput ok(const std::string& id, const Sheet& sheet, Inputs inputs, nlohmann::json options = {}) {
    auto res = run(id, sheet, std::move(inputs), std::move(options));
    INFO(id << ": " << (res ? std::string("ok") : res.error().message));
    REQUIRE(res.has_value());
    return *res;
}

std::string error_of(const std::string& id, const Sheet& sheet, Inputs inputs, nlohmann::json options = {}) {
    const auto res = run(id, sheet, std::move(inputs), std::move(options));
    INFO(id);
    REQUIRE_FALSE(res.has_value());
    return res.error().message;
}

bool contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

double num(const CellValue& c) {
    if (const auto* d = std::get_if<double>(&c)) return *d;
    if (const auto* i = std::get_if<int64_t>(&c)) return static_cast<double>(*i);
    return kMissing;
}

const TableOutput& table(const ProcedureOutput& out, const std::string& key) {
    const auto* t = out.find_table(key);
    INFO("table " << key);
    REQUIRE(t != nullptr);
    return *t;
}

// Cell of the row whose first entry, leading blanks removed, is `name`.
double cell(const ProcedureOutput& out, const std::string& key, const std::string& name, size_t column) {
    for (const auto& row : table(out, key).rows) {
        const auto* s = std::get_if<std::string>(&row[0]);
        if (!s) continue;
        const size_t start = s->find_first_not_of(' ');
        if (start != std::string::npos && s->substr(start) == name) return num(row.at(column));
    }
    FAIL("no row " << name << " in " << key);
    return kMissing;
}

// Box and Jenkins, Series A (chemical process concentration, 197 values), as distributed in the R
// package FitAR 1.94 (CRAN archive, GPL >= 2). Its first 120 values are the specification's sample.
const std::vector<double> kSeriesA = {
    17, 16.6, 16.3, 16.1, 17.1, 16.9, 16.8, 17.4, 17.1, 17, 16.7, 17.4, 17.2, 17.4, 17.4, 17, 17.3, 17.2, 17.4, 16.8, 17.1, 17.4, 17.4, 17.5,
    17.4, 17.6, 17.4, 17.3, 17, 17.8, 17.5, 18.1, 17.5, 17.4, 17.4, 17.1, 17.6, 17.7, 17.4, 17.8, 17.6, 17.5, 16.5, 17.8, 17.3, 17.3, 17.1, 17.4,
    16.9, 17.3, 17.6, 16.9, 16.7, 16.8, 16.8, 17.2, 16.8, 17.6, 17.2, 16.6, 17.1, 16.9, 16.6, 18, 17.2, 17.3, 17, 16.9, 17.3, 16.8, 17.3, 17.4,
    17.7, 16.8, 16.9, 17, 16.9, 17, 16.6, 16.7, 16.8, 16.7, 16.4, 16.5, 16.4, 16.6, 16.5, 16.7, 16.4, 16.4, 16.2, 16.4, 16.3, 16.4, 17, 16.9,
    17.1, 17.1, 16.7, 16.9, 16.5, 17.2, 16.4, 17, 17, 16.7, 16.2, 16.6, 16.9, 16.5, 16.6, 16.6, 17, 17.1, 17.1, 16.7, 16.8, 16.3, 16.6, 16.8,
    16.9, 17.1, 16.8, 17, 17.2, 17.3, 17.2, 17.3, 17.2, 17.2, 17.5, 16.9, 16.9, 16.9, 17, 16.5, 16.7, 16.8, 16.7, 16.7, 16.6, 16.5, 17, 16.7,
    16.7, 16.9, 17.4, 17.1, 17, 16.8, 17.2, 17.2, 17.4, 17.2, 16.9, 16.8, 17, 17.4, 17.2, 17.2, 17.1, 17.1, 17.1, 17.4, 17.2, 16.9, 16.9, 17,
    16.7, 16.9, 17.3, 17.8, 17.8, 17.6, 17.5, 17, 16.9, 17.1, 17.2, 17.4, 17.5, 17.9, 17, 17, 17, 17.2, 17.3, 17.4, 17.4, 17, 18, 18.2,
    17.6, 17.8, 17.7, 17.2, 17.4};
std::vector<double> first(size_t n) { return {kSeriesA.begin(), kSeriesA.begin() + static_cast<std::ptrdiff_t>(n)}; }

}  // namespace

// ---------------------------------------------------------------------------- ARIMACHART

TEST_CASE("ARIMACHART: exact maximum likelihood agrees with R arima()", "[proc_spc][arima]") {
    // arima(x[1:120], c(2,0,0), method = "ML")
    const auto ar = ok("ARIMACHART", Sheet({{"C", first(120)}}), {{"Data", "C"}}, {{"OrderP", 2}});
    CHECK(cell(ar, "model", "AR(1)", 1) == Approx(0.344297740).margin(2e-6));
    CHECK(cell(ar, "model", "AR(2)", 1) == Approx(0.333517341).margin(2e-6));
    CHECK(cell(ar, "model", "Mean", 1) == Approx(16.996445138).margin(2e-6));
    CHECK(ar.scalars.at("log_likelihood") == Approx(-40.20904785).epsilon(1e-8));
    CHECK(ar.scalars.at("aic") == Approx(2.0 * 40.20904785 + 8.0).epsilon(1e-8));
    CHECK(ar.scalars.at("sigma_residual") == Approx(std::sqrt(0.11391776 * 120.0 / 117.0)).epsilon(1e-6));
    CHECK(cell(ar, "model", "AR(1)", 2) == Approx(0.0853223).epsilon(0.03));
    CHECK(cell(ar, "model", "Mean", 2) == Approx(0.0933092).epsilon(0.03));
    const auto& resid = ar.saveable_columns.at(0).column;
    CHECK(resid.as_double(0) == Approx(0.0028695157).margin(2e-6));
    CHECK(resid.as_double(1) == Approx(-0.3754775196).margin(2e-6));
    CHECK(resid.as_double(119) == Approx(0.1723265575).margin(2e-6));
    // The specification prints .349114, .335688 and 17.0007 with standard errors .0869 and .0955.
    CHECK(cell(ar, "model", "AR(1)", 1) == Approx(0.349114).margin(0.1 * 0.0869));
    CHECK(cell(ar, "model", "AR(2)", 1) == Approx(0.335688).margin(0.1 * 0.0870));
    CHECK(cell(ar, "model", "Mean", 1) == Approx(17.0007).margin(0.1 * 0.0955));
    CHECK(ar.scalars.at("sigma_mse") == Approx(0.341777).epsilon(1e-3));

    // R writes moving average terms with the opposite sign: ma1 = -0.5758396.
    const Sheet full({{"C", kSeriesA}});
    const auto arma = ok("ARIMACHART", full, {{"Data", "C"}}, {{"OrderQ", 1}});
    CHECK(cell(arma, "model", "AR(1)", 1) == Approx(0.908684040).margin(5e-6));
    CHECK(cell(arma, "model", "MA(1)", 1) == Approx(0.575839581).margin(5e-6));
    CHECK(cell(arma, "model", "Mean", 1) == Approx(17.065276812).margin(5e-6));
    CHECK(arma.scalars.at("log_likelihood") == Approx(-50.74509155).epsilon(1e-8));
    CHECK(cell(arma, "model", "MA(1)", 2) == Approx(0.1156059).epsilon(0.25));

    const auto ima = ok("ARIMACHART", full, {{"Data", "C"}},
                        {{"OrderP", 0}, {"DiffOrder", 1}, {"OrderQ", 1}, {"IncludeConstant", false}});
    CHECK(cell(ima, "model", "MA(1)", 1) == Approx(0.69938426).margin(2e-6));
    // Likelihood of the differenced series with a dense covariance matrix (scipy); R's own value,
    // -53.508645, contains the diffuse prior it puts on the undifferenced level.
    CHECK(ima.scalars.at("log_likelihood") == Approx(-53.508690319).epsilon(1e-9));
    CHECK(num(table(ima, "summary").rows[2][1]) == 196.0);
}

TEST_CASE("ARIMACHART: seasonal models agree with R arima()", "[proc_spc][arima]") {
    // R datasets, AirPassengers and USAccDeaths. Differenced model: dense covariance matrix of the
    // differenced series (scipy); arima() gives .40183 and .55694 with its diffuse prior.
    std::vector<double> air = {
        112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118, 115, 126, 141, 135, 125, 149, 170, 170, 158, 133, 114, 140,
        145, 150, 178, 163, 172, 178, 199, 199, 184, 162, 146, 166, 171, 180, 193, 181, 183, 218, 230, 242, 209, 191, 172, 194,
        196, 196, 236, 235, 229, 243, 264, 272, 237, 211, 180, 201, 204, 188, 235, 227, 234, 264, 302, 293, 259, 229, 203, 229,
        242, 233, 267, 269, 270, 315, 364, 347, 312, 274, 237, 278, 284, 277, 317, 313, 318, 374, 413, 405, 355, 306, 271, 306,
        315, 301, 356, 348, 355, 422, 465, 467, 404, 347, 305, 336, 340, 318, 362, 348, 363, 435, 491, 505, 404, 359, 310, 337,
        360, 342, 406, 396, 420, 472, 548, 559, 463, 407, 362, 405, 417, 391, 419, 461, 472, 535, 622, 606, 508, 461, 390, 432};
    for (double& v : air) v = std::log(v);
    const auto o = ok("ARIMACHART", Sheet({{"A", air}}), {{"Data", "A"}},
                      {{"OrderP", 0}, {"DiffOrder", 1}, {"OrderQ", 1}, {"SeasonalD", 1}, {"SeasonalQ", 1}, {"SeasonLength", 12},
                       {"IncludeConstant", false}});
    CHECK(cell(o, "model", "MA(1)", 1) == Approx(0.40182313).margin(2e-6));
    CHECK(cell(o, "model", "SMA(1)", 1) == Approx(0.55693651).margin(2e-6));
    CHECK(o.scalars.at("log_likelihood") == Approx(244.69648683).epsilon(1e-9));
    CHECK(o.scalars.at("sigma_residual") == Approx(0.0369999967).epsilon(1e-6));
    CHECK(cell(o, "model", "MA(1)", 2) == Approx(0.0896438).epsilon(0.1));
    CHECK(o.saveable_columns.at(0).column.size() == 144);
    CHECK(std::isnan(o.saveable_columns.at(0).column.as_double(12)));
    CHECK(o.saveable_columns.at(0).column.as_double(143) == Approx(-0.01496919896).margin(1e-6));

    const Sheet deaths({{"D", {9007, 8106, 8928, 9137, 10017, 10826, 11317, 10744, 9713, 9938, 9161, 8927, 7750, 6981, 8038, 8422, 8714, 9512,
                               10120, 9823, 8743, 9129, 8710, 8680, 8162, 7306, 8124, 7870, 9387, 9556, 10093, 9620, 8285, 8466, 8160, 8034,
                               7717, 7461, 7767, 7925, 8623, 8945, 10078, 9179, 8037, 8488, 7874, 8647, 7792, 6957, 7726, 8106, 8890, 9299,
                               10625, 9302, 8314, 8850, 8265, 8796, 7836, 6892, 7791, 8192, 9115, 9434, 10484, 9827, 9110, 9070, 8633, 9240}}});
    const auto s = ok("ARIMACHART", deaths, {{"Data", "D"}}, {{"OrderQ", 1}, {"SeasonalP", 1}});
    CHECK(cell(s, "model", "AR(1)", 1) == Approx(0.836228064).margin(2e-4));
    CHECK(cell(s, "model", "MA(1)", 1) == Approx(0.184738155).margin(2e-4));
    CHECK(cell(s, "model", "SAR(1)", 1) == Approx(0.872413768).margin(2e-4));
    CHECK(cell(s, "model", "Mean", 1) == Approx(9314.098658).epsilon(1e-4));
    CHECK(s.scalars.at("log_likelihood") == Approx(-532.8522518).epsilon(1e-8));
}

TEST_CASE("ARIMACHART: control to standard reproduces the specification", "[proc_spc][arima]") {
    // Mean 17.0007, sigma .415913 and AR coefficients of the specification's analysis summary.
    nlohmann::json options = {{"OrderP", 2}, {"StudyType", "Standard"}, {"StandardMean", 17.0007}, {"StandardSigma", 0.415913},
                              {"StandardAR", "0.349114, 0.335688"}, {"ChartType", "LongTerm"},
                              {"LSL", 15.5}, {"USL", 18.5}, {"Target", 17.0}};
    const Sheet s({{"C", first(120)}});
    const auto o = ok("ARIMACHART", s, {{"Data", "C"}}, options);
    CHECK(o.scalars.at("ucl") == Approx(18.2484).epsilon(1e-5));
    CHECK(o.scalars.at("lcl") == Approx(15.753).epsilon(1e-5));
    CHECK(o.scalars.at("sigma_residual") == Approx(0.333316).epsilon(1e-5));
    CHECK(cell(o, "model", "Constant", 1) == Approx(5.35859).epsilon(2e-5));
    CHECK(o.scalars.at("ooc_count") == 0.0);
    CHECK(o.scalars.at("ooc_dispersion") == 2.0);
    CHECK(o.scalars.at("dispersion_ucl") == Approx(1.22844).epsilon(1e-3));
    CHECK(cell(o, "capability", "Cp/Pp", 1) == Approx(1.20217).epsilon(1e-5));
    CHECK(cell(o, "capability", "Cp/Pp", 2) == Approx(1.18476).epsilon(1e-5));
    CHECK(cell(o, "capability", "CR/PR (%)", 1) == Approx(83.1826).epsilon(1e-5));
    CHECK(cell(o, "capability", "Cpk/Ppk", 1) == Approx(1.20161).epsilon(1e-5));
    CHECK(cell(o, "capability", "Cpk/Ppk", 2) == Approx(1.1842).epsilon(1e-4));
    CHECK(cell(o, "capability", "K", 2) == Approx(0.000470617).epsilon(0.02));  // 17.0007 is rounded

    options["StandardAR"] = "0.9, 0.3";
    CHECK(contains(error_of("ARIMACHART", s, {{"Data", "C"}}, options), "stationary"));
    options["StandardAR"] = "0.9";
    CHECK(contains(error_of("ARIMACHART", s, {{"Data", "C"}}, options), "1 values"));
}

TEST_CASE("ARIMACHART: chart types and sigma sources", "[proc_spc][arima]") {
    const Sheet s({{"C", first(120)}});
    const Inputs in = {{"Data", "C"}};
    // Specification: moving ranges beyond their limit at observations 44 and 64; process sigma from MR(2) .4159.
    const auto lt = ok("ARIMACHART", s, in, {{"OrderP", 2}, {"SigmaSource", "Range"}, {"ChartType", "LongTerm"}});
    const auto& v = table(lt, "mr_violations").rows;
    std::vector<std::string> beyond;
    for (const auto& r : v) if (num(r[2]) == 1.0) beyond.push_back(std::get<std::string>(r[0]));
    CHECK(beyond == std::vector<std::string>{"44", "64"});
    CHECK(lt.scalars.at("process_sigma") == Approx(0.415913).epsilon(0.02));
    CHECK(lt.scalars.at("mean_residual_mr") == Approx(0.375981).epsilon(0.005));
    CHECK(lt.scalars.at("sigma_residual") == Approx(lt.scalars.at("mean_residual_mr") / 1.128));
    // Eq. 10 for an AR(2) process
    const double p1 = cell(lt, "model", "AR(1)", 1), p2 = cell(lt, "model", "AR(2)", 1), sa = lt.scalars.at("sigma_residual");
    const double sz = sa * std::sqrt((1.0 - p2) / (1.0 + p2) / ((1.0 - p2) * (1.0 - p2) - p1 * p1));
    CHECK(lt.scalars.at("process_sigma") == Approx(sz).epsilon(1e-9));
    CHECK(lt.scalars.at("ucl") == Approx(lt.scalars.at("process_mean") + 3.0 * sz).epsilon(1e-9));

    // The same points signal on the one-step, residual and normalized charts.
    const nlohmann::json tight = {{"OrderP", 2}, {"SigmaMultiplier", 1.5}, {"RunsRules", false}};
    std::vector<std::vector<std::string>> flagged;
    for (const char* type : {"OneStep", "Residuals", "NormalizedResiduals"}) {
        auto opt = tight;
        opt["ChartType"] = type;
        const auto o = ok("ARIMACHART", s, in, opt);
        flagged.emplace_back();
        for (const auto& r : table(o, "violations").rows) flagged.back().push_back(std::get<std::string>(r[0]));
    }
    CHECK(flagged[0].size() > 5);
    CHECK(flagged[0] == flagged[1]);
    CHECK(flagged[1] == flagged[2]);

    CHECK(contains(error_of("ARIMACHART", s, in, {{"DiffOrder", 1}, {"ChartType", "LongTerm"}}), "long-term"));
    CHECK(contains(error_of("ARIMACHART", s, in, {{"IncludeConstant", false}}), "constant"));
    CHECK(contains(error_of("ARIMACHART", s, in, {{"SeasonalP", 1}, {"SeasonLength", 500}}), "season length"));
    CHECK(contains(error_of("ARIMACHART", s, in, {{"SeasonalD", 2}, {"SeasonLength", 100}}), "Insufficient data"));
}

TEST_CASE("ARIMACHART: grouped data chart the subgroup means", "[proc_spc][arima]") {
    std::vector<double> long_data, a, b, c, mean, range, size;
    for (size_t i = 0; i < 60; ++i) {
        const double x = kSeriesA[i], w = 0.1 + 0.02 * static_cast<double>(i % 5);
        for (double v : {x - w, x, x + w}) long_data.push_back(v);
        a.push_back(x - w);
        b.push_back(x);
        c.push_back(x + w);
        mean.push_back(x);
        range.push_back(2.0 * w);
        size.push_back(3.0);
    }
    const auto direct = ok("ARIMACHART", Sheet({{"M", mean}}), {{"Data", "M"}});
    const auto by_size = ok("ARIMACHART", Sheet({{"X", long_data}}), {{"Data", "X"}}, {{"SubgroupSize", 3}, {"SigmaSource", "Range"}});
    const auto wide = ok("ARIMACHART", Sheet({{"a", a}, {"b", b}, {"c", c}}), {{"Data", "a,b,c"}});
    const auto stats = ok("ARIMACHART", Sheet({{"M", mean}, {"R", range}, {"N", size}}), {{"Data", "M"}, {"Ranges", "R"}, {"Sizes", "N"}});
    for (const auto* o : {&by_size, &wide, &stats}) {
        CHECK(cell(*o, "model", "AR(1)", 1) == Approx(cell(direct, "model", "AR(1)", 1)).epsilon(1e-6));
        CHECK(o->scalars.at("dispersion_ucl") == Approx(0.28 / 1.693 * (1.693 + 3.0 * 0.888)).epsilon(1e-9));
    }
    CHECK(wide.scalars.at("sigma_residual") == Approx(direct.scalars.at("sigma_residual")).epsilon(1e-6));
    CHECK(by_size.scalars.at("sigma_residual") == Approx(0.28 / 1.693 / std::sqrt(3.0)).epsilon(1e-9));
}

TEST_CASE("ARIMACHART: odd data end in a clear error or a warning", "[proc_spc][arima]") {
    const Inputs in = {{"Data", "x"}};
    std::vector<double> line, alternating, huge, gap = first(40);
    for (int i = 0; i < 40; ++i) {
        line.push_back(3.0 + 2.0 * i);
        alternating.push_back(i % 2 ? 1.0 : -1.0);
        huge.push_back((i % 3) * 1e300);
    }
    gap[7] = kMissing;
    CHECK(contains(error_of("ARIMACHART", Sheet({{"x", std::vector<double>(40, 5.0)}}), in), "constant"));
    CHECK_FALSE(run("ARIMACHART", Sheet({{"x", line}}), in, {{"DiffOrder", 1}}).has_value());
    CHECK_FALSE(run("ARIMACHART", Sheet({{"x", {1, 2, 1}}}), in, {{"OrderQ", 1}}).has_value());
    (void)run("ARIMACHART", Sheet({{"x", alternating}}), in, {{"OrderQ", 2}});
    (void)run("ARIMACHART", Sheet({{"x", huge}}), in, {{"OrderQ", 1}});
    const auto g = ok("ARIMACHART", Sheet({{"x", gap}}), in, {{"OrderQ", 1}});
    CHECK(contains(g.warnings.at(0), "gap"));
    CHECK(std::isnan(g.saveable_columns.at(0).column.as_double(7)));
    // An over-differenced series puts the moving average root on the unit circle.
    const auto over = ok("ARIMACHART", Sheet({{"x", first(60)}}), in, {{"OrderP", 0}, {"DiffOrder", 2}, {"OrderQ", 2}});
    CHECK_FALSE(over.warnings.empty());
}

// ---------------------------------------------------------------------------- GAGE_GLM

TEST_CASE("GAGE_GLM: coating example of the specification", "[proc_spc][gage]") {
    // The data file is not printed in full. A balanced study with 3 operators, 10 parts, 2 coatings
    // and 2 repeats that has the printed sums of squares gives the same table.
    std::vector<double> op, part, coat, y;
    const double fo = std::sqrt(0.0928467 / 40.0 / 2.0), fc = std::sqrt(0.0381633 / 120.0), fe = std::sqrt(0.06894 / 120.0);
    const double fp = std::sqrt(2.20249 / 12.0 / 82.5);
    for (int o = 0; o < 3; ++o)
        for (int p = 0; p < 10; ++p)
            for (int c = 0; c < 2; ++c)
                for (int r = 0; r < 2; ++r) {
                    op.push_back(o);
                    part.push_back(p);
                    coat.push_back(c);
                    y.push_back(30.0 + fo * (o - 1) + fp * (p - 4.5) + fc * (2 * c - 1) + fe * (2 * r - 1));
                }
    const Sheet s({{"O", op}, {"P", part}, {"Coating", coat}, {"M", y}});
    const Inputs in = {{"Measurement", "M"}, {"Part", "P"}, {"Operator", "O"}, {"Factors", "Coating"}};
    const auto o = ok("GAGE_GLM", s, in, {{"Tolerance", 1}});
    CHECK(cell(o, "anova", "Operator", 4) == Approx(72.0525).epsilon(1e-5));
    CHECK(cell(o, "anova", "Part", 4) == Approx(379.825).epsilon(1e-5));
    CHECK(cell(o, "anova", "Coating", 4) == Approx(59.2323).epsilon(1e-5));
    CHECK(cell(o, "anova", "Repeatability (Error)", 1) == 107.0);
    CHECK(cell(o, "anova", "Total (Corr.)", 2) == Approx(2.40244).epsilon(1e-5));
    CHECK(cell(o, "components", "Total Gage R&R", 1) == Approx(0.00241409).epsilon(1e-5));
    CHECK(cell(o, "components", "Total Gage R&R", 2) == Approx(10.61).epsilon(1e-3));
    CHECK(cell(o, "components", "Repeatability (EV)", 7) == Approx(26.69).epsilon(1e-3));
    CHECK(cell(o, "components", "Operator", 1) == Approx(0.00114448).epsilon(1e-5));
    CHECK(cell(o, "components", "Operator", 7) == Approx(47.4081).epsilon(1e-5));
    CHECK(cell(o, "components", "Coating", 1) == Approx(0.000625317).epsilon(1e-5));
    CHECK(cell(o, "components", "Coating", 2) == Approx(2.7482).epsilon(1e-4));
    CHECK(cell(o, "components", "Part-to-Part (PV)", 1) == Approx(0.0203397).epsilon(1e-5));
    CHECK(cell(o, "components", "Total Variation (TV)", 1) == Approx(0.0227538).epsilon(1e-5));
    CHECK(cell(o, "components", "Total Gage R&R", 6) == Approx(29.48).epsilon(1e-3));
    CHECK(cell(o, "components", "Coating", 6) == Approx(15.0038).epsilon(1e-4));
    CHECK(o.scalars.at("ndc") == 4.0);
    CHECK(o.scalars.at("ndc_tolerance") == 4.0);
    for (const char* key : {"run_chart", "operator_part", "rr_plot", "box_plot"}) CHECK(o.find_plot(key) != nullptr);

    // A known process sigma replaces the total variation.
    const auto known = ok("GAGE_GLM", s, in, {{"ProcessSigma", 0.2}});
    CHECK(cell(known, "components", "Total Variation (TV)", 1) == Approx(0.04));
    CHECK(cell(known, "components", "Part-to-Part (PV)", 1) == Approx(0.04 - 0.00241409).epsilon(1e-5));
    CHECK(contains(error_of("GAGE_GLM", s, in, {{"ProcessSigma", 0.01}}), "process sigma"));
}

namespace {
// 60 readings with missing cells, 3 operators, 6 parts, 2 coatings.
const Sheet& unbalanced() {
    static const Sheet s({
        {"O", {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2}},
        {"P", {0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 5, 5, 5, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5}},
        {"Coat", {0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 1, 1}},
        {"M", {8.767, 8.799, 8.471, 9.031, 8.931, 9.416, 9.571, 10.104, 8.877, 8.922, 9.262, 10.114, 10.371, 10.139, 10.621, 11.248, 11.486, 11.741, 11.841, 9.539, 9.739, 9.482, 9.06, 9.585, 9.452, 8.971, 9.092, 9.519, 9.014, 8.521, 8.976, 9.288, 9.594, 10.017, 10.288, 11.31, 11.652, 8.953, 8.978, 9.459, 8.751, 8.917, 9.138, 9.289, 9.186, 9.4, 8.728, 9.006, 8.795, 9.262, 8.887, 9.691, 9.622, 10.318, 11.512, 11.928, 11.663, 8.739, 9.147, 9.013}}});
    return s;
}
const Inputs kCoated = {{"Measurement", "M"}, {"Part", "P"}, {"Operator", "O"}, {"Factors", "Coat"}};
}  // namespace

TEST_CASE("GAGE_GLM: unbalanced studies with an additional factor", "[proc_spc][gage]") {
    // numpy: explicit projections with pseudo-inverses, traces for the expected mean squares.
    const auto o = ok("GAGE_GLM", unbalanced(), kCoated, {{"Effects", "A, B, C, A*B"}, {"InteractionsInReproducibility", false}});
    CHECK(cell(o, "anova", "Operator", 2) == Approx(0.295727694).epsilon(1e-7));
    CHECK(cell(o, "anova", "Operator", 5) == Approx(0.561746595).epsilon(1e-6));
    CHECK(cell(o, "anova", "Part", 4) == Approx(37.6818263).epsilon(1e-7));
    CHECK(cell(o, "anova", "Part", 5) == Approx(4.02846993e-06).epsilon(1e-5));
    CHECK(cell(o, "anova", "Coat", 4) == Approx(48.2783735).epsilon(1e-7));
    CHECK(cell(o, "anova", "Operator x Part", 4) == Approx(6.98058776).epsilon(1e-7));
    CHECK(cell(o, "anova", "Operator x Part", 1) == 10.0);
    CHECK(cell(o, "components", "Repeatability (EV)", 1) == Approx(0.033163607).epsilon(1e-7));
    CHECK(cell(o, "components", "Operator", 1) == 0.0);  // estimate -.0048
    CHECK(cell(o, "components", "Coat", 1) == Approx(0.05674021994).epsilon(1e-7));
    CHECK(cell(o, "components", "Interactions with Parts", 1) == Approx(0.06144652733).epsilon(1e-7));
    CHECK(cell(o, "components", "Reproducibility", 1) == Approx(0.05674021994).epsilon(1e-7));
    CHECK(cell(o, "components", "Part-to-Part (PV)", 1) == Approx(0.8984739949).epsilon(1e-7));
    CHECK(o.scalars.at("grr") == Approx(std::sqrt(0.033163607 + 0.05674021994 + 0.06144652733)).epsilon(1e-7));

    // Mixed model: the fixed coating is tested against its interaction with the random parts.
    const auto m = ok("GAGE_GLM", unbalanced(), kCoated, {{"Effects", "A B C A*B B*C"}, {"FixedFactors", "C"}});
    CHECK(cell(m, "anova", "Coat", 4) == Approx(71.230225).epsilon(1e-7));
    CHECK(cell(m, "anova", "Coat", 5) == Approx(0.000647552007).epsilon(1e-5));
    CHECK(cell(m, "anova", "Part", 5) == Approx(1.08830473e-05).epsilon(1e-5));
    CHECK(cell(m, "components", "Part-to-Part (PV)", 1) == Approx(0.9001644225).epsilon(1e-7));
    CHECK(cell(m, "components", "Operator x Part", 1) == Approx(0.05993292348).epsilon(1e-7));
    CHECK(m.scalars.at("grr") == Approx(std::sqrt(0.03458837559 + 0.05993292348)).epsilon(1e-7));
    CHECK(std::any_of(m.warnings.begin(), m.warnings.end(), [](const auto& w) { return contains(w, "Fixed effects (Coat)"); }));

    // Main effects by default.
    const auto d = ok("GAGE_GLM", unbalanced(), kCoated);
    CHECK(cell(d, "components", "Operator", 1) == Approx(0.003868362633).epsilon(1e-7));
    CHECK(cell(d, "components", "Coat", 1) == Approx(0.04887765792).epsilon(1e-7));

    // The two-factor study gives the same components whether or not the effects are written out.
    const Inputs plain = {{"Measurement", "M"}, {"Part", "P"}, {"Operator", "O"}};
    const auto x = ok("GAGE_GLM", unbalanced(), plain, {{"IncludeInteraction", true}});
    const auto y = ok("GAGE_GLM", unbalanced(), plain, {{"Effects", "A,B,A*B"}});
    for (const char* key : {"ev", "av", "pv", "tv"}) CHECK(x.scalars.at(key) == Approx(y.scalars.at(key)).epsilon(1e-9));
}

TEST_CASE("GAGE_GLM: nested studies", "[proc_spc][gage]") {
    // Each operator has parts of their own, each part two positions. References as above (numpy).
    const Sheet s({
        {"O", {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3}},
        {"P", {0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 3, 3, 3, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2}},
        {"Pos", {0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1}},
        {"M", {4.55, 4.618, 4.603, 4.5, 3.81, 4.034, 3.66, 5.231, 4.99, 5.498, 5.916, 6.212, 4.72, 4.794, 4.78, 4.682, 6.549, 6.443, 6.394, 6.479, 6.421, 4.748, 4.625, 6.22, 5.172, 5.546, 5.099, 4.95, 5.092, 5.475, 5.198, 5.472, 5.462, 5.633, 5.434, 5.607, 6.009, 5.533, 4.684, 4.697, 4.387, 3.973, 4.289, 5.549, 5.155, 4.424, 4.149, 4.3, 4.704, 4.672, 5.23, 5.095, 4.998}}});
    const Inputs in = {{"Measurement", "M"}, {"Part", "P"}, {"Operator", "O"}, {"Factors", "Pos"}};
    const auto o = ok("GAGE_GLM", s, in, {{"Effects", "A, B(A), C(B A)"}});
    CHECK(cell(o, "anova", "Operator", 4) == Approx(1.4246177).epsilon(1e-6));
    CHECK(cell(o, "anova", "Operator", 5) == Approx(0.298722192).epsilon(1e-6));
    CHECK(cell(o, "anova", "Part(Operator)", 1) == 9.0);
    CHECK(cell(o, "anova", "Part(Operator)", 5) == Approx(0.0109670265).epsilon(1e-6));
    CHECK(cell(o, "anova", "Pos(Operator Part)", 1) == 13.0);
    CHECK(cell(o, "components", "Operator", 1) == Approx(0.05661755045).epsilon(1e-7));
    CHECK(cell(o, "components", "Part-to-Part (PV)", 1) == Approx(0.30522744517).epsilon(1e-7));
    CHECK(cell(o, "components", "Pos(Operator Part)", 1) == Approx(0.17347764627).epsilon(1e-7));

    // Balanced and nested: statsmodels MixedLM (REML) gives 1.2726, .6662 and .09004.
    std::vector<double> op, part;
    for (int i = 0; i < 36; ++i) {
        op.push_back(i / 12);
        part.push_back(i % 12 / 3);
    }
    const Sheet b({{"O", op}, {"P", part},
                   {"M", {3.64, 3.44, 4.09, 4.16, 3.74, 3.84, 2.83, 3.16, 2.87, 4.56, 5.06, 4.04, 5.96, 5.98, 5.55, 4.86, 4.62, 4.66,
                          5.16, 4.8, 4.15, 3.82, 3.43, 4.25, 7.15, 6.78, 6.85, 6.98, 6.95, 6.91, 6.08, 6.0, 5.9, 4.91, 4.55, 5.09}}});
    const Inputs two = {{"Measurement", "M"}, {"Part", "P"}, {"Operator", "O"}};
    const auto n = ok("GAGE_GLM", b, two, {{"Effects", "A,B(A)"}});
    CHECK(cell(n, "components", "Operator", 1) == Approx(1.2726).epsilon(1e-3));
    CHECK(cell(n, "components", "Part-to-Part (PV)", 1) == Approx(0.6662).epsilon(2e-3));
    CHECK(cell(n, "components", "Repeatability (EV)", 1) == Approx(0.09004).epsilon(1e-3));

    // Refused with an explanation
    CHECK(contains(error_of("GAGE_GLM", s, in, {{"Effects", "A,C"}}), "include the parts"));
    CHECK(contains(error_of("GAGE_GLM", s, in, {{"Effects", "A,B,D"}}), "'D'"));
    CHECK(contains(error_of("GAGE_GLM", s, in, {{"Effects", "A,B(A"}}), "parentheses"));
    CHECK(contains(error_of("GAGE_GLM", s, in, {{"Effects", "A,B,B(A),A*B"}}), "same groups"));
    CHECK(contains(error_of("GAGE_GLM", s, in, {{"Effects", "A,B*B"}}), "twice"));
    CHECK(contains(error_of("GAGE_GLM", s, in, {{"FixedFactors", "B"}}), "random"));
    CHECK_FALSE(run("GAGE_GLM", s, {{"Measurement", "M"}, {"Part", "P"}, {"Operator", "O"}, {"Factors", "M"}}, {}).has_value());
    const Sheet confounded({{"O", {0, 0, 1, 1, 2, 2}}, {"P", {0, 0, 1, 1, 0, 0}}, {"F", {5, 5, 6, 6, 5, 5}}, {"M", {1, 2, 3, 4, 2, 3}}});
    CHECK(contains(error_of("GAGE_GLM", confounded, {{"Measurement", "M"}, {"Part", "P"}, {"Operator", "O"}, {"Factors", "F"}}), "separated"));
}

// ---------------------------------------------------------------------------- capability

TEST_CASE("Capability confidence intervals of the bottle strength example", "[proc_spc][capability]") {
    // 100 values with the mean 254.64 and standard deviation 10.6823 of the specification.
    std::vector<double> x;
    for (int i = 0; i < 100; ++i) x.push_back(254.64 + (i % 2 ? 1.0 : -1.0) * 10.6823 * std::sqrt(0.99));
    const Sheet s({{"X", x}});
    const nlohmann::json spec = {{"LSL", 200}, {"USL", 300}, {"Target", 250}};
    const auto o = ok("CAPABILITY1", s, {{"Data", "X"}}, spec);
    const auto limits = [&](const char* name, double lo, double hi) {
        INFO(name);
        CHECK(cell(o, "intervals", name, 2) == Approx(lo).epsilon(1e-4));
        CHECK(cell(o, "intervals", name, 3) == Approx(hi).epsilon(1e-4));
    };
    limits("Pp", 1.34307, 1.77699);
    limits("Ppk", 1.20773, 1.62312);
    // Printed Cpm 1.4299 [1.23435, 1.6251] has the divisor n - 1 around the target; formula 11,
    // Cp / sqrt(1 + ((mean - T) / sigma)^2), gives 1.4310442. The limits keep the printed ratio.
    CHECK(cell(o, "indices", "Cpm", 2) == Approx(1.56021 / std::sqrt(1.0 + std::pow(4.64 / 10.6823, 2))).epsilon(1e-5));
    CHECK(cell(o, "intervals", "Cpm", 2) / cell(o, "intervals", "Cpm", 1) == Approx(1.23435 / 1.4299).epsilon(1e-4));
    CHECK(cell(o, "intervals", "Cpm", 3) / cell(o, "intervals", "Cpm", 1) == Approx(1.6251 / 1.4299).epsilon(1e-4));
    CHECK(cell(o, "intervals", "Cp", 2) / cell(o, "intervals", "Cp", 1) == Approx(1.4116 / 1.63982).epsilon(1e-4));
    CHECK(cell(o, "specifications", "USL", 3) == Approx(4.24628).epsilon(1e-5));
    CHECK(cell(o, "specifications", "Nominal", 3) == Approx(-0.43).epsilon(0.02));
    CHECK(cell(o, "specifications", "LSL", 3) == Approx(-5.115).epsilon(1e-4));
    CHECK(cell(o, "specifications", "USL", 5) == Approx(10.87).epsilon(1e-3));
    // scipy norm.sf(4.24628) + norm.sf(5.115) = 11.0243e-6; the printed 11.032 is not that sum.
    CHECK(cell(o, "specifications", "Total", 5) == Approx(11.0243).epsilon(1e-4));
    CHECK(cell(o, "indices", "CR/PR (%)", 2) == Approx(64.0938).epsilon(1e-5));
    CHECK(cell(o, "indices", "CM/PM", 2) == Approx(1.17016).epsilon(1e-5));
    CHECK(cell(o, "indices", "Zmin", 2) == Approx(4.24628).epsilon(1e-5));
    CHECK(cell(o, "indices", "Cpk/Ppk (upper)", 2) == Approx(1.41543).epsilon(1e-5));
    CHECK(cell(o, "indices", "Cpk/Ppk (lower)", 2) == Approx(1.705).epsilon(1e-4));
    CHECK(cell(o, "indices", "K", 2) == Approx(0.0928).epsilon(1e-4));
    CHECK(cell(o, "indices", "Sigma Quality Level", 2) == Approx(5.7430625).epsilon(1e-6));

    // Lower bounds are one-sided: chi-square quantile at 5% instead of 2.5% (scipy .8820 of the estimate).
    auto lower = spec;
    lower["ConfidenceLimits"] = "LowerBound";
    const auto b = ok("CAPABILITY1", s, {{"Data", "X"}}, lower);
    CHECK(cell(b, "intervals", "Pp", 2) / 1.56021 == Approx(std::sqrt(77.0463 / 99.0)).epsilon(1e-4));
    CHECK(std::isnan(cell(b, "intervals", "Pp", 3)));

    // Laplace fit of the specification: 99.73% limits 208.5 to 301.5, DPM 2088.47, Ppk .981, SQL 4.36.
    std::vector<double> y;
    for (int i = 0; i < 100; ++i) y.push_back(255.0 + (i % 2 ? 1.0 : -1.0) * 46.5 / std::log(1.0 / 0.0026998));
    auto laplace = spec;
    laplace["Distribution"] = "Laplace";
    laplace["ConfidenceLimits"] = "None";
    const auto l = ok("CAPABILITY1", Sheet({{"X", y}}), {{"Data", "X"}}, laplace);
    CHECK(l.scalars.at("dpmo") == Approx(2088.47).epsilon(3e-3));
    CHECK(l.scalars.at("ppk") == Approx(0.981).epsilon(1e-3));
    CHECK(cell(l, "indices", "Sigma Quality Level", 2) == Approx(4.36).epsilon(2e-3));
    CHECK_FALSE(l.scalars.contains("cpk"));
}

namespace {
const std::vector<double> kSkewed = {3.32, 8.15, 9.55, 1.4, 3.61, 17.13, 2.34, 3.34, 18.28, 9.85, 6.5, 8.31, 10.48, 5.33, 3.47, 12.76, 10.6, 8.32, 13.41, 8.81,
                                     21.48, 4.41, 8.88, 7.94, 6.3, 9.41, 4.81, 13.08, 14.78, 3.33, 7.73, 5.35, 2.57, 15.74, 7.26, 3.61, 10.64, 4.38, 15.95, 4.58,
                                     1.52, 4.36, 6.21, 7.76, 16.14, 11.04, 6.13, 1.04, 3.79, 26.14, 7.64, 10.93, 2.02, 1.54, 14.16, 9.35, 5.75, 5.86, 2.68, 3.97};
}

TEST_CASE("Capability of non-normal distributions agrees with SciPy", "[proc_spc][capability]") {
    const Sheet s({{"X", kSkewed}});
    struct Expected { const char* name; double pp_z, ppk_z, dpm, pp_q, ppk_q; };
    const std::vector<Expected> all = {
        {"Weibull", 0.8732138964, 0.7871439935, 11104.22408, 0.9505808434, 0.9504276683},
        {"Gamma", 0.8827799751, 0.8633241191, 8196.887055, 0.8406605082, 0.8064632611},
        {"Lognormal", 0.9395373919, 0.6857453159, 20003.57235, 0.5079680492, 0.4449102084},
        {"LargestExtremeValue", 0.7961529914, 0.6813294506, 23616.03638, 0.8381568805, 0.7648377837},
        {"Logistic", 0.7564018116, 0.4658941047, 81946.88452, 0.7194235601, 0.3674386098},
        {"Laplace", 0.6780582459, 0.446290455, 93478.00956, 0.5724609523, 0.2893529904}};
    for (const auto& e : all) {
        INFO(e.name);
        nlohmann::json opt = {{"LSL", 0.5}, {"USL", 28}, {"Distribution", e.name}, {"ConfidenceLimits", "None"}};
        const auto z = ok("CAPABILITY1", s, {{"Data", "X"}}, opt);
        CHECK(z.scalars.at("pp") == Approx(e.pp_z).epsilon(1e-5));
        CHECK(z.scalars.at("ppk") == Approx(e.ppk_z).epsilon(1e-5));
        CHECK(z.scalars.at("dpmo") == Approx(e.dpm).epsilon(1e-4));
        opt["NonNormalIndices"] = "Percentiles";
        const auto q = ok("CAPABILITY1", s, {{"Data", "X"}}, opt);
        CHECK(q.scalars.at("pp") == Approx(e.pp_q).epsilon(1e-5));
        CHECK(q.scalars.at("ppk") == Approx(e.ppk_q).epsilon(1e-5));
    }
    // scipy.stats.boxcox
    const auto bc = ok("CAPABILITY1", s, {{"Data", "X"}}, {{"LSL", 0.5}, {"USL", 28}, {"DataTransformation", "BoxCox"}});
    CHECK(bc.scalars.at("power") == Approx(0.25578016).margin(1e-5));
    CHECK(bc.scalars.at("pp") == Approx(0.8641343270).epsilon(1e-5));
    CHECK(bc.scalars.at("ppk") == Approx(0.8118820331).epsilon(1e-5));
    CHECK(contains(error_of("CAPABILITY1", s, {{"Data", "X"}}, {{"LSL", 0}, {"USL", 28}, {"DataTransformation", "Logarithm"}}), "threshold"));
    CHECK(contains(error_of("CAPABILITY1", Sheet({{"X", {-1, 2, 3, 4}}}), {{"Data", "X"}}, {{"USL", 28}, {"Distribution", "Weibull"}}), "positive"));
}

TEST_CASE("Bootstrap limits of capability indices", "[proc_spc][capability]") {
    const Sheet s({{"X", kSkewed}});
    const Inputs in = {{"Data", "X"}};
    // numpy, 20000 resamples with a separate Weibull maximum likelihood fit of each:
    // Pp .7544 to 1.1017, Ppk .6918 to .9196, DPM 3241 to 25633.
    nlohmann::json opt = {{"LSL", 0.5}, {"USL", 28}, {"Distribution", "Weibull"}, {"BootstrapSamples", 4000}};
    const auto w = ok("CAPABILITY1", s, in, opt);
    CHECK(w.scalars.at("pp_lower") == Approx(0.754414).epsilon(0.02));
    CHECK(w.scalars.at("pp_upper") == Approx(1.101685).epsilon(0.02));
    CHECK(w.scalars.at("ppk_lower") == Approx(0.691763).epsilon(0.02));
    CHECK(w.scalars.at("ppk_upper") == Approx(0.919649).epsilon(0.02));
    CHECK(w.scalars.at("dpm_lower") == Approx(3240.5).epsilon(0.08));
    CHECK(w.scalars.at("dpm_upper") == Approx(25633.1).epsilon(0.05));
    // Seeded: the same limits again, others with another seed.
    CHECK(ok("CAPABILITY1", s, in, opt).scalars == w.scalars);
    auto other = opt;
    other["Seed"] = 7;
    CHECK(ok("CAPABILITY1", s, in, other).scalars.at("ppk_lower") != w.scalars.at("ppk_lower"));
    // One-sided: the 5% point, .7064; for DPM the 95% point, 22533.
    other = opt;
    other["ConfidenceLimits"] = "LowerBound";
    const auto lb = ok("CAPABILITY1", s, in, other);
    CHECK(lb.scalars.at("ppk_lower") == Approx(0.706398).epsilon(0.02));
    CHECK(lb.scalars.at("dpm_upper") == Approx(22533.0).epsilon(0.05));
    CHECK_FALSE(lb.scalars.contains("ppk_upper"));

    // Normal indices: Pp .7154 to 1.1254, Ppk .4072 to .5868 (numpy).
    const auto n = ok("CAPABILITY1", s, in, {{"LSL", 0.5}, {"USL", 28}, {"IntervalMethod", "Bootstrap"}, {"BootstrapSamples", 4000}});
    CHECK(n.scalars.at("pp_lower") == Approx(0.715412).epsilon(0.02));
    CHECK(n.scalars.at("pp_upper") == Approx(1.125438).epsilon(0.02));
    CHECK(n.scalars.at("ppk_lower") == Approx(0.407167).epsilon(0.02));
    CHECK(n.scalars.at("ppk_upper") == Approx(0.586764).epsilon(0.02));
    CHECK(n.scalars.at("cp_lower") < n.scalars.at("cp"));
    CHECK(n.scalars.at("cp_upper") > n.scalars.at("cp"));

    // The formulas are not offered for a non-normal fit.
    opt["IntervalMethod"] = "Formula";
    const auto f = ok("CAPABILITY1", s, in, opt);
    CHECK(table(f, "intervals").rows.empty());
    CHECK(contains(table(f, "intervals").summary_text, "Not available"));

    // Subgroups are resampled as a whole: with all variation between them, the limits must be wide.
    std::vector<double> between;
    for (size_t g = 0; g < 30; ++g) {
        for (int j = 0; j < 5; ++j) between.push_back(kSkewed[g] + 0.001 * j);
    }
    const Sheet sub({{"X", between}});
    nlohmann::json so = {{"LSL", -30}, {"USL", 50}, {"IntervalMethod", "Bootstrap"}};
    const auto grouped = ok("CAPABILITY2", sub, in, so);
    const auto single = ok("CAPABILITY1", sub, in, so);
    const auto width = [](const ProcedureOutput& o) { return o.scalars.at("pp_upper") - o.scalars.at("pp_lower"); };
    CHECK(width(grouped) > 1.8 * width(single));  // sqrt(5) = 2.24
}

TEST_CASE("Bootstrap runs stop when cancelled", "[proc_spc][capability]") {
    // Cancelled from inside the resampling, once a tenth of it is done.
    const auto cancelled_run = [](const std::string& id, const Sheet& sheet, Inputs in, nlohmann::json options) {
        st::core::JobContext job;
        double last = 0.0;
        job.set_progress_callback([&](double fraction, std::string_view) {
            last = fraction;
            if (fraction >= 0.1) job.request_cancel();
        });
        const auto res = run(id, sheet, std::move(in), std::move(options), &job);
        INFO(id);
        REQUIRE_FALSE(res.has_value());
        CHECK(res.error().code == st::core::ErrorCode::Cancelled);
        CHECK(last >= 0.1);
        CHECK(last < 0.12);
    };
    const Sheet s({{"X", kSkewed}, {"Y", {kSkewed.rbegin(), kSkewed.rend()}}});
    cancelled_run("CAPABILITY1", s, {{"Data", "X"}}, {{"USL", 28}, {"Distribution", "Weibull"}, {"BootstrapSamples", 2000}});
    cancelled_run("CAPABILITY2", s, {{"Data", "X"}}, {{"USL", 28}, {"IntervalMethod", "Bootstrap"}, {"BootstrapSamples", 2000}});
    cancelled_run("CAPABILITYMVNEW", s, {{"Variables", "X,Y"}}, {{"USLList", "28,28"}, {"BootstrapLimits", "TwoSided"}});
}

TEST_CASE("Short-term sigma estimators", "[proc_spc][capability]") {
    // numpy on the 120 concentrations: mean SSD .291475527, median MR .314507425;
    // c4'(120) = .9968712683 by scipy quadrature; s / c4(120) = .422914122.
    const Sheet s({{"C", first(120)}});
    const Inputs in = {{"Data", "C"}};
    const auto within = [&](nlohmann::json opt, const char* key = "sigma_within") {
        opt["USL"] = 18.5;
        return ok("CAPABILITY1", s, in, opt).scalars.at(key);
    };
    CHECK(within({{"ShortTermSigma", "MeanSSD"}}) == Approx(0.29147552761).epsilon(1e-8));
    CHECK(within({{"ShortTermSigma", "MedianMR"}}) == Approx(0.31450742475).epsilon(1e-8));
    CHECK(0.29147552761 / within({{"ShortTermSigma", "MeanSSD"}, {"BiasCorrection", "ShortTerm"}}) == Approx(0.9968712683).epsilon(1e-9));
    CHECK(within({{"BiasCorrection", "All"}}, "sigma_overall") == Approx(0.42291412189).epsilon(1e-6));
    // Two values: Q = chi-square(1), so c4' = sqrt(2/pi). Three values give moving ranges 1 and 2 here.
    const auto tiny = ok("CAPABILITY1", Sheet({{"C", {1, 2, 4}}}), in,
                         {{"USL", 9}, {"ShortTermSigma", "MeanSSD"}, {"BiasCorrection", "ShortTerm"}});
    CHECK(tiny.scalars.at("sigma_within") == Approx(std::sqrt(5.0 / 4.0) / 0.8706).epsilon(2e-3));  // simulated c4'(3)

    // Subgroups of 2, 6, 3 and 4 values: weights of eq. 21, 23 and 24-25 (numpy).
    const Sheet u({{"X", {9.1, 10.4, 10.2, 9.7, 11.3, 10.0, 9.2, 10.9, 8.8, 9.9, 10.6, 10.1, 11.7, 9.8, 10.3}},
                   {"G", {1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4}}});
    const auto sub = [&](nlohmann::json opt) {
        opt["USL"] = 14;
        return ok("CAPABILITY2", u, {{"Data", "X"}, {"Subgroup", "G"}}, opt).scalars.at("sigma_within");
    };
    CHECK(sub({}) == Approx(0.9264323894).epsilon(1e-8));
    CHECK(sub({{"WithinMethod", "Sbar"}, {"BiasCorrection", "None"}}) == Approx(0.8378416506).epsilon(1e-8));
    CHECK(sub({{"WithinMethod", "Sbar"}}) == Approx(0.9066464274).epsilon(1e-6));
}

TEST_CASE("Multivariate capability: bootstrap limits", "[proc_spc][capability]") {
    const Sheet s({{"a", {9.058, 9.771, 9.565, 8.661, 12.242, 9.838, 9.291, 9.079, 10.078, 10.38,
                          11.285, 9.894, 10.341, 10.878, 10.686, 9.256, 10.979, 10.603, 9.232, 8.082}},
                   {"b", {23.672, 20.767, 19.452, 17.307, 17.68, 20.43, 19.842, 18.685, 20.743, 21.383,
                          19.507, 20.92, 19.565, 22.748, 19.324, 18.883, 21.014, 19.897, 15.77, 19.251}}});
    nlohmann::json opt = {{"LSLList", "3,16"}, {"USLList", "11,24"}, {"BootstrapLimits", "TwoSided"}, {"BootstrapSamples", 5000}};
    // numpy, 60000 resamples with Gauss-Legendre integration: DPM 51282 to 306901, 95% bound 283433.
    const auto o = ok("CAPABILITYMVNEW", s, {{"Variables", "a,b"}}, opt);
    CHECK(o.scalars.at("dpm") == Approx(169001.036).epsilon(1e-4));
    CHECK(o.scalars.at("dpm_lower") == Approx(51282.0).epsilon(0.08));
    CHECK(o.scalars.at("dpm_upper") == Approx(306901.0).epsilon(0.03));
    CHECK(o.scalars.at("mcpk_lower") == Approx(0.168218).epsilon(0.05));
    CHECK(o.scalars.at("mcpk_upper") == Approx(0.544183).epsilon(0.03));
    opt["BootstrapLimits"] = "LowerBound";
    opt["BootstrapSamples"] = 1000;
    const auto b = ok("CAPABILITYMVNEW", s, {{"Variables", "a,b"}}, opt);
    CHECK(b.scalars.at("dpm_upper") == Approx(283433.0).epsilon(0.03));
    CHECK_FALSE(b.scalars.contains("mcpk_upper"));
    CHECK(ok("CAPABILITYMVNEW", s, {{"Variables", "a,b"}}, {{"USLList", "11,24"}}).find_table("intervals") == nullptr);
}

// ---------------------------------------------------------------------------- second pass

TEST_CASE("Further distributions agree with SciPy", "[proc_spc][capability]") {
    // scipy.stats: fits by direct maximization of logpdf (closed forms for Exponential, Pareto and
    // InverseGaussian), tails with cdf/sf/ppf/isf. A lower limit of .5 is below every Pareto value.
    struct Expected {
        const char* name;
        std::vector<double> params;
        double pp_z, ppk_z, dpm, low, median, high, pp_q, ppk_q;
    };
    const std::vector<Expected> all = {
        {"Cauchy", {6.629689412, 2.968280346}, 0.4618834454, 0.3548397244, 187478.1229, -693.2952625, 6.629689412, 706.5546413, 0.01964496331, 0.008757638081},
        {"Exponential", {1.0 / 8.087}, 0.5693962425, 0.5183835799, 91311.17014, 0.01092400018, 5.605481249, 53.43668195, 0.5147329875, 0.4681989668},
        {"Loglogistic", {std::log(6.685908804), 1.0 / 2.430599691}, 0.7982353487, 0.6276454561, 31682.12222, 0.4413133575, 6.685908804, 101.2916917, 0.2726811784, 0.2252937458},
        {"Pareto", {0.5482513176, 1.04}, -1.0, 0.3254957611, 164411.5234, 1.042565565, 3.68219123, 178365.1188, 0.0001541790285, 0.0001363400589},
        {"BirnbaumSaunders", {0.7566114672, 6.262564367}, 1.078949532, 0.7232010002, 15026.85045, 0.8934415203, 6.262564367, 43.89734702, 0.6394768029, 0.5775889776},
        {"InverseGaussian", {8.087, 12.35858683}, 1.102033326, 0.6935759673, 18732.33804, 0.9531135702, 6.14187343, 49.07341968, 0.5714843114, 0.5091390476},
        {"SmallestExtremeValue", {10.95157587, 6.455313741}, 0.9520866156, 0.305504488, 179699.6338, -31.69901055, 8.585619973, 23.14075493, 0.5014609337, 0.2007122783},
        {"ExponentialPower", {7.6609547, 6.211304111, 1.52818196}, 0.7902220561, 0.4637288557, 82488.27497, -10.10360178, 7.6609547, 25.42551118, 0.7740131319, 0.4031034891}};
    const Sheet s({{"X", kSkewed}});
    for (const auto& e : all) {
        INFO(e.name);
        nlohmann::json opt = {{"LSL", 0.5}, {"USL", 28}, {"Distribution", e.name}, {"ConfidenceLimits", "None"}};
        const auto z = ok("CAPABILITY1", s, {{"Data", "X"}}, opt);
        // The table shows six digits of each parameter.
        const auto& rows = table(z, "summary").rows;
        const auto fitted = std::find_if(rows.begin(), rows.end(), [](const auto& r) { return std::get<std::string>(r[0]) == "Fitted Parameters"; });
        REQUIRE(fitted != rows.end());
        std::string text = std::get<std::string>((*fitted)[1]);
        for (double p : e.params) {
            const size_t at = text.find('=');
            REQUIRE(at != std::string::npos);
            CHECK(std::stod(text.substr(at + 1)) == Approx(p).epsilon(1e-5));
            text = text.substr(at + 1);
        }
        if (e.pp_z > 0.0) CHECK(z.scalars.at("pp") == Approx(e.pp_z).epsilon(1e-5));
        else CHECK_FALSE(z.scalars.contains("pp"));
        CHECK(z.scalars.at("ppk") == Approx(e.ppk_z).epsilon(1e-5));
        CHECK(z.scalars.at("dpmo") == Approx(e.dpm).epsilon(1e-5));
        CHECK(cell(z, "summary", "Median (fitted)", 1) == Approx(e.median).epsilon(1e-5));
        CHECK(cell(z, "summary", "Equivalent 6 Sigma Limits: Lower", 1) == Approx(e.low).epsilon(1e-5));
        CHECK(cell(z, "summary", "Equivalent 6 Sigma Limits: Upper", 1) == Approx(e.high).epsilon(1e-5));
        opt["NonNormalIndices"] = "Percentiles";
        const auto q = ok("CAPABILITY1", s, {{"Data", "X"}}, opt);
        CHECK(q.scalars.at("pp") == Approx(e.pp_q).epsilon(1e-5));
        CHECK(q.scalars.at("ppk") == Approx(e.ppk_q).epsilon(1e-5));
    }
}

TEST_CASE("Comparison of alternative distributions and estimated thresholds", "[proc_spc][capability]") {
    // scipy as above; chi-squared with 11 equiprobable classes. Columns: log likelihood, chi-squared, D, V, W^2, U^2, A^2.
    const std::vector<std::pair<std::string, std::vector<double>>> all = {
        {"Weibull (3-parameter)", {-174.4078767, 4.1666667, 0.059456972, 0.10065562, 0.019409005, 0.01864143, 0.13962954}},
        {"Gamma (3-parameter)", {-174.8832482, 3.8, 0.070843533, 0.10781664, 0.026964338, 0.023604093, 0.17614299}},
        {"Weibull", {-176.0332494, 5.2666667, 0.052661796, 0.097635001, 0.02759066, 0.024555291, 0.19692371}},
        {"Lognormal (3-parameter)", {-176.1035808, 4.5333333, 0.07340631, 0.11818162, 0.034708798, 0.033551577, 0.21690007}},
        {"Loglogistic (3-parameter)", {-177.51316, 5.2666667, 0.076042175, 0.13179571, 0.04636515, 0.04636515, 0.32103186}},
        {"Loglogistic", {-177.5976069, 8.9333333, 0.08035502, 0.13095911, 0.049370092, 0.049370092, 0.36954957}},
        {"BirnbaumSaunders", {-176.5559916, 9.6666667, 0.10379939, 0.14824371, 0.089748243, 0.057865639, 0.50804793}},
        {"InverseGaussian", {-177.3939351, 6.7333333, 0.11417937, 0.16201309, 0.11882377, 0.074973281, 0.6751725}},
        {"ExponentialPower", {-184.1641547, 17.366667, 0.097040976, 0.18103421, 0.11345887, 0.11034677, 0.95196174}},
        {"Normal", {-184.683189, 23.233333, 0.10105041, 0.19283039, 0.19456233, 0.15126939, 1.2458069}},
        {"Cauchy", {-191.821211, 18.833333, 0.15538635, 0.20344519, 0.22671363, 0.12073497, 1.7323546}},
        {"SmallestExtremeValue", {-198.5195, 35.7, 0.1937542, 0.35659463, 0.54282738, 0.52225618, 3.2978913}},
        {"Exponential", {-185.41547, 14.066667, 0.20337166, 0.2743452, 0.5903309, 0.34245828, 3.4270104}}};
    const Sheet s({{"X", kSkewed}});
    const Inputs in = {{"Data", "X"}};
    const auto o = ok("CAPABILITY1", s, in, {{"USL", 28}, {"CompareDistributions", true}, {"CompareSet", "All"}});
    for (const auto& [name, v] : all) {
        INFO(name);
        for (size_t i = 0; i < v.size(); ++i) {
            INFO("column " << i + 2);
            // Normal: likelihood at the maximum, -n/2 (ln(2 pi s^2 (n-1)/n) + 1).
            CHECK(cell(o, "comparison", name, i + 2) == Approx(v[i]).epsilon(i == 1 ? 1e-6 : 2e-5));
        }
    }
    // Sorted by A^2; the three distributions whose estimated threshold is a data value (probability 0) come last.
    const auto& rows = table(o, "comparison").rows;
    CHECK(rows.size() == 30);  // 23 distributions and 8 with a threshold; the generalized logistic cannot be identified
    for (size_t i = 0; i + 4 < rows.size(); ++i) CHECK(num(rows[i][8]) <= num(rows[i + 1][8]));
    for (size_t i = 27; i < rows.size(); ++i) CHECK(std::isnan(num(rows[i][8])));
    CHECK(std::get<std::string>(rows[0][0]) == "Johnson");  // A^2 = .126328 for scipy johnsonsb with the fitted parameters
    CHECK(std::get<std::string>(rows[1][0]) == "Weibull (3-parameter)");
    const auto by_likelihood = ok("CAPABILITY1", s, in, {{"USL", 28}, {"CompareDistributions", true}, {"CompareSort", "Likelihood"}});
    // scipy: Gamma -175.426187, Weibull -176.033249, BirnbaumSaunders -176.555992, Lognormal -176.721645
    const std::vector<std::pair<const char*, double>> best = {{"Gamma", -175.426187}, {"Weibull", -176.033249}, {"BirnbaumSaunders", -176.555992}, {"Lognormal", -176.721645}};
    for (size_t i = 0; i < best.size(); ++i) {
        CHECK(std::get<std::string>(table(by_likelihood, "comparison").rows[i][0]) == best[i].first);
        CHECK(num(table(by_likelihood, "comparison").rows[i][2]) == Approx(best[i].second).epsilon(1e-7));
    }
    CHECK(table(by_likelihood, "comparison").rows.size() == 14);
    CHECK(ok("CAPABILITY1", s, in, {{"USL", 28}}).find_table("comparison") == nullptr);

    // Estimated thresholds
    const std::vector<std::tuple<const char*, double, double, double>> thresholds = {
        {"Weibull", 0.9373498395, 0.8634086466, 4795.647905}, {"Gamma", 0.8002251525, 0.8048587189, 7876.76465},
        {"Lognormal", -1.329493476, 0.7623979748, 15290.08732}, {"Loglogistic", -0.5586253286, 0.6535271938, 30438.45235},
        {"Exponential", 1.04, 0.6726242091, 21802.26424}};
    for (const auto& [name, threshold, ppk, dpm] : thresholds) {
        INFO(name);
        const auto t = ok("CAPABILITY1", s, in, {{"LSL", 0.5}, {"USL", 28}, {"Distribution", name}, {"EstimateThreshold", true}, {"ConfidenceLimits", "None"}});
        CHECK(t.scalars.at("threshold") == Approx(threshold).margin(2e-4));
        CHECK(t.scalars.at("ppk") == Approx(ppk).epsilon(1e-4));
        CHECK(t.scalars.at("dpmo") == Approx(dpm).epsilon(1e-3));
    }
    // A sample skewed to the left has no lognormal threshold: the likelihood improves without end.
    std::vector<double> mirrored;
    for (double v : kSkewed) mirrored.push_back(30.0 - v);
    CHECK(contains(error_of("CAPABILITY1", Sheet({{"X", mirrored}}), in, {{"USL", 40}, {"Distribution", "Lognormal"}, {"EstimateThreshold", true}}), "no maximum"));
    // Symmetric data: the gamma likelihood rises towards that of the normal distribution as the threshold goes to
    // -infinity, so rounding noise there is not an estimate.
    CHECK(contains(error_of("CAPABILITY1", Sheet({{"X", {1, 3, 2, 5, 4}}}), in, {{"USL", 20}, {"Distribution", "Gamma"}, {"EstimateThreshold", true}}), "no maximum"));
    CHECK(contains(error_of("CAPABILITY1", s, in, {{"USL", 28}, {"EstimateThreshold", true}}), "threshold"));
}

TEST_CASE("Fixed distribution parameters and the 1.5 sigma shift", "[proc_spc][capability]") {
    const Sheet s({{"X", kSkewed}});
    const Inputs in = {{"Data", "X"}};
    // Normal with mean 8 and sigma 5: by hand and scipy.
    const auto n = ok("CAPABILITY1", s, in, {{"LSL", 0.5}, {"USL", 28}, {"DistributionParameters", "8, 5"}});
    CHECK(n.scalars.at("pp") == Approx(27.5 / 30.0));
    CHECK(n.scalars.at("ppk") == Approx(0.5));
    CHECK(n.scalars.at("dpmo") == Approx(66838.87251).epsilon(1e-6));
    CHECK(n.scalars.at("cpk") == Approx(0.46382872).epsilon(1e-3));
    CHECK(n.scalars.at("cpk_lower") == Approx(0.38029285).epsilon(1e-3));
    CHECK(n.scalars.at("cpk_upper") == Approx(0.54720397).epsilon(1e-3));
    CHECK_FALSE(n.scalars.contains("ppk_lower"));
    const auto w = ok("CAPABILITY1", s, in, {{"LSL", 0.5}, {"USL", 28}, {"Distribution", "Weibull"}, {"DistributionParameters", "1.6; 9"}});
    CHECK(w.scalars.at("pp") == Approx(0.865372641).epsilon(1e-7));
    CHECK(w.scalars.at("ppk") == Approx(0.7784868118).epsilon(1e-7));
    CHECK_FALSE(w.scalars.contains("ppk_lower"));
    CHECK(contains(error_of("CAPABILITY1", s, in, {{"USL", 28}, {"DistributionParameters", "8"}}), "2 values"));
    CHECK(contains(error_of("CAPABILITY1", s, in, {{"USL", 28}, {"DistributionParameters", "8, -5"}}), "greater than 0"));
    CHECK(contains(error_of("CAPABILITY1", s, in, {{"USL", 28}, {"DistributionParameters", "8, x"}}), "not a number"));

    const auto with = ok("CAPABILITY1", s, in, {{"USL", 28}}), without = ok("CAPABILITY1", s, in, {{"USL", 28}, {"SigmaShift", false}});
    CHECK(cell(with, "indices", "Sigma Quality Level", 2) - cell(without, "indices", "Sigma Quality Level", 2) == Approx(1.5));
    CHECK(cell(without, "summary", "Sigma Level (Z)", 1) == Approx(without.scalars.at("z_bench")));
}

TEST_CASE("Tolerance limits, probability plot and tolerance chart", "[proc_spc][capability]") {
    // Specification: n = 100, mean 254.64, sigma 10.6823: K = 4.43436, limits 207.271 and 302.009;
    // distribution-free with depth 1: 95.3433% of the population (scipy beta.ppf: 95.3440%).
    std::vector<double> x;
    for (int i = 0; i < 100; ++i) x.push_back(254.64 + (i % 2 ? 1.0 : -1.0) * 10.6823 * std::sqrt(0.99));
    const auto o = ok("CAPABILITY1", Sheet({{"X", x}}), {{"Data", "X"}}, {{"USL", 300}, {"TolerancePopulation", 99.99}});
    CHECK(cell(o, "tolerance", "Normal", 5) == Approx(4.43436).epsilon(3e-6));
    CHECK(cell(o, "tolerance", "Normal", 3) == Approx(207.271).epsilon(5e-6));
    CHECK(cell(o, "tolerance", "Normal", 4) == Approx(302.009).epsilon(5e-6));
    CHECK(cell(o, "tolerance", "Distribution-free", 2) == Approx(95.34402).epsilon(1e-6));

    const Sheet s({{"X", kSkewed}});
    const Inputs in = {{"Data", "X"}};
    // scipy: K = 3.06893619 on the logarithms; beta.sf(.9, 55, 6) for depth 3.
    for (nlohmann::json opt : {nlohmann::json{{"Distribution", "Lognormal"}}, nlohmann::json{{"DataTransformation", "Logarithm"}}}) {
        const std::string row = opt.contains("Distribution") ? "Lognormal" : "Normal after transformation";
        opt.update({{"USL", 28}, {"ConfidenceLimits", "None"}, {"IntervalDepth", 3}, {"DistributionFreeInput", "Population"}, {"TolerancePopulation", 90}});
        const auto d = ok("CAPABILITY1", s, in, opt);
        CHECK(cell(d, "tolerance", "Distribution-free", 1) == Approx(56.28341293).epsilon(1e-7));
        CHECK(cell(d, "tolerance", "Distribution-free", 3) == 1.52);
        CHECK(cell(d, "tolerance", "Distribution-free", 4) == 18.28);
        opt["TolerancePopulation"] = 99;
        const auto l = ok("CAPABILITY1", s, in, opt);
        CHECK(cell(l, "tolerance", row, 3) == Approx(0.70700652).epsilon(1e-6));
        CHECK(cell(l, "tolerance", row, 4) == Approx(58.73987945).epsilon(1e-6));
    }

    const auto h = ok("CAPABILITY1", s, in, {{"USL", 28}, {"LSL", 0.5}, {"Target", 9}});
    const auto* plot = h.find_plot("probability_plot");
    REQUIRE(plot != nullptr);
    REQUIRE(plot->series.size() == 2);
    CHECK(plot->series[0].y.front() == 1.04);
    CHECK(plot->series[0].x.front() == Approx(8.087 + 5.299000321 * (-2.312559181)).epsilon(1e-7));  // scipy norm.ppf(.625 / 60.25)
    const auto v = ok("CAPABILITY1", s, in, {{"USL", 28}, {"PlotDirection", "Vertical"}, {"FittedLine", false}});
    CHECK(v.find_plot("probability_plot")->series.size() == 1);
    CHECK(v.find_plot("probability_plot")->series[0].x == plot->series[0].y);
    const auto* chart = h.find_plot("tolerance_chart");
    REQUIRE(chart != nullptr);
    CHECK(chart->series[0].y == kSkewed);
    CHECK(chart->ref_lines.size() == 3);
}

TEST_CASE("Capability indices from Pearson curves", "[proc_spc][capability]") {
    using st::proc::spc::pearson_quantiles;
    // R package PearsonDS 1.3.2, qpearson(c(.00135, .5, .99865), moments = c(0, 1, skewness, kurtosis + 3)).
    const std::vector<std::array<double, 5>> reference = {
        {0, 0, -2.999976993, 0.0, 2.999976993},                       // normal
        {0, -1, -1.965607358, 0.0, 1.965607358},                      // type II
        {0, 2, -3.828473050, 0.0, 3.828473050},                       // type VII
        {0.5, -0.8, -1.377356939, -0.169332526, 2.421904376},         // type I
        {1, 0.5, -1.226433409, -0.248064722, 3.584915531},            // type I
        {1.5, 1.2, -0.721110797, -0.519758461, 3.171809029},          // type I
        {3.5, 18, -0.559702969, -0.416851843, 7.242627578},           // type I
        {-2, 5.5, -5.489269263, 0.333770024, 0.919514296},            // type I, mirrored
        {1, 1.5, -1.767351894, -0.163969626, 4.340234934},            // type III
        {0.5, 0.375, -2.350194065, -0.083017614, 3.672154555},        // type III
        {1, 1.8, -1.924616246, -0.150570989, 4.468285079},            // type VI
        {2, 6.5, -1.081936931, -0.284807767, 5.692459018},            // type VI
        {3, 25, -1.243632610, -0.251177593, 6.762589564},             // type VI
        {1.2, 2.45, -1.695324473, -0.181100116, 4.709685698},         // type VI
        {1, 3, -2.427785599, -0.117795191, 4.777690433},              // type IV
        {-0.7, 2, -4.415647627, 0.083991175, 2.746788025},            // type IV
        {0.1, 0.5, -3.178756074, -0.014118414, 3.434630646},          // type IV
        // scipy invgamma with shape 12, whose moments lie on the type V line
        {1.405456737852613, 4.083333333333333, -1.7753889498, -0.1811350778, 5.1375005541}};
    for (const auto& r : reference) {
        INFO("skewness " << r[0] << ", kurtosis " << r[1]);
        const auto q = pearson_quantiles(r[0], r[1], {0.00135, 0.5, 0.99865});
        REQUIRE(q.has_value());
        for (size_t i = 0; i < 3; ++i) CHECK((*q)[i] == Approx(r[i + 2]).margin(2e-6));
    }
    CHECK_FALSE(pearson_quantiles(2.0, 1.9, {0.5}).has_value());  // kurtosis + 2 < skewness^2
    // Continuous across the borders between the types
    for (const double k : {1.5, 4.0833333}) {
        const double skew = k == 1.5 ? 1.0 : 1.405456737852613;
        const auto a = pearson_quantiles(skew, k - 1e-6, {0.00135, 0.99865}), b = pearson_quantiles(skew, k + 1e-6, {0.00135, 0.99865});
        for (size_t i = 0; i < 2; ++i) CHECK((*a)[i] == Approx((*b)[i]).margin(1e-5));
    }

    // PearsonDS with the bias-corrected moments of the data (scipy skew and kurtosis, bias=False): .772493, 6.928603, 30.386913
    const auto o = ok("CAPABILITY1", Sheet({{"X", kSkewed}}), {{"Data", "X"}}, {{"LSL", 0.5}, {"USL", 28}, {"PearsonIndices", true}});
    CHECK(cell(o, "pearson", "Skewness", 1) == Approx(1.122843687).epsilon(1e-9));
    CHECK(cell(o, "pearson", "Kurtosis", 1) == Approx(1.356578462).epsilon(1e-9));
    CHECK(cell(o, "pearson", "Percentile 50", 1) == Approx(6.928603218).epsilon(1e-7));
    CHECK(o.scalars.at("pp_q") == Approx(27.5 / (30.386912520 - 0.772492879)).epsilon(1e-7));
    CHECK(o.scalars.at("ppu_q") == Approx((28.0 - 6.928603218) / (30.386912520 - 6.928603218)).epsilon(1e-7));
    CHECK(o.scalars.at("ppl_q") == Approx((6.928603218 - 0.5) / (6.928603218 - 0.772492879)).epsilon(1e-7));
    CHECK(o.scalars.at("ppk_q") == o.scalars.at("ppu_q"));
    // Two-point data have the smallest kurtosis possible, below the range of the method.
    const auto two = ok("CAPABILITY1", Sheet({{"X", {1, 2, 1, 2, 1, 2, 1, 2, 1, 2}}}), {{"Data", "X"}}, {{"USL", 5}, {"PearsonIndices", true}});
    CHECK(contains(table(two, "pearson").summary_text, "Not available"));
}

TEST_CASE("ARIMACHART: separate, suppressed and warning limits", "[proc_spc][arima]") {
    const Sheet s({{"C", first(120)}});
    const Inputs in = {{"Data", "C"}};
    const nlohmann::json base = {{"OrderP", 2}, {"ChartType", "LongTerm"}};
    const auto with = [&](nlohmann::json extra) {
        extra.update(base);
        return ok("ARIMACHART", s, in, extra);
    };
    const auto o = with({});
    const double m = o.scalars.at("process_mean"), g = o.scalars.at("process_sigma"), a = o.scalars.at("sigma_residual");
    const auto sep = with({{"UpperMultiplier", 2}, {"LowerMultiplier", 2.5}, {"DispersionUpperMultiplier", 2}});
    CHECK(sep.scalars.at("ucl") == Approx(m + 2.0 * g));
    CHECK(sep.scalars.at("lcl") == Approx(m - 2.5 * g));
    CHECK(sep.scalars.at("dispersion_ucl") == Approx(a * (1.128 + 2.0 * 0.853)).epsilon(1e-3));
    int expected = 0;
    for (double v : first(120)) expected += v > m + 2.0 * g || v < m - 2.5 * g;
    CHECK(expected > 0);
    CHECK(sep.scalars.at("ooc_count") == expected);
    const auto one = with({{"LowerMultiplier", 0}, {"UpperMultiplier", 1}});
    CHECK_FALSE(one.scalars.contains("lcl"));
    int high = 0;
    for (double v : first(120)) high += v > m + g;
    CHECK(one.scalars.at("ooc_count") == high);
    CHECK(with({{"LowerMultiplier", 0}, {"UpperMultiplier", 0}, {"DispersionUpperMultiplier", 0}}).scalars.at("ooc_count") == 0.0);
    // Entering the common multiple for each side changes nothing.
    CHECK(with({{"LowerMultiplier", 3}, {"UpperMultiplier", 3}}).scalars == o.scalars);

    const auto w = with({{"OuterWarningLimits", 2}, {"InnerWarningLimits", 1}, {"MovingAverageOrder", 3}, {"EwmaLambda", 0.2},
                         {"ShowSpecLimits", true}, {"USL", 19}});
    const auto& plot = *w.find_plot("plot");
    std::map<std::string, const PlotSeries*> by_name;
    for (const auto& series : plot.series) by_name[series.name] = &series;
    REQUIRE(by_name.contains("Upper Outer Warning Limit (2 sigma)"));
    CHECK(by_name["Upper Outer Warning Limit (2 sigma)"]->y[5] == Approx(m + 2.0 * g));
    CHECK(by_name["Lower Inner Warning Limit (1 sigma)"]->y[5] == Approx(m - g));
    CHECK(by_name["Moving Average (3)"]->y[2] == Approx((17.0 + 16.6 + 16.3) / 3.0));
    CHECK(by_name["EWMA (0.2)"]->y[1] == Approx(0.2 * 16.6 + 0.8 * (0.2 * 17.0 + 0.8 * m)));
    CHECK(w.scalars.at("ucl") == o.scalars.at("ucl"));
    CHECK(contains(error_of("ARIMACHART", s, in, {{"UpperMultiplier", -1}}), "between 0 and 10"));
}

TEST_CASE("ARIMACHART: transformations and non-normal distributions", "[proc_spc][arima]") {
    // R arima(order = c(1,0,0), method = "ML") on log(x), sqrt(x), -1/x and the normal scores of a loglogistic
    // distribution (scipy fisk); process sigma = residual sigma (58 df) / sqrt(1 - phi^2).
    const Sheet s({{"X", kSkewed}});
    const Inputs in = {{"Data", "X"}};
    const auto check = [&](nlohmann::json opt, double phi, double mean, double sigma, double log_lik, double r2) {
        const auto o = ok("ARIMACHART", s, in, opt);
        INFO(opt.dump());
        CHECK(cell(o, "model", "AR(1)", 1) == Approx(phi).margin(1e-5));
        CHECK(cell(o, "model", "Mean", 1) == Approx(mean).epsilon(1e-5).margin(1e-6));
        CHECK(o.scalars.at("sigma_residual") == Approx(sigma).epsilon(1e-6));
        CHECK(o.scalars.at("log_likelihood") == Approx(log_lik).epsilon(1e-7));
        CHECK(o.saveable_columns.at(0).column.as_double(1) == Approx(r2).epsilon(1e-4));
    };
    check({{"DataTransformation", "Logarithm"}}, 0.0132779225, 1.86294446, 0.7262087, -64.9242832, 0.243876463);
    check({{"DataTransformation", "Power"}, {"Power", 0.5}}, -0.0574484937, 2.69768206, 0.917934308, -78.9831513, 0.106836796);
    check({{"DataTransformation", "Power"}, {"Power", -1}}, 0.0691994831, -0.204748576, 0.180829632, 18.4903316, 0.088723912);
    check({{"Distribution", "Loglogistic"}}, 0.00537737857, -0.0375647972, 1.00066307, -84.1590507, 0.343212741);

    // Long-term limits back in the original units: exp(mean -/+ 3 sigma), and the quantiles of the distribution.
    nlohmann::json opt = {{"DataTransformation", "Logarithm"}, {"ChartType", "LongTerm"}, {"USL", 28}};
    const auto l = ok("ARIMACHART", s, in, opt);
    CHECK(l.scalars.at("lcl") == Approx(0.72915153).epsilon(1e-5));
    CHECK(l.scalars.at("process_centre") == Approx(6.44267908).epsilon(1e-5));
    CHECK(l.scalars.at("ucl") == Approx(56.92659523).epsilon(1e-5));
    CHECK(l.find_plot("plot")->series[0].y == kSkewed);
    CHECK(cell(l, "capability", "Cpk/Ppk", 1) == Approx(0.674338073).epsilon(1e-5));
    const auto d = ok("ARIMACHART", s, in, {{"Distribution", "Loglogistic"}, {"ChartType", "LongTerm"}, {"USL", 28}});
    CHECK(d.scalars.at("lcl") == Approx(0.4181756082).epsilon(1e-4));
    CHECK(d.scalars.at("process_centre") == Approx(6.5230237315).epsilon(1e-5));
    CHECK(d.scalars.at("ucl") == Approx(96.561744356).epsilon(1e-4));
    CHECK(cell(d, "capability", "Cpk/Ppk", 1) == Approx(0.63973361).epsilon(1e-5));
    // "The log transformation could have been duplicated exactly by selecting the lognormal distribution."
    const auto ln = ok("ARIMACHART", s, in, {{"Distribution", "Lognormal"}, {"ChartType", "LongTerm"}, {"USL", 28}});
    CHECK(ln.scalars.at("ucl") == Approx(l.scalars.at("ucl")).epsilon(1e-6));
    CHECK(ln.scalars.at("lcl") == Approx(l.scalars.at("lcl")).epsilon(1e-6));

    // The same points signal on every scale, also for one-step limits.
    for (const char* type : {"OneStep", "Residuals"}) {
        const auto o = ok("ARIMACHART", s, in, {{"DataTransformation", "Logarithm"}, {"ChartType", type}, {"SigmaMultiplier", 1.5}, {"RunsRules", false}});
        CHECK(o.scalars.at("ooc_count") == ok("ARIMACHART", s, in, {{"DataTransformation", "Logarithm"}, {"SigmaMultiplier", 1.5}, {"RunsRules", false}}).scalars.at("ooc_count"));
    }
    // To standard: normal scores of the established distribution have mean 0 and sigma 1.
    const auto st = ok("ARIMACHART", s, in, {{"StudyType", "Standard"}, {"StandardAR", "0.5"}, {"Distribution", "Exponential"},
                                             {"DistributionParameters", "0.125"}, {"ChartType", "LongTerm"}});
    CHECK(st.scalars.at("ucl") == Approx(-8.0 * std::log(0.0013498980316301)).epsilon(1e-9));
    CHECK(st.scalars.at("lcl") == Approx(-8.0 * std::log1p(-0.0013498980316301)).epsilon(1e-7));
    CHECK(st.scalars.at("sigma_residual") == Approx(std::sqrt(0.75)));

    CHECK(contains(error_of("ARIMACHART", s, in, {{"Distribution", "Pareto"}}), "cannot be converted"));
    CHECK(contains(error_of("ARIMACHART", s, in, {{"Distribution", "Weibull"}, {"DataTransformation", "Logarithm"}}), "not both"));
    CHECK(contains(error_of("ARIMACHART", s, in, {{"DataTransformation", "Logarithm"}, {"LowerThreshold", 2}}), "threshold"));
    const Sheet stats({{"M", first(30)}, {"R", std::vector<double>(30, 0.2)}, {"N", std::vector<double>(30, 5.0)}});
    CHECK(contains(error_of("ARIMACHART", stats, {{"Data", "M"}, {"Ranges", "R"}, {"Sizes", "N"}}, {{"DataTransformation", "Logarithm"}}), "original observations"));
}

TEST_CASE("Multivariate capability: plots and tolerance limits", "[proc_spc][capability]") {
    // 56 rows generated with the means, standard deviations and correlation that the specification prints for
    // its grit data, so the limits that depend on those alone must agree with it.
    const Sheet s({{"Small", {6.18634, 4.59664, 10.43876, 4.82803, 6.42965, 8.26816, 4.81905, 6.88838, 7.12687, 6.02205, 7.90882, 6.55997, 3.01862, 11.11727, 1.12125, 7.90881, 8.53422, 6.24315, 5.23901, 2.70455, 6.32861, 3.66888, 4.20003, 5.06675, 0.74339, 8.41944, 6.09269, 5.91933, 11.95733, 4.94695, 7.39821, 5.21528, 7.40298, 1.64806, 8.85191, 9.67419, 3.72778, 5.48500, 3.35047, 6.62275, 4.95706, 8.04134, 3.68302, 3.29624, 8.66857, 9.45882, 6.09224, 5.10047, 4.53956, 3.89746, 1.54191, 6.74634, 7.39567, 6.52858, 10.62866, 8.24416}},
                   {"Large", {4.96266, 1.06695, 9.11295, 6.94634, 4.97133, 5.90186, 4.11053, 5.91627, 5.06073, 4.25022, 6.70816, 6.75093, 6.48069, 4.25911, 1.83473, 6.60082, 7.84189, 6.43760, 7.22722, 4.21654, 9.20592, 3.28462, 7.13251, 8.00615, 6.49870, 3.93721, 8.08331, 7.64614, 7.94340, 4.18281, 5.87578, 5.45905, 4.30359, 0.29423, 6.75299, 6.82258, 6.11752, 3.45214, 8.34891, 6.77831, 4.33267, 6.21396, 4.99814, 5.48153, 5.05777, 5.57336, 4.37006, 5.70466, 4.19748, 3.81222, 4.19393, 7.70152, 10.67734, 5.17411, 5.19854, 4.72914}}});
    const Inputs in = {{"Variables", "Small,Large"}};
    const auto o = ok("CAPABILITYMVNEW", s, in, {{"USLList", "10,10"}, {"NominalList", "5,5"}, {"ToleranceLimits", true}});
    // The printed DPM of 71823.5 does not follow from the printed moments and correlation: quadrature of the
    // bivariate normal density (scipy quad and multivariate_normal.cdf) gives 69994.4.
    CHECK(o.scalars.at("dpm") == Approx(69994.41).epsilon(1e-4));
    CHECK(o.scalars.at("mcpk") == Approx(0.49).margin(0.005));
    CHECK(cell(o, "correlation", "Small", 2) == Approx(0.3538).margin(5e-5));
    CHECK(o.scalars.at("t2_ucl") == Approx(10.81).margin(0.005));
    CHECK(cell(o, "tolerance", "Small", 2) == Approx(13.4717).epsilon(1e-5));
    CHECK(cell(o, "tolerance", "Large", 2) == Approx(11.3827).epsilon(1e-5));
    CHECK(std::isnan(cell(o, "tolerance", "Small", 1)));
    CHECK(o.scalars.at("tolerance_c") == Approx(12.9356).epsilon(0.01));  // simulated in both programs
    CHECK(table(o, "distances").rows.size() == 56);
    CHECK(num(table(o, "var_table").rows[1].back()) == 5.0);
    for (const char* key : {"capability_plot", "ellipse", "probability_plot", "t2_chart", "tolerance_region"}) {
        INFO(key);
        CHECK(o.find_plot(key) != nullptr);
    }
    // Every point of the ellipse has the squared distance chi2(.9973, 2) = 11.829 (scipy).
    const auto& ellipse = o.find_plot("ellipse")->series.at(1);
    const double r = cell(o, "correlation", "Small", 2);
    for (size_t i = 0; i < ellipse.x.size(); i += 17) {
        const double u = (ellipse.x[i] - 6.09820946) / 2.51154061, v = (ellipse.y[i] - 5.68213982) / 1.94170988;
        CHECK((u * u - 2.0 * r * u * v + v * v) / (1.0 - r * r) == Approx(-2.0 * std::log(0.0027)).epsilon(1e-5));
    }
    // Volume under the plotted density: nearly 1 within 3.5 sigma.
    const auto& surface = *o.find_plot("capability_plot");
    double volume = 0.0;
    for (const auto& row : surface.matrix) for (double v : row) volume += v * (7.0 * 2.51154061 / 40.0) * (7.0 * 1.94170988 / 40.0);
    CHECK(volume == Approx(1.0).margin(0.002));
    // The part outside the upper limits of 10 and 10 is shaded; there are no lower limits.
    CHECK(surface.region_x_upper == 10.0);
    CHECK(surface.region_y_upper == 10.0);
    CHECK_FALSE(surface.region_x_lower.has_value());
    CHECK_FALSE(surface.region_y_lower.has_value());
    CHECK(surface.x_min == Approx(6.09820946 - 3.5 * 2.51154061));
    CHECK(surface.y_max == Approx(5.68213982 + 3.5 * 1.94170988));
    const auto swapped = ok("CAPABILITYMVNEW", s, in, {{"USLList", "10,10"}, {"PlotVariables", "Large, Small"}, {"SigmaShift", false}});
    CHECK(swapped.find_plot("ellipse")->x_label == "Large");
    CHECK(swapped.find_plot("capability_plot")->x_max == Approx(5.68213982 + 3.5 * 1.94170988));
    CHECK(swapped.scalars.at("sql") == swapped.scalars.at("z"));
    CHECK(swapped.find_table("tolerance") == nullptr);
    CHECK(contains(error_of("CAPABILITYMVNEW", s, in, {{"USLList", "10,10"}, {"PlotVariables", "1,3"}}), "not one of"));
    CHECK(contains(error_of("CAPABILITYMVNEW", s, in, {{"USLList", "10,10"}, {"PlotVariables", "1,1"}}), "two different"));

    // scipy shapiro, chi-square and numpy distances for the 20 rows of the bootstrap test.
    const Sheet t({{"a", {9.058, 9.771, 9.565, 8.661, 12.242, 9.838, 9.291, 9.079, 10.078, 10.38,
                          11.285, 9.894, 10.341, 10.878, 10.686, 9.256, 10.979, 10.603, 9.232, 8.082}},
                   {"b", {23.672, 20.767, 19.452, 17.307, 17.68, 20.43, 19.842, 18.685, 20.743, 21.383,
                          19.507, 20.92, 19.565, 22.748, 19.324, 18.883, 21.014, 19.897, 15.77, 19.251}}});
    const auto n = ok("CAPABILITYMVNEW", t, {{"Variables", "a,b"}}, {{"USLList", "11,24"}, {"ChartAlpha", 20}});
    CHECK(cell(n, "normality", "Shapiro-Wilk W - a", 1) == Approx(0.98628729).epsilon(1e-5));
    CHECK(cell(n, "normality", "Shapiro-Wilk W - b", 2) == Approx(0.83099646).epsilon(1e-3));
    CHECK(cell(n, "normality", "Royston's H", 1) == Approx(0.04576549).epsilon(5e-3));
    CHECK(cell(n, "normality", "Royston's H", 2) == Approx(0.97738055).epsilon(1e-3));
    CHECK(n.find_plot("t2_chart")->series[0].y[0] == Approx(5.98920519).epsilon(1e-8));
    CHECK(n.scalars.at("t2_ucl") == Approx(3.11361700943).epsilon(1e-8));
    CHECK(n.scalars.at("t2_beyond") == 6.0);
}

// ----------------------------------------------------------------------------- third pass

namespace {
// 40 values with heavy tails: quantiles of 50 + 3 t(5), the last six moved up by 1.5
const std::vector<double> kHeavy = {40.51, 43.273, 44.477, 45.261, 45.849, 46.324, 46.727, 47.079, 47.395, 47.684, 47.951, 48.202, 48.439, 48.665, 48.883, 49.095, 49.301, 49.503, 49.703, 49.901, 50.099, 50.297, 50.497, 50.699, 50.905, 51.117, 51.335, 51.561, 51.798, 52.049, 52.316, 52.605, 52.921, 53.273, 55.176, 55.651, 56.239, 57.023, 58.227, 60.99};

std::vector<double> mirrored_skewed() {
    std::vector<double> v;
    for (double x : kSkewed) v.push_back(30.0 - x);
    return v;
}

std::vector<double> fitted_parameters(const ProcedureOutput& o) {
    std::vector<double> out;
    for (const auto& row : table(o, "summary").rows) {
        if (std::get<std::string>(row[0]) != "Fitted Parameters") continue;
        std::string text = std::get<std::string>(row[1]);
        for (size_t at = text.find('='); at != std::string::npos; at = text.find('=')) {
            text = text.substr(at + 1);
            if (text[0] != 'S') out.push_back(std::stod(text));
        }
    }
    return out;
}
}  // namespace

TEST_CASE("The remaining distributions of the specification agree with SciPy", "[proc_spc][capability]") {
    // scipy.stats foldnorm, halfnorm, maxwell, rayleigh (specification: scale = sqrt(2) times that of scipy), pareto with
    // scale 1, gengamma and genlogistic: maximum of logpdf by direct search from several starting points, closed forms
    // for the one-parameter distributions. Johnson: parameters solved numerically from the moments of the curve on a
    // grid of 48001 points, then johnsonsb and johnsonsu.
    struct Expected {
        const char* name;
        const std::vector<double> data;
        double lsl, usl;
        std::vector<double> params;
        double log_likelihood, dpm, low, median, high, ppk;
    };
    const auto mirror = mirrored_skewed();
    const std::vector<Expected> all = {
        {"FoldedNormal", kSkewed, .5, 28, {6.87109598, 6.76749745}, -179.12559, 36106.4118, 0.0191705866, 7.19113147, 27.1739615, 0.603072977},
        {"HalfNormal", kSkewed, .5, 28, {9.6442202}, -179.529009, 45040.0275, 0.0163165459, 6.50492768, 30.9112198, 0.578419851},
        {"Maxwell", kSkewed, .5, 28, {5.56809313}, -189.032749, 205.559324, 0.959746185, 8.56468636, 22.0137387, 1.18356212},
        {"Rayleigh", kSkewed, .5, 28, {9.6442202}, -178.58212, 2902.66091, 0.354457562, 8.02934, 24.7909482, 0.928016358},
        {"ParetoStandard", kSkewed, .5, 28, {0.536710534}, -209.129887, 167222.626, 1.00252, 3.63814171, 222243.072, 0.32173293},
        {"GeneralizedGamma", kSkewed, .5, 28, {2.06730377, 0.660121579, 0.585326846}, -175.409022, 8493.69671, 0.37351097, 6.9161619, 34.2656094, 0.842555914},
        {"GeneralizedLogistic", mirror, 5, 32, {27.7662806, 0.67530251, 0.113238725}, -176.935295, 22195.0092, -11.6390918, 23.6341613, 30.7530243, 0.671485424},
        {"GeneralizedLogistic", kHeavy, 40, 62, {48.7865356, 2.46293144, 1.46115557}, -111.622405, 12025.7309, 37.6754227, 50.0160063, 65.992122, 0.822626282},
        {"Johnson", kSkewed, .5, 28, {-0.801820967, 45.7143443, 2.04637359, 1.28590068}, -175.484485, 9499.023, 0.0837366119, 6.93249638, 30.1626096, 0.83084798},
        {"Johnson", mirror, 5, 32, {-14.9125234, 45.7143443, -2.04637359, 1.28590068}, -175.484485, 8666.9991, -0.162609646, 23.0675036, 29.9162634, 0.793181867},
        {"Johnson", kHeavy, 40, 62, {47.219849, 10.2488539, -0.760183268, 2.79770002}, -111.790118, 11073.4824, 38.1096621, 50.0390328, 65.5328027, 0.83045923}};
    for (const auto& e : all) {
        INFO(e.name << " from " << e.data[0]);
        const auto o = ok("CAPABILITY1", Sheet({{"X", e.data}}), {{"Data", "X"}},
                          {{"LSL", e.lsl}, {"USL", e.usl}, {"Distribution", e.name}, {"ConfidenceLimits", "None"}, {"CompareDistributions", true}, {"CompareSet", "All"}});
        const auto p = fitted_parameters(o);
        REQUIRE(p.size() == e.params.size());
        for (size_t i = 0; i < p.size(); ++i) CHECK(p[i] == Approx(e.params[i]).epsilon(6e-6));
        CHECK(cell(o, "comparison", e.name, 2) == Approx(e.log_likelihood).epsilon(1e-7));
        CHECK(o.scalars.at("dpmo") == Approx(e.dpm).epsilon(1e-5));
        CHECK(o.scalars.at("ppk") == Approx(e.ppk).epsilon(1e-5));
        CHECK(cell(o, "summary", "Equivalent 6 Sigma Limits: Lower", 1) == Approx(e.low).epsilon(2e-5));
        CHECK(cell(o, "summary", "Median (fitted)", 1) == Approx(e.median).epsilon(1e-6));
        CHECK(cell(o, "summary", "Equivalent 6 Sigma Limits: Upper", 1) == Approx(e.high).epsilon(1e-5));
        // Known parameters: the same distribution without a fit
        if (std::string(e.name) == "Johnson") continue;
        std::string known;
        for (double v : e.params) known += std::to_string(v) + " ";
        const auto k = ok("CAPABILITY1", Sheet({{"X", e.data}}), {{"Data", "X"}},
                          {{"LSL", e.lsl}, {"USL", e.usl}, {"Distribution", e.name}, {"DistributionParameters", known}});
        CHECK(k.scalars.at("ppk") == Approx(e.ppk).epsilon(1e-4));
    }
}

TEST_CASE("Two-parameter forms and the third Johnson family", "[proc_spc][capability]") {
    const Sheet s({{"X", kSkewed}});
    const Inputs in = {{"Data", "X"}};
    // scipy maxwell and rayleigh with free loc; the half normal likelihood is highest with the threshold at the smallest value.
    const std::vector<std::tuple<const char*, double, double, double>> thresholds = {
        {"Maxwell", -3.06793476, 7.11908196, 267.62695}, {"Rayleigh", -0.666930732, 10.2099323, 376.927994}, {"HalfNormal", 1.04, 8.79042794, 2162.38812}};
    for (const auto& [name, threshold, scale, dpm] : thresholds) {
        INFO(name);
        const auto o = ok("CAPABILITY1", s, in, {{"USL", 28}, {"Distribution", name}, {"EstimateThreshold", true}, {"ConfidenceLimits", "None"}});
        CHECK(o.scalars.at("threshold") == Approx(threshold).epsilon(1e-6));
        CHECK(fitted_parameters(o).at(0) == Approx(scale).epsilon(1e-5));
        CHECK(o.scalars.at("dpmo") == Approx(dpm).epsilon(1e-5));
    }
    // A sample whose skewness and kurtosis lie on the line of the lognormal curves (scipy lognorm for the tail).
    std::vector<double> y = {9.535, 10.709, 11.311, 11.737, 12.075, 12.361, 12.613, 12.84, 13.049, 13.245, 13.43, 13.608, 13.78, 13.947,
                             14.111, 14.273, 14.434, 14.595, 14.756, 14.918, 15.083, 15.251, 15.423, 15.6, 15.784, 15.975, 16.176, 16.389,
                             16.617, 16.862, 17.129, 17.424, 17.756, 18.136, 18.585, 19.133, 19.843, 20.844, 22.517, 26.404};
    const auto sl = ok("CAPABILITY1", Sheet({{"X", y}}), in, {{"USL", 26}, {"Distribution", "Johnson"}, {"ConfidenceLimits", "None"}});
    const auto p = fitted_parameters(sl);
    REQUIRE(p.size() == 4);
    CHECK(p[0] == Approx(6.12654612).epsilon(1e-5));
    CHECK(p[1] == 1.0);
    CHECK(p[2] == Approx(-6.37308629).epsilon(1e-5));
    CHECK(p[3] == Approx(2.9301686).epsilon(1e-5));
    CHECK(sl.scalars.at("dpmo") == Approx(8509.07483).epsilon(1e-5));
    // Its mirror image has no SL curve; the neighbouring SU curve has nearly the same tail.
    for (double& v : y) v = 100.0 - v;
    const auto su = ok("CAPABILITY1", Sheet({{"X", y}}), in, {{"LSL", 74}, {"Distribution", "Johnson"}, {"ConfidenceLimits", "None"}});
    CHECK(su.scalars.at("dpmo") == Approx(8509.07483).epsilon(1e-3));
    // A curve that ends inside the data is not a description of them.
    auto outside = kHeavy;
    outside.back() = 73.559;
    CHECK(contains(error_of("CAPABILITY1", Sheet({{"X", outside}}), in, {{"USL", 75}, {"Distribution", "Johnson"}}), "ends before the value 40.51"));
    // The family of fixed parameters is a number.
    const auto fixed = ok("CAPABILITY1", s, in, {{"USL", 28}, {"Distribution", "Johnson"}, {"DistributionParameters", "-.80182097, 45.714344, 2.0463736, 1.2859007, -1"}});
    CHECK(fixed.scalars.at("ppk") == Approx(st::math::normal_quantile(1.0 - fixed.scalars.at("dpmo") * 1e-6) / 3.0).epsilon(1e-6));
    CHECK(contains(error_of("CAPABILITY1", s, in, {{"USL", 28}, {"Distribution", "Johnson"}, {"DistributionParameters", "0,1,0,1,2"}}), "SB"));
    CHECK(contains(error_of("CAPABILITY1", s, in, {{"USL", 28}, {"Distribution", "FoldedNormal"}, {"DistributionParameters", "-1,1"}}), "negative"));
}

TEST_CASE("Distributions that the data do not determine are refused", "[proc_spc][capability]") {
    const Inputs in = {{"Data", "X"}};
    const auto refused = [&](const std::vector<double>& x, const char* name, const char* words) {
        INFO(name);
        const auto e = error_of("CAPABILITY1", Sheet({{"X", x}}), in, {{"USL", 1000}, {"Distribution", name}});
        INFO(e);
        CHECK(contains(e, words));
    };
    // scipy: the likelihood of genlogistic rises towards that of gumbel_r (shape 2e7 when the search is stopped).
    refused(kSkewed, "GeneralizedLogistic", "LargestExtremeValue");
    // Logarithms skewed to the right: the shape of the generalized gamma would be negative.
    std::vector<double> x;
    for (double v : kSkewed) x.push_back(std::exp(v / 10.0));
    refused(x, "GeneralizedGamma", "Lognormal");
    std::vector<double> normal;
    for (int i = 0; i < 400; ++i) normal.push_back(50.0 + 3.0 * st::math::normal_quantile((i + 0.5) / 400.0));
    normal.front() -= 0.32;  // brings the kurtosis of the 400 quantiles to 0 (scipy)
    normal.back() += 0.32;
    refused(normal, "Johnson", "Use Normal");
    refused({1, 2, 3}, "Johnson", "at least 4");
    refused({1, 2, 1, 2, 1, 2, 1, 2}, "Johnson", "identified");
    refused({1, 2, 4}, "GeneralizedGamma", "at least 4");
    refused({0.5, 2, 4, 5}, "ParetoStandard", "at least 1");
    refused({-1, 2, 4, 5}, "FoldedNormal", "non-negative");
    refused({0, 2, 4, 5}, "Maxwell", "positive");
    // Data as spread as a half normal distribution: the folded normal has its maximum at location 0.
    std::vector<double> half;
    for (int i = 0; i < 50; ++i) half.push_back(-3.0 * st::math::normal_quantile((i + 0.5) / 100.0) * (i < 3 ? 1.2 : 1.0));
    const auto o = ok("CAPABILITY1", Sheet({{"X", half}}), in, {{"USL", 20}, {"Distribution", "FoldedNormal"}});
    const auto h = ok("CAPABILITY1", Sheet({{"X", half}}), in, {{"USL", 20}, {"Distribution", "HalfNormal"}});
    CHECK(fitted_parameters(o).at(0) == 0.0);
    CHECK(o.scalars.at("ppk") == Approx(h.scalars.at("ppk")));
}

TEST_CASE("P-values of the goodness-of-fit tests", "[proc_spc][capability]") {
    using namespace st::proc::spc;
    // Printed in the specification: D = .05, n = 100; D = .0905744 and .181741, n = 47.
    CHECK(kolmogorov_p_value(0.05, 100) == Approx(0.963945).epsilon(1e-6));
    CHECK(kolmogorov_p_value(0.0905744, 47) == Approx(0.835393).epsilon(1e-6));
    CHECK(kolmogorov_p_value(0.181741, 47) == Approx(0.0896715).epsilon(1e-5));
    // Quantiles of one million simulated samples of 60 uniform values (numpy); the simulation error is up to .0005.
    // The series for V is itself an approximation, good to .005 in the centre for this sample size.
    const auto check = [](double (*p)(double, size_t), const std::vector<std::pair<double, double>>& points, double tolerance = 0.004) {
        for (const auto& [value, expected] : points) CHECK(p(value, 60) == Approx(expected).margin(tolerance * std::sqrt(expected) + 1e-4));
    };
    check(kuiper_p_value, {{0.11471, 0.9}, {0.15272, 0.5}, {0.18459, 0.2}, {0.21956, 0.05}, {0.25174, 0.01}, {0.28991, 0.001}}, 0.0075);
    check(cramer_p_value, {{0.046294, 0.9}, {0.11914, 0.5}, {0.24128, 0.2}, {0.45889, 0.05}, {0.73841, 0.01}, {1.1435, 0.001}});
    check(watson_p_value, {{0.11633, 0.2}, {0.18576, 0.05}, {0.26588, 0.01}, {0.37871, 0.001}});
    check(anderson_p_value, {{0.34571, 0.9}, {0.77289, 0.5}, {1.4083, 0.2}, {2.4916, 0.05}, {3.8795, 0.01}, {5.9665, 0.001}});
    // Normal distribution with estimated parameters, 400000 samples of 20
    for (const auto& [value, expected] : std::vector<std::pair<double, double>>{{0.026508, 0.9}, {0.050454, 0.5}, {0.079884, 0.2}, {0.12305, 0.05}, {0.17387, 0.01}}) {
        CHECK(cramer_normal_p_value(value, 20) == Approx(expected).margin(0.02 * std::sqrt(expected)));
    }

    const Sheet s({{"X", kSkewed}});
    const Inputs in = {{"Data", "X"}};
    const auto g = ok("CAPABILITY1", s, in, {{"USL", 28}, {"Distribution", "Gamma"}});
    CHECK(table(g, "goodness_of_fit").rows.size() == 6);
    CHECK(cell(g, "goodness_of_fit", "Chi-Squared", 2) == 8.0);  // 11 classes, 2 parameters
    CHECK(std::get<std::string>(table(g, "goodness_of_fit").rows[4][3]) == "> 0.25");
    CHECK(cell(ok("CAPABILITY1", s, in, {{"USL", 28}, {"Distribution", "Gamma"}, {"DistributionParameters", "2.36,3.43"}}), "goodness_of_fit", "Chi-Squared", 2) == 10.0);
    const auto n = ok("CAPABILITY1", s, in, {{"USL", 28}}), special = ok("CAPABILITY1", s, in, {{"USL", 28}, {"SpecificPValues", true}});
    CHECK(cell(n, "goodness_of_fit", "Anderson-Darling A^2", 1) == Approx(1.2458069).epsilon(1e-6));
    CHECK(cell(n, "goodness_of_fit", "Anderson-Darling A^2", 3) > 0.2);
    // nortest formulas by hand: A* = 1.2458069 (1 + .75/60 + 2.25/3600), W* = .19456233 (1 + .5/60)
    const double a = 1.2458069 * (1.0 + 0.0125 + 0.000625), w = 0.19456233 * (1.0 + 0.5 / 60.0);
    CHECK(cell(special, "goodness_of_fit", "Anderson-Darling A^2", 3) == Approx(std::exp(1.2937 - 5.709 * a + 0.0186 * a * a)).epsilon(1e-5));
    CHECK(cell(special, "goodness_of_fit", "Cramer-Von Mises W^2", 3) == Approx(std::exp(1.111 - 34.242 * w + 12.832 * w * w)).epsilon(1e-5));
}

TEST_CASE("Control charts in the capability analyses", "[proc_spc][capability]") {
    const Sheet s({{"X", kSkewed}});
    const auto i = ok("CAPABILITY1", s, {{"Data", "X"}}, {{"USL", 28}, {"ShortTermSigma", "MedianMR"}});
    // numpy: average moving range 6.079831; X limits mean -/+ 3 MR/1.128, MR limit MR (1 + 3 .853/1.128)
    const auto limit = [](const ProcedureOutput& o, const char* key, double v) {
        const auto* p = o.find_plot(key);
        REQUIRE(p != nullptr);
        CHECK(std::any_of(p->ref_lines.begin(), p->ref_lines.end(), [v](const auto& l) { return std::abs(l.value - v) < 1e-6 * std::abs(v); }));
    };
    limit(i, "x_chart", 24.25676199);
    limit(i, "x_chart", -8.082761991);
    limit(i, "x_chart", 8.087);
    limit(i, "range_chart", 19.87263749);
    CHECK(i.find_plot("x_chart")->series[0].y == kSkewed);
    CHECK(table(i, "x_signals").rows.size() == table(ok("XCHART", s, {{"Data", "X"}}, {}), "violations").rows.size());
    CHECK(table(ok("CAPABILITY1", s, {{"Data", "X"}}, {{"USL", 28}, {"ChartRunsRules", false}}), "x_signals").rows.size() == 1);
    // Subgroups of 5: average range 12.435833, limits 8.087 -/+ 3 R / (2.326 sqrt 5) and R (1 + 3 .864/2.326)
    const auto g = ok("CAPABILITY2", s, {{"Data", "X"}}, {{"USL", 28}, {"SubgroupSize", 5}});
    limit(g, "x_chart", 15.26000998);
    limit(g, "x_chart", 0.9139900197);
    limit(g, "range_chart", 26.2938213);
    CHECK(g.find_plot("x_chart")->series[0].y.size() == 12);
}

TEST_CASE("ARIMACHART: Box-Cox and every distribution against SciPy and R", "[proc_spc][arima]") {
    // Fits and normal scores from scipy.stats (Box-Cox power .25578014 from boxcox_llf), models from R 4.4.2
    // arima(order = c(1,0,0), method = "ML"), limits converted back with scipy.
    struct Expected { const char* name; std::array<double, 11> v; };  // phi, mean, sigma, log likelihood, LCL, centre, UCL, Cpk for USL 28, one-step limits of row 60
    const std::vector<Expected> all = {
        {"BirnbaumSaunders", {{0.0170329626, 0.0306041158, 1.01645567, -85.0987153, 0.88491511, 6.40926542, 45.6852258, 0.701354919, 0.876256575, 6.31201999, 45.2218571}}},
        {"BoxCox", {{-0.022541303, 1.63705716, 0.293179473, -10.5013002, 0.33726738, 6.86919172, 36.9125503, 0.804768401, 0.351625916, 6.99962748, 37.3544088}}},
        {"Cauchy", {{-0.0560931663, 0.153265987, 0.809677956, -71.4537194, -76.832212, 7.20467736, 201.30464, 0.638554112, -65.0378754, 7.4157661, 232.593272}}},
        {"Exponential", {{-0.0303039176, 0.195630418, 0.654428208, -58.6801214, 0.31736661, 6.96844524, 33.7536459, 0.847982672, 0.334827103, 7.14529599, 34.2132297}}},
        {"ExponentialPower", {{-0.109241448, 0.0602838433, 1.00774639, -84.5882605, -9.96749465, 7.93079376, 26.164676, 1.08167853, -9.00077637, 8.46037832, 26.8870368}}},
        {"FoldedNormal", {{-0.0793587801, 0.0745230674, 0.888682161, -77.0414864, 0.0662038914, 7.64745442, 25.4756286, 1.13949179, 0.0843818805, 8.11948657, 25.9323705}}},
        {"Gamma", {{-0.0308241775, -0.000323768897, 1.01618773, -85.0832273, 0.309714902, 6.97422175, 33.6908712, 0.849273943, 0.327401967, 7.15406812, 34.156677}}},
        {"GeneralizedGamma", {{-0.0261319824, 0.000307812387, 1.01658125, -85.106324, 0.349051281, 6.91763661, 34.9929214, 0.82842924, 0.364660456, 7.06972472, 35.4311555}}},
        {"HalfNormal", {{-0.0625677149, 0.141491869, 0.818425565, -72.098857, 0.123392742, 7.38642907, 27.3031977, 1.03144889, 0.145333564, 7.75768161, 27.7765355}}},
        {"InverseGaussian", {{0.0249615854, 0.0331216223, 1.02928394, -85.8513788, 0.928145598, 6.29591456, 52.5147473, 0.662910132, 0.915451721, 6.15588804, 51.6240854}}},
        {"Johnson", {{-0.0326996044, 0.00813009601, 0.992651566, -83.6772663, 0.103246426, 6.97320824, 30.0667131, 0.913842192, 0.131174342, 7.16722854, 30.3513325}}},
        {"Laplace", {{-0.0935645372, 0.0676376713, 0.984185352, -83.1671999, -15.2278491, 7.67511917, 31.9138715, 0.897582796, -13.7694925, 8.03580912, 33.1199293}}},
        {"LargestExtremeValue", {{-0.0558057168, 0.00981275032, 1.04189164, -86.5831018, -1.7765868, 7.20405542, 33.0784625, 0.869851586, -1.63707936, 7.5162424, 33.9333045}}},
        {"Logistic", {{-0.107154406, 0.0822008079, 1.00840408, -84.6271773, -11.2165111, 7.9022865, 27.8441715, 1.00519161, -9.98135226, 8.44070792, 28.8295461}}},
        {"Loglogistic", {{0.00537736962, -0.0375648163, 1.00066307, -84.159051, 0.418175611, 6.52302374, 96.5617415, 0.639733615, 0.414350068, 6.49414114, 95.6870956}}},
        {"Lognormal", {{0.0132779226, -0.000360303749, 1.01700465, -85.1310547, 0.729151523, 6.44267906, 56.9265951, 0.674338074, 0.720847211, 6.36808008, 56.2566426}}},
        {"Maxwell", {{-0.065247376, -0.305762237, 1.44144436, -106.060137, 0.104296942, 7.4210254, 27.1363421, 1.03934666, 0.125149541, 7.80689992, 27.6213348}}},
        {"ParetoStandard", {{0.0569100622, 0.258055235, 0.516642615, -44.4966528, 1.21129245, 5.56068547, 513.066894, 0.455503459, 1.20074535, 5.29379211, 453.820861}}},
        {"Rayleigh", {{-0.0645815938, -0.135532745, 1.17072935, -93.5789711, 0.109352503, 7.41265266, 27.1707862, 1.03772324, 0.13053676, 7.79497965, 27.6524519}}},
        {"SmallestExtremeValue", {{-0.135003863, 0.0409221361, 0.878032279, -76.3241473, -24.0196946, 8.88751808, 22.1442672, 1.78867819, -21.7106389, 9.60600874, 22.400687}}},
        {"Weibull", {{-0.0531689306, 0.00480464641, 0.991219906, -83.5915489, 0.16216169, 7.25596081, 28.9288619, 0.964798704, 0.184404243, 7.56932519, 29.4291113}}},};
    const Sheet s({{"X", kSkewed}});
    for (const auto& e : all) {
        INFO(e.name);
        nlohmann::json opt = {{"USL", 28}, {"ChartType", "LongTerm"}};
        opt[std::string(e.name) == "BoxCox" ? "DataTransformation" : "Distribution"] = e.name;
        const auto o = ok("ARIMACHART", s, {{"Data", "X"}}, opt);
        CHECK(cell(o, "model", "AR(1)", 1) == Approx(e.v[0]).margin(1e-6));
        CHECK(cell(o, "model", "Mean", 1) == Approx(e.v[1]).margin(1e-6));
        CHECK(o.scalars.at("sigma_residual") == Approx(e.v[2]).epsilon(1e-6));
        CHECK(o.scalars.at("log_likelihood") == Approx(e.v[3]).epsilon(1e-6));
        CHECK(o.scalars.at("lcl") == Approx(e.v[4]).epsilon(2e-6));
        CHECK(o.scalars.at("process_centre") == Approx(e.v[5]).epsilon(1e-6));
        CHECK(o.scalars.at("ucl") == Approx(e.v[6]).epsilon(1e-6));
        CHECK(cell(o, "capability", "Cpk/Ppk", 1) == Approx(e.v[7]).epsilon(1e-6));
        if (std::string(e.name) == "BoxCox") CHECK(o.scalars.at("power") == Approx(0.2557801436).epsilon(1e-6));
        opt["ChartType"] = "OneStep";
        const auto one = ok("ARIMACHART", s, {{"Data", "X"}}, opt);
        const auto& plot = *one.find_plot("plot");
        for (size_t k = 0; k < 3; ++k) {
            INFO("one-step limit " << k);
            CHECK(std::any_of(plot.series.begin(), plot.series.end(), [&](const auto& line) {
                return line.y.size() == 60 && std::abs(line.y.back() - e.v[8 + k]) < 2e-6 * std::abs(e.v[8 + k]);
            }));
        }
    }
    CHECK(contains(error_of("ARIMACHART", s, {{"Data", "X"}}, {{"Distribution", "GeneralizedLogistic"}}), "cannot be identified"));
}

// ---- Findings of the second review ------------------------------------------------------------------

TEST_CASE("A missing normal score has no value in any distribution", "[proc_spc][distribution]") {
    using namespace st::proc::spc;
    for (const auto& info : spc_distributions()) {
        const auto fit = fit_spc_distribution(info.kind, kSkewed);
        if (!fit) continue;
        INFO(info.name);
        CHECK(std::isnan(fit->from_z(kMissing)));
    }
    const auto fit = fit_spc_distribution(SpcDist::ExponentialPower, kSkewed);
    REQUIRE(fit.has_value());
    const double centre = fit->quantile(0.5);
    CHECK(std::isfinite(fit->from_z(-9.0)));
    CHECK(centre - fit->from_z(-9.0) == Approx(fit->from_z(9.0) - centre));
    CHECK(fit->from_z(-1.0) == Approx(fit->quantile(st::math::normal_cdf(-1.0))));
}

TEST_CASE("A suppressed ARIMA limit is not drawn for a fitted distribution", "[proc_spc][ARIMACHART]") {
    const auto r = ok("ARIMACHART", Sheet({{"X", kSkewed}}), {{"Data", "X"}},
                      {{"Distribution", "Weibull"}, {"ChartType", "LongTerm"}, {"LowerMultiplier", 0}});
    CHECK_FALSE(r.scalars.contains("lcl"));
    CHECK(r.scalars.contains("ucl"));
}

TEST_CASE("Limits of a negative capability index are in order", "[proc_spc][CAPABILITY1]") {
    std::vector<double> x;
    for (int i = 0; i < 60; ++i) x.push_back(310.0 + 5.0 * std::sin(1.7 * i));
    const auto r = ok("CAPABILITY1", Sheet({{"X", x}}), {{"Data", "X"}},
                      {{"LSL", 200}, {"USL", 300}, {"Distribution", "Normal"}, {"DistributionParameters", "310, 5"}, {"ConfidenceLimits", "TwoSided"}});
    int seen = 0;
    for (const auto& t : r.tables) {
        const auto at = [&](const char* name) { return static_cast<size_t>(std::find(t.headers.begin(), t.headers.end(), name) - t.headers.begin()); };
        const size_t lo = at("Lower Limit"), hi = at("Upper Limit");
        if (lo >= t.headers.size() || hi >= t.headers.size()) continue;
        for (const auto& row : t.rows) {
            const double a = num(row[lo]), b = num(row[hi]);
            if (std::isnan(a) || std::isnan(b)) continue;
            CHECK(a <= b);
            ++seen;
        }
    }
    CHECK(seen > 0);
}

TEST_CASE("Royston's H does not depend on the sign of a variable", "[proc_spc][CAPABILITYMVNEW]") {
    std::vector<double> a, b, minus;
    for (int i = 0; i < 20; ++i) {
        a.push_back(std::sin(1.3 * i) + 0.02 * i * i);
        b.push_back(a.back() + 0.2 * std::cos(2.9 * i));
        minus.push_back(-b.back());
    }
    const Sheet s({{"A", a}, {"B", b}, {"M", minus}});
    const nlohmann::json o = {{"LSLList", "-50, -50"}, {"USLList", "50, 50"}};
    const auto p = ok("CAPABILITYMVNEW", s, {{"Variables", "A, B"}}, o), q = ok("CAPABILITYMVNEW", s, {{"Variables", "A, M"}}, o);
    CHECK(p.scalars.at("royston_h") == Approx(q.scalars.at("royston_h")));
    CHECK(p.scalars.at("royston_p") == Approx(q.scalars.at("royston_p")));
}

TEST_CASE("The revised code letters start from level II", "[proc_spc][MILSTD414]") {
    const auto r = ok("MILSTD414", Sheet({}), {}, {{"CodeLetters", "Revised"}, {"LotSize", 40}, {"AQL", 1.0}});
    CHECK_FALSE(r.tables.empty());
}
