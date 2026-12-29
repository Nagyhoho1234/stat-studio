// Mixtures, goodness of fit, plots, limits and saved results added to close gaps with the specifications.
// Expected values come from the specification named in the test, or from the reference stated next to them.

#include "describe_test_util.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <numeric>
#include <set>

using Catch::Approx;
using nlohmann::json;
using namespace describe_test;

namespace {

// Old Faithful eruptions: duration and waiting time in minutes (R package datasets, "faithful"; Azzalini and Bowman 1990).
const std::vector<double> kEruptions = {
    3.6, 1.8, 3.333, 2.283, 4.533, 2.883, 4.7, 3.6, 1.95, 4.35, 1.833, 3.917, 4.2, 1.75, 4.7, 2.167, 1.75, 4.8, 1.6, 4.25, 1.8,
    1.75, 3.45, 3.067, 4.533, 3.6, 1.967, 4.083, 3.85, 4.433, 4.3, 4.467, 3.367, 4.033, 3.833, 2.017, 1.867, 4.833, 1.833,
    4.783, 4.35, 1.883, 4.567, 1.75, 4.533, 3.317, 3.833, 2.1, 4.633, 2, 4.8, 4.716, 1.833, 4.833, 1.733, 4.883, 3.717, 1.667,
    4.567, 4.317, 2.233, 4.5, 1.75, 4.8, 1.817, 4.4, 4.167, 4.7, 2.067, 4.7, 4.033, 1.967, 4.5, 4, 1.983, 5.067, 2.017, 4.567,
    3.883, 3.6, 4.133, 4.333, 4.1, 2.633, 4.067, 4.933, 3.95, 4.517, 2.167, 4, 2.2, 4.333, 1.867, 4.817, 1.833, 4.3, 4.667,
    3.75, 1.867, 4.9, 2.483, 4.367, 2.1, 4.5, 4.05, 1.867, 4.7, 1.783, 4.85, 3.683, 4.733, 2.3, 4.9, 4.417, 1.7, 4.633, 2.317,
    4.6, 1.817, 4.417, 2.617, 4.067, 4.25, 1.967, 4.6, 3.767, 1.917, 4.5, 2.267, 4.65, 1.867, 4.167, 2.8, 4.333, 1.833, 4.383,
    1.883, 4.933, 2.033, 3.733, 4.233, 2.233, 4.533, 4.817, 4.333, 1.983, 4.633, 2.017, 5.1, 1.8, 5.033, 4, 2.4, 4.6, 3.567, 4,
    4.5, 4.083, 1.8, 3.967, 2.2, 4.15, 2, 3.833, 3.5, 4.583, 2.367, 5, 1.933, 4.617, 1.917, 2.083, 4.583, 3.333, 4.167, 4.333,
    4.5, 2.417, 4, 4.167, 1.883, 4.583, 4.25, 3.767, 2.033, 4.433, 4.083, 1.833, 4.417, 2.183, 4.8, 1.833, 4.8, 4.1, 3.966,
    4.233, 3.5, 4.366, 2.25, 4.667, 2.1, 4.35, 4.133, 1.867, 4.6, 1.783, 4.367, 3.85, 1.933, 4.5, 2.383, 4.7, 1.867, 3.833,
    3.417, 4.233, 2.4, 4.8, 2, 4.15, 1.867, 4.267, 1.75, 4.483, 4, 4.117, 4.083, 4.267, 3.917, 4.55, 4.083, 2.417, 4.183, 2.217,
    4.45, 1.883, 1.85, 4.283, 3.95, 2.333, 4.15, 2.35, 4.933, 2.9, 4.583, 3.833, 2.083, 4.367, 2.133, 4.35, 2.2, 4.45, 3.567,
    4.5, 4.15, 3.817, 3.917, 4.45, 2, 4.283, 4.767, 4.533, 1.85, 4.25, 1.983, 2.25, 4.75, 4.117, 2.15, 4.417, 1.817, 4.467};
const std::vector<double> kWaiting = {
    79, 54, 74, 62, 85, 55, 88, 85, 51, 85, 54, 84, 78, 47, 83, 52, 62, 84, 52, 79, 51, 47, 78, 69, 74, 83, 55, 76, 78, 79, 73,
    77, 66, 80, 74, 52, 48, 80, 59, 90, 80, 58, 84, 58, 73, 83, 64, 53, 82, 59, 75, 90, 54, 80, 54, 83, 71, 64, 77, 81, 59, 84,
    48, 82, 60, 92, 78, 78, 65, 73, 82, 56, 79, 71, 62, 76, 60, 78, 76, 83, 75, 82, 70, 65, 73, 88, 76, 80, 48, 86, 60, 90, 50,
    78, 63, 72, 84, 75, 51, 82, 62, 88, 49, 83, 81, 47, 84, 52, 86, 81, 75, 59, 89, 79, 59, 81, 50, 85, 59, 87, 53, 69, 77, 56,
    88, 81, 45, 82, 55, 90, 45, 83, 56, 89, 46, 82, 51, 86, 53, 79, 81, 60, 82, 77, 76, 59, 80, 49, 96, 53, 77, 77, 65, 81, 71,
    70, 81, 93, 53, 89, 45, 86, 58, 78, 66, 76, 63, 88, 52, 93, 49, 57, 77, 68, 81, 81, 73, 50, 85, 74, 55, 77, 83, 83, 51, 78,
    84, 46, 83, 55, 81, 57, 76, 84, 77, 81, 87, 77, 51, 78, 60, 82, 91, 53, 78, 46, 77, 84, 49, 83, 71, 80, 49, 75, 64, 76, 53,
    94, 55, 76, 50, 82, 54, 75, 78, 79, 78, 78, 70, 79, 70, 54, 86, 50, 90, 54, 54, 77, 79, 64, 75, 47, 86, 63, 85, 82, 57, 82,
    67, 74, 54, 83, 73, 73, 88, 80, 71, 83, 56, 79, 78, 84, 58, 83, 43, 60, 75, 81, 46, 90, 46, 74};
// Shock absorbers of the Distribution Fitting (Censored Data) specification; 1 = right-censored.
const std::vector<double> kDistance = {
    6700, 6950, 7820, 8790, 9120, 9660, 9820, 11310, 11690, 11850, 11880, 12140, 12200, 12870, 13150, 13330, 13470, 14040,
    14300, 17520, 17540, 17890, 18450, 18960, 18980, 19410, 20100, 20100, 20150, 20320, 20900, 22700, 23490, 26510, 27410,
    27490, 27890, 28100};
const std::vector<double> kCensored = {
    0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 0, 1, 0, 1, 0, 1, 1};
// Breast cosmesis data, radiation-only group (Finkelstein and Wolfe 1985) used by the Arbitrarily Censored Data
// specification: months in which deterioration occurred, (lower, upper]; missing upper = right-censored.
const std::vector<double> kLower = {
    45, 6, 0, 46, 46, 7, 17, 7, 37, 0, 4, 15, 11, 22, 46, 46, 25, 46, 26, 46, 27, 36, 46, 36, 37, 40, 17, 46, 11, 38, 5, 37, 0,
    18, 24, 36, 5, 19, 17, 24, 32, 33, 19, 37, 34, 36};
const std::vector<double> kUpper = {
    kMissing, 10, 7, kMissing, kMissing, 16, kMissing, 14, 44, 8, 11, kMissing, 15, kMissing, kMissing, kMissing, 37, kMissing,
    40, kMissing, 34, 44, kMissing, 48, kMissing, kMissing, 25, kMissing, 18, kMissing, 12, kMissing, 5, kMissing, kMissing,
    kMissing, 11, 35, 25, kMissing, kMissing, kMissing, 26, kMissing, kMissing, kMissing};

const std::vector<double> kUranium = {8.25, 2.82, 4.16, 18.66, 12.72, 8.75, 2.29, 7.22, 9.76, 7.72, 27.38, 5.14};
// Plasma levels by age of the Box-Cox Transformations specification.
const std::vector<double> kAge = {0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4};
const std::vector<double> kPlasma = {13.44, 12.84, 11.91, 20.09, 15.60, 10.11, 11.38, 10.28, 8.96, 8.59, 9.83, 9.00, 8.65,
                                     7.85, 8.88, 7.94, 6.01, 5.14, 6.90, 6.77, 4.86, 5.10, 5.67, 5.75, 6.23};

// Body temperatures of the One Variable Analysis and Outlier Identification specifications (n = 130).
std::vector<double> body_temperature() {
    const std::vector<std::pair<double, int>> freq = {
        {96.3, 1}, {96.4, 1}, {96.7, 2}, {96.8, 1}, {96.9, 1}, {97.0, 1}, {97.1, 3}, {97.2, 3}, {97.3, 1}, {97.4, 5}, {97.5, 2},
        {97.6, 4}, {97.7, 3}, {97.8, 7}, {97.9, 5}, {98.0, 11}, {98.1, 3}, {98.2, 10}, {98.3, 5}, {98.4, 9}, {98.5, 3}, {98.6, 10},
        {98.7, 8}, {98.8, 10}, {98.9, 2}, {99.0, 5}, {99.1, 3}, {99.2, 3}, {99.3, 2}, {99.4, 2}, {99.5, 1}, {99.9, 1}, {100.0, 1},
        {100.8, 1}};
    std::vector<double> x;
    for (const auto& [v, n] : freq) x.insert(x.end(), static_cast<std::size_t>(n), v);
    return x;
}

// Runs with exactly the panes listed, or with every declared pane when the list is empty.
st::core::Result<st::engine::ProcedureOutput> run_panes(const std::string& id, const st::model::DataBook& db, const Inputs& inputs,
                                                        const json& options = json::object(), std::vector<std::string> panes = {}) {
    const auto proc = registry().find(id);
    if (panes.empty()) {
        for (const auto& p : proc->outputs()) panes.push_back(p.key);
    }
    st::engine::ProcedureRequest req;
    req.inputs = inputs;
    req.options = options;
    req.enabled_outputs = std::move(panes);
    req.outputs_explicit = true;
    st::core::JobContext job;
    return proc->run(db, req, job);
}

const st::engine::PlotSpec* plot(const st::engine::ProcedureOutput& out, const std::string& key) {
    for (const auto& p : out.plots) {
        if (p.key == key) return &p;
    }
    return nullptr;
}

const st::model::Column* saved(const st::engine::ProcedureOutput& out, const std::string& key) {
    for (const auto& s : out.saveable_columns) {
        if (s.key == key) return &s.column;
    }
    return nullptr;
}

// Row whose first two cells are the given texts.
const std::vector<st::engine::CellValue>* row2(const st::engine::ProcedureOutput& out, const std::string& table, const std::string& a,
                                               const std::string& b) {
    const auto* t = out.find_table(table);
    if (!t) return nullptr;
    for (const auto& r : t->rows) {
        const auto *x = std::get_if<std::string>(&r[0]), *y = std::get_if<std::string>(&r[1]);
        if (x && y && *x == a && *y == b) return &r;
    }
    return nullptr;
}

}  // namespace

// ---- Mixtures ------------------------------------------------------------------

TEST_CASE("MIXTURE_UNIV fits more than two components", "[proc_describe][gaps]") {
    const auto db = book({{"E", kEruptions}});
    // Log-likelihoods: R packages mclust 6.1.2 and mixR; both find the same maxima.
    const std::vector<std::pair<int, double>> expected = {{2, -276.36004}, {3, -267.8923}, {4, -257.4585}};
    for (const auto& [k, ll] : expected) {
        const auto r = run("MIXTURE_UNIV", db, {{"Data", "E"}}, {{"components", k}});
        REQUIRE(r.has_value());
        CHECK(r->scalars.at("log_likelihood") == Approx(ll).margin(2e-3));
        double sum = 0.0;
        for (int j = 1; j <= k; ++j) {
            sum += r->scalars.at("w" + std::to_string(j));
            CHECK(r->scalars.at("sigma" + std::to_string(j)) > 0.05);
        }
        CHECK(sum == Approx(1.0).epsilon(1e-9));
        // The mean of a fitted normal mixture is the sample mean.
        CHECK(r->scalars.at("mean") == Approx(std::accumulate(kEruptions.begin(), kEruptions.end(), 0.0) / 272.0).epsilon(1e-6));
    }
    const auto r = run("MIXTURE_UNIV", db, {{"Data", "E"}}, {{"components", 3}});
    CHECK(r->scalars.at("w1") == Approx(0.3388043).margin(1e-4));
    CHECK(r->scalars.at("mu2") == Approx(3.7270022).margin(2e-3));
    CHECK(r->scalars.at("sigma3") == Approx(0.3253146).margin(1e-3));
}

TEST_CASE("MIXTURE_UNIV goodness of fit reproduces the spec", "[proc_describe][gaps]") {
    // Distribution Fitting (Univariate Normal Mixture Distributions): chi-squared 98.8529 with 48 d.f.
    const auto r = run("MIXTURE_UNIV", book({{"E", kEruptions}}), {{"Data", "E"}});
    REQUIRE(r.has_value());
    CHECK(r->scalars.at("chi2") == Approx(98.8529).margin(1e-3));
    CHECK(r->scalars.at("chi2_df") == 48.0);
}

TEST_CASE("Mixtures do not collapse on a repeated value", "[proc_describe][gaps]") {
    // Ten copies of one value invite a component with zero variance and an infinite likelihood.
    std::vector<double> x(10, 5.0);
    for (int i = 0; i < 40; ++i) x.push_back(0.37 * i);
    for (int k : {2, 3, 4}) {
        const auto r = run("MIXTURE_UNIV", book({{"x", x}}), {{"Data", "x"}}, {{"components", k}});
        if (!r.has_value()) continue;  // refusing is acceptable, a collapsed fit is not
        CHECK(std::isfinite(r->scalars.at("log_likelihood")));
        double smallest = 1e300;
        for (int j = 1; j <= k; ++j) smallest = std::min(smallest, r->scalars.at("sigma" + std::to_string(j)));
        INFO("k = " << k << ", smallest sigma = " << smallest);
        CHECK((smallest > 1e-3 || !r->warnings.empty()));
    }
    CHECK_FALSE(run("MIXTURE_UNIV", book({{"x", {1, 2, 3, 4}}}), {{"Data", "x"}}, {{"components", 9}}).has_value());
}

TEST_CASE("MIXTURE_UNIV recovers the components of a large sample", "[proc_describe][gaps]") {
    // Evenly spaced quantiles of 0.3 N(0, 1) + 0.5 N(5, 0.7) + 0.2 N(10, 1.5), from PROBDIST.
    std::vector<double> x;
    for (const auto& [n, mean, sd] : std::vector<std::array<double, 3>>{{3000, 0, 1}, {5000, 5, 0.7}, {2000, 10, 1.5}}) {
        std::vector<double> part;
        for (int i = 0; i < static_cast<int>(n); ++i) part.push_back((i + 0.5) / n);
        for (double p : part) {  // logistic start and Newton steps for the normal quantile
            double z = std::log(p / (1.0 - p)) / 1.7;
            for (int s = 0; s < 60; ++s) {
                z -= std::clamp((0.5 * std::erfc(-z / std::sqrt(2.0)) - p) / (std::exp(-0.5 * z * z) / 2.5066282746310002), -0.5, 0.5);
            }
            x.push_back(mean + sd * z);
        }
    }
    const auto r = run("MIXTURE_UNIV", book({{"x", x}}), {{"Data", "x"}}, {{"components", 3}});
    REQUIRE(r.has_value());
    CHECK(r->warnings.empty());
    const std::vector<std::array<double, 3>> expected = {{0.3, 0, 1}, {0.5, 5, 0.7}, {0.2, 10, 1.5}};
    for (std::size_t j = 0; j < 3; ++j) {
        const std::string id = std::to_string(j + 1);
        CHECK(r->scalars.at("w" + id) == Approx(expected[j][0]).margin(0.01));
        CHECK(r->scalars.at("mu" + id) == Approx(expected[j][1]).margin(0.02));
        CHECK(r->scalars.at("sigma" + id) == Approx(expected[j][2]).margin(0.02));
    }
}

TEST_CASE("MIXTURE_NONNORM families and components", "[proc_describe][gaps]") {
    const auto db = book({{"E", kEruptions}});
    const auto ll = [&](const char* dist, int k) {
        const auto r = run("MIXTURE_NONNORM", db, {{"Data", "E"}}, {{"distribution", dist}, {"components", k}});
        REQUIRE(r.has_value());
        return r->scalars.at("log_likelihood");
    };
    // R package mixR
    CHECK(ll("Weibull", 2) == Approx(-274.7316).margin(1e-3));
    CHECK(ll("Weibull", 3) == Approx(-260.3464).margin(1e-3));
    CHECK(ll("Weibull", 4) == Approx(-257.5885).margin(1e-3));
    CHECK(ll("Lognormal", 2) == Approx(-276.9755).margin(1e-3));
    CHECK(ll("Lognormal", 3) == Approx(-266.7284).margin(1e-3));
    // SciPy evaluated at these estimates: -276.83358; mixR stops slightly lower, at -276.84794
    CHECK(ll("Gamma", 2) == Approx(-276.83358).margin(1e-3));
    // Distribution Fitting (Non-normal Mixture Distributions): chi-squared 64.3088, 48 d.f., P = 0.0578949
    const auto w = run("MIXTURE_NONNORM", db, {{"Data", "E"}}, {{"distribution", "Weibull"}});
    CHECK(w->scalars.at("chi2") == Approx(64.3088).margin(1e-3));
    CHECK(w->scalars.at("chi2_pvalue") == Approx(0.0578949).margin(1e-5));
}

TEST_CASE("MIXTURE_BIV fits more than two components", "[proc_describe][gaps]") {
    const auto db = book({{"E", kEruptions}, {"W", kWaiting}});
    const auto two = run("MIXTURE_BIV", db, {{"X", "E"}, {"Y", "W"}});
    REQUIRE(two.has_value());
    CHECK(two->scalars.at("log_likelihood") == Approx(-1130.264).margin(1e-3));  // R package mclust 6.1.2, model VVV
    CHECK(two->scalars.at("w1") == Approx(0.3559282).margin(1e-4));
    const auto three = run("MIXTURE_BIV", db, {{"X", "E"}, {"Y", "W"}}, {{"components", 3}});
    REQUIRE(three.has_value());
    CHECK(three->scalars.at("log_likelihood") >= -1127.199 - 1e-3);  // mclust: a local maximum at -1127.199
}

// ---- Censored data -------------------------------------------------------------

TEST_CASE("CENSORED goodness-of-fit statistics reproduce the spec", "[proc_describe][gaps]") {
    const auto db = book({{"D", kDistance}, {"C", kCensored}});
    const Inputs in = {{"Data", "D"}, {"Censor", "C"}};
    // Distribution Fitting (Censored Data): D in the comparison of alternative distributions
    const std::vector<std::pair<const char*, double>> d = {{"Weibull", .0901359}, {"Normal", .0903603}, {"SmallestExtremeValue", .122782},
        {"Logistic", .103344}, {"Laplace", .108477}, {"ExtremeValue", .128409}, {"Gamma", .128419}, {"Loglogistic", .131113},
        {"Lognormal", .155019}, {"Exponential", .329046}};
    for (const auto& [dist, value] : d) {
        INFO(dist);
        const auto r = run("CENSORED", db, in, {{"distribution", dist}});
        REQUIRE(r.has_value());
        CHECK(r->scalars.at("ks_d") == Approx(value).epsilon(1e-4));
    }
}

TEST_CASE("CENSORED fits further distributions", "[proc_describe][gaps]") {
    const auto db = book({{"D", kDistance}, {"C", kCensored}});
    // Maxima of the censored likelihood found by SciPy (Nelder-Mead on scipy.stats distributions)
    const std::vector<std::pair<const char*, double>> expected = {{"BirnbaumSaunders", -124.733447}, {"Cauchy", -127.524630},
        {"InverseGaussian", -124.791308}, {"Laplace", -125.226293}, {"FoldedNormal", -124.218716}, {"GeneralizedLogistic", -124.360703},
        {"ExtremeValue", -124.369153}, {"Gamma", -124.281516}, {"Loglogistic", -124.365440}, {"Uniform", -124.325718}};
    for (const auto& [dist, ll] : expected) {
        INFO(dist);
        const auto r = run("CENSORED", db, {{"Data", "D"}, {"Censor", "C"}}, {{"distribution", dist}});
        REQUIRE(r.has_value());
        CHECK(r->scalars.at("log_likelihood") == Approx(ll).margin(1e-4));
    }
}

TEST_CASE("CENSORED every pane, Type I and II, simulated P-values", "[proc_describe][gaps]") {
    std::vector<double> x = {1.1, 2.3, 2.9, 3.4, 3.8, 4.2, 4.9, 5.5, 5.5, 5.5}, c = {0, 0, 0, 0, 0, 0, 0, 1, 1, 1};
    const auto db = book({{"x", x}, {"c", c}});
    for (const char* type : {"Random", "TypeI", "TypeII"}) {
        const json o = {{"distribution", "Normal"}, {"also_fit", "Weibull, Gamma"}, {"censoring_type", type}, {"gof_simulations", 200}};
        const auto r = run_panes("CENSORED", db, {{"Data", "x"}, {"Censor", "c"}}, o);
        INFO(type);
        REQUIRE(r.has_value());
        const double p = r->scalars.at("ks_pvalue_simulated");
        CHECK(p > 0.0);
        CHECK(p <= 1.0);
        for (const char* key : {"histogram", "quantile_plot", "qq_plot", "functions_plot"}) CHECK(plot(*r, key) != nullptr);
        // The simulation is reproducible.
        const auto again = run_panes("CENSORED", db, {{"Data", "x"}, {"Censor", "c"}}, o);
        CHECK(again->scalars.at("ks_pvalue_simulated") == p);
    }
    // Unequal censored values cannot be Type I.
    c[2] = 1;
    CHECK_FALSE(run("CENSORED", book({{"x", x}, {"c", c}}), {{"Data", "x"}, {"Censor", "c"}}, {{"censoring_type", "TypeI"}}).has_value());
}

TEST_CASE("CENSOREDONEVAR nonparametric statistics and fitted distributions", "[proc_describe][gaps]") {
    const auto db = book({{"L", kLower}, {"U", kUpper}});
    const Inputs in = {{"Data", "L"}, {"Upper", "U"}};
    const auto r = run("CENSOREDONEVAR", db, in, {{"distribution", "Lognormal"}});
    REQUIRE(r.has_value());
    // Distribution Fitting (Arbitrarily Censored Data): mean, standard deviation and standard error
    CHECK(r->scalars.at("kmt_mean") == Approx(33.5093).margin(1e-3));
    CHECK(r->scalars.at("kmt_sd") == Approx(15.9286).margin(1e-3));
    CHECK(r->scalars.at("kmt_se") == Approx(2.34855).margin(1e-3));
    const auto* t = r->find_table("nonparametric");
    REQUIRE(t);
    const std::vector<std::pair<double, double>> cdf = {{4, 0}, {6, .0463468}, {7, .0797102}, {11, .168378}, {24, .23913},
                                                        {33, .331776}, {38, .413562}, {46, .534442}};
    std::size_t found = 0;
    for (const auto& row : t->rows) {
        for (const auto& [x, p] : cdf) {
            if (num(row[0]) != x) continue;
            CHECK(num(row[1]) == Approx(p).margin(2e-6));
            ++found;
        }
    }
    CHECK(found == cdf.size());
    // R survival::survreg, interval2
    CHECK(r->scalars.at("fit_mu_log") == Approx(3.750332671).margin(1e-4));
    CHECK(r->scalars.at("fit_sigma_log") == Approx(1.308045242).margin(1e-4));
    CHECK(r->scalars.at("fit_log_likelihood") == Approx(-64.734898685).margin(1e-6));
    // Maxima found by SciPy
    const std::vector<std::pair<const char*, double>> expected = {{"BirnbaumSaunders", -64.7909710}, {"Cauchy", -76.1274620},
        {"FoldedNormal", -64.7541676}, {"Gamma", -64.7250418}, {"GeneralizedGamma", -64.7013811}, {"HalfNormal", -64.7561256},
        {"InverseGaussian", -65.1373570}, {"Laplace", -72.6081688}, {"ExtremeValue", -68.0530103}, {"SmallestExtremeValue", -71.7132259},
        {"Logistic", -70.7482105}, {"Maxwell", -77.4519084}, {"Rayleigh", -69.3478559}, {"Exponential", -64.8694482}, {"Normal", -69.6580450}};
    for (const auto& [dist, ll] : expected) {
        INFO(dist);
        const auto f = run("CENSOREDONEVAR", db, in, {{"distribution", dist}});
        REQUIRE(f.has_value());
        CHECK(f->scalars.at("fit_log_likelihood") == Approx(ll).margin(1e-5));
    }
    // The generalized logistic likelihood rises for ever towards the largest extreme value distribution, and the
    // exponential power likelihood towards the uniform distribution.
    CHECK_FALSE(run("CENSOREDONEVAR", db, in, {{"distribution", "GeneralizedLogistic"}}).has_value());
    CHECK_FALSE(run("CENSOREDONEVAR", db, in, {{"distribution", "ExponentialPower"}}).has_value());
}

TEST_CASE("CENSOREDONEVAR bootstrap, Efron correction, shading and every pane", "[proc_describe][gaps]") {
    const auto db = book({{"L", kLower}, {"U", kUpper}});
    const json o = {{"distribution", "Weibull"}, {"bootstrap", true}, {"bootstrap_samples", 200}, {"confidence_level", 90.0},
                    {"shade_lower", 10.0}, {"shade_upper", 30.0}};
    const auto r = run_panes("CENSOREDONEVAR", db, {{"Data", "L"}, {"Upper", "U"}}, o);
    REQUIRE(r.has_value());
    for (const char* key : {"observations_plot", "distribution_plot", "box_plot", "qq_plot", "cdf_plot", "survival_plot"}) {
        INFO(key);
        CHECK(plot(*r, key) != nullptr);
    }
    const auto* t = r->find_table("nonparametric");
    REQUIRE(t);
    REQUIRE(t->headers.size() == 5);
    for (const auto& row : t->rows) {
        CHECK(num(row[3]) <= num(row[2]) + 1e-9);
        CHECK(num(row[4]) >= num(row[2]) - 1e-9);
    }
    const auto weibull = [&](double x) { return 1.0 - std::exp(-std::pow(x / r->scalars.at("fit_scale"), r->scalars.at("fit_shape"))); };
    CHECK(r->scalars.at("shaded_area") == Approx(weibull(30) - weibull(10)).epsilon(1e-9));

    // One left-censored value at 4: its probability 1/4 lies at 4 (Efron), or evenly between 0 and 4.
    const auto small = book({{"x", {4, 5, 6, 7}}, {"c", {-1, 0, 0, 0}}});
    const auto on = run("CENSOREDONEVAR", small, {{"Data", "x"}, {"Censor", "c"}});
    const auto off = run("CENSOREDONEVAR", small, {{"Data", "x"}, {"Censor", "c"}}, {{"efron_correction", false}});
    REQUIRE(on.has_value());
    REQUIRE(off.has_value());
    CHECK(on->scalars.at("kmt_mean") == Approx(22.0 / 4.0));
    CHECK(off->scalars.at("kmt_mean") == Approx(20.0 / 4.0));
}

// ---- Uncensored fitting --------------------------------------------------------

TEST_CASE("DISTFIT goodness of fit, normality tests and further distributions", "[proc_describe][gaps]") {
    const auto db = book({{"ppm", kUranium}});
    const auto r = run_panes("DISTFIT", db, {{"Data", "ppm"}},
                             {{"distribution", "Lognormal"}, {"also_fit", "Weibull, InverseGaussian"}, {"gof_simulations", 4000}});
    REQUIRE(r.has_value());
    // NumPy; A^2 and W^2 also by scipy.stats.goodness_of_fit and cramervonmises
    const std::vector<std::pair<const char*, double>> stats = {{"Kolmogorov-Smirnov D+", .106497212}, {"Kolmogorov-Smirnov D-", .139626050},
        {"Kolmogorov-Smirnov D", .139626050}, {"Kuiper V", .246123262}, {"Cramer-von Mises W^2", .029208928}, {"Watson U^2", .029204285},
        {"Anderson-Darling A^2", .186338787}};
    for (const auto& [test, value] : stats) {
        INFO(test);
        const auto* row = row2(*r, "goodness_of_fit", "Lognormal", test);
        REQUIRE(row);
        CHECK(num((*row)[2]) == Approx(value).margin(1e-6));
    }
    // 100000 samples simulated in NumPy: 0.76773, standard error of this test's 4000 samples 0.0067
    CHECK(r->scalars.at("ks_pvalue_simulated") == Approx(0.76773).margin(0.03));
    // NumPy: 10 equiprobable classes, 7 d.f.
    CHECK(r->scalars.at("gof_chi2") == Approx(6.3333333));
    CHECK(r->scalars.at("gof_chi2_pvalue") == Approx(0.5014108736));
    const auto* w = row(*r, "fitted", "Weibull");
    REQUIRE(w);
    CHECK(num((*w)[2]) == Approx(-37.61232773).margin(1e-6));  // scipy.stats.weibull_min.fit
    const auto* ig = row(*r, "fitted", "Inverse Gaussian");
    REQUIRE(ig);
    CHECK(num((*ig)[2]) == Approx(-36.79877210).margin(1e-6));  // scipy.stats.invgauss.fit

    const auto g = run("DISTFIT", db, {{"Data", "ppm"}}, {{"distribution", "InverseGaussian"}});
    REQUIRE(g.has_value());
    CHECK(g->scalars.at("best_ll") == Approx(-36.79877210).margin(1e-6));
    const auto p = run_panes("DISTFIT", book({{"n", {0, 1, 1, 2, 2, 2, 3, 3, 4, 6}}}), {{"Data", "n"}}, {{"distribution", "Poisson"}});
    REQUIRE(p.has_value());
    CHECK(num(p->find_table("parameters")->rows[0][1]) == Approx(2.4));
    CHECK(p->scalars.count("best_ks") == 0);
}

// ---- Transformations -----------------------------------------------------------

TEST_CASE("BOXCOXREG one-sided bounds, shading and saved limits", "[proc_describe][gaps]") {
    const auto db = book({{"A", kAge}, {"Y", kPlasma}});
    const json base = {{"optimize", false}, {"power", -0.5}, {"confidence_level", 95.0}, {"forecast_at", "0, 2.5"}};
    json o = base;
    o["limit_type"] = "Upper";
    const auto up = run("BOXCOXREG", db, {{"Y", "Y"}, {"X", "A"}}, o);
    REQUIRE(up.has_value());
    const auto* t = up->find_table("forecasts");
    REQUIRE(t->headers.size() == 4);
    // NumPy regression of the transformed values with scipy.stats.t.ppf(0.95, 23)
    CHECK(num(t->rows[0][1]) == Approx(13.920267121).epsilon(1e-8));
    CHECK(num(t->rows[0][2]) == Approx(19.584966760).epsilon(1e-8));
    CHECK(num(t->rows[0][3]) == Approx(15.468643057).epsilon(1e-8));
    CHECK(num(t->rows[1][2]) == Approx(9.320550391).epsilon(1e-8));
    CHECK(saved(*up, "prediction_lower") == nullptr);
    REQUIRE(saved(*up, "prediction_upper"));
    CHECK(saved(*up, "prediction_upper")->numeric[0] == Approx(19.584966760).epsilon(1e-8));
    o["limit_type"] = "Lower";
    const auto low = run("BOXCOXREG", db, {{"Y", "Y"}, {"X", "A"}}, o);
    CHECK(num(low->find_table("forecasts")->rows[0][2]) == Approx(10.399957206).epsilon(1e-8));
    CHECK(num(low->find_table("forecasts")->rows[0][3]) == Approx(12.593251852).epsilon(1e-8));
    REQUIRE(saved(*low, "mean_lower"));
    CHECK(saved(*low, "mean_lower")->numeric[4] == Approx(12.593251852).epsilon(1e-8));

    o = base;
    o["shade_limits"] = true;
    o["confidence_limits"] = false;
    o["x_resolution"] = 11;
    const auto s = run("BOXCOXREG", db, {{"Y", "Y"}, {"X", "A"}}, o);
    const auto* p = plot(*s, "fitted_plot");
    REQUIRE(p);
    std::size_t bands = 0;
    for (const auto& series : p->series) {
        CHECK(series.name.find("Confidence") == std::string::npos);
        if (series.lower.empty()) continue;
        ++bands;
        CHECK(series.x.size() == 11);
        CHECK(series.lower.size() == series.y.size());
        CHECK(series.upper.size() == series.y.size());
    }
    CHECK(bands == 1);
    o["limit_type"] = "sideways";
    CHECK_FALSE(run("BOXCOXREG", db, {{"Y", "Y"}, {"X", "A"}}, o).has_value());
}

TEST_CASE("Skewness and kurtosis plots of BOXCOXREG and POWERTRANS", "[proc_describe][gaps]") {
    const auto value = [](const st::engine::PlotSpec& p, const char* series, double x) {
        for (const auto& s : p.series) {
            if (s.name != series) continue;
            for (std::size_t i = 0; i < s.x.size(); ++i) {
                if (std::abs(s.x[i] - x) < 1e-9) return s.y[i];
            }
        }
        return kMissing;
    };
    const auto db = book({{"A", kAge}, {"Y", kPlasma}});
    // scipy.stats.skewtest and kurtosistest of the regression residuals, and of the transformed values
    const auto reg = run_panes("BOXCOXREG", db, {{"Y", "Y"}, {"X", "A"}}, json::object(), {"skewness_kurtosis_plot"});
    REQUIRE(reg.has_value());
    REQUIRE(reg->plots.size() == 1);
    CHECK(value(reg->plots[0], "skewness", -2.0) == Approx(-1.7105491815).epsilon(1e-8));
    CHECK(value(reg->plots[0], "kurtosis", 1.0) == Approx(3.4092564095).epsilon(1e-8));
    CHECK(reg->plots[0].ref_lines.size() == 6);  // -2, 0, 2, power and its limits
    const auto pow = run_panes("POWERTRANS", db, {{"Data", "Y"}}, json::object(), {"skewness_kurtosis_plot"});
    REQUIRE(pow.has_value());
    CHECK(value(pow->plots.at(0), "skewness", 2.0) == Approx(4.0086555554).epsilon(1e-8));
    CHECK(value(pow->plots.at(0), "kurtosis", 2.0) == Approx(3.3930557736).epsilon(1e-8));
    // Tests for Normality at power 1 use the data themselves: scipy.stats.skewtest and kurtosistest
    const auto one = run("POWERTRANS", db, {{"Data", "Y"}}, {{"optimize", false}, {"power", 1.0}});
    CHECK(one->scalars.at("normality_skewness") == Approx(2.6560869845).epsilon(1e-8));
    CHECK(one->scalars.at("normality_kurtosis") == Approx(1.9404276611).epsilon(1e-8));
    // Too few values for the tests: no curve, no P-value.
    const auto few = run_panes("POWERTRANS", book({{"Y", {1, 2, 4, 9}}}), {{"Data", "Y"}});
    REQUIRE(few.has_value());
    CHECK(plot(*few, "skewness_kurtosis_plot")->series.empty());
    CHECK(few->scalars.count("normality_skewness_pvalue") == 0);
}

// ---- Probability distributions -------------------------------------------------

TEST_CASE("PROBDIST several parameter sets", "[proc_describe][gaps]") {
    // Probability Distributions, Inverse CDF table: normal with mean 10 and sigma 1, 2, 3
    const auto r = run("PROBDIST", {}, {}, {{"param1", 10}, {"param2", 1}, {"parameter_sets", "10,2; 10,3"}, {"p_values", "0.01, 0.1, 0.5, 0.9, 0.99"},
                                            {"x_values", "10.5"}});
    REQUIRE(r.has_value());
    const auto* t = r->find_table("inverse_cdf");
    REQUIRE(t);
    REQUIRE(t->rows.size() == 5);
    CHECK(num(t->rows[0][1]) == Approx(7.67365).margin(2e-5));
    CHECK(num(t->rows[0][2]) == Approx(5.3473).margin(2e-5));
    CHECK(num(t->rows[0][3]) == Approx(3.02094).margin(3e-5));
    CHECK(num(t->rows[3][3]) == Approx(13.8447).margin(5e-5));
    CHECK(num(r->find_table("cumulative")->rows[0][2]) == Approx(0.691464).margin(5e-6));
    // Discrete: the lower tail excludes the value itself. Binomial(5, 1/2) at 2: 6/32, 10/32, 16/32
    const auto b = run("PROBDIST", {}, {}, {{"distribution", "Binomial"}, {"param1", 5}, {"param2", 0.5}, {"x_values", "2"}});
    REQUIRE(b.has_value());
    const auto& c = b->find_table("cumulative")->rows;
    CHECK(num(c[0][2]) == Approx(6.0 / 32.0));
    CHECK(num(c[1][2]) == Approx(10.0 / 32.0));
    CHECK(num(c[2][2]) == Approx(16.0 / 32.0));
    for (const char* bad : {"10,0", "1,2,3", "x", "1,1;1,1;1,1;1,1;1,1"}) {
        CHECK_FALSE(run("PROBDIST", {}, {}, {{"parameter_sets", bad}}).has_value());
    }
    // One distribution and one value: only the tables shown before.
    CHECK(run("PROBDIST", {}, {})->find_table("cumulative") == nullptr);
}

TEST_CASE("PROBDIST hazard, survivor functions and random numbers", "[proc_describe][gaps]") {
    const auto hazard = [](const json& o) {
        const auto r = run_panes("PROBDIST", {}, {}, o, {"hazard_plot", "log_survivor_plot", "survivor_plot"});
        REQUIRE(r.has_value());
        REQUIRE(r->plots.size() == 3);
        return *r;
    };
    // The hazard of the exponential distribution is constant, and log S(x) = -x / mean or -rate x.
    const auto e = hazard({{"distribution", "Exponential"}, {"param1", 2.0}});
    const auto& h = plot(e, "hazard_plot")->series.at(0);
    const auto& ls = plot(e, "log_survivor_plot")->series.at(0);
    for (std::size_t i = 0; i < h.x.size(); i += 20) {
        CHECK(h.y[i] == Approx(h.y[0]));
        CHECK(ls.y[i] == Approx(-h.y[0] * ls.x[i]).margin(1e-9));
    }
    // Geometric distribution: p(x + 1) / P(X > x) = p for every x.
    const auto g = hazard({{"distribution", "Geometric"}, {"param1", 0.3}});
    for (double y : plot(g, "hazard_plot")->series.at(0).y) CHECK(y == Approx(0.3));

    const json o = {{"param1", 10}, {"param2", 2}, {"parameter_sets", "0,1"}, {"random_size", 20000}, {"seed", 7}};
    const auto r = run("PROBDIST", {}, {}, o);
    REQUIRE(saved(*r, "random"));
    REQUIRE(saved(*r, "random_2"));
    const auto& x = saved(*r, "random")->numeric;
    REQUIRE(x.size() == 20000);
    const double mean = std::accumulate(x.begin(), x.end(), 0.0) / 20000.0;
    double ss = 0.0;
    for (double v : x) ss += (v - mean) * (v - mean);
    CHECK(mean == Approx(10.0).margin(5.0 * 2.0 / std::sqrt(20000.0)));
    CHECK(std::sqrt(ss / 19999.0) == Approx(2.0).margin(5.0 * 2.0 / std::sqrt(40000.0)));
    CHECK(saved(*run("PROBDIST", {}, {}, o), "random")->numeric == x);
}

// ---- Numeric summaries ---------------------------------------------------------

TEST_CASE("ONEVAR percentile limits reproduce the spec", "[proc_describe][gaps]") {
    const auto db = book({{"T", body_temperature()}});
    const auto r = run("ONEVAR", db, {{"Data", "T"}},
                       {{"percentile_limits", true}, {"confidence_level", 95.0}, {"percentile_list", "1, 5, 10, 25, 50, 75, 90, 95, 99"}});
    REQUIRE(r.has_value());
    const auto& rows = r->find_table("percentiles")->rows;
    const std::vector<std::array<double, 3>> spec = {{96.4, 96.2713, 96.7643}, {97.0, 96.829, 97.2211}, {97.25, 97.1232, 97.4677},
        {97.8, 97.6062, 97.8882}, {98.3, 98.1222, 98.3762}, {98.7, 98.6102, 98.8922}, {99.1, 99.0308, 99.3753}, {99.3, 99.2774, 99.6695},
        {100.0, 99.7342, 100.227}};
    REQUIRE(rows.size() == spec.size());
    for (std::size_t i = 0; i < spec.size(); ++i) {
        for (std::size_t j = 0; j < 3; ++j) CHECK(num(rows[i][j + 1]) == Approx(spec[i][j]).margin(6e-4));
    }
    const auto one = run("ONEVAR", db, {{"Data", "T"}}, {{"percentile_limits", true}, {"interval_type", "lower"}, {"percentile_list", "50"}});
    CHECK(one->find_table("percentiles")->headers.size() == 3);
    CHECK(num(one->find_table("percentiles")->rows[0][2]) > 98.1222);
    for (const char* bad : {"101", "-1", "abc"}) CHECK_FALSE(run("ONEVAR", db, {{"Data", "T"}}, {{"percentile_list", bad}}).has_value());
    CHECK(run("ONEVAR", db, {{"Data", "T"}})->find_table("percentiles")->headers.size() == 2);
    REQUIRE(saved(*r, "percentiles"));
    CHECK(saved(*r, "percentiles")->numeric.size() == 9);
    const auto* cum = saved(*r, "cum_frequencies");
    REQUIRE(cum);
    CHECK(cum->numeric.back() == 130.0);
    CHECK(saved(*r, "statistics")->numeric.size() == saved(*r, "statistic_labels")->text.size());
}

TEST_CASE("OUTLIERS estimates and studentized deleted values reproduce the spec", "[proc_describe][gaps]") {
    const auto r = run_panes("OUTLIERS", book({{"T", body_temperature()}}), {{"Data", "T"}}, {{"confidence_level", 95.0}, {"normality_chi2", true}});
    REQUIRE(r.has_value());
    const auto& e = r->find_table("estimates")->rows;
    const std::vector<double> estimate = {98.2492, 98.3, 98.2714, 98.25, .733183, .74129, .714878, .708916};
    for (std::size_t i = 0; i < estimate.size(); ++i) CHECK(num(e[i][1]) == Approx(estimate[i]).epsilon(1e-6));
    CHECK(num(e[8][2]) == Approx(98.122).margin(5e-4));
    CHECK(num(e[8][3]) == Approx(98.3765).margin(5e-5));
    CHECK(num(e[9][2]) == Approx(98.1032).margin(5e-5));
    CHECK(num(e[9][3]) == Approx(98.3968).margin(5e-5));
    const auto& x = r->find_table("extremes")->rows;
    REQUIRE(x.size() == 11);
    const std::vector<std::array<double, 4>> spec = {{96.3, -2.65859, -2.74567, -2.698}, {96.4, -2.52219, -2.59723, -2.5631},
        {96.7, -2.11302, -2.15912, -2.1584}, {96.7, -2.11302, -2.15912, -2.1584}, {96.8, -1.97663, -2.01521, -2.0235}, {},
        {99.4, 1.56955, 1.59096, 1.4839}, {99.5, 1.70594, 1.7323, 1.6188}, {99.9, 2.25151, 2.30628, 2.1584},
        {100.0, 2.3879, 2.45231, 2.2933}, {100.8, 3.47903, 3.67021, 3.3725}};
    for (std::size_t i = 0; i < spec.size(); ++i) {
        if (i == 5) continue;  // "..."
        for (std::size_t j = 0; j < 4; ++j) CHECK(num(x[i][j + 1]) == Approx(spec[i][j]).margin(6e-6));
    }
    CHECK(r->scalars.at("normality_chi2") == Approx(54.0154).margin(1e-4));
    CHECK(r->scalars.at("normality_chi2_pvalue") == Approx(0.000424234).margin(1e-8));
    // scipy.stats.skewtest and kurtosistest
    CHECK(r->scalars.at("normality_skewness") == Approx(-0.02137049143).epsilon(1e-7));
    CHECK(r->scalars.at("normality_kurtosis") == Approx(1.64418512808).epsilon(1e-7));
}

TEST_CASE("OUTLIERS saved columns", "[proc_describe][gaps]") {
    // Deleting 10 leaves 1, 1, 1: no variation, so its deleted value is not computable.
    const auto r = run("OUTLIERS", book({{"x", {1, 1, kMissing, 1, 10, 50}}}), {{"Data", "x"}}, {{"trimming", 25.0}}, {5});
    REQUIRE(r.has_value());
    const auto& del = saved(*r, "studentized_deleted")->numeric;
    REQUIRE(del.size() == 6);
    CHECK(std::isnan(del[4]));
    CHECK(del[0] == Approx((1.0 - 4.0) / std::sqrt(27.0)));  // the others: 1, 1, 10
    const auto& w = saved(*r, "winsorized")->numeric;
    CHECK(w[4] == 1.0);
    CHECK(std::isnan(w[2]));
    CHECK(saved(*r, "select_flags")->numeric == std::vector<double>{1, 1, 1, 1, 1, 0});
}

TEST_CASE("MULTVAR pairwise deletion and saved matrices", "[proc_describe][gaps]") {
    const double na = kMissing;
    const auto db = book({{"a", {1, 2.5, 3, na, 5.5, 6, 7.2, 8}}, {"b", {2, 1, 4, 3.5, na, 7, 6, 9.5}}, {"c", {9, 7.5, na, 6, 5, 3, 4.4, 1}}});
    const auto r = run_panes("MULTVAR", db, {{"Data", "a, b, c"}}, {{"data_inclusion", "AllData"}});
    REQUIRE(r.has_value());
    const auto check = [&](const char* key, const std::vector<double>& expected) {
        INFO(key);
        REQUIRE(saved(*r, key));
        const auto& v = saved(*r, key)->numeric;
        REQUIRE(v.size() == expected.size());
        for (std::size_t i = 0; i < v.size(); ++i) CHECK(v[i] == Approx(expected[i]).margin(1e-6));
    };
    // pandas DataFrame.corr, cov and corr("spearman"), which delete pairwise; NumPy inverse for the partial correlations
    check("correlations", {1, .914760, -.941905, .914760, 1, -.963333, -.941905, -.963333, 1});
    check("covariances", {6.812857, 8.301667, -7.513333, 8.301667, 8.821429, -9.190000, -7.513333, -9.190000, 7.249048});
    check("rank_correlations", {1, .885714, -.942857, .885714, 1, -.942857, -.942857, -.942857, 1});
    check("partial_correlations", {1, .08201778, -.55985947, .08201778, 1, -.74959822, -.55985947, -.74959822, 1});
    CHECK(saved(*r, "variable_names")->text == std::vector<std::string>{"a", "b", "c"});
    const auto& p = r->find_table("pearson")->rows;
    CHECK(num(p[1][1]) == 7.0);
    CHECK(num(p[1][2]) == 6.0);
    CHECK(num(p[2][2]) == Approx(0.0105892324));  // t test with 4 d.f. (SciPy)
    CHECK(num(r->find_table("summary")->rows[1][1]) == 7.0);
    CHECK(num(r->find_table("kendall")->rows[0][2]) == Approx(0.7333333333));

    // Complete cases remain the default: 5 rows.
    CHECK(run("MULTVAR", db, {{"Data", "a, b, c"}})->scalars.at("complete_cases") == 5.0);
    const auto k = run("MULTVAR", db, {{"Data", "a, b, c"}}, {{"data_inclusion", "AllData"}, {"rank_method", "Kendall"}});
    CHECK(saved(*k, "rank_correlations")->numeric[1] == Approx(0.7333333333));
}

TEST_CASE("MULTVAR with variables that never occur together, and plot order", "[proc_describe][gaps]") {
    const double na = kMissing;
    const auto apart = book({{"a", {1, 2, 4, na, na, na}}, {"b", {na, na, na, 3, 1, 2}}, {"c", {1, 3, 2, 5, 4, 7}}});
    for (const char* order : {"Input", "FirstEigenvector", "FirstTwoEigenvectors"}) {
        const auto r = run_panes("MULTVAR", apart, {{"Data", "a, b, c"}},
                                 {{"data_inclusion", "AllData"}, {"plot_order", order}, {"plot_correlation", "Partial"}});
        REQUIRE(r.has_value());
        CHECK(std::isnan(saved(*r, "correlations")->numeric[1]));
        CHECK(blank(r->find_table("pearson")->rows[2][2]));
    }
    // Two unrelated pairs of variables: ordering by eigenvectors puts the members of a pair next to each other.
    const auto db = book({{"p", {1, 2, 3, 4, 5, 6, 7, 8}}, {"u", {5, 1, 4, 2, 2, 4, 1, 5}}, {"q", {1, 2.1, 2.9, 4.2, 5, 6.1, 7, 8.2}},
                          {"v", {5, 1.2, 4, 2.1, 2, 4.1, 1, 5}}});
    const auto r = run("MULTVAR", db, {{"Data", "p, u, q, v"}}, {{"plot_order", "FirstTwoEigenvectors"}});
    const auto& labels = plot(*r, "heatmap")->row_labels;
    REQUIRE(labels.size() == 4);
    const auto at = [&](const char* s) { return std::find(labels.begin(), labels.end(), s) - labels.begin(); };
    CHECK(std::abs(at("p") - at("q")) == 1);
    CHECK(std::abs(at("u") - at("v")) == 1);
}

// ---- Groups, tables and saved results ------------------------------------------

TEST_CASE("ROWSTATS and SUBSET means tables", "[proc_describe][gaps]") {
    // Rowwise Statistics: gage study data of parts 1 and 2 with their 95% confidence limits
    const std::vector<std::vector<double>> part = {{.29, .41, .64, .08, .25, .07, .04, -.11, -.15}, {-.56, -.68, -.58, -.47, -1.22, -.68, -1.38, -1.13, -.96}};
    std::vector<std::pair<std::string, std::vector<double>>> cols;
    Inputs in = {{"Data", ""}};
    std::vector<double> y, g;
    for (std::size_t j = 0; j < 9; ++j) {
        cols.push_back({"m" + std::to_string(j + 1), {part[0][j], part[1][j]}});
        in["Data"] += (j ? ", m" : "m") + std::to_string(j + 1);
        for (int i : {0, 1}) {
            y.push_back(part[static_cast<std::size_t>(i)][j]);
            g.push_back(i + 1);
        }
    }
    const std::vector<std::array<double, 4>> spec = {{.168889, .0845814, -.0261566, .363934}, {-.851111, .109765, -1.10423, -.597991}};
    const auto r = run_panes("ROWSTATS", book(cols), in, {{"confidence_level", 95.0}});
    REQUIRE(r.has_value());
    const auto s = run_panes("SUBSET", book({{"y", y}, {"g", g}}), {{"Data", "y"}, {"Group", "g"}},
                             {{"confidence_level", 95.0}, {"intervals", "ConfidenceLimits"}, {"percentile_list", "50"}});
    REQUIRE(s.has_value());
    for (const auto* out : {&*r, &*s}) {
        const auto& rows = out->find_table("means_table")->rows;
        REQUIRE(rows.size() == 3);
        for (std::size_t i = 0; i < 2; ++i) {
            for (std::size_t j = 0; j < 4; ++j) CHECK(num(rows[i][j + 2]) == Approx(spec[i][j]).margin(1e-6).epsilon(5e-6));
        }
        for (const char* key : {"scatterplot", "means_plot", "median_plot", "sigma_plot", "range_plot", "percentile_plot"}) {
            CHECK(plot(*out, key) != nullptr);
        }
    }
    CHECK(saved(*r, "data_column")->numeric.size() == 18);
    CHECK(saved(*r, "code_column")->numeric[9] == 2.0);
    CHECK(num(s->find_table("percentiles")->rows[0][2]) == Approx(0.08));
    // Standard error intervals by default (Subset Analysis)
    const auto d = run("SUBSET", book({{"y", y}, {"g", g}}), {{"Data", "y"}, {"Group", "g"}});
    CHECK(num(d->find_table("means_table")->rows[0][4]) == Approx(.168889 - .0845814).margin(1e-6));
}

TEST_CASE("TABULATION and CROSSTABS save their frequencies", "[proc_describe][gaps]") {
    const auto t = run_panes("TABULATION", book({}, {{"s", {"b", "a", "b", "c"}}}), {{"Data", "s"}});
    REQUIRE(t.has_value());
    CHECK(saved(*t, "labels")->text == std::vector<std::string>{"a", "b", "c"});
    CHECK(saved(*t, "frequencies")->numeric == std::vector<double>{1, 2, 1});
    CHECK(plot(*t, "piechart") != nullptr);
    const auto c = run("CROSSTABS", book({}, {{"r", {"x", "x", "y", "y", "y"}}, {"c", {"p", "q", "q", "q", "p"}}}), {{"RowVar", "r"}, {"ColVar", "c"}});
    REQUIRE(c.has_value());
    CHECK(saved(*c, "cell_frequencies")->numeric == std::vector<double>{1, 1, 1, 2});
    CHECK(saved(*c, "matrix_2")->numeric == std::vector<double>{1, 2});
    CHECK(saved(*c, "matrix_3") == nullptr);
}

// ---- Every pane on odd data ----------------------------------------------------

TEST_CASE("Every declared pane survives odd data", "[proc_describe][gaps]") {
    const double na = kMissing;
    const std::vector<std::vector<double>> odd = {
        {}, {3}, {1, 2}, {5, 5, 5, 5}, {1, 2, 3}, {na, na, na, na}, {1, na, 3, na, 9, 2, 5, 5, 5}, {-3, -2, -1, 0, 1, 2, 3, 4, 100},
        {1e-9, 2e-9, 5e-9, 3e-9, 9e-9, 4e-9}, {1e9, 1e9 + 1, 1e9 + 2, 1e9 + 5, 1e9 + 9, 1e9 + 3}, {0, 0, 0, 0, 0, 0, 0, 0, 0, 1}};
    const std::vector<std::pair<std::string, Inputs>> runs = {
        {"ONEVAR", {{"Data", "x"}}}, {"MULTVAR", {{"Data", "x, y, z"}}}, {"TABULATION", {{"Data", "x"}}}, {"ROWSTATS", {{"Data", "x, y, z"}}},
        {"SUBSET", {{"Data", "x"}, {"Group", "z"}}}, {"CROSSTABS", {{"RowVar", "x"}, {"ColVar", "z"}}}, {"OUTLIERS", {{"Data", "x"}}},
        {"TOLERANCE", {{"Data", "x"}}}, {"DISTFIT", {{"Data", "x"}}}, {"CENSORED", {{"Data", "x"}}}, {"CENSOREDONEVAR", {{"Data", "x"}}},
        {"BOXCOXREG", {{"Y", "x"}, {"X", "y"}}}, {"POWERTRANS", {{"Data", "x"}}}, {"MIXTURE_UNIV", {{"Data", "x"}}},
        {"MIXTURE_NONNORM", {{"Data", "x"}}}, {"MIXTURE_BIV", {{"X", "x"}, {"Y", "y"}}}};
    for (const auto& x : odd) {
        std::vector<double> y(x), z(x.size());
        std::reverse(y.begin(), y.end());
        for (std::size_t i = 0; i < z.size(); ++i) z[i] = static_cast<double>(i % 2);
        const auto db = book({{"x", x}, {"y", y}, {"z", z}});
        for (const auto& [id, in] : runs) {
            INFO(id << " on data set " << (&x - odd.data()));
            json o = json::object();
            if (id == "MULTVAR") o = {{"data_inclusion", "AllData"}, {"plot_order", "FirstTwoEigenvectors"}, {"plot_correlation", "Partial"}};
            if (id == "CENSOREDONEVAR") o = {{"distribution", "Normal"}, {"bootstrap", true}, {"bootstrap_samples", 100}, {"efron_correction", false}};
            if (id == "ONEVAR") o = {{"percentile_limits", true}};
            if (id == "BOXCOXREG") o = {{"shade_limits", true}, {"residual_type", "Studentized"}};
            if (id.starts_with("MIXTURE")) o = {{"components", 3}, {"max_components", 3}};
            const auto r = run_panes(id, db, in, o);
            if (!r.has_value()) {
                CHECK_FALSE(r.error().message.empty());
                continue;
            }
            for (const auto& [key, v] : r->scalars) {
                INFO(key);
                CHECK_FALSE(std::isnan(v));
            }
            // Item keys are unique, declared, and no plot has unequal coordinates.
            std::set<std::string> declared, seen;
            for (const auto& item : registry().find(id)->save_items()) declared.insert(item.key);
            for (const auto& s : r->saveable_columns) {
                INFO(s.key);
                CHECK(seen.insert(s.key).second);
                CHECK(declared.count(s.key) == 1);
            }
            for (const auto& p : r->plots) {
                for (const auto& s : p.series) CHECK(s.x.size() == s.y.size());
            }
        }
    }
}

TEST_CASE("Long computations stop when cancelled", "[proc_describe][gaps]") {
    const auto cancelled = [](const std::string& id, const st::model::DataBook& db, const Inputs& in, const json& options) {
        st::engine::ProcedureRequest req;
        req.inputs = in;
        req.options = options;
        st::core::JobContext job;
        int calls = 0;
        job.set_progress_callback([&](double, std::string_view) {
            if (++calls == 3) job.request_cancel();
        });
        try {
            const auto r = registry().find(id)->run(db, req, job);
            return !r.has_value() && r.error().code == st::core::ErrorCode::Cancelled;
        } catch (const st::core::CancelledError&) {
            return true;
        }
    };
    CHECK(cancelled("CENSORED", book({{"D", kDistance}, {"C", kCensored}}), {{"Data", "D"}, {"Censor", "C"}}, {{"gof_simulations", 10000}}));
    CHECK(cancelled("CENSOREDONEVAR", book({{"L", kLower}, {"U", kUpper}}), {{"Data", "L"}, {"Upper", "U"}}, {{"bootstrap", true}, {"bootstrap_samples", 20000}}));
    CHECK(cancelled("DISTFIT", book({{"x", kUranium}}), {{"Data", "x"}}, {{"gof_simulations", 10000}}));
}

// --- Second pass --------------------------------------------------------------

// Twenty values for the comparisons with SciPy 1.16 and the R package tolerance 3.0.0.
const std::vector<double> kTwenty = {12.3, 8.1, 15.7, 9.9, 22.4, 5.2, 11.8, 30.1, 7.6, 18.3, 13.2, 10.4, 6.9, 16.5, 25.7, 9.1, 14.8, 12.9, 8.8, 19.6};

TEST_CASE("CENSORED fits the added distributions like SciPy", "[proc_describe][gaps]") {
    // Expected values: scipy.optimize over scipy.stats log-likelihoods with several starts.
    std::vector<double> cut, code, shifted;
    for (double v : kTwenty) {
        cut.push_back(std::min(v, 18.0));
        code.push_back(v > 18.0 ? 1.0 : 0.0);
        shifted.push_back(v - 12.0);
    }
    const std::vector<double> su = {3.95, 6.16, 7.08, 7.67, 8.11, 8.46, 8.76, 9.02, 9.25, 9.46, 9.66, 9.85, 10.03, 10.2, 10.37, 10.54, 10.7, 10.87, 11.03, 11.2, 11.37, 11.55, 11.73, 11.91, 12.11, 12.31, 12.53, 12.76, 13.01, 13.28, 13.58, 13.91, 14.29, 14.73, 15.25, 15.89, 16.73, 17.9, 19.81, 24.58};
    const std::vector<double> sb = {2.59, 2.87, 3.07, 3.23, 3.38, 3.52, 3.65, 3.77, 3.9, 4.02, 4.13, 4.25, 4.37, 4.48, 4.6, 4.71, 4.83, 4.95, 5.07, 5.2, 5.32, 5.45, 5.58, 5.71, 5.85, 6, 6.14, 6.3, 6.46, 6.63, 6.81, 6.99, 7.2, 7.42, 7.66, 7.93, 8.24, 8.61, 9.09, 9.88};
    const std::vector<double> counts = {0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 2, 3, 3, 3, 4, 4, 5, 6, 7};
    const std::vector<double> hits = {2, 3, 3, 4, 1, 2, 3, 2, 4, 3, 2, 3};
    struct Case {
        std::string distribution;
        std::vector<double> data;
        bool censored;
        json options;
        double log_likelihood;
        std::vector<std::pair<std::string, double>> params;
    };
    const std::vector<Case> cases = {
        {"NoncentralChiSquared", kTwenty, false, json::object(), -63.42675198, {{"noncentrality", 4.010961}}},
        {"NoncentralChiSquared", cut, true, json::object(), -50.15616351, {{"noncentrality", 2.891945}}},
        {"NoncentralT", shifted, false, json::object(), -74.64646538, {{"noncentrality", 0.158197}}},
        {"Triangular", kTwenty, false, json::object(), -62.15889506, {{"lower limit", 5.2}, {"upper limit", 32.819501}}},
        {"Triangular", cut, true, json::object(), -49.14240721, {{"lower limit", 5.2}, {"upper limit", 30.638786}}},
        {"JohnsonSU", su, false, json::object(), -105.93386223, {{"location", 9.710924}, {"shape gamma", -0.603372}, {"shape delta", 1.366419}}},
        {"JohnsonSB", sb, false, json::object(), -76.92337242, {{"location", 2.298803}, {"shape gamma", 0.576476}}},
        {"ZeroInflatedPoisson", counts, false, json::object(), -34.82327440, {{"conditional mean", 3.529776}, {"probability of an extra zero", 0.433392}}},
        {"Hypergeometric", hits, false, {{"trials", 6}}, -15.05647708, {{"population size", 11}}},
        {"Hypergeometric", hits, false, {{"trials", 6}, {"population", 20}}, -15.54745140, {{"population size", 20}}},
        {"DiscreteUniform", counts, false, json::object(), -20.0 * std::log(8.0), {}}};
    const auto parameter = [](const st::engine::ProcedureOutput& out, const std::string& name) {
        for (const auto& row : out.find_table("parameters")->rows) {
            if (std::get<std::string>(row[0]) == name) return num(row[1]);
        }
        return kMissing;
    };
    for (const auto& c : cases) {
        INFO(c.distribution << (c.censored ? " censored" : ""));
        json o = c.options;
        o["distribution"] = c.distribution;
        o["compare"] = "Selected";
        Inputs in = {{"Data", "x"}};
        if (c.censored) in["Censor"] = "c";
        const auto r = run("CENSORED", c.censored ? book({{"x", c.data}, {"c", code}}) : book({{"x", c.data}}), in, o);
        REQUIRE(r.has_value());
        CHECK(r->scalars.at("log_likelihood") == Approx(c.log_likelihood).epsilon(1e-7));
        for (const auto& [name, value] : c.params) CHECK(parameter(*r, name) == Approx(value).epsilon(1e-4));
    }
    const auto refused = [&](const std::string& d, const std::vector<double>& x) {
        return !run("CENSORED", book({{"x", x}}), {{"Data", "x"}}, {{"distribution", d}}).has_value();
    };
    CHECK(refused("JohnsonSU", kTwenty));                     // no maximum
    CHECK(refused("Hypergeometric", hits));                   // sample size missing
    CHECK(refused("U", {0.1, 0.3, 0.5, 0.9, 0.95}));          // unbounded likelihood
    CHECK(refused("Bernoulli", kTwenty));
    CHECK(refused("NoncentralF", {-1, 2, 3, 4, 5}));
}

TEST_CASE("Distribution-specific P-values of the goodness-of-fit tests", "[proc_describe][gaps]") {
    const auto db = book({{"x", kTwenty}});
    const auto r = run("DISTFIT", db, {{"Data", "x"}}, {{"distribution", "Normal"}});
    REQUIRE(r.has_value());
    const auto* t = r->find_table("goodness_of_fit");
    REQUIRE(t);
    REQUIRE(t->headers.size() >= 2);
    CHECK(t->headers.back() == "P-Value (specific)");
    CHECK(t->headers[t->headers.size() - 2] == "Modified Form (specific)");
    const auto find = [](const st::engine::TableOutput& table, const std::string& test) -> const std::vector<st::engine::CellValue>& {
        for (const auto& row : table.rows) {
            if (std::get<std::string>(row[1]) == test) return row;
        }
        throw std::runtime_error("no test " + test);
    };
    // nortest 1.0-4: ad.test gives A = 0.5006857 and p = 0.183865; lillie.test gives p = 0.316.
    CHECK(num(find(*t, "Anderson-Darling A^2")[2]) == Approx(0.5006857).epsilon(1e-6));
    CHECK(num(find(*t, "Anderson-Darling A^2").back()) == Approx(0.183865).epsilon(1e-5));
    CHECK(std::get<std::string>(find(*t, "Kolmogorov-Smirnov D").back()) == ">=0.10");

    const auto off = run("DISTFIT", db, {{"Data", "x"}}, {{"distribution", "Normal"}, {"specific_pvalues", false}});
    REQUIRE(off.has_value());
    CHECK(off->find_table("goodness_of_fit")->headers.size() == t->headers.size() - 2);

    // No table for the gamma distribution with an estimated shape; the note names the simulation.
    const auto g = run("DISTFIT", db, {{"Data", "x"}}, {{"distribution", "Gamma"}});
    REQUIRE(g.has_value());
    const auto* gt = g->find_table("goodness_of_fit");
    CHECK(std::holds_alternative<std::monostate>(find(*gt, "Anderson-Darling A^2").back()));
    CHECK(std::any_of(gt->footnotes.begin(), gt->footnotes.end(), [](const std::string& s) { return s.find("gof_simulations") != std::string::npos; }));
}

TEST_CASE("TOLERANCE limits of distributions agree with R", "[proc_describe][gaps]") {
    const auto db = book({{"x", kTwenty}});
    struct Case {
        std::string distribution;
        double one_lower, one_upper, two_lower, two_upper;
    };
    // R package tolerance 3.0.0, 95% confidence, 90% of the population: normtol.int (HE), cautol.int, exptol.int,
    // exp2tol.int (DUN), gamtol.int, laptol.int, exttol.int. Pareto: exptol.int on log(x / 5.2). Weibull: likelihood ratio
    // limits computed with SciPy, because R uses another method.
    for (const auto& c : std::vector<Case>{
             {"Normal", 1.31006368, 26.6199363, -1.27083542, 29.2008354},
             {"Lognormal", 5.21333406, 30.6142692, 4.35229783, 36.6708389},
             {"Cauchy", -4.81918888, 28.6673064, -24.2138443, 48.0619618},
             {"Exponential", 1.05552348, 48.5197224, 0.482838051, 68.4898852},
             {"Exponential2", 4.78037554, 36.7056105, 3.88125091, 50.1165575},
             {"Gamma", 4.70565909, 28.0053304, 3.63062524, 32.0232181},
             {"Laplace", -0.539789964, 25.73979, -8.16554424, 33.3655442},
             {"LargestExtremeValue", 4.42158033, 26.6872147, 2.1272471, 32.796066},
             {"SmallestExtremeValue", -6.51005429, 27.6231004, -15.8749061, 31.1403067},
             {"Pareto", 5.56086073, 113.614539, 5.36207053, 404.322779},
             {"Weibull", 3.92466497, 27.46004876, 2.29827058, 33.05345846}}) {
        INFO(c.distribution);
        const auto limits = [&](const char* type) {
            const auto r = run("TOLERANCE", db, {{"Data", "x"}}, {{"distribution", c.distribution}, {"limit_type", type}, {"proportion", 90.0},
                                                                 {"confidence_level", 95.0}, {"pareto_threshold", 5.2}});
            REQUIRE(r.has_value());
            return r->scalars;
        };
        const auto lower = limits("Lower"), upper = limits("Upper"), both = limits("Two-sided");
        CHECK(lower.at("lower_limit") == Approx(c.one_lower).epsilon(2e-5));
        CHECK_FALSE(lower.contains("upper_limit"));
        CHECK(upper.at("upper_limit") == Approx(c.one_upper).epsilon(2e-5));
        CHECK_FALSE(upper.contains("lower_limit"));
        CHECK(both.at("lower_limit") == Approx(c.two_lower).epsilon(2e-5));
        CHECK(both.at("upper_limit") == Approx(c.two_upper).epsilon(2e-5));
    }
    // Power 0 is the logarithm; a negative power exchanges the ends: limits of 1/x, inverted.
    const auto zero = run("TOLERANCE", db, {{"Data", "x"}}, {{"distribution", "Power"}, {"power", 0.0}, {"proportion", 90.0}, {"confidence_level", 95.0}});
    REQUIRE(zero.has_value());
    CHECK(zero->scalars.at("lower_limit") == Approx(4.35229783));
    CHECK(zero->scalars.at("upper_limit") == Approx(36.6708389));
    std::vector<double> root;
    for (double v : kTwenty) root.push_back(1.0 / std::sqrt(v));
    const auto direct = run("TOLERANCE", book({{"x", root}}), {{"Data", "x"}}, {{"distribution", "Normal"}});
    const auto power = run("TOLERANCE", db, {{"Data", "x"}}, {{"distribution", "Power"}, {"power", -0.5}});
    REQUIRE(direct.has_value());
    REQUIRE(power.has_value());
    CHECK(power->scalars.at("lower_limit") == Approx(std::pow(direct->scalars.at("upper_limit"), -2.0)));
    CHECK(power->scalars.at("upper_limit") == Approx(std::pow(direct->scalars.at("lower_limit"), -2.0)));
    // The lower limit of the squares is negative.
    const auto square = run("TOLERANCE", db, {{"Data", "x"}}, {{"distribution", "Power"}, {"power", 2.0}});
    REQUIRE(square.has_value());
    CHECK_FALSE(square->scalars.contains("lower_limit"));
    CHECK(square->warnings.size() == 1);

    CHECK_FALSE(run("TOLERANCE", db, {{"Data", "x"}}, {{"distribution", "Pareto"}, {"pareto_threshold", 6.0}}).has_value());
    CHECK_FALSE(run("TOLERANCE", db, {{"Data", "x"}}, {{"distribution", "Lognormal"}, {"threshold", 5.2}}).has_value());
    CHECK_FALSE(run("TOLERANCE", book({{"x", {1, 2, 3, 4}}}), {{"Data", "x"}}, {{"distribution", "Normal"}}).has_value());
    CHECK_FALSE(run("TOLERANCE", book({{"x", {3, 3, 3, 3, 3, 3}}}), {{"Data", "x"}}, {{"distribution", "Normal"}}).has_value());
}

TEST_CASE("TOLERANCE distribution-free limits at a depth and the other panes", "[proc_describe][gaps]") {
    std::vector<double> hundred(100);
    std::iota(hundred.begin(), hundred.end(), 1.0);
    const auto db = book({{"x", hundred}});
    const auto a = run("TOLERANCE", db, {{"Data", "x"}}, {{"distribution", "NonparametricConfidence"}, {"confidence_level", 95.0}});
    REQUIRE(a.has_value());
    CHECK(a->scalars.at("achieved_proportion") == Approx(0.953433).epsilon(1e-6));  // spec, n = 100
    CHECK(a->scalars.at("lower_limit") == 1.0);
    CHECK(a->scalars.at("upper_limit") == 100.0);
    const auto b = run("TOLERANCE", db, {{"Data", "x"}}, {{"distribution", "NonparametricProportion"}, {"proportion", 95.3433}});
    REQUIRE(b.has_value());
    CHECK(b->scalars.at("achieved_conf") == Approx(0.95).epsilon(1e-5));
    // One-sided bound at depth 3: SciPy binom.sf(2, 100, 0.05).
    const auto c = run("TOLERANCE", db, {{"Data", "x"}}, {{"distribution", "NonparametricProportion"}, {"proportion", 95.0}, {"interval_depth", 3}, {"limit_type", "Upper"}});
    REQUIRE(c.has_value());
    CHECK(c->scalars.at("achieved_conf") == Approx(0.8817370188).epsilon(1e-8));
    CHECK(c->scalars.at("upper_limit") == 98.0);
    CHECK_FALSE(run("TOLERANCE", db, {{"Data", "x"}}, {{"distribution", "NonparametricConfidence"}, {"interval_depth", 51}}).has_value());
    const auto four = run("TOLERANCE", db, {{"Data", "x"}}, {{"histogram_classes", 4}});
    REQUIRE(four.has_value());
    CHECK(plot(*four, "plot")->series[0].y == std::vector<double>{25, 25, 25, 25});
    CHECK(plot(*four, "plot")->ref_lines.size() == 2);

    std::vector<std::string> names;
    for (int i = 0; i < 20; ++i) names.push_back("r" + std::to_string(i));
    const auto panes = run_panes("TOLERANCE", book({{"x", kTwenty}}, {{"name", names}}), {{"Data", "x"}, {"Labels", "name"}},
                                 {{"distribution", "Normal"}, {"proportion", 90.0}, {"confidence_level", 95.0}, {"usl", 30.0}});
    REQUIRE(panes.has_value());
    // scipy.stats.skewtest and kurtosistest; Shapiro-Wilk of R: W = 0.926997, p = 0.13516.
    CHECK(panes->scalars.at("normality_skewness") == Approx(1.92255425));
    CHECK(panes->scalars.at("normality_kurtosis") == Approx(0.78617953));
    CHECK(panes->scalars.at("normality_shapiro") == Approx(0.926997).epsilon(1e-5));
    CHECK(panes->scalars.at("normality_shapiro_pvalue") == Approx(0.13516).epsilon(1e-3));
    const auto* chart = plot(*panes, "run_chart");
    REQUIRE(chart);
    CHECK(chart->series[0].y == kTwenty);
    CHECK(chart->series[0].x.front() == 1.0);
    CHECK(chart->series[0].labels[3] == "r3");
    REQUIRE(chart->ref_lines.size() == 3);
    CHECK(chart->ref_lines[1].value == Approx(29.2008354));
    CHECK(plot(*panes, "qq_plot"));
    CHECK(panes->find_table("goodness_of_fit"));
}

TEST_CASE("DISTFIT tolerance limits reproduce the spec", "[proc_describe][gaps]") {
    // 47 values with the mean and standard deviation printed in the specification.
    const auto sample = [](double mean, double sd) {
        std::vector<double> x(47);
        for (std::size_t i = 0; i < 47; ++i) x[i] = mean + sd * (static_cast<double>(i) - 23.0) / std::sqrt(188.0);  // variance of 0..46 is 188
        return x;
    };
    const auto r = run_panes("DISTFIT", book({{"x", sample(12.8219, 10.445)}}), {{"Data", "x"}}, json::object(), {"normal_tolerance", "free_tolerance"});
    REQUIRE(r.has_value());
    CHECK(r->scalars.at("tolerance_k") == Approx(3.6722).epsilon(1e-5));
    // The mean and sigma are printed to 6 digits, which leaves an uncertainty of 3e-4.
    CHECK(r->scalars.at("tolerance_lower") == Approx(-25.5344).margin(3e-4));
    CHECK(r->scalars.at("tolerance_upper") == Approx(51.1782).margin(3e-4));
    CHECK(r->scalars.at("free_tolerance_proportion") == Approx(0.902933).epsilon(1e-6));
    CHECK(r->tables.size() == 2);
    const auto u = run_panes("DISTFIT", book({{"x", sample(1.59219, 0.28628)}}), {{"Data", "x"}},
                             {{"tolerance_type", "Upper"}, {"tolerance_proportion", 99.9}}, {"normal_tolerance"});
    REQUIRE(u.has_value());
    CHECK(u->scalars.at("tolerance_k") == Approx(3.79169).epsilon(1e-5));
    CHECK(u->scalars.at("tolerance_upper") == Approx(2.67767).epsilon(1e-5));
    CHECK_FALSE(u->scalars.contains("tolerance_lower"));
}

TEST_CASE("DISTFIT rootograms and symmetry plot", "[proc_describe][gaps]") {
    const auto db = book({{"x", {0, 1, 1, 2, 2, 2, 3, 4, 7, 9}}});
    const auto show = [&](const char* display) {
        auto r = run_panes("DISTFIT", db, {{"Data", "x"}}, {{"distribution", "Normal"}, {"histogram_display", display}, {"histogram_classes", 5},
                                                           {"histogram_lower", 0.0}, {"histogram_upper", 10.0}},
                           {"frequency_histogram", "symmetry_plot"});
        REQUIRE(r.has_value());
        return *r;
    };
    const auto h = show("Histogram"), root = show("Rootogram"), hanging = show("SuspendedRootogram");
    CHECK(plot(h, "frequency_histogram")->series[0].y == std::vector<double>{3, 4, 1, 1, 1});
    CHECK(plot(root, "frequency_histogram")->series[0].y[1] == 2.0);
    const auto& bars = plot(hanging, "frequency_histogram")->series[0];
    // Class 2 to 4: n w f(3) with mean 3.1 and the sample variance (divisor n - 1) 8.1.
    const double expected = std::sqrt(10.0 * 2.0 * std::exp(-0.5 * 0.01 / 8.1) / std::sqrt(2.0 * 3.14159265358979324 * 8.1));
    CHECK(bars.upper[1] == Approx(expected));
    CHECK(bars.upper[1] - bars.lower[1] == Approx(2.0));
    CHECK(plot(hanging, "frequency_histogram")->series[1].y[1] == Approx(bars.upper[1]));

    const auto& pts = plot(h, "symmetry_plot")->series[0];  // median 2
    CHECK(pts.x == std::vector<double>{2, 1, 1, 0, 0});
    CHECK(pts.y == std::vector<double>{7, 5, 2, 1, 0});
    CHECK_FALSE(run_panes("DISTFIT", db, {{"Data", "x"}}, {{"histogram_lower", 5.0}, {"histogram_upper", 5.0}}, {"frequency_histogram"}).has_value());
}

TEST_CASE("Mosaic and sky charts of the crosstabulation example", "[proc_describe][gaps]") {
    // Type by Passengers of the 93 cars in the Crosstabulation specification.
    const std::vector<std::string> types = {"Compact", "Large", "Midsize", "Small", "Sporty", "Van"};
    const std::vector<double> seats = {2, 4, 5, 6, 7, 8};
    const std::vector<std::vector<double>> f = {{0, 1, 13, 2, 0, 0}, {0, 0, 0, 11, 0, 0}, {0, 2, 15, 5, 0, 0},
                                                {0, 8, 13, 0, 0, 0}, {2, 12, 0, 0, 0, 0}, {0, 0, 0, 0, 8, 1}};
    std::vector<std::string> type;
    std::vector<double> seat, freq;
    for (std::size_t i = 0; i < 6; ++i) {
        for (std::size_t j = 0; j < 6; ++j) {
            type.push_back(types[i]);
            seat.push_back(seats[j]);
            freq.push_back(f[i][j]);
        }
    }
    const auto db = book({{"Passengers", seat}, {"n", freq}}, {{"Type", type}});
    for (const char* id : {"CROSSTABS", "CONTINGENCY"}) {
        const auto r = run_panes(id, db, {{"RowVar", "Type"}, {"ColVar", "Passengers"}, {"Frequencies", "n"}},
                                 {{"chart_values", "Frequencies"}, {"chart_direction", "Vertical"}}, {"mosaic_chart", "sky_chart"});
        REQUIRE(r.has_value());
        const auto* m = plot(*r, "mosaic_chart");
        REQUIRE(m);
        REQUIRE(plot(*r, "sky_chart"));
        CHECK(m->series[1].name == "4");
        // The outline of the largest cell (Midsize, 5) covers 15/93 of the 100 x 100 area.
        double largest = 0.0, sum = 0.0;
        for (const auto& s : m->series) {
            if (s.x.size() != 5 || s.color != "#1F2937") continue;
            const double area = (s.x[1] - s.x[0]) * (s.y[2] - s.y[1]);
            largest = std::max(largest, area);
            sum += area;
        }
        CHECK(largest == Approx(1e4 * 15.0 / 93.0));
        CHECK(sum == Approx(1e4));
        const auto& numbers = m->series.back().labels;
        CHECK(numbers.size() == 13);
        CHECK(std::count(numbers.begin(), numbers.end(), "15") == 1);
    }
}

TEST_CASE("CROSSTABS saves the matrix of a wide table", "[proc_describe][gaps]") {
    std::vector<double> col, row;
    for (int i = 0; i < 60; ++i) {
        col.push_back(i % 30);
        row.push_back(i % 30 == 24 ? 1 : i / 30);
    }
    const auto r = run("CROSSTABS", book({{"c", col}, {"r", row}}), {{"RowVar", "r"}, {"ColVar", "c"}});
    REQUIRE(r.has_value());
    const auto* s = saved(*r, "matrix_25");
    REQUIRE(s);
    CHECK(s->numeric == std::vector<double>{0, 2});
    CHECK(r->warnings.empty());
}

TEST_CASE("MULTVAR scatterplot matrix, star and sun ray plots", "[proc_describe][gaps]") {
    const auto db = book({{"a", {0, 1, 2, 3, 4}}, {"b", {10, 20, 30, 40, 50}}, {"c", {5, 4, 3, 2, 1}}}, {{"g", {"x", "y", "x", "y", "x"}}});
    const auto r = run_panes("MULTVAR", db, {{"Data", "a,b,c"}, {"PointCodes", "g"}, {"Labels", "g"}}, {{"glyph_start_row", 2}, {"matrix_box_plots", true}},
                             {"scatterplot_matrix", "star_plot", "sunray_plot"});
    REQUIRE(r.has_value());
    const auto* m = plot(*r, "scatterplot_matrix");
    REQUIRE(m);
    // Row 1, column 2: a against b on the diagonal of the cell with corner (1, 2), group x first.
    const auto cell = std::find_if(m->series.begin(), m->series.end(), [](const auto& s) { return s.name == "x"; });
    REQUIRE(cell != m->series.end());
    REQUIRE(cell->x.size() == 3);
    CHECK(cell->x[1] == Approx(1.5));
    CHECK(cell->y[1] == Approx(2.5));
    CHECK(cell->y[2] == Approx(2.95));
    // Four glyphs from row 2 on, the first with a = 1/4 of its range along the first ray.
    const auto* star = plot(*r, "star_plot");
    REQUIRE(star);
    REQUIRE(star->series.size() == 5);
    CHECK(star->series[0].x[0] == Approx(0.25));
    CHECK(star->series[3].x[0] - 3 * 2.6 == Approx(1.0));
    // Sun rays: (value - mean) / (6 sd) + 1/2, sd = sqrt(2.5); three rays, then the outline.
    const auto* sun = plot(*r, "sunray_plot");
    REQUIRE(sun);
    CHECK(sun->series[3].x[0] == Approx(0.5 - 1.0 / (6.0 * std::sqrt(2.5))));
    const auto two = run_panes("MULTVAR", db, {{"Data", "a,b"}}, json::object(), {"star_plot"});
    REQUIRE(two.has_value());
    CHECK(plot(*two, "star_plot")->series.empty());
}

TEST_CASE("PROBDIST shades the density", "[proc_describe][gaps]") {
    const auto shade = [](const char* what) {
        return run("PROBDIST", book({}), {}, {{"param1", 10.0}, {"param2", 1.0}, {"shading", what}, {"shade_lower", 8.0}, {"shade_upper", 12.0}});
    };
    const auto r = shade("Between");
    REQUIRE(r.has_value());
    CHECK(r->scalars.at("shaded_probability") == Approx(0.9545).epsilon(1e-5));  // spec
    const auto* p = plot(*r, "pdf_plot");
    REQUIRE(p->series.size() == 2);
    CHECK(p->series[1].x.front() == 8.0);
    CHECK(p->series[1].x.back() == 12.0);
    CHECK(shade("Beyond")->scalars.at("shaded_probability") == Approx(0.0455002639));
    CHECK(shade("Below")->scalars.at("shaded_probability") == Approx(0.02275013195));
    CHECK(shade("Above")->scalars.at("shaded_probability") == Approx(0.02275013195));
    CHECK_FALSE(shade("None")->scalars.contains("shaded_probability"));
    CHECK_FALSE(run("PROBDIST", book({}), {}, {{"distribution", "Poisson"}, {"shading", "Below"}}).has_value());
}

TEST_CASE("SUBSET percentile plot options", "[proc_describe][gaps]") {
    const auto db = book({{"x", {1, 2, 3, 4, 5, 11, 12, 13, 14, 15}}, {"g", {1, 1, 1, 1, 1, 2, 2, 2, 2, 2}}});
    const auto show = [&](const json& o) { return run_panes("SUBSET", db, {{"Data", "x"}, {"Group", "g"}}, o, {"percentile_plot"}); };
    const auto r = show({{"percentile_list", "75, 25, 50"}, {"percentile_colors", true}, {"percentile_maximum", true}, {"percentile_lines", false}});
    REQUIRE(r.has_value());
    const auto& s = plot(*r, "percentile_plot")->series;
    REQUIRE(s.size() == 6);  // two bands, three percentiles, the maximum
    CHECK(s[0].name == "25% - 50%");
    CHECK(s[0].lower == std::vector<double>{2, 12});
    CHECK(s[0].upper == std::vector<double>{3, 13});
    CHECK(s[5].y == std::vector<double>{5, 15});
    CHECK_FALSE(s[2].show_line);
    CHECK_FALSE(show({{"percentile_lines", false}, {"percentile_points", false}}).has_value());
}

TEST_CASE("SAMPDIST calculates every mode of the spec's example", "[proc_describe][gaps]") {
    // Normal(10, 2) with limits 8 and 11, area 0.05: SciPy norm.cdf and norm.ppf.
    const auto value = [](const char* mode, const char* scalar) {
        const auto r = run("SAMPDIST", book({}), {}, {{"calculate", mode}});
        REQUIRE(r.has_value());
        return r->scalars.at(scalar);
    };
    CHECK(value("AreaBelowLower", "area") == Approx(0.1586552539));
    CHECK(value("AreaAboveUpper", "area") == Approx(0.3085375387));
    CHECK(value("AreaBeyondLimits", "area") == Approx(0.4671927927));
    CHECK(value("LowerCriticalValue", "lower") == Approx(6.710292746));
    CHECK(value("UpperCriticalValue", "upper") == Approx(13.289707254));
    CHECK(value("CriticalValuesExcluding", "lower") == Approx(6.080072031));
    CHECK(value("CriticalValuesContaining", "upper") == Approx(10.125413557));
}

TEST_CASE("MULTVAR correlation plot options", "[proc_describe][gaps]") {
    // scipy pearsonr: only p with q and u with v are significant at 5%.
    const auto db = book({{"p", {1, 2, 3, 4, 5, 6, 7, 8}}, {"u", {5, 1, 4, 2, 2, 4, 1, 5}}, {"q", {1, 2.1, 2.9, 4.2, 5, 6.1, 7, 8.2}},
                          {"v", {5, 1.2, 4, 2.1, 2, 4.1, 1, 5}}});
    const Inputs in = {{"Data", "p, u, q, v"}};
    const auto plain = run("MULTVAR", db, in);
    CHECK(plot(*plain, "heatmap")->crossed_cells.empty());
    CHECK(plot(*plain, "heatmap")->show_diagonal);
    CHECK(plot(*plain, "heatmap")->z_min == -1.0);
    for (const char* type : {"Pearson", "Spearman", "Kendall"}) {
        INFO(type);
        const auto r = run("MULTVAR", db, in, {{"plot_correlation", type}, {"plot_alpha", 5.0}, {"plot_diagonal", false},
                                               {"plot_values", false}, {"plot_decimals", 2}});
        const auto* h = plot(*r, "heatmap");
        const std::vector<std::vector<bool>> expected = {{false, true, false, true}, {true, false, true, false},
                                                         {false, true, false, true}, {true, false, true, false}};
        CHECK(h->crossed_cells == expected);
        CHECK_FALSE(h->show_diagonal);
        CHECK_FALSE(h->show_cell_values);
        CHECK(h->cell_decimals == 2);
    }
}

// ---- Findings of the second review ------------------------------------------------------------------

TEST_CASE("Type I censoring needs data between its limits", "[proc_describe][gof]") {
    const auto db = book({{"x", {10, 11, 12, 13, 15, 18, 5, 5}}, {"c", {0, 0, 0, 0, 0, 0, 1, 1}}});
    const auto r = run("CENSORED", db, {{"Data", "x"}, {"Censor", "c"}}, {{"distribution", "Exponential2"}, {"censoring_type", "TypeI"}});
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().message.find("between the censoring values") != std::string::npos);
}

TEST_CASE("An infinite Anderson-Darling statistic has no P-value", "[proc_describe][gof]") {
    const auto db = book({{"x", {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.5, 1.5, 1.5, 1.5}}, {"c", {0, 0, 0, 0, 0, 0, 0, 1, 1, 1}}});
    const auto r = run("CENSORED", db, {{"Data", "x"}, {"Censor", "c"}}, {{"distribution", "Exponential"}, {"censoring_type", "TypeII"}});
    REQUIRE(r.has_value());
    const auto& rows = r->find_table("goodness_of_fit")->rows;
    REQUIRE(rows.size() == 7);
    CHECK(blank(rows[6][2]));  // the last failure lies beyond the assumed share of failures, as the specification rescales it
    CHECK(rows[6][4] != st::engine::CellValue{std::string("<0.01")});
}

TEST_CASE("DISTFIT offers only distributions it can fit", "[proc_describe][DISTFIT]") {
    const auto options = registry().find("DISTFIT")->options();
    const auto db = book({{"x", {0.21, 0.35, 0.42, 0.68, 0.12, 0.55}}});
    for (const auto& name : options.front().enum_choices) {
        INFO(name);
        const auto r = run("DISTFIT", db, {{"Data", "x"}}, {{"distribution", name}});
        CHECK((r.has_value() || r.error().message.find("Unknown distribution") == std::string::npos));
    }
}

TEST_CASE("Simulated P-values refit the first distribution as it was fitted", "[proc_describe][DISTFIT]") {
    const auto db = book({{"x", {10, 12, 15, 18, 22, 25, 30, 35, 40, 50}}});
    const nlohmann::json alone = {{"distribution", "Weibull"}, {"gof_simulations", 200}};
    auto more = alone;
    more["threshold"] = 8.0;
    more["also_fit"] = "Gamma";
    const auto a = run("DISTFIT", db, {{"Data", "x"}}, alone), b = run("DISTFIT", db, {{"Data", "x"}}, more);
    REQUIRE(a.has_value());
    REQUIRE(b.has_value());
    CHECK(a->scalars.at("ks_pvalue_simulated") == b->scalars.at("ks_pvalue_simulated"));
}

TEST_CASE("Expected counts of discrete classes belong to the class that holds the limit", "[proc_describe][histogram]") {
    const auto db = book({{"x", {0, 0, 0, 0, 0, 1, 1, 1, 1, 1}}});
    const auto r = run_panes("DISTFIT", db, {{"Data", "x"}},
                       {{"distribution", "Bernoulli"}, {"histogram_display", "SuspendedRootogram"}, {"histogram_classes", 2},
                        {"histogram_lower", 0.0}, {"histogram_upper", 1.0}});
    REQUIRE(r.has_value());
    const auto p = std::find_if(r->plots.begin(), r->plots.end(), [](const auto& q) { return q.title.find("Rootogram") != std::string::npos; });
    REQUIRE(p != r->plots.end());
    REQUIRE(p->series.front().lower.size() == 2);
    for (int i : {0, 1}) {
        CHECK(p->series.front().upper[static_cast<std::size_t>(i)] == Approx(std::sqrt(5.0)));
        CHECK(p->series.front().lower[static_cast<std::size_t>(i)] == Approx(0.0).margin(1e-6));
    }
}

TEST_CASE("Tail areas and mass of a discrete distribution add up to 1 between whole numbers", "[proc_describe][PROBDIST]") {
    const auto r = run("PROBDIST", st::model::DataBook{}, {}, {{"distribution", "Poisson"}, {"param1", 1.0}, {"x_values", "1.96, 2"}});
    REQUIRE(r.has_value());
    const auto* t = r->find_table("cumulative");
    REQUIRE(t != nullptr);
    REQUIRE(t->rows.size() == 6);
    for (std::size_t i : {0U, 1U}) CHECK(num(t->rows[i][2]) + num(t->rows[i + 2][2]) + num(t->rows[i + 4][2]) == Approx(1.0));
    CHECK(num(t->rows[2][2]) == 0.0);
}

TEST_CASE("The noncentral t density holds for a large noncentrality", "[proc_describe][PROBDIST]") {
    // By numerical integration with 30 digits (mpmath)
    struct Case { double x, df, delta, pdf; };
    for (const auto& c : {Case{700, 5, 1000, 0.0007689002176}, {1000, 5, 1000, 0.001220409111}, {1500, 5, 1000, 0.0004296817876},
                          {1000, 50, 1000, 0.003975948781}, {70000, 5, 1e5, 7.688956516e-6},
                          {100000, 5, 1e5, 1.220415213e-5}, {150000, 50, 1e5, 4.473795232e-8}}) {
        const auto r = run("PROBDIST", st::model::DataBook{}, {}, {{"distribution", "NoncentralT"}, {"param1", c.df}, {"param2", c.delta}, {"x", c.x}});
        INFO(c.x << " " << c.df << " " << c.delta);
        REQUIRE(r.has_value());
        CHECK(r->scalars.at("pdf") == Approx(c.pdf).epsilon(1e-8));
    }
    for (const auto& [df, delta, cdf] : {std::tuple{5.0, 1000.0, 0.4158807971979279}, {5.0, 1e5, 0.4158801870565287}, {50.0, 1e5, 0.47339846875515673}}) {
        const auto r = run("PROBDIST", st::model::DataBook{}, {}, {{"distribution", "NoncentralT"}, {"param1", df}, {"param2", delta}, {"x", delta}, {"p", cdf}});
        REQUIRE(r.has_value());
        CHECK(r->scalars.at("cdf") == Approx(cdf).epsilon(1e-9));
        CHECK(r->scalars.at("cdf") + r->scalars.at("upper_tail") == Approx(1.0).epsilon(1e-10));
        CHECK(r->scalars.at("quantile") == Approx(delta).epsilon(1e-8));
    }
}

TEST_CASE("Small corrections to censored data", "[proc_describe][censored]") {
    const auto db = book({{"x", {1, 2, 3, 5}}, {"c", {0, 0, 0, 1}}});
    CHECK_FALSE(run("CENSORED", db, {{"Data", "x"}, {"Censor", "c"}}, {{"distribution", "Binomial"}, {"trials", 5}}).has_value());
    CHECK(run("CENSORED", db, {{"Data", "x"}, {"Censor", "c"}}, {{"distribution", "Binomial"}, {"trials", 6}}).has_value());
    // The estimate reaches 1 at the end of the last interval
    const auto r = run("CENSOREDONEVAR", book({{"x", {10, 20}}, {"u", {15, 30}}}), {{"Data", "x"}, {"Upper", "u"}});
    REQUIRE(r.has_value());
    const auto& last = r->find_table("nonparametric")->rows.back();
    CHECK(num(last[0]) == 30.0);
    CHECK(num(last[1]) == Approx(1.0));
}

TEST_CASE("Names of functions are checked and ignore case", "[proc_describe]") {
    const auto db = book({{"x", {1, 2, 3, 4, 5}}});
    CHECK(run("DISTFIT", db, {{"Data", "x"}}, {{"function", "cdf"}}).has_value());
    CHECK_FALSE(run("DISTFIT", db, {{"Data", "x"}}, {{"function", "nonsense"}}).has_value());
}
