// Values printed in the Statgraphics specification, or computed independently with SciPy.
#include "describe_test_util.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

using Catch::Approx;
using namespace describe_test;

namespace {

// Spec "Distribution Fitting (Censored Data)": shock absorbers, 1 = still running (right-censored).
const std::vector<double> kDistance = {
    6700, 6950, 7820, 8790, 9120, 9660, 9820, 11310, 11690, 11850, 11880, 12140, 12200, 12870, 13150, 13330, 13470, 14040, 14300,
    17520, 17540, 17890, 18450, 18960, 18980, 19410, 20100, 20100, 20150, 20320, 20900, 22700, 23490, 26510, 27410, 27490, 27890, 28100};
const std::vector<double> kCensored = {0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 0,
                                       0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 0, 1, 0, 1, 0, 1, 1};

// Spec "Box-Cox Transformations": plasma levels (Neter et al.).
const std::vector<double> kAge = {0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4};
const std::vector<double> kPlasma = {13.44, 12.84, 11.91, 20.09, 15.60, 10.11, 11.38, 10.28, 8.96, 8.59, 9.83, 9.00, 8.65,
                                     7.85, 8.88, 7.94, 6.01, 5.14, 6.90, 6.77, 4.86, 5.10, 5.67, 5.75, 6.23};

const std::vector<double> kUranium = {8.25, 2.82, 4.16, 18.66, 12.72, 8.75, 2.29, 7.22, 9.76, 7.72, 27.38, 5.14};

}  // namespace

TEST_CASE("CENSORED reproduces the spec's shock absorber fits", "[proc_describe]") {
    const auto db = book({{"t", kDistance}, {"c", kCensored}});
    const auto w = run("CENSORED", db, {{"Data", "t"}, {"Censor", "c"}});
    REQUIRE(w.has_value());
    CHECK(w->scalars.at("events") == 11.0);
    CHECK(w->scalars.at("censored") == 27.0);
    CHECK(w->scalars.at("shape") == Approx(3.16047).epsilon(1e-4));
    CHECK(w->scalars.at("scale") == Approx(27718.7).epsilon(1e-4));
    const auto n = run("CENSORED", db, {{"Data", "t"}, {"Censor", "c"}}, {{"distribution", "Normal"}});
    REQUIRE(n.has_value());
    CHECK(n->scalars.at("mean") == Approx(24570.9).epsilon(2e-5));
    CHECK(n->scalars.at("std_dev") == Approx(8356.32).epsilon(2e-5));

    std::vector<double> event;
    for (double c : kCensored) event.push_back(1.0 - c);
    const auto e = run("CENSORED", book({{"t", kDistance}, {"c", event}}), {{"Data", "t"}, {"Censor", "c"}}, {{"CensorCoding", "EventIs1"}});
    REQUIRE(e.has_value());
    CHECK(e->scalars.at("shape") == Approx(w->scalars.at("shape")).epsilon(1e-9));
}

TEST_CASE("CENSORED handles left-censored values and is unit-free", "[proc_describe]") {
    const std::vector<double> x = {1.2, 2.5, 3.1, 0.8, 2.2, 4.0, 1.9, 1.5, 2.9};
    const std::vector<double> c = {0, 0, 1, -1, 0, 1, 0, -1, 0};
    for (double unit : {1.0, 1e-8, 1e9}) {
        auto xs = x;
        for (double& v : xs) v *= unit;
        const auto r = run("CENSORED", book({{"x", xs}, {"c", c}}), {{"Data", "x"}, {"Censor", "c"}}, {{"distribution", "Normal"}});
        REQUIRE(r.has_value());
        // SciPy: direct minimization of -sum(logpdf, logsf, logcdf)
        CHECK(r->scalars.at("mean") / unit == Approx(2.22076899).epsilon(1e-6));
        CHECK(r->scalars.at("std_dev") / unit == Approx(1.57397845).epsilon(1e-6));
        CHECK(r->scalars.at("log_likelihood") + 5.0 * std::log(unit) == Approx(-13.3184155782).epsilon(1e-9));
    }
}

TEST_CASE("CENSOREDONEVAR: Turnbull and interval-censored MLE", "[proc_describe]") {
    const std::vector<double> lo = {2, 3, 4, kMissing, 6, 5, 7, 1, 8, 10, 3, 9};
    const std::vector<double> hi = {5, kMissing, 8, 3, 6, 9, kMissing, 4, 12, kMissing, 7, 9};
    const auto r = run("CENSOREDONEVAR", book({{"lo", lo}, {"hi", hi}}), {{"Data", "lo"}, {"Upper", "hi"}});
    REQUIRE(r.has_value());
    CHECK(r->scalars.at("n_uncensored") == 2.0);
    CHECK(r->scalars.at("n_left") == 1.0);
    CHECK(r->scalars.at("n_right") == 3.0);
    CHECK(r->scalars.at("n_interval") == 6.0);
    // Independent EM on a fine support grid (NumPy); SciPy for the parametric fits
    const auto& t = *r->find_table("km_table");
    REQUIRE(t.rows.size() == 5);
    const double upper[] = {3, 4, 6, 9, 12}, cdf[] = {0.2385672, 0.2561374, 0.5859853, 0.8292332, 1.0};
    for (std::size_t i = 0; i < 5; ++i) {
        CHECK(num(t.rows[i][1]) == upper[i]);
        CHECK(num(t.rows[i][4]) == Approx(cdf[i]).margin(2e-6));
    }
    CHECK(r->scalars.at("median_survival") == 6.0);
    CHECK(r->scalars.at("weibull_shape") == Approx(2.20311627).epsilon(1e-6));
    CHECK(r->scalars.at("weibull_scale") == Approx(7.54018780).epsilon(1e-6));
    CHECK(r->scalars.at("lognormal_mu_log") == Approx(1.78964796).epsilon(1e-6));
    CHECK(r->scalars.at("lognormal_sigma_log") == Approx(0.57232842).epsilon(1e-6));
}

TEST_CASE("CENSOREDONEVAR: Kaplan-Meier by hand", "[proc_describe]") {
    const auto r = run("CENSOREDONEVAR", book({{"t", {1, 2, 3, 4, 5}}, {"c", {0, 1, 0, 0, 1}}}), {{"Data", "t"}, {"Censor", "c"}});
    REQUIRE(r.has_value());
    const auto& rows = r->find_table("km_table")->rows;
    REQUIRE(rows.size() == 3);
    CHECK(num(rows[0][4]) == Approx(0.8));
    CHECK(num(rows[1][4]) == Approx(0.8 * 2.0 / 3.0));
    CHECK(num(rows[2][4]) == Approx(0.8 / 3.0));
    CHECK(num(rows[1][6]) == Approx(0.8 * 2.0 / 3.0 * std::sqrt(1.0 / 20.0 + 1.0 / 6.0)));
}

TEST_CASE("BOXCOXREG reproduces the spec's plasma example", "[proc_describe]") {
    const auto db = book({{"Age", kAge}, {"Plasma", kPlasma}});
    const auto r = run("BOXCOXREG", db, {{"Y", "Plasma"}, {"X", "Age"}}, {{"lambda_min", -1.0}, {"lambda_max", 0.0}});
    REQUIRE(r.has_value());
    // The likelihood is very flat: NumPy/SciPy optimum -0.504923, the spec prints -0.506.
    CHECK(r->scalars.at("lambda") == Approx(-0.5049227).margin(1e-5));
    CHECK(r->scalars.at("ci_lower") == Approx(-1.116).margin(5e-4));
    CHECK(r->scalars.at("ci_upper") == Approx(0.063).margin(5e-4));
    CHECK(num(r->find_table("mse_table")->rows.front()[1]) == Approx(1.4743).epsilon(1e-5));
    CHECK(num(r->find_table("mse_table")->rows.back()[1]) == Approx(1.50085).epsilon(1e-5));

    const auto s = run("BOXCOXREG", db, {{"Y", "Plasma"}, {"X", "Age"}}, {{"optimize", false}, {"power", -0.506}, {"forecast_at", "0, 3"}});
    REQUIRE(s.has_value());
    CHECK(s->scalars.at("intercept") == Approx(37.6283).epsilon(1e-5));
    CHECK(s->scalars.at("se_intercept") == Approx(0.399299).epsilon(1e-5));
    CHECK(s->scalars.at("slope") == Approx(-1.99141).epsilon(1e-5));
    CHECK(s->scalars.at("t_slope") == Approx(-12.2162).epsilon(1e-5));
    CHECK(s->scalars.at("ss_residual") == Approx(30.5593).epsilon(1e-5));
    CHECK(s->scalars.at("f_ratio") == Approx(149.24).epsilon(1e-4));
    CHECK(s->scalars.at("correlation") == Approx(-0.93084).epsilon(1e-5));
    CHECK(s->scalars.at("r_squared_pct") == Approx(86.6463).epsilon(1e-5));
    CHECK(s->scalars.at("see") == Approx(1.15268).epsilon(1e-5));
    CHECK(s->scalars.at("ss_pure_error") == Approx(26.7231).epsilon(5e-5));
    CHECK(s->scalars.at("p_lack_of_fit") == Approx(0.4322).margin(1e-4));
    const auto& unusual = s->find_table("unusual")->rows;
    REQUIRE(unusual.size() == 2);
    CHECK(num(unusual[0][0]) == 4.0);
    CHECK(num(unusual[0][3]) == Approx(13.925).margin(5e-4));
    CHECK(num(unusual[0][5]) == Approx(2.22).margin(5e-3));
    CHECK(num(unusual[1][0]) == 18.0);
    CHECK(num(unusual[1][5]) == Approx(-2.64).margin(5e-3));
    // Back-transformed limits at X = 3 (NumPy)
    const auto& f = s->find_table("forecasts")->rows;
    REQUIRE(f.size() == 2);
    CHECK(num(f[1][1]) == Approx(6.634245).epsilon(1e-6));
    CHECK(num(f[1][2]) == Approx(5.223923).epsilon(1e-6));
    CHECK(num(f[1][5]) == Approx(7.054251).epsilon(1e-6));
}

TEST_CASE("POWERTRANS Box-Cox power, interval and MSE", "[proc_describe]") {
    const auto r = run("POWERTRANS", book({{"ppm", kUranium}}), {{"Data", "ppm"}}, {{"lambda_min", 0.2}, {"lambda_max", 1.0}, {"resolution", 1}});
    REQUIRE(r.has_value());
    // scipy.stats.boxcox(alpha=0.05), scipy.stats.yeojohnson_normmax, numpy.var
    CHECK(r->scalars.at("lambda") == Approx(-0.0128260).margin(1e-6));
    CHECK(r->scalars.at("ci_lower") == Approx(-0.8034592).margin(1e-5));
    CHECK(r->scalars.at("ci_upper") == Approx(0.7537466).margin(1e-5));
    CHECK(r->scalars.at("geometric_mean") == Approx(7.5669342903));
    CHECK(r->scalars.at("yeojohnson_lambda") == Approx(-0.140105).margin(1e-5));
    // Optimum beyond the former search limit of 3 (scipy.stats.yeojohnson_normmax: 3.37114)
    const auto far = run("POWERTRANS", book({{"x", {1, 5, 6, 6.5, 7, 7.2, 7.4, 7.5, 7.7, 7.8}}}), {{"Data", "x"}});
    REQUIRE(far.has_value());
    CHECK(far->scalars.at("yeojohnson_lambda") == Approx(3.37114).margin(1e-4));
    CHECK(num(r->find_table("mse_table")->rows[0][1]) == Approx(28.1050318686));
    CHECK(num(r->find_table("mse_table")->rows[1][1]) == Approx(47.3830354167));
}

TEST_CASE("FTABLE reproduces the spec's Mendel example", "[proc_describe]") {
    const auto db = book({{"Count", {6022, 2001}}, {"P", {0.75, 0.25}}}, {{"Color", {"Yellow", "Green"}}});
    const Inputs in = {{"Counts", "Count"}, {"Labels", "Color"}, {"Expectations", "P"}};
    const auto r = run("FTABLE", db, in);
    REQUIRE(r.has_value());
    CHECK(r->scalars.at("statistic") == Approx(0.0149985).epsilon(1e-5));
    CHECK(r->scalars.at("df") == 1.0);
    CHECK(r->scalars.at("p_value") == Approx(0.9025).margin(5e-5));
    const auto& g = r->find_table("gof")->rows;
    CHECK(num(g[0][3]) == Approx(6017.25));
    CHECK(num(g[0][6]) == Approx(0.00374964).epsilon(1e-5));
    CHECK(num(g[1][6]) == Approx(0.0112489).epsilon(1e-5));
    const auto lr = run("FTABLE", db, in, {{"test", "LikelihoodRatio"}});
    REQUIRE(lr.has_value());
    CHECK(lr->scalars.at("statistic") == Approx(0.01500645).epsilon(1e-6));
    const auto ex = run("FTABLE", book({{"n", {6, 14}}}), {{"Counts", "n"}}, {{"test", "Exact"}});
    REQUIRE(ex.has_value());
    CHECK(ex->scalars.at("p_value") == Approx(0.11531830));  // 2 * binom.cdf(6, 20, .5)
}

TEST_CASE("SAMPDIST areas and critical values", "[proc_describe]") {
    const auto db = book({});
    const auto a = run("SAMPDIST", db, {});
    REQUIRE(a.has_value());
    CHECK(a->scalars.at("area") == Approx(0.532807207));  // spec: 0.5328
    const auto t = run("SAMPDIST", db, {}, {{"distribution", "StudentT"}, {"calculate", "CriticalValuesExcluding"}});
    REQUIRE(t.has_value());
    CHECK(t->scalars.at("lower") == Approx(-2.57058184));
    CHECK(t->scalars.at("upper") == Approx(2.57058184));
    const auto c = run("SAMPDIST", db, {}, {{"distribution", "ChiSquared"}, {"calculate", "UpperCriticalValue"}});
    REQUIRE(c.has_value());
    CHECK(c->scalars.at("upper") == Approx(11.07049769));
    const auto f = run("SAMPDIST", db, {}, {{"distribution", "FisherF"}, {"calculate", "AreaAboveUpper"}, {"upper_limit", 8.0}});
    REQUIRE(f.has_value());
    CHECK(f->scalars.at("area") == Approx(0.0179001232));
}

TEST_CASE("SIXSIGMA converts among indices as in the spec", "[proc_describe]") {
    const auto db = book({});
    const auto r = run("SIXSIGMA", db, {}, {{"metric", "ZScore"}, {"value", 3.5}});
    REQUIRE(r.has_value());
    // The spec prints 232.673; the exact normal tail is 232.629 (SciPy).
    CHECK(r->scalars.at("dpm") == Approx(232.6291).epsilon(1e-6));
    CHECK(r->scalars.at("yield_pct") == Approx(99.9767).epsilon(1e-6));
    CHECK(r->scalars.at("cpk") == Approx(1.16667).epsilon(1e-5));
    CHECK(r->scalars.at("sigma_level") == Approx(5.0));
    // Round trip through the other inputs, two-sided
    for (const auto& [metric, value] : std::vector<std::pair<std::string, double>>{
             {"DPM", r->scalars.at("dpm")}, {"DefectsPct", r->scalars.at("defects_pct")}, {"YieldPct", r->scalars.at("yield_pct")},
             {"Cpk", 3.5 / 3.0}, {"SigmaLevel", 5.0}}) {
        const auto b = run("SIXSIGMA", db, {}, {{"metric", metric}, {"value", value}});
        REQUIRE(b.has_value());
        CHECK(b->scalars.at("z_score") == Approx(3.5).epsilon(1e-8));
    }
    // Far tail matters: SciPy root of sf(z) + sf(z + 3) = 0.3
    const auto wide = run("SIXSIGMA", db, {}, {{"metric", "DefectsPct"}, {"value", 30.0}});
    REQUIRE(wide.has_value());
    CHECK(wide->scalars.at("z_score") == Approx(0.52500958).epsilon(1e-7));
}

TEST_CASE("CONTINGENCY adjusted residuals and Fisher's test", "[proc_describe]") {
    const auto table = [](std::vector<double> f) {
        return book({{"f", std::move(f)}}, {{"r", {"a", "a", "b", "b"}}, {"c", {"x", "y", "x", "y"}}});
    };
    const Inputs in = {{"RowVar", "r"}, {"ColVar", "c"}, {"Frequencies", "f"}};
    const auto a = run("CONTINGENCY", table({10, 2, 2, 10}), in);
    REQUIRE(a.has_value());
    // (10 - 6) / sqrt(6 * .5 * .5)
    CHECK(num((*row(*a, "counts", "  (Adj. Resid)"))[1]) == Approx(4.0 / std::sqrt(1.5)));
    // SciPy fisher_exact: mirror-image tables tie exactly
    const auto b = run("CONTINGENCY", table({1000, 1010, 1010, 1000}), in);
    REQUIRE(b.has_value());
    CHECK(b->scalars.at("fisher_pvalue") == Approx(0.7764941342).epsilon(1e-7));
    const auto c = run("CONTINGENCY", table({8, 2, 1, 5}), in);
    REQUIRE(c.has_value());
    CHECK(num(row(*c, "tests", "Fisher's Exact (two-sided)")->back()) == Approx(0.034965034965));
    CHECK(num(row(*c, "tests", "Fisher's Exact (left-tail)")->back()) == Approx(0.999125874126));
    CHECK(num(row(*c, "tests", "Fisher's Exact (right-tail)")->back()) == Approx(0.024475524476));
    // Fractional weights: no exact test, odds ratio from the actual weights
    const auto d = run("CONTINGENCY", table({1.4, 2.4, 3.4, 0.4}), in);
    REQUIRE(d.has_value());
    CHECK(d->scalars.count("fisher_pvalue") == 0);
    CHECK(d->scalars.at("odds_ratio") == Approx(1.4 * 0.4 / (2.4 * 3.4)));
    // Huge counts must be quick
    const auto e = run("CONTINGENCY", table({2e7, 2.001e7, 2e7, 2e7}), in);
    REQUIRE(e.has_value());
    CHECK(e->scalars.at("fisher_pvalue") == Approx(e->scalars.at("p_value")).margin(1e-3));
}

TEST_CASE("CONTINGENCY adjusted residuals match the spec survey", "[proc_describe]") {
    const auto db = book({{"n", {5, 20, 12, 50, 20, 17, 28, 3, 35, 10}}},
                         {{"resp", {"1", "2", "3", "4", "5", "1", "2", "3", "4", "5"}},
                          {"sex", {"Men", "Men", "Men", "Men", "Men", "Women", "Women", "Women", "Women", "Women"}}});
    const auto r = run("CONTINGENCY", db, {{"RowVar", "resp"}, {"ColVar", "sex"}, {"Frequencies", "n"}});
    REQUIRE(r.has_value());
    const auto& rows = r->find_table("counts")->rows;
    double last = kMissing;  // the last residual row is "Agree strongly"
    for (const auto& x : rows) {
        const auto* s = std::get_if<std::string>(&x.front());
        if (s && *s == "  (Adj. Resid)") last = num(x[1]);
    }
    CHECK(last == Approx(1.57).margin(5e-3));
}

TEST_CASE("OUTLIERS: Dixon statistics of the spec, exact p-values", "[proc_describe]") {
    // Order statistics chosen so that the statistics equal the spec's .317073 and .439024 at n = 30.
    std::vector<double> x = {0.0};
    for (int i = 0; i < 26; ++i) x.push_back(0.0 + 0.02 * i);
    x.push_back(0.560976);
    x.push_back(0.682927);
    x.push_back(1.0);
    const auto r = run("OUTLIERS", book({{"x", x}}), {{"Data", "x"}});
    REQUIRE(r.has_value());
    const auto& one = *row(*r, "dixon", "1 outlier on right");
    CHECK(num(one[1]) == Approx(0.317073).epsilon(1e-5));
    CHECK(num(one[2]) == Approx(0.0284).margin(1e-3));  // Monte Carlo, 800000 samples
    CHECK(std::get<std::string>(one[3]) == "Significant");
    CHECK(std::get<std::string>(one[4]) == "Not sig.");
    const auto& two = *row(*r, "dixon", "2 outliers on right");
    CHECK(num(two[1]) == Approx(0.439024).epsilon(1e-5));
    CHECK(num(two[2]) == Approx(0.0088).margin(5e-4));
    CHECK(num((*row(*r, "dixon", "1 outlier on either side"))[2]) == Approx(0.0342).margin(1e-3));

    // n = 8, one-sided and either-side ratio .6 (Monte Carlo, 1.5e6 samples: .0173)
    const auto s = run("OUTLIERS", book({{"x", {0.0, 0.05, 0.1, 0.2, 0.3, 0.35, 0.4, 1.0}}}), {{"Data", "x"}});
    REQUIRE(s.has_value());
    CHECK(s->scalars.at("dixon_statistic") == Approx(0.6));
    CHECK(s->scalars.at("dixon_pvalue") == Approx(0.0173).margin(5e-4));

    std::vector<double> big(31);
    for (std::size_t i = 0; i < big.size(); ++i) big[i] = static_cast<double>(i * i);
    const auto none = run("OUTLIERS", book({{"x", big}}), {{"Data", "x"}});
    REQUIRE(none.has_value());
    CHECK(none->find_table("dixon") == nullptr);  // the spec limits the test to n <= 30
}

TEST_CASE("PROBDIST values, upper tails and added distributions", "[proc_describe]") {
    const auto db = book({});
    const auto far = run("PROBDIST", db, {}, {{"x", 9.0}});
    REQUIRE(far.has_value());
    CHECK(far->scalars.at("upper_tail") == Approx(1.1285884e-19).epsilon(1e-6));
    const auto defaults = run("PROBDIST", db, {});
    REQUIRE(defaults.has_value());
    CHECK(defaults->scalars.at("cdf") == Approx(0.9750021));  // declared default x = 1.96
    struct Case { const char* dist; double p1, p2, x, cdf; };
    for (const auto& c : {Case{"NegativeBinomial", 3, 0.4, 4, 0.580096}, Case{"Geometric", 0.3, 0, 2, 0.657},
                          Case{"Lognormal", 1, 0.5, 3, 0.5781741008}, Case{"ExtremeValue", 2, 3, 4, 0.5984471159}}) {
        const auto r = run("PROBDIST", db, {}, {{"distribution", c.dist}, {"param1", c.p1}, {"param2", c.p2}, {"x", c.x}});
        INFO(c.dist);
        REQUIRE(r.has_value());
        CHECK(r->scalars.at("cdf") == Approx(c.cdf));
        CHECK(r->scalars.at("upper_tail") == Approx(1.0 - c.cdf));
    }
}
