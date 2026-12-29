// Statistics added for D42. Expected values come from the specification's printed examples, SciPy 1.16
// and statsmodels 0.14 unless a comment says otherwise.

#include "describe_test_util.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

using Catch::Approx;
using namespace describe_test;
using nlohmann::json;

namespace {

const std::vector<double> kX = {4.1, 5.2, 3.9, 6.8, 7.1, 5.5, 8.0, 6.2, 4.8, 7.7, 5.9, 6.6};
const std::vector<double> kY = {2.2, 2.9, 2.4, 3.1, 4.0, 2.7, 4.4, 3.0, 2.8, 3.9, 3.6, 3.2};
const std::vector<double> kZ = {10, 8, 11, 9, 6, 9.5, 5, 7, 9.8, 7.2, 6.5, 8.8};
const std::vector<double> kW = {1, 4, 2, 8, 5, 7, 3, 9, 6, 2.5, 4.5, 7.5};

// Table given as counts[row][col] with text labels, entered row by row.
st::model::DataBook table_book(const std::vector<std::string>& rows, const std::vector<std::string>& cols,
                               const std::vector<std::vector<double>>& counts) {
    std::vector<std::string> r, c;
    std::vector<double> f;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        for (std::size_t j = 0; j < cols.size(); ++j) {
            r.push_back(rows[i]);
            c.push_back(cols[j]);
            f.push_back(counts[i][j]);
        }
    }
    return book({{"f", f}}, {{"r", r}, {"c", c}});
}

const Inputs kTable = {{"RowVar", "r"}, {"ColVar", "c"}, {"Frequencies", "f"}};

double cell(const st::engine::ProcedureOutput& out, const std::string& table, const std::string& label, std::size_t col) {
    const auto* r = row(out, table, label);
    INFO(table << " / " << label);
    REQUIRE(r != nullptr);
    REQUIRE(col < r->size());
    return num((*r)[col]);
}

}  // namespace

TEST_CASE("CONTINGENCY measures match the spec's opinion poll", "[proc_describe]") {
    const auto db = table_book({"Disagree strongly", "Disagree", "No opinion", "Agree", "Agree strongly"}, {"Men", "Women"},
                               {{5, 17}, {20, 28}, {12, 3}, {50, 35}, {20, 10}});
    const auto r = run("CONTINGENCY", db, kTable, {{"level_order", "appearance"}});
    REQUIRE(r.has_value());
    const auto near4 = [](double v) { return Approx(v).margin(5.1e-5); };  // the page prints 4 decimals
    struct Dir { const char* name; double sym, rows, cols; };
    for (const auto& d : {Dir{"Lambda", 0.0962, 0.0, 0.2151}, Dir{"Uncertainty coefficient", 0.0451, 0.0335, 0.0692},
                          Dir{"Somers' D", -0.2100, -0.2573, -0.1774}}) {
        CHECK(cell(*r, "directional", d.name, 1) == near4(d.sym));
        CHECK(cell(*r, "directional", d.name, 2) == near4(d.rows));
        CHECK(cell(*r, "directional", d.name, 3) == near4(d.cols));
    }
    CHECK(blank((*row(*r, "directional", "Eta"))[1]));
    CHECK(cell(*r, "directional", "Eta", 2) == near4(0.2481));
    CHECK(cell(*r, "directional", "Eta", 3) == near4(0.3031));
    CHECK(cell(*r, "measures", "Contingency coefficient (C)", 1) == near4(0.2900));
    CHECK(cell(*r, "measures", "Conditional gamma", 1) == near4(-0.3497));
    CHECK(cell(*r, "measures", "Pearson's R", 1) == near4(-0.2481));
    CHECK(cell(*r, "measures", "Pearson's R", 2) == Approx(0.00039657809).epsilon(1e-7));
    CHECK(cell(*r, "measures", "Pearson's R", 3) == 198.0);
    CHECK(cell(*r, "measures", "Kendall's tau-b", 1) == Approx(-0.2136281053811805));
    CHECK(cell(*r, "measures", "Kendall's tau-b", 2) == Approx(0.00097742622).epsilon(1e-7));
    CHECK(cell(*r, "measures", "Kendall's tau-c", 1) == Approx(-0.256));
    CHECK(cell(*r, "tests", "Likelihood Ratio", 1) == Approx(19.116310097));
    CHECK(cell(*r, "tests", "Likelihood Ratio", 3) == Approx(0.00074564831478));
    CHECK(cell(*r, "tests", "Linear Trend", 3) == near4(0.0005));
    CHECK(cell(*r, "tests", "Mann-Whitney U (ordinal rows)", 1) == Approx(6255.5));
    CHECK(cell(*r, "tests", "Mann-Whitney U (ordinal rows)", 3) == Approx(0.00098191756900));
    CHECK(cell(*r, "mean_ranks", "Men", 2) == Approx(112.463).epsilon(1e-5));
    CHECK(cell(*r, "mean_ranks", "Women", 2) == Approx(86.7366).epsilon(1e-5));
    CHECK(r->find_table("odds") == nullptr);
    CHECK(r->find_table("rank_comparisons") == nullptr);

    // Alphabetical order (the default) changes the ordinal statistics but not the nominal ones.
    const auto sorted = run("CONTINGENCY", db, kTable);
    REQUIRE(sorted.has_value());
    CHECK(sorted->scalars.at("gamma") != Approx(r->scalars.at("gamma")));
    CHECK(sorted->scalars.at("lr_chi2") == Approx(r->scalars.at("lr_chi2")));
}

TEST_CASE("CONTINGENCY compares mean ranks of more than two columns", "[proc_describe]") {
    const auto db = table_book({"a", "b", "c", "d"}, {"p", "q", "r"}, {{8, 3, 1}, {5, 6, 4}, {2, 7, 9}, {1, 3, 8}});
    const auto r = run("CONTINGENCY", db, kTable);
    REQUIRE(r.has_value());
    CHECK(cell(*r, "tests", "Kruskal-Wallis H (ordinal rows)", 1) == Approx(14.882955200635));
    CHECK(cell(*r, "tests", "Kruskal-Wallis H (ordinal rows)", 3) == Approx(0.00058641806554667));
    CHECK(cell(*r, "mean_ranks", "q", 2) == Approx(28.92105263157895));
    CHECK(cell(*r, "measures", "Kendall's tau-b", 1) == Approx(0.4507560562687835));
    CHECK(cell(*r, "measures", "Kendall's tau-b", 2) == Approx(9.392206888558502e-05));
    CHECK(cell(*r, "directional", "Somers' D", 3) == Approx(0.4253731343283582));
    CHECK(cell(*r, "rank_comparisons", "p - q", 2) == Approx(17.28125 - 28.92105263157895));
    CHECK(cell(*r, "rank_comparisons", "p - q", 3) == Approx(13.482750984090933));
    CHECK(std::get<std::string>((*row(*r, "rank_comparisons", "p - r"))[1]) == "*");
    CHECK(std::get<std::string>((*row(*r, "rank_comparisons", "p - q"))[1]).empty());
}

TEST_CASE("CONTINGENCY scores numeric categories by their values", "[proc_describe]") {
    const auto db = book({{"r", kY}, {"c", {1, 5, 1, 5, 20, 1, 20, 5, 1, 20, 20, 5}}});
    const auto r = run("CONTINGENCY", db, {{"RowVar", "r"}, {"ColVar", "c"}});
    REQUIRE(r.has_value());
    // scipy.stats.pearsonr of the two columns
    CHECK(cell(*r, "measures", "Pearson's R", 1) == Approx(0.9237926864452345));
    CHECK(cell(*r, "measures", "Pearson's R", 2) == Approx(1.7793393883780803e-05));
}

TEST_CASE("CONTINGENCY odds ratio and relative risk match the spec's aspirin study", "[proc_describe]") {
    const auto db = table_book({"Placebo", "Aspirin"}, {"Heart attack", "No heart attack"}, {{189, 10845}, {104, 10933}});
    const auto r = run("CONTINGENCY", db, kTable, {{"level_order", "appearance"}});
    REQUIRE(r.has_value());
    CHECK(r->scalars.at("odds_ratio") == Approx(1.8320539419087136));
    CHECK(r->scalars.at("odds_ratio_lower") == Approx(1.4400423918486245));
    CHECK(r->scalars.at("odds_ratio_upper") == Approx(2.3307797500006435));
    CHECK(r->scalars.at("relative_risk") == Approx(1.8178017944535074));
    CHECK(r->scalars.at("relative_risk_lower") == Approx(1.4330309030505628));
    CHECK(r->scalars.at("relative_risk_upper") == Approx(2.305884232422446));
    CHECK(std::get<std::string>((*row(*r, "odds", "Odds ratio"))[1]) == "Placebo");
    const auto inv = run("CONTINGENCY", db, kTable, {{"level_order", "appearance"}, {"denominator_row", 1}});
    REQUIRE(inv.has_value());
    CHECK(inv->scalars.at("odds_ratio") == Approx(1.0 / 1.8320539419087136));
    CHECK(inv->scalars.at("relative_risk_upper") == Approx(1.0 / 1.4330309030505628));

    // Zero cells: no made-up limits.
    const auto zero = run("CONTINGENCY", table_book({"a", "b"}, {"x", "y"}, {{0, 5}, {4, 6}}), kTable);
    REQUIRE(zero.has_value());
    CHECK(zero->scalars.at("odds_ratio") == 0.0);
    CHECK(zero->scalars.at("relative_risk") == 0.0);
    CHECK(zero->scalars.count("odds_ratio_lower") == 0);
    CHECK(zero->scalars.count("relative_risk_upper") == 0);
    // Perfect association: r = 1 has no t statistic.
    const auto perfect = run("CONTINGENCY", table_book({"a", "b"}, {"x", "y"}, {{7, 0}, {0, 7}}), kTable);
    REQUIRE(perfect.has_value());
    CHECK(perfect->scalars.at("gamma") == Approx(1.0));
    CHECK(perfect->scalars.at("tau_b") == Approx(1.0));
    CHECK(blank((*row(*perfect, "measures", "Pearson's R"))[2]));
    CHECK(cell(*perfect, "directional", "Uncertainty coefficient", 1) == Approx(1.0));
}

TEST_CASE("MULTVAR confidence intervals", "[proc_describe]") {
    const auto r = run("MULTVAR", book({{"x", kX}, {"z", kZ}}), {{"Data", "x, z"}}, {{"confidence_level", 95.0}});
    REQUIRE(r.has_value());
    const std::vector<double> x = {5.983333333333333, 0.3843202053002421, 5.137450264747469, 6.829216401919198,
                                   1.3313242439106419, 0.94310364, 2.26042617};
    const std::vector<double> z = {8.15, 0.5276448530110865, 6.98866150872845, 9.31133849127155,
                                   1.8278153875348278, 1.29481556, 3.10340757};
    for (std::size_t j = 0; j < x.size(); ++j) {
        CHECK(cell(*r, "confidence_intervals", "x", j + 1) == Approx(x[j]).epsilon(1e-8));
        CHECK(cell(*r, "confidence_intervals", "z", j + 1) == Approx(z[j]).epsilon(1e-8));
    }
    CHECK(r->find_table("partial") == nullptr);  // nothing to partial out
}

TEST_CASE("MULTVAR partial correlations match regression residuals", "[proc_describe]") {
    const auto db = book({{"x", kX}, {"y", kY}, {"z", kZ}, {"w", kW}, {"k", std::vector<double>(12, 3.0)}});
    const auto all = run("MULTVAR", db, {{"Data", "x, y, z, w"}});
    REQUIRE(all.has_value());
    const auto& a = all->find_table("partial")->rows;  // value and p-value rows alternate
    CHECK(num(a[0][2]) == Approx(0.8025558836902851));
    CHECK(num(a[1][2]) == Approx(0.005199562340474535));
    CHECK(num(a[4][4]) == Approx(-0.220833089716822));
    CHECK(num(a[5][4]) == Approx(0.5398044148076517));
    CHECK(all->scalars.at("partial_r_0_1") == Approx(0.8025558836902851));

    const auto one = run("MULTVAR", db, {{"Data", "x, y, z, w"}, {"PartialOut", "z"}});
    REQUIRE(one.has_value());
    const auto& b = one->find_table("partial")->rows;
    CHECK(num(b[0][2]) == Approx(0.7131383461588916));
    CHECK(num(b[1][2]) == Approx(0.013751783453913764));
    CHECK(num(b[2][4]) == Approx(-0.11428725668503593));
    CHECK(num(b[3][4]) == Approx(0.7379305257602314));
    CHECK(blank(b[0][3]));
    CHECK(blank(b[4][1]));

    // A constant variable is left out instead of spoiling the others.
    const auto constant = run("MULTVAR", db, {{"Data", "x, y, z, w, k"}});
    REQUIRE(constant.has_value());
    const auto& c = constant->find_table("partial")->rows;
    CHECK(num(c[0][2]) == Approx(0.8025558836902851));
    CHECK(num(c[1][2]) == Approx(0.005199562340474535));
    CHECK(blank(c[0][5]));

    CHECK_FALSE(run("MULTVAR", db, {{"Data", "x, y"}, {"PartialOut", "z"}}).has_value());
}

TEST_CASE("MULTVAR does not invent partial correlations for dependent variables", "[proc_describe]") {
    std::vector<double> sum;
    for (std::size_t i = 0; i < kX.size(); ++i) sum.push_back(kX[i] + kY[i]);
    const auto r = run("MULTVAR", book({{"x", kX}, {"y", kY}, {"s", sum}}), {{"Data", "x, y, s"}});
    REQUIRE(r.has_value());
    CHECK(blank(r->find_table("partial")->rows[0][2]));
    CHECK_FALSE(r->find_table("partial")->footnotes.empty());
    const auto few = run("MULTVAR", book({{"x", {1, 2, 4}}, {"y", {3, 1, 2}}, {"z", {5, 5, 9}}}), {{"Data", "x, y, z"}});
    REQUIRE(few.has_value());
    CHECK(few->find_table("partial") == nullptr);
    CHECK_FALSE(few->warnings.empty());
}

TEST_CASE("ONEVAR one-sided tests", "[proc_describe]") {
    const auto db = book({{"x", kX}});
    struct Case { const char* alt; double t, sign, rank; };
    for (const auto& c : {Case{"two-sided", 0.2086286046623312, 0.3876953125, 0.2333984375},
                          Case{"greater", 0.1043143023311656, 0.19384765625, 0.11669921875},
                          Case{"less", 0.8956856976688343, 0.927001953125, 0.898193359375}}) {
        INFO(c.alt);
        const auto r = run("ONEVAR", db, {{"Data", "x"}}, {{"null_mean", 5.47}, {"alternative", c.alt}});
        REQUIRE(r.has_value());
        CHECK(r->scalars.at("t_pvalue") == Approx(c.t));
        CHECK(r->scalars.at("sign_pvalue") == Approx(c.sign));
        CHECK(r->scalars.at("signed_rank_pvalue") == Approx(c.rank));
        CHECK(r->scalars.count("sigma_pvalue") == 0);
    }
    for (const auto& [alt, p] : {std::pair{"two-sided", 0.519076766096362}, std::pair{"less", 0.740461616951819},
                                 std::pair{"greater", 0.259538383048181}}) {
        const auto r = run("ONEVAR", db, {{"Data", "x"}}, {{"null_sigma", 1.2}, {"sigma_alternative", alt}});
        REQUIRE(r.has_value());
        CHECK(r->scalars.at("sigma_chi2") == Approx(13.539351851851851));
        CHECK(r->scalars.at("sigma_pvalue") == Approx(p));
    }
    for (const json& bad : std::vector<json>{{{"null_sigma", 0.0}}, {{"alternative", "up"}}, {{"interval_type", "x"}},
                                             {{"bootstrap", true}, {"bootstrap_samples", 5}}}) {
        CHECK_FALSE(run("ONEVAR", db, {{"Data", "x"}}, bad).has_value());
    }
}

TEST_CASE("ONEVAR one-sided confidence bounds", "[proc_describe]") {
    const auto db = book({{"x", kX}});
    const auto lo = run("ONEVAR", db, {{"Data", "x"}}, {{"interval_type", "lower"}, {"confidence_level", 95.0}});
    const auto hi = run("ONEVAR", db, {{"Data", "x"}}, {{"interval_type", "upper"}, {"confidence_level", 95.0}});
    REQUIRE((lo.has_value() && hi.has_value()));
    CHECK(lo->scalars.at("ci_mean_lower") == Approx(5.293138511113551));
    CHECK(lo->scalars.at("ci_stddev_lower") == Approx(0.99545423).epsilon(1e-7));
    CHECK(lo->scalars.count("ci_mean_upper") == 0);
    CHECK(blank((*row(*lo, "confidence_intervals", "Mean"))[3]));
    CHECK(hi->scalars.at("ci_mean_upper") == Approx(6.673528155553115));
    CHECK(hi->scalars.at("ci_stddev_upper") == Approx(2.06439836).epsilon(1e-7));
    CHECK(hi->scalars.count("ci_mean_lower") == 0);
}

TEST_CASE("ONEVAR bootstrap intervals are seeded and match an independent bootstrap", "[proc_describe]") {
    const auto db = book({{"x", kX}});
    const auto boot = [&](int seed, int samples, const char* type) {
        const auto r = run("ONEVAR", db, {{"Data", "x"}}, {{"bootstrap", true}, {"bootstrap_samples", samples}, {"seed", seed},
                                                          {"interval_type", type}, {"confidence_level", 95.0}});
        REQUIRE(r.has_value());
        return r->scalars;
    };
    // NumPy percentiles of 2,000,000 resamples; the margins are about four Monte Carlo standard errors.
    const auto s = boot(7, 100000, "two-sided");
    CHECK(s.at("boot_mean_lower") == Approx(5.258333).margin(0.02));
    CHECK(s.at("boot_mean_upper") == Approx(6.700000).margin(0.02));
    CHECK(s.at("boot_stddev_lower") == Approx(0.843693).margin(0.015));
    CHECK(s.at("boot_stddev_upper") == Approx(1.623968).margin(0.015));
    CHECK(s.at("boot_median_lower") == Approx(5.0).margin(0.01));
    CHECK(s.at("boot_median_upper") == Approx(6.95).margin(0.01));
    const auto one = boot(7, 100000, "lower");
    CHECK(one.at("boot_mean_lower") == Approx(5.375).margin(0.02));
    CHECK(one.count("boot_mean_upper") == 0);

    CHECK(boot(7, 500, "two-sided") == boot(7, 500, "two-sided"));
    CHECK(boot(7, 500, "two-sided") != boot(8, 500, "two-sided"));
    CHECK(run("ONEVAR", db, {{"Data", "x"}})->scalars.count("boot_mean_lower") == 0);
}

TEST_CASE("TOLERANCELIMS accepts the spec's summary statistics", "[proc_describe]") {
    const st::model::DataBook db;
    const json summary = {{"sample_size", 25}, {"sample_mean", 40.75}, {"sample_stddev", 1.37}, {"confidence_level", 99.0},
                          {"proportion", 95.0}};
    const auto r = run("TOLERANCELIMS", db, {}, summary);
    REQUIRE(r.has_value());
    // The spec prints K = 2.98409 (36.6618 to 44.8382).
    CHECK(r->scalars.at("k_two_sided") == Approx(2.98409).epsilon(5e-6));
    CHECK(r->scalars.at("ltl") == Approx(36.6618).epsilon(2e-6));
    CHECK(r->scalars.at("utl") == Approx(44.8382).epsilon(2e-6));
    CHECK(r->scalars.at("nonparam_required_n") == 130.0);  // spec
    CHECK(row(*r, "summary", "Minimum") == nullptr);
    REQUIRE(r->plots.size() == 1);
    CHECK(r->plots[0].series.size() == 1);

    // Same limits from a column with these statistics.
    const auto data = run("TOLERANCELIMS", book({{"x", kX}}), {{"Data", "x"}});
    REQUIRE(data.has_value());
    const auto same = run("TOLERANCELIMS", db, {}, {{"sample_size", 12}, {"sample_mean", data->scalars.at("mean")},
                                                    {"sample_stddev", data->scalars.at("stddev")}});
    REQUIRE(same.has_value());
    CHECK(same->scalars.at("utl") == Approx(data->scalars.at("utl")));

    struct Need { double p, conf; bool two; double n; };
    for (const auto& c : {Need{95, 95, true, 93}, Need{95, 95, false, 59}, Need{90, 95, true, 46}}) {
        json o = summary;
        o["proportion"] = c.p;
        o["confidence_level"] = c.conf;
        o["two_sided"] = c.two;
        CHECK(run("TOLERANCELIMS", db, {}, o)->scalars.at("nonparam_required_n") == c.n);
    }

    CHECK_FALSE(run("TOLERANCELIMS", db, {}).has_value());
    CHECK_FALSE(run("TOLERANCELIMS", book({{"x", kX}}), {{"Data", "x"}}, summary).has_value());
    for (const auto& [key, v] : std::vector<std::pair<std::string, json>>{{"sample_size", 1}, {"sample_size", nullptr},
                                                                        {"sample_stddev", 0.0}, {"sample_mean", nullptr}}) {
        json o = summary;
        o[key] = v;
        INFO(o.dump());
        CHECK_FALSE(run("TOLERANCELIMS", db, {}, o).has_value());
    }
}

TEST_CASE("PROBDIST distributions of the specification", "[proc_describe]") {
    struct Case {
        const char* dist;
        std::vector<double> params;
        double x, pdf, cdf, sf, p, q;
    };
    const std::vector<Case> cases = {
        {"Bernoulli", {0.3}, 0.0, 0.7, 0.7, 0.3, 0.3, 0},
        {"Bernoulli", {0.3}, 1.0, 0.3, 1, 0, 0.99, 1},
        {"DiscreteUniform", {-3.0, 6.0}, -2.0, 0.1, 0.2, 0.8, 0.3, -1},
        {"DiscreteUniform", {-3.0, 6.0}, 5.0, 0.1, 0.9, 0.1, 0.99, 6},
        {"Hypergeometric", {500.0, 60.0, 40.0}, 4.0, 0.19566709849, 0.461375838822, 0.538624161178, 0.3, 4},
        {"Hypergeometric", {500.0, 60.0, 40.0}, 17.0, 2.34268346718e-07, 0.99999996523, 3.4770073929e-08, 0.99, 10},
        {"Hypergeometric", {1e6, 3e5, 1e4}, 3050.0, 0.004782438428, 0.86590361, 0.13409639, 0.3, 2976},
        {"ZeroInflatedNegativeBinomial", {2.5, 0.4, 0.2}, 0.0, 0.2809543081, 0.2809543081, 0.7190456919, 0.3, 1},
        {"ZeroInflatedNegativeBinomial", {2.5, 0.4, 0.2}, 14.0, 0.0028410583099, 0.994625046496, 0.0053749535045, 0.99, 13},
        {"ZeroInflatedPoisson", {3.5, 0.25}, 0.0, 0.272648037567, 0.272648037567, 0.727351962433, 0.3, 1},
        {"ZeroInflatedPoisson", {3.5, 0.25}, 9.0, 0.0049190353436, 0.997513791802, 0.00248620819847, 0.99, 8},
        {"Beta4", {2.0, 3.5, 10.0, 14.0}, 11.0, 0.479527738228, 0.31496037396, 0.68503962604, 0.3, 10.9687138634},
        {"Beta4", {2.0, 3.5, 10.0, 14.0}, 13.7, 0.00561067945991, 0.999510419476, 0.000489580524301, 0.99, 13.2705784204},
        {"BirnbaumSaunders", {0.7, 3.0}, 2.0, 0.245350421185, 0.279875349629, 0.720124650371, 0.3, 2.08248579136},
        {"BirnbaumSaunders", {0.7, 3.0}, 20.0, 0.000310357066796, 0.999141526506, 0.00085847349411, 0.99, 13.2776542392},
        {"Erlang", {3.0, 0.5}, 4.0, 0.135335283237, 0.323323583817, 0.676676416183, 0.3, 3.82755158825},
        {"Erlang", {3.0, 0.5}, 40.0, 2.06115362244e-07, 0.999999544485, 4.55514950559e-07, 0.99, 16.8118938298},
        {"Exponential2", {2.0, 0.5}, 3.0, 0.303265329856, 0.393469340287, 0.606530659713, 0.3, 2.71334988788},
        {"Exponential2", {2.0, 0.5}, 50.0, 1.88756727214e-11, 0.999999999962, 3.77513454428e-11, 0.99, 11.210340372},
        {"ExponentialPower", {1.0, 0.5, 2.0}, 0.0, 0.132631754104, 0.351184688748, 0.648815311252, 0.3, -0.408032313998},
        {"ExponentialPower", {1.0, 0.5, 2.0}, 20.0, 6.91488213291e-06, 0.999990423505, 9.57649544953e-06, 0.99, 9.32516289168},
        {"ExponentialPower", {1.0, -0.5, 2.0}, 0.0, 0.224796592311, 0.269504682435, 0.730495317565, 0.3, 0.134661923356},
        {"ExponentialPower", {1.0, -0.5, 2.0}, 6.0, 7.63919025581e-10, 0.999999999953, 4.71616269285e-11, 0.99, 3.78760803585},
        {"FoldedNormal", {1.5, 2.0}, 0.5, 0.297018025642, 0.149882284795, 0.850117715205, 0.3, 1.01531652011},
        {"FoldedNormal", {1.5, 2.0}, 14.0, 6.5701900055e-10, 0.999999999795, 2.05230937149e-10, 0.99, 6.15754144942},
        {"Gamma3", {2.5, 0.5, -1.0}, 2.0, 0.154180329804, 0.300014164121, 0.699985835879, 0.3, 1.99990813276},
        {"Gamma3", {2.5, 0.5, -1.0}, 45.0, 4.25747861145e-09, 0.999999990918, 9.08210581889e-09, 0.99, 14.0862724694},
        {"GeneralizedGamma", {1.0, 0.5, 0.8}, 2.0, 0.322210813631, 0.386286799432, 0.613713200568, 0.3, 1.73069043928},
        {"GeneralizedGamma", {1.0, 0.5, 0.8}, 9.0, 0.000197326241077, 0.9998900481, 0.000109951900329, 0.99, 6.16857398063},
        {"GeneralizedLogistic", {1.0, 2.0, 0.6}, 0.0, 0.104090352912, 0.557414477776, 0.442585522224, 0.3, -2.72448056541},
        {"GeneralizedLogistic", {1.0, 2.0, 0.6}, 40.0, 1.01948034031e-09, 0.999999997961, 2.03896068615e-09, 0.99, 9.16187326455},
        {"HalfNormal", {2.0, -1.0}, 1.0, 0.241970724519, 0.682689492137, 0.317310507863, 0.3, -0.229359067185},
        {"HalfNormal", {2.0, -1.0}, 12.0, 2.66955661476e-10, 0.99999999992, 8.03200116772e-11, 0.99, 4.1516586071},
        {"InverseGaussian", {3.0, 5.0}, 2.0, 0.274493077559, 0.416925601394, 0.583074398606, 0.3, 1.60370973808},
        {"InverseGaussian", {3.0, 5.0}, 30.0, 6.35660804283e-06, 0.999980201225, 1.97987750805e-05, 0.99, 11.685731835},
        {"JohnsonSB", {1.0, 4.0, 0.5, 1.2}, 2.0, 0.45668071682, 0.20658303541, 0.79341696459, 0.3, 2.19465666848},
        {"JohnsonSB", {1.0, 4.0, 0.5, 1.2}, 4.8, 0.000739343293823, 0.999972503639, 2.7496361461e-05, 0.99, 4.28330565431},
        {"JohnsonSL", {1.0, 0.5, 1.2}, 2.0, 0.422478392117, 0.691462461274, 0.308537538726, 0.3, 1.42585043159},
        {"JohnsonSL", {1.0, 0.5, 1.2}, 40.0, 7.64271342558e-08, 0.999999511646, 4.88354349082e-07, 0.99, 5.5811797931},
        {"JohnsonSU", {1.0, 4.0, 0.5, 1.2}, -3.0, 0.0724418763973, 0.288542282334, 0.711457717666, 0.3, -2.84478375126},
        {"JohnsonSU", {1.0, 4.0, 0.5, 1.2}, 60.0, 2.44191910704e-07, 0.999997474339, 2.5256609162e-06, 0.99, 9.72579082219},
        {"Loglogistic3", {1.0, 0.4, 2.0}, 4.0, 0.270684408863, 0.317099828023, 0.682900171977, 0.3, 3.93688469657},
        {"Loglogistic3", {1.0, 0.4, 2.0}, 100.0, 3.26793686938e-06, 0.99987188046, 0.000128119539896, 0.99, 19.0823871257},
        {"Lognormal3", {1.0, 0.4, 2.0}, 4.0, 0.371561541449, 0.22150150443, 0.77849849557, 0.3, 4.20392485287},
        {"Lognormal3", {1.0, 0.4, 2.0}, 20.0, 7.82928953563e-07, 0.999998854674, 1.14532617938e-06, 0.99, 8.89322571989},
        {"Maxwell", {2.0, 1.0}, 3.0, 0.241970724519, 0.198748043099, 0.801251956901, 0.3, 3.38633798364},
        {"Maxwell", {2.0, 1.0}, 15.0, 4.4760130001e-10, 0.99999999987, 1.30445710805e-10, 0.99, 7.73642835044},
        {"NoncentralChiSquared", {4.0, 2.5}, 5.0, 0.106566677819, 0.433313465269, 0.566686534731, 0.3, 3.79191740565},
        {"NoncentralChiSquared", {4.0, 2.5}, 50.0, 7.34888051648e-08, 0.9999998095, 1.90499596884e-07, 0.99, 19.8497002084},
        {"NoncentralChiSquared", {3.0, 0.0}, 5.0, 0.0732249128096, 0.828202855703, 0.171797144297, 0.3, 1.42365224304},
        {"NoncentralChiSquared", {3.0, 0.0}, 50.0, 3.91771663275e-11, 0.99999999992, 7.98917924495e-11, 0.99, 11.3448667301},
        {"NoncentralF", {3.0, 12.0, 4.0}, 2.0, 0.23307810868, 0.47046162142, 0.52953837858, 0.3, 1.33577355057},
        {"NoncentralF", {3.0, 12.0, 4.0}, 25.0, 8.87196288388e-05, 0.99952473865, 0.000475261349997, 0.99, 12.1243457166},
        {"NoncentralT", {8.0, 1.5}, 1.0, 0.33834519927, 0.302998733882, 0.697001266118, 0.3, 0.991120802173},
        {"NoncentralT", {8.0, 1.5}, 12.0, 2.74465054408e-05, 0.999955454349, 4.45456512725e-05, 0.99, 5.31914851752},
        {"Rayleigh", {2.0, 1.0}, 2.0, 0.389400391536, 0.221199216929, 0.778800783071, 0.3, 2.19444538417},
        {"Rayleigh", {2.0, 1.0}, 10.0, 7.22352624834e-09, 0.999999998395, 1.60522805519e-09, 0.99, 5.29193205258},
        {"SmallestExtremeValue", {2.0, 3.0}, 0.0, 0.102417664705, 0.401552884145, 0.598447115855, 0.3, -1.09279129948},
        {"SmallestExtremeValue", {2.0, 3.0}, 10.0, 2.69567554989e-06, 0.999999438085, 5.61914521751e-07, 0.99, 6.58153887742},
        {"Triangular", {1.0, 2.0, 5.0}, 1.6, 0.3, 0.09, 0.91, 0.3, 2.10172465076},
        {"Triangular", {1.0, 2.0, 5.0}, 4.9, 0.0166666666667, 0.999166666667, 0.000833333333333, 0.99, 4.65358983849},
        {"U", {2.0, 1.0}, 0.0, 0.183776298474, 0.333333333333, 0.666666666667, 0.3, -0.175570504585},
        {"U", {2.0, 1.0}, 2.95, 0.716253203381, 0.928674621439, 0.071325378561, 0.99, 2.99901312073},
        {"Weibull3", {1.7, 3.0, 2.0}, 4.0, 0.25827210363, 0.39464000891, 0.60535999109, 0.3, 3.63588284029},
        {"Weibull3", {1.7, 3.0, 2.0}, 20.0, 1.46031024447e-09, 0.999999999265, 7.35210312314e-10, 0.99, 9.36657771596},
    };
    const st::model::DataBook db;
    for (const auto& c : cases) {
        INFO(c.dist << " x = " << c.x);
        json o = {{"distribution", c.dist}, {"x", c.x}, {"p", c.p}};
        for (std::size_t i = 0; i < c.params.size(); ++i) o["param" + std::to_string(i + 1)] = c.params[i];
        const auto r = run("PROBDIST", db, {}, o);
        REQUIRE(r.has_value());
        CHECK(r->scalars.at("pdf") == Approx(c.pdf).epsilon(1e-8));
        CHECK(r->scalars.at("cdf") == Approx(c.cdf).epsilon(1e-8));
        CHECK(r->scalars.at("upper_tail") == Approx(c.sf).epsilon(1e-6));
        CHECK(r->scalars.at("quantile") == Approx(c.q).epsilon(1e-8).margin(1e-12));
    }
}

TEST_CASE("PROBDIST quantiles invert the cdf for every distribution", "[proc_describe]") {
    const auto choices = registry().find("PROBDIST")->options().front().enum_choices;
    CHECK(choices.size() == 50);
    const st::model::DataBook db;
    for (const auto& dist : choices) {
        for (const double p : {1e-5, 0.02, 0.5, 0.9, 0.99999}) {
            INFO(dist << " p = " << p);
            const auto q = run("PROBDIST", db, {}, {{"distribution", dist}, {"p", p}});
            REQUIRE(q.has_value());
            const double x = q->scalars.at("quantile");
            const auto at = run("PROBDIST", db, {}, {{"distribution", dist}, {"x", x}});
            REQUIRE(at.has_value());
            CHECK(at->scalars.at("cdf") + at->scalars.at("upper_tail") == Approx(1.0));
            if (at->plots.at(0).kind == st::engine::PlotKind::Bar) {
                CHECK(at->scalars.at("cdf") >= p * (1.0 - 1e-12));
                const auto below = run("PROBDIST", db, {}, {{"distribution", dist}, {"x", x - 1.0}});
                CHECK(below->scalars.at("cdf") < p);
            } else {
                CHECK(at->scalars.at("cdf") == Approx(p).epsilon(1e-6));
            }
            for (const auto& plot : at->plots) CHECK_FALSE(plot.series.at(0).x.empty());
        }
    }
}

TEST_CASE("PROBDIST rejects parameters outside their range", "[proc_describe]") {
    const st::model::DataBook db;
    struct Case { const char* dist; std::vector<double> params; };
    for (const auto& c : std::vector<Case>{{"Triangular", {0, 5, 1}}, {"Triangular", {1, 1, 1}}, {"Beta4", {1, 1, 4, 4}},
                                           {"DiscreteUniform", {3, 1}}, {"DiscreteUniform", {0.5, 2}}, {"Hypergeometric", {10, 11, 2}},
                                           {"Hypergeometric", {10, 2, 11}}, {"Erlang", {1.5, 1}}, {"ExponentialPower", {0, -1, 1}},
                                           {"NoncentralT", {5, -1}}, {"ZeroInflatedPoisson", {1, 1}}, {"Rayleigh", {0, 0}}}) {
        json o = {{"distribution", c.dist}};
        for (std::size_t i = 0; i < c.params.size(); ++i) o["param" + std::to_string(i + 1)] = c.params[i];
        INFO(o.dump());
        CHECK_FALSE(run("PROBDIST", db, {}, o).has_value());
    }
}

TEST_CASE("PROBDIST survives extreme parameters in reasonable time", "[proc_describe]") {
    const st::model::DataBook db;
    const auto options = registry().find("PROBDIST")->options();
    for (const auto& dist : options.front().enum_choices) {
        for (const double big : {1e-100, 1e-6, 3.0, 1e5, 1e9, 1e100}) {
            for (int slot = 1; slot <= 4; ++slot) {
                const json o = {{"distribution", dist}, {"param" + std::to_string(slot), big}};
                INFO(o.dump());
                const auto start = std::chrono::steady_clock::now();
                const auto r = run("PROBDIST", db, {}, o);  // a result or an error, but no exception
                if (r.has_value()) {
                    for (const auto& [key, v] : r->scalars) {
                        INFO(key);
                        CHECK_FALSE(std::isnan(v));
                    }
                    CHECK(r->scalars.at("cdf") >= 0.0);
                    CHECK(r->scalars.at("cdf") <= 1.0 + 1e-9);
                }
                CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(5));
            }
        }
    }
}

// =============================================================================
//  Statistics that depend on st_math (D7, D14, D22-D25, D27, D34)
// =============================================================================

namespace {

// Body temperatures of the One Variable Analysis specification (n = 130), as value and frequency.
st::model::DataBook body_temperature() {
    const std::vector<std::pair<double, int>> freq = {
        {96.3, 1}, {96.4, 1}, {96.7, 2}, {96.8, 1}, {96.9, 1}, {97.0, 1}, {97.1, 3}, {97.2, 3}, {97.3, 1}, {97.4, 5}, {97.5, 2},
        {97.6, 4}, {97.7, 3}, {97.8, 7}, {97.9, 5}, {98.0, 11}, {98.1, 3}, {98.2, 10}, {98.3, 5}, {98.4, 9}, {98.5, 3}, {98.6, 10},
        {98.7, 8}, {98.8, 10}, {98.9, 2}, {99.0, 5}, {99.1, 3}, {99.2, 3}, {99.3, 2}, {99.4, 2}, {99.5, 1}, {99.9, 1}, {100.0, 1},
        {100.8, 1}};
    std::vector<double> x;
    for (const auto& [v, n] : freq) x.insert(x.end(), static_cast<std::size_t>(n), v);
    return book({{"T", x}});
}

}  // namespace

TEST_CASE("ONEVAR reproduces the spec's body temperature analysis", "[proc_describe]") {
    const auto r = run("ONEVAR", body_temperature(), {{"Data", "T"}}, {{"null_mean", 98.6}, {"confidence_level", 95.0}});
    REQUIRE(r.has_value());
    CHECK(cell(*r, "summary", "Gini coefficient", 1) == Approx(0.00414872).epsilon(2e-6));
    CHECK(cell(*r, "summary", "Winsorized sigma", 1) == Approx(0.705612).epsilon(2e-6));
    CHECK(r->scalars.at("q1") == Approx(97.8));
    CHECK(r->scalars.at("q3") == Approx(98.7));
    const std::vector<std::pair<double, double>> pct = {{1, 96.4}, {5, 97.0}, {10, 97.25}, {25, 97.8}, {50, 98.3},
                                                        {75, 98.7}, {90, 99.1}, {95, 99.3}, {99, 100.0}};
    for (const auto& [p, want] : pct) {
        bool found = false;
        for (const auto& line : r->find_table("percentiles")->rows) {
            if (num(line[0]) != p) continue;
            found = true;
            INFO(p);
            CHECK(num(line[1]) == Approx(want).epsilon(1e-9));
        }
        CHECK(found);
    }
    CHECK(r->scalars.at("t_stat") == Approx(-5.45482).epsilon(2e-6));
    // SciPy; the page prints p = 4.37e-7 for this t, and sigma limits that differ in the fifth digit.
    CHECK(r->scalars.at("t_pvalue") == Approx(2.410632041558574e-07));
    CHECK(r->scalars.at("ci_stddev_lower") == Approx(0.6535914583394));
    CHECK(r->scalars.at("ci_stddev_upper") == Approx(0.8350221170239));
    // SciPy wilcoxon with tie and continuity corrections. The page prints 2.25961e-7, within 0.2%.
    CHECK(r->scalars.at("signed_rank_pvalue") == Approx(2.2554003667929e-7).epsilon(1e-6));
    const auto less = run("ONEVAR", body_temperature(), {{"Data", "T"}}, {{"null_mean", 98.6}, {"alternative", "less"}});
    REQUIRE(less.has_value());
    CHECK(less->scalars.at("signed_rank_pvalue") == Approx(1.1277001833965e-7).epsilon(1e-6));

    const std::string& stem = r->find_table("stem_and_leaf")->summary_text;
    INFO(stem);
    CHECK(stem.find("00000000000111222222222233333444444444") != std::string::npos);
    CHECK(stem.find("0111222344444") != std::string::npos);
    CHECK(stem.find("LO") != std::string::npos);
    CHECK(stem.find("100.8") != std::string::npos);
}

TEST_CASE("MULTVAR shows Kendall's tau-b with p-values", "[proc_describe]") {
    const std::vector<double> a = {6, 1, 2, 2, 2, 6, 7, 5, 1, 1, 3, 4, 5, 4, 2, 2, 5, 6, 1, 1,
                                   4, 3, 7, 4, 3, 4, 5, 5, 2, 6, 6, 7, 6, 2, 3, 5, 5, 5, 7, 3};
    const std::vector<double> b = {9, 1, 1, 5, 5, 5, 4, 4, 1, 4, 4, 5, 3, 4, 1, 4, 5, 3, 1, 2,
                                   4, 2, 5, 1, 4, 5, 5, 8, 5, 4, 7, 8, 4, 1, 3, 7, 4, 7, 8, 1};
    const auto ties = run("MULTVAR", book({{"a", a}, {"b", b}}), {{"Data", "a, b"}});
    REQUIRE(ties.has_value());
    const auto& t = ties->find_table("kendall")->rows;
    CHECK(num(t[0][2]) == Approx(0.4719377280107049));
    CHECK(num(t[1][2]) == Approx(0.00014917285877575723));
    const auto exact = run("MULTVAR", book({{"x", kX}, {"y", kY}}), {{"Data", "x, y"}});
    REQUIRE(exact.has_value());
    CHECK(num(exact->find_table("kendall")->rows[1][2]) == Approx(0.00024002425044091711));
}

TEST_CASE("DISTFIT compares maximum likelihood fits", "[proc_describe]") {
    std::vector<double> x;  // quantiles of a Gumbel(10, 3) distribution
    for (int i = 1; i <= 60; ++i) x.push_back(10.0 - 3.0 * std::log(-std::log((i - 0.5) / 60.0)));
    const auto r = run("DISTFIT", book({{"x", x}}), {{"Data", "x"}});
    REQUIRE(r.has_value());
    // Column 1 holds the name here, so row() does not apply.
    const auto loglik = [&](const std::string& name) {
        for (const auto& line : r->find_table("comparison")->rows) {
            const auto* s = std::get_if<std::string>(&line[1]);
            if (s && *s == name) return num(line[2]);
        }
        return kMissing;
    };
    // Maxima of the SciPy log-likelihoods.
    CHECK(loglik("Normal") == Approx(-164.67165025445823));
    CHECK(loglik("Logistic") == Approx(-163.770725790949));
    CHECK(loglik("Laplace") == Approx(-165.14371136766871));
    CHECK(loglik("Cauchy") == Approx(-171.72726978542948));
    CHECK(loglik("Extreme Value") == Approx(-159.9049685024772));
    CHECK_FALSE(r->find_table("comparison")->footnotes.empty());
}

TEST_CASE("PROBDIST discrete quantiles are the smallest value reaching the probability", "[proc_describe]") {
    const st::model::DataBook db;
    struct Case { const char* dist; double p1, p2, p, q; };
    for (const auto& c : {Case{"Poisson", 4.5, 0, 0.3, 3}, Case{"Poisson", 4.5, 0, 0.05, 1}, Case{"Binomial", 20, 0.3, 0.3, 5},
                          Case{"Binomial", 20, 0.3, 0.05, 3}}) {
        INFO(c.dist << " " << c.p);
        const auto r = run("PROBDIST", db, {}, {{"distribution", c.dist}, {"param1", c.p1}, {"param2", c.p2}, {"p", c.p}});
        REQUIRE(r.has_value());
        CHECK(r->scalars.at("quantile") == c.q);
    }
}

TEST_CASE("Box plots follow the plot coordinate convention", "[proc_describe]") {
    using V = std::vector<double>;
    const auto boxplot = [](const st::engine::ProcedureOutput& out) {
        const auto it = std::find_if(out.plots.begin(), out.plots.end(), [](const auto& p) { return p.key == "boxplot"; });
        REQUIRE(it != out.plots.end());
        return *it;
    };
    // Fences 97.8 - 1.35 and 98.7 + 1.35: the spec's stem-and-leaf display lists the same LO and HI values.
    const auto one = run("ONEVAR", body_temperature(), {{"Data", "T"}});
    REQUIRE(one.has_value());
    const auto p = boxplot(*one);
    REQUIRE(p.series.size() == 2);
    const auto& box = p.series[0];
    CHECK(box.kind == st::engine::PlotKind::BoxWhisker);
    CHECK(box.x == V{1.0});
    CHECK(box.y.at(0) == Approx(98.24923076923076));
    CHECK(box.lower == V{97.8});
    CHECK(box.upper == V{98.7});
    CHECK(box.extra == V{98.3});
    CHECK(box.size == V{96.7});
    CHECK(box.z == V{100.0});
    CHECK(p.series[1].name == "Outside points");
    CHECK(p.series[1].kind == st::engine::PlotKind::Scatter);
    CHECK(p.series[1].x == V{1.0, 1.0, 1.0});
    CHECK(p.series[1].y == V{96.3, 96.4, 100.8});
    CHECK(p.series[1].row_indices == std::vector<std::size_t>{0, 1, 129});

    // Group a: quartiles 2.5 and 6.5, so 30 lies outside the upper fence 12.5. Group b has no outside points.
    const auto groups = run("SUBSET", book({{"v", {1, 2, 3, 4, 5, 6, 7, 30, 10, 11, 12, 13}}},
                                           {{"g", {"a", "a", "a", "a", "a", "a", "a", "a", "b", "b", "b", "b"}}}),
                            {{"Data", "v"}, {"Group", "g"}});
    REQUIRE(groups.has_value());
    const auto s = boxplot(*groups);
    REQUIRE(s.series.size() == 2);
    CHECK(s.series[0].labels == std::vector<std::string>{"a", "b"});
    CHECK(s.series[0].x == V{1.0, 2.0});
    CHECK(s.series[0].y == V{7.25, 11.5});
    CHECK(s.series[0].lower == V{2.5, 10.5});
    CHECK(s.series[0].upper == V{6.5, 12.5});
    CHECK(s.series[0].extra == V{4.5, 11.5});
    CHECK(s.series[0].size == V{1.0, 10.0});
    CHECK(s.series[0].z == V{7.0, 13.0});
    CHECK(s.series[1].x == V{1.0});
    CHECK(s.series[1].y == V{30.0});

    const auto constant = run("ONEVAR", book({{"x", {5, 5, 5}}}), {{"Data", "x"}});
    REQUIRE(constant.has_value());
    CHECK(boxplot(*constant).series.size() == 1);
}
