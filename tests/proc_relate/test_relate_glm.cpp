// Generalized linear models against reference results (see relate_reference.hpp).

#include "relate_reference.hpp"
#include "relate_test_support.hpp"

using namespace relate_test;

namespace {

const std::string kEst = "Estimate";
const std::string kSe = "Std. Error";
const std::map<std::string, std::string> kYuv = {{"Y", "Y"}, {"X", "U, V"}};

DataBook with_response(const Vec& y, double scale_u = 1.0) {
    return sheet({{"Y", y}, {"U", scaled(ref::u, scale_u)}, {"V", ref::v}});
}

// Beetle mortality example of the specification.
DataBook beetles(double dose_scale = 1.0) {
    return sheet({{"Dose", scaled({1.6907, 1.7242, 1.7552, 1.7842, 1.8113, 1.8369, 1.861, 1.8839}, dose_scale)},
                  {"Exposed", {59, 60, 62, 56, 63, 59, 62, 60}},
                  {"Killed", {6, 13, 18, 28, 52, 53, 61, 60}}});
}

}  // namespace

TEST_CASE("LOGISTIC matches the maximum likelihood fit in any unit", "[proc_relate][LOGISTIC][R2]") {
    for (double f : {1.0, 1e-6, 1e7}) {
        const auto out = run_ok("LOGISTIC", with_response(ref::y_binary, f), kYuv);
        INFO("U * " << f);
        CHECK(out.scalars.at("converged") == 1.0);
        CHECK(out.warnings.empty());
        CHECK(out.scalars.at("log_likelihood") == near(ref::logit_llf, 1e-9));
        CHECK(cell(out, "coefficients", "CONSTANT", kEst) == near(ref::logit_beta[0]));
        CHECK(cell(out, "coefficients", "U", kEst) == near(ref::logit_beta[1] / f));
        CHECK(cell(out, "coefficients", "V", kEst) == near(ref::logit_beta[2]));
        CHECK(cell(out, "coefficients", "CONSTANT", kSe) == near(ref::logit_se[0]));
        CHECK(cell(out, "coefficients", "U", kSe) == near(ref::logit_se[1] / f));
    }
}

TEST_CASE("Complete separation is reported", "[proc_relate][LOGISTIC][R24]") {
    const DataBook db = sheet({{"X", {1, 2, 3, 4, 5, 6, 7, 8}}, {"Y", {0, 0, 0, 0, 1, 1, 1, 1}}},
                              {{"L", {"a", "a", "a", "a", "b", "b", "b", "b"}}});
    for (const std::string id : {"LOGISTIC", "MULTILOGISTIC", "ORDINALREG"}) {
        const auto out = run_ok(id, db, {{"Y", "Y"}, {"X", "X"}});
        INFO(id);
        CHECK(out.scalars.at("converged") == 0.0);
        CHECK(warns(out, "separat"));
    }
}

TEST_CASE("Collinear predictors are named by the GLM procedures", "[proc_relate][LOGISTIC][R6]") {
    const auto out = run_ok("LOGISTIC", sheet({{"Y", ref::y_binary}, {"U", ref::u}, {"V", ref::v}, {"U2", scaled(ref::u, 2.0)}}),
                            {{"Y", "Y"}, {"X", "U, V, U2"}});
    CHECK(out.scalars.at("log_likelihood") == near(ref::logit_llf, 1e-9));
    CHECK(warns(out, "U2"));
}

TEST_CASE("MULTILOGISTIC reaches the maximum and gives standard errors", "[proc_relate][MULTILOGISTIC][R13]") {
    const auto out = run_ok("MULTILOGISTIC", with_response(ref::y_level), kYuv);
    CHECK(out.scalars.at("converged") == 1.0);
    CHECK(out.scalars.at("log_likelihood") == near(ref::mnl_llf, 1e-9));
    const auto* t = out.find_table("coefficients");
    REQUIRE(t != nullptr);
    REQUIRE(t->rows.size() == 6);
    for (size_t j = 0; j < 6; ++j) {
        CHECK(number(t->rows[j][2]) == near(ref::mnl_beta[j]));
        CHECK(number(t->rows[j][3]) == near(ref::mnl_se[j]));
    }
    const auto cut_short = run_ok("MULTILOGISTIC", with_response(ref::y_level), kYuv, {{"max_iter", 1}});
    CHECK(cut_short.scalars.at("converged") == 0.0);
    CHECK_FALSE(cut_short.warnings.empty());
}

TEST_CASE("ORDINALREG matches the proportional odds fit", "[proc_relate][ORDINALREG][R14]") {
    const auto out = run_ok("ORDINALREG", with_response(ref::y_level), kYuv);
    CHECK(out.scalars.at("log_likelihood") == near(ref::ord_llf, 1e-9));
    for (size_t j = 0; j < 2; ++j) {
        const std::string k = std::to_string(j + 1);
        CHECK(out.scalars.at("beta_" + k) == near(ref::ord_beta[j], 1e-5));
        CHECK(out.scalars.at("se_" + k) == near(ref::ord_se[j], 1e-5));
        CHECK(out.scalars.at("cutpoint_" + k) == near(ref::ord_cut[j], 1e-5));
    }
}

TEST_CASE("ORDINALREG does not order text levels alphabetically", "[proc_relate][ORDINALREG][R14]") {
    const char* names[] = {"low", "medium", "high"};
    std::vector<std::string> level;
    for (double y : ref::y_level) level.push_back(names[static_cast<int>(y)]);
    const DataBook db = sheet({{"U", ref::u}, {"V", ref::v}}, {{"Y", level}});

    const auto given = run_ok("ORDINALREG", db, kYuv, {{"level_order", "low < medium < high"}});
    CHECK(given.scalars.at("beta_1") == near(ref::ord_beta[0], 1e-5));
    const auto* levels = given.find_table("levels");
    REQUIRE(levels != nullptr);
    REQUIRE(levels->rows.size() == 3);
    CHECK(text(levels->rows[0][1]) == "low");
    CHECK(text(levels->rows[2][1]) == "high");

    // Order of appearance otherwise, and a warning.
    const auto automatic = run_ok("ORDINALREG", db, kYuv);
    CHECK(text(automatic.find_table("levels")->rows[0][1]) == level.front());
    CHECK_FALSE(automatic.warnings.empty());

    CHECK(contains(error_of("ORDINALREG", db, kYuv, {{"level_order", "low < high"}}), "medium"));

    // Numeric labels in text sort by value.
    std::vector<std::string> numeric;
    for (double y : ref::y_level) numeric.push_back(y == 0.0 ? "2" : y == 1.0 ? "10" : "100");
    const auto by_value = run_ok("ORDINALREG", sheet({{"U", ref::u}, {"V", ref::v}}, {{"Y", numeric}}), kYuv);
    CHECK(by_value.scalars.at("beta_1") == near(ref::ord_beta[0], 1e-5));
}

TEST_CASE("POISSONREG matches the reference with an offset", "[proc_relate][POISSONREG][R2][R15][R25]") {
    for (double f : {1.0, 1e-6, 1e6}) {
        Vec y = ref::y_count, u = scaled(ref::u, f), v = ref::v, off = ref::offset;
        y.push_back(50.0);  // no offset: the row cannot be used
        u.push_back(f);
        v.push_back(0.0);
        off.push_back(kMissing);
        const DataBook db = sheet({{"Y", y}, {"U", u}, {"V", v}, {"OFF", off}});
        const std::map<std::string, std::string> in = {{"Y", "Y"}, {"X", "U, V"}, {"Offset", "OFF"}};
        const auto out = run_ok("POISSONREG", db, in);
        CHECK(cell(out, "coefficients", "CONSTANT", kEst) == near(ref::poisson_beta[0]));
        CHECK(cell(out, "coefficients", "U", kEst) == near(ref::poisson_beta[1] / f));
        CHECK(cell(out, "coefficients", "U", kSe) == near(ref::poisson_se[1] / f));
        CHECK(out.scalars.at("deviance") == near(ref::poisson_deviance));
        CHECK(out.scalars.at("null_deviance") == near(ref::poisson_null_deviance));
        auto bad = in;
        bad["Offset"] = "NOPE";
        CHECK_FALSE(run("POISSONREG", db, bad).has_value());
    }
}

TEST_CASE("POISSONREG handles very large counts", "[proc_relate][POISSONREG][R16]") {
    Vec x, y;
    for (int i = 0; i < 12; ++i) {
        x.push_back(0.1 * i);
        y.push_back(std::round(std::exp(22.0 + 0.2 * i)));
    }
    const auto out = run_ok("POISSONREG", sheet({{"X", x}, {"Y", y}}), {{"Y", "Y"}, {"X", "X"}});
    CHECK(out.scalars.at("converged") == 1.0);
    CHECK(cell(out, "coefficients", "CONSTANT", kEst) == near(22.0, 1e-7));
    CHECK(cell(out, "coefficients", "X", kEst) == near(2.0, 1e-7));
}

TEST_CASE("Count models refuse responses that are not counts", "[proc_relate][R25]") {
    Vec negative = ref::y_zero, fraction = ref::y_zero;
    negative[0] = -1.0;
    fraction[0] = 1.5;
    for (const std::string id : {"POISSONREG", "NEGBINREG", "ZINB"}) {
        INFO(id);
        CHECK(contains(error_of(id, with_response(negative), kYuv), "egative"));
        // Poisson regression stays usable as a quasi-likelihood fit, with a warning.
        const Result r = run(id, with_response(fraction), kYuv);
        if (id == "POISSONREG") {
            REQUIRE(r.has_value());
            CHECK(warns(*r, "whole numbers"));
        } else {
            CHECK_FALSE(r.has_value());
        }
    }
}

TEST_CASE("NEGBINREG matches the maximum likelihood fit", "[proc_relate][NEGBINREG][R2]") {
    for (double f : {1.0, 1e-6}) {
        const auto out = run_ok("NEGBINREG", with_response(ref::y_over, f), kYuv);
        CHECK(out.scalars.at("log_likelihood") == near(ref::nb_llf, 1e-9));
        CHECK(out.scalars.at("alpha") == near(ref::nb_params[3], 1e-4));
        CHECK(cell(out, "coefficients", "U", kEst) == near(ref::nb_params[1] / f, 1e-4));
        CHECK(cell(out, "coefficients", "U", kSe) == near(ref::nb_se[1] / f, 1e-3));
    }
}

TEST_CASE("ZINB standard errors come from the full information matrix", "[proc_relate][ZINB][R12]") {
    for (const bool poisson : {true, false}) {
        const auto& params = poisson ? ref::zip_params : ref::zinb_params;
        const auto& se = poisson ? ref::zip_se : ref::zinb_se;
        const auto out = run_ok("ZINB", with_response(poisson ? ref::y_zero : ref::y_zero_over), {{"Y", "Y"}, {"X", "U"}},
                                {{"distribution", poisson ? "Poisson" : "NegativeBinomial"}});
        CHECK(out.scalars.at("log_likelihood") == near(poisson ? ref::zip_llf : ref::zinb_llf, 1e-8));
        for (size_t j = 0; j < 2; ++j) {
            const std::string k = std::to_string(j);
            CHECK(out.scalars.at("beta_zero_" + k) == near(params[j], 1e-3));
            CHECK(out.scalars.at("se_zero_" + k) == near(se[j], 1e-3));
            CHECK(out.scalars.at("beta_count_" + k) == near(params[2 + j], 1e-3));
            CHECK(out.scalars.at("se_count_" + k) == near(se[2 + j], 1e-3));
        }
        const double raw = out.scalars.at("vuong_stat");
        CHECK(out.scalars.at("vuong_aic") < raw);
        CHECK(out.scalars.at("vuong_bic") < out.scalars.at("vuong_aic"));
    }
    CHECK(contains(error_of("ZINB", with_response(Vec(ref::u.size(), 3.0)), {{"Y", "Y"}, {"X", "U"}}), "zero"));
}

TEST_CASE("PROBIT reproduces the beetle example of the specification", "[proc_relate][PROBIT][R2][R17]") {
    const std::map<std::string, std::string> in = {{"Dose", "Dose"}, {"Response", "Killed"}, {"Total", "Exposed"}};
    const auto out = run_ok("PROBIT", beetles(), in);
    CHECK(out.scalars.at("intercept") == near(-34.9353, 1e-5));
    CHECK(out.scalars.at("slope") == near(19.7279, 1e-5));
    CHECK(out.scalars.at("ed50") == near(34.9353 / 19.7279, 1e-5));
    CHECK(out.scalars.at("deviance_explained_pct") == Approx(96.4).margin(0.1));
    const auto small = run_ok("PROBIT", beetles(1e-7), in);
    CHECK(small.scalars.at("ed50") == near(out.scalars.at("ed50") * 1e-7));

    CHECK_FALSE(run("PROBIT", beetles(), {{"Dose", "Dose"}, {"Response", "Killed"}}).has_value());
    CHECK_FALSE(run("PROBIT", beetles(), {{"Dose", "Dose"}, {"Response", "Exposed"}, {"Total", "Killed"}}).has_value());
    CHECK_FALSE(run("PROBIT", beetles(), {{"Dose", "Dose"}, {"Response", "Killed"}, {"Total", "NOPE"}}).has_value());
    CHECK_FALSE(run("PROBIT", sheet({{"Dose", {1, 1, 1, 1}}, {"Killed", {1, 2, 3, 4}}, {"Exposed", {9, 9, 9, 9}}}), in).has_value());
}

TEST_CASE("Negative zero is the same class as zero", "[proc_relate][R42]") {
    Vec y = ref::y_binary;
    for (size_t i = 0; i < y.size(); i += 2) {
        if (y[i] == 0.0) y[i] = -0.0;
    }
    CHECK(run_ok("LOGISTIC", with_response(y), kYuv).scalars.at("log_likelihood") == near(ref::logit_llf, 1e-9));
}
