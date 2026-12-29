// Regression tests for the least-squares family, against reference results (see relate_reference.hpp)
// and the worked examples of the specification.

#include "relate_reference.hpp"
#include "relate_test_support.hpp"

using namespace relate_test;

namespace {

const std::string kEst = "Estimate";
const std::string kSe = "Std. Error";
const std::string kP = "P-Value";

// Body fat data of the ridge regression example in the specification.
DataBook bodyfat() {
    return sheet({{"fat", {11.9, 22.8, 18.7, 20.1, 12.9, 21.7, 27.1, 25.4, 21.3, 19.3, 25.4, 27.2, 11.7, 17.8, 12.8, 23.9, 22.6, 25.4, 14.8, 21.1}},
                  {"triceps", {19.5, 24.7, 30.7, 29.8, 19.1, 25.6, 31.4, 27.9, 22.1, 25.5, 31.1, 30.4, 18.7, 19.7, 14.6, 29.5, 27.7, 30.2, 22.7, 25.2}},
                  {"thigh", {43.1, 49.8, 51.9, 54.3, 42.2, 53.9, 58.5, 52.1, 49.9, 53.5, 56.6, 56.7, 46.5, 44.2, 42.7, 54.4, 55.3, 58.6, 48.2, 51.0}},
                  {"midarm", {29.1, 28.2, 37.0, 31.1, 30.9, 23.7, 27.6, 30.6, 23.2, 24.8, 30.0, 28.3, 23.0, 28.6, 21.3, 30.1, 25.7, 24.6, 27.1, 27.5}}});
}

}  // namespace

TEST_CASE("MREG standard errors do not depend on the units of the predictors", "[proc_relate][MREG][R1]") {
    for (const auto& [a, b] : {std::pair{1.0, 1.0}, std::pair{1e8, 1e-6}, std::pair{1e-6, 1e6}}) {
        const auto out = run_ok("MREG", sheet({{"Y", ref::y_normal}, {"U", scaled(ref::u, a)}, {"V", scaled(ref::v, b)}}),
                                {{"Y", "Y"}, {"X", "U, V"}});
        CHECK(cell(out, "coefficients", "CONSTANT", kEst) == near(ref::ols_beta[0]));
        CHECK(cell(out, "coefficients", "U", kEst) == near(ref::ols_beta[1] / a));
        CHECK(cell(out, "coefficients", "V", kEst) == near(ref::ols_beta[2] / b));
        CHECK(cell(out, "coefficients", "CONSTANT", kSe) == near(ref::ols_se[0]));
        CHECK(cell(out, "coefficients", "U", kSe) == near(ref::ols_se[1] / a));
        CHECK(cell(out, "coefficients", "V", kSe) == near(ref::ols_se[2] / b));
        CHECK(cell(out, "coefficients", "U", kP) == near(ref::ols_p[1]));
    }
}

TEST_CASE("Least squares reports rank deficiency", "[proc_relate][MREG][R6]") {
    Vec d;
    for (size_t i = 0; i < ref::u.size(); ++i) d.push_back(ref::u[i] + ref::v[i]);
    const DataBook db = sheet({{"Y", ref::y_normal}, {"U", ref::u}, {"V", ref::v}, {"D", d}, {"K", Vec(ref::u.size(), 5.0)}});
    const auto reduced = run_ok("MREG", db, {{"Y", "Y"}, {"X", "U, V"}});

    const auto collinear = run_ok("MREG", db, {{"Y", "Y"}, {"X", "U, V, D"}});
    CHECK(collinear.scalars.at("rank") == 3.0);
    CHECK(collinear.scalars.at("f_stat") == near(reduced.scalars.at("f_stat")));
    CHECK(warns(collinear, "D"));
    CHECK(std::isnan(cell(collinear, "coefficients", "D", kSe)));
    CHECK(text(collinear.find_table("coefficients")->rows[1].back()) == "Infinite");

    const auto constant = run_ok("MREG", db, {{"Y", "Y"}, {"X", "U, V, K"}});
    CHECK(constant.scalars.at("f_stat") == near(reduced.scalars.at("f_stat")));
    CHECK(cell(constant, "coefficients", "CONSTANT", kEst) == near(ref::ols_beta[0]));
    CHECK(warns(constant, "K"));

    for (const std::string id : {"SREG", "CALIBRATE", "PIECEWISE", "ORTHOREG"}) {  // R6, R40
        CHECK(contains(error_of(id, db, {{"Y", "Y"}, {"X", "K"}}), "K"));
    }
}

TEST_CASE("An exact fit is infinitely significant", "[proc_relate][SREG][R7]") {
    const auto out = run_ok("SREG", sheet({{"X", {1, 2, 3, 4, 5}}, {"Y", {2, 4, 6, 8, 10}}}), {{"Y", "Y"}, {"X", "X"}});
    CHECK(out.scalars.at("slope") == near(2.0, 1e-12));
    CHECK(out.scalars.at("slope_pvalue") == 0.0);
    CHECK(out.scalars.at("f_pvalue") == 0.0);
}

TEST_CASE("SREG prediction and model comparison", "[proc_relate][SREG][R37][R41]") {
    const Vec x = {-2, -1, 0, 1, 2, 3, 4, 5, 6, 7};
    const Vec y = {2.1, 2.9, 4.2, 5.1, 5.8, 7.2, 8.1, 8.8, 10.3, 11.0};
    const DataBook db = sheet({{"X", x}, {"Y", y}});
    const auto plain = run_ok("SREG", db, {{"Y", "Y"}, {"X", "X"}});
    CHECK(plain.scalars.count("predicted_y") == 0);  // nothing was asked for
    const auto at_zero = run_ok("SREG", db, {{"Y", "Y"}, {"X", "X"}}, {{"predict_x", 0.0}});
    CHECK(at_zero.scalars.at("predicted_y") == near(at_zero.scalars.at("intercept"), 1e-12));

    const auto inverse = run_ok("SREG", db, {{"Y", "Y"}, {"X", "X"}}, {{"model", "reciprocal_y"}, {"predict_x", 3.0}});
    CHECK(inverse.scalars.at("pred_lower") < inverse.scalars.at("predicted_y"));
    CHECK(inverse.scalars.at("predicted_y") < inverse.scalars.at("pred_upper"));
}

TEST_CASE("MREG drops rows without weight", "[proc_relate][MREG][R21]") {
    Vec w(ref::u.size(), 2.0);
    Vec y = ref::y_normal, u = ref::u, v = ref::v;
    for (double bad : {0.0, kMissing}) {
        y.push_back(1000.0);
        u.push_back(1.0);
        v.push_back(1.0);
        w.push_back(bad);
    }
    DataBook db = sheet({{"Y", y}, {"U", u}, {"V", v}, {"W", w}, {"NEG", Vec(y.size(), -1.0)}});
    const auto out = run_ok("MREG", db, {{"Y", "Y"}, {"X", "U, V"}, {"Weights", "W"}});
    CHECK(out.scalars.at("n") == static_cast<double>(ref::u.size()));
    CHECK(cell(out, "coefficients", "U", kSe) == near(ref::ols_se[1]));
    CHECK(contains(error_of("MREG", db, {{"Y", "Y"}, {"X", "U, V"}, {"Weights", "NEG"}}), "egative"));
    CHECK_FALSE(run("MREG", db, {{"Y", "Y"}, {"X", "U, V"}, {"Weights", "NOPE"}}).has_value());
}

TEST_CASE("POLYREG is accurate at high degree", "[proc_relate][POLYREG][R5]") {
    Vec x;
    for (int i = 1; i <= 100; ++i) x.push_back(i);
    const auto out = run_ok("POLYREG", sheet({{"X", x}, {"Y", ref::y_poly}}), {{"Y", "Y"}, {"X", "X"}}, {{"degree", 8}});
    CHECK(out.scalars.at("r_squared") == near(ref::poly8_r2, 1e-9));
    for (size_t j = 0; j <= 8; ++j) {
        CHECK(out.scalars.at("beta_" + std::to_string(j)) == near(ref::poly8_beta[j], 1e-6));
    }
    CHECK(cell(out, "coefficients", size_t{8}, "t Statistic") == near(ref::poly8_t, 1e-6));
    double previous = 0.0;
    for (size_t j = 0; j < 8; ++j) {
        const double r2 = cell(out, "anova", j, "R² (%)");
        CHECK(r2 >= previous);
        previous = r2;
    }
    const DataBook three = sheet({{"X", {1, 2, 3, 1, 2, 3, 1, 2, 3}}, {"Y", {1, 2, 4, 1.1, 2.2, 3.9, 0.9, 2.1, 4.2}}});
    CHECK(contains(error_of("POLYREG", three, {{"Y", "Y"}, {"X", "X"}}, {{"degree", 5}}), "different values"));
}

TEST_CASE("NONLINREG estimates and standard errors match curve_fit in any unit", "[proc_relate][NONLINREG][R3]") {
    const auto years = run_ok("NONLINREG", sheet({{"X", ref::year}, {"Y", ref::y_year}}), {{"Y", "Y"}, {"X", "X"}},
                              {{"model", "exponential"}});
    CHECK(years.scalars.at("param_2") == near(ref::year_rate, 1e-5));
    CHECK(years.scalars.at("se_2") == near(ref::year_rate_se, 1e-4));

    for (double fx : {1.0, 1e-6, 1e6}) {
        for (double fy : {1.0, 1e-6, 1e6}) {
            const auto mm = run_ok("NONLINREG", sheet({{"X", scaled(ref::x_mm, fx)}, {"Y", scaled(ref::y_mm, fy)}}),
                                   {{"Y", "Y"}, {"X", "X"}}, {{"model", "michaelis_menten"}});
            INFO("x * " << fx << ", y * " << fy);
            CHECK(mm.scalars.at("converged") == 1.0);
            CHECK(mm.scalars.at("param_1") == near(ref::mm_params[0] * fy, 1e-5));
            CHECK(mm.scalars.at("param_2") == near(ref::mm_params[1] * fx, 1e-5));
            CHECK(mm.scalars.at("se_1") == near(ref::mm_se[0] * fy, 1e-4));
            CHECK(mm.scalars.at("se_2") == near(ref::mm_se[1] * fx, 1e-4));
        }
    }
}

TEST_CASE("NONLINREG does not present a poor fit as a good one", "[proc_relate][NONLINREG][R3]") {
    const std::map<std::string, std::string> in = {{"Y", "Y"}, {"X", "X"}};
    // Falling growth curves on calendar years; both have a negative or decreasing branch.
    Vec y_neg, y_gomp;
    for (double t : ref::year) {
        y_neg.push_back(-50.0 / (1.0 + std::exp(-0.12 * (t - 1985.0))));
        y_gomp.push_back(80.0 * std::exp(-3.0 * std::exp(-0.06 * (t - 1950.0))));
    }
    const auto neg = run_ok("NONLINREG", sheet({{"X", ref::year}, {"Y", y_neg}}), in, {{"model", "logistic"}});
    CHECK(neg.scalars.at("converged") == 1.0);
    CHECK(neg.scalars.at("param_1") == near(-50.0, 1e-5));
    CHECK(neg.scalars.at("param_3") == near(1985.0, 1e-7));
    const auto gomp = run_ok("NONLINREG", sheet({{"X", ref::year}, {"Y", y_gomp}}), in, {{"model", "gompertz"}});
    CHECK(gomp.scalars.at("param_1") == near(80.0, 1e-5));
    CHECK(gomp.scalars.at("param_3") == near(0.06, 1e-5));

    // Two distinct X cannot determine three parameters.
    const auto vague = run_ok("NONLINREG", sheet({{"X", {1, 1, 1, 2, 2, 2}}, {"Y", {1, 1.1, 0.9, 2, 2.1, 1.9}}}), in,
                              {{"model", "asymptotic"}});
    CHECK(vague.scalars.at("converged") == 0.0);
    CHECK(std::isnan(vague.scalars.at("se_1")));
    CHECK_FALSE(vague.warnings.empty());

    // A hopeless start must not hide the better solution.
    const auto poor = run_ok("NONLINREG", sheet({{"X", ref::year}, {"Y", ref::y_year}}), in,
                             {{"model", "exponential"}, {"p1", 1e-300}, {"p2", -5.0}});
    CHECK((poor.scalars.at("r_squared") > 0.99 || warns(poor, "local minimum")));
}

TEST_CASE("COMPAREREG tests are scale free and need estimable lines", "[proc_relate][COMPAREREG][R19]") {
    Vec x, y;
    std::vector<std::string> g;
    for (int i = 0; i < 20; ++i) {
        x.push_back(i % 10);
        g.push_back(i < 10 ? "A" : "B");
        y.push_back((i < 10 ? 1.0 + 2.0 * (i % 10) : 4.0 + 2.5 * (i % 10)) + 0.3 * std::sin(7.7 * i * i));
    }
    const auto base = run_ok("COMPAREREG", sheet({{"X", x}, {"Y", y}}, {{"G", g}}), {{"Y", "Y"}, {"X", "X"}, {"Group", "G"}});
    const auto tiny = run_ok("COMPAREREG", sheet({{"X", x}, {"Y", scaled(y, 1e-9)}}, {{"G", g}}),
                             {{"Y", "Y"}, {"X", "X"}, {"Group", "G"}});
    CHECK(base.scalars.at("p_slopes") < 1e-6);
    CHECK(tiny.scalars.at("f_slopes") == near(base.scalars.at("f_slopes")));
    CHECK(tiny.scalars.at("f_intercepts") == near(base.scalars.at("f_intercepts")));

    g.back() = "C";
    CHECK(contains(error_of("COMPAREREG", sheet({{"X", x}, {"Y", y}}, {{"G", g}}), {{"Y", "Y"}, {"X", "X"}, {"Group", "G"}}), "C"));
}

TEST_CASE("REGSELECT picks the smallest Cp and may choose no predictor", "[proc_relate][REGSELECT][R18]") {
    const DataBook db = sheet({{"Y", ref::y_normal}, {"U", ref::u}, {"V", ref::v}, {"C", ref::x3}, {"D", ref::x4}});
    const auto out = run_ok("REGSELECT", db, {{"Y", "Y"}, {"X", "U, V, C, D"}}, {{"criterion", "cp"}});
    CHECK(out.scalars.at("best_num_vars") == ref::best_cp_size);
    CHECK(out.scalars.at("best_cp") == near(ref::best_cp));

    // The noise column has nothing to do with U or V.
    const auto none = run_ok("REGSELECT", db, {{"Y", "C"}, {"X", "U, V"}}, {{"criterion", "bic"}});
    CHECK(none.scalars.at("best_num_vars") == 0.0);
}

TEST_CASE("RIDGEREG reproduces the body fat example of the specification", "[proc_relate][RIDGEREG][R26]") {
    const std::map<std::string, std::string> in = {{"Y", "fat"}, {"X", "triceps, thigh, midarm"}};
    const auto out = run_ok("RIDGEREG", bodyfat(), in, {{"lambda", 0.02}});
    const std::string est = "Estimate (Orig.)";
    CHECK(out.scalars.at("intercept") == near(-7.40343, 1e-5));
    CHECK(cell(out, "coefficients", "triceps", est) == near(0.555353, 1e-5));
    CHECK(cell(out, "coefficients", "thigh", est) == near(0.368144, 1e-5));
    CHECK(cell(out, "coefficients", "midarm", est) == near(-0.191627, 1e-5));
    CHECK(cell(out, "coefficients", "triceps", "VIF") == near(1.10255, 1e-5));
    CHECK(out.scalars.at("r_squared") == near(0.772602, 1e-5));

    Vec x2 = scaled(ref::u, 2.0);
    const auto collinear = run_ok("RIDGEREG", sheet({{"Y", ref::y_normal}, {"U", ref::u}, {"X2", x2}}), {{"Y", "Y"}, {"X", "U, X2"}});
    CHECK(std::isfinite(collinear.scalars.at("gcv_min")));
}

TEST_CASE("PLS reports only the components that exist", "[proc_relate][PLS][R20]") {
    const DataBook db = sheet({{"Y", ref::y_normal}, {"U", ref::u}, {"U2", scaled(ref::u, 2.0)}, {"K", Vec(ref::u.size(), 3.0)}});
    const auto out = run_ok("PLS", db, {{"Y", "Y"}, {"X", "U, U2"}}, {{"n_components", 2}});
    CHECK(out.scalars.at("n_components") == 1.0);
    CHECK_FALSE(out.warnings.empty());
    CHECK(cell(out, "coefficients", "U", "Coeff (Orig.)") == near(2.0 * cell(out, "coefficients", "U2", "Coeff (Orig.)")));
    CHECK(contains(error_of("PLS", db, {{"Y", "K"}, {"X", "U, U2"}}), "constant"));
}

TEST_CASE("QUANTILEREG solves the linear program exactly", "[proc_relate][QUANTILEREG][R27]") {
    for (double f : {1.0, 1e-6, 1e6}) {
        const auto out = run_ok("QUANTILEREG", sheet({{"Y", scaled(ref::y_normal, f)}, {"U", ref::u}, {"V", ref::v}}),
                                {{"Y", "Y"}, {"X", "U, V"}}, {{"tau", 0.9}});
        CHECK(out.scalars.at("converged") == 1.0);
        for (size_t j = 0; j < 3; ++j) {
            CHECK(out.scalars.at("beta_" + std::to_string(j)) == near(ref::quant90_beta[j] * f, 1e-7));
            CHECK(out.scalars.at("se_" + std::to_string(j)) > 0.0);
        }
    }
}

TEST_CASE("PIECEWISE takes a fixed knot literally", "[proc_relate][PIECEWISE][R38]") {
    Vec x, y;
    for (int i = -10; i <= 10; ++i) {
        x.push_back(i);
        y.push_back(1.0 + 0.5 * i + (i > 3 ? 2.0 * (i - 3) : 0.0) + 0.05 * std::sin(7.7 * i * i));
    }
    const DataBook db = sheet({{"X", x}, {"Y", y}});
    const std::map<std::string, std::string> in = {{"Y", "Y"}, {"X", "X"}};
    CHECK(run_ok("PIECEWISE", db, in, {{"knot", 0.0}}).scalars.at("knot") == 0.0);
    const auto free = run_ok("PIECEWISE", db, in);
    CHECK(free.scalars.at("knot") == Approx(3.0).margin(0.1));
    CHECK(free.scalars.at("knot_lower") < 3.05);
    CHECK(free.scalars.at("knot_upper") > 2.95);
    CHECK_FALSE(run("PIECEWISE", db, in, {{"knot", 100.0}}).has_value());
}

TEST_CASE("CALIBRATE uses the mean response unless a value is given", "[proc_relate][CALIBRATE][R37]") {
    const DataBook db = sheet({{"X", {1, 2, 3, 4, 5, 6}}, {"Y", {1.1, 2.0, 3.2, 3.9, 5.1, 6.0}}});
    CHECK(run_ok("CALIBRATE", db, {{"Y", "Y"}, {"X", "X"}}).scalars.at("x_estimated") == near(3.5, 1e-12));
}
