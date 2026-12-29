// Multivariate methods, machine learning and text mining.

#include "relate_reference.hpp"
#include "relate_test_support.hpp"

#include <algorithm>
#include <set>

using namespace relate_test;

namespace {

const std::map<std::string, std::string> kYuv = {{"Y", "Y"}, {"X", "U, V"}};

DataBook uv(std::vector<std::pair<std::string, Vec>> more = {}, double scale_u = 1.0, double scale_v = 1.0) {
    more.push_back({"U", scaled(ref::u, scale_u)});
    more.push_back({"V", scaled(ref::v, scale_v)});
    return sheet(std::move(more));
}

}  // namespace

TEST_CASE("PCA and FACTOR leave constant columns out", "[proc_relate][PCA][FACTOR][R29][R30]") {
    const DataBook db = uv({{"W", ref::y_normal}, {"K", Vec(ref::u.size(), 4.0)}});
    for (const std::string id : {"PCA", "FACTOR"}) {
        const auto with = run_ok(id, db, {{"Variables", "U, V, W, K"}});
        const auto without = run_ok(id, db, {{"Variables", "U, V, W"}});
        const std::string key = id == "PCA" ? "pct_var_1" : "total_variance_pct";
        CHECK(with.scalars.at(key) == near(without.scalars.at(key), 1e-9));
        CHECK(warns(with, "K"));
        CHECK(without.find_table("loadings")->rows.size() == 3);
    }
    CHECK_FALSE(run("PCA", db, {{"Variables", "U, K"}}).has_value());
}

TEST_CASE("FACTOR flags a Heywood case", "[proc_relate][FACTOR][R29]") {
    // Correlations close to .9, .9 and .6 imply a loading of sqrt(.81 / .6) > 1.
    Vec a, b, c;
    for (size_t i = 0; i < ref::u.size(); ++i) {
        const double t = static_cast<double>(i);
        const double p = std::sin(1.3 * t), q = std::cos(2.9 * t), r = std::sin(4.1 * t + 1.0);
        a.push_back(p);
        b.push_back(0.9 * p + 0.436 * q);
        c.push_back(0.9 * p - 0.3 * q + 0.316 * r);
    }
    const auto out = run_ok("FACTOR", sheet({{"A", a}, {"B", b}, {"C", c}}), {{"Variables", "A, B, C"}}, {{"n_factors", 1}});
    CHECK(out.scalars.at("max_communality") > 0.999);
    CHECK(warns(out, "Heywood"));
}

TEST_CASE("CLUSTER covers K = n and refuses undefined combinations", "[proc_relate][CLUSTER][R11][R31]") {
    const DataBook db = sheet({{"A", {1, 5, 9}}, {"B", {1, 2, 9}}});
    const auto out = run_ok("CLUSTER", db, {{"Variables", "A, B"}}, {{"n_clusters", 3}});
    const auto& ids = out.saveable_columns.at(0).column.numeric;
    CHECK(std::set<double>(ids.begin(), ids.end()) == std::set<double>{1.0, 2.0, 3.0});
    CHECK(contains(error_of("CLUSTER", db, {{"Variables", "A, B"}}, {{"linkage", "ward"}, {"metric", "manhattan"}}), "Ward"));
    CHECK_FALSE(run("CLUSTER", db, {{"Variables", "A, B"}}, {{"linkage", "nope"}}).has_value());
}

TEST_CASE("CLUSTER merge distances follow their definitions", "[proc_relate][CLUSTER]") {
    // Points 0, 1, 3, 7 on a line; distances worked out by hand.
    const DataBook db = sheet({{"A", {0, 1, 3, 7}}, {"B", {0, 0, 0, 0}}});
    const auto heights = [&](const std::string& linkage) {
        const auto out = run_ok("CLUSTER", db, {{"Variables", "A, B"}},
                                {{"linkage", linkage}, {"standardize", false}, {"n_clusters", 2}});
        Vec d;
        for (size_t i = 0; i < 3; ++i) d.push_back(cell(out, "merges", i, "Distance"));
        return d;
    };
    const std::map<std::string, Vec> expected = {
        {"single", {1.0, 2.0, 4.0}},
        {"complete", {1.0, 3.0, 7.0}},
        {"average", {1.0, 2.5, 17.0 / 3.0}},
        // sqrt(2 na nb / (na + nb)) times the distance of the centroids (.5 to 3, 4/3 to 7)
        {"ward", {1.0, std::sqrt(4.0 / 3.0) * 2.5, std::sqrt(1.5) * 17.0 / 3.0}}};
    for (const auto& [linkage, want] : expected) {
        INFO(linkage);
        const Vec got = heights(linkage);
        for (size_t i = 0; i < 3; ++i) CHECK(got[i] == near(want[i], 1e-12));
    }
}

TEST_CASE("KMEANS with fewer distinct points than clusters", "[proc_relate][KMEANS][R32]") {
    const DataBook db = sheet({{"A", {1, 1, 5, 5, 9, 9}}, {"B", {1, 1, 2, 2, 9, 9}}});
    const auto out = run_ok("KMEANS", db, {{"Variables", "A, B"}}, {{"k", 5}});
    CHECK(out.scalars.at("k") == 3.0);
    CHECK_FALSE(out.warnings.empty());
    for (size_t c = 0; c < 3; ++c) CHECK(cell(out, "centroids", c, "Count") == 2.0);

    // Every point its own cluster: singletons score 0 (Rousseeuw 1987), not 1.
    const auto singles = run_ok("KMEANS", sheet({{"A", {1, 5, 9}}, {"B", {1, 2, 9}}}), {{"Variables", "A, B"}}, {{"k", 3}});
    CHECK(singles.scalars.at("silhouette") == 0.0);
}

TEST_CASE("DISCRIM matches the pooled covariance solution in any unit", "[proc_relate][DISCRIM][R8]") {
    std::vector<std::string> g;
    for (double y : ref::y_level) g.push_back(std::to_string(static_cast<int>(y)));
    for (const auto& [a, b] : {std::pair{1.0, 1.0}, std::pair{1e6, 1.0}, std::pair{1e-6, 1e3}}) {
        const DataBook db = sheet({{"U", scaled(ref::u, a)}, {"V", scaled(ref::v, b)}}, {{"G", g}});
        const auto out = run_ok("DISCRIM", db, {{"Group", "G"}, {"X", "U, V"}});
        CHECK(out.scalars.at("accuracy") == near(ref::lda_accuracy, 1e-9));
        CHECK(out.scalars.at("eigenvalue_1") == near(ref::lda_eigen[0]));
        const auto* f = out.find_table("functions");
        REQUIRE(f != nullptr);
        REQUIRE(f->rows.size() == 3);
        for (size_t c = 0; c < 3; ++c) {
            double u = kMissing, v = kMissing, constant = kMissing;
            for (const auto& row : f->rows) (text(row[0]) == "U" ? u : text(row[0]) == "V" ? v : constant) = number(row[c + 1]);
            CHECK(u == near(ref::lda_coef[2 * c] / a));
            CHECK(v == near(ref::lda_coef[2 * c + 1] / b));
            CHECK(constant == near(ref::lda_const[c]));
        }
    }
    const DataBook bad = sheet({{"A", {1, 2, 3, 4, 5, 6}}, {"K", {1, 1, 1, 2, 2, 2}}},
                               {{"G", {"a", "a", "a", "b", "b", "b"}}, {"S", {"a", "b", "c", "d", "e", "f"}}});
    CHECK(contains(error_of("DISCRIM", bad, {{"Group", "G"}, {"X", "A, K"}}), "K"));
    CHECK(contains(error_of("DISCRIM", bad, {{"Group", "S"}, {"X", "A"}}), "more observations"));
}

TEST_CASE("CANONICAL counts independent variables only", "[proc_relate][CANONICAL][R28]") {
    const DataBook db = uv({{"W", ref::y_normal}, {"U2", scaled(ref::u, 2.0)}});
    const auto out = run_ok("CANONICAL", db, {{"Set1", "U, U2"}, {"Set2", "V, W"}});
    CHECK(out.scalars.at("canonical_r1") == near(ref::canon_r));
    const auto* t = out.find_table("correlations") ? out.find_table("correlations") : &out.tables.front();
    REQUIRE(t->rows.size() == 1);
    CHECK(number(t->rows[0].back()) == near(ref::canon_p, 1e-5));
    CHECK(warns(out, "U2"));
}

TEST_CASE("MCORRESP total inertia is J/Q - 1", "[proc_relate][MCORRESP][R10]") {
    std::vector<std::vector<std::string>> c(4);
    for (int i = 0; i < 64; ++i) {
        const int d[] = {i % 4, (i / 4) % 4, (i / 16) % 4, (i + i / 4) % 4};
        for (size_t q = 0; q < 4; ++q) c[q].push_back(std::string(1, static_cast<char>('a' + d[q])));
    }
    const auto out = run_ok("MCORRESP", sheet({}, {{"A", c[0]}, {"B", c[1]}, {"C", c[2]}, {"D", c[3]}}), {{"Variables", "A, B, C, D"}});
    CHECK(out.scalars.at("total_inertia") == near(3.0, 1e-12));
    CHECK(cell(out, "inertia", size_t{4}, "Cumulative %") < 99.0);
}

TEST_CASE("MVNORM is Mardia's test in any unit and needs no n x n matrix", "[proc_relate][MVNORM][R4][R9]") {
    const std::map<std::string, std::string> in = {{"Variables", "U, V, W"}};
    for (const auto& [a, b] : {std::pair{1.0, 1.0}, std::pair{1e6, 1e-6}}) {
        const auto out = run_ok("MVNORM", uv({{"W", ref::y_normal}}, a, b), in);
        CHECK(out.scalars.at("mardia_skewness") == near(ref::mardia_b1));
        CHECK(out.scalars.at("mardia_kurtosis") == near(ref::mardia_b2));
    }
    const auto out = run_ok("MVNORM", uv({{"W", ref::y_normal}}), in);
    CHECK(cell(out, "shapiro_wilk", "U", "W") == near(ref::shapiro_u[0], 1e-4));
    CHECK(cell(out, "shapiro_wilk", "U", "P-Value") == Approx(ref::shapiro_u[1]).epsilon(0.01));

    CHECK(contains(error_of("MVNORM", uv({{"W", scaled(ref::u, 2.0)}}), in), "singular"));
    CHECK_FALSE(run("MVNORM", sheet({{"U", {1, 2, 4, 3, 5}}, {"V", {2, 1, 4, 3, 7}}, {"W", {1, 5, 2, 8, 3}},
                                     {"A", {3, 1, 4, 1, 5}}, {"B", {9, 2, 6, 5, 3}}}), {{"Variables", "U, V, W, A, B"}}).has_value());

    Vec x, y;
    for (int i = 0; i < 200000; ++i) {
        x.push_back(std::sin(1.3 * i));
        y.push_back(std::cos(2.1 * i));
    }
    const DataBook large = sheet({{"X", x}, {"Y", y}});
    CHECK(run("MVNORM", large, {{"Variables", "X, Y"}}).has_value());
    const auto mds = run_ok("MDS", large, {{"Variables", "X, Y"}});
    CHECK(std::isnan(mds.scalars.at("stress")));
    CHECK(contains(error_of("MDS", large, {{"Variables", "X, Y"}}, {{"metric", "manhattan"}}), "observations"));
}

TEST_CASE("Royston's H combines the Shapiro-Wilk tests", "[proc_relate][MVNORM]") {
    const auto out = run_ok("MVNORM", uv({{"W", ref::y_normal}}, 1e6, 1e-6), {{"Variables", "U, V, W"}});
    CHECK(out.scalars.at("royston_h") == near(ref::royston[0], 1e-3));
    CHECK(out.scalars.at("royston_df") == near(ref::royston[1], 1e-6));
    CHECK(out.scalars.at("royston_pvalue") == Approx(ref::royston[2]).epsilon(0.01));

    // The approximation ends at n = 2000.
    Vec x, y;
    for (int i = 0; i < 2001; ++i) {
        x.push_back(std::sin(1.3 * i));
        y.push_back(std::cos(2.1 * i));
    }
    const auto large = run_ok("MVNORM", sheet({{"X", x}, {"Y", y}}), {{"Variables", "X, Y"}});
    CHECK(std::isnan(large.scalars.at("royston_pvalue")));
}

TEST_CASE("MDS of points in the plane reproduces their distances", "[proc_relate][MDS][R4]") {
    const Vec a = {0, 3, 0, 5, 1}, b = {0, 0, 4, 5, 2};
    const auto out = run_ok("MDS", sheet({{"A", a}, {"B", b}}), {{"Variables", "A, B"}});
    CHECK(out.scalars.at("stress") == Approx(0.0).margin(1e-7));
    // Sum of the eigenvalues = total sum of squares about the mean: 18.8 + 20.8.
    CHECK(out.scalars.at("eigenvalue_1") + out.scalars.at("eigenvalue_2") == near(39.6, 1e-12));
    CHECK_FALSE(run("MDS", sheet({{"A", {1, 1, 1, 1}}, {"B", {2, 2, 2, 2}}}), {{"Variables", "A, B"}}).has_value());
}

TEST_CASE("SVM reaches the optimum of the dual problem", "[proc_relate][SVM][R22]") {
    const DataBook db = uv({{"Y", ref::y_binary}});
    const auto linear = run_ok("SVM", db, kYuv, {{"C", 10.0}});
    CHECK(linear.scalars.at("converged") == 1.0);
    CHECK(linear.scalars.at("objective") == near(ref::svm_linear_objective, 1e-6));
    CHECK(linear.scalars.at("w_1") == near(ref::svm_linear_w[0], 1e-3));
    CHECK(linear.scalars.at("w_2") == near(ref::svm_linear_w[1], 1e-3));
    CHECK(linear.scalars.at("intercept") == near(ref::svm_linear_b, 1e-2));
    CHECK(linear.scalars.at("accuracy") == near(ref::svm_linear_accuracy, 1e-9));
    CHECK(linear.scalars.at("n_support_vectors") == ref::svm_linear_nsv);
    const auto rbf = run_ok("SVM", db, kYuv, {{"kernel", "rbf"}, {"C", 1000.0}, {"gamma", 0.5}});
    CHECK(rbf.scalars.at("objective") == near(ref::svm_rbf_objective, 1e-6));
    CHECK(rbf.scalars.at("accuracy") == near(ref::svm_rbf_accuracy, 1e-9));
    CHECK(rbf.scalars.at("n_support_vectors") == ref::svm_rbf_nsv);
    CHECK_FALSE(run("SVM", db, kYuv, {{"kernel", "poly"}}).has_value());

    const auto limited = run_ok("SVM", db, kYuv, {{"C", 10.0}, {"max_iter", 5}});
    CHECK(limited.scalars.at("iterations") == 5.0);
    CHECK(limited.scalars.at("converged") == 0.0);
    CHECK(warns(limited, "did not converge"));
    CHECK_FALSE(run("SVM", db, kYuv, {{"C", -5.0}}).has_value());
}

TEST_CASE("Trees split regardless of scale and offset", "[proc_relate][CART][FOREST][R23][R34]") {
    Vec x, step;
    for (int i = 0; i < 40; ++i) {
        x.push_back(i);
        step.push_back(i < 20 ? 0.0 : 1.0);
    }
    struct Case {
        double x_scale, y_scale, y_shift;
    };
    for (const Case c : {Case{1, 1, 0}, Case{1, 1e-7, 0}, Case{1, 1, 1e9}, Case{1e-13, 1, 0}}) {
        const DataBook db = sheet({{"X", scaled(x, c.x_scale)}, {"Y", scaled(step, c.y_scale, c.y_shift)}});
        const std::map<std::string, std::string> in = {{"Y", "Y"}, {"X", "X"}};
        const auto out = run_ok("CART", db, in, {{"task", "regression"}});
        CHECK(out.scalars.at("n_nodes") == 3.0);
        CHECK(out.scalars.at("r_squared") == near(1.0, 1e-12));
        CHECK(cell(out, "rules", size_t{0}, "Threshold") == near(19.5 * c.x_scale, 1e-12));
        CHECK(cell(out, "rules", size_t{0}, "Left Child (<= Threshold)") == 1.0);
        CHECK(cell(out, "rules", size_t{0}, "Right Child") == 2.0);
        CHECK(cell(out, "rules", size_t{2}, "Prediction") == near(c.y_shift + c.y_scale, 1e-12));
        CHECK(out.saveable_columns.size() == 1);
        CHECK(run_ok("FOREST", db, in, {{"task", "regression"}}).scalars.at("oob_r_squared") > 0.8);
    }
    CHECK_FALSE(run("CART", sheet({{"X", x}, {"Y", step}}), {{"Y", "Y"}, {"X", "X"}}, {{"task", "class"}}).has_value());
}

TEST_CASE("Classifiers report accuracy on unseen rows and save predictions", "[proc_relate][FOREST][NNCLASS][R43]") {
    const DataBook db = uv({{"Y", ref::y_binary}});
    const auto forest = run_ok("FOREST", db, kYuv);
    CHECK(forest.scalars.at("oob_accuracy") <= forest.scalars.at("accuracy"));
    CHECK(contains(forest.find_table("performance")->title, "Out-of-Bag"));
    CHECK(forest.saveable_columns.size() == 1);

    const auto nn = run_ok("NNCLASS", db, kYuv, {{"holdout_pct", 25.0}});
    const auto* t = nn.find_table("test_classification");
    REQUIRE(t != nullptr);
    double held = 0.0;
    for (const auto& row : t->rows) held += number(row[row.size() - 2]);
    CHECK(held == 15.0);
    CHECK(nn.saveable_columns.at(0).column.size() == ref::u.size());
    const auto again = run_ok("NNCLASS", db, kYuv, {{"holdout_pct", 25.0}});
    CHECK(again.scalars.at("test_accuracy") == nn.scalars.at("test_accuracy"));
    CHECK(run_ok("NNCLASS", db, kYuv).scalars.count("test_accuracy") == 0);
}

TEST_CASE("TEXTMINING keeps accented words, contractions and decimals", "[proc_relate][TEXTMINING][R33]") {
    const DataBook db = sheet({}, {{"T", {"", "ÁRVÍZTŰRŐ tükörfúrógép.", "Don't pay 1.5 now", "ŐRÜLT őrült"}}});
    const auto out = run_ok("TEXTMINING", db, {{"Text", "T"}});
    std::vector<std::string> terms;
    for (const auto& row : out.find_table("terms")->rows) terms.push_back(text(row[1]));
    // őrült occurs twice; the others tie and are listed alphabetically by bytes.
    CHECK(terms == std::vector<std::string>{"őrült", "1.5", "don't", "now", "pay", "tükörfúrógép", "árvíztűrő"});
    CHECK(text(out.find_table("similarity")->rows[0][0]) == "Row 2");
}

TEST_CASE("Long runs stop when cancelled", "[proc_relate][R36]") {
    st::engine::ProcedureRegistry registry;
    st::proc::register_relate_procedures(registry);
    const DataBook db = uv({{"Y", ref::y_binary}, {"N", ref::y_zero}, {"W", ref::y_normal}});
    const std::map<std::string, std::map<std::string, std::string>> cases = {
        {"NNCLASS", kYuv}, {"FOREST", kYuv}, {"SVM", kYuv}, {"CART", kYuv}, {"REGSELECT", {{"Y", "W"}, {"X", "U, V"}}},
        {"ZINB", {{"Y", "N"}, {"X", "U"}}}, {"KMEANS", {{"Variables", "U, V"}}}, {"CLUSTER", {{"Variables", "U, V"}}},
        {"MDS", {{"Variables", "U, V"}}}, {"MVNORM", {{"Variables", "U, V"}}}};
    for (const auto& [id, inputs] : cases) {
        ProcedureRequest request;
        request.inputs = inputs;
        st::core::JobContext job;
        job.request_cancel();
        const auto r = st::engine::execute_procedure(*registry.find(id), db, request, job);
        INFO(id);
        REQUIRE_FALSE(r.has_value());
        CHECK(r.error().code == st::core::ErrorCode::Cancelled);
    }
}
