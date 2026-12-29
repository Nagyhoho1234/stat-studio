// Degenerate data, bad input and row handling.
#include "describe_test_util.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

using Catch::Approx;
using namespace describe_test;

TEST_CASE("No procedure throws or reports non-finite success on degenerate data", "[proc_describe]") {
    const double inf = std::numeric_limits<double>::infinity();
    const std::vector<std::pair<std::string, std::vector<double>>> datasets = {
        {"empty", {}},
        {"one", {3.0}},
        {"two", {3.0, 4.0}},
        {"constant", std::vector<double>(12, 0.1)},
        {"zeros", std::vector<double>(12, 0.0)},
        {"missing", std::vector<double>(12, kMissing)},
        {"infinite", {1.0, inf, 2.0, 3.0, 5.0, 4.0, 7.0, 6.0, 9.0, 8.0}},
        {"huge", {1e200, 2e200, 3e200, 5e200, 4e200, 7e200, 6e200, 9e200, 8e200, 1.1e201}},
        {"tiny", {1e-200, 2e-200, 3e-200, 5e-200, 4e-200, 7e-200, 6e-200, 9e-200, 8e-200, 1.1e-199}},
        {"mixed", {-1e60, 1e-60, 3.0, 1e60, 0.0, 2.0, -5.0, 1.0, 1e30, 7.0}},
        {"outlier", {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0}}};
    for (const auto& id : {"ONEVAR", "MULTVAR", "TABULATION", "FTABLE", "CROSSTABS", "CONTINGENCY", "ROWSTATS", "SUBSET", "OUTLIERS",
                           "TOLERANCE", "TOLERANCELIMS", "DISTFIT", "CENSORED", "CENSOREDONEVAR", "MIXTURE_UNIV", "MIXTURE_BIV",
                           "MIXTURE_NONNORM", "PROBDIST", "SAMPDIST", "SIXSIGMA", "BOXCOXREG", "POWERTRANS"}) {
        for (const auto& [name, v] : datasets) {
            INFO(id << " on " << name);
            std::vector<double> other(v.size());
            for (std::size_t i = 0; i < v.size(); ++i) other[i] = static_cast<double>(i % 4);
            const auto db = book({{"v", v}, {"w", other}});
            Inputs in;
            for (const auto& f : registry().find(id)->inputs()) {
                if (!f.required) continue;
                const bool list = f.kind == st::engine::InputKind::NumericColumnList || f.kind == st::engine::InputKind::AnyColumnList;
                in[f.key] = list ? "v, w" : in.empty() ? "v" : "w";
            }
            bool ok = false;
            REQUIRE_NOTHROW(ok = run(id, db, in).has_value());
            if (!ok) continue;
            const auto r = run(id, db, in);
            for (const auto& [key, val] : r->scalars) {
                INFO(key << " = " << val);
                CHECK_FALSE(std::isnan(val));
            }
        }
    }
}

TEST_CASE("Constant data: undefined statistics are not reported as numbers", "[proc_describe]") {
    const auto db = book({{"x", std::vector<double>(10, 0.1)}, {"y", {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}}, {"z", {2, 1, 4, 3, 6, 5, 8, 7, 10, 9}}});
    const auto differs = run("ONEVAR", db, {{"Data", "x"}}, {{"null_mean", 0.0}});
    REQUIRE(differs.has_value());
    CHECK(differs->scalars.at("stddev") == 0.0);
    CHECK(differs->scalars.at("t_stat") == std::numeric_limits<double>::infinity());
    CHECK(differs->scalars.at("t_pvalue") == 0.0);
    CHECK_FALSE(differs->warnings.empty());
    for (const auto& [key, val] : differs->scalars) {
        CHECK(key.find("shapiro") == std::string::npos);
        CHECK(key.find("anderson") == std::string::npos);
    }
    const auto same = run("ONEVAR", db, {{"Data", "x"}}, {{"null_mean", 0.1}});
    REQUIRE(same.has_value());
    CHECK(same->scalars.count("t_pvalue") == 0);

    for (const auto& id : {"TOLERANCELIMS", "DISTFIT", "CENSORED", "MIXTURE_UNIV", "MIXTURE_NONNORM", "POWERTRANS"}) {
        INFO(id);
        CHECK_FALSE(run(id, db, {{"Data", "x"}}).has_value());
    }
    const auto m = run("MULTVAR", db, {{"Data", "x, y, z"}});
    REQUIRE(m.has_value());
    CHECK_FALSE(m->warnings.empty());
    CHECK(blank(m->find_table("pearson")->rows[2][1]));
    CHECK_FALSE(blank(m->find_table("pearson")->rows[2][3]));
}

TEST_CASE("Anderson-Darling p-value vanishes for grossly non-normal data", "[proc_describe]") {
    std::vector<double> x;
    for (int i = 1; i < 3000; ++i) x.push_back(std::exp(std::tan(1.5 * (2.0 * i / 3000.0 - 1.0))));
    const auto r = run("ONEVAR", book({{"x", x}}), {{"Data", "x"}});
    REQUIRE(r.has_value());
    CHECK(r->scalars.at("anderson_darling_pvalue") < 1e-10);
}

TEST_CASE("Censoring input is validated", "[proc_describe]") {
    const auto db = book({{"t", {5, 6, 7, 8, 9}}, {"c", {0, 1, 0, kMissing, 0}}, {"bad", {0, 2, 0, 1, 0}}, {"lower", {6, 5, 6, 7, 8}}},
                         {{"txt", {"a", "b", "a", "b", "a"}}});
    for (const auto& id : {"CENSORED", "CENSOREDONEVAR"}) {
        INFO(id);
        for (const auto& c : {"nope", "txt", "bad"}) CHECK_FALSE(run(id, db, {{"Data", "t"}, {"Censor", c}}).has_value());
        CHECK_FALSE(run(id, db, {{"Data", "t"}, {"Censor", "bad"}}, {{"CensorCoding", "EventIs1"}}).has_value());
        CHECK(run(id, db, {{"Data", "t"}, {"Censor", "c"}}).has_value());
    }
    // The row without a flag is left out, not counted as uncensored.
    const auto r = run("CENSORED", db, {{"Data", "t"}, {"Censor", "c"}});
    CHECK(r->scalars.at("events") + r->scalars.at("censored") == 4.0);
    CHECK_FALSE(r->find_table("parameters")->footnotes.empty());
    // Upper below lower in row 1
    CHECK_FALSE(run("CENSOREDONEVAR", db, {{"Data", "lower"}, {"Upper", "t"}}).has_value());
    CHECK_FALSE(run("CENSOREDONEVAR", db, {{"Data", "t"}, {"Upper", "nope"}}).has_value());
}

TEST_CASE("Calculators reject impossible input", "[proc_describe]") {
    const auto db = book({});
    using nlohmann::json;
    for (const json& o : std::vector<json>{
             {{"distribution", "Foo"}}, {{"param2", -3.0}}, {{"distribution", "StudentT"}, {"param1", 0.0}},
             {{"distribution", "FisherF"}, {"param1", 0.0}}, {{"distribution", "Cauchy"}, {"param2", 1e308}},
             {{"distribution", "Uniform"}, {"param1", 5.0}, {"param2", 2.0}}, {{"p", 2.0}},
             {{"distribution", "Binomial"}, {"param1", 2.5}}}) {
        INFO(o.dump());
        CHECK_FALSE(run("PROBDIST", db, {}, o).has_value());
    }
    for (const json& o : std::vector<json>{{{"distribution", "Weibull"}}, {{"stddev", -2.0}}, {{"lower_limit", 12.0}},
                                           {{"calculate", "Median"}}, {{"calculate", "UpperCriticalValue"}, {"area", 0.0}}}) {
        INFO(o.dump());
        CHECK_FALSE(run("SAMPDIST", db, {}, o).has_value());
    }
    for (const json& o : std::vector<json>{
             {{"metric", "DefectCounts"}, {"units", 10.0}, {"defects", 17.0}}, {{"metric", "DefectCounts"}, {"units", 0.0}, {"defects", 1.0}},
             {{"metric", "DefectCounts"}, {"units", 10.0}, {"defects", -4.0}}, {{"units", 10.0}, {"defects", 1.0}},
             {{"metric", "YieldPct"}, {"value", 101.0}}, {{"metric", "Foo"}}}) {
        INFO(o.dump());
        CHECK_FALSE(run("SIXSIGMA", db, {}, o).has_value());
    }
}

TEST_CASE("DISTFIT reports the chosen distribution honestly", "[proc_describe]") {
    const auto db = book({{"x", {-1.0, 2.0, 2.5, 3.1, 4.0, 4.4, 5.2, 6.0, 6.3, 8.0}}});
    CHECK_FALSE(run("DISTFIT", db, {{"Data", "x"}}, {{"distribution", "Weibull"}}).has_value());
    CHECK_FALSE(run("DISTFIT", db, {{"Data", "x"}}, {{"distribution", "Bogus"}}).has_value());
    const auto u = run("DISTFIT", db, {{"Data", "x"}}, {{"distribution", "Uniform"}});
    REQUIRE(u.has_value());
    CHECK(u->analysis_summary.starts_with("Selected distribution: Uniform"));
}

TEST_CASE("Mixture fits do not depend on the units", "[proc_describe]") {
    std::vector<double> x = {0.8, 0.9, 1.0, 1.05, 1.1, 1.15, 1.2, 1.3, 7.2, 7.6, 7.9, 8.0, 8.1, 8.2, 8.5, 9.0};
    std::vector<double> y = {3, 4, 2, 5, 3, 4, 2, 4, 9, 8, 10, 9, 8, 11, 9, 10};
    const double n = 16.0;
    struct Case { const char* id; const char* extra; };
    for (const auto& [id, dist] : {Case{"MIXTURE_UNIV", ""}, Case{"MIXTURE_NONNORM", "Lognormal"}, Case{"MIXTURE_NONNORM", "Weibull"},
                                   Case{"MIXTURE_BIV", ""}}) {
        double ll = 0.0;
        for (double unit : {1.0, 1e-5, 1e7}) {
            INFO(id << dist << " x " << unit);
            auto xs = x;
            for (double& v : xs) v *= unit;
            nlohmann::json o = nlohmann::json::object();
            if (*dist) o["distribution"] = dist;
            const Inputs in = std::string(id) == "MIXTURE_BIV" ? Inputs{{"X", "x"}, {"Y", "y"}} : Inputs{{"Data", "x"}};
            const auto r = run(id, book({{"x", xs}, {"y", y}}), in, o);
            REQUIRE(r.has_value());
            CHECK(r->scalars.at("w1") == Approx(0.5).margin(1e-3));
            const double l = r->scalars.at("log_likelihood") + n * std::log(unit);
            if (unit == 1.0) ll = l;
            else CHECK(l == Approx(ll).epsilon(1e-6));
        }
    }
    const auto db = book({{"x", x}});
    CHECK_FALSE(run("MIXTURE_UNIV", db, {{"Data", "x"}}, {{"max_iter", 0}}).has_value());
    const auto stopped = run("MIXTURE_UNIV", db, {{"Data", "x"}}, {{"max_iter", 1}});
    REQUIRE(stopped.has_value());
    CHECK_FALSE(stopped->warnings.empty());
}

TEST_CASE("TOLERANCELIMS uses the specification limits", "[proc_describe]") {
    const auto db = book({{"x", {1, 2, 3, 4, 5, 6, 7, 8, 9}}});  // mean 5, SD sqrt(7.5)
    const auto r = run("TOLERANCELIMS", db, {{"Data", "x"}}, {{"lsl", 5.0}, {"usl", 100.0}});
    REQUIRE(r.has_value());
    CHECK(r->scalars.at("pct_beyond_spec") == Approx(50.0));
    CHECK(r->scalars.at("within_spec") == 0.0);
    REQUIRE(r->find_table("capability") != nullptr);
    CHECK_FALSE(run("TOLERANCELIMS", db, {{"Data", "x"}}, {{"lsl", 5.0}, {"usl", 4.0}}).has_value());
    const auto none = run("TOLERANCELIMS", db, {{"Data", "x"}});
    REQUIRE(none.has_value());
    CHECK(none->find_table("capability") == nullptr);
}

TEST_CASE("TOLERANCE one-sided bounds are symmetric", "[proc_describe]") {
    std::vector<double> x;
    for (int i = 1; i <= 100; ++i) x.push_back(i);
    const auto r = run("TOLERANCE", book({{"x", x}}), {{"Data", "x"}}, {{"two_sided", false}, {"proportion", 90.0}, {"confidence_level", 95.0}});
    REQUIRE(r.has_value());
    // scipy: smallest s with binom.cdf(s - 1, 100, .9) >= .95 is 96
    CHECK(r->scalars.at("upper_limit") == 96.0);
    CHECK(r->scalars.at("lower_limit") == 5.0);
}

TEST_CASE("ROWSTATS honours row selection and keeps column length", "[proc_describe]") {
    const auto db = book({{"a", {1, 2, 3, 4}}, {"b", {3, 4, 5, 6}}});
    const auto r = run("ROWSTATS", db, {{"Data", "a, b"}}, nlohmann::json::object(), {0, 1});
    REQUIRE(r.has_value());
    CHECK(r->scalars.at("rows") == 2.0);
    REQUIRE_FALSE(r->saveable_columns.empty());
    for (const auto& s : r->saveable_columns) {
        if (s.key == "data_column" || s.key == "code_column") {  // one entry per value of the rows used
            CHECK(s.column.numeric == (s.key == "data_column" ? std::vector<double>{3, 5, 4, 6} : std::vector<double>{3, 3, 4, 4}));
            continue;
        }
        REQUIRE(s.column.size() == 4);
        CHECK(s.column.is_missing(0));
        CHECK_FALSE(s.column.is_missing(3));
    }
}

TEST_CASE("Categorical tables: numeric order, bad frequencies, size limit", "[proc_describe]") {
    const auto t = run("TABULATION", book({{"x", {10, 9, 2, 1, 100, 2}}}), {{"Data", "x"}});
    REQUIRE(t.has_value());
    const auto& rows = t->find_table("table")->rows;
    REQUIRE(rows.size() >= 5);
    std::vector<std::string> seen;
    for (std::size_t i = 0; i < 5; ++i) {
        for (const auto& cell : rows[i]) {
            if (const auto* s = std::get_if<std::string>(&cell)) {
                seen.push_back(*s);
                break;
            }
        }
    }
    CHECK(seen == std::vector<std::string>{"1", "2", "9", "10", "100"});

    const std::vector<std::pair<std::string, std::vector<std::string>>> labels = {{"r", {"a", "a", "b", "b"}}, {"c", {"x", "y", "x", "y"}}};
    const Inputs in = {{"RowVar", "r"}, {"ColVar", "c"}, {"Frequencies", "f"}};
    for (const auto& id : {"CROSSTABS", "CONTINGENCY"}) {
        INFO(id);
        CHECK_FALSE(run(id, book({{"f", {0, 0, 0, 0}}}, labels), in).has_value());
        CHECK_FALSE(run(id, book({{"f", {1, 2, -3, 4}}}, labels), in).has_value());
        std::vector<double> id_col(300);
        for (std::size_t i = 0; i < id_col.size(); ++i) id_col[i] = static_cast<double>(i);
        CHECK_FALSE(run(id, book({{"i", id_col}, {"j", id_col}}), {{"RowVar", "i"}, {"ColVar", "j"}}).has_value());
    }
    const auto zero = run("CONTINGENCY", book({{"f", {5, 0, 3, 4}}}, labels), in);
    REQUIRE(zero.has_value());
    CHECK(zero->scalars.count("odds_ratio") == 0);
    CHECK(std::get<std::string>((*row(*zero, "odds", "Odds ratio"))[3]) == "infinite");
    CHECK_FALSE(run("FTABLE", book({{"n", {3, -1}}}), {{"Counts", "n"}}).has_value());
}

TEST_CASE("Power transformations: limits and unusable input", "[proc_describe]") {
    // Best power is above 5: must be flagged, not presented as an optimum.
    std::vector<double> x;
    for (int i = 1; i <= 40; ++i) x.push_back(std::pow(i / 41.0, 1.0 / 12.0));
    const auto r = run("POWERTRANS", book({{"x", x}}), {{"Data", "x"}});
    REQUIRE(r.has_value());
    CHECK_FALSE(r->warnings.empty());
    CHECK(r->scalars.count("ci_upper") == 0);
    const auto db = book({{"y", {1, 2, 3, 4, 5, 7}}, {"x", {1, 2, 3, 4, 5, 6}}, {"neg", {-1, 2, 3, 4, 5, 7}}});
    CHECK_FALSE(run("POWERTRANS", db, {{"Data", "y"}}, {{"lambda_min", 2.0}, {"lambda_max", -2.0}}).has_value());
    CHECK_FALSE(run("POWERTRANS", db, {{"Data", "y"}}, {{"shift", 1e300}}).has_value());
    CHECK_FALSE(run("BOXCOXREG", db, {{"Y", "neg"}, {"X", "x"}}).has_value());
    CHECK(run("BOXCOXREG", db, {{"Y", "neg"}, {"X", "x"}}, {{"shift", 2.0}}).has_value());
    CHECK_FALSE(run("BOXCOXREG", db, {{"Y", "y"}, {"X", "x"}}, {{"forecast_at", "3, abc"}}).has_value());
    const auto neg = run("POWERTRANS", db, {{"Data", "neg"}});
    REQUIRE(neg.has_value());
    CHECK(neg->scalars.count("lambda") == 0);
}

TEST_CASE("SUBSET leaves the SD of a one-value group blank", "[proc_describe]") {
    const auto r = run("SUBSET", book({{"x", {1, 2, 3, 4}}, {"g", {10, 2, 2, 2}}}), {{"Data", "x"}, {"Group", "g"}});
    REQUIRE(r.has_value());
    const auto& rows = r->find_table("summary")->rows;
    CHECK(std::get<std::string>(rows[0][0]) == "2");  // numeric order: 2 before 10
    std::size_t blanks = 0;
    for (const auto& c : rows[1]) blanks += blank(c) ? 1U : 0U;
    CHECK(blanks == 3);
}

TEST_CASE("Preferences apply unless an option is given", "[proc_describe]") {
    std::vector<double> x;
    for (int i = 1; i <= 100; ++i) x.push_back(i % 37);
    const auto db = book({{"x", x}});
    for (const auto& id : {"ONEVAR", "TOLERANCELIMS", "TOLERANCE"}) {
        INFO(id);
        st::engine::ProcedureRequest req;
        req.inputs["Data"] = "x";
        st::core::JobContext job;
        const auto base = st::engine::execute_procedure(*registry().find(id), db, req, job);
        req.preferences.confidence_level = 80.0;
        const auto pref = st::engine::execute_procedure(*registry().find(id), db, req, job);
        req.options["confidence_level"] = 95.0;
        const auto opt = st::engine::execute_procedure(*registry().find(id), db, req, job);
        REQUIRE((base.has_value() && pref.has_value() && opt.has_value()));
        const auto text = [](const st::engine::ProcedureOutput& o) {
            std::string s;
            for (const auto& t : o.tables) s += t.to_plain_text();
            return s;
        };
        CHECK(text(*pref) != text(*base));
        CHECK(text(*opt) == text(*base));
    }
}

TEST_CASE("The engine runs every calculator with its declared defaults", "[proc_describe]") {
    const auto db = book({});
    for (const auto& id : {"PROBDIST", "SAMPDIST", "SIXSIGMA"}) {
        INFO(id);
        st::core::JobContext job;
        const auto r = st::engine::execute_procedure(*registry().find(id), db, {}, job);
        REQUIRE(r.has_value());
        CHECK(r->scalars == run(id, db, {})->scalars);
        CHECK(r->warnings.empty());
    }
}
