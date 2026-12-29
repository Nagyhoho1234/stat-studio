// =============================================================================
//  compare_hyptest.cpp — HYPTEST1, HYPTEST2, COMPAREPROPORTIONS, COMPARERATES
// =============================================================================

#include "compare_common.hpp"
#include "compare_power.hpp"

#include <boost/math/special_functions/gamma.hpp>

#include <algorithm>
#include <cmath>
#include <functional>
#include <initializer_list>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace st::proc::cmp_detail {
namespace {

using namespace st::engine;

// Exact tails of discrete distributions, and the matching exact confidence limits.
double poisson_p(double k, double mean, Tail tail) {
    if (!(mean > 0.0)) return tail_p(k > 0.0 ? 0.0 : 1.0, 1.0, tail);  // under H0 no event can occur
    const double upper = (k <= 0.0) ? 1.0 : boost::math::gamma_p(k, mean);
    return tail_p(upper, boost::math::gamma_q(k + 1.0, mean), tail);
}

double binomial_p(double x, double n, double p, Tail tail) {
    const double upper = (x <= 0.0) ? 1.0 : st::math::beta_cdf(p, x, n - x + 1.0);
    const double lower = (x >= n) ? 1.0 : st::math::beta_cdf(1.0 - p, n - x, x + 1.0);
    return tail_p(upper, lower, tail);
}

std::pair<double, double> binomial_limits(double x, double n, double alpha) {
    return {x <= 0.0 ? 0.0 : st::math::beta_quantile(alpha * 0.5, x, n - x + 1.0),
            x >= n ? 1.0 : st::math::beta_quantile(1.0 - alpha * 0.5, x + 1.0, n - x)};
}

bool is_whole(double v) { return v >= 0.0 && std::floor(v) == v; }

std::string check_size(const std::string& name, double n, double minimum) {
    if (std::isfinite(n) && n >= minimum) return {};
    return name + " must be at least " + fmt_num(minimum);
}

std::string check_sd(const std::string& name, double sd) {
    return (std::isfinite(sd) && sd >= 0.0) ? std::string{} : name + " must not be negative";
}

std::string check_events(const std::string& name, double events, const std::string& n_name, double n) {
    if (!is_whole(events) || !is_whole(n) || n < 1.0) return name + " and " + n_name + " must be whole numbers";
    if (events > n) return name + " (" + fmt_num(events) + ") cannot be more than " + n_name + " (" + fmt_num(n) + ")";
    return {};
}

// First non-empty message, if any.
std::string first_problem(std::initializer_list<std::string> messages) {
    for (const auto& m : messages) {
        if (!m.empty()) return m;
    }
    return {};
}

struct SummaryTest {
    std::string label;
    std::string stat_name;
    std::string df_text;
    double est{kNaN};
    double se{kNaN};
    double stat{kNaN};
    double df{kNaN};
    double p{kNaN};
    double ci_lo{kNaN};
    double ci_hi{kNaN};
};

ProcedureOutput render_summary_test(const ProcedureRequest& req, const std::string& id, const std::string& point_label,
                                    const SummaryTest& r, double h0, double conf_pct, Tail tail) {
    const double alpha = 1.0 - conf_pct / 100.0;
    const std::string conf = fmt_num(conf_pct, 4) + "% CI";
    ProcedureOutput out;
    out.procedure_id = id;
    out.title = r.label;
    if (std::isnan(r.p)) out.warnings.push_back(not_computable_note());
    if (req.output_enabled("results")) {
        TableOutput t;
        t.key = "results";
        t.title = r.label;
        t.headers = {"Item", "Value"};
        t.rows = {
            {cell_str("Null Value (H0)"), cell_num(h0)},
            {cell_str("Alternative"), cell_str(tail_name(tail))},
            {cell_str("Estimate"), cell_num(r.est)},
            {cell_str("Standard Error"), cell_num(r.se)},
            {cell_str(r.stat_name), cell_num(r.stat)},
            {cell_str("Degrees of Freedom"), r.df_text.empty() ? cell_blank() : cell_str(r.df_text)},
            {cell_str("P-Value"), cell_num(r.p)},
            {cell_str(conf + " Lower"), cell_num(r.ci_lo)},
            {cell_str(conf + " Upper"), cell_num(r.ci_hi)},
            {cell_str("Decision (alpha=" + fmt_num(alpha, 3) + ")"), cell_str(decision_text(r.p, alpha))}
        };
        out.tables.push_back(std::move(t));
    }
    if (req.output_enabled("summary_plot") && std::isfinite(r.ci_lo) && std::isfinite(r.ci_hi)) {
        PlotSpec sp;
        sp.key = "summary_plot";
        sp.title = r.label + ": Estimate & " + conf;
        sp.kind = PlotKind::ErrorBar;
        sp.y_label = "Parameter Value";
        PlotSeries pts;
        pts.name = "Estimate";
        pts.kind = PlotKind::ErrorBar;
        pts.x = {1.0};
        pts.y = {r.est};
        pts.lower = {r.ci_lo};
        pts.upper = {r.ci_hi};
        pts.labels = {point_label};
        pts.color = "#2563EB";
        sp.series.push_back(std::move(pts));
        sp.ref_lines.push_back({true, h0, "H0 = " + fmt_num(h0, 4), "#DC2626", "dash"});
        out.plots.push_back(std::move(sp));
    }
    out.scalars = {
        {"estimate", r.est}, {"std_error", r.se}, {"statistic", r.stat}, {"df", r.df},
        {"p_value", r.p}, {"ci_lower", r.ci_lo}, {"ci_upper", r.ci_hi}, {"h0", h0}
    };
    out.analysis_summary = r.label + ": estimate = " + fmt_num(r.est) + ", " + r.stat_name + " = " + fmt_num(r.stat, 4) +
                           ", p = " + fmt_pval(r.p) + ", " + conf + " [" + fmt_num(r.ci_lo) + ", " + fmt_num(r.ci_hi) + "].";
    return out;
}

// Power of the test against the true parameter value h0 +/- 4 standard errors, on the scale where the
// standard error is constant: value(u) converts u standard errors to the parameter.
struct PowerCurve {
    std::string parameter;
    std::string note;
    double sigma{kNaN};                  // assumed standard deviation, when there is one
    std::function<double(double)> value;
    std::function<double(double)> power;  // of the parameter value
    double least{-kInf};
    double most{kInf};
};

OptionSpec assumed_sigma_option() {
    return {"AssumedSigma", "Assumed Sigma (power curve)", OptionKind::Double, nullptr, 0.0, 1e300, true, {},
            "Population standard deviation behind the power curve for means; the sample value if not set"};
}

void add_power_curve(ProcedureOutput& out, const ProcedureRequest& req, const PowerCurve& c, double h0, double conf_pct) {
    if (!req.output_enabled("power_curve")) return;
    if (!c.power) {
        if (!c.note.empty()) out.warnings.push_back(c.note);
        return;
    }
    PlotSpec p;
    p.key = "power_curve";
    p.title = "Power Curve (alpha = " + fmt_num(1.0 - conf_pct / 100.0, 3) +
              (std::isnan(c.sigma) ? "" : ", sigma = " + fmt_num(c.sigma)) + ")" + (c.note.empty() ? "" : ": " + c.note);
    p.kind = PlotKind::Line;
    p.x_label = "True " + c.parameter;
    p.y_label = "Power";
    PlotSeries s;
    s.name = "Power";
    s.kind = PlotKind::Line;
    s.show_line = true;
    s.show_markers = false;
    s.color = "#2563EB";
    for (int i = -80; i <= 80; ++i) {
        const double x = (i == 0) ? h0 : c.value(0.05 * i);
        if (x < c.least || x > c.most) continue;
        s.x.push_back(x);
        s.y.push_back(c.power(x));
    }
    p.series.push_back(std::move(s));
    p.ref_lines.push_back({false, h0, "H0 = " + fmt_num(h0, 4), "#DC2626", "dash"});
    out.plots.push_back(std::move(p));
}

// Rows of a count table that cannot be used, by source row number.
void warn_bad_rows(ProcedureOutput& out, const std::vector<std::size_t>& rows, const std::string& rule) {
    if (rows.empty()) return;
    std::string list;
    for (std::size_t i = 0; i < std::min<std::size_t>(rows.size(), 10); ++i) {
        list += (i == 0 ? "" : ", ") + std::to_string(rows[i] + 1);
    }
    if (rows.size() > 10) list += ", ...";
    out.warnings.push_back(std::to_string(rows.size()) + " row(s) were left out (row " + list + "): " + rule);
}

// -----------------------------------------------------------------------------
// 10. HYPTEST1 — Hypothesis Tests (One Sample, Summary Statistics)
// -----------------------------------------------------------------------------
class HypTest1Procedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "HYPTEST1",
            "Hypothesis Tests (One Sample)",
            "Compare/Hypothesis Tests/One Sample",
            "Compare",
            "Performs one-sample hypothesis tests and confidence intervals from summary statistics "
            "for mean (t or z), variance/std dev (chi-squared), proportion (exact binomial), Poisson rate (exact), or correlation (Fisher z).",
            "Hypothesis Tests (One Sample).md",
            {"hypothesis test", "one sample", "z-test", "t-test", "chi-squared", "proportion", "poisson rate"},
            {"HYPOTHESIS_TEST_1"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"NullValue", "Null Hypothesis Value", InputKind::ScalarNumber, false, "H0 parameter value (0 if empty)", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"TestType", "Parameter / Test Type", OptionKind::Enum, "mean_t", 0.0, 0.0, false,
             {"mean_t", "mean_z", "variance", "stddev", "proportion", "rate", "correlation"},
             "Type of one-sample test"},
            {"Correlation", "Sample Correlation", OptionKind::Double, 0.0, -1.0, 1.0, true, {}, "Observed correlation coefficient"},
            {"SampleMean", "Sample Mean", OptionKind::Double, 0.0, 0.0, 0.0, false, {}, "Observed sample mean"},
            {"StdDev", "Sample / Known Std. Dev.", OptionKind::Double, 1.0, 0.0, 1e300, true, {}, "Sample or known standard deviation"},
            {"N", "Sample Size (n)", OptionKind::Double, 30.0, 1.0, 1e9, true, {}, "Number of observations / trials / exposure"},
            {"Events", "Events / Successes", OptionKind::Double, 15.0, 0.0, 1e9, true, {}, "Observed count for proportion or rate test"},
            {"NullValue", "Null Hypothesis Value (H0)", OptionKind::Double, nullptr, 0.0, 0.0, false, {}, "Hypothesized parameter value; 0 if not set"},
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.99, true, {}, "Confidence level"},
            assumed_sigma_option(),
            {"Alternative", "Alternative Hypothesis", OptionKind::Enum, "two-sided", 0.0, 0.0, false,
             {"two-sided", "greater", "less"}, "Direction of alternative"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"results", "Hypothesis Test Results", OutputKind::Table, true, {}},
            {"summary_plot", "Distribution & Test Statistic", OutputKind::Plot, true, {}},
            {"power_curve", "Power Curve", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        (void)databook;
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        const auto type_res = choice_option(req, "TestType", "mean_t",
                                            {"mean_t", "mean_z", "variance", "stddev", "proportion", "rate", "correlation"});
        if (!type_res) return type_res.error();
        const std::string ttype = *type_res;
        const auto tail_res = tail_option(req);
        if (!tail_res) return tail_res.error();
        const Tail tail = *tail_res;
        const double conf_pct = get_confidence_pct(req);
        const double alpha = 1.0 - conf_pct / 100.0;
        const double zc = st::math::normal_quantile(1.0 - alpha * 0.5);
        auto invalid = [](const std::string& msg) { return st::core::make_error(st::core::ErrorCode::InvalidArgument, msg); };
        const double h0 = get_opt_double_or_input(req, "NullValue", 0.0);
        const double n = req.option_double("N", 30.0);
        const double xbar = req.option_double("SampleMean", 0.0);
        const double s = req.option_double("StdDev", 1.0);
        const double events = req.option_double("Events", 15.0);

        const double assumed = option_given(req, "AssumedSigma") ? req.option_double("AssumedSigma", 0.0) : kNaN;
        if (assumed <= 0.0) return invalid("AssumedSigma must be more than 0");

        SummaryTest r;
        PowerCurve curve;
        std::string problem;
        if (ttype == "mean_z" || ttype == "mean_t") {
            const bool is_t = (ttype == "mean_t");
            problem = first_problem({check_size("N", n, is_t ? 2.0 : 1.0), check_sd("StdDev", s)});
            if (!problem.empty()) return invalid(problem);
            r.label = is_t ? "One-Sample Mean (t-test)" : "One-Sample Mean (z-test)";
            r.stat_name = is_t ? "t" : "z";
            r.est = xbar;
            r.se = s / std::sqrt(n);
            r.stat = t_ratio(xbar - h0, r.se, std::max(std::abs(xbar), std::abs(h0)));
            double crit = zc;
            if (is_t) {
                r.df = n - 1.0;
                r.df_text = fmt_num(r.df);
                r.p = p_from_t(r.stat, r.df, tail);
                crit = st::math::t_quantile(1.0 - alpha * 0.5, r.df);
            } else {
                r.p = p_from_z(r.stat, tail);
            }
            r.ci_lo = r.est - crit * r.se;
            r.ci_hi = r.est + crit * r.se;
            curve.parameter = "Mean";
            curve.sigma = std::isnan(assumed) ? s : assumed;
            const double se = curve.sigma / std::sqrt(n);
            const double df = r.df;
            curve.value = [=](double u) { return h0 + u * se; };
            if (se > 0.0) {
                curve.power = [=](double x) {
                    const double shift = (x - h0) / se;
                    return is_t ? t_test_power(shift, df, alpha, tail) : z_test_power(shift, 1.0, 1.0, alpha, tail);
                };
            } else {
                curve.note = "No power curve: the standard deviation is 0. Set AssumedSigma to draw one.";
            }
        } else if (ttype == "variance" || ttype == "stddev") {
            problem = first_problem({check_size("N", n, 2.0), check_sd("StdDev", s),
                                     h0 > 0.0 ? "" : "NullValue must be more than 0 for a variance or standard deviation"});
            if (!problem.empty()) return invalid(problem);
            const bool is_sd = (ttype == "stddev");
            const double s2 = s * s;
            r.label = is_sd ? "One-Sample Std. Dev. (chi-squared)" : "One-Sample Variance (chi-squared)";
            r.stat_name = "Chi-Squared";
            r.df = n - 1.0;
            r.df_text = fmt_num(r.df);
            r.est = is_sd ? s : s2;
            r.stat = r.df * s2 / (is_sd ? h0 * h0 : h0);
            r.p = p_from_chi2(r.stat, r.df, tail);
            const double v_lo = r.df * s2 / st::math::chi2_quantile(1.0 - alpha * 0.5, r.df);
            const double v_hi = r.df * s2 / st::math::chi2_quantile(alpha * 0.5, r.df);
            r.ci_lo = is_sd ? std::sqrt(v_lo) : v_lo;
            r.ci_hi = is_sd ? std::sqrt(v_hi) : v_hi;
            curve.parameter = is_sd ? "Standard Deviation" : "Variance";
            const double df = r.df;
            const double log_se = std::sqrt((is_sd ? 0.5 : 2.0) / df);
            curve.value = [=](double u) { return h0 * std::exp(u * log_se); };
            curve.power = [=](double x) {
                const double ratio = x / h0;
                return chi2_test_power(is_sd ? ratio * ratio : ratio, df, alpha, tail);
            };
        } else if (ttype == "proportion") {
            problem = first_problem({check_events("Events", events, "N", n),
                                     (h0 > 0.0 && h0 < 1.0) ? "" : "NullValue must be between 0 and 1 for a proportion"});
            if (!problem.empty()) return invalid(problem);
            r.label = "One-Sample Proportion (exact binomial)";
            r.stat_name = "Events";
            r.est = events / n;
            r.se = std::sqrt(r.est * (1.0 - r.est) / n);
            r.stat = events;
            r.p = binomial_p(events, n, h0, tail);
            std::tie(r.ci_lo, r.ci_hi) = binomial_limits(events, n, alpha);
            curve.parameter = "Proportion";
            curve.least = 0.0;
            curve.most = 1.0;
            curve.value = [=](double u) { return h0 + u * std::sqrt(h0 * (1.0 - h0) / n); };
            curve.power = [=](double x) { return binomial_power(n, h0, x, alpha, tail); };
        } else if (ttype == "rate") {
            problem = first_problem({n > 0.0 && std::isfinite(n) ? "" : "N (exposure) must be positive",
                                     is_whole(events) ? "" : "Events must be a whole number",
                                     h0 >= 0.0 ? "" : "NullValue must not be negative for a rate"});
            if (!problem.empty()) return invalid(problem);
            r.label = "One-Sample Poisson Rate";
            r.stat_name = "Events (exact Poisson)";
            r.est = events / n;
            r.se = std::sqrt(events) / n;
            r.stat = events;
            r.p = poisson_p(events, h0 * n, tail);
            r.ci_lo = (events <= 0.0) ? 0.0 : st::math::chi2_quantile(alpha * 0.5, 2.0 * events) / (2.0 * n);
            r.ci_hi = st::math::chi2_quantile(1.0 - alpha * 0.5, 2.0 * (events + 1.0)) / (2.0 * n);
            curve.parameter = "Rate";
            curve.least = 0.0;
            curve.value = [=](double u) { return h0 + u * std::max(std::sqrt(h0 / n), 1.0 / n); };
            curve.power = [=](double x) { return poisson_power(h0 * n, x * n, alpha, tail); };
        } else {
            const double rho = req.option_double("Correlation", 0.0);
            problem = first_problem({check_size("N", n, 4.0),
                                     std::abs(rho) < 1.0 ? "" : "Correlation must be between -1 and 1",
                                     std::abs(h0) < 1.0 ? "" : "NullValue must be between -1 and 1 for a correlation"});
            if (!problem.empty()) return invalid(problem);
            r.label = "One-Sample Correlation (Fisher z)";
            r.stat_name = "z";
            r.est = rho;
            const double root = std::sqrt(n - 3.0);
            if (h0 == 0.0) {
                r.label = "One-Sample Correlation (t-test)";
                r.stat_name = "t";
                r.df = n - 2.0;
                r.df_text = fmt_num(r.df);
                r.stat = rho * std::sqrt(r.df / (1.0 - rho * rho));
                r.p = p_from_t(r.stat, r.df, tail);
            } else {
                r.stat = (std::atanh(rho) - std::atanh(h0)) * root;
                r.p = p_from_z(r.stat, tail);
            }
            r.ci_lo = std::tanh(std::atanh(rho) - zc / root);
            r.ci_hi = std::tanh(std::atanh(rho) + zc / root);
            curve.parameter = "Correlation";
            curve.note = "Fisher z approximation";
            curve.value = [=](double u) { return std::tanh(std::atanh(h0) + u / root); };
            curve.power = [=](double x) { return z_test_power((std::atanh(x) - std::atanh(h0)) * root, 1.0, 1.0, alpha, tail); };
        }

        auto out = render_summary_test(req, "HYPTEST1", "Sample", r, h0, conf_pct, tail);
        out.scalars["n"] = n;
        add_power_curve(out, req, curve, h0, conf_pct);
        return out;
    }
};

// -----------------------------------------------------------------------------
// 11. HYPTEST2 — Hypothesis Tests (Two Samples, Summary Statistics)
// -----------------------------------------------------------------------------
class HypTest2Procedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "HYPTEST2",
            "Hypothesis Tests (Two Samples)",
            "Compare/Hypothesis Tests/Two Samples",
            "Compare",
            "Two-sample hypothesis tests from summary statistics: means (pooled t, Welch t, z), "
            "variances (F-test), proportions (z-test), Poisson rates, and correlations.",
            "Hypothesis Tests (Two Samples).md",
            {"hypothesis test", "two sample", "summary", "t-test", "z-test", "f-test", "proportion", "rate"},
            {"HYPOTHESIS_TEST_2"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"NullValue", "Null Difference / Ratio", InputKind::ScalarNumber, false, "H0 value (0 for a difference, 1 for a variance ratio if empty)", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"TestType", "Parameter / Test Type", OptionKind::Enum, "mean_t_pooled", 0.0, 0.0, false,
             {"mean_t_pooled", "mean_t_welch", "mean_z", "variance_f", "proportion", "rate", "correlation"},
             "Type of two-sample test"},
            {"Correlation1", "Correlation 1", OptionKind::Double, 0.0, -1.0, 1.0, true, {}, "Sample 1 correlation coefficient"},
            {"Correlation2", "Correlation 2", OptionKind::Double, 0.0, -1.0, 1.0, true, {}, "Sample 2 correlation coefficient"},
            {"Mean1", "Mean 1", OptionKind::Double, 0.0, 0.0, 0.0, false, {}, "Sample 1 mean"},
            {"Mean2", "Mean 2", OptionKind::Double, 0.0, 0.0, 0.0, false, {}, "Sample 2 mean"},
            {"StdDev1", "Std. Dev. 1", OptionKind::Double, 1.0, 0.0, 1e300, true, {}, "Sample 1 std dev"},
            {"StdDev2", "Std. Dev. 2", OptionKind::Double, 1.0, 0.0, 1e300, true, {}, "Sample 2 std dev"},
            {"N1", "Sample Size 1", OptionKind::Double, 30.0, 1.0, 1e9, true, {}, "Sample 1 size / exposure"},
            {"N2", "Sample Size 2", OptionKind::Double, 30.0, 1.0, 1e9, true, {}, "Sample 2 size / exposure"},
            {"Events1", "Events 1", OptionKind::Double, 10.0, 0.0, 1e9, true, {}, "Sample 1 event count"},
            {"Events2", "Events 2", OptionKind::Double, 15.0, 0.0, 1e9, true, {}, "Sample 2 event count"},
            {"NullValue", "Null Value (H0)", OptionKind::Double, nullptr, 0.0, 0.0, false, {}, "Hypothesized difference (0 if not set) or variance ratio (1 if not set)"},
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.99, true, {}, "Confidence level"},
            assumed_sigma_option(),
            {"Alternative", "Alternative Hypothesis", OptionKind::Enum, "two-sided", 0.0, 0.0, false,
             {"two-sided", "greater", "less"}, "Direction of alternative"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"results", "Two-Sample Hypothesis Test Results", OutputKind::Table, true, {}},
            {"summary_plot", "Estimate & Confidence Interval", OutputKind::Plot, true, {}},
            {"power_curve", "Power Curve", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        (void)databook;
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        const auto type_res = choice_option(req, "TestType", "mean_t_pooled",
                                            {"mean_t_pooled", "mean_t_welch", "mean_z", "variance_f", "proportion", "rate", "correlation"});
        if (!type_res) return type_res.error();
        const std::string ttype = *type_res;
        const auto tail_res = tail_option(req);
        if (!tail_res) return tail_res.error();
        const Tail tail = *tail_res;
        const double conf_pct = get_confidence_pct(req);
        const double alpha = 1.0 - conf_pct / 100.0;
        const double zc = st::math::normal_quantile(1.0 - alpha * 0.5);
        auto invalid = [](const std::string& msg) { return st::core::make_error(st::core::ErrorCode::InvalidArgument, msg); };
        double h0 = get_opt_double_or_input(req, "NullValue", 0.0);
        const double m1 = req.option_double("Mean1", 0.0);
        const double m2 = req.option_double("Mean2", 0.0);
        const double s1 = req.option_double("StdDev1", 1.0);
        const double s2 = req.option_double("StdDev2", 1.0);
        const double n1 = req.option_double("N1", 30.0);
        const double n2 = req.option_double("N2", 30.0);
        const double e1 = req.option_double("Events1", 10.0);
        const double e2 = req.option_double("Events2", 15.0);

        const double assumed = option_given(req, "AssumedSigma") ? req.option_double("AssumedSigma", 0.0) : kNaN;
        if (assumed <= 0.0) return invalid("AssumedSigma must be more than 0");

        SummaryTest r;
        PowerCurve curve;
        std::string problem;
        if (ttype == "mean_t_pooled" || ttype == "mean_t_welch" || ttype == "mean_z") {
            const double least = (ttype == "mean_z") ? 1.0 : 2.0;
            problem = first_problem({check_size("N1", n1, least), check_size("N2", n2, least),
                                     check_sd("StdDev1", s1), check_sd("StdDev2", s2)});
            if (!problem.empty()) return invalid(problem);
            r.est = m1 - m2;
            const double v1 = s1 * s1 / n1;
            const double v2 = s2 * s2 / n2;
            r.se = std::sqrt(v1 + v2);
            r.stat_name = "t";
            if (ttype == "mean_t_pooled") {
                r.label = "Two-Sample Means (Pooled t)";
                r.df = n1 + n2 - 2.0;
                const double sp2 = ((n1 - 1.0) * s1 * s1 + (n2 - 1.0) * s2 * s2) / r.df;
                r.se = std::sqrt(sp2 * (1.0 / n1 + 1.0 / n2));
            } else if (ttype == "mean_t_welch") {
                r.label = "Two-Sample Means (Welch t)";
                const double denom = v1 * v1 / (n1 - 1.0) + v2 * v2 / (n2 - 1.0);
                r.df = (denom > 0.0) ? (v1 + v2) * (v1 + v2) / denom : n1 + n2 - 2.0;
            } else {
                r.label = "Two-Sample Means (z-test)";
                r.stat_name = "z";
            }
            r.stat = t_ratio(r.est - h0, r.se, std::max({std::abs(m1), std::abs(m2), std::abs(h0)}));
            double crit = zc;
            if (ttype == "mean_z") {
                r.p = p_from_z(r.stat, tail);
            } else {
                r.df_text = fmt_num(r.df);
                r.p = p_from_t(r.stat, r.df, tail);
                crit = st::math::t_quantile(1.0 - alpha * 0.5, r.df);
            }
            r.ci_lo = r.est - crit * r.se;
            r.ci_hi = r.est + crit * r.se;
            curve.parameter = "Difference Between Means";
            curve.sigma = assumed;
            double se = r.se;
            double df = r.df;
            if (!std::isnan(assumed)) {
                const double a = 1.0 / n1, c = 1.0 / n2;
                se = assumed * std::sqrt(a + c);
                if (ttype == "mean_t_welch") df = (a + c) * (a + c) / (a * a / (n1 - 1.0) + c * c / (n2 - 1.0));
            }
            const bool is_z = ttype == "mean_z";
            curve.value = [=](double u) { return h0 + u * se; };
            if (se > 0.0) {
                curve.power = [=](double x) {
                    const double shift = (x - h0) / se;
                    return is_z ? z_test_power(shift, 1.0, 1.0, alpha, tail) : t_test_power(shift, df, alpha, tail);
                };
            } else {
                curve.note = "No power curve: the standard deviations are 0. Set AssumedSigma to draw one.";
            }
        } else if (ttype == "variance_f") {
            if (h0 == 0.0) h0 = 1.0;  // unset: the usual null hypothesis is equal variances
            problem = first_problem({check_size("N1", n1, 2.0), check_size("N2", n2, 2.0), check_sd("StdDev1", s1),
                                     s2 > 0.0 ? "" : "StdDev2 must be more than 0",
                                     h0 > 0.0 ? "" : "NullValue is a variance ratio and must be more than 0"});
            if (!problem.empty()) return invalid(problem);
            r.label = "Two-Sample Variances (F-test)";
            r.stat_name = "F";
            const double df1 = n1 - 1.0;
            const double df2 = n2 - 1.0;
            r.df = df1;
            r.df_text = fmt_num(df1) + ", " + fmt_num(df2);
            r.est = (s1 * s1) / (s2 * s2);
            r.stat = r.est / h0;
            r.p = p_from_f(r.stat, df1, df2, tail);
            r.ci_lo = r.est / st::math::f_quantile(1.0 - alpha * 0.5, df1, df2);
            r.ci_hi = r.est / st::math::f_quantile(alpha * 0.5, df1, df2);
            curve.parameter = "Ratio of Variances";
            const double log_se = std::sqrt(2.0 / df1 + 2.0 / df2);
            curve.value = [=](double u) { return h0 * std::exp(u * log_se); };
            curve.power = [=](double x) { return f_test_power(x / h0, df1, df2, alpha, tail); };
        } else if (ttype == "proportion") {
            problem = first_problem({check_events("Events1", e1, "N1", n1), check_events("Events2", e2, "N2", n2),
                                     std::abs(h0) < 1.0 ? "" : "NullValue must be between -1 and 1 for a difference of proportions"});
            if (!problem.empty()) return invalid(problem);
            r.label = "Two-Sample Proportions (z-test)";
            r.stat_name = "z";
            const double p1 = e1 / n1;
            const double p2 = e2 / n2;
            const double pp = (e1 + e2) / (n1 + n2);
            r.est = p1 - p2;
            r.se = std::sqrt(p1 * (1.0 - p1) / n1 + p2 * (1.0 - p2) / n2);
            r.stat = t_ratio(r.est - h0, h0 == 0.0 ? std::sqrt(pp * (1.0 - pp) * (1.0 / n1 + 1.0 / n2)) : r.se, 1.0);
            r.p = p_from_z(r.stat, tail);
            r.ci_lo = r.est - zc * r.se;
            r.ci_hi = r.est + zc * r.se;
            curve.parameter = "Difference Between Proportions";
            curve.note = "average proportion fixed at the pooled estimate";
            // The true values are pooled + x w2 and pooled - x w1, so their weighted average stays the same.
            const double w1 = n1 / (n1 + n2), w2 = n2 / (n1 + n2);
            auto se_at = [=](double x) {
                const double a = pp + x * w2, c = pp - x * w1;
                return std::sqrt(std::max(a * (1.0 - a), 0.0) / n1 + std::max(c * (1.0 - c), 0.0) / n2);
            };
            const double se0 = (h0 == 0.0) ? std::sqrt((pp * (1.0 - pp)) * (1.0 / n1 + 1.0 / n2)) : 0.0;
            curve.least = -std::min(pp / w2, (1.0 - pp) / w1);
            curve.most = std::min((1.0 - pp) / w2, pp / w1);
            curve.value = [=](double u) { return h0 + u * std::sqrt((pp * (1.0 - pp)) * (1.0 / n1 + 1.0 / n2)); };
            if ((pp * (1.0 - pp)) > 0.0) {
                curve.power = [=](double x) {
                    const double se1 = std::max(se_at(x), 1e-12);
                    return z_test_power(x - h0, h0 == 0.0 ? se0 : se1, se1, alpha, tail);
                };
            } else {
                curve.note.clear();
            }
        } else if (ttype == "rate") {
            problem = first_problem({n1 > 0.0 && n2 > 0.0 ? "" : "N1 and N2 (exposure) must be positive",
                                     is_whole(e1) && is_whole(e2) ? "" : "Events1 and Events2 must be whole numbers"});
            if (!problem.empty()) return invalid(problem);
            r.label = "Two-Sample Poisson Rates (z-test)";
            r.stat_name = "z";
            const double r1 = e1 / n1;
            const double r2 = e2 / n2;
            const double rp = (e1 + e2) / (n1 + n2);
            r.est = r1 - r2;
            r.se = std::sqrt(r1 / n1 + r2 / n2);
            r.stat = t_ratio(r.est - h0, h0 == 0.0 ? std::sqrt(rp * (1.0 / n1 + 1.0 / n2)) : r.se,
                             std::max({r1, r2, std::abs(h0)}));
            r.p = p_from_z(r.stat, tail);
            r.ci_lo = r.est - zc * r.se;
            r.ci_hi = r.est + zc * r.se;
            curve.parameter = "Difference Between Rates";
            curve.note = "average rate fixed at the pooled estimate";
            // The true values are pooled + x w2 and pooled - x w1, so their weighted average stays the same.
            const double w1 = n1 / (n1 + n2), w2 = n2 / (n1 + n2);
            auto se_at = [=](double x) {
                const double a = rp + x * w2, c = rp - x * w1;
                return std::sqrt(std::max(a, 0.0) / n1 + std::max(c, 0.0) / n2);
            };
            const double se0 = (h0 == 0.0) ? std::sqrt(rp * (1.0 / n1 + 1.0 / n2)) : 0.0;
            curve.least = -rp / w2;
            curve.most = rp / w1;
            curve.value = [=](double u) { return h0 + u * std::sqrt(rp * (1.0 / n1 + 1.0 / n2)); };
            if (rp > 0.0) {
                curve.power = [=](double x) {
                    const double se1 = std::max(se_at(x), 1e-12);
                    return z_test_power(x - h0, h0 == 0.0 ? se0 : se1, se1, alpha, tail);
                };
            } else {
                curve.note.clear();
            }
        } else {
            const double c1 = req.option_double("Correlation1", 0.0);
            const double c2 = req.option_double("Correlation2", 0.0);
            problem = first_problem({check_size("N1", n1, 4.0), check_size("N2", n2, 4.0),
                                     std::abs(c1) < 1.0 && std::abs(c2) < 1.0 ? "" : "Correlations must be between -1 and 1",
                                     h0 == 0.0 ? "" : "Two correlations are tested for equality; leave NullValue at 0"});
            if (!problem.empty()) return invalid(problem);
            r.label = "Two-Sample Correlations (Fisher z)";
            r.stat_name = "z";
            r.est = c1 - c2;
            r.stat = (std::atanh(c1) - std::atanh(c2)) / std::sqrt(1.0 / (n1 - 3.0) + 1.0 / (n2 - 3.0));
            r.p = p_from_z(r.stat, tail);
        }
        auto out = render_summary_test(req, "HYPTEST2", "Sample 1 vs 2", r, h0, conf_pct, tail);
        add_power_curve(out, req, curve, h0, conf_pct);
        return out;
    }
};

// -----------------------------------------------------------------------------
// 12. COMPAREPROPORTIONS — Comparison of Proportions (k samples)
// -----------------------------------------------------------------------------
class CompareProportionsProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "COMPAREPROPORTIONS",
            "Comparison of Proportions",
            "Compare/Multiple Samples/Comparison of Proportions",
            "Compare",
            "Compares k independent binomial proportions via Pearson chi-squared test, "
            "likelihood-ratio G-test, Wilson CIs, and Marascuilo pairwise comparisons.",
            "Comparison of Proportions.md",
            {"proportions", "chi-squared", "marascuilo", "binomial", "multiple samples"},
            {"COMPARE_PROPORTIONS"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Events", "Successes / Events", InputKind::NumericColumn, true, "Column of success counts"},
            {"Trials", "Sample Sizes / Trials", InputKind::NumericColumn, true, "Column of total trial counts"},
            {"Labels", "Group Labels", InputKind::AnyColumn, false, "Optional sample labels column"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.99, true, {}, "Confidence level"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Sample Proportions & CIs", OutputKind::Table, true, {}},
            {"chi2_test", "Homogeneity Tests", OutputKind::Table, true, {}},
            {"pairwise", "Marascuilo Pairwise Comparisons", OutputKind::Table, true, {}},
            {"bar_plot", "Proportions Bar Plot", OutputKind::Plot, true, {}},
            {"anom", "Analysis of Means Table", OutputKind::Table, true, {}},
            {"anom_plot", "Analysis of Means (ANOM)", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        const auto* ecol = databook.resolve_column(req.input_str("Events", req.input_str("Successes")));
        const auto* tcol = databook.resolve_column(req.input_str("Trials", req.input_str("N")));
        const std::string lname = req.input_str("Labels", req.input_str("Group"));
        const auto* lcol = lname.empty() ? nullptr : databook.resolve_column(lname);
        if (!ecol || !tcol) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "COMPAREPROPORTIONS requires Events and Trials columns");
        }

        std::vector<double> ev, tr, phat;
        std::vector<std::size_t> bad_rows;
        std::vector<std::string> labels;
        const std::size_t m = std::min(ecol->size(), tcol->size());
        double tot_e = 0.0, tot_t = 0.0;
        for (std::size_t i = 0; i < m; ++i) {
            if (req.is_row_excluded(i)) continue;
            const double e = ecol->as_double(i);
            const double n = tcol->as_double(i);
            if (!st::core::is_finite_data(e) || !st::core::is_finite_data(n)) continue;
            if (n <= 0.0 || e < 0.0 || e > n) {
                bad_rows.push_back(i);
                continue;
            }
            ev.push_back(e);
            tr.push_back(n);
            phat.push_back(e / n);
            labels.push_back(lcol && !lcol->is_missing(i) ? format_factor_value(*lcol, i) : ("Sample " + std::to_string(ev.size())));
            tot_e += e;
            tot_t += n;
        }
        const std::size_t k = ev.size();
        if (k < 2 || tot_t <= 0.0) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "At least 2 valid samples required");
        }

        const double conf_pct = get_confidence_pct(req);
        const double alpha = 1.0 - conf_pct / 100.0;
        const double zc = st::math::normal_quantile(1.0 - alpha * 0.5);
        const double pbar = tot_e / tot_t;
        const double df = static_cast<double>(k - 1);

        double chi2 = 0.0;
        double g_stat = 0.0;
        for (std::size_t i = 0; i < k; ++i) {
            const double e1 = tr[i] * pbar;
            const double e0 = tr[i] * (1.0 - pbar);
            const double o1 = ev[i];
            const double o0 = tr[i] - ev[i];
            if (e1 > 0.0) {
                chi2 += (o1 - e1) * (o1 - e1) / e1;
                if (o1 > 0.0) g_stat += 2.0 * o1 * std::log(o1 / e1);
            }
            if (e0 > 0.0) {
                chi2 += (o0 - e0) * (o0 - e0) / e0;
                if (o0 > 0.0) g_stat += 2.0 * o0 * std::log(o0 / e0);
            }
        }
        if (pbar <= 0.0 || pbar >= 1.0) chi2 = g_stat = kNaN;  // every sample has the same extreme value
        const double p_chi2 = chi2_upper(chi2, df);
        const double p_g = chi2_upper(g_stat, df);

        ProcedureOutput out;
        out.procedure_id = "COMPAREPROPORTIONS";
        out.title = "Comparison of Proportions";
        warn_bad_rows(out, bad_rows, "events must be between 0 and the number of trials.");
        if (std::isnan(chi2)) out.warnings.push_back(not_computable_note());

        std::vector<double> ci_lo(k), ci_hi(k);
        if (req.output_enabled("summary") || req.output_enabled("bar_plot")) {
            TableOutput t;
            t.key = "summary";
            t.title = "Sample Proportions & " + fmt_num(conf_pct, 4) + "% Wilson CIs";
            t.headers = {"Sample", "Events", "Trials", "Proportion", "Lower Limit", "Upper Limit"};
            for (std::size_t i = 0; i < k; ++i) {
                const double z2 = zc * zc;
                const double denom = 1.0 + z2 / tr[i];
                const double ctr = (phat[i] + z2 / (2.0 * tr[i])) / denom;
                const double half = (zc * std::sqrt(phat[i] * (1.0 - phat[i]) / tr[i] + z2 / (4.0 * tr[i] * tr[i]))) / denom;
                ci_lo[i] = std::clamp(ctr - half, 0.0, 1.0);
                ci_hi[i] = std::clamp(ctr + half, 0.0, 1.0);
                t.rows.push_back({
                    cell_str(labels[i]), cell_num(ev[i]), cell_num(tr[i]),
                    cell_num(phat[i]), cell_num(ci_lo[i]), cell_num(ci_hi[i])
                });
            }
            t.rows.push_back({cell_str("Pooled"), cell_num(tot_e), cell_num(tot_t),
                              cell_num(pbar), cell_blank(), cell_blank()});
            if (req.output_enabled("summary")) out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("chi2_test")) {
            TableOutput t;
            t.key = "chi2_test";
            t.title = "Tests of Homogeneity";
            t.headers = {"Test", "Statistic", "DF", "P-Value"};
            t.rows = {
                {cell_str("Pearson Chi-Squared"), cell_num(chi2), cell_num(df), cell_num(p_chi2)},
                {cell_str("Likelihood Ratio (G)"), cell_num(g_stat), cell_num(df), cell_num(p_g)}
            };
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("pairwise")) {
            const double chi2_crit = std::sqrt(st::math::chi2_quantile(1.0 - alpha, df));
            TableOutput t;
            t.key = "pairwise";
            t.title = "Marascuilo Pairwise Comparisons";
            t.headers = {"Contrast", "|p_i - p_j|", "Critical Value", "Significant"};
            for (std::size_t i = 0; i < k; ++i) {
                for (std::size_t j = i + 1; j < k; ++j) {
                    const double d = std::abs(phat[i] - phat[j]);
                    const double crit = chi2_crit * std::sqrt(
                        phat[i] * (1.0 - phat[i]) / tr[i] + phat[j] * (1.0 - phat[j]) / tr[j]);
                    t.rows.push_back({
                        cell_str(labels[i] + " - " + labels[j]),
                        cell_num(d), cell_num(crit), cell_str(d > crit ? "*" : "")
                    });
                }
            }
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("bar_plot")) {
            PlotSpec bp;
            bp.key = "bar_plot";
            bp.title = "Sample Proportions with " + fmt_num(conf_pct, 4) + "% CIs";
            bp.kind = PlotKind::Bar;
            bp.x_label = "Sample";
            bp.y_label = "Proportion";
            PlotSeries s;
            s.name = "Proportion";
            s.kind = PlotKind::Bar;
            s.color = "#2563EB";
            for (std::size_t i = 0; i < k; ++i) {
                s.x.push_back(static_cast<double>(i + 1));
                s.y.push_back(phat[i]);
                s.lower.push_back(ci_lo[i]);
                s.upper.push_back(ci_hi[i]);
                s.labels.push_back(labels[i]);
            }
            bp.series.push_back(std::move(s));
            bp.ref_lines.push_back({true, pbar, "Pooled", "#DC2626", "dash"});
            out.plots.push_back(std::move(bp));
        }

        out.scalars = {
            {"k", static_cast<double>(k)}, {"pooled_p", pbar},
            {"chi2", chi2}, {"df", df}, {"p_value", p_chi2},
            {"g_stat", g_stat}, {"p_g", p_g}
        };
        std::vector<double> half(k);
        for (std::size_t i = 0; i < k; ++i) {
            half[i] = anom_critical(1.0 - alpha, k, kInf) *
                      std::sqrt(std::max(0.0, pbar * (1.0 - pbar) * (1.0 / tr[i] - 1.0 / tot_t)));
        }
        add_anom(out, req.output_enabled("anom"), req.output_enabled("anom_plot"), "Proportion", conf_pct, pbar,
                 labels, tr, phat, half, 0.0, 1.0);

        out.analysis_summary =
            "Comparison of " + std::to_string(k) + " Proportions: pooled p = " +
            fmt_num(pbar, 4) + ", Chi-Squared = " + fmt_num(chi2, 4) +
            " (df = " + fmt_num(df, 4) + ", p = " + fmt_pval(p_chi2) + ").";
        return out;
    }
};

// -----------------------------------------------------------------------------
// 13. COMPARERATES — Comparison of Poisson Rates (k samples)
// -----------------------------------------------------------------------------
class CompareRatesProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "COMPARERATES",
            "Comparison of Rates",
            "Compare/Multiple Samples/Comparison of Rates",
            "Compare",
            "Compares k independent Poisson rates via Pearson chi-squared homogeneity test, "
            "exact chi-squared rate CIs, and pairwise rate ratios.",
            "Comparison of Rates.md",
            {"rates", "poisson", "chi-squared", "rate ratio", "incidence"},
            {"COMPARE_RATES"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Events", "Event Counts", InputKind::NumericColumn, true, "Column of observed event counts"},
            {"Exposure", "Exposure / Sample Size", InputKind::NumericColumn, true, "Column of exposure times/areas/units"},
            {"Labels", "Group Labels", InputKind::AnyColumn, false, "Optional sample labels column"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.99, true, {}, "Confidence level"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Sample Rates & Exact CIs", OutputKind::Table, true, {}},
            {"chi2_test", "Homogeneity Tests", OutputKind::Table, true, {}},
            {"pairwise", "Pairwise Rate Ratios", OutputKind::Table, true, {}},
            {"bar_plot", "Rates Bar Plot", OutputKind::Plot, true, {}},
            {"anom", "Analysis of Means Table", OutputKind::Table, true, {}},
            {"anom_plot", "Analysis of Means (ANOM)", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        const auto* ecol = databook.resolve_column(req.input_str("Events", req.input_str("Counts")));
        const auto* tcol = databook.resolve_column(req.input_str("Exposure", req.input_str("Time")));
        const std::string lname = req.input_str("Labels", req.input_str("Group"));
        const auto* lcol = lname.empty() ? nullptr : databook.resolve_column(lname);
        if (!ecol || !tcol) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "COMPARERATES requires Events and Exposure columns");
        }

        std::vector<double> ev, ex, rate;
        std::vector<std::size_t> bad_rows;
        std::vector<std::string> labels;
        const std::size_t m = std::min(ecol->size(), tcol->size());
        double tot_e = 0.0, tot_x = 0.0;
        for (std::size_t i = 0; i < m; ++i) {
            if (req.is_row_excluded(i)) continue;
            const double e = ecol->as_double(i);
            const double x = tcol->as_double(i);
            if (!st::core::is_finite_data(e) || !st::core::is_finite_data(x)) continue;
            if (x <= 0.0 || e < 0.0) {
                bad_rows.push_back(i);
                continue;
            }
            ev.push_back(e);
            ex.push_back(x);
            rate.push_back(e / x);
            labels.push_back(lcol && !lcol->is_missing(i) ? format_factor_value(*lcol, i) : ("Sample " + std::to_string(ev.size())));
            tot_e += e;
            tot_x += x;
        }
        const std::size_t k = ev.size();
        if (k < 2 || tot_x <= 0.0) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "At least 2 valid samples required");
        }

        const double conf_pct = get_confidence_pct(req);
        const double alpha = 1.0 - conf_pct / 100.0;
        const double zc = st::math::normal_quantile(1.0 - alpha * 0.5);
        const double rbar = tot_e / tot_x;
        const double df = static_cast<double>(k - 1);

        double chi2 = 0.0, g_stat = 0.0;
        for (std::size_t i = 0; i < k; ++i) {
            const double exp_i = ex[i] * rbar;
            if (exp_i > 0.0) {
                chi2 += (ev[i] - exp_i) * (ev[i] - exp_i) / exp_i;
                if (ev[i] > 0.0) g_stat += 2.0 * ev[i] * std::log(ev[i] / exp_i);
            }
        }
        if (rbar <= 0.0) chi2 = g_stat = kNaN;  // every sample has the same extreme value
        const double p_chi2 = chi2_upper(chi2, df);
        const double p_g = chi2_upper(g_stat, df);

        ProcedureOutput out;
        out.procedure_id = "COMPARERATES";
        out.title = "Comparison of Poisson Rates";
        warn_bad_rows(out, bad_rows, "events must not be negative and exposure must be positive.");
        if (std::isnan(chi2)) out.warnings.push_back(not_computable_note());

        std::vector<double> ci_lo(k), ci_hi(k);
        if (req.output_enabled("summary") || req.output_enabled("bar_plot")) {
            TableOutput t;
            t.key = "summary";
            t.title = "Sample Rates & Exact " + fmt_num(conf_pct, 4) + "% CIs";
            t.headers = {"Sample", "Events", "Exposure", "Rate", "Lower Limit", "Upper Limit"};
            for (std::size_t i = 0; i < k; ++i) {
                ci_lo[i] = (ev[i] <= 0.0) ? 0.0 : st::math::chi2_quantile(alpha * 0.5, 2.0 * ev[i]) / (2.0 * ex[i]);
                ci_hi[i] = st::math::chi2_quantile(1.0 - alpha * 0.5, 2.0 * (ev[i] + 1.0)) / (2.0 * ex[i]);
                t.rows.push_back({
                    cell_str(labels[i]), cell_num(ev[i]), cell_num(ex[i]),
                    cell_num(rate[i]), cell_num(ci_lo[i]), cell_num(ci_hi[i])
                });
            }
            t.rows.push_back({cell_str("Pooled"), cell_num(tot_e), cell_num(tot_x),
                              cell_num(rbar), cell_blank(), cell_blank()});
            if (req.output_enabled("summary")) out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("chi2_test")) {
            TableOutput t;
            t.key = "chi2_test";
            t.title = "Tests of Homogeneity";
            t.headers = {"Test", "Statistic", "DF", "P-Value"};
            t.rows = {
                {cell_str("Pearson Chi-Squared"), cell_num(chi2), cell_num(df), cell_num(p_chi2)},
                {cell_str("Likelihood Ratio (G)"), cell_num(g_stat), cell_num(df), cell_num(p_g)}
            };
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("pairwise")) {
            TableOutput t;
            t.key = "pairwise";
            t.title = "Pairwise Rate Ratios (Asymptotic Log CI)";
            t.headers = {"Ratio", "Estimate", "Lower Limit", "Upper Limit", "Significant"};
            bool has_zero = false;
            for (std::size_t i = 0; i < k; ++i) {
                for (std::size_t j = i + 1; j < k; ++j) {
                    const std::string contrast = labels[i] + " / " + labels[j];
                    if (ev[i] <= 0.0 && ev[j] <= 0.0) {
                        t.rows.push_back({cell_str(contrast), cell_blank(), cell_blank(), cell_blank(), cell_str("")});
                        has_zero = true;
                    } else if (ev[i] <= 0.0 || ev[j] <= 0.0) {
                        // Given the total, events i are binomial; its exact limits convert to a rate ratio.
                        const auto [p_lo, p_hi] = binomial_limits(ev[i], ev[i] + ev[j], alpha);
                        const double scale = ex[j] / ex[i];
                        const double lo = scale * p_lo / (1.0 - p_lo);
                        const double hi = (p_hi < 1.0) ? scale * p_hi / (1.0 - p_hi) : kInf;
                        t.rows.push_back({cell_str(contrast), cell_num(ev[j] > 0.0 ? 0.0 : kInf), cell_num(lo), cell_num(hi),
                                          cell_str(lo > 1.0 || hi < 1.0 ? "*" : "")});
                        has_zero = true;
                    } else {
                        const double rr = rate[i] / rate[j];
                        const double se_log = std::sqrt(1.0 / ev[i] + 1.0 / ev[j]);
                        const double lo = std::exp(std::log(rr) - zc * se_log);
                        const double hi = std::exp(std::log(rr) + zc * se_log);
                        const bool sig = (lo > 1.0 || hi < 1.0);
                        t.rows.push_back({
                            cell_str(contrast),
                            cell_num(rr), cell_num(lo), cell_num(hi), cell_str(sig ? "*" : "")
                        });
                    }
                }
            }
            if (has_zero) t.footnotes.push_back("Pairs with a zero count use exact limits; the ratio of two zero counts is undefined.");
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("bar_plot")) {
            PlotSpec bp;
            bp.key = "bar_plot";
            bp.title = "Sample Rates with " + fmt_num(conf_pct, 4) + "% Exact CIs";
            bp.kind = PlotKind::Bar;
            bp.x_label = "Sample";
            bp.y_label = "Rate";
            PlotSeries s;
            s.name = "Rate";
            s.kind = PlotKind::Bar;
            s.color = "#2563EB";
            for (std::size_t i = 0; i < k; ++i) {
                s.x.push_back(static_cast<double>(i + 1));
                s.y.push_back(rate[i]);
                s.lower.push_back(ci_lo[i]);
                s.upper.push_back(ci_hi[i]);
                s.labels.push_back(labels[i]);
            }
            bp.series.push_back(std::move(s));
            bp.ref_lines.push_back({true, rbar, "Pooled", "#DC2626", "dash"});
            out.plots.push_back(std::move(bp));
        }

        out.scalars = {
            {"k", static_cast<double>(k)}, {"pooled_rate", rbar},
            {"chi2", chi2}, {"df", df}, {"p_value", p_chi2},
            {"g_stat", g_stat}, {"p_g", p_g}
        };
        std::vector<double> half(k);
        for (std::size_t i = 0; i < k; ++i) {
            half[i] = anom_critical(1.0 - alpha, k, kInf) *
                      std::sqrt(std::max(0.0, rbar * (1.0 / ex[i] - 1.0 / tot_x)));
        }
        add_anom(out, req.output_enabled("anom"), req.output_enabled("anom_plot"), "Rate", conf_pct, rbar,
                 labels, ex, rate, half, 0.0, kInf);

        out.analysis_summary =
            "Comparison of " + std::to_string(k) + " Poisson Rates: pooled rate = " +
            fmt_num(rbar, 4) + ", Chi-Squared = " + fmt_num(chi2, 4) +
            " (df = " + fmt_num(df, 4) + ", p = " + fmt_pval(p_chi2) + ").";
        return out;
    }
};

}  // namespace

void register_compare_hyptest(ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<HypTest1Procedure>());
    registry.register_procedure(std::make_shared<HypTest2Procedure>());
    registry.register_procedure(std::make_shared<CompareProportionsProcedure>());
    registry.register_procedure(std::make_shared<CompareRatesProcedure>());
}

}  // namespace st::proc::detail
