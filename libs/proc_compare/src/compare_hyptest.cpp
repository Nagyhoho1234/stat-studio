// =============================================================================
//  compare_hyptest.cpp — HYPTEST1, HYPTEST2, COMPAREPROPORTIONS, COMPARERATES
// =============================================================================

#include "compare_common.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace st::proc::cmp_detail {
namespace {

using namespace st::engine;

double tail_p_normal(double z, const std::string& alt) {
    const double cdf = st::math::normal_cdf(z);
    if (alt == "greater") return 1.0 - cdf;
    if (alt == "less") return cdf;
    return 2.0 * std::min(cdf, 1.0 - cdf);
}

double tail_p_t(double t, double df, const std::string& alt) {
    const double cdf = st::math::t_cdf(t, df);
    if (alt == "greater") return 1.0 - cdf;
    if (alt == "less") return cdf;
    return 2.0 * std::min(cdf, 1.0 - cdf);
}

double tail_p_chi2(double stat, double df, const std::string& alt) {
    const double cdf = st::math::chi2_cdf(stat, df);
    if (alt == "greater") return 1.0 - cdf;
    if (alt == "less") return cdf;
    return std::clamp(2.0 * std::min(cdf, 1.0 - cdf), 0.0, 1.0);
}

double tail_p_f(double stat, double df1, double df2, const std::string& alt) {
    const double cdf = st::math::f_cdf(stat, df1, df2);
    if (alt == "greater") return 1.0 - cdf;
    if (alt == "less") return cdf;
    return std::clamp(2.0 * std::min(cdf, 1.0 - cdf), 0.0, 1.0);
}

double tail_p_poisson_exact(double k, double lambda0, const std::string& alt) {
    if (lambda0 <= 0.0) return 1.0;
    const double p_le = st::math::poisson_cdf(k, lambda0);
    const double p_ge = (k <= 0.0) ? 1.0 : (1.0 - st::math::poisson_cdf(k - 1.0, lambda0));
    if (alt == "greater") return std::clamp(p_ge, 0.0, 1.0);
    if (alt == "less") return std::clamp(p_le, 0.0, 1.0);
    return std::clamp(2.0 * std::min(p_le, p_ge), 0.0, 1.0);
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
            "for mean (t or z), variance/std dev (chi-squared), proportion (z), or Poisson rate.",
            "Hypothesis Tests (One Sample).md",
            {"hypothesis test", "one sample", "z-test", "t-test", "chi-squared", "proportion", "poisson rate"},
            {"HYPOTHESIS_TEST_1"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"NullValue", "Null Hypothesis Value", InputKind::ScalarNumber, false, "H0 parameter value", "0"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"TestType", "Parameter / Test Type", OptionKind::Enum, "mean_t", 0.0, 0.0, false,
             {"mean_t", "mean_z", "variance", "stddev", "proportion", "rate"},
             "Type of one-sample test"},
            {"SampleMean", "Sample Mean", OptionKind::Double, 0.0, 0.0, 0.0, false, {}, "Observed sample mean"},
            {"StdDev", "Sample / Known Std. Dev.", OptionKind::Double, 1.0, 0.0, 0.0, false, {}, "Sample or known standard deviation"},
            {"N", "Sample Size (n)", OptionKind::Double, 30.0, 1.0, 1e9, true, {}, "Number of observations / trials / exposure"},
            {"Events", "Events / Successes", OptionKind::Double, 15.0, 0.0, 1e9, true, {}, "Observed count for proportion or rate test"},
            {"NullValue", "Null Hypothesis Value (H0)", OptionKind::Double, 0.0, 0.0, 0.0, false, {}, "Hypothesized parameter value"},
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.99, true, {}, "Confidence level"},
            {"Alternative", "Alternative Hypothesis", OptionKind::Enum, "two-sided", 0.0, 0.0, false,
             {"two-sided", "greater", "less"}, "Direction of alternative"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"results", "Hypothesis Test Results", OutputKind::Table, true, {}},
            {"summary_plot", "Distribution & Test Statistic", OutputKind::Plot, true, {}}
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
        const std::string ttype = req.option_str("TestType", "mean_t");
        const double conf_pct = get_confidence_pct(req);
        const double alpha = 1.0 - conf_pct / 100.0;
        const std::string alt = req.option_str("Alternative", "two-sided");
        const double h0 = get_opt_double_or_input(req, "NullValue", 0.0);
        const double n = req.option_double("N", 30.0);
        const double xbar = req.option_double("SampleMean", 0.0);
        const double s = req.option_double("StdDev", 1.0);
        const double events = req.option_double("Events", 0.0);

        if (n <= 0.0) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "N must be positive");
        }

        std::string label, stat_name;
        double est = 0.0, se = 0.0, stat = 0.0, df = 0.0, pval = 1.0, ci_lo = 0.0, ci_hi = 0.0;
        bool has_df = false;
        const double z_crit = st::math::normal_quantile(1.0 - alpha * 0.5);

        if (ttype == "mean_z") {
            label = "One-Sample Mean (z-test)";
            stat_name = "z";
            est = xbar;
            se = s / std::sqrt(n);
            stat = (se > 0.0) ? (xbar - h0) / se : 0.0;
            pval = tail_p_normal(stat, alt);
            ci_lo = est - z_crit * se;
            ci_hi = est + z_crit * se;
        } else if (ttype == "mean_t") {
            if (n < 2.0) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument, "t-test requires n >= 2");
            }
            label = "One-Sample Mean (t-test)";
            stat_name = "t";
            df = n - 1.0;
            has_df = true;
            est = xbar;
            se = s / std::sqrt(n);
            stat = (se > 0.0) ? (xbar - h0) / se : 0.0;
            pval = tail_p_t(stat, df, alt);
            const double tc = st::math::t_quantile(1.0 - alpha * 0.5, df);
            ci_lo = est - tc * se;
            ci_hi = est + tc * se;
        } else if (ttype == "variance" || ttype == "stddev") {
            if (n < 2.0 || h0 <= 0.0) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                            "Variance/StdDev test requires n >= 2 and H0 > 0");
            }
            const bool is_sd = (ttype == "stddev");
            const double s2 = s * s;
            const double sig2_0 = is_sd ? (h0 * h0) : h0;
            label = is_sd ? "One-Sample Std. Dev. (chi-squared)" : "One-Sample Variance (chi-squared)";
            stat_name = "Chi-Squared";
            df = n - 1.0;
            has_df = true;
            est = is_sd ? s : s2;
            stat = df * s2 / sig2_0;
            pval = tail_p_chi2(stat, df, alt);
            const double c_lo = st::math::chi2_quantile(alpha * 0.5, df);
            const double c_hi = st::math::chi2_quantile(1.0 - alpha * 0.5, df);
            const double v_lo = df * s2 / c_hi;
            const double v_hi = df * s2 / c_lo;
            ci_lo = is_sd ? std::sqrt(v_lo) : v_lo;
            ci_hi = is_sd ? std::sqrt(v_hi) : v_hi;
        } else if (ttype == "proportion") {
            const double p0 = std::clamp(h0, 1e-9, 1.0 - 1e-9);
            const double phat = std::clamp(events / n, 0.0, 1.0);
            label = "One-Sample Proportion (z-test)";
            stat_name = "z";
            est = phat;
            se = std::sqrt(p0 * (1.0 - p0) / n);
            stat = (se > 0.0) ? (phat - p0) / se : 0.0;
            pval = tail_p_normal(stat, alt);
            // Wilson score interval
            const double z2 = z_crit * z_crit;
            const double denom = 1.0 + z2 / n;
            const double center = (phat + z2 / (2.0 * n)) / denom;
            const double half = (z_crit * std::sqrt(phat * (1.0 - phat) / n + z2 / (4.0 * n * n))) / denom;
            ci_lo = std::clamp(center - half, 0.0, 1.0);
            ci_hi = std::clamp(center + half, 0.0, 1.0);
        } else if (ttype == "rate") {
            if (h0 < 0.0) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Poisson rate H0 must be >= 0");
            }
            label = "One-Sample Poisson Rate";
            stat_name = "Events (exact Poisson)";
            est = events / n;
            se = std::sqrt(std::max(events, 0.0)) / n;
            stat = events;
            pval = tail_p_poisson_exact(events, h0 * n, alt);
            // Exact chi-squared CI for Poisson rate
            ci_lo = (events <= 0.0) ? 0.0 : st::math::chi2_quantile(alpha * 0.5, 2.0 * events) / (2.0 * n);
            ci_hi = st::math::chi2_quantile(1.0 - alpha * 0.5, 2.0 * (events + 1.0)) / (2.0 * n);
        } else {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "Unknown TestType: " + ttype);
        }

        ProcedureOutput out;
        out.procedure_id = "HYPTEST1";
        out.title = label;

        if (req.output_enabled("results")) {
            TableOutput t;
            t.key = "results";
            t.title = label;
            t.headers = {"Item", "Value"};
            t.rows = {
                {cell_str("Null Value (H0)"), cell_num(h0)},
                {cell_str("Alternative"), cell_str(alt)},
                {cell_str("Sample Estimate"), cell_num(est)},
                {cell_str("Standard Error"), cell_num(se)},
                {cell_str(stat_name), cell_num(stat)},
                {cell_str("Degrees of Freedom"), has_df ? cell_num(df) : cell_blank()},
                {cell_str("P-Value"), cell_num(pval)},
                {cell_str(fmt_num(conf_pct, 4) + "% CI Lower"), cell_num(ci_lo)},
                {cell_str(fmt_num(conf_pct, 4) + "% CI Upper"), cell_num(ci_hi)},
                {cell_str("Decision (alpha=" + fmt_num(alpha, 3) + ")"),
                 cell_str(pval < alpha ? "Reject H0" : "Do not reject H0")}
            };
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("summary_plot")) {
            PlotSpec sp;
            sp.key = "summary_plot";
            sp.title = label + " — Estimate & " + fmt_num(conf_pct, 4) + "% CI";
            sp.kind = PlotKind::ErrorBar;
            sp.x_label = "";
            sp.y_label = "Parameter Value";
            PlotSeries pts;
            pts.name = "Estimate";
            pts.kind = PlotKind::ErrorBar;
            pts.x = {1.0};
            pts.y = {est};
            pts.lower = {ci_lo};
            pts.upper = {ci_hi};
            pts.labels = {"Sample"};
            pts.color = "#2563EB";
            sp.series.push_back(std::move(pts));
            sp.ref_lines.push_back({true, h0, "H0 = " + fmt_num(h0, 4), "#DC2626", "dash"});
            out.plots.push_back(std::move(sp));
        }

        out.scalars = {
            {"estimate", est}, {"std_error", se}, {"statistic", stat},
            {"df", df}, {"p_value", pval}, {"ci_lower", ci_lo}, {"ci_upper", ci_hi},
            {"h0", h0}, {"n", n}
        };
        out.analysis_summary =
            label + ": est = " + fmt_num(est) + ", " + stat_name + " = " + fmt_num(stat, 4) +
            ", p = " + fmt_pval(pval) + ", " + fmt_num(conf_pct, 4) + "% CI [" +
            fmt_num(ci_lo) + ", " + fmt_num(ci_hi) + "].";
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
            "variances (F-test), proportions (z-test), and Poisson rates.",
            "Hypothesis Tests (Two Samples).md",
            {"hypothesis test", "two sample", "summary", "t-test", "z-test", "f-test", "proportion", "rate"},
            {"HYPOTHESIS_TEST_2"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"NullValue", "Null Difference / Ratio", InputKind::ScalarNumber, false, "H0 value", "0"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"TestType", "Parameter / Test Type", OptionKind::Enum, "mean_t_pooled", 0.0, 0.0, false,
             {"mean_t_pooled", "mean_t_welch", "mean_z", "variance_f", "proportion", "rate"},
             "Type of two-sample test"},
            {"Mean1", "Mean 1", OptionKind::Double, 0.0, 0.0, 0.0, false, {}, "Sample 1 mean"},
            {"Mean2", "Mean 2", OptionKind::Double, 0.0, 0.0, 0.0, false, {}, "Sample 2 mean"},
            {"StdDev1", "Std. Dev. 1", OptionKind::Double, 1.0, 0.0, 0.0, false, {}, "Sample 1 std dev"},
            {"StdDev2", "Std. Dev. 2", OptionKind::Double, 1.0, 0.0, 0.0, false, {}, "Sample 2 std dev"},
            {"N1", "Sample Size 1", OptionKind::Double, 30.0, 1.0, 1e9, true, {}, "Sample 1 size / exposure"},
            {"N2", "Sample Size 2", OptionKind::Double, 30.0, 1.0, 1e9, true, {}, "Sample 2 size / exposure"},
            {"Events1", "Events 1", OptionKind::Double, 10.0, 0.0, 1e9, true, {}, "Sample 1 event count"},
            {"Events2", "Events 2", OptionKind::Double, 15.0, 0.0, 1e9, true, {}, "Sample 2 event count"},
            {"NullValue", "Null Value (H0)", OptionKind::Double, 0.0, 0.0, 0.0, false, {}, "Hypothesized difference or ratio"},
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.99, true, {}, "Confidence level"},
            {"Alternative", "Alternative Hypothesis", OptionKind::Enum, "two-sided", 0.0, 0.0, false,
             {"two-sided", "greater", "less"}, "Direction of alternative"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"results", "Two-Sample Hypothesis Test Results", OutputKind::Table, true, {}},
            {"summary_plot", "Estimate & Confidence Interval", OutputKind::Plot, true, {}}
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
        const std::string ttype = req.option_str("TestType", "mean_t_pooled");
        const double conf_pct = get_confidence_pct(req);
        const double alpha = 1.0 - conf_pct / 100.0;
        const std::string alt = req.option_str("Alternative", "two-sided");
        const double default_h0 = (ttype == "variance_f") ? 1.0 : 0.0;
        const double h0 = get_opt_double_or_input(req, "NullValue", default_h0);
        const double m1 = req.option_double("Mean1", 0.0);
        const double m2 = req.option_double("Mean2", 0.0);
        const double s1 = req.option_double("StdDev1", 1.0);
        const double s2 = req.option_double("StdDev2", 1.0);
        const double n1 = req.option_double("N1", 30.0);
        const double n2 = req.option_double("N2", 30.0);
        const double e1 = req.option_double("Events1", 0.0);
        const double e2 = req.option_double("Events2", 0.0);
        if (n1 <= 0.0 || n2 <= 0.0) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "N1 and N2 must be positive");
        }

        const double zc = st::math::normal_quantile(1.0 - alpha * 0.5);
        std::string label, stat_name, df_str;
        double est = 0.0, se = 0.0, stat = 0.0, df = 0.0, pval = 1.0, ci_lo = 0.0, ci_hi = 0.0;

        if (ttype == "mean_t_pooled") {
            if (n1 < 2.0 || n2 < 2.0) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Need n1,n2 >= 2");
            label = "Two-Sample Means (Pooled t)";
            stat_name = "t";
            est = m1 - m2;
            df = n1 + n2 - 2.0;
            df_str = fmt_num(df, 4);
            const double sp2 = ((n1 - 1.0) * s1 * s1 + (n2 - 1.0) * s2 * s2) / df;
            se = std::sqrt(sp2 * (1.0 / n1 + 1.0 / n2));
            stat = (se > 0.0) ? (est - h0) / se : 0.0;
            pval = tail_p_t(stat, df, alt);
            const double tc = st::math::t_quantile(1.0 - alpha * 0.5, df);
            ci_lo = est - tc * se;
            ci_hi = est + tc * se;
        } else if (ttype == "mean_t_welch") {
            if (n1 < 2.0 || n2 < 2.0) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Need n1,n2 >= 2");
            label = "Two-Sample Means (Welch t)";
            stat_name = "t";
            est = m1 - m2;
            const double v1 = s1 * s1 / n1;
            const double v2 = s2 * s2 / n2;
            se = std::sqrt(v1 + v2);
            const double denom = (v1 * v1) / (n1 - 1.0) + (v2 * v2) / (n2 - 1.0);
            df = (denom > 0.0) ? ((v1 + v2) * (v1 + v2)) / denom : (n1 + n2 - 2.0);
            df_str = fmt_num(df, 4);
            stat = (se > 0.0) ? (est - h0) / se : 0.0;
            pval = tail_p_t(stat, df, alt);
            const double tc = st::math::t_quantile(1.0 - alpha * 0.5, df);
            ci_lo = est - tc * se;
            ci_hi = est + tc * se;
        } else if (ttype == "mean_z") {
            label = "Two-Sample Means (z-test)";
            stat_name = "z";
            est = m1 - m2;
            se = std::sqrt(s1 * s1 / n1 + s2 * s2 / n2);
            stat = (se > 0.0) ? (est - h0) / se : 0.0;
            pval = tail_p_normal(stat, alt);
            ci_lo = est - zc * se;
            ci_hi = est + zc * se;
        } else if (ttype == "variance_f") {
            if (n1 < 2.0 || n2 < 2.0 || s2 <= 0.0 || h0 <= 0.0) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Invalid variance F-test inputs");
            }
            label = "Two-Sample Variances (F-test)";
            stat_name = "F";
            const double df1 = n1 - 1.0;
            const double df2 = n2 - 1.0;
            df = df1;
            df_str = fmt_num(df1, 4) + ", " + fmt_num(df2, 4);
            est = (s1 * s1) / (s2 * s2);
            stat = est / h0;
            pval = tail_p_f(stat, df1, df2, alt);
            ci_lo = est / st::math::f_quantile(1.0 - alpha * 0.5, df1, df2);
            ci_hi = est / st::math::f_quantile(alpha * 0.5, df1, df2);
        } else if (ttype == "proportion") {
            label = "Two-Sample Proportions (z-test)";
            stat_name = "z";
            const double p1 = std::clamp(e1 / n1, 0.0, 1.0);
            const double p2 = std::clamp(e2 / n2, 0.0, 1.0);
            est = p1 - p2;
            const double pp = (e1 + e2) / (n1 + n2);
            const double se_test = (std::abs(h0) < 1e-12)
                ? std::sqrt(pp * (1.0 - pp) * (1.0 / n1 + 1.0 / n2))
                : std::sqrt(p1 * (1.0 - p1) / n1 + p2 * (1.0 - p2) / n2);
            se = std::sqrt(p1 * (1.0 - p1) / n1 + p2 * (1.0 - p2) / n2);
            stat = (se_test > 0.0) ? (est - h0) / se_test : 0.0;
            pval = tail_p_normal(stat, alt);
            ci_lo = est - zc * se;
            ci_hi = est + zc * se;
        } else if (ttype == "rate") {
            label = "Two-Sample Poisson Rates (z-test)";
            stat_name = "z";
            const double r1 = e1 / n1;
            const double r2 = e2 / n2;
            est = r1 - r2;
            const double rp = (e1 + e2) / (n1 + n2);
            const double se_test = (std::abs(h0) < 1e-12)
                ? std::sqrt(rp * (1.0 / n1 + 1.0 / n2))
                : std::sqrt(r1 / n1 + r2 / n2);
            se = std::sqrt(r1 / n1 + r2 / n2);
            stat = (se_test > 0.0) ? (est - h0) / se_test : 0.0;
            pval = tail_p_normal(stat, alt);
            ci_lo = est - zc * se;
            ci_hi = est + zc * se;
        } else {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Unknown TestType: " + ttype);
        }

        ProcedureOutput out;
        out.procedure_id = "HYPTEST2";
        out.title = label;

        if (req.output_enabled("results")) {
            TableOutput t;
            t.key = "results";
            t.title = label;
            t.headers = {"Item", "Value"};
            t.rows = {
                {cell_str("Null Value (H0)"), cell_num(h0)},
                {cell_str("Alternative"), cell_str(alt)},
                {cell_str("Estimate (Diff/Ratio)"), cell_num(est)},
                {cell_str("Standard Error"), cell_num(se)},
                {cell_str(stat_name), cell_num(stat)},
                {cell_str("Degrees of Freedom"), df_str.empty() ? cell_blank() : cell_str(df_str)},
                {cell_str("P-Value"), cell_num(pval)},
                {cell_str(fmt_num(conf_pct, 4) + "% CI Lower"), cell_num(ci_lo)},
                {cell_str(fmt_num(conf_pct, 4) + "% CI Upper"), cell_num(ci_hi)},
                {cell_str("Decision (alpha=" + fmt_num(alpha, 3) + ")"),
                 cell_str(pval < alpha ? "Reject H0" : "Do not reject H0")}
            };
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("summary_plot")) {
            PlotSpec sp;
            sp.key = "summary_plot";
            sp.title = label + " — Estimate & CI";
            sp.kind = PlotKind::ErrorBar;
            PlotSeries pts;
            pts.name = "Estimate";
            pts.kind = PlotKind::ErrorBar;
            pts.x = {1.0};
            pts.y = {est};
            pts.lower = {ci_lo};
            pts.upper = {ci_hi};
            pts.labels = {"Sample 1 vs 2"};
            pts.color = "#2563EB";
            sp.series.push_back(std::move(pts));
            sp.ref_lines.push_back({true, h0, "H0 = " + fmt_num(h0, 4), "#DC2626", "dash"});
            out.plots.push_back(std::move(sp));
        }

        out.scalars = {
            {"estimate", est}, {"std_error", se}, {"statistic", stat},
            {"df", df}, {"p_value", pval}, {"ci_lower", ci_lo}, {"ci_upper", ci_hi}, {"h0", h0}
        };
        out.analysis_summary =
            label + ": est = " + fmt_num(est) + ", " + stat_name + " = " + fmt_num(stat, 4) +
            ", p = " + fmt_pval(pval) + ".";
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
            {"bar_plot", "Proportions Bar Plot", OutputKind::Plot, true, {}}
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
        std::vector<std::string> labels;
        const std::size_t m = std::min(ecol->size(), tcol->size());
        double tot_e = 0.0, tot_t = 0.0;
        for (std::size_t i = 0; i < m; ++i) {
            if (req.is_row_excluded(i)) continue;
            const double e = ecol->as_double(i);
            const double n = tcol->as_double(i);
            if (!st::core::is_finite_data(e) || !st::core::is_finite_data(n) || n <= 0.0 || e < 0.0 || e > n) continue;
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
        const double p_chi2 = 1.0 - st::math::chi2_cdf(chi2, df);
        const double p_g = 1.0 - st::math::chi2_cdf(g_stat, df);

        ProcedureOutput out;
        out.procedure_id = "COMPAREPROPORTIONS";
        out.title = "Comparison of Proportions";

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
            {"bar_plot", "Rates Bar Plot", OutputKind::Plot, true, {}}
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
        std::vector<std::string> labels;
        const std::size_t m = std::min(ecol->size(), tcol->size());
        double tot_e = 0.0, tot_x = 0.0;
        for (std::size_t i = 0; i < m; ++i) {
            if (req.is_row_excluded(i)) continue;
            const double e = ecol->as_double(i);
            const double x = tcol->as_double(i);
            if (!st::core::is_finite_data(e) || !st::core::is_finite_data(x) || x <= 0.0 || e < 0.0) continue;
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
        const double p_chi2 = 1.0 - st::math::chi2_cdf(chi2, df);
        const double p_g = 1.0 - st::math::chi2_cdf(g_stat, df);

        ProcedureOutput out;
        out.procedure_id = "COMPARERATES";
        out.title = "Comparison of Poisson Rates";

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
            for (std::size_t i = 0; i < k; ++i) {
                for (std::size_t j = i + 1; j < k; ++j) {
                    if (ev[i] > 0.0 && ev[j] > 0.0) {
                        const double rr = rate[i] / rate[j];
                        const double se_log = std::sqrt(1.0 / ev[i] + 1.0 / ev[j]);
                        const double lo = std::exp(std::log(rr) - zc * se_log);
                        const double hi = std::exp(std::log(rr) + zc * se_log);
                        const bool sig = (lo > 1.0 || hi < 1.0);
                        t.rows.push_back({
                            cell_str(labels[i] + " / " + labels[j]),
                            cell_num(rr), cell_num(lo), cell_num(hi), cell_str(sig ? "*" : "")
                        });
                    }
                }
            }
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
