// =============================================================================
//  compare_samples.cpp — TWOSAM, PAIRED, MULTSAM, ONEWAY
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

// -----------------------------------------------------------------------------
// 1. TWOSAM — Two-Sample Comparison
// -----------------------------------------------------------------------------
class TwoSamProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "TWOSAM",
            "Two-Sample Comparison",
            "Compare/Two Samples/Two-Sample Comparison",
            "Compare",
            "Compares two independent samples using Student pooled t-test, Welch t-test, "
            "F-test for variances, Mann-Whitney W test, and two-sample Kolmogorov-Smirnov test.",
            "Two Sample Comparison.md",
            {"t-test", "two-sample", "welch", "mann-whitney", "ks", "variance", "f-test"},
            {"TWO_SAMPLE", "TTEST2"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Sample1", "Sample 1", InputKind::NumericColumn, false, "First numeric sample column"},
            {"Sample2", "Sample 2", InputKind::NumericColumn, false, "Second numeric sample column"},
            {"Data", "Data (stacked)", InputKind::NumericColumn, false, "Stacked numeric response column"},
            {"Group", "Group Code (stacked)", InputKind::AnyColumn, false, "2-level grouping factor column"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.99, true, {},
             "Confidence level for intervals and hypothesis tests"},
            {"HypothesizedDiff", "Hypothesized Difference", OptionKind::Double, 0.0, 0.0, 0.0, false, {},
             "Null hypothesis value for mu1 - mu2"},
            {"Alternative", "Alternative Hypothesis", OptionKind::Enum, "two-sided", 0.0, 0.0, false,
             {"two-sided", "greater", "less"}, "Direction of alternative hypothesis"},
            {"EqualVar", "Assume Equal Variances", OptionKind::Bool, true, 0.0, 0.0, false, {},
             "Use pooled variance for headline CI/t-test"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary_stats", "Summary Statistics", OutputKind::Table, true, {}},
            {"confidence_intervals", "Confidence Intervals", OutputKind::Table, true, {}},
            {"hypothesis_tests", "Hypothesis Tests", OutputKind::Table, true, {}},
            {"boxplot", "Box-and-Whisker Plot", OutputKind::Plot, true, {}},
            {"histogram", "Dual Histogram", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }

        std::vector<double> x1, x2;
        std::string name1 = "Sample 1", name2 = "Sample 2";

        const std::string s1 = req.input_str("Sample1");
        const std::string s2 = req.input_str("Sample2");
        if (!s1.empty() && !s2.empty()) {
            const auto* c1 = databook.resolve_column(s1);
            const auto* c2 = databook.resolve_column(s2);
            if (!c1 || !c2) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                            "Sample columns not found");
            }
            name1 = c1->name;
            name2 = c2->name;
            x1 = extract_numeric(*c1, req).values;
            x2 = extract_numeric(*c2, req).values;
        } else {
            auto gd_res = extract_grouped_data(databook, req, "Data", "Group");
            if (!gd_res) return gd_res.error();
            if (gd_res->groups.size() != 2) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                            "TWOSAM requires exactly 2 groups");
            }
            name1 = gd_res->labels[0];
            name2 = gd_res->labels[1];
            x1 = std::move(gd_res->groups[0]);
            x2 = std::move(gd_res->groups[1]);
        }

        if (x1.size() < 2 || x2.size() < 2) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "Each sample requires at least 2 finite observations");
        }

        const auto st1 = st::math::compute_summary_stats(x1);
        const auto st2 = st::math::compute_summary_stats(x2);
        const double conf_pct = get_confidence_pct(req);
        const double alpha = 1.0 - conf_pct / 100.0;
        const double delta0 = req.option_double("HypothesizedDiff", 0.0);
        const std::string alt = req.option_str("Alternative", "two-sided");
        const bool equal_var = req.option_bool("EqualVar", true);

        const double n1 = static_cast<double>(st1.count);
        const double n2 = static_cast<double>(st2.count);
        const double diff = st1.mean - st2.mean;

        // Pooled t-test
        const double df_pooled = n1 + n2 - 2.0;
        const double sp2 = ((n1 - 1.0) * st1.variance + (n2 - 1.0) * st2.variance) / df_pooled;
        const double se_pooled = std::sqrt(std::max(sp2 * (1.0 / n1 + 1.0 / n2), 0.0));
        const double t_pooled = (se_pooled > 0.0) ? (diff - delta0) / se_pooled : 0.0;

        auto tail_p_t = [&](double tval, double df) -> double {
            const double cdf = st::math::t_cdf(tval, df);
            if (alt == "greater") return 1.0 - cdf;
            if (alt == "less") return cdf;
            return 2.0 * std::min(cdf, 1.0 - cdf);
        };
        const double p_pooled = tail_p_t(t_pooled, df_pooled);

        // Welch t-test
        const double v1_n1 = st1.variance / n1;
        const double v2_n2 = st2.variance / n2;
        const double se_welch = std::sqrt(std::max(v1_n1 + v2_n2, 0.0));
        const double df_welch_denom =
            (n1 > 1.0 ? (v1_n1 * v1_n1) / (n1 - 1.0) : 0.0) +
            (n2 > 1.0 ? (v2_n2 * v2_n2) / (n2 - 1.0) : 0.0);
        const double df_welch = (df_welch_denom > 0.0)
            ? ((v1_n1 + v2_n2) * (v1_n1 + v2_n2)) / df_welch_denom
            : df_pooled;
        const double t_welch = (se_welch > 0.0) ? (diff - delta0) / se_welch : 0.0;
        const double p_welch = tail_p_t(t_welch, df_welch);

        // F-test for variance ratio
        const double f_ratio = (st2.variance > 0.0) ? st1.variance / st2.variance : 0.0;
        const double df1 = n1 - 1.0;
        const double df2 = n2 - 1.0;
        const double fc = st::math::f_cdf(f_ratio, df1, df2);
        const double p_f = std::clamp(2.0 * std::min(fc, 1.0 - fc), 0.0, 1.0);

        // Nonparametric tests
        const auto mw = st::math::mann_whitney_u(x1, x2);
        const double ks_d = two_sample_ks_stat(x1, x2);
        const double ks_p = two_sample_ks_pvalue(ks_d, st1.count, st2.count);

        // Confidence intervals
        const double t_c1 = st::math::t_quantile(1.0 - alpha * 0.5, df1);
        const double t_c2 = st::math::t_quantile(1.0 - alpha * 0.5, df2);
        const double t_cp = st::math::t_quantile(1.0 - alpha * 0.5, df_pooled);
        const double t_cw = st::math::t_quantile(1.0 - alpha * 0.5, df_welch);
        const double ci_p_lo = diff - t_cp * se_pooled;
        const double ci_p_hi = diff + t_cp * se_pooled;
        const double ci_w_lo = diff - t_cw * se_welch;
        const double ci_w_hi = diff + t_cw * se_welch;
        const double f_lo = st::math::f_quantile(alpha * 0.5, df1, df2);
        const double f_hi = st::math::f_quantile(1.0 - alpha * 0.5, df1, df2);
        const double vr_lo = (f_hi > 0.0) ? f_ratio / f_hi : 0.0;
        const double vr_hi = (f_lo > 0.0) ? f_ratio / f_lo : 0.0;

        ProcedureOutput out;
        out.procedure_id = "TWOSAM";
        out.title = "Two-Sample Comparison: " + name1 + " vs " + name2;

        // Table 1: Summary Statistics
        if (req.output_enabled("summary_stats")) {
            TableOutput t;
            t.key = "summary_stats";
            t.title = "Summary Statistics";
            t.headers = {"Statistic", name1, name2};
            t.rows = {
                {cell_str("Count"), cell_int(static_cast<int64_t>(st1.count)), cell_int(static_cast<int64_t>(st2.count))},
                {cell_str("Average"), cell_num(st1.mean), cell_num(st2.mean)},
                {cell_str("Median"), cell_num(st1.median), cell_num(st2.median)},
                {cell_str("Variance"), cell_num(st1.variance), cell_num(st2.variance)},
                {cell_str("Standard Deviation"), cell_num(st1.stddev), cell_num(st2.stddev)},
                {cell_str("Standard Error"), cell_num(st1.std_error), cell_num(st2.std_error)},
                {cell_str("Minimum"), cell_num(st1.minimum), cell_num(st2.minimum)},
                {cell_str("Maximum"), cell_num(st1.maximum), cell_num(st2.maximum)},
                {cell_str("Range"), cell_num(st1.range), cell_num(st2.range)},
                {cell_str("Stnd. Skewness"), cell_num(st1.stnd_skewness), cell_num(st2.stnd_skewness)},
                {cell_str("Stnd. Kurtosis"), cell_num(st1.stnd_kurtosis), cell_num(st2.stnd_kurtosis)}
            };
            out.tables.push_back(std::move(t));
        }

        // Table 2: Confidence Intervals
        if (req.output_enabled("confidence_intervals")) {
            TableOutput t;
            t.key = "confidence_intervals";
            t.title = fmt_num(conf_pct, 4) + "% Confidence Intervals";
            t.headers = {"Parameter", "Estimate", "Lower Limit", "Upper Limit"};
            t.rows = {
                {cell_str("Mean(" + name1 + ")"), cell_num(st1.mean),
                 cell_num(st1.mean - t_c1 * st1.std_error), cell_num(st1.mean + t_c1 * st1.std_error)},
                {cell_str("Mean(" + name2 + ")"), cell_num(st2.mean),
                 cell_num(st2.mean - t_c2 * st2.std_error), cell_num(st2.mean + t_c2 * st2.std_error)},
                {cell_str("Difference (equal var)"), cell_num(diff), cell_num(ci_p_lo), cell_num(ci_p_hi)},
                {cell_str("Difference (unequal var)"), cell_num(diff), cell_num(ci_w_lo), cell_num(ci_w_hi)},
                {cell_str("Ratio of Variances"), cell_num(f_ratio), cell_num(vr_lo), cell_num(vr_hi)}
            };
            out.tables.push_back(std::move(t));
        }

        // Table 3: Hypothesis Tests
        if (req.output_enabled("hypothesis_tests")) {
            TableOutput t;
            t.key = "hypothesis_tests";
            t.title = "Hypothesis Tests";
            t.headers = {"Test", "Statistic", "DF", "P-Value", "Conclusion (alpha=" + fmt_num(alpha, 3) + ")"};
            auto concl = [&](double p) { return (p < alpha) ? "Reject H0" : "Do not reject H0"; };
            t.rows = {
                {cell_str("Student t (pooled var)"), cell_num(t_pooled), cell_num(df_pooled), cell_num(p_pooled), cell_str(concl(p_pooled))},
                {cell_str("Welch t (unequal var)"), cell_num(t_welch), cell_num(df_welch), cell_num(p_welch), cell_str(concl(p_welch))},
                {cell_str("F-test (variance ratio)"), cell_num(f_ratio), cell_str(fmt_num(df1, 4) + ", " + fmt_num(df2, 4)), cell_num(p_f), cell_str(concl(p_f))},
                {cell_str("Mann-Whitney (Wilcoxon) U"), cell_num(mw.statistic), cell_blank(), cell_num(mw.p_value), cell_str(concl(mw.p_value))},
                {cell_str("Kolmogorov-Smirnov (2-sample)"), cell_num(ks_d), cell_blank(), cell_num(ks_p), cell_str(concl(ks_p))}
            };
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("boxplot")) {
            out.plots.push_back(make_boxplot_spec(
                "boxplot", "Box-and-Whisker Plot", "Sample", "Value", {name1, name2}, {x1, x2}));
        }

        if (req.output_enabled("histogram")) {
            PlotSpec hp;
            hp.key = "histogram";
            hp.title = "Dual Histogram Comparison";
            hp.kind = PlotKind::Histogram;
            hp.x_label = "Value";
            hp.y_label = "Frequency";
            hp.series.push_back(make_histogram_series(x1, name1, "#2563EB"));
            hp.series.push_back(make_histogram_series(x2, name2, "#DC2626"));
            out.plots.push_back(std::move(hp));
        }

        out.scalars = {
            {"n1", n1}, {"n2", n2}, {"mean1", st1.mean}, {"mean2", st2.mean},
            {"sd1", st1.stddev}, {"sd2", st2.stddev}, {"diff", diff},
            {"t_pooled", t_pooled}, {"df_pooled", df_pooled}, {"p_pooled", p_pooled},
            {"t_welch", t_welch}, {"df_welch", df_welch}, {"p_welch", p_welch},
            {"f_ratio", f_ratio}, {"p_f", p_f},
            {"mann_whitney_u", mw.statistic}, {"mann_whitney_p", mw.p_value},
            {"ks_stat", ks_d}, {"ks_p", ks_p},
            {"ci_lower", equal_var ? ci_p_lo : ci_w_lo},
            {"ci_upper", equal_var ? ci_p_hi : ci_w_hi},
            {"t_stat", equal_var ? t_pooled : t_welch},
            {"p_value", equal_var ? p_pooled : p_welch}
        };

        out.analysis_summary =
            "Two-Sample Comparison (" + name1 + " vs " + name2 + "): diff = " + fmt_num(diff) +
            ", pooled t = " + fmt_num(t_pooled, 4) + " (p = " + fmt_pval(p_pooled) +
            "), Welch t = " + fmt_num(t_welch, 4) + " (p = " + fmt_pval(p_welch) +
            "), F = " + fmt_num(f_ratio, 4) + " (p = " + fmt_pval(p_f) + ").";
        return out;
    }
};

// -----------------------------------------------------------------------------
// 2. PAIRED — Paired Sample Comparison
// -----------------------------------------------------------------------------
class PairedProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "PAIRED",
            "Paired Sample Comparison",
            "Compare/Two Samples/Paired Sample Comparison",
            "Compare",
            "Analyzes paired differences using paired t-test, sign test, and Wilcoxon signed-rank test.",
            "Paired Sample Comparison.md",
            {"paired", "t-test", "wilcoxon", "sign test", "differences"},
            {"PAIRED_TTEST"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Sample1", "Sample 1", InputKind::NumericColumn, true, "First paired measurement column"},
            {"Sample2", "Sample 2", InputKind::NumericColumn, true, "Second paired measurement column"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.99, true, {},
             "Confidence level for mean difference interval"},
            {"HypothesizedDiff", "Hypothesized Difference", OptionKind::Double, 0.0, 0.0, 0.0, false, {},
             "Null value for mean paired difference (Sample1 - Sample2)"},
            {"Alternative", "Alternative Hypothesis", OptionKind::Enum, "two-sided", 0.0, 0.0, false,
             {"two-sided", "greater", "less"}, "Direction of alternative hypothesis"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary_stats", "Summary Statistics", OutputKind::Table, true, {}},
            {"hypothesis_tests", "Hypothesis Tests", OutputKind::Table, true, {}},
            {"diff_boxplot", "Differences Boxplot", OutputKind::Plot, true, {}},
            {"diff_histogram", "Differences Histogram", OutputKind::Plot, true, {}},
            {"paired_scatter", "Paired Scatter Plot", OutputKind::Plot, true, {}}
        };
    }

    std::vector<SaveItemSpec> save_items() const override {
        return {
            {"differences", "Paired Differences", "DIFF", "Sample1 - Sample2"}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        const auto* c1 = databook.resolve_column(req.input_str("Sample1"));
        const auto* c2 = databook.resolve_column(req.input_str("Sample2"));
        if (!c1 || !c2) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "PAIRED requires two valid numeric columns (Sample1, Sample2)");
        }
        auto pv = extract_paired(*c1, *c2, req);
        if (pv.diff.size() < 2) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "At least 2 complete pairs are required");
        }

        const auto st1 = st::math::compute_summary_stats(pv.x);
        const auto st2 = st::math::compute_summary_stats(pv.y);
        const auto stdiff = st::math::compute_summary_stats(pv.diff);
        const double conf_pct = get_confidence_pct(req);
        const double alpha = 1.0 - conf_pct / 100.0;
        const double delta0 = req.option_double("HypothesizedDiff", 0.0);
        const std::string alt = req.option_str("Alternative", "two-sided");

        const double df = static_cast<double>(stdiff.count - 1);
        const double t_stat = (stdiff.std_error > 0.0) ? (stdiff.mean - delta0) / stdiff.std_error : 0.0;
        const double tc = st::math::t_quantile(1.0 - alpha * 0.5, df);
        const double ci_lo = stdiff.mean - tc * stdiff.std_error;
        const double ci_hi = stdiff.mean + tc * stdiff.std_error;
        double p_t = 1.0;
        const double cdf = st::math::t_cdf(t_stat, df);
        if (alt == "greater") p_t = 1.0 - cdf;
        else if (alt == "less") p_t = cdf;
        else p_t = 2.0 * std::min(cdf, 1.0 - cdf);

        const auto sgn = st::math::sign_test(pv.diff, delta0);
        const auto wil = st::math::wilcoxon_signed_rank(pv.diff, delta0);
        const double corr = st::math::correlation_pearson(pv.x, pv.y);

        ProcedureOutput out;
        out.procedure_id = "PAIRED";
        out.title = "Paired Sample Comparison: " + c1->name + " - " + c2->name;

        if (req.output_enabled("summary_stats")) {
            TableOutput t;
            t.key = "summary_stats";
            t.title = "Summary Statistics";
            t.headers = {"Statistic", c1->name, c2->name, "Difference"};
            t.rows = {
                {cell_str("Count"), cell_int(static_cast<int64_t>(st1.count)), cell_int(static_cast<int64_t>(st2.count)), cell_int(static_cast<int64_t>(stdiff.count))},
                {cell_str("Mean"), cell_num(st1.mean), cell_num(st2.mean), cell_num(stdiff.mean)},
                {cell_str("Median"), cell_num(st1.median), cell_num(st2.median), cell_num(stdiff.median)},
                {cell_str("Std. Deviation"), cell_num(st1.stddev), cell_num(st2.stddev), cell_num(stdiff.stddev)},
                {cell_str("Std. Error"), cell_num(st1.std_error), cell_num(st2.std_error), cell_num(stdiff.std_error)},
                {cell_str("Minimum"), cell_num(st1.minimum), cell_num(st2.minimum), cell_num(stdiff.minimum)},
                {cell_str("Maximum"), cell_num(st1.maximum), cell_num(st2.maximum), cell_num(stdiff.maximum)},
                {cell_str("Correlation (r)"), cell_blank(), cell_blank(), cell_num(corr)},
                {cell_str(fmt_num(conf_pct, 4) + "% CI for Mean Diff"), cell_blank(), cell_num(ci_lo), cell_num(ci_hi)}
            };
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("hypothesis_tests")) {
            TableOutput t;
            t.key = "hypothesis_tests";
            t.title = "Hypothesis Tests (H0: median/mean diff = " + fmt_num(delta0) + ")";
            t.headers = {"Test", "Statistic", "DF", "P-Value", "Conclusion"};
            auto concl = [&](double p) { return (p < alpha) ? "Reject H0" : "Do not reject H0"; };
            t.rows = {
                {cell_str("Paired t-test"), cell_num(t_stat), cell_num(df), cell_num(p_t), cell_str(concl(p_t))},
                {cell_str("Sign test (positive count)"), cell_num(sgn.statistic), cell_blank(), cell_num(sgn.p_value), cell_str(concl(sgn.p_value))},
                {cell_str("Wilcoxon signed-rank (W+)"), cell_num(wil.statistic), cell_blank(), cell_num(wil.p_value), cell_str(concl(wil.p_value))}
            };
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("diff_boxplot")) {
            PlotSpec bp = make_boxplot_spec("diff_boxplot", "Box-and-Whisker Plot of Differences",
                                            "Series", c1->name + " - " + c2->name, {"Differences"}, {pv.diff});
            ReferenceLine rl;
            rl.horizontal = true;
            rl.value = delta0;
            rl.label = "H0";
            bp.ref_lines.push_back(std::move(rl));
            out.plots.push_back(std::move(bp));
        }

        if (req.output_enabled("diff_histogram")) {
            PlotSpec hp;
            hp.key = "diff_histogram";
            hp.title = "Histogram of Paired Differences";
            hp.kind = PlotKind::Histogram;
            hp.x_label = c1->name + " - " + c2->name;
            hp.y_label = "Frequency";
            hp.series.push_back(make_histogram_series(pv.diff, "Differences", "#2563EB"));
            ReferenceLine rl;
            rl.horizontal = false;
            rl.value = delta0;
            rl.label = "H0";
            hp.ref_lines.push_back(std::move(rl));
            out.plots.push_back(std::move(hp));
        }

        if (req.output_enabled("paired_scatter")) {
            PlotSpec sp;
            sp.key = "paired_scatter";
            sp.title = "Paired Values Scatter Plot";
            sp.kind = PlotKind::Scatter;
            sp.x_label = c1->name;
            sp.y_label = c2->name;
            PlotSeries pts;
            pts.name = "Pairs";
            pts.kind = PlotKind::Scatter;
            pts.x = pv.x;
            pts.y = pv.y;
            pts.row_indices = pv.rows;
            pts.color = "#2563EB";
            PlotSeries diag;
            diag.name = "y = x";
            diag.kind = PlotKind::Line;
            diag.show_markers = false;
            diag.show_line = true;
            diag.line_style = "dash";
            diag.color = "#64748B";
            const double mn = std::min(st1.minimum, st2.minimum);
            const double mx = std::max(st1.maximum, st2.maximum);
            diag.x = {mn, mx};
            diag.y = {mn, mx};
            sp.series.push_back(std::move(pts));
            sp.series.push_back(std::move(diag));
            out.plots.push_back(std::move(sp));
        }

        out.saveable_columns.push_back({
            "differences",
            st::model::Column::make_numeric("DIFF", pv.diff, c1->name + " - " + c2->name)
        });

        out.scalars = {
            {"n", static_cast<double>(stdiff.count)},
            {"mean_diff", stdiff.mean},
            {"sd_diff", stdiff.stddev},
            {"se_diff", stdiff.std_error},
            {"t_stat", t_stat},
            {"df", df},
            {"p_value", p_t},
            {"ci_lower", ci_lo},
            {"ci_upper", ci_hi},
            {"sign_stat", sgn.statistic},
            {"sign_p", sgn.p_value},
            {"wilcoxon_w", wil.statistic},
            {"wilcoxon_p", wil.p_value},
            {"correlation", corr}
        };

        out.analysis_summary =
            "Paired Sample Comparison (n = " + std::to_string(stdiff.count) + "): mean diff = " +
            fmt_num(stdiff.mean) + ", t = " + fmt_num(t_stat, 4) +
            " (p = " + fmt_pval(p_t) + "), " + fmt_num(conf_pct, 4) + "% CI [" +
            fmt_num(ci_lo) + ", " + fmt_num(ci_hi) + "].";
        return out;
    }
};

// Shared One-Way / Multiple Sample Computation
struct OneWayComputation {
    GroupedData gd;
    std::vector<st::math::SummaryStats> gstats;
    double grand_mean{0.0};
    double ss_between{0.0};
    double ss_within{0.0};
    double ss_total{0.0};
    double df_between{0.0};
    double df_within{0.0};
    double df_total{0.0};
    double ms_between{0.0};
    double ms_within{0.0};
    double pooled_sd{0.0};
    double f_stat{0.0};
    double p_value{1.0};
    double r_squared{0.0};
    double adj_r_squared{0.0};
    VarianceTestResult levene;
    VarianceTestResult brown_forsythe;
    VarianceTestResult bartlett;
    st::math::TestResult kruskal;
    std::vector<double> fitted;
    std::vector<double> residuals;
    std::vector<double> studentized;
};

st::core::Result<OneWayComputation> compute_oneway(
    const st::model::DataBook& databook,
    const ProcedureRequest& req) {
    auto gd_res = extract_grouped_data(databook, req, "Data", "Group");
    if (!gd_res) return gd_res.error();
    OneWayComputation c;
    c.gd = std::move(*gd_res);
    const std::size_t k = c.gd.groups.size();
    const std::size_t n = c.gd.all_values.size();
    if (k < 2 || n <= k) {
        return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                    "One-way comparison requires at least 2 groups and N > k observations");
    }

    double sum_all = 0.0;
    for (double v : c.gd.all_values) sum_all += v;
    c.grand_mean = sum_all / static_cast<double>(n);

    c.gstats.reserve(k);
    for (std::size_t i = 0; i < k; ++i) {
        const auto st = st::math::compute_summary_stats(c.gd.groups[i]);
        c.ss_between += static_cast<double>(st.count) * (st.mean - c.grand_mean) * (st.mean - c.grand_mean);
        for (double v : c.gd.groups[i]) {
            c.ss_within += (v - st.mean) * (v - st.mean);
        }
        c.gstats.push_back(st);
    }
    c.ss_total = c.ss_between + c.ss_within;
    c.df_between = static_cast<double>(k - 1);
    c.df_within = static_cast<double>(n - k);
    c.df_total = static_cast<double>(n - 1);
    c.ms_between = c.ss_between / c.df_between;
    c.ms_within = c.ss_within / c.df_within;
    c.pooled_sd = std::sqrt(std::max(c.ms_within, 0.0));
    c.f_stat = (c.ms_within > 1e-18) ? c.ms_between / c.ms_within : 0.0;
    c.p_value = 1.0 - st::math::f_cdf(c.f_stat, c.df_between, c.df_within);
    c.r_squared = (c.ss_total > 0.0) ? std::clamp(c.ss_between / c.ss_total, 0.0, 1.0) : 0.0;
    c.adj_r_squared = (c.ss_total > 0.0 && c.df_total > 0.0)
        ? 1.0 - (c.ms_within / (c.ss_total / c.df_total))
        : c.r_squared;

    c.levene = levene_test(c.gd.groups, false);
    c.brown_forsythe = levene_test(c.gd.groups, true);
    c.bartlett = bartlett_test(c.gd.groups);
    c.kruskal = st::math::kruskal_wallis(c.gd.groups);

    c.fitted.reserve(n);
    c.residuals.reserve(n);
    c.studentized.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t g = c.gd.all_group_idx[i];
        const double fit = c.gstats[g].mean;
        const double res = c.gd.all_values[i] - fit;
        const double h = 1.0 / static_cast<double>(c.gd.groups[g].size());
        const double se_r = c.pooled_sd * std::sqrt(std::max(1.0 - h, 1e-12));
        c.fitted.push_back(fit);
        c.residuals.push_back(res);
        c.studentized.push_back(se_r > 0.0 ? res / se_r : 0.0);
    }
    return c;
}

TableOutput make_pairwise_table(const OneWayComputation& c,
                                const std::string& method,
                                double conf_pct) {
    const double alpha = 1.0 - conf_pct / 100.0;
    const int k = static_cast<int>(c.gd.groups.size());
    const int num_pairs = k * (k - 1) / 2;

    double crit = 0.0;
    std::string mlabel;
    if (method == "Tukey" || method == "tukey" || method == "HSD") {
        crit = studentized_range_quantile(1.0 - alpha, k, c.df_within) / std::sqrt(2.0);
        mlabel = "Tukey HSD";
    } else if (method == "Bonferroni" || method == "bonferroni") {
        crit = st::math::t_quantile(1.0 - alpha / (2.0 * std::max(num_pairs, 1)), c.df_within);
        mlabel = "Bonferroni";
    } else {
        crit = st::math::t_quantile(1.0 - alpha * 0.5, c.df_within);
        mlabel = "Fisher LSD";
    }

    TableOutput t;
    t.key = "multiple_range";
    t.title = "Multiple Range Tests (" + mlabel + ", " + fmt_num(conf_pct, 4) + "%)";
    t.headers = {"Contrast", "Difference", "SE", "Lower Limit", "Upper Limit", "Significant"};

    for (std::size_t i = 0; i < c.gd.groups.size(); ++i) {
        for (std::size_t j = i + 1; j < c.gd.groups.size(); ++j) {
            const double diff = c.gstats[i].mean - c.gstats[j].mean;
            const double se = c.pooled_sd * std::sqrt(
                1.0 / static_cast<double>(c.gstats[i].count) +
                1.0 / static_cast<double>(c.gstats[j].count));
            const double half = crit * se;
            const double lo = diff - half;
            const double hi = diff + half;
            const bool sig = (lo > 0.0 || hi < 0.0);
            t.rows.push_back({
                cell_str(c.gd.labels[i] + " - " + c.gd.labels[j]),
                cell_num(diff), cell_num(se), cell_num(lo), cell_num(hi),
                cell_str(sig ? "*" : "")
            });
        }
    }
    return t;
}

// -----------------------------------------------------------------------------
// 3. MULTSAM — Multiple Sample Comparison
// -----------------------------------------------------------------------------
class MultSamProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "MULTSAM",
            "Multiple Sample Comparison",
            "Compare/Multiple Samples/Multiple Sample Comparison",
            "Compare",
            "Compares multiple independent samples via ANOVA, Levene/Bartlett variance tests, "
            "Kruskal-Wallis test, multiple range tests, boxplots, and ANOM chart.",
            "Multiple Sample Comparison.md",
            {"multiple sample", "anova", "kruskal-wallis", "levene", "bartlett", "anom", "tukey"},
            {"MULTIPLE_SAMPLE"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Data", InputKind::NumericColumnList, true, "Response column (with Group) or multiple sample columns"},
            {"Group", "Group Code", InputKind::AnyColumn, false, "Optional grouping factor column when Data is a single column"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.99, true, {},
             "Confidence level for intervals and decision limits"},
            {"Method", "Multiple Comparison Method", OptionKind::Enum, "LSD", 0.0, 0.0, false,
             {"LSD", "Tukey", "Bonferroni"}, "Pairwise comparison procedure"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary_stats", "Summary Statistics", OutputKind::Table, true, {}},
            {"anova", "ANOVA Table", OutputKind::Table, true, {}},
            {"variance_check", "Variance Check", OutputKind::Table, true, {}},
            {"kruskal_wallis", "Kruskal-Wallis Test", OutputKind::Table, true, {}},
            {"multiple_range", "Multiple Range Tests", OutputKind::Table, true, {}},
            {"boxplot", "Multiple Box-and-Whisker Plot", OutputKind::Plot, true, {}},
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
        auto cres = compute_oneway(databook, req);
        if (!cres) return cres.error();
        const auto& c = *cres;
        const double conf_pct = get_confidence_pct(req);
        const double alpha = 1.0 - conf_pct / 100.0;
        const std::string method = req.option_str("Method", "LSD");
        const std::size_t k = c.gd.groups.size();
        const std::size_t n = c.gd.all_values.size();

        ProcedureOutput out;
        out.procedure_id = "MULTSAM";
        out.title = "Multiple Sample Comparison (" + std::to_string(k) + " groups)";

        if (req.output_enabled("summary_stats")) {
            TableOutput t;
            t.key = "summary_stats";
            t.title = "Summary Statistics";
            t.headers = {"Group", "Count", "Average", "Std. Dev.", "Minimum", "Maximum", "Range"};
            for (std::size_t i = 0; i < k; ++i) {
                const auto& st = c.gstats[i];
                t.rows.push_back({
                    cell_str(c.gd.labels[i]), cell_int(static_cast<int64_t>(st.count)),
                    cell_num(st.mean), cell_num(st.stddev),
                    cell_num(st.minimum), cell_num(st.maximum), cell_num(st.range)
                });
            }
            const auto st_all = st::math::compute_summary_stats(c.gd.all_values);
            t.rows.push_back({
                cell_str("Total"), cell_int(static_cast<int64_t>(st_all.count)),
                cell_num(st_all.mean), cell_num(st_all.stddev),
                cell_num(st_all.minimum), cell_num(st_all.maximum), cell_num(st_all.range)
            });
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("anova")) {
            TableOutput t;
            t.key = "anova";
            t.title = "ANOVA Table";
            t.headers = {"Source", "Sum of Squares", "DF", "Mean Square", "F-Ratio", "P-Value"};
            t.rows = {
                {cell_str("Between groups"), cell_num(c.ss_between), cell_num(c.df_between),
                 cell_num(c.ms_between), cell_num(c.f_stat), cell_num(c.p_value)},
                {cell_str("Within groups"), cell_num(c.ss_within), cell_num(c.df_within),
                 cell_num(c.ms_within), cell_blank(), cell_blank()},
                {cell_str("Total (Corr.)"), cell_num(c.ss_total), cell_num(c.df_total),
                 cell_blank(), cell_blank(), cell_blank()}
            };
            t.footnotes.push_back("R-squared = " + fmt_num(c.r_squared * 100.0, 4) +
                                  "%, Pooled SD = " + fmt_num(c.pooled_sd, 5));
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("variance_check")) {
            TableOutput t;
            t.key = "variance_check";
            t.title = "Variance Check";
            t.headers = {"Test", "Statistic", "DF", "P-Value"};
            t.rows = {
                {cell_str("Levene's (mean)"), cell_num(c.levene.statistic),
                 cell_str(fmt_num(c.levene.df1, 4) + ", " + fmt_num(c.levene.df2, 4)), cell_num(c.levene.p_value)},
                {cell_str("Brown-Forsythe (median)"), cell_num(c.brown_forsythe.statistic),
                 cell_str(fmt_num(c.brown_forsythe.df1, 4) + ", " + fmt_num(c.brown_forsythe.df2, 4)), cell_num(c.brown_forsythe.p_value)},
                {cell_str("Bartlett's chi-squared"), cell_num(c.bartlett.statistic),
                 cell_num(c.bartlett.df1), cell_num(c.bartlett.p_value)}
            };
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("kruskal_wallis")) {
            TableOutput t;
            t.key = "kruskal_wallis";
            t.title = "Kruskal-Wallis Test";
            t.headers = {"Statistic (H)", "DF", "P-Value"};
            t.rows = {{cell_num(c.kruskal.statistic), cell_num(c.kruskal.df), cell_num(c.kruskal.p_value)}};
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("multiple_range")) {
            out.tables.push_back(make_pairwise_table(c, method, conf_pct));
        }

        if (req.output_enabled("boxplot")) {
            out.plots.push_back(make_boxplot_spec(
                "boxplot", "Multiple Box-and-Whisker Plot", c.gd.group_name, c.gd.response_name,
                c.gd.labels, c.gd.groups));
        }

        if (req.output_enabled("anom_plot")) {
            // ANOM chart with Bonferroni/Sidak-style h critical factor for group mean deviation from grand mean
            const double t_anom = st::math::t_quantile(1.0 - alpha / (2.0 * static_cast<double>(k)), c.df_within);
            const double avg_n = static_cast<double>(n) / static_cast<double>(k);
            const double half_lim = t_anom * c.pooled_sd * std::sqrt((static_cast<double>(k) - 1.0) / static_cast<double>(n));
            const double ldl = c.grand_mean - half_lim;
            const double udl = c.grand_mean + half_lim;

            PlotSpec anom;
            anom.key = "anom_plot";
            anom.title = "ANOM Plot (" + fmt_num(conf_pct, 4) + "% Decision Limits)";
            anom.kind = PlotKind::ControlChart;
            anom.x_label = c.gd.group_name;
            anom.y_label = c.gd.response_name;
            PlotSeries pts;
            pts.name = "Group Means";
            pts.kind = PlotKind::Scatter;
            pts.color = "#2563EB";
            pts.marker_size = 7.0;
            for (std::size_t i = 0; i < k; ++i) {
                pts.x.push_back(static_cast<double>(i + 1));
                pts.y.push_back(c.gstats[i].mean);
                pts.labels.push_back(c.gd.labels[i]);
            }
            anom.series.push_back(std::move(pts));
            anom.ref_lines.push_back({true, c.grand_mean, "Grand Mean", "#0F172A", "solid"});
            anom.ref_lines.push_back({true, udl, "UDL", "#DC2626", "dash"});
            anom.ref_lines.push_back({true, ldl, "LDL", "#DC2626", "dash"});
            anom.annotations.push_back("Approx. equal n = " + fmt_num(avg_n, 4));
            out.plots.push_back(std::move(anom));
        }

        out.scalars = {
            {"k", static_cast<double>(k)}, {"n", static_cast<double>(n)},
            {"grand_mean", c.grand_mean}, {"ss_between", c.ss_between},
            {"ss_within", c.ss_within}, {"ss_total", c.ss_total},
            {"df_between", c.df_between}, {"df_within", c.df_within},
            {"ms_between", c.ms_between}, {"ms_within", c.ms_within},
            {"f_stat", c.f_stat}, {"p_value", c.p_value},
            {"r_squared", c.r_squared}, {"pooled_sd", c.pooled_sd},
            {"levene_f", c.levene.statistic}, {"levene_p", c.levene.p_value},
            {"bartlett_chi2", c.bartlett.statistic}, {"bartlett_p", c.bartlett.p_value},
            {"kw_stat", c.kruskal.statistic}, {"kw_p", c.kruskal.p_value}
        };

        out.analysis_summary =
            "Multiple Sample Comparison (" + std::to_string(k) + " groups, N=" + std::to_string(n) +
            "): F = " + fmt_num(c.f_stat, 4) + " (p = " + fmt_pval(c.p_value) +
            "), Kruskal-Wallis H = " + fmt_num(c.kruskal.statistic, 4) +
            " (p = " + fmt_pval(c.kruskal.p_value) + ").";
        return out;
    }
};

// -----------------------------------------------------------------------------
// 4. ONEWAY — One-Way ANOVA
// -----------------------------------------------------------------------------
class OneWayProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "ONEWAY",
            "One-Way ANOVA",
            "Compare/Analysis of Variance/One-Way ANOVA",
            "Compare",
            "Full one-way analysis of variance with means/CI table, variance homogeneity tests, "
            "Fisher LSD / Tukey HSD / Bonferroni pairwise intervals, residuals, and diagnostic plots.",
            "One-Way ANOVA.md",
            {"anova", "one-way", "lsd", "tukey", "hsd", "bonferroni", "residuals"},
            {"ONEWAY_ANOVA"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Dependent Variable", InputKind::NumericColumnList, true, "Response column (with Factor/Group) or multiple columns"},
            {"Group", "Factor", InputKind::AnyColumn, false, "Factor column identifying group membership"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.99, true, {},
             "Confidence level for intervals"},
            {"Method", "Pairwise Interval Method", OptionKind::Enum, "LSD", 0.0, 0.0, false,
             {"LSD", "Tukey", "Bonferroni"}, "Multiple comparison method"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"anova", "ANOVA Table", OutputKind::Table, true, {}},
            {"means", "Table of Means", OutputKind::Table, true, {}},
            {"multiple_range", "Multiple Range Tests", OutputKind::Table, true, {}},
            {"variance_check", "Variance Check", OutputKind::Table, true, {}},
            {"kruskal_wallis", "Kruskal-Wallis Test", OutputKind::Table, true, {}},
            {"means_plot", "Means & Intervals Plot", OutputKind::Plot, true, {}},
            {"boxplot", "Box-and-Whisker Plot", OutputKind::Plot, true, {}},
            {"resid_vs_fitted", "Residuals vs Fitted", OutputKind::Plot, true, {}},
            {"resid_qq", "Normal Probability Plot of Residuals", OutputKind::Plot, true, {}}
        };
    }

    std::vector<SaveItemSpec> save_items() const override {
        return {
            {"fitted", "Fitted Values", "FIT", "Group means"},
            {"residuals", "Residuals", "RESID", "Observed minus fitted"},
            {"studentized_residuals", "Studentized Residuals", "SRESID", "Internally studentized residuals"}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        auto cres = compute_oneway(databook, req);
        if (!cres) return cres.error();
        const auto& c = *cres;
        const double conf_pct = get_confidence_pct(req);
        const double alpha = 1.0 - conf_pct / 100.0;
        const std::string method = req.option_str("Method", "LSD");
        const std::size_t k = c.gd.groups.size();
        const std::size_t n = c.gd.all_values.size();
        const double t_crit = st::math::t_quantile(1.0 - alpha * 0.5, c.df_within);

        ProcedureOutput out;
        out.procedure_id = "ONEWAY";
        out.title = "One-Way ANOVA: " + c.gd.response_name + " by " + c.gd.group_name;

        if (req.output_enabled("anova")) {
            TableOutput t;
            t.key = "anova";
            t.title = "ANOVA Table";
            t.headers = {"Source", "Sum of Squares", "DF", "Mean Square", "F-Ratio", "P-Value"};
            t.rows = {
                {cell_str("Between groups"), cell_num(c.ss_between), cell_num(c.df_between),
                 cell_num(c.ms_between), cell_num(c.f_stat), cell_num(c.p_value)},
                {cell_str("Within groups"), cell_num(c.ss_within), cell_num(c.df_within),
                 cell_num(c.ms_within), cell_blank(), cell_blank()},
                {cell_str("Total (Corr.)"), cell_num(c.ss_total), cell_num(c.df_total),
                 cell_blank(), cell_blank(), cell_blank()}
            };
            t.footnotes.push_back("R-squared = " + fmt_num(c.r_squared * 100.0, 4) +
                                  "%, Adj R-squared = " + fmt_num(c.adj_r_squared * 100.0, 4) +
                                  "%, Pooled SD = " + fmt_num(c.pooled_sd, 5));
            out.tables.push_back(std::move(t));
        }

        std::vector<double> means, lowers, uppers;
        means.reserve(k);
        lowers.reserve(k);
        uppers.reserve(k);
        for (std::size_t i = 0; i < k; ++i) {
            const double se_pool = c.pooled_sd / std::sqrt(static_cast<double>(c.gstats[i].count));
            means.push_back(c.gstats[i].mean);
            lowers.push_back(c.gstats[i].mean - t_crit * se_pool);
            uppers.push_back(c.gstats[i].mean + t_crit * se_pool);
        }

        if (req.output_enabled("means")) {
            TableOutput t;
            t.key = "means";
            t.title = "Table of Means (" + fmt_num(conf_pct, 4) + "% Pooled Intervals)";
            t.headers = {"Level", "Count", "Mean", "Std. Dev.", "SE (pooled)", "Lower Limit", "Upper Limit"};
            for (std::size_t i = 0; i < k; ++i) {
                const double se_pool = c.pooled_sd / std::sqrt(static_cast<double>(c.gstats[i].count));
                t.rows.push_back({
                    cell_str(c.gd.labels[i]), cell_int(static_cast<int64_t>(c.gstats[i].count)),
                    cell_num(c.gstats[i].mean), cell_num(c.gstats[i].stddev),
                    cell_num(se_pool), cell_num(lowers[i]), cell_num(uppers[i])
                });
            }
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("multiple_range")) {
            out.tables.push_back(make_pairwise_table(c, method, conf_pct));
        }

        if (req.output_enabled("variance_check")) {
            TableOutput t;
            t.key = "variance_check";
            t.title = "Variance Check";
            t.headers = {"Test", "Statistic", "DF", "P-Value"};
            t.rows = {
                {cell_str("Levene's (mean)"), cell_num(c.levene.statistic),
                 cell_str(fmt_num(c.levene.df1, 4) + ", " + fmt_num(c.levene.df2, 4)), cell_num(c.levene.p_value)},
                {cell_str("Brown-Forsythe (median)"), cell_num(c.brown_forsythe.statistic),
                 cell_str(fmt_num(c.brown_forsythe.df1, 4) + ", " + fmt_num(c.brown_forsythe.df2, 4)), cell_num(c.brown_forsythe.p_value)},
                {cell_str("Bartlett's chi-squared"), cell_num(c.bartlett.statistic),
                 cell_num(c.bartlett.df1), cell_num(c.bartlett.p_value)}
            };
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("kruskal_wallis")) {
            TableOutput t;
            t.key = "kruskal_wallis";
            t.title = "Kruskal-Wallis Test";
            t.headers = {"Statistic (H)", "DF", "P-Value"};
            t.rows = {{cell_num(c.kruskal.statistic), cell_num(c.kruskal.df), cell_num(c.kruskal.p_value)}};
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("means_plot")) {
            out.plots.push_back(make_means_interval_plot(
                "means_plot", "Means and " + fmt_num(conf_pct, 4) + "% Intervals",
                c.gd.group_name, c.gd.response_name, c.gd.labels, means, lowers, uppers, c.grand_mean));
        }

        if (req.output_enabled("boxplot")) {
            out.plots.push_back(make_boxplot_spec(
                "boxplot", "Box-and-Whisker Plot", c.gd.group_name, c.gd.response_name,
                c.gd.labels, c.gd.groups));
        }

        if (req.output_enabled("resid_vs_fitted")) {
            PlotSpec rp;
            rp.key = "resid_vs_fitted";
            rp.title = "Residuals vs Fitted Values";
            rp.kind = PlotKind::Scatter;
            rp.x_label = "Fitted";
            rp.y_label = "Residual";
            PlotSeries pts;
            pts.name = "Residuals";
            pts.kind = PlotKind::Scatter;
            pts.x = c.fitted;
            pts.y = c.residuals;
            pts.row_indices = c.gd.all_rows;
            pts.color = "#2563EB";
            rp.series.push_back(std::move(pts));
            rp.ref_lines.push_back({true, 0.0, "Zero", "#64748B", "dash"});
            out.plots.push_back(std::move(rp));
        }

        if (req.output_enabled("resid_qq")) {
            auto sr = st::math::clean_and_sort(c.residuals);
            PlotSpec qp;
            qp.key = "resid_qq";
            qp.title = "Normal Probability Plot of Residuals";
            qp.kind = PlotKind::ProbabilityPlot;
            qp.x_label = "Residual";
            qp.y_label = "Normal Quantile (Z)";
            PlotSeries pts;
            pts.name = "Residuals";
            pts.kind = PlotKind::Scatter;
            pts.color = "#2563EB";
            for (std::size_t i = 0; i < sr.size(); ++i) {
                const double p = (static_cast<double>(i) + 0.5) / static_cast<double>(sr.size());
                pts.x.push_back(sr[i]);
                pts.y.push_back(st::math::normal_quantile(p));
            }
            qp.series.push_back(std::move(pts));
            out.plots.push_back(std::move(qp));
        }

        out.saveable_columns.push_back({"fitted", st::model::Column::make_numeric("FIT", c.fitted)});
        out.saveable_columns.push_back({"residuals", st::model::Column::make_numeric("RESID", c.residuals)});
        out.saveable_columns.push_back({"studentized_residuals", st::model::Column::make_numeric("SRESID", c.studentized)});

        out.scalars = {
            {"k", static_cast<double>(k)}, {"n", static_cast<double>(n)},
            {"grand_mean", c.grand_mean}, {"ss_between", c.ss_between},
            {"ss_within", c.ss_within}, {"ss_total", c.ss_total},
            {"df_between", c.df_between}, {"df_within", c.df_within},
            {"ms_between", c.ms_between}, {"ms_within", c.ms_within},
            {"f_stat", c.f_stat}, {"p_value", c.p_value},
            {"r_squared", c.r_squared}, {"adj_r_squared", c.adj_r_squared},
            {"pooled_sd", c.pooled_sd},
            {"levene_f", c.levene.statistic}, {"levene_p", c.levene.p_value},
            {"bartlett_chi2", c.bartlett.statistic}, {"bartlett_p", c.bartlett.p_value},
            {"kw_stat", c.kruskal.statistic}, {"kw_p", c.kruskal.p_value}
        };

        out.analysis_summary =
            "One-Way ANOVA (" + std::to_string(k) + " levels, N=" + std::to_string(n) +
            "): F = " + fmt_num(c.f_stat, 4) + " (p = " + fmt_pval(c.p_value) +
            "), R^2 = " + fmt_num(c.r_squared * 100.0, 4) + "%.";
        return out;
    }
};

}  // namespace

void register_compare_samples(ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<TwoSamProcedure>());
    registry.register_procedure(std::make_shared<PairedProcedure>());
    registry.register_procedure(std::make_shared<MultSamProcedure>());
    registry.register_procedure(std::make_shared<OneWayProcedure>());
}

}  // namespace st::proc::detail
