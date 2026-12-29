#include "plots_helpers.hpp"

#include "st/engine/registry.hpp"
#include "st/math/descriptive.hpp"
#include "st/math/distributions.hpp"
#include "st/math/goodness_of_fit.hpp"
#include "st/math/linalg.hpp"
#include "st/math/nonparametric.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <string>
#include <vector>

namespace st::proc {
namespace {

using namespace st::engine;
using namespace st::proc::ps;

PlotSpec normal_qq_plot(const std::string& key, const std::string& name, const std::vector<double>& x) {
    const auto s = st::math::compute_summary_stats(x);
    const auto sorted = st::math::clean_and_sort(x);
    PlotSpec p;
    p.key = key;
    p.title = "Normal Q-Q Plot: " + name;
    p.kind = PlotKind::ProbabilityPlot;
    p.x_label = "Observed";
    p.y_label = "Expected Normal";
    PlotSeries pts;
    pts.name = "Data";
    pts.kind = PlotKind::ProbabilityPlot;
    for (std::size_t i = 0; i < sorted.size(); ++i) {
        const double prob = (static_cast<double>(i) + 0.375) / (static_cast<double>(sorted.size()) + 0.25);
        pts.x.push_back(sorted[i]);
        pts.y.push_back(s.mean + s.stddev * st::math::normal_quantile(prob));
    }
    p.series.push_back(std::move(pts));
    return p;
}

PlotSpec run_plot(const std::string& key, const std::string& title, const std::string& x_label,
                  const std::string& y_label, const std::vector<double>& y, double first_x = 1.0) {
    PlotSpec p;
    p.key = key;
    p.title = title;
    p.kind = PlotKind::Line;
    p.x_label = x_label;
    p.y_label = y_label;
    PlotSeries s;
    s.name = y_label;
    s.kind = PlotKind::Line;
    s.show_line = true;
    for (std::size_t i = 0; i < y.size(); ++i) s.x.push_back(first_x + static_cast<double>(i));
    s.y = y;
    p.series.push_back(std::move(s));
    return p;
}

// ============================================================================
// 1. SNAPONESAM — One Sample Analysis SnapStat
// ============================================================================
class SnapOneSamProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("SNAPONESAM", "One Sample Analysis SnapStat", "SnapStats/One Sample Analysis", "SnapStats",
                         "Executive 1-page summary of a single sample: descriptives, CIs, t-test, normality, histogram, box plot, time sequence and normal Q-Q.",
                         {"snapstat", "one-sample", "executive"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {{"Data", "Data", InputKind::NumericColumn, true, "Sample column", {}}};
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"null_mean", "Null Mean (mu0)", OptionKind::Double, nullptr, 0, 0, false, {}, "Hypothesized mean (0 when left empty)"},
            {"confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.9, true, {}, "Confidence level"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Summary Statistics", OutputKind::Table, true, {}},
            {"tests", "Hypothesis & Normality Tests", OutputKind::Table, true, {}},
            {"histogram", "Histogram & Normal Fit", OutputKind::Plot, true, {}},
            {"probplot", "Normal Probability Plot", OutputKind::Plot, true, {}},
            {"boxplot", "Box-and-Whisker Plot", OutputKind::Plot, true, {}},
            {"sequence", "Time Sequence Plot", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto col = get_numeric_col(db, req, pick_input(req, {"Data", "X", "Y"}));
        if (!col) return col.error();
        if (col->values.size() < 3) return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need at least 3 observations.");

        const bool has_mu0 = req.options.is_object() && req.options.contains("null_mean") && !req.options["null_mean"].is_null();
        const double mu0 = req.option_double("null_mean", 0.0);
        const auto conf_r = confidence_level(req);
        if (!conf_r) return conf_r.error();
        const double conf = *conf_r;
        const double alpha = 1.0 - conf;
        const auto s = st::math::compute_summary_stats(col->values);
        const double df = static_cast<double>(s.count - 1);
        const double tcrit = st::math::t_quantile(1.0 - alpha * 0.5, df);
        const double ci_lo = s.mean - tcrit * s.std_error;
        const double ci_hi = s.mean + tcrit * s.std_error;
        const double sd_lo = s.stddev * std::sqrt(df / st::math::chi2_quantile(1.0 - alpha * 0.5, df));
        const double sd_hi = s.stddev * std::sqrt(df / st::math::chi2_quantile(alpha * 0.5, df));
        const double t_stat = t_ratio(s.mean - mu0, s.std_error, std::max(max_abs(col->values), std::abs(mu0)));
        const double t_p = st::math::t_two_sided_p(t_stat, df);
        const auto nt = normality_tests(col->values);
        const auto wx = st::math::wilcoxon_signed_rank(col->values, mu0);

        ProcedureOutput out;
        out.procedure_id = "SNAPONESAM";
        out.title = "One Sample SnapStat: " + col->name;
        out.scalars["n"] = static_cast<double>(s.count);
        out.scalars["mean"] = s.mean;
        out.scalars["stddev"] = s.stddev;
        out.scalars["median"] = s.median;
        out.scalars["ci_lower"] = ci_lo;
        out.scalars["ci_upper"] = ci_hi;
        out.scalars["t_stat"] = t_stat;
        out.scalars["p_value"] = t_p;
        out.scalars["shapiro_w"] = nt.w;
        out.scalars["shapiro_pvalue"] = nt.w_p;
        out.alert_status = (nt.w_p < alpha || nt.a2_p < alpha || (has_mu0 && t_p < alpha)) ? "warning" : "ok";
        note_dropped(out, col->missing_count);
        if (!nt.note.empty()) out.warnings.push_back(nt.note);
        if (is_constant(col->values)) out.warnings.push_back("All values are identical; the sample has zero variance.");

        TableOutput t1;
        t1.key = "summary";
        t1.title = "Summary Statistics";
        t1.headers = {"Statistic", "Value"};
        t1.rows = {
            {"Count (n)", static_cast<std::int64_t>(s.count)},
            {"Mean", s.mean}, {"Median", s.median}, {"Std. Dev.", s.stddev},
            {"Std. Error", s.std_error}, {"Minimum", s.minimum}, {"Maximum", s.maximum},
            {"Q1", s.q1}, {"Q3", s.q3}, {"Skewness", s.skewness}, {"Kurtosis", s.kurtosis},
            {fmt_num(conf * 100.0, 4) + "% CI Lower", ci_lo},
            {fmt_num(conf * 100.0, 4) + "% CI Upper", ci_hi},
            {"Std. Dev. " + fmt_num(conf * 100.0, 4) + "% CI Lower", sd_lo},
            {"Std. Dev. " + fmt_num(conf * 100.0, 4) + "% CI Upper", sd_hi}
        };
        out.tables.push_back(std::move(t1));

        TableOutput t2;
        t2.key = "tests";
        t2.title = "Hypothesis & Normality Tests";
        t2.headers = {"Test", "Statistic", "p-value", "Conclusion (alpha=" + fmt_num(alpha, 3) + ")"};
        t2.rows = {
            {"One-Sample t-test (H0: mu=" + fmt_num(mu0, 4) + ")", t_stat, t_p,
             conclude(t_p, alpha, "Reject H0", "Fail to reject H0")},
            {"Wilcoxon Signed-Rank", wx.statistic, wx.p_value,
             conclude(wx.p_value, alpha, "Reject H0", "Fail to reject H0")},
            {"Shapiro-Wilk Normality", nt.w, nt.w_p, conclude(nt.w_p, alpha, "Non-normal", "Consistent with Normal")},
            {"Anderson-Darling Normality", nt.a2_star, nt.a2_p,
             conclude(nt.a2_p, alpha, "Non-normal", "Consistent with Normal")}
        };
        out.tables.push_back(std::move(t2));

        const auto h = st::math::compute_histogram(col->values, 0);
        PlotSpec hp;
        hp.key = "histogram";
        hp.title = "Histogram: " + col->name;
        hp.kind = PlotKind::Histogram;
        hp.x_label = col->name;
        hp.y_label = "Frequency";
        PlotSeries bars;
        bars.name = "Frequency";
        bars.kind = PlotKind::Histogram;
        bars.x = h.midpoints;
        for (std::size_t c : h.counts) bars.y.push_back(static_cast<double>(c));
        hp.series.push_back(std::move(bars));
        hp.ref_lines.push_back({false, s.mean, "Mean", "#2563EB", "solid"});
        hp.ref_lines.push_back({false, mu0, "mu0", "#DC2626", "dash"});
        out.plots.push_back(std::move(hp));

        out.plots.push_back(normal_qq_plot("probplot", col->name, col->values));

        PlotSpec bp;
        bp.key = "boxplot";
        bp.title = "Box-and-Whisker Plot: " + col->name;
        bp.kind = PlotKind::BoxWhisker;
        PlotSeries box;
        box.name = col->name;
        box.kind = PlotKind::BoxWhisker;
        auto outside = make_outside_series();
        append_box_point(box, outside, 1.0, col->name, col->values);
        bp.series.push_back(std::move(box));
        if (!outside.x.empty()) bp.series.push_back(std::move(outside));
        out.plots.push_back(std::move(bp));
        out.plots.push_back(run_plot("sequence", "Time Sequence Plot: " + col->name, "Observation", col->name, col->values));

        out.analysis_summary = "Sample '" + col->name + "' has n=" + std::to_string(s.count) +
                               ", mean=" + fmt_num(s.mean, 4) + " (SD=" + fmt_num(s.stddev, 4) + "), " +
                               fmt_num(conf * 100.0, 4) + "% CI [" + fmt_num(ci_lo, 4) + ", " + fmt_num(ci_hi, 4) + "]. " +
                               "Testing H0: mu=" + fmt_num(mu0, 4) + " yields t=" + fmt_num(t_stat, 4) +
                               " (p=" + fmt_num(t_p, 4) + "): " +
                               conclude(t_p, alpha, "the null hypothesis is rejected.", "the null hypothesis is not rejected.") +
                               " Shapiro-Wilk normality p=" + fmt_num(nt.w_p, 4) +
                               ", Anderson-Darling p=" + fmt_num(nt.a2_p, 4) + ".";
        return out;
    }
};

// ============================================================================
// 2. SNAPTWOSAM — Two Sample Comparison SnapStat
// ============================================================================
class SnapTwoSamProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("SNAPTWOSAM", "Two Sample Comparison SnapStat", "SnapStats/Two Sample Comparison", "SnapStats",
                         "Executive 1-page comparison of two independent samples: Welch t-test, F-test, Levene, Mann-Whitney, and boxplots.",
                         {"snapstat", "two-sample", "comparison"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Sample1", "Sample 1", InputKind::NumericColumn, true, "First independent sample", {}},
            {"Sample2", "Sample 2", InputKind::NumericColumn, true, "Second independent sample", {}}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {{"confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.9, true, {}, "Confidence level"}};
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Sample Summaries", OutputKind::Table, true, {}},
            {"tests", "Comparison Tests", OutputKind::Table, true, {}},
            {"boxplot", "Comparison Boxplots", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto c1 = get_numeric_col(db, req, pick_input(req, {"Sample1", "Data1", "X"}));
        auto c2 = get_numeric_col(db, req, pick_input(req, {"Sample2", "Data2", "Y"}));
        if (!c1) return c1.error();
        if (!c2) return c2.error();
        if (c1->values.size() < 2 || c2->values.size() < 2) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "Both samples need at least 2 observations.");
        }

        const auto conf_r = confidence_level(req);
        if (!conf_r) return conf_r.error();
        const double conf = *conf_r;
        const double alpha = 1.0 - conf;
        const auto s1 = st::math::compute_summary_stats(c1->values);
        const auto s2 = st::math::compute_summary_stats(c2->values);
        const double n1 = static_cast<double>(s1.count);
        const double n2 = static_cast<double>(s2.count);
        const double diff = s1.mean - s2.mean;

        // Welch t-test
        const double se_w = std::sqrt(s1.variance / n1 + s2.variance / n2);
        const double magnitude = std::max(max_abs(c1->values), max_abs(c2->values));
        const double t_w = t_ratio(diff, se_w, magnitude);
        const double v1 = s1.variance / n1, v2 = s2.variance / n2;
        const double df_w = negligible_spread(se_w, magnitude)
                                ? kNaN
                                : (v1 + v2) * (v1 + v2) / (v1 * v1 / (n1 - 1.0) + v2 * v2 / (n2 - 1.0));
        const double p_w = std::isinf(t_w) ? 0.0 : st::math::t_two_sided_p(t_w, df_w);
        const double hw_w = std::isnan(df_w) ? 0.0 : st::math::t_quantile(1.0 - alpha * 0.5, df_w) * se_w;

        // F-test for variance ratio
        const bool flat1 = is_constant(c1->values), flat2 = is_constant(c2->values);
        const double f_stat = flat2 ? (flat1 ? kNaN : std::numeric_limits<double>::infinity())
                                    : (flat1 ? 0.0 : s1.variance / s2.variance);
        const double f_up = st::math::f_sf(f_stat, n1 - 1.0, n2 - 1.0);
        const double f_low = f_stat > 0.0 ? st::math::f_sf(1.0 / f_stat, n2 - 1.0, n1 - 1.0) : (f_stat == 0.0 ? 0.0 : kNaN);
        const double f_p = std::isnan(f_stat) ? kNaN : std::min(1.0, 2.0 * std::min(f_up, f_low));

        auto lev = st::math::levene_test({c1->values, c2->values}, true);
        if (flat1 && flat2) lev.f_stat = lev.p_value = kNaN;
        const auto mw = st::math::mann_whitney_u(c1->values, c2->values);

        ProcedureOutput out;
        out.procedure_id = "SNAPTWOSAM";
        out.title = "Two Sample SnapStat: " + c1->name + " vs " + c2->name;
        out.scalars["mean_diff"] = diff;
        out.scalars["t_stat"] = t_w;
        out.scalars["p_value"] = p_w;
        out.scalars["f_stat"] = f_stat;
        out.scalars["mann_whitney_p"] = mw.p_value;
        out.alert_status = p_w < alpha ? "warning" : "ok";
        note_dropped(out, c1->missing_count, c1->name);
        note_dropped(out, c2->missing_count, c2->name);
        if (flat1 || flat2) out.warnings.push_back("At least one sample has zero variance; read the t-test and F-test with care.");

        TableOutput t1;
        t1.key = "summary";
        t1.title = "Group Summaries";
        t1.headers = {"Sample", "n", "Mean", "Median", "Std. Dev.", "Min", "Max"};
        t1.rows = {
            {c1->name, static_cast<std::int64_t>(s1.count), s1.mean, s1.median, s1.stddev, s1.minimum, s1.maximum},
            {c2->name, static_cast<std::int64_t>(s2.count), s2.mean, s2.median, s2.stddev, s2.minimum, s2.maximum}
        };
        out.tables.push_back(std::move(t1));

        TableOutput t2;
        t2.key = "tests";
        t2.title = "Two-Sample Comparison Tests";
        t2.headers = {"Test", "Statistic", "df", "p-value", "Conclusion"};
        t2.rows = {
            {"Welch t-test (means)", t_w, df_w, p_w, conclude(p_w, alpha, "Different means", "No significant difference")},
            {"Mann-Whitney U (medians)", mw.statistic, std::monostate{}, mw.p_value,
             conclude(mw.p_value, alpha, "Different location", "No significant difference")},
            {"F-test (variance ratio)", f_stat, fmt_num(n1 - 1.0) + ", " + fmt_num(n2 - 1.0), f_p,
             conclude(f_p, alpha, "Unequal variances", "Consistent variances")},
            {"Brown-Forsythe / Levene", lev.f_stat, fmt_num(lev.df1) + ", " + fmt_num(lev.df2), lev.p_value,
             conclude(lev.p_value, alpha, "Unequal variances", "Consistent variances")}
        };
        t2.footnotes.push_back(fmt_num(conf * 100.0, 4) + "% CI for mean difference: [" +
                               fmt_num(diff - hw_w, 4) + ", " + fmt_num(diff + hw_w, 4) + "]");
        out.tables.push_back(std::move(t2));

        PlotSpec p;
        p.key = "boxplot";
        p.title = "Comparison Boxplots";
        p.kind = PlotKind::BoxWhisker;
        PlotSeries box;
        box.name = "Samples";
        box.kind = PlotKind::BoxWhisker;
        auto outside = make_outside_series();
        append_box_point(box, outside, 1.0, c1->name, c1->values);
        append_box_point(box, outside, 2.0, c2->name, c2->values);
        p.series.push_back(std::move(box));
        if (!outside.x.empty()) p.series.push_back(std::move(outside));
        out.plots.push_back(std::move(p));

        out.analysis_summary = "Comparing '" + c1->name + "' (mean=" + fmt_num(s1.mean, 4) +
                               ") vs '" + c2->name + "' (mean=" + fmt_num(s2.mean, 4) +
                               "): difference = " + fmt_num(diff, 4) + ", Welch t=" + fmt_num(t_w, 4) +
                               " (p=" + fmt_num(p_w, 4) + "). " +
                               conclude(p_w, alpha, "There is a statistically significant", "There is no statistically significant") +
                               (std::isnan(p_w) ? ": both samples are constant and equal." : " difference in means at alpha=" + fmt_num(alpha, 3) + ".");
        return out;
    }
};

// ============================================================================
// 3. SNAPPAIREDSAM — Paired Sample Comparison SnapStat
// ============================================================================
class SnapPairedSamProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("SNAPPAIREDSAM", "Paired Sample Comparison SnapStat", "SnapStats/Paired Sample Comparison", "SnapStats",
                         "Executive 1-page analysis of paired differences: paired t-test, Wilcoxon signed-rank, normality, and difference plot.",
                         {"snapstat", "paired", "before-after"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Sample1", "Sample 1 (Before)", InputKind::NumericColumn, true, "First paired measurement", {}},
            {"Sample2", "Sample 2 (After)", InputKind::NumericColumn, true, "Second paired measurement", {}}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {{"confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.9, true, {}, "Confidence level"}};
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Difference Summary", OutputKind::Table, true, {}},
            {"tests", "Paired Tests", OutputKind::Table, true, {}},
            {"plot", "Paired Differences Plot", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto mn = get_multi_numeric(db, req, {pick_input(req, {"Sample1", "Before", "X"}),
                                              pick_input(req, {"Sample2", "After", "Y"})});
        if (!mn) return mn.error();
        const std::size_t n = mn->row_indices.size();
        if (n < 3) return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need at least 3 paired observations.");

        std::vector<double> diffs(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) diffs[i] = mn->cols[0][i] - mn->cols[1][i];
        const auto sd = st::math::compute_summary_stats(diffs);
        const auto conf_r = confidence_level(req);
        if (!conf_r) return conf_r.error();
        const double conf = *conf_r;
        const double alpha = 1.0 - conf;
        const double df = static_cast<double>(n - 1);
        const double t_stat = t_ratio(sd.mean, sd.std_error, std::max(max_abs(mn->cols[0]), max_abs(mn->cols[1])));
        const double t_p = st::math::t_two_sided_p(t_stat, df);
        const double hw = st::math::t_quantile(1.0 - alpha * 0.5, df) * sd.std_error;
        const auto wx = st::math::wilcoxon_signed_rank(diffs, 0.0);
        const auto sw = normality_tests(diffs);
        const double r = pearson_or_nan(mn->cols[0], mn->cols[1]);

        ProcedureOutput out;
        out.procedure_id = "SNAPPAIREDSAM";
        out.title = "Paired Sample SnapStat: " + mn->names[0] + " - " + mn->names[1];
        out.scalars["n"] = static_cast<double>(n);
        out.scalars["mean_diff"] = sd.mean;
        out.scalars["t_stat"] = t_stat;
        out.scalars["p_value"] = t_p;
        out.scalars["corr"] = r;
        out.alert_status = t_p < alpha ? "warning" : "ok";
        note_dropped(out, mn->dropped_rows, "incomplete pairs");
        if (!sw.note.empty()) out.warnings.push_back(sw.note);
        if (std::isinf(t_stat)) out.warnings.push_back("All paired differences are identical; the t statistic is infinite.");

        TableOutput t1;
        t1.key = "summary";
        t1.title = "Paired Difference Statistics";
        t1.headers = {"Metric", "Value"};
        t1.rows = {
            {"Pairs (n)", static_cast<std::int64_t>(n)},
            {"Mean Difference", sd.mean}, {"Std. Dev. (Diff)", sd.stddev},
            {"Median Difference", sd.median},
            {fmt_num(conf * 100.0, 4) + "% CI Lower", sd.mean - hw},
            {fmt_num(conf * 100.0, 4) + "% CI Upper", sd.mean + hw},
            {"Pair Correlation (r)", r}
        };
        out.tables.push_back(std::move(t1));

        TableOutput t2;
        t2.key = "tests";
        t2.title = "Paired Hypothesis & Normality Tests";
        t2.headers = {"Test", "Statistic", "p-value", "Conclusion"};
        t2.rows = {
            {"Paired t-test (H0: mu_d=0)", t_stat, t_p, conclude(t_p, alpha, "Significant difference", "No significant difference")},
            {"Wilcoxon Signed-Rank", wx.statistic, wx.p_value, conclude(wx.p_value, alpha, "Significant shift", "No significant shift")},
            {"Shapiro-Wilk (on diffs)", sw.w, sw.w_p, conclude(sw.w_p, alpha, "Non-normal diffs", "Consistent with Normal")}
        };
        out.tables.push_back(std::move(t2));

        PlotSpec p;
        p.key = "plot";
        p.title = "Paired Differences (" + mn->names[0] + " - " + mn->names[1] + ")";
        p.kind = PlotKind::Scatter;
        p.x_label = "Pair Index";
        p.y_label = "Difference";
        PlotSeries s;
        s.name = "Difference";
        for (std::size_t i = 0; i < n; ++i) s.x.push_back(static_cast<double>(i + 1));
        s.y = diffs;
        p.series.push_back(std::move(s));
        p.ref_lines.push_back({true, 0.0, "Zero", "#DC2626", "dash"});
        p.ref_lines.push_back({true, sd.mean, "Mean Diff", "#2563EB", "solid"});
        out.plots.push_back(std::move(p));

        out.analysis_summary = "Paired analysis (n=" + std::to_string(n) + "): mean difference = " +
                               fmt_num(sd.mean, 4) + ", t=" + fmt_num(t_stat, 4) + ", p=" + fmt_num(t_p, 4) + ".";
        return out;
    }
};

// ============================================================================
// 4. SNAPMULTSAM — Multiple Sample Comparison SnapStat
// ============================================================================
class SnapMultSamProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("SNAPMULTSAM", "Multiple Sample Comparison SnapStat", "SnapStats/Multiple Sample Comparison", "SnapStats",
                         "Executive 1-page comparison of k >= 2 samples: one-way ANOVA, Kruskal-Wallis, Levene, Bartlett, and boxplots.",
                         {"snapstat", "anova", "multiple-sample"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Data Columns", InputKind::NumericColumnList, true, "Two or more sample columns (or one + Group)", {}},
            {"Group", "Group Column", InputKind::AnyColumn, false, "Optional grouping column", {}}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {{"confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.9, true, {}, "Confidence level"}};
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Group Statistics", OutputKind::Table, true, {}},
            {"anova", "ANOVA & Nonparametric Tests", OutputKind::Table, true, {}},
            {"boxplot", "Multiple Sample Boxplots", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        const auto dlist = pick_input_list(req, {"Data", "Columns", "Samples"});
        const auto gname = pick_input(req, {"Group", "Factor"});
        const auto conf_r = confidence_level(req);
        if (!conf_r) return conf_r.error();
        const double conf = *conf_r;
        const double alpha = 1.0 - conf;
        std::size_t missing = 0;
        std::vector<std::string> names;
        std::vector<std::vector<double>> grps;
        if (!gname.empty() && dlist.size() == 1) {
            auto gd = get_grouped_numeric(db, req, dlist[0], gname);
            if (!gd) return gd.error();
            missing = gd->missing_count;
            for (const auto& k : gd->order) {
                names.push_back(k);
                grps.push_back(gd->groups.at(k));
            }
        } else {
            for (const auto& cn : dlist) {
                auto c = get_numeric_col(db, req, cn);
                if (!c) return c.error();
                missing += c->missing_count;
                if (!c->values.empty()) {
                    names.push_back(c->name);
                    grps.push_back(c->values);
                }
            }
        }
        if (grps.size() < 2) return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need at least 2 groups.");

        const auto anova = compute_one_way_anova(grps);
        const auto kw = st::math::kruskal_wallis(grps);
        auto lev = st::math::levene_test(grps, true);
        const auto bart = st::math::bartlett_test(grps);
        if (std::all_of(grps.begin(), grps.end(), [](const auto& g) { return is_constant(g); })) {
            lev.f_stat = lev.p_value = kNaN;
        }

        ProcedureOutput out;
        out.procedure_id = "SNAPMULTSAM";
        out.title = "Multiple Sample SnapStat";
        out.scalars["k_groups"] = static_cast<double>(grps.size());
        out.scalars["f_stat"] = anova.f_stat;
        out.scalars["p_value"] = anova.p_value;
        out.scalars["kruskal_p"] = kw.p_value;
        out.alert_status = anova.p_value < alpha ? "warning" : "ok";
        note_dropped(out, missing);
        if (std::isinf(anova.f_stat)) out.warnings.push_back("There is no variation within the groups; F is infinite.");
        if (std::isnan(anova.f_stat)) out.warnings.push_back("ANOVA is not computable: it needs variation and at least one group with 2 or more values.");

        TableOutput t1;
        t1.key = "summary";
        t1.title = "Group Summaries";
        t1.headers = {"Group", "n", "Mean", "Median", "Std. Dev.", "IQR"};
        PlotSpec p;
        p.key = "boxplot";
        p.title = "Multiple Sample Boxplots";
        p.kind = PlotKind::BoxWhisker;
        PlotSeries box;
        box.name = "Groups";
        box.kind = PlotKind::BoxWhisker;
        auto outside = make_outside_series();
        for (std::size_t i = 0; i < grps.size(); ++i) {
            const auto s = st::math::compute_summary_stats(grps[i]);
            t1.rows.push_back({names[i], static_cast<std::int64_t>(s.count), s.mean, s.median, s.stddev, s.iqr});
            append_box_point(box, outside, static_cast<double>(i + 1), names[i], grps[i]);
        }
        p.series.push_back(std::move(box));
        if (!outside.x.empty()) p.series.push_back(std::move(outside));
        out.tables.push_back(std::move(t1));

        TableOutput t2;
        t2.key = "anova";
        t2.title = "ANOVA & Homogeneity Tests";
        t2.headers = {"Test", "Statistic", "p-value", "Conclusion (alpha=" + fmt_num(alpha, 3) + ")"};
        t2.rows = {
            {"One-Way ANOVA F-test", anova.f_stat, anova.p_value, conclude(anova.p_value, alpha, "Means differ", "No significant difference")},
            {"Kruskal-Wallis H-test", kw.statistic, kw.p_value, conclude(kw.p_value, alpha, "Medians differ", "No significant difference")},
            {"Levene / Brown-Forsythe", lev.f_stat, lev.p_value, conclude(lev.p_value, alpha, "Unequal variances", "Homogeneous variances")},
            {"Bartlett's Test", bart.statistic, bart.p_value, conclude(bart.p_value, alpha, "Unequal variances", "Homogeneous variances")}
        };
        out.tables.push_back(std::move(t2));
        out.plots.push_back(std::move(p));

        out.analysis_summary = "Multiple sample comparison across " + std::to_string(grps.size()) +
                               " groups: ANOVA F=" + fmt_num(anova.f_stat, 4) +
                               " (p=" + fmt_num(anova.p_value, 4) + "), Kruskal-Wallis p=" + fmt_num(kw.p_value, 4) + ".";
        return out;
    }
};

// ============================================================================
// 5. SNAPCURVEFIT — Curve Fitting SnapStat
// ============================================================================
class SnapCurveFitProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("SNAPCURVEFIT", "Curve Fitting SnapStat", "SnapStats/Curve Fitting", "SnapStats",
                         "Executive 1-page curve fitting summary ranking up to 10 candidate regression models by R-squared.",
                         {"snapstat", "curvefit", "regression"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Y Variable", InputKind::NumericColumn, true, "Dependent variable", {}},
            {"X", "X Variable", InputKind::NumericColumn, true, "Independent variable", {}}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"models", "Model Ranking", OutputKind::Table, true, {}},
            {"plot", "Best Fit Curve", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto mn = get_multi_numeric(db, req, {pick_input(req, {"X"}), pick_input(req, {"Y", "Data"})});
        if (!mn) return mn.error();
        if (mn->row_indices.size() < 4) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need at least 4 (X,Y) pairs.");
        }
        if (is_constant(mn->cols[0])) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "X is constant; no curve can be fitted.");
        }
        if (is_constant(mn->cols[1])) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "Y is constant; there is no variability to explain.");
        }
        const auto models = fit_curve_library(mn->cols[0], mn->cols[1]);
        if (models.empty()) return st::core::make_error(st::core::ErrorCode::ConvergenceFailed, "No candidate models succeeded.");
        const auto& best = models.front();

        ProcedureOutput out;
        out.procedure_id = "SNAPCURVEFIT";
        out.title = "Curve Fitting SnapStat: " + mn->names[1] + " vs " + mn->names[0];
        out.scalars["best_r_squared"] = best.r_squared;
        out.scalars["best_rmse"] = best.rmse;
        out.scalars["n_models"] = static_cast<double>(models.size());

        TableOutput tbl;
        tbl.key = "models";
        tbl.title = "Candidate Model Comparison (Ranked by R-Squared)";
        tbl.headers = {"Model", "R-Squared (%)", "Adj. R^2 (%)", "RMSE", "F-stat", "p-value", "Equation"};
        for (const auto& m : models) {
            tbl.rows.push_back({m.model_name, 100.0 * m.r_squared, 100.0 * m.adj_r_squared,
                                m.rmse, m.f_stat, m.p_value, m.equation});
        }
        out.tables.push_back(std::move(tbl));

        // Sort (x, fitted) by x for smooth line rendering.
        std::vector<std::pair<double, double>> fit_pts;
        for (std::size_t i = 0; i < mn->cols[0].size(); ++i) {
            fit_pts.emplace_back(mn->cols[0][i], best.fitted[i]);
        }
        std::sort(fit_pts.begin(), fit_pts.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

        PlotSpec p;
        p.key = "plot";
        p.title = "Best Model: " + best.model_name + " (R^2 = " + fmt_num(100.0 * best.r_squared, 4) + "%)";
        p.kind = PlotKind::Scatter;
        p.x_label = mn->names[0];
        p.y_label = mn->names[1];
        PlotSeries obs;
        obs.name = "Observed";
        obs.x = mn->cols[0];
        obs.y = mn->cols[1];
        PlotSeries line;
        line.name = best.model_name;
        line.kind = PlotKind::Line;
        line.show_markers = false;
        line.show_line = true;
        line.color = "#DC2626";
        for (const auto& [xv, yv] : fit_pts) {
            line.x.push_back(xv);
            line.y.push_back(yv);
        }
        p.series.push_back(std::move(obs));
        p.series.push_back(std::move(line));
        out.plots.push_back(std::move(p));

        out.analysis_summary = "Best fitting model among " + std::to_string(models.size()) + " candidates is " +
                               best.model_name + " (" + best.equation + "), explaining " +
                               fmt_num(100.0 * best.r_squared, 4) + "% of variability (RMSE = " + fmt_num(best.rmse, 4) + ").";
        return out;
    }
};

// ============================================================================
// 6. SNAPCAPABILITY — Capability Assessment SnapStat
// ============================================================================
class SnapCapabilityProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("SNAPCAPABILITY", "Capability Assessment SnapStat", "SnapStats/Capability Assessment", "SnapStats",
                         "Executive 1-page process capability assessment: Cp, Cpk, Pp, Ppk, Cpm, PPM defectives, normality, and spec histogram.",
                         {"snapstat", "capability", "cpk", "spc"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {{"Data", "Data", InputKind::NumericColumn, true, "Process measurements", {}}};
    }
    std::vector<OptionSpec> options() const override {
        return spec_limit_options();
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"indices", "Capability Indices", OutputKind::Table, true, {}},
            {"plot", "Capability Histogram", OutputKind::Plot, true, {}},
            {"xchart", "X or X-bar Chart", OutputKind::Plot, true, {}},
            {"rchart", "MR(2) or R Chart", OutputKind::Plot, true, {}},
            {"probplot", "Normal Probability Plot", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto col = get_numeric_col(db, req, pick_input(req, {"Data", "X", "Y"}));
        if (!col) return col.error();
        if (col->values.size() < 3) return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need at least 3 observations.");

        const auto lim = read_spec_limits(req);
        if (!lim) return lim.error();
        const int sg = lim->subgroup_size;
        const auto m = compute_capability(col->values, lim->has_lsl, lim->lsl, lim->has_usl, lim->usl,
                                          lim->has_target, lim->target, sg, col->row_indices);
        const auto nt = normality_tests(col->values);

        ProcedureOutput out;
        out.procedure_id = "SNAPCAPABILITY";
        out.title = "Capability SnapStat: " + col->name;
        out.scalars["cp"] = m.cp;
        out.scalars["cpk"] = m.cpk;
        out.scalars["pp"] = m.pp;
        out.scalars["ppk"] = m.ppk;
        out.scalars["cpm"] = m.cpm;
        out.scalars["ppm_total"] = m.ppm_total;
        out.scalars["sigma_within"] = m.sigma_within;
        out.scalars["sigma_overall"] = m.sigma_overall;
        out.alert_status = std::isnan(m.cpk) ? "warning" : (m.cpk < 1.0 ? "alert" : (m.cpk < 1.33 ? "warning" : "ok"));
        note_dropped(out, col->missing_count);
        if (is_constant(col->values)) {
            out.warnings.push_back("The data have no variation; capability indices are not computable.");
        } else if (std::isnan(m.sigma_within)) {
            out.warnings.push_back("No subgroup holds 2 or more values; short-term sigma, Cp and Cpk are not computable.");
        }
        if (!nt.note.empty()) out.warnings.push_back(nt.note);
        if (nt.w_p < 0.05 || nt.a2_p < 0.05) out.warnings.push_back("The data do not look normal; PPM estimates and indices assume a normal distribution.");

        TableOutput tbl;
        tbl.key = "indices";
        tbl.title = "Process Capability Indices";
        tbl.headers = {"Metric", "Value"};
        tbl.rows = {
            {"Count (n)", static_cast<std::int64_t>(m.n)},
            {"Mean", m.mean}, {"Sigma (Within)", m.sigma_within}, {"Sigma (Overall)", m.sigma_overall},
            {"Cp", m.cp}, {"Cpk", m.cpk}, {"Pp", m.pp}, {"Ppk", m.ppk}, {"Cpm", m.cpm},
            {"Est. PPM Below LSL", m.ppm_below}, {"Est. PPM Above USL", m.ppm_above},
            {"Est. Total PPM", m.ppm_total}, {"Observed % Out of Spec", m.pct_oob_obs},
            {"Sigma Level (Z bench)", m.z_bench},
            {"Shapiro-Wilk p-value", nt.w_p}
        };
        out.tables.push_back(std::move(tbl));

        const auto h = st::math::compute_histogram(col->values, 0);
        PlotSpec p;
        p.key = "plot";
        p.title = "Capability Histogram: " + col->name;
        p.kind = PlotKind::Histogram;
        p.x_label = col->name;
        p.y_label = "Frequency";
        PlotSeries bars;
        bars.name = "Observed";
        bars.kind = PlotKind::Histogram;
        bars.x = h.midpoints;
        for (std::size_t c : h.counts) bars.y.push_back(static_cast<double>(c));
        p.series.push_back(std::move(bars));
        if (lim->has_lsl) p.ref_lines.push_back({false, lim->lsl, "LSL", "#DC2626", "dash"});
        if (lim->has_usl) p.ref_lines.push_back({false, lim->usl, "USL", "#DC2626", "dash"});
        p.ref_lines.push_back({false, m.mean, "Mean", "#2563EB", "solid"});
        if (lim->has_target) p.ref_lines.push_back({false, lim->target, "Nominal", "#16A34A", "dash"});
        out.plots.push_back(std::move(p));
        add_control_charts(out, *col, m, sg);
        out.plots.push_back(normal_qq_plot("probplot", col->name, col->values));

        out.analysis_summary = "Process capability for '" + col->name + "': Cp=" + fmt_num(m.cp, 3) +
                               ", Cpk=" + fmt_num(m.cpk, 3) + ", Ppk=" + fmt_num(m.ppk, 3) +
                               ", estimated total defects = " + fmt_num(m.ppm_total, 4) + " PPM.";
        return out;
    }

private:
    static void add_control_charts(ProcedureOutput& out, const NumCol& col, const CapabilityMetrics& m, int sg) {
        std::vector<double> centre, spread;
        const bool individuals = sg == 1;
        if (individuals) {
            centre = col.values;
            for (std::size_t i = 1; i < col.values.size(); ++i) spread.push_back(std::abs(col.values[i] - col.values[i - 1]));
        } else {
            std::map<std::size_t, std::vector<double>> blocks;
            for (std::size_t i = 0; i < col.values.size(); ++i) {
                blocks[col.row_indices[i] / static_cast<std::size_t>(sg)].push_back(col.values[i]);
            }
            for (const auto& [id, v] : blocks) {
                (void)id;
                // Limits below hold for complete subgroups only.
                if (v.size() != static_cast<std::size_t>(sg)) continue;
                const auto s = st::math::compute_summary_stats(v);
                centre.push_back(s.mean);
                spread.push_back(s.range);
            }
        }
        if (centre.empty()) return;
        auto xc = run_plot("xchart", individuals ? "X Chart: " + col.name : "X-bar Chart: " + col.name,
                           individuals ? "Observation" : "Subgroup", col.name, centre);
        xc.ref_lines.push_back({true, m.mean, "Mean", "#2563EB", "solid"});
        if (m.sigma_within > 0.0) {
            const double hw = 3.0 * m.sigma_within / std::sqrt(static_cast<double>(sg));
            xc.ref_lines.push_back({true, m.mean + hw, "UCL", "#DC2626", "dash"});
            xc.ref_lines.push_back({true, m.mean - hw, "LCL", "#DC2626", "dash"});
        }
        out.plots.push_back(std::move(xc));
        if (spread.empty()) return;
        auto rc = run_plot("rchart", individuals ? "MR(2) Chart: " + col.name : "R Chart: " + col.name,
                           individuals ? "Observation" : "Subgroup", individuals ? "Moving Range" : "Range", spread,
                           individuals ? 2.0 : 1.0);
        const double rbar = std::accumulate(spread.begin(), spread.end(), 0.0) / static_cast<double>(spread.size());
        rc.ref_lines.push_back({true, rbar, individuals ? "MR-bar" : "R-bar", "#2563EB", "solid"});
        if (individuals) {
            // D4 for n = 2 from the exact moments of the range of two normals: d2 = 2/sqrt(pi), d3 = sqrt(2 - 4/pi).
            const double d2 = 2.0 / std::sqrt(kPi), d3 = std::sqrt(2.0 - 4.0 / kPi);
            rc.ref_lines.push_back({true, rbar * (1.0 + 3.0 * d3 / d2), "UCL", "#DC2626", "dash"});
        }
        out.plots.push_back(std::move(rc));
    }
};

// ============================================================================
// 7. SNAPGAGERR — Gage R&R SnapStat (Crossed ANOVA / Range Method)
// ============================================================================
class SnapGageRrProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("SNAPGAGERR", "Gage R&R SnapStat", "SnapStats/Gage R&R", "SnapStats",
                         "Executive 1-page measurement system analysis (MSA) decomposing Repeatability, Reproducibility, and Part-to-Part variance.",
                         {"snapstat", "gagerr", "msa", "spc"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Measurement", "Measurement", InputKind::NumericColumn, true, "Measured response", {}},
            {"Part", "Part", InputKind::AnyColumn, true, "Part identifier", {}},
            {"Operator", "Operator", InputKind::AnyColumn, true, "Operator identifier", {}}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"components", "Variance Components", OutputKind::Table, true, {}},
            {"plot", "Gage R&R Breakdown", OutputKind::Plot, true, {}},
            {"rrplot", "R&R Plot (by Part and Operator)", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        const auto mname = pick_input(req, {"Measurement", "Data", "Response", "Y"});
        const auto pname = pick_input(req, {"Part", "Parts"});
        const auto oname = pick_input(req, {"Operator", "Operators", "Appraiser"});
        const auto* mc = db.resolve_column(mname);
        const auto* pc = db.resolve_column(pname);
        const auto* oc = db.resolve_column(oname);
        if (!mc || !pc || !oc) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Missing Measurement, Part, or Operator column.");

        struct Obs { std::string part; std::string op; double val; };
        std::vector<Obs> obs;
        std::map<std::string, std::vector<double>> by_part, by_op;
        std::map<std::pair<std::string, std::string>, std::vector<double>> by_cell;
        const std::size_t nr = std::min({mc->size(), pc->size(), oc->size()});
        std::size_t dropped = 0;
        std::vector<std::string> part_order;
        double grand_sum = 0.0;
        for (std::size_t r = 0; r < nr; ++r) {
            if (req.is_row_excluded(r)) continue;
            const double v = mc->as_double(r);
            if (!st::core::is_finite_data(v) || pc->is_missing(r) || oc->is_missing(r)) {
                ++dropped;
                continue;
            }
            const std::string pt = pc->as_string(r);
            const std::string op = oc->as_string(r);
            obs.push_back({pt, op, v});
            if (by_part.find(pt) == by_part.end()) part_order.push_back(pt);
            by_part[pt].push_back(v);
            by_op[op].push_back(v);
            by_cell[{pt, op}].push_back(v);
            grand_sum += v;
        }
        const std::size_t p_cnt = by_part.size();
        const std::size_t o_cnt = by_op.size();
        if (obs.size() < 4 || p_cnt < 2 || o_cnt < 2) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need >=2 parts, >=2 operators, and >=4 observations.");
        }
        const std::size_t reps = by_cell.begin()->second.size();
        const bool balanced = by_cell.size() == p_cnt * o_cnt &&
                              std::all_of(by_cell.begin(), by_cell.end(), [&](const auto& c) { return c.second.size() == reps; });
        if (!balanced) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "The study must be balanced: every operator must measure every part the same number of times.");
        }
        if (reps < 2) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "Repeatability cannot be estimated: each operator must measure each part at least twice.");
        }
        const double grand_mean = grand_sum / static_cast<double>(obs.size());
        const double n_rep = static_cast<double>(obs.size()) / static_cast<double>(p_cnt * o_cnt);

        double ss_part = 0.0, ss_op = 0.0, ss_equip = 0.0, ss_tot = 0.0;
        for (const auto& [k, vals] : by_part) {
            (void)k;
            double s = 0.0; for (double v : vals) s += v;
            const double m = s / static_cast<double>(vals.size());
            ss_part += static_cast<double>(vals.size()) * (m - grand_mean) * (m - grand_mean);
        }
        for (const auto& [k, vals] : by_op) {
            (void)k;
            double s = 0.0; for (double v : vals) s += v;
            const double m = s / static_cast<double>(vals.size());
            ss_op += static_cast<double>(vals.size()) * (m - grand_mean) * (m - grand_mean);
        }
        for (const auto& [k, vals] : by_cell) {
            (void)k;
            double s = 0.0; for (double v : vals) s += v;
            const double m = s / static_cast<double>(vals.size());
            for (double v : vals) ss_equip += (v - m) * (v - m);
        }
        for (const auto& o : obs) ss_tot += (o.val - grand_mean) * (o.val - grand_mean);

        const double ss_int = std::max(0.0, ss_tot - ss_part - ss_op - ss_equip);
        const double df_part = static_cast<double>(p_cnt - 1);
        const double df_op = static_cast<double>(o_cnt - 1);
        const double df_int = df_part * df_op;
        const double df_equip = static_cast<double>(obs.size() - by_cell.size());

        const double ms_part = ss_part / df_part;
        const double ms_op = ss_op / df_op;
        const double ms_int = df_int > 0.0 ? ss_int / df_int : 0.0;
        const double ms_equip = ss_equip / df_equip;

        const double var_repeat = std::max(0.0, ms_equip);
        const double var_int = n_rep > 0.0 ? std::max(0.0, (ms_int - ms_equip) / n_rep) : 0.0;
        const double var_op = (p_cnt > 0 && n_rep > 0.0) ? std::max(0.0, (ms_op - ms_int) / (static_cast<double>(p_cnt) * n_rep)) : 0.0;
        const double var_reprod = var_op + var_int;
        const double var_grr = var_repeat + var_reprod;
        const double var_part = (o_cnt > 0 && n_rep > 0.0) ? std::max(0.0, (ms_part - ms_int) / (static_cast<double>(o_cnt) * n_rep)) : 0.0;
        const double var_total = var_grr + var_part;
        double largest = 0.0;
        for (const auto& o : obs) largest = std::max(largest, std::abs(o.val));
        if (negligible_spread(std::sqrt(var_total), largest)) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "The measurements have no estimable variation; Gage R&R is not computable.");
        }

        const double pct_grr_var = 100.0 * var_grr / var_total;
        const double pct_grr_sv = 100.0 * std::sqrt(var_grr / var_total);
        const double ndc = negligible_spread(std::sqrt(var_grr), largest)
                               ? kNaN
                               : std::max(1.0, std::floor(1.41 * std::sqrt(var_part / var_grr)));

        ProcedureOutput out;
        out.procedure_id = "SNAPGAGERR";
        out.title = "Gage R&R SnapStat: " + mc->name;
        out.scalars["var_repeatability"] = var_repeat;
        out.scalars["var_reproducibility"] = var_reprod;
        out.scalars["var_part_to_part"] = var_part;
        out.scalars["pct_grr_var"] = pct_grr_var;
        out.scalars["pct_grr_study_var"] = pct_grr_sv;
        out.scalars["ndc"] = ndc;
        out.alert_status = pct_grr_sv > 30.0 ? "alert" : (pct_grr_sv > 10.0 ? "warning" : "ok");

        note_dropped(out, dropped);
        if (std::isnan(ndc)) out.warnings.push_back("No measurement variation was observed; the number of distinct categories is not computable.");

        TableOutput tbl;
        tbl.key = "components";
        tbl.title = "Gage R&R Variance Components";
        tbl.headers = {"Source", "Variance", "% Contribution", "Std. Dev.", "% Study Var."};
        auto add_row = [&](const std::string& label, double v) {
            tbl.rows.push_back({label, v, 100.0 * v / var_total, std::sqrt(v), 100.0 * std::sqrt(v / var_total)});
        };
        add_row("Total Gage R&R", var_grr);
        add_row("  Repeatability (EV)", var_repeat);
        add_row("  Reproducibility (AV)", var_reprod);
        add_row("    Operator", var_op);
        add_row("    Operator x Part", var_int);
        add_row("Part-to-Part (PV)", var_part);
        add_row("Total Variation (TV)", var_total);
        tbl.footnotes.push_back("Number of Distinct Categories (ndc) = " + fmt_num(ndc, 4));
        out.tables.push_back(std::move(tbl));

        PlotSpec p;
        p.key = "plot";
        p.title = "Components of Variation (% Contribution)";
        p.kind = PlotKind::Bar;
        p.x_label = "Component";
        p.y_label = "% Variance Contribution";
        PlotSeries s;
        s.name = "% Contribution";
        s.kind = PlotKind::Bar;
        s.x = {1, 2, 3, 4};
        s.y = {100.0 * var_grr / var_total, 100.0 * var_repeat / var_total,
               100.0 * var_reprod / var_total, 100.0 * var_part / var_total};
        s.labels = {"Total GRR", "Repeatability", "Reproducibility", "Part-to-Part"};
        p.series.push_back(std::move(s));
        out.plots.push_back(std::move(p));

        PlotSpec rr;
        rr.key = "rrplot";
        rr.title = "R&R Plot: " + mc->name;
        rr.kind = PlotKind::Scatter;
        rr.x_label = pc->name;
        rr.y_label = mc->name;
        std::map<std::string, double> part_pos;
        for (std::size_t i = 0; i < part_order.size(); ++i) part_pos[part_order[i]] = static_cast<double>(i + 1);
        std::map<std::string, PlotSeries> per_op;
        for (const auto& o : obs) {
            auto& ser = per_op[o.op];
            ser.x.push_back(part_pos[o.part]);
            ser.y.push_back(o.val);
            ser.labels.push_back(o.part);
        }
        std::size_t oi = 0;
        for (auto& [op, ser] : per_op) {
            ser.name = op;
            ser.color = palette_color(oi);
            // Operators sit side by side at each part position.
            const double shift = 0.5 * ((static_cast<double>(oi) + 0.5) / static_cast<double>(per_op.size()) - 0.5);
            for (double& xv : ser.x) xv += shift;
            ++oi;
            rr.series.push_back(std::move(ser));
        }
        out.plots.push_back(std::move(rr));

        out.analysis_summary = "Gage R&R accounts for " + fmt_num(pct_grr_sv, 4) +
                               "% of study variation (" + fmt_num(pct_grr_var, 4) +
                               "% of variance; ndc = " + fmt_num(ndc, 3) + "). System is " +
                               (pct_grr_sv < 10.0 ? "acceptable." : (pct_grr_sv <= 30.0 ? "marginally acceptable." : "unacceptable — improvement needed."));
        return out;
    }
};

}  // namespace

void register_snapstats_procedures(st::engine::ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<SnapOneSamProc>());
    registry.register_procedure(std::make_shared<SnapTwoSamProc>());
    registry.register_procedure(std::make_shared<SnapPairedSamProc>());
    registry.register_procedure(std::make_shared<SnapMultSamProc>());
    registry.register_procedure(std::make_shared<SnapCurveFitProc>());
    registry.register_procedure(std::make_shared<SnapCapabilityProc>());
    registry.register_procedure(std::make_shared<SnapGageRrProc>());
}

}  // namespace st::proc
