// =============================================================================
//  compare_samples.cpp — TWOSAM, PAIRED, MULTSAM, ONEWAY
// =============================================================================

#include "compare_common.hpp"

#include "st/math/rng.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace st::proc::cmp_detail {
namespace {

using namespace st::engine;

// Wald-Wolfowitz runs test: few runs of sample numbers in the sorted, combined data mean different populations.
struct RunsLine {
    double runs{kNaN};
    double p_exact{kNaN};  // only when both samples have at most 100 values
    double z{kNaN};
    double p_z{kNaN};
    double z_cc{kNaN};
    double p_z_cc{kNaN};
};

struct RunsTest {
    double cross_ties{0.0};  // pairs of equal values, one from each sample
    bool simulated{false};
    RunsLine least, most, average;
};

class RunsDistribution {
public:
    RunsDistribution(double n1, double n2) {
        const double n = n1 + n2;
        const double twice = 2.0 * n1 * n2;
        mean_ = twice / n + 1.0;
        sd_ = std::sqrt(twice * (twice - n) / (n * n * (n - 1.0)));
        if (n1 > 100.0 || n2 > 100.0) return;
        auto choose = [](double a, double b) {
            return (b < 0.0 || b > a) ? 0.0 : std::exp(std::lgamma(a + 1.0) - std::lgamma(b + 1.0) - std::lgamma(a - b + 1.0));
        };
        const double all = choose(n, n1);
        cdf_.assign(2, 0.0);
        for (int r = 2; r <= static_cast<int>(n); ++r) {
            const double k = std::floor(r / 2.0);
            const double ways = (r % 2 == 0)
                ? 2.0 * choose(n1 - 1.0, k - 1.0) * choose(n2 - 1.0, k - 1.0)
                : choose(n1 - 1.0, k) * choose(n2 - 1.0, k - 1.0) + choose(n2 - 1.0, k) * choose(n1 - 1.0, k - 1.0);
            cdf_.push_back(std::min(1.0, cdf_.back() + ways / all));
        }
    }

    [[nodiscard]] RunsLine line(double runs) const {
        RunsLine out;
        out.runs = runs;
        if (!cdf_.empty()) out.p_exact = cdf_[std::min(static_cast<std::size_t>(runs), cdf_.size() - 1)];
        out.z = (runs - mean_) / sd_;
        out.z_cc = (runs + 0.5 - mean_) / sd_;
        out.p_z = st::math::normal_cdf(out.z);
        out.p_z_cc = st::math::normal_cdf(out.z_cc);
        return out;
    }

private:
    double mean_{0.0};
    double sd_{1.0};
    std::vector<double> cdf_;
};

RunsTest wald_wolfowitz(const std::vector<double>& x1, const std::vector<double>& x2, int iterations,
                        std::uint64_t seed, st::core::JobContext& job) {
    // Distinct values in order, with the number of times each sample has them.
    const auto s1 = st::math::clean_and_sort(x1);
    const auto s2 = st::math::clean_and_sort(x2);
    std::vector<std::array<int, 2>> blocks;
    RunsTest out;
    for (std::size_t i = 0, j = 0; i < s1.size() || j < s2.size();) {
        const double v = (j >= s2.size() || (i < s1.size() && s1[i] <= s2[j])) ? s1[i] : s2[j];
        std::array<int, 2> count{0, 0};
        for (; i < s1.size() && s1[i] == v; ++i) ++count[0];
        for (; j < s2.size() && s2[j] == v; ++j) ++count[1];
        out.cross_ties += static_cast<double>(count[0]) * static_cast<double>(count[1]);
        blocks.push_back(count);
    }

    // Fewest and most runs over every order of the tied values, by the sample number at the end of each block.
    constexpr int kNone = -1;
    std::array<int, 2> fewest{kNone, kNone}, most{kNone, kNone};
    bool first = true;
    for (const auto& count : blocks) {
        std::array<int, 2> low{kNone, kNone}, high{kNone, kNone};
        for (int from = 0; from < 2; ++from) {
            for (int to = 0; to < 2; ++to) {
                int inner_low = 0, inner_high = 0;  // runs inside this block
                const int a = count[static_cast<std::size_t>(from)];
                const int b = count[static_cast<std::size_t>(1 - from)];
                if (from != to) {
                    if (a == 0 || b == 0) continue;
                    inner_low = 2;
                    inner_high = 2 * std::min(a, b);
                } else if (b == 0) {
                    if (a == 0) continue;
                    inner_low = inner_high = 1;
                } else {
                    if (a < 2) continue;
                    inner_low = 3;
                    inner_high = 2 * std::min(b, a - 1) + 1;
                }
                for (int before = 0; before < 2; ++before) {
                    if (!first && fewest[static_cast<std::size_t>(before)] == kNone) continue;
                    const int joined = (!first && before == from) ? 1 : 0;
                    const int base_low = first ? 0 : fewest[static_cast<std::size_t>(before)];
                    const int base_high = first ? 0 : most[static_cast<std::size_t>(before)];
                    auto& lo = low[static_cast<std::size_t>(to)];
                    auto& hi = high[static_cast<std::size_t>(to)];
                    const int l = base_low + inner_low - joined;
                    lo = (lo == kNone) ? l : std::min(lo, l);
                    hi = std::max(hi, base_high + inner_high - joined);
                }
            }
        }
        fewest = low;
        most = high;
        first = false;
    }
    const RunsDistribution dist(static_cast<double>(s1.size()), static_cast<double>(s2.size()));
    const int least = (fewest[0] == kNone) ? fewest[1] : (fewest[1] == kNone ? fewest[0] : std::min(fewest[0], fewest[1]));
    out.least = dist.line(least);
    out.most = dist.line(std::max(most[0], most[1]));
    out.average = out.least;
    if (out.most.runs == out.least.runs) return out;

    // Average over random orders of the tied values. Untied stretches never change, so they are merged first.
    out.simulated = true;
    std::vector<std::array<int, 2>> parts;
    for (const auto& count : blocks) {
        const bool mixed = count[0] > 0 && count[1] > 0;
        const bool merge = !mixed && !parts.empty() && !(parts.back()[0] > 0 && parts.back()[1] > 0) &&
                           (parts.back()[0] > 0) == (count[0] > 0);
        if (merge) continue;
        parts.push_back(mixed ? count : std::array<int, 2>{count[0] > 0 ? 1 : 0, count[1] > 0 ? 1 : 0});
    }
    st::math::StatRng rng(seed);
    RunsLine sum{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (int it = 0; it < iterations; ++it) {
        if (it % 64 == 0) job.throw_if_cancelled();
        int runs = 0;
        int last = kNone;
        for (auto count : parts) {
            while (count[0] + count[1] > 0) {
                int pick = (count[0] > 0) ? 0 : 1;
                if (count[0] > 0 && count[1] > 0) {
                    pick = rng.uniform() * static_cast<double>(count[0] + count[1]) < static_cast<double>(count[0]) ? 0 : 1;
                }
                --count[static_cast<std::size_t>(pick)];
                if (pick != last) ++runs;
                last = pick;
            }
        }
        const auto l = dist.line(runs);
        sum.runs += l.runs;
        sum.p_exact += l.p_exact;
        sum.z += l.z;
        sum.p_z += l.p_z;
        sum.z_cc += l.z_cc;
        sum.p_z_cc += l.p_z_cc;
    }
    const double m = static_cast<double>(iterations);
    out.average = {sum.runs / m, sum.p_exact / m, sum.z / m, sum.p_z / m, sum.z_cc / m, sum.p_z_cc / m};
    return out;
}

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
            "F-test for variances, Mann-Whitney W test, two-sample Kolmogorov-Smirnov test, and Wald-Wolfowitz runs test.",
            "Two Sample Comparison.md",
            {"t-test", "two-sample", "welch", "mann-whitney", "ks", "variance", "f-test", "wald-wolfowitz", "runs test"},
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
             "Use pooled variance for headline CI/t-test"},
            {"MonteCarloIterations", "Monte Carlo Iterations", OptionKind::Int, 1000, 1.0, 1000000.0, true, {},
             "Random orders of values tied across the samples, averaged for the Wald-Wolfowitz test"},
            {"Seed", "Random Seed", OptionKind::Int, 42, 0.0, 2147483647.0, true, {}, "Seed for the Monte Carlo average"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary_stats", "Summary Statistics", OutputKind::Table, true, {}},
            {"confidence_intervals", "Confidence Intervals", OutputKind::Table, true, {}},
            {"hypothesis_tests", "Hypothesis Tests", OutputKind::Table, true, {}},
            {"wald_wolfowitz", "Wald-Wolfowitz Runs Test", OutputKind::Table, true, {}},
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
        if (s1.empty() != s2.empty()) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        std::string(s1.empty() ? "Sample1" : "Sample2") + " is missing: choose both sample columns");
        }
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
        auto tail_res = tail_option(req);
        if (!tail_res) return tail_res.error();
        const Tail tail = *tail_res;
        const bool equal_var = req.option_bool("EqualVar", true);

        const double n1 = static_cast<double>(st1.count);
        const double n2 = static_cast<double>(st2.count);
        const double diff = st1.mean - st2.mean;

        // Pooled t-test
        const double df_pooled = n1 + n2 - 2.0;
        const double sp2 = ((n1 - 1.0) * st1.variance + (n2 - 1.0) * st2.variance) / df_pooled;
        const double se_pooled = std::sqrt(std::max(sp2 * (1.0 / n1 + 1.0 / n2), 0.0));
        const double scale = std::max({max_abs(x1), max_abs(x2), std::abs(delta0)});
        const double t_pooled = t_ratio(diff - delta0, se_pooled, scale);
        const double p_pooled = p_from_t(t_pooled, df_pooled, tail);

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
        const double t_welch = t_ratio(diff - delta0, se_welch, scale);
        const double p_welch = p_from_t(t_welch, df_welch, tail);

        // F-test for variance ratio
        const double df1 = n1 - 1.0;
        const double df2 = n2 - 1.0;
        const bool constant1 = st1.variance * df1 <= ss_noise(n1, max_abs(x1));
        const bool constant2 = st2.variance * df2 <= ss_noise(n2, max_abs(x2));
        const double f_ratio = !constant2 ? st1.variance / st2.variance : (constant1 ? kNaN : kInf);
        const double p_f = p_from_f(f_ratio, df1, df2, tail);

        // Nonparametric tests
        const auto mw = st::math::mann_whitney_u(x1, x2, rank_alternative(tail));
        const double ks_d = two_sample_ks_stat(x1, x2);
        const double ks_p = two_sample_ks_pvalue(ks_d, st1.count, st2.count);
        const int iterations = static_cast<int>(std::clamp<std::int64_t>(req.option_int("MonteCarloIterations", 1000), 1, 1000000));
        const auto runs = wald_wolfowitz(x1, x2, iterations, static_cast<std::uint64_t>(req.option_int("Seed", 42)), job);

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
        const double vr_lo = std::isfinite(f_ratio) ? f_ratio / f_hi : kNaN;
        const double vr_hi = std::isfinite(f_ratio) ? f_ratio / f_lo : kNaN;

        ProcedureOutput out;
        out.procedure_id = "TWOSAM";
        out.title = "Two-Sample Comparison: " + name1 + " vs " + name2;
        if (std::isnan(t_pooled) || std::isnan(f_ratio)) out.warnings.push_back(not_computable_note());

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
            auto concl = [&](double p) { return decision_text(p, alpha); };
            t.rows = {
                {cell_str("Student t (pooled var)"), cell_num(t_pooled), cell_num(df_pooled), cell_num(p_pooled), cell_str(concl(p_pooled))},
                {cell_str("Welch t (unequal var)"), cell_num(t_welch), cell_num(df_welch), cell_num(p_welch), cell_str(concl(p_welch))},
                {cell_str("F-test (variance ratio)"), cell_num(f_ratio), cell_str(fmt_num(df1, 4) + ", " + fmt_num(df2, 4)), cell_num(p_f), cell_str(concl(p_f))},
                {cell_str("Mann-Whitney (Wilcoxon) U"), cell_num(mw.statistic), cell_blank(), cell_num(mw.p_value), cell_str(concl(mw.p_value))},
                {cell_str("Kolmogorov-Smirnov (two-sided)"), cell_num(ks_d), cell_blank(), cell_num(ks_p), cell_str(concl(ks_p))}
            };
            t.footnotes.push_back("Alternative: " + tail_name(tail) + ".");
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("wald_wolfowitz")) {
            TableOutput t;
            t.key = "wald_wolfowitz";
            t.title = "Wald-Wolfowitz Runs Test (number of cross-sample ties = " + fmt_num(runs.cross_ties) + ")";
            t.headers = {"Test", "Minimum Statistic", "Minimum P-Value", "Maximum Statistic", "Maximum P-Value",
                         "Average Statistic", "Average P-Value"};
            auto row = [&](const std::string& name, double RunsLine::*stat, double RunsLine::*p) {
                t.rows.push_back({cell_str(name), cell_num(runs.least.*stat), cell_num(runs.least.*p), cell_num(runs.most.*stat),
                                  cell_num(runs.most.*p), cell_num(runs.average.*stat), cell_num(runs.average.*p)});
            };
            row("Exact test (number of runs)", &RunsLine::runs, &RunsLine::p_exact);
            row("Large sample z", &RunsLine::z, &RunsLine::p_z);
            row("Large sample z (with cont. corr.)", &RunsLine::z_cc, &RunsLine::p_z_cc);
            t.footnotes.push_back("P-value: probability of this many runs or fewer when both samples come from the same population.");
            if (runs.cross_ties > 0.0) {
                t.footnotes.push_back("Ties are pairs of equal values, one from each sample. Minimum and maximum cover every order of the tied values.");
            }
            if (runs.simulated) {
                t.footnotes.push_back("Average: Monte Carlo over " + std::to_string(iterations) + " random orders of the tied values.");
            }
            if (std::isnan(runs.least.p_exact)) {
                t.footnotes.push_back("The exact P-value is shown only when both samples have 100 values or fewer.");
            }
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
            {"runs", runs.average.runs}, {"runs_min", runs.least.runs}, {"runs_max", runs.most.runs},
            {"runs_p_exact", runs.average.p_exact}, {"runs_z", runs.average.z}, {"runs_p_z", runs.average.p_z},
            {"runs_z_cc", runs.average.z_cc}, {"runs_p_z_cc", runs.average.p_z_cc}, {"cross_sample_ties", runs.cross_ties},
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
        auto tail_res = tail_option(req);
        if (!tail_res) return tail_res.error();
        const Tail tail = *tail_res;

        const double df = static_cast<double>(stdiff.count - 1);
        const double scale = std::max({max_abs(pv.x), max_abs(pv.y), std::abs(delta0)});
        const double t_stat = t_ratio(stdiff.mean - delta0, stdiff.std_error, scale);
        const double tc = st::math::t_quantile(1.0 - alpha * 0.5, df);
        const double ci_lo = stdiff.mean - tc * stdiff.std_error;
        const double ci_hi = stdiff.mean + tc * stdiff.std_error;
        const double p_t = p_from_t(t_stat, df, tail);

        const auto sgn = st::math::sign_test(pv.diff, delta0, rank_alternative(tail));
        const auto wil = st::math::wilcoxon_signed_rank(pv.diff, delta0, rank_alternative(tail));
        const double corr = st::math::correlation_pearson(pv.x, pv.y);

        ProcedureOutput out;
        out.procedure_id = "PAIRED";
        out.title = "Paired Sample Comparison: " + c1->name + " - " + c2->name;
        if (std::isnan(t_stat)) out.warnings.push_back(not_computable_note());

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
            auto concl = [&](double p) { return decision_text(p, alpha); };
            t.rows = {
                {cell_str("Paired t-test"), cell_num(t_stat), cell_num(df), cell_num(p_t), cell_str(concl(p_t))},
                {cell_str("Sign test (positive count)"), cell_num(sgn.statistic), cell_blank(), cell_num(sgn.p_value), cell_str(concl(sgn.p_value))},
                {cell_str("Wilcoxon signed-rank (W+)"), cell_num(wil.statistic), cell_blank(), cell_num(wil.p_value), cell_str(concl(wil.p_value))}
            };
            t.footnotes.push_back("Alternative: " + tail_name(tail) + ".");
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

        out.saveable_columns.push_back(make_saved("differences", "DIFF", sheet_rows(databook, req.input_str("Sample1")),
                                                  pv.rows, pv.diff, c1->name + " - " + c2->name));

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
    double f_stat{kNaN};
    double p_value{kNaN};
    double r_squared{kNaN};
    double adj_r_squared{kNaN};
    double welch_f{kNaN};
    double welch_df2{kNaN};
    double welch_p{kNaN};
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
    const double noise = ss_noise(static_cast<double>(n), max_abs(c.gd.all_values));
    const FTest ft = f_test(c.ss_between, c.df_between, c.ss_within, c.df_within, noise);
    c.f_stat = ft.f;
    c.p_value = ft.p;
    if (c.ss_total > noise) {
        c.r_squared = std::clamp(c.ss_between / c.ss_total, 0.0, 1.0);
        c.adj_r_squared = 1.0 - c.ms_within / (c.ss_total / c.df_total);
    }

    // Welch's test: equal means without assuming equal variances
    if (std::all_of(c.gstats.begin(), c.gstats.end(), [](const auto& g) { return g.count >= 2 && g.variance > 0.0; })) {
        double sw = 0.0, swm = 0.0;
        for (const auto& g : c.gstats) {
            const double w = static_cast<double>(g.count) / g.variance;
            sw += w;
            swm += w * g.mean;
        }
        double num = 0.0, lambda = 0.0;
        for (const auto& g : c.gstats) {
            const double w = static_cast<double>(g.count) / g.variance;
            num += w * (g.mean - swm / sw) * (g.mean - swm / sw);
            lambda += (1.0 - w / sw) * (1.0 - w / sw) / (static_cast<double>(g.count) - 1.0);
        }
        const double kd = static_cast<double>(k);
        c.welch_df2 = (kd * kd - 1.0) / (3.0 * lambda);
        c.welch_f = (num / (kd - 1.0)) / (1.0 + 2.0 * (kd - 2.0) / (kd * kd - 1.0) * lambda);
        c.welch_p = f_upper(c.welch_f, kd - 1.0, c.welch_df2);
    }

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
        c.studentized.push_back(h < 1.0 && c.ss_within > noise ? res / se_r : kNaN);
    }
    return c;
}

const std::vector<std::string>& pairwise_methods() {
    static const std::vector<std::string> m = {"LSD", "Tukey", "Scheffe", "Bonferroni",
                                               "SNK", "Duncan", "Games-Howell"};
    return m;
}

TableOutput make_pairwise_table(const OneWayComputation& c,
                                const std::string& method,
                                double conf_pct,
                                const st::core::JobContext& job) {
    const double alpha = 1.0 - conf_pct / 100.0;
    const std::size_t k = c.gd.groups.size();
    const double kd = static_cast<double>(k);
    const bool stepwise = (method == "SNK" || method == "Duncan");
    const bool separate = (method == "Games-Howell");

    double crit = kNaN;
    std::string mlabel = method;
    if (method == "Tukey") {
        crit = studentized_range_quantile(1.0 - alpha, static_cast<int>(k), c.df_within) / std::sqrt(2.0);
        mlabel = "Tukey HSD";
    } else if (method == "Scheffe") {
        crit = std::sqrt((kd - 1.0) * st::math::f_quantile(1.0 - alpha, kd - 1.0, c.df_within));
    } else if (method == "Bonferroni") {
        crit = st::math::t_quantile(1.0 - alpha / (kd * (kd - 1.0)), c.df_within);
    } else if (method == "LSD") {
        crit = st::math::t_quantile(1.0 - alpha * 0.5, c.df_within);
        mlabel = "Fisher LSD";
    } else if (method == "SNK") {
        mlabel = "Student-Newman-Keuls";
    }

    auto pooled_se = [&](std::size_t i, std::size_t j) {
        return c.pooled_sd * std::sqrt(1.0 / static_cast<double>(c.gstats[i].count) +
                                       1.0 / static_cast<double>(c.gstats[j].count));
    };

    // Step-down tests: from the widest range of ordered means to the narrowest. A range that is not
    // significant makes every pair inside it not significant.
    std::vector<std::vector<bool>> step_sig(k, std::vector<bool>(k, false));
    if (stepwise) {
        std::vector<std::size_t> ord(k);
        std::iota(ord.begin(), ord.end(), std::size_t{0});
        std::sort(ord.begin(), ord.end(),
                  [&](std::size_t a, std::size_t b) { return c.gstats[a].mean < c.gstats[b].mean; });
        std::vector<std::pair<std::size_t, std::size_t>> same;
        for (std::size_t r = k; r >= 2; --r) {
            const double level = (method == "SNK") ? 1.0 - alpha : std::pow(1.0 - alpha, static_cast<double>(r) - 1.0);
            const double q = studentized_range_quantile(level, static_cast<int>(r), c.df_within) / std::sqrt(2.0);
            for (std::size_t a = 0; a + r <= k; ++a) {
                const std::size_t b = a + r - 1;
                const bool inside = std::any_of(same.begin(), same.end(),
                                                [&](const auto& s) { return s.first <= a && b <= s.second; });
                if (inside) continue;
                const double diff = c.gstats[ord[b]].mean - c.gstats[ord[a]].mean;
                if (diff > q * pooled_se(ord[a], ord[b])) {
                    step_sig[ord[a]][ord[b]] = step_sig[ord[b]][ord[a]] = true;
                } else {
                    same.emplace_back(a, b);
                }
            }
        }
    }

    TableOutput t;
    t.key = "multiple_range";
    t.title = "Multiple Range Tests (" + mlabel + ", " + fmt_num(conf_pct, 4) + "%)";
    t.headers = {"Contrast", "Difference", "SE", "Lower Limit", "Upper Limit", "Significant"};
    for (std::size_t i = 0; i < k; ++i) {
        for (std::size_t j = i + 1; j < k; ++j) {
            job.throw_if_cancelled();
            const double diff = c.gstats[i].mean - c.gstats[j].mean;
            double se = pooled_se(i, j);
            double half = crit * se;
            if (separate) {
                const double ni = static_cast<double>(c.gstats[i].count);
                const double nj = static_cast<double>(c.gstats[j].count);
                const double vi = c.gstats[i].variance / ni;
                const double vj = c.gstats[j].variance / nj;
                se = std::sqrt(vi + vj);
                half = kNaN;
                if (ni >= 2.0 && nj >= 2.0 && vi + vj > 0.0) {
                    const double df = (vi + vj) * (vi + vj) / (vi * vi / (ni - 1.0) + vj * vj / (nj - 1.0));
                    half = studentized_range_quantile(1.0 - alpha, static_cast<int>(k), df) / std::sqrt(2.0) * se;
                } else {
                    se = kNaN;
                }
            }
            const bool sig = stepwise ? step_sig[i][j] : (std::abs(diff) > half);
            t.rows.push_back({
                cell_str(c.gd.labels[i] + " - " + c.gd.labels[j]),
                cell_num(diff), cell_num(se), cell_num(diff - half), cell_num(diff + half),
                cell_str(sig ? "*" : "")
            });
        }
    }
    if (stepwise) t.footnotes.push_back("This method groups the means step by step and does not give intervals.");
    if (separate) t.footnotes.push_back("Each pair uses its own standard deviations and degrees of freedom.");
    return t;
}

std::string welch_note(const OneWayComputation& c) {
    return "Welch's test (variances not assumed equal): F = " + fmt_num(c.welch_f, 5) + " with " +
           fmt_num(c.df_between, 4) + " and " + fmt_num(c.welch_df2, 5) + " df, p = " + fmt_pval(c.welch_p);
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
             pairwise_methods(), "Pairwise comparison procedure"}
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
        auto cres = compute_oneway(databook, req);
        if (!cres) return cres.error();
        const auto& c = *cres;
        const double conf_pct = get_confidence_pct(req);
        const double alpha = 1.0 - conf_pct / 100.0;
        auto method_res = choice_option(req, "Method", "LSD", pairwise_methods());
        if (!method_res) return method_res.error();
        const std::string method = *method_res;
        const std::size_t k = c.gd.groups.size();
        const std::size_t n = c.gd.all_values.size();

        ProcedureOutput out;
        out.procedure_id = "MULTSAM";
        out.title = "Multiple Sample Comparison (" + std::to_string(k) + " groups)";
        if (std::isnan(c.f_stat)) out.warnings.push_back(not_computable_note());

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
            t.footnotes.push_back(welch_note(c));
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
            out.tables.push_back(make_pairwise_table(c, method, conf_pct, job));
        }

        if (req.output_enabled("boxplot")) {
            out.plots.push_back(make_boxplot_spec(
                "boxplot", "Multiple Box-and-Whisker Plot", c.gd.group_name, c.gd.response_name,
                c.gd.labels, c.gd.groups));
        }

        std::vector<double> anom_half, anom_n, anom_y;
        {
            const double h = anom_critical(1.0 - alpha, k, c.df_within);
            const double nd = static_cast<double>(n);
            for (const auto& g : c.gstats) {
                const double ni = static_cast<double>(g.count);
                anom_n.push_back(ni);
                anom_y.push_back(g.mean);
                anom_half.push_back(h * c.pooled_sd * std::sqrt((nd - ni) / (nd * ni)));
            }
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
            {"kw_stat", c.kruskal.statistic}, {"kw_p", c.kruskal.p_value},
            {"welch_f", c.welch_f}, {"welch_df2", c.welch_df2}, {"welch_p", c.welch_p}
        };

        add_anom(out, req.output_enabled("anom"), req.output_enabled("anom_plot"), "Mean", conf_pct,
                 c.grand_mean, c.gd.labels, anom_n, anom_y, anom_half);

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
            "seven pairwise comparison methods, residuals, and diagnostic plots.",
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
             pairwise_methods(), "Multiple comparison method"}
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
        auto method_res = choice_option(req, "Method", "LSD", pairwise_methods());
        if (!method_res) return method_res.error();
        const std::string method = *method_res;
        const std::size_t k = c.gd.groups.size();
        const std::size_t n = c.gd.all_values.size();
        const double t_crit = st::math::t_quantile(1.0 - alpha * 0.5, c.df_within);

        ProcedureOutput out;
        out.procedure_id = "ONEWAY";
        out.title = "One-Way ANOVA: " + c.gd.response_name + " by " + c.gd.group_name;
        if (std::isnan(c.f_stat)) out.warnings.push_back(not_computable_note());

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
            t.footnotes.push_back(welch_note(c));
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
            out.tables.push_back(make_pairwise_table(c, method, conf_pct, job));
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

        auto save = [&](const std::string& key, const std::string& name, const std::vector<double>& values) {
            if (!c.gd.wide) {
                out.saveable_columns.push_back(make_saved(key, name, c.gd.total_rows[0], c.gd.all_rows, values));
                return;
            }
            std::size_t start = 0;  // one column per sample column, each aligned with its own rows
            for (std::size_t g = 0; g < k; ++g) {
                const auto b = values.begin() + static_cast<std::ptrdiff_t>(start);
                const auto e = b + static_cast<std::ptrdiff_t>(c.gd.rows[g].size());
                out.saveable_columns.push_back(make_saved(key + "_" + c.gd.labels[g], name + "_" + c.gd.labels[g], c.gd.total_rows[g],
                                                          c.gd.rows[g], std::vector<double>(b, e)));
                start += c.gd.rows[g].size();
            }
        };
        save("fitted", "FIT", c.fitted);
        save("residuals", "RESID", c.residuals);
        save("studentized_residuals", "SRESID", c.studentized);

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
            {"kw_stat", c.kruskal.statistic}, {"kw_p", c.kruskal.p_value},
            {"welch_f", c.welch_f}, {"welch_df2", c.welch_df2}, {"welch_p", c.welch_p}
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
