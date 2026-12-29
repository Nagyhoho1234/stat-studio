#include "spc_common.hpp"

#include "st/math/linalg.hpp"

#include <cmath>
#include <numeric>
#include <optional>

namespace st::proc::spc {

namespace {

using namespace st::engine;
using st::core::ErrorCode;
using st::core::JobContext;
using st::core::Result;
using st::model::DataBook;

struct SubgroupStats {
    std::vector<std::string> labels;
    std::vector<double> x_idx;
    std::vector<int> n;
    std::vector<double> mean;
    std::vector<double> median;
    std::vector<double> range;
    std::vector<double> stdev;
    std::vector<double> var;
};

SubgroupStats compute_subgroup_stats(const std::vector<Subgroup>& sgs) {
    SubgroupStats res;
    const size_t k = sgs.size();
    res.labels.reserve(k);
    res.x_idx.reserve(k);
    res.n.reserve(k);
    res.mean.reserve(k);
    res.median.reserve(k);
    res.range.reserve(k);
    res.stdev.reserve(k);
    res.var.reserve(k);

    for (size_t i = 0; i < k; ++i) {
        const auto& v = sgs[i].values;
        const auto ss = st::math::compute_summary_stats(v);
        res.labels.push_back(sgs[i].label);
        res.x_idx.push_back(static_cast<double>(i + 1));
        res.n.push_back(static_cast<int>(ss.count));
        res.mean.push_back(ss.mean);
        res.median.push_back(ss.median);
        res.range.push_back(ss.range);
        res.stdev.push_back(ss.stddev);
        res.var.push_back(ss.variance);
    }
    return res;
}

double weighted_grand_mean(const SubgroupStats& stats) {
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < stats.mean.size(); ++i) {
        num += static_cast<double>(stats.n[i]) * stats.mean[i];
        den += static_cast<double>(stats.n[i]);
    }
    return (den > 0.0) ? num / den : 0.0;
}

constexpr const char* kNoVariation =
    "The values do not vary within subgroups, so sigma cannot be estimated. Enter a known sigma (TargetSigma).";

// Limits, control-chart multiplier and runs options shared by the Shewhart charts.
struct ShewhartOptions {
    double k{3.0};
    RunsOptions runs;
    std::optional<double> mean;
    std::optional<double> sigma;
};

ShewhartOptions read_shewhart_options(OptionReader& opt) {
    ShewhartOptions o;
    o.k = opt.number("SigmaMultiplier", 3.0, 1.0, 6.0);
    o.runs = read_runs_options(opt);
    o.mean = opt.optional("TargetMean");
    o.sigma = opt.optional_positive("TargetSigma");
    return o;
}

// =============================================================================
// 1. XBARRCHART — X-Bar and R Charts
// =============================================================================
class XBarRChartProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "XBARRCHART", "X-Bar and R Charts",
            "SPC/Control Charts/Variables/X-Bar and R", "SPC",
            "Shewhart X-bar and Range control charts with unequal subgroup support and Western Electric runs rules.",
            "X-Bar and R Charts.md",
            {"spc", "control chart", "xbar", "range", "variables"},
            {"XBARR"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Data Column(s)", InputKind::NumericColumnList, true,
             "Single column with Subgroup/SubgroupSize, or multiple columns (one row per subgroup).", ""},
            {"Subgroup", "Subgroup ID Column", InputKind::AnyColumn, false,
             "Optional column identifying subgroups for single-column data.", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"SubgroupSize", "Subgroup Size", OptionKind::Int, 5, 2.0, 100.0, true, {},
             "Fixed subgroup size when Data is a single column without Subgroup ID."},
            {"SigmaMultiplier", "Sigma Multiplier (k)", OptionKind::Double, 3.0, 1.0, 6.0, true, {},
             "Number of standard deviations for control limits (default 3.0)."},
            {"TargetMean", "Known Mean (optional)", OptionKind::String, "", 0.0, 0.0, false, {},
             "If specified, uses Phase II known process mean."},
            {"TargetSigma", "Known Sigma (optional)", OptionKind::String, "", 0.0, 0.0, false, {},
             "If specified, uses Phase II known process standard deviation."},
            {"RunsRules", "Apply Runs Rules", OptionKind::Bool, true, 0.0, 0.0, false, {},
             "Evaluate Western Electric / Nelson runs rules 2-5."},
            extended_runs_option()
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Chart Summary", OutputKind::Table, true, {}},
            {"xbar_plot", "X-Bar Chart", OutputKind::Plot, true, {}},
            {"r_plot", "R Chart", OutputKind::Plot, true, {}},
            {"violations", "Out-of-Control Signals", OutputKind::Table, true, {}},
            {"r_violations", "R Chart Signals", OutputKind::Table, true, {}},
            {"table", "Subgroup Data", OutputKind::Table, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto sg_res = extract_subgroups(db, req, "Data", "Subgroup", 5);
        if (!sg_res) return sg_res.error();
        const auto stats = compute_subgroup_stats(sg_res->groups);
        const size_t k = stats.mean.size();

        OptionReader opt(req);
        const auto sh = read_shewhart_options(opt);
        if (opt.failed()) return opt.error();
        const double k_sig = sh.k;
        const RunsOptions do_runs = sh.runs;
        const auto known_mu = sh.mean;
        const auto known_sigma = sh.sigma;

        const double xbar_bar = known_mu.value_or(weighted_grand_mean(stats));
        double r_bar = 0.0;
        double sigma_est = 0.0;
        if (known_sigma.has_value()) {
            sigma_est = *known_sigma;
            double sum_d2 = 0.0;
            for (int ni : stats.n) sum_d2 += const_d2(ni) * sigma_est;
            r_bar = sum_d2 / static_cast<double>(k);
        } else {
            double r_num = 0.0;
            double d2_den = 0.0;
            double r_sum = 0.0;
            for (size_t i = 0; i < k; ++i) {
                r_sum += stats.range[i];
                const double d2i = const_d2(stats.n[i]);
                r_num += stats.range[i] / d2i;
                d2_den += 1.0;
            }
            r_bar = r_sum / static_cast<double>(k);
            // Average of R_i / d2(n_i) matches R_bar / d2(n) exactly for equal n
            sigma_est = (d2_den > 0.0) ? (r_num / d2_den) : 0.0;
        }
        if (!(sigma_est > 0.0)) return st::core::make_error(ErrorCode::InsufficientData, kNoVariation);

        std::vector<double> x_lcl(k), x_ucl(k), x_sig(k);
        std::vector<double> r_lcl(k), r_ucl(k), r_cl(k), r_sig(k);
        for (size_t i = 0; i < k; ++i) {
            const int ni = stats.n[i];
            const auto cc = chart_constants(ni);
            x_sig[i] = sigma_est / std::sqrt(static_cast<double>(ni));
            x_lcl[i] = xbar_bar - k_sig * x_sig[i];
            x_ucl[i] = xbar_bar + k_sig * x_sig[i];

            // The expected range d2(n) * sigma depends on the subgroup size.
            r_cl[i] = cc.d2 * sigma_est;
            r_sig[i] = cc.d3 * sigma_est;
            r_lcl[i] = std::max(0.0, r_cl[i] - k_sig * r_sig[i]);
            r_ucl[i] = r_cl[i] + k_sig * r_sig[i];
        }

        const auto x_runs = check_runs_rules(stats.mean, xbar_bar, x_sig, k_sig, do_runs);
        const auto r_runs = check_limits_and_runs(stats.range, r_cl, r_lcl, r_ucl, do_runs, r_sig);

        ProcedureOutput out;
        out.procedure_id = "XBARRCHART";
        out.warnings = sg_res->notes;
        out.title = "X-Bar and R Charts";
        out.scalars["xbar_cl"] = xbar_bar;
        out.scalars["xbar_ucl"] = x_ucl[0];
        out.scalars["xbar_lcl"] = x_lcl[0];
        out.scalars["r_cl"] = r_bar;
        out.scalars["r_ucl"] = r_ucl[0];
        out.scalars["r_lcl"] = r_lcl[0];
        out.scalars["sigma_within"] = sigma_est;
        out.scalars["subgroups"] = static_cast<double>(k);
        out.scalars["ooc_xbar"] = static_cast<double>(x_runs.ooc_indices.size());
        out.scalars["ooc_r"] = static_cast<double>(r_runs.ooc_indices.size());

        const bool any_r1 = (x_runs.rule1_count > 0 || r_runs.rule1_count > 0);
        const bool any_v = (!x_runs.violations.empty() || !r_runs.violations.empty());
        out.alert_status = any_r1 ? "alert" : (any_v ? "warning" : "ok");

        out.analysis_summary =
            "X-Bar & R chart across " + std::to_string(k) + " subgroups. "
            "CL(X-bar)=" + fmt_num(xbar_bar) + ", CL(R)=" + fmt_num(r_bar) +
            ", sigma_within=" + fmt_num(sigma_est) +
            ". OOC points: X-bar=" + std::to_string(x_runs.ooc_indices.size()) +
            ", R=" + std::to_string(r_runs.ooc_indices.size()) + ".";

        out.tables.push_back(make_kv_table("summary", "X-Bar and R Summary", {
            {"Subgroups (k)", static_cast<int64_t>(k)},
            {"Estimated Within Sigma", sigma_est},
            {"X-Bar Center Line", xbar_bar},
            {"X-Bar LCL (first subgroup)", x_lcl[0]},
            {"X-Bar UCL (first subgroup)", x_ucl[0]},
            {"R Center Line", r_bar},
            {"R LCL (first subgroup)", r_lcl[0]},
            {"R UCL (first subgroup)", r_ucl[0]},
            {"X-Bar OOC (Rule 1)", static_cast<int64_t>(x_runs.ooc_indices.size())},
            {"R OOC (Rule 1)", static_cast<int64_t>(r_runs.ooc_indices.size())}
        }, out.analysis_summary));

        out.plots.push_back(make_control_chart_plot(
            "xbar_plot", "X-Bar Chart", "Subgroup", "Sample Mean",
            stats.x_idx, stats.mean, x_lcl, xbar_bar, x_ucl, x_runs.ooc_indices, "X-Bar"));
        out.plots.push_back(make_control_chart_plot(
            "r_plot", "R Chart", "Subgroup", "Sample Range",
            stats.x_idx, stats.range, r_lcl, r_cl, r_ucl, r_runs.ooc_indices, "Range"));

        out.tables.push_back(make_violations_table("violations", "X-Bar Chart Violations", stats.mean, x_runs, stats.labels));
        out.tables.push_back(make_violations_table("r_violations", "R Chart Violations", stats.range, r_runs, stats.labels));
        out.tables.push_back(make_chart_points_table(
            "table", "X-Bar Subgroup Table", "Mean", stats.labels, stats.n, stats.mean, x_lcl, xbar_bar, x_ucl, x_runs));
        return out;
    }
};

// =============================================================================
// 2. XBARSCHART — X-Bar and S Charts
// =============================================================================
class XBarSChartProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "XBARSCHART", "X-Bar and S Charts",
            "SPC/Control Charts/Variables/X-Bar and S", "SPC",
            "Shewhart X-bar and standard deviation (S) control charts using unbiased c4 estimation.",
            "X-Bar and S Charts.md",
            {"spc", "control chart", "xbar", "s chart", "stddev"},
            {"XBARS"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Data Column(s)", InputKind::NumericColumnList, true,
             "Single column or multiple subgroup columns.", ""},
            {"Subgroup", "Subgroup ID Column", InputKind::AnyColumn, false,
             "Optional subgroup ID column.", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"SubgroupSize", "Subgroup Size", OptionKind::Int, 5, 2.0, 200.0, true, {}, "Fixed subgroup size."},
            {"SigmaMultiplier", "Sigma Multiplier (k)", OptionKind::Double, 3.0, 1.0, 6.0, true, {}, "Control limit multiplier."},
            {"TargetMean", "Known Mean (optional)", OptionKind::String, "", 0.0, 0.0, false, {}, "Optional target mean."},
            {"TargetSigma", "Known Sigma (optional)", OptionKind::String, "", 0.0, 0.0, false, {}, "Optional target sigma."},
            {"RunsRules", "Apply Runs Rules", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Evaluate runs rules 2-5."},
            extended_runs_option()
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Chart Summary", OutputKind::Table, true, {}},
            {"xbar_plot", "X-Bar Chart", OutputKind::Plot, true, {}},
            {"s_plot", "S Chart", OutputKind::Plot, true, {}},
            {"violations", "Out-of-Control Signals", OutputKind::Table, true, {}},
            {"s_violations", "S Chart Signals", OutputKind::Table, true, {}},
            {"table", "Subgroup Data", OutputKind::Table, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto sg_res = extract_subgroups(db, req, "Data", "Subgroup", 5);
        if (!sg_res) return sg_res.error();
        const auto stats = compute_subgroup_stats(sg_res->groups);
        const size_t k = stats.mean.size();
        OptionReader opt(req);
        const auto sh = read_shewhart_options(opt);
        if (opt.failed()) return opt.error();
        const double k_sig = sh.k;
        const RunsOptions do_runs = sh.runs;
        const double xbar_bar = sh.mean.value_or(weighted_grand_mean(stats));
        const auto known_sigma = sh.sigma;

        // Pooled unbiased variance estimate for unequal n; reduces to s_bar / c4 for equal n
        double sigma_est = 0.0;
        double s_bar = 0.0;
        if (known_sigma.has_value()) {
            sigma_est = *known_sigma;
            double csum = 0.0;
            for (int ni : stats.n) csum += const_c4(ni) * sigma_est;
            s_bar = csum / static_cast<double>(k);
        } else {
            double s_sum = 0.0;
            double sc4_sum = 0.0;
            for (size_t i = 0; i < k; ++i) {
                s_sum += stats.stdev[i];
                sc4_sum += stats.stdev[i] / const_c4(stats.n[i]);
            }
            s_bar = s_sum / static_cast<double>(k);
            sigma_est = sc4_sum / static_cast<double>(k);
        }
        if (!(sigma_est > 0.0)) return st::core::make_error(ErrorCode::InsufficientData, kNoVariation);

        std::vector<double> x_lcl(k), x_ucl(k), x_sig(k);
        std::vector<double> s_lcl(k), s_ucl(k), s_cl(k), s_sig(k);
        for (size_t i = 0; i < k; ++i) {
            const int ni = stats.n[i];
            const double c4 = const_c4(ni);
            x_sig[i] = sigma_est / std::sqrt(static_cast<double>(ni));
            x_lcl[i] = xbar_bar - k_sig * x_sig[i];
            x_ucl[i] = xbar_bar + k_sig * x_sig[i];

            s_cl[i] = c4 * sigma_est;
            s_sig[i] = sigma_est * std::sqrt(std::max(0.0, 1.0 - c4 * c4));
            s_lcl[i] = std::max(0.0, s_cl[i] - k_sig * s_sig[i]);
            s_ucl[i] = s_cl[i] + k_sig * s_sig[i];
        }

        const auto x_runs = check_runs_rules(stats.mean, xbar_bar, x_sig, k_sig, do_runs);
        const auto s_runs = check_limits_and_runs(stats.stdev, s_cl, s_lcl, s_ucl, do_runs, s_sig);

        ProcedureOutput out;
        out.procedure_id = "XBARSCHART";
        out.warnings = sg_res->notes;
        out.title = "X-Bar and S Charts";
        out.scalars["xbar_cl"] = xbar_bar;
        out.scalars["xbar_ucl"] = x_ucl[0];
        out.scalars["xbar_lcl"] = x_lcl[0];
        out.scalars["s_cl"] = s_bar;
        out.scalars["s_ucl"] = s_ucl[0];
        out.scalars["s_lcl"] = s_lcl[0];
        out.scalars["sigma_within"] = sigma_est;
        out.scalars["ooc_xbar"] = static_cast<double>(x_runs.ooc_indices.size());
        out.scalars["ooc_s"] = static_cast<double>(s_runs.ooc_indices.size());
        out.alert_status = (x_runs.rule1_count > 0 || s_runs.rule1_count > 0) ? "alert"
                         : ((!x_runs.violations.empty() || !s_runs.violations.empty()) ? "warning" : "ok");
        out.analysis_summary =
            "X-Bar & S chart across " + std::to_string(k) + " subgroups. "
            "CL(X-bar)=" + fmt_num(xbar_bar) + ", CL(S)=" + fmt_num(s_bar) +
            ", sigma_within=" + fmt_num(sigma_est) + ".";

        out.tables.push_back(make_kv_table("summary", "X-Bar and S Summary", {
            {"Subgroups (k)", static_cast<int64_t>(k)},
            {"Estimated Within Sigma", sigma_est},
            {"X-Bar Center Line", xbar_bar},
            {"X-Bar LCL (first subgroup)", x_lcl[0]},
            {"X-Bar UCL (first subgroup)", x_ucl[0]},
            {"S Center Line", s_bar},
            {"S LCL (first subgroup)", s_lcl[0]},
            {"S UCL (first subgroup)", s_ucl[0]},
            {"X-Bar OOC (Rule 1)", static_cast<int64_t>(x_runs.ooc_indices.size())},
            {"S OOC (Rule 1)", static_cast<int64_t>(s_runs.ooc_indices.size())}
        }, out.analysis_summary));

        out.plots.push_back(make_control_chart_plot(
            "xbar_plot", "X-Bar Chart", "Subgroup", "Sample Mean",
            stats.x_idx, stats.mean, x_lcl, xbar_bar, x_ucl, x_runs.ooc_indices, "X-Bar"));
        out.plots.push_back(make_control_chart_plot(
            "s_plot", "S Chart", "Subgroup", "Sample Std Dev",
            stats.x_idx, stats.stdev, s_lcl, s_cl, s_ucl, s_runs.ooc_indices, "S"));
        out.tables.push_back(make_violations_table("violations", "X-Bar Chart Violations", stats.mean, x_runs, stats.labels));
        out.tables.push_back(make_violations_table("s_violations", "S Chart Violations", stats.stdev, s_runs, stats.labels));
        out.tables.push_back(make_chart_points_table(
            "table", "X-Bar Subgroup Table", "Mean", stats.labels, stats.n, stats.mean, x_lcl, xbar_bar, x_ucl, x_runs));
        return out;
    }
};

// =============================================================================
// 3. XBARSSCHART — X-Bar and S-Squared Charts (exact chi-squared limits on S^2)
// =============================================================================
class XBarSSChartProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "XBARSSCHART", "X-Bar and S-Squared Charts",
            "SPC/Control Charts/Variables/X-Bar and S-Squared", "SPC",
            "X-Bar and sample variance (S^2) control charts with exact chi-squared probability limits.",
            "X-Bar and S-Squared Charts.md",
            {"spc", "control chart", "variance", "s-squared"},
            {"XBARS2"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Data Column(s)", InputKind::NumericColumnList, true, "Single or multiple subgroup columns.", ""},
            {"Subgroup", "Subgroup ID Column", InputKind::AnyColumn, false, "Optional subgroup ID column.", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"SubgroupSize", "Subgroup Size", OptionKind::Int, 5, 2.0, 200.0, true, {}, "Fixed subgroup size."},
            {"Alpha", "False Alarm Probability (alpha)", OptionKind::Double, 0.0027, 1e-6, 0.2, true, {},
             "Two-sided tail probability for S^2 chi-squared limits (default 0.0027)."},
            {"RunsRules", "Apply Runs Rules", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Evaluate runs rules 2-5."},
            extended_runs_option()
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Chart Summary", OutputKind::Table, true, {}},
            {"xbar_plot", "X-Bar Chart", OutputKind::Plot, true, {}},
            {"s2_plot", "S-Squared Chart", OutputKind::Plot, true, {}},
            {"violations", "Out-of-Control Signals", OutputKind::Table, true, {}},
            {"xbar_violations", "X-Bar Chart Signals", OutputKind::Table, true, {}},
            {"table", "Subgroup Data", OutputKind::Table, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto sg_res = extract_subgroups(db, req, "Data", "Subgroup", 5);
        if (!sg_res) return sg_res.error();
        const auto stats = compute_subgroup_stats(sg_res->groups);
        const size_t k = stats.mean.size();
        OptionReader opt(req);
        const double alpha = opt.number("Alpha", 0.0027, 1e-6, 0.2);
        const RunsOptions do_runs = read_runs_options(opt);
        if (opt.failed()) return opt.error();
        const double k_sig = st::math::normal_quantile(1.0 - alpha * 0.5);
        const double xbar_bar = weighted_grand_mean(stats);

        // Pooled variance estimate s_p^2
        double num = 0.0;
        double den = 0.0;
        for (size_t i = 0; i < k; ++i) {
            const double df = static_cast<double>(stats.n[i] - 1);
            num += df * stats.var[i];
            den += df;
        }
        const double s2_bar = (den > 0.0) ? num / den : 0.0;
        const double sigma_est = std::sqrt(std::max(0.0, s2_bar));
        if (!(sigma_est > 0.0)) {
            return st::core::make_error(ErrorCode::InsufficientData,
                "The values do not vary within subgroups, so the variance chart cannot be drawn.");
        }

        std::vector<double> x_lcl(k), x_ucl(k), x_sig(k);
        std::vector<double> v_lcl(k), v_ucl(k), v_sig(k);
        for (size_t i = 0; i < k; ++i) {
            const double df = static_cast<double>(stats.n[i] - 1);
            x_sig[i] = sigma_est / std::sqrt(static_cast<double>(stats.n[i]));
            x_lcl[i] = xbar_bar - k_sig * x_sig[i];
            x_ucl[i] = xbar_bar + k_sig * x_sig[i];

            v_sig[i] = s2_bar * std::sqrt(2.0 / df);  // standard deviation of S^2
            v_lcl[i] = s2_bar * st::math::chi2_quantile(alpha * 0.5, df) / df;
            v_ucl[i] = s2_bar * st::math::chi2_quantile(1.0 - alpha * 0.5, df) / df;
        }

        const auto x_runs = check_runs_rules(stats.mean, xbar_bar, x_sig, k_sig, do_runs);
        const auto v_runs = check_limits_and_runs(stats.var, s2_bar, v_lcl, v_ucl, do_runs, v_sig);

        ProcedureOutput out;
        out.procedure_id = "XBARSSCHART";
        out.warnings = sg_res->notes;
        out.title = "X-Bar and S-Squared Charts";
        out.scalars["xbar_cl"] = xbar_bar;
        out.scalars["s2_cl"] = s2_bar;
        out.scalars["s2_ucl"] = v_ucl[0];
        out.scalars["s2_lcl"] = v_lcl[0];
        out.scalars["sigma_pooled"] = sigma_est;
        out.scalars["ooc_xbar"] = static_cast<double>(x_runs.ooc_indices.size());
        out.scalars["ooc_s2"] = static_cast<double>(v_runs.ooc_indices.size());
        out.alert_status = (x_runs.rule1_count > 0 || v_runs.rule1_count > 0) ? "alert"
                         : ((!x_runs.violations.empty() || !v_runs.violations.empty()) ? "warning" : "ok");
        out.analysis_summary =
            "X-Bar & S^2 chart (pooled variance = " + fmt_num(s2_bar) +
            ", sigma_p = " + fmt_num(sigma_est) + ").";

        out.tables.push_back(make_kv_table("summary", "X-Bar and S-Squared Summary", {
            {"Subgroups (k)", static_cast<int64_t>(k)},
            {"Pooled Variance (S^2 bar)", s2_bar},
            {"Pooled Std Dev", sigma_est},
            {"X-Bar Center Line", xbar_bar},
            {"S^2 LCL (first subgroup)", v_lcl[0]},
            {"S^2 UCL (first subgroup)", v_ucl[0]},
            {"X-Bar OOC", static_cast<int64_t>(x_runs.ooc_indices.size())},
            {"S^2 OOC", static_cast<int64_t>(v_runs.ooc_indices.size())}
        }, out.analysis_summary));

        out.plots.push_back(make_control_chart_plot(
            "xbar_plot", "X-Bar Chart", "Subgroup", "Sample Mean",
            stats.x_idx, stats.mean, x_lcl, xbar_bar, x_ucl, x_runs.ooc_indices, "X-Bar"));
        out.plots.push_back(make_control_chart_plot(
            "s2_plot", "S-Squared Chart", "Subgroup", "Sample Variance (S^2)",
            stats.x_idx, stats.var, v_lcl, s2_bar, v_ucl, v_runs.ooc_indices, "S^2"));
        out.tables.push_back(make_violations_table("violations", "S-Squared Violations", stats.var, v_runs, stats.labels));
        out.tables.push_back(make_violations_table("xbar_violations", "X-Bar Chart Violations", stats.mean, x_runs, stats.labels));
        out.tables.push_back(make_chart_points_table(
            "table", "S-Squared Subgroup Table", "Variance", stats.labels, stats.n, stats.var, v_lcl, s2_bar, v_ucl, v_runs));
        return out;
    }
};

// =============================================================================
// 4. XCHART — Individuals and Moving Range (I-MR) Control Charts
// =============================================================================
class XChartProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "XCHART", "Individuals Control Charts (I-MR)",
            "SPC/Control Charts/Variables/Individuals (I-MR)", "SPC",
            "Individuals (I) and Moving Range (MR) control charts using average moving range estimation.",
            "Individuals Control Charts.md",
            {"spc", "control chart", "individuals", "imr", "moving range"},
            {"IMR", "ICHART"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Observations", InputKind::NumericColumn, true, "Column of individual observations.", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"MRSpan", "Moving Range Span", OptionKind::Int, 2, 2.0, 10.0, true, {}, "Span w for moving range (default 2)."},
            {"SigmaMultiplier", "Sigma Multiplier (k)", OptionKind::Double, 3.0, 1.0, 6.0, true, {}, "Control limit multiplier."},
            {"TargetMean", "Known Mean (optional)", OptionKind::String, "", 0.0, 0.0, false, {}, "Optional target mean."},
            {"TargetSigma", "Known Sigma (optional)", OptionKind::String, "", 0.0, 0.0, false, {}, "Optional target sigma."},
            {"RunsRules", "Apply Runs Rules", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Evaluate runs rules 2-5."},
            extended_runs_option()
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Chart Summary", OutputKind::Table, true, {}},
            {"i_plot", "Individuals (I) Chart", OutputKind::Plot, true, {}},
            {"mr_plot", "Moving Range (MR) Chart", OutputKind::Plot, true, {}},
            {"violations", "Out-of-Control Signals", OutputKind::Table, true, {}},
            {"mr_violations", "MR Chart Signals", OutputKind::Table, true, {}},
            {"table", "Observations Table", OutputKind::Table, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto col_res = require_column(db, req, "Data");
        if (!col_res) return col_res.error();
        OptionReader opt(req);
        const auto sh = read_shewhart_options(opt);
        const int span = opt.integer("MRSpan", 2, 2, 10);
        if (opt.failed()) return opt.error();
        const double k_sig = sh.k;
        const RunsOptions do_runs = sh.runs;

        const auto series = extract_series(**col_res, req);
        const auto& x = series.values;
        const size_t n = x.size();
        if (n < static_cast<size_t>(span + 1)) {
            return st::core::make_error(ErrorCode::InsufficientData, "Need at least MRSpan+1 observations.");
        }
        const double x_bar = sh.mean.value_or(st::math::compute_summary_stats(x).mean);

        // Moving ranges are only taken between adjacent rows, never across a missing value.
        const auto moving = series.moving_ranges(static_cast<size_t>(span));
        const auto& mr = moving.ranges;
        if (mr.empty()) {
            return st::core::make_error(ErrorCode::InsufficientData,
                "Missing values leave no " + std::to_string(span) + " adjacent observations for a moving range.");
        }
        std::vector<double> mr_idx;
        std::vector<std::string> mr_labels;
        for (size_t end : moving.ends) {
            mr_idx.push_back(series.row_number[end]);
            mr_labels.push_back(series.labels[end]);
        }
        const double mr_bar = moving.mean();
        const auto cc = chart_constants(span);
        const double sigma_est = sh.sigma.value_or(mr_bar / cc.d2);
        if (!(sigma_est > 0.0)) {
            return st::core::make_error(ErrorCode::InsufficientData,
                "Consecutive observations do not differ, so sigma cannot be estimated. "
                "Enter a known sigma (TargetSigma).");
        }

        const double i_ucl = x_bar + k_sig * sigma_est;
        const double i_lcl = x_bar - k_sig * sigma_est;
        const double mr_cl = cc.d2 * sigma_est;
        const double mr_ucl = mr_cl + k_sig * cc.d3 * sigma_est;
        const double mr_lcl = std::max(0.0, mr_cl - k_sig * cc.d3 * sigma_est);

        const auto& idx = series.row_number;
        const auto& labels = series.labels;
        const std::vector<int> ones(n, 1);
        const auto i_runs = check_runs_rules(x, x_bar, sigma_est, k_sig, do_runs);
        const auto mr_runs = check_limits_and_runs(mr, mr_cl,
            std::vector<double>(mr.size(), mr_lcl),
            std::vector<double>(mr.size(), mr_ucl), do_runs,
            std::vector<double>(mr.size(), cc.d3 * sigma_est));

        ProcedureOutput out;
        out.procedure_id = "XCHART";
        out.title = "Individuals Control Charts (I-MR)";
        out.scalars["i_cl"] = x_bar;
        out.scalars["i_ucl"] = i_ucl;
        out.scalars["i_lcl"] = i_lcl;
        out.scalars["mr_cl"] = mr_cl;
        out.scalars["mr_ucl"] = mr_ucl;
        out.scalars["mr_lcl"] = mr_lcl;
        out.scalars["sigma_within"] = sigma_est;
        out.scalars["ooc_i"] = static_cast<double>(i_runs.ooc_indices.size());
        out.scalars["ooc_mr"] = static_cast<double>(mr_runs.ooc_indices.size());
        out.alert_status = (i_runs.rule1_count > 0 || mr_runs.rule1_count > 0) ? "alert"
                         : ((!i_runs.violations.empty() || !mr_runs.violations.empty()) ? "warning" : "ok");
        out.analysis_summary =
            "I-MR chart (n=" + std::to_string(n) + ", span=" + std::to_string(span) +
            "). CL(I)=" + fmt_num(x_bar) + ", MR-bar=" + fmt_num(mr_bar) +
            ", sigma_within=" + fmt_num(sigma_est) + ".";

        out.tables.push_back(make_kv_table("summary", "I-MR Summary", {
            {"Observations (n)", static_cast<int64_t>(n)},
            {"Moving Range Span", static_cast<int64_t>(span)},
            {"Estimated Sigma (MR-bar/d2)", sigma_est},
            {"I Center Line", x_bar},
            {"I LCL", i_lcl},
            {"I UCL", i_ucl},
            {"MR Center Line", mr_cl},
            {"MR LCL", mr_lcl},
            {"MR UCL", mr_ucl},
            {"I OOC Points", static_cast<int64_t>(i_runs.ooc_indices.size())},
            {"MR OOC Points", static_cast<int64_t>(mr_runs.ooc_indices.size())}
        }, out.analysis_summary));

        out.plots.push_back(make_control_chart_plot(
            "i_plot", "Individuals (I) Chart", "Row", "Value",
            idx, x, std::vector<double>(n, i_lcl), x_bar, std::vector<double>(n, i_ucl),
            i_runs.ooc_indices, "Individuals"));
        out.plots.push_back(make_control_chart_plot(
            "mr_plot", "Moving Range (MR) Chart", "Row", "Moving Range",
            mr_idx, mr, std::vector<double>(mr.size(), mr_lcl), mr_cl, std::vector<double>(mr.size(), mr_ucl),
            mr_runs.ooc_indices, "MR"));
        out.tables.push_back(make_violations_table("violations", "I Chart Violations", x, i_runs, labels));
        out.tables.push_back(make_violations_table("mr_violations", "MR Chart Violations", mr, mr_runs, mr_labels));
        out.tables.push_back(make_chart_points_table(
            "table", "I Chart Values", "X", labels, ones, x,
            std::vector<double>(n, i_lcl), x_bar, std::vector<double>(n, i_ucl), i_runs));
        return out;
    }
};

// =============================================================================
// 5. MEDIANRCHART — Median and Range Charts
// =============================================================================
class MedianRChartProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "MEDIANRCHART", "Median and Range Charts",
            "SPC/Control Charts/Variables/Median and Range", "SPC",
            "Robust subgroup Median (X-tilde) and Range (R) control charts.",
            "Median and Range Charts.md",
            {"spc", "control chart", "median", "range"},
            {"MEDIANR"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Data Column(s)", InputKind::NumericColumnList, true, "Single or multiple subgroup columns.", ""},
            {"Subgroup", "Subgroup ID Column", InputKind::AnyColumn, false, "Optional subgroup ID column.", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"SubgroupSize", "Subgroup Size", OptionKind::Int, 5, 2.0, 100.0, true, {}, "Fixed subgroup size."},
            {"SigmaMultiplier", "Sigma Multiplier (k)", OptionKind::Double, 3.0, 1.0, 6.0, true, {}, "Control limit multiplier."},
            {"RunsRules", "Apply Runs Rules", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Evaluate runs rules 2-5."},
            extended_runs_option()
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Chart Summary", OutputKind::Table, true, {}},
            {"median_plot", "Median Chart", OutputKind::Plot, true, {}},
            {"r_plot", "R Chart", OutputKind::Plot, true, {}},
            {"violations", "Out-of-Control Signals", OutputKind::Table, true, {}},
            {"r_violations", "R Chart Signals", OutputKind::Table, true, {}},
            {"table", "Subgroup Data", OutputKind::Table, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto sg_res = extract_subgroups(db, req, "Data", "Subgroup", 5);
        if (!sg_res) return sg_res.error();
        const auto stats = compute_subgroup_stats(sg_res->groups);
        const size_t k = stats.median.size();
        OptionReader opt(req);
        const double k_sig = opt.number("SigmaMultiplier", 3.0, 1.0, 6.0);
        const RunsOptions do_runs = read_runs_options(opt);
        if (opt.failed()) return opt.error();

        const double med_cl = st::math::compute_summary_stats(stats.median).median;
        double r_sum = 0.0;
        double sig_sum = 0.0;
        for (size_t i = 0; i < k; ++i) {
            r_sum += stats.range[i];
            sig_sum += stats.range[i] / const_d2(stats.n[i]);
        }
        const double r_bar = r_sum / static_cast<double>(k);
        const double sigma_est = sig_sum / static_cast<double>(k);
        if (!(sigma_est > 0.0)) {
            return st::core::make_error(ErrorCode::InsufficientData,
                "The values do not vary within subgroups, so sigma cannot be estimated.");
        }

        std::vector<double> m_lcl(k), m_ucl(k), m_sig(k);
        std::vector<double> r_lcl(k), r_ucl(k), r_cl(k), r_sig(k);
        for (size_t i = 0; i < k; ++i) {
            const int ni = stats.n[i];
            const auto cc = chart_constants(ni);
            const double m3 = const_m3_median_factor(ni);
            m_sig[i] = m3 * sigma_est / std::sqrt(static_cast<double>(ni));
            m_lcl[i] = med_cl - k_sig * m_sig[i];
            m_ucl[i] = med_cl + k_sig * m_sig[i];
            r_cl[i] = cc.d2 * sigma_est;
            r_sig[i] = cc.d3 * sigma_est;
            r_lcl[i] = std::max(0.0, r_cl[i] - k_sig * r_sig[i]);
            r_ucl[i] = r_cl[i] + k_sig * r_sig[i];
        }

        const auto m_runs = check_runs_rules(stats.median, med_cl, m_sig, k_sig, do_runs);
        const auto r_runs = check_limits_and_runs(stats.range, r_cl, r_lcl, r_ucl, do_runs, r_sig);

        ProcedureOutput out;
        out.procedure_id = "MEDIANRCHART";
        out.warnings = sg_res->notes;
        out.title = "Median and Range Charts";
        out.scalars["median_cl"] = med_cl;
        out.scalars["median_ucl"] = m_ucl[0];
        out.scalars["median_lcl"] = m_lcl[0];
        out.scalars["r_cl"] = r_bar;
        out.scalars["sigma_within"] = sigma_est;
        out.alert_status = (m_runs.rule1_count > 0 || r_runs.rule1_count > 0) ? "alert"
                         : ((!m_runs.violations.empty() || !r_runs.violations.empty()) ? "warning" : "ok");
        out.analysis_summary = "Median & R chart across " + std::to_string(k) + " subgroups. CL(Median)=" +
                               fmt_num(med_cl) + ", CL(R)=" + fmt_num(r_bar) + ".";

        out.tables.push_back(make_kv_table("summary", "Median and R Summary", {
            {"Subgroups (k)", static_cast<int64_t>(k)},
            {"Median Center Line", med_cl},
            {"Median LCL (first)", m_lcl[0]},
            {"Median UCL (first)", m_ucl[0]},
            {"R Center Line", r_bar},
            {"Estimated Sigma", sigma_est},
            {"Median OOC", static_cast<int64_t>(m_runs.ooc_indices.size())},
            {"R OOC", static_cast<int64_t>(r_runs.ooc_indices.size())}
        }, out.analysis_summary));
        out.plots.push_back(make_control_chart_plot(
            "median_plot", "Median Chart", "Subgroup", "Sample Median",
            stats.x_idx, stats.median, m_lcl, med_cl, m_ucl, m_runs.ooc_indices, "Median"));
        out.plots.push_back(make_control_chart_plot(
            "r_plot", "R Chart", "Subgroup", "Sample Range",
            stats.x_idx, stats.range, r_lcl, r_cl, r_ucl, r_runs.ooc_indices, "Range"));
        out.tables.push_back(make_violations_table("violations", "Median Chart Violations", stats.median, m_runs, stats.labels));
        out.tables.push_back(make_violations_table("r_violations", "R Chart Violations", stats.range, r_runs, stats.labels));
        out.tables.push_back(make_chart_points_table(
            "table", "Subgroup Table", "Median", stats.labels, stats.n, stats.median, m_lcl, med_cl, m_ucl, m_runs));
        return out;
    }
};

// =============================================================================
// 6. TOOLWEARCHART — Regression-adjusted control chart for linear tool wear
// =============================================================================
class ToolwearChartProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "TOOLWEARCHART", "Toolwear Charts",
            "SPC/Control Charts/Variables/Toolwear", "SPC",
            "Control chart around a linear drift/toolwear trend line using OLS regression residuals.",
            "Toolwear Charts.md",
            {"spc", "control chart", "toolwear", "drift", "regression"},
            {"TOOLWEAR"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Measurement Column(s)", InputKind::NumericColumnList, true,
             "One column of individual or grouped observations, or several columns with one subgroup per row.", ""},
            {"Subgroup", "Subgroup ID Column", InputKind::AnyColumn, false,
             "Optional column identifying the subgroups of single-column data.", ""},
            {"Ranges", "Subgroup Ranges Column", InputKind::NumericColumn, false,
             "For subgroup statistics computed elsewhere: Data then holds the subgroup means.", ""},
            {"Sizes", "Subgroup Sizes Column", InputKind::NumericColumn, false,
             "Subgroup sizes that belong to the means and ranges.", ""},
            {"Time", "Time / Index Column", InputKind::NumericColumn, false,
             "Optional time index (defaults to 1..n). For grouped data the average within each subgroup is used.", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"SubgroupSize", "Subgroup Size", OptionKind::Int, 1, 1.0, 100.0, true, {},
             "1 for individual observations; m when each m consecutive rows form a subgroup."},
            {"SigmaMultiplier", "Sigma Multiplier (k)", OptionKind::Double, 3.0, 1.0, 6.0, true, {}, "Control limit multiplier."},
            {"RunsRules", "Apply Runs Rules", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Evaluate runs rules on residuals."},
            extended_runs_option()
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Trend Summary", OutputKind::Table, true, {}},
            {"trend_plot", "Toolwear Control Chart", OutputKind::Plot, true, {}},
            {"resid_plot", "Residuals Chart", OutputKind::Plot, true, {}},
            {"violations", "Out-of-Control Signals", OutputKind::Table, true, {}},
            {"r_plot", "Range Chart (grouped data)", OutputKind::Plot, true, {}},
            {"r_violations", "Range Chart Signals (grouped data)", OutputKind::Table, true, {}},
            {"table", "Toolwear Chart Report (grouped data)", OutputKind::Table, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        OptionReader opt(req);
        const int size = opt.integer("SubgroupSize", 1, 1, 100);
        const double k_sig = opt.number("SigmaMultiplier", 3.0, 1.0, 6.0);
        const RunsOptions do_runs = read_runs_options(opt);
        if (opt.failed()) return opt.error();
        auto t_col = optional_column(db, req, "Time");
        if (!t_col) return t_col.error();
        const std::string t_name = req.input_str("Time");
        const std::string x_label = t_name.empty() ? "Index" : t_name;

        if (req.input_list("Data").size() > 1 || size > 1 || !req.input_str("Subgroup").empty() ||
            !req.input_str("Ranges").empty() || !req.input_str("Sizes").empty()) {
            return run_grouped(db, req, *t_col, x_label, k_sig, do_runs);
        }
        auto y_col = require_column(db, req, "Data");
        if (!y_col) return y_col.error();

        std::vector<double> t_vals;
        OrderedSeries series;
        if (*t_col) {
            // Limits come from differences between successive residuals, so put rows in time order.
            const auto paired = extract_paired_numeric(**t_col, **y_col, req);
            std::vector<size_t> order(paired.x.size());
            std::iota(order.begin(), order.end(), size_t{0});
            std::stable_sort(order.begin(), order.end(),
                             [&](size_t a, size_t b) { return paired.x[a] < paired.x[b]; });
            for (size_t i : order) {
                t_vals.push_back(paired.x[i]);
                series.values.push_back(paired.y[i]);
                series.labels.push_back(std::to_string(paired.row_indices[i] + 1));
            }
            if (!t_vals.empty() && t_vals.front() == t_vals.back()) {
                return st::core::make_error(ErrorCode::InvalidArgument,
                    "All values of " + t_name + " are equal, so no trend line can be fitted.");
            }
        } else {
            series = extract_series(**y_col, req);
            t_vals = series.position;
        }
        const auto& y_vals = series.values;
        const size_t n = y_vals.size();
        if (n < 4) return st::core::make_error(ErrorCode::InsufficientData, "Need at least 4 observations.");

        Eigen::MatrixXd X(static_cast<Eigen::Index>(n), 2);
        Eigen::VectorXd y(static_cast<Eigen::Index>(n));
        for (size_t i = 0; i < n; ++i) {
            X(static_cast<Eigen::Index>(i), 0) = 1.0;
            X(static_cast<Eigen::Index>(i), 1) = t_vals[i];
            y(static_cast<Eigen::Index>(i)) = y_vals[i];
        }
        auto ols = st::math::fit_ols(X, y, true);
        if (!ols) return ols.error();

        const double intercept = ols->beta(0);
        const double slope = ols->beta(1);

        std::vector<double> resid(n), fitted(n), lcl(n), ucl(n);
        double magnitude = 0.0;
        for (size_t i = 0; i < n; ++i) {
            magnitude = std::max(magnitude, std::abs(y_vals[i]));
            fitted[i] = ols->fitted(static_cast<Eigen::Index>(i));
            resid[i] = ols->residuals(static_cast<Eigen::Index>(i));
        }
        const auto moving = series.moving_ranges_of(resid);
        const double sigma_mr = moving.mean() / const_d2(2);
        // Residuals of an exact fit are rounding noise, not process variation.
        if (moving.ranges.empty() || !(sigma_mr > 1e-10 * magnitude)) {
            return st::core::make_error(ErrorCode::InsufficientData,
                "The measurements follow the trend line exactly, so sigma cannot be estimated.");
        }
        for (size_t i = 0; i < n; ++i) {
            lcl[i] = fitted[i] - k_sig * sigma_mr;
            ucl[i] = fitted[i] + k_sig * sigma_mr;
        }
        const auto runs = check_runs_rules(resid, 0.0, sigma_mr, k_sig, do_runs);

        ProcedureOutput out;
        out.procedure_id = "TOOLWEARCHART";
        out.title = "Toolwear Charts";
        out.scalars["intercept"] = intercept;
        out.scalars["slope"] = slope;
        out.scalars["r_squared"] = ols->r_squared;
        out.scalars["sigma_mr"] = sigma_mr;
        out.scalars["rmse"] = ols->rmse;
        out.scalars["ooc_count"] = static_cast<double>(runs.ooc_indices.size());
        out.alert_status = alert_status_from_runs(runs);
        out.analysis_summary = "Linear toolwear trend: y = " + fmt_num(intercept) + " + " +
                               fmt_num(slope) + "*t (R^2=" + fmt_num(ols->r_squared) +
                               ", sigma_MR=" + fmt_num(sigma_mr) + ").";

        out.tables.push_back(make_kv_table("summary", "Toolwear Regression Summary", {
            {"Observations (n)", static_cast<int64_t>(n)},
            {"Intercept", intercept},
            {"Slope (wear rate)", slope},
            {"Slope p-value", ols->p_value(1)},
            {"R-Squared", ols->r_squared},
            {"RMSE", ols->rmse},
            {"Short-Term Sigma (MR-bar/d2)", sigma_mr},
            {"OOC Points", static_cast<int64_t>(runs.ooc_indices.size())}
        }, out.analysis_summary));

        PlotSpec trend_plot;
        trend_plot.key = "trend_plot";
        trend_plot.title = "Toolwear Control Chart";
        trend_plot.kind = PlotKind::ControlChart;
        trend_plot.x_label = x_label;
        trend_plot.y_label = (*y_col)->name;
        trend_plot.series.push_back({"Observed", PlotKind::ControlChart, t_vals, y_vals, {}, {}, lcl, ucl, {}, {}, {}, "#2563EB", "solid", 2.0, 5.0, true, true});
        trend_plot.series.push_back({"Trend CL", PlotKind::Line, t_vals, fitted, {}, {}, {}, {}, {}, {}, {}, "#16A34A", "solid", 2.0, 0.0, false, true});
        trend_plot.series.push_back({"UCL", PlotKind::Line, t_vals, ucl, {}, {}, {}, {}, {}, {}, {}, "#DC2626", "dash", 1.5, 0.0, false, true});
        trend_plot.series.push_back({"LCL", PlotKind::Line, t_vals, lcl, {}, {}, {}, {}, {}, {}, {}, "#DC2626", "dash", 1.5, 0.0, false, true});
        out.plots.push_back(std::move(trend_plot));

        out.plots.push_back(make_control_chart_plot(
            "resid_plot", "Toolwear Residuals Chart", x_label, "Residual",
            t_vals, resid, std::vector<double>(n, -k_sig * sigma_mr), 0.0,
            std::vector<double>(n, k_sig * sigma_mr), runs.ooc_indices, "Residual"));
        out.tables.push_back(make_violations_table("violations", "Residual Violations", resid, runs, series.labels));
        return out;
    }

private:
    // Subgroup means around a trend line, with sigma from the average range.
    static Result<ProcedureOutput> run_grouped(const DataBook& db, const ProcedureRequest& req,
                                               const st::model::Column* time, const std::string& x_label,
                                               double k_sig, const RunsOptions& rules) {
        struct Point { std::string label; double mean; double range; int n; double t; };
        std::vector<Point> points;
        ProcedureOutput out;
        const auto time_at = [&](size_t row) {
            return time && row < time->size() ? time->as_double(row) : std::numeric_limits<double>::quiet_NaN();
        };

        auto r_col = optional_column(db, req, "Ranges");
        if (!r_col) return r_col.error();
        auto n_col = optional_column(db, req, "Sizes");
        if (!n_col) return n_col.error();
        if (*r_col || *n_col) {
            if (!(*r_col && *n_col) || req.input_list("Data").size() != 1) {
                return st::core::make_error(ErrorCode::InvalidArgument,
                    "Subgroup statistics need one Data column of means, a Ranges column and a Sizes column.");
            }
            auto m_col = require_column(db, req, "Data");
            if (!m_col) return m_col.error();
            auto label_col = optional_column(db, req, "Subgroup");
            if (!label_col) return label_col.error();
            const size_t rows = std::min({(*m_col)->size(), (*r_col)->size(), (*n_col)->size()});
            for (size_t r = 0; r < rows; ++r) {
                if (req.is_row_excluded(r)) continue;
                const double mean = (*m_col)->as_double(r), range = (*r_col)->as_double(r), n = (*n_col)->as_double(r);
                if (!st::core::is_finite_data(mean) || !st::core::is_finite_data(range) || !st::core::is_finite_data(n)) continue;
                if (range < 0.0 || n < 2.0 || n > 1000.0 || n != std::floor(n)) {
                    return st::core::make_error(ErrorCode::InvalidArgument, "Row " + std::to_string(r + 1) +
                        ": the range must not be negative and the size must be a whole number from 2 to 1000.");
                }
                const bool named = *label_col && r < (*label_col)->size() && !(*label_col)->is_missing(r);
                points.push_back({named ? (*label_col)->as_string(r) : std::to_string(r + 1), mean, range,
                                  static_cast<int>(n), time_at(r)});
            }
        } else {
            auto sg = extract_subgroups(db, req, "Data", "Subgroup", 1);
            if (!sg) return sg.error();
            out.warnings = sg->notes;
            const auto stats = compute_subgroup_stats(sg->groups);
            for (size_t i = 0; i < sg->groups.size(); ++i) {
                double sum = 0.0, count = 0.0;
                for (size_t r : sg->groups[i].rows) {
                    const double t = time_at(r);
                    if (!st::core::is_finite_data(t)) continue;
                    sum += t;
                    count += 1.0;
                }
                points.push_back({stats.labels[i], stats.mean[i], stats.range[i], stats.n[i],
                                  count > 0.0 ? sum / count : std::numeric_limits<double>::quiet_NaN()});
            }
        }
        if (time) {
            const size_t before = points.size();
            std::erase_if(points, [](const Point& p) { return !st::core::is_finite_data(p.t); });
            if (points.size() < before) {
                out.warnings.push_back(std::to_string(before - points.size()) + " subgroup(s) without a time value were left out.");
            }
            std::stable_sort(points.begin(), points.end(), [](const Point& a, const Point& b) { return a.t < b.t; });
        } else {
            for (size_t i = 0; i < points.size(); ++i) points[i].t = static_cast<double>(i + 1);
        }
        const size_t k = points.size();
        if (k < 3) return st::core::make_error(ErrorCode::InsufficientData, "Need at least 3 subgroups.");
        if (points.front().t == points.back().t) {
            return st::core::make_error(ErrorCode::InvalidArgument,
                "All values of " + x_label + " are equal, so no trend line can be fitted.");
        }

        double sigma = 0.0;
        for (const Point& p : points) sigma += p.range / const_d2(p.n) / static_cast<double>(k);
        if (!(sigma > 0.0)) {
            return st::core::make_error(ErrorCode::InsufficientData,
                "The values do not vary within subgroups, so sigma cannot be estimated.");
        }
        // Least squares line through the plotted means.
        Eigen::MatrixXd X(static_cast<Eigen::Index>(k), 2);
        Eigen::VectorXd y(static_cast<Eigen::Index>(k));
        for (size_t i = 0; i < k; ++i) {
            X(static_cast<Eigen::Index>(i), 0) = 1.0;
            X(static_cast<Eigen::Index>(i), 1) = points[i].t;
            y(static_cast<Eigen::Index>(i)) = points[i].mean;
        }
        auto ols = st::math::fit_ols(X, y, true);
        if (!ols) return ols.error();
        const double intercept = ols->beta(0), slope = ols->beta(1);

        std::vector<std::string> labels;
        std::vector<int> n;
        std::vector<double> t, mean, resid, fitted, x_sig, lcl, ucl, range, r_cl, r_sig, r_lcl, r_ucl;
        for (size_t i = 0; i < k; ++i) {
            const Point& p = points[i];
            const auto cc = chart_constants(p.n);
            labels.push_back(p.label);
            n.push_back(p.n);
            t.push_back(p.t);
            mean.push_back(p.mean);
            range.push_back(p.range);
            fitted.push_back(intercept + slope * p.t);
            resid.push_back(ols->residuals(static_cast<Eigen::Index>(i)));
            x_sig.push_back(sigma / std::sqrt(static_cast<double>(p.n)));
            lcl.push_back(fitted[i] - k_sig * x_sig[i]);
            ucl.push_back(fitted[i] + k_sig * x_sig[i]);
            r_cl.push_back(cc.d2 * sigma);
            r_sig.push_back(cc.d3 * sigma);
            r_lcl.push_back(std::max(0.0, r_cl[i] - k_sig * r_sig[i]));
            r_ucl.push_back(r_cl[i] + k_sig * r_sig[i]);
        }
        const auto runs = check_runs_rules(resid, 0.0, x_sig, k_sig, rules);
        const auto r_runs = check_limits_and_runs(range, r_cl, r_lcl, r_ucl, rules, r_sig);

        out.procedure_id = "TOOLWEARCHART";
        out.title = "Toolwear Charts";
        out.scalars["intercept"] = intercept;
        out.scalars["slope"] = slope;
        out.scalars["sigma_within"] = sigma;
        out.scalars["subgroups"] = static_cast<double>(k);
        out.scalars["cl_last"] = fitted.back();
        out.scalars["ucl_last"] = ucl.back();
        out.scalars["lcl_last"] = lcl.back();
        out.scalars["r_cl"] = r_cl.front();
        out.scalars["r_ucl"] = r_ucl.front();
        out.scalars["r_lcl"] = r_lcl.front();
        out.scalars["ooc_count"] = static_cast<double>(runs.ooc_indices.size());
        out.scalars["ooc_r"] = static_cast<double>(r_runs.ooc_indices.size());
        const std::string status = alert_status_from_runs(runs), r_status = alert_status_from_runs(r_runs);
        out.alert_status = (status == "alert" || r_status == "alert") ? "alert" : (status == "ok" ? r_status : status);
        out.analysis_summary = "Linear toolwear trend of " + std::to_string(k) + " subgroup means: " + fmt_num(intercept, 6) +
                               " + " + fmt_num(slope, 6) + "*t, sigma from ranges=" + fmt_num(sigma, 6) + ", OOC: means=" +
                               std::to_string(runs.ooc_indices.size()) + ", ranges=" + std::to_string(r_runs.ooc_indices.size()) + ".";

        std::vector<std::pair<std::string, CellValue>> kv = {
            {"Subgroups", static_cast<int64_t>(k)},
            {"Intercept", intercept},
            {"Slope (wear rate)", slope}
        };
        if (std::isfinite(ols->r_squared)) {
            out.scalars["r_squared"] = ols->r_squared;
            kv.push_back({"R-Squared", ols->r_squared});
        }
        if (std::isfinite(ols->rmse)) {
            out.scalars["rmse"] = ols->rmse;
            kv.push_back({"RMSE of the Means", ols->rmse});
        }
        kv.push_back({"Process Sigma (from average range)", sigma});
        kv.push_back({"Center Line (last subgroup)", fitted.back()});
        kv.push_back({"UCL (last subgroup)", ucl.back()});
        kv.push_back({"LCL (last subgroup)", lcl.back()});
        kv.push_back({"Range Chart Center Line", r_cl.front()});
        kv.push_back({"Range Chart UCL", r_ucl.front()});
        kv.push_back({"Range Chart LCL", r_lcl.front()});
        kv.push_back({"OOC Means", static_cast<int64_t>(runs.ooc_indices.size())});
        kv.push_back({"OOC Ranges", static_cast<int64_t>(r_runs.ooc_indices.size())});
        out.tables.push_back(make_kv_table("summary", "Toolwear Regression Summary", kv, out.analysis_summary));
        out.plots.push_back(make_control_chart_plot("trend_plot", "Toolwear Control Chart", x_label, "Subgroup Mean",
                                                    t, mean, lcl, fitted, ucl, runs.ooc_indices, "Mean"));
        std::vector<double> d_lcl, d_ucl;
        for (double sd : x_sig) {
            d_lcl.push_back(-k_sig * sd);
            d_ucl.push_back(k_sig * sd);
        }
        out.plots.push_back(make_control_chart_plot("resid_plot", "Toolwear Residuals Chart", x_label, "Residual",
                                                    t, resid, d_lcl, 0.0, d_ucl, runs.ooc_indices, "Residual"));
        out.plots.push_back(make_control_chart_plot("r_plot", "Range Chart", x_label, "Range",
                                                    t, range, r_lcl, r_cl, r_ucl, r_runs.ooc_indices, "Range"));
        out.tables.push_back(make_violations_table("violations", "Toolwear Chart Violations", mean, runs, labels));
        out.tables.push_back(make_violations_table("r_violations", "Range Chart Violations", range, r_runs, labels));
        out.tables.push_back(make_chart_points_table("table", "Toolwear Chart Report", "Mean", labels, n, mean,
                                                     lcl, fitted, ucl, runs));
        return out;
    }
};

}  // namespace

std::shared_ptr<st::engine::IProcedure> make_individuals_chart() { return std::make_shared<XChartProc>(); }
std::shared_ptr<st::engine::IProcedure> make_xbar_r_chart() { return std::make_shared<XBarRChartProc>(); }

void register_var_charts(ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<XBarRChartProc>());
    registry.register_procedure(std::make_shared<XBarSChartProc>());
    registry.register_procedure(std::make_shared<XBarSSChartProc>());
    registry.register_procedure(std::make_shared<XChartProc>());
    registry.register_procedure(std::make_shared<MedianRChartProc>());
    registry.register_procedure(std::make_shared<ToolwearChartProc>());
}

}  // namespace st::proc::spc
