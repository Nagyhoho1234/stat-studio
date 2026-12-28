#include "spc_common.hpp"

#include "st/math/linalg.hpp"

#include <cmath>
#include <numeric>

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
             "Evaluate Western Electric / Nelson runs rules 1-4."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Chart Summary", OutputKind::Table, true, {}},
            {"xbar_plot", "X-Bar Chart", OutputKind::Plot, true, {}},
            {"r_plot", "R Chart", OutputKind::Plot, true, {}},
            {"violations", "Out-of-Control Signals", OutputKind::Table, true, {}},
            {"table", "Subgroup Data", OutputKind::Table, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto sg_res = extract_subgroups(db, req, "Data", "Subgroup", 5, false);
        if (!sg_res) return sg_res.error();
        const auto sgs = std::move(*sg_res);
        const auto stats = compute_subgroup_stats(sgs);
        const size_t k = sgs.size();

        const double k_sig = std::max(1.0, req.option_double("SigmaMultiplier", 3.0));
        const bool do_runs = req.option_bool("RunsRules", true);
        const auto known_mu = opt_double_if_present(req, "TargetMean");
        const auto known_sigma = opt_double_if_present(req, "TargetSigma");

        const double xbar_bar = known_mu.value_or(weighted_grand_mean(stats));
        double r_bar = 0.0;
        double sigma_est = 0.0;
        if (known_sigma.has_value() && *known_sigma > 0.0) {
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

        std::vector<double> x_lcl(k), x_ucl(k), x_sig(k);
        std::vector<double> r_lcl(k), r_ucl(k);
        for (size_t i = 0; i < k; ++i) {
            const int ni = stats.n[i];
            const auto cc = chart_constants(ni);
            x_sig[i] = sigma_est / std::sqrt(static_cast<double>(ni));
            x_lcl[i] = xbar_bar - k_sig * x_sig[i];
            x_ucl[i] = xbar_bar + k_sig * x_sig[i];

            const double r_cl_i = cc.d2 * sigma_est;
            const double r_sig_i = cc.d3 * sigma_est;
            r_lcl[i] = std::max(0.0, r_cl_i - k_sig * r_sig_i);
            r_ucl[i] = r_cl_i + k_sig * r_sig_i;
        }

        const auto x_runs = check_runs_rules(stats.mean, xbar_bar, x_sig, k_sig, do_runs);
        const auto r_runs = check_limits_and_runs(stats.range, r_bar, r_lcl, r_ucl, do_runs);

        ProcedureOutput out;
        out.procedure_id = "XBARRCHART";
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
            stats.x_idx, stats.range, r_lcl, r_bar, r_ucl, r_runs.ooc_indices, "Range"));

        out.tables.push_back(make_violations_table("violations", "X-Bar Chart Violations", stats.mean, x_runs));
        out.tables.push_back(make_violations_table("r_violations", "R Chart Violations", stats.range, r_runs));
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
            {"RunsRules", "Apply Runs Rules", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Evaluate runs rules 1-4."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Chart Summary", OutputKind::Table, true, {}},
            {"xbar_plot", "X-Bar Chart", OutputKind::Plot, true, {}},
            {"s_plot", "S Chart", OutputKind::Plot, true, {}},
            {"violations", "Out-of-Control Signals", OutputKind::Table, true, {}},
            {"table", "Subgroup Data", OutputKind::Table, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto sg_res = extract_subgroups(db, req, "Data", "Subgroup", 5, false);
        if (!sg_res) return sg_res.error();
        const auto stats = compute_subgroup_stats(*sg_res);
        const size_t k = stats.mean.size();
        const double k_sig = std::max(1.0, req.option_double("SigmaMultiplier", 3.0));
        const bool do_runs = req.option_bool("RunsRules", true);
        const double xbar_bar = opt_double_if_present(req, "TargetMean").value_or(weighted_grand_mean(stats));
        const auto known_sigma = opt_double_if_present(req, "TargetSigma");

        // Pooled unbiased variance estimate for unequal n; reduces to s_bar / c4 for equal n
        double sigma_est = 0.0;
        double s_bar = 0.0;
        if (known_sigma.has_value() && *known_sigma > 0.0) {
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

        std::vector<double> x_lcl(k), x_ucl(k), x_sig(k);
        std::vector<double> s_lcl(k), s_ucl(k);
        for (size_t i = 0; i < k; ++i) {
            const int ni = stats.n[i];
            const double c4 = const_c4(ni);
            x_sig[i] = sigma_est / std::sqrt(static_cast<double>(ni));
            x_lcl[i] = xbar_bar - k_sig * x_sig[i];
            x_ucl[i] = xbar_bar + k_sig * x_sig[i];

            const double s_cl_i = c4 * sigma_est;
            const double s_sd_i = sigma_est * std::sqrt(std::max(0.0, 1.0 - c4 * c4));
            s_lcl[i] = std::max(0.0, s_cl_i - k_sig * s_sd_i);
            s_ucl[i] = s_cl_i + k_sig * s_sd_i;
        }

        const auto x_runs = check_runs_rules(stats.mean, xbar_bar, x_sig, k_sig, do_runs);
        const auto s_runs = check_limits_and_runs(stats.stdev, s_bar, s_lcl, s_ucl, do_runs);

        ProcedureOutput out;
        out.procedure_id = "XBARSCHART";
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
            stats.x_idx, stats.stdev, s_lcl, s_bar, s_ucl, s_runs.ooc_indices, "S"));
        out.tables.push_back(make_violations_table("violations", "X-Bar Chart Violations", stats.mean, x_runs));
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
            {"Alpha", "False Alarm Probability (alpha)", OptionKind::Double, 0.0027, 0.0001, 0.1, true, {},
             "Two-sided tail probability for S^2 chi-squared limits (default 0.0027)."},
            {"RunsRules", "Apply Runs Rules", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Evaluate runs rules 1-4."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Chart Summary", OutputKind::Table, true, {}},
            {"xbar_plot", "X-Bar Chart", OutputKind::Plot, true, {}},
            {"s2_plot", "S-Squared Chart", OutputKind::Plot, true, {}},
            {"violations", "Out-of-Control Signals", OutputKind::Table, true, {}},
            {"table", "Subgroup Data", OutputKind::Table, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto sg_res = extract_subgroups(db, req, "Data", "Subgroup", 5, false);
        if (!sg_res) return sg_res.error();
        const auto stats = compute_subgroup_stats(*sg_res);
        const size_t k = stats.mean.size();
        const double alpha = std::clamp(req.option_double("Alpha", 0.0027), 1e-6, 0.2);
        const bool do_runs = req.option_bool("RunsRules", true);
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

        std::vector<double> x_lcl(k), x_ucl(k), x_sig(k);
        std::vector<double> v_lcl(k), v_ucl(k);
        for (size_t i = 0; i < k; ++i) {
            const double df = static_cast<double>(stats.n[i] - 1);
            x_sig[i] = sigma_est / std::sqrt(static_cast<double>(stats.n[i]));
            x_lcl[i] = xbar_bar - k_sig * x_sig[i];
            x_ucl[i] = xbar_bar + k_sig * x_sig[i];

            v_lcl[i] = s2_bar * st::math::chi2_quantile(alpha * 0.5, df) / df;
            v_ucl[i] = s2_bar * st::math::chi2_quantile(1.0 - alpha * 0.5, df) / df;
        }

        const auto x_runs = check_runs_rules(stats.mean, xbar_bar, x_sig, k_sig, do_runs);
        const auto v_runs = check_limits_and_runs(stats.var, s2_bar, v_lcl, v_ucl, do_runs);

        ProcedureOutput out;
        out.procedure_id = "XBARSSCHART";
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
        out.tables.push_back(make_violations_table("violations", "S-Squared Violations", stats.var, v_runs));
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
            {"RunsRules", "Apply Runs Rules", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Evaluate runs rules 1-4."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Chart Summary", OutputKind::Table, true, {}},
            {"i_plot", "Individuals (I) Chart", OutputKind::Plot, true, {}},
            {"mr_plot", "Moving Range (MR) Chart", OutputKind::Plot, true, {}},
            {"violations", "Out-of-Control Signals", OutputKind::Table, true, {}},
            {"table", "Observations Table", OutputKind::Table, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto col_res = require_column(db, req, "Data");
        if (!col_res) return col_res.error();
        const auto x = extract_numeric_column(**col_res, req);
        const size_t n = x.size();
        const int span = std::clamp(req.option_int("MRSpan", 2), 2, 10);
        if (n < static_cast<size_t>(span + 1)) {
            return st::core::make_error(ErrorCode::InsufficientData, "Need at least MRSpan+1 observations.");
        }
        const double k_sig = std::max(1.0, req.option_double("SigmaMultiplier", 3.0));
        const bool do_runs = req.option_bool("RunsRules", true);

        const auto ss = st::math::compute_summary_stats(x);
        const double x_bar = opt_double_if_present(req, "TargetMean").value_or(ss.mean);

        std::vector<double> mr;
        std::vector<double> mr_idx;
        mr.reserve(n - static_cast<size_t>(span) + 1);
        mr_idx.reserve(mr.capacity());
        double mr_sum = 0.0;
        for (size_t i = static_cast<size_t>(span - 1); i < n; ++i) {
            double lo = x[i], hi = x[i];
            for (int j = 1; j < span; ++j) {
                const double v = x[i - static_cast<size_t>(j)];
                lo = std::min(lo, v);
                hi = std::max(hi, v);
            }
            const double r = hi - lo;
            mr.push_back(r);
            mr_idx.push_back(static_cast<double>(i + 1));
            mr_sum += r;
        }
        const double mr_bar = mr_sum / static_cast<double>(mr.size());
        const auto cc = chart_constants(span);
        const auto known_sigma = opt_double_if_present(req, "TargetSigma");
        const double sigma_est = (known_sigma && *known_sigma > 0.0) ? *known_sigma : (mr_bar / cc.d2);

        const double i_ucl = x_bar + k_sig * sigma_est;
        const double i_lcl = x_bar - k_sig * sigma_est;
        const double mr_cl = cc.d2 * sigma_est;
        const double mr_ucl = mr_cl + k_sig * cc.d3 * sigma_est;
        const double mr_lcl = std::max(0.0, mr_cl - k_sig * cc.d3 * sigma_est);

        std::vector<double> idx(n);
        std::vector<std::string> labels(n);
        std::vector<int> ones(n, 1);
        for (size_t i = 0; i < n; ++i) {
            idx[i] = static_cast<double>(i + 1);
            labels[i] = std::to_string(i + 1);
        }
        const auto i_runs = check_runs_rules(x, x_bar, sigma_est, k_sig, do_runs);
        const auto mr_runs = check_limits_and_runs(mr, mr_cl,
            std::vector<double>(mr.size(), mr_lcl),
            std::vector<double>(mr.size(), mr_ucl), do_runs);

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
            "i_plot", "Individuals (I) Chart", "Observation", "Value",
            idx, x, std::vector<double>(n, i_lcl), x_bar, std::vector<double>(n, i_ucl),
            i_runs.ooc_indices, "Individuals"));
        out.plots.push_back(make_control_chart_plot(
            "mr_plot", "Moving Range (MR) Chart", "Observation", "Moving Range",
            mr_idx, mr, std::vector<double>(mr.size(), mr_lcl), mr_cl, std::vector<double>(mr.size(), mr_ucl),
            mr_runs.ooc_indices, "MR"));
        out.tables.push_back(make_violations_table("violations", "I Chart Violations", x, i_runs));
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
            {"RunsRules", "Apply Runs Rules", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Evaluate runs rules 1-4."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Chart Summary", OutputKind::Table, true, {}},
            {"median_plot", "Median Chart", OutputKind::Plot, true, {}},
            {"r_plot", "R Chart", OutputKind::Plot, true, {}},
            {"violations", "Out-of-Control Signals", OutputKind::Table, true, {}},
            {"table", "Subgroup Data", OutputKind::Table, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto sg_res = extract_subgroups(db, req, "Data", "Subgroup", 5, false);
        if (!sg_res) return sg_res.error();
        const auto stats = compute_subgroup_stats(*sg_res);
        const size_t k = stats.median.size();
        const double k_sig = std::max(1.0, req.option_double("SigmaMultiplier", 3.0));
        const bool do_runs = req.option_bool("RunsRules", true);

        const double med_cl = st::math::compute_summary_stats(stats.median).median;
        double r_sum = 0.0;
        double sig_sum = 0.0;
        for (size_t i = 0; i < k; ++i) {
            r_sum += stats.range[i];
            sig_sum += stats.range[i] / const_d2(stats.n[i]);
        }
        const double r_bar = r_sum / static_cast<double>(k);
        const double sigma_est = sig_sum / static_cast<double>(k);

        std::vector<double> m_lcl(k), m_ucl(k), m_sig(k);
        std::vector<double> r_lcl(k), r_ucl(k);
        for (size_t i = 0; i < k; ++i) {
            const int ni = stats.n[i];
            const auto cc = chart_constants(ni);
            const double m3 = const_m3_median_factor(ni);
            m_sig[i] = m3 * sigma_est / std::sqrt(static_cast<double>(ni));
            m_lcl[i] = med_cl - k_sig * m_sig[i];
            m_ucl[i] = med_cl + k_sig * m_sig[i];
            r_lcl[i] = std::max(0.0, cc.d2 * sigma_est - k_sig * cc.d3 * sigma_est);
            r_ucl[i] = cc.d2 * sigma_est + k_sig * cc.d3 * sigma_est;
        }

        const auto m_runs = check_runs_rules(stats.median, med_cl, m_sig, k_sig, do_runs);
        const auto r_runs = check_limits_and_runs(stats.range, r_bar, r_lcl, r_ucl, do_runs);

        ProcedureOutput out;
        out.procedure_id = "MEDIANRCHART";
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
            stats.x_idx, stats.range, r_lcl, r_bar, r_ucl, r_runs.ooc_indices, "Range"));
        out.tables.push_back(make_violations_table("violations", "Median Chart Violations", stats.median, m_runs));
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
            {"Data", "Measurement Column", InputKind::NumericColumn, true, "Observed quality characteristic.", ""},
            {"Time", "Time / Index Column", InputKind::NumericColumn, false, "Optional time/part index (defaults to 1..n).", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"SigmaMultiplier", "Sigma Multiplier (k)", OptionKind::Double, 3.0, 1.0, 6.0, true, {}, "Control limit multiplier."},
            {"RunsRules", "Apply Runs Rules", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Evaluate runs rules on residuals."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Trend Summary", OutputKind::Table, true, {}},
            {"trend_plot", "Toolwear Control Chart", OutputKind::Plot, true, {}},
            {"resid_plot", "Residuals Chart", OutputKind::Plot, true, {}},
            {"violations", "Out-of-Control Signals", OutputKind::Table, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto y_col = require_column(db, req, "Data");
        if (!y_col) return y_col.error();
        const std::string t_name = req.input_str("Time");
        std::vector<double> t_vals, y_vals;
        if (!t_name.empty()) {
            const auto* t_col = db.resolve_column(t_name);
            if (!t_col) return st::core::make_error(ErrorCode::InvalidArgument, "Column not found: " + t_name);
            auto paired = extract_paired_numeric(*t_col, **y_col, req);
            t_vals = std::move(paired.x);
            y_vals = std::move(paired.y);
        } else {
            y_vals = extract_numeric_column(**y_col, req);
            t_vals.resize(y_vals.size());
            for (size_t i = 0; i < y_vals.size(); ++i) t_vals[i] = static_cast<double>(i + 1);
        }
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

        const double k_sig = std::max(1.0, req.option_double("SigmaMultiplier", 3.0));
        const bool do_runs = req.option_bool("RunsRules", true);
        const double intercept = ols->beta(0);
        const double slope = ols->beta(1);

        std::vector<double> resid(n), fitted(n), lcl(n), ucl(n);
        double mr_sum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            fitted[i] = ols->fitted(static_cast<Eigen::Index>(i));
            resid[i] = ols->residuals(static_cast<Eigen::Index>(i));
            if (i > 0) mr_sum += std::abs(resid[i] - resid[i - 1]);
        }
        const double sigma_mr = (mr_sum / static_cast<double>(n - 1)) / const_d2(2);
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
        trend_plot.x_label = t_name.empty() ? "Index" : t_name;
        trend_plot.y_label = (*y_col)->name;
        trend_plot.series.push_back({"Observed", PlotKind::ControlChart, t_vals, y_vals, {}, {}, lcl, ucl, {}, {}, {}, "#2563EB", "solid", 2.0, 5.0, true, true});
        trend_plot.series.push_back({"Trend CL", PlotKind::Line, t_vals, fitted, {}, {}, {}, {}, {}, {}, {}, "#16A34A", "solid", 2.0, 0.0, false, true});
        trend_plot.series.push_back({"UCL", PlotKind::Line, t_vals, ucl, {}, {}, {}, {}, {}, {}, {}, "#DC2626", "dash", 1.5, 0.0, false, true});
        trend_plot.series.push_back({"LCL", PlotKind::Line, t_vals, lcl, {}, {}, {}, {}, {}, {}, {}, "#DC2626", "dash", 1.5, 0.0, false, true});
        out.plots.push_back(std::move(trend_plot));

        out.plots.push_back(make_control_chart_plot(
            "resid_plot", "Toolwear Residuals Chart", trend_plot.x_label, "Residual",
            t_vals, resid, std::vector<double>(n, -k_sig * sigma_mr), 0.0,
            std::vector<double>(n, k_sig * sigma_mr), runs.ooc_indices, "Residual"));
        out.tables.push_back(make_violations_table("violations", "Residual Violations", resid, runs));
        return out;
    }
};

}  // namespace

void register_var_charts(ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<XBarRChartProc>());
    registry.register_procedure(std::make_shared<XBarSChartProc>());
    registry.register_procedure(std::make_shared<XBarSSChartProc>());
    registry.register_procedure(std::make_shared<XChartProc>());
    registry.register_procedure(std::make_shared<MedianRChartProc>());
    registry.register_procedure(std::make_shared<ToolwearChartProc>());
}

}  // namespace st::proc::spc
