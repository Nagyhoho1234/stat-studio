#include "spc_common.hpp"

#include <cmath>

namespace st::proc::spc {

namespace {

using namespace st::engine;
using st::core::ErrorCode;
using st::core::JobContext;
using st::core::Result;
using st::model::DataBook;

// Laney's sigma_Z: short-term variation of the standardized values.
Result<double> compute_laney_sigma_z(const CountSampleData& d, const std::vector<double>& z) {
    const auto moving = d.order.moving_ranges_of(z);
    const double sigma_z = moving.mean() / const_d2(2);
    if (moving.ranges.empty() || !(sigma_z > 1e-9)) {
        return st::core::make_error(ErrorCode::InsufficientData,
            "Successive samples do not differ, so sigma_Z cannot be estimated.");
    }
    return sigma_z;
}

// =============================================================================
// 1. PCHART — Proportion Nonconforming (p) Chart
// =============================================================================
class PChartProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "PCHART", "P Chart",
            "SPC/Control Charts/Attributes/P Chart", "SPC",
            "Proportion nonconforming (p) control chart with binomial 3-sigma limits for constant or variable sample sizes.",
            "P Chart.md",
            {"spc", "attribute", "proportion", "p chart"},
            {"P"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Nonconforming Count", InputKind::NumericColumn, true, "Number of defective units per sample.", ""},
            {"SampleSize", "Sample Size Column", InputKind::NumericColumn, false, "Optional sample size per row (or use SampleSize option).", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"SampleSize", "Fixed Sample Size", OptionKind::Double, 100.0, 1.0, 1e9, true, {}, "Used when Sample Size column is omitted."},
            {"SigmaMultiplier", "Sigma Multiplier (k)", OptionKind::Double, 3.0, 1.0, 6.0, true, {}, "Control limit multiplier."},
            {"TargetP", "Known p0 (optional)", OptionKind::String, "", 0.0, 0.0, false, {}, "Optional target proportion defective."},
            {"RunsRules", "Apply Runs Rules", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Evaluate runs rules 2-5."},
            extended_runs_option()
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Chart Summary", OutputKind::Table, true, {}},
            {"plot", "P Chart", OutputKind::Plot, true, {}},
            {"violations", "Out-of-Control Signals", OutputKind::Table, true, {}},
            {"table", "Sample Data", OutputKind::Table, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto d_res = extract_count_and_size(db, req, CountKind::Defectives, 100.0);
        if (!d_res) return d_res.error();
        const auto d = std::move(*d_res);
        const size_t k = d.count.size();
        OptionReader opt(req);
        const double k_sig = opt.number("SigmaMultiplier", 3.0, 1.0, 6.0);
        const RunsOptions do_runs = read_runs_options(opt);
        const auto target_p = opt.optional("TargetP");
        if (target_p && (*target_p <= 0.0 || *target_p >= 1.0)) opt.fail("TargetP must lie between 0 and 1.");
        if (opt.failed()) return opt.error();

        double total_c = 0.0, total_n = 0.0;
        std::vector<double> p(k);
        for (size_t i = 0; i < k; ++i) {
            p[i] = d.count[i] / d.size[i];
            total_c += d.count[i];
            total_n += d.size[i];
        }
        const double p_bar = target_p.value_or(total_c / total_n);
        const double pq = std::max(0.0, p_bar * (1.0 - p_bar));

        std::vector<double> lcl(k), ucl(k), sig(k);
        for (size_t i = 0; i < k; ++i) {
            sig[i] = std::sqrt(pq / d.size[i]);
            lcl[i] = std::max(0.0, p_bar - k_sig * sig[i]);
            ucl[i] = std::min(1.0, p_bar + k_sig * sig[i]);
        }
        const auto runs = check_runs_rules(p, p_bar, sig, k_sig, do_runs);

        ProcedureOutput out;
        out.procedure_id = "PCHART";
        out.title = "P Chart";
        out.scalars["p_bar"] = p_bar;
        out.scalars["ucl_first"] = ucl[0];
        out.scalars["lcl_first"] = lcl[0];
        out.scalars["ooc_count"] = static_cast<double>(runs.ooc_indices.size());
        out.alert_status = alert_status_from_runs(runs);
        out.analysis_summary = "P chart: p-bar = " + fmt_num(p_bar) + " across " + std::to_string(k) +
                               " samples (" + std::to_string(runs.ooc_indices.size()) + " OOC).";

        out.tables.push_back(make_kv_table("summary", "P Chart Summary", {
            {"Samples (k)", static_cast<int64_t>(k)},
            {"Total Defective", total_c},
            {"Total Inspected", total_n},
            {"Average Proportion (p-bar)", p_bar},
            {"LCL (first sample)", lcl[0]},
            {"UCL (first sample)", ucl[0]},
            {"OOC Points (Rule 1)", static_cast<int64_t>(runs.ooc_indices.size())}
        }, out.analysis_summary));
        out.plots.push_back(make_control_chart_plot("plot", "P Chart", "Sample", "Proportion Nonconforming",
                                                    d.idx, p, lcl, p_bar, ucl, runs.ooc_indices, "p"));
        out.tables.push_back(make_violations_table("violations", "P Chart Violations", p, runs, d.labels));
        out.tables.push_back(make_chart_points_table("table", "Sample Proportions", "p",
                                                     d.labels, d.size, p, lcl, p_bar, ucl, runs));
        return out;
    }
};

// =============================================================================
// 2. PPRIMECHART — Laney p' Chart (overdispersion/underdispersion adjusted)
// =============================================================================
class PPrimeChartProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "PPRIMECHART", "P-Prime Chart (Laney)",
            "SPC/Control Charts/Attributes/P-Prime Chart", "SPC",
            "Laney p' control chart adjusting binomial limits by sigma_Z to handle overdispersion or underdispersion.",
            "P-Prime Chart.md",
            {"spc", "attribute", "laney", "p-prime", "overdispersion"},
            {"LANEYP"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Nonconforming Count", InputKind::NumericColumn, true, "Number of defective units.", ""},
            {"SampleSize", "Sample Size Column", InputKind::NumericColumn, false, "Optional sample size column.", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"SampleSize", "Fixed Sample Size", OptionKind::Double, 100.0, 1.0, 1e9, true, {}, "Fixed sample size."},
            {"SigmaMultiplier", "Sigma Multiplier (k)", OptionKind::Double, 3.0, 1.0, 6.0, true, {}, "Control limit multiplier."},
            {"RunsRules", "Apply Runs Rules", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Evaluate runs rules 2-5."},
            extended_runs_option()
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Chart Summary", OutputKind::Table, true, {}},
            {"plot", "Laney P-Prime Chart", OutputKind::Plot, true, {}},
            {"violations", "Out-of-Control Signals", OutputKind::Table, true, {}},
            {"table", "Sample Data", OutputKind::Table, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto d_res = extract_count_and_size(db, req, CountKind::Defectives, 100.0);
        if (!d_res) return d_res.error();
        const auto d = std::move(*d_res);
        const size_t k = d.count.size();
        OptionReader opt(req);
        const double k_sig = opt.number("SigmaMultiplier", 3.0, 1.0, 6.0);
        const RunsOptions do_runs = read_runs_options(opt);
        if (opt.failed()) return opt.error();

        double total_c = 0.0, total_n = 0.0;
        std::vector<double> p(k);
        for (size_t i = 0; i < k; ++i) {
            p[i] = d.count[i] / d.size[i];
            total_c += d.count[i];
            total_n += d.size[i];
        }
        const double p_bar = total_c / total_n;
        const double pq = std::max(0.0, p_bar * (1.0 - p_bar));
        std::vector<double> z(k, 0.0), sig_bin(k);
        for (size_t i = 0; i < k; ++i) {
            sig_bin[i] = std::sqrt(pq / d.size[i]);
            if (sig_bin[i] > 0.0) z[i] = (p[i] - p_bar) / sig_bin[i];
        }
        const auto sz_res = compute_laney_sigma_z(d, z);
        if (!sz_res) return sz_res.error();
        const double sigma_z = *sz_res;

        std::vector<double> lcl(k), ucl(k), sig(k);
        for (size_t i = 0; i < k; ++i) {
            sig[i] = sig_bin[i] * sigma_z;
            lcl[i] = std::max(0.0, p_bar - k_sig * sig[i]);
            ucl[i] = std::min(1.0, p_bar + k_sig * sig[i]);
        }
        const auto runs = check_runs_rules(p, p_bar, sig, k_sig, do_runs);

        ProcedureOutput out;
        out.procedure_id = "PPRIMECHART";
        out.title = "P-Prime Chart (Laney)";
        out.scalars["p_bar"] = p_bar;
        out.scalars["sigma_z"] = sigma_z;
        out.scalars["ucl_first"] = ucl[0];
        out.scalars["lcl_first"] = lcl[0];
        out.scalars["ooc_count"] = static_cast<double>(runs.ooc_indices.size());
        out.alert_status = alert_status_from_runs(runs);
        out.analysis_summary = "Laney p' chart: p-bar=" + fmt_num(p_bar) +
                               ", sigma_Z=" + fmt_num(sigma_z) + " (" +
                               std::string(sigma_z > 1.2 ? "overdispersed" : (sigma_z < 0.8 ? "underdispersed" : "nominal")) + ").";

        out.tables.push_back(make_kv_table("summary", "Laney P' Summary", {
            {"Samples (k)", static_cast<int64_t>(k)},
            {"p-bar", p_bar},
            {"Laney Sigma_Z", sigma_z},
            {"LCL (first)", lcl[0]},
            {"UCL (first)", ucl[0]},
            {"OOC Points", static_cast<int64_t>(runs.ooc_indices.size())}
        }, out.analysis_summary));
        out.plots.push_back(make_control_chart_plot("plot", "Laney P' Chart", "Sample", "Proportion Nonconforming",
                                                    d.idx, p, lcl, p_bar, ucl, runs.ooc_indices, "p'"));
        out.tables.push_back(make_violations_table("violations", "P' Violations", p, runs, d.labels));
        out.tables.push_back(make_chart_points_table("table", "Laney P' Table", "p",
                                                     d.labels, d.size, p, lcl, p_bar, ucl, runs));
        return out;
    }
};

// =============================================================================
// 3. NPCHART — Number Nonconforming (np) Chart
// =============================================================================
class NPChartProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "NPCHART", "NP Chart",
            "SPC/Control Charts/Attributes/NP Chart", "SPC",
            "Number nonconforming (np) control chart for constant (or variable) sample sizes.",
            "NP Chart.md",
            {"spc", "attribute", "np chart", "count"},
            {"NP"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Nonconforming Count", InputKind::NumericColumn, true, "Number of defective units.", ""},
            {"SampleSize", "Sample Size Column", InputKind::NumericColumn, false, "Optional sample size column.", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"SampleSize", "Fixed Sample Size", OptionKind::Double, 100.0, 1.0, 1e9, true, {}, "Fixed sample size n."},
            {"SigmaMultiplier", "Sigma Multiplier (k)", OptionKind::Double, 3.0, 1.0, 6.0, true, {}, "Control limit multiplier."},
            {"RunsRules", "Apply Runs Rules", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Evaluate runs rules 2-5."},
            extended_runs_option()
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Chart Summary", OutputKind::Table, true, {}},
            {"plot", "NP Chart", OutputKind::Plot, true, {}},
            {"violations", "Out-of-Control Signals", OutputKind::Table, true, {}},
            {"table", "Sample Data", OutputKind::Table, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto d_res = extract_count_and_size(db, req, CountKind::Defectives, 100.0);
        if (!d_res) return d_res.error();
        const auto d = std::move(*d_res);
        const size_t k = d.count.size();
        OptionReader opt(req);
        const double k_sig = opt.number("SigmaMultiplier", 3.0, 1.0, 6.0);
        const RunsOptions do_runs = read_runs_options(opt);
        if (opt.failed()) return opt.error();

        double total_c = 0.0, total_n = 0.0;
        for (size_t i = 0; i < k; ++i) { total_c += d.count[i]; total_n += d.size[i]; }
        const double p_bar = total_c / total_n;
        const double avg_n = total_n / static_cast<double>(k);
        const double np_bar = avg_n * p_bar;

        std::vector<double> lcl(k), ucl(k), sig(k), cl(k);
        for (size_t i = 0; i < k; ++i) {
            cl[i] = d.size[i] * p_bar;  // the expected count depends on the sample size
            sig[i] = std::sqrt(std::max(0.0, cl[i] * (1.0 - p_bar)));
            lcl[i] = std::max(0.0, cl[i] - k_sig * sig[i]);
            ucl[i] = std::min(d.size[i], cl[i] + k_sig * sig[i]);
        }
        const auto runs = check_runs_rules(d.count, cl, sig, k_sig, do_runs);

        ProcedureOutput out;
        out.procedure_id = "NPCHART";
        out.title = "NP Chart";
        out.scalars["np_bar"] = np_bar;
        out.scalars["p_bar"] = p_bar;
        out.scalars["ucl_first"] = ucl[0];
        out.scalars["lcl_first"] = lcl[0];
        out.scalars["ooc_count"] = static_cast<double>(runs.ooc_indices.size());
        out.alert_status = alert_status_from_runs(runs);
        out.analysis_summary = "NP chart: CL=" + fmt_num(np_bar) + ", p-bar=" + fmt_num(p_bar) + ".";

        out.tables.push_back(make_kv_table("summary", "NP Chart Summary", {
            {"Samples (k)", static_cast<int64_t>(k)},
            {"Average Sample Size", avg_n},
            {"p-bar", p_bar},
            {"CL (average np)", np_bar},
            {"LCL (first)", lcl[0]},
            {"UCL (first)", ucl[0]},
            {"OOC Points", static_cast<int64_t>(runs.ooc_indices.size())}
        }, out.analysis_summary));
        out.plots.push_back(make_control_chart_plot("plot", "NP Chart", "Sample", "Count Nonconforming",
                                                    d.idx, d.count, lcl, cl, ucl, runs.ooc_indices, "np"));
        out.tables.push_back(make_violations_table("violations", "NP Violations", d.count, runs, d.labels));
        out.tables.push_back(make_chart_points_table("table", "NP Sample Table", "np",
                                                     d.labels, d.size, d.count, lcl, cl, ucl, runs));
        return out;
    }
};

// =============================================================================
// 4. CCHART — Count of Nonconformities (c) Chart
// =============================================================================
class CChartProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "CCHART", "C Chart",
            "SPC/Control Charts/Attributes/C Chart", "SPC",
            "Poisson defects-per-constant-unit (c) control chart.",
            "C Chart.md",
            {"spc", "attribute", "poisson", "c chart", "defects"},
            {"C"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Defect Counts", InputKind::NumericColumn, true, "Number of nonconformities per inspection unit.", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"SigmaMultiplier", "Sigma Multiplier (k)", OptionKind::Double, 3.0, 1.0, 6.0, true, {}, "Control limit multiplier."},
            {"TargetC", "Known c0 (optional)", OptionKind::String, "", 0.0, 0.0, false, {}, "Optional target defect count."},
            {"RunsRules", "Apply Runs Rules", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Evaluate runs rules 2-5."},
            extended_runs_option()
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Chart Summary", OutputKind::Table, true, {}},
            {"plot", "C Chart", OutputKind::Plot, true, {}},
            {"violations", "Out-of-Control Signals", OutputKind::Table, true, {}},
            {"table", "Sample Data", OutputKind::Table, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto col_res = require_column(db, req, "Data");
        if (!col_res) return col_res.error();
        const auto series = extract_series(**col_res, req);
        const auto& c = series.values;
        if (c.empty()) return st::core::make_error(ErrorCode::InsufficientData, "No valid observations.");
        for (size_t i = 0; i < c.size(); ++i) {
            if (c[i] < 0.0) {
                return st::core::make_error(ErrorCode::InvalidArgument,
                                            "Row " + series.labels[i] + ": count " + fmt_num(c[i], 6) + " is negative.");
            }
        }
        const size_t k = c.size();
        OptionReader opt(req);
        const double k_sig = opt.number("SigmaMultiplier", 3.0, 1.0, 6.0);
        const RunsOptions do_runs = read_runs_options(opt);
        const auto target_c = opt.optional_positive("TargetC");
        if (opt.failed()) return opt.error();

        const double c_bar = target_c.value_or(st::math::compute_summary_stats(c).mean);
        const double sig = std::sqrt(std::max(0.0, c_bar));
        const double lcl = std::max(0.0, c_bar - k_sig * sig);
        const double ucl = c_bar + k_sig * sig;

        const auto& idx = series.row_number;
        const auto& labels = series.labels;
        const std::vector<int> ones(k, 1);
        const auto runs = check_runs_rules(c, c_bar, sig, k_sig, do_runs);

        ProcedureOutput out;
        out.procedure_id = "CCHART";
        out.title = "C Chart";
        out.scalars["c_bar"] = c_bar;
        out.scalars["ucl"] = ucl;
        out.scalars["lcl"] = lcl;
        out.scalars["ooc_count"] = static_cast<double>(runs.ooc_indices.size());
        out.alert_status = alert_status_from_runs(runs);
        out.analysis_summary = "C chart: c-bar=" + fmt_num(c_bar) + ", LCL=" + fmt_num(lcl) + ", UCL=" + fmt_num(ucl) + ".";

        out.tables.push_back(make_kv_table("summary", "C Chart Summary", {
            {"Units (k)", static_cast<int64_t>(k)},
            {"c-bar", c_bar},
            {"Sigma (sqrt(c-bar))", sig},
            {"LCL", lcl},
            {"UCL", ucl},
            {"OOC Points", static_cast<int64_t>(runs.ooc_indices.size())}
        }, out.analysis_summary));
        out.plots.push_back(make_control_chart_plot("plot", "C Chart", "Unit", "Defects (c)",
                                                    idx, c, std::vector<double>(k, lcl), c_bar,
                                                    std::vector<double>(k, ucl), runs.ooc_indices, "c"));
        out.tables.push_back(make_violations_table("violations", "C Violations", c, runs, labels));
        out.tables.push_back(make_chart_points_table("table", "C Chart Table", "c",
                                                     labels, ones, c, std::vector<double>(k, lcl), c_bar,
                                                     std::vector<double>(k, ucl), runs));
        return out;
    }
};

// =============================================================================
// 5. UCHART — Defects Per Unit (u) Chart
// =============================================================================
class UChartProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "UCHART", "U Chart",
            "SPC/Control Charts/Attributes/U Chart", "SPC",
            "Poisson defects-per-unit (u) control chart for constant or variable inspection area.",
            "U Chart.md",
            {"spc", "attribute", "poisson", "u chart", "dpu"},
            {"U"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Defect Counts", InputKind::NumericColumn, true, "Number of defects per sample.", ""},
            {"SampleSize", "Units Column", InputKind::NumericColumn, false, "Number of inspection units per row.", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"SampleSize", "Fixed Units per Sample", OptionKind::Double, 1.0, 0.001, 1e9, true, {}, "Fixed units when column omitted."},
            {"SigmaMultiplier", "Sigma Multiplier (k)", OptionKind::Double, 3.0, 1.0, 6.0, true, {}, "Control limit multiplier."},
            {"RunsRules", "Apply Runs Rules", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Evaluate runs rules 2-5."},
            extended_runs_option()
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Chart Summary", OutputKind::Table, true, {}},
            {"plot", "U Chart", OutputKind::Plot, true, {}},
            {"violations", "Out-of-Control Signals", OutputKind::Table, true, {}},
            {"table", "Sample Data", OutputKind::Table, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto d_res = extract_count_and_size(db, req, CountKind::Defects, 1.0);
        if (!d_res) return d_res.error();
        const auto d = std::move(*d_res);
        const size_t k = d.count.size();
        OptionReader opt(req);
        const double k_sig = opt.number("SigmaMultiplier", 3.0, 1.0, 6.0);
        const RunsOptions do_runs = read_runs_options(opt);
        if (opt.failed()) return opt.error();

        double total_c = 0.0, total_n = 0.0;
        std::vector<double> u(k);
        for (size_t i = 0; i < k; ++i) {
            u[i] = d.count[i] / d.size[i];
            total_c += d.count[i];
            total_n += d.size[i];
        }
        const double u_bar = total_c / total_n;
        std::vector<double> lcl(k), ucl(k), sig(k);
        for (size_t i = 0; i < k; ++i) {
            sig[i] = std::sqrt(std::max(0.0, u_bar / d.size[i]));
            lcl[i] = std::max(0.0, u_bar - k_sig * sig[i]);
            ucl[i] = u_bar + k_sig * sig[i];
        }
        const auto runs = check_runs_rules(u, u_bar, sig, k_sig, do_runs);

        ProcedureOutput out;
        out.procedure_id = "UCHART";
        out.title = "U Chart";
        out.scalars["u_bar"] = u_bar;
        out.scalars["ucl_first"] = ucl[0];
        out.scalars["lcl_first"] = lcl[0];
        out.scalars["ooc_count"] = static_cast<double>(runs.ooc_indices.size());
        out.alert_status = alert_status_from_runs(runs);
        out.analysis_summary = "U chart: u-bar=" + fmt_num(u_bar) + " defects/unit across " + std::to_string(k) + " samples.";

        out.tables.push_back(make_kv_table("summary", "U Chart Summary", {
            {"Samples (k)", static_cast<int64_t>(k)},
            {"Total Defects", total_c},
            {"Total Units", total_n},
            {"u-bar", u_bar},
            {"LCL (first)", lcl[0]},
            {"UCL (first)", ucl[0]},
            {"OOC Points", static_cast<int64_t>(runs.ooc_indices.size())}
        }, out.analysis_summary));
        out.plots.push_back(make_control_chart_plot("plot", "U Chart", "Sample", "Defects Per Unit (u)",
                                                    d.idx, u, lcl, u_bar, ucl, runs.ooc_indices, "u"));
        out.tables.push_back(make_violations_table("violations", "U Violations", u, runs, d.labels));
        out.tables.push_back(make_chart_points_table("table", "U Sample Table", "u",
                                                     d.labels, d.size, u, lcl, u_bar, ucl, runs));
        return out;
    }
};

// =============================================================================
// 6. UPRIMECHART — Laney u' Chart
// =============================================================================
class UPrimeChartProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "UPRIMECHART", "U-Prime Chart (Laney)",
            "SPC/Control Charts/Attributes/U-Prime Chart", "SPC",
            "Laney u' control chart adjusting Poisson limits by sigma_Z for over/underdispersion.",
            "U-Prime Chart.md",
            {"spc", "attribute", "laney", "u-prime", "overdispersion"},
            {"LANEYU"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Defect Counts", InputKind::NumericColumn, true, "Number of defects per sample.", ""},
            {"SampleSize", "Units Column", InputKind::NumericColumn, false, "Units per sample.", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"SampleSize", "Fixed Units per Sample", OptionKind::Double, 1.0, 0.001, 1e9, true, {}, "Fixed units."},
            {"SigmaMultiplier", "Sigma Multiplier (k)", OptionKind::Double, 3.0, 1.0, 6.0, true, {}, "Control limit multiplier."},
            {"RunsRules", "Apply Runs Rules", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Evaluate runs rules 2-5."},
            extended_runs_option()
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Chart Summary", OutputKind::Table, true, {}},
            {"plot", "Laney U-Prime Chart", OutputKind::Plot, true, {}},
            {"violations", "Out-of-Control Signals", OutputKind::Table, true, {}},
            {"table", "Sample Data", OutputKind::Table, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto d_res = extract_count_and_size(db, req, CountKind::Defects, 1.0);
        if (!d_res) return d_res.error();
        const auto d = std::move(*d_res);
        const size_t k = d.count.size();
        OptionReader opt(req);
        const double k_sig = opt.number("SigmaMultiplier", 3.0, 1.0, 6.0);
        const RunsOptions do_runs = read_runs_options(opt);
        if (opt.failed()) return opt.error();

        double total_c = 0.0, total_n = 0.0;
        std::vector<double> u(k);
        for (size_t i = 0; i < k; ++i) { u[i] = d.count[i] / d.size[i]; total_c += d.count[i]; total_n += d.size[i]; }
        const double u_bar = total_c / total_n;
        std::vector<double> z(k, 0.0), sig_p(k);
        for (size_t i = 0; i < k; ++i) {
            sig_p[i] = std::sqrt(std::max(0.0, u_bar / d.size[i]));
            if (sig_p[i] > 0.0) z[i] = (u[i] - u_bar) / sig_p[i];
        }
        const auto sz_res = compute_laney_sigma_z(d, z);
        if (!sz_res) return sz_res.error();
        const double sigma_z = *sz_res;

        std::vector<double> lcl(k), ucl(k), sig(k);
        for (size_t i = 0; i < k; ++i) {
            sig[i] = sig_p[i] * sigma_z;
            lcl[i] = std::max(0.0, u_bar - k_sig * sig[i]);
            ucl[i] = u_bar + k_sig * sig[i];
        }
        const auto runs = check_runs_rules(u, u_bar, sig, k_sig, do_runs);

        ProcedureOutput out;
        out.procedure_id = "UPRIMECHART";
        out.title = "U-Prime Chart (Laney)";
        out.scalars["u_bar"] = u_bar;
        out.scalars["sigma_z"] = sigma_z;
        out.scalars["ooc_count"] = static_cast<double>(runs.ooc_indices.size());
        out.alert_status = alert_status_from_runs(runs);
        out.analysis_summary = "Laney u' chart: u-bar=" + fmt_num(u_bar) + ", sigma_Z=" + fmt_num(sigma_z) + ".";

        out.tables.push_back(make_kv_table("summary", "Laney U' Summary", {
            {"Samples (k)", static_cast<int64_t>(k)},
            {"u-bar", u_bar},
            {"Laney Sigma_Z", sigma_z},
            {"LCL (first)", lcl[0]},
            {"UCL (first)", ucl[0]},
            {"OOC Points", static_cast<int64_t>(runs.ooc_indices.size())}
        }, out.analysis_summary));
        out.plots.push_back(make_control_chart_plot("plot", "Laney U' Chart", "Sample", "Defects Per Unit (u')",
                                                    d.idx, u, lcl, u_bar, ucl, runs.ooc_indices, "u'"));
        out.tables.push_back(make_violations_table("violations", "U' Violations", u, runs, d.labels));
        out.tables.push_back(make_chart_points_table("table", "Laney U' Table", "u",
                                                     d.labels, d.size, u, lcl, u_bar, ucl, runs));
        return out;
    }
};

// =============================================================================
// 7. GCHART — Rare-Event Geometric (G) Chart (units between events)
// =============================================================================
class GChartProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "GCHART", "G Chart (Rare Events)",
            "SPC/Control Charts/Rare Events/G Chart", "SPC",
            "Geometric control chart monitoring opportunities/units between rare adverse events.",
            "G Chart.md",
            {"spc", "rare event", "geometric", "g chart"},
            {"G"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {{"Data", "Opportunities Between Events", InputKind::NumericColumn, true, "Non-negative counts between events.", ""}};
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"SigmaMultiplier", "Sigma Multiplier (k)", OptionKind::Double, 3.0, 1.0, 6.0, true, {}, "Control limit multiplier."},
            {"RunsRules", "Apply Runs Rules", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Evaluate the runs rules."},
            extended_runs_option()
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Chart Summary", OutputKind::Table, true, {}},
            {"plot", "G Chart", OutputKind::Plot, true, {}},
            {"violations", "Out-of-Control Signals", OutputKind::Table, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto col_res = require_column(db, req, "Data");
        if (!col_res) return col_res.error();
        OptionReader opt(req);
        const double k_sig = opt.number("SigmaMultiplier", 3.0, 1.0, 6.0);
        RunsOptions rules = read_runs_options(opt);
        if (opt.failed()) return opt.error();
        const auto series = extract_series(**col_res, req);
        const auto& g = series.values;
        const size_t m = g.size();
        if (m < 2) return st::core::make_error(ErrorCode::InsufficientData, "Need at least 2 intervals between events.");
        bool whole = true;
        for (size_t i = 0; i < m; ++i) {
            if (g[i] < 0.0) {
                return st::core::make_error(ErrorCode::InvalidArgument,
                    "Row " + series.labels[i] + ": the count between events cannot be negative.");
            }
            whole = whole && g[i] == std::floor(g[i]);
        }

        // Benneyan's estimate of the event probability, with limits at the geometric
        // percentiles that a k-sigma normal limit would leave in each tail.
        const double g_bar = st::math::compute_summary_stats(g).mean;
        const double dm = static_cast<double>(m);
        const double p = ((dm - 1.0) / dm) / (g_bar + 1.0);
        const double tail = st::math::normal_cdf(-k_sig);
        const auto upper_percentile = [&](double q) { return std::max(0.0, std::log(q) / std::log1p(-p) - 1.0); };
        const double cl = upper_percentile(0.5);
        const double lcl = upper_percentile(1.0 - tail);
        const double ucl = upper_percentile(tail);

        // The distribution is too skewed for the zone rules; Rule 9 covers runs of zeros.
        rules.zones = false;
        auto runs = check_limits_and_runs(g, cl, std::vector<double>(m, lcl), std::vector<double>(m, ucl), rules);
        if (rules.enabled) apply_zero_run_rule(runs, g, std::vector<double>(m, p), tail);

        ProcedureOutput out;
        out.procedure_id = "GCHART";
        out.title = "G Chart";
        if (!whole) out.warnings.push_back("Some intervals are not whole numbers; use a T chart for continuous time.");
        out.scalars["g_bar"] = g_bar;
        out.scalars["median_cl"] = cl;
        out.scalars["p_est"] = p;
        out.scalars["ucl"] = ucl;
        out.scalars["lcl"] = lcl;
        out.scalars["ooc_count"] = static_cast<double>(runs.ooc_indices.size());
        out.alert_status = alert_status_from_runs(runs);
        out.analysis_summary = "G chart: g-bar=" + fmt_num(g_bar) + ", estimated event probability p=" + fmt_num(p) + ".";

        out.tables.push_back(make_kv_table("summary", "G Chart Summary", {
            {"Intervals (m)", static_cast<int64_t>(m)},
            {"Mean Opportunities (g-bar)", g_bar},
            {"Estimated Event Probability (p)", p},
            {"Center Line (50th percentile)", cl},
            {"LCL", lcl},
            {"UCL", ucl},
            {"OOC Points", static_cast<int64_t>(runs.ooc_indices.size())}
        }, out.analysis_summary));
        out.plots.push_back(make_control_chart_plot("plot", "G Chart", "Row", "Opportunities Between Events",
                                                    series.row_number, g, std::vector<double>(m, lcl), cl,
                                                    std::vector<double>(m, ucl), runs.ooc_indices, "g"));
        out.tables.push_back(make_violations_table("violations", "G Chart Violations", g, runs, series.labels));
        return out;
    }
};

// Weibull maximum likelihood fit of positive values that are not all equal.
struct WeibullFit {
    double shape{1.0};
    double scale{1.0};
};

WeibullFit fit_weibull_mle(const std::vector<double>& t) {
    // Work with logs relative to the maximum, so that t^shape cannot overflow.
    const double log_max = std::log(*std::max_element(t.begin(), t.end()));
    std::vector<double> logs;
    double mean_log = 0.0;
    for (double v : t) {
        logs.push_back(std::log(v) - log_max);
        mean_log += logs.back();
    }
    const double n = static_cast<double>(t.size());
    mean_log /= n;
    // The profile score increases with the shape, so bisect on its sign.
    const auto score = [&](double shape) {
        double sum = 0.0, weighted = 0.0;
        for (double l : logs) {
            const double w = std::exp(shape * l);
            sum += w;
            weighted += w * l;
        }
        return weighted / sum - 1.0 / shape - mean_log;
    };
    double lo = 1e-6, hi = 1.0;
    while (score(hi) < 0.0 && hi < 1e12) hi *= 2.0;
    for (int i = 0; i < 200 && hi - lo > 1e-14 * hi; ++i) {
        const double mid = 0.5 * (lo + hi);
        (score(mid) < 0.0 ? lo : hi) = mid;
    }
    const double shape = 0.5 * (lo + hi);
    double sum = 0.0;
    for (double l : logs) sum += std::exp(shape * l);
    return {shape, std::exp(log_max + std::log(sum / n) / shape)};
}

// =============================================================================
// 8. TCHART — Rare-Event Time-Between-Events (T) Chart (Weibull percentiles)
// =============================================================================
class TChartProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "TCHART", "T Chart (Time Between Events)",
            "SPC/Control Charts/Rare Events/T Chart", "SPC",
            "Time-between-rare-events chart with limits at the percentiles of a fitted Weibull distribution.",
            "T Chart.md",
            {"spc", "rare event", "t chart", "time between events"},
            {"T"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {{"Data", "Time Between Events", InputKind::NumericColumn, true, "Positive elapsed times between events.", ""}};
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"SigmaMultiplier", "Sigma Multiplier (k)", OptionKind::Double, 3.0, 1.0, 6.0, true, {}, "Control limit multiplier."},
            {"RunsRules", "Apply Runs Rules", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Evaluate the runs rules."},
            extended_runs_option()
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Chart Summary", OutputKind::Table, true, {}},
            {"plot", "T Chart", OutputKind::Plot, true, {}},
            {"violations", "Out-of-Control Signals", OutputKind::Table, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto col_res = require_column(db, req, "Data");
        if (!col_res) return col_res.error();
        OptionReader opt(req);
        const double k_sig = opt.number("SigmaMultiplier", 3.0, 1.0, 6.0);
        RunsOptions rules = read_runs_options(opt);
        if (opt.failed()) return opt.error();
        const auto series = extract_series(**col_res, req);
        const auto& t = series.values;
        const size_t k = t.size();
        for (size_t i = 0; i < k; ++i) {
            if (t[i] <= 0.0) {
                return st::core::make_error(ErrorCode::InvalidArgument,
                    "Row " + series.labels[i] + ": the time between events must be greater than 0. "
                    "Use a G chart when several events can share one time slot.");
            }
        }
        if (k < 2 || std::all_of(t.begin(), t.end(), [&](double v) { return v == t.front(); })) {
            return st::core::make_error(ErrorCode::InsufficientData, "Need at least 2 different times between events.");
        }
        const WeibullFit fit = fit_weibull_mle(t);
        const double tail = st::math::normal_cdf(-k_sig);
        // Percentile that leaves probability q above it.
        const auto upper_percentile = [&](double q) { return fit.scale * std::pow(-std::log(q), 1.0 / fit.shape); };
        const double cl = upper_percentile(0.5);
        const double ucl = upper_percentile(tail);
        const double lcl = fit.scale * std::pow(-std::log1p(-tail), 1.0 / fit.shape);

        rules.zones = false;  // skewed distribution: only the run-length rules keep their meaning
        const auto runs = check_limits_and_runs(t, cl, std::vector<double>(k, lcl), std::vector<double>(k, ucl), rules);

        ProcedureOutput out;
        out.procedure_id = "TCHART";
        out.title = "T Chart (Time Between Events)";
        out.scalars["cl_t"] = cl;
        out.scalars["ucl_t"] = ucl;
        out.scalars["lcl_t"] = lcl;
        out.scalars["shape"] = fit.shape;
        out.scalars["scale"] = fit.scale;
        out.scalars["ooc_count"] = static_cast<double>(runs.ooc_indices.size());
        out.alert_status = alert_status_from_runs(runs);
        out.analysis_summary = "T chart (Weibull shape=" + fmt_num(fit.shape) + ", scale=" + fmt_num(fit.scale) +
                               "): CL=" + fmt_num(cl) + ", LCL=" + fmt_num(lcl) + ", UCL=" + fmt_num(ucl) + ".";

        out.tables.push_back(make_kv_table("summary", "T Chart Summary", {
            {"Intervals (m)", static_cast<int64_t>(k)},
            {"Weibull Shape", fit.shape},
            {"Weibull Scale", fit.scale},
            {"Center Line (50th percentile)", cl},
            {"LCL", lcl},
            {"UCL", ucl},
            {"OOC Points", static_cast<int64_t>(runs.ooc_indices.size())}
        }, out.analysis_summary));
        out.plots.push_back(make_control_chart_plot("plot", "T Chart", "Row", "Time Between Events",
                                                    series.row_number, t, std::vector<double>(k, lcl), cl,
                                                    std::vector<double>(k, ucl), runs.ooc_indices, "t"));
        out.tables.push_back(make_violations_table("violations", "T Chart Violations", t, runs, series.labels));
        return out;
    }
};

// =============================================================================
// 9. CAPCHARTV — Capability Control Chart for Variables (Cp / Cpk over time)
// =============================================================================

// Operating characteristic and average run length curves of a chart. `beyond(v)` is the
// probability that one plotted point falls outside the limits when the true value is v.
template <typename Beyond>
void add_oc_arl(ProcedureOutput& out, const std::string& x_label, const std::string& note, double target,
                double from, double to, Beyond&& beyond) {
    std::vector<double> x, pa, ax, arl;
    for (int i = 0; i <= 200; ++i) {
        const double v = from + (to - from) * i / 200.0;
        const double q = std::clamp(beyond(v), 0.0, 1.0);
        x.push_back(v);
        pa.push_back(1.0 - q);
        ax.push_back(v);
        // Runs too long to draw leave a gap in the curve.
        arl.push_back(q > 1e-4 ? 1.0 / q : std::numeric_limits<double>::quiet_NaN());
    }
    const double at_target = beyond(target);
    if (at_target > 0.0) out.scalars["arl_at_target"] = 1.0 / at_target;
    PlotSpec oc;
    oc.key = "oc_plot";
    oc.title = "OC Curve";
    oc.subtitle = note;
    oc.kind = PlotKind::Line;
    oc.x_label = x_label;
    oc.y_label = "Pr(accept)";
    oc.series.push_back({"Pr(accept)", PlotKind::Line, x, pa, {}, {}, {}, {}, {}, {}, {}, "#2563EB", "solid", 2.0, 0.0, false, true});
    oc.ref_lines.push_back({false, target, "Target = " + fmt_num(target), "#DC2626", "solid"});
    PlotSpec run_length = oc;
    out.plots.push_back(std::move(oc));
    run_length.key = "arl_plot";
    run_length.title = "ARL Curve";
    run_length.y_label = "Average run length";
    run_length.series[0].name = "ARL";
    run_length.series[0].x = ax;
    run_length.series[0].y = arl;
    run_length.has_y_bounds = true;
    run_length.y_min = 0.0;
    run_length.y_max = 500.0;
    out.plots.push_back(std::move(run_length));
}

// Limits for an estimated capability index when the true index equals `target`.
// A limit that does not exist (one-sided chart, or too few degrees of freedom) is NaN.
struct IndexLimits {
    double lcl{std::numeric_limits<double>::quiet_NaN()};
    double ucl{std::numeric_limits<double>::quiet_NaN()};
};

IndexLimits capability_index_limits(bool centered_index, double target, double n, double df, double alpha) {
    IndexLimits r;
    if (centered_index) {
        // Cp-hat / Cp = sqrt(df / chi-squared(df))
        r.ucl = target * std::sqrt(df / st::math::chi2_quantile(alpha, df));
        r.lcl = target * std::sqrt(df / st::math::chi2_quantile(1.0 - alpha, df));
        return r;
    }
    // Solves |L - target| = z * sqrt(1/(9n) + L^2/(2 df)) for the limit L. This gives the
    // limits printed in the specification (target 2, n = 40: 3.04702 and 1.47471).
    const double z = st::math::normal_quantile(1.0 - alpha);
    const double a = 1.0 - z * z / (2.0 * df);
    const double c = target * target - z * z / (9.0 * n);
    const double root = std::sqrt(std::max(0.0, target * target - a * c));
    r.lcl = std::max(0.0, c / (target + root));
    if (a > 0.0) r.ucl = (target + root) / a;
    return r;
}

class CapChartVProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "CAPCHARTV", "Capability Control Chart (Variables)",
            "SPC/Control Charts/Capability/Variables Capability Chart", "SPC",
            "Phase II chart for capability indices (Cp, Cpk, Pp, Ppk) around an established target index.",
            "Capability Control Chart for Variables.md",
            {"spc", "capability", "cpk", "control chart"},
            {"CAPV"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Capability Index Column", InputKind::NumericColumnList, true,
             "Column of capability indices, one per sample. If LSL or USL is given, raw measurements instead "
             "(grouped by Subgroup or SubgroupSize), from which the indices are computed.", ""},
            {"SampleSize", "Sample Size Column", InputKind::NumericColumn, false,
             "Measurements behind each index (or use the SampleSize option).", ""},
            {"Subgroup", "Label / Subgroup ID Column", InputKind::AnyColumn, false,
             "Sample labels; for raw measurements, the subgroup identifiers.", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"Parameter", "Capability Index", OptionKind::Enum, "Cpk", 0.0, 0.0, false,
             {"Cpk", "Ppk", "Cp", "Pp"}, "Index that is plotted."},
            {"TargetCpk", "Target Index", OptionKind::Double, 1.33, 0.01, 100.0, true, {},
             "Established value of the index; center line of the chart."},
            {"SampleSize", "Fixed Sample Size", OptionKind::String, "", 0.0, 0.0, false, {},
             "Measurements per index when no Sample Size column is given."},
            {"SubgroupsPerSample", "Subgroups per Sample", OptionKind::Int, 0, 0.0, 100000.0, true, {},
             "Number of subgroups in each sample when sigma is pooled within them (0 = individuals, n - 1 degrees of freedom)."},
            {"Limits", "Control Limits", OptionKind::Enum, "Both", 0.0, 0.0, false,
             {"Both", "Lower", "Upper"}, "Which control limits to use."},
            {"Alpha", "False Alarm Rate per Limit", OptionKind::Double, 0.00135, 1e-6, 0.2, true, {},
             "Probability beyond each limit when the index equals the target."},
            {"LSL", "Lower Spec Limit (raw data)", OptionKind::String, "", 0.0, 0.0, false, {},
             "Enter LSL and/or USL when Data holds raw measurements."},
            {"USL", "Upper Spec Limit (raw data)", OptionKind::String, "", 0.0, 0.0, false, {},
             "Enter LSL and/or USL when Data holds raw measurements."},
            {"SubgroupSize", "Subgroup Size (raw data)", OptionKind::Int, 5, 2.0, 100000.0, true, {},
             "Fixed subgroup size for raw measurements."},
            {"RunsRules", "Apply Runs Rules", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Evaluate runs rules 2-5."},
            extended_runs_option()
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Summary", OutputKind::Table, true, {}},
            {"plot", "Capability Control Chart", OutputKind::Plot, true, {}},
            {"violations", "Out-of-Control Signals", OutputKind::Table, true, {}},
            {"table", "Chart Report", OutputKind::Table, true, {}},
            {"oc_plot", "OC Curve", OutputKind::Plot, true, {}},
            {"arl_plot", "ARL Curve", OutputKind::Plot, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        OptionReader opt(req);
        const std::string parameter = opt.choice("Parameter", "Cpk", {"Cpk", "Ppk", "Cp", "Pp"});
        const double target = opt.number("TargetCpk", 1.33, 0.01, 100.0);
        const std::string sides = opt.choice("Limits", "Both", {"Both", "Lower", "Upper"});
        const double alpha = opt.number("Alpha", 0.00135, 1e-6, 0.2);
        const int subgroups = opt.integer("SubgroupsPerSample", 0, 0, 100000);
        const auto lsl = opt.optional("LSL");
        const auto usl = opt.optional("USL");
        const RunsOptions rules = read_runs_options(opt);
        if (opt.failed()) return opt.error();
        const bool centered = (parameter == "Cp" || parameter == "Pp");

        ProcedureOutput out;
        auto samples = (lsl || usl) ? from_measurements(db, req, centered, lsl, usl, out.warnings)
                                    : from_indices(db, req, subgroups);
        if (!samples) return samples.error();
        const auto& s = *samples;
        const size_t k = s.index.size();

        std::vector<double> lcl(k), ucl(k), above(k), below(k);
        bool upper_missing = false;
        for (size_t i = 0; i < k; ++i) {
            auto lim = capability_index_limits(centered, target, s.n[i], s.df[i], alpha);
            if (sides == "Lower") lim.ucl = std::numeric_limits<double>::quiet_NaN();
            else upper_missing = upper_missing || std::isnan(lim.ucl);
            if (sides == "Upper") lim.lcl = std::numeric_limits<double>::quiet_NaN();
            lcl[i] = lim.lcl;
            ucl[i] = lim.ucl;
            // The specification defines the zones as thirds of the distance to each limit.
            above[i] = std::isnan(lim.ucl) ? 0.0 : (lim.ucl - target) / 3.0;
            below[i] = std::isnan(lim.lcl) ? 0.0 : (target - lim.lcl) / 3.0;
        }
        if (upper_missing) {
            out.warnings.push_back("The upper control limit does not exist for samples this small at this false alarm rate.");
        }
        const auto runs = check_limits_and_runs(s.index, target, lcl, ucl, rules, above, below);

        double mean = 0.0;
        for (double v : s.index) mean += v / static_cast<double>(k);
        out.procedure_id = "CAPCHARTV";
        out.title = "Capability Control Chart (Variables)";
        out.scalars["cpk_mean"] = mean;
        out.scalars["target_cpk"] = target;
        if (std::isfinite(ucl[0])) out.scalars["ucl_first"] = ucl[0];
        if (std::isfinite(lcl[0])) out.scalars["lcl_first"] = lcl[0];
        out.scalars["ooc_count"] = static_cast<double>(runs.ooc_indices.size());
        out.alert_status = alert_status_from_runs(runs);
        out.analysis_summary = parameter + " control chart: target=" + fmt_num(target) + ", mean of " +
                               std::to_string(k) + " samples=" + fmt_num(mean) + ", OOC=" +
                               std::to_string(runs.ooc_indices.size()) + ".";

        std::vector<std::pair<std::string, CellValue>> kv = {
            {"Samples (k)", static_cast<int64_t>(k)},
            {"Index", parameter},
            {"Target Index (center line)", target},
            {"Mean of Plotted Indices", mean}
        };
        if (std::isfinite(ucl[0])) kv.push_back({"UCL (first sample)", ucl[0]});
        if (std::isfinite(lcl[0])) kv.push_back({"LCL (first sample)", lcl[0]});
        kv.push_back({"False Alarm Rate per Limit", alpha});
        kv.push_back({"OOC Samples", static_cast<int64_t>(runs.ooc_indices.size())});
        out.tables.push_back(make_kv_table("summary", "Variables Capability Chart Summary", kv, out.analysis_summary));
        out.plots.push_back(make_control_chart_plot("plot", parameter + " Control Chart", "Sample", parameter,
                                                    s.x, s.index, lcl, target, ucl, runs.ooc_indices, parameter));
        out.tables.push_back(make_violations_table("violations", parameter + " Violations", s.index, runs, s.labels));
        out.tables.push_back(make_chart_points_table("table", "Chart Report", parameter,
                                                     s.labels, s.n, s.index, lcl, target, ucl, runs));
        const double n0 = s.n[0], df0 = s.df[0], lo0 = lcl[0], hi0 = ucl[0];
        add_oc_arl(out, "True " + parameter, "First sample, n = " + fmt_num(n0, 9), target, 0.0, 2.0 * target, [&](double v) {
            double q = 0.0;
            if (centered) {
                // index-hat = v * sqrt(df / chi-squared(df))
                if (v <= 0.0) return std::isfinite(lo0) ? 1.0 : 0.0;
                if (std::isfinite(lo0)) q += st::math::chi2_sf(df0 * v * v / (lo0 * lo0), df0);
                if (std::isfinite(hi0)) q += st::math::chi2_cdf(df0 * v * v / (hi0 * hi0), df0);
                return q;
            }
            // The same normal approximation that places the limits.
            const auto z = [&](double limit) { return (limit - v) / std::sqrt(1.0 / (9.0 * n0) + limit * limit / (2.0 * df0)); };
            if (std::isfinite(lo0) && lo0 > 0.0) q += st::math::normal_cdf(z(lo0));
            if (std::isfinite(hi0)) q += st::math::normal_cdf(-z(hi0));
            return q;
        });
        return out;
    }

private:
    struct Samples {
        std::vector<double> index;
        std::vector<double> n;
        std::vector<double> df;
        std::vector<double> x;
        std::vector<std::string> labels;
    };

    static Result<Samples> from_indices(const DataBook& db, const ProcedureRequest& req, int subgroups) {
        if (req.input_list("Data").size() != 1) {
            return st::core::make_error(ErrorCode::InvalidArgument,
                "Data must be one column of capability indices. For raw measurements enter LSL and/or USL.");
        }
        auto col = require_column(db, req, "Data");
        if (!col) return col.error();
        auto n_col = optional_column(db, req, "SampleSize");
        if (!n_col) return n_col.error();
        auto label_col = optional_column(db, req, "Subgroup");
        if (!label_col) return label_col.error();
        OptionReader opt(req);
        double fixed_n = 0.0;
        if (!*n_col) fixed_n = opt.required("SampleSize", "The sample size behind each capability index");
        if (opt.failed()) return opt.error();

        const auto series = extract_series(**col, req);
        if (series.values.empty()) return st::core::make_error(ErrorCode::InsufficientData, "No capability indices found.");
        Samples s;
        for (size_t i = 0; i < series.values.size(); ++i) {
            const auto row = static_cast<size_t>(series.row_number[i]) - 1;
            const double n = *n_col ? (row < (*n_col)->size() ? (*n_col)->as_double(row)
                                                               : std::numeric_limits<double>::quiet_NaN())
                                    : fixed_n;
            const double df = (subgroups > 1) ? n - subgroups : n - 1.0;
            if (!st::core::is_finite_data(n) || !(df >= 1.0)) {
                return st::core::make_error(ErrorCode::InvalidArgument,
                    "Row " + series.labels[i] + ": the sample size is missing or too small to estimate sigma.");
            }
            s.index.push_back(series.values[i]);
            s.n.push_back(n);
            s.df.push_back(df);
            s.x.push_back(series.row_number[i]);
            s.labels.push_back(*label_col && row < (*label_col)->size() && !(*label_col)->is_missing(row)
                                   ? (*label_col)->as_string(row) : series.labels[i]);
        }
        return s;
    }

    static Result<Samples> from_measurements(const DataBook& db, const ProcedureRequest& req, bool centered,
                                             std::optional<double> lsl, std::optional<double> usl,
                                             std::vector<std::string>& warnings) {
        if (lsl && usl && *usl <= *lsl) {
            return st::core::make_error(ErrorCode::InvalidArgument, "USL must be greater than LSL.");
        }
        if (centered && !(lsl && usl)) {
            return st::core::make_error(ErrorCode::InvalidArgument, "Cp and Pp need both LSL and USL.");
        }
        auto sg = extract_subgroups(db, req, "Data", "Subgroup", 5);
        if (!sg) return sg.error();
        warnings = sg->notes;
        Samples s;
        std::string constant;
        for (size_t i = 0; i < sg->groups.size(); ++i) {
            const auto& g = sg->groups[i];
            const auto ss = st::math::compute_summary_stats(g.values);
            if (!(ss.stddev > 0.0)) {
                constant += (constant.empty() ? "" : ", ") + g.label;
                continue;
            }
            double index = std::numeric_limits<double>::infinity();
            if (centered) {
                index = (*usl - *lsl) / (6.0 * ss.stddev);
            } else {
                if (usl) index = std::min(index, (*usl - ss.mean) / (3.0 * ss.stddev));
                if (lsl) index = std::min(index, (ss.mean - *lsl) / (3.0 * ss.stddev));
            }
            s.index.push_back(index);
            s.n.push_back(static_cast<double>(ss.count));
            s.df.push_back(static_cast<double>(ss.count) - 1.0);
            s.x.push_back(static_cast<double>(i + 1));
            s.labels.push_back(g.label);
        }
        if (!constant.empty()) {
            warnings.push_back("Subgroup(s) without any variation have no capability index and were left out: " + constant + ".");
        }
        if (s.index.empty()) {
            return st::core::make_error(ErrorCode::InsufficientData, "No subgroup varies, so no capability index can be computed.");
        }
        return s;
    }
};

// =============================================================================
// 10. CAPCHARTA — Capability Control Chart for Attributes (exact limits)
// =============================================================================
class CapChartAProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "CAPCHARTA", "Capability Control Chart (Attributes)",
            "SPC/Control Charts/Capability/Attributes Capability Chart", "SPC",
            "Phase II chart for a proportion or rate of nonconformities with exact binomial or Poisson limits.",
            "Capability Control Chart for Attributes.md",
            {"spc", "capability", "attribute", "z-score", "dpmo"},
            {"CAPA"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Count Column", InputKind::NumericColumn, true,
             "Number of nonconforming items (Proportion) or nonconformities (Rate) per sample.", ""},
            {"SampleSize", "Sample Size Column", InputKind::NumericColumn, false, "Optional sample size column.", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"Parameter", "Parameter", OptionKind::Enum, "Proportion", 0.0, 0.0, false, {"Proportion", "Rate"},
             "Proportion uses binomial limits, Rate uses Poisson limits."},
            {"SampleSize", "Fixed Sample Size", OptionKind::Double, 100.0, 1e-9, 1e12, true, {},
             "Used when no Sample Size column is given."},
            {"TargetMean", "Target Mean (optional)", OptionKind::String, "", 0.0, 0.0, false, {},
             "Established proportion or rate per unit. Blank uses the overall mean of the data."},
            {"Limits", "Control Limits", OptionKind::Enum, "Both", 0.0, 0.0, false,
             {"Both", "Lower", "Upper"}, "Which control limits to use."},
            {"Alpha", "False Alarm Rate per Limit", OptionKind::Double, 0.00135, 1e-6, 0.2, true, {},
             "Largest allowed probability beyond each limit when the mean equals the target."},
            {"RunsRules", "Apply Runs Rules", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Evaluate the runs rules."},
            extended_runs_option()
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Summary", OutputKind::Table, true, {}},
            {"plot", "Capability Control Chart", OutputKind::Plot, true, {}},
            {"violations", "Out-of-Control Signals", OutputKind::Table, true, {}},
            {"table", "Chart Report", OutputKind::Table, true, {}},
            {"oc_plot", "OC Curve", OutputKind::Plot, true, {}},
            {"arl_plot", "ARL Curve", OutputKind::Plot, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        OptionReader opt(req);
        const bool proportion = opt.choice("Parameter", "Proportion", {"Proportion", "Rate"}) == "Proportion";
        const auto given = opt.optional("TargetMean");
        const std::string sides = opt.choice("Limits", "Both", {"Both", "Lower", "Upper"});
        const double alpha = opt.number("Alpha", 0.00135, 1e-6, 0.2);
        const RunsOptions rules = read_runs_options(opt);
        if (given && (*given <= 0.0 || (proportion && *given >= 1.0))) {
            opt.fail(proportion ? "TargetMean must lie between 0 and 1 for a proportion." : "TargetMean must be greater than 0.");
        }
        if (opt.failed()) return opt.error();
        auto d_res = extract_count_and_size(db, req, proportion ? CountKind::Defectives : CountKind::Defects, 100.0);
        if (!d_res) return d_res.error();
        const auto d = std::move(*d_res);
        const size_t k = d.count.size();

        double total_c = 0.0, total_n = 0.0;
        for (size_t i = 0; i < k; ++i) {
            if (d.count[i] != std::floor(d.count[i]) || (proportion && d.size[i] != std::floor(d.size[i]))) {
                return st::core::make_error(ErrorCode::InvalidArgument,
                    "Row " + d.labels[i] + ": counts and numbers of items must be whole numbers.");
            }
            total_c += d.count[i];
            total_n += d.size[i];
        }
        const double mean = total_c / total_n;
        const double target = given.value_or(mean);
        if (!(target > 0.0) || (proportion && !(target < 1.0))) {
            return st::core::make_error(ErrorCode::InsufficientData,
                "The data give no usable target (no nonconformities, or nothing but). Enter TargetMean.");
        }

        const double none = std::numeric_limits<double>::quiet_NaN();
        std::vector<double> stat(k), lcl(k, none), ucl(k, none), sigma(k), prob_zero(k);
        double alpha_upper = 0.0, alpha_lower = 0.0;  // attained, first sample
        for (size_t i = 0; i < k; ++i) {
            if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
            const double n = d.size[i];
            const double expected = n * target;
            const auto cdf = [&](double x) {
                if (x < 0.0) return 0.0;
                if (proportion && x >= n) return 1.0;
                return proportion ? st::math::binomial_cdf(x, n, target) : st::math::poisson_cdf(x, expected);
            };
            stat[i] = d.count[i] / n;
            sigma[i] = std::sqrt(expected * (proportion ? 1.0 - target : 1.0)) / n;
            prob_zero[i] = cdf(0.0);
            // Upper limit: smallest count x with P(X > x) <= alpha.
            const double up = smallest_count(expected, sigma[i] * n, [&](double x) { return 1.0 - cdf(x) <= alpha; });
            // Lower limit: smallest count x with P(X <= x) > alpha, so that P(X < x) <= alpha.
            const double low = smallest_count(expected, sigma[i] * n, [&](double x) { return cdf(x) > alpha; });
            if (sides != "Lower") ucl[i] = up / n;
            if (sides != "Upper") lcl[i] = low / n;
            if (i == 0) {
                alpha_upper = 1.0 - cdf(up);
                alpha_lower = cdf(low - 1.0);
            }
        }
        auto runs = check_limits_and_runs(stat, target, lcl, ucl, rules, sigma);
        if (rules.enabled) apply_zero_run_rule(runs, stat, prob_zero, alpha);

        ProcedureOutput out;
        out.procedure_id = "CAPCHARTA";
        out.title = "Capability Control Chart (Attributes)";
        out.scalars["mean"] = mean;
        out.scalars["target"] = target;
        out.scalars["ooc_count"] = static_cast<double>(runs.ooc_indices.size());
        out.alert_status = alert_status_from_runs(runs);
        const std::string name = proportion ? "Proportion" : "Rate";
        out.analysis_summary = name + " chart: target=" + fmt_num(target) + (given ? "" : " (overall mean)") +
                               ", overall mean=" + fmt_num(mean) + ", OOC=" + std::to_string(runs.ooc_indices.size()) + ".";
        std::vector<std::pair<std::string, CellValue>> kv = {
            {"Samples (k)", static_cast<int64_t>(k)},
            {"Parameter", name},
            {given ? "Target Mean" : "Target Mean (overall mean of the data)", target},
            {"Overall Mean", mean}
        };
        if (sides != "Lower") {
            out.scalars["ucl_first"] = ucl[0];
            out.scalars["alpha_upper_first"] = alpha_upper;
            kv.push_back({"UCL (first sample)", ucl[0]});
            kv.push_back({"Alpha above UCL (first sample)", alpha_upper});
        }
        if (sides != "Upper") {
            out.scalars["lcl_first"] = lcl[0];
            kv.push_back({"LCL (first sample)", lcl[0]});
            kv.push_back({"Alpha below LCL (first sample)", alpha_lower});
        }
        if (proportion) {
            out.scalars["p_bar"] = mean;
            out.scalars["dpmo"] = mean * 1e6;
            kv.push_back({"Overall DPMO", mean * 1e6});
            if (const auto z = z_from_tail(mean)) {
                out.scalars["z_bench"] = *z;
                kv.push_back({"Z-Bench (no 1.5 shift)", out.scalars["z_bench"]});
            }
        }
        out.tables.push_back(make_kv_table("summary", "Attributes Capability Chart Summary", kv, out.analysis_summary));
        out.plots.push_back(make_control_chart_plot("plot", name + " Control Chart", "Row", name,
                                                    d.idx, stat, lcl, target, ucl, runs.ooc_indices, name));
        out.tables.push_back(make_violations_table("violations", name + " Violations", stat, runs, d.labels));
        out.tables.push_back(make_chart_points_table("table", "Chart Report", name,
                                                     d.labels, d.size, stat, lcl, target, ucl, runs));
        const double n0 = d.size[0], top = std::round(ucl[0] * n0), bottom = std::round(lcl[0] * n0);
        add_oc_arl(out, proportion ? "True proportion of nonconforming items" : "True rate of nonconformities",
                   "First sample, n = " + fmt_num(n0, 9), target, 0.0, proportion ? std::min(1.0, 6.0 * target) : 6.0 * target,
                   [&](double v) {
            // P(X > top) and P(X < bottom) from the gamma and beta forms of the Poisson and binomial tails.
            const auto above_count = [&](double c) {
                if (v <= 0.0) return 0.0;
                if (!proportion) return st::math::gamma_cdf(n0 * v, c + 1.0, 1.0);
                if (c >= n0) return 0.0;
                return v >= 1.0 ? 1.0 : st::math::beta_cdf(v, c + 1.0, n0 - c);
            };
            double q = 0.0;
            if (std::isfinite(top)) q += above_count(top);
            if (std::isfinite(bottom) && bottom > 0.0) q += 1.0 - above_count(bottom - 1.0);
            return q;
        });
        return out;
    }

private:
    // Smallest non-negative integer satisfying a condition that stays true once met.
    template <typename Condition>
    static double smallest_count(double mean, double sigma, Condition&& ok) {
        double hi = std::ceil(mean + 5.0 * sigma + 5.0);
        while (!ok(hi)) hi = 2.0 * hi + 1.0;
        double lo = -1.0;
        while (hi - lo > 1.0) {
            const double mid = std::floor(0.5 * (lo + hi));
            (ok(mid) ? hi : lo) = mid;
        }
        return hi;
    }
};

}  // namespace

void register_attr_charts(ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<PChartProc>());
    registry.register_procedure(std::make_shared<PPrimeChartProc>());
    registry.register_procedure(std::make_shared<NPChartProc>());
    registry.register_procedure(std::make_shared<CChartProc>());
    registry.register_procedure(std::make_shared<UChartProc>());
    registry.register_procedure(std::make_shared<UPrimeChartProc>());
    registry.register_procedure(std::make_shared<GChartProc>());
    registry.register_procedure(std::make_shared<TChartProc>());
    registry.register_procedure(std::make_shared<CapChartVProc>());
    registry.register_procedure(std::make_shared<CapChartAProc>());
}

}  // namespace st::proc::spc
