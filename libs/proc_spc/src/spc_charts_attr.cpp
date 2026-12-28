#include "spc_common.hpp"

#include <cmath>

namespace st::proc::spc {

namespace {

using namespace st::engine;
using st::core::ErrorCode;
using st::core::JobContext;
using st::core::Result;
using st::model::DataBook;

struct CountSampleData {
    std::vector<double> count;
    std::vector<double> size;
    std::vector<double> idx;
    std::vector<std::string> labels;
    std::vector<int> n_int;
};

Result<CountSampleData> extract_count_and_size(
    const DataBook& db,
    const ProcedureRequest& req,
    const std::string& count_key,
    const std::string& size_key,
    double default_size = 1.0,
    bool require_size_positive = true) {
    auto c_res = require_column(db, req, count_key);
    if (!c_res) return c_res.error();
    const auto* c_col = *c_res;

    const std::string sz_name = req.input_str(size_key);
    const st::model::Column* s_col = sz_name.empty() ? nullptr : db.resolve_column(sz_name);
    if (!sz_name.empty() && !s_col) {
        return st::core::make_error(ErrorCode::InvalidArgument, "Column not found: " + sz_name);
    }

    const double fixed_sz = req.option_double("SampleSize", default_size);
    CountSampleData out;
    const size_t nrows = s_col ? std::min(c_col->size(), s_col->size()) : c_col->size();
    for (size_t r = 0; r < nrows; ++r) {
        if (req.is_row_excluded(r)) continue;
        const double cv = c_col->as_double(r);
        const double sv = s_col ? s_col->as_double(r) : fixed_sz;
        if (!st::core::is_finite_data(cv) || !st::core::is_finite_data(sv)) continue;
        if (require_size_positive && sv <= 0.0) continue;
        out.count.push_back(cv);
        out.size.push_back(sv);
        out.idx.push_back(static_cast<double>(out.count.size()));
        out.labels.push_back(std::to_string(out.count.size()));
        out.n_int.push_back(static_cast<int>(std::llround(sv)));
    }
    if (out.count.empty()) {
        return st::core::make_error(ErrorCode::InsufficientData, "No valid rows found.");
    }
    return out;
}

double compute_laney_sigma_z(const std::vector<double>& z) {
    if (z.size() < 2) return 1.0;
    double mr_sum = 0.0;
    for (size_t i = 1; i < z.size(); ++i) mr_sum += std::abs(z[i] - z[i - 1]);
    const double mr_bar = mr_sum / static_cast<double>(z.size() - 1);
    const double sz = mr_bar / const_d2(2);
    return (sz > 1e-9) ? sz : 1.0;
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
            {"RunsRules", "Apply Runs Rules", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Evaluate runs rules 1-4."}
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
        auto d_res = extract_count_and_size(db, req, "Data", "SampleSize", 100.0, true);
        if (!d_res) return d_res.error();
        const auto d = std::move(*d_res);
        const size_t k = d.count.size();
        const double k_sig = std::max(1.0, req.option_double("SigmaMultiplier", 3.0));
        const bool do_runs = req.option_bool("RunsRules", true);

        double total_c = 0.0, total_n = 0.0;
        std::vector<double> p(k);
        for (size_t i = 0; i < k; ++i) {
            p[i] = d.count[i] / d.size[i];
            total_c += d.count[i];
            total_n += d.size[i];
        }
        const double p_bar = opt_double_if_present(req, "TargetP").value_or(total_c / total_n);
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
        out.tables.push_back(make_violations_table("violations", "P Chart Violations", p, runs));
        out.tables.push_back(make_chart_points_table("table", "Sample Proportions", "p",
                                                     d.labels, d.n_int, p, lcl, p_bar, ucl, runs));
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
            {"RunsRules", "Apply Runs Rules", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Evaluate runs rules 1-4."}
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
        auto d_res = extract_count_and_size(db, req, "Data", "SampleSize", 100.0, true);
        if (!d_res) return d_res.error();
        const auto d = std::move(*d_res);
        const size_t k = d.count.size();
        const double k_sig = std::max(1.0, req.option_double("SigmaMultiplier", 3.0));
        const bool do_runs = req.option_bool("RunsRules", true);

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
        const double sigma_z = compute_laney_sigma_z(z);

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
        out.tables.push_back(make_violations_table("violations", "P' Violations", p, runs));
        out.tables.push_back(make_chart_points_table("table", "Laney P' Table", "p",
                                                     d.labels, d.n_int, p, lcl, p_bar, ucl, runs));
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
            {"RunsRules", "Apply Runs Rules", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Evaluate runs rules 1-4."}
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
        auto d_res = extract_count_and_size(db, req, "Data", "SampleSize", 100.0, true);
        if (!d_res) return d_res.error();
        const auto d = std::move(*d_res);
        const size_t k = d.count.size();
        const double k_sig = std::max(1.0, req.option_double("SigmaMultiplier", 3.0));
        const bool do_runs = req.option_bool("RunsRules", true);

        double total_c = 0.0, total_n = 0.0;
        for (size_t i = 0; i < k; ++i) { total_c += d.count[i]; total_n += d.size[i]; }
        const double p_bar = total_c / total_n;
        const double avg_n = total_n / static_cast<double>(k);
        const double np_bar = avg_n * p_bar;

        std::vector<double> lcl(k), ucl(k), sig(k);
        for (size_t i = 0; i < k; ++i) {
            sig[i] = std::sqrt(std::max(0.0, d.size[i] * p_bar * (1.0 - p_bar)));
            lcl[i] = std::max(0.0, d.size[i] * p_bar - k_sig * sig[i]);
            ucl[i] = std::min(d.size[i], d.size[i] * p_bar + k_sig * sig[i]);
        }
        const auto runs = check_runs_rules(d.count, np_bar, sig, k_sig, do_runs);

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
            {"CL (np-bar)", np_bar},
            {"LCL (first)", lcl[0]},
            {"UCL (first)", ucl[0]},
            {"OOC Points", static_cast<int64_t>(runs.ooc_indices.size())}
        }, out.analysis_summary));
        out.plots.push_back(make_control_chart_plot("plot", "NP Chart", "Sample", "Count Nonconforming",
                                                    d.idx, d.count, lcl, np_bar, ucl, runs.ooc_indices, "np"));
        out.tables.push_back(make_violations_table("violations", "NP Violations", d.count, runs));
        out.tables.push_back(make_chart_points_table("table", "NP Sample Table", "np",
                                                     d.labels, d.n_int, d.count, lcl, np_bar, ucl, runs));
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
            {"RunsRules", "Apply Runs Rules", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Evaluate runs rules 1-4."}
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
        const auto c = extract_numeric_column(**col_res, req);
        if (c.empty()) return st::core::make_error(ErrorCode::InsufficientData, "No valid observations.");
        const size_t k = c.size();
        const double k_sig = std::max(1.0, req.option_double("SigmaMultiplier", 3.0));
        const bool do_runs = req.option_bool("RunsRules", true);

        const double c_bar = opt_double_if_present(req, "TargetC").value_or(st::math::compute_summary_stats(c).mean);
        const double sig = std::sqrt(std::max(0.0, c_bar));
        const double lcl = std::max(0.0, c_bar - k_sig * sig);
        const double ucl = c_bar + k_sig * sig;

        std::vector<double> idx(k);
        std::vector<std::string> labels(k);
        std::vector<int> ones(k, 1);
        for (size_t i = 0; i < k; ++i) { idx[i] = static_cast<double>(i + 1); labels[i] = std::to_string(i + 1); }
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
        out.tables.push_back(make_violations_table("violations", "C Violations", c, runs));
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
            {"RunsRules", "Apply Runs Rules", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Evaluate runs rules 1-4."}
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
        auto d_res = extract_count_and_size(db, req, "Data", "SampleSize", 1.0, true);
        if (!d_res) return d_res.error();
        const auto d = std::move(*d_res);
        const size_t k = d.count.size();
        const double k_sig = std::max(1.0, req.option_double("SigmaMultiplier", 3.0));
        const bool do_runs = req.option_bool("RunsRules", true);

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
        out.tables.push_back(make_violations_table("violations", "U Violations", u, runs));
        out.tables.push_back(make_chart_points_table("table", "U Sample Table", "u",
                                                     d.labels, d.n_int, u, lcl, u_bar, ucl, runs));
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
            {"RunsRules", "Apply Runs Rules", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Evaluate runs rules 1-4."}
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
        auto d_res = extract_count_and_size(db, req, "Data", "SampleSize", 1.0, true);
        if (!d_res) return d_res.error();
        const auto d = std::move(*d_res);
        const size_t k = d.count.size();
        const double k_sig = std::max(1.0, req.option_double("SigmaMultiplier", 3.0));
        const bool do_runs = req.option_bool("RunsRules", true);

        double total_c = 0.0, total_n = 0.0;
        std::vector<double> u(k);
        for (size_t i = 0; i < k; ++i) { u[i] = d.count[i] / d.size[i]; total_c += d.count[i]; total_n += d.size[i]; }
        const double u_bar = total_c / total_n;
        std::vector<double> z(k, 0.0), sig_p(k);
        for (size_t i = 0; i < k; ++i) {
            sig_p[i] = std::sqrt(std::max(0.0, u_bar / d.size[i]));
            if (sig_p[i] > 0.0) z[i] = (u[i] - u_bar) / sig_p[i];
        }
        const double sigma_z = compute_laney_sigma_z(z);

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
        out.tables.push_back(make_violations_table("violations", "U' Violations", u, runs));
        out.tables.push_back(make_chart_points_table("table", "Laney U' Table", "u",
                                                     d.labels, d.n_int, u, lcl, u_bar, ucl, runs));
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
            {"RunsRules", "Apply Runs Rules", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Evaluate runs rules."}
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
        const auto g = extract_numeric_column(**col_res, req);
        if (g.empty()) return st::core::make_error(ErrorCode::InsufficientData, "No valid observations.");
        const size_t k = g.size();
        const double k_sig = std::max(1.0, req.option_double("SigmaMultiplier", 3.0));
        const double g_bar = st::math::compute_summary_stats(g).mean;
        const double cl = 0.693 * g_bar;  // Benneyan median center line
        const double sig = std::sqrt(std::max(0.0, g_bar * (g_bar + 1.0)));
        const double lcl = std::max(0.0, g_bar - k_sig * sig);
        const double ucl = g_bar + k_sig * sig;

        std::vector<double> idx(k);
        for (size_t i = 0; i < k; ++i) idx[i] = static_cast<double>(i + 1);
        const auto runs = check_limits_and_runs(g, g_bar, std::vector<double>(k, lcl),
                                                std::vector<double>(k, ucl), req.option_bool("RunsRules", true));

        ProcedureOutput out;
        out.procedure_id = "GCHART";
        out.title = "G Chart";
        out.scalars["g_bar"] = g_bar;
        out.scalars["median_cl"] = cl;
        out.scalars["p_est"] = 1.0 / (g_bar + 1.0);
        out.scalars["ucl"] = ucl;
        out.scalars["lcl"] = lcl;
        out.alert_status = alert_status_from_runs(runs);
        out.analysis_summary = "G chart: g-bar=" + fmt_num(g_bar) + ", estimated event rate p=" + fmt_num(1.0 / (g_bar + 1.0)) + ".";

        out.tables.push_back(make_kv_table("summary", "G Chart Summary", {
            {"Events (k)", static_cast<int64_t>(k)},
            {"Mean Opportunities (g-bar)", g_bar},
            {"Theoretical Median (0.693*g-bar)", cl},
            {"Estimated Event Probability (p)", 1.0 / (g_bar + 1.0)},
            {"LCL", lcl},
            {"UCL", ucl},
            {"OOC Points", static_cast<int64_t>(runs.ooc_indices.size())}
        }, out.analysis_summary));
        out.plots.push_back(make_control_chart_plot("plot", "G Chart", "Event", "Opportunities Between Events",
                                                    idx, g, std::vector<double>(k, lcl), g_bar,
                                                    std::vector<double>(k, ucl), runs.ooc_indices, "g"));
        out.tables.push_back(make_violations_table("violations", "G Chart Violations", g, runs));
        return out;
    }
};

// =============================================================================
// 8. TCHART — Rare-Event Time-Between-Events (T) Chart (transformed y = t^0.2777)
// =============================================================================
class TChartProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "TCHART", "T Chart (Time Between Events)",
            "SPC/Control Charts/Rare Events/T Chart", "SPC",
            "Time-between-rare-events chart using Nelson's Weibull-to-normal transformation y = t^(1/3.6).",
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
            {"RunsRules", "Apply Runs Rules", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Evaluate runs rules."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Chart Summary", OutputKind::Table, true, {}},
            {"plot", "T Chart (Transformed)", OutputKind::Plot, true, {}},
            {"violations", "Out-of-Control Signals", OutputKind::Table, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto col_res = require_column(db, req, "Data");
        if (!col_res) return col_res.error();
        const auto raw = extract_numeric_column(**col_res, req);
        std::vector<double> t, y;
        for (double v : raw) {
            if (v > 0.0) {
                t.push_back(v);
                y.push_back(std::pow(v, 1.0 / 3.6));
            }
        }
        if (y.size() < 2) return st::core::make_error(ErrorCode::InsufficientData, "Need at least 2 positive elapsed times.");
        const size_t k = y.size();
        const double k_sig = std::max(1.0, req.option_double("SigmaMultiplier", 3.0));
        const double y_bar = st::math::compute_summary_stats(y).mean;
        double mr_sum = 0.0;
        for (size_t i = 1; i < k; ++i) mr_sum += std::abs(y[i] - y[i - 1]);
        const double sigma_y = (mr_sum / static_cast<double>(k - 1)) / const_d2(2);
        const double lcl = std::max(0.0, y_bar - k_sig * sigma_y);
        const double ucl = y_bar + k_sig * sigma_y;

        std::vector<double> idx(k);
        for (size_t i = 0; i < k; ++i) idx[i] = static_cast<double>(i + 1);
        const auto runs = check_runs_rules(y, y_bar, sigma_y, k_sig, req.option_bool("RunsRules", true));

        ProcedureOutput out;
        out.procedure_id = "TCHART";
        out.title = "T Chart (Time Between Events)";
        out.scalars["cl_t"] = std::pow(y_bar, 3.6);
        out.scalars["ucl_t"] = std::pow(ucl, 3.6);
        out.scalars["lcl_t"] = std::pow(lcl, 3.6);
        out.scalars["sigma_y"] = sigma_y;
        out.alert_status = alert_status_from_runs(runs);
        out.analysis_summary = "T chart (y = t^(1/3.6)): CL(t)=" + fmt_num(std::pow(y_bar, 3.6)) +
                               ", LCL(t)=" + fmt_num(std::pow(lcl, 3.6)) +
                               ", UCL(t)=" + fmt_num(std::pow(ucl, 3.6)) + ".";

        out.tables.push_back(make_kv_table("summary", "T Chart Summary", {
            {"Events (k)", static_cast<int64_t>(k)},
            {"CL (transformed y)", y_bar},
            {"LCL (transformed y)", lcl},
            {"UCL (transformed y)", ucl},
            {"CL (original t units)", std::pow(y_bar, 3.6)},
            {"LCL (original t units)", std::pow(lcl, 3.6)},
            {"UCL (original t units)", std::pow(ucl, 3.6)},
            {"OOC Points", static_cast<int64_t>(runs.ooc_indices.size())}
        }, out.analysis_summary));
        out.plots.push_back(make_control_chart_plot("plot", "T Chart (Transformed t^0.2778)", "Event", "t^(1/3.6)",
                                                    idx, y, std::vector<double>(k, lcl), y_bar,
                                                    std::vector<double>(k, ucl), runs.ooc_indices, "T*"));
        out.tables.push_back(make_violations_table("violations", "T Chart Violations", y, runs));
        return out;
    }
};

// =============================================================================
// 9. CAPCHARTV — Capability Control Chart for Variables (Cpk over time)
// =============================================================================
class CapChartVProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "CAPCHARTV", "Capability Control Chart (Variables)",
            "SPC/Control Charts/Capability/Variables Capability Chart", "SPC",
            "Monitors subgroup Cpk over time with normal-approximation control limits.",
            "Capability Control Chart for Variables.md",
            {"spc", "capability", "cpk", "control chart"},
            {"CAPV"}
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
            {"LSL", "Lower Spec Limit (LSL)", OptionKind::Double, -3.0, -1e9, 1e9, true, {}, "Lower specification limit."},
            {"USL", "Upper Spec Limit (USL)", OptionKind::Double, 3.0, -1e9, 1e9, true, {}, "Upper specification limit."},
            {"TargetCpk", "Target Cpk", OptionKind::Double, 1.33, 0.1, 10.0, true, {}, "Minimum desired Cpk."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Summary", OutputKind::Table, true, {}},
            {"plot", "Subgroup Cpk Chart", OutputKind::Plot, true, {}},
            {"table", "Subgroup Capability", OutputKind::Table, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto sg_res = extract_subgroups(db, req, "Data", "Subgroup", 5, false);
        if (!sg_res) return sg_res.error();
        const auto sgs = std::move(*sg_res);
        const double lsl = req.option_double("LSL", -3.0);
        const double usl = req.option_double("USL", 3.0);
        const double target = req.option_double("TargetCpk", 1.33);
        if (usl <= lsl) return st::core::make_error(ErrorCode::InvalidArgument, "USL must be greater than LSL.");

        const size_t k = sgs.size();
        std::vector<double> cpk(k), idx(k), lcl(k), ucl(k);
        std::vector<std::string> labels(k);
        std::vector<int> ns(k);
        double sum_cpk = 0.0;
        for (size_t i = 0; i < k; ++i) {
            const auto ss = st::math::compute_summary_stats(sgs[i].values);
            const double s = std::max(1e-12, ss.stddev);
            const double c_i = std::min((usl - ss.mean) / (3.0 * s), (ss.mean - lsl) / (3.0 * s));
            cpk[i] = c_i;
            idx[i] = static_cast<double>(i + 1);
            labels[i] = sgs[i].label;
            ns[i] = static_cast<int>(ss.count);
            sum_cpk += c_i;
        }
        const double cpk_bar = sum_cpk / static_cast<double>(k);
        for (size_t i = 0; i < k; ++i) {
            const double dn = static_cast<double>(ns[i]);
            // Bissell's approximate SE of Cpk
            const double se = std::sqrt(1.0 / (9.0 * dn) + (cpk_bar * cpk_bar) / (2.0 * std::max(1.0, dn - 1.0)));
            lcl[i] = std::max(0.0, cpk_bar - 3.0 * se);
            ucl[i] = cpk_bar + 3.0 * se;
        }
        const auto runs = check_limits_and_runs(cpk, cpk_bar, lcl, ucl, true);

        ProcedureOutput out;
        out.procedure_id = "CAPCHARTV";
        out.title = "Capability Control Chart (Variables)";
        out.scalars["cpk_mean"] = cpk_bar;
        out.scalars["target_cpk"] = target;
        out.scalars["ooc_count"] = static_cast<double>(runs.ooc_indices.size());
        out.alert_status = (cpk_bar < target || runs.rule1_count > 0) ? "alert"
                         : (!runs.violations.empty() ? "warning" : "ok");
        out.analysis_summary = "Subgroup Cpk chart: mean Cpk=" + fmt_num(cpk_bar) + " (target=" + fmt_num(target) + ").";

        out.tables.push_back(make_kv_table("summary", "Variables Capability Chart Summary", {
            {"Subgroups (k)", static_cast<int64_t>(k)},
            {"LSL", lsl}, {"USL", usl},
            {"Target Cpk", target},
            {"Mean Subgroup Cpk", cpk_bar},
            {"OOC Subgroups", static_cast<int64_t>(runs.ooc_indices.size())}
        }, out.analysis_summary));
        auto plot = make_control_chart_plot("plot", "Subgroup Cpk Control Chart", "Subgroup", "Cpk",
                                            idx, cpk, lcl, cpk_bar, ucl, runs.ooc_indices, "Cpk");
        plot.ref_lines.push_back({true, target, "Target Cpk = " + fmt_num(target), "#F59E0B", "dot"});
        out.plots.push_back(std::move(plot));
        out.tables.push_back(make_chart_points_table("table", "Subgroup Cpk Table", "Cpk",
                                                     labels, ns, cpk, lcl, cpk_bar, ucl, runs));
        return out;
    }
};

// =============================================================================
// 10. CAPCHARTA — Capability Control Chart for Attributes (Z-bench / Sigma Level)
// =============================================================================
class CapChartAProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "CAPCHARTA", "Capability Control Chart (Attributes)",
            "SPC/Control Charts/Capability/Attributes Capability Chart", "SPC",
            "Monitors attribute process capability (short-term Z-score / sigma level) over time.",
            "Capability Control Chart for Attributes.md",
            {"spc", "capability", "attribute", "z-score", "dpmo"},
            {"CAPA"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Defectives Count", InputKind::NumericColumn, true, "Number of defective units per sample.", ""},
            {"SampleSize", "Sample Size Column", InputKind::NumericColumn, false, "Optional sample size column.", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"SampleSize", "Fixed Sample Size", OptionKind::Double, 100.0, 1.0, 1e9, true, {}, "Fixed sample size."},
            {"TargetSigma", "Target Sigma Level", OptionKind::Double, 3.0, 0.5, 6.0, true, {}, "Desired sigma quality level."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Summary", OutputKind::Table, true, {}},
            {"plot", "Z-Capability Chart", OutputKind::Plot, true, {}},
            {"table", "Sample Capability", OutputKind::Table, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto d_res = extract_count_and_size(db, req, "Data", "SampleSize", 100.0, true);
        if (!d_res) return d_res.error();
        const auto d = std::move(*d_res);
        const size_t k = d.count.size();
        const double target = req.option_double("TargetSigma", 3.0);

        double total_c = 0.0, total_n = 0.0;
        std::vector<double> z_cap(k);
        for (size_t i = 0; i < k; ++i) {
            total_c += d.count[i];
            total_n += d.size[i];
            const double p_i = std::clamp(d.count[i] / d.size[i], 0.5 / (d.size[i] + 1.0), 1.0 - 0.5 / (d.size[i] + 1.0));
            z_cap[i] = st::math::normal_quantile(1.0 - p_i);
        }
        const double p_bar = std::clamp(total_c / total_n, 1e-9, 1.0 - 1e-9);
        const double z_bar = st::math::normal_quantile(1.0 - p_bar);
        double mr_sum = 0.0;
        for (size_t i = 1; i < k; ++i) mr_sum += std::abs(z_cap[i] - z_cap[i - 1]);
        const double sig = (k > 1) ? (mr_sum / static_cast<double>(k - 1)) / const_d2(2) : 1.0;
        const std::vector<double> lcl(k, z_bar - 3.0 * sig), ucl(k, z_bar + 3.0 * sig);
        const auto runs = check_runs_rules(z_cap, z_bar, sig, 3.0, true);

        ProcedureOutput out;
        out.procedure_id = "CAPCHARTA";
        out.title = "Capability Control Chart (Attributes)";
        out.scalars["p_bar"] = p_bar;
        out.scalars["z_bench"] = z_bar;
        out.scalars["dpmo"] = p_bar * 1e6;
        out.alert_status = (z_bar < target || runs.rule1_count > 0) ? "alert" : "ok";
        out.analysis_summary = "Attribute capability chart: overall p-bar=" + fmt_num(p_bar) +
                               ", DPMO=" + fmt_num(p_bar * 1e6, 6) + ", Z-bench=" + fmt_num(z_bar) + ".";

        out.tables.push_back(make_kv_table("summary", "Attributes Capability Chart Summary", {
            {"Samples (k)", static_cast<int64_t>(k)},
            {"Overall p-bar", p_bar},
            {"Overall DPMO", p_bar * 1e6},
            {"Z-Bench (no 1.5 shift)", z_bar},
            {"Sigma Level (Z + 1.5)", z_bar + 1.5},
            {"Target Sigma", target}
        }, out.analysis_summary));
        auto plot = make_control_chart_plot("plot", "Attribute Z-Score Capability Chart", "Sample", "Z-Bench",
                                            d.idx, z_cap, lcl, z_bar, ucl, runs.ooc_indices, "Z");
        plot.ref_lines.push_back({true, target, "Target Z = " + fmt_num(target), "#F59E0B", "dot"});
        out.plots.push_back(std::move(plot));
        out.tables.push_back(make_chart_points_table("table", "Sample Z Table", "Z",
                                                     d.labels, d.n_int, z_cap, lcl, z_bar, ucl, runs));
        return out;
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
