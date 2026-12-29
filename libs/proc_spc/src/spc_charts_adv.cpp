#include "spc_common.hpp"

#include <optional>
#include <functional>
#include "st/math/linalg.hpp"
#include "st/math/timeseries.hpp"

#include <cmath>
#include <numeric>

namespace st::proc::spc {

namespace {

using namespace st::engine;
using st::core::ErrorCode;
using st::core::JobContext;
using st::core::Result;
using st::model::DataBook;

// Observations with the center and sigma used to monitor them.
struct SeriesEstimate {
    std::vector<double> vals;
    std::vector<double> idx;             // 1-based source rows
    std::vector<std::string> labels;
    std::vector<int> ns;
    double mu0{0.0};
    double sigma_x{0.0};
};

Result<SeriesEstimate> extract_monitoring_series(const DataBook& db, const ProcedureRequest& req, OptionReader& opt) {
    auto col_res = require_column(db, req, "Data");
    if (!col_res) return col_res.error();
    const auto target_mean = opt.optional("TargetMean");
    const auto target_sigma = opt.optional_positive("TargetSigma");
    if (opt.failed()) return opt.error();
    auto series = extract_series(**col_res, req);
    if (series.values.size() < 3) {
        return st::core::make_error(ErrorCode::InsufficientData, "Need at least 3 observations.");
    }
    SeriesEstimate se;
    se.mu0 = target_mean.value_or(st::math::compute_summary_stats(series.values).mean);
    se.sigma_x = target_sigma.value_or(series.moving_ranges().mean() / const_d2(2));
    if (!(se.sigma_x > 0.0)) {
        return st::core::make_error(ErrorCode::InsufficientData,
            "Adjacent observations do not differ, so sigma cannot be estimated. Enter a known sigma (TargetSigma).");
    }
    se.ns.assign(series.values.size(), 1);
    se.vals = std::move(series.values);
    se.idx = std::move(series.row_number);
    se.labels = std::move(series.labels);
    return se;
}

// =============================================================================
// 1. EWMA — Exponentially Weighted Moving Average Control Chart
// =============================================================================
class EwmaChartProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "EWMA", "EWMA Control Chart",
            "SPC/Control Charts/Time-Weighted/EWMA", "SPC",
            "Exponentially Weighted Moving Average chart sensitive to small process mean shifts.",
            "EWMA Charts.md",
            {"spc", "ewma", "time-weighted", "control chart"},
            {"EWMACHART"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {{"Data", "Observations", InputKind::NumericColumn, true, "Time-ordered observations.", ""}};
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"Lambda", "Smoothing Weight (lambda)", OptionKind::Double, 0.2, 0.01, 1.0, true, {}, "EWMA weight in (0, 1]."},
            {"L", "Control Limit Multiplier (L)", OptionKind::Double, 3.0, 1.0, 6.0, true, {}, "Limit width multiplier L."},
            {"TargetMean", "Target Mean (optional)", OptionKind::String, "", 0.0, 0.0, false, {}, "Optional target mean."},
            {"TargetSigma", "Target Sigma (optional)", OptionKind::String, "", 0.0, 0.0, false, {}, "Optional target sigma."},
            {"ExactLimits", "Use Exact Time-Varying Limits", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Include [1 - (1-lambda)^(2i)] factor."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Chart Summary", OutputKind::Table, true, {}},
            {"plot", "EWMA Chart", OutputKind::Plot, true, {}},
            {"violations", "Out-of-Control Signals", OutputKind::Table, true, {}},
            {"table", "EWMA Values", OutputKind::Table, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        OptionReader opt(req);
        auto se_res = extract_monitoring_series(db, req, opt);
        if (!se_res) return se_res.error();
        const auto se = std::move(*se_res);
        const size_t n = se.vals.size();
        const double lam = opt.number("Lambda", 0.2, 0.01, 1.0);
        const double L = opt.number("L", 3.0, 1.0, 6.0);
        const bool exact = opt.flag("ExactLimits", true);
        if (opt.failed()) return opt.error();

        std::vector<double> z(n), lcl(n), ucl(n), sig_z(n);
        const double asym_factor = lam / (2.0 - lam);
        double prev = se.mu0;
        for (size_t i = 0; i < n; ++i) {
            z[i] = lam * se.vals[i] + (1.0 - lam) * prev;
            prev = z[i];
            const double time_factor = exact ? (1.0 - std::pow(1.0 - lam, 2.0 * static_cast<double>(i + 1))) : 1.0;
            sig_z[i] = se.sigma_x * std::sqrt(asym_factor * time_factor);
            lcl[i] = se.mu0 - L * sig_z[i];
            ucl[i] = se.mu0 + L * sig_z[i];
        }
        const auto runs = check_limits_and_runs(z, se.mu0, lcl, ucl, false);

        ProcedureOutput out;
        out.procedure_id = "EWMA";
        out.title = "EWMA Control Chart";
        out.scalars["mu0"] = se.mu0;
        out.scalars["sigma"] = se.sigma_x;
        out.scalars["lambda"] = lam;
        out.scalars["L"] = L;
        out.scalars["ucl_asym"] = se.mu0 + L * se.sigma_x * std::sqrt(asym_factor);
        out.scalars["lcl_asym"] = se.mu0 - L * se.sigma_x * std::sqrt(asym_factor);
        out.scalars["final_ewma"] = z.back();
        out.scalars["ooc_count"] = static_cast<double>(runs.ooc_indices.size());
        out.alert_status = alert_status_from_runs(runs);
        out.analysis_summary = "EWMA chart (lambda=" + fmt_num(lam) + ", L=" + fmt_num(L) +
                               "): CL=" + fmt_num(se.mu0) + ", final Z=" + fmt_num(z.back()) +
                               ", OOC=" + std::to_string(runs.ooc_indices.size()) + ".";

        out.tables.push_back(make_kv_table("summary", "EWMA Summary", {
            {"Observations (n)", static_cast<int64_t>(n)},
            {"Lambda", lam}, {"L", L},
            {"Center Line (mu0)", se.mu0},
            {"Sigma (within)", se.sigma_x},
            {"Asymptotic LCL", out.scalars["lcl_asym"]},
            {"Asymptotic UCL", out.scalars["ucl_asym"]},
            {"Final EWMA", z.back()},
            {"OOC Points", static_cast<int64_t>(runs.ooc_indices.size())}
        }, out.analysis_summary));
        out.plots.push_back(make_control_chart_plot("plot", "EWMA Control Chart", "Observation", "EWMA (Z_i)",
                                                    se.idx, z, lcl, se.mu0, ucl, runs.ooc_indices, "EWMA"));
        out.tables.push_back(make_violations_table("violations", "EWMA Signals", z, runs, se.labels));
        out.tables.push_back(make_chart_points_table("table", "EWMA Values", "Z_i",
                                                     se.labels, se.ns, z, lcl, se.mu0, ucl, runs));
        return out;
    }
};

// =============================================================================
// 2. MACHART — Moving Average Control Chart
// =============================================================================
class MaChartProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "MACHART", "Moving Average (MA) Chart",
            "SPC/Control Charts/Time-Weighted/Moving Average", "SPC",
            "Simple Moving Average control chart with window span w and exact start-up control limits.",
            "Moving Average (MA) Charts.md",
            {"spc", "moving average", "time-weighted", "control chart"},
            {"MA"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {{"Data", "Observations", InputKind::NumericColumn, true, "Time-ordered observations.", ""}};
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"Span", "Moving Average Span (w)", OptionKind::Int, 5, 2.0, 50.0, true, {}, "Number of observations per moving average."},
            {"SigmaMultiplier", "Sigma Multiplier (k)", OptionKind::Double, 3.0, 1.0, 6.0, true, {}, "Control limit multiplier."},
            {"TargetMean", "Target Mean (optional)", OptionKind::String, "", 0.0, 0.0, false, {}, "Optional target mean."},
            {"TargetSigma", "Target Sigma (optional)", OptionKind::String, "", 0.0, 0.0, false, {}, "Optional target sigma."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Chart Summary", OutputKind::Table, true, {}},
            {"plot", "Moving Average Chart", OutputKind::Plot, true, {}},
            {"violations", "Out-of-Control Signals", OutputKind::Table, true, {}},
            {"table", "MA Values", OutputKind::Table, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        OptionReader opt(req);
        auto se_res = extract_monitoring_series(db, req, opt);
        if (!se_res) return se_res.error();
        const auto se = std::move(*se_res);
        const size_t n = se.vals.size();
        const size_t w = static_cast<size_t>(opt.integer("Span", 5, 2, 50));
        const double k_sig = opt.number("SigmaMultiplier", 3.0, 1.0, 6.0);
        if (opt.failed()) return opt.error();

        std::vector<double> ma(n), lcl(n), ucl(n);
        for (size_t i = 0; i < n; ++i) {
            const size_t cnt = std::min(i + 1, w);
            double sum = 0.0;
            for (size_t j = 0; j < cnt; ++j) sum += se.vals[i - j];
            ma[i] = sum / static_cast<double>(cnt);
            const double sd = se.sigma_x / std::sqrt(static_cast<double>(cnt));
            lcl[i] = se.mu0 - k_sig * sd;
            ucl[i] = se.mu0 + k_sig * sd;
        }
        const auto runs = check_limits_and_runs(ma, se.mu0, lcl, ucl, false);

        ProcedureOutput out;
        out.procedure_id = "MACHART";
        out.title = "Moving Average (MA) Chart";
        out.scalars["mu0"] = se.mu0;
        out.scalars["sigma"] = se.sigma_x;
        out.scalars["span"] = static_cast<double>(w);
        out.scalars["ooc_count"] = static_cast<double>(runs.ooc_indices.size());
        out.alert_status = alert_status_from_runs(runs);
        out.analysis_summary = "MA chart (span=" + std::to_string(w) + "): CL=" + fmt_num(se.mu0) +
                               ", OOC=" + std::to_string(runs.ooc_indices.size()) + ".";

        out.tables.push_back(make_kv_table("summary", "MA Chart Summary", {
            {"Observations (n)", static_cast<int64_t>(n)},
            {"Span (w)", static_cast<int64_t>(w)},
            {"Center Line", se.mu0},
            {"Steady-State LCL", se.mu0 - k_sig * se.sigma_x / std::sqrt(static_cast<double>(w))},
            {"Steady-State UCL", se.mu0 + k_sig * se.sigma_x / std::sqrt(static_cast<double>(w))},
            {"OOC Points", static_cast<int64_t>(runs.ooc_indices.size())}
        }, out.analysis_summary));
        out.plots.push_back(make_control_chart_plot("plot", "Moving Average Chart", "Observation", "Moving Average",
                                                    se.idx, ma, lcl, se.mu0, ucl, runs.ooc_indices, "MA"));
        out.tables.push_back(make_violations_table("violations", "MA Signals", ma, runs, se.labels));
        out.tables.push_back(make_chart_points_table("table", "MA Table", "MA",
                                                     se.labels, se.ns, ma, lcl, se.mu0, ucl, runs));
        return out;
    }
};

// =============================================================================
// 3. CUSUMCHART — V-Mask CUSUM Control Chart
// =============================================================================
class CusumVMaskProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "CUSUMCHART", "Cusum Charts (V-Mask)",
            "SPC/Control Charts/Time-Weighted/CUSUM (V-Mask)", "SPC",
            "Cumulative Sum (CUSUM) chart with symmetric V-mask parameters (h, k, d, theta).",
            "Cusum Charts (V-Mask).md",
            {"spc", "cusum", "v-mask", "time-weighted"},
            {"VMASK"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {{"Data", "Observations", InputKind::NumericColumn, true, "Time-ordered observations.", ""}};
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"H", "Decision Interval (h)", OptionKind::Double, 5.0, 0.5, 20.0, true, {}, "Standardized V-mask half-height h."},
            {"K", "Reference Value (k)", OptionKind::Double, 0.5, 0.05, 5.0, true, {}, "Allowable slack k (in sigma units)."},
            {"TargetMean", "Target Mean (optional)", OptionKind::String, "", 0.0, 0.0, false, {}, "Optional target mean."},
            {"TargetSigma", "Target Sigma (optional)", OptionKind::String, "", 0.0, 0.0, false, {}, "Optional target sigma."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "V-Mask Summary", OutputKind::Table, true, {}},
            {"plot", "CUSUM V-Mask Chart", OutputKind::Plot, true, {}},
            {"violations", "V-Mask Signals", OutputKind::Table, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        OptionReader opt(req);
        auto se_res = extract_monitoring_series(db, req, opt);
        if (!se_res) return se_res.error();
        const auto se = std::move(*se_res);
        const size_t n = se.vals.size();
        const double h = opt.number("H", 5.0, 0.5, 20.0);
        const double k_ref = opt.number("K", 0.5, 0.05, 5.0);
        if (opt.failed()) return opt.error();
        const double lead_d = h / k_ref;
        const double slope = k_ref * se.sigma_x;
        const double half_h = h * se.sigma_x;

        std::vector<double> cum(n);
        double acc = 0.0;
        for (size_t i = 0; i < n; ++i) {
            acc += (se.vals[i] - se.mu0);
            cum[i] = acc;
        }

        // A mask placed at point i is crossed when cum[i] - cum[j] > h + k * (i - j) for some
        // earlier j, the origin C0 = 0 included. That maximum over j follows the tabular
        // recursion, so one pass finds every signal.
        RunsAnalysis runs;
        double up = 0.0, down = 0.0;
        for (size_t i = 0; i < n; ++i) {
            up = std::max(0.0, up + (se.vals[i] - se.mu0) - slope);
            down = std::max(0.0, down - (se.vals[i] - se.mu0) - slope);
            if (up > half_h) {
                runs.add(i, 1, "upper", "V-mask lower arm crossed (upward shift)");
            } else if (down > half_h) {
                runs.add(i, 1, "lower", "V-mask upper arm crossed (downward shift)");
            }
        }

        // Draw V-mask arms anchored at the last point
        const double x_start = se.idx.front();
        const double x_end = se.idx.back();
        const double c_end = cum.back();
        PlotSpec plot;
        plot.key = "plot";
        plot.title = "CUSUM Chart with V-Mask";
        plot.kind = PlotKind::ControlChart;
        plot.x_label = "Observation";
        plot.y_label = "Cumulative Sum";
        plot.series.push_back({"CUSUM", PlotKind::ControlChart, se.idx, cum, {}, {}, {}, {}, {}, {}, {}, "#2563EB", "solid", 2.0, 5.0, true, true});
        plot.ref_lines.push_back({true, 0.0, "CL = 0", "#16A34A", "solid"});
        plot.series.push_back({"V-Mask Upper", PlotKind::Line, {x_start, x_end + lead_d}, {c_end + half_h + slope * (x_end - x_start), c_end}, {}, {}, {}, {}, {}, {}, {}, "#DC2626", "dash", 1.5, 0.0, false, true});
        plot.series.push_back({"V-Mask Lower", PlotKind::Line, {x_start, x_end + lead_d}, {c_end - half_h - slope * (x_end - x_start), c_end}, {}, {}, {}, {}, {}, {}, {}, "#DC2626", "dash", 1.5, 0.0, false, true});
        if (!runs.ooc_indices.empty()) {
            PlotSeries ooc_s;
            ooc_s.name = "Signal";
            ooc_s.kind = PlotKind::Scatter;
            ooc_s.color = "#DC2626";
            ooc_s.marker_size = 8.0;
            for (size_t idx : runs.ooc_indices) {
                ooc_s.x.push_back(se.idx[idx]);
                ooc_s.y.push_back(cum[idx]);
            }
            plot.series.push_back(std::move(ooc_s));
        }

        ProcedureOutput out;
        out.procedure_id = "CUSUMCHART";
        out.title = "Cusum Charts (V-Mask)";
        out.scalars["h"] = h;
        out.scalars["k"] = k_ref;
        out.scalars["lead_distance_d"] = lead_d;
        out.scalars["final_cusum"] = cum.back();
        out.scalars["ooc_count"] = static_cast<double>(runs.ooc_indices.size());
        out.alert_status = alert_status_from_runs(runs);
        out.analysis_summary = "CUSUM V-Mask (h=" + fmt_num(h) + ", k=" + fmt_num(k_ref) +
                               ", d=" + fmt_num(lead_d) + "): final CUSUM=" + fmt_num(cum.back()) +
                               ", signals=" + std::to_string(runs.ooc_indices.size()) + ".";

        out.tables.push_back(make_kv_table("summary", "CUSUM V-Mask Summary", {
            {"Observations (n)", static_cast<int64_t>(n)},
            {"Target Mean (mu0)", se.mu0},
            {"Sigma", se.sigma_x},
            {"Decision Interval (h)", h},
            {"Reference Value (k)", k_ref},
            {"Lead Distance (d = h/k)", lead_d},
            {"Final CUSUM", cum.back()},
            {"Signals Detected", static_cast<int64_t>(runs.ooc_indices.size())}
        }, out.analysis_summary));
        out.plots.push_back(std::move(plot));
        out.tables.push_back(make_violations_table("violations", "V-Mask Signals", cum, runs, se.labels));
        return out;
    }
};

// =============================================================================
// 4. TABULARCUSUM — Two-Sided Tabular CUSUM (C+ / C-)
// =============================================================================
class TabularCusumProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "TABULARCUSUM", "Cusum Charts (Tabular)",
            "SPC/Control Charts/Time-Weighted/CUSUM (Tabular)", "SPC",
            "Two-sided tabular CUSUM (C+ and C-) with decision interval H = h*sigma and FIR headstart.",
            "Cusum Charts (Tabular).md",
            {"spc", "cusum", "tabular", "time-weighted"},
            {"CUSUM"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {{"Data", "Observations", InputKind::NumericColumn, true, "Time-ordered observations.", ""}};
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"H", "Decision Interval (h)", OptionKind::Double, 5.0, 0.5, 20.0, true, {}, "H = h * sigma."},
            {"K", "Slack Parameter (k)", OptionKind::Double, 0.5, 0.05, 5.0, true, {}, "K = k * sigma (0.5 detects 1-sigma shift)."},
            {"Headstart", "FIR Headstart (0 = off, 0.5 = H/2)", OptionKind::Double, 0.0, 0.0, 1.0, true, {}, "Fraction of H for initial C0+/C0-."},
            {"TargetMean", "Target Mean (optional)", OptionKind::String, "", 0.0, 0.0, false, {}, "Optional target mean."},
            {"TargetSigma", "Target Sigma (optional)", OptionKind::String, "", 0.0, 0.0, false, {}, "Optional target sigma."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "CUSUM Summary", OutputKind::Table, true, {}},
            {"plot", "Tabular CUSUM Chart", OutputKind::Plot, true, {}},
            {"table", "CUSUM Table (C+ / C-)", OutputKind::Table, true, {}},
            {"violations", "Out-of-Control Signals", OutputKind::Table, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        OptionReader opt(req);
        auto se_res = extract_monitoring_series(db, req, opt);
        if (!se_res) return se_res.error();
        const auto se = std::move(*se_res);
        const size_t n = se.vals.size();
        const double h = opt.number("H", 5.0, 0.5, 20.0);
        const double k_ref = opt.number("K", 0.5, 0.05, 5.0);
        const double fir = opt.number("Headstart", 0.0, 0.0, 1.0);
        if (opt.failed()) return opt.error();
        const double H = h * se.sigma_x;
        const double K = k_ref * se.sigma_x;

        std::vector<double> cp(n), cm(n), plot_neg(n);
        double c_plus = fir * H;
        double c_minus = fir * H;
        RunsAnalysis runs;
        TableOutput tbl;
        tbl.key = "table";
        tbl.title = "Tabular CUSUM Values";
        tbl.headers = {"Point", "Value", "C+ (Upper)", "C- (Lower)", "Status"};

        for (size_t i = 0; i < n; ++i) {
            c_plus = std::max(0.0, (se.vals[i] - (se.mu0 + K)) + c_plus);
            c_minus = std::max(0.0, ((se.mu0 - K) - se.vals[i]) + c_minus);
            cp[i] = c_plus;
            cm[i] = c_minus;
            plot_neg[i] = -c_minus;
            std::string status = "OK";
            if (c_plus > H) {
                status = "High (OOC)";
                runs.add(i, 1, "upper", "C+ exceeded H = " + fmt_num(H));
            }
            if (c_minus > H) {
                status = (status == "OK") ? "Low (OOC)" : "Both (OOC)";
                runs.add(i, 1, "lower", "C- exceeded H = " + fmt_num(H));
            }
            tbl.rows.push_back({se.labels[i], se.vals[i], cp[i], cm[i], status});
        }

        PlotSpec plot;
        plot.key = "plot";
        plot.title = "Tabular CUSUM Chart (C+ and -C-)";
        plot.kind = PlotKind::ControlChart;
        plot.x_label = "Observation";
        plot.y_label = "CUSUM";
        plot.series.push_back({"C+ (Upper)", PlotKind::ControlChart, se.idx, cp, {}, {}, {}, {}, {}, {}, {}, "#2563EB", "solid", 2.0, 4.0, true, true});
        plot.series.push_back({"-C- (Lower)", PlotKind::ControlChart, se.idx, plot_neg, {}, {}, {}, {}, {}, {}, {}, "#7C3AED", "solid", 2.0, 4.0, true, true});
        plot.ref_lines.push_back({true, H, "UCL (+H) = " + fmt_num(H), "#DC2626", "dash"});
        plot.ref_lines.push_back({true, 0.0, "CL = 0", "#16A34A", "solid"});
        plot.ref_lines.push_back({true, -H, "LCL (-H) = " + fmt_num(-H), "#DC2626", "dash"});

        ProcedureOutput out;
        out.procedure_id = "TABULARCUSUM";
        out.title = "Cusum Charts (Tabular)";
        out.scalars["mu0"] = se.mu0;
        out.scalars["sigma"] = se.sigma_x;
        out.scalars["H"] = H;
        out.scalars["K"] = K;
        out.scalars["max_c_plus"] = *std::max_element(cp.begin(), cp.end());
        out.scalars["max_c_minus"] = *std::max_element(cm.begin(), cm.end());
        out.scalars["ooc_count"] = static_cast<double>(runs.ooc_indices.size());
        out.alert_status = alert_status_from_runs(runs);
        out.analysis_summary = "Tabular CUSUM (h=" + fmt_num(h) + ", k=" + fmt_num(k_ref) +
                               "): H=" + fmt_num(H) + ", max C+=" + fmt_num(out.scalars["max_c_plus"]) +
                               ", max C-=" + fmt_num(out.scalars["max_c_minus"]) + ".";

        out.tables.push_back(make_kv_table("summary", "Tabular CUSUM Summary", {
            {"Observations (n)", static_cast<int64_t>(n)},
            {"Target Mean (mu0)", se.mu0},
            {"Sigma", se.sigma_x},
            {"K = k * sigma", K},
            {"H = h * sigma", H},
            {"Max C+", out.scalars["max_c_plus"]},
            {"Max C-", out.scalars["max_c_minus"]},
            {"OOC Points", static_cast<int64_t>(runs.ooc_indices.size())}
        }, out.analysis_summary));
        out.plots.push_back(std::move(plot));
        out.tables.push_back(std::move(tbl));
        out.tables.push_back(make_violations_table("violations", "CUSUM Signals", se.vals, runs, se.labels));
        return out;
    }
};

// =============================================================================
// 5. ARIMACHART — Autocorrelated Data Control Chart via AR(p) residuals
// =============================================================================
class ArimaChartProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "ARIMACHART", "ARIMA Control Chart",
            "SPC/Control Charts/Special/ARIMA Chart", "SPC",
            "Fits an AR(p) model to autocorrelated process data and monitors one-step-ahead forecast errors on an I-MR chart.",
            "ARIMA Charts.md",
            {"spc", "arima", "autocorrelated", "residuals"},
            {"ARIMA_SPC"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {{"Data", "Time Series", InputKind::NumericColumn, true, "Autocorrelated process observations.", ""}};
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"OrderP", "AR Order (p)", OptionKind::Int, 1, 1.0, 10.0, true, {}, "Autoregressive order p."},
            {"DiffOrder", "Differencing Order (d)", OptionKind::Int, 0, 0.0, 2.0, true, {}, "Number of regular differences."},
            {"SigmaMultiplier", "Sigma Multiplier (k)", OptionKind::Double, 3.0, 1.0, 6.0, true, {}, "Control limit multiplier."},
            {"RunsRules", "Apply Runs Rules", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Evaluate runs rules 2-5."},
            extended_runs_option()
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Model Summary", OutputKind::Table, true, {}},
            {"plot", "Residual Control Chart", OutputKind::Plot, true, {}},
            {"violations", "Out-of-Control Signals", OutputKind::Table, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto col_res = require_column(db, req, "Data");
        if (!col_res) return col_res.error();
        OptionReader opt(req);
        const int d = opt.integer("DiffOrder", 0, 0, 2);
        const int p = opt.integer("OrderP", 1, 1, 10);
        const double k_sig = opt.number("SigmaMultiplier", 3.0, 1.0, 6.0);
        const RunsOptions rules = read_runs_options(opt);
        if (opt.failed()) return opt.error();
        const auto source = extract_series(**col_res, req);
        const auto& raw = source.values;
        const bool has_gap = std::find(source.follows_gap.begin(), source.follows_gap.end(), true) !=
                             source.follows_gap.end();
        if (raw.size() < static_cast<size_t>(p + d + 5)) {
            return st::core::make_error(ErrorCode::InsufficientData, "Insufficient data for AR(p) model.");
        }
        if (std::all_of(raw.begin(), raw.end(), [&](double v) { return v == raw.front(); })) {
            return st::core::make_error(ErrorCode::InsufficientData, "The series is constant, so no model can be fitted.");
        }
        const auto series = (d > 0) ? st::math::difference(raw, d, 0) : raw;
        if (series.size() < static_cast<size_t>(p + 5)) {
            return st::core::make_error(ErrorCode::InsufficientData, "Insufficient data for AR(p) model.");
        }
        auto ar = st::math::fit_ar(series, p, 5, 0.95, true);
        if (!ar) return ar.error();

        std::vector<double> resid, idx;
        for (size_t i = 0; i < ar->residuals.size(); ++i) {
            if (std::isfinite(ar->residuals[i])) {
                resid.push_back(ar->residuals[i]);
                idx.push_back(static_cast<double>(i + 1));
            }
        }
        double magnitude = 0.0;
        for (double v : raw) magnitude = std::max(magnitude, std::abs(v));
        const double sigma_e = std::sqrt(std::max(0.0, ar->sigma2));
        if (!(sigma_e > 1e-10 * magnitude)) {
            return st::core::make_error(ErrorCode::InsufficientData,
                "The model fits the series exactly, so residual sigma cannot be estimated.");
        }
        if (!std::isfinite(sigma_e) || !std::isfinite(ar->aic)) {
            return st::core::make_error(ErrorCode::InvalidArgument,
                "The model cannot be computed for these data: the values are too large.");
        }
        const std::vector<double> lcl(resid.size(), -k_sig * sigma_e);
        const std::vector<double> ucl(resid.size(), k_sig * sigma_e);
        const auto runs = check_runs_rules(resid, 0.0, sigma_e, k_sig, rules);

        ProcedureOutput out;
        out.procedure_id = "ARIMACHART";
        out.title = "ARIMA Control Chart";
        if (has_gap) {
            out.warnings.push_back("The series contains missing or excluded rows; the values around each gap were joined.");
        }
        out.scalars["ar_p"] = static_cast<double>(p);
        out.scalars["diff_d"] = static_cast<double>(d);
        out.scalars["sigma_residual"] = sigma_e;
        out.scalars["aic"] = ar->aic;
        out.scalars["ooc_count"] = static_cast<double>(runs.ooc_indices.size());
        out.alert_status = alert_status_from_runs(runs);
        out.analysis_summary = "ARI(" + std::to_string(p) + "," + std::to_string(d) +
                               ") residual chart: sigma_e=" + fmt_num(sigma_e) +
                               ", AIC=" + fmt_num(ar->aic) + ".";

        std::vector<std::pair<std::string, CellValue>> kv = {
            {"Model", "ARI(" + std::to_string(p) + "," + std::to_string(d) + ")"},
            {"Residual Count", static_cast<int64_t>(resid.size())},
            {"Residual Std Dev", sigma_e},
            {"AIC", ar->aic},
            {"BIC", ar->bic},
            {"LCL", -k_sig * sigma_e},
            {"UCL", k_sig * sigma_e},
            {"OOC Points", static_cast<int64_t>(runs.ooc_indices.size())}
        };
        for (size_t j = 0; j < ar->phi.size(); ++j) {
            kv.push_back({"AR(" + std::to_string(j + 1) + ") phi", ar->phi[j]});
        }
        out.tables.push_back(make_kv_table("summary", "ARIMA Chart Summary", kv, out.analysis_summary));
        out.plots.push_back(make_control_chart_plot("plot", "Forecast Error (Residual) Control Chart",
                                                    "Index", "Residual", idx, resid, lcl, 0.0, ucl,
                                                    runs.ooc_indices, "Residual"));
        out.tables.push_back(make_violations_table("violations", "Residual Signals", resid, runs));
        return out;
    }
};

// =============================================================================
// 6. CUSCORECHART — Box-Luceno Cuscore Chart for specific fault signatures
// =============================================================================
class CuscoreChartProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "CUSCORECHART", "Cuscore Control Chart",
            "SPC/Control Charts/Special/Cuscore Chart", "SPC",
            "Cuscore statistic Q = sum(a_i * r_i) with limits k*sigma*sqrt(sum r_i^2) for detecting a specified disturbance.",
            "Cuscore Charts.md",
            {"spc", "cuscore", "box-luceno", "fault detection"},
            {"CUSCORE"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {{"Data", "Observations", InputKind::NumericColumn, true, "Time-ordered observations or residuals.", ""}};
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"FaultType", "Signal to Detect", OptionKind::Enum, "Step", 0.0, 0.0, false,
             {"Step", "Ramp", "Spike", "Bump", "Exponential", "Sine", "Custom", "Drift"},
             "Disturbance the chart is tuned to. Drift is the same as Ramp."},
            {"BumpLength", "Bump Length (samples)", OptionKind::Int, 5, 2.0, 1000.0, true, {}, "Used when FaultType = Bump."},
            {"Rate", "Exponential Rate", OptionKind::Double, 0.1, -1.0, 1.0, true, {}, "Used when FaultType = Exponential: exp(rate * t)."},
            {"Period", "Sine Period (samples)", OptionKind::Double, 12.0, 2.0, 100000.0, true, {}, "Used when FaultType = Sine."},
            {"SinePhase", "Sine Phase (radians)", OptionKind::Double, 0.0, -6.3, 6.3, true, {}, "Used when FaultType = Sine."},
            {"CustomSignal", "Custom Signal", OptionKind::String, "", 0.0, 0.0, false, {},
             "Used when FaultType = Custom: up to 12 values separated by spaces or commas."},
            {"SigmaMultiplier", "Sigma Multiplier (k)", OptionKind::Double, 3.0, 1.0, 6.0, true, {}, "Control limit multiplier."},
            {"TargetMean", "Target Mean (optional)", OptionKind::String, "", 0.0, 0.0, false, {}, "Optional baseline mean."},
            {"TargetSigma", "Target Sigma (optional)", OptionKind::String, "", 0.0, 0.0, false, {}, "Optional baseline sigma."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Cuscore Summary", OutputKind::Table, true, {}},
            {"plot", "Cuscore Chart", OutputKind::Plot, true, {}},
            {"violations", "Out-of-Control Signals", OutputKind::Table, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        OptionReader opt(req);
        const std::string ftype = opt.choice("FaultType", "Step",
            {"Step", "Ramp", "Spike", "Bump", "Exponential", "Sine", "Custom", "Drift"});
        const int bump = opt.integer("BumpLength", 5, 2, 1000);
        const double rate = opt.number("Rate", 0.1, -1.0, 1.0);
        const double period = opt.number("Period", 12.0, 2.0, 100000.0);
        const double phase = opt.number("SinePhase", 0.0, -6.3, 6.3);
        const double k_sig = opt.number("SigmaMultiplier", 3.0, 1.0, 6.0);
        std::vector<double> window;  // signature of a disturbance of limited length
        if (ftype == "Spike") window = {1.0};
        if (ftype == "Bump") window.assign(static_cast<size_t>(bump), 1.0);
        if (ftype == "Custom") window = parse_signal(option_text(req, "CustomSignal"), opt);
        auto se_res = extract_monitoring_series(db, req, opt);
        if (!se_res) return se_res.error();
        const auto se = std::move(*se_res);
        const size_t n = se.vals.size();
        if (ftype == "Exponential" && std::abs(rate) * static_cast<double>(n) > 300.0) {
            return st::core::make_error(ErrorCode::InvalidArgument,
                "Rate is too large for a series this long; exp(rate * t) overflows.");
        }

        // Q_j = sum of a_i * r_i, whose standard deviation is sigma * sqrt(sum of r_i^2).
        std::vector<double> q(n), lcl(n), ucl(n);
        double acc = 0.0, ssq = 0.0;
        for (size_t j = 0; j < n; ++j) {
            if (window.empty()) {
                const double t = static_cast<double>(j + 1);
                double r = 1.0;
                if (ftype == "Ramp" || ftype == "Drift") r = t;
                else if (ftype == "Exponential") r = std::exp(rate * t);
                else if (ftype == "Sine") r = std::sin(6.28318530717958647692 * t / period + phase);
                acc += (se.vals[j] - se.mu0) * r;
                ssq += r * r;
            } else {
                // The disturbance would be ending now: match it against the latest points.
                acc = ssq = 0.0;
                const size_t len = std::min(window.size(), j + 1);
                for (size_t i = 0; i < len; ++i) {
                    const double r = window[window.size() - 1 - i];
                    acc += (se.vals[j - i] - se.mu0) * r;
                    ssq += r * r;
                }
            }
            q[j] = acc;
            ucl[j] = k_sig * se.sigma_x * std::sqrt(ssq);
            lcl[j] = -ucl[j];
        }
        const auto runs = check_limits_and_runs(q, 0.0, lcl, ucl, false);

        ProcedureOutput out;
        out.procedure_id = "CUSCORECHART";
        out.title = "Cuscore Control Chart";
        out.scalars["final_cuscore"] = q.back();
        out.scalars["max_cuscore"] = *std::max_element(q.begin(), q.end());
        out.scalars["limit"] = ucl.back();
        out.scalars["sigma"] = se.sigma_x;
        out.scalars["ooc_count"] = static_cast<double>(runs.ooc_indices.size());
        out.alert_status = alert_status_from_runs(runs);
        out.analysis_summary = "Cuscore chart (" + ftype + " signal): final Q=" + fmt_num(q.back()) +
                               ", limits at the last point +/-" + fmt_num(ucl.back()) +
                               ", OOC=" + std::to_string(runs.ooc_indices.size()) + ".";

        out.tables.push_back(make_kv_table("summary", "Cuscore Summary", {
            {"Observations (n)", static_cast<int64_t>(n)},
            {"Signal to Detect", ftype},
            {"Baseline Mean", se.mu0},
            {"Sigma", se.sigma_x},
            {"Final Q", q.back()},
            {"Largest Q", out.scalars["max_cuscore"]},
            {"UCL (last point)", ucl.back()},
            {"LCL (last point)", lcl.back()},
            {"OOC Points", static_cast<int64_t>(runs.ooc_indices.size())}
        }, out.analysis_summary));
        out.plots.push_back(make_control_chart_plot("plot", "Cuscore Chart (" + ftype + ")", "Row", "Cuscore Q",
                                                    se.idx, q, lcl, 0.0, ucl, runs.ooc_indices, "Q"));
        out.tables.push_back(make_violations_table("violations", "Cuscore Signals", q, runs, se.labels));
        return out;
    }

private:
    static std::vector<double> parse_signal(std::string text, OptionReader& opt) {
        std::replace_if(text.begin(), text.end(), [](char c) { return c == ',' || c == ';' || c == '\t'; }, ' ');
        std::vector<double> out;
        size_t pos = 0;
        while ((pos = text.find_first_not_of(' ', pos)) != std::string::npos) {
            const size_t end = std::min(text.find(' ', pos), text.size());
            const auto v = parse_finite_number(std::string_view(text).substr(pos, end - pos));
            if (!v) {
                opt.fail("CustomSignal: '" + text.substr(pos, end - pos) + "' is not a number.");
                return {};
            }
            out.push_back(*v);
            pos = end;
        }
        while (!out.empty() && out.back() == 0.0) out.pop_back();
        if (out.empty() || out.size() > 12) opt.fail("CustomSignal needs 1 to 12 values that are not all zero.");
        return out;
    }
};

// =============================================================================
// 7. RUNCHART — Nonparametric Run Chart with two runs tests
// =============================================================================
struct RunCount {
    size_t runs{0};
    size_t longest{0};
    size_t positive{0};
    size_t negative{0};
};

// Runs of equal sign; zeros are ignored.
RunCount count_runs(const std::vector<double>& values) {
    RunCount c;
    int last = 0;
    size_t length = 0;
    for (double v : values) {
        if (v == 0.0) continue;
        const int sign = v > 0.0 ? 1 : -1;
        ++(sign > 0 ? c.positive : c.negative);
        if (sign != last) {
            ++c.runs;
            length = 0;
        }
        last = sign;
        c.longest = std::max(c.longest, ++length);
    }
    return c;
}

struct RandomnessTest {
    bool computable{false};
    double expected{0.0};
    double p_ge{0.0};
    double p_le{0.0};
};

struct MannKendall {
    double s{0.0};            // pairs that rise minus pairs that fall
    double se{0.0};
    std::optional<double> z;  // not used when the p-value is exact
    double p_up{0.0};         // P(S >= s) without a trend
    double p_down{0.0};       // P(S <= s)
};

// Mann-Kendall trend test (Gilbert 1987). The p-values are exact for n <= 10 and use the normal
// approximation with continuity correction otherwise. nullopt when all values are equal.
std::optional<MannKendall> mann_kendall(const std::vector<double>& x) {
    const size_t n = x.size();
    std::vector<double> levels = x;
    std::sort(levels.begin(), levels.end());
    levels.erase(std::unique(levels.begin(), levels.end()), levels.end());
    if (levels.size() < 2) return std::nullopt;

    // Counts of the values seen so far, in a Fenwick tree over the sorted levels.
    std::vector<int64_t> tree(levels.size() + 1, 0), ties(levels.size(), 0);
    const auto seen_up_to = [&](size_t rank) {
        int64_t c = 0;
        for (size_t i = rank; i > 0; i -= i & (~i + 1)) c += tree[i];
        return c;
    };
    int64_t s = 0;
    for (size_t j = 0; j < n; ++j) {
        const auto rank = static_cast<size_t>(std::lower_bound(levels.begin(), levels.end(), x[j]) - levels.begin()) + 1;
        s += seen_up_to(rank - 1) - (static_cast<int64_t>(j) - seen_up_to(rank));
        ++ties[rank - 1];
        for (size_t i = rank; i < tree.size(); i += i & (~i + 1)) ++tree[i];
    }

    const auto term = [](double t) { return t * (t - 1.0) * (2.0 * t + 5.0); };
    double var = term(static_cast<double>(n));
    for (int64_t t : ties) var -= term(static_cast<double>(t));
    MannKendall r;
    r.s = static_cast<double>(s);
    r.se = std::sqrt(var / 18.0);
    if (n > 10) {
        r.z = (r.s - (s > 0 ? 1.0 : (s < 0 ? -1.0 : 0.0))) / r.se;
        r.p_up = st::math::normal_cdf(-*r.z);
        r.p_down = st::math::normal_cdf(*r.z);
        return r;
    }
    // S = untied pairs - 2 * inversions. The orderings of the values are counted by inversions:
    // adding a block of t equal values multiplies the generating function by a Gaussian binomial,
    // built here by the recursion G(a, b) = G(a - 1, b) + q^a G(a, b - 1).
    const std::function<std::vector<double>(int64_t, int64_t)> gaussian = [&](int64_t a, int64_t b) {
        std::vector<double> g(static_cast<size_t>(a * b + 1), 0.0);
        if (a == 0 || b == 0) return std::vector<double>{1.0};
        const auto left = gaussian(a - 1, b), right = gaussian(a, b - 1);
        for (size_t i = 0; i < left.size(); ++i) g[i] += left[i];
        for (size_t i = 0; i < right.size(); ++i) g[i + static_cast<size_t>(a)] += right[i];
        return g;
    };
    std::vector<double> ways = {1.0};
    int64_t placed = 0, untied = 0;
    for (int64_t t : ties) {
        const auto g = gaussian(placed, t);
        std::vector<double> next(ways.size() + g.size() - 1, 0.0);
        for (size_t i = 0; i < ways.size(); ++i) {
            for (size_t j = 0; j < g.size(); ++j) next[i + j] += ways[i] * g[j];
        }
        ways = std::move(next);
        untied += placed * t;
        placed += t;
    }
    const double total = std::accumulate(ways.begin(), ways.end(), 0.0);
    for (size_t inv = 0; inv < ways.size(); ++inv) {
        const int64_t value = untied - 2 * static_cast<int64_t>(inv);
        if (value >= s) r.p_up += ways[inv] / total;
        if (value <= s) r.p_down += ways[inv] / total;
    }
    return r;
}

// Normal approximation with continuity correction.
RandomnessTest randomness_test(size_t runs, double expected, double variance) {
    RandomnessTest t;
    if (!(variance > 0.0)) return t;
    const double k = static_cast<double>(runs);
    const double sd = std::sqrt(variance);
    t.computable = true;
    t.expected = expected;
    t.p_ge = st::math::normal_cdf((expected - (k - 0.5)) / sd);
    t.p_le = st::math::normal_cdf(((k + 0.5) - expected) / sd);
    return t;
}

class RunChartProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "RUNCHART", "Run Chart",
            "SPC/Control Charts/Nonparametric/Run Chart", "SPC",
            "Plots observations over time around the median with runs tests and the Mann-Kendall trend test.",
            "Run Chart.md",
            {"spc", "run chart", "nonparametric", "runs test"},
            {"RUN"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {{"Data", "Observations", InputKind::NumericColumn, true, "Time-ordered observations.", ""}};
    }

    std::vector<OptionSpec> options() const override {
        return {{"TrendAlternative", "Mann-Kendall Alternative", OptionKind::Enum, "Two-sided", 0.0, 0.0, false,
                 {"Two-sided", "Upward", "Downward"}, "Type of trend the Mann-Kendall test looks for."}};
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Run Chart Summary", OutputKind::Table, true, {}},
            {"tests", "Tests for Randomness", OutputKind::Table, true, {}},
            {"trend", "Mann-Kendall Test", OutputKind::Table, true, {}},
            {"plot", "Run Chart", OutputKind::Plot, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto col_res = require_column(db, req, "Data");
        if (!col_res) return col_res.error();
        OptionReader opt(req);
        const std::string alternative = opt.choice("TrendAlternative", "Two-sided", {"Two-sided", "Upward", "Downward"});
        if (opt.failed()) return opt.error();
        const auto series = extract_series(**col_res, req);
        const auto& x = series.values;
        if (x.size() < 4) return st::core::make_error(ErrorCode::InsufficientData, "Need at least 4 observations.");
        const double median = st::math::compute_summary_stats(x).median;

        // Values equal to the median, and steps between equal values, are not counted.
        std::vector<double> sides, steps;
        for (double v : x) sides.push_back(v - median);
        for (size_t i = 1; i < x.size(); ++i) steps.push_back(x[i] - x[i - 1]);
        const RunCount level = count_runs(sides);
        const RunCount updown = count_runs(steps);

        RandomnessTest level_test, updown_test;
        const double n1 = static_cast<double>(level.positive);
        const double n2 = static_cast<double>(level.negative);
        if (level.positive > 0 && level.negative > 0 && n1 + n2 > 2.0) {
            const double n = n1 + n2;
            level_test = randomness_test(level.runs, 2.0 * n1 * n2 / n + 1.0,
                                         2.0 * n1 * n2 * (2.0 * n1 * n2 - n) / (n * n * (n - 1.0)));
        }
        const double m = static_cast<double>(updown.positive + updown.negative) + 1.0;
        if (m >= 4.0) updown_test = randomness_test(updown.runs, (2.0 * m - 1.0) / 3.0, (16.0 * m - 29.0) / 90.0);

        ProcedureOutput out;
        out.procedure_id = "RUNCHART";
        out.title = "Run Chart";
        out.scalars["median"] = median;
        out.scalars["runs"] = static_cast<double>(level.runs);
        out.scalars["runs_updown"] = static_cast<double>(updown.runs);

        TableOutput tests;
        tests.key = "tests";
        tests.title = "Tests for Randomness";
        tests.headers = {"Test", "Observed", "Expected", "Longest", "P(>=)", "P(<=)"};
        bool nonrandom = false;
        const auto add_test = [&](const std::string& name, const std::string& suffix, const RunCount& c,
                                  const RandomnessTest& t) {
            std::vector<CellValue> row = {name, static_cast<int64_t>(c.runs)};
            if (t.computable) {
                row.insert(row.end(), {t.expected, static_cast<int64_t>(c.longest), t.p_ge, t.p_le});
                out.scalars["expected_runs" + suffix] = t.expected;
                out.scalars["p_ge" + suffix] = t.p_ge;
                out.scalars["p_le" + suffix] = t.p_le;
                nonrandom = nonrandom || t.p_ge < 0.025 || t.p_le < 0.025;
            } else {
                row.insert(row.end(), {std::string("not computable"), static_cast<int64_t>(c.longest),
                                       std::monostate{}, std::monostate{}});
            }
            tests.rows.push_back(std::move(row));
        };
        add_test("Runs above and below median", "", level, level_test);
        add_test("Runs up and down", "_updown", updown, updown_test);
        tests.footnotes = {
            "A small P(>=) means more runs than expected (mixing or oscillation); a small P(<=) means fewer "
            "(clustering or trending). Either below 0.025 rejects randomness at the 5% level."};

        TableOutput trend;
        trend.key = "trend";
        trend.title = "Mann-Kendall Test";
        trend.headers = {"Test", "Sum", "Std. Error", "Statistic", "P-Value"};
        std::string trend_text = "the Mann-Kendall test is not computable";
        bool has_trend = false;
        if (const auto mk = mann_kendall(x)) {
            const double p = alternative == "Upward" ? mk->p_up
                           : alternative == "Downward" ? mk->p_down
                           : std::min(1.0, 2.0 * std::min(mk->p_up, mk->p_down));
            trend.rows.push_back({"Mann-Kendall", mk->s, mk->se, mk->z ? CellValue{*mk->z} : CellValue{std::monostate{}}, p});
            out.scalars["mk_s"] = mk->s;
            out.scalars["mk_se"] = mk->se;
            if (mk->z) out.scalars["mk_z"] = *mk->z;
            out.scalars["mk_p"] = p;
            has_trend = p < 0.05;
            trend_text = std::string(has_trend ? "a" : "no") + " significant " +
                         (alternative == "Two-sided" ? "" : (alternative == "Upward" ? "upward " : "downward ")) +
                         "trend (Mann-Kendall P=" + fmt_num(p) + ")";
            if (!mk->z) trend.footnotes.push_back("The P-value is exact.");
        } else {
            trend.rows.push_back({"Mann-Kendall", std::string("not computable"), std::monostate{}, std::monostate{}, std::monostate{}});
        }
        trend.footnotes.push_back("Null hypothesis: no trend. Alternative hypothesis: " +
            std::string(alternative == "Two-sided" ? "upward or downward" : (alternative == "Upward" ? "upward" : "downward")) +
            " monotonic trend.");
        out.alert_status = (nonrandom || has_trend) ? "warning" : "ok";

        const std::string verdict = (!level_test.computable && !updown_test.computable)
            ? "the runs tests are not computable for these data"
            : (nonrandom ? "the sequence does not look random" : "no evidence against randomness");
        out.analysis_summary = "Run chart (n=" + std::to_string(x.size()) + "): median=" + fmt_num(median) +
                               ", runs about the median=" + std::to_string(level.runs) + ", runs up and down=" +
                               std::to_string(updown.runs) + "; " + verdict + "; " + trend_text + ".";

        out.tables.push_back(make_kv_table("summary", "Run Chart Summary", {
            {"Observations (n)", static_cast<int64_t>(x.size())},
            {"Median", median},
            {"Values Above Median", static_cast<int64_t>(level.positive)},
            {"Values Below Median", static_cast<int64_t>(level.negative)}
        }, out.analysis_summary));
        out.tables.push_back(std::move(tests));
        out.tables.push_back(std::move(trend));

        PlotSpec plot;
        plot.key = "plot";
        plot.title = "Run Chart";
        plot.kind = PlotKind::ControlChart;
        plot.x_label = "Observation";
        plot.y_label = (*col_res)->name;
        plot.series.push_back({(*col_res)->name, PlotKind::Line, series.row_number, x, {}, {}, {}, {}, {}, {}, {}, "#2563EB", "solid", 2.0, 5.0, true, true});
        plot.ref_lines.push_back({true, median, "Median = " + fmt_num(median), "#16A34A", "solid"});
        out.plots.push_back(std::move(plot));
        return out;
    }
};

// =============================================================================
// 8. TSQUARED — Hotelling T^2 Multivariate Control Chart
// =============================================================================
class TSquaredProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "TSQUARED", "Multivariate T-Squared Chart",
            "SPC/Control Charts/Multivariate/Hotelling T-Squared", "SPC",
            "Hotelling T^2 multivariate control chart using Eigen covariance inversion and exact Beta/F Phase I/II limits.",
            "Multivariate T-Squared Control Chart.md",
            {"spc", "multivariate", "hotelling", "t-squared"},
            {"HOTELLINGT2", "T2CHART"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Variables", "Process Variables", InputKind::NumericColumnList, true, "Two or more correlated numeric columns.", ""},
            {"Subgroup", "Subgroup ID Column", InputKind::AnyColumn, false,
             "Optional column of subgroup identifiers; consecutive rows with the same code form a subgroup.", ""},
            {"StandardMeans", "Standard Means Column", InputKind::NumericColumn, false,
             "Control to standard: a column holding the established mean of each variable, in the order of the variables.", ""},
            {"StandardCovariances", "Standard Covariances Column", InputKind::NumericColumn, false,
             "Control to standard: a column holding the established covariance matrix, row by row (p x p values).", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"Alpha", "False Alarm Rate (alpha)", OptionKind::Double, 0.0027, 1e-6, 0.2, true, {}, "Overall Type I error probability."},
            {"SubgroupSize", "Subgroup Size", OptionKind::Int, 1, 1.0, 100000.0, true, {},
             "1 for individual observations; m when each m consecutive rows form a subgroup."},
            {"Phase", "Control Phase", OptionKind::Enum, "Phase I", 0.0, 0.0, false, {"Phase I", "Phase II"},
             "Phase I judges the samples that set the limits; Phase II judges later samples against a baseline. "
             "Not used when standards are entered."},
            {"BaselineRows", "Baseline Samples (Phase II)", OptionKind::Int, 0, 0.0, 1e9, true, {},
             "Phase II: number of leading complete rows (or subgroups) that estimate the mean and covariance."},
            {"StandardSampleSize", "Standard Sample Size", OptionKind::Int, 0, 0.0, 1e9, true, {},
             "Number of rows (or subgroups) from which the entered standards were estimated; 0 when they are known values."},
            {"CovarianceMethod", "Covariance Estimate", OptionKind::Enum, "Pooled", 0.0, 0.0, false,
             {"Pooled", "Successive differences"},
             "For individual observations. Successive differences capture only short-term variation."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "T-Squared Summary", OutputKind::Table, true, {}},
            {"plot", "Hotelling T-Squared Chart", OutputKind::Plot, true, {}},
            {"violations", "Out-of-Control Signals", OutputKind::Table, true, {}},
            {"table", "T-Squared Values", OutputKind::Table, true, {}},
            {"gv_plot", "Generalized Variance Chart", OutputKind::Plot, true, {}},
            {"gv_table", "Generalized Variances", OutputKind::Table, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        OptionReader opt(req);
        const double alpha = opt.number("Alpha", 0.0027, 1e-6, 0.2);
        const int size = opt.integer("SubgroupSize", 1, 1, 100000);
        bool phase1 = opt.choice("Phase", "Phase I", {"Phase I", "Phase II"}) == "Phase I";
        const bool successive =
            opt.choice("CovarianceMethod", "Pooled", {"Pooled", "Successive differences"}) != "Pooled";
        const int baseline = opt.integer("BaselineRows", 0, 0, 1000000000);
        const double k_std = opt.integer("StandardSampleSize", 0, 0, 1000000000);
        if (opt.failed()) return opt.error();
        auto group_col = optional_column(db, req, "Subgroup");
        if (!group_col) return group_col.error();
        auto mean_col = optional_column(db, req, "StandardMeans");
        if (!mean_col) return mean_col.error();
        auto cov_col = optional_column(db, req, "StandardCovariances");
        if (!cov_col) return cov_col.error();
        const bool grouped = *group_col || size > 1;
        const bool standards = *mean_col || *cov_col;
        if (standards && !(*mean_col && *cov_col)) {
            return st::core::make_error(ErrorCode::InvalidArgument,
                "Control to standard needs both the StandardMeans and the StandardCovariances column.");
        }
        if (standards && baseline > 0) {
            return st::core::make_error(ErrorCode::InvalidArgument,
                "Enter either standards or BaselineRows, not both.");
        }
        if (!standards && k_std > 0.0) {
            return st::core::make_error(ErrorCode::InvalidArgument,
                "StandardSampleSize applies only when StandardMeans and StandardCovariances are entered.");
        }
        if (standards) phase1 = false;

        auto mat_res = extract_numeric_matrix(db, req, "Variables", 2, (grouped || standards) ? 1 : 5);
        if (!mat_res) return mat_res.error();
        const auto& M = mat_res->matrix;
        const Eigen::Index p = M.cols();
        const double dp = static_cast<double>(p);
        const std::string unit = grouped ? "Subgroup" : "Observation";

        ProcedureOutput out;
        const std::vector<Sample> samples = grouped ? form_subgroups(M, mat_res->row_indices, *group_col, size, req, out.warnings)
                                                    : individuals(M, mat_res->row_indices);
        const size_t m = samples.size();
        if (m == 0) return st::core::make_error(ErrorCode::InsufficientData, "No subgroup has at least 2 complete rows.");
        if (grouped && successive) {
            out.warnings.push_back("Successive differences apply to individual observations; the covariances of subgrouped "
                                   "data are pooled within the subgroups.");
        }

        Eigen::VectorXd mean = Eigen::VectorXd::Zero(p);
        Eigen::MatrixXd S = Eigen::MatrixXd::Zero(p, p);
        size_t m0 = 0;      // samples that set the limits
        double n0 = 0.0;    // rows in them
        std::string method;
        if (standards) {
            const auto mu = finite_values(**mean_col), cov = finite_values(**cov_col);
            const auto np = static_cast<size_t>(p);
            if (mu.size() != np || cov.size() != np * np) {
                return st::core::make_error(ErrorCode::InvalidArgument,
                    "For " + std::to_string(np) + " variables, StandardMeans must hold " + std::to_string(np) +
                    " values and StandardCovariances " + std::to_string(np * np) + "; they hold " +
                    std::to_string(mu.size()) + " and " + std::to_string(cov.size()) + ".");
            }
            for (Eigen::Index r = 0; r < p; ++r) {
                mean(r) = mu[static_cast<size_t>(r)];
                for (Eigen::Index c = 0; c < p; ++c) S(r, c) = cov[static_cast<size_t>(r * p + c)];
            }
            for (Eigen::Index r = 0; r < p; ++r) {
                for (Eigen::Index c = 0; c < r; ++c) {
                    if (std::abs(S(r, c) - S(c, r)) > 1e-6 * std::sqrt(std::abs(S(r, r) * S(c, c)))) {
                        return st::core::make_error(ErrorCode::InvalidArgument, "The standard covariance matrix is not symmetric.");
                    }
                }
            }
            method = k_std > 0.0 ? "Standards estimated from " + fmt_num(k_std, 9) + " previous samples" : "Known standards";
        } else {
            if (!phase1 && (baseline <= 0 || static_cast<size_t>(baseline) >= m)) {
                return st::core::make_error(ErrorCode::InvalidArgument,
                    "Phase II needs standards or BaselineRows, the number of leading " +
                    std::string(grouped ? "subgroups" : "rows") + " that set the limits; it must be smaller than the number of " +
                    (grouped ? "subgroups" : "complete rows") + " (" + std::to_string(m) + ").");
            }
            m0 = phase1 ? m : static_cast<size_t>(baseline);
            for (size_t i = 0; i < m0; ++i) {
                mean += samples[i].n * samples[i].mean;
                n0 += samples[i].n;
            }
            mean /= n0;
            if (grouped) {
                for (size_t i = 0; i < m0; ++i) S += (samples[i].n - 1.0) * samples[i].cov;
                S /= n0 - static_cast<double>(m0);
                method = "Pooled within subgroups";
            } else {
                const Eigen::MatrixXd base = M.topRows(static_cast<Eigen::Index>(m0));
                if (successive && m0 > 1) {
                    const Eigen::MatrixXd diff = base.bottomRows(base.rows() - 1) - base.topRows(base.rows() - 1);
                    S = diff.transpose() * diff / (2.0 * static_cast<double>(m0 - 1));
                } else if (m0 > 1) {
                    S = st::math::covariance_matrix(base);
                }
                method = successive ? "Successive differences" : "Pooled";
            }
            if (grouped ? !(n0 - static_cast<double>(m0) - dp + 1.0 >= 1.0 && m0 > 1) : m0 <= static_cast<size_t>(p) + 1) {
                return st::core::make_error(ErrorCode::InsufficientData,
                    grouped ? "Need at least 2 subgroups and more observations to estimate the covariance matrix."
                            : "Need more rows than variables + 1 to estimate the covariance matrix.");
            }
        }
        auto inv = invert_covariance(S, mat_res->col_names);
        if (!inv) return inv.error();

        // Upper limit of T-squared for sample i, from the calculations section of the specification.
        const auto upper_limit = [&](size_t i) {
            const double n = samples[i].n;
            const auto f_limit = [&](double factor, double df2) {
                return df2 > 0.0 ? factor * st::math::f_quantile(1.0 - alpha, dp, df2) : std::numeric_limits<double>::quiet_NaN();
            };
            if (standards && k_std == 0.0) return st::math::chi2_quantile(1.0 - alpha, dp);
            if (standards && !grouped) {
                return f_limit(dp * (k_std + 1.0) * (k_std - 1.0) / (k_std * (k_std - dp)), k_std - dp);
            }
            if (standards) {
                // The specification prints p(n+1)(m-1) with n current samples; the mean and covariance rest
                // on the k previous ones, so the factor is (k+1) as in Montgomery (2009), eq. 11.21.
                const double df2 = k_std * (n - 1.0) - dp + 1.0;
                return f_limit(dp * (k_std + 1.0) * (n - 1.0) / df2, df2);
            }
            const double d0 = static_cast<double>(m0);
            if (!grouped) {
                return i < m0 ? (d0 - 1.0) * (d0 - 1.0) / d0 * st::math::beta_quantile(1.0 - alpha, dp * 0.5, (d0 - dp - 1.0) * 0.5)
                              : f_limit(dp * (d0 + 1.0) * (d0 - 1.0) / (d0 * (d0 - dp)), d0 - dp);
            }
            // With n0 = m0 * n these are p(m0 -+ 1)(n - 1) / (m0(n - 1) - p + 1); this form allows unequal sizes.
            const double df = n0 - d0;
            return f_limit((i < m0 ? 1.0 - n / n0 : 1.0 + n / n0) * dp * df / (df - dp + 1.0), df - dp + 1.0);
        };

        std::vector<double> t2(m), idx(m), limit(m), sizes(m);
        std::vector<std::string> labels(m);
        double t2_sum = 0.0;
        RunsAnalysis runs;
        for (size_t i = 0; i < m; ++i) {
            const Eigen::VectorXd diff = samples[i].mean - mean;
            t2[i] = std::max(0.0, samples[i].n * diff.dot(*inv * diff));
            limit[i] = upper_limit(i);
            if (!std::isfinite(limit[i])) {
                return st::core::make_error(ErrorCode::InsufficientData,
                    "The standard sample size is too small to set a limit for " + std::to_string(p) + " variables.");
            }
            idx[i] = samples[i].x;
            labels[i] = samples[i].label;
            sizes[i] = samples[i].n;
            t2_sum += t2[i];
            if (t2[i] > limit[i]) runs.add(i, 1, "upper", "T^2 exceeded UCL = " + fmt_num(limit[i]));
        }
        const double ucl = limit.back();
        const double t2_mean = t2_sum / static_cast<double>(m);

        out.procedure_id = "TSQUARED";
        out.title = "Multivariate T-Squared Control Chart";
        out.scalars["ucl"] = ucl;
        out.scalars["t2_mean"] = t2_mean;
        out.scalars["t2_max"] = *std::max_element(t2.begin(), t2.end());
        out.scalars["p"] = dp;
        out.scalars["n"] = static_cast<double>(m);
        out.scalars["ooc_count"] = static_cast<double>(runs.ooc_indices.size());
        out.alert_status = alert_status_from_runs(runs);
        out.analysis_summary = "Hotelling T^2 chart (" + std::to_string(p) + " variables, " + (grouped ? "subgroups=" : "n=") +
                               std::to_string(m) + "): UCL=" + fmt_num(ucl) +
                               ", OOC=" + std::to_string(runs.ooc_indices.size());

        std::vector<std::pair<std::string, CellValue>> kv = {
            {"Variables (p)", static_cast<int64_t>(p)},
            {grouped ? "Subgroups (m)" : "Observations (m)", static_cast<int64_t>(m)},
            {"Phase", std::string(phase1 ? "Phase I" : (standards ? "Phase II (control to standard)" : "Phase II"))}
        };
        if (!standards) kv.push_back({grouped ? "Subgroups Used for Limits" : "Rows Used for Limits", static_cast<int64_t>(m0)});
        kv.push_back({"Covariance Estimate", method});
        kv.push_back({"Alpha", alpha});
        kv.push_back({"UCL", ucl});
        kv.push_back({"Mean T^2", t2_mean});
        kv.push_back({"Max T^2", out.scalars["t2_max"]});
        kv.push_back({grouped ? "OOC Subgroups" : "OOC Observations", static_cast<int64_t>(runs.ooc_indices.size())});

        std::optional<TableOutput> gv_table;
        std::optional<PlotSpec> gv_plot;
        if (grouped) {
            // Generalized variance |S_i|, for subgroups of at least p + 1 rows.
            const double det = S.determinant();
            const bool known = standards && k_std == 0.0;
            std::vector<double> gv, gx, gn, gl, gc, gu;
            std::vector<std::string> gname;
            RunsAnalysis gruns;
            for (const Sample& s : samples) {
                if (s.n < dp + 1.0) continue;
                double b1 = 1.0, up = 1.0;
                for (int j = 1; j <= static_cast<int>(p); ++j) {
                    b1 *= (s.n - j) / (s.n - 1.0);
                    up *= (s.n - j + 2.0) / (s.n - 1.0);
                }
                const double b2 = b1 * (up - b1);
                const double sigma_det = known ? det : det / b1;
                gx.push_back(s.x);
                gn.push_back(s.n);
                gname.push_back(s.label);
                gv.push_back(s.cov.determinant());
                gc.push_back(sigma_det * b1);
                gu.push_back(sigma_det * (b1 + 3.0 * std::sqrt(b2)));
                gl.push_back(std::max(0.0, sigma_det * (b1 - 3.0 * std::sqrt(b2))));
                if (gv.back() > gu.back()) gruns.add(gv.size() - 1, 1, "upper", "|S| exceeded UCL");
                if (gv.back() < gl.back()) gruns.add(gv.size() - 1, 1, "lower", "|S| below LCL");
            }
            if (gv.empty()) {
                out.warnings.push_back("The generalized variance chart needs subgroups of at least " + std::to_string(p + 1) + " rows.");
            } else {
                out.scalars["gv_cl"] = gc.back();
                out.scalars["gv_ucl"] = gu.back();
                out.scalars["gv_lcl"] = gl.back();
                out.scalars["gv_max"] = *std::max_element(gv.begin(), gv.end());
                out.scalars["gv_ooc"] = static_cast<double>(gruns.ooc_indices.size());
                kv.push_back({"Generalized Variance LCL", gl.back()});
                kv.push_back({"Generalized Variance UCL", gu.back()});
                kv.push_back({"Generalized Variances Beyond Limits", static_cast<int64_t>(gruns.ooc_indices.size())});
                if (!gruns.ooc_indices.empty()) out.alert_status = "alert";
                out.analysis_summary += ", generalized variances beyond limits=" + std::to_string(gruns.ooc_indices.size());
                gv_plot = make_control_chart_plot("gv_plot", "Generalized Variance Chart", unit, "|S|", gx, gv, gl, gc, gu,
                                                  gruns.ooc_indices, "|S|");
                gv_table = make_chart_points_table("gv_table", "Generalized Variances", "|S|", gname, gn, gv, gl, gc, gu, gruns);
            }
        }
        out.analysis_summary += ".";

        const std::vector<double> zero(m, 0.0);
        out.tables.push_back(make_kv_table("summary", "Hotelling T^2 Summary", kv, out.analysis_summary));
        out.plots.push_back(make_control_chart_plot("plot", "Hotelling T^2 Control Chart", unit, "T^2",
                                                    idx, t2, zero, dp, limit, runs.ooc_indices, "T^2"));
        out.tables.push_back(make_violations_table("violations", "T^2 Signals", t2, runs, labels));
        out.tables.push_back(make_chart_points_table("table", "T^2 Values", "T^2", labels, sizes, t2, zero, dp, limit, runs));
        if (gv_plot) out.plots.push_back(std::move(*gv_plot));
        if (gv_table) out.tables.push_back(std::move(*gv_table));
        return out;
    }

private:
    // One plotted point: a row, or a subgroup of rows with its covariance matrix.
    struct Sample {
        Eigen::VectorXd mean;
        Eigen::MatrixXd cov;
        double n{1.0};
        double x{0.0};
        std::string label;
    };

    static std::vector<double> finite_values(const st::model::Column& c) {
        std::vector<double> v;
        for (size_t r = 0; r < c.size(); ++r) {
            if (const double d = c.as_double(r); st::core::is_finite_data(d)) v.push_back(d);
        }
        return v;
    }

    static std::vector<Sample> individuals(const Eigen::MatrixXd& M, const std::vector<size_t>& rows) {
        std::vector<Sample> out;
        for (size_t i = 0; i < rows.size(); ++i) {
            out.push_back({M.row(static_cast<Eigen::Index>(i)).transpose(), {}, 1.0, static_cast<double>(rows[i] + 1),
                           std::to_string(rows[i] + 1)});
        }
        return out;
    }

    // Blocks of consecutive rows; an incomplete row keeps its place in the block but is not used.
    static std::vector<Sample> form_subgroups(const Eigen::MatrixXd& M, const std::vector<size_t>& rows,
                                              const st::model::Column* codes, int size, const ProcedureRequest& req,
                                              std::vector<std::string>& warnings) {
        struct Block { std::string label; std::vector<Eigen::Index> members; };
        std::vector<Block> blocks;
        size_t next = 0;      // position in rows
        size_t position = 0;  // row number once filtered rows have closed up
        const size_t last = rows.back() + 1;
        for (size_t r = 0; r < last; ++r) {
            const bool complete = rows[next] == r;
            const auto member = static_cast<Eigen::Index>(next);
            if (complete) ++next;
            if (codes) {
                if (req.is_row_excluded(r) || r >= codes->size() || codes->is_missing(r)) continue;
                const std::string label = codes->as_string(r);
                if (blocks.empty() || blocks.back().label != label) blocks.push_back({label, {}});
            } else {
                if (is_filtered_out(req, r)) continue;
                if (position % static_cast<size_t>(size) == 0) blocks.push_back({std::to_string(blocks.size() + 1), {}});
                ++position;
            }
            if (complete) blocks.back().members.push_back(member);
        }

        std::vector<Sample> out;
        size_t dropped = 0;
        for (size_t b = 0; b < blocks.size(); ++b) {
            const auto& members = blocks[b].members;
            if (members.size() < 2) {
                ++dropped;
                continue;
            }
            Eigen::MatrixXd X(static_cast<Eigen::Index>(members.size()), M.cols());
            for (size_t i = 0; i < members.size(); ++i) X.row(static_cast<Eigen::Index>(i)) = M.row(members[i]);
            out.push_back({X.colwise().mean().transpose(), st::math::covariance_matrix(X), static_cast<double>(members.size()),
                           static_cast<double>(b + 1), blocks[b].label});
        }
        if (dropped > 0) {
            warnings.push_back(std::to_string(dropped) + " subgroup(s) with fewer than 2 complete rows were left out.");
        }
        return out;
    }
};

// =============================================================================
// 9. MEWMA — Multivariate EWMA Control Chart (Lowry et al. 1992)
// =============================================================================
class MewmaProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "MEWMA", "Multivariate EWMA Control Chart",
            "SPC/Control Charts/Multivariate/MEWMA", "SPC",
            "Lowry et al. (1992) Multivariate Exponentially Weighted Moving Average control chart.",
            "Multivariate EWMA Control Chart.md",
            {"spc", "multivariate", "mewma", "ewma"},
            {"MEWMACHART"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {{"Variables", "Process Variables", InputKind::NumericColumnList, true, "Two or more correlated numeric columns.", ""}};
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"Lambda", "Smoothing Weight (lambda)", OptionKind::Double, 0.2, 0.05, 1.0, true, {}, "MEWMA weight r in (0, 1]."},
            {"H", "UCL Threshold (h)", OptionKind::Double, 0.0, 0.0, 1e6, true, {}, "Upper control limit h (0 = auto chi2 approximation)."},
            {"Alpha", "False Alarm Rate (alpha)", OptionKind::Double, 0.005, 1e-6, 0.2, true, {}, "Used when H=0."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "MEWMA Summary", OutputKind::Table, true, {}},
            {"plot", "MEWMA Chart", OutputKind::Plot, true, {}},
            {"violations", "Out-of-Control Signals", OutputKind::Table, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto mat_res = extract_numeric_matrix(db, req, "Variables", 2, 5);
        if (!mat_res) return mat_res.error();
        const auto& M = mat_res->matrix;
        const Eigen::Index m = M.rows();
        const Eigen::Index p = M.cols();
        if (m <= p + 1) return st::core::make_error(ErrorCode::InsufficientData, "Need more rows than variables + 1.");

        const Eigen::RowVectorXd mean = M.colwise().mean();
        auto inv = invert_covariance(st::math::covariance_matrix(M), mat_res->col_names);
        if (!inv) return inv.error();
        const Eigen::MatrixXd& S_inv = *inv;

        OptionReader opt(req);
        const double r = opt.number("Lambda", 0.2, 0.05, 1.0);
        const double alpha = opt.number("Alpha", 0.005, 1e-6, 0.2);
        double h = opt.number("H", 0.0, 0.0, 1e6);
        if (opt.failed()) return opt.error();
        if (h <= 0.0) h = st::math::chi2_quantile(1.0 - alpha, static_cast<double>(p));

        Eigen::VectorXd z = Eigen::VectorXd::Zero(p);
        std::vector<double> t2(static_cast<size_t>(m));
        std::vector<double> idx(static_cast<size_t>(m));
        std::vector<std::string> labels;
        RunsAnalysis runs;
        for (Eigen::Index i = 0; i < m; ++i) {
            const Eigen::VectorXd x_centered = (M.row(i) - mean).transpose();
            z = r * x_centered + (1.0 - r) * z;
            const double c_i = (r / (2.0 - r)) * (1.0 - std::pow(1.0 - r, 2.0 * static_cast<double>(i + 1)));
            const double stat = std::max(0.0, (1.0 / c_i) * z.dot(S_inv * z));
            const size_t si = static_cast<size_t>(i);
            t2[si] = stat;
            idx[si] = static_cast<double>(mat_res->row_indices[si] + 1);
            labels.push_back(std::to_string(mat_res->row_indices[si] + 1));
            if (stat > h) runs.add(si, 1, "upper", "MEWMA T^2 exceeded h = " + fmt_num(h));
        }

        ProcedureOutput out;
        out.procedure_id = "MEWMA";
        out.title = "Multivariate EWMA Control Chart";
        out.scalars["h"] = h;
        out.scalars["lambda"] = r;
        out.scalars["final_t2"] = t2.back();
        out.scalars["ooc_count"] = static_cast<double>(runs.ooc_indices.size());
        out.alert_status = alert_status_from_runs(runs);
        out.analysis_summary = "MEWMA chart (p=" + std::to_string(p) + ", lambda=" + fmt_num(r) +
                               "): h=" + fmt_num(h) + ", OOC=" + std::to_string(runs.ooc_indices.size()) + ".";

        out.tables.push_back(make_kv_table("summary", "MEWMA Summary", {
            {"Variables (p)", static_cast<int64_t>(p)},
            {"Observations (m)", static_cast<int64_t>(m)},
            {"Lambda", r},
            {"UCL (h)", h},
            {"Final T^2", t2.back()},
            {"OOC Points", static_cast<int64_t>(runs.ooc_indices.size())}
        }, out.analysis_summary));
        out.plots.push_back(make_control_chart_plot("plot", "MEWMA Chart", "Observation", "MEWMA T^2",
                                                    idx, t2, std::vector<double>(static_cast<size_t>(m), 0.0),
                                                    static_cast<double>(p), std::vector<double>(static_cast<size_t>(m), h),
                                                    runs.ooc_indices, "MEWMA"));
        out.tables.push_back(make_violations_table("violations", "MEWMA Signals", t2, runs, labels));
        return out;
    }
};

// =============================================================================
// 10. CTRLDESIGN — Control Chart Design (OC Curve & ARL Calculator)
// =============================================================================
class CtrlDesignProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "CTRLDESIGN", "Control Chart Design (ARL / OC)",
            "SPC/Control Charts/Design/Control Chart Design", "SPC",
            "Computes Operating Characteristic (OC) curve, power, and Average Run Length (ARL) for Shewhart X-bar charts.",
            "Control Chart Design.md",
            {"spc", "design", "arl", "oc curve", "power"},
            {"ARL", "OC_CURVE"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override { return {}; }

    std::vector<OptionSpec> options() const override {
        return {
            {"SubgroupSize", "Subgroup Size (n)", OptionKind::Int, 5, 1.0, 100000.0, true, {}, "Samples per subgroup."},
            {"SigmaMultiplier", "Limit Multiplier (k)", OptionKind::Double, 3.0, 1.0, 6.0, true, {}, "Control limit width in sigma units."},
            {"TargetShift", "Target Shift (in sigma)", OptionKind::Double, 1.0, 0.01, 10.0, true, {},
             "Mean shift, |target mean - process mean| / sigma, that the chart should detect."},
            {"DesiredARL", "Desired ARL at Target Shift (optional)", OptionKind::String, "", 0.0, 0.0, false, {},
             "If given, the smallest subgroup size reaching this average run length is found; SubgroupSize is ignored."},
            {"MaxShift", "Max Shift (delta in sigma)", OptionKind::Double, 3.0, 0.5, 6.0, true, {}, "Upper shift for OC/ARL table."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Design Summary", OutputKind::Table, true, {}},
            {"arl_table", "Shift / Power / ARL Table", OutputKind::Table, true, {}},
            {"oc_plot", "Operating Characteristic (OC) Curve", OutputKind::Plot, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook&, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        OptionReader opt(req);
        int n = opt.integer("SubgroupSize", 5, 1, 100000);
        const double k = opt.number("SigmaMultiplier", 3.0, 1.0, 6.0);
        const double max_shift = opt.number("MaxShift", 3.0, 0.5, 6.0);
        const double target_shift = opt.number("TargetShift", 1.0, 0.01, 10.0);
        const auto desired_arl = opt.optional("DesiredARL");
        if (desired_arl && *desired_arl <= 1.0) opt.fail("DesiredARL must be greater than 1.");
        if (opt.failed()) return opt.error();

        // Probability of a point beyond the limits when the mean moves by d sigma.
        const auto power_at = [&](double d, int size) {
            const double shift = d * std::sqrt(static_cast<double>(size));
            return st::math::normal_cdf(shift - k) + st::math::normal_cdf(-shift - k);
        };
        if (desired_arl) {
            // Smallest subgroup size whose ARL at the target shift does not exceed the request.
            constexpr int kMaxSize = 100000;
            const auto good = [&](int size) { return power_at(target_shift, size) * *desired_arl >= 1.0; };
            if (!good(kMaxSize)) {
                return st::core::make_error(ErrorCode::InvalidArgument,
                    "No subgroup size up to 100000 reaches the desired ARL at this shift.");
            }
            int lo = 0, hi = kMaxSize;
            while (hi - lo > 1) {
                const int mid = lo + (hi - lo) / 2;
                (good(mid) ? hi : lo) = mid;
            }
            n = hi;
        }
        const double alpha = 2.0 * st::math::normal_cdf(-k);
        const double arl0 = 1.0 / alpha;

        TableOutput tbl;
        tbl.key = "arl_table";
        tbl.title = "OC Curve & ARL by Process Shift";
        tbl.headers = {"Shift (delta * sigma)", "Beta (P accept)", "Power (1 - beta)", "ARL"};

        std::vector<double> xs, betas;
        constexpr int kSteps = 13;
        for (int i = 0; i < kSteps; ++i) {
            const double d = max_shift * static_cast<double>(i) / static_cast<double>(kSteps - 1);
            const double pwr = power_at(d, n);
            const double beta = 1.0 - pwr;
            const double arl = 1.0 / pwr;
            xs.push_back(d);
            betas.push_back(beta);
            tbl.rows.push_back({d, beta, pwr, arl});
        }
        const double power_1 = power_at(1.0, n);
        const double arl_1 = 1.0 / power_1;
        const double arl_target = 1.0 / power_at(target_shift, n);

        ProcedureOutput out;
        out.procedure_id = "CTRLDESIGN";
        out.title = "Control Chart Design (ARL / OC)";
        out.scalars["subgroup_size"] = static_cast<double>(n);
        out.scalars["arl_target"] = arl_target;
        out.scalars["alpha"] = alpha;
        out.scalars["arl0"] = arl0;
        out.scalars["arl_1sigma"] = arl_1;
        out.scalars["power_1sigma"] = power_1;
        out.alert_status = "ok";
        out.analysis_summary = "X-bar chart design (n=" + std::to_string(n) + ", k=" + fmt_num(k) +
                               "): alpha=" + fmt_num(alpha) + ", ARL0=" + fmt_num(arl0, 5) +
                               ", ARL(1 sigma)=" + fmt_num(arl_1, 4) + ".";

        out.tables.push_back(make_kv_table("summary", "Design Parameters", {
            {desired_arl ? "Required Subgroup Size (n)" : "Subgroup Size (n)", static_cast<int64_t>(n)},
            {"Sigma Multiplier (k)", k},
            {"False Alarm Rate (alpha)", alpha},
            {"In-Control ARL0", arl0},
            {"Target Shift (sigma units)", target_shift},
            {"ARL at Target Shift", arl_target},
            {"ARL at 1-sigma Shift", arl_1},
            {"Power at 1-sigma Shift", power_1}
        }, out.analysis_summary));
        out.tables.push_back(std::move(tbl));

        PlotSpec plot;
        plot.key = "oc_plot";
        plot.title = "X-Bar Operating Characteristic (OC) Curve";
        plot.kind = PlotKind::Line;
        plot.x_label = "Mean Shift (delta * sigma)";
        plot.y_label = "Probability of Not Detecting (beta)";
        plot.series.push_back({"Beta (n=" + std::to_string(n) + ")", PlotKind::Line, xs, betas, {}, {}, {}, {}, {}, {}, {}, "#2563EB", "solid", 2.0, 4.0, true, true});
        out.plots.push_back(std::move(plot));
        return out;
    }
};

// =============================================================================
// 11. ACCEPTCHART — Acceptance Control Chart
// =============================================================================
class AcceptChartProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "ACCEPTCHART", "Acceptance Control Chart",
            "SPC/Control Charts/Special/Acceptance Control Chart", "SPC",
            "Subgroup mean chart whose control limits follow from the specification limits and an acceptable fraction nonconforming.",
            "Acceptance Charts.md",
            {"spc", "acceptance", "control chart", "apl", "rpl"},
            {"ACCCHART"}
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
            {"SubgroupSize", "Subgroup Size", OptionKind::Int, 5, 2.0, 100000.0, true, {}, "Fixed subgroup size."},
            {"LSL", "Lower Spec Limit (LSL)", OptionKind::String, "", 0.0, 0.0, false, {}, "Enter at least one specification limit."},
            {"USL", "Upper Spec Limit (USL)", OptionKind::String, "", 0.0, 0.0, false, {}, "Enter at least one specification limit."},
            {"Method", "Position Limits By", OptionKind::Enum, "Sigma Multiple", 0.0, 0.0, false,
             {"Sigma Multiple", "Beta Risk"},
             "Sigma Multiple puts the limits k standard errors outside the extreme acceptable means; Beta Risk puts them "
             "inside, so that such a mean is missed with probability beta."},
            {"MaxFractionDefective", "Fraction Nonconforming", OptionKind::Double, 0.01, 1e-9, 0.4, true, {},
             "Fraction beyond a specification limit at the extreme acceptable process mean."},
            {"SigmaMultiplier", "Sigma Multiplier (k)", OptionKind::Double, 3.0, 1.0, 6.0, true, {}, "Used by Sigma Multiple."},
            {"Beta", "Beta Risk", OptionKind::Double, 0.05, 1e-6, 0.5, true, {}, "Used by Beta Risk."},
            {"TargetSigma", "Known Sigma (optional)", OptionKind::String, "", 0.0, 0.0, false, {},
             "Established process sigma; estimated from the subgroup ranges when blank."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Acceptance Chart Summary", OutputKind::Table, true, {}},
            {"plot", "Acceptance Control Chart", OutputKind::Plot, true, {}},
            {"violations", "Out-of-Control Signals", OutputKind::Table, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        OptionReader opt(req);
        const auto lsl = opt.optional("LSL");
        const auto usl = opt.optional("USL");
        const bool by_sigma = opt.choice("Method", "Sigma Multiple", {"Sigma Multiple", "Beta Risk"}) == "Sigma Multiple";
        const double fraction = opt.number("MaxFractionDefective", 0.01, 1e-9, 0.4);
        const double k_sig = opt.number("SigmaMultiplier", 3.0, 1.0, 6.0);
        const double beta = opt.number("Beta", 0.05, 1e-6, 0.5);
        const auto known_sigma = opt.optional_positive("TargetSigma");
        if (!lsl && !usl) opt.fail("Enter at least one specification limit (LSL or USL).");
        if (lsl && usl && *usl <= *lsl) opt.fail("USL must exceed LSL.");
        if (opt.failed()) return opt.error();
        auto sg_res = extract_subgroups(db, req, "Data", "Subgroup", 5);
        if (!sg_res) return sg_res.error();
        const auto& sgs = sg_res->groups;

        const size_t k = sgs.size();
        std::vector<double> means(k), idx(k);
        std::vector<double> lcl(k, std::numeric_limits<double>::quiet_NaN()), ucl = lcl;
        std::vector<std::string> labels(k);
        double sig_sum = 0.0, weighted = 0.0, total = 0.0;
        for (size_t i = 0; i < k; ++i) {
            const auto ss = st::math::compute_summary_stats(sgs[i].values);
            means[i] = ss.mean;
            idx[i] = static_cast<double>(i + 1);
            labels[i] = sgs[i].label;
            sig_sum += ss.range / const_d2(static_cast<int>(ss.count));
            weighted += ss.mean * static_cast<double>(ss.count);
            total += static_cast<double>(ss.count);
        }
        const double cl = weighted / total;
        const double sigma = known_sigma.value_or(sig_sum / static_cast<double>(k));
        if (!(sigma > 0.0)) {
            return st::core::make_error(ErrorCode::InsufficientData,
                "The values do not vary within subgroups, so sigma cannot be estimated. Enter a known sigma (TargetSigma).");
        }
        // Extreme process means that keep the fraction beyond each limit acceptable.
        const double z_p = -st::math::normal_quantile(fraction);
        const double offset = by_sigma ? k_sig : st::math::normal_quantile(beta);
        if (lsl && usl && *usl - z_p * sigma < *lsl + z_p * sigma) {
            return st::core::make_error(ErrorCode::InvalidArgument,
                "The process spread is too wide for these specification limits: with sigma = " + fmt_num(sigma) +
                " no process mean keeps the fraction nonconforming at " + fmt_num(fraction) + ".");
        }
        for (size_t i = 0; i < k; ++i) {
            const double margin = offset * sigma / std::sqrt(static_cast<double>(sgs[i].values.size()));
            if (usl) ucl[i] = *usl - z_p * sigma + margin;
            if (lsl) lcl[i] = *lsl + z_p * sigma - margin;
            if (lsl && usl && lcl[i] >= ucl[i]) {
                return st::core::make_error(ErrorCode::InvalidArgument,
                    "The control limits cross for subgroup " + labels[i] + ": the subgroup is too small for this beta risk.");
            }
        }
        const auto runs = check_limits_and_runs(means, cl, lcl, ucl, false);

        ProcedureOutput out;
        out.procedure_id = "ACCEPTCHART";
        out.title = "Acceptance Control Chart";
        out.warnings = sg_res->notes;
        out.scalars["cl"] = cl;
        out.scalars["sigma"] = sigma;
        out.scalars["ooc_count"] = static_cast<double>(runs.ooc_indices.size());
        out.alert_status = alert_status_from_runs(runs);
        std::vector<std::pair<std::string, CellValue>> kv = {
            {"Subgroups (k)", static_cast<int64_t>(k)},
            {"Method", std::string(by_sigma ? "Sigma Multiple" : "Beta Risk")},
            {"Process Mean (center line)", cl},
            {"Within Sigma", sigma}
        };
        std::string limits;
        if (usl) {
            out.scalars["apl_upper"] = *usl - z_p * sigma;
            out.scalars["ucl_first"] = ucl[0];
            kv.push_back({"USL", *usl});
            kv.push_back({"Largest Acceptable Mean", *usl - z_p * sigma});
            kv.push_back({"UCL (first subgroup)", ucl[0]});
            limits += "UCL=" + fmt_num(ucl[0]) + ", ";
        }
        if (lsl) {
            out.scalars["apl_lower"] = *lsl + z_p * sigma;
            out.scalars["lcl_first"] = lcl[0];
            kv.push_back({"LSL", *lsl});
            kv.push_back({"Smallest Acceptable Mean", *lsl + z_p * sigma});
            kv.push_back({"LCL (first subgroup)", lcl[0]});
            limits += "LCL=" + fmt_num(lcl[0]) + ", ";
        }
        kv.push_back({"OOC Subgroups", static_cast<int64_t>(runs.ooc_indices.size())});
        out.analysis_summary = "Acceptance control chart: " + limits + "OOC=" + std::to_string(runs.ooc_indices.size()) + ".";
        out.tables.push_back(make_kv_table("summary", "Acceptance Chart Summary", kv, out.analysis_summary));
        auto plot = make_control_chart_plot("plot", "Acceptance Control Chart", "Subgroup", "Sample Mean",
                                            idx, means, lcl, cl, ucl, runs.ooc_indices, "Mean");
        if (usl) plot.ref_lines.push_back({true, *usl, "USL = " + fmt_num(*usl), "#F59E0B", "dot"});
        if (lsl) plot.ref_lines.push_back({true, *lsl, "LSL = " + fmt_num(*lsl), "#F59E0B", "dot"});
        out.plots.push_back(std::move(plot));
        out.tables.push_back(make_violations_table("violations", "Acceptance Signals", means, runs, labels));
        return out;
    }
};

}  // namespace

void register_adv_charts(ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<EwmaChartProc>());
    registry.register_procedure(std::make_shared<MaChartProc>());
    registry.register_procedure(std::make_shared<CusumVMaskProc>());
    registry.register_procedure(std::make_shared<TabularCusumProc>());
    registry.register_procedure(std::make_shared<ArimaChartProc>());
    registry.register_procedure(std::make_shared<CuscoreChartProc>());
    registry.register_procedure(std::make_shared<RunChartProc>());
    registry.register_procedure(std::make_shared<TSquaredProc>());
    registry.register_procedure(std::make_shared<MewmaProc>());
    registry.register_procedure(std::make_shared<CtrlDesignProc>());
    registry.register_procedure(std::make_shared<AcceptChartProc>());
}

}  // namespace st::proc::spc
