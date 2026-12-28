#include "spc_common.hpp"

#include "st/math/goodness_of_fit.hpp"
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

// Helper: extract observations (or subgroup means if SubgroupSize > 1) and estimate sigma.
struct SeriesEstimate {
    std::vector<double> vals;
    std::vector<double> idx;
    std::vector<std::string> labels;
    std::vector<int> ns;
    double mu0{0.0};
    double sigma_x{1.0};  // stddev of each plotted value (sigma / sqrt(n))
};

Result<SeriesEstimate> extract_monitoring_series(
    const DataBook& db,
    const ProcedureRequest& req,
    const std::string& data_key = "Data") {
    auto col_res = require_column(db, req, data_key);
    if (!col_res) return col_res.error();
    const auto x = extract_numeric_column(**col_res, req);
    if (x.size() < 3) {
        return st::core::make_error(ErrorCode::InsufficientData, "Need at least 3 observations.");
    }
    SeriesEstimate se;
    se.vals = x;
    se.idx.resize(x.size());
    se.labels.resize(x.size());
    se.ns.assign(x.size(), 1);
    for (size_t i = 0; i < x.size(); ++i) {
        se.idx[i] = static_cast<double>(i + 1);
        se.labels[i] = std::to_string(i + 1);
    }
    const auto ss = st::math::compute_summary_stats(x);
    se.mu0 = opt_double_if_present(req, "TargetMean").value_or(ss.mean);
    const auto ksig = opt_double_if_present(req, "TargetSigma");
    if (ksig && *ksig > 0.0) {
        se.sigma_x = *ksig;
    } else {
        double mr_sum = 0.0;
        for (size_t i = 1; i < x.size(); ++i) mr_sum += std::abs(x[i] - x[i - 1]);
        const double mr_sig = (mr_sum / static_cast<double>(x.size() - 1)) / const_d2(2);
        se.sigma_x = (mr_sig > 0.0) ? mr_sig : ss.stddev;
    }
    if (se.sigma_x <= 0.0) se.sigma_x = 1.0;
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
        auto se_res = extract_monitoring_series(db, req);
        if (!se_res) return se_res.error();
        const auto se = std::move(*se_res);
        const size_t n = se.vals.size();
        const double lam = std::clamp(req.option_double("Lambda", 0.2), 0.01, 1.0);
        const double L = std::max(1.0, req.option_double("L", 3.0));
        const bool exact = req.option_bool("ExactLimits", true);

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
        out.tables.push_back(make_violations_table("violations", "EWMA Signals", z, runs));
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
        auto se_res = extract_monitoring_series(db, req);
        if (!se_res) return se_res.error();
        const auto se = std::move(*se_res);
        const size_t n = se.vals.size();
        const size_t w = static_cast<size_t>(std::clamp(req.option_int("Span", 5), 2, 50));
        const double k_sig = std::max(1.0, req.option_double("SigmaMultiplier", 3.0));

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
        out.tables.push_back(make_violations_table("violations", "MA Signals", ma, runs));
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
        auto se_res = extract_monitoring_series(db, req);
        if (!se_res) return se_res.error();
        const auto se = std::move(*se_res);
        const size_t n = se.vals.size();
        const double h = std::max(0.5, req.option_double("H", 5.0));
        const double k_ref = std::max(0.05, req.option_double("K", 0.5));
        const double lead_d = h / k_ref;
        const double slope = k_ref * se.sigma_x;
        const double half_h = h * se.sigma_x;

        std::vector<double> cum(n);
        double acc = 0.0;
        for (size_t i = 0; i < n; ++i) {
            acc += (se.vals[i] - se.mu0);
            cum[i] = acc;
        }

        // Check V-mask placed at final point (and sequentially at each i)
        RunsAnalysis runs;
        for (size_t i = 1; i < n; ++i) {
            bool ooc_hi = false, ooc_lo = false;
            for (size_t j = 0; j < i; ++j) {
                const double dist = static_cast<double>(i - j);
                const double arm = half_h + slope * dist;
                if (cum[i] - cum[j] > arm) ooc_hi = true;
                if (cum[j] - cum[i] > arm) ooc_lo = true;
            }
            if (ooc_hi) {
                runs.violations.push_back({i, 1, "upper", "V-mask lower arm crossed (upward shift)"});
                runs.ooc_indices.push_back(i);
                ++runs.rule1_count;
            } else if (ooc_lo) {
                runs.violations.push_back({i, 1, "lower", "V-mask upper arm crossed (downward shift)"});
                runs.ooc_indices.push_back(i);
                ++runs.rule1_count;
            }
        }

        // Draw V-mask arms anchored at the last point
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
        plot.series.push_back({"V-Mask Upper", PlotKind::Line, {1.0, x_end + lead_d}, {c_end + half_h + slope * (x_end - 1.0), c_end}, {}, {}, {}, {}, {}, {}, {}, "#DC2626", "dash", 1.5, 0.0, false, true});
        plot.series.push_back({"V-Mask Lower", PlotKind::Line, {1.0, x_end + lead_d}, {c_end - half_h - slope * (x_end - 1.0), c_end}, {}, {}, {}, {}, {}, {}, {}, "#DC2626", "dash", 1.5, 0.0, false, true});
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
        out.tables.push_back(make_violations_table("violations", "V-Mask Signals", cum, runs));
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
        auto se_res = extract_monitoring_series(db, req);
        if (!se_res) return se_res.error();
        const auto se = std::move(*se_res);
        const size_t n = se.vals.size();
        const double h = std::max(0.5, req.option_double("H", 5.0));
        const double k_ref = std::max(0.05, req.option_double("K", 0.5));
        const double fir = std::clamp(req.option_double("Headstart", 0.0), 0.0, 1.0);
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
                runs.violations.push_back({i, 1, "upper", "C+ exceeded H = " + fmt_num(H)});
                runs.ooc_indices.push_back(i);
                ++runs.rule1_count;
            }
            if (c_minus > H) {
                status = (status == "OK") ? "Low (OOC)" : "Both (OOC)";
                runs.violations.push_back({i, 1, "lower", "C- exceeded H = " + fmt_num(H)});
                if (runs.ooc_indices.empty() || runs.ooc_indices.back() != i) runs.ooc_indices.push_back(i);
                ++runs.rule1_count;
            }
            tbl.rows.push_back({static_cast<int64_t>(i + 1), se.vals[i], cp[i], cm[i], status});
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
        out.tables.push_back(make_violations_table("violations", "CUSUM Signals", se.vals, runs));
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
            {"SigmaMultiplier", "Sigma Multiplier (k)", OptionKind::Double, 3.0, 1.0, 6.0, true, {}, "Control limit multiplier."}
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
        auto raw = extract_numeric_column(**col_res, req);
        const int d = std::clamp(req.option_int("DiffOrder", 0), 0, 2);
        const int p = std::clamp(req.option_int("OrderP", 1), 1, 10);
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
        const double k_sig = std::max(1.0, req.option_double("SigmaMultiplier", 3.0));
        const double sigma_e = std::sqrt(std::max(1e-12, ar->sigma2));
        const std::vector<double> lcl(resid.size(), -k_sig * sigma_e);
        const std::vector<double> ucl(resid.size(), k_sig * sigma_e);
        const auto runs = check_runs_rules(resid, 0.0, sigma_e, k_sig, true);

        ProcedureOutput out;
        out.procedure_id = "ARIMACHART";
        out.title = "ARIMA Control Chart";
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
// 6. CUSCORECHART — Box-Ramirez Cuscore Chart for specific fault signatures
// =============================================================================
class CuscoreChartProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "CUSCORECHART", "Cuscore Control Chart",
            "SPC/Control Charts/Special/Cuscore Chart", "SPC",
            "Box-Ramirez Cuscore statistic Q_t = sum((e_i - delta*d_i/2) * d_i) for detecting step, drift, or sine faults.",
            "Cuscore Charts.md",
            {"spc", "cuscore", "box-ramirez", "fault detection"},
            {"CUSCORE"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {{"Data", "Observations", InputKind::NumericColumn, true, "Time-ordered observations or residuals.", ""}};
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"FaultType", "Fault Signature", OptionKind::Enum, "Step", 0.0, 0.0, false,
             {"Step", "Drift", "Spike", "Sine"}, "Type of fault signature d_t to detect."},
            {"Delta", "Fault Magnitude (delta in sigma)", OptionKind::Double, 1.0, 0.1, 10.0, true, {}, "Expected shift magnitude."},
            {"Period", "Sine Period (samples)", OptionKind::Double, 12.0, 2.0, 200.0, true, {}, "Used when FaultType = Sine."},
            {"TargetMean", "Target Mean (optional)", OptionKind::String, "", 0.0, 0.0, false, {}, "Optional baseline mean."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Cuscore Summary", OutputKind::Table, true, {}},
            {"plot", "Cuscore Chart", OutputKind::Plot, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto se_res = extract_monitoring_series(db, req);
        if (!se_res) return se_res.error();
        const auto se = std::move(*se_res);
        const size_t n = se.vals.size();
        const std::string ftype = req.option_str("FaultType", "Step");
        const double delta = std::max(0.1, req.option_double("Delta", 1.0)) * se.sigma_x;
        const double period = std::max(2.0, req.option_double("Period", 12.0));
        constexpr double kTwoPi = 6.28318530717958647692;

        std::vector<double> q(n);
        double acc = 0.0;
        double max_q = 0.0;
        for (size_t i = 0; i < n; ++i) {
            double d_i = 1.0;
            if (ftype == "Drift") d_i = static_cast<double>(i + 1) / static_cast<double>(n);
            else if (ftype == "Spike") d_i = (i % 2 == 0) ? 1.0 : -1.0;
            else if (ftype == "Sine") d_i = std::sin(kTwoPi * static_cast<double>(i) / period);
            const double e_i = se.vals[i] - se.mu0;
            acc += (e_i - 0.5 * delta * d_i) * d_i;
            q[i] = acc;
            if (q[i] > max_q) max_q = q[i];
        }
        const double h_limit = 5.0 * se.sigma_x;
        const auto runs = check_limits_and_runs(q, 0.0, std::vector<double>(n, -h_limit),
                                                std::vector<double>(n, h_limit), false);

        ProcedureOutput out;
        out.procedure_id = "CUSCORECHART";
        out.title = "Cuscore Control Chart";
        out.scalars["final_cuscore"] = q.back();
        out.scalars["max_cuscore"] = max_q;
        out.scalars["limit"] = h_limit;
        out.alert_status = alert_status_from_runs(runs);
        out.analysis_summary = "Cuscore chart (" + ftype + " signature): final Q=" + fmt_num(q.back()) +
                               ", max Q=" + fmt_num(max_q) + ".";

        out.tables.push_back(make_kv_table("summary", "Cuscore Summary", {
            {"Observations (n)", static_cast<int64_t>(n)},
            {"Fault Signature", ftype},
            {"Baseline Mean", se.mu0},
            {"Delta", delta},
            {"Final Q_n", q.back()},
            {"Maximum Q", max_q},
            {"Upper Reference Limit", h_limit}
        }, out.analysis_summary));
        out.plots.push_back(make_control_chart_plot("plot", "Cuscore Chart (" + ftype + ")", "Observation", "Cuscore Q",
                                                    se.idx, q, std::vector<double>(n, -h_limit), 0.0,
                                                    std::vector<double>(n, h_limit), runs.ooc_indices, "Q_t"));
        return out;
    }
};

// =============================================================================
// 7. RUNCHART — Nonparametric Run Chart with Wald-Wolfowitz Runs Test
// =============================================================================
class RunChartProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "RUNCHART", "Run Chart",
            "SPC/Control Charts/Nonparametric/Run Chart", "SPC",
            "Plots observations over time around the median with Wald-Wolfowitz clustering/mixture runs test.",
            "Run Chart.md",
            {"spc", "run chart", "nonparametric", "runs test"},
            {"RUN"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {{"Data", "Observations", InputKind::NumericColumn, true, "Time-ordered observations.", ""}};
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Runs Test Summary", OutputKind::Table, true, {}},
            {"plot", "Run Chart", OutputKind::Plot, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto col_res = require_column(db, req, "Data");
        if (!col_res) return col_res.error();
        const auto x = extract_numeric_column(**col_res, req);
        if (x.size() < 4) return st::core::make_error(ErrorCode::InsufficientData, "Need at least 4 observations.");
        const auto ss = st::math::compute_summary_stats(x);
        const auto rt = st::math::runs_test_above_below_median(x);

        std::vector<double> idx(x.size());
        for (size_t i = 0; i < x.size(); ++i) idx[i] = static_cast<double>(i + 1);

        ProcedureOutput out;
        out.procedure_id = "RUNCHART";
        out.title = "Run Chart";
        out.scalars["median"] = ss.median;
        out.scalars["runs"] = static_cast<double>(rt.runs);
        out.scalars["expected_runs"] = rt.expected_runs;
        out.scalars["p_value"] = rt.p_value;
        out.alert_status = (rt.p_value < 0.05) ? "warning" : "ok";
        out.analysis_summary = "Run chart (n=" + std::to_string(x.size()) + "): median=" + fmt_num(ss.median) +
                               ", runs=" + std::to_string(rt.runs) + " vs expected " +
                               fmt_num(rt.expected_runs) + " (p=" + fmt_num(rt.p_value) + ").";

        out.tables.push_back(make_kv_table("summary", "Runs Test Summary", {
            {"Observations (n)", static_cast<int64_t>(x.size())},
            {"Median", ss.median},
            {"Values Above Median", static_cast<int64_t>(rt.n_above)},
            {"Values Below Median", static_cast<int64_t>(rt.n_below)},
            {"Observed Runs", static_cast<int64_t>(rt.runs)},
            {"Expected Runs", rt.expected_runs},
            {"Z-Statistic", rt.z_stat},
            {"p-value (two-sided)", rt.p_value}
        }, out.analysis_summary));

        PlotSpec plot;
        plot.key = "plot";
        plot.title = "Run Chart";
        plot.kind = PlotKind::ControlChart;
        plot.x_label = "Observation";
        plot.y_label = (*col_res)->name;
        plot.series.push_back({(*col_res)->name, PlotKind::Line, idx, x, {}, {}, {}, {}, {}, {}, {}, "#2563EB", "solid", 2.0, 5.0, true, true});
        plot.ref_lines.push_back({true, ss.median, "Median = " + fmt_num(ss.median), "#16A34A", "solid"});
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
        return {{"Variables", "Process Variables", InputKind::NumericColumnList, true, "Two or more correlated numeric columns.", ""}};
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"Alpha", "False Alarm Rate (alpha)", OptionKind::Double, 0.0027, 0.0001, 0.2, true, {}, "Overall Type I error probability."},
            {"Phase", "Control Phase", OptionKind::Enum, "Phase I", 0.0, 0.0, false, {"Phase I", "Phase II"},
             "Phase I uses Beta distribution limits; Phase II uses F distribution limits."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "T-Squared Summary", OutputKind::Table, true, {}},
            {"plot", "Hotelling T-Squared Chart", OutputKind::Plot, true, {}},
            {"violations", "Out-of-Control Signals", OutputKind::Table, true, {}},
            {"table", "T-Squared Values", OutputKind::Table, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto mat_res = extract_numeric_matrix(db, req, "Variables", 2, 5);
        if (!mat_res) return mat_res.error();
        const auto& M = mat_res->matrix;
        const Eigen::Index m = M.rows();
        const Eigen::Index p = M.cols();
        if (m <= p + 1) {
            return st::core::make_error(ErrorCode::InsufficientData, "Need more rows than variables + 1.");
        }

        const Eigen::RowVectorXd mean = M.colwise().mean();
        const Eigen::MatrixXd S = st::math::covariance_matrix(M);
        Eigen::FullPivLU<Eigen::MatrixXd> lu(S);
        if (!lu.isInvertible()) {
            return st::core::make_error(ErrorCode::SingularMatrix, "Covariance matrix is singular.");
        }
        const Eigen::MatrixXd S_inv = lu.inverse();

        const double alpha = std::clamp(req.option_double("Alpha", 0.0027), 1e-6, 0.2);
        const bool phase1 = (req.option_str("Phase", "Phase I") != "Phase II");
        const double dm = static_cast<double>(m);
        const double dp = static_cast<double>(p);

        double ucl = 0.0;
        if (phase1) {
            // Exact Phase I limit for individual observations: ((m-1)^2 / m) * Beta_{1-alpha}(p/2, (m-p-1)/2)
            ucl = ((dm - 1.0) * (dm - 1.0) / dm) *
                  st::math::beta_quantile(1.0 - alpha, dp * 0.5, (dm - dp - 1.0) * 0.5);
        } else {
            // Phase II limit: (p*(m+1)*(m-1) / (m*(m-p))) * F_{1-alpha}(p, m-p)
            ucl = (dp * (dm + 1.0) * (dm - 1.0) / (dm * (dm - dp))) *
                  st::math::f_quantile(1.0 - alpha, dp, dm - dp);
        }

        std::vector<double> t2(static_cast<size_t>(m));
        std::vector<double> idx(static_cast<size_t>(m));
        std::vector<std::string> labels(static_cast<size_t>(m));
        std::vector<int> ones(static_cast<size_t>(m), 1);
        double t2_sum = 0.0;
        RunsAnalysis runs;
        for (Eigen::Index i = 0; i < m; ++i) {
            const Eigen::VectorXd diff = (M.row(i) - mean).transpose();
            const double val = std::max(0.0, diff.dot(S_inv * diff));
            const size_t si = static_cast<size_t>(i);
            t2[si] = val;
            idx[si] = static_cast<double>(i + 1);
            labels[si] = std::to_string(i + 1);
            t2_sum += val;
            if (val > ucl) {
                runs.violations.push_back({si, 1, "upper", "T^2 exceeded UCL = " + fmt_num(ucl)});
                runs.ooc_indices.push_back(si);
                ++runs.rule1_count;
            }
        }
        const double t2_mean = t2_sum / dm;

        ProcedureOutput out;
        out.procedure_id = "TSQUARED";
        out.title = "Multivariate T-Squared Control Chart";
        out.scalars["ucl"] = ucl;
        out.scalars["t2_mean"] = t2_mean;
        out.scalars["t2_max"] = *std::max_element(t2.begin(), t2.end());
        out.scalars["p"] = dp;
        out.scalars["n"] = dm;
        out.scalars["ooc_count"] = static_cast<double>(runs.ooc_indices.size());
        out.alert_status = alert_status_from_runs(runs);
        out.analysis_summary = "Hotelling T^2 chart (" + std::to_string(p) + " variables, n=" +
                               std::to_string(m) + "): UCL=" + fmt_num(ucl) +
                               ", OOC=" + std::to_string(runs.ooc_indices.size()) + ".";

        out.tables.push_back(make_kv_table("summary", "Hotelling T^2 Summary", {
            {"Variables (p)", static_cast<int64_t>(p)},
            {"Observations (m)", static_cast<int64_t>(m)},
            {"Phase", phase1 ? std::string("Phase I (Beta)") : std::string("Phase II (F)")},
            {"Alpha", alpha},
            {"UCL", ucl},
            {"Mean T^2", t2_mean},
            {"Max T^2", out.scalars["t2_max"]},
            {"OOC Observations", static_cast<int64_t>(runs.ooc_indices.size())}
        }, out.analysis_summary));
        out.plots.push_back(make_control_chart_plot("plot", "Hotelling T^2 Control Chart", "Observation", "T^2",
                                                    idx, t2, std::vector<double>(static_cast<size_t>(m), 0.0),
                                                    dp, std::vector<double>(static_cast<size_t>(m), ucl),
                                                    runs.ooc_indices, "T^2"));
        out.tables.push_back(make_violations_table("violations", "T^2 Signals", t2, runs));
        out.tables.push_back(make_chart_points_table("table", "T^2 Values", "T^2", labels, ones, t2,
                                                     std::vector<double>(static_cast<size_t>(m), 0.0), dp,
                                                     std::vector<double>(static_cast<size_t>(m), ucl), runs));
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
            {"H", "UCL Threshold (h)", OptionKind::Double, 0.0, 0.0, 100.0, true, {}, "Upper control limit h (0 = auto chi2 approximation)."},
            {"Alpha", "False Alarm Rate (alpha)", OptionKind::Double, 0.005, 0.0001, 0.2, true, {}, "Used when H=0."}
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
        const Eigen::MatrixXd S = st::math::covariance_matrix(M);
        Eigen::FullPivLU<Eigen::MatrixXd> lu(S);
        if (!lu.isInvertible()) return st::core::make_error(ErrorCode::SingularMatrix, "Covariance matrix is singular.");
        const Eigen::MatrixXd S_inv = lu.inverse();

        const double r = std::clamp(req.option_double("Lambda", 0.2), 0.05, 1.0);
        const double alpha = std::clamp(req.option_double("Alpha", 0.005), 1e-6, 0.2);
        double h = req.option_double("H", 0.0);
        if (h <= 0.0) h = st::math::chi2_quantile(1.0 - alpha, static_cast<double>(p));

        Eigen::VectorXd z = Eigen::VectorXd::Zero(p);
        std::vector<double> t2(static_cast<size_t>(m));
        std::vector<double> idx(static_cast<size_t>(m));
        RunsAnalysis runs;
        for (Eigen::Index i = 0; i < m; ++i) {
            const Eigen::VectorXd x_centered = (M.row(i) - mean).transpose();
            z = r * x_centered + (1.0 - r) * z;
            const double c_i = (r / (2.0 - r)) * (1.0 - std::pow(1.0 - r, 2.0 * static_cast<double>(i + 1)));
            const double stat = std::max(0.0, (1.0 / c_i) * z.dot(S_inv * z));
            const size_t si = static_cast<size_t>(i);
            t2[si] = stat;
            idx[si] = static_cast<double>(i + 1);
            if (stat > h) {
                runs.violations.push_back({si, 1, "upper", "MEWMA T^2 exceeded h = " + fmt_num(h)});
                runs.ooc_indices.push_back(si);
                ++runs.rule1_count;
            }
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
        out.tables.push_back(make_violations_table("violations", "MEWMA Signals", t2, runs));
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
            {"SubgroupSize", "Subgroup Size (n)", OptionKind::Int, 5, 1.0, 500.0, true, {}, "Samples per subgroup."},
            {"SigmaMultiplier", "Limit Multiplier (k)", OptionKind::Double, 3.0, 1.0, 6.0, true, {}, "Control limit width in sigma units."},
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
        const int n = std::max(1, req.option_int("SubgroupSize", 5));
        const double k = std::max(1.0, req.option_double("SigmaMultiplier", 3.0));
        const double max_shift = std::max(0.5, req.option_double("MaxShift", 3.0));
        const double sqn = std::sqrt(static_cast<double>(n));

        const double alpha = 2.0 * (1.0 - st::math::normal_cdf(k));
        const double arl0 = (alpha > 0.0) ? 1.0 / alpha : 1e9;

        TableOutput tbl;
        tbl.key = "arl_table";
        tbl.title = "OC Curve & ARL by Process Shift";
        tbl.headers = {"Shift (delta * sigma)", "Beta (P accept)", "Power (1 - beta)", "ARL"};

        std::vector<double> xs, betas;
        constexpr int kSteps = 13;
        for (int i = 0; i < kSteps; ++i) {
            const double d = max_shift * static_cast<double>(i) / static_cast<double>(kSteps - 1);
            const double beta = st::math::normal_cdf(k - d * sqn) - st::math::normal_cdf(-k - d * sqn);
            const double pwr = std::max(0.0, 1.0 - beta);
            const double arl = (pwr > 1e-12) ? 1.0 / pwr : 1e9;
            xs.push_back(d);
            betas.push_back(beta);
            tbl.rows.push_back({d, beta, pwr, arl});
        }
        const double beta_1 = st::math::normal_cdf(k - 1.0 * sqn) - st::math::normal_cdf(-k - 1.0 * sqn);
        const double arl_1 = 1.0 / std::max(1e-12, 1.0 - beta_1);

        ProcedureOutput out;
        out.procedure_id = "CTRLDESIGN";
        out.title = "Control Chart Design (ARL / OC)";
        out.scalars["alpha"] = alpha;
        out.scalars["arl0"] = arl0;
        out.scalars["arl_1sigma"] = arl_1;
        out.scalars["power_1sigma"] = 1.0 - beta_1;
        out.alert_status = "ok";
        out.analysis_summary = "X-bar chart design (n=" + std::to_string(n) + ", k=" + fmt_num(k) +
                               "): alpha=" + fmt_num(alpha) + ", ARL0=" + fmt_num(arl0, 5) +
                               ", ARL(1 sigma)=" + fmt_num(arl_1, 4) + ".";

        out.tables.push_back(make_kv_table("summary", "Design Parameters", {
            {"Subgroup Size (n)", static_cast<int64_t>(n)},
            {"Sigma Multiplier (k)", k},
            {"False Alarm Rate (alpha)", alpha},
            {"In-Control ARL0", arl0},
            {"ARL at 1-sigma Shift", arl_1},
            {"Power at 1-sigma Shift", 1.0 - beta_1}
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
// 11. ACCEPTCHART — Acceptance Control Chart (Freund 1957)
// =============================================================================
class AcceptChartProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "ACCEPTCHART", "Acceptance Control Chart",
            "SPC/Control Charts/Special/Acceptance Control Chart", "SPC",
            "Freund acceptance control chart tying subgroup mean limits directly to specification limits and APL/RPL.",
            "Acceptance Control Chart.md",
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
            {"SubgroupSize", "Subgroup Size", OptionKind::Int, 5, 2.0, 200.0, true, {}, "Fixed subgroup size."},
            {"LSL", "Lower Spec Limit (LSL)", OptionKind::Double, -3.0, -1e9, 1e9, true, {}, "Lower specification limit."},
            {"USL", "Upper Spec Limit (USL)", OptionKind::Double, 3.0, -1e9, 1e9, true, {}, "Upper specification limit."},
            {"MaxFractionDefective", "Acceptable p (APL)", OptionKind::Double, 0.01, 1e-6, 0.4, true, {}, "Maximum acceptable fraction nonconforming."},
            {"Alpha", "Producer Risk (alpha)", OptionKind::Double, 0.05, 0.001, 0.4, true, {}, "One-sided producer risk alpha."}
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
        auto sg_res = extract_subgroups(db, req, "Data", "Subgroup", 5, false);
        if (!sg_res) return sg_res.error();
        const auto sgs = std::move(*sg_res);
        const double lsl = req.option_double("LSL", -3.0);
        const double usl = req.option_double("USL", 3.0);
        const double p_apl = std::clamp(req.option_double("MaxFractionDefective", 0.01), 1e-6, 0.4);
        const double alpha = std::clamp(req.option_double("Alpha", 0.05), 1e-4, 0.4);
        if (usl <= lsl) return st::core::make_error(ErrorCode::InvalidArgument, "USL must exceed LSL.");

        const size_t k = sgs.size();
        std::vector<double> means(k), idx(k), lcl(k), ucl(k);
        double sig_sum = 0.0;
        for (size_t i = 0; i < k; ++i) {
            const auto ss = st::math::compute_summary_stats(sgs[i].values);
            means[i] = ss.mean;
            idx[i] = static_cast<double>(i + 1);
            sig_sum += ss.range / const_d2(static_cast<int>(ss.count));
        }
        const double sigma = sig_sum / static_cast<double>(k);
        const double z_p = st::math::normal_quantile(1.0 - p_apl);
        const double z_a = st::math::normal_quantile(1.0 - alpha);
        const double apl_u = usl - z_p * sigma;
        const double apl_l = lsl + z_p * sigma;
        for (size_t i = 0; i < k; ++i) {
            const double sqn = std::sqrt(static_cast<double>(sgs[i].values.size()));
            ucl[i] = apl_u + z_a * sigma / sqn;
            lcl[i] = apl_l - z_a * sigma / sqn;
        }
        const double cl = 0.5 * (lsl + usl);
        const auto runs = check_limits_and_runs(means, cl, lcl, ucl, false);

        ProcedureOutput out;
        out.procedure_id = "ACCEPTCHART";
        out.title = "Acceptance Control Chart";
        out.scalars["apl_upper"] = apl_u;
        out.scalars["apl_lower"] = apl_l;
        out.scalars["ucl_first"] = ucl[0];
        out.scalars["lcl_first"] = lcl[0];
        out.scalars["sigma"] = sigma;
        out.alert_status = alert_status_from_runs(runs);
        out.analysis_summary = "Acceptance control chart: ACL=[" + fmt_num(lcl[0]) + ", " +
                               fmt_num(ucl[0]) + "], OOC=" + std::to_string(runs.ooc_indices.size()) + ".";

        out.tables.push_back(make_kv_table("summary", "Acceptance Chart Summary", {
            {"Subgroups (k)", static_cast<int64_t>(k)},
            {"LSL", lsl}, {"USL", usl},
            {"Within Sigma", sigma},
            {"APL Lower", apl_l}, {"APL Upper", apl_u},
            {"ACL Lower (first)", lcl[0]}, {"ACL Upper (first)", ucl[0]},
            {"OOC Subgroups", static_cast<int64_t>(runs.ooc_indices.size())}
        }, out.analysis_summary));
        out.plots.push_back(make_control_chart_plot("plot", "Acceptance Control Chart", "Subgroup", "Sample Mean",
                                                    idx, means, lcl, cl, ucl, runs.ooc_indices, "Mean"));
        out.tables.push_back(make_violations_table("violations", "Acceptance Signals", means, runs));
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
