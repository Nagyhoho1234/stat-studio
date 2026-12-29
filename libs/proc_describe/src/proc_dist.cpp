// =============================================================================
//  proc_dist.cpp — OUTLIERS, TOLERANCE, TOLERANCELIMS, DISTFIT
// =============================================================================

#include "describe_charts.hpp"
#include "describe_fitpanes.hpp"
#include "describe_gof.hpp"
#include "describe_gofpane.hpp"
#include "describe_helpers.hpp"
#include "describe_tolerance.hpp"

#include "st/engine/registry.hpp"
#include "st/math/descriptive.hpp"
#include "st/math/distributions.hpp"
#include "st/math/optimize.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

namespace st::proc {

using namespace st::engine;
using namespace st::proc::detail;

namespace {

// =============================================================================
//  10. OUTLIERS — Outlier Identification
// =============================================================================
class OutliersProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "OUTLIERS",
            "Outlier Identification",
            "Describe/Numeric Data/Outlier Identification",
            "Describe",
            "Detects unusual observations using Grubbs' test, Dixon's test (4 <= n <= 30), Tukey IQR fences (1.5/3.0), Z-scores, and modified Z-scores (MAD-based).",
            "Outlier Identification.md",
            {"outlier", "grubbs", "dixon", "iqr", "zscore", "mad"},
            {"OUTLIER", "GRUBBS", "DIXON"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Data", InputKind::NumericColumn, true, "Numeric column to inspect for outliers", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"alpha", "Significance level (alpha)", OptionKind::Double, 0.05, 0.001, 0.25, true, {}, "Alpha for Grubbs/Dixon tests"},
            {"z_threshold", "Z-score threshold", OptionKind::Double, 3.0, 1.5, 6.0, true, {}, "Threshold for standard Z-score flagging"},
            {"modz_threshold", "Modified Z threshold", OptionKind::Double, 3.5, 1.5, 6.0, true, {}, "Threshold for MAD-based modified Z-score"},
            {"confidence_level", "Confidence level (%)", OptionKind::Double, nullptr, 50.0, 99.99, true, {}, "For the mean; blank = system preference"},
            {"trimming", "Trimming (%)", OptionKind::Double, 15.0, 0.0, 45.0, true, {}, "Trimmed from each end for the trimmed mean and Winsorized statistics"},
            {"display_each_side", "Display on each side", OptionKind::Int, 5, 1.0, 1000.0, true, {}, "Number of the smallest and largest values listed"},
            {"normality_chi2", "Include chi-squared test", OptionKind::Bool, false, 0.0, 0.0, false, {}, "Tests for Normality"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"tests", "Outlier Hypothesis Tests (Grubbs, Dixon)", OutputKind::Table, true, {}},
            {"summary", "Fence Summary", OutputKind::Table, true, {}},
            {"flagged", "Flagged Observations", OutputKind::Table, true, {}},
            {"estimates", "Location and Scale Estimates", OutputKind::Table, true, {}},
            {"extremes", "Extreme Values", OutputKind::Table, true, {}},
            {"normality", "Tests for Normality", OutputKind::Table, true, {}},
            {"plot", "Outlier Detection Plot", OutputKind::Plot, true, {}},
            {"sigma_plot", "Outlier Plot with Sigma Limits", OutputKind::Plot, false, {}},
            {"boxplot", "Box-and-Whisker Plot", OutputKind::Plot, false, {}},
            {"normal_prob_plot", "Normal Probability Plot", OutputKind::Plot, false, {}}
        };
    }

    std::vector<SaveItemSpec> save_items() const override {
        return {
            {"is_outlier", "Outlier flag (0/1)", "OUTLIER_FLAG", "1 if flagged by IQR or Modified Z-score"},
            {"mod_z", "Modified Z-score", "MOD_ZSCORE", "0.6745 * (x - median) / MAD"},
            {"winsorized", "Winsorized data", "WINSORIZED", "Data after replacing the trimmed values by the most extreme values kept"},
            {"select_flags", "Select flags", "SELECT", "0 for excluded rows, 1 for all others"},
            {"studentized", "Studentized values (no deletion)", "STUDENTIZED", "(x - mean) / SD"},
            {"studentized_deleted", "Studentized values (with deletion)", "STUDENTDEL", "Mean and SD computed without the value itself"}
        };
    }

    st::core::Result<ProcedureOutput> run(const st::model::DataBook& databook,
                                          const ProcedureRequest& request,
                                          st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const auto data_res = extract_numeric_column(databook, request, request.input_str("Data"));
        if (!data_res) return data_res.error();
        const auto& col = *data_res;
        if (col.values.size() < 3) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "Outlier identification requires at least 3 observations");
        }

        const double alpha = request.option_double("alpha", 0.05);
        const double z_thr = request.option_double("z_threshold", 3.0);
        const double mz_thr = request.option_double("modz_threshold", 3.5);
        if (!(alpha > 0.0 && alpha < 1.0)) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "alpha must be between 0 and 1");
        }
        const auto stats = describe_stats(col.values);

        const double inner_lo = stats.q1 - 1.5 * stats.iqr;
        const double inner_hi = stats.q3 + 1.5 * stats.iqr;
        const double outer_lo = stats.q1 - 3.0 * stats.iqr;
        const double outer_hi = stats.q3 + 3.0 * stats.iqr;

        const auto grubbs = compute_grubbs_test(col.values, alpha);
        const auto dixon = compute_dixon_tests(col.values);

        ProcedureOutput out;
        out.procedure_id = "OUTLIERS";
        out.title = "Outlier Identification - " + col.name;
        if (is_constant(col.values)) {
            out.warnings.push_back("All values are identical: outlier tests and Z-scores are not computable.");
        }

        if (request.output_enabled("tests")) {
            TableOutput t;
            t.key = "tests";
            t.title = "Single-Outlier Hypothesis Tests";
            t.headers = {"Test", "Extreme Value", "Row", "Statistic", "Crit. (alpha=" + fmt_num(alpha, 3) + ")", "P-Value"};
            if (grubbs.valid) {
                t.rows.push_back({
                    "Grubbs' Test (two-sided)",
                    grubbs.value,
                    static_cast<std::int64_t>(col.row_indices[grubbs.index] + 1),
                    grubbs.g_stat,
                    grubbs.g_crit,
                    grubbs.p_value
                });
                out.scalars["grubbs_g"] = grubbs.g_stat;
                out.scalars["grubbs_pvalue"] = grubbs.p_value;
                out.scalars["grubbs_value"] = grubbs.value;
            }
            if (!grubbs.valid) t.summary_text = "Not computable: all values are identical.";
            out.tables.push_back(std::move(t));

            if (!dixon.empty()) {
                TableOutput dt;
                dt.key = "dixon";
                dt.title = "Dixon's Test";
                dt.headers = {"Situation", "Statistic", "P-Value", "5% Test", "1% Test"};
                for (const auto& d : dixon) {
                    dt.rows.push_back({d.label, d.statistic, d.p_value,
                                       d.p_value < 0.05 ? "Significant" : "Not sig.",
                                       d.p_value < 0.01 ? "Significant" : "Not sig."});
                }
                dt.footnotes.push_back("P-values assume a normal distribution and are computed by numerical integration.");
                out.scalars["dixon_pvalue"] = dixon.back().p_value;
                out.scalars["dixon_statistic"] = dixon.back().statistic;
                out.tables.push_back(std::move(dt));
            }
        }

        if (request.output_enabled("summary")) {
            TableOutput t;
            t.key = "summary";
            t.title = "Robust Fences & Dispersion";
            t.headers = {"Measure", "Lower", "Upper"};
            t.rows = {
                {"Tukey Inner Fence (1.5 * IQR)", inner_lo, inner_hi},
                {"Tukey Outer Fence (3.0 * IQR)", outer_lo, outer_hi},
                {"Z-score bounds (±" + fmt_num(z_thr, 3) + " SD)", stats.mean - z_thr * stats.stddev, stats.mean + z_thr * stats.stddev}
            };
            t.footnotes.push_back("Mean = " + fmt_num(stats.mean) + ", SD = " + fmt_num(stats.stddev) +
                                  ", Median = " + fmt_num(stats.median) + ", MAD = " + fmt_num(stats.mad));
            out.tables.push_back(std::move(t));
        }

        TableOutput flagged;
        flagged.key = "flagged";
        flagged.title = "Flagged Unusual Observations";
        flagged.headers = {"Row", "Value", "Z-Score", "Modified Z", "IQR Flag", "Z Flag", "Mod-Z Flag"};

        const auto* orig_col = databook.resolve_column(col.name);
        const std::size_t total_rows = orig_col ? orig_col->size() : col.values.size();
        const double nan = std::numeric_limits<double>::quiet_NaN();
        std::vector<double> flag_col(total_rows, nan);
        std::vector<double> mz_col(total_rows, nan);

        std::size_t n_iqr = 0, n_z = 0, n_mz = 0;
        std::vector<double> normal_x, normal_y, out_x, out_y;
        for (std::size_t i = 0; i < col.values.size(); ++i) {
            const double v = col.values[i];
            const std::size_t ri = col.row_indices[i];
            const double z = (stats.stddev > 0.0) ? (v - stats.mean) / stats.stddev : nan;
            const double mz = (stats.mad > 0.0) ? 0.67448975 * (v - stats.median) / stats.mad : nan;
            const bool is_outer = (v < outer_lo || v > outer_hi);
            const bool is_inner = (v < inner_lo || v > inner_hi);
            const bool is_zf = (std::abs(z) > z_thr);
            const bool is_mzf = (std::abs(mz) > mz_thr);

            if (is_inner) ++n_iqr;
            if (is_zf) ++n_z;
            if (is_mzf) ++n_mz;

            const bool any = is_inner || is_zf || is_mzf;
            if (ri < total_rows) {
                flag_col[ri] = any ? 1.0 : 0.0;
                mz_col[ri] = mz;
            }
            if (any) {
                out_x.push_back(static_cast<double>(ri + 1));
                out_y.push_back(v);
                std::string iqr_lbl = is_outer ? "Extreme" : (is_inner ? "Mild" : "");
                flagged.rows.push_back({
                    static_cast<std::int64_t>(ri + 1), v, num_cell(z), num_cell(mz),
                    iqr_lbl, is_zf ? "Yes" : "", is_mzf ? "Yes" : ""
                });
            } else {
                normal_x.push_back(static_cast<double>(ri + 1));
                normal_y.push_back(v);
            }
        }

        out.scalars["iqr_outliers"] = static_cast<double>(n_iqr);
        out.scalars["z_outliers"] = static_cast<double>(n_z);
        out.scalars["modz_outliers"] = static_cast<double>(n_mz);
        out.scalars["total_flagged"] = static_cast<double>(flagged.rows.size());
        if (!flagged.rows.empty() || (grubbs.valid && grubbs.p_value < alpha)) {
            out.alert_status = "warning";
        }

        if (request.output_enabled("flagged")) {
            if (!(stats.mad > 0.0)) {
                flagged.footnotes.push_back("Modified Z-scores are not computable because the MAD is 0.");
            }
            if (flagged.rows.empty()) {
                flagged.summary_text = "No observations flagged by IQR fences, Z-score, or Modified Z-score.";
            }
            out.tables.push_back(std::move(flagged));
        }

        if (request.output_enabled("plot")) {
            PlotSpec p;
            p.key = "plot";
            p.title = "Outlier Detection Plot - " + col.name;
            p.kind = PlotKind::Scatter;
            p.x_label = "Row";
            p.y_label = col.name;
            PlotSeries s_ok;
            s_ok.name = "Normal";
            s_ok.kind = PlotKind::Scatter;
            s_ok.x = normal_x;
            s_ok.y = normal_y;
            s_ok.color = palette_color(0);
            p.series.push_back(std::move(s_ok));
            if (!out_x.empty()) {
                PlotSeries s_out;
                s_out.name = "Flagged";
                s_out.kind = PlotKind::Scatter;
                s_out.x = out_x;
                s_out.y = out_y;
                s_out.marker_size = 7.0;
                s_out.color = "#DC2626";
                p.series.push_back(std::move(s_out));
            }
            p.ref_lines.push_back({true, inner_hi, "Upper Fence", "#D97706", "dash"});
            p.ref_lines.push_back({true, inner_lo, "Lower Fence", "#D97706", "dash"});
            p.ref_lines.push_back({true, stats.median, "Median", "#16A34A", "dot"});
            out.plots.push_back(std::move(p));
        }

        add_robust_panes(out, request, col, total_rows, stats);
        out.saveable_columns.push_back({"is_outlier", st::model::Column::make_numeric("OUTLIER_" + col.name, std::move(flag_col))});
        out.saveable_columns.push_back({"mod_z", st::model::Column::make_numeric("MODZ_" + col.name, std::move(mz_col))});
        out.analysis_summary = std::to_string(out.scalars["total_flagged"] > 0 ? static_cast<std::size_t>(out.scalars["total_flagged"]) : 0) +
                               " observation(s) flagged" +
                               (grubbs.valid ? "; Grubbs G = " + fmt_num(grubbs.g_stat) + " (p = " + fmt_num(grubbs.p_value) + ")."
                                             : std::string("; Grubbs' test not computable."));
        return out;
    }

private:
    static void add_robust_panes(ProcedureOutput& out, const ProcedureRequest& request, const NumericColumnData& col, std::size_t total_rows,
                                 const st::math::SummaryStats& plain) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const auto& x = col.values;
        const std::size_t n = x.size();
        const double nd = static_cast<double>(n);
        const double fraction = std::clamp(request.option_double("trimming", 15.0), 0.0, 45.0) / 100.0;
        const auto stats = describe_stats(x, fraction, fraction);
        const auto sorted = st::math::clean_and_sort(x);
        const auto cut = static_cast<std::size_t>(std::floor(fraction * nd));
        const double keep = nd - 2.0 * static_cast<double>(cut);
        const double conf = normalize_conf_level(request.option_double("confidence_level", request.preferences.confidence_level));

        if (request.output_enabled("estimates")) {
            const std::string trim = fmt_num(100.0 * fraction, 4) + "% ", pct = fmt_num(100.0 * conf, 4) + "% confidence interval for the mean";
            const double h = st::math::t_quantile(0.5 + 0.5 * conf, nd - 1.0) * stats.std_error;
            const double hw = keep > 1.0 ? st::math::t_quantile(0.5 + 0.5 * conf, keep - 1.0) * stats.winsorized_sigma / std::sqrt(keep) : nan;
            const CellValue blank = std::monostate{};
            TableOutput t;
            t.key = "estimates";
            t.title = "Location and Scale Estimates for " + col.name;
            t.headers = {"Estimate", "Value", "Lower Limit", "Upper Limit"};
            t.rows = {{"Location: sample mean", stats.mean, blank, blank},
                      {"Location: sample median", stats.median, blank, blank},
                      {"Location: " + trim + "trimmed mean", stats.trimmed_mean, blank, blank},
                      {"Location: " + trim + "Winsorized mean", stats.winsorized_mean, blank, blank},
                      {"Scale: sample standard deviation", num_cell(stats.stddev), blank, blank},
                      {"Scale: MAD/0.6745", num_cell(stats.mad / 0.6745), blank, blank},
                      {"Scale: Sbi", num_cell(stats.sbi), blank, blank},
                      {"Scale: Winsorized sigma", num_cell(stats.winsorized_sigma), blank, blank},
                      {pct, stats.mean, num_cell(stats.mean - h), num_cell(stats.mean + h)},
                      {pct + " (Winsorized)", stats.winsorized_mean, num_cell(stats.winsorized_mean - hw), num_cell(stats.winsorized_mean + hw)}};
            out.tables.push_back(std::move(t));
        }

        std::vector<double> without(n, nan), with(n, nan), winsorized(n);
        for (std::size_t i = 0; i < n; ++i) {
            winsorized[i] = std::clamp(x[i], sorted[cut], sorted[n - 1 - cut]);
            if (!(plain.stddev > 0.0)) continue;
            const double d = x[i] - plain.mean;
            without[i] = d / plain.stddev;
            // Mean and sum of squares after deleting value i.
            const double ss = (nd - 1.0) * plain.variance - d * d * nd / (nd - 1.0);
            if (ss > 1e-12 * (nd - 1.0) * plain.variance) with[i] = d * nd / (nd - 1.0) / std::sqrt(ss / (nd - 2.0));
        }
        if (request.output_enabled("extremes")) {
            std::vector<std::size_t> order(n);
            std::iota(order.begin(), order.end(), std::size_t{0});
            std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return x[a] < x[b]; });
            const auto side = static_cast<std::size_t>(std::clamp(request.option_int("display_each_side", 5), 1, 1000));
            TableOutput t;
            t.key = "extremes";
            t.title = "Sorted Values";
            t.headers = {"Row", "Value", "Studentized Without Deletion", "Studentized With Deletion", "Modified MAD Z-Score"};
            for (std::size_t j = 0; j < n; ++j) {
                if (j >= side && j + side < n) {
                    if (j == side) t.rows.push_back({"...", std::monostate{}, std::monostate{}, std::monostate{}, std::monostate{}});
                    continue;
                }
                const std::size_t i = order[j];
                t.rows.push_back({static_cast<std::int64_t>(col.row_indices[i] + 1), x[i], num_cell(without[i]), num_cell(with[i]),
                                  num_cell(plain.mad > 0.0 ? 0.6745 * (x[i] - plain.median) / plain.mad : nan)});
            }
            t.footnotes.push_back("With deletion: the mean and standard deviation are computed without the value itself. Blank: not computable, "
                                  "because the remaining values do not vary.");
            out.tables.push_back(std::move(t));
        }
        auto normality = normality_table(x, col.name, request.option_bool("normality_chi2", false), &out.scalars);
        if (request.output_enabled("normality")) out.tables.push_back(std::move(normality));

        if (request.output_enabled("sigma_plot", false)) {
            PlotSpec p;
            p.key = "sigma_plot";
            p.title = "Outlier Plot with Sigma Limits";
            p.kind = PlotKind::Scatter;
            p.x_label = "Row number";
            p.y_label = col.name;
            PlotSeries s;
            s.name = col.name;
            s.kind = PlotKind::Scatter;
            s.color = palette_color(0);
            for (std::size_t i = 0; i < n; ++i) {
                s.x.push_back(static_cast<double>(col.row_indices[i] + 1));
                s.y.push_back(x[i]);
            }
            s.row_indices = col.row_indices;
            p.series.push_back(std::move(s));
            for (int k = -4; k <= 4; ++k) {
                if (k != 0 && !(plain.stddev > 0.0)) continue;
                p.ref_lines.push_back({true, plain.mean + k * plain.stddev, k == 0 ? "Mean" : (k > 0 ? "+" : "") + std::to_string(k) + " sigma",
                                       k == 0 ? "#16A34A" : "#D97706", k == 0 ? "solid" : "dash"});
            }
            out.plots.push_back(std::move(p));
        }
        if (request.output_enabled("boxplot", false)) {
            PlotSpec p;
            p.key = "boxplot";
            p.title = "Box-and-Whisker Plot of " + col.name;
            p.kind = PlotKind::BoxWhisker;
            p.x_label = col.name;
            BoxSeries boxes(palette_color(0));
            boxes.add(col.name, plain, x, col.row_indices);
            boxes.append_to(p);
            out.plots.push_back(std::move(p));
        }
        if (request.output_enabled("normal_prob_plot", false)) {
            PlotSpec p;
            p.key = "normal_prob_plot";
            p.title = "Normal Probability Plot for " + col.name;
            p.kind = PlotKind::ProbabilityPlot;
            p.x_label = col.name;
            p.y_label = "Normal Score (Z)";
            PlotSeries s;
            s.name = "Data";
            s.kind = PlotKind::Scatter;
            s.color = palette_color(0);
            s.x = sorted;
            for (std::size_t i = 0; i < n; ++i) s.y.push_back(st::math::normal_quantile((static_cast<double>(i) + 0.625) / (nd + 0.25)));
            p.series.push_back(std::move(s));
            if (plain.iqr > 0.0) {  // line through the median with a slope from the quartiles
                const double sigma = plain.iqr / (2.0 * st::math::normal_quantile(0.75));
                p.series.push_back(curve("Fitted line", {sorted.front(), sorted.back()},
                                         {(sorted.front() - plain.median) / sigma, (sorted.back() - plain.median) / sigma}, "#DC2626", "dash"));
            }
            out.plots.push_back(std::move(p));
        }

        const auto save = [&](const char* key, const std::string& name, const std::vector<double>& v) {
            std::vector<double> full(total_rows, nan);
            for (std::size_t i = 0; i < n; ++i) {
                if (col.row_indices[i] < total_rows) full[col.row_indices[i]] = v[i];
            }
            out.saveable_columns.push_back({key, st::model::Column::make_numeric(name + col.name, std::move(full))});
        };
        save("winsorized", "WINSORIZED_", winsorized);
        save("studentized", "STUDENTIZED_", without);
        save("studentized_deleted", "STUDENTDEL_", with);
        std::vector<double> select(total_rows);
        for (std::size_t r = 0; r < total_rows; ++r) select[r] = request.is_row_excluded(r) ? 0.0 : 1.0;
        out.saveable_columns.push_back({"select_flags", st::model::Column::make_numeric("SELECT_" + col.name, std::move(select))});
    }
};

// =============================================================================
//  11. TOLERANCE — Nonparametric Tolerance Limits (Observations)
// =============================================================================
class ToleranceProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "TOLERANCE",
            "Statistical Tolerance Limits (Observations)",
            "Describe/Distribution Fitting/Tolerance Limits (Observations)",
            "Describe",
            "Tolerance limits of a sample: distribution-free, from order statistics, or for one of 12 distributions, with goodness-of-fit tests.",
            "Statistical Tolerance Limits (Observations).md",
            {"tolerance", "nonparametric", "order-statistics"},
            {"TOLERANCE_NONPARAM", "OBSTOLERANCE"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Data", InputKind::NumericColumn, true, "Numeric sample column", ""},
            {"Labels", "Point labels (optional)", InputKind::AnyColumn, false, "Labels of the points of the run chart", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        std::vector<OptionSpec> o = {
            {"confidence_level", "Confidence level (%)", OptionKind::Double, nullptr, 50.0, 99.99, true, {}, "Confidence level gamma; blank = system preference"},
            {"proportion", "Population proportion (%)", OptionKind::Double, 95.0, 50.0, 99.99, true, {}, "Minimum proportion P covered"},
            {"two_sided", "Two-sided interval", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Two-sided vs one-sided bounds"}
        };
        append(o, tolerance_options());
        append(o, histogram_options());
        return o;
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"limits", "Tolerance Limits", OutputKind::Table, true, {}},
            {"plot", "Observation Plot with Limits", OutputKind::Plot, true, {}},
            {"normality", "Tests for Normality", OutputKind::Table, false, {}},
            {"run_chart", "Run Chart", OutputKind::Plot, false, {}},
            {"qq_plot", "Quantile-Quantile Plot", OutputKind::Plot, true, {}},
            {"goodness_of_fit", "Goodness-of-Fit Tests", OutputKind::Table, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(const st::model::DataBook& databook,
                                          const ProcedureRequest& request,
                                          st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const auto data_res = extract_numeric_column(databook, request, request.input_str("Data"));
        if (!data_res) return data_res.error();
        const auto sorted = st::math::clean_and_sort(data_res->values);
        if (sorted.size() < 2) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "At least 2 observations required");
        }
        const double conf = normalize_conf_level(request.option_double("confidence_level", request.preferences.confidence_level));
        const double prop = normalize_conf_level(request.option_double("proportion", 95.0));
        const bool two_sided = request.option_bool("two_sided", true);
        if (to_lower_ascii(request.option_str("distribution", "Nonparametric")) != "nonparametric") return run_tolerance(databook, request, *data_res, job);

        const auto tol = compute_nonparam_tolerance(sorted, prop, conf, two_sided);

        ProcedureOutput out;
        out.procedure_id = "TOLERANCE";
        out.title = "Nonparametric Tolerance Limits - " + data_res->name;
        // One-sided: rank s for the upper bound and, by symmetry, rank n + 1 - s for the lower bound.
        const double lower_value = two_sided ? tol.lower_value : sorted[sorted.size() - tol.upper_rank];
        const std::size_t lower_rank = two_sided ? tol.lower_rank : sorted.size() + 1 - tol.upper_rank;
        out.scalars["lower_limit"] = lower_value;
        out.scalars["upper_limit"] = tol.upper_value;
        out.scalars["achieved_conf"] = tol.achieved_conf;
        out.scalars["lower_rank"] = static_cast<double>(lower_rank);
        out.scalars["upper_rank"] = static_cast<double>(tol.upper_rank);
        out.scalars["feasible"] = tol.feasible ? 1.0 : 0.0;

        if (!tol.feasible) {
            out.warnings.push_back("Sample size n = " + std::to_string(sorted.size()) +
                                   " is too small to guarantee " + fmt_num(prop * 100.0, 4) +
                                   "% coverage at " + fmt_num(conf * 100.0, 4) +
                                   "% confidence; showing full range (achieved conf. = " +
                                   fmt_num(tol.achieved_conf * 100.0, 4) + "%).");
            out.alert_status = "warning";
        }

        if (request.output_enabled("limits")) {
            TableOutput t;
            t.key = "limits";
            t.title = "Distribution-Free Tolerance Limits";
            t.headers = {"Item", "Value"};
            t.rows = {
                {"Sample size (n)", static_cast<std::int64_t>(sorted.size())},
                {"Target proportion (P)", prop * 100.0},
                {"Target confidence (%)", conf * 100.0},
                {"Achieved confidence (%)", tol.achieved_conf * 100.0},
                {"Lower order statistic rank", static_cast<std::int64_t>(lower_rank)},
                {"Upper order statistic rank", static_cast<std::int64_t>(tol.upper_rank)},
                {two_sided ? "Lower tolerance limit" : "Lower bound (one-sided)", lower_value},
                {two_sided ? "Upper tolerance limit" : "Upper bound (one-sided)", tol.upper_value},
                {"Type", two_sided ? "Two-sided" : "One-sided"}
            };
            if (!two_sided) {
                t.footnotes.push_back("Each one-sided bound holds at the stated confidence on its own, not as a pair.");
            }
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("plot")) {
            const auto hist = st::math::compute_histogram(sorted, 0);
            PlotSpec p;
            p.key = "plot";
            p.title = "Tolerance Limits - " + data_res->name;
            p.kind = PlotKind::Histogram;
            p.x_label = data_res->name;
            p.y_label = "Frequency";
            PlotSeries s;
            s.name = data_res->name;
            s.kind = PlotKind::Histogram;
            s.x = hist.midpoints;
            for (std::size_t c : hist.counts) s.y.push_back(static_cast<double>(c));
            s.lower.assign(hist.edges.begin(), hist.edges.end() - 1);
            s.upper.assign(hist.edges.begin() + 1, hist.edges.end());
            s.color = palette_color(0);
            p.series.push_back(std::move(s));
            if (histogram_options_changed(request)) {
                auto custom = frequency_histogram(sorted, {}, request, "plot", data_res->name);
                if (!custom) return custom.error();
                p = std::move(*custom);
            }
            if (p.kind == PlotKind::Histogram) {
                p.ref_lines.push_back({false, lower_value, "LTL", "#DC2626", "dash"});
                p.ref_lines.push_back({false, tol.upper_value, "UTL", "#DC2626", "dash"});
            }
            out.plots.push_back(std::move(p));
        }

        if (request.output_enabled("normality", false)) out.tables.push_back(normality_table(data_res->values, data_res->name, false, &out.scalars));
        if (request.output_enabled("run_chart", false)) {
            const std::string label = request.input_str("Labels");
            const auto* column = label.empty() ? nullptr : databook.resolve_column(label);
            if (!label.empty() && !column) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Unknown column: " + label);
            PlotSpec p = tolerance_run_chart(*data_res, column);
            p.ref_lines.push_back({true, lower_value, "LTL", "#DC2626", "dash"});
            p.ref_lines.push_back({true, tol.upper_value, "UTL", "#DC2626", "dash"});
            out.plots.push_back(std::move(p));
        }

        out.analysis_summary = (two_sided ? "Nonparametric limits: [" + fmt_num(lower_value) + ", " + fmt_num(tol.upper_value) + "]"
                                          : "One-sided nonparametric bounds: lower " + fmt_num(lower_value) + ", upper " +
                                                fmt_num(tol.upper_value)) +
                               " (ranks " + std::to_string(lower_rank) + (two_sided ? " to " : " and ") + std::to_string(tol.upper_rank) + ", achieved conf. = " +
                               fmt_num(tol.achieved_conf * 100.0, 4) + "%).";
        return out;
    }
};

// Smallest sample whose extremes (both, or one of them) cover the proportion with the given confidence.
double nonparam_required_size(double prop, double conf, bool two_sided) {
    const double log_p = std::log(prop);
    const auto miss = [&](double n) {  // probability that the coverage falls short
        return two_sided ? std::exp((n - 1.0) * log_p) * (n - (n - 1.0) * prop) : std::exp(n * log_p);
    };
    double lo = 1.0, hi = 2.0;
    while (miss(hi) > 1.0 - conf) hi *= 2.0;
    while (hi - lo > 1.0) {
        const double mid = std::floor(0.5 * (lo + hi));
        (miss(mid) > 1.0 - conf ? lo : hi) = mid;
    }
    return miss(lo) <= 1.0 - conf ? lo : hi;
}

// =============================================================================
//  12. TOLERANCELIMS — Normal Parametric Tolerance Limits
// =============================================================================
class ToleranceLimsProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "TOLERANCELIMS",
            "Statistical Tolerance Limits",
            "Describe/Distribution Fitting/Statistical Tolerance Limits",
            "Describe",
            "Normal parametric two-sided (Howe/Guenther) and one-sided (exact noncentral-t) statistical tolerance limits with optional specification capability check.",
            "Statistical Tolerance Limits.md",
            {"tolerance", "normal", "k-factor", "howe", "wald-wolfowitz"},
            {"NORMALTOLERANCE", "TOLERANCE_PARAM"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Data", InputKind::NumericColumn, false, "Numeric measurement column; leave blank to enter summary statistics", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"sample_size", "Sample size (without data)", OptionKind::Int, nullptr, 2.0, 1000000000.0, true, {}, "Number of observations, when no data column is given"},
            {"sample_mean", "Sample mean (without data)", OptionKind::Double, nullptr, 0.0, 0.0, false, {}, "Sample mean, when no data column is given"},
            {"sample_stddev", "Sample std. deviation (without data)", OptionKind::Double, nullptr, 0.0, 0.0, false, {}, "Sample standard deviation, when no data column is given"},
            {"confidence_level", "Confidence level (%)", OptionKind::Double, nullptr, 50.0, 99.99, true, {}, "Confidence level gamma; blank = system preference"},
            {"proportion", "Population proportion (%)", OptionKind::Double, 95.0, 50.0, 99.99, true, {}, "Proportion P of population"},
            {"two_sided", "Two-sided interval", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Two-sided vs one-sided limits"},
            {"lsl", "Lower spec limit (optional)", OptionKind::Double, nullptr, 0.0, 0.0, false, {}, "Compared with the tolerance limits; blank = none"},
            {"usl", "Upper spec limit (optional)", OptionKind::Double, nullptr, 0.0, 0.0, false, {}, "Compared with the tolerance limits; blank = none"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"limits", "Tolerance Limits Table", OutputKind::Table, true, {}},
            {"summary", "Distribution Summary", OutputKind::Table, true, {}},
            {"nonparametric", "Nonparametric Limits: Required Sample Size", OutputKind::Table, true, {}},
            {"capability", "Comparison with Specification Limits", OutputKind::Table, true, {}},
            {"plot", "Histogram with Tolerance Limits", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(const st::model::DataBook& databook,
                                          const ProcedureRequest& request,
                                          st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const auto size0 = optional_double(request, "sample_size");
        const auto mean0 = optional_double(request, "sample_mean");
        const auto sd0 = optional_double(request, "sample_stddev");
        const bool from_data = !request.input_str("Data").empty();
        std::string name = "Summary Statistics";
        std::vector<double> sorted;  // empty when only summary statistics are given
        st::math::SummaryStats stats;
        if (from_data) {
            if (size0 || mean0 || sd0) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                            "Give either a data column or the sample size, mean and standard deviation, not both");
            }
            const auto data_res = extract_numeric_column(databook, request, request.input_str("Data"));
            if (!data_res) return data_res.error();
            name = data_res->name;
            sorted = st::math::clean_and_sort(data_res->values);
            if (sorted.size() < 2) {
                return st::core::make_error(st::core::ErrorCode::InsufficientData, "At least 2 observations required");
            }
            if (auto err = require_variation(sorted, name)) return *err;
            stats = describe_stats(sorted);
        } else {
            if (!size0 || !mean0 || !sd0) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                            "Select a data column, or enter sample_size, sample_mean and sample_stddev");
            }
            if (!(*size0 >= 2.0 && *size0 <= 1e9 && *size0 == std::floor(*size0))) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument, "sample_size must be a whole number from 2 to 1e9");
            }
            if (!(std::abs(*mean0) <= 1e75) || !(*sd0 >= 1e-75 && *sd0 <= 1e75)) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                            "sample_mean must be a finite number and sample_stddev greater than 0");
            }
            stats.count = static_cast<std::size_t>(*size0);
            stats.mean = *mean0;
            stats.stddev = *sd0;
        }
        const auto lsl = optional_double(request, "lsl");
        const auto usl = optional_double(request, "usl");
        if ((lsl && !std::isfinite(*lsl)) || (usl && !std::isfinite(*usl)) || (lsl && usl && *lsl >= *usl)) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "The lower spec limit must be less than the upper spec limit");
        }
        const double n = static_cast<double>(stats.count);
        const double conf = normalize_conf_level(request.option_double("confidence_level", request.preferences.confidence_level));
        const double prop = normalize_conf_level(request.option_double("proportion", 95.0));
        const bool two_sided = request.option_bool("two_sided", true);

        const double k2 = normal_two_sided_k(n, prop, conf);
        const double k1 = normal_one_sided_k(n, prop, conf);
        const double k_used = two_sided ? k2 : k1;
        const double ltl = stats.mean - k_used * stats.stddev;
        const double utl = stats.mean + k_used * stats.stddev;

        ProcedureOutput out;
        out.procedure_id = "TOLERANCELIMS";
        out.title = "Statistical Tolerance Limits - " + name;
        out.scalars["mean"] = stats.mean;
        out.scalars["stddev"] = stats.stddev;
        out.scalars["k_two_sided"] = k2;
        out.scalars["k_one_sided"] = k1;
        out.scalars["k_factor"] = k_used;
        out.scalars["ltl"] = ltl;
        out.scalars["utl"] = utl;

        if (request.output_enabled("limits")) {
            TableOutput t;
            t.key = "limits";
            t.title = fmt_num(conf * 100.0, 4) + "% Confidence / " + fmt_num(prop * 100.0, 4) + "% Normal Tolerance Limits";
            t.headers = {"Interval Type", "k-factor", "Lower Limit (LTL)", "Upper Limit (UTL)"};
            t.rows = {
                {"Two-sided (Howe/Guenther)", k2, stats.mean - k2 * stats.stddev, stats.mean + k2 * stats.stddev},
                {"One-sided lower (noncentral-t)", k1, stats.mean - k1 * stats.stddev, CellValue{std::monostate{}}},
                {"One-sided upper (noncentral-t)", k1, CellValue{std::monostate{}}, stats.mean + k1 * stats.stddev}
            };
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("summary")) {
            TableOutput t;
            t.key = "summary";
            t.title = "Sample & Normality Summary";
            t.headers = {"Statistic", "Value"};
            t.rows = {
                {"Sample size", static_cast<std::int64_t>(stats.count)},
                {"Mean", stats.mean},
                {"Std. Dev.", stats.stddev}
            };
            NormalityResult sw;
            if (from_data) {
                t.rows.push_back({"Minimum", stats.minimum});
                t.rows.push_back({"Maximum", stats.maximum});
                sw = shapiro_wilk_test(sorted);
            } else {
                t.footnotes.push_back("Normality cannot be checked without the data.");
            }
            if (sw.valid) {
                t.rows.push_back({"Shapiro-Wilk W", sw.stat});
                t.rows.push_back({"Shapiro-Wilk p-value", sw.p_value});
                if (sw.p_value < 0.05) {
                    out.warnings.push_back("Normality rejected by Shapiro-Wilk (p = " + fmt_num(sw.p_value) +
                                           "). Consider nonparametric TOLERANCE limits.");
                    out.alert_status = "warning";
                }
            }
            out.tables.push_back(std::move(t));
        }

        const double needed = nonparam_required_size(prop, conf, two_sided);
        out.scalars["nonparam_required_n"] = needed;
        if (request.output_enabled("nonparametric")) {
            TableOutput t;
            t.key = "nonparametric";
            t.title = "Nonparametric Tolerance Limits";
            t.headers = {"Quantity", "Value"};
            t.rows = {
                {"Confidence level (%)", conf * 100.0},
                {"Population proportion (%)", prop * 100.0},
                {"Limits", two_sided ? "sample minimum and sample maximum" : "sample minimum or sample maximum"},
                {"Required sample size", needed}
            };
            out.tables.push_back(std::move(t));
        }

        if (lsl || usl) {
            const std::vector<double> normal = {stats.mean, stats.stddev};
            const double below = lsl ? st::math::normal_cdf(*lsl, stats.mean, stats.stddev) : 0.0;
            const double above = usl ? dist_sf(st::math::DistKind::Normal, *usl, normal) : 0.0;
            // A one-sided bound is only ever compared with the spec limit on its own side.
            const bool lower_ok = !lsl || ltl >= *lsl;
            const bool upper_ok = !usl || utl <= *usl;
            out.scalars["within_spec"] = (lower_ok && upper_ok) ? 1.0 : 0.0;
            out.scalars["pct_beyond_spec"] = 100.0 * (below + above);
            if (request.output_enabled("capability")) {
                TableOutput t;
                t.key = "capability";
                t.title = "Comparison with Specification Limits";
                t.headers = {"Side", "Spec Limit", "Tolerance Limit", "Tolerance Limit Inside Spec", "Estimated % Beyond Spec"};
                if (lsl) t.rows.push_back({"Lower", *lsl, ltl, lower_ok ? "Yes" : "No", 100.0 * below});
                if (usl) t.rows.push_back({"Upper", *usl, utl, upper_ok ? "Yes" : "No", 100.0 * above});
                t.footnotes.push_back("Estimated % beyond spec uses the fitted normal distribution.");
                out.tables.push_back(std::move(t));
            }
        }

        if (request.output_enabled("plot")) {
            PlotSpec p;
            p.key = "plot";
            p.title = "Normal Tolerance Limits - " + name;
            p.kind = from_data ? PlotKind::Histogram : PlotKind::Line;
            p.x_label = name;
            p.y_label = "Density";
            if (from_data) {
                const auto hist = st::math::compute_histogram(sorted, 0);
                PlotSeries s;
                s.name = "Data";
                s.kind = PlotKind::Histogram;
                s.x = hist.midpoints;
                const double inv_area = (hist.bin_width > 0.0 && n > 0.0) ? 1.0 / (n * hist.bin_width) : 1.0;
                for (std::size_t c : hist.counts) s.y.push_back(static_cast<double>(c) * inv_area);
                s.lower.assign(hist.edges.begin(), hist.edges.end() - 1);
                s.upper.assign(hist.edges.begin() + 1, hist.edges.end());
                s.color = palette_color(0);
                p.series.push_back(std::move(s));
            }

            PlotSeries pdf;
            pdf.name = "Fitted Normal";
            pdf.kind = PlotKind::Line;
            const double xlo = from_data ? std::min(sorted.front(), ltl) : std::min(ltl, stats.mean - 4.0 * stats.stddev);
            const double xhi = from_data ? std::max(sorted.back(), utl) : std::max(utl, stats.mean + 4.0 * stats.stddev);
            for (int i = 0; i < 100; ++i) {
                const double x = xlo + (xhi - xlo) * static_cast<double>(i) / 99.0;
                pdf.x.push_back(x);
                pdf.y.push_back(st::math::normal_pdf(x, stats.mean, stats.stddev));
            }
            pdf.show_markers = false;
            pdf.show_line = true;
            pdf.color = "#DC2626";
            p.series.push_back(std::move(pdf));

            p.ref_lines.push_back({false, ltl, "LTL", "#16A34A", "dash"});
            p.ref_lines.push_back({false, utl, "UTL", "#16A34A", "dash"});
            if (lsl) p.ref_lines.push_back({false, *lsl, "LSL", "#D97706", "solid"});
            if (usl) p.ref_lines.push_back({false, *usl, "USL", "#D97706", "solid"});
            out.plots.push_back(std::move(p));
        }

        out.analysis_summary = (two_sided ? "Two-sided" : "One-sided") + std::string(" k = ") +
                               fmt_num(k_used) + ", limits = [" + fmt_num(ltl) + ", " + fmt_num(utl) + "].";
        return out;
    }
};

// =============================================================================
//  13. DISTFIT — Distribution Fitting (Uncensored Data)
// =============================================================================
class DistFitProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "DISTFIT",
            "Distribution Fitting (Uncensored)",
            "Describe/Distribution Fitting/Fitting Uncensored Data",
            "Describe",
            "Fits 50 probability distributions, compares 11 of them by log-likelihood, AIC and BIC, and shows goodness-of-fit tests, tolerance limits, rootograms and other plots of the fitted distributions.",
            "Distribution Fitting (Uncensored Data).md",
            {"distribution", "fit", "mle", "aic", "bic", "ks", "qq"},
            {"FITDIST", "DISTRIBUTIONFIT"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Data", InputKind::NumericColumn, true, "Numeric sample column", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        std::vector<std::string> choices = {"Auto", "Normal", "Lognormal", "Exponential", "Weibull", "Gamma",
                                            "Logistic", "ExtremeValue", "Laplace", "Uniform", "Cauchy", "Pareto"};
        for (auto& k : censored_distribution_keys(true)) {
            if (k == "Pareto2") continue;  // "Pareto" estimates the minimum here
            if (std::find(choices.begin(), choices.end(), k) == choices.end()) choices.push_back(std::move(k));
        }
        std::vector<OptionSpec> o = {
            {"distribution", "Primary distribution", OptionKind::Enum, "Auto", 0.0, 0.0, false, std::move(choices),
             "Distribution to highlight (Auto picks lowest AIC among the first 11)"},
            {"also_fit", "Other distributions to fit", OptionKind::String, "", 0.0, 0.0, false, {},
             "Up to 4 more distributions, separated by commas, shown next to the primary one"},
            {"threshold", "Lower threshold", OptionKind::Double, nullptr, 0.0, 0.0, false, {},
             "For distributions beyond the first 11; blank = 0, or estimated for a distribution with a threshold parameter"},
            {"upper_threshold", "Upper threshold", OptionKind::Double, nullptr, 0.0, 0.0, false, {}, "Beta (4-parameter); Johnson SB, blank = estimated"},
            {"trials", "Trials", OptionKind::Double, nullptr, 0.0, 0.0, false, {},
             "Binomial: number of trials. Hypergeometric: sample size. (Zero-Inflated) Negative Binomial: k; blank = estimated"},
            {"population", "Population size", OptionKind::Double, nullptr, 0.0, 0.0, false, {}, "Hypergeometric; blank = estimated"},
            {"specific_pvalues", "Calculate distribution-specific P-values", OptionKind::Bool, true, 0.0, 0.0, false, {},
             "Goodness-of-Fit Tests: compare with tables made for the fitted distribution, where they exist"},
            {"gof_simulations", "Simulated samples for P-values", OptionKind::Int, 0, 0.0, 10000.0, true, {},
             "Parametric bootstrap that allows for estimated parameters; 0 = none, 1000 is a usual choice"},
            {"seed", "Random seed", OptionKind::Int, 12345, 1.0, 2147483647.0, true, {}, "Seed of the simulation"},
            {"normality_chi2", "Include chi-squared test", OptionKind::Bool, false, 0.0, 0.0, false, {}, "Tests for Normality"}};
        append(o, histogram_options());
        append(o, tolerance_pane_options());
        append(o, density_trace_options());
        append(o, distribution_pane_options());
        return o;
    }

    std::vector<OutputPaneSpec> outputs() const override {
        std::vector<OutputPaneSpec> o = {
            {"comparison", "Comparison of Distributions", OutputKind::Table, true, {}},
            {"parameters", "Fitted Parameters", OutputKind::Table, true, {}},
            {"pdf_plot", "Histogram & Fitted PDF", OutputKind::Plot, true, {}},
            {"qq_plot", "Q-Q Plot", OutputKind::Plot, true, {}},
            {"fitted", "All Fitted Distributions", OutputKind::Table, true, {}},
            {"normality", "Tests for Normality", OutputKind::Table, true, {}},
            {"goodness_of_fit", "Goodness-of-Fit Tests", OutputKind::Table, true, {}},
            {"chi_squared", "Chi-Squared Goodness-of-Fit Test", OutputKind::Table, false, {}},
            {"density_trace", "Density Trace", OutputKind::Plot, false, {}},
            {"quantile_plot", "Quantile Plot", OutputKind::Plot, false, {}},
            {"frequency_histogram", "Frequency Histogram", OutputKind::Plot, false, {}},
            {"symmetry_plot", "Symmetry Plot", OutputKind::Plot, false, {}}
        };
        append(o, tolerance_panes());
        append(o, distribution_panes());
        return o;
    }

    std::vector<SaveItemSpec> save_items() const override { return distribution_save_items(); }

    st::core::Result<ProcedureOutput> run(const st::model::DataBook& databook,
                                          const ProcedureRequest& request,
                                          st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const auto data_res = extract_numeric_column(databook, request, request.input_str("Data"));
        if (!data_res) return data_res.error();
        const auto sorted = st::math::clean_and_sort(data_res->values);
        if (sorted.size() < 3) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "At least 3 observations required");
        }
        if (auto err = require_variation(sorted, data_res->name)) return *err;
        const std::string chosen = request.option_str("distribution", "Auto");
        const bool automatic = to_lower_ascii(chosen) == "auto";
        const std::vector<std::string> engine_keys = censored_distribution_keys(true);
        const auto* chosen_info = automatic ? nullptr : find_dist_info(chosen);
        const bool known = chosen_info && std::find(engine_keys.begin(), engine_keys.end(), chosen_info->key) != engine_keys.end();
        const auto target = automatic ? std::nullopt : parse_dist_kind(chosen);
        if (!automatic && !target && !known) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Unknown distribution: " + chosen);
        }

        const std::vector<st::math::DistKind> candidates = {
            st::math::DistKind::Normal,
            st::math::DistKind::Lognormal,
            st::math::DistKind::Exponential,
            st::math::DistKind::Weibull,
            st::math::DistKind::Gamma,
            st::math::DistKind::Logistic,
            st::math::DistKind::ExtremeValue,
            st::math::DistKind::Laplace,
            st::math::DistKind::Uniform,
            st::math::DistKind::Cauchy,
            st::math::DistKind::Pareto
        };

        std::vector<CensoredObs> obs;
        for (double v : sorted) obs.push_back({v, v});
        const double sample_n = static_cast<double>(sorted.size());
        CensFitSettings settings;
        settings.threshold = optional_double(request, "threshold");
        settings.upper_threshold = optional_double(request, "upper_threshold");
        settings.trials = optional_double(request, "trials");
        settings.population = optional_double(request, "population");
        const bool extra = known && (!target || std::find(candidates.begin(), candidates.end(), *target) == candidates.end());
        std::vector<st::math::DistFitResult> fits;
        std::optional<DistributionFit> extra_fit;
        if (extra) {
            auto r = fit_censored_distribution(chosen_info->key, obs, settings, job);
            if (!r) return r.error();
            st::math::DistFitResult f{};
            f.name = r->label;
            f.params = r->params;
            f.param_names = r->param_names;
            if (r->threshold != 0.0) {
                f.params.push_back(r->threshold);
                f.param_names.push_back("lower threshold (specified)");
            }
            f.log_likelihood = r->log_likelihood;
            f.aic = 2.0 * r->estimated - 2.0 * r->log_likelihood;
            f.bic = std::log(sample_n) * r->estimated - 2.0 * r->log_likelihood;
            f.ks_stat = f.ks_pvalue = f.ad_stat = std::numeric_limits<double>::quiet_NaN();
            if (!r->info->discrete) {
                const auto g = gof_values(obs, r->f, CensorType::Random);
                f.ks_stat = g.s.d;
                f.ks_pvalue = ks_general_pvalue(std::sqrt(sample_n) * g.s.d);
                f.ad_stat = std::isfinite(g.s.a2) ? g.s.a2 : std::numeric_limits<double>::quiet_NaN();
            }
            extra_fit = std::move(*r);
            fits.push_back(std::move(f));
        }
        for (auto dk : candidates) {
            if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
            auto fr = st::math::fit_distribution(dk, sorted);
            if (fr && std::isfinite(fr->log_likelihood)) {
                fits.push_back(std::move(*fr));
            } else if (target == dk) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                            dist_kind_label(dk) + " cannot be fitted to " + data_res->name +
                                                (fr ? std::string() : ": " + fr.error().message));
            }
        }
        if (!extra && target && std::find(candidates.begin(), candidates.end(), *target) == candidates.end()) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        dist_kind_label(*target) + " is not available in this procedure");
        }
        if (fits.empty()) {
            return st::core::make_error(st::core::ErrorCode::ConvergenceFailed, "No distributions could be fitted");
        }

        std::sort(fits.begin(), fits.end(), [](const auto& a, const auto& b) {
            return a.aic < b.aic;
        });

        std::size_t best_idx = 0;
        if (extra || target) {
            for (std::size_t i = 0; i < fits.size(); ++i) {
                if (extra ? fits[i].name == extra_fit->label : fits[i].kind == *target) { best_idx = i; break; }
            }
        }
        const auto& best = fits[best_idx];

        // The primary distribution and the others asked for, for the panes that compare fitted distributions.
        std::vector<DistributionFit> chosen_fits;
        std::vector<std::string> keys;
        if (extra) {
            keys.emplace_back(chosen_info->key);
            chosen_fits.push_back(*extra_fit);
        } else {
            const DistInfo& info = dist_info(best.kind);
            // Pareto is fitted with its minimum estimated, which the simulation knows as Pareto2.
            keys.emplace_back(best.kind == st::math::DistKind::Pareto ? "Pareto2" : info.key);
            chosen_fits.push_back({&info, best.name, best.params, best.param_names, static_cast<int>(best.params.size()), 0.0,
                                   best.log_likelihood, make_dist_functions(info, best.params)});
        }
        for (const auto& k : split_column_list(request.option_str("also_fit"))) {
            if (keys.size() >= 5) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "also_fit: at most 4 more distributions");
            auto r = fit_censored_distribution(k, obs, settings, job);
            if (!r) return r.error();
            keys.push_back(k);
            chosen_fits.push_back(std::move(*r));
        }
        const DistFunctions& best_f = chosen_fits.front().f;
        const bool discrete = chosen_fits.front().info->discrete;
        const auto panes = read_pane_settings(request, sorted.front(), sorted.back());
        if (!panes) return panes.error();

        ProcedureOutput out;
        out.procedure_id = "DISTFIT";
        out.title = "Distribution Fitting - " + data_res->name;
        out.scalars["best_ll"] = best.log_likelihood;
        out.scalars["best_aic"] = best.aic;
        out.scalars["best_bic"] = best.bic;
        if (!std::isnan(best.ks_stat)) out.scalars["best_ks"] = best.ks_stat;
        if (!std::isnan(best.ks_pvalue)) out.scalars["best_ks_pvalue"] = best.ks_pvalue;
        if (!std::isnan(best.ad_stat)) out.scalars["best_ad"] = best.ad_stat;
        out.scalars["models_fitted"] = static_cast<double>(fits.size());

        const std::string ks_note = "KS p-values are approximate: they ignore that the parameters were estimated from the same data.";
        if (request.output_enabled("comparison")) {
            TableOutput t;
            t.key = "comparison";
            t.title = "Comparison of Alternative Distributions (sorted by AIC)";
            t.headers = {"Rank", "Distribution", "Log-Likelihood", "AIC", "BIC", "KS Stat", "KS P-Value", "AD Stat", "Parameters"};
            for (std::size_t i = 0; i < fits.size(); ++i) {
                std::string pstr;
                for (std::size_t j = 0; j < fits[i].params.size(); ++j) {
                    if (j > 0) pstr += ", ";
                    pstr += fits[i].param_names[j] + "=" + fmt_num(fits[i].params[j], 4);
                }
                t.rows.push_back({
                    static_cast<std::int64_t>(i + 1),
                    fits[i].name,
                    fits[i].log_likelihood,
                    fits[i].aic,
                    fits[i].bic,
                    num_cell(fits[i].ks_stat),
                    num_cell(fits[i].ks_pvalue),
                    num_cell(fits[i].ad_stat),
                    pstr
                });
            }
            t.footnotes.push_back(ks_note);
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("parameters")) {
            TableOutput t;
            t.key = "parameters";
            t.title = "Fitted Parameters: " + best.name;
            t.headers = {"Parameter", "Estimate"};
            for (std::size_t j = 0; j < best.params.size(); ++j) {
                t.rows.push_back({best.param_names[j], best.params[j]});
            }
            t.rows.push_back({"Log-Likelihood", best.log_likelihood});
            t.rows.push_back({"AIC", best.aic});
            t.rows.push_back({"BIC", best.bic});
            t.rows.push_back({"KS Statistic", num_cell(best.ks_stat)});
            t.rows.push_back({"KS P-Value", num_cell(best.ks_pvalue)});
            t.rows.push_back({"Anderson-Darling A^2", num_cell(best.ad_stat)});
            t.footnotes.push_back(ks_note);
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("pdf_plot")) {
            const auto hist = st::math::compute_histogram(sorted, 0);
            const double nd = static_cast<double>(sorted.size());
            const double inv_area = (hist.bin_width > 0.0) ? 1.0 / (nd * hist.bin_width) : 1.0;
            PlotSpec p;
            p.key = "pdf_plot";
            p.title = "Density Histogram with Fitted " + best.name + " PDF";
            p.kind = PlotKind::Histogram;
            p.x_label = data_res->name;
            p.y_label = "Density";
            PlotSeries hs;
            hs.name = "Histogram";
            hs.kind = PlotKind::Histogram;
            hs.x = hist.midpoints;
            for (std::size_t c : hist.counts) hs.y.push_back(static_cast<double>(c) * inv_area);
            hs.lower.assign(hist.edges.begin(), hist.edges.end() - 1);
            hs.upper.assign(hist.edges.begin() + 1, hist.edges.end());
            hs.color = palette_color(0);
            p.series.push_back(std::move(hs));

            PlotSeries pdf;
            pdf.name = best.name + " PDF";
            pdf.kind = PlotKind::Line;
            const double xlo = sorted.front();
            const double xhi = sorted.back();
            const double span = xhi - xlo;
            const double stride = std::max(1.0, std::ceil(span / 500.0));
            for (int i = 0; i < (discrete ? 501 : 120); ++i) {
                const double x = discrete ? std::ceil(xlo) + stride * i : xlo + span * static_cast<double>(i) / 119.0;
                if (discrete && x > xhi) break;
                const double d = best_f.pdf(x);
                if (std::isfinite(d)) {
                    pdf.x.push_back(x);
                    pdf.y.push_back(d);
                }
            }
            pdf.show_markers = false;
            pdf.show_line = true;
            pdf.color = "#DC2626";
            p.series.push_back(std::move(pdf));
            out.plots.push_back(std::move(p));
        }

        if (request.output_enabled("qq_plot")) {
            PlotSpec p;
            p.key = "qq_plot";
            p.title = "Q-Q Plot: " + best.name;
            p.kind = PlotKind::ProbabilityPlot;
            p.x_label = "Theoretical Quantiles (" + best.name + ")";
            p.y_label = "Sample Quantiles";
            PlotSeries pts;
            pts.name = "Data";
            pts.kind = PlotKind::Scatter;
            const double nd = static_cast<double>(sorted.size());
            double qmin = std::numeric_limits<double>::infinity();
            double qmax = -std::numeric_limits<double>::infinity();
            for (std::size_t i = 0; i < sorted.size(); ++i) {
                const double prob = (static_cast<double>(i) + 0.5) / nd;
                const double q = best_f.quantile(prob);
                if (std::isfinite(q)) {
                    pts.x.push_back(q);
                    pts.y.push_back(sorted[i]);
                    qmin = std::min(qmin, std::min(q, sorted[i]));
                    qmax = std::max(qmax, std::max(q, sorted[i]));
                }
            }
            pts.color = palette_color(0);
            p.series.push_back(std::move(pts));
            if (std::isfinite(qmin) && std::isfinite(qmax)) {
                PlotSeries ref;
                ref.name = "y = x";
                ref.kind = PlotKind::Line;
                ref.x = {qmin, qmax};
                ref.y = {qmin, qmax};
                ref.show_markers = false;
                ref.show_line = true;
                ref.color = "#DC2626";
                ref.line_style = "dash";
                p.series.push_back(std::move(ref));
            }
            out.plots.push_back(std::move(p));
        }

        std::vector<NamedDist> named;
        for (const auto& c : chosen_fits) named.push_back({c.label, c.f, c.info->discrete});
        if (chosen_fits.size() > 1 && request.output_enabled("fitted")) {
            TableOutput t;
            t.key = "fitted";
            t.title = "Fitted Distributions";
            t.headers = {"Distribution", "Parameters", "Log-Likelihood", "AIC", "BIC"};
            for (const auto& c : chosen_fits) {
                std::string text;
                for (std::size_t j = 0; j < c.params.size(); ++j) text += (j ? ", " : "") + c.param_names[j] + " = " + fmt_num(c.params[j]);
                if (c.threshold != 0.0) text += ", lower threshold = " + fmt_num(c.threshold);
                const double m = static_cast<double>(c.estimated), d = -2.0 * c.log_likelihood;
                t.rows.push_back({c.label, text, c.log_likelihood, d + 2.0 * m, d + m * std::log(sample_n)});
            }
            out.tables.push_back(std::move(t));
        }
        auto normality = normality_table(sorted, data_res->name, request.option_bool("normality_chi2", false), &out.scalars);
        if (request.output_enabled("normality")) out.tables.push_back(std::move(normality));
        const CensFitSettings defaults;  // the first 11 distributions are fitted without the options for the others
        const auto gof = add_goodness_of_fit(out, request, obs, data_res->name, chosen_fits, keys, settings, CensorType::Random, job,
                                             extra ? &settings : &defaults);
        if (!gof) return gof.error();
        if (request.output_enabled("chi_squared", false)) {
            // Number of classes given by the specification.
            const double classes = std::min(100.0, std::ceil(3.7653 * std::pow(sample_n - 1.0, 0.4)));
            for (std::size_t j = 0; j < chosen_fits.size(); ++j) {
                const auto g = censored_chi2(obs, chosen_fits[j], classes);
                const std::string suffix = j == 0 ? "" : "_" + std::to_string(j + 1);
                out.tables.push_back(chi2_table(g, "Chi-Squared Goodness-of-Fit Test: " + chosen_fits[j].label, "chi_squared" + suffix));
                if (std::isfinite(g.p_value)) {
                    out.scalars["gof_chi2" + suffix] = g.statistic;
                    out.scalars["gof_chi2_pvalue" + suffix] = g.p_value;
                }
            }
        }
        add_distribution_panes(out, request, *panes, named, data_res->name);
        if (request.output_enabled("density_trace", false)) out.plots.push_back(density_trace_plot(sorted, request, data_res->name));
        if (request.output_enabled("quantile_plot", false)) out.plots.push_back(quantile_plot(sorted, named, data_res->name));
        if (request.output_enabled("frequency_histogram", false)) {
            auto p = frequency_histogram(sorted, named, request, "frequency_histogram", data_res->name);
            if (!p) return p.error();
            out.plots.push_back(std::move(*p));
        }
        if (request.output_enabled("symmetry_plot", false)) out.plots.push_back(symmetry_plot(sorted, data_res->name));
        if (const auto r = add_tolerance_panes(out, request, sorted, data_res->name); !r) return r.error();

        out.analysis_summary = (target || extra ? "Selected distribution: " : "Best fit by AIC: ") + best.name + " (LL = " + fmt_num(best.log_likelihood) +
                               ", AIC = " + fmt_num(best.aic) + ", KS p = " + fmt_num(best.ks_pvalue) + ").";
        return out;
    }
};

}  // namespace

void register_dist_describe_procedures(ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<OutliersProcedure>());
    registry.register_procedure(std::make_shared<ToleranceProcedure>());
    registry.register_procedure(std::make_shared<ToleranceLimsProcedure>());
    registry.register_procedure(std::make_shared<DistFitProcedure>());
}

}  // namespace st::proc
