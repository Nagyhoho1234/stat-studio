// =============================================================================
//  proc_dist.cpp — OUTLIERS, TOLERANCE, TOLERANCELIMS, DISTFIT, CENSORED,
//                  CENSOREDONEVAR, MIXTURE_UNIV, MIXTURE_BIV, MIXTURE_NONNORM
// =============================================================================

#include "describe_helpers.hpp"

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
#include <numeric>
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
            "Detects unusual observations using Grubbs' test, Dixon's Q test, Tukey IQR fences (1.5/3.0), Z-scores, and modified Z-scores (MAD-based).",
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
            {"modz_threshold", "Modified Z threshold", OptionKind::Double, 3.5, 1.5, 6.0, true, {}, "Threshold for MAD-based modified Z-score"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"tests", "Outlier Hypothesis Tests", OutputKind::Table, true, {}},
            {"summary", "Fence Summary", OutputKind::Table, true, {}},
            {"flagged", "Flagged Observations", OutputKind::Table, true, {}},
            {"plot", "Outlier Detection Plot", OutputKind::Plot, true, {}}
        };
    }

    std::vector<SaveItemSpec> save_items() const override {
        return {
            {"is_outlier", "Outlier flag (0/1)", "OUTLIER_FLAG", "1 if flagged by IQR or Modified Z-score"},
            {"mod_z", "Modified Z-score", "MOD_ZSCORE", "0.6745 * (x - median) / MAD"}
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
        const auto stats = st::math::compute_summary_stats(col.values);

        const double inner_lo = stats.q1 - 1.5 * stats.iqr;
        const double inner_hi = stats.q3 + 1.5 * stats.iqr;
        const double outer_lo = stats.q1 - 3.0 * stats.iqr;
        const double outer_hi = stats.q3 + 3.0 * stats.iqr;

        const auto grubbs = compute_grubbs_test(col.values, alpha);
        const auto dixon = compute_dixon_q_test(col.values);

        ProcedureOutput out;
        out.procedure_id = "OUTLIERS";
        out.title = "Outlier Identification - " + col.name;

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
            if (dixon.valid) {
                t.rows.push_back({
                    dixon.is_high ? "Dixon's Q (high)" : "Dixon's Q (low)",
                    dixon.value,
                    static_cast<std::int64_t>(col.row_indices[dixon.index] + 1),
                    dixon.q_stat,
                    dixon.q_crit_05,
                    dixon.p_value
                });
                out.scalars["dixon_q"] = dixon.q_stat;
                out.scalars["dixon_pvalue"] = dixon.p_value;
            }
            out.tables.push_back(std::move(t));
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
            const double z = (stats.stddev > 0.0) ? (v - stats.mean) / stats.stddev : 0.0;
            const double mz = (stats.mad > 0.0) ? 0.67448975 * (v - stats.median) / stats.mad : 0.0;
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
                    static_cast<std::int64_t>(ri + 1), v, z, mz,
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

        out.saveable_columns.push_back({"is_outlier", st::model::Column::make_numeric("OUTLIER_" + col.name, std::move(flag_col))});
        out.saveable_columns.push_back({"mod_z", st::model::Column::make_numeric("MODZ_" + col.name, std::move(mz_col))});
        out.analysis_summary = std::to_string(out.scalars["total_flagged"] > 0 ? static_cast<std::size_t>(out.scalars["total_flagged"]) : 0) +
                               " observation(s) flagged; Grubbs G = " + fmt_num(grubbs.g_stat) +
                               " (p = " + fmt_num(grubbs.p_value) + ").";
        return out;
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
            "Distribution-free (nonparametric) tolerance intervals based on sample order statistics using the exact binomial coverage relation.",
            "Statistical Tolerance Limits (Observations).md",
            {"tolerance", "nonparametric", "order-statistics"},
            {"TOLERANCE_NONPARAM", "OBSTOLERANCE"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Data", InputKind::NumericColumn, true, "Numeric sample column", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"confidence_level", "Confidence level (%)", OptionKind::Double, 95.0, 50.0, 99.99, true, {}, "Confidence level gamma"},
            {"proportion", "Population proportion (%)", OptionKind::Double, 95.0, 50.0, 99.99, true, {}, "Minimum proportion P covered"},
            {"two_sided", "Two-sided interval", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Two-sided vs one-sided bounds"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"limits", "Nonparametric Tolerance Limits", OutputKind::Table, true, {}},
            {"plot", "Observation Plot with Limits", OutputKind::Plot, true, {}}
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

        const auto tol = compute_nonparam_tolerance(sorted, prop, conf, two_sided);

        ProcedureOutput out;
        out.procedure_id = "TOLERANCE";
        out.title = "Nonparametric Tolerance Limits - " + data_res->name;
        out.scalars["lower_limit"] = tol.lower_value;
        out.scalars["upper_limit"] = tol.upper_value;
        out.scalars["achieved_conf"] = tol.achieved_conf;
        out.scalars["lower_rank"] = static_cast<double>(tol.lower_rank);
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
                {"Lower order statistic rank", static_cast<std::int64_t>(tol.lower_rank)},
                {"Upper order statistic rank", static_cast<std::int64_t>(tol.upper_rank)},
                {"Lower tolerance limit", tol.lower_value},
                {"Upper tolerance limit", tol.upper_value},
                {"Type", two_sided ? "Two-sided" : "One-sided"}
            };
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
            p.ref_lines.push_back({false, tol.lower_value, "LTL", "#DC2626", "dash"});
            p.ref_lines.push_back({false, tol.upper_value, "UTL", "#DC2626", "dash"});
            out.plots.push_back(std::move(p));
        }

        out.analysis_summary = "Nonparametric limits: [" + fmt_num(tol.lower_value) + ", " +
                               fmt_num(tol.upper_value) + "] (ranks " + std::to_string(tol.lower_rank) +
                               " to " + std::to_string(tol.upper_rank) + ", achieved conf. = " +
                               fmt_num(tol.achieved_conf * 100.0, 4) + "%).";
        return out;
    }
};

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
            {"Data", "Data", InputKind::NumericColumn, true, "Numeric measurement column", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"confidence_level", "Confidence level (%)", OptionKind::Double, 95.0, 50.0, 99.99, true, {}, "Confidence level gamma"},
            {"proportion", "Population proportion (%)", OptionKind::Double, 95.0, 50.0, 99.99, true, {}, "Proportion P of population"},
            {"two_sided", "Two-sided interval", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Two-sided vs one-sided limits"},
            {"lsl", "Lower spec limit (optional)", OptionKind::Double, 0.0, 0.0, 0.0, false, {}, "Optional LSL"},
            {"usl", "Upper spec limit (optional)", OptionKind::Double, 0.0, 0.0, 0.0, false, {}, "Optional USL"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"limits", "Tolerance Limits Table", OutputKind::Table, true, {}},
            {"summary", "Distribution & Spec Summary", OutputKind::Table, true, {}},
            {"plot", "Histogram with Tolerance Limits", OutputKind::Plot, true, {}}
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
        const auto stats = st::math::compute_summary_stats(sorted);
        const double n = static_cast<double>(sorted.size());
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
        out.title = "Statistical Tolerance Limits - " + data_res->name;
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
                {"Std. Dev.", stats.stddev},
                {"Minimum", stats.minimum},
                {"Maximum", stats.maximum}
            };
            const auto sw = shapiro_wilk_test(sorted);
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

        if (request.output_enabled("plot")) {
            const auto hist = st::math::compute_histogram(sorted, 0);
            PlotSpec p;
            p.key = "plot";
            p.title = "Normal Tolerance Limits - " + data_res->name;
            p.kind = PlotKind::Histogram;
            p.x_label = data_res->name;
            p.y_label = "Density";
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

            PlotSeries pdf;
            pdf.name = "Fitted Normal";
            pdf.kind = PlotKind::Line;
            const double xlo = std::min(sorted.front(), ltl);
            const double xhi = std::max(sorted.back(), utl);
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
            "Fits and compares 11 continuous probability distributions (Normal, Lognormal, Exponential, Weibull, Gamma, Logistic, Extreme Value, Laplace, Uniform, Cauchy, Pareto) by log-likelihood, AIC, BIC, KS, and Anderson-Darling statistics.",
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
        return {
            {"distribution", "Primary distribution", OptionKind::Enum, "Auto", 0.0, 0.0, false,
             {"Auto", "Normal", "Lognormal", "Exponential", "Weibull", "Gamma",
              "Logistic", "ExtremeValue", "Laplace", "Uniform", "Cauchy", "Pareto"},
             "Distribution to highlight (Auto picks lowest AIC)"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"comparison", "Comparison of Distributions", OutputKind::Table, true, {}},
            {"parameters", "Fitted Parameters (Best)", OutputKind::Table, true, {}},
            {"pdf_plot", "Histogram & Fitted PDF", OutputKind::Plot, true, {}},
            {"qq_plot", "Q-Q Plot (Best Fit)", OutputKind::Plot, true, {}}
        };
    }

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

        std::vector<st::math::DistFitResult> fits;
        for (auto dk : candidates) {
            auto fr = st::math::fit_distribution(dk, sorted);
            if (fr && std::isfinite(fr->log_likelihood)) {
                fits.push_back(std::move(*fr));
            }
        }
        if (fits.empty()) {
            return st::core::make_error(st::core::ErrorCode::ConvergenceFailed, "No distributions could be fitted");
        }

        std::sort(fits.begin(), fits.end(), [](const auto& a, const auto& b) {
            return a.aic < b.aic;
        });

        const std::string chosen = request.option_str("distribution", "Auto");
        std::size_t best_idx = 0;
        if (chosen != "Auto" && !chosen.empty()) {
            const auto target = parse_dist_kind(chosen);
            for (std::size_t i = 0; i < fits.size(); ++i) {
                if (fits[i].kind == target) { best_idx = i; break; }
            }
        }
        const auto& best = fits[best_idx];

        ProcedureOutput out;
        out.procedure_id = "DISTFIT";
        out.title = "Distribution Fitting - " + data_res->name;
        out.scalars["best_ll"] = best.log_likelihood;
        out.scalars["best_aic"] = best.aic;
        out.scalars["best_bic"] = best.bic;
        out.scalars["best_ks"] = best.ks_stat;
        out.scalars["best_ks_pvalue"] = best.ks_pvalue;
        out.scalars["best_ad"] = best.ad_stat;
        out.scalars["models_fitted"] = static_cast<double>(fits.size());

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
                    fits[i].ks_stat,
                    fits[i].ks_pvalue,
                    fits[i].ad_stat,
                    pstr
                });
            }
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
            t.rows.push_back({"KS Statistic", best.ks_stat});
            t.rows.push_back({"KS P-Value", best.ks_pvalue});
            t.rows.push_back({"Anderson-Darling A^2", best.ad_stat});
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
            const double span = std::max(xhi - xlo, 1e-6);
            for (int i = 0; i < 120; ++i) {
                const double x = xlo + span * static_cast<double>(i) / 119.0;
                const double d = st::math::dist_pdf(best.kind, x, best.params);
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
                const double q = st::math::dist_quantile(best.kind, prob, best.params);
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

        out.analysis_summary = "Best fit by AIC: " + best.name + " (LL = " + fmt_num(best.log_likelihood) +
                               ", AIC = " + fmt_num(best.aic) + ", KS p = " + fmt_num(best.ks_pvalue) + ").";
        return out;
    }
};

// =============================================================================
//  14. CENSORED — Right-Censored MLE Distribution Fitting
// =============================================================================
class CensoredProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "CENSORED",
            "Distribution Fitting (Censored Data)",
            "Describe/Distribution Fitting/Fitting Censored Data",
            "Describe",
            "Maximum likelihood fitting for right-censored data under Normal, Lognormal, Weibull, or Exponential distributions using Nelder-Mead optimization.",
            "Distribution Fitting (Censored Data).md",
            {"censored", "mle", "survival", "weibull", "reliability"},
            {"CENSOREDFIT"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Observed times / values", InputKind::NumericColumn, true, "Failure or censoring time", ""},
            {"Censor", "Event indicator (1=event, 0=right-censored)", InputKind::NumericColumn, false, "Optional censoring indicator", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"distribution", "Distribution", OptionKind::Enum, "Weibull", 0.0, 0.0, false,
             {"Weibull", "Lognormal", "Normal", "Exponential"}, "Parametric model"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"parameters", "Censored MLE Parameters", OutputKind::Table, true, {}},
            {"percentiles", "Estimated Quantiles", OutputKind::Table, true, {}},
            {"survival_plot", "Fitted Survival Function", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(const st::model::DataBook& databook,
                                          const ProcedureRequest& request,
                                          st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const auto* dcol = databook.resolve_column(request.input_str("Data"));
        if (!dcol || dcol->type == st::model::ColumnType::Text) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Invalid numeric Data column");
        }
        const std::string c_name = request.input_str("Censor");
        const st::model::Column* ccol = c_name.empty() ? nullptr : databook.resolve_column(c_name);

        std::vector<double> tvals;
        std::vector<int> events;
        std::size_t n_events = 0;
        for (std::size_t r = 0; r < dcol->size(); ++r) {
            if (request.is_row_excluded(r)) continue;
            const double v = dcol->as_double(r);
            if (!st::core::is_finite_data(v)) continue;
            int ev = 1;
            if (ccol && r < ccol->size()) {
                const double cv = ccol->as_double(r);
                if (st::core::is_finite_data(cv)) ev = (cv != 0.0) ? 1 : 0;
            }
            tvals.push_back(v);
            events.push_back(ev);
            if (ev == 1) ++n_events;
        }
        if (tvals.size() < 2 || n_events == 0) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need at least 2 observations and 1 uncensored event");
        }

        const auto dist = parse_dist_kind(request.option_str("distribution", "Weibull"));
        const auto stats = st::math::compute_summary_stats(tvals);
        const double nd = static_cast<double>(tvals.size());

        std::vector<double> params;
        std::vector<std::string> pnames;
        double ll = 0.0;

        if (dist == st::math::DistKind::Exponential) {
            double sum_t = 0.0;
            for (double v : tvals) {
                if (v < 0.0) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Exponential requires non-negative data");
                sum_t += v;
            }
            const double rate = static_cast<double>(n_events) / std::max(sum_t, 1e-12);
            params = {rate};
            pnames = {"rate"};
            ll = static_cast<double>(n_events) * std::log(rate) - rate * sum_t;
        } else if (dist == st::math::DistKind::Normal) {
            auto nll = [&](const std::vector<double>& th) {
                const double mu = th[0];
                const double sig = std::exp(th[1]);
                double sum = 0.0;
                for (std::size_t i = 0; i < tvals.size(); ++i) {
                    if (events[i] == 1) {
                        const double f = std::max(st::math::normal_pdf(tvals[i], mu, sig), 1e-300);
                        sum += std::log(f);
                    } else {
                        const double sf = std::max(1.0 - st::math::normal_cdf(tvals[i], mu, sig), 1e-300);
                        sum += std::log(sf);
                    }
                }
                return -sum;
            };
            const auto opt = st::math::nelder_mead(nll, {stats.mean, std::log(std::max(stats.stddev, 1e-4))}, 0.25, 1e-8, 1500);
            params = {opt.x[0], std::exp(opt.x[1])};
            pnames = {"mean", "std_dev"};
            ll = -opt.fval;
        } else if (dist == st::math::DistKind::Lognormal) {
            double sl = 0.0, sl2 = 0.0;
            for (double v : tvals) {
                if (v <= 0.0) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Lognormal requires positive times");
                const double lv = std::log(v);
                sl += lv;
                sl2 += lv * lv;
            }
            const double mu0 = sl / nd;
            const double sd0 = std::sqrt(std::max(sl2 / nd - mu0 * mu0, 1e-4));
            auto nll = [&](const std::vector<double>& th) {
                const double mu = th[0];
                const double sig = std::exp(th[1]);
                double sum = 0.0;
                for (std::size_t i = 0; i < tvals.size(); ++i) {
                    const std::vector<double> pp = {mu, sig};
                    if (events[i] == 1) {
                        sum += std::log(std::max(st::math::dist_pdf(st::math::DistKind::Lognormal, tvals[i], pp), 1e-300));
                    } else {
                        sum += std::log(std::max(1.0 - st::math::dist_cdf(st::math::DistKind::Lognormal, tvals[i], pp), 1e-300));
                    }
                }
                return -sum;
            };
            const auto opt = st::math::nelder_mead(nll, {mu0, std::log(sd0)}, 0.25, 1e-8, 1500);
            params = {opt.x[0], std::exp(opt.x[1])};
            pnames = {"mu_log", "sigma_log"};
            ll = -opt.fval;
        } else {
            for (double v : tvals) {
                if (v <= 0.0) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Weibull requires positive times");
            }
            auto nll = [&](const std::vector<double>& th) {
                const double shape = std::exp(th[0]);
                const double scale = std::exp(th[1]);
                double sum = 0.0;
                for (std::size_t i = 0; i < tvals.size(); ++i) {
                    if (events[i] == 1) {
                        const double f = std::max(st::math::weibull_pdf(tvals[i], shape, scale), 1e-300);
                        sum += std::log(f);
                    } else {
                        const double sf = std::max(1.0 - st::math::weibull_cdf(tvals[i], shape, scale), 1e-300);
                        sum += std::log(sf);
                    }
                }
                return -sum;
            };
            const auto opt = st::math::nelder_mead(nll, {std::log(1.5), std::log(std::max(stats.mean, 1e-4))}, 0.25, 1e-8, 1500);
            params = {std::exp(opt.x[0]), std::exp(opt.x[1])};
            pnames = {"shape", "scale"};
            ll = -opt.fval;
        }

        const double k = static_cast<double>(params.size());
        const double aic = 2.0 * k - 2.0 * ll;
        const double bic = k * std::log(nd) - 2.0 * ll;

        ProcedureOutput out;
        out.procedure_id = "CENSORED";
        out.title = "Censored MLE Fit (" + dist_kind_label(dist) + ") - " + dcol->name;
        out.scalars["log_likelihood"] = ll;
        out.scalars["aic"] = aic;
        out.scalars["bic"] = bic;
        out.scalars["events"] = static_cast<double>(n_events);
        out.scalars["censored"] = nd - static_cast<double>(n_events);
        for (std::size_t j = 0; j < params.size(); ++j) {
            out.scalars[pnames[j]] = params[j];
        }

        if (request.output_enabled("parameters")) {
            TableOutput t;
            t.key = "parameters";
            t.title = "Maximum Likelihood Estimates (" + dist_kind_label(dist) + ")";
            t.headers = {"Parameter", "Estimate"};
            for (std::size_t j = 0; j < params.size(); ++j) {
                t.rows.push_back({pnames[j], params[j]});
            }
            t.rows.push_back({"Total Observations", static_cast<std::int64_t>(tvals.size())});
            t.rows.push_back({"Uncensored Events", static_cast<std::int64_t>(n_events)});
            t.rows.push_back({"Right-Censored", static_cast<std::int64_t>(tvals.size() - n_events)});
            t.rows.push_back({"Log-Likelihood", ll});
            t.rows.push_back({"AIC", aic});
            t.rows.push_back({"BIC", bic});
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("percentiles")) {
            TableOutput t;
            t.key = "percentiles";
            t.title = "Estimated Distribution Quantiles";
            t.headers = {"Percent", "Quantile"};
            for (double pct : {1.0, 5.0, 10.0, 25.0, 50.0, 75.0, 90.0, 95.0, 99.0}) {
                t.rows.push_back({pct, st::math::dist_quantile(dist, pct / 100.0, params)});
            }
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("survival_plot")) {
            PlotSpec p;
            p.key = "survival_plot";
            p.title = "Fitted Survival Function S(t) - " + dist_kind_label(dist);
            p.kind = PlotKind::Line;
            p.x_label = dcol->name;
            p.y_label = "Survival Probability S(t)";
            PlotSeries s;
            s.name = dist_kind_label(dist);
            s.kind = PlotKind::Line;
            const double xmin = (dist == st::math::DistKind::Normal) ? stats.minimum : std::max(1e-6, stats.minimum * 0.5);
            const double xmax = std::max(stats.maximum * 1.15, xmin + 1.0);
            for (int i = 0; i < 100; ++i) {
                const double x = xmin + (xmax - xmin) * static_cast<double>(i) / 99.0;
                s.x.push_back(x);
                s.y.push_back(1.0 - st::math::dist_cdf(dist, x, params));
            }
            s.show_markers = false;
            s.show_line = true;
            s.color = palette_color(0);
            p.series.push_back(std::move(s));
            out.plots.push_back(std::move(p));
        }

        out.analysis_summary = "Fitted censored " + dist_kind_label(dist) + " (n=" + std::to_string(tvals.size()) +
                               ", events=" + std::to_string(n_events) + ", LL=" + fmt_num(ll) + ").";
        return out;
    }
};

// =============================================================================
//  15. CENSOREDONEVAR — Arbitrarily Censored / Kaplan-Meier Summary
// =============================================================================
class CensoredOneVarProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "CENSOREDONEVAR",
            "Distribution Fitting (Arbitrarily Censored)",
            "Describe/Distribution Fitting/Arbitrarily Censored Data",
            "Describe",
            "Kaplan-Meier nonparametric survival/CDF estimation with Greenwood standard errors, plus interval-censored Weibull and Lognormal MLE fitting.",
            "Distribution Fitting (Arbitrarily Censored Data).md",
            {"kaplan-meier", "interval-censored", "survival", "cdf"},
            {"KAPLANMEIER", "INTERVALCENSORED"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Lower/Exact time", InputKind::NumericColumn, true, "Observation time or lower interval bound", ""},
            {"Upper", "Upper bound (interval-censored, optional)", InputKind::NumericColumn, false, "Upper interval bound (NaN=right-censored)", ""},
            {"Censor", "Event indicator (1=event, 0=right-censored)", InputKind::NumericColumn, false, "Optional censoring indicator when Upper is omitted", ""}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"km_table", "Kaplan-Meier Survival Table", OutputKind::Table, true, {}},
            {"fits", "Weibull & Lognormal Fits", OutputKind::Table, true, {}},
            {"km_plot", "Kaplan-Meier Survival Curve", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(const st::model::DataBook& databook,
                                          const ProcedureRequest& request,
                                          st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const auto* lcol = databook.resolve_column(request.input_str("Data"));
        if (!lcol || lcol->type == st::model::ColumnType::Text) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Invalid numeric Data column");
        }
        const std::string uname = request.input_str("Upper");
        const std::string cname = request.input_str("Censor");
        const st::model::Column* ucol = uname.empty() ? nullptr : databook.resolve_column(uname);
        const st::model::Column* ccol = cname.empty() ? nullptr : databook.resolve_column(cname);

        struct Obs { double lo; double hi; bool exact; bool right; bool left; };
        std::vector<Obs> obs;
        for (std::size_t r = 0; r < lcol->size(); ++r) {
            if (request.is_row_excluded(r)) continue;
            const double lo = lcol->as_double(r);
            const bool lo_ok = st::core::is_finite_data(lo);
            if (ucol) {
                const double hi = (r < ucol->size()) ? ucol->as_double(r) : std::numeric_limits<double>::quiet_NaN();
                const bool hi_ok = st::core::is_finite_data(hi);
                if (!lo_ok && !hi_ok) continue;
                if (lo_ok && hi_ok && std::abs(hi - lo) < 1e-12) obs.push_back({lo, hi, true, false, false});
                else if (lo_ok && hi_ok && hi > lo) obs.push_back({lo, hi, false, false, false});
                else if (lo_ok && !hi_ok) obs.push_back({lo, lo, false, true, false});
                else if (!lo_ok && hi_ok) obs.push_back({0.0, hi, false, false, true});
            } else {
                if (!lo_ok) continue;
                int ev = 1;
                if (ccol && r < ccol->size()) {
                    const double cv = ccol->as_double(r);
                    if (st::core::is_finite_data(cv)) ev = (cv != 0.0) ? 1 : 0;
                }
                obs.push_back({lo, lo, ev == 1, ev == 0, false});
            }
        }
        if (obs.size() < 2) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "At least 2 valid observations required");
        }

        // Kaplan-Meier using midpoints for intervals
        struct KmPoint { double t; int ev; };
        std::vector<KmPoint> pts;
        for (const auto& o : obs) {
            if (o.exact) pts.push_back({o.lo, 1});
            else if (o.right) pts.push_back({o.lo, 0});
            else pts.push_back({0.5 * (o.lo + o.hi), 1});
        }
        std::sort(pts.begin(), pts.end(), [](const KmPoint& a, const KmPoint& b) { return a.t < b.t; });

        std::map<double, std::pair<std::size_t, std::size_t>> at_t;  // (events, censored)
        for (const auto& pt : pts) {
            if (pt.ev == 1) ++at_t[pt.t].first;
            else ++at_t[pt.t].second;
        }

        std::size_t n_risk = pts.size();
        double surv = 1.0;
        double greenwood_sum = 0.0;
        double median_surv = std::numeric_limits<double>::quiet_NaN();

        TableOutput km_tbl;
        km_tbl.key = "km_table";
        km_tbl.title = "Kaplan-Meier Survival & CDF Table";
        km_tbl.headers = {"Time", "At Risk", "Events", "Censored", "Survival S(t)", "CDF F(t)", "Greenwood SE"};

        std::vector<double> plot_t = {0.0}, plot_s = {1.0};
        for (const auto& [t, dc] : at_t) {
            const auto d = dc.first;
            const auto c = dc.second;
            if (d > 0) {
                surv *= (1.0 - static_cast<double>(d) / static_cast<double>(n_risk));
                if (n_risk > d) {
                    greenwood_sum += static_cast<double>(d) / (static_cast<double>(n_risk) * static_cast<double>(n_risk - d));
                }
                const double se = surv * std::sqrt(greenwood_sum);
                km_tbl.rows.push_back({
                    t, static_cast<std::int64_t>(n_risk), static_cast<std::int64_t>(d),
                    static_cast<std::int64_t>(c), surv, 1.0 - surv, se
                });
                plot_t.push_back(t);
                plot_s.push_back(surv);
                if (!std::isfinite(median_surv) && surv <= 0.5) median_surv = t;
            }
            n_risk -= (d + c);
        }

        // Parametric Weibull & Lognormal fits for positive data
        bool all_pos = true;
        double mean_t = 0.0;
        for (const auto& o : obs) {
            const double rep = o.left ? o.hi : o.lo;
            if (rep <= 0.0) { all_pos = false; break; }
            mean_t += rep;
        }
        mean_t /= static_cast<double>(obs.size());

        TableOutput fits_tbl;
        fits_tbl.key = "fits";
        fits_tbl.title = "Parametric Summary Fits";
        fits_tbl.headers = {"Distribution", "Param 1", "Param 2", "Log-Likelihood", "AIC"};
        if (all_pos && mean_t > 0.0) {
            auto fit_model = [&](st::math::DistKind dk, const std::string& label, const std::vector<double>& init) {
                auto nll = [&](const std::vector<double>& th) {
                    const double p1 = (dk == st::math::DistKind::Weibull) ? std::exp(th[0]) : th[0];
                    const double p2 = std::exp(th[1]);
                    const std::vector<double> pp = {p1, p2};
                    double sum = 0.0;
                    for (const auto& o : obs) {
                        double pr = 1e-300;
                        if (o.exact) pr = st::math::dist_pdf(dk, o.lo, pp);
                        else if (o.right) pr = 1.0 - st::math::dist_cdf(dk, o.lo, pp);
                        else if (o.left) pr = st::math::dist_cdf(dk, o.hi, pp);
                        else pr = st::math::dist_cdf(dk, o.hi, pp) - st::math::dist_cdf(dk, o.lo, pp);
                        sum += std::log(std::max(pr, 1e-300));
                    }
                    return -sum;
                };
                const auto opt = st::math::nelder_mead(nll, init, 0.25, 1e-7, 1200);
                const double p1 = (dk == st::math::DistKind::Weibull) ? std::exp(opt.x[0]) : opt.x[0];
                const double p2 = std::exp(opt.x[1]);
                const double ll = -opt.fval;
                fits_tbl.rows.push_back({label, p1, p2, ll, 4.0 - 2.0 * ll});
            };
            fit_model(st::math::DistKind::Weibull, "Weibull (shape, scale)", {std::log(1.5), std::log(mean_t)});
            fit_model(st::math::DistKind::Lognormal, "Lognormal (mu, sigma)", {std::log(mean_t), std::log(0.7)});
        } else {
            fits_tbl.summary_text = "Parametric Weibull/Lognormal fits require strictly positive times.";
        }

        ProcedureOutput out;
        out.procedure_id = "CENSOREDONEVAR";
        out.title = "Arbitrarily Censored / Kaplan-Meier Analysis - " + lcol->name;
        out.scalars["n"] = static_cast<double>(obs.size());
        out.scalars["final_survival"] = surv;
        if (std::isfinite(median_surv)) out.scalars["median_survival"] = median_surv;

        if (request.output_enabled("km_table")) out.tables.push_back(std::move(km_tbl));
        if (request.output_enabled("fits")) out.tables.push_back(std::move(fits_tbl));
        if (request.output_enabled("km_plot")) {
            PlotSpec p;
            p.key = "km_plot";
            p.title = "Kaplan-Meier Survival Curve - " + lcol->name;
            p.kind = PlotKind::Line;
            p.x_label = lcol->name;
            p.y_label = "Survival Probability S(t)";
            PlotSeries s;
            s.name = "Kaplan-Meier";
            s.kind = PlotKind::Line;
            s.x = plot_t;
            s.y = plot_s;
            s.show_line = true;
            s.show_markers = true;
            s.color = palette_color(0);
            p.series.push_back(std::move(s));
            out.plots.push_back(std::move(p));
        }

        out.analysis_summary = "n = " + std::to_string(obs.size()) + ", final S(t) = " + fmt_num(surv, 4) +
                               (std::isfinite(median_surv) ? (", median = " + fmt_num(median_surv)) : std::string("")) + ".";
        return out;
    }
};

// =============================================================================
//  16. MIXTURE_UNIV — 2-Component Univariate Gaussian EM Mixture
// =============================================================================
class MixtureUnivProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "MIXTURE_UNIV",
            "Univariate Mixture Distribution Fit",
            "Describe/Distribution Fitting/Univariate Mixture",
            "Describe",
            "Fits a 2-component Gaussian mixture model via the EM algorithm, reporting component weights, means, SDs, log-likelihood, AIC, BIC, and density overlay plot.",
            "Distribution Fitting (Univariate Mixture Distributions).md",
            {"mixture", "em", "bimodal", "gaussian"},
            {"GAUSSIANMIXTURE", "GMM1D"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Data", InputKind::NumericColumn, true, "Numeric column", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"max_iter", "Maximum EM iterations", OptionKind::Int, 200, 10.0, 2000.0, true, {}, "Max EM iterations"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"components", "Mixture Components", OutputKind::Table, true, {}},
            {"fit", "Model Fit Comparison", OutputKind::Table, true, {}},
            {"plot", "Histogram & Mixture Density Overlay", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(const st::model::DataBook& databook,
                                          const ProcedureRequest& request,
                                          st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const auto data_res = extract_numeric_column(databook, request, request.input_str("Data"));
        if (!data_res) return data_res.error();
        const auto sorted = st::math::clean_and_sort(data_res->values);
        const std::size_t n = sorted.size();
        if (n < 6) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "At least 6 observations required for 2-component mixture");
        }
        const auto stats = st::math::compute_summary_stats(sorted);
        const double nd = static_cast<double>(n);
        const int max_iter = request.option_int("max_iter", 200);

        // Initialize at Q1 / Q3
        double w1 = 0.5, w2 = 0.5;
        double mu1 = stats.q1, mu2 = stats.q3;
        if (std::abs(mu2 - mu1) < 1e-9) {
            mu1 = stats.mean - 0.5 * stats.stddev;
            mu2 = stats.mean + 0.5 * stats.stddev;
        }
        double s1 = std::max(stats.stddev * 0.5, 1e-4);
        double s2 = std::max(stats.stddev * 0.5, 1e-4);

        double ll_prev = -std::numeric_limits<double>::infinity();
        double ll = ll_prev;
        int iters = 0;
        std::vector<double> r1(n, 0.5);

        for (int it = 0; it < max_iter; ++it) {
            ++iters;
            ll = 0.0;
            double sum_r1 = 0.0, sum_r2 = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                const double lp1 = std::log(std::max(w1, 1e-12)) + log_normal_pdf(sorted[i], mu1, s1);
                const double lp2 = std::log(std::max(w2, 1e-12)) + log_normal_pdf(sorted[i], mu2, s2);
                const double m = std::max(lp1, lp2);
                const double e1 = std::exp(lp1 - m);
                const double e2 = std::exp(lp2 - m);
                const double den = e1 + e2;
                r1[i] = e1 / den;
                sum_r1 += r1[i];
                sum_r2 += 1.0 - r1[i];
                ll += m + std::log(den);
            }
            sum_r1 = std::max(sum_r1, 1e-9);
            sum_r2 = std::max(sum_r2, 1e-9);
            w1 = sum_r1 / nd;
            w2 = sum_r2 / nd;
            double nmu1 = 0.0, nmu2 = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                nmu1 += r1[i] * sorted[i];
                nmu2 += (1.0 - r1[i]) * sorted[i];
            }
            mu1 = nmu1 / sum_r1;
            mu2 = nmu2 / sum_r2;
            double v1 = 0.0, v2 = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                const double d1 = sorted[i] - mu1;
                const double d2 = sorted[i] - mu2;
                v1 += r1[i] * d1 * d1;
                v2 += (1.0 - r1[i]) * d2 * d2;
            }
            s1 = std::sqrt(std::max(v1 / sum_r1, 1e-8 * std::max(stats.variance, 1.0)));
            s2 = std::sqrt(std::max(v2 / sum_r2, 1e-8 * std::max(stats.variance, 1.0)));
            if (std::abs(ll - ll_prev) < 1e-8 * (1.0 + std::abs(ll))) break;
            ll_prev = ll;
        }

        if (mu1 > mu2) {
            std::swap(w1, w2);
            std::swap(mu1, mu2);
            std::swap(s1, s2);
        }

        // Single normal comparison
        double ll_single = 0.0;
        for (double v : sorted) ll_single += log_normal_pdf(v, stats.mean, std::max(stats.stddev, 1e-6));
        const double bic_single = 2.0 * std::log(nd) - 2.0 * ll_single;
        const double aic_mix = 2.0 * 5.0 - 2.0 * ll;
        const double bic_mix = 5.0 * std::log(nd) - 2.0 * ll;

        ProcedureOutput out;
        out.procedure_id = "MIXTURE_UNIV";
        out.title = "Univariate 2-Component Gaussian Mixture - " + data_res->name;
        out.scalars["w1"] = w1;
        out.scalars["w2"] = w2;
        out.scalars["mu1"] = mu1;
        out.scalars["mu2"] = mu2;
        out.scalars["sigma1"] = s1;
        out.scalars["sigma2"] = s2;
        out.scalars["log_likelihood"] = ll;
        out.scalars["aic"] = aic_mix;
        out.scalars["bic"] = bic_mix;
        out.scalars["bic_single"] = bic_single;
        out.scalars["iterations"] = static_cast<double>(iters);

        if (request.output_enabled("components")) {
            TableOutput t;
            t.key = "components";
            t.title = "Estimated Mixture Components (EM, " + std::to_string(iters) + " iter)";
            t.headers = {"Component", "Weight (pi)", "Mean", "Std. Dev."};
            t.rows = {
                {"Component 1", w1, mu1, s1},
                {"Component 2", w2, mu2, s2}
            };
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("fit")) {
            TableOutput t;
            t.key = "fit";
            t.title = "Model Fit Comparison";
            t.headers = {"Model", "Params", "Log-Likelihood", "AIC", "BIC"};
            t.rows = {
                {"1-Component Normal", static_cast<std::int64_t>(2), ll_single, 4.0 - 2.0 * ll_single, bic_single},
                {"2-Component Mixture", static_cast<std::int64_t>(5), ll, aic_mix, bic_mix}
            };
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("plot")) {
            const auto hist = st::math::compute_histogram(sorted, 0);
            const double inv_area = (hist.bin_width > 0.0) ? 1.0 / (nd * hist.bin_width) : 1.0;
            PlotSpec p;
            p.key = "plot";
            p.title = "2-Component Gaussian Mixture Overlay - " + data_res->name;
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
            hs.color = "#94A3B8";
            p.series.push_back(std::move(hs));

            PlotSeries c1, c2, cmix;
            c1.name = "Component 1"; c1.kind = PlotKind::Line; c1.show_markers = false; c1.show_line = true; c1.color = palette_color(0); c1.line_style = "dash";
            c2.name = "Component 2"; c2.kind = PlotKind::Line; c2.show_markers = false; c2.show_line = true; c2.color = palette_color(2); c2.line_style = "dash";
            cmix.name = "Mixture PDF"; cmix.kind = PlotKind::Line; cmix.show_markers = false; cmix.show_line = true; cmix.color = "#DC2626";
            const double xlo = sorted.front(), xhi = sorted.back();
            for (int i = 0; i < 120; ++i) {
                const double x = xlo + (xhi - xlo) * static_cast<double>(i) / 119.0;
                const double d1 = w1 * st::math::normal_pdf(x, mu1, s1);
                const double d2 = w2 * st::math::normal_pdf(x, mu2, s2);
                c1.x.push_back(x); c1.y.push_back(d1);
                c2.x.push_back(x); c2.y.push_back(d2);
                cmix.x.push_back(x); cmix.y.push_back(d1 + d2);
            }
            p.series.push_back(std::move(c1));
            p.series.push_back(std::move(c2));
            p.series.push_back(std::move(cmix));
            out.plots.push_back(std::move(p));
        }

        out.analysis_summary = "Component 1: w=" + fmt_num(w1, 3) + ", mu=" + fmt_num(mu1, 4) +
                               ", sd=" + fmt_num(s1, 4) + " | Component 2: w=" + fmt_num(w2, 3) +
                               ", mu=" + fmt_num(mu2, 4) + ", sd=" + fmt_num(s2, 4) + " (BIC=" + fmt_num(bic_mix) + ").";
        return out;
    }
};

// =============================================================================
//  17. MIXTURE_BIV — 2-Component Bivariate Gaussian EM Fit
// =============================================================================
class MixtureBivProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "MIXTURE_BIV",
            "Bivariate Mixture Distribution Fit",
            "Describe/Distribution Fitting/Bivariate Mixture",
            "Describe",
            "Fits a 2-component bivariate Gaussian mixture model on (X, Y) via the EM algorithm.",
            "Distribution Fitting (Bivariate Mixture Distributions).md",
            {"mixture", "bivariate", "em", "gmm"},
            {"GMM2D"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"X", "X variable", InputKind::NumericColumn, true, "First numeric variable", ""},
            {"Y", "Y variable", InputKind::NumericColumn, true, "Second numeric variable", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"max_iter", "Maximum EM iterations", OptionKind::Int, 200, 10.0, 2000.0, true, {}, "Max EM iterations"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"components", "Bivariate Components", OutputKind::Table, true, {}},
            {"plot", "Clustered Scatterplot", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(const st::model::DataBook& databook,
                                          const ProcedureRequest& request,
                                          st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const auto md_res = extract_multi_numeric(databook, request, {request.input_str("X"), request.input_str("Y")});
        if (!md_res) return md_res.error();
        const auto& md = *md_res;
        const std::size_t n = md.row_indices.size();
        if (n < 8) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "At least 8 complete pairs required");
        }
        const double nd = static_cast<double>(n);
        const int max_iter = request.option_int("max_iter", 200);

        Eigen::Vector2d mu1, mu2;
        const auto sx = st::math::compute_summary_stats(md.cols[0]);
        const auto sy = st::math::compute_summary_stats(md.cols[1]);
        mu1 << sx.q1, sy.q1;
        mu2 << sx.q3, sy.q3;
        Eigen::Matrix2d cov1 = Eigen::Matrix2d::Zero();
        cov1(0, 0) = std::max(sx.variance * 0.5, 1e-4);
        cov1(1, 1) = std::max(sy.variance * 0.5, 1e-4);
        Eigen::Matrix2d cov2 = cov1;
        double w1 = 0.5, w2 = 0.5;
        const double reg_x = 1e-6 * std::max(sx.variance, 1.0);
        const double reg_y = 1e-6 * std::max(sy.variance, 1.0);

        auto log_mvn2 = [](double x, double y, const Eigen::Vector2d& mu, const Eigen::Matrix2d& cov) -> double {
            const double det = std::max(cov.determinant(), 1e-24);
            const Eigen::Vector2d d(x - mu(0), y - mu(1));
            const double quad = d.transpose() * cov.inverse() * d;
            return -std::log(2.0 * kPi) - 0.5 * std::log(det) - 0.5 * quad;
        };

        std::vector<double> r1(n, 0.5);
        double ll_prev = -std::numeric_limits<double>::infinity();
        double ll = ll_prev;
        int iters = 0;

        for (int it = 0; it < max_iter; ++it) {
            ++iters;
            ll = 0.0;
            double sr1 = 0.0, sr2 = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                const double lp1 = std::log(std::max(w1, 1e-12)) + log_mvn2(md.cols[0][i], md.cols[1][i], mu1, cov1);
                const double lp2 = std::log(std::max(w2, 1e-12)) + log_mvn2(md.cols[0][i], md.cols[1][i], mu2, cov2);
                const double m = std::max(lp1, lp2);
                const double e1 = std::exp(lp1 - m);
                const double e2 = std::exp(lp2 - m);
                r1[i] = e1 / (e1 + e2);
                sr1 += r1[i];
                sr2 += 1.0 - r1[i];
                ll += m + std::log(e1 + e2);
            }
            sr1 = std::max(sr1, 1e-9);
            sr2 = std::max(sr2, 1e-9);
            w1 = sr1 / nd;
            w2 = sr2 / nd;

            mu1.setZero(); mu2.setZero();
            for (std::size_t i = 0; i < n; ++i) {
                const Eigen::Vector2d pt(md.cols[0][i], md.cols[1][i]);
                mu1 += r1[i] * pt;
                mu2 += (1.0 - r1[i]) * pt;
            }
            mu1 /= sr1;
            mu2 /= sr2;

            cov1.setZero(); cov2.setZero();
            for (std::size_t i = 0; i < n; ++i) {
                const Eigen::Vector2d d1(md.cols[0][i] - mu1(0), md.cols[1][i] - mu1(1));
                const Eigen::Vector2d d2(md.cols[0][i] - mu2(0), md.cols[1][i] - mu2(1));
                cov1 += r1[i] * (d1 * d1.transpose());
                cov2 += (1.0 - r1[i]) * (d2 * d2.transpose());
            }
            cov1 /= sr1; cov2 /= sr2;
            cov1(0, 0) += reg_x; cov1(1, 1) += reg_y;
            cov2(0, 0) += reg_x; cov2(1, 1) += reg_y;

            if (std::abs(ll - ll_prev) < 1e-7 * (1.0 + std::abs(ll))) break;
            ll_prev = ll;
        }

        const double bic = 11.0 * std::log(nd) - 2.0 * ll;
        const double corr1 = cov1(0, 1) / std::sqrt(cov1(0, 0) * cov1(1, 1));
        const double corr2 = cov2(0, 1) / std::sqrt(cov2(0, 0) * cov2(1, 1));

        ProcedureOutput out;
        out.procedure_id = "MIXTURE_BIV";
        out.title = "Bivariate 2-Component Gaussian Mixture";
        out.scalars["w1"] = w1;
        out.scalars["w2"] = w2;
        out.scalars["log_likelihood"] = ll;
        out.scalars["bic"] = bic;
        out.scalars["iterations"] = static_cast<double>(iters);

        if (request.output_enabled("components")) {
            TableOutput t;
            t.key = "components";
            t.title = "Estimated Bivariate Components (EM, " + std::to_string(iters) + " iter)";
            t.headers = {"Component", "Weight", "Mean X", "Mean Y", "SD X", "SD Y", "Corr(X,Y)"};
            t.rows = {
                {"Component 1", w1, mu1(0), mu1(1), std::sqrt(cov1(0, 0)), std::sqrt(cov1(1, 1)), corr1},
                {"Component 2", w2, mu2(0), mu2(1), std::sqrt(cov2(0, 0)), std::sqrt(cov2(1, 1)), corr2}
            };
            t.footnotes.push_back("Log-likelihood = " + fmt_num(ll) + ", BIC = " + fmt_num(bic));
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("plot")) {
            PlotSpec p;
            p.key = "plot";
            p.title = "Bivariate Mixture Assignment: " + md.names[0] + " vs " + md.names[1];
            p.kind = PlotKind::Scatter;
            p.x_label = md.names[0];
            p.y_label = md.names[1];
            PlotSeries s1, s2;
            s1.name = "Component 1"; s1.kind = PlotKind::Scatter; s1.color = palette_color(0);
            s2.name = "Component 2"; s2.kind = PlotKind::Scatter; s2.color = palette_color(1);
            for (std::size_t i = 0; i < n; ++i) {
                if (r1[i] >= 0.5) {
                    s1.x.push_back(md.cols[0][i]);
                    s1.y.push_back(md.cols[1][i]);
                } else {
                    s2.x.push_back(md.cols[0][i]);
                    s2.y.push_back(md.cols[1][i]);
                }
            }
            p.series.push_back(std::move(s1));
            p.series.push_back(std::move(s2));
            out.plots.push_back(std::move(p));
        }

        out.analysis_summary = "Fitted 2-component bivariate Gaussian mixture (LL = " + fmt_num(ll) + ", BIC = " + fmt_num(bic) + ").";
        return out;
    }
};

// =============================================================================
//  18. MIXTURE_NONNORM — 2-Component Non-Normal (Lognormal/Weibull) EM Mixture
// =============================================================================
class MixtureNonNormProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "MIXTURE_NONNORM",
            "Non-Normal Mixture Distribution Fit",
            "Describe/Distribution Fitting/Non-Normal Mixture",
            "Describe",
            "Fits a 2-component Lognormal or Weibull mixture distribution via EM optimization with BIC and density overlay plot.",
            "Distribution Fitting (Non-Normal Mixture Distributions).md",
            {"mixture", "lognormal", "weibull", "em"},
            {"NONNORMMIXTURE"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Data", InputKind::NumericColumn, true, "Strictly positive numeric column", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"distribution", "Component distribution", OptionKind::Enum, "Lognormal", 0.0, 0.0, false,
             {"Lognormal", "Weibull"}, "Component family"},
            {"max_iter", "Maximum EM iterations", OptionKind::Int, 100, 10.0, 500.0, true, {}, "Max EM iterations"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"components", "Mixture Components", OutputKind::Table, true, {}},
            {"plot", "Histogram & Mixture Overlay", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(const st::model::DataBook& databook,
                                          const ProcedureRequest& request,
                                          st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const auto data_res = extract_numeric_column(databook, request, request.input_str("Data"));
        if (!data_res) return data_res.error();
        const auto sorted = st::math::clean_and_sort(data_res->values);
        const std::size_t n = sorted.size();
        if (n < 6 || sorted.front() <= 0.0) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "Non-normal mixture requires at least 6 strictly positive observations");
        }
        const double nd = static_cast<double>(n);
        const int max_iter = request.option_int("max_iter", 100);
        const auto dk = parse_dist_kind(request.option_str("distribution", "Lognormal"));
        const bool is_weibull = (dk == st::math::DistKind::Weibull);

        double w1 = 0.5, w2 = 0.5;
        double p1a = 0.0, p1b = 1.0, p2a = 0.0, p2b = 1.0;
        std::string n1, n2;
        double ll = 0.0;
        int iters = 0;

        if (!is_weibull) {
            n1 = "mu_log"; n2 = "sigma_log";
            std::vector<double> lx(n);
            for (std::size_t i = 0; i < n; ++i) lx[i] = std::log(sorted[i]);
            const auto sl = st::math::compute_summary_stats(lx);
            p1a = sl.q1; p2a = sl.q3;
            p1b = std::max(sl.stddev * 0.5, 0.05);
            p2b = p1b;
            std::vector<double> r1(n, 0.5);
            double ll_prev = -std::numeric_limits<double>::infinity();
            for (int it = 0; it < max_iter; ++it) {
                ++iters;
                ll = 0.0;
                double sr1 = 0.0, sr2 = 0.0;
                for (std::size_t i = 0; i < n; ++i) {
                    const double lp1 = std::log(std::max(w1, 1e-12)) + log_normal_pdf(lx[i], p1a, p1b) - lx[i];
                    const double lp2 = std::log(std::max(w2, 1e-12)) + log_normal_pdf(lx[i], p2a, p2b) - lx[i];
                    const double m = std::max(lp1, lp2);
                    const double e1 = std::exp(lp1 - m), e2 = std::exp(lp2 - m);
                    r1[i] = e1 / (e1 + e2);
                    sr1 += r1[i]; sr2 += 1.0 - r1[i];
                    ll += m + std::log(e1 + e2);
                }
                sr1 = std::max(sr1, 1e-9); sr2 = std::max(sr2, 1e-9);
                w1 = sr1 / nd; w2 = sr2 / nd;
                double m1 = 0.0, m2 = 0.0;
                for (std::size_t i = 0; i < n; ++i) { m1 += r1[i] * lx[i]; m2 += (1.0 - r1[i]) * lx[i]; }
                p1a = m1 / sr1; p2a = m2 / sr2;
                double v1 = 0.0, v2 = 0.0;
                for (std::size_t i = 0; i < n; ++i) {
                    const double d1 = lx[i] - p1a, d2 = lx[i] - p2a;
                    v1 += r1[i] * d1 * d1;
                    v2 += (1.0 - r1[i]) * d2 * d2;
                }
                p1b = std::sqrt(std::max(v1 / sr1, 1e-6));
                p2b = std::sqrt(std::max(v2 / sr2, 1e-6));
                if (std::abs(ll - ll_prev) < 1e-7 * (1.0 + std::abs(ll))) break;
                ll_prev = ll;
            }
        } else {
            n1 = "shape"; n2 = "scale";
            const auto stats = st::math::compute_summary_stats(sorted);
            p1a = 2.0; p1b = std::max(stats.q1, 1e-3);
            p2a = 2.0; p2b = std::max(stats.q3, 1e-3);
            std::vector<double> r1(n, 0.5);
            double ll_prev = -std::numeric_limits<double>::infinity();
            for (int it = 0; it < std::min(max_iter, 60); ++it) {
                ++iters;
                ll = 0.0;
                double sr1 = 0.0, sr2 = 0.0;
                for (std::size_t i = 0; i < n; ++i) {
                    const double f1 = std::max(st::math::weibull_pdf(sorted[i], p1a, p1b), 1e-300);
                    const double f2 = std::max(st::math::weibull_pdf(sorted[i], p2a, p2b), 1e-300);
                    const double t1 = std::max(w1, 1e-12) * f1;
                    const double t2 = std::max(w2, 1e-12) * f2;
                    const double den = t1 + t2;
                    r1[i] = t1 / den;
                    sr1 += r1[i]; sr2 += 1.0 - r1[i];
                    ll += std::log(std::max(den, 1e-300));
                }
                w1 = std::max(sr1, 1e-9) / nd;
                w2 = std::max(sr2, 1e-9) / nd;

                auto fit_w_comp = [&](bool first, double a0, double b0) {
                    auto wnll = [&](const std::vector<double>& th) {
                        const double k = std::exp(th[0]);
                        const double sc = std::exp(th[1]);
                        double s = 0.0;
                        for (std::size_t i = 0; i < n; ++i) {
                            const double wt = first ? r1[i] : (1.0 - r1[i]);
                            if (wt < 1e-9) continue;
                            s += wt * std::log(std::max(st::math::weibull_pdf(sorted[i], k, sc), 1e-300));
                        }
                        return -s;
                    };
                    return st::math::nelder_mead(wnll, {std::log(std::max(a0, 0.1)), std::log(std::max(b0, 1e-4))}, 0.2, 1e-5, 250);
                };
                const auto o1 = fit_w_comp(true, p1a, p1b);
                const auto o2 = fit_w_comp(false, p2a, p2b);
                p1a = std::exp(o1.x[0]); p1b = std::exp(o1.x[1]);
                p2a = std::exp(o2.x[0]); p2b = std::exp(o2.x[1]);
                if (std::abs(ll - ll_prev) < 1e-6 * (1.0 + std::abs(ll))) break;
                ll_prev = ll;
            }
        }

        const double bic = 5.0 * std::log(nd) - 2.0 * ll;
        const st::math::DistKind fit_dk = is_weibull ? st::math::DistKind::Weibull : st::math::DistKind::Lognormal;
        const std::string label = is_weibull ? "Weibull" : "Lognormal";

        ProcedureOutput out;
        out.procedure_id = "MIXTURE_NONNORM";
        out.title = "Non-Normal 2-Component " + label + " Mixture - " + data_res->name;
        out.scalars["w1"] = w1;
        out.scalars["w2"] = w2;
        out.scalars["log_likelihood"] = ll;
        out.scalars["bic"] = bic;
        out.scalars["iterations"] = static_cast<double>(iters);

        if (request.output_enabled("components")) {
            TableOutput t;
            t.key = "components";
            t.title = label + " Mixture Components";
            t.headers = {"Component", "Weight", n1, n2};
            t.rows = {
                {"Component 1", w1, p1a, p1b},
                {"Component 2", w2, p2a, p2b}
            };
            t.footnotes.push_back("Log-likelihood = " + fmt_num(ll) + ", BIC = " + fmt_num(bic));
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("plot")) {
            const auto hist = st::math::compute_histogram(sorted, 0);
            const double inv_area = (hist.bin_width > 0.0) ? 1.0 / (nd * hist.bin_width) : 1.0;
            PlotSpec p;
            p.key = "plot";
            p.title = label + " Mixture Overlay - " + data_res->name;
            p.kind = PlotKind::Histogram;
            p.x_label = data_res->name;
            p.y_label = "Density";
            PlotSeries hs;
            hs.name = "Histogram"; hs.kind = PlotKind::Histogram; hs.x = hist.midpoints;
            for (std::size_t c : hist.counts) hs.y.push_back(static_cast<double>(c) * inv_area);
            hs.lower.assign(hist.edges.begin(), hist.edges.end() - 1);
            hs.upper.assign(hist.edges.begin() + 1, hist.edges.end());
            hs.color = "#94A3B8";
            p.series.push_back(std::move(hs));

            PlotSeries cmix;
            cmix.name = label + " Mixture"; cmix.kind = PlotKind::Line; cmix.show_markers = false; cmix.show_line = true; cmix.color = "#DC2626";
            const double xlo = sorted.front(), xhi = sorted.back();
            for (int i = 0; i < 120; ++i) {
                const double x = xlo + (xhi - xlo) * static_cast<double>(i) / 119.0;
                const double d = w1 * st::math::dist_pdf(fit_dk, x, {p1a, p1b}) +
                                 w2 * st::math::dist_pdf(fit_dk, x, {p2a, p2b});
                cmix.x.push_back(x);
                cmix.y.push_back(d);
            }
            p.series.push_back(std::move(cmix));
            out.plots.push_back(std::move(p));
        }

        out.analysis_summary = "Fitted 2-component " + label + " mixture (LL = " + fmt_num(ll) + ", BIC = " + fmt_num(bic) + ").";
        return out;
    }
};

}  // namespace

void register_dist_describe_procedures(ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<OutliersProcedure>());
    registry.register_procedure(std::make_shared<ToleranceProcedure>());
    registry.register_procedure(std::make_shared<ToleranceLimsProcedure>());
    registry.register_procedure(std::make_shared<DistFitProcedure>());
    registry.register_procedure(std::make_shared<CensoredProcedure>());
    registry.register_procedure(std::make_shared<CensoredOneVarProcedure>());
    registry.register_procedure(std::make_shared<MixtureUnivProcedure>());
    registry.register_procedure(std::make_shared<MixtureBivProcedure>());
    registry.register_procedure(std::make_shared<MixtureNonNormProcedure>());
}

}  // namespace st::proc
