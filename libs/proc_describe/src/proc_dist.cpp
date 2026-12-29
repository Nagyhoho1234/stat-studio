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
            {"modz_threshold", "Modified Z threshold", OptionKind::Double, 3.5, 1.5, 6.0, true, {}, "Threshold for MAD-based modified Z-score"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"tests", "Outlier Hypothesis Tests (Grubbs, Dixon)", OutputKind::Table, true, {}},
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

        out.saveable_columns.push_back({"is_outlier", st::model::Column::make_numeric("OUTLIER_" + col.name, std::move(flag_col))});
        out.saveable_columns.push_back({"mod_z", st::model::Column::make_numeric("MODZ_" + col.name, std::move(mz_col))});
        out.analysis_summary = std::to_string(out.scalars["total_flagged"] > 0 ? static_cast<std::size_t>(out.scalars["total_flagged"]) : 0) +
                               " observation(s) flagged" +
                               (grubbs.valid ? "; Grubbs G = " + fmt_num(grubbs.g_stat) + " (p = " + fmt_num(grubbs.p_value) + ")."
                                             : std::string("; Grubbs' test not computable."));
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
            {"confidence_level", "Confidence level (%)", OptionKind::Double, nullptr, 50.0, 99.99, true, {}, "Confidence level gamma; blank = system preference"},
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
            p.ref_lines.push_back({false, lower_value, "LTL", "#DC2626", "dash"});
            p.ref_lines.push_back({false, tol.upper_value, "UTL", "#DC2626", "dash"});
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
            {"parameters", "Fitted Parameters", OutputKind::Table, true, {}},
            {"pdf_plot", "Histogram & Fitted PDF", OutputKind::Plot, true, {}},
            {"qq_plot", "Q-Q Plot", OutputKind::Plot, true, {}}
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
        if (auto err = require_variation(sorted, data_res->name)) return *err;
        const std::string chosen = request.option_str("distribution", "Auto");
        const bool automatic = to_lower_ascii(chosen) == "auto";
        const auto target = automatic ? std::nullopt : parse_dist_kind(chosen);
        if (!automatic && !target) {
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

        std::vector<st::math::DistFitResult> fits;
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
        if (target && std::find(candidates.begin(), candidates.end(), *target) == candidates.end()) {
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
        if (target) {
            for (std::size_t i = 0; i < fits.size(); ++i) {
                if (fits[i].kind == *target) { best_idx = i; break; }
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
                    fits[i].ks_stat,
                    fits[i].ks_pvalue,
                    fits[i].ad_stat,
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
            t.rows.push_back({"KS Statistic", best.ks_stat});
            t.rows.push_back({"KS P-Value", best.ks_pvalue});
            t.rows.push_back({"Anderson-Darling A^2", best.ad_stat});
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

        out.analysis_summary = (target ? "Selected distribution: " : "Best fit by AIC: ") + best.name + " (LL = " + fmt_num(best.log_likelihood) +
                               ", AIC = " + fmt_num(best.aic) + ", KS p = " + fmt_num(best.ks_pvalue) + ").";
        return out;
    }
};

// =============================================================================
//  14. CENSORED — Censored MLE Distribution Fitting
// =============================================================================
constexpr const char* kCensorDescription =
    "0 = uncensored, 1 = right-censored, -1 = left-censored (see the CensorCoding option)";

std::string left_out_note(std::size_t count) {
    return "Rows omitted because of missing values: " + std::to_string(count);
}

class CensoredProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "CENSORED",
            "Distribution Fitting (Censored Data)",
            "Describe/Distribution Fitting/Fitting Censored Data",
            "Describe",
            "Maximum likelihood fitting for left- and right-censored data under Normal, Lognormal, Weibull, or Exponential distributions.",
            "Distribution Fitting (Censored Data).md",
            {"censored", "mle", "survival", "weibull", "reliability"},
            {"CENSOREDFIT"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Observed times / values", InputKind::NumericColumn, true, "Observed or censoring value", ""},
            {"Censor", "Censoring indicator (0, 1 or -1)", InputKind::NumericColumn, false, kCensorDescription, ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"distribution", "Distribution", OptionKind::Enum, "Weibull", 0.0, 0.0, false,
             {"Weibull", "Lognormal", "Normal", "Exponential"}, "Parametric model"},
            censor_coding_option()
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
        const std::string dist_name = request.option_str("distribution", "Weibull");
        const auto parsed = parse_dist_kind(dist_name);
        if (!parsed) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Unknown distribution: " + dist_name);
        const auto dist = *parsed;
        const auto sample = extract_censored(databook, request, request.input_str("Data"), request.input_str("Censor"));
        if (!sample) return sample.error();
        const auto fit = fit_censored(dist, sample->obs);
        if (!fit) return fit.error();

        const double nd = static_cast<double>(sample->obs.size());
        const double ll = fit->log_likelihood;
        const double k = static_cast<double>(fit->params.size());
        const double aic = 2.0 * k - 2.0 * ll;
        const double bic = k * std::log(nd) - 2.0 * ll;

        ProcedureOutput out;
        out.procedure_id = "CENSORED";
        out.title = "Censored MLE Fit (" + dist_kind_label(dist) + ") - " + sample->name;
        out.scalars["log_likelihood"] = ll;
        out.scalars["aic"] = aic;
        out.scalars["bic"] = bic;
        out.scalars["events"] = static_cast<double>(sample->n_exact);
        out.scalars["censored"] = static_cast<double>(sample->n_left + sample->n_right);
        for (std::size_t j = 0; j < fit->params.size(); ++j) {
            out.scalars[fit->param_names[j]] = fit->params[j];
        }

        if (request.output_enabled("parameters")) {
            TableOutput t;
            t.key = "parameters";
            t.title = "Maximum Likelihood Estimates (" + dist_kind_label(dist) + ")";
            t.headers = {"Parameter", "Estimate"};
            for (std::size_t j = 0; j < fit->params.size(); ++j) {
                t.rows.push_back({fit->param_names[j], fit->params[j]});
            }
            t.rows.push_back({"Total observations", static_cast<std::int64_t>(sample->obs.size())});
            t.rows.push_back({"Uncensored", static_cast<std::int64_t>(sample->n_exact)});
            t.rows.push_back({"Left-censored", static_cast<std::int64_t>(sample->n_left)});
            t.rows.push_back({"Right-censored", static_cast<std::int64_t>(sample->n_right)});
            t.rows.push_back({"Log-Likelihood", ll});
            t.rows.push_back({"AIC", aic});
            t.rows.push_back({"BIC", bic});
            if (sample->missing_count > 0) t.footnotes.push_back(left_out_note(sample->missing_count));
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("percentiles")) {
            TableOutput t;
            t.key = "percentiles";
            t.title = "Estimated Distribution Quantiles";
            t.headers = {"Percent", "Quantile"};
            for (double pct : {1.0, 5.0, 10.0, 25.0, 50.0, 75.0, 90.0, 95.0, 99.0}) {
                t.rows.push_back({pct, st::math::dist_quantile(dist, pct / 100.0, fit->params)});
            }
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("survival_plot")) {
            double lo = std::numeric_limits<double>::infinity();
            double hi = -lo;
            for (const auto& o : sample->obs) {
                for (double e : {o.lo, o.hi}) {
                    if (!std::isfinite(e)) continue;
                    lo = std::min(lo, e);
                    hi = std::max(hi, e);
                }
            }
            PlotSpec p;
            p.key = "survival_plot";
            p.title = "Fitted Survival Function S(t) - " + dist_kind_label(dist);
            p.kind = PlotKind::Line;
            p.x_label = sample->name;
            p.y_label = "Survival Probability S(t)";
            PlotSeries s;
            s.name = dist_kind_label(dist);
            s.kind = PlotKind::Line;
            const double xmin = (dist == st::math::DistKind::Normal) ? lo : 0.5 * lo;
            const double xmax = hi + 0.15 * (hi - xmin);
            for (int i = 0; i < 100; ++i) {
                const double x = xmin + (xmax - xmin) * static_cast<double>(i) / 99.0;
                s.x.push_back(x);
                s.y.push_back(dist_sf(dist, x, fit->params));
            }
            s.show_markers = false;
            s.show_line = true;
            s.color = palette_color(0);
            p.series.push_back(std::move(s));
            out.plots.push_back(std::move(p));
        }

        out.analysis_summary = "Fitted censored " + dist_kind_label(dist) + " (n=" + std::to_string(sample->obs.size()) +
                               ", uncensored=" + std::to_string(sample->n_exact) + ", LL=" + fmt_num(ll) + ").";
        return out;
    }
};

// =============================================================================
//  15. CENSOREDONEVAR — Arbitrarily Censored: Kaplan-Meier / Turnbull Summary
// =============================================================================
class CensoredOneVarProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "CENSOREDONEVAR",
            "Distribution Fitting (Arbitrarily Censored)",
            "Describe/Distribution Fitting/Arbitrarily Censored Data",
            "Describe",
            "Nonparametric survival/CDF estimation (Kaplan-Meier with Greenwood standard errors for right-censored data, Turnbull for interval- or left-censored data), plus Weibull and Lognormal maximum likelihood fits.",
            "Distribution Fitting (Arbitrarily Censored Data).md",
            {"kaplan-meier", "turnbull", "interval-censored", "survival", "cdf"},
            {"KAPLANMEIER", "INTERVALCENSORED"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Lower limit / exact value", InputKind::NumericColumn, true,
             "Exact value or lower limit (blank = left-censored at Upper)", ""},
            {"Upper", "Upper limit (optional)", InputKind::NumericColumn, false,
             "Upper limit: equal to the lower limit if exact, blank if right-censored", ""},
            {"Censor", "Censoring indicator (0, 1 or -1)", InputKind::NumericColumn, false,
             std::string("Used instead of Upper. ") + kCensorDescription, ""}
        };
    }

    std::vector<OptionSpec> options() const override { return {censor_coding_option()}; }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"km_table", "Nonparametric Survival Table", OutputKind::Table, true, {}},
            {"fits", "Weibull & Lognormal Fits", OutputKind::Table, true, {}},
            {"km_plot", "Nonparametric Survival Curve", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(const st::model::DataBook& databook,
                                          const ProcedureRequest& request,
                                          st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const auto sample_res = extract_censored(databook, request, request.input_str("Data"),
                                                 request.input_str("Censor"), request.input_str("Upper"));
        if (!sample_res) return sample_res.error();
        const auto& sample = *sample_res;
        const auto& obs = sample.obs;
        if (sample.n_right + sample.n_left == obs.size()) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "At least 1 uncensored or interval-censored observation is required");
        }

        ProcedureOutput out;
        out.procedure_id = "CENSOREDONEVAR";
        const bool turnbull = sample.n_left + sample.n_interval > 0;
        const std::string method = turnbull ? "Turnbull" : "Kaplan-Meier";
        double surv = 1.0;
        double median = std::numeric_limits<double>::quiet_NaN();
        std::vector<double> plot_t, plot_s;
        auto step_to = [&](double t, double s) {  // horizontal to t, then down
            if (!plot_t.empty()) {
                plot_t.push_back(t);
                plot_s.push_back(plot_s.back());
            }
            plot_t.push_back(t);
            plot_s.push_back(s);
        };

        TableOutput tbl;
        tbl.key = "km_table";
        tbl.title = method + " Survival & CDF Table";
        if (turnbull) {
            const auto est = turnbull_estimate(obs, job);
            if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
            if (!est.converged) {
                out.warnings.push_back("The Turnbull iterations did not fully converge; the survival estimates are approximate.");
                out.alert_status = "warning";
            }
            tbl.headers = {"Lower", "Upper", "Probability", "Survival S(Upper)", "CDF F(Upper)"};
            double cdf = 0.0;
            for (std::size_t j = 0; j < est.mass.size(); ++j) {
                if (est.mass[j] < 1e-9) continue;
                if (std::isinf(est.upper[j])) {  // mass beyond the largest right-censored value
                    tbl.rows.push_back({est.lower[j], CellValue{std::monostate{}}, est.mass[j],
                                        CellValue{std::monostate{}}, CellValue{std::monostate{}}});
                    continue;
                }
                cdf = std::min(1.0, cdf + est.mass[j]);
                surv = 1.0 - cdf;
                tbl.rows.push_back({std::isinf(est.lower[j]) ? CellValue{std::monostate{}} : CellValue{est.lower[j]},
                                    est.upper[j], est.mass[j], surv, cdf});
                if (std::isnan(median) && surv <= 0.5 + 1e-9) median = est.upper[j];
                step_to(est.upper[j], surv);
            }
            tbl.footnotes.push_back("Within an interval the location of the probability is not determined by the data; "
                                    "the plot places it at the upper limit.");
        } else {
            std::map<double, std::pair<std::size_t, std::size_t>> at_t;  // (events, censored)
            for (const auto& o : obs) {
                if (o.exact()) ++at_t[o.lo].first;
                else ++at_t[o.lo].second;
            }
            tbl.headers = {"Time", "At Risk", "Events", "Censored", "Survival S(t)", "CDF F(t)", "Greenwood SE"};
            std::size_t n_risk = obs.size();
            double greenwood_sum = 0.0;
            for (const auto& [t, dc] : at_t) {
                const auto [d, c] = dc;
                if (d > 0) {
                    surv *= 1.0 - static_cast<double>(d) / static_cast<double>(n_risk);
                    CellValue se = std::monostate{};  // undefined once S(t) = 0
                    if (n_risk > d) {
                        greenwood_sum += static_cast<double>(d) / (static_cast<double>(n_risk) * static_cast<double>(n_risk - d));
                        se = surv * std::sqrt(greenwood_sum);
                    }
                    tbl.rows.push_back({
                        t, static_cast<std::int64_t>(n_risk), static_cast<std::int64_t>(d),
                        static_cast<std::int64_t>(c), surv, 1.0 - surv, se
                    });
                    step_to(t, surv);
                    if (std::isnan(median) && surv <= 0.5 + 1e-12) median = t;
                }
                n_risk -= (d + c);
            }
        }
        if (sample.missing_count > 0) tbl.footnotes.push_back(left_out_note(sample.missing_count));
        if (!plot_t.empty()) {  // S = 1 up to the first drop
            plot_t.insert(plot_t.begin(), {std::min(0.0, plot_t.front()), plot_t.front()});
            plot_s.insert(plot_s.begin(), {1.0, 1.0});
        }

        TableOutput fits_tbl;
        fits_tbl.key = "fits";
        fits_tbl.title = "Parametric Fits (maximum likelihood)";
        fits_tbl.headers = {"Distribution", "Param 1", "Param 2", "Log-Likelihood", "AIC"};
        for (auto dk : {st::math::DistKind::Weibull, st::math::DistKind::Lognormal}) {
            const auto fit = fit_censored(dk, obs);
            const std::string label = dist_kind_label(dk);
            if (!fit) {
                fits_tbl.footnotes.push_back(label + ": " + fit.error().message + ".");
                continue;
            }
            fits_tbl.rows.push_back({label + " (" + fit->param_names[0] + ", " + fit->param_names[1] + ")",
                                     fit->params[0], fit->params[1], fit->log_likelihood, 4.0 - 2.0 * fit->log_likelihood});
            const std::string prefix = to_lower_ascii(label) + "_";
            out.scalars[prefix + fit->param_names[0]] = fit->params[0];
            out.scalars[prefix + fit->param_names[1]] = fit->params[1];
        }

        out.title = "Arbitrarily Censored / " + method + " Analysis - " + sample.name;
        out.scalars["n"] = static_cast<double>(obs.size());
        out.scalars["n_uncensored"] = static_cast<double>(sample.n_exact);
        out.scalars["n_left"] = static_cast<double>(sample.n_left);
        out.scalars["n_right"] = static_cast<double>(sample.n_right);
        out.scalars["n_interval"] = static_cast<double>(sample.n_interval);
        out.scalars["final_survival"] = surv;
        if (std::isfinite(median)) out.scalars["median_survival"] = median;

        if (request.output_enabled("km_table")) out.tables.push_back(std::move(tbl));
        if (request.output_enabled("fits")) out.tables.push_back(std::move(fits_tbl));
        if (request.output_enabled("km_plot")) {
            PlotSpec p;
            p.key = "km_plot";
            p.title = method + " Survival Curve - " + sample.name;
            p.kind = PlotKind::Line;
            p.x_label = sample.name;
            p.y_label = "Survival Probability S(t)";
            PlotSeries s;
            s.name = method;
            s.kind = PlotKind::Line;
            s.x = plot_t;
            s.y = plot_s;
            s.show_line = true;
            s.show_markers = false;
            s.color = palette_color(0);
            p.series.push_back(std::move(s));
            out.plots.push_back(std::move(p));
        }

        out.analysis_summary = method + " estimate: n = " + std::to_string(obs.size()) + ", final S(t) = " + fmt_num(surv, 4) +
                               (std::isfinite(median) ? (", median = " + fmt_num(median)) : std::string("")) + ".";
        return out;
    }
};

// =============================================================================
//  Shared 2-component Gaussian EM (MIXTURE_UNIV; MIXTURE_NONNORM on the logs)
// =============================================================================
constexpr const char* kDegenerateMixture =
    "One component has collapsed onto a few nearly identical values; the fit is degenerate and its "
    "likelihood is not meaningful.";

std::string mixture_not_converged(int max_iter) {
    return "The EM algorithm did not converge in " + std::to_string(max_iter) + " iterations; increase max_iter.";
}

void add_mixture_warning(ProcedureOutput& out, const std::string& warning) {
    if (warning.empty()) return;
    out.warnings.push_back(warning);
    out.alert_status = "warning";
}

struct GaussianMixture {
    double w1{0.5}, w2{0.5};
    double mu1{0.0}, mu2{0.0};
    double s1{1.0}, s2{1.0};
    double log_likelihood{0.0};
    int iterations{0};
    std::string warning;
};

// x must not be constant.
st::core::Result<GaussianMixture> fit_gaussian_mixture(const std::vector<double>& x, int max_iter,
                                                       const st::core::JobContext& job) {
    if (max_iter < 1) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "max_iter must be at least 1");
    const std::size_t n = x.size();
    const double nd = static_cast<double>(n);
    const auto stats = st::math::compute_summary_stats(x);

    // Work in standardized units so that results do not depend on the scale of the data.
    std::vector<double> z(n);
    for (std::size_t i = 0; i < n; ++i) z[i] = (x[i] - stats.mean) / stats.stddev;
    constexpr double kMinVariance = 1e-8;

    GaussianMixture g;
    g.mu1 = (stats.q1 - stats.mean) / stats.stddev;
    g.mu2 = (stats.q3 - stats.mean) / stats.stddev;
    if (g.mu2 - g.mu1 < 1e-9) {
        g.mu1 = -0.5;
        g.mu2 = 0.5;
    }
    g.s1 = g.s2 = 0.5;

    double ll_prev = -std::numeric_limits<double>::infinity();
    double ll = ll_prev;
    bool converged = false;
    std::vector<double> r1(n, 0.5);
    while (g.iterations < max_iter) {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        ++g.iterations;
        ll = 0.0;
        double sum_r1 = 0.0, sum_r2 = 0.0;
        const double lw1 = std::log(std::max(g.w1, 1e-12));
        const double lw2 = std::log(std::max(g.w2, 1e-12));
        for (std::size_t i = 0; i < n; ++i) {
            const double lp1 = lw1 + log_normal_pdf(z[i], g.mu1, g.s1);
            const double lp2 = lw2 + log_normal_pdf(z[i], g.mu2, g.s2);
            const double m = std::max(lp1, lp2);
            const double e1 = std::exp(lp1 - m);
            const double e2 = std::exp(lp2 - m);
            r1[i] = e1 / (e1 + e2);
            sum_r1 += r1[i];
            sum_r2 += 1.0 - r1[i];
            ll += m + std::log(e1 + e2);
        }
        sum_r1 = std::max(sum_r1, 1e-9);
        sum_r2 = std::max(sum_r2, 1e-9);
        g.w1 = sum_r1 / nd;
        g.w2 = sum_r2 / nd;
        double m1 = 0.0, m2 = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            m1 += r1[i] * z[i];
            m2 += (1.0 - r1[i]) * z[i];
        }
        g.mu1 = m1 / sum_r1;
        g.mu2 = m2 / sum_r2;
        double v1 = 0.0, v2 = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            v1 += r1[i] * (z[i] - g.mu1) * (z[i] - g.mu1);
            v2 += (1.0 - r1[i]) * (z[i] - g.mu2) * (z[i] - g.mu2);
        }
        g.s1 = std::sqrt(std::max(v1 / sum_r1, kMinVariance));
        g.s2 = std::sqrt(std::max(v2 / sum_r2, kMinVariance));
        if (std::abs(ll - ll_prev) < 1e-8 * (1.0 + std::abs(ll))) {
            converged = true;
            break;
        }
        ll_prev = ll;
    }
    if (!std::isfinite(ll)) {
        return st::core::make_error(st::core::ErrorCode::ConvergenceFailed, "The mixture model could not be fitted");
    }
    if (g.mu1 > g.mu2) {
        std::swap(g.w1, g.w2);
        std::swap(g.mu1, g.mu2);
        std::swap(g.s1, g.s2);
    }
    if (!converged) g.warning = mixture_not_converged(max_iter);
    else if (std::min(g.s1, g.s2) <= 1.001 * std::sqrt(kMinVariance)) g.warning = kDegenerateMixture;
    g.mu1 = stats.mean + stats.stddev * g.mu1;
    g.mu2 = stats.mean + stats.stddev * g.mu2;
    g.s1 *= stats.stddev;
    g.s2 *= stats.stddev;
    g.log_likelihood = ll - nd * std::log(stats.stddev);
    return g;
}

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
        if (auto err = require_variation(sorted, data_res->name)) return *err;
        const auto stats = st::math::compute_summary_stats(sorted);
        const double nd = static_cast<double>(n);

        const auto em = fit_gaussian_mixture(sorted, request.option_int("max_iter", 200), job);
        if (!em) return em.error();
        const auto [w1, w2, mu1, mu2, s1, s2, ll, iters, warning] = *em;

        // Single normal comparison
        double ll_single = 0.0;
        for (double v : sorted) ll_single += log_normal_pdf(v, stats.mean, stats.stddev * std::sqrt((nd - 1.0) / nd));
        const double bic_single = 2.0 * std::log(nd) - 2.0 * ll_single;
        const double aic_mix = 2.0 * 5.0 - 2.0 * ll;
        const double bic_mix = 5.0 * std::log(nd) - 2.0 * ll;

        ProcedureOutput out;
        out.procedure_id = "MIXTURE_UNIV";
        out.title = "Univariate 2-Component Gaussian Mixture - " + data_res->name;
        add_mixture_warning(out, warning);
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
        if (max_iter < 1) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "max_iter must be at least 1");
        for (std::size_t j = 0; j < 2; ++j) {
            if (auto err = require_variation(md.cols[j], md.names[j])) return *err;
        }

        // Fit in standardized units so that results do not depend on the scale of the data.
        const auto raw_x = st::math::compute_summary_stats(md.cols[0]);
        const auto raw_y = st::math::compute_summary_stats(md.cols[1]);
        std::vector<double> zx(n), zy(n);
        for (std::size_t i = 0; i < n; ++i) {
            zx[i] = (md.cols[0][i] - raw_x.mean) / raw_x.stddev;
            zy[i] = (md.cols[1][i] - raw_y.mean) / raw_y.stddev;
        }
        Eigen::Vector2d mu1, mu2;
        const auto sx = st::math::compute_summary_stats(zx);
        const auto sy = st::math::compute_summary_stats(zy);
        mu1 << sx.q1, sy.q1;
        mu2 << sx.q3, sy.q3;
        Eigen::Matrix2d cov1 = Eigen::Matrix2d::Zero();
        cov1(0, 0) = 0.5;
        cov1(1, 1) = 0.5;
        Eigen::Matrix2d cov2 = cov1;
        double w1 = 0.5, w2 = 0.5;
        constexpr double kRidge = 1e-6;  // keeps a collapsing component's covariance invertible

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
        bool converged = false;

        for (int it = 0; it < max_iter; ++it) {
            if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
            ++iters;
            ll = 0.0;
            double sr1 = 0.0, sr2 = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                const double lp1 = std::log(std::max(w1, 1e-12)) + log_mvn2(zx[i], zy[i], mu1, cov1);
                const double lp2 = std::log(std::max(w2, 1e-12)) + log_mvn2(zx[i], zy[i], mu2, cov2);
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
                const Eigen::Vector2d pt(zx[i], zy[i]);
                mu1 += r1[i] * pt;
                mu2 += (1.0 - r1[i]) * pt;
            }
            mu1 /= sr1;
            mu2 /= sr2;

            cov1.setZero(); cov2.setZero();
            for (std::size_t i = 0; i < n; ++i) {
                const Eigen::Vector2d d1(zx[i] - mu1(0), zy[i] - mu1(1));
                const Eigen::Vector2d d2(zx[i] - mu2(0), zy[i] - mu2(1));
                cov1 += r1[i] * (d1 * d1.transpose());
                cov2 += (1.0 - r1[i]) * (d2 * d2.transpose());
            }
            cov1 /= sr1; cov2 /= sr2;
            cov1(0, 0) += kRidge; cov1(1, 1) += kRidge;
            cov2(0, 0) += kRidge; cov2(1, 1) += kRidge;

            if (std::abs(ll - ll_prev) < 1e-7 * (1.0 + std::abs(ll))) {
                converged = true;
                break;
            }
            ll_prev = ll;
        }

        // Back to the original units.
        const double ax = raw_x.stddev, ay = raw_y.stddev;
        ll -= nd * (std::log(ax) + std::log(ay));
        for (auto* m : {&mu1, &mu2}) *m = Eigen::Vector2d(raw_x.mean + ax * (*m)(0), raw_y.mean + ay * (*m)(1));
        const double min_det = std::min(cov1.determinant() / (cov1(0, 0) * cov1(1, 1)), cov2.determinant() / (cov2(0, 0) * cov2(1, 1)));
        const double min_var = std::min({cov1(0, 0), cov1(1, 1), cov2(0, 0), cov2(1, 1)});
        for (auto* c : {&cov1, &cov2}) {
            (*c)(0, 0) *= ax * ax;
            (*c)(1, 1) *= ay * ay;
            (*c)(0, 1) *= ax * ay;
            (*c)(1, 0) *= ax * ay;
        }
        if (!std::isfinite(ll)) {
            return st::core::make_error(st::core::ErrorCode::ConvergenceFailed, "The mixture model could not be fitted");
        }
        std::string warning;
        if (!converged) warning = mixture_not_converged(max_iter);
        else if (min_var < 3.0 * kRidge || min_det < 3.0 * kRidge) warning = kDegenerateMixture;

        const double bic = 11.0 * std::log(nd) - 2.0 * ll;
        const double corr1 = cov1(0, 1) / std::sqrt(cov1(0, 0) * cov1(1, 1));
        const double corr2 = cov2(0, 1) / std::sqrt(cov2(0, 0) * cov2(1, 1));

        ProcedureOutput out;
        out.procedure_id = "MIXTURE_BIV";
        out.title = "Bivariate 2-Component Gaussian Mixture";
        add_mixture_warning(out, warning);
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
        if (dk != st::math::DistKind::Weibull && dk != st::math::DistKind::Lognormal) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "distribution must be Lognormal or Weibull");
        }
        if (max_iter < 1) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "max_iter must be at least 1");
        if (auto err = require_variation(sorted, data_res->name)) return *err;
        const bool is_weibull = (dk == st::math::DistKind::Weibull);

        double w1 = 0.5, w2 = 0.5;
        double p1a = 0.0, p1b = 1.0, p2a = 0.0, p2b = 1.0;
        std::string n1, n2;
        double ll = 0.0;
        int iters = 0;
        std::string warning;

        if (!is_weibull) {
            n1 = "mu_log"; n2 = "sigma_log";
            std::vector<double> lx(n);
            for (std::size_t i = 0; i < n; ++i) lx[i] = std::log(sorted[i]);
            // A lognormal mixture is a Gaussian mixture of the logarithms.
            const auto em = fit_gaussian_mixture(lx, max_iter, job);
            if (!em) return em.error();
            w1 = em->w1; w2 = em->w2;
            p1a = em->mu1; p2a = em->mu2;
            p1b = em->s1; p2b = em->s2;
            ll = em->log_likelihood - std::accumulate(lx.begin(), lx.end(), 0.0);
            iters = em->iterations;
            warning = em->warning;
        } else {
            n1 = "shape"; n2 = "scale";
            // Fit in units of the mean so that results do not depend on the scale of the data.
            const auto stats = st::math::compute_summary_stats(sorted);
            const double unit = stats.mean;
            std::vector<double> u(n);
            for (std::size_t i = 0; i < n; ++i) u[i] = sorted[i] / unit;
            p1a = 2.0; p1b = std::max(stats.q1 / unit, 1e-3);
            p2a = 2.0; p2b = std::max(stats.q3 / unit, 1e-3);
            if (p2b < p1b * 1.01) {  // identical starting components would never separate
                p1b *= 0.8;
                p2b *= 1.25;
            }
            bool converged = false;
            std::vector<double> r1(n, 0.5);
            double ll_prev = -std::numeric_limits<double>::infinity();
            for (int it = 0; it < max_iter; ++it) {
                if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
                ++iters;
                ll = 0.0;
                double sr1 = 0.0, sr2 = 0.0;
                for (std::size_t i = 0; i < n; ++i) {
                    const double f1 = std::max(st::math::weibull_pdf(u[i], p1a, p1b), 1e-300);
                    const double f2 = std::max(st::math::weibull_pdf(u[i], p2a, p2b), 1e-300);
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
                            s += wt * std::log(std::max(st::math::weibull_pdf(u[i], k, sc), 1e-300));
                        }
                        return -s;
                    };
                    return st::math::nelder_mead(wnll, {std::log(std::max(a0, 0.1)), std::log(std::max(b0, 1e-4))}, 0.2, 1e-5, 250);
                };
                const auto o1 = fit_w_comp(true, p1a, p1b);
                const auto o2 = fit_w_comp(false, p2a, p2b);
                p1a = std::exp(o1.x[0]); p1b = std::exp(o1.x[1]);
                p2a = std::exp(o2.x[0]); p2b = std::exp(o2.x[1]);
                if (std::abs(ll - ll_prev) < 1e-6 * (1.0 + std::abs(ll))) {
                    converged = true;
                    break;
                }
                ll_prev = ll;
            }
            p1b *= unit;
            p2b *= unit;
            ll -= nd * std::log(unit);
            if (!converged) warning = mixture_not_converged(max_iter);
            else if (std::max(p1a, p2a) > 1e3) warning = kDegenerateMixture;
        }
        if (!std::isfinite(ll)) {
            return st::core::make_error(st::core::ErrorCode::ConvergenceFailed, "The mixture model could not be fitted");
        }

        const double bic = 5.0 * std::log(nd) - 2.0 * ll;
        const st::math::DistKind fit_dk = is_weibull ? st::math::DistKind::Weibull : st::math::DistKind::Lognormal;
        const std::string label = is_weibull ? "Weibull" : "Lognormal";

        ProcedureOutput out;
        out.procedure_id = "MIXTURE_NONNORM";
        out.title = "Non-Normal 2-Component " + label + " Mixture - " + data_res->name;
        add_mixture_warning(out, warning);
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
