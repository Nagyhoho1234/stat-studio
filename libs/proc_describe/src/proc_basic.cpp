// =============================================================================
//  proc_basic.cpp — ONEVAR, MULTVAR, TABULATION, FTABLE, CROSSTABS,
//                   CONTINGENCY, PARETO, ROWSTATS, SUBSET
// =============================================================================

#include "describe_helpers.hpp"

#include "st/engine/registry.hpp"
#include "st/math/descriptive.hpp"
#include "st/math/distributions.hpp"
#include "st/math/linalg.hpp"
#include "st/math/nonparametric.hpp"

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

CellValue opt_cell(const std::optional<double>& v) {
    if (v.has_value() && std::isfinite(*v)) return CellValue{*v};
    return CellValue{std::monostate{}};
}

// =============================================================================
//  1. ONEVAR — One-Variable Analysis
// =============================================================================
class OneVarProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "ONEVAR",
            "One-Variable Analysis",
            "Describe/Numeric Data/One-Variable Analysis",
            "Describe",
            "Comprehensive univariate summary with 33 statistics, percentiles, confidence intervals, hypothesis tests, stem-and-leaf, frequency table, and diagnostic plots.",
            "One Variable Analysis.md",
            {"summary", "descriptive", "histogram", "boxplot", "normality", "univariate"},
            {"ONEVARIABLE", "UNIVARIATE", "SUMMARY"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Data", InputKind::NumericColumn, true, "Numeric column to analyze", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"confidence_level", "Confidence level (%)", OptionKind::Double, 95.0, 50.0, 99.99, true, {}, "Confidence level for intervals"},
            {"null_mean", "Null hypothesis mean/median", OptionKind::Double, 0.0, 0.0, 0.0, false, {}, "Hypothesized location for t, sign, and signed-rank tests"},
            {"nbins", "Histogram bins (0=auto)", OptionKind::Int, 0, 0.0, 200.0, true, {}, "Number of histogram/frequency table classes"},
            {"trim_pct", "Trimmed mean (%)", OptionKind::Double, 5.0, 0.0, 45.0, true, {}, "Trimming percentage for each tail"},
            {"winsor_pct", "Winsorized (%)", OptionKind::Double, 5.0, 0.0, 45.0, true, {}, "Winsorizing percentage for each tail"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Summary Statistics", OutputKind::Table, true, {}},
            {"percentiles", "Percentiles", OutputKind::Table, true, {}},
            {"confidence_intervals", "Confidence Intervals", OutputKind::Table, true, {}},
            {"hypothesis_tests", "Hypothesis Tests", OutputKind::Table, true, {}},
            {"frequency_table", "Frequency Tabulation", OutputKind::Table, true, {}},
            {"stem_and_leaf", "Stem-and-Leaf Display", OutputKind::SummaryText, true, {}},
            {"histogram", "Frequency Histogram", OutputKind::Plot, true, {}},
            {"boxplot", "Box-and-Whisker Plot", OutputKind::Plot, true, {}},
            {"scatterplot", "Scatterplot (by Row)", OutputKind::Plot, true, {}},
            {"quantile_plot", "Quantile Plot", OutputKind::Plot, true, {}},
            {"normal_prob_plot", "Normal Probability Plot", OutputKind::Plot, true, {}},
            {"density_trace", "Density Trace (KDE)", OutputKind::Plot, true, {}},
            {"symmetry_plot", "Symmetry Plot", OutputKind::Plot, true, {}}
        };
    }

    std::vector<SaveItemSpec> save_items() const override {
        return {
            {"standardized", "Standardized values (Z-scores)", "Z_SCORE", "Centered and scaled by sample SD"},
            {"residuals", "Residuals (x - mean)", "RESIDUAL", "Deviations from sample mean"},
            {"ranks", "Average ranks", "RANK", "1-based average ranks with tie handling"}
        };
    }

    st::core::Result<ProcedureOutput> run(const st::model::DataBook& databook,
                                          const ProcedureRequest& request,
                                          st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const auto data_res = extract_numeric_column(databook, request, request.input_str("Data"));
        if (!data_res) return data_res.error();
        const auto& col = *data_res;
        if (col.values.empty()) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "No valid numeric observations");
        }

        const double conf = normalize_conf_level(request.option_double("confidence_level", request.preferences.confidence_level));
        const double alpha = 1.0 - conf;
        const double mu0 = request.option_double("null_mean", 0.0);
        const int nbins_opt = request.option_int("nbins", request.preferences.default_bins);
        const double trim_frac = request.option_double("trim_pct", request.preferences.trimmed_mean_percent) / 100.0;
        const double winsor_frac = request.option_double("winsor_pct", request.preferences.winsorized_percent) / 100.0;

        const auto sorted = st::math::clean_and_sort(col.values);
        const auto stats = st::math::compute_summary_stats(sorted, trim_frac, winsor_frac);
        const std::size_t n = stats.count;
        const double nd = static_cast<double>(n);

        ProcedureOutput out;
        out.procedure_id = "ONEVAR";
        out.title = "One-Variable Analysis - " + col.name;

        // Headlines
        out.scalars["count"] = nd;
        out.scalars["mean"] = stats.mean;
        out.scalars["median"] = stats.median;
        out.scalars["variance"] = stats.variance;
        out.scalars["stddev"] = stats.stddev;
        out.scalars["std_error"] = stats.std_error;
        out.scalars["min"] = stats.minimum;
        out.scalars["max"] = stats.maximum;
        out.scalars["range"] = stats.range;
        out.scalars["q1"] = stats.q1;
        out.scalars["q3"] = stats.q3;
        out.scalars["iqr"] = stats.iqr;
        out.scalars["skewness"] = stats.skewness;
        out.scalars["stnd_skewness"] = stats.stnd_skewness;
        out.scalars["kurtosis"] = stats.kurtosis;
        out.scalars["stnd_kurtosis"] = stats.stnd_kurtosis;
        out.scalars["sum"] = stats.sum;

        if (std::abs(stats.stnd_skewness) > 2.0 || std::abs(stats.stnd_kurtosis) > 2.0) {
            out.warnings.push_back("Standardized skewness or kurtosis lies outside [-2, 2], indicating possible departure from normality.");
            out.alert_status = "warning";
        }

        // 1. All 33 Summary Statistics Table
        if (request.output_enabled("summary")) {
            TableOutput t;
            t.key = "summary";
            t.title = "Summary Statistics for " + col.name;
            t.headers = {"Statistic", "Value"};
            t.rows = {
                {"Count", static_cast<std::int64_t>(stats.count)},
                {"Average", stats.mean},
                {"Median", stats.median},
                {"Mode", opt_cell(stats.mode)},
                {"Geometric mean", opt_cell(stats.geometric_mean)},
                {"Harmonic mean", opt_cell(stats.harmonic_mean)},
                {"Trimmed mean", stats.trimmed_mean},
                {"Winsorized mean", stats.winsorized_mean},
                {"Variance", stats.variance},
                {"Standard deviation", stats.stddev},
                {"Coeff. of variation (%)", opt_cell(stats.coeff_of_variation)},
                {"Gini coefficient", opt_cell(stats.gini)},
                {"Standard error", stats.std_error},
                {"Geometric std. dev.", opt_cell(stats.geometric_stddev)},
                {"Winsorized sigma", stats.winsorized_sigma},
                {"Mean abs. deviation", stats.mean_abs_deviation},
                {"MAD (median abs. dev.)", stats.mad},
                {"Sbi (biweight)", stats.sbi},
                {"Minimum", stats.minimum},
                {"Maximum", stats.maximum},
                {"Range", stats.range},
                {"Lower quartile (Q1)", stats.q1},
                {"Upper quartile (Q3)", stats.q3},
                {"Interquartile range", stats.iqr},
                {"Lower sextile (1/6)", stats.sextile_1_6},
                {"Upper sextile (5/6)", stats.sextile_5_6},
                {"Intersextile range", stats.intersextile_range},
                {"Skewness", stats.skewness},
                {"Stnd. skewness", stats.stnd_skewness},
                {"Kurtosis", stats.kurtosis},
                {"Stnd. kurtosis", stats.stnd_kurtosis},
                {"Sum", stats.sum},
                {"Sum of squares", stats.sum_of_squares}
            };
            if (col.missing_count > 0) {
                t.footnotes.push_back("Missing values excluded: " + std::to_string(col.missing_count));
            }
            out.tables.push_back(std::move(t));
        }

        // 2. Percentiles Table
        if (request.output_enabled("percentiles")) {
            TableOutput t;
            t.key = "percentiles";
            t.title = "Percentiles for " + col.name;
            t.headers = {"Percent", "Percentile"};
            const std::vector<double> pcts = {0.1, 1.0, 5.0, 10.0, 25.0, 50.0, 75.0, 90.0, 95.0, 99.0, 99.9};
            for (double p : pcts) {
                t.rows.push_back({p, st::math::percentile_sorted(sorted, p)});
            }
            out.tables.push_back(std::move(t));
        }

        // 3. Confidence Intervals (Mean, Sigma, Median)
        if (request.output_enabled("confidence_intervals") && n >= 2) {
            TableOutput t;
            t.key = "confidence_intervals";
            t.title = fmt_num(conf * 100.0, 4) + "% Confidence Intervals";
            t.headers = {"Parameter", "Estimate", "Lower Limit", "Upper Limit"};

            const double df = nd - 1.0;
            const double tcrit = st::math::t_quantile(1.0 - alpha * 0.5, df);
            const double mu_lo = stats.mean - tcrit * stats.std_error;
            const double mu_hi = stats.mean + tcrit * stats.std_error;
            out.scalars["ci_mean_lower"] = mu_lo;
            out.scalars["ci_mean_upper"] = mu_hi;
            t.rows.push_back({"Mean", stats.mean, mu_lo, mu_hi});

            const double chi_lo = st::math::chi2_quantile(alpha * 0.5, df);
            const double chi_hi = st::math::chi2_quantile(1.0 - alpha * 0.5, df);
            const double sig_lo = std::sqrt(df * stats.variance / std::max(chi_hi, 1e-12));
            const double sig_hi = std::sqrt(df * stats.variance / std::max(chi_lo, 1e-12));
            t.rows.push_back({"Std. Deviation", stats.stddev, sig_lo, sig_hi});

            // Nonparametric binomial CI for median
            const double z = st::math::normal_quantile(1.0 - alpha * 0.5);
            const std::size_t r_lo = static_cast<std::size_t>(std::clamp(
                std::floor(0.5 * nd - 0.5 * z * std::sqrt(nd)), 1.0, nd));
            const std::size_t r_hi = static_cast<std::size_t>(std::clamp(
                std::ceil(1.0 + 0.5 * nd + 0.5 * z * std::sqrt(nd)), 1.0, nd));
            t.rows.push_back({"Median (approx.)", stats.median, sorted[r_lo - 1], sorted[r_hi - 1]});
            out.tables.push_back(std::move(t));
        }

        // 4. Hypothesis Tests (t-test, Sign test, Wilcoxon signed-rank, Shapiro-Wilk, AD)
        if (request.output_enabled("hypothesis_tests") && n >= 2) {
            TableOutput t;
            t.key = "hypothesis_tests";
            t.title = "Hypothesis Tests (H0: location = " + fmt_num(mu0) + ")";
            t.headers = {"Test", "Statistic", "DF / Aux", "P-Value"};

            const double t_stat = (stats.std_error > 0.0) ? (stats.mean - mu0) / stats.std_error : 0.0;
            const double t_p = std::clamp(2.0 * (1.0 - st::math::t_cdf(std::abs(t_stat), nd - 1.0)), 0.0, 1.0);
            t.rows.push_back({"Student's t-test", t_stat, nd - 1.0, t_p});
            out.scalars["t_stat"] = t_stat;
            out.scalars["t_pvalue"] = t_p;

            const auto stest = st::math::sign_test(sorted, mu0);
            t.rows.push_back({stest.name, stest.statistic, CellValue{std::monostate{}}, stest.p_value});

            const auto wtest = st::math::wilcoxon_signed_rank(sorted, mu0);
            t.rows.push_back({wtest.name, wtest.statistic, CellValue{std::monostate{}}, wtest.p_value});

            const auto sw = shapiro_wilk_test(sorted);
            if (sw.valid) {
                t.rows.push_back({"Shapiro-Wilk Normality", sw.stat, CellValue{std::monostate{}}, sw.p_value});
                out.scalars["shapiro_w"] = sw.stat;
                out.scalars["shapiro_pvalue"] = sw.p_value;
            }
            const auto ad = anderson_darling_normal_test(sorted);
            if (ad.valid) {
                t.rows.push_back({"Anderson-Darling Normality", ad.stat, ad.aux, ad.p_value});
            }
            out.tables.push_back(std::move(t));
        }

        // 5. Frequency table
        const auto hist = st::math::compute_histogram(sorted, nbins_opt);
        if (request.output_enabled("frequency_table") && !hist.midpoints.empty()) {
            TableOutput t;
            t.key = "frequency_table";
            t.title = "Frequency Tabulation for " + col.name;
            t.headers = {"Class", "Lower Limit", "Upper Limit", "Midpoint", "Frequency", "Rel. Freq. (%)", "Cum. Freq.", "Cum. Rel. (%)"};
            std::int64_t cum = 0;
            for (std::size_t i = 0; i < hist.counts.size(); ++i) {
                cum += static_cast<std::int64_t>(hist.counts[i]);
                t.rows.push_back({
                    static_cast<std::int64_t>(i + 1),
                    hist.edges[i],
                    hist.edges[i + 1],
                    hist.midpoints[i],
                    static_cast<std::int64_t>(hist.counts[i]),
                    hist.rel_freq[i] * 100.0,
                    cum,
                    hist.cum_freq[i] * 100.0
                });
            }
            out.tables.push_back(std::move(t));
        }

        // 6. Stem-and-leaf
        if (request.output_enabled("stem_and_leaf")) {
            TableOutput t;
            t.key = "stem_and_leaf";
            t.title = "Stem-and-Leaf Display";
            t.summary_text = st::math::format_stem_and_leaf(sorted);
            out.tables.push_back(std::move(t));
        }

        // 7. Histogram plot
        if (request.output_enabled("histogram") && !hist.midpoints.empty()) {
            PlotSpec p;
            p.key = "histogram";
            p.title = "Histogram of " + col.name;
            p.kind = PlotKind::Histogram;
            p.x_label = col.name;
            p.y_label = "Frequency";
            PlotSeries s;
            s.name = col.name;
            s.kind = PlotKind::Histogram;
            s.x = hist.midpoints;
            s.y.reserve(hist.counts.size());
            for (std::size_t c : hist.counts) s.y.push_back(static_cast<double>(c));
            s.lower.assign(hist.edges.begin(), hist.edges.end() - 1);
            s.upper.assign(hist.edges.begin() + 1, hist.edges.end());
            s.color = palette_color(0);
            p.series.push_back(std::move(s));
            out.plots.push_back(std::move(p));
        }

        // 8. Box-and-whisker plot
        if (request.output_enabled("boxplot")) {
            PlotSpec p;
            p.key = "boxplot";
            p.title = "Box-and-Whisker Plot of " + col.name;
            p.kind = PlotKind::BoxWhisker;
            p.x_label = col.name;
            p.y_label = "";
            const double lo_fence = stats.q1 - 1.5 * stats.iqr;
            const double hi_fence = stats.q3 + 1.5 * stats.iqr;
            double w_lo = stats.minimum, w_hi = stats.maximum;
            for (double v : sorted) {
                if (v >= lo_fence) { w_lo = v; break; }
            }
            for (auto it = sorted.rbegin(); it != sorted.rend(); ++it) {
                if (*it <= hi_fence) { w_hi = *it; break; }
            }
            PlotSeries s;
            s.name = col.name;
            s.kind = PlotKind::BoxWhisker;
            s.x = {1.0};
            s.y = {stats.mean};
            s.lower = {stats.q1};
            s.upper = {stats.q3};
            s.extra = {stats.median, w_lo, w_hi};
            s.labels = {col.name};
            s.color = palette_color(0);
            p.series.push_back(std::move(s));
            out.plots.push_back(std::move(p));
        }

        // 9. Scatterplot (by row order)
        if (request.output_enabled("scatterplot")) {
            PlotSpec p;
            p.key = "scatterplot";
            p.title = "Scatterplot of " + col.name;
            p.kind = PlotKind::Scatter;
            p.x_label = col.name;
            p.y_label = "Row";
            PlotSeries s;
            s.name = col.name;
            s.kind = PlotKind::Scatter;
            s.x = col.values;
            s.y.reserve(col.row_indices.size());
            for (std::size_t ri : col.row_indices) s.y.push_back(static_cast<double>(ri + 1));
            s.row_indices = col.row_indices;
            s.color = palette_color(0);
            p.series.push_back(std::move(s));
            out.plots.push_back(std::move(p));
        }

        // 10. Quantile plot
        if (request.output_enabled("quantile_plot")) {
            PlotSpec p;
            p.key = "quantile_plot";
            p.title = "Quantile Plot of " + col.name;
            p.kind = PlotKind::QuantilePlot;
            p.x_label = col.name;
            p.y_label = "Cumulative Proportion";
            PlotSeries s;
            s.name = "Empirical CDF";
            s.kind = PlotKind::QuantilePlot;
            s.x = sorted;
            s.y.resize(n);
            for (std::size_t i = 0; i < n; ++i) {
                s.y[i] = (static_cast<double>(i) + 0.5) / nd;
            }
            s.show_line = true;
            s.color = palette_color(1);
            p.series.push_back(std::move(s));
            out.plots.push_back(std::move(p));
        }

        // 11. Normal probability plot
        if (request.output_enabled("normal_prob_plot") && n >= 2) {
            PlotSpec p;
            p.key = "normal_prob_plot";
            p.title = "Normal Probability Plot for " + col.name;
            p.kind = PlotKind::ProbabilityPlot;
            p.x_label = col.name;
            p.y_label = "Normal Score (Z)";
            PlotSeries s;
            s.name = "Data";
            s.kind = PlotKind::Scatter;
            s.x = sorted;
            s.y.resize(n);
            for (std::size_t i = 0; i < n; ++i) {
                const double prob = (static_cast<double>(i + 1) - 0.375) / (nd + 0.25);
                s.y[i] = st::math::normal_quantile(prob);
            }
            s.color = palette_color(0);
            p.series.push_back(std::move(s));

            if (stats.stddev > 0.0) {
                PlotSeries line;
                line.name = "Reference Line";
                line.kind = PlotKind::Line;
                line.x = {sorted.front(), sorted.back()};
                line.y = {(sorted.front() - stats.mean) / stats.stddev, (sorted.back() - stats.mean) / stats.stddev};
                line.show_markers = false;
                line.show_line = true;
                line.color = "#DC2626";
                line.line_style = "dash";
                p.series.push_back(std::move(line));
            }
            out.plots.push_back(std::move(p));
        }

        // 12. Density trace (KDE)
        if (request.output_enabled("density_trace") && n >= 2) {
            const auto kde = st::math::compute_kde(sorted, 128);
            if (!kde.x.empty()) {
                PlotSpec p;
                p.key = "density_trace";
                p.title = "Density Trace of " + col.name;
                p.subtitle = "Gaussian kernel, bandwidth = " + fmt_num(kde.bandwidth, 4);
                p.kind = PlotKind::DensityTrace;
                p.x_label = col.name;
                p.y_label = "Density";
                PlotSeries s;
                s.name = "KDE";
                s.kind = PlotKind::Line;
                s.x = kde.x;
                s.y = kde.density;
                s.show_markers = false;
                s.show_line = true;
                s.color = palette_color(4);
                p.series.push_back(std::move(s));
                out.plots.push_back(std::move(p));
            }
        }

        // 13. Symmetry plot
        if (request.output_enabled("symmetry_plot") && n >= 4) {
            PlotSpec p;
            p.key = "symmetry_plot";
            p.title = "Symmetry Plot for " + col.name;
            p.kind = PlotKind::SymmetryPlot;
            p.x_label = "Median - x(i)";
            p.y_label = "x(n+1-i) - Median";
            const std::size_t half = n / 2;
            PlotSeries s;
            s.name = "Pairs";
            s.kind = PlotKind::Scatter;
            double max_d = 0.0;
            for (std::size_t i = 0; i < half; ++i) {
                const double dx = stats.median - sorted[half - 1 - i];
                const double dy = sorted[n - half + i] - stats.median;
                s.x.push_back(dx);
                s.y.push_back(dy);
                max_d = std::max(max_d, std::max(dx, dy));
            }
            s.color = palette_color(2);
            p.series.push_back(std::move(s));

            PlotSeries ref;
            ref.name = "Symmetry Line (y = x)";
            ref.kind = PlotKind::Line;
            ref.x = {0.0, max_d};
            ref.y = {0.0, max_d};
            ref.show_markers = false;
            ref.show_line = true;
            ref.color = "#DC2626";
            ref.line_style = "dash";
            p.series.push_back(std::move(ref));
            out.plots.push_back(std::move(p));
        }

        // Saveable columns (aligned to full column length with NaN for missing/excluded)
        const auto* orig_col = databook.resolve_column(col.name);
        if (orig_col) {
            const std::size_t total = orig_col->size();
            const double nan = std::numeric_limits<double>::quiet_NaN();
            std::vector<double> z_vals(total, nan);
            std::vector<double> res_vals(total, nan);
            std::vector<double> rk_vals(total, nan);
            const auto ranks = st::math::compute_ranks(col.values);
            for (std::size_t i = 0; i < col.values.size(); ++i) {
                const std::size_t ri = col.row_indices[i];
                if (ri < total) {
                    res_vals[ri] = col.values[i] - stats.mean;
                    z_vals[ri] = (stats.stddev > 0.0) ? (col.values[i] - stats.mean) / stats.stddev : 0.0;
                    rk_vals[ri] = ranks[i];
                }
            }
            out.saveable_columns.push_back({"standardized", st::model::Column::make_numeric("Z_" + col.name, std::move(z_vals))});
            out.saveable_columns.push_back({"residuals", st::model::Column::make_numeric("RES_" + col.name, std::move(res_vals))});
            out.saveable_columns.push_back({"ranks", st::model::Column::make_numeric("RANK_" + col.name, std::move(rk_vals))});
        }

        out.analysis_summary = "n = " + std::to_string(n) + ", mean = " + fmt_num(stats.mean) +
                               ", SD = " + fmt_num(stats.stddev) + ", median = " + fmt_num(stats.median) +
                               ", IQR = " + fmt_num(stats.iqr) + ".";
        return out;
    }
};

// =============================================================================
//  2. MULTVAR — Multiple Variable Analysis
// =============================================================================
class MultVarProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "MULTVAR",
            "Multiple-Variable Analysis",
            "Describe/Numeric Data/Multiple-Variable Analysis",
            "Describe",
            "Summary statistics, covariance matrix, and Pearson/Spearman/Kendall correlation matrices with p-values and heatmap visualization.",
            "Multiple Variable Analysis.md",
            {"correlation", "covariance", "multivariate", "pearson", "spearman", "kendall"},
            {"MULTIVARIATE", "CORRELATIONS"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Data columns", InputKind::NumericColumnList, true, "Two or more numeric columns", ""}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Summary Statistics", OutputKind::Table, true, {}},
            {"covariance", "Covariance Matrix", OutputKind::Table, true, {}},
            {"pearson", "Pearson Correlations", OutputKind::Table, true, {}},
            {"spearman", "Spearman Rank Correlations", OutputKind::Table, true, {}},
            {"kendall", "Kendall Tau Correlations", OutputKind::Table, true, {}},
            {"heatmap", "Correlation Heatmap", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(const st::model::DataBook& databook,
                                          const ProcedureRequest& request,
                                          st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const auto data_res = extract_multi_numeric(databook, request, request.input_list("Data"));
        if (!data_res) return data_res.error();
        const auto& md = *data_res;
        const std::size_t k = md.names.size();
        const std::size_t n = md.row_indices.size();
        if (n < 2) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "At least 2 complete cases are required");
        }

        Eigen::MatrixXd mat(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(k));
        for (std::size_t j = 0; j < k; ++j) {
            for (std::size_t i = 0; i < n; ++i) {
                mat(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = md.cols[j][i];
            }
        }

        const Eigen::MatrixXd cov_m = st::math::covariance_matrix(mat);
        const Eigen::MatrixXd corr_m = st::math::correlation_matrix(mat);

        ProcedureOutput out;
        out.procedure_id = "MULTVAR";
        out.title = "Multiple-Variable Analysis";
        out.scalars["complete_cases"] = static_cast<double>(n);
        out.scalars["num_variables"] = static_cast<double>(k);
        if (k >= 2) {
            out.scalars["r_0_1"] = corr_m(0, 1);
            out.scalars["cov_0_1"] = cov_m(0, 1);
        }

        if (request.output_enabled("summary")) {
            TableOutput t;
            t.key = "summary";
            t.title = "Summary Statistics (Complete Cases n = " + std::to_string(n) + ")";
            t.headers = {"Variable", "Count", "Average", "Std. Dev.", "Coeff. of Var. (%)", "Minimum", "Maximum", "Stnd. Skewness", "Stnd. Kurtosis"};
            for (std::size_t j = 0; j < k; ++j) {
                const auto s = st::math::compute_summary_stats(md.cols[j]);
                t.rows.push_back({
                    md.names[j],
                    static_cast<std::int64_t>(s.count),
                    s.mean, s.stddev, opt_cell(s.coeff_of_variation),
                    s.minimum, s.maximum, s.stnd_skewness, s.stnd_kurtosis
                });
            }
            if (md.dropped_rows > 0) {
                t.footnotes.push_back("Incomplete rows omitted: " + std::to_string(md.dropped_rows));
            }
            out.tables.push_back(std::move(t));
        }

        auto build_matrix_table = [&](const std::string& key, const std::string& title, const Eigen::MatrixXd& M, bool with_pvals) {
            TableOutput t;
            t.key = key;
            t.title = title;
            t.headers.push_back("Variable");
            for (const auto& name : md.names) t.headers.push_back(name);
            for (std::size_t i = 0; i < k; ++i) {
                std::vector<CellValue> row;
                row.push_back(md.names[i]);
                for (std::size_t j = 0; j < k; ++j) {
                    row.push_back(M(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)));
                }
                t.rows.push_back(std::move(row));
                if (with_pvals) {
                    std::vector<CellValue> prow;
                    prow.push_back("  (p-value)");
                    for (std::size_t j = 0; j < k; ++j) {
                        if (i == j) prow.push_back(CellValue{std::monostate{}});
                        else prow.push_back(corr_pvalue(M(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)), n));
                    }
                    t.rows.push_back(std::move(prow));
                }
            }
            out.tables.push_back(std::move(t));
        };

        if (request.output_enabled("covariance")) {
            build_matrix_table("covariance", "Covariance Matrix", cov_m, false);
        }
        if (request.output_enabled("pearson")) {
            build_matrix_table("pearson", "Pearson Product-Moment Correlations", corr_m, true);
        }
        if (request.output_enabled("spearman")) {
            Eigen::MatrixXd sp = Eigen::MatrixXd::Identity(static_cast<Eigen::Index>(k), static_cast<Eigen::Index>(k));
            for (std::size_t i = 0; i < k; ++i) {
                for (std::size_t j = i + 1; j < k; ++j) {
                    const double rho = st::math::spearman_rho(md.cols[i], md.cols[j]);
                    sp(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = rho;
                    sp(static_cast<Eigen::Index>(j), static_cast<Eigen::Index>(i)) = rho;
                }
            }
            build_matrix_table("spearman", "Spearman Rank Correlations", sp, true);
        }
        if (request.output_enabled("kendall")) {
            Eigen::MatrixXd kt = Eigen::MatrixXd::Identity(static_cast<Eigen::Index>(k), static_cast<Eigen::Index>(k));
            for (std::size_t i = 0; i < k; ++i) {
                for (std::size_t j = i + 1; j < k; ++j) {
                    const double tau = st::math::kendall_tau(md.cols[i], md.cols[j]);
                    kt(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = tau;
                    kt(static_cast<Eigen::Index>(j), static_cast<Eigen::Index>(i)) = tau;
                }
            }
            build_matrix_table("kendall", "Kendall Tau Correlations", kt, false);
        }

        if (request.output_enabled("heatmap")) {
            PlotSpec p;
            p.key = "heatmap";
            p.title = "Pearson Correlation Matrix Heatmap";
            p.kind = PlotKind::Heatmap;
            p.row_labels = md.names;
            p.col_labels = md.names;
            p.matrix.resize(k, std::vector<double>(k, 0.0));
            for (std::size_t i = 0; i < k; ++i) {
                for (std::size_t j = 0; j < k; ++j) {
                    p.matrix[i][j] = corr_m(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
                }
            }
            out.plots.push_back(std::move(p));
        }

        out.analysis_summary = "Analyzed " + std::to_string(k) + " variables across " +
                               std::to_string(n) + " complete cases.";
        return out;
    }
};

// =============================================================================
//  3. TABULATION — 1-Way Frequency Tabulation
// =============================================================================
class TabulationProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "TABULATION",
            "Tabulation",
            "Describe/Categorical Data/Tabulation",
            "Describe",
            "One-way frequency tabulation showing counts, percentages, cumulative counts, cumulative percentages, and bar chart.",
            "Tabulation.md",
            {"categorical", "frequency", "counts", "bar"},
            {"ONEWAYTAB", "FREQCOUNT"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Data column", InputKind::AnyColumn, true, "Categorical or discrete column", ""}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Frequency Table", OutputKind::Table, true, {}},
            {"barchart", "Bar Chart", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(const st::model::DataBook& databook,
                                          const ProcedureRequest& request,
                                          st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const auto cat_res = extract_category_column(databook, request, request.input_str("Data"));
        if (!cat_res) return cat_res.error();
        const auto& cat = *cat_res;
        if (cat.values.empty()) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "No non-missing values found");
        }

        std::map<std::string, std::int64_t> counts;
        for (const auto& v : cat.values) ++counts[v];
        const auto total = static_cast<double>(cat.values.size());

        ProcedureOutput out;
        out.procedure_id = "TABULATION";
        out.title = "Tabulation - " + cat.name;
        out.scalars["total_count"] = total;
        out.scalars["num_categories"] = static_cast<double>(counts.size());

        std::vector<std::string> labels;
        std::vector<double> yvals, xs;
        TableOutput t;
        t.key = "table";
        t.title = "Frequency Tabulation for " + cat.name;
        t.headers = {"Value", "Frequency", "Relative Frequency (%)", "Cumulative Frequency", "Cum. Rel. Freq. (%)"};
        std::int64_t cum = 0;
        std::size_t idx = 0;
        for (const auto& [val, cnt] : counts) {
            cum += cnt;
            const double pct = 100.0 * static_cast<double>(cnt) / total;
            const double cpct = 100.0 * static_cast<double>(cum) / total;
            t.rows.push_back({val, cnt, pct, cum, cpct});
            labels.push_back(val);
            yvals.push_back(static_cast<double>(cnt));
            xs.push_back(static_cast<double>(idx++));
        }
        if (cat.missing_count > 0) {
            t.footnotes.push_back("Missing values excluded: " + std::to_string(cat.missing_count));
        }
        if (request.output_enabled("table")) {
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("barchart")) {
            PlotSpec p;
            p.key = "barchart";
            p.title = "Bar Chart of " + cat.name;
            p.kind = PlotKind::Bar;
            p.x_label = cat.name;
            p.y_label = "Frequency";
            PlotSeries s;
            s.name = cat.name;
            s.kind = PlotKind::Bar;
            s.x = xs;
            s.y = yvals;
            s.labels = labels;
            s.color = palette_color(0);
            p.series.push_back(std::move(s));
            out.plots.push_back(std::move(p));
        }

        out.analysis_summary = std::to_string(counts.size()) + " distinct values across " +
                               std::to_string(cat.values.size()) + " observations.";
        return out;
    }
};

// =============================================================================
//  4. FTABLE — Numeric Frequency Table
// =============================================================================
class FTableProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "FTABLE",
            "Frequency Tables",
            "Describe/Numeric Data/Frequency Tabulation",
            "Describe",
            "Numeric frequency distribution with configurable class count and limits, midpoints, relative/cumulative frequencies, and histogram.",
            "Frequency Tables.md",
            {"frequency", "bins", "histogram", "numeric"},
            {"FREQTABLE"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Data", InputKind::NumericColumn, true, "Numeric column", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"nbins", "Number of classes (0=auto)", OptionKind::Int, 0, 0.0, 200.0, true, {}, "Number of histogram classes"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Frequency Table", OutputKind::Table, true, {}},
            {"histogram", "Frequency Histogram", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(const st::model::DataBook& databook,
                                          const ProcedureRequest& request,
                                          st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const auto data_res = extract_numeric_column(databook, request, request.input_str("Data"));
        if (!data_res) return data_res.error();
        const auto& col = *data_res;
        if (col.values.empty()) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "No valid numeric observations");
        }
        const int nbins = request.option_int("nbins", request.preferences.default_bins);
        const auto hist = st::math::compute_histogram(col.values, nbins);

        ProcedureOutput out;
        out.procedure_id = "FTABLE";
        out.title = "Frequency Table - " + col.name;
        out.scalars["count"] = static_cast<double>(col.values.size());
        out.scalars["nbins"] = static_cast<double>(hist.counts.size());
        out.scalars["bin_width"] = hist.bin_width;

        if (request.output_enabled("table")) {
            TableOutput t;
            t.key = "table";
            t.title = "Frequency Table for " + col.name;
            t.headers = {"Class", "Lower Limit", "Upper Limit", "Midpoint", "Frequency", "Relative Frequency", "Cum. Freq.", "Cum. Rel. Freq."};
            std::int64_t cum = 0;
            for (std::size_t i = 0; i < hist.counts.size(); ++i) {
                cum += static_cast<std::int64_t>(hist.counts[i]);
                t.rows.push_back({
                    static_cast<std::int64_t>(i + 1),
                    hist.edges[i], hist.edges[i + 1], hist.midpoints[i],
                    static_cast<std::int64_t>(hist.counts[i]),
                    hist.rel_freq[i], cum, hist.cum_freq[i]
                });
            }
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("histogram")) {
            PlotSpec p;
            p.key = "histogram";
            p.title = "Histogram of " + col.name;
            p.kind = PlotKind::Histogram;
            p.x_label = col.name;
            p.y_label = "Frequency";
            PlotSeries s;
            s.name = col.name;
            s.kind = PlotKind::Histogram;
            s.x = hist.midpoints;
            for (std::size_t c : hist.counts) s.y.push_back(static_cast<double>(c));
            s.lower.assign(hist.edges.begin(), hist.edges.end() - 1);
            s.upper.assign(hist.edges.begin() + 1, hist.edges.end());
            s.color = palette_color(1);
            p.series.push_back(std::move(s));
            out.plots.push_back(std::move(p));
        }

        out.analysis_summary = std::to_string(hist.counts.size()) + " classes (width = " +
                               fmt_num(hist.bin_width) + ") over " + std::to_string(col.values.size()) + " observations.";
        return out;
    }
};

// =============================================================================
//  5. CROSSTABS — 2-Way Crosstabulation
// =============================================================================
class CrosstabsProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "CROSSTABS",
            "Crosstabulation",
            "Describe/Categorical Data/Crosstabulation",
            "Describe",
            "Two-way crosstabulation table with counts, row/column/total percentages, and heatmap / grouped bar visualization.",
            "Crosstabulation.md",
            {"crosstab", "two-way", "categorical", "heatmap"},
            {"CROSSTAB", "TWOWAY"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"RowVar", "Row variable", InputKind::AnyColumn, true, "Row factor column", ""},
            {"ColVar", "Column variable", InputKind::AnyColumn, true, "Column factor column", ""},
            {"Frequencies", "Frequencies (optional)", InputKind::NumericColumn, false, "Optional count/weight column", ""}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Crosstabulation Table", OutputKind::Table, true, {}},
            {"heatmap", "Count Heatmap", OutputKind::Plot, true, {}},
            {"barchart", "Grouped Bar Chart", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(const st::model::DataBook& databook,
                                          const ProcedureRequest& request,
                                          st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const auto ct_res = extract_contingency(databook, request,
                                                request.input_str("RowVar"),
                                                request.input_str("ColVar"),
                                                request.input_str("Frequencies"));
        if (!ct_res) return ct_res.error();
        const auto& ct = *ct_res;
        const auto R = static_cast<std::size_t>(ct.counts.rows());
        const auto C = static_cast<std::size_t>(ct.counts.cols());
        const Eigen::VectorXd rsum = ct.counts.rowwise().sum();
        const Eigen::VectorXd csum = ct.counts.colwise().sum();

        ProcedureOutput out;
        out.procedure_id = "CROSSTABS";
        out.title = "Crosstabulation: " + ct.row_name + " by " + ct.col_name;
        out.scalars["total"] = ct.total;
        out.scalars["rows"] = static_cast<double>(R);
        out.scalars["cols"] = static_cast<double>(C);

        if (request.output_enabled("table")) {
            TableOutput t;
            t.key = "table";
            t.title = "Crosstabulation of " + ct.row_name + " by " + ct.col_name;
            t.headers = {ct.row_name};
            for (const auto& cl : ct.col_levels) t.headers.push_back(cl);
            t.headers.push_back("Row Total");

            for (std::size_t i = 0; i < R; ++i) {
                const auto ri = static_cast<Eigen::Index>(i);
                std::vector<CellValue> r_cnt = {ct.row_levels[i]};
                std::vector<CellValue> r_rpct = {"  (Row %)"};
                std::vector<CellValue> r_cpct = {"  (Col %)"};
                std::vector<CellValue> r_tpct = {"  (Total %)"};
                for (std::size_t j = 0; j < C; ++j) {
                    const auto cj = static_cast<Eigen::Index>(j);
                    const double v = ct.counts(ri, cj);
                    r_cnt.push_back(v);
                    r_rpct.push_back(rsum(ri) > 0.0 ? 100.0 * v / rsum(ri) : 0.0);
                    r_cpct.push_back(csum(cj) > 0.0 ? 100.0 * v / csum(cj) : 0.0);
                    r_tpct.push_back(ct.total > 0.0 ? 100.0 * v / ct.total : 0.0);
                }
                r_cnt.push_back(rsum(ri));
                r_rpct.push_back(100.0);
                r_cpct.push_back(CellValue{std::monostate{}});
                r_tpct.push_back(ct.total > 0.0 ? 100.0 * rsum(ri) / ct.total : 0.0);
                t.rows.push_back(std::move(r_cnt));
                t.rows.push_back(std::move(r_rpct));
                t.rows.push_back(std::move(r_cpct));
                t.rows.push_back(std::move(r_tpct));
            }
            std::vector<CellValue> tot_row = {"Col Total"};
            for (std::size_t j = 0; j < C; ++j) tot_row.push_back(csum(static_cast<Eigen::Index>(j)));
            tot_row.push_back(ct.total);
            t.rows.push_back(std::move(tot_row));
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("heatmap")) {
            PlotSpec p;
            p.key = "heatmap";
            p.title = "Crosstabulation Heatmap";
            p.kind = PlotKind::Heatmap;
            p.x_label = ct.col_name;
            p.y_label = ct.row_name;
            p.row_labels = ct.row_levels;
            p.col_labels = ct.col_levels;
            p.matrix.resize(R, std::vector<double>(C, 0.0));
            for (std::size_t i = 0; i < R; ++i) {
                for (std::size_t j = 0; j < C; ++j) {
                    p.matrix[i][j] = ct.counts(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
                }
            }
            out.plots.push_back(std::move(p));
        }

        if (request.output_enabled("barchart")) {
            PlotSpec p;
            p.key = "barchart";
            p.title = "Grouped Bar Chart: " + ct.row_name + " by " + ct.col_name;
            p.kind = PlotKind::Bar;
            p.x_label = ct.row_name;
            p.y_label = "Count";
            for (std::size_t j = 0; j < C; ++j) {
                PlotSeries s;
                s.name = ct.col_levels[j];
                s.kind = PlotKind::Bar;
                s.labels = ct.row_levels;
                for (std::size_t i = 0; i < R; ++i) {
                    s.x.push_back(static_cast<double>(i));
                    s.y.push_back(ct.counts(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)));
                }
                s.color = palette_color(j);
                p.series.push_back(std::move(s));
            }
            out.plots.push_back(std::move(p));
        }

        out.analysis_summary = std::to_string(R) + "x" + std::to_string(C) + " crosstabulation, total count = " + fmt_num(ct.total) + ".";
        return out;
    }
};

// =============================================================================
//  6. CONTINGENCY — Contingency Tables & Independence Tests
// =============================================================================
class ContingencyProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "CONTINGENCY",
            "Contingency Tables",
            "Describe/Categorical Data/Contingency Tables",
            "Describe",
            "Chi-squared test of independence, Yates correction & Fisher's exact test for 2x2 tables, Cramér's V, Phi, contingency coefficient, expected counts, and standardized residuals.",
            "Contingency Tables.md",
            {"chi2", "fisher", "cramers_v", "independence", "categorical"},
            {"CONTINGENCYTABLE", "CHISQ_INDEP"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"RowVar", "Row variable", InputKind::AnyColumn, true, "Row categorical column", ""},
            {"ColVar", "Column variable", InputKind::AnyColumn, true, "Column categorical column", ""},
            {"Frequencies", "Frequencies (optional)", InputKind::NumericColumn, false, "Optional frequency weight column", ""}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"counts", "Observed & Expected Counts", OutputKind::Table, true, {}},
            {"tests", "Tests of Independence", OutputKind::Table, true, {}},
            {"measures", "Association Measures", OutputKind::Table, true, {}},
            {"mosaic", "Standardized Residuals Heatmap", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(const st::model::DataBook& databook,
                                          const ProcedureRequest& request,
                                          st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const auto ct_res = extract_contingency(databook, request,
                                                request.input_str("RowVar"),
                                                request.input_str("ColVar"),
                                                request.input_str("Frequencies"));
        if (!ct_res) return ct_res.error();
        const auto& ct = *ct_res;
        const auto R = static_cast<std::size_t>(ct.counts.rows());
        const auto C = static_cast<std::size_t>(ct.counts.cols());
        if (R < 2 || C < 2) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "Contingency analysis requires at least a 2x2 table");
        }

        const auto res = compute_chi2_independence(ct.counts);

        ProcedureOutput out;
        out.procedure_id = "CONTINGENCY";
        out.title = "Contingency Table Analysis: " + ct.row_name + " by " + ct.col_name;
        out.scalars["chi2"] = res.chi2;
        out.scalars["df"] = res.df;
        out.scalars["p_value"] = res.p_value;
        out.scalars["cramers_v"] = res.cramers_v;
        out.scalars["phi"] = res.phi;
        out.scalars["contingency_coeff"] = res.contingency_coeff;

        if (res.p_value < 0.05) {
            out.alert_status = "warning";
        }

        int small_expected = 0;
        for (Eigen::Index i = 0; i < res.expected.rows(); ++i) {
            for (Eigen::Index j = 0; j < res.expected.cols(); ++j) {
                if (res.expected(i, j) < 5.0) ++small_expected;
            }
        }
        if (small_expected > 0) {
            out.warnings.push_back(std::to_string(small_expected) + " cell(s) have expected count < 5.");
        }

        if (request.output_enabled("counts")) {
            TableOutput t;
            t.key = "counts";
            t.title = "Observed, Expected, and Standardized Residuals";
            t.headers = {ct.row_name};
            for (const auto& cl : ct.col_levels) t.headers.push_back(cl);
            for (std::size_t i = 0; i < R; ++i) {
                const auto ri = static_cast<Eigen::Index>(i);
                std::vector<CellValue> ro = {ct.row_levels[i] + " (Obs)"};
                std::vector<CellValue> re = {"  (Expected)"};
                std::vector<CellValue> rs = {"  (Std. Resid)"};
                for (std::size_t j = 0; j < C; ++j) {
                    const auto cj = static_cast<Eigen::Index>(j);
                    ro.push_back(ct.counts(ri, cj));
                    re.push_back(res.expected(ri, cj));
                    rs.push_back(res.std_residuals(ri, cj));
                }
                t.rows.push_back(std::move(ro));
                t.rows.push_back(std::move(re));
                t.rows.push_back(std::move(rs));
            }
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("tests")) {
            TableOutput t;
            t.key = "tests";
            t.title = "Tests of Independence";
            t.headers = {"Test", "Statistic", "DF", "P-Value"};
            t.rows.push_back({"Pearson Chi-Square", res.chi2, res.df, res.p_value});
            if (R == 2 && C == 2) {
                t.rows.push_back({"Yates' Continuity Corrected", res.yates_chi2, 1.0, res.yates_p_value});
                const auto a = static_cast<std::int64_t>(std::llround(ct.counts(0, 0)));
                const auto b = static_cast<std::int64_t>(std::llround(ct.counts(0, 1)));
                const auto c = static_cast<std::int64_t>(std::llround(ct.counts(1, 0)));
                const auto d = static_cast<std::int64_t>(std::llround(ct.counts(1, 1)));
                const auto fe = compute_fisher_exact_2x2(a, b, c, d);
                t.rows.push_back({"Fisher's Exact (two-sided)", fe.odds_ratio, CellValue{std::monostate{}}, fe.p_two_sided});
                t.rows.push_back({"Fisher's Exact (left-tail)", CellValue{std::monostate{}}, CellValue{std::monostate{}}, fe.p_left});
                t.rows.push_back({"Fisher's Exact (right-tail)", CellValue{std::monostate{}}, CellValue{std::monostate{}}, fe.p_right});
                out.scalars["fisher_pvalue"] = fe.p_two_sided;
                out.scalars["odds_ratio"] = fe.odds_ratio;
            }
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("measures")) {
            TableOutput t;
            t.key = "measures";
            t.title = "Measures of Association";
            t.headers = {"Statistic", "Value"};
            t.rows = {
                {"Phi coefficient", res.phi},
                {"Cramér's V", res.cramers_v},
                {"Contingency coefficient (C)", res.contingency_coeff}
            };
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("mosaic")) {
            PlotSpec p;
            p.key = "mosaic";
            p.title = "Standardized Residuals Heatmap";
            p.kind = PlotKind::Heatmap;
            p.x_label = ct.col_name;
            p.y_label = ct.row_name;
            p.row_labels = ct.row_levels;
            p.col_labels = ct.col_levels;
            p.matrix.resize(R, std::vector<double>(C, 0.0));
            for (std::size_t i = 0; i < R; ++i) {
                for (std::size_t j = 0; j < C; ++j) {
                    p.matrix[i][j] = res.std_residuals(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
                }
            }
            out.plots.push_back(std::move(p));
        }

        out.analysis_summary = "Chi-square = " + fmt_num(res.chi2) + ", df = " + fmt_num(res.df, 2) +
                               ", p = " + fmt_num(res.p_value) + ", Cramér's V = " + fmt_num(res.cramers_v) + ".";
        return out;
    }
};

// =============================================================================
//  7. PARETO — Pareto Analysis
// =============================================================================
class ParetoProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "PARETO",
            "Pareto Analysis",
            "Describe/Categorical Data/Pareto Analysis",
            "Describe",
            "Sorts defect/category frequencies descending with cumulative percentages and produces a Pareto bar+line chart.",
            "Pareto Analysis.md",
            {"pareto", "quality", "defects", "80-20"},
            {"PARETOCHART"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Category", "Category", InputKind::AnyColumn, true, "Defect or category column", ""},
            {"Counts", "Counts (optional)", InputKind::NumericColumn, false, "Optional count/cost column", ""}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Pareto Summary Table", OutputKind::Table, true, {}},
            {"pareto", "Pareto Chart", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(const st::model::DataBook& databook,
                                          const ProcedureRequest& request,
                                          st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const auto* ccol = databook.resolve_column(request.input_str("Category"));
        if (!ccol) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Category column not found");
        }
        const std::string cnt_name = request.input_str("Counts");
        const st::model::Column* vcol = cnt_name.empty() ? nullptr : databook.resolve_column(cnt_name);

        std::map<std::string, double> tally;
        for (std::size_t r = 0; r < ccol->size(); ++r) {
            if (request.is_row_excluded(r) || ccol->is_missing(r)) continue;
            double w = 1.0;
            if (vcol) {
                if (r >= vcol->size()) continue;
                w = vcol->as_double(r);
                if (!st::core::is_finite_data(w) || w < 0.0) continue;
            }
            tally[ccol->as_string(r)] += w;
        }
        if (tally.empty()) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "No valid categories found");
        }

        std::vector<std::pair<std::string, double>> items(tally.begin(), tally.end());
        std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
            if (a.second != b.second) return a.second > b.second;
            return a.first < b.first;
        });
        double total = 0.0;
        for (const auto& [k, v] : items) { (void)k; total += v; }

        ProcedureOutput out;
        out.procedure_id = "PARETO";
        out.title = "Pareto Analysis - " + ccol->name;
        out.scalars["total"] = total;
        out.scalars["top_category_pct"] = total > 0.0 ? 100.0 * items.front().second / total : 0.0;
        out.scalars["num_categories"] = static_cast<double>(items.size());

        std::vector<std::string> labels;
        std::vector<double> xs, ys, cum_pcts;
        double cum = 0.0;
        TableOutput t;
        t.key = "table";
        t.title = "Pareto Summary for " + ccol->name;
        t.headers = {"Rank", "Category", "Count", "Percent", "Cum. Count", "Cum. Percent"};
        for (std::size_t i = 0; i < items.size(); ++i) {
            cum += items[i].second;
            const double pct = total > 0.0 ? 100.0 * items[i].second / total : 0.0;
            const double cpct = total > 0.0 ? 100.0 * cum / total : 0.0;
            t.rows.push_back({static_cast<std::int64_t>(i + 1), items[i].first, items[i].second, pct, cum, cpct});
            labels.push_back(items[i].first);
            xs.push_back(static_cast<double>(i));
            ys.push_back(items[i].second);
            cum_pcts.push_back(cpct);
        }
        if (request.output_enabled("table")) {
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("pareto")) {
            PlotSpec p;
            p.key = "pareto";
            p.title = "Pareto Chart of " + ccol->name;
            p.kind = PlotKind::Pareto;
            p.x_label = ccol->name;
            p.y_label = "Count";
            PlotSeries bars;
            bars.name = "Count";
            bars.kind = PlotKind::Bar;
            bars.x = xs;
            bars.y = ys;
            bars.labels = labels;
            bars.color = palette_color(0);
            PlotSeries line;
            line.name = "Cumulative %";
            line.kind = PlotKind::Line;
            line.x = xs;
            line.y = cum_pcts;
            line.show_line = true;
            line.show_markers = true;
            line.color = "#DC2626";
            p.series.push_back(std::move(bars));
            p.series.push_back(std::move(line));
            p.ref_lines.push_back({true, 80.0, "80%", "#16A34A", "dash"});
            out.plots.push_back(std::move(p));
        }

        out.analysis_summary = "Top category '" + items.front().first + "' accounts for " +
                               fmt_num(out.scalars["top_category_pct"], 4) + "% of total (" + fmt_num(total) + ").";
        return out;
    }
};

// =============================================================================
//  8. ROWSTATS — Rowwise Statistics
// =============================================================================
class RowStatsProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "ROWSTATS",
            "Rowwise Statistics",
            "Describe/Numeric Data/Rowwise Statistics",
            "Describe",
            "Computes row-by-row mean, standard deviation, min, max, median, sum, and non-missing count across multiple numeric columns with saveable outputs.",
            "Rowwise Statistics.md",
            {"rowwise", "aggregate", "transform"},
            {"ROWSTATISTICS"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Columns", InputKind::NumericColumnList, true, "Two or more numeric columns", ""}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Rowwise Statistics", OutputKind::Table, true, {}}
        };
    }

    std::vector<SaveItemSpec> save_items() const override {
        return {
            {"mean", "Row Mean", "ROW_MEAN", "Row-wise arithmetic mean"},
            {"stddev", "Row Std. Dev.", "ROW_SD", "Row-wise sample standard deviation"},
            {"min", "Row Minimum", "ROW_MIN", "Row-wise minimum"},
            {"max", "Row Maximum", "ROW_MAX", "Row-wise maximum"},
            {"median", "Row Median", "ROW_MEDIAN", "Row-wise median"},
            {"sum", "Row Sum", "ROW_SUM", "Row-wise sum"},
            {"count", "Row Count", "ROW_COUNT", "Count of non-missing values per row"}
        };
    }

    st::core::Result<ProcedureOutput> run(const st::model::DataBook& databook,
                                          const ProcedureRequest& request,
                                          st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const auto names = request.input_list("Data");
        if (names.empty()) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "At least one numeric column is required");
        }
        std::vector<const st::model::Column*> cols;
        std::size_t nrows = 0;
        for (const auto& name : names) {
            const auto* c = databook.resolve_column(name);
            if (!c || c->type == st::model::ColumnType::Text) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Invalid numeric column: " + name);
            }
            cols.push_back(c);
            nrows = std::max(nrows, c->size());
        }

        const double nan = std::numeric_limits<double>::quiet_NaN();
        std::vector<double> r_mean(nrows, nan), r_sd(nrows, nan), r_min(nrows, nan),
                            r_max(nrows, nan), r_med(nrows, nan), r_sum(nrows, nan), r_cnt(nrows, 0.0);

        TableOutput t;
        t.key = "table";
        t.title = "Rowwise Statistics";
        t.headers = {"Row", "Count", "Mean", "Std. Dev.", "Min", "Median", "Max", "Sum"};

        for (std::size_t r = 0; r < nrows; ++r) {
            std::vector<double> vals;
            for (const auto* c : cols) {
                if (r < c->size()) {
                    const double v = c->as_double(r);
                    if (st::core::is_finite_data(v)) vals.push_back(v);
                }
            }
            r_cnt[r] = static_cast<double>(vals.size());
            if (!vals.empty()) {
                const auto s = st::math::compute_summary_stats(vals);
                r_mean[r] = s.mean;
                r_sd[r] = (vals.size() >= 2) ? s.stddev : nan;
                r_min[r] = s.minimum;
                r_med[r] = s.median;
                r_max[r] = s.maximum;
                r_sum[r] = s.sum;
            }
            if (static_cast<int>(r) < request.preferences.max_table_rows) {
                t.rows.push_back({
                    static_cast<std::int64_t>(r + 1),
                    static_cast<std::int64_t>(vals.size()),
                    std::isfinite(r_mean[r]) ? CellValue{r_mean[r]} : CellValue{std::monostate{}},
                    std::isfinite(r_sd[r]) ? CellValue{r_sd[r]} : CellValue{std::monostate{}},
                    std::isfinite(r_min[r]) ? CellValue{r_min[r]} : CellValue{std::monostate{}},
                    std::isfinite(r_med[r]) ? CellValue{r_med[r]} : CellValue{std::monostate{}},
                    std::isfinite(r_max[r]) ? CellValue{r_max[r]} : CellValue{std::monostate{}},
                    std::isfinite(r_sum[r]) ? CellValue{r_sum[r]} : CellValue{std::monostate{}}
                });
            }
        }

        ProcedureOutput out;
        out.procedure_id = "ROWSTATS";
        out.title = "Rowwise Statistics";
        out.scalars["rows"] = static_cast<double>(nrows);
        out.scalars["cols"] = static_cast<double>(cols.size());
        if (request.output_enabled("table")) out.tables.push_back(std::move(t));
        out.saveable_columns.push_back({"mean", st::model::Column::make_numeric("ROW_MEAN", std::move(r_mean))});
        out.saveable_columns.push_back({"stddev", st::model::Column::make_numeric("ROW_SD", std::move(r_sd))});
        out.saveable_columns.push_back({"min", st::model::Column::make_numeric("ROW_MIN", std::move(r_min))});
        out.saveable_columns.push_back({"max", st::model::Column::make_numeric("ROW_MAX", std::move(r_max))});
        out.saveable_columns.push_back({"median", st::model::Column::make_numeric("ROW_MEDIAN", std::move(r_med))});
        out.saveable_columns.push_back({"sum", st::model::Column::make_numeric("ROW_SUM", std::move(r_sum))});
        out.saveable_columns.push_back({"count", st::model::Column::make_numeric("ROW_COUNT", std::move(r_cnt))});
        out.analysis_summary = "Computed rowwise statistics across " + std::to_string(cols.size()) +
                               " columns for " + std::to_string(nrows) + " rows.";
        return out;
    }
};

// =============================================================================
//  9. SUBSET — Subset (Grouped) Analysis
// =============================================================================
class SubsetProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "SUBSET",
            "Subset Analysis",
            "Describe/Numeric Data/Subset Analysis",
            "Describe",
            "Grouped summary statistics stratified by a factor column with side-by-side boxplot comparison.",
            "Subset Analysis.md",
            {"grouped", "stratified", "subset", "boxplot"},
            {"GROUPEDSTATS", "STRATIFIED"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Data column", InputKind::NumericColumn, true, "Numeric measurement column", ""},
            {"Group", "Grouping factor", InputKind::AnyColumn, true, "Factor/category column defining subsets", ""}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Summary by Group", OutputKind::Table, true, {}},
            {"boxplot", "Comparison Boxplot", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(const st::model::DataBook& databook,
                                          const ProcedureRequest& request,
                                          st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const auto gd_res = extract_grouped_numeric(databook, request,
                                                    request.input_str("Data"),
                                                    request.input_str("Group"));
        if (!gd_res) return gd_res.error();
        const auto& gd = *gd_res;

        ProcedureOutput out;
        out.procedure_id = "SUBSET";
        out.title = "Subset Analysis: " + gd.data_name + " by " + gd.group_name;
        out.scalars["num_groups"] = static_cast<double>(gd.group_order.size());

        TableOutput t;
        t.key = "summary";
        t.title = "Summary Statistics by " + gd.group_name;
        t.headers = {"Group", "Count", "Average", "Std. Dev.", "Median", "IQR", "Min", "Max", "Stnd. Skew.", "Stnd. Kurt."};

        PlotSpec p;
        p.key = "boxplot";
        p.title = "Box-and-Whisker Plot: " + gd.data_name + " by " + gd.group_name;
        p.kind = PlotKind::BoxWhisker;
        p.x_label = gd.group_name;
        p.y_label = gd.data_name;

        std::size_t idx = 0;
        for (const auto& grp : gd.group_order) {
            const auto& vals = gd.groups.at(grp);
            const auto sorted = st::math::clean_and_sort(vals);
            const auto s = st::math::compute_summary_stats(sorted);
            t.rows.push_back({
                grp, static_cast<std::int64_t>(s.count),
                s.mean, s.stddev, s.median, s.iqr,
                s.minimum, s.maximum, s.stnd_skewness, s.stnd_kurtosis
            });

            const double lo_f = s.q1 - 1.5 * s.iqr;
            const double hi_f = s.q3 + 1.5 * s.iqr;
            double w_lo = s.minimum, w_hi = s.maximum;
            for (double v : sorted) { if (v >= lo_f) { w_lo = v; break; } }
            for (auto it = sorted.rbegin(); it != sorted.rend(); ++it) { if (*it <= hi_f) { w_hi = *it; break; } }

            PlotSeries bs;
            bs.name = grp;
            bs.kind = PlotKind::BoxWhisker;
            bs.x = {static_cast<double>(idx + 1)};
            bs.y = {s.mean};
            bs.lower = {s.q1};
            bs.upper = {s.q3};
            bs.extra = {s.median, w_lo, w_hi};
            bs.labels = {grp};
            bs.color = palette_color(idx);
            p.series.push_back(std::move(bs));
            ++idx;
        }

        if (request.output_enabled("summary")) out.tables.push_back(std::move(t));
        if (request.output_enabled("boxplot")) out.plots.push_back(std::move(p));
        out.analysis_summary = "Summarized " + gd.data_name + " across " +
                               std::to_string(gd.group_order.size()) + " subsets of " + gd.group_name + ".";
        return out;
    }
};

}  // namespace

void register_basic_describe_procedures(ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<OneVarProcedure>());
    registry.register_procedure(std::make_shared<MultVarProcedure>());
    registry.register_procedure(std::make_shared<TabulationProcedure>());
    registry.register_procedure(std::make_shared<FTableProcedure>());
    registry.register_procedure(std::make_shared<CrosstabsProcedure>());
    registry.register_procedure(std::make_shared<ContingencyProcedure>());
    registry.register_procedure(std::make_shared<ParetoProcedure>());
    registry.register_procedure(std::make_shared<RowStatsProcedure>());
    registry.register_procedure(std::make_shared<SubsetProcedure>());
}

}  // namespace st::proc
