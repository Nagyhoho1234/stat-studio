// =============================================================================
//  proc_basic.cpp — ONEVAR, MULTVAR, TABULATION, FTABLE, CROSSTABS,
//                   CONTINGENCY, ROWSTATS, SUBSET
// =============================================================================

#include "describe_association.hpp"
#include "describe_helpers.hpp"

#include "st/engine/registry.hpp"
#include "st/math/descriptive.hpp"
#include "st/math/distributions.hpp"
#include "st/math/goodness_of_fit.hpp"
#include "st/math/linalg.hpp"
#include "st/math/nonparametric.hpp"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <random>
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

// Undefined statistics are blank in the tables and absent from the scalars.
void drop_undefined_scalars(ProcedureOutput& out) {
    std::erase_if(out.scalars, [](const auto& kv) { return std::isnan(kv.second); });
}

std::string dropped_rows_note(std::size_t count) {
    return "Rows omitted because of missing values: " + std::to_string(count);
}

// Box-and-whisker data: one entry per group with lower/upper = quartiles, extra = median, y = mean and
// size/z = whisker ends. Whiskers reach the most extreme values within 1.5 interquartile ranges of the box;
// values beyond them form a separate scatter series.
class BoxSeries {
public:
    explicit BoxSeries(const std::string& color) {
        box_.name = "Box & Whisker";
        box_.kind = PlotKind::BoxWhisker;
        box_.color = color;
        outside_.name = "Outside points";
        outside_.kind = PlotKind::Scatter;
        outside_.color = color;
    }

    // rows: source row of each value, or empty when unknown.
    void add(const std::string& label, const st::math::SummaryStats& stats, const std::vector<double>& values,
             const std::vector<std::size_t>& rows = {}) {
        const double position = static_cast<double>(box_.x.size() + 1);
        const double reach = 1.5 * stats.iqr;
        double low = stats.q1, high = stats.q3;
        for (std::size_t i = 0; i < values.size(); ++i) {
            const double v = values[i];
            if (v < stats.q1 - reach || v > stats.q3 + reach) {
                outside_.x.push_back(position);
                outside_.y.push_back(v);
                if (!rows.empty()) outside_.row_indices.push_back(rows[i]);
            } else {
                low = std::min(low, v);
                high = std::max(high, v);
            }
        }
        box_.x.push_back(position);
        box_.y.push_back(stats.mean);
        box_.lower.push_back(stats.q1);
        box_.upper.push_back(stats.q3);
        box_.extra.push_back(stats.median);
        box_.size.push_back(low);
        box_.z.push_back(high);
        box_.labels.push_back(label);
    }

    void append_to(PlotSpec& plot) {
        plot.series.push_back(std::move(box_));
        if (!outside_.x.empty()) plot.series.push_back(std::move(outside_));
    }

private:
    PlotSeries box_;
    PlotSeries outside_;
};

using st::math::Alternative;

std::optional<Alternative> parse_alternative(const std::string& name) {
    const std::string s = to_lower_ascii(name);
    if (s == "two-sided") return Alternative::TwoSided;
    if (s == "greater") return Alternative::Greater;
    if (s == "less") return Alternative::Less;
    return std::nullopt;
}

struct BootstrapStatistics {  // each sorted
    std::vector<double> mean;
    std::vector<double> stddev;
    std::vector<double> median;
};

// Statistics of `samples` subsamples of size n, drawn with replacement. n must be at least 2.
st::core::Result<BootstrapStatistics> bootstrap_statistics(const std::vector<double>& data, int samples, std::uint64_t seed,
                                                           const st::core::JobContext& job) {
    BootstrapStatistics out;
    std::mt19937_64 engine(seed);
    std::uniform_int_distribution<std::size_t> pick(0, data.size() - 1);
    const std::size_t n = data.size();
    const double nd = static_cast<double>(n);
    std::vector<double> x(n);
    std::size_t work = 0;
    for (int s = 0; s < samples; ++s) {
        work += n;
        if (work > 1000000) {
            work = 0;
            if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        double sum = 0.0;
        for (double& v : x) {
            v = data[pick(engine)];
            sum += v;
        }
        const double mean = sum / nd;
        double ss = 0.0;
        for (const double v : x) ss += (v - mean) * (v - mean);
        const auto mid = x.begin() + static_cast<std::ptrdiff_t>(n / 2);
        std::nth_element(x.begin(), mid, x.end());
        const double upper = *mid;
        out.mean.push_back(mean);
        out.stddev.push_back(std::sqrt(ss / (nd - 1.0)));
        out.median.push_back(n % 2 == 1 ? upper : 0.5 * (upper + *std::max_element(x.begin(), mid)));
    }
    std::sort(out.mean.begin(), out.mean.end());
    std::sort(out.stddev.begin(), out.stddev.end());
    std::sort(out.median.begin(), out.median.end());
    return out;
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
            {"confidence_level", "Confidence level (%)", OptionKind::Double, nullptr, 50.0, 99.99, true, {}, "Confidence level for intervals; blank = system preference"},
            {"null_mean", "Null hypothesis mean/median", OptionKind::Double, 0.0, 0.0, 0.0, false, {}, "Hypothesized location for t, sign, and signed-rank tests"},
            {"alternative", "Alternative for mean/median", OptionKind::Enum, "two-sided", 0.0, 0.0, false,
             {"two-sided", "greater", "less"}, "Direction of the alternative hypothesis of the t, sign and signed-rank tests"},
            {"null_sigma", "Null hypothesis std. deviation", OptionKind::Double, nullptr, 0.0, 0.0, false, {},
             "Hypothesized standard deviation for the chi-squared test; blank = test not performed"},
            {"sigma_alternative", "Alternative for std. deviation", OptionKind::Enum, "two-sided", 0.0, 0.0, false,
             {"two-sided", "greater", "less"}, "Direction of the alternative hypothesis of the chi-squared test"},
            {"interval_type", "Interval type", OptionKind::Enum, "two-sided", 0.0, 0.0, false,
             {"two-sided", "lower", "upper"}, "Confidence interval, or a one-sided lower or upper confidence bound"},
            {"bootstrap", "Include bootstrap intervals", OptionKind::Bool, false, 0.0, 0.0, false, {},
             "Percentile bootstrap intervals for the mean, median and standard deviation"},
            {"bootstrap_samples", "Number of subsamples", OptionKind::Int, 500, 100.0, 100000.0, true, {},
             "Subsamples of size n drawn with replacement"},
            {"seed", "Random seed", OptionKind::Int, 42, 0.0, 2147483647.0, true, {},
             "The same seed gives the same bootstrap intervals"},
            {"nbins", "Histogram bins (0=auto)", OptionKind::Int, nullptr, 0.0, 200.0, true, {}, "Number of histogram/frequency table classes; blank = system preference"},
            {"trim_pct", "Trimmed mean (%)", OptionKind::Double, nullptr, 0.0, 45.0, true, {}, "Trimming percentage for each tail; blank = system preference"},
            {"winsor_pct", "Winsorized (%)", OptionKind::Double, nullptr, 0.0, 45.0, true, {}, "Winsorizing percentage for each tail; blank = system preference"}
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
        const auto alternative = parse_alternative(request.option_str("alternative", "two-sided"));
        const auto sigma_alternative = parse_alternative(request.option_str("sigma_alternative", "two-sided"));
        if (!alternative || !sigma_alternative) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "The alternative must be two-sided, greater or less");
        }
        const auto sigma0 = optional_double(request, "null_sigma");
        if (sigma0 && !(*sigma0 > 0.0 && std::isfinite(*sigma0))) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "null_sigma must be greater than 0");
        }
        const std::string interval_type = to_lower_ascii(request.option_str("interval_type", "two-sided"));
        const bool lower_only = interval_type == "lower";
        const bool upper_only = interval_type == "upper";
        if (!lower_only && !upper_only && interval_type != "two-sided") {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "interval_type must be two-sided, lower or upper");
        }
        const int nbins_opt = request.option_int("nbins", request.preferences.default_bins);
        const double trim_frac = request.option_double("trim_pct", request.preferences.trimmed_mean_percent) / 100.0;
        const double winsor_frac = request.option_double("winsor_pct", request.preferences.winsorized_percent) / 100.0;

        const auto sorted = st::math::clean_and_sort(col.values);
        const auto stats = describe_stats(sorted, trim_frac, winsor_frac);
        const bool constant = is_constant(sorted);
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

        if (constant && n >= 2) {
            out.warnings.push_back("All values are identical: the standard deviation is 0, and skewness, kurtosis and normality tests are not computable.");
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
                {"Variance", num_cell(stats.variance)},
                {"Standard deviation", num_cell(stats.stddev)},
                {"Coeff. of variation (%)", opt_cell(stats.coeff_of_variation)},
                {"Gini coefficient", opt_cell(stats.gini)},
                {"Standard error", num_cell(stats.std_error)},
                {"Geometric std. dev.", opt_cell(stats.geometric_stddev)},
                {"Winsorized sigma", num_cell(stats.winsorized_sigma)},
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
                {"Skewness", num_cell(stats.skewness)},
                {"Stnd. skewness", num_cell(stats.stnd_skewness)},
                {"Kurtosis", num_cell(stats.kurtosis)},
                {"Stnd. kurtosis", num_cell(stats.stnd_kurtosis)},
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
            // A one-sided bound puts all of alpha in one tail and leaves the other limit blank.
            const double tail = (lower_only || upper_only) ? alpha : alpha * 0.5;
            const std::string pct = fmt_num(conf * 100.0, 4);
            const auto add = [&](TableOutput& t, const char* name, const std::string& scalar, double estimate, double lo, double hi) {
                if (upper_only) lo = std::numeric_limits<double>::quiet_NaN();
                if (lower_only) hi = std::numeric_limits<double>::quiet_NaN();
                t.rows.push_back({name, estimate, num_cell(lo), num_cell(hi)});
                out.scalars[scalar + "_lower"] = lo;
                out.scalars[scalar + "_upper"] = hi;
            };
            TableOutput t;
            t.key = "confidence_intervals";
            t.title = pct + (lower_only ? "% Lower Confidence Bounds" : upper_only ? "% Upper Confidence Bounds" : "% Confidence Intervals");
            t.headers = {"Parameter", "Estimate", "Lower Limit", "Upper Limit"};

            const double df = nd - 1.0;
            const double tcrit = st::math::t_quantile(1.0 - tail, df);
            add(t, "Mean", "ci_mean", stats.mean, stats.mean - tcrit * stats.std_error, stats.mean + tcrit * stats.std_error);
            add(t, "Std. Deviation", "ci_stddev", stats.stddev, stats.stddev * std::sqrt(df / st::math::chi2_quantile(1.0 - tail, df)),
                stats.stddev * std::sqrt(df / st::math::chi2_quantile(tail, df)));

            // Nonparametric binomial CI for median
            const double z = st::math::normal_quantile(1.0 - tail);
            const std::size_t r_lo = static_cast<std::size_t>(std::clamp(
                std::floor(0.5 * nd - 0.5 * z * std::sqrt(nd)), 1.0, nd));
            const std::size_t r_hi = static_cast<std::size_t>(std::clamp(
                std::ceil(1.0 + 0.5 * nd + 0.5 * z * std::sqrt(nd)), 1.0, nd));
            add(t, "Median (approx.)", "ci_median", stats.median, sorted[r_lo - 1], sorted[r_hi - 1]);

            if (request.option_bool("bootstrap", false)) {
                const int samples = request.option_int("bootstrap_samples", 500);
                const int seed = request.option_int("seed", 42);
                if (samples < 100 || samples > 100000 || seed < 0) {
                    return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                                "bootstrap_samples must be between 100 and 100000, and seed must not be negative");
                }
                const auto boot = bootstrap_statistics(sorted, samples, static_cast<std::uint64_t>(seed), job);
                if (!boot) return boot.error();
                const auto limits = [&](const char* name, const std::string& scalar, double estimate, const std::vector<double>& v) {
                    add(t, name, scalar, estimate, st::math::percentile_sorted(v, 100.0 * tail),
                        st::math::percentile_sorted(v, 100.0 * (1.0 - tail)));
                };
                limits("Mean (bootstrap)", "boot_mean", stats.mean, boot->mean);
                limits("Std. Deviation (bootstrap)", "boot_stddev", stats.stddev, boot->stddev);
                limits("Median (bootstrap)", "boot_median", stats.median, boot->median);
                t.footnotes.push_back("Bootstrap limits: percentiles of " + std::to_string(samples) + " subsamples, seed " +
                                      std::to_string(seed) + ".");
            }
            out.tables.push_back(std::move(t));
        }

        // 4. Hypothesis Tests (t-test, Sign test, Wilcoxon signed-rank, Shapiro-Wilk, AD)
        if (request.output_enabled("hypothesis_tests") && n >= 2) {
            TableOutput t;
            t.key = "hypothesis_tests";
            t.title = "Hypothesis Tests (H0: location = " + fmt_num(mu0) + ")";
            t.headers = {"Test", "Statistic", "DF / Aux", "P-Value"};

            // Zero variance: a nonzero difference gives an infinite t with p = 0; a zero difference is 0/0.
            const double diff = stats.mean - mu0;
            const double t_stat = (stats.std_error > 0.0) ? diff / stats.std_error
                                  : (diff != 0.0) ? std::copysign(std::numeric_limits<double>::infinity(), diff)
                                                  : std::numeric_limits<double>::quiet_NaN();
            const double t_p = std::isnan(t_stat)
                                   ? t_stat
                               : *alternative == Alternative::TwoSided ? st::math::t_two_sided_p(t_stat, nd - 1.0)
                               : st::math::t_sf(*alternative == Alternative::Greater ? t_stat : -t_stat, nd - 1.0);
            t.rows.push_back({"Student's t-test", num_cell(t_stat), nd - 1.0, num_cell(t_p)});
            if (std::isnan(t_stat)) {
                t.footnotes.push_back("The t-test is not computable: all values equal the hypothesized mean.");
            } else {
                out.scalars["t_stat"] = t_stat;
                out.scalars["t_pvalue"] = t_p;
            }

            const auto stest = st::math::sign_test(sorted, mu0, *alternative);
            t.rows.push_back({stest.name, stest.statistic, CellValue{std::monostate{}}, num_cell(stest.p_value)});

            const auto wtest = st::math::wilcoxon_signed_rank(sorted, mu0, *alternative);
            t.rows.push_back({wtest.name, wtest.statistic, CellValue{std::monostate{}}, num_cell(wtest.p_value)});
            out.scalars["sign_pvalue"] = stest.p_value;
            out.scalars["signed_rank_pvalue"] = wtest.p_value;

            if (sigma0) {
                const double scaled = stats.stddev / *sigma0;
                const double x2 = (nd - 1.0) * scaled * scaled;
                const double below = st::math::chi2_cdf(x2, nd - 1.0);
                const double above = st::math::chi2_sf(x2, nd - 1.0);
                const double p = *sigma_alternative == Alternative::Less      ? below
                                 : *sigma_alternative == Alternative::Greater ? above
                                                                              : 2.0 * std::min(below, above);
                t.rows.push_back({"Chi-squared test (sigma = " + fmt_num(*sigma0) + ")", x2, nd - 1.0, num_cell(p)});
                out.scalars["sigma_chi2"] = x2;
                out.scalars["sigma_pvalue"] = p;
            }
            if (*alternative != Alternative::TwoSided) {
                t.footnotes.push_back(std::string("Alternative hypothesis for the t, sign and signed-rank tests: location ") +
                                      (*alternative == Alternative::Greater ? "greater than " : "less than ") + fmt_num(mu0) + ".");
            }
            if (sigma0 && *sigma_alternative != Alternative::TwoSided) {
                t.footnotes.push_back(std::string("Alternative hypothesis for the chi-squared test: sigma ") +
                                      (*sigma_alternative == Alternative::Greater ? "greater than " : "less than ") +
                                      fmt_num(*sigma0) + ".");
            }

            const auto sw = shapiro_wilk_test(sorted);
            if (sw.valid) {
                t.rows.push_back({"Shapiro-Wilk Normality", sw.stat, CellValue{std::monostate{}}, sw.p_value});
                out.scalars["shapiro_w"] = sw.stat;
                out.scalars["shapiro_pvalue"] = sw.p_value;
            }
            if (n >= 5 && !constant) {
                const auto ad = st::math::anderson_darling_normal(sorted);
                t.rows.push_back({"Anderson-Darling Normality", ad.a2, ad.a2_star, num_cell(ad.p_value)});
                out.scalars["anderson_darling_a2"] = ad.a2;
                out.scalars["anderson_darling_pvalue"] = ad.p_value;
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
            BoxSeries boxes(palette_color(0));
            boxes.add(col.name, stats, col.values, col.row_indices);
            boxes.append_to(p);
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
        drop_undefined_scalars(out);
        return out;
    }
};

// Partial correlations from the correlation matrix r of the variables listed in `usable`. Pairs that
// involve a controlled variable stay NaN in `out`. False when r is singular to working precision.
bool partial_correlations(const Eigen::MatrixXd& r, const std::vector<Eigen::Index>& usable, const std::vector<bool>& controlled,
                          bool all_others, Eigen::MatrixXd& out) {
    constexpr double kSingular = 1e-12;
    const auto well_conditioned = [](const Eigen::MatrixXd& m) {
        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(m, Eigen::EigenvaluesOnly);
        return eig.info() == Eigen::Success && eig.eigenvalues().minCoeff() > kSingular * eig.eigenvalues().maxCoeff();
    };
    std::vector<Eigen::Index> keep, control;  // positions within `usable`
    for (std::size_t i = 0; i < usable.size(); ++i) {
        const bool c = !all_others && controlled[static_cast<std::size_t>(usable[i])];
        (c ? control : keep).push_back(static_cast<Eigen::Index>(i));
    }
    if (keep.empty()) return true;
    Eigen::MatrixXd s;
    double sign = 1.0;
    if (all_others) {
        if (!well_conditioned(r)) return false;
        s = r.ldlt().solve(Eigen::MatrixXd::Identity(r.rows(), r.cols()));
        sign = -1.0;
    } else {
        s = r(keep, keep);
        if (!control.empty()) {
            const Eigen::MatrixXd rcc = r(control, control);
            const Eigen::MatrixXd rck = r(control, keep);
            if (!well_conditioned(rcc)) return false;
            s -= rck.transpose() * rcc.ldlt().solve(rck);
            if (s.diagonal().minCoeff() <= kSingular) return false;
        }
    }
    for (std::size_t a = 0; a < keep.size(); ++a) {
        for (std::size_t b = 0; b < keep.size(); ++b) {
            const auto i = static_cast<Eigen::Index>(a), j = static_cast<Eigen::Index>(b);
            const double v = sign * s(i, j) / std::sqrt(s(i, i) * s(j, j));
            out(usable[static_cast<std::size_t>(keep[a])], usable[static_cast<std::size_t>(keep[b])]) =
                a == b ? 1.0 : std::clamp(v, -1.0, 1.0);
        }
    }
    return true;
}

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
            "Summary statistics, confidence intervals, covariance matrix, partial correlations, and Pearson/Spearman/Kendall correlation matrices with p-values and heatmap visualization.",
            "Multiple Variable Analysis.md",
            {"correlation", "covariance", "multivariate", "pearson", "spearman", "kendall"},
            {"MULTIVARIATE", "CORRELATIONS"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Data columns", InputKind::NumericColumnList, true, "Two or more numeric columns", ""},
            {"PartialOut", "Partial out (optional)", InputKind::NumericColumnList, false,
             "Data columns whose effect is removed from the partial correlations; blank = all other variables", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"confidence_level", "Confidence level (%)", OptionKind::Double, nullptr, 50.0, 99.99, true, {},
             "Confidence level for the means and standard deviations; blank = system preference"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Summary Statistics", OutputKind::Table, true, {}},
            {"confidence_intervals", "Confidence Intervals", OutputKind::Table, true, {}},
            {"covariance", "Covariance Matrix", OutputKind::Table, true, {}},
            {"pearson", "Pearson Correlations", OutputKind::Table, true, {}},
            {"spearman", "Spearman Rank Correlations", OutputKind::Table, true, {}},
            {"kendall", "Kendall Tau Correlations", OutputKind::Table, true, {}},
            {"partial", "Partial Correlations", OutputKind::Table, true, {}},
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

        std::vector<bool> controlled(k, false);
        const auto control_names = request.input_list("PartialOut");
        for (const auto& name : control_names) {
            const auto* c = databook.resolve_column(name);
            const auto it = c ? std::find(md.names.begin(), md.names.end(), c->name) : md.names.end();
            if (it == md.names.end()) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                            "The variable to partial out is not one of the data columns: " + name);
            }
            controlled[static_cast<std::size_t>(it - md.names.begin())] = true;
        }

        Eigen::MatrixXd mat(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(k));
        for (std::size_t j = 0; j < k; ++j) {
            for (std::size_t i = 0; i < n; ++i) {
                mat(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = md.cols[j][i];
            }
        }

        const Eigen::MatrixXd cov_m = st::math::covariance_matrix(mat);
        Eigen::MatrixXd corr_m = st::math::correlation_matrix(mat);
        const double nan = std::numeric_limits<double>::quiet_NaN();
        std::vector<bool> constant(k, false);
        std::string constant_names;
        for (std::size_t j = 0; j < k; ++j) {
            constant[j] = is_constant(md.cols[j]);
            if (!constant[j]) continue;
            corr_m.row(static_cast<Eigen::Index>(j)).setConstant(nan);
            corr_m.col(static_cast<Eigen::Index>(j)).setConstant(nan);
            constant_names += (constant_names.empty() ? "" : ", ") + md.names[j];
        }

        ProcedureOutput out;
        out.procedure_id = "MULTVAR";
        out.title = "Multiple-Variable Analysis";
        out.scalars["complete_cases"] = static_cast<double>(n);
        out.scalars["num_variables"] = static_cast<double>(k);
        if (!constant_names.empty()) {
            out.warnings.push_back("Correlations are undefined for constant variables: " + constant_names + ".");
            out.alert_status = "warning";
        }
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
                const auto s = describe_stats(md.cols[j]);
                t.rows.push_back({
                    md.names[j],
                    static_cast<std::int64_t>(s.count),
                    s.mean, s.stddev, opt_cell(s.coeff_of_variation),
                    s.minimum, s.maximum, num_cell(s.stnd_skewness), num_cell(s.stnd_kurtosis)
                });
            }
            if (md.dropped_rows > 0) {
                t.footnotes.push_back("Incomplete rows omitted: " + std::to_string(md.dropped_rows));
            }
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("confidence_intervals")) {
            const double conf = normalize_conf_level(request.option_double("confidence_level", request.preferences.confidence_level));
            const double tail = 0.5 * (1.0 - conf);
            const double df = static_cast<double>(n) - 1.0;
            const double tcrit = st::math::t_quantile(1.0 - tail, df);
            const double sig_lo = std::sqrt(df / st::math::chi2_quantile(1.0 - tail, df));
            const double sig_hi = std::sqrt(df / st::math::chi2_quantile(tail, df));
            TableOutput t;
            t.key = "confidence_intervals";
            t.title = fmt_num(conf * 100.0, 4) + "% Confidence Intervals";
            t.headers = {"Variable", "Mean", "Stnd. Error", "Mean Lower Limit", "Mean Upper Limit",
                         "Sigma", "Sigma Lower Limit", "Sigma Upper Limit"};
            for (std::size_t j = 0; j < k; ++j) {
                const auto s = describe_stats(md.cols[j]);
                t.rows.push_back({md.names[j], s.mean, s.std_error, s.mean - tcrit * s.std_error, s.mean + tcrit * s.std_error,
                                  s.stddev, s.stddev * sig_lo, s.stddev * sig_hi});
            }
            t.footnotes.push_back("The intervals assume that each variable is normally distributed.");
            out.tables.push_back(std::move(t));
        }

        // pval_n: sample size behind the p-values, reduced by the number of variables partialed out.
        // P, when given, holds the p-values; otherwise they come from the t approximation.
        auto build_matrix_table = [&](const std::string& key, const std::string& title, const Eigen::MatrixXd& M, bool with_pvals,
                                      std::size_t pval_n, const Eigen::MatrixXd* P = nullptr) {
            TableOutput t;
            t.key = key;
            t.title = title;
            t.headers.push_back("Variable");
            for (const auto& name : md.names) t.headers.push_back(name);
            for (std::size_t i = 0; i < k; ++i) {
                std::vector<CellValue> row;
                row.push_back(md.names[i]);
                for (std::size_t j = 0; j < k; ++j) {
                    row.push_back(num_cell(M(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j))));
                }
                t.rows.push_back(std::move(row));
                if (with_pvals) {
                    std::vector<CellValue> prow;
                    prow.push_back("  (p-value)");
                    for (std::size_t j = 0; j < k; ++j) {
                        if (i == j) prow.push_back(CellValue{std::monostate{}});
                        else if (P) prow.push_back(num_cell((*P)(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j))));
                        else prow.push_back(num_cell(corr_pvalue(M(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)), pval_n)));
                    }
                    t.rows.push_back(std::move(prow));
                }
            }
            out.tables.push_back(std::move(t));
        };

        if (request.output_enabled("covariance")) {
            build_matrix_table("covariance", "Covariance Matrix", cov_m, false, n);
        }
        if (request.output_enabled("pearson")) {
            build_matrix_table("pearson", "Pearson Product-Moment Correlations", corr_m, true, n);
        }
        if (request.output_enabled("spearman")) {
            Eigen::MatrixXd sp = Eigen::MatrixXd::Constant(static_cast<Eigen::Index>(k), static_cast<Eigen::Index>(k), nan);
            for (std::size_t i = 0; i < k; ++i) {
                if (constant[i]) continue;
                sp(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(i)) = 1.0;
                for (std::size_t j = i + 1; j < k; ++j) {
                    if (constant[j]) continue;
                    if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
                    const double rho = st::math::spearman_rho(md.cols[i], md.cols[j]);
                    sp(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = rho;
                    sp(static_cast<Eigen::Index>(j), static_cast<Eigen::Index>(i)) = rho;
                }
            }
            build_matrix_table("spearman", "Spearman Rank Correlations", sp, true, n);
        }
        if (request.output_enabled("kendall")) {
            Eigen::MatrixXd kt = Eigen::MatrixXd::Constant(static_cast<Eigen::Index>(k), static_cast<Eigen::Index>(k), nan);
            Eigen::MatrixXd kp = kt;
            for (std::size_t i = 0; i < k; ++i) {
                if (constant[i]) continue;
                kt(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(i)) = 1.0;
                for (std::size_t j = i + 1; j < k; ++j) {
                    if (constant[j]) continue;
                    if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
                    const auto a = static_cast<Eigen::Index>(i), b = static_cast<Eigen::Index>(j);
                    const auto tau = st::math::kendall_tau_test(md.cols[i], md.cols[j]);
                    kt(a, b) = kt(b, a) = tau.statistic;
                    kp(a, b) = kp(b, a) = tau.p_value;
                }
            }
            build_matrix_table("kendall", "Kendall Tau-b Correlations", kt, true, n, &kp);
        }

        if (request.output_enabled("partial") && (k > 2 || !control_names.empty())) {
            // A constant variable has no effect to remove and no correlation of its own.
            std::vector<Eigen::Index> usable;
            std::size_t n_control = 0;
            std::string control_list;
            for (std::size_t j = 0; j < k; ++j) {
                if (constant[j]) continue;
                usable.push_back(static_cast<Eigen::Index>(j));
                if (!controlled[j]) continue;
                ++n_control;
                control_list += (control_list.empty() ? "" : ", ") + md.names[j];
            }
            const bool all_others = control_names.empty();
            if (all_others) n_control = usable.size() >= 2 ? usable.size() - 2 : 0;
            Eigen::MatrixXd pc = Eigen::MatrixXd::Constant(static_cast<Eigen::Index>(k), static_cast<Eigen::Index>(k), nan);
            const Eigen::MatrixXd sub = corr_m(usable, usable);
            const bool computed = partial_correlations(sub, usable, controlled, all_others, pc);
            if (n > n_control + 2) {
                build_matrix_table("partial",
                                   all_others ? "Partial Correlations (all other variables partialed out)"
                                              : "Partial Correlations (partialed out: " + (control_list.empty() ? "none" : control_list) + ")",
                                   pc, true, n - n_control);
                if (!computed) {
                    out.tables.back().footnotes.push_back(
                        "Not computable: at least one variable is an exact linear combination of the others.");
                } else if (usable.size() >= 2) {
                    const auto a = usable[0], b = usable[1];
                    if (!std::isnan(pc(a, b))) out.scalars["partial_r_" + std::to_string(a) + "_" + std::to_string(b)] = pc(a, b);
                }
            } else {
                out.warnings.push_back("Partial correlations need at least " + std::to_string(n_control + 3) + " complete cases.");
            }
        }

        if (request.output_enabled("heatmap")) {
            PlotSpec p;
            p.key = "heatmap";
            p.title = "Pearson Correlation Matrix Heatmap";
            p.kind = PlotKind::Heatmap;
            for (std::size_t i = 0; i < k; ++i) {
                if (constant[i]) continue;
                p.row_labels.push_back(md.names[i]);
                std::vector<double> row;
                for (std::size_t j = 0; j < k; ++j) {
                    if (!constant[j]) row.push_back(corr_m(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)));
                }
                p.matrix.push_back(std::move(row));
            }
            p.col_labels = p.row_labels;
            if (!p.matrix.empty()) out.plots.push_back(std::move(p));
        }

        out.analysis_summary = "Analyzed " + std::to_string(k) + " variables across " +
                               std::to_string(n) + " complete cases.";
        drop_undefined_scalars(out);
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
        for (const auto& val : cat.levels) {
            const std::int64_t cnt = counts.at(val);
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
//  4. FTABLE — Frequency Table for a Column of Counts, with Goodness-of-Fit
// =============================================================================
class FTableProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "FTABLE",
            "Frequency Tables",
            "Describe/Categorical Data/Frequency Tables",
            "Describe",
            "Tabulates and plots a column of counts and tests whether they conform to specified multinomial probabilities (chi-squared, likelihood ratio, or exact binomial test).",
            "Frequency Tables.md",
            {"frequency", "counts", "goodness-of-fit", "multinomial"},
            {"FREQTABLE"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Counts", "Counts", InputKind::NumericColumn, true, "Numeric column containing one count per class", ""},
            {"Labels", "Labels (optional)", InputKind::AnyColumn, false, "Column identifying each class", ""},
            {"Expectations", "Expectations (optional)", InputKind::NumericColumn, false,
             "Expected probabilities or frequencies, rescaled to the total count; equal probabilities if omitted", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"test", "Goodness-of-fit test", OptionKind::Enum, "ChiSquared", 0.0, 0.0, false,
             {"ChiSquared", "LikelihoodRatio", "Exact"}, "Exact is available for 2 classes only"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Frequency Table", OutputKind::Table, true, {}},
            {"gof", "Goodness-of-Fit Test", OutputKind::Table, true, {}},
            {"barchart", "Bar Chart", OutputKind::Plot, true, {}},
            {"piechart", "Pie Chart", OutputKind::Plot, true, {}},
            {"comparison", "Observed and Expected Counts", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(const st::model::DataBook& databook,
                                          const ProcedureRequest& request,
                                          st::core::JobContext& job) const override {
        using st::core::ErrorCode;
        using st::core::make_error;
        if (job.is_cancelled()) return make_error(ErrorCode::Cancelled, "Cancelled");
        const auto data_res = extract_numeric_column(databook, request, request.input_str("Counts"));
        if (!data_res) return data_res.error();
        const auto& col = *data_res;

        const std::string label_name = request.input_str("Labels");
        const std::string exp_name = request.input_str("Expectations");
        const auto* lcol = label_name.empty() ? nullptr : databook.resolve_column(label_name);
        const auto* ecol = exp_name.empty() ? nullptr : databook.resolve_column(exp_name);
        if (!label_name.empty() && !lcol) return make_error(ErrorCode::InvalidArgument, "Labels column not found: " + label_name);
        if (!exp_name.empty() && (!ecol || ecol->type == st::model::ColumnType::Text)) {
            return make_error(ErrorCode::InvalidArgument, "Invalid Expectations column: " + exp_name);
        }

        std::vector<double> freq, weight;
        std::vector<std::string> labels;
        std::size_t dropped = col.missing_count;
        double total = 0.0, weight_sum = 0.0;
        for (std::size_t i = 0; i < col.values.size(); ++i) {
            const std::size_t r = col.row_indices[i];
            const std::string row = ", row " + std::to_string(r + 1);
            const double w = ecol ? ecol->as_double(r) : 1.0;
            if (!st::core::is_finite_data(w)) {
                ++dropped;
                continue;
            }
            if (col.values[i] < 0.0) return make_error(ErrorCode::InvalidArgument, "Negative count in " + col.name + row);
            if (w < 0.0) return make_error(ErrorCode::InvalidArgument, "Negative expectation in " + ecol->name + row);
            if (w == 0.0 && col.values[i] > 0.0) {
                return make_error(ErrorCode::InvalidArgument, "A class with expectation 0 has a positive count" + row);
            }
            freq.push_back(col.values[i]);
            weight.push_back(w);
            labels.push_back(lcol && !lcol->is_missing(r) ? lcol->as_string(r) : std::to_string(r + 1));
            total += col.values[i];
            weight_sum += w;
        }
        const std::size_t m = freq.size();
        if (m == 0 || total <= 0.0 || weight_sum <= 0.0) {
            return make_error(ErrorCode::InsufficientData, "The counts must include at least one positive value");
        }

        ProcedureOutput out;
        out.procedure_id = "FTABLE";
        out.title = "Frequency Tables - " + col.name;
        out.scalars["classes"] = static_cast<double>(m);
        out.scalars["total"] = total;

        if (request.output_enabled("table")) {
            TableOutput t;
            t.key = "table";
            t.title = "Frequency Table for " + col.name;
            t.headers = {"Class", "Value", "Frequency", "Relative Frequency", "Cumulative Frequency", "Cum. Rel. Frequency"};
            double cum = 0.0;
            for (std::size_t i = 0; i < m; ++i) {
                cum += freq[i];
                t.rows.push_back({static_cast<std::int64_t>(i + 1), labels[i], freq[i], freq[i] / total, cum, cum / total});
            }
            if (dropped > 0) t.footnotes.push_back(dropped_rows_note(dropped));
            out.tables.push_back(std::move(t));
        }

        std::vector<double> expected(m);
        std::size_t classes = 0;  // classes with a positive probability
        for (std::size_t i = 0; i < m; ++i) {
            expected[i] = total * (weight[i] / weight_sum);
            if (weight[i] > 0.0) ++classes;
        }

        const std::string test = to_lower_ascii(request.option_str("test", "ChiSquared"));
        const bool exact = (test == "exact");
        const bool lr = (test == "likelihoodratio");
        if (!exact && !lr && test != "chisquared") {
            return make_error(ErrorCode::InvalidArgument, "test must be ChiSquared, LikelihoodRatio or Exact");
        }
        std::string test_text;
        if (classes >= 2) {
            TableOutput t;
            t.key = "gof";
            t.title = "Goodness-of-Fit Test for " + col.name;
            t.headers = {"Class", "Value", "Observed Frequency", "Expected Frequency", "Observed Proportion", "Expected Proportion"};
            if (!exact) t.headers.push_back("Contribution to Test Statistic");
            double stat = 0.0;
            int small = 0;
            for (std::size_t i = 0; i < m; ++i) {
                double c = 0.0;
                if (weight[i] > 0.0) {
                    if (lr) c = freq[i] > 0.0 ? 2.0 * freq[i] * std::log(freq[i] / expected[i]) : 0.0;
                    else c = (freq[i] - expected[i]) * (freq[i] - expected[i]) / expected[i];
                    if (expected[i] < 5.0) ++small;
                }
                stat += c;
                std::vector<CellValue> row = {static_cast<std::int64_t>(i + 1), labels[i], freq[i], expected[i],
                                              freq[i] / total, weight[i] / weight_sum};
                if (!exact) row.push_back(c);
                t.rows.push_back(std::move(row));
            }
            double p = 1.0;
            if (exact) {
                if (m != 2 || classes != 2) return make_error(ErrorCode::InvalidArgument, "The exact test requires exactly 2 classes");
                if (freq[0] != std::floor(freq[0]) || freq[1] != std::floor(freq[1]) || total > 1e15) {
                    return make_error(ErrorCode::InvalidArgument, "The exact test requires whole-number counts");
                }
                const std::vector<double> binom = {total, weight[0] / weight_sum};
                const double lower = 1.0 - dist_sf(st::math::DistKind::Binomial, freq[0], binom);
                const double upper = freq[0] > 0.0 ? dist_sf(st::math::DistKind::Binomial, freq[0] - 1.0, binom) : 1.0;
                p = std::min(1.0, 2.0 * std::min(lower, upper));
                test_text = "Exact binomial test: P-value = " + fmt_num(p, 4);
                t.footnotes.push_back("Two-sided P-value = twice the smaller cumulative binomial tail.");
            } else {
                const double df = static_cast<double>(classes - 1);
                stat = std::max(stat, 0.0);
                p = dist_sf(st::math::DistKind::ChiSquared, stat, {df});
                out.scalars["statistic"] = stat;
                out.scalars["df"] = df;
                test_text = std::string(lr ? "Likelihood ratio G-squared = " : "Chi-squared = ") + fmt_num(stat) + " with " +
                            fmt_num(df) + " d.f., P-value = " + fmt_num(p, 4);
                if (small > 0) {
                    out.warnings.push_back(std::to_string(small) + " class(es) have an expected count < 5; the P-value is approximate.");
                }
            }
            out.scalars["p_value"] = p;
            t.footnotes.insert(t.footnotes.begin(), test_text);
            if (!ecol) t.footnotes.push_back("No expectations given: equal probabilities assumed.");
            if (request.output_enabled("gof")) out.tables.push_back(std::move(t));
        }

        std::vector<double> pos(m);
        std::iota(pos.begin(), pos.end(), 0.0);
        auto bars = [&](const std::string& name, const std::vector<double>& y, std::size_t color) {
            PlotSeries s;
            s.name = name;
            s.kind = PlotKind::Bar;
            s.x = pos;
            s.y = y;
            s.labels = labels;
            s.color = palette_color(color);
            return s;
        };
        if (request.output_enabled("barchart")) {
            PlotSpec p;
            p.key = "barchart";
            p.title = "Bar Chart for " + col.name;
            p.kind = PlotKind::Bar;
            p.x_label = lcol ? lcol->name : "Class";
            p.y_label = "Frequency";
            p.series.push_back(bars(col.name, freq, 0));
            out.plots.push_back(std::move(p));
        }
        if (request.output_enabled("piechart")) {
            PlotSpec p;
            p.key = "piechart";
            p.title = "Pie Chart for " + col.name;
            p.kind = PlotKind::Pie;
            auto s = bars(col.name, freq, 0);
            s.kind = PlotKind::Pie;
            p.series.push_back(std::move(s));
            out.plots.push_back(std::move(p));
        }
        if (request.output_enabled("comparison")) {
            PlotSpec p;
            p.key = "comparison";
            p.title = "Observed and Expected Counts for " + col.name;
            p.kind = PlotKind::Bar;
            p.x_label = lcol ? lcol->name : "Class";
            p.y_label = "Frequency";
            p.series.push_back(bars("Observed", freq, 0));
            p.series.push_back(bars("Expected", expected, 1));
            out.plots.push_back(std::move(p));
        }

        out.analysis_summary = std::to_string(m) + " classes, sum of counts = " + fmt_num(total, 10) +
                               (test_text.empty() ? "." : ". " + test_text + ".");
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
            if (ct.missing_count > 0) t.footnotes.push_back(dropped_rows_note(ct.missing_count));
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
            "Chi-squared test of independence, Yates correction & Fisher's exact test for 2x2 tables, likelihood ratio, linear trend and rank tests, nominal and ordinal association measures, odds ratio and relative risk, expected counts, and adjusted residuals.",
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

    std::vector<OptionSpec> options() const override {
        return {
            {"level_order", "Order of text categories", OptionKind::Enum, "sorted", 0.0, 0.0, false,
             {"sorted", "appearance"},
             "Ordinal measures depend on this order: alphabetical, or as first met in the data. Numeric categories always ascend"},
            {"confidence_level", "Confidence level (%)", OptionKind::Double, nullptr, 50.0, 99.99, true, {},
             "For the odds ratio, relative risk and mean rank comparisons; blank = system preference"},
            {"denominator_row", "Row for denominator (2x2)", OptionKind::Int, 2, 1.0, 2.0, true, {},
             "Row used as the denominator of the odds ratio and relative risk"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"counts", "Observed & Expected Counts", OutputKind::Table, true, {}},
            {"tests", "Tests of Independence", OutputKind::Table, true, {}},
            {"measures", "Association Measures", OutputKind::Table, true, {}},
            {"directional", "Directional Association Measures", OutputKind::Table, true, {}},
            {"mean_ranks", "Mean Ranks by Column", OutputKind::Table, true, {}},
            {"rank_comparisons", "Bonferroni Comparisons of Mean Ranks", OutputKind::Table, true, {}},
            {"odds", "Odds Ratio and Relative Risk (2x2)", OutputKind::Table, true, {}},
            {"mosaic", "Adjusted Residuals Heatmap", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(const st::model::DataBook& databook,
                                          const ProcedureRequest& request,
                                          st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const auto ct_res = extract_contingency(databook, request,
                                                request.input_str("RowVar"),
                                                request.input_str("ColVar"),
                                                request.input_str("Frequencies"),
                                                to_lower_ascii(request.option_str("level_order", "sorted")) == "appearance");
        if (!ct_res) return ct_res.error();
        const auto& ct = *ct_res;
        const auto R = static_cast<std::size_t>(ct.counts.rows());
        const auto C = static_cast<std::size_t>(ct.counts.cols());
        if (R < 2 || C < 2) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "Contingency analysis requires at least a 2x2 table");
        }

        const auto res = compute_chi2_independence(ct.counts);
        const auto assoc = compute_association(ct.counts, ct.row_scores, ct.col_scores);
        const double conf = normalize_conf_level(request.option_double("confidence_level", request.preferences.confidence_level));
        const std::string order_note = "Ordinal statistics take the categories of both variables in the order shown.";

        ProcedureOutput out;
        out.procedure_id = "CONTINGENCY";
        out.title = "Contingency Table Analysis: " + ct.row_name + " by " + ct.col_name;
        out.scalars["chi2"] = res.chi2;
        out.scalars["df"] = res.df;
        out.scalars["p_value"] = res.p_value;
        out.scalars["cramers_v"] = res.cramers_v;
        out.scalars["phi"] = res.phi;
        out.scalars["contingency_coeff"] = res.contingency_coeff;
        out.scalars["lr_chi2"] = assoc.lr_chi2;
        out.scalars["lr_p_value"] = assoc.lr_p_value;
        out.scalars["gamma"] = assoc.gamma;
        out.scalars["tau_b"] = assoc.tau_b;
        out.scalars["tau_c"] = assoc.tau_c;
        out.scalars["pearson_r"] = assoc.pearson_r;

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
            t.title = "Observed, Expected, and Adjusted Residuals";
            t.headers = {ct.row_name};
            for (const auto& cl : ct.col_levels) t.headers.push_back(cl);
            for (std::size_t i = 0; i < R; ++i) {
                const auto ri = static_cast<Eigen::Index>(i);
                std::vector<CellValue> ro = {ct.row_levels[i] + " (Obs)"};
                std::vector<CellValue> re = {"  (Expected)"};
                std::vector<CellValue> rs = {"  (Adj. Resid)"};
                for (std::size_t j = 0; j < C; ++j) {
                    const auto cj = static_cast<Eigen::Index>(j);
                    ro.push_back(ct.counts(ri, cj));
                    re.push_back(res.expected(ri, cj));
                    rs.push_back(num_cell(res.adj_residuals(ri, cj)));
                }
                t.rows.push_back(std::move(ro));
                t.rows.push_back(std::move(re));
                t.rows.push_back(std::move(rs));
            }
            t.footnotes.push_back("Adjusted residuals beyond +/-2 indicate cells that depart from independence.");
            if (ct.missing_count > 0) t.footnotes.push_back(dropped_rows_note(ct.missing_count));
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("tests")) {
            TableOutput t;
            t.key = "tests";
            t.title = "Tests of Independence";
            t.headers = {"Test", "Statistic", "DF", "P-Value"};
            const CellValue none = std::monostate{};
            t.rows.push_back({"Pearson Chi-Square", res.chi2, res.df, res.p_value});
            t.rows.push_back({"Likelihood Ratio", num_cell(assoc.lr_chi2), res.df, num_cell(assoc.lr_p_value)});
            t.rows.push_back({"Linear Trend", num_cell(assoc.trend_m2), 1.0, num_cell(assoc.trend_p_value)});
            if (C == 2) {
                t.rows.push_back({"Mann-Whitney U (ordinal rows)", num_cell(assoc.rank_statistic), none, num_cell(assoc.rank_p_value)});
            } else {
                t.rows.push_back({"Kruskal-Wallis H (ordinal rows)", num_cell(assoc.rank_statistic), static_cast<double>(C - 1),
                                  num_cell(assoc.rank_p_value)});
            }
            t.footnotes.push_back(order_note);
            if (R == 2 && C == 2) {
                t.rows.push_back({"Yates' Continuity Corrected", res.yates_chi2, 1.0, res.yates_p_value});
                bool whole = true;
                for (Eigen::Index i = 0; i < 2; ++i) {
                    for (Eigen::Index j = 0; j < 2; ++j) {
                        whole = whole && ct.counts(i, j) == std::floor(ct.counts(i, j)) && ct.counts(i, j) < 1e12;
                    }
                }
                Fisher2x2Result fe;
                if (whole) {
                    fe = compute_fisher_exact_2x2(static_cast<std::int64_t>(ct.counts(0, 0)), static_cast<std::int64_t>(ct.counts(0, 1)),
                                                  static_cast<std::int64_t>(ct.counts(1, 0)), static_cast<std::int64_t>(ct.counts(1, 1)));
                }
                if (fe.valid) {
                    const CellValue blank = std::monostate{};
                    t.rows.push_back({"Fisher's Exact (two-sided)", blank, blank, fe.p_two_sided});
                    t.rows.push_back({"Fisher's Exact (left-tail)", blank, blank, fe.p_left});
                    t.rows.push_back({"Fisher's Exact (right-tail)", blank, blank, fe.p_right});
                    out.scalars["fisher_pvalue"] = fe.p_two_sided;
                } else {
                    t.footnotes.push_back("Fisher's exact test requires whole-number counts and was not computed.");
                }
            }
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("measures")) {
            TableOutput t;
            t.key = "measures";
            t.title = "Measures of Association";
            t.headers = {"Statistic", "Value", "P-Value", "DF"};
            const CellValue none = std::monostate{};
            const CellValue r_df = std::isnan(assoc.pearson_p_value) ? none : CellValue{ct.total - 2.0};
            t.rows = {
                {"Phi coefficient", res.phi, none, none},
                {"Cramér's V", res.cramers_v, none, none},
                {"Contingency coefficient (C)", res.contingency_coeff, none, none},
                {"Conditional gamma", num_cell(assoc.gamma), none, none},
                {"Pearson's R", num_cell(assoc.pearson_r), num_cell(assoc.pearson_p_value), r_df},
                {"Kendall's tau-b", num_cell(assoc.tau_b), num_cell(assoc.tau_b_p_value), none},
                {"Kendall's tau-c", num_cell(assoc.tau_c), none, none}
            };
            t.footnotes.push_back(order_note);
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("directional")) {
            TableOutput t;
            t.key = "directional";
            t.title = "Directional Measures of Association";
            t.headers = {"Statistic", "Symmetric", "Rows Dependent", "Columns Dependent"};
            const auto add = [&t](const char* name, const DirectionalMeasure& m) {
                t.rows.push_back({name, num_cell(m.symmetric), num_cell(m.rows_dependent), num_cell(m.cols_dependent)});
            };
            add("Lambda", assoc.lambda);
            add("Uncertainty coefficient", assoc.uncertainty);
            add("Somers' D", assoc.somers_d);
            add("Eta", assoc.eta);
            t.footnotes.push_back(order_note);
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("mean_ranks")) {
            TableOutput t;
            t.key = "mean_ranks";
            t.title = "Mean Rank of " + ct.row_name + " by " + ct.col_name;
            t.headers = {ct.col_name, "Count", "Mean Rank"};
            for (std::size_t j = 0; j < C; ++j) t.rows.push_back({ct.col_levels[j], assoc.col_totals[j], num_cell(assoc.mean_ranks[j])});
            t.footnotes.push_back("Meaningful only when the rows are ordinal.");
            out.tables.push_back(std::move(t));
        }

        constexpr std::size_t kMaxCompared = 50;
        if (request.output_enabled("rank_comparisons") && C > 2 && C <= kMaxCompared) {
            TableOutput t;
            t.key = "rank_comparisons";
            t.title = fmt_num(conf * 100.0, 4) + "% Bonferroni Intervals for Differences of Mean Ranks";
            t.headers = {"Contrast", "Sig.", "Difference", "+/- Limits"};
            const double pairs = 0.5 * static_cast<double>(C * (C - 1));
            const double b = -st::math::normal_quantile((1.0 - conf) / (2.0 * pairs));
            for (std::size_t i = 0; i < C; ++i) {
                for (std::size_t j = i + 1; j < C; ++j) {
                    const double limit = b * std::sqrt(ct.total * (ct.total + 1.0) / 12.0 *
                                                       (1.0 / assoc.col_totals[i] + 1.0 / assoc.col_totals[j]));
                    const double d = assoc.mean_ranks[i] - assoc.mean_ranks[j];
                    t.rows.push_back({ct.col_levels[i] + " - " + ct.col_levels[j], std::abs(d) > limit ? "*" : "", num_cell(d),
                                      num_cell(limit)});
                }
            }
            t.footnotes.push_back("* denotes a statistically significant difference.");
            out.tables.push_back(std::move(t));
        }

        if (R == 2 && C == 2) {
            const int denominator = request.option_int("denominator_row", 2);
            if (denominator != 1 && denominator != 2) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument, "denominator_row must be 1 or 2");
            }
            Eigen::MatrixXd o = ct.counts;
            if (denominator == 1) o.row(0).swap(o.row(1));
            const auto odds = odds_ratio_2x2(o, conf);
            const auto risk = relative_risk_2x2(o, conf);
            out.scalars["odds_ratio"] = odds.estimate;
            out.scalars["odds_ratio_lower"] = odds.lower;
            out.scalars["odds_ratio_upper"] = odds.upper;
            out.scalars["relative_risk"] = risk.estimate;
            out.scalars["relative_risk_lower"] = risk.lower;
            out.scalars["relative_risk_upper"] = risk.upper;
            if (request.output_enabled("odds")) {
                const std::string& top = ct.row_levels[denominator == 1 ? 1 : 0];
                const std::string& bottom = ct.row_levels[denominator == 1 ? 0 : 1];
                const std::string pct = fmt_num(conf * 100.0, 4) + "%";
                TableOutput t;
                t.key = "odds";
                t.title = "Odds Ratio and Relative Risk of " + ct.col_name + " = " + ct.col_levels[0];
                t.headers = {"Statistic", "Numerator", "Denominator", "Estimate", pct + " LCL", pct + " UCL"};
                const bool infinite = std::isnan(odds.estimate) && o(0, 0) * o(1, 1) > 0.0;
                t.rows.push_back({"Odds ratio", top, bottom, infinite ? CellValue{std::string("infinite")} : num_cell(odds.estimate),
                                  num_cell(odds.lower), num_cell(odds.upper)});
                t.rows.push_back({"Relative risk", top, bottom, num_cell(risk.estimate), num_cell(risk.lower), num_cell(risk.upper)});
                if (std::isnan(odds.lower) || std::isnan(risk.lower)) {
                    t.footnotes.push_back("Values that would need a division by a zero count are left blank.");
                }
                out.tables.push_back(std::move(t));
            }
        }

        if (request.output_enabled("mosaic")) {
            PlotSpec p;
            p.key = "mosaic";
            p.title = "Adjusted Residuals Heatmap";
            p.kind = PlotKind::Heatmap;
            p.x_label = ct.col_name;
            p.y_label = ct.row_name;
            p.row_labels = ct.row_levels;
            p.col_labels = ct.col_levels;
            p.matrix.resize(R, std::vector<double>(C, 0.0));
            for (std::size_t i = 0; i < R; ++i) {
                for (std::size_t j = 0; j < C; ++j) {
                    const double v = res.adj_residuals(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
                    p.matrix[i][j] = std::isnan(v) ? 0.0 : v;
                }
            }
            out.plots.push_back(std::move(p));
        }

        out.analysis_summary = "Chi-square = " + fmt_num(res.chi2) + ", df = " + fmt_num(res.df, 2) +
                               ", p = " + fmt_num(res.p_value) + ", Cramér's V = " + fmt_num(res.cramers_v) + ".";
        drop_undefined_scalars(out);
        return out;
    }
};

// =============================================================================
//  7. ROWSTATS — Rowwise Statistics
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
                            r_max(nrows, nan), r_med(nrows, nan), r_sum(nrows, nan), r_cnt(nrows, nan);
        std::size_t n_used = 0;

        TableOutput t;
        t.key = "table";
        t.title = "Rowwise Statistics";
        t.headers = {"Row", "Count", "Mean", "Std. Dev.", "Min", "Median", "Max", "Sum"};

        for (std::size_t r = 0; r < nrows; ++r) {
            if (request.is_row_excluded(r)) continue;
            ++n_used;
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
            if (static_cast<int>(t.rows.size()) < request.preferences.max_table_rows) {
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

        if (n_used == 0) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "No rows are selected");
        }
        if (n_used > t.rows.size()) {
            t.footnotes.push_back("Showing the first " + std::to_string(t.rows.size()) + " of " + std::to_string(n_used) +
                                  " rows; save the results to get all of them.");
        }

        ProcedureOutput out;
        out.procedure_id = "ROWSTATS";
        out.title = "Rowwise Statistics";
        out.scalars["rows"] = static_cast<double>(n_used);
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
                               " columns for " + std::to_string(n_used) + " rows.";
        return out;
    }
};

// =============================================================================
//  8. SUBSET — Subset (Grouped) Analysis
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

        BoxSeries boxes(palette_color(0));
        for (const auto& grp : gd.group_order) {
            const auto sorted = st::math::clean_and_sort(gd.groups.at(grp));
            const auto s = describe_stats(sorted);
            t.rows.push_back({
                grp, static_cast<std::int64_t>(s.count),
                s.mean, num_cell(s.stddev), s.median, s.iqr,
                s.minimum, s.maximum, num_cell(s.stnd_skewness), num_cell(s.stnd_kurtosis)
            });

            boxes.add(grp, s, sorted);
        }
        boxes.append_to(p);

        if (gd.missing_count > 0) t.footnotes.push_back(dropped_rows_note(gd.missing_count));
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
    registry.register_procedure(std::make_shared<RowStatsProcedure>());
    registry.register_procedure(std::make_shared<SubsetProcedure>());
}

}  // namespace st::proc
