#pragma once
// =============================================================================
//  describe_helpers.hpp — shared internal helpers for proc_describe
// =============================================================================

#include "st/core/job.hpp"
#include "st/core/types.hpp"
#include "st/engine/output.hpp"
#include "st/engine/procedure.hpp"
#include "st/math/descriptive.hpp"
#include "st/math/distributions.hpp"
#include "st/model/datasheet.hpp"

#include <Eigen/Dense>

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace st::proc::detail {

inline constexpr double kPi = 3.14159265358979323846;

// Format a numeric value cleanly for summary text and annotations.
[[nodiscard]] std::string fmt_num(double v, int sig = 6);

// Normalize confidence level from options (accepts 95 or 0.95 -> returns 0.95 in (0,1)).
[[nodiscard]] double normalize_conf_level(double raw, double fallback_frac = 0.95);

// Table cell for a number that may be undefined (NaN -> blank cell).
[[nodiscard]] st::engine::CellValue num_cell(double v);

// Option that has no value unless the user supplied one (null / absent / blank -> nullopt).
[[nodiscard]] std::optional<double> optional_double(const st::engine::ProcedureRequest& request,
                                                    const std::string& key);

// True when every finite value is the same number up to rounding.
[[nodiscard]] bool is_constant(const std::vector<double>& values);

// Error for procedures that are meaningless on constant data.
[[nodiscard]] std::optional<st::core::Error> require_variation(const std::vector<double>& values,
                                                               const std::string& name);

// Summary statistics with undefined quantities set to NaN: SD for n < 2, skewness for n < 3,
// kurtosis for n < 4, and skewness/kurtosis of constant data (whose SD is exactly 0).
[[nodiscard]] st::math::SummaryStats describe_stats(const std::vector<double>& values,
                                                    double trim_fraction = 0.05,
                                                    double winsor_fraction = 0.05);

// Upper tail P(X > x), computed without 1 - cdf cancellation. NaN if not computable.
[[nodiscard]] double dist_sf(st::math::DistKind kind, double x, const std::vector<double>& params);

// Normalize string to lowercase ASCII.
[[nodiscard]] std::string to_lower_ascii(std::string_view s);

// Extract finite numeric values (excluding missing and request.excluded_rows).
struct NumericColumnData {
    std::string name;
    std::string units;
    std::vector<double> values;
    std::vector<std::size_t> row_indices;
    std::size_t total_rows{0};
    std::size_t missing_count{0};
};

[[nodiscard]] st::core::Result<NumericColumnData> extract_numeric_column(
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request,
    const std::string& col_name);

// Extract complete-case aligned rows across multiple numeric columns.
struct MultiNumericData {
    std::vector<std::string> names;
    std::vector<std::vector<double>> cols;  // cols[j][i]
    std::vector<std::size_t> row_indices;
    std::size_t total_rows{0};
    std::size_t dropped_rows{0};
};

[[nodiscard]] st::core::Result<MultiNumericData> extract_multi_numeric(
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request,
    const std::vector<std::string>& col_names);

// Extract string labels from any column (numeric/text/datetime), omitting missing/excluded.
struct CategoryColumnData {
    std::string name;
    std::vector<std::string> values;
    std::vector<std::string> levels;  // distinct values, numeric order for numeric columns
    std::vector<std::size_t> row_indices;
    std::size_t missing_count{0};
};

[[nodiscard]] st::core::Result<CategoryColumnData> extract_category_column(
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request,
    const std::string& col_name);

// Extract aligned pairs of categorical values (for CROSSTABS / CONTINGENCY).
struct PairedCategoryData {
    std::string row_name;
    std::string col_name;
    std::vector<std::string> row_vals;
    std::vector<std::string> col_vals;
    std::vector<std::string> row_levels;
    std::vector<std::string> col_levels;
    std::vector<double> row_scores;  // the values of a numeric column, otherwise 1, 2, ...
    std::vector<double> col_scores;
    Eigen::MatrixXd counts;  // r x c (with optional frequency weighting)
    double total{0.0};
    std::size_t missing_count{0};  // rows dropped because a factor or frequency was missing
};

[[nodiscard]] st::core::Result<PairedCategoryData> extract_contingency(
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request,
    const std::string& row_col_name,
    const std::string& col_col_name,
    const std::string& freq_col_name = {},
    bool order_of_appearance = false);  // text levels only; numeric levels always ascend

// Extract numeric values grouped by a categorical/any column.
struct GroupedData {
    std::string data_name;
    std::string group_name;
    std::vector<std::string> group_order;
    std::map<std::string, std::vector<double>> groups;
    std::size_t missing_count{0};
};

[[nodiscard]] st::core::Result<GroupedData> extract_grouped_numeric(
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request,
    const std::string& data_col_name,
    const std::string& group_col_name);

struct NormalityResult {
    double stat{0.0};
    double p_value{1.0};
    bool valid{false};
};

[[nodiscard]] NormalityResult shapiro_wilk_test(const std::vector<double>& raw);

// Contingency table independence stats.
struct Chi2IndepResult {
    double chi2{0.0};
    double df{0.0};
    double p_value{1.0};
    double cramers_v{0.0};
    double phi{0.0};
    double contingency_coeff{0.0};
    double yates_chi2{0.0};
    double yates_p_value{1.0};
    Eigen::MatrixXd expected;
    Eigen::MatrixXd adj_residuals;  // (O-E) / sqrt(E (1 - Ri/n) (1 - Cj/n)); NaN when undefined
};

[[nodiscard]] Chi2IndepResult compute_chi2_independence(const Eigen::MatrixXd& obs);

struct Fisher2x2Result {
    bool valid{false};
    double p_two_sided{1.0};
    double p_left{1.0};
    double p_right{1.0};
};

[[nodiscard]] Fisher2x2Result compute_fisher_exact_2x2(std::int64_t a, std::int64_t b,
                                                       std::int64_t c, std::int64_t d);

// Outlier tests.
struct GrubbsTestResult {
    double g_stat{0.0};
    double g_crit{0.0};
    std::size_t index{0};
    double value{0.0};
    double p_value{1.0};
    bool valid{false};
};

[[nodiscard]] GrubbsTestResult compute_grubbs_test(const std::vector<double>& raw, double alpha = 0.05);

// Dixon's test for the five situations of the Statgraphics specification. The p-values are exact
// for a normal sample: they are obtained by numerical integration, not from a printed table.
struct DixonSituation {
    std::string label;
    double statistic{0.0};
    double p_value{1.0};
};

// Empty unless 4 <= n <= 30 and the statistics are defined.
[[nodiscard]] std::vector<DixonSituation> compute_dixon_tests(const std::vector<double>& raw);

// Tolerance limit factors.
[[nodiscard]] double normal_two_sided_k(double n, double p_prop, double conf);
[[nodiscard]] double normal_one_sided_k(double n, double p_prop, double conf);

struct NonparamTolResult {
    std::size_t lower_rank{1};   // 1-based order statistic
    std::size_t upper_rank{1};   // 1-based order statistic
    double lower_value{0.0};
    double upper_value{0.0};
    double achieved_conf{0.0};
    bool feasible{false};
};

[[nodiscard]] NonparamTolResult compute_nonparam_tolerance(const std::vector<double>& sorted,
                                                           double p_prop, double conf,
                                                           bool two_sided);

// Distribution name parsing / display.
[[nodiscard]] std::optional<st::math::DistKind> parse_dist_kind(const std::string& name);
[[nodiscard]] std::string dist_kind_label(st::math::DistKind kind);

// Default-friendly palette colors.
inline const char* palette_color(std::size_t idx) noexcept {
    static constexpr const char* kColors[] = {
        "#2563EB", "#DC2626", "#16A34A", "#D97706",
        "#7C3AED", "#0891B2", "#DB2777", "#65A30D",
        "#475569", "#EA580C", "#0D9488", "#9333EA"
    };
    return kColors[idx % (sizeof(kColors) / sizeof(kColors[0]))];
}

// ---- Censored data (describe_censored.cpp) ----------------------------------

// Observation known to lie in (lo, hi]. exact: lo == hi. Left-censored: lo = -inf. Right-censored: hi = +inf.
struct CensoredObs {
    double lo{0.0};
    double hi{0.0};
    [[nodiscard]] bool exact() const noexcept { return lo == hi; }
    [[nodiscard]] bool right() const noexcept;
    [[nodiscard]] bool left() const noexcept;
};

struct CensoredSample {
    std::string name;
    std::vector<CensoredObs> obs;
    std::size_t n_exact{0};
    std::size_t n_left{0};
    std::size_t n_right{0};
    std::size_t n_interval{0};
    std::size_t missing_count{0};
};

// Shared "CensorCoding" option: Spec (0 = uncensored, 1 = right-, -1 = left-censored) or EventIs1.
[[nodiscard]] st::engine::OptionSpec censor_coding_option();

// Reads Data plus an optional Censor column, or Data/Upper limits when upper_name is not empty.
[[nodiscard]] st::core::Result<CensoredSample> extract_censored(
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request,
    const std::string& data_name,
    const std::string& censor_name,
    const std::string& upper_name = {});

struct CensoredFit {
    std::vector<double> params;
    std::vector<std::string> param_names;
    double log_likelihood{0.0};
};

// Maximum likelihood under arbitrary censoring. kind: Normal, Lognormal, Weibull or Exponential.
[[nodiscard]] st::core::Result<CensoredFit> fit_censored(st::math::DistKind kind,
                                                         const std::vector<CensoredObs>& obs);

// Turnbull nonparametric MLE: probability mass on the innermost intervals (lower, upper].
struct TurnbullResult {
    std::vector<double> lower;
    std::vector<double> upper;
    std::vector<double> mass;
    int iterations{0};
    bool converged{false};
};

[[nodiscard]] TurnbullResult turnbull_estimate(const std::vector<CensoredObs>& obs,
                                               const st::core::JobContext& job);

// Helper for computing rank-based correlation p-value via t approximation. NaN when undefined.
[[nodiscard]] double corr_pvalue(double r, std::size_t n);

// Helper to compute log-gamma-based log PDF of Normal.
[[nodiscard]] double log_normal_pdf(double x, double mu, double sigma);

}  // namespace st::proc::detail
