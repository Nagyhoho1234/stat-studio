#pragma once
// =============================================================================
//  spc_common.hpp — shared SPC constants, runs rules, data & output helpers
// =============================================================================

#include "st/core/types.hpp"
#include "st/engine/output.hpp"
#include "st/engine/procedure.hpp"
#include "st/engine/registry.hpp"
#include "st/engine/schema.hpp"
#include "st/math/descriptive.hpp"
#include "st/math/distributions.hpp"
#include "st/model/datasheet.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace st::proc::spc {

// =============================================================================
// Standard SPC Control Chart Constants (ASTM STP 15D / Montgomery Tables)
// =============================================================================
struct ChartConstants {
    double d2{1.0};
    double d3{0.0};
    double c4{1.0};
    double A2{0.0};
    double A3{0.0};
    double B3{0.0};
    double B4{0.0};
    double D3{0.0};
    double D4{0.0};
    double E2{0.0};
};

// Returns ASTM/Montgomery control chart constants for subgroup size n (clamped >= 2).
// Tabulated values for n = 2..25; numerical integration (cached) for n > 25.
[[nodiscard]] ChartConstants chart_constants(int n) noexcept;
[[nodiscard]] double const_d2(int n) noexcept;
[[nodiscard]] double const_d3(int n) noexcept;
[[nodiscard]] double const_c4(int n) noexcept;
[[nodiscard]] double const_A2(int n) noexcept;
[[nodiscard]] double const_A3(int n) noexcept;
[[nodiscard]] double const_B3(int n) noexcept;
[[nodiscard]] double const_B4(int n) noexcept;
[[nodiscard]] double const_D3(int n) noexcept;
[[nodiscard]] double const_D4(int n) noexcept;
[[nodiscard]] double const_E2(int n) noexcept;
// Standard error of the median of n normal values, in units of sigma / sqrt(n)
[[nodiscard]] double const_m3_median_factor(int n) noexcept;

// =============================================================================
// Option parsing (strict: bad text, NaN/Inf and out-of-range values are errors)
// =============================================================================
// Reads options and remembers the first problem, so a procedure can read everything
// it needs and then return `error()` once.
class OptionReader {
public:
    explicit OptionReader(const st::engine::ProcedureRequest& request) : request_(request) {}

    [[nodiscard]] double number(const std::string& key, double fallback, double lo, double hi);
    [[nodiscard]] int integer(const std::string& key, int fallback, int lo, int hi);
    // Blank or absent means "not given".
    [[nodiscard]] std::optional<double> optional(const std::string& key);
    [[nodiscard]] std::optional<double> optional_positive(const std::string& key);
    [[nodiscard]] double required(const std::string& key, const std::string& label);
    // Case-insensitive; returns the canonical spelling from `choices`.
    [[nodiscard]] std::string choice(const std::string& key, const std::string& fallback,
                                     const std::vector<std::string>& choices);
    [[nodiscard]] bool flag(const std::string& key, bool fallback);

    void fail(std::string message);
    [[nodiscard]] bool failed() const noexcept { return error_.has_value(); }
    [[nodiscard]] st::core::Error error() const { return *error_; }

private:
    [[nodiscard]] std::optional<double> parse(const std::string& key);

    const st::engine::ProcedureRequest& request_;
    std::optional<st::core::Error> error_;
};

// Whole-string number parse ("7,5", "abc", "nan" and "3 mm" are all rejected).
[[nodiscard]] std::optional<double> parse_finite_number(std::string_view text);

// Option as text, accepting numbers as well as strings.
[[nodiscard]] std::string option_text(const st::engine::ProcedureRequest& request,
                                      const std::string& key);

// =============================================================================
// Runs rules
// =============================================================================
// Center line that is either one value or one value per plotted point.
struct CenterLine {
    CenterLine(double c) : common(c) {}                                      // NOLINT(google-explicit-constructor)
    CenterLine(std::vector<double> v)                                        // NOLINT(google-explicit-constructor)
        : common(v.empty() ? 0.0 : v.front()), per_point(std::move(v)) {}
    [[nodiscard]] double at(size_t i) const noexcept {
        return i < per_point.size() ? per_point[i] : common;
    }
    double common{0.0};
    std::vector<double> per_point;
};

// Sample sizes shown in point tables; kept as doubles so U-chart areas such as 0.4 survive.
struct SampleSizes {
    SampleSizes(const std::vector<int>& v) : n(v.begin(), v.end()) {}        // NOLINT(google-explicit-constructor)
    SampleSizes(std::vector<double> v) : n(std::move(v)) {}                  // NOLINT(google-explicit-constructor)
    std::vector<double> n;
};

struct RunsOptions {
    RunsOptions(bool on = true) : enabled(on) {}                             // NOLINT(google-explicit-constructor)
    bool enabled{true};    // rules 4 and 5 (same side, trend)
    bool zones{true};      // rules 2 and 3 (2 of 3, 4 of 5)
    bool extended{false};  // rules 6, 7 and 8
};

// "RunsRules" and "ExtendedRunsRules" options shared by the control charts.
[[nodiscard]] RunsOptions read_runs_options(OptionReader& options);
[[nodiscard]] st::engine::OptionSpec extended_runs_option();

struct RunRuleViolation {
    size_t index{0};       // 0-based index into plotted series
    int rule{0};           // 1..9
    std::string side;      // "upper", "lower" or "both"
    std::string message;
};

struct RunsAnalysis {
    std::vector<RunRuleViolation> violations;
    std::vector<size_t> ooc_indices;  // unique indices failing Rule 1 (beyond a limit)
    int rule1_count{0};
    int rule2_count{0};
    int rule3_count{0};
    int rule4_count{0};
    int rule5_count{0};
    int rule6_count{0};
    int rule7_count{0};
    int rule8_count{0};
    int rule9_count{0};

    void add(size_t index, int rule, std::string side, std::string message);
};

// Rules evaluated (sigma is one third of the distance to a k-sigma limit):
//   1: point beyond center +/- k_sigma * sigma
//   2: 2 of 3 points beyond 2 sigma on the same side, the current point included
//   3: 4 of 5 points beyond 1 sigma on the same side, the current point included
//   4: 8 points in a row on the same side of the center line
//   5: 8 points in a row all increasing or all decreasing
//   6: 15 points in a row within 1 sigma            (extended)
//   7: 8 points in a row beyond 2 sigma, either side (extended)
//   8: 8 points in a row alternating up and down     (extended)
[[nodiscard]] RunsAnalysis check_runs_rules(
    const std::vector<double>& values,
    const CenterLine& center,
    const std::vector<double>& sigma_per_point,
    double k_sigma = 3.0,
    const RunsOptions& options = true);

[[nodiscard]] RunsAnalysis check_runs_rules(
    const std::vector<double>& values,
    const CenterLine& center,
    double sigma,
    double k_sigma = 3.0,
    const RunsOptions& options = true);

// Rule 1 against explicit limits. The zone rules need `zone_sigma`, the true standard
// deviation of each plotted value: a limit clamped at zero says nothing about it.
// Without zone_sigma, rules 2, 3, 6 and 7 are not evaluated.
[[nodiscard]] RunsAnalysis check_limits_and_runs(
    const std::vector<double>& values,
    const CenterLine& center,
    const std::vector<double>& lcl,
    const std::vector<double>& ucl,
    const RunsOptions& options = true,
    const std::vector<double>& zone_sigma = {},
    const std::vector<double>& zone_sigma_below = {});  // when the lower side differs

// Rule 9 (Benneyan): a run of zeros so long that its probability is at most alpha.
// prob_zero[i] is the in-control probability that point i equals zero.
void apply_zero_run_rule(RunsAnalysis& runs, const std::vector<double>& values,
                         const std::vector<double>& prob_zero, double alpha);

[[nodiscard]] std::string alert_status_from_runs(const RunsAnalysis& runs);

// =============================================================================
// Data extraction helpers
// =============================================================================
[[nodiscard]] st::core::Result<const st::model::Column*> require_column(
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request,
    const std::string& key);

// nullptr when the input is blank; an error when a name is given but does not resolve.
[[nodiscard]] st::core::Result<const st::model::Column*> optional_column(
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request,
    const std::string& key);

// True for a row removed by the Select expression: the series closes up over it.
[[nodiscard]] bool is_filtered_out(const st::engine::ProcedureRequest& request, size_t row);

[[nodiscard]] std::vector<double> extract_numeric_column(
    const st::model::Column& col,
    const st::engine::ProcedureRequest& request);

// Time-ordered observations with their source rows. Rows removed by a Select expression
// close up; missing values and interactively excluded rows leave a gap, and a moving
// range must not be taken across a gap.
struct OrderedSeries {
    std::vector<double> values;
    std::vector<double> row_number;      // 1-based source row
    std::vector<double> position;        // 1-based place in the series, gaps counted
    std::vector<std::string> labels;     // row number as text
    std::vector<bool> follows_gap;       // true when values[i-1] is not the preceding row

    // Ranges of `span` adjacent values; ends[i] is the index of the last value used.
    struct MovingRanges {
        std::vector<double> ranges;
        std::vector<size_t> ends;
        [[nodiscard]] double mean() const;
    };
    [[nodiscard]] MovingRanges moving_ranges(size_t span = 2) const;
    [[nodiscard]] MovingRanges moving_ranges_of(const std::vector<double>& v, size_t span = 2) const;
};

[[nodiscard]] OrderedSeries extract_series(
    const st::model::Column& col,
    const st::engine::ProcedureRequest& request);

struct PairedXY {
    std::vector<double> x;
    std::vector<double> y;
    std::vector<size_t> row_indices;
};

[[nodiscard]] PairedXY extract_paired_numeric(
    const st::model::Column& xcol,
    const st::model::Column& ycol,
    const st::engine::ProcedureRequest& request);

struct Subgroup {
    std::string label;
    std::vector<double> values;
    size_t start_row{0};
    std::vector<size_t> rows;  // 0-based source row of each value
};

struct SubgroupData {
    std::vector<Subgroup> groups;
    std::vector<std::string> notes;  // dropped or repeated subgroups, for ProcedureOutput::warnings
};

// Extract subgroups from either:
//   (a) multiple columns (wide format: each row is a subgroup), or
//   (b) single data column + optional Group column (consecutive rows with the same code
//       form a subgroup) or fixed SubgroupSize option (consecutive rows by position).
// Subgroups with fewer than two values are dropped and noted.
[[nodiscard]] st::core::Result<SubgroupData> extract_subgroups(
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request,
    const std::string& data_key = "Data",
    const std::string& group_key = "Subgroup",
    int default_subgroup_size = 5);

struct CountSampleData {
    std::vector<double> count;
    std::vector<double> size;
    std::vector<double> idx;           // 1-based source row
    std::vector<std::string> labels;
    OrderedSeries order;               // gap information for moving ranges
};

enum class CountKind { Defectives, Defects };

// Counts with their sample sizes. A negative count, a sample size that is not positive or,
// for defectives, a count above the sample size is a data error and is reported by row.
[[nodiscard]] st::core::Result<CountSampleData> extract_count_and_size(
    const st::model::DataBook& db,
    const st::engine::ProcedureRequest& req,
    CountKind kind,
    double default_size);

// Extract complete numeric matrix (rows x cols) from a NumericColumnList input key.
struct NumericMatrixData {
    Eigen::MatrixXd matrix;
    std::vector<std::string> col_names;
    std::vector<size_t> row_indices;
};

[[nodiscard]] st::core::Result<NumericMatrixData> extract_numeric_matrix(
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request,
    const std::string& key = "Variables",
    size_t min_cols = 1,
    size_t min_rows = 2);

// Build string formatting helper for tables/annotations.
[[nodiscard]] std::string fmt_num(double v, int digits = 4);

// Build a standard ControlChart PlotSpec with optional variable UCL/LCL bands.
[[nodiscard]] st::engine::PlotSpec make_control_chart_plot(
    const std::string& key,
    const std::string& title,
    const std::string& x_label,
    const std::string& y_label,
    const std::vector<double>& x,
    const std::vector<double>& y,
    const std::vector<double>& lcl,
    const CenterLine& cl,
    const std::vector<double>& ucl,
    const std::vector<size_t>& ooc_indices = {},
    const std::string& series_name = "Statistic");

// Build violations table from RunsAnalysis.
[[nodiscard]] st::engine::TableOutput make_violations_table(
    const std::string& key,
    const std::string& title,
    const std::vector<double>& values,
    const RunsAnalysis& runs,
    const std::vector<std::string>& labels = {});

// Build subgroup summary table (Subgroup, n, Statistic, LCL, CL, UCL, Status).
[[nodiscard]] st::engine::TableOutput make_chart_points_table(
    const std::string& key,
    const std::string& title,
    const std::string& stat_label,
    const std::vector<std::string>& labels,
    const SampleSizes& sample_sizes,
    const std::vector<double>& values,
    const std::vector<double>& lcl,
    const CenterLine& cl,
    const std::vector<double>& ucl,
    const RunsAnalysis& runs);

// Build a simple key-value summary table.
[[nodiscard]] st::engine::TableOutput make_kv_table(
    const std::string& key,
    const std::string& title,
    const std::vector<std::pair<std::string, st::engine::CellValue>>& rows,
    const std::string& summary_text = {});

// Z value that leaves probability q above it; nullopt when q is not strictly inside (0, 1),
// where no finite Z exists.
[[nodiscard]] std::optional<double> z_from_tail(double q);

// P(T' <= t) for the noncentral t distribution with `df` degrees of freedom.
[[nodiscard]] double noncentral_t_cdf(double t, double df, double noncentrality);

// Covariance matrix check that ignores measurement units: standardizes to a correlation
// matrix and rejects it when its smallest eigenvalue is negligible.
[[nodiscard]] st::core::Result<Eigen::MatrixXd> invert_covariance(
    const Eigen::MatrixXd& covariance,
    const std::vector<std::string>& names);

// Register helper lambdas across SPC translation units.
void register_var_charts(st::engine::ProcedureRegistry& registry);
// The same charts for the capability analyses.
[[nodiscard]] std::shared_ptr<st::engine::IProcedure> make_individuals_chart();
[[nodiscard]] std::shared_ptr<st::engine::IProcedure> make_xbar_r_chart();
void register_attr_charts(st::engine::ProcedureRegistry& registry);
void register_adv_charts(st::engine::ProcedureRegistry& registry);
void register_arima_chart(st::engine::ProcedureRegistry& registry);
void register_capability_procs(st::engine::ProcedureRegistry& registry);
void register_gage_procs(st::engine::ProcedureRegistry& registry);
void register_sampling_qm_procs(st::engine::ProcedureRegistry& registry);

}  // namespace st::proc::spc
