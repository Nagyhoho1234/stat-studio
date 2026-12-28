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
#include <optional>
#include <string>
#include <string_view>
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
// Exact tabulated values for n = 2..25; asymptotic formulas for n > 25.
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
// c4 squared bias correction factor for S^2 / median chart constants
[[nodiscard]] double const_m3_median_factor(int n) noexcept;

// =============================================================================
// Western Electric / Nelson Runs Rules
// =============================================================================
struct RunRuleViolation {
    size_t index{0};       // 0-based index into plotted series
    int rule{0};           // 1, 2, 3, or 4
    std::string side;      // "upper" or "lower"
    std::string message;
};

struct RunsAnalysis {
    std::vector<RunRuleViolation> violations;
    std::vector<size_t> ooc_indices;  // unique indices failing Rule 1 (> k sigma)
    int rule1_count{0};
    int rule2_count{0};
    int rule3_count{0};
    int rule4_count{0};
};

// Evaluate Western Electric / Nelson Rules 1-4:
//   Rule 1: 1 point beyond center +/- k_sigma * sigma (default k=3)
//   Rule 2: 2 of 3 consecutive points beyond center +/- (2/3 * k_sigma) * sigma on same side
//   Rule 3: 4 of 5 consecutive points beyond center +/- (1/3 * k_sigma) * sigma on same side
//   Rule 4: 8 consecutive points on the same side of the center line
// Supports either constant or variable per-point sigma (e.g. unequal subgroup sizes).
[[nodiscard]] RunsAnalysis check_runs_rules(
    const std::vector<double>& values,
    double center,
    const std::vector<double>& sigma_per_point,
    double k_sigma = 3.0,
    bool check_rules_2_to_4 = true);

[[nodiscard]] RunsAnalysis check_runs_rules(
    const std::vector<double>& values,
    double center,
    double sigma,
    double k_sigma = 3.0,
    bool check_rules_2_to_4 = true);

// Overload for asymmetric / exact UCL & LCL (e.g., S-squared chi-squared limits).
[[nodiscard]] RunsAnalysis check_limits_and_runs(
    const std::vector<double>& values,
    double center,
    const std::vector<double>& lcl,
    const std::vector<double>& ucl,
    bool check_rules_2_to_4 = true);

[[nodiscard]] std::string alert_status_from_runs(const RunsAnalysis& runs);

// =============================================================================
// Data extraction helpers
// =============================================================================
[[nodiscard]] st::core::Result<const st::model::Column*> require_column(
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request,
    const std::string& key);

[[nodiscard]] std::vector<double> extract_numeric_column(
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
};

// Extract subgroups from either:
//   (a) multiple columns (wide format: each row is a subgroup), or
//   (b) single data column + optional Group column or fixed SubgroupSize option.
[[nodiscard]] st::core::Result<std::vector<Subgroup>> extract_subgroups(
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request,
    const std::string& data_key = "Data",
    const std::string& group_key = "Subgroup",
    int default_subgroup_size = 5,
    bool allow_size_1 = false);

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
    double cl,
    const std::vector<double>& ucl,
    const std::vector<size_t>& ooc_indices = {},
    const std::string& series_name = "Statistic");

// Build violations table from RunsAnalysis.
[[nodiscard]] st::engine::TableOutput make_violations_table(
    const std::string& key,
    const std::string& title,
    const std::vector<double>& values,
    const RunsAnalysis& runs);

// Build subgroup summary table (Subgroup, n, Statistic, LCL, CL, UCL, Status).
[[nodiscard]] st::engine::TableOutput make_chart_points_table(
    const std::string& key,
    const std::string& title,
    const std::string& stat_label,
    const std::vector<std::string>& labels,
    const std::vector<int>& sample_sizes,
    const std::vector<double>& values,
    const std::vector<double>& lcl,
    double cl,
    const std::vector<double>& ucl,
    const RunsAnalysis& runs);

// Build a simple key-value summary table.
[[nodiscard]] st::engine::TableOutput make_kv_table(
    const std::string& key,
    const std::string& title,
    const std::vector<std::pair<std::string, st::engine::CellValue>>& rows,
    const std::string& summary_text = {});

// Safe double parse from optional numeric input field (or option).
[[nodiscard]] std::optional<double> opt_double_if_present(
    const st::engine::ProcedureRequest& request,
    const std::string& key);

// Register helper lambdas across SPC translation units.
void register_var_charts(st::engine::ProcedureRegistry& registry);
void register_attr_charts(st::engine::ProcedureRegistry& registry);
void register_adv_charts(st::engine::ProcedureRegistry& registry);
void register_capability_procs(st::engine::ProcedureRegistry& registry);
void register_gage_procs(st::engine::ProcedureRegistry& registry);
void register_sampling_qm_procs(st::engine::ProcedureRegistry& registry);

}  // namespace st::proc::spc
