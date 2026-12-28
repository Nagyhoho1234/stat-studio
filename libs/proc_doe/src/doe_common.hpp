#pragma once
// =============================================================================
//  doe_common.hpp — shared DOE data structures, model matrices, evaluation
// =============================================================================

#include "st/core/types.hpp"
#include "st/engine/output.hpp"
#include "st/engine/procedure.hpp"
#include "st/model/column.hpp"

#include <Eigen/Dense>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace st::proc::doe {

struct DesignMatrix {
    std::string design_name;
    std::string design_type;
    std::string resolution;
    bool is_mixture{false};
    int default_model_order{1};  // 1=main, 2=main+2FI, 3=quadratic

    std::vector<std::string> factor_names;
    std::vector<bool> is_categorical;
    std::vector<std::vector<std::string>> cat_levels;
    std::vector<double> low_vals;
    std::vector<double> high_vals;

    // Coded numeric matrix (N x k). For categorical columns, holds integer level index (0..L-1)
    // or centered coding for orthogonal evaluation when numeric.
    Eigen::MatrixXd coded;
    // Actual/natural numeric matrix (N x k). Same size as coded.
    Eigen::MatrixXd natural;
    // Text values for categorical factors (empty vector for numeric factors).
    std::vector<std::vector<std::string>> text_values;

    std::vector<int> std_order;
    std::vector<int> run_order;
    std::vector<int> block;
    std::vector<std::string> point_type;

    std::vector<std::string> generators;
    std::vector<std::string> defining_relation;
    std::vector<std::string> alias_lines;
    std::vector<std::string> notes;
    int n_center_points{0};

    [[nodiscard]] int n_runs() const noexcept { return static_cast<int>(coded.rows()); }
    [[nodiscard]] int n_factors() const noexcept { return static_cast<int>(factor_names.size()); }
};

struct ModelMatrixInfo {
    Eigen::MatrixXd X;
    std::vector<std::string> term_names;
    bool has_intercept{true};
};

struct DesignEvaluation {
    int n_runs{0};
    int n_factors{0};
    int n_model_terms{0};
    int df_model{0};
    int df_error{0};
    int df_pure_error{0};
    int df_lack_of_fit{0};
    int n_unique_points{0};
    int n_center_points{0};
    double det_xtx{0.0};
    double log_det_xtx{0.0};
    double d_efficiency{0.0};
    double g_efficiency{0.0};
    double a_efficiency{0.0};
    double avg_pred_var{0.0};
    double max_pred_var{0.0};
    double condition_number{0.0};
    double max_abs_corr{0.0};
    double max_vif{1.0};
    double alias_trace{0.0};
    bool is_orthogonal{false};
    bool rank_deficient{false};
    std::vector<std::string> term_names;
    std::vector<double> vifs;
    Eigen::MatrixXd corr_matrix;
    std::vector<std::string> corr_labels;
    Eigen::MatrixXd alias_matrix;
    std::vector<std::string> extra_term_names;
};

// Build default factor names A, B, C, ... or from comma-separated option string.
[[nodiscard]] std::vector<std::string> parse_factor_names(const st::engine::ProcedureRequest& req,
                                                          int count,
                                                          const std::string& opt_key = "factor_names",
                                                          const std::string& prefix = "X");

// Ensure default low/high ranges for k numeric factors.
void fill_default_bounds(DesignMatrix& dm);

// Compute natural matrix from coded matrix using low_vals / high_vals.
void sync_natural_from_coded(DesignMatrix& dm);

// Parse model order from option string ("main", "2fi", "quadratic", "cubic", or int 1/2/3).
[[nodiscard]] int parse_model_order(const st::engine::ProcedureRequest& req,
                                    int fallback = 2,
                                    const std::string& key = "model_order");

// Build polynomial/Scheffe model matrix from numeric coded matrix (N x k).
[[nodiscard]] ModelMatrixInfo build_model_matrix(const Eigen::MatrixXd& coded,
                                                 const std::vector<std::string>& factor_names,
                                                 int model_order,
                                                 bool is_mixture = false);

// Build model matrix handling mixed numeric & categorical factors (sum-to-zero effects coding).
[[nodiscard]] ModelMatrixInfo build_design_model_matrix(const DesignMatrix& dm, int model_order);

// Evaluate design quality metrics (D/G/A-efficiency, VIF, condition number, alias matrix, df).
[[nodiscard]] DesignEvaluation evaluate_design(const DesignMatrix& dm, int model_order);

// Shuffle run order deterministically (keeps std_order tracking original order).
void randomize_design(DesignMatrix& dm, uint32_t seed);

// Assign balanced blocks to rows if not already assigned.
void assign_balanced_blocks(DesignMatrix& dm, int n_blocks);

// Count unique design points (rows) using rounded numeric/text key.
[[nodiscard]] int count_unique_runs(const DesignMatrix& dm);

// Build a clean double vector from a numeric column or return error.
[[nodiscard]] st::core::Result<std::vector<double>> read_numeric_column(
    const st::model::DataBook& databook,
    const std::string& name);

// Build standard ProcedureOutput for any generated design.
[[nodiscard]] st::engine::ProcedureOutput build_design_output(
    const std::string& proc_id,
    const std::string& title,
    const DesignMatrix& dm,
    const DesignEvaluation& eval,
    std::vector<st::engine::TableOutput> extra_tables = {},
    std::vector<st::engine::PlotSpec> extra_plots = {},
    std::vector<std::string> extra_warnings = {});

// Small formatting helpers.
[[nodiscard]] std::string fmt_double(double v, int digits = 4);
[[nodiscard]] std::string make_default_factor_name(int index);
[[nodiscard]] std::string upper_copy(std::string s);
[[nodiscard]] std::string lower_copy(std::string s);
[[nodiscard]] std::vector<int> parse_int_list(const std::string& raw);
[[nodiscard]] std::vector<double> parse_double_list(const std::string& raw);
[[nodiscard]] std::vector<std::string> parse_str_list(const std::string& raw);

// Shared standard option descriptors for design procedures.
[[nodiscard]] std::vector<st::engine::OptionSpec> common_design_options(
    int default_factors = 3,
    bool include_model_order = true);

// Shared standard output pane specs for design procedures.
[[nodiscard]] std::vector<st::engine::OutputPaneSpec> common_design_outputs();

// Shared plot helper: create scatter/ternary geometry plot from DesignMatrix.
[[nodiscard]] st::engine::PlotSpec build_geometry_plot(const DesignMatrix& dm);

// Normal probability plotting positions (Blom approximation).
[[nodiscard]] double blom_z(size_t rank_1based, size_t n);

}  // namespace st::proc::doe
