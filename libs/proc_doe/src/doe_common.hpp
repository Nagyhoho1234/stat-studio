#pragma once
// =============================================================================
//  doe_common.hpp — shared DOE data structures, model matrices, evaluation
// =============================================================================

#include "st/core/job.hpp"
#include "st/core/types.hpp"
#include "st/engine/output.hpp"
#include "st/engine/procedure.hpp"
#include "st/model/column.hpp"

#include <Eigen/Dense>

#include <cstddef>
#include <cstdint>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace st::proc::doe {

// Raised by the option readers and design generators for requests that cannot be honoured.
// guard_run() turns it into a Result error, so no design is ever silently altered.
class DoeError : public std::runtime_error {
public:
    explicit DoeError(const std::string& msg,
                      st::core::ErrorCode code = st::core::ErrorCode::InvalidArgument)
        : std::runtime_error(msg), code_(code) {}
    [[nodiscard]] st::core::ErrorCode code() const noexcept { return code_; }

private:
    st::core::ErrorCode code_;
};

[[noreturn]] void fail(const std::string& msg);

// Throws CancelledError when the job was cancelled; call in every long loop.
void check_cancel(const st::core::JobContext* job);

// Largest design this library will generate.
inline constexpr long long kMaxDesignRuns = 20000;

// Throws when a requested run count exceeds kMaxDesignRuns.
void check_run_count(double runs, const std::string& what);

template <typename Fn>
[[nodiscard]] st::core::Result<st::engine::ProcedureOutput> guard_run(Fn&& fn) {
    try {
        return fn();
    } catch (const DoeError& e) {
        return st::core::make_error(e.code(), e.what());
    } catch (const st::core::CancelledError&) {
        return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled.");
    } catch (const std::bad_alloc&) {
        return st::core::make_error(st::core::ErrorCode::OutOfMemory,
                                    "Not enough memory for this design.");
    }
}

// Reads options through their declared specs, so the declared default is always the effective
// default and out-of-range or unknown values are errors instead of being clamped.
class OptionReader {
public:
    OptionReader(std::vector<st::engine::OptionSpec> specs, const st::engine::ProcedureRequest& req)
        : specs_(std::move(specs)), req_(&req) {}
    [[nodiscard]] int get_int(const std::string& key) const;
    [[nodiscard]] double get_double(const std::string& key) const;
    [[nodiscard]] bool get_bool(const std::string& key) const;
    [[nodiscard]] std::string get_str(const std::string& key) const;   // numbers/arrays become text
    [[nodiscard]] std::string get_enum(const std::string& key) const;  // canonical spelling
    [[nodiscard]] uint32_t seed() const { return static_cast<uint32_t>(get_int("seed")); }
    [[nodiscard]] const st::engine::ProcedureRequest& request() const { return *req_; }

private:
    [[nodiscard]] const st::engine::OptionSpec& spec(const std::string& key) const;
    [[nodiscard]] const nlohmann::json& value(const st::engine::OptionSpec& sp) const;
    [[nodiscard]] double number(const st::engine::OptionSpec& sp) const;
    std::vector<st::engine::OptionSpec> specs_;
    const st::engine::ProcedureRequest* req_;
};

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
    std::vector<std::string> block_generators;
    std::vector<std::string> notes;
    std::vector<std::string> warnings;
    int n_center_points{0};
    bool has_blocks{false};         // block column is a nuisance factor (not just a label)
    bool nested{false};             // nested random stages: regression metrics do not apply
    int n_mixture{0};               // leading mixture columns; 0 = all columns if is_mixture
    std::vector<double> mix_lower;  // component lower bounds (empty = none)

    [[nodiscard]] int n_runs() const noexcept { return static_cast<int>(coded.rows()); }
    [[nodiscard]] int n_factors() const noexcept { return static_cast<int>(factor_names.size()); }
};

// One model column: a product of per-factor basis functions.
// parts = (factor index, code); code is the power for numeric/mixture factors and the
// effect-coded level index for categorical factors.
struct ModelTerm {
    std::vector<std::pair<int, int>> parts;  // empty = intercept
    std::string name;
    int group{0};  // index into ModelTerms::group_names (one entry per effect)
};

struct ModelTerms {
    std::vector<ModelTerm> terms;
    std::vector<std::string> group_names;
    bool has_intercept{true};
    [[nodiscard]] int size() const noexcept { return static_cast<int>(terms.size()); }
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
    double avg_pred_var{0.0};  // x'(X'X)^-1 x averaged over the design region
    double max_pred_var{0.0};  // maximum over the design points and a grid of the region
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
    std::vector<std::pair<std::string, double>> block_confounding;  // term, share lost to blocks
    std::vector<std::string> warnings;
    int model_order_used{1};
};

// Factor names from the option (or the "Factors" input). Unnamed factors get unused default
// names; duplicates and surplus names are errors.
[[nodiscard]] std::vector<std::string> parse_factor_names(const st::engine::ProcedureRequest& req,
                                                          int count,
                                                          const std::string& opt_key = "factor_names",
                                                          const std::string& prefix = "");

// Ensure default low/high ranges for k numeric factors.
void fill_default_bounds(DesignMatrix& dm);

// Compute natural matrix from coded matrix using low_vals / high_vals.
void sync_natural_from_coded(DesignMatrix& dm);

// Model order keyword -> 1 main, 2 2FI, 3 quadratic / special cubic, 4 full factorial; 0 = auto.
[[nodiscard]] int model_order_from(const std::string& keyword);
[[nodiscard]] std::string model_order_name(int order, bool is_mixture = false);

// Terms of the main / 2FI / quadratic / full model for this design's factors. Mixture factors
// get Scheffe terms; process factors in a mixture design multiply the Scheffe blend terms.
[[nodiscard]] ModelTerms build_terms(const DesignMatrix& dm, int model_order);

// Evaluate model terms on rows of coded values (categorical columns hold the level index).
[[nodiscard]] Eigen::MatrixXd eval_terms(const DesignMatrix& dm, const ModelTerms& mt,
                                         const Eigen::MatrixXd& coded);

// Exact moment matrix E[f(x) f(x)'] for x uniform on the coded region: the cube [-1,1]^k for
// numeric factors, the simplex for mixture components, equal weights for categorical levels.
[[nodiscard]] Eigen::MatrixXd region_moments(const DesignMatrix& dm, const ModelTerms& mt);

// All integer tuples of length q that sum to m (simplex lattice points times m).
[[nodiscard]] std::vector<std::vector<int>> simplex_tuples(int q, int m);

// Grid covering the coded region of numeric or mixture factors: the full factorial grid while it
// has at most max_points points, otherwise random grid points plus centre and axial points.
[[nodiscard]] Eigen::MatrixXd region_grid(int k, int levels, bool is_mixture, int max_points,
                                          uint32_t seed);

// Evaluate design quality metrics (D/G/A-efficiency, VIF, condition number, alias matrix, df).
[[nodiscard]] DesignEvaluation evaluate_design(const DesignMatrix& dm, int model_order);

// Shuffle run order deterministically (keeps std_order tracking original order). With blocks,
// runs are shuffled within each block and the block order is shuffled; blocks stay contiguous.
void randomize_design(DesignMatrix& dm, uint32_t seed);

// Count unique design points (rows) using rounded numeric/text key.
// With within_blocks, equal points in different blocks count as different.
[[nodiscard]] int count_unique_runs(const DesignMatrix& dm, bool within_blocks = false);

// Build standard ProcedureOutput for any generated design.
[[nodiscard]] st::engine::ProcedureOutput build_design_output(
    const std::string& proc_id,
    const std::string& title,
    const DesignMatrix& dm,
    const DesignEvaluation& eval,
    std::vector<st::engine::TableOutput> extra_tables = {},
    std::vector<st::engine::PlotSpec> extra_plots = {},
    std::vector<std::string> extra_warnings = {});

// Upper tail probabilities that also accept infinite statistics (exact fits) and give NaN when
// the statistic or its degrees of freedom do not exist.
[[nodiscard]] double f_upper_tail(double f, double df1, double df2);
[[nodiscard]] double t_two_sided(double t, double df);

// Table cell that is empty when the value is not computable (NaN).
[[nodiscard]] st::engine::CellValue num_cell(double v);

// Small formatting helpers.
[[nodiscard]] std::string fmt_double(double v, int digits = 4);
[[nodiscard]] std::string make_default_factor_name(int index);
[[nodiscard]] std::string upper_copy(std::string s);
[[nodiscard]] std::string lower_copy(std::string s);
// Positional number list: "1,,3" keeps the blank as nullopt. Non-numeric entries are errors.
[[nodiscard]] std::vector<std::optional<double>> parse_positional_list(const std::string& raw,
                                                                       const std::string& what);
[[nodiscard]] std::vector<int> parse_int_list(const std::string& raw, const std::string& what);
[[nodiscard]] std::vector<std::string> parse_str_list(const std::string& raw);

// Shared standard option descriptors for design procedures.
struct CommonOptionSet {
    int default_factors{3};
    double min_factors{2.0};
    double max_factors{23.0};
    int center_points{0};
    bool factors{true};
    bool centers{true};
    bool blocks{true};
    bool bounds{false};
    std::string model_order{"auto"};  // empty = no model_order option
    std::vector<std::string> model_orders{"auto", "main", "2fi", "quadratic"};
};
[[nodiscard]] std::vector<st::engine::OptionSpec> common_design_options(const CommonOptionSet& set);

// Shared standard output pane specs for design procedures.
[[nodiscard]] std::vector<st::engine::OutputPaneSpec> common_design_outputs();

// Shared plot helper: create scatter/ternary geometry plot from DesignMatrix.
[[nodiscard]] st::engine::PlotSpec build_geometry_plot(const DesignMatrix& dm);

// Normal probability plotting positions (Blom approximation).
[[nodiscard]] double blom_z(size_t rank_1based, size_t n);

}  // namespace st::proc::doe
