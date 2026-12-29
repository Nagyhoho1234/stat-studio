#pragma once
// =============================================================================
//  compare_linear_model.hpp — fixed and mixed linear models behind ANOVA and GLM
// =============================================================================

#include "compare_common.hpp"

#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace st::proc::cmp_detail {

struct FactorInfo {
    std::string name;
    std::vector<std::string> levels;
    std::vector<int> obs_level;  // index into levels for each valid obs
};

// Levels of a term's factors that occur together with one combination of the nesting factors.
struct TermGroup {
    std::vector<int> nest_levels;
    std::vector<std::vector<int>> levels;  // per crossed factor, ascending
    int first_col{0};
    int columns{0};
};

// One effect: crossed factors, the factors they are nested in, and covariates multiplied in.
// Each group of nesting levels has its own sum-to-zero columns.
struct TermSpec {
    std::string label;
    std::vector<int> factors;
    std::vector<int> nest;
    std::vector<int> covariates;
    bool random{false};
    std::vector<TermGroup> groups;
    std::map<std::vector<int>, std::size_t> group_of;
    std::vector<int> col_indices;  // indices in full design matrix X

    [[nodiscard]] bool has_factors() const { return !factors.empty(); }
    [[nodiscard]] std::vector<int> all_factors() const {
        std::vector<int> out = factors;
        out.insert(out.end(), nest.begin(), nest.end());
        return out;
    }
};

// With weights, the rows of X and y are multiplied by the square roots of the weights.
struct LinearModelDesign {
    Eigen::MatrixXd X;
    Eigen::VectorXd y;
    std::vector<std::string> param_names;
    std::vector<TermSpec> terms;
    std::vector<FactorInfo> factors;
    std::vector<double> cov_means;
    std::vector<std::vector<double>> cov_cols;
    bool constant{true};
    Eigen::VectorXd sqrt_w;  // empty without weights

    [[nodiscard]] double root_weight(Eigen::Index i) const { return sqrt_w.size() > 0 ? sqrt_w(i) : 1.0; }
};

// Observations and model settings shared by every response.
struct LinearModelInput {
    std::vector<FactorInfo> factors;
    std::vector<std::string> cov_names;
    std::vector<std::vector<double>> cov_cols;
    std::vector<double> weights;  // empty = none
    bool constant{true};
};

struct AnovaTermRow {
    std::string label;
    double ss_type3{kNaN};  // NaN when the hypothesis is not testable
    double ss_type1{0.0};
    double ss{kNaN};        // the sum of squares that is tested (Type III unless Type I was chosen)
    int df{0};
    int nominal_df{0};
    double ms{kNaN};
    double den_ms{kNaN};  // error term of the F-test: the residual unless the model has random factors
    double den_df{0.0};
    FTest test;
};

struct AnovaFitSummary {
    LinearFit fit;
    std::vector<AnovaTermRow> rows;
    int df_error{0};
    int df_total{0};
    double sse{0.0};
    double mse{kNaN};
    double sst{0.0};
    double noise{0.0};
    double r_squared{kNaN};
    double adj_r_squared{kNaN};
    FTest overall;
    bool type1{false};
};

// Error term asked for by the user, per effect.
struct ErrorChoice {
    static constexpr int Automatic = -1, None = -2, Residual = -3;
    int term{Automatic};  // or the index of a term
};

// Expected mean squares of a model with random factors (Hartley's synthesis), error terms and variance components.
struct ErrorTerms {
    std::vector<std::size_t> random;           // indices of the random terms
    std::vector<std::vector<double>> ems;      // per term: coefficient of each random term's variance component
    std::vector<std::string> denominator;      // per term, as a combination of numbered mean squares
    std::vector<int> single;                   // per term: the one term used, ErrorChoice::Residual, or ErrorChoice::None
    std::vector<double> component;             // estimated variance of each random term
};

// Orthonormal bases of the spaces the terms are tested in, as coordinates in Q, an orthonormal basis of the model.
class TermSpaces {
public:
    TermSpaces(const LinearModelDesign& d, const AnovaFitSummary& fit, const st::core::JobContext& job);
    [[nodiscard]] const Eigen::MatrixXd& Q() const { return q_; }
    [[nodiscard]] Eigen::MatrixXd basis(std::size_t term) const;  // rank x df

private:
    const LinearModelDesign& d_;
    const AnovaFitSummary& fit_;
    Eigen::MatrixXd q_, dual_, reduced_;
};

struct LsMean {
    double mean{kNaN};
    double se{kNaN};
};

double interaction_columns(const std::vector<FactorInfo>& factors);
std::vector<TermSpec> standard_terms(const std::vector<FactorInfo>& factors, const std::vector<std::string>& cov_names,
                                     bool include_interactions);
double lay_out_terms(std::vector<TermSpec>& terms, const std::vector<FactorInfo>& factors, std::size_t n, bool constant = true);

// Row of the design matrix for a combination of levels and covariate values. A level of -1 or a combination that is
// not in the data gets zeros, the average of the sum-to-zero coded effects; `complete` then tells it apart.
Eigen::VectorXd design_row(const LinearModelDesign& d, const std::vector<int>& level, const std::vector<double>& cov,
                           bool* complete = nullptr);

LinearModelDesign build_linear_design(const std::vector<double>& y_vec, const LinearModelInput& in,
                                      std::vector<TermSpec> terms, int columns);

std::string trimmed(const std::string& s);
std::vector<std::string> split_outside(const std::string& s, const std::string& separators);
st::core::Result<std::vector<TermSpec>> parse_effects(const std::string& text, const std::vector<FactorInfo>& factors,
                                                      const std::vector<std::string>& cov_names);
// Identifies an effect whatever the order its factors were written in.
std::pair<std::vector<int>, std::vector<int>> term_key(const TermSpec& t);

AnovaFitSummary compute_anova_table(const LinearModelDesign& d, st::core::JobContext& job, bool type1 = false);

st::core::Result<std::vector<FactorInfo>> extract_factors(const st::model::DataBook& databook,
                                                          const std::vector<std::string>& fnames,
                                                          const std::vector<std::size_t>& valid_rows);

ErrorTerms choose_error_terms(const LinearModelDesign& d, AnovaFitSummary& fit, const std::vector<ErrorChoice>& choices,
                              st::core::JobContext& job);

// Coefficients of a term's least squares mean at a level combination; empty when the design does not determine it.
Eigen::VectorXd ls_mean_row(const LinearModelDesign& d, const AnovaFitSummary& fit, const TermSpec& term, const std::vector<int>& level);
LsMean ls_mean(const LinearModelDesign& d, const AnovaFitSummary& fit, std::size_t term, const std::vector<int>& level);
// Observations behind each row of the table of means, in its order
std::vector<std::size_t> ls_means_counts(const LinearModelDesign& d, bool interactions);
st::engine::TableOutput compute_ls_means_table(const LinearModelDesign& d, const AnovaFitSummary& fit, double conf_pct,
                                               bool interactions, st::core::JobContext& job);
void add_error_term_tables(st::engine::ProcedureOutput& out, const st::engine::ProcedureRequest& req, const LinearModelDesign& d,
                           const AnovaFitSummary& fit, const ErrorTerms& e, const std::string& suffix);

// Shared analysis behind ANOVA and GLM.
struct LinearModelConfig {
    std::string id;
    std::string title;
    int default_order{2};
    bool glm{false};  // GLM: effects, random factors, several responses, selection, transformation, diagnostics
};

st::core::Result<st::engine::ProcedureOutput> run_linear_model(const st::model::DataBook& databook,
                                                               const st::engine::ProcedureRequest& req,
                                                               st::core::JobContext& job, const LinearModelConfig& cfg);

void register_compare_glm(st::engine::ProcedureRegistry& registry);

}  // namespace st::proc::cmp_detail
