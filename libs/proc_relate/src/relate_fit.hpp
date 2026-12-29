#pragma once
// =============================================================================
//  relate_fit.hpp — fitters shared by the proc_relate procedures
//
//  Every fitter standardises the predictors internally, removes predictors that are exact
//  linear combinations of earlier ones, and transforms estimates and covariances back, so
//  results do not depend on the units of the data.
// =============================================================================

#include "relate_common.hpp"

#include <functional>

namespace st::proc::relate {

// Design matrix with intercept in standardised, full-rank form.
struct Design {
    Eigen::MatrixXd Z;          // n x r; column 0 is the intercept (if any)
    Eigen::MatrixXd T;          // p x r: beta (original units) = T * beta (standardised)
    std::vector<bool> aliased;  // p entries, entry 0 = intercept (if any)
    std::vector<Eigen::Index> kept;  // original predictor of each non-intercept column of Z
    Eigen::VectorXd center;     // per kept predictor
    Eigen::VectorXd scale;      // per kept predictor
    bool intercept{true};
    int rank{0};

    [[nodiscard]] bool deficient() const;
    // Row of the standardised design for a new observation x (k predictors, original units).
    [[nodiscard]] Eigen::VectorXd transform(const Eigen::VectorXd& x) const;
};

// X has no intercept column. Without intercept the columns are scaled but not centred.
Design make_design(const Eigen::MatrixXd& X, bool intercept = true);

// Names of the aliased terms, and a warning text about them.
std::string aliased_warning(const std::vector<bool>& aliased, const std::vector<std::string>& term_names);

// ---- Least squares ----------------------------------------------------------

struct LmFit {
    st::math::OlsResult ols;    // in original units; aliased terms have beta 0 and NaN SE/t/p
    Design design;
    Eigen::VectorXd beta_z;     // standardised parametrisation, used for predictions
    Eigen::MatrixXd cov_z;
    int rank{0};
    int df_model{0};
    std::vector<bool> aliased;

    struct Prediction {
        double mean{0.0};
        double se_mean{0.0};
        double se_obs{0.0};     // for one new observation with weight 1
    };
    [[nodiscard]] Prediction predict(const Eigen::VectorXd& x) const;
};

// Weights must be positive (drop zero-weight rows first). X has no intercept column.
st::core::Result<LmFit> fit_lm(const Eigen::MatrixXd& X, const Eigen::VectorXd& y,
                               bool intercept = true,
                               const Eigen::VectorXd& weights = Eigen::VectorXd{});

// Replaces the coefficients b of a fit by M b, with their covariances and tests.
void reparametrize(LmFit& fit, const Eigen::MatrixXd& M);

st::engine::TableOutput lm_coeff_table(const LmFit& fit, const std::vector<std::string>& term_names,
                                       double conf_pct = 95.0, const Eigen::VectorXd* vif = nullptr);
st::engine::TableOutput lm_anova_table(const LmFit& fit);
st::engine::TableOutput lm_summary_table(const LmFit& fit);

// ---- Maximum likelihood -------------------------------------------------------

// Negative log-likelihood with gradient and (positive definite near the optimum) Hessian.
// Returns +inf outside the parameter space; g and H may be null.
using Objective = std::function<double(const Eigen::VectorXd& theta, Eigen::VectorXd* g, Eigen::MatrixXd* H)>;

struct NewtonResult {
    Eigen::VectorXd theta;
    Eigen::MatrixXd hessian;    // at theta
    double value{0.0};
    int iterations{0};
    bool converged{false};
};

// Damped Newton iteration. Convergence is judged by the Newton decrement, which does not
// depend on the parametrisation.
NewtonResult newton_minimize(const Objective& f, Eigen::VectorXd theta, int max_iter,
                             const st::core::JobContext& job);

// Hessian by central differences of the analytic gradient.
Eigen::MatrixXd hessian_from_gradient(
    const std::function<Eigen::VectorXd(const Eigen::VectorXd&)>& gradient, const Eigen::VectorXd& theta);

// Inverse of an information matrix. NaN-filled when it is not positive definite.
Eigen::MatrixXd covariance_from_information(const Eigen::MatrixXd& H);

struct GlmFit {
    // One entry per term (intercept first), in original units. Aliased terms: beta 0, NaN SE.
    Eigen::VectorXd beta;
    Eigen::VectorXd se;
    Eigen::VectorXd z;
    Eigen::VectorXd pval;
    Eigen::MatrixXd cov;
    std::vector<bool> aliased;
    int rank{0};                // estimated regression coefficients
    Eigen::VectorXd beta_z;
    Eigen::VectorXd fitted;     // probability or expected count
    double ll{0.0};
    double ll_null{0.0};        // intercept (and offset) only
    double deviance{0.0};
    double null_deviance{0.0};
    double pearson_chi2{0.0};
    double dispersion{0.0};     // Pearson chi-square / df; NaN without residual df
    double alpha{0.0};          // NB2 only
    double se_log_alpha{std::numeric_limits<double>::quiet_NaN()};
    double aic{0.0};
    double bic{0.0};
    int iterations{0};
    bool converged{false};
    bool diverging{false};      // estimates run off to infinity (separation)
};

GlmFit fit_logistic(const Eigen::MatrixXd& X, const Eigen::VectorXd& y, const st::core::JobContext& job);
GlmFit fit_poisson(const Eigen::MatrixXd& X, const Eigen::VectorXd& y, const Eigen::VectorXd& offset,
                   const st::core::JobContext& job);
// NB2 (variance mu + alpha mu^2) with alpha estimated jointly; alpha = 0 when the data show no
// overdispersion, in which case the fit is the Poisson fit passed in.
GlmFit fit_negbin(const Eigen::MatrixXd& X, const Eigen::VectorXd& y, const GlmFit& poisson,
                  const st::core::JobContext& job);

// Standard error (in SDs of the predictor) above which a logit/log coefficient is taken to
// be running off to infinity.
inline constexpr double kDivergedSe = 100.0;

// Fills se, z and pval from beta, cov and aliased.
void fill_wald(GlmFit& fit);

// Warnings that apply to any maximum likelihood fit.
void append_fit_warnings(const GlmFit& fit, const std::vector<std::string>& term_names,
                         std::vector<std::string>& warnings);

// Log probability of a count y (non-negative integer) with mean exp(eta), and derivatives
// with respect to eta and log(alpha). alpha = 0 is the Poisson distribution.
struct CountLogPmf {
    double value{0.0};
    double d_eta{0.0};
    double d_log_alpha{0.0};
    double info_eta{0.0};       // minus the second derivative with respect to eta
};
CountLogPmf count_log_pmf(double y, double eta, double alpha);

double log1p_exp(double x);

// "CONSTANT" followed by the predictor names.
std::vector<std::string> with_constant(const std::vector<std::string>& x_names);

// Value, or an empty cell for an aliased term.
inline st::engine::CellValue cell_unless(bool blank, double v) {
    if (blank) return std::monostate{};
    return v;
}

}  // namespace st::proc::relate
