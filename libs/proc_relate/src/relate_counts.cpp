// =============================================================================
//  relate_counts.cpp — count regression models (POISSONREG, NEGBINREG, ZINB)
// =============================================================================

#include "relate_fit.hpp"

#include <memory>
#include <optional>

namespace st::proc::relate {

using namespace st::engine;
using namespace st::math;

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

const char* kDivergingCounts =
    "Some coefficients run off to infinity because the counts are all zero for part of the predictor range. "
    "Their estimates, standard errors and P-values are not meaningful.";

// Rejects responses that are not counts. Fractional values are an error for the models whose
// likelihood is only defined for integers, and a warning for Poisson regression.
std::optional<st::core::Error> check_counts(const CompleteXY& xy, bool need_integers,
                                            std::vector<std::string>& warnings) {
    size_t fractional = 0;
    size_t first_fractional = 0;
    for (Eigen::Index i = 0; i < xy.y.size(); ++i) {
        const size_t row = xy.rows[static_cast<size_t>(i)] + 1;
        if (xy.y(i) < 0.0) {
            return invalid_argument(xy.y_name + " is negative in row " + std::to_string(row) +
                                    "; a count regression needs non-negative counts.");
        }
        if (xy.y(i) != std::floor(xy.y(i)) && fractional++ == 0) first_fractional = row;
    }
    if (xy.y.sum() <= 0.0) {
        return invalid_argument("All counts in " + xy.y_name + " are zero, so no model can be fitted.");
    }
    if (fractional > 0) {
        const std::string text = xy.y_name + " has " + std::to_string(fractional) +
                                 " values that are not whole numbers (first in row " +
                                 std::to_string(first_fractional) + ")";
        if (need_integers) return invalid_argument(text + "; this model is defined for counts only.");
        warnings.push_back(text + ". The coefficients are quasi-likelihood estimates; the log-likelihood, "
                                  "AIC and BIC do not apply.");
    }
    return std::nullopt;
}

TableOutput count_table(const std::string& key, const std::string& title, const std::string& ratio_name,
                        const std::string& ratio_short, const GlmFit& fit,
                        const std::vector<std::string>& terms, double conf) {
    const double zc = z_crit(conf);
    TableOutput t;
    t.key = key;
    t.title = title;
    t.headers = {"Parameter", "Estimate", "Std. Error", "Wald z", "P-Value", ratio_name,
                 ratio_short + " Lower " + fmt_num(conf, 3) + "%", ratio_short + " Upper " + fmt_num(conf, 3) + "%"};
    for (Eigen::Index j = 0; j < fit.beta.size(); ++j) {
        const bool blank = fit.aliased[static_cast<size_t>(j)];
        const double b = fit.beta(j);
        const double half = zc * fit.se(j);
        t.rows.push_back({terms[static_cast<size_t>(j)], cell_unless(blank, b), cell_unless(blank, fit.se(j)),
                          cell_unless(blank, fit.z(j)), cell_unless(blank, fit.pval(j)),
                          cell_unless(blank, std::exp(b)), cell_unless(blank, std::exp(b - half)),
                          cell_unless(blank, std::exp(b + half))});
    }
    return t;
}

OptionSpec confidence_option() {
    return {"confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.9, true, {}, "CI level"};
}

void store_coefficients(const GlmFit& fit, const std::string& suffix, ProcedureOutput& out) {
    for (Eigen::Index j = 0; j < fit.beta.size(); ++j) {
        if (fit.aliased[static_cast<size_t>(j)]) continue;
        out.scalars["beta_" + suffix + std::to_string(j)] = fit.beta(j);
        out.scalars["se_" + suffix + std::to_string(j)] = fit.se(j);
    }
}

// =============================================================================
// 16. POISSONREG — Poisson Log-Link GLM
// =============================================================================
class PoissonregProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("POISSONREG", "Poisson Regression", "Relate/Count Models/Poisson Regression",
                         "Fits Poisson GLM with log link via IRLS reporting coefficients, incidence rate ratios (IRR), deviance, Pearson chi², and dispersion.",
                         {"poisson", "GLM", "counts", "IRR"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Count Response (Y)", InputKind::NumericColumn, true, "Non-negative counts", ""},
            {"X", "Predictors (X)", InputKind::NumericColumnList, true, "Numeric predictors", ""},
            {"Offset", "Offset / Exposure (ln)", InputKind::NumericColumn, false,
             "Optional log-exposure offset; rows without an offset are not used", ""}
        };
    }
    std::vector<OptionSpec> options() const override { return {confidence_option()}; }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"coefficients", "Coefficients & IRR", OutputKind::Table, true, {}},
            {"summary", "Deviance & Goodness-of-Fit", OutputKind::Table, true, {}}
        };
    }
    std::vector<SaveItemSpec> save_items() const override {
        return {{"fitted", "Predicted Counts", "POIS_MU", "Expected counts"}};
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        auto xy_res = extract_xy(db, req, "Y", req.input_list("X"), 4);
        if (!xy_res) return xy_res.error();
        CompleteXY xy = std::move(xy_res).value();
        ProcedureOutput out;
        Eigen::VectorXd offset = Eigen::VectorXd::Zero(xy.y.size());
        if (const std::string off_name = req.input_str("Offset"); !off_name.empty()) {
            auto oc = get_col(db, off_name, "Offset");
            if (!oc) return oc.error();
            std::vector<Eigen::Index> keep;
            for (size_t i = 0; i < xy.rows.size(); ++i) {
                const double v = oc.value()->as_double(xy.rows[i]);
                if (!st::core::is_finite_data(v)) continue;
                offset(static_cast<Eigen::Index>(keep.size())) = v;
                keep.push_back(static_cast<Eigen::Index>(i));
            }
            const size_t dropped = xy.rows.size() - keep.size();
            if (keep.size() < 4) {
                return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                            "Need at least 4 observations with an offset, found " +
                                                std::to_string(keep.size()));
            }
            if (dropped > 0) {
                xy.X = Eigen::MatrixXd(xy.X(keep, Eigen::placeholders::all));
                xy.y = Eigen::VectorXd(xy.y(keep));
                offset.conservativeResize(static_cast<Eigen::Index>(keep.size()));
                std::vector<size_t> rows;
                for (Eigen::Index i : keep) rows.push_back(xy.rows[static_cast<size_t>(i)]);
                xy.rows = std::move(rows);
                out.warnings.push_back(std::to_string(dropped) + " rows without a value in " + oc.value()->name +
                                       " (offset) were not used.");
            }
        }
        if (auto bad = check_counts(xy, false, out.warnings)) return *bad;
        const double conf = req.option_double("confidence", 95.0);
        const std::vector<std::string> terms = with_constant(xy.x_names);
        const GlmFit fit = fit_poisson(xy.X, xy.y, offset, job);
        if (job.is_cancelled()) return cancelled_error();
        const Eigen::Index n = xy.y.size();

        const double df_res = static_cast<double>(n - fit.rank);
        const double lr = std::max(0.0, fit.null_deviance - fit.deviance);
        const double pseudo_r2 = fit.null_deviance > 0.0 ? 1.0 - fit.deviance / fit.null_deviance : kNaN;
        TableOutput sm;
        sm.key = "summary";
        sm.title = "Analysis of Deviance & Goodness-of-Fit";
        sm.headers = {"Statistic", "Value"};
        sm.rows = {
            {"Observations", static_cast<int64_t>(n)},
            {"Log-Likelihood", fit.ll},
            {"Null Deviance", fit.null_deviance},
            {"Residual Deviance", fit.deviance},
            {"Residual Df", static_cast<int64_t>(n - fit.rank)},
            {"Deviance P-Value", upper_chi2_p(fit.deviance, df_res)},
            {"Likelihood Ratio Chi-Square", lr},
            {"LR P-Value", upper_chi2_p(lr, static_cast<double>(fit.rank - 1))},
            {"Pearson Chi-Square", fit.pearson_chi2},
            {"Dispersion (Pearson/Df)", fit.dispersion},
            {"Deviance Pseudo R² (%)", 100.0 * pseudo_r2},
            {"AIC", fit.aic},
            {"BIC", fit.bic},
            {"Converged", fit.converged && !fit.diverging ? std::string("Yes") : std::string("No")}
        };

        out.procedure_id = "POISSONREG";
        out.title = "Poisson Regression — " + xy.y_name;
        out.scalars["log_likelihood"] = fit.ll;
        out.scalars["deviance"] = fit.deviance;
        out.scalars["null_deviance"] = fit.null_deviance;
        out.scalars["dispersion"] = fit.dispersion;
        out.scalars["pseudo_r2"] = pseudo_r2;
        out.scalars["aic"] = fit.aic;
        out.scalars["bic"] = fit.bic;
        out.scalars["converged"] = fit.converged && !fit.diverging ? 1.0 : 0.0;
        store_coefficients(fit, "", out);
        append_fit_warnings(fit, terms, out.warnings);
        if (fit.diverging) out.warnings.push_back(kDivergingCounts);
        out.tables.push_back(count_table("coefficients", "Poisson Regression Coefficients", "IRR (exp(b))", "IRR", fit,
                                         terms, conf));
        out.tables.push_back(std::move(sm));
        out.saveable_columns.push_back(make_saved_numeric("fitted", "POIS_MU", xy.max_rows, xy.rows, eigen_to_vec(fit.fitted)));
        out.analysis_summary = out.title + ": Deviance Pseudo R² = " + fmt_num(100.0 * pseudo_r2, 3) +
                               "%, Dispersion = " + fmt_num(fit.dispersion, 3);
        job.report_progress(1.0, "Done");
        return out;
    }
};

// =============================================================================
// 17. NEGBINREG — Negative Binomial Regression
// =============================================================================
class NegbinregProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("NEGBINREG", "Negative Binomial Regression", "Relate/Count Models/Negative Binomial",
                         "Fits NB2 negative binomial count regression estimating the coefficients and the overdispersion parameter alpha jointly by maximum likelihood.",
                         {"negative binomial", "overdispersion", "counts", "GLM"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Count Response (Y)", InputKind::NumericColumn, true, "Non-negative counts", ""},
            {"X", "Predictors (X)", InputKind::NumericColumnList, true, "Numeric predictors", ""}
        };
    }
    std::vector<OptionSpec> options() const override { return {confidence_option()}; }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"coefficients", "Coefficients & IRR", OutputKind::Table, true, {}},
            {"summary", "Model Summary & Overdispersion", OutputKind::Table, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        auto xy_res = extract_xy(db, req, "Y", req.input_list("X"), 5);
        if (!xy_res) return xy_res.error();
        const auto& xy = xy_res.value();
        ProcedureOutput out;
        if (auto bad = check_counts(xy, true, out.warnings)) return *bad;
        const Eigen::Index n = xy.y.size();
        const std::vector<std::string> terms = with_constant(xy.x_names);

        const GlmFit pois = fit_poisson(xy.X, xy.y, Eigen::VectorXd::Zero(n), job);
        const GlmFit fit = fit_negbin(xy.X, xy.y, pois, job);
        if (job.is_cancelled()) return cancelled_error();
        const bool boundary = fit.alpha == 0.0;

        const double lr_disp = std::max(0.0, 2.0 * (fit.ll - pois.ll));
        TableOutput sm;
        sm.key = "summary";
        sm.title = "Model Summary & Overdispersion";
        sm.headers = {"Statistic", "Value"};
        sm.rows = {
            {"Observations", static_cast<int64_t>(n)},
            {"Dispersion alpha", fit.alpha},
            {"Std. Error of alpha", cell_unless(boundary, fit.alpha * fit.se_log_alpha)},
            {"Log-Likelihood (NB2)", fit.ll},
            {"Log-Likelihood (Poisson)", pois.ll},
            {"LR Test vs Poisson (2*dLL)", lr_disp},
            // alpha = 0 is on the boundary: the null distribution is half a chi-square with 1 df.
            {"LR P-Value (one-sided)", boundary ? 1.0 : 0.5 * upper_chi2_p(lr_disp, 1.0)},
            {"AIC", fit.aic},
            {"BIC", fit.bic},
            {"Converged", fit.converged && !fit.diverging ? std::string("Yes") : std::string("No")}
        };

        out.procedure_id = "NEGBINREG";
        out.title = "Negative Binomial Regression — " + xy.y_name;
        out.scalars["alpha"] = fit.alpha;
        out.scalars["log_likelihood"] = fit.ll;
        out.scalars["poisson_ll"] = pois.ll;
        out.scalars["aic"] = fit.aic;
        out.scalars["converged"] = fit.converged && !fit.diverging ? 1.0 : 0.0;
        store_coefficients(fit, "", out);
        append_fit_warnings(fit, terms, out.warnings);
        if (fit.diverging) out.warnings.push_back(kDivergingCounts);
        if (boundary) {
            out.warnings.push_back("The counts show no overdispersion: alpha is estimated as 0 and the results are "
                                   "those of Poisson regression.");
        }
        out.tables.push_back(count_table("coefficients", "Negative Binomial Regression Coefficients", "IRR", "IRR",
                                         fit, terms, req.option_double("confidence", 95.0)));
        out.tables.push_back(std::move(sm));
        out.analysis_summary = out.title + ": alpha = " + fmt_num(fit.alpha, 4) +
                               ", LogLik = " + fmt_num(fit.ll, 4);
        job.report_progress(1.0, "Done");
        return out;
    }
};

// =============================================================================
// 18. ZINB — Zero-Inflated Count Regression (logit + negative binomial / Poisson)
// =============================================================================

struct ZeroInflatedFit {
    GlmFit count;           // fitted = mean of the count component
    GlmFit zero;            // fitted = zero-inflation probability
    double alpha{0.0};
    double se_log_alpha{kNaN};
    double ll{0.0};
    int parameters{0};
    int iterations{0};
    bool converged{false};
    Eigen::VectorXd row_ll;
};

// Maximum likelihood for P(0) = pi + (1 - pi) f(0), P(y) = (1 - pi) f(y), with
// logit(pi) = Z c and log(mu) = Z b on the same predictors.
class ZeroInflatedModel {
public:
    ZeroInflatedModel(const Eigen::MatrixXd& X, const Eigen::VectorXd& y, const st::core::JobContext& job)
        : d_(make_design(X)), y_(y), job_(job), n_(y.size()), r_(d_.rank) {}

    [[nodiscard]] ZeroInflatedFit fit_poisson_model(const GlmFit& poisson) const {
        // EM steps from the plain Poisson fit give a good starting point; Newton finishes.
        const double zeros = static_cast<double>((y_.array() == 0.0).count()) / static_cast<double>(n_);
        Eigen::VectorXd theta = Eigen::VectorXd::Zero(2 * r_);
        theta.head(r_) = poisson.beta_z;
        const double pi0 = std::clamp(0.5 * zeros, 0.02, 0.9);
        theta(r_) = std::log(pi0 / (1.0 - pi0));
        em_steps(theta, 25);
        return finish(newton_minimize(objective(false), theta, 200, job_), false);
    }

    [[nodiscard]] ZeroInflatedFit fit_negbin_model(const ZeroInflatedFit& zip, const GlmFit& negbin) const {
        const Objective f = objective(true);
        Eigen::VectorXd from_zip(2 * r_ + 1), from_nb = Eigen::VectorXd::Zero(2 * r_ + 1);
        from_zip << zip.count.beta_z, zip.zero.beta_z, std::log(0.3);
        from_nb.head(r_) = negbin.beta_z;
        from_nb(r_) = -2.0;
        from_nb(2 * r_) = std::log(std::max(negbin.alpha, 1e-2));
        NewtonResult best = newton_minimize(f, from_zip, 200, job_);
        NewtonResult other = newton_minimize(f, from_nb, 200, job_);
        if ((other.converged && !best.converged) ||
            (other.converged == best.converged && other.value < best.value - 1e-7)) {
            best = std::move(other);
        }
        if (!(-best.value > zip.ll + 1e-8)) {  // no overdispersion beyond the extra zeros
            ZeroInflatedFit limit = zip;
            limit.parameters += 1;
            return limit;
        }
        return finish(best, true);
    }

private:
    // Negative log-likelihood; optionally the gradient and the per-row log-likelihood.
    double evaluate(const Eigen::VectorXd& theta, bool negbin, Eigen::VectorXd* g, Eigen::VectorXd* row_ll) const {
        const double alpha = negbin ? std::exp(theta(2 * r_)) : 0.0;
        if (!std::isfinite(alpha) || (negbin && alpha <= 0.0)) return std::numeric_limits<double>::infinity();
        const Eigen::VectorXd eta = d_.Z * theta.head(r_);
        const Eigen::VectorXd zeta = d_.Z * theta.segment(r_, r_);
        Eigen::VectorXd s_count(n_), s_zero(n_);
        double ll = 0.0;
        double d_alpha = 0.0;
        for (Eigen::Index i = 0; i < n_; ++i) {
            const CountLogPmf c = count_log_pmf(y_(i), eta(i), alpha);
            const double log_pi = -log1p_exp(-zeta(i));
            const double log_count = -log1p_exp(zeta(i)) + c.value;
            double li = log_count;
            double from_count = 1.0;  // posterior probability of the count component
            if (y_(i) == 0.0) {
                const double top = std::max(log_pi, log_count);
                li = top + std::log(std::exp(log_pi - top) + std::exp(log_count - top));
                from_count = std::exp(log_count - li);
            }
            ll += li;
            if (row_ll) (*row_ll)(i) = li;
            s_count(i) = from_count * c.d_eta;
            s_zero(i) = (1.0 - from_count) - sigmoid(zeta(i));
            d_alpha += from_count * c.d_log_alpha;
        }
        if (g) {
            g->resize(theta.size());
            g->head(r_) = -(d_.Z.transpose() * s_count);
            g->segment(r_, r_) = -(d_.Z.transpose() * s_zero);
            if (negbin) (*g)(2 * r_) = -d_alpha;
        }
        return -ll;
    }

    Objective objective(bool negbin) const {
        return [this, negbin](const Eigen::VectorXd& theta, Eigen::VectorXd* g, Eigen::MatrixXd* H) {
            const double nll = evaluate(theta, negbin, g, nullptr);
            if (H) {
                *H = hessian_from_gradient([&](const Eigen::VectorXd& t) {
                    Eigen::VectorXd grad;
                    evaluate(t, negbin, &grad, nullptr);
                    return grad;
                }, theta);
            }
            return nll;
        };
    }

    void em_steps(Eigen::VectorXd& theta, int steps) const {
        for (int step = 0; step < steps && !job_.is_cancelled(); ++step) {
            const Eigen::VectorXd eta = d_.Z * theta.head(r_);
            const Eigen::VectorXd zeta = d_.Z * theta.tail(r_);
            Eigen::VectorXd extra = Eigen::VectorXd::Zero(n_);  // P(zero is an extra zero)
            for (Eigen::Index i = 0; i < n_; ++i) {
                if (y_(i) == 0.0) extra(i) = sigmoid(zeta(i) + std::exp(eta(i)));
            }
            const auto count_part = [&](const Eigen::VectorXd& b, Eigen::VectorXd* g, Eigen::MatrixXd* H) {
                const Eigen::VectorXd e = d_.Z * b;
                const Eigen::VectorXd w = (1.0 - extra.array()).matrix();
                const Eigen::VectorXd mu = e.array().exp().matrix();
                if (g) {
                    *g = d_.Z.transpose() * w.cwiseProduct(mu - y_);
                    *H = d_.Z.transpose() * w.cwiseProduct(mu).asDiagonal() * d_.Z;
                }
                return w.dot(mu - y_.cwiseProduct(e));
            };
            const auto zero_part = [&](const Eigen::VectorXd& c, Eigen::VectorXd* g, Eigen::MatrixXd* H) {
                const Eigen::VectorXd e = d_.Z * c;
                double nll = 0.0;
                Eigen::VectorXd pi(n_), w(n_);
                for (Eigen::Index i = 0; i < n_; ++i) {
                    nll += log1p_exp(e(i)) - extra(i) * e(i);
                    pi(i) = sigmoid(e(i));
                    w(i) = pi(i) * (1.0 - pi(i));
                }
                if (g) {
                    *g = d_.Z.transpose() * (pi - extra);
                    *H = d_.Z.transpose() * w.asDiagonal() * d_.Z;
                }
                return nll;
            };
            const Eigen::VectorXd b = newton_minimize(count_part, theta.head(r_), 2, job_).theta;
            const Eigen::VectorXd c = newton_minimize(zero_part, theta.tail(r_), 2, job_).theta;
            theta << b, c;
        }
    }

    ZeroInflatedFit finish(const NewtonResult& opt, bool negbin) const {
        ZeroInflatedFit fit;
        fit.converged = opt.converged;
        fit.iterations = opt.iterations;
        fit.ll = -opt.value;
        fit.parameters = static_cast<int>(opt.theta.size());
        fit.row_ll.resize(n_);
        evaluate(opt.theta, negbin, nullptr, &fit.row_ll);
        // Observed information of all parameters together, so the uncertainty about which zeros
        // are extra zeros is included in every standard error.
        const Eigen::MatrixXd cov = covariance_from_information(opt.hessian);
        const auto part = [&](Eigen::Index at) {
            GlmFit g;
            g.beta_z = opt.theta.segment(at, r_);
            const Eigen::MatrixXd c = cov.block(at, at, r_, r_);
            g.beta = d_.T * g.beta_z;
            g.cov = d_.T * c * d_.T.transpose();
            g.aliased = d_.aliased;
            g.rank = d_.rank;
            g.converged = opt.converged;
            for (Eigen::Index j = 0; j < r_; ++j) {
                if (!(c(j, j) < kDivergedSe * kDivergedSe)) g.diverging = true;
            }
            fill_wald(g);
            return g;
        };
        fit.count = part(0);
        fit.zero = part(r_);
        fit.count.fitted = (d_.Z * fit.count.beta_z).array().exp().matrix();
        fit.zero.fitted = (d_.Z * fit.zero.beta_z).unaryExpr([](double e) { return sigmoid(e); });
        if (negbin) {
            fit.alpha = std::exp(opt.theta(2 * r_));
            fit.se_log_alpha = std::sqrt(cov(2 * r_, 2 * r_));
        }
        return fit;
    }

    Design d_;
    Eigen::VectorXd y_;
    const st::core::JobContext& job_;
    Eigen::Index n_;
    Eigen::Index r_;
};

ZeroInflatedFit fit_zero_inflated(const Eigen::MatrixXd& X, const Eigen::VectorXd& y, bool negbin,
                                  const GlmFit& poisson, const GlmFit& plain, const st::core::JobContext& job) {
    const ZeroInflatedModel model(X, y, job);
    ZeroInflatedFit zip = model.fit_poisson_model(poisson);
    return negbin ? model.fit_negbin_model(zip, plain) : zip;
}

class ZinbProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("ZINB", "Zero-Inflated Count Regression", "Relate/Count Models/Zero-Inflated Regression",
                         "Fits zero-inflated negative binomial (ZINB) or Poisson (ZIP) regression with a logit zero-inflation component by maximum likelihood, with Vuong tests against the plain count model.",
                         {"ZINB", "ZIP", "zero-inflated", "EM", "counts", "overdispersion"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Count Response (Y)", InputKind::NumericColumn, true, "Zero-inflated counts", ""},
            {"X", "Predictors (X)", InputKind::NumericColumnList, true, "Numeric predictors", ""}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"distribution", "Count Distribution", OptionKind::Enum, "NegativeBinomial", 0.0, 0.0, false,
             {"NegativeBinomial", "Poisson"}, "Count component distribution (NB2 or Poisson)"},
            confidence_option()
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"count_model", "Count Component (Log Link)", OutputKind::Table, true, {}},
            {"zero_model", "Zero-Inflation Component (Logit)", OutputKind::Table, true, {}},
            {"vuong", "Comparison to Model without Zero Inflation", OutputKind::Table, true, {}},
            {"summary", "Model Summary", OutputKind::Table, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        auto xy_res = extract_xy(db, req, "Y", req.input_list("X"), 6);
        if (!xy_res) return xy_res.error();
        const auto& xy = xy_res.value();
        ProcedureOutput out;
        if (auto bad = check_counts(xy, true, out.warnings)) return *bad;
        const Eigen::VectorXd& y = xy.y;
        const Eigen::Index n = y.size();
        const Eigen::Index n_zero = (y.array() == 0.0).count();
        if (n_zero == 0) {
            return invalid_argument(xy.y_name + " has no zeros, so a zero-inflated model cannot be estimated. "
                                                "Use Poisson or negative binomial regression.");
        }
        const std::string dist = to_lower_str(req.option_str("distribution", "NegativeBinomial"));
        const bool is_poisson = dist == "poisson" || dist == "zip";
        if (!is_poisson && dist != "negativebinomial" && dist != "zinb") {
            return invalid_argument("ZINB: unknown distribution \"" + dist + "\" (NegativeBinomial or Poisson).");
        }
        const double zfrac = static_cast<double>(n_zero) / static_cast<double>(n);
        const double nd = static_cast<double>(n);
        const Eigen::VectorXd no_offset = Eigen::VectorXd::Zero(n);
        const std::vector<std::string> terms = with_constant(xy.x_names);

        const GlmFit pois = fit_poisson(xy.X, y, no_offset, job);
        const GlmFit plain = is_poisson ? pois : fit_negbin(xy.X, y, pois, job);
        const ZeroInflatedFit fit = fit_zero_inflated(xy.X, y, !is_poisson, pois, plain, job);

        // Model with constants only, for the overall test.
        const Eigen::MatrixXd none(n, 0);
        const GlmFit pois0 = fit_poisson(none, y, no_offset, job);
        const GlmFit plain0 = is_poisson ? pois0 : fit_negbin(none, y, pois0, job);
        const ZeroInflatedFit null_fit = fit_zero_inflated(none, y, !is_poisson, pois0, plain0, job);
        if (job.is_cancelled()) return cancelled_error();

        const double ll = fit.ll;
        const double k_params = static_cast<double>(fit.parameters);
        const double aic = 2.0 * k_params - 2.0 * ll;
        const double bic = k_params * std::log(nd) - 2.0 * ll;
        const double mean_zero_prob = fit.zero.fitted.mean();
        const double lr = std::max(0.0, 2.0 * (ll - null_fit.ll));
        const double lr_df = static_cast<double>(2 * (fit.count.rank - 1));

        // Vuong's test of non-nested models; positive favours the zero-inflated model.
        const std::string plain_name = is_poisson ? "Poisson" : "negative binomial";
        Eigen::VectorXd diff(n);
        for (Eigen::Index i = 0; i < n; ++i) {
            diff(i) = fit.row_ll(i) - count_log_pmf(y(i), std::log(plain.fitted(i)), plain.alpha).value;
        }
        const double sd = std::sqrt((diff.array() - diff.mean()).square().sum() / (nd - 1.0));
        const double extra = static_cast<double>(fit.zero.rank);  // additional parameters
        TableOutput vt;
        vt.key = "vuong";
        vt.title = "Vuong Test vs. " + plain_name + " Regression without Zero Inflation";
        vt.headers = {"Correction", "Vuong z", "Favoured Model", "P-Value (one-sided)"};
        const struct { const char* label; const char* key; double penalty; } corrections[] = {
            {"Raw", "vuong_stat", 0.0},
            {"AIC-corrected", "vuong_aic", extra},
            {"BIC-corrected", "vuong_bic", 0.5 * extra * std::log(nd)}};
        for (const auto& c : corrections) {
            const double v = sd > 1e-12 ? (diff.sum() - c.penalty) / (std::sqrt(nd) * sd) : kNaN;
            if (std::isfinite(v)) {
                vt.rows.push_back({c.label, v, v > 0.0 ? "zero-inflated" : plain_name,
                                   0.5 * two_sided_z_p(v)});
                out.scalars[c.key] = v;
            } else {
                vt.rows.push_back({c.label, std::monostate{}, "not computable", std::monostate{}});
            }
        }

        const double conf = req.option_double("confidence", 95.0);
        TableOutput ct = count_table("count_model",
                                     is_poisson ? "Count Model Component — Poisson (Log Link)"
                                                : "Count Model Component — Negative Binomial (Log Link)",
                                     "IRR", "IRR", fit.count, terms, conf);
        const bool boundary = !is_poisson && fit.alpha == 0.0;
        if (!is_poisson) {
            ct.rows.push_back({"Dispersion (alpha)", fit.alpha, cell_unless(boundary, fit.alpha * fit.se_log_alpha),
                               std::monostate{}, std::monostate{}, std::monostate{}, std::monostate{}, std::monostate{}});
        }
        TableOutput zt = count_table("zero_model", "Zero-Inflation Component (Logit Link)", "Odds Ratio", "OR",
                                     fit.zero, terms, conf);

        TableOutput sm;
        sm.key = "summary";
        sm.title = "Zero-Inflated Model Summary";
        sm.headers = {"Statistic", "Value"};
        sm.rows = {
            {"Distribution", is_poisson ? std::string("Poisson (ZIP)") : std::string("Negative Binomial (ZINB)")},
            {"Observations", static_cast<int64_t>(n)},
            {"Observed Zero Count", static_cast<int64_t>(n_zero)},
            {"Observed Zero Fraction (%)", 100.0 * zfrac},
            {"Mean Predicted Zero-Inflation Prob (%)", 100.0 * mean_zero_prob},
            {"Parameters (k)", static_cast<int64_t>(fit.parameters)},
            {"Iterations", static_cast<int64_t>(fit.iterations)},
            {"Converged", fit.converged ? std::string("Yes") : std::string("No")},
            {is_poisson ? "Log-Likelihood (ZIP)" : "Log-Likelihood (ZINB)", ll},
            {"Log-Likelihood (constants only)", null_fit.ll},
            {"Likelihood Ratio Chi-Square", lr},
            {"LR P-Value", upper_chi2_p(lr, lr_df)},
            {is_poisson ? "Log-Likelihood (plain Poisson)" : "Log-Likelihood (plain NB2)", plain.ll},
            {"AIC", aic},
            {"BIC", bic}
        };
        if (!is_poisson) sm.rows.push_back({"Dispersion (alpha)", fit.alpha});

        out.procedure_id = "ZINB";
        out.title = (is_poisson ? "Zero-Inflated Poisson Regression — " : "Zero-Inflated Negative Binomial Regression — ") + xy.y_name;
        out.scalars["alpha"] = fit.alpha;
        out.scalars["log_likelihood"] = ll;
        out.scalars["zero_fraction"] = zfrac;
        out.scalars["mean_zero_prob"] = mean_zero_prob;
        out.scalars["aic"] = aic;
        out.scalars["bic"] = bic;
        out.scalars["converged"] = fit.converged ? 1.0 : 0.0;
        if (!is_poisson) out.scalars["nb2_log_likelihood"] = plain.ll;
        store_coefficients(fit.count, "count_", out);
        store_coefficients(fit.zero, "zero_", out);
        append_fit_warnings(fit.count, terms, out.warnings);
        if (fit.count.diverging) out.warnings.push_back(kDivergingCounts);
        if (fit.zero.diverging) {
            out.warnings.push_back("The zero-inflation coefficients run off to infinity: the data do not support a "
                                   "separate source of zeros, or a predictor identifies it exactly. Their estimates, "
                                   "standard errors and P-values are not meaningful.");
        }
        if (boundary) {
            out.warnings.push_back("No overdispersion beyond the extra zeros: alpha is estimated as 0 and the results "
                                   "are those of the zero-inflated Poisson model.");
        }
        out.tables.push_back(std::move(ct));
        out.tables.push_back(std::move(zt));
        out.tables.push_back(std::move(vt));
        out.tables.push_back(std::move(sm));
        out.analysis_summary = out.title + ": LogLik = " + fmt_num(ll, 4) +
                               (is_poisson ? "" : ", alpha = " + fmt_num(fit.alpha, 4)) +
                               ", Mean Zero Prob = " + fmt_num(100.0 * mean_zero_prob, 2) + "%";
        job.report_progress(1.0, "Done");
        return out;
    }
};

}  // namespace

void register_count_procedures(ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<PoissonregProcedure>());
    registry.register_procedure(std::make_shared<NegbinregProcedure>());
    registry.register_procedure(std::make_shared<ZinbProcedure>());
}

}  // namespace st::proc::relate
