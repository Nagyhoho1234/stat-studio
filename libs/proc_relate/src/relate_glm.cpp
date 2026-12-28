// =============================================================================
//  relate_glm.cpp — 7 Generalized Linear, Count & Dose-Response procedures
//  (LOGISTIC, MULTILOGISTIC, ORDINALREG, POISSONREG, NEGBINREG, ZINB, PROBIT)
// =============================================================================

#include "relate_common.hpp"

#include <memory>

namespace st::proc::relate {

using namespace st::engine;
using namespace st::math;

namespace {

// Helper: fit binary logistic regression via IRLS / Newton-Raphson
struct LogisticFit {
    Eigen::VectorXd beta;
    Eigen::VectorXd se;
    Eigen::VectorXd z;
    Eigen::VectorXd pval;
    Eigen::VectorXd prob;
    Eigen::MatrixXd cov;
    double ll{0.0};
    double ll_null{0.0};
    double deviance{0.0};
    double null_deviance{0.0};
    double mcfadden_r2{0.0};
    double aic{0.0};
    double bic{0.0};
    int iterations{0};
    bool converged{false};
};

LogisticFit fit_binary_logistic(const Eigen::MatrixXd& X, const Eigen::VectorXd& y,
                                double ridge = 1e-8, int max_iter = 50) {
    const Eigen::Index n = X.rows();
    const Eigen::Index p = X.cols();
    LogisticFit fit;
    fit.beta = Eigen::VectorXd::Zero(p);
    fit.prob = Eigen::VectorXd::Constant(n, 0.5);

    const double ybar = std::clamp(y.mean(), 1e-6, 1.0 - 1e-6);
    fit.ll_null = 0.0;
    for (Eigen::Index i = 0; i < n; ++i) {
        fit.ll_null += y(i) * safe_log(ybar) + (1.0 - y(i)) * safe_log(1.0 - ybar);
    }
    fit.null_deviance = -2.0 * fit.ll_null;
    fit.beta(0) = std::log(ybar / (1.0 - ybar));

    for (int iter = 0; iter < max_iter; ++iter) {
        Eigen::VectorXd eta = X * fit.beta;
        Eigen::VectorXd mu(n);
        Eigen::VectorXd w(n);
        for (Eigen::Index i = 0; i < n; ++i) {
            mu(i) = std::clamp(sigmoid(eta(i)), 1e-9, 1.0 - 1e-9);
            w(i) = mu(i) * (1.0 - mu(i));
        }
        Eigen::VectorXd grad = X.transpose() * (y - mu);
        Eigen::MatrixXd H = X.transpose() * (w.asDiagonal() * X);
        H.diagonal().array() += ridge;
        Eigen::VectorXd step = H.ldlt().solve(grad);
        if (!step.allFinite()) break;
        fit.beta += step;
        fit.iterations = iter + 1;
        if (step.lpNorm<Eigen::Infinity>() < 1e-8) {
            fit.converged = true;
            break;
        }
    }

    Eigen::VectorXd eta = X * fit.beta;
    Eigen::VectorXd w(n);
    fit.ll = 0.0;
    for (Eigen::Index i = 0; i < n; ++i) {
        const double pr = std::clamp(sigmoid(eta(i)), 1e-12, 1.0 - 1e-12);
        fit.prob(i) = pr;
        w(i) = pr * (1.0 - pr);
        fit.ll += y(i) * safe_log(pr) + (1.0 - y(i)) * safe_log(1.0 - pr);
    }
    fit.deviance = -2.0 * fit.ll;
    fit.mcfadden_r2 = (std::abs(fit.ll_null) > 1e-12) ? std::clamp(1.0 - fit.ll / fit.ll_null, 0.0, 1.0) : 0.0;
    fit.aic = 2.0 * static_cast<double>(p) - 2.0 * fit.ll;
    fit.bic = static_cast<double>(p) * safe_log(static_cast<double>(n)) - 2.0 * fit.ll;

    Eigen::MatrixXd H = X.transpose() * (w.asDiagonal() * X);
    H.diagonal().array() += ridge;
    fit.cov = pseudoinverse(H, 1e-12);
    fit.se = fit.cov.diagonal().cwiseMax(0.0).cwiseSqrt();
    fit.z = Eigen::VectorXd::Zero(p);
    fit.pval = Eigen::VectorXd::Ones(p);
    for (Eigen::Index j = 0; j < p; ++j) {
        if (fit.se(j) > 1e-15) {
            fit.z(j) = fit.beta(j) / fit.se(j);
            fit.pval(j) = two_sided_z_p(fit.z(j));
        }
    }
    return fit;
}

// Helper: fit Poisson log-link GLM via IRLS
struct PoissonFit {
    Eigen::VectorXd beta;
    Eigen::VectorXd se;
    Eigen::VectorXd z;
    Eigen::VectorXd pval;
    Eigen::VectorXd mu;
    double ll{0.0};
    double ll_null{0.0};
    double deviance{0.0};
    double null_deviance{0.0};
    double pearson_chi2{0.0};
    double dispersion{1.0};
    double aic{0.0};
    double bic{0.0};
    int iterations{0};
    bool converged{false};
};

PoissonFit fit_poisson_irls(const Eigen::MatrixXd& X, const Eigen::VectorXd& y,
                            const Eigen::VectorXd& offset, int max_iter = 50) {
    const Eigen::Index n = X.rows();
    const Eigen::Index p = X.cols();
    PoissonFit fit;
    fit.beta = Eigen::VectorXd::Zero(p);
    const double ymean = std::max(y.mean(), 1e-4);
    fit.beta(0) = std::log(ymean);
    fit.ll_null = 0.0;
    for (Eigen::Index i = 0; i < n; ++i) {
        fit.ll_null += y(i) * safe_log(ymean) - ymean - lgamma_safe(y(i) + 1.0);
    }

    for (int iter = 0; iter < max_iter; ++iter) {
        Eigen::VectorXd eta = (X * fit.beta + offset).cwiseMax(-20.0).cwiseMin(20.0).matrix();
        Eigen::VectorXd mu = eta.array().exp().matrix();
        Eigen::VectorXd grad = X.transpose() * (y - mu);
        Eigen::MatrixXd H = X.transpose() * (mu.asDiagonal() * X);
        H.diagonal().array() += 1e-8;
        Eigen::VectorXd step = H.ldlt().solve(grad);
        if (!step.allFinite()) break;
        fit.beta += step;
        fit.iterations = iter + 1;
        if (step.lpNorm<Eigen::Infinity>() < 1e-8) {
            fit.converged = true;
            break;
        }
    }

    Eigen::VectorXd eta = (X * fit.beta + offset).cwiseMax(-20.0).cwiseMin(20.0).matrix();
    fit.mu = eta.array().exp().matrix();
    fit.ll = 0.0;
    fit.deviance = 0.0;
    fit.null_deviance = 0.0;
    fit.pearson_chi2 = 0.0;
    for (Eigen::Index i = 0; i < n; ++i) {
        const double yi = y(i);
        const double mui = std::max(fit.mu(i), 1e-12);
        fit.ll += yi * safe_log(mui) - mui - lgamma_safe(yi + 1.0);
        if (yi > 0.0) {
            fit.deviance += 2.0 * (yi * safe_log(yi / mui) - (yi - mui));
            fit.null_deviance += 2.0 * (yi * safe_log(yi / ymean) - (yi - ymean));
        } else {
            fit.deviance += 2.0 * mui;
            fit.null_deviance += 2.0 * ymean;
        }
        fit.pearson_chi2 += (yi - mui) * (yi - mui) / mui;
    }
    const double df = std::max(1.0, static_cast<double>(n - p));
    fit.dispersion = fit.pearson_chi2 / df;
    fit.aic = 2.0 * static_cast<double>(p) - 2.0 * fit.ll;
    fit.bic = static_cast<double>(p) * safe_log(static_cast<double>(n)) - 2.0 * fit.ll;

    Eigen::MatrixXd H = X.transpose() * (fit.mu.asDiagonal() * X);
    H.diagonal().array() += 1e-8;
    Eigen::MatrixXd cov = pseudoinverse(H, 1e-12);
    fit.se = cov.diagonal().cwiseMax(0.0).cwiseSqrt();
    fit.z = Eigen::VectorXd::Zero(p);
    fit.pval = Eigen::VectorXd::Ones(p);
    for (Eigen::Index j = 0; j < p; ++j) {
        if (fit.se(j) > 1e-15) {
            fit.z(j) = fit.beta(j) / fit.se(j);
            fit.pval(j) = two_sided_z_p(fit.z(j));
        }
    }
    return fit;
}

// =============================================================================
// 13. LOGISTIC — Binary Logistic Regression
// =============================================================================
class LogisticProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("LOGISTIC", "Logistic Regression", "Relate/Classification Models/Logistic Regression",
                         "Fits binary logistic regression via Newton-Raphson/IRLS with odds ratios, Wald tests, deviance, McFadden R², ROC curve, AUC, and confusion matrix.",
                         {"logistic", "binary", "classification", "ROC", "AUC", "odds ratio"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Binary Response (Y)", InputKind::AnyColumn, true, "Two-level response", ""},
            {"X", "Predictors (X)", InputKind::NumericColumnList, true, "Numeric predictors", ""}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"cutoff", "Classification Cutoff", OptionKind::Double, 0.5, 0.01, 0.99, true, {}, "Probability threshold"},
            {"confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.9, true, {}, "CI level"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"coefficients", "Estimated Parameters & Odds Ratios", OutputKind::Table, true, {}},
            {"summary", "Analysis of Deviance & Fit", OutputKind::Table, true, {}},
            {"classification", "Classification Table", OutputKind::Table, true, {}},
            {"roc_plot", "ROC Curve", OutputKind::Plot, true, {}}
        };
    }
    std::vector<SaveItemSpec> save_items() const override {
        return {
            {"probability", "Predicted Probability", "LOGIT_PROB", "P(Y=1)"},
            {"predicted_class", "Predicted Class", "LOGIT_CLASS", "Predicted label"}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        auto cxy_res = extract_class_xy(db, req, "Y", req.input_list("X"), 5, true);
        if (!cxy_res) return cxy_res.error();
        const auto& cxy = cxy_res.value();
        if (cxy.classes.size() != 2) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "LOGISTIC requires a binary response with exactly 2 unique values, found " +
                                            std::to_string(cxy.classes.size()));
        }
        const double cutoff = std::clamp(req.option_double("cutoff", 0.5), 0.01, 0.99);
        const double conf = req.option_double("confidence", 95.0);
        const double zc = z_crit(conf);
        const Eigen::Index n = cxy.X.rows();
        Eigen::VectorXd y(n);
        for (Eigen::Index i = 0; i < n; ++i) y(i) = static_cast<double>(cxy.y_idx[static_cast<size_t>(i)]);

        Eigen::MatrixXd Xi = add_intercept(cxy.X);
        LogisticFit fit = fit_binary_logistic(Xi, y);

        TableOutput ct;
        ct.key = "coefficients";
        ct.title = "Estimated Parameters (Event = " + cxy.classes[1] + ")";
        ct.headers = {"Parameter", "Estimate", "Std. Error", "Wald z", "P-Value", "Odds Ratio",
                      "OR Lower " + fmt_num(conf, 3) + "%", "OR Upper " + fmt_num(conf, 3) + "%"};
        for (Eigen::Index j = 0; j < Xi.cols(); ++j) {
            const std::string name = (j == 0) ? "CONSTANT" : cxy.x_names[static_cast<size_t>(j - 1)];
            const double b = fit.beta(j);
            const double se = fit.se(j);
            const double or_v = (j == 0) ? std::numeric_limits<double>::quiet_NaN() : std::exp(std::clamp(b, -40.0, 40.0));
            const double or_lo = (j == 0) ? std::numeric_limits<double>::quiet_NaN() : std::exp(std::clamp(b - zc * se, -40.0, 40.0));
            const double or_hi = (j == 0) ? std::numeric_limits<double>::quiet_NaN() : std::exp(std::clamp(b + zc * se, -40.0, 40.0));
            ct.rows.push_back({name, b, se, fit.z(j), fit.pval(j), or_v, or_lo, or_hi});
        }

        const double lr_chi2 = std::max(0.0, fit.null_deviance - fit.deviance);
        const double df_model = static_cast<double>(cxy.X.cols());
        const double lr_p = upper_chi2_p(lr_chi2, df_model);

        std::vector<int> y_pred(static_cast<size_t>(n), 0);
        std::vector<std::string> pred_labels(static_cast<size_t>(n));
        for (Eigen::Index i = 0; i < n; ++i) {
            y_pred[static_cast<size_t>(i)] = (fit.prob(i) >= cutoff) ? 1 : 0;
            pred_labels[static_cast<size_t>(i)] = cxy.classes[static_cast<size_t>(y_pred[static_cast<size_t>(i)])];
        }
        double acc = 0.0;
        TableOutput cm = make_confusion_table("classification", "Classification Table (cutoff = " + fmt_num(cutoff, 2) + ")",
                                              cxy.classes, cxy.y_idx, y_pred, acc);
        RocResult roc = compute_roc(cxy.y_idx, eigen_to_vec(fit.prob));

        TableOutput sm;
        sm.key = "summary";
        sm.title = "Analysis of Deviance & Goodness-of-Fit";
        sm.headers = {"Statistic", "Value"};
        sm.rows = {
            {"Observations", static_cast<int64_t>(n)},
            {"Log-Likelihood", fit.ll},
            {"Null Deviance", fit.null_deviance},
            {"Residual Deviance", fit.deviance},
            {"Likelihood Ratio Chi-Square", lr_chi2},
            {"LR P-Value", lr_p},
            {"McFadden's Pseudo R² (%)", 100.0 * fit.mcfadden_r2},
            {"AIC", fit.aic},
            {"BIC", fit.bic},
            {"AUC (ROC)", roc.auc},
            {"Classification Accuracy (%)", 100.0 * acc},
            {"Converged", fit.converged ? std::string("Yes") : std::string("No")}
        };

        PlotSpec rp;
        rp.key = "roc_plot";
        rp.title = "ROC Curve (AUC = " + fmt_num(roc.auc, 4) + ")";
        rp.kind = PlotKind::Line;
        rp.x_label = "False Positive Rate (1 - Specificity)";
        rp.y_label = "True Positive Rate (Sensitivity)";
        PlotSeries rs;
        rs.name = "Logistic Model";
        rs.kind = PlotKind::Line;
        rs.x = roc.fpr;
        rs.y = roc.tpr;
        rs.show_line = true;
        rs.show_markers = false;
        PlotSeries diag;
        diag.name = "Random (AUC = 0.5)";
        diag.kind = PlotKind::Line;
        diag.x = {0.0, 1.0};
        diag.y = {0.0, 1.0};
        diag.show_line = true;
        diag.show_markers = false;
        diag.line_style = "dash";
        rp.series.push_back(std::move(rs));
        rp.series.push_back(std::move(diag));

        ProcedureOutput out;
        out.procedure_id = "LOGISTIC";
        out.title = "Logistic Regression — " + cxy.y_name;
        out.scalars["log_likelihood"] = fit.ll;
        out.scalars["deviance"] = fit.deviance;
        out.scalars["mcfadden_r2"] = fit.mcfadden_r2;
        out.scalars["auc"] = roc.auc;
        out.scalars["accuracy"] = acc;
        out.scalars["aic"] = fit.aic;
        out.scalars["bic"] = fit.bic;
        for (Eigen::Index j = 0; j < Xi.cols(); ++j) out.scalars["beta_" + std::to_string(j)] = fit.beta(j);
        out.tables.push_back(std::move(ct));
        out.tables.push_back(std::move(sm));
        out.tables.push_back(std::move(cm));
        out.plots.push_back(std::move(rp));
        out.saveable_columns.push_back(make_saved_numeric("probability", "LOGIT_PROB", cxy.max_rows, cxy.rows, eigen_to_vec(fit.prob)));
        out.saveable_columns.push_back(make_saved_text("predicted_class", "LOGIT_CLASS", cxy.max_rows, cxy.rows, pred_labels));
        out.analysis_summary = out.title + ": McFadden R² = " + fmt_num(100.0 * fit.mcfadden_r2, 4) +
                               "%, AUC = " + fmt_num(roc.auc, 4) + ", Acc = " + fmt_num(100.0 * acc, 3) + "%";
        job.report_progress(1.0, "Done");
        return out;
    }
};

// =============================================================================
// 14. MULTILOGISTIC — Multinomial Logistic Regression
// =============================================================================
class MultilogisticProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("MULTILOGISTIC", "Multinomial Logistic Regression", "Relate/Classification Models/Multinomial Logistic",
                         "Fits softmax multinomial logistic regression across K >= 2 classes with L2-stabilized gradient ascent / Adam, class coefficients, probabilities, and confusion matrix.",
                         {"multinomial", "logistic", "softmax", "classification"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Categorical Response (Y)", InputKind::AnyColumn, true, "Class label", ""},
            {"X", "Predictors (X)", InputKind::NumericColumnList, true, "Numeric predictors", ""}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"l2_reg", "L2 Regularization", OptionKind::Double, 1e-4, 0.0, 100.0, true, {}, "Small ridge penalty"},
            {"max_iter", "Max Iterations", OptionKind::Int, 400, 20, 5000, true, {}, "Optimizer iterations"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"coefficients", "Class Coefficients (vs. Reference)", OutputKind::Table, true, {}},
            {"classification", "Confusion Matrix", OutputKind::Table, true, {}},
            {"summary", "Model Summary", OutputKind::Table, true, {}}
        };
    }
    std::vector<SaveItemSpec> save_items() const override {
        return {{"predicted_class", "Predicted Class", "MLOGIT_CLASS", "Predicted class"}};
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        auto cxy_res = extract_class_xy(db, req, "Y", req.input_list("X"), 6);
        if (!cxy_res) return cxy_res.error();
        const auto& cxy = cxy_res.value();
        const Eigen::Index C = static_cast<Eigen::Index>(cxy.classes.size());
        if (C < 2) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "MULTILOGISTIC requires at least 2 classes.");
        }
        const Eigen::Index n = cxy.X.rows();
        const Standardization sx = standardize_matrix(cxy.X);
        Eigen::MatrixXd Z = add_intercept(sx.Z);
        const Eigen::Index p = Z.cols();
        const double l2 = std::max(0.0, req.option_double("l2_reg", 1e-4));
        const int max_iter = std::clamp(req.option_int("max_iter", 400), 20, 5000);

        // Class 0 is reference; optimize W of size p x (C - 1) via Adam on penalized log-likelihood
        const Eigen::Index K = C - 1;
        Eigen::MatrixXd W = Eigen::MatrixXd::Zero(p, K);
        Eigen::MatrixXd m = Eigen::MatrixXd::Zero(p, K);
        Eigen::MatrixXd v = Eigen::MatrixXd::Zero(p, K);
        const double lr = 0.08;
        double ll = 0.0;

        for (int iter = 1; iter <= max_iter; ++iter) {
            Eigen::MatrixXd G = Eigen::MatrixXd::Zero(p, K);
            ll = 0.0;
            for (Eigen::Index i = 0; i < n; ++i) {
                Eigen::VectorXd scores(C);
                scores(0) = 0.0;
                for (Eigen::Index k = 0; k < K; ++k) scores(k + 1) = Z.row(i).dot(W.col(k));
                const double lse = log_sum_exp(scores);
                const int yi = cxy.y_idx[static_cast<size_t>(i)];
                ll += scores(yi) - lse;
                for (Eigen::Index k = 0; k < K; ++k) {
                    const double prob_k = std::exp(scores(k + 1) - lse);
                    const double target = (yi == static_cast<int>(k + 1)) ? 1.0 : 0.0;
                    G.col(k) += Z.row(i).transpose() * (target - prob_k);
                }
            }
            // L2 on slopes only
            for (Eigen::Index j = 1; j < p; ++j) G.row(j) -= l2 * W.row(j);

            const double b1 = 0.9, b2 = 0.999, eps = 1e-8;
            m = b1 * m + (1.0 - b1) * G;
            v = b2 * v + (1.0 - b2) * G.array().square().matrix();
            Eigen::MatrixXd mh = m / (1.0 - std::pow(b1, static_cast<double>(iter)));
            Eigen::MatrixXd vh = v / (1.0 - std::pow(b2, static_cast<double>(iter)));
            Eigen::MatrixXd step = lr * (mh.array() / (vh.array().sqrt() + eps)).matrix();
            W += step;
            if (step.lpNorm<Eigen::Infinity>() < 1e-6) break;
        }

        // Convert coefficients back to original X scale
        Eigen::MatrixXd W_orig = Eigen::MatrixXd::Zero(p, K);
        for (Eigen::Index k = 0; k < K; ++k) {
            double shift = 0.0;
            for (Eigen::Index j = 1; j < p; ++j) {
                W_orig(j, k) = W(j, k) / sx.sd(j - 1);
                shift += W_orig(j, k) * sx.mean(j - 1);
            }
            W_orig(0, k) = W(0, k) - shift;
        }

        // Predictions & null log-likelihood
        std::vector<int> y_pred(static_cast<size_t>(n), 0);
        std::vector<std::string> pred_labels(static_cast<size_t>(n));
        std::vector<double> counts(static_cast<size_t>(C), 0.0);
        for (int yi : cxy.y_idx) counts[static_cast<size_t>(yi)] += 1.0;
        double ll_null = 0.0;
        for (double cnt : counts) {
            if (cnt > 0.0) ll_null += cnt * safe_log(cnt / static_cast<double>(n));
        }

        for (Eigen::Index i = 0; i < n; ++i) {
            Eigen::VectorXd scores(C);
            scores(0) = 0.0;
            for (Eigen::Index k = 0; k < K; ++k) scores(k + 1) = Z.row(i).dot(W.col(k));
            Eigen::Index best_c = 0;
            scores.maxCoeff(&best_c);
            y_pred[static_cast<size_t>(i)] = static_cast<int>(best_c);
            pred_labels[static_cast<size_t>(i)] = cxy.classes[static_cast<size_t>(best_c)];
        }
        double acc = 0.0;
        TableOutput cm = make_confusion_table("classification", "Confusion Matrix", cxy.classes, cxy.y_idx, y_pred, acc);
        const double mcf = (std::abs(ll_null) > 1e-12) ? std::clamp(1.0 - ll / ll_null, 0.0, 1.0) : 0.0;

        TableOutput ct;
        ct.key = "coefficients";
        ct.title = "Multinomial Logit Coefficients (Reference = " + cxy.classes[0] + ")";
        ct.headers.push_back("Parameter");
        for (Eigen::Index k = 0; k < K; ++k) ct.headers.push_back("Logit(" + cxy.classes[static_cast<size_t>(k + 1)] + ")");
        for (Eigen::Index j = 0; j < p; ++j) {
            std::vector<CellValue> row;
            row.push_back(j == 0 ? std::string("CONSTANT") : cxy.x_names[static_cast<size_t>(j - 1)]);
            for (Eigen::Index k = 0; k < K; ++k) row.push_back(W_orig(j, k));
            ct.rows.push_back(std::move(row));
        }

        TableOutput sm;
        sm.key = "summary";
        sm.title = "Model Summary";
        sm.headers = {"Statistic", "Value"};
        sm.rows = {
            {"Observations", static_cast<int64_t>(n)},
            {"Classes", static_cast<int64_t>(C)},
            {"Log-Likelihood", ll},
            {"Null Log-Likelihood", ll_null},
            {"McFadden's Pseudo R² (%)", 100.0 * mcf},
            {"Classification Accuracy (%)", 100.0 * acc},
            {"AIC", 2.0 * static_cast<double>(p * K) - 2.0 * ll}
        };

        ProcedureOutput out;
        out.procedure_id = "MULTILOGISTIC";
        out.title = "Multinomial Logistic Regression — " + cxy.y_name;
        out.scalars["accuracy"] = acc;
        out.scalars["log_likelihood"] = ll;
        out.scalars["mcfadden_r2"] = mcf;
        out.tables.push_back(std::move(ct));
        out.tables.push_back(std::move(cm));
        out.tables.push_back(std::move(sm));
        out.saveable_columns.push_back(make_saved_text("predicted_class", "MLOGIT_CLASS", cxy.max_rows, cxy.rows, pred_labels));
        out.analysis_summary = out.title + ": Accuracy = " + fmt_num(100.0 * acc, 3) +
                               "%, McFadden R² = " + fmt_num(100.0 * mcf, 3) + "%";
        job.report_progress(1.0, "Done");
        return out;
    }
};

// =============================================================================
// 15. ORDINALREG — Proportional Odds Cumulative Logit Regression
// =============================================================================
class OrdinalregProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("ORDINALREG", "Ordinal Logistic Regression", "Relate/Classification Models/Ordinal Logistic",
                         "Fits proportional odds cumulative logit model P(Y <= k | X) = sigmoid(alpha_k - X*beta) via penalized MLE.",
                         {"ordinal", "proportional odds", "cumulative logit"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Ordered Response (Y)", InputKind::AnyColumn, true, "Ordinal category", ""},
            {"X", "Predictors (X)", InputKind::NumericColumnList, true, "Numeric predictors", ""}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"coefficients", "Cutpoints & Slopes", OutputKind::Table, true, {}},
            {"classification", "Confusion Matrix", OutputKind::Table, true, {}},
            {"summary", "Model Summary", OutputKind::Table, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        auto cxy_res = extract_class_xy(db, req, "Y", req.input_list("X"), 6, true);
        if (!cxy_res) return cxy_res.error();
        const auto& cxy = cxy_res.value();
        const int C = static_cast<int>(cxy.classes.size());
        if (C < 2) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "ORDINALREG requires at least 2 ordered categories.");
        }
        const int n = static_cast<int>(cxy.X.rows());
        const int p = static_cast<int>(cxy.X.cols());
        const int K = C - 1;
        const Standardization sx = standardize_matrix(cxy.X);

        // Parameterization: alpha_0 = t0, alpha_k = alpha_{k-1} + exp(d_k), beta (p)
        auto unpack = [&](const std::vector<double>& theta, std::vector<double>& alpha, Eigen::VectorXd& beta) {
            alpha.resize(static_cast<size_t>(K));
            alpha[0] = theta[0];
            for (int k = 1; k < K; ++k) {
                alpha[static_cast<size_t>(k)] = alpha[static_cast<size_t>(k - 1)] +
                                                std::exp(std::clamp(theta[static_cast<size_t>(k)], -12.0, 5.0));
            }
            beta.resize(p);
            for (int j = 0; j < p; ++j) beta(j) = theta[static_cast<size_t>(K + j)];
        };

        auto nll = [&](const std::vector<double>& theta) -> double {
            std::vector<double> alpha;
            Eigen::VectorXd beta;
            unpack(theta, alpha, beta);
            double loss = 0.0;
            for (int i = 0; i < n; ++i) {
                const double xb = sx.Z.row(i).dot(beta);
                const int yi = cxy.y_idx[static_cast<size_t>(i)];
                const double p_hi = (yi < K) ? sigmoid(alpha[static_cast<size_t>(yi)] - xb) : 1.0;
                const double p_lo = (yi > 0) ? sigmoid(alpha[static_cast<size_t>(yi - 1)] - xb) : 0.0;
                loss -= safe_log(std::max(p_hi - p_lo, 1e-12));
            }
            return loss + 1e-4 * beta.squaredNorm();
        };

        // Initial cumulative logit cutpoints from empirical proportions
        std::vector<double> theta0(static_cast<size_t>(K + p), 0.0);
        std::vector<double> counts(static_cast<size_t>(C), 0.0);
        for (int yi : cxy.y_idx) counts[static_cast<size_t>(yi)] += 1.0;
        double cum = 0.0;
        double prev_a = 0.0;
        for (int k = 0; k < K; ++k) {
            cum += counts[static_cast<size_t>(k)] / static_cast<double>(n);
            const double pc = std::clamp(cum, 0.02, 0.98);
            const double ak = std::log(pc / (1.0 - pc));
            if (k == 0) theta0[0] = ak;
            else theta0[static_cast<size_t>(k)] = std::log(std::max(ak - prev_a, 0.05));
            prev_a = ak;
        }

        auto opt = nelder_mead(nll, theta0, 0.25, 1e-7, 4000);
        std::vector<double> alpha_z;
        Eigen::VectorXd beta_z;
        unpack(opt.x, alpha_z, beta_z);

        // Unstandardize slopes & cutpoints
        Eigen::VectorXd beta(p);
        double shift = 0.0;
        for (int j = 0; j < p; ++j) {
            beta(j) = beta_z(j) / sx.sd(j);
            shift += beta(j) * sx.mean(j);
        }
        std::vector<double> alpha(static_cast<size_t>(K));
        for (int k = 0; k < K; ++k) alpha[static_cast<size_t>(k)] = alpha_z[static_cast<size_t>(k)] + shift;

        double ll_fit = 0.0;
        std::vector<int> y_pred(static_cast<size_t>(n), 0);
        for (int i = 0; i < n; ++i) {
            const double xb = cxy.X.row(i).dot(beta);
            double best_p = -1.0;
            int best_c = 0;
            for (int c = 0; c < C; ++c) {
                const double p_hi = (c < K) ? sigmoid(alpha[static_cast<size_t>(c)] - xb) : 1.0;
                const double p_lo = (c > 0) ? sigmoid(alpha[static_cast<size_t>(c - 1)] - xb) : 0.0;
                const double pc = std::max(0.0, p_hi - p_lo);
                if (c == cxy.y_idx[static_cast<size_t>(i)]) ll_fit += safe_log(std::max(pc, 1e-12));
                if (pc > best_p) { best_p = pc; best_c = c; }
            }
            y_pred[static_cast<size_t>(i)] = best_c;
        }
        double ll_null = 0.0;
        for (double cnt : counts) {
            if (cnt > 0.0) ll_null += cnt * safe_log(cnt / static_cast<double>(n));
        }
        const double mcf = (std::abs(ll_null) > 1e-12) ? std::clamp(1.0 - ll_fit / ll_null, 0.0, 1.0) : 0.0;
        double acc = 0.0;
        TableOutput cm = make_confusion_table("classification", "Confusion Matrix", cxy.classes, cxy.y_idx, y_pred, acc);

        TableOutput ct;
        ct.key = "coefficients";
        ct.title = "Proportional Odds Estimates";
        ct.headers = {"Parameter", "Estimate", "Odds Ratio"};
        for (int k = 0; k < K; ++k) {
            ct.rows.push_back({"Cutpoint (" + cxy.classes[static_cast<size_t>(k)] + "|" + cxy.classes[static_cast<size_t>(k + 1)] + ")",
                               alpha[static_cast<size_t>(k)], std::monostate{}});
        }
        for (int j = 0; j < p; ++j) {
            ct.rows.push_back({cxy.x_names[static_cast<size_t>(j)], beta(j), std::exp(std::clamp(beta(j), -40.0, 40.0))});
        }

        TableOutput sm;
        sm.key = "summary";
        sm.title = "Model Summary";
        sm.headers = {"Statistic", "Value"};
        sm.rows = {
            {"Observations", static_cast<int64_t>(n)},
            {"Ordered Classes", static_cast<int64_t>(C)},
            {"Log-Likelihood", ll_fit},
            {"Null Log-Likelihood", ll_null},
            {"McFadden's Pseudo R² (%)", 100.0 * mcf},
            {"Classification Accuracy (%)", 100.0 * acc},
            {"AIC", 2.0 * static_cast<double>(K + p) - 2.0 * ll_fit}
        };

        ProcedureOutput out;
        out.procedure_id = "ORDINALREG";
        out.title = "Ordinal Logistic Regression — " + cxy.y_name;
        out.scalars["log_likelihood"] = ll_fit;
        out.scalars["mcfadden_r2"] = mcf;
        out.scalars["accuracy"] = acc;
        out.tables.push_back(std::move(ct));
        out.tables.push_back(std::move(cm));
        out.tables.push_back(std::move(sm));
        out.analysis_summary = out.title + ": McFadden R² = " + fmt_num(100.0 * mcf, 3) +
                               "%, Acc = " + fmt_num(100.0 * acc, 3) + "%";
        job.report_progress(1.0, "Done");
        return out;
    }
};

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
            {"Offset", "Offset / Exposure (ln)", InputKind::NumericColumn, false, "Optional log-exposure offset", ""}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.9, true, {}, "CI level"}
        };
    }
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
        const auto& xy = xy_res.value();
        Eigen::VectorXd y = xy.y.cwiseMax(0.0);
        Eigen::VectorXd offset = Eigen::VectorXd::Zero(y.size());
        const std::string off_name = req.input_str("Offset");
        if (!off_name.empty()) {
            const auto* oc = db.resolve_column(off_name);
            if (oc) {
                for (size_t i = 0; i < xy.rows.size(); ++i) {
                    const double ov = oc->as_double(xy.rows[i]);
                    if (st::core::is_finite_data(ov)) offset(static_cast<Eigen::Index>(i)) = ov;
                }
            }
        }
        const double conf = req.option_double("confidence", 95.0);
        const double zc = z_crit(conf);
        Eigen::MatrixXd Xi = add_intercept(xy.X);
        PoissonFit fit = fit_poisson_irls(Xi, y, offset);

        TableOutput ct;
        ct.key = "coefficients";
        ct.title = "Poisson Regression Coefficients";
        ct.headers = {"Parameter", "Estimate", "Std. Error", "Wald z", "P-Value", "IRR (exp(b))",
                      "IRR Lower " + fmt_num(conf, 3) + "%", "IRR Upper " + fmt_num(conf, 3) + "%"};
        for (Eigen::Index j = 0; j < Xi.cols(); ++j) {
            const std::string name = (j == 0) ? "CONSTANT" : xy.x_names[static_cast<size_t>(j - 1)];
            const double b = fit.beta(j);
            const double se = fit.se(j);
            ct.rows.push_back({name, b, se, fit.z(j), fit.pval(j),
                               std::exp(std::clamp(b, -30.0, 30.0)),
                               std::exp(std::clamp(b - zc * se, -30.0, 30.0)),
                               std::exp(std::clamp(b + zc * se, -30.0, 30.0))});
        }

        const double df_res = std::max(1.0, static_cast<double>(Xi.rows() - Xi.cols()));
        const double pseudo_r2 = (fit.null_deviance > 1e-12) ? std::clamp(1.0 - fit.deviance / fit.null_deviance, 0.0, 1.0) : 0.0;
        TableOutput sm;
        sm.key = "summary";
        sm.title = "Analysis of Deviance & Goodness-of-Fit";
        sm.headers = {"Statistic", "Value"};
        sm.rows = {
            {"Observations", static_cast<int64_t>(Xi.rows())},
            {"Log-Likelihood", fit.ll},
            {"Null Deviance", fit.null_deviance},
            {"Residual Deviance", fit.deviance},
            {"Deviance P-Value", upper_chi2_p(fit.deviance, df_res)},
            {"Pearson Chi-Square", fit.pearson_chi2},
            {"Dispersion (Pearson/Df)", fit.dispersion},
            {"Deviance Pseudo R² (%)", 100.0 * pseudo_r2},
            {"AIC", fit.aic},
            {"BIC", fit.bic}
        };

        ProcedureOutput out;
        out.procedure_id = "POISSONREG";
        out.title = "Poisson Regression — " + xy.y_name;
        out.scalars["log_likelihood"] = fit.ll;
        out.scalars["deviance"] = fit.deviance;
        out.scalars["dispersion"] = fit.dispersion;
        out.scalars["pseudo_r2"] = pseudo_r2;
        out.scalars["aic"] = fit.aic;
        out.scalars["bic"] = fit.bic;
        for (Eigen::Index j = 0; j < Xi.cols(); ++j) out.scalars["beta_" + std::to_string(j)] = fit.beta(j);
        out.tables.push_back(std::move(ct));
        out.tables.push_back(std::move(sm));
        out.saveable_columns.push_back(make_saved_numeric("fitted", "POIS_MU", xy.max_rows, xy.rows, eigen_to_vec(fit.mu)));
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
                         "Fits NB2 negative binomial count regression estimating overdispersion parameter alpha by profile MLE.",
                         {"negative binomial", "overdispersion", "counts", "GLM"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Count Response (Y)", InputKind::NumericColumn, true, "Non-negative counts", ""},
            {"X", "Predictors (X)", InputKind::NumericColumnList, true, "Numeric predictors", ""}
        };
    }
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
        const Eigen::MatrixXd Xi = add_intercept(xy.X);
        const Eigen::Index n = Xi.rows();
        const Eigen::Index p = Xi.cols();
        const Eigen::VectorXd y = xy.y.cwiseMax(0.0);
        const Eigen::VectorXd zero_off = Eigen::VectorXd::Zero(n);

        PoissonFit pois = fit_poisson_irls(Xi, y, zero_off);
        Eigen::VectorXd beta = pois.beta;
        double alpha = std::max(0.05, (pois.dispersion - 1.0) / std::max(y.mean(), 0.5));

        auto nb_ll = [&](const Eigen::VectorXd& mu, double a) -> double {
            const double r = 1.0 / std::max(a, 1e-8);
            double ll = 0.0;
            for (Eigen::Index i = 0; i < n; ++i) {
                const double yi = y(i);
                const double mui = std::max(mu(i), 1e-12);
                ll += lgamma_safe(yi + r) - lgamma_safe(r) - lgamma_safe(yi + 1.0) +
                      r * safe_log(r / (r + mui)) + yi * safe_log(mui / (r + mui));
            }
            return ll;
        };

        for (int outer = 0; outer < 15; ++outer) {
            // Update beta via NB2 IRLS
            for (int iter = 0; iter < 15; ++iter) {
                Eigen::VectorXd eta = (Xi * beta).cwiseMax(-20.0).cwiseMin(20.0).matrix();
                Eigen::VectorXd mu = eta.array().exp().matrix();
                Eigen::VectorXd w(n);
                Eigen::VectorXd g_wt(n);
                for (Eigen::Index i = 0; i < n; ++i) {
                    const double denom = 1.0 + alpha * mu(i);
                    w(i) = mu(i) / denom;
                    g_wt(i) = (y(i) - mu(i)) / denom;
                }
                Eigen::VectorXd grad = Xi.transpose() * g_wt;
                Eigen::MatrixXd H = Xi.transpose() * (w.asDiagonal() * Xi);
                H.diagonal().array() += 1e-8;
                Eigen::VectorXd step = H.ldlt().solve(grad);
                if (!step.allFinite()) break;
                beta += step;
                if (step.lpNorm<Eigen::Infinity>() < 1e-6) break;
            }
            Eigen::VectorXd mu = (Xi * beta).cwiseMax(-20.0).cwiseMin(20.0).array().exp().matrix();
            // Optimize log(alpha)
            auto neg_ll_a = [&](double log_a) { return -nb_ll(mu, std::exp(log_a)); };
            auto opt_a = minimize_1d(neg_ll_a, std::log(1e-5), std::log(50.0), 1e-4, 60);
            const double new_a = std::exp(opt_a.x[0]);
            if (std::abs(new_a - alpha) < 1e-4) { alpha = new_a; break; }
            alpha = new_a;
        }

        Eigen::VectorXd mu = (Xi * beta).cwiseMax(-20.0).cwiseMin(20.0).array().exp().matrix();
        Eigen::VectorXd w(n);
        for (Eigen::Index i = 0; i < n; ++i) w(i) = mu(i) / (1.0 + alpha * mu(i));
        Eigen::MatrixXd H = Xi.transpose() * (w.asDiagonal() * Xi);
        H.diagonal().array() += 1e-8;
        Eigen::VectorXd se = pseudoinverse(H, 1e-12).diagonal().cwiseMax(0.0).cwiseSqrt();
        const double ll = nb_ll(mu, alpha);

        TableOutput ct;
        ct.key = "coefficients";
        ct.title = "Negative Binomial Regression Coefficients";
        ct.headers = {"Parameter", "Estimate", "Std. Error", "Wald z", "P-Value", "IRR"};
        for (Eigen::Index j = 0; j < p; ++j) {
            const std::string name = (j == 0) ? "CONSTANT" : xy.x_names[static_cast<size_t>(j - 1)];
            const double zv = (se(j) > 1e-15) ? beta(j) / se(j) : 0.0;
            ct.rows.push_back({name, beta(j), se(j), zv, two_sided_z_p(zv), std::exp(std::clamp(beta(j), -30.0, 30.0))});
        }

        const double lr_disp = std::max(0.0, 2.0 * (ll - pois.ll));
        TableOutput sm;
        sm.key = "summary";
        sm.title = "Model Summary & Overdispersion";
        sm.headers = {"Statistic", "Value"};
        sm.rows = {
            {"Observations", static_cast<int64_t>(n)},
            {"Dispersion alpha", alpha},
            {"Log-Likelihood (NB2)", ll},
            {"Log-Likelihood (Poisson)", pois.ll},
            {"LR Test vs Poisson (2*dLL)", lr_disp},
            {"AIC", 2.0 * static_cast<double>(p + 1) - 2.0 * ll}
        };

        ProcedureOutput out;
        out.procedure_id = "NEGBINREG";
        out.title = "Negative Binomial Regression — " + xy.y_name;
        out.scalars["alpha"] = alpha;
        out.scalars["log_likelihood"] = ll;
        out.scalars["poisson_ll"] = pois.ll;
        out.scalars["aic"] = 2.0 * static_cast<double>(p + 1) - 2.0 * ll;
        out.tables.push_back(std::move(ct));
        out.tables.push_back(std::move(sm));
        out.analysis_summary = out.title + ": alpha = " + fmt_num(alpha, 4) +
                               ", LogLik = " + fmt_num(ll, 4);
        job.report_progress(1.0, "Done");
        return out;
    }
};

// =============================================================================
// 18. ZINB — Zero-Inflated Count Regression (EM: Logit + Negative Binomial / Poisson)
// =============================================================================
class ZinbProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("ZINB", "Zero-Inflated Count Regression", "Relate/Count Models/Zero-Inflated Regression",
                         "Fits zero-inflated Negative Binomial (ZINB) or Poisson (ZIP) regression using the EM algorithm with logit zero-inflation component.",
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
             {"NegativeBinomial", "Poisson"}, "Count component distribution (NB2 or Poisson)"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"count_model", "Count Component (Log Link)", OutputKind::Table, true, {}},
            {"zero_model", "Zero-Inflation Component (Logit)", OutputKind::Table, true, {}},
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
        const Eigen::MatrixXd Xi = add_intercept(xy.X);
        const Eigen::Index n = Xi.rows();
        const Eigen::Index p = Xi.cols();
        const Eigen::VectorXd y = xy.y.cwiseMax(0.0);

        const std::string dist_opt = req.option_str("distribution", "NegativeBinomial");
        const std::string dist_low = to_lower_str(dist_opt);
        const bool is_poisson = (dist_low == "poisson" || dist_low == "zip");

        int n_zero = 0;
        for (Eigen::Index i = 0; i < n; ++i) {
            if (y(i) <= 0.5) n_zero++;
        }
        const double zfrac = static_cast<double>(n_zero) / static_cast<double>(n);

        // Initialize with Poisson + constant zero-inflation logit
        PoissonFit pois = fit_poisson_irls(Xi, y, Eigen::VectorXd::Zero(n));
        Eigen::VectorXd beta = pois.beta;
        Eigen::VectorXd gamma = Eigen::VectorXd::Zero(p);
        const double init_pi = std::clamp(zfrac * 0.5, 0.02, 0.95);
        gamma(0) = std::log(init_pi / (1.0 - init_pi));

        auto nb_log_pmf = [](double yi, double mui, double a) -> double {
            const double alpha_c = std::max(a, 1e-10);
            const double r = 1.0 / alpha_c;
            const double mu_c = std::max(mui, 1e-12);
            const double log1p_am = std::log1p(alpha_c * mu_c);
            if (yi <= 0.5) {
                return -r * log1p_am;
            }
            return lgamma_safe(yi + r) - lgamma_safe(r) - lgamma_safe(yi + 1.0) -
                   r * log1p_am + yi * (safe_log(alpha_c * mu_c) - log1p_am);
        };

        auto weighted_nb_ll = [&](const Eigen::VectorXd& mu, const Eigen::VectorXd& wt, double a) -> double {
            double total = 0.0;
            for (Eigen::Index i = 0; i < n; ++i) {
                if (wt(i) > 1e-12) {
                    total += wt(i) * nb_log_pmf(y(i), mu(i), a);
                }
            }
            return total;
        };

        auto logit_ll = [&](const Eigen::VectorXd& g_vec, const Eigen::VectorXd& z_tgt) -> double {
            double total = 0.0;
            for (Eigen::Index i = 0; i < n; ++i) {
                const double pi_i = std::clamp(sigmoid(Xi.row(i).dot(g_vec)), 1e-12, 1.0 - 1e-12);
                total += z_tgt(i) * safe_log(pi_i) + (1.0 - z_tgt(i)) * safe_log(1.0 - pi_i);
            }
            return total;
        };

        auto fit_weighted_logistic_step = [&](const Eigen::VectorXd& z_tgt, int max_inner) {
            for (int it = 0; it < max_inner; ++it) {
                Eigen::VectorXd pzi(n), wi(n);
                for (Eigen::Index i = 0; i < n; ++i) {
                    pzi(i) = std::clamp(sigmoid(Xi.row(i).dot(gamma)), 1e-9, 1.0 - 1e-9);
                    wi(i) = pzi(i) * (1.0 - pzi(i));
                }
                Eigen::VectorXd g = Xi.transpose() * (z_tgt - pzi) - 1e-4 * gamma;
                Eigen::MatrixXd H = Xi.transpose() * (wi.asDiagonal() * Xi);
                H.diagonal().array() += 1e-4;
                Eigen::VectorXd step = H.ldlt().solve(g);
                if (!step.allFinite()) break;
                const double cur_ll = logit_ll(gamma, z_tgt) - 0.5e-4 * gamma.squaredNorm();
                double scale = 1.0;
                bool accepted = false;
                for (int ls = 0; ls < 8; ++ls) {
                    Eigen::VectorXd cand = gamma + scale * step;
                    const double cand_ll = logit_ll(cand, z_tgt) - 0.5e-4 * cand.squaredNorm();
                    if (std::isfinite(cand_ll) && cand_ll >= cur_ll - 1e-9) {
                        gamma = cand;
                        accepted = true;
                        break;
                    }
                    scale *= 0.5;
                }
                if (!accepted || (scale * step).lpNorm<Eigen::Infinity>() < 1e-6) break;
            }
        };

        Eigen::VectorXd z_prob = Eigen::VectorXd::Zero(n);
        double alpha = 0.0;
        double ll = -1e300;
        double nb2_ll = std::numeric_limits<double>::quiet_NaN();
        double vuong_stat = std::numeric_limits<double>::quiet_NaN();
        double vuong_p = std::numeric_limits<double>::quiet_NaN();
        int em_iters = 0;
        bool em_converged = false;

        if (is_poisson) {
            // EM algorithm for Zero-Inflated Poisson (ZIP)
            for (int em = 0; em < 60; ++em) {
                em_iters = em + 1;
                Eigen::VectorXd eta_c = (Xi * beta).cwiseMax(-20.0).cwiseMin(20.0).matrix();
                Eigen::VectorXd mu = eta_c.array().exp().matrix();
                Eigen::VectorXd eta_z = (Xi * gamma).cwiseMax(-20.0).cwiseMin(20.0).matrix();
                double new_ll = 0.0;
                for (Eigen::Index i = 0; i < n; ++i) {
                    const double pi_i = std::clamp(sigmoid(eta_z(i)), 1e-9, 1.0 - 1e-9);
                    if (y(i) <= 0.5) {
                        const double p0 = std::exp(-mu(i));
                        const double denom = pi_i + (1.0 - pi_i) * p0;
                        z_prob(i) = pi_i / std::max(denom, 1e-12);
                        new_ll += safe_log(denom);
                    } else {
                        z_prob(i) = 0.0;
                        new_ll += safe_log(1.0 - pi_i) + y(i) * safe_log(mu(i)) - mu(i) - lgamma_safe(y(i) + 1.0);
                    }
                }
                if (em > 0 && std::abs(new_ll - ll) < 1e-6) {
                    ll = new_ll;
                    em_converged = true;
                    break;
                }
                ll = new_ll;

                // M-step for beta (weighted Poisson)
                for (int it = 0; it < 5; ++it) {
                    Eigen::VectorXd mui = (Xi * beta).cwiseMax(-20.0).cwiseMin(20.0).array().exp().matrix();
                    Eigen::VectorXd w = ((1.0 - z_prob.array()) * mui.array()).matrix();
                    Eigen::VectorXd g = Xi.transpose() * ((1.0 - z_prob.array()) * (y - mui).array()).matrix();
                    Eigen::MatrixXd H = Xi.transpose() * (w.asDiagonal() * Xi);
                    H.diagonal().array() += 1e-6;
                    Eigen::VectorXd step = H.ldlt().solve(g);
                    if (step.allFinite()) beta += step;
                }
                // M-step for gamma (soft-label logistic)
                fit_weighted_logistic_step(z_prob, 5);
            }
        } else {
            // EM algorithm for true Zero-Inflated Negative Binomial (ZINB)
            alpha = std::clamp((pois.dispersion - 1.0) / std::max(y.mean(), 0.5), 0.1, 5.0);

            for (int em = 0; em < 100; ++em) {
                em_iters = em + 1;
                // E-step
                Eigen::VectorXd eta_c = (Xi * beta).cwiseMax(-20.0).cwiseMin(20.0).matrix();
                Eigen::VectorXd mu = eta_c.array().exp().matrix();
                Eigen::VectorXd eta_z = (Xi * gamma).cwiseMax(-20.0).cwiseMin(20.0).matrix();
                double new_ll = 0.0;
                for (Eigen::Index i = 0; i < n; ++i) {
                    const double pi_i = std::clamp(sigmoid(eta_z(i)), 1e-9, 1.0 - 1e-9);
                    if (y(i) <= 0.5) {
                        const double p0 = std::exp(-(1.0 / alpha) * std::log1p(alpha * mu(i)));
                        const double denom = pi_i + (1.0 - pi_i) * p0;
                        z_prob(i) = pi_i / std::max(denom, 1e-12);
                        new_ll += safe_log(denom);
                    } else {
                        z_prob(i) = 0.0;
                        new_ll += safe_log(1.0 - pi_i) + nb_log_pmf(y(i), mu(i), alpha);
                    }
                }
                if (em > 1 && std::abs(new_ll - ll) < 1e-6 * (1.0 + std::abs(ll))) {
                    ll = new_ll;
                    em_converged = true;
                    break;
                }
                ll = new_ll;

                // M-step 1: Weighted NB2 log-link IRLS for count model beta with weights w_i = 1 - z_i
                const Eigen::VectorXd cw = (1.0 - z_prob.array()).max(0.0).matrix();
                for (int it = 0; it < 10; ++it) {
                    Eigen::VectorXd cur_mu = (Xi * beta).cwiseMax(-20.0).cwiseMin(20.0).array().exp().matrix();
                    const double cur_ll = weighted_nb_ll(cur_mu, cw, alpha);
                    Eigen::VectorXd irls_w(n);
                    Eigen::VectorXd g_wt(n);
                    for (Eigen::Index i = 0; i < n; ++i) {
                        const double denom = 1.0 + alpha * cur_mu(i);
                        irls_w(i) = cw(i) * cur_mu(i) / denom;
                        g_wt(i) = cw(i) * (y(i) - cur_mu(i)) / denom;
                    }
                    Eigen::VectorXd grad = Xi.transpose() * g_wt;
                    Eigen::MatrixXd H = Xi.transpose() * (irls_w.asDiagonal() * Xi);
                    H.diagonal().array() += 1e-6;
                    Eigen::VectorXd step = H.ldlt().solve(grad);
                    if (!step.allFinite()) break;
                    double scale = 1.0;
                    bool accepted = false;
                    for (int ls = 0; ls < 8; ++ls) {
                        Eigen::VectorXd cand = beta + scale * step;
                        Eigen::VectorXd cand_mu = (Xi * cand).cwiseMax(-20.0).cwiseMin(20.0).array().exp().matrix();
                        const double cand_ll = weighted_nb_ll(cand_mu, cw, alpha);
                        if (std::isfinite(cand_ll) && cand_ll >= cur_ll - 1e-8) {
                            beta = cand;
                            accepted = true;
                            break;
                        }
                        scale *= 0.5;
                    }
                    if (!accepted || (scale * step).lpNorm<Eigen::Infinity>() < 1e-6) break;
                }

                // M-step 2: Profile MLE update of dispersion alpha in log-space over [log(1e-4), log(20.0)]
                Eigen::VectorXd mu_upd = (Xi * beta).cwiseMax(-20.0).cwiseMin(20.0).array().exp().matrix();
                auto neg_w_nb_ll_a = [&](double log_a) {
                    return -weighted_nb_ll(mu_upd, cw, std::exp(log_a));
                };
                auto opt_a = minimize_1d(neg_w_nb_ll_a, std::log(1e-4), std::log(20.0), 1e-4, 60);
                if (!opt_a.x.empty() && std::isfinite(opt_a.x[0])) {
                    alpha = std::clamp(std::exp(opt_a.x[0]), 1e-4, 20.0);
                }

                // M-step 3: Weighted/soft-label logistic IRLS for zero-inflation probability pi_i = sigmoid(X * gamma)
                fit_weighted_logistic_step(z_prob, 8);
            }

            // Fit plain NB2 for Vuong-style comparison vs ZINB
            Eigen::VectorXd nb_beta = pois.beta;
            double nb_alpha = std::max(0.05, (pois.dispersion - 1.0) / std::max(y.mean(), 0.5));
            const Eigen::VectorXd ones = Eigen::VectorXd::Ones(n);
            for (int outer = 0; outer < 15; ++outer) {
                for (int it = 0; it < 12; ++it) {
                    Eigen::VectorXd mui = (Xi * nb_beta).cwiseMax(-20.0).cwiseMin(20.0).array().exp().matrix();
                    Eigen::VectorXd w(n), g_wt(n);
                    for (Eigen::Index i = 0; i < n; ++i) {
                        const double denom = 1.0 + nb_alpha * mui(i);
                        w(i) = mui(i) / denom;
                        g_wt(i) = (y(i) - mui(i)) / denom;
                    }
                    Eigen::VectorXd grad = Xi.transpose() * g_wt;
                    Eigen::MatrixXd H = Xi.transpose() * (w.asDiagonal() * Xi);
                    H.diagonal().array() += 1e-8;
                    Eigen::VectorXd step = H.ldlt().solve(grad);
                    if (!step.allFinite()) break;
                    nb_beta += step;
                    if (step.lpNorm<Eigen::Infinity>() < 1e-6) break;
                }
                Eigen::VectorXd mui = (Xi * nb_beta).cwiseMax(-20.0).cwiseMin(20.0).array().exp().matrix();
                auto neg_ll_nb = [&](double log_a) { return -weighted_nb_ll(mui, ones, std::exp(log_a)); };
                auto opt_nb = minimize_1d(neg_ll_nb, std::log(1e-4), std::log(20.0), 1e-4, 50);
                if (!opt_nb.x.empty() && std::isfinite(opt_nb.x[0])) {
                    const double next_a = std::clamp(std::exp(opt_nb.x[0]), 1e-4, 20.0);
                    if (std::abs(next_a - nb_alpha) < 1e-4) { nb_alpha = next_a; break; }
                    nb_alpha = next_a;
                }
            }
            Eigen::VectorXd nb_mu = (Xi * nb_beta).cwiseMax(-20.0).cwiseMin(20.0).array().exp().matrix();
            Eigen::VectorXd zinb_mu = (Xi * beta).cwiseMax(-20.0).cwiseMin(20.0).array().exp().matrix();
            Eigen::VectorXd zinb_eta_z = (Xi * gamma).cwiseMax(-20.0).cwiseMin(20.0).matrix();
            Eigen::VectorXd diff_ll(n);
            nb2_ll = 0.0;
            for (Eigen::Index i = 0; i < n; ++i) {
                const double li_nb = nb_log_pmf(y(i), nb_mu(i), nb_alpha);
                nb2_ll += li_nb;
                const double pi_i = std::clamp(sigmoid(zinb_eta_z(i)), 1e-9, 1.0 - 1e-9);
                double li_zinb = 0.0;
                if (y(i) <= 0.5) {
                    const double p0 = std::exp(-(1.0 / alpha) * std::log1p(alpha * zinb_mu(i)));
                    li_zinb = safe_log(pi_i + (1.0 - pi_i) * p0);
                } else {
                    li_zinb = safe_log(1.0 - pi_i) + nb_log_pmf(y(i), zinb_mu(i), alpha);
                }
                diff_ll(i) = li_zinb - li_nb;
            }
            const double mean_d = diff_ll.mean();
            double var_d = 0.0;
            if (n > 1) {
                var_d = (diff_ll.array() - mean_d).square().sum() / static_cast<double>(n - 1);
            }
            const double sd_d = std::sqrt(std::max(var_d, 0.0));
            if (sd_d > 1e-12) {
                vuong_stat = std::sqrt(static_cast<double>(n)) * mean_d / sd_d;
                vuong_p = two_sided_z_p(vuong_stat);
            }
        }

        // Compute mean predicted zero-inflation probability and approximate Wald SEs
        Eigen::VectorXd final_mu = (Xi * beta).cwiseMax(-20.0).cwiseMin(20.0).array().exp().matrix();
        Eigen::VectorXd final_eta_z = (Xi * gamma).cwiseMax(-20.0).cwiseMin(20.0).matrix();
        Eigen::VectorXd final_pi(n);
        Eigen::VectorXd wc(n), wz(n);
        for (Eigen::Index i = 0; i < n; ++i) {
            final_pi(i) = std::clamp(sigmoid(final_eta_z(i)), 1e-9, 1.0 - 1e-9);
            const double denom = is_poisson ? 1.0 : (1.0 + alpha * final_mu(i));
            wc(i) = std::max(0.0, 1.0 - z_prob(i)) * final_mu(i) / denom;
            wz(i) = final_pi(i) * (1.0 - final_pi(i));
        }
        const double mean_zero_prob = final_pi.mean();

        Eigen::MatrixXd Hc = Xi.transpose() * (wc.asDiagonal() * Xi);
        Hc.diagonal().array() += 1e-8;
        Eigen::VectorXd se_beta = pseudoinverse(Hc, 1e-12).diagonal().cwiseMax(0.0).cwiseSqrt();

        Eigen::MatrixXd Hz = Xi.transpose() * (wz.asDiagonal() * Xi);
        Hz.diagonal().array() += 1e-6;
        Eigen::VectorXd se_gamma = pseudoinverse(Hz, 1e-12).diagonal().cwiseMax(0.0).cwiseSqrt();

        const double k_params = static_cast<double>(is_poisson ? (2 * p) : (2 * p + 1));
        const double aic = 2.0 * k_params - 2.0 * ll;
        const double bic = k_params * safe_log(static_cast<double>(n)) - 2.0 * ll;

        TableOutput ct;
        ct.key = "count_model";
        ct.title = is_poisson ? "Count Model Component — Poisson (Log Link)"
                              : "Count Model Component — Negative Binomial (Log Link)";
        ct.headers = {"Parameter", "Estimate", "Std. Error", "Wald z", "P-Value", "IRR"};
        for (Eigen::Index j = 0; j < p; ++j) {
            const double zv = (se_beta(j) > 1e-15) ? beta(j) / se_beta(j) : 0.0;
            ct.rows.push_back({j == 0 ? std::string("CONSTANT") : xy.x_names[static_cast<size_t>(j - 1)],
                               beta(j), se_beta(j), zv, two_sided_z_p(zv),
                               std::exp(std::clamp(beta(j), -30.0, 30.0))});
        }
        if (!is_poisson) {
            ct.rows.push_back({"Dispersion (alpha)", alpha, std::monostate{}, std::monostate{}, std::monostate{}, std::monostate{}});
        }

        TableOutput zt;
        zt.key = "zero_model";
        zt.title = "Zero-Inflation Component (Logit Link)";
        zt.headers = {"Parameter", "Estimate", "Std. Error", "Wald z", "P-Value", "Odds Ratio"};
        for (Eigen::Index j = 0; j < p; ++j) {
            const double zv = (se_gamma(j) > 1e-15) ? gamma(j) / se_gamma(j) : 0.0;
            zt.rows.push_back({j == 0 ? std::string("CONSTANT") : xy.x_names[static_cast<size_t>(j - 1)],
                               gamma(j), se_gamma(j), zv, two_sided_z_p(zv),
                               std::exp(std::clamp(gamma(j), -30.0, 30.0))});
        }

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
            {"Parameters (k)", static_cast<int64_t>(k_params)},
            {"EM Iterations", static_cast<int64_t>(em_iters)},
            {"EM Converged", em_converged ? std::string("Yes") : std::string("No")},
            {is_poisson ? "Log-Likelihood (ZIP EM)" : "Log-Likelihood (ZINB EM)", ll},
            {"AIC", aic},
            {"BIC", bic}
        };
        if (!is_poisson) {
            sm.rows.push_back({"Dispersion (alpha)", alpha});
            if (std::isfinite(nb2_ll)) {
                sm.rows.push_back({"Log-Likelihood (Plain NB2)", nb2_ll});
            }
            if (std::isfinite(vuong_stat)) {
                sm.rows.push_back({"Vuong Z vs Plain NB2", vuong_stat});
                sm.rows.push_back({"Vuong Two-Sided P-Value", vuong_p});
            }
        }

        ProcedureOutput out;
        out.procedure_id = "ZINB";
        out.title = (is_poisson ? "Zero-Inflated Poisson Regression — " : "Zero-Inflated Negative Binomial Regression — ") + xy.y_name;
        out.scalars["alpha"] = alpha;
        out.scalars["log_likelihood"] = ll;
        out.scalars["zero_fraction"] = zfrac;
        out.scalars["mean_zero_prob"] = mean_zero_prob;
        out.scalars["aic"] = aic;
        out.scalars["bic"] = bic;
        if (!is_poisson) {
            if (std::isfinite(nb2_ll)) out.scalars["nb2_log_likelihood"] = nb2_ll;
            if (std::isfinite(vuong_stat)) out.scalars["vuong_stat"] = vuong_stat;
        }
        out.tables.push_back(std::move(ct));
        out.tables.push_back(std::move(zt));
        out.tables.push_back(std::move(sm));
        out.analysis_summary = out.title + ": LogLik = " + fmt_num(ll, 4) +
                               (is_poisson ? "" : ", alpha = " + fmt_num(alpha, 4)) +
                               ", Mean Zero Prob = " + fmt_num(100.0 * mean_zero_prob, 2) + "%";
        job.report_progress(1.0, "Done");
        return out;
    }
};

// =============================================================================
// 19. PROBIT — Probit Dose-Response Regression
// =============================================================================
class ProbitProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("PROBIT", "Probit Analysis", "Relate/Classification Models/Probit Analysis",
                         "Fits probit dose-response regression via IRLS and estimates ED50/LD50, ED90, and delta/fiducial confidence limits.",
                         {"probit", "dose-response", "ED50", "LD50", "bioassay"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Dose", "Dose / Stimulus (X)", InputKind::NumericColumn, true, "Dose level", ""},
            {"Response", "Response Count (r) or 0/1", InputKind::NumericColumn, true, "Number responding or binary 0/1", ""},
            {"Total", "Total Tested (n, optional)", InputKind::NumericColumn, false, "Binomial denominator", ""}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.9, true, {}, "CI level"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"coefficients", "Probit Parameters", OutputKind::Table, true, {}},
            {"ed_table", "Effective Dose Estimates (ED)", OutputKind::Table, true, {}},
            {"curve_plot", "Dose-Response Curve", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        auto cd_res = get_col(db, req.input_str("Dose"), "Dose");
        auto cr_res = get_col(db, req.input_str("Response"), "Response");
        if (!cd_res) return cd_res.error();
        if (!cr_res) return cr_res.error();
        const auto* cd = cd_res.value();
        const auto* cr = cr_res.value();
        const std::string tot_name = req.input_str("Total");
        const auto* ct_col = tot_name.empty() ? nullptr : db.resolve_column(tot_name);

        const size_t nrows = std::min(cd->size(), cr->size());
        std::vector<double> xv, rv, nv;
        for (size_t i = 0; i < nrows; ++i) {
            if (req.is_row_excluded(i)) continue;
            const double d = cd->as_double(i);
            const double r = cr->as_double(i);
            if (!st::core::is_finite_data(d) || !st::core::is_finite_data(r)) continue;
            const double nn = ct_col ? ct_col->as_double(i) : 1.0;
            if (!st::core::is_finite_data(nn) || nn <= 0.0) continue;
            xv.push_back(d);
            rv.push_back(std::clamp(r, 0.0, nn));
            nv.push_back(nn);
        }
        const Eigen::Index N = static_cast<Eigen::Index>(xv.size());
        if (N < 3) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "PROBIT requires at least 3 valid observations.");
        }

        Eigen::MatrixXd X(N, 2);
        X.col(0).setOnes();
        X.col(1) = vec_to_eigen(xv);
        Eigen::VectorXd r_vec = vec_to_eigen(rv);
        Eigen::VectorXd n_vec = vec_to_eigen(nv);

        Eigen::Vector2d beta = Eigen::Vector2d::Zero();
        Eigen::Matrix2d cov = Eigen::Matrix2d::Identity();
        for (int iter = 0; iter < 50; ++iter) {
            Eigen::VectorXd eta = X * beta;
            Eigen::VectorXd w(N), g_wt(N);
            for (Eigen::Index i = 0; i < N; ++i) {
                const double e = std::clamp(eta(i), -6.0, 6.0);
                const double pr = std::clamp(normal_cdf(e), 1e-9, 1.0 - 1e-9);
                const double phi = normal_pdf(e);
                const double v = pr * (1.0 - pr);
                w(i) = n_vec(i) * (phi * phi) / v;
                g_wt(i) = (r_vec(i) - n_vec(i) * pr) * phi / v;
            }
            Eigen::Vector2d grad = X.transpose() * g_wt;
            Eigen::Matrix2d H = X.transpose() * (w.asDiagonal() * X);
            H.diagonal().array() += 1e-8;
            Eigen::Vector2d step = H.ldlt().solve(grad);
            if (!step.allFinite()) break;
            beta += step;
            cov = pseudoinverse(H, 1e-12);
            if (step.lpNorm<Eigen::Infinity>() < 1e-8) break;
        }

        const double conf = req.option_double("confidence", 95.0);
        const double zc = z_crit(conf);
        const double a = beta(0), b = beta(1);
        const double se_a = std::sqrt(std::max(0.0, cov(0, 0)));
        const double se_b = std::sqrt(std::max(0.0, cov(1, 1)));

        TableOutput ct;
        ct.key = "coefficients";
        ct.title = "Probit Regression Parameters";
        ct.headers = {"Parameter", "Estimate", "Std. Error", "Wald z", "P-Value"};
        const double za = se_a > 1e-15 ? a / se_a : 0.0;
        const double zb = se_b > 1e-15 ? b / se_b : 0.0;
        ct.rows.push_back({"Intercept", a, se_a, za, two_sided_z_p(za)});
        ct.rows.push_back({"Slope (" + cd->name + ")", b, se_b, zb, two_sided_z_p(zb)});

        // Effective doses ED10, ED25, ED50, ED75, ED90, ED95
        TableOutput edt;
        edt.key = "ed_table";
        edt.title = "Effective Dose (ED) Estimates";
        edt.headers = {"Probability (%)", "Probit (z)", "ED Estimate",
                       "Lower " + fmt_num(conf, 3) + "% CI", "Upper " + fmt_num(conf, 3) + "% CI"};
        double ed50 = 0.0, ed90 = 0.0;
        for (double p : {0.10, 0.25, 0.50, 0.75, 0.90, 0.95}) {
            const double zp = normal_quantile(p);
            const double ed = (std::abs(b) > 1e-12) ? (zp - a) / b : 0.0;
            // Delta method variance for (zp - a) / b
            const double da = -1.0 / (std::abs(b) > 1e-12 ? b : 1.0);
            const double deriv_b = -(zp - a) / std::max(b * b, 1e-12);
            const Eigen::Vector2d grad(da, deriv_b);
            const double se_ed = std::sqrt(std::max(0.0, grad.dot(cov * grad)));
            edt.rows.push_back({100.0 * p, zp, ed, ed - zc * se_ed, ed + zc * se_ed});
            if (std::abs(p - 0.50) < 1e-6) ed50 = ed;
            if (std::abs(p - 0.90) < 1e-6) ed90 = ed;
        }

        PlotSpec pl;
        pl.key = "curve_plot";
        pl.title = "Probit Dose-Response Curve (ED50 = " + fmt_num(ed50, 4) + ")";
        pl.kind = PlotKind::Scatter;
        pl.x_label = cd->name;
        pl.y_label = "Probability of Response";
        PlotSeries obs;
        obs.name = "Observed";
        obs.kind = PlotKind::Scatter;
        for (Eigen::Index i = 0; i < N; ++i) {
            obs.x.push_back(xv[static_cast<size_t>(i)]);
            obs.y.push_back(rv[static_cast<size_t>(i)] / nv[static_cast<size_t>(i)]);
        }
        PlotSeries crv;
        crv.name = "Probit Curve";
        crv.kind = PlotKind::Line;
        const double xmin = X.col(1).minCoeff();
        const double xmax = X.col(1).maxCoeff();
        for (int g = 0; g <= 80; ++g) {
            const double gx = xmin + (xmax - xmin) * static_cast<double>(g) / 80.0;
            crv.x.push_back(gx);
            crv.y.push_back(normal_cdf(a + b * gx));
        }
        crv.show_line = true;
        crv.show_markers = false;
        pl.series.push_back(std::move(obs));
        pl.series.push_back(std::move(crv));
        pl.ref_lines.push_back({true, 0.5, "50%", "#DC2626", "dash"});

        ProcedureOutput out;
        out.procedure_id = "PROBIT";
        out.title = "Probit Analysis — " + cr->name + " vs. " + cd->name;
        out.scalars["intercept"] = a;
        out.scalars["slope"] = b;
        out.scalars["ed50"] = ed50;
        out.scalars["ed90"] = ed90;
        out.tables.push_back(std::move(ct));
        out.tables.push_back(std::move(edt));
        out.plots.push_back(std::move(pl));
        out.analysis_summary = out.title + ": ED50 = " + fmt_num(ed50, 4) + ", ED90 = " + fmt_num(ed90, 4);
        job.report_progress(1.0, "Done");
        return out;
    }
};

}  // namespace

void register_glm_procedures(ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<LogisticProcedure>());
    registry.register_procedure(std::make_shared<MultilogisticProcedure>());
    registry.register_procedure(std::make_shared<OrdinalregProcedure>());
    registry.register_procedure(std::make_shared<PoissonregProcedure>());
    registry.register_procedure(std::make_shared<NegbinregProcedure>());
    registry.register_procedure(std::make_shared<ZinbProcedure>());
    registry.register_procedure(std::make_shared<ProbitProcedure>());
}

}  // namespace st::proc::relate
