// =============================================================================
//  relate_glm.cpp — classification and dose-response models
//  (LOGISTIC, MULTILOGISTIC, ORDINALREG, PROBIT)
// =============================================================================

#include "relate_fit.hpp"

#include <memory>

namespace st::proc::relate {

using namespace st::engine;
using namespace st::math;

namespace {

std::vector<CellValue> wald_row(const std::string& name, double b, double se, double z, double p) {
    return {name, b, se, z, p};
}

const char* kSeparationWarning =
    "Complete or quasi-complete separation: a combination of predictors identifies a response class "
    "without error, so the maximum likelihood estimates are infinite. The coefficients, standard "
    "errors and P-values shown are not meaningful.";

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
        auto cxy_res = extract_class_xy(db, req, "Y", req.input_list("X"), 5,
                                        ClassOrder::NumericIfPossible);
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

        const GlmFit fit = fit_logistic(cxy.X, y, job);
        if (job.is_cancelled()) return cancelled_error();
        const std::vector<std::string> terms = with_constant(cxy.x_names);
        const Eigen::Index p = fit.beta.size();
        const double mcfadden = std::clamp(1.0 - fit.ll / fit.ll_null, 0.0, 1.0);

        TableOutput ct;
        ct.key = "coefficients";
        ct.title = "Estimated Parameters (Event = " + cxy.classes[1] + ")";
        ct.headers = {"Parameter", "Estimate", "Std. Error", "Wald z", "P-Value", "Odds Ratio",
                      "OR Lower " + fmt_num(conf, 3) + "%", "OR Upper " + fmt_num(conf, 3) + "%"};
        for (Eigen::Index j = 0; j < p; ++j) {
            const bool blank = fit.aliased[static_cast<size_t>(j)];
            const bool no_ratio = blank || j == 0;
            const double b = fit.beta(j);
            const double half = zc * fit.se(j);
            ct.rows.push_back({terms[static_cast<size_t>(j)], cell_unless(blank, b), cell_unless(blank, fit.se(j)),
                               cell_unless(blank, fit.z(j)), cell_unless(blank, fit.pval(j)),
                               cell_unless(no_ratio, std::exp(b)), cell_unless(no_ratio, std::exp(b - half)),
                               cell_unless(no_ratio, std::exp(b + half))});
        }

        const double lr_chi2 = std::max(0.0, fit.null_deviance - fit.deviance);
        const double df_model = static_cast<double>(fit.rank - 1);
        const double lr_p = upper_chi2_p(lr_chi2, df_model);

        std::vector<int> y_pred(static_cast<size_t>(n), 0);
        std::vector<std::string> pred_labels(static_cast<size_t>(n));
        for (Eigen::Index i = 0; i < n; ++i) {
            y_pred[static_cast<size_t>(i)] = (fit.fitted(i) >= cutoff) ? 1 : 0;
            pred_labels[static_cast<size_t>(i)] = cxy.classes[static_cast<size_t>(y_pred[static_cast<size_t>(i)])];
        }
        double acc = 0.0;
        TableOutput cm = make_confusion_table("classification", "Classification Table (cutoff = " + fmt_num(cutoff, 2) + ")",
                                              cxy.classes, cxy.y_idx, y_pred, acc);
        RocResult roc = compute_roc(cxy.y_idx, eigen_to_vec(fit.fitted));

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
            {"LR Df", static_cast<int64_t>(fit.rank - 1)},
            {"LR P-Value", lr_p},
            {"McFadden's Pseudo R² (%)", 100.0 * mcfadden},
            {"AIC", fit.aic},
            {"BIC", fit.bic},
            {"AUC (ROC)", roc.auc},
            {"Classification Accuracy (%)", 100.0 * acc},
            {"Converged", fit.converged && !fit.diverging ? std::string("Yes") : std::string("No")}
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
        out.scalars["mcfadden_r2"] = mcfadden;
        out.scalars["auc"] = roc.auc;
        out.scalars["accuracy"] = acc;
        out.scalars["aic"] = fit.aic;
        out.scalars["bic"] = fit.bic;
        out.scalars["converged"] = fit.converged && !fit.diverging ? 1.0 : 0.0;
        for (Eigen::Index j = 0; j < p; ++j) {
            if (!fit.aliased[static_cast<size_t>(j)]) out.scalars["beta_" + std::to_string(j)] = fit.beta(j);
        }
        append_fit_warnings(fit, terms, out.warnings);
        if (fit.diverging) out.warnings.push_back(kSeparationWarning);
        out.tables.push_back(std::move(ct));
        out.tables.push_back(std::move(sm));
        out.tables.push_back(std::move(cm));
        out.plots.push_back(std::move(rp));
        out.saveable_columns.push_back(make_saved_numeric("probability", "LOGIT_PROB", cxy.max_rows, cxy.rows, eigen_to_vec(fit.fitted)));
        out.saveable_columns.push_back(make_saved_text("predicted_class", "LOGIT_CLASS", cxy.max_rows, cxy.rows, pred_labels));
        out.analysis_summary = out.title + ": McFadden R² = " + fmt_num(100.0 * mcfadden, 4) +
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
                         "Fits a multinomial (softmax) logistic regression by maximum likelihood with standard errors, Wald tests, odds ratios, and a confusion matrix.",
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
            {"l2_reg", "L2 Regularization", OptionKind::Double, 0.0, 0.0, 1e6, true, {},
             "Ridge penalty on the slopes of the standardized predictors (0 = maximum likelihood)"},
            {"max_iter", "Max Iterations", OptionKind::Int, 100, 1, 5000, true, {}, "Newton iterations"}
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
        auto cxy_res = extract_class_xy(db, req, "Y", req.input_list("X"), 6, ClassOrder::NumericIfPossible);
        if (!cxy_res) return cxy_res.error();
        const auto& cxy = cxy_res.value();
        const Eigen::Index C = static_cast<Eigen::Index>(cxy.classes.size());
        if (C < 2) return invalid_argument("MULTILOGISTIC requires at least 2 classes.");
        const Eigen::Index n = cxy.X.rows();
        const Design d = make_design(cxy.X);
        const Eigen::Index r = d.rank;
        const Eigen::Index K = C - 1;
        if (r * K > 1500) {
            return invalid_argument("MULTILOGISTIC: " + std::to_string(C) + " classes need " + std::to_string(r * K) +
                                    " coefficients (limit 1500). Is " + cxy.y_name + " a class column?");
        }
        const double l2 = std::max(0.0, req.option_double("l2_reg", 0.0));
        const int max_iter = std::clamp(req.option_int("max_iter", 100), 1, 5000);

        // Class 0 is the reference; theta stacks the r coefficients of each other class.
        double ll = 0.0;
        const auto objective = [&](const Eigen::VectorXd& theta, Eigen::VectorXd* g, Eigen::MatrixXd* H) {
            const Eigen::Map<const Eigen::MatrixXd> W(theta.data(), r, K);
            const Eigen::MatrixXd eta = d.Z * W;
            Eigen::MatrixXd P(n, K);
            double nll = 0.0;
            for (Eigen::Index i = 0; i < n; ++i) {
                const double top = std::max(0.0, eta.row(i).maxCoeff());
                double total = std::exp(-top);
                for (Eigen::Index k = 0; k < K; ++k) {
                    P(i, k) = std::exp(eta(i, k) - top);
                    total += P(i, k);
                }
                P.row(i) /= total;
                const int yi = cxy.y_idx[static_cast<size_t>(i)];
                nll += top + std::log(total) - (yi > 0 ? eta(i, yi - 1) : 0.0);
            }
            const Eigen::MatrixXd slopes = W.bottomRows(r - 1);
            if (g) {
                ll = -nll;
                Eigen::MatrixXd R = P;
                for (Eigen::Index i = 0; i < n; ++i) {
                    const int yi = cxy.y_idx[static_cast<size_t>(i)];
                    if (yi > 0) R(i, yi - 1) -= 1.0;
                }
                Eigen::MatrixXd G = d.Z.transpose() * R;
                G.bottomRows(r - 1) += l2 * slopes;
                *g = Eigen::Map<const Eigen::VectorXd>(G.data(), G.size());
                H->resize(r * K, r * K);
                for (Eigen::Index k = 0; k < K; ++k) {
                    for (Eigen::Index m = 0; m <= k; ++m) {
                        Eigen::VectorXd w = -P.col(k).cwiseProduct(P.col(m));
                        if (m == k) w += P.col(k);
                        const Eigen::MatrixXd block = d.Z.transpose() * w.asDiagonal() * d.Z;
                        H->block(k * r, m * r, r, r) = block;
                        H->block(m * r, k * r, r, r) = block;
                    }
                    for (Eigen::Index j = 1; j < r; ++j) (*H)(k * r + j, k * r + j) += l2;
                }
            }
            return nll + 0.5 * l2 * slopes.squaredNorm();
        };
        const NewtonResult opt = newton_minimize(objective, Eigen::VectorXd::Zero(r * K), max_iter, job);
        if (job.is_cancelled()) return cancelled_error();
        const Eigen::MatrixXd cov = covariance_from_information(opt.hessian);

        const std::vector<std::string> terms = with_constant(cxy.x_names);
        TableOutput ct;
        ct.key = "coefficients";
        ct.title = "Multinomial Logit Coefficients (Reference = " + cxy.classes[0] + ")";
        ct.headers = {"Class", "Parameter", "Estimate", "Std. Error", "Wald z", "P-Value", "Odds Ratio"};
        ProcedureOutput out;
        GlmFit status;
        status.converged = opt.converged;
        status.aliased = d.aliased;
        for (Eigen::Index k = 0; k < K; ++k) {
            GlmFit part;
            const Eigen::MatrixXd cov_k = cov.block(k * r, k * r, r, r);
            part.beta = d.T * opt.theta.segment(k * r, r);
            part.cov = d.T * cov_k * d.T.transpose();
            part.aliased = d.aliased;
            fill_wald(part);
            for (Eigen::Index j = 0; j < r; ++j) {
                if (!(cov_k(j, j) < kDivergedSe * kDivergedSe)) status.diverging = true;
            }
            const std::string& cls = cxy.classes[static_cast<size_t>(k + 1)];
            for (Eigen::Index j = 0; j < part.beta.size(); ++j) {
                const bool blank = d.aliased[static_cast<size_t>(j)];
                ct.rows.push_back({cls, terms[static_cast<size_t>(j)], cell_unless(blank, part.beta(j)),
                                   cell_unless(blank, part.se(j)), cell_unless(blank, part.z(j)),
                                   cell_unless(blank, part.pval(j)),
                                   cell_unless(blank || j == 0, std::exp(part.beta(j)))});
                if (!blank) {
                    const std::string suffix = std::to_string(k + 1) + "_" + std::to_string(j);
                    out.scalars["beta_" + suffix] = part.beta(j);
                    out.scalars["se_" + suffix] = part.se(j);
                }
            }
        }
        if (l2 > 0.0) ct.footnotes.push_back("Penalized estimates: standard errors and P-values are approximate.");

        std::vector<int> y_pred(static_cast<size_t>(n), 0);
        std::vector<std::string> pred_labels(static_cast<size_t>(n));
        std::vector<double> counts(static_cast<size_t>(C), 0.0);
        for (int yi : cxy.y_idx) counts[static_cast<size_t>(yi)] += 1.0;
        double ll_null = 0.0;
        for (double cnt : counts) ll_null += cnt * std::log(cnt / static_cast<double>(n));
        const Eigen::MatrixXd eta = d.Z * Eigen::Map<const Eigen::MatrixXd>(opt.theta.data(), r, K);
        for (Eigen::Index i = 0; i < n; ++i) {
            Eigen::Index best = 0;
            const double top = eta.row(i).maxCoeff(&best);
            const size_t cls = top > 0.0 ? static_cast<size_t>(best + 1) : 0;
            y_pred[static_cast<size_t>(i)] = static_cast<int>(cls);
            pred_labels[static_cast<size_t>(i)] = cxy.classes[cls];
        }
        double acc = 0.0;
        TableOutput cm = make_confusion_table("classification", "Confusion Matrix", cxy.classes, cxy.y_idx, y_pred, acc);
        const double mcf = std::clamp(1.0 - ll / ll_null, 0.0, 1.0);
        const double lr = std::max(0.0, 2.0 * (ll - ll_null));
        const double lr_df = static_cast<double>((r - 1) * K);

        TableOutput sm;
        sm.key = "summary";
        sm.title = "Model Summary";
        sm.headers = {"Statistic", "Value"};
        sm.rows = {
            {"Observations", static_cast<int64_t>(n)},
            {"Classes", static_cast<int64_t>(C)},
            {"Log-Likelihood", ll},
            {"Null Log-Likelihood", ll_null},
            {"Likelihood Ratio Chi-Square", lr},
            {"LR Df", static_cast<int64_t>((r - 1) * K)},
            {"LR P-Value", l2 > 0.0 ? CellValue{std::monostate{}} : CellValue{upper_chi2_p(lr, lr_df)}},
            {"McFadden's Pseudo R² (%)", 100.0 * mcf},
            {"Classification Accuracy (%)", 100.0 * acc},
            {"AIC", 2.0 * static_cast<double>(r * K) - 2.0 * ll},
            {"Iterations", static_cast<int64_t>(opt.iterations)},
            {"Converged", status.converged && !status.diverging ? std::string("Yes") : std::string("No")}
        };

        out.procedure_id = "MULTILOGISTIC";
        out.title = "Multinomial Logistic Regression — " + cxy.y_name;
        out.scalars["accuracy"] = acc;
        out.scalars["log_likelihood"] = ll;
        out.scalars["mcfadden_r2"] = mcf;
        out.scalars["converged"] = status.converged && !status.diverging ? 1.0 : 0.0;
        append_fit_warnings(status, terms, out.warnings);
        if (status.diverging) out.warnings.push_back(kSeparationWarning);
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

// Level order given by the user: a JSON list, or text separated by '<' or ','.
std::vector<std::string> parse_level_order(const nlohmann::json& options) {
    std::vector<std::string> raw;
    const auto it = options.find("level_order");
    if (it == options.end() || it->is_null()) return raw;
    if (it->is_array()) {
        for (const auto& v : *it) raw.push_back(v.is_string() ? v.get<std::string>() : v.dump());
    } else {
        const std::string text = it->is_string() ? it->get<std::string>() : it->dump();
        const char sep = text.find('<') != std::string::npos ? '<' : ',';
        std::istringstream in(text);
        for (std::string part; std::getline(in, part, sep);) raw.push_back(part);
    }
    std::vector<std::string> out;
    for (std::string v : raw) {
        const auto first = v.find_first_not_of(" \t");
        if (first == std::string::npos) continue;
        v = v.substr(first, v.find_last_not_of(" \t") - first + 1);
        if (v.size() >= 2 && (v.front() == '"' || v.front() == '\'') && v.back() == v.front()) {
            v = v.substr(1, v.size() - 2);
        }
        out.push_back(std::move(v));
    }
    return out;
}

class OrdinalregProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("ORDINALREG", "Ordinal Logistic Regression", "Relate/Classification Models/Ordinal Logistic",
                         "Fits the proportional odds model logit P(Y <= k | X) = alpha_k - X*beta by maximum likelihood, with a selectable level order.",
                         {"ordinal", "proportional odds", "cumulative logit"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Ordered Response (Y)", InputKind::AnyColumn, true, "Ordinal category", ""},
            {"X", "Predictors (X)", InputKind::NumericColumnList, true, "Numeric predictors", ""}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"level_order", "Level Order (lowest < ... < highest)", OptionKind::String, "", 0.0, 0.0, false, {},
             "Levels of Y from lowest to highest, e.g. low < medium < high. Empty: numeric order, or order of first appearance for text"},
            {"confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.9, true, {}, "CI level"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"levels", "Level Order", OutputKind::Table, true, {}},
            {"coefficients", "Cutpoints & Slopes", OutputKind::Table, true, {}},
            {"classification", "Confusion Matrix", OutputKind::Table, true, {}},
            {"summary", "Model Summary", OutputKind::Table, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        auto cxy_res = extract_class_xy(db, req, "Y", req.input_list("X"), 6, ClassOrder::NumericOrAppearance);
        if (!cxy_res) return cxy_res.error();
        CompleteClassXY cxy = std::move(cxy_res).value();
        ProcedureOutput out;

        std::string order_source = cxy.numeric_classes ? "numeric order" : "order of first appearance";
        if (const auto wanted = parse_level_order(req.options); !wanted.empty()) {
            std::vector<std::string> classes, absent;
            std::vector<int> new_index(cxy.classes.size(), -1);
            for (const auto& level : wanted) {
                auto it = std::find(cxy.classes.begin(), cxy.classes.end(), level);
                if (it == cxy.classes.end() && std::isfinite(label_value(level))) {
                    it = std::find_if(cxy.classes.begin(), cxy.classes.end(),
                                      [&](const std::string& c) { return label_value(c) == label_value(level); });
                }
                if (it == cxy.classes.end()) {
                    absent.push_back(level);
                    continue;
                }
                const auto old = static_cast<size_t>(it - cxy.classes.begin());
                if (new_index[old] >= 0) return invalid_argument("level_order lists \"" + level + "\" twice.");
                new_index[old] = static_cast<int>(classes.size());
                classes.push_back(*it);
            }
            std::vector<std::string> unlisted;
            for (size_t c = 0; c < cxy.classes.size(); ++c) {
                if (new_index[c] < 0) unlisted.push_back(cxy.classes[c]);
            }
            if (!unlisted.empty()) {
                return invalid_argument("level_order does not list these levels of " + cxy.y_name + ": " +
                                        join_names(unlisted) + ".");
            }
            if (!absent.empty()) {
                out.warnings.push_back("Levels in level_order without data were ignored: " + join_names(absent) + ".");
            }
            for (int& y : cxy.y_idx) y = new_index[static_cast<size_t>(y)];
            cxy.classes = std::move(classes);
            order_source = "as specified";
        } else if (!cxy.numeric_classes) {
            out.warnings.push_back("The levels of " + cxy.y_name +
                                   " are text, so they were ordered by first appearance: " +
                                   join_names(cxy.classes, 20) +
                                   ". Set level_order if this is not the meaningful order.");
        }

        const int C = static_cast<int>(cxy.classes.size());
        if (C < 2) return invalid_argument("ORDINALREG requires at least 2 ordered categories.");
        if (C > 200) {
            return invalid_argument("ORDINALREG: " + cxy.y_name + " has " + std::to_string(C) +
                                    " levels (limit 200). It looks like a quantitative variable.");
        }
        const Eigen::Index n = cxy.X.rows();
        const Eigen::Index K = C - 1;
        const Design d = make_design(cxy.X);
        const Eigen::Index r = d.rank - 1;  // slopes; the cutpoints replace the intercept
        const Eigen::MatrixXd Z = d.Z.rightCols(r);

        // theta = (alpha_1 .. alpha_K, slopes). The probability of level j is F(hi) - F(lo)
        // with hi = alpha_j - x'b, lo = alpha_{j-1} - x'b and F logistic. In logs:
        //   hi + ln(1 - exp(lo - hi)) - ln(1 + exp(hi)) - ln(1 + exp(lo)).
        const auto objective = [&](const Eigen::VectorXd& theta, Eigen::VectorXd* g, Eigen::MatrixXd* H) {
            const double inf = std::numeric_limits<double>::infinity();
            for (Eigen::Index k = 1; k < K; ++k) {
                if (!(theta(k) > theta(k - 1))) return inf;
            }
            const Eigen::VectorXd xb = Z * theta.tail(r);
            double nll = 0.0;
            if (g) {
                g->setZero(K + r);
                H->setZero(K + r, K + r);
            }
            Eigen::VectorXd slope = Eigen::VectorXd::Zero(n);    // d nll / d xb
            Eigen::VectorXd curve = Eigen::VectorXd::Zero(n);    // second derivative
            Eigen::MatrixXd cross = Eigen::MatrixXd::Zero(n, g ? K : 0);
            for (Eigen::Index i = 0; i < n; ++i) {
                const int y = cxy.y_idx[static_cast<size_t>(i)];
                const bool has_hi = y < K;
                const bool has_lo = y > 0;
                const double hi = has_hi ? theta(y) - xb(i) : 0.0;
                const double lo = has_lo ? theta(y - 1) - xb(i) : 0.0;
                double g_hi = 0.0, g_lo = 0.0, h_hh = 0.0, h_ll = 0.0, h_hl = 0.0;
                if (has_hi) {
                    nll += log1p_exp(-hi);
                    g_hi = -sigmoid(-hi);
                    h_hh = sigmoid(hi) * sigmoid(-hi);
                }
                if (has_lo) {
                    nll += log1p_exp(lo);
                    g_lo = sigmoid(lo);
                    h_ll = sigmoid(lo) * sigmoid(-lo);
                }
                if (has_hi && has_lo) {
                    const double gap = -std::expm1(lo - hi);  // 1 - exp(-(hi - lo))
                    const double e = 1.0 - gap;
                    nll -= std::log(gap);
                    g_hi -= e / gap;
                    g_lo += e / gap;
                    const double q = e / (gap * gap);
                    h_hh += q;
                    h_ll += q;
                    h_hl = -q;
                }
                if (!g) continue;
                if (has_hi) {
                    (*g)(y) += g_hi;
                    (*H)(y, y) += h_hh;
                    cross(i, y) = -(h_hh + h_hl);
                }
                if (has_lo) {
                    (*g)(y - 1) += g_lo;
                    (*H)(y - 1, y - 1) += h_ll;
                    cross(i, y - 1) = -(h_ll + h_hl);
                }
                if (has_hi && has_lo) {
                    (*H)(y, y - 1) += h_hl;
                    (*H)(y - 1, y) += h_hl;
                }
                slope(i) = -(g_hi + g_lo);
                curve(i) = h_hh + h_ll + 2.0 * h_hl;
            }
            if (g) {
                g->tail(r) = Z.transpose() * slope;
                H->bottomRightCorner(r, r) = Z.transpose() * curve.asDiagonal() * Z;
                H->bottomLeftCorner(r, K) = Z.transpose() * cross;
                H->topRightCorner(K, r) = H->bottomLeftCorner(r, K).transpose();
            }
            return nll;
        };

        std::vector<double> counts(static_cast<size_t>(C), 0.0);
        for (int yi : cxy.y_idx) counts[static_cast<size_t>(yi)] += 1.0;
        Eigen::VectorXd start = Eigen::VectorXd::Zero(K + r);
        double cum = 0.0;
        for (Eigen::Index k = 0; k < K; ++k) {
            cum += counts[static_cast<size_t>(k)];
            start(k) = std::log(cum / (static_cast<double>(n) - cum));
        }
        const NewtonResult opt = newton_minimize(objective, start, 200, job);
        if (job.is_cancelled()) return cancelled_error();
        const Eigen::MatrixXd cov_z = covariance_from_information(opt.hessian);

        // Back to original units: x'beta absorbs sum(mean/sd * b), which moves the cutpoints.
        const Eigen::Index k_x = cxy.X.cols();
        Eigen::MatrixXd T = Eigen::MatrixXd::Zero(K + k_x, K + r);
        T.topLeftCorner(K, K).setIdentity();
        for (Eigen::Index j = 0; j < r; ++j) {
            T.block(0, K + j, K, 1).setConstant(d.center(j) / d.scale(j));
            T(K + d.kept[static_cast<size_t>(j)], K + j) = 1.0 / d.scale(j);
        }
        GlmFit fit;
        fit.beta = T * opt.theta;
        fit.cov = T * cov_z * T.transpose();
        fit.aliased.assign(static_cast<size_t>(K), false);
        fit.aliased.insert(fit.aliased.end(), d.aliased.begin() + 1, d.aliased.end());
        fit.converged = opt.converged;
        for (Eigen::Index j = 0; j < K + r; ++j) {
            if (!(cov_z(j, j) < kDivergedSe * kDivergedSe)) fit.diverging = true;
        }
        fill_wald(fit);

        const double ll_fit = -opt.value;
        std::vector<int> y_pred(static_cast<size_t>(n), 0);
        const Eigen::VectorXd xb = Z * opt.theta.tail(r);
        for (Eigen::Index i = 0; i < n; ++i) {
            double best_p = -1.0;
            for (int c = 0; c < C; ++c) {
                const double p_hi = (c < K) ? sigmoid(opt.theta(c) - xb(i)) : 1.0;
                const double p_lo = (c > 0) ? sigmoid(opt.theta(c - 1) - xb(i)) : 0.0;
                if (p_hi - p_lo > best_p) {
                    best_p = p_hi - p_lo;
                    y_pred[static_cast<size_t>(i)] = c;
                }
            }
        }
        double ll_null = 0.0;
        for (double cnt : counts) ll_null += cnt * std::log(cnt / static_cast<double>(n));
        const double mcf = std::clamp(1.0 - ll_fit / ll_null, 0.0, 1.0);
        const double lr = std::max(0.0, 2.0 * (ll_fit - ll_null));
        double acc = 0.0;
        TableOutput cm = make_confusion_table("classification", "Confusion Matrix", cxy.classes, cxy.y_idx, y_pred, acc);

        TableOutput lt;
        lt.key = "levels";
        lt.title = "Level Order of " + cxy.y_name + " (" + order_source + ")";
        lt.headers = {"Rank", "Level", "Count"};
        for (int c = 0; c < C; ++c) {
            lt.rows.push_back({static_cast<int64_t>(c + 1), cxy.classes[static_cast<size_t>(c)],
                               static_cast<int64_t>(counts[static_cast<size_t>(c)])});
        }

        const double conf = req.option_double("confidence", 95.0);
        const double zc = z_crit(conf);
        TableOutput ct;
        ct.key = "coefficients";
        ct.title = "Proportional Odds Estimates: logit P(Y <= k) = cutpoint(k) - x'b";
        ct.headers = {"Parameter", "Estimate", "Std. Error", "Wald z", "P-Value", "Odds Ratio",
                      "OR Lower " + fmt_num(conf, 3) + "%", "OR Upper " + fmt_num(conf, 3) + "%"};
        std::vector<std::string> terms;
        for (Eigen::Index k = 0; k < K; ++k) {
            terms.push_back("Cutpoint (" + cxy.classes[static_cast<size_t>(k)] + "|" + cxy.classes[static_cast<size_t>(k + 1)] + ")");
        }
        terms.insert(terms.end(), cxy.x_names.begin(), cxy.x_names.end());
        for (Eigen::Index j = 0; j < fit.beta.size(); ++j) {
            const bool blank = fit.aliased[static_cast<size_t>(j)];
            const bool no_ratio = blank || j < K;
            const double half = zc * fit.se(j);
            ct.rows.push_back({terms[static_cast<size_t>(j)], cell_unless(blank, fit.beta(j)), cell_unless(blank, fit.se(j)),
                               cell_unless(blank, fit.z(j)), cell_unless(blank, fit.pval(j)),
                               cell_unless(no_ratio, std::exp(fit.beta(j))),
                               cell_unless(no_ratio, std::exp(fit.beta(j) - half)),
                               cell_unless(no_ratio, std::exp(fit.beta(j) + half))});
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
            {"Residual Deviance", -2.0 * ll_fit},
            {"Likelihood Ratio Chi-Square", lr},
            {"LR P-Value", upper_chi2_p(lr, static_cast<double>(r))},
            {"McFadden's Pseudo R² (%)", 100.0 * mcf},
            {"Classification Accuracy (%)", 100.0 * acc},
            {"AIC", 2.0 * static_cast<double>(K + r) - 2.0 * ll_fit},
            {"Converged", fit.converged && !fit.diverging ? std::string("Yes") : std::string("No")}
        };

        out.procedure_id = "ORDINALREG";
        out.title = "Ordinal Logistic Regression — " + cxy.y_name;
        out.scalars["log_likelihood"] = ll_fit;
        out.scalars["mcfadden_r2"] = mcf;
        out.scalars["accuracy"] = acc;
        out.scalars["converged"] = fit.converged && !fit.diverging ? 1.0 : 0.0;
        for (Eigen::Index j = 0; j < k_x; ++j) {
            if (fit.aliased[static_cast<size_t>(K + j)]) continue;
            out.scalars["beta_" + std::to_string(j + 1)] = fit.beta(K + j);
            out.scalars["se_" + std::to_string(j + 1)] = fit.se(K + j);
        }
        for (Eigen::Index k = 0; k < K; ++k) out.scalars["cutpoint_" + std::to_string(k + 1)] = fit.beta(k);
        append_fit_warnings(fit, terms, out.warnings);
        if (fit.diverging) out.warnings.push_back(kSeparationWarning);
        out.tables.push_back(std::move(lt));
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
// 19. PROBIT — Probit Dose-Response Regression
// =============================================================================

// ln of the standard normal CDF, accurate in the far lower tail.
double log_normal_cdf(double x) {
    if (x > -30.0) return x > 5.0 ? std::log1p(-normal_cdf(-x)) : std::log(normal_cdf(x));
    const double i2 = 1.0 / (x * x);
    return -0.5 * x * x - std::log(-x) - 0.5 * std::log(2.0 * kPi) + std::log1p(-i2 * (1.0 - 3.0 * i2));
}

class ProbitProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("PROBIT", "Probit Analysis", "Relate/Classification Models/Probit Analysis",
                         "Fits a probit dose-response regression by maximum likelihood and estimates ED50/LD50, ED90 and other effective doses with delta-method confidence limits.",
                         {"probit", "dose-response", "ED50", "LD50", "bioassay"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Dose", "Dose / Stimulus (X)", InputKind::NumericColumn, true, "Dose level", ""},
            {"Response", "Response Count, Proportion or 0/1", InputKind::NumericColumn, true,
             "With Total: number or proportion responding. Without: 0 or 1", ""},
            {"Total", "Total Tested (n, optional)", InputKind::NumericColumn, false, "Number tested at each dose", ""}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"log_dose", "Use Log10(Dose)", OptionKind::Bool, false, 0.0, 0.0, false, {},
             "Fit against log10(dose); effective doses are reported in dose units"},
            {"confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.9, true, {}, "CI level"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"coefficients", "Probit Parameters", OutputKind::Table, true, {}},
            {"deviance", "Analysis of Deviance", OutputKind::Table, true, {}},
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
        const st::model::Column* ct_col = nullptr;
        if (const std::string tot_name = req.input_str("Total"); !tot_name.empty()) {
            auto t_res = get_col(db, tot_name, "Total");
            if (!t_res) return t_res.error();
            ct_col = t_res.value();
        }
        const bool log_dose = req.option_bool("log_dose", false);

        std::vector<double> dose, resp, total;
        std::vector<size_t> rows;
        for (size_t i = 0; i < std::min(cd->size(), cr->size()); ++i) {
            if (req.is_row_excluded(i)) continue;
            const double x = cd->as_double(i);
            const double y = cr->as_double(i);
            const double nn = ct_col ? ct_col->as_double(i) : 1.0;
            if (!st::core::is_finite_data(x) || !st::core::is_finite_data(y) || !st::core::is_finite_data(nn)) continue;
            if (nn < 0.0) {
                return invalid_argument("PROBIT: " + ct_col->name + " is negative in row " + std::to_string(i + 1) + ".");
            }
            if (nn == 0.0) continue;
            if (log_dose && !(x > 0.0)) {
                return invalid_argument("PROBIT: log10(dose) needs positive doses; row " + std::to_string(i + 1) +
                                        " has " + fmt_num(x, 6) + ".");
            }
            dose.push_back(x);
            resp.push_back(y);
            total.push_back(nn);
            rows.push_back(i);
        }
        const Eigen::Index N = static_cast<Eigen::Index>(dose.size());
        if (N < 3) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "PROBIT requires at least 3 valid observations.");
        }
        // With totals, the response may be a proportion: all values within 0..1, some fractional.
        const bool proportions =
            ct_col && std::all_of(resp.begin(), resp.end(), [](double v) { return v >= 0.0 && v <= 1.0; }) &&
            std::any_of(resp.begin(), resp.end(), [](double v) { return v > 0.0 && v < 1.0; });
        for (size_t i = 0; i < resp.size(); ++i) {
            const std::string where = " in row " + std::to_string(rows[i] + 1);
            if (proportions) {
                resp[i] *= total[i];
            } else if (!ct_col && resp[i] != 0.0 && resp[i] != 1.0) {
                return invalid_argument("PROBIT: " + cr->name + " is " + fmt_num(resp[i], 6) + where +
                                        ". Without a Total column the response must be 0 or 1.");
            } else if (resp[i] < 0.0 || resp[i] > total[i]) {
                return invalid_argument("PROBIT: " + cr->name + " is " + fmt_num(resp[i], 6) + where +
                                        ", outside 0 to the total of " + fmt_num(total[i], 6) + ".");
            }
        }
        const Eigen::VectorXd r_vec = vec_to_eigen(resp);
        const Eigen::VectorXd n_vec = vec_to_eigen(total);
        const double events = r_vec.sum();
        const double trials = n_vec.sum();
        if (events <= 0.0 || events >= trials) {
            return invalid_argument(std::string("PROBIT: ") + (events <= 0.0 ? "nobody" : "everybody") +
                                    " responded, so no dose-response curve can be fitted.");
        }

        Eigen::MatrixXd x(N, 1);
        for (Eigen::Index i = 0; i < N; ++i) {
            const double v = dose[static_cast<size_t>(i)];
            x(i, 0) = log_dose ? std::log10(v) : v;
        }
        const Design d = make_design(x);
        if (d.rank < 2) {
            return invalid_argument("PROBIT: " + cd->name + " is constant, so no dose-response curve can be fitted.");
        }

        const auto objective = [&](const Eigen::VectorXd& theta, Eigen::VectorXd* g, Eigen::MatrixXd* H) {
            const Eigen::VectorXd eta = d.Z * theta;
            Eigen::VectorXd slope(N), curve(N);
            double nll = 0.0;
            for (Eigen::Index i = 0; i < N; ++i) {
                const double e = eta(i);
                const double yes = r_vec(i);
                const double no = n_vec(i) - yes;
                const double log_p = log_normal_cdf(e);
                const double log_q = log_normal_cdf(-e);
                if (yes > 0.0) nll -= yes * log_p;
                if (no > 0.0) nll -= no * log_q;
                const double log_pdf = -0.5 * e * e - 0.5 * std::log(2.0 * kPi);
                const double up = std::exp(log_pdf - log_p);
                const double down = std::exp(log_pdf - log_q);
                slope(i) = -yes * up + no * down;
                curve(i) = yes * up * (up + e) + no * down * (down - e);
            }
            if (g) {
                *g = d.Z.transpose() * slope;
                *H = d.Z.transpose() * curve.asDiagonal() * d.Z;
            }
            return nll;
        };
        Eigen::VectorXd start(2);
        start << normal_quantile(events / trials), 0.0;
        const NewtonResult opt = newton_minimize(objective, start, 200, job);
        if (job.is_cancelled()) return cancelled_error();

        // Standard errors from the expected information, as in a generalized linear model.
        const Eigen::VectorXd eta = d.Z * opt.theta;
        Eigen::VectorXd info(N);
        for (Eigen::Index i = 0; i < N; ++i) {
            info(i) = n_vec(i) * std::exp(-eta(i) * eta(i) - std::log(2.0 * kPi) - log_normal_cdf(eta(i)) -
                                          log_normal_cdf(-eta(i)));
        }
        const Eigen::MatrixXd cov_z =
            covariance_from_information(d.Z.transpose() * info.asDiagonal() * d.Z);
        GlmFit fit;
        fit.converged = opt.converged;
        fit.beta = d.T * opt.theta;
        fit.cov = d.T * cov_z * d.T.transpose();
        fit.aliased = d.aliased;
        fit.diverging = !(cov_z(0, 0) < kDivergedSe * kDivergedSe) || !(cov_z(1, 1) < kDivergedSe * kDivergedSe);
        fill_wald(fit);

        const double conf = req.option_double("confidence", 95.0);
        const double zc = z_crit(conf);
        const double a = fit.beta(0);
        const double b = fit.beta(1);

        ProcedureOutput out;
        TableOutput ct;
        ct.key = "coefficients";
        ct.title = "Probit Regression Parameters";
        ct.headers = {"Parameter", "Estimate", "Std. Error", "Wald z", "P-Value"};
        ct.rows.push_back(wald_row("Intercept", a, fit.se(0), fit.z(0), fit.pval(0)));
        ct.rows.push_back(wald_row(std::string("Slope (") + (log_dose ? "log10 " : "") + cd->name + ")", b, fit.se(1),
                                   fit.z(1), fit.pval(1)));

        // Deviances relative to the saturated model.
        double ll_sat = 0.0;
        for (Eigen::Index i = 0; i < N; ++i) {
            const double yes = r_vec(i);
            const double no = n_vec(i) - yes;
            if (yes > 0.0) ll_sat += yes * std::log(yes / n_vec(i));
            if (no > 0.0) ll_sat += no * std::log(no / n_vec(i));
        }
        const double ll_null = events * std::log(events / trials) + (trials - events) * std::log1p(-events / trials);
        const double dev_total = std::max(0.0, 2.0 * (ll_sat - ll_null));
        const double dev_resid = std::max(0.0, 2.0 * (ll_sat + opt.value));
        const double dev_model = std::max(0.0, dev_total - dev_resid);
        const double pct = 100.0 * dev_model / dev_total;
        const double pct_adj = 100.0 * (dev_model - 4.0) / dev_total;  // 2p with p = 2 coefficients
        TableOutput dt;
        dt.key = "deviance";
        dt.title = "Analysis of Deviance";
        dt.headers = {"Source", "Deviance", "Df", "P-Value"};
        dt.rows = {
            {"Model", dev_model, int64_t{1}, upper_chi2_p(dev_model, 1.0)},
            {"Residual", dev_resid, static_cast<int64_t>(N - 2),
             ct_col ? CellValue{upper_chi2_p(dev_resid, static_cast<double>(N - 2))} : CellValue{std::monostate{}}},
            {"Total (corr.)", dev_total, static_cast<int64_t>(N - 1), std::monostate{}}
        };
        dt.footnotes = {"Percentage of deviance explained by model = " + fmt_num(pct, 6),
                        "Adjusted percentage = " + fmt_num(pct_adj, 6)};
        if (!ct_col) dt.footnotes.push_back("The residual deviance of 0/1 data does not measure lack of fit.");

        // Effective doses. The delta method is applied on the scale the model was fitted on, in
        // the standardised parametrisation, where the estimates are nearly uncorrelated.
        TableOutput edt;
        edt.key = "ed_table";
        edt.title = "Effective Dose (ED) Estimates";
        edt.headers = {"Probability (%)", "Probit (z)", "ED Estimate",
                       "Lower " + fmt_num(conf, 3) + "% CI", "Upper " + fmt_num(conf, 3) + "% CI"};
        const double t0 = opt.theta(0);
        const double t1 = opt.theta(1);
        const auto to_dose = [&](double z_scale) {
            const double v = d.center(0) + d.scale(0) * z_scale;
            return log_dose ? std::pow(10.0, v) : v;
        };
        double ed50 = 0.0, ed90 = 0.0;
        for (double p : {0.10, 0.25, 0.50, 0.75, 0.90, 0.95}) {
            const double zp = normal_quantile(p);
            const double zd = (zp - t0) / t1;
            const Eigen::Vector2d grad(-1.0 / t1, -zd / t1);
            const double half = zc * std::sqrt(std::max(0.0, grad.dot(cov_z * grad)));
            edt.rows.push_back({100.0 * p, zp, to_dose(zd), to_dose(zd - half), to_dose(zd + half)});
            if (p == 0.50) ed50 = to_dose(zd);
            if (p == 0.90) ed90 = to_dose(zd);
        }
        if (!(fit.pval(1) < 0.05)) {
            out.warnings.push_back("The slope is not significantly different from 0, so the effective doses are "
                                   "extrapolations without support in the data.");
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
        for (size_t i = 0; i < dose.size(); ++i) {
            obs.x.push_back(dose[i]);
            obs.y.push_back(resp[i] / total[i]);
        }
        PlotSeries crv;
        crv.name = "Probit Curve";
        crv.kind = PlotKind::Line;
        const double zmin = d.Z.col(1).minCoeff();
        const double zmax = d.Z.col(1).maxCoeff();
        for (int g = 0; g <= 80; ++g) {
            const double gz = zmin + (zmax - zmin) * static_cast<double>(g) / 80.0;
            crv.x.push_back(to_dose(gz));
            crv.y.push_back(normal_cdf(t0 + t1 * gz));
        }
        crv.show_line = true;
        crv.show_markers = false;
        pl.series.push_back(std::move(obs));
        pl.series.push_back(std::move(crv));
        pl.ref_lines.push_back({true, 0.5, "50%", "#DC2626", "dash"});

        out.procedure_id = "PROBIT";
        out.title = "Probit Analysis — " + cr->name + " vs. " + cd->name;
        out.scalars["intercept"] = a;
        out.scalars["slope"] = b;
        out.scalars["ed50"] = ed50;
        out.scalars["ed90"] = ed90;
        out.scalars["deviance_explained_pct"] = pct;
        out.scalars["residual_deviance"] = dev_resid;
        out.scalars["converged"] = fit.converged && !fit.diverging ? 1.0 : 0.0;
        append_fit_warnings(fit, {"Intercept", cd->name}, out.warnings);
        if (fit.diverging) out.warnings.push_back(kSeparationWarning);
        out.tables.push_back(std::move(ct));
        out.tables.push_back(std::move(dt));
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
    registry.register_procedure(std::make_shared<ProbitProcedure>());
}

}  // namespace st::proc::relate
