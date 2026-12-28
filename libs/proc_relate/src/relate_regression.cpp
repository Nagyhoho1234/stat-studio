// =============================================================================
//  relate_regression.cpp — 12 Regression procedures (SREG..QUANTILEREG)
// =============================================================================

#include "relate_common.hpp"

#include <functional>
#include <memory>

namespace st::proc::relate {

using namespace st::engine;
using namespace st::math;

namespace {

// -----------------------------------------------------------------------------
// Helper: SREG curvilinear transforms
// -----------------------------------------------------------------------------
struct SregModelSpec {
    std::string id;
    std::string name;
    std::string formula;
    std::function<bool(double, double)> valid;
    std::function<double(double)> tx;
    std::function<double(double)> ty;
    std::function<double(double)> inv_ty;
    std::function<double(double, double, double)> predict;
};

std::vector<SregModelSpec> build_sreg_models() {
    auto always = [](double, double) { return true; };
    auto xpos = [](double x, double) { return x > 0.0; };
    auto ypos = [](double, double y) { return y > 0.0; };
    auto bothpos = [](double x, double y) { return x > 0.0 && y > 0.0; };
    auto xnz = [](double x, double) { return std::abs(x) > 1e-12; };
    auto ynz = [](double, double y) { return std::abs(y) > 1e-12; };
    auto bothnz = [](double x, double y) { return std::abs(x) > 1e-12 && std::abs(y) > 1e-12; };
    auto xnn = [](double x, double) { return x >= 0.0; };
    auto ynn = [](double, double y) { return y >= 0.0; };
    auto bothnn = [](double x, double y) { return x >= 0.0 && y >= 0.0; };
    auto xnn_ypos = [](double x, double y) { return x >= 0.0 && y > 0.0; };
    auto xnn_ynz = [](double x, double y) { return x >= 0.0 && std::abs(y) > 1e-12; };
    auto xpos_ynn = [](double x, double y) { return x > 0.0 && y >= 0.0; };
    auto xnz_ynn = [](double x, double y) { return std::abs(x) > 1e-12 && y >= 0.0; };
    auto xnz_ypos = [](double x, double y) { return std::abs(x) > 1e-12 && y > 0.0; };
    auto xpos_ynz = [](double x, double y) { return x > 0.0 && std::abs(y) > 1e-12; };
    auto id_fn = [](double v) { return v; };

    return {
        {"linear", "Linear", "Y = a + b*X", always, id_fn, id_fn, id_fn,
         [](double a, double b, double x) { return a + b * x; }},
        {"exponential", "Exponential", "Y = exp(a + b*X)", ypos, id_fn,
         [](double y) { return std::log(y); }, [](double z) { return std::exp(z); },
         [](double a, double b, double x) { return std::exp(a + b * x); }},
        {"multiplicative", "Multiplicative (Power)", "Y = exp(a) * X^b", bothpos,
         [](double x) { return std::log(x); }, [](double y) { return std::log(y); },
         [](double z) { return std::exp(z); },
         [](double a, double b, double x) { return x > 0.0 ? std::exp(a + b * std::log(x)) : std::numeric_limits<double>::quiet_NaN(); }},
        {"logarithmic_x", "Logarithmic-X", "Y = a + b*ln(X)", xpos,
         [](double x) { return std::log(x); }, id_fn, id_fn,
         [](double a, double b, double x) { return x > 0.0 ? a + b * std::log(x) : std::numeric_limits<double>::quiet_NaN(); }},
        {"reciprocal_x", "Reciprocal-X", "Y = a + b/X", xnz,
         [](double x) { return 1.0 / x; }, id_fn, id_fn,
         [](double a, double b, double x) { return std::abs(x) > 1e-12 ? a + b / x : std::numeric_limits<double>::quiet_NaN(); }},
        {"reciprocal_y", "Reciprocal-Y", "Y = 1/(a + b*X)", ynz, id_fn,
         [](double y) { return 1.0 / y; }, [](double z) { return std::abs(z) > 1e-12 ? 1.0 / z : std::numeric_limits<double>::quiet_NaN(); },
         [](double a, double b, double x) { double d = a + b * x; return std::abs(d) > 1e-12 ? 1.0 / d : std::numeric_limits<double>::quiet_NaN(); }},
        {"double_reciprocal", "Double Reciprocal", "Y = 1/(a + b/X)", bothnz,
         [](double x) { return 1.0 / x; }, [](double y) { return 1.0 / y; },
         [](double z) { return std::abs(z) > 1e-12 ? 1.0 / z : std::numeric_limits<double>::quiet_NaN(); },
         [](double a, double b, double x) { double d = (std::abs(x) > 1e-12) ? (a + b / x) : 0.0; return std::abs(d) > 1e-12 ? 1.0 / d : std::numeric_limits<double>::quiet_NaN(); }},
        {"sqrt_x", "Square Root-X", "Y = a + b*sqrt(X)", xnn,
         [](double x) { return std::sqrt(x); }, id_fn, id_fn,
         [](double a, double b, double x) { return x >= 0.0 ? a + b * std::sqrt(x) : std::numeric_limits<double>::quiet_NaN(); }},
        {"sqrt_y", "Square Root-Y", "Y = (a + b*X)^2", ynn, id_fn,
         [](double y) { return std::sqrt(y); }, [](double z) { return z * z; },
         [](double a, double b, double x) { double z = a + b * x; return z * z; }},
        {"double_sqrt", "Double Square Root", "Y = (a + b*sqrt(X))^2", bothnn,
         [](double x) { return std::sqrt(x); }, [](double y) { return std::sqrt(y); },
         [](double z) { return z * z; },
         [](double a, double b, double x) { double z = x >= 0.0 ? (a + b * std::sqrt(x)) : 0.0; return z * z; }},
        {"scurve", "S-Curve", "Y = exp(a + b/X)", xnz_ypos,
         [](double x) { return 1.0 / x; }, [](double y) { return std::log(y); },
         [](double z) { return std::exp(z); },
         [](double a, double b, double x) { return std::abs(x) > 1e-12 ? std::exp(a + b / x) : std::numeric_limits<double>::quiet_NaN(); }},
        {"log_y_sqrt_x", "Log-Y Square Root-X", "Y = exp(a + b*sqrt(X))", xnn_ypos,
         [](double x) { return std::sqrt(x); }, [](double y) { return std::log(y); },
         [](double z) { return std::exp(z); },
         [](double a, double b, double x) { return x >= 0.0 ? std::exp(a + b * std::sqrt(x)) : std::numeric_limits<double>::quiet_NaN(); }},
        {"sqrt_y_log_x", "Square Root-Y Log-X", "Y = (a + b*ln(X))^2", xpos_ynn,
         [](double x) { return std::log(x); }, [](double y) { return std::sqrt(y); },
         [](double z) { return z * z; },
         [](double a, double b, double x) { if (x <= 0.0) return std::numeric_limits<double>::quiet_NaN(); double z = a + b * std::log(x); return z * z; }},
        {"sqrt_y_recip_x", "Square Root-Y Reciprocal-X", "Y = (a + b/X)^2", xnz_ynn,
         [](double x) { return 1.0 / x; }, [](double y) { return std::sqrt(y); },
         [](double z) { return z * z; },
         [](double a, double b, double x) { if (std::abs(x) <= 1e-12) return std::numeric_limits<double>::quiet_NaN(); double z = a + b / x; return z * z; }},
        {"recip_y_sqrt_x", "Reciprocal-Y Square Root-X", "Y = 1/(a + b*sqrt(X))", xnn_ynz,
         [](double x) { return std::sqrt(x); }, [](double y) { return 1.0 / y; },
         [](double z) { return std::abs(z) > 1e-12 ? 1.0 / z : std::numeric_limits<double>::quiet_NaN(); },
         [](double a, double b, double x) { if (x < 0.0) return std::numeric_limits<double>::quiet_NaN(); double d = a + b * std::sqrt(x); return std::abs(d) > 1e-12 ? 1.0 / d : std::numeric_limits<double>::quiet_NaN(); }},
        {"recip_y_log_x", "Reciprocal-Y Log-X", "Y = 1/(a + b*ln(X))", xpos_ynz,
         [](double x) { return std::log(x); }, [](double y) { return 1.0 / y; },
         [](double z) { return std::abs(z) > 1e-12 ? 1.0 / z : std::numeric_limits<double>::quiet_NaN(); },
         [](double a, double b, double x) { if (x <= 0.0) return std::numeric_limits<double>::quiet_NaN(); double d = a + b * std::log(x); return std::abs(d) > 1e-12 ? 1.0 / d : std::numeric_limits<double>::quiet_NaN(); }},
        {"log_y_sq_x", "Log-Y Square-X", "Y = exp(a + b*X^2)", ypos,
         [](double x) { return x * x; }, [](double y) { return std::log(y); },
         [](double z) { return std::exp(z); },
         [](double a, double b, double x) { return std::exp(a + b * x * x); }},
        {"square_x", "Square-X", "Y = a + b*X^2", always,
         [](double x) { return x * x; }, id_fn, id_fn,
         [](double a, double b, double x) { return a + b * x * x; }}
    };
}

// =============================================================================
// 1. SREG — Simple Regression
// =============================================================================
class SregProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("SREG", "Simple Regression", "Relate/One Factor/Simple Regression",
                         "Fits simple linear and 18 curvilinear regression models with comparison table, ANOVA, predictions, and diagnostics.",
                         {"regression", "linear", "curvilinear", "correlation"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Dependent Variable (Y)", InputKind::NumericColumn, true, "Response variable", ""},
            {"X", "Independent Variable (X)", InputKind::NumericColumn, true, "Predictor variable", ""}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"model", "Model Transform", OptionKind::Enum, "linear", 0, 0, false,
             {"linear", "exponential", "multiplicative", "logarithmic_x", "reciprocal_x",
              "reciprocal_y", "double_reciprocal", "sqrt_x", "sqrt_y", "double_sqrt",
              "scurve", "log_y_sqrt_x", "sqrt_y_log_x", "sqrt_y_recip_x",
              "recip_y_sqrt_x", "recip_y_log_x", "log_y_sq_x", "square_x"}, "Selected regression model"},
            {"confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.9, true, {}, "Confidence interval level"},
            {"predict_x", "Predict at X", OptionKind::Double, 0.0, 0, 0, false, {}, "Optional X value for prediction"},
            {"compare_all", "Compare Alternative Models", OptionKind::Bool, true, 0, 0, false, {}, "Rank all curvilinear transforms"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"coefficients", "Coefficients", OutputKind::Table, true, {}},
            {"anova", "ANOVA", OutputKind::Table, true, {}},
            {"summary", "Model Summary", OutputKind::Table, true, {}},
            {"comparison", "Comparison of Alternative Models", OutputKind::Table, true, {}},
            {"predictions", "Predictions & Residuals", OutputKind::Table, true, {}},
            {"fitted_plot", "Plot of Fitted Model", OutputKind::Plot, true, {}},
            {"residual_plot", "Residual Plot", OutputKind::Plot, true, {}}
        };
    }
    std::vector<SaveItemSpec> save_items() const override {
        return {
            {"fitted", "Fitted Values", "SREG_FITTED", "Predicted Y values"},
            {"residuals", "Residuals", "SREG_RESID", "Observed minus fitted Y"}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        job.report_progress(0.1, "Extracting variables");
        auto xy_res = extract_xy(db, req, "Y", {req.input_str("X")}, 3);
        if (!xy_res) return xy_res.error();
        const auto& xy = xy_res.value();
        const double conf = req.option_double("confidence", 95.0);
        const std::string model_id = to_lower_str(req.option_str("model", "linear"));
        const auto models = build_sreg_models();

        size_t chosen = 0;
        for (size_t i = 0; i < models.size(); ++i) {
            if (models[i].id == model_id) { chosen = i; break; }
        }
        const auto& m = models[chosen];

        // Transform selected model
        std::vector<double> tx_v, ty_v;
        std::vector<size_t> valid_rows;
        std::vector<double> orig_x, orig_y;
        const Eigen::Index n = xy.y.size();
        for (Eigen::Index i = 0; i < n; ++i) {
            const double xv = xy.X(i, 0);
            const double yv = xy.y(i);
            if (m.valid(xv, yv)) {
                const double txi = m.tx(xv);
                const double tyi = m.ty(yv);
                if (std::isfinite(txi) && std::isfinite(tyi)) {
                    tx_v.push_back(txi);
                    ty_v.push_back(tyi);
                    orig_x.push_back(xv);
                    orig_y.push_back(yv);
                    valid_rows.push_back(xy.rows[static_cast<size_t>(i)]);
                }
            }
        }
        if (tx_v.size() < 3) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "Not enough valid observations for transform: " + m.name);
        }

        Eigen::MatrixXd Xt(static_cast<Eigen::Index>(tx_v.size()), 2);
        Xt.col(0).setOnes();
        Xt.col(1) = vec_to_eigen(tx_v);
        Eigen::VectorXd yt = vec_to_eigen(ty_v);
        auto ols_res = fit_ols(Xt, yt, true);
        if (!ols_res) return ols_res.error();
        const auto& ols = ols_res.value();

        ProcedureOutput out;
        out.procedure_id = "SREG";
        out.title = "Simple Regression — " + xy.y_name + " vs. " + xy.x_names[0] + " (" + m.name + ")";
        const double r = (ols.beta(1) >= 0.0 ? 1.0 : -1.0) * std::sqrt(std::max(0.0, ols.r_squared));
        out.scalars["intercept"] = ols.beta(0);
        out.scalars["slope"] = ols.beta(1);
        out.scalars["r"] = r;
        out.scalars["r_squared"] = ols.r_squared;
        out.scalars["adj_r_squared"] = ols.adj_r_squared;
        out.scalars["rmse"] = ols.rmse;
        out.scalars["f_stat"] = ols.f_stat;
        out.scalars["f_pvalue"] = ols.f_pvalue;
        out.scalars["n"] = static_cast<double>(ols.n);
        out.scalars["slope_se"] = ols.std_error(1);
        out.scalars["slope_pvalue"] = ols.p_value(1);

        out.tables.push_back(ols_coeff_table(ols, {"Intercept (a)", "Slope (b)"}, conf));
        out.tables.push_back(ols_anova_table(ols, true));
        TableOutput summ = ols_summary_table(ols);
        summ.rows.insert(summ.rows.begin() + 1, {"Correlation Coefficient (r)", r});
        summ.rows.insert(summ.rows.begin() + 2, {"Model Formula", m.formula});
        out.tables.push_back(std::move(summ));

        // Compare all 18 models
        if (req.option_bool("compare_all", true)) {
            struct CompRow {
                std::string name;
                std::string formula;
                double r2{0.0};
                double corr{0.0};
                double sse_orig{0.0};
                int64_t n_valid{0};
            };
            std::vector<CompRow> rows;
            for (const auto& cm : models) {
                std::vector<double> cx, cy, ox, oy;
                for (Eigen::Index i = 0; i < n; ++i) {
                    const double xv = xy.X(i, 0);
                    const double yv = xy.y(i);
                    if (cm.valid(xv, yv)) {
                        const double txi = cm.tx(xv);
                        const double tyi = cm.ty(yv);
                        if (std::isfinite(txi) && std::isfinite(tyi)) {
                            cx.push_back(txi);
                            cy.push_back(tyi);
                            ox.push_back(xv);
                            oy.push_back(yv);
                        }
                    }
                }
                if (cx.size() < 3) continue;
                Eigen::MatrixXd Xc(static_cast<Eigen::Index>(cx.size()), 2);
                Xc.col(0).setOnes();
                Xc.col(1) = vec_to_eigen(cx);
                auto cor = fit_ols(Xc, vec_to_eigen(cy), true);
                if (!cor) continue;
                const auto& co = cor.value();
                double sse_o = 0.0;
                for (size_t i = 0; i < ox.size(); ++i) {
                    const double yp = cm.predict(co.beta(0), co.beta(1), ox[i]);
                    if (std::isfinite(yp)) {
                        const double d = oy[i] - yp;
                        sse_o += d * d;
                    }
                }
                const double rv = (co.beta(1) >= 0.0 ? 1.0 : -1.0) * std::sqrt(std::max(0.0, co.r_squared));
                rows.push_back({cm.name, cm.formula, co.r_squared, rv, sse_o, static_cast<int64_t>(cx.size())});
            }
            std::sort(rows.begin(), rows.end(), [](const CompRow& a, const CompRow& b) {
                return a.r2 > b.r2;
            });
            TableOutput ct;
            ct.key = "comparison";
            ct.title = "Comparison of Alternative Models";
            ct.headers = {"Model", "Formula", "Correlation", "R-Squared (%)", "Original-Scale SSE", "N"};
            for (const auto& cr : rows) {
                ct.rows.push_back({cr.name, cr.formula, cr.corr, 100.0 * cr.r2, cr.sse_orig, cr.n_valid});
            }
            if (!rows.empty()) {
                out.scalars["best_model_r_squared"] = rows.front().r2;
                ct.summary_text = "Top model by R²: " + rows.front().name +
                                  " (R² = " + fmt_num(100.0 * rows.front().r2, 4) + "%)";
            }
            out.tables.push_back(std::move(ct));
        }

        // Predictions & residuals on original scale
        std::vector<double> fit_orig(valid_rows.size(), 0.0);
        std::vector<double> res_orig(valid_rows.size(), 0.0);
        TableOutput pt;
        pt.key = "predictions";
        pt.title = "Fitted Values and Residuals";
        pt.headers = {"Row", xy.x_names[0], xy.y_name, "Fitted", "Residual", "Leverage", "Cook's D"};
        for (size_t i = 0; i < valid_rows.size(); ++i) {
            const Eigen::Index ei = static_cast<Eigen::Index>(i);
            const double yh = m.inv_ty(ols.fitted(ei));
            fit_orig[i] = yh;
            res_orig[i] = orig_y[i] - yh;
            if (i < 50) {
                pt.rows.push_back({static_cast<int64_t>(valid_rows[i] + 1), orig_x[i], orig_y[i],
                                   yh, res_orig[i], ols.leverage(ei), ols.cooks_d(ei)});
            }
        }
        out.tables.push_back(std::move(pt));

        // Optional single prediction
        if (req.options.contains("predict_x")) {
            const double px = req.option_double("predict_x", 0.0);
            if (m.valid(px, 1.0)) {
                const double tpx = m.tx(px);
                const double pred_t = ols.beta(0) + ols.beta(1) * tpx;
                const double xbar_t = Xt.col(1).mean();
                const double sxx = (Xt.col(1).array() - xbar_t).square().sum();
                const double tc = t_crit(conf, static_cast<double>(ols.df_error));
                const double se_mean = ols.rmse * std::sqrt(1.0 / static_cast<double>(ols.n) +
                                                            (tpx - xbar_t) * (tpx - xbar_t) / std::max(sxx, 1e-15));
                const double se_pred = std::sqrt(ols.mse + se_mean * se_mean);
                out.scalars["predicted_y"] = m.inv_ty(pred_t);
                out.scalars["pred_lower"] = m.inv_ty(pred_t - tc * se_pred);
                out.scalars["pred_upper"] = m.inv_ty(pred_t + tc * se_pred);
            }
        }

        // Fitted curve + CI bands plot
        PlotSpec fp;
        fp.key = "fitted_plot";
        fp.title = "Plot of Fitted Model: " + m.name;
        fp.subtitle = m.formula + "  |  R² = " + fmt_num(100.0 * ols.r_squared, 4) + "%";
        fp.kind = PlotKind::Scatter;
        fp.x_label = xy.x_names[0];
        fp.y_label = xy.y_name;

        PlotSeries obs_s;
        obs_s.name = "Observed";
        obs_s.kind = PlotKind::Scatter;
        obs_s.x = orig_x;
        obs_s.y = orig_y;
        obs_s.show_markers = true;
        obs_s.show_line = false;
        fp.series.push_back(std::move(obs_s));

        auto [xmin_it, xmax_it] = std::minmax_element(orig_x.begin(), orig_x.end());
        const double xmin = *xmin_it;
        const double xmax = *xmax_it;
        const double xbar_t = Xt.col(1).mean();
        const double sxx = (Xt.col(1).array() - xbar_t).square().sum();
        const double tc = t_crit(conf, static_cast<double>(ols.df_error));

        PlotSeries line_s, ci_lo, ci_hi;
        line_s.name = "Fitted";
        line_s.kind = PlotKind::Line;
        line_s.show_line = true;
        line_s.show_markers = false;
        ci_lo.name = "Lower " + fmt_num(conf, 3) + "% CI";
        ci_lo.kind = PlotKind::Line;
        ci_lo.show_line = true;
        ci_lo.show_markers = false;
        ci_lo.line_style = "dash";
        ci_hi.name = "Upper " + fmt_num(conf, 3) + "% CI";
        ci_hi.kind = PlotKind::Line;
        ci_hi.show_line = true;
        ci_hi.show_markers = false;
        ci_hi.line_style = "dash";

        const int ngrid = 80;
        for (int g = 0; g <= ngrid; ++g) {
            const double gx = xmin + (xmax - xmin) * static_cast<double>(g) / static_cast<double>(ngrid);
            if (!m.valid(gx, 1.0)) continue;
            const double tgx = m.tx(gx);
            if (!std::isfinite(tgx)) continue;
            const double yhat_t = ols.beta(0) + ols.beta(1) * tgx;
            const double se_m = ols.rmse * std::sqrt(1.0 / static_cast<double>(ols.n) +
                                                     (tgx - xbar_t) * (tgx - xbar_t) / std::max(sxx, 1e-15));
            const double fy = m.inv_ty(yhat_t);
            const double lo = m.inv_ty(yhat_t - tc * se_m);
            const double hi = m.inv_ty(yhat_t + tc * se_m);
            if (std::isfinite(fy) && std::isfinite(lo) && std::isfinite(hi)) {
                line_s.x.push_back(gx);
                line_s.y.push_back(fy);
                ci_lo.x.push_back(gx);
                ci_lo.y.push_back(std::min(lo, hi));
                ci_hi.x.push_back(gx);
                ci_hi.y.push_back(std::max(lo, hi));
            }
        }
        fp.series.push_back(std::move(line_s));
        fp.series.push_back(std::move(ci_lo));
        fp.series.push_back(std::move(ci_hi));
        out.plots.push_back(std::move(fp));

        out.plots.push_back(residual_scatter_plot("residual_plot", "Residuals vs. Fitted",
                                                  vec_to_eigen(fit_orig), vec_to_eigen(res_orig), "Fitted"));

        out.saveable_columns.push_back(make_saved_numeric("fitted", "SREG_FITTED", xy.max_rows, valid_rows, fit_orig, "Simple regression fitted values"));
        out.saveable_columns.push_back(make_saved_numeric("residuals", "SREG_RESID", xy.max_rows, valid_rows, res_orig, "Simple regression residuals"));
        out.analysis_summary = out.title + ": R² = " + fmt_num(100.0 * ols.r_squared, 4) +
                               "%, a = " + fmt_num(ols.beta(0), 5) +
                               ", b = " + fmt_num(ols.beta(1), 5) +
                               ", p = " + fmt_num(ols.f_pvalue, 4);
        job.report_progress(1.0, "Done");
        return out;
    }
};

// =============================================================================
// 2. MREG — Multiple Regression
// =============================================================================
class MregProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("MREG", "Multiple Regression", "Relate/Multiple Factors/Multiple Regression",
                         "Ordinary least squares multiple linear regression with VIF, ANOVA, Cook's distance, leverage, Durbin-Watson, and diagnostics.",
                         {"regression", "multiple", "OLS", "VIF"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Dependent Variable", InputKind::NumericColumn, true, "Response variable", ""},
            {"X", "Independent Variables", InputKind::NumericColumnList, true, "Predictor variables", ""},
            {"Weights", "Weights", InputKind::NumericColumn, false, "Optional observation weights", ""}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"intercept", "Include Intercept", OptionKind::Bool, true, 0, 0, false, {}, "Fit constant term"},
            {"confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.9, true, {}, "CI level"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"coefficients", "Coefficients & VIF", OutputKind::Table, true, {}},
            {"anova", "ANOVA", OutputKind::Table, true, {}},
            {"summary", "Model Summary", OutputKind::Table, true, {}},
            {"diagnostics", "Influence Diagnostics", OutputKind::Table, true, {}},
            {"residual_plot", "Residuals vs Fitted", OutputKind::Plot, true, {}},
            {"obs_vs_pred", "Observed vs Predicted", OutputKind::Plot, true, {}}
        };
    }
    std::vector<SaveItemSpec> save_items() const override {
        return {
            {"fitted", "Fitted Values", "MREG_FITTED", "Predicted values"},
            {"residuals", "Residuals", "MREG_RESID", "Raw residuals"},
            {"studentized", "Studentized Residuals", "MREG_STUD", "Externally/internally studentized residuals"}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        const auto x_list = req.input_list("X");
        auto xy_res = extract_xy(db, req, "Y", x_list, x_list.size() + 2);
        if (!xy_res) return xy_res.error();
        const auto& xy = xy_res.value();
        const bool has_int = req.option_bool("intercept", true);
        const double conf = req.option_double("confidence", 95.0);

        Eigen::VectorXd weights;
        const std::string wname = req.input_str("Weights");
        if (!wname.empty()) {
            const auto* wc = db.resolve_column(wname);
            if (wc) {
                weights.resize(static_cast<Eigen::Index>(xy.rows.size()));
                for (size_t i = 0; i < xy.rows.size(); ++i) {
                    const double wv = wc->as_double(xy.rows[i]);
                    weights(static_cast<Eigen::Index>(i)) = st::core::is_finite_data(wv) ? std::max(0.0, wv) : 0.0;
                }
            }
        }

        Eigen::MatrixXd Xd = has_int ? add_intercept(xy.X) : xy.X;
        auto ols_res = fit_ols(Xd, xy.y, has_int, weights);
        if (!ols_res) return ols_res.error();
        const auto& ols = ols_res.value();

        Eigen::VectorXd vifs = compute_vif(xy.X);
        std::vector<std::string> term_names;
        if (has_int) term_names.push_back("CONSTANT");
        for (const auto& xn : xy.x_names) term_names.push_back(xn);

        ProcedureOutput out;
        out.procedure_id = "MREG";
        out.title = "Multiple Regression — " + xy.y_name;
        out.scalars["r_squared"] = ols.r_squared;
        out.scalars["adj_r_squared"] = ols.adj_r_squared;
        out.scalars["rmse"] = ols.rmse;
        out.scalars["f_stat"] = ols.f_stat;
        out.scalars["f_pvalue"] = ols.f_pvalue;
        out.scalars["durbin_watson"] = ols.durbin_watson;
        out.scalars["press"] = ols.press;
        out.scalars["aic"] = ols.aic;
        out.scalars["bic"] = ols.bic;
        out.scalars["n"] = static_cast<double>(ols.n);
        out.scalars["max_cooks_d"] = ols.cooks_d.maxCoeff();
        out.scalars["max_vif"] = vifs.maxCoeff();
        for (int j = 0; j < ols.p; ++j) {
            out.scalars["beta_" + std::to_string(j)] = ols.beta(j);
        }

        out.tables.push_back(ols_coeff_table(ols, term_names, conf, has_int ? &vifs : nullptr));
        out.tables.push_back(ols_anova_table(ols, has_int));
        out.tables.push_back(ols_summary_table(ols));

        // Studentized residuals & diagnostics
        std::vector<double> stud(static_cast<size_t>(ols.n), 0.0);
        TableOutput dt;
        dt.key = "diagnostics";
        dt.title = "Observation Diagnostics (Top Influential)";
        dt.headers = {"Row", "Observed", "Predicted", "Residual", "Studentized Resid", "Leverage", "Cook's D"};
        std::vector<size_t> order(static_cast<size_t>(ols.n));
        std::iota(order.begin(), order.end(), 0);
        for (int i = 0; i < ols.n; ++i) {
            const double denom = ols.rmse * std::sqrt(std::max(1e-12, 1.0 - ols.leverage(i)));
            stud[static_cast<size_t>(i)] = (denom > 0.0) ? ols.residuals(i) / denom : 0.0;
        }
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return ols.cooks_d(static_cast<Eigen::Index>(a)) > ols.cooks_d(static_cast<Eigen::Index>(b));
        });
        const size_t nshow = std::min<size_t>(order.size(), 20);
        for (size_t k = 0; k < nshow; ++k) {
            const size_t idx = order[k];
            const Eigen::Index ei = static_cast<Eigen::Index>(idx);
            dt.rows.push_back({static_cast<int64_t>(xy.rows[idx] + 1), xy.y(ei), ols.fitted(ei),
                               ols.residuals(ei), stud[idx], ols.leverage(ei), ols.cooks_d(ei)});
        }
        out.tables.push_back(std::move(dt));

        out.plots.push_back(residual_scatter_plot("residual_plot", "Residuals vs. Predicted",
                                                  ols.fitted, ols.residuals, "Predicted " + xy.y_name));

        PlotSpec ovp;
        ovp.key = "obs_vs_pred";
        ovp.title = "Observed vs. Predicted";
        ovp.kind = PlotKind::Scatter;
        ovp.x_label = "Predicted";
        ovp.y_label = "Observed";
        PlotSeries s;
        s.name = "Observations";
        s.kind = PlotKind::Scatter;
        s.x = eigen_to_vec(ols.fitted);
        s.y = eigen_to_vec(xy.y);
        s.show_markers = true;
        s.show_line = false;
        const double lo = std::min(ols.fitted.minCoeff(), xy.y.minCoeff());
        const double hi = std::max(ols.fitted.maxCoeff(), xy.y.maxCoeff());
        PlotSeries diag;
        diag.name = "y = x";
        diag.kind = PlotKind::Line;
        diag.x = {lo, hi};
        diag.y = {lo, hi};
        diag.show_line = true;
        diag.show_markers = false;
        diag.line_style = "dash";
        ovp.series.push_back(std::move(s));
        ovp.series.push_back(std::move(diag));
        out.plots.push_back(std::move(ovp));

        out.saveable_columns.push_back(make_saved_numeric("fitted", "MREG_FITTED", xy.max_rows, xy.rows, eigen_to_vec(ols.fitted), "Multiple regression fitted values"));
        out.saveable_columns.push_back(make_saved_numeric("residuals", "MREG_RESID", xy.max_rows, xy.rows, eigen_to_vec(ols.residuals), "Multiple regression residuals"));
        out.saveable_columns.push_back(make_saved_numeric("studentized", "MREG_STUD", xy.max_rows, xy.rows, stud, "Studentized residuals"));

        out.analysis_summary = out.title + ": R² = " + fmt_num(100.0 * ols.r_squared, 4) +
                               "%, Adj R² = " + fmt_num(100.0 * ols.adj_r_squared, 4) +
                               "%, RMSE = " + fmt_num(ols.rmse, 4) +
                               ", F = " + fmt_num(ols.f_stat, 4) + " (p = " + fmt_num(ols.f_pvalue, 4) + ")";
        job.report_progress(1.0, "Done");
        return out;
    }
};

// =============================================================================
// 3. POLYREG — Polynomial Regression
// =============================================================================
class PolyregProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("POLYREG", "Polynomial Regression", "Relate/One Factor/Polynomial Regression",
                         "Fits polynomial regression models up to degree k with sequential ANOVA, fitted curve, and residuals.",
                         {"regression", "polynomial", "curve"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Dependent Variable", InputKind::NumericColumn, true, "Response", ""},
            {"X", "Independent Variable", InputKind::NumericColumn, true, "Predictor", ""}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"degree", "Polynomial Degree", OptionKind::Int, 2, 1, 10, true, {}, "Maximum polynomial order"},
            {"confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.9, true, {}, "CI level"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"coefficients", "Coefficients", OutputKind::Table, true, {}},
            {"anova", "Sequential ANOVA", OutputKind::Table, true, {}},
            {"summary", "Model Summary", OutputKind::Table, true, {}},
            {"fitted_plot", "Polynomial Fit Plot", OutputKind::Plot, true, {}},
            {"residual_plot", "Residual Plot", OutputKind::Plot, true, {}}
        };
    }
    std::vector<SaveItemSpec> save_items() const override {
        return {
            {"fitted", "Fitted Values", "POLY_FITTED", "Predicted Y"},
            {"residuals", "Residuals", "POLY_RESID", "Residuals"}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        auto xy_res = extract_xy(db, req, "Y", {req.input_str("X")}, 4);
        if (!xy_res) return xy_res.error();
        const auto& xy = xy_res.value();
        const int max_deg = std::clamp(req.option_int("degree", 2), 1,
                                       std::min(10, static_cast<int>(xy.y.size()) - 2));
        const double conf = req.option_double("confidence", 95.0);

        const Eigen::Index n = xy.y.size();
        const Eigen::VectorXd x = xy.X.col(0);

        // Sequential fits for ANOVA
        TableOutput seq;
        seq.key = "anova";
        seq.title = "Sequential Analysis of Variance";
        seq.headers = {"Degree / Term", "Seq SS", "Df", "Mean Square", "F-Ratio", "P-Value", "R² (%)", "Adj R² (%)"};
        double prev_sse = 0.0;
        {
            const double ymean = xy.y.mean();
            prev_sse = (xy.y.array() - ymean).square().sum();
        }
        OlsResult final_ols;
        for (int d = 1; d <= max_deg; ++d) {
            Eigen::MatrixXd Xd(n, d + 1);
            Xd.col(0).setOnes();
            for (int j = 1; j <= d; ++j) {
                Xd.col(j) = x.array().pow(static_cast<double>(j)).matrix();
            }
            auto r = fit_ols(Xd, xy.y, true);
            if (!r) return r.error();
            if (d == max_deg) final_ols = r.value();
            const double seq_ss = std::max(0.0, prev_sse - r.value().sse);
            const double f_seq = (r.value().mse > 0.0) ? seq_ss / r.value().mse : 0.0;
            const double p_seq = upper_f_p(f_seq, 1.0, static_cast<double>(r.value().df_error));
            seq.rows.push_back({"Order " + std::to_string(d) + " (X^" + std::to_string(d) + ")",
                                seq_ss, int64_t{1}, seq_ss, f_seq, p_seq,
                                100.0 * r.value().r_squared, 100.0 * r.value().adj_r_squared});
            prev_sse = r.value().sse;
        }
        seq.rows.push_back({"Residual Error", final_ols.sse, static_cast<int64_t>(final_ols.df_error),
                            final_ols.mse, std::monostate{}, std::monostate{},
                            std::monostate{}, std::monostate{}});

        std::vector<std::string> terms = {"CONSTANT"};
        for (int d = 1; d <= max_deg; ++d) {
            terms.push_back(xy.x_names[0] + "^" + std::to_string(d));
        }

        ProcedureOutput out;
        out.procedure_id = "POLYREG";
        out.title = "Polynomial Regression (Order " + std::to_string(max_deg) + ") — " + xy.y_name;
        out.scalars["degree"] = static_cast<double>(max_deg);
        out.scalars["r_squared"] = final_ols.r_squared;
        out.scalars["adj_r_squared"] = final_ols.adj_r_squared;
        out.scalars["rmse"] = final_ols.rmse;
        out.scalars["f_stat"] = final_ols.f_stat;
        out.scalars["f_pvalue"] = final_ols.f_pvalue;
        for (int j = 0; j < final_ols.p; ++j) {
            out.scalars["beta_" + std::to_string(j)] = final_ols.beta(j);
        }

        out.tables.push_back(ols_coeff_table(final_ols, terms, conf));
        out.tables.push_back(std::move(seq));
        out.tables.push_back(ols_summary_table(final_ols));

        // Plot
        PlotSpec fp;
        fp.key = "fitted_plot";
        fp.title = out.title;
        fp.kind = PlotKind::Scatter;
        fp.x_label = xy.x_names[0];
        fp.y_label = xy.y_name;
        PlotSeries obs;
        obs.name = "Observed";
        obs.kind = PlotKind::Scatter;
        obs.x = eigen_to_vec(x);
        obs.y = eigen_to_vec(xy.y);
        obs.show_markers = true;
        obs.show_line = false;
        PlotSeries curve;
        curve.name = "Degree " + std::to_string(max_deg) + " Fit";
        curve.kind = PlotKind::Line;
        curve.show_line = true;
        curve.show_markers = false;
        const double xmin = x.minCoeff();
        const double xmax = x.maxCoeff();
        for (int g = 0; g <= 80; ++g) {
            const double gx = xmin + (xmax - xmin) * static_cast<double>(g) / 80.0;
            double gy = final_ols.beta(0);
            double xp = 1.0;
            for (int d = 1; d <= max_deg; ++d) {
                xp *= gx;
                gy += final_ols.beta(d) * xp;
            }
            curve.x.push_back(gx);
            curve.y.push_back(gy);
        }
        fp.series.push_back(std::move(obs));
        fp.series.push_back(std::move(curve));
        out.plots.push_back(std::move(fp));
        out.plots.push_back(residual_scatter_plot("residual_plot", "Residuals vs. Fitted",
                                                  final_ols.fitted, final_ols.residuals, "Fitted"));

        out.saveable_columns.push_back(make_saved_numeric("fitted", "POLY_FITTED", xy.max_rows, xy.rows, eigen_to_vec(final_ols.fitted)));
        out.saveable_columns.push_back(make_saved_numeric("residuals", "POLY_RESID", xy.max_rows, xy.rows, eigen_to_vec(final_ols.residuals)));
        out.analysis_summary = out.title + ": R² = " + fmt_num(100.0 * final_ols.r_squared, 4) +
                               "%, RMSE = " + fmt_num(final_ols.rmse, 4);
        job.report_progress(1.0, "Done");
        return out;
    }
};

// =============================================================================
// 4. NONLINREG — Nonlinear Least Squares via Levenberg-Marquardt
// =============================================================================
class NonlinregProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("NONLINREG", "Nonlinear Regression", "Relate/One Factor/Nonlinear Regression",
                         "Fits nonlinear regression models (exponential, logistic, Michaelis-Menten, Gompertz, power, asymptotic) via Levenberg-Marquardt.",
                         {"nonlinear", "levenberg-marquardt", "curve fitting"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Dependent Variable", InputKind::NumericColumn, true, "Response", ""},
            {"X", "Independent Variable", InputKind::NumericColumn, true, "Predictor", ""}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"model", "Nonlinear Model", OptionKind::Enum, "exponential", 0, 0, false,
             {"exponential", "logistic", "michaelis_menten", "gompertz", "power", "asymptotic"}, "Built-in model family"},
            {"p1", "Initial Param 1", OptionKind::Double, 0.0, 0, 0, false, {}, "Override initial guess (0 = auto)"},
            {"p2", "Initial Param 2", OptionKind::Double, 0.0, 0, 0, false, {}, "Override initial guess (0 = auto)"},
            {"p3", "Initial Param 3", OptionKind::Double, 0.0, 0, 0, false, {}, "Override initial guess (0 = auto)"},
            {"confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.9, true, {}, "CI level"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"parameters", "Parameter Estimates", OutputKind::Table, true, {}},
            {"anova", "ANOVA", OutputKind::Table, true, {}},
            {"fitted_plot", "Fitted Nonlinear Curve", OutputKind::Plot, true, {}},
            {"residual_plot", "Residuals", OutputKind::Plot, true, {}}
        };
    }
    std::vector<SaveItemSpec> save_items() const override {
        return {
            {"fitted", "Fitted Values", "NL_FITTED", "Predicted Y"},
            {"residuals", "Residuals", "NL_RESID", "Residuals"}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        auto xy_res = extract_xy(db, req, "Y", {req.input_str("X")}, 4);
        if (!xy_res) return xy_res.error();
        const auto& xy = xy_res.value();
        const Eigen::VectorXd x = xy.X.col(0);
        const Eigen::VectorXd y = xy.y;
        const Eigen::Index n = y.size();
        const std::string model = to_lower_str(req.option_str("model", "exponential"));
        const double conf = req.option_double("confidence", 95.0);

        const double ymax = y.maxCoeff();
        const double ymin = y.minCoeff();
        const double xmid = 0.5 * (x.minCoeff() + x.maxCoeff());
        const double xspan = std::max(x.maxCoeff() - x.minCoeff(), 1e-6);

        std::vector<std::string> pnames;
        std::string formula;
        Eigen::VectorXd p0;
        std::function<Eigen::VectorXd(const Eigen::VectorXd&, const Eigen::VectorXd&)> eval_fn;

        if (model == "logistic") {
            pnames = {"L (Asymptote)", "k (Growth Rate)", "x0 (Midpoint)"};
            formula = "Y = L / (1 + exp(-k*(X - x0)))";
            p0 = (Eigen::VectorXd(3) << std::max(ymax * 1.05, 1.0), 4.0 / xspan, xmid).finished();
            eval_fn = [](const Eigen::VectorXd& p, const Eigen::VectorXd& xv) {
                Eigen::VectorXd out(xv.size());
                for (Eigen::Index i = 0; i < xv.size(); ++i) {
                    const double z = std::clamp(-p(1) * (xv(i) - p(2)), -60.0, 60.0);
                    out(i) = p(0) / (1.0 + std::exp(z));
                }
                return out;
            };
        } else if (model == "michaelis_menten") {
            pnames = {"Vmax", "Km"};
            formula = "Y = Vmax * X / (Km + X)";
            p0 = (Eigen::VectorXd(2) << std::max(ymax * 1.1, 1.0), std::max(std::abs(xmid), 0.1)).finished();
            eval_fn = [](const Eigen::VectorXd& p, const Eigen::VectorXd& xv) {
                Eigen::VectorXd out(xv.size());
                for (Eigen::Index i = 0; i < xv.size(); ++i) {
                    const double d = p(1) + xv(i);
                    out(i) = (std::abs(d) > 1e-12) ? (p(0) * xv(i) / d) : 0.0;
                }
                return out;
            };
        } else if (model == "gompertz") {
            pnames = {"a (Asymptote)", "b (Displacement)", "c (Rate)"};
            formula = "Y = a * exp(-b * exp(-c * X))";
            p0 = (Eigen::VectorXd(3) << std::max(ymax * 1.05, 1.0), 2.0, 2.0 / xspan).finished();
            eval_fn = [](const Eigen::VectorXd& p, const Eigen::VectorXd& xv) {
                Eigen::VectorXd out(xv.size());
                for (Eigen::Index i = 0; i < xv.size(); ++i) {
                    const double inner = std::clamp(-p(2) * xv(i), -40.0, 40.0);
                    const double outer = std::clamp(-p(1) * std::exp(inner), -60.0, 60.0);
                    out(i) = p(0) * std::exp(outer);
                }
                return out;
            };
        } else if (model == "power") {
            pnames = {"a (Scale)", "b (Exponent)"};
            formula = "Y = a * X^b";
            p0 = (Eigen::VectorXd(2) << std::max(ymax, 1.0), 1.0).finished();
            eval_fn = [](const Eigen::VectorXd& p, const Eigen::VectorXd& xv) {
                Eigen::VectorXd out(xv.size());
                for (Eigen::Index i = 0; i < xv.size(); ++i) {
                    out(i) = p(0) * std::pow(std::max(xv(i), 1e-12), std::clamp(p(1), -20.0, 20.0));
                }
                return out;
            };
        } else if (model == "asymptotic") {
            pnames = {"a (Asymptote)", "b (Range)", "c (Rate)"};
            formula = "Y = a - b * exp(-c * X)";
            p0 = (Eigen::VectorXd(3) << ymax, std::max(ymax - ymin, 1.0), 2.0 / xspan).finished();
            eval_fn = [](const Eigen::VectorXd& p, const Eigen::VectorXd& xv) {
                Eigen::VectorXd out(xv.size());
                for (Eigen::Index i = 0; i < xv.size(); ++i) {
                    out(i) = p(0) - p(1) * std::exp(std::clamp(-p(2) * xv(i), -60.0, 60.0));
                }
                return out;
            };
        } else {
            // exponential: Y = a * exp(b * X)
            pnames = {"a (Scale)", "b (Rate)"};
            formula = "Y = a * exp(b * X)";
            double a0 = std::max(y.mean(), 1.0);
            double b0 = 0.0;
            // Smart log-linear initialization if y > 0
            if (y.minCoeff() > 0.0) {
                Eigen::MatrixXd Xl(n, 2);
                Xl.col(0).setOnes();
                Xl.col(1) = x;
                auto lr = fit_ols(Xl, y.array().log().matrix(), true);
                if (lr) {
                    a0 = std::exp(std::clamp(lr.value().beta(0), -30.0, 30.0));
                    b0 = lr.value().beta(1);
                }
            }
            p0 = (Eigen::VectorXd(2) << a0, b0).finished();
            eval_fn = [](const Eigen::VectorXd& p, const Eigen::VectorXd& xv) {
                Eigen::VectorXd out(xv.size());
                for (Eigen::Index i = 0; i < xv.size(); ++i) {
                    out(i) = p(0) * std::exp(std::clamp(p(1) * xv(i), -60.0, 60.0));
                }
                return out;
            };
        }

        if (req.options.contains("p1") && req.option_double("p1", 0.0) != 0.0 && p0.size() > 0) p0(0) = req.option_double("p1", p0(0));
        if (req.options.contains("p2") && req.option_double("p2", 0.0) != 0.0 && p0.size() > 1) p0(1) = req.option_double("p2", p0(1));
        if (req.options.contains("p3") && req.option_double("p3", 0.0) != 0.0 && p0.size() > 2) p0(2) = req.option_double("p3", p0(2));

        auto res_fn = [&](const Eigen::VectorXd& p) -> Eigen::VectorXd {
            return eval_fn(p, x) - y;
        };
        auto opt = levenberg_marquardt(res_fn, p0, 1e-10, 600);
        const Eigen::VectorXd phat = vec_to_eigen(opt.x);
        const Eigen::VectorXd fitted = eval_fn(phat, x);
        const Eigen::VectorXd residuals = y - fitted;
        const double sse = residuals.squaredNorm();
        const double sst = (y.array() - y.mean()).square().sum();
        const double r2 = (sst > 0.0) ? std::clamp(1.0 - sse / sst, 0.0, 1.0) : 0.0;
        const int np = static_cast<int>(phat.size());
        const int df_err = std::max(1, static_cast<int>(n) - np);
        const double mse = sse / static_cast<double>(df_err);
        const double rmse = std::sqrt(mse);

        // Numerical Jacobian for asymptotic parameter SEs
        Eigen::MatrixXd J(n, np);
        for (int j = 0; j < np; ++j) {
            const double h = 1e-6 * std::max(1.0, std::abs(phat(j)));
            Eigen::VectorXd pp = phat;
            pp(j) += h;
            J.col(j) = (eval_fn(pp, x) - fitted) / h;
        }
        Eigen::MatrixXd cov = mse * pseudoinverse(J.transpose() * J, 1e-12);
        const double tc = t_crit(conf, static_cast<double>(df_err));

        TableOutput pt;
        pt.key = "parameters";
        pt.title = "Nonlinear Parameter Estimates (" + formula + ")";
        pt.headers = {"Parameter", "Estimate", "Asymp. SE", "Lower " + fmt_num(conf, 3) + "% CI", "Upper " + fmt_num(conf, 3) + "% CI"};
        for (int j = 0; j < np; ++j) {
            const double se = std::sqrt(std::max(0.0, cov(j, j)));
            pt.rows.push_back({pnames[static_cast<size_t>(j)], phat(j), se, phat(j) - tc * se, phat(j) + tc * se});
        }
        pt.summary_text = "Converged: " + std::string(opt.converged ? "Yes" : "No") +
                          " in " + std::to_string(opt.iterations) + " iterations | R² = " +
                          fmt_num(100.0 * r2, 4) + "%";

        TableOutput an;
        an.key = "anova";
        an.title = "Analysis of Variance";
        an.headers = {"Source", "Sum of Squares", "Df", "Mean Square"};
        an.rows.push_back({"Model (corrected)", std::max(0.0, sst - sse), static_cast<int64_t>(std::max(1, np - 1)),
                           std::max(0.0, sst - sse) / static_cast<double>(std::max(1, np - 1))});
        an.rows.push_back({"Residual", sse, static_cast<int64_t>(df_err), mse});
        an.rows.push_back({"Total (corrected)", sst, static_cast<int64_t>(n - 1), std::monostate{}});

        ProcedureOutput out;
        out.procedure_id = "NONLINREG";
        out.title = "Nonlinear Regression (" + model + ") — " + xy.y_name;
        out.scalars["r_squared"] = r2;
        out.scalars["rmse"] = rmse;
        out.scalars["sse"] = sse;
        out.scalars["converged"] = opt.converged ? 1.0 : 0.0;
        for (int j = 0; j < np; ++j) out.scalars["param_" + std::to_string(j + 1)] = phat(j);
        out.tables.push_back(std::move(pt));
        out.tables.push_back(std::move(an));

        PlotSpec fp;
        fp.key = "fitted_plot";
        fp.title = "Nonlinear Fit: " + formula;
        fp.kind = PlotKind::Scatter;
        fp.x_label = xy.x_names[0];
        fp.y_label = xy.y_name;
        PlotSeries obs;
        obs.name = "Observed";
        obs.kind = PlotKind::Scatter;
        obs.x = eigen_to_vec(x);
        obs.y = eigen_to_vec(y);
        obs.show_markers = true;
        obs.show_line = false;
        Eigen::VectorXd xg(81);
        for (int g = 0; g <= 80; ++g) {
            xg(g) = x.minCoeff() + (x.maxCoeff() - x.minCoeff()) * static_cast<double>(g) / 80.0;
        }
        PlotSeries crv;
        crv.name = "Fitted";
        crv.kind = PlotKind::Line;
        crv.x = eigen_to_vec(xg);
        crv.y = eigen_to_vec(eval_fn(phat, xg));
        crv.show_line = true;
        crv.show_markers = false;
        fp.series.push_back(std::move(obs));
        fp.series.push_back(std::move(crv));
        out.plots.push_back(std::move(fp));
        out.plots.push_back(residual_scatter_plot("residual_plot", "Residuals vs. Fitted", fitted, residuals, "Fitted"));

        out.saveable_columns.push_back(make_saved_numeric("fitted", "NL_FITTED", xy.max_rows, xy.rows, eigen_to_vec(fitted)));
        out.saveable_columns.push_back(make_saved_numeric("residuals", "NL_RESID", xy.max_rows, xy.rows, eigen_to_vec(residuals)));
        out.analysis_summary = out.title + ": R² = " + fmt_num(100.0 * r2, 4) + "%, RMSE = " + fmt_num(rmse, 4);
        job.report_progress(1.0, "Done");
        return out;
    }
};

// =============================================================================
// 5. COMPAREREG — Comparison of Regression Lines
// =============================================================================
class CompareregProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("COMPAREREG", "Comparison of Regression Lines", "Relate/One Factor/Comparison of Regression Lines",
                         "Tests equality of slopes and intercepts across groups (common line vs parallel lines vs separate lines).",
                         {"regression", "ancova", "slopes", "groups"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Dependent Variable", InputKind::NumericColumn, true, "Response", ""},
            {"X", "Independent Variable", InputKind::NumericColumn, true, "Covariate", ""},
            {"Group", "Group / Level Column", InputKind::CategoricalColumn, true, "Grouping factor", ""}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"tests", "Comparison Tests (F-Tests)", OutputKind::Table, true, {}},
            {"group_models", "Separate Group Lines", OutputKind::Table, true, {}},
            {"comparison_plot", "Regression Lines by Group", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        auto cy_res = get_col(db, req.input_str("Y"), "Y");
        auto cx_res = get_col(db, req.input_str("X"), "X");
        auto cg_res = get_col(db, req.input_str("Group"), "Group");
        if (!cy_res) return cy_res.error();
        if (!cx_res) return cx_res.error();
        if (!cg_res) return cg_res.error();
        const auto* yc = cy_res.value();
        const auto* xc = cx_res.value();
        const auto* gc = cg_res.value();

        const size_t nrows = std::min({yc->size(), xc->size(), gc->size()});
        std::vector<double> yv, xv;
        std::vector<std::string> gv;
        std::set<std::string> uniq;
        for (size_t r = 0; r < nrows; ++r) {
            if (req.is_row_excluded(r)) continue;
            if (gc->is_missing(r)) continue;
            const double y = yc->as_double(r);
            const double x = xc->as_double(r);
            if (!st::core::is_finite_data(y) || !st::core::is_finite_data(x)) continue;
            yv.push_back(y);
            xv.push_back(x);
            const std::string g = gc->as_string(r);
            gv.push_back(g);
            uniq.insert(g);
        }
        const std::vector<std::string> groups(uniq.begin(), uniq.end());
        const size_t G = groups.size();
        const size_t N = yv.size();
        if (G < 2 || N < 2 * G + 2) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "COMPAREREG requires at least 2 groups and sufficient observations per group.");
        }
        std::unordered_map<std::string, size_t> gmap;
        for (size_t g = 0; g < G; ++g) gmap[groups[g]] = g;

        Eigen::VectorXd Y = vec_to_eigen(yv);
        Eigen::VectorXd X = vec_to_eigen(xv);

        // Model 1: Common line (2 params)
        Eigen::MatrixXd X1(static_cast<Eigen::Index>(N), 2);
        X1.col(0).setOnes();
        X1.col(1) = X;
        auto m1 = fit_ols(X1, Y, true);
        if (!m1) return m1.error();

        // Model 2: Parallel lines (G + 1 params)
        Eigen::MatrixXd X2 = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(N), static_cast<Eigen::Index>(G + 1));
        for (size_t i = 0; i < N; ++i) {
            X2(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(gmap[gv[i]])) = 1.0;
            X2(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(G)) = xv[i];
        }
        auto m2 = fit_ols(X2, Y, false);
        if (!m2) return m2.error();

        // Model 3: Separate lines (2G params)
        Eigen::MatrixXd X3 = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(N), static_cast<Eigen::Index>(2 * G));
        for (size_t i = 0; i < N; ++i) {
            const Eigen::Index gi = static_cast<Eigen::Index>(gmap[gv[i]]);
            X3(static_cast<Eigen::Index>(i), gi) = 1.0;
            X3(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(G) + gi) = xv[i];
        }
        auto m3 = fit_ols(X3, Y, false);
        if (!m3) return m3.error();

        const double df_sep = static_cast<double>(N - 2 * G);
        const double mse_sep = m3.value().sse / std::max(df_sep, 1.0);
        const double f_slopes = ((m2.value().sse - m3.value().sse) / static_cast<double>(G - 1)) / std::max(mse_sep, 1e-15);
        const double p_slopes = upper_f_p(f_slopes, static_cast<double>(G - 1), df_sep);

        const double df_par = static_cast<double>(N - G - 1);
        const double mse_par = m2.value().sse / std::max(df_par, 1.0);
        const double f_int = ((m1.value().sse - m2.value().sse) / static_cast<double>(G - 1)) / std::max(mse_par, 1e-15);
        const double p_int = upper_f_p(f_int, static_cast<double>(G - 1), df_par);

        const double f_overall = ((m1.value().sse - m3.value().sse) / static_cast<double>(2 * (G - 1))) / std::max(mse_sep, 1e-15);
        const double p_overall = upper_f_p(f_overall, static_cast<double>(2 * (G - 1)), df_sep);

        TableOutput tests;
        tests.key = "tests";
        tests.title = "Comparison of Regression Models";
        tests.headers = {"Test / Hypothesis", "SS Diff", "Df1", "Df2", "F-Ratio", "P-Value"};
        tests.rows.push_back({"Equal Slopes (Parallel vs Separate)", std::max(0.0, m2.value().sse - m3.value().sse),
                              static_cast<int64_t>(G - 1), static_cast<int64_t>(N - 2 * G), f_slopes, p_slopes});
        tests.rows.push_back({"Equal Intercepts (Common vs Parallel)", std::max(0.0, m1.value().sse - m2.value().sse),
                              static_cast<int64_t>(G - 1), static_cast<int64_t>(N - G - 1), f_int, p_int});
        tests.rows.push_back({"Overall Coincidence (Common vs Separate)", std::max(0.0, m1.value().sse - m3.value().sse),
                              static_cast<int64_t>(2 * (G - 1)), static_cast<int64_t>(N - 2 * G), f_overall, p_overall});

        TableOutput gm;
        gm.key = "group_models";
        gm.title = "Separate Regression Lines by Group";
        gm.headers = {"Group", "Intercept", "Slope", "N", "R-Squared (%)"};

        PlotSpec pl;
        pl.key = "comparison_plot";
        pl.title = "Regression Lines by Group";
        pl.kind = PlotKind::Scatter;
        pl.x_label = xc->name;
        pl.y_label = yc->name;

        for (size_t g = 0; g < G; ++g) {
            std::vector<double> gx, gy;
            for (size_t i = 0; i < N; ++i) {
                if (gmap[gv[i]] == g) { gx.push_back(xv[i]); gy.push_back(yv[i]); }
            }
            const double a = m3.value().beta(static_cast<Eigen::Index>(g));
            const double b = m3.value().beta(static_cast<Eigen::Index>(G + g));
            double sse_g = 0.0, sst_g = 0.0;
            const double my = std::accumulate(gy.begin(), gy.end(), 0.0) / static_cast<double>(gy.size());
            for (size_t i = 0; i < gx.size(); ++i) {
                const double d = gy[i] - (a + b * gx[i]);
                sse_g += d * d;
                sst_g += (gy[i] - my) * (gy[i] - my);
            }
            const double r2g = sst_g > 0.0 ? std::clamp(1.0 - sse_g / sst_g, 0.0, 1.0) : 0.0;
            gm.rows.push_back({groups[g], a, b, static_cast<int64_t>(gx.size()), 100.0 * r2g});

            PlotSeries pts;
            pts.name = groups[g];
            pts.kind = PlotKind::Scatter;
            pts.x = gx;
            pts.y = gy;
            pts.show_markers = true;
            pts.show_line = false;
            pl.series.push_back(std::move(pts));

            auto [mn, mx] = std::minmax_element(gx.begin(), gx.end());
            PlotSeries ln;
            ln.name = groups[g] + " fit";
            ln.kind = PlotKind::Line;
            ln.x = {*mn, *mx};
            ln.y = {a + b * (*mn), a + b * (*mx)};
            ln.show_line = true;
            ln.show_markers = false;
            pl.series.push_back(std::move(ln));
        }

        ProcedureOutput out;
        out.procedure_id = "COMPAREREG";
        out.title = "Comparison of Regression Lines — " + yc->name + " vs. " + xc->name;
        out.scalars["f_slopes"] = f_slopes;
        out.scalars["p_slopes"] = p_slopes;
        out.scalars["f_intercepts"] = f_int;
        out.scalars["p_intercepts"] = p_int;
        out.scalars["f_overall"] = f_overall;
        out.scalars["p_overall"] = p_overall;
        out.tables.push_back(std::move(tests));
        out.tables.push_back(std::move(gm));
        out.plots.push_back(std::move(pl));
        out.analysis_summary = out.title + ": Slopes F=" + fmt_num(f_slopes, 3) + " (p=" + fmt_num(p_slopes, 4) +
                               "), Intercepts F=" + fmt_num(f_int, 3) + " (p=" + fmt_num(p_int, 4) + ")";
        job.report_progress(1.0, "Done");
        return out;
    }
};

// =============================================================================
// 6. CALIBRATE — Inverse Calibration / Assay Model
// =============================================================================
class CalibrateProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("CALIBRATE", "Calibration Model", "Relate/One Factor/Calibration Model",
                         "Fits a linear calibration curve and computes inverse X estimates with Fieller/inverse confidence limits for observed Y.",
                         {"calibration", "inverse", "assay", "regression"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Instrument Response (Y)", InputKind::NumericColumn, true, "Measured signal", ""},
            {"X", "Standard Concentration (X)", InputKind::NumericColumn, true, "Known standard values", ""}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"y_new", "New Observed Y", OptionKind::Double, 0.0, 0, 0, false, {}, "Response to calibrate"},
            {"m_reps", "Replicates at New Y", OptionKind::Int, 1, 1, 1000, true, {}, "Number of replicate readings"},
            {"confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.9, true, {}, "CI level"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"coefficients", "Calibration Curve Parameters", OutputKind::Table, true, {}},
            {"inverse", "Inverse Prediction (Fieller CI)", OutputKind::Table, true, {}},
            {"curve_plot", "Calibration Plot", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        auto xy_res = extract_xy(db, req, "Y", {req.input_str("X")}, 3);
        if (!xy_res) return xy_res.error();
        const auto& xy = xy_res.value();
        const double conf = req.option_double("confidence", 95.0);
        const double m_reps = static_cast<double>(std::max(1, req.option_int("m_reps", 1)));

        Eigen::MatrixXd Xi = add_intercept(xy.X);
        auto ols_res = fit_ols(Xi, xy.y, true);
        if (!ols_res) return ols_res.error();
        const auto& ols = ols_res.value();
        const double a = ols.beta(0);
        const double b = ols.beta(1);
        const double y_new = req.options.contains("y_new") ? req.option_double("y_new", xy.y.mean()) : xy.y.mean();

        const double xbar = xy.X.col(0).mean();
        const double sxx = (xy.X.col(0).array() - xbar).square().sum();
        const double tc = t_crit(conf, static_cast<double>(ols.df_error));
        const double x_hat = (std::abs(b) > 1e-15) ? (y_new - a) / b : 0.0;

        // Fieller's theorem inverse CI
        const double g = (tc * tc * ols.mse) / std::max(b * b * sxx, 1e-15);
        double lo = std::numeric_limits<double>::quiet_NaN();
        double hi = std::numeric_limits<double>::quiet_NaN();
        if (g < 1.0 && std::abs(b) > 1e-15) {
            const double center = xbar + (x_hat - xbar) / (1.0 - g);
            const double rad = (tc * ols.rmse / (std::abs(b) * (1.0 - g))) *
                               std::sqrt((1.0 - g) * (1.0 / m_reps + 1.0 / static_cast<double>(ols.n)) +
                                         (x_hat - xbar) * (x_hat - xbar) / std::max(sxx, 1e-15));
            lo = center - rad;
            hi = center + rad;
        }

        TableOutput inv;
        inv.key = "inverse";
        inv.title = "Inverse Calibration Estimate";
        inv.headers = {"Observed Y", "Replicates (m)", "Estimated X", "Lower " + fmt_num(conf, 3) + "% CI",
                       "Upper " + fmt_num(conf, 3) + "% CI", "Fieller g"};
        inv.rows.push_back({y_new, static_cast<int64_t>(m_reps), x_hat, lo, hi, g});
        if (g >= 1.0) inv.footnotes.push_back("Fieller g >= 1: slope is not significantly different from zero at this confidence level.");

        PlotSpec pl;
        pl.key = "curve_plot";
        pl.title = "Calibration Curve — " + xy.y_name + " vs. " + xy.x_names[0];
        pl.kind = PlotKind::Scatter;
        pl.x_label = xy.x_names[0];
        pl.y_label = xy.y_name;
        PlotSeries pts;
        pts.name = "Standards";
        pts.kind = PlotKind::Scatter;
        pts.x = eigen_to_vec(xy.X.col(0));
        pts.y = eigen_to_vec(xy.y);
        PlotSeries ln;
        ln.name = "Calibration Line";
        ln.kind = PlotKind::Line;
        const double xmin = xy.X.col(0).minCoeff();
        const double xmax = xy.X.col(0).maxCoeff();
        ln.x = {xmin, xmax};
        ln.y = {a + b * xmin, a + b * xmax};
        ln.show_line = true;
        ln.show_markers = false;
        pl.series.push_back(std::move(pts));
        pl.series.push_back(std::move(ln));
        pl.ref_lines.push_back({true, y_new, "Y_new", "#DC2626", "dash"});

        ProcedureOutput out;
        out.procedure_id = "CALIBRATE";
        out.title = "Calibration Model — " + xy.y_name + " vs. " + xy.x_names[0];
        out.scalars["intercept"] = a;
        out.scalars["slope"] = b;
        out.scalars["r_squared"] = ols.r_squared;
        out.scalars["x_estimated"] = x_hat;
        out.scalars["x_lower"] = lo;
        out.scalars["x_upper"] = hi;
        out.scalars["fieller_g"] = g;
        out.tables.push_back(ols_coeff_table(ols, {"Intercept", "Slope"}, conf));
        out.tables.push_back(std::move(inv));
        out.plots.push_back(std::move(pl));
        out.analysis_summary = out.title + ": X_hat = " + fmt_num(x_hat, 5) +
                               " for Y = " + fmt_num(y_new, 5) + " (R² = " + fmt_num(100.0 * ols.r_squared, 4) + "%)";
        job.report_progress(1.0, "Done");
        return out;
    }
};

// =============================================================================
// 7. REGSELECT — Variable Selection (All Subsets / Stepwise)
// =============================================================================
class RegselectProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("REGSELECT", "Regression Variable Selection", "Relate/Multiple Factors/Variable Selection",
                         "Evaluates candidate predictor subsets via all-subsets (k <= 12) or stepwise forward/backward selection ranked by Adj-R², Mallows' Cp, AIC, and BIC.",
                         {"regression", "selection", "stepwise", "AIC", "BIC", "Cp"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Dependent Variable", InputKind::NumericColumn, true, "Response", ""},
            {"X", "Candidate Predictors", InputKind::NumericColumnList, true, "Candidate variables", ""}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"method", "Selection Method", OptionKind::Enum, "all_subsets", 0, 0, false,
             {"all_subsets", "forward", "backward"}, "Search strategy"},
            {"criterion", "Ranking Criterion", OptionKind::Enum, "bic", 0, 0, false,
             {"adj_r2", "cp", "aic", "bic"}, "Criterion for best model"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"subsets", "Model Selection Results", OutputKind::Table, true, {}},
            {"best_model", "Best Model Coefficients", OutputKind::Table, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        const auto x_list = req.input_list("X");
        auto xy_res = extract_xy(db, req, "Y", x_list, x_list.size() + 2);
        if (!xy_res) return xy_res.error();
        const auto& xy = xy_res.value();
        const size_t k = xy.x_names.size();
        const int n = static_cast<int>(xy.y.size());
        const std::string crit = to_lower_str(req.option_str("criterion", "bic"));
        std::string method = to_lower_str(req.option_str("method", "all_subsets"));
        if (method == "all_subsets" && k > 12) method = "forward";

        // Full model MSE for Mallows' Cp
        auto full_res = fit_ols(add_intercept(xy.X), xy.y, true);
        if (!full_res) return full_res.error();
        const double full_mse = std::max(full_res.value().mse, 1e-15);

        struct SubsetEval {
            std::vector<size_t> idx;
            std::string vars;
            double r2{0.0};
            double adj_r2{0.0};
            double cp{0.0};
            double aic{0.0};
            double bic{0.0};
            double mse{0.0};
            OlsResult ols;
        };

        auto eval_subset = [&](const std::vector<size_t>& cols) -> SubsetEval {
            SubsetEval se;
            se.idx = cols;
            Eigen::MatrixXd Xs(n, static_cast<Eigen::Index>(cols.size() + 1));
            Xs.col(0).setOnes();
            for (size_t j = 0; j < cols.size(); ++j) {
                Xs.col(static_cast<Eigen::Index>(j + 1)) = xy.X.col(static_cast<Eigen::Index>(cols[j]));
                if (j > 0) se.vars += ", ";
                se.vars += xy.x_names[cols[j]];
            }
            if (cols.empty()) se.vars = "(Intercept Only)";
            auto r = fit_ols(Xs, xy.y, true);
            if (r) {
                se.ols = r.value();
                se.r2 = se.ols.r_squared;
                se.adj_r2 = se.ols.adj_r_squared;
                se.mse = se.ols.mse;
                se.aic = se.ols.aic;
                se.bic = se.ols.bic;
                const double p_cnt = static_cast<double>(cols.size() + 1);
                se.cp = se.ols.sse / full_mse - (static_cast<double>(n) - 2.0 * p_cnt);
            }
            return se;
        };

        auto score_of = [&](const SubsetEval& s) {
            if (crit == "adj_r2") return -s.adj_r2;
            if (crit == "cp") return std::abs(s.cp - static_cast<double>(s.idx.size() + 1));
            if (crit == "aic") return s.aic;
            return s.bic;
        };

        std::vector<SubsetEval> evals;
        if (method == "all_subsets") {
            const uint32_t total = 1u << static_cast<uint32_t>(k);
            for (uint32_t mask = 1; mask < total; ++mask) {
                std::vector<size_t> cols;
                for (size_t j = 0; j < k; ++j) {
                    if (mask & (1u << static_cast<uint32_t>(j))) cols.push_back(j);
                }
                evals.push_back(eval_subset(cols));
            }
        } else if (method == "forward") {
            std::vector<size_t> active;
            std::vector<bool> used(k, false);
            for (size_t step = 0; step < k; ++step) {
                bool found = false;
                SubsetEval best;
                size_t best_j = 0;
                for (size_t j = 0; j < k; ++j) {
                    if (used[j]) continue;
                    auto cand = active;
                    cand.push_back(j);
                    auto ev = eval_subset(cand);
                    if (!found || score_of(ev) < score_of(best)) {
                        best = std::move(ev);
                        best_j = j;
                        found = true;
                    }
                }
                if (!found) break;
                used[best_j] = true;
                active.push_back(best_j);
                evals.push_back(best);
            }
        } else {
            std::vector<size_t> active(k);
            std::iota(active.begin(), active.end(), 0);
            evals.push_back(eval_subset(active));
            while (active.size() > 1) {
                bool found = false;
                SubsetEval best;
                size_t drop_pos = 0;
                for (size_t pos = 0; pos < active.size(); ++pos) {
                    auto cand = active;
                    cand.erase(cand.begin() + static_cast<std::ptrdiff_t>(pos));
                    auto ev = eval_subset(cand);
                    if (!found || score_of(ev) < score_of(best)) {
                        best = std::move(ev);
                        drop_pos = pos;
                        found = true;
                    }
                }
                if (!found) break;
                active.erase(active.begin() + static_cast<std::ptrdiff_t>(drop_pos));
                evals.push_back(best);
            }
        }

        std::sort(evals.begin(), evals.end(), [&](const SubsetEval& a, const SubsetEval& b) {
            return score_of(a) < score_of(b);
        });

        TableOutput st;
        st.key = "subsets";
        st.title = "Variable Selection Results (" + method + ", ranked by " + crit + ")";
        st.headers = {"Rank", "# Vars", "Included Variables", "R² (%)", "Adj R² (%)", "Mallows Cp", "AIC", "BIC", "MSE"};
        const size_t nshow = std::min<size_t>(evals.size(), 25);
        for (size_t i = 0; i < nshow; ++i) {
            const auto& e = evals[i];
            st.rows.push_back({static_cast<int64_t>(i + 1), static_cast<int64_t>(e.idx.size()),
                               e.vars, 100.0 * e.r2, 100.0 * e.adj_r2, e.cp, e.aic, e.bic, e.mse});
        }

        ProcedureOutput out;
        out.procedure_id = "REGSELECT";
        out.title = "Variable Selection — " + xy.y_name;
        out.tables.push_back(std::move(st));
        if (!evals.empty()) {
            const auto& best = evals.front();
            std::vector<std::string> names = {"CONSTANT"};
            for (size_t j : best.idx) names.push_back(xy.x_names[j]);
            auto bt = ols_coeff_table(best.ols, names, 95.0);
            bt.key = "best_model";
            bt.title = "Best Model Coefficients (" + best.vars + ")";
            out.tables.push_back(std::move(bt));
            out.scalars["best_r_squared"] = best.r2;
            out.scalars["best_adj_r_squared"] = best.adj_r2;
            out.scalars["best_bic"] = best.bic;
            out.scalars["best_aic"] = best.aic;
            out.scalars["best_num_vars"] = static_cast<double>(best.idx.size());
            out.analysis_summary = out.title + ": Best = {" + best.vars + "}, Adj R² = " +
                                   fmt_num(100.0 * best.adj_r2, 4) + "%, BIC = " + fmt_num(best.bic, 4);
        }
        job.report_progress(1.0, "Done");
        return out;
    }
};

// =============================================================================
// 8. RIDGEREG — Ridge Regression Trace
// =============================================================================
class RidgeregProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("RIDGEREG", "Ridge Regression", "Relate/Multiple Factors/Ridge Regression",
                         "Fits L2-penalized ridge regression across a lambda grid with trace, VIF, effective degrees of freedom, and GCV optimal lambda.",
                         {"ridge", "regularization", "multicollinearity", "GCV"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Dependent Variable", InputKind::NumericColumn, true, "Response", ""},
            {"X", "Independent Variables", InputKind::NumericColumnList, true, "Predictors", ""}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"lambda_max", "Max Lambda", OptionKind::Double, 10.0, 0.001, 10000.0, true, {}, "Maximum ridge parameter"},
            {"n_steps", "Grid Steps", OptionKind::Int, 21, 5, 101, true, {}, "Number of lambda values"},
            {"lambda", "Selected Lambda (0 = GCV optimal)", OptionKind::Double, 0.0, 0.0, 10000.0, true, {}, "Specific lambda"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"coefficients", "Ridge Coefficients at Selected Lambda", OutputKind::Table, true, {}},
            {"trace", "Ridge Trace & GCV Table", OutputKind::Table, true, {}},
            {"trace_plot", "Ridge Trace Plot", OutputKind::Plot, true, {}}
        };
    }
    std::vector<SaveItemSpec> save_items() const override {
        return {{"fitted", "Fitted Values", "RIDGE_FITTED", "Predicted Y"}};
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        const auto x_list = req.input_list("X");
        auto xy_res = extract_xy(db, req, "Y", x_list, 4);
        if (!xy_res) return xy_res.error();
        const auto& xy = xy_res.value();
        const Eigen::Index n = xy.y.size();
        const Eigen::Index k = xy.X.cols();
        const double lmax = std::max(1e-4, req.option_double("lambda_max", 10.0));
        const int nsteps = std::clamp(req.option_int("n_steps", 21), 5, 101);
        const double ymean = xy.y.mean();
        const Eigen::VectorXd yc = (xy.y.array() - ymean).matrix();
        const Standardization stdz = standardize_matrix(xy.X);
        const Eigen::MatrixXd Z = stdz.Z;
        const Eigen::MatrixXd ZtZ = Z.transpose() * Z;
        const Eigen::VectorXd Zty = Z.transpose() * yc;
        const double sst = yc.squaredNorm();

        // Build grid starting at 0, then log-spaced up to lmax
        std::vector<double> lambdas;
        lambdas.push_back(0.0);
        for (int s = 1; s < nsteps; ++s) {
            const double frac = static_cast<double>(s - 1) / static_cast<double>(std::max(1, nsteps - 2));
            lambdas.push_back(1e-4 * std::pow(lmax / 1e-4, frac));
        }

        double best_gcv = std::numeric_limits<double>::infinity();
        size_t best_idx = 0;
        std::vector<Eigen::VectorXd> std_betas(lambdas.size());
        std::vector<double> r2s(lambdas.size()), gcvs(lambdas.size()), dfs(lambdas.size());
        std::vector<Eigen::VectorXd> vifs_all(lambdas.size());

        TableOutput trace;
        trace.key = "trace";
        trace.title = "Ridge Trace Summary";
        trace.headers = {"Lambda", "df(eff)", "R² (%)", "GCV", "Max VIF"};
        for (Eigen::Index j = 0; j < k; ++j) trace.headers.push_back("beta*_" + xy.x_names[static_cast<size_t>(j)]);

        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(ZtZ);
        const Eigen::VectorXd evals = es.eigenvalues().cwiseMax(0.0);

        for (size_t i = 0; i < lambdas.size(); ++i) {
            const double lam = lambdas[i];
            Eigen::MatrixXd A = ZtZ + lam * Eigen::MatrixXd::Identity(k, k);
            Eigen::MatrixXd Ainv = A.ldlt().solve(Eigen::MatrixXd::Identity(k, k));
            Eigen::VectorXd bz = Ainv * Zty;
            std_betas[i] = bz;
            const Eigen::VectorXd resid = yc - Z * bz;
            const double sse = resid.squaredNorm();
            r2s[i] = sst > 0.0 ? std::clamp(1.0 - sse / sst, 0.0, 1.0) : 0.0;
            double edf = 0.0;
            for (Eigen::Index j = 0; j < k; ++j) {
                edf += evals(j) / (evals(j) + lam);
            }
            dfs[i] = edf;
            const double denom = std::max(1.0 - (edf + 1.0) / static_cast<double>(n), 1e-6);
            gcvs[i] = (sse / static_cast<double>(n)) / (denom * denom);
            if (gcvs[i] < best_gcv) { best_gcv = gcvs[i]; best_idx = i; }

            // Generalized VIF for ridge: diag( (Z'Z + lam I)^-1 (Z'Z) (Z'Z + lam I)^-1 ) * (n-1)
            Eigen::MatrixXd Vmat = Ainv * ZtZ * Ainv * static_cast<double>(std::max<Eigen::Index>(1, n - 1));
            vifs_all[i] = Vmat.diagonal().cwiseMax(0.0);

            std::vector<CellValue> row = {lam, edf, 100.0 * r2s[i], gcvs[i], vifs_all[i].maxCoeff()};
            for (Eigen::Index j = 0; j < k; ++j) row.push_back(bz(j));
            trace.rows.push_back(std::move(row));
        }

        const double req_lam = req.option_double("lambda", 0.0);
        size_t sel_idx = best_idx;
        if (req_lam > 0.0) {
            auto r = fit_ridge(add_intercept(Z), xy.y, req_lam, true);
            if (r) {
                lambdas.push_back(req_lam);
                std_betas.push_back(r.value().tail(k));
                const Eigen::VectorXd resid = yc - Z * r.value().tail(k);
                r2s.push_back(sst > 0.0 ? std::clamp(1.0 - resid.squaredNorm() / sst, 0.0, 1.0) : 0.0);
                Eigen::MatrixXd A = ZtZ + req_lam * Eigen::MatrixXd::Identity(k, k);
                Eigen::MatrixXd Ainv = A.ldlt().solve(Eigen::MatrixXd::Identity(k, k));
                vifs_all.push_back((Ainv * ZtZ * Ainv * static_cast<double>(std::max<Eigen::Index>(1, n - 1))).diagonal().cwiseMax(0.0));
                sel_idx = lambdas.size() - 1;
            }
        }

        const Eigen::VectorXd bz = std_betas[sel_idx];
        Eigen::VectorXd b_orig(k);
        double intercept = ymean;
        for (Eigen::Index j = 0; j < k; ++j) {
            b_orig(j) = bz(j) / stdz.sd(j);
            intercept -= b_orig(j) * stdz.mean(j);
        }
        Eigen::VectorXd fitted = xy.X * b_orig;
        fitted.array() += intercept;

        TableOutput ct;
        ct.key = "coefficients";
        ct.title = "Ridge Coefficients (lambda = " + fmt_num(lambdas[sel_idx], 5) + ")";
        ct.headers = {"Parameter", "Estimate (Orig.)", "Std. Estimate", "VIF"};
        ct.rows.push_back({"CONSTANT", intercept, std::monostate{}, std::monostate{}});
        for (Eigen::Index j = 0; j < k; ++j) {
            ct.rows.push_back({xy.x_names[static_cast<size_t>(j)], b_orig(j), bz(j), vifs_all[sel_idx](j)});
        }

        PlotSpec tp;
        tp.key = "trace_plot";
        tp.title = "Ridge Trace Plot";
        tp.kind = PlotKind::Line;
        tp.x_label = "Lambda";
        tp.y_label = "Standardized Coefficient";
        for (Eigen::Index j = 0; j < k; ++j) {
            PlotSeries s;
            s.name = xy.x_names[static_cast<size_t>(j)];
            s.kind = PlotKind::Line;
            s.show_line = true;
            s.show_markers = false;
            for (int i = 0; i < nsteps; ++i) {
                s.x.push_back(lambdas[static_cast<size_t>(i)]);
                s.y.push_back(std_betas[static_cast<size_t>(i)](j));
            }
            tp.series.push_back(std::move(s));
        }

        ProcedureOutput out;
        out.procedure_id = "RIDGEREG";
        out.title = "Ridge Regression — " + xy.y_name;
        out.scalars["optimal_lambda"] = lambdas[best_idx];
        out.scalars["selected_lambda"] = lambdas[sel_idx];
        out.scalars["gcv_min"] = best_gcv;
        out.scalars["r_squared"] = r2s[sel_idx];
        out.scalars["intercept"] = intercept;
        out.tables.push_back(std::move(ct));
        out.tables.push_back(std::move(trace));
        out.plots.push_back(std::move(tp));
        out.saveable_columns.push_back(make_saved_numeric("fitted", "RIDGE_FITTED", xy.max_rows, xy.rows, eigen_to_vec(fitted)));
        out.analysis_summary = out.title + ": GCV optimal lambda = " + fmt_num(lambdas[best_idx], 4) +
                               ", R² = " + fmt_num(100.0 * r2s[sel_idx], 4) + "%";
        job.report_progress(1.0, "Done");
        return out;
    }
};

// =============================================================================
// 9. PLS — Partial Least Squares (NIPALS)
// =============================================================================
class PlsProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("PLS", "Partial Least Squares", "Relate/Multiple Factors/Partial Least Squares",
                         "Fits PLS regression via NIPALS algorithm with latent factors, R²X/R²Y explained, VIP scores, and original-scale coefficients.",
                         {"PLS", "NIPALS", "VIP", "latent"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Dependent Variable", InputKind::NumericColumn, true, "Response", ""},
            {"X", "Independent Variables", InputKind::NumericColumnList, true, "Predictors", ""}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"n_components", "Number of Components", OptionKind::Int, 2, 1, 50, true, {}, "Latent factors"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"variance", "Variance Explained by Components", OutputKind::Table, true, {}},
            {"coefficients", "Regression Coefficients & VIP", OutputKind::Table, true, {}},
            {"vip_plot", "VIP Scores Plot", OutputKind::Plot, true, {}}
        };
    }
    std::vector<SaveItemSpec> save_items() const override {
        return {{"fitted", "Fitted Values", "PLS_FITTED", "Predicted Y"}};
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        const auto x_list = req.input_list("X");
        auto xy_res = extract_xy(db, req, "Y", x_list, 4);
        if (!xy_res) return xy_res.error();
        const auto& xy = xy_res.value();
        const Eigen::Index n = xy.y.size();
        const Eigen::Index p = xy.X.cols();
        const Eigen::Index A = std::clamp<Eigen::Index>(
            req.option_int("n_components", 2), 1, std::min(p, n - 1));

        const Standardization sx = standardize_matrix(xy.X);
        const double ymean = xy.y.mean();
        const Eigen::VectorXd yc = (xy.y.array() - ymean).matrix();
        const double ysd = std::sqrt(std::max(yc.squaredNorm() / static_cast<double>(std::max<Eigen::Index>(1, n - 1)), 1e-15));
        Eigen::MatrixXd E = sx.Z;
        Eigen::VectorXd f = yc / ysd;
        const double ssX0 = std::max(E.squaredNorm(), 1e-15);
        const double ssY0 = std::max(f.squaredNorm(), 1e-15);

        Eigen::MatrixXd W(p, A), P(p, A), T(n, A);
        Eigen::VectorXd q(A);
        std::vector<double> r2x(static_cast<size_t>(A)), r2y(static_cast<size_t>(A));

        for (Eigen::Index a = 0; a < A; ++a) {
            Eigen::VectorXd w = E.transpose() * f;
            if (w.norm() < 1e-15) break;
            w.normalize();
            Eigen::VectorXd t = E * w;
            const double ttt = std::max(t.squaredNorm(), 1e-15);
            Eigen::VectorXd pa = (E.transpose() * t) / ttt;
            const double qa = f.dot(t) / ttt;
            E -= t * pa.transpose();
            f -= t * qa;
            W.col(a) = w;
            P.col(a) = pa;
            T.col(a) = t;
            q(a) = qa;
            r2x[static_cast<size_t>(a)] = std::clamp(1.0 - E.squaredNorm() / ssX0, 0.0, 1.0);
            r2y[static_cast<size_t>(a)] = std::clamp(1.0 - f.squaredNorm() / ssY0, 0.0, 1.0);
        }

        // B_std = W (P' W)^-1 q
        Eigen::MatrixXd PtW = P.transpose() * W;
        Eigen::VectorXd b_std = W * pseudoinverse(PtW) * q;
        Eigen::VectorXd b_orig(p);
        double intercept = ymean;
        for (Eigen::Index j = 0; j < p; ++j) {
            b_orig(j) = b_std(j) * ysd / sx.sd(j);
            intercept -= b_orig(j) * sx.mean(j);
        }
        Eigen::VectorXd fitted = xy.X * b_orig;
        fitted.array() += intercept;

        // VIP scores
        Eigen::VectorXd ssy(A);
        double prev_r2y = 0.0;
        for (Eigen::Index a = 0; a < A; ++a) {
            ssy(a) = std::max(0.0, r2y[static_cast<size_t>(a)] - prev_r2y);
            prev_r2y = r2y[static_cast<size_t>(a)];
        }
        const double total_ssy = std::max(ssy.sum(), 1e-15);
        Eigen::VectorXd vip = Eigen::VectorXd::Zero(p);
        for (Eigen::Index j = 0; j < p; ++j) {
            double num = 0.0;
            for (Eigen::Index a = 0; a < A; ++a) {
                num += ssy(a) * W(j, a) * W(j, a);
            }
            vip(j) = std::sqrt(static_cast<double>(p) * num / total_ssy);
        }

        TableOutput vt;
        vt.key = "variance";
        vt.title = "Percent Variance Explained";
        vt.headers = {"Component", "Cumulative R²X (%)", "Cumulative R²Y (%)", "Y-Loading (q)"};
        for (Eigen::Index a = 0; a < A; ++a) {
            vt.rows.push_back({static_cast<int64_t>(a + 1), 100.0 * r2x[static_cast<size_t>(a)],
                               100.0 * r2y[static_cast<size_t>(a)], q(a)});
        }

        TableOutput ct;
        ct.key = "coefficients";
        ct.title = "PLS Regression Coefficients and VIP";
        ct.headers = {"Variable", "Coeff (Orig.)", "Std. Coeff", "VIP"};
        ct.rows.push_back({"CONSTANT", intercept, std::monostate{}, std::monostate{}});
        for (Eigen::Index j = 0; j < p; ++j) {
            ct.rows.push_back({xy.x_names[static_cast<size_t>(j)], b_orig(j), b_std(j), vip(j)});
        }

        PlotSpec vp;
        vp.key = "vip_plot";
        vp.title = "Variable Importance in Projection (VIP)";
        vp.kind = PlotKind::Bar;
        vp.x_label = "Variable";
        vp.y_label = "VIP Score";
        PlotSeries vs;
        vs.name = "VIP";
        vs.kind = PlotKind::Bar;
        for (Eigen::Index j = 0; j < p; ++j) {
            vs.x.push_back(static_cast<double>(j + 1));
            vs.y.push_back(vip(j));
            vs.labels.push_back(xy.x_names[static_cast<size_t>(j)]);
        }
        vp.series.push_back(std::move(vs));
        vp.ref_lines.push_back({true, 1.0, "VIP = 1.0", "#DC2626", "dash"});

        ProcedureOutput out;
        out.procedure_id = "PLS";
        out.title = "Partial Least Squares — " + xy.y_name;
        out.scalars["r2x"] = r2x.back();
        out.scalars["r2y"] = r2y.back();
        out.scalars["n_components"] = static_cast<double>(A);
        out.tables.push_back(std::move(vt));
        out.tables.push_back(std::move(ct));
        out.plots.push_back(std::move(vp));
        out.saveable_columns.push_back(make_saved_numeric("fitted", "PLS_FITTED", xy.max_rows, xy.rows, eigen_to_vec(fitted)));
        out.analysis_summary = out.title + " (" + std::to_string(A) + " factors): R²X = " +
                               fmt_num(100.0 * r2x.back(), 4) + "%, R²Y = " + fmt_num(100.0 * r2y.back(), 4) + "%";
        job.report_progress(1.0, "Done");
        return out;
    }
};

// =============================================================================
// 10. ORTHOREG — Orthogonal / Deming Regression (SVD TLS)
// =============================================================================
class OrthoregProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("ORTHOREG", "Orthogonal Regression", "Relate/One Factor/Orthogonal Regression",
                         "Fits Deming / Orthogonal Total Least Squares regression accounting for measurement error in both X and Y.",
                         {"orthogonal", "deming", "TLS", "method comparison"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Dependent Variable (Y)", InputKind::NumericColumn, true, "Response", ""},
            {"X", "Independent Variable (X)", InputKind::NumericColumn, true, "Predictor", ""}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"error_ratio", "Variance Ratio (Var(Y)/Var(X))", OptionKind::Double, 1.0, 1e-4, 1e4, true, {}, "1.0 = orthogonal regression"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"coefficients", "Orthogonal / Deming Fit", OutputKind::Table, true, {}},
            {"fitted_plot", "Fitted Line Plot", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        auto xy_res = extract_xy(db, req, "Y", {req.input_str("X")}, 3);
        if (!xy_res) return xy_res.error();
        const auto& xy = xy_res.value();
        const double delta = std::max(1e-6, req.option_double("error_ratio", 1.0));
        const Eigen::VectorXd x = xy.X.col(0);
        const Eigen::VectorXd y = xy.y;
        const double mx = x.mean();
        const double my = y.mean();
        const double sd_delta = std::sqrt(delta);

        // Weighted SVD for Deming regression: minimize sum (dy/sqrt(delta))^2 + dx^2
        Eigen::MatrixXd M(x.size(), 2);
        M.col(0) = x.array() - mx;
        M.col(1) = (y.array() - my) / sd_delta;
        Eigen::JacobiSVD<Eigen::MatrixXd> svd(M, Eigen::ComputeFullV);
        const Eigen::Vector2d v_min = svd.matrixV().col(1);
        const double slope = (std::abs(v_min(1)) > 1e-12) ? (-v_min(0) / v_min(1)) * sd_delta : 0.0;
        const double intercept = my - slope * mx;
        const double perp_sse = svd.singularValues()(1) * svd.singularValues()(1);

        TableOutput t;
        t.key = "coefficients";
        t.title = "Orthogonal / Deming Regression";
        t.headers = {"Parameter", "Estimate"};
        t.rows = {
            {"Intercept", intercept},
            {"Slope", slope},
            {"Error Variance Ratio (delta)", delta},
            {"Weighted Orthogonal SSE", perp_sse},
            {"Observations", static_cast<int64_t>(x.size())}
        };

        PlotSpec pl;
        pl.key = "fitted_plot";
        pl.title = "Orthogonal Regression — " + xy.y_name + " vs. " + xy.x_names[0];
        pl.kind = PlotKind::Scatter;
        pl.x_label = xy.x_names[0];
        pl.y_label = xy.y_name;
        PlotSeries pts;
        pts.name = "Data";
        pts.kind = PlotKind::Scatter;
        pts.x = eigen_to_vec(x);
        pts.y = eigen_to_vec(y);
        PlotSeries ln;
        ln.name = "Deming Line";
        ln.kind = PlotKind::Line;
        ln.x = {x.minCoeff(), x.maxCoeff()};
        ln.y = {intercept + slope * x.minCoeff(), intercept + slope * x.maxCoeff()};
        ln.show_line = true;
        ln.show_markers = false;
        pl.series.push_back(std::move(pts));
        pl.series.push_back(std::move(ln));

        ProcedureOutput out;
        out.procedure_id = "ORTHOREG";
        out.title = pl.title;
        out.scalars["intercept"] = intercept;
        out.scalars["slope"] = slope;
        out.scalars["orthogonal_sse"] = perp_sse;
        out.tables.push_back(std::move(t));
        out.plots.push_back(std::move(pl));
        out.analysis_summary = out.title + ": Y = " + fmt_num(intercept, 5) + " + " + fmt_num(slope, 5) + "*X";
        job.report_progress(1.0, "Done");
        return out;
    }
};

// =============================================================================
// 11. PIECEWISE — Segmented / Piecewise Linear Regression
// =============================================================================
class PiecewiseProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("PIECEWISE", "Piecewise Linear Regression", "Relate/One Factor/Piecewise Linear Regression",
                         "Fits a continuous two-segment linear model with optimal breakpoint (knot) selected by SSE minimization.",
                         {"piecewise", "segmented", "knot", "changepoint"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Dependent Variable", InputKind::NumericColumn, true, "Response", ""},
            {"X", "Independent Variable", InputKind::NumericColumn, true, "Predictor", ""}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"knot", "Fixed Knot (blank/NaN = auto)", OptionKind::Double, 0.0, 0, 0, false, {}, "Breakpoint location"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"coefficients", "Piecewise Coefficients", OutputKind::Table, true, {}},
            {"fitted_plot", "Segmented Fit Plot", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        auto xy_res = extract_xy(db, req, "Y", {req.input_str("X")}, 6);
        if (!xy_res) return xy_res.error();
        const auto& xy = xy_res.value();
        const Eigen::VectorXd x = xy.X.col(0);
        const Eigen::Index n = x.size();

        auto fit_knot = [&](double k) {
            Eigen::MatrixXd Xd(n, 3);
            Xd.col(0).setOnes();
            Xd.col(1) = x;
            Xd.col(2) = (x.array() - k).cwiseMax(0.0).matrix();
            return fit_ols(Xd, xy.y, true);
        };

        auto sse_at = [&](double k) -> double {
            auto r = fit_knot(k);
            return r ? r.value().sse : 1e300;
        };

        std::vector<double> xs = eigen_to_vec(x);
        std::sort(xs.begin(), xs.end());
        const double a = xs[static_cast<size_t>(0.1 * static_cast<double>(xs.size()))];
        const double b = xs[static_cast<size_t>(0.9 * static_cast<double>(xs.size() - 1))];

        double best_knot = 0.5 * (a + b);
        if (req.options.contains("knot") && req.options["knot"].is_number() &&
            req.option_double("knot", 0.0) != 0.0) {
            best_knot = req.option_double("knot", best_knot);
        } else {
            // Coarse grid + Brent refine
            double best_sse = 1e300;
            double lo_b = a, hi_b = b;
            const int G = 30;
            for (int i = 0; i <= G; ++i) {
                const double g = a + (b - a) * static_cast<double>(i) / static_cast<double>(G);
                const double s = sse_at(g);
                if (s < best_sse) {
                    best_sse = s;
                    best_knot = g;
                    lo_b = std::max(a, g - (b - a) / static_cast<double>(G));
                    hi_b = std::min(b, g + (b - a) / static_cast<double>(G));
                }
            }
            auto opt = minimize_1d(sse_at, lo_b, hi_b, 1e-6, 100);
            if (!opt.x.empty()) best_knot = opt.x[0];
        }

        auto ols_res = fit_knot(best_knot);
        if (!ols_res) return ols_res.error();
        const auto& ols = ols_res.value();

        ProcedureOutput out;
        out.procedure_id = "PIECEWISE";
        out.title = "Piecewise Linear Regression — " + xy.y_name;
        out.scalars["knot"] = best_knot;
        out.scalars["r_squared"] = ols.r_squared;
        out.scalars["slope_1"] = ols.beta(1);
        out.scalars["slope_2"] = ols.beta(1) + ols.beta(2);
        out.scalars["rmse"] = ols.rmse;

        auto ct = ols_coeff_table(ols, {"Intercept", "Slope (X <= knot)", "Slope Change (X > knot)"}, 95.0);
        ct.footnotes.push_back("Estimated breakpoint (knot) = " + fmt_num(best_knot, 5) +
                               " | Second-segment slope = " + fmt_num(ols.beta(1) + ols.beta(2), 5));
        out.tables.push_back(std::move(ct));
        out.tables.push_back(ols_summary_table(ols));

        PlotSpec pl;
        pl.key = "fitted_plot";
        pl.title = out.title;
        pl.kind = PlotKind::Scatter;
        pl.x_label = xy.x_names[0];
        pl.y_label = xy.y_name;
        PlotSeries pts;
        pts.name = "Observed";
        pts.kind = PlotKind::Scatter;
        pts.x = eigen_to_vec(x);
        pts.y = eigen_to_vec(xy.y);
        PlotSeries seg;
        seg.name = "Piecewise Fit";
        seg.kind = PlotKind::Line;
        const double xmin = xs.front();
        const double xmax = xs.back();
        seg.x = {xmin, best_knot, xmax};
        seg.y = {ols.beta(0) + ols.beta(1) * xmin,
                 ols.beta(0) + ols.beta(1) * best_knot,
                 ols.beta(0) + ols.beta(1) * xmax + ols.beta(2) * std::max(0.0, xmax - best_knot)};
        seg.show_line = true;
        seg.show_markers = false;
        pl.series.push_back(std::move(pts));
        pl.series.push_back(std::move(seg));
        pl.ref_lines.push_back({false, best_knot, "Knot", "#DC2626", "dash"});
        out.plots.push_back(std::move(pl));
        out.analysis_summary = out.title + ": knot = " + fmt_num(best_knot, 4) +
                               ", R² = " + fmt_num(100.0 * ols.r_squared, 4) + "%";
        job.report_progress(1.0, "Done");
        return out;
    }
};

// =============================================================================
// 12. QUANTILEREG — Quantile Regression via IRLS
// =============================================================================
class QuantileregProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("QUANTILEREG", "Quantile Regression", "Relate/Multiple Factors/Quantile Regression",
                         "Estimates conditional quantile regression parameters for quantile tau in (0, 1) using smoothed IRLS.",
                         {"quantile", "median", "L1", "robust regression"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Dependent Variable", InputKind::NumericColumn, true, "Response", ""},
            {"X", "Independent Variables", InputKind::NumericColumnList, true, "Predictors", ""}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"tau", "Quantile (tau)", OptionKind::Double, 0.5, 0.01, 0.99, true, {}, "0.5 = median regression"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"coefficients", "Quantile Regression Coefficients", OutputKind::Table, true, {}},
            {"summary", "Model Summary", OutputKind::Table, true, {}}
        };
    }
    std::vector<SaveItemSpec> save_items() const override {
        return {{"fitted", "Fitted Values", "QREG_FITTED", "Predicted quantile"}};
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        const auto x_list = req.input_list("X");
        auto xy_res = extract_xy(db, req, "Y", x_list, x_list.size() + 2);
        if (!xy_res) return xy_res.error();
        const auto& xy = xy_res.value();
        const double tau = std::clamp(req.option_double("tau", 0.5), 0.01, 0.99);
        const Eigen::MatrixXd Xi = add_intercept(xy.X);
        const Eigen::Index n = Xi.rows();
        const Eigen::Index p = Xi.cols();

        auto ols0 = fit_ols(Xi, xy.y, true);
        if (!ols0) return ols0.error();
        Eigen::VectorXd beta = ols0.value().beta;
        const double eps = 1e-6 * std::max(1.0, ols0.value().rmse);

        for (int iter = 0; iter < 60; ++iter) {
            Eigen::VectorXd r = xy.y - Xi * beta;
            Eigen::VectorXd w(n);
            for (Eigen::Index i = 0; i < n; ++i) {
                const double wt = (r(i) >= 0.0) ? tau : (1.0 - tau);
                w(i) = wt / std::max(std::abs(r(i)), eps);
            }
            auto wr = fit_ols(Xi, xy.y, true, w);
            if (!wr) break;
            const double diff = (wr.value().beta - beta).norm();
            beta = wr.value().beta;
            if (diff < 1e-7) break;
        }

        const Eigen::VectorXd fitted = Xi * beta;
        const Eigen::VectorXd resid = xy.y - fitted;
        auto check_loss = [&](const Eigen::VectorXd& e) {
            double s = 0.0;
            for (Eigen::Index i = 0; i < e.size(); ++i) {
                s += e(i) * (tau - (e(i) < 0.0 ? 1.0 : 0.0));
            }
            return s;
        };
        const double loss_fit = check_loss(resid);
        std::vector<double> ys = eigen_to_vec(xy.y);
        const double qy = percentile_sorted(clean_and_sort(ys), 100.0 * tau);
        const Eigen::VectorXd y_centered_q = (xy.y.array() - qy).matrix();
        const double loss_null = check_loss(y_centered_q);
        const double pseudo_r1 = (loss_null > 1e-15) ? std::clamp(1.0 - loss_fit / loss_null, 0.0, 1.0) : 0.0;

        TableOutput ct;
        ct.key = "coefficients";
        ct.title = "Quantile Regression Coefficients (tau = " + fmt_num(tau, 3) + ")";
        ct.headers = {"Parameter", "Estimate"};
        ct.rows.push_back({"CONSTANT", beta(0)});
        for (Eigen::Index j = 1; j < p; ++j) {
            ct.rows.push_back({xy.x_names[static_cast<size_t>(j - 1)], beta(j)});
        }

        TableOutput sm;
        sm.key = "summary";
        sm.title = "Quantile Model Summary";
        sm.headers = {"Statistic", "Value"};
        sm.rows = {
            {"Quantile (tau)", tau},
            {"Check Loss (Model)", loss_fit},
            {"Check Loss (Null)", loss_null},
            {"Pseudo R1 (Koenker-Machado)", pseudo_r1},
            {"Observations", static_cast<int64_t>(n)}
        };

        ProcedureOutput out;
        out.procedure_id = "QUANTILEREG";
        out.title = "Quantile Regression (tau = " + fmt_num(tau, 3) + ") — " + xy.y_name;
        out.scalars["tau"] = tau;
        out.scalars["pseudo_r1"] = pseudo_r1;
        out.scalars["check_loss"] = loss_fit;
        for (Eigen::Index j = 0; j < p; ++j) out.scalars["beta_" + std::to_string(j)] = beta(j);
        out.tables.push_back(std::move(ct));
        out.tables.push_back(std::move(sm));
        out.saveable_columns.push_back(make_saved_numeric("fitted", "QREG_FITTED", xy.max_rows, xy.rows, eigen_to_vec(fitted)));
        out.analysis_summary = out.title + ": Pseudo R1 = " + fmt_num(pseudo_r1, 4);
        job.report_progress(1.0, "Done");
        return out;
    }
};

}  // namespace

void register_regression_procedures(ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<SregProcedure>());
    registry.register_procedure(std::make_shared<MregProcedure>());
    registry.register_procedure(std::make_shared<PolyregProcedure>());
    registry.register_procedure(std::make_shared<NonlinregProcedure>());
    registry.register_procedure(std::make_shared<CompareregProcedure>());
    registry.register_procedure(std::make_shared<CalibrateProcedure>());
    registry.register_procedure(std::make_shared<RegselectProcedure>());
    registry.register_procedure(std::make_shared<RidgeregProcedure>());
    registry.register_procedure(std::make_shared<PlsProcedure>());
    registry.register_procedure(std::make_shared<OrthoregProcedure>());
    registry.register_procedure(std::make_shared<PiecewiseProcedure>());
    registry.register_procedure(std::make_shared<QuantileregProcedure>());
}

}  // namespace st::proc::relate
