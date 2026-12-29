// =============================================================================
//  relate_regression.cpp — least-squares regression procedures
//  (SREG, MREG, POLYREG, COMPAREREG, CALIBRATE, REGSELECT, RIDGEREG, PLS, ORTHOREG)
// =============================================================================

#include "relate_fit.hpp"

#include <functional>
#include <memory>

namespace st::proc::relate {

using namespace st::engine;
using namespace st::math;

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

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
    auto xnz = [](double x, double) { return x != 0.0; };
    auto ynz = [](double, double y) { return y != 0.0; };
    auto bothnz = [](double x, double y) { return x != 0.0 && y != 0.0; };
    auto xnn = [](double x, double) { return x >= 0.0; };
    auto ynn = [](double, double y) { return y >= 0.0; };
    auto bothnn = [](double x, double y) { return x >= 0.0 && y >= 0.0; };
    auto xnn_ypos = [](double x, double y) { return x >= 0.0 && y > 0.0; };
    auto xnn_ynz = [](double x, double y) { return x >= 0.0 && y != 0.0; };
    auto xpos_ynn = [](double x, double y) { return x > 0.0 && y >= 0.0; };
    auto xnz_ynn = [](double x, double y) { return x != 0.0 && y >= 0.0; };
    auto xnz_ypos = [](double x, double y) { return x != 0.0 && y > 0.0; };
    auto xpos_ynz = [](double x, double y) { return x > 0.0 && y != 0.0; };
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
         [](double a, double b, double x) { return x != 0.0 ? a + b / x : std::numeric_limits<double>::quiet_NaN(); }},
        {"reciprocal_y", "Reciprocal-Y", "Y = 1/(a + b*X)", ynz, id_fn,
         [](double y) { return 1.0 / y; }, [](double z) { return z != 0.0 ? 1.0 / z : std::numeric_limits<double>::quiet_NaN(); },
         [](double a, double b, double x) { double d = a + b * x; return d != 0.0 ? 1.0 / d : std::numeric_limits<double>::quiet_NaN(); }},
        {"double_reciprocal", "Double Reciprocal", "Y = 1/(a + b/X)", bothnz,
         [](double x) { return 1.0 / x; }, [](double y) { return 1.0 / y; },
         [](double z) { return z != 0.0 ? 1.0 / z : std::numeric_limits<double>::quiet_NaN(); },
         [](double a, double b, double x) { double d = (x != 0.0) ? (a + b / x) : 0.0; return d != 0.0 ? 1.0 / d : std::numeric_limits<double>::quiet_NaN(); }},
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
         [](double a, double b, double x) { return x != 0.0 ? std::exp(a + b / x) : std::numeric_limits<double>::quiet_NaN(); }},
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
         [](double a, double b, double x) { if (x == 0.0) return std::numeric_limits<double>::quiet_NaN(); double z = a + b / x; return z * z; }},
        {"recip_y_sqrt_x", "Reciprocal-Y Square Root-X", "Y = 1/(a + b*sqrt(X))", xnn_ynz,
         [](double x) { return std::sqrt(x); }, [](double y) { return 1.0 / y; },
         [](double z) { return z != 0.0 ? 1.0 / z : std::numeric_limits<double>::quiet_NaN(); },
         [](double a, double b, double x) { if (x < 0.0) return std::numeric_limits<double>::quiet_NaN(); double d = a + b * std::sqrt(x); return d != 0.0 ? 1.0 / d : std::numeric_limits<double>::quiet_NaN(); }},
        {"recip_y_log_x", "Reciprocal-Y Log-X", "Y = 1/(a + b*ln(X))", xpos_ynz,
         [](double x) { return std::log(x); }, [](double y) { return 1.0 / y; },
         [](double z) { return z != 0.0 ? 1.0 / z : std::numeric_limits<double>::quiet_NaN(); },
         [](double a, double b, double x) { if (x <= 0.0) return std::numeric_limits<double>::quiet_NaN(); double d = a + b * std::log(x); return d != 0.0 ? 1.0 / d : std::numeric_limits<double>::quiet_NaN(); }},
        {"log_y_sq_x", "Log-Y Square-X", "Y = exp(a + b*X^2)", ypos,
         [](double x) { return x * x; }, [](double y) { return std::log(y); },
         [](double z) { return std::exp(z); },
         [](double a, double b, double x) { return std::exp(a + b * x * x); }},
        {"square_x", "Square-X", "Y = a + b*X^2", always,
         [](double x) { return x * x; }, id_fn, id_fn,
         [](double a, double b, double x) { return a + b * x * x; }}
    };
}

// Limits for Y from limits on the transformed scale. A decreasing transform swaps them. The
// reciprocal has no finite limits when the interval contains 0, and square roots cannot be
// negative, so that part of the interval is cut off.
std::pair<double, double> back_limits(const SregModelSpec& m, double lo, double hi) {
    const bool reciprocal = m.id == "reciprocal_y" || m.id == "double_reciprocal" || m.id.rfind("recip_y", 0) == 0;
    const bool root = m.id == "double_sqrt" || m.id.rfind("sqrt_y", 0) == 0;
    if (reciprocal && !(lo > 0.0) && !(hi < 0.0)) return {kNaN, kNaN};
    if (root) {
        lo = std::max(lo, 0.0);
        hi = std::max(hi, 0.0);
    }
    const double a = m.inv_ty(lo);
    const double b = m.inv_ty(hi);
    return {std::min(a, b), std::max(a, b)};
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
            {"predict_x", "Predict at X", OptionKind::Double, nullptr, 0, 0, false, {}, "Optional X value for prediction"},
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

        size_t chosen = models.size();
        for (size_t i = 0; i < models.size(); ++i) {
            if (models[i].id == model_id) { chosen = i; break; }
        }
        if (chosen == models.size()) return invalid_argument("SREG: unknown model \"" + model_id + "\".");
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

        const Eigen::MatrixXd Xt = vec_to_eigen(tx_v);
        const Eigen::VectorXd yt = vec_to_eigen(ty_v);
        auto fit_res = fit_lm(Xt, yt);
        if (!fit_res) return fit_res.error();
        const LmFit& fit = fit_res.value();
        const auto& ols = fit.ols;
        if (fit.df_model == 0) {
            return invalid_argument("SREG: " + xy.x_names[0] + " is constant, so no slope can be estimated.");
        }

        ProcedureOutput out;
        if (tx_v.size() < static_cast<size_t>(n)) {
            out.warnings.push_back(std::to_string(static_cast<size_t>(n) - tx_v.size()) +
                                   " observations outside the domain of the " + m.name + " model were not used.");
        }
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

        out.tables.push_back(lm_coeff_table(fit, {"Intercept (a)", "Slope (b)"}, conf));
        out.tables.push_back(lm_anova_table(fit));
        TableOutput summ = lm_summary_table(fit);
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
                auto cor = fit_lm(vec_to_eigen(cx), vec_to_eigen(cy));
                if (!cor || cor.value().df_model == 0) continue;
                const auto& co = cor.value().ols;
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
            // R² values are comparable only between fits to the same observations, so models that
            // cannot use every row come last and are not ranked.
            const auto complete = [&](const CompRow& row) { return row.n_valid == static_cast<int64_t>(n); };
            std::stable_sort(rows.begin(), rows.end(), [&](const CompRow& a, const CompRow& b) {
                if (complete(a) != complete(b)) return complete(a);
                return (std::isnan(a.r2) ? -1.0 : a.r2) > (std::isnan(b.r2) ? -1.0 : b.r2);
            });
            TableOutput ct;
            ct.key = "comparison";
            ct.title = "Comparison of Alternative Models";
            ct.headers = {"Model", "Formula", "Correlation", "R-Squared (%)", "Original-Scale SSE", "N"};
            for (const auto& cr : rows) {
                ct.rows.push_back({cr.name, cr.formula, cr.corr, 100.0 * cr.r2, cr.sse_orig, cr.n_valid});
            }
            if (!rows.empty() && !complete(rows.back())) {
                ct.footnotes.push_back("Models with N below " + std::to_string(n) +
                                       " are undefined for some observations; they are listed last and their "
                                       "statistics are not comparable with the others.");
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
        if (const auto px = optional_number(req, "predict_x")) {
            const double tpx = m.valid(*px, 1.0) ? m.tx(*px) : kNaN;
            if (std::isfinite(tpx)) {
                const auto pred = fit.predict(Eigen::VectorXd::Constant(1, tpx));
                const double tc = t_crit(conf, static_cast<double>(ols.df_error));
                const auto [lo, hi] = back_limits(m, pred.mean - tc * pred.se_obs, pred.mean + tc * pred.se_obs);
                out.scalars["predicted_y"] = m.inv_ty(pred.mean);
                out.scalars["pred_lower"] = lo;
                out.scalars["pred_upper"] = hi;
                if (std::isnan(lo) && !std::isnan(pred.se_obs)) {
                    out.warnings.push_back("The prediction limits at " + xy.x_names[0] + " = " + fmt_num(*px, 6) +
                                           " are unbounded in the reciprocal model, so none are shown.");
                }
            } else {
                out.warnings.push_back("No prediction: " + xy.x_names[0] + " = " + fmt_num(*px, 6) +
                                       " is outside the domain of the " + m.name + " model.");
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
            const auto at = fit.predict(Eigen::VectorXd::Constant(1, tgx));
            const double fy = m.inv_ty(at.mean);
            if (!std::isfinite(fy)) continue;
            line_s.x.push_back(gx);
            line_s.y.push_back(fy);
            const auto [lo, hi] = back_limits(m, at.mean - tc * at.se_mean, at.mean + tc * at.se_mean);
            if (std::isfinite(lo) && std::isfinite(hi)) {
                ci_lo.x.push_back(gx);
                ci_lo.y.push_back(lo);
                ci_hi.x.push_back(gx);
                ci_hi.y.push_back(hi);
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
        CompleteXY xy = std::move(xy_res).value();
        const bool has_int = req.option_bool("intercept", true);
        const double conf = req.option_double("confidence", 95.0);

        ProcedureOutput out;
        Eigen::VectorXd weights;
        if (const std::string wname = req.input_str("Weights"); !wname.empty()) {
            auto wc = get_col(db, wname, "Weights");
            if (!wc) return wc.error();
            std::vector<Eigen::Index> keep;
            std::vector<double> kept_w;
            std::vector<size_t> kept_rows;
            for (size_t i = 0; i < xy.rows.size(); ++i) {
                const double w = wc.value()->as_double(xy.rows[i]);
                if (w < 0.0) {
                    return invalid_argument("MREG: weight in " + wc.value()->name + " is negative in row " +
                                            std::to_string(xy.rows[i] + 1) + ".");
                }
                if (!st::core::is_finite_data(w) || w == 0.0) continue;
                keep.push_back(static_cast<Eigen::Index>(i));
                kept_w.push_back(w);
                kept_rows.push_back(xy.rows[i]);
            }
            if (keep.size() < x_list.size() + 2) {
                return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                            "Need at least " + std::to_string(x_list.size() + 2) +
                                                " observations with a positive weight, found " +
                                                std::to_string(keep.size()));
            }
            if (keep.size() < xy.rows.size()) {
                out.warnings.push_back(std::to_string(xy.rows.size() - keep.size()) +
                                       " rows with a zero or missing weight were not used.");
                xy.X = Eigen::MatrixXd(xy.X(keep, Eigen::placeholders::all));
                xy.y = Eigen::VectorXd(xy.y(keep));
                xy.rows = std::move(kept_rows);
            }
            weights = vec_to_eigen(kept_w);
        }

        auto fit_res = fit_lm(xy.X, xy.y, has_int, weights);
        if (!fit_res) return fit_res.error();
        const LmFit& fit = fit_res.value();
        const auto& ols = fit.ols;

        const Eigen::VectorXd vifs = compute_vif(xy.X);
        std::vector<std::string> term_names;
        if (has_int) term_names.push_back("CONSTANT");
        for (const auto& xn : xy.x_names) term_names.push_back(xn);
        if (const std::string alias = aliased_warning(fit.aliased, term_names); !alias.empty()) {
            out.warnings.push_back(alias);
        }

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
        double max_cook = kNaN;
        for (double c : ols.cooks_d) {
            if (std::isfinite(c)) max_cook = std::isnan(max_cook) ? c : std::max(max_cook, c);
        }
        double max_vif = 1.0;
        for (double v : vifs) {
            if (!std::isnan(v)) max_vif = std::max(max_vif, v);
        }
        out.scalars["max_cooks_d"] = max_cook;
        out.scalars["max_vif"] = max_vif;
        out.scalars["rank"] = static_cast<double>(fit.rank);
        for (int j = 0; j < ols.p; ++j) {
            if (!fit.aliased[static_cast<size_t>(j)]) out.scalars["beta_" + std::to_string(j)] = ols.beta(j);
        }

        out.tables.push_back(lm_coeff_table(fit, term_names, conf, has_int ? &vifs : nullptr));
        out.tables.push_back(lm_anova_table(fit));
        out.tables.push_back(lm_summary_table(fit));

        // Studentized residuals & diagnostics
        std::vector<double> stud(static_cast<size_t>(ols.n), 0.0);
        TableOutput dt;
        dt.key = "diagnostics";
        dt.title = "Observation Diagnostics (Top Influential)";
        dt.headers = {"Row", "Observed", "Predicted", "Residual", "Studentized Resid", "Leverage", "Cook's D"};
        std::vector<size_t> order(static_cast<size_t>(ols.n));
        std::iota(order.begin(), order.end(), 0);
        for (int i = 0; i < ols.n; ++i) {
            // Undefined for an exact fit and for a point that determines its own fitted value.
            const double free = 1.0 - ols.leverage(i);
            const double root_w = weights.size() > 0 ? std::sqrt(weights(i)) : 1.0;
            const double denom = free > 1e-10 ? ols.rmse * std::sqrt(free) : 0.0;
            stud[static_cast<size_t>(i)] = denom > 0.0 ? root_w * ols.residuals(i) / denom : kNaN;
        }
        const auto influence = [&](size_t i) {
            const double c = ols.cooks_d(static_cast<Eigen::Index>(i));
            return std::isfinite(c) ? c : -1.0;
        };
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return influence(a) > influence(b); });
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

// Polynomials orthogonal over the data points, built with the three-term recurrence.
struct OrthogonalBasis {
    double center{0.0};
    double half{1.0};
    Eigen::MatrixXd Q;     // n x (degree + 1), root mean square 1
    Eigen::MatrixXd in_u;  // column j: coefficients of polynomial j in powers of u

    // Coefficients in powers of x, from u = (x - center) / half.
    [[nodiscard]] Eigen::MatrixXd in_x() const {
        const Eigen::Index p = in_u.rows();
        Eigen::MatrixXd powers = Eigen::MatrixXd::Zero(p, p);  // column j: u^j in powers of x
        powers(0, 0) = 1.0;
        for (Eigen::Index j = 1; j < p; ++j) {
            for (Eigen::Index i = 0; i < j; ++i) {
                powers(i, j) -= powers(i, j - 1) * center / half;
                powers(i + 1, j) += powers(i, j - 1) / half;
            }
        }
        return powers * in_u;
    }
};

OrthogonalBasis make_orthogonal_basis(const Eigen::VectorXd& x, int degree) {
    OrthogonalBasis b;
    b.center = 0.5 * (x.minCoeff() + x.maxCoeff());
    b.half = 0.5 * (x.maxCoeff() - x.minCoeff());
    const Eigen::ArrayXd u = (x.array() - b.center) / b.half;
    const Eigen::Index p = degree + 1;
    b.Q = Eigen::MatrixXd::Ones(x.size(), p);
    b.in_u = Eigen::MatrixXd::Zero(p, p);
    b.in_u(0, 0) = 1.0;
    for (Eigen::Index j = 1; j < p; ++j) {
        b.Q.col(j) = (u * b.Q.col(j - 1).array()).matrix();
        b.in_u.col(j).tail(p - 1) = b.in_u.col(j - 1).head(p - 1);
        for (int pass = 0; pass < 2; ++pass) {
            for (Eigen::Index i = 0; i < j; ++i) {
                const double c = b.Q.col(i).dot(b.Q.col(j)) / b.Q.col(i).squaredNorm();
                b.Q.col(j) -= c * b.Q.col(i);
                b.in_u.col(j) -= c * b.in_u.col(i);
            }
        }
        const double rms = std::sqrt(b.Q.col(j).squaredNorm() / static_cast<double>(x.size()));
        b.Q.col(j) /= rms;
        b.in_u.col(j) /= rms;
    }
    return b;
}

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
        const int max_deg = std::max(1, req.option_int("degree", 2));
        const double conf = req.option_double("confidence", 95.0);

        const Eigen::VectorXd x = xy.X.col(0);

        // Sequential fits for ANOVA
        TableOutput seq;
        seq.key = "anova";
        seq.title = "Sequential Analysis of Variance";
        seq.headers = {"Degree / Term", "Seq SS", "Df", "Mean Square", "F-Ratio", "P-Value", "R² (%)", "Adj R² (%)"};
        const std::set<double> distinct(x.begin(), x.end());
        if (static_cast<size_t>(max_deg) >= distinct.size()) {
            return invalid_argument("POLYREG: " + xy.x_names[0] + " has " + std::to_string(distinct.size()) +
                                    " different values, so the highest possible degree is " +
                                    std::to_string(distinct.size() - 1) + ".");
        }
        if (max_deg > 10) return invalid_argument("POLYREG: the highest supported degree is 10.");

        // The fit uses polynomials that are orthogonal over the data, in u = (x - center) / half
        // range. Powers of x are nearly collinear; these are not, at any degree or scale.
        const OrthogonalBasis basis = make_orthogonal_basis(x, max_deg);
        double prev_sse = (xy.y.array() - xy.y.mean()).square().sum();
        LmFit final_fit;
        for (int d = 1; d <= max_deg; ++d) {
            auto r = fit_lm(basis.Q.middleCols(1, d), xy.y);
            if (!r) return r.error();
            const auto& o = r.value().ols;
            const double seq_ss = std::max(0.0, prev_sse - o.sse);
            const double f_seq = o.mse > 0.0 ? seq_ss / o.mse : wald_ratio(seq_ss, o.mse);
            const double p_seq = upper_f_p(f_seq, 1.0, static_cast<double>(o.df_error));
            seq.rows.push_back({"Order " + std::to_string(d) + " (X^" + std::to_string(d) + ")",
                                seq_ss, int64_t{1}, seq_ss, f_seq, p_seq,
                                100.0 * o.r_squared, 100.0 * o.adj_r_squared});
            prev_sse = o.sse;
            if (d == max_deg) final_fit = std::move(r).value();
        }
        const Eigen::VectorXd u_coef = basis.in_u * final_fit.ols.beta;
        reparametrize(final_fit, basis.in_x());
        const OlsResult& final_ols = final_fit.ols;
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

        if (final_ols.df_error <= 0) {
            out.warnings.push_back("The polynomial passes through every observation, so no residual degrees of freedom "
                                   "are left for standard errors or tests.");
        }
        out.tables.push_back(lm_coeff_table(final_fit, terms, conf));
        out.tables.push_back(std::move(seq));
        out.tables.push_back(lm_summary_table(final_fit));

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
            const double gu = (gx - basis.center) / basis.half;
            double gy = 0.0;
            for (int d = max_deg; d >= 0; --d) gy = gy * gu + u_coef(d);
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
            const std::string g = gc->as_double(r) == 0.0 ? std::string("0") : gc->as_string(r);  // -0 is 0
            gv.push_back(g);
            uniq.insert(g);
        }
        const std::vector<std::string> groups(uniq.begin(), uniq.end());
        const size_t G = groups.size();
        const size_t N = yv.size();
        if (G < 2 || N < 2 * G + 1) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "COMPAREREG requires at least 2 groups and sufficient observations per group.");
        }
        std::unordered_map<std::string, size_t> gmap;
        for (size_t g = 0; g < G; ++g) gmap[groups[g]] = g;

        // Sums of squares about the group means and about the overall mean. Deviations are taken
        // first, so nothing depends on the size or offset of the data.
        struct Moments {
            double n{0.0}, mx{0.0}, my{0.0}, sxx{0.0}, sxy{0.0}, syy{0.0};
        };
        const auto moments_of = [&](auto&& include) {
            Moments m;
            for (size_t i = 0; i < N; ++i) {
                if (!include(i)) continue;
                m.n += 1.0;
                m.mx += (xv[i] - m.mx) / m.n;
                m.my += (yv[i] - m.my) / m.n;
            }
            for (size_t i = 0; i < N; ++i) {
                if (!include(i)) continue;
                m.sxx += (xv[i] - m.mx) * (xv[i] - m.mx);
                m.sxy += (xv[i] - m.mx) * (yv[i] - m.my);
                m.syy += (yv[i] - m.my) * (yv[i] - m.my);
            }
            return m;
        };
        std::vector<size_t> member(N);
        for (size_t i = 0; i < N; ++i) member[i] = gmap[gv[i]];
        std::vector<Moments> group(G);
        std::vector<std::string> flat;
        double sxx_within = 0.0;
        double sxy_within = 0.0;
        for (size_t g = 0; g < G; ++g) {
            group[g] = moments_of([&](size_t i) { return member[i] == g; });
            if (!(group[g].sxx > 1e-26 * group[g].n * group[g].mx * group[g].mx)) flat.push_back(groups[g]);
            sxx_within += group[g].sxx;
            sxy_within += group[g].sxy;
        }
        if (!flat.empty()) {
            return invalid_argument("COMPAREREG: no line can be fitted for groups with fewer than two different values of " +
                                    xc->name + ": " + join_names(flat) + ". Exclude those rows and run again.");
        }
        const Moments all = moments_of([](size_t) { return true; });
        const double slope_common = all.sxy / all.sxx;
        const double slope_within = sxy_within / sxx_within;
        double sse_common = 0.0, sse_parallel = 0.0, sse_separate = 0.0, size2 = 0.0;
        for (size_t i = 0; i < N; ++i) {
            const Moments& m = group[member[i]];
            const double r1 = (yv[i] - all.my) - slope_common * (xv[i] - all.mx);
            const double r2 = (yv[i] - m.my) - slope_within * (xv[i] - m.mx);
            const double r3 = (yv[i] - m.my) - m.sxy / m.sxx * (xv[i] - m.mx);
            sse_common += r1 * r1;
            sse_parallel += r2 * r2;
            sse_separate += r3 * r3;
            size2 += yv[i] * yv[i];
        }
        if (sse_separate <= 1e-28 * size2) sse_separate = 0.0;  // exact up to rounding

        const double df_between = static_cast<double>(G - 1);
        const double df_sep = static_cast<double>(N - 2 * G);
        const double mse_sep = sse_separate / df_sep;
        const auto drop = [&](double larger, double smaller) {
            const double d = larger - smaller;
            return d > 1e-26 * size2 ? d : 0.0;
        };
        const double ss_slopes = drop(sse_parallel, sse_separate);
        const double ss_intercepts = drop(sse_common, sse_parallel);
        const double ss_overall = drop(sse_common, sse_separate);
        // Every test uses the error mean square of the full model with separate lines.
        const double f_slopes = wald_ratio(ss_slopes / df_between, mse_sep);
        const double p_slopes = upper_f_p(f_slopes, df_between, df_sep);
        const double f_int = wald_ratio(ss_intercepts / df_between, mse_sep);
        const double p_int = upper_f_p(f_int, df_between, df_sep);
        const double f_overall = wald_ratio(ss_overall / (2.0 * df_between), mse_sep);
        const double p_overall = upper_f_p(f_overall, 2.0 * df_between, df_sep);

        TableOutput tests;
        tests.key = "tests";
        tests.title = "Comparison of Regression Models";
        tests.headers = {"Test / Hypothesis", "SS Diff", "Df1", "Df2", "F-Ratio", "P-Value"};
        const int64_t df1 = static_cast<int64_t>(G - 1);
        const int64_t df2 = static_cast<int64_t>(N - 2 * G);
        tests.rows.push_back({"Equal Slopes (Parallel vs Separate)", ss_slopes, df1, df2, f_slopes, p_slopes});
        tests.rows.push_back({"Equal Intercepts (Common vs Parallel)", ss_intercepts, df1, df2, f_int, p_int});
        tests.rows.push_back({"Overall Coincidence (Common vs Separate)", ss_overall, 2 * df1, df2, f_overall, p_overall});
        tests.footnotes.push_back("Error mean square of the model with separate lines = " + fmt_num(mse_sep, 6) + ".");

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
            const Moments& gmom = group[g];
            const double b = gmom.sxy / gmom.sxx;
            const double a = gmom.my - b * gmom.mx;
            const double r2g = gmom.syy > 0.0 ? gmom.sxy * gmom.sxy / (gmom.sxx * gmom.syy) : kNaN;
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
            {"y_new", "New Observed Y", OptionKind::Double, nullptr, 0, 0, false, {}, "Response to calibrate (empty = mean of Y)"},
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

        auto fit_res = fit_lm(xy.X, xy.y);
        if (!fit_res) return fit_res.error();
        const LmFit& fit = fit_res.value();
        const auto& ols = fit.ols;
        if (fit.df_model == 0) {
            return invalid_argument("CALIBRATE: " + xy.x_names[0] + " is constant, so there is no calibration line.");
        }
        const double a = ols.beta(0);
        const double b = ols.beta(1);
        const auto y_opt = optional_number(req, "y_new");
        const double y_new = y_opt.value_or(xy.y.mean());

        const double xbar = xy.X.col(0).mean();
        const double sxx = (xy.X.col(0).array() - xbar).square().sum();
        const double tc = t_crit(conf, static_cast<double>(ols.df_error));
        const double x_hat = b != 0.0 ? xbar + (y_new - xy.y.mean()) / b : kNaN;

        // Fieller's theorem inverse CI
        const double g = b != 0.0 ? (tc * tc * ols.mse) / (b * b * sxx) : std::numeric_limits<double>::infinity();
        double lo = kNaN;
        double hi = kNaN;
        if (g < 1.0) {
            const double center = xbar + (x_hat - xbar) / (1.0 - g);
            const double rad = (tc * ols.rmse / (std::abs(b) * (1.0 - g))) *
                               std::sqrt((1.0 - g) * (1.0 / m_reps + 1.0 / static_cast<double>(ols.n)) +
                                         (x_hat - xbar) * (x_hat - xbar) / sxx);
            lo = center - rad;
            hi = center + rad;
        }

        TableOutput inv;
        inv.key = "inverse";
        inv.title = "Inverse Calibration Estimate";
        inv.headers = {"Observed Y", "Replicates (m)", "Estimated X", "Lower " + fmt_num(conf, 3) + "% CI",
                       "Upper " + fmt_num(conf, 3) + "% CI", "Fieller g"};
        inv.rows.push_back({y_new, static_cast<int64_t>(m_reps), x_hat, lo, hi, g});
        if (!y_opt) inv.footnotes.push_back("No new response was given; the mean of " + xy.y_name + " is used.");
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
        out.tables.push_back(lm_coeff_table(fit, {"Intercept", "Slope"}, conf));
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
                         "Evaluates candidate predictor subsets via all-subsets (k <= 12) or stepwise forward/backward selection ranked by Adj-R², Mallows' Cp, AIC, HQC, and SBIC.",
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
             {"adj_r2", "cp", "aic", "hqc", "bic"}, "Criterion for best model (bic = Schwarz-Bayesian criterion SBIC)"}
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
        if (crit != "adj_r2" && crit != "cp" && crit != "aic" && crit != "hqc" && crit != "bic") {
            return invalid_argument("REGSELECT: unknown criterion \"" + crit + "\".");
        }
        if (method != "all_subsets" && method != "forward" && method != "backward") {
            return invalid_argument("REGSELECT: unknown method \"" + method + "\".");
        }
        ProcedureOutput out;
        if (method == "all_subsets" && k > 12) {
            method = "forward";
            out.warnings.push_back("All subsets of " + std::to_string(k) + " predictors are too many to evaluate "
                                   "(limit 12), so forward selection was used instead.");
        }

        // Rotating [1 X y] to triangular form keeps every residual sum of squares, so a subset
        // costs a fit on k + 2 rows whatever the number of observations.
        const double nd = static_cast<double>(n);
        const Standardization sx = standardize_matrix(xy.X);
        const Eigen::VectorXd yc = (xy.y.array() - xy.y.mean()).matrix();
        const double sst = yc.squaredNorm();
        if (!(sst > 1e-28 * xy.y.squaredNorm())) {
            return invalid_argument("REGSELECT: " + xy.y_name + " is constant.");
        }
        Eigen::MatrixXd stacked(n, static_cast<Eigen::Index>(k) + 1);
        stacked << sx.Z, yc / std::sqrt(sst);
        const Eigen::HouseholderQR<Eigen::MatrixXd> qr(stacked);
        const Eigen::Index m = std::min<Eigen::Index>(n, stacked.cols());
        const Eigen::MatrixXd R = qr.matrixQR().topRows(m).triangularView<Eigen::Upper>();

        struct SubsetEval {
            std::vector<size_t> idx;
            std::string vars;
            bool usable{false};  // no redundant predictor
            double r2{0.0};
            double adj_r2{0.0};
            double cp{0.0};
            double aic{0.0};
            double hqc{0.0};
            double bic{0.0};
            double mse{0.0};
        };
        // Residual sum of squares as a fraction of the total, and the rank of the subset.
        const auto residual_fraction = [&](const std::vector<size_t>& cols, Eigen::Index& rank) {
            const Eigen::VectorXd target = R.col(static_cast<Eigen::Index>(k));
            rank = 0;
            if (cols.empty()) return 1.0;
            Eigen::MatrixXd Xs(m, static_cast<Eigen::Index>(cols.size()));
            for (size_t j = 0; j < cols.size(); ++j) {
                Xs.col(static_cast<Eigen::Index>(j)) = R.col(static_cast<Eigen::Index>(cols[j]));
            }
            Eigen::ColPivHouseholderQR<Eigen::MatrixXd> sub;
            sub.setThreshold(1e-9);
            sub.compute(Xs);
            rank = sub.rank();
            return (target - Xs * sub.solve(target)).squaredNorm();
        };
        std::vector<size_t> every(k);
        std::iota(every.begin(), every.end(), size_t{0});
        Eigen::Index full_rank = 0;
        const double full_fraction = residual_fraction(every, full_rank);
        const double full_df = nd - static_cast<double>(full_rank) - 1.0;
        const double full_mse = full_df > 0.0 && full_fraction > 1e-26 ? sst * full_fraction / full_df : kNaN;
        if (crit == "cp" && std::isnan(full_mse)) {
            return invalid_argument("REGSELECT: Mallows' Cp needs a positive error variance in the full model; "
                                    "choose another criterion.");
        }

        const auto eval_subset = [&](const std::vector<size_t>& cols) {
            SubsetEval se;
            se.idx = cols;
            for (size_t j = 0; j < cols.size(); ++j) {
                if (j > 0) se.vars += ", ";
                se.vars += xy.x_names[cols[j]];
            }
            if (cols.empty()) se.vars = "(Intercept Only)";
            Eigen::Index rank = 0;
            const double fraction = residual_fraction(cols, rank);
            const double c = static_cast<double>(cols.size() + 1);  // coefficients
            const double df = nd - c;
            se.usable = rank == static_cast<Eigen::Index>(cols.size()) && df > 0.0;
            if (!se.usable) return se;
            se.r2 = 1.0 - fraction;
            se.adj_r2 = 1.0 - fraction * (nd - 1.0) / df;
            se.mse = sst * fraction / df;
            se.cp = sst * fraction / full_mse - (nd - 2.0 * c);
            se.aic = std::log(se.mse) + 2.0 * c / nd;
            se.hqc = std::log(se.mse) + 2.0 * c * std::log(std::log(nd)) / nd;
            se.bic = std::log(se.mse) + c * std::log(nd) / nd;
            return se;
        };

        // Smaller is better for every score.
        const auto score_of = [&](const SubsetEval& s) {
            if (crit == "adj_r2") return -s.adj_r2;
            if (crit == "cp") return s.cp;
            if (crit == "aic") return s.aic;
            if (crit == "hqc") return s.hqc;
            return s.bic;
        };

        std::vector<SubsetEval> evals;
        const auto keep = [&](SubsetEval&& e) {
            if (e.usable) evals.push_back(std::move(e));
        };
        if (method == "all_subsets") {
            const uint32_t total = 1u << static_cast<uint32_t>(k);
            for (uint32_t mask = 0; mask < total; ++mask) {
                if (mask % 64 == 0 && job.is_cancelled()) return cancelled_error();
                std::vector<size_t> cols;
                for (size_t j = 0; j < k; ++j) {
                    if (mask & (1u << static_cast<uint32_t>(j))) cols.push_back(j);
                }
                keep(eval_subset(cols));
            }
        } else {
            // One variable at a time; every model on the path is a candidate for the best one.
            const bool forward = method == "forward";
            std::vector<size_t> active = forward ? std::vector<size_t>{} : every;
            keep(eval_subset(active));
            while (forward ? active.size() < k : !active.empty()) {
                if (job.is_cancelled()) return cancelled_error();
                SubsetEval best;
                std::vector<size_t> next;
                for (size_t j = 0; j < k; ++j) {
                    auto cand = active;
                    const auto at = std::find(cand.begin(), cand.end(), j);
                    if (forward == (at != cand.end())) continue;
                    if (forward) cand.push_back(j);
                    else cand.erase(at);
                    SubsetEval ev = eval_subset(cand);
                    // From a redundant set, dropping any variable is a step forward.
                    const bool better = next.empty() || (ev.usable && (!best.usable || score_of(ev) < score_of(best)));
                    if (better && (ev.usable || !forward)) {
                        best = std::move(ev);
                        next = std::move(cand);
                    }
                }
                if (next.empty() && !best.usable) break;
                active = std::move(next);
                keep(std::move(best));
            }
        }
        if (evals.empty()) return invalid_argument("REGSELECT: no model could be fitted.");

        std::stable_sort(evals.begin(), evals.end(), [&](const SubsetEval& a, const SubsetEval& b) {
            return score_of(a) < score_of(b);
        });

        TableOutput st;
        st.key = "subsets";
        st.title = "Variable Selection Results (" + method + ", ranked by " + crit + ")";
        st.headers = {"Rank", "# Vars", "Included Variables", "R² (%)", "Adj R² (%)", "Mallows Cp", "AIC", "HQC", "SBIC", "MSE"};
        const size_t nshow = std::min<size_t>(evals.size(), 25);
        for (size_t i = 0; i < nshow; ++i) {
            const auto& e = evals[i];
            st.rows.push_back({static_cast<int64_t>(i + 1), static_cast<int64_t>(e.idx.size()),
                               e.vars, 100.0 * e.r2, 100.0 * e.adj_r2, e.cp, e.aic, e.hqc, e.bic, e.mse});
        }
        st.footnotes.push_back("AIC = ln(MSE) + 2c/n, HQC = ln(MSE) + 2c ln(ln(n))/n, SBIC = ln(MSE) + c ln(n)/n, with c "
                               "coefficients including the constant.");

        out.procedure_id = "REGSELECT";
        out.title = "Variable Selection — " + xy.y_name;
        out.tables.push_back(std::move(st));
        const auto& best = evals.front();
        Eigen::MatrixXd Xb(n, static_cast<Eigen::Index>(best.idx.size()));
        std::vector<std::string> names = {"CONSTANT"};
        for (size_t j = 0; j < best.idx.size(); ++j) {
            Xb.col(static_cast<Eigen::Index>(j)) = xy.X.col(static_cast<Eigen::Index>(best.idx[j]));
            names.push_back(xy.x_names[best.idx[j]]);
        }
        auto best_fit = fit_lm(Xb, xy.y);
        if (!best_fit) return best_fit.error();
        auto bt = lm_coeff_table(best_fit.value(), names, 95.0);
        bt.key = "best_model";
        bt.title = "Best Model Coefficients (" + best.vars + ")";
        out.tables.push_back(std::move(bt));
        out.scalars["best_r_squared"] = best.r2;
        out.scalars["best_adj_r_squared"] = best.adj_r2;
        out.scalars["best_cp"] = best.cp;
        out.scalars["best_bic"] = best.bic;
        out.scalars["best_aic"] = best.aic;
        out.scalars["best_hqc"] = best.hqc;
        out.scalars["best_num_vars"] = static_cast<double>(best.idx.size());
        out.analysis_summary = out.title + ": Best = {" + best.vars + "}, Adj R² = " +
                               fmt_num(100.0 * best.adj_r2, 4) + "%, SBIC = " + fmt_num(best.bic, 4);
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
            {"lambda_max", "Max Lambda", OptionKind::Double, 1.0, 1e-6, 10000.0, true, {}, "Largest ridge parameter in the trace"},
            {"n_steps", "Grid Steps", OptionKind::Int, 21, 5, 101, true, {}, "Number of lambda values"},
            {"lambda", "Selected Lambda (0 = GCV optimal)", OptionKind::Double, 0.0, 0.0, 10000.0, true, {}, "Added to the diagonal of the correlation matrix of the predictors"}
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
        const double lmax = std::max(1e-6, req.option_double("lambda_max", 1.0));
        const int nsteps = std::clamp(req.option_int("n_steps", 21), 5, 101);
        const double ymean = xy.y.mean();
        const Eigen::VectorXd yc = (xy.y.array() - ymean).matrix();
        const Standardization stdz = standardize_matrix(xy.X);
        if (!stdz.constant.empty()) {
            std::vector<std::string> names;
            for (Eigen::Index j : stdz.constant) names.push_back(xy.x_names[static_cast<size_t>(j)]);
            return invalid_argument("RIDGEREG: constant predictors cannot be used: " + join_names(names) + ".");
        }
        const Eigen::MatrixXd& Z = stdz.Z;
        const double sst = yc.squaredNorm();
        if (!(sst > 1e-28 * xy.y.squaredNorm())) {
            return invalid_argument("RIDGEREG: " + xy.y_name + " is constant.");
        }

        // The ridge parameter is added to the diagonal of the correlation matrix R = Z'Z/(n-1),
        // so b = (R + lambda I)^-1 Z'y/(n-1). With Z/sqrt(n-1) = U S V', R has eigenvalues S^2.
        const double root = std::sqrt(static_cast<double>(n - 1));
        const Eigen::JacobiSVD<Eigen::MatrixXd> svd(Z / root, Eigen::ComputeThinU | Eigen::ComputeThinV);
        const Eigen::VectorXd sv = svd.singularValues();
        const Eigen::MatrixXd& V = svd.matrixV();
        const Eigen::VectorXd uy = svd.matrixU().transpose() * yc / root;
        const bool singular = sv.size() < k || !(sv(sv.size() - 1) > 1e-9 * sv(0));

        ProcedureOutput out;
        std::vector<double> lambdas, r2s;
        std::vector<Eigen::VectorXd> std_betas, vifs_all;
        double best_gcv = std::numeric_limits<double>::infinity();
        size_t best_idx = 0;

        TableOutput trace;
        trace.key = "trace";
        trace.title = "Ridge Trace Summary";
        trace.headers = {"Lambda", "df(eff)", "R² (%)", "GCV", "Max VIF"};
        for (Eigen::Index j = 0; j < k; ++j) trace.headers.push_back("beta*_" + xy.x_names[static_cast<size_t>(j)]);

        const auto solve_at = [&](double lam, bool in_trace) {
            const Eigen::ArrayXd s2 = sv.array().square();
            const Eigen::VectorXd shrink = (sv.array() / (s2 + lam)).matrix();
            const Eigen::VectorXd bz = V * shrink.cwiseProduct(uy);
            // Diagonal of (R + lambda I)^-1 R (R + lambda I)^-1.
            const Eigen::VectorXd vif = V.array().square().matrix() * shrink.cwiseAbs2();
            const double sse = (yc - Z * bz).squaredNorm();
            const double edf = (s2 / (s2 + lam)).sum();
            const double slack = 1.0 - (edf + 1.0) / static_cast<double>(n);
            const double gcv = slack > 1e-10 ? (sse / static_cast<double>(n)) / (slack * slack) : kNaN;
            lambdas.push_back(lam);
            std_betas.push_back(bz);
            vifs_all.push_back(vif);
            r2s.push_back((Z * bz).dot(yc) / sst);  // explained share b'X'y / y'y, as in the specification
            if (!in_trace) return;
            if (gcv < best_gcv) { best_gcv = gcv; best_idx = lambdas.size() - 1; }
            std::vector<CellValue> row = {lam, edf, 100.0 * r2s.back(), gcv, vif.maxCoeff()};
            for (Eigen::Index j = 0; j < k; ++j) row.push_back(bz(j));
            trace.rows.push_back(std::move(row));
        };
        // Grid: 0, then log-spaced up to the maximum.
        if (singular) {
            out.warnings.push_back("The predictors are linearly dependent, so there is no solution for lambda = 0; "
                                   "the trace starts at the smallest positive value.");
        } else {
            solve_at(0.0, true);
        }
        for (int s = 1; s < nsteps; ++s) {
            const double frac = static_cast<double>(s - 1) / static_cast<double>(nsteps - 2);
            solve_at(lmax * std::pow(10.0, -5.0 * (1.0 - frac)), true);
        }
        const size_t trace_size = lambdas.size();

        const double req_lam = req.option_double("lambda", 0.0);
        size_t sel_idx = best_idx;
        if (req_lam > 0.0) {
            solve_at(req_lam, false);
            sel_idx = lambdas.size() - 1;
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
            for (size_t i = 0; i < trace_size; ++i) {
                s.x.push_back(lambdas[i]);
                s.y.push_back(std_betas[i](j));
            }
            tp.series.push_back(std::move(s));
        }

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
        const Eigen::Index wanted = std::clamp<Eigen::Index>(
            req.option_int("n_components", 2), 1, std::min(p, n - 1));

        const Standardization sx = standardize_matrix(xy.X);
        const double ymean = xy.y.mean();
        const Eigen::VectorXd yc = (xy.y.array() - ymean).matrix();
        if (!(yc.squaredNorm() > 1e-28 * xy.y.squaredNorm())) {
            return invalid_argument("PLS: " + xy.y_name + " is constant, so there is nothing to explain.");
        }
        const double ysd = std::sqrt(yc.squaredNorm() / static_cast<double>(n - 1));
        Eigen::MatrixXd E = sx.Z;
        Eigen::VectorXd f = yc / ysd;
        const double ssX0 = E.squaredNorm();
        const double ssY0 = f.squaredNorm();
        if (!(ssX0 > 0.0)) return invalid_argument("PLS: every predictor is constant.");

        Eigen::MatrixXd W = Eigen::MatrixXd::Zero(p, wanted);
        Eigen::MatrixXd P = Eigen::MatrixXd::Zero(p, wanted);
        Eigen::VectorXd q = Eigen::VectorXd::Zero(wanted);
        std::vector<double> r2x, r2y;

        // Stops when X or Y is used up: the remaining covariance is rounding error.
        Eigen::Index A = 0;
        for (; A < wanted; ++A) {
            const Eigen::Index a = A;
            Eigen::VectorXd w = E.transpose() * f;
            if (!(w.norm() > 1e-10 * std::sqrt(ssX0 * ssY0))) break;
            w.normalize();
            Eigen::VectorXd t = E * w;
            const double ttt = t.squaredNorm();
            Eigen::VectorXd pa = (E.transpose() * t) / ttt;
            const double qa = f.dot(t) / ttt;
            E -= t * pa.transpose();
            f -= t * qa;
            W.col(a) = w;
            P.col(a) = pa;
            q(a) = qa;
            r2x.push_back(std::clamp(1.0 - E.squaredNorm() / ssX0, 0.0, 1.0));
            r2y.push_back(std::clamp(1.0 - f.squaredNorm() / ssY0, 0.0, 1.0));
        }
        if (A == 0) return invalid_argument("PLS: " + xy.y_name + " is uncorrelated with every predictor.");
        W.conservativeResize(Eigen::NoChange, A);
        P.conservativeResize(Eigen::NoChange, A);
        q.conservativeResize(A);

        // B_std = W (P' W)^-1 q
        Eigen::MatrixXd PtW = P.transpose() * W;
        Eigen::VectorXd b_std = W * PtW.partialPivLu().solve(q);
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
        const double total_ssy = ssy.sum();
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
        const Eigen::Index asked = req.option_int("n_components", 2);
        if (A < asked) {
            out.warnings.push_back("Only " + std::to_string(A) + " of the " + std::to_string(asked) +
                                   " requested components exist: they already carry all the information in the "
                                   "predictors about " + xy.y_name + ".");
        }
        if (!sx.constant.empty()) {
            std::vector<std::string> names;
            for (Eigen::Index j : sx.constant) names.push_back(xy.x_names[static_cast<size_t>(j)]);
            out.warnings.push_back("Constant predictors have no effect: " + join_names(names) + ".");
        }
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
        const Eigen::VectorXd dx = (x.array() - mx).matrix();
        const Eigen::VectorXd dy = (y.array() - my).matrix();
        const double sxx = dx.squaredNorm();
        const double sxy = dx.dot(dy);
        const double syy = dy.squaredNorm();
        if (!(sxx > 1e-26 * x.squaredNorm())) {
            return invalid_argument("ORTHOREG: " + xy.x_names[0] + " is constant, so the fitted line is vertical and has no slope.");
        }

        // Minimizes sum((dy - b dx)^2) / (delta + b^2). The root is written in the form without
        // cancellation for each sign of syy - delta sxx.
        const double diff = syy - delta * sxx;
        const double root = std::hypot(diff, 2.0 * std::sqrt(delta) * sxy);
        double slope = 0.0;
        if (diff <= 0.0) {
            if (root > 0.0) slope = 2.0 * delta * sxy / (root - diff);
        } else if (std::abs(sxy) > 1e-14 * std::sqrt(sxx * syy)) {
            slope = (diff + root) / (2.0 * sxy);
        } else {
            return invalid_argument("ORTHOREG: " + xy.y_name + " and " + xy.x_names[0] +
                                    " are uncorrelated and the fitted line is vertical, so it has no slope.");
        }
        const double intercept = my - slope * mx;
        const double perp_sse = (dy - slope * dx).squaredNorm() / (delta + slope * slope);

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

}  // namespace

void register_regression_procedures(ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<SregProcedure>());
    registry.register_procedure(std::make_shared<MregProcedure>());
    registry.register_procedure(std::make_shared<PolyregProcedure>());
    registry.register_procedure(std::make_shared<CompareregProcedure>());
    registry.register_procedure(std::make_shared<CalibrateProcedure>());
    registry.register_procedure(std::make_shared<RegselectProcedure>());
    registry.register_procedure(std::make_shared<RidgeregProcedure>());
    registry.register_procedure(std::make_shared<PlsProcedure>());
    registry.register_procedure(std::make_shared<OrthoregProcedure>());
}

}  // namespace st::proc::relate
