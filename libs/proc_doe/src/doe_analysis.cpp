#include "doe_analysis.hpp"

#include "doe_common.hpp"
#include "doe_designs.hpp"

#include "st/math/descriptive.hpp"
#include "st/math/distributions.hpp"
#include "st/math/linalg.hpp"
#include "st/math/optimize.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <vector>

namespace st::proc::doe {

namespace {

// Read factor columns (numeric or categorical) from databook into a coded DesignMatrix.
// Numeric columns are centered/scaled to [-1, +1] when code_factors is true (unless mixture).
st::core::Result<DesignMatrix> load_design_from_databook(
    const st::model::DataBook& databook,
    const std::vector<std::string>& factor_names,
    const std::vector<std::string>& extra_resp_names,
    const st::engine::ProcedureRequest& req,
    bool code_factors,
    bool is_mixture,
    std::vector<std::vector<double>>& out_responses,
    std::vector<size_t>& out_row_indices) {
    if (factor_names.empty()) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "At least one factor column is required.");
    }
    std::vector<const st::model::Column*> fcols;
    size_t min_rows = std::numeric_limits<size_t>::max();
    for (const auto& fn : factor_names) {
        const auto* c = databook.resolve_column(fn);
        if (!c) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "Factor column not found: " + fn);
        }
        fcols.push_back(c);
        min_rows = std::min(min_rows, c->size());
    }

    std::vector<const st::model::Column*> rcols;
    for (const auto& rn : extra_resp_names) {
        const auto* c = databook.resolve_column(rn);
        if (!c) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "Response column not found: " + rn);
        }
        if (c->type == st::model::ColumnType::Text) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "Response column must be numeric: " + rn);
        }
        rcols.push_back(c);
        min_rows = std::min(min_rows, c->size());
    }
    if (min_rows == std::numeric_limits<size_t>::max() || min_rows == 0) {
        return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                    "No complete rows available.");
    }

    out_row_indices.clear();
    for (size_t r = 0; r < min_rows; ++r) {
        if (req.is_row_excluded(r)) continue;
        bool missing = false;
        for (const auto* fc : fcols) {
            if (fc->is_missing(r)) {
                missing = true;
                break;
            }
        }
        for (const auto* rc : rcols) {
            if (missing || rc->is_missing(r) || !st::core::is_finite_data(rc->as_double(r))) {
                missing = true;
                break;
            }
        }
        if (!missing) out_row_indices.push_back(r);
    }

    const size_t n = out_row_indices.size();
    const size_t k = fcols.size();
    if (n == 0) {
        return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                    "No non-missing rows remain after filtering.");
    }

    DesignMatrix dm;
    dm.is_mixture = is_mixture;
    dm.factor_names = factor_names;
    dm.is_categorical.resize(k, false);
    dm.cat_levels.resize(k);
    dm.text_values.resize(k);
    dm.low_vals.resize(k, is_mixture ? 0.0 : -1.0);
    dm.high_vals.resize(k, 1.0);
    dm.coded.resize(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(k));
    dm.natural.resize(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(k));

    for (size_t j = 0; j < k; ++j) {
        const auto* c = fcols[j];
        if (c->type == st::model::ColumnType::Text) {
            dm.is_categorical[j] = true;
            std::vector<std::string> uniq;
            for (size_t i = 0; i < n; ++i) {
                const std::string s = c->as_string(out_row_indices[i]);
                dm.text_values[j].push_back(s);
                if (std::find(uniq.begin(), uniq.end(), s) == uniq.end()) uniq.push_back(s);
            }
            std::sort(uniq.begin(), uniq.end());
            dm.cat_levels[j] = uniq;
            for (size_t i = 0; i < n; ++i) {
                auto it = std::find(uniq.begin(), uniq.end(), dm.text_values[j][i]);
                const double idx = static_cast<double>(std::distance(uniq.begin(), it));
                dm.coded(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = idx;
                dm.natural(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = idx;
            }
            dm.low_vals[j] = 0.0;
            dm.high_vals[j] = static_cast<double>(uniq.size() > 0 ? uniq.size() - 1 : 0);
        } else {
            double mn = std::numeric_limits<double>::infinity();
            double mx = -std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < n; ++i) {
                const double v = c->as_double(out_row_indices[i]);
                dm.natural(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = v;
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
            dm.low_vals[j] = mn;
            dm.high_vals[j] = mx;
            if (code_factors && !is_mixture && mx > mn) {
                const double mid = 0.5 * (mn + mx);
                const double half = 0.5 * (mx - mn);
                for (size_t i = 0; i < n; ++i) {
                    dm.coded(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) =
                        (dm.natural(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) - mid) / half;
                }
            } else {
                dm.coded.col(static_cast<Eigen::Index>(j)) = dm.natural.col(static_cast<Eigen::Index>(j));
            }
        }
    }

    dm.std_order.resize(n);
    dm.run_order.resize(n);
    dm.block.resize(n, 1);
    dm.point_type.resize(n, "Data");
    for (size_t i = 0; i < n; ++i) {
        dm.std_order[i] = static_cast<int>(out_row_indices[i] + 1);
        dm.run_order[i] = static_cast<int>(i + 1);
    }

    out_responses.resize(rcols.size());
    for (size_t r = 0; r < rcols.size(); ++r) {
        out_responses[r].resize(n);
        for (size_t i = 0; i < n; ++i) {
            out_responses[r][i] = rcols[r]->as_double(out_row_indices[i]);
        }
    }
    return dm;
}

// Compute Pure Error SS & df from replicated rows in the design matrix
void compute_pure_error(const DesignMatrix& dm, const Eigen::VectorXd& y,
                        double& out_ss_pe, int& out_df_pe) {
    out_ss_pe = 0.0;
    out_df_pe = 0;
    const int n = dm.n_runs();
    const int k = dm.n_factors();
    std::map<std::string, std::vector<double>> groups;
    for (int i = 0; i < n; ++i) {
        std::ostringstream key;
        for (int j = 0; j < k; ++j) {
            const size_t ju = static_cast<size_t>(j);
            if (ju < dm.is_categorical.size() && dm.is_categorical[ju]) {
                key << "S:" << dm.text_values[ju][static_cast<size_t>(i)] << "|";
            } else {
                const double rounded = std::round(dm.coded(i, j) * 1e5) / 1e5;
                key << "N:" << rounded << "|";
            }
        }
        groups[key.str()].push_back(y(i));
    }
    for (const auto& [kstr, vals] : groups) {
        (void)kstr;
        if (vals.size() > 1) {
            double mean = std::accumulate(vals.begin(), vals.end(), 0.0) / static_cast<double>(vals.size());
            for (double v : vals) {
                const double d = v - mean;
                out_ss_pe += d * d;
            }
            out_df_pe += static_cast<int>(vals.size()) - 1;
        }
    }
}

struct DesirabilityGoal {
    std::string response_name;
    std::string goal{"maximize"};  // "maximize", "minimize", "target", "range"
    double low{0.0};
    double target{1.0};
    double high{1.0};
    double weight{1.0};
    double importance{1.0};
};

double evaluate_desirability(double y, const DesirabilityGoal& g) {
    const std::string mode = lower_copy(g.goal);
    const double w = std::max(0.05, g.weight);
    const double eps = 1e-12;
    if (mode == "minimize" || mode == "min") {
        if (y <= g.target) return 1.0;
        if (y >= g.high) return 0.0;
        const double denom = std::max(eps, g.high - g.target);
        return std::pow((g.high - y) / denom, w);
    }
    if (mode == "target") {
        if (y < g.low || y > g.high) return 0.0;
        if (std::abs(y - g.target) <= eps) return 1.0;
        if (y < g.target) {
            const double denom = std::max(eps, g.target - g.low);
            return std::pow((y - g.low) / denom, w);
        }
        const double denom = std::max(eps, g.high - g.target);
        return std::pow((g.high - y) / denom, w);
    }
    if (mode == "range") {
        return (y >= g.low && y <= g.high) ? 1.0 : 0.0;
    }
    // maximize
    if (y <= g.low) return 0.0;
    if (y >= g.target) return 1.0;
    const double denom = std::max(eps, g.target - g.low);
    return std::pow((y - g.low) / denom, w);
}

Eigen::RowVectorXd eval_poly_row(const std::vector<double>& coded, int model_order, bool is_mixture) {
    const int k = static_cast<int>(coded.size());
    std::vector<double> vals;
    if (is_mixture) {
        for (int j = 0; j < k; ++j) vals.push_back(coded[static_cast<size_t>(j)]);
        if (model_order >= 2) {
            for (int a = 0; a < k; ++a) {
                for (int b = a + 1; b < k; ++b) {
                    vals.push_back(coded[static_cast<size_t>(a)] * coded[static_cast<size_t>(b)]);
                }
            }
        }
        if (model_order >= 3 && k >= 3) {
            int added = 0;
            for (int a = 0; a < k && added < 35; ++a) {
                for (int b = a + 1; b < k && added < 35; ++b) {
                    for (int c = b + 1; c < k && added < 35; ++c) {
                        vals.push_back(coded[static_cast<size_t>(a)] * coded[static_cast<size_t>(b)] * coded[static_cast<size_t>(c)]);
                        ++added;
                    }
                }
            }
        }
    } else {
        vals.push_back(1.0);
        for (int j = 0; j < k; ++j) vals.push_back(coded[static_cast<size_t>(j)]);
        if (model_order >= 2) {
            for (int a = 0; a < k; ++a) {
                for (int b = a + 1; b < k; ++b) {
                    vals.push_back(coded[static_cast<size_t>(a)] * coded[static_cast<size_t>(b)]);
                }
            }
        }
        if (model_order >= 3) {
            for (int j = 0; j < k; ++j) {
                const double x = coded[static_cast<size_t>(j)];
                vals.push_back(x * x);
            }
        }
    }
    Eigen::RowVectorXd row(static_cast<Eigen::Index>(vals.size()));
    for (size_t i = 0; i < vals.size(); ++i) row(static_cast<Eigen::Index>(i)) = vals[i];
    return row;
}

}  // namespace

// =============================================================================
//  DOEFIT — Design of Experiments Regression & ANOVA Analysis
// =============================================================================

st::core::Result<st::engine::ProcedureOutput> run_doe_fit(
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request,
    st::core::JobContext& job) {
    job.report_progress(0.05, "Loading DOE response and factor columns");

    const std::string y_name = request.input_str("Y", request.input_str("Response"));
    if (y_name.empty()) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Response column 'Y' is required for DOEFIT.");
    }
    std::vector<std::string> x_names = request.input_list("Factors");
    if (x_names.empty()) x_names = request.input_list("X");
    if (x_names.empty()) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Factor columns ('Factors' or 'X') are required for DOEFIT.");
    }

    const bool code_factors = request.option_bool("code_factors", true);
    const bool is_mixture = request.option_bool("is_mixture", false);
    const int model_order = parse_model_order(request, 2, "model_order");
    const double alpha = std::clamp(request.option_double("alpha", 0.05), 1e-4, 0.25);

    std::vector<std::vector<double>> responses;
    std::vector<size_t> row_indices;
    auto dm_res = load_design_from_databook(databook, x_names, {y_name}, request,
                                            code_factors, is_mixture, responses, row_indices);
    if (!dm_res) return dm_res.error();
    const DesignMatrix dm = std::move(*dm_res);

    const int n = dm.n_runs();
    Eigen::VectorXd y(n);
    for (int i = 0; i < n; ++i) y(i) = responses[0][static_cast<size_t>(i)];

    job.report_progress(0.25, "Building design model matrix");
    ModelMatrixInfo mm = build_design_model_matrix(dm, model_order);
    if (mm.X.cols() > n) {
        return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                    "Not enough runs (" + std::to_string(n) +
                                        ") for model with " + std::to_string(mm.X.cols()) + " terms.");
    }

    job.report_progress(0.5, "Fitting OLS model");
    auto ols_res = st::math::fit_ols(mm.X, y, mm.has_intercept);
    if (!ols_res) return ols_res.error();
    const st::math::OlsResult& ols = *ols_res;
    const int p = ols.p;
    const DesignEvaluation ev = evaluate_design(dm, model_order);

    // Pure error & Lack-of-Fit decomposition
    double ss_pe = 0.0;
    int df_pe = 0;
    compute_pure_error(dm, y, ss_pe, df_pe);
    const int df_lof = std::max(0, ols.df_error - df_pe);
    const double ss_lof = std::max(0.0, ols.sse - ss_pe);
    const double ms_pe = (df_pe > 0) ? (ss_pe / static_cast<double>(df_pe)) : 0.0;
    const double ms_lof = (df_lof > 0) ? (ss_lof / static_cast<double>(df_lof)) : 0.0;
    double lof_f = 0.0;
    double lof_p = std::numeric_limits<double>::quiet_NaN();
    if (df_lof > 0 && df_pe > 0 && ms_pe > 1e-15) {
        lof_f = ms_lof / ms_pe;
        lof_p = 1.0 - st::math::f_cdf(lof_f, static_cast<double>(df_lof), static_cast<double>(df_pe));
    }

    const double pred_r2 = (ols.sst > 1e-15)
        ? std::clamp(1.0 - ols.press / ols.sst, -10.0, 1.0)
        : 0.0;
    const double t_crit = (ols.df_error > 0)
        ? st::math::t_quantile(1.0 - alpha / 2.0, static_cast<double>(ols.df_error))
        : 0.0;

    // Type III partial sum of squares for each non-intercept term: SS_j = t_j^2 * MSE
    st::engine::ProcedureOutput out;
    out.procedure_id = "DOEFIT";
    out.title = "DOE Model Analysis: " + y_name;

    std::ostringstream sum;
    sum << "Response: " << y_name << " | Factors: " << x_names.size()
        << " | Runs: " << n << " | Model Terms: " << p << "\n";
    sum << "R-squared: " << fmt_double(ols.r_squared * 100.0, 4) << "%"
        << " | Adj R-squared: " << fmt_double(ols.adj_r_squared * 100.0, 4) << "%"
        << " | Pred R-squared: " << fmt_double(pred_r2 * 100.0, 4) << "%\n";
    sum << "RMSE: " << fmt_double(ols.rmse, 5)
        << " | Model F = " << fmt_double(ols.f_stat, 4)
        << " (p = " << fmt_double(ols.f_pvalue, 4) << ")"
        << " | Durbin-Watson = " << fmt_double(ols.durbin_watson, 4);
    if (std::isfinite(lof_p)) {
        sum << "\nLack-of-Fit F = " << fmt_double(lof_f, 4) << " (p = " << fmt_double(lof_p, 4) << ")";
    }
    out.analysis_summary = sum.str();

    // 1. Model Summary table
    st::engine::TableOutput ms_tbl;
    ms_tbl.key = "model_summary";
    ms_tbl.title = "Model Summary";
    ms_tbl.headers = {"Metric", "Value"};
    ms_tbl.rows.push_back({std::string("Observations (N)"), static_cast<int64_t>(n)});
    ms_tbl.rows.push_back({std::string("Model Terms (p)"), static_cast<int64_t>(p)});
    ms_tbl.rows.push_back({std::string("R-Squared (%)"), ols.r_squared * 100.0});
    ms_tbl.rows.push_back({std::string("Adjusted R-Squared (%)"), ols.adj_r_squared * 100.0});
    ms_tbl.rows.push_back({std::string("Predicted R-Squared (%)"), pred_r2 * 100.0});
    ms_tbl.rows.push_back({std::string("RMSE (S)"), ols.rmse});
    ms_tbl.rows.push_back({std::string("PRESS"), ols.press});
    ms_tbl.rows.push_back({std::string("Durbin-Watson"), ols.durbin_watson});
    ms_tbl.rows.push_back({std::string("AIC"), ols.aic});
    ms_tbl.rows.push_back({std::string("BIC"), ols.bic});
    ms_tbl.rows.push_back({std::string("Design D-Efficiency (%)"), ev.d_efficiency});
    out.tables.push_back(std::move(ms_tbl));

    // 2. ANOVA Table
    st::engine::TableOutput anova;
    anova.key = "anova";
    anova.title = "Analysis of Variance (ANOVA)";
    anova.headers = {"Source", "Sum of Squares", "DF", "Mean Square", "F-Ratio", "P-Value"};
    const int df_model = mm.has_intercept ? std::max(1, p - 1) : p;
    anova.rows.push_back({
        std::string("Model"), ols.ssr, static_cast<int64_t>(df_model),
        ols.ssr / static_cast<double>(df_model), ols.f_stat, ols.f_pvalue
    });
    const int start_j = mm.has_intercept ? 1 : 0;
    for (int j = start_j; j < p; ++j) {
        const double ss_j = (ols.df_error > 0) ? (ols.t_stat(j) * ols.t_stat(j) * ols.mse) : 0.0;
        const double f_j = (ols.df_error > 0 && ols.mse > 1e-15) ? (ss_j / ols.mse) : 0.0;
        anova.rows.push_back({
            mm.term_names[static_cast<size_t>(j)], ss_j, static_cast<int64_t>(1),
            ss_j, f_j, ols.p_value(j)
        });
    }
    anova.rows.push_back({
        std::string("Residual Error"), ols.sse, static_cast<int64_t>(ols.df_error),
        ols.mse, st::engine::CellValue{std::monostate{}}, st::engine::CellValue{std::monostate{}}
    });
    if (df_pe > 0) {
        anova.rows.push_back({
            std::string("  Lack-of-Fit"), ss_lof, static_cast<int64_t>(df_lof),
            ms_lof,
            std::isfinite(lof_p) ? st::engine::CellValue{lof_f} : st::engine::CellValue{std::monostate{}},
            std::isfinite(lof_p) ? st::engine::CellValue{lof_p} : st::engine::CellValue{std::monostate{}}
        });
        anova.rows.push_back({
            std::string("  Pure Error"), ss_pe, static_cast<int64_t>(df_pe),
            ms_pe, st::engine::CellValue{std::monostate{}}, st::engine::CellValue{std::monostate{}}
        });
    }
    anova.rows.push_back({
        std::string("Total (Corr.)"), ols.sst, static_cast<int64_t>(mm.has_intercept ? (n - 1) : n),
        st::engine::CellValue{std::monostate{}}, st::engine::CellValue{std::monostate{}}, st::engine::CellValue{std::monostate{}}
    });
    out.tables.push_back(std::move(anova));

    // 3. Coefficients & Effects Table
    st::engine::TableOutput coef_tbl;
    coef_tbl.key = "coefficients";
    coef_tbl.title = "Estimated Effects & Regression Coefficients";
    coef_tbl.headers = {"Term", "Effect", "Coef", "Std Error", "t-Stat", "P-Value", "CI Lower", "CI Upper", "VIF"};
    for (int j = 0; j < p; ++j) {
        const double b = ols.beta(j);
        const double eff = (j == 0 && mm.has_intercept) ? b : (2.0 * b);
        const double se = ols.std_error(j);
        const double ci_lo = b - t_crit * se;
        const double ci_hi = b + t_crit * se;
        const st::engine::CellValue vif_cell = (j >= start_j && static_cast<size_t>(j - start_j) < ev.vifs.size())
            ? st::engine::CellValue{ev.vifs[static_cast<size_t>(j - start_j)]}
            : st::engine::CellValue{std::monostate{}};
        coef_tbl.rows.push_back({
            mm.term_names[static_cast<size_t>(j)], eff, b, se, ols.t_stat(j), ols.p_value(j), ci_lo, ci_hi, vif_cell
        });
    }
    out.tables.push_back(std::move(coef_tbl));

    // 4. Residual Diagnostics table
    st::engine::TableOutput res_tbl;
    res_tbl.key = "residuals_table";
    res_tbl.title = "Fits & Residual Diagnostics";
    res_tbl.headers = {"Row", "Observed", "Fitted", "Residual", "Std Resid", "Leverage", "Cook's D"};
    std::vector<double> fitted_v(static_cast<size_t>(n));
    std::vector<double> resid_v(static_cast<size_t>(n));
    std::vector<double> sresid_v(static_cast<size_t>(n));
    std::vector<double> lev_v(static_cast<size_t>(n));
    std::vector<double> cook_v(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const size_t iu = static_cast<size_t>(i);
        fitted_v[iu] = ols.fitted(i);
        resid_v[iu] = ols.residuals(i);
        lev_v[iu] = ols.leverage(i);
        cook_v[iu] = ols.cooks_d(i);
        const double denom = ols.rmse * std::sqrt(std::max(1e-6, 1.0 - lev_v[iu]));
        sresid_v[iu] = (denom > 1e-12) ? (resid_v[iu] / denom) : 0.0;
        res_tbl.rows.push_back({
            static_cast<int64_t>(row_indices[iu] + 1), y(i), fitted_v[iu], resid_v[iu],
            sresid_v[iu], lev_v[iu], cook_v[iu]
        });
    }
    out.tables.push_back(std::move(res_tbl));

    // ---- Plots ----
    // A. Standardized Effects Pareto Chart
    {
        std::vector<std::pair<double, std::string>> items;
        for (int j = start_j; j < p; ++j) {
            items.emplace_back(std::abs(ols.t_stat(j)), mm.term_names[static_cast<size_t>(j)]);
        }
        std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
            return a.first > b.first;
        });
        st::engine::PlotSpec pl;
        pl.key = "pareto_effects";
        pl.title = "Standardized Pareto Chart for " + y_name;
        pl.kind = st::engine::PlotKind::Pareto;
        pl.x_label = "Term";
        pl.y_label = "|Standardized Effect (t)|";
        st::engine::PlotSeries s;
        s.name = "|t-Stat|";
        s.kind = st::engine::PlotKind::Bar;
        s.show_markers = false;
        s.show_line = false;
        for (size_t i = 0; i < items.size(); ++i) {
            s.x.push_back(static_cast<double>(i + 1));
            s.y.push_back(items[i].first);
            s.labels.push_back(items[i].second);
        }
        pl.series.push_back(std::move(s));
        if (t_crit > 0.0) {
            pl.ref_lines.push_back({true, t_crit, "alpha=" + fmt_double(alpha, 3), "#DC2626", "dash"});
        }
        out.plots.push_back(std::move(pl));
    }

    // B. Normal Probability Plot of Effects
    if (p > start_j) {
        std::vector<std::pair<double, std::string>> effs;
        for (int j = start_j; j < p; ++j) {
            effs.emplace_back(2.0 * ols.beta(j), mm.term_names[static_cast<size_t>(j)]);
        }
        std::sort(effs.begin(), effs.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });
        st::engine::PlotSpec pl;
        pl.key = "normal_prob_effects";
        pl.title = "Normal Probability Plot of Effects (" + y_name + ")";
        pl.kind = st::engine::PlotKind::ProbabilityPlot;
        pl.x_label = "Standardized Effect";
        pl.y_label = "Normal Score (z)";
        st::engine::PlotSeries s;
        s.name = "Effects";
        s.kind = st::engine::PlotKind::Scatter;
        for (size_t i = 0; i < effs.size(); ++i) {
            s.x.push_back(effs[i].first);
            s.y.push_back(blom_z(i + 1, effs.size()));
            s.labels.push_back(effs[i].second);
        }
        pl.series.push_back(std::move(s));
        out.plots.push_back(std::move(pl));
    }

    // C. Residuals vs Fitted
    {
        st::engine::PlotSpec pl;
        pl.key = "residuals_vs_fitted";
        pl.title = "Residuals vs Fitted (" + y_name + ")";
        pl.kind = st::engine::PlotKind::Scatter;
        pl.x_label = "Fitted Value";
        pl.y_label = "Residual";
        st::engine::PlotSeries s;
        s.name = "Residuals";
        s.kind = st::engine::PlotKind::Scatter;
        s.x = fitted_v;
        s.y = resid_v;
        s.row_indices = row_indices;
        pl.series.push_back(std::move(s));
        pl.ref_lines.push_back({true, 0.0, "Zero", "#DC2626", "dash"});
        out.plots.push_back(std::move(pl));
    }

    // D. Observed vs Predicted
    {
        st::engine::PlotSpec pl;
        pl.key = "observed_vs_predicted";
        pl.title = "Observed vs Predicted (" + y_name + ")";
        pl.kind = st::engine::PlotKind::Scatter;
        pl.x_label = "Observed " + y_name;
        pl.y_label = "Predicted " + y_name;
        st::engine::PlotSeries s;
        s.name = "Data";
        s.kind = st::engine::PlotKind::Scatter;
        double mn = std::numeric_limits<double>::infinity();
        double mx = -std::numeric_limits<double>::infinity();
        for (int i = 0; i < n; ++i) {
            s.x.push_back(y(i));
            s.y.push_back(fitted_v[static_cast<size_t>(i)]);
            mn = std::min(mn, std::min(y(i), fitted_v[static_cast<size_t>(i)]));
            mx = std::max(mx, std::max(y(i), fitted_v[static_cast<size_t>(i)]));
        }
        s.row_indices = row_indices;
        pl.series.push_back(std::move(s));
        st::engine::PlotSeries line;
        line.name = "Identity (Y=X)";
        line.kind = st::engine::PlotKind::Line;
        line.show_markers = false;
        line.show_line = true;
        line.line_style = "dash";
        line.x = {mn, mx};
        line.y = {mn, mx};
        pl.series.push_back(std::move(line));
        out.plots.push_back(std::move(pl));
    }

    // E. Normal Probability Plot of Residuals
    {
        std::vector<double> rs = resid_v;
        std::sort(rs.begin(), rs.end());
        st::engine::PlotSpec pl;
        pl.key = "normal_prob_residuals";
        pl.title = "Normal Probability Plot of Residuals";
        pl.kind = st::engine::PlotKind::ProbabilityPlot;
        pl.x_label = "Residual";
        pl.y_label = "Normal Score (z)";
        st::engine::PlotSeries s;
        s.name = "Residuals";
        s.kind = st::engine::PlotKind::Scatter;
        for (size_t i = 0; i < rs.size(); ++i) {
            s.x.push_back(rs[i]);
            s.y.push_back(blom_z(i + 1, rs.size()));
        }
        pl.series.push_back(std::move(s));
        out.plots.push_back(std::move(pl));
    }

    // F. Main Effects Plot (numeric factors at -1, 0, +1 or observed levels)
    {
        st::engine::PlotSpec pl;
        pl.key = "main_effects";
        pl.title = "Main Effects Plot for " + y_name;
        pl.kind = st::engine::PlotKind::Line;
        pl.x_label = "Factor Index / Level";
        pl.y_label = "Mean " + y_name;
        const double grand_mean = y.mean();
        pl.ref_lines.push_back({true, grand_mean, "Grand Mean", "#64748B", "dot"});
        for (int j = 0; j < dm.n_factors(); ++j) {
            const size_t ju = static_cast<size_t>(j);
            std::map<double, std::pair<double, int>> agg;
            for (int i = 0; i < n; ++i) {
                const double lvl = std::round(dm.coded(i, j) * 1e4) / 1e4;
                agg[lvl].first += y(i);
                agg[lvl].second += 1;
            }
            if (agg.size() > 1 && agg.size() <= 10) {
                st::engine::PlotSeries s;
                s.name = dm.factor_names[ju];
                s.kind = st::engine::PlotKind::Line;
                s.show_line = true;
                s.show_markers = true;
                for (const auto& [lvl, pair] : agg) {
                    s.x.push_back(lvl);
                    s.y.push_back(pair.first / static_cast<double>(pair.second));
                }
                pl.series.push_back(std::move(s));
            }
        }
        if (!pl.series.empty()) out.plots.push_back(std::move(pl));
    }

    // Saveable columns
    out.saveable_columns.push_back({"Fitted", st::model::Column::make_numeric("Fitted", std::move(fitted_v), "DOE predicted response")});
    out.saveable_columns.push_back({"Residuals", st::model::Column::make_numeric("Residuals", std::move(resid_v), "DOE model residuals")});
    out.saveable_columns.push_back({"StudentizedResiduals", st::model::Column::make_numeric("StudentizedResiduals", std::move(sresid_v), "Internally studentized residuals")});
    out.saveable_columns.push_back({"Leverage", st::model::Column::make_numeric("Leverage", std::move(lev_v), "Hat matrix diagonal leverage")});
    out.saveable_columns.push_back({"CooksD", st::model::Column::make_numeric("CooksD", std::move(cook_v), "Cook's distance")});

    // Scalars
    out.scalars["n_obs"] = static_cast<double>(n);
    out.scalars["n_terms"] = static_cast<double>(p);
    out.scalars["df_error"] = static_cast<double>(ols.df_error);
    out.scalars["df_pure_error"] = static_cast<double>(df_pe);
    out.scalars["df_lack_of_fit"] = static_cast<double>(df_lof);
    out.scalars["r_squared"] = ols.r_squared;
    out.scalars["adj_r_squared"] = ols.adj_r_squared;
    out.scalars["pred_r_squared"] = pred_r2;
    out.scalars["rmse"] = ols.rmse;
    out.scalars["mse"] = ols.mse;
    out.scalars["f_stat"] = ols.f_stat;
    out.scalars["f_pvalue"] = ols.f_pvalue;
    out.scalars["durbin_watson"] = ols.durbin_watson;
    out.scalars["aic"] = ols.aic;
    out.scalars["bic"] = ols.bic;
    if (std::isfinite(lof_p)) out.scalars["lack_of_fit_pvalue"] = lof_p;

    job.report_progress(1.0, "Completed DOEFIT");
    return out;
}

// =============================================================================
//  DOEMULTRESPONSE — Derringer-Suich Multi-Response Desirability Optimization
// =============================================================================

st::core::Result<st::engine::ProcedureOutput> run_doe_multiresponse(
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request,
    st::core::JobContext& job) {
    job.report_progress(0.05, "Loading responses and factors");

    std::vector<std::string> y_names = request.input_list("Y");
    if (y_names.empty()) y_names = request.input_list("Responses");
    std::vector<std::string> x_names = request.input_list("Factors");
    if (x_names.empty()) x_names = request.input_list("X");
    if (y_names.empty() || x_names.empty()) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "DOEMULTRESPONSE requires response list 'Y' and factor list 'Factors'.");
    }

    const int model_order = parse_model_order(request, 2, "model_order");
    const bool is_mixture = request.option_bool("is_mixture", false);
    std::vector<std::vector<double>> responses;
    std::vector<size_t> row_indices;
    auto dm_res = load_design_from_databook(databook, x_names, y_names, request,
                                            true, is_mixture, responses, row_indices);
    if (!dm_res) return dm_res.error();
    const DesignMatrix dm = std::move(*dm_res);
    const int k = dm.n_factors();
    const int n = dm.n_runs();
    const size_t n_resp = y_names.size();

    // Fit OLS model for each response
    int eff_order = model_order;
    ModelMatrixInfo mm = build_model_matrix(dm.coded, dm.factor_names, eff_order, is_mixture);
    if (mm.X.cols() > n && eff_order > 2) {
        eff_order = 2;
        mm = build_model_matrix(dm.coded, dm.factor_names, eff_order, is_mixture);
    }
    if (mm.X.cols() > n && eff_order > 1) {
        eff_order = 1;
        mm = build_model_matrix(dm.coded, dm.factor_names, eff_order, is_mixture);
    }

    std::vector<st::math::OlsResult> models;
    std::vector<DesirabilityGoal> goals(n_resp);

    // Optional JSON array "goals"
    const bool has_goals_arr = request.options.is_object() &&
                               request.options.contains("goals") &&
                               request.options["goals"].is_array();
    const auto goal_strs = parse_str_list(request.option_str("goal", "maximize"));
    const auto low_list = parse_double_list(request.option_str("low", ""));
    const auto tgt_list = parse_double_list(request.option_str("target", ""));
    const auto hi_list = parse_double_list(request.option_str("high", ""));
    const auto wt_list = parse_double_list(request.option_str("weight", ""));
    const auto imp_list = parse_double_list(request.option_str("importance", ""));

    for (size_t r = 0; r < n_resp; ++r) {
        Eigen::VectorXd y(n);
        double ymin = std::numeric_limits<double>::infinity();
        double ymax = -std::numeric_limits<double>::infinity();
        for (int i = 0; i < n; ++i) {
            const double v = responses[r][static_cast<size_t>(i)];
            y(i) = v;
            ymin = std::min(ymin, v);
            ymax = std::max(ymax, v);
        }
        auto ols_r = st::math::fit_ols(mm.X, y, mm.has_intercept);
        if (!ols_r) return ols_r.error();
        models.push_back(std::move(*ols_r));

        DesirabilityGoal g;
        g.response_name = y_names[r];
        g.goal = (r < goal_strs.size()) ? goal_strs[r] : (goal_strs.empty() ? "maximize" : goal_strs.back());
        const double span = std::max(1e-6, ymax - ymin);
        if (lower_copy(g.goal) == "minimize" || lower_copy(g.goal) == "min") {
            g.low = ymin;
            g.target = ymin;
            g.high = ymax;
        } else if (lower_copy(g.goal) == "target") {
            g.low = ymin;
            g.target = 0.5 * (ymin + ymax);
            g.high = ymax;
        } else {
            g.low = ymin;
            g.target = ymax;
            g.high = ymax + 0.01 * span;
        }
        if (r < low_list.size()) g.low = low_list[r];
        if (r < tgt_list.size()) g.target = tgt_list[r];
        if (r < hi_list.size()) g.high = hi_list[r];
        if (r < wt_list.size()) g.weight = wt_list[r];
        if (r < imp_list.size()) g.importance = imp_list[r];

        if (has_goals_arr && r < request.options["goals"].size()) {
            const auto& jo = request.options["goals"][r];
            if (jo.is_object()) {
                if (jo.contains("goal") && jo["goal"].is_string()) g.goal = jo["goal"].get<std::string>();
                if (jo.contains("low") && jo["low"].is_number()) g.low = jo["low"].get<double>();
                if (jo.contains("target") && jo["target"].is_number()) g.target = jo["target"].get<double>();
                if (jo.contains("high") && jo["high"].is_number()) g.high = jo["high"].get<double>();
                if (jo.contains("weight") && jo["weight"].is_number()) g.weight = jo["weight"].get<double>();
                if (jo.contains("importance") && jo["importance"].is_number()) g.importance = jo["importance"].get<double>();
            }
        }
        goals[r] = g;
    }

    // Factor bounds in coded space
    std::vector<double> lb(static_cast<size_t>(k), is_mixture ? 0.0 : -1.0);
    std::vector<double> ub(static_cast<size_t>(k), 1.0);
    if (!is_mixture) {
        for (int j = 0; j < k; ++j) {
            lb[static_cast<size_t>(j)] = std::min(-1.0, dm.coded.col(j).minCoeff());
            ub[static_cast<size_t>(j)] = std::max(1.0, dm.coded.col(j).maxCoeff());
        }
    }

    auto predict_all = [&](const std::vector<double>& x_raw, std::vector<double>& preds, std::vector<double>& d_vals) -> double {
        std::vector<double> x = x_raw;
        if (is_mixture) {
            double s = 0.0;
            for (int j = 0; j < k; ++j) {
                x[static_cast<size_t>(j)] = std::max(0.0, x[static_cast<size_t>(j)]);
                s += x[static_cast<size_t>(j)];
            }
            if (s <= 1e-12) {
                std::fill(x.begin(), x.end(), 1.0 / static_cast<double>(k));
            } else {
                for (int j = 0; j < k; ++j) x[static_cast<size_t>(j)] /= s;
            }
        } else {
            for (int j = 0; j < k; ++j) {
                x[static_cast<size_t>(j)] = std::clamp(x[static_cast<size_t>(j)], lb[static_cast<size_t>(j)], ub[static_cast<size_t>(j)]);
            }
        }
        const Eigen::RowVectorXd xr = eval_poly_row(x, eff_order, is_mixture);
        preds.resize(n_resp);
        d_vals.resize(n_resp);
        double log_sum = 0.0;
        double imp_sum = 0.0;
        bool any_zero = false;
        for (size_t r = 0; r < n_resp; ++r) {
            const double yh = xr.dot(models[r].beta);
            const double di = std::clamp(evaluate_desirability(yh, goals[r]), 0.0, 1.0);
            preds[r] = yh;
            d_vals[r] = di;
            const double imp = std::max(0.01, goals[r].importance);
            imp_sum += imp;
            if (di <= 1e-15) any_zero = true;
            else log_sum += imp * std::log(di);
        }
        return (any_zero || imp_sum <= 0.0) ? 0.0 : std::exp(log_sum / imp_sum);
    };

    // Multi-start random search + Nelder-Mead polish
    job.report_progress(0.45, "Searching optimal desirability solution");
    const int n_samples = std::max(200, request.option_int("search_samples", 600));
    const uint32_t seed = static_cast<uint32_t>(std::max(0, request.option_int("seed", 42)));
    std::mt19937 rng(seed);

    struct Candidate {
        std::vector<double> x;
        std::vector<double> preds;
        std::vector<double> d_vals;
        double D{0.0};
    };

    std::vector<Candidate> pool;
    pool.reserve(static_cast<size_t>(n_samples + 10));

    // Include observed design points + center
    {
        std::vector<double> cen(static_cast<size_t>(k), is_mixture ? (1.0 / static_cast<double>(k)) : 0.0);
        Candidate cc;
        cc.x = cen;
        cc.D = predict_all(cc.x, cc.preds, cc.d_vals);
        pool.push_back(std::move(cc));
    }
    for (int s = 0; s < n_samples; ++s) {
        Candidate c;
        c.x.resize(static_cast<size_t>(k));
        if (is_mixture) {
            std::exponential_distribution<double> ed(1.0);
            double sum = 0.0;
            for (int j = 0; j < k; ++j) {
                c.x[static_cast<size_t>(j)] = ed(rng);
                sum += c.x[static_cast<size_t>(j)];
            }
            for (int j = 0; j < k; ++j) c.x[static_cast<size_t>(j)] /= sum;
        } else {
            for (int j = 0; j < k; ++j) {
                std::uniform_real_distribution<double> ud(lb[static_cast<size_t>(j)], ub[static_cast<size_t>(j)]);
                c.x[static_cast<size_t>(j)] = ud(rng);
            }
        }
        c.D = predict_all(c.x, c.preds, c.d_vals);
        pool.push_back(std::move(c));
    }

    std::sort(pool.begin(), pool.end(), [](const Candidate& a, const Candidate& b) {
        return a.D > b.D;
    });

    // Polish top 5 starts via Nelder-Mead
    const int n_polish = std::min(5, static_cast<int>(pool.size()));
    std::vector<Candidate> polished;
    for (int t = 0; t < n_polish; ++t) {
        auto obj = [&](const std::vector<double>& xv) -> double {
            double pen = 0.0;
            std::vector<double> xc = xv;
            if (is_mixture) {
                double sum = 0.0;
                for (int j = 0; j < k; ++j) {
                    if (xc[static_cast<size_t>(j)] < 0.0) {
                        pen += 10.0 * xc[static_cast<size_t>(j)] * xc[static_cast<size_t>(j)];
                        xc[static_cast<size_t>(j)] = 0.0;
                    }
                    sum += xc[static_cast<size_t>(j)];
                }
                if (sum <= 1e-12) return 10.0;
                for (int j = 0; j < k; ++j) xc[static_cast<size_t>(j)] /= sum;
            } else {
                for (int j = 0; j < k; ++j) {
                    const size_t ju = static_cast<size_t>(j);
                    if (xc[ju] < lb[ju]) {
                        const double d = lb[ju] - xc[ju];
                        pen += 10.0 * d * d;
                        xc[ju] = lb[ju];
                    } else if (xc[ju] > ub[ju]) {
                        const double d = xc[ju] - ub[ju];
                        pen += 10.0 * d * d;
                        xc[ju] = ub[ju];
                    }
                }
            }
            std::vector<double> pr, dv;
            const double D = predict_all(xc, pr, dv);
            return -D + pen;
        };
        const auto res = st::math::nelder_mead(obj, pool[static_cast<size_t>(t)].x, 0.2, 1e-6, 400);
        Candidate pc;
        pc.x = res.x;
        if (is_mixture) {
            double sum = 0.0;
            for (int j = 0; j < k; ++j) {
                pc.x[static_cast<size_t>(j)] = std::max(0.0, pc.x[static_cast<size_t>(j)]);
                sum += pc.x[static_cast<size_t>(j)];
            }
            if (sum > 1e-12) {
                for (int j = 0; j < k; ++j) pc.x[static_cast<size_t>(j)] /= sum;
            } else {
                std::fill(pc.x.begin(), pc.x.end(), 1.0 / static_cast<double>(k));
            }
        } else {
            for (int j = 0; j < k; ++j) {
                const size_t ju = static_cast<size_t>(j);
                pc.x[ju] = std::clamp(pc.x[ju], lb[ju], ub[ju]);
            }
        }
        pc.D = predict_all(pc.x, pc.preds, pc.d_vals);
        polished.push_back(std::move(pc));
    }
    pool.insert(pool.end(), polished.begin(), polished.end());
    std::sort(pool.begin(), pool.end(), [](const Candidate& a, const Candidate& b) {
        return a.D > b.D;
    });

    const Candidate& best = pool.front();

    st::engine::ProcedureOutput out;
    out.procedure_id = "DOEMULTRESPONSE";
    out.title = "Multiple Response Optimization (Desirability)";

    std::ostringstream sum;
    sum << "Optimized " << n_resp << " response(s) over " << k << " factor(s).\n";
    sum << "Maximum Composite Desirability (D): " << fmt_double(best.D, 4) << "\n";
    for (int j = 0; j < k; ++j) {
        const double lo = dm.low_vals[static_cast<size_t>(j)];
        const double hi = dm.high_vals[static_cast<size_t>(j)];
        const double nat = is_mixture ? best.x[static_cast<size_t>(j)]
                                      : (0.5 * (lo + hi) + 0.5 * (hi - lo) * best.x[static_cast<size_t>(j)]);
        sum << "  " << dm.factor_names[static_cast<size_t>(j)] << " = " << fmt_double(nat, 4);
    }
    out.analysis_summary = sum.str();

    // Table 1: Desirability Goals
    st::engine::TableOutput gtbl;
    gtbl.key = "desirability_goals";
    gtbl.title = "Response Goals & Model Fit";
    gtbl.headers = {"Response", "Goal", "Low", "Target", "High", "Weight", "Importance", "R^2 (%)"};
    for (size_t r = 0; r < n_resp; ++r) {
        gtbl.rows.push_back({
            goals[r].response_name, goals[r].goal, goals[r].low, goals[r].target, goals[r].high,
            goals[r].weight, goals[r].importance, models[r].r_squared * 100.0
        });
    }
    out.tables.push_back(std::move(gtbl));

    // Table 2: Optimal Solution
    st::engine::TableOutput otbl;
    otbl.key = "optimal_solution";
    otbl.title = "Optimal Factor Settings & Predicted Responses";
    otbl.headers = {"Item", "Type", "Coded", "Natural / Predicted", "Desirability"};
    for (int j = 0; j < k; ++j) {
        const size_t ju = static_cast<size_t>(j);
        const double nat = is_mixture ? best.x[ju]
            : (0.5 * (dm.low_vals[ju] + dm.high_vals[ju]) + 0.5 * (dm.high_vals[ju] - dm.low_vals[ju]) * best.x[ju]);
        otbl.rows.push_back({
            dm.factor_names[ju], std::string("Factor"), best.x[ju], nat,
            st::engine::CellValue{std::monostate{}}
        });
    }
    for (size_t r = 0; r < n_resp; ++r) {
        otbl.rows.push_back({
            goals[r].response_name, std::string("Response"),
            st::engine::CellValue{std::monostate{}}, best.preds[r], best.d_vals[r]
        });
    }
    otbl.rows.push_back({
        std::string("Composite Desirability (D)"), std::string("Objective"),
        st::engine::CellValue{std::monostate{}}, st::engine::CellValue{std::monostate{}}, best.D
    });
    out.tables.push_back(std::move(otbl));

    // Table 3: Top 10 Solutions
    st::engine::TableOutput top_tbl;
    top_tbl.key = "top_solutions";
    top_tbl.title = "Top Candidate Solutions";
    top_tbl.headers.push_back("Rank");
    for (const auto& fn : dm.factor_names) top_tbl.headers.push_back(fn);
    for (const auto& rn : y_names) top_tbl.headers.push_back("Pred_" + rn);
    top_tbl.headers.push_back("Desirability");
    const size_t show = std::min<size_t>(10, pool.size());
    for (size_t i = 0; i < show; ++i) {
        std::vector<st::engine::CellValue> row;
        row.emplace_back(static_cast<int64_t>(i + 1));
        for (int j = 0; j < k; ++j) {
            const size_t ju = static_cast<size_t>(j);
            const double nat = is_mixture ? pool[i].x[ju]
                : (0.5 * (dm.low_vals[ju] + dm.high_vals[ju]) + 0.5 * (dm.high_vals[ju] - dm.low_vals[ju]) * pool[i].x[ju]);
            row.emplace_back(nat);
        }
        for (size_t r = 0; r < n_resp; ++r) row.emplace_back(pool[i].preds[r]);
        row.emplace_back(pool[i].D);
        top_tbl.rows.push_back(std::move(row));
    }
    out.tables.push_back(std::move(top_tbl));

    // Plot 1: Desirability Bar Chart
    {
        st::engine::PlotSpec pl;
        pl.key = "desirability_bars";
        pl.title = "Individual & Composite Desirability";
        pl.kind = st::engine::PlotKind::Bar;
        pl.x_label = "Response";
        pl.y_label = "Desirability (0-1)";
        pl.has_y_bounds = true;
        pl.y_min = 0.0;
        pl.y_max = 1.05;
        st::engine::PlotSeries s;
        s.name = "Desirability";
        s.kind = st::engine::PlotKind::Bar;
        for (size_t r = 0; r < n_resp; ++r) {
            s.x.push_back(static_cast<double>(r + 1));
            s.y.push_back(best.d_vals[r]);
            s.labels.push_back(y_names[r]);
        }
        s.x.push_back(static_cast<double>(n_resp + 1));
        s.y.push_back(best.D);
        s.labels.push_back("Composite D");
        pl.series.push_back(std::move(s));
        out.plots.push_back(std::move(pl));
    }

    // Plot 2: 2D Desirability Contour / Heatmap over first two factors
    if (k >= 2 && !is_mixture) {
        const int grid_n = 21;
        st::engine::PlotSpec pl;
        pl.key = "desirability_contour";
        pl.title = "Desirability Surface (" + dm.factor_names[0] + " vs " + dm.factor_names[1] + ")";
        pl.kind = st::engine::PlotKind::Heatmap;
        pl.x_label = dm.factor_names[0];
        pl.y_label = dm.factor_names[1];
        pl.matrix.resize(static_cast<size_t>(grid_n), std::vector<double>(static_cast<size_t>(grid_n), 0.0));
        std::vector<double> x = best.x;
        for (int iy = 0; iy < grid_n; ++iy) {
            const double fy = lb[1] + (ub[1] - lb[1]) * static_cast<double>(iy) / static_cast<double>(grid_n - 1);
            pl.row_labels.push_back(fmt_double(fy, 3));
            for (int ix = 0; ix < grid_n; ++ix) {
                const double fx = lb[0] + (ub[0] - lb[0]) * static_cast<double>(ix) / static_cast<double>(grid_n - 1);
                if (iy == 0) pl.col_labels.push_back(fmt_double(fx, 3));
                x[0] = fx;
                x[1] = fy;
                std::vector<double> pr, dv;
                pl.matrix[static_cast<size_t>(iy)][static_cast<size_t>(ix)] = predict_all(x, pr, dv);
            }
        }
        out.plots.push_back(std::move(pl));
    }

    out.scalars["composite_desirability"] = best.D;
    out.scalars["n_responses"] = static_cast<double>(n_resp);
    out.scalars["n_factors"] = static_cast<double>(k);
    job.report_progress(1.0, "Completed DOEMULTRESPONSE");
    return out;
}

// =============================================================================
//  DOEAUGMENT — Augment an existing design (fold-over, axial, center, D-opt)
// =============================================================================

st::core::Result<st::engine::ProcedureOutput> run_doe_augment(
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request,
    st::core::JobContext& job) {
    job.report_progress(0.1, "Loading existing design");
    std::vector<std::string> x_names = request.input_list("Factors");
    if (x_names.empty()) x_names = request.input_list("X");

    DesignMatrix orig;
    if (!x_names.empty()) {
        std::vector<std::vector<double>> dummy;
        std::vector<size_t> row_idx;
        auto res = load_design_from_databook(databook, x_names, {}, request, true, false, dummy, row_idx);
        if (!res) return res.error();
        orig = std::move(*res);
    } else {
        // Fallback: generate a base 2^(4-1) fractional factorial to augment
        FactorialOptions fo;
        fo.k = std::clamp(request.option_int("n_factors", 4), 2, 10);
        fo.p = (fo.k >= 4) ? 1 : 0;
        fo.factor_names = parse_factor_names(request, fo.k);
        orig = generate_factorial_2level(fo);
    }

    const int n0 = orig.n_runs();
    const int k = orig.n_factors();
    const std::string mode = lower_copy(request.option_str("augment_type", "foldover"));
    const int eval_order = parse_model_order(request, (mode == "axial" || mode == "star") ? 3 : 2, "model_order");
    const DesignEvaluation before_ev = evaluate_design(orig, eval_order);

    DesignMatrix aug = orig;
    aug.design_name = "Augmented Design (" + mode + ")";
    aug.design_type = "Augmented (" + mode + ")";
    aug.block.assign(static_cast<size_t>(n0), 1);
    aug.point_type.assign(static_cast<size_t>(n0), "Original");

    Eigen::MatrixXd extra;
    std::string ptype = "Augmented";
    if (mode == "axial" || mode == "star") {
        const std::string at = lower_copy(request.option_str("alpha_type", "rotatable"));
        double alpha = std::pow(static_cast<double>(n0), 0.25);
        if (at == "face" || at == "ccf") alpha = 1.0;
        else if (at == "spherical") alpha = std::sqrt(static_cast<double>(k));
        else if (at == "custom") alpha = std::max(0.1, request.option_double("alpha", 1.0));
        extra = Eigen::MatrixXd::Zero(2 * k, k);
        for (int j = 0; j < k; ++j) {
            extra(2 * j, j) = -alpha;
            extra(2 * j + 1, j) = alpha;
        }
        ptype = "Axial";
        aug.default_model_order = 3;
    } else if (mode == "center") {
        const int nc = std::clamp(request.option_int("center_points", 4), 1, 50);
        extra = Eigen::MatrixXd::Zero(nc, k);
        aug.n_center_points += nc;
        ptype = "Center";
    } else if (mode == "replicate") {
        extra = orig.coded;
        ptype = "Replicate";
    } else if (mode == "single_factor_foldover" || mode == "single_foldover") {
        const int keep_col = std::clamp(request.option_int("foldover_factor", 0), 0, std::max(0, k - 1));
        extra = -orig.coded;
        extra.col(keep_col) = orig.coded.col(keep_col);
        ptype = "Fold-Over";
    } else if (mode == "optimal" || mode == "d_optimal") {
        const int n_add = std::clamp(request.option_int("n_add", 4), 1, 50);
        const uint32_t seed = static_cast<uint32_t>(std::max(0, request.option_int("seed", 42)));
        extra = select_optimal_augmentation(orig.coded, orig.factor_names, n_add, eval_order, 3, seed);
        ptype = "D-Optimal";
    } else {
        // Default: full fold-over
        extra = -orig.coded;
        ptype = "Fold-Over";
    }

    const int n_add = static_cast<int>(extra.rows());
    Eigen::MatrixXd merged(n0 + n_add, k);
    merged.topRows(n0) = orig.coded;
    merged.bottomRows(n_add) = extra;
    aug.coded = std::move(merged);
    for (int i = 0; i < n_add; ++i) {
        aug.std_order.push_back(n0 + i + 1);
        aug.run_order.push_back(n0 + i + 1);
        aug.block.push_back(2);
        aug.point_type.push_back(ptype);
        for (size_t j = 0; j < aug.text_values.size(); ++j) {
            if (!aug.text_values[j].empty()) {
                aug.text_values[j].push_back(aug.text_values[j][static_cast<size_t>(i) % aug.text_values[j].size()]);
            }
        }
    }
    sync_natural_from_coded(aug);

    const DesignEvaluation after_ev = evaluate_design(aug, eval_order);

    // Before vs After comparison table
    st::engine::TableOutput cmp;
    cmp.key = "augment_comparison";
    cmp.title = "Augmentation Before vs After Comparison";
    cmp.headers = {"Metric", "Original", "Augmented", "Change"};
    auto add_cmp = [&](const std::string& label, double b, double a) {
        cmp.rows.push_back({label, b, a, a - b});
    };
    add_cmp("Runs (N)", static_cast<double>(before_ev.n_runs), static_cast<double>(after_ev.n_runs));
    add_cmp("Error DF", static_cast<double>(before_ev.df_error), static_cast<double>(after_ev.df_error));
    add_cmp("D-Efficiency (%)", before_ev.d_efficiency, after_ev.d_efficiency);
    add_cmp("G-Efficiency (%)", before_ev.g_efficiency, after_ev.g_efficiency);
    add_cmp("A-Efficiency (%)", before_ev.a_efficiency, after_ev.a_efficiency);
    add_cmp("Max |Correlation|", before_ev.max_abs_corr, after_ev.max_abs_corr);
    add_cmp("Max VIF", before_ev.max_vif, after_ev.max_vif);
    add_cmp("Condition Number", before_ev.condition_number, after_ev.condition_number);

    job.report_progress(1.0, "Completed DOEAUGMENT");
    return build_design_output("DOEAUGMENT", "DOE — Augment Design (" + mode + ")",
                               aug, after_ev, {std::move(cmp)});
}

// =============================================================================
//  SCREENINGSELECT — Catalog of Recommended Screening Designs
// =============================================================================

st::core::Result<st::engine::ProcedureOutput> run_screening_select(
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request,
    st::core::JobContext& job) {
    (void)databook;
    job.report_progress(0.2, "Evaluating screening design catalog");

    const int k = std::clamp(request.option_int("n_factors", 5), 2, 23);
    const int max_runs = std::clamp(request.option_int("max_runs", 32), k + 1, 256);

    struct CatalogEntry {
        std::string name;
        std::string family;
        int runs;
        std::string resolution;
        bool quadratic_estimable;
        std::string notes;
    };

    std::vector<CatalogEntry> entries;

    // 1. Plackett-Burman
    for (int pb_n : {8, 12, 16, 20, 24}) {
        if (k <= pb_n - 1 && pb_n <= max_runs) {
            entries.push_back({
                "Plackett-Burman N=" + std::to_string(pb_n), "Plackett-Burman",
                pb_n, "III", false, "Orthogonal main effects; partial 2FI aliasing."
            });
            break;
        }
    }

    // 2. Fractional Factorials 2^(k-p)
    for (int p = std::max(0, k - 2); p >= 0; --p) {
        const int runs = 1 << (k - p);
        if (runs < k + 1 || runs > max_runs || (k - p) > 8) continue;
        int res_num = k;
        (void)classic_fractional_generators(k, p, res_num);
        std::string res_str = (p == 0) ? "Full" :
            (res_num == 3 ? "III" : (res_num == 4 ? "IV" : (res_num == 5 ? "V" : (res_num == 6 ? "VI" : "VII+"))));
        entries.push_back({
            p == 0 ? ("Full Factorial 2^" + std::to_string(k))
                   : ("Fractional 2^(" + std::to_string(k) + "-" + std::to_string(p) + ")"),
            p == 0 ? "Full Factorial" : "Fractional Factorial",
            runs, res_str, false,
            (p == 0 || res_num >= 5) ? "Main effects & 2FI clear." :
                (res_num == 4 ? "Main effects clear of 2FI." : "Main effects aliased with 2FI.")
        });
    }

    // 3. Definitive Screening Design (DSD)
    if (k >= 4 && k <= 24) {
        const int m = (k % 2 == 0) ? k : (k + 1);
        const int cm = (m == 10) ? 10 : (m == 16 ? 18 : (m == 22 ? 24 : m));
        const int dsd_n = 2 * cm + 1;
        if (dsd_n <= max_runs) {
            entries.push_back({
                "Definitive Screening (DSD)", "DSD",
                dsd_n, "IV+", true, "Main effects orthogonal to 2FI & quadratic terms; 3 levels."
            });
        }
    }

    // 4. Taguchi arrays
    if (k <= 3 && 4 <= max_runs) entries.push_back({"Taguchi L4 (2^3)", "Taguchi", 4, "III", false, "Ultra-compact 2-level orthogonal array."});
    if (k <= 7 && 8 <= max_runs) entries.push_back({"Taguchi L8 (2^7)", "Taguchi", 8, "III", false, "Classic 2-level orthogonal array."});
    if (k <= 4 && 9 <= max_runs) entries.push_back({"Taguchi L9 (3^4)", "Taguchi", 9, "III", false, "3-level orthogonal array."});
    if (k <= 11 && 12 <= max_runs) entries.push_back({"Taguchi L12 (2^11)", "Taguchi", 12, "III", false, "2-level orthogonal array (no 2FI columns)."});
    if (k <= 8 && 18 <= max_runs) entries.push_back({"Taguchi L18 (2^1 x 3^7)", "Taguchi", 18, "III", false, "Mixed 2/3-level robust array."});

    // 5. D-Optimal minimal screening
    const int d_min = std::min(max_runs, k + 2);
    if (d_min >= k + 1) {
        entries.push_back({
            "D-Optimal Main Effects", "Computer-Generated",
            d_min, "Custom", false, "Flexible run count via Fedorov exchange."
        });
    }

    // Sort by run count ascending
    std::sort(entries.begin(), entries.end(), [](const CatalogEntry& a, const CatalogEntry& b) {
        return a.runs < b.runs;
    });

    st::engine::ProcedureOutput out;
    out.procedure_id = "SCREENINGSELECT";
    out.title = "Screening Design Selection (k=" + std::to_string(k) + ", budget<=" + std::to_string(max_runs) + ")";

    std::ostringstream sum;
    sum << "Found " << entries.size() << " candidate screening designs for " << k
        << " factors within " << max_runs << " runs.";
    if (!entries.empty()) {
        sum << "\nMost compact option: " << entries.front().name
            << " (" << entries.front().runs << " runs, Resolution " << entries.front().resolution << ").";
    }
    out.analysis_summary = sum.str();

    st::engine::TableOutput tbl;
    tbl.key = "screening_catalog";
    tbl.title = "Recommended Screening Designs";
    tbl.headers = {"Design", "Family", "Runs", "Error DF (Main)", "Resolution", "Quad Capable", "Recommended", "Notes"};
    for (const auto& e : entries) {
        const int df_err = std::max(0, e.runs - (k + 1));
        const bool rec = (e.family == "DSD") || (e.resolution == "IV" || e.resolution == "V" || e.resolution == "Full") || (e.runs <= k + 5);
        tbl.rows.push_back({
            e.name, e.family, static_cast<int64_t>(e.runs), static_cast<int64_t>(df_err),
            e.resolution, e.quadratic_estimable, rec, e.notes
        });
    }
    out.tables.push_back(std::move(tbl));

    // Plot: Runs comparison bar chart
    st::engine::PlotSpec pl;
    pl.key = "screening_runs_chart";
    pl.title = "Run Count Comparison (k=" + std::to_string(k) + ")";
    pl.kind = st::engine::PlotKind::Bar;
    pl.x_label = "Design";
    pl.y_label = "Runs (N)";
    st::engine::PlotSeries s;
    s.name = "Runs";
    s.kind = st::engine::PlotKind::Bar;
    for (size_t i = 0; i < entries.size(); ++i) {
        s.x.push_back(static_cast<double>(i + 1));
        s.y.push_back(static_cast<double>(entries[i].runs));
        s.labels.push_back(entries[i].name);
    }
    pl.series.push_back(std::move(s));
    pl.ref_lines.push_back({true, static_cast<double>(k + 1), "Min (k+1)", "#DC2626", "dash"});
    out.plots.push_back(std::move(pl));

    out.scalars["n_candidates"] = static_cast<double>(entries.size());
    out.scalars["n_factors"] = static_cast<double>(k);
    out.scalars["max_runs"] = static_cast<double>(max_runs);
    if (!entries.empty()) out.scalars["min_runs"] = static_cast<double>(entries.front().runs);

    job.report_progress(1.0, "Completed SCREENINGSELECT");
    return out;
}

}  // namespace st::proc::doe
