// =============================================================================
//  compare_anova.cpp — ANOVA, VARCOMPS, RM_ONEWAY, RM_FACTORIAL, GLM
// =============================================================================

#include "compare_common.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace st::proc::cmp_detail {
namespace {

using namespace st::engine;

struct FactorInfo {
    std::string name;
    std::vector<std::string> levels;
    std::vector<int> obs_level;  // index into levels for each valid obs
};

struct TermSpec {
    std::string label;
    std::vector<int> col_indices;  // indices in full design matrix X
    bool is_interaction{false};
};

// Build sum-to-zero design matrix with intercept, main effects, optional covariates, optional 2-way interactions
struct LinearModelDesign {
    Eigen::MatrixXd X;
    Eigen::VectorXd y;
    std::vector<std::string> param_names;
    std::vector<TermSpec> terms;
    std::vector<FactorInfo> factors;
    std::vector<std::string> cov_names;
    std::vector<double> cov_means;
    std::vector<std::size_t> valid_rows;
    std::vector<std::vector<int>> main_term_cols;
};

LinearModelDesign build_linear_design(
    const std::vector<double>& y_vec,
    const std::vector<std::size_t>& valid_rows,
    const std::vector<FactorInfo>& factors,
    const std::vector<std::string>& cov_names,
    const std::vector<std::vector<double>>& cov_cols,
    bool include_interactions) {
    LinearModelDesign d;
    d.valid_rows = valid_rows;
    d.factors = factors;
    d.cov_names = cov_names;
    const std::size_t n = y_vec.size();
    d.y.resize(static_cast<Eigen::Index>(n));
    for (std::size_t i = 0; i < n; ++i) {
        d.y(static_cast<Eigen::Index>(i)) = y_vec[i];
    }

    // Build column data as vectors first
    std::vector<std::vector<double>> cols;
    cols.emplace_back(n, 1.0);
    d.param_names.push_back("Intercept");

    // Continuous covariates (uncentered for standard regression coefs; store means for LS means)
    d.cov_means.assign(cov_cols.size(), 0.0);
    for (std::size_t c = 0; c < cov_cols.size(); ++c) {
        double sm = 0.0;
        for (double v : cov_cols[c]) sm += v;
        d.cov_means[c] = (n > 0) ? sm / static_cast<double>(n) : 0.0;
        const int idx = static_cast<int>(cols.size());
        cols.push_back(cov_cols[c]);
        d.param_names.push_back(cov_names[c]);
        d.terms.push_back({cov_names[c], {idx}, false});
    }

    // Categorical main effects (sum-to-zero coding)
    d.main_term_cols.resize(factors.size());
    for (std::size_t f = 0; f < factors.size(); ++f) {
        const int L = static_cast<int>(factors[f].levels.size());
        const int k = std::max(0, L - 1);
        TermSpec ts;
        ts.label = factors[f].name;
        for (int j = 0; j < k; ++j) {
            std::vector<double> col(n, 0.0);
            for (std::size_t i = 0; i < n; ++i) {
                const int lv = factors[f].obs_level[i];
                if (lv == j) col[i] = 1.0;
                else if (lv == L - 1) col[i] = -1.0;
            }
            const int idx = static_cast<int>(cols.size());
            cols.push_back(std::move(col));
            d.param_names.push_back(factors[f].name + "[" + factors[f].levels[static_cast<std::size_t>(j)] + "]");
            ts.col_indices.push_back(idx);
            d.main_term_cols[f].push_back(idx);
        }
        if (!ts.col_indices.empty()) {
            d.terms.push_back(std::move(ts));
        }
    }

    // 2-way interactions among categorical factors
    if (include_interactions && factors.size() >= 2) {
        for (std::size_t f1 = 0; f1 < factors.size(); ++f1) {
            for (std::size_t f2 = f1 + 1; f2 < factors.size(); ++f2) {
                if (d.main_term_cols[f1].empty() || d.main_term_cols[f2].empty()) continue;
                TermSpec ts;
                ts.label = factors[f1].name + ":" + factors[f2].name;
                ts.is_interaction = true;
                for (int c1 : d.main_term_cols[f1]) {
                    for (int c2 : d.main_term_cols[f2]) {
                        std::vector<double> prod(n, 0.0);
                        for (std::size_t i = 0; i < n; ++i) {
                            prod[i] = cols[static_cast<std::size_t>(c1)][i] *
                                      cols[static_cast<std::size_t>(c2)][i];
                        }
                        const int idx = static_cast<int>(cols.size());
                        cols.push_back(std::move(prod));
                        d.param_names.push_back(
                            d.param_names[static_cast<std::size_t>(c1)] + "*" +
                            d.param_names[static_cast<std::size_t>(c2)]);
                        ts.col_indices.push_back(idx);
                    }
                }
                d.terms.push_back(std::move(ts));
            }
        }
    }

    d.X.resize(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(cols.size()));
    for (std::size_t j = 0; j < cols.size(); ++j) {
        for (std::size_t i = 0; i < n; ++i) {
            d.X(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = cols[j][i];
        }
    }
    return d;
}

struct AnovaTermRow {
    std::string label;
    double ss_type3{0.0};
    double ss_type1{0.0};
    int df{0};
    double ms{0.0};
    double f_stat{0.0};
    double p_value{1.0};
};

struct AnovaFitSummary {
    st::math::OlsResult ols;
    std::vector<AnovaTermRow> rows;
    int df_error{0};
    double sse{0.0};
    double mse{0.0};
    double sst{0.0};
    int df_total{0};
    int full_rank{0};
};

AnovaFitSummary compute_anova_table(const LinearModelDesign& d) {
    AnovaFitSummary res;
    const int n = static_cast<int>(d.X.rows());
    const int p = static_cast<int>(d.X.cols());
    auto full_fit = compute_design_sse(d.X, d.y);
    res.full_rank = full_fit.rank;
    res.sse = full_fit.sse;
    res.df_error = std::max(0, n - full_fit.rank);
    res.mse = (res.df_error > 0) ? res.sse / static_cast<double>(res.df_error) : 0.0;
    const double ybar = d.y.mean();
    res.sst = (d.y.array() - ybar).square().sum();
    res.df_total = std::max(0, n - 1);

    auto ols_res = st::math::fit_ols(d.X, d.y, true);
    if (ols_res) {
        res.ols = std::move(*ols_res);
    }

    // Sequential (Type I) SS
    std::vector<int> seq_cols = {0};  // intercept
    double prev_sse = compute_design_sse(subset_columns(d.X, seq_cols), d.y).sse;
    int prev_rank = 1;

    for (const auto& term : d.terms) {
        // Type I
        for (int ci : term.col_indices) seq_cols.push_back(ci);
        auto seq_fit = compute_design_sse(subset_columns(d.X, seq_cols), d.y);
        const double ss1 = std::max(0.0, prev_sse - seq_fit.sse);
        prev_sse = seq_fit.sse;
        const int df1 = std::max(0, seq_fit.rank - prev_rank);
        prev_rank = seq_fit.rank;

        // Type III: drop this term from full model
        std::set<int> drop(term.col_indices.begin(), term.col_indices.end());
        std::vector<int> keep;
        keep.reserve(static_cast<std::size_t>(p));
        for (int j = 0; j < p; ++j) {
            if (drop.find(j) == drop.end()) keep.push_back(j);
        }
        auto red_fit = compute_design_sse(subset_columns(d.X, keep), d.y);
        const double ss3 = std::max(0.0, red_fit.sse - full_fit.sse);
        int df3 = std::max(0, full_fit.rank - red_fit.rank);
        if (df3 == 0) df3 = df1;

        AnovaTermRow row;
        row.label = term.label;
        row.ss_type3 = ss3;
        row.ss_type1 = ss1;
        row.df = df3;
        row.ms = (df3 > 0) ? ss3 / static_cast<double>(df3) : 0.0;
        row.f_stat = (df3 > 0 && res.mse > 1e-18) ? row.ms / res.mse : 0.0;
        row.p_value = (df3 > 0 && res.df_error > 0)
            ? 1.0 - st::math::f_cdf(row.f_stat, static_cast<double>(df3), static_cast<double>(res.df_error))
            : 1.0;
        res.rows.push_back(std::move(row));
    }
    return res;
}

st::core::Result<std::vector<FactorInfo>> extract_factors(
    const st::model::DataBook& databook,
    const std::vector<std::string>& fnames,
    const std::vector<std::size_t>& valid_rows) {
    std::vector<FactorInfo> out;
    out.reserve(fnames.size());
    for (const auto& fn : fnames) {
        const auto* col = databook.resolve_column(fn);
        if (!col) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "Factor column not found: " + fn);
        }
        FactorInfo fi;
        fi.name = col->name;
        std::map<std::string, int> lvl_map;
        fi.obs_level.reserve(valid_rows.size());
        for (std::size_t r : valid_rows) {
            const std::string lbl = format_factor_value(*col, r);
            auto it = lvl_map.find(lbl);
            int idx = 0;
            if (it == lvl_map.end()) {
                idx = static_cast<int>(fi.levels.size());
                lvl_map[lbl] = idx;
                fi.levels.push_back(lbl);
            } else {
                idx = it->second;
            }
            fi.obs_level.push_back(idx);
        }
        out.push_back(std::move(fi));
    }
    return out;
}

// Compute LS Means (marginal adjusted means) for each factor level
TableOutput compute_ls_means_table(const LinearModelDesign& d,
                                   const AnovaFitSummary& fit,
                                   double conf_pct) {
    TableOutput t;
    t.key = "ls_means";
    t.title = "Least Squares (Adjusted) Means";
    t.headers = {"Factor", "Level", "LS Mean", "Std. Error", "Lower Limit", "Upper Limit"};
    const double alpha = 1.0 - conf_pct / 100.0;
    const double t_crit = (fit.df_error > 0)
        ? st::math::t_quantile(1.0 - alpha * 0.5, static_cast<double>(fit.df_error))
        : 0.0;

    for (std::size_t f = 0; f < d.factors.size(); ++f) {
        const int L = static_cast<int>(d.factors[f].levels.size());
        for (int lv = 0; lv < L; ++lv) {
            Eigen::VectorXd x0 = Eigen::VectorXd::Zero(d.X.cols());
            x0(0) = 1.0;
            for (std::size_t c = 0; c < d.cov_means.size(); ++c) {
                x0(static_cast<Eigen::Index>(1 + c)) = d.cov_means[c];
            }
            const auto code = sum_to_zero_code(lv, L);
            for (std::size_t j = 0; j < code.size(); ++j) {
                x0(d.main_term_cols[f][j]) = code[j];
            }
            const double mean = x0.dot(fit.ols.beta);
            const double var = (x0.transpose() * fit.ols.cov_beta * x0)(0, 0);
            const double se = std::sqrt(std::max(var, 0.0));
            t.rows.push_back({
                cell_str(d.factors[f].name),
                cell_str(d.factors[f].levels[static_cast<std::size_t>(lv)]),
                cell_num(mean), cell_num(se),
                cell_num(mean - t_crit * se), cell_num(mean + t_crit * se)
            });
        }
    }
    return t;
}

// -----------------------------------------------------------------------------
// 5. ANOVA — Multifactor ANOVA
// -----------------------------------------------------------------------------
class MultifactorAnovaProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "ANOVA",
            "Multifactor ANOVA",
            "Compare/Analysis of Variance/Multifactor ANOVA",
            "Compare",
            "Multifactor analysis of variance using sum-to-zero coding, reporting Type III and "
            "Type I sequential sums of squares, main effects, 2-way interactions, LS means, and residual diagnostics.",
            "Multifactor ANOVA.md",
            {"anova", "multifactor", "type iii", "interaction", "ls means"},
            {"MULTIFACTOR_ANOVA"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Dependent Variable", InputKind::NumericColumn, true, "Numeric response column"},
            {"Factors", "Factors", InputKind::AnyColumnList, true, "Comma-separated factor column names"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"MaxOrder", "Max Interaction Order", OptionKind::Int, 2, 1, 2, true, {},
             "1 = main effects only, 2 = main effects + 2-way interactions"},
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.99, true, {},
             "Confidence level for LS means intervals"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"anova", "ANOVA Table (Type III & Type I)", OutputKind::Table, true, {}},
            {"ls_means", "Table of Least Squares Means", OutputKind::Table, true, {}},
            {"means_plot", "Main Effects Means Plot", OutputKind::Plot, true, {}},
            {"resid_vs_fitted", "Residuals vs Fitted", OutputKind::Plot, true, {}}
        };
    }

    std::vector<SaveItemSpec> save_items() const override {
        return {
            {"fitted", "Fitted Values", "FIT", "Model predicted values"},
            {"residuals", "Residuals", "RESID", "Model residuals"}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        const std::string yname = req.input_str("Y", req.input_str("Data"));
        auto fnames = req.input_list("Factors");
        if (fnames.empty()) fnames = req.input_list("Groups");
        const auto* ycol = databook.resolve_column(yname);
        if (!ycol || fnames.empty()) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "ANOVA requires Y and Factors");
        }

        std::vector<const st::model::Column*> fcols;
        std::size_t max_rows = ycol->size();
        for (const auto& fn : fnames) {
            const auto* fc = databook.resolve_column(fn);
            if (!fc) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                            "Factor column not found: " + fn);
            }
            fcols.push_back(fc);
            max_rows = std::min(max_rows, fc->size());
        }

        std::vector<double> y_vec;
        std::vector<std::size_t> valid_rows;
        for (std::size_t i = 0; i < max_rows; ++i) {
            if (req.is_row_excluded(i)) continue;
            const double yv = ycol->as_double(i);
            if (!st::core::is_finite_data(yv)) continue;
            bool ok = true;
            for (const auto* fc : fcols) {
                if (fc->is_missing(i)) { ok = false; break; }
            }
            if (!ok) continue;
            y_vec.push_back(yv);
            valid_rows.push_back(i);
        }
        if (y_vec.size() < 4) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "Insufficient observations for Multifactor ANOVA");
        }

        auto fres = extract_factors(databook, fnames, valid_rows);
        if (!fres) return fres.error();
        const int max_order = req.option_int("MaxOrder", 2);
        const double conf_pct = get_confidence_pct(req);

        auto design = build_linear_design(y_vec, valid_rows, *fres, {}, {}, max_order >= 2);
        if (static_cast<int>(design.X.rows()) < static_cast<int>(design.X.cols())) {
            // Fall back to main effects only if saturated
            design = build_linear_design(y_vec, valid_rows, *fres, {}, {}, false);
        }
        const auto fit = compute_anova_table(design);

        ProcedureOutput out;
        out.procedure_id = "ANOVA";
        out.title = "Multifactor ANOVA: " + ycol->name;

        if (req.output_enabled("anova")) {
            TableOutput t;
            t.key = "anova";
            t.title = "Analysis of Variance (Type III Sum of Squares)";
            t.headers = {"Source", "Type III SS", "Type I SS", "DF", "Mean Square", "F-Ratio", "P-Value"};
            double sum_ss = 0.0;
            for (const auto& r : fit.rows) {
                sum_ss += r.ss_type1;
                t.rows.push_back({
                    cell_str(r.label), cell_num(r.ss_type3), cell_num(r.ss_type1),
                    cell_int(r.df), cell_num(r.ms), cell_num(r.f_stat), cell_num(r.p_value)
                });
                out.scalars["f_" + r.label] = r.f_stat;
                out.scalars["p_" + r.label] = r.p_value;
                out.scalars["ss3_" + r.label] = r.ss_type3;
            }
            t.rows.push_back({
                cell_str("Residual"), cell_num(fit.sse), cell_num(fit.sse),
                cell_int(fit.df_error), cell_num(fit.mse), cell_blank(), cell_blank()
            });
            t.rows.push_back({
                cell_str("Total (corrected)"), cell_num(fit.sst), cell_num(fit.sst),
                cell_int(fit.df_total), cell_blank(), cell_blank(), cell_blank()
            });
            (void)sum_ss;
            t.footnotes.push_back("R-squared = " + fmt_num(fit.ols.r_squared * 100.0, 4) +
                                  "%, Adj R-squared = " + fmt_num(fit.ols.adj_r_squared * 100.0, 4) + "%");
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("ls_means") && fit.ols.beta.size() > 0) {
            out.tables.push_back(compute_ls_means_table(design, fit, conf_pct));
        }

        if (req.output_enabled("means_plot") && !design.factors.empty()) {
            const auto& f0 = design.factors[0];
            std::vector<double> m, lo, hi;
            const double alpha = 1.0 - conf_pct / 100.0;
            const double tc = (fit.df_error > 0)
                ? st::math::t_quantile(1.0 - alpha * 0.5, static_cast<double>(fit.df_error))
                : 0.0;
            for (int lv = 0; lv < static_cast<int>(f0.levels.size()); ++lv) {
                Eigen::VectorXd x0 = Eigen::VectorXd::Zero(design.X.cols());
                x0(0) = 1.0;
                const auto code = sum_to_zero_code(lv, static_cast<int>(f0.levels.size()));
                for (std::size_t j = 0; j < code.size(); ++j) x0(design.main_term_cols[0][j]) = code[j];
                const double mn = x0.dot(fit.ols.beta);
                const double se = std::sqrt(std::max((x0.transpose() * fit.ols.cov_beta * x0)(0, 0), 0.0));
                m.push_back(mn);
                lo.push_back(mn - tc * se);
                hi.push_back(mn + tc * se);
            }
            out.plots.push_back(make_means_interval_plot(
                "means_plot", "Means Plot: " + f0.name, f0.name, ycol->name, f0.levels, m, lo, hi,
                design.y.mean()));
        }

        if (req.output_enabled("resid_vs_fitted") && fit.ols.fitted.size() > 0) {
            PlotSpec rp;
            rp.key = "resid_vs_fitted";
            rp.title = "Residuals vs Fitted";
            rp.kind = PlotKind::Scatter;
            rp.x_label = "Fitted";
            rp.y_label = "Residual";
            PlotSeries pts;
            pts.name = "Residuals";
            pts.kind = PlotKind::Scatter;
            pts.color = "#2563EB";
            pts.row_indices = valid_rows;
            pts.x.assign(fit.ols.fitted.data(), fit.ols.fitted.data() + fit.ols.fitted.size());
            pts.y.assign(fit.ols.residuals.data(), fit.ols.residuals.data() + fit.ols.residuals.size());
            rp.series.push_back(std::move(pts));
            rp.ref_lines.push_back({true, 0.0, "Zero", "#64748B", "dash"});
            out.plots.push_back(std::move(rp));
        }

        if (fit.ols.fitted.size() > 0) {
            std::vector<double> vf(fit.ols.fitted.data(), fit.ols.fitted.data() + fit.ols.fitted.size());
            std::vector<double> vr(fit.ols.residuals.data(), fit.ols.residuals.data() + fit.ols.residuals.size());
            out.saveable_columns.push_back({"fitted", st::model::Column::make_numeric("FIT", vf)});
            out.saveable_columns.push_back({"residuals", st::model::Column::make_numeric("RESID", vr)});
        }

        out.scalars["n"] = static_cast<double>(y_vec.size());
        out.scalars["sse"] = fit.sse;
        out.scalars["mse"] = fit.mse;
        out.scalars["sst"] = fit.sst;
        out.scalars["df_error"] = static_cast<double>(fit.df_error);
        out.scalars["r_squared"] = fit.ols.r_squared;
        out.scalars["adj_r_squared"] = fit.ols.adj_r_squared;

        out.analysis_summary =
            "Multifactor ANOVA (" + ycol->name + ", N=" + std::to_string(y_vec.size()) +
            "): R^2 = " + fmt_num(fit.ols.r_squared * 100.0, 4) +
            "%, MSE = " + fmt_num(fit.mse, 5) + ".";
        return out;
    }
};

// -----------------------------------------------------------------------------
// 6. VARCOMPS — Variance Components Analysis (Nested / Random Effects)
// -----------------------------------------------------------------------------
class VarCompsProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "VARCOMPS",
            "Variance Components Analysis",
            "Compare/Analysis of Variance/Variance Components Analysis",
            "Compare",
            "Estimates random-effects variance components for one-way or nested multi-stage hierarchies "
            "using Method of Moments (ANOVA EMS), % total variance, and Intraclass Correlation (ICC).",
            "Variance Components Analysis.md",
            {"variance components", "random effects", "nested", "icc", "ems"},
            {"VARIANCE_COMPONENTS"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Dependent Variable", InputKind::NumericColumn, true, "Numeric response column"},
            {"Factors", "Nested Factors (outer to inner)", InputKind::AnyColumnList, true,
             "Hierarchy of random factor columns from highest to lowest level"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"anova", "Nested ANOVA Table", OutputKind::Table, true, {}},
            {"components", "Variance Components", OutputKind::Table, true, {}},
            {"plot", "Variance Contributions Plot", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        const std::string yname = req.input_str("Y", req.input_str("Data"));
        auto fnames = req.input_list("Factors");
        if (fnames.empty()) {
            const std::string g = req.input_str("Group");
            if (!g.empty()) fnames.push_back(g);
        }
        const auto* ycol = databook.resolve_column(yname);
        if (!ycol || fnames.empty()) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "VARCOMPS requires Y and at least one Factor");
        }
        std::vector<const st::model::Column*> fcols;
        std::size_t max_rows = ycol->size();
        for (const auto& fn : fnames) {
            const auto* fc = databook.resolve_column(fn);
            if (!fc) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                            "Factor column not found: " + fn);
            }
            fcols.push_back(fc);
            max_rows = std::min(max_rows, fc->size());
        }

        // Collect complete cases
        std::vector<double> y;
        std::vector<std::vector<std::string>> fkeys(fcols.size());
        for (std::size_t i = 0; i < max_rows; ++i) {
            if (req.is_row_excluded(i)) continue;
            const double yv = ycol->as_double(i);
            if (!st::core::is_finite_data(yv)) continue;
            bool ok = true;
            std::vector<std::string> row_k(fcols.size());
            for (std::size_t f = 0; f < fcols.size(); ++f) {
                if (fcols[f]->is_missing(i)) { ok = false; break; }
                row_k[f] = format_factor_value(*fcols[f], i);
            }
            if (!ok) continue;
            y.push_back(yv);
            for (std::size_t f = 0; f < fcols.size(); ++f) fkeys[f].push_back(row_k[f]);
        }

        const std::size_t n = y.size();
        const std::size_t L = fcols.size();
        if (n < 3) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "Insufficient observations for Variance Components Analysis");
        }

        double sum_y = 0.0;
        for (double v : y) sum_y += v;
        const double grand_mean = sum_y / static_cast<double>(n);

        // Compute nested cumulative SS at each hierarchy level s = 0..L-1
        // Composite key at stage s = f0|f1|...|fs
        std::vector<double> ss_stage(L, 0.0);
        std::vector<std::size_t> n_groups(L, 0);
        std::vector<double> ss_inc(L, 0.0);
        std::vector<double> df_inc(L, 0.0);
        std::vector<double> ms_inc(L, 0.0);

        double prev_ss = 0.0;
        std::size_t prev_g = 1;
        for (std::size_t s = 0; s < L; ++s) {
            std::map<std::string, std::pair<double, std::size_t>> agg;
            for (std::size_t i = 0; i < n; ++i) {
                std::string key;
                for (std::size_t q = 0; q <= s; ++q) {
                    if (q > 0) key += "\x1f";
                    key += fkeys[q][i];
                }
                auto& p = agg[key];
                p.first += y[i];
                p.second += 1;
            }
            double ss = 0.0;
            for (const auto& [kstr, p] : agg) {
                (void)kstr;
                const double gm = p.first / static_cast<double>(p.second);
                ss += static_cast<double>(p.second) * (gm - grand_mean) * (gm - grand_mean);
            }
            ss_stage[s] = ss;
            n_groups[s] = agg.size();
            ss_inc[s] = std::max(0.0, ss - prev_ss);
            df_inc[s] = static_cast<double>(agg.size() > prev_g ? agg.size() - prev_g : 0);
            ms_inc[s] = (df_inc[s] > 0.0) ? ss_inc[s] / df_inc[s] : 0.0;
            prev_ss = ss;
            prev_g = agg.size();
        }

        double ss_total = 0.0;
        for (double v : y) ss_total += (v - grand_mean) * (v - grand_mean);
        const double ss_err = std::max(0.0, ss_total - prev_ss);
        const double df_err = static_cast<double>(n > prev_g ? n - prev_g : 0);
        const double ms_err = (df_err > 0.0) ? ss_err / df_err : 0.0;

        // Solve EMS triangular system (exact for balanced; Satterthwaite/harmonic n_eff for unbalanced)
        std::vector<double> var_comp(L + 1, 0.0);
        var_comp[L] = ms_err;
        for (int s = static_cast<int>(L) - 1; s >= 0; --s) {
            const std::size_t su = static_cast<std::size_t>(s);
            const double next_ms = (su + 1 < L) ? ms_inc[su + 1] : ms_err;
            // Effective obs per group at level s (exact for balanced: n / n_groups[s])
            double n_eff = static_cast<double>(n) / static_cast<double>(std::max<std::size_t>(n_groups[su], 1));
            if (su == 0 && L == 1) {
                // Exact ANOVA n0 for unbalanced 1-way random effects
                std::map<std::string, std::size_t> cnt;
                for (std::size_t i = 0; i < n; ++i) cnt[fkeys[0][i]]++;
                double sum_sq = 0.0;
                for (const auto& [kstr, c] : cnt) {
                    (void)kstr;
                    sum_sq += static_cast<double>(c * c);
                }
                const double nd = static_cast<double>(n);
                const double kd = static_cast<double>(cnt.size());
                if (kd > 1.0 && nd > 0.0) {
                    n_eff = (nd - sum_sq / nd) / (kd - 1.0);
                }
            }
            const double raw = (n_eff > 0.0) ? (ms_inc[su] - next_ms) / n_eff : 0.0;
            var_comp[su] = std::max(0.0, raw);
        }

        double total_var = 0.0;
        for (double vc : var_comp) total_var += vc;

        ProcedureOutput out;
        out.procedure_id = "VARCOMPS";
        out.title = "Variance Components Analysis: " + ycol->name;

        if (req.output_enabled("anova")) {
            TableOutput t;
            t.key = "anova";
            t.title = "Nested ANOVA Table";
            t.headers = {"Source", "Sum of Squares", "DF", "Mean Square"};
            for (std::size_t s = 0; s < L; ++s) {
                t.rows.push_back({cell_str(fcols[s]->name), cell_num(ss_inc[s]), cell_num(df_inc[s]), cell_num(ms_inc[s])});
            }
            t.rows.push_back({cell_str("Error"), cell_num(ss_err), cell_num(df_err), cell_num(ms_err)});
            t.rows.push_back({cell_str("Total (Corr.)"), cell_num(ss_total), cell_num(static_cast<double>(n - 1)), cell_blank()});
            out.tables.push_back(std::move(t));
        }

        std::vector<std::string> vc_labels;
        std::vector<double> vc_pcts;
        if (req.output_enabled("components")) {
            TableOutput t;
            t.key = "components";
            t.title = "Variance Component Estimates (ANOVA / Method of Moments)";
            t.headers = {"Component", "Variance Est.", "Std. Dev.", "% of Total", "Cumulative %"};
            double cum = 0.0;
            for (std::size_t s = 0; s <= L; ++s) {
                const std::string lbl = (s < L) ? fcols[s]->name : "Error";
                const double pct = (total_var > 0.0) ? 100.0 * var_comp[s] / total_var : 0.0;
                cum += pct;
                t.rows.push_back({
                    cell_str(lbl), cell_num(var_comp[s]), cell_num(std::sqrt(var_comp[s])),
                    cell_num(pct), cell_num(cum)
                });
                vc_labels.push_back(lbl);
                vc_pcts.push_back(pct);
                out.scalars["var_" + lbl] = var_comp[s];
                out.scalars["pct_" + lbl] = pct;
            }
            t.rows.push_back({
                cell_str("Total"), cell_num(total_var), cell_num(std::sqrt(total_var)),
                cell_num(100.0), cell_num(100.0)
            });
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("plot")) {
            PlotSpec bp;
            bp.key = "plot";
            bp.title = "Percent of Total Variance";
            bp.kind = PlotKind::Bar;
            bp.x_label = "Component";
            bp.y_label = "% of Total Variance";
            PlotSeries s;
            s.name = "% Variance";
            s.kind = PlotKind::Bar;
            s.color = "#2563EB";
            for (std::size_t i = 0; i < vc_pcts.size(); ++i) {
                s.x.push_back(static_cast<double>(i + 1));
                s.y.push_back(vc_pcts[i]);
                s.labels.push_back(vc_labels[i]);
            }
            bp.series.push_back(std::move(s));
            out.plots.push_back(std::move(bp));
        }

        const double icc = (total_var > 0.0) ? (total_var - var_comp[L]) / total_var : 0.0;
        out.scalars["total_variance"] = total_var;
        out.scalars["var_error"] = var_comp[L];
        out.scalars["var_group"] = var_comp[0];
        out.scalars["icc"] = icc;
        out.scalars["ms_error"] = ms_err;
        out.scalars["n"] = static_cast<double>(n);

        out.analysis_summary =
            "Variance Components (" + ycol->name + "): Total Var = " + fmt_num(total_var, 5) +
            ", Error Var = " + fmt_num(var_comp[L], 5) + ", ICC = " + fmt_num(icc, 4) + ".";
        return out;
    }
};

// -----------------------------------------------------------------------------
// 7. RM_ONEWAY — One-Way Repeated Measures ANOVA
// -----------------------------------------------------------------------------
class RmOneWayProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "RM_ONEWAY",
            "One-Way Repeated Measures ANOVA",
            "Compare/Analysis of Variance/One-Way Repeated Measures ANOVA",
            "Compare",
            "Repeated measures ANOVA with subject blocking, Greenhouse-Geisser epsilon correction, "
            "and nonparametric Friedman test.",
            "One-Way Repeated Measures ANOVA.md",
            {"repeated measures", "anova", "greenhouse-geisser", "sphericity", "friedman"},
            {"REPEATED_MEASURES_ONEWAY"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Conditions / Measures", InputKind::NumericColumnList, false, "Wide-format repeated measurement columns"},
            {"Y", "Response (long)", InputKind::NumericColumn, false, "Long-format response column"},
            {"Subject", "Subject (long)", InputKind::AnyColumn, false, "Long-format subject identifier"},
            {"Condition", "Condition (long)", InputKind::AnyColumn, false, "Long-format within-subject factor"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.99, true, {}, "Confidence level"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"anova", "Repeated Measures ANOVA Table", OutputKind::Table, true, {}},
            {"means", "Condition Means", OutputKind::Table, true, {}},
            {"friedman", "Friedman Nonparametric Test", OutputKind::Table, true, {}},
            {"means_plot", "Profile / Means Plot", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }

        Eigen::MatrixXd M;  // s x k complete subjects x conditions
        std::vector<std::string> cond_labels;
        const auto dlist = req.input_list("Data");

        if (dlist.size() >= 2) {
            std::vector<const st::model::Column*> cols;
            std::size_t nrows = 0;
            for (const auto& name : dlist) {
                const auto* col = databook.resolve_column(name);
                if (!col) {
                    return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                                "Column not found: " + name);
                }
                cols.push_back(col);
                cond_labels.push_back(col->name);
                nrows = (cols.size() == 1) ? col->size() : std::min(nrows, col->size());
            }
            std::vector<std::vector<double>> rows;
            for (std::size_t r = 0; r < nrows; ++r) {
                if (req.is_row_excluded(r)) continue;
                std::vector<double> vals;
                bool ok = true;
                for (const auto* col : cols) {
                    const double v = col->as_double(r);
                    if (!st::core::is_finite_data(v)) { ok = false; break; }
                    vals.push_back(v);
                }
                if (ok) rows.push_back(std::move(vals));
            }
            if (rows.size() < 2) {
                return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                            "At least 2 complete subjects are required");
            }
            M.resize(static_cast<Eigen::Index>(rows.size()), static_cast<Eigen::Index>(cols.size()));
            for (std::size_t i = 0; i < rows.size(); ++i) {
                for (std::size_t j = 0; j < cols.size(); ++j) {
                    M(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = rows[i][j];
                }
            }
        } else {
            const auto* ycol = databook.resolve_column(req.input_str("Y", req.input_str("Data")));
            const auto* scol = databook.resolve_column(req.input_str("Subject"));
            const auto* ccol = databook.resolve_column(req.input_str("Condition", req.input_str("Group")));
            if (!ycol || !scol || !ccol) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                            "Provide wide Data columns or long Y + Subject + Condition");
            }
            std::map<std::string, std::map<std::string, double>> grid;
            std::set<std::string> conds;
            const std::size_t n = std::min({ycol->size(), scol->size(), ccol->size()});
            for (std::size_t i = 0; i < n; ++i) {
                if (req.is_row_excluded(i)) continue;
                const double v = ycol->as_double(i);
                if (!st::core::is_finite_data(v) || scol->is_missing(i) || ccol->is_missing(i)) continue;
                const std::string sub = format_factor_value(*scol, i);
                const std::string cnd = format_factor_value(*ccol, i);
                grid[sub][cnd] = v;
                conds.insert(cnd);
            }
            cond_labels.assign(conds.begin(), conds.end());
            std::vector<std::vector<double>> complete;
            for (const auto& [sub, m] : grid) {
                (void)sub;
                if (m.size() == cond_labels.size()) {
                    std::vector<double> row;
                    for (const auto& cl : cond_labels) row.push_back(m.at(cl));
                    complete.push_back(std::move(row));
                }
            }
            if (complete.size() < 2 || cond_labels.size() < 2) {
                return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                            "RM_ONEWAY requires >= 2 complete subjects and >= 2 conditions");
            }
            M.resize(static_cast<Eigen::Index>(complete.size()), static_cast<Eigen::Index>(cond_labels.size()));
            for (std::size_t i = 0; i < complete.size(); ++i) {
                for (std::size_t j = 0; j < cond_labels.size(); ++j) {
                    M(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = complete[i][j];
                }
            }
        }

        const Eigen::Index s = M.rows();
        const Eigen::Index k = M.cols();
        const double sd = static_cast<double>(s);
        const double kd = static_cast<double>(k);
        const double grand = M.mean();
        const Eigen::VectorXd sub_means = M.rowwise().mean();
        const Eigen::RowVectorXd cond_means = M.colwise().mean();

        const double ss_total = (M.array() - grand).square().sum();
        const double ss_sub = kd * (sub_means.array() - grand).square().sum();
        const double ss_cond = sd * (cond_means.array() - grand).square().sum();
        const double ss_err = std::max(0.0, ss_total - ss_sub - ss_cond);

        const double df_cond = kd - 1.0;
        const double df_sub = sd - 1.0;
        const double df_err = df_cond * df_sub;
        const double ms_cond = ss_cond / df_cond;
        const double ms_sub = ss_sub / df_sub;
        const double ms_err = (df_err > 0.0) ? ss_err / df_err : 0.0;
        const double f_cond = (ms_err > 1e-18) ? ms_cond / ms_err : 0.0;
        const double p_cond = 1.0 - st::math::f_cdf(f_cond, df_cond, df_err);

        // Greenhouse-Geisser epsilon from double-centered covariance matrix S
        double eps_gg = 1.0;
        if (k > 2 && s > 2) {
            const Eigen::MatrixXd S = st::math::covariance_matrix(M);
            const Eigen::VectorXd rmean = S.rowwise().mean();
            const double smean = S.mean();
            Eigen::MatrixXd D = S;
            for (Eigen::Index i = 0; i < k; ++i) {
                for (Eigen::Index j = 0; j < k; ++j) {
                    D(i, j) = S(i, j) - rmean(i) - rmean(j) + smean;
                }
            }
            const double trD = D.trace();
            const double trD2 = (D * D).trace();
            if (trD2 > 1e-18) {
                eps_gg = std::clamp((trD * trD) / ((kd - 1.0) * trD2), 1.0 / (kd - 1.0), 1.0);
            }
        }
        const double p_gg = 1.0 - st::math::f_cdf(f_cond, df_cond * eps_gg, df_err * eps_gg);

        // Friedman test
        std::vector<std::vector<double>> blocks(static_cast<std::size_t>(s),
                                                std::vector<double>(static_cast<std::size_t>(k)));
        for (Eigen::Index i = 0; i < s; ++i) {
            for (Eigen::Index j = 0; j < k; ++j) blocks[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = M(i, j);
        }
        const auto fr = st::math::friedman_test(blocks);

        ProcedureOutput out;
        out.procedure_id = "RM_ONEWAY";
        out.title = "One-Way Repeated Measures ANOVA";

        if (req.output_enabled("anova")) {
            TableOutput t;
            t.key = "anova";
            t.title = "Repeated Measures ANOVA Table";
            t.headers = {"Source", "Sum of Squares", "DF", "Mean Square", "F-Ratio", "P-Value", "GG P-Value"};
            t.rows = {
                {cell_str("Condition (within)"), cell_num(ss_cond), cell_num(df_cond),
                 cell_num(ms_cond), cell_num(f_cond), cell_num(p_cond), cell_num(p_gg)},
                {cell_str("Subjects"), cell_num(ss_sub), cell_num(df_sub),
                 cell_num(ms_sub), cell_blank(), cell_blank(), cell_blank()},
                {cell_str("Error"), cell_num(ss_err), cell_num(df_err),
                 cell_num(ms_err), cell_blank(), cell_blank(), cell_blank()},
                {cell_str("Total"), cell_num(ss_total), cell_num(sd * kd - 1.0),
                 cell_blank(), cell_blank(), cell_blank(), cell_blank()}
            };
            t.footnotes.push_back("Greenhouse-Geisser epsilon = " + fmt_num(eps_gg, 4));
            out.tables.push_back(std::move(t));
        }

        const double conf_pct = get_confidence_pct(req);
        const double alpha = 1.0 - conf_pct / 100.0;
        const double tc = st::math::t_quantile(1.0 - alpha * 0.5, df_err);
        std::vector<double> means, lo, hi;
        if (req.output_enabled("means") || req.output_enabled("means_plot")) {
            TableOutput t;
            t.key = "means";
            t.title = "Condition Means";
            t.headers = {"Condition", "N", "Mean", "SE (pooled)", "Lower Limit", "Upper Limit"};
            const double se = std::sqrt(std::max(ms_err / sd, 0.0));
            for (Eigen::Index j = 0; j < k; ++j) {
                const double m = cond_means(j);
                means.push_back(m);
                lo.push_back(m - tc * se);
                hi.push_back(m + tc * se);
                t.rows.push_back({
                    cell_str(cond_labels[static_cast<std::size_t>(j)]), cell_int(s),
                    cell_num(m), cell_num(se), cell_num(m - tc * se), cell_num(m + tc * se)
                });
            }
            if (req.output_enabled("means")) out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("friedman")) {
            TableOutput t;
            t.key = "friedman";
            t.title = "Friedman Nonparametric Test";
            t.headers = {"Chi-Squared (Q)", "DF", "P-Value"};
            t.rows = {{cell_num(fr.statistic), cell_num(fr.df), cell_num(fr.p_value)}};
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("means_plot")) {
            out.plots.push_back(make_means_interval_plot(
                "means_plot", "Repeated Measures Condition Means", "Condition", "Mean",
                cond_labels, means, lo, hi, grand));
        }

        out.scalars = {
            {"n_subjects", sd}, {"k_conditions", kd},
            {"ss_condition", ss_cond}, {"ss_subjects", ss_sub}, {"ss_error", ss_err},
            {"df_condition", df_cond}, {"df_error", df_err},
            {"f_stat", f_cond}, {"p_value", p_cond},
            {"gg_epsilon", eps_gg}, {"gg_p_value", p_gg},
            {"friedman_q", fr.statistic}, {"friedman_p", fr.p_value}
        };

        out.analysis_summary =
            "One-Way Repeated Measures ANOVA (" + std::to_string(s) + " subjects x " +
            std::to_string(k) + " conditions): F = " + fmt_num(f_cond, 4) +
            " (p = " + fmt_pval(p_cond) + ", GG eps = " + fmt_num(eps_gg, 4) +
            ", GG p = " + fmt_pval(p_gg) + ").";
        return out;
    }
};

// -----------------------------------------------------------------------------
// 8. RM_FACTORIAL — Factorial Repeated Measures ANOVA
// -----------------------------------------------------------------------------
class RmFactorialProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "RM_FACTORIAL",
            "Factorial Repeated Measures ANOVA",
            "Compare/Analysis of Variance/Factorial Repeated Measures ANOVA",
            "Compare",
            "Mixed / factorial repeated measures ANOVA decomposing between-subject and "
            "within-subject factors and their interactions using proper error strata.",
            "Factorial Repeated Measures ANOVA.md",
            {"repeated measures", "factorial", "mixed anova", "within", "between"},
            {"REPEATED_MEASURES_FACTORIAL"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Dependent Variable", InputKind::NumericColumn, true, "Response column in long format"},
            {"Subject", "Subject", InputKind::AnyColumn, true, "Subject identifier column"},
            {"WithinFactor", "Within-Subject Factor", InputKind::AnyColumn, true, "Within-subject factor column"},
            {"BetweenFactor", "Between-Subject Factor", InputKind::AnyColumn, false, "Optional between-subject factor column"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"anova", "Factorial Repeated Measures ANOVA Table", OutputKind::Table, true, {}},
            {"cell_means", "Cell Means", OutputKind::Table, true, {}},
            {"interaction_plot", "Interaction Means Plot", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        const auto* ycol = databook.resolve_column(req.input_str("Y", req.input_str("Data")));
        const auto* scol = databook.resolve_column(req.input_str("Subject"));
        const auto* wcol = databook.resolve_column(req.input_str("WithinFactor"));
        const std::string bname = req.input_str("BetweenFactor");
        const auto* bcol = bname.empty() ? nullptr : databook.resolve_column(bname);
        if (!ycol || !scol || !wcol) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "RM_FACTORIAL requires Y, Subject, and WithinFactor");
        }

        // Group observations by (between, subject, within)
        std::vector<double> y_vec;
        std::vector<std::string> subj, wval, bval;
        std::set<std::string> wset, bset, sset;
        std::size_t max_rows = std::min({ycol->size(), scol->size(), wcol->size()});
        if (bcol) max_rows = std::min(max_rows, bcol->size());

        for (std::size_t i = 0; i < max_rows; ++i) {
            if (req.is_row_excluded(i)) continue;
            const double yv = ycol->as_double(i);
            if (!st::core::is_finite_data(yv) || scol->is_missing(i) || wcol->is_missing(i)) continue;
            if (bcol && bcol->is_missing(i)) continue;
            const std::string sk = format_factor_value(*scol, i);
            const std::string wk = format_factor_value(*wcol, i);
            const std::string bk = bcol ? format_factor_value(*bcol, i) : "__ALL__";
            y_vec.push_back(yv);
            subj.push_back(sk);
            wval.push_back(wk);
            bval.push_back(bk);
            sset.insert(sk);
            wset.insert(wk);
            bset.insert(bk);
        }
        const std::size_t n = y_vec.size();
        if (n < 4 || sset.size() < 2 || wset.size() < 2) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "Insufficient observations for RM_FACTORIAL");
        }

        double grand = 0.0;
        for (double v : y_vec) grand += v;
        grand /= static_cast<double>(n);

        // Compute cell sums and counts
        std::map<std::string, std::pair<double, std::size_t>> agg_b, agg_w, agg_s, agg_bw;
        for (std::size_t i = 0; i < n; ++i) {
            agg_b[bval[i]].first += y_vec[i];
            agg_b[bval[i]].second += 1;
            agg_w[wval[i]].first += y_vec[i];
            agg_w[wval[i]].second += 1;
            agg_s[subj[i]].first += y_vec[i];
            agg_s[subj[i]].second += 1;
            const std::string bw = bval[i] + "\x1f" + wval[i];
            agg_bw[bw].first += y_vec[i];
            agg_bw[bw].second += 1;
        }

        auto ss_of = [&](const std::map<std::string, std::pair<double, std::size_t>>& m) {
            double ss = 0.0;
            for (const auto& [kstr, p] : m) {
                (void)kstr;
                const double mn = p.first / static_cast<double>(p.second);
                ss += static_cast<double>(p.second) * (mn - grand) * (mn - grand);
            }
            return ss;
        };

        double ss_total = 0.0;
        for (double v : y_vec) ss_total += (v - grand) * (v - grand);

        const double ss_b = (bcol && bset.size() > 1) ? ss_of(agg_b) : 0.0;
        const double ss_s_tot = ss_of(agg_s);
        const double ss_s_within_b = std::max(0.0, ss_s_tot - ss_b);

        const double ss_w = ss_of(agg_w);
        const double ss_bw = (bcol && bset.size() > 1)
            ? std::max(0.0, ss_of(agg_bw) - ss_b - ss_w)
            : 0.0;
        const double ss_err_w = std::max(0.0, ss_total - ss_s_tot - ss_w - ss_bw);

        const double nb = static_cast<double>(bset.size());
        const double ns = static_cast<double>(sset.size());
        const double nw = static_cast<double>(wset.size());

        const double df_b = (bcol && bset.size() > 1) ? (nb - 1.0) : 0.0;
        const double df_s_err = ns - nb;
        const double df_w = nw - 1.0;
        const double df_bw = df_b * df_w;
        const double df_err_w = std::max(1.0, (ns - nb) * (nw - 1.0));

        const double ms_b = (df_b > 0.0) ? ss_b / df_b : 0.0;
        const double ms_s_err = (df_s_err > 0.0) ? ss_s_within_b / df_s_err : 0.0;
        const double ms_w = ss_w / df_w;
        const double ms_bw = (df_bw > 0.0) ? ss_bw / df_bw : 0.0;
        const double ms_err_w = ss_err_w / df_err_w;

        const double f_b = (df_b > 0.0 && ms_s_err > 1e-18) ? ms_b / ms_s_err : 0.0;
        const double p_b = (df_b > 0.0 && df_s_err > 0.0) ? 1.0 - st::math::f_cdf(f_b, df_b, df_s_err) : 1.0;
        const double f_w = (ms_err_w > 1e-18) ? ms_w / ms_err_w : 0.0;
        const double p_w = 1.0 - st::math::f_cdf(f_w, df_w, df_err_w);
        const double f_bw = (df_bw > 0.0 && ms_err_w > 1e-18) ? ms_bw / ms_err_w : 0.0;
        const double p_bw = (df_bw > 0.0) ? 1.0 - st::math::f_cdf(f_bw, df_bw, df_err_w) : 1.0;

        ProcedureOutput out;
        out.procedure_id = "RM_FACTORIAL";
        out.title = "Factorial Repeated Measures ANOVA: " + ycol->name;

        if (req.output_enabled("anova")) {
            TableOutput t;
            t.key = "anova";
            t.title = "Mixed / Factorial Repeated Measures ANOVA Table";
            t.headers = {"Stratum / Source", "Sum of Squares", "DF", "Mean Square", "F-Ratio", "P-Value"};
            if (bcol && bset.size() > 1) {
                t.rows.push_back({cell_str("Between: " + bcol->name), cell_num(ss_b), cell_num(df_b),
                                  cell_num(ms_b), cell_num(f_b), cell_num(p_b)});
            }
            t.rows.push_back({cell_str("Error (Subject" + std::string(bcol ? " within " + bcol->name : "") + ")"),
                              cell_num(ss_s_within_b), cell_num(df_s_err), cell_num(ms_s_err), cell_blank(), cell_blank()});
            t.rows.push_back({cell_str("Within: " + wcol->name), cell_num(ss_w), cell_num(df_w),
                              cell_num(ms_w), cell_num(f_w), cell_num(p_w)});
            if (bcol && bset.size() > 1) {
                t.rows.push_back({cell_str(bcol->name + " x " + wcol->name), cell_num(ss_bw), cell_num(df_bw),
                                  cell_num(ms_bw), cell_num(f_bw), cell_num(p_bw)});
            }
            t.rows.push_back({cell_str("Error (Within)"), cell_num(ss_err_w), cell_num(df_err_w),
                              cell_num(ms_err_w), cell_blank(), cell_blank()});
            t.rows.push_back({cell_str("Total"), cell_num(ss_total), cell_num(static_cast<double>(n - 1)),
                              cell_blank(), cell_blank(), cell_blank()});
            out.tables.push_back(std::move(t));
        }

        std::vector<std::string> b_levels(bset.begin(), bset.end());
        std::vector<std::string> w_levels(wset.begin(), wset.end());

        if (req.output_enabled("cell_means")) {
            TableOutput t;
            t.key = "cell_means";
            t.title = "Cell Means";
            t.headers = {bcol ? bcol->name : "Group", wcol->name, "Count", "Mean"};
            for (const auto& bl : b_levels) {
                for (const auto& wl : w_levels) {
                    const std::string key = bl + "\x1f" + wl;
                    auto it = agg_bw.find(key);
                    if (it == agg_bw.end()) continue;
                    t.rows.push_back({
                        cell_str(bcol ? bl : "All"), cell_str(wl),
                        cell_int(static_cast<int64_t>(it->second.second)),
                        cell_num(it->second.first / static_cast<double>(it->second.second))
                    });
                }
            }
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("interaction_plot")) {
            PlotSpec ip;
            ip.key = "interaction_plot";
            ip.title = "Repeated Measures Means Profile";
            ip.kind = PlotKind::Line;
            ip.x_label = wcol->name;
            ip.y_label = ycol->name;
            const std::vector<std::string> palette = {"#2563EB", "#DC2626", "#16A34A", "#9333EA", "#EA580C"};
            for (std::size_t bi = 0; bi < b_levels.size(); ++bi) {
                PlotSeries s;
                s.name = bcol ? b_levels[bi] : "Mean";
                s.kind = PlotKind::Line;
                s.show_line = true;
                s.show_markers = true;
                s.color = palette[bi % palette.size()];
                for (std::size_t wi = 0; wi < w_levels.size(); ++wi) {
                    const std::string key = b_levels[bi] + "\x1f" + w_levels[wi];
                    auto it = agg_bw.find(key);
                    if (it == agg_bw.end()) continue;
                    s.x.push_back(static_cast<double>(wi + 1));
                    s.y.push_back(it->second.first / static_cast<double>(it->second.second));
                    s.labels.push_back(w_levels[wi]);
                }
                ip.series.push_back(std::move(s));
            }
            out.plots.push_back(std::move(ip));
        }

        out.scalars = {
            {"n", static_cast<double>(n)}, {"n_subjects", ns},
            {"f_between", f_b}, {"p_between", p_b},
            {"f_within", f_w}, {"p_within", p_w},
            {"f_interaction", f_bw}, {"p_interaction", p_bw}
        };

        out.analysis_summary =
            "Factorial Repeated Measures ANOVA: Within F = " + fmt_num(f_w, 4) +
            " (p = " + fmt_pval(p_w) + ")" +
            (bcol ? ", Interaction F = " + fmt_num(f_bw, 4) + " (p = " + fmt_pval(p_bw) + ")" : "") + ".";
        return out;
    }
};

// -----------------------------------------------------------------------------
// 9. GLM — General Linear Models
// -----------------------------------------------------------------------------
class GlmProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "GLM",
            "General Linear Models",
            "Compare/Analysis of Variance/General Linear Models",
            "Compare",
            "Fits a general linear model combining continuous covariates and categorical factors "
            "via Eigen OLS/SVD, producing Type III & Type I ANOVA, parameter estimates, adjusted means, and residuals.",
            "General Linear Models.md",
            {"glm", "ancova", "covariate", "factor", "ols", "type iii"},
            {"GENERAL_LINEAR_MODEL", "ANCOVA"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Dependent Variable", InputKind::NumericColumn, true, "Numeric response column"},
            {"Factors", "Categorical Factors", InputKind::AnyColumnList, false, "Comma-separated factor column names"},
            {"Covariates", "Quantitative Factors", InputKind::NumericColumnList, false, "Comma-separated continuous covariate column names"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"MaxOrder", "Factor Interaction Order", OptionKind::Int, 1, 1, 2, true, {},
             "1 = main effects, 2 = include 2-way factor interactions"},
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.99, true, {},
             "Confidence level for coefficients and LS means"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"anova", "ANOVA Table", OutputKind::Table, true, {}},
            {"coefficients", "Model Coefficients", OutputKind::Table, true, {}},
            {"ls_means", "Adjusted (Least Squares) Means", OutputKind::Table, true, {}},
            {"resid_vs_fitted", "Residuals vs Fitted", OutputKind::Plot, true, {}}
        };
    }

    std::vector<SaveItemSpec> save_items() const override {
        return {
            {"fitted", "Fitted Values", "FIT", "Predicted response"},
            {"residuals", "Residuals", "RESID", "Observed minus fitted"}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        const auto* ycol = databook.resolve_column(req.input_str("Y", req.input_str("Data")));
        const auto fnames = req.input_list("Factors");
        const auto cnames = req.input_list("Covariates");
        if (!ycol || (fnames.empty() && cnames.empty())) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "GLM requires Y and at least one Factor or Covariate");
        }

        std::vector<const st::model::Column*> fcols, ccols;
        std::size_t max_rows = ycol->size();
        for (const auto& fn : fnames) {
            const auto* fc = databook.resolve_column(fn);
            if (!fc) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Factor not found: " + fn);
            fcols.push_back(fc);
            max_rows = std::min(max_rows, fc->size());
        }
        for (const auto& cn : cnames) {
            const auto* cc = databook.resolve_column(cn);
            if (!cc) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Covariate not found: " + cn);
            ccols.push_back(cc);
            max_rows = std::min(max_rows, cc->size());
        }

        std::vector<double> y_vec;
        std::vector<std::size_t> valid_rows;
        std::vector<std::vector<double>> cov_data(ccols.size());
        for (std::size_t i = 0; i < max_rows; ++i) {
            if (req.is_row_excluded(i)) continue;
            const double yv = ycol->as_double(i);
            if (!st::core::is_finite_data(yv)) continue;
            bool ok = true;
            for (const auto* fc : fcols) if (fc->is_missing(i)) { ok = false; break; }
            for (const auto* cc : ccols) if (!st::core::is_finite_data(cc->as_double(i))) { ok = false; break; }
            if (!ok) continue;
            y_vec.push_back(yv);
            valid_rows.push_back(i);
            for (std::size_t c = 0; c < ccols.size(); ++c) cov_data[c].push_back(ccols[c]->as_double(i));
        }

        auto fres = extract_factors(databook, fnames, valid_rows);
        if (!fres) return fres.error();
        const int max_order = req.option_int("MaxOrder", 1);
        const double conf_pct = get_confidence_pct(req);
        auto design = build_linear_design(y_vec, valid_rows, *fres, cnames, cov_data, max_order >= 2);
        if (static_cast<int>(design.X.rows()) <= static_cast<int>(design.X.cols())) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "Not enough observations for GLM parameters");
        }
        const auto fit = compute_anova_table(design);

        ProcedureOutput out;
        out.procedure_id = "GLM";
        out.title = "General Linear Model: " + ycol->name;

        if (req.output_enabled("anova")) {
            TableOutput t;
            t.key = "anova";
            t.title = "Analysis of Variance (Type III & Type I)";
            t.headers = {"Source", "Type III SS", "Type I SS", "DF", "Mean Square", "F-Ratio", "P-Value"};
            for (const auto& r : fit.rows) {
                t.rows.push_back({
                    cell_str(r.label), cell_num(r.ss_type3), cell_num(r.ss_type1),
                    cell_int(r.df), cell_num(r.ms), cell_num(r.f_stat), cell_num(r.p_value)
                });
            }
            t.rows.push_back({cell_str("Residual"), cell_num(fit.sse), cell_num(fit.sse),
                              cell_int(fit.df_error), cell_num(fit.mse), cell_blank(), cell_blank()});
            t.rows.push_back({cell_str("Total (Corr.)"), cell_num(fit.sst), cell_num(fit.sst),
                              cell_int(fit.df_total), cell_blank(), cell_blank(), cell_blank()});
            t.footnotes.push_back("R^2 = " + fmt_num(fit.ols.r_squared * 100.0, 4) +
                                  "%, Adj R^2 = " + fmt_num(fit.ols.adj_r_squared * 100.0, 4) +
                                  "%, Overall F = " + fmt_num(fit.ols.f_stat, 4) +
                                  " (p = " + fmt_pval(fit.ols.f_pvalue) + ")");
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("coefficients")) {
            TableOutput t;
            t.key = "coefficients";
            t.title = "Parameter Estimates";
            t.headers = {"Parameter", "Estimate", "Std. Error", "T-Statistic", "P-Value"};
            for (Eigen::Index j = 0; j < fit.ols.beta.size(); ++j) {
                t.rows.push_back({
                    cell_str(design.param_names[static_cast<std::size_t>(j)]),
                    cell_num(fit.ols.beta(j)), cell_num(fit.ols.std_error(j)),
                    cell_num(fit.ols.t_stat(j)), cell_num(fit.ols.p_value(j))
                });
            }
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("ls_means") && !design.factors.empty()) {
            out.tables.push_back(compute_ls_means_table(design, fit, conf_pct));
        }

        if (req.output_enabled("resid_vs_fitted")) {
            PlotSpec rp;
            rp.key = "resid_vs_fitted";
            rp.title = "Residuals vs Fitted";
            rp.kind = PlotKind::Scatter;
            rp.x_label = "Fitted";
            rp.y_label = "Residual";
            PlotSeries pts;
            pts.name = "Residuals";
            pts.kind = PlotKind::Scatter;
            pts.color = "#2563EB";
            pts.row_indices = valid_rows;
            pts.x.assign(fit.ols.fitted.data(), fit.ols.fitted.data() + fit.ols.fitted.size());
            pts.y.assign(fit.ols.residuals.data(), fit.ols.residuals.data() + fit.ols.residuals.size());
            rp.series.push_back(std::move(pts));
            rp.ref_lines.push_back({true, 0.0, "Zero", "#64748B", "dash"});
            out.plots.push_back(std::move(rp));
        }

        std::vector<double> vf(fit.ols.fitted.data(), fit.ols.fitted.data() + fit.ols.fitted.size());
        std::vector<double> vr(fit.ols.residuals.data(), fit.ols.residuals.data() + fit.ols.residuals.size());
        out.saveable_columns.push_back({"fitted", st::model::Column::make_numeric("FIT", vf)});
        out.saveable_columns.push_back({"residuals", st::model::Column::make_numeric("RESID", vr)});

        out.scalars = {
            {"n", static_cast<double>(y_vec.size())},
            {"r_squared", fit.ols.r_squared},
            {"adj_r_squared", fit.ols.adj_r_squared},
            {"f_stat", fit.ols.f_stat},
            {"p_value", fit.ols.f_pvalue},
            {"mse", fit.mse}, {"sse", fit.sse},
            {"df_error", static_cast<double>(fit.df_error)}
        };

        out.analysis_summary =
            "GLM (" + ycol->name + ", N=" + std::to_string(y_vec.size()) + "): R^2 = " +
            fmt_num(fit.ols.r_squared * 100.0, 4) + "%, F = " + fmt_num(fit.ols.f_stat, 4) +
            " (p = " + fmt_pval(fit.ols.f_pvalue) + ").";
        return out;
    }
};

}  // namespace

void register_compare_anova(ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<MultifactorAnovaProcedure>());
    registry.register_procedure(std::make_shared<VarCompsProcedure>());
    registry.register_procedure(std::make_shared<RmOneWayProcedure>());
    registry.register_procedure(std::make_shared<RmFactorialProcedure>());
    registry.register_procedure(std::make_shared<GlmProcedure>());
}

}  // namespace st::proc::detail
