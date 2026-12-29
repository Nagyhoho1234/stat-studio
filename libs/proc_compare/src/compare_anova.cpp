// =============================================================================
//  compare_anova.cpp — ANOVA, VARCOMPS, RM_ONEWAY, RM_FACTORIAL
// =============================================================================

#include "compare_linear_model.hpp"

#include <algorithm>
#include <cctype>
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
            {"Factors", "Factors", InputKind::AnyColumnList, true, "Comma-separated factor column names"},
            {"Covariates", "Covariates", InputKind::NumericColumnList, false, "Optional quantitative covariates"}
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
        return run_linear_model(databook, req, job, {"ANOVA", "Multifactor ANOVA", 2, false});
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

        double grand_mean = 0.0;
        for (double v : y) grand_mean += v;
        grand_mean /= static_cast<double>(n);
        double ss_total = 0.0;
        for (double v : y) ss_total += (v - grand_mean) * (v - grand_mean);

        // Group index of every observation at each stage; a group at stage s is a distinct path f0 | f1 | ... | fs.
        std::vector<std::vector<std::size_t>> gid(L, std::vector<std::size_t>(n, 0));
        std::vector<std::vector<double>> cnt(L), sum(L);
        for (std::size_t s = 0; s < L; ++s) {
            std::map<std::pair<std::size_t, std::string>, std::size_t> ids;
            for (std::size_t i = 0; i < n; ++i) {
                const std::size_t parent = (s > 0) ? gid[s - 1][i] : 0;
                const auto [it, added] = ids.emplace(std::make_pair(parent, fkeys[s][i]), cnt[s].size());
                if (added) {
                    cnt[s].push_back(0.0);
                    sum[s].push_back(0.0);
                }
                gid[s][i] = it->second;
                cnt[s][it->second] += 1.0;
                sum[s][it->second] += y[i];
            }
        }

        std::vector<double> ss_inc(L, 0.0), df_inc(L, 0.0), ms_inc(L, kNaN);
        double prev_ss = 0.0;
        double prev_g = 1.0;
        for (std::size_t s = 0; s < L; ++s) {
            double ss = 0.0;
            for (std::size_t g = 0; g < cnt[s].size(); ++g) {
                const double dev = sum[s][g] / cnt[s][g] - grand_mean;
                ss += cnt[s][g] * dev * dev;
            }
            ss_inc[s] = std::max(0.0, ss - prev_ss);
            df_inc[s] = static_cast<double>(cnt[s].size()) - prev_g;
            if (df_inc[s] > 0.0) ms_inc[s] = ss_inc[s] / df_inc[s];
            prev_ss = ss;
            prev_g = static_cast<double>(cnt[s].size());
        }
        const double ss_err = std::max(0.0, ss_total - prev_ss);
        const double df_err = static_cast<double>(n) - prev_g;
        const double ms_err = (df_err > 0.0) ? ss_err / df_err : 0.0;
        const bool has_error = df_err > 0.0;

        // Exact expected mean squares for any nested design:
        //   E(MS_s) = sigma^2_e + sum_{q >= s} k(s,q) sigma^2_q,   k(s,q) = [A(s,q) - A(s-1,q)] / df_s
        //   A(s,q)  = sum over stage-q groups j of n_j^2 / n(stage-s group containing j);  A(-1,q) = sum n_j^2 / N
        std::vector<std::vector<double>> A(L + 1, std::vector<double>(L, 0.0));
        for (std::size_t q = 0; q < L; ++q) {
            for (std::size_t i = 0; i < n; ++i) {
                const double nj = cnt[q][gid[q][i]];  // each observation contributes n_j / n_ancestor
                A[0][q] += nj / static_cast<double>(n);
                for (std::size_t s = 0; s <= q; ++s) A[s + 1][q] += nj / cnt[s][gid[s][i]];
            }
        }
        std::vector<double> raw_comp(L + 1, kNaN), var_comp(L + 1, 0.0);
        raw_comp[L] = ms_err;
        var_comp[L] = ms_err;
        std::string negative, confounded;
        for (std::size_t s = L; s-- > 0;) {
            const std::string& name = fcols[s]->name;
            if (!(df_inc[s] > 0.0)) {
                confounded += (confounded.empty() ? "" : ", ") + name;
                continue;
            }
            double rest = ms_err;
            for (std::size_t q = s + 1; q < L; ++q) {
                if (!std::isnan(raw_comp[q])) rest += (A[s + 1][q] - A[s][q]) / df_inc[s] * raw_comp[q];
            }
            raw_comp[s] = (ms_inc[s] - rest) / ((A[s + 1][s] - A[s][s]) / df_inc[s]);
            var_comp[s] = std::max(0.0, raw_comp[s]);
            if (raw_comp[s] < 0.0) negative += (negative.empty() ? "" : ", ") + name;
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
            if (has_error) t.rows.push_back({cell_str("Error"), cell_num(ss_err), cell_num(df_err), cell_num(ms_err)});
            t.rows.push_back({cell_str("Total (Corr.)"), cell_num(ss_total), cell_num(static_cast<double>(n - 1)), cell_blank()});
            out.tables.push_back(std::move(t));
        }

        std::vector<std::string> vc_labels;
        std::vector<double> vc_pcts;
        TableOutput comp;
        comp.key = "components";
        comp.title = "Variance Component Estimates (ANOVA / Method of Moments)";
        comp.headers = {"Component", "Variance Est.", "Std. Dev.", "% of Total", "Cumulative %"};
        double cum = 0.0;
        for (std::size_t s = 0; s < (has_error ? L + 1 : L); ++s) {
            const std::string lbl = (s < L) ? fcols[s]->name : "Error";
            const bool known = !std::isnan(raw_comp[s]);
            const double pct = (known && total_var > 0.0) ? 100.0 * var_comp[s] / total_var : kNaN;
            if (!std::isnan(pct)) cum += pct;
            const double v = known ? var_comp[s] : kNaN;
            comp.rows.push_back({cell_str(lbl), cell_num(v), cell_num(std::sqrt(v)), cell_num(pct),
                                 cell_num(std::isnan(pct) ? kNaN : cum)});
            out.scalars["var_" + lbl] = v;
            out.scalars["pct_" + lbl] = pct;
            if (!std::isnan(pct)) {
                vc_labels.push_back(lbl);
                vc_pcts.push_back(pct);
            }
        }
        comp.rows.push_back({cell_str("Total"), cell_num(total_var), cell_num(std::sqrt(total_var)),
                             cell_num(total_var > 0.0 ? 100.0 : kNaN), cell_num(total_var > 0.0 ? 100.0 : kNaN)});
        if (!negative.empty()) {
            comp.footnotes.push_back("Negative estimate shown as 0: " + negative + ".");
        }
        if (!confounded.empty()) {
            const std::string msg = "Cannot be separated from the level above it, which has a single group at this stage: " +
                                    confounded + ".";
            comp.footnotes.push_back(msg);
            out.warnings.push_back(msg);
        }
        if (!has_error) {
            comp.footnotes.push_back("There is one observation per innermost group, so its component includes the error.");
        }
        if (req.output_enabled("components")) out.tables.push_back(std::move(comp));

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

        const double residual_var = has_error ? var_comp[L] : var_comp[L - 1];
        const double icc = (total_var > 0.0) ? (total_var - residual_var) / total_var : kNaN;
        out.scalars["total_variance"] = total_var;
        out.scalars["var_error"] = residual_var;
        out.scalars["var_group"] = std::isnan(raw_comp[0]) ? kNaN : var_comp[0];
        out.scalars["icc"] = icc;
        out.scalars["ms_error"] = ms_err;
        out.scalars["n"] = static_cast<double>(n);

        out.analysis_summary =
            "Variance Components (" + ycol->name + "): Total Var = " + fmt_num(total_var, 5) +
            ", Error Var = " + fmt_num(residual_var, 5) + ", ICC = " + fmt_num(icc, 4) + ".";
        return out;
    }
};

// Sphericity of k repeated measures, from their covariance matrix S on nu degrees of freedom.
struct Sphericity {
    double gg{1.0};           // Greenhouse-Geisser epsilon
    double hf{1.0};           // Huynh-Feldt epsilon
    double lower_bound{1.0};  // 1 / (k - 1)
    double w{kNaN};           // Mauchly's W
    double chi2{kNaN};
    double df{kNaN};
    double p{kNaN};
};

Sphericity sphericity(const Eigen::MatrixXd& S, double nu) {
    Sphericity out;
    const Eigen::Index k = S.rows();
    const double d = static_cast<double>(k) - 1.0;
    out.lower_bound = 1.0 / d;
    if (k < 3) return out;
    const Eigen::VectorXd rmean = S.rowwise().mean();
    Eigen::MatrixXd D = S;
    for (Eigen::Index i = 0; i < k; ++i) {
        for (Eigen::Index j = 0; j < k; ++j) D(i, j) = S(i, j) - rmean(i) - rmean(j) + S.mean();
    }
    const double tr = D.trace();
    const double tr2 = D.squaredNorm();
    if (!(tr > 0.0) || !(tr2 > 0.0)) return out;
    out.gg = std::clamp(tr * tr / (d * tr2), out.lower_bound, 1.0);
    const double den = d * (nu - d * out.gg);
    out.hf = (den > 0.0) ? std::clamp(((nu + 1.0) * d * out.gg - 2.0) / den, out.gg, 1.0) : 1.0;
    if (nu >= d) {
        // D has one zero eigenvalue (the mean direction); the others are those of the orthonormal contrasts.
        const Eigen::VectorXd ev = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(D).eigenvalues();
        double log_w = -d * std::log(tr / d);
        for (Eigen::Index i = 1; i < k; ++i) log_w += std::log(std::max(ev(i), 0.0));
        out.w = std::exp(std::min(log_w, 0.0));
        out.df = d * (d + 1.0) / 2.0 - 1.0;
        const double c = nu - (2.0 * d * d + d + 2.0) / (6.0 * d);
        if (c > 0.0) {
            out.chi2 = -c * std::min(log_w, 0.0);
            out.p = chi2_upper(out.chi2, out.df);
        }
    }
    return out;
}

TableOutput sphericity_table(const Sphericity& sp, const std::vector<std::pair<std::string, FTest>>& tests,
                             const std::vector<double>& dfs, double df_error) {
    TableOutput t;
    t.key = "sphericity";
    t.title = "Sphericity Test and Adjusted F-Tests";
    t.headers = {"Source", "Correction", "Epsilon", "DF", "Error DF", "F-Ratio", "P-Value"};
    const std::vector<std::pair<std::string, double>> eps = {
        {"None", 1.0}, {"Huynh-Feldt", sp.hf}, {"Greenhouse-Geisser", sp.gg}, {"Lower bound", sp.lower_bound}};
    for (std::size_t i = 0; i < tests.size(); ++i) {
        for (const auto& [name, e] : eps) {
            t.rows.push_back({cell_str(tests[i].first), cell_str(name), cell_num(e), cell_num(dfs[i] * e),
                              cell_num(df_error * e), cell_num(tests[i].second.f),
                              cell_num(f_upper(tests[i].second.f, dfs[i] * e, df_error * e))});
        }
    }
    t.footnotes.push_back(std::isnan(sp.p)
        ? "Mauchly's sphericity test needs at least 3 conditions and enough subjects."
        : "Mauchly's W = " + fmt_num(sp.w) + ", chi-squared = " + fmt_num(sp.chi2) + " with " + fmt_num(sp.df) +
              " df, p = " + fmt_num(sp.p));
    return t;
}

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
            {"sphericity", "Sphericity Test and Adjustments", OutputKind::Table, true, {}},
            {"multivariate", "Multivariate Tests", OutputKind::Table, true, {}},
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
        std::size_t incomplete = 0;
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
                for (const auto* col : cols) {
                    const double v = col->as_double(r);
                    if (st::core::is_finite_data(v)) vals.push_back(v);
                }
                if (vals.empty()) continue;
                if (vals.size() == cols.size()) rows.push_back(std::move(vals));
                else ++incomplete;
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
            std::vector<std::string> conds;
            const std::size_t n = std::min({ycol->size(), scol->size(), ccol->size()});
            for (std::size_t i = 0; i < n; ++i) {
                if (req.is_row_excluded(i)) continue;
                const double v = ycol->as_double(i);
                if (!st::core::is_finite_data(v) || scol->is_missing(i) || ccol->is_missing(i)) continue;
                const std::string sub = format_factor_value(*scol, i);
                const std::string cnd = format_factor_value(*ccol, i);
                if (!grid[sub].emplace(cnd, v).second) {
                    return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                                "Subject '" + sub + "' has more than one value for condition '" + cnd +
                                                "'. Each subject needs exactly one value per condition.");
                }
                if (std::find(conds.begin(), conds.end(), cnd) == conds.end()) conds.push_back(cnd);
            }
            std::sort(conds.begin(), conds.end());
            cond_labels = sorted_levels(conds);
            std::vector<std::vector<double>> complete;
            for (const auto& [sub, m] : grid) {
                (void)sub;
                if (m.size() == cond_labels.size()) {
                    std::vector<double> row;
                    for (const auto& cl : cond_labels) row.push_back(m.at(cl));
                    complete.push_back(std::move(row));
                } else {
                    ++incomplete;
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
        const double ms_err = ss_err / df_err;
        const FTest cond = f_test(ss_cond, df_cond, ss_err, df_err, ss_noise(sd * kd, M.cwiseAbs().maxCoeff()));
        const double f_cond = cond.f;
        const double p_cond = cond.p;
        const Eigen::MatrixXd S = st::math::covariance_matrix(M);
        const Sphericity sph = sphericity(S, sd - 1.0);
        const double eps_gg = sph.gg;
        const double p_gg = f_upper(f_cond, df_cond * eps_gg, df_err * eps_gg);

        // Multivariate test that all condition means are equal: Hotelling's T^2 on successive differences
        double wilks = kNaN, f_mv = kNaN, p_mv = kNaN;
        const double df_mv = sd - df_cond;
        if (df_mv > 0.0) {
            const Eigen::MatrixXd diffs = M.rightCols(k - 1) - M.leftCols(k - 1);
            const Eigen::VectorXd dm = diffs.colwise().mean().transpose();
            const Eigen::FullPivLU<Eigen::MatrixXd> lu(st::math::covariance_matrix(diffs));
            if (lu.isInvertible()) {
                const double t2 = sd * dm.dot(lu.solve(dm));
                wilks = 1.0 / (1.0 + t2 / (sd - 1.0));
                f_mv = t2 * df_mv / ((sd - 1.0) * df_cond);
                p_mv = f_upper(f_mv, df_cond, df_mv);
            }
        }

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
        if (incomplete > 0) {
            out.warnings.push_back(std::to_string(incomplete) +
                                   " subject(s) without a value for every condition were left out.");
        }
        if (std::isnan(f_cond)) out.warnings.push_back(not_computable_note());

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

        if (req.output_enabled("sphericity")) {
            out.tables.push_back(sphericity_table(sph, {{"Condition", cond}}, {df_cond}, df_err));
        }

        if (req.output_enabled("multivariate")) {
            TableOutput t;
            t.key = "multivariate";
            t.title = "Multivariate Tests of Equal Condition Means";
            t.headers = {"Test", "Value", "F", "Hypothesis DF", "Error DF", "P-Value"};
            const double root = (1.0 - wilks) / wilks;
            const std::vector<std::pair<std::string, double>> stats = {
                {"Wilks' lambda", wilks}, {"Pillai trace", 1.0 - wilks},
                {"Hotelling-Lawley trace", root}, {"Roy's largest root", root}};
            for (const auto& [name, v] : stats) {
                t.rows.push_back({cell_str(name), cell_num(v), cell_num(f_mv), cell_num(df_cond),
                                  cell_num(df_mv > 0.0 ? df_mv : kNaN), cell_num(p_mv)});
            }
            if (std::isnan(f_mv)) t.footnotes.push_back("Needs more subjects than conditions and a non-singular covariance matrix.");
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
            {"hf_epsilon", sph.hf}, {"hf_p_value", f_upper(f_cond, df_cond * sph.hf, df_err * sph.hf)},
            {"mauchly_w", sph.w}, {"mauchly_chi2", sph.chi2}, {"mauchly_p", sph.p},
            {"wilks_lambda", wilks}, {"multivariate_f", f_mv}, {"multivariate_p", p_mv},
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
            {"sphericity", "Sphericity Test and Adjustments", OutputKind::Table, true, {}},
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
        if (!bname.empty() && !bcol) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Column not found: " + bname);
        }

        // A subject is identified by (between group, subject ID): IDs may restart at 1 in every group.
        using Key = std::pair<std::string, std::string>;
        std::map<Key, std::map<std::string, double>> grid;
        std::vector<std::string> w_levels, b_levels;
        std::size_t max_rows = std::min({ycol->size(), scol->size(), wcol->size()});
        if (bcol) max_rows = std::min(max_rows, bcol->size());
        for (std::size_t i = 0; i < max_rows; ++i) {
            if (req.is_row_excluded(i)) continue;
            const double yv = ycol->as_double(i);
            if (!st::core::is_finite_data(yv) || scol->is_missing(i) || wcol->is_missing(i)) continue;
            if (bcol && bcol->is_missing(i)) continue;
            const std::string sk = format_factor_value(*scol, i);
            const std::string wk = format_factor_value(*wcol, i);
            const std::string bk = bcol ? format_factor_value(*bcol, i) : "All";
            if (!grid[{bk, sk}].emplace(wk, yv).second) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                            "Subject '" + sk + "'" + (bcol ? " in group '" + bk + "'" : "") +
                                            " has more than one value for '" + wk +
                                            "'. Each subject needs exactly one value per within-subject level.");
            }
            if (std::find(w_levels.begin(), w_levels.end(), wk) == w_levels.end()) w_levels.push_back(wk);
        }
        std::sort(w_levels.begin(), w_levels.end());
        w_levels = sorted_levels(w_levels);

        // Complete subjects only: rows of Y are subjects, columns are within-subject levels.
        const std::size_t nw_u = w_levels.size();
        std::vector<std::string> subj_group;
        std::vector<std::vector<double>> rows;
        std::size_t incomplete = 0;
        for (const auto& [key, cells] : grid) {
            if (cells.size() != nw_u) {
                ++incomplete;
                continue;
            }
            std::vector<double> v;
            for (const auto& wl : w_levels) v.push_back(cells.at(wl));
            rows.push_back(std::move(v));
            subj_group.push_back(key.first);
            if (std::find(b_levels.begin(), b_levels.end(), key.first) == b_levels.end()) b_levels.push_back(key.first);
        }
        b_levels = sorted_levels(b_levels);
        const std::size_t ns_u = rows.size();
        const std::size_t nb_u = b_levels.size();
        if (nw_u < 2 || ns_u <= nb_u) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "RM_FACTORIAL needs at least 2 within-subject levels and more complete subjects (" +
                                        std::to_string(ns_u) + ") than between-subject groups (" + std::to_string(nb_u) + ")");
        }

        const Eigen::Index N = static_cast<Eigen::Index>(ns_u);
        const Eigen::Index W = static_cast<Eigen::Index>(nw_u);
        const Eigen::Index B = static_cast<Eigen::Index>(nb_u);
        Eigen::MatrixXd Y(N, W);
        std::vector<Eigen::Index> gidx(ns_u);
        Eigen::MatrixXd cell = Eigen::MatrixXd::Zero(B, W);
        Eigen::VectorXd gn = Eigen::VectorXd::Zero(B);
        for (std::size_t i = 0; i < ns_u; ++i) {
            const Eigen::Index r = static_cast<Eigen::Index>(i);
            gidx[i] = static_cast<Eigen::Index>(
                std::find(b_levels.begin(), b_levels.end(), subj_group[i]) - b_levels.begin());
            for (std::size_t w = 0; w < nw_u; ++w) Y(r, static_cast<Eigen::Index>(w)) = rows[i][w];
            cell.row(gidx[i]) += Y.row(r);
            gn(gidx[i]) += 1.0;
        }
        for (Eigen::Index g = 0; g < B; ++g) cell.row(g) /= gn(g);

        const double nw = static_cast<double>(nw_u);
        const double nb = static_cast<double>(nb_u);
        const double ns = static_cast<double>(ns_u);
        const std::size_t n = ns_u * nw_u;
        const double grand = Y.mean();
        const bool has_b = nb_u > 1;
        const double ss_total = (Y.array() - grand).square().sum();

        // Between-subject stratum
        const Eigen::VectorXd sub_mean = Y.rowwise().mean();
        const Eigen::VectorXd grp_mean = cell.rowwise().mean();
        double ss_b = 0.0, ss_s_within_b = 0.0, ss_err_w = 0.0, ss_bw = 0.0;
        for (Eigen::Index g = 0; g < B; ++g) ss_b += nw * gn(g) * (grp_mean(g) - grand) * (grp_mean(g) - grand);
        Eigen::MatrixXd cov = Eigen::MatrixXd::Zero(W, W);  // pooled within-group covariance of the measures
        for (Eigen::Index i = 0; i < N; ++i) {
            const Eigen::Index g = gidx[static_cast<std::size_t>(i)];
            const double ds = sub_mean(i) - grp_mean(g);
            ss_s_within_b += nw * ds * ds;
            const Eigen::RowVectorXd e = Y.row(i) - cell.row(g);
            ss_err_w += (e.array() - ds).square().sum();
            cov += e.transpose() * e;
        }
        cov /= (ns - nb);

        // Within-subject stratum. The main effect is Type III: groups count equally whatever their size.
        const Eigen::RowVectorXd w_unweighted = cell.colwise().mean();
        const double harmonic = nb * nb / gn.cwiseInverse().sum();
        const double ss_w = harmonic * (w_unweighted.array() - w_unweighted.mean()).square().sum();
        const Eigen::RowVectorXd w_weighted = Y.colwise().mean();
        for (Eigen::Index g = 0; g < B; ++g) {
            ss_bw += gn(g) * ((cell.row(g).array() - grp_mean(g)) - (w_weighted.array() - grand)).square().sum();
        }

        const double df_b = nb - 1.0;
        const double df_s_err = ns - nb;
        const double df_w = nw - 1.0;
        const double df_bw = df_b * df_w;
        const double df_err_w = df_s_err * df_w;
        const double noise = ss_noise(static_cast<double>(n), Y.cwiseAbs().maxCoeff());
        const FTest t_b = f_test(ss_b, df_b, ss_s_within_b, df_s_err, noise);
        const FTest t_w = f_test(ss_w, df_w, ss_err_w, df_err_w, noise);
        const FTest t_bw = f_test(ss_bw, df_bw, ss_err_w, df_err_w, noise);
        const double ms_b = has_b ? ss_b / df_b : kNaN;
        const double ms_s_err = ss_s_within_b / df_s_err;
        const double ms_w = ss_w / df_w;
        const double ms_bw = has_b ? ss_bw / df_bw : kNaN;
        const double ms_err_w = ss_err_w / df_err_w;
        const double f_b = t_b.f, p_b = t_b.p, f_w = t_w.f, p_w = t_w.p, f_bw = t_bw.f, p_bw = t_bw.p;
        const Sphericity sph = sphericity(cov, df_s_err);

        ProcedureOutput out;
        out.procedure_id = "RM_FACTORIAL";
        out.title = "Factorial Repeated Measures ANOVA: " + ycol->name;
        if (incomplete > 0) {
            out.warnings.push_back(std::to_string(incomplete) +
                                   " subject(s) without a value for every within-subject level were left out.");
        }
        if (std::isnan(f_w)) out.warnings.push_back(not_computable_note());

        if (req.output_enabled("anova")) {
            TableOutput t;
            t.key = "anova";
            t.title = "Mixed / Factorial Repeated Measures ANOVA Table";
            t.headers = {"Stratum / Source", "Sum of Squares", "DF", "Mean Square", "F-Ratio", "P-Value"};
            if (has_b) {
                t.rows.push_back({cell_str("Between: " + bcol->name), cell_num(ss_b), cell_num(df_b),
                                  cell_num(ms_b), cell_num(f_b), cell_num(p_b)});
            }
            t.rows.push_back({cell_str("Error (Subject" + std::string(bcol ? " within " + bcol->name : "") + ")"),
                              cell_num(ss_s_within_b), cell_num(df_s_err), cell_num(ms_s_err), cell_blank(), cell_blank()});
            t.rows.push_back({cell_str("Within: " + wcol->name), cell_num(ss_w), cell_num(df_w),
                              cell_num(ms_w), cell_num(f_w), cell_num(p_w)});
            if (has_b) {
                t.rows.push_back({cell_str(bcol->name + " x " + wcol->name), cell_num(ss_bw), cell_num(df_bw),
                                  cell_num(ms_bw), cell_num(f_bw), cell_num(p_bw)});
            }
            t.rows.push_back({cell_str("Error (Within)"), cell_num(ss_err_w), cell_num(df_err_w),
                              cell_num(ms_err_w), cell_blank(), cell_blank()});
            t.rows.push_back({cell_str("Total"), cell_num(ss_total), cell_num(static_cast<double>(n - 1)),
                              cell_blank(), cell_blank(), cell_blank()});
            if (gn.minCoeff() != gn.maxCoeff()) {
                t.footnotes.push_back("Group sizes differ; the within-subject main effect is tested on unweighted group means (Type III).");
            }
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("sphericity")) {
            std::vector<std::pair<std::string, FTest>> tests = {{wcol->name, t_w}};
            std::vector<double> dfs = {df_w};
            if (has_b) {
                tests.push_back({bcol->name + " x " + wcol->name, t_bw});
                dfs.push_back(df_bw);
            }
            out.tables.push_back(sphericity_table(sph, tests, dfs, df_err_w));
        }

        if (req.output_enabled("cell_means")) {
            TableOutput t;
            t.key = "cell_means";
            t.title = "Cell Means";
            t.headers = {bcol ? bcol->name : "Group", wcol->name, "Count", "Mean"};
            for (Eigen::Index g = 0; g < B; ++g) {
                for (Eigen::Index w = 0; w < W; ++w) {
                    t.rows.push_back({
                        cell_str(b_levels[static_cast<std::size_t>(g)]), cell_str(w_levels[static_cast<std::size_t>(w)]),
                        cell_int(static_cast<int64_t>(gn(g))), cell_num(cell(g, w))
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
                    s.x.push_back(static_cast<double>(wi + 1));
                    s.y.push_back(cell(static_cast<Eigen::Index>(bi), static_cast<Eigen::Index>(wi)));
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
            {"f_interaction", f_bw}, {"p_interaction", p_bw},
            {"ss_within", ss_w}, {"ss_interaction", ss_bw}, {"ss_error_within", ss_err_w}, {"df_error_within", df_err_w},
            {"gg_epsilon", sph.gg}, {"hf_epsilon", sph.hf}, {"mauchly_w", sph.w}, {"mauchly_p", sph.p}
        };

        out.analysis_summary =
            "Factorial Repeated Measures ANOVA: Within F = " + fmt_num(f_w, 4) +
            " (p = " + fmt_pval(p_w) + ")" +
            (has_b ? ", Interaction F = " + fmt_num(f_bw, 4) + " (p = " + fmt_pval(p_bw) + ")" : "") + ".";
        return out;
    }
};

}  // namespace

void register_compare_anova(ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<MultifactorAnovaProcedure>());
    registry.register_procedure(std::make_shared<VarCompsProcedure>());
    registry.register_procedure(std::make_shared<RmOneWayProcedure>());
    registry.register_procedure(std::make_shared<RmFactorialProcedure>());
    register_compare_glm(registry);
}

}  // namespace st::proc::detail
