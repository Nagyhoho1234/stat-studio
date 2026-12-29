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
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <utility>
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
    std::vector<size_t>& out_row_indices,
    const std::string& block_name = {},
    std::vector<std::string>* out_blocks = nullptr) {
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

    const st::model::Column* bcol = nullptr;
    if (!block_name.empty()) {
        bcol = databook.resolve_column(block_name);
        if (!bcol) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "Block column not found: " + block_name);
        }
        min_rows = std::min(min_rows, bcol->size());
    }

    out_row_indices.clear();
    for (size_t r = 0; r < min_rows; ++r) {
        if (req.is_row_excluded(r)) continue;
        bool missing = bcol != nullptr && bcol->is_missing(r);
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

    if (out_blocks != nullptr && bcol != nullptr) {
        for (size_t r : out_row_indices) out_blocks->push_back(bcol->as_string(r));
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

// Compute Pure Error SS & df from replicated rows (within the same block, if there are blocks)
void compute_pure_error(const DesignMatrix& dm, const std::vector<std::string>& blocks, const Eigen::VectorXd& y,
                        double& out_ss_pe, int& out_df_pe) {
    out_ss_pe = 0.0;
    out_df_pe = 0;
    const int n = dm.n_runs();
    const int k = dm.n_factors();
    std::map<std::string, std::vector<double>> groups;
    for (int i = 0; i < n; ++i) {
        std::ostringstream key;
        if (!blocks.empty()) key << "B:" << blocks[static_cast<size_t>(i)] << "|";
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
    const std::string& mode = g.goal;
    const double w = g.weight;
    const double eps = 1e-12;
    if (mode == "minimize") {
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

// Full-rank part of a model matrix. Columns are taken in order, so for an alias set the earlier
// (lower-order) term is kept and the later ones are reported as combinations of the kept terms.
struct FitBasis {
    std::vector<int> kept;                                       // column indices of the full matrix
    std::vector<std::pair<std::string, std::string>> aliased;    // dropped term, "= combination"
    Eigen::MatrixXd X;                                           // kept columns
    Eigen::MatrixXd XtX_inv;
    double log_det{0.0};
    [[nodiscard]] int p() const { return static_cast<int>(kept.size()); }
};

FitBasis full_rank_basis(const Eigen::MatrixXd& X, const std::vector<std::string>& names) {
    FitBasis fb;
    const Eigen::Index n = X.rows();
    Eigen::MatrixXd Q(n, std::min(n, X.cols()));
    Eigen::Index r = 0;
    std::vector<int> dropped;
    for (Eigen::Index j = 0; j < X.cols(); ++j) {
        const double nrm = X.col(j).norm();
        Eigen::VectorXd v = X.col(j);
        for (int pass = 0; pass < 2; ++pass) v -= Q.leftCols(r) * (Q.leftCols(r).transpose() * v);
        if (r == Q.cols() || nrm == 0.0 || v.norm() <= 1e-8 * nrm) {
            dropped.push_back(static_cast<int>(j));
            continue;
        }
        Q.col(r++) = v.normalized();
        fb.kept.push_back(static_cast<int>(j));
    }
    fb.X.resize(n, r);
    for (Eigen::Index j = 0; j < r; ++j) fb.X.col(j) = X.col(fb.kept[static_cast<size_t>(j)]);

    const Eigen::VectorXd scale = fb.X.colwise().norm().cwiseInverse().transpose();
    const Eigen::HouseholderQR<Eigen::MatrixXd> qr(fb.X * scale.asDiagonal());
    const Eigen::MatrixXd R = qr.matrixQR().topRows(r).triangularView<Eigen::Upper>();
    const Eigen::MatrixXd Rinv = R.triangularView<Eigen::Upper>().solve(Eigen::MatrixXd::Identity(r, r));
    fb.XtX_inv = scale.asDiagonal() * (Rinv * Rinv.transpose()) * scale.asDiagonal();
    fb.log_det = 2.0 * (R.diagonal().array().abs().log().sum() - scale.array().log().sum());

    for (int j : dropped) {
        const Eigen::VectorXd c = fb.XtX_inv * (fb.X.transpose() * X.col(j));
        std::string expr;
        for (Eigen::Index t = 0; t < r; ++t) {
            if (std::abs(c(t)) < 1e-6) continue;
            const std::string& nm = names[static_cast<size_t>(fb.kept[static_cast<size_t>(t)])];
            const double a = std::abs(c(t));
            expr += expr.empty() ? (c(t) < 0.0 ? "-" : "") : (c(t) < 0.0 ? " - " : " + ");
            expr += (std::abs(a - 1.0) < 1e-6) ? nm : fmt_double(a, 4) + " " + nm;
        }
        fb.aliased.emplace_back(names[static_cast<size_t>(j)], expr.empty() ? "0" : expr);
    }
    return fb;
}

// Least-squares coefficients with one refinement step.
Eigen::VectorXd solve_basis(const FitBasis& fb, const Eigen::VectorXd& y) {
    Eigen::VectorXd b = fb.XtX_inv * (fb.X.transpose() * y);
    b += fb.XtX_inv * (fb.X.transpose() * (y - fb.X * b));
    return b;
}

std::string alias_warning(const FitBasis& fb) {
    std::string msg = "Aliased terms were left out of the model (their effects cannot be separated): ";
    const size_t show = std::min<size_t>(10, fb.aliased.size());
    for (size_t i = 0; i < show; ++i) {
        msg += (i > 0 ? "; " : "") + fb.aliased[i].first + " = " + fb.aliased[i].second;
    }
    if (show < fb.aliased.size()) msg += "; and " + std::to_string(fb.aliased.size() - show) + " more";
    return msg + ".";
}

// Sums of squares below this are rounding noise of the response values.
double rounding_floor(const Eigen::VectorXd& y) {
    const double m = 1e-12 * y.cwiseAbs().maxCoeff();
    return m * m * static_cast<double>(y.size());
}

// Column with one value per sheet row; rows that were not used stay missing.
st::engine::SavedColumn full_length_column(const std::string& name, const std::vector<double>& vals,
                                              const std::vector<size_t>& rows, size_t n_sheet,
                                              const std::string& comment) {
    std::vector<double> full(n_sheet, std::numeric_limits<double>::quiet_NaN());
    for (size_t i = 0; i < rows.size(); ++i) full[rows[i]] = vals[i];
    return {name, st::model::Column::make_numeric(name, std::move(full), comment)};
}

size_t source_row_count(const st::model::DataBook& databook, const std::string& column) {
    size_t sheet = databook.active_sheet_index();
    const auto* c = databook.resolve_column(column, &sheet);
    return std::max(databook.sheet(sheet).row_count(), c ? c->size() : 0);
}

}  // namespace

// =============================================================================
//  DOEFIT — Design of Experiments Regression & ANOVA Analysis
// =============================================================================

st::core::Result<st::engine::ProcedureOutput> run_doe_fit(
    const st::model::DataBook& databook,
    const OptionReader& options,
    st::core::JobContext& job) {
    constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
    constexpr double kInf = std::numeric_limits<double>::infinity();
    const auto& request = options.request();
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

    const bool code_factors = options.get_bool("code_factors");
    const bool is_mixture = options.get_bool("is_mixture");
    const int model_order = model_order_from(options.get_enum("model_order"));
    const double alpha = options.get_double("alpha");
    const std::string block_name = request.input_str("Block");

    std::vector<std::vector<double>> responses;
    std::vector<size_t> row_indices;
    std::vector<std::string> blocks;
    auto dm_res = load_design_from_databook(databook, x_names, {y_name}, request,
                                            code_factors, is_mixture, responses, row_indices,
                                            block_name, &blocks);
    if (!dm_res) return dm_res.error();
    const DesignMatrix dm = std::move(*dm_res);

    const int n = dm.n_runs();
    Eigen::VectorXd y(n);
    for (int i = 0; i < n; ++i) y(i) = responses[0][static_cast<size_t>(i)];

    // Model columns: intercept, blocks (effect coded), then the factor terms
    job.report_progress(0.25, "Building design model matrix");
    const ModelTerms mt = build_terms(dm, model_order);
    if (mt.size() > 3000) fail("The requested model has " + std::to_string(mt.size()) + " terms; choose a lower model order.");
    const std::vector<std::string> block_ids = [&] {
        const std::set<std::string> s(blocks.begin(), blocks.end());
        return std::vector<std::string>(s.begin(), s.end());
    }();
    const int nb = block_ids.empty() ? 0 : static_cast<int>(block_ids.size()) - 1;
    const int first = mt.has_intercept ? 1 : 0;
    const Eigen::MatrixXd F = eval_terms(dm, mt, dm.coded);
    Eigen::MatrixXd full(n, F.cols() + nb);
    full.leftCols(first) = F.leftCols(first);
    full.rightCols(F.cols() - first) = F.rightCols(F.cols() - first);
    std::vector<std::string> names, groups;     // per column: term and effect name
    std::vector<bool> has_effect;               // 2b is the high - low difference
    const auto add_name = [&](const std::string& nm, const std::string& group, bool eff) {
        names.push_back(nm);
        groups.push_back(group);
        has_effect.push_back(eff);
    };
    if (first == 1) add_name("Intercept", "Intercept", false);
    for (int b = 0; b < nb; ++b) {
        add_name(block_name + "[" + block_ids[static_cast<size_t>(b)] + "]", "Blocks", false);
        for (int i = 0; i < n; ++i) {
            const std::string& id = blocks[static_cast<size_t>(i)];
            full(i, first + b) = (id == block_ids[static_cast<size_t>(b)]) ? 1.0 : (id == block_ids.back() ? -1.0 : 0.0);
        }
    }
    for (int t = first; t < mt.size(); ++t) {
        const auto& term = mt.terms[static_cast<size_t>(t)];
        const bool simple = std::all_of(term.parts.begin(), term.parts.end(), [&](const std::pair<int, int>& pt) {
            const size_t j = static_cast<size_t>(pt.first);
            return !dm.is_categorical[j] || dm.cat_levels[j].size() == 2;
        });
        add_name(term.name, mt.group_names[static_cast<size_t>(term.group)], simple && !is_mixture);
    }

    job.report_progress(0.5, "Fitting model");
    check_cancel(&job);
    const FitBasis fb = full_rank_basis(full, names);
    const int p = fb.p();
    const int df_error = n - p;
    const Eigen::VectorXd beta = solve_basis(fb, y);
    const Eigen::VectorXd fitted = fb.X * beta;
    const Eigen::VectorXd resid = y - fitted;
    const double floor = rounding_floor(y);
    const auto denoise = [floor](double ss) { return ss <= floor ? 0.0 : ss; };
    const double sst = denoise(mt.has_intercept ? (y.array() - y.mean()).square().sum() : y.squaredNorm());
    const double sse = denoise(resid.squaredNorm());
    const double ssr = std::max(0.0, sst - sse);
    const int df_total = n - first;
    const int df_model = p - first;
    const double mse = (df_error > 0) ? sse / df_error : kNaN;
    const double rmse = std::sqrt(mse);
    // F ratio against an error mean square. Exact fits give F = inf and p = 0 for real effects;
    // without error degrees of freedom, or with 0/0, the test is not computable.
    const auto f_ratio = [](double ss, int df, double ms_err) {
        if (df <= 0 || std::isnan(ms_err)) return kNaN;
        if (ms_err > 0.0) return ss / df / ms_err;
        return ss > 0.0 ? kInf : kNaN;
    };
    const double f_model = f_ratio(ssr, df_model, mse);
    const double p_model = f_upper_tail(f_model, df_model, df_error);
    const double r2 = (sst > 0.0) ? 1.0 - sse / sst : kNaN;
    const double adj_r2 = (sst > 0.0 && df_error > 0) ? 1.0 - mse / (sst / df_total) : kNaN;

    const Eigen::VectorXd leverage = (fb.X * fb.XtX_inv).cwiseProduct(fb.X).rowwise().sum();
    double press = 0.0;
    for (int i = 0; i < n; ++i) {
        // A run with leverage 1 is fitted exactly, so its deleted residual does not exist
        press += (leverage(i) < 1.0 - 1e-9) ? std::pow(resid(i) / (1.0 - leverage(i)), 2) : kNaN;
    }
    const double pred_r2 = (sst > 0.0) ? 1.0 - press / sst : kNaN;
    double dw = kNaN;
    if (sse > 0.0 && df_error > 0) {
        dw = 0.0;
        for (int i = 1; i < n; ++i) dw += std::pow(resid(i) - resid(i - 1), 2);
        dw /= sse;
    }
    const double nd = static_cast<double>(n);
    const double log_lik_term = (sse > 0.0 && df_error > 0) ? nd * std::log(sse / nd) : kNaN;
    const double aic = log_lik_term + 2.0 * p;
    const double bic = log_lik_term + std::log(nd) * p;
    const double d_eff = std::min(100.0, 100.0 * std::exp(fb.log_det / p) / nd);
    const double t_crit = (df_error > 0) ? st::math::t_quantile(1.0 - alpha / 2.0, df_error) : kNaN;

    // Pure error & Lack-of-Fit decomposition
    double ss_pe = 0.0;
    int df_pe = 0;
    compute_pure_error(dm, blocks, y, ss_pe, df_pe);
    ss_pe = denoise(ss_pe);
    const int df_lof = std::max(0, df_error - df_pe);
    const double ss_lof = denoise(std::max(0.0, sse - ss_pe));
    const double ms_pe = (df_pe > 0) ? ss_pe / df_pe : kNaN;
    const double lof_f = f_ratio(ss_lof, df_lof, ms_pe);
    const double lof_p = f_upper_tail(lof_f, df_lof, df_pe);

    // Partial (extra) sum of squares of every effect: b_g' [(X'X)^-1]_gg^-1 b_g
    struct Effect {
        std::string name;
        std::vector<int> cols;
        double ss{0.0}, f{0.0}, p{0.0};
    };
    std::vector<Effect> effects;
    for (int j = first; j < p; ++j) {
        const std::string& g = groups[static_cast<size_t>(fb.kept[static_cast<size_t>(j)])];
        if (effects.empty() || effects.back().name != g) effects.push_back({g, {}, 0.0, 0.0, 0.0});
        effects.back().cols.push_back(j);
    }
    for (auto& e : effects) {
        const int d = static_cast<int>(e.cols.size());
        const Eigen::MatrixXd Cgg = fb.XtX_inv(e.cols, e.cols);
        const Eigen::VectorXd bg = beta(e.cols);
        e.ss = denoise(bg.dot(Cgg.ldlt().solve(bg)));
        e.f = f_ratio(e.ss, d, mse);
        e.p = f_upper_tail(e.f, d, df_error);
    }

    st::engine::ProcedureOutput out;
    out.procedure_id = "DOEFIT";
    out.title = "DOE Model Analysis: " + y_name;
    if (!fb.aliased.empty()) out.warnings.push_back(alias_warning(fb));
    if (df_error == 0) {
        out.warnings.push_back("The model uses every run, so there is no error estimate: F tests, p-values and "
                               "confidence limits are not available. Judge the effects by Lenth's method in the Pareto chart, "
                               "or fit a smaller model.");
    } else if (sse == 0.0 && sst > 0.0) {
        out.warnings.push_back("The model fits the data exactly (zero residual error); F ratios are infinite.");
    }
    if (sst == 0.0) out.warnings.push_back("The response is constant, so no test can be computed.");

    // Lenth's pseudo standard error for unreplicated designs (single-df factor effects, scaled so
    // that a +/-1 orthogonal column gives the usual high - low effect)
    double lenth_pse = kNaN, lenth_me = kNaN;
    std::vector<std::pair<double, std::string>> contrasts;
    if (df_error == 0) {
        for (const auto& e : effects) {
            if (e.cols.size() != 1 || e.name == "Blocks") continue;
            contrasts.emplace_back(2.0 * std::sqrt(e.ss / nd), e.name);
        }
        if (contrasts.size() >= 3) {
            const auto median = [](std::vector<double> v) {
                std::sort(v.begin(), v.end());
                const size_t m = v.size();
                return m % 2 == 1 ? v[m / 2] : 0.5 * (v[m / 2 - 1] + v[m / 2]);
            };
            std::vector<double> c;
            for (const auto& [v, nm] : contrasts) c.push_back(v);
            const double s0 = 1.5 * median(c);
            std::erase_if(c, [s0](double v) { return v >= 2.5 * s0; });
            if (!c.empty() && s0 > 0.0) {
                lenth_pse = 1.5 * median(c);
                lenth_me = lenth_pse * st::math::t_quantile(1.0 - alpha / 2.0, static_cast<double>(contrasts.size()) / 3.0);
            }
        }
    }

    std::ostringstream sum;
    sum << "Response: " << y_name << " | Factors: " << x_names.size()
        << " | Runs: " << n << " | Model Terms: " << p << "\n";
    const auto pct = [](double v) { return std::isnan(v) ? std::string("n/a") : fmt_double(v * 100.0, 4) + "%"; };
    const auto txt = [](double v, int digits) {
        return std::isnan(v) ? std::string("n/a") : (std::isinf(v) ? std::string("infinite") : fmt_double(v, digits));
    };
    sum << "R-squared: " << pct(r2) << " | Adj R-squared: " << pct(adj_r2) << " | Pred R-squared: " << pct(pred_r2) << "\n";
    sum << "RMSE: " << txt(rmse, 5) << " | Model F = " << txt(f_model, 4) << " (p = " << txt(p_model, 4) << ")"
        << " | Durbin-Watson = " << txt(dw, 4);
    if (!std::isnan(lof_p)) {
        sum << "\nLack-of-Fit F = " << txt(lof_f, 4) << " (p = " << txt(lof_p, 4) << ")";
    }
    out.analysis_summary = sum.str();

    // 1. Model Summary table
    st::engine::TableOutput ms_tbl;
    ms_tbl.key = "model_summary";
    ms_tbl.title = "Model Summary";
    ms_tbl.headers = {"Metric", "Value"};
    ms_tbl.rows.push_back({std::string("Observations (N)"), static_cast<int64_t>(n)});
    ms_tbl.rows.push_back({std::string("Model Terms (p)"), static_cast<int64_t>(p)});
    ms_tbl.rows.push_back({std::string("R-Squared (%)"), num_cell(r2 * 100.0)});
    ms_tbl.rows.push_back({std::string("Adjusted R-Squared (%)"), num_cell(adj_r2 * 100.0)});
    ms_tbl.rows.push_back({std::string("Predicted R-Squared (%)"), num_cell(pred_r2 * 100.0)});
    ms_tbl.rows.push_back({std::string("RMSE (S)"), num_cell(rmse)});
    ms_tbl.rows.push_back({std::string("PRESS"), num_cell(press)});
    ms_tbl.rows.push_back({std::string("Durbin-Watson"), num_cell(dw)});
    ms_tbl.rows.push_back({std::string("AIC"), num_cell(aic)});
    ms_tbl.rows.push_back({std::string("BIC"), num_cell(bic)});
    ms_tbl.rows.push_back({std::string("Design D-Efficiency (%)"), num_cell(d_eff)});
    if (df_error == 0) {
        ms_tbl.rows.push_back({std::string("Lenth PSE"), num_cell(lenth_pse)});
        ms_tbl.rows.push_back({std::string("Lenth Margin of Error"), num_cell(lenth_me)});
    }
    out.tables.push_back(std::move(ms_tbl));

    // 2. ANOVA Table: one line per effect, with the pooled degrees of freedom of its columns
    st::engine::TableOutput anova;
    anova.key = "anova";
    anova.title = "Analysis of Variance (ANOVA)";
    anova.headers = {"Source", "Sum of Squares", "DF", "Mean Square", "F-Ratio", "P-Value"};
    const st::engine::CellValue none{std::monostate{}};
    anova.rows.push_back({
        std::string("Model"), ssr, static_cast<int64_t>(df_model),
        num_cell(df_model > 0 ? ssr / df_model : kNaN), num_cell(f_model), num_cell(p_model)
    });
    for (const auto& e : effects) {
        const int d = static_cast<int>(e.cols.size());
        anova.rows.push_back({e.name, e.ss, static_cast<int64_t>(d), e.ss / d, num_cell(e.f), num_cell(e.p)});
    }
    anova.rows.push_back({std::string("Residual Error"), sse, static_cast<int64_t>(df_error), num_cell(mse), none, none});
    if (df_pe > 0) {
        anova.rows.push_back({
            std::string("  Lack-of-Fit"), ss_lof, static_cast<int64_t>(df_lof),
            num_cell(df_lof > 0 ? ss_lof / df_lof : kNaN), num_cell(lof_f), num_cell(lof_p)
        });
        anova.rows.push_back({std::string("  Pure Error"), ss_pe, static_cast<int64_t>(df_pe), num_cell(ms_pe), none, none});
    }
    anova.rows.push_back({std::string("Total (Corr.)"), sst, static_cast<int64_t>(df_total), none, none, none});
    if (!mt.has_intercept) std::get<std::string>(anova.rows.back()[0]) = "Total";
    out.tables.push_back(std::move(anova));

    if (!fb.aliased.empty()) {
        st::engine::TableOutput al;
        al.key = "alias_structure";
        al.title = "Aliased Terms (not in the fitted model)";
        al.headers = {"Term", "Equals"};
        for (const auto& [term, expr] : fb.aliased) al.rows.push_back({term, expr});
        al.footnotes.push_back("The coefficient of a fitted term also contains the effects of the terms aliased with it.");
        out.tables.push_back(std::move(al));
    }

    // 3. Coefficients & Effects Table
    st::engine::TableOutput coef_tbl;
    coef_tbl.key = "coefficients";
    coef_tbl.title = "Estimated Effects & Regression Coefficients";
    coef_tbl.headers = {"Term", "Effect", "Coef", "Std Error", "t-Stat", "P-Value", "CI Lower", "CI Upper", "VIF"};
    for (int j = 0; j < p; ++j) {
        const size_t col = static_cast<size_t>(fb.kept[static_cast<size_t>(j)]);
        const double b = beta(j);
        const double cjj = fb.XtX_inv(j, j);
        const double se = std::sqrt(mse * cjj);
        const bool nonzero = denoise(b * b / cjj) > 0.0;
        const double t = (se > 0.0) ? b / se : ((se == 0.0 && nonzero) ? std::copysign(kInf, b) : kNaN);
        const double eff = (j == 0 && first == 1) ? b : (has_effect[col] ? 2.0 * b : kNaN);
        const double mean = mt.has_intercept ? fb.X.col(j).mean() : 0.0;
        const double vif = (j >= first) ? std::max(1.0, cjj * (fb.X.col(j).array() - mean).square().sum()) : kNaN;
        coef_tbl.rows.push_back({
            names[col], num_cell(eff), b, num_cell(se), num_cell(t), num_cell(t_two_sided(t, df_error)),
            num_cell(b - t_crit * se), num_cell(b + t_crit * se), num_cell(vif)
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
        fitted_v[iu] = fitted(i);
        resid_v[iu] = resid(i);
        lev_v[iu] = leverage(i);
        const double free = 1.0 - leverage(i);
        const bool ok = mse > 0.0 && free > 1e-9;  // false for NaN mse as well
        sresid_v[iu] = ok ? resid(i) / std::sqrt(mse * free) : kNaN;
        cook_v[iu] = ok ? sresid_v[iu] * sresid_v[iu] * leverage(i) / (free * p) : kNaN;
        res_tbl.rows.push_back({
            static_cast<int64_t>(row_indices[iu] + 1), y(i), fitted_v[iu], resid_v[iu],
            num_cell(sresid_v[iu]), lev_v[iu], num_cell(cook_v[iu])
        });
    }
    out.tables.push_back(std::move(res_tbl));

    // ---- Plots ----
    // A. Standardized Effects Pareto Chart; |effect| with Lenth's limit when there is no error df
    {
        std::vector<std::pair<double, std::string>> items = contrasts;
        if (df_error > 0) {
            for (const auto& e : effects) {
                if (e.name == "Blocks" || std::isnan(e.f) || std::isinf(e.f)) continue;
                // Multi-df effects are shown at the |t| with the same p-value
                const double eq = (e.cols.size() == 1 || e.p <= 0.0) ? std::sqrt(e.f) : st::math::t_quantile(1.0 - e.p / 2.0, df_error);
                items.emplace_back(std::isfinite(eq) ? eq : std::sqrt(e.f), e.name);
            }
            if (items.empty() && mse == 0.0) {
                for (const auto& e : effects) items.emplace_back(2.0 * std::sqrt(e.ss / nd), e.name);
            }
        }
        const bool as_effect = !(mse > 0.0);
        std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
            return a.first > b.first;
        });
        st::engine::PlotSpec pl;
        pl.key = "pareto_effects";
        pl.title = std::string(as_effect ? "Pareto Chart of Effects for " : "Standardized Pareto Chart for ") + y_name;
        pl.kind = st::engine::PlotKind::Pareto;
        pl.x_label = "Term";
        pl.y_label = as_effect ? "|Effect|" : "|Standardized Effect (t)|";
        st::engine::PlotSeries s;
        s.name = as_effect ? "|Effect|" : "|t-Stat|";
        s.kind = st::engine::PlotKind::Bar;
        s.show_markers = false;
        s.show_line = false;
        for (size_t i = 0; i < items.size(); ++i) {
            s.x.push_back(static_cast<double>(i + 1));
            s.y.push_back(items[i].first);
            s.labels.push_back(items[i].second);
        }
        pl.series.push_back(std::move(s));
        const double limit = as_effect ? lenth_me : t_crit;
        if (!std::isnan(limit)) {
            pl.ref_lines.push_back({true, limit, (as_effect ? "Lenth ME, alpha=" : "alpha=") + fmt_double(alpha, 3), "#DC2626", "dash"});
        }
        out.plots.push_back(std::move(pl));
    }

    // B. Normal Probability Plot of Effects
    {
        std::vector<std::pair<double, std::string>> effs;
        for (int j = first; j < p; ++j) {
            const size_t col = static_cast<size_t>(fb.kept[static_cast<size_t>(j)]);
            if (has_effect[col]) effs.emplace_back(2.0 * beta(j), names[col]);
        }
        std::sort(effs.begin(), effs.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });
        st::engine::PlotSpec pl;
        pl.key = "normal_prob_effects";
        pl.title = "Normal Probability Plot of Effects (" + y_name + ")";
        pl.kind = st::engine::PlotKind::ProbabilityPlot;
        pl.x_label = "Effect";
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
        if (!effs.empty()) out.plots.push_back(std::move(pl));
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

    // Saveable columns: one value per sheet row, missing where a row was not used
    const size_t n_sheet = source_row_count(databook, y_name);
    out.saveable_columns.push_back(full_length_column("Fitted", fitted_v, row_indices, n_sheet, "DOE predicted response"));
    out.saveable_columns.push_back(full_length_column("Residuals", resid_v, row_indices, n_sheet, "DOE model residuals"));
    out.saveable_columns.push_back(full_length_column("StudentizedResiduals", sresid_v, row_indices, n_sheet, "Internally studentized residuals"));
    out.saveable_columns.push_back(full_length_column("Leverage", lev_v, row_indices, n_sheet, "Hat matrix diagonal leverage"));
    out.saveable_columns.push_back(full_length_column("CooksD", cook_v, row_indices, n_sheet, "Cook's distance"));

    // Scalars (values that cannot be computed are left out)
    out.scalars["n_obs"] = nd;
    out.scalars["n_terms"] = static_cast<double>(p);
    out.scalars["n_aliased"] = static_cast<double>(fb.aliased.size());
    out.scalars["df_error"] = static_cast<double>(df_error);
    out.scalars["df_pure_error"] = static_cast<double>(df_pe);
    out.scalars["df_lack_of_fit"] = static_cast<double>(df_lof);
    out.scalars["r_squared"] = r2;
    out.scalars["adj_r_squared"] = adj_r2;
    out.scalars["pred_r_squared"] = pred_r2;
    out.scalars["rmse"] = rmse;
    out.scalars["mse"] = mse;
    out.scalars["f_stat"] = f_model;
    out.scalars["f_pvalue"] = p_model;
    out.scalars["durbin_watson"] = dw;
    out.scalars["aic"] = aic;
    out.scalars["bic"] = bic;
    out.scalars["lack_of_fit_pvalue"] = lof_p;
    out.scalars["lenth_pse"] = lenth_pse;
    out.scalars["lenth_me"] = lenth_me;
    std::erase_if(out.scalars, [](const auto& kv) { return std::isnan(kv.second); });
    if (!out.warnings.empty()) out.alert_status = "warning";

    job.report_progress(1.0, "Completed DOEFIT");
    return out;
}

// =============================================================================
//  DOEMULTRESPONSE — Derringer-Suich Multi-Response Desirability Optimization
// =============================================================================

namespace {

// Default limits from the observed range, overridden by position; checked for a usable order.
std::vector<DesirabilityGoal> read_goals(const OptionReader& options, const std::vector<std::string>& y_names,
                                         const std::vector<std::vector<double>>& responses) {
    const size_t n_resp = y_names.size();
    const auto goal_strs = parse_str_list(options.get_str("goal"));
    if (goal_strs.size() != 1 && goal_strs.size() != n_resp) {
        fail("Give one goal for all responses or one per response (" + std::to_string(n_resp) + "), not " +
             std::to_string(goal_strs.size()) + ".");
    }
    const auto list = [&](const std::string& key) {
        auto v = parse_positional_list(options.get_str(key), "Option '" + key + "'");
        if (v.size() > n_resp) {
            fail("Option '" + key + "' has " + std::to_string(v.size()) + " entries for " + std::to_string(n_resp) + " response(s).");
        }
        v.resize(n_resp);
        return v;
    };
    const auto low = list("low"), target = list("target"), high = list("high");
    const auto weight = list("weight"), importance = list("importance");
    const auto& raw = options.request().options;
    const nlohmann::json per_goal = (raw.is_object() && raw.contains("goals") && raw["goals"].is_array())
        ? raw["goals"] : nlohmann::json::array();

    std::vector<DesirabilityGoal> goals;
    for (size_t r = 0; r < n_resp; ++r) {
        DesirabilityGoal g;
        g.response_name = y_names[r];
        std::string mode = lower_copy(goal_strs.size() == 1 ? goal_strs[0] : goal_strs[r]);
        std::optional<double> lo = low[r], tg = target[r], hi = high[r];
        g.weight = weight[r].value_or(1.0);
        g.importance = importance[r].value_or(1.0);
        if (r < per_goal.size() && per_goal[r].is_object()) {
            const auto& jo = per_goal[r];
            const auto num = [&](const char* key, double fallback) {
                return jo.contains(key) && jo[key].is_number() ? jo[key].get<double>() : fallback;
            };
            if (jo.contains("goal") && jo["goal"].is_string()) mode = lower_copy(jo["goal"].get<std::string>());
            if (jo.contains("low") && jo["low"].is_number()) lo = jo["low"].get<double>();
            if (jo.contains("target") && jo["target"].is_number()) tg = jo["target"].get<double>();
            if (jo.contains("high") && jo["high"].is_number()) hi = jo["high"].get<double>();
            g.weight = num("weight", g.weight);
            g.importance = num("importance", g.importance);
        }
        if (mode == "max") mode = "maximize";
        if (mode == "min") mode = "minimize";
        if (mode != "maximize" && mode != "minimize" && mode != "target" && mode != "range") {
            fail("Unknown goal '" + mode + "' for " + y_names[r] + ". Use maximize, minimize, target or range.");
        }
        g.goal = mode;
        const auto [mn, mx] = std::minmax_element(responses[r].begin(), responses[r].end());
        const double ymin = *mn;
        const double ymax = (*mx > *mn) ? *mx : *mn + std::max(1e-6, 1e-6 * std::abs(*mn));
        g.low = lo.value_or(ymin);
        g.high = hi.value_or(ymax);
        const std::string where = " for " + y_names[r] + " (" + mode + "): ";
        if (mode == "maximize") {
            g.target = tg.value_or(hi.value_or(ymax));
            g.high = std::max(g.high, g.target);
            if (!(g.low < g.target)) {
                fail("Limits" + where + "the low bound " + fmt_double(g.low, 6) + " must be below the target " + fmt_double(g.target, 6) + ".");
            }
        } else if (mode == "minimize") {
            g.target = tg.value_or(lo.value_or(ymin));
            g.low = std::min(g.low, g.target);
            if (!(g.target < g.high)) {
                fail("Limits" + where + "the target " + fmt_double(g.target, 6) + " must be below the high bound " + fmt_double(g.high, 6) + ".");
            }
        } else {
            if (!(g.low < g.high)) {
                fail("Limits" + where + "the low bound " + fmt_double(g.low, 6) + " must be below the high bound " + fmt_double(g.high, 6) + ".");
            }
            g.target = tg.value_or(0.5 * (g.low + g.high));
            if (mode == "target" && !(g.low < g.target && g.target < g.high)) {
                fail("Limits" + where + "the target " + fmt_double(g.target, 6) + " must lie between " + fmt_double(g.low, 6) + " and " + fmt_double(g.high, 6) + ".");
            }
        }
        if (!(g.weight > 0.0) || !(g.importance > 0.0)) fail("Weights and importances must be positive" + where + "check the lists.");
        goals.push_back(std::move(g));
    }
    return goals;
}

}  // namespace

st::core::Result<st::engine::ProcedureOutput> run_doe_multiresponse(
    const st::model::DataBook& databook,
    const OptionReader& options,
    st::core::JobContext& job) {
    const auto& request = options.request();
    job.report_progress(0.05, "Loading responses and factors");

    std::vector<std::string> y_names = request.input_list("Y");
    if (y_names.empty()) y_names = request.input_list("Responses");
    std::vector<std::string> x_names = request.input_list("Factors");
    if (x_names.empty()) x_names = request.input_list("X");
    if (y_names.empty() || x_names.empty()) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "DOEMULTRESPONSE requires response list 'Y' and factor list 'Factors'.");
    }

    const int model_order = model_order_from(options.get_enum("model_order"));
    const bool is_mixture = options.get_bool("is_mixture");
    std::vector<std::vector<double>> responses;
    std::vector<size_t> row_indices;
    auto dm_res = load_design_from_databook(databook, x_names, y_names, request,
                                            true, is_mixture, responses, row_indices);
    if (!dm_res) return dm_res.error();
    const DesignMatrix dm = std::move(*dm_res);
    const int k = dm.n_factors();
    const int n = dm.n_runs();
    const size_t n_resp = y_names.size();
    std::vector<int> num_cols, cat_cols;
    for (int j = 0; j < k; ++j) (dm.is_categorical[static_cast<size_t>(j)] ? cat_cols : num_cols).push_back(j);
    if (is_mixture && !cat_cols.empty()) fail("Text factors cannot be mixture components.");
    for (int j = 0; j < k; ++j) {
        const size_t ju = static_cast<size_t>(j);
        if (dm.is_categorical[ju] ? dm.cat_levels[ju].size() < 2 : !(dm.low_vals[ju] < dm.high_vals[ju])) {
            fail("Factor '" + dm.factor_names[ju] + "' has the same value in every run, so its setting cannot be optimized.");
        }
    }

    // One least-squares model per response, all with the same estimable terms
    const ModelTerms mt_full = build_terms(dm, model_order);
    std::vector<std::string> term_names;
    for (const auto& t : mt_full.terms) term_names.push_back(t.name);
    const FitBasis fb = full_rank_basis(eval_terms(dm, mt_full, dm.coded), term_names);
    ModelTerms mt;
    for (int j : fb.kept) mt.terms.push_back(mt_full.terms[static_cast<size_t>(j)]);

    std::vector<std::string> warnings;
    if (!fb.aliased.empty()) warnings.push_back(alias_warning(fb));
    if (fb.p() == n) warnings.push_back("The models use every run, so their fit cannot be checked (R-squared is always 100%).");

    const std::vector<DesirabilityGoal> goals = read_goals(options, y_names, responses);
    Eigen::MatrixXd B(fb.p(), static_cast<Eigen::Index>(n_resp));
    std::vector<double> r_squared;
    for (size_t r = 0; r < n_resp; ++r) {
        const Eigen::VectorXd y = Eigen::Map<const Eigen::VectorXd>(responses[r].data(), n);
        const Eigen::VectorXd b = solve_basis(fb, y);
        B.col(static_cast<Eigen::Index>(r)) = b;
        const double sst = mt_full.has_intercept ? (y.array() - y.mean()).square().sum() : y.squaredNorm();
        r_squared.push_back(sst > rounding_floor(y) ? 1.0 - (y - fb.X * b).squaredNorm() / sst
                                                    : std::numeric_limits<double>::quiet_NaN());
    }

    // Search box in coded units (the simplex for mixtures); text factors hold the level index
    const double lb = is_mixture ? 0.0 : -1.0;
    const double ub = 1.0;
    const auto to_region = [&](std::vector<double> x) {
        double s = 0.0;
        for (int j : num_cols) {
            double& v = x[static_cast<size_t>(j)];
            v = std::clamp(v, lb, ub);
            s += v;
        }
        if (is_mixture) {
            for (int j : num_cols) x[static_cast<size_t>(j)] = (s > 1e-12) ? x[static_cast<size_t>(j)] / s : 1.0 / k;
        }
        return x;
    };

    struct Candidate {
        std::vector<double> x;
        std::vector<double> preds;
        std::vector<double> d_vals;
        double D{0.0};
    };
    const auto evaluate = [&](const std::vector<double>& x_raw) {
        Candidate c;
        c.x = to_region(x_raw);
        const Eigen::MatrixXd row = Eigen::Map<const Eigen::RowVectorXd>(c.x.data(), k);
        const Eigen::RowVectorXd yh = eval_terms(dm, mt, row) * B;
        double log_sum = 0.0;
        double imp_sum = 0.0;
        for (size_t r = 0; r < n_resp; ++r) {
            c.preds.push_back(yh(static_cast<Eigen::Index>(r)));
            c.d_vals.push_back(std::clamp(evaluate_desirability(c.preds.back(), goals[r]), 0.0, 1.0));
            imp_sum += goals[r].importance;
            log_sum += goals[r].importance * std::log(c.d_vals.back());  // log(0) = -inf gives D = 0
        }
        c.D = std::exp(log_sum / imp_sum);
        return c;
    };

    // Random search in every combination of text levels, then Nelder-Mead from the best starts
    job.report_progress(0.45, "Searching optimal desirability solution");
    const int n_samples = options.get_int("search_samples");
    std::mt19937 rng(options.seed());
    double n_combo_d = 1.0;
    for (int j : cat_cols) n_combo_d *= static_cast<double>(dm.cat_levels[static_cast<size_t>(j)].size());
    check_run_count(n_combo_d, "Searching all combinations of the text factors");
    const int n_combo = static_cast<int>(n_combo_d);
    const int per_combo = num_cols.empty() ? 0 : std::max(20, n_samples / n_combo);
    std::uniform_real_distribution<double> uniform(lb, ub);
    std::exponential_distribution<double> expo(1.0);

    std::vector<Candidate> pool, starts;
    for (int c = 0; c < n_combo; ++c) {
        check_cancel(&job);
        std::vector<double> x(static_cast<size_t>(k), is_mixture ? 1.0 / k : 0.0);
        int rest = c;
        for (int j : cat_cols) {
            const int L = static_cast<int>(dm.cat_levels[static_cast<size_t>(j)].size());
            x[static_cast<size_t>(j)] = static_cast<double>(rest % L);
            rest /= L;
        }
        Candidate top = evaluate(x);
        pool.push_back(top);
        for (int s = 0; s < per_combo; ++s) {
            for (int j : num_cols) x[static_cast<size_t>(j)] = is_mixture ? expo(rng) : uniform(rng);
            if (is_mixture) {
                const double total = std::accumulate(x.begin(), x.end(), 0.0);
                for (double& v : x) v /= total;
            }
            pool.push_back(evaluate(x));
            if (pool.back().D > top.D) top = pool.back();
        }
        starts.push_back(std::move(top));
    }
    const auto by_desirability = [](const Candidate& a, const Candidate& b) { return a.D > b.D; };
    std::stable_sort(pool.begin(), pool.end(), by_desirability);
    std::stable_sort(starts.begin(), starts.end(), by_desirability);
    if (starts.size() > 12) starts.resize(12);
    for (size_t i = 0; i < std::min<size_t>(5, pool.size()); ++i) starts.push_back(pool[i]);
    if (!num_cols.empty()) {
        for (const auto& start : starts) {
            check_cancel(&job);
            std::vector<double> v0;
            for (int j : num_cols) v0.push_back(start.x[static_cast<size_t>(j)]);
            const auto place = [&](const std::vector<double>& v) {
                std::vector<double> x = start.x;
                for (size_t i = 0; i < num_cols.size(); ++i) x[static_cast<size_t>(num_cols[i])] = v[i];
                return x;
            };
            const auto res = st::math::nelder_mead([&](const std::vector<double>& v) {
                double pen = 0.0;
                for (double a : v) pen += 10.0 * std::pow(a - std::clamp(a, lb, ub), 2);
                return pen - evaluate(place(v)).D;
            }, v0, 0.2, 1e-9, 600);
            pool.push_back(evaluate(place(res.x)));
        }
    }
    std::stable_sort(pool.begin(), pool.end(), by_desirability);
    const Candidate& best = pool.front();
    if (best.D <= 0.0) {
        warnings.push_back("No factor setting inside the experimental region satisfies all goals (composite desirability is 0 everywhere searched). "
                           "The settings shown are not an optimum; relax the limits.");
    }

    // Setting in natural units; text factors give the level name
    const auto natural = [&](const Candidate& c, int j) -> st::engine::CellValue {
        const size_t ju = static_cast<size_t>(j);
        if (dm.is_categorical[ju]) return dm.cat_levels[ju][static_cast<size_t>(std::lround(c.x[ju]))];
        if (is_mixture) return c.x[ju];
        return 0.5 * (dm.low_vals[ju] + dm.high_vals[ju]) + 0.5 * (dm.high_vals[ju] - dm.low_vals[ju]) * c.x[ju];
    };

    st::engine::ProcedureOutput out;
    out.procedure_id = "DOEMULTRESPONSE";
    out.title = "Multiple Response Optimization (Desirability)";
    out.warnings = warnings;
    if (!out.warnings.empty()) out.alert_status = "warning";

    std::ostringstream sum;
    sum << "Optimized " << n_resp << " response(s) over " << k << " factor(s).\n";
    sum << "Maximum Composite Desirability (D): " << fmt_double(best.D, 4) << "\n";
    for (int j = 0; j < k; ++j) {
        const auto cell = natural(best, j);
        sum << "  " << dm.factor_names[static_cast<size_t>(j)] << " = "
            << (std::holds_alternative<double>(cell) ? fmt_double(std::get<double>(cell), 4) : std::get<std::string>(cell));
    }
    out.analysis_summary = sum.str();

    // Table 1: Desirability Goals
    st::engine::TableOutput gtbl;
    gtbl.key = "desirability_goals";
    gtbl.title = "Response Goals & Model Fit";
    gtbl.headers = {"Response", "Goal", "Low", "Target", "High", "Weight", "Importance", "R^2 (%)"};
    for (size_t r = 0; r < n_resp; ++r) {
        const auto& g = goals[r];
        gtbl.rows.push_back({
            g.response_name, g.goal, g.low,
            g.goal == "range" ? st::engine::CellValue{std::monostate{}} : st::engine::CellValue{g.target},
            g.high, g.weight, g.importance, num_cell(r_squared[r] * 100.0)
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
        otbl.rows.push_back({
            dm.factor_names[ju], std::string("Factor"),
            dm.is_categorical[ju] ? st::engine::CellValue{std::monostate{}} : st::engine::CellValue{best.x[ju]},
            natural(best, j), st::engine::CellValue{std::monostate{}}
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
        for (int j = 0; j < k; ++j) row.push_back(natural(pool[i], j));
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

    // Plot 2: 2D Desirability Contour / Heatmap over the first two numeric factors
    if (num_cols.size() >= 2 && !is_mixture) {
        const int grid_n = 21;
        const size_t fa = static_cast<size_t>(num_cols[0]);
        const size_t fb2 = static_cast<size_t>(num_cols[1]);
        st::engine::PlotSpec pl;
        pl.key = "desirability_contour";
        pl.title = "Desirability Surface (" + dm.factor_names[fa] + " vs " + dm.factor_names[fb2] + ")";
        pl.kind = st::engine::PlotKind::Heatmap;
        pl.x_label = dm.factor_names[fa];
        pl.y_label = dm.factor_names[fb2];
        pl.matrix.resize(static_cast<size_t>(grid_n), std::vector<double>(static_cast<size_t>(grid_n), 0.0));
        std::vector<double> x = best.x;
        for (int iy = 0; iy < grid_n; ++iy) {
            x[fb2] = lb + (ub - lb) * static_cast<double>(iy) / static_cast<double>(grid_n - 1);
            pl.row_labels.push_back(fmt_double(x[fb2], 3));
            for (int ix = 0; ix < grid_n; ++ix) {
                x[fa] = lb + (ub - lb) * static_cast<double>(ix) / static_cast<double>(grid_n - 1);
                if (iy == 0) pl.col_labels.push_back(fmt_double(x[fa], 3));
                pl.matrix[static_cast<size_t>(iy)][static_cast<size_t>(ix)] = evaluate(x).D;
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
    const OptionReader& options,
    st::core::JobContext& job) {
    const auto& request = options.request();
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
        fo.k = options.get_int("n_factors");
        fo.p = (fo.k >= 4) ? 1 : 0;
        fo.factor_names = parse_factor_names(request, fo.k);
        orig = generate_factorial_2level(fo);
        orig.alias_lines.clear();        // these describe the design before augmentation
        orig.defining_relation.clear();
        orig.generators.clear();
    }

    const int n0 = orig.n_runs();
    const int k = orig.n_factors();
    const std::string mode = options.get_enum("augment_type");
    int eval_order = model_order_from(options.get_enum("model_order"));
    if (eval_order == 0) eval_order = (mode == "axial") ? 3 : 2;

    // Sign-change arithmetic needs -1/+1 columns: two-level text factors are mapped to them.
    Eigen::MatrixXd signs = orig.coded;
    std::vector<int> text_cols;
    for (int j = 0; j < k; ++j) {
        const size_t ju = static_cast<size_t>(j);
        if (!orig.is_categorical[ju]) continue;
        text_cols.push_back(j);
        if (orig.cat_levels[ju].size() == 2) signs.col(j) = 2.0 * orig.coded.col(j).array() - 1.0;
    }
    const auto require_two_levels = [&](int j) {
        const size_t ju = static_cast<size_t>(j);
        if (orig.is_categorical[ju] && orig.cat_levels[ju].size() != 2) {
            fail("Fold-over switches between two levels, but text factor '" + orig.factor_names[ju] + "' has " +
                 std::to_string(orig.cat_levels[ju].size()) + ".");
        }
    };
    const auto require_numeric = [&](const std::string& what) {
        if (!text_cols.empty()) {
            fail(what + " need numeric factors; '" + orig.factor_names[static_cast<size_t>(text_cols.front())] + "' is a text column.");
        }
    };

    DesignMatrix aug = orig;
    aug.design_name = "Augmented Design (" + mode + ")";
    aug.design_type = "Augmented (" + mode + ")";
    aug.resolution.clear();
    aug.block.assign(static_cast<size_t>(n0), 1);
    aug.point_type.assign(static_cast<size_t>(n0), "Original");

    Eigen::MatrixXd extra;
    std::string ptype = "Augmented";
    if (mode == "axial") {
        require_numeric("Axial points");
        const std::string at = options.get_enum("alpha_type");
        // Rotatability depends on the factorial points only, not on centre points
        const auto n_fact = (signs.array().abs() - 1.0).abs().rowwise().maxCoeff().unaryExpr(
            [](double d) { return d < 1e-9 ? 1.0 : 0.0; }).sum();
        double alpha = 1.0;
        if (at == "rotatable") {
            if (n_fact < 1.0) fail("The design has no factorial points, so the rotatable axial distance is undefined. Choose face, spherical or custom.");
            alpha = std::pow(n_fact, 0.25);
        } else if (at == "spherical") {
            alpha = std::sqrt(static_cast<double>(k));
        } else if (at == "custom") {
            alpha = options.get_double("alpha");
        }
        extra = Eigen::MatrixXd::Zero(2 * k, k);
        for (int j = 0; j < k; ++j) {
            extra(2 * j, j) = -alpha;
            extra(2 * j + 1, j) = alpha;
        }
        ptype = "Axial";
        aug.default_model_order = 3;
        aug.notes.push_back("Axial distance alpha = " + fmt_double(alpha, 5) + ".");
    } else if (mode == "center") {
        require_numeric("Center points");
        const int nc = options.get_int("center_points");
        extra = Eigen::MatrixXd::Zero(nc, k);
        aug.n_center_points += nc;
        ptype = "Center";
    } else if (mode == "replicate") {
        extra = signs;
        ptype = "Replicate";
    } else if (mode == "single_factor_foldover") {
        const int col = options.get_int("foldover_factor");
        if (col >= k) fail("There is no factor at position " + std::to_string(col) + "; positions run from 0 to " + std::to_string(k - 1) + ".");
        require_two_levels(col);
        extra = signs;
        extra.col(col) = -signs.col(col);
        ptype = "Fold-Over";
        aug.notes.push_back("Signs switched in " + orig.factor_names[static_cast<size_t>(col)] +
                            " only: this clears that factor and its interactions from other two-factor aliases.");
    } else if (mode == "optimal") {
        require_numeric("Optimal runs");
        extra = select_optimal_augmentation(orig.coded, orig.factor_names, options.get_int("n_add"), eval_order,
                                            eval_order >= 3 ? 3 : 2, options.seed(), &job);
        ptype = "D-Optimal";
    } else {
        for (int j = 0; j < k; ++j) require_two_levels(j);
        extra = -signs;
        ptype = "Fold-Over";
    }

    // Back from signs to level indices and labels for the text factors
    for (int j : text_cols) {
        const size_t ju = static_cast<size_t>(j);
        if (orig.cat_levels[ju].size() == 2) extra.col(j) = 0.5 * (extra.col(j).array() + 1.0);
        for (Eigen::Index i = 0; i < extra.rows(); ++i) {
            aug.text_values[ju].push_back(orig.cat_levels[ju][static_cast<size_t>(std::lround(extra(i, j)))]);
        }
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
    }
    aug.has_blocks = true;  // the added runs are made later than the original ones
    sync_natural_from_coded(aug);

    const DesignEvaluation after_ev = evaluate_design(aug, eval_order);
    // Compare both designs for the same model
    const DesignEvaluation before_ev = evaluate_design(orig, after_ev.model_order_used);

    // Before vs After comparison table
    st::engine::TableOutput cmp;
    cmp.key = "augment_comparison";
    cmp.title = "Augmentation Before vs After Comparison";
    cmp.headers = {"Metric", "Original", "Augmented", "Change"};
    auto add_cmp = [&](const std::string& label, double b, double a) {
        const double d = (std::isfinite(a) && std::isfinite(b)) ? a - b : std::numeric_limits<double>::quiet_NaN();
        cmp.rows.push_back({label, num_cell(b), num_cell(a), num_cell(d)});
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
    const OptionReader& options,
    st::core::JobContext& job) {
    (void)databook;
    job.report_progress(0.2, "Evaluating screening design catalog");

    const int k = options.get_int("n_factors");
    const int max_runs = options.get_int("max_runs");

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
                pb_n, "III", false,
                (pb_n == 8 || pb_n == 16) ? "Orthogonal main effects; 2FI fully aliased." : "Orthogonal main effects; partial 2FI aliasing."
            });
            break;
        }
    }

    // 2. Fractional Factorials 2^(k-p); only fractions that exist, with their computed resolution
    for (int p = max_fraction_power(k); p >= 0; --p) {
        if (k - p > 8) continue;
        const int runs = 1 << (k - p);
        if (runs > max_runs) continue;
        int res_num = 0;
        (void)classic_fractional_generators(k, p, res_num);
        static const std::map<int, std::string> kRoman = {{3, "III"}, {4, "IV"}, {5, "V"}, {6, "VI"}};
        const std::string res_str = (p == 0) ? "Full" : (kRoman.contains(res_num) ? kRoman.at(res_num) : "VII+");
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
    if (k >= 3) {
        const int dsd_n = 2 * static_cast<int>(build_conference_matrix(k).rows()) + 1;
        if (dsd_n <= max_runs) {
            entries.push_back({
                "Definitive Screening (DSD)", "DSD",
                dsd_n, "IV", true, "Main effects orthogonal to 2FI & quadratic terms; 3 levels."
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
    if (max_runs >= k + 1) {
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

    if (entries.empty()) {
        out.warnings.push_back("No screening design for " + std::to_string(k) + " factors fits " + std::to_string(max_runs) +
                               " runs; at least " + std::to_string(k + 1) + " runs are needed.");
        out.alert_status = "warning";
    }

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
