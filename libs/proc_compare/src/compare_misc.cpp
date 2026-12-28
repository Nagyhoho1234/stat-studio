// =============================================================================
//  compare_misc.cpp — MEDIANPOLISH, ITEMRELIABILITY, SAMSIZE1, SAMSIZE2,
//                     SAMSIZECAP, SAMSIZETOL
// =============================================================================

#include "compare_common.hpp"

#include <boost/math/distributions/non_central_t.hpp>

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace st::proc::cmp_detail {
namespace {

using namespace st::engine;

// Exact noncentral t power helper
double nct_cdf_safe(double x, double df, double ncp) {
    try {
        boost::math::non_central_t dist(std::max(df, 1.0), ncp);
        return std::clamp(boost::math::cdf(dist, x), 0.0, 1.0);
    } catch (...) {
        return st::math::normal_cdf(x - ncp);
    }
}

double nct_quantile_safe(double p, double df, double ncp) {
    try {
        boost::math::non_central_t dist(std::max(df, 1.0), ncp);
        return boost::math::quantile(dist, std::clamp(p, 1e-9, 1.0 - 1e-9));
    } catch (...) {
        return st::math::normal_quantile(p) + ncp;
    }
}

// -----------------------------------------------------------------------------
// 20. MEDIANPOLISH — Tukey Median Polish
// -----------------------------------------------------------------------------
class MedianPolishProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "MEDIANPOLISH",
            "Median Polish",
            "Compare/Analysis of Variance/Median Polish",
            "Compare",
            "Fits a robust additive model (grand + row + col effects) to a two-way table "
            "using Tukey's iterative median polish.",
            "Median Polish.md",
            {"median polish", "tukey", "robust", "two-way", "additive"},
            {"MEDIAN_POLISH"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Table Columns (wide)", InputKind::NumericColumnList, false, "Numeric columns of the 2-way table"},
            {"RowLabels", "Row Labels (wide)", InputKind::AnyColumn, false, "Optional row label column"},
            {"Y", "Value (long)", InputKind::NumericColumn, false, "Response value column in long format"},
            {"Row", "Row Factor (long)", InputKind::AnyColumn, false, "Row factor in long format"},
            {"Col", "Column Factor (long)", InputKind::AnyColumn, false, "Column factor in long format"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"MaxIter", "Max Iterations", OptionKind::Int, 20, 1, 200, true, {}, "Maximum polish iterations"},
            {"Tolerance", "Convergence Tolerance", OptionKind::Double, 1e-6, 1e-12, 1.0, true, {}, "Stopping tolerance"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"effects", "Grand, Row, and Column Effects", OutputKind::Table, true, {}},
            {"residuals", "Residuals Table", OutputKind::Table, true, {}},
            {"heatmap", "Residuals Heatmap", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");

        Eigen::MatrixXd mat;
        std::vector<std::string> row_labels, col_labels;
        const auto dlist = req.input_list("Data");

        if (dlist.size() >= 2) {
            std::vector<const st::model::Column*> cols;
            std::size_t nrows = 0;
            for (const auto& name : dlist) {
                const auto* col = databook.resolve_column(name);
                if (!col) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Column not found: " + name);
                cols.push_back(col);
                col_labels.push_back(col->name);
                nrows = (cols.size() == 1) ? col->size() : std::min(nrows, col->size());
            }
            const std::string rlname = req.input_str("RowLabels");
            const auto* rlcol = rlname.empty() ? nullptr : databook.resolve_column(rlname);
            mat.resize(static_cast<Eigen::Index>(nrows), static_cast<Eigen::Index>(cols.size()));
            for (std::size_t r = 0; r < nrows; ++r) {
                row_labels.push_back(rlcol && !rlcol->is_missing(r) ? format_factor_value(*rlcol, r) : ("R" + std::to_string(r + 1)));
                for (std::size_t c = 0; c < cols.size(); ++c) {
                    mat(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) = cols[c]->as_double(r);
                }
            }
        } else {
            const auto* ycol = databook.resolve_column(req.input_str("Y", req.input_str("Data")));
            const auto* rcol = databook.resolve_column(req.input_str("Row"));
            const auto* ccol = databook.resolve_column(req.input_str("Col"));
            if (!ycol || !rcol || !ccol) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                            "Provide wide Data columns or long Y + Row + Col");
            }
            std::set<std::string> rset, cset;
            std::map<std::pair<std::string, std::string>, double> cells;
            const std::size_t n = std::min({ycol->size(), rcol->size(), ccol->size()});
            for (std::size_t i = 0; i < n; ++i) {
                if (req.is_row_excluded(i)) continue;
                const double yv = ycol->as_double(i);
                if (!st::core::is_finite_data(yv) || rcol->is_missing(i) || ccol->is_missing(i)) continue;
                const std::string rk = format_factor_value(*rcol, i);
                const std::string ck = format_factor_value(*ccol, i);
                rset.insert(rk);
                cset.insert(ck);
                cells[{rk, ck}] = yv;
            }
            row_labels.assign(rset.begin(), rset.end());
            col_labels.assign(cset.begin(), cset.end());
            mat = Eigen::MatrixXd::Constant(static_cast<Eigen::Index>(row_labels.size()),
                                            static_cast<Eigen::Index>(col_labels.size()),
                                            std::numeric_limits<double>::quiet_NaN());
            for (std::size_t r = 0; r < row_labels.size(); ++r) {
                for (std::size_t c = 0; c < col_labels.size(); ++c) {
                    auto it = cells.find({row_labels[r], col_labels[c]});
                    if (it != cells.end()) {
                        mat(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) = it->second;
                    }
                }
            }
        }

        const Eigen::Index R = mat.rows();
        const Eigen::Index C = mat.cols();
        if (R < 2 || C < 2) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "Table must be at least 2x2");
        }

        auto vec_median = [](std::vector<double>& v) -> double {
            if (v.empty()) return 0.0;
            std::sort(v.begin(), v.end());
            return st::math::percentile_sorted(v, 50.0);
        };

        Eigen::MatrixXd resid = mat;
        Eigen::VectorXd row_eff = Eigen::VectorXd::Zero(R);
        Eigen::VectorXd col_eff = Eigen::VectorXd::Zero(C);
        double overall = 0.0;

        const int max_iter = req.option_int("MaxIter", 20);
        const double tol = req.option_double("Tolerance", 1e-6);
        int iters = 0;
        for (int iter = 0; iter < max_iter; ++iter) {
            ++iters;
            double max_chg = 0.0;
            // Row sweep
            for (Eigen::Index i = 0; i < R; ++i) {
                std::vector<double> vals;
                for (Eigen::Index j = 0; j < C; ++j) {
                    if (st::core::is_finite_data(resid(i, j))) vals.push_back(resid(i, j));
                }
                const double m = vec_median(vals);
                row_eff(i) += m;
                max_chg = std::max(max_chg, std::abs(m));
                for (Eigen::Index j = 0; j < C; ++j) {
                    if (st::core::is_finite_data(resid(i, j))) resid(i, j) -= m;
                }
            }
            // Adjust col medians of row_eff into overall
            {
                std::vector<double> rv(row_eff.data(), row_eff.data() + R);
                const double rm = vec_median(rv);
                overall += rm;
                row_eff.array() -= rm;
            }
            // Column sweep
            for (Eigen::Index j = 0; j < C; ++j) {
                std::vector<double> vals;
                for (Eigen::Index i = 0; i < R; ++i) {
                    if (st::core::is_finite_data(resid(i, j))) vals.push_back(resid(i, j));
                }
                const double m = vec_median(vals);
                col_eff(j) += m;
                max_chg = std::max(max_chg, std::abs(m));
                for (Eigen::Index i = 0; i < R; ++i) {
                    if (st::core::is_finite_data(resid(i, j))) resid(i, j) -= m;
                }
            }
            {
                std::vector<double> cv(col_eff.data(), col_eff.data() + C);
                const double cm = vec_median(cv);
                overall += cm;
                col_eff.array() -= cm;
            }
            if (max_chg < tol) break;
        }

        // Note: re-center if row_eff or col_eff shifted overall
        double sum_abs_resid = 0.0;
        for (Eigen::Index i = 0; i < R; ++i) {
            for (Eigen::Index j = 0; j < C; ++j) {
                if (st::core::is_finite_data(resid(i, j))) sum_abs_resid += std::abs(resid(i, j));
            }
        }

        ProcedureOutput out;
        out.procedure_id = "MEDIANPOLISH";
        out.title = "Tukey Median Polish";

        if (req.output_enabled("effects")) {
            TableOutput t;
            t.key = "effects";
            t.title = "Median Polish Effects";
            t.headers = {"Component", "Level", "Effect"};
            t.rows.push_back({cell_str("Overall"), cell_str("Grand Effect"), cell_num(overall)});
            for (Eigen::Index i = 0; i < R; ++i) {
                t.rows.push_back({cell_str("Row"), cell_str(row_labels[static_cast<std::size_t>(i)]), cell_num(row_eff(i))});
            }
            for (Eigen::Index j = 0; j < C; ++j) {
                t.rows.push_back({cell_str("Column"), cell_str(col_labels[static_cast<std::size_t>(j)]), cell_num(col_eff(j))});
            }
            t.footnotes.push_back("Iterations: " + std::to_string(iters) +
                                  ", Sum |Residuals| = " + fmt_num(sum_abs_resid, 5));
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("residuals")) {
            TableOutput t;
            t.key = "residuals";
            t.title = "Residuals Table (Observed - Fit)";
            t.headers = {"Row"};
            for (const auto& cl : col_labels) t.headers.push_back(cl);
            t.headers.push_back("Row Effect");
            for (Eigen::Index i = 0; i < R; ++i) {
                std::vector<CellValue> row;
                row.push_back(cell_str(row_labels[static_cast<std::size_t>(i)]));
                for (Eigen::Index j = 0; j < C; ++j) row.push_back(cell_num(resid(i, j)));
                row.push_back(cell_num(row_eff(i)));
                t.rows.push_back(std::move(row));
            }
            std::vector<CellValue> last;
            last.push_back(cell_str("Col Effect"));
            for (Eigen::Index j = 0; j < C; ++j) last.push_back(cell_num(col_eff(j)));
            last.push_back(cell_num(overall));
            t.rows.push_back(std::move(last));
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("heatmap")) {
            PlotSpec hm;
            hm.key = "heatmap";
            hm.title = "Median Polish Residuals Heatmap";
            hm.kind = PlotKind::Heatmap;
            hm.x_label = "Column";
            hm.y_label = "Row";
            hm.row_labels = row_labels;
            hm.col_labels = col_labels;
            hm.matrix.resize(static_cast<std::size_t>(R), std::vector<double>(static_cast<std::size_t>(C), 0.0));
            for (Eigen::Index i = 0; i < R; ++i) {
                for (Eigen::Index j = 0; j < C; ++j) {
                    hm.matrix[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = resid(i, j);
                }
            }
            out.plots.push_back(std::move(hm));
        }

        out.scalars = {
            {"grand_effect", overall},
            {"sum_abs_residuals", sum_abs_resid},
            {"iterations", static_cast<double>(iters)},
            {"n_rows", static_cast<double>(R)},
            {"n_cols", static_cast<double>(C)}
        };
        for (Eigen::Index i = 0; i < R; ++i) {
            out.scalars["row_effect_" + std::to_string(i)] = row_eff(i);
        }
        for (Eigen::Index j = 0; j < C; ++j) {
            out.scalars["col_effect_" + std::to_string(j)] = col_eff(j);
        }

        out.analysis_summary =
            "Median Polish (" + std::to_string(R) + "x" + std::to_string(C) + "): grand effect = " +
            fmt_num(overall) + ", sum|resid| = " + fmt_num(sum_abs_resid) +
            " in " + std::to_string(iters) + " iterations.";
        return out;
    }
};

// -----------------------------------------------------------------------------
// 21. ITEMRELIABILITY — Item Reliability Analysis (Cronbach's Alpha)
// -----------------------------------------------------------------------------
class ItemReliabilityProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "ITEMRELIABILITY",
            "Item Reliability Analysis",
            "Compare/Multiple Samples/Item Reliability Analysis",
            "Compare",
            "Assesses internal consistency of multi-item scales using Cronbach's alpha, "
            "standardized alpha, item-total correlations, squared multiple correlations, and alpha-if-deleted.",
            "Item Reliability Analysis.md",
            {"cronbach", "alpha", "reliability", "item-total", "psychometrics", "scale"},
            {"CRONBACH_ALPHA", "RELIABILITY"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Item Columns", InputKind::NumericColumnList, true, "Comma-separated list of >= 2 numeric item columns"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Reliability Summary", OutputKind::Table, true, {}},
            {"item_stats", "Item-Total Statistics", OutputKind::Table, true, {}},
            {"correlation", "Inter-Item Correlation Matrix", OutputKind::Table, true, {}},
            {"covariance", "Inter-Item Covariance Matrix", OutputKind::Table, true, {}},
            {"heatmap", "Correlation Matrix Heatmap", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const auto dlist = req.input_list("Data");
        if (dlist.size() < 2) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "ITEMRELIABILITY requires at least 2 item columns");
        }
        std::vector<const st::model::Column*> cols;
        std::vector<std::string> names;
        std::size_t nrows = 0;
        for (const auto& name : dlist) {
            const auto* col = databook.resolve_column(name);
            if (!col) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Column not found: " + name);
            cols.push_back(col);
            names.push_back(col->name);
            nrows = (cols.size() == 1) ? col->size() : std::min(nrows, col->size());
        }

        std::vector<std::vector<double>> valid_rows;
        for (std::size_t r = 0; r < nrows; ++r) {
            if (req.is_row_excluded(r)) continue;
            std::vector<double> vals;
            bool ok = true;
            for (const auto* col : cols) {
                const double v = col->as_double(r);
                if (!st::core::is_finite_data(v)) { ok = false; break; }
                vals.push_back(v);
            }
            if (ok) valid_rows.push_back(std::move(vals));
        }
        const std::size_t n = valid_rows.size();
        const std::size_t k = cols.size();
        if (n < 3) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need at least 3 complete cases");
        }

        Eigen::MatrixXd M(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(k));
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < k; ++j) {
                M(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = valid_rows[i][j];
            }
        }
        const Eigen::VectorXd totals = M.rowwise().sum();
        const double total_mean = totals.mean();
        const double total_var = (totals.array() - total_mean).square().sum() / static_cast<double>(n - 1);
        const Eigen::MatrixXd S = st::math::covariance_matrix(M);
        const Eigen::MatrixXd R = st::math::correlation_matrix(M);

        double sum_item_var = S.trace();
        const double kd = static_cast<double>(k);
        const double alpha = (total_var > 0.0) ? (kd / (kd - 1.0)) * (1.0 - sum_item_var / total_var) : 0.0;

        double sum_off_r = 0.0;
        for (std::size_t i = 0; i < k; ++i) {
            for (std::size_t j = 0; j < k; ++j) {
                if (i != j) sum_off_r += R(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
            }
        }
        const double mean_r = sum_off_r / (kd * (kd - 1.0));
        const double denom_std = 1.0 + (kd - 1.0) * mean_r;
        const double alpha_std = (std::abs(denom_std) > 1e-12) ? (kd * mean_r) / denom_std : 0.0;

        // SMC via pseudoinverse of correlation matrix
        Eigen::MatrixXd R_inv = R.completeOrthogonalDecomposition().pseudoInverse();

        ProcedureOutput out;
        out.procedure_id = "ITEMRELIABILITY";
        out.title = "Item Reliability Analysis (Cronbach's Alpha)";

        if (req.output_enabled("summary")) {
            TableOutput t;
            t.key = "summary";
            t.title = "Reliability Statistics";
            t.headers = {"Metric", "Value"};
            t.rows = {
                {cell_str("Number of Cases"), cell_int(static_cast<int64_t>(n))},
                {cell_str("Number of Items"), cell_int(static_cast<int64_t>(k))},
                {cell_str("Cronbach's Alpha"), cell_num(alpha)},
                {cell_str("Standardized Alpha"), cell_num(alpha_std)},
                {cell_str("Mean Inter-Item Correlation"), cell_num(mean_r)},
                {cell_str("Scale Mean"), cell_num(total_mean)},
                {cell_str("Scale Variance"), cell_num(total_var)},
                {cell_str("Scale Std. Dev."), cell_num(std::sqrt(std::max(total_var, 0.0)))}
            };
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("item_stats")) {
            TableOutput t;
            t.key = "item_stats";
            t.title = "Item-Total Statistics";
            t.headers = {"Item", "Mean", "Std. Dev.", "Scale Mean if Deleted",
                         "Scale Var if Deleted", "Corr. Item-Total r", "SMC (R^2)", "Alpha if Deleted"};
            for (std::size_t j = 0; j < k; ++j) {
                const Eigen::Index ji = static_cast<Eigen::Index>(j);
                const double m_j = M.col(ji).mean();
                const double v_j = S(ji, ji);
                const Eigen::VectorXd rest = totals - M.col(ji);
                const double rest_mean = rest.mean();
                const double rest_var = (rest.array() - rest_mean).square().sum() / static_cast<double>(n - 1);
                double cov_jr = 0.0;
                for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(n); ++i) {
                    cov_jr += (M(i, ji) - m_j) * (rest(i) - rest_mean);
                }
                cov_jr /= static_cast<double>(n - 1);
                const double r_it = (v_j > 0.0 && rest_var > 0.0) ? cov_jr / std::sqrt(v_j * rest_var) : 0.0;
                const double smc = (R_inv(ji, ji) > 1e-12) ? std::clamp(1.0 - 1.0 / R_inv(ji, ji), 0.0, 1.0) : 0.0;
                double a_del = 0.0;
                if (k > 2 && rest_var > 0.0) {
                    const double k_sub = kd - 1.0;
                    a_del = (k_sub / (k_sub - 1.0)) * (1.0 - (sum_item_var - v_j) / rest_var);
                }
                t.rows.push_back({
                    cell_str(names[j]), cell_num(m_j), cell_num(std::sqrt(std::max(v_j, 0.0))),
                    cell_num(rest_mean), cell_num(rest_var), cell_num(r_it), cell_num(smc), cell_num(a_del)
                });
            }
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("correlation")) {
            TableOutput t;
            t.key = "correlation";
            t.title = "Inter-Item Correlation Matrix";
            t.headers = {"Item"};
            for (const auto& nm : names) t.headers.push_back(nm);
            for (std::size_t i = 0; i < k; ++i) {
                std::vector<CellValue> row = {cell_str(names[i])};
                for (std::size_t j = 0; j < k; ++j) {
                    row.push_back(cell_num(R(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j))));
                }
                t.rows.push_back(std::move(row));
            }
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("covariance")) {
            TableOutput t;
            t.key = "covariance";
            t.title = "Inter-Item Covariance Matrix";
            t.headers = {"Item"};
            for (const auto& nm : names) t.headers.push_back(nm);
            for (std::size_t i = 0; i < k; ++i) {
                std::vector<CellValue> row = {cell_str(names[i])};
                for (std::size_t j = 0; j < k; ++j) {
                    row.push_back(cell_num(S(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j))));
                }
                t.rows.push_back(std::move(row));
            }
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("heatmap")) {
            PlotSpec hm;
            hm.key = "heatmap";
            hm.title = "Inter-Item Correlation Heatmap";
            hm.kind = PlotKind::Heatmap;
            hm.row_labels = names;
            hm.col_labels = names;
            hm.matrix.resize(k, std::vector<double>(k, 0.0));
            for (std::size_t i = 0; i < k; ++i) {
                for (std::size_t j = 0; j < k; ++j) {
                    hm.matrix[i][j] = R(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
                }
            }
            out.plots.push_back(std::move(hm));
        }

        out.scalars = {
            {"n", static_cast<double>(n)},
            {"k", kd},
            {"cronbach_alpha", alpha},
            {"standardized_alpha", alpha_std},
            {"mean_inter_item_r", mean_r},
            {"scale_mean", total_mean},
            {"scale_variance", total_var}
        };
        out.analysis_summary =
            "Item Reliability (" + std::to_string(k) + " items, N=" + std::to_string(n) +
            "): Cronbach's alpha = " + fmt_num(alpha, 4) +
            ", Standardized alpha = " + fmt_num(alpha_std, 4) + ".";
        return out;
    }
};

// -----------------------------------------------------------------------------
// 22. SAMSIZE1 — Sample Size Determination (One Sample)
// -----------------------------------------------------------------------------
class SamSize1Procedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "SAMSIZE1",
            "Sample Size Determination (One Sample)",
            "Compare/Sample Size Determination/One Sample",
            "Compare",
            "Computes minimum sample size and exact power curve for one-sample tests of "
            "mean (t or z), proportion, or variance.",
            "Sample Size Determination (One Sample).md",
            {"sample size", "power", "one sample", "t-test", "proportion", "variance"},
            {"SAMPLE_SIZE_1"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override { return {}; }

    std::vector<OptionSpec> options() const override {
        return {
            {"TestType", "Parameter Type", OptionKind::Enum, "mean_t", 0.0, 0.0, false,
             {"mean_t", "mean_z", "proportion", "variance"}, "Parameter being tested"},
            {"Alpha", "Significance Level (alpha)", OptionKind::Double, 0.05, 0.0001, 0.5, true, {}, "Type I error rate"},
            {"Power", "Target Power (1 - beta)", OptionKind::Double, 0.80, 0.1, 0.999, true, {}, "Desired statistical power"},
            {"Delta", "Detectable Difference", OptionKind::Double, 0.5, 1e-6, 1e6, true, {}, "Difference from H0 to detect"},
            {"StdDev", "Std. Dev. (sigma)", OptionKind::Double, 1.0, 1e-6, 1e6, true, {}, "Population standard deviation"},
            {"P0", "Null Proportion (p0)", OptionKind::Double, 0.5, 0.001, 0.999, true, {}, "Null hypothesis proportion"},
            {"P1", "Alt. Proportion (p1)", OptionKind::Double, 0.65, 0.001, 0.999, true, {}, "Alternative proportion"},
            {"SigmaRatio", "Variance Ratio (s1^2/s0^2)", OptionKind::Double, 2.0, 0.01, 100.0, true, {}, "Ratio under H1"},
            {"Alternative", "Alternative", OptionKind::Enum, "two-sided", 0.0, 0.0, false,
             {"two-sided", "one-sided"}, "One- or two-sided test"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Required Sample Size", OutputKind::Table, true, {}},
            {"power_curve", "Power Curve", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        (void)databook;
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const std::string ttype = req.option_str("TestType", "mean_t");
        const double alpha = std::clamp(req.option_double("Alpha", 0.05), 1e-5, 0.5);
        const double target_pwr = std::clamp(req.option_double("Power", 0.80), 0.1, 0.999);
        const bool two_sided = (req.option_str("Alternative", "two-sided") != "one-sided");
        const double delta = std::max(std::abs(req.option_double("Delta", 0.5)), 1e-9);
        const double sigma = std::max(req.option_double("StdDev", 1.0), 1e-9);
        const double p0 = std::clamp(req.option_double("P0", 0.5), 1e-4, 1.0 - 1e-4);
        const double p1 = std::clamp(req.option_double("P1", 0.65), 1e-4, 1.0 - 1e-4);
        const double vr = std::max(req.option_double("SigmaRatio", 2.0), 1e-4);

        auto power_at = [&](int n) -> double {
            const double nd = static_cast<double>(n);
            if (ttype == "mean_t") {
                if (n < 2) return 0.0;
                const double df = nd - 1.0;
                const double ncp = (delta / sigma) * std::sqrt(nd);
                if (two_sided) {
                    const double tc = st::math::t_quantile(1.0 - alpha * 0.5, df);
                    return std::clamp((1.0 - nct_cdf_safe(tc, df, ncp)) + nct_cdf_safe(-tc, df, ncp), 0.0, 1.0);
                }
                const double tc = st::math::t_quantile(1.0 - alpha, df);
                return std::clamp(1.0 - nct_cdf_safe(tc, df, ncp), 0.0, 1.0);
            }
            if (ttype == "mean_z") {
                const double ncp = (delta / sigma) * std::sqrt(nd);
                if (two_sided) {
                    const double zc = st::math::normal_quantile(1.0 - alpha * 0.5);
                    return (1.0 - st::math::normal_cdf(zc - ncp)) + st::math::normal_cdf(-zc - ncp);
                }
                const double zc = st::math::normal_quantile(1.0 - alpha);
                return 1.0 - st::math::normal_cdf(zc - ncp);
            }
            if (ttype == "proportion") {
                const double sd0 = std::sqrt(p0 * (1.0 - p0) / nd);
                const double sd1 = std::sqrt(p1 * (1.0 - p1) / nd);
                const double d = std::abs(p1 - p0);
                const double zc = st::math::normal_quantile(1.0 - (two_sided ? alpha * 0.5 : alpha));
                return std::clamp(1.0 - st::math::normal_cdf((zc * sd0 - d) / sd1), 0.0, 1.0);
            }
            // variance
            if (n < 2) return 0.0;
            const double df = nd - 1.0;
            if (vr >= 1.0) {
                const double c_hi = st::math::chi2_quantile(1.0 - (two_sided ? alpha * 0.5 : alpha), df);
                return 1.0 - st::math::chi2_cdf(c_hi / vr, df);
            }
            const double c_lo = st::math::chi2_quantile(two_sided ? alpha * 0.5 : alpha, df);
            return st::math::chi2_cdf(c_lo / vr, df);
        };

        int n_req = 2;
        const int max_n = 1000000;
        while (n_req < max_n && power_at(n_req) < target_pwr) {
            n_req = (n_req < 200) ? (n_req + 1) : static_cast<int>(n_req * 1.05) + 1;
        }
        // Refine downward if jumped
        int lo = std::max(2, static_cast<int>(n_req / 1.06));
        int hi = n_req;
        while (lo < hi) {
            const int mid = lo + (hi - lo) / 2;
            if (power_at(mid) >= target_pwr) hi = mid;
            else lo = mid + 1;
        }
        n_req = lo;
        const double achieved_pwr = power_at(n_req);

        ProcedureOutput out;
        out.procedure_id = "SAMSIZE1";
        out.title = "Sample Size Determination (One Sample)";

        TableOutput t;
        t.key = "summary";
        t.title = "Sample Size Results (" + ttype + ")";
        t.headers = {"Parameter", "Value"};
        t.rows = {
            {cell_str("Test Type"), cell_str(ttype)},
            {cell_str("Alternative"), cell_str(two_sided ? "Two-sided" : "One-sided")},
            {cell_str("Alpha"), cell_num(alpha)},
            {cell_str("Target Power"), cell_num(target_pwr)},
            {cell_str("Required Sample Size (n)"), cell_int(n_req)},
            {cell_str("Achieved Power"), cell_num(achieved_pwr)}
        };
        out.tables.push_back(std::move(t));

        PlotSpec pc;
        pc.key = "power_curve";
        pc.title = "Power Curve (" + ttype + ")";
        pc.kind = PlotKind::Line;
        pc.x_label = "Sample Size (n)";
        pc.y_label = "Power";
        PlotSeries s;
        s.name = "Power";
        s.kind = PlotKind::Line;
        s.show_line = true;
        s.show_markers = false;
        s.color = "#2563EB";
        const int max_plot = std::max(n_req * 2, 20);
        const int step = std::max(1, max_plot / 80);
        for (int nv = 2; nv <= max_plot; nv += step) {
            s.x.push_back(static_cast<double>(nv));
            s.y.push_back(power_at(nv));
        }
        pc.series.push_back(std::move(s));
        pc.ref_lines.push_back({true, target_pwr, "Target Power", "#DC2626", "dash"});
        pc.ref_lines.push_back({false, static_cast<double>(n_req), "n = " + std::to_string(n_req), "#16A34A", "dot"});
        out.plots.push_back(std::move(pc));

        out.scalars = {
            {"required_n", static_cast<double>(n_req)},
            {"achieved_power", achieved_pwr},
            {"alpha", alpha}, {"target_power", target_pwr}
        };
        out.analysis_summary =
            "One-Sample Size (" + ttype + "): required n = " + std::to_string(n_req) +
            " (achieved power = " + fmt_num(achieved_pwr, 4) + ").";
        return out;
    }
};

// -----------------------------------------------------------------------------
// 23. SAMSIZE2 — Sample Size Determination (Two Samples)
// -----------------------------------------------------------------------------
class SamSize2Procedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "SAMSIZE2",
            "Sample Size Determination (Two Samples)",
            "Compare/Sample Size Determination/Two Samples",
            "Compare",
            "Computes minimum per-group sample sizes and exact power curve for two-sample tests "
            "of means (t or z), proportions, or Poisson rates.",
            "Sample Size Determination (Two Samples).md",
            {"sample size", "power", "two sample", "t-test", "proportion", "rate"},
            {"SAMPLE_SIZE_2"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override { return {}; }

    std::vector<OptionSpec> options() const override {
        return {
            {"TestType", "Parameter Type", OptionKind::Enum, "means_t", 0.0, 0.0, false,
             {"means_t", "means_z", "proportions", "rates"}, "Parameter being compared"},
            {"Alpha", "Significance Level (alpha)", OptionKind::Double, 0.05, 0.0001, 0.5, true, {}, "Type I error rate"},
            {"Power", "Target Power (1 - beta)", OptionKind::Double, 0.80, 0.1, 0.999, true, {}, "Desired statistical power"},
            {"Delta", "Detectable Difference", OptionKind::Double, 0.5, 1e-6, 1e6, true, {}, "Mean difference to detect"},
            {"StdDev", "Common Std. Dev. (sigma)", OptionKind::Double, 1.0, 1e-6, 1e6, true, {}, "Common population SD"},
            {"P1", "Proportion 1", OptionKind::Double, 0.5, 0.001, 0.999, true, {}, "Group 1 proportion"},
            {"P2", "Proportion 2", OptionKind::Double, 0.65, 0.001, 0.999, true, {}, "Group 2 proportion"},
            {"Rate1", "Rate 1", OptionKind::Double, 1.0, 1e-6, 1e6, true, {}, "Group 1 Poisson rate"},
            {"Rate2", "Rate 2", OptionKind::Double, 1.5, 1e-6, 1e6, true, {}, "Group 2 Poisson rate"},
            {"Ratio", "Allocation Ratio (n2/n1)", OptionKind::Double, 1.0, 0.1, 10.0, true, {}, "n2 / n1"},
            {"Alternative", "Alternative", OptionKind::Enum, "two-sided", 0.0, 0.0, false,
             {"two-sided", "one-sided"}, "One- or two-sided test"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Required Sample Sizes", OutputKind::Table, true, {}},
            {"power_curve", "Power Curve", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        (void)databook;
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const std::string ttype = req.option_str("TestType", "means_t");
        const double alpha = std::clamp(req.option_double("Alpha", 0.05), 1e-5, 0.5);
        const double target_pwr = std::clamp(req.option_double("Power", 0.80), 0.1, 0.999);
        const bool two_sided = (req.option_str("Alternative", "two-sided") != "one-sided");
        const double delta = std::max(std::abs(req.option_double("Delta", 0.5)), 1e-9);
        const double sigma = std::max(req.option_double("StdDev", 1.0), 1e-9);
        const double p1 = std::clamp(req.option_double("P1", 0.5), 1e-4, 1.0 - 1e-4);
        const double p2 = std::clamp(req.option_double("P2", 0.65), 1e-4, 1.0 - 1e-4);
        const double r1 = std::max(req.option_double("Rate1", 1.0), 1e-6);
        const double r2 = std::max(req.option_double("Rate2", 1.5), 1e-6);
        const double ratio = std::clamp(req.option_double("Ratio", 1.0), 0.1, 10.0);

        auto power_at = [&](int n1) -> double {
            const int n2 = std::max(2, static_cast<int>(std::ceil(static_cast<double>(n1) * ratio)));
            const double d1 = static_cast<double>(n1);
            const double d2 = static_cast<double>(n2);
            if (ttype == "means_t") {
                const double df = d1 + d2 - 2.0;
                const double se = sigma * std::sqrt(1.0 / d1 + 1.0 / d2);
                const double ncp = delta / se;
                if (two_sided) {
                    const double tc = st::math::t_quantile(1.0 - alpha * 0.5, df);
                    return std::clamp((1.0 - nct_cdf_safe(tc, df, ncp)) + nct_cdf_safe(-tc, df, ncp), 0.0, 1.0);
                }
                const double tc = st::math::t_quantile(1.0 - alpha, df);
                return std::clamp(1.0 - nct_cdf_safe(tc, df, ncp), 0.0, 1.0);
            }
            if (ttype == "means_z") {
                const double se = sigma * std::sqrt(1.0 / d1 + 1.0 / d2);
                const double ncp = delta / se;
                const double zc = st::math::normal_quantile(1.0 - (two_sided ? alpha * 0.5 : alpha));
                return std::clamp((1.0 - st::math::normal_cdf(zc - ncp)) +
                                  (two_sided ? st::math::normal_cdf(-zc - ncp) : 0.0), 0.0, 1.0);
            }
            if (ttype == "proportions") {
                const double pbar = (d1 * p1 + d2 * p2) / (d1 + d2);
                const double se0 = std::sqrt(pbar * (1.0 - pbar) * (1.0 / d1 + 1.0 / d2));
                const double se1 = std::sqrt(p1 * (1.0 - p1) / d1 + p2 * (1.0 - p2) / d2);
                const double zc = st::math::normal_quantile(1.0 - (two_sided ? alpha * 0.5 : alpha));
                return std::clamp(1.0 - st::math::normal_cdf((zc * se0 - std::abs(p1 - p2)) / se1), 0.0, 1.0);
            }
            // rates
            const double rbar = (d1 * r1 + d2 * r2) / (d1 + d2);
            const double se0 = std::sqrt(rbar * (1.0 / d1 + 1.0 / d2));
            const double se1 = std::sqrt(r1 / d1 + r2 / d2);
            const double zc = st::math::normal_quantile(1.0 - (two_sided ? alpha * 0.5 : alpha));
            return std::clamp(1.0 - st::math::normal_cdf((zc * se0 - std::abs(r1 - r2)) / se1), 0.0, 1.0);
        };

        int n1_req = 2;
        const int max_n = 500000;
        while (n1_req < max_n && power_at(n1_req) < target_pwr) {
            n1_req = (n1_req < 200) ? (n1_req + 1) : static_cast<int>(n1_req * 1.05) + 1;
        }
        int lo = std::max(2, static_cast<int>(n1_req / 1.06));
        int hi = n1_req;
        while (lo < hi) {
            const int mid = lo + (hi - lo) / 2;
            if (power_at(mid) >= target_pwr) hi = mid;
            else lo = mid + 1;
        }
        n1_req = lo;
        const int n2_req = std::max(2, static_cast<int>(std::ceil(static_cast<double>(n1_req) * ratio)));
        const double achieved_pwr = power_at(n1_req);

        ProcedureOutput out;
        out.procedure_id = "SAMSIZE2";
        out.title = "Sample Size Determination (Two Samples)";

        TableOutput t;
        t.key = "summary";
        t.title = "Two-Sample Size Results (" + ttype + ")";
        t.headers = {"Parameter", "Value"};
        t.rows = {
            {cell_str("Test Type"), cell_str(ttype)},
            {cell_str("Alpha"), cell_num(alpha)},
            {cell_str("Target Power"), cell_num(target_pwr)},
            {cell_str("Allocation Ratio (n2/n1)"), cell_num(ratio)},
            {cell_str("Required n1"), cell_int(n1_req)},
            {cell_str("Required n2"), cell_int(n2_req)},
            {cell_str("Total N (n1 + n2)"), cell_int(n1_req + n2_req)},
            {cell_str("Achieved Power"), cell_num(achieved_pwr)}
        };
        out.tables.push_back(std::move(t));

        PlotSpec pc;
        pc.key = "power_curve";
        pc.title = "Two-Sample Power Curve (" + ttype + ")";
        pc.kind = PlotKind::Line;
        pc.x_label = "Sample Size n1";
        pc.y_label = "Power";
        PlotSeries s;
        s.name = "Power";
        s.kind = PlotKind::Line;
        s.show_line = true;
        s.show_markers = false;
        s.color = "#2563EB";
        const int max_plot = std::max(n1_req * 2, 20);
        const int step = std::max(1, max_plot / 80);
        for (int nv = 2; nv <= max_plot; nv += step) {
            s.x.push_back(static_cast<double>(nv));
            s.y.push_back(power_at(nv));
        }
        pc.series.push_back(std::move(s));
        pc.ref_lines.push_back({true, target_pwr, "Target Power", "#DC2626", "dash"});
        pc.ref_lines.push_back({false, static_cast<double>(n1_req), "n1 = " + std::to_string(n1_req), "#16A34A", "dot"});
        out.plots.push_back(std::move(pc));

        out.scalars = {
            {"required_n1", static_cast<double>(n1_req)},
            {"required_n2", static_cast<double>(n2_req)},
            {"total_n", static_cast<double>(n1_req + n2_req)},
            {"achieved_power", achieved_pwr}
        };
        out.analysis_summary =
            "Two-Sample Size (" + ttype + "): n1 = " + std::to_string(n1_req) +
            ", n2 = " + std::to_string(n2_req) + " (total " + std::to_string(n1_req + n2_req) +
            ", achieved power = " + fmt_num(achieved_pwr, 4) + ").";
        return out;
    }
};

// -----------------------------------------------------------------------------
// 24. SAMSIZECAP — Sample Size Determination (Capability Indices)
// -----------------------------------------------------------------------------
class SamSizeCapProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "SAMSIZECAP",
            "Sample Size Determination (Capability Indices)",
            "Compare/Sample Size Determination/Capability Indices",
            "Compare",
            "Determines the minimum sample size needed to estimate a process capability index "
            "(Cpk, Ppk, Cp, Pp) to a desired confidence interval precision (half-width).",
            "Sample Size Determination (Capability Indices).md",
            {"sample size", "capability", "cpk", "cp", "ppk", "precision"},
            {"SAMPLE_SIZE_CAP"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override { return {}; }

    std::vector<OptionSpec> options() const override {
        return {
            {"Index", "Capability Index", OptionKind::Enum, "Cpk", 0.0, 0.0, false,
             {"Cpk", "Ppk", "Cp", "Pp"}, "Index to estimate"},
            {"ExpectedValue", "Expected Index Value", OptionKind::Double, 1.33, 0.1, 10.0, true, {}, "Anticipated index value"},
            {"Margin", "Desired Half-Width (Margin of Error)", OptionKind::Double, 0.2, 0.005, 5.0, true, {}, "Max CI half-width"},
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.99, true, {}, "CI confidence level"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Sample Size Results", OutputKind::Table, true, {}},
            {"precision_curve", "CI Half-Width vs Sample Size", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        (void)databook;
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const std::string idx = req.option_str("Index", "Cpk");
        const double cap = std::max(req.option_double("ExpectedValue", 1.33), 0.1);
        const double margin = std::max(req.option_double("Margin", 0.2), 1e-4);
        const double conf_pct = get_confidence_pct(req);
        const double alpha = 1.0 - conf_pct / 100.0;
        const double zc = st::math::normal_quantile(1.0 - alpha * 0.5);
        const bool is_cp = (idx == "Cp" || idx == "Pp");

        auto half_width_at = [&](int n) -> double {
            if (n < 3) return 1e9;
            const double df = static_cast<double>(n - 1);
            if (is_cp) {
                const double c_lo = st::math::chi2_quantile(alpha * 0.5, df);
                const double c_hi = st::math::chi2_quantile(1.0 - alpha * 0.5, df);
                const double hi = cap * std::sqrt(c_hi / df);
                const double lo = cap * std::sqrt(c_lo / df);
                return 0.5 * (hi - lo);
            }
            // Bissell / Zhang-Stenback-Ward asymptotic SE for Cpk / Ppk
            const double se = std::sqrt(1.0 / (9.0 * static_cast<double>(n)) + (cap * cap) / (2.0 * df));
            return zc * se;
        };

        int n_req = 5;
        while (n_req < 200000 && half_width_at(n_req) > margin) ++n_req;
        const double achieved_hw = half_width_at(n_req);

        ProcedureOutput out;
        out.procedure_id = "SAMSIZECAP";
        out.title = "Sample Size Determination (Capability Index: " + idx + ")";

        TableOutput t;
        t.key = "summary";
        t.title = "Capability Sample Size Summary";
        t.headers = {"Parameter", "Value"};
        t.rows = {
            {cell_str("Index"), cell_str(idx)},
            {cell_str("Expected " + idx), cell_num(cap)},
            {cell_str("Confidence Level (%)"), cell_num(conf_pct)},
            {cell_str("Target Half-Width"), cell_num(margin)},
            {cell_str("Required Sample Size (n)"), cell_int(n_req)},
            {cell_str("Achieved Half-Width"), cell_num(achieved_hw)},
            {cell_str("Expected CI"), cell_str("[" + fmt_num(cap - achieved_hw, 4) + ", " + fmt_num(cap + achieved_hw, 4) + "]")}
        };
        out.tables.push_back(std::move(t));

        PlotSpec pc;
        pc.key = "precision_curve";
        pc.title = idx + " CI Half-Width vs Sample Size";
        pc.kind = PlotKind::Line;
        pc.x_label = "Sample Size (n)";
        pc.y_label = "CI Half-Width";
        PlotSeries s;
        s.name = "Half-Width";
        s.kind = PlotKind::Line;
        s.show_line = true;
        s.color = "#2563EB";
        const int max_plot = std::max(n_req * 2, 30);
        const int step = std::max(1, max_plot / 60);
        for (int nv = 10; nv <= max_plot; nv += step) {
            s.x.push_back(static_cast<double>(nv));
            s.y.push_back(half_width_at(nv));
        }
        pc.series.push_back(std::move(s));
        pc.ref_lines.push_back({true, margin, "Target = " + fmt_num(margin, 3), "#DC2626", "dash"});
        pc.ref_lines.push_back({false, static_cast<double>(n_req), "n = " + std::to_string(n_req), "#16A34A", "dot"});
        out.plots.push_back(std::move(pc));

        out.scalars = {
            {"required_n", static_cast<double>(n_req)},
            {"achieved_half_width", achieved_hw},
            {"expected_index", cap},
            {"margin", margin}
        };
        out.analysis_summary =
            "Capability Sample Size (" + idx + " = " + fmt_num(cap, 3) + ", margin +/-" +
            fmt_num(margin, 3) + "): required n = " + std::to_string(n_req) + ".";
        return out;
    }
};

// -----------------------------------------------------------------------------
// 25. SAMSIZETOL — Sample Size Determination (Tolerance Limits)
// -----------------------------------------------------------------------------
class SamSizeTolProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "SAMSIZETOL",
            "Sample Size Determination (Tolerance Limits)",
            "Compare/Sample Size Determination/Tolerance Limits",
            "Compare",
            "Determines minimum sample size for nonparametric (Wilks order statistics) and "
            "parametric normal tolerance intervals achieving target coverage and confidence.",
            "Sample Size Determination (Tolerance Limits).md",
            {"sample size", "tolerance limits", "wilks", "coverage", "confidence"},
            {"SAMPLE_SIZE_TOL"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override { return {}; }

    std::vector<OptionSpec> options() const override {
        return {
            {"Distribution", "Method / Distribution", OptionKind::Enum, "nonparametric", 0.0, 0.0, false,
             {"nonparametric", "normal"}, "Tolerance limit method"},
            {"Coverage", "Population Coverage (p)", OptionKind::Double, 0.95, 0.5, 0.9999, true, {}, "Proportion of population covered"},
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.99, true, {}, "Confidence level"},
            {"Sided", "Sides", OptionKind::Enum, "two-sided", 0.0, 0.0, false,
             {"two-sided", "one-sided"}, "One-sided or two-sided tolerance interval"},
            {"TargetK", "Target Normal k-Factor", OptionKind::Double, 2.5, 1.0, 10.0, true, {},
             "Desired tolerance factor k (for normal method)"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Required Sample Size", OutputKind::Table, true, {}},
            {"curve", "Confidence / k-Factor vs Sample Size", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        (void)databook;
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const std::string method = req.option_str("Distribution", "nonparametric");
        const double p = std::clamp(req.option_double("Coverage", 0.95), 0.5, 0.9999);
        const double conf_pct = get_confidence_pct(req);
        const double conf = conf_pct / 100.0;
        const bool two_sided = (req.option_str("Sided", "two-sided") != "one-sided");

        ProcedureOutput out;
        out.procedure_id = "SAMSIZETOL";
        out.title = "Sample Size Determination (Tolerance Limits)";

        if (method == "nonparametric") {
            auto np_conf = [&](int n) -> double {
                const double nd = static_cast<double>(n);
                if (two_sided) {
                    if (n < 2) return 0.0;
                    const double tail = std::pow(p, nd) + nd * (1.0 - p) * std::pow(p, nd - 1.0);
                    return std::clamp(1.0 - tail, 0.0, 1.0);
                }
                return std::clamp(1.0 - std::pow(p, nd), 0.0, 1.0);
            };
            int n_req = two_sided ? 2 : 1;
            while (n_req < 500000 && np_conf(n_req) < conf) ++n_req;
            const double ach = np_conf(n_req);

            TableOutput t;
            t.key = "summary";
            t.title = "Nonparametric (Wilks) Tolerance Limit Sample Size";
            t.headers = {"Parameter", "Value"};
            t.rows = {
                {cell_str("Method"), cell_str("Nonparametric (min/max order statistics)")},
                {cell_str("Type"), cell_str(two_sided ? "Two-sided" : "One-sided")},
                {cell_str("Coverage (p)"), cell_num(p)},
                {cell_str("Target Confidence (%)"), cell_num(conf_pct)},
                {cell_str("Required Sample Size (n)"), cell_int(n_req)},
                {cell_str("Achieved Confidence (%)"), cell_num(ach * 100.0)}
            };
            out.tables.push_back(std::move(t));

            PlotSpec pl;
            pl.key = "curve";
            pl.title = "Achieved Confidence vs Sample Size";
            pl.kind = PlotKind::Line;
            pl.x_label = "Sample Size (n)";
            pl.y_label = "Confidence (%)";
            PlotSeries s;
            s.name = "Confidence";
            s.kind = PlotKind::Line;
            s.show_line = true;
            s.color = "#2563EB";
            const int max_p = std::max(n_req * 2, 20);
            const int step = std::max(1, max_p / 60);
            for (int nv = 2; nv <= max_p; nv += step) {
                s.x.push_back(static_cast<double>(nv));
                s.y.push_back(np_conf(nv) * 100.0);
            }
            pl.series.push_back(std::move(s));
            pl.ref_lines.push_back({true, conf_pct, "Target", "#DC2626", "dash"});
            pl.ref_lines.push_back({false, static_cast<double>(n_req), "n = " + std::to_string(n_req), "#16A34A", "dot"});
            out.plots.push_back(std::move(pl));

            out.scalars = {
                {"required_n", static_cast<double>(n_req)},
                {"achieved_confidence", ach * 100.0},
                {"coverage", p}
            };
            out.analysis_summary =
                "Nonparametric Tolerance Sample Size (" + fmt_num(p * 100.0, 4) + "% coverage, " +
                fmt_num(conf_pct, 4) + "% confidence): n = " + std::to_string(n_req) + ".";
            return out;
        }

        // Normal parametric tolerance factor k(n)
        const double k_inf = two_sided ? st::math::normal_quantile(0.5 + 0.5 * p) : st::math::normal_quantile(p);
        const double target_k = std::max(req.option_double("TargetK", k_inf * 1.25), k_inf + 1e-4);
        auto k_at = [&](int n) -> double {
            const double nd = static_cast<double>(n);
            const double df = nd - 1.0;
            if (two_sided) {
                // Howe's approximation
                const double z = st::math::normal_quantile(0.5 + 0.5 * p);
                const double c = st::math::chi2_quantile(1.0 - conf, df);
                return z * std::sqrt(df * (1.0 + 1.0 / nd) / c);
            }
            const double z = st::math::normal_quantile(p);
            return nct_quantile_safe(conf, df, z * std::sqrt(nd)) / std::sqrt(nd);
        };

        int n_req = 3;
        while (n_req < 500000 && k_at(n_req) > target_k) ++n_req;
        const double ach_k = k_at(n_req);

        TableOutput t;
        t.key = "summary";
        t.title = "Parametric Normal Tolerance Limit Sample Size";
        t.headers = {"Parameter", "Value"};
        t.rows = {
            {cell_str("Method"), cell_str(two_sided ? "Normal Two-Sided (Howe)" : "Normal One-Sided (exact nct)")},
            {cell_str("Coverage (p)"), cell_num(p)},
            {cell_str("Confidence Level (%)"), cell_num(conf_pct)},
            {cell_str("Asymptotic k (n -> inf)"), cell_num(k_inf)},
            {cell_str("Target k-Factor"), cell_num(target_k)},
            {cell_str("Required Sample Size (n)"), cell_int(n_req)},
            {cell_str("Achieved k-Factor"), cell_num(ach_k)}
        };
        out.tables.push_back(std::move(t));

        PlotSpec pl;
        pl.key = "curve";
        pl.title = "Normal Tolerance Factor k vs Sample Size";
        pl.kind = PlotKind::Line;
        pl.x_label = "Sample Size (n)";
        pl.y_label = "k-Factor";
        PlotSeries s;
        s.name = "k(n)";
        s.kind = PlotKind::Line;
        s.show_line = true;
        s.color = "#2563EB";
        const int max_p = std::max(n_req * 2, 30);
        const int step = std::max(1, max_p / 60);
        for (int nv = 5; nv <= max_p; nv += step) {
            s.x.push_back(static_cast<double>(nv));
            s.y.push_back(k_at(nv));
        }
        pl.series.push_back(std::move(s));
        pl.ref_lines.push_back({true, target_k, "Target k", "#DC2626", "dash"});
        pl.ref_lines.push_back({true, k_inf, "k_inf", "#64748B", "dot"});
        out.plots.push_back(std::move(pl));

        out.scalars = {
            {"required_n", static_cast<double>(n_req)},
            {"achieved_k", ach_k},
            {"k_inf", k_inf},
            {"coverage", p}
        };
        out.analysis_summary =
            "Normal Tolerance Sample Size (k <= " + fmt_num(target_k, 4) + "): n = " +
            std::to_string(n_req) + " (achieved k = " + fmt_num(ach_k, 4) + ").";
        return out;
    }
};

}  // namespace

void register_compare_misc(ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<MedianPolishProcedure>());
    registry.register_procedure(std::make_shared<ItemReliabilityProcedure>());
    registry.register_procedure(std::make_shared<SamSize1Procedure>());
    registry.register_procedure(std::make_shared<SamSize2Procedure>());
    registry.register_procedure(std::make_shared<SamSizeCapProcedure>());
    registry.register_procedure(std::make_shared<SamSizeTolProcedure>());
}

}  // namespace st::proc::detail
