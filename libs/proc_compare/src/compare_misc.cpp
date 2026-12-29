// =============================================================================
//  compare_misc.cpp — MEDIANPOLISH, ITEMRELIABILITY, SAMSIZE1, SAMSIZE2,
//                     SAMSIZECAP, SAMSIZETOL
// =============================================================================

#include "compare_common.hpp"
#include "compare_power.hpp"
#include "compare_tolerance.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace st::proc::cmp_detail {
namespace {

using namespace st::engine;

// Two series ("power against n") share this chart: one curve, the target and the answer.
struct CurveText {
    std::string key, title, x_label, y_label, series;
};

template <class Fn>
PlotSpec sample_size_curve(const CurveText& text, int first, int last, int points, double target,
                           const std::string& target_label, int n_req, const std::string& n_name, Fn value) {
    PlotSpec pc;
    pc.key = text.key;
    pc.title = text.title;
    pc.kind = PlotKind::Line;
    pc.x_label = text.x_label;
    pc.y_label = text.y_label;
    PlotSeries s;
    s.name = text.series;
    s.kind = PlotKind::Line;
    s.show_line = true;
    s.show_markers = false;
    s.color = "#2563EB";
    const int step = std::max(1, last / points);
    for (int n = first; n <= last; n += step) {
        s.x.push_back(static_cast<double>(n));
        s.y.push_back(value(n));
    }
    pc.series.push_back(std::move(s));
    pc.ref_lines.push_back({true, target, target_label, "#DC2626", "dash"});
    pc.ref_lines.push_back({false, static_cast<double>(n_req), n_name + " = " + std::to_string(n_req), "#16A34A", "dot"});
    return pc;
}

// How the sample size is found: by the power of a test, by the width of a confidence interval, or given.
std::vector<OptionSpec> control_options() {
    return {
        {"Control", "Control", OptionKind::Enum, "power", 0.0, 0.0, false,
         {"power", "absolute_error", "relative_error", "sample_size"},
         "power: detect a difference; absolute_error / relative_error: the two-sided 100(1-alpha)% confidence limits stay "
         "within this distance of the estimate; sample_size: power of a given sample size"},
        {"AbsoluteError", "Absolute Error (+/-)", OptionKind::Double, nullptr, 1e-12, 1e12, true, {},
         "Largest distance between the estimate and either confidence limit (needed for absolute_error)"},
        {"RelativeError", "Relative Error (+/- %)", OptionKind::Double, 10.0, 1e-6, 1e6, true, {},
         "The same distance as a percentage of the hypothesized value"},
        {"SampleSize", "Sample Size", OptionKind::Int, 30, 2.0, 1000000.0, true, {}, "Given sample size (first or each sample)"}
    };
}

// Result of the two confidence interval modes. sizes: table rows; scalars: the same numbers by key.
template <class Fn>
ProcedureOutput interval_output(const ProcedureRequest& req, const std::pair<std::string, std::string>& id_title,
                                const std::string& parameter, double alpha, double width, double achieved,
                                const std::vector<std::pair<std::string, int>>& sizes,
                                const std::vector<std::pair<std::string, int>>& scalars, Fn deviation,
                                const std::string& note = {}) {
    ProcedureOutput out;
    out.procedure_id = id_title.first;
    out.title = id_title.second;
    const std::string level = fmt_num(100.0 * (1.0 - alpha), 5) + "% confidence interval";
    if (req.output_enabled("summary")) {
        TableOutput t;
        t.key = "summary";
        t.title = "Sample Size for a " + level + " (" + parameter + ")";
        t.headers = {"Parameter", "Value"};
        t.rows = {
            {cell_str("Parameter to be Estimated"), cell_str(parameter)},
            {cell_str("Alpha"), cell_num(alpha)},
            {cell_str("Largest Error Allowed (+/-)"), cell_num(width)}
        };
        for (const auto& [name, n] : sizes) t.rows.push_back({cell_str(name), cell_int(n)});
        t.rows.push_back({cell_str("Achieved Error (+/-)"), cell_num(achieved)});
        t.footnotes.push_back("The error is the larger distance from the estimate to a confidence limit. The interval is two-sided.");
        if (!note.empty()) t.footnotes.push_back(note);
        out.tables.push_back(std::move(t));
    }
    if (req.output_enabled("power_curve")) {
        const int n = scalars.front().second;
        out.plots.push_back(sample_size_curve({"power_curve", "Error of the " + level + " (" + parameter + ")",
                                               scalars.size() > 1 ? "Sample Size n1" : "Sample Size (n)", "Error (+/-)", "Error"},
                                              std::max(2, n / 4), std::max(n * 2, 20), 80, width, "Largest error allowed", n,
                                              scalars.size() > 1 ? "n1" : "n", deviation));
    }
    for (const auto& [name, n] : scalars) out.scalars[name] = static_cast<double>(n);
    out.scalars["alpha"] = alpha;
    out.scalars["allowed_error"] = width;
    out.scalars["achieved_error"] = achieved;
    out.analysis_summary = out.title + ": n = " + std::to_string(scalars.front().second) + " keeps the " + level + " for the " +
                           parameter + " within +/- " + fmt_num(width) + ".";
    return out;
}

struct SizeControl {
    std::string mode;
    double width{0.0};  // for the two confidence interval modes
    [[nodiscard]] bool interval() const { return mode == "absolute_error" || mode == "relative_error"; }
};

// reference: the hypothesized value a relative error refers to; reference_name tells the user where it comes from.
st::core::Result<SizeControl> read_control(const ProcedureRequest& req, double reference, const std::string& reference_name) {
    using st::core::ErrorCode;
    using st::core::make_error;
    auto mode = choice_option(req, "Control", "power", {"power", "absolute_error", "relative_error", "sample_size"});
    if (!mode) return mode.error();
    SizeControl out;
    out.mode = *mode;
    if (out.mode == "absolute_error") {
        if (!option_given(req, "AbsoluteError")) return make_error(ErrorCode::InvalidArgument, "AbsoluteError is not set");
        out.width = req.option_double("AbsoluteError", 0.0);
    } else if (out.mode == "relative_error") {
        if (!std::isfinite(reference) || reference == 0.0) {
            return make_error(ErrorCode::InvalidArgument, "A relative error needs " + reference_name + ", and it must not be 0");
        }
        out.width = req.option_double("RelativeError", 10.0) / 100.0 * std::abs(reference);
    }
    if (out.interval() && !(out.width > 0.0 && std::isfinite(out.width))) {
        return make_error(ErrorCode::InvalidArgument, "The error must be more than 0");
    }
    return out;
}

// The power of an exact test zigzags with n, so scan upwards from safely below the normal approximation.
template <class Pred>
st::core::Result<int> scan_n(double approx_n, int cap, st::core::JobContext& job, Pred ok) {
    int n = static_cast<int>(std::clamp(approx_n - 10.0 * std::sqrt(approx_n) - 20.0, 1.0, static_cast<double>(cap)));
    for (; n <= cap; ++n) {
        if (n % 64 == 0 && job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        if (ok(n)) return n;
    }
    return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                "The required sample size is more than " + std::to_string(cap) +
                                ". Relax the target or look for a larger difference.");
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
            if (!rlname.empty() && !rlcol) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Column not found: " + rlname);
            }
            std::vector<std::size_t> used;
            for (std::size_t r = 0; r < nrows; ++r) {
                if (!req.is_row_excluded(r)) used.push_back(r);
            }
            mat.resize(static_cast<Eigen::Index>(used.size()), static_cast<Eigen::Index>(cols.size()));
            for (std::size_t i = 0; i < used.size(); ++i) {
                const std::size_t r = used[i];
                row_labels.push_back(rlcol && !rlcol->is_missing(r) ? format_factor_value(*rlcol, r) : ("R" + std::to_string(r + 1)));
                for (std::size_t c = 0; c < cols.size(); ++c) {
                    mat(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(c)) = cols[c]->as_double(r);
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
                if (!cells.emplace(std::make_pair(rk, ck), yv).second) {
                    return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                                "Row '" + rk + "', column '" + ck +
                                                "' has more than one value. Median polish needs one value per cell.");
                }
            }
            row_labels = sorted_levels({rset.begin(), rset.end()});
            col_labels = sorted_levels({cset.begin(), cset.end()});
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

        // Rows and columns without any data have no effect to estimate.
        auto has_data = [](const auto& v) {
            return std::any_of(v.begin(), v.end(), [](double x) { return st::core::is_finite_data(x); });
        };
        std::vector<Eigen::Index> keep_r, keep_c;
        for (Eigen::Index i = 0; i < mat.rows(); ++i) if (has_data(mat.row(i))) keep_r.push_back(i);
        for (Eigen::Index j = 0; j < mat.cols(); ++j) if (has_data(mat.col(j))) keep_c.push_back(j);
        const std::size_t n_empty = row_labels.size() - keep_r.size() + col_labels.size() - keep_c.size();
        if (n_empty > 0) {
            std::vector<std::string> rl, cl;
            for (Eigen::Index i : keep_r) rl.push_back(row_labels[static_cast<std::size_t>(i)]);
            for (Eigen::Index j : keep_c) cl.push_back(col_labels[static_cast<std::size_t>(j)]);
            row_labels = std::move(rl);
            col_labels = std::move(cl);
            mat = Eigen::MatrixXd(mat(keep_r, keep_c));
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
        if (n_empty > 0) out.warnings.push_back(std::to_string(n_empty) + " row(s) or column(s) without data were left out.");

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

    std::vector<OptionSpec> options() const override {
        return {
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.99, true, {},
             "Confidence level of the lower bound for alpha"}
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
        Eigen::MatrixXd R = st::math::correlation_matrix(M);
        // An item with no variation has no correlation with anything: blank, not 0.
        std::vector<bool> constant(k, false);
        Eigen::MatrixXd R_known = R;
        for (std::size_t j = 0; j < k; ++j) {
            const Eigen::Index ji = static_cast<Eigen::Index>(j);
            constant[j] = S(ji, ji) * static_cast<double>(n - 1) <= ss_noise(static_cast<double>(n), M.col(ji).cwiseAbs().maxCoeff());
            if (!constant[j]) continue;
            R.row(ji).setConstant(kNaN);
            R.col(ji).setConstant(kNaN);
            R_known.row(ji).setZero();
            R_known.col(ji).setZero();
            R_known(ji, ji) = 1.0;
        }

        double sum_item_var = S.trace();
        const double kd = static_cast<double>(k);
        const double noise = ss_noise(static_cast<double>(n), M.cwiseAbs().maxCoeff() * kd);
        const bool scale_varies = total_var * static_cast<double>(n - 1) > noise;
        const double alpha = scale_varies ? (kd / (kd - 1.0)) * (1.0 - sum_item_var / total_var) : kNaN;
        const double conf_pct = get_confidence_pct(req);
        const double alpha_lower = 1.0 - (1.0 - alpha) * st::math::f_quantile(conf_pct / 100.0, static_cast<double>(n - 1),
                                                                              static_cast<double>(n - 1) * (kd - 1.0));

        double sum_off_r = 0.0;
        for (std::size_t i = 0; i < k; ++i) {
            for (std::size_t j = 0; j < k; ++j) {
                if (i != j) sum_off_r += R(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
            }
        }
        const double mean_r = sum_off_r / (kd * (kd - 1.0));
        const double denom_std = 1.0 + (kd - 1.0) * mean_r;
        const double alpha_std = (std::abs(denom_std) > 1e-12) ? (kd * mean_r) / denom_std : kNaN;

        // SMC via pseudoinverse of correlation matrix
        const Eigen::MatrixXd R_inv = R_known.completeOrthogonalDecomposition().pseudoInverse();

        ProcedureOutput out;
        out.procedure_id = "ITEMRELIABILITY";
        out.title = "Item Reliability Analysis (Cronbach's Alpha)";
        if (std::find(constant.begin(), constant.end(), true) != constant.end()) {
            out.warnings.push_back("Items with the same value for every case have no correlations; those entries are blank.");
        }

        if (req.output_enabled("summary")) {
            TableOutput t;
            t.key = "summary";
            t.title = "Reliability Statistics";
            t.headers = {"Metric", "Value"};
            t.rows = {
                {cell_str("Number of Cases"), cell_int(static_cast<int64_t>(n))},
                {cell_str("Number of Items"), cell_int(static_cast<int64_t>(k))},
                {cell_str("Cronbach's Alpha"), cell_num(alpha)},
                {cell_str(fmt_num(conf_pct, 4) + "% Lower Confidence Bound for Alpha"), cell_num(alpha_lower)},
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
                const double r_it = (!constant[j] && rest_var > 0.0) ? cov_jr / std::sqrt(v_j * rest_var) : kNaN;
                const double smc = constant[j] ? kNaN : (R_inv(ji, ji) > 1e-12) ? std::clamp(1.0 - 1.0 / R_inv(ji, ji), 0.0, 1.0) : 0.0;
                double a_del = kNaN;  // needs at least two remaining items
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
            {"alpha_lower_bound", alpha_lower},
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
            "mean (t or z), proportion (exact binomial), variance, or Poisson rate (exact).",
            "Sample Size Determination (One Sample).md",
            {"sample size", "power", "one sample", "t-test", "proportion", "variance"},
            {"SAMPLE_SIZE_1"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override { return {}; }

    std::vector<OptionSpec> options() const override {
        std::vector<OptionSpec> out = {
            {"TestType", "Parameter Type", OptionKind::Enum, "mean_t", 0.0, 0.0, false,
             {"mean_t", "mean_z", "proportion", "variance", "rate"}, "Parameter being tested"},
            {"Alpha", "Significance Level (alpha)", OptionKind::Double, 0.05, 0.0001, 0.5, true, {}, "Type I error rate"},
            {"Power", "Target Power (1 - beta)", OptionKind::Double, 0.80, 0.1, 0.999, true, {}, "Desired statistical power"},
            {"Delta", "Detectable Difference", OptionKind::Double, 0.5, 1e-6, 1e6, true, {}, "Difference from H0 to detect"},
            {"StdDev", "Std. Dev. (sigma)", OptionKind::Double, 1.0, 1e-6, 1e6, true, {}, "Population standard deviation"},
            {"P0", "Null Proportion (p0)", OptionKind::Double, 0.5, 0.001, 0.999, true, {}, "Null hypothesis proportion"},
            {"P1", "Alt. Proportion (p1)", OptionKind::Double, 0.65, 0.001, 0.999, true, {}, "Alternative proportion"},
            {"Rate0", "Null Rate", OptionKind::Double, 1.0, 1e-6, 1e6, true, {}, "Null hypothesis Poisson rate per unit"},
            {"Rate1", "Alt. Rate", OptionKind::Double, 1.5, 1e-6, 1e6, true, {}, "Alternative Poisson rate per unit"},
            {"SigmaRatio", "Variance Ratio (s1^2/s0^2)", OptionKind::Double, 2.0, 0.01, 100.0, true, {}, "Ratio under H1"},
            {"Alternative", "Alternative", OptionKind::Enum, "two-sided", 0.0, 0.0, false,
             {"two-sided", "one-sided"}, "One- or two-sided test"},
            {"Mean", "Hypothesized Mean", OptionKind::Double, nullptr, 0.0, 0.0, false, {}, "Needed only for the relative error of a mean"}
        };
        const auto more = control_options();
        out.insert(out.end(), more.begin(), more.end());
        return out;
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
        const auto type_res = choice_option(req, "TestType", "mean_t", {"mean_t", "mean_z", "proportion", "variance", "rate"});
        if (!type_res) return type_res.error();
        const std::string ttype = *type_res;
        const auto alt_res = choice_option(req, "Alternative", "two-sided", {"two-sided", "one-sided"});
        if (!alt_res) return alt_res.error();
        const double alpha = std::clamp(req.option_double("Alpha", 0.05), 1e-5, 0.5);
        const double target_pwr = std::clamp(req.option_double("Power", 0.80), 0.1, 0.999);
        const bool two_sided = (*alt_res == "two-sided");
        const double delta = std::abs(req.option_double("Delta", 0.5));
        const double sigma = req.option_double("StdDev", 1.0);
        if (!(sigma > 0.0)) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "StdDev must be more than 0");
        const double p0 = std::clamp(req.option_double("P0", 0.5), 1e-4, 1.0 - 1e-4);
        const double p1 = std::clamp(req.option_double("P1", 0.65), 1e-4, 1.0 - 1e-4);
        const double vr = std::max(req.option_double("SigmaRatio", 2.0), 1e-4);
        const double rate0 = std::max(req.option_double("Rate0", 1.0), 1e-9);
        const double rate1 = std::max(req.option_double("Rate1", 1.5), 1e-9);
        const double effect = (ttype == "proportion") ? p1 - p0 : (ttype == "rate") ? rate1 - rate0
                              : (ttype == "variance") ? vr - 1.0 : delta;
        const bool is_mean = ttype == "mean_t" || ttype == "mean_z";
        const double reference = is_mean ? (option_given(req, "Mean") ? req.option_double("Mean", 0.0) : kNaN)
                                 : (ttype == "proportion") ? p0 : (ttype == "rate") ? rate0 : sigma;
        const auto control = read_control(req, reference, "the hypothesized value (option Mean)");
        if (!control) return control.error();
        const Tail up = two_sided ? Tail::TwoSided : Tail::Greater;
        const Tail down = two_sided ? Tail::TwoSided : Tail::Less;
        if (effect == 0.0 && !control->interval()) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "The alternative equals the null hypothesis, so there is no difference to detect");
        }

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
                return binomial_power(nd, p0, p1, alpha, p1 > p0 ? up : down);
            }
            if (ttype == "rate") {
                return poisson_power(nd * rate0, nd * rate1, alpha, rate1 > rate0 ? up : down);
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

        const int max_n = 1000000;
        if (control->interval()) {
            // Larger of the two distances from the estimate to its confidence limits
            auto deviation = [&](int n) -> double {
                const double nd = static_cast<double>(n);
                if (is_mean) {
                    const double crit = (ttype == "mean_z") ? st::math::normal_quantile(1.0 - alpha * 0.5)
                                                            : st::math::t_quantile(1.0 - alpha * 0.5, nd - 1.0);
                    return crit * sigma / std::sqrt(nd);
                }
                if (ttype == "proportion") {
                    const double lo = st::math::beta_quantile(alpha * 0.5, nd * p0, nd * (1.0 - p0) + 1.0);
                    const double hi = st::math::beta_quantile(1.0 - alpha * 0.5, nd * p0 + 1.0, nd * (1.0 - p0));
                    return std::max(p0 - lo, hi - p0);
                }
                if (ttype == "rate") {
                    const double lo = st::math::chi2_quantile(alpha * 0.5, 2.0 * nd * rate0) / (2.0 * nd);
                    const double hi = st::math::chi2_quantile(1.0 - alpha * 0.5, 2.0 * (nd * rate0 + 1.0)) / (2.0 * nd);
                    return std::max(rate0 - lo, hi - rate0);
                }
                const double lo = sigma * std::sqrt((nd - 1.0) / st::math::chi2_quantile(1.0 - alpha * 0.5, nd - 1.0));
                const double hi = sigma * std::sqrt((nd - 1.0) / st::math::chi2_quantile(alpha * 0.5, nd - 1.0));
                return std::max(sigma - lo, hi - sigma);
            };
            const std::string parameter = is_mean ? "mean" : (ttype == "variance") ? "standard deviation" : ttype;
            const auto n_ci = smallest_n(2, max_n, job, [&](int n) { return deviation(n) <= control->width; });
            if (!n_ci) return n_ci.error();
            return interval_output(req, {"SAMSIZE1", "Sample Size Determination (One Sample)"}, parameter, alpha, control->width,
                                   deviation(*n_ci), {{"Required Sample Size (n)", *n_ci}}, {{"required_n", *n_ci}}, deviation);
        }
        auto enough = [&](int n) { return power_at(n) >= target_pwr; };
        st::core::Result<int> found = 0;
        if (control->mode == "sample_size") {
            found = static_cast<int>(std::clamp<std::int64_t>(req.option_int("SampleSize", 30), 2, max_n));
        } else if (ttype == "proportion" || ttype == "rate") {
            const double zsum0 = st::math::normal_quantile(1.0 - (two_sided ? alpha * 0.5 : alpha));
            const double zsum1 = st::math::normal_quantile(target_pwr);
            const double v0 = (ttype == "rate") ? rate0 : p0 * (1.0 - p0);
            const double v1 = (ttype == "rate") ? rate1 : p1 * (1.0 - p1);
            const double root = std::max(0.0, (zsum0 * std::sqrt(v0) + zsum1 * std::sqrt(v1)) / std::abs(effect));
            found = scan_n(root * root, max_n, job, enough);
        } else {
            found = smallest_n(2, max_n, job, enough);
        }
        if (!found) return found.error();
        const int n_req = *found;
        const double achieved_pwr = power_at(n_req);

        const bool given = control->mode == "sample_size";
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
            {cell_str("Target Power"), given ? cell_blank() : cell_num(target_pwr)},
            {cell_str(given ? "Given Sample Size (n)" : "Required Sample Size (n)"), cell_int(n_req)},
            {cell_str("Achieved Power"), cell_num(achieved_pwr)}
        };
        if (req.output_enabled("summary")) out.tables.push_back(std::move(t));
        if (req.output_enabled("power_curve")) {
            out.plots.push_back(sample_size_curve({"power_curve", "Power Curve (" + ttype + ")", "Sample Size (n)", "Power", "Power"},
                                                  2, std::max(n_req * 2, 20), 80, target_pwr, "Target Power", n_req, "n", power_at));
        }

        out.scalars = {
            {"required_n", static_cast<double>(n_req)},
            {"achieved_power", achieved_pwr},
            {"alpha", alpha}, {"target_power", target_pwr}
        };
        out.analysis_summary =
            "One-Sample Size (" + ttype + "): " + (given ? "given" : "required") + " n = " + std::to_string(n_req) +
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
            "of means (t or z), standard deviations, proportions, or Poisson rates, and for the F-test of several means; "
            "or sizes that keep a confidence interval within a given error.",
            "Sample Size Determination (Two Samples).md",
            {"sample size", "power", "two sample", "t-test", "proportion", "rate"},
            {"SAMPLE_SIZE_2"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override { return {}; }

    std::vector<OptionSpec> options() const override {
        std::vector<OptionSpec> out = {
            {"TestType", "Parameter Type", OptionKind::Enum, "means_t", 0.0, 0.0, false,
             {"means_t", "means_z", "sigmas", "proportions", "rates", "k_means"},
             "Parameter being compared; k_means compares several means with equal sample sizes"},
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
             {"two-sided", "one-sided"}, "One- or two-sided test"},
            {"SigmaRatio", "Ratio of Std. Deviations (s1/s2)", OptionKind::Double, 1.5, 0.01, 100.0, true, {},
             "For sigmas: ratio to detect, or the hypothesized ratio when a confidence interval is controlled"},
            {"NumMeans", "Number of Means", OptionKind::Int, 3, 2.0, 100.0, true, {}, "For k_means: number of groups"}
        };
        const auto more = control_options();
        out.insert(out.end(), more.begin(), more.end());
        return out;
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
        const auto type_res = choice_option(req, "TestType", "means_t", {"means_t", "means_z", "sigmas", "proportions", "rates", "k_means"});
        if (!type_res) return type_res.error();
        const std::string ttype = *type_res;
        const auto alt_res = choice_option(req, "Alternative", "two-sided", {"two-sided", "one-sided"});
        if (!alt_res) return alt_res.error();
        const double alpha = std::clamp(req.option_double("Alpha", 0.05), 1e-5, 0.5);
        const double target_pwr = std::clamp(req.option_double("Power", 0.80), 0.1, 0.999);
        const bool two_sided = (*alt_res == "two-sided");
        const double delta = std::abs(req.option_double("Delta", 0.5));
        const double sigma = req.option_double("StdDev", 1.0);
        if (!(sigma > 0.0)) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "StdDev must be more than 0");
        const double p1 = std::clamp(req.option_double("P1", 0.5), 1e-4, 1.0 - 1e-4);
        const double p2 = std::clamp(req.option_double("P2", 0.65), 1e-4, 1.0 - 1e-4);
        const double r1 = std::max(req.option_double("Rate1", 1.0), 1e-6);
        const double r2 = std::max(req.option_double("Rate2", 1.5), 1e-6);
        const double ratio = std::clamp(req.option_double("Ratio", 1.0), 0.1, 10.0);

        const double sd_ratio = std::clamp(req.option_double("SigmaRatio", 1.5), 0.01, 100.0);
        const int k_groups = static_cast<int>(std::clamp<std::int64_t>(req.option_int("NumMeans", 3), 2, 100));
        const bool several = ttype == "k_means";
        const double effect = (ttype == "proportions") ? p1 - p2 : (ttype == "rates") ? r1 - r2
                              : (ttype == "sigmas") ? sd_ratio - 1.0 : delta;
        const auto control = read_control(req, ttype == "sigmas" ? sd_ratio : effect, "a hypothesized difference between the populations");
        if (!control) return control.error();
        auto second_size = [&](int n1) {
            return several ? n1 : std::max(2, static_cast<int>(std::ceil(static_cast<double>(n1) * ratio)));
        };

        if (control->interval()) {
            // Larger of the two distances from the estimate to its confidence limits
            const double z = st::math::normal_quantile(1.0 - alpha * 0.5);
            auto deviation = [&](int n1) -> double {
                const double d1 = static_cast<double>(n1);
                const double d2 = static_cast<double>(second_size(n1));
                if (several) {  // Tukey's T for all pairs of means
                    return studentized_range_quantile(1.0 - alpha, k_groups, k_groups * (d1 - 1.0)) * sigma / std::sqrt(d1);
                }
                if (ttype == "means_t") {
                    return st::math::t_quantile(1.0 - alpha * 0.5, d1 + d2 - 2.0) * sigma * std::sqrt(1.0 / d1 + 1.0 / d2);
                }
                if (ttype == "means_z") return z * sigma * std::sqrt(1.0 / d1 + 1.0 / d2);
                if (ttype == "proportions") return z * std::sqrt(p1 * (1.0 - p1) / d1 + p2 * (1.0 - p2) / d2);
                if (ttype == "rates") return z * std::sqrt(r1 / d1 + r2 / d2);
                const double f_lo = st::math::f_quantile(1.0 - alpha * 0.5, d1 - 1.0, d2 - 1.0);
                const double f_hi = st::math::f_quantile(1.0 - alpha * 0.5, d2 - 1.0, d1 - 1.0);
                return sd_ratio * std::max(1.0 - 1.0 / std::sqrt(f_lo), std::sqrt(f_hi) - 1.0);
            };
            const auto n_ci = smallest_n(2, 1000000, job, [&](int n) { return deviation(n) <= control->width; });
            if (!n_ci) return n_ci.error();
            const std::string parameter = several ? "differences between " + std::to_string(k_groups) + " means"
                                          : (ttype == "sigmas") ? "ratio of standard deviations"
                                          : (ttype == "proportions" || ttype == "rates") ? "difference between " + ttype
                                                                                         : "difference between means";
            const int n2 = second_size(*n_ci);
            const int total = several ? k_groups * *n_ci : *n_ci + n2;
            std::vector<std::pair<std::string, int>> sizes = {{"Required n1", *n_ci}, {"Required n2", n2}, {"Total N (n1 + n2)", total}};
            if (several) sizes = {{"Required n per Group", *n_ci}, {"Total N", total}};
            return interval_output(req, {"SAMSIZE2", "Sample Size Determination (Two Samples)"}, parameter, alpha, control->width,
                                   deviation(*n_ci), sizes, {{"required_n1", *n_ci}, {"required_n2", n2}, {"total_n", total}}, deviation,
                                   several ? "Tukey's method: the intervals for all pairs of means hold together." : "");
        }

        auto power_at = [&](int n1) -> double {
            const int n2 = second_size(n1);
            const double d1 = static_cast<double>(n1);
            const double d2 = static_cast<double>(n2);
            if (several) {  // the two most different means are delta apart, the others lie halfway
                const double k = static_cast<double>(k_groups);
                return anova_power(d1 * delta * delta / (2.0 * sigma * sigma), k - 1.0, k * (d1 - 1.0), alpha);
            }
            if (ttype == "sigmas") {
                const Tail tail = two_sided ? Tail::TwoSided : (sd_ratio > 1.0 ? Tail::Greater : Tail::Less);
                return f_test_power(sd_ratio * sd_ratio, d1 - 1.0, d2 - 1.0, alpha, tail);
            }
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

        if (effect == 0.0) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "The two populations are the same, so there is no difference to detect");
        }
        const bool given = control->mode == "sample_size";
        st::core::Result<int> found = static_cast<int>(std::clamp<std::int64_t>(req.option_int("SampleSize", 30), 2, 1000000));
        if (!given) found = smallest_n(2, 1000000, job, [&](int n) { return power_at(n) >= target_pwr; });
        if (!found) return found.error();
        const int n1_req = *found;
        const int n2_req = second_size(n1_req);
        const int total = several ? k_groups * n1_req : n1_req + n2_req;
        const std::string status = given ? "Given" : "Required";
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
            {cell_str("Target Power"), given ? cell_blank() : cell_num(target_pwr)},
            {cell_str("Allocation Ratio (n2/n1)"), cell_num(several ? 1.0 : ratio)},
            {cell_str(status + " n1"), cell_int(n1_req)},
            {cell_str(status + " n2"), cell_int(n2_req)},
            {cell_str(several ? "Total N (" + std::to_string(k_groups) + " groups)" : "Total N (n1 + n2)"), cell_int(total)},
            {cell_str("Achieved Power"), cell_num(achieved_pwr)}
        };
        if (several) {
            t.footnotes.push_back("Power of the F-test when the largest difference between two of the " + std::to_string(k_groups) +
                                  " means is " + fmt_num(delta) + ". Every group has the same size.");
        }
        if (req.output_enabled("summary")) out.tables.push_back(std::move(t));
        if (req.output_enabled("power_curve")) {
            out.plots.push_back(sample_size_curve({"power_curve", "Two-Sample Power Curve (" + ttype + ")", "Sample Size n1", "Power", "Power"},
                                                  2, std::max(n1_req * 2, 20), 80, target_pwr, "Target Power", n1_req, "n1", power_at));
        }

        out.scalars = {
            {"required_n1", static_cast<double>(n1_req)},
            {"required_n2", static_cast<double>(n2_req)},
            {"total_n", static_cast<double>(total)},
            {"achieved_power", achieved_pwr}
        };
        out.analysis_summary =
            "Two-Sample Size (" + ttype + "): n1 = " + std::to_string(n1_req) +
            ", n2 = " + std::to_string(n2_req) + " (total " + std::to_string(total) +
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
            "(Cpk, Ppk, Cp, Pp, Cpm) so that the lower confidence bound is within a given percentage of the estimate.",
            "Sample Size Determination (Capability Indices).md",
            {"sample size", "capability", "cpk", "cp", "ppk", "precision"},
            {"SAMPLE_SIZE_CAP"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override { return {}; }

    std::vector<OptionSpec> options() const override {
        return {
            {"Index", "Capability Index", OptionKind::Enum, "Cpk", 0.0, 0.0, false,
             {"Cpk", "Ppk", "Cp", "Pp", "Cpm"}, "Index to estimate"},
            {"ExpectedValue", "Expected Index Value", OptionKind::Double, 1.33, 0.1, 10.0, true, {}, "Anticipated index value (matters for Cpk and Ppk)"},
            {"RelativeError", "Relative Error (%)", OptionKind::Double, 10.0, 0.1, 99.0, true, {},
             "Largest allowed distance of the lower confidence bound below the estimate"},
            {"MeanMinusTarget", "Mean Minus Target (in sigmas)", OptionKind::Double, 0.0, -10.0, 10.0, true, {},
             "Anticipated (mean - target) / sigma, for Cpm"},
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.99, true, {}, "Confidence level of the lower bound"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Sample Size Results", OutputKind::Table, true, {}},
            {"precision_curve", "Lower Bound vs Sample Size", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        (void)databook;
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const auto idx_res = choice_option(req, "Index", "Cpk", {"Cpk", "Ppk", "Cp", "Pp", "Cpm"});
        if (!idx_res) return idx_res.error();
        const std::string idx = *idx_res;
        const double cap = req.option_double("ExpectedValue", 1.33);
        const double rel_err = req.option_double("RelativeError", 10.0);
        const double shift = req.option_double("MeanMinusTarget", 0.0);
        const double conf_pct = get_confidence_pct(req);
        const double alpha = 1.0 - conf_pct / 100.0;
        if (!(cap > 0.0) || !(rel_err > 0.0 && rel_err < 100.0)) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "ExpectedValue must be positive and RelativeError between 0 and 100");
        }

        // Lower confidence bound divided by the estimate
        auto bound_ratio = [&](int n) -> double {
            const double nd = static_cast<double>(n);
            const double df = nd - 1.0;
            if (idx == "Cpm") {
                const double lambda = nd * shift * shift;
                const double f = (nd + lambda) * (nd + lambda) / (nd + 2.0 * lambda);
                return std::sqrt(nd * st::math::chi2_quantile(alpha, f) / (df * f));
            }
            if (idx == "Cp" || idx == "Pp") return std::sqrt(st::math::chi2_quantile(alpha, df) / df);
            return 1.0 - st::math::normal_quantile(1.0 - alpha) *
                             std::sqrt(1.0 / (9.0 * nd * cap * cap) + 1.0 / (2.0 * df));
        };
        const double target = 1.0 - rel_err / 100.0;
        const auto found = smallest_n(5, 10000000, job, [&](int n) { return bound_ratio(n) >= target; });
        if (!found) return found.error();
        const int n_req = *found;
        const double ratio = bound_ratio(n_req);

        ProcedureOutput out;
        out.procedure_id = "SAMSIZECAP";
        out.title = "Sample Size Determination (Capability Index: " + idx + ")";
        if (req.output_enabled("summary")) {
            TableOutput t;
            t.key = "summary";
            t.title = "Capability Sample Size Summary";
            t.headers = {"Parameter", "Value"};
            t.rows = {
                {cell_str("Index"), cell_str(idx)},
                {cell_str("Expected " + idx), cell_num(cap)},
                {cell_str("Confidence Level (%)"), cell_num(conf_pct)},
                {cell_str("Relative Error (%)"), cell_num(rel_err)},
                {cell_str("Required Sample Size (n)"), cell_int(n_req)},
                {cell_str("Lower Confidence Bound"), cell_num(cap * ratio)},
                {cell_str("Achieved Relative Error (%)"), cell_num(100.0 * (1.0 - ratio))}
            };
            if (idx == "Cpm") t.rows.push_back({cell_str("Mean Minus Target (sigmas)"), cell_num(shift)});
            out.tables.push_back(std::move(t));
        }
        if (req.output_enabled("precision_curve")) {
            out.plots.push_back(sample_size_curve(
                {"precision_curve", idx + " Lower Confidence Bound vs Sample Size", "Sample Size (n)", "Lower Confidence Bound", "Lower Bound"},
                5, std::max(n_req * 2, 30), 60, cap * target, "Target", n_req, "n", [&](int n) { return cap * bound_ratio(n); }));
        }
        out.scalars = {
            {"required_n", static_cast<double>(n_req)}, {"expected_index", cap}, {"relative_error", rel_err},
            {"lower_bound", cap * ratio}, {"achieved_relative_error", 100.0 * (1.0 - ratio)}
        };
        out.analysis_summary =
            "Capability Sample Size: with n = " + std::to_string(n_req) + ", the " + fmt_num(conf_pct, 4) +
            "% lower confidence bound for " + idx + " is no more than " + fmt_num(rel_err, 4) + "% below an estimate of " +
            fmt_num(cap, 4) + ".";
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
            "parametric tolerance limits (normal and 11 other distributions) achieving target coverage and confidence.",
            "Sample Size Determination (Tolerance Limits).md",
            {"sample size", "tolerance limits", "wilks", "coverage", "confidence"},
            {"SAMPLE_SIZE_TOL"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override { return {}; }

    std::vector<OptionSpec> options() const override {
        return {
            {"Distribution", "Method / Distribution", OptionKind::Enum, "nonparametric", 0.0, 0.0, false,
             distributions(), "Assumed distribution. All but nonparametric and normal need specification limits"},
            {"Coverage", "Population Coverage (p)", OptionKind::Double, 0.95, 0.5, 0.9999, true, {}, "Proportion of population covered"},
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.99, true, {}, "Confidence level"},
            {"Sided", "Sides", OptionKind::Enum, "two-sided", 0.0, 0.0, false,
             {"two-sided", "one-sided"}, "One-sided or two-sided tolerance interval"},
            {"TargetK", "Target Normal k-Factor", OptionKind::Double, nullptr, 0.0, 100.0, true, {},
             "Largest acceptable tolerance factor k (normal method). Automatic: 25% above the limit for a very large sample"},
            {"LowerSpec", "Lower Specification Limit", OptionKind::Double, nullptr, 0.0, 0.0, false, {},
             "Choose n so that the tolerance limits fall inside the specification limits"},
            {"UpperSpec", "Upper Specification Limit", OptionKind::Double, nullptr, 0.0, 0.0, false, {}, "See LowerSpec"},
            {"Mean", "Anticipated Mean", OptionKind::Double, 0.0, 0.0, 0.0, false, {},
             "Used with specification limits. Lognormal: mean of the logarithms; normal after transformation: mean of the transformed values"},
            {"StdDev", "Anticipated Std. Dev.", OptionKind::Double, 1.0, 1e-300, 1e300, true, {}, "Standard deviation that belongs to Mean"},
            {"Location", "Location (Mode)", OptionKind::Double, 0.0, 0.0, 0.0, false, {}, "Cauchy, extreme value: mode; Laplace: mean"},
            {"Scale", "Scale", OptionKind::Double, 1.0, 1e-300, 1e300, true, {},
             "Cauchy, Laplace, extreme value, gamma, Weibull: scale; exponential: mean distance from the threshold"},
            {"Shape", "Shape", OptionKind::Double, 1.0, 1e-3, 1e6, true, {}, "Gamma, Weibull, Pareto"},
            {"Threshold", "Threshold", OptionKind::Double, nullptr, 0.0, 0.0, false, {},
             "Smallest possible value of a lognormal, Weibull, exponential, gamma (automatic: 0) or Pareto variable (automatic: 1); "
             "for normal after transformation, the T in (X + T)^Power"},
            {"Power", "Power", OptionKind::Double, 1.0, -10.0, 10.0, true, {}, "Normal after transformation: (X + Threshold)^Power is normal"},
            {"InclusionPct", "Inclusion Probability (%)", OptionKind::Double, 90.0, 1.0, 99.99, true, {},
             "Probability that the tolerance limits fall inside the specification limits"},
            {"Trials", "Number of Trials", OptionKind::Int, 10000, 100, 1000000, true, {},
             "Samples per sample size for the distributions that are simulated (Cauchy, extreme value, gamma, Laplace, Weibull)"},
            {"MaxN", "Maximum n", OptionKind::Int, nullptr, 5, 1000000, true, {}, "Largest n to consider with specification limits. Automatic: 30000, normal 1000000"},
            {"Seed", "Random Seed", OptionKind::Int, 42, 0, 2147483647, true, {}, "Seed of the simulation"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Required Sample Size", OutputKind::Table, true, {}},
            {"tolerance_plot", "Tolerance Plot (with specification limits)", OutputKind::Plot, true, {}},
            {"curve", "Confidence / k-Factor vs Sample Size", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        (void)databook;
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const auto method_res = choice_option(req, "Distribution", "nonparametric", distributions());
        if (!method_res) return method_res.error();
        const std::string method = *method_res;
        const auto side_res = choice_option(req, "Sided", "two-sided", {"two-sided", "one-sided"});
        if (!side_res) return side_res.error();
        const double p = std::clamp(req.option_double("Coverage", 0.95), 0.5, 0.9999);
        const double conf_pct = get_confidence_pct(req);
        const double conf = conf_pct / 100.0;
        const bool two_sided = (*side_res == "two-sided");

        ProcedureOutput out;
        out.procedure_id = "SAMSIZETOL";
        out.title = "Sample Size Determination (Tolerance Limits)";

        const bool has_lower = option_given(req, "LowerSpec");
        const bool has_upper = option_given(req, "UpperSpec");
        if (method == "nonparametric" && (has_lower || has_upper)) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "LowerSpec and UpperSpec cannot be used with nonparametric limits");
        }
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
            const auto found = smallest_n(two_sided ? 2 : 1, 10000000, job, [&](int n) { return np_conf(n) >= conf; });
            if (!found) return found.error();
            const int n_req = *found;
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
            if (req.output_enabled("summary")) out.tables.push_back(std::move(t));
            if (req.output_enabled("curve")) {
                out.plots.push_back(sample_size_curve(
                    {"curve", "Achieved Confidence vs Sample Size", "Sample Size (n)", "Confidence (%)", "Confidence"},
                    2, std::max(n_req * 2, 20), 60, conf_pct, "Target", n_req, "n", [&](int n) { return np_conf(n) * 100.0; }));
            }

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

        if (method != "normal") return for_distribution(req, job, std::move(out), method, two_sided, p, conf);

        // Normal parametric tolerance factor k(n)
        const double k_inf = two_sided ? st::math::normal_quantile(0.5 + 0.5 * p) : st::math::normal_quantile(p);
        auto k_at = [&](int n) -> double { return two_sided ? howe_factor(p, conf, n) : one_sided_factor(k_inf, conf, n); };

        const int max_n = has_lower || has_upper ? req.option_int("MaxN", 1000000) : 1000000;
        if (has_lower || has_upper) {
            const double mu = req.option_double("Mean", 0.0);
            const double sigma = req.option_double("StdDev", 1.0);
            const double lsl = req.option_double("LowerSpec", 0.0);
            const double usl = req.option_double("UpperSpec", 0.0);
            const double want = req.option_double("InclusionPct", 90.0);
            using st::core::ErrorCode;
            using st::core::make_error;
            if (!(sigma > 0.0)) return make_error(ErrorCode::InvalidArgument, "StdDev must be more than 0");
            if (two_sided != (has_lower && has_upper)) {
                return make_error(ErrorCode::InvalidArgument, two_sided ? "Two-sided limits need both LowerSpec and UpperSpec"
                                                                        : "One-sided limits need either LowerSpec or UpperSpec, not both");
            }
            const double room_lo = has_lower ? (mu - lsl) / sigma : kInf;
            const double room_hi = has_upper ? (usl - mu) / sigma : kInf;
            if (std::min(room_lo, room_hi) <= k_inf) {
                return make_error(ErrorCode::InvalidArgument,
                                  "No sample size is large enough: the specification limits are closer to the mean than " +
                                  fmt_num(k_inf, 4) + " standard deviations");
            }
            // P(mean - k s >= LSL and mean + k s <= USL), integrated over the distribution of s
            auto inclusion = [&](int n) {
                const double k = k_at(n);
                const double root_n = std::sqrt(static_cast<double>(n));
                std::vector<double> s, w;
                sd_ratio_nodes(static_cast<double>(n) - 1.0, s, w, (room_lo + room_hi) / (2.0 * k));
                double total = 0.0;
                for (std::size_t i = 0; i < s.size(); ++i) {
                    const double top = has_upper ? st::math::normal_cdf(root_n * (room_hi - k * s[i])) : 1.0;
                    const double bottom = has_lower ? st::math::normal_cdf(-root_n * (room_lo - k * s[i])) : 0.0;
                    total += w[i] * std::max(0.0, top - bottom);
                }
                return 100.0 * total;
            };
            const auto found = smallest_n(3, max_n, job, [&](int n) { return inclusion(n) >= want; });
            if (!found) return found.error();
            const int n_req = *found;
            const double ach = inclusion(n_req);
            if (req.output_enabled("summary")) {
                TableOutput t;
                t.key = "summary";
                t.title = "Normal Tolerance Limits Inside Specification Limits";
                t.headers = {"Parameter", "Value"};
                t.rows = {
                    {cell_str("Coverage (p)"), cell_num(p)},
                    {cell_str("Confidence Level (%)"), cell_num(conf_pct)},
                    {cell_str("Specification Limits"), cell_str((has_lower ? fmt_num(lsl) : "none") + " to " + (has_upper ? fmt_num(usl) : "none"))},
                    {cell_str("Anticipated Mean"), cell_num(mu)},
                    {cell_str("Anticipated Std. Dev."), cell_num(sigma)},
                    {cell_str("Target Inclusion Probability (%)"), cell_num(want)},
                    {cell_str("Required Sample Size (n)"), cell_int(n_req)},
                    {cell_str("Achieved Inclusion Probability (%)"), cell_num(ach)},
                    {cell_str("k-Factor"), cell_num(k_at(n_req))},
                    {cell_str("Lower Tolerance Limit"), cell_num(has_lower ? mu - k_at(n_req) * sigma : kNaN)},
                    {cell_str("Upper Tolerance Limit"), cell_num(has_upper ? mu + k_at(n_req) * sigma : kNaN)}
                };
                t.footnotes.push_back("The tolerance limits are those of a sample whose mean and standard deviation equal the anticipated ones.");
                t.footnotes.push_back("The inclusion probability is computed by numerical integration, not simulation.");
                out.tables.push_back(std::move(t));
            }
            const double tol_lo = has_lower ? mu - k_at(n_req) * sigma : kNaN, tol_hi = has_upper ? mu + k_at(n_req) * sigma : kNaN;
            if (req.output_enabled("tolerance_plot")) {
                out.plots.push_back(tolerance_plot("Normal distribution (n = " + std::to_string(n_req) + ")", mu - 5.0 * sigma, mu + 5.0 * sigma, tol_lo, tol_hi,
                                                   has_lower ? lsl : kNaN, has_upper ? usl : kNaN, [&](double x) { return st::math::normal_pdf(x, mu, sigma); }));
            }
            if (req.output_enabled("curve")) {
                out.plots.push_back(sample_size_curve(
                    {"curve", "Inclusion Probability vs Sample Size", "Sample Size (n)", "Inclusion Probability (%)", "Inclusion"},
                    3, std::max(n_req * 2, 30), 60, want, "Target", n_req, "n", inclusion));
            }
            out.scalars = {{"required_n", static_cast<double>(n_req)}, {"achieved_inclusion", ach},
                           {"achieved_k", k_at(n_req)}, {"k_inf", k_inf}, {"coverage", p}};
            if (has_lower) out.scalars["lower_limit"] = tol_lo;
            if (has_upper) out.scalars["upper_limit"] = tol_hi;
            out.analysis_summary = "Normal Tolerance Sample Size: n = " + std::to_string(n_req) + " gives a " +
                                   fmt_num(ach, 4) + "% chance that the tolerance limits fall inside the specification limits.";
            return out;
        }

        const double target_k = req.option_double("TargetK", std::max(1.25 * k_inf, k_inf + 0.1));
        if (!(target_k > k_inf)) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "TargetK must be more than " + fmt_num(k_inf, 5) +
                                        ", the factor for an unlimited sample at this coverage");
        }
        const auto found = smallest_n(3, max_n, job, [&](int n) { return k_at(n) <= target_k; });
        if (!found) return found.error();
        const int n_req = *found;
        const double ach_k = k_at(n_req);

        if (req.output_enabled("summary")) {
            TableOutput t;
            t.key = "summary";
            t.title = "Parametric Normal Tolerance Limit Sample Size";
            t.headers = {"Parameter", "Value"};
            t.rows = {
                {cell_str("Method"), cell_str(two_sided ? "Normal Two-Sided (Howe)" : "Normal One-Sided (exact)")},
                {cell_str("Coverage (p)"), cell_num(p)},
                {cell_str("Confidence Level (%)"), cell_num(conf_pct)},
                {cell_str("Asymptotic k (n -> inf)"), cell_num(k_inf)},
                {cell_str("Target k-Factor"), cell_num(target_k)},
                {cell_str("Required Sample Size (n)"), cell_int(n_req)},
                {cell_str("Achieved k-Factor"), cell_num(ach_k)}
            };
            out.tables.push_back(std::move(t));
        }
        if (req.output_enabled("curve")) {
            auto pl = sample_size_curve(
                {"curve", "Normal Tolerance Factor k vs Sample Size", "Sample Size (n)", "k-Factor", "k(n)"},
                5, std::max(n_req * 2, 30), 60, target_k, "Target k", n_req, "n", k_at);
            pl.ref_lines.push_back({true, k_inf, "k_inf", "#64748B", "dot"});
            out.plots.push_back(std::move(pl));
        }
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

private:
    static const std::vector<std::string>& distributions() {
        static const std::vector<std::string> d = [] {
            std::vector<std::string> v = {"nonparametric", "normal"};
            v.insert(v.end(), tolerance_distributions().begin(), tolerance_distributions().end());
            return v;
        }();
        return d;
    }

    template <class Pdf>
    static PlotSpec tolerance_plot(const std::string& title, double from, double to, double lower, double upper, double lsl, double usl, Pdf pdf) {
        PlotSpec plot;
        plot.key = "tolerance_plot";
        plot.title = "Tolerance Plot";
        plot.subtitle = title;
        plot.kind = PlotKind::Line;
        plot.x_label = "X";
        plot.y_label = "Density";
        PlotSeries s;
        s.name = "Assumed distribution";
        s.kind = PlotKind::Line;
        s.color = "#2563EB";
        s.show_line = true;
        s.show_markers = false;
        for (int i = 0; i <= 200; ++i) {
            const double x = from + (to - from) * i / 200.0;
            const double y = pdf(x);
            if (!std::isfinite(y)) continue;
            s.x.push_back(x);
            s.y.push_back(y);
        }
        plot.series.push_back(std::move(s));
        for (const auto& [value, name, color] : {std::tuple{lower, "Lower tolerance limit", "#16A34A"}, std::tuple{upper, "Upper tolerance limit", "#16A34A"},
                                                 std::tuple{lsl, "LSL", "#DC2626"}, std::tuple{usl, "USL", "#DC2626"}}) {
            if (std::isfinite(value)) plot.ref_lines.push_back({false, value, name, color, "dash"});
        }
        return plot;
    }

    static st::core::Result<ProcedureOutput> for_distribution(const ProcedureRequest& req, st::core::JobContext& job, ProcedureOutput out,
                                                              const std::string& method, bool two_sided, double coverage, double conf) {
        using st::core::ErrorCode;
        using st::core::make_error;
        ToleranceProblem t;
        t.distribution = method;
        t.two_sided = two_sided;
        t.lower = option_given(req, "LowerSpec");
        t.upper = option_given(req, "UpperSpec");
        t.coverage = coverage;
        t.conf = conf;
        if (option_given(req, "TargetK")) return make_error(ErrorCode::InvalidArgument, "TargetK needs Distribution = normal; use LowerSpec and UpperSpec");
        if (!t.lower && !t.upper) return make_error(ErrorCode::InvalidArgument, "Distribution = " + method + " needs specification limits (LowerSpec, UpperSpec)");
        if (two_sided != (t.lower && t.upper)) {
            return make_error(ErrorCode::InvalidArgument, two_sided ? "Two-sided limits need both LowerSpec and UpperSpec"
                                                                    : "One-sided limits need either LowerSpec or UpperSpec, not both");
        }
        if (t.lower) t.lsl = req.option_double("LowerSpec", 0.0);
        if (t.upper) t.usl = req.option_double("UpperSpec", 0.0);
        t.mean = req.option_double("Mean", 0.0);
        t.sd = req.option_double("StdDev", 1.0);
        t.location = req.option_double("Location", 0.0);
        t.scale = req.option_double("Scale", 1.0);
        t.shape = req.option_double("Shape", 1.0);
        t.threshold = req.option_double("Threshold", method == "pareto" ? 1.0 : 0.0);
        t.power = req.option_double("Power", 1.0);
        const int trials = req.option_int("Trials", 10000);
        const int max_n = req.option_int("MaxN", 30000);
        const auto made = make_tolerance_model(t, trials, static_cast<std::uint64_t>(req.option_int("Seed", 42)));
        if (!made) return made.error();
        const ToleranceModel& model = **made;

        const auto show = [&](std::pair<double, double> l) {
            return t.lower && t.upper ? fmt_num(l.first) + " to " + fmt_num(l.second) : fmt_num(t.lower ? l.first : l.second);
        };
        const auto best = model.limits(kInf);
        if ((t.lower && !(best.first > t.lsl)) || (t.upper && !(best.second < t.usl))) {
            return make_error(ErrorCode::InvalidArgument, "No sample size is large enough: even an unlimited sample gives tolerance limits of " + show(best) +
                                                              ", which are not inside the specification limits");
        }
        const double want = req.option_double("InclusionPct", 90.0) / 100.0;
        // The number of steps is not known, so each takes a quarter of what is left of the first 80%.
        double done = 0.0;
        const auto enough = [&](int n) {
            const ProgressSpan span{done, done + 0.25 * (0.8 - done)};
            done = span.to;
            return model.inclusion(n, want, job, span).probability >= want;
        };
        // Doubling, then bisection. A simulated probability cannot tell sample sizes apart that differ by much less than
        // 1%, so there the search stops at that resolution.
        int below = 4, n_req = 5;
        while (!enough(n_req)) {
            if (n_req >= max_n) {
                return make_error(ErrorCode::InvalidArgument, "The desired inclusion percentage is not reached with n = " + std::to_string(max_n) + " (" +
                                                                  fmt_num(100.0 * model.inclusion(max_n, want, job).probability, 4) +
                                                                  "%). Raise MaxN, widen the specification limits or lower the target.");
            }
            below = n_req;
            n_req = std::min(max_n, 2 * n_req);
        }
        while (n_req - below > (model.simulated() ? std::max(1, n_req / 500) : 1)) {
            const int mid = below + (n_req - below) / 2;
            (enough(mid) ? n_req : below) = mid;
        }
        const auto achieved = model.inclusion(n_req, -1.0, job, {done, 0.85});
        const auto actual = model.simulated_confidence(n_req, job, {0.85, 0.9});
        const bool short_of = actual.probability >= 0.0 && actual.probability + 3.0 * actual.std_error < conf;
        const std::string shortfall = "The formula for " + method + " limits is a large-sample approximation. With n = " + std::to_string(n_req) +
                                      " the limits hold the wanted part of the population in only " + fmt_num(100.0 * actual.probability, 3) +
                                      "% of simulated samples, not " + fmt_num(100.0 * conf, 5) + "%.";
        if (short_of) out.warnings.push_back(shortfall);
        const auto limits = model.limits(n_req);

        if (req.output_enabled("summary")) {
            TableOutput tab;
            tab.key = "summary";
            tab.title = "Tolerance Limits Inside Specification Limits";
            tab.headers = {"Parameter", "Value"};
            tab.rows = {{cell_str("Distribution"), cell_str(method)}, {cell_str("Coverage (p)"), cell_num(coverage)}, {cell_str("Confidence Level (%)"), cell_num(100.0 * conf)}};
            const auto add = [&](const char* name, double v) { tab.rows.push_back({cell_str(name), cell_num(v)}); };
            const bool logs = method == "lognormal", power = method == "normal after transformation", pareto = method == "pareto";
            if (logs || power) {
                add(logs ? "Mean of the Logarithms" : "Mean of the Transformed Values", t.mean);
                add(logs ? "Std. Dev. of the Logarithms" : "Std. Dev. of the Transformed Values", t.sd);
                if (power) add("Power", t.power);
            } else {
                const bool located = method == "cauchy" || method == "laplace" || method.find("extreme") != std::string::npos;
                if (located) add("Location", t.location);
                if (method == "gamma" || method == "weibull" || pareto) add("Shape", t.shape);
                if (!pareto) add("Scale", t.scale);
            }
            if (method != "cauchy" && method != "laplace" && method.find("extreme") == std::string::npos) add("Threshold", t.threshold);
            tab.rows.push_back({cell_str("Specification Limits"), cell_str((t.lower ? fmt_num(t.lsl) : "none") + " to " + (t.upper ? fmt_num(t.usl) : "none"))});
            add("Target Inclusion Probability (%)", 100.0 * want);
            tab.rows.push_back({cell_str("Required Sample Size (n)"), cell_int(n_req)});
            add("Achieved Inclusion Probability (%)", 100.0 * achieved.probability);
            add("Lower Tolerance Limit", limits.first);
            add("Upper Tolerance Limit", limits.second);
            if (actual.probability >= 0.0) add("Simulated Confidence Level (%)", 100.0 * actual.probability);
            if (short_of) tab.footnotes.push_back(shortfall);
            tab.footnotes.push_back("The tolerance limits are those of a sample whose estimated parameters equal the assumed ones.");
            tab.footnotes.push_back(model.simulated() ? "The inclusion probability is simulated with " + std::to_string(trials) + " samples (standard error " +
                                                            fmt_num(100.0 * achieved.std_error, 2) + "%), so n is approximate."
                                                      : std::string("The inclusion probability is computed by numerical integration, not simulation."));
            out.tables.push_back(std::move(tab));
        }
        if (req.output_enabled("tolerance_plot")) {
            double from = model.quantile(0.002), to = model.quantile(0.998);
            if (!std::isfinite(from)) from = std::isfinite(limits.first) ? limits.first : 0.0;  // heavy tails can overflow
            if (!std::isfinite(to)) to = std::isfinite(limits.second) ? limits.second : from + 10.0 * std::max(1.0, std::abs(from));
            for (double v : {limits.first, limits.second}) {
                if (!std::isfinite(v)) continue;
                from = std::min(from, v);
                to = std::max(to, v);
            }
            const double margin = 0.05 * (to - from);
            out.plots.push_back(tolerance_plot(method + " distribution (n = " + std::to_string(n_req) + ")", from - margin, to + margin, limits.first, limits.second,
                                               t.lower ? t.lsl : kNaN, t.upper ? t.usl : kNaN, [&](double x) { return model.pdf(x); }));
        }
        if (req.output_enabled("curve")) {
            // A tenth of the samples is enough for the plot
            const auto rough = model.simulated() ? make_tolerance_model(t, std::max(100, trials / 10), 7) : make_tolerance_model(t, trials, 7);
            out.plots.push_back(sample_size_curve(
                {"curve", "Inclusion Probability vs Sample Size", "Sample Size (n)", "Inclusion Probability (%)", "Inclusion"},
                5, std::max(n_req * 2, 30), model.simulated() ? 24 : 60, 100.0 * want, "Target", n_req, "n",
                [&](int n) {
                    const double at = 0.9 + 0.09 * n / std::max(n_req * 2, 30);
                    return 100.0 * (*rough)->inclusion(n, -1.0, job, {at, at + 1e-3}).probability;
                }));
        }
        out.scalars = {{"required_n", static_cast<double>(n_req)}, {"achieved_inclusion", 100.0 * achieved.probability},
                       {"inclusion_std_error", 100.0 * achieved.std_error}, {"coverage", coverage}};
        if (t.lower) out.scalars["lower_limit"] = limits.first;
        if (t.upper) out.scalars["upper_limit"] = limits.second;
        if (actual.probability >= 0.0) out.scalars["simulated_confidence"] = 100.0 * actual.probability;
        job.report_progress(1.0, "Completed SAMSIZETOL");
        out.analysis_summary = "Tolerance Sample Size (" + method + "): n = " + std::to_string(n_req) + " gives a " + fmt_num(100.0 * achieved.probability, 4) +
                               "% chance that the tolerance limits fall inside the specification limits.";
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
