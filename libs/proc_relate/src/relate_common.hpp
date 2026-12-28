#pragma once
// =============================================================================
//  relate_common.hpp — shared internal helpers for proc_relate
// =============================================================================

#include "st/core/types.hpp"
#include "st/engine/output.hpp"
#include "st/engine/procedure.hpp"
#include "st/engine/registry.hpp"
#include "st/math/descriptive.hpp"
#include "st/math/distributions.hpp"
#include "st/math/linalg.hpp"
#include "st/math/optimize.hpp"
#include "st/model/datasheet.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace st::proc::relate {

inline constexpr double kPi = 3.14159265358979323846;

// Forward registration helpers for each module.
void register_regression_procedures(st::engine::ProcedureRegistry& registry);
void register_glm_procedures(st::engine::ProcedureRegistry& registry);
void register_multivar_procedures(st::engine::ProcedureRegistry& registry);
void register_ml_text_procedures(st::engine::ProcedureRegistry& registry);

inline double safe_log(double x) {
    return std::log(std::max(x, 1e-300));
}

inline double sigmoid(double z) {
    if (z >= 0.0) {
        const double ez = std::exp(-std::min(z, 500.0));
        return 1.0 / (1.0 + ez);
    }
    const double ez = std::exp(std::max(z, -500.0));
    return ez / (1.0 + ez);
}

inline double log_sum_exp(const Eigen::VectorXd& v) {
    if (v.size() == 0) return -std::numeric_limits<double>::infinity();
    const double m = v.maxCoeff();
    double s = 0.0;
    for (Eigen::Index i = 0; i < v.size(); ++i) {
        s += std::exp(v(i) - m);
    }
    return m + std::log(std::max(s, 1e-300));
}

inline double lgamma_safe(double x) {
    return std::lgamma(std::max(x, 1e-12));
}

inline double upper_chi2_p(double stat, double df) {
    if (df <= 0.0 || !std::isfinite(stat)) return 1.0;
    if (stat <= 0.0) return 1.0;
    return std::clamp(1.0 - st::math::chi2_cdf(stat, df), 0.0, 1.0);
}

inline double upper_f_p(double stat, double df1, double df2) {
    if (df1 <= 0.0 || df2 <= 0.0 || !std::isfinite(stat)) return 1.0;
    if (stat <= 0.0) return 1.0;
    return std::clamp(1.0 - st::math::f_cdf(stat, df1, df2), 0.0, 1.0);
}

inline double two_sided_z_p(double z) {
    if (!std::isfinite(z)) return 1.0;
    return std::clamp(2.0 * (1.0 - st::math::normal_cdf(std::abs(z))), 0.0, 1.0);
}

inline double two_sided_t_p(double t, double df) {
    if (df <= 0.0 || !std::isfinite(t)) return 1.0;
    return std::clamp(2.0 * (1.0 - st::math::t_cdf(std::abs(t), df)), 0.0, 1.0);
}

inline double t_crit(double confidence_pct, double df) {
    const double alpha = 1.0 - std::clamp(confidence_pct / 100.0, 0.5, 0.9999);
    if (df <= 0.0) return 1.959963984540054;
    return st::math::t_quantile(1.0 - 0.5 * alpha, df);
}

inline double z_crit(double confidence_pct) {
    const double alpha = 1.0 - std::clamp(confidence_pct / 100.0, 0.5, 0.9999);
    return st::math::normal_quantile(1.0 - 0.5 * alpha);
}

inline std::string fmt_num(double v, int prec = 4) {
    if (!std::isfinite(v)) return "NA";
    std::ostringstream oss;
    oss << std::setprecision(prec) << std::defaultfloat << v;
    return oss.str();
}

inline std::string to_lower_str(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char ch : s) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    return out;
}

inline std::vector<double> eigen_to_vec(const Eigen::VectorXd& v) {
    std::vector<double> out(static_cast<size_t>(v.size()));
    for (Eigen::Index i = 0; i < v.size(); ++i) out[static_cast<size_t>(i)] = v(i);
    return out;
}

inline Eigen::VectorXd vec_to_eigen(const std::vector<double>& v) {
    Eigen::VectorXd out(static_cast<Eigen::Index>(v.size()));
    for (size_t i = 0; i < v.size(); ++i) out(static_cast<Eigen::Index>(i)) = v[i];
    return out;
}

inline std::vector<std::vector<double>> matrix_to_vv(const Eigen::MatrixXd& M) {
    std::vector<std::vector<double>> out(static_cast<size_t>(M.rows()),
                                         std::vector<double>(static_cast<size_t>(M.cols()), 0.0));
    for (Eigen::Index r = 0; r < M.rows(); ++r) {
        for (Eigen::Index c = 0; c < M.cols(); ++c) {
            out[static_cast<size_t>(r)][static_cast<size_t>(c)] = M(r, c);
        }
    }
    return out;
}

inline st::core::Result<const st::model::Column*> get_col(
    const st::model::DataBook& db, const std::string& name, const std::string& role_label) {
    if (name.empty()) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Missing required input column: " + role_label);
    }
    const auto* col = db.resolve_column(name);
    if (!col) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Column not found for " + role_label + ": " + name);
    }
    return col;
}

// Complete-case numeric matrix + optional response y + original row indices
struct CompleteXY {
    Eigen::MatrixXd X;     // n x k (WITHOUT intercept)
    Eigen::VectorXd y;     // n
    std::vector<size_t> rows;
    std::vector<std::string> x_names;
    std::string y_name;
    size_t max_rows{0};
};

inline st::core::Result<CompleteXY> extract_xy(
    const st::model::DataBook& db,
    const st::engine::ProcedureRequest& req,
    const std::string& y_key,
    const std::vector<std::string>& x_names,
    size_t min_rows = 3) {
    const std::string y_col_name = req.input_str(y_key);
    auto y_res = get_col(db, y_col_name, y_key);
    if (!y_res) return y_res.error();
    const auto* y_col = y_res.value();

    if (x_names.empty()) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "No predictor columns specified.");
    }
    std::vector<const st::model::Column*> x_cols;
    x_cols.reserve(x_names.size());
    size_t nrows = y_col->size();
    for (const auto& xn : x_names) {
        auto xr = get_col(db, xn, "X");
        if (!xr) return xr.error();
        x_cols.push_back(xr.value());
        nrows = std::min(nrows, xr.value()->size());
    }

    std::vector<size_t> kept;
    kept.reserve(nrows);
    for (size_t r = 0; r < nrows; ++r) {
        if (req.is_row_excluded(r)) continue;
        const double yv = y_col->as_double(r);
        if (!st::core::is_finite_data(yv)) continue;
        bool ok = true;
        for (const auto* xc : x_cols) {
            if (!st::core::is_finite_data(xc->as_double(r))) {
                ok = false;
                break;
            }
        }
        if (ok) kept.push_back(r);
    }

    if (kept.size() < min_rows) {
        return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                    "Need at least " + std::to_string(min_rows) +
                                        " complete observations, found " + std::to_string(kept.size()));
    }

    CompleteXY out;
    out.max_rows = std::max(y_col->size(), db.active_sheet().row_count());
    out.y_name = y_col->name;
    out.x_names.reserve(x_cols.size());
    for (const auto* xc : x_cols) out.x_names.push_back(xc->name);
    out.rows = kept;
    const Eigen::Index n = static_cast<Eigen::Index>(kept.size());
    const Eigen::Index k = static_cast<Eigen::Index>(x_cols.size());
    out.X.resize(n, k);
    out.y.resize(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        const size_t r = kept[static_cast<size_t>(i)];
        out.y(i) = y_col->as_double(r);
        for (Eigen::Index j = 0; j < k; ++j) {
            out.X(i, j) = x_cols[static_cast<size_t>(j)]->as_double(r);
        }
    }
    return out;
}

struct CompleteMatrix {
    Eigen::MatrixXd X;
    std::vector<size_t> rows;
    std::vector<std::string> names;
    size_t max_rows{0};
};

inline st::core::Result<CompleteMatrix> extract_matrix(
    const st::model::DataBook& db,
    const st::engine::ProcedureRequest& req,
    const std::vector<std::string>& col_names,
    size_t min_rows = 3) {
    if (col_names.empty()) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "No variable columns specified.");
    }
    std::vector<const st::model::Column*> cols;
    cols.reserve(col_names.size());
    size_t nrows = std::numeric_limits<size_t>::max();
    for (const auto& cn : col_names) {
        auto cr = get_col(db, cn, "Variables");
        if (!cr) return cr.error();
        cols.push_back(cr.value());
        nrows = std::min(nrows, cr.value()->size());
    }
    if (nrows == std::numeric_limits<size_t>::max()) nrows = 0;

    std::vector<size_t> kept;
    kept.reserve(nrows);
    for (size_t r = 0; r < nrows; ++r) {
        if (req.is_row_excluded(r)) continue;
        bool ok = true;
        for (const auto* c : cols) {
            if (!st::core::is_finite_data(c->as_double(r))) {
                ok = false;
                break;
            }
        }
        if (ok) kept.push_back(r);
    }
    if (kept.size() < min_rows) {
        return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                    "Need at least " + std::to_string(min_rows) +
                                        " complete observations, found " + std::to_string(kept.size()));
    }

    CompleteMatrix out;
    out.max_rows = db.active_sheet().row_count();
    out.rows = kept;
    out.names.reserve(cols.size());
    for (const auto* c : cols) out.names.push_back(c->name);
    const Eigen::Index n = static_cast<Eigen::Index>(kept.size());
    const Eigen::Index k = static_cast<Eigen::Index>(cols.size());
    out.X.resize(n, k);
    for (Eigen::Index i = 0; i < n; ++i) {
        const size_t r = kept[static_cast<size_t>(i)];
        for (Eigen::Index j = 0; j < k; ++j) {
            out.X(i, j) = cols[static_cast<size_t>(j)]->as_double(r);
        }
    }
    return out;
}

struct CompleteClassXY {
    Eigen::MatrixXd X;                  // n x k
    std::vector<int> y_idx;             // n in [0, C-1]
    std::vector<std::string> classes;   // C unique sorted labels
    std::vector<size_t> rows;
    std::vector<std::string> x_names;
    std::string y_name;
    size_t max_rows{0};
};

inline st::core::Result<CompleteClassXY> extract_class_xy(
    const st::model::DataBook& db,
    const st::engine::ProcedureRequest& req,
    const std::string& y_key,
    const std::vector<std::string>& x_names,
    size_t min_rows = 4,
    bool numeric_order = false) {
    const std::string y_col_name = req.input_str(y_key);
    auto y_res = get_col(db, y_col_name, y_key);
    if (!y_res) return y_res.error();
    const auto* y_col = y_res.value();

    if (x_names.empty()) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "No predictor columns specified.");
    }
    std::vector<const st::model::Column*> x_cols;
    x_cols.reserve(x_names.size());
    size_t nrows = y_col->size();
    for (const auto& xn : x_names) {
        auto xr = get_col(db, xn, "X");
        if (!xr) return xr.error();
        x_cols.push_back(xr.value());
        nrows = std::min(nrows, xr.value()->size());
    }

    std::vector<size_t> kept;
    std::vector<std::string> raw_labels;
    std::vector<double> raw_nums;
    for (size_t r = 0; r < nrows; ++r) {
        if (req.is_row_excluded(r)) continue;
        if (y_col->is_missing(r)) continue;
        bool ok = true;
        for (const auto* xc : x_cols) {
            if (!st::core::is_finite_data(xc->as_double(r))) {
                ok = false;
                break;
            }
        }
        if (!ok) continue;
        kept.push_back(r);
        raw_labels.push_back(y_col->as_string(r));
        raw_nums.push_back(y_col->as_double(r));
    }

    if (kept.size() < min_rows) {
        return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                    "Need at least " + std::to_string(min_rows) +
                                        " complete observations, found " + std::to_string(kept.size()));
    }

    CompleteClassXY out;
    out.max_rows = std::max(y_col->size(), db.active_sheet().row_count());
    out.y_name = y_col->name;
    for (const auto* xc : x_cols) out.x_names.push_back(xc->name);
    out.rows = kept;

    // Build sorted unique class list
    std::set<std::string> uniq(raw_labels.begin(), raw_labels.end());
    out.classes.assign(uniq.begin(), uniq.end());
    if (numeric_order && y_col->type == st::model::ColumnType::Numeric) {
        std::map<double, std::string> by_val;
        for (size_t i = 0; i < raw_nums.size(); ++i) {
            if (std::isfinite(raw_nums[i])) by_val[raw_nums[i]] = raw_labels[i];
        }
        if (by_val.size() == uniq.size()) {
            out.classes.clear();
            for (const auto& [val, lbl] : by_val) {
                (void)val;
                out.classes.push_back(lbl);
            }
        }
    }

    std::unordered_map<std::string, int> cls_map;
    for (size_t c = 0; c < out.classes.size(); ++c) {
        cls_map[out.classes[c]] = static_cast<int>(c);
    }
    out.y_idx.resize(kept.size());
    for (size_t i = 0; i < kept.size(); ++i) {
        out.y_idx[i] = cls_map[raw_labels[i]];
    }

    const Eigen::Index n = static_cast<Eigen::Index>(kept.size());
    const Eigen::Index k = static_cast<Eigen::Index>(x_cols.size());
    out.X.resize(n, k);
    for (Eigen::Index i = 0; i < n; ++i) {
        const size_t r = kept[static_cast<size_t>(i)];
        for (Eigen::Index j = 0; j < k; ++j) {
            out.X(i, j) = x_cols[static_cast<size_t>(j)]->as_double(r);
        }
    }
    return out;
}

inline Eigen::MatrixXd add_intercept(const Eigen::MatrixXd& X) {
    Eigen::MatrixXd Xi(X.rows(), X.cols() + 1);
    Xi.col(0).setOnes();
    Xi.rightCols(X.cols()) = X;
    return Xi;
}

struct Standardization {
    Eigen::VectorXd mean;
    Eigen::VectorXd sd;
    Eigen::MatrixXd Z;
};

inline Standardization standardize_matrix(const Eigen::MatrixXd& X) {
    Standardization s;
    const Eigen::Index n = X.rows();
    const Eigen::Index k = X.cols();
    s.mean = (n > 0) ? Eigen::VectorXd(X.colwise().mean()) : Eigen::VectorXd::Zero(k);
    s.sd = Eigen::VectorXd::Ones(k);
    s.Z.resize(n, k);
    const double denom = (n > 1) ? static_cast<double>(n - 1) : 1.0;
    for (Eigen::Index j = 0; j < k; ++j) {
        Eigen::VectorXd d = (X.col(j).array() - s.mean(j)).matrix();
        const double sd = std::sqrt(std::max(d.squaredNorm() / denom, 0.0));
        s.sd(j) = (sd > 1e-15) ? sd : 1.0;
        s.Z.col(j) = d / s.sd(j);
    }
    return s;
}

inline Eigen::VectorXd compute_vif(const Eigen::MatrixXd& X) {
    const Eigen::Index k = X.cols();
    Eigen::VectorXd vifs = Eigen::VectorXd::Ones(k);
    if (k <= 1 || X.rows() <= k + 1) return vifs;
    Eigen::MatrixXd R = st::math::correlation_matrix(X);
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(R, Eigen::ComputeFullU | Eigen::ComputeFullV);
    const auto sv = svd.singularValues();
    if (sv.size() == 0 || sv(0) <= 1e-15) return vifs;
    const double tol = 1e-12 * sv(0);
    Eigen::VectorXd inv_s = Eigen::VectorXd::Zero(sv.size());
    for (Eigen::Index i = 0; i < sv.size(); ++i) {
        if (sv(i) > tol) inv_s(i) = 1.0 / sv(i);
    }
    Eigen::MatrixXd Rinv = svd.matrixV() * inv_s.asDiagonal() * svd.matrixU().transpose();
    for (Eigen::Index j = 0; j < k; ++j) {
        vifs(j) = std::max(1.0, Rinv(j, j));
    }
    return vifs;
}

inline Eigen::MatrixXd pseudoinverse(const Eigen::MatrixXd& M, double rcond = 1e-12) {
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(M, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const auto sv = svd.singularValues();
    if (sv.size() == 0 || sv(0) <= 1e-15) {
        return Eigen::MatrixXd::Zero(M.cols(), M.rows());
    }
    const double tol = rcond * sv(0);
    Eigen::VectorXd inv_s = Eigen::VectorXd::Zero(sv.size());
    for (Eigen::Index i = 0; i < sv.size(); ++i) {
        if (sv(i) > tol) inv_s(i) = 1.0 / sv(i);
    }
    return svd.matrixV() * inv_s.asDiagonal() * svd.matrixU().transpose();
}

// Scatter values back to full datasheet length using kept row indices.
inline st::engine::SavedColumn make_saved_numeric(
    const std::string& key,
    const std::string& col_name,
    size_t total_rows,
    const std::vector<size_t>& kept_rows,
    const std::vector<double>& values,
    const std::string& comment = {}) {
    std::vector<double> full(total_rows, std::numeric_limits<double>::quiet_NaN());
    const size_t m = std::min(kept_rows.size(), values.size());
    for (size_t i = 0; i < m; ++i) {
        if (kept_rows[i] < total_rows) full[kept_rows[i]] = values[i];
    }
    return st::engine::SavedColumn{
        key, st::model::Column::make_numeric(col_name, std::move(full), comment)};
}

inline st::engine::SavedColumn make_saved_text(
    const std::string& key,
    const std::string& col_name,
    size_t total_rows,
    const std::vector<size_t>& kept_rows,
    const std::vector<std::string>& values,
    const std::string& comment = {}) {
    std::vector<std::string> full(total_rows);
    const size_t m = std::min(kept_rows.size(), values.size());
    for (size_t i = 0; i < m; ++i) {
        if (kept_rows[i] < total_rows) full[kept_rows[i]] = values[i];
    }
    return st::engine::SavedColumn{
        key, st::model::Column::make_text(col_name, std::move(full), comment)};
}

inline st::engine::TableOutput make_confusion_table(
    const std::string& key,
    const std::string& title,
    const std::vector<std::string>& classes,
    const std::vector<int>& y_true,
    const std::vector<int>& y_pred,
    double& out_accuracy) {
    const size_t C = classes.size();
    std::vector<std::vector<int64_t>> cm(C, std::vector<int64_t>(C, 0));
    int64_t correct = 0;
    const size_t n = std::min(y_true.size(), y_pred.size());
    for (size_t i = 0; i < n; ++i) {
        if (y_true[i] >= 0 && static_cast<size_t>(y_true[i]) < C &&
            y_pred[i] >= 0 && static_cast<size_t>(y_pred[i]) < C) {
            cm[static_cast<size_t>(y_true[i])][static_cast<size_t>(y_pred[i])]++;
            if (y_true[i] == y_pred[i]) correct++;
        }
    }
    out_accuracy = (n > 0) ? static_cast<double>(correct) / static_cast<double>(n) : 0.0;

    st::engine::TableOutput t;
    t.key = key;
    t.title = title;
    t.headers.push_back("Actual \\ Predicted");
    for (const auto& c : classes) t.headers.push_back(c);
    t.headers.push_back("Total");
    t.headers.push_back("Recall %");
    for (size_t r = 0; r < C; ++r) {
        std::vector<st::engine::CellValue> row;
        row.push_back(classes[r]);
        int64_t rsum = 0;
        for (size_t c = 0; c < C; ++c) {
            row.push_back(cm[r][c]);
            rsum += cm[r][c];
        }
        row.push_back(rsum);
        row.push_back(rsum > 0 ? 100.0 * static_cast<double>(cm[r][r]) / static_cast<double>(rsum) : 0.0);
        t.rows.push_back(std::move(row));
    }
    t.summary_text = "Overall Accuracy: " + fmt_num(100.0 * out_accuracy, 4) + "% (" +
                     std::to_string(correct) + "/" + std::to_string(n) + ")";
    return t;
}

struct RocResult {
    std::vector<double> fpr;
    std::vector<double> tpr;
    double auc{0.5};
};

inline RocResult compute_roc(const std::vector<int>& y_bin, const std::vector<double>& scores) {
    RocResult res;
    const size_t n = std::min(y_bin.size(), scores.size());
    if (n == 0) return res;
    std::vector<size_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return scores[a] > scores[b]; });
    double P = 0.0;
    double N = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (y_bin[i] == 1) P += 1.0;
        else N += 1.0;
    }
    if (P <= 0.0 || N <= 0.0) {
        res.fpr = {0.0, 1.0};
        res.tpr = {0.0, 1.0};
        res.auc = 0.5;
        return res;
    }
    res.fpr.push_back(0.0);
    res.tpr.push_back(0.0);
    double tp = 0.0;
    double fp = 0.0;
    for (size_t k = 0; k < n; ++k) {
        if (y_bin[idx[k]] == 1) tp += 1.0;
        else fp += 1.0;
        if (k + 1 == n || scores[idx[k]] != scores[idx[k + 1]]) {
            res.fpr.push_back(fp / N);
            res.tpr.push_back(tp / P);
        }
    }
    double auc = 0.0;
    for (size_t i = 1; i < res.fpr.size(); ++i) {
        auc += 0.5 * (res.fpr[i] - res.fpr[i - 1]) * (res.tpr[i] + res.tpr[i - 1]);
    }
    res.auc = std::clamp(auc, 0.0, 1.0);
    return res;
}

inline double compute_silhouette(const Eigen::MatrixXd& X, const std::vector<int>& labels, int k) {
    const Eigen::Index n = X.rows();
    if (n < 3 || k < 2) return 0.0;
    double total_sil = 0.0;
    int counted = 0;
    for (Eigen::Index i = 0; i < n; ++i) {
        const int ci = labels[static_cast<size_t>(i)];
        double a_sum = 0.0;
        int a_cnt = 0;
        std::vector<double> b_sum(static_cast<size_t>(k), 0.0);
        std::vector<int> b_cnt(static_cast<size_t>(k), 0);
        for (Eigen::Index j = 0; j < n; ++j) {
            if (i == j) continue;
            const double d = (X.row(i) - X.row(j)).norm();
            const int cj = labels[static_cast<size_t>(j)];
            if (cj == ci) {
                a_sum += d;
                a_cnt++;
            } else if (cj >= 0 && cj < k) {
                b_sum[static_cast<size_t>(cj)] += d;
                b_cnt[static_cast<size_t>(cj)]++;
            }
        }
        const double a = (a_cnt > 0) ? a_sum / static_cast<double>(a_cnt) : 0.0;
        double b = std::numeric_limits<double>::infinity();
        for (int c = 0; c < k; ++c) {
            if (c != ci && b_cnt[static_cast<size_t>(c)] > 0) {
                b = std::min(b, b_sum[static_cast<size_t>(c)] /
                                    static_cast<double>(b_cnt[static_cast<size_t>(c)]));
            }
        }
        if (std::isfinite(b)) {
            const double denom = std::max(a, b);
            total_sil += (denom > 1e-15) ? (b - a) / denom : 0.0;
            counted++;
        }
    }
    return (counted > 0) ? total_sil / static_cast<double>(counted) : 0.0;
}

inline st::engine::ProcedureMetadata make_meta(
    std::string id,
    std::string display_name,
    std::string menu_path,
    std::string summary,
    std::vector<std::string> tags = {}) {
    st::engine::ProcedureMetadata m;
    m.id = std::move(id);
    m.display_name = std::move(display_name);
    m.menu_path = std::move(menu_path);
    m.category = "Relate";
    m.summary = std::move(summary);
    m.spec_file = m.id + ".original_md";
    m.tags = std::move(tags);
    return m;
}

inline st::engine::TableOutput ols_coeff_table(
    const st::math::OlsResult& ols,
    const std::vector<std::string>& term_names,
    double conf_pct = 95.0,
    const Eigen::VectorXd* vif = nullptr) {
    st::engine::TableOutput t;
    t.key = "coefficients";
    t.title = "Regression Coefficients";
    t.headers = {"Parameter", "Estimate", "Std. Error", "t Statistic", "P-Value",
                 "Lower " + fmt_num(conf_pct, 3) + "% CI", "Upper " + fmt_num(conf_pct, 3) + "% CI"};
    if (vif) t.headers.push_back("VIF");
    const double tc = t_crit(conf_pct, static_cast<double>(ols.df_error));
    for (int j = 0; j < ols.p; ++j) {
        const std::string name = (static_cast<size_t>(j) < term_names.size())
                                     ? term_names[static_cast<size_t>(j)]
                                     : ("X" + std::to_string(j));
        const double b = ols.beta(j);
        const double se = ols.std_error(j);
        std::vector<st::engine::CellValue> row = {
            name, b, se, ols.t_stat(j), ols.p_value(j), b - tc * se, b + tc * se};
        if (vif) {
            if (j == 0) row.push_back(std::monostate{});
            else if (j - 1 < vif->size()) row.push_back((*vif)(j - 1));
            else row.push_back(std::monostate{});
        }
        t.rows.push_back(std::move(row));
    }
    return t;
}

inline st::engine::TableOutput ols_anova_table(const st::math::OlsResult& ols, bool has_intercept = true) {
    st::engine::TableOutput t;
    t.key = "anova";
    t.title = "Analysis of Variance";
    t.headers = {"Source", "Sum of Squares", "Df", "Mean Square", "F-Ratio", "P-Value"};
    const int df_model = has_intercept ? std::max(1, ols.p - 1) : ols.p;
    const double ms_model = ols.ssr / static_cast<double>(df_model);
    const int df_total = has_intercept ? (ols.n - 1) : ols.n;
    t.rows.push_back({"Model", ols.ssr, static_cast<int64_t>(df_model), ms_model, ols.f_stat, ols.f_pvalue});
    t.rows.push_back({"Residual", ols.sse, static_cast<int64_t>(ols.df_error), ols.mse,
                      std::monostate{}, std::monostate{}});
    t.rows.push_back({"Total", ols.sst, static_cast<int64_t>(df_total),
                      std::monostate{}, std::monostate{}, std::monostate{}});
    return t;
}

inline st::engine::TableOutput ols_summary_table(const st::math::OlsResult& ols) {
    st::engine::TableOutput t;
    t.key = "summary";
    t.title = "Model Summary";
    t.headers = {"Statistic", "Value"};
    t.rows = {
        {"Observations", static_cast<int64_t>(ols.n)},
        {"R-squared (%)", 100.0 * ols.r_squared},
        {"Adjusted R-squared (%)", 100.0 * ols.adj_r_squared},
        {"Standard Error of Est. (RMSE)", ols.rmse},
        {"Mean Absolute Error (MAE)", ols.residuals.cwiseAbs().mean()},
        {"Durbin-Watson Statistic", ols.durbin_watson},
        {"PRESS", ols.press},
        {"AIC", ols.aic},
        {"BIC", ols.bic}
    };
    return t;
}

inline st::engine::PlotSpec residual_scatter_plot(
    const std::string& key,
    const std::string& title,
    const Eigen::VectorXd& xvals,
    const Eigen::VectorXd& residuals,
    const std::string& x_label) {
    st::engine::PlotSpec p;
    p.key = key;
    p.title = title;
    p.kind = st::engine::PlotKind::Scatter;
    p.x_label = x_label;
    p.y_label = "Residual";
    st::engine::PlotSeries s;
    s.name = "Residuals";
    s.kind = st::engine::PlotKind::Scatter;
    s.x = eigen_to_vec(xvals);
    s.y = eigen_to_vec(residuals);
    s.show_markers = true;
    s.show_line = false;
    p.series.push_back(std::move(s));
    p.ref_lines.push_back({true, 0.0, "Zero", "#DC2626", "dash"});
    return p;
}

}  // namespace st::proc::relate
