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
#include <locale>
#include <map>
#include <numeric>
#include <optional>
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
void register_nonlinear_procedures(st::engine::ProcedureRegistry& registry);
void register_glm_procedures(st::engine::ProcedureRegistry& registry);
void register_count_procedures(st::engine::ProcedureRegistry& registry);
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

// Tail probabilities are computed from the small tail directly, never as 1 - cdf, so
// they stay accurate far below 1e-16. An undefined statistic gives NaN ("not computable");
// an infinite statistic (exact fit) gives 0.

// Upper tail of the chi-square distribution.
inline double upper_chi2_p(double stat, double df) {
    if (!(df > 0.0) || std::isnan(stat)) return std::numeric_limits<double>::quiet_NaN();
    if (stat <= 0.0) return 1.0;
    if (std::isinf(stat)) return 0.0;
    return st::math::chi2_sf(stat, df);
}

inline double upper_f_p(double stat, double df1, double df2) {
    if (!(df1 > 0.0) || !(df2 > 0.0) || std::isnan(stat)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (stat <= 0.0) return 1.0;
    if (std::isinf(stat)) return 0.0;
    return st::math::f_sf(stat, df1, df2);
}

inline double two_sided_z_p(double z) {
    if (std::isnan(z)) return std::numeric_limits<double>::quiet_NaN();
    if (std::isinf(z)) return 0.0;
    return 2.0 * st::math::normal_sf(std::abs(z));
}

inline double two_sided_t_p(double t, double df) {
    if (!(df > 0.0) || std::isnan(t)) return std::numeric_limits<double>::quiet_NaN();
    if (std::isinf(t)) return 0.0;
    return st::math::t_two_sided_p(t, df);
}

// Estimate / standard error. A zero standard error is an exact fit: infinite for a nonzero
// estimate, undefined for a zero one.
inline double wald_ratio(double estimate, double se) {
    if (se > 0.0) return estimate / se;
    if (se == 0.0 && estimate != 0.0) {
        return std::copysign(std::numeric_limits<double>::infinity(), estimate);
    }
    return std::numeric_limits<double>::quiet_NaN();
}

inline double t_crit(double confidence_pct, double df) {
    if (!(df > 0.0)) return std::numeric_limits<double>::quiet_NaN();
    const double alpha = 1.0 - std::clamp(confidence_pct / 100.0, 0.5, 0.9999);
    return st::math::t_quantile(1.0 - 0.5 * alpha, df);
}

inline double z_crit(double confidence_pct) {
    const double alpha = 1.0 - std::clamp(confidence_pct / 100.0, 0.5, 0.9999);
    return st::math::normal_quantile(1.0 - 0.5 * alpha);
}

// Polled in every long loop; procedures return cancelled_error() when it is set.
inline st::core::Error cancelled_error() {
    return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled.");
}

inline st::core::Error invalid_argument(const std::string& message) {
    return st::core::make_error(st::core::ErrorCode::InvalidArgument, message);
}

// An optional numeric option: nothing when absent, null, empty or not a number.
inline std::optional<double> optional_number(const st::engine::ProcedureRequest& req, const std::string& key) {
    if (!req.options.is_object()) return std::nullopt;
    const auto it = req.options.find(key);
    if (it == req.options.end() || it->is_null()) return std::nullopt;
    const double v = req.option_double(key, std::numeric_limits<double>::quiet_NaN());
    if (!std::isfinite(v)) return std::nullopt;
    return v;
}

// "A, B, C" for messages; long lists are shortened.
inline std::string join_names(const std::vector<std::string>& names, size_t max_shown = 8) {
    std::string out;
    for (size_t i = 0; i < names.size() && i < max_shown; ++i) {
        if (i > 0) out += ", ";
        out += names[i];
    }
    if (names.size() > max_shown) out += ", ... (" + std::to_string(names.size()) + " in total)";
    return out;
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

// Order of the class labels: alphabetical; by value when the column is numeric; or, for
// ordinal responses, by value when every label is a number and otherwise in order of first
// appearance.
enum class ClassOrder { Alphabetical, NumericIfPossible, NumericOrAppearance };

// The number a label stands for, or NaN when the label is not a plain number.
inline double label_value(const std::string& label) {
    std::istringstream in(label);
    in.imbue(std::locale::classic());
    double v = 0.0;
    if (!(in >> v)) return std::numeric_limits<double>::quiet_NaN();
    in >> std::ws;
    return in.eof() ? v : std::numeric_limits<double>::quiet_NaN();
}

struct CompleteClassXY {
    Eigen::MatrixXd X;                  // n x k
    std::vector<int> y_idx;             // n in [0, C-1]
    std::vector<std::string> classes;   // C unique labels, in the requested order
    bool numeric_classes{false};        // classes were ordered by numeric value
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
    ClassOrder order = ClassOrder::Alphabetical) {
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
        const double num = y_col->as_double(r);
        raw_labels.push_back(num == 0.0 ? std::string("0") : y_col->as_string(r));  // -0 is 0
        raw_nums.push_back(num);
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

    std::set<std::string> uniq(raw_labels.begin(), raw_labels.end());
    out.classes.assign(uniq.begin(), uniq.end());
    if (order != ClassOrder::Alphabetical) {
        std::map<double, std::string> by_val;
        for (size_t i = 0; i < raw_nums.size(); ++i) {
            const double v = (y_col->type == st::model::ColumnType::Text &&
                              order == ClassOrder::NumericOrAppearance)
                                 ? label_value(raw_labels[i])
                                 : raw_nums[i];
            if (std::isfinite(v)) by_val.emplace(v, raw_labels[i]);
        }
        if (by_val.size() == uniq.size()) {
            out.classes.clear();
            for (const auto& entry : by_val) out.classes.push_back(entry.second);
            out.numeric_classes = true;
        } else if (order == ClassOrder::NumericOrAppearance) {
            out.classes.clear();
            for (const auto& label : raw_labels) {
                if (uniq.erase(label) > 0) out.classes.push_back(label);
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
    Eigen::VectorXd sd;     // 1 for constant columns
    Eigen::MatrixXd Z;
    std::vector<Eigen::Index> constant;  // columns without variation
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
        const double magnitude = (n > 0) ? X.col(j).cwiseAbs().maxCoeff() : 0.0;
        if (sd > 1e-13 * magnitude) {
            s.sd(j) = sd;
            s.Z.col(j) = d / sd;
        } else {  // constant to rounding error
            s.sd(j) = 1.0;
            s.Z.col(j).setZero();
            s.constant.push_back(j);
        }
    }
    return s;
}

// Variance inflation factors: 1 / (1 - R_j^2) of each column on the others. Infinite when a
// column is an exact combination of the others, NaN for a constant column.
inline Eigen::VectorXd compute_vif(const Eigen::MatrixXd& X) {
    const Eigen::Index k = X.cols();
    const Eigen::Index n = X.rows();
    constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
    constexpr double kInf = std::numeric_limits<double>::infinity();
    Eigen::VectorXd vifs = Eigen::VectorXd::Ones(k);
    if (n < 2) return Eigen::VectorXd::Constant(k, kNaN);
    const Standardization s = standardize_matrix(X);
    for (Eigen::Index j = 0; j < k; ++j) {
        if (std::find(s.constant.begin(), s.constant.end(), j) != s.constant.end()) {
            vifs(j) = kNaN;
            continue;
        }
        Eigen::MatrixXd others(n, k - 1);
        for (Eigen::Index c = 0, o = 0; c < k; ++c) {
            if (c != j) others.col(o++) = s.Z.col(c);
        }
        if (others.cols() == 0) continue;
        const Eigen::VectorXd target = s.Z.col(j);
        Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr;
        qr.setThreshold(1e-9);
        qr.compute(others);
        const Eigen::VectorXd resid = target - others * qr.solve(target);
        const double unexplained = resid.squaredNorm() / target.squaredNorm();
        vifs(j) = (unexplained > 1e-16) ? std::max(1.0, 1.0 / unexplained) : kInf;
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
    size_t n = 0;  // cases with a prediction; -1 means none
    for (size_t i = 0; i < std::min(y_true.size(), y_pred.size()); ++i) {
        if (y_true[i] >= 0 && static_cast<size_t>(y_true[i]) < C &&
            y_pred[i] >= 0 && static_cast<size_t>(y_pred[i]) < C) {
            cm[static_cast<size_t>(y_true[i])][static_cast<size_t>(y_pred[i])]++;
            if (y_true[i] == y_pred[i]) correct++;
            n++;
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

// Mean silhouette width. A singleton cluster scores 0 (Rousseeuw's convention). NaN when it
// is not defined: fewer than two non-empty clusters.
inline double compute_silhouette(const Eigen::MatrixXd& X, const std::vector<int>& labels, int k,
                                 const st::core::JobContext* job = nullptr) {
    const Eigen::Index n = X.rows();
    std::vector<int> size(static_cast<size_t>(std::max(k, 0)), 0);
    for (int c : labels) {
        if (c >= 0 && c < k) size[static_cast<size_t>(c)]++;
    }
    if (std::count_if(size.begin(), size.end(), [](int s) { return s > 0; }) < 2) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const Eigen::MatrixXd P = X.transpose();  // one observation per column
    double total = 0.0;
    std::vector<double> sum(static_cast<size_t>(k), 0.0);
    for (Eigen::Index i = 0; i < n; ++i) {
        if (job && i % 256 == 0 && job->is_cancelled()) break;
        const size_t ci = static_cast<size_t>(labels[static_cast<size_t>(i)]);
        if (size[ci] <= 1) continue;
        std::fill(sum.begin(), sum.end(), 0.0);
        for (Eigen::Index j = 0; j < n; ++j) {
            sum[static_cast<size_t>(labels[static_cast<size_t>(j)])] += (P.col(i) - P.col(j)).norm();
        }
        const double a = sum[ci] / static_cast<double>(size[ci] - 1);
        double b = std::numeric_limits<double>::infinity();
        for (size_t c = 0; c < size.size(); ++c) {
            if (c != ci && size[c] > 0) b = std::min(b, sum[c] / static_cast<double>(size[c]));
        }
        const double widest = std::max(a, b);
        if (widest > 0.0) total += (b - a) / widest;
    }
    return total / static_cast<double>(n);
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
