#include "doe_common.hpp"

#include "st/engine/registry.hpp"
#include "st/math/distributions.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>

namespace st::proc::doe {

std::string upper_copy(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char ch) {
        return static_cast<char>(std::toupper(ch));
    });
    return s;
}

std::string lower_copy(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return s;
}

std::string fmt_double(double v, int digits) {
    if (!std::isfinite(v)) return "NaN";
    std::ostringstream oss;
    oss << std::setprecision(digits) << std::defaultfloat << v;
    return oss.str();
}

std::string make_default_factor_name(int index) {
    if (index >= 0 && index < 26) {
        return std::string(1, static_cast<char>('A' + index));
    }
    return "X" + std::to_string(index + 1);
}

std::vector<std::string> parse_str_list(const std::string& raw) {
    return st::engine::split_column_list(raw);
}

std::vector<int> parse_int_list(const std::string& raw) {
    std::vector<int> out;
    for (const auto& tok : st::engine::split_column_list(raw)) {
        try {
            out.push_back(std::stoi(tok));
        } catch (...) {
        }
    }
    return out;
}

std::vector<double> parse_double_list(const std::string& raw) {
    std::vector<double> out;
    for (const auto& tok : st::engine::split_column_list(raw)) {
        try {
            out.push_back(std::stod(tok));
        } catch (...) {
        }
    }
    return out;
}

std::vector<std::string> parse_factor_names(const st::engine::ProcedureRequest& req,
                                              int count,
                                              const std::string& opt_key,
                                              const std::string& prefix) {
    std::vector<std::string> names;
    const std::string raw = req.option_str(opt_key, req.input_str("Factors"));
    if (!raw.empty()) {
        names = parse_str_list(raw);
    }
    if (static_cast<int>(names.size()) > count && count > 0) {
        names.resize(static_cast<size_t>(count));
    }
    while (static_cast<int>(names.size()) < count) {
        const int idx = static_cast<int>(names.size());
        if (prefix == "X" && count <= 26 && opt_key == "factor_names") {
            names.push_back(make_default_factor_name(idx));
        } else {
            names.push_back(prefix + std::to_string(idx + 1));
        }
    }
    return names;
}

void fill_default_bounds(DesignMatrix& dm) {
    const size_t k = dm.factor_names.size();
    if (dm.is_categorical.size() < k) dm.is_categorical.resize(k, false);
    if (dm.cat_levels.size() < k) dm.cat_levels.resize(k);
    if (dm.text_values.size() < k) dm.text_values.resize(k);
    if (dm.low_vals.size() < k) {
        const double def_low = dm.is_mixture ? 0.0 : -1.0;
        dm.low_vals.resize(k, def_low);
    }
    if (dm.high_vals.size() < k) {
        dm.high_vals.resize(k, 1.0);
    }
}

void sync_natural_from_coded(DesignMatrix& dm) {
    fill_default_bounds(dm);
    const Eigen::Index n = dm.coded.rows();
    const Eigen::Index k = dm.coded.cols();
    dm.natural = dm.coded;
    if (dm.is_mixture) return;
    for (Eigen::Index j = 0; j < k; ++j) {
        if (static_cast<size_t>(j) < dm.is_categorical.size() && dm.is_categorical[static_cast<size_t>(j)]) {
            continue;
        }
        const double lo = dm.low_vals[static_cast<size_t>(j)];
        const double hi = dm.high_vals[static_cast<size_t>(j)];
        const double mid = 0.5 * (lo + hi);
        const double half = 0.5 * (hi - lo);
        for (Eigen::Index i = 0; i < n; ++i) {
            dm.natural(i, j) = mid + half * dm.coded(i, j);
        }
    }
}

int parse_model_order(const st::engine::ProcedureRequest& req,
                      int fallback,
                      const std::string& key) {
    if (!req.options.is_object() || !req.options.contains(key)) return fallback;
    const auto& v = req.options[key];
    if (v.is_number_integer()) {
        return std::clamp(v.get<int>(), 1, 3);
    }
    if (v.is_string()) {
        const std::string s = lower_copy(v.get<std::string>());
        if (s == "main" || s == "linear" || s == "1") return 1;
        if (s == "2fi" || s == "interaction" || s == "interactions" || s == "2") return 2;
        if (s == "quadratic" || s == "quad" || s == "rsm" || s == "special_cubic" || s == "3") return 3;
    }
    return fallback;
}

ModelMatrixInfo build_model_matrix(const Eigen::MatrixXd& coded,
                                   const std::vector<std::string>& factor_names,
                                   int model_order,
                                   bool is_mixture) {
    ModelMatrixInfo info;
    const int n = static_cast<int>(coded.rows());
    const int k = static_cast<int>(coded.cols());
    model_order = std::clamp(model_order, 1, 3);

    std::vector<Eigen::VectorXd> cols;
    auto fname = [&](int j) -> std::string {
        if (j >= 0 && static_cast<size_t>(j) < factor_names.size()) return factor_names[static_cast<size_t>(j)];
        return make_default_factor_name(j);
    };

    if (is_mixture) {
        // Scheffe canonical polynomial (no intercept because sum(x_j) == 1)
        info.has_intercept = false;
        for (int j = 0; j < k; ++j) {
            cols.push_back(coded.col(j));
            info.term_names.push_back(fname(j));
        }
        if (model_order >= 2) {
            for (int a = 0; a < k; ++a) {
                for (int b = a + 1; b < k; ++b) {
                    cols.push_back(coded.col(a).array() * coded.col(b).array());
                    info.term_names.push_back(fname(a) + "*" + fname(b));
                }
            }
        }
        if (model_order >= 3 && k >= 3) {
            // Special cubic terms x_a * x_b * x_c (capped to avoid explosion for large k)
            int added = 0;
            for (int a = 0; a < k && added < 35; ++a) {
                for (int b = a + 1; b < k && added < 35; ++b) {
                    for (int c = b + 1; c < k && added < 35; ++c) {
                        cols.push_back(coded.col(a).array() * coded.col(b).array() * coded.col(c).array());
                        info.term_names.push_back(fname(a) + "*" + fname(b) + "*" + fname(c));
                        ++added;
                    }
                }
            }
        }
    } else {
        info.has_intercept = true;
        cols.push_back(Eigen::VectorXd::Ones(n));
        info.term_names.push_back("Intercept");
        for (int j = 0; j < k; ++j) {
            cols.push_back(coded.col(j));
            info.term_names.push_back(fname(j));
        }
        if (model_order >= 2) {
            for (int a = 0; a < k; ++a) {
                for (int b = a + 1; b < k; ++b) {
                    cols.push_back(coded.col(a).array() * coded.col(b).array());
                    info.term_names.push_back(fname(a) + "*" + fname(b));
                }
            }
        }
        if (model_order >= 3) {
            for (int j = 0; j < k; ++j) {
                cols.push_back(coded.col(j).array().square());
                info.term_names.push_back(fname(j) + "^2");
            }
        }
    }

    const int p = static_cast<int>(cols.size());
    info.X.resize(n, p);
    for (int j = 0; j < p; ++j) {
        info.X.col(j) = cols[static_cast<size_t>(j)];
    }
    return info;
}

ModelMatrixInfo build_design_model_matrix(const DesignMatrix& dm, int model_order) {
    const int n = dm.n_runs();
    const int k = dm.n_factors();
    bool has_cat = false;
    for (size_t j = 0; j < dm.is_categorical.size() && j < static_cast<size_t>(k); ++j) {
        if (dm.is_categorical[j]) has_cat = true;
    }
    if (!has_cat) {
        return build_model_matrix(dm.coded, dm.factor_names, model_order, dm.is_mixture);
    }

    // Sum-to-zero effects coding for categorical factors, numeric columns as-is
    ModelMatrixInfo info;
    info.has_intercept = !dm.is_mixture;
    std::vector<Eigen::VectorXd> cols;
    std::vector<std::vector<Eigen::VectorXd>> factor_cols(static_cast<size_t>(k));
    std::vector<std::vector<std::string>> factor_term_names(static_cast<size_t>(k));

    if (info.has_intercept) {
        cols.push_back(Eigen::VectorXd::Ones(n));
        info.term_names.push_back("Intercept");
    }

    for (int j = 0; j < k; ++j) {
        const size_t ju = static_cast<size_t>(j);
        const bool is_cat = (ju < dm.is_categorical.size()) && dm.is_categorical[ju];
        if (!is_cat) {
            factor_cols[ju].push_back(dm.coded.col(j));
            factor_term_names[ju].push_back(dm.factor_names[ju]);
        } else {
            std::vector<std::string> levels;
            if (ju < dm.cat_levels.size() && !dm.cat_levels[ju].empty()) {
                levels = dm.cat_levels[ju];
            } else if (ju < dm.text_values.size()) {
                std::set<std::string> uniq(dm.text_values[ju].begin(), dm.text_values[ju].end());
                levels.assign(uniq.begin(), uniq.end());
            }
            if (levels.size() < 2) {
                continue;
            }
            const size_t L = levels.size();
            const std::string& last_lvl = levels.back();
            for (size_t l = 0; l + 1 < L; ++l) {
                Eigen::VectorXd v = Eigen::VectorXd::Zero(n);
                for (int i = 0; i < n; ++i) {
                    const size_t iu = static_cast<size_t>(i);
                    const std::string val = (ju < dm.text_values.size() && iu < dm.text_values[ju].size())
                        ? dm.text_values[ju][iu]
                        : std::string{};
                    if (val == levels[l]) v(i) = 1.0;
                    else if (val == last_lvl) v(i) = -1.0;
                }
                factor_cols[ju].push_back(v);
                factor_term_names[ju].push_back(dm.factor_names[ju] + "[" + levels[l] + "]");
            }
        }
        for (size_t t = 0; t < factor_cols[ju].size(); ++t) {
            cols.push_back(factor_cols[ju][t]);
            info.term_names.push_back(factor_term_names[ju][t]);
        }
    }

    if (model_order >= 2) {
        for (int a = 0; a < k; ++a) {
            for (int b = a + 1; b < k; ++b) {
                const size_t au = static_cast<size_t>(a);
                const size_t bu = static_cast<size_t>(b);
                for (size_t ta = 0; ta < factor_cols[au].size(); ++ta) {
                    for (size_t tb = 0; tb < factor_cols[bu].size(); ++tb) {
                        cols.push_back(factor_cols[au][ta].array() * factor_cols[bu][tb].array());
                        info.term_names.push_back(factor_term_names[au][ta] + "*" + factor_term_names[bu][tb]);
                    }
                }
            }
        }
    }

    if (model_order >= 3 && !dm.is_mixture) {
        for (int j = 0; j < k; ++j) {
            const size_t ju = static_cast<size_t>(j);
            const bool is_cat = (ju < dm.is_categorical.size()) && dm.is_categorical[ju];
            if (!is_cat && !factor_cols[ju].empty()) {
                cols.push_back(dm.coded.col(j).array().square());
                info.term_names.push_back(dm.factor_names[ju] + "^2");
            }
        }
    }

    const int p = static_cast<int>(cols.size());
    info.X.resize(n, p);
    for (int j = 0; j < p; ++j) {
        info.X.col(j) = cols[static_cast<size_t>(j)];
    }
    return info;
}

int count_unique_runs(const DesignMatrix& dm) {
    const int n = dm.n_runs();
    const int k = dm.n_factors();
    std::set<std::string> uniq;
    for (int i = 0; i < n; ++i) {
        std::ostringstream key;
        for (int j = 0; j < k; ++j) {
            const size_t ju = static_cast<size_t>(j);
            if (ju < dm.is_categorical.size() && dm.is_categorical[ju] &&
                ju < dm.text_values.size() && static_cast<size_t>(i) < dm.text_values[ju].size()) {
                key << "S:" << dm.text_values[ju][static_cast<size_t>(i)] << "|";
            } else {
                const double rounded = std::round(dm.coded(i, j) * 1e6) / 1e6;
                key << "N:" << rounded << "|";
            }
        }
        uniq.insert(key.str());
    }
    return static_cast<int>(uniq.size());
}

DesignEvaluation evaluate_design(const DesignMatrix& dm, int model_order) {
    DesignEvaluation ev;
    ev.n_runs = dm.n_runs();
    ev.n_factors = dm.n_factors();
    ev.n_center_points = dm.n_center_points;
    ev.n_unique_points = count_unique_runs(dm);

    if (ev.n_runs <= 0 || ev.n_factors <= 0) {
        ev.rank_deficient = true;
        return ev;
    }

    // Clamp model_order if design doesn't have enough runs for quadratic/2FI
    int effective_order = model_order;
    ModelMatrixInfo mm = build_design_model_matrix(dm, effective_order);
    if (mm.X.cols() > ev.n_runs && effective_order > 2) {
        effective_order = 2;
        mm = build_design_model_matrix(dm, effective_order);
    }
    if (mm.X.cols() > ev.n_runs && effective_order > 1) {
        effective_order = 1;
        mm = build_design_model_matrix(dm, effective_order);
    }

    const int n = static_cast<int>(mm.X.rows());
    const int p = static_cast<int>(mm.X.cols());
    ev.n_model_terms = p;
    ev.term_names = mm.term_names;
    ev.df_model = mm.has_intercept ? std::max(0, p - 1) : p;
    ev.df_error = std::max(0, n - p);
    ev.df_pure_error = std::max(0, n - ev.n_unique_points);
    ev.df_lack_of_fit = std::max(0, ev.df_error - ev.df_pure_error);

    const Eigen::MatrixXd XtX = mm.X.transpose() * mm.X;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(XtX);
    const Eigen::VectorXd evals = es.eigenvalues();
    const double min_ev = (evals.size() > 0) ? evals(0) : 0.0;
    const double max_ev = (evals.size() > 0) ? evals(evals.size() - 1) : 0.0;

    if (min_ev <= 1e-10 * std::max(1.0, max_ev)) {
        ev.rank_deficient = true;
        ev.condition_number = std::numeric_limits<double>::infinity();
        ev.det_xtx = 0.0;
        ev.log_det_xtx = -std::numeric_limits<double>::infinity();
    } else {
        ev.rank_deficient = false;
        ev.condition_number = max_ev / min_ev;
        double logdet = 0.0;
        for (Eigen::Index i = 0; i < evals.size(); ++i) {
            logdet += std::log(evals(i));
        }
        ev.log_det_xtx = logdet;
        ev.det_xtx = (logdet < 700.0) ? std::exp(logdet) : std::numeric_limits<double>::infinity();

        // Standard D-, G-, A-efficiency relative to N
        const double nd = static_cast<double>(n);
        const double pd = static_cast<double>(p);
        const double d_crit = std::exp(logdet / pd) / nd;
        ev.d_efficiency = std::min(100.0, 100.0 * d_crit);
        if (dm.is_mixture) {
            // Mixture variables satisfy x_i in [0,1], sum=1, so det(X'X/N)^(1/p) << 1 by geometry.
            // Report raw scaled D-efficiency * 100 without misleading clamping.
            ev.d_efficiency = 100.0 * d_crit;
        }

        const Eigen::MatrixXd inv_XtX = XtX.ldlt().solve(Eigen::MatrixXd::Identity(p, p));
        double max_h = 0.0;
        double sum_h = 0.0;
        for (int i = 0; i < n; ++i) {
            const Eigen::VectorXd xi = mm.X.row(i).transpose();
            const double h = xi.dot(inv_XtX * xi);
            if (h > max_h) max_h = h;
            sum_h += h;
        }
        ev.avg_pred_var = sum_h / nd;
        ev.max_pred_var = max_h;
        ev.g_efficiency = (max_h > 0.0) ? std::min(100.0, 100.0 * pd / (nd * max_h)) : 0.0;
        const double trace_inv = inv_XtX.trace();
        ev.a_efficiency = (trace_inv > 0.0) ? std::min(100.0, 100.0 * pd / (nd * trace_inv)) : 0.0;

        // Alias matrix against extra terms (up to 2FI or quadratic)
        if (effective_order < 2 && dm.n_factors() >= 2 && dm.n_factors() <= 15) {
            const ModelMatrixInfo full_mm = build_design_model_matrix(dm, 2);
            const int extra_cols = static_cast<int>(full_mm.X.cols()) - p;
            if (extra_cols > 0) {
                const Eigen::MatrixXd X2 = full_mm.X.rightCols(extra_cols);
                ev.alias_matrix = inv_XtX * (mm.X.transpose() * X2);
                ev.alias_trace = ev.alias_matrix.squaredNorm();
                for (int c = p; c < static_cast<int>(full_mm.X.cols()); ++c) {
                    ev.extra_term_names.push_back(full_mm.term_names[static_cast<size_t>(c)]);
                }
            }
        }
    }

    // Correlation matrix & VIFs for non-intercept terms
    const int start_col = mm.has_intercept ? 1 : 0;
    const int m = p - start_col;
    ev.vifs.assign(static_cast<size_t>(std::max(0, m)), 1.0);
    ev.max_abs_corr = 0.0;
    ev.max_vif = 1.0;

    if (m >= 1 && n >= 2) {
        const Eigen::MatrixXd M = mm.X.rightCols(m);
        ev.corr_labels.assign(mm.term_names.begin() + start_col, mm.term_names.end());
        ev.corr_matrix = Eigen::MatrixXd::Identity(m, m);
        Eigen::MatrixXd centered = M.rowwise() - M.colwise().mean();
        Eigen::VectorXd norms(m);
        for (int j = 0; j < m; ++j) {
            norms(j) = centered.col(j).norm();
        }
        for (int a = 0; a < m; ++a) {
            for (int b = a + 1; b < m; ++b) {
                double r = 0.0;
                if (norms(a) > 1e-12 && norms(b) > 1e-12) {
                    r = std::clamp(centered.col(a).dot(centered.col(b)) / (norms(a) * norms(b)), -1.0, 1.0);
                }
                ev.corr_matrix(a, b) = r;
                ev.corr_matrix(b, a) = r;
                if (std::abs(r) > ev.max_abs_corr) ev.max_abs_corr = std::abs(r);
            }
        }

        if (m >= 2) {
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> ces(ev.corr_matrix);
            if (ces.eigenvalues()(0) > 1e-10) {
                const Eigen::MatrixXd Rinv = ev.corr_matrix.ldlt().solve(Eigen::MatrixXd::Identity(m, m));
                for (int j = 0; j < m; ++j) {
                    const double vif = std::max(1.0, Rinv(j, j));
                    ev.vifs[static_cast<size_t>(j)] = vif;
                    if (vif > ev.max_vif) ev.max_vif = vif;
                }
            } else {
                for (int j = 0; j < m; ++j) {
                    ev.vifs[static_cast<size_t>(j)] = std::numeric_limits<double>::infinity();
                }
                ev.max_vif = std::numeric_limits<double>::infinity();
            }
        }
    }

    ev.is_orthogonal = (!ev.rank_deficient && ev.max_abs_corr < 1e-6);
    return ev;
}

void randomize_design(DesignMatrix& dm, uint32_t seed) {
    const int n = dm.n_runs();
    if (n <= 1) return;
    std::vector<int> perm(static_cast<size_t>(n));
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937 rng(seed);
    std::shuffle(perm.begin(), perm.end(), rng);

    Eigen::MatrixXd new_coded(n, dm.coded.cols());
    Eigen::MatrixXd new_natural(n, dm.natural.cols());
    std::vector<int> new_std(static_cast<size_t>(n));
    std::vector<int> new_run(static_cast<size_t>(n));
    std::vector<int> new_block(static_cast<size_t>(n));
    std::vector<std::string> new_type(static_cast<size_t>(n));
    std::vector<std::vector<std::string>> new_text(dm.text_values.size());
    for (size_t j = 0; j < dm.text_values.size(); ++j) {
        if (!dm.text_values[j].empty()) new_text[j].resize(static_cast<size_t>(n));
    }

    for (int i = 0; i < n; ++i) {
        const int src = perm[static_cast<size_t>(i)];
        new_coded.row(i) = dm.coded.row(src);
        new_natural.row(i) = dm.natural.row(src);
        new_std[static_cast<size_t>(i)] = (static_cast<size_t>(src) < dm.std_order.size())
            ? dm.std_order[static_cast<size_t>(src)] : (src + 1);
        new_run[static_cast<size_t>(i)] = i + 1;
        new_block[static_cast<size_t>(i)] = (static_cast<size_t>(src) < dm.block.size())
            ? dm.block[static_cast<size_t>(src)] : 1;
        new_type[static_cast<size_t>(i)] = (static_cast<size_t>(src) < dm.point_type.size())
            ? dm.point_type[static_cast<size_t>(src)] : "Design";
        for (size_t j = 0; j < dm.text_values.size(); ++j) {
            if (!dm.text_values[j].empty() && static_cast<size_t>(src) < dm.text_values[j].size()) {
                new_text[j][static_cast<size_t>(i)] = dm.text_values[j][static_cast<size_t>(src)];
            }
        }
    }
    dm.coded = std::move(new_coded);
    dm.natural = std::move(new_natural);
    dm.std_order = std::move(new_std);
    dm.run_order = std::move(new_run);
    dm.block = std::move(new_block);
    dm.point_type = std::move(new_type);
    dm.text_values = std::move(new_text);
}

void assign_balanced_blocks(DesignMatrix& dm, int n_blocks) {
    const int n = dm.n_runs();
    if (n <= 0) return;
    dm.block.resize(static_cast<size_t>(n), 1);
    if (n_blocks <= 1) {
        std::fill(dm.block.begin(), dm.block.end(), 1);
        return;
    }
    n_blocks = std::min(n_blocks, n);
    for (int i = 0; i < n; ++i) {
        dm.block[static_cast<size_t>(i)] = (i % n_blocks) + 1;
    }
}

st::core::Result<std::vector<double>> read_numeric_column(
    const st::model::DataBook& databook,
    const std::string& name) {
    const auto* col = databook.resolve_column(name);
    if (!col) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Column not found: " + name);
    }
    if (col->type == st::model::ColumnType::Text) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Column is not numeric: " + name);
    }
    std::vector<double> vals;
    vals.reserve(col->size());
    for (size_t i = 0; i < col->size(); ++i) {
        vals.push_back(col->as_double(i));
    }
    return vals;
}

st::engine::PlotSpec build_geometry_plot(const DesignMatrix& dm) {
    st::engine::PlotSpec plot;
    plot.key = "design_geometry";
    plot.title = dm.design_name + " — Design Geometry";
    plot.show_legend = true;

    const int n = dm.n_runs();
    const int k = dm.n_factors();
    if (n == 0 || k == 0) return plot;

    if (dm.is_mixture && k >= 3) {
        plot.kind = st::engine::PlotKind::Ternary;
        plot.x_label = dm.factor_names[0];
        plot.y_label = dm.factor_names[1];
        plot.z_label = dm.factor_names[2];
        st::engine::PlotSeries s;
        s.name = "Blends";
        s.kind = st::engine::PlotKind::Ternary;
        s.show_markers = true;
        s.show_line = false;
        for (int i = 0; i < n; ++i) {
            s.x.push_back(dm.coded(i, 0));
            s.y.push_back(dm.coded(i, 1));
            s.z.push_back(dm.coded(i, 2));
            s.labels.push_back("Run " + std::to_string(i + 1));
            s.row_indices.push_back(static_cast<size_t>(i));
        }
        plot.series.push_back(std::move(s));
        return plot;
    }

    plot.kind = st::engine::PlotKind::Scatter;
    plot.x_label = dm.factor_names[0];
    plot.y_label = (k >= 2) ? dm.factor_names[1] : "Run Order";

    // Group series by point type for clean legend
    std::map<std::string, st::engine::PlotSeries> grouped;
    for (int i = 0; i < n; ++i) {
        const std::string ptype = (static_cast<size_t>(i) < dm.point_type.size() && !dm.point_type[static_cast<size_t>(i)].empty())
            ? dm.point_type[static_cast<size_t>(i)] : "Run";
        auto& s = grouped[ptype];
        if (s.name.empty()) {
            s.name = ptype;
            s.kind = st::engine::PlotKind::Scatter;
            s.show_markers = true;
            s.show_line = false;
            s.marker_size = 7.0;
        }
        s.x.push_back(dm.coded(i, 0));
        s.y.push_back((k >= 2) ? dm.coded(i, 1) : static_cast<double>(i + 1));
        s.labels.push_back("Run " + std::to_string(i + 1));
        s.row_indices.push_back(static_cast<size_t>(i));
    }
    for (auto& [type_name, series] : grouped) {
        (void)type_name;
        plot.series.push_back(std::move(series));
    }
    return plot;
}

st::engine::ProcedureOutput build_design_output(
    const std::string& proc_id,
    const std::string& title,
    const DesignMatrix& dm,
    const DesignEvaluation& eval,
    std::vector<st::engine::TableOutput> extra_tables,
    std::vector<st::engine::PlotSpec> extra_plots,
    std::vector<std::string> extra_warnings) {
    st::engine::ProcedureOutput out;
    out.procedure_id = proc_id;
    out.title = title;

    std::ostringstream summary;
    summary << dm.design_name << " (" << dm.design_type << ")\n";
    summary << "Factors: " << dm.n_factors() << " | Runs: " << dm.n_runs()
            << " | Unique Points: " << eval.n_unique_points
            << " | Center Points: " << eval.n_center_points << "\n";
    if (!dm.resolution.empty()) {
        summary << "Resolution: " << dm.resolution << "\n";
    }
    summary << "D-Efficiency: " << fmt_double(eval.d_efficiency, 4) << "%"
            << " | G-Efficiency: " << fmt_double(eval.g_efficiency, 4) << "%"
            << " | A-Efficiency: " << fmt_double(eval.a_efficiency, 4) << "%\n";
    summary << "Orthogonal: " << (eval.is_orthogonal ? "Yes" : "No")
            << " | Max |r|: " << fmt_double(eval.max_abs_corr, 4)
            << " | Max VIF: " << fmt_double(eval.max_vif, 4)
            << " | Cond#: " << fmt_double(eval.condition_number, 4);
    out.analysis_summary = summary.str();

    // 1. Run table
    st::engine::TableOutput runs_tbl;
    runs_tbl.key = "design_runs";
    runs_tbl.title = "Design Matrix (" + std::to_string(dm.n_runs()) + " Runs)";
    runs_tbl.headers = {"Run", "StdOrder", "Block", "PointType"};
    for (const auto& fn : dm.factor_names) runs_tbl.headers.push_back(fn);

    const int n = dm.n_runs();
    const int k = dm.n_factors();
    for (int i = 0; i < n; ++i) {
        const size_t iu = static_cast<size_t>(i);
        std::vector<st::engine::CellValue> row;
        row.emplace_back(static_cast<int64_t>(iu < dm.run_order.size() ? dm.run_order[iu] : (i + 1)));
        row.emplace_back(static_cast<int64_t>(iu < dm.std_order.size() ? dm.std_order[iu] : (i + 1)));
        row.emplace_back(static_cast<int64_t>(iu < dm.block.size() ? dm.block[iu] : 1));
        row.emplace_back(iu < dm.point_type.size() ? dm.point_type[iu] : std::string("Run"));
        for (int j = 0; j < k; ++j) {
            const size_t ju = static_cast<size_t>(j);
            if (ju < dm.is_categorical.size() && dm.is_categorical[ju] &&
                ju < dm.text_values.size() && iu < dm.text_values[ju].size()) {
                row.emplace_back(dm.text_values[ju][iu]);
            } else {
                const double val = (dm.natural.rows() == n && dm.natural.cols() == k)
                    ? dm.natural(i, j) : dm.coded(i, j);
                row.emplace_back(val);
            }
        }
        runs_tbl.rows.push_back(std::move(row));
    }
    if (!dm.notes.empty()) runs_tbl.footnotes = dm.notes;
    out.tables.push_back(std::move(runs_tbl));

    // 2. Design Evaluation table
    st::engine::TableOutput eval_tbl;
    eval_tbl.key = "design_eval";
    eval_tbl.title = "Design Evaluation Metrics";
    eval_tbl.headers = {"Metric", "Value"};
    eval_tbl.rows.push_back({std::string("Design Type"), dm.design_type});
    eval_tbl.rows.push_back({std::string("Runs (N)"), static_cast<int64_t>(eval.n_runs)});
    eval_tbl.rows.push_back({std::string("Factors (k)"), static_cast<int64_t>(eval.n_factors)});
    eval_tbl.rows.push_back({std::string("Model Terms (p)"), static_cast<int64_t>(eval.n_model_terms)});
    eval_tbl.rows.push_back({std::string("Model DF"), static_cast<int64_t>(eval.df_model)});
    eval_tbl.rows.push_back({std::string("Error DF"), static_cast<int64_t>(eval.df_error)});
    eval_tbl.rows.push_back({std::string("Lack-of-Fit DF"), static_cast<int64_t>(eval.df_lack_of_fit)});
    eval_tbl.rows.push_back({std::string("Pure Error DF"), static_cast<int64_t>(eval.df_pure_error)});
    eval_tbl.rows.push_back({std::string("Unique Points"), static_cast<int64_t>(eval.n_unique_points)});
    eval_tbl.rows.push_back({std::string("Center Points"), static_cast<int64_t>(eval.n_center_points)});
    if (!dm.resolution.empty()) {
        eval_tbl.rows.push_back({std::string("Resolution"), dm.resolution});
    }
    eval_tbl.rows.push_back({std::string("det(X'X)"), eval.det_xtx});
    eval_tbl.rows.push_back({std::string("D-Efficiency (%)"), eval.d_efficiency});
    eval_tbl.rows.push_back({std::string("G-Efficiency (%)"), eval.g_efficiency});
    eval_tbl.rows.push_back({std::string("A-Efficiency (%)"), eval.a_efficiency});
    eval_tbl.rows.push_back({std::string("Condition Number"), eval.condition_number});
    eval_tbl.rows.push_back({std::string("Max |Correlation|"), eval.max_abs_corr});
    eval_tbl.rows.push_back({std::string("Max VIF"), eval.max_vif});
    eval_tbl.rows.push_back({std::string("Avg Pred Variance (h_bar)"), eval.avg_pred_var});
    eval_tbl.rows.push_back({std::string("Max Pred Variance (h_max)"), eval.max_pred_var});
    eval_tbl.rows.push_back({std::string("Alias Trace ||A||_F^2"), eval.alias_trace});
    eval_tbl.rows.push_back({std::string("Orthogonal"), eval.is_orthogonal});
    out.tables.push_back(std::move(eval_tbl));

    // 3. VIF table
    if (!eval.corr_labels.empty()) {
        st::engine::TableOutput vif_tbl;
        vif_tbl.key = "vif";
        vif_tbl.title = "Variance Inflation Factors (VIF)";
        vif_tbl.headers = {"Term", "VIF", "Status"};
        for (size_t j = 0; j < eval.corr_labels.size(); ++j) {
            const double vif = eval.vifs[j];
            std::string status = (vif < 1.01) ? "Orthogonal" : (vif < 5.0 ? "OK" : (vif < 10.0 ? "Moderate" : "High"));
            vif_tbl.rows.push_back({eval.corr_labels[j], vif, status});
        }
        out.tables.push_back(std::move(vif_tbl));
    }

    // 4. Generators / Alias table
    if (!dm.generators.empty() || !dm.alias_lines.empty() || !dm.defining_relation.empty()) {
        st::engine::TableOutput alias_tbl;
        alias_tbl.key = "alias_structure";
        alias_tbl.title = "Generators & Alias Structure";
        alias_tbl.headers = {"Type", "Expression"};
        for (const auto& g : dm.generators) alias_tbl.rows.push_back({std::string("Generator"), g});
        for (const auto& d : dm.defining_relation) alias_tbl.rows.push_back({std::string("Defining Rel"), d});
        for (const auto& a : dm.alias_lines) alias_tbl.rows.push_back({std::string("Alias"), a});
        out.tables.push_back(std::move(alias_tbl));
    }

    // 5. Factor correlation matrix (compact: up to 15 terms)
    if (eval.corr_matrix.rows() > 0 && eval.corr_matrix.rows() <= 15) {
        st::engine::TableOutput cor_tbl;
        cor_tbl.key = "correlation_matrix";
        cor_tbl.title = "Model Term Correlation Matrix";
        cor_tbl.headers.push_back("Term");
        for (const auto& lbl : eval.corr_labels) cor_tbl.headers.push_back(lbl);
        for (Eigen::Index r = 0; r < eval.corr_matrix.rows(); ++r) {
            std::vector<st::engine::CellValue> row;
            row.emplace_back(eval.corr_labels[static_cast<size_t>(r)]);
            for (Eigen::Index c = 0; c < eval.corr_matrix.cols(); ++c) {
                row.emplace_back(eval.corr_matrix(r, c));
            }
            cor_tbl.rows.push_back(std::move(row));
        }
        out.tables.push_back(std::move(cor_tbl));
    }

    for (auto& t : extra_tables) out.tables.push_back(std::move(t));

    // Plots
    out.plots.push_back(build_geometry_plot(dm));
    for (auto& pl : extra_plots) out.plots.push_back(std::move(pl));

    // Saveable columns: metadata + every factor column
    {
        std::vector<double> run_d(static_cast<size_t>(n));
        std::vector<double> std_d(static_cast<size_t>(n));
        std::vector<double> blk_d(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            const size_t iu = static_cast<size_t>(i);
            run_d[iu] = static_cast<double>(iu < dm.run_order.size() ? dm.run_order[iu] : (i + 1));
            std_d[iu] = static_cast<double>(iu < dm.std_order.size() ? dm.std_order[iu] : (i + 1));
            blk_d[iu] = static_cast<double>(iu < dm.block.size() ? dm.block[iu] : 1);
        }
        out.saveable_columns.push_back({"RunOrder", st::model::Column::make_numeric("RunOrder", std::move(run_d), "Randomized run order")});
        out.saveable_columns.push_back({"StdOrder", st::model::Column::make_numeric("StdOrder", std::move(std_d), "Standard Yates/design order")});
        out.saveable_columns.push_back({"Block", st::model::Column::make_numeric("Block", std::move(blk_d), "Block assignment")});

        for (int j = 0; j < k; ++j) {
            const size_t ju = static_cast<size_t>(j);
            const std::string& fname = dm.factor_names[ju];
            if (ju < dm.is_categorical.size() && dm.is_categorical[ju] &&
                ju < dm.text_values.size() && dm.text_values[ju].size() == static_cast<size_t>(n)) {
                out.saveable_columns.push_back({
                    fname,
                    st::model::Column::make_text(fname, dm.text_values[ju], "DOE categorical factor " + fname)
                });
            } else {
                std::vector<double> vals(static_cast<size_t>(n));
                for (int i = 0; i < n; ++i) {
                    vals[static_cast<size_t>(i)] = (dm.natural.rows() == n && dm.natural.cols() == k)
                        ? dm.natural(i, j) : dm.coded(i, j);
                }
                out.saveable_columns.push_back({
                    fname,
                    st::model::Column::make_numeric(fname, std::move(vals), "DOE factor " + fname)
                });
            }
        }
    }

    // Scalars
    out.scalars["n_runs"] = static_cast<double>(eval.n_runs);
    out.scalars["n_factors"] = static_cast<double>(eval.n_factors);
    out.scalars["n_model_terms"] = static_cast<double>(eval.n_model_terms);
    out.scalars["d_efficiency"] = eval.d_efficiency;
    out.scalars["g_efficiency"] = eval.g_efficiency;
    out.scalars["a_efficiency"] = eval.a_efficiency;
    out.scalars["det_xtx"] = eval.det_xtx;
    out.scalars["condition_number"] = eval.condition_number;
    out.scalars["max_vif"] = eval.max_vif;
    out.scalars["max_abs_corr"] = eval.max_abs_corr;
    out.scalars["alias_trace"] = eval.alias_trace;
    out.scalars["is_orthogonal"] = eval.is_orthogonal ? 1.0 : 0.0;
    out.scalars["df_error"] = static_cast<double>(eval.df_error);
    out.scalars["df_pure_error"] = static_cast<double>(eval.df_pure_error);
    out.scalars["n_center_points"] = static_cast<double>(eval.n_center_points);

    if (eval.rank_deficient) {
        out.warnings.push_back("Design matrix is rank-deficient for the selected model order.");
        out.alert_status = "warning";
    }
    for (auto& w : extra_warnings) out.warnings.push_back(std::move(w));
    return out;
}

std::vector<st::engine::OptionSpec> common_design_options(int default_factors, bool include_model_order) {
    using st::engine::OptionKind;
    using st::engine::OptionSpec;
    std::vector<OptionSpec> opts;
    opts.push_back({"n_factors", "Number of Factors", OptionKind::Int, default_factors, 1.0, 24.0, true, {}, "Number of experimental factors."});
    opts.push_back({"factor_names", "Factor Names", OptionKind::String, "", 0.0, 0.0, false, {}, "Comma-separated factor names."});
    opts.push_back({"center_points", "Center Points", OptionKind::Int, 0, 0.0, 50.0, true, {}, "Number of center points to add."});
    opts.push_back({"replicates", "Replicates", OptionKind::Int, 1, 1.0, 20.0, true, {}, "Number of full design replicates."});
    opts.push_back({"blocks", "Blocks", OptionKind::Int, 1, 1.0, 16.0, true, {}, "Number of blocks."});
    opts.push_back({"randomize", "Randomize Run Order", OptionKind::Bool, false, 0.0, 0.0, false, {}, "Randomize experimental run order."});
    opts.push_back({"seed", "Random Seed", OptionKind::Int, 42, 0.0, 1e9, true, {}, "Deterministic RNG seed."});
    if (include_model_order) {
        opts.push_back({"model_order", "Evaluation Model Order", OptionKind::Enum, "main", 0.0, 0.0, false, {"main", "2fi", "quadratic"}, "Model order for design evaluation."});
    }
    return opts;
}

std::vector<st::engine::OutputPaneSpec> common_design_outputs() {
    using st::engine::OutputKind;
    return {
        {"design_runs", "Design Matrix", OutputKind::Table, true, {}},
        {"design_eval", "Design Evaluation", OutputKind::Table, true, {}},
        {"vif", "Variance Inflation Factors", OutputKind::Table, true, {}},
        {"alias_structure", "Alias Structure", OutputKind::Table, true, {}},
        {"correlation_matrix", "Correlation Matrix", OutputKind::Table, true, {}},
        {"design_geometry", "Design Geometry", OutputKind::Plot, true, {}}
    };
}

double blom_z(size_t rank_1based, size_t n) {
    const double p = (static_cast<double>(rank_1based) - 0.375) / (static_cast<double>(n) + 0.25);
    return st::math::normal_quantile(std::clamp(p, 1e-6, 1.0 - 1e-6));
}

}  // namespace st::proc::doe
