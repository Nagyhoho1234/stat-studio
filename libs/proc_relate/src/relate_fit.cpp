// =============================================================================
//  relate_fit.cpp — least-squares and maximum-likelihood fitters
// =============================================================================

#include "relate_fit.hpp"

namespace st::proc::relate {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kEps = std::numeric_limits<double>::epsilon();

// Tail of Stirling's series: lgamma(x) - [(x - 1/2) ln x - x + ln(2 pi)/2], for x >= 15.
double stirling_tail(double x) {
    const double i = 1.0 / x;
    const double i2 = i * i;
    return i * (1.0 / 12.0 - i2 * (1.0 / 360.0 - i2 * (1.0 / 1260.0 - i2 / 1680.0)));
}

// digamma(x) - ln(x) for x >= 15.
double digamma_tail(double x) {
    const double i = 1.0 / x;
    const double i2 = i * i;
    return -0.5 * i - i2 * (1.0 / 12.0 - i2 * (1.0 / 120.0 - i2 / 252.0));
}

// sum_{j<y} ln(1 + a j) and sum_{j<y} 1/(j + r), r = 1/a, without cancellation for small a.
void rising_sums(double y, double a, double& log_sum, double& recip_sum) {
    const double r = 1.0 / a;
    log_sum = 0.0;
    recip_sum = 0.0;
    double j = 0.0;
    while (j < y && (y <= 200.0 || j + r < 15.0)) {
        log_sum += std::log1p(a * j);
        recip_sum += 1.0 / (j + r);
        j += 1.0;
    }
    if (j >= y) return;
    const double lo = j + r;
    const double hi = y + r;
    const double log_ratio = std::log1p((y - j) / lo);
    log_sum += (y - j) * (std::log(a * hi) - 1.0) + (lo - 0.5) * log_ratio + stirling_tail(hi) -
               stirling_tail(lo);
    recip_sum += log_ratio + digamma_tail(hi) - digamma_tail(lo);
}

// Least squares start for a log-link model.
Eigen::VectorXd log_linear_start(const Eigen::MatrixXd& Z, const Eigen::VectorXd& y,
                                 const Eigen::VectorXd& offset) {
    const Eigen::VectorXd target = ((y.array() + 0.5).log() - offset.array()).matrix();
    return Z.colPivHouseholderQr().solve(target);
}

bool any_diverged(const Eigen::MatrixXd& cov_z) {
    for (Eigen::Index j = 0; j < cov_z.rows(); ++j) {
        if (!(cov_z(j, j) < kDivergedSe * kDivergedSe)) return true;
    }
    return false;
}

// Copies the result of a fit in the standardised parametrisation to original units.
void back_transform(GlmFit& fit, const Design& d, const Eigen::VectorXd& beta_z, const Eigen::MatrixXd& cov_z) {
    fit.beta_z = beta_z;
    fit.beta = d.T * beta_z;
    fit.cov = d.T * cov_z * d.T.transpose();
    fit.aliased = d.aliased;
    fit.rank = d.rank;
    fit.diverging = any_diverged(cov_z);
    fill_wald(fit);
}

void fill_criteria(GlmFit& fit, double n, double parameters) {
    fit.aic = 2.0 * parameters - 2.0 * fit.ll;
    fit.bic = parameters * std::log(n) - 2.0 * fit.ll;
}

}  // namespace

double log1p_exp(double x) {
    return x > 0.0 ? x + std::log1p(std::exp(-x)) : std::log1p(std::exp(x));
}

std::vector<std::string> with_constant(const std::vector<std::string>& x_names) {
    std::vector<std::string> out{"CONSTANT"};
    out.insert(out.end(), x_names.begin(), x_names.end());
    return out;
}

// ---- Design -------------------------------------------------------------------

bool Design::deficient() const {
    return std::find(aliased.begin(), aliased.end(), true) != aliased.end();
}

Eigen::VectorXd Design::transform(const Eigen::VectorXd& x) const {
    const Eigen::Index first = intercept ? 1 : 0;
    Eigen::VectorXd z = Eigen::VectorXd::Ones(Z.cols());
    for (size_t c = 0; c < kept.size(); ++c) {
        const auto i = static_cast<Eigen::Index>(c);
        z(first + i) = (x(kept[c]) - center(i)) / scale(i);
    }
    return z;
}

Design make_design(const Eigen::MatrixXd& X, bool intercept) {
    const Eigen::Index n = X.rows();
    const Eigen::Index k = X.cols();
    const Eigen::Index first = intercept ? 1 : 0;
    Design d;
    d.intercept = intercept;
    d.aliased.assign(static_cast<size_t>(k + first), false);

    std::vector<Eigen::VectorXd> columns;      // standardised
    std::vector<Eigen::VectorXd> orthonormal;  // basis of the columns kept so far
    std::vector<double> centers, scales;
    for (Eigen::Index j = 0; j < k; ++j) {
        const double magnitude = X.col(j).cwiseAbs().maxCoeff();
        const double mean = intercept ? X.col(j).mean() : 0.0;
        Eigen::VectorXd v = (X.col(j).array() - mean).matrix();
        const double sd = std::sqrt(v.squaredNorm() / static_cast<double>(std::max<Eigen::Index>(n - 1, 1)));
        bool redundant = !(sd > 1e-13 * magnitude);
        if (!redundant) {
            v /= sd;
            // Rounding in the data itself limits how well a combination can be recognised.
            const double tol = std::max(1e-9, 50.0 * kEps * magnitude / sd);
            const double norm = v.norm();
            Eigen::VectorXd rest = v / norm;
            for (int pass = 0; pass < 2; ++pass) {
                for (const auto& q : orthonormal) rest -= q.dot(rest) * q;
            }
            const double left = rest.norm();
            redundant = left <= tol || static_cast<Eigen::Index>(columns.size()) + first >= n;
            if (!redundant) orthonormal.push_back(rest / left);
        }
        if (redundant) {
            d.aliased[static_cast<size_t>(j + first)] = true;
            continue;
        }
        columns.push_back(std::move(v));
        centers.push_back(mean);
        scales.push_back(sd);
        d.kept.push_back(j);
    }

    const Eigen::Index r = static_cast<Eigen::Index>(columns.size()) + first;
    d.rank = static_cast<int>(r);
    d.Z.resize(n, r);
    d.T = Eigen::MatrixXd::Zero(k + first, r);
    d.center = vec_to_eigen(centers);
    d.scale = vec_to_eigen(scales);
    if (intercept) {
        d.Z.col(0).setOnes();
        d.T(0, 0) = 1.0;
    }
    for (size_t c = 0; c < columns.size(); ++c) {
        const Eigen::Index z = static_cast<Eigen::Index>(c) + first;
        d.Z.col(z) = columns[c];
        d.T(d.kept[c] + first, z) = 1.0 / scales[c];
        if (intercept) d.T(0, z) = -centers[c] / scales[c];
    }
    return d;
}

std::string aliased_warning(const std::vector<bool>& aliased, const std::vector<std::string>& term_names) {
    std::vector<std::string> names;
    for (size_t j = 0; j < aliased.size(); ++j) {
        if (aliased[j]) names.push_back(j < term_names.size() ? term_names[j] : "term " + std::to_string(j));
    }
    if (names.empty()) return {};
    return "Not estimated because constant or an exact linear combination of the other terms: " +
           join_names(names) + ".";
}

// ---- Least squares ----------------------------------------------------------------

LmFit::Prediction LmFit::predict(const Eigen::VectorXd& x) const {
    const Eigen::VectorXd z = design.transform(x);
    Prediction p;
    p.mean = z.dot(beta_z);
    const double var = std::max(0.0, z.dot(cov_z * z));
    p.se_mean = std::sqrt(var);
    p.se_obs = std::sqrt(var + ols.mse);
    if (ols.df_error <= 0) p.se_mean = p.se_obs = kNaN;
    return p;
}

st::core::Result<LmFit> fit_lm(const Eigen::MatrixXd& X, const Eigen::VectorXd& y, bool intercept,
                               const Eigen::VectorXd& weights) {
    LmFit fit;
    fit.design = make_design(X, intercept);
    const Design& d = fit.design;
    const Eigen::Index n = y.size();
    if (d.rank == 0) {
        return st::core::make_error(st::core::ErrorCode::SingularMatrix,
                                    "No predictor varies, so no model can be fitted.");
    }
    if (n < d.rank) {
        return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                    "More coefficients than observations.");
    }
    auto res = st::math::fit_ols(d.Z, y, intercept, weights);
    if (!res) return res.error();
    fit.ols = std::move(res).value();
    auto& o = fit.ols;

    const Eigen::Index p = d.T.rows();
    fit.rank = d.rank;
    fit.df_model = d.rank - (intercept ? 1 : 0);
    fit.aliased = d.aliased;
    fit.beta_z = o.beta;
    fit.cov_z = o.cov_beta;

    const Eigen::VectorXd w = weights.size() == n ? weights : Eigen::VectorXd::Ones(n);
    const double raw_ss = (w.array() * y.array().square()).sum();
    const double ymean = intercept ? (w.array() * y.array()).sum() / w.sum() : 0.0;
    o.sst = (w.array() * (y.array() - ymean).square()).sum();
    o.sse = (w.array() * o.residuals.array().square()).sum();
    o.df_error = static_cast<int>(n) - d.rank;
    const double zero_ss = 1e-28 * raw_ss;  // residuals at rounding level
    const bool exact = o.sse <= zero_ss;
    if (exact) o.sse = 0.0;
    if (o.sst <= zero_ss) o.sst = 0.0;
    o.ssr = std::max(0.0, o.sst - o.sse);
    const double df = static_cast<double>(o.df_error);
    const double nd = static_cast<double>(n);
    o.mse = o.df_error > 0 ? o.sse / df : kNaN;
    o.rmse = std::sqrt(o.mse);
    o.r_squared = o.sst > 0.0 ? o.ssr / o.sst : kNaN;
    o.adj_r_squared = (o.sst > 0.0 && o.df_error > 0)
                          ? 1.0 - (1.0 - o.r_squared) * (nd - (intercept ? 1.0 : 0.0)) / df
                          : kNaN;
    if (exact || o.df_error <= 0) fit.cov_z.setZero();

    // F test of the model.
    if (o.df_error <= 0 || fit.df_model <= 0 || (o.ssr <= 0.0 && o.sse <= 0.0)) {
        o.f_stat = o.f_pvalue = kNaN;
    } else {
        o.f_stat = o.sse > 0.0 ? (o.ssr / fit.df_model) / o.mse : kInf;
        o.f_pvalue = upper_f_p(o.f_stat, fit.df_model, df);
    }

    // Likelihood of the weighted normal model with ML variance.
    const double k_params = static_cast<double>(d.rank) + 1.0;
    if (o.sse > 0.0) {
        const double ll = -0.5 * (nd * (std::log(2.0 * kPi * o.sse / nd) + 1.0) - w.array().log().sum());
        o.aic = 2.0 * k_params - 2.0 * ll;
        o.bic = k_params * std::log(nd) - 2.0 * ll;
    } else {
        o.aic = o.bic = -kInf;
    }

    // Coefficients in original units.
    Eigen::VectorXd clean_z = fit.beta_z;
    if (exact) {
        const double floor = 1e-13 * std::sqrt(raw_ss / w.sum());
        for (Eigen::Index j = 0; j < clean_z.size(); ++j) {
            if (std::abs(clean_z(j)) <= floor) clean_z(j) = 0.0;
        }
    }
    o.beta = d.T * clean_z;
    if (exact) {
        // The intercept is a sum of terms: drop what is only rounding error of that sum.
        const Eigen::VectorXd size = d.T.cwiseAbs() * clean_z.cwiseAbs();
        for (Eigen::Index j = 0; j < p; ++j) {
            if (std::abs(o.beta(j)) <= 1e-13 * size(j)) o.beta(j) = 0.0;
        }
    }
    o.cov_beta = d.T * fit.cov_z * d.T.transpose();
    o.p = static_cast<int>(p);
    o.std_error.resize(p);
    o.t_stat.resize(p);
    o.p_value.resize(p);
    for (Eigen::Index j = 0; j < p; ++j) {
        const bool missing = fit.aliased[static_cast<size_t>(j)] || o.df_error <= 0;
        o.std_error(j) = missing ? kNaN : std::sqrt(std::max(0.0, o.cov_beta(j, j)));
        o.t_stat(j) = missing ? kNaN : wald_ratio(o.beta(j), o.std_error(j));
        o.p_value(j) = two_sided_t_p(o.t_stat(j), df);
    }
    if (exact || o.df_error <= 0) {
        if (o.cooks_d.size() == n) o.cooks_d.setConstant(kNaN);
        o.durbin_watson = kNaN;
    }
    return fit;
}

void reparametrize(LmFit& fit, const Eigen::MatrixXd& M) {
    auto& o = fit.ols;
    const Eigen::VectorXd size = M.cwiseAbs() * o.beta.cwiseAbs();
    o.beta = M * o.beta;
    o.cov_beta = M * o.cov_beta * M.transpose();
    const Eigen::Index p = o.beta.size();
    o.p = static_cast<int>(p);
    o.std_error.resize(p);
    o.t_stat.resize(p);
    o.p_value.resize(p);
    fit.aliased.assign(static_cast<size_t>(p), false);
    for (Eigen::Index j = 0; j < p; ++j) {
        if (o.sse == 0.0 && std::abs(o.beta(j)) <= 1e-12 * size(j)) o.beta(j) = 0.0;
        o.std_error(j) = o.df_error > 0 ? std::sqrt(std::max(0.0, o.cov_beta(j, j))) : kNaN;
        o.t_stat(j) = wald_ratio(o.beta(j), o.std_error(j));
        o.p_value(j) = two_sided_t_p(o.t_stat(j), static_cast<double>(o.df_error));
    }
}

st::engine::TableOutput lm_coeff_table(const LmFit& fit, const std::vector<std::string>& term_names,
                                       double conf_pct, const Eigen::VectorXd* vif) {
    const auto& ols = fit.ols;
    st::engine::TableOutput t;
    t.key = "coefficients";
    t.title = "Regression Coefficients";
    t.headers = {"Parameter", "Estimate", "Std. Error", "t Statistic", "P-Value",
                 "Lower " + fmt_num(conf_pct, 3) + "% CI", "Upper " + fmt_num(conf_pct, 3) + "% CI"};
    if (vif) t.headers.push_back("VIF");
    const Eigen::Index first = fit.design.intercept ? 1 : 0;
    const double tc = t_crit(conf_pct, static_cast<double>(ols.df_error));
    for (int j = 0; j < ols.p; ++j) {
        const std::string name = (static_cast<size_t>(j) < term_names.size())
                                     ? term_names[static_cast<size_t>(j)]
                                     : ("X" + std::to_string(j));
        const bool blank = fit.aliased[static_cast<size_t>(j)];
        const double b = ols.beta(j);
        const double se = ols.std_error(j);
        std::vector<st::engine::CellValue> row = {
            name, cell_unless(blank, b), cell_unless(blank, se), cell_unless(blank, ols.t_stat(j)),
            cell_unless(blank, ols.p_value(j)), cell_unless(blank, b - tc * se),
            cell_unless(blank, b + tc * se)};
        if (vif) {
            const Eigen::Index v = j - first;
            if (v < 0 || v >= vif->size() || std::isnan((*vif)(v))) row.push_back(std::monostate{});
            else if (std::isinf((*vif)(v))) row.push_back(std::string("Infinite"));
            else row.push_back((*vif)(v));
        }
        t.rows.push_back(std::move(row));
    }
    const std::string note = aliased_warning(fit.aliased, term_names);
    if (!note.empty()) t.footnotes.push_back(note);
    return t;
}

st::engine::TableOutput lm_anova_table(const LmFit& fit) {
    const auto& ols = fit.ols;
    st::engine::TableOutput t;
    t.key = "anova";
    t.title = "Analysis of Variance";
    t.headers = {"Source", "Sum of Squares", "Df", "Mean Square", "F-Ratio", "P-Value"};
    const double ms_model = fit.df_model > 0 ? ols.ssr / static_cast<double>(fit.df_model) : kNaN;
    const int df_total = ols.n - (fit.design.intercept ? 1 : 0);
    t.rows.push_back({"Model", ols.ssr, static_cast<int64_t>(fit.df_model), ms_model, ols.f_stat, ols.f_pvalue});
    t.rows.push_back({"Residual", ols.sse, static_cast<int64_t>(ols.df_error), ols.mse,
                      std::monostate{}, std::monostate{}});
    t.rows.push_back({"Total", ols.sst, static_cast<int64_t>(df_total),
                      std::monostate{}, std::monostate{}, std::monostate{}});
    if (std::isinf(ols.f_stat)) t.footnotes.push_back("The model fits the data exactly, so F is infinite.");
    return t;
}

st::engine::TableOutput lm_summary_table(const LmFit& fit) {
    const auto& ols = fit.ols;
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

// ---- Newton iteration ---------------------------------------------------------------

NewtonResult newton_minimize(const Objective& f, Eigen::VectorXd theta, int max_iter,
                             const st::core::JobContext& job) {
    NewtonResult res;
    const Eigen::Index p = theta.size();
    Eigen::VectorXd g(p);
    Eigen::MatrixXd H(p, p);
    double value = f(theta, &g, &H);
    while (res.iterations < max_iter && !job.is_cancelled()) {
        if (!std::isfinite(value) || !g.allFinite() || !H.allFinite()) break;
        // Solve in a unit-diagonal scaling; add to the diagonal only when H is not positive
        // definite.
        Eigen::VectorXd s(p);
        for (Eigen::Index j = 0; j < p; ++j) {
            const double h = std::abs(H(j, j));
            s(j) = h > 0.0 ? 1.0 / std::sqrt(h) : 1.0;
        }
        const Eigen::MatrixXd Hs = s.asDiagonal() * H * s.asDiagonal();
        const Eigen::VectorXd gs = s.asDiagonal() * g;
        Eigen::VectorXd step;
        double decrement = -1.0;
        double ridge = 0.0;
        for (int attempt = 0; attempt < 40; ++attempt) {
            Eigen::MatrixXd A = Hs;
            A.diagonal().array() += ridge;
            Eigen::LLT<Eigen::MatrixXd> llt(A);
            if (llt.info() == Eigen::Success) {
                step = -llt.solve(gs);
                decrement = -gs.dot(step);
                if (step.allFinite() && decrement >= 0.0) break;
                decrement = -1.0;
            }
            ridge = ridge == 0.0 ? 1e-10 : ridge * 10.0;
        }
        if (decrement < 0.0) break;
        step = s.asDiagonal() * step;
        ++res.iterations;

        const bool last = decrement <= 1e-9 && ridge <= 1e-6;
        double scale = 1.0;
        bool accepted = false;
        const double slack = 1e-13 * (1.0 + std::abs(value));
        for (int halving = 0; halving < 60; ++halving) {
            const Eigen::VectorXd candidate = theta + scale * step;
            const double v = f(candidate, nullptr, nullptr);
            if (std::isfinite(v) && v <= value - 1e-4 * scale * decrement + slack) {
                theta = candidate;
                accepted = true;
                break;
            }
            scale *= 0.5;
        }
        if (accepted) value = f(theta, &g, &H);
        if (last) {
            res.converged = true;
            break;
        }
        if (!accepted) break;
    }
    res.theta = std::move(theta);
    res.hessian = std::move(H);
    res.value = value;
    return res;
}

Eigen::MatrixXd hessian_from_gradient(
    const std::function<Eigen::VectorXd(const Eigen::VectorXd&)>& gradient, const Eigen::VectorXd& theta) {
    const Eigen::Index p = theta.size();
    Eigen::MatrixXd H(p, p);
    for (Eigen::Index j = 0; j < p; ++j) {
        const double h = 1e-5 * std::max(1.0, std::abs(theta(j)));
        Eigen::VectorXd up = theta;
        Eigen::VectorXd down = theta;
        up(j) += h;
        down(j) -= h;
        H.col(j) = (gradient(up) - gradient(down)) / (up(j) - down(j));
    }
    return 0.5 * (H + H.transpose());
}

Eigen::MatrixXd covariance_from_information(const Eigen::MatrixXd& H) {
    const Eigen::Index p = H.rows();
    Eigen::VectorXd s(p);
    for (Eigen::Index j = 0; j < p; ++j) s(j) = 1.0 / std::sqrt(H(j, j));
    if (s.allFinite()) {
        const Eigen::LLT<Eigen::MatrixXd> llt(s.asDiagonal() * H * s.asDiagonal());
        if (llt.info() == Eigen::Success) {
            const Eigen::MatrixXd inv = llt.solve(Eigen::MatrixXd::Identity(p, p));
            return s.asDiagonal() * inv * s.asDiagonal();
        }
    }
    return Eigen::MatrixXd::Constant(p, p, kNaN);
}

// ---- Generalised linear models --------------------------------------------------------

void fill_wald(GlmFit& fit) {
    const Eigen::Index p = fit.beta.size();
    fit.se = Eigen::VectorXd::Constant(p, kNaN);
    fit.z = Eigen::VectorXd::Constant(p, kNaN);
    fit.pval = Eigen::VectorXd::Constant(p, kNaN);
    for (Eigen::Index j = 0; j < p; ++j) {
        if (fit.aliased[static_cast<size_t>(j)] || !(fit.cov(j, j) > 0.0)) continue;
        fit.se(j) = std::sqrt(fit.cov(j, j));
        fit.z(j) = fit.beta(j) / fit.se(j);
        fit.pval(j) = two_sided_z_p(fit.z(j));
    }
}

void append_fit_warnings(const GlmFit& fit, const std::vector<std::string>& term_names,
                         std::vector<std::string>& warnings) {
    const std::string alias = aliased_warning(fit.aliased, term_names);
    if (!alias.empty()) warnings.push_back(alias);
    if (!fit.converged) {
        warnings.push_back("The estimation did not converge; do not rely on these estimates.");
    }
}

GlmFit fit_logistic(const Eigen::MatrixXd& X, const Eigen::VectorXd& y, const st::core::JobContext& job) {
    const Design d = make_design(X);
    const Eigen::Index n = y.size();
    const double events = y.sum();
    const double nd = static_cast<double>(n);
    const auto objective = [&](const Eigen::VectorXd& theta, Eigen::VectorXd* g, Eigen::MatrixXd* H) {
        const Eigen::VectorXd eta = d.Z * theta;
        double nll = 0.0;
        for (Eigen::Index i = 0; i < n; ++i) nll += log1p_exp(eta(i)) - y(i) * eta(i);
        if (g) {
            Eigen::VectorXd mu(n), w(n);
            for (Eigen::Index i = 0; i < n; ++i) {
                mu(i) = sigmoid(eta(i));
                w(i) = mu(i) * sigmoid(-eta(i));
            }
            *g = d.Z.transpose() * (mu - y);
            *H = d.Z.transpose() * w.asDiagonal() * d.Z;
        }
        return nll;
    };
    Eigen::VectorXd start = Eigen::VectorXd::Zero(d.rank);
    start(0) = std::log(events / (nd - events));
    const NewtonResult opt = newton_minimize(objective, start, 100, job);

    GlmFit fit;
    fit.iterations = opt.iterations;
    fit.converged = opt.converged;
    back_transform(fit, d, opt.theta, covariance_from_information(opt.hessian));
    fit.fitted = (d.Z * opt.theta).unaryExpr([](double e) { return sigmoid(e); });
    fit.ll = -opt.value;
    fit.ll_null = events * std::log(events / nd) + (nd - events) * std::log1p(-events / nd);
    fit.deviance = -2.0 * fit.ll;
    fit.null_deviance = -2.0 * fit.ll_null;
    fill_criteria(fit, nd, d.rank);
    return fit;
}

CountLogPmf count_log_pmf(double y, double eta, double alpha) {
    CountLogPmf r;
    const double mu = std::exp(eta);
    const double log_fact = std::lgamma(y + 1.0);
    if (!(alpha > 0.0)) {
        r.value = (y > 0.0 ? y * eta : 0.0) - mu - log_fact;
        r.d_eta = y - mu;
        r.info_eta = mu;
        return r;
    }
    const double am = alpha * mu;
    const double log1p_am = std::log1p(am);
    double log_sum = 0.0;
    double recip_sum = 0.0;
    rising_sums(y, alpha, log_sum, recip_sum);
    r.value = log_sum + (y > 0.0 ? y * (eta - log1p_am) : 0.0) - log1p_am / alpha - log_fact;
    r.d_eta = (y - mu) / (1.0 + am);
    r.info_eta = mu * (1.0 + alpha * y) / ((1.0 + am) * (1.0 + am));
    r.d_log_alpha = (log1p_am - recip_sum) / alpha + r.d_eta;
    return r;
}

GlmFit fit_poisson(const Eigen::MatrixXd& X, const Eigen::VectorXd& y, const Eigen::VectorXd& offset,
                   const st::core::JobContext& job) {
    const Design d = make_design(X);
    const Eigen::Index n = y.size();
    const double nd = static_cast<double>(n);
    double constant = 0.0;
    for (Eigen::Index i = 0; i < n; ++i) constant += std::lgamma(y(i) + 1.0);
    const auto objective_for = [&](const Eigen::MatrixXd& Z) -> Objective {
        return [&](const Eigen::VectorXd& theta, Eigen::VectorXd* g, Eigen::MatrixXd* H) {
            const Eigen::VectorXd eta = Z * theta + offset;
            const Eigen::VectorXd mu = eta.array().exp().matrix();
            const double nll = mu.sum() - y.dot(eta) + constant;
            if (g) {
                *g = Z.transpose() * (mu - y);
                *H = Z.transpose() * mu.asDiagonal() * Z;
            }
            return nll;
        };
    };
    const NewtonResult opt = newton_minimize(objective_for(d.Z), log_linear_start(d.Z, y, offset), 200, job);

    GlmFit fit;
    fit.iterations = opt.iterations;
    fit.converged = opt.converged;
    back_transform(fit, d, opt.theta, covariance_from_information(opt.hessian));
    fit.fitted = (d.Z * opt.theta + offset).array().exp().matrix();
    fit.ll = -opt.value;

    // Intercept-only model: closed form, also with an offset.
    const double shift = offset.maxCoeff();
    const double log_exposure = shift + std::log((offset.array() - shift).exp().sum());
    const Eigen::VectorXd null_eta = (offset.array() + std::log(y.sum()) - log_exposure).matrix();
    fit.ll_null = y.dot(null_eta) - y.sum() - constant;
    for (Eigen::Index i = 0; i < n; ++i) {
        const double mu = fit.fitted(i);
        const double log_mu = d.Z.row(i).dot(opt.theta) + offset(i);
        const double resid = y(i) - mu;
        const double ylogy = y(i) > 0.0 ? y(i) * std::log(y(i)) : 0.0;
        fit.deviance += 2.0 * (ylogy - y(i) * log_mu - resid);
        fit.null_deviance += 2.0 * (ylogy - y(i) * null_eta(i) - (y(i) - std::exp(null_eta(i))));
        if (mu > 0.0) fit.pearson_chi2 += resid * resid / mu;
    }
    fit.deviance = std::max(0.0, fit.deviance);
    fit.null_deviance = std::max(0.0, fit.null_deviance);
    fit.dispersion = n > d.rank ? fit.pearson_chi2 / static_cast<double>(n - d.rank) : kNaN;
    fill_criteria(fit, nd, d.rank);
    return fit;
}

GlmFit fit_negbin(const Eigen::MatrixXd& X, const Eigen::VectorXd& y, const GlmFit& poisson,
                  const st::core::JobContext& job) {
    const Design d = make_design(X);
    const Eigen::Index n = y.size();
    const Eigen::Index r = d.rank;
    const double nd = static_cast<double>(n);

    // Derivative of the log-likelihood at alpha = 0. Not positive: no overdispersion.
    double score = 0.0;
    double moment = 0.0;
    double mu2 = 0.0;
    for (Eigen::Index i = 0; i < n; ++i) {
        const double mu = poisson.fitted(i);
        const double excess = (y(i) - mu) * (y(i) - mu) - y(i);
        score += 0.5 * excess;
        moment += (y(i) - mu) * (y(i) - mu) - mu;
        mu2 += mu * mu;
    }
    GlmFit limit = poisson;
    limit.alpha = 0.0;
    fill_criteria(limit, nd, static_cast<double>(r) + 1.0);
    if (!(score > 0.0)) return limit;

    const auto evaluate = [&](const Eigen::VectorXd& theta, Eigen::VectorXd* g) {
        const double alpha = std::exp(theta(r));
        if (!(alpha > 0.0) || !std::isfinite(alpha)) return kInf;
        const Eigen::VectorXd eta = d.Z * theta.head(r);
        Eigen::VectorXd slope(n);
        double nll = 0.0;
        double d_alpha = 0.0;
        for (Eigen::Index i = 0; i < n; ++i) {
            const CountLogPmf c = count_log_pmf(y(i), eta(i), alpha);
            nll -= c.value;
            slope(i) = c.d_eta;
            d_alpha += c.d_log_alpha;
        }
        if (g) {
            g->resize(r + 1);
            g->head(r) = -(d.Z.transpose() * slope);
            (*g)(r) = -d_alpha;
        }
        return nll;
    };
    const Objective objective = [&](const Eigen::VectorXd& theta, Eigen::VectorXd* g, Eigen::MatrixXd* H) {
        const double nll = evaluate(theta, g);
        if (H) {
            *H = hessian_from_gradient([&](const Eigen::VectorXd& t) {
                Eigen::VectorXd grad;
                evaluate(t, &grad);
                return grad;
            }, theta);
        }
        return nll;
    };
    Eigen::VectorXd start(r + 1);
    start.head(r) = poisson.beta_z;
    start(r) = std::log(std::clamp(mu2 > 0.0 ? moment / mu2 : 0.1, 1e-3, 10.0));
    const NewtonResult opt = newton_minimize(objective, start, 200, job);
    if (-opt.value <= poisson.ll + 1e-8) return limit;

    GlmFit fit;
    fit.iterations = opt.iterations;
    fit.converged = opt.converged;
    const Eigen::MatrixXd cov = covariance_from_information(opt.hessian);
    back_transform(fit, d, opt.theta.head(r), cov.topLeftCorner(r, r));
    fit.alpha = std::exp(opt.theta(r));
    fit.se_log_alpha = std::sqrt(cov(r, r));
    fit.fitted = (d.Z * opt.theta.head(r)).array().exp().matrix();
    fit.ll = -opt.value;
    fit.ll_null = kNaN;
    fill_criteria(fit, nd, static_cast<double>(r) + 1.0);
    return fit;
}

}  // namespace st::proc::relate
